"""M2 render tests T2.1 to T2.4 and T2.6 (GPU), on the toy scene and, for T2.6, RBB-335."""

import os

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt

from seg3d.cameras import look_at, make_camera
from seg3d.render import GpuSplat, render_depth, render_rgb, render_values

pytestmark = pytest.mark.gpu

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------- analytic toy ground truth

def toy_pixel_rays(cam):
    """Ray origin and unit directions (H, W, 3) in world coordinates for every pixel centre."""
    R, t = cam.world_to_cam[:3, :3], cam.world_to_cam[:3, 3]
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    camera_dirs = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(u)], -1)
    dirs = camera_dirs @ R          # row vectors: R^T @ d
    return -R.T @ t, dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def _first_hit(best_t, best_id, t, valid, obj_id):
    """Keep the nearest valid hit so far."""
    t = np.where(valid & (t > 1e-6), t, np.inf)
    closer = t < best_t
    return np.where(closer, t, best_t), np.where(closer, obj_id, best_id)


def toy_analytic_ids(cam) -> np.ndarray:
    """Object ID at each pixel by intersecting rays with the toy scene's exact shapes
    (the numbers come from scripts/make_toy_scene.py). 0 = no hit."""
    o, d = toy_pixel_rays(cam)
    best_t = np.full(d.shape[:2], np.inf)
    best_id = np.zeros(d.shape[:2], dtype=int)
    eps = 1e-12

    # 1 floor: the plane z = 0 inside |x|, |y| <= 2
    t = -o[2] / np.where(np.abs(d[..., 2]) < eps, eps, d[..., 2])
    p = o + t[..., None] * d
    best_t, best_id = _first_hit(best_t, best_id, t, (np.abs(p[..., 0]) <= 2) & (np.abs(p[..., 1]) <= 2), 1)

    # 2 sphere: centre (-1, -1, 0.4), radius 0.4
    c, r = np.array([-1.0, -1.0, 0.4]), 0.4
    b = (d @ (o - c))
    disc = b**2 - ((o - c) @ (o - c) - r**2)
    t = -b - np.sqrt(np.maximum(disc, 0))
    best_t, best_id = _first_hit(best_t, best_id, t, disc >= 0, 2)

    # 3 box: centre (1, -1, 0.3), side 0.6, so z in [0, 0.6] (slab method)
    lo, hi = np.array([0.7, -1.3, 0.0]), np.array([1.3, -0.7, 0.6])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    t_near = np.nanmax(np.minimum(t1, t2), axis=-1)
    t_far = np.nanmin(np.maximum(t1, t2), axis=-1)
    best_t, best_id = _first_hit(best_t, best_id, t_near, t_near <= t_far, 3)

    # 4 cylinder: base (-1, 1), radius 0.3, height 0.8: side wall and top cap
    cx, cy, radius, height = -1.0, 1.0, 0.3, 0.8
    ox, oy, dx, dy = o[0] - cx, o[1] - cy, d[..., 0], d[..., 1]
    a, bq, cq = dx**2 + dy**2, 2 * (ox * dx + oy * dy), ox**2 + oy**2 - radius**2
    disc = bq**2 - 4 * a * cq
    t = (-bq - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, eps))
    z = o[2] + t * d[..., 2]
    best_t, best_id = _first_hit(best_t, best_id, t, (disc >= 0) & (z >= 0) & (z <= height), 4)
    t = (height - o[2]) / np.where(np.abs(d[..., 2]) < eps, eps, d[..., 2])
    best_t, best_id = _first_hit(best_t, best_id, t, (o[0] + t * d[..., 0] - cx) ** 2 + (o[1] + t * d[..., 1] - cy) ** 2 <= radius**2, 4)

    # 5 cone: base (1, 1), radius 0.35, apex at z = 0.8; lateral surface (x^2 + y^2 = k^2 (h - z)^2)
    cx, cy, radius, height = 1.0, 1.0, 0.35, 0.8
    k2 = (radius / height) ** 2
    ox, oy, oz = o[0] - cx, o[1] - cy, o[2] - height
    a = dx**2 + dy**2 - k2 * d[..., 2] ** 2
    bq = 2 * (ox * dx + oy * dy - k2 * oz * d[..., 2])
    cq = ox**2 + oy**2 - k2 * oz**2
    disc = bq**2 - 4 * a * cq
    sq = np.sqrt(np.maximum(disc, 0))
    for sign in (-1, 1):
        t = (-bq + sign * sq) / (2 * np.where(np.abs(a) < eps, eps, a))
        z = o[2] + t * d[..., 2]
        best_t, best_id = _first_hit(best_t, best_id, t, (disc >= 0) & (z >= 0) & (z <= height), 5)
    return best_id


# ---------------------------------------------------------------- tests

def test_analytic_ground_truth_sanity():
    """The ray-caster itself: looking straight down at the sphere's centre hits the sphere."""
    cam = make_camera("a", look_at([-1, -1, 3], [-1, -1, 0], [0, 1, 0]), 64, 40)
    ids = toy_analytic_ids(cam)
    assert ids[cam.height // 2, cam.width // 2] == 2 and 1 in ids and 3 not in ids


def test_t2_1_sphere_centre_projects_to_the_right_pixel_and_is_red(toy_splat):
    # The camera aims at a point just beside the sphere, so the sphere is a little off-centre.
    # (Far off the axis, perspective shifts a sphere's outline away from its projected centre by
    # about r^2/d^2 x the off-axis distance, which would blur what this test checks.)
    cam = make_camera("a", look_at([3.0, -3.0, 1.5], [-0.7, -1.0, 0.4], [0, 0, 1]), 640, 60)
    p = cam.world_to_cam @ np.array([-1.0, -1.0, 0.4, 1.0])        # sphere centre in camera coordinates
    expected = (cam.K @ p[:3])[:2] / p[2]
    rgb, _ = render_rgb(toy_splat, [cam])
    image = rgb[0].cpu().numpy()
    red = (image[..., 0] > 0.6) & (image[..., 1] < 0.35) & (image[..., 2] < 0.35)
    assert red.sum() > 500, "the red sphere should be clearly visible"
    ys, xs = np.nonzero(red)
    measured = np.array([xs.mean() + 0.5, ys.mean() + 0.5])        # +0.5: pixel centres
    assert np.abs(measured - expected).max() < 1.0, f"{measured} vs {expected}"
    assert np.allclose(image[int(expected[1]), int(expected[0])], [0.9, 0.1, 0.1], atol=0.12)


def test_depth_matches_the_floor_distance(toy_splat):
    eye = np.array([0.0, -3.0, 2.0])
    cam = make_camera("a", look_at(eye, [0, 0, 0], [0, 0, 1]), 320, 70)
    depth, alpha = render_depth(toy_splat, [cam])
    assert alpha[0, 120, 160] > 0.9
    # The centre pixel looks at the origin, so its depth along the axis is the eye-origin distance.
    assert depth[0, 120, 160].item() == pytest.approx(np.linalg.norm(eye), rel=0.03)


def test_t2_2_values_equal_rgb_of_a_degree_zero_copy(toy50k, toy_splat):
    scene = toy50k[0]
    colours = (0.5 + SH_C0 * scene.sh[:, 0, :]).clamp(min=0)         # the DC colour, as the renderer computes it
    cams = [make_camera("a", look_at([0.5, -3.5, 2.0], [0, 0, 0.3], [0, 0, 1]), 320, 70),
            make_camera("b", look_at([-3, 2, 1.0], [0, 0, 0.3], [0, 0, 1]), 320, 70)]
    rgb0, alpha0 = render_rgb(toy_splat, cams, background=(0, 0, 0), sh_degree=0)
    values, alpha = render_values(toy_splat, cams, colours, background=0.0)
    assert (rgb0 - values).abs().max().item() < 1e-4
    assert (alpha0 - alpha).abs().max().item() < 1e-4


def test_t2_3_chunked_hundred_channels_equal_two_halves(toy_splat):
    gen = torch.Generator().manual_seed(0)
    values = torch.rand(len(toy_splat), 100, generator=gen).cuda()
    cam = [make_camera("a", look_at([1, -3.5, 2.0], [0, 0, 0.3], [0, 0, 1]), 320, 70)]
    whole, _ = render_values(toy_splat, cam, values, channel_chunk=64)       # 64 + 36
    first, _ = render_values(toy_splat, cam, values[:, :50], channel_chunk=50)
    second, _ = render_values(toy_splat, cam, values[:, 50:], channel_chunk=50)
    assert whole.shape[-1] == 100
    assert (whole - torch.cat([first, second], dim=-1)).abs().max().item() < 1e-5


def test_normalise_by_alpha_gives_the_average_value(toy_splat):
    cam = [make_camera("a", look_at([0, -3, 2.0], [0, 0, 0.3], [0, 0, 1]), 160, 70)]
    values = torch.full((len(toy_splat), 2), 0.25, device="cuda")
    plain, alpha = render_values(toy_splat, cam, values)
    normalised, _ = render_values(toy_splat, cam, values, normalise_by_alpha=True, background=-1.0)
    covered = alpha > 0.5
    assert torch.allclose(plain[covered], 0.25 * alpha[covered][:, None], atol=1e-4)   # premultiplied
    assert torch.allclose(normalised[covered], torch.full_like(normalised[covered], 0.25), atol=1e-3)
    assert (normalised[alpha < 1e-6] == -1.0).all()                                   # uncovered -> background


@pytest.fixture(scope="module")
def toy200k(toy_module, tmp_path_factory):
    """A denser toy scene (200,000 Gaussians) for T2.4; see DECISIONS.md D2.5."""
    from seg3d.io.ply import write_ply
    from seg3d.scene import SplatScene

    data, gt_ids, _ = toy_module.make_toy_scene(200_000, 0)
    path = tmp_path_factory.mktemp("toy200k") / "toy.ply"
    write_ply(path, data)
    return GpuSplat.from_scene(SplatScene.from_ply(path)), gt_ids


def test_t2_4_one_hot_ids_agree_with_the_analytic_ground_truth(toy200k):
    """Render one-hot object IDs, take the argmax per pixel, compare with exact ray-cast IDs.

    Gaussians are soft, so pixels within a few pixels of an object's outline can take the
    neighbour's label. With the 50k toy the all-pixel agreement is 97 to 98%, with 200k it is
    98.3 to 98.8%, and away from outlines it is above 99.9% either way (D2.5).
    """
    splat, gt_ids = toy200k
    ids = torch.as_tensor(gt_ids).long().cuda()
    one_hot = torch.nn.functional.one_hot(ids, num_classes=6).float()
    cams = [make_camera("a", look_at([0.0, -4.5, 3.2], [0, 0, 0.3], [0, 0, 1]), 960, 70),
            make_camera("b", look_at([4.0, 3.5, 2.5], [0, 0, 0.3], [0, 0, 1]), 960, 70),
            make_camera("c", look_at([-3.5, -3.5, 1.5], [0, 0, 0.3], [0, 0, 1]), 960, 70)]
    for cam in cams:
        image, alpha = render_values(splat, [cam], one_hot, normalise_by_alpha=True)
        predicted = image.argmax(dim=-1)[0].cpu().numpy()
        truth = toy_analytic_ids(cam)
        covered = (alpha[0].cpu().numpy() > 0.5) & (truth > 0)
        agree = (predicted[covered] == truth[covered]).mean()

        # Same comparison ignoring pixels within 6 px of a ground-truth outline.
        outline = np.zeros_like(truth, dtype=bool)
        outline[:-1] |= truth[:-1] != truth[1:]
        outline[:, :-1] |= truth[:, :-1] != truth[:, 1:]
        interior = covered & (distance_transform_edt(~outline) > 6)
        agree_interior = (predicted[interior] == truth[interior]).mean()
        print(f"camera {cam.id}: all covered pixels {agree:.4f}, away from outlines {agree_interior:.4f}")
        assert covered.sum() > 100_000
        assert agree >= 0.98, f"camera {cam.id}: only {agree:.3%} of covered pixels agree"
        assert agree_interior >= 0.999


@pytest.mark.scene
def test_t2_6_peak_gpu_memory_for_one_64_channel_view_of_rbb335():
    from seg3d.scene import SplatScene

    scene = SplatScene.from_ply(os.environ["SEG3D_SCENE"])
    splat = GpuSplat.from_scene(scene)
    del scene
    values = torch.rand(len(splat), 64, device="cuda")
    cam = [make_camera("a", look_at([0, 0, 0], [1, 0, 0], [0, -1, 0]), 960, 70)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    image, _ = render_values(splat, cam, values, channel_chunk=64)
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    print(f"peak GPU memory, one 960 px view, C=64: {peak_gb:.2f} GB")
    assert image.shape == (1, 720, 960, 64)
    assert peak_gb <= 10.0
