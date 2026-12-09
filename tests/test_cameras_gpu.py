"""M2 camera-generator tests (T2.5) on the toy scene (GPU) and RBB-335 (needs SEG3D_SCENE)."""

import os

import numpy as np
import pytest
import torch

from seg3d.cameras import coverage_counts, depth_test_counts, generate_cameras, scene_geometry
from seg3d.config import load_config
from seg3d.render import GpuSplat, render_depth
from seg3d.scene import SplatScene

pytestmark = pytest.mark.gpu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def high_opacity_indices(scene, cfg) -> np.ndarray:
    """The top `target_top_fraction` of Gaussians by opacity among those inside the robust box."""
    geom = scene_geometry(scene, cfg)
    opacity = torch.sigmoid(scene.opacity_logit).numpy()
    local = scene.means.numpy().astype(np.float64) @ geom.frame.T
    inside = ((local >= geom.lo) & (local <= geom.hi)).all(axis=1)
    threshold = np.quantile(opacity[inside], 1 - cfg.cameras.target_top_fraction)
    return np.flatnonzero(inside & (opacity >= threshold))


def recheck_filter_rules(splat, scene, cams, cfg):
    """Re-measure the three filter rules for every selected camera, written separately from
    cameras.filter_stats so the test is not just the generator agreeing with itself."""
    geom = scene_geometry(scene, cfg)
    c = cfg.cameras
    for cam in cams:
        small = cam.resized(c.filter_long_side)
        depth, alpha = render_depth(splat, [small])
        assert alpha.mean().item() >= c.min_coverage, f"{cam.id}: looks into empty space"
        pixels_too_close = ((alpha >= 0.5) & (depth < c.min_depth * geom.room_height)).float().mean().item()
        assert pixels_too_close <= c.max_near_fraction, f"{cam.id}: inside a wall or object"
        eye = torch.as_tensor(cam.position, dtype=torch.float32, device="cuda")
        distance = (splat.means - eye).norm(dim=1)
        mass = splat.opacities[distance < c.centre_radius * geom.room_height].sum().item()
        assert mass <= c.max_centre_mass, f"{cam.id}: camera sits inside dense Gaussians"


def test_t2_5_toy_cameras_pass_the_filter_and_cover_the_scene(toy50k, toy_splat):
    scene = toy50k[0]
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "toy.yaml"))
    cams, report = generate_cameras(scene, toy_splat, cfg, log=lambda m: None)
    print(report)
    assert len(cams) == cfg.cameras.n_views and report["shortfall"] == {"interior": 0, "orbit": 0}

    recheck_filter_rules(toy_splat, scene, cams, cfg)

    subset = torch.as_tensor(high_opacity_indices(scene, cfg)).cuda()
    counts = coverage_counts(toy_splat, cams, cfg.voting.eps)[subset]
    covered = (counts >= 3).float().mean().item()
    depth_covered = (depth_test_counts(toy_splat, cams, subset) >= 3).float().mean().item()
    print(f"toy: {len(subset)} high-opacity Gaussians, {covered:.1%} seen in >= 3 of {len(cams)} views "
          f"(weight rule); {depth_covered:.1%} by the strict depth test")
    assert covered >= 0.90


def test_cameras_are_reproducible_and_depend_on_the_seed(toy50k, toy_splat):
    scene = toy50k[0]
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "toy.yaml"), ["cameras.n_views=12"])
    a, _ = generate_cameras(scene, toy_splat, cfg, seed=3, log=lambda m: None)
    b, _ = generate_cameras(scene, toy_splat, cfg, seed=3, log=lambda m: None)
    c, _ = generate_cameras(scene, toy_splat, cfg, seed=4, log=lambda m: None)
    assert all(np.array_equal(x.world_to_cam, y.world_to_cam) for x, y in zip(a, b))
    assert not all(np.array_equal(x.world_to_cam, y.world_to_cam) for x, y in zip(a, c))


def test_heldout_views_are_excluded(toy50k, toy_splat):
    scene = toy50k[0]
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "toy.yaml"), ["cameras.n_views=20"])
    cams, _ = generate_cameras(scene, toy_splat, cfg, log=lambda m: None)
    held = [type(cams[0])("h", cams[0].K, cams[0].world_to_cam, cams[0].width, cams[0].height, "heldout")]
    again, report = generate_cameras(scene, toy_splat, cfg, heldout=held, log=lambda m: None)
    for cam in again:
        close = np.linalg.norm(cam.position - held[0].position) < cfg.cameras.exclude_radius
        aligned = cam.direction @ held[0].direction > np.cos(np.radians(cfg.cameras.exclude_angle_deg))
        assert not (close and aligned)


@pytest.mark.scene
def test_t2_5_real_scene_cameras_pass_the_filter_and_cover_the_scene():
    scene = SplatScene.from_ply(os.environ["SEG3D_SCENE"])
    splat = GpuSplat.from_scene(scene)
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "rbb335.yaml"), ["cameras.n_views=100"])
    cams, report = generate_cameras(scene, splat, cfg, log=print)
    print(report)
    assert len(cams) == 100

    recheck_filter_rules(splat, scene, cams, cfg)

    subset = torch.as_tensor(high_opacity_indices(scene, cfg)).cuda()
    all_counts = coverage_counts(splat, cams, cfg.voting.eps)
    counts = all_counts[subset]
    covered = (counts >= 3).float().mean().item()
    print(f"RBB-335: {len(subset):,} high-opacity Gaussians, {covered:.1%} seen in >= 3 of {len(cams)} views, "
          f"{(counts >= 1).float().mean().item():.1%} in >= 1; all Gaussians in >= 3: "
          f"{(all_counts >= 3).float().mean().item():.1%}")
    for tol in (0.05, 0.2, 0.5):   # the spec's literal depth test, for the record (D2.6)
        print(f"  strict depth test, tolerance {tol}: "
              f"{(depth_test_counts(splat, cams, subset, depth_tolerance=tol) >= 3).float().mean().item():.1%}")
    assert covered >= 0.90


def test_coverage_report_on_toy(toy50k, toy_splat, tmp_path):
    from seg3d.cameras import coverage_detail, coverage_maps, coverage_report

    scene = toy50k[0]
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "toy.yaml"))
    geom = scene_geometry(scene, cfg)
    cams, _ = generate_cameras(scene, toy_splat, cfg, log=lambda m: None)
    report, counts = coverage_report(scene, toy_splat, cams, geom, cfg, cfg.voting.eps)

    shares = report["all"]
    assert shares["at_least_1"] >= shares["at_least_2"] >= shares["at_least_3"] >= shares["at_least_5"] >= shares["at_least_10"]
    assert report["n_views"] == len(cams) and counts.max() <= len(cams)
    assert 0 <= report["view_spread_R_for_gaussians_seen_at_least_twice"]["median"] <= 1.0
    # the counts agree with the simpler counting function used by T2.5
    assert (coverage_counts(toy_splat, cams, cfg.voting.eps).cpu().numpy() == counts).all()
    coverage_maps(scene, counts, geom, tmp_path / "cov")
    assert (tmp_path / "cov_topdown.png").exists() and (tmp_path / "cov_side.png").exists()


def test_view_spread_is_one_for_identical_views_and_small_for_surrounding_views(toy_splat):
    from seg3d.cameras import coverage_detail, look_at, make_camera

    same = [make_camera(f"s{i}", look_at([0, -4, 2.5], [0, 0, 0.3], [0, 0, 1]), 160, 70) for i in range(3)]
    counts, spread = coverage_detail(toy_splat, same)
    seen = counts == 3
    assert seen.sum() > 1000 and torch.allclose(spread[seen], torch.ones_like(spread[seen]), atol=1e-4)

    ring = [make_camera(f"r{i}", look_at([4 * np.cos(a), 4 * np.sin(a), 2.5], [0, 0, 0.3], [0, 0, 1]), 160, 70)
            for i, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False))]
    counts, spread = coverage_detail(toy_splat, ring)
    floor_centre = counts >= 6
    assert floor_centre.sum() > 100 and spread[floor_centre].mean().item() < 0.6
