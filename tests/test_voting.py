"""T3.1: the gradient trick for voting weights equals a direct per-Gaussian computation.

The direct computation below re-implements what the rasteriser does, in plain numpy, for a
scene of 4 Gaussians: project each Gaussian to a 2D ellipse, then for every pixel blend the
Gaussians front to back and add each Gaussian's blending weight to the mask the pixel is in.
"""

import numpy as np
import pytest
import torch

from seg3d.cameras import look_at, make_camera
from seg3d.render import GpuSplat, render_values
from seg3d.voting import dense_weights, load_votes, mask_slice, save_votes, view_weights

pytestmark = pytest.mark.gpu

SIZE = 40  # pixels on the long side; small so the weight sums stay small and float32 is accurate


def quat_to_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def four_gaussian_scene():
    rng = np.random.default_rng(3)
    means = np.array([[0.0, 0.0, 0.0], [0.15, 0.05, -0.4], [-0.2, 0.1, 0.5], [0.05, -0.15, 1.0]])
    quats = rng.normal(size=(4, 4))
    scales = rng.uniform(0.08, 0.2, size=(4, 3))
    opacities = np.array([0.8, 0.6, 0.7, 0.9])
    cam = make_camera("t", look_at([0, 0, -3.0], [0, 0, 0], [0, 1, 0]), SIZE, 60)
    return means, quats, scales, opacities, cam


def to_gpu(means, quats, scales, opacities):
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device="cuda")
    return GpuSplat(means=f(means), quats=f(quats), scales=f(scales), opacities=f(opacities),
                    sh=torch.zeros(4, 1, 3, device="cuda"), sh_degree=0)


def direct_weights(means, quats, scales, opacities, cam, ids):
    """W[i, k] by brute force, following gsplat's rules (documented in its rasteriser):
    2D covariance = J R Sigma R^T J^T + 0.3 I; alpha = min(0.999, opacity * exp(-sigma));
    alphas below 1/255 are skipped; blending stops before T would drop to 1e-4 or less."""
    R_cam, t_cam = cam.world_to_cam[:3, :3], cam.world_to_cam[:3, 3]
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    n = len(means)
    mean2d, conic, depth = np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros(n)
    for i in range(n):
        p = R_cam @ means[i] + t_cam
        depth[i] = p[2]
        mean2d[i] = [fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]
        J = np.array([[fx / p[2], 0, -fx * p[0] / p[2] ** 2], [0, fy / p[2], -fy * p[1] / p[2] ** 2]])
        R_g = quat_to_matrix(quats[i])
        cov3d = R_g @ np.diag(scales[i] ** 2) @ R_g.T
        cov2d = J @ R_cam @ cov3d @ R_cam.T @ J.T + 0.3 * np.eye(2)
        conic[i] = np.linalg.inv(cov2d)

    order = np.argsort(depth)                              # front to back
    W = np.zeros((n, int(ids.max()) + 1))
    for y in range(cam.height):
        for x in range(cam.width):
            d_pixel = np.array([x + 0.5, y + 0.5])
            T = 1.0
            for i in order:
                d = d_pixel - mean2d[i]
                sigma = 0.5 * d @ conic[i] @ d
                alpha = min(0.999, opacities[i] * np.exp(-sigma))
                if alpha < 1 / 255:
                    continue
                if T * (1 - alpha) <= 1e-4:
                    break
                W[i, ids[y, x]] += alpha * T
                T *= 1 - alpha
    return W


def test_t3_1_gradient_weights_equal_the_direct_computation():
    means, quats, scales, opacities, cam = four_gaussian_scene()
    ids = np.zeros((cam.height, cam.width), dtype=np.uint16)
    ids[:, : cam.width // 2] = 1                           # left half: mask 1
    ids[: cam.height // 3, cam.width // 2:] = 2            # top right: mask 2; the rest stays 0 (no mask)

    votes = view_weights(to_gpu(means, quats, scales, opacities), cam, ids, eps=0.0)
    gradient_W = dense_weights(votes, 4)
    direct_W = direct_weights(means, quats, scales, opacities, cam, ids)

    assert gradient_W.shape == direct_W.shape == (4, 3)
    assert direct_W.sum() > 20                             # the test is not trivially comparing zeros
    assert np.abs(gradient_W - direct_W).max() < 1e-4, np.abs(gradient_W - direct_W).max()
    print("max abs difference", np.abs(gradient_W - direct_W).max(), "largest weight", direct_W.max())


def test_weights_add_up_to_the_alpha_image():
    """Summed over all Gaussians and all masks (including 'no mask'), the weights are the total alpha."""
    means, quats, scales, opacities, cam = four_gaussian_scene()
    ids = np.random.default_rng(0).integers(0, 4, size=(cam.height, cam.width)).astype(np.uint16)
    splat = to_gpu(means, quats, scales, opacities)
    votes = view_weights(splat, cam, ids, eps=0.0)
    values = torch.ones(4, 1, device="cuda")
    _, alpha = render_values(splat, [cam], values)
    assert dense_weights(votes, 4).sum() == pytest.approx(alpha.sum().item(), rel=1e-4)


def test_eps_drops_small_weights_and_chunking_changes_nothing():
    means, quats, scales, opacities, cam = four_gaussian_scene()
    ids = np.zeros((cam.height, cam.width), dtype=np.uint16)
    ids[:, 10:] = 1
    ids[:, 25:] = 2
    ids[:, 35:] = 3
    splat = to_gpu(means, quats, scales, opacities)
    full = dense_weights(view_weights(splat, cam, ids, eps=0.0, channel_chunk=64), 4)
    chunked = dense_weights(view_weights(splat, cam, ids, eps=0.0, channel_chunk=2), 4)  # 4 channels in 2 chunks
    assert np.abs(full - chunked).max() < 1e-5

    eps = 0.5
    thresholded = dense_weights(view_weights(splat, cam, ids, eps=eps, channel_chunk=64), 4)
    assert np.array_equal(thresholded != 0, full >= eps)   # exactly the entries at or above eps survive
    assert (thresholded[thresholded != 0] >= eps).all()


def test_sparse_slices_and_file_round_trip(tmp_path):
    means, quats, scales, opacities, cam = four_gaussian_scene()
    ids = np.zeros((cam.height, cam.width), dtype=np.uint16)
    ids[:, 20:] = 1
    votes = view_weights(to_gpu(means, quats, scales, opacities), cam, ids, eps=1e-3)
    assert votes["gauss"].dtype == np.int32 and votes["mask"].dtype == np.uint16
    assert votes["offsets"][0] == 0 and votes["offsets"][-1] == len(votes["gauss"])
    assert (np.diff(votes["mask"].astype(int)) >= 0).all()              # sorted by mask
    g, w = mask_slice(votes, 1)
    assert (votes["mask"][votes["offsets"][1]:votes["offsets"][2]] == 1).all() and len(g) == len(w) > 0

    save_votes(tmp_path / "v.npz", votes)
    back = load_votes(tmp_path / "v.npz")
    assert all(np.array_equal(votes[k], back[k]) for k in votes)
    assert [p.name for p in tmp_path.iterdir()] == ["v.npz"]
