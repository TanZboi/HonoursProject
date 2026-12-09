"""gsplat wrappers: render colour, depth, alpha, and any per-Gaussian value as an image.

A splat is drawn by projecting every Gaussian onto the image and blending them front to
back. Pixel colour = sum_i  c_i * w_i, where w_i = alpha_i * prod_{j in front}(1 - alpha_j)
is how much Gaussian i contributes to that pixel. gsplat does this on the GPU. Because the
sum is linear in c_i, ANY per-Gaussian number can take the place of colour: object IDs,
learned features, masks. That is how `render_values` works (and how voting in M3 works).

The splat file stores raw numbers: opacity is a logit and scale is a log. The activations
(sigmoid, exp) are applied here, in `GpuSplat.from_scene`, and nowhere else. The scene's
stored values are never changed. Quaternions are normalised by gsplat itself.

Output convention: gsplat returns values already multiplied by alpha ("premultiplied"),
where alpha = sum_i w_i is how much of the pixel the splat covers. A background is added
by us: pixel = value + (1 - alpha) * background. (gsplat 1.5.3's own `backgrounds` option
fails in its default packed mode, so we do not use it.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

NEAR_PLANE = 0.01  # Gaussians closer to the camera than this (in scene units) are dropped


@dataclass
class GpuSplat:
    """Activated Gaussians on the GPU, ready for gsplat. Built once, reused for every render."""

    means: Tensor        # (N,3)
    quats: Tensor        # (N,4) not normalised; gsplat does that
    scales: Tensor       # (N,3) = exp(stored log scale)
    opacities: Tensor    # (N,)  = sigmoid(stored logit), in 0..1
    sh: Tensor           # (N,K,3)
    sh_degree: int

    @classmethod
    def from_scene(cls, scene, device: str = "cuda") -> "GpuSplat":
        return cls(
            means=scene.means.to(device),
            quats=scene.quats.to(device),
            scales=torch.exp(scene.log_scales.to(device)),
            opacities=torch.sigmoid(scene.opacity_logit.to(device)),
            sh=scene.sh.to(device),
            sh_degree=scene.sh_degree,
        )

    @property
    def device(self) -> torch.device:
        return self.means.device

    def __len__(self) -> int:
        return self.means.shape[0]


def camera_tensors(cams: Sequence, device) -> tuple[Tensor, Tensor]:
    """Stack cameras into gsplat's `viewmats` (C,4,4) and `Ks` (C,3,3)."""
    viewmats = torch.as_tensor(np.stack([c.world_to_cam for c in cams]), dtype=torch.float32, device=device)
    Ks = torch.as_tensor(np.stack([c.K for c in cams]), dtype=torch.float32, device=device)
    return viewmats, Ks


def _rasterize(splat: GpuSplat, cams: Sequence, colors: Tensor, sh_degree: int | None,
               render_mode: str, max_batch: int) -> tuple[Tensor, Tensor]:
    """Call gsplat for all cameras, `max_batch` at a time. Returns (premultiplied, alpha)."""
    from gsplat import rasterization

    sizes = {(c.width, c.height) for c in cams}
    if len(sizes) != 1:
        raise ValueError(f"All cameras in one call must have the same size, got {sizes}")
    width, height = sizes.pop()

    outputs, alphas = [], []
    for start in range(0, len(cams), max_batch):
        viewmats, Ks = camera_tensors(cams[start:start + max_batch], splat.device)
        out, alpha, _ = rasterization(
            splat.means, splat.quats, splat.scales, splat.opacities, colors, viewmats, Ks,
            width, height, sh_degree=sh_degree, render_mode=render_mode, near_plane=NEAR_PLANE,
        )
        outputs.append(out)
        alphas.append(alpha)
    return torch.cat(outputs), torch.cat(alphas)


def render_rgb(splat: GpuSplat, cams: Sequence, background: Sequence[float] = (1.0, 1.0, 1.0),
               sh_degree: int | None = None, max_batch: int = 1) -> tuple[Tensor, Tensor]:
    """Colour images using the stored spherical harmonics.

    Returns rgb (C,H,W,3) in 0..1 with the background added, and alpha (C,H,W).
    `sh_degree` lowers the SH degree used (e.g. 0 = flat colour); default is the stored degree.
    """
    degree = splat.sh_degree if sh_degree is None else sh_degree
    rgb, alpha = _rasterize(splat, cams, splat.sh, degree, "RGB", max_batch)
    bg = torch.as_tensor(background, dtype=rgb.dtype, device=rgb.device)
    return (rgb + (1 - alpha) * bg).clamp(0, 1), alpha[..., 0]


def render_depth(splat: GpuSplat, cams: Sequence, max_batch: int = 1) -> tuple[Tensor, Tensor]:
    """Expected depth (distance along the viewing axis) and alpha, both (C,H,W).

    Expected depth = sum_i w_i * z_i / sum_i w_i, the blend-weighted average depth. Pixels
    nothing covers (alpha ~ 0) get depth 0, so use alpha to mask them.
    """
    # Flat colour is passed only because gsplat needs some; the RGB part is thrown away.
    out, alpha = _rasterize(splat, cams, splat.sh[:, :1], 0, "RGB+ED", max_batch)
    return out[..., 3], alpha[..., 0]


def render_values(splat: GpuSplat, cams: Sequence, values: Tensor | np.ndarray,
                  background: float = 0.0, normalise_by_alpha: bool = False,
                  channel_chunk: int = 64, max_batch: int = 1) -> tuple[Tensor, Tensor]:
    """Render an arbitrary per-Gaussian tensor `values` of shape (N, Ch) as images.

    Returns (C,H,W,Ch) and alpha (C,H,W). Channels are rendered `channel_chunk` at a time
    and joined, so Ch can be larger than what fits on the GPU at once. The result is
    alpha-premultiplied (value * coverage) plus `background` * (1 - alpha). With
    `normalise_by_alpha` it is divided by alpha instead, giving the blend-weighted average
    value of the covered pixels; uncovered pixels (alpha ~ 0) are set to `background`.

    Autograd works through this function (needed for the voting in M3).
    """
    values = torch.as_tensor(values, dtype=torch.float32, device=splat.device)
    if values.ndim == 1:
        values = values[:, None]
    if values.shape[0] != len(splat):
        raise ValueError(f"values has {values.shape[0]} rows but the splat has {len(splat)} Gaussians")

    pieces = []
    alpha = None
    for start in range(0, values.shape[1], channel_chunk):
        chunk = values[:, start:start + channel_chunk].contiguous()
        out, alpha = _rasterize(splat, cams, chunk, None, "RGB", max_batch)
        pieces.append(out)
    image = torch.cat(pieces, dim=-1)

    if normalise_by_alpha:
        covered = alpha > 1e-6
        image = torch.where(covered, image / alpha.clamp_min(1e-6), torch.full_like(image, background))
    else:
        image = image + (1 - alpha) * background
    return image, alpha[..., 0]
