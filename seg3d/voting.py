"""Weighted voting of 2D masks onto Gaussians (baseline, part 3b); merging comes in 3c.

For one view with mask ID map M (pixel -> mask number, 0 = no mask) we want, for every
Gaussian i and mask k,

    W[i, k] = sum over pixels p with M(p) = k of  w_i(p)

where w_i(p) is the blending weight of Gaussian i at pixel p (its opacity there times the
light that still gets through the Gaussians in front of it). It is exact: it includes size,
opacity and occlusion, so a big Gaussian hidden behind a wall gets nothing.

gsplat gives this for free through autograd. A pixel's value is  sum_i w_i(p) * v_i  for
per-Gaussian values v_i, so for the loss  L = sum_p onehot_k(p) * pixel_value(p)  we get
dL/dv_i = sum_p onehot_k(p) * w_i(p) = W[i, k]. So: render zero values that need gradients,
multiply the image by the one-hot masks, sum, and call backward(). The gradient IS W.

Channel 0 is the "no mask" pixels, so W[i, 0] says how much of Gaussian i landed on pixels
SAM left unmasked. That tells "not seen" (all weights ~ 0) from "seen, but outside every
mask". The (N, K+1) matrix is far too big to keep dense (4.6M x 100), so the channels are
handled 64 at a time and only weights above `eps` are kept, as a sparse list.

Per-view result (saved as votes/<view_id>.npz, sorted by mask then Gaussian):
    gauss    int32  Gaussian index
    mask     uint16 mask number (0 = no mask)
    weight   float32
    offsets  int64  offsets[k]:offsets[k+1] is the slice belonging to mask k
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from seg3d.render import GpuSplat, render_values


def view_weights(splat: GpuSplat, cam, ids: np.ndarray, eps: float, channel_chunk: int = 64) -> dict:
    """Voting weights W[i, k] for one view, as sparse lists (see the module docstring).

    ids is the (H, W) uint16 mask ID map for this camera. Only entries >= eps are kept.
    """
    n_masks = int(ids.max())
    ids_t = torch.as_tensor(ids.astype(np.int64), device=splat.device)  # (H, W)
    gauss_parts, mask_parts, weight_parts = [], [], []

    for start in range(0, n_masks + 1, channel_chunk):        # channels 0 .. n_masks
        stop = min(start + channel_chunk, n_masks + 1)
        channels = torch.arange(start, stop, device=splat.device)
        onehot = (ids_t[..., None] == channels).float()        # (H, W, C): 1 where the pixel is in that mask

        # Zero values; they only exist so that gsplat can tell us how the image depends on them.
        values = torch.zeros(len(splat), stop - start, device=splat.device, requires_grad=True)
        image, _ = render_values(splat, [cam], values, channel_chunk=channel_chunk)
        (image[0] * onehot).sum().backward()
        grad = values.grad                                     # (N, C) = W[:, start:stop]

        rows, cols = torch.nonzero(grad >= eps, as_tuple=True)  # keep only the sizeable weights
        gauss_parts.append(rows.int().cpu())
        mask_parts.append((cols + start).to(torch.int32).cpu())
        weight_parts.append(grad[rows, cols].cpu())
        del values, image, grad, onehot                        # free the big (N, C) tensors before the next chunk

    gauss = torch.cat(gauss_parts).numpy()
    mask = torch.cat(mask_parts).numpy()
    weight = torch.cat(weight_parts).numpy().astype(np.float32)

    order = np.lexsort((gauss, mask))                          # by mask, then by Gaussian
    gauss, mask, weight = gauss[order], mask[order], weight[order]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(mask, minlength=n_masks + 1))]).astype(np.int64)
    return {"gauss": gauss.astype(np.int32), "mask": mask.astype(np.uint16), "weight": weight,
            "offsets": offsets, "n_gaussians": np.int64(len(splat))}


def save_votes(path: Path, votes: dict) -> None:
    """Write one view's weights (temporary file, then rename, so a killed run leaves no half file)."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **votes)
    os.replace(tmp, path)


def load_votes(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def mask_slice(votes: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(Gaussian indices, weights) of mask k in one view's votes."""
    a, b = votes["offsets"][k], votes["offsets"][k + 1]
    return votes["gauss"][a:b], votes["weight"][a:b]


def dense_weights(votes: dict, n_gaussians: int) -> np.ndarray:
    """The (N, K+1) weight matrix as a dense array. Only for tests and tiny scenes."""
    n_cols = len(votes["offsets"]) - 1
    dense = np.zeros((n_gaussians, n_cols), dtype=np.float64)
    dense[votes["gauss"], votes["mask"].astype(np.int64)] = votes["weight"]
    return dense
