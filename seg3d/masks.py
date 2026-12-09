"""SAM 2 automatic masks on rendered views: generate, flatten to one ID map, cache.

For every rendered colour view, SAM 2's automatic mask generator proposes many object masks
(it lays a grid of points over the image and segments around each). Masks overlap, for
example a table and the teapot standing on it, but later stages want ONE label per pixel.
So the masks are painted onto a blank ID map from the LARGEST to the SMALLEST: where two
masks overlap, the smaller one ends up on top. A mask that has fewer than `min_pixels`
visible pixels left after painting is dropped, and the survivors are numbered 1..K
(0 = no mask). Mask granularity is a likely ablation factor (SPEC 3a).

The GPU holds only one big thing at a time: first every view is rendered with the splat on
the GPU, then the splat is freed, and only then is SAM 2 loaded. Results are cached one file
per view (`masks/<view_id>.npz`), written atomically, so a run that is killed can be started
again and only does the views that are missing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]

# Config name -> the model file that ships inside the sam2 package.
MODEL_CONFIGS = {
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
}
META_COLUMNS = ["visible_pixels", "predicted_iou", "stability_score", "mask_pixels"]


def checkpoint_path(cfg) -> Path:
    """Where the checkpoint for `masks.model` is expected: <checkpoint_dir>/<model>.pt."""
    return REPO_ROOT / cfg.masks.checkpoint_dir / f"{cfg.masks.model}.pt"


def build_generator(cfg, device: str = "cuda"):
    """Load SAM 2 and wrap it in the automatic mask generator with the configured settings."""
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    if cfg.masks.model not in MODEL_CONFIGS:
        raise ValueError(f"Unknown masks.model '{cfg.masks.model}'; choose from {sorted(MODEL_CONFIGS)}")
    ckpt = checkpoint_path(cfg)
    if not ckpt.exists():
        raise FileNotFoundError(f"SAM 2 checkpoint not found: {ckpt} (see README / DECISIONS.md D3.1)")
    model = build_sam2(MODEL_CONFIGS[cfg.masks.model], str(ckpt), device=device)
    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=cfg.masks.points_per_side,
        pred_iou_thresh=cfg.masks.pred_iou_thresh,
        stability_score_thresh=cfg.masks.stability_score_thresh,
        min_mask_region_area=cfg.masks.min_mask_region_area,
    )


def paint_masks(masks: list[dict], shape: tuple[int, int], min_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    """Flatten overlapping masks into one uint16 ID map and a table of per-mask numbers.

    `masks` are SAM 2 result dicts with a boolean `segmentation` (H, W), `predicted_iou` and
    `stability_score`. Painting order is by area, largest first (ties keep SAM's order), so a
    smaller mask overwrites a larger one. Returns (ids (H, W) uint16 with 0 = no mask, and
    meta (K, 4) float32 with columns META_COLUMNS, one row per surviving mask, row k = ID k+1).
    """
    areas = [int(m["segmentation"].sum()) for m in masks]
    order = sorted(range(len(masks)), key=lambda i: -areas[i])  # sorted() is stable

    painted = np.zeros(shape, dtype=np.uint16)
    for rank, i in enumerate(order, start=1):
        painted[masks[i]["segmentation"]] = rank

    visible = np.bincount(painted.ravel(), minlength=len(masks) + 1)
    keep = [rank for rank in range(1, len(masks) + 1) if visible[rank] >= min_pixels]

    # Renumber the survivors 1..K. Pixels of dropped masks become 0 (no mask).
    lookup = np.zeros(len(masks) + 1, dtype=np.uint16)
    lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.uint16)
    ids = lookup[painted]

    meta = np.zeros((len(keep), len(META_COLUMNS)), dtype=np.float32)
    for row, rank in enumerate(keep):
        m = masks[order[rank - 1]]
        meta[row] = [visible[rank], m["predicted_iou"], m["stability_score"], areas[order[rank - 1]]]
    return ids, meta


def save_mask_file(path: Path, ids: np.ndarray, meta: np.ndarray) -> None:
    """Write one view's masks. Goes to a temporary file first and is then renamed, so an
    interrupted run never leaves a half-written file that looks finished."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, ids=ids, meta=meta, meta_columns=np.array(META_COLUMNS))
    os.replace(tmp, path)


def load_mask_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as f:
        return f["ids"], f["meta"]


def overlay_image(rgb: np.ndarray, ids: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """The view with each mask tinted a random (but fixed per ID) colour, for eyeballing."""
    palette = np.random.default_rng(1234).integers(40, 255, size=(int(ids.max()) + 1, 3))
    palette[0] = 0
    tint = palette[ids]
    blended = np.where((ids > 0)[..., None], (1 - alpha) * rgb + alpha * tint, rgb)
    return Image.fromarray(blended.astype(np.uint8))


def run_masks(view_paths: dict[str, Path], out_dir: Path, make_generator: Callable, min_pixels: int,
              overlays: bool = True, log: Callable[[str], None] = print) -> dict:
    """Run mask generation on every view that does not yet have a cached result.

    view_paths      {view_id: path of the rendered RGB image}
    make_generator  called once, only if there is work to do, and returns an object with
                    `.generate(rgb_uint8)` giving SAM 2 result dicts (so tests can pass a fake)
    Writes out_dir/masks/<id>.npz and, with `overlays`, out_dir/overlays/<id>.jpg.
    Returns counts: how many views were skipped (already cached) and how many were generated.
    """
    masks_dir, overlay_dir = out_dir / "masks", out_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    if overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    todo = [vid for vid in view_paths if not (masks_dir / f"{vid}.npz").exists()]
    skipped = len(view_paths) - len(todo)
    if skipped:
        log(f"{skipped} of {len(view_paths)} views already have masks cached; skipping them")

    generator = make_generator() if todo else None
    for n, vid in enumerate(todo, start=1):
        rgb = np.asarray(Image.open(view_paths[vid]).convert("RGB"))
        masks = generator.generate(rgb)
        ids, meta = paint_masks(masks, rgb.shape[:2], min_pixels)
        save_mask_file(masks_dir / f"{vid}.npz", ids, meta)
        if overlays:
            overlay_image(rgb, ids).save(overlay_dir / f"{vid}.jpg", quality=88)
        log(f"[{n}/{len(todo)}] {vid}: SAM proposed {len(masks)} masks, kept {len(ids_unique(ids))}")
    return {"n_views": len(view_paths), "skipped_cached": skipped, "generated": len(todo)}


def ids_unique(ids: np.ndarray) -> np.ndarray:
    """The mask IDs present in an ID map (without 0)."""
    found = np.unique(ids)
    return found[found > 0]


def summarise_cached(out_dir: Path, view_ids: list[str]) -> dict:
    """Masks-per-view and coverage statistics over the cached results (for metrics.json)."""
    counts, covered = [], []
    for vid in view_ids:
        ids, meta = load_mask_file(out_dir / "masks" / f"{vid}.npz")
        counts.append(len(meta))
        covered.append(float((ids > 0).mean()))
    counts = np.array(counts)
    return {
        "n_views": len(view_ids),
        "masks_per_view": {"mean": round(float(counts.mean()), 2), "min": int(counts.min()),
                           "median": float(np.median(counts)), "max": int(counts.max())},
        "mean_fraction_of_pixels_in_a_mask": round(float(np.mean(covered)), 4),
    }
