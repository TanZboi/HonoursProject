"""Measure opacity and view statistics on a real splat, to choose the M2 thresholds.

Writes measurements.json and a "coverage ladder" image (candidate views sorted by mean
alpha, so you can see where good views turn into bad ones) into the output folder.
Usage:  python scripts/measure_m2.py data/rbb335.ply --up=-y
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg3d.cameras import (interior_candidates, make_camera, orbit_candidates, filter_stats,  # noqa: E402
                           scene_geometry, target_points)
from seg3d.config import load_config  # noqa: E402
from seg3d.render import GpuSplat, render_rgb  # noqa: E402
from seg3d.scene import SplatScene  # noqa: E402

THRESHOLDS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
PERCENTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def percentiles(values: np.ndarray) -> dict:
    return {f"p{p}": round(float(np.percentile(values, p)), 4) for p in PERCENTILES}


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure opacity and view statistics (M2 thresholds).")
    parser.add_argument("splat", type=Path)
    parser.add_argument("--up", default=None, help="up vector as x, -y, z ... (write negatives as --up=-y)")
    parser.add_argument("--n-interior", type=int, default=400)
    parser.add_argument("--n-orbit", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/m2-measure"))
    args = parser.parse_args()

    overrides = []
    if args.up:
        sign = -1 if args.up.startswith("-") else 1
        vec = [0, 0, 0]
        vec["xyz".index(args.up.lstrip("-+"))] = sign
        overrides.append(f"scene.up={vec}")
    cfg = load_config(None, overrides)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scene = SplatScene.from_ply(args.splat)
    splat = GpuSplat.from_scene(scene)
    geom = scene_geometry(scene, cfg)
    rng = np.random.default_rng(cfg.seed)
    result: dict = {"up": geom.up.tolist(), "box_lo": geom.lo.tolist(), "box_hi": geom.hi.tolist(),
                    "room_height": geom.room_height}

    # --- 1. Opacity of the Gaussians inside the robust box ---
    opacity = torch.sigmoid(scene.opacity_logit).numpy()
    local = scene.means.numpy().astype(np.float64) @ geom.frame.T
    inside = ((local >= geom.lo) & (local <= geom.hi)).all(axis=1)
    result["n_gaussians"] = int(len(opacity))
    result["n_inside_box"] = int(inside.sum())
    result["opacity_inside_box_percentiles"] = percentiles(opacity[inside])
    result["count_above_threshold_inside_box"] = {str(t): int((opacity[inside] > t).sum()) for t in THRESHOLDS}
    top10 = float(np.quantile(opacity[inside], 0.9))
    top5 = float(np.quantile(opacity[inside], 0.95))
    result["opacity_of_top_10_percent_inside_box"] = round(top10, 4)
    result["opacity_of_top_5_percent_inside_box"] = round(top5, 4)

    # --- 2. Filter statistics of candidate views (nothing rejected yet) ---
    targets = target_points(scene, geom, cfg, rng)
    views = (interior_candidates(geom, cfg, rng, args.n_interior)[: args.n_interior]
             + orbit_candidates(geom, cfg, rng, args.n_orbit, targets))
    kinds = ["interior"] * min(args.n_interior, len(views) - args.n_orbit) + ["orbit"] * args.n_orbit
    stats = filter_stats(splat, views, geom, cfg, progress=print)
    for key, values in stats.items():
        result[key + "_percentiles"] = percentiles(values)
        for kind in ("interior", "orbit"):
            sel = np.array([k == kind for k in kinds])
            result[f"{key}_percentiles_{kind}"] = percentiles(values[sel])
    result["pass_counts_by_min_coverage"] = {str(t): int((stats["coverage"] >= t).sum())
                                             for t in [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]}
    result["n_candidates"] = len(views)

    # --- 3. Coverage ladder: 15 views from lowest to highest mean alpha ---
    order = np.argsort(stats["coverage"])
    picks = order[np.linspace(0, len(order) - 1, 15).astype(int)]
    tiles = []
    for i in picks:
        cam = make_camera("m", views[i], 320, cfg.cameras.fov_deg)
        rgb, _ = render_rgb(splat, [cam])
        tile = Image.fromarray((rgb[0].cpu().numpy() * 255).round().astype(np.uint8))
        ImageDraw.Draw(tile).text((4, 4), f"cov {stats['coverage'][i]:.2f} near {stats['near_fraction'][i]:.2f} "
                                          f"mass {stats['centre_mass'][i]:.0f}", fill=(255, 0, 0))
        tiles.append(tile)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (5 * w, 3 * h), "white")
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % 5) * w, (k // 5) * h))
    sheet.save(args.out_dir / "coverage_ladder.jpg", quality=88)

    with open(args.out_dir / "measurements.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
