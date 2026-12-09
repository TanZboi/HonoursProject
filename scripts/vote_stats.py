"""Describe the per-view voting weights in a run folder (what part 3b produced).

Usage:  python scripts/vote_stats.py runs/masks-rbb335-100 [--n-gaussians 4631445]
Prints, and writes vote_stats.json into the run folder:
  * how much of the total weight lands on pixels SAM left unmasked,
  * "purity": for a Gaussian in one view, the share of its weight that goes to its single best
    mask (1.0 = it sits entirely inside one mask, 0.5 = split between two),
  * in how many views each Gaussian received a weight at or above eps in some mask (or in "no mask").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg3d.voting import load_votes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistics of the voting weights in a run folder.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    files = sorted((args.run_dir / "votes").glob("view_*.npz"))
    first = load_votes(files[0])
    n = int(first["n_gaussians"])

    seen_in = np.zeros(n, dtype=np.int32)          # views where Gaussian i has any weight >= eps
    total_weight = no_mask_weight = 0.0
    pure_num = pure_den = 0.0                       # weighted purity over Gaussian-view pairs
    purity_all, pairs_split = [], 0
    for path in files:
        v = load_votes(path)
        g, m, w = v["gauss"].astype(np.int64), v["mask"], v["weight"].astype(np.float64)
        total_weight += w.sum()
        no_mask_weight += w[m == 0].sum()

        order = np.argsort(g, kind="stable")        # group the entries by Gaussian
        g, m, w = g[order], m[order], w[order]
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        per_gaussian_total = np.add.reduceat(w, starts)
        per_gaussian_best = np.maximum.reduceat(w, starts)
        purity = per_gaussian_best / per_gaussian_total
        pure_num += (purity * per_gaussian_total).sum()
        pure_den += per_gaussian_total.sum()
        pairs_split += int((purity < 0.8).sum())
        purity_all.append(purity)
        seen_in[g[starts]] += 1

    purity_all = np.concatenate(purity_all)
    result = {
        "n_views": len(files),
        "share_of_weight_on_unmasked_pixels": round(no_mask_weight / total_weight, 4),
        "weighted_mean_purity": round(pure_num / pure_den, 4),
        "gaussian_view_pairs": int(len(purity_all)),
        "pairs_with_purity_below_0.8": round(pairs_split / len(purity_all), 4),
        "purity_percentiles_unweighted": {f"p{p}": round(float(np.percentile(purity_all, p)), 3) for p in (5, 25, 50)},
        "gaussians_with_a_weight_in_at_least_k_views": {
            str(k): round(float((seen_in >= k).mean()), 4) for k in (1, 2, 3, 5, 10)},
    }
    (args.run_dir / "vote_stats.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
