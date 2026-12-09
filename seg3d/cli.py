from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import tyro
from scipy.special import expit  # numerically stable sigmoid

from seg3d.config import load_config
from seg3d.io.ply import bitwise_differences, read_ply, read_ply_file, sh_degree_from_properties
from seg3d.scene import SplatScene
from seg3d.utils.runlog import RunLog, sha256_file
from seg3d.utils.timing import stage

# Properties a standard 3DGS PLY contains. Anything else is reported as "extra".
STANDARD_PROPERTY = re.compile(r"^(x|y|z|nx|ny|nz|f_dc_\d+|f_rest_\d+|opacity|scale_\d|rot_\d)$")
REQUIRED = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def summarise_splat(header, data: np.ndarray) -> dict:
    """Counts and statistics of a splat, computed from the stored (raw) values.

    Opacity is stored as a logit and scale as a log, so they are activated (sigmoid,
    exp) here for reporting only; the data itself is never changed.
    """
    names = list(data.dtype.names)
    missing = [n for n in REQUIRED if n not in names]
    if missing:
        raise ValueError(f"Not a 3DGS splat: missing properties {missing}")

    means = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    opacity = expit(data["opacity"].astype(np.float64))
    scales = np.exp(np.column_stack([data[f"scale_{i}"] for i in range(3)]).astype(np.float64))

    # Non-finite values would poison every statistic below, so count them first.
    as_float = np.column_stack([data[n].astype(np.float64) for n in names])
    n_nonfinite_rows = int((~np.isfinite(as_float)).any(axis=1).sum())
    finite = np.isfinite(means).all(axis=1)

    return {
        "count": int(len(data)),
        "format": header.format,
        "sh_degree": sh_degree_from_properties(names),
        "n_properties": len(names),
        "properties": [f"{p.name}:{p.type_name}" for p in header.element("vertex").properties],
        "extra_properties": [n for n in names if not STANDARD_PROPERTY.match(n)],
        "nonfinite_rows": n_nonfinite_rows,
        "bounds_min": means[finite].min(axis=0).round(4).tolist(),
        "bounds_max": means[finite].max(axis=0).round(4).tolist(),
        # 1st-99th percentile box: ignores the few far-away "floater" Gaussians.
        "bounds_p01": np.percentile(means[finite], 1, axis=0).round(4).tolist(),
        "bounds_p99": np.percentile(means[finite], 99, axis=0).round(4).tolist(),
        "opacity": {
            "min": round(float(opacity.min()), 4),
            "median": round(float(np.median(opacity)), 4),
            "mean": round(float(opacity.mean()), 4),
            "max": round(float(opacity.max()), 4),
            "fraction_above_half": round(float((opacity > 0.5).mean()), 4),
        },
        "scale": {
            "median_per_axis": np.median(scales, axis=0).round(5).tolist(),
            "max_per_axis": scales.max(axis=0).round(5).tolist(),
            # Largest axis of each Gaussian; its percentiles show if there are huge ones.
            "largest_axis_p50": round(float(np.percentile(scales.max(axis=1), 50)), 5),
            "largest_axis_p99": round(float(np.percentile(scales.max(axis=1), 99)), 5),
        },
    }


def format_summary(path: Path, s: dict) -> str:
    def vec(v):
        return "[" + ", ".join(f"{x:.3f}" for x in v) + "]"

    lines = [
        f"File:            {path}",
        f"Gaussians:       {s['count']:,}",
        f"Format:          {s['format']}",
        f"SH degree:       {s['sh_degree']}",
        f"Properties:      {s['n_properties']}",
        f"Extra props:     {', '.join(s['extra_properties']) or '(none)'}",
        f"Non-finite rows: {s['nonfinite_rows']}",
        f"Bounds min/max:  {vec(s['bounds_min'])} / {vec(s['bounds_max'])}",
        f"Bounds 1%/99%:   {vec(s['bounds_p01'])} / {vec(s['bounds_p99'])}",
        "Opacity:         min {min:.3f}  median {median:.3f}  mean {mean:.3f}  max {max:.3f}  "
        "(>0.5: {fraction_above_half:.1%})".format(**s["opacity"]),
        f"Scale median:    {vec(s['scale']['median_per_axis'])}",
        f"Scale max:       {vec(s['scale']['max_per_axis'])}",
        f"Largest axis:    p50 {s['scale']['largest_axis_p50']:.4f}  p99 {s['scale']['largest_axis_p99']:.4f}",
    ]
    return "\n".join(lines)


def inspect(
    splat: tyro.conf.Positional[Path],
    config: Path | None = None,
    run_dir: Path | None = None,
) -> None:
    """Print Gaussian count, SH degree, properties, bounds, opacity and scale stats."""
    cfg = load_config(config)
    timings: dict = {}
    with stage("load", timings):
        header, data = read_ply(splat)
    summary = summarise_splat(header, data)
    text = format_summary(splat, summary)
    print(text)
    print(f"Load time:       {timings['load']['wall_s']:.2f} s")

    if run_dir is not None:
        run = RunLog(run_dir, "inspect")
        run.stages = timings
        run.log(text)
        run.write_metrics(summary)
        run.write_provenance(cfg.to_dict(), input_files=[splat])
        run.close()


def roundtrip(
    splat: tyro.conf.Positional[Path],
    config: Path | None = None,
    run_dir: Path | None = None,
    out: Path | None = None,
) -> None:
    """Load, save, reload and compare. Exits with status 1 on any difference.

    The copy is written to `out` if given, otherwise to a temporary folder that is deleted.
    """
    cfg = load_config(config)
    timings: dict = {}
    with stage("load", timings):
        scene = SplatScene.from_ply(splat)

    with tempfile.TemporaryDirectory() as tmp:
        copy = out if out is not None else Path(tmp) / "roundtrip.ply"
        with stage("save", timings):
            scene.save(copy)
        with stage("reload", timings):
            again = read_ply_file(copy)  # rows only: the tensors are not needed to compare

        sha_in, sha_out = sha256_file(splat), sha256_file(copy)
        problems = bitwise_differences(scene.raw, again.vertex)
        if sha_in != sha_out:
            problems.insert(0, "saved file is not byte-identical to the input")

    lines = [
        f"File:         {splat}",
        f"Gaussians:    {len(scene.raw):,}",
        f"SHA-256 in:   {sha_in}",
        f"SHA-256 out:  {sha_out}",
        f"Load time:    {timings['load']['wall_s']:.2f} s",
        f"Save time:    {timings['save']['wall_s']:.2f} s",
        "Result:       " + ("IDENTICAL" if not problems else "DIFFERENT"),
    ] + [f"  - {p}" for p in problems]
    text = "\n".join(lines)
    print(text)

    if run_dir is not None:
        run = RunLog(run_dir, "roundtrip")
        run.stages = timings
        run.log(text)
        run.write_metrics({"identical": not problems, "problems": problems,
                           "sha256_in": sha_in, "sha256_out": sha_out, "count": int(len(scene.raw))})
        run.write_provenance(cfg.to_dict(), input_files=[splat])
        run.close()
    if problems:
        sys.exit(1)


def export_ply(
    splat: tyro.conf.Positional[Path],
    labels: Path,
    out: Path,
    config: Path | None = None,
    run_dir: Path | None = None,
) -> None:
    """Write a copy of the splat with an extra `object_id` property from a labels .npy file."""
    cfg = load_config(config)
    timings: dict = {}
    with stage("load", timings):
        scene = SplatScene.from_ply(splat)
    ids = np.load(labels)
    if ids.shape != (len(scene.raw),):
        raise SystemExit(f"labels has shape {ids.shape}, expected ({len(scene.raw)},) to match the splat")
    with stage("save", timings):
        scene.save(out, extra={"object_id": ids.astype(np.int32)})
    print(f"Wrote {out} with object_id for {len(ids):,} Gaussians")

    if run_dir is not None:
        run = RunLog(run_dir, "export-ply")
        run.stages = timings
        run.log(f"exported {out}")
        run.write_metrics({"count": int(len(ids)), "output": str(out)})
        run.write_provenance(cfg.to_dict(), input_files=[splat, labels])
        run.close()


COMMANDS = {
    "inspect": inspect,
    "roundtrip": roundtrip,
    "export-ply": export_ply,
}


def main() -> None:
    tyro.extras.subcommand_cli_from_dict(COMMANDS)


if __name__ == "__main__":
    main()
