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
from seg3d.cameras import (contact_sheet, coverage_maps, coverage_report, generate_cameras, load_cameras, save_cameras,
                           scene_geometry, topdown_plot)
from seg3d.io.ply import bitwise_differences, read_ply, read_ply_file, sh_degree_from_properties
from seg3d.masks import checkpoint_path
from seg3d.scene import SplatScene
from seg3d.utils.runlog import RunLog, default_run_dir, sha256_file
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


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("This command renders with gsplat, which needs an NVIDIA GPU with CUDA.")


def cameras(
    splat: tyro.conf.Positional[Path],
    config: Path | None = None,
    run_dir: Path | None = None,
    override: list[str] = [],
    exclude: Path | None = None,
    seed: int | None = None,
) -> None:
    """Generate and filter virtual cameras: cameras.json, a contact sheet and a top-down plot.

    `--override cameras.n_views=100` changes any config value. `--exclude` takes a
    cameras.json of held-out views; virtual views near them are dropped.
    """
    _require_cuda()
    from seg3d.render import GpuSplat
    from seg3d.utils.seed import set_seed

    cfg = load_config(config, override)
    set_seed(cfg.seed if seed is None else seed)
    run = RunLog(run_dir or default_run_dir("cameras"), "cameras")
    with stage("load", run.stages):
        scene = SplatScene.from_ply(splat)
        gpu = GpuSplat.from_scene(scene)
    heldout = load_cameras(exclude) if exclude else None

    with stage("cameras", run.stages):
        cams, report = generate_cameras(scene, gpu, cfg, heldout=heldout, seed=seed, log=lambda m: (print(m), run.log(m)))
    save_cameras(cams, run.run_dir / "cameras.json")
    with stage("previews", run.stages):
        contact_sheet(gpu, cams, run.run_dir / "cameras_preview.jpg")
        topdown_plot(scene, cams, scene_geometry(scene, cfg), run.run_dir / "cameras_topdown.png")

    print(f"Wrote {len(cams)} cameras to {run.run_dir}")
    run.write_metrics(report)
    run.write_provenance(cfg.to_dict(), input_files=[splat] + ([exclude] if exclude else []))
    run.close()


def render(
    splat: tyro.conf.Positional[Path],
    cameras: Path,
    what: str = "rgb,depth,alpha",
    values: Path | None = None,
    limit: int | None = None,
    config: Path | None = None,
    run_dir: Path | None = None,
    override: list[str] = [],
) -> None:
    """Render images for the cameras in a cameras.json.

    `--what` is a comma list of rgb, depth, alpha, values. `values` needs `--values file.npy`
    holding an (N, C) per-Gaussian array; it is written per view as float16 .npy plus a
    preview PNG of its first three channels.
    """
    _require_cuda()
    import torch
    from PIL import Image

    from seg3d.render import GpuSplat, render_depth, render_rgb, render_values

    wanted = {w.strip() for w in what.split(",") if w.strip()}
    if unknown := wanted - {"rgb", "depth", "alpha", "values"}:
        raise SystemExit(f"Unknown --what entries {sorted(unknown)}")
    if ("values" in wanted) != (values is not None):
        raise SystemExit("`values` in --what and --values <npy> must be given together")

    cfg = load_config(config, override)
    run = RunLog(run_dir or default_run_dir("render"), "render")
    cams = load_cameras(cameras)[:limit]
    with stage("load", run.stages):
        gpu = GpuSplat.from_scene(SplatScene.from_ply(splat))
        value_array = torch.as_tensor(np.load(values), dtype=torch.float32) if values else None

    def save_png(array: np.ndarray, path: Path) -> None:
        Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8)).save(path)

    with stage("render", run.stages):
        for cam in cams:
            if "rgb" in wanted or "alpha" in wanted:
                rgb, alpha = render_rgb(gpu, [cam], background=cfg.render.bg_rgb)
                if "rgb" in wanted:
                    save_png(rgb[0].cpu().numpy(), run.run_dir / f"{cam.id}_rgb.png")
                if "alpha" in wanted:
                    save_png(alpha[0].cpu().numpy(), run.run_dir / f"{cam.id}_alpha.png")
            if "depth" in wanted:
                depth, alpha = render_depth(gpu, [cam])
                depth = depth[0].cpu().numpy()
                np.save(run.run_dir / f"{cam.id}_depth.npy", depth.astype(np.float32))
                covered = alpha[0].cpu().numpy() > 0.5
                top = np.percentile(depth[covered], 98) if covered.any() else 1.0
                save_png(np.where(covered, depth / top, 0.0), run.run_dir / f"{cam.id}_depth.png")
            if "values" in wanted:
                image, _ = render_values(gpu, [cam], value_array, background=cfg.render.bg_values,
                                         channel_chunk=cfg.render.channel_chunk)
                image = image[0].detach().cpu().numpy()
                np.save(run.run_dir / f"{cam.id}_values.npy", image.astype(np.float16))
                preview = image[..., :3]
                lo, hi = preview.min(), preview.max()
                save_png((preview - lo) / max(hi - lo, 1e-8), run.run_dir / f"{cam.id}_values.png")

    print(f"Rendered {len(cams)} views ({', '.join(sorted(wanted))}) to {run.run_dir}")
    run.write_metrics({"n_views": len(cams), "what": sorted(wanted)})
    run.write_provenance(cfg.to_dict(), input_files=[splat, cameras] + ([values] if values else []))
    run.close()


def masks(
    splat: tyro.conf.Positional[Path],
    cameras: Path,
    limit: int | None = None,
    config: Path | None = None,
    run_dir: Path | None = None,
    override: list[str] = [],
) -> None:
    """Render the camera views, then run SAM 2 on each to get masks (cached, resumable).

    Writes views/<id>.png, masks/<id>.npz and overlays/<id>.jpg into the run folder. Views
    that already have masks there are skipped, so you can stop it and run the same command again.
    The splat is freed from the GPU before SAM 2 is loaded.
    """
    _require_cuda()
    import gc

    import torch
    from PIL import Image

    from seg3d.masks import build_generator, run_masks, summarise_cached
    from seg3d.render import GpuSplat, render_rgb
    from seg3d.utils.seed import set_seed

    cfg = load_config(config, override)
    set_seed(cfg.seed)
    run = RunLog(run_dir or default_run_dir("masks"), "masks")
    log = lambda m: (print(m), run.log(m))
    cams = load_cameras(cameras)[:limit]
    views_dir = run.run_dir / "views"
    views_dir.mkdir(exist_ok=True)

    # Stage 1: render the views that still need masks, with the splat on the GPU.
    need = [c for c in cams if not (run.run_dir / "masks" / f"{c.id}.npz").exists()
            and not (views_dir / f"{c.id}.png").exists()]
    with stage("render", run.stages):
        if need:
            gpu = GpuSplat.from_scene(SplatScene.from_ply(splat))
            for cam in need:
                rgb, _ = render_rgb(gpu, [cam], background=cfg.render.bg_rgb)
                Image.fromarray((rgb[0].cpu().numpy() * 255).round().astype(np.uint8)).save(views_dir / f"{cam.id}.png")
            del gpu  # the splat must not share the GPU with SAM 2
        gc.collect()
        torch.cuda.empty_cache()
    log(f"rendered {len(need)} views; GPU memory in use before loading SAM 2: "
        f"{torch.cuda.memory_allocated() / 2**20:.0f} MB")

    # Stage 2: SAM 2 on every view without cached masks.
    view_paths = {c.id: views_dir / f"{c.id}.png" for c in cams}
    with stage("sam2", run.stages):
        counts = run_masks({vid: p for vid, p in view_paths.items()
                            if p.exists() or (run.run_dir / "masks" / f"{vid}.npz").exists()},
                           run.run_dir, lambda: build_generator(cfg), cfg.masks.min_pixels, log=log)
    summary = summarise_cached(run.run_dir, [c.id for c in cams])
    log(f"{summary}")
    run.write_metrics({**counts, **summary, "checkpoint_sha256": sha256_file(checkpoint_path(cfg))})
    run.write_provenance(cfg.to_dict(), input_files=[splat, cameras])
    run.close()


def vote_weights(
    splat: tyro.conf.Positional[Path],
    cameras: Path,
    run_dir: Path,
    limit: int | None = None,
    config: Path | None = None,
    override: list[str] = [],
) -> None:
    """Per-view voting weights: how much each Gaussian contributes to each SAM 2 mask.

    Reads <run-dir>/masks/<view>.npz (from `seg3d masks` with the same --run-dir) and writes
    <run-dir>/votes/<view>.npz. Views that already have votes are skipped, so it can be resumed.
    This is part 3b of M3; merging the masks into 3D objects (3c) uses these files.
    """
    _require_cuda()
    from seg3d.masks import load_mask_file
    from seg3d.render import GpuSplat
    from seg3d.utils.seed import set_seed
    from seg3d.voting import load_votes, save_votes, view_weights

    cfg = load_config(config, override)
    set_seed(cfg.seed)
    run = RunLog(run_dir, "vote-weights")
    log = lambda m: (print(m), run.log(m))
    cams = load_cameras(cameras)[:limit]
    votes_dir = run.run_dir / "votes"
    votes_dir.mkdir(exist_ok=True)
    todo = [c for c in cams if not (votes_dir / f"{c.id}.npz").exists()]
    log(f"{len(cams) - len(todo)} of {len(cams)} views already have votes; doing {len(todo)}")

    with stage("load", run.stages):
        gpu = GpuSplat.from_scene(SplatScene.from_ply(splat)) if todo else None
    with stage("weights", run.stages):
        for n, cam in enumerate(todo, start=1):
            ids, _ = load_mask_file(run.run_dir / "masks" / f"{cam.id}.npz")
            votes = view_weights(gpu, cam, ids, cfg.voting.eps, cfg.render.channel_chunk)
            save_votes(votes_dir / f"{cam.id}.npz", votes)
            log(f"[{n}/{len(todo)}] {cam.id}: {int(ids.max())} masks, {len(votes['gauss']):,} weights >= {cfg.voting.eps}")

    # Summary over every view's saved votes.
    sizes, files = [], 0
    for cam in cams:
        v = load_votes(votes_dir / f"{cam.id}.npz")
        sizes.append(len(v["gauss"]))
        files += (votes_dir / f"{cam.id}.npz").stat().st_size
    summary = {"n_views": len(cams), "generated": len(todo), "eps": cfg.voting.eps,
               "weights_per_view": {"mean": int(np.mean(sizes)), "min": int(np.min(sizes)), "max": int(np.max(sizes))},
               "total_weights": int(np.sum(sizes)), "votes_folder_mb": round(files / 2**20, 1)}
    log(str(summary))
    run.write_metrics(summary)
    run.write_provenance(cfg.to_dict(), input_files=[splat, cameras])
    run.close()


def coverage(
    splat: tyro.conf.Positional[Path],
    cameras: Path,
    config: Path | None = None,
    run_dir: Path | None = None,
    override: list[str] = [],
) -> None:
    """How well do these cameras cover the splat? Writes coverage.json and two gap maps.

    A Gaussian is "seen" in a view if it contributes at least `voting.eps` blending weight.
    """
    _require_cuda()
    import json

    from seg3d.render import GpuSplat

    cfg = load_config(config, override)
    run = RunLog(run_dir or default_run_dir("coverage"), "coverage")
    cams = load_cameras(cameras)
    with stage("load", run.stages):
        scene = SplatScene.from_ply(splat)
        gpu = GpuSplat.from_scene(scene)
    geom = scene_geometry(scene, cfg)
    with stage("coverage", run.stages):
        report, counts = coverage_report(scene, gpu, cams, geom, cfg, cfg.voting.eps)
        coverage_maps(scene, counts, geom, run.run_dir / "coverage")

    def pct(d):
        return " ".join(f">={k}: {d[f'at_least_{k}']:.1%}" for k in (1, 2, 3, 5, 10))

    lines = [f"{len(cams)} views, Gaussian counted as seen above weight {cfg.voting.eps}",
             f"all Gaussians          {pct(report['all'])}",
             f"inside the room box    {pct(report['inside_box'])}",
             f"top 10% by opacity     {pct(report['top_opacity_inside_box'])}",
             f"the rest (inside box)  {pct(report['rest_inside_box'])}"]
    lines += [f"{k:<22} {pct(v)}" for k, v in report["height_band_inside_box"].items()]
    spread = report["view_spread_R_for_gaussians_seen_at_least_twice"]
    lines.append(f"views of one Gaussian look from nearly the same direction (R > 0.98): "
                 f"{spread['fraction_nearly_same_direction_R_above_0.98']:.1%}; median R {spread['median']}")
    text = "\n".join(lines)
    print(text)
    run.log(text)
    run.write_metrics(report)
    run.write_provenance(cfg.to_dict(), input_files=[splat, cameras])
    run.close()


COMMANDS = {
    "inspect": inspect,
    "roundtrip": roundtrip,
    "export-ply": export_ply,
    "cameras": cameras,
    "render": render,
    "coverage": coverage,
    "masks": masks,
    "vote-weights": vote_weights,
}


def main() -> None:
    tyro.extras.subcommand_cli_from_dict(COMMANDS)


if __name__ == "__main__":
    main()
