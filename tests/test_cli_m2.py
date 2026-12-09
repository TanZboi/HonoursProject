"""The `seg3d cameras` and `seg3d render` commands, end to end on the toy scene (GPU)."""

import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO_ROOT
from seg3d.cameras import load_cameras

pytestmark = pytest.mark.gpu


def run(*args):
    return subprocess.run([sys.executable, "-m", "seg3d.cli", *map(str, args)], cwd=REPO_ROOT,
                          capture_output=True, text=True, check=True)


def test_cameras_then_render(toy_ply, tmp_path):
    cam_dir = tmp_path / "cams"
    run("cameras", toy_ply, "--config", REPO_ROOT / "configs" / "toy.yaml", "--run-dir", cam_dir,
        "--override", "cameras.n_views=6")
    cams = load_cameras(cam_dir / "cameras.json")
    assert len(cams) == 6 and cams[0].width == 320
    for name in ("cameras_preview.jpg", "cameras_topdown.png", "metrics.json", "provenance.json", "log.txt"):
        assert (cam_dir / name).exists(), name
    assert json.loads((cam_dir / "metrics.json").read_text())["n_selected"] == 6

    values = np.random.default_rng(0).random((3000, 70)).astype(np.float32)   # 70 > one 64-channel chunk
    np.save(tmp_path / "values.npy", values)
    out = tmp_path / "render"
    run("render", toy_ply, "--cameras", cam_dir / "cameras.json", "--what", "rgb,depth,alpha,values",
        "--values", tmp_path / "values.npy", "--limit", "2", "--run-dir", out)
    first = cams[0].id
    for suffix in ("rgb.png", "alpha.png", "depth.png", "depth.npy", "values.npy", "values.png"):
        assert (out / f"{first}_{suffix}").exists(), suffix
    assert np.load(out / f"{first}_values.npy").shape == (240, 320, 70)
    assert not (out / f"{cams[2].id}_rgb.png").exists()   # --limit 2


def test_render_rejects_mismatched_values_flag(toy_ply, tmp_path):
    result = subprocess.run([sys.executable, "-m", "seg3d.cli", "render", str(toy_ply), "--cameras", "x.json",
                             "--what", "values"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode != 0


# ---------------------------------------------------------------- M3: masks command (real SAM 2)

def _wait_for(path_glob_dir, pattern, count, process, timeout=240):
    """Block until `count` files match, or the process ends, or the timeout passes."""
    import time

    deadline = time.time() + timeout
    while time.time() < deadline and process.poll() is None:
        if len(list(path_glob_dir.glob(pattern))) >= count:
            return True
        time.sleep(0.2)
    return len(list(path_glob_dir.glob(pattern))) >= count


def test_t3_5_masks_command_survives_being_killed_and_resumes(toy_ply, tmp_path):
    """Run the real `seg3d masks` (SAM 2) on toy views, kill it part way, run it again."""
    from conftest import REPO_ROOT as root

    ckpt = root / "checkpoints" / "sam2.1_hiera_large.pt"
    if not ckpt.exists():
        pytest.skip("SAM 2 checkpoint not downloaded")

    cam_dir = tmp_path / "cams"
    run("cameras", toy_ply, "--config", root / "configs" / "toy.yaml", "--run-dir", cam_dir,
        "--override", "cameras.n_views=8")
    out = tmp_path / "masks_run"
    command = [sys.executable, "-m", "seg3d.cli", "masks", str(toy_ply), "--cameras", str(cam_dir / "cameras.json"),
               "--config", str(root / "configs" / "toy.yaml"), "--run-dir", str(out)]

    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    got_some = _wait_for(out / "masks", "view_*.npz", 2, process)
    if process.poll() is None:
        process.kill()                                    # no chance to clean up, like a power cut
    process.wait()
    done_before = sorted((out / "masks").glob("view_*.npz"))
    assert got_some and 2 <= len(done_before) <= 8
    assert not list((out / "masks").glob("*.tmp.npz")) or len(done_before) < 8   # at worst a stray temp file

    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    done_after = sorted((out / "masks").glob("view_*.npz"))
    assert len(done_after) == 8
    metrics = json.loads((out / "metrics.json").read_text())
    if len(done_before) < 8:
        assert metrics["skipped_cached"] == len(done_before)         # the finished views were not redone
        assert metrics["generated"] == 8 - len(done_before)
    assert "GPU memory in use before loading SAM 2" in (out / "log.txt").read_text()
    # the splat was freed before SAM 2 loaded: only a few MB of GPU memory in use
    line = [l for l in (out / "log.txt").read_text().splitlines() if "before loading SAM 2" in l][-1]
    assert int(line.split(": ")[-1].split(" MB")[0]) < 200
