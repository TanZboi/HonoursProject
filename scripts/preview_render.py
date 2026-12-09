from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg3d.io.ply import read_ply, sh_degree_from_properties  # noqa: E402

AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}


# --- Camera maths (numpy only, so it is testable on the Mac) ------------------------

def look_at(eye, target, up) -> np.ndarray:
    """4x4 world-to-camera matrix, OpenCV convention (x right, y down, z forward)."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)  # fails if looking exactly along `up`
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])  # rows = camera axes in world coordinates
    view = np.eye(4)
    view[:3, :3] = R
    view[:3, 3] = -R @ eye
    return view


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    focal = (width / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])


def parse_up(text: str, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """'auto', 'x', '-y', ... -> unit up vector."""
    if text == "auto":
        axis = int(np.argmin(hi - lo))  # thinnest direction of the scene
        up = np.zeros(3)
        up[axis] = 1.0
        return up
    sign = -1.0 if text.startswith("-") else 1.0
    return sign * np.asarray(AXES[text.lstrip("-+")], dtype=np.float64)


def make_cameras(lo, hi, up, n_yaw: int, elevation_deg: float):
    """Inside views (centre, turning on the spot) and orbit views (circle, looking in)."""
    centre = (lo + hi) / 2
    half_diagonal = np.linalg.norm(hi - lo) / 2

    # Two unit vectors perpendicular to `up`, spanning the horizontal plane.
    helper = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    cameras = []
    for i in range(n_yaw):
        yaw = 2 * math.pi * i / n_yaw
        horizontal = math.cos(yaw) * e1 + math.sin(yaw) * e2
        cameras.append((f"inside_{i:02d}", look_at(centre, centre + horizontal, up)))

    elevation = math.radians(elevation_deg)
    distance = 1.2 * half_diagonal
    for i in range(n_yaw):
        yaw = 2 * math.pi * i / n_yaw
        horizontal = math.cos(yaw) * e1 + math.sin(yaw) * e2
        eye = centre + distance * (math.cos(elevation) * horizontal + math.sin(elevation) * up)
        cameras.append((f"orbit_{i:02d}", look_at(eye, centre, up)))
    return cameras


# --- Loading the splat into tensors -----------------------------------------------

def load_gaussians(path: Path, device: str):
    """Read the PLY and apply the activations gsplat needs (the file is not changed).

    - opacity is stored as a logit -> sigmoid
    - scales are stored as logs    -> exp
    - colour is spherical harmonics: f_dc_* is the degree-0 term and f_rest_* the rest,
      stored channel-major (all red coefficients, then green, then blue). gsplat wants
      shape (N, K, 3) with K = (degree + 1)^2 and the DC term first.
    """
    import torch

    header, data = read_ply(path)
    names = data.dtype.names
    degree = sh_degree_from_properties(names)

    def columns(*cols):
        return torch.from_numpy(np.column_stack([data[c].astype(np.float32) for c in cols])).to(device)

    means = columns("x", "y", "z")
    quats = columns("rot_0", "rot_1", "rot_2", "rot_3")  # gsplat normalises these itself
    scales = torch.exp(columns("scale_0", "scale_1", "scale_2"))
    opacities = torch.sigmoid(columns("opacity")[:, 0])

    sh_dc = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]  # (N, 1, 3)
    n_rest = (degree + 1) ** 2 - 1
    if n_rest > 0:
        rest = columns(*[f"f_rest_{i}" for i in range(3 * n_rest)])  # (N, 3 * n_rest)
        rest = rest.reshape(-1, 3, n_rest).transpose(1, 2)  # channel-major -> (N, n_rest, 3)
        sh = torch.cat([sh_dc, rest], dim=1)
    else:
        sh = sh_dc

    # 1st-99th percentile box of the centres, to ignore far-away floaters.
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    return means, quats, scales, opacities, sh, degree, lo, hi, len(data)


# --- Rendering and saving ----------------------------------------------------------

def render_views(gaussians, cameras, width, height, fov_deg, device):
    import torch
    from gsplat import rasterization

    means, quats, scales, opacities, sh, degree = gaussians
    K = torch.tensor(intrinsics(width, height, fov_deg), dtype=torch.float32, device=device)[None]
    background = 1.0  # white
    images = []
    for name, view in cameras:  # one camera at a time keeps memory low
        viewmat = torch.tensor(view, dtype=torch.float32, device=device)[None]
        # gsplat returns the colour already multiplied by alpha (how much of each pixel
        # the Gaussians cover). We add the background ourselves for the uncovered part:
        #     pixel = rgb + (1 - alpha) * background
        # (gsplat 1.5.3's own `backgrounds` option fails with its default packed mode.)
        rgb, alpha, _ = rasterization(
            means, quats, scales, opacities, sh, viewmat, K, width, height,
            sh_degree=degree, near_plane=0.01,
        )
        rgb = rgb + (1 - alpha) * background
        pixels = (rgb[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        images.append((name, Image.fromarray(pixels)))
    return images


def contact_sheet(images, columns: int = 4, thumb_width: int = 480) -> Image.Image:
    thumbs = [img.resize((thumb_width, round(img.height * thumb_width / img.width))) for _, img in images]
    rows = math.ceil(len(thumbs) / columns)
    sheet = Image.new("RGB", (columns * thumb_width, rows * thumbs[0].height), "white")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % columns) * thumb_width, (i // columns) * thumb.height))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick preview renders of a splat (demo, not M2).")
    parser.add_argument("splat", type=Path)
    parser.add_argument("--up", default="auto", help="auto, x, -x, y, -y, z or -z; write negatives as --up=-y")
    parser.add_argument("--views", type=int, default=8, help="views per ring")
    parser.add_argument("--elevation", type=float, default=30.0, help="orbit camera elevation, degrees")
    parser.add_argument("--fov", type=float, default=70.0, help="horizontal field of view, degrees")
    parser.add_argument("--long-side", type=int, default=960)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        sys.exit("This needs an NVIDIA GPU with CUDA (gsplat). Run it on the home PC.")
    device = "cuda"
    out_dir = args.out_dir or Path("runs") / f"preview-{args.splat.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    *gaussians, lo, hi, count = load_gaussians(args.splat, device)
    print(f"Loaded {count:,} Gaussians (SH degree {gaussians[-1]}) in {time.perf_counter() - start:.1f} s")

    up = parse_up(args.up, lo, hi)
    print(f"Scene box (1-99%): {np.round(lo, 2)} to {np.round(hi, 2)}; up = {up}")
    cameras = make_cameras(lo, hi, up, args.views, args.elevation)

    width, height = args.long_side, round(args.long_side * 3 / 4)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    images = render_views(gaussians, cameras, width, height, args.fov, device)
    seconds = time.perf_counter() - start
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    print(f"Rendered {len(images)} views at {width}x{height} in {seconds:.1f} s "
          f"({seconds / len(images):.2f} s/view), peak GPU memory {peak_gb:.2f} GB")

    for name, img in images:
        img.save(out_dir / f"{name}.png")
    contact_sheet(images).save(out_dir / "contact_sheet.jpg", quality=90)
    print(f"Saved images and contact_sheet.jpg to {out_dir}")


if __name__ == "__main__":
    main()
