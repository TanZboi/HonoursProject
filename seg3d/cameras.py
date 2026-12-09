"""Virtual cameras: the Camera type, camera generation, filtering and selection.

We have no training photos, so we invent views. The recipe (SPEC M2):

1. Find the scene's up axis and a robust box around it (opacity-weighted 1-99% range of
   the Gaussian centres, so far-away floaters do not stretch it).
2. Make many CANDIDATE cameras: interior views on a grid inside the box, each turning on
   the spot (several yaws and pitches), and orbit views on rings looking at opaque parts
   of the scene.
3. FILTER candidates by rendering a small depth + alpha image of each: reject views that
   look into empty space, views stuck inside a wall or object, and cameras sitting inside
   a dense clump of Gaussians.
4. SELECT the final views from the survivors by farthest-point sampling on (position,
   viewing direction): repeatedly take the candidate furthest from everything chosen so
   far, which spreads the views out evenly.

Camera convention (as gsplat expects): `world_to_cam` is a 4x4 matrix taking world points
to camera coordinates, with the camera looking down +z, x to the right and y DOWN (OpenCV).
For a look-at camera: forward = normalise(target - eye), right = normalise(forward x up),
down = forward x right; the rows of R are (right, down, forward) and t = -R @ eye.
Intrinsics: fx = fy = (W/2) / tan(fov/2), principal point at the image centre.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from seg3d.render import GpuSplat, render_depth, render_rgb, render_values
from seg3d.scene import SplatScene, estimate_up, robust_box, up_frame


# ---------------------------------------------------------------- the Camera type

@dataclass
class Camera:
    id: str
    K: np.ndarray             # (3,3) intrinsics at this camera's resolution
    world_to_cam: np.ndarray  # (4,4), OpenCV convention
    width: int
    height: int
    source: str               # "virtual" | "heldout"

    @property
    def position(self) -> np.ndarray:
        """Camera centre in world coordinates: -R^T t."""
        R, t = self.world_to_cam[:3, :3], self.world_to_cam[:3, 3]
        return -R.T @ t

    @property
    def direction(self) -> np.ndarray:
        """Unit viewing direction in world coordinates (third row of R)."""
        return self.world_to_cam[2, :3].copy()

    def resized(self, long_side: int) -> "Camera":
        """Same view at another resolution: scale the intrinsics by the size ratio."""
        scale = long_side / max(self.width, self.height)
        K = self.K.copy()
        K[:2] *= scale  # fx, fy, cx, cy all scale; the last row stays (0, 0, 1)
        return Camera(self.id, K, self.world_to_cam, round(self.width * scale),
                      round(self.height * scale), self.source)

    def to_dict(self) -> dict:
        return {"id": self.id, "K": self.K.tolist(), "world_to_cam": self.world_to_cam.tolist(),
                "width": self.width, "height": self.height, "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(d["id"], np.array(d["K"], dtype=np.float64), np.array(d["world_to_cam"], dtype=np.float64),
                   int(d["width"]), int(d["height"]), d["source"])


def save_cameras(cams: list[Camera], path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump([c.to_dict() for c in cams], f, indent=1)


def load_cameras(path: str | Path) -> list[Camera]:
    with open(path) as f:
        return [Camera.from_dict(d) for d in json.load(f)]


def look_at(eye, target, up) -> np.ndarray:
    """4x4 world-to-camera matrix for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)  # fails if looking exactly along `up`
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    view = np.eye(4)
    view[:3, :3] = R
    view[:3, 3] = -R @ eye
    return view


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Pinhole intrinsics for a horizontal field of view."""
    focal = (width / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)


def make_camera(cam_id: str, world_to_cam: np.ndarray, long_side: int, fov_deg: float,
                source: str = "virtual") -> Camera:
    """A camera with a 4:3 image whose long side is `long_side` pixels."""
    width, height = long_side, round(long_side * 3 / 4)
    return Camera(cam_id, intrinsics(width, height, fov_deg), world_to_cam, width, height, source)


# ---------------------------------------------------------------- scene geometry

@dataclass
class SceneGeometry:
    up: np.ndarray        # (3,) unit up vector in world coordinates
    frame: np.ndarray     # (3,3) rows e1, e2, up; local = frame @ world
    lo: np.ndarray        # robust box in local coordinates
    hi: np.ndarray

    @property
    def room_height(self) -> float:
        return float(self.hi[2] - self.lo[2])

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo))

    def to_world(self, local: np.ndarray) -> np.ndarray:
        return local @ self.frame  # (..,3) row vectors: (frame.T @ q).T


def scene_geometry(scene: SplatScene, cfg) -> SceneGeometry:
    """Up axis (from config, or estimated) and the robust box in the up-aligned frame."""
    up = np.asarray(cfg.scene.up, dtype=np.float64) if cfg.scene.up is not None else estimate_up(scene)
    up = up / np.linalg.norm(up)
    frame = up_frame(up)
    lo, hi = robust_box(scene, frame, cfg.cameras.box_quantile)
    return SceneGeometry(up, frame, lo, hi)


def target_points(scene: SplatScene, geom: SceneGeometry, cfg, rng: np.random.Generator,
                  n_points: int = 5000) -> np.ndarray:
    """World positions of a sample of the most opaque Gaussians inside the box (orbit targets)."""
    opacity = torch.sigmoid(scene.opacity_logit).numpy()
    local = scene.means.numpy().astype(np.float64) @ geom.frame.T
    inside = ((local >= geom.lo) & (local <= geom.hi)).all(axis=1)
    threshold = np.quantile(opacity[inside], 1 - cfg.cameras.target_top_fraction)
    pool = np.flatnonzero(inside & (opacity >= threshold))
    chosen = rng.choice(pool, size=min(n_points, len(pool)), replace=False)
    return scene.means.numpy()[chosen].astype(np.float64)


# ---------------------------------------------------------------- candidate generation

def _direction(geom: SceneGeometry, yaw: float, pitch: float) -> np.ndarray:
    """World direction from a yaw (about up, from e1) and a pitch (above the horizon)."""
    local = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    return geom.to_world(local)


def interior_candidates(geom: SceneGeometry, cfg, rng: np.random.Generator, n_wanted: int) -> list[np.ndarray]:
    """World-to-camera matrices for views from inside the box.

    Positions lie on a grid in the box shrunk by `margin` (a few heights x a horizontal
    grid), jittered inside their grid cell. At each position the camera turns through
    `yaws` directions at each of the `pitches`.
    """
    c = cfg.cameras
    lo = geom.lo + c.margin * (geom.hi - geom.lo)
    hi = geom.hi - c.margin * (geom.hi - geom.lo)
    heights = np.linspace(c.height_range[0], c.height_range[1], 3)  # fractions of room height
    per_position = c.yaws * len(c.pitches_deg)
    n_positions = math.ceil(n_wanted / per_position)
    n_xy = math.ceil(n_positions / len(heights))

    extent = hi[:2] - lo[:2]
    nx = max(1, math.ceil(math.sqrt(n_xy * extent[0] / extent[1])))
    ny = max(1, math.ceil(n_xy / nx))
    cell = extent / np.array([nx, ny])

    views = []
    for ix in range(nx):
        for iy in range(ny):
            for h in heights:
                centre = lo[:2] + cell * (np.array([ix, iy]) + 0.5)
                xy = centre + rng.uniform(-0.5, 0.5, size=2) * cell
                z = geom.lo[2] + h * geom.room_height
                eye = geom.to_world(np.array([xy[0], xy[1], z]))
                offset = rng.uniform(0, 2 * math.pi)  # so the seed changes the directions too
                for k in range(c.yaws):
                    yaw = offset + 2 * math.pi * k / c.yaws
                    for pitch_deg in c.pitches_deg:
                        forward = _direction(geom, yaw, math.radians(pitch_deg))
                        views.append(look_at(eye, eye + forward, geom.up))
    return views


def orbit_candidates(geom: SceneGeometry, cfg, rng: np.random.Generator, n_wanted: int,
                     targets: np.ndarray) -> list[np.ndarray]:
    """World-to-camera matrices for views on "rings" around the scene, each aimed at a random
    point chosen from the opaque parts of the scene (`targets`).

    A room is a rectangle, not a circle, so a round ring would poke through the walls. Instead,
    for a random angle we find where a ray from the centre meets the (margin-shrunk) box wall
    and place the camera at a fraction (`orbit_radii`, e.g. 0.6 and 0.9) of that distance.
    """
    c = cfg.cameras
    lo = geom.lo + c.margin * (geom.hi - geom.lo)
    hi = geom.hi - c.margin * (geom.hi - geom.lo)
    centre = (lo + hi) / 2
    views = []
    for i in range(n_wanted):
        fraction = c.orbit_radii[i % len(c.orbit_radii)]
        angle = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(angle), math.sin(angle)])
        # Distance along d to the wall: for each axis, how far until we reach hi (if d > 0) or lo.
        with np.errstate(divide="ignore"):
            t_axis = np.where(d > 0, (hi[:2] - centre[:2]) / d, (lo[:2] - centre[:2]) / d)
        xy = centre[:2] + fraction * np.min(t_axis[np.isfinite(t_axis)]) * d
        height = geom.lo[2] + rng.uniform(*c.height_range) * geom.room_height
        eye = geom.to_world(np.array([xy[0], xy[1], height]))
        target = targets[rng.integers(len(targets))]
        if np.linalg.norm(target - eye) < 1e-6:
            continue
        views.append(look_at(eye, target, geom.up))
    return views


# ---------------------------------------------------------------- filtering

@torch.no_grad()
def filter_stats(splat: GpuSplat, views: list[np.ndarray], geom: SceneGeometry, cfg,
                 progress=None) -> dict[str, np.ndarray]:
    """Measure, for each candidate view, the three numbers the filter rules use.

    coverage      mean alpha of a low-resolution render (low = looking into empty space)
    near_fraction fraction of pixels that are covered (alpha >= 0.5) and closer than
                  `min_depth` x room height (high = inside or right against a surface)
    centre_mass   summed opacity of the Gaussian centres within `centre_radius` x room
                  height of the camera (high = the camera sits inside a dense clump)
    """
    c = cfg.cameras
    near = c.min_depth * geom.room_height
    radius2 = (c.centre_radius * geom.room_height) ** 2
    coverage, near_fraction, centre_mass = [], [], []
    for i, view in enumerate(views):
        cam = make_camera("c", view, c.filter_long_side, c.fov_deg)
        depth, alpha = render_depth(splat, [cam])
        coverage.append(alpha.mean().item())
        near_fraction.append(((alpha >= 0.5) & (depth < near)).float().mean().item())
        eye = torch.as_tensor(cam.position, dtype=torch.float32, device=splat.device)
        inside = ((splat.means - eye) ** 2).sum(dim=1) < radius2
        centre_mass.append(splat.opacities[inside].sum().item())
        if progress and (i + 1) % 100 == 0:
            progress(f"  filtered {i + 1}/{len(views)}")
    return {"coverage": np.array(coverage), "near_fraction": np.array(near_fraction),
            "centre_mass": np.array(centre_mass)}


def passes_filter(stats: dict[str, np.ndarray], cfg) -> dict[str, np.ndarray]:
    """Apply the three rules. Returns a boolean array per rule (True = passes) and 'all'."""
    c = cfg.cameras
    ok = {
        "coverage": stats["coverage"] >= c.min_coverage,
        "near": stats["near_fraction"] <= c.max_near_fraction,
        "centre": stats["centre_mass"] <= c.max_centre_mass,
    }
    ok["all"] = ok["coverage"] & ok["near"] & ok["centre"]
    return ok


def exclude_mask(views: list[np.ndarray], heldout: list[Camera], radius: float, angle_deg: float) -> np.ndarray:
    """True for virtual views that are NOT close to any held-out view.

    A view is "too close" when it is within `radius` of a held-out camera AND points within
    `angle_deg` of its direction, so evaluation views are truly held out (SPEC M2 step 7).
    """
    keep = np.ones(len(views), dtype=bool)
    if not heldout:
        return keep
    held_pos = np.stack([h.position for h in heldout])
    held_dir = np.stack([h.direction for h in heldout])
    cos_limit = math.cos(math.radians(angle_deg))
    for i, view in enumerate(views):
        R, t = view[:3, :3], view[:3, 3]
        pos, direction = -R.T @ t, R[2]
        close = np.linalg.norm(held_pos - pos, axis=1) < radius
        aligned = held_dir @ direction > cos_limit
        keep[i] = not (close & aligned).any()
    return keep


# ---------------------------------------------------------------- selection

def farthest_point_order(features: np.ndarray, n_select: int, rng: np.random.Generator) -> list[int]:
    """Greedy farthest-point sampling: returns indices in the order they were picked.

    Start from a random point, then repeatedly pick the point whose distance to the
    nearest already-picked point is largest. The result is spread evenly over the data,
    and any prefix of the list is also well spread.
    """
    n = len(features)
    n_select = min(n_select, n)
    if n_select == 0:
        return []
    chosen = [int(rng.integers(n))]
    nearest = np.linalg.norm(features - features[chosen[0]], axis=1)
    while len(chosen) < n_select:
        nxt = int(np.argmax(nearest))
        chosen.append(nxt)
        nearest = np.minimum(nearest, np.linalg.norm(features - features[nxt], axis=1))
    return chosen


def view_features(views: list[np.ndarray], scale: float) -> np.ndarray:
    """(position / scale, viewing direction) for each view; direction has length 1."""
    rows = []
    for view in views:
        R, t = view[:3, :3], view[:3, 3]
        rows.append(np.concatenate([(-R.T @ t) / scale, R[2]]))
    return np.array(rows)


def interleave(first: list, second: list, share_first: float) -> list:
    """Merge two ordered lists so `first` supplies about `share_first` of every prefix."""
    out, i, j = [], 0, 0
    while i < len(first) or j < len(second):
        want_first = i < share_first * (len(out) + 1) or j >= len(second)
        if want_first and i < len(first):
            out.append(first[i]); i += 1
        elif j < len(second):
            out.append(second[j]); j += 1
    return out


def generate_cameras(scene: SplatScene, splat: GpuSplat, cfg, heldout: list[Camera] | None = None,
                     seed: int | None = None, log=print) -> tuple[list[Camera], dict]:
    """The whole recipe: candidates -> filter -> (exclude held-out) -> farthest-point selection.

    Returns the selected cameras, in farthest-point order, and a report dict of counts.
    """
    c = cfg.cameras
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    geom = scene_geometry(scene, cfg)
    log(f"up = {np.round(geom.up, 3).tolist()}, box lo = {np.round(geom.lo, 2).tolist()}, "
        f"hi = {np.round(geom.hi, 2).tolist()} (up-aligned frame), room height = {geom.room_height:.2f}")

    n_interior = round(c.interior_fraction * c.n_views)
    n_orbit = c.n_views - n_interior
    targets = target_points(scene, geom, cfg, rng)
    interior = interior_candidates(geom, cfg, rng, c.oversample * n_interior)
    orbit = orbit_candidates(geom, cfg, rng, c.oversample * n_orbit, targets)
    log(f"candidates: {len(interior)} interior, {len(orbit)} orbit")

    report = {"n_candidates": {"interior": len(interior), "orbit": len(orbit)}, "rejected": {}, "survivors": {}}
    selected_views: dict[str, list[np.ndarray]] = {}
    for kind, views, want in (("interior", interior, n_interior), ("orbit", orbit, n_orbit)):
        stats = filter_stats(splat, views, geom, cfg, progress=log)
        ok = passes_filter(stats, cfg)
        keep = ok["all"]
        report["rejected"][kind] = {"coverage": int((~ok["coverage"]).sum()), "near": int((~ok["near"]).sum()),
                                    "centre": int((~ok["centre"]).sum()), "any": int((~keep).sum())}
        if heldout:
            far = exclude_mask(views, heldout, c.exclude_radius, c.exclude_angle_deg)
            report["rejected"][kind]["near_heldout"] = int((keep & ~far).sum())
            keep = keep & far
        survivors = [v for v, k in zip(views, keep) if k]
        report["survivors"][kind] = len(survivors)
        log(f"{kind}: {len(survivors)}/{len(views)} candidates pass the filter {report['rejected'][kind]}")
        order = farthest_point_order(view_features(survivors, geom.diagonal), want, rng) if survivors else []
        selected_views[kind] = [survivors[i] for i in order]

    # If one group ran short, give its unused places to the other group.
    short = {k: want - len(selected_views[k]) for k, want in (("interior", n_interior), ("orbit", n_orbit))}
    report["shortfall"] = {k: max(v, 0) for k, v in short.items()}
    if short["interior"] > 0 or short["orbit"] > 0:
        log(f"WARNING: fewer survivors than wanted: {report['shortfall']}")

    merged = interleave(selected_views["interior"], selected_views["orbit"], c.interior_fraction)
    cams = [make_camera(f"view_{i:04d}", v, cfg.render.long_side, c.fov_deg) for i, v in enumerate(merged)]
    report["n_selected"] = len(cams)
    report["up"] = geom.up.tolist()
    report["room_height"] = geom.room_height
    return cams, report


# ---------------------------------------------------------------- coverage check (T2.5)

def coverage_counts(splat: GpuSplat, cams: list[Camera], min_weight: float = 1e-3) -> torch.Tensor:
    """For every Gaussian, the number of views in which it contributes at least `min_weight`.

    A Gaussian's weight in a view is the total blending weight w_i(p) it has over all pixels p
    (how much of the image it actually paints, after opacity and occlusion). It is exactly what
    voting (M3) will use, so "covered" here means "voting can see it". The sum is read off
    with autograd: render all-ones values, and the gradient of the image total with respect to
    Gaussian i's value is sum_p w_i(p). The cameras are rendered at their own resolution.
    """
    counts = torch.zeros(len(splat), dtype=torch.int32, device=splat.device)
    for cam in cams:
        with torch.enable_grad():
            ones = torch.ones(len(splat), 1, device=splat.device, requires_grad=True)
            image, _ = render_values(splat, [cam], ones)
            image.sum().backward()
        counts += (ones.grad[:, 0] >= min_weight).int()
    return counts



@torch.no_grad()
def depth_test_counts(splat: GpuSplat, cams: list[Camera], subset: torch.Tensor, long_side: int = 320,
                    depth_tolerance: float = 0.05) -> torch.Tensor:
    """For each Gaussian in `subset` (indices), the number of views that see its centre.

    A view sees a Gaussian if its centre projects inside the image and is not hidden: its
    depth z must not exceed the rendered depth at that pixel by more than `depth_tolerance`
    (a fraction of that depth). The rendered depth is a blend-weighted average, so a small
    tolerance is needed for Gaussians that sit on the visible surface itself.
    """
    points = splat.means[subset]
    counts = torch.zeros(len(subset), dtype=torch.int32, device=splat.device)
    for cam_full in cams:
        cam = cam_full.resized(long_side)
        depth, alpha = render_depth(splat, [cam])
        R = torch.as_tensor(cam.world_to_cam[:3, :3], dtype=torch.float32, device=splat.device)
        t = torch.as_tensor(cam.world_to_cam[:3, 3], dtype=torch.float32, device=splat.device)
        p = points @ R.T + t
        z = p[:, 2]
        u = (cam.K[0, 0] * p[:, 0] / z + cam.K[0, 2]).floor()
        v = (cam.K[1, 1] * p[:, 1] / z + cam.K[1, 2]).floor()
        inside = (z > 0.01) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        ui, vi = u.clamp(0, cam.width - 1).long(), v.clamp(0, cam.height - 1).long()
        seen_depth = depth[0, vi, ui]
        seen_alpha = alpha[0, vi, ui]
        # Where nothing is rendered (alpha ~ 0) there is nothing in front to hide the point.
        visible = (z <= seen_depth * (1 + depth_tolerance)) | (seen_alpha < 0.1)
        counts += (inside & visible).int()
    return counts


def coverage_detail(splat: GpuSplat, cams: list[Camera], min_weight: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """Per Gaussian: the number of views that see it, and how spread out those views are.

    "Sees" is the same weight rule as coverage_counts. The spread is the mean resultant length
    R = |sum of unit vectors from the Gaussian to each seeing camera| / count. R = 1 means all
    the views look from the same direction; R near 0 means they surround it. Returns
    (counts (N,) int, R (N,) float, 0 where nothing sees the Gaussian).
    """
    counts = torch.zeros(len(splat), dtype=torch.int32, device=splat.device)
    direction_sum = torch.zeros(len(splat), 3, device=splat.device)
    for cam in cams:
        with torch.enable_grad():
            ones = torch.ones(len(splat), 1, device=splat.device, requires_grad=True)
            image, _ = render_values(splat, [cam], ones)
            image.sum().backward()
        seen = ones.grad[:, 0] >= min_weight
        eye = torch.as_tensor(cam.position, dtype=torch.float32, device=splat.device)
        to_camera = eye - splat.means
        to_camera = to_camera / to_camera.norm(dim=1, keepdim=True).clamp_min(1e-9)
        direction_sum[seen] += to_camera[seen]
        counts += seen.int()
    spread = direction_sum.norm(dim=1) / counts.clamp_min(1)
    return counts, spread


def coverage_report(scene: SplatScene, splat: GpuSplat, cams: list[Camera], geom: SceneGeometry, cfg,
                    min_weight: float = 1e-3) -> tuple[dict, np.ndarray]:
    """Numbers describing how well `cams` cover the scene. Returns (report dict, counts array).

    Reports the share of Gaussians seen in at least 1, 2, 3, 5 and 10 views, split by opacity
    (top 10% vs the rest), by height band inside the room (thirds), and for Gaussians seen
    at least twice, how many are seen from nearly the same direction (R > 0.98, about 11 degrees).
    """
    counts_t, spread_t = coverage_detail(splat, cams, min_weight)
    counts, spread = counts_t.cpu().numpy(), spread_t.cpu().numpy()
    local = scene.means.numpy().astype(np.float64) @ geom.frame.T
    inside = ((local >= geom.lo) & (local <= geom.hi)).all(axis=1)
    opacity = torch.sigmoid(scene.opacity_logit).numpy()
    top = inside & (opacity >= np.quantile(opacity[inside], 1 - cfg.cameras.target_top_fraction))
    band = np.clip(((local[:, 2] - geom.lo[2]) / geom.room_height * 3).astype(int), 0, 2)

    def shares(mask: np.ndarray) -> dict:
        c = counts[mask]
        out = {f"at_least_{k}": round(float((c >= k).mean()), 4) for k in (1, 2, 3, 5, 10)}
        out["n"] = int(mask.sum())
        out["median_views"] = float(np.median(c))
        return out

    twice = counts >= 2
    report = {
        "n_views": len(cams), "min_weight": min_weight, "n_gaussians": int(len(counts)),
        "all": shares(np.ones(len(counts), dtype=bool)),
        "inside_box": shares(inside),
        "outside_box": shares(~inside),
        "top_opacity_inside_box": shares(top),
        "rest_inside_box": shares(inside & ~top),
        "height_band_inside_box": {name: shares(inside & (band == i)) for i, name in
                                   enumerate(["lowest_third", "middle_third", "top_third"])},
        "view_spread_R_for_gaussians_seen_at_least_twice": {
            "median": round(float(np.median(spread[twice])), 4),
            "fraction_nearly_same_direction_R_above_0.98": round(float((spread[twice] > 0.98).mean()), 4),
            "fraction_R_above_0.9": round(float((spread[twice] > 0.9).mean()), 4),
        },
    }
    return report, counts


def coverage_maps(scene: SplatScene, counts: np.ndarray, geom: SceneGeometry, prefix: str | Path,
                  few: int = 2, size: int = 800, max_points: int = 400_000) -> None:
    """Two pictures of where coverage is poor: a top-down view and a side view.

    Grey = density of all Gaussians (sampled). Red = Gaussians inside the room box seen in fewer
    than `few` views. Written to <prefix>_topdown.png and <prefix>_side.png.
    """
    local = scene.means.numpy().astype(np.float64) @ geom.frame.T
    inside = ((local >= geom.lo) & (local <= geom.hi)).all(axis=1)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(local), size=min(max_points, len(local)), replace=False)
    poor = np.flatnonzero(inside & (counts < few))

    for name, axes in (("topdown", (0, 1)), ("side", (0, 2))):
        lo, hi = geom.lo[list(axes)], geom.hi[list(axes)]
        scale = size / float((hi - lo).max())
        w, h = (int(v) for v in np.ceil((hi - lo) * scale))
        rng_ = [[lo[0], hi[0]], [lo[1], hi[1]]]
        grey, _, _ = np.histogram2d(local[sample, axes[0]], local[sample, axes[1]], bins=[w, h], range=rng_)
        red, _, _ = np.histogram2d(local[poor, axes[0]], local[poor, axes[1]], bins=[w, h], range=rng_)
        shade = 255 - np.clip(np.log1p(grey.T) / max(np.log1p(grey.max()), 1) * 200, 0, 200)
        image = np.stack([shade, shade, shade], axis=-1)
        strength = np.clip(np.log1p(red.T) / max(np.log1p(red.max()), 1), 0, 1)[..., None]
        image = image * (1 - strength) + np.array([230, 0, 0]) * strength
        Image.fromarray(image[::-1].astype(np.uint8)).save(f"{prefix}_{name}.png")


# ---------------------------------------------------------------- previews for bill to eyeball

@torch.no_grad()
def contact_sheet(splat: GpuSplat, cams: list[Camera], path: str | Path, thumb_long_side: int = 320,
                  columns: int = 10) -> None:
    """Thumbnails of all views in one JPEG (view order = left to right, top to bottom)."""
    thumbs = []
    for cam in cams:
        small = cam.resized(thumb_long_side)
        rgb, _ = render_rgb(splat, [small])
        pixels = (rgb[0].cpu().numpy() * 255).round().astype(np.uint8)
        thumbs.append(Image.fromarray(pixels))
    w, h = thumbs[0].size
    rows = math.ceil(len(thumbs) / columns)
    sheet = Image.new("RGB", (columns * w, rows * h), "white")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % columns) * w, (i // columns) * h))
    sheet.save(path, quality=85)


def topdown_plot(scene: SplatScene, cams: list[Camera], geom: SceneGeometry, path: str | Path,
                 size: int = 900, max_points: int = 300_000) -> None:
    """Top-down picture (looking down the up axis): Gaussian centres as a density image,
    camera positions as dots with a short line for the viewing direction."""
    rng = np.random.default_rng(0)
    means = scene.means.numpy()
    keep = rng.choice(len(means), size=min(max_points, len(means)), replace=False)
    local = means[keep].astype(np.float64) @ geom.frame.T
    lo, hi = geom.lo[:2], geom.hi[:2]
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    scale = size / float((hi - lo).max())
    width, height = (int(v) for v in np.ceil((hi - lo) * scale))

    hist, _, _ = np.histogram2d(local[:, 0], local[:, 1], bins=[width, height],
                                range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    shade = 255 - np.clip(np.log1p(hist.T) / max(np.log1p(hist.max()), 1) * 255, 0, 255)
    image = Image.fromarray(shade[::-1].astype(np.uint8)).convert("RGB")  # flip so +e2 is up the page
    draw = ImageDraw.Draw(image)

    def to_pixel(p_local):
        return ((p_local[0] - lo[0]) * scale, height - (p_local[1] - lo[1]) * scale)

    for cam in cams:
        pos = geom.frame @ cam.position
        direction = geom.frame @ cam.direction
        x, y = to_pixel(pos)
        dx, dy = direction[0] * 0.25 * scale, -direction[1] * 0.25 * scale
        draw.line([(x, y), (x + dx, y + dy)], fill=(220, 0, 0), width=1)
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(0, 90, 255))
    image.save(path)
