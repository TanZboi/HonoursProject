"""Camera maths and selection logic that need no GPU (M2)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from seg3d.cameras import (Camera, SceneGeometry, exclude_mask, farthest_point_order, interior_candidates,
                           interleave, intrinsics, load_cameras, look_at, make_camera, orbit_candidates,
                           save_cameras, view_features)
from seg3d.config import load_config
from seg3d.scene import up_frame, weighted_quantiles


def test_look_at_maps_eye_to_origin_and_target_onto_the_optical_axis():
    eye, target = np.array([1.0, 2.0, 3.0]), np.array([4.0, -1.0, 0.5])
    view = look_at(eye, target, [0, 0, 1])
    assert np.allclose(view @ np.append(eye, 1), [0, 0, 0, 1])
    in_camera = view @ np.append(target, 1)
    assert np.allclose(in_camera[:2], 0, atol=1e-9)                       # on the optical axis
    assert in_camera[2] == pytest.approx(np.linalg.norm(target - eye))    # z = distance (forward is +z)


def test_look_at_is_a_proper_rotation_and_y_points_down():
    view = look_at([0, 0, 0], [1, 0, 0], [0, 0, 1])   # looking along +x with z up
    R = view[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
    # camera "down" (row 1 of R) must be world -z, and "right" (row 0) world -y when facing +x
    assert np.allclose(R[1], [0, 0, -1]) and np.allclose(R[0], [0, -1, 0])


def test_intrinsics_field_of_view():
    K = intrinsics(640, 480, 90.0)
    assert K[0, 0] == pytest.approx(320) and K[1, 1] == pytest.approx(320)  # tan(45 deg) = 1
    assert np.allclose(K[:, 2], [320, 240, 1])


def test_a_point_projects_to_the_expected_pixel():
    cam = make_camera("a", look_at([0, -5, 0], [0, 0, 0], [0, 0, 1]), 640, 90.0)
    p = cam.world_to_cam @ np.array([1.0, 0.0, 0.0, 1.0])  # 1 m to the right of the axis, 5 m away
    u, v = (cam.K @ p[:3])[:2] / p[2]
    assert (u, v) == (pytest.approx(320 + 320 / 5), pytest.approx(240))


def test_position_direction_and_resize():
    cam = make_camera("a", look_at([1, 2, 3], [1, 2, 10], [0, 1, 0]), 960, 70.0)
    assert np.allclose(cam.position, [1, 2, 3]) and np.allclose(cam.direction, [0, 0, 1])
    small = cam.resized(160)
    assert (small.width, small.height) == (160, 120)
    assert small.K[0, 0] == pytest.approx(cam.K[0, 0] / 6) and np.allclose(small.K[2], [0, 0, 1])
    assert np.allclose(small.position, cam.position)


def test_cameras_json_round_trip(tmp_path):
    cams = [make_camera(f"v{i}", look_at([i, 0, 1], [0, 3, 0], [0, 0, 1]), 320, 70.0) for i in range(3)]
    save_cameras(cams, tmp_path / "c.json")
    back = load_cameras(tmp_path / "c.json")
    for a, b in zip(cams, back):
        assert a.id == b.id and a.source == b.source == "virtual" and (a.width, a.height) == (b.width, b.height)
        assert np.array_equal(a.K, b.K) and np.array_equal(a.world_to_cam, b.world_to_cam)


def test_weighted_quantiles():
    values = np.arange(100, dtype=float)
    assert weighted_quantiles(values, np.ones(100), [0.5])[0] == pytest.approx(49.5, abs=1)
    heavy = np.ones(100)
    heavy[90:] = 1000          # almost all the weight sits at values 90..99
    assert weighted_quantiles(values, heavy, [0.5])[0] > 90


def test_up_frame_is_orthonormal_and_round_trips():
    for up in ([0, 0, 1], [0, -1, 0], [1, 1, 1]):
        frame = up_frame(up)
        assert np.allclose(frame @ frame.T, np.eye(3))
        assert np.allclose(frame[2], np.array(up) / np.linalg.norm(up))
    geom = SceneGeometry(np.array([0, -1.0, 0]), up_frame([0, -1, 0]), np.zeros(3), np.ones(3))
    p = np.array([0.3, 0.2, 0.9])
    assert np.allclose(geom.to_world(p) @ geom.frame.T, p)  # local -> world -> local


def _box_geometry():
    return SceneGeometry(np.array([0, 0, 1.0]), up_frame([0, 0, 1]), np.array([-4.0, -3.0, 0.0]), np.array([4.0, 3.0, 3.0]))


def test_interior_candidates_stay_inside_the_shrunk_box_and_have_the_right_count():
    cfg = load_config()
    geom = _box_geometry()
    views = interior_candidates(geom, cfg, np.random.default_rng(0), 500)
    assert len(views) >= 500
    for view in views:
        eye = -view[:3, :3].T @ view[:3, 3]
        local = geom.frame @ eye
        shrunk_lo = geom.lo + cfg.cameras.margin * (geom.hi - geom.lo)
        shrunk_hi = geom.hi - cfg.cameras.margin * (geom.hi - geom.lo)
        assert (local >= shrunk_lo - 1e-9).all() and (local <= shrunk_hi + 1e-9).all()
        height_fraction = (local[2] - geom.lo[2]) / geom.room_height
        assert cfg.cameras.height_range[0] - 1e-9 <= height_fraction <= cfg.cameras.height_range[1] + 1e-9


def test_orbit_candidates_stay_inside_the_room_and_look_at_targets():
    cfg = load_config()
    geom = _box_geometry()
    targets = np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 0.5]])
    views = orbit_candidates(geom, cfg, np.random.default_rng(1), 300, targets)
    assert len(views) == 300
    for view in views:
        eye = -view[:3, :3].T @ view[:3, 3]
        local = geom.frame @ eye
        assert (local[:2] >= geom.lo[:2]).all() and (local[:2] <= geom.hi[:2]).all()   # never outside the walls
        to_target = [t - eye for t in targets]
        cosines = [view[2, :3] @ d / np.linalg.norm(d) for d in to_target]
        assert max(cosines) == pytest.approx(1.0)  # looking straight at one of the targets


def test_candidates_depend_on_the_seed():
    cfg, geom = load_config(), _box_geometry()
    a = interior_candidates(geom, cfg, np.random.default_rng(5), 100)
    b = interior_candidates(geom, cfg, np.random.default_rng(5), 100)
    c = interior_candidates(geom, cfg, np.random.default_rng(6), 100)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.allclose(a[0], c[0])


def test_farthest_point_order_spreads_points():
    rng = np.random.default_rng(0)
    cluster = rng.normal(0, 0.01, size=(200, 2))            # 200 points piled at the origin
    far = np.array([[10.0, 0], [0, 10.0], [-10.0, 0], [0, -10.0]])
    points = np.vstack([cluster, far])
    order = farthest_point_order(points, 5, np.random.default_rng(1))
    assert len(set(order)) == 5
    assert {200, 201, 202, 203} <= set(order)               # all four far points come before more cluster points
    assert farthest_point_order(points, 10_000, np.random.default_rng(1)).__len__() == len(points)
    assert order == farthest_point_order(points, 5, np.random.default_rng(1))  # deterministic given the seed


def test_interleave_keeps_the_requested_share():
    merged = interleave([f"i{k}" for k in range(70)], [f"o{k}" for k in range(30)], 0.7)
    assert len(merged) == 100 and [m for m in merged if m[0] == "i"] == [f"i{k}" for k in range(70)]
    for n in (10, 50, 100):
        assert abs(sum(m[0] == "i" for m in merged[:n]) - 0.7 * n) <= 1.5
    assert interleave(["a"], ["b", "c"], 0.9) == ["a", "b", "c"]   # a short list does not stall the other


def test_exclude_mask_needs_both_position_and_direction_to_be_close():
    held = [make_camera("h", look_at([0, 0, 0], [1, 0, 0], [0, 0, 1]), 320, 70, source="heldout")]
    near_same = look_at([0.1, 0, 0], [1, 0, 0], [0, 0, 1])      # 0.1 m away, same direction -> excluded
    near_turned = look_at([0.1, 0, 0], [0, 1, 0], [0, 0, 1])    # close but 90 degrees away -> kept
    far_same = look_at([2.0, 0, 0], [3, 0, 0], [0, 0, 1])       # 2 m away, same direction -> kept
    keep = exclude_mask([near_same, near_turned, far_same], held, radius=0.3, angle_deg=20)
    assert keep.tolist() == [False, True, True]
    assert exclude_mask([near_same], [], 0.3, 20).tolist() == [True]


def test_view_features_have_position_and_unit_direction():
    view = look_at([2, 4, 6], [2, 4, 7], [0, 1, 0])
    feature = view_features([view], scale=2.0)[0]
    assert np.allclose(feature[:3], [1, 2, 3]) and np.allclose(feature[3:], [0, 0, 1])
