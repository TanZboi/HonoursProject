"""M3 part 3a: painting masks into an ID map, the cache, and resuming (CPU, with a fake SAM)."""

import numpy as np
import pytest
from PIL import Image

from seg3d.masks import (META_COLUMNS, ids_unique, load_mask_file, overlay_image, paint_masks, run_masks,
                         save_mask_file, summarise_cached)


def mask(shape, rows, cols, iou=0.9, stability=0.95):
    seg = np.zeros(shape, dtype=bool)
    seg[rows[0]:rows[1], cols[0]:cols[1]] = True
    return {"segmentation": seg, "predicted_iou": iou, "stability_score": stability}


def test_smaller_masks_are_painted_over_larger_ones():
    shape = (10, 10)
    table = mask(shape, (0, 10), (0, 10), iou=0.8)        # fills the image
    teapot = mask(shape, (3, 6), (3, 6), iou=0.99)        # 9 pixels on top of it
    for order in ([table, teapot], [teapot, table]):       # the input order must not matter
        ids, meta = paint_masks(order, shape, min_pixels=1)
        assert ids.dtype == np.uint16
        assert (ids[3:6, 3:6] == 2).all()                  # the small mask wins where they overlap
        assert (ids == 1).sum() == 100 - 9                 # the big one keeps the rest
        # meta rows follow the ID order: ID 1 = table, ID 2 = teapot
        assert meta[0, META_COLUMNS.index("predicted_iou")] == pytest.approx(0.8)
        assert meta[1, META_COLUMNS.index("predicted_iou")] == pytest.approx(0.99)
        assert meta[0, META_COLUMNS.index("visible_pixels")] == 91 and meta[0, META_COLUMNS.index("mask_pixels")] == 100


def test_masks_with_too_few_visible_pixels_are_dropped_and_ids_renumbered():
    shape = (10, 10)
    big = mask(shape, (0, 10), (0, 5))                     # 50 px
    sliver = mask(shape, (0, 10), (7, 8))                  # 10 px
    hidden = mask(shape, (2, 4), (1, 3))                   # 4 px, sits on top of `big`
    tiny_left = mask(shape, (8, 9), (9, 10))               # 1 px
    ids, meta = paint_masks([big, sliver, hidden, tiny_left], shape, min_pixels=5)
    assert sorted(ids_unique(ids).tolist()) == [1, 2]      # only the 50 px mask and the 10 px sliver survive...
    assert len(meta) == 2 and meta[:, 0].tolist() == [46, 10]   # ...and `big` lost the 4 px that `hidden` covered
    assert ids[8, 9] == 0 and (ids[2:4, 1:3] == 0).all()       # pixels of dropped masks become "no mask"


def test_no_masks_gives_an_empty_map():
    ids, meta = paint_masks([], (6, 8), min_pixels=1)
    assert ids.shape == (6, 8) and ids.max() == 0 and meta.shape == (0, len(META_COLUMNS))


def test_cache_file_round_trip_and_no_temporary_file_left(tmp_path):
    ids = np.arange(12, dtype=np.uint16).reshape(3, 4)
    meta = np.ones((2, len(META_COLUMNS)), dtype=np.float32)
    save_mask_file(tmp_path / "v.npz", ids, meta)
    back_ids, back_meta = load_mask_file(tmp_path / "v.npz")
    assert np.array_equal(ids, back_ids) and back_ids.dtype == np.uint16 and np.array_equal(meta, back_meta)
    assert [p.name for p in tmp_path.iterdir()] == ["v.npz"]
    with np.load(tmp_path / "v.npz") as f:
        assert f["meta_columns"].tolist() == META_COLUMNS


class FakeSam:
    """Stands in for SAM 2: proposes one square mask per call and can be told to crash."""

    def __init__(self, crash_after=None):
        self.calls, self.crash_after = 0, crash_after

    def generate(self, rgb):
        if self.crash_after is not None and self.calls >= self.crash_after:
            raise KeyboardInterrupt("simulated kill")
        self.calls += 1
        return [mask(rgb.shape[:2], (0, 4), (0, 4))]


def make_views(tmp_path, n):
    views = {}
    for i in range(n):
        path = tmp_path / f"v{i}.png"
        Image.fromarray(np.full((8, 8, 3), 40 * i, dtype=np.uint8)).save(path)
        views[f"v{i}"] = path
    return views


def test_t3_5_resume_does_not_redo_cached_views(tmp_path):
    views = make_views(tmp_path, 6)
    out = tmp_path / "out"

    first = FakeSam(crash_after=3)                          # "kill" the run after 3 views
    with pytest.raises(KeyboardInterrupt):
        run_masks(views, out, lambda: first, min_pixels=1, log=lambda m: None)
    assert first.calls == 3 and len(list((out / "masks").glob("*.npz"))) == 3
    assert not list((out / "masks").glob("*.tmp.npz"))

    second = FakeSam()
    counts = run_masks(views, out, lambda: second, min_pixels=1, log=lambda m: None)
    assert second.calls == 3                                # only the 3 missing views were done
    assert counts == {"n_views": 6, "skipped_cached": 3, "generated": 3}
    assert len(list((out / "masks").glob("*.npz"))) == 6 and len(list((out / "overlays").glob("*.jpg"))) >= 3

    third = FakeSam()
    run_masks(views, out, lambda: third, min_pixels=1, log=lambda m: None)
    assert third.calls == 0                                 # nothing left to do
    assert summarise_cached(out, list(views))["masks_per_view"]["mean"] == 1.0


def test_generator_is_not_created_when_everything_is_cached(tmp_path):
    views = make_views(tmp_path, 2)
    run_masks(views, tmp_path / "out", FakeSam, min_pixels=1, log=lambda m: None)

    def explode():
        raise AssertionError("SAM 2 should not even be loaded")

    run_masks(views, tmp_path / "out", explode, min_pixels=1, log=lambda m: None)


def test_overlay_tints_masks_and_leaves_the_rest():
    rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
    ids = np.zeros((4, 4), dtype=np.uint16)
    ids[:2] = 1
    out = np.asarray(overlay_image(rgb, ids))
    assert (out[2:] == 100).all() and not (out[:2] == 100).all()
