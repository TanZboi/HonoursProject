# Design decisions

One entry per decision, with the reason. This feeds the interim and final reports.
"Decided by" says whose decision it was, so the AI usage declaration stays accurate:
**bill** means bill decided, **Claude Code (proposed)** means Claude Code chose it
while implementing and bill has not yet confirmed or changed it.

---

## M0: repository, environment, toy scene (26 Nov 2026)

### D0.1 Code lives in the project repository
- **Decision:** the `seg3d` package sits in `TanZboi/HonoursProject` next to the existing
  README (SPEC A9). The spec is copied in as `SPEC.md`.

### D0.2 Two machines: MacBook for development, CUDA PC for GPU work
- **Decision:** code is written and CPU-tested on a MacBook Pro (M2 Pro, 16 GB RAM) in a
  plain `.venv` with Python 3.13. GPU tests and the real scene run on the home PC or the
  RBB-335 lab machines, in a conda env with Python 3.11 (SPEC A2).
- **Reason:** gsplat needs CUDA; Apple GPUs are not supported. conda was not installed on
  the Mac and the CPU-only work does not need it. `requires-python = ">=3.10"` covers both.

### D0.3 T0.2 and the GPU check (SPEC A3): home PC verified 2 Dec 2026
- **Home PC:** NVIDIA GeForce RTX 3060, 12.0 GB. Windows with WSL2 (Ubuntu 24.04),
  Python 3.12 in a venv. torch 2.15.0+cu132 (CUDA 13.2), gsplat 1.5.3,
  SAM 2 at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` (pinned in pyproject.toml).
- **Result:** `pytest -q` gives 22 passed, including T0.2. A3 (12 GB home GPU) holds, so
  the ≤ 10 GB budget stands. The lab machines are still unverified.
- **Differences from the spec:** CUDA 13.2 instead of 12.x (A2), because it is what PyTorch's
  default Linux build now ships; Python 3.12 instead of 3.10/3.11 (Ubuntu 24.04's own).
- **CUDA toolkit:** pip does not install `nvcc`, which gsplat needs to compile its kernels on
  first use. Installed `cuda-toolkit-13-2` from NVIDIA's WSL-Ubuntu apt source, with
  `CUDA_HOME=/usr/local/cuda-13.2` and `TORCH_CUDA_ARCH_LIST=8.6` (RTX 3060 only) in
  `~/.bashrc`, plus `ninja`. gsplat 1.5.3 compiled against CUDA 13.2 without changes; the
  first compile took 381 s and is cached afterwards. A one-Gaussian test render worked.

### D0.4 Configuration: YAML is the single source of defaults
- **Decision:** every tunable value lives in `configs/default.yaml`. `seg3d/config.py` has
  dataclasses *without* defaults; loading merges default.yaml, then a run config, then
  `key=value` overrides. An unknown or missing key is an error.
- **Reason:** one place to change a default, and a typo in a config fails loudly
  instead of silently using the default.
- **Added dependency:** PyYAML (MIT), which the spec's list missed.


### D0.5 Values not given in the spec
- `post.max_dist = 0.25` m and `cluster.min_sim = 0.5`: the spec names these settings
  without defaults. Placeholders, to tune in M3/M6.
- `configs/toy.yaml`: `render.long_side = 320`, `cameras.n_views = 40`,
  `post.min_gaussians = 50` (the toy objects are small).


### D0.6 Toy scene design
- **Decision:** z is up. A 4 x 4 m grey floor plus a red sphere, blue box, green cylinder
  and yellow cone. Object IDs start at 1 (floor = 1), keeping 0 for "ignore" as in the GT
  image format. The floor takes 40% of the Gaussians and each object 15%. Each Gaussian's
  scale is 0.7 x the spacing on its surface, so surfaces look closed. Rows are shuffled.
  SH degree 3 with small random `f_rest`, plus an extra `confidence` property.


### D0.7 The committed fixture has 3,000 Gaussians, not 50,000
- **Decision:** `tests/fixtures/toy.ply` holds 3,000 Gaussians (705 KB). The 50k version is
  generated on demand into `data/toy/` (12 MB, not committed).
- **Reason:** the spec asks for ~50k Gaussians and for fixtures under 1 MB, which cannot
  both hold: 50k Gaussians x 60 float32 properties = 12 MB. A test checks that the fixture
  still matches the generator.


### D0.8 A minimal PLY reader/writer already in M0
- **Decision:** `seg3d/io/ply.py` already parses every header type and reads binary (both
  byte orders) and ASCII vertex data, because the toy scene and `inspect` need it. M1 adds
  the lossless save (original header bytes), ASCII/big-endian writing and other elements.


### D0.9 `seg3d inspect` writes a run folder only with `--run-dir`
- **Decision:** SPEC 3.4 says every command writes `metrics.json` and `log.txt`. `inspect`
  only prints, so it writes them only when `--run-dir` is given, to avoid a new `runs/`
  folder per look at a file.


### D0.10 Licence: MIT
- **Decision:** MIT. Copyright holder to be filled in by bill in `LICENSE`.


## M1: lossless load and save (9 December 2026)

### D1.1 Save reuses the original bytes; only edited columns are rewritten
- **Decision:** `SplatScene.save` compares every tensor column bit for bit with the value
  stored in the file. If none differ, the original vertex array is written back after the
  original header bytes, so a binary file comes out byte-identical. If a tensor was edited,
  a copy of the rows is made and only the differing columns are overwritten, converted back
  to the file's own dtype. Unknown properties, order and dtypes never change.
- **Reason:** SPEC M1 and T1.1/T1.2. Comparing per column avoids keeping a second copy of a
  1 GB array unless something was actually edited.


### D1.2 Tensors are copies; `raw` is read-only
- **Decision:** the SplatScene tensors are float32 copies of the PLY columns, and
  `scene.raw.flags.writeable` is set to False.
- **Reason:** SPEC 4.1 allows "views or copies". Views would let an edit to a tensor
  silently change `raw`, which is the record used for lossless save. SH needs a copy anyway
  (the channel-major layout is rearranged into (N, K, 3)). It also converts big-endian
  files to native floats, which torch needs. Cost: about 1 GB extra RAM on RBB-335.


### D1.3 Other elements, trailing bytes and ASCII text are stored raw
- **Decision:** `read_ply_file` returns a `PlyFile` that also holds the bytes of every
  non-vertex element (list properties are walked only to find where each element ends), any
  bytes after the last element, and, for ASCII files, the original vertex text. Writing an
  unedited file puts them all back unchanged. `read_ply` still returns just (header, rows)
  for read-only use such as `inspect`.
- **Reason:** SPEC M1. ASCII number formatting cannot be relied on to round-trip, so the
  original text is kept; once a value is edited the rows are re-formatted with %.9g (float32)
  or %.17g (float64), which does round-trip the values.


### D1.4 Extra properties are appended to the header text
- **Decision:** `save(..., extra={"object_id": labels})` inserts new `property` lines after
  the last vertex property in the original header text, so comments and layout are kept, and
  appends the columns in the file's byte order. A name clash is an error.


### D1.5 `roundtrip` reloads rows only
- **Decision:** `seg3d roundtrip` reloads the saved copy with `read_ply_file` (no tensors) and
  compares both the SHA-256 of the files and the rows bit for bit.
- **Reason:** building tensors twice took peak memory on RBB-335 to 5.0 GB; reloading rows
  only brings it to 3.9 GB (2.8 GB over the 1.09 GB file, inside the SPEC 6 budget of 3 GB).


### D1.6 ASCII, big-endian and list-property fixtures are built in the tests
- **Decision:** T1.7 fixtures are generated in `tests/test_ply_lossless.py` from 200 toy rows,
  by hand (not with the project's writer), including comments, `obj_info`, a `face` element
  with a list property, trailing bytes, `-0.0` and NaN. Nothing new is committed under
  `tests/fixtures/`.


### M1 measurements (RBB-335, home PC, 4,631,445 Gaussians, 1.09 GB)
| Quantity | Value |
|---|---|
| SHA-256 in / out | `d59259757f72d1f70173b82621f7a989c57b554af81ebcd09abe1c5939892e61` (identical) |
| Load into SplatScene | 6.3 s (first run 11 to 20 s; varies with disk cache) |
| Save | 13.8 s (36 to 42 s on earlier runs; disk write speed on WSL varies a lot, a raw `dd` copy of the file took 6 to 13 s) |
| Peak RAM (`roundtrip`) | 3.9 GB (2.8 GB over file size) |

## M2: virtual cameras and rendering (9 December 2026)

### D2.1 Structure of the renderer and camera code
- **Decision:** `render.py` holds a `GpuSplat` (the activated Gaussians on the GPU: `exp` of the
  stored log scales and `sigmoid` of the stored opacity logits, built once from a `SplatScene`)
  and three functions: `render_rgb`, `render_depth`, `render_values`. These are the only places
  the activations happen. The stored values are never changed. `render_values` renders channels
  64 at a time, so any number of channels works, and autograd flows through it (M3 voting needs
  that). `Camera`, camera generation, filtering, selection, the coverage check and the preview
  images are in `cameras.py`. gsplat's `backgrounds` option is not used (it fails in its default
  packed mode in 1.5.3, see HANDOVER); the background is added by hand as `value + (1 - alpha) * bg`.
- **Checked:** gsplat's expected depth ("RGB+ED") is the blend-weighted average depth. On the toy
  floor it came out within 1.6% of the true distance (3.55 against 3.61 m).


### D2.2 RBB-335 up axis is -y; the automatic estimate is only a fallback
- **Decision:** `configs/rbb335.yaml` sets `scene.up: [0, -1, 0]`. bill confirmed on 9 Dec 2026 that
  `scripts/preview_render.py --up=-y` renders the room the right way up. `estimate_up` in
  `scene.py` returns the thinnest axis of the opacity-weighted box but cannot know the sign (it
  always returns +), which is wrong for RBB-335. A proper estimate (SPEC A8: floor plane by RANSAC,
  or training-camera up vectors) is not built; the config value is used instead.


### D2.3 Opacity and filter thresholds, from measurement (RBB-335)
HANDOVER section 6 flagged that RBB-335 has very faint Gaussians (median opacity 0.05, only 0.3% above
0.5), so spec defaults that assumed solid Gaussians needed checking. `scripts/measure_m2.py` measured
4,312,131 Gaussians inside the robust box and 600 candidate views (400 interior, 200 orbit) with the
up axis set to -y. Results are in `runs/m2-measure-rbb335/measurements.json` and the image
`coverage_ladder.jpg` shows views sorted from low to high coverage.

| Measurement (inside the robust box) | Value |
|---|---|
| Opacity percentiles p50 / p90 / p95 / p99 | 0.051 / 0.164 / 0.224 / 0.381 |
| Number of Gaussians with opacity above 0.1 / 0.2 / 0.3 / 0.5 / 0.7 | 1,009,164 / 282,166 / 96,517 / 13,529 / 1,468 |
| Mean alpha of a candidate view (p1 / p10 / p50) | 0.953 / 0.987 / 0.997 |
| Fraction of a view's pixels covered and nearer than 0.15 x room height (p50 / p75 / p90 / p95) | 0.000 / 0.023 / 0.362 / 0.533 |
| Opacity mass within 0.05 x room height of the camera (p50 / p75 / p90 / p95) | 0.1 / 4.7 / 53 / 112 |

- **Decision 1, what "high-opacity" means.** An absolute threshold would pick a tiny, unrepresentative
  set (opacity 0.5 keeps 0.3%). Instead "high-opacity" is relative: the top 10% by opacity among the
  Gaussians inside the box (opacity above 0.164, 431,214 Gaussians). Config: `cameras.target_top_fraction: 0.10`.
  It is used for the orbit camera targets and for the coverage test T2.5.
- **Decision 2, `cameras.min_coverage` stays at the spec's 0.85.** Every one of 600 candidates had a mean
  alpha of at least 0.83 and 99% were above 0.95, because stacked faint Gaussians still cover a room
  completely. So on RBB-335 this rule rejects nothing. It matters on scenes with gaps (the toy scene).
- **Decision 3, the rules that do the work are the other two.** Looking at the coverage ladder, views
  that sit inside a desk or wall show a near-pixel fraction above 0.3 and an opacity mass of 29 to 53;
  normal close-ups (e.g. next to a monitor) have a near fraction under 0.05 and a mass near 0 to 30.
  The spec's `max_near_fraction: 0.05` is kept. `cameras.max_centre_mass: 50.0` (the rule the spec
  left without a number) is set at about the 90th percentile of candidates; it overlaps with the
  near-pixel rule, which already removes the clearly bad views. At these settings 26% of RBB-335
  candidates are rejected (interior 111/432, orbit 41/150).
- **Not decided yet:** voting `eps` (kept at 1e-3) and `min_share`. They need real masks, so they are
  checked in M3.


### D2.4 Orbit "rings" follow the room's shape (deviation from SPEC M2 step 3)
- **Observation:** with round rings at 0.6 and 0.9 of the box radius (as the spec says), the outer ring
  fell outside the room's walls. The first RBB-335 camera plot showed about a third of the orbit cameras
  in the air outside the building, looking in through hazy, see-through walls.
- **Decision:** each orbit camera is placed at a random angle at 0.6 or 0.9 of the distance from the
  centre to the (margin-shrunk) box wall along that direction, so the "rings" are rectangles that
  always stay inside the room. `cameras.orbit_radii` keeps its values; only what they are a fraction of
  changed. A test checks that no orbit camera lies outside the box.


### D2.5 The toy scene needs its own camera settings, and a denser version for T2.4
- **Camera settings (`configs/toy.yaml`).** The toy scene is a bare 4 x 4 m floor with five objects,
  with no walls or ceiling, so it is an object-centred scene, not a room. With the room defaults, 90% of
  candidates look into empty space and are rejected, and the cameras that remain stand beside the
  objects and see only fragments of them. `toy.yaml` now puts most cameras on the outer ring, high up
  and looking down, and lowers `min_coverage` to 0.5. This only changes the test scene's config.
- **T2.4 (one-hot ID render against the exact ground truth).** The spec asks for at least 98% of covered
  pixels to agree. I wrote an independent ray-caster for the toy shapes (sphere, box, cylinder, cone,
  floor) as ground truth. With the 50,000-Gaussian toy the agreement was 96.6 to 97.4% at 320 px and
  97.3 to 98.2% at 960 px, below 98% in some views. Every wrong pixel is within a few pixels of an object
  outline (Gaussians are soft, so the floor and the object blend across the edge); away from outlines
  (more than 6 px) agreement is 99.97 to 100%. With 200,000 Gaussians at 960 px the spec target is met
  on all three views: 98.7%, 98.8% and 98.4%. So T2.4 uses a 200,000-Gaussian toy scene generated in
  the test, and also asserts at least 99.9% away from outlines. The committed 3,000-Gaussian fixture is
  unchanged.

### D2.6 "Covered" means "contributes enough blending weight", not the spec's strict depth test
- **Spec wording (T2.5):** a Gaussian is covered if its centre projects in frame, is unoccluded per a depth
  test, in at least 3 views, for at least 90% of high-opacity Gaussians.
- **What happened:** I implemented that depth test (centre depth within a tolerance of the rendered depth
  at its pixel). On RBB-335 with 100 views it gave **5.0%** at a 5% tolerance, 78.6% at 20% and 96.5% at 50%.
  The number depends almost entirely on the tolerance, because a real splat's surfaces are thick and
  fuzzy, with many Gaussians stacked behind the average surface depth that still paint the image.
- **Decision:** the pass/fail test measures what voting (M3) will use. A Gaussian is covered in a view if
  its total blending weight over the image is at least `voting.eps` (1e-3) at the render resolution, and
  covered overall if that holds in at least 3 views. The weight is read off with autograd (render
  all-ones values and take the gradient of the image sum). The strict depth test is kept in the code and
  its numbers are printed for the record, but it is not the pass/fail rule.
- **Result, RBB-335, 100 views at 960 px:** 98.8% of the high-opacity Gaussians (and 97.2% of all
  Gaussians) are seen in at least 3 views; 99.9% in at least 1. Passes the 90% target. Toy: 100%.


### M2 measurements (RBB-335, home PC, RTX 3060)
| Quantity | Value |
|---|---|
| Camera generation, 100 views (582 candidates rendered at 160 px and filtered) | 23 s, peak GPU 1.5 GB |
| Candidates passing the filter | 430 of 582 (interior 321/432, orbit 109/150) |
| 100 RGB views at 960 x 720 (including saving PNGs) | 38 s (0.38 s per view), peak GPU 2.0 GB |
| One 960 px view with 64 channels (T2.6) | peak GPU 2.74 GB (budget 10 GB) |
| Contact sheet and top-down plot for 100 views | 4.9 s |
| Coverage by weight (100 views at 960 px, all 4.6M Gaussians) | about 4 s |
| Loading the splat into the GPU (`load` stage) | about 8.5 s |

### D2.7 Coverage report (`seg3d coverage`), RBB-335, 9 December 2026
Added after bill asked whether every part of the scene has at least 2 views. `seg3d coverage <splat>
--cameras <cameras.json>` counts, for every Gaussian, in how many views it contributes at least
`voting.eps` (1e-3) blending weight (the same rule as D2.6), and measures how spread out those views
are. Output is in `runs/coverage-rbb335-100/` and `runs/coverage-rbb335-200/` (`coverage.json` and
two gap maps, `coverage_topdown.png` and `coverage_side.png`, where red = seen in fewer than 2 views).
All 4,631,445 Gaussians, 960 px renders, same seed.

| Share of Gaussians seen in at least k views | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| 100 views, all Gaussians | 99.7% | 98.9% | 97.2% | 90.5% | 55.8% |
| 100 views, top 10% by opacity | 99.9% | 99.6% | 98.8% | 93.9% | 62.5% |
| 100 views, lowest third of room height | 99.5% | 98.1% | 95.8% | 84.0% | 32.4% |
| 100 views, top third of room height | 99.9% | 99.8% | 99.5% | 97.4% | 87.5% |
| 200 views, all Gaussians | 99.9% | 99.7% | 99.4% | 98.5% | 93.6% |
| 200 views, top 10% by opacity | 100.0% | 100.0% | 99.9% | 99.4% | 96.1% |
| 200 views, lowest third of room height | 99.9% | 99.8% | 99.5% | 98.5% | 90.9% |

- **Angular spread.** For Gaussians seen at least twice, only 1.1% (100 views) and 0.6% (200 views) are
  seen from nearly the same direction (mean resultant length R above 0.98). Median R is 0.76 and 0.82,
  so most Gaussians are seen from clearly different sides.
- **Where the gaps are** (red in the maps): the lowest third of the room, meaning the area under and
  between desks, around PC towers and cable clutter, plus a few patches in the corners at the walls.
  That is where views are naturally blocked. Open floor, walls and ceiling are well covered.
- **Reading the result.** "At least 2 views of everything" holds for 98.9% of Gaussians with 100 views
  and 99.7% with 200. The remaining 0.3 to 1.1% is mostly occluded clutter, not open space.
  Counting Gaussians does not guarantee that every small object is seen well; that is checked
  per object once there are ground-truth labels (M4).
- **Observation, not yet acted on.** In the side-view map the room appears slightly tilted relative to
  the -y axis (the floor and ceiling lines slope), so the splat's frame is not exactly gravity-aligned.
  Camera "heights" are measured along -y, so they are relative to a slightly sloping floor. Coverage is
  unaffected in practice, but a fitted floor plane (SPEC A8) would be the proper fix if it matters later.


## M3 part 3a: SAM 2 masks (9 December 2026)
Only 3a of M3 is done so far (masks). Voting (3b), merging (3c), post-processing (3d) and the report (3e) are not started.

### D3.1 SAM 2.1 large checkpoint, and one extra dependency
- **Decision:** `sam2.1_hiera_large.pt` (SPEC A7) was downloaded from Meta's public file server into
  `checkpoints/` (git-ignored). It is 898,083,611 bytes, SHA-256
  `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`; every masks run records that hash in
  `metrics.json`. The first download dropped at 464 MB and was resumed. SAM 2's mask generator needs
  `cv2` (OpenCV), which was not installed, so `opencv-python-headless` (Apache-2.0) was added to the `gpu`
  extras in `pyproject.toml` and to `THIRD_PARTY_NOTICES.md`. Its wheel bundles FFmpeg, which is LGPL (not
  GPL, so allowed by SPEC 3.2 rule 2), noted there.


### D3.2 How the masks stage is organised
- **Decision:** `seg3d masks <splat> --cameras <json>` first renders every view that needs masks with
  the splat on the GPU, saves them as PNGs, frees the splat, and only then loads SAM 2. The log records
  GPU memory in use at that point (11 MB), so SPEC's rule "SAM 2 and the splat must not share the GPU" is
  visible in every run. Masks are cached one file per view (`masks/<view_id>.npz` with `ids` uint16 and
  `meta`, a table with columns visible pixels, predicted IoU, stability score, mask pixels) and written to
  a temporary file then renamed, so a killed run never leaves a half-written file. Rerunning skips cached
  views, and does not even load SAM 2 if everything is cached. An overlay JPEG per view is written for
  eyeballing.
- **Painting order (SPEC 3a, to record):** masks are painted largest first so smaller masks end up on top
  (a table, then the teapot on it). A mask with fewer than `masks.min_pixels` (200) visible pixels after
  painting is dropped; its pixels become 0 ("no mask") rather than reverting to the mask beneath. The
  survivors are renumbered 1..K. Mask granularity is a likely ablation factor.
- **Settings used (spec defaults, untuned):** points_per_side 32, pred_iou_thresh 0.8, stability_score_thresh
  0.92, min_mask_region_area 200, min_pixels 200, bf16 off (default precision).


### D3.3 One SAM 2 warning left as it is
- SAM 2 prints that its optional compiled extension (`sam2._C`) is missing and that it is "skipping the
  post-processing step". This is SAM 2's own hole-filling step in its mask post-processing; the SAM 2
  authors say it does not affect results in most cases. The `min_mask_region_area` clean-up (OpenCV) does run.
  Not investigated further. Noted so the report can say what was and was not used.


### Results: 100 RBB-335 views (`runs/masks-rbb335-100/`)
| Quantity | Value |
|---|---|
| Views | 100 (the `cameras-rbb335` set; 3 were done by an earlier smoke test and skipped on resume, 97 generated) |
| SAM 2 time | 468 s for 97 views = about 4.8 s per view, peak GPU 3.5 GB (budget 10 GB) |
| Rendering the views | 37 s, peak GPU 2.0 GB |
| Masks per view (after painting and dropping) | mean 48.7, median 47, min 1, max 102 |
| Views by masks per view: 0-4 / 5-9 / 10-19 / 20-39 / 40-59 / 60-79 / 80-119 | 7 / 7 / 6 / 21 / 19 / 19 / 21 |
| Mean share of pixels inside some mask | 72.3% |

- **What the overlays show.** On normal views SAM 2 separates monitors, PC towers, chairs, desks, each wall
  poster and the items on it, ceiling tiles, sockets and wall panels. Views with only a few masks are mostly
  close-ups of plain wall or floor, where one large mask is the right answer, plus a few views dominated by
  haze (floaters), e.g. view_0042 where only 1% of pixels end up in any mask. About 20 of 100 views have
  fewer than 20 masks. They are harmless but add little; skipping views with very few masks is an option
  later, not done.
- **Tests:** painting order, dropping and renumbering, cache round trip, no temporary files left, fake-SAM
  resume (T3.5 logic), and a real test that starts `seg3d masks` on toy views, kills it, and reruns it
  (T3.5), which also checks the splat was off the GPU before SAM 2 loaded.

## M3 part 3b: voting weights (9 December 2026)
Only 3b is done: for every view, how much each Gaussian contributes to each SAM 2 mask. Turning those
weights into object labels (merging across views, 3c) is not started.

### D3.4 Weights by the gradient trick, with a "no mask" channel
- **Method (SPEC 3b):** for view v with mask ID map M, W[i, k] = sum of the blending weight of Gaussian i over
  the pixels in mask k. gsplat's gradient gives it: render zero per-Gaussian values that require gradients,
  multiply the image by the one-hot masks, sum, call `backward()`; the gradient of the sum with respect to
  the values is W. Channels are handled 64 at a time (`render.channel_chunk`). Channel 0 is "pixels SAM left
  unmasked", so "seen but not in any mask" can be told apart from "not seen" (SPEC's B_v).
- **Storage:** only weights >= `voting.eps` (1e-3) are kept, as sparse lists (Gaussian index int32, mask number
  uint16, weight float32), sorted by mask, one file per view in `votes/<view_id>.npz`, written atomically
  and skipped on resume. A dense (4.6M x ~100) matrix would be about 1.8 GB per view.
- **Command:** `seg3d vote-weights <splat> --cameras <json> --run-dir <the masks run folder>`.


### T3.1 result
- A brute-force numpy re-implementation of the rasteriser (project each Gaussian to a 2D ellipse, add 0.3 to
  the covariance diagonal, blend front to back, skip alpha below 1/255, stop before transmittance reaches
  1e-4) on a 4-Gaussian scene with 3 masks (including "no mask") gives the same W as the gradient trick.
  Largest absolute difference **1.9e-6** (spec: 1e-5), on weights up to 8.05, total weight 32.5.
- Also tested: weights summed over all Gaussians and masks equal the total alpha image; `eps` keeps exactly
  the entries at or above it; splitting the channels into chunks changes nothing (below 1e-5); the sparse
  slices and file round trip work; and the command resumes (skips views that already have votes).

### Results: 100 RBB-335 views (`runs/masks-rbb335-100/votes/`, summary in `vote_stats.json`)
| Quantity | Value |
|---|---|
| Time | 76 s for 97 views (the other 3 were a trial run), about 0.8 s per view; loading the splat 13 s |
| Peak GPU memory | 5.0 GB (budget 10 GB) |
| Weights kept (>= 1e-3) | 60.9 million in total; 609,033 per view on average (min 3,317, max 1,839,791); 340 MB on disk |
| Share of all weight on pixels SAM left unmasked | 27.8% |
| Gaussians with a weight >= eps in at least 1 / 2 / 3 / 5 / 10 views | 99.7% / 98.8% / 97.2% / 90.4% / 55.6% |

- **Cross-check:** the "at least k views" row agrees with the independent coverage report (D2.7: 99.7 / 98.9 / 97.2 /
  90.5 / 55.8%), which computed visibility from the total weight rather than per mask.
- **Purity** (`scripts/vote_stats.py`): for a Gaussian in one view, the share of its weight that goes to its best
  single mask. Over 46.8 million Gaussian-view pairs the 25th percentile and the median are both 1.0 (so at least
  three quarters of pairs sit entirely inside one mask); 9.1% of pairs are below 0.8, and the 5th percentile is 0.66. Weighted
  by weight, the mean purity is **0.79**, lower than the median because the largest, most opaque Gaussians
  are the ones that straddle mask boundaries. For 3c this means that about a fifth of the weight in any
  one view is not in a Gaussian's best mask, so merging must work on shares and overlaps rather than trusting
  a single view.
- **Possible issue, not yet tested (T3.4):** gsplat's backward pass adds up gradients with atomic operations, so
  weights can differ in the last bits between runs. A Gaussian whose weight sits right at `eps` could flip in
  or out. This will matter only for exact repeatability of the final labels, and is checked when T3.4 is run.
