"""M1 acceptance tests T1.1 to T1.7: loading and saving a splat changes nothing.

The ASCII, big-endian and "extra element" variants are built here by hand from a few rows
of the toy fixture (without using the project's writer), so the tests do not just check the
writer against itself.
"""

import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO_ROOT
from seg3d.io.ply import bitwise_differences, read_ply_file
from seg3d.scene import SplatScene
from seg3d.utils.runlog import sha256_file

N_ROWS = 200


def _without_column(rows: np.ndarray, drop: str) -> np.ndarray:
    """Copy of a structured array without one column, as a packed array (no padding gap)."""
    keep = [n for n in rows.dtype.names if n != drop]
    out = np.empty(len(rows), dtype=[(n, rows.dtype[n]) for n in keep])
    for n in keep:
        out[n] = rows[n]
    return out


# ---------------------------------------------------------------- hand-built fixtures

def _variant_bytes(rows: np.ndarray, fmt: str, with_face: bool) -> bytes:
    """Build a PLY file by hand: format is 'ascii', 'binary_little_endian' or 'binary_big_endian'.

    with_face adds comments, obj_info, a second element with a list property, and trailing bytes.
    """
    names = rows.dtype.names
    head = ["ply", f"format {fmt} 1.0"]
    if with_face:
        head += ["comment made by test_ply_lossless", "obj_info something=1"]
    head.append(f"element vertex {len(rows)}")
    head += [f"property float {n}" for n in names]
    if with_face:
        head += ["element face 2", "property list uchar int vertex_indices", "property float quality"]
    head.append("end_header")
    header = ("\n".join(head) + "\n").encode("ascii")

    faces = [(3, [0, 1, 2], 0.5), (4, [1, 2, 3, 4], 1.5)]
    if fmt == "ascii":
        body = b"".join((" ".join("%.9g" % v for v in row) + "\n").encode() for row in rows)
        if with_face:
            body += b"".join(f"{n} {' '.join(map(str, idx))} {q}\n".encode() for n, idx, q in faces)
            body += b"\n"  # trailing blank line
    else:
        order = "<" if fmt == "binary_little_endian" else ">"
        body = rows.astype(rows.dtype.newbyteorder(order)).tobytes()
        if with_face:
            for n, idx, q in faces:
                body += bytes([n]) + np.array(idx, order + "i4").tobytes() + np.array([q], order + "f4").tobytes()
            body += b"TRAILER"
    return header + body


@pytest.fixture(scope="module")
def toy_rows(toy_ply):
    rows = read_ply_file(toy_ply).vertex[:N_ROWS].copy()
    rows = rows.astype(rows.dtype.newbyteorder("="))
    rows["x"][0] = -0.0           # negative zero must survive
    rows["y"][1] = np.nan         # and so must NaN
    return rows


VARIANTS = [
    ("binary_little_endian", False), ("binary_little_endian", True),
    ("binary_big_endian", False), ("binary_big_endian", True),
    ("ascii", False), ("ascii", True),
]


@pytest.fixture(params=VARIANTS, ids=[f"{f}-{'extras' if e else 'plain'}" for f, e in VARIANTS])
def variant(request, toy_rows, tmp_path):
    fmt, with_face = request.param
    path = tmp_path / "variant.ply"
    path.write_bytes(_variant_bytes(toy_rows, fmt, with_face))
    return path


# ---------------------------------------------------------------- T1.1 and T1.2

def test_t1_1_byte_identity_toy(toy_ply, tmp_path):
    out = tmp_path / "out.ply"
    SplatScene.from_ply(toy_ply).save(out)
    print("SHA-256 in :", sha256_file(toy_ply))
    print("SHA-256 out:", sha256_file(out))
    assert out.read_bytes() == toy_ply.read_bytes()


def test_t1_1_t1_7_byte_identity_all_formats(variant, tmp_path):
    out = tmp_path / "out.ply"
    SplatScene.from_ply(variant).save(out)
    assert out.read_bytes() == variant.read_bytes()


def test_t1_2_attribute_identity(variant, tmp_path):
    first = SplatScene.from_ply(variant)
    out = tmp_path / "out.ply"
    first.save(out)
    second = SplatScene.from_ply(out)
    assert bitwise_differences(first.raw, second.raw) == []
    assert first.raw.dtype.names == second.raw.dtype.names  # names and order


def test_t1_2_attribute_identity_toy(toy_ply, tmp_path):
    first = SplatScene.from_ply(toy_ply)
    first.save(tmp_path / "out.ply")
    assert bitwise_differences(first.raw, SplatScene.from_ply(tmp_path / "out.ply").raw) == []


def test_bitwise_compare_sees_negative_zero_and_nan_payloads():
    a = np.zeros(2, dtype=[("v", "<f4")])
    b = a.copy()
    b["v"][0] = -0.0
    assert bitwise_differences(a, b) == ["column 'v': 1 rows differ"]  # 0.0 == -0.0 but bits differ
    c = a.copy()
    c["v"].view("<u4")[1] = 0x7FC00001  # a NaN with a different payload
    d = a.copy()
    d["v"].view("<u4")[1] = 0x7FC00002
    assert len(bitwise_differences(c, d)) == 1


@pytest.mark.scene
def test_t1_1_real_scene(tmp_path):
    import os
    path = os.environ["SEG3D_SCENE"]
    scene = SplatScene.from_ply(path)
    out = tmp_path / "out.ply"
    scene.save(out)
    sha_in, sha_out = sha256_file(path), sha256_file(out)
    print("SHA-256 in :", sha_in)
    print("SHA-256 out:", sha_out)
    assert sha_in == sha_out
    assert bitwise_differences(scene.raw, read_ply_file(out).vertex) == []  # rows only, to save memory


# ---------------------------------------------------------------- T1.3 extra properties

def test_t1_3_confidence_survives(toy_ply, tmp_path):
    scene = SplatScene.from_ply(toy_ply)
    assert "confidence" in scene.raw.dtype.names
    out = tmp_path / "out.ply"
    scene.save(out)
    again = SplatScene.from_ply(out)
    assert again.raw["confidence"].tobytes() == scene.raw["confidence"].tobytes()


# ---------------------------------------------------------------- T1.4 SH layout

def _two_gaussian_ply(path):
    """Degree 1 splat (K = 4, so 3 coefficients per channel in f_rest_0..8) with known values."""
    names = (["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(9)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    rows = np.zeros(2, dtype=[(n, "<f4") for n in names])
    for g in range(2):
        for i, n in enumerate(names):
            rows[n][g] = 100 * g + i  # every value is different and tells us where it came from
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
              + "".join(f"property float {n}\n" for n in names) + "end_header\n")
    path.write_bytes(header.encode() + rows.tobytes())
    return rows


def test_t1_4_sh_layout(tmp_path):
    path = tmp_path / "two.ply"
    rows = _two_gaussian_ply(path)
    scene = SplatScene.from_ply(path)
    assert scene.sh_degree == 1 and tuple(scene.sh.shape) == (2, 4, 3)

    for g in range(2):
        for c in range(3):
            assert scene.sh[g, 0, c] == rows[f"f_dc_{c}"][g]               # DC first
            for j in range(3):
                # channel-major: R is f_rest_0..2, G is f_rest_3..5, B is f_rest_6..8
                assert scene.sh[g, 1 + j, c] == rows[f"f_rest_{3 * c + j}"][g]

    # Converting back reproduces every original column, bit for bit.
    seen = set()
    for name, values in scene.property_columns():
        assert values.view(np.uint32).tolist() == rows[name].view(np.uint32).tolist(), name
        seen.add(name)
    assert seen == set(rows.dtype.names)


def test_editing_one_sh_value_changes_only_that_column(tmp_path):
    path = tmp_path / "two.ply"
    rows = _two_gaussian_ply(path)
    scene = SplatScene.from_ply(path)
    scene.sh[1, 2, 1] += 1.0   # Gaussian 1, coefficient 2, green -> f_rest_{1*3 + 1} = f_rest_4
    out = tmp_path / "edited.ply"
    scene.save(out)
    edited = read_ply_file(out).vertex
    assert bitwise_differences(rows, edited) == ["column 'f_rest_4': 1 rows differ"]
    assert edited["f_rest_4"][1] == rows["f_rest_4"][1] + 1.0


# ---------------------------------------------------------------- T1.5 labelled export

def test_t1_5_export_object_id(toy_ply, tmp_path):
    scene = SplatScene.from_ply(toy_ply)
    labels = np.arange(len(scene.raw), dtype=np.int32) % 7
    np.save(tmp_path / "labels.npy", labels)
    out = tmp_path / "labelled.ply"
    subprocess.run([sys.executable, "-m", "seg3d.cli", "export-ply", str(toy_ply),
                    "--labels", str(tmp_path / "labels.npy"), "--out", str(out)],
                   cwd=REPO_ROOT, check=True, capture_output=True)

    labelled = read_ply_file(out)
    assert labelled.vertex.dtype.names[-1] == "object_id"        # appended at the end
    assert labelled.vertex["object_id"].tolist() == labels.tolist()
    names = scene.raw.dtype.names
    assert list(labelled.vertex.dtype.names[:-1]) == list(names)  # nothing else moved
    # Drop the new column: everything else is bitwise identical to the original.
    assert bitwise_differences(scene.raw, _without_column(labelled.vertex, "object_id")) == []


def test_export_object_id_in_every_format(variant, tmp_path):
    scene = SplatScene.from_ply(variant)
    labels = np.arange(len(scene.raw), dtype=np.int32)
    out = tmp_path / "labelled.ply"
    scene.save(out, extra={"object_id": labels})
    back = read_ply_file(out)
    assert back.vertex["object_id"].tolist() == labels.tolist()
    assert back.element_bytes == scene.source.element_bytes   # other elements untouched
    assert back.trailer == scene.source.trailer
    assert bitwise_differences(scene.raw, _without_column(back.vertex, "object_id")) == []


def test_extra_property_name_clash_is_an_error(toy_ply, tmp_path):
    scene = SplatScene.from_ply(toy_ply)
    with pytest.raises(ValueError):
        scene.save(tmp_path / "x.ply", extra={"opacity": np.zeros(len(scene.raw), np.int32)})


# ---------------------------------------------------------------- T1.6 (stub) and safety

@pytest.mark.skip(reason="stub until M5: needs `seg3d run`, which does not exist yet")
def test_t1_6_input_untouched_by_full_run():
    ...


def test_save_refuses_to_overwrite(toy_ply, tmp_path):
    scene = SplatScene.from_ply(toy_ply)
    with pytest.raises(FileExistsError):
        scene.save(toy_ply)


def test_raw_is_read_only(toy_ply):
    scene = SplatScene.from_ply(toy_ply)
    with pytest.raises(ValueError):
        scene.raw["x"][0] = 1.0
    # tensors are copies: editing them never touches raw
    before = scene.raw["x"].copy()
    scene.means[:, 0] += 1
    assert scene.raw["x"].tobytes() == before.tobytes()


# ---------------------------------------------------------------- T1.7 edited non-binary files

@pytest.mark.parametrize("fmt", ["ascii", "binary_big_endian"])
def test_t1_7_edited_values_survive_in_ascii_and_big_endian(fmt, toy_rows, tmp_path):
    path = tmp_path / "in.ply"
    path.write_bytes(_variant_bytes(toy_rows, fmt, with_face=True))
    scene = SplatScene.from_ply(path)
    scene.opacity_logit[5] = 1.2345678
    out = tmp_path / "out.ply"
    scene.save(out)
    back = SplatScene.from_ply(out)
    assert back.opacity_logit[5].item() == scene.opacity_logit[5].item()
    # exactly one column differs from the original, and only in that row
    assert bitwise_differences(scene.raw, back.raw) == ["column 'opacity': 1 rows differ"]
    assert back.source.element_bytes == scene.source.element_bytes


# ---------------------------------------------------------------- CLI

def test_roundtrip_command_exits_zero_and_leaves_input_alone(toy_ply, tmp_path):
    before = sha256_file(toy_ply)
    result = subprocess.run([sys.executable, "-m", "seg3d.cli", "roundtrip", str(toy_ply),
                             "--run-dir", str(tmp_path / "run")],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IDENTICAL" in result.stdout and "Save time" in result.stdout
    assert sha256_file(toy_ply) == before
    assert (tmp_path / "run" / "metrics.json").exists()
