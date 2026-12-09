"""SplatScene: the splat as tensors, plus the original PLY data kept for lossless saving.

The tensors hold the values exactly as stored in the file (opacity is still a logit,
scales are still logs, quaternions are not normalised). Activations happen only in
render.py. The tensors are copies, and `raw` is made read-only, so nothing here can
change the loaded file by accident.

Saving: if no tensor differs from the file's values, the original rows are written back
and the file comes out byte-identical. If a tensor was edited, only the edited columns are
overwritten in a copy of the rows; everything else (unknown properties, order, dtypes)
stays as it was.

SH layout: the PLY stores f_rest_* channel-major, i.e. all R coefficients, then all G,
then all B. With K = (degree+1)^2 coefficients per channel there are K-1 of each, so
f_rest_{c*(K-1) + j} is coefficient j+1 of channel c. `sh` is (N, K, 3), DC term first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from seg3d.io.ply import (PlyFile, PlyHeader, read_ply_file, sh_degree_from_properties,
                          with_extra_columns, write_ply_file)

REQUIRED = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def _column(raw: np.ndarray, name: str) -> np.ndarray:
    """One property as a native-byte-order float32 copy (also converts big-endian files)."""
    return raw[name].astype(np.float32)


def _stack(raw: np.ndarray, names: list[str]) -> Tensor:
    return torch.from_numpy(np.stack([_column(raw, n) for n in names], axis=1))


@dataclass
class SplatScene:
    means: Tensor          # (N,3) float32
    quats: Tensor          # (N,4) float32, raw as stored (w x y z)
    log_scales: Tensor     # (N,3) float32, as stored
    opacity_logit: Tensor  # (N,)  float32, as stored
    sh: Tensor             # (N,K,3) float32, K = (deg+1)^2, DC first
    sh_degree: int
    raw: np.ndarray        # the full structured array exactly as read (read-only)
    header: PlyHeader
    source: PlyFile        # the whole file (other elements, trailer) so save can write it back

    @classmethod
    def from_ply(cls, path: str | Path) -> "SplatScene":
        source = read_ply_file(path)
        raw, header = source.vertex, source.header
        names = list(raw.dtype.names)
        missing = [n for n in REQUIRED if n not in names]
        if missing:
            raise ValueError(f"Not a 3DGS splat: missing properties {missing}")

        degree = sh_degree_from_properties(names)
        n_coeffs = (degree + 1) ** 2   # K
        n_rest = n_coeffs - 1          # coefficients per channel in f_rest_*
        n = len(raw)

        # Fill sh one column at a time, so no large temporary array is needed.
        sh = np.empty((n, n_coeffs, 3), dtype=np.float32)
        for c in range(3):
            sh[:, 0, c] = _column(raw, f"f_dc_{c}")
            for j in range(n_rest):
                sh[:, 1 + j, c] = _column(raw, f"f_rest_{c * n_rest + j}")

        raw.flags.writeable = False  # `raw` is the record of the file; never edit it
        return cls(
            means=_stack(raw, ["x", "y", "z"]),
            quats=_stack(raw, ["rot_0", "rot_1", "rot_2", "rot_3"]),
            log_scales=_stack(raw, ["scale_0", "scale_1", "scale_2"]),
            opacity_logit=torch.from_numpy(_column(raw, "opacity")),
            sh=torch.from_numpy(sh),
            sh_degree=degree,
            raw=raw,
            header=header,
            source=source,
        )

    def property_columns(self) -> Iterator[tuple[str, np.ndarray]]:
        """Yield (property name, float32 values) for every property the tensors represent.

        This is the inverse of from_ply: it turns the tensors back into PLY columns.
        """
        n_rest = self.sh.shape[1] - 1
        for i, axis in enumerate("xyz"):
            yield axis, self.means[:, i].numpy()
        for i in range(4):
            yield f"rot_{i}", self.quats[:, i].numpy()
        for i in range(3):
            yield f"scale_{i}", self.log_scales[:, i].numpy()
        yield "opacity", self.opacity_logit.numpy()
        for c in range(3):
            yield f"f_dc_{c}", self.sh[:, 0, c].numpy()
            for j in range(n_rest):
                yield f"f_rest_{c * n_rest + j}", self.sh[:, 1 + j, c].numpy()

    def vertex_array(self) -> np.ndarray:
        """The vertex rows to save: `raw` itself if no tensor was edited, else an edited copy.

        Each tensor column is compared bit for bit with the value the file stored (as
        float32, which is what the tensor was built from). Only columns that differ are
        written into the copy, converted back to the file's own dtype.
        """
        out = None
        for name, values in self.property_columns():
            stored = _column(self.raw, name)
            if np.array_equal(values.view(np.uint32), stored.view(np.uint32)):
                continue
            if out is None:
                out = self.raw.copy()  # the one full copy, made only if something was edited
            out[name] = values
        return self.raw if out is None else out

    def save(self, path: str | Path, extra: dict[str, np.ndarray] | None = None,
             overwrite: bool = False) -> None:
        """Save as a PLY with the same header layout as the input.

        `extra` adds new vertex properties at the end, e.g. {"object_id": labels}.
        """
        vertex = self.vertex_array()
        ply = PlyFile(
            header=self.header,
            vertex=vertex,
            element_bytes=self.source.element_bytes,
            # ASCII text can only be reused if no value changed
            vertex_text=self.source.vertex_text if vertex is self.raw else None,
            trailer=self.source.trailer,
        )
        write_ply_file(path, with_extra_columns(ply, extra or {}), overwrite=overwrite)
