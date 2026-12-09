from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Every PLY scalar type, with both the old names ("float") and the newer sized names
# ("float32"). Values are NumPy type codes without the byte-order prefix.
PLY_TO_NUMPY = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}
# For writing new files we use the old names, which is what 3DGS tools write.
NUMPY_TO_PLY = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort",
                "i4": "int", "u4": "uint", "f4": "float", "f8": "double"}

FORMAT_TO_BYTE_ORDER = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "<"}


@dataclass
class PlyProperty:
    name: str
    type_name: str  # exactly as written in the header, e.g. "float" or "float32"
    # Only for list properties (e.g. "property list uchar int vertex_indices"): the type
    # of the per-row length. `type_name` is then the type of the list items.
    list_count_type: str | None = None

    @property
    def is_list(self) -> bool:
        return self.list_count_type is not None

    @property
    def numpy_code(self) -> str:
        return PLY_TO_NUMPY[self.type_name]


@dataclass
class PlyElement:
    name: str
    count: int
    properties: list[PlyProperty] = field(default_factory=list)


@dataclass
class PlyHeader:
    format: str                 # "binary_little_endian" | "binary_big_endian" | "ascii"
    version: str                # almost always "1.0"
    comments: list[str]
    obj_info: list[str]
    elements: list[PlyElement]
    raw_bytes: bytes            # the header exactly as read, up to and including end_header\n

    def vertex_dtype(self) -> np.dtype:
        """Structured dtype of one vertex row, in file order and file byte order."""
        order = FORMAT_TO_BYTE_ORDER[self.format]
        vertex = self.element("vertex")
        if any(p.is_list for p in vertex.properties):
            # A list has a different length in every row, so it cannot be a numpy field.
            raise NotImplementedError("List properties on the 'vertex' element are not supported")
        return np.dtype([(p.name, order + p.numpy_code) for p in vertex.properties])

    def element(self, name: str) -> PlyElement:
        for element in self.elements:
            if element.name == name:
                return element
        raise KeyError(f"PLY file has no '{name}' element")


def read_header(f) -> PlyHeader:
    """Parse the header from an open binary file, leaving the file positioned at the body."""
    raw_lines = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("Reached end of file before 'end_header'")
        raw_lines.append(line)
        if line.strip() == b"end_header":
            break

    if raw_lines[0].strip() != b"ply":
        raise ValueError("Not a PLY file (first line is not 'ply')")

    fmt, version = None, None
    comments, obj_info, elements = [], [], []
    for raw in raw_lines[1:-1]:
        text = raw.decode("ascii").rstrip("\r\n")
        words = text.split()
        if not words:
            continue
        keyword = words[0]
        if keyword == "format":
            fmt, version = words[1], words[2]
            if fmt not in FORMAT_TO_BYTE_ORDER:
                raise ValueError(f"Unknown PLY format '{fmt}'")
        elif keyword == "comment":
            comments.append(text[len("comment "):])
        elif keyword == "obj_info":
            obj_info.append(text[len("obj_info "):])
        elif keyword == "element":
            elements.append(PlyElement(name=words[1], count=int(words[2])))
        elif keyword == "property":
            if not elements:
                raise ValueError("'property' line before any 'element' line")
            if words[1] == "list":
                # "property list <count type> <item type> <name>". Rows have a variable
                # size, so these are only supported on non-vertex elements, which we keep
                # as raw bytes (see read_ply_file).
                if len(words) != 5 or words[2] not in PLY_TO_NUMPY or words[3] not in PLY_TO_NUMPY:
                    raise ValueError(f"Bad PLY list property line: {text!r}")
                elements[-1].properties.append(
                    PlyProperty(name=words[4], type_name=words[3], list_count_type=words[2]))
                continue
            if words[1] not in PLY_TO_NUMPY:
                raise ValueError(f"Unknown PLY property type '{words[1]}'")
            elements[-1].properties.append(PlyProperty(name=words[2], type_name=words[1]))
        else:
            raise ValueError(f"Unknown PLY header line: {text!r}")

    if fmt is None:
        raise ValueError("PLY header has no 'format' line")
    return PlyHeader(fmt, version, comments, obj_info, elements, b"".join(raw_lines))


@dataclass
class PlyFile:
    """Everything in a PLY file, so that it can be written back unchanged.

    header        parsed header (also holds the original header bytes)
    vertex        the vertex rows as a structured array, in the file's exact dtypes
    element_bytes raw body bytes of every non-vertex element, keyed by element name
    vertex_text   ASCII files only: the original text of the vertex body. Number formatting
                  does not round-trip, so we keep the text to write it back byte for byte.
                  It is set to None when the vertex values are edited.
    trailer       any bytes after the last element (normally empty)
    """
    header: PlyHeader
    vertex: np.ndarray
    element_bytes: dict[str, bytes] = field(default_factory=dict)
    vertex_text: bytes | None = None
    trailer: bytes = b""


def _scalar_size(type_name: str) -> int:
    return np.dtype(PLY_TO_NUMPY[type_name]).itemsize


def _read_exact(f, n: int, what: str) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"File ended inside {what}: wanted {n} bytes, got {len(data)}")
    return data


def _read_binary_element(f, element: PlyElement, byte_order: str) -> bytes:
    """Read one non-vertex element from a binary file and return its bytes untouched.

    We only need to know where the element ends. Without list properties every row has the
    same size. With a list property each row starts the list with a count, so we walk the
    rows and read count * item_size bytes after each count.
    """
    if not any(p.is_list for p in element.properties):
        row_size = sum(_scalar_size(p.type_name) for p in element.properties)
        return _read_exact(f, element.count * row_size, f"element '{element.name}'")

    chunks = []
    for _ in range(element.count):
        for prop in element.properties:
            if prop.is_list:
                count_bytes = _read_exact(f, _scalar_size(prop.list_count_type), element.name)
                n_items = int(np.frombuffer(count_bytes, dtype=byte_order + PLY_TO_NUMPY[prop.list_count_type])[0])
                chunks.append(count_bytes)
                chunks.append(_read_exact(f, n_items * _scalar_size(prop.type_name), element.name))
            else:
                chunks.append(_read_exact(f, _scalar_size(prop.type_name), element.name))
    return b"".join(chunks)


def read_ply_file(path: str | Path) -> PlyFile:
    """Read a whole PLY file: header, vertex rows, other elements and trailing bytes.

    The vertex array keeps the file's exact property names, order and dtypes (including
    byte order), so nothing is converted or rounded. Other elements are kept as raw bytes.
    """
    with open(path, "rb") as f:
        header = read_header(f)
        order = FORMAT_TO_BYTE_ORDER[header.format]
        element_bytes: dict[str, bytes] = {}
        vertex = None
        vertex_text = None

        for element in header.elements:
            if element.name == "vertex":
                dtype = header.vertex_dtype()
                if header.format == "ascii":
                    # One row per line. Keep the text, and parse a copy of it.
                    lines = [f.readline() for _ in range(element.count)]
                    vertex_text = b"".join(lines)
                    vertex = np.loadtxt(io.BytesIO(vertex_text), dtype=dtype, ndmin=1)
                else:
                    vertex = np.fromfile(f, dtype=dtype, count=element.count)
                if len(vertex) != element.count:
                    raise ValueError(f"Header says {element.count} vertices but the body holds {len(vertex)}")
            elif header.format == "ascii":
                element_bytes[element.name] = b"".join(f.readline() for _ in range(element.count))
            else:
                element_bytes[element.name] = _read_binary_element(f, element, order)

        if vertex is None:
            raise KeyError("PLY file has no 'vertex' element")
        trailer = f.read()
    return PlyFile(header, vertex, element_bytes, vertex_text, trailer)


def read_ply(path: str | Path) -> tuple[PlyHeader, np.ndarray]:
    """Read only the header and the vertex rows (other elements are dropped).

    Good enough for read-only use such as `seg3d inspect`. Use read_ply_file when the
    file will be written back.
    """
    ply = read_ply_file(path)
    return ply.header, ply.vertex


def _format_ascii_rows(data: np.ndarray) -> bytes:
    """Format vertex rows as ASCII text. Uses enough digits to round-trip every float."""
    formats = []
    for name in data.dtype.names:
        kind, size = data.dtype[name].kind, data.dtype[name].itemsize
        formats.append("%.9g" if (kind, size) == ("f", 4) else "%.17g" if kind == "f" else "%d")
    lines = []
    for row in data:
        lines.append(" ".join(fmt % value for fmt, value in zip(formats, row)))
    return ("\n".join(lines) + "\n").encode("ascii") if lines else b""


def write_ply_file(path: str | Path, ply: PlyFile, overwrite: bool = False) -> None:
    """Write a PlyFile exactly as described: original header bytes, then each element.

    For an unedited file this reproduces the input byte for byte. `overwrite=False` by
    default, so a stage cannot replace the input splat (SPEC 3.2 rule 3).
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    header = ply.header
    if ply.vertex.dtype != header.vertex_dtype():
        raise ValueError("Vertex array dtype does not match the header; refusing to write a corrupt file")
    if len(ply.vertex) != header.element("vertex").count:
        raise ValueError("Vertex count does not match the header")

    with open(path, "wb") as f:
        f.write(header.raw_bytes)
        for element in header.elements:
            if element.name != "vertex":
                f.write(ply.element_bytes[element.name])
            elif header.format == "ascii":
                f.write(ply.vertex_text if ply.vertex_text is not None else _format_ascii_rows(ply.vertex))
            else:
                ply.vertex.tofile(f)  # writes the array's own byte order, which matches the header
        f.write(ply.trailer)


def add_vertex_properties(header: PlyHeader, new_props: list[tuple[str, str]]) -> PlyHeader:
    """Return a header with extra vertex properties appended after the existing ones.

    `new_props` is a list of (name, ply_type_name). The original header text is kept and
    the new "property" lines are inserted, so comments and layout are preserved.
    """
    vertex = header.element("vertex")
    existing = {p.name for p in vertex.properties}
    for name, _ in new_props:
        if name in existing:
            raise ValueError(f"Vertex property '{name}' already exists")

    lines = header.raw_bytes.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == [b"element", b"vertex"])
    end = start + 1
    while lines[end].split()[:1] == [b"property"]:
        end += 1
    newline = b"\r\n" if lines[end - 1].endswith(b"\r\n") else b"\n"
    inserted = [f"property {t} {n}".encode("ascii") + newline for n, t in new_props]
    lines[end:end] = inserted

    new_elements = [PlyElement(e.name, e.count, list(e.properties)) for e in header.elements]
    for element in new_elements:
        if element.name == "vertex":
            element.properties += [PlyProperty(n, t) for n, t in new_props]
    return PlyHeader(header.format, header.version, header.comments, header.obj_info,
                     new_elements, b"".join(lines))


def with_extra_columns(ply: PlyFile, extra: dict[str, np.ndarray]) -> PlyFile:
    """Return a PlyFile whose vertex rows have extra columns (e.g. `object_id`) at the end.

    The existing columns are copied unchanged. The extra columns use the file's byte order.
    """
    if not extra:
        return ply
    order = FORMAT_TO_BYTE_ORDER[ply.header.format]
    new_props, new_fields = [], []
    for name, values in extra.items():
        values = np.asarray(values)
        code = values.dtype.str[1:]
        if values.shape != (len(ply.vertex),) or code not in NUMPY_TO_PLY:
            raise ValueError(f"Extra column '{name}' must be 1-D of length N with a PLY scalar dtype "
                             f"(got shape {values.shape}, dtype {values.dtype})")
        new_props.append((name, NUMPY_TO_PLY[code]))
        new_fields.append((name, order + code))

    header = add_vertex_properties(ply.header, new_props)
    old = ply.vertex
    dtype = np.dtype([(n, old.dtype[n]) for n in old.dtype.names] + new_fields)
    vertex = np.empty(len(old), dtype=dtype)
    for name in old.dtype.names:
        vertex[name] = old[name]
    for name, values in extra.items():
        vertex[name] = values
    # The ASCII text is no longer valid once columns are added.
    return PlyFile(header, vertex, ply.element_bytes, None, ply.trailer)


def bitwise_differences(a: np.ndarray, b: np.ndarray) -> list[str]:
    """List every way two structured arrays differ; an empty list means identical.

    Checks property names, order and dtypes, then compares the values bit for bit by
    viewing each column as unsigned integers, so -0.0 vs 0.0 and different NaN patterns
    count as differences (a normal `==` would hide them).
    """
    problems = []
    if a.dtype != b.dtype:
        problems.append(f"dtype differs: {a.dtype.descr} vs {b.dtype.descr}")
        return problems
    if len(a) != len(b):
        return [f"row count differs: {len(a)} vs {len(b)}"]
    for name in a.dtype.names:
        unsigned = f"u{a.dtype[name].itemsize}"
        n_bad = int((a[name].view(unsigned) != b[name].view(unsigned)).sum())
        if n_bad:
            problems.append(f"column '{name}': {n_bad} rows differ")
    return problems


def write_ply(
    path: str | Path,
    data: np.ndarray,
    comments: list[str] = (),
    overwrite: bool = False,
) -> None:
    """Write a structured array as a new binary little-endian PLY file.

    The header is built from the array's dtype, so property names and order follow the
    array's fields. `overwrite=False` by default, so a stage cannot accidentally replace
    an existing file such as the input splat (SPEC 3.2 rule 3).
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")

    lines = ["ply", "format binary_little_endian 1.0"]
    lines += [f"comment {c}" for c in comments]
    lines.append(f"element vertex {len(data)}")
    for name in data.dtype.names:
        code = data.dtype[name].str[1:]  # e.g. "<f4" -> "f4"
        lines.append(f"property {NUMPY_TO_PLY[code]} {name}")
    lines.append("end_header")

    # Convert to little-endian only if needed (a no-op on the usual little-endian data).
    little = data.astype(data.dtype.newbyteorder("<"), copy=False)
    with open(path, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode("ascii"))
        little.tofile(f)


def sh_degree_from_properties(names: list[str] | tuple[str, ...]) -> int:
    """Spherical-harmonics degree from the number of `f_rest_*` properties.

    Degree d has (d+1)^2 coefficients per colour channel. The first (the DC term) is
    stored as f_dc_0..2, the other (d+1)^2 - 1 per channel as f_rest_*, so there are
    3 * ((d+1)^2 - 1) f_rest properties: 0, 9, 24 or 45 for degrees 0 to 3.
    """
    n_rest = sum(1 for n in names if n.startswith("f_rest_"))
    for degree in range(5):
        if n_rest == 3 * ((degree + 1) ** 2 - 1):
            return degree
    raise ValueError(f"{n_rest} f_rest_* properties does not match any SH degree")
