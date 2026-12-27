"""Bounded, numpy-free GGUF metadata/tensor/quantization inspector.

Adapted from MBufo ``tools/mbufo/gguf.py`` and the strict header checks in
``src/core/gguf_reader.{hpp,cpp}`` / ``gguf_identity.{hpp,cpp}`` at commit
235c2736e5a3eb2a1a9e14245f09733e7db81d3b (MIT License, Copyright (c) 2026
Gufo contributors). See THIRD_PARTY_NOTICES.md and third_party/mbufo/LICENSE.

Local adaptations:
- No numpy dependency and no dequantization codecs (inspection only).
- Never memory-maps or reads the tensor payload: metadata and tensor
  descriptors are parsed through a bounded reader (default 16 MiB read
  budget) and oversized tokenizer arrays are skipped by seeking.
- Strict header validation mirroring MBufo's GGUF reader: magic/version,
  descriptor count bounds, duplicate metadata/tensor keys, alignment
  (power of two), tensor type/shape block alignment, tensor extent and
  alignment bounds.
- Split-GGUF set validation (``split.count`` / ``split.no`` /
  ``split.tensors.count``, filename pattern, per-shard consistency,
  combined tensor count, duplicate names across shards).
- Weighted quantization label computed from the tensor table (never from
  the often-stale ``general.file_type``).
- Full-content ``gguf-sha256-v1`` identity with a per-user, owner-only
  digest cache (atomic writes, metadata stamp re-check).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import pathlib
import re
import stat
import struct
import tempfile

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
GGUF_IDENTITY_SCHEME = "gguf-sha256-v1"
DEFAULT_MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_METADATA_KEYS = 1_000_000
MAX_TENSORS = 1_000_000
MAX_SHARDS = 65535

# GGML value types (GGUF metadata).
GGUF_TYPE = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}

_VALUE_SIZES = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}
_VALUE_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    10: "<Q",
    11: "<q",
    12: "<d",
}

# GGML tensor types: id -> (name, block_elements, block_bytes).
# Block geometries follow MBufo's gguf_reader/quant traits (MIT); F8_E4M3 is
# the 1-byte storage type accepted by MBufo's reader for metadata inspection.
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    43: ("F8_E4M3", 1, 1),
    100: ("ROCmFP4", 32, 18),
    101: ("ROCmFP4_FAST", 32, 17),
    104: ("ROCmFPX", 32, 14),
}

SPLIT_FILENAME_RE = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$")
SPLIT_COUNT_KEY = "split.count"
SPLIT_NO_KEY = "split.no"
SPLIT_TENSORS_COUNT_KEY = "split.tensors.count"
TRUNCATED_HEADER_ERR = "truncated GGUF header"


class GgufError(Exception):
    """Raised when a GGUF artifact violates the strict header contract."""


def _resolve_path(raw, what: str = "GGUF path") -> pathlib.Path:
    """Resolve a path argument and keep relative paths inside the cwd."""
    candidate = pathlib.Path(raw).expanduser()
    try:
        if not candidate.is_absolute():
            cwd = pathlib.Path.cwd().resolve()
            resolved = (cwd / candidate).resolve()
            if not resolved.is_relative_to(cwd):
                raise GgufError(f"{what} escapes current directory: {raw}")
            return resolved
        return candidate.resolve()
    except RuntimeError as exc:
        raise GgufError(f"{what} cannot be resolved: {exc}") from exc


def _resolve_parent(raw, what: str = "GGUF path") -> tuple[pathlib.Path, str]:
    candidate = pathlib.Path(raw).expanduser()
    try:
        if candidate.is_absolute():
            parent = candidate.parent.resolve()
        else:
            cwd = pathlib.Path.cwd().resolve()
            parent = (cwd / candidate.parent).resolve()
            if not parent.is_relative_to(cwd):
                raise GgufError(f"{what} escapes current directory: {raw}")
    except RuntimeError as exc:
        raise GgufError(f"{what} cannot be resolved: {exc}") from exc
    leaf = candidate.name
    if leaf in ("", ".", "..") or "/" in leaf or "\\" in leaf or "\x00" in leaf:
        raise GgufError(f"invalid {what}: {raw}")
    return parent, leaf


def _open_regular_file(raw, label: str = "GGUF"):
    parent, leaf = _resolve_parent(raw, f"{label} path")
    try:
        with os.scandir(parent) as entries:
            entry_name = next(
                (entry.name for entry in entries if entry.name == leaf), None
            )
    except OSError as exc:
        raise GgufError(f"cannot stat {label} file: {exc}") from exc
    if entry_name is None:
        raise GgufError(
            f"cannot stat {label} file: No such file or directory: {raw}"
        )
    try:
        dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as exc:
        raise GgufError(f"cannot open {label} file: {exc}") from exc
    try:
        try:
            fd = os.open(
                entry_name,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=dir_fd,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise GgufError(f"{label} path is a symbolic link: {raw}") from exc
            raise GgufError(f"cannot open {label} file: {exc}") from exc
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise GgufError(f"cannot stat {label} file: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise GgufError(f"{label} path is not a regular file: {raw}")
    return os.fdopen(fd, "rb"), st


class _BoundedReader:
    """Read a GGUF header from a file with a hard budget on bytes read."""

    def __init__(self, stream, size: int, max_bytes: int):
        self.stream = stream
        self.size = size
        self.pos = 0
        self.max_bytes = max_bytes
        self.bytes_read = 0

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.size:
            raise GgufError(TRUNCATED_HEADER_ERR)
        data = self.stream.read(n)
        if len(data) != n:
            raise GgufError(TRUNCATED_HEADER_ERR)
        self.pos += n
        self.bytes_read += n
        if self.bytes_read > self.max_bytes:
            raise GgufError(
                f"GGUF header exceeds read limit of {self.max_bytes} bytes"
            )
        return data

    def skip(self, n: int) -> None:
        if n < 0 or self.pos + n > self.size:
            raise GgufError(TRUNCATED_HEADER_ERR)
        self.stream.seek(n, os.SEEK_CUR)
        self.pos += n

    def unpack(self, fmt: str):
        width = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(width))[0]

    def u8(self):
        return self.unpack("<B")

    def i8(self):
        return self.unpack("<b")

    def u16(self):
        return self.unpack("<H")

    def i16(self):
        return self.unpack("<h")

    def u32(self):
        return self.unpack("<I")

    def i32(self):
        return self.unpack("<i")

    def u64(self):
        return self.unpack("<Q")

    def i64(self):
        return self.unpack("<q")

    def f32(self):
        return self.unpack("<f")

    def f64(self):
        return self.unpack("<d")

    def string(self, max_store: int = 65536) -> str:
        length = self.u64()
        if length > self.size - self.pos:
            raise GgufError(TRUNCATED_HEADER_ERR)
        if length > max_store:
            # Skip large strings (e.g. templates/tokenizer entries) without
            # allocating; retain an honest marker for metadata output.
            self.skip(length)
            return f"<string {length} bytes>"
        raw = self.read(length)
        return raw.decode("utf-8", "replace")

    def string_exact(self, max_len: int) -> str:
        length = self.u64()
        if length > max_len:
            raise GgufError("GGUF string exceeds limits")
        if length > self.size - self.pos:
            raise GgufError(TRUNCATED_HEADER_ERR)
        return self.read(length).decode("utf-8", "replace")

    def read_scalar(self, tag: int):
        if tag == 7:
            value = self.u8()
            if value > 1:
                raise GgufError("invalid GGUF boolean metadata value")
            return bool(value)
        if tag == 6:
            return self.f32()
        if tag in _VALUE_FORMATS:
            return self.unpack(_VALUE_FORMATS[tag])
        raise GgufError(f"unknown GGUF metadata type {tag}")

    def skip_value(self, tag: int, depth: int = 0) -> None:
        if depth > 8:
            raise GgufError("GGUF array nesting too deep")
        if tag == 9:
            item_type = self.u32()
            count = self.u64()
            if item_type > 12 or item_type == 9:
                raise GgufError("invalid GGUF array item type")
            if count > self.size:
                raise GgufError("GGUF array length exceeds file")
            if item_type == 8:
                for _ in range(count):
                    length = self.u64()
                    if length > self.size - self.pos:
                        raise GgufError(TRUNCATED_HEADER_ERR)
                    self.skip(length)
                return
            if item_type == 7:
                item_size = 1
            else:
                item_size = _VALUE_SIZES[item_type]
            if count > (self.size - self.pos) // item_size:
                raise GgufError(TRUNCATED_HEADER_ERR)
            self.skip(count * item_size)
            return
        if tag == 8:
            length = self.u64()
            if length > self.size - self.pos:
                raise GgufError(TRUNCATED_HEADER_ERR)
            self.skip(length)
            return
        if tag in _VALUE_SIZES:
            self.skip(_VALUE_SIZES[tag])
            return
        raise GgufError(f"unknown GGUF metadata type {tag}")


def _tensor_bytes(type_id: int, elements: int, dims0: int) -> tuple[int, int]:
    if type_id not in GGML_TYPES:
        raise GgufError(f"unsupported GGUF tensor type {type_id}")
    _, block_elems, block_bytes = GGML_TYPES[type_id]
    if block_elems > 1 and dims0 % block_elems != 0:
        raise GgufError(
            f"tensor first dimension {dims0} is not aligned to block size "
            f"{block_elems} for type {GGML_TYPES[type_id][0]}"
        )
    if elements % block_elems != 0:
        raise GgufError(
            f"tensor element count {elements} is not a multiple of block size "
            f"{block_elems}"
        )
    return (elements // block_elems) * block_bytes, block_elems


def _quantization_label(tensors: list[dict]) -> str:
    """Element-weighted dominant tensor format with a mixed suffix."""
    elements_by_type: dict[int, int] = {}
    total = 0
    for tensor in tensors:
        elements = tensor["elements"]
        elements_by_type[tensor["type_id"]] = (
            elements_by_type.get(tensor["type_id"], 0) + elements
        )
        total += elements
    if not elements_by_type or total == 0:
        return "unknown"
    dominant_id = max(elements_by_type, key=lambda key: elements_by_type[key])
    dominant = elements_by_type[dominant_id]
    label = GGML_TYPES[dominant_id][0]
    if dominant * 5 < total * 4:
        label += " mixed"
    return label


def parse_gguf_file(path, max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> dict:
    """Parse one GGUF shard's bounded header. Raises GgufError on failure."""
    original = pathlib.Path(path)
    stream, st = _open_regular_file(original, "GGUF")
    size = st.st_size
    path = original
    with stream:
        r = _BoundedReader(stream, size, max_header_bytes)
        if r.read(4) != GGUF_MAGIC:
            raise GgufError("invalid GGUF magic header")
        version = r.u32()
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"unsupported GGUF version: {version}")
        tensor_count = r.u64()
        metadata_count = r.u64()
        remaining = size - r.pos
        if metadata_count > MAX_METADATA_KEYS or tensor_count > MAX_TENSORS:
            raise GgufError("GGUF descriptor counts exceed limits")
        if metadata_count > remaining // 13 or tensor_count > remaining // 32:
            raise GgufError("GGUF descriptor counts exceed file bounds")

        metadata: dict = {}
        metadata_keys: list[str] = []
        metadata_types: dict[str, str] = {}
        for _ in range(metadata_count):
            key = r.string_exact(65535)
            if not key:
                raise GgufError("GGUF metadata key exceeds limits")
            tag = r.u32()
            if tag > 12:
                raise GgufError(f"unknown GGUF metadata type {tag} for key {key}")
            if key in metadata_types:
                raise GgufError(f"duplicate GGUF metadata key: {key}")
            if tag == 9:
                r.skip_value(tag)
                metadata_types[key] = "array"
            elif key.startswith("tokenizer."):
                r.skip_value(tag)
                metadata_types[key] = GGUF_TYPE[tag]
            else:
                if tag == 8:
                    value = r.string()
                else:
                    value = r.read_scalar(tag)
                metadata[key] = value
                metadata_types[key] = GGUF_TYPE[tag]
            metadata_keys.append(key)

        alignment = 32
        if "general.alignment" in metadata_types:
            value = metadata.get("general.alignment")
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value > 0xFFFFFFFF
                or (value & (value - 1)) != 0
            ):
                raise GgufError("invalid GGUF alignment")
            alignment = value

        tensors: list[dict] = []
        seen_names: set[str] = set()
        for _ in range(tensor_count):
            name = r.string_exact(65535)
            if not name:
                raise GgufError("GGUF tensor name exceeds limits")
            if name in seen_names:
                raise GgufError(f"duplicate GGUF tensor name: {name}")
            seen_names.add(name)
            n_dims = r.u32()
            if n_dims == 0 or n_dims > 8:
                raise GgufError(f"invalid tensor dimension count for {name}")
            ne = [r.u64() for _ in range(n_dims)]
            type_raw = r.u32()
            if type_raw > 0xFFFF:
                raise GgufError(f"invalid tensor type {type_raw} for {name}")
            elements = 1
            for dim in ne:
                elements *= dim
            if elements == 0:
                raise GgufError(f"GGUF tensor {name} has zero elements")
            byte_size, _block = _tensor_bytes(type_raw, elements, ne[0])
            if byte_size == 0:
                raise GgufError(f"GGUF tensor {name} has zero byte size")
            offset = r.u64()
            tensors.append(
                {
                    "name": name,
                    "ne": ne,
                    "shape": list(reversed(ne)),
                    "type_id": type_raw,
                    "type_name": GGML_TYPES[type_raw][0],
                    "elements": elements,
                    "size_bytes": byte_size,
                    "offset": offset,
                }
            )

        padding = (alignment - r.pos % alignment) % alignment
        if r.pos > size or (padding > size - r.pos and tensors):
            raise GgufError("GGUF header alignment padding exceeds file")
        data_offset = r.pos + padding
        for tensor in tensors:
            if tensor["offset"] % alignment != 0:
                raise GgufError(
                    f"tensor {tensor['name']} offset is not aligned to {alignment}"
                )
            if tensor["offset"] > size - data_offset:
                raise GgufError(f"tensor {tensor['name']} offset exceeds file")
            if tensor["size_bytes"] > size - data_offset - tensor["offset"]:
                raise GgufError(f"tensor {tensor['name']} extent exceeds file")

    return {
        "path": str(path),
        "file_size": size,
        "version": version,
        "n_tensors": tensor_count,
        "n_metadata": metadata_count,
        "metadata": metadata,
        "metadata_keys": metadata_keys,
        "metadata_types": metadata_types,
        "architecture": (
            metadata.get("general.architecture")
            if isinstance(metadata.get("general.architecture"), str)
            else None
        ),
        "alignment": alignment,
        "data_offset": data_offset,
        "tensors": tensors,
        "bytes_read": r.bytes_read,
    }


def quant_inventory(tensors: list[dict]) -> dict:
    summary: dict[int, dict] = {}
    total_bytes = 0
    total_elements = 0
    for tensor in tensors:
        type_id = tensor["type_id"]
        entry = summary.setdefault(
            type_id,
            {
                "type": tensor["type_name"],
                "type_id": type_id,
                "tensors": 0,
                "elements": 0,
                "bytes": 0,
            },
        )
        entry["tensors"] += 1
        entry["elements"] += tensor["elements"]
        entry["bytes"] += tensor["size_bytes"]
        total_bytes += tensor["size_bytes"]
        total_elements += tensor["elements"]
    types = []
    for entry in sorted(summary.values(), key=lambda item: item["type"]):
        entry = dict(entry)
        entry["bpw"] = (
            round(entry["bytes"] * 8 / entry["elements"], 6)
            if entry["elements"]
            else None
        )
        types.append(entry)
    return {
        "tensor_types": types,
        "total_tensor_bytes": total_bytes,
        "total_elements": total_elements,
        "bpw": (
            round(total_bytes * 8 / total_elements, 6)
            if total_elements
            else None
        ),
    }


def _metadata_uint(metadata: dict, key: str):
    if key not in metadata:
        return None
    value = metadata[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GgufError(f"invalid uint metadata {key}")
    return value


def _split_paths(path: pathlib.Path, split_count: int, split_no: int) -> list[pathlib.Path]:
    if (
        isinstance(split_count, bool)
        or not isinstance(split_count, int)
        or split_count < 1
        or split_count > MAX_SHARDS
    ):
        raise GgufError(
            f"invalid GGUF split count {split_count!r}: must be 1..{MAX_SHARDS}"
        )
    if isinstance(split_no, bool) or not isinstance(split_no, int) or not 0 <= split_no < split_count:
        raise GgufError(f"invalid GGUF split index {split_no!r}")
    match = SPLIT_FILENAME_RE.match(path.name)
    if not match:
        raise GgufError(
            "split GGUF filename does not match <name>-00001-of-00002.gguf: "
            f"{path.name}"
        )
    prefix, index_text, count_text = match.group(1), match.group(2), match.group(3)
    if int(count_text) != split_count:
        raise GgufError(
            f"split GGUF filename count {count_text} does not match split.count "
            f"{split_count}"
        )
    index_width = len(index_text)
    count_width = len(count_text)
    if len(str(split_count)) > count_width:
        raise GgufError("split GGUF filename count width is too narrow")
    if int(index_text) != split_no + 1:
        raise GgufError(
            f"split GGUF shard index {index_text} does not match split.no {split_no}"
        )
    paths = []
    for i in range(split_count):
        name = (
            f"{prefix}-{i + 1:0{index_width}d}-of-"
            f"{split_count:0{count_width}d}.gguf"
        )
        paths.append(path.parent / name)
    return paths


def inspect_gguf(
    path,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    *,
    verify_identity: bool = False,
    verify_full: bool = False,
    cache_dir=None,
) -> dict:
    """Inspect a GGUF artifact (single or split set) and return a JSON-safe dict."""
    path = pathlib.Path(path)
    first = parse_gguf_file(path, max_header_bytes=max_header_bytes)
    metadata = first["metadata"]
    split_present = SPLIT_COUNT_KEY in first["metadata_types"]
    split_count = _metadata_uint(metadata, SPLIT_COUNT_KEY)
    if split_present and (
        split_count is None or split_count < 1 or split_count > MAX_SHARDS
    ):
        raise GgufError("invalid GGUF split count")
    shard_paths = [path]
    shard_entries = [
        {
            "index": 0,
            "path": str(path),
            "file_size": first["file_size"],
            "n_tensors": first["n_tensors"],
        }
    ]
    if split_present:
        split_no = _metadata_uint(metadata, SPLIT_NO_KEY)
        total_tensors = _metadata_uint(metadata, SPLIT_TENSORS_COUNT_KEY)
        if (
            split_no is None
            or split_no >= split_count
            or total_tensors is None
        ):
            raise GgufError("invalid split GGUF metadata")
        if split_count == 1:
            if split_no != 0 or len(first["tensors"]) != total_tensors:
                raise GgufError("invalid split GGUF metadata")
        else:
            shard_paths = _split_paths(path, split_count, split_no)
            shards = []
            for index, shard_path in enumerate(shard_paths):
                if shard_path == path:
                    shard = first
                else:
                    if not shard_path.exists():
                        raise GgufError(f"missing split GGUF shard: {shard_path.name}")
                    shard = parse_gguf_file(shard_path, max_header_bytes=max_header_bytes)
                shard_meta = shard["metadata"]
                if (
                    _metadata_uint(shard_meta, SPLIT_NO_KEY) != index
                    or _metadata_uint(shard_meta, SPLIT_COUNT_KEY) != split_count
                    or _metadata_uint(shard_meta, SPLIT_TENSORS_COUNT_KEY) != total_tensors
                    or shard["version"] != first["version"]
                    or (
                        shard["architecture"] is not None
                        and first["architecture"] is not None
                        and shard["architecture"] != first["architecture"]
                    )
                ):
                    raise GgufError(
                        f"inconsistent split GGUF shard metadata: {shard_path.name}"
                    )
                shards.append(shard)
            total_found = sum(len(shard["tensors"]) for shard in shards)
            if total_found != total_tensors:
                raise GgufError(
                    f"split GGUF tensor count mismatch: expected {total_tensors}, found {total_found}"
                )
            seen: set[str] = set()
            tensors = []
            shard_entries = []
            for index, shard in enumerate(shards):
                shard_entries.append(
                    {
                        "index": index,
                        "path": str(shard_paths[index]),
                        "file_size": shard["file_size"],
                        "n_tensors": shard["n_tensors"],
                    }
                )
                for tensor in shard["tensors"]:
                    if tensor["name"] in seen:
                        raise GgufError(
                            f"duplicate GGUF tensor name across shards: {tensor['name']}"
                        )
                    seen.add(tensor["name"])
                    entry = dict(tensor)
                    entry["shard_index"] = index
                    tensors.append(entry)
            first = dict(first)
            first["tensors"] = tensors
            first["n_tensors"] = total_found
            first["file_size"] = sum(shard["file_size"] for shard in shards)
            first["path"] = str(path)
            first["bytes_read"] = sum(shard["bytes_read"] for shard in shards)
            metadata = shards[0]["metadata"]
    else:
        split_count = 1

    tensors = first["tensors"]
    inventory = quant_inventory(tensors)
    result = {
        "format": "gguf",
        "ok": True,
        "path": str(path),
        "version": first["version"],
        "architecture": first["architecture"],
        "n_tensors": len(tensors),
        "n_metadata": first["n_metadata"],
        "metadata_keys": sorted(first["metadata_keys"]),
        "metadata_types": first["metadata_types"],
        "metadata": metadata,
        "alignment": first["alignment"],
        "data_offset": first["data_offset"],
        "file_size": first["file_size"],
        "quantization_label": _quantization_label(tensors),
        **inventory,
        "tensors": tensors,
        "shards": shard_entries,
        "split": {
            "count": split_count,
            "complete": True,
            "tensors_count": len(tensors),
        },
        "shards_ok": True,
        "has_mtp_tensors": any(
            t["name"].startswith("mtp.")
            or ".mtp." in t["name"]
            or ".nextn." in t["name"]
            for t in tensors
        ),
        "has_vision_tensors": any(
            t["name"].startswith(("model.visual", "visual.", "v."))
            for t in tensors
        ),
        "bytes_read": first["bytes_read"],
    }
    if verify_identity:
        result["identity"] = gguf_identity_v1(
            shard_paths,
            verify_full=verify_full,
            cache_dir=cache_dir,
        )
    return result


# ---------------------------------------------------------------------------
# gguf-sha256-v1 full-content identity + per-user digest cache
# ---------------------------------------------------------------------------

def _file_stamp(path: pathlib.Path) -> str:
    try:
        st = path.lstat()
    except OSError as exc:
        raise GgufError(f"cannot stat GGUF file: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise GgufError(f"GGUF path is a symbolic link: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise GgufError(f"GGUF path is not a regular file: {path}")
    return _stamp_from_stat(st)


def _default_cache_root() -> pathlib.Path:
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return pathlib.Path(base)
    return pathlib.Path.home() / ".cache"


def _open_cache(
    cache_dir=None,
) -> pathlib.Path | None:
    """Return a verified owner-only 0700 cache directory, or None to skip."""
    if cache_dir is not None:
        root = pathlib.Path(cache_dir)
    else:
        root = _default_cache_root() / "strixd" / "gguf-sha256-v1"
    try:
        if root.is_symlink():
            return None
        root = _resolve_path(root, "GGUF cache directory")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = root.lstat()
        if (
            stat.S_ISLNK(st.st_mode)
            or not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.getuid()
        ):
            return None
        os.chmod(root, 0o700)
        st = root.lstat()
    except (GgufError, OSError):
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return None
    if st.st_uid != os.getuid() or (stat.S_IMODE(st.st_mode) & 0o077) != 0:
        return None
    return root


def _read_cached_digest(cache: pathlib.Path | None, key: str) -> str | None:
    if cache is None:
        return None
    try:
        stream, st = _open_regular_file(cache / key, "GGUF cache entry")
    except GgufError:
        return None
    with stream:
        if st.st_uid != os.getuid() or (stat.S_IMODE(st.st_mode) & 0o077) != 0:
            return None
        if st.st_size != 65:
            return None
        try:
            raw = stream.read(66)
        except OSError:
            return None
    if len(raw) != 65 or raw[-1:] != b"\n":
        return None
    digest = raw[:-1].decode("ascii", "ignore")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return None
    return digest


def _store_cached_digest(cache: pathlib.Path | None, key: str, digest: str) -> None:
    if cache is None:
        return
    try:
        cache = _resolve_path(cache, "GGUF cache directory")
    except GgufError:
        return
    target = cache / key
    fd = None
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix=f".{key}.", dir=cache)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = None
            stream.write((digest + "\n").encode("ascii"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, target)
        temp_path = None
        try:
            dir_fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            except OSError:
                pass
            finally:
                os.close(dir_fd)
    except OSError:
        pass
    finally:
        if fd is not None:
            os.close(fd)
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _stamp_from_stat(st) -> str:
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def _hash_file_sha256(path: pathlib.Path, expected_stamp: str, chunk=8 * 1024 * 1024) -> str:
    stream, st = _open_regular_file(path, "GGUF")
    if _stamp_from_stat(st) != expected_stamp:
        stream.close()
        raise GgufError("GGUF file changed during identity lookup")
    digest = hashlib.sha256()
    try:
        with stream:
            while True:
                block = stream.read(chunk)
                if not block:
                    break
                digest.update(block)
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise GgufError(f"cannot read GGUF file for identity: {exc}") from exc
    if _stamp_from_stat(after) != expected_stamp:
        raise GgufError("GGUF file changed during identity lookup")
    return digest.hexdigest()


def gguf_identity_v1(
    paths,
    *,
    verify_full: bool = False,
    cache_dir=None,
) -> dict:
    """Compute or retrieve the full-content ``gguf-sha256-v1`` identity.

    The identity hashes every byte of every shard in the supplied order:
    ``SHA-256("gguf-sha256-v1" || for each shard: ":" || size || ":" || hex_digest)``
    where ``hex_digest`` is the shard's SHA-256 hex string. Matches MBufo's
    ``GgufIdentityHex`` domain separation. Per-shard digests are cached under
    an owner-only cache keyed by device/inode/size/mtime/ctime unless
    ``verify_full`` is set.
    """
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = [paths]
    paths = [pathlib.Path(p) for p in paths]
    if not paths:
        raise GgufError("no GGUF shards supplied for identity")
    cache = None if verify_full else _open_cache(cache_dir)
    regions = []
    outer = hashlib.sha256()
    outer.update(GGUF_IDENTITY_SCHEME.encode("ascii"))
    for path in paths:
        stamp = _file_stamp(path)
        size = path.lstat().st_size
        key = hashlib.sha256(stamp.encode("ascii")).hexdigest() if cache else ""
        digest = _read_cached_digest(cache, key) if cache else None
        cached = digest is not None
        if digest is None:
            digest = _hash_file_sha256(path, stamp)
        elif _file_stamp(path) != stamp:
            raise GgufError("GGUF file changed during identity lookup")
        if cache is not None and not cached:
            _store_cached_digest(cache, key, digest)
        outer.update(f":{size}:".encode("ascii"))
        outer.update(digest.encode("ascii"))
        regions.append(
            {
                "path": str(path),
                "size": size,
                "sha256": digest,
                "cached": cached,
            }
        )
    return {
        "scheme": GGUF_IDENTITY_SCHEME,
        "digest": outer.hexdigest(),
        "regions": regions,
    }


def split_status(path) -> dict:
    """Non-raising split completeness probe used by local scanners."""
    path = pathlib.Path(path)
    try:
        parsed = parse_gguf_file(path)
        metadata = parsed["metadata"]
        types = set(parsed["metadata_types"].keys())
        if SPLIT_COUNT_KEY not in types:
            return {"split": False, "complete": True, "actionable": True}
        count = _metadata_uint(metadata, SPLIT_COUNT_KEY)
        no = _metadata_uint(metadata, SPLIT_NO_KEY)
        total = _metadata_uint(metadata, SPLIT_TENSORS_COUNT_KEY)
        if (
            count is None
            or count < 1
            or count > MAX_SHARDS
            or no is None
            or no >= count
        ):
            return {
                "split": True,
                "complete": False,
                "actionable": False,
                "note": "invalid split.* metadata",
            }
        if count == 1:
            if no != 0 or total is None or total != parsed["n_tensors"]:
                return {
                    "split": True,
                    "complete": False,
                    "actionable": False,
                    "note": "invalid split.* metadata",
                }
            return {"split": True, "complete": True, "actionable": True, "count": 1}
        try:
            paths = _split_paths(path, count, no)
        except GgufError as exc:
            return {
                "split": True,
                "complete": False,
                "actionable": False,
                "note": str(exc),
            }
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            return {
                "split": True,
                "complete": False,
                "actionable": False,
                "count": count,
                "missing": missing,
                "note": f"incomplete split GGUF: missing {len(missing)} of {count} shards",
            }
        try:
            inspect_gguf(path)
        except GgufError as exc:
            return {
                "split": True,
                "complete": False,
                "actionable": False,
                "count": count,
                "note": str(exc),
            }
        return {"split": True, "complete": True, "actionable": True, "count": count}
    except GgufError as exc:
        return {"split": False, "complete": False, "actionable": False, "note": str(exc)}
