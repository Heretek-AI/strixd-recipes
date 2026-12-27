"""Safetensors inspection and validation (stdlib-only).

Adapted from MBufo ``tools/mbufo/safetensors.py`` at commit
235c2736e5a3eb2a1a9e14245f09733e7db81d3b (MIT License,
Copyright (c) 2026 Gufo contributors). See THIRD_PARTY_NOTICES.md and
third_party/mbufo/LICENSE.

Local adaptations:
- Bounded header reads (``max_header_bytes``) and an explicit file-size
  sanity check before allocating the header buffer.
- Reject non-integer/bool shape dimensions and data offsets.
- Reject symlinked snapshot directories, shards, and index files, and
  reject index shard names that are not direct children of the snapshot.
- Reject corrupt index metadata and duplicate tensor entries with
  stable error messages.

Source snapshot checks:

- Validate header length, JSON, dtype, shape, byte offsets, non-overlap.
- Reject duplicate tensor names and missing indexed tensors.
- Reject files not referenced by the selected index.
- Verify tensor byte length from dtype and shape.
- Hash every source file with SHA-256.
- Write source-manifest.json.

Reads tensor payloads lazily via bounded buffered reads (never the whole
checkpoint resident).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

# safetensors dtypes -> (ctype, element bytes). Matches the reference
# safetensors header format (little-endian). The MBufo source snapshot
# omitted F16 and the 8-bit floats; restore the standard dtype sizes so
# common HF checkpoints validate (ported fix, 2026-12-27).
DTYPES = {
    "F32": ("f", 4),
    "F64": ("d", 8),
    "F16": ("e", 2),
    "BF16": ("e", 2),
    "F8_E4M3": ("B", 1),
    "F8_E5M2": ("B", 1),
    "I8": ("b", 1),
    "I16": ("h", 2),
    "I32": ("i", 4),
    "I64": ("q", 8),
    "U8": ("B", 1),
    "U16": ("H", 2),
    "U32": ("I", 4),
    "U64": ("Q", 8),
    "BOOL": ("?", 1),
}

# A safetensors header is JSON metadata; cap it so a corrupt/malicious
# 8-byte length prefix cannot trigger a huge allocation.
MAX_HEADER_BYTES = 100 * 1024 * 1024


class SafetensorsError(Exception):
    pass


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SafetensorsError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json_bytes(data: bytes, source: str):
    try:
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except SafetensorsError:
        raise
    except Exception as exc:
        raise SafetensorsError(f"{source}: invalid JSON: {exc}") from exc
    return value


def load_json_file(path: Path):
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read JSON: {exc}") from exc
    return load_json_bytes(data, str(path))


def dtype_size(dtype: str) -> int:
    if dtype not in DTYPES:
        raise SafetensorsError(f"unknown dtype {dtype!r}")
    return DTYPES[dtype][1]


def read_header(path: Path, max_header_bytes: int = MAX_HEADER_BYTES):
    """Read and validate the safetensors header. Returns (header_dict, data_offset)."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to stat file: {exc}") from exc
    if size < 8:
        raise SafetensorsError(f"{path}: truncated header-length field")
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SafetensorsError(f"{path}: truncated header-length field")
        (nbytes,) = struct.unpack("<Q", raw)
        if nbytes > max_header_bytes:
            raise SafetensorsError(
                f"{path}: header length {nbytes} exceeds limit {max_header_bytes}"
            )
        if nbytes > size - 8:
            raise SafetensorsError(f"{path}: header length {nbytes} exceeds file")
        header = f.read(nbytes)
        if len(header) != nbytes:
            raise SafetensorsError(f"{path}: header length {nbytes} exceeds file")
        hdr = load_json_bytes(header, str(path))
        if not isinstance(hdr, dict):
            raise SafetensorsError(f"{path}: header must be a JSON dict")
        return hdr, 8 + nbytes


def _tensor_bytes(dtype: str, shape: list):
    n = 1
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise SafetensorsError(f"negative shape dimension {d}")
        n *= d
    return n * dtype_size(dtype)


def validate_file(
    path: Path, expect: set | None = None, max_header_bytes: int = MAX_HEADER_BYTES
) -> dict:
    """Validate one safetensors file. Returns {name: (dtype, shape, offset, length)}.

    Verifies dtype, shape, byte offsets, non-overlap, and that each tensor's
    declared byte length fits inside the file payload.
    """
    path = Path(path)
    hdr, data_off = read_header(path, max_header_bytes=max_header_bytes)
    size = path.stat().st_size
    infos = {}
    # First pass: parse shapes and lengths, reject duplicates.
    for name, meta in hdr.items():
        if name == "__metadata__":
            if not isinstance(meta, dict):
                raise SafetensorsError(f"{path}: __metadata__ must be a dict")
            continue
        if not isinstance(name, str) or not name:
            raise SafetensorsError(f"{path}: tensor name must be a non-empty string")
        if not isinstance(meta, dict):
            raise SafetensorsError(f"{path}: tensor {name!r} metadata not a dict")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        data_offsets = meta.get("data_offsets")
        if dtype not in DTYPES:
            raise SafetensorsError(f"{path}: {name}: unknown dtype {dtype!r}")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) for d in shape
        ):
            raise SafetensorsError(f"{path}: {name}: bad shape {shape!r}")
        if (
            not isinstance(data_offsets, list)
            or len(data_offsets) != 2
            or not all(
                isinstance(offset, int) and not isinstance(offset, bool)
                for offset in data_offsets
            )
        ):
            raise SafetensorsError(f"{path}: {name}: bad data_offsets")
        if name in infos:
            raise SafetensorsError(f"{path}: duplicate tensor {name!r}")
        infos[name] = (dtype, tuple(shape), tuple(data_offsets))
    # Second pass: bounds and overlap.
    declared = []
    for name, (dtype, shape, (b0, b1)) in infos.items():
        tbytes = _tensor_bytes(dtype, list(shape))
        if b0 < 0 or b0 >= b1 or b1 - b0 != tbytes:
            raise SafetensorsError(
                f"{path}: {name}: offsets [{b0},{b1}) length {b1-b0} != tensor bytes {tbytes}"
            )
        if data_off + b1 > size:
            raise SafetensorsError(
                f"{path}: {name}: payload [{b0},{b1}) beyond file size {size}"
            )
        declared.append((name, b0, b1))
    declared.sort(key=lambda t: t[1])
    for i in range(1, len(declared)):
        if declared[i][1] < declared[i - 1][2]:
            raise SafetensorsError(
                f"{path}: overlapping payloads {declared[i-1][0]} and {declared[i][0]}"
            )
    if expect is not None:
        actual = set(infos)
        missing = expect - actual
        extra = actual - expect
        if missing:
            raise SafetensorsError(
                f"{path}: missing indexed tensors: {sorted(missing)}"
            )
        if extra:
            raise SafetensorsError(
                f"{path}: tensors absent from index: {sorted(extra)}"
            )
    return infos


def read_tensor(
    path: Path,
    info,
    dtype: str | None = None,
    shape=None,
    data_off: int | None = None,
    offset: int = 0,
):
    """Lazily read one tensor's bytes (bounded I/O). Returns bytes.

    info may be (dtype, shape, (b0, b1)) from validate_file or the raw header
    dict with "data_offsets". ``dtype``/``shape``/``data_off`` are accepted
    for callers that already parsed the header; data_off is required unless
    supplied explicitly.
    """
    if isinstance(info, dict):
        b0, b1 = info["data_offsets"]
    else:
        b0, b1 = info[2]
    if data_off is None:
        raise SafetensorsError("read_tensor requires data_off")
    if offset < 0 or offset > (b1 - b0):
        raise SafetensorsError("tensor read offset out of range")
    with Path(path).open("rb") as f:
        f.seek(data_off + b0 + offset)
        return f.read(b1 - b0 - offset)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            c = f.read(chunk)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SafetensorsError(f"{label} is a symbolic link: {path.name}")


def inspect_snapshot(dir_path: Path, index_path: Path | None):
    """Inspect a HF snapshot. Returns (tensors, files) manifest fields.

    index_path: model.safetensors.index.json if present (sharded).
    """
    dir_path = Path(dir_path)
    if dir_path.is_symlink():
        raise SafetensorsError(f"snapshot directory is a symbolic link: {dir_path}")
    if not dir_path.is_dir():
        raise SafetensorsError(f"snapshot path is not a directory: {dir_path}")
    tensors = {}
    files = []
    if index_path is not None:
        index_path = Path(index_path)
        _reject_symlink(index_path, "index file")
        if not index_path.is_file():
            raise SafetensorsError(f"index file missing: {index_path}")
        try:
            index_path.relative_to(dir_path)
        except ValueError as exc:
            raise SafetensorsError(
                f"{index_path}: index escapes the snapshot directory"
            ) from exc
        index = load_json_file(index_path)
        if not isinstance(index, dict):
            raise SafetensorsError(f"{index_path}: index must be a JSON object")
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise SafetensorsError("index.json missing weight_map")
        # Map shard -> names
        shard_names = {}
        for name, shard in weight_map.items():
            if not isinstance(name, str) or not name:
                raise SafetensorsError("index contains an invalid tensor name")
            if not isinstance(shard, str) or not shard:
                raise SafetensorsError(
                    f"index tensor {name!r} has an invalid shard name"
                )
            if "/" in shard or "\\" in shard or shard in (".", ".."):
                raise SafetensorsError(
                    f"index tensor {name!r} escapes the snapshot directory"
                )
            shard_path = Path(shard)
            if shard_path.is_absolute() or ".." in shard_path.parts:
                raise SafetensorsError(
                    f"index tensor {name!r} escapes the snapshot directory"
                )
            if name in shard_names:
                raise SafetensorsError(f"duplicate tensor {name!r} in index")
            shard_names[name] = shard
        shards = {}
        for name, shard in shard_names.items():
            shards.setdefault(shard, []).append(name)
        expected_shards = set(shards)
        actual_shards = set()
        for entry in dir_path.iterdir():
            if entry.name.endswith(".safetensors"):
                _reject_symlink(entry, "safetensors shard")
                if not entry.is_file():
                    raise SafetensorsError(
                        f"non-regular safetensors entry: {entry.name}"
                    )
                actual_shards.add(entry.name)
        unreferenced = actual_shards - expected_shards
        if unreferenced:
            raise SafetensorsError(
                f"unreferenced safetensors shards: {sorted(unreferenced)}"
            )
        for shard in sorted(shards):
            names = shards[shard]
            p = dir_path / shard
            _reject_symlink(p, "indexed shard")
            if not p.exists() or not p.is_file():
                raise SafetensorsError(f"indexed shard missing: {shard}")
            infos = validate_file(p, expect=set(names))
            for n in sorted(names):
                if n in tensors:
                    raise SafetensorsError(
                        f"duplicate tensor {n!r} across snapshot shards"
                    )
                tensors[n] = (shard, infos[n])
            files.append(p)
    else:
        # Single-file snapshot: model.safetensors
        cands = []
        for entry in dir_path.iterdir():
            if entry.name.endswith(".safetensors"):
                _reject_symlink(entry, "safetensors file")
                if not entry.is_file():
                    raise SafetensorsError(
                        f"non-regular safetensors entry: {entry.name}"
                    )
                cands.append(entry)
        if len(cands) != 1:
            raise SafetensorsError(
                f"expected exactly one safetensors file, got {len(cands)}"
            )
        p = cands[0]
        infos = validate_file(p)
        for n in sorted(infos):
            tensors[n] = (p.name, infos[n])
        files.append(p)

    return tensors, files
