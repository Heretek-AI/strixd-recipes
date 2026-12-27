"""Safetensors inspection and validation (stdlib-only).

Adapted from MBufo ``tools/mbufo/safetensors.py`` at commit
235c2736e5a3eb2a1a9e14245f09733e7db81d3b (MIT License,
Copyright (c) 2026 Gufo contributors). See THIRD_PARTY_NOTICES.md and
third_party/mbufo/LICENSE.

Local adaptations:
- Bounded header reads (``max_header_bytes``) and an explicit file-size
  sanity check before allocating the header buffer.
- Bounded index reads (``max_index_bytes``) before JSON decoding.
- Reject non-integer/bool shape dimensions and data offsets.
- Reject symlinked snapshot directories, shards, and index files, and
  reject index shard names that are not direct children of the snapshot.
- Reject corrupt index metadata and duplicate tensor entries with
  stable error messages.
- Validate ``__metadata__`` as a string-to-string map, require dtype
  values to be strings, accept zero-byte tensors, and require tensor
  ranges to contiguously cover the complete data section.
- Normalize filesystem I/O failures to ``SafetensorsError``.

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

import errno
import hashlib
import json
import os
import stat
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

# Snapshot index JSON is bookkeeping, never model-scale; bound the read
# before allocating or decoding.
MAX_INDEX_BYTES = 16 * 1024 * 1024


class SafetensorsError(Exception):
    pass


def _resolve_path(raw, what: str = "safetensors path") -> Path:
    """Resolve a path argument and keep relative paths inside the cwd."""
    candidate = Path(raw).expanduser()
    try:
        if not candidate.is_absolute():
            cwd = Path.cwd().resolve()
            resolved = (cwd / candidate).resolve()
            if not resolved.is_relative_to(cwd):
                raise SafetensorsError(f"{what} escapes current directory: {raw}")
            return resolved
        return candidate.resolve()
    except RuntimeError as exc:
        raise SafetensorsError(f"{what} cannot be resolved: {exc}") from exc


def _resolve_parent(raw, what: str = "safetensors path") -> tuple[Path, str]:
    candidate = Path(raw).expanduser()
    try:
        if candidate.is_absolute():
            parent = candidate.parent.resolve()
        else:
            cwd = Path.cwd().resolve()
            parent = (cwd / candidate.parent).resolve()
            if not parent.is_relative_to(cwd):
                raise SafetensorsError(f"{what} escapes current directory: {raw}")
    except RuntimeError as exc:
        raise SafetensorsError(f"{what} cannot be resolved: {exc}") from exc
    leaf = candidate.name
    if leaf in ("", ".", "..") or "/" in leaf or "\\" in leaf or "\x00" in leaf:
        raise SafetensorsError(f"invalid {what}: {raw}")
    return parent, leaf


def _open_regular_file(raw, what: str = "safetensors path"):
    parent, leaf = _resolve_parent(raw, what)
    try:
        with os.scandir(parent) as entries:
            entry_name = next(
                (entry.name for entry in entries if entry.name == leaf), None
            )
    except OSError as exc:
        raise SafetensorsError(f"{raw}: unable to stat file: {exc}") from exc
    if entry_name is None:
        raise SafetensorsError(
            f"{raw}: unable to stat file: No such file or directory"
        )
    try:
        dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as exc:
        raise SafetensorsError(f"{raw}: unable to stat file: {exc}") from exc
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
                raise SafetensorsError(f"{raw}: symbolic link is not allowed") from exc
            raise SafetensorsError(f"{raw}: unable to open file: {exc}") from exc
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise SafetensorsError(f"{raw}: unable to stat file: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise SafetensorsError(f"{raw}: not a regular file")
    return os.fdopen(fd, "rb"), st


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


def load_json_file(path: Path, max_bytes: int = MAX_INDEX_BYTES):
    if not isinstance(max_bytes, int) or max_bytes < 0:
        raise SafetensorsError(f"{path}: invalid JSON size limit {max_bytes!r}")
    try:
        stream, st = _open_regular_file(path, "JSON path")
    except SafetensorsError:
        raise
    try:
        with stream:
            size = st.st_size
            if size > max_bytes:
                raise SafetensorsError(
                    f"{path}: JSON file length {size} exceeds limit {max_bytes}"
                )
            data = stream.read(max_bytes + 1)
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read JSON: {exc}") from exc
    if len(data) > max_bytes:
        raise SafetensorsError(
            f"{path}: JSON file length exceeds limit {max_bytes}"
        )
    return load_json_bytes(data, str(path))


def dtype_size(dtype: str) -> int:
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise SafetensorsError(f"unknown dtype {dtype!r}")
    return DTYPES[dtype][1]


def _parse_header_stream(stream, size: int, path: Path, max_header_bytes: int):
    try:
        raw = stream.read(8)
        if len(raw) != 8:
            raise SafetensorsError(f"{path}: truncated header-length field")
        (nbytes,) = struct.unpack("<Q", raw)
        if nbytes > max_header_bytes:
            raise SafetensorsError(
                f"{path}: header length {nbytes} exceeds limit {max_header_bytes}"
            )
        if nbytes > size - 8:
            raise SafetensorsError(f"{path}: header length {nbytes} exceeds file")
        header = stream.read(nbytes)
        if len(header) != nbytes:
            raise SafetensorsError(f"{path}: header length {nbytes} exceeds file")
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read header: {exc}") from exc
    hdr = load_json_bytes(header, str(path))
    if not isinstance(hdr, dict):
        raise SafetensorsError(f"{path}: header must be a JSON dict")
    return hdr, 8 + nbytes


def read_header(path: Path, max_header_bytes: int = MAX_HEADER_BYTES):
    """Read and validate the safetensors header. Returns (header_dict, data_offset)."""
    path = Path(path)
    try:
        stream, st = _open_regular_file(path)
    except SafetensorsError:
        raise
    try:
        with stream:
            size = st.st_size
            if size < 8:
                raise SafetensorsError(f"{path}: truncated header-length field")
            return _parse_header_stream(stream, size, path, max_header_bytes)
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read header: {exc}") from exc


def _tensor_bytes(dtype: str, shape: list, max_bytes: int | None = None):
    element_size = dtype_size(dtype)
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise SafetensorsError(f"negative shape dimension {d}")
    if any(d == 0 for d in shape):
        return 0
    if max_bytes is None:
        n = 1
        for d in shape:
            n *= d
        return n * element_size
    max_elements = max_bytes // element_size
    n = 1
    for d in shape:
        if n > max_elements // d:
            return None
        n *= d
    return n * element_size


def _validate_header_entries(path: Path, hdr: dict) -> dict:
    infos = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            if not isinstance(meta, dict) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in meta.items()
            ):
                raise SafetensorsError(
                    f"{path}: __metadata__ must map strings to strings"
                )
            continue
        if not isinstance(name, str) or not name:
            raise SafetensorsError(f"{path}: tensor name must be a non-empty string")
        if not isinstance(meta, dict):
            raise SafetensorsError(f"{path}: tensor {name!r} metadata not a dict")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        data_offsets = meta.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPES:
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
    return infos


def _validate_payload_ranges(
    path: Path, infos: dict, data_off: int, size: int
) -> None:
    declared = []
    available = max(size - data_off, 0)
    for name, (dtype, shape, (b0, b1)) in infos.items():
        if b0 < 0 or b0 > b1:
            raise SafetensorsError(
                f"{path}: {name}: invalid offsets [{b0},{b1})"
            )
        if data_off + b1 > size:
            raise SafetensorsError(
                f"{path}: {name}: payload [{b0},{b1}) beyond file size {size}"
            )
        tbytes = _tensor_bytes(dtype, list(shape), max_bytes=available)
        if tbytes is None:
            raise SafetensorsError(
                f"{path}: {name}: tensor byte size exceeds file payload"
            )
        if b1 - b0 != tbytes:
            raise SafetensorsError(
                f"{path}: {name}: offsets [{b0},{b1}) length {b1-b0} != tensor bytes {tbytes}"
            )
        declared.append((name, b0, b1))
    declared.sort(key=lambda item: (item[1], item[2]))
    cursor = 0
    previous = None
    for name, b0, b1 in declared:
        if b0 < cursor:
            raise SafetensorsError(
                f"{path}: overlapping payloads {previous} and {name}"
            )
        if b0 > cursor:
            raise SafetensorsError(
                f"{path}: gap in tensor payload before {name}: expected offset {cursor}, got {b0}"
            )
        previous = name
        cursor = b1
    data_size = size - data_off
    if cursor != data_size:
        raise SafetensorsError(
            f"{path}: tensor payload ranges do not cover the complete data section"
        )


def validate_file(
    path: Path, expect: set | None = None, max_header_bytes: int = MAX_HEADER_BYTES
) -> dict:
    """Validate one safetensors file. Returns {name: (dtype, shape, offset, length)}.

    Verifies dtype, shape, byte offsets, non-overlap, and that each tensor's
    declared byte length fits inside the file payload.
    """
    path = Path(path)
    stream, st = _open_regular_file(path)
    try:
        with stream:
            hdr, data_off = _parse_header_stream(
                stream, st.st_size, path, max_header_bytes
            )
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read header: {exc}") from exc
    size = st.st_size
    infos = _validate_header_entries(path, hdr)
    _validate_payload_ranges(path, infos, data_off, size)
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
    data_off: int | None = None,
    offset: int = 0,
):
    """Lazily read one tensor's bytes (bounded I/O). Returns bytes.

    info may be (dtype, shape, (b0, b1)) from validate_file or the raw header
    dict with "data_offsets"; data_off is required.
    """
    path = Path(path)
    if isinstance(info, dict):
        b0, b1 = info["data_offsets"]
    else:
        b0, b1 = info[2]
    if data_off is None:
        raise SafetensorsError("read_tensor requires data_off")
    if offset < 0 or offset > (b1 - b0):
        raise SafetensorsError("tensor read offset out of range")
    stream, _st = _open_regular_file(path)
    try:
        with stream:
            stream.seek(data_off + b0 + offset)
            return stream.read(b1 - b0 - offset)
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to read tensor: {exc}") from exc


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    path = Path(path)
    stream, _st = _open_regular_file(path)
    h = hashlib.sha256()
    try:
        with stream:
            while True:
                c = stream.read(chunk)
                if not c:
                    break
                h.update(c)
    except SafetensorsError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"{path}: unable to hash file: {exc}") from exc
    return h.hexdigest()


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SafetensorsError(f"{label} is a symbolic link: {path.name}")


def _snapshot_index_entries(dir_path: Path, index_path: Path):
    _reject_symlink(index_path, "index file")
    if not index_path.is_file():
        raise SafetensorsError(f"index file missing: {index_path}")
    parent, leaf = _resolve_parent(index_path, "index file")
    if not parent.is_relative_to(dir_path):
        raise SafetensorsError(
            f"{index_path}: index escapes the snapshot directory"
        )
    index = load_json_file(parent / leaf)
    if not isinstance(index, dict):
        raise SafetensorsError(f"{resolved_index}: index must be a JSON object")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise SafetensorsError("index.json missing weight_map")
    return weight_map


def _group_index_shards(weight_map: dict) -> dict[str, list[str]]:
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
    shards: dict[str, list[str]] = {}
    for name, shard in shard_names.items():
        shards.setdefault(shard, []).append(name)
    return shards


def _list_snapshot_entries(dir_path: Path):
    try:
        return list(dir_path.iterdir())
    except OSError as exc:
        raise SafetensorsError(
            f"{dir_path}: unable to list snapshot directory: {exc}"
        ) from exc


def _inspect_indexed_snapshot(
    dir_path: Path, index_path: Path, max_header_bytes: int
):
    weight_map = _snapshot_index_entries(dir_path, index_path)
    shards = _group_index_shards(weight_map)
    expected_shards = set(shards)
    actual_shards = set()
    for entry in _list_snapshot_entries(dir_path):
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
    tensors = {}
    files = []
    for shard in sorted(shards):
        names = shards[shard]
        path = dir_path / shard
        _reject_symlink(path, "indexed shard")
        if not path.exists() or not path.is_file():
            raise SafetensorsError(f"indexed shard missing: {shard}")
        infos = validate_file(
            path, expect=set(names), max_header_bytes=max_header_bytes
        )
        for name in sorted(names):
            if name in tensors:
                raise SafetensorsError(
                    f"duplicate tensor {name!r} across snapshot shards"
                )
            tensors[name] = (shard, infos[name])
        files.append(path)
    return tensors, files


def _inspect_single_snapshot(dir_path: Path, max_header_bytes: int):
    cands = []
    for entry in _list_snapshot_entries(dir_path):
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
    path = cands[0]
    infos = validate_file(path, max_header_bytes=max_header_bytes)
    tensors = {name: (path.name, infos[name]) for name in sorted(infos)}
    return tensors, [path]


def inspect_snapshot(
    dir_path: Path,
    index_path: Path | None,
    max_header_bytes: int = MAX_HEADER_BYTES,
):
    """Inspect a HF snapshot. Returns (tensors, files) manifest fields.

    index_path: model.safetensors.index.json if present (sharded).
    """
    dir_path = Path(dir_path)
    if dir_path.is_symlink():
        raise SafetensorsError(f"snapshot directory is a symbolic link: {dir_path}")
    if not dir_path.is_dir():
        raise SafetensorsError(f"snapshot path is not a directory: {dir_path}")
    dir_path = _resolve_path(dir_path, "snapshot directory")
    if index_path is not None:
        return _inspect_indexed_snapshot(
            dir_path, Path(index_path), max_header_bytes
        )
    return _inspect_single_snapshot(dir_path, max_header_bytes)
