#!/usr/bin/env python3
"""Artifact parser tests: bounded GGUF inspector/identity + safetensors validator."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gguf  # noqa: E402
import model_scanner  # noqa: E402
import safetensors  # noqa: E402

_inspect_spec = importlib.util.spec_from_file_location(
    "inspect_artifact", SCRIPTS / "inspect-artifact.py"
)
inspect_artifact = importlib.util.module_from_spec(_inspect_spec)
_inspect_spec.loader.exec_module(inspect_artifact)

GGUF_GGML_F32 = 0
GGUF_GGML_F16 = 1
GGUF_GGML_Q4_0 = 2
GGUF_GGML_Q4_K = 12


def _pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_bytes(key: str, tag: int, value) -> bytes:
    out = _pack_string(key) + struct.pack("<I", tag)
    if tag == 8:
        out += _pack_string(value)
    elif tag == 6:
        out += struct.pack("<f", value)
    elif tag == 7:
        out += struct.pack("<B", 1 if value else 0)
    elif tag == 4:
        out += struct.pack("<I", value)
    elif tag == 5:
        out += struct.pack("<i", value)
    elif tag == 10:
        out += struct.pack("<Q", value)
    elif tag == 11:
        out += struct.pack("<q", value)
    elif tag == 12:
        out += struct.pack("<d", value)
    elif tag == 9:
        item_tag, items = value
        out += struct.pack("<I", item_tag) + struct.pack("<Q", len(items))
        if item_tag == 8:
            for item in items:
                out += _pack_string(item)
        elif item_tag == 4:
            for item in items:
                out += struct.pack("<I", item)
        elif item_tag == 10:
            for item in items:
                out += struct.pack("<Q", item)
        else:
            raise ValueError(f"unsupported array item tag {item_tag}")
    else:
        raise ValueError(f"unsupported tag {tag}")
    return out


_TENSOR_DATA = {
    GGUF_GGML_F32: (1, 4),
    GGUF_GGML_F16: (1, 2),
    GGUF_GGML_Q4_0: (32, 18),
    GGUF_GGML_Q4_K: (256, 144),
}


def build_gguf_bytes(
    *,
    arch: str = "qwen4exp",
    tensors: list[tuple[str, list[int], int]] | None = None,
    metadata: list[tuple[str, int, object]] | None = None,
    version: int = 3,
    alignment: int = 32,
    bad_magic: bool = False,
    tensor_offset_override: int | None = None,
) -> bytes:
    tensors = tensors if tensors is not None else [("blk.0.weight", [4], GGUF_GGML_F32)]
    kvs = [("general.architecture", 8, arch)]
    if alignment != 32:
        kvs.append(("general.alignment", 10, alignment))
    if metadata:
        kvs.extend(metadata)
    tensor_infos = []
    data_chunks = []
    data_size = 0
    offsets = []
    for name, ne, type_id in tensors:
        elements = 1
        for dim in ne:
            elements *= dim
        block, block_bytes = _TENSOR_DATA.get(type_id, (1, 0))
        size_bytes = (elements // block) * block_bytes if elements % block == 0 else 0
        pos = (data_size + alignment - 1) // alignment * alignment
        offsets.append(pos)
        payload = bytes((i * 13 + 7) % 251 for i in range(size_bytes))
        data_chunks.append((pos, payload))
        data_size = pos + size_bytes
    if tensor_offset_override is not None:
        offsets[0] = tensor_offset_override
    kv_blob = b"".join(_kv_bytes(*kv) for kv in kvs)
    tensor_blob = b""
    for (name, ne, type_id), offset in zip(tensors, offsets):
        tensor_blob += _pack_string(name)
        tensor_blob += struct.pack("<I", len(ne))
        for dim in ne:
            tensor_blob += struct.pack("<Q", dim)
        tensor_blob += struct.pack("<I", type_id)
        tensor_blob += struct.pack("<Q", offset)
    header_len = 24 + len(kv_blob) + len(tensor_blob)
    data_start = (header_len + alignment - 1) // alignment * alignment
    payload_file = bytearray(data_start + (data_size if tensors else 0))
    pos = 0
    payload_file[0:4] = b"GGUF"
    pos = 4
    payload_file[pos : pos + 4] = struct.pack("<I", version)
    pos += 4
    payload_file[pos : pos + 8] = struct.pack("<Q", len(tensors))
    pos += 8
    payload_file[pos : pos + 8] = struct.pack("<Q", len(kvs))
    pos += 8
    payload_file[pos : pos + len(kv_blob)] = kv_blob
    pos += len(kv_blob)
    payload_file[pos : pos + len(tensor_blob)] = tensor_blob
    for (offset, payload) in data_chunks:
        if tensor_offset_override is not None and offset == data_chunks[0][0]:
            continue
        payload_file[data_start + offset : data_start + offset + len(payload)] = payload
    if tensor_offset_override is not None:
        offset, payload = data_chunks[0]
        if data_start + tensor_offset_override + len(payload) <= len(payload_file):
            payload_file[
                data_start + tensor_offset_override : data_start
                + tensor_offset_override
                + len(payload)
            ] = payload
    if bad_magic:
        payload_file[0:4] = b"NGUF"
    return bytes(payload_file)


def build_gguf(path: pathlib.Path, **kwargs) -> pathlib.Path:
    path.write_bytes(build_gguf_bytes(**kwargs))
    return path


def make_safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]], metadata=None) -> bytes:
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data_parts = []
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        data_parts.append(payload)
        offset += len(payload)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(data_parts)


class GgufTests(unittest.TestCase):
    def test_valid_gguf_inventory_and_bpw(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = build_gguf(
                pathlib.Path(tmp) / "qwen4exp-Qwen4-35B-A3B-test.gguf",
                arch="qwen4exp",
                tensors=[
                    ("blk.0.weight", [256], GGUF_GGML_Q4_K),
                    ("blk.0.norm", [4], GGUF_GGML_F32),
                ],
            )
            result = gguf.inspect_gguf(path)
            self.assertTrue(result["ok"])
            self.assertEqual(result["format"], "gguf")
            self.assertEqual(result["architecture"], "qwen4exp")
            self.assertEqual(result["n_tensors"], 2)
            self.assertTrue(result["shards_ok"])
            self.assertEqual(result["split"]["count"], 1)
            names = {entry["type"]: entry for entry in result["tensor_types"]}
            self.assertEqual(names["Q4_K"]["tensors"], 1)
            self.assertEqual(names["Q4_K"]["bytes"], 144)
            self.assertEqual(names["Q4_K"]["bpw"], 4.5)
            self.assertEqual(names["F32"]["bytes"], 16)
            self.assertEqual(result["total_tensor_bytes"], 160)
            self.assertEqual(result["quantization_label"], "Q4_K")
            self.assertEqual(
                result["tensors"][0]["shape"], [256]  # reversed file order display
            )
            self.assertLess(result["bytes_read"], 1024)

    def test_tokenizer_arrays_are_skipped_not_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokens = [f"token-{i}" for i in range(500)]
            path = build_gguf(
                pathlib.Path(tmp) / "tokens.gguf",
                metadata=[("tokenizer.ggml.tokens", 9, (8, tokens))],
            )
            before = path.stat().st_size
            result = gguf.inspect_gguf(path)
            self.assertEqual(path.stat().st_size, before)
            self.assertIn("tokenizer.ggml.tokens", result["metadata_keys"])
            self.assertNotIn("tokenizer.ggml.tokens", result["metadata"])
            self.assertEqual(result["metadata_types"]["tokenizer.ggml.tokens"], "array")
            self.assertLess(result["bytes_read"], 8192)

    def test_bad_magic_version_truncated_and_header_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_magic = build_gguf(pathlib.Path(tmp) / "bad.gguf", bad_magic=True)
            with self.assertRaisesRegex(gguf.GgufError, "magic"):
                gguf.inspect_gguf(bad_magic)
            bad_version = build_gguf(pathlib.Path(tmp) / "v1.gguf", version=1)
            with self.assertRaisesRegex(gguf.GgufError, "version"):
                gguf.inspect_gguf(bad_version)
            valid = build_gguf(pathlib.Path(tmp) / "valid.gguf")
            truncated = pathlib.Path(tmp) / "trunc.gguf"
            truncated.write_bytes(valid.read_bytes()[:12])
            with self.assertRaises(gguf.GgufError):
                gguf.inspect_gguf(truncated)
            with self.assertRaisesRegex(gguf.GgufError, "read limit"):
                gguf.inspect_gguf(valid, max_header_bytes=8)
            symlink = pathlib.Path(tmp) / "link.gguf"
            symlink.symlink_to(valid)
            with self.assertRaisesRegex(gguf.GgufError, "symbolic link"):
                gguf.inspect_gguf(symlink)

    def test_malformed_headers_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = {
                "dup_meta": build_gguf_bytes(
                    metadata=[("general.architecture", 8, "qwen4exp")]
                ),
                "dup_tensor": build_gguf_bytes(
                    tensors=[
                        ("same", [4], GGUF_GGML_F32),
                        ("same", [4], GGUF_GGML_F32),
                    ]
                ),
                "bad_align": build_gguf_bytes(alignment=3),
                "bad_block": build_gguf_bytes(
                    tensors=[("bad", [100], GGUF_GGML_Q4_K)]
                ),
                "bad_type": build_gguf_bytes(
                    tensors=[("bad", [4], 999)]
                ),
                "bad_offset": build_gguf_bytes(tensor_offset_override=1),
            }
            for label, raw in cases.items():
                path = pathlib.Path(tmp) / f"{label}.gguf"
                path.write_bytes(raw)
                with self.subTest(label=label):
                    with self.assertRaises(gguf.GgufError):
                        gguf.inspect_gguf(path)
            valid = build_gguf(pathlib.Path(tmp) / "valid.gguf")
            cut = pathlib.Path(tmp) / "cut.gguf"
            cut.write_bytes(valid.read_bytes()[:-1])
            with self.assertRaisesRegex(gguf.GgufError, "extent"):
                gguf.inspect_gguf(cut)

    def test_split_gguf_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for idx, name in enumerate(
                ["split-00001-of-00002.gguf", "split-00002-of-00002.gguf"]
            ):
                build_gguf(
                    root / name,
                    metadata=[
                        ("split.count", 4, 2),
                        ("split.no", 4, idx),
                        ("split.tensors.count", 4, 2),
                    ],
                    tensors=[(f"blk.{idx}.weight", [4], GGUF_GGML_F32)],
                )
            result = gguf.inspect_gguf(root / "split-00001-of-00002.gguf")
            self.assertEqual(result["split"]["count"], 2)
            self.assertTrue(result["split"]["complete"])
            self.assertEqual(result["n_tensors"], 2)
            self.assertEqual(len(result["shards"]), 2)
            self.assertTrue(result["shards_ok"])
            status = gguf.split_status(root / "split-00001-of-00002.gguf")
            self.assertTrue(status["actionable"])
            # Missing shard
            (root / "split-00002-of-00002.gguf").unlink()
            with self.assertRaisesRegex(gguf.GgufError, "missing split GGUF shard"):
                gguf.inspect_gguf(root / "split-00001-of-00002.gguf")
            status = gguf.split_status(root / "split-00001-of-00002.gguf")
            self.assertFalse(status["complete"])
            self.assertFalse(status["actionable"])
            self.assertIn("missing", status["note"])
            # Wrong filename pattern
            alone = build_gguf(
                root / "no-pattern.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 4, 1),
                ],
            )
            with self.assertRaisesRegex(gguf.GgufError, "does not match"):
                gguf.inspect_gguf(alone)
            # Tensor count mismatch with both shards present
            build_gguf(
                root / "split-00002-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 1),
                    ("split.tensors.count", 4, 5),
                ],
                tensors=[("blk.1.weight", [4], GGUF_GGML_F32)],
            )
            build_gguf(
                root / "split-00001-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 4, 5),
                ],
                tensors=[("blk.0.weight", [4], GGUF_GGML_F32)],
            )
            with self.assertRaisesRegex(gguf.GgufError, "tensor count mismatch"):
                gguf.inspect_gguf(root / "split-00001-of-00002.gguf")

    def test_split_singleton_metadata_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            good = build_gguf(
                root / "single-split.gguf",
                metadata=[
                    ("split.count", 4, 1),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 4, 1),
                ],
            )
            result = gguf.inspect_gguf(good)
            self.assertEqual(result["split"]["count"], 1)
            self.assertTrue(result["split"]["complete"])
            self.assertTrue(gguf.split_status(good)["complete"])
            bad_no = build_gguf(
                root / "single-bad-no.gguf",
                metadata=[
                    ("split.count", 4, 1),
                    ("split.no", 4, 7),
                    ("split.tensors.count", 4, 1),
                ],
            )
            with self.assertRaisesRegex(gguf.GgufError, "invalid split"):
                gguf.inspect_gguf(bad_no)
            status = gguf.split_status(bad_no)
            self.assertFalse(status["complete"])
            self.assertFalse(status["actionable"])
            bad_total = build_gguf(
                root / "single-bad-total.gguf",
                metadata=[
                    ("split.count", 4, 1),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 4, 99),
                ],
            )
            with self.assertRaisesRegex(gguf.GgufError, "invalid split"):
                gguf.inspect_gguf(bad_total)
            self.assertFalse(gguf.split_status(bad_total)["complete"])
            excessive_count = gguf.MAX_SHARDS + 1
            excessive = build_gguf(
                root / f"excess-00001-of-{excessive_count:05d}.gguf",
                metadata=[
                    ("split.count", 10, excessive_count),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 10, 1),
                ],
            )
            status = gguf.split_status(excessive)
            self.assertFalse(status["actionable"])
            self.assertFalse(status["complete"])
            with self.assertRaisesRegex(gguf.GgufError, "invalid GGUF split count"):
                gguf._split_paths(excessive, excessive_count, 0)

    def test_gguf_array_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = build_gguf(
                pathlib.Path(tmp) / "array-align.gguf",
                metadata=[("general.alignment", 9, (4, [3]))],
            )
            with self.assertRaisesRegex(gguf.GgufError, "alignment"):
                gguf.inspect_gguf(bad)

    def test_gguf_replacement_between_validation_and_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = build_gguf(root / "model.gguf", arch="qwen4exp")
            target = build_gguf(root / "target.gguf", arch="inkling2")
            self.assertEqual(path.stat().st_size, target.stat().st_size)
            original_lstat = pathlib.Path.lstat
            swapped = {"done": False}

            def swapping_lstat(self, *args, **kwargs):
                st = original_lstat(self, *args, **kwargs)
                if self == path and not swapped["done"]:
                    swapped["done"] = True
                    path.unlink()
                    path.symlink_to(target)
                return st

            with unittest.mock.patch.object(
                pathlib.Path, "lstat", swapping_lstat
            ):
                result = gguf.inspect_gguf(path)
            self.assertEqual(result["architecture"], "qwen4exp")

    def test_gguf_cache_symlink_loop_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = build_gguf(root / "model.gguf")
            loop_dir = root / "loopdir"
            loop_dir.symlink_to(loop_dir)
            result = gguf.gguf_identity_v1(
                [path], cache_dir=root / "loopdir" / "cache"
            )
            self.assertEqual(result["scheme"], "gguf-sha256-v1")
            self.assertFalse(result["regions"][0]["cached"])

    def test_split_conflicting_tensor_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build_gguf(
                root / "conf-00001-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 10, 2),
                ],
                tensors=[("blk.0.weight", [4], GGUF_GGML_F32)],
            )
            build_gguf(
                root / "conf-00002-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 1),
                    ("split.tensors.count", 10, 3),
                ],
                tensors=[("blk.1.weight", [4], GGUF_GGML_F32)],
            )
            with self.assertRaisesRegex(gguf.GgufError, "inconsistent split"):
                gguf.inspect_gguf(root / "conf-00001-of-00002.gguf")
            self.assertFalse(
                gguf.split_status(root / "conf-00001-of-00002.gguf")["complete"]
            )

    def test_gguf_identity_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = build_gguf(root / "model.gguf")
            cache = root / "cache"
            first = gguf.gguf_identity_v1([path], cache_dir=cache)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = hashlib.sha256(
                b"gguf-sha256-v1"
                + f":{path.stat().st_size}:".encode()
                + digest.encode("ascii")
            ).hexdigest()
            self.assertEqual(first["digest"], expected)
            self.assertEqual(first["scheme"], "gguf-sha256-v1")
            self.assertFalse(first["regions"][0]["cached"])
            second = gguf.gguf_identity_v1([path], cache_dir=cache)
            self.assertEqual(second["digest"], expected)
            self.assertTrue(second["regions"][0]["cached"])
            # Copy yields identical identity
            copy = root / "copy.gguf"
            copy.write_bytes(path.read_bytes())
            copied = gguf.gguf_identity_v1([copy], verify_full=True)
            self.assertEqual(copied["digest"], expected)
            self.assertFalse(copied["regions"][0]["cached"])
            # Permissions are owner-only
            self.assertEqual(cache.stat().st_mode & 0o777, 0o700)
            cache_files = list(cache.iterdir())
            self.assertEqual(len(cache_files), 1)
            self.assertEqual(cache_files[0].stat().st_mode & 0o777, 0o600)
            # Mutating file invalidates cache and changes identity
            path.write_bytes(build_gguf_bytes(arch="inkling2"))
            mutated = gguf.gguf_identity_v1([path], cache_dir=cache)
            self.assertNotEqual(mutated["digest"], expected)
            self.assertFalse(mutated["regions"][0]["cached"])
            # Corrupt the current cache entry; it is ignored and replaced.
            current_key = hashlib.sha256(
                gguf._file_stamp(path).encode("ascii")
            ).hexdigest()
            (cache / current_key).write_bytes(b"not-a-digest\n")
            again = gguf.gguf_identity_v1([path], cache_dir=cache)
            self.assertEqual(again["digest"], mutated["digest"])
            self.assertFalse(again["regions"][0]["cached"])
            # A symlinked cache directory is ignored without changing its target.
            target = root / "cache-target"
            target.mkdir(mode=0o755)
            target.chmod(0o755)
            link_cache = root / "cache-link"
            link_cache.symlink_to(target)
            uncached = gguf.gguf_identity_v1([path], cache_dir=link_cache)
            self.assertEqual(uncached["digest"], mutated["digest"])
            self.assertFalse(uncached["regions"][0]["cached"])
            self.assertEqual(list(target.iterdir()), [])
            self.assertEqual(target.stat().st_mode & 0o777, 0o755)


class SafetensorsTests(unittest.TestCase):
    def test_single_file_validation_and_dtypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "model.safetensors"
            payload_f16 = bytes(4)
            payload_f32 = bytes(8)
            path.write_bytes(
                make_safetensors_bytes(
                    {
                        "a": ("F16", [2], payload_f16),
                        "b": ("F32", [2], payload_f32),
                        "c": ("F8_E4M3", [2], bytes(2)),
                    },
                    metadata={"format": "pt"},
                )
            )
            infos = safetensors.validate_file(path)
            self.assertEqual(set(infos), {"a", "b", "c"})
            self.assertEqual(infos["a"][0], "F16")
            tensors, files = safetensors.inspect_snapshot(root, None)
            self.assertEqual(set(tensors), {"a", "b", "c"})
            self.assertEqual(files, [path])
            self.assertEqual(
                safetensors.sha256_file(path),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            data_off = 8 + struct.unpack("<Q", path.read_bytes()[:8])[0]
            raw = safetensors.read_tensor(
                path, infos["a"], data_off=data_off, offset=1
            )
            self.assertEqual(raw, bytes(3))

    def test_sharded_snapshot_and_index_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.safetensors").write_bytes(
                make_safetensors_bytes({"t1": ("F32", [1], bytes(4))})
            )
            (root / "b.safetensors").write_bytes(
                make_safetensors_bytes({"t2": ("F32", [1], bytes(4))})
            )
            index = root / "model.safetensors.index.json"
            index.write_text(
                json.dumps(
                    {"metadata": {}, "weight_map": {"t1": "a.safetensors", "t2": "b.safetensors"}}
                )
            )
            tensors, files = safetensors.inspect_snapshot(root, index)
            self.assertEqual(set(tensors), {"t1", "t2"})
            self.assertEqual(len(files), 2)
            # Unreferenced shard
            (root / "c.safetensors").write_bytes(
                make_safetensors_bytes({"t3": ("F32", [1], bytes(4))})
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "unreferenced"):
                safetensors.inspect_snapshot(root, index)
            (root / "c.safetensors").unlink()
            # Missing indexed shard
            (root / "b.safetensors").unlink()
            with self.assertRaisesRegex(safetensors.SafetensorsError, "missing"):
                safetensors.inspect_snapshot(root, index)
            # Path traversal shard name
            index.write_text(
                json.dumps({"weight_map": {"t1": "../a.safetensors"}})
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "escapes"):
                safetensors.inspect_snapshot(root, index)
            # Tensor absent from index
            (root / "a.safetensors").write_bytes(
                make_safetensors_bytes(
                    {"t1": ("F32", [1], bytes(4)), "extra": ("F32", [1], bytes(4))}
                )
            )
            index.write_text(
                json.dumps({"weight_map": {"t1": "a.safetensors"}})
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "absent from index"):
                safetensors.inspect_snapshot(root, index)

    def test_header_errors_duplicate_overlap_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Duplicate JSON key
            dup = root / "dup.safetensors"
            header = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
            dup.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "duplicate JSON key"):
                safetensors.validate_file(dup)
            # Overlap
            overlap = root / "overlap.safetensors"
            header = json.dumps(
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
                }
            ).encode()
            overlap.write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "overlapping"):
                safetensors.validate_file(overlap)
            # Wrong length
            badlen = root / "badlen.safetensors"
            header = json.dumps(
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 3]}}
            ).encode()
            badlen.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "length"):
                safetensors.validate_file(badlen)
            # Beyond file
            beyond = root / "beyond.safetensors"
            header = json.dumps(
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
            ).encode()
            beyond.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "beyond file"):
                safetensors.validate_file(beyond)
            # Bad dtype / bool shape
            baddtype = root / "dtype.safetensors"
            header = json.dumps(
                {"a": {"dtype": "F4", "shape": [1], "data_offsets": [0, 4]}}
            ).encode()
            baddtype.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "unknown dtype"):
                safetensors.validate_file(baddtype)
            boolshape = root / "boolshape.safetensors"
            header = json.dumps(
                {"a": {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}}
            ).encode()
            boolshape.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "bad shape"):
                safetensors.validate_file(boolshape)
            # Oversized header length
            huge = root / "huge.safetensors"
            huge.write_bytes(struct.pack("<Q", 10**12))
            with self.assertRaisesRegex(safetensors.SafetensorsError, "header length"):
                safetensors.validate_file(huge)
            # Header budget
            with self.assertRaisesRegex(safetensors.SafetensorsError, "exceeds limit"):
                safetensors.validate_file(overlap, max_header_bytes=8)

    def test_metadata_dtype_types_zero_byte_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            valid = root / "metadata.safetensors"
            valid.write_bytes(
                make_safetensors_bytes(
                    {"a": ("F32", [1], bytes(4))},
                    metadata={"producer": "test", "version": "1"},
                )
            )
            self.assertIn("a", safetensors.validate_file(valid))
            bad_meta = root / "bad-meta.safetensors"
            bad_meta.write_bytes(
                make_safetensors_bytes(
                    {"a": ("F32", [1], bytes(4))}, metadata={"producer": 42}
                )
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "__metadata__"):
                safetensors.validate_file(bad_meta)
            nested_meta = root / "nested-meta.safetensors"
            nested_meta.write_bytes(
                make_safetensors_bytes(
                    {"a": ("F32", [1], bytes(4))},
                    metadata={"producer": {"nested": True}},
                )
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "__metadata__"):
                safetensors.validate_file(nested_meta)
            for label, bad in (("list", []), ("dict", {})):
                path = root / f"bad-dtype-{label}.safetensors"
                header = json.dumps(
                    {"a": {"dtype": bad, "shape": [1], "data_offsets": [0, 4]}}
                ).encode()
                path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
                with self.assertRaisesRegex(
                    safetensors.SafetensorsError, "unknown dtype"
                ):
                    safetensors.validate_file(path)
                with self.assertRaisesRegex(
                    safetensors.SafetensorsError, "unknown dtype"
                ):
                    safetensors.dtype_size(bad)
            empty_alone = root / "empty-alone.safetensors"
            empty_alone.write_bytes(
                make_safetensors_bytes({"zero": ("F32", [0], b"")})
            )
            self.assertEqual(
                set(safetensors.validate_file(empty_alone)), {"zero"}
            )
            orders = (
                {"zero": ("F32", [0], b""), "full": ("F32", [1], bytes(4))},
                {"full": ("F32", [1], bytes(4)), "zero": ("F32", [0], b"")},
            )
            for index, tensors in enumerate(orders):
                path = root / f"zero-beside-full-{index}.safetensors"
                path.write_bytes(make_safetensors_bytes(tensors))
                self.assertEqual(
                    set(safetensors.validate_file(path)), {"zero", "full"}
                )

            def raw_file(name: str, header: dict, payload_len: int):
                path = root / name
                header_bytes = json.dumps(header).encode()
                path.write_bytes(
                    struct.pack("<Q", len(header_bytes))
                    + header_bytes
                    + bytes(payload_len)
                )
                return path

            leading = raw_file(
                "leading.safetensors",
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}},
                8,
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "gap"):
                safetensors.validate_file(leading)
            internal = raw_file(
                "internal.safetensors",
                {
                    "a": {
                        "dtype": "F32",
                        "shape": [1],
                        "data_offsets": [0, 4],
                    },
                    "b": {
                        "dtype": "F32",
                        "shape": [1],
                        "data_offsets": [6, 10],
                    },
                },
                10,
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "gap"):
                safetensors.validate_file(internal)
            trailing = raw_file(
                "trailing.safetensors",
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
                6,
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "do not cover"):
                safetensors.validate_file(trailing)

    def test_index_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            root.mkdir()
            index = root / "model.safetensors.index.json"
            valid = json.dumps({"weight_map": {"t1": "a.safetensors"}})
            index.write_text(valid)
            self.assertEqual(
                safetensors.load_json_file(index, max_bytes=len(valid))["weight_map"],
                {"t1": "a.safetensors"},
            )
            with self.assertRaisesRegex(safetensors.SafetensorsError, "limit"):
                safetensors.load_json_file(index, max_bytes=len(valid) - 1)
            (root / "a.safetensors").write_bytes(
                make_safetensors_bytes({"t1": ("F32", [1], bytes(4))})
            )
            index.write_bytes(b"")
            with index.open("wb") as stream:
                stream.seek(safetensors.MAX_INDEX_BYTES)
                stream.write(b" ")
            with self.assertRaisesRegex(safetensors.SafetensorsError, "limit"):
                safetensors.inspect_snapshot(root, index)
            index.write_text(valid)
            tensors, files = safetensors.inspect_snapshot(root, index)
            self.assertEqual(set(tensors), {"t1"})
            self.assertEqual(len(files), 1)

    def test_unreadable_file_and_shard_return_json_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "model.safetensors"
            path.write_bytes(
                make_safetensors_bytes({"t": ("F32", [1], bytes(4))})
            )
            real_io_open = io.open
            real_os_open = os.open
            target = path.resolve()

            def fake_io_open(file, *args, **kwargs):
                try:
                    if pathlib.Path(file).resolve() == target:
                        raise PermissionError(13, "Permission denied", str(file))
                except (TypeError, ValueError):
                    pass
                return real_io_open(file, *args, **kwargs)

            def fake_os_open(open_path, flags, mode=None, *, dir_fd=None):
                if dir_fd is not None and open_path == target.name:
                    raise PermissionError(13, "Permission denied", open_path)
                if mode is None:
                    return real_os_open(open_path, flags, dir_fd=dir_fd)
                return real_os_open(open_path, flags, mode, dir_fd=dir_fd)

            with unittest.mock.patch("io.open", fake_io_open), unittest.mock.patch.object(
                os, "open", fake_os_open
            ):
                with self.assertRaises(safetensors.SafetensorsError):
                    safetensors.read_header(path)
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(
                    stdout
                ), contextlib.redirect_stderr(stderr):
                    code = inspect_artifact.main(["inspect", str(path)])
                self.assertEqual(code, 1)
                report = json.loads(stdout.getvalue())
                self.assertFalse(report["ok"])
                self.assertIn("Permission denied", report["error"])
                self.assertEqual(stderr.getvalue(), "")

            snap = root / "snap"
            snap.mkdir()
            shard = snap / "a.safetensors"
            shard.write_bytes(
                make_safetensors_bytes({"t": ("F32", [1], bytes(4))})
            )
            index = snap / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"t": "a.safetensors"}}))
            shard_target = shard.resolve()

            def fake_shard_io_open(file, *args, **kwargs):
                try:
                    if pathlib.Path(file).resolve() == shard_target:
                        raise PermissionError(13, "Permission denied", str(file))
                except (TypeError, ValueError):
                    pass
                return real_io_open(file, *args, **kwargs)

            def fake_shard_os_open(open_path, flags, mode=None, *, dir_fd=None):
                if dir_fd is not None and open_path == "a.safetensors":
                    raise PermissionError(13, "Permission denied", open_path)
                if mode is None:
                    return real_os_open(open_path, flags, dir_fd=dir_fd)
                return real_os_open(open_path, flags, mode, dir_fd=dir_fd)

            with unittest.mock.patch(
                "io.open", fake_shard_io_open
            ), unittest.mock.patch.object(os, "open", fake_shard_os_open):
                with self.assertRaises(safetensors.SafetensorsError):
                    safetensors.inspect_snapshot(snap, index)
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(
                    stdout
                ), contextlib.redirect_stderr(stderr):
                    code = inspect_artifact.main(["inspect", str(snap)])
                self.assertEqual(code, 1)
                report = json.loads(stdout.getvalue())
                self.assertFalse(report["ok"])
                self.assertIn("Permission denied", report["error"])
                self.assertEqual(stderr.getvalue(), "")

    def test_symlink_loop_paths_return_safetensors_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            loop = root / "loop.safetensors"
            loop.symlink_to(loop)
            with self.assertRaisesRegex(
                safetensors.SafetensorsError, "symbolic link|cannot be resolved"
            ):
                safetensors.validate_file(loop)
            cwd = pathlib.Path.cwd()
            os.chdir(root)
            try:
                with self.assertRaisesRegex(
                    safetensors.SafetensorsError, "symbolic link|cannot be resolved"
                ):
                    safetensors.validate_file(pathlib.Path("loop.safetensors"))
            finally:
                os.chdir(cwd)
            for arg, cwd_arg in ((str(loop), None), ("loop.safetensors", str(root))):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "inspect-artifact.py"),
                        "inspect",
                        arg,
                    ],
                    capture_output=True,
                    text=True,
                    cwd=cwd_arg,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertNotIn("Traceback", proc.stderr)
                report = json.loads(proc.stdout)
                self.assertFalse(report["ok"])

    def test_unbounded_shape_size_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "huge-shape.safetensors"
            header = json.dumps(
                {
                    "t": {
                        "dtype": "F32",
                        "shape": [2] * 15000,
                        "data_offsets": [0, 0],
                    }
                }
            ).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header)
            with self.assertRaisesRegex(
                safetensors.SafetensorsError, "exceeds file payload"
            ):
                safetensors.validate_file(path)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn("Traceback", proc.stderr)
            report = json.loads(proc.stdout)
            self.assertFalse(report["ok"])
            self.assertIn("exceeds file payload", report["error"])

    def test_symlink_and_snapshot_shape_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            root.mkdir()
            real = pathlib.Path(tmp) / "real.safetensors"
            real.write_bytes(make_safetensors_bytes({"a": ("F32", [1], bytes(4))}))
            link = root / "a.safetensors"
            link.symlink_to(real)
            with self.assertRaisesRegex(safetensors.SafetensorsError, "symbolic link"):
                safetensors.inspect_snapshot(root, None)
            link.unlink()
            # Two files without index
            (root / "a.safetensors").write_bytes(real.read_bytes())
            (root / "b.safetensors").write_bytes(real.read_bytes())
            with self.assertRaisesRegex(safetensors.SafetensorsError, "exactly one"):
                safetensors.inspect_snapshot(root, None)
            (root / "b.safetensors").unlink()
            # Symlink index
            index = root / "model.safetensors.index.json"
            index_target = pathlib.Path(tmp) / "index.json"
            index_target.write_text(json.dumps({"weight_map": {"a": "a.safetensors"}}))
            index.symlink_to(index_target)
            with self.assertRaisesRegex(safetensors.SafetensorsError, "symbolic link"):
                safetensors.inspect_snapshot(root, index)


class InspectCliAndScannerTests(unittest.TestCase):
    def test_inspect_cli_gguf_match_advisory_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = build_gguf(
                root / "Qwen4-35B-A3B-UD-Q4_K_XL-test.gguf",
                arch="qwen4exp",
                tensors=[
                    ("blk.0.weight", [256], GGUF_GGML_Q4_K),
                    ("blk.1.weight", [32], GGUF_GGML_Q4_0),
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(path),
                    "--identity",
                    "--match",
                    "--quant",
                    "UD-Q4_K_XL",
                    "--cache-dir",
                    str(root / "cache"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["format"], "gguf")
            self.assertEqual(report["architecture"], "qwen4exp")
            self.assertEqual(report["identity"]["scheme"], "gguf-sha256-v1")
            self.assertEqual(report["match"]["card_id"], "qwen4-35b-a3b")
            advisory = report["quant_advisory"]
            self.assertEqual(advisory["profile"], "qwen4exp")
            self.assertTrue(any(c["from"] == "Q4_K" and c["to"] == "Q8_0" for c in advisory["conversions"]))
            self.assertTrue(any("1.889x" in warning for warning in advisory["warnings"]))
            # Invalid GGUF -> exit 1 + JSON error
            bad = root / "bad.gguf"
            bad.write_bytes(b"NGUF" + bytes(32))
            bad_proc = subprocess.run(
                [sys.executable, str(SCRIPTS / "inspect-artifact.py"), "inspect", str(bad)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_proc.returncode, 1)
            self.assertFalse(json.loads(bad_proc.stdout)["ok"])

    def test_inspect_cli_safetensors_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "model.safetensors"
            path.write_bytes(make_safetensors_bytes({"t": ("F32", [2], bytes(8))}))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(path),
                    "--identity",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["format"], "safetensors")
            self.assertEqual(report["tensor_count"], 1)
            self.assertTrue(report["shards_ok"])
            self.assertEqual(
                report["sha256"], [hashlib.sha256(path.read_bytes()).hexdigest()]
            )

    def test_scanner_pairs_companions_and_reports_incomplete_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "models"
            root.mkdir()
            for idx in (0, 1):
                build_gguf(
                    root / f"main-0000{idx + 1}-of-00002.gguf",
                    metadata=[
                        ("split.count", 4, 2),
                        ("split.no", 4, idx),
                        ("split.tensors.count", 4, 2),
                    ],
                    tensors=[(f"blk.{idx}.weight", [4], GGUF_GGML_F32)],
                )
            build_gguf(root / "mmproj-main-BF16.gguf", tensors=[("mm", [4], GGUF_GGML_F32)])
            build_gguf(root / "dspark-main-Q8_0.gguf", tensors=[("d", [4], GGUF_GGML_F32)])
            build_gguf(
                root / "Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf",
                tensors=[("blk.0.weight", [4], GGUF_GGML_F32)],
            )
            build_gguf(root / "mtp-main-Q8_0.gguf", tensors=[("m", [4], GGUF_GGML_F32)])
            build_gguf(
                root / "broken-00001-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 0),
                    ("split.tensors.count", 4, 1),
                ],
            )
            deep = root / "a" / "b" / "c" / "d" / "e"
            deep.mkdir(parents=True)
            build_gguf(deep / "ignored.gguf")
            link = root / "link.gguf"
            link.symlink_to(root / "main-00001-of-00002.gguf")
            report = model_scanner.scan_models([root], max_depth=4)
            self.assertEqual(report["schema"], "strixd.model-scan.v1")
            self.assertEqual(report["scan_roots"], [str(root.resolve())])
            models = {entry["filename"]: entry for entry in report["models"]}
            self.assertIn("main-00001-of-00002.gguf", models)
            self.assertNotIn("main-00002-of-00002.gguf", models)
            self.assertNotIn("ignored.gguf", models)
            self.assertNotIn("link.gguf", models)
            self.assertNotIn("mtp-main-Q8_0.gguf", models)
            # Built-in MTP trunks remain main models; mtp-* sidecars are drafts.
            self.assertIn("Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf", models)
            main = models["main-00001-of-00002.gguf"]
            self.assertTrue(main["actionable"])
            self.assertEqual(
                main["companions"]["mmproj"],
                ["mmproj-main-BF16.gguf"],
            )
            self.assertEqual(
                main["companions"]["drafts"],
                ["dspark-main-Q8_0.gguf", "mtp-main-Q8_0.gguf"],
            )
            broken = models["broken-00001-of-00002.gguf"]
            self.assertFalse(broken["actionable"])
            self.assertEqual(broken["reason_code"], "incomplete_split")
            self.assertIn("missing", broken["note"])
            self.assertEqual(len(report["companions"]["mmproj_files"]), 1)
            self.assertEqual(len(report["companions"]["draft_files"]), 2)

    def test_scanner_reports_orphan_later_split_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "models"
            root.mkdir()
            build_gguf(
                root / "orphan-00002-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 1),
                    ("split.tensors.count", 4, 2),
                ],
                tensors=[("blk.1.weight", [4], GGUF_GGML_F32)],
            )
            report = model_scanner.scan_models([root])
            models = {entry["filename"]: entry for entry in report["models"]}
            self.assertIn("orphan-00002-of-00002.gguf", models)
            entry = models["orphan-00002-of-00002.gguf"]
            self.assertFalse(entry["actionable"])
            self.assertEqual(entry["reason_code"], "incomplete_split")
            self.assertIn("orphan-00001-of-00002.gguf", entry["note"])

    def test_inspect_cli_safetensors_header_limit_and_filename_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "model.safetensors"
            path.write_bytes(
                make_safetensors_bytes({"t": ("F32", [2], bytes(8))})
            )
            limited = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(path),
                    "--max-header-bytes",
                    "8",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(limited.returncode, 1, limited.stderr)
            report = json.loads(limited.stdout)
            self.assertFalse(report["ok"])
            self.assertIn("exceeds limit 8", report["error"])
            matched = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(path),
                    "--match",
                    "--filename",
                    "Qwen4-35B-A3B.safetensors",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(matched.returncode, 0, matched.stderr)
            self.assertEqual(
                json.loads(matched.stdout)["match"]["card_id"], "qwen4-35b-a3b"
            )
            snap = root / "snap"
            snap.mkdir()
            (snap / "a.safetensors").write_bytes(
                make_safetensors_bytes({"t": ("F32", [2], bytes(8))})
            )
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"t": "a.safetensors"}})
            )
            limited_snap = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(snap),
                    "--max-header-bytes",
                    "8",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(limited_snap.returncode, 1, limited_snap.stderr)
            report = json.loads(limited_snap.stdout)
            self.assertFalse(report["ok"])
            self.assertIn("exceeds limit 8", report["error"])
            matched_snap = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "inspect-artifact.py"),
                    "inspect",
                    str(snap),
                    "--match",
                    "--filename",
                    "Qwen4-35B-A3B.safetensors",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(matched_snap.returncode, 0, matched_snap.stderr)
            self.assertEqual(
                json.loads(matched_snap.stdout)["match"]["card_id"],
                "qwen4-35b-a3b",
            )

    def test_scanner_records_walk_errors_and_case_sensitive_split_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "models"
            root.mkdir()
            blocked = base / "blocked"
            blocked.mkdir()
            build_gguf(root / "ok.gguf")
            for name in (
                "Model-00001-of-00002.gguf",
                "Model-00002-of-00002.gguf",
            ):
                no = int(name.split("-")[1])
                build_gguf(
                    root / name,
                    metadata=[
                        ("split.count", 4, 2),
                        ("split.no", 4, no - 1),
                        ("split.tensors.count", 4, 2),
                    ],
                    tensors=[(f"blk.{no}.weight", [4], GGUF_GGML_F32)],
                )
            build_gguf(
                root / "model-00002-of-00002.gguf",
                metadata=[
                    ("split.count", 4, 2),
                    ("split.no", 4, 1),
                    ("split.tensors.count", 4, 2),
                ],
                tensors=[("blk.1.weight", [4], GGUF_GGML_F32)],
            )
            real_walk = os.walk

            def fake_walk(top, topdown=True, onerror=None, followlinks=False):
                if onerror is not None and pathlib.Path(top) == blocked:
                    onerror(PermissionError(13, "Permission denied", str(blocked)))
                    return iter(())
                if onerror is not None and pathlib.Path(top) == root:
                    onerror(
                        PermissionError(
                            13, "Permission denied", str(root / "unreadable")
                        )
                    )
                return real_walk(top, topdown=topdown, followlinks=followlinks)

            with unittest.mock.patch.object(model_scanner.os, "walk", fake_walk):
                report = model_scanner.scan_models([root, blocked])
            models = {entry["filename"]: entry for entry in report["models"]}
            self.assertIn("ok.gguf", models)
            self.assertIn("Model-00001-of-00002.gguf", models)
            self.assertNotIn("Model-00002-of-00002.gguf", models)
            self.assertIn("model-00002-of-00002.gguf", models)
            orphan = models["model-00002-of-00002.gguf"]
            self.assertFalse(orphan["actionable"])
            self.assertEqual(orphan["reason_code"], "incomplete_split")
            self.assertIn("model-00001-of-00002.gguf", orphan["note"])
            self.assertGreaterEqual(len(report["errors"]), 2)

    def test_inspect_cli_encodes_non_finite_gguf_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cases = (
                ("finite", 1.5, 1.5),
                ("nan", float("nan"), {"non_finite": "nan"}),
                ("inf", float("inf"), {"non_finite": "infinity"}),
            )
            for label, value, expected in cases:
                path = build_gguf(
                    root / f"{label}.gguf", metadata=[("score", 6, value)]
                )
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "inspect-artifact.py"),
                        "inspect",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

                def reject_constant(token):
                    raise ValueError(f"invalid JSON constant {token}")

                report = json.loads(
                    proc.stdout, parse_constant=reject_constant
                )
                self.assertTrue(report["ok"])
                self.assertEqual(report["metadata"]["score"], expected)

    def test_inspect_cli_dtype_type_errors_return_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for label, bad in (("list", []), ("dict", {})):
                path = root / f"dtype-{label}.safetensors"
                header = json.dumps(
                    {"a": {"dtype": bad, "shape": [1], "data_offsets": [0, 4]}}
                ).encode()
                path.write_bytes(
                    struct.pack("<Q", len(header)) + header + bytes(4)
                )
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "inspect-artifact.py"),
                        "inspect",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertNotIn("Traceback", proc.stderr)
                report = json.loads(proc.stdout)
                self.assertFalse(report["ok"])
                self.assertIn("unknown dtype", report["error"])


if __name__ == "__main__":
    unittest.main()
