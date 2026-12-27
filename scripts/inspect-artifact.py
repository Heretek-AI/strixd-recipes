#!/usr/bin/env python3
"""Inspect a local GGUF / safetensors artifact or snapshot.

Wraps the portable MBufo-adapted validators:
- scripts/safetensors.py (stdlib offset/overlap/shard/index + sha256)
- scripts/gguf.py (bounded-header metadata/tensor/type/bpw inventory,
  strict split validation, gguf-sha256-v1 full-content identity)
- scripts/catalog_lib.py (capability card matching + quant advisories)

Outputs JSON on stdout; exits 0 for a valid artifact, 1 for invalid/unreadable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog_lib  # noqa: E402
import gguf  # noqa: E402
import model_scanner  # noqa: E402
import safetensors  # noqa: E402


def _catalog_root(args) -> pathlib.Path:
    if args.catalog_root:
        return pathlib.Path(args.catalog_root).resolve()
    return SCRIPT_DIR.parent


def _safetensors_report(
    path: pathlib.Path, compute_hash: bool, max_header_bytes: int
) -> dict:
    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if not index_path.exists():
            index_path = None
        tensors, files = safetensors.inspect_snapshot(
            path, index_path, max_header_bytes=max_header_bytes
        )
        mode = "snapshot"
    else:
        infos = safetensors.validate_file(path, max_header_bytes=max_header_bytes)
        tensors = {name: (path.name, info) for name, info in sorted(infos.items())}
        files = [path]
        mode = "file"
    dtype_counts: dict[str, int] = {}
    encoded_bytes = 0
    tensor_entries = []
    shards = []
    for name in sorted(tensors):
        shard, (dtype, shape, offsets) = tensors[name]
        byte_count = offsets[1] - offsets[0]
        encoded_bytes += byte_count
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        tensor_entries.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(shape),
                "shard": shard,
                "data_offsets": list(offsets),
                "bytes": byte_count,
            }
        )
    for file_path in files:
        entry = {
            "path": file_path.name if mode == "snapshot" else str(file_path),
            "size": file_path.stat().st_size,
        }
        if compute_hash:
            entry["sha256"] = safetensors.sha256_file(file_path)
        shards.append(entry)
    return {
        "format": "safetensors",
        "ok": True,
        "mode": mode,
        "path": str(path),
        "tensor_count": len(tensors),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "encoded_tensor_bytes": encoded_bytes,
        "shards_ok": True,
        "shards": shards,
        "sha256": [entry["sha256"] for entry in shards if "sha256" in entry],
        "tensors": tensor_entries,
    }


def _attach_match_and_advisory(
    report: dict,
    catalog_root: pathlib.Path,
    *,
    repo: str | None,
    filename: str | None,
) -> None:
    cards_doc = catalog_lib.load_json(catalog_root / "catalog" / "model-cards.json")
    profiles_doc = catalog_lib.load_json(catalog_root / "catalog" / "quant-profiles.json")
    cards = cards_doc.get("cards", [])
    profiles = {
        profile["id"]: profile
        for profile in profiles_doc.get("profiles", [])
        if isinstance(profile, dict) and isinstance(profile.get("id"), str)
    }
    match = catalog_lib.classify_card(
        cards,
        repo=repo,
        gguf_arch=report.get("architecture"),
        filename=filename,
    )
    report["match"] = match
    if match is None:
        return
    card = next((item for item in cards if item.get("id") == match["card_id"]), None)
    if card is None:
        return
    observed_types = [entry["type"] for entry in report.get("tensor_types", [])]
    observed_tensors = [
        {
            "name": tensor.get("name"),
            "type": tensor.get("type_name"),
            "ne": tensor.get("ne"),
        }
        for tensor in report.get("tensors", [])
        if isinstance(tensor, dict)
    ]
    report["quant_advisory"] = catalog_lib.quant_advisory(
        card,
        profiles,
        quant_label=report.get("_quant_label_arg"),
        observed_types=observed_types if report.get("format") == "gguf" else None,
        observed_tensors=observed_tensors if report.get("format") == "gguf" else None,
    )


def _error_report(fmt: str, path: pathlib.Path, exc: Exception) -> dict:
    return {
        "format": fmt,
        "ok": False,
        "path": str(path),
        "error": str(exc),
    }


def _attach_cli_match(report: dict, args, filename: str) -> dict:
    report["_quant_label_arg"] = args.quant
    if args.match:
        _attach_match_and_advisory(
            report,
            _catalog_root(args),
            repo=args.repo,
            filename=filename,
        )
    report.pop("_quant_label_arg", None)
    return report


def _inspect_safetensors(path: pathlib.Path, args) -> dict:
    try:
        report = _safetensors_report(
            path, args.hash or args.identity, args.max_header_bytes
        )
    except (safetensors.SafetensorsError, OSError) as exc:
        return _error_report("safetensors", path, exc)
    return _attach_cli_match(report, args, args.filename or path.name)


def _inspect_gguf(path: pathlib.Path, args) -> dict:
    try:
        report = gguf.inspect_gguf(
            path,
            max_header_bytes=args.max_header_bytes,
            verify_identity=args.identity or args.hash or args.verify_full,
            verify_full=args.verify_full,
            cache_dir=args.cache_dir,
        )
    except gguf.GgufError as exc:
        return _error_report("gguf", path, exc)
    return _attach_cli_match(report, args, args.filename or path.name)


def inspect_path(path: pathlib.Path, args) -> dict:
    if path.is_dir():
        return _inspect_safetensors(path, args)
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return _inspect_gguf(path, args)
    if suffix == ".safetensors" or path.name.endswith(".safetensors"):
        return _inspect_safetensors(path, args)
    return {
        "format": "unknown",
        "ok": False,
        "path": str(path),
        "error": "unsupported artifact extension (expected .gguf, .safetensors, or snapshot directory)",
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="inspect one artifact or snapshot")
    inspect_parser.add_argument("path")
    inspect_parser.add_argument(
        "--max-header-bytes", type=int, default=gguf.DEFAULT_MAX_HEADER_BYTES
    )
    inspect_parser.add_argument(
        "--identity",
        action="store_true",
        help="compute full-content gguf-sha256-v1 identity for GGUF (or sha256 for safetensors with --hash)",
    )
    inspect_parser.add_argument("--verify-full", action="store_true")
    inspect_parser.add_argument("--cache-dir")
    inspect_parser.add_argument(
        "--hash",
        action="store_true",
        help="hash safetensors files with SHA-256",
    )
    inspect_parser.add_argument("--match", action="store_true", help="classify against catalog cards")
    inspect_parser.add_argument("--quant", help="quant label for advisory (e.g. UD-Q4_K_XL)")
    inspect_parser.add_argument("--repo", help="Hugging Face repo id for exact repo matching")
    inspect_parser.add_argument("--filename", help="filename override for pattern matching")
    inspect_parser.add_argument("--catalog-root")

    scan_parser = sub.add_parser("scan", help="scan model roots for GGUFs and companions")
    scan_parser.add_argument("root", nargs="?")
    scan_parser.add_argument(
        "--models-dir", action="append", default=[], help="extra scan root (repeatable)"
    )
    scan_parser.add_argument("--max-depth", type=int, default=4)
    scan_parser.add_argument("--catalog-root")
    scan_parser.add_argument("--match", action="store_true")
    return parser


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            label = "nan"
        elif value > 0:
            label = "infinity"
        else:
            label = "-infinity"
        return {"non_finite": label}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _print_report(report: dict, fallback_format: str, fallback_path) -> int:
    try:
        print(
            json.dumps(
                _json_safe(report), indent=2, sort_keys=True, allow_nan=False
            )
        )
        return 0 if report.get("ok") else 1
    except (TypeError, ValueError) as exc:
        error = {
            "format": fallback_format,
            "ok": False,
            "path": str(fallback_path),
            "error": f"cannot serialize report: {exc}",
        }
        print(json.dumps(error, indent=2, sort_keys=True, allow_nan=False))
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        report = inspect_path(pathlib.Path(args.path), args)
        return _print_report(report, "inspect", args.path)
    if args.command == "scan":
        roots = list(args.models_dir)
        if args.root:
            roots.append(args.root)
        if not roots:
            roots = [os.environ.get("STRIXD_MODELS_DIR") or "models"]
        catalog_root = pathlib.Path(args.catalog_root).resolve() if args.catalog_root else SCRIPT_DIR.parent
        cards = None
        if args.match:
            cards_doc = catalog_lib.load_json(catalog_root / "catalog" / "model-cards.json")
            cards = cards_doc.get("cards", [])
        report = model_scanner.scan_models(
            roots,
            max_depth=args.max_depth,
            cards=cards,
        )
        try:
            print(
                json.dumps(
                    _json_safe(report),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as exc:
            error = {
                "schema": model_scanner.SCAN_SCHEMA,
                "error": f"cannot serialize report: {exc}",
                "errors": report.get("errors", []) + [f"serialization failed: {exc}"],
            }
            print(json.dumps(error, indent=2, sort_keys=True, allow_nan=False))
            return 1
        return 0 if not report.get("errors") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
