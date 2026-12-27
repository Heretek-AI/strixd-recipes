"""Local model directory scanner with companion pairing (stdlib-only).

Adapted in shape (not code) from MBufo's admin catalog scanner
(dardeaw/MBufo@235c2736e5a3eb2a1a9e14245f09733e7db81d3b, MIT License,
Copyright (c) 2026 Gufo contributors; see THIRD_PARTY_NOTICES.md):
auto/configured roots, bounded recursive GGUF discovery, mmproj/MTP/DFlash2/
DSpark companion pairing, explicit ``scan_roots`` in the response, and
honest ``actionable: false`` rows with concrete reason codes/notes (no
hard-coded "runtime only" tooltip rationale).
"""

from __future__ import annotations

import os
import pathlib
import re

import catalog_lib
import gguf

SCAN_SCHEMA = "strixd.model-scan.v1"
SPLIT_SHARD_RE = re.compile(
    r"^(?P<prefix>.*)-(?P<index>\d+)-of-(?P<count>\d+)\.gguf$", re.IGNORECASE
)
MMPROJ_TOKENS = ("mmproj", "vision projector", "vision-projector")
DRAFT_DIR_NAMES = {"draft", "drafts", "mtp"}


def _classify_role(path: pathlib.Path) -> str:
    lowered = path.name.lower()
    parent = path.parent.name.lower()
    if any(token in lowered for token in MMPROJ_TOKENS):
        return "mmproj"
    # Match MBufo's role classifier: MTP sidecars live in mtp/ or use an
    # mtp- prefix / -mtp- infix, so built-in MTP trunk files such as
    # *Q4_K_M_MTP_Q8_0*.gguf stay main models.
    if (
        parent in DRAFT_DIR_NAMES
        or lowered.startswith("mtp-")
        or "-mtp-" in lowered
        or "draft" in lowered
        or any(token in lowered for token in ("dflash", "dspark", "dfly"))
    ):
        return "draft"
    return "main"


def _walk_error_callback(errors: list[str]):
    def record(error: OSError) -> None:
        errors.append(f"scan directory error: {error}")

    return record


def _scan_root(root: pathlib.Path, max_depth: int, errors: list[str]):
    files = []
    root = root.resolve()
    if not root.is_dir():
        errors.append(f"scan root is not a directory: {root}")
        return files
    for dirpath, dirnames, filenames in os.walk(
        root, followlinks=False, onerror=_walk_error_callback(errors)
    ):
        current = pathlib.Path(dirpath)
        rel = current.relative_to(root)
        depth = 0 if rel == pathlib.Path(".") else len(rel.parts)
        # Depth counts directories below the root; max_depth=4 allows
        # files up to four subdirectories deep.
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(
                name for name in dirnames if not (current / name).is_symlink()
            )
        files.extend(_scan_files(current, filenames, depth, max_depth))
    return sorted(files)


def _scan_files(
    current: pathlib.Path, filenames, depth: int, max_depth: int
) -> list[pathlib.Path]:
    if depth > max_depth:
        return []
    found = []
    for filename in sorted(filenames):
        if not filename.lower().endswith(".gguf"):
            continue
        path = current / filename
        if path.is_symlink() or not path.is_file():
            continue
        found.append(path)
    return found


def _new_entry(path: pathlib.Path, role: str, shard_index: int, shard_count: int) -> dict:
    return {
        "path": str(path),
        "filename": path.name,
        "role": role,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "arch": None,
        "quantization_label": None,
        "n_tensors": None,
        "companions": {"mmproj": [], "drafts": []},
        "actionable": True,
        "reason_code": None,
        "note": None,
    }


def _split_note(split: dict) -> str:
    note = split.get("note") or "incomplete split GGUF"
    missing = split.get("missing")
    if isinstance(missing, list) and missing:
        return f"{note}: {', '.join(str(name) for name in missing)}"
    return note


def _inspect_main_entry(entry: dict, path: pathlib.Path, split, cards) -> None:
    try:
        parsed = gguf.inspect_gguf(path)
    except gguf.GgufError as exc:
        is_split_incomplete = bool(
            split and split.get("split") and not split.get("complete")
        )
        entry.update(
            actionable=False,
            reason_code="incomplete_split" if is_split_incomplete else "invalid_gguf",
            note=_split_note(split) if is_split_incomplete else str(exc),
        )
        return
    entry["arch"] = parsed.get("architecture")
    entry["quantization_label"] = parsed.get("quantization_label")
    entry["n_tensors"] = parsed.get("n_tensors")
    if cards:
        match_info = catalog_lib.classify_card(
            cards,
            gguf_arch=parsed.get("architecture"),
            filename=path.name,
        )
        if match_info:
            entry["card_id"] = match_info["card_id"]
            entry["default_subdir"] = match_info["default_subdir"]
    if split and split.get("split") and not split.get("complete"):
        entry.update(
            actionable=False,
            reason_code="incomplete_split",
            note=_split_note(split),
        )
    elif split and split.get("note") and not split.get("complete"):
        entry.update(
            actionable=False,
            reason_code="invalid_split",
            note=split["note"],
        )


def _inspect_companion_entry(entry: dict, path: pathlib.Path, role: str) -> None:
    entry["actionable"] = False
    entry["reason_code"] = f"companion_{role}"
    entry["note"] = (
        "companion artifact: attach it to a main model recipe/probe rather than adding it as a standalone model"
    )
    try:
        parsed = gguf.parse_gguf_file(path)
        entry["arch"] = parsed.get("architecture")
        entry["n_tensors"] = parsed.get("n_tensors")
    except gguf.GgufError as exc:
        entry["note"] = f"companion artifact unreadable: {exc}"


def _inspect_entry(path: pathlib.Path, role: str, shard_index: int, shard_count: int, cards) -> dict:
    entry = _new_entry(path, role, shard_index, shard_count)
    try:
        split = gguf.split_status(path)
    except Exception as exc:  # pragma: no cover - split_status is non-raising
        entry.update(actionable=False, reason_code="inspect_error", note=str(exc))
        return entry
    if role == "main":
        _inspect_main_entry(entry, path, split, cards)
    else:
        _inspect_companion_entry(entry, path, role)
    return entry


def _split_identity(path: pathlib.Path, match):
    return (
        str(path.parent),
        match.group("prefix"),
        int(match.group("count")),
    )


def _orphan_first_shard_name(match) -> str:
    index_width = len(match.group("index"))
    count_text = match.group("count")
    return (
        f"{match.group('prefix')}-{1:0{index_width}d}-of-{count_text}.gguf"
    )


def _pair_companions(entries: list[dict]) -> None:
    by_dir: dict[pathlib.Path, list[dict]] = {}
    for entry in entries:
        by_dir.setdefault(pathlib.Path(entry["path"]).parent, []).append(entry)
    for directory_entries in by_dir.values():
        mmproj = sorted(
            entry["filename"]
            for entry in directory_entries
            if entry["role"] == "mmproj"
        )
        drafts = sorted(
            entry["filename"]
            for entry in directory_entries
            if entry["role"] == "draft"
        )
        for entry in directory_entries:
            if entry["role"] == "main":
                entry["companions"] = {"mmproj": mmproj, "drafts": drafts}


def _dedupe_paths(all_files) -> list[pathlib.Path]:
    seen_paths = set()
    files = []
    for path in all_files:
        key = str(path)
        if key not in seen_paths:
            seen_paths.add(key)
            files.append(path)
    return files


def _collect_entries(files: list[pathlib.Path], cards):
    entries = []
    first_shards = set()
    parsed_names = {}
    for path in files:
        match = SPLIT_SHARD_RE.search(path.name)
        parsed_names[path] = match
        if match and int(match.group("index")) == 1:
            first_shards.add(_split_identity(path, match))
    for path in files:
        match = parsed_names[path]
        shard_no = int(match.group("index")) if match else 1
        shard_count = int(match.group("count")) if match else 1
        orphan_first = None
        if shard_no > 1:
            key = _split_identity(path, match)
            if key in first_shards:
                # Non-first shards are grouped under their main artifact,
                # not listed as independent models.
                continue
            orphan_first = _orphan_first_shard_name(match)
        role = _classify_role(path)
        entry = _inspect_entry(path, role, shard_no, shard_count, cards)
        if orphan_first:
            entry.update(
                actionable=False,
                reason_code="incomplete_split",
                note=f"missing first shard: {orphan_first}",
            )
        entries.append(entry)
    return entries


def scan_models(roots, *, max_depth: int = 4, cards=None) -> dict:
    scan_roots = [str(pathlib.Path(root).resolve()) for root in roots]
    errors: list[str] = []
    all_files = []
    for root in roots:
        all_files.extend(_scan_root(pathlib.Path(root), max_depth, errors))
    files = _dedupe_paths(all_files)
    entries = _collect_entries(files, cards)
    _pair_companions(entries)
    return {
        "schema": SCAN_SCHEMA,
        "scan_roots": scan_roots,
        "max_depth": max_depth,
        "models": [entry for entry in entries if entry["role"] == "main"],
        "companions": {
            "mmproj_files": [
                entry["path"] for entry in entries if entry["role"] == "mmproj"
            ],
            "draft_files": [
                entry["path"] for entry in entries if entry["role"] == "draft"
            ],
        },
        "entries": entries,
        "errors": errors,
        "notes": [
            "Symlinked files and directories are skipped (no symlink following).",
            "Non-first split shards are grouped by the split-status check, not listed as separate models.",
            "Companion artifacts are reported with actionable=false because they require a main model.",
        ],
    }
