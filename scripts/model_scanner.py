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
SPLIT_SHARD_RE = re.compile(r"-([0-9]+)-of-([0-9]+)\.gguf$", re.IGNORECASE)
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


def _scan_root(root: pathlib.Path, max_depth: int, errors: list[str]):
    files = []
    root = root.resolve()
    if not root.is_dir():
        errors.append(f"scan root is not a directory: {root}")
        return files
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = pathlib.Path(dirpath)
        rel = current.relative_to(root)
        depth = 0 if rel == pathlib.Path(".") else len(rel.parts)
        # Depth counts directories below the root; max_depth=4 allows
        # files up to four subdirectories deep.
        dirnames[:] = sorted(
            name
            for name in dirnames
            if depth < max_depth and not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            if not filename.lower().endswith(".gguf"):
                continue
            path = current / filename
            if path.is_symlink():
                continue
            if not path.is_file():
                continue
            if depth > max_depth:
                continue
            files.append(path)
    return sorted(files)


def scan_models(roots, *, max_depth: int = 4, cards=None) -> dict:
    scan_roots = [str(pathlib.Path(root).resolve()) for root in roots]
    errors: list[str] = []
    all_files = []
    for root in roots:
        all_files.extend(_scan_root(pathlib.Path(root), max_depth, errors))
    # Preserve root order; deduplicate symlink-free paths.
    seen_paths = set()
    files = []
    for path in all_files:
        key = str(path)
        if key not in seen_paths:
            seen_paths.add(key)
            files.append(path)

    entries = []
    for path in files:
        role = _classify_role(path)
        match = SPLIT_SHARD_RE.search(path.name)
        shard_no = int(match.group(1)) if match else 1
        shard_count = int(match.group(2)) if match else 1
        if shard_no > 1:
            # Non-first shards are grouped under their main artifact, not
            # listed as independent models.
            continue
        entry = {
            "path": str(path),
            "filename": path.name,
            "role": role,
            "shard_index": shard_no,
            "shard_count": shard_count,
            "arch": None,
            "quantization_label": None,
            "n_tensors": None,
            "companions": {"mmproj": [], "drafts": []},
            "actionable": True,
            "reason_code": None,
            "note": None,
        }
        try:
            split = gguf.split_status(path)
        except Exception as exc:  # pragma: no cover - split_status is non-raising
            entry.update(
                actionable=False,
                reason_code="inspect_error",
                note=str(exc),
            )
            split = None
        if role == "main":
            try:
                parsed = gguf.inspect_gguf(path)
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
            except gguf.GgufError as exc:
                entry.update(
                    actionable=False,
                    reason_code="incomplete_split" if split and split.get("split") and not split.get("complete") else "invalid_gguf",
                    note=str(exc) if not (split and split.get("note")) else split["note"],
                )
            else:
                if split and split.get("split") and not split.get("complete"):
                    entry["actionable"] = False
                    entry["reason_code"] = "incomplete_split"
                    entry["note"] = split.get("note") or "incomplete split GGUF"
                elif split and split.get("note") and not split.get("complete"):
                    entry["actionable"] = False
                    entry["reason_code"] = "invalid_split"
                    entry["note"] = split["note"]
        else:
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
        entries.append(entry)

    # Pair companions within each directory (and pair split main shards by name).
    by_dir: dict[pathlib.Path, list[dict]] = {}
    for entry in entries:
        by_dir.setdefault(pathlib.Path(entry["path"]).parent, []).append(entry)
    for directory_entries in by_dir.values():
        mmproj = [
            entry["filename"]
            for entry in directory_entries
            if entry["role"] == "mmproj"
        ]
        drafts = [
            entry["filename"]
            for entry in directory_entries
            if entry["role"] == "draft"
        ]
        for entry in directory_entries:
            if entry["role"] == "main":
                entry["companions"] = {
                    "mmproj": sorted(mmproj),
                    "drafts": sorted(drafts),
                }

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
