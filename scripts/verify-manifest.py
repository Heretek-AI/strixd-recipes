#!/usr/bin/env python3
"""Build and verify revision-pinned multi-file artifact manifests.

Generic adaptation of the verification contract in MBufo
``tools/mbufo/h3_manifest.py`` (commit 235c2736e5a3eb2a1a9e14245f09733e7db81d3b,
MIT License, Copyright (c) 2026 Gufo contributors; see
THIRD_PARTY_NOTICES.md; model-specific constants removed): reject symbolic
links and pickle/checkpoint payloads,
pin a full 40-hex commit revision, hash every file with SHA-256, bind the
license file hash, verify HF download revision/upstream-blob metadata when
present, and compare canonical JSON deterministically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import stat
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog_lib  # noqa: E402

PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt"}
DEFAULT_UNSUPPORTED = [
    "symbolic links",
    "pickle/checkpoint payloads (.bin/.pt/.pth/.ckpt)",
    "extra or missing files",
    "unpinned revisions",
]


class ManifestError(Exception):
    pass


def sha256_file(path: pathlib.Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _artifact_files(root: pathlib.Path) -> list[pathlib.Path]:
    files = []
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = pathlib.Path(dirpath)
        relative_dir = current.relative_to(root)
        kept_dirs = []
        for name in sorted(dirnames):
            path = current / name
            if path.is_symlink():
                raise ManifestError(
                    f"symbolic links are not allowed: {(relative_dir / name).as_posix()}"
                )
            if relative_dir == pathlib.Path(".") and name == ".cache":
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            path = current / filename
            relative = path.relative_to(root)
            if path.is_symlink():
                raise ManifestError(
                    f"symbolic links are not allowed: {relative.as_posix()}"
                )
            if not path.is_file():
                raise ManifestError(
                    f"non-regular file is not allowed: {relative.as_posix()}"
                )
            if path.suffix.lower() in PICKLE_SUFFIXES:
                raise ManifestError(
                    f"pickle/checkpoint payload is unsupported: {relative.as_posix()}"
                )
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def build_manifest(
    directory,
    *,
    repository: str,
    revision: str,
    license_name: str,
    license_spdx: str | None = None,
    license_url: str | None = None,
    license_file: str | None = None,
    license_sha256: str | None = None,
    gated="unknown",
    requires_acceptance="unknown",
    license_note: str | None = None,
    notes: str | None = None,
    unsupported: list[str] | None = None,
) -> dict:
    root = pathlib.Path(directory)
    if root.is_symlink():
        raise ManifestError("manifest root directory must not be a symbolic link")
    if not root.is_dir():
        raise ManifestError(f"manifest root is not a directory: {root}")
    if not isinstance(repository, str) or repository.count("/") != 1:
        raise ManifestError("repository must be 'owner/name'")
    if not isinstance(revision, str) or not catalog_lib.COMMIT_RE.fullmatch(revision):
        raise ManifestError("revision must be a 40-hex lowercase commit SHA")
    if not isinstance(license_name, str) or not license_name:
        raise ManifestError("license_name is required")
    files = _artifact_files(root)
    entries = []
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        total_bytes += size
        entries.append(
            {
                "path": relative,
                "size": size,
                "sha256": sha256_file(path),
            }
        )
    license_obj = {"name": license_name}
    if license_spdx is not None:
        license_obj["spdx"] = license_spdx
    if license_url is not None:
        license_obj["url"] = license_url
    if gated is not None:
        license_obj["gated"] = gated
    if requires_acceptance is not None:
        license_obj["requires_acceptance"] = requires_acceptance
    if license_note is not None:
        license_obj["note"] = license_note
    if license_file is not None:
        license_path = pathlib.Path(license_file)
        if license_path.is_absolute() or ".." in license_path.parts:
            raise ManifestError("license_file must be a relative path inside the snapshot")
        entry = next((e for e in entries if e["path"] == license_file), None)
        if entry is None:
            raise ManifestError(f"license_file is not present in snapshot: {license_file}")
        license_obj["file"] = license_file
        license_obj["sha256"] = entry["sha256"]
        if license_sha256 is not None and license_sha256 != entry["sha256"]:
            raise ManifestError(
                f"license hash mismatch: expected {license_sha256}, got {entry['sha256']}"
            )
    elif license_sha256 is not None:
        raise ManifestError("license_sha256 requires license_file")
    manifest = {
        "schema": catalog_lib.MANIFEST_SCHEMA,
        "repository": repository,
        "revision": revision,
        "license": license_obj,
        "files": entries,
        "file_count": len(entries),
        "total_file_bytes": total_bytes,
        "unsupported": list(unsupported) if unsupported is not None else list(DEFAULT_UNSUPPORTED),
    }
    if notes is not None:
        manifest["notes"] = notes
    errors = catalog_lib.validate_manifest(manifest, "manifest")
    if errors:
        raise ManifestError("; ".join(errors))
    return manifest


def canonical_bytes(manifest: dict) -> bytes:
    return catalog_lib.canonical_json_bytes(manifest)


def canonical_manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(canonical_bytes(manifest)).hexdigest()


def write_manifest(path, manifest: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(manifest))


def _check_hf_metadata(root: pathlib.Path, revision: str, relative_paths: list[str]) -> None:
    for relative in relative_paths:
        metadata = (
            root / ".cache" / "huggingface" / "download" / f"{relative}.metadata"
        )
        if metadata.is_symlink():
            raise ManifestError(
                f"symbolic link in HF metadata: {relative}.metadata"
            )
        if not metadata.is_file():
            raise ManifestError(f"missing Hugging Face revision metadata: {relative}")
        lines = metadata.read_text(encoding="utf-8").splitlines()
        if len(lines) < 2:
            raise ManifestError(f"truncated Hugging Face metadata: {relative}")
        observed_revision, upstream_blob = lines[0].strip(), lines[1].strip()
        if observed_revision != revision:
            raise ManifestError(
                f"{relative} revision mismatch: expected {revision}, got {observed_revision}"
            )
        if not upstream_blob:
            raise ManifestError(f"missing upstream blob identifier: {relative}")


def verify_manifest(
    directory,
    manifest,
    *,
    require_hf_metadata: bool = False,
) -> dict:
    root = pathlib.Path(directory)
    if root.is_symlink():
        raise ManifestError("manifest root directory must not be a symbolic link")
    if not root.is_dir():
        raise ManifestError(f"manifest root is not a directory: {root}")
    if isinstance(manifest, (str, os.PathLike)):
        path = pathlib.Path(manifest)
        if path.is_symlink():
            raise ManifestError("manifest file must not be a symbolic link")
        try:
            manifest = catalog_lib.load_json(path)
        except (OSError, ValueError) as exc:
            raise ManifestError(f"cannot load manifest: {exc}") from exc
    errors = catalog_lib.validate_manifest(manifest, "manifest")
    if errors:
        raise ManifestError("; ".join(errors))
    expected_files = {entry["path"]: entry for entry in manifest["files"]}
    actual_files = _artifact_files(root)
    actual_paths = {path.relative_to(root.resolve()).as_posix(): path for path in actual_files}
    missing = sorted(set(expected_files) - set(actual_paths))
    if missing:
        raise ManifestError(f"required files missing: {missing}")
    extra = sorted(set(actual_paths) - set(expected_files))
    if extra:
        raise ManifestError(f"unexpected files present: {extra}")
    verified_bytes = 0
    for relative in sorted(expected_files):
        entry = expected_files[relative]
        path = actual_paths[relative]
        size = path.stat().st_size
        if size != entry["size"]:
            raise ManifestError(
                f"{relative} size mismatch: expected {entry['size']}, got {size}"
            )
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ManifestError(
                f"{relative} sha256 mismatch: expected {entry['sha256']}, got {digest}"
            )
        verified_bytes += size
    license_obj = manifest["license"]
    if license_obj.get("sha256"):
        license_file = license_obj.get("file")
        if license_file not in expected_files:
            raise ManifestError("manifest license file is not in files")
        if expected_files[license_file]["sha256"] != license_obj["sha256"]:
            raise ManifestError("manifest license hash does not match license file entry")
    if require_hf_metadata:
        _check_hf_metadata(root, manifest["revision"], sorted(expected_files))
    return {
        "ok": True,
        "repository": manifest["repository"],
        "revision": manifest["revision"],
        "file_count": len(expected_files),
        "verified_file_bytes": verified_bytes,
        "manifest_sha256": canonical_manifest_sha256(manifest),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("directory")
    build.add_argument("--repository", required=True)
    build.add_argument("--revision", required=True)
    build.add_argument("--license-name", required=True)
    build.add_argument("--license-spdx")
    build.add_argument("--license-url")
    build.add_argument("--license-file")
    build.add_argument("--license-sha256")
    build.add_argument("--gated", choices=["true", "false", "unknown"], default="unknown")
    build.add_argument(
        "--requires-acceptance", choices=["true", "false", "unknown"], default="unknown"
    )
    build.add_argument("--license-note")
    build.add_argument("--notes")
    build.add_argument("--output", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("directory")
    verify.add_argument("manifest")
    verify.add_argument("--require-hf-metadata", action="store_true")
    digest = sub.add_parser("digest")
    digest.add_argument("manifest")
    return parser


def _bool_unknown(text: str):
    return {"true": True, "false": False, "unknown": "unknown"}[text]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "build":
            manifest = build_manifest(
                args.directory,
                repository=args.repository,
                revision=args.revision,
                license_name=args.license_name,
                license_spdx=args.license_spdx,
                license_url=args.license_url,
                license_file=args.license_file,
                license_sha256=args.license_sha256,
                gated=_bool_unknown(args.gated),
                requires_acceptance=_bool_unknown(args.requires_acceptance),
                license_note=args.license_note,
                notes=args.notes,
            )
            write_manifest(args.output, manifest)
            print(json.dumps(
                {
                    "ok": True,
                    "output": args.output,
                    "file_count": manifest["file_count"],
                    "total_file_bytes": manifest["total_file_bytes"],
                    "manifest_sha256": canonical_manifest_sha256(manifest),
                },
                indent=2,
                sort_keys=True,
            ))
            return 0
        if args.command == "verify":
            result = verify_manifest(
                args.directory,
                args.manifest,
                require_hf_metadata=args.require_hf_metadata,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "digest":
            manifest = catalog_lib.load_json(pathlib.Path(args.manifest))
            print(canonical_manifest_sha256(manifest))
            return 0
    except (ManifestError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
