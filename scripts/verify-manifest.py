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
import errno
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
HF_METADATA_PREFIX = (".cache", "huggingface", "download")
MANIFEST_ROOT_LABEL = "manifest root"


class ManifestError(Exception):
    pass


def _resolve_path(raw, what: str = "manifest path") -> pathlib.Path:
    """Resolve a path argument and keep relative paths inside the cwd."""
    candidate = pathlib.Path(raw).expanduser()
    try:
        if not candidate.is_absolute():
            cwd = pathlib.Path.cwd().resolve()
            resolved = (cwd / candidate).resolve()
            if not resolved.is_relative_to(cwd):
                raise ManifestError(f"{what} escapes current directory: {raw}")
            return resolved
        return candidate.resolve()
    except RuntimeError as exc:
        raise ManifestError(f"{what} cannot be resolved: {exc}") from exc


def _resolve_parent(raw, what: str = "manifest path") -> tuple[pathlib.Path, str]:
    candidate = pathlib.Path(raw).expanduser()
    try:
        if candidate.is_absolute():
            parent = candidate.parent.resolve()
        else:
            cwd = pathlib.Path.cwd().resolve()
            parent = (cwd / candidate.parent).resolve()
            if not parent.is_relative_to(cwd):
                raise ManifestError(f"{what} escapes current directory: {raw}")
    except RuntimeError as exc:
        raise ManifestError(f"{what} cannot be resolved: {exc}") from exc
    leaf = candidate.name
    if leaf in ("", ".", "..") or "/" in leaf or "\\" in leaf or "\x00" in leaf:
        raise ManifestError(f"invalid {what}: {raw}")
    return parent, leaf


def _open_regular_file(raw, what: str = "artifact file"):
    parent, leaf = _resolve_parent(raw, what)
    try:
        with os.scandir(parent) as entries:
            entry_name = next(
                (entry.name for entry in entries if entry.name == leaf), None
            )
    except OSError as exc:
        raise ManifestError(f"cannot stat {what}: {exc}") from exc
    if entry_name is None:
        raise ManifestError(f"{what} not found: {raw}")
    try:
        dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as exc:
        raise ManifestError(f"cannot open {what}: {exc}") from exc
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
                raise ManifestError(
                    f"{what} symbolic link is not allowed: {raw}"
                ) from exc
            raise ManifestError(f"cannot open {what}: {exc}") from exc
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise ManifestError(f"cannot stat {what}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise ManifestError(f"{what} is not a regular file: {raw}")
    return os.fdopen(fd, "rb"), st


def _sha256_stream(stream, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    while block := stream.read(chunk):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: pathlib.Path, chunk: int = 8 * 1024 * 1024) -> str:
    stream, _st = _open_regular_file(path, "artifact file")
    try:
        with stream:
            return _sha256_stream(stream, chunk)
    except OSError as exc:
        raise ManifestError(f"cannot read artifact file: {exc}") from exc


def _walk_error(error: OSError) -> None:
    raise ManifestError(f"cannot enumerate snapshot directory: {error}")


def _is_hf_bookkeeping_path(relative: pathlib.Path) -> bool:
    parts = relative.parts
    if parts in (
        (".cache", "huggingface", ".gitignore"),
        (".cache", "huggingface", "CACHEDIR.TAG"),
    ):
        return True
    return (
        len(parts) >= 4
        and parts[:3] == HF_METADATA_PREFIX
        and parts[-1].endswith((".metadata", ".lock"))
    )


def _checked_dirs(current: pathlib.Path, relative_dir: pathlib.Path, dirnames):
    kept = []
    for name in sorted(dirnames):
        path = current / name
        if path.is_symlink():
            raise ManifestError(
                f"symbolic links are not allowed: {(relative_dir / name).as_posix()}"
            )
        kept.append(name)
    return kept


def _check_artifact_file(path: pathlib.Path, relative: pathlib.Path) -> None:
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


def _artifact_files(root: pathlib.Path) -> list[pathlib.Path]:
    root = _resolve_path(root, MANIFEST_ROOT_LABEL)
    files = []
    for dirpath, dirnames, filenames in os.walk(
        root, followlinks=False, onerror=_walk_error
    ):
        current = pathlib.Path(dirpath)
        relative_dir = current.relative_to(root)
        dirnames[:] = _checked_dirs(current, relative_dir, dirnames)
        for filename in sorted(filenames):
            path = current / filename
            relative = path.relative_to(root)
            _check_artifact_file(path, relative)
            if _is_hf_bookkeeping_path(relative):
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _validate_build_inputs(repository, revision, license_name) -> None:
    if not isinstance(repository, str) or repository.count("/") != 1:
        raise ManifestError("repository must be 'owner/name'")
    if not isinstance(revision, str) or not catalog_lib.COMMIT_RE.fullmatch(revision):
        raise ManifestError("revision must be a 40-hex lowercase commit SHA")
    if not isinstance(license_name, str) or not license_name:
        raise ManifestError("license_name is required")


def _file_entries(root: pathlib.Path, files) -> tuple[list[dict], int]:
    entries = []
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        stream, st = _open_regular_file(path, "artifact file")
        with stream:
            try:
                digest = _sha256_stream(stream)
            except OSError as exc:
                raise ManifestError(f"cannot read artifact file: {exc}") from exc
        size = st.st_size
        total_bytes += size
        entries.append(
            {
                "path": relative,
                "size": size,
                "sha256": digest,
            }
        )
    return entries, total_bytes


def _license_object(
    entries,
    *,
    license_name: str,
    license_spdx,
    license_url,
    license_file,
    license_sha256,
    gated,
    requires_acceptance,
    license_note,
) -> dict:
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
            raise ManifestError(
                "license_file must be a relative path inside the snapshot"
            )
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
    return license_obj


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
    root = _resolve_path(root, MANIFEST_ROOT_LABEL)
    _validate_build_inputs(repository, revision, license_name)
    entries, total_bytes = _file_entries(root, _artifact_files(root))
    license_obj = _license_object(
        entries,
        license_name=license_name,
        license_spdx=license_spdx,
        license_url=license_url,
        license_file=license_file,
        license_sha256=license_sha256,
        gated=gated,
        requires_acceptance=requires_acceptance,
        license_note=license_note,
    )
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
    path = _resolve_path(path, "output manifest path")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(canonical_bytes(manifest))
    except OSError as exc:
        raise ManifestError(f"cannot write manifest: {exc}") from exc


def _read_hf_metadata(path: pathlib.Path) -> tuple[str, str]:
    stream, _st = _open_regular_file(path, "Hugging Face metadata")
    try:
        with stream:
            lines = stream.read().decode("utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestError(f"cannot read Hugging Face metadata: {exc}") from exc
    if len(lines) < 2:
        raise ManifestError(f"truncated Hugging Face metadata: {path.name}")
    return lines[0].strip(), lines[1].strip()


def _check_hf_metadata(
    root: pathlib.Path, revision: str, expected_files: dict[str, dict]
) -> None:
    for relative in sorted(expected_files):
        metadata = (
            root / ".cache" / "huggingface" / "download" / f"{relative}.metadata"
        )
        if metadata.is_symlink():
            raise ManifestError(
                f"symbolic link in HF metadata: {relative}.metadata"
            )
        if not metadata.is_file():
            raise ManifestError(f"missing Hugging Face revision metadata: {relative}")
        observed_revision, upstream_blob = _read_hf_metadata(metadata)
        if observed_revision != revision:
            raise ManifestError(
                f"{relative} revision mismatch: expected {revision}, got {observed_revision}"
            )
        if not upstream_blob:
            raise ManifestError(f"missing upstream blob identifier: {relative}")
        entry = expected_files[relative]
        if not isinstance(entry, dict):
            raise ManifestError(f"{relative} manifest entry is invalid")
        if entry.get("lfs") is True:
            expected_blob = entry.get("sha256")
            if not isinstance(expected_blob, str) or not expected_blob:
                raise ManifestError(
                    f"{relative} manifest entry is missing sha256"
                )
        else:
            expected_blob = entry.get("upstream_blob")
            if not isinstance(expected_blob, str) or not expected_blob:
                raise ManifestError(
                    f"{relative} manifest entry is missing upstream_blob"
                )
        if upstream_blob != expected_blob:
            raise ManifestError(
                f"{relative} upstream blob mismatch: expected {expected_blob}, got {upstream_blob}"
            )


def _read_json_file(path) -> object:
    stream, _st = _open_regular_file(path, "manifest file")
    try:
        with stream:
            data = stream.read().decode("utf-8")
        return json.loads(data)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ManifestError(f"cannot load manifest: {exc}") from exc


def _load_manifest_argument(manifest):
    if not isinstance(manifest, (str, os.PathLike)):
        return manifest
    path = pathlib.Path(manifest)
    if path.is_symlink():
        raise ManifestError("manifest file must not be a symbolic link")
    return _read_json_file(path)


def _check_missing_and_extra(expected_files, actual_paths) -> None:
    missing = sorted(set(expected_files) - set(actual_paths))
    if missing:
        raise ManifestError(f"required files missing: {missing}")
    extra = sorted(set(actual_paths) - set(expected_files))
    if extra:
        raise ManifestError(f"unexpected files present: {extra}")


def _verify_files(expected_files, actual_paths) -> int:
    verified_bytes = 0
    for relative in sorted(expected_files):
        entry = expected_files[relative]
        path = actual_paths[relative]
        stream, st = _open_regular_file(path, "artifact file")
        size = st.st_size
        if size != entry["size"]:
            stream.close()
            raise ManifestError(
                f"{relative} size mismatch: expected {entry['size']}, got {size}"
            )
        try:
            with stream:
                digest = _sha256_stream(stream)
        except OSError as exc:
            raise ManifestError(f"cannot read artifact file: {exc}") from exc
        if digest != entry["sha256"]:
            raise ManifestError(
                f"{relative} sha256 mismatch: expected {entry['sha256']}, got {digest}"
            )
        verified_bytes += size
    return verified_bytes


def _verify_license_binding(manifest: dict, expected_files: dict) -> None:
    license_obj = manifest["license"]
    if not license_obj.get("sha256"):
        return
    license_file = license_obj.get("file")
    if license_file not in expected_files:
        raise ManifestError("manifest license file is not in files")
    if expected_files[license_file]["sha256"] != license_obj["sha256"]:
        raise ManifestError("manifest license hash does not match license file entry")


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
    root = _resolve_path(root, MANIFEST_ROOT_LABEL)
    manifest = _load_manifest_argument(manifest)
    errors = catalog_lib.validate_manifest(manifest, "manifest")
    if errors:
        raise ManifestError("; ".join(errors))
    expected_files = {entry["path"]: entry for entry in manifest["files"]}
    actual_files = _artifact_files(root)
    actual_paths = {
        path.relative_to(root).as_posix(): path for path in actual_files
    }
    _check_missing_and_extra(expected_files, actual_paths)
    verified_bytes = _verify_files(expected_files, actual_paths)
    _verify_license_binding(manifest, expected_files)
    if require_hf_metadata:
        _check_hf_metadata(root, manifest["revision"], expected_files)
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
            manifest = _read_json_file(pathlib.Path(args.manifest))
            print(canonical_manifest_sha256(manifest))
            return 0
    except (ManifestError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
