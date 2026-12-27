#!/usr/bin/env python3
"""Revision-pinned multi-file manifest builder/verifier tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import catalog_lib  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "verify_manifest", SCRIPTS / "verify-manifest.py"
)
verify_manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_manifest)

REVISION = "a" * 40


def _write_snapshot(root: pathlib.Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text("Example Model License\n")
    (root / "config.json").write_text('{"model_type":"qwen4"}\n')
    nested = root / "weights"
    nested.mkdir()
    (nested / "model.safetensors").write_bytes(b"fake safetensors payload")


def _git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _attach_upstream_blobs(manifest: dict, root: pathlib.Path) -> dict:
    for entry in manifest["files"]:
        entry["upstream_blob"] = _git_blob_oid(
            (root / entry["path"]).read_bytes()
        )
    return manifest


def _hf_metadata(
    root: pathlib.Path,
    paths: list[str],
    revision: str = REVISION,
    blobs: dict | None = None,
    blob: str | None = None,
):
    blobs = blobs or {}
    for relative in paths:
        path = root / ".cache" / "huggingface" / "download" / f"{relative}.metadata"
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative in blobs:
            identity = blobs[relative]
        elif blob is not None:
            identity = blob
        else:
            identity = _git_blob_oid((root / relative).read_bytes())
        path.write_text(f"{revision}\n{identity}\n")


class ManifestTests(unittest.TestCase):
    def test_build_verify_canonical_and_hf_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snappy"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="Example Model License",
                license_spdx="LicenseRef-Example",
                license_url="https://huggingface.co/example-org/model",
                license_file="LICENSE",
                gated=False,
                requires_acceptance=False,
            )
            _attach_upstream_blobs(manifest, root)
            self.assertEqual(manifest["schema"], catalog_lib.MANIFEST_SCHEMA)
            self.assertEqual(manifest["file_count"], 3)
            self.assertEqual(manifest["repository"], "example-org/model")
            self.assertEqual(manifest["license"]["file"], "LICENSE")
            self.assertEqual(
                manifest["license"]["sha256"],
                hashlib.sha256((root / "LICENSE").read_bytes()).hexdigest(),
            )
            paths = [entry["path"] for entry in manifest["files"]]
            self.assertEqual(paths, sorted(paths))
            self.assertEqual(
                manifest["total_file_bytes"],
                sum(entry["size"] for entry in manifest["files"]),
            )
            result = verify_manifest.verify_manifest(root, manifest)
            self.assertTrue(result["ok"])
            self.assertEqual(
                result["manifest_sha256"],
                verify_manifest.canonical_manifest_sha256(manifest),
            )
            # Canonical bytes deterministic and independent of dict insertion order.
            reordered = json.loads(json.dumps(manifest))
            reordered = dict(reversed(list(reordered.items())))
            self.assertEqual(
                verify_manifest.canonical_bytes(manifest),
                verify_manifest.canonical_bytes(reordered),
            )
            # HF metadata checks (optional strict mode).
            _hf_metadata(root, paths)
            strict = verify_manifest.verify_manifest(
                root, manifest, require_hf_metadata=True
            )
            self.assertTrue(strict["ok"])
            # Wrong revision
            _hf_metadata(root, paths, revision="b" * 40)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "revision mismatch"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            # Missing metadata
            (root / ".cache" / "huggingface" / "download" / "config.json.metadata").unlink()
            _hf_metadata(root, ["LICENSE", "weights/model.safetensors"])
            with self.assertRaisesRegex(verify_manifest.ManifestError, "missing Hugging Face"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            # Empty upstream blob
            _hf_metadata(root, paths, blob="")
            with self.assertRaisesRegex(verify_manifest.ManifestError, "upstream blob"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            # Mismatched upstream blob identity
            _hf_metadata(root, paths, blobs={"config.json": "f" * 40})
            with self.assertRaisesRegex(
                verify_manifest.ManifestError, "upstream blob mismatch"
            ):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            # Manifest entries must carry the expected upstream identity
            _hf_metadata(root, paths)
            without_blob = json.loads(json.dumps(manifest))
            del without_blob["files"][1]["upstream_blob"]
            with self.assertRaisesRegex(
                verify_manifest.ManifestError, "missing upstream_blob"
            ):
                verify_manifest.verify_manifest(
                    root, without_blob, require_hf_metadata=True
                )

    def test_relative_and_absolute_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = pathlib.Path(tmp)
            root = parent / "snapshot"
            _write_snapshot(root)
            cwd = pathlib.Path.cwd()
            os.chdir(parent)
            try:
                relative_manifest = verify_manifest.build_manifest(
                    "snapshot",
                    repository="example-org/model",
                    revision=REVISION,
                    license_name="MIT",
                    license_file="LICENSE",
                )
                self.assertEqual(relative_manifest["file_count"], 3)
                self.assertTrue(
                    verify_manifest.verify_manifest(
                        "snapshot", relative_manifest
                    )["ok"]
                )
            finally:
                os.chdir(cwd)
            absolute_manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            self.assertEqual(relative_manifest, absolute_manifest)
            self.assertTrue(
                verify_manifest.verify_manifest(root, absolute_manifest)["ok"]
            )

    def test_unreadable_nested_directory_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            real_walk = os.walk

            def fake_walk(top, topdown=True, onerror=None, followlinks=False):
                if onerror is not None:
                    onerror(
                        PermissionError(
                            13, "Permission denied", str(pathlib.Path(top) / "weights")
                        )
                    )
                    return iter(())
                return real_walk(top, topdown=topdown, followlinks=followlinks)

            with unittest.mock.patch.object(verify_manifest.os, "walk", fake_walk):
                with self.assertRaisesRegex(
                    verify_manifest.ManifestError, "cannot enumerate"
                ):
                    verify_manifest.build_manifest(
                        root,
                        repository="example-org/model",
                        revision=REVISION,
                        license_name="MIT",
                        license_file="LICENSE",
                    )
                with self.assertRaisesRegex(
                    verify_manifest.ManifestError, "cannot enumerate"
                ):
                    verify_manifest.verify_manifest(root, manifest)

    def test_hf_cache_exception_limited_and_nested_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "snap"
            _write_snapshot(root)
            paths = ["LICENSE", "config.json", "weights/model.safetensors"]
            _hf_metadata(root, paths)
            (root / ".cache" / "huggingface" / ".gitignore").write_text("*.lock\n")
            (root / ".cache" / "huggingface" / "CACHEDIR.TAG").write_text("tag\n")
            (
                root / ".cache" / "huggingface" / "download" / "weights"
                / "model.safetensors.lock"
            ).write_text("lock\n")
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            _attach_upstream_blobs(manifest, root)
            self.assertEqual(manifest["file_count"], 3)
            self.assertFalse(
                any(e["path"].startswith(".cache") for e in manifest["files"])
            )
            strict = verify_manifest.verify_manifest(
                root, manifest, require_hf_metadata=True
            )
            self.assertTrue(strict["ok"])
            extra = root / ".cache" / "extra.txt"
            extra.write_text("junk")
            with self.assertRaisesRegex(verify_manifest.ManifestError, "unexpected files"):
                verify_manifest.verify_manifest(root, manifest)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "unexpected files"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            extra.unlink()
            payload = root / ".cache" / "payload.pt"
            payload.write_bytes(b"pickle")
            with self.assertRaisesRegex(verify_manifest.ManifestError, "pickle/checkpoint"):
                verify_manifest.verify_manifest(root, manifest)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "pickle/checkpoint"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            payload.unlink()
            outside = base / "outside.txt"
            outside.write_text("outside")
            link = root / ".cache" / "link"
            link.symlink_to(outside)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "symbolic link"):
                verify_manifest.verify_manifest(root, manifest)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "symbolic link"):
                verify_manifest.verify_manifest(root, manifest, require_hf_metadata=True)
            link.unlink()
            meta = root / ".cache" / "huggingface" / "download" / "LICENSE.metadata"
            meta.unlink()
            meta.symlink_to(outside)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "symbolic link"):
                verify_manifest.verify_manifest(
                    root, manifest, require_hf_metadata=True
                )

    def test_modified_missing_extra_and_symlink_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            # Modified file (same byte size -> sha256 mismatch path)
            (root / "config.json").write_text('{"model_type":"qwen5"}\n')
            with self.assertRaisesRegex(verify_manifest.ManifestError, "sha256 mismatch"):
                verify_manifest.verify_manifest(root, manifest)
            (root / "config.json").write_text('{"model_type":"qwen4"}\n')
            # Extra file
            (root / "extra.txt").write_text("unexpected")
            with self.assertRaisesRegex(verify_manifest.ManifestError, "unexpected files"):
                verify_manifest.verify_manifest(root, manifest)
            (root / "extra.txt").unlink()
            # Missing file
            content = (root / "config.json").read_bytes()
            (root / "config.json").unlink()
            with self.assertRaisesRegex(verify_manifest.ManifestError, "required files missing"):
                verify_manifest.verify_manifest(root, manifest)
            (root / "config.json").write_bytes(content)
            # Symlink rejected on build and verify
            link = root / "link.txt"
            link.symlink_to(root / "config.json")
            with self.assertRaisesRegex(verify_manifest.ManifestError, "symbolic link"):
                verify_manifest.build_manifest(
                    root,
                    repository="example-org/model",
                    revision=REVISION,
                    license_name="MIT",
                    license_file="LICENSE",
                )
            with self.assertRaisesRegex(verify_manifest.ManifestError, "symbolic link"):
                verify_manifest.verify_manifest(root, manifest)
            link.unlink()
            # Manifest file symlink rejected
            manifest_path = pathlib.Path(tmp) / "manifest.json"
            verify_manifest.write_manifest(manifest_path, manifest)
            manifest_link = pathlib.Path(tmp) / "manifest-link.json"
            manifest_link.symlink_to(manifest_path)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "manifest file must not be"):
                verify_manifest.verify_manifest(root, manifest_link)

    def test_hf_lfs_metadata_uses_content_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            _attach_upstream_blobs(manifest, root)
            lfs_entry = next(
                entry
                for entry in manifest["files"]
                if entry["path"] == "weights/model.safetensors"
            )
            lfs_entry["lfs"] = True
            paths = ["LICENSE", "config.json", "weights/model.safetensors"]
            _hf_metadata(
                root,
                paths,
                blobs={"weights/model.safetensors": lfs_entry["sha256"]},
            )
            strict = verify_manifest.verify_manifest(
                root, manifest, require_hf_metadata=True
            )
            self.assertTrue(strict["ok"])
            _hf_metadata(
                root,
                paths,
                blobs={"weights/model.safetensors": lfs_entry["upstream_blob"]},
            )
            with self.assertRaisesRegex(
                verify_manifest.ManifestError, "upstream blob mismatch"
            ):
                verify_manifest.verify_manifest(
                    root, manifest, require_hf_metadata=True
                )

    def test_replacement_races_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "snap"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
            _attach_upstream_blobs(manifest, root)
            config = root / "config.json"
            backup = base / "config.json.real"
            backup.write_bytes(config.read_bytes())
            real_verify_files = verify_manifest._verify_files

            def swapping_verify(expected, actual):
                config.unlink()
                config.symlink_to(backup)
                return real_verify_files(expected, actual)

            with unittest.mock.patch.object(
                verify_manifest, "_verify_files", swapping_verify
            ):
                with self.assertRaisesRegex(
                    verify_manifest.ManifestError, "symbolic link"
                ):
                    verify_manifest.verify_manifest(root, manifest)
            config.unlink()
            config.write_bytes(backup.read_bytes())
            paths = ["LICENSE", "config.json", "weights/model.safetensors"]
            _hf_metadata(root, paths)
            meta = (
                root / ".cache" / "huggingface" / "download" / "LICENSE.metadata"
            )
            outside = base / "outside.metadata"
            outside.write_text(meta.read_text())
            real_read_metadata = verify_manifest._read_hf_metadata

            def swapping_read_metadata(path):
                if path == meta:
                    meta.unlink()
                    meta.symlink_to(outside)
                return real_read_metadata(path)

            with unittest.mock.patch.object(
                verify_manifest, "_read_hf_metadata", swapping_read_metadata
            ):
                with self.assertRaisesRegex(
                    verify_manifest.ManifestError, "symbolic link"
                ):
                    verify_manifest.verify_manifest(
                        root, manifest, require_hf_metadata=True
                    )

    def test_pickle_and_license_hash_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in (".bin", ".pt", ".pth", ".ckpt"):
                root = pathlib.Path(tmp) / f"snap{suffix}"
                _write_snapshot(root)
                bad = root / f"weights/model{suffix}"
                bad.write_bytes(b"pickle")
                with self.subTest(suffix=suffix):
                    with self.assertRaisesRegex(
                        verify_manifest.ManifestError, "pickle/checkpoint"
                    ):
                        verify_manifest.build_manifest(
                            root,
                            repository="example-org/model",
                            revision=REVISION,
                            license_name="MIT",
                            license_file="LICENSE",
                        )
            good = pathlib.Path(tmp) / "good"
            _write_snapshot(good)
            with self.assertRaisesRegex(verify_manifest.ManifestError, "license hash mismatch"):
                verify_manifest.build_manifest(
                    good,
                    repository="example-org/model",
                    revision=REVISION,
                    license_name="MIT",
                    license_file="LICENSE",
                    license_sha256="b" * 64,
                )
            with self.assertRaisesRegex(verify_manifest.ManifestError, "revision must be"):
                verify_manifest.build_manifest(
                    good,
                    repository="example-org/model",
                    revision="not-a-commit",
                    license_name="MIT",
                )
            with self.assertRaisesRegex(verify_manifest.ManifestError, "repository"):
                verify_manifest.build_manifest(
                    good,
                    repository="invalid",
                    revision=REVISION,
                    license_name="MIT",
                )

    def test_manifest_schema_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "s"
            _write_snapshot(root)
            manifest = verify_manifest.build_manifest(
                root,
                repository="example-org/model",
                revision=REVISION,
                license_name="MIT",
                license_file="LICENSE",
            )
        self.assertEqual(catalog_lib.validate_manifest(manifest, "m"), [])
        bad = dict(manifest)
        bad["revision"] = "short"
        self.assertTrue(any("revision" in err for err in catalog_lib.validate_manifest(bad, "m")))
        bad = dict(manifest)
        bad["files"] = [dict(manifest["files"][0], path="../escape")]
        self.assertTrue(any("safe relative" in err for err in catalog_lib.validate_manifest(bad, "m")))
        bad = dict(manifest)
        bad["files"] = [dict(manifest["files"][0], path="weights/model.pt")]
        self.assertTrue(any("pickle" in err for err in catalog_lib.validate_manifest(bad, "m")))
        bad = dict(manifest)
        bad["file_count"] = 99
        self.assertTrue(any("file_count" in err for err in catalog_lib.validate_manifest(bad, "m")))
        bad = dict(manifest)
        bad["license"] = dict(manifest["license"], sha256="c" * 64)
        self.assertTrue(any("license" in err for err in catalog_lib.validate_manifest(bad, "m")))
        bad = dict(manifest)
        bad["unexpected"] = True
        self.assertTrue(any("unknown key" in err for err in catalog_lib.validate_manifest(bad, "m")))

    def test_committed_manifests_are_valid_and_bound(self):
        manifest_dir = REPO_ROOT / "catalog" / "manifests"
        manifests = sorted(manifest_dir.glob("*.json"))
        self.assertEqual(len(manifests), 5)
        provenance = json.loads(
            (REPO_ROOT / "catalog" / "recipe-provenance.json").read_text()
        )
        bound = {}
        for entry in provenance["recipes"]:
            for source in entry["sources"]:
                if source.get("manifest"):
                    bound[source["manifest"]] = source["manifest_sha256"]
        self.assertEqual(len(bound), 5)
        for path in manifests:
            manifest = json.loads(path.read_text())
            label = path.name
            self.assertEqual(catalog_lib.validate_manifest(manifest, label), [])
            relative = f"catalog/manifests/{path.name}"
            self.assertIn(relative, bound)
            self.assertEqual(
                catalog_lib.canonical_manifest_sha256(manifest), bound[relative]
            )
            self.assertEqual(len(manifest["files"]), manifest["file_count"])
            self.assertEqual(
                sum(entry["size"] for entry in manifest["files"]),
                manifest["total_file_bytes"],
            )
            license_entry = next(
                (e for e in manifest["files"] if e["path"] == manifest["license"]["file"]),
                None,
            )
            if manifest["license"].get("sha256"):
                self.assertIsNotNone(license_entry)
                self.assertEqual(
                    license_entry["sha256"], manifest["license"]["sha256"]
                )
        flash = json.loads(
            (
                manifest_dir
                / "crucible-strix-halo--flash-next-exl3-4.05bpw.json"
            ).read_text()
        )
        self.assertEqual(
            flash["revision"], "55a732e0c4c3d4614bc42b68493bb930d9b02c0a"
        )
        self.assertEqual(flash["license"]["name"], "qwen-community-1.0")

    def test_cli_build_verify_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "snap"
            _write_snapshot(root)
            output = pathlib.Path(tmp) / "manifest.json"
            build = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "verify-manifest.py"),
                    "build",
                    str(root),
                    "--repository",
                    "example-org/model",
                    "--revision",
                    REVISION,
                    "--license-name",
                    "MIT",
                    "--license-file",
                    "LICENSE",
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            built = json.loads(build.stdout)
            self.assertTrue(built["ok"])
            verify = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "verify-manifest.py"),
                    "verify",
                    str(root),
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(verify.returncode, 0, verify.stderr)
            self.assertTrue(json.loads(verify.stdout)["ok"])
            digest = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "verify-manifest.py"),
                    "digest",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(digest.returncode, 0, digest.stderr)
            manifest = json.loads(output.read_text())
            self.assertEqual(
                digest.stdout.strip(),
                catalog_lib.canonical_manifest_sha256(manifest),
            )


if __name__ == "__main__":
    unittest.main()
