#!/usr/bin/env python3
"""MIT/NOTICE attribution and port hygiene tests."""

from __future__ import annotations

import json
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMIT = "235c2736e5a3eb2a1a9e14245f09733e7db81d3b"


class AttributionTests(unittest.TestCase):
    def test_mbufo_license_and_notice_preserved(self):
        license_text = (REPO_ROOT / "third_party" / "mbufo" / "LICENSE").read_text()
        self.assertIn("MIT License", license_text)
        self.assertIn("Copyright (c) 2026 gufo contributors", license_text)
        notice = (REPO_ROOT / "third_party" / "mbufo" / "NOTICE").read_text()
        self.assertIn("Gufo", notice)
        self.assertIn("MIT License", notice)
        self.assertIn("llama.cpp / ggml", notice)

    def test_third_party_notices_cover_adapted_material(self):
        notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text()
        self.assertIn("MBufo", notices)
        self.assertIn(COMMIT, notices)
        self.assertIn("MIT License", notices)
        for path in (
            "scripts/safetensors.py",
            "scripts/gguf.py",
            "scripts/verify-manifest.py",
            "scripts/model_scanner.py",
            "catalog/model-cards.json",
            "catalog/quant-profiles.json",
            "docs/EVIDENCE.md",
            "docs/PROVENANCE.md",
        ):
            self.assertIn(path, notices)
        self.assertIn("No model weights", notices)
        self.assertIn("Fermion Community License 1.1", notices)
        self.assertIn("qwen-community-1.0", notices)
        self.assertIn("Qwen Research License", notices)

    def test_copied_scripts_carry_source_header_and_are_numpy_free(self):
        for relative in (
            "scripts/safetensors.py",
            "scripts/gguf.py",
            "scripts/verify-manifest.py",
            "scripts/model_scanner.py",
        ):
            text = (REPO_ROOT / relative).read_text()
            with self.subTest(relative=relative):
                self.assertIn("MBufo", text)
                self.assertIn(COMMIT, text)
                self.assertIn("MIT", text)
        gguf_text = (REPO_ROOT / "scripts" / "gguf.py").read_text()
        self.assertNotIn("import numpy", gguf_text)
        self.assertNotIn("mmap", gguf_text)
        self.assertNotIn("0.0.0.0", (REPO_ROOT / "scripts" / "inspect-artifact.py").read_text())

    def test_catalog_data_records_source_commit_and_license(self):
        cards = json.loads((REPO_ROOT / "catalog" / "model-cards.json").read_text())
        self.assertEqual(cards["source"]["commit"], COMMIT)
        self.assertIn("MIT", cards["source"]["license"])
        quant = json.loads((REPO_ROOT / "catalog" / "quant-profiles.json").read_text())
        self.assertEqual(quant["source"]["commit"], COMMIT)
        self.assertEqual(quant["source"]["license"], "MIT")
        docs = (REPO_ROOT / "docs" / "MODEL_CATALOG.md").read_text()
        self.assertIn(COMMIT, docs)
        self.assertIn("third_party/mbufo/", docs)

    def test_safetensors_restored_standard_dtypes(self):
        # Ported fix: MBufo's snapshot omitted F16/F8_* which appear in real HF
        # checkpoints.
        import sys

        if str(REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import safetensors

        for dtype, size in (
            ("F16", 2),
            ("BF16", 2),
            ("F8_E4M3", 1),
            ("F8_E5M2", 1),
            ("F32", 4),
        ):
            self.assertEqual(safetensors.dtype_size(dtype), size)


if __name__ == "__main__":
    unittest.main()
