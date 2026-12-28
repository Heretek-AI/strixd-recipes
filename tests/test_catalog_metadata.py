#!/usr/bin/env python3
"""Catalog metadata tests: model cards, quant profiles, provenance, manifests."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import catalog_lib  # noqa: E402


def _copy_catalog_tree(target: pathlib.Path) -> None:
    for name in ("recipes", "catalog", "docs"):
        shutil.copytree(REPO_ROOT / name, target / name)


class CatalogRealTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.errors, cls.warnings, cls.data = catalog_lib.validate_catalog(REPO_ROOT)
        cls.files = catalog_lib.load_catalog_files(REPO_ROOT)
        cls.cards = cls.files["cards_doc"]["cards"]
        cls.cards_by_id = {card["id"]: card for card in cls.cards}
        cls.profiles = {
            profile["id"]: profile
            for profile in cls.files["profiles_doc"]["profiles"]
        }
        cls.provenance = {
            entry["id"]: entry for entry in cls.files["provenance_doc"]["recipes"]
        }

    def test_real_catalog_validates_and_docs_are_current(self):
        self.assertEqual(self.errors, [])
        summary = self.data["summary"]
        self.assertEqual(summary["cards"], 57)
        self.assertEqual(summary["recipes"], 22)
        self.assertEqual(summary["provenance_recipes"], 22)
        self.assertEqual(summary["manifests"], 5)
        self.assertGreater(summary["quant_profiles"], 5)
        docs_errors, rendered = catalog_lib.check_docs(REPO_ROOT, self.data)
        self.assertEqual(docs_errors, [])
        self.assertIn(f"- Model cards: {summary['cards']}", rendered)
        self.assertIn(f"- Recipes linked: {summary['recipes']}", rendered)
        self.assertIn("235c2736e5a3eb2a1a9e14245f09733e7db81d3b", rendered)

    def test_mbufo_drift_defects_fixed(self):
        mbufo_cards = [
            card
            for card in self.cards
            if card["provenance"]["source"] == "mbufo/model_mapping.json"
        ]
        extra_cards = [
            card for card in self.cards if card["provenance"]["source"] == "strixd-recipes"
        ]
        self.assertEqual(len(mbufo_cards), 50)
        self.assertEqual(len(extra_cards), 7)
        # All required fields explicit, including the formerly incomplete hy4-flash.
        for card in self.cards:
            self.assertEqual(catalog_lib.CARD_REQUIRED_KEYS - set(card), set())
        hy4 = self.cards_by_id["hy4-flash"]
        self.assertEqual(hy4["backends"], ["gpu_hip"])
        self.assertEqual(hy4["recommended_backend"], "gpu_hip")
        self.assertEqual(hy4["speculative"], ["mtp", "dfly2"])
        self.assertEqual(hy4["status"], "unknown")
        self.assertEqual(hy4["certified_quants"], [])
        self.assertEqual(hy4["quant_formats"]["routed_experts"], [])
        self.assertIsNone(hy4["quant_formats"]["recommended"])
        self.assertTrue(hy4["mmproj"])
        # Duplicate default_subdir fixed on qwen3.5-4b-npu.
        subdirs = [card["default_subdir"] for card in self.cards]
        self.assertEqual(len(subdirs), len(set(subdirs)))
        self.assertEqual(
            self.cards_by_id["qwen3.5-4b"]["default_subdir"], "qwen3.5-4b"
        )
        self.assertEqual(
            self.cards_by_id["qwen3.5-4b-npu"]["default_subdir"], "qwen3.5-4b-npu"
        )
        # Every recipe linked exactly once.
        linked = [recipe for card in self.cards for recipe in card["recipe_ids"]]
        self.assertEqual(len(linked), len(set(linked)))
        self.assertEqual(len(linked), 22)
        # Counts metadata matches actual counts.
        counts = self.files["cards_doc"]["counts"]
        self.assertEqual(counts["cards"], len(self.cards))
        self.assertEqual(counts["mbufo_derived_cards"], 50)
        self.assertEqual(counts["strixd_extra_cards"], 7)
        self.assertEqual(
            counts["cards_with_recipes"],
            sum(1 for card in self.cards if card["recipe_ids"]),
        )
        # License/provenance special records called out by the backlog.
        self.assertEqual(
            self.cards_by_id["neutrino-2"]["license"]["name"],
            "Fermion Community License 1.1",
        )
        self.assertIn(
            "non-commercial",
            self.cards_by_id["qwen-image-2.1"]["license"]["name"].lower(),
        )
        self.assertEqual(
            self.cards_by_id["minimax-h3"]["license"]["license_sha256"],
            "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44",
        )
        self.assertEqual(
            self.cards_by_id["qwen3.8-flash-next"]["license"]["name"],
            "qwen-community-1.0",
        )
        # Card companion metadata must not contradict linked recipes: the
        # Ling recipe ships an mmproj vision companion, and Qwen4 supports
        # both MTP and DFlash2 speculative decoding (MBufo docs + recipe).
        ling = self.cards_by_id["ling-3.2-air"]
        self.assertEqual(
            ling["mmproj"]["file"], "Ling-3.2-air-mmproj-BF16.gguf"
        )
        self.assertEqual(
            ling["mmproj"]["sha256"],
            "4a6c6063070714617b62093baba9dfb040e4bee1f9019be6c81b6a16880117bb",
        )
        self.assertEqual(ling["mmproj"]["bytes"], 869332480)
        for card in self.cards:
            for recipe_id in card["recipe_ids"]:
                recipe = self.files["recipes"][recipe_id]
                if isinstance(recipe.get("vision"), dict):
                    self.assertTrue(card["mmproj"], card["id"])
        self.assertEqual(
            self.cards_by_id["qwen4-35b-a3b"]["speculative"],
            ["mtp", "dflash2"],
        )

    def test_provenance_license_gated_and_manifest_coverage(self):
        recipes = self.files["recipes"]
        # Every recipe source URI is covered with explicit license/gated metadata.
        for recipe_id, recipe in recipes.items():
            entry = self.provenance[recipe_id]
            self.assertEqual(entry["card"], self.cards_by_id[entry["card"]]["id"])
            uris = {source["uri"] for source in entry["sources"]}
            self.assertLessEqual(set(catalog_lib.recipe_sources(recipe)), uris)
            for source in entry["sources"]:
                self.assertTrue(isinstance(source["license"], str) and source["license"])
                self.assertIn(source["gated"], (True, False, "unknown"))
                self.assertIn(
                    source["requires_acceptance"], (True, False, "unknown")
                )
                self.assertTrue(catalog_lib._valid_date(source["verified_on"]))
        # Repo-level multi-file sources have manifests unless access_error is explicit.
        for entry in self.provenance.values():
            for source in entry["sources"]:
                if source["kind"] == "hf" and source.get("path") is None:
                    if source.get("manifest"):
                        manifest = self.files["manifests"][source["manifest"]]
                        self.assertEqual(
                            source["manifest_sha256"],
                            catalog_lib.canonical_manifest_sha256(manifest),
                        )
                        self.assertEqual(manifest["repository"], source["repo"])
                        self.assertEqual(
                            manifest["revision"], source["observed_revision"]
                        )
                    else:
                        self.assertTrue(source.get("access_error"))
        # Flash-Next pinned branch manifest / qwen-community license hash.
        flash_src = self.provenance["crucible-strix-halo/flash-next-exl3-4.05bpw"][
            "sources"
        ][0]
        self.assertEqual(flash_src["license"], "other")
        self.assertEqual(flash_src["license_name"], "qwen-community-1.0")
        self.assertEqual(flash_src["revision_ref"], "4.05bpw_h6_ng6")
        self.assertEqual(
            flash_src["observed_revision"],
            "55a732e0c4c3d4614bc42b68493bb930d9b02c0a",
        )
        self.assertEqual(
            flash_src["license_file_sha256"],
            "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08",
        )
        self.assertIn("manifests", flash_src["manifest"])
        # DeepSeek license MIT + license hash + manifest.
        deep_src = self.provenance[
            "crucible-strix-halo/deepseek-v4.1-flash-exl3"
        ]["sources"][0]
        self.assertEqual(deep_src["license"], "mit")
        self.assertEqual(
            deep_src["license_file_sha256"],
            "f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040",
        )
        # Inaccessible 401 repo marked honestly as unknown + access_error.
        qwen_src = self.provenance["crucible-strix-halo/qwen4-exl3"]["sources"][0]
        self.assertEqual(qwen_src["license"], "unknown")
        self.assertEqual(qwen_src["gated"], "unknown")
        self.assertIn("401", qwen_src["access_error"])
        self.assertNotIn("manifest", qwen_src)
        # Local sources explicitly labelled; generated Tier artifacts n/a.
        local = self.provenance["gufo/embeddinggemma-2"]["sources"][0]
        self.assertEqual(local["kind"], "local")
        self.assertEqual(local["license"], "unknown")
        self.assertEqual(local["upstream_repo"], "google/embeddinggemma-2")
        self.assertEqual(local["upstream_license"], "apache-2.0")
        generated = self.provenance["crucible-strix-halo/qwen4-exl3"]["sources"][1]
        self.assertEqual(generated["kind"], "generated")
        self.assertEqual(generated["license"], "not-applicable")
        # No unlabelled source kinds remain.
        kinds = {
            source["kind"]
            for entry in self.provenance.values()
            for source in entry["sources"]
        }
        self.assertEqual(kinds, {"hf", "local", "generated"})

    def test_card_matching_priority_and_wildcards(self):
        cards = self.cards
        # The 2B and 4B repositories stay on separate cards.
        self.assertNotIn(
            "unsloth/Qwen3.5-2B-GGUF",
            self.cards_by_id["qwen3.5-4b"]["huggingface"]["repos"],
        )
        self.assertIsNone(
            catalog_lib.classify_card(cards, repo="unsloth/Qwen3.5-2B-GGUF")
        )
        match = catalog_lib.classify_card(cards, repo="unsloth/Qwen3.5-4B-GGUF")
        self.assertEqual(match["card_id"], "qwen3.5-4b")
        match = catalog_lib.classify_card(
            cards,
            repo="unsloth/Qwen3.5-2B-GGUF",
            filename="Qwen3.5-2B-Q8_0.gguf",
        )
        self.assertNotEqual(match and match["card_id"], "qwen3.5-4b")
        # Architecture + filename matching distinguishes Qwen2.5/Qwen3 cards.
        match = catalog_lib.classify_card(
            cards, gguf_arch="qwen3", filename="Qwen3-32B-Q4_K_M.gguf"
        )
        self.assertEqual(match["card_id"], "qwen3-32b")
        self.assertEqual(match["default_subdir"], "qwen3-32b")
        match = catalog_lib.classify_card(
            cards,
            gguf_arch="qwen2",
            filename="qwen2.5-14b-instruct-q8_0-00001-of-00004.gguf",
        )
        self.assertEqual(match["card_id"], "qwen2.5-14b")
        self.assertEqual(match["default_subdir"], "qwen2.5-14b")
        match = catalog_lib.classify_card(
            cards,
            gguf_arch="qwen2",
            filename="Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        )
        self.assertEqual(match["card_id"], "qwen2.5-32b")
        self.assertEqual(match["default_subdir"], "qwen2.5-32b")
        # Repo exact match beats arch/filename.
        match = catalog_lib.classify_card(
            cards,
            repo="turboderp/Qwen3.8-Flash-Next-exl3",
            gguf_arch="qwen4exp",
            filename="Qwen4-35B-A3B-Q4_K_M.gguf",
        )
        self.assertEqual(match["card_id"], "qwen3.8-flash-next")
        self.assertEqual(match["matched_by"], "repo")
        # Arch match disambiguated by filename then recipe linkage.
        match = catalog_lib.classify_card(
            cards,
            gguf_arch="qwen4exp",
            filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        )
        self.assertEqual(match["card_id"], "qwen4-35b-a3b")
        self.assertEqual(match["matched_by"], "gguf_arch")
        match = catalog_lib.classify_card(cards, gguf_arch="qwen4exp")
        self.assertEqual(match["card_id"], "qwen4-35b-a3b")
        match = catalog_lib.classify_card(
            cards, gguf_arch="inkling2", filename="Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf"
        )
        self.assertEqual(match["card_id"], "inkling-2-mini")
        match = catalog_lib.classify_card(
            cards, gguf_arch="gemma4", filename="gemma-4-12b-it-Q4_K_M.gguf"
        )
        self.assertEqual(match["card_id"], "gemma-4-12b")
        # Filename fallback and case-insensitivity.
        match = catalog_lib.classify_card(
            cards, filename="DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw.bin"
        )
        self.assertEqual(match["card_id"], "deepseek-v4-flash")
        self.assertEqual(match["matched_by"], "filename_pattern")
        match = catalog_lib.classify_card(
            cards, config_arch=["Qwen3ASRForConditionalGeneration"]
        )
        self.assertEqual(match["card_id"], "qwen3-asr-1.7b")
        self.assertEqual(match["matched_by"], "config_arch")
        self.assertIsNone(
            catalog_lib.classify_card(cards, filename="totally-unknown-model.gguf")
        )
        self.assertTrue(catalog_lib.wildcard_match("*Flash-Next*", "foo-flash-next.gguf"))
        self.assertFalse(catalog_lib.wildcard_match("*Flash-Next*", "Qwen4.gguf"))

    def test_quant_token_normalization_and_advisory(self):
        self.assertEqual(
            catalog_lib.normalize_quant_token("UD-Q4_K_XL"), "q4_k_xl"
        )
        self.assertEqual(catalog_lib.normalize_quant_token("Q4_K_M"), "q4_k_m")
        self.assertTrue(catalog_lib.quant_token_matches("Q4_K_M", "Q4_K"))
        self.assertTrue(catalog_lib.quant_token_matches("UD-Q4_K_XL", "Q4_K"))
        self.assertTrue(catalog_lib.quant_token_matches("ROCmFP4-FAST", "ROCmFP4_FAST"))
        self.assertFalse(catalog_lib.quant_token_matches("Q8_0", "Q4_K"))

        # Flash-Next / Qwen4 dense Q4_K -> Q8_0 memory growth warning.
        flash_adv = catalog_lib.quant_advisory(
            self.cards_by_id["qwen3.8-flash-next"],
            self.profiles,
            "UD-Q4_K_XL",
        )
        self.assertEqual(flash_adv["status"], "conversion")
        self.assertTrue(flash_adv["accepted"])
        convs = {
            (c["scope"], c["from"], c["to"]): c for c in flash_adv["conversions"]
        }
        self.assertIn(("dense", "Q4_K", "Q8_0"), convs)
        self.assertAlmostEqual(
            convs[("dense", "Q4_K", "Q8_0")]["memory_growth_factor"],
            8.5 / 4.5,
            places=4,
        )
        self.assertTrue(any("1.889x" in w for w in flash_adv["warnings"]))

        qwen27 = catalog_lib.quant_advisory(
            self.cards_by_id["qwen3.8-27b"], self.profiles, "UD-Q4_K_XL"
        )
        self.assertEqual(qwen27["status"], "compatible")
        self.assertEqual(qwen27["conversions"], [])
        self.assertTrue(qwen27["accepted"])
        self.assertTrue(qwen27["certified"])

        qwen4 = catalog_lib.quant_advisory(
            self.cards_by_id["qwen4-35b-a3b"],
            self.profiles,
            "UD-Q4_K_XL",
            observed_types=["Q4_K", "IQ4_XS"],
        )
        scoped = {(c["scope"], c["from"], c["to"]) for c in qwen4["conversions"]}
        self.assertIn(("dense", "Q4_K", "Q8_0"), scoped)
        self.assertIn(("experts", "IQ4_XS", "Q4_0"), scoped)
        self.assertEqual(qwen4["status"], "conversion")

        # gpt-oss 2880-wide expert restriction is a warning without tensor-role
        # evidence and only definite incompatibility when an expert tensor
        # violates row-width geometry.
        gpt = catalog_lib.quant_advisory(
            self.cards_by_id["gpt-oss-20b"], self.profiles, "Q4_K_M"
        )
        self.assertEqual(gpt["status"], "conversion")
        self.assertTrue(gpt["certified"])
        self.assertTrue(any("2880" in w for w in gpt["warnings"]))
        self.assertTrue(any("MXFP4" in w for w in gpt["warnings"]))
        gpt_inventory = catalog_lib.quant_advisory(
            self.cards_by_id["gpt-oss-20b"],
            self.profiles,
            "Q4_K_M",
            observed_types=["Q4_K", "MXFP4"],
        )
        self.assertNotEqual(gpt_inventory["status"], "incompatible")
        gpt_expert = catalog_lib.quant_advisory(
            self.cards_by_id["gpt-oss-20b"],
            self.profiles,
            "Q4_K_M",
            observed_types=["Q4_K", "MXFP4"],
            observed_tensors=[
                {
                    "name": "blk.0.ffn_gate_exps.weight",
                    "type": "Q4_K",
                    "ne": [2880, 2880],
                }
            ],
        )
        self.assertEqual(gpt_expert["status"], "incompatible")
        gpt_dense = catalog_lib.quant_advisory(
            self.cards_by_id["gpt-oss-20b"],
            self.profiles,
            "Q4_K_M",
            observed_types=["Q4_K", "MXFP4"],
            observed_tensors=[
                {"name": "blk.0.attn_q.weight", "type": "Q4_K", "ne": [2880, 2880]},
                {
                    "name": "blk.0.ffn_gate_exps.weight",
                    "type": "MXFP4",
                    "ne": [2880, 2880],
                },
            ],
        )
        self.assertNotEqual(gpt_dense["status"], "incompatible")

        # Inkling dense BF16 -> F16 conversion vs native Q8_0 compatibility.
        ink_bf16 = catalog_lib.quant_advisory(
            self.cards_by_id["inkling-2-mini"], self.profiles, "BF16"
        )
        self.assertEqual(ink_bf16["status"], "conversion")
        self.assertTrue(ink_bf16["accepted"])
        self.assertTrue(
            any(
                c["scope"] == "dense"
                and c["from"] == "BF16"
                and c["to"] == "F16"
                and c["memory_growth_factor"] == 1.0
                for c in ink_bf16["conversions"]
            )
        )
        ink_q8 = catalog_lib.quant_advisory(
            self.cards_by_id["inkling-2-mini"], self.profiles, "Q8_0"
        )
        self.assertEqual(ink_q8["status"], "compatible")
        self.assertTrue(ink_q8["accepted"])
        self.assertEqual(ink_q8["conversions"], [])

        # Inkling observed inventory overrides filename-label inference.
        ink = catalog_lib.quant_advisory(
            self.cards_by_id["inkling-2-mini"],
            self.profiles,
            "UD-Q4_K_M",
            observed_types=["NVFP4"],
        )
        ink_scope = {(c["scope"], c["from"], c["to"]) for c in ink["conversions"]}
        self.assertIn(("experts", "NVFP4", "Q4_0"), ink_scope)
        self.assertNotIn(("experts", "Q4_K", "Q8_0"), ink_scope)
        ink_full = catalog_lib.quant_advisory(
            self.cards_by_id["inkling-2-mini"],
            self.profiles,
            "UD-Q4_K_M",
            observed_types=["NVFP4", "Q8_0", "F32", "BF16"],
        )
        ink_full_scope = {
            (c["scope"], c["from"], c["to"]) for c in ink_full["conversions"]
        }
        self.assertIn(("experts", "NVFP4", "Q4_0"), ink_full_scope)
        self.assertNotIn(("experts", "Q4_K", "Q8_0"), ink_full_scope)
        self.assertTrue(any("F16" in note for note in ink["profile_notes"]))
        # Tensor-role evidence keeps native expert types out of dense conversions.
        qwen4_roles = catalog_lib.quant_advisory(
            self.cards_by_id["qwen4-35b-a3b"],
            self.profiles,
            observed_types=["BF16", "Q4_K"],
            observed_tensors=[
                {"name": "blk.0.attn_q.weight", "type": "BF16", "ne": [4096, 4096]},
                {
                    "name": "blk.0.ffn_gate_exps.weight",
                    "type": "Q4_K",
                    "ne": [2880, 2880],
                },
            ],
        )
        self.assertEqual(qwen4_roles["conversions"], [])

        # Unprofiled card is explicit unknown, not fabricated compatibility.
        unknown = catalog_lib.quant_advisory(
            self.cards_by_id["qwen2.5-14b"], self.profiles, "Q4_K_M"
        )
        self.assertEqual(unknown["status"], "unprofiled")
        self.assertIsNone(unknown["accepted"])

    def test_schema_parity(self):
        card_schema = json.loads(
            (REPO_ROOT / "schemas" / "model-card.schema.json").read_text()
        )
        self.assertEqual(card_schema["$id"], "strixd.model-card.v1")
        self.assertIs(card_schema["additionalProperties"], False)
        self.assertEqual(set(card_schema["required"]), catalog_lib.CARD_REQUIRED_KEYS)
        self.assertEqual(
            set(card_schema["properties"]),
            catalog_lib.CARD_REQUIRED_KEYS | catalog_lib.CARD_OPTIONAL_KEYS,
        )
        props = card_schema["properties"]
        self.assertEqual(set(props["match"]["properties"]), catalog_lib.MATCH_KEYS)
        pattern_item = props["match"]["properties"]["filename_patterns"]["items"]
        self.assertEqual(pattern_item["minLength"], 1)
        compiled = re.compile(pattern_item["pattern"])
        for card in self.cards:
            for pattern in card["match"]["filename_patterns"]:
                self.assertIsNotNone(compiled.search(pattern), pattern)
        self.assertIsNotNone(compiled.search("*Qwen3.5-4B*"))
        self.assertIsNone(compiled.search("model?[x]{y}"))
        self.assertEqual(
            set(props["huggingface"]["properties"]), catalog_lib.HUGGINGFACE_KEYS
        )
        self.assertEqual(
            set(props["quant_formats"]["properties"]), catalog_lib.QUANT_FORMATS_KEYS
        )
        self.assertEqual(set(props["task"]["enum"]), catalog_lib.TASKS)
        self.assertEqual(
            set(props["backends"]["items"]["enum"]), catalog_lib.BACKENDS
        )
        self.assertEqual(
            set(props["speculative"]["items"]["enum"]),
            catalog_lib.SPECULATIVE_KINDS,
        )
        self.assertEqual(set(props["kv_cache"]["items"]["enum"]), catalog_lib.KV_MODES)
        self.assertEqual(
            set(card_schema["$defs"]["Evidence"]["properties"]),
            catalog_lib.EVIDENCE_KEYS,
        )
        evidence_def = card_schema["$defs"]["Evidence"]
        self.assertEqual(
            evidence_def["if"]["properties"]["status"]["const"], "measured"
        )
        self.assertEqual(evidence_def["then"]["required"], ["measured_on"])
        self.assertEqual(set(props["license"]["properties"]), catalog_lib.LICENSE_KEYS)
        self.assertEqual(
            set(props["provenance"]["properties"]), catalog_lib.CARD_PROVENANCE_KEYS
        )
        manifest_schema = json.loads(
            (REPO_ROOT / "schemas" / "artifact-manifest.schema.json").read_text()
        )
        self.assertEqual(
            set(manifest_schema["properties"]),
            catalog_lib.MANIFEST_REQUIRED_KEYS | {"notes"},
        )
        self.assertEqual(
            set(manifest_schema["properties"]["license"]["properties"]),
            catalog_lib.MANIFEST_LICENSE_KEYS,
        )
        provenance_schema = json.loads(
            (REPO_ROOT / "schemas" / "recipe-provenance.schema.json").read_text()
        )
        self.assertEqual(
            set(provenance_schema["$defs"]["Source"]["properties"]),
            catalog_lib.PROVENANCE_SOURCE_REQUIRED_KEYS
            | catalog_lib.PROVENANCE_SOURCE_OPTIONAL_KEYS,
        )
        quant_schema = json.loads(
            (REPO_ROOT / "schemas" / "quant-profiles.schema.json").read_text()
        )
        self.assertEqual(quant_schema["$id"], "strixd.quant-profiles.v1")


class CatalogDriftDetectionTests(unittest.TestCase):
    def _mutated_errors(self, mutate):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _copy_catalog_tree(root)
            mutate(root)
            errors, _warnings, _data = catalog_lib.validate_catalog(root)
            return errors

    def test_missing_card_field_duplicate_subdir_and_id(self):
        def mutate_missing(root):
            path = root / "catalog" / "model-cards.json"
            doc = json.loads(path.read_text())
            del doc["cards"][0]["mmproj"]
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_missing)
        self.assertTrue(
            any("missing required key" in err and "mmproj" in err for err in errors)
        )

        def mutate_subdir(root):
            path = root / "catalog" / "model-cards.json"
            doc = json.loads(path.read_text())
            doc["cards"][1]["default_subdir"] = doc["cards"][0]["default_subdir"]
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_subdir)
        self.assertTrue(any("duplicates card" in err for err in errors))

        def mutate_id(root):
            path = root / "catalog" / "model-cards.json"
            doc = json.loads(path.read_text())
            doc["cards"][1]["id"] = doc["cards"][0]["id"]
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_id)
        self.assertTrue(any("duplicates card id" in err for err in errors))

    def test_unknown_profile_missing_provenance_and_unlabelled_license(self):
        def mutate_profile(root):
            path = root / "catalog" / "model-cards.json"
            doc = json.loads(path.read_text())
            doc["cards"][0]["quant_profile"] = "does-not-exist"
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_profile)
        self.assertTrue(any("unknown profile" in err for err in errors))

        def mutate_provenance(root):
            path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(path.read_text())
            doc["recipes"] = doc["recipes"][1:]
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_provenance)
        self.assertTrue(any("has no provenance entry" in err for err in errors))

        def mutate_license(root):
            path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(path.read_text())
            doc["recipes"][0]["sources"][0]["license"] = ""
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_license)
        self.assertTrue(any("license" in err for err in errors))

        def mutate_manifest_hash(root):
            path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(path.read_text())
            for entry in doc["recipes"]:
                for source in entry["sources"]:
                    if source.get("manifest_sha256"):
                        source["manifest_sha256"] = "a" * 64
                        path.write_text(json.dumps(doc))
                        return
            raise AssertionError("no manifest binding found")

        errors = self._mutated_errors(mutate_manifest_hash)
        self.assertTrue(
            any("manifest_sha256 does not match" in err for err in errors)
        )

    def test_docs_drift_gate_and_write_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _copy_catalog_tree(root)
            # Mutate catalog data without regenerating generated docs.
            path = root / "catalog" / "model-cards.json"
            doc = json.loads(path.read_text())
            doc["cards"][0]["status"] = "experimental"
            path.write_text(json.dumps(doc))
            errors, _warnings, _data = catalog_lib.validate_catalog(root)
            self.assertEqual(errors, [])
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate-catalog.py"),
                    "--root",
                    str(root),
                    "--check",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("docs/MODEL_CATALOG.md is stale", proc.stderr)
            # Regenerate docs and re-check.
            write_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate-catalog.py"),
                    "--root",
                    str(root),
                    "--write-docs",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(write_proc.returncode, 0, write_proc.stderr)
            check_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate-catalog.py"),
                    "--root",
                    str(root),
                    "--check",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(check_proc.returncode, 0, check_proc.stderr)
            self.assertIn(
                "`qwen3.8-flash-next` | chat | gguf | qwen3moe, qwen3_next | gpu_hip | mtp | q8, f16, k8v4, k4v8, q4 | yes | experimental",
                (root / "docs" / "MODEL_CATALOG.md").read_text(),
            )

    def test_evidence_measured_on_conditional(self):
        card = json.loads(json.dumps(self._real_card("qwen3.5-4b")))
        profiles = {
            profile["id"]: profile for profile in self._real_profiles()
        }
        card["evidence"] = {"status": "measured"}
        errors = catalog_lib.validate_card(card, "card", profiles)
        self.assertTrue(any("measured_on is required" in err for err in errors))
        card["evidence"] = {"status": "measured", "measured_on": "2026-12-27"}
        self.assertEqual(catalog_lib.validate_card(card, "card", profiles), [])
        card["evidence"] = {"status": "unmeasured"}
        self.assertEqual(catalog_lib.validate_card(card, "card", profiles), [])

    def _real_card(self, card_id: str) -> dict:
        doc = json.loads(
            (REPO_ROOT / "catalog" / "model-cards.json").read_text()
        )
        return next(card for card in doc["cards"] if card["id"] == card_id)

    def _real_profiles(self) -> list[dict]:
        doc = json.loads(
            (REPO_ROOT / "catalog" / "quant-profiles.json").read_text()
        )
        return doc["profiles"]

    def test_malformed_field_types_produce_diagnostics_not_tracebacks(self):
        def mutate(root):
            cards_path = root / "catalog" / "model-cards.json"
            cards_doc = json.loads(cards_path.read_text())
            card = cards_doc["cards"][0]
            card["task"] = []
            card["format"] = {}
            card["status"] = []
            card["recommended_backend"] = []
            card["backends"] = [["gpu_hip"]]
            card["speculative"] = [["mtp"]]
            card["kv_cache"] = [["f16"]]
            card["certified_quants"] = {"Q8_0": True}
            cards_path.write_text(json.dumps(cards_doc))
            profiles_path = root / "catalog" / "quant-profiles.json"
            profiles_doc = json.loads(profiles_path.read_text())
            profiles_doc["formats"] = None
            profiles_doc["profiles"] = None
            profiles_path.write_text(json.dumps(profiles_doc))
            prov_path = root / "catalog" / "recipe-provenance.json"
            prov_doc = json.loads(prov_path.read_text())
            source = prov_doc["recipes"][0]["sources"][0]
            source["uri"] = 123
            source["kind"] = "generated"
            source["manifest"] = []
            prov_doc["recipes"][1]["sources"] = None
            prov_path.write_text(json.dumps(prov_doc))

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _copy_catalog_tree(root)
            mutate(root)
            errors, _warnings, _data = catalog_lib.validate_catalog(root)
            self.assertTrue(errors)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate-catalog.py"),
                    "--root",
                    str(root),
                    "--check",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertNotIn("Traceback", proc.stdout)

    def test_quant_profile_zero_geometry_and_malformed_types(self):
        def mutate(root):
            path = root / "catalog" / "quant-profiles.json"
            doc = json.loads(path.read_text())
            fmt = doc["formats"][0]
            fmt["block_elements"] = 0
            fmt["block_bytes"] = 1
            fmt["bpw"] = 16.0
            doc["formats"][1]["ggml_type"] = []
            for profile in doc["profiles"]:
                if profile["id"] == "flash_next":
                    profile["status"] = []
                    profile["dense"]["converted"][0]["scope"] = []
                    profile["dense"]["converted"][0]["trigger"] = []
            path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate)
        self.assertTrue(
            any("block_elements must be positive" in err for err in errors)
        )
        self.assertTrue(
            any("ggml_type must be a non-negative integer" in err for err in errors)
        )
        self.assertTrue(any("status must be" in err for err in errors))
        self.assertTrue(any("scope must be" in err for err in errors))
        self.assertTrue(any("trigger must be" in err for err in errors))

    def test_observed_revision_must_match_manifest(self):
        def mutate(root):
            path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(path.read_text())
            for entry in doc["recipes"]:
                for source in entry["sources"]:
                    if source.get("manifest") and source.get("observed_revision"):
                        source["observed_revision"] = "b" * 40
                        path.write_text(json.dumps(doc))
                        return
            raise AssertionError("no manifest-bound source found")

        errors = self._mutated_errors(mutate)
        self.assertTrue(
            any(
                "observed_revision" in err and "manifest revision" in err
                for err in errors
            )
        )

    def test_bound_artifact_sha256_must_match_recipe_digest(self):
        cases = [
            (
                "project-maya/ling-3.2-air-maya-s",
                "Ling-3.2-air-Maya-S-IQ2_XXS.gguf",
                "artifact",
            ),
            (
                "project-maya/ling-3.2-air-maya-s",
                "Ling-3.2-air-mmproj-BF16.gguf",
                "vision",
            ),
            (
                "gufo/qwen4-35b-a3b-dflash2",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
                "drafter",
            ),
        ]
        for recipe_id, suffix, label in cases:
            with self.subTest(location=label):
                def mutate(root, recipe_id=recipe_id, suffix=suffix):
                    path = root / "catalog" / "recipe-provenance.json"
                    doc = json.loads(path.read_text())
                    changed = False
                    for entry in doc["recipes"]:
                        if entry["id"] != recipe_id:
                            continue
                        for source in entry["sources"]:
                            if source["uri"].endswith(suffix):
                                source["bound_artifact_sha256"] = "b" * 64
                                changed = True
                    if not changed:
                        raise AssertionError("source not found")
                    path.write_text(json.dumps(doc))

                errors = self._mutated_errors(mutate)
                self.assertTrue(
                    any(
                        "bound_artifact_sha256 does not match recipe digest" in err
                        for err in errors
                    ),
                    errors[:10],
                )

        def mutate_overlay(root):
            recipe_path = root / "recipes" / "gufo" / "default-chat.toml"
            recipe_path.write_text(
                recipe_path.read_text()
                + '\n[[overlays]]\nsource = "hf://gufo-org/default-chat/overlay.gguf"\n'
                + 'sha256 = "' + "e" * 64 + '"\n'
            )
            prov_path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(prov_path.read_text())
            for entry in doc["recipes"]:
                if entry["id"] == "gufo/default-chat":
                    entry["sources"].append(
                        {
                            "uri": "hf://gufo-org/default-chat/overlay.gguf",
                            "kind": "hf",
                            "license": "unknown",
                            "gated": "unknown",
                            "requires_acceptance": "unknown",
                            "verified_on": "2026-12-27",
                            "repo": "gufo-org/default-chat",
                            "path": "overlay.gguf",
                            "bound_artifact_sha256": "f" * 64,
                        }
                    )
            prov_path.write_text(json.dumps(doc))

        errors = self._mutated_errors(mutate_overlay)
        self.assertTrue(
            any(
                "bound_artifact_sha256 does not match recipe digest" in err
                for err in errors
            ),
            errors[:10],
        )

    def test_hf_uri_must_match_repo_and_path(self):
        def mutate(root):
            path = root / "catalog" / "recipe-provenance.json"
            doc = json.loads(path.read_text())
            for entry in doc["recipes"]:
                if entry["id"] != "crucible-strix-halo/deepseek-v4.1-flash-exl3":
                    continue
                for source in entry["sources"]:
                    if source.get("path") is None and source.get("manifest"):
                        source["path"] = "config.json"
                        source.pop("manifest", None)
                        source.pop("manifest_sha256", None)
                        path.write_text(json.dumps(doc))
                        return
            raise AssertionError("DeepSeek repo-level source not found")

        errors = self._mutated_errors(mutate)
        self.assertTrue(
            any("does not match uri path" in err for err in errors), errors[:10]
        )
        self.assertTrue(
            any("repo-level multi-file source needs a manifest" in err for err in errors),
            errors[:10],
        )

    def test_cli_reports_validation_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _copy_catalog_tree(root)
            path = root / "catalog" / "quant-profiles.json"
            doc = json.loads(path.read_text())
            doc["profiles"][0]["dense"]["native"].append(
                doc["profiles"][0]["dense"]["native"][0]
            )  # duplicate entry
            path.write_text(json.dumps(doc))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate-catalog.py"),
                    "--root",
                    str(root),
                    "--check",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL", proc.stderr)

    def test_dropped_recipe_toml_fails_catalog_validation(self):
        def mutate(root):
            (
                root
                / "recipes"
                / "project-maya"
                / "qwen4-35b-a3b.toml"
            ).unlink()

        errors = self._mutated_errors(mutate)
        self.assertTrue(
            any(
                "references unknown recipe id" in err
                and "project-maya/qwen4-35b-a3b" in err
                for err in errors
            ),
            errors[:10],
        )


class CatalogTaskMappingTests(unittest.TestCase):
    def _link_errors(
        self, recipe_task: str | None, card_task: str
    ) -> tuple[list[str], list[str]]:
        recipe = {"id": "test/recipe"}
        if recipe_task is not None:
            recipe["task"] = recipe_task
        recipes = {"test/recipe": recipe}
        cards = [{"id": "test-card", "task": card_task, "recipe_ids": ["test/recipe"]}]
        errors: list[str] = []
        warnings: list[str] = []
        catalog_lib._validate_recipe_links(cards, recipes, errors, warnings)
        return errors, warnings

    def test_every_recipe_task_maps_to_compatible_card_tasks(self):
        compatible = (
            ("llm", "chat"),
            ("llm", "chat_vision"),
            ("embedding", "embedding"),
            ("rerank", "reranking"),
            ("asr", "asr"),
            ("tts", "tts"),
            ("decision", "decide"),
            ("image", "image_generation"),
        )
        self.assertEqual(
            catalog_lib.RECIPE_TASKS,
            {recipe_task for recipe_task, _card_task in compatible},
        )
        for recipe_task, card_task in compatible:
            with self.subTest(recipe_task=recipe_task, card_task=card_task):
                errors, warnings = self._link_errors(recipe_task, card_task)
                self.assertEqual([], errors)
                self.assertEqual([], warnings)

    def test_omitted_recipe_task_defaults_to_llm(self):
        errors, warnings = self._link_errors(None, "chat")
        self.assertEqual([], errors)
        self.assertEqual([], warnings)
        errors, _warnings = self._link_errors(None, "embedding")
        self.assertTrue(
            any(
                "incompatible" in err and "'embedding'" in err for err in errors
            ),
            errors,
        )

    def test_mismatched_and_unmapped_card_tasks(self):
        errors, _warnings = self._link_errors("embedding", "chat")
        self.assertTrue(
            any("incompatible" in err for err in errors), errors
        )
        for card_task in ("video_generation", "ocr"):
            with self.subTest(card_task=card_task):
                errors, warnings = self._link_errors("llm", card_task)
                self.assertEqual([], errors)
                self.assertTrue(
                    any("no strixd RecipeTask mapping yet" in warn for warn in warnings),
                    warnings,
                )


class CatalogPathContainmentTests(unittest.TestCase):
    def test_relative_paths_escaping_cwd_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp).resolve()
            work = base / "work"
            work.mkdir()
            nested = work / "nested"
            nested.mkdir()
            outside = base / "outside.json"
            outside.write_text('{"secret": true}', encoding="utf-8")
            (work / "inside.json").write_text('{"inside": true}', encoding="utf-8")
            os.symlink("../outside.json", work / "escape-link.json")
            old_cwd = pathlib.Path.cwd()
            os.chdir(work)
            try:
                self.assertEqual(
                    {"inside": True}, catalog_lib.load_json("inside.json")
                )
                self.assertEqual(
                    {"inside": True},
                    catalog_lib.load_json("nested/../inside.json"),
                )
                for raw in (
                    "../outside.json",
                    "nested/../../outside.json",
                    "escape-link.json",
                ):
                    with self.subTest(raw=raw):
                        with self.assertRaises(ValueError) as caught:
                            catalog_lib.load_json(raw)
                        self.assertIn("escapes current directory", str(caught.exception))
                        with self.assertRaises(ValueError):
                            catalog_lib._resolve_path(raw)
                self.assertEqual(outside, catalog_lib._resolve_path(outside))
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
