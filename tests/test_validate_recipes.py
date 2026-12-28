#!/usr/bin/env python3
"""Validator tests for scripts/validate-recipes.py (stdlib unittest only).

The validator is loaded from its hyphenated filename via
``importlib.util.spec_from_file_location`` (same pattern as
``scripts/build-catalog.py._load_validator``), because it cannot be
imported as a normal module. CI runs plain ``python3`` on ubuntu-24.04
with no pytest/jsonschema guarantee, so these tests use only the
standard library.

Fixture SHA-256 values below are format fixtures (e.g. ``"a" * 64``)
for exercising the validator grammar only; they are not model digests
and must never be copied into a real Recipe.
"""

import copy
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VALIDATOR_PATH = REPO_ROOT / "scripts" / "validate-recipes.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_recipes", VALIDATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load validator from {VALIDATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def _load_catalog_lib():
    path = REPO_ROOT / "scripts" / "catalog_lib.py"
    spec = importlib.util.spec_from_file_location("catalog_lib_seam_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load catalog_lib from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


catalog_lib = _load_catalog_lib()

SHA64_LOWER = "a" * 64
SHA64_UPPER = "A" * 64
SHA40_HEX = "0123456789abcdef0123456789abcdef01234567"


def valid_recipe() -> dict:
    """Return a fresh minimal valid Recipe dict on every call."""
    return {
        "schema": "strixd.recipe.v2",
        "id": "llama-cpp/minimal-test",
        "name": "Minimal Test Recipe",
        "engine": "llama-cpp",
        "memory": {"estimated_ram_gib": 16.0, "min_host_ram_gib": 32},
        "artifacts": [
            {
                "kind": "weights",
                "tier": "model_dir",
                "source": "hf://example-org/minimal-test/model.gguf",
            }
        ],
    }


def full_featured_recipe() -> dict:
    """Return a fresh valid Recipe exercising every optional field."""
    recipe = valid_recipe()
    recipe.update(
        {
            "revision": "4.05bpw_h6_ng6",
            "sha256": SHA64_LOWER,
            "overlays": [
                {
                    "tier": "nvme_tier_dir",
                    "source": "hf://example-org/minimal-test/overlay.bin",
                    "revision": "art/1.0",
                    "sha256": SHA64_LOWER,
                }
            ],
            "drafter": {
                "tier": "model_dir",
                "source": "hf://example-org/minimal-test/drafter.gguf",
                "revision": SHA40_HEX,
                "sha256": SHA64_LOWER,
            },
            "vision": {
                "tier": "model_dir",
                "source": "hf://example-org/minimal-test/vision.gguf",
                "sha256": None,
            },
        }
    )
    recipe["artifacts"][0]["revision"] = "4.05bpw_h6_ng6"
    recipe["artifacts"][0]["sha256"] = SHA64_UPPER
    return recipe


def recipe_path(
    engine: str = "llama-cpp", slug: str = "minimal-test.toml"
) -> pathlib.Path:
    return REPO_ROOT / "recipes" / engine / slug


def validate(data: dict, path: pathlib.Path | None = None) -> list[str]:
    return validator.validate_recipe(path or recipe_path(), data, root=REPO_ROOT)


def valid_tune() -> dict:
    """Return a fresh minimal valid Tune dict (engine absent = any Engine)."""
    return {
        "schema": "strixd.tune.v1",
        "id": "llama-cpp-minimal-test",
        "name": "Minimal Test Tune",
        "context_length": 131072,
    }


def full_tune() -> dict:
    """Return a fresh valid Tune exercising every optional field."""
    tune = valid_tune()
    tune.update(
        {
            "engine": "llama-cpp",
            "launch": {"extra_args": ["--flash-attn", "on"], "sentinel": True},
            "vision": True,
            "speculation": True,
            "enable_thinking": True,
        }
    )
    return tune


def validate_tune_data(data: dict) -> list[str]:
    return validator.validate_tune(data)


def minimal_toml(recipe_id: str, engine: str) -> str:
    slug = recipe_id.split("/", 1)[1] if "/" in recipe_id else "recipe"
    return textwrap.dedent(
        f"""\
        schema = "strixd.recipe.v2"
        id = "{recipe_id}"
        name = "Test Recipe {slug}"
        engine = "{engine}"

        [memory]
        estimated_ram_gib = 16.0
        min_host_ram_gib = 32

        [[artifacts]]
        kind = "weights"
        tier = "model_dir"
        source = "hf://example-org/minimal-test/model.gguf"
        """
    )


def minimal_tune_toml(
    tune_id: str,
    context_length: int = 131072,
    extra_args: str = "[]",
    extra_top: str = "",
) -> str:
    return textwrap.dedent(
        f"""\
        schema = "strixd.tune.v1"
        id = "{tune_id}"
        name = "Test Tune {tune_id}"
        context_length = {context_length}
        {extra_top}
        [launch]
        extra_args = {extra_args}
        sentinel = false
        """
    )


class GoldenPassTests(unittest.TestCase):
    def test_minimal_valid_recipe_passes(self):
        self.assertEqual([], validate(valid_recipe()))

    def test_full_featured_valid_recipe_passes(self):
        self.assertEqual([], validate(full_featured_recipe()))

    def test_builder_returns_fresh_dict_each_call(self):
        first = valid_recipe()
        first["artifacts"][0]["tier"] = "bogus"
        first["memory"]["min_host_ram_gib"] = 0
        self.assertEqual([], validate(valid_recipe()))

    def test_uppercase_hex_sha256_accepted(self):
        recipe = valid_recipe()
        recipe["sha256"] = SHA64_UPPER
        recipe["artifacts"][0]["sha256"] = "A1B2" * 16
        self.assertEqual([], validate(recipe))

    def test_null_sha256_accepted(self):
        recipe = valid_recipe()
        recipe["sha256"] = None
        recipe["artifacts"][0]["sha256"] = None
        self.assertEqual([], validate(recipe))


class TaskGateTests(unittest.TestCase):
    def test_valid_tasks_pass(self):
        for task in ("llm", "embedding", "rerank", "tts", "asr", "decision", "image"):
            recipe = valid_recipe()
            recipe["task"] = task
            self.assertEqual([], validate(recipe), task)

    def test_seven_modality_tasks_match_schema_enum_and_catalog_map(self):
        schema = json.loads(
            (REPO_ROOT / "schemas" / "recipe.schema.json").read_text(encoding="utf-8")
        )
        recipe_task_enum = set(schema["$defs"]["RecipeTask"]["enum"])
        self.assertEqual(recipe_task_enum, validator.VALID_TASKS)
        self.assertEqual(recipe_task_enum, catalog_lib.RECIPE_TASKS)
        self.assertEqual(
            {
                "chat": {"llm"},
                "chat_vision": {"llm"},
                "embedding": {"embedding"},
                "reranking": {"rerank"},
                "asr": {"asr"},
                "tts": {"tts"},
                "image_generation": {"image"},
                "video_generation": set(),
                "decide": {"decision"},
                "ocr": set(),
            },
            catalog_lib.TASK_TO_RECIPE,
        )
        mapped_recipe_tasks = set().union(*catalog_lib.TASK_TO_RECIPE.values())
        self.assertEqual(catalog_lib.RECIPE_TASKS, mapped_recipe_tasks)
        for card_task, recipe_tasks in catalog_lib.TASK_TO_RECIPE.items():
            self.assertLessEqual(recipe_tasks, catalog_lib.RECIPE_TASKS, card_task)

    def test_invalid_task_value_fails(self):
        recipe = valid_recipe()
        recipe["task"] = "reranker"
        errors = validate(recipe)
        self.assertTrue(
            any("task must be one of" in error for error in errors),
            errors,
        )

    def test_non_string_task_fails(self):
        for bad in (1, True, ["embedding"], {"task": "rerank"}):
            recipe = valid_recipe()
            recipe["task"] = bad
            errors = validate(recipe)
            self.assertTrue(
                any("task must be one of" in error for error in errors),
                (bad, errors),
            )


class Sha256GateTests(unittest.TestCase):
    def assert_sha256_error(self, recipe: dict) -> None:
        errors = validate(recipe)
        self.assertTrue(
            any("sha256" in err for err in errors),
            f"expected sha256 error, got {errors!r}",
        )

    def test_wrong_length_sha256_fails(self):
        for label, value in (
            ("63 chars", "a" * 63),
            ("65 chars", "a" * 65),
            ("empty string", ""),
            ("short digest", "abc123"),
            ("trailing newline", "a" * 64 + "\n"),
        ):
            recipe = valid_recipe()
            recipe["sha256"] = value
            with self.subTest(case=label, value=value):
                self.assert_sha256_error(recipe)

    def test_non_hex_sha256_fails(self):
        for label, value in (
            ("non-hex g", "g" * 64),
            ("hex with z", "a" * 63 + "z"),
            ("punctuation", "!" * 64),
            ("non-string int", 1234567890),
            ("bool", True),
        ):
            recipe = valid_recipe()
            recipe["sha256"] = value
            with self.subTest(case=label, value=value):
                self.assert_sha256_error(recipe)

    def test_bad_artifact_sha256_fails(self):
        for value in ("a" * 63, "a" * 65, "g" * 64, 42):
            recipe = valid_recipe()
            recipe["artifacts"][0]["sha256"] = value
            with self.subTest(value=value):
                self.assert_sha256_error(recipe)

    def test_bad_component_sha256_fails(self):
        for key in ("drafter", "vision"):
            for value in ("a" * 63, "g" * 64):
                recipe = full_featured_recipe()
                recipe[key]["sha256"] = value
                with self.subTest(component=key, value=value):
                    self.assert_sha256_error(recipe)
        recipe = full_featured_recipe()
        recipe["overlays"][0]["sha256"] = "not-a-digest"
        with self.subTest(component="overlays[0]"):
            self.assert_sha256_error(recipe)


class RequiredNumericFieldTests(unittest.TestCase):
    def test_context_length_at_recipe_top_level_rejected_naming_tune(self):
        # S-26 slim break: context_length moved to strixd.tune.v1; the
        # recipe validator rejects it naming the replacement owner.
        for label, value in (
            ("zero", 0),
            ("negative", -1),
            ("float", 131072.0),
            ("fractional float", 1.5),
            ("bool", True),
            ("string", "131072"),
            ("null", None),
        ):
            recipe = valid_recipe()
            recipe["context_length"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        "context_length" in err and "strixd.tune.v1" in err
                        for err in errors
                    ),
                    errors,
                )
        recipe = valid_recipe()
        self.assertNotIn("context_length", recipe)
        self.assertEqual([], validate(recipe))

    def test_missing_min_host_ram_gib_fails(self):
        recipe = valid_recipe()
        del recipe["memory"]["min_host_ram_gib"]
        errors = validate(recipe)
        self.assertTrue(any("min_host_ram_gib" in err for err in errors), errors)

    def test_bad_min_host_ram_gib_fails(self):
        for label, value in (
            ("zero", 0),
            ("negative", -32),
            ("float", 32.0),
            ("fractional float", 32.5),
            ("bool", True),
            ("string", "32"),
            ("null", None),
        ):
            recipe = valid_recipe()
            recipe["memory"]["min_host_ram_gib"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any("min_host_ram_gib" in err for err in errors), errors
                )

    def test_bad_estimated_ram_gib_fails(self):
        import math

        for label, value in (
            ("zero", 0),
            ("zero float", 0.0),
            ("negative", -1.5),
            ("inf", math.inf),
            ("negative inf", -math.inf),
            ("nan", math.nan),
            ("bool", True),
            ("string", "16.0"),
        ):
            recipe = valid_recipe()
            recipe["memory"]["estimated_ram_gib"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any("estimated_ram_gib" in err for err in errors), errors
                )

    def test_missing_estimated_ram_gib_fails(self):
        recipe = valid_recipe()
        del recipe["memory"]["estimated_ram_gib"]
        errors = validate(recipe)
        self.assertTrue(any("estimated_ram_gib" in err for err in errors), errors)

    def test_missing_memory_table_fails(self):
        recipe = valid_recipe()
        del recipe["memory"]
        errors = validate(recipe)
        self.assertTrue(any("estimated_ram_gib" in err for err in errors), errors)

    def test_positive_int_estimated_ram_gib_accepted(self):
        recipe = valid_recipe()
        recipe["memory"]["estimated_ram_gib"] = 16
        self.assertEqual([], validate(recipe))


class UnknownKeyTests(unittest.TestCase):
    def test_unknown_top_level_keys_fail(self):
        for key in ("bogus", "backend", "quantization"):
            recipe = valid_recipe()
            recipe[key] = "unexpected"
            with self.subTest(key=key):
                errors = validate(recipe)
                self.assertTrue(
                    any("unknown key" in err and key in err for err in errors),
                    errors,
                )

    def test_unknown_memory_keys_fail(self):
        for key in ("vram_gib", "budget_gib", "headroom_gib"):
            recipe = valid_recipe()
            recipe["memory"][key] = 4
            with self.subTest(key=key):
                errors = validate(recipe)
                self.assertTrue(
                    any("memory" in err and "unknown key" in err for err in errors),
                    errors,
                )

    def test_unknown_artifact_and_component_keys_fail(self):
        cases = []

        recipe = valid_recipe()
        recipe["artifacts"][0]["filename"] = "model.gguf"
        cases.append(("artifact", recipe))

        recipe = full_featured_recipe()
        recipe["drafter"]["filename"] = "drafter.gguf"
        cases.append(("component", recipe))

        for label, mutated in cases:
            with self.subTest(area=label):
                errors = validate(mutated)
                self.assertTrue(any("unknown key" in err for err in errors), errors)

    def test_tune_keys_at_recipe_top_level_rejected_naming_tune(self):
        for key, value in (
            ("context_length", 131072),
            ("launch", {"extra_args": [], "sentinel": False}),
            ("tune_ref", "llama-cpp-minimal-test"),
            ("speculation", True),
            ("enable_thinking", True),
            ("vision", True),
        ):
            recipe = valid_recipe()
            recipe[key] = value
            with self.subTest(key=key):
                errors = validate(recipe)
                self.assertTrue(
                    any(key in err and "strixd.tune.v1" in err for err in errors),
                    errors,
                )


class IdEngineDirectoryTests(unittest.TestCase):
    def test_id_engine_prefix_mismatch_fails(self):
        for recipe_id in ("gufo/minimal-test", "libosmos/minimal-test"):
            recipe = valid_recipe()
            recipe["id"] = recipe_id
            with self.subTest(recipe_id=recipe_id):
                errors = validate(recipe)
                self.assertTrue(
                    any("must match engine" in err for err in errors), errors
                )

    def test_malformed_id_fails(self):
        for label, recipe_id in (
            ("no slash", "minimal-test"),
            ("empty slug", "llama-cpp/"),
            ("empty prefix", "/minimal-test"),
            ("uppercase slug", "llama-cpp/Minimal-Test"),
            ("extra segment", "llama-cpp/minimal/test"),
            ("leading dash slug", "llama-cpp/-minimal"),
            ("whitespace", "llama-cpp/minimal test"),
        ):
            recipe = valid_recipe()
            recipe["id"] = recipe_id
            with self.subTest(case=label, recipe_id=recipe_id):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        "id must be" in err or "missing or invalid" in err
                        for err in errors
                    ),
                    errors,
                )

    def test_missing_or_empty_id_and_name_fail(self):
        for key in ("id", "name", "engine"):
            for mutation in ("missing", "empty", "non-string"):
                recipe = valid_recipe()
                if mutation == "missing":
                    del recipe[key]
                elif mutation == "empty":
                    recipe[key] = ""
                else:
                    recipe[key] = 123
                with self.subTest(key=key, mutation=mutation):
                    errors = validate(recipe)
                    self.assertTrue(any(key in err for err in errors), errors)

    def test_wrong_schema_value_fails(self):
        for value in ("strixd.recipe.v1", "", None, 1):
            recipe = valid_recipe()
            recipe["schema"] = value
            with self.subTest(value=value):
                errors = validate(recipe)
                self.assertTrue(any("schema" in err for err in errors), errors)

    def test_invalid_engine_fails(self):
        for engine in ("vllm", "llama_cpp", "LLAMA-CPP", "", "llamacpp"):
            recipe = valid_recipe()
            recipe["engine"] = engine
            with self.subTest(engine=engine):
                errors = validate(recipe, path=recipe_path(engine="llama-cpp"))
                self.assertTrue(any("invalid engine" in err for err in errors), errors)

    def test_recipe_in_wrong_engine_directory_fails(self):
        data = valid_recipe()
        for wrong_engine in ("gufo", "libosmos", "project-maya"):
            with self.subTest(directory_engine=wrong_engine):
                path = REPO_ROOT / "recipes" / wrong_engine / "minimal-test.toml"
                errors = validator.validate_recipe(path, data, root=REPO_ROOT)
                self.assertTrue(
                    any("must live under recipes/llama-cpp/" in err for err in errors),
                    errors,
                )

    def test_recipe_in_correct_engine_directory_passes(self):
        self.assertEqual([], validate(valid_recipe()))


class RevisionGateTests(unittest.TestCase):
    def test_valid_revisions_accepted(self):
        for revision in ("4.05bpw_h6_ng6", "art/1.0", SHA40_HEX, "main", "v1.2.3"):
            recipe = valid_recipe()
            recipe["revision"] = revision
            with self.subTest(revision=revision):
                self.assertEqual([], validate(recipe))

    def test_bad_revisions_fail_at_top_level(self):
        bad = (
            ("empty", ""),
            ("double dot", "a..b"),
            ("trailing dot", "release."),
            ("lock suffix", "branch.lock"),
            ("slash lock suffix", "art/branch.lock"),
            ("whitespace inside", "has space"),
            ("leading whitespace", " main"),
            ("trailing whitespace", "main "),
            ("tab", "ma\tin"),
            ("non-string int", 123),
            ("non-string bool", True),
            ("null", None),
            ("leading dash", "-branch"),
            ("leading dot", ".branch"),
            ("double slash", "a//b"),
            ("tilde", "a~b"),
            ("colon", "a:b"),
            ("at sign", "a@b"),
        )
        for label, revision in bad:
            recipe = valid_recipe()
            recipe["revision"] = revision
            with self.subTest(case=label, revision=revision):
                errors = validate(recipe)
                self.assertTrue(any("revision" in err for err in errors), errors)

    def test_bad_revisions_fail_at_artifact_and_component_level(self):
        for revision in ("", "a..b", "x.lock", "has space", 7):
            recipe = full_featured_recipe()
            recipe["artifacts"][0]["revision"] = revision
            with self.subTest(level="artifact", revision=revision):
                errors = validate(recipe)
                self.assertTrue(any("revision" in err for err in errors), errors)

            recipe = full_featured_recipe()
            recipe["drafter"]["revision"] = revision
            with self.subTest(level="drafter", revision=revision):
                errors = validate(recipe)
                self.assertTrue(any("revision" in err for err in errors), errors)


class SourceGateTests(unittest.TestCase):
    def test_bad_artifact_sources_fail(self):
        bad = (
            ("wrong scheme ftp", "ftp://example-org/model.gguf"),
            ("plain http", "http://example-org/model.gguf"),
            ("no scheme", "example-org/model.gguf"),
            ("empty hf remainder", "hf://"),
            ("empty https remainder", "https://"),
            ("empty local remainder", "local://"),
            ("whitespace inside", "hf://example org/model.gguf"),
            ("trailing whitespace", "hf://example-org/model.gguf "),
            ("leading whitespace", " hf://example-org/model.gguf"),
            ("empty string", ""),
            ("non-string int", 123),
            ("null", None),
        )
        for label, source in bad:
            recipe = valid_recipe()
            recipe["artifacts"][0]["source"] = source
            with self.subTest(case=label, source=source):
                errors = validate(recipe)
                self.assertTrue(any("source" in err for err in errors), errors)

    def test_all_allowed_source_schemes_pass(self):
        for source in (
            "hf://example-org/model.gguf",
            "https://example.com/model.gguf",
            "local:///models/model.gguf",
        ):
            recipe = valid_recipe()
            recipe["artifacts"][0]["source"] = source
            with self.subTest(source=source):
                self.assertEqual([], validate(recipe))

    def test_bad_component_source_fails(self):
        for key in ("drafter", "vision"):
            recipe = full_featured_recipe()
            recipe[key]["source"] = "ftp://example-org/blob"
            with self.subTest(component=key):
                errors = validate(recipe)
                self.assertTrue(any("source" in err for err in errors), errors)


class ArtifactGateTests(unittest.TestCase):
    def test_empty_or_missing_artifacts_fail(self):
        for label, mutate in (
            ("empty list", lambda r: r.update(artifacts=[])),
            ("missing", lambda r: r.pop("artifacts")),
            ("non-list string", lambda r: r.update(artifacts="weights")),
            ("non-list table", lambda r: r.update(artifacts={"kind": "weights"})),
        ):
            recipe = valid_recipe()
            mutate(recipe)
            with self.subTest(case=label):
                errors = validate(recipe)
                self.assertTrue(
                    any("artifacts must be" in err for err in errors), errors
                )

    def test_bad_artifact_tier_fails(self):
        for tier in ("cache_dir", "model-dir", "", "MODEL_DIR", None, 123):
            recipe = valid_recipe()
            recipe["artifacts"][0]["tier"] = tier
            with self.subTest(tier=tier):
                errors = validate(recipe)
                self.assertTrue(any(".tier" in err for err in errors), errors)

    def test_both_valid_tiers_pass(self):
        for tier in ("model_dir", "nvme_tier_dir"):
            recipe = valid_recipe()
            recipe["artifacts"][0]["tier"] = tier
            with self.subTest(tier=tier):
                self.assertEqual([], validate(recipe))

    def test_empty_artifact_kind_fails(self):
        for kind in ("", None, 123):
            recipe = valid_recipe()
            recipe["artifacts"][0]["kind"] = kind
            with self.subTest(kind=kind):
                errors = validate(recipe)
                self.assertTrue(any(".kind" in err for err in errors), errors)
        recipe = valid_recipe()
        del recipe["artifacts"][0]["kind"]
        errors = validate(recipe)
        self.assertTrue(any(".kind" in err for err in errors), errors)

    def test_non_table_artifact_fails(self):
        recipe = valid_recipe()
        recipe["artifacts"] = ["weights"]
        errors = validate(recipe)
        self.assertTrue(any("must be a table" in err for err in errors), errors)


class ComponentGateTests(unittest.TestCase):
    def test_non_list_overlays_fail(self):
        for overlays in (
            {"source": "hf://example-org/overlay.bin"},
            "overlay",
            123,
        ):
            recipe = full_featured_recipe()
            recipe["overlays"] = overlays
            with self.subTest(overlays=overlays):
                errors = validate(recipe)
                self.assertTrue(
                    any("overlays must be a list" in err for err in errors), errors
                )

    def test_non_table_components_fail(self):
        for key in ("drafter", "vision"):
            recipe = full_featured_recipe()
            recipe[key] = "hf://example-org/blob"
            with self.subTest(component=key):
                errors = validate(recipe)
                self.assertTrue(any("must be a table" in err for err in errors), errors)
        recipe = full_featured_recipe()
        recipe["overlays"] = ["not-a-table"]
        errors = validate(recipe)
        self.assertTrue(any("must be a table" in err for err in errors), errors)

    def test_bad_component_tier_fails(self):
        recipe = full_featured_recipe()
        recipe["vision"]["tier"] = "cache_dir"
        errors = validate(recipe)
        self.assertTrue(any("vision.tier" in err for err in errors), errors)

    def test_mutating_one_recipe_does_not_leak_into_another(self):
        mutated = copy.deepcopy(full_featured_recipe())
        mutated["memory"]["estimated_ram_gib"] = -1
        self.assertNotEqual([], validate(mutated))
        self.assertEqual([], validate(full_featured_recipe()))


class LoadAndValidateTreeTests(unittest.TestCase):
    def _write(self, root: pathlib.Path, rel: str, content: str) -> pathlib.Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_duplicate_id_reported_on_every_colliding_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            first = self._write(
                root,
                "recipes/llama-cpp/dup-a.toml",
                minimal_toml("llama-cpp/dup", "llama-cpp"),
            )
            second = self._write(
                root,
                "recipes/llama-cpp/dup-b.toml",
                minimal_toml("llama-cpp/dup", "llama-cpp"),
            )
            (
                _files,
                _data,
                errors_by_path,
                _tune_files,
                _tune_data,
                _tune_errors,
            ) = validator.load_and_validate(root)
            for path in (first, second):
                with self.subTest(path=path.name):
                    self.assertTrue(
                        any(
                            "duplicate id 'llama-cpp/dup'" in err
                            for err in errors_by_path.get(path, [])
                        ),
                        errors_by_path,
                    )

    def test_toml_parse_error_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bad = self._write(
                root,
                "recipes/llama-cpp/broken.toml",
                "this is = = not valid toml [[[",
            )
            good = self._write(
                root,
                "recipes/llama-cpp/good.toml",
                minimal_toml("llama-cpp/good", "llama-cpp"),
            )
            (
                files,
                data_by_path,
                errors_by_path,
                _tune_files,
                _tune_data,
                _tune_errors,
            ) = validator.load_and_validate(root)
            self.assertEqual(2, len(files))
            self.assertTrue(
                any("TOML parse error" in err for err in errors_by_path.get(bad, [])),
                errors_by_path,
            )
            self.assertNotIn(bad, data_by_path)
            self.assertEqual([], errors_by_path.get(good, []))

    def test_tree_with_distinct_valid_ids_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            self._write(
                root,
                "recipes/gufo/two.toml",
                minimal_toml("gufo/two", "gufo"),
            )
            (
                files,
                _data,
                errors_by_path,
                _tune_files,
                _tune_data,
                _tune_errors,
            ) = validator.load_and_validate(root)
            self.assertEqual(2, len(files))
            self.assertTrue(
                all(not errs for errs in errors_by_path.values()), errors_by_path
            )


class ContextAssumptionAdvisoryTests(unittest.TestCase):
    def test_absent_assumption_warns_but_does_not_fail(self):
        recipe = valid_recipe()
        self.assertEqual([], validate(recipe))
        warnings = validator.recipe_warnings(recipe)
        self.assertEqual(1, len(warnings), warnings)
        self.assertIn("absent", warnings[0])
        self.assertIn("memory.context_assumption", warnings[0])

    def test_below_context_length_warns_naming_both_numbers(self):
        # S-26 slim break: the Recipe no longer owns a context_length,
        # so a valid context_assumption produces no Recipe-level
        # warning; the Tune-vs-assumption warning lives in
        # TuneWarningsTests (`tune_warnings`).
        recipe = valid_recipe()
        recipe["memory"]["context_assumption"] = 65536
        self.assertEqual([], validate(recipe))
        self.assertEqual([], validator.recipe_warnings(recipe))
        tune = valid_tune()
        tune["context_length"] = 131072
        warnings = validator.tune_warnings(recipe, tune)
        self.assertEqual(1, len(warnings), warnings)
        self.assertIn("131072", warnings[0])
        self.assertIn("65536", warnings[0])

    def test_equal_and_greater_assumption_no_warning(self):
        for value in (131072, 262144, 524288):
            recipe = valid_recipe()
            recipe["memory"]["context_assumption"] = value
            with self.subTest(value=value):
                self.assertEqual([], validate(recipe))
                self.assertEqual([], validator.recipe_warnings(recipe))

    def test_invalid_assumption_fails_and_warnings_do_not_crash(self):
        for label, value in (
            ("zero", 0),
            ("negative", -1),
            ("fractional float", 1.5),
            ("whole float", 131072.0),
            ("bool", True),
            ("string", "262144"),
            ("null", None),
        ):
            recipe = valid_recipe()
            recipe["memory"]["context_assumption"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        err == "memory.context_assumption must be a positive integer"
                        for err in errors
                    ),
                    errors,
                )
                self.assertEqual([], validator.recipe_warnings(recipe))

    def test_non_dict_memory_and_missing_memory_no_warning(self):
        for label, mutate in (
            ("string memory", lambda r: r.update(memory="nope")),
            ("int memory", lambda r: r.update(memory=123)),
            ("null memory", lambda r: r.update(memory=None)),
            ("list memory", lambda r: r.update(memory=[])),
            ("missing memory", lambda r: r.pop("memory")),
        ):
            recipe = valid_recipe()
            mutate(recipe)
            with self.subTest(case=label):
                self.assertEqual([], validator.recipe_warnings(recipe))

    def test_valid_assumption_with_invalid_context_length_no_warning(self):
        # A tune key on the Recipe is a validation error now, but the
        # advisory warning collector still never crashes or warns on
        # it (context_length is Tune-owned, not a Recipe field).
        for label, value in (
            ("zero", 0),
            ("float", 131072.0),
            ("bool", True),
            ("string", "131072"),
        ):
            recipe = valid_recipe()
            recipe["memory"]["context_assumption"] = 65536
            recipe["context_length"] = value
            with self.subTest(case=label, value=value):
                self.assertEqual([], validator.recipe_warnings(recipe))
                errors = validate(recipe)
                self.assertTrue(any("strixd.tune.v1" in err for err in errors), errors)

    def test_non_dict_data_no_warning(self):
        self.assertEqual([], validator.recipe_warnings(None))
        self.assertEqual([], validator.recipe_warnings({}))


class SchemaValidatorParityTests(unittest.TestCase):
    def test_schema_matches_validator_single_owner_parity(self):
        schema_path = REPO_ROOT / "schemas" / "recipe.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        # S-39: schema is generated from strixd-core (single
        # owner); nested types live under $defs by Rust name.
        memory_schema = schema["$defs"]["RecipeMemory"]
        self.assertEqual("strixd.recipe.v2", schema["$id"])
        self.assertEqual("strixd.recipe.v2", schema["properties"]["schema"]["const"])
        self.assertEqual(set(schema["properties"].keys()), set(validator.RECIPE_KEYS))
        self.assertEqual(
            ["schema", "id", "name", "engine", "memory", "artifacts"],
            schema["required"],
        )
        for key in sorted(validator.TUNE_ONLY_RECIPE_KEYS):
            self.assertNotIn(key, schema["properties"], key)
            self.assertNotIn(key, validator.RECIPE_KEYS, key)
        self.assertEqual(
            set(memory_schema["properties"].keys()), set(validator.MEMORY_KEYS)
        )
        self.assertEqual(
            "#/$defs/RecipeArtifact",
            schema["properties"]["artifacts"]["items"]["$ref"],
        )
        self.assertEqual(
            set(schema["$defs"]["RecipeArtifact"]["properties"].keys()),
            set(validator.ARTIFACT_KEYS),
        )
        self.assertEqual(
            set(schema["$defs"]["RecipeComponent"]["properties"].keys()),
            set(validator.COMPONENT_KEYS),
        )
        self.assertEqual(
            set(schema["$defs"]["Engine"]["enum"]), set(validator.VALID_ENGINES)
        )
        self.assertEqual(
            set(schema["$defs"]["ArtifactTier"]["enum"]), set(validator.VALID_TIERS)
        )
        self.assertEqual(
            set(schema["$defs"]["FootprintSource"]["enum"]),
            set(validator.FOOTPRINT_SOURCES),
        )
        self.assertEqual(
            ["estimated_ram_gib", "min_host_ram_gib"], memory_schema["required"]
        )
        assumption_schema = memory_schema["properties"]["context_assumption"]
        # Generated from Option<u64>: integer-or-null, minimum 0
        # (the >0 rule is enforced by core + this validator).
        self.assertEqual({"integer", "null"}, set(assumption_schema["type"]))
        self.assertEqual(0, assumption_schema["minimum"])


class ContextAssumptionCliTests(unittest.TestCase):
    def _make_tree(self, root: pathlib.Path) -> pathlib.Path:
        scripts_dir = root / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            REPO_ROOT / "scripts" / "validate-recipes.py",
            scripts_dir / "validate-recipes.py",
        )
        return scripts_dir / "validate-recipes.py"

    def _write_recipe(self, root: pathlib.Path, rel: str, content: str) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _run_validator(self, validator_path: pathlib.Path, cwd: pathlib.Path):
        return subprocess.run(
            [sys.executable, str(validator_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_absent_assumption_warns_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = self._make_tree(root)
            self._write_recipe(
                root,
                "recipes/llama-cpp/advisory-absent.toml",
                minimal_toml("llama-cpp/advisory-absent", "llama-cpp"),
            )
            result = self._run_validator(validator_path, root)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("WARN ", result.stderr)
            self.assertIn("absent", result.stderr)
            self.assertIn("Validated 1 recipe(s), failed=0", result.stdout)

    def test_cli_below_context_length_warns_naming_numbers(self):
        # S-26 slim break: a recipe still carrying context_length is
        # rejected naming strixd.tune.v1 (the replacement owner).
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = self._make_tree(root)
            content = minimal_toml("llama-cpp/advisory-below", "llama-cpp").replace(
                'engine = "llama-cpp"\n',
                'engine = "llama-cpp"\ncontext_length = 65536\n',
            )
            self._write_recipe(root, "recipes/llama-cpp/advisory-below.toml", content)
            result = self._run_validator(validator_path, root)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("FAIL recipes/llama-cpp/advisory-below.toml:", result.stderr)
            self.assertIn("context_length", result.stderr)
            self.assertIn("strixd.tune.v1", result.stderr)
            self.assertIn("Validated 1 recipe(s), failed=1", result.stdout)


class FootprintProvenanceTests(unittest.TestCase):
    def test_each_valid_source_and_absent_pass(self):
        for source in ("measured", "vendor", "estimated"):
            recipe = valid_recipe()
            recipe["memory"]["source"] = source
            if source == "measured":
                recipe["memory"]["measured_on"] = "2026-12-21"
            with self.subTest(source=source):
                self.assertEqual([], validate(recipe))
        with self.subTest(source="absent"):
            self.assertEqual([], validate(valid_recipe()))

    def test_bad_source_values_fail_with_source_error(self):
        for label, value in (
            ("guessed", "guessed"),
            ("capitalised", "Measured"),
            ("int", 123),
            ("bool", True),
        ):
            recipe = valid_recipe()
            recipe["memory"]["source"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        err == "memory.source must be one of "
                        "['estimated', 'measured', 'vendor']"
                        for err in errors
                    ),
                    errors,
                )

    def test_measured_with_valid_measured_on_passes(self):
        for measured_on in ("2026-12-21", "2024-02-29"):
            recipe = valid_recipe()
            recipe["memory"]["source"] = "measured"
            recipe["memory"]["measured_on"] = measured_on
            with self.subTest(measured_on=measured_on):
                self.assertEqual([], validate(recipe))

    def test_measured_without_measured_on_fails_with_required_message(self):
        recipe = valid_recipe()
        recipe["memory"]["source"] = "measured"
        errors = validate(recipe)
        self.assertTrue(
            any(
                "memory.measured_on is required when memory.source is 'measured'" in err
                for err in errors
            ),
            errors,
        )

    def test_invalid_measured_on_fails(self):
        for label, value in (
            ("month 13", "2026-13-01"),
            ("feb 30", "2026-02-30"),
            ("non-leap feb 29", "2023-02-29"),
            ("day first", "21-12-2026"),
            ("slashes", "2026/12/21"),
            ("int", 20261221),
            ("empty", ""),
        ):
            recipe = valid_recipe()
            recipe["memory"]["source"] = "measured"
            recipe["memory"]["measured_on"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        err == "memory.measured_on must be a YYYY-MM-DD date"
                        for err in errors
                    ),
                    errors,
                )

    def test_measured_on_valid_with_other_or_absent_source_passes(self):
        for source in ("estimated", "vendor", None):
            recipe = valid_recipe()
            if source is not None:
                recipe["memory"]["source"] = source
            recipe["memory"]["measured_on"] = "2026-12-21"
            with self.subTest(source=source):
                self.assertEqual([], validate(recipe))


class RealRepoIntegrationTests(unittest.TestCase):
    def test_real_repo_recipes_all_validate(self):
        (
            files,
            data_by_path,
            errors_by_path,
            _tune_files,
            _tune_data,
            _tune_errors,
        ) = validator.load_and_validate(REPO_ROOT)
        self.assertGreaterEqual(len(files), 19)
        failures = {
            str(path.relative_to(REPO_ROOT)): errs
            for path, errs in errors_by_path.items()
            if errs
        }
        self.assertEqual({}, failures)
        self.assertEqual(len(files), len(data_by_path))

    def test_real_repo_recipes_all_declare_estimated_source(self):
        (
            files,
            data_by_path,
            errors_by_path,
            _tune_files,
            _tune_data,
            _tune_errors,
        ) = validator.load_and_validate(REPO_ROOT)
        failures = {
            str(path.relative_to(REPO_ROOT)): errs
            for path, errs in errors_by_path.items()
            if errs
        }
        self.assertEqual({}, failures)
        self.assertEqual(len(files), len(data_by_path))
        for path, data in sorted(data_by_path.items()):
            with self.subTest(path=str(path.relative_to(REPO_ROOT))):
                self.assertEqual("estimated", data["memory"].get("source"))


class TuneGateTests(unittest.TestCase):
    def test_minimal_valid_tune_engine_absent_passes(self):
        self.assertEqual([], validate_tune_data(valid_tune()))

    def test_full_valid_tune_passes(self):
        self.assertEqual([], validate_tune_data(full_tune()))

    def test_engine_null_and_enum_pass(self):
        for value in (None, "libosmos", "gufo", "crucible-strix-halo"):
            tune = valid_tune()
            tune["engine"] = value
            with self.subTest(engine=value):
                self.assertEqual([], validate_tune_data(tune))

    def test_unknown_tune_key_fails(self):
        tune = valid_tune()
        tune["bogus"] = 1
        errors = validate_tune_data(tune)
        self.assertTrue(
            any("unknown key" in err and "bogus" in err for err in errors), errors
        )

    def test_bad_schema_const_fails(self):
        for value in ("strixd.tune.v2", "strixd.recipe.v1", "", None, 1):
            tune = valid_tune()
            tune["schema"] = value
            with self.subTest(value=value):
                errors = validate_tune_data(tune)
                self.assertTrue(any("schema" in err for err in errors), errors)

    def test_bad_tune_id_fails(self):
        for label, value in (
            ("slash", "llama-cpp/minimal"),
            ("uppercase", "Minimal"),
            ("leading dash", "-minimal"),
            ("empty", ""),
            ("space", "has space"),
            ("int", 123),
            ("null", None),
        ):
            tune = valid_tune()
            tune["id"] = value
            with self.subTest(case=label, value=value):
                errors = validate_tune_data(tune)
                self.assertTrue(any("id" in err for err in errors), errors)
        tune = valid_tune()
        del tune["id"]
        self.assertTrue(any("id" in err for err in validate_tune_data(tune)))

    def test_empty_or_bad_name_fails(self):
        for value in ("", None, 123, True):
            tune = valid_tune()
            tune["name"] = value
            with self.subTest(value=value):
                errors = validate_tune_data(tune)
                self.assertTrue(any("name" in err for err in errors), errors)

    def test_bogus_engine_fails(self):
        for value in ("bogus", "vllm", "LLAMA-CPP", "", 123, True):
            tune = valid_tune()
            tune["engine"] = value
            with self.subTest(value=value):
                errors = validate_tune_data(tune)
                self.assertTrue(any("engine" in err for err in errors), errors)

    def test_bad_context_length_fails(self):
        for label, value in (
            ("zero", 0),
            ("negative", -1),
            ("float", 131072.0),
            ("fractional", 1.5),
            ("bool", True),
            ("string", "131072"),
            ("null", None),
        ):
            tune = valid_tune()
            tune["context_length"] = value
            with self.subTest(case=label, value=value):
                errors = validate_tune_data(tune)
                self.assertTrue(any("context_length" in err for err in errors), errors)
        tune = valid_tune()
        del tune["context_length"]
        self.assertTrue(
            any("context_length" in err for err in validate_tune_data(tune))
        )

    def test_launch_gates(self):
        # S-26: launch.extra_args moved to the Tune; the single-owner
        # validation gates moved with it.
        for args in ([""], ["--flag", ""], ["", "--flag"]):
            tune = valid_tune()
            tune["launch"] = {"extra_args": args, "sentinel": False}
            with self.subTest(args=args):
                self.assertTrue(
                    any("launch.extra_args" in err for err in validate_tune_data(tune))
                )
        for label, args in (
            ("non-list string", "--flag"),
            ("non-string element", [123]),
            ("bool element", [True]),
            ("null element", [None]),
        ):
            tune = valid_tune()
            tune["launch"] = {"extra_args": args, "sentinel": False}
            with self.subTest(case=label, args=args):
                self.assertTrue(
                    any("launch.extra_args" in err for err in validate_tune_data(tune)),
                    validate_tune_data(tune),
                )
        tune = valid_tune()
        tune["launch"] = {"extra_args": [], "bogus": 1}
        self.assertTrue(any("unknown key" in err for err in validate_tune_data(tune)))
        tune = valid_tune()
        tune["launch"] = "fast"
        self.assertTrue(
            any("launch must be a table" in err for err in validate_tune_data(tune))
        )
        tune = valid_tune()
        tune["launch"] = {}
        self.assertEqual([], validate_tune_data(tune))

    def test_runner_configuration_allowlisted_and_validated(self):
        # #234 sibling seam: Tune.launch.runner_configuration selects a
        # configured Runner variant (e.g. rocm-gfx1151-npu) and mirrors the
        # strixd-core TuneLaunch validation (non-empty, no whitespace).
        for value in ("rocm-gfx1151-npu", "rocm-gfx1151"):
            tune = valid_tune()
            tune["launch"] = {"runner_configuration": value}
            with self.subTest(value=value):
                self.assertEqual([], validate_tune_data(tune))
        for value in ("", " ", "rocm gfx1151", "rocm\tgfx1151", "runner\n", 1, None, True):
            tune = valid_tune()
            tune["launch"] = {"runner_configuration": value}
            with self.subTest(bad=value):
                errors = validate_tune_data(tune)
                self.assertTrue(
                    any("launch.runner_configuration" in err for err in errors),
                    errors,
                )

    def test_sentinel_bool_exact(self):
        for value, ok in (
            (True, True),
            (False, True),
            (1, False),
            (0, False),
            ("true", False),
            (None, False),
        ):
            tune = valid_tune()
            tune["launch"] = {"extra_args": [], "sentinel": value}
            with self.subTest(value=value):
                errors = validate_tune_data(tune)
                if ok:
                    self.assertEqual([], errors)
                else:
                    self.assertTrue(
                        any(
                            err == "launch.sentinel must be a boolean" for err in errors
                        ),
                        errors,
                    )

    def test_reserved_toggles_bool_if_present(self):
        for key in ("vision", "speculation", "enable_thinking"):
            for value in (1, 0, "true", None, 1.0):
                tune = valid_tune()
                tune[key] = value
                with self.subTest(key=key, value=value):
                    errors = validate_tune_data(tune)
                    self.assertTrue(
                        any(f"{key} must be a boolean" in err for err in errors), errors
                    )
            tune = valid_tune()
            tune[key] = False
            self.assertEqual([], validate_tune_data(tune))


class RecipeTuneKeyRejectionTests(unittest.TestCase):
    def test_tune_ref_at_recipe_top_level_rejected_naming_tune(self):
        for label, value in (
            ("valid slug", "llama-cpp-minimal-test"),
            ("slash", "llama-cpp/minimal"),
            ("uppercase", "Minimal"),
            ("leading dash", "-x"),
            ("empty", ""),
            ("int", 123),
            ("null", None),
            ("bool", True),
        ):
            recipe = valid_recipe()
            recipe["tune_ref"] = value
            with self.subTest(case=label, value=value):
                errors = validate(recipe)
                self.assertTrue(
                    any(
                        "tune_ref" in err and "strixd.tune.v1" in err for err in errors
                    ),
                    errors,
                )

    def test_recipe_launch_and_sentinel_rejected_naming_tune(self):
        for label, launch in (
            ("valid launch", {"extra_args": [], "sentinel": True}),
            ("bad sentinel", {"extra_args": [], "sentinel": 1}),
            ("non-table launch", "fast"),
        ):
            recipe = valid_recipe()
            recipe["launch"] = launch
            with self.subTest(case=label):
                errors = validate(recipe)
                self.assertTrue(
                    any("launch" in err and "strixd.tune.v1" in err for err in errors),
                    errors,
                )


class TuneCrossFileTests(unittest.TestCase):
    def _write(self, root: pathlib.Path, rel: str, content: str) -> pathlib.Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def _recipe_with_ref(self, ref: str, assumption: int | None = None) -> str:
        content = minimal_toml("llama-cpp/one", "llama-cpp")
        content = content.replace(
            'engine = "llama-cpp"\n',
            f'engine = "llama-cpp"\ntune_ref = "{ref}"\n',
        )
        if assumption is not None:
            content = content.replace(
                "min_host_ram_gib = 32\n",
                f"min_host_ram_gib = 32\ncontext_assumption = {assumption}\n",
            )
        return content

    def test_duplicate_tune_ids_reported_on_every_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            first = self._write(root, "tunes/a.toml", minimal_tune_toml("dup-tune"))
            second = self._write(root, "tunes/b.toml", minimal_tune_toml("dup-tune"))
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            result = validator.load_and_validate(root)
            tune_errors = result[5]
            for path in (first, second):
                with self.subTest(path=path.name):
                    self.assertTrue(
                        any(
                            "duplicate id 'dup-tune'" in err
                            for err in tune_errors.get(path, [])
                        ),
                        tune_errors,
                    )

    def test_recipe_tune_ref_rejected_naming_tune(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            recipe_path = self._write(
                root,
                "recipes/llama-cpp/one.toml",
                self._recipe_with_ref("missing-tune"),
            )
            result = validator.load_and_validate(root)
            errors = result[2].get(recipe_path, [])
            self.assertTrue(
                any("tune_ref" in err and "strixd.tune.v1" in err for err in errors),
                errors,
            )

    def test_missing_tunes_dir_tolerant_and_tune_ref_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write(root, "tunes/ok.toml", minimal_tune_toml("ok-tune"))
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                self._recipe_with_ref("ok-tune"),
            )
            result = validator.load_and_validate(root)
            recipe_errors = result[2][root / "recipes/llama-cpp/one.toml"]
            self.assertTrue(
                any("strixd.tune.v1" in err for err in recipe_errors),
                recipe_errors,
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            result = validator.load_and_validate(root)
            self.assertEqual([], result[3])
            self.assertEqual({}, result[5])

    def test_tune_parse_error_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bad = self._write(root, "tunes/broken.toml", "this is = = not [[[")
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            result = validator.load_and_validate(root)
            self.assertTrue(
                any("TOML parse error" in err for err in result[5].get(bad, [])),
                result[5],
            )


class TuneWarningsTests(unittest.TestCase):
    def test_ctx_above_assumption_warns(self):
        recipe = valid_recipe()
        recipe["tune_ref"] = "bound-tune"
        recipe["memory"]["context_assumption"] = 65536
        tune = valid_tune()
        tune["id"] = "bound-tune"
        tune["context_length"] = 262144
        warnings = validator.tune_warnings(recipe, tune)
        self.assertEqual(1, len(warnings), warnings)
        self.assertIn("bound-tune", warnings[0])
        self.assertIn("262144", warnings[0])
        self.assertIn("65536", warnings[0])

    def test_no_warning_cases(self):
        recipe = valid_recipe()
        recipe["memory"]["context_assumption"] = 262144
        tune = valid_tune()
        self.assertEqual([], validator.tune_warnings(recipe, tune))
        recipe2 = valid_recipe()  # assumption absent
        self.assertEqual([], validator.tune_warnings(recipe2, tune))
        tune_bad = valid_tune()
        tune_bad["context_length"] = True
        recipe3 = valid_recipe()
        recipe3["memory"]["context_assumption"] = 1
        self.assertEqual([], validator.tune_warnings(recipe3, tune_bad))
        self.assertEqual([], validator.tune_warnings(None, tune))
        self.assertEqual([], validator.tune_warnings(recipe, None))
        self.assertEqual([], validator.tune_warnings({}, {}))


class TuneCliTests(unittest.TestCase):
    def _make_tree(self, root: pathlib.Path) -> pathlib.Path:
        scripts_dir = root / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            REPO_ROOT / "scripts" / "validate-recipes.py",
            scripts_dir / "validate-recipes.py",
        )
        return scripts_dir / "validate-recipes.py"

    def _write(self, root: pathlib.Path, rel: str, content: str) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _run(self, validator_path: pathlib.Path, cwd: pathlib.Path):
        return subprocess.run(
            [sys.executable, str(validator_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_valid_tune_summary_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = self._make_tree(root)
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            self._write(root, "tunes/ok.toml", minimal_tune_toml("ok-tune"))
            result = self._run(validator_path, root)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("Validated 1 recipe(s), failed=0", result.stdout)
            self.assertIn("Validated 1 tune(s), failed=0", result.stdout)

    def test_cli_invalid_tune_exits_one_with_fail_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = self._make_tree(root)
            self._write(
                root,
                "recipes/llama-cpp/one.toml",
                minimal_toml("llama-cpp/one", "llama-cpp"),
            )
            self._write(root, "tunes/bad.toml", minimal_tune_toml("bad/tune"))
            result = self._run(validator_path, root)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("FAIL tunes/bad.toml:", result.stderr)
            self.assertIn("Validated 1 recipe(s), failed=0", result.stdout)
            self.assertIn("Validated 1 tune(s), failed=1", result.stdout)

    def test_cli_recipe_tune_key_fails_naming_tune(self):
        # S-26 slim break: tune bindings live on strixd Assignments,
        # not on Recipe files; a recipe still carrying tune_ref (even
        # when the named tune exists) fails naming strixd.tune.v1.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = self._make_tree(root)
            content = minimal_toml("llama-cpp/one", "llama-cpp").replace(
                'engine = "llama-cpp"\n',
                'engine = "llama-cpp"\ntune_ref = "bound-tune"\n',
            )
            self._write(root, "recipes/llama-cpp/one.toml", content)
            self._write(
                root,
                "tunes/bound.toml",
                minimal_tune_toml("bound-tune", context_length=262144),
            )
            result = self._run(validator_path, root)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("FAIL recipes/llama-cpp/one.toml:", result.stderr)
            self.assertIn("tune_ref", result.stderr)
            self.assertIn("strixd.tune.v1", result.stderr)


class TuneSchemaParityTests(unittest.TestCase):
    def test_tune_schema_matches_validator(self):
        schema = json.loads(
            (REPO_ROOT / "schemas" / "tune.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual("strixd.tune.v1", schema["$id"])
        self.assertEqual(
            "https://json-schema.org/draft/2020-12/schema", schema["$schema"]
        )
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"].keys()), set(validator.TUNE_KEYS))
        self.assertEqual(
            set(schema["properties"]["launch"]["properties"].keys()),
            set(validator.TUNE_LAUNCH_KEYS),
        )
        self.assertEqual(
            set(schema["$defs"]["engine"]["enum"]), set(validator.VALID_ENGINES)
        )
        self.assertEqual(["schema", "id", "name", "context_length"], schema["required"])
        self.assertNotIn("engine", schema["required"])
        engine_schema = schema["properties"]["engine"]
        self.assertTrue(
            any(item.get("type") == "null" for item in engine_schema.get("anyOf", [])),
            engine_schema,
        )
        self.assertEqual("strixd.tune.v1", schema["properties"]["schema"]["const"])
        launch_pattern = schema["properties"]["launch"]["properties"][
            "runner_configuration"
        ]["pattern"]
        self.assertIsNone(re.fullmatch(launch_pattern, "runner\n"))

    def test_recipe_schema_parity_is_slim_v2(self):
        schema = json.loads(
            (REPO_ROOT / "schemas" / "recipe.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual("strixd.recipe.v2", schema["$id"])
        self.assertEqual("strixd.recipe.v2", schema["properties"]["schema"]["const"])
        self.assertFalse(schema["additionalProperties"])
        for key in ("tune_ref", "launch", "context_length"):
            self.assertNotIn(key, schema["properties"], key)
            self.assertNotIn(key, validator.RECIPE_KEYS, key)
        self.assertEqual(
            ["schema", "id", "name", "engine", "memory", "artifacts"],
            schema["required"],
        )


class TuneBackfillIntegrityTests(unittest.TestCase):
    def test_every_recipe_has_exactly_one_derived_tune(self):
        result = validator.load_and_validate(REPO_ROOT)
        recipe_files, data_by_path, errors_by_path = result[0], result[1], result[2]
        tune_files, tune_data_by_path, tune_errors = result[3], result[4], result[5]
        self.assertEqual({}, {str(p): e for p, e in errors_by_path.items() if e})
        self.assertEqual({}, {str(p): e for p, e in tune_errors.items() if e})
        self.assertEqual(22, len(recipe_files))
        self.assertEqual(len(recipe_files), len(tune_files))
        tunes_by_id = {}
        for data in tune_data_by_path.values():
            self.assertNotIn(data["id"], tunes_by_id)
            tunes_by_id[data["id"]] = data
        self.assertEqual(22, len(tunes_by_id))
        derived_ids = set()
        for path, recipe in sorted(data_by_path.items()):
            derived_id = recipe["id"].replace("/", "-")
            derived_ids.add(derived_id)
            with self.subTest(recipe=recipe["id"]):
                self.assertIn(derived_id, tunes_by_id)
                for tune_key in validator.TUNE_ONLY_RECIPE_KEYS:
                    self.assertNotIn(tune_key, recipe)
                self.assertEqual("strixd.recipe.v2", recipe["schema"])
                tune = tunes_by_id[derived_id]
                self.assertEqual(recipe["name"], tune["name"])
                self.assertIsInstance(tune["context_length"], int)
                self.assertNotIn("engine", tune)
                self.assertIsInstance(
                    tune.get("launch", {}).get("extra_args", []), list
                )
                self.assertIs(False, tune.get("launch", {}).get("sentinel"))
                expected = 0 if "context_assumption" in recipe["memory"] else 1
                self.assertEqual(expected, len(validator.recipe_warnings(recipe)))
        self.assertEqual(derived_ids, set(tunes_by_id))



class MemoryKvBudgetTests(unittest.TestCase):
    def test_positive_kv_rate_accepted(self):
        for rate in (1, 8, 26):
            recipe = valid_recipe()
            recipe["memory"]["kv_mib_per_1k_tokens"] = rate
            self.assertEqual([], validate(recipe), rate)

    def test_bad_kv_rate_rejected(self):
        for bad in (0, -1, 1.5, True, "8"):
            recipe = valid_recipe()
            recipe["memory"]["kv_mib_per_1k_tokens"] = bad
            errors = validate(recipe)
            self.assertTrue(
                any(
                    "memory.kv_mib_per_1k_tokens must be a positive integer" in e
                    for e in errors
                ),
                (bad, errors),
            )


class TuneTypedControlsTests(unittest.TestCase):
    def test_typed_speculation_mode_and_kv_quant_valid_values(self):
        for mode in sorted(validator.VALID_SPECULATION_MODES):
            tune = valid_tune()
            tune["speculation_mode"] = mode
            self.assertEqual([], validate_tune_data(tune), mode)
        for quant in sorted(validator.VALID_KV_CACHE_QUANTS):
            tune = valid_tune()
            tune["kv_cache_quant"] = quant
            self.assertEqual([], validate_tune_data(tune), quant)
        tune = full_tune()
        tune["speculation_mode"] = "dflash2"
        tune["kv_cache_quant"] = "q8"
        self.assertEqual([], validate_tune_data(tune))

    def test_typed_controls_reject_unknown_and_non_string_values(self):
        for field, allowed, bad_values in (
            ("speculation_mode", "speculation_mode must be one of",
             ("eagle3", "", 1, True, ["mtp"])),
            ("kv_cache_quant", "kv_cache_quant must be one of",
             ("q6", "", 8, False, {"q8": True})),
        ):
            for bad in bad_values:
                tune = valid_tune()
                tune[field] = bad
                errors = validate_tune_data(tune)
                self.assertTrue(
                    any(allowed in e for e in errors), (field, bad, errors)
                )

    def test_derived_tune_named_speculation_requires_recipe_drafter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            validator_path = root / "scripts" / "validate-recipes.py"
            validator_path.parent.mkdir(parents=True)
            shutil.copy2(VALIDATOR_PATH, validator_path)
            recipe_path = root / "recipes/llama-cpp/typed.toml"
            recipe_path.parent.mkdir(parents=True)
            recipe_path.write_text(
                minimal_toml("llama-cpp/typed", "llama-cpp"), encoding="utf-8"
            )
            tune_dir = root / "tunes"
            tune_dir.mkdir()
            (tune_dir / "typed.toml").write_text(
                minimal_tune_toml(
                    "llama-cpp-typed",
                    extra_top='speculation_mode = "dflash2"',
                ),
                encoding="utf-8",
            )
            _rf, _rd, _re, _tf, _td, tune_errors = validator.load_and_validate(root)
            errors = next(iter(tune_errors.values()))
            self.assertTrue(
                any("drafter" in e for e in errors),
                errors,
            )
            # Adding the drafter component satisfies the paired check.
            recipe_path.write_text(
                minimal_toml("llama-cpp/typed", "llama-cpp")
                + '\n[drafter]\ntier = "model_dir"\nsource = "hf://example/drafter.gguf"\n',
                encoding="utf-8",
            )
            _rf, _rd, re2, _tf, _td, te2 = validator.load_and_validate(root)
            self.assertEqual({}, {str(p): e for p, e in re2.items() if e})
            self.assertEqual({}, {str(p): e for p, e in te2.items() if e})


class ContextAssumptionBackfillTests(unittest.TestCase):
    def test_every_shipped_recipe_assumption_matches_derived_tune_context(self):
        result = validator.load_and_validate(REPO_ROOT)
        recipe_files, data_by_path, errors_by_path = result[0], result[1], result[2]
        tune_data = result[4]
        self.assertEqual({}, {str(p): e for p, e in errors_by_path.items() if e})
        tunes_by_id = {tune["id"]: tune for tune in tune_data.values()}
        self.assertEqual(22, len(recipe_files))
        for recipe in data_by_path.values():
            derived = recipe["id"].replace("/", "-")
            memory = recipe["memory"]
            self.assertEqual(
                tunes_by_id[derived]["context_length"],
                memory.get("context_assumption"),
                recipe["id"],
            )
            self.assertEqual("estimated", memory.get("source"), recipe["id"])
            self.assertEqual([], validator.recipe_warnings(recipe), recipe["id"])


class ImplementationPromptDocsTests(unittest.TestCase):
    def test_mandatory_prompt_matches_live_schema_counts_and_metadata(self):
        prompt_path = REPO_ROOT / "docs" / "IMPLEMENTATION_PROMPT.md"
        text = prompt_path.read_text(encoding="utf-8")
        recipe_count = len(list((REPO_ROOT / "recipes").rglob("*.toml")))
        tune_count = len(list((REPO_ROOT / "tunes").glob("*.toml")))
        files = catalog_lib.load_catalog_files(REPO_ROOT)
        card_count = len(files["cards_doc"]["cards"])
        profile_count = len(files["profiles_doc"]["profiles"])
        provenance_count = len(files["provenance_doc"]["recipes"])
        manifest_count = len(files["manifests"])
        self.assertIn("strixd.recipe.v2", text)
        self.assertIn("strixd.tune.v1", text)
        self.assertIn("strixd.catalog.v2", text)
        self.assertIn("dist/catalog-v2.json", text)
        self.assertIn("Assignment", text)
        for engine in sorted(validator.VALID_ENGINES):
            self.assertIn(engine, text)
        for task in sorted(validator.VALID_TASKS):
            self.assertIn(task, text)
        self.assertIn(f"{recipe_count} recipes", text)
        self.assertIn(f"{tune_count} tunes", text)
        self.assertIn(f"{card_count} model cards", text)
        self.assertIn(f"{profile_count} quant profiles", text)
        self.assertIn(f"{provenance_count} recipe", text)
        self.assertIn(f"{manifest_count} revision-pinned manifests", text)
        for stale in (
            "strixd.recipe.v1",
            "strixd.catalog.v1",
            "dist/catalog.json",
            "catalog.json",
            "5 starter",
        ):
            self.assertNotIn(stale, text)
        for doc in ("README.md", "AGENTS.md"):
            self.assertIn("docs/IMPLEMENTATION_PROMPT.md", (REPO_ROOT / doc).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
