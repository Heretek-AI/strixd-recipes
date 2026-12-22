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
import pathlib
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

SHA64_LOWER = "a" * 64
SHA64_UPPER = "A" * 64
SHA40_HEX = "0123456789abcdef0123456789abcdef01234567"


def valid_recipe() -> dict:
    """Return a fresh minimal valid Recipe dict on every call."""
    return {
        "schema": "strixd.recipe.v1",
        "id": "llama-cpp/minimal-test",
        "name": "Minimal Test Recipe",
        "engine": "llama-cpp",
        "context_length": 131072,
        "memory": {"estimated_ram_gib": 16.0, "min_host_ram_gib": 32},
        "launch": {"extra_args": []},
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
    recipe["launch"] = {"extra_args": ["--ctx-size", "131072"]}
    return recipe


def recipe_path(
    engine: str = "llama-cpp", slug: str = "minimal-test.toml"
) -> pathlib.Path:
    return REPO_ROOT / "recipes" / engine / slug


def validate(data: dict, path: pathlib.Path | None = None) -> list[str]:
    return validator.validate_recipe(path or recipe_path(), data, root=REPO_ROOT)


def minimal_toml(recipe_id: str, engine: str) -> str:
    slug = recipe_id.split("/", 1)[1] if "/" in recipe_id else "recipe"
    return textwrap.dedent(
        f"""\
        schema = "strixd.recipe.v1"
        id = "{recipe_id}"
        name = "Test Recipe {slug}"
        engine = "{engine}"
        context_length = 131072

        [memory]
        estimated_ram_gib = 16.0
        min_host_ram_gib = 32

        [launch]
        extra_args = []

        [[artifacts]]
        kind = "weights"
        tier = "model_dir"
        source = "hf://example-org/minimal-test/model.gguf"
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
    def test_missing_context_length_fails(self):
        recipe = valid_recipe()
        del recipe["context_length"]
        errors = validate(recipe)
        self.assertTrue(any("context_length" in err for err in errors), errors)

    def test_bad_context_length_fails(self):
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
                self.assertTrue(any("context_length" in err for err in errors), errors)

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

    def test_unknown_launch_artifact_and_component_keys_fail(self):
        cases = []

        recipe = valid_recipe()
        recipe["launch"]["temperature"] = 0.7
        cases.append(("launch", recipe))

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
        for value in ("strixd.recipe.v2", "", None, 1):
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


class LaunchAndComponentGateTests(unittest.TestCase):
    def test_launch_extra_args_empty_string_element_fails(self):
        for args in ([""], ["--flag", ""], ["", "--flag"]):
            recipe = valid_recipe()
            recipe["launch"]["extra_args"] = args
            with self.subTest(args=args):
                errors = validate(recipe)
                self.assertTrue(
                    any("launch.extra_args" in err for err in errors), errors
                )

    def test_launch_extra_args_bad_types_fail(self):
        for label, args in (
            ("non-list string", "--flag"),
            ("non-string element", [123]),
            ("bool element", [True]),
            ("null element", [None]),
        ):
            recipe = valid_recipe()
            recipe["launch"]["extra_args"] = args
            with self.subTest(case=label, args=args):
                errors = validate(recipe)
                self.assertTrue(
                    any("launch.extra_args" in err for err in errors), errors
                )

    def test_non_table_launch_fails(self):
        recipe = valid_recipe()
        recipe["launch"] = "fast"
        errors = validate(recipe)
        self.assertTrue(any("launch must be a table" in err for err in errors), errors)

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
            _files, _data, errors_by_path = validator.load_and_validate(root)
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
            files, data_by_path, errors_by_path = validator.load_and_validate(root)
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
            files, _data, errors_by_path = validator.load_and_validate(root)
            self.assertEqual(2, len(files))
            self.assertTrue(
                all(not errs for errs in errors_by_path.values()), errors_by_path
            )


class RealRepoIntegrationTests(unittest.TestCase):
    def test_real_repo_recipes_all_validate(self):
        files, data_by_path, errors_by_path = validator.load_and_validate(REPO_ROOT)
        self.assertGreaterEqual(len(files), 19)
        failures = {
            str(path.relative_to(REPO_ROOT)): errs
            for path, errs in errors_by_path.items()
            if errs
        }
        self.assertEqual({}, failures)
        self.assertEqual(len(files), len(data_by_path))


if __name__ == "__main__":
    unittest.main()
