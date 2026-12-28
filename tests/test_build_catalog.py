#!/usr/bin/env python3
"""End-to-end catalog builder tests for scripts/build-catalog.py.

Each test copies ``scripts/`` plus a small fixture Recipe tree into a
``tempfile.TemporaryDirectory``, then runs the builder as a subprocess
(``build-catalog.py`` derives the repo root from ``__file__``, so a
copied tree is fully self-contained). The real ``dist/catalog.json``
is never touched by these tests.

Stdlib ``unittest`` only, matching the plain-``python3`` CI runner.
"""

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def tune_toml(tune_id: str, context_length: int = 131072) -> str:
    return textwrap.dedent(
        f"""\
        schema = "strixd.tune.v1"
        id = "{tune_id}"
        name = "Catalog Test Tune ({tune_id})"
        context_length = {context_length}

        [launch]
        extra_args = []
        sentinel = false
        """
    )


def recipe_toml(
    recipe_id: str, engine: str, tier: str = "model_dir", min_host_ram_gib: int = 32
) -> str:
    return textwrap.dedent(
        f"""\
        schema = "strixd.recipe.v2"
        id = "{recipe_id}"
        name = "Catalog Test Recipe ({recipe_id})"
        engine = "{engine}"

        [memory]
        estimated_ram_gib = 16.0
        min_host_ram_gib = {min_host_ram_gib}

        [[artifacts]]
        kind = "weights"
        tier = "{tier}"
        source = "hf://example-org/catalog-test/model.gguf"
        """
    )


class BuildCatalogTests(unittest.TestCase):
    def _make_tree(self, root: pathlib.Path) -> pathlib.Path:
        scripts_dir = root / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        for name in ("validate-recipes.py", "build-catalog.py"):
            shutil.copy2(REPO_ROOT / "scripts" / name, scripts_dir / name)
        return scripts_dir / "build-catalog.py"

    def _write_recipe(self, root: pathlib.Path, rel: str, content: str) -> pathlib.Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def _write_tune(self, root: pathlib.Path, rel: str, content: str) -> pathlib.Path:
        return self._write_recipe(root, rel, content)

    def _write_valid_tree(self, root: pathlib.Path) -> None:
        # Filename (path-sorted) order deliberately opposes id order
        # within one Engine directory: load_and_validate path-sorts, so
        # aaa.toml (id gufo/zeta) precedes zzz.toml (id gufo/alpha)
        # before the builder's sort by id. Removing that sort must fail
        # test_valid_tree_builds_sorted_catalog.
        self._write_recipe(
            root,
            "recipes/gufo/aaa.toml",
            recipe_toml("gufo/zeta", "gufo"),
        )
        self._write_recipe(
            root,
            "recipes/gufo/zzz.toml",
            recipe_toml("gufo/alpha", "gufo"),
        )

    def _run_builder(self, builder: pathlib.Path, cwd: pathlib.Path):
        return subprocess.run(
            [sys.executable, str(builder)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_valid_tree_builds_sorted_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)

            result = self._run_builder(builder, root)

            self.assertEqual(0, result.returncode, result.stderr)
            catalog_path = root / "dist" / "catalog-v2.json"
            self.assertTrue(catalog_path.is_file())
            self.assertFalse(
                (root / "dist" / "catalog.json").exists(),
                "the pre-slim v1 catalog is no longer emitted",
            )
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            self.assertEqual("strixd.catalog.v2", catalog["schema"])
            ids = [recipe["id"] for recipe in catalog["recipes"]]
            self.assertEqual(["gufo/alpha", "gufo/zeta"], ids)
            self.assertEqual(sorted(ids), ids)
            self.assertTrue(
                all(
                    recipe["schema"] == "strixd.recipe.v2"
                    for recipe in catalog["recipes"]
                )
            )

    def test_rebuild_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)

            first_run = self._run_builder(builder, root)
            self.assertEqual(0, first_run.returncode, first_run.stderr)
            catalog_path = root / "dist" / "catalog-v2.json"
            first_bytes = catalog_path.read_bytes()

            second_run = self._run_builder(builder, root)
            self.assertEqual(0, second_run.returncode, second_run.stderr)
            self.assertEqual(first_bytes, catalog_path.read_bytes())

    def test_invalid_recipe_fails_and_writes_no_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_recipe(
                root,
                "recipes/llama-cpp/broken.toml",
                # tier is not in {model_dir, nvme_tier_dir} (Tier Store).
                recipe_toml("llama-cpp/broken", "llama-cpp", tier="cache_dir"),
            )

            result = self._run_builder(builder, root)

            self.assertNotEqual(0, result.returncode, result.stdout)
            self.assertFalse(
                (root / "dist" / "catalog.json").exists(),
                "catalog must not be written when validation fails",
            )
            self.assertFalse((root / "dist" / "catalog-v2.json").exists())

    def test_invalid_recipe_among_valid_ones_still_writes_no_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)
            self._write_recipe(
                root,
                "recipes/gufo/bad-tier.toml",
                recipe_toml("gufo/bad-tier", "gufo", tier="not-a-tier"),
            )

            result = self._run_builder(builder, root)

            self.assertNotEqual(0, result.returncode, result.stdout)
            self.assertFalse((root / "dist" / "catalog.json").exists())
            self.assertFalse((root / "dist" / "catalog-v2.json").exists())

    def test_v2_shape_sorted_tunes_and_no_v1_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)

            first_run = self._run_builder(builder, root)
            self.assertEqual(0, first_run.returncode, first_run.stderr)
            self.assertFalse((root / "dist" / "catalog.json").exists())
            v2_no_tunes = json.loads(
                (root / "dist" / "catalog-v2.json").read_text(encoding="utf-8")
            )
            self.assertEqual("strixd.catalog.v2", v2_no_tunes["schema"])
            self.assertEqual([], v2_no_tunes["tunes"])
            self.assertEqual(
                ["gufo/alpha", "gufo/zeta"],
                [r["id"] for r in v2_no_tunes["recipes"]],
            )

            # Filename order opposes id order, like the Recipe fixture.
            self._write_tune(root, "tunes/aaa.toml", tune_toml("gufo-zeta"))
            self._write_tune(root, "tunes/zzz.toml", tune_toml("gufo-alpha"))

            second_run = self._run_builder(builder, root)
            self.assertEqual(0, second_run.returncode, second_run.stderr)
            self.assertFalse((root / "dist" / "catalog.json").exists())
            v2 = json.loads(
                (root / "dist" / "catalog-v2.json").read_text(encoding="utf-8")
            )
            self.assertEqual({"schema", "recipes", "tunes", "kits"}, set(v2.keys()))
            self.assertEqual("strixd.catalog.v2", v2["schema"])
            self.assertEqual(
                ["gufo/alpha", "gufo/zeta"], [r["id"] for r in v2["recipes"]]
            )
            tune_ids = [t["id"] for t in v2["tunes"]]
            self.assertEqual(["gufo-alpha", "gufo-zeta"], tune_ids)
            self.assertEqual(sorted(tune_ids), tune_ids)
            self.assertIn("catalog-v2.json", second_run.stdout)

    def test_kits_derive_tiers_and_eligible_sets(self):
        # S-60: tiers come from distinct min_host_ram_gib floors;
        # eligible lists every recipe at/below the floor; curated
        # members appear only when present in the tree.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_recipe(
                root,
                "recipes/llama-cpp/qwen-gguf-baseline.toml",
                recipe_toml("llama-cpp/qwen-gguf-baseline", "llama-cpp"),
            )
            self._write_recipe(
                root,
                "recipes/llama-cpp/big.toml",
                recipe_toml("llama-cpp/big", "llama-cpp", min_host_ram_gib=128),
            )
            result = self._run_builder(builder, root)
            self.assertEqual(0, result.returncode, result.stderr)
            catalog = json.loads(
                (root / "dist" / "catalog-v2.json").read_text(encoding="utf-8")
            )
            kits = catalog["kits"]
            self.assertEqual([32, 128], [kit["min_ram_gb"] for kit in kits])
            self.assertEqual(["llama-cpp/qwen-gguf-baseline"], kits[0]["recipes"])
            self.assertEqual(["llama-cpp/qwen-gguf-baseline"], kits[0]["eligible"])
            self.assertEqual([], kits[1]["recipes"])
            self.assertEqual(
                ["llama-cpp/big", "llama-cpp/qwen-gguf-baseline"],
                kits[1]["eligible"],
            )

    def test_kit_absent_curated_id_is_skipped(self):
        # Fixture trees without the curated llama-cpp recipes
        # still build: absent curated ids skip, empty members.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)
            result = self._run_builder(builder, root)
            self.assertEqual(0, result.returncode, result.stderr)
            catalog = json.loads(
                (root / "dist" / "catalog-v2.json").read_text(encoding="utf-8")
            )
            self.assertEqual(1, len(catalog["kits"]))
            self.assertEqual([], catalog["kits"][0]["recipes"])
            self.assertEqual(
                ["gufo/alpha", "gufo/zeta"], catalog["kits"][0]["eligible"]
            )

    def test_kit_over_floor_member_refuses_build(self):
        # Unit-level: validation runs against every configured
        # floor before tiers derive, so a lone 64 GiB curated
        # recipe (no 32 GiB tier emitted) still refuses.
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_catalog_under_test",
            REPO_ROOT / "scripts" / "build-catalog.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        recipes = [
            {
                "id": "llama-cpp/qwen-gguf-baseline",
                "memory": {"min_host_ram_gib": 64},
            }
        ]
        with self.assertRaises(ValueError) as caught:
            module.build_kits(recipes)
        self.assertIn("requires 64 GiB", str(caught.exception))

    def test_strict_kits_refuses_absent_curated_id(self):
        # --strict-kits (real-tree mode): a missing curated
        # recipe refuses instead of silently shrinking the kit.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)
            result = subprocess.run(
                [sys.executable, str(builder), "--strict-kits"],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(0, result.returncode)
            self.assertIn("unknown recipe id", result.stderr)
            self.assertFalse((root / "dist" / "catalog-v2.json").exists())

    def test_rebuild_byte_identical_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)
            self._write_tune(root, "tunes/ok.toml", tune_toml("gufo-alpha"))
            first_run = self._run_builder(builder, root)
            self.assertEqual(0, first_run.returncode, first_run.stderr)
            first_v2 = (root / "dist" / "catalog-v2.json").read_bytes()
            second_run = self._run_builder(builder, root)
            self.assertEqual(0, second_run.returncode, second_run.stderr)
            self.assertEqual(first_v2, (root / "dist" / "catalog-v2.json").read_bytes())

    def test_recipe_tune_key_fails_naming_tune_and_writes_no_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            content = recipe_toml("llama-cpp/with-ctx", "llama-cpp").replace(
                'engine = "llama-cpp"\n',
                'engine = "llama-cpp"\ncontext_length = 4096\n',
            )
            self._write_recipe(root, "recipes/llama-cpp/with-ctx.toml", content)
            result = self._run_builder(builder, root)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("strixd.tune.v1", result.stderr)
            self.assertFalse((root / "dist" / "catalog-v2.json").exists())

    def test_invalid_tune_writes_neither_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)
            bad = tune_toml("bad/tune")
            self._write_tune(root, "tunes/bad.toml", bad)
            result = self._run_builder(builder, root)
            self.assertNotEqual(0, result.returncode, result.stdout)
            self.assertFalse((root / "dist" / "catalog.json").exists())
            self.assertFalse((root / "dist" / "catalog-v2.json").exists())


class ShippedCatalogCompletenessTests(unittest.TestCase):
    """Build from the real shipped recipes/tunes tree, not only fixtures."""

    def _shipped_ids(self) -> tuple[list[str], list[str]]:
        recipe_ids = []
        for path in sorted((REPO_ROOT / "recipes").rglob("*.toml")):
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            recipe_ids.append(data["id"])
        tune_ids = []
        for path in sorted((REPO_ROOT / "tunes").glob("*.toml")):
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            tune_ids.append(data["id"])
        return sorted(recipe_ids), sorted(tune_ids)

    def _copy_shipped_tree(self, root: pathlib.Path) -> pathlib.Path:
        scripts_dir = root / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        for name in ("validate-recipes.py", "build-catalog.py"):
            shutil.copy2(REPO_ROOT / "scripts" / name, scripts_dir / name)
        shutil.copytree(REPO_ROOT / "recipes", root / "recipes")
        shutil.copytree(REPO_ROOT / "tunes", root / "tunes")
        return scripts_dir / "build-catalog.py"

    def _build_shipped_tree(self, root: pathlib.Path):
        builder = self._copy_shipped_tree(root)
        return subprocess.run(
            [sys.executable, str(builder), "--strict-kits"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_shipped_tree_build_emits_every_recipe_and_tune(self):
        expected_recipes, expected_tunes = self._shipped_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            result = self._build_shipped_tree(root)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn(
                f"with {len(expected_tunes)} tune(s) and {len(expected_recipes)} recipe(s)",
                result.stdout,
            )
            catalog_path = root / "dist" / "catalog-v2.json"
            self.assertTrue(catalog_path.is_file())
            self.assertFalse((root / "dist" / "catalog.json").exists())
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            emitted_recipes = [recipe["id"] for recipe in catalog["recipes"]]
            emitted_tunes = [tune["id"] for tune in catalog["tunes"]]
            self.assertEqual(expected_recipes, emitted_recipes)
            self.assertEqual(expected_tunes, emitted_tunes)
            self.assertEqual(len(expected_recipes), len(emitted_recipes))
            self.assertEqual(len(expected_tunes), len(emitted_tunes))
            self.assertTrue(
                all(
                    recipe["schema"] == "strixd.recipe.v2"
                    for recipe in catalog["recipes"]
                )
            )
            self.assertTrue(
                all(tune["schema"] == "strixd.tune.v1" for tune in catalog["tunes"])
            )

    def test_committed_catalog_matches_shipped_tree_and_rebuild(self):
        expected_recipes, expected_tunes = self._shipped_ids()
        committed_path = REPO_ROOT / "dist" / "catalog-v2.json"
        committed = json.loads(committed_path.read_text(encoding="utf-8"))
        self.assertEqual("strixd.catalog.v2", committed["schema"])
        self.assertEqual(
            expected_recipes, [recipe["id"] for recipe in committed["recipes"]]
        )
        self.assertEqual(expected_tunes, [tune["id"] for tune in committed["tunes"]])
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            result = self._build_shipped_tree(root)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(
                committed_path.read_bytes(),
                (root / "dist" / "catalog-v2.json").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
