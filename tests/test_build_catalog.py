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
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def recipe_toml(recipe_id: str, engine: str, tier: str = "model_dir") -> str:
    return textwrap.dedent(
        f"""\
        schema = "strixd.recipe.v1"
        id = "{recipe_id}"
        name = "Catalog Test Recipe ({recipe_id})"
        engine = "{engine}"
        context_length = 131072

        [memory]
        estimated_ram_gib = 16.0
        min_host_ram_gib = 32

        [launch]
        extra_args = []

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
            catalog_path = root / "dist" / "catalog.json"
            self.assertTrue(catalog_path.is_file())
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            self.assertEqual("strixd.catalog.v1", catalog["schema"])
            ids = [recipe["id"] for recipe in catalog["recipes"]]
            self.assertEqual(["gufo/alpha", "gufo/zeta"], ids)
            self.assertEqual(sorted(ids), ids)

    def test_rebuild_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            builder = self._make_tree(root)
            self._write_valid_tree(root)

            first_run = self._run_builder(builder, root)
            self.assertEqual(0, first_run.returncode, first_run.stderr)
            catalog_path = root / "dist" / "catalog.json"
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


if __name__ == "__main__":
    unittest.main()
