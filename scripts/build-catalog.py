#!/usr/bin/env python3
"""Compile recipes/**/*.toml into deterministic catalogs (dual-publish).

``dist/catalog.json`` is ``strixd.catalog.v1`` (unchanged in the
dual-publish phase); ``dist/catalog-v2.json`` is
``strixd.catalog.v2`` carrying the same recipes plus ``tunes`` sorted
by Tune ``id``. Both use sorted JSON keys, so rebuilding from the same
inputs yields byte-identical output. Refuses to write either catalog
when any recipe or tune fails validation (see validate-recipes.py).
"""

import importlib.util
import json
import pathlib
import sys


def _load_validator():
    validator_path = pathlib.Path(__file__).resolve().parent / "validate-recipes.py"
    spec = importlib.util.spec_from_file_location("validate_recipes", validator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load validator from {validator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    validator = _load_validator()
    (
        recipe_files,
        data_by_path,
        errors_by_path,
        tune_files,
        tune_data_by_path,
        tune_errors_by_path,
    ) = validator.load_and_validate(root)

    if not recipe_files:
        print("ERROR: no recipe TOML files found under recipes/", file=sys.stderr)
        return 1

    failed = 0
    for path in recipe_files:
        for err in errors_by_path.get(path, []):
            print(f"FAIL {path.relative_to(root)}: {err}", file=sys.stderr)
            failed += 1
    for path in tune_files:
        for err in tune_errors_by_path.get(path, []):
            print(f"FAIL {path.relative_to(root)}: {err}", file=sys.stderr)
            failed += 1
    if failed:
        print(
            f"ERROR: {failed} validation error(s); catalog not written", file=sys.stderr
        )
        return 1

    recipes = sorted(
        (data_by_path[path] for path in recipe_files),
        key=lambda recipe: recipe["id"],
    )
    tunes = sorted(
        (tune_data_by_path[path] for path in tune_files),
        key=lambda tune: tune["id"],
    )
    catalog = {"schema": "strixd.catalog.v1", "recipes": recipes}
    catalog_v2 = {
        "schema": "strixd.catalog.v2",
        "recipes": recipes,
        "tunes": tunes,
    }

    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_path = dist_dir / "catalog.json"
    out_path.write_text(
        json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    out_v2_path = dist_dir / "catalog-v2.json"
    out_v2_path.write_text(
        json.dumps(catalog_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {out_path.relative_to(root)} with {len(recipes)} recipe(s); "
        f"wrote {out_v2_path.relative_to(root)} with {len(tunes)} tune(s) "
        f"and {len(recipes)} recipe(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
