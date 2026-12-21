#!/usr/bin/env python3
"""Compile recipes/**/*.toml into a deterministic dist/catalog.json.

Output is sorted by recipe ``id`` with sorted JSON keys, so rebuilding
from the same inputs yields byte-identical output. Refuses to write a
catalog when any recipe fails validation (see validate-recipes.py).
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
    recipe_files, data_by_path, errors_by_path = validator.load_and_validate(root)

    if not recipe_files:
        print("ERROR: no recipe TOML files found under recipes/", file=sys.stderr)
        return 1

    failed = 0
    for path in recipe_files:
        for err in errors_by_path.get(path, []):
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
    catalog = {"schema": "strixd.catalog.v1", "recipes": recipes}

    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_path = dist_dir / "catalog.json"
    out_path.write_text(
        json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out_path.relative_to(root)} with {len(recipes)} recipe(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
