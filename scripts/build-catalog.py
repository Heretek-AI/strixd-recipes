#!/usr/bin/env python3
"""Compile recipes/**/*.toml into one deterministic catalog (slim break).

``dist/catalog-v2.json`` is ``strixd.catalog.v2`` carrying the slim
``strixd.recipe.v2`` Recipes plus ``tunes`` sorted by Tune ``id``. It
uses sorted JSON keys, so rebuilding from the same inputs yields
byte-identical output. The pre-slim ``dist/catalog.json``
(``strixd.catalog.v1``) is no longer emitted (ADR-0005 Q7 slim break).
Refuses to write the catalog when any recipe or tune fails validation
(see validate-recipes.py).

First-run kits (S-60, issue #13): the catalog also carries ``kits``
— RAM tiers (``min_ram_gb`` = the tier floor, derived from the
distinct ``min_host_ram_gib`` values present) with curated recipe
membership per tier. Curated ids absent from a (fixture) tree are
skipped; the builder refuses to write when a curated member's
``min_host_ram_gib`` exceeds its kit floor.
"""

import importlib.util
import json
import pathlib
import sys


# Curated first-run kit membership (S-60): tier floor -> recipe ids.
# Ids absent from the tree under build are skipped (fixture trees
# build fine); an over-floor member refuses the build.
KIT_MEMBERSHIP: dict[int, list[str]] = {
    32: [
        "llama-cpp/qwen-gguf-baseline",
        "llama-cpp/qwen2.5-14b-q8-0",
        "llama-cpp/qwen2.5-32b-q4-k-m",
        "llama-cpp/qwen3-32b-q4-k-m",
    ],
    64: [],
    128: [],
}


def build_kits(recipes: list[dict]) -> list[dict]:
    """Derive deterministically-sorted kits from validated recipes.

    Tiers are the distinct ``min_host_ram_gib`` floors present,
    ascending. Each kit lists its curated members that exist and
    fit the floor (sorted), plus every recipe id at or below the
    floor (``eligible``, sorted) so pickers can offer the full
    set without re-deriving RAM rules. Curated ids absent from
    the tree are skipped; an over-floor curated member raises
    ValueError (the build refuses rather than shipping a kit
    that promises a recipe the host cannot run).
    """
    by_id = {recipe["id"]: recipe for recipe in recipes}
    floors = sorted({recipe["memory"]["min_host_ram_gib"] for recipe in recipes})
    kits: list[dict] = []
    for floor in floors:
        members = []
        for recipe_id in KIT_MEMBERSHIP.get(floor, []):
            recipe = by_id.get(recipe_id)
            if recipe is None:
                continue
            if recipe["memory"]["min_host_ram_gib"] > floor:
                raise ValueError(
                    f"kit tier {floor} GiB member {recipe_id} requires "
                    f"{recipe['memory']['min_host_ram_gib']} GiB host RAM"
                )
            members.append(recipe_id)
        kits.append(
            {
                "min_ram_gb": floor,
                "recipes": sorted(members),
                "eligible": sorted(
                    recipe["id"]
                    for recipe in recipes
                    if recipe["memory"]["min_host_ram_gib"] <= floor
                ),
            }
        )
    return kits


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
    try:
        kits = build_kits(recipes)
    except ValueError as err:
        print(f"ERROR: {err}; catalog not written", file=sys.stderr)
        return 1
    catalog_v2 = {
        "schema": "strixd.catalog.v2",
        "recipes": recipes,
        "tunes": tunes,
        "kits": kits,
    }

    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_v2_path = dist_dir / "catalog-v2.json"
    out_v2_path.write_text(
        json.dumps(catalog_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {out_v2_path.relative_to(root)} with {len(tunes)} tune(s) "
        f"and {len(recipes)} recipe(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
