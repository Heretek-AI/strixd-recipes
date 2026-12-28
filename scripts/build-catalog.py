#!/usr/bin/env python3
"""Compile recipes/**/*.toml into one deterministic catalog (slim break).

``dist/catalog-v2.json`` is ``strixd.catalog.v2`` carrying the slim
``strixd.recipe.v2`` Recipes plus ``tunes`` sorted by Tune ``id``. It
uses sorted JSON keys, so rebuilding from the same inputs yields
byte-identical output. The pre-slim ``dist/catalog.json``
(``strixd.catalog.v1``) is no longer emitted (ADR-0005 Q7 slim break).
Refuses to write the catalog when any recipe or tune fails validation
(see validate-recipes.py), or when the emitted recipe/tune ids do not match
the discovered TOML files.

First-run kits (S-60, issue #13): the catalog also carries ``kits``
— RAM tiers (``min_ram_gb`` = the tier floor, derived from the
distinct ``min_host_ram_gib`` values present) with curated recipe
membership per tier. Curated membership is validated against every
configured floor before tiers are derived: a present curated
member over its floor refuses the build; absent curated ids are
skipped in fixture builds and refused under ``--strict-kits``
(the shipped-tree / CI mode), so removing or renaming a curated
recipe cannot silently shrink the published kit.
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


def build_kits(recipes: list[dict], strict: bool = False) -> list[dict]:
    """Derive deterministically-sorted kits from validated recipes.

    Curated membership is validated against every configured
    floor first (independent of emitted tiers): a present
    curated member over its floor raises ValueError; an absent
    curated id raises only under `strict` (real-tree builds).
    Tiers are then the distinct ``min_host_ram_gib`` floors
    present, ascending, each listing its present curated
    members (sorted) plus every recipe id at or below the
    floor (``eligible``, sorted).
    """
    by_id = {recipe["id"]: recipe for recipe in recipes}
    for floor, member_ids in KIT_MEMBERSHIP.items():
        for recipe_id in member_ids:
            recipe = by_id.get(recipe_id)
            if recipe is None:
                if strict:
                    raise ValueError(
                        f"kit tier {floor} GiB names unknown recipe id: {recipe_id}"
                    )
                continue
            if recipe["memory"]["min_host_ram_gib"] > floor:
                raise ValueError(
                    f"kit tier {floor} GiB member {recipe_id} requires "
                    f"{recipe['memory']['min_host_ram_gib']} GiB host RAM"
                )
    floors = sorted({recipe["memory"]["min_host_ram_gib"] for recipe in recipes})
    kits: list[dict] = []
    for floor in floors:
        members = [
            recipe_id
            for recipe_id in KIT_MEMBERSHIP.get(floor, [])
            if recipe_id in by_id
        ]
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


def _completeness_errors(
    kind: str, expected_ids: list[str], emitted_ids: list[str]
) -> list[str]:
    """Compare discovered TOML ids with the ids the catalog is about to emit."""
    errors: list[str] = []
    expected = set(expected_ids)
    emitted = set(emitted_ids)
    if len(emitted_ids) != len(emitted):
        errors.append(f"{kind} output contains duplicate id(s)")
    missing = sorted(expected - emitted)
    extra = sorted(emitted - expected)
    if missing:
        errors.append(f"{kind} output is missing discovered id(s): {', '.join(missing)}")
    if extra:
        errors.append(f"{kind} output contains undiscovered id(s): {', '.join(extra)}")
    if not errors and len(emitted_ids) != len(expected_ids):
        errors.append(
            f"{kind} output count {len(emitted_ids)} != discovered count {len(expected_ids)}"
        )
    return errors


def _load_validator():
    validator_path = pathlib.Path(__file__).resolve().parent / "validate-recipes.py"
    spec = importlib.util.spec_from_file_location("validate_recipes", validator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load validator from {validator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    strict_kits = "--strict-kits" in args
    unknown = [arg for arg in args if arg != "--strict-kits"]
    if unknown:
        print(f"ERROR: unknown argument(s): {' '.join(unknown)}", file=sys.stderr)
        return 2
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
    completeness_errors = _completeness_errors(
        "recipe",
        [data_by_path[path]["id"] for path in recipe_files],
        [recipe["id"] for recipe in recipes],
    ) + _completeness_errors(
        "tune",
        [tune_data_by_path[path]["id"] for path in tune_files],
        [tune["id"] for tune in tunes],
    )
    if completeness_errors:
        for error in completeness_errors:
            print(f"ERROR: {error}; catalog not written", file=sys.stderr)
        return 1
    try:
        kits = build_kits(recipes, strict=strict_kits)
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
