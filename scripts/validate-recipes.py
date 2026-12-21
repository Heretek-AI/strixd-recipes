#!/usr/bin/env python3
"""Validate all strixd.recipe.v1 TOML files under recipes/."""
import pathlib
import sys
import tomllib

VALID_ENGINES = {
    "libosmos",
    "project-maya",
    "gufo",
    "crucible-strix-halo",
    "llama-cpp",
}
VALID_TIERS = {"model_dir", "nvme_tier_dir"}


def validate_recipe(path: pathlib.Path) -> list[str]:
    errors: list[str] = []
    with path.open("rb") as f:
        data = tomllib.load(f)

    if data.get("schema") != "strixd.recipe.v1":
        errors.append("schema must be 'strixd.recipe.v1'")
    for key in ("id", "name", "engine"):
        if not isinstance(data.get(key), str) or not data[key]:
            errors.append(f"missing or invalid string field '{key}'")

    engine = data.get("engine")
    if engine not in VALID_ENGINES:
        errors.append(f"invalid engine '{engine}'; expected one of {sorted(VALID_ENGINES)}")

    mem = data.get("memory")
    if not isinstance(mem, dict) or not isinstance(mem.get("estimated_ram_gib"), (int, float)):
        errors.append("memory.estimated_ram_gib must be a number")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts must be a non-empty list")
    else:
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                errors.append(f"artifacts[{idx}] must be a table")
                continue
            if art.get("tier") not in VALID_TIERS:
                errors.append(f"artifacts[{idx}].tier must be in {sorted(VALID_TIERS)}")
            if not isinstance(art.get("kind"), str) or not art["kind"]:
                errors.append(f"artifacts[{idx}].kind must be a non-empty string")
            if not isinstance(art.get("source"), str) or not art["source"]:
                errors.append(f"artifacts[{idx}].source must be a non-empty string")

    return errors


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    recipe_files = sorted((root / "recipes").rglob("*.toml"))
    if not recipe_files:
        print("ERROR: no recipe TOML files found under recipes/", file=sys.stderr)
        return 1

    failed = 0
    for path in recipe_files:
        errs = validate_recipe(path)
        if errs:
            failed += 1
            for err in errs:
                print(f"FAIL {path.relative_to(root)}: {err}", file=sys.stderr)
        else:
            print(f"OK   {path.relative_to(root)}")

    print(f"Validated {len(recipe_files)} recipe(s), failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
