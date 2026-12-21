# Implementation Notes

## Issue #1 (C1) — recipe schema, validator, catalog builder

- Sibling `Heretek-AI/strixd` has no `Recipe` serde struct yet (searched for
  `strixd.recipe.v1` / `estimated_ram_gib`); the schema is therefore derived
  from `docs/IMPLEMENTATION_PROMPT.md` §6 C1 and the 5 starter recipes, which
  agree on: `schema`, `id`, `name`, `engine`, `context_length`, `memory.*`,
  `launch.extra_args`, and `artifacts[]` (`kind`, `tier`, `source`).
- `sha256`, `overlays`, `drafter`, and `vision` are not used by any starter
  recipe. They are modelled as optional components with a `source` URI plus
  optional `sha256` (64-hex digest or `null`, per AGENTS.md rule 3) and an
  optional `tier`; a top-level `sha256` is also allowed for the primary
  weights digest. No digest values were invented.
- Source URI schemes are restricted to `hf://`, `https://`, and `local://`
  with a non-empty, whitespace-free remainder (IMPLEMENTATION_PROMPT C1).
- `scripts/validate-recipes.py` stays stdlib-only (`tomllib`): CI runs it
  with the runner's plain `python3`, which cannot be assumed to have the
  third-party `jsonschema` package (present locally, used only for one-off
  verification of the schema against the starters). The validator mirrors
  `schemas/recipe.schema.json` and additionally enforces the cross-field
  rules JSON Schema cannot express: global `id` uniqueness,
  `<engine>/<slug>` prefix matching `engine`, and the file living under
  `recipes/<engine>/`.
- `scripts/build-catalog.py` reuses the validator (refusing to emit a
  catalog on any validation error) and writes `dist/catalog.json` sorted by
  recipe `id` with sorted JSON keys for byte-identical rebuilds.
- Gotcha (IMPLEMENTATION_PROMPT §7): `O_DIRECT` Engram/KV artifacts must use
  `tier = "nvme_tier_dir"`, never `model_dir`; `id` stays globally unique in
  `<engine>/<slug>` format.
