# strixd-recipes — Implementation Prompt (Spoonfeeder Brief)

## 1. Mission

Build **`Heretek-AI/strixd-recipes`**, the declarative model **Recipe** catalog (`strixd.recipe.v1`) consumed by `Heretek-AI/strixd` for `libosmos`, `project-maya`, `gufo`, `crucible-strix-halo`, and `llama-cpp`. Read this entire file before editing; never invent model file URLs or SHA-256 hashes.

## 2. How to Work

1. Complete milestones **in order (C1 -> C3)**, one GitHub issue and one topic branch (`feat/c<N>-<slug>`) per milestone.
2. Run `python3 scripts/validate-recipes.py` before every commit; never weaken validation.
3. Stage explicit paths (`git add <file>...`), sign off commits (`git commit --signoff`), never push directly to `main`.
4. Only record SHA-256 digests verified directly from Hugging Face Hub API / upstream manifests; leave unverified digests omitted or `null`.

## 3. Paths and Setup

- Repository root: `<REPO_ROOT>` (`Heretek-AI/strixd-recipes`).
- Required tools: `python3` (3.11+ with `tomllib`), `jq`, `actionlint`.

## 4. Verified Facts

- `python3 scripts/validate-recipes.py` currently validates 5 starter recipes (`libosmos`, `project-maya`, `gufo`, `crucible-strix-halo`, `llama-cpp`) with `failed=0`.
- Valid `engine` enum values: `libosmos`, `project-maya`, `gufo`, `crucible-strix-halo`, `llama-cpp`.
- Valid `artifacts[].tier` values: `model_dir` (general weights) and `nvme_tier_dir` (`O_DIRECT` NVMe Engrams / KV pools / expert offload).

## 5. Target Layout

```text
<REPO_ROOT>/
├── GLOSSARY.md
├── schemas/recipe.schema.json          # Formal JSON Schema for strixd.recipe.v1
├── scripts/
│   ├── validate-recipes.py             # Schema + duplicate-ID + tier validator
│   └── build-catalog.py                # Compiles recipes/**/*.toml -> dist/catalog.json
├── recipes/
│   ├── libosmos/*.toml
│   ├── project-maya/*.toml
│   ├── gufo/*.toml
│   ├── crucible-strix-halo/*.toml
│   └── llama-cpp/*.toml
└── .github/workflows/
    ├── ci.yml
    ├── hygiene.yml
    └── publish-catalog.yml
```

## 6. Milestones (Small Slices — One GitHub Issue Each)

### C1 — Formal Recipe Schema & Catalog Builder
- **Do:**
  - Write `schemas/recipe.schema.json` covering `strixd.recipe.v1` (including optional `sha256`, `overlays`, `drafter`, `vision`, `context_length`, `memory.estimated_ram_gib`, `memory.min_host_ram_gib`, `launch.extra_args`).
  - Upgrade `scripts/validate-recipes.py` to enforce unique `id` across all files, directory-matches-engine (`recipes/<engine>/`), and valid `source` URI schemes (`hf://`, `https://`, `local://`).
  - Write `scripts/build-catalog.py` outputting deterministic sorted `dist/catalog.json` with `schema: "strixd.catalog.v1"`.
- **Acceptance:** `python3 scripts/validate-recipes.py` and `python3 scripts/build-catalog.py` exit 0; `jq -e '.schema == "strixd.catalog.v1" and (.recipes | length >= 5)' dist/catalog.json` exits 0.

### C2 — Verified Strix Halo Model Recipes
- **Do:**
  - Verify upstream model pack lists from `mrsirg97-rgb/libosmos`, `mw00/project-maya`, `gufo-org/gufo`, `jaedync/crucible-strix-halo`, and `ggml-org/llama.cpp` and add curated recipes for 32 GB, 64 GB, and 128 GB Strix Halo systems (including `nvme_tier_dir` Engram / KV pool entries where applicable).
- **Acceptance:** `python3 scripts/validate-recipes.py` passes with >= 15 recipes spanning all 5 engines and 0 duplicate IDs.

### C3 — Automated `catalog.json` GitHub Pages Publishing
- **Do:**
  - Add `.github/workflows/publish-catalog.yml` (pinned SHAs) running `validate-recipes.py`, `build-catalog.py`, and publishing `catalog.json` + `schemas/recipe.schema.json` to GitHub Pages on push to `main`.
- **Acceptance:** `actionlint .github/workflows/*.yml` exits 0.

## 7. Gotchas

1. Never place `O_DIRECT` Engram tables (40–200 GB) in `model_dir`; always assign `tier = "nvme_tier_dir"`.
2. Keep `id` globally unique in `<engine>/<slug>` format.

## 8. Definition of Done

- [ ] Milestones C1–C3 merged with green CI.
- [ ] `catalog.json` is generated deterministically and published for `strixd` to consume.
