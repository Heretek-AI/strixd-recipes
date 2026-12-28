# strixd-recipes — Implementation Prompt (Live Repository Brief)

## 1. Mission

Maintain **`Heretek-AI/strixd-recipes`**, the declarative model **Recipe**
(`strixd.recipe.v2`) and reusable **Tune** (`strixd.tune.v1`) catalog consumed
by `Heretek-AI/strixd` for `libosmos`, `project-maya`, `gufo`,
`crucible-strix-halo`, and `llama-cpp`. Read this entire file before editing;
never invent model file URLs, revisions, licenses, or SHA-256 hashes.

A **Recipe** carries file facts only (identity, **Engine**, task, artifacts and
components, unified-RAM footprint). A **Tune** carries runtime configuration
(context length, launch flags, toggles). **Assignment** owns the binding between
a Recipe and a Tune and lives in `strixd`, not in this repository; Recipe files
never carry `context_length`, `launch`, toggles, or `tune_ref`.

## 2. How to Work

1. Work one GitHub issue per topic branch; never commit directly to `main`.
2. Keep Recipes, Tunes, catalog metadata, generated docs, and tests consistent
   in the same change. Never weaken or delete existing tests or validators.
3. Run the full local gate before every commit:

   ```sh
   python3 scripts/validate-recipes.py
   python3 scripts/build-catalog.py --strict-kits
   python3 scripts/validate-catalog.py
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
   ```

4. Stage explicit paths (`git add <file>...`), sign off commits
   (`git commit --signoff`), and never bypass hooks.
5. Record every discovery and discrepancy, with evidence, in `docs/NOTES.md`.
6. Only record SHA-256 digests verified directly from Hugging Face Hub API or
   upstream manifests; leave unverified digests `null` or omitted. Never invent
   license, gated, or acceptance metadata.
7. Stop after three identical failures on the same error and write down what
   was tried instead of looping.

## 3. Paths and Setup

- Repository root: `<REPO_ROOT>` (`Heretek-AI/strixd-recipes`).
- Required tools: `python3` (3.11+ with `tomllib`, standard library only — CI
  runs plain `python3` on `ubuntu-24.04` with no third-party Python packages),
  `git`, and `actionlint` for manual workflow linting. `jq` is optional.
- No Rust/Cargo toolchain is required. Generated schemas come from the sibling
  `Heretek-AI/strixd` repository and are mirrored here (see §5).

## 4. Verified Facts (Current Shipped Tree)

- `python3 scripts/validate-recipes.py` currently validates **22 recipes** and
  **22 tunes** with `failed=0` across the five Engines:
  `libosmos` (5), `project-maya` (4), `gufo` (5), `crucible-strix-halo` (4),
  `llama-cpp` (4).
- RecipeTask coverage currently is 20 `llm` (task omitted defaults to `llm`),
  1 `embedding`, and 1 `rerank`. The seven canonical RecipeTask values are
  `llm`, `embedding`, `rerank`, `tts`, `asr`, `decision`, and `image`.
- Every shipped Recipe has exactly one derived Tune whose id is the Recipe id
  with `/` replaced by `-` (for example `gufo/qwen3.8-27b` ->
  `gufo-qwen3.8-27b`); all 22 Tune ids are unique and Tunes live flat under
  `tunes/*.toml`.
- `memory.min_host_ram_gib` tiers currently present: 8 (2 recipes), 32 (13),
  48 (1), 64 (4), 128 (2).
- `scripts/build-catalog.py --strict-kits` emits deterministic sorted
  `dist/catalog-v2.json` with `schema = "strixd.catalog.v2"`, containing
  `recipes`, `tunes`, and `kits`. The shipped catalog has 22 recipes, 22 tunes,
  and 5 RAM kits (floors 8, 32, 48, 64, 128 GiB; the 32 GiB kit carries the
  curated four `llama-cpp` starter ids). The old v1 catalog output is
  intentionally gone and no legacy catalog file is emitted.
- Catalog metadata currently validates 57 model cards (50 MBufo-derived + 7
  strixd extra), 12 quant profiles, 37 quant format registry entries, 22 recipe
  provenance entries covering 41 sources, and 5 revision-pinned manifests
  (`failed=0`).
- Valid `engine` enum values: `libosmos`, `project-maya`, `gufo`,
  `crucible-strix-halo`, `llama-cpp`.
- Valid `artifacts[].tier` values: `model_dir` (general weights) and
  `nvme_tier_dir` (`O_DIRECT` NVMe Engrams / KV pools / expert offload).
- Catalog metadata schema ids currently shipped under `schemas/`:
  `strixd.recipe.v2`, `strixd.tune.v1`, `strixd.lineup.v1`,
  `strixd.model-card.v1`, `strixd.model-card-catalog.v1`,
  `strixd.quant-profiles.v1`, `strixd.recipe-provenance.v1`, and
  `strixd.artifact-manifest.v1`.
- `catalog_lib._resolve_path` rejects relative paths that resolve outside the
  current working directory (`escapes current directory`), including symlink
  escapes; absolute paths are resolved as given.

## 5. Target Layout

```text
<REPO_ROOT>/
├── AGENTS.md
├── GLOSSARY.md                          # shared vocabulary; byte-identical across repos
├── README.md
├── THIRD_PARTY_NOTICES.md
├── schemas/
│   ├── recipe.schema.json               # strixd.recipe.v2 (mirror of strixd-core output)
│   ├── tune.schema.json                 # strixd.tune.v1
│   ├── lineup.schema.json               # strixd.lineup.v1 (Assignment/Route envelope mirror)
│   ├── model-card.schema.json           # strixd.model-card.v1
│   ├── model-card-catalog.schema.json   # strixd.model-card-catalog.v1
│   ├── quant-profiles.schema.json       # strixd.quant-profiles.v1
│   ├── recipe-provenance.schema.json    # strixd.recipe-provenance.v1
│   └── artifact-manifest.schema.json    # strixd.artifact-manifest.v1
├── scripts/
│   ├── validate-recipes.py              # Recipe + Tune schema/cross-file validator
│   ├── build-catalog.py                 # compiles recipes/**/*.toml + tunes/*.toml -> dist/catalog-v2.json
│   ├── validate-catalog.py              # model cards, quant profiles, provenance, manifests, docs drift
│   ├── catalog_lib.py                   # shared catalog metadata helpers, path containment, quant advisory
│   ├── gguf.py                          # bounded GGUF header/tensor inventory parser
│   ├── safetensors.py                   # safetensors offset/overlap/shard/index validator
│   ├── model_scanner.py                 # local model directory scanner and companion pairing
│   ├── inspect-artifact.py              # CLI: inspect local GGUF/safetensors against catalog cards
│   └── verify-manifest.py               # build/verify revision-pinned multi-file manifests
├── recipes/
│   └── <engine>/*.toml                  # slim strixd.recipe.v2 Recipes, one per model variant
├── tunes/
│   └── *.toml                           # reusable strixd.tune.v1 Tunes (flat, unique slug ids)
├── catalog/
│   ├── model-cards.json                 # model capability cards and recipe links
│   ├── quant-profiles.json              # quant format registry, profiles, conversions, constraints
│   ├── recipe-provenance.json           # per-recipe source license/gated/provenance coverage
│   └── manifests/*.json                 # revision-pinned multi-file artifact manifests
├── dist/
│   └── catalog-v2.json                  # committed deterministic strixd.catalog.v2 output
├── docs/
│   ├── IMPLEMENTATION_PROMPT.md         # this file: mandatory contributor/agent brief
│   ├── MODEL_CATALOG.md                 # generated from catalog metadata; do not hand-edit
│   ├── PROVENANCE.md                    # provenance/manifest convention
│   ├── EVIDENCE.md                      # evidence-card convention
│   └── NOTES.md                         # implementation log with evidence
├── tests/
│   ├── test_validate_recipes.py         # Recipe/Tune/schema/task/real-tree tests
│   ├── test_build_catalog.py            # catalog builder, kits, completeness, determinism
│   ├── test_catalog_metadata.py         # cards/profiles/provenance/manifests/docs drift/path containment
│   ├── test_manifests.py                # manifest build/verify behavior
│   ├── test_lineup_schema.py            # lineup envelope schema contract
│   ├── test_artifact_parsers.py         # GGUF/safetensors/artifact inspection tests
│   └── test_attribution.py              # third-party notice/attribution tests
├── third_party/mbufo/LICENSE            # MBufo MIT license
├── third_party/mbufo/NOTICE
└── .github/workflows/
    ├── ci.yml                           # validate, build --strict-kits, unittest, actionlint
    ├── publish-catalog.yml              # publish catalog-v2 + recipe/tune schemas to Pages on main
    └── code-quality.yml, hygiene.yml, dead-code-and-deps.yml, ocr.yml  # fleet-managed checks
```

## 6. Current Contracts and Change Workflow

### Recipe (`strixd.recipe.v2`)

`schemas/recipe.schema.json` is generated from `strixd-core` in the sibling
`strixd` repository (single owner; mirrored byte-identically and drift-pinned
there) and validated in Python by `scripts/validate-recipes.py`. Required keys
are `schema`, `id`, `name`, `engine`, `memory`, and `artifacts`.

- `schema` must be `"strixd.recipe.v2"`.
- `id` is globally unique in `<engine>/<slug>` lowercase format, its prefix
  must match `engine`, and the file must live under `recipes/<engine>/`.
- `task` is optional and defaults to `llm`; when present it must be one of
  `llm`, `embedding`, `rerank`, `tts`, `asr`, `decision`, `image`.
- `memory` requires positive finite `estimated_ram_gib` and positive integer
  `min_host_ram_gib`; optional keys are `context_assumption` (positive integer
  tokens, advisory footprint budget), `kv_mib_per_1k_tokens` (positive
  integer), `source` (`measured`, `vendor`, `estimated`, default `estimated`),
  and `measured_on` (`YYYY-MM-DD`; required when `source = "measured"`).
- `artifacts` is a non-empty list of tables with `kind`, `tier`
  (`model_dir` or `nvme_tier_dir`), and `source`; optional `revision` and
  `sha256` (`null` or 64 lowercase/uppercase hex). `overlays` is a list of
  component tables; `drafter` and `vision` are optional component tables
  (`source` required; optional `tier`, `revision`, `sha256`); a boolean
  `vision` at Recipe top level is rejected because the vision toggle belongs
  to a Tune.
- `source` URIs must use `hf://`, `https://`, or `local://` with a non-empty,
  whitespace-free remainder. `revision` is a Hub branch/tag/commit name
  (slash-separated components, no `..`, no trailing `.`, no trailing `.lock`,
  no whitespace).
- Recipe top-level tune keys (`context_length`, `launch`, `tune_ref`,
  `speculation`, `enable_thinking`) are rejected with an error naming
  `strixd.tune.v1` as the replacement owner.

### Tune (`strixd.tune.v1`) and Assignment ownership

`schemas/tune.schema.json` and `scripts/validate-recipes.py` define Tunes.
Required keys are `schema` (`strixd.tune.v1`), `id` (single-segment slug, no
slash — deliberately unlike Recipe ids), `name`, and positive integer
`context_length`.

- `engine` is optional; absent in TOML or `null` means any Engine, otherwise
  it must be one of the five Engine values.
- `launch` is optional with `extra_args` (list of non-empty strings), `sentinel`
  (boolean), and `runner_configuration` (non-empty string without whitespace).
- Toggles `vision`, `speculation`, `enable_thinking` are booleans;
  `speculation_mode` is `off`, `auto`, `dspark`, `dflash2`, or `mtp`;
  `kv_cache_quant` is `f16`, `q8`, `k8v4`, `k4v8`, or `q4`.
- Cross-file checks pair each derived Tune (`id == recipe id with '/' -> '-'`)
  with its Recipe: a named `speculation_mode` requires a `[drafter]` component,
  and `vision = true` requires a `[vision]` component.
- **Assignment** is a persistent named binding of a Recipe to a Tune (with
  placement intent such as pinning). It is owned by `strixd` (`schemas/lineup.schema.json`,
  `strixd.lineup.v1`); a Route alias resolves through exactly one Assignment,
  so swapping the Recipe or Tune behind the Assignment leaves clients
  untouched. Runners select device/runtime variants through the Tune's
  `launch.runner_configuration`.

### Catalog metadata (`catalog/*.json`, `catalog/manifests/*.json`)

`scripts/validate-catalog.py` drives `scripts/catalog_lib.py` to validate all
model metadata against the live recipe tree:

- `catalog/model-cards.json` (`strixd.model-card-catalog.v1`): 57 cards with
  unique ids and unique `default_subdir`, match rules (repo/GGUF arch/config
  arch/filename wildcards), task/backend/speculative/KV/companion fields,
  evidence status, provenance, and license metadata. Every Recipe must be
  linked from exactly one card, card `recipe_ids` must resolve, and Recipe task
  must be compatible with the card task through `catalog_lib.TASK_TO_RECIPE`:
  `chat`/`chat_vision` -> `llm`, `embedding` -> `embedding`, `reranking` ->
  `rerank`, `asr` -> `asr`, `tts` -> `tts`, `image_generation` -> `image`,
  `decide` -> `decision`; `video_generation` and `ocr` have no RecipeTask
  mapping yet and warn.
- `catalog/quant-profiles.json` (`strixd.quant-profiles.v1`): 37 quant format
  registry entries with block geometry and 12 compatibility profiles with
  native/converted formats, memory-growth factors, and constraints. Used by
  `catalog_lib.quant_advisory` and `inspect-artifact.py`.
- `catalog/recipe-provenance.json` (`strixd.recipe-provenance.v1`): one entry
  per Recipe covering every artifact/component source URI with `license`,
  `gated`, `requires_acceptance`, and `verified_on`; `bound_artifact_sha256`
  must match any recipe digest it binds. Repository-level multi-file `hf://`
  sources need a manifest under `catalog/manifests/` or an explicit
  `access_error`, and their `manifest_sha256` must equal the canonical manifest
  hash.
- `catalog/manifests/*.json` (`strixd.artifact-manifest.v1`): 5 manifests pin
  full 40-hex revisions, repository, file paths/sizes/SHA-256/LFS metadata,
  license-file hash binding, `file_count`, `total_file_bytes`, and unsupported
  payloads. `scripts/verify-manifest.py build` and `verify` reject symlinks,
  pickle/checkpoint payloads, missing/extra/modified files, license-hash
  mismatches, and (with `--require-hf-metadata`) mismatched Hugging Face
  download metadata.
- `docs/MODEL_CATALOG.md` is generated by
  `python3 scripts/validate-catalog.py --write-docs`; validation fails when the
  committed file drifts from catalog metadata.

### Validators, builders, and tests

- `scripts/validate-recipes.py` validates every `recipes/**/*.toml` and
  `tunes/*.toml` file against the schema rules, unique ids, duplicate-id
  reporting on every colliding file, directory/engine/id consistency, and
  cross-file derived Tune checks. It prints advisory `WARN` lines (for example
  absent `memory.context_assumption`) without failing validation.
- `scripts/build-catalog.py` refuses to write output on any validation error,
  sorts Recipes and Tunes by id, derives kits from distinct
  `min_host_ram_gib` floors with curated `KIT_MEMBERSHIP` validation, and
  checks that the emitted Recipe/Tune ids match every discovered TOML file
  (missing, extra, or duplicate ids refuse the build). `--strict-kits` is the
  shipped-tree/CI mode: absent curated members or over-floor curated members
  refuse the build. Output is deterministic sorted JSON (`sort_keys=True`) and
  must stay byte-identical across rebuilds.
- `scripts/validate-catalog.py` options: `--root <tree>`, `--check` (accepted
  for documentation drift verification), `--write-docs`, and `--no-warnings`.
  It fails closed on metadata errors or stale `docs/MODEL_CATALOG.md` (drift
  is checked whenever `--write-docs` is not used).
- `scripts/catalog_lib.py` is the shared stdlib-only metadata library:
  catalog loading/validation, card matching, quant compatibility advisories,
  provenance/manifest validation, docs rendering, and safe relative path
  resolution inside the current working directory.
- `scripts/inspect-artifact.py` inspects local GGUF/safetensors artifacts or
  snapshots against the catalog; `scripts/gguf.py`, `scripts/safetensors.py`,
  and `scripts/model_scanner.py` are the portable parsers/scanner beneath it.
- `tests/` covers validator gates, all seven RecipeTask mappings, shipped-tree
  catalog completeness and determinism, catalog metadata drift, path
  containment, manifests, lineup schema, artifact parsers, and attribution.

### Adding or changing a Recipe

1. Verify upstream revisions, file paths, sizes, SHA-256 digests, licenses,
   gated status, and license-file hashes from Hugging Face Hub API / upstream
   manifests; never invent values.
2. Add or edit the slim Recipe under `recipes/<engine>/` and its matching Tune
   under `tunes/<derived-tune-id>.toml`; keep runtime settings out of the
   Recipe.
3. Link the Recipe from exactly one card in `catalog/model-cards.json` with a
   compatible task and refresh `counts` if cards changed.
4. Add/update the Recipe entry in `catalog/recipe-provenance.json` covering
   every source URI; for repository-level multi-file sources add a manifest
   under `catalog/manifests/` (or record an explicit `access_error`) and bind
   the canonical `manifest_sha256`.
5. Run the full gate in §2; regenerate `docs/MODEL_CATALOG.md` with
   `python3 scripts/validate-catalog.py --write-docs` when catalog metadata
   changed, then re-run `python3 scripts/validate-catalog.py --check`.
6. Commit the rebuilt deterministic `dist/catalog-v2.json` together with the
   Recipe, Tune, metadata, tests, and `docs/NOTES.md` entry.

## 7. Gotchas

1. Never place `O_DIRECT` Engram tables (40–200 GB) in `model_dir`; always
   assign `tier = "nvme_tier_dir"`.
2. Keep Recipe `id` globally unique in `<engine>/<slug>` format and matching the
   `recipes/<engine>/` directory.
3. Recipe files are `strixd.recipe.v2` file facts only; `context_length`,
   `launch`, toggles, and `tune_ref` belong to `strixd.tune.v1` / **Assignment**,
   never to a Recipe.
4. Tune ids are single-segment slugs; each shipped Recipe's derived Tune id is
   its Recipe id with `/` replaced by `-`. TOML has no null, so omit `engine`
   for any-Engine Tunes.
5. Never invent digests, revisions, licenses, gated flags, or measured
   footprints. Use `null`/omitted for unverified digests and record
   `access_error` rather than guessing inaccessible Hub metadata.
6. Repository-level multi-file `hf://` sources require either a pinned manifest
   under `catalog/manifests/` with matching `manifest_sha256` or an explicit
   `access_error` in provenance.
7. Do not hand-edit `docs/MODEL_CATALOG.md`; regenerate with
   `validate-catalog.py --write-docs`, and keep `dist/catalog-v2.json`
   deterministic and complete. The v1 catalog file is intentionally not
   emitted.
8. `build-catalog.py --strict-kits` requires every curated `KIT_MEMBERSHIP` id
   to be present and within its tier floor; never bypass it in CI.
9. Relative paths passed to `catalog_lib.load_json` must stay inside the
   current working directory (symlink escapes are rejected).
10. Do not modify `GLOSSARY.md` in this repository alone; it is byte-identical
    across sibling repositories with a drift pin elsewhere.

## 8. Definition of Done

- [ ] The untouched full gate in §2 passes (`validate-recipes.py`,
      `build-catalog.py --strict-kits`, `validate-catalog.py`,
      `unittest discover`).
- [ ] `dist/catalog-v2.json` is deterministically rebuilt and includes every
      shipped Recipe and Tune; no stale catalog output is emitted.
- [ ] Every Recipe has a linked compatible model card, task mapping, provenance
      coverage, and (when repo-level multi-file) a pinned manifest or explicit
      `access_error`.
- [ ] `docs/MODEL_CATALOG.md` is current and tests cover any new behavior.
- [ ] `docs/NOTES.md` records discoveries and evidence; commits are signed off
      with explicit staged paths and no generated caches.
