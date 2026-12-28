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

## Issue #2 (C2)

- 13 new Recipes added (18 total: `libosmos` 4, `project-maya` 4, `gufo` 3,
  `crucible-strix-halo` 3, `llama-cpp` 4, counting the 5 unchanged starters).
  `min_host_ram_gib` tiers present: 32 (13 Recipes), 64 (4), 128 (1).
- Every upstream repo below was re-verified with
  `curl -s https://huggingface.co/api/models/<owner>/<repo>?blobs=true`.
  A cross-check script compared every file-level `hf://` artifact and
  component digest in the new Recipes against the API `lfs.sha256` values:
  27 paths matched, 0 mismatches. Sizes below are API `size` bytes unless
  stated as GiB (bytes / 2^30). RAM rule used throughout:
  `estimated_ram_gib` >= weights GiB + KV headroom, and
  `min_host_ram_gib` is the smallest of 32/64/128 strictly greater than
  `estimated_ram_gib`. Engram and n-gram artifacts sit in
  `tier = "nvme_tier_dir"` (`nvme-offload` kind) in the Tier Store and are
  not counted as resident RAM. Repo-level multi-file weights carry no
  digest (`sha omitted — unverified`: there is no single-file digest).

### libosmos

- `libosmos/osmos35b-qat`: `mrsirg97-rgb/osmos35b-GGUF/osmos35b-Q2_0-QAT-Q8_0.gguf`
  (16588982688 B, sha256 `2e2d96f4...45f918` from the API and SHA256SUMS),
  plus the paired Engram
  `unsloth/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf_file`
  (40960917696 B, sha256 `a58ad32b...16a68f` from the API); the osmos35b
  README states the Engram table is byte-identical to upstream
  Qwen4-35B-A3B, and the exact path was verified in the unsloth repo.
  Context 262144. Estimated 20.0 GiB (15.45 GiB weights + headroom),
  32 GiB tier.
- `libosmos/osmos15b-q8_0`: `mrsirg97-rgb/osmos15b/osmos15b-Q8_0.gguf`
  (15971709984 B, sha256 `2ada0f2e...96eb3b` from the API).
  Context 524288 (512K native, per the repo README).
  Estimated 19.0 GiB, 32 GiB tier.
- `libosmos/osmos35b-qat-bf16`: `mrsirg97-rgb/osmos35b-GGUF/osmos35b-Q2_0-QAT-BF16.gguf`
  (19286014368 B, sha256 `d4ebcb93...32d8115` from the API and SHA256SUMS),
  plus the same paired Engram as `osmos35b-qat` (the upstream README says
  either GGUF pairs with it). Context 262144. Estimated 22.5 GiB, 32 GiB tier.

### project-maya

- `project-maya/qwen4-fitq-4.0bpw`:
  `peasantsmith/Qwen4-35B-A3B-FITQ/Qwen4-35B-A3B-FITQ-4.0bpw/model.fitq`
  (30174578560 B, sha256 `ef91c387...135955` from the API; the upstream
  `model.fitq.sha256` agrees). One file holds weights, the MTP drafter,
  and the n-gram table, so it is a single `model_dir` weights artifact.
  Context 262144 (Qwen4 base length; the FITQ README serve examples use
  131072). Estimated 33.0 GiB (28.10 GiB + headroom), 64 GiB tier.
- `project-maya/inkling-2-mini-maya-l`:
  `peasantsmith/Inkling-2-Mini-Maya-GGUF/Maya-L/Inkling-2-Mini-Maya-L-NVFP4.gguf`
  (17629759680 B, sha256 `1945d7b2...f54a`), vision component
  `vision/mmproj-Inkling-2-Mini-BF16.gguf` (641805760 B, sha256
  `2c165c78...a666e7`), drafter component
  `drafter/dspark-Inkling-2-Mini-Q8_0.gguf` (402278560 B, sha256
  `2ec78510...f3773`), all from the API. Context 1048576 (README: up to
  the 1M-token context). Estimated 21.0 GiB, 32 GiB tier.
- `project-maya/ling-3.2-air-maya-s`:
  `peasantsmith/Ling-3.2-air-Maya-GGUF/Ling-3.2-air-Maya-S-IQ2_XXS.gguf`
  (36912008640 B, sha256 `9fed99fc...0dd74` from the API), vision component
  `vision/Ling-3.2-air-mmproj-BF16.gguf` (869332480 B, sha256
  `4a6c6063...17bb`). Context 262144. Estimated 39.0 GiB (34.38 GiB +
  vision + KV headroom), 64 GiB tier. The larger Maya-M file in the same
  repo was not used.

### gufo

- `gufo/qwen4-35b-a3b-dflash2`: weights shards
  `unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
  (24719106144 B, sha256 `df7f699d...1e6`) and
  `...-00002-of-00002.gguf` (11520258240 B, sha256 `419b9385...dc4b4`),
  plus drafter component
  `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
  (240356608 B, sha256 `a03cca1d...e0cac` from the API, matching the
  upstream README table). Launch uses `--dflash2` to engage the drafter
  component.
  Context 262144. Estimated 38.0 GiB (33.75 GiB shards + headroom),
  64 GiB tier.
- `gufo/qwen3.8-27b`: `unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf`
  (17659407264 B, sha256 `2a5f3565...1211` from the API). Context 262144.
  Estimated 20.5 GiB, 32 GiB tier. The MTP file in the same repo
  (`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, 1369590656 B) was verified but is not
  bound as a drafter component in this Recipe.
- Dropped optional `gufo` Flash-Next Recipe: both upstreams verified
  (`unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q4_K_XL shards
  10946618 + 49720539552 + 32803030176 + 28800138432 B, and
  `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`
  362124704 B, sha256 `2f174e59...57ff0`), but the shard total
  (103.69 GiB including the shared tail shard) sits above the cited
  91-96 GiB Gufo range and would land on the 128 GiB tier already covered
  by the crucible-strix-halo Flash-Next EXL3 Recipe below. No recipe
  substitution was needed to meet the C2 acceptance counts.

### crucible-strix-halo

- Dropped optional `crucible-strix-halo/flash-next-exl3-4.05bpw`: the
  `turboderp/Qwen3.8-Flash-Next-exl3` pack lives only on branch
  `4.05bpw_h6_ng6` (nine model shards totalling 67709213431 B,
  `ngram_embedding.safetensors` 39040193720 B, `vision_k6.safetensors`
  561389181 B, verified via `/revision/4.05bpw_h6_ng6?blobs=true`), while
  the repo `main` branch holds no weights. No `strixd.recipe.v1` source
  convention encodes a Hub revision, and inventing one (e.g. `@<branch>`
  in the URI) is out of scope for C2; the recipe is dropped rather than
  shipped with a bare repo source that resolves to an empty tree.
  Revisit once a revision encoding is agreed with Depth-0.
- `crucible-strix-halo/deepseek-v4.1-flash-exl3`: repo-level weights
  `hf://tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` (sha omitted —
  unverified, multi-file set; the 18 model shards total 118028906499 B =
  109.92 GiB), plus Engram artifacts `engram-00001-of-00002.safetensors`
  (101535150936 B, sha256 `d2f2b00b...dc7bf`) and
  `engram-00002-of-00002.safetensors` (101537926640 B, sha256
  `56f2a0e3...0e9ead`) in `nvme_tier_dir`. Context 1048576.
  Estimated 118.0 GiB (109.92 GiB weights + headroom), 128 GiB tier.
- `crucible-strix-halo/qwen4-exl3-5.05bpw`: repo-level weights
  `hf://ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw` (sha omitted —
  unverified, multi-file set; the four model shards total 25379047955 B =
  23.64 GiB), plus `ngram_embedding.safetensors` (20800491560 B, sha256
  `786bbbd8...3ce5`) in `nvme_tier_dir`. Context 262144.
  Estimated 28.0 GiB (23.64 GiB weights + headroom; n-gram table resides
  in the Tier Store), 32 GiB tier.

### llama-cpp

- `llama-cpp/qwen3-32b-q4-k-m`: `Qwen/Qwen3-32B-GGUF/Qwen3-32B-Q4_K_M.gguf`
  (19762149024 B, sha256 `efd97156...f689` from the API). Context 131072
  (YaRN): the model card states 32768 natively and 131072 tokens with
  YaRN, and that card statement is the basis for the 131072 value.
  Estimated 22.5 GiB, 32 GiB tier.
- `llama-cpp/qwen2.5-32b-q4-k-m`: five shards
  `Qwen/Qwen2.5-32B-Instruct-GGUF/qwen2.5-32b-instruct-q4_k_m-0000{1..5}-of-00005.gguf`
  (3961498272, 3948996064, 3993478688, 3950347744, 3997015616 B;
  18.49 GiB total; per-shard sha256 values from the API in the Recipe).
  Context 131072 (YaRN; README: full 32768, up to 131072 with YaRN).
  Estimated 23.0 GiB, 32 GiB tier (smallest tier that fits, per the
  RAM rule above).
- `llama-cpp/qwen2.5-14b-q8-0`: four shards
  `Qwen/Qwen2.5-14B-Instruct-GGUF/qwen2.5-14b-instruct-q8_0-0000{1..4}-of-00004.gguf`
  (3975711104, 3953267776, 3986695424, 3785923680 B; 14.62 GiB total;
  per-shard sha256 values from the API in the Recipe). Context 131072
  (YaRN, as above). Estimated 18.0 GiB, 32 GiB tier.

### Contract observation (flag for Depth-0, not changed in C2)

- The Rust sibling contract (`strixd-core::Recipe`, with
  `deny_unknown_fields`) requires `context_length` and
  `memory.min_host_ram_gib` (a `u64`), and validates source strings
  against embedded `..` substrings. The JSON schema and the Python
  validator treat both fields as optional (schema `memory.required` is
  only `estimated_ram_gib`). Every C2 Recipe therefore sets both fields
  (integer tiers 32/64/128), so each Recipe satisfies the stricter Rust
  contract. Aligning the schema/validator optionality with Rust is left
  for Depth-0; C2 touched no schema, validator, or workflow files.

## Issue #3 (C3)

- Added `.github/workflows/publish-catalog.yml` (`Publish catalog`): on
  push to `main` only, it checks out the tree, validates every Recipe
  with `python3 scripts/validate-recipes.py`, rebuilds the catalog with
  `python3 scripts/build-catalog.py` (which refuses to write output on
  any validation error), stages the site, and deploys it to GitHub
  Pages. The scripts are stdlib-only (the validator uses `tomllib`), so
  the runner's plain `python3` on `ubuntu-24.04` suffices and no
  `actions/setup-python` step is needed, matching `ci.yml`.
- Every `uses:` is pinned to a full-length commit SHA with a `# vX.Y.Z`
  comment (no mutable tags or branches). Each pin was verified against
  the GitHub API tag object at
  `repos/<owner>/<repo>/git/ref/tags/<tag>`; all four tags are
  lightweight and point directly at the commit below (none had moved):
  - `actions/checkout` v7.0.1 =
    `3d3c42e5aac5ba805825da76410c181273ba90b1` (same pin as `ci.yml`).
  - `actions/configure-pages` v6.0.0 =
    `45bfe0192ca1faeb007ade9deae92b16b8254a0d`.
  - `actions/upload-pages-artifact` v5.0.1 =
    `184611a949513b20f61dfa428290541c8711cfdf`.
  - `actions/deploy-pages` v5.0.1 =
    `368f82528645a54fb793d4d04e342629a3f51346`.
- Trigger/permissions rationale: `on: push: branches: [main]` only —
  publishing happens from the merged result, never from a pull request.
  Top-level `permissions: contents: read`; the job re-declares
  `contents: read` and adds only the Pages deployment rights
  `pages: write` and `id-token: write`. A top-level
  `concurrency: { group: pages, cancel-in-progress: false }` serializes
  deployments so two pushes to `main` cannot race a Pages release.
- Step order follows the official Pages deployment pattern: checkout
  (`persist-credentials: false`, as in `ci.yml`), validate, build,
  stage, then `configure-pages` (enables Pages before the upload),
  `upload-pages-artifact`, and finally `deploy-pages` with
  `id: deployment`. The job targets the `github-pages` environment
  whose URL is `steps.deployment.outputs.page_url`.
- Staging layout: the workflow copies `dist/catalog.json` to
  `site/catalog.json` and `schemas/recipe.schema.json` to
  `site/recipe.schema.json`, then uploads `site/` as the Pages
  artifact. The site root therefore serves `/catalog.json` (the
  `strixd.catalog.v1` document listing every Recipe across all five
  Engines, with Tier Store artifacts still described by their
  `model_dir` / `nvme_tier_dir` tiers) and `/recipe.schema.json`.
  The staging directory is created only in the workflow (verified
  locally under `/tmp`); nothing staging-shaped is committed.
- Follow-up for Depth-0/the repository owner (not a blocker for this
  change): GitHub Pages must be enabled in the repository settings
  with "GitHub Actions" as the source. Until then the
  `configure-pages` / `deploy-pages` steps will fail on push to
  `main`; this is also stated in the workflow header comment.
- Verification: the full local gate
  `python3 scripts/validate-recipes.py && python3 scripts/build-catalog.py && actionlint .github/workflows/*.yml`
  exited 0 (`Validated 18 recipe(s), failed=0`, catalog rewritten with
  18 Recipes, `actionlint` clean). Rebuilding did not change the
  tracked `dist/catalog.json` (SHA-256 unchanged before/after), which
  confirms the published catalog matches the committed one.

## Issue #2 follow-up — `revision` field and required fields

- Decision (Depth-0, 2026-12-21): add an optional `revision` field to the
  `strixd.recipe.v1` contract everywhere instead of dropping
  revision-only packs, and tighten `context_length` and
  `memory.min_host_ram_gib` from optional to required. This resolves the
  C2 contract observation above and reinstates the dropped
  `crucible-strix-halo/flash-next-exl3-4.05bpw` Recipe (19 Recipes total).
- Placement mirrors `sha256`, which already lives at all three levels:
  top-level `revision` declares the primary weights revision,
  `artifacts[].revision` pins one artifact source, and a component
  (`overlays[]` / `drafter` / `vision`) `revision` pins that component
  source. A source-level revision is authoritative for its source when
  present; the reinstated Recipe sets both levels to the same value
  because it has a single repo-level weights artifact. The schema
  (`$defs/revision`, referenced from all three levels,
  `additionalProperties: false` unchanged) and the validator
  (`REVISION_RE` plus `_valid_revision`, allowed-keys sets at all three
  levels) enforce the identical grammar. The validator also rejects
  non-string values via an `isinstance(..., str)` guard before matching,
  and uses `re.fullmatch`, never `re.match` with `$`.
- Pattern rationale: `revision` is a Hub branch name, tag, or full
  commit SHA, so the grammar is one or more slash-separated ASCII
  components, each starting with an alphanumeric and continuing with
  alphanumerics, `.`, `_`, or `-`, additionally banning `..`, a trailing
  `.`, and a trailing `.lock`. That charset excludes whitespace and
  control characters and every git-forbidden punctuation character
  (`~ ^ : ? * [ \ @`, DEL) by construction, mirrors the strictness of
  the existing `id` and `source` patterns, and accepts both
  `4.05bpw_h6_ng6` and a 40-hex commit SHA. Absent `revision` remains
  valid and means "fetch at the source's default revision" (`main`).
- Required-field tightening: top-level `required` now includes
  `context_length`, and `memory.required` is now
  `["estimated_ram_gib", "min_host_ram_gib"]`, matching the required
  `u64` fields in `strixd-core::Recipe` / `RecipeMemory`.
  `min_host_ram_gib` is also tightened from `number` to integer
  (`minimum: 1` in the schema, positive-`int` in the validator) to match
  the Rust `u64`. Verified against the stacked C3 tree before relying
  on it: all 18 existing Recipes already set both fields (integer tiers
  32/64/128), so no existing Recipe needed editing.
- Dropped-recipe recovery:
  `recipes/crucible-strix-halo/flash-next-exl3-4.05bpw.toml` is the
  verbatim C2 content from commit `06755db` (dropped in `d36e26c`),
  plus `revision = "4.05bpw_h6_ng6"` at recipe and artifact level.
  Corroborated against the Hub API at
  `/revision/4.05bpw_h6_ng6?blobs=true` (commit
  `55a732e0c4c3d4614bc42b68493bb930d9b02c0a`): nine model shards
  totalling 67709213431 B, `ngram_embedding.safetensors` 39040193720 B,
  and `vision_k6.safetensors` 561389181 B (99.94 GiB of safetensors),
  matching the original C2 notes; the repo `main` branch holds no
  weights. Repo-level multi-file weights still carry no digest
  (`sha256` omitted — unverified, per the C2 convention). Context
  524288, estimated 108.0 GiB, 128 GiB tier, `--speculative` launch, and
  the `model_dir` weights tier are unchanged from the dropped Recipe.
- Catalog: `scripts/build-catalog.py` needs no change. It passes parsed
  Recipe tables through generically (sorted by `id`, sorted JSON keys),
  so `revision` flows into `dist/catalog.json` automatically once the
  validator allows the key; the rebuild was verified to carry it.
- Rust contract mismatch (flagged, not edited here): the sibling
  `strixd-core::Recipe`, `RecipeArtifact`, and `RecipeComponent` structs
  have no `revision` field yet and use `deny_unknown_fields`, so the
  Rust parser will reject the reinstated Recipe until the queued Rust
  mirror (optional `revision` on the recipe and on
  artifact/component sources, mirroring `sha256`) lands in `strixd`.
  Field naming chosen here (`revision` at the same three levels as
  `sha256`) is intended to match that mirror exactly.
- Tests: this repo has no Python test harness (`scripts/` holds only
  the validator and catalog builder, and CI runs only the validator),
  so no test file was added. The tightening was instead proven with a
  one-off regression exercise against a real Recipe dict that failed
  on the pre-change validator (missing `context_length` and missing
  `min_host_ram_gib` accepted; valid `revision` rejected as an unknown
  key) and passes after the change: valid revision accepted, absent
  revision still valid, empty/whitespace/bad-character revisions
  rejected, and both missing-required cases rejected.

## Issue #14 (S-13) — Python validator/catalog tests + workflow lint

- Scope is tests + CI wiring only: `scripts/validate-recipes.py`,
  `scripts/build-catalog.py`, `schemas/`, `recipes/`, and `dist/` were
  not changed by this issue. No validator bug was exposed by the new
  tests (all seeded-bad cases fail validation as expected).
- Test approach (stdlib `unittest` only, matching the plain `python3`
  on `ubuntu-24.04` CI runners — no `pytest`/`jsonschema` assumed):
  - `tests/test_validate_recipes.py` (49 tests) loads the hyphenated
    validator via `importlib.util.spec_from_file_location`, the same
    pattern as `scripts/build-catalog.py._load_validator`. A
    `valid_recipe()` builder returns a fresh dict per call (plus a
    `full_featured_recipe()` with `revision`/`sha256`/`drafter`/
    `vision`/`overlays`); each fail case mutates a copy and asserts on
    the returned error list, using `subTest` for case tables. Covered
    gates (≥5 fail cases each): SHA-256 length 63/65 (proving
    `re.fullmatch` anchoring), non-hex and non-string digests, and
    uppercase-hex accepted; `context_length` missing/0/float/bool;
    `memory.min_host_ram_gib` missing/0/float/bool;
    `memory.estimated_ram_gib` 0/negative/`inf`/`nan`/bool;
    unknown top-level, `memory`, `launch`, artifact, and component
    keys (allowed-keys); `id`/Engine prefix mismatch, malformed `id`,
    invalid Engine, and Recipe in the wrong `recipes/<engine>/`
    directory; bad `revision` values (`""`, `"a..b"`, trailing `.`,
    `.lock` suffix, whitespace, non-string `int`) vs. valid
    (`"4.05bpw_h6_ng6"`, `"art/1.0"`, 40-hex) at recipe, artifact, and
    component level; bad `source` schemes, empty remainder, and
    whitespace; empty/missing artifacts, bad artifact `tier`, empty
    artifact `kind`; `launch.extra_args` empty-string element;
    non-list `overlays`; bad component SHA-256. Tree cases run
    `load_and_validate` on `tempfile` trees: duplicate-`id` detection
    on every colliding file, and a TOML parse-error file reported as
    `TOML parse error: ...` instead of crashing. An integration case
    runs `load_and_validate` on the real repo root (derived from
    `__file__`, no machine-local paths) and requires zero errors over
    ≥19 Recipes. Fixture SHA-256 strings are format fixtures
    (`"a" * 64` etc.) in tests only, never Recipe digests.
  - `tests/test_build_catalog.py` (4 tests) is subprocess
    end-to-end in a tmp copy (`scripts/` + a minimal fixture Recipe
    tree copied into a `TemporaryDirectory`; `build-catalog.py`
    derives its root from `__file__`, so the copy is
    self-contained and the real `dist/catalog.json` is never
    clobbered): valid tree → exit 0, `dist/catalog.json` exists,
    `schema == "strixd.catalog.v1"`, recipes sorted by `id`;
    rebuild → byte-identical output (determinism); invalid Recipe
    (bad Tier Store `tier`, alone or among valid Recipes) → nonzero
    exit and catalog NOT written.
- CI (`.github/workflows/ci.yml`, job `Validate strixd recipes`,
  existing `actions/checkout` pin and `persist-credentials: false`
  unchanged): after validation, added `python3
  scripts/build-catalog.py`, `python3 -m unittest discover -s tests
  -v`, and a pinned `actionlint` step. The step installs actionlint
  v1.7.12 by `uname -m` (`linux_amd64` sha256
  `8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8`;
  `linux_arm64` sha256
  `325e971b6ba9bfa504672e29be93c24981eeb1c07576d730e9f7c8805afff0c6`),
  downloads with `curl --proto '=https' --tlsv1.2`, verifies with
  `sha256sum -c` against the pinned hash, extracts into a
  `mktemp -d` directory, and runs plain
  `actionlint .github/workflows/*.yml`. Both pinned hashes were
  verified locally against the downloaded v1.7.12 tarballs
  (`sha256sum` output matched exactly for amd64 and arm64), and the
  extracted step script was run locally end-to-end
  (`.../actionlint.tar.gz: OK`, exit 0). No reusable-workflow
  `-ignore` is used in CI: the exact plain command
  `actionlint .github/workflows/*.yml` passes locally on the current
  workflows, so the lefthook ignore pattern was not mirrored.
  `publish-catalog.yml` and other fleet-managed workflows were not
  touched.
- Commands run locally (verbatim results, trimmed):
  - `python3 scripts/validate-recipes.py` →
    `Validated 19 recipe(s), failed=0`
  - `python3 scripts/build-catalog.py` →
    `Wrote dist/catalog.json with 19 recipe(s)`
  - `python3 -m unittest discover -s tests -v` →
    `Ran 53 tests` / `OK` (49 validator + 4 catalog; the seeded-bad
    65-char SHA-256 case fails validation inside the suite, proving
    mutation sensitivity)
  - `actionlint .github/workflows/*.yml` → exit 0, no output
- Not verified: the GitHub Actions CI run itself (no push/PR from
  this change) and the `linux_arm64` actionlint binary executing on
  ARM hardware (only its tarball sha256 was verified locally).

## Issue #10 (S-36) recipes slice — `memory.context_assumption` advisory

- Semantics: `memory.context_assumption` is the optional context length
  in tokens at which the Recipe's `estimated_ram_gib` footprint was
  budgeted (KV headroom included). It describes the estimate, not the
  served limit: `context_length` remains the declared maximum context,
  and the new field never changes it.
- Advisory-never-clamp rationale: Hal0's envelope plus gated
  floor-clamp (`memory_envelope.py:148-194`, synthesis S-36) is
  rejected for Recipes. This slice only warns — absence of
  `context_assumption`, and a `context_assumption` below
  `context_length` (the estimate may understate KV cache at the
  declared context) — and warnings never fail validation, change the
  exit code, or clamp `context_length`. The doctor/load warn path
  against a live host envelope (and any `affordable_context` helper)
  is the sibling `strixd` core/sysfs/scheduler slice, not recipes.
- Why no backfill: the C2 estimates were recorded as weights plus
  headroom (see Issue #2 above); the context each estimate was
  budgeted at was never recorded per Recipe. Inventing
  `context_assumption == context_length` for the existing Recipes
  would fabricate provenance the catalog does not have, so no
  `recipes/` file was edited. All 19 current Recipes therefore emit
  one `WARN ... memory.context_assumption is absent: footprint
  estimate declares no context budget (advisory only)` line each from
  `validate-recipes.py` (stderr), while still passing.
- Schema/validator: `schemas/recipe.schema.json` gains
  `memory.properties.context_assumption` (`integer`, `minimum: 1`);
  `memory.required` stays exactly
  `["estimated_ram_gib", "min_host_ram_gib"]` and
  `additionalProperties: false` is untouched. The validator adds the
  key to `MEMORY_KEYS`, rejects a present non-positive-int value
  (bool rejected, mirroring the `context_length` guard) with
  `memory.context_assumption must be a positive integer`, and adds
  the pure `recipe_warnings(data)` helper (`main()` prints
  `WARN <relative path>: <msg>` to stderr; the
  `Validated N recipe(s), failed=F` summary format is unchanged).
  `scripts/build-catalog.py`, the publish workflow, `recipes/`, and
  `dist/` are unchanged; a catalog rebuild is byte-identical
  (SHA-256 `f38344b83bd9d1bb09dc235a1f4df7058cefa9bb0f6f8256411d0aeed5e5ee64`
  before and after, `git diff --stat -- dist` empty).
- Rust mirror diff for Depth-0 (sibling read-only here; flagged, not
  edited): `strixd-core::RecipeMemory`
  (`crates/strixd-core/src/lib.rs`, `deny_unknown_fields`, currently
  `estimated_ram_gib: f64` + `min_host_ram_gib: u64` only) gains the
  additive-optional field so the Rust parser accepts Recipes that
  declare it:

  ```rust
  pub struct RecipeMemory {
      pub estimated_ram_gib: f64,
      pub min_host_ram_gib: u64,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub context_assumption: Option<u64>,
  }
  ```

  plus `validate()` rejecting `Some(0)` (i.e. `> 0` when present),
  mirroring the Python positive-integer check. Until that lands, the
  Rust `deny_unknown_fields` parser will reject any Recipe that sets
  `context_assumption`; no current Recipe sets it.
- Tests: `tests/test_validate_recipes.py` gains advisory unit cases
  (absent warns but passes; below `context_length` warns naming both
  numbers; equal/greater silent; `0`/`-1`/`1.5`/`131072.0`/`True`/
  `"262144"`/`None` error with `recipe_warnings` returning `[]`
  without crashing; non-dict/missing `memory` and invalid
  `context_length` yield no warnings), a schema-parity guard
  (`set(memory.properties) == validator.MEMORY_KEYS`,
  `context_assumption` in both, `memory.required` unchanged), and
  tmp-copy subprocess CLI cases (absent → exit 0 + `WARN` on stderr +
  `failed=0`; below → `WARN` naming `65536` and `131072`). Regression
  proof: the new absent/below/invalid tests were run in a scratch
  copy against the pre-change validator/schema from `HEAD` and failed
  as expected (`AttributeError: module 'validate_recipes' has no
  attribute 'recipe_warnings'`; invalid values rejected only as
  `memory contains unknown key(s): context_assumption`) —
  `Ran 3 tests` / `FAILED (failures=8, errors=1)` — and pass after
  the change. No tracked files were touched by the scratch run.
- Commands run locally (verbatim results, trimmed):
  - `python3 scripts/validate-recipes.py` → exit 0; stdout tail
    `Validated 19 recipe(s), failed=0`; stderr head/tail 19 `WARN`
    lines, e.g. `WARN recipes/crucible-strix-halo/deepseek-v4.1-flash-exl3.toml: memory.context_assumption is absent: footprint estimate declares no context budget (advisory only)`
  - `python3 scripts/build-catalog.py` →
    `Wrote dist/catalog.json with 19 recipe(s)` (exit 0, catalog
    byte-identical, see above)
  - `python3 -m unittest discover -s tests -v` →
    `Ran 63 tests` / `OK` (53 prior + 10 new)
  - `actionlint .github/workflows/*.yml` → exit 0, no output
  - `python3 -m json.tool schemas/recipe.schema.json >/dev/null` →
    exit 0
- Not verified: GitHub Actions CI (no push/PR from this change; the
  Depth-1 lead owns commit/push/PR) and the sibling Rust mirror,
  which needs the `strixd` core slice described above.

## Issue #11 (S-39) recipes slice — footprint provenance

- Semantics: `memory.source` records the provenance of
  `estimated_ram_gib` — `measured` (measured on hardware), `vendor`
  (vendor-declared), or `estimated`. Absent `source` means
  `estimated` (schema `default: "estimated"`; back-compatible, no
  error). `memory.measured_on` is the ISO calendar date
  (`YYYY-MM-DD`) the footprint was measured at; it is required when
  `source` is `measured`, and allowed with any other or absent
  `source` provided it is still a valid calendar date.
- Schema/validator: `schemas/recipe.schema.json` gains
  `memory.properties.source` (`enum: ["measured", "vendor",
  "estimated"]`, `default: "estimated"`) and
  `memory.properties.measured_on` (`^[0-9]{4}-[0-9]{2}-[0-9]{2}$`),
  plus an `allOf` if/then requiring `measured_on` when
  `source == "measured"`. `memory.required` stays exactly
  `["estimated_ram_gib", "min_host_ram_gib"]` and
  `additionalProperties: false` is untouched. The validator adds
  `source`/`measured_on` to `MEMORY_KEYS` and `FOOTPRINT_SOURCES =
  {"measured", "vendor", "estimated"}`; a present `source` must be a
  string in that set (`memory.source must be one of ['estimated',
  'measured', 'vendor']`), a present `measured_on` must be a string
  matching `^\d{4}-\d{2}-\d{2}$` via `re.fullmatch` and a real
  calendar date via `datetime.date.fromisoformat` (guarded by
  `ValueError`; non-string rejected first) else
  `memory.measured_on must be a YYYY-MM-DD date`, and
  `source == "measured"` without `measured_on` errors with
  `memory.measured_on is required when memory.source is 'measured'`.
  Existing error messages and required fields are unchanged.
- Backfill: all 19 Recipes gain `source = "estimated"` in `[memory]`
  (after `min_host_ram_gib`, scripted edit verified to change each
  file exactly once with TOML still parsing; no `measured_on`, no
  peak fields anywhere). This is truthful, not a relabel: per the
  Issue #2 (C2) derivations above, every `estimated_ram_gib` here is
  weights GiB plus headroom, not a hardware measurement.
- `peak_gtt_gib` / `peak_vram_gib` exclusion: neither field is added
  to the schema, validator, any Recipe, or the catalog in this
  slice. Per synthesis S-39 those are bench-record fields (S-37) and
  Recipe peak fields land only on an editor decision; none has been
  relayed, so the seam is documented here and no Recipe lands with
  invented peak numbers.
- Catalog: `scripts/build-catalog.py` is unchanged (it passes parsed
  Recipe tables through generically); the rebuild carries
  `memory.source` into the tracked `dist/catalog.json` (19 Recipes),
  which belongs in this same change as schema + validator + Recipes.
- Single schema owner (this repo's slice): schema↔validator parity
  is now machine-checked in one comprehensive test (top-level
  properties == `RECIPE_KEYS`, `memory.properties` == `MEMORY_KEYS`,
  `launch.properties` == `LAUNCH_KEYS`,
  `$defs/artifact.properties` == `ARTIFACT_KEYS`,
  `$defs/component.properties` == `COMPONENT_KEYS`,
  `$defs/engine.enum` == `VALID_ENGINES` as sets,
  `$defs/tier.enum` == `VALID_TIERS` as sets, `memory.source.enum`
  == `FOOTPRINT_SOURCES`, `memory.required` unchanged; the S-36
  parity test is folded into this test, not duplicated). Rust-side
  schema generation from this repo is blocked: the sibling
  `strixd-core` has no `schemars` dependency (verified absent on
  `origin/main`, `Cargo.toml` grep count 0) and its `RecipeMemory`
  is `deny_unknown_fields` with only `estimated_ram_gib` +
  `min_host_ram_gib` (verified read-only on `origin/main`). The
  sibling was not edited.
- Rust mirror diff for Depth-0 (flagged, not applied here):

  ```rust
  pub enum FootprintSource { Measured, Vendor, Estimated } // serde snake_case, Default = Estimated
  // in RecipeMemory:
  #[serde(default, skip_serializing_if = "is_estimated")] pub source: FootprintSource,  // naming is sibling's choice; field names source/measured_on exact
  #[serde(default, skip_serializing_if = "Option::is_none")] pub measured_on: Option<String>,
  ```

  plus `validate()`: `source == Measured` requires `measured_on`
  present and a valid `YYYY-MM-DD` calendar date.
- RISK, stated plainly: until that Rust mirror lands, `strixd-core`
  `deny_unknown_fields` rejects the backfilled Recipes and catalog
  (`source` is an unknown field there). Depth-0 must sequence the
  mirror with this stack landing (precedent: the `revision` field
  in the Issue #2 follow-up above).
- Tests: `tests/test_validate_recipes.py` gains
  `FootprintProvenanceTests` (each enum value and absent `source`
  pass; `guessed`/`Measured`/`123`/`True` fail with the source
  error; `measured` + `2026-12-21` and leap-valid `2024-02-29`
  pass; `measured` without `measured_on` fails asserting the
  required-message substring; `2026-13-01`, `2026-02-30`,
  `2023-02-29`, `21-12-2026`, `2026/12/21`, `20261221`, `""` fail
  as dates; valid `measured_on` with estimated/vendor/absent
  `source` passes), the folded comprehensive parity test above, and
  a real-tree case (`load_and_validate` on the repo root: no errors
  and every parsed Recipe `memory.source == "estimated"`).
  Regression proof: the measured-without-date test was run in a
  scratch copy against the pre-change validator from `HEAD` and
  failed as expected (`AssertionError ... : ['memory contains
  unknown key(s): source']`, `Ran 1 test` / `FAILED (failures=1)`)
  — the pre-change code emits only the generic unknown-key error,
  never the new required-message — and passes after the change. No
  tracked files were touched by the scratch run.
- Commands run locally (verbatim results, trimmed):
  - `python3 scripts/validate-recipes.py` → exit 0; stdout tail
    `Validated 19 recipe(s), failed=0`; stderr 19 `WARN` lines
    (the S-36 `context_assumption` advisories, expected and
    unchanged)
  - `python3 scripts/build-catalog.py` →
    `Wrote dist/catalog.json with 19 recipe(s)` (exit 0)
  - `python3 -m unittest discover -s tests -v` →
    `Ran 70 tests` / `OK` (63 prior + 6 footprint provenance + 1
    real-tree estimated-source; parity folded, not duplicated)
  - `actionlint .github/workflows/*.yml` → exit 0, no output
  - `python3 -m json.tool schemas/recipe.schema.json` → exit 0
  - `jq` on `dist/catalog.json`: 19 Recipes, every
    `memory.source == "estimated"`, no `measured_on`/`peak_*` keys
    → `true`, exit 0; unique sources `["estimated"]`
- Not verified: GitHub Actions CI (no push/PR from this change; the
  Depth-1 lead owns commit/push/PR) and the sibling Rust mirror,
  which needs the `strixd` core slice described above.

## Issue #9 (S-26) dual-publish phase — `strixd.tune.v1`

- Phase boundary (hard): dual-publish only, per ADR-0005 (accepted by
  the Depth-0 relay for this phase; the sibling ADR file itself is
  read-only here and was not edited). `strixd.recipe.v1` does **not**
  slim in this phase: `context_length` and `launch` stay required and
  present in every Recipe exactly as before. No Recipe gains
  `tune_ref` (the binding is **Assignment**-phase work, S-25/S-27).
  `dist/catalog.json` (`strixd.catalog.v1`) stays byte-identical:
  SHA-256 `6bd5ad5558b1eb7026e7c2bfe30bb3385db1e7e8d8352577dddeba444f8cabfa`
  before this change (on the stacked `cf9a76a` tree) and after,
  verified by rebuild (`git diff` shows no change to that file).
- Decisions relayed with ADR-0005 Q2/Q6/Q7: `launch.sentinel` moves to
  the **Tune** (per-launch readiness strictness); Tune `engine` is
  nullable-any (`null` = any **Engine**); `tunes[]` lives inside
  `strixd.catalog.v2` (not a separate tune catalog);
  `extra_args` override as replace-whole-vector (never token-merge)
  is S-27 **Assignment** semantics — this slice only carries the
  field, no merge is implemented here; `/v1/models` identity through
  an **Assignment** is strixd-side, not recipes; the reserved toggle
  names `vision`, `speculation`, `enable_thinking` are adopted
  names-only (semantics specced in S-26/S-27 tune work; they carry
  no behavior in this phase, default `false`).
- Glossary: ADR-0005 "Proposed glossary diff" applied exactly —
  **Recipe** definition slimmed (no launch flags),
  **Tune** and **Assignment** entries inserted after **Recipe** and
  before **Slot** (unchanged), **Route** definition now "one
  **Assignment**". Resulting `GLOSSARY.md` SHA-256:
  `ce55f6f172c8dcb5ce7a56b58753472d5aad4bfc40e8d1f515e3c903daf5c04e`.
  No local drift pin exists in this repo (verified: no glossary
  references in `tests/`, `scripts/`, `.github/`, or `lefthook.yml`),
  so no pin was invented or updated here; unseen sibling pins are
  Depth-0/lockstep work.
- Schemas (additive only on `recipe.v1`; `required` lists unchanged):
  `schemas/recipe.schema.json` gains top-level `tune_ref`
  (`^[a-z0-9][a-z0-9._-]*$`, "Optional interim binding to a
  `strixd.tune.v1` Tune id (dual-publish phase; removed at slim
  break).") and `launch.sentinel` (`boolean`, default `false`).
  New `schemas/tune.schema.json` (`strixd.tune.v1`,
  `additionalProperties: false`, required
  `[schema, id, name, context_length]`): `id` is a single-segment
  slug `^[a-z0-9][a-z0-9._-]*$` (no slash — deliberately unlike the
  **Recipe** `<engine>/<slug>` id); `engine` is anyOf the 5-value
  Engine enum or `null` ("null = any Engine") and is **not** in
  `required` (see TOML encoding below); `launch` is optional
  (absent = defaults) with `extra_args` (array of non-empty strings,
  default `[]`) and `sentinel` (`boolean`, default `false`); the
  three reserved toggles are `boolean`, default `false`.
- TOML `engine` encoding (load-bearing): TOML has no null, so in TOML
  an absent `engine` key is exactly `null`/any-**Engine**. The
  JSON-schema `required` list therefore omits `engine` while still
  allowing explicit `null` for JSON emitters; the Python validator
  accepts absent and `None` alike and rejects any other non-enum
  value. This is stated in the Tune schema description ("in TOML,
  omit engine for null/any Engine") and pinned by tests
  (absent → valid, `null` → valid, `"libosmos"` → valid,
  `"bogus"` → error).
- Validator (`scripts/validate-recipes.py`): `LAUNCH_KEYS =
  {"extra_args", "sentinel"}` (sentinel relief — `launch.sentinel`
  is now allowed in recipe.v1 too, validation-only; S-04 flagged
  `LAUNCH_KEYS` missing it; if present it must be a `bool` exactly,
  `0`/`1` rejected, else `launch.sentinel must be a boolean`).
  `RECIPE_KEYS` gains `tune_ref` (present → string matching the Tune
  slug via `re.fullmatch`, else `tune_ref must be a Tune id slug`;
  never backfilled onto the 19 Recipes). New `TUNE_KEYS`,
  `TUNE_LAUNCH_KEYS = {"extra_args", "sentinel"}`, `TUNE_ID_RE`, and
  `validate_tune(data, path=None)` mirroring `validate_recipe`
  discipline (allowed keys, schema const, slug id, non-empty name,
  engine absent/`null`/enum, positive-int `context_length` with
  bool rejected, launch table/keys/`extra_args`/sentinel, reserved
  toggles bool-if-present). `load_and_validate` now also globs
  `tunes/*.toml` (missing `tunes/` dir = empty, tolerant), parses
  with the same TOML error handling, and returns the 6-tuple
  `(recipe_files, data_by_path, errors_by_path, tune_files,
  tune_data_by_path, tune_errors_by_path)` — `build-catalog.py` and
  all test callers updated accordingly. Cross-file checks:
  (a) duplicate Tune ids reported on every colliding tune file,
  like duplicate Recipe ids; (b) every Recipe `tune_ref` must
  resolve to an existing Tune id (unresolved → error on the Recipe
  naming `tune_ref` and the missing id; active only when `tune_ref`
  is present, hence inert on the real tree today); (c) advisory
  only — new pure `tune_warnings(recipe, tune)`: when a bound Tune's
  `context_length` exceeds the Recipe's present
  `memory.context_assumption`, `main()` prints a `WARN` (never an
  error, never a clamp). Summary-line decision: the first line
  stays exactly `Validated N recipe(s), failed=F` (N and F count
  Recipes only, format unchanged for downstream readers); a second
  line `Validated M tune(s), failed=TF` is added, and the exit code
  is 1 when either count failed. Tune `FAIL` lines use the relative
  `tunes/<file>` path.
- Tune backfill (`tunes/`, flat — Tune ids are single-segment, no
  Engine directories; filename `<tune-id>.toml`): 19 files, one per
  Recipe, generated by a one-off script (not committed) that asserts
  every derived value equals its source Recipe. Slug rule:
  `<engine>-<recipe-slug>`, i.e. the Recipe `id` with `/` replaced
  by `-` (e.g. `libosmos/osmos35b-qat` → `libosmos-osmos35b-qat`);
  all 19 distinct (incl. `crucible-strix-halo-qwen4-exl3` vs
  `crucible-strix-halo-qwen4-exl3-5.05bpw`). Content: `name` = Recipe
  `name` verbatim (deterministic and lossless; a Tune sharing its
  Recipe's name is intentional this phase), `engine` omitted
  (`null`/any — no Recipe-specific reason is documented to pin an
  Engine, so derivatives set null), `context_length` verbatim,
  `[launch] extra_args` verbatim copy (even when `[]`),
  `launch.sentinel = false` explicitly, and no reserved toggles
  written (absence = default `false`). Field order: `schema, id,
  name, context_length`, then `[launch]`.
- Catalog dual-publish (`scripts/build-catalog.py`):
  `dist/catalog.json` (v1) is built by the unchanged path (same
  parsed Recipe dicts — `tune_ref` absent in all 19 — same
  `json.dumps(indent=2, sort_keys=True) + "\n"`), so its bytes and
  SHA-256 above are unchanged. New `dist/catalog-v2.json` =
  `{"schema": "strixd.catalog.v2", "recipes": [...same Recipe
  dicts...], "tunes": [...Tune dicts sorted by Tune id...]}` with
  the same dumps settings. The builder refuses (exit 1, writes
  neither file) on any validation error including Tunes, and its
  print line mentions both files and both counts. The publish
  workflow (`.github/workflows/publish-catalog.yml`) stages
  `dist/catalog-v2.json` → `site/catalog-v2.json` and
  `schemas/tune.schema.json` → `site/tune.schema.json` alongside the
  existing staging (header comment updated: the site serves
  `/catalog.json`, `/catalog-v2.json`, `/recipe.schema.json`,
  `/tune.schema.json`); pinned actions/permissions/triggers are
  unchanged, only the staging step and comment changed. `ci.yml`
  needs no change: its validate step now covers Tunes via the
  validator `main()`, and its unit-test step runs the extended
  suite (verified `actionlint`-clean).
- Rust mirror diffs for Depth-0 (flagged, not applied here; the
  sibling is read-only in this slice, and its `Recipe`/
  `deny_unknown_fields` parser will reject `tune_ref`,
  `launch.sentinel`, and any `tunes[]` until this lands — sequence
  with ADR-0005 Q7: strixd reads v1+v2 first):

  ```rust
  // NEW strixd.tune.v1 type (mirrors schemas/tune.schema.json exactly;
  // engine Option = null/any Engine, absent in TOML = null):
  pub struct Tune {
      pub id: String,
      pub name: String,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub engine: Option<Engine>,
      pub context_length: u64,
      #[serde(default)] pub launch: TuneLaunch,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub vision: Option<bool>,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub speculation: Option<bool>,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub enable_thinking: Option<bool>,
  }
  #[derive(Default)]
  pub struct TuneLaunch {
      #[serde(default)] pub extra_args: Vec<String>,
      #[serde(default)] pub sentinel: bool,
  }
  // Recipe (additive in dual-publish; removed/changed at slim break):
  //   #[serde(default, skip_serializing_if = "Option::is_none")]
  //   pub tune_ref: Option<String>,
  // RecipeLaunch: #[serde(default)] pub sentinel: bool,
  // Catalog v2 reader (strixd Phase 1, ADR-0005 Q7 step 1):
  pub struct CatalogV2 {
      pub schema: String, // "strixd.catalog.v2"
      pub recipes: Vec<Recipe>,
      pub tunes: Vec<Tune>,
  }
  ```

- Tests: `tests/test_validate_recipes.py` gains Tune gates (minimal
  engine-absent and full valid; unknown key, bad schema const,
  slash/bad slug id, empty name, bogus engine, `context_length`
  0/float/bool, sentinel `1`/`"true"`, empty-string `extra_args`
  element, non-bool toggles), Recipe `tune_ref` valid/bad-pattern
  and `launch.sentinel` gates, cross-file cases (duplicate Tune ids,
  unresolved `tune_ref`, resolved passes, missing-`tunes/` tolerant,
  Tune TOML parse error), `tune_warnings` unit cases, tune CLI
  cases (second summary line, invalid tune exits 1 with
  `FAIL tunes/…`, bound-tune-above-assumption `WARN`),
  Tune/recipe schema-parity guards (Tune props == `TUNE_KEYS`,
  launch props == `TUNE_LAUNCH_KEYS`, Engine enum ==
  `VALID_ENGINES`, `engine` not required but `null` allowed), and a
  real-tree backfill-integrity case (every Recipe has exactly one
  derived Tune by the slug rule, ctx/`extra_args` equal, engine
  absent, no `tune_ref` on any Recipe, 19 Tunes parse).
  `tests/test_build_catalog.py` gains v2 shape/sorted-Tunes (a
  tmp A/B proving v1 bytes identical with and without `tunes/`),
  byte-identical rebuild of both files, and invalid-Tune-writes-
  neither cases (existing invalid-Recipe cases now also assert
  `catalog-v2.json` is not written). Regression proof: the new Tune
  tests were run in a scratch copy against the pre-change validator
  from `HEAD` and failed as expected —
  `AttributeError: module 'validate_recipes' has no attribute
  'validate_tune'` (`Ran 12 tests` / `FAILED (errors=51)` for
  `TuneGateTests`) — and pass after the change. No tracked files
  were touched by the scratch run.
- Commands run locally (verbatim results, trimmed):
  - `sha256sum dist/catalog.json` →
    `6bd5ad5558b1eb7026e7c2bfe30bb3385db1e7e8d8352577dddeba444f8cabfa`
    (before and after; v1 byte-identical)
  - `python3 scripts/validate-recipes.py` → exit 0; stdout tail
    `Validated 19 recipe(s), failed=0` /
    `Validated 19 tune(s), failed=0`; stderr 19 `WARN` lines (the
    S-36 `context_assumption` advisories, expected and unchanged;
    no tune-binding warnings — no Recipe binds a Tune yet)
  - `python3 scripts/build-catalog.py` →
    `Wrote dist/catalog.json with 19 recipe(s); wrote dist/catalog-v2.json with 19 tune(s) and 19 recipe(s)` (exit 0)
  - `python3 -m unittest discover -s tests -v` →
    `Ran 100 tests` / `OK` (70 prior + 27 validator + 3 catalog)
  - `actionlint .github/workflows/*.yml` → exit 0, no output
  - `python3 -m json.tool schemas/tune.schema.json` and
    `schemas/recipe.schema.json` → exit 0
  - `jq` on `dist/catalog-v2.json`: `strixd.catalog.v2`, 19 Recipes,
    19 Tunes, Tune ids sorted → `true`
- Not verified: GitHub Actions CI / Pages deployment (no push/PR
  from this change; the Depth-1 lead owns commit/push/PR, and Pages
  enablement remains the owner follow-up noted under Issue #3) and
  the sibling Rust mirror / catalog-v2 reader described above.

## Issue #9 (S-26) slim break — `strixd.recipe.v2`

ADR-0005 Q7 step 4 executed against the dual-publish Phase 1 tree:
- `schemas/recipe.schema.json` is now `strixd.recipe.v2`: required
  `[schema, id, name, engine, memory, artifacts]`; `context_length`,
  `launch`, and interim `tune_ref` removed; `additionalProperties:
  false` rejects tune keys at Recipe top level; description names
  `strixd.tune.v1` as the replacement owner.
- All 19 `recipes/**/*.toml` slimmed: `schema =
  "strixd.recipe.v2"`, tune fields (`context_length`, `[launch]`)
  removed. The 19 `tunes/*.toml` stay the single home for context
  and launch flags (unchanged from Phase 1; `sentinel = false`).
- `scripts/validate-recipes.py`: `RECIPE_KEYS` slimmed;
  `TUNE_ONLY_RECIPE_KEYS` (`context_length`, `launch`, `tune_ref`,
  `speculation`, `enable_thinking`) rejected with an error naming
  `strixd.tune.v1`; boolean `vision` at Recipe top level rejected
  naming the Tune toggle; Recipe schema check is
  `strixd.recipe.v2`; removed Recipe launch/tune_ref/context checks
  (Tune owns them; Tune launch gates kept and strengthened with the
  moved bad-type/empty-element cases). Recipe `recipe_warnings`
  keeps only the absent-`context_assumption` advisory;
  `tune_warnings` remains the Tune-vs-assumption advisory.
- `scripts/build-catalog.py`: emits only `dist/catalog-v2.json`
  (`strixd.catalog.v2`, slim recipes + tunes, sorted keys). The
  pre-slim `dist/catalog.json` is removed (git rm) and
  `publish-catalog.yml` stages only `catalog-v2.json`, recipe schema,
  and tune schema.
- Tests: `test_validate_recipes.py` + `test_build_catalog.py`
  updated for slim-break semantics (tune-key rejection naming
  `strixd.tune.v1`, slim schema parity, no v1 catalog output,
  deterministic rebuild, tune-key build refusal). 97 tests + 308
  subtests pass.

Commands run locally (trimmed):
- `python3 scripts/validate-recipes.py` → `Validated 19 recipe(s), failed=0` / `Validated 19 tune(s), failed=0`
- `python3 scripts/build-catalog.py` (twice) →
  `Wrote dist/catalog-v2.json with 19 tune(s) and 19 recipe(s)`;
  `sha256sum dist/catalog-v2.json` →
  `b2aaf16e00d4708f857ed07af79564cb7e822343d204bdf8c4dceb804fd3c125`
  both runs (byte-identical)
- `python3 -m pytest tests -q` → `97 passed, 308 subtests passed in 0.48s`
- Sibling strixd core (local throwaway parity check, deleted after)
  parses this `dist/catalog-v2.json` (19 recipes + 19 tunes) and
  resolves the derived tune for recipe 0.
- Not verified here: GitHub Actions CI / Pages deployment.

## S-39 (#11) — generated recipe schema (single owner: strixd-core)

- `schemas/recipe.schema.json` is now generated output from
  strixd-core (`generate-recipe-schema` binary over the Rust
  `Recipe` serde types; generator stamps `$id`/`title`).
  Byte-identical mirror of
  `strixd/crates/strixd-core/schemas/recipe.schema.json`;
  both copies are pinned by hash in strixd's
  `scripts/check-drift.py` (`--recipe-schema`), and core has
  a test asserting committed == generated.
- Lost in generation vs the hand schema: the
  measured⇒measured_on `if/then` conditional and the >0
  context_assumption minimum (generated schema has
  integer-or-null, minimum 0). Both remain enforced by
  strixd-core `validate()` and `scripts/validate-recipes.py`.
- Patterns preserved via schemars attributes: recipe id
  `<engine>/<slug>`, sha256 64-hex, name minLength 1,
  schema const `strixd.recipe.v2`. Footprint provenance
  (`source` incl. backfilled `estimated`, `measured_on`) was
  already landed on both sides.
- Parity test updated to the generated `$defs` layout
  (`RecipeMemory`/`RecipeArtifact`/`Engine`/…).
- Commands: `validate-recipes.py` → 19+19 validated;
  `build-catalog.py` output unchanged (byte-identical);
  unittest 97 pass.

## S-60 (#13) — first-run kits in catalog

- `scripts/build-catalog.py` derives `kits` into
  `dist/catalog-v2.json`: tiers are the distinct
  `min_host_ram_gib` floors present (32/64/128 on the shipped
  catalog), each with curated `recipes` (present members
  only, sorted) and full `eligible` sets at/below the floor.
- Curated 32 GiB members: llama-cpp qwen-gguf-baseline,
  qwen2.5-14b-q8-0, qwen2.5-32b-q4-k-m, qwen3-32b-q4-k-m.
  Absent curated ids skip (fixture trees); an over-floor
  curated member refuses the build (no catalog written).
- Output deterministic (byte-identical rebuilds). Core
  re-validates membership/floors on parse; gateway surfaces
  kits additively in GET /api/v1/recipes (strixd side).
- Tests: tier/eligible derivation, absent-skip, over-floor
  refusal. Suite 100 pass; validator 19+19 green.

## S-59 (#12) — portable lineup envelope schema mirror

- `schemas/lineup.schema.json` mirrors strixd-core's generated
  `strixd.lineup.v1` schema byte-identically (single schema owner
  S-39; generated via `generate-lineup-schema`, drift-pinned in
  strixd `scripts/check-drift.py --lineup-schema`).
- Envelope contract pinned in `tests/test_lineup_schema.py`: closed
  object (`schema` const `strixd.lineup.v1` + `checksum` required;
  `assignments`/`routes` defaults), checksum `{algorithm: "sha256",
  value: 64 lowercase hex}`, `Assignment`/`LineupRoute` closed
  definitions, and no host-path fields (host-path rejection is
  enforced by strixd-core at export and parse).


## MB-03 (#214) — KV/context assumptions and typed Tune controls

- Added `memory.context_assumption` to all 22 shipped Recipes using the
  derived Tune's `context_length` (footprints remain `source = "estimated"`);
  the Rust fit math now honors the assumption instead of ignoring it, so a
  footprint budgeted for its assumption context no longer reports the old
  coarse 8 MiB/1K envelope against only weights.
- Validator/schema mirror now accepts optional
  `memory.kv_mib_per_1k_tokens` (positive integer) for per-recipe KV rates;
  no shipment value is invented where an engine-specific measurement is
  missing.
- Tune schema/validator gain `speculation_mode` (`off|auto|dspark|dflash2|
  mtp`) and `kv_cache_quant` (`f16|q8|k8v4|k4v8|q4`), keeping legacy
  `speculation: bool`. Derived Tune/Recipe pairs are cross-checked: a named
  mode requires `[drafter]` and `vision = true` requires `[vision]`.
- `tunes/gufo-qwen4-35b-a3b-dflash2.toml` no longer emits the gufo-
  0.45-invalid `--dflash2`; it sets `speculation_mode = "dflash2"`.
  Stale bare `--speculative` (crucible) and `--dflash2` (libosmos) tune
  flags were removed (no drafter recipe claims them).
- `schemas/recipe.schema.json` regenerated from strixd-core (adds
  `kv_mib_per_1k_tokens` and updated `context_assumption` description);
  `schemas/tune.schema.json` updated; `dist/catalog-v2.json` rebuilt.

## Docs sync (#241) and catalog completeness / containment tests (#277)

- `docs/IMPLEMENTATION_PROMPT.md` rewritten to match the live repository:
  `strixd.recipe.v2` Recipes + `strixd.tune.v1` Tunes bound by **Assignment**
  in `strixd`, seven RecipeTask values across five Engines, 22 shipped
  recipes/22 tunes, `dist/catalog-v2.json` (`strixd.catalog.v2`) with kits,
  all schemas/validators/catalog scripts/tests, and the model-card catalog,
  quant profiles, provenance, and pinned manifests. Removed references to the
  retired v1 Recipe/catalog schema, 5-starter count, and legacy catalog file.
  README/AGENTS links remain valid and now describe the current workflow.
- `scripts/build-catalog.py` now rejects output whose Recipe/Tune ids differ
  from the discovered TOML files (missing, extra, or duplicate ids), so
  `--strict-kits` fails closed instead of publishing a silently incomplete
  catalog.
- Tests build the catalog from the shipped `recipes/` + `tunes/` tree in a
  temporary directory and compare every id/count plus committed
  `dist/catalog-v2.json` bytes; another test asserts a dropped Recipe file
  fails `validate-catalog`. Added path-containment regression tests for
  `catalog_lib._resolve_path` / `load_json` (relative escapes and symlinks),
  complete TASK_TO_RECIPE coverage for all seven RecipeTask mappings, and a
  docs-sync guard tying `IMPLEMENTATION_PROMPT.md` to live counts/schemas.
- Mutation evidence (mutations applied locally then restored):
  - Dropping `project-maya/qwen4-35b-a3b` in the builder before the fix still
    wrote 21 recipes and passed `validate-catalog`; the new shipped-tree tests
    failed. After the fix `build-catalog.py --strict-kits` exits 1 with
    `ERROR: recipe output is missing discovered id(s):
    project-maya/qwen4-35b-a3b; catalog not written` and the tests fail.
  - Disabling the `is_relative_to` check in `catalog_lib.py` makes
    `CatalogPathContainmentTests` fail on `../outside.json`,
    `nested/../../outside.json`, and a symlink escape; with the check intact
    it passes.
- Gate: `validate-recipes.py` validated 22 recipes/22 tunes failed=0;
  `build-catalog.py --strict-kits` wrote 22 tunes/22 recipes unchanged;
  `validate-catalog.py` validated 57 cards/12 profiles/22 provenance/5
  manifests failed=0; `unittest discover -s tests` ran 184 tests OK.
