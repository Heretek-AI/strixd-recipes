# Recipe Provenance, License & Revision Pinning Convention

`catalog/recipe-provenance.json` complements the slim `strixd.recipe.v2`
TOML files without changing the recipe schema. `scripts/validate-catalog.py`
requires every recipe source URI (artifacts, overlays, drafter, vision) to be
covered by an entry with explicit license/gated metadata.

## Fields per source

- `uri`: exact source URI from the recipe (`hf://...`, `local://...`).
- `kind`: `hf`, `local`, or `generated` (local Tier Store KV pool / offload
  such as `local://crucible-kv/...` or `local://maya-tier/...`).
- `license`, optional `license_name`, `license_url`: observed upstream
  license identifier (for example `apache-2.0`, `mit`, `other` with
  `license_name = "qwen-community-1.0"`, or explicit `unknown`). `local`
  sources record `license = "unknown"` for operator-supplied bytes and may
  note an `upstream_repo`/`upstream_license` when the linked card identifies
  the expected model. Generated artifacts use `not-applicable`.
- `gated` and `requires_acceptance`: `true`, `false`, or explicit `unknown`.
  Public Hugging Face API `gated=false` does not remove license obligations.
- `verified_on`: date the metadata was checked (`YYYY-MM-DD`).
- `observed_revision`, `revision_ref`: the Hub commit SHA observed at
  verification and, when present, the recipe's declared branch/tag/commit.
- `license_file`, `license_file_sha256`: pinned license file path and hash
  when the repository carries one (for example MiniMax H3 and the
  qwen-community-1.0 LICENSE file).
- `bound_artifact_sha256`, `remote_lfs_sha256`: recipe digest binding and
  the upstream LFS SHA-256 where applicable.
- `access_error`: explicit record when the Hub API denies access (for
  example HTTP 401). Such sources keep `license = "unknown"` and
  `gated = "unknown"` rather than inventing values.

## Revision-pinned multi-file manifests

Repository-level multi-file artifacts (`hf://owner/repo` with no file path)
must be covered by a manifest under `catalog/manifests/` or by an explicit
`access_error` (not yet fetchable without authentication). Each manifest
(`strixd.artifact-manifest.v1`) pins:

- the full 40-hex commit `revision` and `repository`;
- every file's `path`, `size`, lowercase `sha256`, `lfs` flag, and upstream
  blob id where available;
- the license identity and license-file hash;
- `file_count`, `total_file_bytes`, and the unsupported-payload list.

`manifest_sha256` in provenance is the SHA-256 of the canonical manifest
bytes (`json.dumps(..., indent=2, sort_keys=True) + "\n"`). Use
`scripts/verify-manifest.py build` to create a manifest and
`scripts/verify-manifest.py verify <dir> <manifest.json>` to verify a local
download: the verifier rejects symbolic links, pickle/checkpoint files
(`.bin/.pt/.pth/.ckpt`), missing/extra/modified files, license-hash
mismatches, and (with `--require-hf-metadata`) mismatched Hugging Face
`.cache/huggingface/download/<path>.metadata` revisions/upstream blobs.

## Adding or changing a recipe

1. Verify revision, license, gated status and license hash from the Hub API;
   never invent a SHA-256 or license claim.
2. Add/refresh the recipe's entry in `catalog/recipe-provenance.json` and,
   for repo-level multi-file sources, the manifest + `manifest_sha256`.
3. Run `python3 scripts/validate-catalog.py --check` (regenerate
   `docs/MODEL_CATALOG.md` with `--write-docs` if the catalog changed).
