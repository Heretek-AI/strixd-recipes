#!/usr/bin/env python3
"""Shared catalog metadata helpers for strixd-recipes.

Stdlib-only. Loads and validates the durable model-card catalog,
quantization profiles, per-recipe provenance/license metadata, and
revision-pinned multi-file manifests; also provides capability matching and
quant compatibility/conversion-cost advisories used by inspect-artifact.py.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import re
import tomllib

CARD_SCHEMA = "strixd.model-card.v1"
CARD_CATALOG_SCHEMA = "strixd.model-card-catalog.v1"
QUANT_PROFILES_SCHEMA = "strixd.quant-profiles.v1"
PROVENANCE_SCHEMA = "strixd.recipe-provenance.v1"
MANIFEST_SCHEMA = "strixd.artifact-manifest.v1"
EVIDENCE_SCHEMA = "strixd.model-evidence.v1"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

TASKS = {
    "chat",
    "chat_vision",
    "embedding",
    "reranking",
    "asr",
    "tts",
    "image_generation",
    "video_generation",
    "decide",
    "ocr",
}
# Card task -> compatible strixd Recipe task (default llm).
TASK_TO_RECIPE = {
    "chat": {"llm"},
    "chat_vision": {"llm"},
    "embedding": {"embedding"},
    "reranking": {"rerank"},
    "asr": set(),
    "tts": set(),
    "image_generation": set(),
    "video_generation": set(),
    "decide": set(),
    "ocr": set(),
}
RECIPE_TASKS = {"llm", "embedding", "rerank"}
BACKENDS = {"gpu_hip", "npu"}
SPECULATIVE_KINDS = {"mtp", "dflash", "dflash2", "dfly2", "dspark", "fermion-eagle3"}
KV_MODES = {"f16", "q8", "k8v4", "k4v8", "q4"}
CARD_FORMATS = {"gguf", "safetensors"}
CARD_STATUSES = {
    "production",
    "experimental",
    "preview",
    "production_gpu_plus_npu_verified",
    "native_npu_inprocess",
    "npu_runtime_verified_no_http",
    "runtime_verified",
    "unknown",
}
EVIDENCE_STATUSES = {"unmeasured", "estimated", "measured", "vendor"}

CARD_REQUIRED_KEYS = {
    "schema",
    "id",
    "name",
    "task",
    "format",
    "match",
    "huggingface",
    "default_subdir",
    "quant_profile",
    "quant_formats",
    "certified_quants",
    "backends",
    "recommended_backend",
    "npu_quants",
    "speculative",
    "kv_cache",
    "mmproj",
    "draft",
    "status",
    "recipe_ids",
    "provenance",
    "evidence",
}
CARD_OPTIONAL_KEYS = {
    "params",
    "recommended_npu_quant",
    "npu_spec",
    "native_context",
    "max_context",
    "default_context",
    "features",
    "audio",
    "http_routes",
    "notes",
    "aliases",
    "license",
    "sampling_defaults",
}
MATCH_KEYS = {"gguf_arch", "config_arch", "filename_patterns"}
HUGGINGFACE_KEYS = {"repo", "repos", "url"}
QUANT_FORMATS_KEYS = {"dense_attention", "routed_experts", "recommended"}
MMPROJ_KEYS = {"file", "source", "bytes", "sha256"}
DRAFT_KEYS = {"file", "kind", "source", "bytes", "sha256"}
LICENSE_KEYS = {
    "name",
    "spdx",
    "url",
    "license_sha256",
    "gated",
    "requires_acceptance",
    "terms_note",
}
CARD_PROVENANCE_KEYS = {"source", "source_commit", "license", "adaptations"}
EVIDENCE_KEYS = {"status", "measured_on", "docs", "notes"}

PROFILE_REQUIRED_KEYS = {
    "id",
    "name",
    "status",
    "source_note",
    "dense",
    "experts",
    "constraints",
    "notes",
}
PROFILE_ROLE_KEYS = {"native", "converted", "note"}
CONVERSION_REQUIRED_KEYS = {
    "from",
    "to",
    "scope",
    "trigger",
    "memory_growth_factor",
    "note",
}
CONSTRAINT_REQUIRED_KEYS = {"kind", "applies_to", "value", "note"}

PROVENANCE_REQUIRED_KEYS = {"id", "card", "sources"}
PROVENANCE_SOURCE_REQUIRED_KEYS = {
    "uri",
    "kind",
    "license",
    "gated",
    "requires_acceptance",
    "verified_on",
}
PROVENANCE_SOURCE_OPTIONAL_KEYS = {
    "repo",
    "path",
    "observed_revision",
    "revision_ref",
    "remote_lfs_sha256",
    "license_name",
    "license_url",
    "license_file",
    "license_file_sha256",
    "manifest",
    "manifest_sha256",
    "access_error",
    "note",
    "upstream_repo",
    "upstream_license",
    "upstream_license_name",
    "upstream_license_url",
    "bound_artifact_sha256",
}
MANIFEST_REQUIRED_KEYS = {
    "schema",
    "repository",
    "revision",
    "license",
    "files",
    "file_count",
    "total_file_bytes",
    "unsupported",
}
MANIFEST_LICENSE_KEYS = {
    "name",
    "spdx",
    "url",
    "file",
    "sha256",
    "gated",
    "requires_acceptance",
    "note",
}
MANIFEST_FILE_REQUIRED_KEYS = {"path", "size", "sha256"}
MANIFEST_FILE_OPTIONAL_KEYS = {"lfs", "upstream_blob"}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_date(value) -> bool:
    if not isinstance(value, str) or DATE_RE.fullmatch(value) is None:
        return False
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _valid_sha(value) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _valid_commit(value) -> bool:
    return isinstance(value, str) and COMMIT_RE.fullmatch(value) is not None


def _check_allowed_keys(errors, label, obj, allowed):
    if not isinstance(obj, dict):
        errors.append(f"{label} must be an object")
        return
    unknown = sorted(set(obj) - allowed)
    if unknown:
        errors.append(f"{label} contains unknown key(s): {', '.join(unknown)}")


def _check_string_list(errors, label, value, *, allow_empty=True):
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        errors.append(f"{label} must be a list of non-empty strings")
        return
    if len(set(value)) != len(value):
        errors.append(f"{label} contains duplicate entries")
    if not allow_empty and not value:
        errors.append(f"{label} must not be empty")


def normalize_quant_token(token: str) -> str:
    """Lowercase, '-' -> '_', strip a leading 'ud_' prefix (MBufo parity)."""
    value = token.strip().lower().replace("-", "_")
    if value.startswith("ud_"):
        value = value[3:]
    return value


def quant_token_matches(file_token: str, candidate: str) -> bool:
    """Match a normalized file/card quant token with trailing-segment fallback.

    Mirrors MBufo admin_ops.cpp QuantTokenMatches: Q4_K_M -> Q4_K,
    UD-Q4_K_XL -> Q4_K, MXFP4_MOE -> MXFP4.
    """
    target = normalize_quant_token(candidate)
    current = normalize_quant_token(file_token)
    if current == target:
        return True
    while True:
        pos = current.rfind("_")
        if pos <= 0:
            return False
        current = current[:pos]
        if current == target:
            return True


def token_in_tokens(token: str, tokens) -> bool:
    return any(quant_token_matches(token, candidate) for candidate in tokens)


def wildcard_match(pattern: str, text: str) -> bool:
    """Case-insensitive '*' wildcard matching (MBufo WildcardMatchLower)."""
    pat = pattern.lower()
    txt = text.lower()
    p = 0
    t = 0
    star = -1
    mark = 0
    while t < len(txt):
        if p < len(pat) and pat[p] == txt[t]:
            p += 1
            t += 1
        elif p < len(pat) and pat[p] == "*":
            star = p
            p += 1
            mark = t
        elif star != -1:
            p = star + 1
            t = mark + 1
            mark = t
        else:
            return False
    while p < len(pat) and pat[p] == "*":
        p += 1
    return p == len(pat)


def profile_accepted_tokens(profile: dict) -> list[str]:
    tokens: list[str] = []
    for role in ("dense", "experts"):
        section = profile.get(role, {})
        tokens.extend(section.get("native", []))
        for conversion in section.get("converted", []):
            if isinstance(conversion, dict) and conversion.get("from"):
                tokens.append(conversion["from"])
    # Preserve order, remove exact duplicates (case-insensitive normalized).
    seen = set()
    unique = []
    for token in tokens:
        key = normalize_quant_token(token)
        if key not in seen:
            seen.add(key)
            unique.append(token)
    return unique


def quant_advisory(card: dict, profiles: dict[str, dict], quant_label=None, observed_types=None) -> dict:
    """Return quant compatibility and load-time conversion-cost advisories."""
    if not isinstance(card, dict):
        raise ValueError("quant_advisory requires a card object")
    profile = profiles.get(card.get("quant_profile"))
    if profile is None:
        raise ValueError(f"unknown quant profile {card.get('quant_profile')!r}")
    observed = {
        normalize_quant_token(item.get("type", item) if isinstance(item, dict) else item)
        for item in (observed_types or [])
    }
    normalized_label = normalize_quant_token(quant_label) if quant_label else None
    status = profile.get("status", "documented")
    conversions = []
    warnings = []
    seen_conversions = set()
    for role in ("dense", "experts"):
        section = profile.get(role, {})
        for conversion in section.get("converted", []):
            source = conversion.get("from", "")
            source_norm = normalize_quant_token(source)
            label_hit = bool(
                normalized_label
                and quant_token_matches(normalized_label, source)
            )
            type_hit = source_norm in observed
            if not (label_hit or type_hit):
                continue
            key = (role, source_norm, normalize_quant_token(str(conversion.get("to"))))
            if key in seen_conversions:
                continue
            seen_conversions.add(key)
            entry = dict(conversion)
            entry["scope"] = role if "scope" not in entry else entry["scope"]
            conversions.append(entry)
            factor = conversion.get("memory_growth_factor")
            if isinstance(factor, (int, float)) and factor > 1.0:
                warnings.append(
                    f"{role} load-time conversion {source} -> {conversion.get('to')} "
                    f"increases tensor bytes by {factor:.3f}x"
                )
    for constraint in profile.get("constraints", []):
        applies = constraint.get("applies_to", [])
        hit = False
        if normalized_label and token_in_tokens(normalized_label, applies):
            hit = True
        if any(normalize_quant_token(item) in observed for item in applies):
            hit = True
        if hit:
            warnings.append(
                f"{constraint.get('kind')} constraint ({constraint.get('value')}): "
                f"{constraint.get('note')}"
            )
    accepted = None
    certified = None
    if normalized_label:
        accepted_tokens = profile_accepted_tokens(profile)
        if status == "documented" and accepted_tokens:
            accepted = token_in_tokens(normalized_label, accepted_tokens)
        certified = token_in_tokens(
            normalized_label, card.get("certified_quants", [])
        )
        if status == "documented" and accepted is False:
            warnings.append(
                f"quant token {quant_label!r} is not in profile "
                f"{profile['id']!r} accepted formats"
            )
    if status == "unprofiled":
        advisory_status = "unprofiled"
    elif any(
        constraint.get("kind") == "row_width_incompatible"
        for constraint in profile.get("constraints", [])
        if constraint.get("applies_to")
        and (
            (normalized_label and token_in_tokens(normalized_label, constraint["applies_to"]))
            or any(
                normalize_quant_token(item) in observed
                for item in constraint["applies_to"]
            )
        )
    ):
        advisory_status = "incompatible"
    elif conversions:
        advisory_status = "conversion"
    elif accepted:
        advisory_status = "compatible"
    else:
        advisory_status = "unknown"
    return {
        "card_id": card.get("id"),
        "profile": profile.get("id"),
        "quant": quant_label,
        "normalized_quant": normalized_label,
        "observed_types": sorted(observed),
        "status": advisory_status,
        "accepted": accepted,
        "certified": certified,
        "conversions": conversions,
        "warnings": warnings,
        "profile_notes": list(profile.get("notes", [])),
        "advisory": "; ".join(warnings) if warnings else None,
    }


def _match_result(card: dict, matched_by: str) -> dict:
    return {
        "card_id": card["id"],
        "matched_by": matched_by,
        "default_subdir": card.get("default_subdir"),
        "quant_profile": card.get("quant_profile"),
    }


def _refine_candidates(candidates: list[dict], filename):
    """Disambiguate same-tier matches by filename pattern, then recipe link."""
    if len(candidates) <= 1:
        return candidates
    if filename:
        base = pathlib.PurePosixPath(filename.replace("\\", "/")).name
        filtered = []
        for card in candidates:
            if any(
                wildcard_match(pattern, base)
                for pattern in card.get("match", {}).get("filename_patterns", [])
            ):
                filtered.append(card)
        if filtered:
            candidates = filtered
    if len(candidates) > 1:
        with_recipes = [card for card in candidates if card.get("recipe_ids")]
        if with_recipes:
            candidates = with_recipes
    return candidates


def classify_card(cards: list[dict], *, repo=None, gguf_arch=None, config_arch=None, filename=None):
    """Match an artifact to a card: repo > gguf_arch/config_arch > filename.

    Same-tier ambiguity is resolved by filename pattern matches, then by
    preferring cards linked to strixd-recipes recipes, then card order.
    """
    if repo:
        repo_lower = repo.lower()
        candidates = []
        for card in cards:
            hf = card.get("huggingface", {})
            repos = list(hf.get("repos") or [])
            repo_primary = hf.get("repo")
            if repo_primary and repo_primary not in repos:
                repos.append(repo_primary)
            if any(item.lower() == repo_lower for item in repos):
                candidates.append(card)
        if candidates:
            return _match_result(_refine_candidates(candidates, filename)[0], "repo")
    if gguf_arch:
        arch_lower = gguf_arch.lower()
        candidates = [
            card
            for card in cards
            if any(
                item.lower() == arch_lower
                for item in card.get("match", {}).get("gguf_arch", [])
            )
        ]
        if candidates:
            return _match_result(
                _refine_candidates(candidates, filename)[0], "gguf_arch"
            )
    if config_arch:
        arch_values = config_arch if isinstance(config_arch, list) else [config_arch]
        lowered = [str(value).lower() for value in arch_values]
        candidates = [
            card
            for card in cards
            if any(
                item.lower() in lowered
                for item in card.get("match", {}).get("config_arch", [])
            )
        ]
        if candidates:
            return _match_result(
                _refine_candidates(candidates, filename)[0], "config_arch"
            )
    if filename:
        base = pathlib.PurePosixPath(filename.replace("\\", "/")).name
        candidates = [
            card
            for card in cards
            if any(
                wildcard_match(pattern, base)
                for pattern in card.get("match", {}).get("filename_patterns", [])
            )
        ]
        if candidates:
            return _match_result(
                _refine_candidates(candidates, filename)[0], "filename_pattern"
            )
    return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_recipes(root: pathlib.Path) -> dict[str, dict]:
    recipes: dict[str, dict] = {}
    recipes_dir = root / "recipes"
    if not recipes_dir.is_dir():
        return recipes
    for path in sorted(recipes_dir.rglob("*.toml")):
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError, OSError):
            continue
        recipe_id = data.get("id")
        if isinstance(recipe_id, str):
            recipes[recipe_id] = data
    return recipes


def recipe_sources(recipe: dict) -> list[str]:
    sources = []
    for artifact in recipe.get("artifacts", []):
        if isinstance(artifact, dict) and isinstance(artifact.get("source"), str):
            sources.append(artifact["source"])
    for overlay in recipe.get("overlays", []) or []:
        if isinstance(overlay, dict) and isinstance(overlay.get("source"), str):
            sources.append(overlay["source"])
    for key in ("drafter", "vision"):
        comp = recipe.get(key)
        if isinstance(comp, dict) and isinstance(comp.get("source"), str):
            sources.append(comp["source"])
    seen = set()
    unique = []
    for source in sources:
        if source not in seen:
            seen.add(source)
            unique.append(source)
    return unique


def load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_catalog_files(root: pathlib.Path) -> dict:
    catalog = root / "catalog"
    cards_doc = load_json(catalog / "model-cards.json")
    profiles_doc = load_json(catalog / "quant-profiles.json")
    provenance_doc = load_json(catalog / "recipe-provenance.json")
    manifests = {}
    manifest_dir = catalog / "manifests"
    if manifest_dir.is_dir():
        for path in sorted(manifest_dir.glob("*.json")):
            manifests[path.relative_to(root).as_posix()] = load_json(path)
    return {
        "cards_doc": cards_doc,
        "profiles_doc": profiles_doc,
        "provenance_doc": provenance_doc,
        "manifests": manifests,
        "recipes": load_recipes(root),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_card(card: dict, label: str, profiles: dict[str, dict]) -> list[str]:
    errors: list[str] = []
    if not isinstance(card, dict):
        return [f"{label} must be an object"]
    _check_allowed_keys(
        errors,
        label,
        card,
        CARD_REQUIRED_KEYS | CARD_OPTIONAL_KEYS,
    )
    missing = sorted(CARD_REQUIRED_KEYS - set(card))
    if missing:
        errors.append(f"{label} missing required key(s): {', '.join(missing)}")
    if card.get("schema") != CARD_SCHEMA:
        errors.append(f"{label}.schema must be {CARD_SCHEMA!r}")
    card_id = card.get("id")
    if not isinstance(card_id, str) or SLUG_RE.fullmatch(card_id) is None:
        errors.append(f"{label}.id must be a slug")
    if not isinstance(card.get("name"), str) or not card["name"]:
        errors.append(f"{label}.name must be a non-empty string")
    if card.get("task") not in TASKS:
        errors.append(f"{label}.task must be one of {sorted(TASKS)}")
    if card.get("format") not in CARD_FORMATS:
        errors.append(f"{label}.format must be one of {sorted(CARD_FORMATS)}")
    default_subdir = card.get("default_subdir")
    if not isinstance(default_subdir, str) or SLUG_RE.fullmatch(default_subdir) is None:
        errors.append(f"{label}.default_subdir must be a slug")
    match = card.get("match")
    if not isinstance(match, dict):
        errors.append(f"{label}.match must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.match", match, MATCH_KEYS)
        if set(match) != MATCH_KEYS:
            errors.append(f"{label}.match must contain {sorted(MATCH_KEYS)}")
        for key in MATCH_KEYS:
            value = match.get(key)
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item for item in value
            ):
                errors.append(f"{label}.match.{key} must be a list of strings")
                continue
            if len(set(value)) != len(value):
                errors.append(f"{label}.match.{key} contains duplicates")
            if key == "filename_patterns":
                for pattern in value:
                    if not isinstance(pattern, str) or not pattern:
                        continue
                    if any(ch in pattern for ch in "?[]{}"):
                        errors.append(
                            f"{label}.match.filename_patterns only supports '*' wildcards: {pattern!r}"
                        )
        if not any(
            isinstance(match.get(key), list) and match.get(key)
            for key in MATCH_KEYS
        ):
            errors.append(f"{label}.match must declare at least one match rule")
    hf = card.get("huggingface")
    if not isinstance(hf, dict):
        errors.append(f"{label}.huggingface must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.huggingface", hf, HUGGINGFACE_KEYS)
        if not isinstance(hf.get("repo"), str) or not hf["repo"] or "/" not in hf["repo"]:
            errors.append(f"{label}.huggingface.repo must be 'owner/name'")
        _check_string_list(errors, f"{label}.huggingface.repos", hf.get("repos"), allow_empty=False)
        if isinstance(hf.get("repo"), str) and isinstance(hf.get("repos"), list):
            if hf["repo"] not in hf["repos"]:
                errors.append(
                    f"{label}.huggingface.repo must be included in .repos"
                )
        if "url" in hf and (
            not isinstance(hf["url"], str) or not hf["url"].startswith("https://huggingface.co/")
        ):
            errors.append(f"{label}.huggingface.url must be a Hugging Face URL")
    qf = card.get("quant_formats")
    if not isinstance(qf, dict):
        errors.append(f"{label}.quant_formats must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.quant_formats", qf, QUANT_FORMATS_KEYS)
        if set(qf) != QUANT_FORMATS_KEYS:
            errors.append(
                f"{label}.quant_formats must contain {sorted(QUANT_FORMATS_KEYS)}"
            )
        _check_string_list(errors, f"{label}.quant_formats.dense_attention", qf.get("dense_attention"))
        _check_string_list(errors, f"{label}.quant_formats.routed_experts", qf.get("routed_experts"))
        recommended = qf.get("recommended")
        if recommended is not None and (
            not isinstance(recommended, str) or not recommended
        ):
            errors.append(f"{label}.quant_formats.recommended must be a string or null")
    _check_string_list(errors, f"{label}.certified_quants", card.get("certified_quants"))
    backends = card.get("backends")
    if not isinstance(backends, list) or not backends or any(
        item not in BACKENDS for item in backends
    ):
        errors.append(f"{label}.backends must be a non-empty list from {sorted(BACKENDS)}")
    elif len(set(backends)) != len(backends):
        errors.append(f"{label}.backends contains duplicates")
    if card.get("recommended_backend") not in BACKENDS:
        errors.append(f"{label}.recommended_backend must be in {sorted(BACKENDS)}")
    elif isinstance(backends, list) and card["recommended_backend"] not in backends:
        errors.append(f"{label}.recommended_backend must be listed in .backends")
    _check_string_list(errors, f"{label}.npu_quants", card.get("npu_quants"))
    if "recommended_npu_quant" in card and (
        not isinstance(card["recommended_npu_quant"], str)
        or not card["recommended_npu_quant"]
    ):
        errors.append(f"{label}.recommended_npu_quant must be a non-empty string")
    elif (
        "recommended_npu_quant" in card
        and isinstance(card.get("npu_quants"), list)
        and card["recommended_npu_quant"] not in card["npu_quants"]
    ):
        errors.append(f"{label}.recommended_npu_quant must be listed in .npu_quants")
    if "npu_spec" in card and not isinstance(card["npu_spec"], dict):
        errors.append(f"{label}.npu_spec must be an object")
    spec = card.get("speculative")
    if not isinstance(spec, list) or any(item not in SPECULATIVE_KINDS for item in spec):
        errors.append(f"{label}.speculative must list values from {sorted(SPECULATIVE_KINDS)}")
    elif len(set(spec)) != len(spec):
        errors.append(f"{label}.speculative contains duplicates")
    kv = card.get("kv_cache")
    if not isinstance(kv, list) or any(item not in KV_MODES for item in kv):
        errors.append(f"{label}.kv_cache must list values from {sorted(KV_MODES)}")
    elif len(set(kv)) != len(kv):
        errors.append(f"{label}.kv_cache contains duplicates")
    mmproj = card.get("mmproj")
    if isinstance(mmproj, bool):
        pass
    elif isinstance(mmproj, dict):
        _check_allowed_keys(errors, f"{label}.mmproj", mmproj, MMPROJ_KEYS)
        if not isinstance(mmproj.get("file"), str) or not mmproj["file"]:
            errors.append(f"{label}.mmproj.file must be a non-empty string")
        if "bytes" in mmproj and (not _is_int(mmproj["bytes"]) or mmproj["bytes"] < 1):
            errors.append(f"{label}.mmproj.bytes must be a positive integer")
        if "sha256" in mmproj and not _valid_sha(mmproj["sha256"]):
            errors.append(f"{label}.mmproj.sha256 must be a lowercase 64-hex digest")
    else:
        errors.append(f"{label}.mmproj must be a boolean or object")
    draft = card.get("draft")
    if isinstance(draft, bool):
        pass
    elif isinstance(draft, dict):
        _check_allowed_keys(errors, f"{label}.draft", draft, DRAFT_KEYS)
        for key in ("file", "kind"):
            if not isinstance(draft.get(key), str) or not draft[key]:
                errors.append(f"{label}.draft.{key} must be a non-empty string")
        if "bytes" in draft and (not _is_int(draft["bytes"]) or draft["bytes"] < 1):
            errors.append(f"{label}.draft.bytes must be a positive integer")
        if "sha256" in draft and not _valid_sha(draft["sha256"]):
            errors.append(f"{label}.draft.sha256 must be a lowercase 64-hex digest")
    else:
        errors.append(f"{label}.draft must be a boolean or object")
    if card.get("status") not in CARD_STATUSES:
        errors.append(f"{label}.status must be one of {sorted(CARD_STATUSES)}")
    _check_string_list(errors, f"{label}.recipe_ids", card.get("recipe_ids"))
    profile_id = card.get("quant_profile")
    if not isinstance(profile_id, str) or profile_id not in profiles:
        errors.append(f"{label}.quant_profile references unknown profile {profile_id!r}")
    else:
        profile = profiles[profile_id]
        if profile.get("status") == "documented" and card.get("certified_quants"):
            accepted = profile_accepted_tokens(profile)
            if accepted:
                for quant in card["certified_quants"]:
                    if not token_in_tokens(quant, accepted):
                        errors.append(
                            f"{label}.certified_quants token {quant!r} is not accepted by quant_profile {profile_id!r}"
                        )
    provenance = card.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{label}.provenance must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.provenance", provenance, CARD_PROVENANCE_KEYS)
        for key in ("source", "license"):
            if not isinstance(provenance.get(key), str) or not provenance[key]:
                errors.append(f"{label}.provenance.{key} must be a non-empty string")
        source_text = provenance.get("source", "")
        if "mbufo" in source_text.lower():
            if not _valid_commit(provenance.get("source_commit")):
                errors.append(f"{label}.provenance.source_commit must be a 40-hex commit")
        elif "source_commit" in provenance and not _valid_commit(provenance.get("source_commit")):
            errors.append(f"{label}.provenance.source_commit must be a 40-hex commit when present")
        _check_string_list(
            errors,
            f"{label}.provenance.adaptations",
            provenance.get("adaptations"),
        )
    evidence = card.get("evidence")
    if not isinstance(evidence, dict):
        errors.append(f"{label}.evidence must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.evidence", evidence, EVIDENCE_KEYS)
        if evidence.get("status") not in EVIDENCE_STATUSES:
            errors.append(
                f"{label}.evidence.status must be one of {sorted(EVIDENCE_STATUSES)}"
            )
        if "measured_on" in evidence and not _valid_date(evidence["measured_on"]):
            errors.append(f"{label}.evidence.measured_on must be YYYY-MM-DD")
        if evidence.get("status") == "measured" and "measured_on" not in evidence:
            errors.append(f"{label}.evidence.measured_on is required when status is measured")
        _check_string_list(errors, f"{label}.evidence.docs", evidence.get("docs", []))
        if "notes" in evidence and not isinstance(evidence["notes"], str):
            errors.append(f"{label}.evidence.notes must be a string")
    license_obj = card.get("license")
    if license_obj is not None:
        if not isinstance(license_obj, dict):
            errors.append(f"{label}.license must be an object")
        else:
            _check_allowed_keys(errors, f"{label}.license", license_obj, LICENSE_KEYS)
            if not isinstance(license_obj.get("name"), str) or not license_obj["name"]:
                errors.append(f"{label}.license.name must be a non-empty string")
            if "gated" in license_obj and license_obj["gated"] not in (True, False, "unknown"):
                errors.append(f"{label}.license.gated must be boolean or 'unknown'")
            if "requires_acceptance" in license_obj and license_obj[
                "requires_acceptance"
            ] not in (True, False, "unknown"):
                errors.append(
                    f"{label}.license.requires_acceptance must be boolean or 'unknown'"
                )
            if "license_sha256" in license_obj and not _valid_sha(license_obj["license_sha256"]):
                errors.append(f"{label}.license.license_sha256 must be 64 lowercase hex")
    for key in ("native_context", "max_context", "default_context"):
        if key in card and (not _is_int(card[key]) or card[key] < 1):
            errors.append(f"{label}.{key} must be a positive integer")
    if "features" in card:
        _check_string_list(errors, f"{label}.features", card["features"])
    if "http_routes" in card:
        _check_string_list(errors, f"{label}.http_routes", card["http_routes"])
    if "audio" in card and not isinstance(card["audio"], bool):
        errors.append(f"{label}.audio must be a boolean")
    if "sampling_defaults" in card and not isinstance(card["sampling_defaults"], dict):
        errors.append(f"{label}.sampling_defaults must be an object")
    if "notes" in card and not isinstance(card["notes"], str):
        errors.append(f"{label}.notes must be a string")
    if "aliases" in card:
        _check_string_list(errors, f"{label}.aliases", card["aliases"])
    return errors


def validate_profiles_doc(doc: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["quant-profiles.json must be an object"]
    unknown = sorted(set(doc) - {"schema", "source", "formats", "profiles"})
    if unknown:
        errors.append(f"quant-profiles contains unknown key(s): {', '.join(unknown)}")
    if doc.get("schema") != QUANT_PROFILES_SCHEMA:
        errors.append(f"quant-profiles.schema must be {QUANT_PROFILES_SCHEMA!r}")
    formats = doc.get("formats")
    format_names = set()
    format_ggml = set()
    if not isinstance(formats, list) or not formats:
        errors.append("quant-profiles.formats must be a non-empty list")
    else:
        for index, fmt in enumerate(formats):
            label = f"formats[{index}]"
            if not isinstance(fmt, dict):
                errors.append(f"{label} must be an object")
                continue
            expected = {"name", "ggml_type", "block_elements", "block_bytes", "bpw", "category"}
            if set(fmt) != expected:
                errors.append(f"{label} must contain exactly {sorted(expected)}")
            name = fmt.get("name")
            if not isinstance(name, str) or not name:
                errors.append(f"{label}.name must be a non-empty string")
            elif name in format_names:
                errors.append(f"{label} duplicates format {name!r}")
            format_names.add(name)
            ggml_type = fmt.get("ggml_type")
            if not _is_int(ggml_type) or ggml_type < 0:
                errors.append(f"{label}.ggml_type must be a non-negative integer")
            elif ggml_type in format_ggml:
                errors.append(f"{label} duplicates ggml_type {ggml_type}")
            format_ggml.add(ggml_type)
            if not _is_int(fmt.get("block_elements")) or fmt["block_elements"] < 1:
                errors.append(f"{label}.block_elements must be positive int")
            if not _is_int(fmt.get("block_bytes")) or fmt["block_bytes"] < 1:
                errors.append(f"{label}.block_bytes must be positive int")
            bpw = fmt.get("bpw")
            if not isinstance(bpw, (int, float)) or isinstance(bpw, bool) or bpw <= 0:
                errors.append(f"{label}.bpw must be positive number")
            elif _is_int(fmt.get("block_elements")) and _is_int(fmt.get("block_bytes")):
                expected_bpw = round(fmt["block_bytes"] * 8 / fmt["block_elements"], 6)
                if abs(round(bpw, 6) - expected_bpw) > 0.000001:
                    errors.append(
                        f"{label}.bpw {bpw} does not match block geometry ({expected_bpw})"
                    )
            if fmt.get("category") not in {"float", "integer", "legacy_quant", "k_quant", "i_quant", "microscaling", "rocm_fp", "ternary"}:
                errors.append(f"{label}.category is not a recognized kind")
    profiles = doc.get("profiles")
    profile_ids = set()
    if not isinstance(profiles, list) or not profiles:
        errors.append("quant-profiles.profiles must be a non-empty list")
    else:
        for index, profile in enumerate(profiles):
            label = f"profiles[{index}]"
            if not isinstance(profile, dict):
                errors.append(f"{label} must be an object")
                continue
            _check_allowed_keys(errors, label, profile, PROFILE_REQUIRED_KEYS)
            missing = sorted(PROFILE_REQUIRED_KEYS - set(profile))
            if missing:
                errors.append(f"{label} missing required key(s): {', '.join(missing)}")
            pid = profile.get("id")
            if not isinstance(pid, str) or SLUG_RE.fullmatch(pid) is None:
                errors.append(f"{label}.id must be a slug")
            elif pid in profile_ids:
                errors.append(f"{label} duplicates profile id {pid!r}")
            profile_ids.add(pid)
            if not isinstance(profile.get("name"), str) or not profile["name"]:
                errors.append(f"{label}.name must be non-empty string")
            if profile.get("status") not in {"documented", "unprofiled"}:
                errors.append(f"{label}.status must be 'documented' or 'unprofiled'")
            if not isinstance(profile.get("source_note"), str):
                errors.append(f"{label}.source_note must be a string")
            for role in ("dense", "experts"):
                section = profile.get(role)
                if not isinstance(section, dict):
                    errors.append(f"{label}.{role} must be an object")
                    continue
                _check_allowed_keys(errors, f"{label}.{role}", section, PROFILE_ROLE_KEYS)
                _check_string_list(errors, f"{label}.{role}.native", section.get("native", []))
                if "note" in section and not isinstance(section["note"], str):
                    errors.append(f"{label}.{role}.note must be a string")
                converted = section.get("converted", [])
                if not isinstance(converted, list):
                    errors.append(f"{label}.{role}.converted must be a list")
                else:
                    for cidx, conversion in enumerate(converted):
                        clabel = f"{label}.{role}.converted[{cidx}]"
                        if not isinstance(conversion, dict):
                            errors.append(f"{clabel} must be an object")
                            continue
                        _check_allowed_keys(errors, clabel, conversion, CONVERSION_REQUIRED_KEYS)
                        missing = sorted(CONVERSION_REQUIRED_KEYS - set(conversion))
                        if missing:
                            errors.append(
                                f"{clabel} missing required key(s): {', '.join(missing)}"
                            )
                        if not isinstance(conversion.get("from"), str) or not conversion["from"]:
                            errors.append(f"{clabel}.from must be non-empty string")
                        if conversion.get("to") is not None and (
                            not isinstance(conversion.get("to"), str) or not conversion["to"]
                        ):
                            errors.append(f"{clabel}.to must be string or null")
                        if conversion.get("scope") not in {"dense", "experts"}:
                            errors.append(f"{clabel}.scope must be dense or experts")
                        if conversion.get("trigger") not in {"load", "upload"}:
                            errors.append(f"{clabel}.trigger must be load or upload")
                        factor = conversion.get("memory_growth_factor")
                        if factor is not None and (
                            not isinstance(factor, (int, float))
                            or isinstance(factor, bool)
                            or factor <= 0
                        ):
                            errors.append(f"{clabel}.memory_growth_factor must be positive number or null")
                        if not isinstance(conversion.get("note"), str):
                            errors.append(f"{clabel}.note must be a string")
            constraints = profile.get("constraints")
            if not isinstance(constraints, list):
                errors.append(f"{label}.constraints must be a list")
            else:
                for cidx, constraint in enumerate(constraints):
                    clabel = f"{label}.constraints[{cidx}]"
                    if not isinstance(constraint, dict):
                        errors.append(f"{clabel} must be an object")
                        continue
                    _check_allowed_keys(errors, clabel, constraint, CONSTRAINT_REQUIRED_KEYS)
                    missing = sorted(CONSTRAINT_REQUIRED_KEYS - set(constraint))
                    if missing:
                        errors.append(
                            f"{clabel} missing required key(s): {', '.join(missing)}"
                        )
                    if not isinstance(constraint.get("kind"), str) or not constraint["kind"]:
                        errors.append(f"{clabel}.kind must be non-empty string")
                    _check_string_list(errors, f"{clabel}.applies_to", constraint.get("applies_to", []))
                    value = constraint.get("value")
                    if value is not None and not _is_int(value):
                        errors.append(f"{clabel}.value must be integer or null")
                    if not isinstance(constraint.get("note"), str) or not constraint["note"]:
                        errors.append(f"{clabel}.note must be non-empty string")
            _check_string_list(errors, f"{label}.notes", profile.get("notes"))
    return errors


def validate_manifest(
    manifest: dict,
    label: str,
    *,
    expected_repository: str | None = None,
    expected_revision: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return [f"{label} must be an object"]
    _check_allowed_keys(errors, label, manifest, MANIFEST_REQUIRED_KEYS | {"notes"})
    missing = sorted(MANIFEST_REQUIRED_KEYS - set(manifest))
    if missing:
        errors.append(f"{label} missing required key(s): {', '.join(missing)}")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"{label}.schema must be {MANIFEST_SCHEMA!r}")
    repo = manifest.get("repository")
    if not isinstance(repo, str) or repo.count("/") != 1:
        errors.append(f"{label}.repository must be 'owner/name'")
    elif expected_repository is not None and repo != expected_repository:
        errors.append(
            f"{label}.repository {repo!r} does not match {expected_repository!r}"
        )
    revision = manifest.get("revision")
    if not _valid_commit(revision):
        errors.append(f"{label}.revision must be a 40-hex lowercase commit SHA")
    elif expected_revision is not None and revision != expected_revision:
        errors.append(f"{label}.revision does not match expected {expected_revision!r}")
    license_obj = manifest.get("license")
    if not isinstance(license_obj, dict):
        errors.append(f"{label}.license must be an object")
    else:
        _check_allowed_keys(errors, f"{label}.license", license_obj, MANIFEST_LICENSE_KEYS)
        if not isinstance(license_obj.get("name"), str) or not license_obj["name"]:
            errors.append(f"{label}.license.name must be non-empty string")
        if "sha256" in license_obj and not _valid_sha(license_obj["sha256"]):
            errors.append(f"{label}.license.sha256 must be 64 lowercase hex")
        if "gated" in license_obj and license_obj["gated"] not in (True, False, "unknown"):
            errors.append(f"{label}.license.gated must be boolean or 'unknown'")
        if "requires_acceptance" in license_obj and license_obj[
            "requires_acceptance"
        ] not in (True, False, "unknown"):
            errors.append(f"{label}.license.requires_acceptance must be boolean or 'unknown'")
    files = manifest.get("files")
    total_bytes = 0
    if not isinstance(files, list) or not files:
        errors.append(f"{label}.files must be a non-empty list")
    else:
        seen_paths = set()
        for index, entry in enumerate(files):
            flabel = f"{label}.files[{index}]"
            if not isinstance(entry, dict):
                errors.append(f"{flabel} must be an object")
                continue
            _check_allowed_keys(errors, flabel, entry, MANIFEST_FILE_REQUIRED_KEYS | MANIFEST_FILE_OPTIONAL_KEYS)
            missing = sorted(MANIFEST_FILE_REQUIRED_KEYS - set(entry))
            if missing:
                errors.append(f"{flabel} missing required key(s): {', '.join(missing)}")
            path = entry.get("path")
            if (
                not isinstance(path, str)
                or not path
                or path.startswith("/")
                or "\\" in path
                or any(part in ("", ".", "..") for part in path.split("/"))
            ):
                errors.append(f"{flabel}.path must be a safe relative POSIX path")
            elif path in seen_paths:
                errors.append(f"{flabel}.path duplicates {path!r}")
            seen_paths.add(path if isinstance(path, str) else "")
            if not _is_int(entry.get("size")) or entry["size"] < 0:
                errors.append(f"{flabel}.size must be a non-negative integer")
            else:
                total_bytes += entry["size"]
            if not _valid_sha(entry.get("sha256")):
                errors.append(f"{flabel}.sha256 must be 64 lowercase hex")
            if "lfs" in entry and not isinstance(entry["lfs"], bool):
                errors.append(f"{flabel}.lfs must be boolean")
            if "upstream_blob" in entry and not isinstance(entry["upstream_blob"], str):
                errors.append(f"{flabel}.upstream_blob must be a string")
            suffix = pathlib.PurePosixPath(path).suffix.lower() if isinstance(path, str) else ""
            if suffix in {".bin", ".pt", ".pth", ".ckpt"}:
                errors.append(f"{flabel}.path is a pickle/checkpoint payload: {path}")
        if isinstance(files, list) and len(files) != manifest.get("file_count"):
            errors.append(f"{label}.file_count does not match len(files)")
        if total_bytes != manifest.get("total_file_bytes"):
            errors.append(f"{label}.total_file_bytes does not match sum(files[].size)")
        if isinstance(license_obj, dict) and isinstance(license_obj.get("sha256"), str):
            license_file = license_obj.get("file")
            if not isinstance(license_file, str) or not license_file:
                errors.append(f"{label}.license.file is required when license.sha256 is set")
            else:
                matches = [
                    e for e in files if isinstance(e, dict) and e.get("path") == license_file
                ]
                if not matches:
                    errors.append(f"{label}.license.file {license_file!r} is not in files")
                elif matches[0].get("sha256") != license_obj["sha256"]:
                    errors.append(f"{label}.license.sha256 does not match license file entry")
    if not isinstance(manifest.get("file_count"), int) or isinstance(manifest.get("file_count"), bool):
        errors.append(f"{label}.file_count must be an integer")
    if not _is_int(manifest.get("total_file_bytes")) or manifest.get("total_file_bytes", -1) < 0:
        errors.append(f"{label}.total_file_bytes must be a non-negative integer")
    _check_string_list(errors, f"{label}.unsupported", manifest.get("unsupported"))
    if "notes" in manifest and not isinstance(manifest["notes"], str):
        errors.append(f"{label}.notes must be a string")
    return errors


def validate_catalog(root: pathlib.Path) -> tuple[list[str], list[str], dict]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        data = load_catalog_files(root)
    except (OSError, ValueError) as exc:
        return [f"cannot load catalog files: {exc}"], [], {}
    cards_doc = data["cards_doc"]
    profiles_doc = data["profiles_doc"]
    provenance_doc = data["provenance_doc"]
    manifests = data["manifests"]
    recipes = data["recipes"]

    profiles: dict[str, dict] = {}
    if not isinstance(profiles_doc, dict):
        errors.append("catalog/quant-profiles.json must be an object")
    else:
        profile_errors = validate_profiles_doc(profiles_doc)
        errors.extend(profile_errors)
        for profile in profiles_doc.get("profiles", []):
            if isinstance(profile, dict) and isinstance(profile.get("id"), str):
                profiles[profile["id"]] = profile

    cards: list[dict] = []
    if not isinstance(cards_doc, dict):
        errors.append("catalog/model-cards.json must be an object")
    else:
        _check_allowed_keys(
            errors,
            "model-cards",
            cards_doc,
            {"schema", "source", "counts", "cards"},
        )
        if cards_doc.get("schema") != CARD_CATALOG_SCHEMA:
            errors.append(f"model-cards.schema must be {CARD_CATALOG_SCHEMA!r}")
        cards_value = cards_doc.get("cards")
        if not isinstance(cards_value, list) or not cards_value:
            errors.append("model-cards.cards must be a non-empty list")
        else:
            cards = [card for card in cards_value if isinstance(card, dict)]
            seen_ids = {}
            subdirs = {}
            for index, card in enumerate(cards_value):
                label = f"cards[{index}]"
                card_errors = validate_card(card, label, profiles)
                errors.extend(card_errors)
                if not isinstance(card, dict):
                    continue
                card_id = card.get("id")
                if isinstance(card_id, str):
                    if card_id in seen_ids:
                        errors.append(f"{label}.id duplicates card id {card_id!r}")
                    seen_ids[card_id] = card
                subdir = card.get("default_subdir")
                if isinstance(subdir, str):
                    if subdir in subdirs:
                        errors.append(
                            f"{label}.default_subdir {subdir!r} duplicates card {subdirs[subdir]!r}"
                        )
                    subdirs[subdir] = card_id
            # Duplicate repo/pattern warnings (advisory; matcher is ordered).
            repo_owners: dict[str, str] = {}
            pattern_owners: dict[str, str] = {}
            for card in cards:
                if not isinstance(card, dict):
                    continue
                hf = card.get("huggingface") if isinstance(card.get("huggingface"), dict) else {}
                for repo in hf.get("repos", []) if isinstance(hf.get("repos"), list) else []:
                    if not isinstance(repo, str):
                        continue
                    key = repo.lower()
                    if key in repo_owners and repo_owners[key] != card.get("id"):
                        warnings.append(
                            f"card {card.get('id')} and {repo_owners[key]} both register HF repo {repo}"
                        )
                    else:
                        repo_owners[key] = card.get("id")
                match = card.get("match") if isinstance(card.get("match"), dict) else {}
                for pattern in match.get("filename_patterns", []) if isinstance(match.get("filename_patterns"), list) else []:
                    if not isinstance(pattern, str):
                        continue
                    key = pattern.lower()
                    if key in pattern_owners and pattern_owners[key] != card.get("id"):
                        warnings.append(
                            f"card {card.get('id')} and {pattern_owners[key]} share filename pattern {pattern}"
                        )
                    else:
                        pattern_owners[key] = card.get("id")
        counts = cards_doc.get("counts")
        if isinstance(counts, dict):
            if counts.get("cards") != len(cards):
                errors.append(
                    f"model-cards.counts.cards {counts.get('cards')} != {len(cards)} cards"
                )
        elif cards_doc.get("counts") is not None:
            errors.append("model-cards.counts must be an object")

    # Recipe <-> card linking and coverage.
    card_by_id = {
        card["id"]: card for card in cards if isinstance(card.get("id"), str)
    }
    recipe_card: dict[str, str] = {}
    for card in cards:
        card_id = card.get("id")
        recipe_ids = card.get("recipe_ids")
        if not isinstance(recipe_ids, list):
            continue
        for recipe_id in recipe_ids:
            if not isinstance(recipe_id, str):
                continue
            if recipe_id not in recipes:
                errors.append(f"card {card_id} references unknown recipe id {recipe_id!r}")
                continue
            if recipe_id in recipe_card:
                errors.append(
                    f"recipe {recipe_id!r} is linked from both {recipe_card[recipe_id]!r} and {card_id!r}"
                )
            recipe_card[recipe_id] = card_id
            recipe = recipes[recipe_id]
            recipe_task = recipe.get("task", "llm")
            if recipe_task not in RECIPE_TASKS:
                errors.append(f"recipe {recipe_id} has unknown task {recipe_task!r}")
            card_task = card.get("task")
            allowed_tasks = TASK_TO_RECIPE.get(card_task, set())
            if allowed_tasks and recipe_task not in allowed_tasks:
                errors.append(
                    f"card {card_id} task {card_task!r} is incompatible with recipe {recipe_id} task {recipe_task!r}"
                )
            elif not allowed_tasks:
                warnings.append(
                    f"card {card_id} task {card_task!r} has no strixd RecipeTask mapping yet (recipe {recipe_id})"
                )
    for recipe_id in sorted(recipes):
        if recipe_id not in recipe_card:
            errors.append(f"recipe {recipe_id!r} is not linked to any model card")

    # Provenance coverage.
    provenance_recipes: dict[str, dict] = {}
    if not isinstance(provenance_doc, dict):
        errors.append("catalog/recipe-provenance.json must be an object")
    else:
        _check_allowed_keys(
            errors, "recipe-provenance", provenance_doc, {"schema", "verified_on", "recipes"}
        )
        if provenance_doc.get("schema") != PROVENANCE_SCHEMA:
            errors.append(f"recipe-provenance.schema must be {PROVENANCE_SCHEMA!r}")
        if not _valid_date(provenance_doc.get("verified_on")):
            errors.append("recipe-provenance.verified_on must be YYYY-MM-DD")
        entries = provenance_doc.get("recipes")
        if not isinstance(entries, list):
            errors.append("recipe-provenance.recipes must be a list")
            entries = []
        manifest_names = set(manifests)
        for index, entry in enumerate(entries):
            label = f"provenance.recipes[{index}]"
            if not isinstance(entry, dict):
                errors.append(f"{label} must be an object")
                continue
            _check_allowed_keys(errors, label, entry, PROVENANCE_REQUIRED_KEYS)
            missing = sorted(PROVENANCE_REQUIRED_KEYS - set(entry))
            if missing:
                errors.append(f"{label} missing required key(s): {', '.join(missing)}")
            recipe_id = entry.get("id")
            if not isinstance(recipe_id, str) or recipe_id not in recipes:
                errors.append(f"{label}.id references unknown recipe {recipe_id!r}")
                continue
            if recipe_id in provenance_recipes:
                errors.append(f"{label}.id duplicates provenance for {recipe_id!r}")
            provenance_recipes[recipe_id] = entry
            card_id = entry.get("card")
            if card_id not in card_by_id:
                errors.append(f"{label}.card references unknown card {card_id!r}")
            else:
                if recipe_card.get(recipe_id) != card_id:
                    errors.append(
                        f"{label}.card {card_id!r} does not match linked card {recipe_card.get(recipe_id)!r}"
                    )
            sources = entry.get("sources")
            if not isinstance(sources, list) or not sources:
                errors.append(f"{label}.sources must be a non-empty list")
                continue
            seen_uris = set()
            covered = set()
            for sidx, source in enumerate(sources):
                slabel = f"{label}.sources[{sidx}]"
                if not isinstance(source, dict):
                    errors.append(f"{slabel} must be an object")
                    continue
                _check_allowed_keys(
                    errors,
                    slabel,
                    source,
                    PROVENANCE_SOURCE_REQUIRED_KEYS | PROVENANCE_SOURCE_OPTIONAL_KEYS,
                )
                missing = sorted(PROVENANCE_SOURCE_REQUIRED_KEYS - set(source))
                if missing:
                    errors.append(f"{slabel} missing required key(s): {', '.join(missing)}")
                uri = source.get("uri")
                if not isinstance(uri, str) or not uri:
                    errors.append(f"{slabel}.uri must be a non-empty string")
                else:
                    if uri in seen_uris:
                        errors.append(f"{slabel}.uri duplicates {uri!r}")
                    seen_uris.add(uri)
                    covered.add(uri)
                kind = source.get("kind")
                if kind not in {"hf", "local", "generated"}:
                    errors.append(f"{slabel}.kind must be hf, local, or generated")
                license_value = source.get("license")
                if not isinstance(license_value, str) or not license_value:
                    errors.append(f"{slabel}.license must label the source license or 'unknown'")
                if source.get("gated") not in (True, False, "unknown"):
                    errors.append(f"{slabel}.gated must be bool or 'unknown'")
                if source.get("requires_acceptance") not in (True, False, "unknown"):
                    errors.append(f"{slabel}.requires_acceptance must be bool or 'unknown'")
                if not _valid_date(source.get("verified_on")):
                    errors.append(f"{slabel}.verified_on must be YYYY-MM-DD")
                if kind == "hf":
                    repo = source.get("repo")
                    if not isinstance(repo, str) or repo.count("/") != 1:
                        errors.append(f"{slabel}.repo must be 'owner/name' for hf sources")
                    path = source.get("path")
                    if path is not None and (
                        not isinstance(path, str)
                        or not path
                        or path.startswith("/")
                        or ".." in path.split("/")
                        or "\\" in path
                    ):
                        errors.append(f"{slabel}.path must be a safe relative path or null")
                    if "observed_revision" in source and source["observed_revision"] is not None and not _valid_commit(source["observed_revision"]):
                        errors.append(f"{slabel}.observed_revision must be a 40-hex commit or null")
                    if "remote_lfs_sha256" in source and source["remote_lfs_sha256"] is not None and not _valid_sha(source["remote_lfs_sha256"]):
                        errors.append(f"{slabel}.remote_lfs_sha256 must be 64 lowercase hex or null")
                    if "license_file_sha256" in source and source["license_file_sha256"] is not None and not _valid_sha(source["license_file_sha256"]):
                        errors.append(f"{slabel}.license_file_sha256 must be 64 lowercase hex or null")
                    if "bound_artifact_sha256" in source and source["bound_artifact_sha256"] is not None and not _valid_sha(source["bound_artifact_sha256"]):
                        errors.append(f"{slabel}.bound_artifact_sha256 must be 64 lowercase hex or null")
                    if path is None:
                        manifest_path = source.get("manifest")
                        access_error = source.get("access_error")
                        if manifest_path is None and not access_error:
                            errors.append(
                                f"{slabel}: repo-level multi-file source needs a manifest or an explicit access_error"
                            )
                        if manifest_path is not None:
                            if manifest_path not in manifest_names:
                                errors.append(
                                    f"{slabel}.manifest references missing file {manifest_path!r}"
                                )
                            else:
                                manifest = manifests[manifest_path]
                                if (
                                    isinstance(manifest, dict)
                                    and manifest.get("repository") != repo
                                ):
                                    errors.append(
                                        f"{slabel}.manifest repository {manifest.get('repository')!r} does not match {repo!r}"
                                    )
                            if not _valid_sha(source.get("manifest_sha256")):
                                errors.append(
                                    f"{slabel}.manifest_sha256 must be 64 lowercase hex"
                                )
                        if access_error is not None and not isinstance(access_error, str):
                            errors.append(f"{slabel}.access_error must be a string")
                elif kind == "local":
                    if not uri.startswith("local://"):
                        errors.append(f"{slabel}.uri must start with local://")
                elif kind == "generated":
                    if not uri.startswith("local://"):
                        errors.append(f"{slabel}.uri must start with local:// for generated artifacts")
            recipe = recipes[recipe_id]
            expected_sources = set(recipe_sources(recipe))
            missing_sources = sorted(expected_sources - covered)
            extra_sources = sorted(covered - expected_sources)
            for source in missing_sources:
                errors.append(
                    f"provenance for recipe {recipe_id!r} is missing source {source!r}"
                )
            for source in extra_sources:
                warnings.append(
                    f"provenance for recipe {recipe_id!r} lists source not present in recipe: {source!r}"
                )
    for recipe_id in sorted(recipes):
        if recipe_id not in provenance_recipes:
            errors.append(f"recipe {recipe_id!r} has no provenance entry")

    # Validate manifest files not referenced by provenance too.
    referenced_manifests = set()
    for entry in provenance_recipes.values():
        for source in entry.get("sources", []):
            if isinstance(source, dict) and isinstance(source.get("manifest"), str):
                referenced_manifests.add(source["manifest"])
    for manifest_path, manifest in sorted(manifests.items()):
        manifest_errors = validate_manifest(manifest, manifest_path)
        if manifest_path not in referenced_manifests:
            warnings.append(f"manifest {manifest_path} is not referenced by provenance")
        errors.extend(manifest_errors)
        if manifest_errors == [] and isinstance(manifest, dict) and isinstance(manifest.get("repository"), str):
            pass
    # Verify manifest_sha256 values against canonical bytes when manifest parsed cleanly.
    for entry in provenance_recipes.values():
        for source in entry.get("sources", []):
            if not isinstance(source, dict):
                continue
            manifest_path = source.get("manifest")
            if manifest_path in manifests and _valid_sha(source.get("manifest_sha256")):
                digest = canonical_manifest_sha256(manifests[manifest_path])
                if digest != source["manifest_sha256"]:
                    errors.append(
                        f"provenance source {source.get('uri')!r} manifest_sha256 does not match {manifest_path}"
                    )

    summary = {
        "cards": len(cards),
        "recipes": len(recipes),
        "quant_profiles": len(profiles),
        "quant_formats": len(profiles_doc.get("formats", [])) if isinstance(profiles_doc, dict) else 0,
        "provenance_recipes": len(provenance_recipes),
        "manifests": len(manifests),
        "source_count": sum(
            len(entry.get("sources", []))
            for entry in provenance_recipes.values()
            if isinstance(entry.get("sources"), list)
        ),
    }
    return errors, warnings, {
        "cards_doc": cards_doc,
        "profiles": profiles,
        "profiles_doc": profiles_doc,
        "provenance_doc": provenance_doc,
        "manifests": manifests,
        "recipes": recipes,
        "summary": summary,
    }


def canonical_json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def canonical_manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()


def render_catalog_docs(data: dict) -> str:
    """Render docs/MODEL_CATALOG.md deterministically from catalog data."""
    summary = data["summary"]
    cards = data["cards_doc"]["cards"]
    profiles_doc = data["profiles_doc"]
    provenance_doc = data["provenance_doc"]
    recipes = data["recipes"]
    lines = [
        "# Model Catalog & Capability Cards",
        "",
        "Generated by `python3 scripts/validate-catalog.py --write-docs` from",
        "`catalog/model-cards.json`, `catalog/quant-profiles.json`, and",
        "`catalog/recipe-provenance.json`. Do not edit by hand; `--check` fails when",
        "this file drifts from the catalog.",
        "",
        "## Counts",
        "",
        f"- Model cards: {summary['cards']}",
        f"- Recipes linked: {summary['recipes']}",
        f"- Quantization profiles: {summary['quant_profiles']}",
        f"- Quant format registry entries: {summary['quant_formats']}",
        f"- Recipe provenance entries: {summary['provenance_recipes']}",
        f"- Provenance sources: {summary['source_count']}",
        f"- Revision-pinned manifests: {summary['manifests']}",
        "",
        "## Model capability cards",
        "",
        "| Card | Task | Format | GGUF arch | Backends | Speculative | KV | mmproj | Status | Recipes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for card in cards:
        match = card.get("match", {})
        arches = ", ".join(match.get("gguf_arch", [])) or "—"
        recipe_ids = ", ".join(card.get("recipe_ids", [])) or "—"
        mmproj = card.get("mmproj")
        if isinstance(mmproj, dict):
            mmproj_text = f"`{mmproj.get('file', 'yes')}`"
        else:
            mmproj_text = "yes" if mmproj else "no"
        lines.append(
            "| `{id}` | {task} | {fmt} | {arch} | {backends} | {spec} | {kv} | {mmproj} | {status} | {recipes} |".format(
                id=card["id"],
                task=card.get("task", ""),
                fmt=card.get("format", ""),
                arch=arches,
                backends=", ".join(card.get("backends", [])),
                spec=", ".join(card.get("speculative", [])) or "—",
                kv=", ".join(card.get("kv_cache", [])) or "—",
                mmproj=mmproj_text,
                status=card.get("status", ""),
                recipes=recipe_ids,
            )
        )
    lines += [
        "",
        "## Quantization profiles & load-time conversions",
        "",
        "| Profile | Status | Dense native | Experts native | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for profile in profiles_doc.get("profiles", []):
        dense_native = ", ".join(profile.get("dense", {}).get("native", [])) or "—"
        experts_native = ", ".join(profile.get("experts", {}).get("native", [])) or "—"
        notes = "; ".join(profile.get("notes", [])) or "—"
        lines.append(
            f"| `{profile['id']}` | {profile['status']} | {dense_native} | {experts_native} | {notes} |"
        )
    lines += [
        "",
        "### Conversion costs and constraints",
        "",
        "| Profile | Scope | From | To | Trigger | Memory growth | Note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for profile in profiles_doc.get("profiles", []):
        for role in ("dense", "experts"):
            for conversion in profile.get(role, {}).get("converted", []):
                factor = conversion.get("memory_growth_factor")
                factor_text = f"{factor:.3f}x" if isinstance(factor, (int, float)) else "—"
                lines.append(
                    f"| `{profile['id']}` | {role} | {conversion['from']} | {conversion.get('to') or 'unspecified'} | {conversion['trigger']} | {factor_text} | {conversion['note']} |"
                )
        for constraint in profile.get("constraints", []):
            lines.append(
                f"| `{profile['id']}` | constraint | {', '.join(constraint.get('applies_to', []))} | — | — | — | {constraint['kind']}={constraint.get('value')}: {constraint['note']} |"
            )
    lines += [
        "",
        "## Recipe provenance, license & gated metadata",
        "",
        "| Recipe | Card | Source | Kind | License | Gated | Acceptance | Revision | License hash | Manifest |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in provenance_doc.get("recipes", []):
        for source in entry.get("sources", []):
            license_label = source.get("license", "unknown")
            if source.get("license_name"):
                license_label += f" ({source['license_name']})"
            revision = source.get("observed_revision") or source.get("revision_ref") or "—"
            license_hash = source.get("license_file_sha256") or "—"
            manifest = source.get("manifest") or "—"
            if source.get("access_error"):
                revision = "unavailable (access_error recorded)"
            lines.append(
                f"| `{entry['id']}` | `{entry['card']}` | `{source.get('uri')}` | {source.get('kind')} | {license_label} | {source.get('gated')} | {source.get('requires_acceptance')} | {revision} | {license_hash} | {manifest} |"
            )
    lines += [
        "",
        "## Evidence status",
        "",
        "| Card | Evidence | Measured on | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for card in cards:
        evidence = card.get("evidence", {})
        lines.append(
            f"| `{card['id']}` | {evidence.get('status', 'unmeasured')} | {evidence.get('measured_on', '—')} | {evidence.get('notes', '—')} |"
        )
    lines += [
        "",
        "## Attribution",
        "",
        "Capability metadata is adapted from MBufo `model_mapping.json` and",
        "`docs/QUANT_FORMATS.md` at commit",
        "`235c2736e5a3eb2a1a9e14245f09733e7db81d3b` (MIT; Copyright (c) 2026 Gufo",
        "contributors). See `THIRD_PARTY_NOTICES.md` and `third_party/mbufo/` for",
        "the license and notice texts. No model weights are included or",
        "redistributed by this repository.",
        "",
    ]
    return "\n".join(lines)


def check_docs(root: pathlib.Path, data: dict) -> tuple[list[str], str]:
    docs_path = root / "docs" / "MODEL_CATALOG.md"
    rendered = render_catalog_docs(data)
    try:
        committed = docs_path.read_text(encoding="utf-8")
    except OSError:
        return [
            f"docs/MODEL_CATALOG.md is missing; run python3 scripts/validate-catalog.py --write-docs"
        ], rendered
    if committed != rendered:
        return [
            "docs/MODEL_CATALOG.md is stale; run python3 scripts/validate-catalog.py --write-docs"
        ], rendered
    return [], rendered
