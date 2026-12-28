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
    "asr": {"asr"},
    "tts": {"tts"},
    "image_generation": {"image"},
    "video_generation": set(),
    "decide": {"decision"},
    "ocr": set(),
}
RECIPE_TASKS = {"llm", "embedding", "rerank", "tts", "asr", "decision", "image"}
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


def _resolve_path(raw, what: str = "catalog file") -> pathlib.Path:
    """Resolve a path argument and keep relative paths inside the cwd."""
    candidate = pathlib.Path(raw).expanduser()
    try:
        if not candidate.is_absolute():
            cwd = pathlib.Path.cwd().resolve()
            resolved = (cwd / candidate).resolve()
            if not resolved.is_relative_to(cwd):
                raise ValueError(f"{what} escapes current directory: {raw}")
            return resolved
        return candidate.resolve()
    except RuntimeError as exc:
        raise ValueError(f"{what} cannot be resolved: {exc}") from exc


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
        section = profile.get(role)
        if not isinstance(section, dict):
            continue
        native = section.get("native", [])
        if isinstance(native, list):
            tokens.extend(
                token for token in native if isinstance(token, str) and token
            )
        converted = section.get("converted", [])
        if isinstance(converted, list):
            for conversion in converted:
                if (
                    isinstance(conversion, dict)
                    and isinstance(conversion.get("from"), str)
                    and conversion["from"]
                ):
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


K_QUANT_ROW_MULTIPLE = 256


def _normalized_observed_types(observed_types) -> set[str]:
    observed = set()
    for item in observed_types or []:
        value = item.get("type", item) if isinstance(item, dict) else item
        if isinstance(value, str) and value:
            observed.add(normalize_quant_token(value))
    return observed


def _role_observed_types(observed_tensors) -> dict[str, set[str]] | None:
    if not isinstance(observed_tensors, list):
        return None
    roles: dict[str, set[str]] = {"dense": set(), "experts": set()}
    found = False
    for tensor in observed_tensors:
        if not isinstance(tensor, dict):
            continue
        tensor_type = tensor.get("type")
        if not isinstance(tensor_type, str) or not tensor_type:
            continue
        role = _tensor_role(tensor.get("name"))
        if role not in roles:
            return None
        roles[role].add(normalize_quant_token(tensor_type))
        found = True
    return roles if found else None


def _conversion_in_scope(
    conversion, role, label, observed, has_inventory, role_observed
) -> bool:
    source = conversion.get("from", "")
    if not isinstance(source, str) or not source:
        return False
    source_norm = normalize_quant_token(source)
    if role_observed is not None:
        return source_norm in role_observed.get(role, set())
    type_hit = source_norm in observed
    if has_inventory:
        return type_hit
    label_hit = bool(label and quant_token_matches(label, source))
    return label_hit or type_hit


def _collect_conversions(profile, label, observed, has_inventory, role_observed):
    conversions = []
    warnings = []
    seen = set()
    for role in ("dense", "experts"):
        section = profile.get(role)
        if not isinstance(section, dict):
            continue
        converted = section.get("converted")
        if not isinstance(converted, list):
            continue
        for conversion in converted:
            if not isinstance(conversion, dict):
                continue
            if not _conversion_in_scope(
                conversion, role, label, observed, has_inventory, role_observed
            ):
                continue
            source_norm = normalize_quant_token(str(conversion.get("from")))
            key = (
                role,
                source_norm,
                normalize_quant_token(str(conversion.get("to"))),
            )
            if key in seen:
                continue
            seen.add(key)
            entry = dict(conversion)
            entry["scope"] = role if "scope" not in entry else entry["scope"]
            conversions.append(entry)
            factor = conversion.get("memory_growth_factor")
            if isinstance(factor, (int, float)) and factor > 1.0:
                warnings.append(
                    f"{role} load-time conversion {conversion.get('from')} -> {conversion.get('to')} "
                    f"increases tensor bytes by {factor:.3f}x"
                )
    return conversions, warnings


def _constraint_hit(constraint, label, observed, has_inventory) -> bool:
    applies = constraint.get("applies_to", [])
    if not isinstance(applies, list):
        return False
    applies = [item for item in applies if isinstance(item, str) and item]
    type_hit = any(normalize_quant_token(item) in observed for item in applies)
    if has_inventory:
        return type_hit
    label_hit = bool(label and token_in_tokens(label, applies))
    return label_hit or type_hit


def _tensor_role(name) -> str:
    if not isinstance(name, str):
        return "unknown"
    lowered = name.lower()
    if any(marker in lowered for marker in ("_exps.", ".exps.", "experts.")):
        return "experts"
    return "dense"


def _tensor_row_width(tensor: dict):
    ne = tensor.get("ne")
    if (
        isinstance(ne, list)
        and ne
        and isinstance(ne[0], int)
        and not isinstance(ne[0], bool)
    ):
        return ne[0]
    shape = tensor.get("shape")
    if (
        isinstance(shape, list)
        and shape
        and isinstance(shape[-1], int)
        and not isinstance(shape[-1], bool)
    ):
        return shape[-1]
    return None


def _constraint_violated_by_tensors(constraint, observed_tensors) -> bool:
    if constraint.get("kind") != "row_width_incompatible":
        return False
    if not isinstance(observed_tensors, list):
        return False
    applies = constraint.get("applies_to", [])
    if not isinstance(applies, list):
        return False
    applies = [item for item in applies if isinstance(item, str) and item]
    for tensor in observed_tensors:
        if not isinstance(tensor, dict):
            continue
        if _tensor_role(tensor.get("name")) != "experts":
            continue
        tensor_type = tensor.get("type")
        if not isinstance(tensor_type, str) or not tensor_type:
            continue
        if not token_in_tokens(tensor_type, applies):
            continue
        row_width = _tensor_row_width(tensor)
        if (
            isinstance(row_width, int)
            and row_width > 0
            and row_width % K_QUANT_ROW_MULTIPLE != 0
        ):
            return True
    return False


def _advisory_status(status, definite_incompatible, conversions, accepted):
    if status == "unprofiled":
        return "unprofiled"
    if definite_incompatible:
        return "incompatible"
    if conversions:
        return "conversion"
    if accepted:
        return "compatible"
    return "unknown"


def _certified_result(label, card) -> bool:
    certified_tokens = card.get("certified_quants", [])
    if not isinstance(certified_tokens, list):
        return False
    return token_in_tokens(label, certified_tokens)


def quant_advisory(
    card: dict,
    profiles: dict[str, dict],
    quant_label=None,
    observed_types=None,
    *,
    observed_tensors=None,
) -> dict:
    """Return quant compatibility and load-time conversion-cost advisories."""
    if not isinstance(card, dict):
        raise ValueError("quant_advisory requires a card object")
    profile = profiles.get(card.get("quant_profile"))
    if profile is None:
        raise ValueError(f"unknown quant profile {card.get('quant_profile')!r}")
    observed = _normalized_observed_types(observed_types)
    has_inventory = observed_types is not None
    role_observed = _role_observed_types(observed_tensors)
    normalized_label = normalize_quant_token(quant_label) if quant_label else None
    status = profile.get("status", "documented")
    conversions, warnings = _collect_conversions(
        profile, normalized_label, observed, has_inventory, role_observed
    )
    definite_incompatible = False
    constraints = profile.get("constraints", [])
    if isinstance(constraints, list):
        for constraint in constraints:
            if not isinstance(constraint, dict):
                continue
            if _constraint_hit(constraint, normalized_label, observed, has_inventory):
                warnings.append(
                    f"{constraint.get('kind')} constraint ({constraint.get('value')}): "
                    f"{constraint.get('note')}"
                )
            if _constraint_violated_by_tensors(constraint, observed_tensors):
                definite_incompatible = True
    accepted = None
    certified = None
    if normalized_label:
        accepted_tokens = profile_accepted_tokens(profile)
        if status == "documented" and accepted_tokens:
            accepted = token_in_tokens(normalized_label, accepted_tokens)
        certified = _certified_result(normalized_label, card)
        if status == "documented" and accepted is False:
            warnings.append(
                f"quant token {quant_label!r} is not in profile "
                f"{profile['id']!r} accepted formats"
            )
    advisory_status = _advisory_status(
        status, definite_incompatible, conversions, accepted
    )
    notes = profile.get("notes", [])
    profile_notes = list(notes) if isinstance(notes, list) else []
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
        "profile_notes": profile_notes,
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
        except (ValueError, OSError):
            continue
        recipe_id = data.get("id")
        if isinstance(recipe_id, str):
            recipes[recipe_id] = data
    return recipes


def _recipe_source_objects(recipe: dict):
    artifacts = recipe.get("artifacts", [])
    if isinstance(artifacts, list):
        for artifact in artifacts:
            if isinstance(artifact, dict):
                yield artifact
    overlays = recipe.get("overlays") or []
    if isinstance(overlays, list):
        for overlay in overlays:
            if isinstance(overlay, dict):
                yield overlay
    for key in ("drafter", "vision"):
        comp = recipe.get(key)
        if isinstance(comp, dict):
            yield comp


def recipe_sources(recipe: dict) -> list[str]:
    sources = []
    for item in _recipe_source_objects(recipe):
        if isinstance(item.get("source"), str):
            sources.append(item["source"])
    seen = set()
    unique = []
    for source in sources:
        if source not in seen:
            seen.add(source)
            unique.append(source)
    return unique


def recipe_source_digests(recipe: dict) -> dict[str, str]:
    digests: dict[str, str] = {}
    for item in _recipe_source_objects(recipe):
        source = item.get("source")
        digest = item.get("sha256")
        if isinstance(source, str) and isinstance(digest, str) and digest:
            digests[source] = digest
    return digests


def load_json(path: pathlib.Path):
    path = _resolve_path(path, "JSON file")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"cannot read JSON file {path}: {exc}") from exc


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

def _check_enum_list(value, allowed, message: str, duplicate_message: str, errors, *, nonempty=False) -> None:
    if (
        not isinstance(value, list)
        or (nonempty and not value)
        or any(not isinstance(item, str) or item not in allowed for item in value)
    ):
        errors.append(message)
        return
    if len(set(value)) != len(value):
        errors.append(duplicate_message)


def _validate_card_identity(card: dict, label: str, errors: list[str]) -> None:
    _check_allowed_keys(errors, label, card, CARD_REQUIRED_KEYS | CARD_OPTIONAL_KEYS)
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
    if not isinstance(card.get("task"), str) or card["task"] not in TASKS:
        errors.append(f"{label}.task must be one of {sorted(TASKS)}")
    if not isinstance(card.get("format"), str) or card["format"] not in CARD_FORMATS:
        errors.append(f"{label}.format must be one of {sorted(CARD_FORMATS)}")
    default_subdir = card.get("default_subdir")
    if not isinstance(default_subdir, str) or SLUG_RE.fullmatch(default_subdir) is None:
        errors.append(f"{label}.default_subdir must be a slug")


def _validate_filename_patterns(label: str, patterns, errors: list[str]) -> None:
    for pattern in patterns:
        if isinstance(pattern, str) and pattern and any(
            ch in pattern for ch in "?[]{}"
        ):
            errors.append(
                f"{label}.match.filename_patterns only supports '*' wildcards: {pattern!r}"
            )


def _validate_card_match(card: dict, label: str, errors: list[str]) -> None:
    match = card.get("match")
    if not isinstance(match, dict):
        errors.append(f"{label}.match must be an object")
        return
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
            _validate_filename_patterns(label, value, errors)
    if not any(isinstance(match.get(key), list) and match.get(key) for key in MATCH_KEYS):
        errors.append(f"{label}.match must declare at least one match rule")


def _validate_card_huggingface(card: dict, label: str, errors: list[str]) -> None:
    hf = card.get("huggingface")
    if not isinstance(hf, dict):
        errors.append(f"{label}.huggingface must be an object")
        return
    _check_allowed_keys(errors, f"{label}.huggingface", hf, HUGGINGFACE_KEYS)
    repo = hf.get("repo")
    if not isinstance(repo, str) or not repo or "/" not in repo:
        errors.append(f"{label}.huggingface.repo must be 'owner/name'")
    _check_string_list(
        errors, f"{label}.huggingface.repos", hf.get("repos"), allow_empty=False
    )
    if isinstance(repo, str) and isinstance(hf.get("repos"), list):
        if repo not in hf["repos"]:
            errors.append(f"{label}.huggingface.repo must be included in .repos")
    url = hf.get("url")
    if "url" in hf and (
        not isinstance(url, str) or not url.startswith("https://huggingface.co/")
    ):
        errors.append(f"{label}.huggingface.url must be a Hugging Face URL")


def _validate_card_quant_formats(card: dict, label: str, errors: list[str]) -> None:
    qf = card.get("quant_formats")
    if not isinstance(qf, dict):
        errors.append(f"{label}.quant_formats must be an object")
        return
    _check_allowed_keys(errors, f"{label}.quant_formats", qf, QUANT_FORMATS_KEYS)
    if set(qf) != QUANT_FORMATS_KEYS:
        errors.append(f"{label}.quant_formats must contain {sorted(QUANT_FORMATS_KEYS)}")
    _check_string_list(
        errors, f"{label}.quant_formats.dense_attention", qf.get("dense_attention")
    )
    _check_string_list(
        errors, f"{label}.quant_formats.routed_experts", qf.get("routed_experts")
    )
    recommended = qf.get("recommended")
    if recommended is not None and (not isinstance(recommended, str) or not recommended):
        errors.append(f"{label}.quant_formats.recommended must be a string or null")


def _validate_card_backends(card: dict, label: str, errors: list[str]) -> None:
    backends = card.get("backends")
    _check_enum_list(
        backends,
        BACKENDS,
        f"{label}.backends must be a non-empty list from {sorted(BACKENDS)}",
        f"{label}.backends contains duplicates",
        errors,
        nonempty=True,
    )
    recommended = card.get("recommended_backend")
    if not isinstance(recommended, str) or recommended not in BACKENDS:
        errors.append(f"{label}.recommended_backend must be in {sorted(BACKENDS)}")
    elif isinstance(backends, list) and recommended not in backends:
        errors.append(f"{label}.recommended_backend must be listed in .backends")
    _check_string_list(errors, f"{label}.npu_quants", card.get("npu_quants"))
    if "recommended_npu_quant" in card:
        npu_quant = card["recommended_npu_quant"]
        if not isinstance(npu_quant, str) or not npu_quant:
            errors.append(f"{label}.recommended_npu_quant must be a non-empty string")
        elif (
            isinstance(card.get("npu_quants"), list)
            and npu_quant not in card["npu_quants"]
        ):
            errors.append(f"{label}.recommended_npu_quant must be listed in .npu_quants")
    if "npu_spec" in card and not isinstance(card["npu_spec"], dict):
        errors.append(f"{label}.npu_spec must be an object")


def _validate_card_modes(card: dict, label: str, errors: list[str]) -> None:
    _check_enum_list(
        card.get("speculative"),
        SPECULATIVE_KINDS,
        f"{label}.speculative must list values from {sorted(SPECULATIVE_KINDS)}",
        f"{label}.speculative contains duplicates",
        errors,
    )
    _check_enum_list(
        card.get("kv_cache"),
        KV_MODES,
        f"{label}.kv_cache must list values from {sorted(KV_MODES)}",
        f"{label}.kv_cache contains duplicates",
        errors,
    )


def _validate_companion_obj(
    label: str, name: str, value: dict, keys, required_keys, errors: list[str]
) -> None:
    _check_allowed_keys(errors, f"{label}.{name}", value, keys)
    for key in required_keys:
        if not isinstance(value.get(key), str) or not value[key]:
            errors.append(f"{label}.{name}.{key} must be a non-empty string")
    if "bytes" in value and (not _is_int(value["bytes"]) or value["bytes"] < 1):
        errors.append(f"{label}.{name}.bytes must be a positive integer")
    if "sha256" in value and not _valid_sha(value["sha256"]):
        errors.append(f"{label}.{name}.sha256 must be a lowercase 64-hex digest")


def _validate_card_companions(card: dict, label: str, errors: list[str]) -> None:
    companions = (
        ("mmproj", MMPROJ_KEYS, ("file",)),
        ("draft", DRAFT_KEYS, ("file", "kind")),
    )
    for name, keys, required_keys in companions:
        value = card.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, dict):
            _validate_companion_obj(label, name, value, keys, required_keys, errors)
        else:
            errors.append(f"{label}.{name} must be a boolean or object")


def _validate_card_quant_profile(
    card: dict, label: str, profiles: dict[str, dict], errors: list[str]
) -> None:
    profile_id = card.get("quant_profile")
    if not isinstance(profile_id, str) or profile_id not in profiles:
        errors.append(f"{label}.quant_profile references unknown profile {profile_id!r}")
        return
    profile = profiles[profile_id]
    certified = card.get("certified_quants")
    if (
        not isinstance(profile, dict)
        or profile.get("status") != "documented"
        or not isinstance(certified, list)
        or not certified
    ):
        return
    accepted = profile_accepted_tokens(profile)
    if not accepted:
        return
    for quant in certified:
        if isinstance(quant, str) and not token_in_tokens(quant, accepted):
            errors.append(
                f"{label}.certified_quants token {quant!r} is not accepted by quant_profile {profile_id!r}"
            )


def _validate_card_provenance(card: dict, label: str, errors: list[str]) -> None:
    provenance = card.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{label}.provenance must be an object")
        return
    _check_allowed_keys(errors, f"{label}.provenance", provenance, CARD_PROVENANCE_KEYS)
    for key in ("source", "license"):
        if not isinstance(provenance.get(key), str) or not provenance[key]:
            errors.append(f"{label}.provenance.{key} must be a non-empty string")
    source_text = provenance.get("source", "")
    if isinstance(source_text, str) and "mbufo" in source_text.lower():
        if not _valid_commit(provenance.get("source_commit")):
            errors.append(f"{label}.provenance.source_commit must be a 40-hex commit")
    elif "source_commit" in provenance and not _valid_commit(
        provenance.get("source_commit")
    ):
        errors.append(
            f"{label}.provenance.source_commit must be a 40-hex commit when present"
        )
    _check_string_list(
        errors, f"{label}.provenance.adaptations", provenance.get("adaptations")
    )


def _validate_evidence(evidence, label: str, errors: list[str]) -> None:
    if not isinstance(evidence, dict):
        errors.append(f"{label}.evidence must be an object")
        return
    _check_allowed_keys(errors, f"{label}.evidence", evidence, EVIDENCE_KEYS)
    status = evidence.get("status")
    if not isinstance(status, str) or status not in EVIDENCE_STATUSES:
        errors.append(f"{label}.evidence.status must be one of {sorted(EVIDENCE_STATUSES)}")
    if "measured_on" in evidence and not _valid_date(evidence["measured_on"]):
        errors.append(f"{label}.evidence.measured_on must be YYYY-MM-DD")
    if status == "measured" and "measured_on" not in evidence:
        errors.append(f"{label}.evidence.measured_on is required when status is measured")
    _check_string_list(errors, f"{label}.evidence.docs", evidence.get("docs", []))
    if "notes" in evidence and not isinstance(evidence["notes"], str):
        errors.append(f"{label}.evidence.notes must be a string")


def _validate_license(license_obj, label: str, errors: list[str]) -> None:
    if license_obj is None:
        return
    if not isinstance(license_obj, dict):
        errors.append(f"{label}.license must be an object")
        return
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
    if "license_sha256" in license_obj and not _valid_sha(
        license_obj["license_sha256"]
    ):
        errors.append(f"{label}.license.license_sha256 must be 64 lowercase hex")


def _validate_card_optional_fields(card: dict, label: str, errors: list[str]) -> None:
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


def validate_card(card: dict, label: str, profiles: dict[str, dict]) -> list[str]:
    errors: list[str] = []
    if not isinstance(card, dict):
        return [f"{label} must be an object"]
    _validate_card_identity(card, label, errors)
    _validate_card_match(card, label, errors)
    _validate_card_huggingface(card, label, errors)
    _validate_card_quant_formats(card, label, errors)
    _check_string_list(errors, f"{label}.certified_quants", card.get("certified_quants"))
    _validate_card_backends(card, label, errors)
    _validate_card_modes(card, label, errors)
    _validate_card_companions(card, label, errors)
    if not isinstance(card.get("status"), str) or card["status"] not in CARD_STATUSES:
        errors.append(f"{label}.status must be one of {sorted(CARD_STATUSES)}")
    _check_string_list(errors, f"{label}.recipe_ids", card.get("recipe_ids"))
    _validate_card_quant_profile(card, label, profiles, errors)
    _validate_card_provenance(card, label, errors)
    _validate_evidence(card.get("evidence"), label, errors)
    _validate_license(card.get("license"), label, errors)
    _validate_card_optional_fields(card, label, errors)
    return errors


def _validate_format_entry(index: int, fmt, format_names: set, format_ggml: set, errors: list[str]) -> None:
    label = f"formats[{index}]"
    if not isinstance(fmt, dict):
        errors.append(f"{label} must be an object")
        return
    expected = {"name", "ggml_type", "block_elements", "block_bytes", "bpw", "category"}
    if set(fmt) != expected:
        errors.append(f"{label} must contain exactly {sorted(expected)}")
    name = fmt.get("name")
    if not isinstance(name, str) or not name:
        errors.append(f"{label}.name must be a non-empty string")
    elif name in format_names:
        errors.append(f"{label} duplicates format {name!r}")
    else:
        format_names.add(name)
    ggml_type = fmt.get("ggml_type")
    if not _is_int(ggml_type) or ggml_type < 0:
        errors.append(f"{label}.ggml_type must be a non-negative integer")
    elif ggml_type in format_ggml:
        errors.append(f"{label} duplicates ggml_type {ggml_type}")
    else:
        format_ggml.add(ggml_type)
    elements = fmt.get("block_elements")
    block_bytes = fmt.get("block_bytes")
    elements_ok = _is_int(elements) and elements >= 1
    bytes_ok = _is_int(block_bytes) and block_bytes >= 1
    if not elements_ok:
        errors.append(f"{label}.block_elements must be positive int")
    if not bytes_ok:
        errors.append(f"{label}.block_bytes must be positive int")
    bpw = fmt.get("bpw")
    if not isinstance(bpw, (int, float)) or isinstance(bpw, bool) or bpw <= 0:
        errors.append(f"{label}.bpw must be positive number")
    elif elements_ok and bytes_ok:
        expected_bpw = round(block_bytes * 8 / elements, 6)
        if abs(round(bpw, 6) - expected_bpw) > 0.000001:
            errors.append(
                f"{label}.bpw {bpw} does not match block geometry ({expected_bpw})"
            )
    category = fmt.get("category")
    if not isinstance(category, str) or category not in {
        "float",
        "integer",
        "legacy_quant",
        "k_quant",
        "i_quant",
        "microscaling",
        "rocm_fp",
        "ternary",
    }:
        errors.append(f"{label}.category is not a recognized kind")


def _validate_conversion(clabel: str, conversion, errors: list[str]) -> None:
    if not isinstance(conversion, dict):
        errors.append(f"{clabel} must be an object")
        return
    _check_allowed_keys(errors, clabel, conversion, CONVERSION_REQUIRED_KEYS)
    missing = sorted(CONVERSION_REQUIRED_KEYS - set(conversion))
    if missing:
        errors.append(f"{clabel} missing required key(s): {', '.join(missing)}")
    if not isinstance(conversion.get("from"), str) or not conversion["from"]:
        errors.append(f"{clabel}.from must be non-empty string")
    to_value = conversion.get("to")
    if to_value is not None and (not isinstance(to_value, str) or not to_value):
        errors.append(f"{clabel}.to must be string or null")
    scope = conversion.get("scope")
    if not isinstance(scope, str) or scope not in {"dense", "experts"}:
        errors.append(f"{clabel}.scope must be dense or experts")
    trigger = conversion.get("trigger")
    if not isinstance(trigger, str) or trigger not in {"load", "upload"}:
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


def _validate_profile_section(label: str, role: str, section, errors: list[str]) -> None:
    if not isinstance(section, dict):
        errors.append(f"{label}.{role} must be an object")
        return
    _check_allowed_keys(errors, f"{label}.{role}", section, PROFILE_ROLE_KEYS)
    _check_string_list(errors, f"{label}.{role}.native", section.get("native", []))
    if "note" in section and not isinstance(section["note"], str):
        errors.append(f"{label}.{role}.note must be a string")
    converted = section.get("converted", [])
    if not isinstance(converted, list):
        errors.append(f"{label}.{role}.converted must be a list")
        return
    for cidx, conversion in enumerate(converted):
        _validate_conversion(f"{label}.{role}.converted[{cidx}]", conversion, errors)


def _validate_constraint(clabel: str, constraint, errors: list[str]) -> None:
    if not isinstance(constraint, dict):
        errors.append(f"{clabel} must be an object")
        return
    _check_allowed_keys(errors, clabel, constraint, CONSTRAINT_REQUIRED_KEYS)
    missing = sorted(CONSTRAINT_REQUIRED_KEYS - set(constraint))
    if missing:
        errors.append(f"{clabel} missing required key(s): {', '.join(missing)}")
    if not isinstance(constraint.get("kind"), str) or not constraint["kind"]:
        errors.append(f"{clabel}.kind must be non-empty string")
    _check_string_list(errors, f"{clabel}.applies_to", constraint.get("applies_to", []))
    value = constraint.get("value")
    if value is not None and not _is_int(value):
        errors.append(f"{clabel}.value must be integer or null")
    if not isinstance(constraint.get("note"), str) or not constraint["note"]:
        errors.append(f"{clabel}.note must be non-empty string")


def _validate_profile_entry(index: int, profile, profile_ids: set, errors: list[str]) -> None:
    label = f"profiles[{index}]"
    if not isinstance(profile, dict):
        errors.append(f"{label} must be an object")
        return
    _check_allowed_keys(errors, label, profile, PROFILE_REQUIRED_KEYS)
    missing = sorted(PROFILE_REQUIRED_KEYS - set(profile))
    if missing:
        errors.append(f"{label} missing required key(s): {', '.join(missing)}")
    pid = profile.get("id")
    if not isinstance(pid, str) or SLUG_RE.fullmatch(pid) is None:
        errors.append(f"{label}.id must be a slug")
    elif pid in profile_ids:
        errors.append(f"{label} duplicates profile id {pid!r}")
    else:
        profile_ids.add(pid)
    if not isinstance(profile.get("name"), str) or not profile["name"]:
        errors.append(f"{label}.name must be non-empty string")
    status = profile.get("status")
    if not isinstance(status, str) or status not in {"documented", "unprofiled"}:
        errors.append(f"{label}.status must be 'documented' or 'unprofiled'")
    if not isinstance(profile.get("source_note"), str):
        errors.append(f"{label}.source_note must be a string")
    for role in ("dense", "experts"):
        _validate_profile_section(label, role, profile.get(role), errors)
    constraints = profile.get("constraints")
    if not isinstance(constraints, list):
        errors.append(f"{label}.constraints must be a list")
    else:
        for cidx, constraint in enumerate(constraints):
            _validate_constraint(f"{label}.constraints[{cidx}]", constraint, errors)
    _check_string_list(errors, f"{label}.notes", profile.get("notes"))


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
    if not isinstance(formats, list) or not formats:
        errors.append("quant-profiles.formats must be a non-empty list")
    else:
        format_names: set = set()
        format_ggml: set = set()
        for index, fmt in enumerate(formats):
            _validate_format_entry(index, fmt, format_names, format_ggml, errors)
    profiles = doc.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        errors.append("quant-profiles.profiles must be a non-empty list")
    else:
        profile_ids: set = set()
        for index, profile in enumerate(profiles):
            _validate_profile_entry(index, profile, profile_ids, errors)
    return errors


def _valid_manifest_path(path) -> bool:
    return (
        isinstance(path, str)
        and bool(path)
        and not path.startswith("/")
        and "\\" not in path
        and not any(part in ("", ".", "..") for part in path.split("/"))
    )


def _validate_manifest_header(
    manifest: dict,
    label: str,
    errors: list[str],
    expected_repository,
    expected_revision,
) -> None:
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


def _validate_manifest_license(manifest: dict, label: str, errors: list[str]) -> None:
    license_obj = manifest.get("license")
    if not isinstance(license_obj, dict):
        errors.append(f"{label}.license must be an object")
        return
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
        errors.append(
            f"{label}.license.requires_acceptance must be boolean or 'unknown'"
        )


def _validate_manifest_file_entry(
    flabel: str, entry, seen_paths: set, errors: list[str]
) -> int:
    if not isinstance(entry, dict):
        errors.append(f"{flabel} must be an object")
        return 0
    _check_allowed_keys(
        errors,
        flabel,
        entry,
        MANIFEST_FILE_REQUIRED_KEYS | MANIFEST_FILE_OPTIONAL_KEYS,
    )
    missing = sorted(MANIFEST_FILE_REQUIRED_KEYS - set(entry))
    if missing:
        errors.append(f"{flabel} missing required key(s): {', '.join(missing)}")
    path = entry.get("path")
    if not _valid_manifest_path(path):
        errors.append(f"{flabel}.path must be a safe relative POSIX path")
    elif path in seen_paths:
        errors.append(f"{flabel}.path duplicates {path!r}")
    seen_paths.add(path if isinstance(path, str) else "")
    size = entry.get("size")
    if not _is_int(size) or size < 0:
        errors.append(f"{flabel}.size must be a non-negative integer")
        size_value = 0
    else:
        size_value = size
    if not _valid_sha(entry.get("sha256")):
        errors.append(f"{flabel}.sha256 must be 64 lowercase hex")
    if "lfs" in entry and not isinstance(entry["lfs"], bool):
        errors.append(f"{flabel}.lfs must be boolean")
    if "upstream_blob" in entry and not isinstance(entry["upstream_blob"], str):
        errors.append(f"{flabel}.upstream_blob must be a string")
    if isinstance(path, str):
        suffix = pathlib.PurePosixPath(path).suffix.lower()
        if suffix in {".bin", ".pt", ".pth", ".ckpt"}:
            errors.append(
                f"{flabel}.path is a pickle/checkpoint payload: {path}"
            )
    return size_value


def _validate_manifest_license_binding(
    license_obj, files, label: str, errors: list[str]
) -> None:
    if not isinstance(license_obj, dict) or not isinstance(license_obj.get("sha256"), str):
        return
    license_file = license_obj.get("file")
    if not isinstance(license_file, str) or not license_file:
        errors.append(f"{label}.license.file is required when license.sha256 is set")
        return
    matches = [
        e for e in files if isinstance(e, dict) and e.get("path") == license_file
    ]
    if not matches:
        errors.append(f"{label}.license.file {license_file!r} is not in files")
    elif matches[0].get("sha256") != license_obj["sha256"]:
        errors.append(f"{label}.license.sha256 does not match license file entry")


def _validate_manifest_files(manifest: dict, label: str, errors: list[str]) -> None:
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        errors.append(f"{label}.files must be a non-empty list")
        return
    seen_paths: set = set()
    total_bytes = 0
    for index, entry in enumerate(files):
        total_bytes += _validate_manifest_file_entry(
            f"{label}.files[{index}]", entry, seen_paths, errors
        )
    if len(files) != manifest.get("file_count"):
        errors.append(f"{label}.file_count does not match len(files)")
    if total_bytes != manifest.get("total_file_bytes"):
        errors.append(f"{label}.total_file_bytes does not match sum(files[].size)")
    _validate_manifest_license_binding(
        manifest.get("license"), files, label, errors
    )


def _validate_manifest_counts(manifest: dict, label: str, errors: list[str]) -> None:
    file_count = manifest.get("file_count")
    if not _is_int(file_count):
        errors.append(f"{label}.file_count must be an integer")
    total = manifest.get("total_file_bytes")
    if not _is_int(total) or total < 0:
        errors.append(f"{label}.total_file_bytes must be a non-negative integer")
    _check_string_list(errors, f"{label}.unsupported", manifest.get("unsupported"))
    if "notes" in manifest and not isinstance(manifest["notes"], str):
        errors.append(f"{label}.notes must be a string")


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
    _validate_manifest_header(
        manifest, label, errors, expected_repository, expected_revision
    )
    _validate_manifest_license(manifest, label, errors)
    _validate_manifest_files(manifest, label, errors)
    _validate_manifest_counts(manifest, label, errors)
    return errors


def _collect_profiles(profiles_doc, errors: list[str]) -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    if not isinstance(profiles_doc, dict):
        errors.append("catalog/quant-profiles.json must be an object")
        return profiles
    errors.extend(validate_profiles_doc(profiles_doc))
    profiles_list = profiles_doc.get("profiles", [])
    if isinstance(profiles_list, list):
        for profile in profiles_list:
            if isinstance(profile, dict) and isinstance(profile.get("id"), str):
                profiles[profile["id"]] = profile
    return profiles


def _validate_card_duplicates(cards_value: list, errors: list[str]) -> None:
    seen_ids = {}
    subdirs = {}
    for index, card in enumerate(cards_value):
        label = f"cards[{index}]"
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


def _validate_duplicate_warnings(cards: list[dict], warnings: list[str]) -> None:
    repo_owners: dict[str, str] = {}
    pattern_owners: dict[str, str] = {}
    for card in cards:
        hf = card.get("huggingface") if isinstance(card.get("huggingface"), dict) else {}
        repos = hf.get("repos") if isinstance(hf.get("repos"), list) else []
        for repo in repos:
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
        patterns = match.get("filename_patterns")
        patterns = patterns if isinstance(patterns, list) else []
        for pattern in patterns:
            if not isinstance(pattern, str):
                continue
            key = pattern.lower()
            if key in pattern_owners and pattern_owners[key] != card.get("id"):
                warnings.append(
                    f"card {card.get('id')} and {pattern_owners[key]} share filename pattern {pattern}"
                )
            else:
                pattern_owners[key] = card.get("id")


def _validate_card_counts(cards_doc: dict, card_count: int, errors: list[str]) -> None:
    counts = cards_doc.get("counts")
    if isinstance(counts, dict):
        if counts.get("cards") != card_count:
            errors.append(
                f"model-cards.counts.cards {counts.get('cards')} != {card_count} cards"
            )
    elif cards_doc.get("counts") is not None:
        errors.append("model-cards.counts must be an object")


def _validate_cards_doc(
    cards_doc, profiles: dict[str, dict], errors: list[str], warnings: list[str]
) -> list[dict]:
    if not isinstance(cards_doc, dict):
        errors.append("catalog/model-cards.json must be an object")
        return []
    _check_allowed_keys(
        errors,
        "model-cards",
        cards_doc,
        {"schema", "source", "counts", "cards"},
    )
    if cards_doc.get("schema") != CARD_CATALOG_SCHEMA:
        errors.append(f"model-cards.schema must be {CARD_CATALOG_SCHEMA!r}")
    cards_value = cards_doc.get("cards")
    cards: list[dict] = []
    if not isinstance(cards_value, list) or not cards_value:
        errors.append("model-cards.cards must be a non-empty list")
    else:
        cards = [card for card in cards_value if isinstance(card, dict)]
        for index, card in enumerate(cards_value):
            errors.extend(validate_card(card, f"cards[{index}]", profiles))
        _validate_card_duplicates(cards_value, errors)
        _validate_duplicate_warnings(cards, warnings)
    _validate_card_counts(cards_doc, len(cards), errors)
    return cards


def _validate_recipe_links(
    cards: list[dict], recipes: dict[str, dict], errors: list[str], warnings: list[str]
) -> tuple[dict, dict]:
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
            if not isinstance(recipe_task, str) or recipe_task not in RECIPE_TASKS:
                errors.append(f"recipe {recipe_id} has unknown task {recipe_task!r}")
            card_task = card.get("task")
            allowed_tasks = (
                TASK_TO_RECIPE.get(card_task, set())
                if isinstance(card_task, str)
                else set()
            )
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
    return card_by_id, recipe_card


def _is_local_uri(uri) -> bool:
    return isinstance(uri, str) and uri.startswith("local://")


def _safe_relative_path(path) -> bool:
    return (
        isinstance(path, str)
        and bool(path)
        and not path.startswith("/")
        and "\\" not in path
        and ".." not in path.split("/")
    )


def _parse_hf_uri(uri) -> tuple[str | None, str | None, bool]:
    if not isinstance(uri, str) or not uri.startswith("hf://"):
        return None, None, False
    remainder = uri[len("hf://"):]
    parts = remainder.split("/")
    if len(parts) < 2 or any(not part for part in parts):
        return None, None, False
    repo = f"{parts[0]}/{parts[1]}"
    path = "/".join(parts[2:]) if len(parts) > 2 else None
    if path is not None and not _safe_relative_path(path):
        return repo, path, False
    return repo, path, True


def _validate_bound_digest(
    slabel: str, source: dict, uri, recipe_digests: dict, errors: list[str]
) -> None:
    if not isinstance(uri, str):
        return
    bound = source.get("bound_artifact_sha256")
    recipe_sha = recipe_digests.get(uri)
    if recipe_sha is not None:
        if bound is None:
            errors.append(
                f"{slabel}.bound_artifact_sha256 must bind recipe digest for {uri}"
            )
        elif _valid_sha(bound) and bound != recipe_sha:
            errors.append(
                f"{slabel}.bound_artifact_sha256 does not match recipe digest for {uri}"
            )
    elif bound is not None:
        errors.append(
            f"{slabel}.bound_artifact_sha256 has no matching recipe digest for {uri}"
        )


def _validate_optional_hashes(source: dict, slabel: str, errors: list[str]) -> None:
    sha_desc = "64 lowercase hex"
    checks = (
        ("observed_revision", _valid_commit, "a 40-hex commit"),
        ("remote_lfs_sha256", _valid_sha, sha_desc),
        ("license_file_sha256", _valid_sha, sha_desc),
        ("bound_artifact_sha256", _valid_sha, sha_desc),
    )
    for key, validator, description in checks:
        if key in source and source[key] is not None and not validator(source[key]):
            errors.append(f"{slabel}.{key} must be {description} or null")


def _validate_hf_manifest_reference(
    slabel: str, source: dict, repo, manifests: dict, errors: list[str]
) -> None:
    manifest_path = source.get("manifest")
    if manifest_path is not None:
        if not isinstance(manifest_path, str) or manifest_path not in manifests:
            errors.append(
                f"{slabel}.manifest references missing file {manifest_path!r}"
            )
        else:
            manifest = manifests[manifest_path]
            if isinstance(manifest, dict) and manifest.get("repository") != repo:
                errors.append(
                    f"{slabel}.manifest repository {manifest.get('repository')!r} does not match {repo!r}"
                )
            if (
                isinstance(manifest, dict)
                and source.get("observed_revision") is not None
                and manifest.get("revision") != source["observed_revision"]
            ):
                errors.append(
                    f"{slabel}.observed_revision {source['observed_revision']!r} does not match manifest revision {manifest.get('revision')!r}"
                )
        if not _valid_sha(source.get("manifest_sha256")):
            errors.append(f"{slabel}.manifest_sha256 must be 64 lowercase hex")
    access_error = source.get("access_error")
    if (
        manifest_path is None
        and not access_error
    ):
        errors.append(
            f"{slabel}: repo-level multi-file source needs a manifest or an explicit access_error"
        )
    if access_error is not None and not isinstance(access_error, str):
        errors.append(f"{slabel}.access_error must be a string")


def _validate_hf_source(
    slabel: str, source: dict, manifests: dict, errors: list[str]
) -> None:
    uri_repo, uri_path, uri_valid = _parse_hf_uri(source.get("uri"))
    repo = source.get("repo")
    path = source.get("path")
    if not uri_valid:
        errors.append(f"{slabel}.uri must be hf://owner/name[/path]")
    else:
        if repo != uri_repo:
            errors.append(
                f"{slabel}.repo {repo!r} does not match uri repo {uri_repo!r}"
            )
        if path != uri_path:
            errors.append(
                f"{slabel}.path {path!r} does not match uri path {uri_path!r}"
            )
    if not isinstance(repo, str) or repo.count("/") != 1:
        errors.append(f"{slabel}.repo must be 'owner/name' for hf sources")
    if path is not None and not _safe_relative_path(path):
        errors.append(f"{slabel}.path must be a safe relative path or null")
    _validate_optional_hashes(source, slabel, errors)
    requires_manifest = uri_path is None if uri_valid else path is None
    if requires_manifest:
        _validate_hf_manifest_reference(slabel, source, repo, manifests, errors)


def _validate_provenance_source(
    slabel: str,
    source,
    manifests: dict,
    recipe_digests: dict,
    seen_uris: set,
    covered: set,
    errors: list[str],
) -> None:
    if not isinstance(source, dict):
        errors.append(f"{slabel} must be an object")
        return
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
    if not isinstance(kind, str) or kind not in {"hf", "local", "generated"}:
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
        _validate_hf_source(slabel, source, manifests, errors)
    elif kind == "local" and not _is_local_uri(uri):
        errors.append(f"{slabel}.uri must start with local://")
    elif kind == "generated" and not _is_local_uri(uri):
        errors.append(f"{slabel}.uri must start with local:// for generated artifacts")
    _validate_bound_digest(slabel, source, uri, recipe_digests, errors)


def _validate_provenance_entry(
    index: int,
    entry,
    recipes: dict,
    card_by_id: dict,
    recipe_card: dict,
    manifests: dict,
    errors: list[str],
    warnings: list[str],
) -> tuple[str | None, dict | None]:
    label = f"provenance.recipes[{index}]"
    if not isinstance(entry, dict):
        errors.append(f"{label} must be an object")
        return None, None
    _check_allowed_keys(errors, label, entry, PROVENANCE_REQUIRED_KEYS)
    missing = sorted(PROVENANCE_REQUIRED_KEYS - set(entry))
    if missing:
        errors.append(f"{label} missing required key(s): {', '.join(missing)}")
    recipe_id = entry.get("id")
    if not isinstance(recipe_id, str) or recipe_id not in recipes:
        errors.append(f"{label}.id references unknown recipe {recipe_id!r}")
        return None, None
    card_id = entry.get("card")
    if not isinstance(card_id, str) or card_id not in card_by_id:
        errors.append(f"{label}.card references unknown card {card_id!r}")
    elif recipe_card.get(recipe_id) != card_id:
        errors.append(
            f"{label}.card {card_id!r} does not match linked card {recipe_card.get(recipe_id)!r}"
        )
    sources = entry.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append(f"{label}.sources must be a non-empty list")
        return recipe_id, entry
    seen_uris = set()
    covered = set()
    recipe_digests = recipe_source_digests(recipes[recipe_id])
    for sidx, source in enumerate(sources):
        _validate_provenance_source(
            f"{label}.sources[{sidx}]",
            source,
            manifests,
            recipe_digests,
            seen_uris,
            covered,
            errors,
        )
    expected_sources = set(recipe_sources(recipes[recipe_id]))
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
    return recipe_id, entry


def _validate_provenance_doc(
    provenance_doc,
    recipes: dict,
    card_by_id: dict,
    recipe_card: dict,
    manifests: dict,
    errors: list[str],
    warnings: list[str],
) -> dict:
    provenance_recipes: dict[str, dict] = {}
    if not isinstance(provenance_doc, dict):
        errors.append("catalog/recipe-provenance.json must be an object")
        return provenance_recipes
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
    for index, entry in enumerate(entries):
        recipe_id, valid_entry = _validate_provenance_entry(
            index,
            entry,
            recipes,
            card_by_id,
            recipe_card,
            manifests,
            errors,
            warnings,
        )
        if recipe_id is None:
            continue
        if recipe_id in provenance_recipes:
            errors.append(
                f"provenance.recipes[{index}].id duplicates provenance for {recipe_id!r}"
            )
        provenance_recipes[recipe_id] = valid_entry
    for recipe_id in sorted(recipes):
        if recipe_id not in provenance_recipes:
            errors.append(f"recipe {recipe_id!r} has no provenance entry")
    return provenance_recipes


def _manifest_sources(provenance_recipes: dict):
    for entry in provenance_recipes.values():
        sources = entry.get("sources") if isinstance(entry, dict) else None
        if not isinstance(sources, list):
            continue
        for source in sources:
            if isinstance(source, dict):
                yield source


def _validate_manifest_set(
    manifests: dict,
    provenance_recipes: dict,
    errors: list[str],
    warnings: list[str],
) -> None:
    referenced_manifests = set()
    for source in _manifest_sources(provenance_recipes):
        manifest_path = source.get("manifest")
        if isinstance(manifest_path, str):
            referenced_manifests.add(manifest_path)
    for manifest_path, manifest in sorted(manifests.items()):
        manifest_errors = validate_manifest(manifest, manifest_path)
        if manifest_path not in referenced_manifests:
            warnings.append(f"manifest {manifest_path} is not referenced by provenance")
        errors.extend(manifest_errors)
    for source in _manifest_sources(provenance_recipes):
        manifest_path = source.get("manifest")
        if (
            isinstance(manifest_path, str)
            and manifest_path in manifests
            and _valid_sha(source.get("manifest_sha256"))
        ):
            digest = canonical_manifest_sha256(manifests[manifest_path])
            if digest != source["manifest_sha256"]:
                errors.append(
                    f"provenance source {source.get('uri')!r} manifest_sha256 does not match {manifest_path}"
                )


def _build_summary(
    cards: list[dict],
    recipes: dict,
    profiles: dict,
    profiles_doc,
    provenance_recipes: dict,
    manifests: dict,
) -> dict:
    formats_count = 0
    if isinstance(profiles_doc, dict):
        formats = profiles_doc.get("formats")
        if isinstance(formats, list):
            formats_count = len(formats)
    source_count = 0
    for entry in provenance_recipes.values():
        sources = entry.get("sources") if isinstance(entry, dict) else None
        if isinstance(sources, list):
            source_count += len(sources)
    return {
        "cards": len(cards),
        "recipes": len(recipes),
        "quant_profiles": len(profiles),
        "quant_formats": formats_count,
        "provenance_recipes": len(provenance_recipes),
        "manifests": len(manifests),
        "source_count": source_count,
    }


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

    profiles = _collect_profiles(profiles_doc, errors)
    cards = _validate_cards_doc(cards_doc, profiles, errors, warnings)
    card_by_id, recipe_card = _validate_recipe_links(
        cards, recipes, errors, warnings
    )
    provenance_recipes = _validate_provenance_doc(
        provenance_doc,
        recipes,
        card_by_id,
        recipe_card,
        manifests,
        errors,
        warnings,
    )
    _validate_manifest_set(manifests, provenance_recipes, errors, warnings)
    summary = _build_summary(
        cards, recipes, profiles, profiles_doc, provenance_recipes, manifests
    )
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


def _card_rows(cards: list[dict]) -> list[str]:
    rows = []
    for card in cards:
        match = card.get("match", {})
        arches = ", ".join(match.get("gguf_arch", [])) or "—"
        recipe_ids = ", ".join(card.get("recipe_ids", [])) or "—"
        mmproj = card.get("mmproj")
        if isinstance(mmproj, dict):
            mmproj_text = f"`{mmproj.get('file', 'yes')}`"
        else:
            mmproj_text = "yes" if mmproj else "no"
        rows.append(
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
    return rows


def _quant_profile_rows(profiles_doc: dict) -> list[str]:
    rows = []
    for profile in profiles_doc.get("profiles", []):
        dense_native = ", ".join(profile.get("dense", {}).get("native", [])) or "—"
        experts_native = ", ".join(profile.get("experts", {}).get("native", [])) or "—"
        notes = "; ".join(profile.get("notes", [])) or "—"
        rows.append(
            f"| `{profile['id']}` | {profile['status']} | {dense_native} | {experts_native} | {notes} |"
        )
    return rows


def _conversion_rows(profiles_doc: dict) -> list[str]:
    rows = []
    for profile in profiles_doc.get("profiles", []):
        for role in ("dense", "experts"):
            for conversion in profile.get(role, {}).get("converted", []):
                factor = conversion.get("memory_growth_factor")
                factor_text = f"{factor:.3f}x" if isinstance(factor, (int, float)) else "—"
                rows.append(
                    f"| `{profile['id']}` | {role} | {conversion['from']} | {conversion.get('to') or 'unspecified'} | {conversion['trigger']} | {factor_text} | {conversion['note']} |"
                )
        for constraint in profile.get("constraints", []):
            rows.append(
                f"| `{profile['id']}` | constraint | {', '.join(constraint.get('applies_to', []))} | — | — | — | {constraint['kind']}={constraint.get('value')}: {constraint['note']} |"
            )
    return rows


def _provenance_rows(provenance_doc: dict) -> list[str]:
    rows = []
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
            rows.append(
                f"| `{entry['id']}` | `{entry['card']}` | `{source.get('uri')}` | {source.get('kind')} | {license_label} | {source.get('gated')} | {source.get('requires_acceptance')} | {revision} | {license_hash} | {manifest} |"
            )
    return rows


def _evidence_rows(cards: list[dict]) -> list[str]:
    rows = []
    for card in cards:
        evidence = card.get("evidence", {})
        rows.append(
            f"| `{card['id']}` | {evidence.get('status', 'unmeasured')} | {evidence.get('measured_on', '—')} | {evidence.get('notes', '—')} |"
        )
    return rows


def render_catalog_docs(data: dict) -> str:
    """Render docs/MODEL_CATALOG.md deterministically from catalog data."""
    summary = data["summary"]
    cards = data["cards_doc"]["cards"]
    profiles_doc = data["profiles_doc"]
    provenance_doc = data["provenance_doc"]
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
    lines.extend(_card_rows(cards))
    lines += [
        "",
        "## Quantization profiles & load-time conversions",
        "",
        "| Profile | Status | Dense native | Experts native | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines.extend(_quant_profile_rows(profiles_doc))
    lines += [
        "",
        "### Conversion costs and constraints",
        "",
        "| Profile | Scope | From | To | Trigger | Memory growth | Note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines.extend(_conversion_rows(profiles_doc))
    lines += [
        "",
        "## Recipe provenance, license & gated metadata",
        "",
        "| Recipe | Card | Source | Kind | License | Gated | Acceptance | Revision | License hash | Manifest |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines.extend(_provenance_rows(provenance_doc))
    lines += [
        "",
        "## Evidence status",
        "",
        "| Card | Evidence | Measured on | Notes |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(_evidence_rows(cards))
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
            "docs/MODEL_CATALOG.md is missing; run python3 scripts/validate-catalog.py --write-docs"
        ], rendered
    if committed != rendered:
        return [
            "docs/MODEL_CATALOG.md is stale; run python3 scripts/validate-catalog.py --write-docs"
        ], rendered
    return [], rendered
