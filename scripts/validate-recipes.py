#!/usr/bin/env python3
"""Validate all strixd.recipe.v2 TOML files under recipes/ and strixd.tune.v1 tunes/.

Stdlib-only (tomllib) so the plain ``python3`` on CI runners can run it;
rules mirror schemas/recipe.schema.json and schemas/tune.schema.json.
Slim-break phase (S-26, ADR-0005): a Recipe carries file facts only;
tune keys at Recipe top level are rejected naming ``strixd.tune.v1`` as
their replacement owner.
"""

import datetime
import math
import pathlib
import re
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
VALID_TASKS = {"llm", "embedding", "rerank", "tts", "asr", "decision", "image"}
FOOTPRINT_SOURCES = {"measured", "vendor", "estimated"}
VALID_SOURCE_SCHEMES = ("hf://", "https://", "local://")

RECIPE_KEYS = {
    "schema",
    "id",
    "name",
    "engine",
    "task",
    "revision",
    "sha256",
    "memory",
    "artifacts",
    "overlays",
    "drafter",
    "vision",
}
# Tune fields rejected at Recipe top level (S-26 slim break); errors
# name strixd.tune.v1 as the replacement owner. `vision` is deliberately
# absent: a Recipe still owns the optional vision-encoder component; a
# boolean there is rejected with the same tune-owner hint.
TUNE_ONLY_RECIPE_KEYS = {
    "context_length",
    "launch",
    "tune_ref",
    "speculation",
    "enable_thinking",
}
TUNE_KEYS = {
    "schema",
    "id",
    "name",
    "engine",
    "context_length",
    "launch",
    "vision",
    "speculation",
    "speculation_mode",
    "kv_cache_quant",
    "enable_thinking",
}
TUNE_RESERVED_TOGGLES = ("vision", "speculation", "enable_thinking")
VALID_SPECULATION_MODES = {"off", "auto", "dspark", "dflash2", "mtp"}
NAMED_SPECULATION_MODES = {"dspark", "dflash2", "mtp"}
VALID_KV_CACHE_QUANTS = {"f16", "q8", "k8v4", "k4v8", "q4"}
MEMORY_KEYS = {
    "estimated_ram_gib",
    "min_host_ram_gib",
    "context_assumption",
    "kv_mib_per_1k_tokens",
    "source",
    "measured_on",
}
TUNE_LAUNCH_KEYS = {"extra_args", "sentinel", "runner_configuration"}
ARTIFACT_KEYS = {"kind", "tier", "source", "revision", "sha256"}
COMPONENT_KEYS = {"tier", "source", "revision", "sha256"}

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
ID_RE = re.compile(r"^([a-z0-9][a-z0-9._-]*)/([a-z0-9][a-z0-9._-]*)$")
# Mirrors $defs/revision in schemas/recipe.schema.json: ASCII Hub revision
# (branch, tag, or commit SHA) of slash-separated components that each start
# alphanumeric; bans '..', a trailing '.', and a trailing '.lock'.
REVISION_RE = re.compile(
    r"^(?!.*\.\.)(?!.*\.$)(?!.*\.lock$)"
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*$"
)
MEASURED_ON_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Tune ids are single-segment (no slash), deliberately unlike Recipe ids.
TUNE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _check_allowed_keys(
    errors: list[str], label: str, table: dict, allowed: set[str]
) -> None:
    unknown = sorted(set(table.keys()) - allowed)
    if unknown:
        errors.append(f"{label} contains unknown key(s): {', '.join(unknown)}")


def _valid_sha256(value: object) -> bool:
    return value is None or (
        isinstance(value, str) and SHA256_RE.fullmatch(value) is not None
    )


def _valid_revision(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return False
    return REVISION_RE.fullmatch(value) is not None


def _valid_measured_on(value: object) -> bool:
    if not isinstance(value, str) or MEASURED_ON_RE.fullmatch(value) is None:
        return False
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _valid_source(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    for scheme in VALID_SOURCE_SCHEMES:
        if value.startswith(scheme):
            remainder = value[len(scheme) :]
            return bool(remainder) and not any(ch.isspace() for ch in value)
    return False


def _check_component(errors: list[str], label: str, comp: object) -> None:
    if not isinstance(comp, dict):
        errors.append(f"{label} must be a table")
        return
    _check_allowed_keys(errors, label, comp, COMPONENT_KEYS)
    if not _valid_source(comp.get("source")):
        errors.append(
            f"{label}.source must be a URI with scheme in {list(VALID_SOURCE_SCHEMES)}"
        )
    if "revision" in comp and not _valid_revision(comp["revision"]):
        errors.append(f"{label}.revision must be a valid Hub revision name")
    if "sha256" in comp and not _valid_sha256(comp["sha256"]):
        errors.append(f"{label}.sha256 must be a 64-hex digest or null")
    if "tier" in comp and (
        not isinstance(comp["tier"], str) or comp["tier"] not in VALID_TIERS
    ):
        errors.append(f"{label}.tier must be in {sorted(VALID_TIERS)}")


def validate_recipe(
    path: pathlib.Path, data: dict | None = None, root: pathlib.Path | None = None
) -> list[str]:
    errors: list[str] = []
    if data is None:
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except (ValueError, UnicodeDecodeError) as exc:
            return [f"TOML parse error: {exc}"]
        except OSError as exc:
            return [f"cannot read file: {exc}"]

    _check_allowed_keys(errors, "recipe", data, RECIPE_KEYS | TUNE_ONLY_RECIPE_KEYS)
    for key in sorted(set(data.keys()) & TUNE_ONLY_RECIPE_KEYS):
        errors.append(
            f"recipe carries tune key '{key}': strixd.recipe.v2 Recipes carry "
            "file facts only; move context_length/launch/toggles to a "
            "strixd.tune.v1 Tune bound via Assignment.tune_ref"
        )
    if isinstance(data.get("vision"), bool):
        errors.append(
            "recipe vision must be a vision-encoder component table; the "
            "vision boolean toggle belongs to a strixd.tune.v1 Tune"
        )

    if data.get("schema") != "strixd.recipe.v2":
        errors.append("schema must be 'strixd.recipe.v2'")
    for key in ("id", "name", "engine"):
        if not isinstance(data.get(key), str) or not data[key]:
            errors.append(f"missing or invalid string field '{key}'")

    engine = data.get("engine")
    if not isinstance(engine, str) or engine not in VALID_ENGINES:
        errors.append(
            f"invalid engine '{engine}'; expected one of {sorted(VALID_ENGINES)}"
        )

    if "task" in data:
        task = data["task"]
        if not isinstance(task, str) or task not in VALID_TASKS:
            errors.append(f"task must be one of {sorted(VALID_TASKS)}")

    recipe_id = data.get("id")
    id_match = ID_RE.fullmatch(recipe_id) if isinstance(recipe_id, str) else None
    if isinstance(recipe_id, str) and recipe_id and id_match is None:
        errors.append("id must be in '<engine>/<slug>' format")
    elif (
        id_match is not None
        and isinstance(engine, str)
        and engine in VALID_ENGINES
        and id_match.group(1) != engine
    ):
        errors.append(f"id prefix '{id_match.group(1)}' must match engine '{engine}'")

    # Directory must be recipes/<engine>/ (the file's parent directory name,
    # validated relative to the repository root when one is known).
    if isinstance(engine, str) and engine in VALID_ENGINES:
        base = root if root is not None else path.parent.parent.parent
        try:
            rel_parts = path.relative_to(base).parts
        except ValueError:
            rel_parts = path.parts
        if len(rel_parts) < 3 or rel_parts[0] != "recipes" or rel_parts[1] != engine:
            errors.append(
                f"recipe for engine '{engine}' must live under recipes/{engine}/"
            )

    if "revision" in data and not _valid_revision(data["revision"]):
        errors.append("revision must be a valid Hub revision name")

    if "sha256" in data and not _valid_sha256(data["sha256"]):
        errors.append("sha256 must be a 64-hex digest or null")

    mem = data.get("memory")
    if isinstance(mem, dict):
        _check_allowed_keys(errors, "memory", mem, MEMORY_KEYS)
    if (
        not isinstance(mem, dict)
        or not _is_number(mem.get("estimated_ram_gib"))
        or mem.get("estimated_ram_gib", 0) <= 0
    ):
        errors.append("memory.estimated_ram_gib must be a positive finite number")
    if isinstance(mem, dict) and "min_host_ram_gib" not in mem:
        errors.append(
            "memory.min_host_ram_gib is required and must be a positive integer"
        )
    elif isinstance(mem, dict):
        min_ram = mem["min_host_ram_gib"]
        if not isinstance(min_ram, int) or isinstance(min_ram, bool) or min_ram < 1:
            errors.append("memory.min_host_ram_gib must be a positive integer")
    if isinstance(mem, dict) and "context_assumption" in mem:
        if not _is_positive_int(mem["context_assumption"]):
            errors.append("memory.context_assumption must be a positive integer")
    if isinstance(mem, dict) and "kv_mib_per_1k_tokens" in mem:
        if not _is_positive_int(mem["kv_mib_per_1k_tokens"]):
            errors.append("memory.kv_mib_per_1k_tokens must be a positive integer")
    if isinstance(mem, dict) and "source" in mem:
        if not isinstance(mem["source"], str) or mem["source"] not in FOOTPRINT_SOURCES:
            errors.append(f"memory.source must be one of {sorted(FOOTPRINT_SOURCES)}")
    if isinstance(mem, dict) and "measured_on" in mem:
        if not _valid_measured_on(mem["measured_on"]):
            errors.append("memory.measured_on must be a YYYY-MM-DD date")
    if (
        isinstance(mem, dict)
        and mem.get("source") == "measured"
        and "measured_on" not in mem
    ):
        errors.append("memory.measured_on is required when memory.source is 'measured'")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts must be a non-empty list")
    else:
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                errors.append(f"artifacts[{idx}] must be a table")
                continue
            _check_allowed_keys(errors, f"artifacts[{idx}]", art, ARTIFACT_KEYS)
            tier = art.get("tier")
            if not isinstance(tier, str) or tier not in VALID_TIERS:
                errors.append(f"artifacts[{idx}].tier must be in {sorted(VALID_TIERS)}")
            if not isinstance(art.get("kind"), str) or not art["kind"]:
                errors.append(f"artifacts[{idx}].kind must be a non-empty string")
            if not _valid_source(art.get("source")):
                errors.append(
                    f"artifacts[{idx}].source must be a URI with scheme in "
                    f"{list(VALID_SOURCE_SCHEMES)}"
                )
            if "revision" in art and not _valid_revision(art["revision"]):
                errors.append(
                    f"artifacts[{idx}].revision must be a valid Hub revision name"
                )
            if "sha256" in art and not _valid_sha256(art["sha256"]):
                errors.append(
                    f"artifacts[{idx}].sha256 must be a 64-hex digest or null"
                )

    if "overlays" in data:
        overlays = data["overlays"]
        if not isinstance(overlays, list):
            errors.append("overlays must be a list of tables")
        else:
            for idx, overlay in enumerate(overlays):
                _check_component(errors, f"overlays[{idx}]", overlay)

    for key in ("drafter", "vision"):
        if key in data:
            _check_component(errors, key, data[key])

    return errors


def validate_tune(data: dict, path: pathlib.Path | None = None) -> list[str]:
    """Validate one parsed Tune dict (mirrors validate_recipe discipline).

    ``engine`` absent is equivalent to ``null`` (any Engine): TOML has no
    null, so omission is the TOML encoding of null. A present ``engine``
    must be ``None`` or a string in VALID_ENGINES.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["tune must be a table"]
    _check_allowed_keys(errors, "tune", data, TUNE_KEYS)
    if data.get("schema") != "strixd.tune.v1":
        errors.append("schema must be 'strixd.tune.v1'")
    tune_id = data.get("id")
    if not isinstance(tune_id, str) or not tune_id:
        errors.append("missing or invalid string field 'id'")
    elif TUNE_ID_RE.fullmatch(tune_id) is None:
        errors.append("id must be a Tune id slug")
    if not isinstance(data.get("name"), str) or not data["name"]:
        errors.append("missing or invalid string field 'name'")
    if "engine" in data:
        engine = data["engine"]
        if engine is not None and (
            not isinstance(engine, str) or engine not in VALID_ENGINES
        ):
            errors.append(
                f"invalid engine '{engine}'; expected one of "
                f"{sorted(VALID_ENGINES)} or null (absent = any Engine)"
            )
    if "context_length" not in data:
        errors.append("context_length is required and must be a positive integer")
    elif not _is_positive_int(data["context_length"]):
        errors.append("context_length must be a positive integer")
    if "launch" in data:
        launch = data["launch"]
        if not isinstance(launch, dict):
            errors.append("launch must be a table")
        else:
            _check_allowed_keys(errors, "launch", launch, TUNE_LAUNCH_KEYS)
            if "extra_args" in launch:
                args = launch["extra_args"]
                if not isinstance(args, list) or any(
                    not isinstance(arg, str) or not arg for arg in args
                ):
                    errors.append(
                        "launch.extra_args must be a list of non-empty strings"
                    )
            if "sentinel" in launch and not isinstance(launch["sentinel"], bool):
                errors.append("launch.sentinel must be a boolean")
            if "runner_configuration" in launch:
                config = launch["runner_configuration"]
                if (
                    not isinstance(config, str)
                    or not config
                    or any(ch.isspace() for ch in config)
                ):
                    errors.append(
                        "launch.runner_configuration must be a non-empty string without whitespace"
                    )
    for key in TUNE_RESERVED_TOGGLES:
        if key in data and not isinstance(data[key], bool):
            errors.append(f"{key} must be a boolean")
    if "speculation_mode" in data:
        if (
            not isinstance(data["speculation_mode"], str)
            or data["speculation_mode"] not in VALID_SPECULATION_MODES
        ):
            errors.append(
                f"speculation_mode must be one of {sorted(VALID_SPECULATION_MODES)}"
            )
    if "kv_cache_quant" in data:
        if (
            not isinstance(data["kv_cache_quant"], str)
            or data["kv_cache_quant"] not in VALID_KV_CACHE_QUANTS
        ):
            errors.append(
                f"kv_cache_quant must be one of {sorted(VALID_KV_CACHE_QUANTS)}"
            )
    return errors


def recipe_warnings(data: dict) -> list[str]:
    """Advisory context-budget warnings for a parsed Recipe (never errors)."""
    if not isinstance(data, dict):
        return []
    mem = data.get("memory")
    if not isinstance(mem, dict):
        return []
    if "context_assumption" not in mem:
        return [
            "memory.context_assumption is absent: footprint estimate declares "
            "no context budget (advisory only)"
        ]
    assumption = mem["context_assumption"]
    if not _is_positive_int(assumption):
        return []
    return []


def tune_warnings(recipe: dict, tune: dict) -> list[str]:
    """Advisory Tune-vs-Recipe context warnings (never errors, never clamp).

    Warns only when the Recipe declares ``memory.context_assumption`` and
    the bound Tune's ``context_length`` exceeds it.
    """
    if not isinstance(recipe, dict) or not isinstance(tune, dict):
        return []
    mem = recipe.get("memory")
    if not isinstance(mem, dict):
        return []
    assumption = mem.get("context_assumption")
    if not _is_positive_int(assumption):
        return []
    tune_ctx = tune.get("context_length")
    if not _is_positive_int(tune_ctx):
        return []
    if tune_ctx > assumption:
        tune_id = tune.get("id", "<unknown>")
        return [
            f"tune_ref '{tune_id}' context_length ({tune_ctx}) exceeds "
            f"memory.context_assumption ({assumption}): estimated_ram_gib "
            "may understate KV cache at the Tune context (advisory only)"
        ]
    return []


def load_and_validate(
    root: pathlib.Path,
) -> tuple[
    list[pathlib.Path],
    dict[pathlib.Path, dict],
    dict[pathlib.Path, list[str]],
    list[pathlib.Path],
    dict[pathlib.Path, dict],
    dict[pathlib.Path, list[str]],
]:
    """Parse and validate every recipe under ``root/recipes`` and tune.

    Returns (recipe_files, recipe_data_by_path, recipe_errors_by_path,
    tune_files, tune_data_by_path, tune_errors_by_path). A missing
    ``tunes/`` directory is treated as empty (tolerant). Duplicate Recipe
    and Tune ``id`` values are reported on every file involved in the
    collision.
    """
    recipe_files = sorted((root / "recipes").rglob("*.toml"))
    data_by_path: dict[pathlib.Path, dict] = {}
    errors_by_path: dict[pathlib.Path, list[str]] = {}
    ids_seen: dict[str, list[pathlib.Path]] = {}

    for path in recipe_files:
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except (ValueError, UnicodeDecodeError) as exc:
            errors_by_path[path] = [f"TOML parse error: {exc}"]
            continue
        except OSError as exc:
            errors_by_path[path] = [f"cannot read file: {exc}"]
            continue
        data_by_path[path] = data
        errors_by_path[path] = validate_recipe(path, data, root=root)
        recipe_id = data.get("id")
        if isinstance(recipe_id, str) and recipe_id:
            ids_seen.setdefault(recipe_id, []).append(path)

    for recipe_id, paths in ids_seen.items():
        if len(paths) > 1:
            for path in paths:
                others = ", ".join(
                    str(p.relative_to(root)) for p in paths if p is not path
                )
                errors_by_path[path].append(
                    f"duplicate id '{recipe_id}' (also in: {others})"
                )

    tune_dir = root / "tunes"
    tune_files = sorted(tune_dir.glob("*.toml")) if tune_dir.is_dir() else []
    tune_data_by_path: dict[pathlib.Path, dict] = {}
    tune_errors_by_path: dict[pathlib.Path, list[str]] = {}
    tune_ids_seen: dict[str, list[pathlib.Path]] = {}

    for path in tune_files:
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except (ValueError, UnicodeDecodeError) as exc:
            tune_errors_by_path[path] = [f"TOML parse error: {exc}"]
            continue
        except OSError as exc:
            tune_errors_by_path[path] = [f"cannot read file: {exc}"]
            continue
        tune_data_by_path[path] = data
        tune_errors_by_path[path] = validate_tune(data, path)
        tune_id = data.get("id") if isinstance(data, dict) else None
        if isinstance(tune_id, str) and tune_id:
            tune_ids_seen.setdefault(tune_id, []).append(path)

    for tune_id, paths in tune_ids_seen.items():
        if len(paths) > 1:
            for path in paths:
                others = ", ".join(
                    str(p.relative_to(root)) for p in paths if p is not path
                )
                tune_errors_by_path[path].append(
                    f"duplicate id '{tune_id}' (also in: {others})"
                )

    # Pair each derived Tune (id == recipe id with '/' -> '-') with its
    # Recipe so typed launch controls match component facts.
    recipes_by_derived_tune: dict[str, dict] = {}
    for recipe in data_by_path.values():
        recipe_id = recipe.get("id")
        if isinstance(recipe_id, str) and recipe_id:
            recipes_by_derived_tune[recipe_id.replace("/", "-")] = recipe
    for path, tune in tune_data_by_path.items():
        if not isinstance(tune, dict):
            continue
        tune_id = tune.get("id")
        recipe = recipes_by_derived_tune.get(tune_id) if isinstance(tune_id, str) else None
        if recipe is None:
            continue
        mode = tune.get("speculation_mode")
        if mode in NAMED_SPECULATION_MODES and "drafter" not in recipe:
            tune_errors_by_path[path].append(
                f"speculation_mode '{mode}' requires the derived Recipe to declare "
                "a [drafter] component"
            )
        if tune.get("vision") is True and "vision" not in recipe:
            tune_errors_by_path[path].append(
                "vision = true requires the derived Recipe to declare a [vision] component"
            )

    return (
        recipe_files,
        data_by_path,
        errors_by_path,
        tune_files,
        tune_data_by_path,
        tune_errors_by_path,
    )


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    (
        recipe_files,
        data_by_path,
        errors_by_path,
        tune_files,
        tune_data_by_path,
        tune_errors_by_path,
    ) = load_and_validate(root)
    if not recipe_files:
        print("ERROR: no recipe TOML files found under recipes/", file=sys.stderr)
        return 1

    failed = 0
    for path in recipe_files:
        errs = errors_by_path.get(path, [])
        if errs:
            failed += 1
            for err in errs:
                print(f"FAIL {path.relative_to(root)}: {err}", file=sys.stderr)
        else:
            print(f"OK   {path.relative_to(root)}")
        data = data_by_path.get(path)
        if data is not None:
            for warning in recipe_warnings(data):
                print(f"WARN {path.relative_to(root)}: {warning}", file=sys.stderr)

    tunes_failed = 0
    for path in tune_files:
        errs = tune_errors_by_path.get(path, [])
        if errs:
            tunes_failed += 1
            for err in errs:
                print(f"FAIL {path.relative_to(root)}: {err}", file=sys.stderr)
        else:
            print(f"OK   {path.relative_to(root)}")

    print(f"Validated {len(recipe_files)} recipe(s), failed={failed}")
    print(f"Validated {len(tune_files)} tune(s), failed={tunes_failed}")
    return 1 if failed or tunes_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
