#!/usr/bin/env python3
"""Validate the model-card catalog, quant profiles, provenance, and manifests.

Checks (all stdlib):
- model-card schema/fields, unique ids, unique default_subdir, match rules,
  quant-profile references and certified-quant membership;
- recipe <-> card linking (every recipe linked to one card, task compatible,
  recipe ids resolved);
- per-recipe provenance coverage of every artifact/component source with
  license/gated/acceptance fields, repo-level multi-file manifests (or an
  explicit access_error), and manifest hash binding;
- manifest structure/content invariants;
- generated docs/MODEL_CATALOG.md drift (the MBufo stale-count failure mode)
  unless --write-docs regenerates it.

Usage:
  python3 scripts/validate-catalog.py
  python3 scripts/validate-catalog.py --check
  python3 scripts/validate-catalog.py --write-docs
  python3 scripts/validate-catalog.py --root /path/to/tree --check
"""

from __future__ import annotations

import argparse
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog_lib  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None)
    parser.add_argument("--check", action="store_true", help="verify generated docs are current")
    parser.add_argument(
        "--write-docs",
        action="store_true",
        help="regenerate docs/MODEL_CATALOG.md after successful validation",
    )
    parser.add_argument("--no-warnings", action="store_true")
    args = parser.parse_args(argv)
    root = (
        pathlib.Path(args.root).resolve()
        if args.root
        else SCRIPT_DIR.parent
    )
    errors, warnings, data = catalog_lib.validate_catalog(root)
    for warning in warnings:
        if not args.no_warnings:
            print(f"WARN {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"FAIL {error}", file=sys.stderr)
        summary = data.get("summary", {})
        print(
            "Validated {cards} model card(s), {profiles} quant profile(s), "
            "{provenance} provenance entry(ies), {manifests} manifest(s), failed={failed}".format(
                cards=summary.get("cards", 0),
                profiles=summary.get("quant_profiles", 0),
                provenance=summary.get("provenance_recipes", 0),
                manifests=summary.get("manifests", 0),
                failed=len(errors),
            ),
            file=sys.stderr,
        )
        return 1
    docs_path = root / "docs" / "MODEL_CATALOG.md"
    if args.write_docs:
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path.write_text(catalog_lib.render_catalog_docs(data), encoding="utf-8")
        print(
            f"Wrote {docs_path.relative_to(root) if docs_path.is_relative_to(root) else docs_path}"
        )
    else:
        docs_errors, _rendered = catalog_lib.check_docs(root, data)
        if docs_errors:
            for error in docs_errors:
                print(f"FAIL {error}", file=sys.stderr)
            return 1
    summary = data.get("summary", {})
    print(
        "Validated {cards} model card(s), {profiles} quant profile(s), "
        "{provenance} provenance entry(ies), {manifests} manifest(s), failed=0".format(
            cards=summary.get("cards", 0),
            profiles=summary.get("quant_profiles", 0),
            provenance=summary.get("provenance_recipes", 0),
            manifests=summary.get("manifests", 0),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
