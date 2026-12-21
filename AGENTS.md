# Agent Instructions — Heretek-AI/strixd-recipes

1. Read [GLOSSARY.md](./GLOSSARY.md) and [docs/IMPLEMENTATION_PROMPT.md](./docs/IMPLEMENTATION_PROMPT.md) before adding or editing any **Recipe**.
2. Every recipe TOML file under `recipes/<engine>/` must pass `python3 scripts/validate-recipes.py`.
3. Never invent model SHA-256 digests; mark unverified digests as `null` until verified against Hugging Face Hub metadata.
4. Work one milestone (one GitHub issue) per topic branch and PR. Stage explicit paths and sign off commits (`git commit --signoff`).
