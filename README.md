# strixd-recipes

Declarative model **Recipes** (`strixd.recipe.v2`) for [`Heretek-AI/strixd`](https://github.com/Heretek-AI/strixd).

Each slim recipe binds model weights (and optional overlays, speculative drafters, vision encoders, or `O_DIRECT` NVMe Engrams) to a canonical **Engine** and its estimated unified-RAM footprint. How a model runs (`context_length`, launch flags, toggles) lives in a reusable `strixd.tune.v1` **Tune** under `tunes/`, bound by an **Assignment** in `strixd`.

See [GLOSSARY.md](./GLOSSARY.md) and [docs/IMPLEMENTATION_PROMPT.md](./docs/IMPLEMENTATION_PROMPT.md) for schema details, current contracts, and the change workflow.
