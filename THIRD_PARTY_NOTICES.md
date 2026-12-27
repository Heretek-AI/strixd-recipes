# Third-Party Notices

`strixd-recipes` includes adapted code and data from **MBufo** (a Gufo fork),
which is licensed under the MIT License. No model weights are included or
redistributed by this repository; every recipe references operator-supplied
model artifacts under their own upstream licenses.

## MBufo

- Project: MBufo (`dardeaw/MBufo`)
- Source commit: `235c2736e5a3eb2a1a9e14245f09733e7db81d3b`
- License: MIT — Copyright (c) 2026 Gufo contributors
- License text: [`third_party/mbufo/LICENSE`](./third_party/mbufo/LICENSE)
- Upstream notice: [`third_party/mbufo/NOTICE`](./third_party/mbufo/NOTICE)

Adapted material in this repository:

| Local file | MBufo source | Adaptation |
| --- | --- | --- |
| `scripts/safetensors.py` | `tools/mbufo/safetensors.py` | Added bounded header reads, strict integer/symlink checks, and snapshot containment; removed unused imports. |
| `scripts/gguf.py` | `tools/mbufo/gguf.py`, `src/core/gguf_reader.{hpp,cpp}`, `src/core/gguf_identity.{hpp,cpp}`, `src/core/quant/{ggml_dequant.hpp,quant_traits.hpp}` | Bounded header reader with no numpy dependency or dequant codecs; strict header/split validation; weighted quantization label; `gguf-sha256-v1` identity with owner-only digest cache. |
| `scripts/verify-manifest.py` | `tools/mbufo/h3_manifest.py` (contract pattern) | Rewritten generic manifest builder/verifier; model-specific constants removed; symlink/pickle/HF-metadata/license-hash checks preserved. |
| `scripts/model_scanner.py` | `src/cli/serve/model_admin_api.cpp` (behavior reference) | Fresh stdlib scanner with companion pairing, explicit scan roots, and reason-coded `actionable:false` notes. |
| `catalog/model-cards.json` | `model_mapping.json` | Normalized to `strixd.model-card.v1`; missing fields made explicit, duplicate `default_subdir` fixed, strixd recipe links/repos added, extra cards added for recipe families absent upstream. |
| `catalog/quant-profiles.json` | `docs/QUANT_FORMATS.md`, `model_mapping.json` | Structured format registry and per-engine dense/expert conversion-cost profiles; unprofiled cards are explicit unknown. |
| `docs/EVIDENCE.md`, `docs/PROVENANCE.md` | MBufo `docs/BENCHMARKS.md`, `docs/models/README.md` conventions | Rewritten as strixd-recipes evidence and provenance conventions; no benchmark numbers copied. |

MBufo's `NOTICE` records additional upstream projects (for example
llama.cpp/ggml and ROCm) whose notices are retained verbatim in
`third_party/mbufo/NOTICE`. The GGML tensor type numbers and block
geometries in `scripts/gguf.py` and `catalog/quant-profiles.json` are
factual format identifiers from those sources, included under the MIT
attribution above.

## Model weight licenses

Model weights are **not** distributed here. `catalog/recipe-provenance.json`
and the model cards record observed upstream license identifiers, gated
status, license-file hashes, and attribution notes verified from the Hugging
Face Hub API on 2026-12-27 where repositories were publicly accessible.
Examples of terms recorded for operator awareness include:

- Fermion Community License 1.1 (Neutrino-2; license text and "Powered by
  Neutrino, Fermion Research" attribution required when using those weights)
- qwen-community-1.0 (Qwen3.8 Flash-Next EXL3 and Venus weights)
- Qwen Research License (non-commercial; Qwen-Image-2.1 weights)
- MiniMax H3 Community License Agreement (license file SHA-256 recorded in
  the MiniMax H3 card)
- Apache-2.0 / MIT repositories listed per source

Those model licenses remain the property of their respective publishers and
are not replaced by MBufo's or this repository's MIT-licensed code.
