# Model Evidence Cards — Convention

Every model card in `catalog/model-cards.json` carries an `evidence` object
and every recipe's numeric footprint declares `memory.source`
(`estimated`, `vendor`, or `measured` with `measured_on`). Evidence is
**explicit**: missing measurements render as `unmeasured`/`—`, never as an
implied benchmark.

## Reporting rules

1. State the exact `engine`, runner build/version, model revision, quant
   format, speculative mode (AR vs MTP/DFlash2/DSpark/Eagle3), KV cache mode,
   context length, session count, and host memory profile for every number.
2. Correctness/quality checks are mandatory before speed numbers are
   published; separate autoregressive vs speculative results and note
   cache state.
3. Compare on the same machine/session where possible; do not mix hardware
   generations or chip families without labelling them.
4. Record what was **not** measured (for example, no 128K long-context
   trace yet) and unresolved gaps explicitly.
5. Keep raw traces/logs out of Git; commit small machine-readable result
   summaries under a per-model folder if needed and link them from
   `evidence.docs`.

## Card statuses

| `evidence.status` | Meaning |
| --- | --- |
| `unmeasured` | No strixd-recipes benchmark/quality evidence recorded; capability metadata only. |
| `estimated` | Derived estimate (e.g. RAM from weights + KV headroom) without a hardware run. |
| `vendor` | Taken from upstream vendor documentation; cite it in `evidence.docs`. |
| `measured` | Measured on documented hardware; `measured_on` (YYYY-MM-DD) is required. |

## Per-model evidence layout

Optional docs may live under `docs/models/<card-id>/`:

- `README.md` — identity, acquisition, license/revision, usage.
- `BENCHMARKS.md` — measured results with full environment/mode labels.
- `QUALITY.md` — scope, reference, correctness/quality measurements and
  explicit unresolved gaps.
- `artifacts/` — small machine-readable summaries (raw traces excluded).

Conventions are adapted from MBufo's benchmark/model-card reporting rules
(MIT; see `THIRD_PARTY_NOTICES.md`); no benchmark numbers are copied.
