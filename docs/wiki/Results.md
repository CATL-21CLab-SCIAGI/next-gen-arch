# Results

**Latest update:** `2026-12-23`. Detailed receipts live under ignored `results/` and configured OSS storage; see [`docs/RESULTS.md`](../RESULTS.md) for the complete index.

## `Inkling-2-Mini` Multi-Wave RLVR (`3,068` Held-Out Items)

| Stage / Checkpoint | Formal (`139`) | Math | MM | Tool | 3-Domain | Strict Ret | Trunc | Rep Loop | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Base` (`Inkling-2-Mini`) | 0.7876 | 0.7511 | 0.5117 | 0.6833 | 0.6487 | 0.6746 | 0.1728 | 0.0457 | Baseline |
| `Wave 1` (`cispo/upd_0048`) | — | 0.8159 | 0.5256 | 0.7225 | 0.6880 | 0.7929 | 0.1000 | 0.0331 | RLVR parent |
| `Wave 2` (`upd_0032`) | 0.9190 | 0.8497 | 0.5257 | 0.7417 | 0.7057 | 0.8254 | 0.0625 | 0.0259 | Promoted |
| `Wave 3` (`upd_0012`) | 0.9792 | 0.8588 | **0.5346** | 0.7375 | 0.7103 | **0.8417** | 0.0476 | 0.0186 | Promoted |
| `Wave 4` (`upd_0016`) | 0.9722 | 0.8380 | 0.5318 | 0.7475 | 0.7058 | 0.8273 | **0.0430** | 0.0189 | Held back |
| **`Wave 5` (`upd_0012`)** | **0.9815** | **0.8702** | 0.5324 | **0.7600** | **0.7209** | 0.8391 | 0.0434 | **0.0153** | **Active Champion** |

- **Paired vs Base (`3,068` items)**: `2,298` both pass, `+283` gains, `-54` losses (`+229` net), `433` both fail.
- **Wave 6 fast gate** (`18` constant-LR `6.0e-7` updates from `wave5_promoted_hf`): all 3 checkpoints held back on `formal_drop > 0.015`; `upd_0018` (`optimizer_state` kept) set new non-formal highs (`3-Domain = 0.7231`, `Tool = 0.7800`, `MM = 0.5236`, `MBPP = 0.91`, `IFEval = 0.90`, `sel = 0.7776`, `134/139` formal vs `136/139`).
- **4× B300 speedups**: `3.03×` CUDA-Graph decode (`803.7 -> 2,437.7 tok/s`), `2.39×` batched `old_log_probs`/`CISPO` learner step.
- **Ollama `v0.40.25` lossless BF16**: **`82/100`** (`79/97` strict `Base FAIL → Wave 5 PASS` flips) across all 16 panels and 5 Lean `4.36.0` kinds.

## Pretraining MFU & Historical Comparisons

| Experiment | Result | Record |
| --- | --- | --- |
| 8× B300 pure-TileLang vs Nanoarch | Sustained Inkling-2-Mini EP8 `7.260%` MFU (`42,662 tok/s`); 7 pairs within `-0.375` to `+0.675` pp | [`NANOARCH_TRAINING_MFU.md`](../NANOARCH_TRAINING_MFU.md) |
| TrainNova 1:1:1 / 2:2:2 & 540M higher-order | LoopedSparseMoe baselines & higher-order mixer ablations | [`trainnova-baselines.md`](../recorded-results/trainnova-baselines.md), [`trainnova-540-higher-order.md`](../recorded-results/trainnova-540-higher-order.md) |
| Limite 10B endpoint comparison | AIME26 pass@1 `15.83%` normal vs `20.83%` 2-simplicial (single pair; parameter counts differ) | [Limite SFT comparison](Limite-SFT-Comparison.md) |
| Original 100M/300M & Qwen/DeepSeek audits | Historical August–September 2026 snapshots | [`docs/RESULTS.md`](../RESULTS.md), [`TRAINING_CONCLUSIONS_20260922.md`](../TRAINING_CONCLUSIONS_20260922.md) |

**Historical pages:** [Qwen Experiments](Qwen-Experiments.md) · [DeepSeek Experiments](DeepSeek-Experiments.md) · [Math RL](Math-RL.md)
