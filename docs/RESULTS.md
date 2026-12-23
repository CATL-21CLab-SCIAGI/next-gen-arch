# Results Index

**Latest update:** `2026-12-23`. Detailed run receipts, per-item predictions, and checkpoints live under ignored `results/` and configured OSS storage; compact versioned evidence lives in [`recorded-results/`](recorded-results/README.md).

## 1. `Inkling-2-Mini` Multi-Wave RLVR Post-Training (`3,068` Held-Out Items)

Evaluated on the fixed `3,068`-item suite (`2,929` Repaired Capability Ladder v2 across 14 panels with official `lm_eval` strict `IFEval` and interactive 6-step `WorkplaceEnv` + `139` unseen Lean `4.36.0` `formal-papers` items across 15 disjoint paper families). Full contracts and telemetry live in [`recipes/rl/README.md`](../recipes/rl/README.md).

| Stage / Checkpoint | Formal (`139`) | Math (`6` panels) | Multimodal (`3`) | Tool Use (`2`) | 3-Domain Macro | Strict Retention (`3`) | Trunc | Rep Loop | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Base` (`Inkling-2-Mini`) | 0.7876 | 0.7511 | 0.5117 | 0.6833 | 0.6487 | 0.6746 | 0.1728 | 0.0457 | Baseline |
| `Wave 1` (`cispo/upd_0048`) | — | 0.8159 | 0.5256 | 0.7225 | 0.6880 | 0.7929 | 0.1000 | 0.0331 | RLVR parent |
| `Wave 2` (`upd_0032`) | 0.9190 | 0.8497 | 0.5257 | 0.7417 | 0.7057 | 0.8254 | 0.0625 | 0.0259 | Promoted |
| `Wave 3` (`upd_0012`, Lean `4.36.0`) | 0.9792 | 0.8588 | **0.5346** | 0.7375 | 0.7103 | **0.8417** | 0.0476 | 0.0186 | Promoted |
| `Wave 4` (`upd_0016`) | 0.9722 | 0.8380 | 0.5318 | 0.7475 | 0.7058 | 0.8273 | **0.0430** | 0.0189 | Held back (`3-Domain -0.0045`) |
| **`Wave 5` (`upd_0012`, 5-way Pareto)** | **0.9815** | **0.8702** | 0.5324 | **0.7600** | **0.7209** | 0.8391 | 0.0434 | **0.0153** | **Active Champion** |

### Wave 6 Fast-Gate Summary (`139` Formal + `1,270` Ladder Subset)

Wave 6 ran 18 constant-LR (`6.0e-7`) `CISPO` updates from un-annealed `wave5_promoted_hf` on `339` freshly screened active prompts (`0` eval overlap) + `122` anchors. All 3 checkpoints were held back under the unmodified `formal_drop <= 0.015` veto (`wave5_promoted_hf` remains active champion); `upd_0018` (`optimizer_state` preserved) reached the highest non-formal and selection scores to date:

- `wave5_promoted_hf` (parent fast subset): `formal = 0.9815` (`136/139`), `3-Domain = 0.7156`, `ret = 0.8533`, `loop = 0.0134`
- `wave6/upd_0018`: `formal = 0.9593` (`134/139`, `+2` hard gained / `-4` lost incl. `1` item on 19-item `v2_anchor` = `-0.0175` macro swing), `math = 0.8658`, `mm = 0.5236` (`docmatix = 0.5500`), `tool = 0.7800` (`nemotron = 0.6600`, `workplace = 0.9000`), **`3-Domain = 0.7231`**, `ret = 0.8500` (`mbpp = 0.9100`, `ifeval_strict = 0.9000`), **`sel = 0.7776`**.

### Paired `3,068`-Item Audit (`Base` → `wave5_promoted_hf`) & Live Ollama BF16 Check

- **Full `3,068`-item paired flips**: `2,298` both pass, **`+283` gains** (`Base FAIL → Wave 5 PASS`), **`-54` losses** (`Base PASS → Wave 5 FAIL`), **`+229` net**, `433` both fail. Highlights: `formal_papers` `+27/-1`, `gpqa_diamond` `+58/-3`, `ifeval` `+86/-19`, `mbpp` `+30/-7`, `workplace_27tool_eval` `+19/-2`, `aime26` `+9/-0`, `hmmt_feb_25` `+8/-1`, `visual_arc_eval` `+7/-0`.
- **4× NVIDIA B300 systems speedup**: lazy CUDA-Graph `Inkling2DecodeEngine` (`3.03×`: `803.7 -> 2,437.7 tok/s` at `B=128, ctx=1024`) and static `B*S = 8,192` batched `old_log_probs`/`CISPO` (`2.39×`: `16.989 -> 7.116 s`, `6.57%` real / `7.86%` padded MFU).
- **Live Ollama `v0.40.25` lossless BF16 GGUF verification**: `inkling-2-mini-wave5:latest` (`inkling2_loop` + `inkling2v` `mmproj`, `52.87 GB`, `think="high"`, `temperature=0.0`) passed **`82/100` (`82.0%`)** across all 16 panels and 5 Lean `4.36.0` formal kinds (**`79/97`** on strict `Base FAIL → Wave 5 PASS` flips, `0` request errors, `3` deep-math truncations at `6144` vs native `8192`). Note: 1 passing Docmatix item passed `docmatix_key_recall_pass` via a refusal echoing prompt keywords.

## 2. Pure-TileLang B300 MFU, TrainNova LoopedMoE & Limite Studies

| Study | Record | Key Result |
| --- | --- | --- |
| 8× B300 MFU vs Nanoarch (Dec 2026) | [NANOARCH_TRAINING_MFU.md](NANOARCH_TRAINING_MFU.md) | Sustained Inkling-2-Mini EP8 `7.260%` MFU (`42,662 tok/s`); 7-architecture parity within `-0.375` to `+0.675` pp |
| TrainNova 1:1:1 / 2:2:2 baselines | [trainnova-baselines.md](recorded-results/trainnova-baselines.md) | Reference LoopedSparseMoe cohorts & checkpoint replay |
| TrainNova 540M higher-order | [trainnova-540-higher-order.md](recorded-results/trainnova-540-higher-order.md) | Higher-order mixer ablation on matched 540M LoopedMoE |
| Limite 10B SFT endpoint comparison | [Limite SFT comparison](wiki/Limite-SFT-Comparison.md) | AIME26 pass@1 `15.83%` normal vs `20.83%` 2-simplicial (single pair; parameter counts differ) |
| Inkling Mini navigation & workplace pilots | [inkling-navigation-tool.md](reference/inkling-navigation-tool.md) | Rank-8 adapter calibration & masked/graded GRPO studies |

## 3. Historical Scaling Baselines (August–September 2026)

Lower BPB is better. Speed is relative to the corresponding baseline. Full frozen evidence is indexed under [`recorded-results/README.md`](recorded-results/README.md) and audited in [TRAINING_CONCLUSIONS_20260922.md](TRAINING_CONCLUSIONS_20260922.md).

| Variant | 100M BPB | Speed | 300M BPB | Speed |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.916171 | 1.000× | 0.808017 | 1.000× |
| Qwen GDN | 0.902994 | 0.417× | 0.799714 | 0.531× |
| Engram | 0.908589 | 0.948× | 0.803945 | 0.973× |
| Kimi K3 KDA | 0.909599 | 0.397× | 0.802384 | 0.511× |
| KDA | 0.910074 | 0.384× | 0.804987 | 0.500× |

These earlier recipes gave larger variants more tokens; compare absolute BPB/CE only within compatible data, tokenizer, and budget contracts.
