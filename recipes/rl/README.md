# RL Recipes

## `Inkling-2-Mini` Multi-Wave Full-Parameter `CISPO` Post-Training

Full-parameter `CISPO` (`third_party/verl`'s `compute_policy_loss_cispo`) and on-policy multimodal SFT polish for `Inkling-2-Mini` (`26.4B` total / `5.4B` active 3-pass looped MoE + `318.3M` 23-layer ViT) run on 4× NVIDIA B300 (NVML label `L20D`) via [`src/archlab/training/inkling_posttrain.py`](../../src/archlab/training/inkling_posttrain.py) and [`src/archlab/evaluation/inkling_capability_ladder.py`](../../src/archlab/evaluation/inkling_capability_ladder.py).

All `CISPO` waves use a **strictly constant un-annealed LR** (`compute_cosine_lr` applies only to SFT). Formal-paper tasks are kernel-verified with pinned **Lean `4.36.0`** (`PaperLib.Meta.Megatheorem`, revision `91adefe6461210c45db016e24d90cbff62062886`) via unmodified [`src/archlab/evaluation/lean_reward.py`](../../src/archlab/evaluation/lean_reward.py) (`SHA-256: e78d67dad21b8f5b044f2889bce3d584f1a8da9673a70652e768f815f88ec752`; [contract](../../docs/reference/lean-reward.md)).

### Full `3,068`-Item Progression (`2,929` Repaired Ladder v2 + `139` Unseen Lean `4.36.0` `formal-papers`)

| Wave / Checkpoint | Recipe | LR (const) | Formal (`139`) | Math | MM | Tool | 3-Domain | Strict Ret | Trunc | Rep Loop | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Base` (`Inkling-2-Mini`) | — | — | 0.7876 | 0.7511 | 0.5117 | 0.6833 | 0.6487 | 0.6746 | 0.1728 | 0.0457 | Baseline |
| Wave 1 (`cispo/upd_0048`) | [`inkling2_mini_math_mm_tools_cispo.yaml`](inkling2_mini_math_mm_tools_cispo.yaml) | `1.0e-6` | — | 0.8159 | 0.5256 | 0.7225 | 0.6880 | 0.7929 | 0.1000 | 0.0331 | RLVR parent |
| Wave 2 (`upd_0032`) | [`inkling2_mini_wave2_cispo.yaml`](inkling2_mini_wave2_cispo.yaml) | `1.5e-6` | 0.9190 | 0.8497 | 0.5257 | 0.7417 | 0.7057 | 0.8254 | 0.0625 | 0.0259 | Promoted |
| Wave 3 (`upd_0012`) | [`inkling2_mini_wave3_formal_cispo.yaml`](inkling2_mini_wave3_formal_cispo.yaml) | `4.0e-6` | 0.9792 | 0.8588 | **0.5346** | 0.7375 | 0.7103 | **0.8417** | 0.0476 | 0.0186 | Promoted |
| Wave 4 (`upd_0016`) | [`inkling2_mini_wave4_frontier_cispo.yaml`](inkling2_mini_wave4_frontier_cispo.yaml) | `2.0e-6` | 0.9722 | 0.8380 | 0.5318 | 0.7475 | 0.7058 | 0.8273 | **0.0430** | 0.0189 | Held back (`3-Domain -0.0045`) |
| **`Wave 5` (`upd_0012`)** | [`inkling2_mini_wave5_pareto_cispo.yaml`](inkling2_mini_wave5_pareto_cispo.yaml) | `8.0e-7` | **0.9815** | **0.8702** | 0.5324 | **0.7600** | **0.7209** | 0.8391 | 0.0434 | **0.0153** | **Active Champion** |

### Wave Summaries

- **Wave 1** ([`inkling2_mini_math_mm_tools_cispo.yaml`](inkling2_mini_math_mm_tools_cispo.yaml), [`../sft/inkling2_mini_math_mm_tools_sft.yaml`](../sft/inkling2_mini_math_mm_tools_sft.yaml)): screened `1,024` prompts into `153` active prompts (`52` math, `51` MM, `50` tool); `48` `CISPO` updates (`G=8`, `prompts_per_update=32`, `clip_ratio=[0.2, 0.28]`, vision tower and structural loops frozen) raised text/tool/retention macros simultaneously. Stage-2C on-policy thinking-prefixed multimodal SFT polish (`mm_onpolicy/step_0012`) lifted `docmatix_eval` (`0.01 -> 0.39`). Artifacts: `results/inkling-2-mini-posttrain-20261216/`.
- **Wave 2** ([`inkling2_mini_wave2_cispo.yaml`](inkling2_mini_wave2_cispo.yaml)): continued from `cispo/upd_0048` on `rlvr-v2` (`4,095` candidates, `0` eval overlap, `387` balanced active prompts) with Repaired Capability Ladder v2 (official `lm_eval` strict `IFEval`, interactive 6-step `WorkplaceEnv`, `Docmatix` v2 declarative F1 grading). `48` updates (`vit_lr_mult = 0.5`, vision tower unfrozen); `upd_0032` promoted. Artifacts: `results/inkling-2-mini-wave2-20261218/`.
- **Wave 3** ([`inkling2_mini_wave3_formal_cispo.yaml`](inkling2_mini_wave3_formal_cispo.yaml)): continued from `wave2_promoted_hf` on `451/451` Lean `4.36.0`-certified tasks (`139` unseen eval items across 15 families + `364` formal train candidates across 28 disjoint families + `240` replay anchors; `100` balanced active prompts at `60%` formal / `40%` replay). `36` updates (vision tower and loops frozen, `efficiency_bonus = 0.03`); `upd_0012` raised `hard` formal `0.8125 -> 0.9792` (`p = 0.0002`), `strict_unwrapped = 0.9712`, `megatheorem_count = 0`, and promoted. Artifacts: `results/inkling-2-mini-wave3-formal-20261220/`.
- **Wave 4** ([`inkling2_mini_wave4_frontier_cispo.yaml`](inkling2_mini_wave4_frontier_cispo.yaml)): continued from `wave3_promoted_hf` (`404` active → `560` balanced rows: `30%` math / `30%` MM / `25%` tool / `15%` formal, tiered budgets `1536/2560/5120`, `efficiency_bonus = 0.08`). Introduced the `4× B300` runtime optimizations:
  - `Inkling2DecodeEngine` lazy CUDA-Graph capture + `splits == 1` fast path + `branchless_tau` ([`inkling2_decode.py`](../../src/archlab/architectures/inkling2_decode.py), [`tilelang_attention.py`](../../src/archlab/architectures/tilelang_attention.py)): **`3.03×` faster** (`159.26 -> 52.51 ms/step`, `803.7 -> 2,437.7 tok/s` at `B=128, ctx=1024`, `max_abs_diff = 0.0`).
  - Unified per-slot-capped wave rollout, LPT active-group balancing, and static `B*S = 8,192` batched `old_log_probs`/`CISPO` with deduplicated ViT encoding: **`2.39×` faster** learner step (`16.989 -> 7.116 s`, `2.75% -> 6.57%` real / `7.86%` padded MFU). Production `update_sec` dropped from `1,178 / 564 s` to `203–567 s` (median `387 s`).
  - `upd_0016` and Stage-3B WARP interpolations (`warp_a35_u16`, `warp_soup_55w3_25u16_20u32`) did not clear the unmodified strict promotion gate (`wave3_promoted_hf` retained). Artifacts: `results/inkling-2-mini-wave4-frontier-20261221/`.
- **Wave 5 — Active Champion** ([`inkling2_mini_wave5_pareto_cispo.yaml`](inkling2_mini_wave5_pareto_cispo.yaml)): continued from `wave3_promoted_hf` on `468` unique active prompts (`480` balanced rows: `25%` formal, `25%` math, `20%` MM, `20%` tool, `10%` leak-free `mbpp` coding), `18` updates (`lr = 8.0e-7`, `vit_lr_mult = 0.5`, `efficiency_bonus = 0.02`, `--no-deep-efficiency-bonus` exempting `math` and `visual_arc_grid`). `upd_0012` passed the strict `3,068`-item gate and promoted (`Formal = 0.9815`, `Math = 0.8702` [`aime26 = 0.8667`, `hmmt_feb_25 = 0.7000`, `math500 = 0.9880`], `MM = 0.5324` [`visual_arc = 0.0583`], `Tool = 0.7600` [`workplace_27tool = 0.9000`, `p = 0.0154`], `3-Domain = 0.7209`, `Strict Ret = 0.8391` [`ifeval = 0.8928`, `mbpp = 0.8720`, `gpqa_diamond = 0.7525`], `Trunc = 0.0434`, `Rep Loop = 0.0153`). Paired vs Base across `3,068` items: **`+283` gains / `-54` losses (`+229` net)**. Artifacts: `results/inkling-2-mini-wave5-pareto-20261222/`.
- **Wave 6 — Held Back on Formal Veto** ([`inkling2_mini_wave6_fresh_pareto_cispo.yaml`](inkling2_mini_wave6_fresh_pareto_cispo.yaml)): continued from un-annealed `wave5_promoted_hf` (`18` updates, `lr = 6.0e-7`, `339` freshly screened active prompts + `122` anchors → `480` balanced rows: `25%` MM / `25%` Tool / `20%` Math / `20%` Formal / `10%` Coding). Stage 2 telemetry: `update_sec = 369.91–492.38 s` (median `406.10 s`), `train_mfu_pct = 4.20–5.05%` real / `6.92–7.44%` padded, `peak_hbm_gib = 206.82 GiB`. On the fast gate (`139` formal + `1,270` ladder items), all 3 checkpoints missed `formal_drop <= 0.015` vs `wave5_promoted_hf` (`0.9815`, `136/139`), so no Wave 6 `promoted_hf` was exported:
  - `upd_0006`: `formal = 0.9500` (`132/139`), `math = 0.8892`, `mm = 0.5178`, `tool = 0.7625`, `3-Domain = 0.7231`, `ret = 0.8367`, `sel = 0.7742`.
  - `upd_0012`: `formal = 0.9630` (`133/139`), `math = 0.8428`, `mm = 0.5103`, `tool = 0.7400`, `3-Domain = 0.6977`, `ret = 0.8533`, `sel = 0.7608`.
  - `upd_0018` (weights + `optimizer_state` preserved): `formal = 0.9593` (`134/139`, `+2` hard gained / `-4` lost incl. `1` miss on 19-item `v2_anchor` = `-0.0175` macro swing), `math = 0.8658` (`math500 = 0.9950`, `aime26 = 0.8667`), `mm = 0.5236` (`docmatix = 0.55`), `tool = 0.7800` (`nemotron = 0.66`, `workplace = 0.90`), **`3-Domain = 0.7231`**, `ret = 0.8500` (`mbpp = 0.91`, `ifeval_strict = 0.90`), **`sel = 0.7776`**.
  - Artifacts: `results/inkling-2-mini-wave6-fresh-pareto-20261222/` (`SUMMARY.md`, `stage3_all_vetoed.json`, `CLEANUP_RECEIPT.json`).

### Lossless BF16 Ollama `v0.40.25` Verification (`wave5_promoted_hf`)

Exported `wave5_promoted_hf` via `ggml-org/llama.cpp`'s `conversion/inkling2.py` to lossless BF16 `inkling2_loop` text GGUF + `inkling2v` vision `mmproj` GGUF (`52.87 GB` total, `RENDERER inkling2`, `PARSER inkling2`, `REQUIRES 0.40.18`). Across **100 real held-out tasks** (`97` `Base FAIL -> Wave 5 PASS` + `3` ceiling-panel `Wave 5 PASS`, spanning all 16 panels and 5 Lean `4.36.0` kinds, `think="high"`, `temperature=0.0`, `num_ctx=16384`), Ollama passed **`82/100` (`82.0%`)** (`79/97` strict flips, `0` request errors, `3` deep-math truncations at `6144` vs native `8192`). Note: 1 passing Docmatix item passed `docmatix_key_recall_pass` via a refusal echoing prompt keywords. Receipts and untruncated prompts live under `results/inkling-2-mini-wave5-pareto-20261222/ollama_learned_showcase/`.

---

## Earlier Rank-8 `Inkling-2-Mini` Visual, Navigation & Formal Pilots (Dec 8–9, 2026)

Frozen adapter-only research contracts remain available under `recipes/rl/`:

- **Visual navigation & workplace GRPO**: `inkling_navigation.yaml`, `inkling_navigation_{calibrated,masked,open,original,recovered,scoped}_grpo*.json`, `inkling_navigation_open_curriculum*.json`, `inkling_navigation_reference_recovery.json`, `inkling_navigation_route_transfer.json`, `inkling_workplace_{ratio,scoped}_grpo.json`, `inkling_mix_screen.yaml`, and `inkling_formal_sources.json`.
- See [Inkling Mini navigation tool](../../docs/reference/inkling-navigation-tool.md) for the calibrated move head and interactive protocols (`single_response`, `greedy`, `legal_unvisited`).

---

## Package-Backed `verl` RL Contracts

Use the thin CLI (`archlab resolve / qualify / train`) documented in [Training](../../docs/TRAINING.md) with harness specs under `harness/`:

| Contract | Scope |
| --- | --- |
| [`limite_conversion_code.yaml`](limite_conversion_code.yaml) | Original-base Limite attention replacement after agentic SFT (`harness/conversion_single_bash.yaml`) |
| [`limite_code.yaml`](limite_code.yaml) | Historical inserted-normal-attention 2B adapter SFT control |
| [`qwen35_code.yaml`](qwen35_code.yaml) + `qwen35_code_{local,efficiency}.yaml` | Qwen3.5-4B FSDP2 + vLLM configs (qualification pending) |
| [`muse_code.yaml`](muse_code.yaml) | Native `Muse-Glimmer-30B` FSDP2 control (`harness/muse_single_bash.yaml`) |
| [`qwen38_moe_nvfp4_20261116.yaml`](qwen38_moe_nvfp4_20261116.yaml) | 4-arm NVFP4 vs BF16 rollout + mixer GRPO/DAPO+TIS via `archlab.training.moe_rl` |
| [`mimo_code_pilot.yaml`](mimo_code_pilot.yaml) | MiMo code pilot baseline |

Production runs require immutable source snapshots and a passing v2 admission receipt from `archlab qualify`.
