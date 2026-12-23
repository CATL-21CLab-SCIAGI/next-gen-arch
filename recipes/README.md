# Experiment Recipes

Portable scientific contracts grouped by workflow. Keep machine paths and credentials in environment bindings or launch overrides, and executable Python in `src/archlab`.

| Directory | Purpose |
| --- | --- |
| [`pretrain/`](pretrain/) | Unified pure-TileLang pretraining, TrainNova LoopedMoE, Async Attention, and Limite conversion contracts (`archlab-pretrain`) |
| [`rl/`](rl/) | `Inkling-2-Mini` multi-wave `CISPO` RLVR (Waves 1–6), rank-8 visual/formal pilots, and package-backed `verl` RL contracts ([guide](rl/README.md)) |
| [`sft/`](sft/) | `Inkling-2-Mini` on-policy multimodal polish, Limite higher-order preludes, and bootstrap SFT contracts ([guide](sft/README.md)) |
| [`transplant/`](transplant/) | Hybrid attention transplant & NVFP4 smart quantization contracts (`archlab.training.transplant`) |
| [`eval/`](eval/) | Fixed evaluation protocols and budgets |

## Key Active Contracts

- **`Inkling-2-Mini` full-parameter RLVR & SFT**: [`rl/inkling2_mini_wave5_pareto_cispo.yaml`](rl/inkling2_mini_wave5_pareto_cispo.yaml) (active champion `wave5_upd_0012`), [`rl/inkling2_mini_wave6_fresh_pareto_cispo.yaml`](rl/inkling2_mini_wave6_fresh_pareto_cispo.yaml) (held back on formal veto, `upd_0018/optimizer_state` kept), [`rl/inkling2_mini_wave3_formal_cispo.yaml`](rl/inkling2_mini_wave3_formal_cispo.yaml) (Lean `4.36.0`), [`sft/inkling2_mini_math_mm_tools_sft.yaml`](sft/inkling2_mini_math_mm_tools_sft.yaml) (on-policy MM polish).
- **Pretraining & EP8 placement**: [`pretrain/trainnova_looped_moe.yaml`](pretrain/trainnova_looped_moe.yaml), [`pretrain/trainnova_540_higher_order.yaml`](pretrain/trainnova_540_higher_order.yaml), [`pretrain/inkling2_mini_26b_ep8_nvfp4.yaml`](pretrain/inkling2_mini_26b_ep8_nvfp4.yaml), [`pretrain/inkling2_mini_ep8_placement_v1.json`](pretrain/inkling2_mini_ep8_placement_v1.json), [`pretrain/inkling2_async_attention_20261213.yaml`](pretrain/inkling2_async_attention_20261213.yaml).
- **Package-backed `verl` RL**: [`rl/limite_conversion_code.yaml`](rl/limite_conversion_code.yaml) and reusable harness contracts under `rl/harness/` (`archlab resolve / qualify / train`).

## References & Historical Contracts

- [Training MFU against Nanoarch & EP8 placement](../docs/NANOARCH_TRAINING_MFU.md#mini-ep8-follow-up-on-december-8)
- [TrainNova baselines](../docs/recorded-results/trainnova-baselines.md) · [TrainNova 540M higher-order](../docs/recorded-results/trainnova-540-higher-order.md)
- [Inkling Mini navigation tool](../docs/reference/inkling-navigation-tool.md) · [Lean `4.36.0` reward contract](../docs/reference/lean-reward.md)
- [Limite SFT comparison](../docs/wiki/Limite-SFT-Comparison.md) · [Retired RL lessons](../docs/wiki/Limite-RL-Health-and-Performance.md)

Historical contracts preserve their recorded scientific settings; changes to geometry, optimizer, data order, or token budgets require an explicit experiment contract. Retired pretraining/distillation recipes from `2026-11-02` are checksum-archived under ignored `.legacy/20261102-tilelang-only/`.
