# Evaluation

## Match the claim to the measurement

| Measurement | Supports | Does not establish |
| --- | --- | --- |
| Held-out CE/BPB | Predictive quality on the fixed token set | Generated-solution accuracy |
| `3,068`-item `Inkling-2-Mini` suite | End-to-end Math, Multimodal, Tool Use, Retention & Lean `4.36.0` formal proving | Unseen out-of-distribution tasks |
| Kernel oracle / parity | Tested numerical behavior | Whole-model speed or quality |
| Learner MFU vs overall MFU | Training-step vs rollout-inclusive efficiency | Architecture quality by itself |

## `Inkling-2-Mini` `3,068`-Item Capability Suite

Implemented in [`src/archlab/evaluation/inkling_capability_ladder.py`](../../src/archlab/evaluation/inkling_capability_ladder.py):

- **Math (`6` panels)**: `gsm8k`, `math500`, `aime25`, `aime26`, `hmmt_feb_25`, `math_tir` (symbolic verification via `math_verify` + sandboxed `run_python`).
- **Multimodal (`3` panels)**: `docmatix_eval` (v2 declarative F1/key-recall), `visual_arc_eval` (exact 2D integer grid), `chart_visual_math_eval` (direct + Python TIR).
- **Tool Use (`2` panels)**: `nemotron_funccall_eval` (schema + canonical argument match), `workplace_27tool_eval` (interactive up-to-6-step `WorkplaceEpisode` final DB state match via NeMo Gym).
- **Strict Retention (`3` panels)**: `gpqa_diamond`, `mbpp` (Python unit tests), `ifeval` (official `lm_eval` strict checker).
- **Formal-Papers (`3` panels, `139` unseen items across `15` disjoint families)**: `formal_papers_v2_anchor_eval` (`19`), `formal_papers_expanded_eval` (`72`), `formal_papers_hard_eval` (`48`) — all kernel-checked with pinned **Lean `4.36.0`** (`sorryAx` and custom-axiom audit; [`reference/lean-reward.md`](../reference/lean-reward.md)).

Report truncation, parse failures, and repetition loops separately. For paired comparisons, report both gains (`0→1`) and regressions (`1→0`) with problem-level bootstrap intervals.

## Comparative protocol

Keep example IDs, prompt rendering, verifier code, decoding settings, token budgets, and model identities matched across compared checkpoints. Do not relax acceptance bounds or skip failed checks during promotion.

**Next:** [Results](Results.md) · [Data and Provenance](Data-and-Provenance.md)
