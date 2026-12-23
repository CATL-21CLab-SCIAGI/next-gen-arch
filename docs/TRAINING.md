# Training

The repository supports three active training workflows on NVIDIA B300 GPUs:

1. **Unified pure-TileLang pretraining & conversion** (`archlab-pretrain`)
2. **`Inkling-2-Mini` full-parameter SFT & `CISPO` RLVR** (`archlab.training.inkling_posttrain`)
3. **Package-backed `verl` agentic RL** (`archlab resolve / qualify / train`)

Production runs use immutable source snapshots, keep checkpoints and large datasets on configured OSS storage ([`STORAGE_AND_CHECKPOINTS.md`](STORAGE_AND_CHECKPOINTS.md)), and record small metadata and receipts under ignored `results/`.

## 1. Unified Pure-TileLang Pretraining & Conversion

`src/archlab/training/pretrain.py` drives construction, qualification, distributed training (including EP8 expert placement via `expert_placement.py`), and verified OSS checkpointing (`storage.py`) across `inkling2`, `looped_moe`, `untied_moe`, `glm5_loop`, and `limite`:

```bash
archlab-pretrain --arch looped_moe --preset 222-b --qualify
```

Portable contracts live in [`recipes/pretrain/`](../recipes/pretrain/), including calibrated EP8 placement (`recipes/pretrain/inkling2_mini_ep8_placement_v1.json`) and TrainNova/Inkling/GLM-5/Limite recipes. Sustained 8× B300 measurements against Nanoarch are recorded in [NANOARCH_TRAINING_MFU.md](NANOARCH_TRAINING_MFU.md).

## 2. `Inkling-2-Mini` Full-Parameter SFT & `CISPO` RLVR

[`src/archlab/training/inkling_posttrain.py`](../src/archlab/training/inkling_posttrain.py) runs on-policy `CISPO` RLVR (`third_party/verl`'s `compute_policy_loss_cispo`) and thinking-prefixed multimodal SFT polish for `Inkling-2-Mini` (`26.4B` total / `5.4B` active 3-pass looped MoE + `318.3M` 23-layer ViT) on 4× NVIDIA B300:

- **Calibration (`--mode calibrate_rl`)**: screens candidate prompts with `G=8` on-policy rollouts on the parent checkpoint to harvest non-zero-variance active groups with `0` eval overlap, then balances domain shares across `math`, `multimodal`, `tool_use`, `formal_papers`, and leak-free `mbpp` `coding`.
- **Constant un-annealed LR `CISPO` (`--mode cispo`)**: `run_cispo_mode` applies a strictly constant un-annealed LR (`compute_cosine_lr` applies only to SFT), `clip_ratio_low = 0.2`, `clip_ratio_high = 0.28`, `token-mean` loss aggregation, optional unfrozen ViT (`vit_lr_mult = 0.5`) with structural loops frozen, and `--no-deep-efficiency-bonus` (exempting `math` and `visual_arc_grid` from brevity bonuses so long reasoning chains are not penalized).
- **Verified Lean `4.36.0` reward**: formal-paper proofs (`proof`, `repair`, `trajectory`, `premise`, `formalize`, `counterexample`) are checked against pinned Lean `4.36.0` with transitive `sorryAx` and custom-axiom auditing via [`src/archlab/evaluation/lean_reward.py`](../src/archlab/evaluation/lean_reward.py) ([contract](reference/lean-reward.md)).
- **On-policy multimodal SFT (`--mode build_onpolicy_mm_sft` / `--mode sft`)**: preserves each rollout's exact closed `<|content_thinking|>` prefix (`loss_mask = 0`) and supervises only declarative answer tails + self-replay anchors so multimodal polish aligns with the model's thinking-turn initiation prior.
- **4× NVIDIA B300 runtime optimizations**:
  - `Inkling2DecodeEngine` lazy CUDA-Graph capture + `splits == 1` attention fast path + `branchless_tau`: **`3.03×` faster** (`159.26 -> 52.51 ms/step`, `803.7 -> 2,437.7 tok/s` at `B=128, ctx=1024`, `max_abs_diff = 0.0`).
  - Unified per-slot-capped wave rollout, stratified rank assignment, cross-rank LPT active-group balancing, and static `B*S = 8,192` batched `old_log_probs` / `CISPO` with deduplicated ViT encoding: **`2.39×` faster** learner step (`16.989 -> 7.116 s`, `2.75% -> 6.57%` real / `7.86%` padded MFU).
- **Evaluation & strict promotion gate**: [`src/archlab/evaluation/inkling_capability_ladder.py`](../src/archlab/evaluation/inkling_capability_ladder.py) scores `3,068` held-out items (`2,929` Repaired Ladder v2 across 14 panels + `139` unseen Lean `4.36.0` `formal-papers` items across 15 disjoint families). Candidates must clear unmodified retention, formal-drop, repetition-loop, and 3-domain gain vetoes before exporting `promoted_hf`.
- **Lossless BF16 Ollama serving**: convert `promoted_hf` with `ggml-org/llama.cpp`'s `conversion/inkling2.py` (`--mmproj --outtype bf16` for `inkling2v`, `--outtype bf16` for `inkling2_loop`) and import with `RENDERER inkling2` / `PARSER inkling2` / `REQUIRES 0.40.18` into Ollama `>= 0.40.18`.

See [`recipes/rl/README.md`](../recipes/rl/README.md) (Waves 1–6) and [`recipes/sft/README.md`](../recipes/sft/README.md) (on-policy MM polish).

## 3. Package-Backed `verl` Agentic RL

The typed RL CLI composes portable YAML contracts in `recipes/rl/` over pinned `third_party/verl` defaults and delegates execution, rollout scheduling, checkpointing, and monitoring to `verl`:

```bash
archlab resolve recipes/rl/limite_conversion_code.yaml --output "$ARCHLAB_OUTPUT"
archlab qualify recipes/rl/limite_conversion_code.yaml --output "$ARCHLAB_OUTPUT"
archlab train   recipes/rl/limite_conversion_code.yaml --output "$ARCHLAB_OUTPUT"
```

- `qualify` writes an immutable v2 admission record covering package identity, data integrity, model lineage, numerical parity, checkpoint/optimizer restart, stock Ray startup, matched learner throughput, and a real-policy learning-signal probe.
- `train` reuses GPU admission evidence only when configuration, source, upstream patches, runtime, model, and data hashes match exactly.
- See [OPERATIONS.md](OPERATIONS.md) for attempt ownership and continuation rules, and [LIMITE_AGENTIC_CONVERSION.md](LIMITE_AGENTIC_CONVERSION.md) for the Limite conversion contract.

### Upstream Patches

A fresh `third_party/verl` submodule checkout requires the local patch sets under:

- [`scripts/patches/verl/README.md`](../scripts/patches/verl/README.md)
- [`scripts/patches/uni-agent/README.md`](../scripts/patches/uni-agent/README.md)
- [`scripts/patches/mimoagent/README.md`](../scripts/patches/mimoagent/README.md)

Apply each set to its pinned checkout in numbered order. Admission checks patch-file hashes and the full diff against [`docs/upstreams.json`](upstreams.json).

### CPU-DLC Rootless Sandbox Backend

When external E2B pools refuse capacity, `archlab.training.dlc_sandbox.DLCEnvironment` serves the MiMo environment contract from CPU pods using rootless user/mount/pid/network namespaces (`userxattr` overlay + tmpfs upper layer, loopback-only network, digest-verified exported root filesystems). Set `ARCHLAB_DLC_SANDBOX_POOL` to the pool announcement directory.

### Numerical, Restart, and Throughput Gates

| Check | Required Bound |
| --- | --- |
| Initial weights, forward outputs, exported weights | Exact |
| Restored model, FP32 master weights, Adam moments, scheduler, RNG | Exact |
| Backward gradients | Relative L2 diff ≤ 1% global, ≤ 2% per block; cosine ≥ 0.999 |
| Next-update weights after restart | Relative L2 diff ≤ `1e-5` global, ≤ `1e-4` per block |
| Next-update direction & magnitude | Cosine ≥ 0.999; norm ratio in `[0.98, 1.02]` |
| Matched learner throughput gate | Slowdown ratio ≤ `1.20` vs `ARCHLAB_THROUGHPUT_BASELINE` |

FLOP/MFU accounting uses **2.25 PFLOP/s dense BF16 per NVIDIA B300** (half the sparse Blackwell Ultra datasheet peak). Learner-only MFU excludes rollout generation and CPU tool/verifier latency; report both `train_mfu_pct` and end-to-end `overall_mfu_pct` separately.
