# Runtime and Backends

Core architecture research and pretraining execute on a single unified **pure-TileLang `0.1.15` + ATen/CUDA** backend (optional `torch.compile(..., backend="aot_eager")`, zero Triton/Inductor/CUTLASS `load_inline`/FlashAttn/FLA in core modules). Package-backed RL uses pinned `third_party/verl` with Megatron Core / Transformer Engine where declared.

| Component | Role | Key Verified Evidence |
| --- | --- | --- |
| TileLang `0.1.15` + ATen/CUDA | Attention, delta, quantization (SM103 NVFP4/MXFP8), and `Inkling-2-Mini` decode kernels | 8× B300 parity vs Nanoarch ([`NANOARCH_TRAINING_MFU.md`](../NANOARCH_TRAINING_MFU.md)); `3.03×` CUDA-Graph decode (`max_abs_diff = 0.0`) |
| `third_party/verl` | `CISPO` policy loss (`compute_policy_loss_cispo`), RL orchestration, rollout contracts, monitoring | `Inkling-2-Mini` Waves 1–6 (`recipes/rl/README.md`) |
| Megatron Core / Transformer Engine | Distributed training for package-backed `verl` RL/SFT contracts | Model construction, optimizer grouping, restart, and distributed parity gates ([`TRAINING.md`](../TRAINING.md)) |
| Lean `4.36.0` + `PaperLib` | Kernel-verified formal theorem-proving reward | `lean_reward.py` transitive `sorryAx` and axiom audit ([`reference/lean-reward.md`](../reference/lean-reward.md)) |
| `llama.cpp` + Ollama `>= 0.40.18` | Lossless BF16 GGUF serving (`inkling2_loop` + `inkling2v` `mmproj`) | `v0.40.25` verified `82/100` across all 16 panels & 5 Lean `4.36.0` kinds |

Use the validated container's PyTorch, CUDA, NCCL, Transformer Engine, and Megatron packages; record versions and upstream revisions rather than vendoring them. Hardware is NVIDIA B300 (even when NVML labels it `L20D`). Reference dense BF16 peak: `2.25e15` FLOP/s per B300.

## Parallelism & Legacy Boundary

DP replicates data lanes; TP splits tensors; PP splits layers; CP splits context; EP partitions experts (`recipes/pretrain/inkling2_mini_ep8_placement_v1.json` calibrates EP8 placement for `Inkling-2-Mini`). Measure end-to-end throughput alongside learner-only MFU.

Legacy AutoModel execution, Miles RL, SGLang prototype launch paths, and Triton/FA4 kernels are retired; see [Code Map](Code-Map.md) and [Results](Results.md).
