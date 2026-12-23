# Next-Gen Architecture Lab

Controlled architecture research, unified pure-TileLang pretraining, and multi-domain RLVR post-training on NVIDIA B300 GPUs.

[中文研究愿景](https://catl-21clab-sciagi.github.io/next-gen-arch/zh/) · [Research wiki](docs/wiki/Home.md) · [Recorded results](docs/RESULTS.md) · [Architectures](docs/ARCHITECTURES.md) · [Training](docs/TRAINING.md)

## Structure

- `src/archlab/architectures`: unified pure-TileLang `0.1.15` (+ ATen/CUDA) model definitions, vision towers, decode engines, and SM103 NVFP4/MXFP8 quantization (`inkling2`, `inkling2_vision`, `inkling2_decode`, `looped_moe`, `untied_moe`, `glm5_loop`, `limite`).
- `src/archlab/optimizers`: `HeadwiseMuon` (`orthogonalized_direction`, `HeadwiseMuon`, `MasterHeadwiseMuon`) and FP32-master `MasterAdamW`.
- `src/archlab/training`: typed experiment contracts, `pretrain` CLI (`archlab-pretrain`), `inkling_posttrain` (full-parameter SFT and `CISPO` RLVR via `third_party/verl`), `transplant`, and thin `verl` launchers.
- `src/archlab/evaluation`: `inkling_capability_ladder` (`3,068`-item multi-domain suite), `lean_reward` (pinned Lean `4.36.0` kernel verifier), `inkling_workplace_env` (27-tool interactive simulator), and `publication_audit`.
- `src/archlab/data`: reproducible dataset indexes, verified streaming window loaders (`ManifestStreamWindows`, `BinShardWindows`, `ParquetWindows`, `MegatronMixWindows`), and multimodal/RLVR data builders.
- `recipes/`: portable contracts for `pretrain/`, `sft/`, `rl/`, `transplant/`, and `eval/`.
- `scripts/`: data staging, Lean `4.36.0` runtime setup, pinned upstream patches, and distribution checks.
- `tests/`: domain-aligned CPU tests and GPU/deployment probes in `tests/integration`.
- `third_party/verl`: pinned XiaomiMiMo trainer, `CISPO` policy loss, rollout contracts, and monitoring.

Core architecture research and pretraining execute on a single unified pure-TileLang `0.1.15` + ATen/CUDA backend (with optional `torch.compile(..., backend="aot_eager")`, and zero Triton, Inductor, CUTLASS `load_inline`, or FlashAttn dependencies in core modules). Megatron Core / Transformer Engine distribute upstream `verl` RL/SFT workloads where declared. GPU support requires construction, numerical, optimizer, checkpoint, and distributed evidence for the actual model/backend combination.

## Primary Workflows

### 1. Unified Pure-TileLang Pretraining & Conversion

Portable pretraining contracts live in [`recipes/pretrain/`](recipes/pretrain/). Run qualification or training with `archlab-pretrain`:

```bash
archlab-pretrain --arch looped_moe --preset 222-b --qualify
```

See [Architecture reference](docs/ARCHITECTURES.md) for model families and [Training MFU against Nanoarch](docs/NANOARCH_TRAINING_MFU.md) for 8× B300 measurements (`7.260%` sustained Inkling-2-Mini EP8 MFU, `20.125%` TrainNova 2:2:2 B, `31.270%` Untied Nova MoE R2, `32.948%` Limite-1B).

### 2. `Inkling-2-Mini` Multi-Wave RLVR Post-Training & Serving

Full-parameter `CISPO` RLVR and on-policy multimodal SFT for `Inkling-2-Mini` (`26.4B` total / `5.4B` active 3-pass looped MoE + `318.3M` 23-layer ViT) run on 4× NVIDIA B300 through `archlab.training.inkling_posttrain` and `archlab.evaluation.inkling_capability_ladder` (see [`recipes/rl/README.md`](recipes/rl/README.md) and [`recipes/sft/README.md`](recipes/sft/README.md)):

- **Current promoted champion (`wave5_upd_0012`)** across `3,068` held-out items (`2,929` Repaired Ladder v2 + `139` unseen Lean `4.36.0` `formal-papers`):
  - **Formal-Papers (`139` unseen items)**: `0.7876 → 0.9815` (`strict_unwrapped = 0.9784`, `megatheorem_count = 0`)
  - **3-Domain Macro (Math / MM / Tool)**: `0.6487 → 0.7209` (`math = 0.8702`, `mm = 0.5324`, `tool = 0.7600`)
  - **Strict Retention Macro** (GPQA / MBPP / official strict IFEval): `0.6746 → 0.8391`
  - **Global truncation / repetition loop**: `17.28% → 4.34%` / `4.57% → 1.53%`
  - **Paired vs Base (`3,068` items)**: `+283` gains vs `-54` losses (`+229` net)
- **Runtime optimizations (`4× B300`)**: lazy CUDA-Graph decode with `splits == 1` fast path (`3.03×` faster: `803.7 → 2,437.7 tok/s` at `B=128, ctx=1024`) and static `B*S = 8,192` batched `old_log_probs`/`CISPO` (`2.39×` faster).
- **Lossless BF16 serving**: converts cleanly with `llama.cpp` `conversion/inkling2.py` (`inkling2_loop` + `inkling2v` `mmproj`) into Ollama `>= 0.40.18` (`v0.40.25` verified `82/100` across all 16 panels and 5 Lean `4.36.0` task kinds).

### 3. Package-Backed `verl` RL Contracts

Initialize the pinned submodule and apply the declared [upstream patches](docs/TRAINING.md#upstream-patches):

```bash
git submodule update --init --recursive third_party/verl
```

Resolve, qualify, and launch typed RL contracts with the thin CLI documented in [Training](docs/TRAINING.md):

```bash
archlab resolve recipes/rl/limite_conversion_code.yaml --output "$ARCHLAB_OUTPUT"
```

`qualify` checks admission without launching; `train` requires a verified admission record before delegating execution, rollouts, checkpointing, and monitoring to `verl`.

## Repository Hygiene

Production runs use immutable source snapshots and keep checkpoint/run state under ignored `results/` and configured OSS storage. Superseded launchers, trainers, recipes, and retired documentation are preserved with SHA-256 manifests under ignored `.legacy/` (most recently `.legacy/20261223-docs-retirement/`).

[Apache 2.0](LICENSE) · [Attribution](docs/NOTICE.md) · [Citation](CITATION.cff)
