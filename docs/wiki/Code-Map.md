# Code Map

Project Python lives in `src/archlab`. The distribution is `next-gen-arch`; imports use `archlab`.

| Directory | Owns |
| --- | --- |
| `architectures/` | Pure-TileLang `0.1.15` models (`inkling2`, `inkling2_vision`, `inkling2_decode`, `looped_moe`, `glm5`, `limite`), TileLang attention/delta/quant kernels, and numerical references |
| `optimizers/` | `HeadwiseMuon`, `MasterHeadwiseMuon`, `MasterAdamW` |
| `training/` | `pretrain` (`archlab-pretrain`), `inkling_posttrain` (SFT & `CISPO` RLVR), `expert_placement`, `transplant`, `storage`, `dlc_sandbox`, and thin `verl` launchers |
| `evaluation/` | `inkling_capability_ladder` (`3,068`-item suite), `lean_reward` (Lean `4.36.0` kernel checker), `inkling_workplace_env` (27-tool simulator), `inkling_verifiers`, `publication_audit` |
| `data/`, `preprocessing/` | `ManifestStreamWindows`, `MegatronMixWindows`, `multimodal`, `inkling_posttrain_data`, `inkling_formal*`, dataset manifests and provenance |
| `megatron/` | Native Limite & looped-MoE bridges for `verl`'s Megatron engine |
| `reporting/`, `tracking/`, `storage/`, `serving/`, `qualification/`, `prompts/` | Evidence readers, metrics, verified OSS operations, serving utilities, numerical checks, reusable prompts |
| `third_party/verl/` | Pinned upstream trainer, `CISPO` policy loss, rollout contracts, and monitoring |

## Maintained execution

- **Pretraining & conversion**: `archlab-pretrain` (`recipes/pretrain/`).
- **`Inkling-2-Mini` SFT & `CISPO` RLVR**: `python -m archlab.training.inkling_posttrain` and `python -m archlab.evaluation.inkling_capability_ladder` (`recipes/rl/README.md`, `recipes/sft/README.md`).
- **Package-backed `verl` RL**: `archlab resolve`, `archlab qualify`, and `archlab train` ([`docs/TRAINING.md`](../TRAINING.md)).

Architecture modules stay independent of trainers and optimizers. TileLang owns every project-owned kernel; Megatron distributes upstream `verl` workloads where declared.

## Retirement boundary

All retired files are preserved locally with SHA-256 manifests under ignored `.legacy/`. Maintained code never imports `.legacy/`.

- **`2026-10-17` (`.legacy/20261017-execution-retirement/`)**: obsolete AutoModel Qwen/DeepSeek trainers, custom warmup/math-eval queues, old campaign watchers.
- **`2026-11-01` (`.legacy/20261101-code-compact/`)**: unused request-file controllers, watchers, and shims.
- **`2026-11-02` (`.legacy/20261102-tilelang-only/`)**: speedrun, Megatron scratch pretraining, Qwen3.8/DeepSeek-V4.1 scratch stacks, dormant model families, FA4/Triton kernels, and `cute-triadic-gdn`.
- **`2026-12-23` (`.legacy/20261223-docs-retirement/`)**: 38 tracked obsolete August–October 2026 top-level reports (`DEEPSEEK_V41_*`, `QWEN38_*`, and superseded backend/RL notes), 8 local gitignored stragglers, and pre-rewrite snapshots of visible README/Wiki/recipe files.

[Browse source](../../src/archlab) · [Browse recipes](../../recipes)
