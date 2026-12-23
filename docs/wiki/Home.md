# Next-Gen Architecture Lab

Architecture research, unified pure-TileLang pretraining, and multi-domain RLVR post-training on NVIDIA B300 GPUs.

## Start here

| Your goal | Read |
| --- | --- |
| Understand the research | [Research Program](Research-Program.md) |
| Find the code to change | [Code Map](Code-Map.md) |
| Design a comparison | [Experiment Design](Experiment-Design.md) |
| Select runtime & kernels | [Runtime and Backends](Runtime-and-Backends.md) |
| Prepare or resume a run | [Runbook](Runbook.md) |
| Check datasets & Lean `4.36.0` provenance | [Data and Provenance](Data-and-Provenance.md) |
| Compare capabilities & formal verifiers | [Evaluation](Evaluation.md) |
| Review latest results (`Inkling-2-Mini` Waves 1–6 & B300 MFU) | [Results](Results.md) |
| Compare Limite normal and 2-simplicial | [Limite SFT comparison](Limite-SFT-Comparison.md) |
| Join the project | [Contributing](Contributing.md) |

## Active research tracks

| Track | Scope |
| --- | --- |
| Pure-TileLang architectures | `inkling2` (looped MoE + ViT + async attention), `looped_moe` (TrainNova), `untied_moe`, `glm5_loop`, `limite` on pure TileLang `0.1.15` + SM103 NVFP4/MXFP8 |
| Optimizers & data | `HeadwiseMuon` / `MasterHeadwiseMuon`, `MasterAdamW`, `ManifestStreamWindows` / `MegatronMixWindows` |
| `Inkling-2-Mini` RLVR post-training | Constant-LR `CISPO` (`third_party/verl`) across Math, Multimodal (ARC / Docmatix / Chart), Tool Use (`WorkplaceEnv` 27-tool + Nemotron), Lean `4.36.0` `formal-papers`, and `MBPP` coding |
| Inference & serving | Lazy CUDA-Graph `Inkling2DecodeEngine` (`3.03×` B300 speedup) and lossless BF16 `llama.cpp`/Ollama `v0.40.25` serving |

## Where information belongs

- **Wiki (`docs/wiki/`):** navigation, methods, decisions, and concise summaries.
- **Repository:** executable code, portable recipes, tests, and compact versioned evidence.
- **Ignored `results/` and OSS storage:** checkpoints, datasets, detailed per-item receipts, and live state.

Start with the [repository](../../README.md). Dated reports are snapshots; check run receipts for live state.
