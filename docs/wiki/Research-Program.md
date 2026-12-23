# Research Program

**Question:** Which architectural mechanisms and post-training recipes improve verifiable capability per unit of training and inference cost?

## How the scope progressed

| Stage | Work |
| --- | --- |
| Component screens (Aug 2026) | Frozen small-model architecture grid, paired seeds, backend comparison |
| Pretrained adaptation (Sep–Oct 2026) | Limite normal vs 2-simplicial SFT and agentic conversion |
| Unified pure-TileLang suite (Nov–Dec 2026) | `inkling2`, `looped_moe`, `untied_moe`, `glm5_loop`, `limite`, `HeadwiseMuon`, SM103 NVFP4/MXFP8, 8× B300 MFU parity vs Nanoarch |
| `Inkling-2-Mini` multi-domain RLVR (Dec 2026) | Full-parameter constant-LR `CISPO` (`third_party/verl`) across Math, Multimodal, 27-Tool Workplace, Lean `4.36.0` `formal-papers`, and `MBPP`, plus `3.03×` B300 CUDA-Graph decode and lossless BF16 Ollama serving |

## What we vary

| Axis | Examples |
| --- | --- |
| Model mechanism | Looped MoE, `LoopWeave`/EDC, `BlockAttentionResidual`, `ShortConvolution`, `RelativeLogits`, Async Attention, `2-Simplicial`, `Triadic-GDN`, `DSA`, `mHC` |
| Optimizer & precision | `HeadwiseMuon`, `MasterAdamW`, `nvfp4-4bit`, `mxfp8`, `bf16` |
| Post-training recipe | On-policy thinking-prefixed SFT, constant-LR `CISPO`, `--no-deep-efficiency-bonus`, active group calibration, domain replay |
| Execution | Pure TileLang `0.1.15`, lazy CUDA Graphs, static `B*S = 8,192` batching, calibrated EP8 placement |
| Evaluation | Held-out CE/BPB, `2,929`-item Repaired Ladder v2, `139`-item unseen Lean `4.36.0` `formal-papers`, lossless BF16 Ollama verification |

Declare each changed axis explicitly. Kernel speed, lower prediction loss, and verified task accuracy are separate findings.

**Next:** [Experiment Design](Experiment-Design.md) · [Results](Results.md) · [Code Map](Code-Map.md)
