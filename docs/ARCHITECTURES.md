# Architecture reference

**Scope:** project research implementations. Paper links identify the motivating mechanism, not equivalence to an author's complete model.

## Frozen component grid

| Manifest ID | Family | Controlled change | Primary reference |
| --- | --- | --- | --- |
| `baseline` | `sota_pool` | shared full-attention baseline | [nanochat](https://github.com/karpathy/nanochat) |
| `engram` | `engram` | hashed n-gram memory injected at selected layers | [Engram paper](https://arxiv.org/abs/2601.07372), [reference repository](https://github.com/deepseek-ai/Engram) |
| `kda` | `kimi_kda` | KDA recurrent mixer with periodic global attention | [KDA paper](https://arxiv.org/abs/2510.26692) |
| `dsa` | `deepseek_dsa` | learned top-k token selection | [DSA paper](https://arxiv.org/abs/2512.02556) |
| `attnres` | `kimi_attnres` | block attention residual routing across depth | [Attention Residuals](https://arxiv.org/abs/2603.15031) |
| `mhc` | `mhc` | multi-stream hyper-connections with Sinkhorn mixing | [mHC paper](https://arxiv.org/abs/2512.24880) |
| `gated-attention` | `sota_pool` | learned gate on attention output | [Gated Attention](https://arxiv.org/abs/2505.06708) |
| `situ-glu` | `frontier_pool` | SiTU-GLU feed-forward activation | [Kimi K3](https://arxiv.org/abs/2607.24653) |
| `inkling-relative-attention` | `frontier_pool` | learned relative-position attention term | [Inkling](https://thinkingmachines.ai/news/introducing-inkling/) |
| `glm-mla` | `frontier_pool` | MLA-style projections split for Muon | [GLM-5](https://arxiv.org/abs/2602.15763) |
| `xielu` | `sota_pool` | xIELU activation | [xIELU](https://arxiv.org/abs/2411.13010) |
| `qwen-gdn` | `frontier_pool` | gated delta-network recurrent mixer | [Qwen3.5 technical report](https://qwen.ai/blog?id=qwen3.5) |
| `inkling-sconv-kv` | `frontier_pool` | depthwise short convolution on K/V | [Inkling](https://thinkingmachines.ai/news/introducing-inkling/) |
| `inkling-sconv-residual` | `frontier_pool` | depthwise short convolution on residual stream | [Inkling](https://thinkingmachines.ai/news/introducing-inkling/) |
| `partial-rope-25` | `frontier_pool` | RoPE on one quarter of head dimensions | controlled partial-RoPE ablation |
| `kimi-k3-kda-update` | `kimi_kda` | Kimi K3 update/gating recipe | [Kimi K3](https://arxiv.org/abs/2607.24653) |

## Later model-specific work

| Family | Mechanisms | Record |
| --- | --- | --- |
| Qwen Flash-Next | GDN/global attention, MoE, residual streams and PLE | [Backbone reference](QWEN38_NEXT_BACKBONE_VARIANTS.md) |
| Simplicial attention | Joint softmax over causal key pairs; exact and linearized variants | [Qwen pilot](SIMPLICIAL_DSW_EXPERIMENTS.md), [DeepSeek design](DEEPSEEK_V41_GLOBAL_SIMPLICIAL_MATH.md) |
| Pretrained adapters | Independent branches at explicit residual boundaries | [Qwen](PRETRAINED_QWEN_NEXT_SIMPLICIAL.md), [DeepSeek control](DEEPSEEK_V41_NORMAL_CONTROL.md) |

## Implementation limits

- The historical DSA quality arm uses top-k masking over dense SDPA; it does not demonstrate sparse-kernel speed.
- Engram's trainable tables count toward parameters and scaling budgets.
- mHC numerical failures remain part of the result.
- Relative-attention results describe the tested implementation and short context.
- Throughput compares recorded research implementations, not each mechanism's best possible kernel.

## Unified pure-TileLang pretraining & conversion families

All custom pretraining and continual-conversion models execute on a single pure-TileLang `0.1.15` + ATen/CUDA backend (with optional `torch.compile(..., backend="aot_eager")`, and zero CUTLASS `load_inline`, Inductor, Triton, FlashAttn, or FLA dependencies in core modules). Shared components live in [`components.py`](../src/archlab/architectures/components.py), kernels in [`tilelang_ops.py`](../src/archlab/architectures/tilelang_ops.py), [`tilelang_quant.py`](../src/archlab/architectures/tilelang_quant.py), [`tilelang_attention.py`](../src/archlab/architectures/tilelang_attention.py), and [`tilelang_delta.py`](../src/archlab/architectures/tilelang_delta.py), optimizers in [`headwise_muon.py`](../src/archlab/optimizers/headwise_muon.py), streaming dataset loaders in [`windows.py`](../src/archlab/data/windows.py), and unified execution/qualification in [`pretrain.py`](../src/archlab/training/pretrain.py) (`archlab-pretrain`).

| Arch key | Modules / Presets | Key operators & components | Precision & Optimizer support |
| --- | --- | --- | --- |
| `inkling2` | [`inkling2.py`](../src/archlab/architectures/inkling2.py): `r0-loop`..`r4-mini`, `matched-1b`, `matched-2b`, `inkling-2-mini`, `tml-d24-varloop` | `BlockAttentionResidual`, `ShortConvolution` / `DynamicShortConvolution`, `RelativeLogits` + attention sinks, `Rank64Controller`, `CrossPassLoopLayer`, `VarLoop`, `LoomMatrixStream`, optional `2-Simplicial` / `Triadic-GDN`, `SparseMoeBlock` (EP8 + SM103 NVFP4/MXFP8 checkpoint loading) | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `looped_moe` | [`looped_moe.py`](../src/archlab/architectures/looped_moe.py): `111-a/b`, `222-a/b`, `333-a/b` | Tied recursive bank MoE (`LoopedSparseMoe*`), `LoopWeave` (EDC temporal weighting over `LoopVisitHistory`), `VisitGains`, `GatedInputInjection`, `RMSTokenGate`, `LoomMatrixStream`, EOT doc-masking, optional `2-Simplicial` / GQA-native `Triadic-GDN` | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `untied_moe` | [`looped_moe.py`](../src/archlab/architectures/looped_moe.py): `r0-222`, `r1-small`, `r2-1b`, `r3-2b`, `r4-mini` | Non-looped hybrid global/sliding GQA + `SparseMoeBlock` + `SwiGLUMlp` shared expert, weighted QK-norm + RoPE (`tl_weighted_qk_norm_rope`), optional higher-order attention | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `glm5_loop` | [`glm5.py`](../src/archlab/architectures/glm5.py): `glm5-r1-small`, `glm5-r1-loop`, `glm5-4.7-flash` | Multi-Head Latent Attention (`MultiLatentProjection`), shared cross-layer / cross-loop DSA (`NativeSparseConversion` + `PooledSparseIndexer`), Sinkhorn `ManifoldHyperConnection` (mHC), `GlmLoopResidualGate`, EP8 MoE, streaming MTP auxiliary head (`num_nextn_predict_layers`), optional `gradient_checkpointing` | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `limite` | [`limite.py`](../src/archlab/architectures/limite.py) + [`limite_conversion.py`](../src/archlab/architectures/limite_conversion.py) | Compressed (`gqa-kv1`, `mha-kv10`, `mla-kv-r64/128/256` via `regroup_kv_heads` + `joint_kv_svd`) & expanded (`gdn`, `kda`, `dsa`, `csa`, `hca`, `swa`) conversions plus `normal`, `simplicial`, `triadic`, `hybrid-*`; preserves native Limite FFNs (`ffn_compensation_parameters = 0`) | `bf16`, `mxfp8`, `nvfp4-4bit` (`apply_limite_quantization`); optional `aot_eager` block compilation |

### Optimizers, Data Streams, and Hardware Accounting

- **Optimizers (`archlab.optimizers`)**: `HeadwiseMuon` applies 8 fast + 2 stabilization Newton-Schulz iterations (`orthogonalized_direction`) row-block-wise per attention head on `qkv_proj`/`q_proj`/`k_proj`/`v_proj` and full-matrix on trunk 2D layers (and optionally 3D local experts via `--muon-experts`), while keeping embeddings, unembedding heads, routers, normalization scales, `LoomMatrixStream`, `LoopWeave`, `VisitGains`, `mHC`, and `_no_weight_decay` tensors in `AdamW` via `MasterHeadwiseMuon`. Bulk BF16/FP32 casting uses `tl_multi_tensor_cast`, with EP-aware global norm clipping (`_clip_master_grads`) and weight quantization cache invalidation (`bump_optim_step_version`).
- **Datasets (`archlab.data.windows`)**: `ManifestStreamWindows` streams teammates' pinned GPT-2 token datasets (`mcore-fineweb-gpt2-stream-v1`, e.g., Dolma3 3.18B) deterministically with per-rank slicing, shard SHA verification cached in `~/.cache/archlab/stream_sha256_cache.json`, and `compute_doc_ids` EOT document-boundary resets; `BinShardWindows` and `ParquetWindows` handle GPT-2 binary shards and RL/SFT solution parquet corpora (`compensation_parameters = 0`).
- **FLOP / MFU accounting**: Reported MFU uses `2.25e15` BF16 FLOP/s per B300 GPU (`B300_BF16_PEAK`), excluding initialization, validation, and OSS checkpoint I/O from `training_mfu` while reporting full-run `overall_mfu`.

Shared parameters retain matched initialization; variant-only initialization uses a private RNG. Backend construction, optimizer grouping, checkpointing and distributed behavior require their own gates.

[Code map](wiki/Code-Map.md) · [Experiment design](EXPERIMENT_CONTRACTS.md)
