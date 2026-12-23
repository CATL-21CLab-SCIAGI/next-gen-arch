# Architecture Reference

All maintained model families execute on a single unified pure-TileLang `0.1.15` + ATen/CUDA backend (with optional `torch.compile(..., backend="aot_eager")`, and zero CUTLASS `load_inline`, Inductor, Triton, FlashAttn, or FLA dependencies in core modules).

- **Shared components**: [`src/archlab/architectures/components.py`](../src/archlab/architectures/components.py)
- **Pure-TileLang kernels**: [`tilelang_ops.py`](../src/archlab/architectures/tilelang_ops.py), [`tilelang_quant.py`](../src/archlab/architectures/tilelang_quant.py), [`tilelang_attention.py`](../src/archlab/architectures/tilelang_attention.py), [`tilelang_delta.py`](../src/archlab/architectures/tilelang_delta.py)
- **Optimizers**: [`src/archlab/optimizers/headwise_muon.py`](../src/archlab/optimizers/headwise_muon.py)
- **Streaming datasets**: [`src/archlab/data/windows.py`](../src/archlab/data/windows.py), [`megatron_mix.py`](../src/archlab/data/megatron_mix.py), [`multimodal.py`](../src/archlab/data/multimodal.py)
- **Pretraining & qualification driver**: [`src/archlab/training/pretrain.py`](../src/archlab/training/pretrain.py) (`archlab-pretrain`)

## Maintained Model Families

| Arch key | Modules / Presets | Key Operators & Components | Precision & Optimizer Support |
| --- | --- | --- | --- |
| `inkling2` | [`inkling2.py`](../src/archlab/architectures/inkling2.py), [`inkling2_vision.py`](../src/archlab/architectures/inkling2_vision.py), [`inkling2_decode.py`](../src/archlab/architectures/inkling2_decode.py): `r0-loop`..`r4-mini`, `matched-1b`, `matched-2b`, `inkling-2-mini`, `tml-d24-varloop` | 24-layer looped MoE (`core_start=6, core_end=18, num_passes=3`, `48` layer visits/token, `8/128` routed experts), `BlockAttentionResidual`, `ShortConvolution` / `DynamicShortConvolution`, `RelativeLogits` + attention sinks, `Rank64Controller`, `CrossPassLoopLayer`, `VarLoop`, `LoomMatrixStream`, 23-layer ViT + `inkling2v` projector (`318.3M`), optional Async Attention (`s=(n,m)`), optional `2-Simplicial` / `Triadic-GDN`, EP8 + SM103 NVFP4/MXFP8 loading, lazy CUDA-Graph `Inkling2DecodeEngine` (`splits == 1` fast path, `branchless_tau`), lossless BF16 `llama.cpp`/Ollama `inkling2_loop` export compatibility | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `looped_moe` | [`looped_moe.py`](../src/archlab/architectures/looped_moe.py): `111-a/b`, `222-a/b`, `333-a/b` | Tied recursive bank MoE (`LoopedSparseMoe*`), `LoopWeave` (EDC temporal weighting over `LoopVisitHistory`), `VisitGains`, `GatedInputInjection`, `RMSTokenGate`, `LoomMatrixStream`, EOT doc-masking, optional `2-Simplicial` / GQA-native `Triadic-GDN` | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `untied_moe` | [`looped_moe.py`](../src/archlab/architectures/looped_moe.py): `r0-222`, `r1-small`, `r2-1b`, `r3-2b`, `r4-mini` | Non-looped hybrid global/sliding GQA + `SparseMoeBlock` + `SwiGLUMlp` shared expert, weighted QK-norm + RoPE (`tl_weighted_qk_norm_rope`), optional higher-order attention | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `glm5_loop` | [`glm5.py`](../src/archlab/architectures/glm5.py): `glm5-r1-small`, `glm5-r1-loop`, `glm5-4.7-flash` | Multi-Head Latent Attention (`MultiLatentProjection`), shared cross-layer / cross-loop DSA (`NativeSparseConversion` + `PooledSparseIndexer`), Sinkhorn `ManifoldHyperConnection` (mHC), `GlmLoopResidualGate`, EP8 MoE, streaming MTP auxiliary head, optional `gradient_checkpointing` | `nvfp4-4bit`, `mxfp8`, `bf16`; `MasterAdamW`, `MasterHeadwiseMuon` |
| `limite` | [`limite.py`](../src/archlab/architectures/limite.py), [`limite_conversion.py`](../src/archlab/architectures/limite_conversion.py) | Compressed (`gqa-kv1`, `mha-kv10`, `mla-kv-r64/128/256` via `regroup_kv_heads` + `joint_kv_svd`) & expanded (`gdn`, `kda`, `dsa`, `csa`, `hca`, `swa`) conversions plus `normal`, `simplicial`, `triadic`, `hybrid-*`; preserves native Limite FFNs (`ffn_compensation_parameters = 0`) | `bf16`, `mxfp8`, `nvfp4-4bit` (`apply_limite_quantization`); optional `aot_eager` block compilation |

## `Inkling-2-Mini` Serving & Inference Compatibility

Promoted `Inkling-2-Mini` checkpoints export standard `Inkling2LoopForConditionalGeneration` BF16 Hugging Face shards (`1,116` keys, identical key layout to the dequantized official base checkpoint) with `config.json`, `chat_template.jinja`, `processor_config.json`, and tokenizer files:

- **In-repo decode engine**: [`inkling2_decode.py`](../src/archlab/architectures/inkling2_decode.py) provides lazy CUDA-Graph capture, `splits == 1` attention fast path, and branchless `tau` (`3.03×` faster than eager decode on NVIDIA B300 at `B=128, ctx=1024`, `max_abs_diff = 0.0`).
- **GGUF / Ollama serving**: `ggml-org/llama.cpp` (`conversion/inkling2.py`) converts BF16 `Inkling2LoopForConditionalGeneration` directly to `inkling2_loop` text GGUF + `inkling2v` vision `mmproj` GGUF for Ollama `>= 0.40.18` (`RENDERER inkling2`, `PARSER inkling2`, native `completion`, `vision`, `tools`, and `thinking` levels).

## Optimizers, Data Streams, and Hardware Accounting

- **Optimizers (`archlab.optimizers`)**: `HeadwiseMuon` applies 8 fast + 2 stabilization Newton-Schulz iterations (`orthogonalized_direction`) row-block-wise per attention head on `qkv_proj`/`q_proj`/`k_proj`/`v_proj` and full-matrix on trunk 2D layers (optionally 3D local experts via `--muon-experts`), keeping embeddings, unembedding heads, routers, normalization scales, `LoomMatrixStream`, `LoopWeave`, `VisitGains`, `mHC`, and `_no_weight_decay` tensors in `AdamW` via `MasterHeadwiseMuon`. Bulk BF16/FP32 casting uses `tl_multi_tensor_cast`, with EP-aware global norm clipping (`_clip_master_grads`) and quantization cache invalidation (`bump_optim_step_version`).
- **Datasets (`archlab.data.windows` / `megatron_mix`)**: `ManifestStreamWindows` streams pinned GPT-2 token datasets (`mcore-fineweb-gpt2-stream-v1`, e.g., Dolma3) deterministically with per-rank slicing, shard SHA-256 caching, and `compute_doc_ids` EOT resets; `MegatronMixWindows`, `BinShardWindows`, and `ParquetWindows` handle multi-source pretraining mixes, binary shards, and RL/SFT corpora.
- **FLOP / MFU accounting**: Training MFU uses the dense BF16 reference of `2.25e15` FLOP/s per NVIDIA B300 (half of the sparse peak in NVIDIA's Blackwell Ultra datasheet) and times training steps after warmup. See [Training MFU against Nanoarch](NANOARCH_TRAINING_MFU.md) for per-variant B300 measurements and scope.

Shared parameters retain matched initialization; variant-only initialization uses a private RNG. Construction, optimizer grouping, checkpointing, and distributed parity require their own qualification gates.

[Code map](wiki/Code-Map.md) · [Experiment contracts](EXPERIMENT_CONTRACTS.md) · [Retired historical docs](../docs/README.md#versioned-records--retired-docs)
