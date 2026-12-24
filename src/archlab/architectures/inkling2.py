"""Native Inkling-2-Mini & looped EP8 block-scaled MoE architecture implementation."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from archlab.architectures import tilelang_quant as _tlq
from archlab.architectures.components import (
    BlockAttentionResidual,
    CrossPassLoopLayer,
    DynamicShortConvolution,
    L2Clip,
    LoomMatrixStream,
    LoomMatrixVisit,
    LoopGate,
    NormedEmbedding,
    Rank64Controller,
    RelativeLogits,
    RMSNorm,
    RotaryEmbedding,
    ScaledL2Clip,
    ShortConvolution,
    SparseMoeBlock,
    SwiGLUMlp,
    UnweightedRMSNorm,
    _higher_attn_flags,
    apply_rope_qk,
    apply_visit_gain,
    build_loom_matrix_stream,
    causal_pairs,
    causal_triples,
    current_optim_step_version,
    forward_simplicial_branch,
    forward_triadic_branch,
    init_ep_moe_experts,
    init_triadic_branches,
    update_router_biases,
)
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    NativeInkling2VisionModel,
    init_inkling2_vision_weights,
    vision_model_flops,
)
from archlab.architectures.tilelang_attention import inkling2_attention, inkling2_sparse_attention
from archlab.architectures.tilelang_ops import tl_sigmoid_mul


def _is_plain_bf16_linear(mod: nn.Module) -> bool:
    return type(mod) is nn.Linear and mod.bias is None and mod.weight.dtype == torch.bfloat16


class _FusedAlignedProjectionsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, pad_last: int, *weights: torch.Tensor):
        sizes = tuple(int(w.shape[0]) for w in weights)
        use_cache = _tlq._WEIGHT_CACHE_ACTIVE and not torch.compiler.is_compiling()
        key = (
            ("ink2_fused_proj", _tlq._OPTIM_STEP_VERSION, int(pad_last), tuple((int(w.data_ptr()), int(w._version)) for w in weights))
            if use_cache
            else None
        )
        w_pack = _tlq._WEIGHT_QUANT_CACHE.get(key) if key is not None else None
        if w_pack is None:
            if pad_last > 0:
                pad_w = weights[0].new_zeros((int(pad_last), weights[0].shape[1]))
                w_pack = torch.cat((*weights, pad_w), dim=0)
            else:
                w_pack = torch.cat(weights, dim=0)
            if key is not None:
                _tlq._WEIGHT_QUANT_CACHE[key] = w_pack
        x_2d = x.reshape(-1, x.shape[-1])
        y_2d = torch.mm(x_2d, w_pack.t())
        ctx.save_for_backward(x_2d, w_pack)
        ctx.x_shape = x.shape
        ctx.sizes = sizes
        ctx.pad_last = int(pad_last)
        if pad_last > 0:
            y_2d = y_2d[:, :-int(pad_last)]
        return y_2d.view(*x.shape[:-1], sum(sizes)).split(sizes, dim=-1)

    @staticmethod
    def backward(ctx, *dys):
        x_2d, w_pack = ctx.saved_tensors
        dy_pad = x_2d.new_empty((x_2d.shape[0], w_pack.shape[0]))
        off = 0
        for d, s in zip(dys, ctx.sizes, strict=True):
            if d is None:
                dy_pad[:, off : off + s].zero_()
            else:
                dy_pad[:, off : off + s].copy_(d.reshape(-1, s))
            off += s
        if ctx.pad_last > 0:
            dy_pad[:, off:].zero_()
        dx = torch.mm(dy_pad, w_pack).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
        if any(ctx.needs_input_grad[2:]):
            dw_pack = torch.mm(dy_pad.t(), x_2d)
            if ctx.pad_last > 0:
                dw_pack = dw_pack[:-ctx.pad_last]
            dws = dw_pack.split(ctx.sizes, dim=0)
            dw_out = tuple(dw if need else None for dw, need in zip(dws, ctx.needs_input_grad[2:], strict=True))
        else:
            dw_out = (None,) * len(ctx.sizes)
        return (dx, None, *dw_out)


def _fused_aligned_projections(x: torch.Tensor, mods: tuple[nn.Linear, ...]) -> tuple[torch.Tensor, ...]:
    total_out = sum(int(m.weight.shape[0]) for m in mods)
    pad_last = (-total_out) % 16
    return _FusedAlignedProjectionsFn.apply(x, pad_last, *(m.weight for m in mods))


def _resolve_async_layers(
    spec: str, global_layers: list[int], num_layers: int, *, enabled: bool
) -> tuple[int, ...]:
    if not enabled:
        return ()
    key = str(spec).strip()
    if key == "global":
        return tuple(int(i) for i in global_layers)
    if key == "interior_global":
        return tuple(int(i) for i in (global_layers[:-1] if len(global_layers) > 1 else global_layers))
    if key == "even_global":
        return tuple(int(i) for i in (global_layers[1::2] or global_layers[:1]))
    if key == "all":
        return tuple(range(int(num_layers)))
    ids: list[int] = []
    seen: set[int] = set()
    for tok in key.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok)
        if not 0 <= idx < int(num_layers):
            raise ValueError(f"async layer index {idx} out of range [0, {num_layers})")
        if idx not in seen:
            seen.add(idx)
            ids.append(idx)
    return tuple(sorted(ids))


def async_shift_tokens(
    y: torch.Tensor, shift: int, doc_id: torch.Tensor | None = None
) -> torch.Tensor:
    """Causally right-shift `[B, S, D]` by `shift` tokens with zero-padding and optional doc-boundary resets."""
    s_shift = int(shift)
    if s_shift <= 0:
        return y
    b, s, d = y.shape
    if s_shift >= s:
        return y.new_zeros((b, s, d))
    pad = y.new_zeros((b, s_shift, d))
    shifted = y[:, :-s_shift, :]
    if doc_id is not None:
        same_doc = (doc_id[:, s_shift:] == doc_id[:, :-s_shift]).unsqueeze(-1)
        shifted = shifted * same_doc.to(y.dtype)
    return torch.cat((pad, shifted), dim=1)


class NativeInkling2Config:
    """Configuration for Inkling-2-Mini / looped Block-AttnRes MoE models."""

    PRESETS = {
        "matched-1b": dict(
            vocab_size=151680, unpadded_vocab_size=151667, hidden_size=2048, moe_intermediate_size=512,
            num_hidden_layers=18, num_attention_heads=16, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=16, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=16, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=6,
        ),
        "matched-1b-loop": dict(
            vocab_size=151680, unpadded_vocab_size=151667, hidden_size=2048, moe_intermediate_size=512,
            num_hidden_layers=18, num_attention_heads=16, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=16, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=16, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=4, loop_core_end=14,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
        ),
        "matched-2b": dict(
            vocab_size=151680, unpadded_vocab_size=151667, hidden_size=2048, moe_intermediate_size=1024,
            num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=4, head_dim=128,
            swa_num_attention_heads=16, swa_num_key_value_heads=4, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=64, num_experts_per_tok=6, route_scale=6.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
        ),
        "small-350b-layer": dict(
            vocab_size=151680, unpadded_vocab_size=151667, hidden_size=4608, moe_intermediate_size=2304,
            num_hidden_layers=2, num_attention_heads=48, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=48, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=384, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6,
        ),
        "r0-loop": dict(
            vocab_size=50304, unpadded_vocab_size=50257, hidden_size=768, moe_intermediate_size=640,
            num_hidden_layers=8, num_attention_heads=6, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=6, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=128,
            d_rel=16, rel_extent=128, n_routed_experts=16, num_experts_per_tok=2, route_scale=2.0,
            n_layers_per_attn_res_block=4, global_interval=4, loop_core_start=2, loop_core_end=6,
            loop_num_passes=3, loop_gate_rank=64,
        ),
        "r1-loop": dict(
            vocab_size=50304, unpadded_vocab_size=50257, hidden_size=1024, moe_intermediate_size=512,
            num_hidden_layers=12, num_attention_heads=8, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=8, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=256,
            d_rel=16, rel_extent=256, n_routed_experts=32, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=4, global_interval=4, loop_core_start=3, loop_core_end=9,
            loop_num_passes=3, loop_gate_rank=64,
        ),
        "r1-loop-201k": dict(
            vocab_size=201024, unpadded_vocab_size=200058, hidden_size=1024, moe_intermediate_size=512,
            eos_token_id=200006, image_token_id=200054, pad_token_id=199999,
            num_hidden_layers=12, num_attention_heads=8, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=8, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=32, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=4, global_interval=4, loop_core_start=3, loop_core_end=9,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=131072,
        ),
        "r1-loop-q38": dict(
            vocab_size=248320, unpadded_vocab_size=248077, hidden_size=1024, moe_intermediate_size=512,
            eos_token_id=248044, image_token_id=248056, pad_token_id=248044,
            num_hidden_layers=12, num_attention_heads=8, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=8, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=32, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=4, global_interval=4, loop_core_start=3, loop_core_end=9,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=131072,
        ),
        "r1.5-loop": dict(
            vocab_size=201024, unpadded_vocab_size=200058, hidden_size=1280, moe_intermediate_size=640,
            eos_token_id=200006, image_token_id=200054, pad_token_id=199999,
            num_hidden_layers=16, num_attention_heads=10, num_key_value_heads=2, head_dim=128,
            swa_num_attention_heads=10, swa_num_key_value_heads=2, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=48, num_experts_per_tok=4, route_scale=4.0,
            n_layers_per_attn_res_block=4, global_interval=4, loop_core_start=4, loop_core_end=12,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=131072,
        ),
        "r2-loop": dict(
            vocab_size=50304, unpadded_vocab_size=50257, hidden_size=1536, moe_intermediate_size=768,
            num_hidden_layers=18, num_attention_heads=12, num_key_value_heads=4, head_dim=128,
            swa_num_attention_heads=12, swa_num_key_value_heads=4, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=64, num_experts_per_tok=6, route_scale=6.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=4, loop_core_end=14,
            loop_num_passes=3, loop_gate_rank=64,
        ),
        "r4-mini": dict(
            vocab_size=50304, unpadded_vocab_size=50257, hidden_size=2304, moe_intermediate_size=1152,
            num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64,
        ),
        "inkling-2-mini": dict(
            vocab_size=201024, unpadded_vocab_size=200058, hidden_size=2304, moe_intermediate_size=1152,
            eos_token_id=200006, image_token_id=200054, pad_token_id=199999,
            num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=1048576,
        ),
        "tml-d24-varloop": dict(
            vocab_size=201024, unpadded_vocab_size=200058, hidden_size=2304, moe_intermediate_size=1152,
            eos_token_id=200006, image_token_id=200054, pad_token_id=199999,
            num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass", varloop=True,
            log_scaling_n_floor=8192, max_position_embeddings=1048576,
        ),
        "mm-r2-q38": dict(
            vocab_size=248320, unpadded_vocab_size=248077, eos_token_id=248044, image_token_id=248056,
            hidden_size=1536, moe_intermediate_size=768,
            num_hidden_layers=18, num_attention_heads=12, num_key_value_heads=4, head_dim=128,
            swa_num_attention_heads=12, swa_num_key_value_heads=4, swa_head_dim=128, sliding_window_size=512,
            d_rel=16, rel_extent=512, n_routed_experts=64, num_experts_per_tok=6, route_scale=6.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=12,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=131072,
        ),
    }
    PRESETS["mini-26b"] = dict(PRESETS["inkling-2-mini"], loop_num_passes=1, loop_core_start=0, loop_core_end=0)
    PRESETS["mini-26b-loop"] = dict(PRESETS["inkling-2-mini"])

    def __init__(self, preset: str = "matched-1b", **overrides):
        if preset not in self.PRESETS:
            raise ValueError(f"unknown inkling2 preset: {preset}")
        base = dict(
            preset=preset, log_scaling_n_floor=128000, log_scaling_alpha=0.1,
            qk_l2_clip_threshold=22.627416997969522, rel_l2_clip_threshold=8.0,
            mlp_gate_softcap=4.0, mlp_up_softcap=25.0, final_logit_softcapping=30.0,
            conv_kernel_size=4, rms_norm_eps=1e-6, initializer_range=0.02, max_position_embeddings=131072,
            ep_size=1, ep_rank=0, use_cache=False, global_interval=6, loop_core_start=0, loop_core_end=0,
            loop_num_passes=1, loop_gate_rank=64, loop_controller="scalar", varloop=False, varloop_seed=42,
            attn_variant="normal", attn_scope="global", short_window=4, simplicial_kernel="key_owned",
            triadic_feature_dim=4, simp_init_alpha=0.05, matrix_stream="none", matrix_slots=24,
            matrix_port_width=128, matrix_visits="all", visit_gains=False, branch_gate=1.0,
            gradient_checkpointing=False, eos_token_id=248044, image_token_id=248056, pad_token_id=199999,
            mtp_loss_weight=0.0, num_nextn_predict_layers=0,
            async_token_shift=0, async_layer_shift=0, async_layers="global",
            async_prefix_size=512, sparse_topk=64, async_stream_overlap=False,
        )
        preset_cfg = self.PRESETS[preset]
        base.update(preset_cfg)
        if "eos_token_id" not in preset_cfg and overrides.get("eos_token_id") is None and int(base["vocab_size"]) <= 50304:
            vs = int(base["vocab_size"])
            base["eos_token_id"] = min(vs - 1, 50256)
            base["image_token_id"] = min(vs - 1, 50255)
            base["pad_token_id"] = min(vs - 1, 50256)
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        g_int = int(base["global_interval"])
        n_layers = int(base["num_hidden_layers"])
        if n_layers < g_int:
            base["n_layers_per_attn_res_block"] = max(1, n_layers // 2)
            base["layer_types"] = ["hybrid_sliding"] * max(0, n_layers - 1) + ["hybrid"]
        else:
            base["layer_types"] = ["hybrid" if (i + 1) % g_int == 0 else "hybrid_sliding" for i in range(n_layers)]
        for k, v in base.items():
            setattr(self, k, v)
        self.sliding_window = int(self.sliding_window_size)
        self.sconv_kernel_size = int(self.conv_kernel_size)
        self.global_layers = [i for i, t in enumerate(self.layer_types) if t == "hybrid"]
        if (
            str(getattr(self, "attn_variant", "normal")) in ("async", "sparse_async")
            and int(self.async_token_shift) == 0
            and int(self.async_layer_shift) == 0
        ):
            self.async_token_shift = 1
        self.async_token_shift = int(self.async_token_shift)
        self.async_layer_shift = int(self.async_layer_shift)
        if self.async_token_shift < 0 or self.async_layer_shift < 0:
            raise ValueError("async_token_shift and async_layer_shift must be non-negative")
        self.async_prefix_size = int(self.async_prefix_size)
        self.sparse_topk = int(self.sparse_topk)
        self.async_stream_overlap = bool(self.async_stream_overlap)
        self.resolved_async_layers = _resolve_async_layers(
            str(self.async_layers),
            self.global_layers,
            int(self.num_hidden_layers),
            enabled=(self.async_token_shift > 0 or self.async_layer_shift > 0),
        )


class _Inkling2AttentionBase(nn.Module):
    def _init_common(self, config: NativeInkling2Config, layer_idx: int, num_heads: int, num_kv_heads: int, head_dim: int):
        self.config, self.layer_idx = config, int(layer_idx)
        self.num_heads, self.num_key_value_heads, self.head_dim = int(num_heads), int(num_kv_heads), int(head_dim)
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.attn_variant = str(getattr(config, "attn_variant", "normal"))
        self.attn_scope = str(getattr(config, "attn_scope", "global"))
        self.short_window = int(getattr(config, "short_window", 4))
        self.simplicial_kernel = str(getattr(config, "simplicial_kernel", "key_owned"))

    def _init_clip_rel_sink(self, config: NativeInkling2Config, rel_extent: int):
        self.q_l2_clip = ScaledL2Clip(self.num_heads, self.head_dim, config.qk_l2_clip_threshold)
        self.k_l2_clip = L2Clip(config.qk_l2_clip_threshold)
        self.v_norm = UnweightedRMSNorm(eps=config.rms_norm_eps)
        self._rel_extent = int(rel_extent)

    def _init_rel_sink(self, config: NativeInkling2Config, rel_extent: int):
        self.r_proj = nn.Linear(config.hidden_size, self.num_heads * config.d_rel, bias=False)
        self.sink_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.rel_l2_clip = ScaledL2Clip(self.num_heads, config.d_rel, config.rel_l2_clip_threshold)
        self.rel_logits_proj = RelativeLogits(config.d_rel, int(rel_extent))

    def _finish_gated(self, attn_out: torch.Tensor, gate: torch.Tensor, b: int, s: int, dtype: torch.dtype) -> torch.Tensor:
        a = attn_out.reshape(b, s, -1)
        if a.is_cuda and a.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and a.numel() > 0 and a.numel() % 8 == 0:
            return self.o_proj(tl_sigmoid_mul(a, gate).to(dtype))
        return self.o_proj((a.float() * torch.sigmoid(gate.float())).to(dtype))


class Inkling2SlidingAttention(_Inkling2AttentionBase):
    """Local sliding-window SConv + relative/sink attention (or simplicial/triadic replacement)."""

    def __init__(self, config: NativeInkling2Config, layer_idx: int):
        super().__init__()
        self._init_common(config, layer_idx, config.swa_num_attention_heads, config.swa_num_key_value_heads, config.swa_head_dim)
        self.sliding_window = int(config.sliding_window_size)
        self.k_sconv = ShortConvolution(self.num_key_value_heads * self.head_dim, config.conv_kernel_size)
        self.v_sconv = ShortConvolution(self.num_key_value_heads * self.head_dim, config.conv_kernel_size)
        self._init_clip_rel_sink(config, config.sliding_window_size)
        self.use_simplicial, self.use_triadic = _higher_attn_flags(self.attn_variant, self.attn_scope, True)
        if self.use_simplicial:
            self.short_kv_proj = nn.Linear(config.hidden_size, 2 * self.num_key_value_heads * self.head_dim, bias=False)
        elif self.use_triadic:
            init_triadic_branches(
                self, config.hidden_size, self.num_heads, self.num_key_value_heads, getattr(config, "triadic_feature_dim", 4)
            )
        else:
            self._init_rel_sink(config, config.sliding_window_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        loom: LoomMatrixVisit | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        dtype = hidden_states.dtype
        kh = hidden_states if key_hidden_states is None else key_hidden_states
        vh = hidden_states if value_hidden_states is None else value_hidden_states
        normal_bf16 = (not self.use_simplicial) and (not self.use_triadic) and hidden_states.is_cuda and dtype == torch.bfloat16
        r_raw = sink_raw = None
        tri_preproj = None
        if normal_bf16 and kh is hidden_states and vh is hidden_states and all(
            _is_plain_bf16_linear(m) for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.r_proj, self.sink_proj)
        ):
            qp_raw, kp_raw, vp_raw, gate, r_raw, sink_raw = _fused_aligned_projections(
                hidden_states, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.r_proj, self.sink_proj)
            )
        elif normal_bf16 and all(
            _is_plain_bf16_linear(m) for m in (self.q_proj, self.gate_proj, self.r_proj, self.sink_proj)
        ):
            qp_raw, gate, r_raw, sink_raw = _fused_aligned_projections(
                hidden_states, (self.q_proj, self.gate_proj, self.r_proj, self.sink_proj)
            )
            if kh is vh and _is_plain_bf16_linear(self.k_proj) and _is_plain_bf16_linear(self.v_proj):
                kp_raw, vp_raw = _fused_aligned_projections(kh, (self.k_proj, self.v_proj))
            else:
                kp_raw, vp_raw = self.k_proj(kh), self.v_proj(vh)
        elif self.use_triadic and hidden_states.is_cuda and dtype == torch.bfloat16:
            has_q2k2 = int(self.triadic_e) > 1
            tri_mods = (
                (self.triadic_q2, self.triadic_k2, self.triadic_decay, self.triadic_beta)
                if has_q2k2
                else (self.triadic_decay, self.triadic_beta)
            )
            if kh is hidden_states and vh is hidden_states and all(
                _is_plain_bf16_linear(m) for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, *tri_mods)
            ):
                outs = _fused_aligned_projections(
                    hidden_states, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, *tri_mods)
                )
                qp_raw, kp_raw, vp_raw, gate = outs[:4]
                tri_preproj = outs[4:] if has_q2k2 else (None, None, outs[4], outs[5])
            elif all(_is_plain_bf16_linear(m) for m in (self.q_proj, self.gate_proj, *tri_mods)):
                outs = _fused_aligned_projections(hidden_states, (self.q_proj, self.gate_proj, *tri_mods))
                qp_raw, gate = outs[:2]
                tri_preproj = outs[2:] if has_q2k2 else (None, None, outs[2], outs[3])
                if kh is vh and _is_plain_bf16_linear(self.k_proj) and _is_plain_bf16_linear(self.v_proj):
                    kp_raw, vp_raw = _fused_aligned_projections(kh, (self.k_proj, self.v_proj))
                else:
                    kp_raw, vp_raw = self.k_proj(kh), self.v_proj(vh)
            elif kh is hidden_states and vh is hidden_states and all(
                _is_plain_bf16_linear(m) for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
            ):
                qp_raw, kp_raw, vp_raw, gate = _fused_aligned_projections(
                    hidden_states, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
                )
            elif _is_plain_bf16_linear(self.q_proj) and _is_plain_bf16_linear(self.gate_proj):
                qp_raw, gate = _fused_aligned_projections(hidden_states, (self.q_proj, self.gate_proj))
                if kh is vh and _is_plain_bf16_linear(self.k_proj) and _is_plain_bf16_linear(self.v_proj):
                    kp_raw, vp_raw = _fused_aligned_projections(kh, (self.k_proj, self.v_proj))
                else:
                    kp_raw, vp_raw = self.k_proj(kh), self.v_proj(vh)
            else:
                qp_raw, kp_raw, vp_raw = self.q_proj(hidden_states), self.k_proj(kh), self.v_proj(vh)
                gate = self.gate_proj(hidden_states)
        else:
            qp_raw, kp_raw, vp_raw = self.q_proj(hidden_states), self.k_proj(kh), self.v_proj(vh)
            gate = self.gate_proj(hidden_states)
            if normal_bf16 and _is_plain_bf16_linear(self.r_proj) and _is_plain_bf16_linear(self.sink_proj):
                r_raw, sink_raw = _fused_aligned_projections(hidden_states, (self.r_proj, self.sink_proj))
        qp = qp_raw.view(b, s, self.num_heads, self.head_dim)
        kp = self.k_sconv(kp_raw).view(b, s, self.num_key_value_heads, self.head_dim)
        vp = self.v_sconv(vp_raw).view(b, s, self.num_key_value_heads, self.head_dim)
        if loom is not None:
            qp, kp, vp = loom.project(qp, kp, vp)
        q, k, v = self.q_l2_clip(qp), self.k_l2_clip(kp), self.v_norm(vp)
        if self.use_simplicial:
            attn_out = forward_simplicial_branch(
                kh, q, k, v, self.short_kv_proj, self.num_key_value_heads, self.head_dim,
                self.short_window, self.sliding_window, self.scaling, self.simplicial_kernel, doc_id=doc_id,
            )
        elif self.use_triadic:
            attn_out = forward_triadic_branch(
                self, hidden_states, q, k, v, self.scaling, doc_id=doc_id, preprojected=tri_preproj
            )
        else:
            if r_raw is None:
                r_raw, sink_raw = self.r_proj(hidden_states), self.sink_proj(hidden_states)
            qr = self.rel_l2_clip(r_raw.view(b, s, self.num_heads, -1))
            attn_out = inkling2_attention(
                q, k, v, sink_raw, self.sliding_window, self.scaling,
                qr=qr, rproj=self.rel_logits_proj.proj.to(qr.dtype), doc_id=doc_id,
            )
        attn_flat = attn_out.to(dtype).reshape(b, s, -1)
        if loom is not None:
            attn_flat = loom.output(attn_flat)
        return self._finish_gated(attn_flat, gate, b, s, dtype)


class Inkling2FullAttention(_Inkling2AttentionBase):
    """Global dynamic-SConv + relative/sink attention with optional residual simplicial branch."""

    def __init__(self, config: NativeInkling2Config, layer_idx: int):
        super().__init__()
        self._init_common(config, layer_idx, config.num_attention_heads, config.num_key_value_heads, config.head_dim)
        self.k_sconv = DynamicShortConvolution(
            self.num_key_value_heads * self.head_dim, config.hidden_size, self.num_key_value_heads, config.conv_kernel_size
        )
        self.v_sconv = DynamicShortConvolution(
            self.num_key_value_heads * self.head_dim, config.hidden_size, self.num_key_value_heads, config.conv_kernel_size
        )
        self._init_clip_rel_sink(config, config.rel_extent)
        self.use_simplicial, _ = _higher_attn_flags(self.attn_variant, self.attn_scope, False)
        self.use_sparse = str(self.attn_variant) in ("sparse", "sparse_async")
        self._init_rel_sink(config, config.rel_extent)
        if self.use_simplicial:
            self.short_kv_proj = nn.Linear(config.hidden_size, 2 * self.num_key_value_heads * self.head_dim, bias=False)
            self.simp_alpha = nn.Parameter(
                torch.full((self.num_heads,), float(getattr(config, "simp_init_alpha", 0.05)), dtype=torch.float32)
            )
            self.simp_rotary = RotaryEmbedding(self.head_dim, theta=10000.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor,
        value_hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        loom: LoomMatrixVisit | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        dtype = hidden_states.dtype
        normal_bf16 = hidden_states.is_cuda and dtype == torch.bfloat16
        r_raw = sink_raw = None
        if normal_bf16 and key_hidden_states is hidden_states and value_hidden_states is hidden_states and all(
            _is_plain_bf16_linear(m) for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.r_proj, self.sink_proj)
        ):
            qp_raw, kp_raw, vp_raw, gate, r_raw, sink_raw = _fused_aligned_projections(
                hidden_states, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.r_proj, self.sink_proj)
            )
        elif normal_bf16 and all(
            _is_plain_bf16_linear(m) for m in (self.q_proj, self.gate_proj, self.r_proj, self.sink_proj)
        ):
            qp_raw, gate, r_raw, sink_raw = _fused_aligned_projections(
                hidden_states, (self.q_proj, self.gate_proj, self.r_proj, self.sink_proj)
            )
            if key_hidden_states is value_hidden_states and _is_plain_bf16_linear(self.k_proj) and _is_plain_bf16_linear(self.v_proj):
                kp_raw, vp_raw = _fused_aligned_projections(key_hidden_states, (self.k_proj, self.v_proj))
            else:
                kp_raw, vp_raw = self.k_proj(key_hidden_states), self.v_proj(value_hidden_states)
        else:
            qp_raw = self.q_proj(hidden_states)
            kp_raw = self.k_proj(key_hidden_states)
            vp_raw = self.v_proj(value_hidden_states)
            gate = self.gate_proj(hidden_states)
            if normal_bf16 and _is_plain_bf16_linear(self.r_proj) and _is_plain_bf16_linear(self.sink_proj):
                r_raw, sink_raw = _fused_aligned_projections(hidden_states, (self.r_proj, self.sink_proj))
        qp = qp_raw.view(b, s, self.num_heads, self.head_dim)
        kp = self.k_sconv(kp_raw, key_hidden_states).view(
            b, s, self.num_key_value_heads, self.head_dim
        )
        vp = self.v_sconv(vp_raw, value_hidden_states).view(
            b, s, self.num_key_value_heads, self.head_dim
        )
        if loom is not None:
            qp, kp, vp = loom.project(qp, kp, vp)
        q, k, v = self.q_l2_clip(qp), self.k_l2_clip(kp), self.v_norm(vp)
        if r_raw is None:
            r_raw, sink_raw = self.r_proj(hidden_states), self.sink_proj(hidden_states)
        r_proj = self.rel_l2_clip(r_raw.view(b, s, self.num_heads, -1))
        if position_ids is None and s <= int(self.config.log_scaling_n_floor):
            rel_states = r_proj.to(q.dtype)
        else:
            pos = torch.arange(s, device=hidden_states.device)[None].expand(b, -1) if position_ids is None else position_ids
            tau = (
                1.0
                + self.config.log_scaling_alpha
                * torch.log(((pos + 1).float() / self.config.log_scaling_n_floor).clamp(min=1.0))
            )[..., None, None]
            if q.dtype == torch.bfloat16 and q.is_cuda:
                td = tau.to(torch.bfloat16)
                q = q * td
                rel_states = r_proj.to(torch.bfloat16) * td
            else:
                q = (q.float() * tau).to(q.dtype)
                rel_states = (r_proj.float() * tau).to(q.dtype)
        if self.use_sparse:
            attn_out = inkling2_sparse_attention(
                q, k, v, sink_raw,
                prefix_size=int(getattr(self.config, "async_prefix_size", 512)),
                window_size=int(self.config.sliding_window_size),
                topk=int(getattr(self.config, "sparse_topk", 64)),
                scale=self.scaling,
                qr=rel_states,
                rproj=self.rel_logits_proj.proj.to(rel_states.dtype),
                doc_id=doc_id,
            )
        else:
            attn_out = inkling2_attention(
                q, k, v, sink_raw, 0, self.scaling,
                qr=rel_states, rproj=self.rel_logits_proj.proj.to(rel_states.dtype), doc_id=doc_id,
            )
        if self.use_simplicial:
            cos, sin = self.simp_rotary(s, q.device, dtype)
            qr, kr = apply_rope_qk(q, k, cos, sin)
            simp_out = forward_simplicial_branch(
                key_hidden_states, qr, kr, v, self.short_kv_proj, self.num_key_value_heads, self.head_dim,
                self.short_window, s, self.scaling, self.simplicial_kernel, doc_id=doc_id,
            )
            attn_out = (
                attn_out.float() + torch.tanh(self.simp_alpha.float()).view(1, 1, self.num_heads, 1) * simp_out.float()
            ).to(dtype)
        attn_flat = attn_out.to(dtype).reshape(b, s, -1)
        if loom is not None:
            attn_flat = loom.output(attn_flat)
        return self._finish_gated(attn_flat, gate, b, s, dtype)


class _Inkling2DecoderLayer(nn.Module):
    def __init__(self, config: NativeInkling2Config, layer_idx: int, *, full: bool):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_full = bool(full)
        self.attention_type = "full_attention" if full else "sliding_attention"
        async_set = set(getattr(config, "resolved_async_layers", ()))
        self.is_async_attn = self.layer_idx in async_set
        self.async_token_shift = int(getattr(config, "async_token_shift", 0)) if self.is_async_attn else 0
        self.async_layer_shift = int(getattr(config, "async_layer_shift", 0)) if self.is_async_attn else 0
        self.is_block_boundary = (layer_idx % int(config.n_layers_per_attn_res_block)) == 0
        self.attention_input = (
            BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=(3 if full else 1), out_bf16=True)
            if layer_idx > 0
            else None
        )
        self.mlp_input = BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=1, out_bf16=True)
        self.self_attn = (Inkling2FullAttention if full else Inkling2SlidingAttention)(config, layer_idx)
        self.mlp = SparseMoeBlock(
            config.hidden_size,
            config.n_routed_experts,
            config.moe_intermediate_size,
            config.num_experts_per_tok,
            router_type="sigmoid_bias",
            route_scale=config.route_scale,
            g_cap=config.mlp_gate_softcap,
            u_cap=config.mlp_up_softcap,
            ep_size=getattr(config, "ep_size", 1),
            ep_rank=getattr(config, "ep_rank", 0),
        )
        if full:
            self.q_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.k_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.v_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_convolution = ShortConvolution(config.hidden_size, config.conv_kernel_size)
        self.post_mlp_convolution = ShortConvolution(config.hidden_size, config.conv_kernel_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        loop_ctx: tuple | None = None,
        matrix: tuple | None = None,
        gains: tuple | None = None,
        doc_id: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        fb, block_residual = (dtype == torch.bfloat16), hidden_states
        loom = LoomMatrixVisit(matrix[0], matrix[1], hidden_states) if matrix is not None else None
        if self.is_full:
            q_h, k_h, v_h = (
                (hidden_states, hidden_states, hidden_states)
                if self.attention_input is None
                else self.attention_input(block_states, hidden_states)
            )
            if loop_ctx is not None:
                q_h, k_h, v_h = loop_ctx[0].forward_qkv(q_h, k_h, v_h, loop_ctx[1], shared_qkv_input=False)
            attn_out = self.self_attn(
                self.q_input_layernorm(q_h, force_bf16=fb),
                self.k_input_layernorm(k_h, force_bf16=fb),
                self.v_input_layernorm(v_h, force_bf16=fb),
                position_ids=position_ids,
                loom=loom,
                doc_id=doc_id,
            )
        else:
            h_in = hidden_states if self.attention_input is None else self.attention_input(block_states, hidden_states)
            if loop_ctx is not None:
                qkv_h = loop_ctx[0].forward_qkv(h_in, h_in, h_in, loop_ctx[1], shared_qkv_input=True, return_stacked=True)
                q_n, k_n, v_n = self.input_layernorm(qkv_h, force_bf16=fb).unbind(0)
                attn_out = self.self_attn(q_n, k_n, v_n, loom=loom, doc_id=doc_id)
            else:
                attn_out = self.self_attn(self.input_layernorm(h_in, force_bf16=fb), loom=loom, doc_id=doc_id)
        if self.async_token_shift > 0:
            attn_out = async_shift_tokens(attn_out, self.async_token_shift, doc_id=doc_id)
        if self.async_layer_shift > 0:
            deferred_conv = self.post_attention_convolution(attn_out)
            if fb and hidden_states.is_cuda:
                if self.is_block_boundary:
                    block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                m_h = self.mlp_input(block_states, block_residual)
                if loop_ctx is not None:
                    m_h = loop_ctx[0].controllers[3](m_h, loop_ctx[1][3])
                out = block_residual + self.post_mlp_convolution(
                    self.mlp(self.post_attention_layernorm(m_h, force_bf16=True), visual_mask=visual_mask)
                )
                out = apply_visit_gain(block_residual, out, gains[1]) if gains is not None else out
                return out, deferred_conv
            res_f = block_residual.float()
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            m_h = self.mlp_input(block_states, block_residual)
            if loop_ctx is not None:
                m_h = loop_ctx[0].controllers[3](m_h, loop_ctx[1][3])
            out = (
                res_f
                + self.post_mlp_convolution(
                    self.mlp(self.post_attention_layernorm(m_h, force_bf16=fb), visual_mask=visual_mask)
                )
            ).to(dtype)
            out = apply_visit_gain(res_f.to(dtype), out, gains[1]) if gains is not None else out
            return out, deferred_conv
        hidden_states = self.post_attention_convolution(attn_out)
        if fb and hidden_states.is_cuda:
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            else:
                added = block_residual + hidden_states
                hidden_states = apply_visit_gain(block_residual, added, gains[0]) if gains is not None else added
            residual = hidden_states
            m_h = self.mlp_input(block_states, hidden_states)
            if loop_ctx is not None:
                m_h = loop_ctx[0].controllers[3](m_h, loop_ctx[1][3])
            out = residual + self.post_mlp_convolution(
                self.mlp(self.post_attention_layernorm(m_h, force_bf16=True), visual_mask=visual_mask)
            )
            return apply_visit_gain(residual, out, gains[1]) if gains is not None else out
        residual = hidden_states = hidden_states.float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            added = block_residual.float() + hidden_states
            residual = hidden_states = apply_visit_gain(block_residual.float(), added, gains[0]) if gains is not None else added
        m_h = self.mlp_input(block_states, hidden_states)
        if loop_ctx is not None:
            m_h = loop_ctx[0].controllers[3](m_h, loop_ctx[1][3])
        out = (
            residual
            + self.post_mlp_convolution(self.mlp(self.post_attention_layernorm(m_h, force_bf16=fb), visual_mask=visual_mask))
        ).to(dtype)
        return apply_visit_gain(residual.to(dtype), out, gains[1]) if gains is not None else out


class Inkling2MTPModule(nn.Module):
    """Lightweight Multi-Token Prediction (MTP) auxiliary block predicting `t+2` from `[h_t, embed(y_{t+1})]`."""

    def __init__(self, config: NativeInkling2Config):
        super().__init__()
        self.norm_h = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm_e = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        mtp_inter = int(getattr(config, "mtp_intermediate_size", 0) or (2 * int(config.moe_intermediate_size)))
        self.ffn = SwiGLUMlp(config.hidden_size, mtp_inter, use_gate_up_names=False)

    def forward(self, hidden: torch.Tensor, next_embed: torch.Tensor) -> torch.Tensor:
        cat = torch.cat((self.norm_h(hidden), self.norm_e(next_embed)), dim=-1)
        h = self.eh_proj(cat)
        return (h.float() + self.ffn(self.ffn_norm(h)).float()).to(hidden.dtype)


class Inkling2TextModel(nn.Module):
    """Inkling-2 text backbone with Block-AttnRes and optional looped / varloop / cross-pass core."""

    def __init__(self, config: NativeInkling2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = NormedEmbedding(config.vocab_size, config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [_Inkling2DecoderLayer(config, i, full=(config.layer_types[i] != "hybrid_sliding")) for i in range(config.num_hidden_layers)]
        )
        self.loop_core_start = int(getattr(config, "loop_core_start", 0))
        self.loop_core_end = int(getattr(config, "loop_core_end", 0))
        self.loop_num_passes = int(getattr(config, "loop_num_passes", 1))
        self.loop_controller = str(getattr(config, "loop_controller", "scalar"))
        self.varloop = bool(getattr(config, "varloop", False))
        self.varloop_seed = int(getattr(config, "varloop_seed", 42))
        self.gradient_checkpointing = bool(getattr(config, "gradient_checkpointing", False))
        n_mtp = int(getattr(config, "num_nextn_predict_layers", 0))
        if n_mtp <= 0 and float(getattr(config, "mtp_loss_weight", 0.0)) > 0.0:
            n_mtp = 1
        self.mtp_layers = (
            nn.ModuleList([Inkling2MTPModule(config) for _ in range(n_mtp)])
            if n_mtp > 0
            else None
        )
        self.has_loop = (
            0 <= self.loop_core_start < self.loop_core_end <= int(config.num_hidden_layers)
            and (self.loop_num_passes > 1 or self.varloop or self.loop_controller == "cross_pass")
        )
        self.loop_gates = self.loop_layers = None
        if self.has_loop:
            rank = int(getattr(config, "loop_gate_rank", 64))
            if self.loop_controller == "cross_pass":
                self.loop_layers = nn.ModuleList(
                    [
                        CrossPassLoopLayer(config.hidden_size, rank, config.rms_norm_eps)
                        for _ in range(self.loop_core_end - self.loop_core_start)
                    ]
                )
            else:
                n_gates = (max(self.loop_num_passes, 5) - 1) if self.varloop else (self.loop_num_passes - 1)
                ctrl_cls = (
                    (lambda: Rank64Controller(config.hidden_size, rank, config.rms_norm_eps))
                    if self.loop_controller == "rank64"
                    else (lambda: LoopGate(config.hidden_size, rank))
                )
                self.loop_gates = nn.ModuleList([ctrl_cls() for _ in range(n_gates)])
        self.final_input = BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=1, out_bf16=True)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.matrix_stream = self.matrix_shape = self.matrix_active = self.visit_gains = None
        if str(getattr(config, "matrix_stream", "none")) == "stack":
            q, g, c = int(config.num_attention_heads), int(config.num_key_value_heads), int(config.head_dim)
            if (int(config.swa_num_attention_heads), int(config.swa_num_key_value_heads), int(config.swa_head_dim)) != (q, g, c):
                raise ValueError("Inkling2 matrix_stream requires matching sliding/full Q, KV, and head dims")
            last_idx = len(self.layers) - 1
            self.matrix_active = (
                {0, *(int(i) for i in config.global_layers), last_idx}
                if str(getattr(config, "matrix_visits", "all")) == "first"
                else None
            )
            self.matrix_stream, self.matrix_shape = build_loom_matrix_stream(
                q, g, c, int(config.hidden_size), len(self.layers),
                int(getattr(config, "matrix_slots", 24)), int(getattr(config, "matrix_port_width", 128)),
                no_read={0}, no_write={last_idx}, active=self.matrix_active,
            )
        if bool(getattr(config, "visit_gains", False)) and self.has_loop:
            n_p = max(self.loop_num_passes, 5) if self.varloop else self.loop_num_passes
            s = float(getattr(config, "branch_gate", 1.0))
            self.visit_gains = nn.ParameterDict(
                {
                    f"pass{p}_{k}": nn.Parameter(torch.tensor([1.0 - s, s], dtype=torch.float32))
                    for p in range(n_p)
                    for k in ("attention", "mlp")
                }
            )

    def _sample_varloop_passes(self) -> int:
        h = hashlib.sha256(f"{self.varloop_seed}:{current_optim_step_version()}".encode()).digest()
        bucket = int.from_bytes(h[:4], "little") % 12
        for threshold, p in ((1, 1), (3, 2), (9, 3), (11, 4)):
            if bucket < threshold:
                return p
        return 5

    def _run_layer(
        self,
        decoder_layer,
        hidden_states,
        block_states,
        position_ids,
        loop_ctx=None,
        matrix=None,
        gains=None,
        doc_id=None,
        visual_mask=None,
        pending_deferred: list[tuple[int, torch.Tensor]] | None = None,
        visit_idx: int = 0,
    ):
        if pending_deferred:
            to_add = [t for target, t in pending_deferred if target == visit_idx]
            if to_add:
                for t in to_add:
                    hidden_states = (hidden_states.float() + t.float()).to(hidden_states.dtype)
                pending_deferred[:] = [(target, t) for target, t in pending_deferred if target != visit_idx]
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and matrix is None and pending_deferred is None:
            if loop_ctx is not None:
                loop_mod, msgs = loop_ctx

                def _fn_loop(h, bs, *ms):
                    return decoder_layer(
                        h, bs, position_ids=position_ids, loop_ctx=(loop_mod, ms), matrix=None, gains=gains, doc_id=doc_id, visual_mask=visual_mask
                    )

                new_hidden_states = grad_checkpoint(_fn_loop, hidden_states, block_states, *msgs, use_reentrant=False)
            else:
                def _fn(h, bs):
                    return decoder_layer(
                        h, bs, position_ids=position_ids, loop_ctx=None, matrix=None, gains=gains, doc_id=doc_id, visual_mask=visual_mask
                    )

                new_hidden_states = grad_checkpoint(_fn, hidden_states, block_states, use_reentrant=False)
        else:
            step_out = decoder_layer(
                hidden_states, block_states, position_ids=position_ids, loop_ctx=loop_ctx, matrix=matrix, gains=gains, doc_id=doc_id, visual_mask=visual_mask
            )
            if isinstance(step_out, tuple):
                new_hidden_states, deferred = step_out
                if pending_deferred is not None:
                    pending_deferred.append((visit_idx + int(decoder_layer.async_layer_shift), deferred))
            else:
                new_hidden_states = step_out
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            if self.has_loop and block_states.shape[-2] > 7:
                block_states = block_states[..., -7:, :].contiguous()
        return new_hidden_states, block_states

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None].expand(hidden_states.shape[0], -1)
        dtype = hidden_states.dtype
        block_states = hidden_states.new_zeros(*hidden_states.shape[:-1], 0, hidden_states.shape[-1])
        stream = LoomMatrixStream(self.matrix_stream, self.matrix_shape, self.config.rms_norm_eps) if self.matrix_stream is not None else None
        first_only = str(getattr(self.config, "matrix_visits", "all")) == "first"
        def m_ctx(idx: int, is_last_pass: bool = True):
            if stream is not None and (self.matrix_active is None or idx in self.matrix_active) and (is_last_pass or not first_only):
                return (stream, f"block{idx}")
            return None

        def p_gains(p: int):
            if self.visit_gains is not None:
                return (self.visit_gains[f"pass{p}_attention"], self.visit_gains[f"pass{p}_mlp"])
            return None
        pending_deferred: list[tuple[int, torch.Tensor]] | None = (
            [] if int(getattr(self.config, "async_layer_shift", 0)) > 0 else None
        )
        visit_idx = 0
        if not self.has_loop:
            for idx, decoder_layer in enumerate(self.layers):
                hidden_states, block_states = self._run_layer(
                    decoder_layer, hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id, visual_mask=visual_mask,
                    pending_deferred=pending_deferred, visit_idx=visit_idx,
                )
                visit_idx += 1
        else:
            passes = self._sample_varloop_passes() if (self.varloop and self.training) else self.loop_num_passes
            for idx in range(0, self.loop_core_start):
                hidden_states, block_states = self._run_layer(
                    self.layers[idx], hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id, visual_mask=visual_mask,
                    pending_deferred=pending_deferred, visit_idx=visit_idx,
                )
                visit_idx += 1
            if self.loop_controller == "cross_pass":
                prelude, prelude_blocks = hidden_states, block_states
                bank_off = prelude_blocks.shape[-2] + (1 if self.layers[self.loop_core_start].is_block_boundary else 0)
                for p in range(passes):
                    if p > 0:
                        bank, bank_out = block_states[..., bank_off:, :].contiguous(), hidden_states
                        hidden_states, block_states = prelude, prelude_blocks
                    for i, idx in enumerate(range(self.loop_core_start, self.loop_core_end)):
                        lctx = (self.loop_layers[i], self.loop_layers[i].msg_query(bank, bank_out)) if p > 0 else None
                        hidden_states, block_states = self._run_layer(
                            self.layers[idx], hidden_states, block_states, position_ids,
                            loop_ctx=lctx, matrix=m_ctx(idx, p == passes - 1), gains=p_gains(p), doc_id=doc_id, visual_mask=visual_mask,
                            pending_deferred=pending_deferred, visit_idx=visit_idx,
                        )
                        visit_idx += 1
            else:
                core_entry = hidden_states
                for p in range(passes):
                    if p > 0:
                        hidden_states = self.loop_gates[p - 1](hidden_states, core_entry)
                    for idx in range(self.loop_core_start, self.loop_core_end):
                        hidden_states, block_states = self._run_layer(
                            self.layers[idx], hidden_states, block_states, position_ids,
                            matrix=m_ctx(idx, p == passes - 1), gains=p_gains(p), doc_id=doc_id, visual_mask=visual_mask,
                            pending_deferred=pending_deferred, visit_idx=visit_idx,
                        )
                        visit_idx += 1
            for idx in range(self.loop_core_end, len(self.layers)):
                hidden_states, block_states = self._run_layer(
                    self.layers[idx], hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id, visual_mask=visual_mask,
                    pending_deferred=pending_deferred, visit_idx=visit_idx,
                )
                visit_idx += 1
        if pending_deferred:
            for _, t in pending_deferred:
                hidden_states = (hidden_states.float() + t.float()).to(dtype)
            pending_deferred.clear()
        hidden_states = self.final_input(block_states, hidden_states)
        hidden_states = self.norm(hidden_states).to(dtype)
        return SimpleNamespace(last_hidden_state=hidden_states, hidden_states=None)


class NativeInkling2ForCausalLM(nn.Module):
    """Causal LM wrapper for `Inkling2TextModel` with tanh-softcapped logits and valid-vocab slicing."""

    def __init__(self, config: NativeInkling2Config):
        super().__init__()
        self.config = config
        self.model = Inkling2TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.softcap_a = float(config.final_logit_softcapping)
        self.softcap_b = 0.0
        self.softcap_c = 1.0
        self.softcap_mode = 1
        self.logit_valid_vocab = int(config.unpadded_vocab_size)
        self.archlab_arch = "inkling2"

    def _softcapped_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        logits = self.softcap_a * torch.tanh(logits / self.softcap_a)
        return logits[..., : self.logit_valid_vocab]

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self._softcapped_logits(outputs.last_hidden_state)
        loss = None if labels is None else F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=outputs.hidden_states)


class NativeInkling2ForConditionalGeneration(nn.Module):
    """Multimodal Inkling-2-Loop (ViT + 2x2 Merger + CrossPass Looped MoE Backbone)."""

    def __init__(self, config: NativeInkling2Config, vision_config: NativeInkling2VisionConfig):
        super().__init__()
        self.config = config
        self.vision_config = vision_config
        self.vision_tower = NativeInkling2VisionModel(vision_config)
        self.model = Inkling2TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.softcap_a = float(config.final_logit_softcapping)
        self.softcap_b = 0.0
        self.softcap_c = 1.0
        self.softcap_mode = 1
        self.logit_valid_vocab = int(config.unpadded_vocab_size)
        self.image_token_id = int(getattr(config, "image_token_id", 248056))
        self.modality_router_sep = bool(getattr(config, "modality_router_sep", True))
        self.archlab_arch = "inkling2_mm"

    def _softcapped_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        logits = self.softcap_a * torch.tanh(logits / self.softcap_a)
        return logits[..., : self.logit_valid_vocab]

    def forward_hidden_with_cached_vision(
        self,
        input_ids: torch.Tensor,
        cached_vision_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_tokens(input_ids)
        router_vis_mask: torch.Tensor | None = None
        if cached_vision_embeds is not None and cached_vision_embeds.numel() > 0:
            vision_embeds = cached_vision_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            vis_mask = input_ids == self.image_token_id
            if int(vis_mask.sum().item()) != int(vision_embeds.shape[0]):
                raise ValueError(
                    f"Image token slot count ({int(vis_mask.sum().item())}) != "
                    f"cached_vision_embeds tokens ({int(vision_embeds.shape[0])})"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                vis_mask.unsqueeze(-1).expand_as(inputs_embeds),
                vision_embeds.reshape(-1),
            )
            if self.modality_router_sep:
                router_vis_mask = vis_mask
        elif pixel_values is not None and pixel_values.numel() > 0:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required when pixel_values is provided")
            vision_embeds = self.vision_tower(pixel_values, image_grid_thw).to(inputs_embeds.dtype)
            vis_mask = input_ids == self.image_token_id
            if int(vis_mask.sum().item()) != int(vision_embeds.shape[0]):
                raise ValueError(
                    f"Image token slot count ({int(vis_mask.sum().item())}) != "
                    f"vision_embeds tokens ({int(vision_embeds.shape[0])})"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                vis_mask.unsqueeze(-1).expand_as(inputs_embeds),
                vision_embeds.reshape(-1),
            )
            if self.modality_router_sep:
                router_vis_mask = vis_mask
        out = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            doc_id=doc_id,
            visual_mask=router_vis_mask,
        )
        return out.last_hidden_state

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_hidden_with_cached_vision(
            input_ids,
            cached_vision_embeds=None,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            position_ids=position_ids,
            doc_id=doc_id,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ):
        hidden = self.forward_hidden(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            position_ids=position_ids,
            doc_id=doc_id,
        )
        logits = self._softcapped_logits(hidden)
        loss = (
            None
            if labels is None
            else F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        )
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=None)


def _build_inkling2_overrides(
    *,
    seed: int = 42,
    ep_size: int = 1,
    ep_rank: int = 0,
    num_experts: int = 0,
    num_layers: int = 0,
    loop_passes: int = 0,
    loop_controller: str = "auto",
    varloop: bool = False,
    attn_variant: str = "normal",
    attn_scope: str = "global",
    short_window: int = 4,
    simplicial_kernel: str = "key_owned",
    triadic_feature_dim: int = 4,
    vocab_size: int = 0,
    unpadded_vocab_size: int = 0,
    simp_zero_init: bool = False,
    matrix_stream: str = "none",
    matrix_visits: str = "all",
    visit_gains: bool = False,
    branch_gate: float = 1.0,
    gradient_checkpointing: bool = False,
    mtp_loss_weight: float = 0.0,
    modality_router_sep: bool = True,
    async_token_shift: int = 0,
    async_layer_shift: int = 0,
    async_layers: str = "global",
    async_prefix_size: int = 512,
    sparse_topk: int = 64,
    async_stream_overlap: bool = False,
) -> dict[str, object]:
    overrides: dict[str, object] = {
        "ep_size": int(ep_size), "ep_rank": int(ep_rank), "varloop_seed": int(seed),
        "attn_variant": str(attn_variant), "attn_scope": str(attn_scope), "short_window": int(short_window),
        "simplicial_kernel": str(simplicial_kernel), "triadic_feature_dim": int(triadic_feature_dim),
        "matrix_stream": str(matrix_stream), "matrix_visits": str(matrix_visits), "visit_gains": bool(visit_gains),
        "branch_gate": float(branch_gate), "gradient_checkpointing": bool(gradient_checkpointing),
        "mtp_loss_weight": float(mtp_loss_weight),
        "modality_router_sep": bool(modality_router_sep),
        "async_token_shift": int(async_token_shift),
        "async_layer_shift": int(async_layer_shift),
        "async_layers": str(async_layers),
        "async_prefix_size": int(async_prefix_size),
        "sparse_topk": int(sparse_topk),
        "async_stream_overlap": bool(async_stream_overlap),
    }
    if bool(simp_zero_init):
        overrides["simp_init_alpha"] = 0.0
    if loop_controller not in ("", "auto"):
        overrides["loop_controller"] = str(loop_controller)
    if bool(varloop):
        overrides["varloop"] = True
    if int(num_experts) > 0:
        overrides["n_routed_experts"] = int(num_experts)
    if int(num_layers) > 0:
        overrides["num_hidden_layers"] = int(num_layers)
    if int(loop_passes) > 0:
        overrides["loop_num_passes"] = int(loop_passes)
    if int(vocab_size) > 0:
        overrides["vocab_size"] = int(vocab_size)
    if int(unpadded_vocab_size) > 0:
        overrides["unpadded_vocab_size"] = int(unpadded_vocab_size)
    return overrides


def _init_inkling2_backbone(model: nn.Module, config: NativeInkling2Config, device, seed: int) -> None:
    std = float(config.initializer_range)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.startswith("vision_tower."):
                param.data = param.data.to(
                    device=device,
                    dtype=torch.float32 if "lambda_" in name else torch.bfloat16,
                )
                continue
            keep_fp32 = (
                ".gate.weight" in name
                or name.endswith(("sconv.weight", "static_weight", ".query"))
                or "post_attention_convolution" in name
                or "post_mlp_convolution" in name
                or ("loop_gates" in name and name.endswith(".scale"))
                or ("matrix_stream." in name and (param.ndim == 1 or name.endswith(("gate", "static"))))
                or "visit_gains." in name
                or any(k in name for k in ("triadic_A_log", "triadic_dt_bias", "simp_alpha"))
            )
            param.data = param.data.to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
        model.to(device=device)
        dev = next(model.parameters()).device
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        aux_gen = torch.Generator(device=dev).manual_seed(int(seed) ^ 0x51A71C1A)
        for name, param in model.named_parameters():
            if name.startswith("vision_tower."):
                continue
            if param.ndim == 1 or "visit_gains." in name:
                param._no_weight_decay = True
            if "experts" in name or "gate_up_proj" in name or "down_proj" in name:
                continue
            elif "matrix_stream." in name or "visit_gains." in name or any(
                k in name for k in ("triadic_A_log", "triadic_dt_bias", "simp_alpha")
            ):
                continue
            elif "short_kv_proj" in name or any(
                k in name for k in ("triadic_q2", "triadic_k2", "triadic_decay", "triadic_beta")
            ):
                param.data.normal_(mean=0.0, std=std, generator=aux_gen)
            elif name.endswith(("query", "static_weight")) or (
                ("loop_gates" in name or "loop_layers" in name)
                and name.endswith(("up.weight", "ctrl_forget.weight", "ctrl_gain.weight"))
            ):
                param.zero_()
            elif "scale" in name or (param.ndim == 1 and "norm" in name):
                param.fill_(1.0)
            elif param.ndim >= 2 or name.endswith(("embed_tokens.weight", "lm_head.weight", "rel_logits_proj.proj", "gate.weight")):
                param.data.normal_(mean=0.0, std=std, generator=gen)
        init_ep_moe_experts(model, std, int(seed))


def load_inkling2(
    preset: str = "matched-1b",
    device="cpu",
    *,
    seed: int = 42,
    ep_size: int = 1,
    ep_rank: int = 0,
    num_experts: int = 0,
    num_layers: int = 0,
    loop_passes: int = 0,
    loop_controller: str = "auto",
    varloop: bool = False,
    attn_variant: str = "normal",
    attn_scope: str = "global",
    short_window: int = 4,
    simplicial_kernel: str = "key_owned",
    triadic_feature_dim: int = 4,
    vocab_size: int = 0,
    unpadded_vocab_size: int = 0,
    simp_zero_init: bool = False,
    matrix_stream: str = "none",
    matrix_visits: str = "all",
    visit_gains: bool = False,
    branch_gate: float = 1.0,
    gradient_checkpointing: bool = False,
    mtp_loss_weight: float = 0.0,
    async_token_shift: int = 0,
    async_layer_shift: int = 0,
    async_layers: str = "global",
    async_prefix_size: int = 512,
    sparse_topk: int = 64,
    async_stream_overlap: bool = False,
) -> NativeInkling2ForCausalLM:
    """Instantiate `NativeInkling2ForCausalLM` with deterministic global + EP expert seeding."""
    overrides = _build_inkling2_overrides(
        seed=seed, ep_size=ep_size, ep_rank=ep_rank, num_experts=num_experts, num_layers=num_layers,
        loop_passes=loop_passes, loop_controller=loop_controller, varloop=varloop, attn_variant=attn_variant,
        attn_scope=attn_scope, short_window=short_window, simplicial_kernel=simplicial_kernel,
        triadic_feature_dim=triadic_feature_dim, vocab_size=vocab_size, unpadded_vocab_size=unpadded_vocab_size,
        simp_zero_init=simp_zero_init, matrix_stream=matrix_stream, matrix_visits=matrix_visits,
        visit_gains=visit_gains, branch_gate=branch_gate, gradient_checkpointing=gradient_checkpointing,
        mtp_loss_weight=mtp_loss_weight,
        async_token_shift=async_token_shift,
        async_layer_shift=async_layer_shift,
        async_layers=async_layers,
        async_prefix_size=async_prefix_size,
        sparse_topk=sparse_topk,
        async_stream_overlap=async_stream_overlap,
    )
    config = NativeInkling2Config(preset=preset, **overrides)
    model = NativeInkling2ForCausalLM(config)
    _init_inkling2_backbone(model, config, device, seed)
    return model


def load_inkling2_mm(
    preset: str = "mm-r2-q38",
    vision_preset: str = "vit-base-12l",
    device="cpu",
    *,
    seed: int = 42,
    ep_size: int = 1,
    ep_rank: int = 0,
    num_experts: int = 0,
    num_layers: int = 0,
    loop_passes: int = 0,
    loop_controller: str = "auto",
    varloop: bool = False,
    attn_variant: str = "normal",
    attn_scope: str = "global",
    short_window: int = 4,
    simplicial_kernel: str = "key_owned",
    triadic_feature_dim: int = 4,
    simp_zero_init: bool = False,
    gradient_checkpointing: bool = False,
    vision_gradient_checkpointing: bool = False,
    mtp_loss_weight: float = 0.0,
    modality_router_sep: bool = True,
    async_token_shift: int = 0,
    async_layer_shift: int = 0,
    async_layers: str = "global",
    async_prefix_size: int = 512,
    sparse_topk: int = 64,
    async_stream_overlap: bool = False,
) -> NativeInkling2ForConditionalGeneration:
    """Instantiate multimodal `NativeInkling2ForConditionalGeneration` (ViT + 2x2 Merger + Looped MoE)."""
    overrides = _build_inkling2_overrides(
        seed=seed, ep_size=ep_size, ep_rank=ep_rank, num_experts=num_experts, num_layers=num_layers,
        loop_passes=loop_passes, loop_controller=loop_controller, varloop=varloop,
        attn_variant=attn_variant, attn_scope=attn_scope, short_window=short_window,
        simplicial_kernel=simplicial_kernel, triadic_feature_dim=triadic_feature_dim,
        simp_zero_init=simp_zero_init,
        gradient_checkpointing=gradient_checkpointing, mtp_loss_weight=mtp_loss_weight,
        modality_router_sep=modality_router_sep,
        async_token_shift=async_token_shift,
        async_layer_shift=async_layer_shift,
        async_layers=async_layers,
        async_prefix_size=async_prefix_size,
        sparse_topk=sparse_topk,
        async_stream_overlap=async_stream_overlap,
    )
    config = NativeInkling2Config(preset=preset, **overrides)
    v_cfg = NativeInkling2VisionConfig(
        preset=vision_preset,
        text_hidden_size=int(config.hidden_size),
        gradient_checkpointing=bool(vision_gradient_checkpointing or gradient_checkpointing),
    )
    model = NativeInkling2ForConditionalGeneration(config, v_cfg)
    _init_inkling2_backbone(model, config, device, seed)
    init_inkling2_vision_weights(model.vision_tower, std=float(v_cfg.initializer_range), seed=int(seed))
    return model


def load_inkling2_checkpoint(
    model: NativeInkling2ForCausalLM | NativeInkling2ForConditionalGeneration, ckpt_dir: str | Path
) -> dict:
    """Load official Inkling-2-Mini NVFP4+MXFP8 or BF16 safetensors checkpoint into Inkling-2."""
    from safetensors import safe_open

    root = Path(ckpt_dir)
    idx_file = root / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        shards = {s: safe_open(str(root / s), framework="pt", device="cpu") for s in sorted(set(wmap.values()))}
        find, keys = (lambda k: shards[wmap[k]]), set(wmap.keys())
    else:
        sf_path = root / "model.safetensors"
        if not sf_path.is_file():
            sf_path = next(iter(sorted(root.glob("*.safetensors"))))
        sf = safe_open(str(sf_path), framework="pt", device="cpu")
        find, keys = (lambda _k: sf), set(sf.keys())
    dev = next(model.parameters()).device
    get, get_slice = (lambda k: find(k).get_tensor(k).to(dev)), (lambda k: find(k).get_slice(k))
    loaded: set[int] = set()

    def assign(param: torch.Tensor, val: torch.Tensor):
        if tuple(param.shape) != tuple(val.shape):
            raise ValueError(f"shape mismatch {tuple(param.shape)} vs {tuple(val.shape)}")
        param.data.copy_(val.to(device=dev, dtype=param.dtype))
        loaded.add(id(param))

    cfg, m = model.config, model.model
    assign(m.embed_tokens.weight, get("model.llm.embed.weight"))
    assign(m.embed_tokens.embed_norm.weight, get("model.llm.embed_norm.weight"))
    assign(m.norm.weight, get("model.llm.norm.weight"))
    assign(model.lm_head.weight, get("model.llm.unembed.weight"))
    assign(m.final_input.query, get("model.llm.attn_res.output_query"))
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev,
        dtype=torch.float32,
    )
    nvfp4_cnt = mxfp8_cnt = bf16_cnt = 0
    for l_idx, layer in enumerate(m.layers):
        lp = f"model.llm.layers.{l_idx}"
        assign(layer.mlp_input.query, get(f"model.llm.attn_res.mlp_queries.{l_idx}"))
        if l_idx > 0:
            assign(layer.attention_input.query, get(f"model.llm.attn_res.attn_queries.{l_idx - 1}"))
        if layer.is_full:
            for src, dst in (
                ("q_input_norm.weight", layer.q_input_layernorm.weight),
                ("k_input_norm.weight", layer.k_input_layernorm.weight),
                ("v_input_norm.weight", layer.v_input_layernorm.weight),
            ):
                assign(dst, get(f"{lp}.{src}"))
        else:
            assign(layer.input_layernorm.weight, get(f"{lp}.attn_norm.weight"))
        assign(layer.post_attention_layernorm.weight, get(f"{lp}.mlp_norm.weight"))
        assign(layer.post_attention_convolution.weight, get(f"{lp}.attn_sconv.weight").squeeze(1).t().contiguous())
        assign(layer.post_mlp_convolution.weight, get(f"{lp}.mlp_sconv.weight").squeeze(1).t().contiguous())
        ap, sa = f"{lp}.attn", layer.self_attn
        for src, dst in (
            ("wq_du.weight", sa.q_proj.weight), ("wk_dv.weight", sa.k_proj.weight),
            ("wv_dv.weight", sa.v_proj.weight), ("wo_ud.weight", sa.o_proj.weight),
            ("gate_attn.weight", sa.gate_proj.weight), ("wr_du.weight", sa.r_proj.weight),
            ("attn_sink_proj.weight", sa.sink_proj.weight), ("q_l2_clip.scale", sa.q_l2_clip.scale),
            ("rel_l2_clip.scale", sa.rel_l2_clip.scale), ("rel_logits_proj.proj", sa.rel_logits_proj.proj),
        ):
            assign(dst, get(f"{ap}.{src}"))
        if layer.is_full:
            for src, dst in (
                ("k_sconv.static_w", sa.k_sconv.static_weight),
                ("k_sconv.weight_proj", sa.k_sconv.weight_proj.weight),
                ("v_sconv.static_w", sa.v_sconv.static_weight),
                ("v_sconv.weight_proj", sa.v_sconv.weight_proj.weight),
            ):
                assign(dst, get(f"{ap}.{src}"))
        else:
            assign(sa.k_sconv.weight, get(f"{ap}.k_sconv.weight").squeeze(1).t().contiguous())
            assign(sa.v_sconv.weight, get(f"{ap}.v_sconv.weight").squeeze(1).t().contiguous())
        mp, mlp = f"{lp}.mlp.experts", layer.mlp
        assign(mlp.gate.weight, get(f"{lp}.mlp.gate.weight"))
        if f"{lp}.mlp.gate.bias" in keys:
            mlp.gate.e_score_correction_bias.data.copy_(
                get(f"{lp}.mlp.gate.bias").to(device=dev, dtype=mlp.gate.e_score_correction_bias.dtype)
            )
        e_loc = mlp.num_local_experts
        e0, e1 = int(cfg.ep_rank) * e_loc, (int(cfg.ep_rank) + 1) * e_loc
        is_fp4 = f"{mp}.w13_weight_amax" in keys
        is_mxfp8 = (not is_fp4) and (f"{mp}.w13_weight_scale" in keys)
        nvfp4_cnt += int(is_fp4)
        mxfp8_cnt += int(is_mxfp8)
        bf16_cnt += int((not is_fp4) and (not is_mxfp8))
        for bk, dst, unint in (("w13_weight", mlp.gate_up_proj, True), ("w2_weight", mlp.down_proj, False)):
            if is_fp4:
                w_u8 = get_slice(f"{mp}.{bk}")[e0:e1].to(dev)
                s_f8 = get_slice(f"{mp}.{bk}_scale")[e0:e1].to(dev).float()
                amax = get_slice(f"{mp}.{bk}_amax")[e0:e1].to(dev).float().reshape(e_loc, 1, 1, 1)
                denom_r = get(f"{mp}.{bk}_outer_scale_denominator").float()
                denom = (denom_r[e0:e1] if denom_r.numel() == cfg.n_routed_experts else denom_r).reshape(-1, 1, 1, 1)
                r_dim = w_u8.shape[1]
                vals = (
                    torch.stack((lut[(w_u8 & 0xF).long()], lut[(w_u8 >> 4).long()]), dim=-1).reshape(e_loc, r_dim, -1, 16)
                    * s_f8.unsqueeze(-1)
                    * (amax / denom)
                ).reshape(e_loc, r_dim, -1)
                del w_u8, s_f8, amax, denom_r, denom
            elif is_mxfp8:
                w_f8 = get_slice(f"{mp}.{bk}")[e0:e1].to(dev).float()
                s_u8 = get_slice(f"{mp}.{bk}_scale")[e0:e1].to(dev)
                r_dim = w_f8.shape[1]
                vals = (
                    w_f8.reshape(e_loc, r_dim, -1, 32)
                    * torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127).unsqueeze(-1)
                ).reshape(e_loc, r_dim, -1)
                del w_f8, s_u8
            else:
                vals = get_slice(f"{mp}.{bk}")[e0:e1].to(dev)
                r_dim = vals.shape[1]
            if unint:
                vals = vals.reshape(e_loc, r_dim // 2, 2, -1).transpose(1, 2).reshape(e_loc, r_dim, -1)
            assign(dst, vals)
            del vals
    if m.loop_layers is not None:
        cq = get("model.llm.middle_cycle_cross_pass_queries").float()
        ckv = get("model.llm.middle_cycle_cross_pass_kv_queries").float()
        for i, ll in enumerate(m.loop_layers):
            l_idx = cfg.loop_core_start + i
            assign(ll.msg_query.query, torch.stack((cq[2 * i], ckv[2 * i], ckv[2 * i + 1], cq[2 * i + 1]), dim=0))
            for j, cname in enumerate(("attn", "k", "v", "mlp")):
                for wt, cw in (
                    ("down_weight", ll.controllers[j].ctrl_down.weight),
                    ("forget_weight", ll.controllers[j].ctrl_forget.weight),
                    ("gain_weight", ll.controllers[j].ctrl_gain.weight),
                ):
                    assign(cw, get(f"model.llm.layers.{l_idx}.controllers.{cname}.{wt}"))
    vis_loaded = 0
    vt = getattr(model, "vision_tower", None)
    if vt is not None:
        for dst, src in (
            (vt.embeddings.class_embedding, "model.visual.backbone.embeddings.class_embedding"),
            (vt.embeddings.cls_position_embedding, "model.visual.backbone.embeddings.cls_position_embedding"),
            (vt.embeddings.patch_embedding.weight, "model.visual.backbone.embeddings.patch_embedding.weight"),
            (vt.embeddings.position_embedding.weight, "model.visual.backbone.embeddings.position_embedding"),
            (vt.pre_layernorm.weight, "model.visual.backbone.ln_pre.weight"),
            (vt.pre_layernorm.bias, "model.visual.backbone.ln_pre.bias"),
            (vt.merger.linear_1.weight, "model.visual.proj_in.weight"),
            (vt.merger.linear_2.weight, "model.visual.proj_out.weight"),
        ):
            assign(dst, get(src))
            vis_loaded += 1
        for i, vl in enumerate(vt.layers):
            vp = f"model.visual.backbone.layers.{i}"
            for dst, src in (
                (vl.layernorm_before.weight, f"{vp}.ln_1.weight"),
                (vl.layernorm_before.bias, f"{vp}.ln_1.bias"),
                (vl.layernorm_after.weight, f"{vp}.ln_2.weight"),
                (vl.layernorm_after.bias, f"{vp}.ln_2.bias"),
                (vl.lambda_1, f"{vp}.ls_1.gamma"),
                (vl.lambda_2, f"{vp}.ls_2.gamma"),
                (vl.mlp.fc1.weight, f"{vp}.mlp.c_fc.weight"),
                (vl.mlp.fc1.bias, f"{vp}.mlp.c_fc.bias"),
                (vl.mlp.fc2.weight, f"{vp}.mlp.c_proj.weight"),
                (vl.mlp.fc2.bias, f"{vp}.mlp.c_proj.bias"),
                (vl.self_attn.q_proj.weight, f"{vp}.self_attn.q_proj.weight"),
                (vl.self_attn.q_proj.bias, f"{vp}.self_attn.q_proj.bias"),
                (vl.self_attn.k_proj.weight, f"{vp}.self_attn.k_proj.weight"),
                (vl.self_attn.k_proj.bias, f"{vp}.self_attn.k_proj.bias"),
                (vl.self_attn.v_proj.weight, f"{vp}.self_attn.v_proj.weight"),
                (vl.self_attn.v_proj.bias, f"{vp}.self_attn.v_proj.bias"),
                (vl.self_attn.out_proj.weight, f"{vp}.self_attn.out_proj.weight"),
                (vl.self_attn.out_proj.bias, f"{vp}.self_attn.out_proj.bias"),
            ):
                assign(dst, get(src))
                vis_loaded += 1
    missing = [n for n, p in model.named_parameters() if id(p) not in loaded]
    if missing:
        raise ValueError(f"unloaded inkling2 parameters: {missing[:8]}")
    return {
        "checkpoint": str(root.resolve()),
        "loaded_parameters": len(loaded),
        "vision_parameters_loaded": vis_loaded,
        "nvfp4_layers": nvfp4_cnt,
        "mxfp8_layers": mxfp8_cnt,
        "bf16_layers": bf16_cnt,
    }


load_inkling2_mm_checkpoint = load_inkling2_checkpoint


def export_inkling2_mm_safetensors(
    model: NativeInkling2ForConditionalGeneration,
    out_dir: str | Path,
    parent_dir: str | Path | None = None,
) -> dict:
    """Export BF16/FP32 multimodal Inkling-2-Mini weights in official safetensors key layout."""
    import shutil
    import tempfile

    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, m = model.config, model.model
    if int(cfg.ep_size) != 1:
        raise ValueError("export_inkling2_mm_safetensors requires ep_size == 1")

    tensors: dict[str, torch.Tensor] = {}

    def put(key: str, tensor: torch.Tensor, *, keep_fp32: bool = False) -> None:
        t = tensor.detach().cpu().contiguous()
        if not keep_fp32 and t.is_floating_point() and t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        tensors[key] = t

    put("model.llm.embed.weight", m.embed_tokens.weight)
    put("model.llm.embed_norm.weight", m.embed_tokens.embed_norm.weight, keep_fp32=True)
    put("model.llm.norm.weight", m.norm.weight, keep_fp32=True)
    put("model.llm.unembed.weight", model.lm_head.weight)
    put("model.llm.attn_res.output_query", m.final_input.query, keep_fp32=True)

    for l_idx, layer in enumerate(m.layers):
        lp = f"model.llm.layers.{l_idx}"
        put(f"model.llm.attn_res.mlp_queries.{l_idx}", layer.mlp_input.query, keep_fp32=True)
        if l_idx > 0:
            put(f"model.llm.attn_res.attn_queries.{l_idx - 1}", layer.attention_input.query, keep_fp32=True)
        if layer.is_full:
            put(f"{lp}.q_input_norm.weight", layer.q_input_layernorm.weight, keep_fp32=True)
            put(f"{lp}.k_input_norm.weight", layer.k_input_layernorm.weight, keep_fp32=True)
            put(f"{lp}.v_input_norm.weight", layer.v_input_layernorm.weight, keep_fp32=True)
        else:
            put(f"{lp}.attn_norm.weight", layer.input_layernorm.weight, keep_fp32=True)
        put(f"{lp}.mlp_norm.weight", layer.post_attention_layernorm.weight, keep_fp32=True)
        put(f"{lp}.attn_sconv.weight", layer.post_attention_convolution.weight.t().unsqueeze(1), keep_fp32=True)
        put(f"{lp}.mlp_sconv.weight", layer.post_mlp_convolution.weight.t().unsqueeze(1), keep_fp32=True)
        ap, sa = f"{lp}.attn", layer.self_attn
        for dst, src in (
            ("wq_du.weight", sa.q_proj.weight), ("wk_dv.weight", sa.k_proj.weight),
            ("wv_dv.weight", sa.v_proj.weight), ("wo_ud.weight", sa.o_proj.weight),
            ("gate_attn.weight", sa.gate_proj.weight), ("wr_du.weight", sa.r_proj.weight),
            ("attn_sink_proj.weight", sa.sink_proj.weight), ("q_l2_clip.scale", sa.q_l2_clip.scale),
            ("rel_l2_clip.scale", sa.rel_l2_clip.scale), ("rel_logits_proj.proj", sa.rel_logits_proj.proj),
        ):
            put(f"{ap}.{dst}", src, keep_fp32=(dst.endswith(".scale")))
        if layer.is_full:
            put(f"{ap}.k_sconv.static_w", sa.k_sconv.static_weight, keep_fp32=True)
            put(f"{ap}.k_sconv.weight_proj", sa.k_sconv.weight_proj.weight)
            put(f"{ap}.v_sconv.static_w", sa.v_sconv.static_weight, keep_fp32=True)
            put(f"{ap}.v_sconv.weight_proj", sa.v_sconv.weight_proj.weight)
        else:
            put(f"{ap}.k_sconv.weight", sa.k_sconv.weight.t().unsqueeze(1), keep_fp32=True)
            put(f"{ap}.v_sconv.weight", sa.v_sconv.weight.t().unsqueeze(1), keep_fp32=True)
        mp, mlp = f"{lp}.mlp.experts", layer.mlp
        put(f"{lp}.mlp.gate.weight", mlp.gate.weight, keep_fp32=True)
        put(f"{lp}.mlp.gate.bias", mlp.gate.e_score_correction_bias, keep_fp32=True)
        w13 = mlp.gate_up_proj.detach().cpu()
        e_loc, r_dim, _ = w13.shape
        w13_int = w13.reshape(e_loc, 2, r_dim // 2, -1).transpose(1, 2).reshape(e_loc, r_dim, -1)
        put(f"{mp}.w13_weight", w13_int)
        put(f"{mp}.w2_weight", mlp.down_proj)

    if m.loop_layers is not None:
        cq_list, ckv_list = [], []
        for i, ll in enumerate(m.loop_layers):
            l_idx = cfg.loop_core_start + i
            q4 = ll.msg_query.query.detach().cpu()
            cq_list.extend([q4[0], q4[3]])
            ckv_list.extend([q4[1], q4[2]])
            for j, cname in enumerate(("attn", "k", "v", "mlp")):
                put(f"model.llm.layers.{l_idx}.controllers.{cname}.down_weight", ll.controllers[j].ctrl_down.weight)
                put(f"model.llm.layers.{l_idx}.controllers.{cname}.forget_weight", ll.controllers[j].ctrl_forget.weight, keep_fp32=True)
                put(f"model.llm.layers.{l_idx}.controllers.{cname}.gain_weight", ll.controllers[j].ctrl_gain.weight, keep_fp32=True)
        put("model.llm.middle_cycle_cross_pass_queries", torch.stack(cq_list, dim=0), keep_fp32=True)
        put("model.llm.middle_cycle_cross_pass_kv_queries", torch.stack(ckv_list, dim=0), keep_fp32=True)

    vt = getattr(model, "vision_tower", None)
    if vt is not None:
        for key, src in (
            ("model.visual.backbone.embeddings.class_embedding", vt.embeddings.class_embedding),
            ("model.visual.backbone.embeddings.cls_position_embedding", vt.embeddings.cls_position_embedding),
            ("model.visual.backbone.embeddings.patch_embedding.weight", vt.embeddings.patch_embedding.weight),
            ("model.visual.backbone.embeddings.position_embedding", vt.embeddings.position_embedding.weight),
            ("model.visual.backbone.ln_pre.weight", vt.pre_layernorm.weight),
            ("model.visual.backbone.ln_pre.bias", vt.pre_layernorm.bias),
            ("model.visual.proj_in.weight", vt.merger.linear_1.weight),
            ("model.visual.proj_out.weight", vt.merger.linear_2.weight),
        ):
            put(key, src)
        for i, vl in enumerate(vt.layers):
            vp = f"model.visual.backbone.layers.{i}"
            for key, src in (
                (f"{vp}.ln_1.weight", vl.layernorm_before.weight),
                (f"{vp}.ln_1.bias", vl.layernorm_before.bias),
                (f"{vp}.ln_2.weight", vl.layernorm_after.weight),
                (f"{vp}.ln_2.bias", vl.layernorm_after.bias),
                (f"{vp}.ls_1.gamma", vl.lambda_1),
                (f"{vp}.ls_2.gamma", vl.lambda_2),
                (f"{vp}.mlp.c_fc.weight", vl.mlp.fc1.weight),
                (f"{vp}.mlp.c_fc.bias", vl.mlp.fc1.bias),
                (f"{vp}.mlp.c_proj.weight", vl.mlp.fc2.weight),
                (f"{vp}.mlp.c_proj.bias", vl.mlp.fc2.bias),
                (f"{vp}.self_attn.q_proj.weight", vl.self_attn.q_proj.weight),
                (f"{vp}.self_attn.q_proj.bias", vl.self_attn.q_proj.bias),
                (f"{vp}.self_attn.k_proj.weight", vl.self_attn.k_proj.weight),
                (f"{vp}.self_attn.k_proj.bias", vl.self_attn.k_proj.bias),
                (f"{vp}.self_attn.v_proj.weight", vl.self_attn.v_proj.weight),
                (f"{vp}.self_attn.v_proj.bias", vl.self_attn.v_proj.bias),
                (f"{vp}.self_attn.out_proj.weight", vl.self_attn.out_proj.weight),
                (f"{vp}.self_attn.out_proj.bias", vl.self_attn.out_proj.bias),
            ):
                put(key, src)

    # Shard cleanly into <= 4.5 GiB safetensors shards so OSS writes and HF reloads stay fast.
    max_shard_bytes = 4 * 1024**3
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k in sorted(tensors):
        t = tensors[k]
        nb = t.numel() * t.element_size()
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nb
    if cur:
        shards.append(cur)

    for old in out.glob("model*.safetensors"):
        old.unlink()
    wmap: dict[str, str] = {}
    total_size = 0
    n_shards = len(shards)
    with tempfile.TemporaryDirectory(prefix="ink2_st_") as stage_dir:
        stage_root = Path(stage_dir)
        for idx, sh in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_shard = stage_root / fname
            save_file(sh, str(tmp_shard))
            shutil.copyfile(tmp_shard, out / fname)
            tmp_shard.unlink()
            for k, t in sh.items():
                wmap[k] = fname
                total_size += t.numel() * t.element_size()
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2) + "\n",
        encoding="utf-8",
    )

    if parent_dir is not None:
        proot = Path(parent_dir)
        for item_name in (
            "chat_template.jinja",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "tiktoken",
        ):
            src_item = proot / item_name
            dst_item = out / item_name
            if src_item.is_dir():
                if dst_item.exists():
                    shutil.rmtree(dst_item)
                shutil.copytree(src_item, dst_item)
            elif src_item.is_file():
                shutil.copy2(src_item, dst_item)
        cfg_file = proot / "config.json"
        if cfg_file.is_file():
            cfg_json = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg_json.pop("quantization_config", None)
            (out / "config.json").write_text(json.dumps(cfg_json, indent=2) + "\n", encoding="utf-8")

    return {"output_dir": str(out.resolve()), "tensors": len(tensors), "shards": n_shards, "total_bytes": total_size}


update_inkling2_router_biases = update_router_biases


def _inkling2_exec_layer_counts(config: NativeInkling2Config) -> tuple[int, int, int]:
    layers = int(config.num_hidden_layers)
    cs, ce, npass = int(getattr(config, "loop_core_start", 0)), int(getattr(config, "loop_core_end", 0)), int(getattr(config, "loop_num_passes", 1))
    has_loop = npass > 1 and 0 <= cs < ce <= layers
    exec_slide = exec_full = 0
    for i in range(layers):
        mult = npass if (has_loop and cs <= i < ce) else 1
        if config.layer_types[i] == "hybrid_sliding":
            exec_slide += mult
        else:
            exec_full += mult
    return exec_slide, exec_full, exec_slide + exec_full


def inkling2_model_flops(config: NativeInkling2Config, n: int, *, backward: bool = True) -> float:
    """Useful per-token matrix + attention FLOPs for Inkling-2."""
    w = int(config.hidden_size)
    inter = int(config.moe_intermediate_size)
    topk = int(config.num_experts_per_tok)
    d_rel = int(config.d_rel)
    n_slide, n_full, exec_layers = _inkling2_exec_layer_counts(config)
    variant, scope = str(getattr(config, "attn_variant", "normal")), str(getattr(config, "attn_scope", "global"))
    sw, te = int(getattr(config, "short_window", 4)), int(getattr(config, "triadic_feature_dim", 4))
    hs, hks, ds = int(config.swa_num_attention_heads), int(config.swa_num_key_value_heads), int(config.swa_head_dim)
    hf, hkf, df = int(config.num_attention_heads), int(config.num_key_value_heads), int(config.head_dim)
    slide_simp, slide_tri = _higher_attn_flags(variant, scope, True)
    full_simp, _ = _higher_attn_flags(variant, scope, False)
    slide_extra = (2 * hks * ds * w) if slide_simp else (
        w * (((hs + hks) * te if te > 1 else 0) + hks * te + hks) if slide_tri else w * (hs * d_rel + hs)
    )
    full_extra = (2 * hkf * df * w) if full_simp else w * (hf * d_rel + hf)
    attn_matrices = n_slide * (w * ds * (2 * hs + 2 * hks) + w * hs * ds + slide_extra) + n_full * (
        w * df * (2 * hf + 2 * hkf) + w * hf * df + full_extra
    )
    if variant == "normal" and int(getattr(config, "loop_num_passes", 1)) == 1:
        attn_matrices = n_slide * (w * ds * (2 * hs + 2 * hks) + w * (hs * d_rel + hs)) + n_full * (
            w * df * (2 * hf + 2 * hkf) + w * (hf * d_rel + hf)
        )
    moe_matrices = exec_layers * topk * 3 * w * inter
    head_matrices = int(config.unpadded_vocab_size) * w
    matrices = attn_matrices + moe_matrices + head_matrices
    if float(getattr(config, "mtp_loss_weight", 0.0)) > 0.0:
        n_mtp = max(1, int(getattr(config, "num_nextn_predict_layers", 0)))
        mtp_inter = int(getattr(config, "mtp_intermediate_size", 0) or (2 * inter))
        matrices += n_mtp * (2 * w * w + 3 * w * mtp_inter + int(config.unpadded_vocab_size) * w)
    cs, ce, npass = int(getattr(config, "loop_core_start", 0)), int(getattr(config, "loop_core_end", 0)), int(getattr(config, "loop_num_passes", 1))
    if npass > 1 and str(getattr(config, "loop_controller", "scalar")) == "cross_pass" and 0 <= cs < ce <= int(config.num_hidden_layers):
        matrices += (npass - 1) * (ce - cs) * 16 * int(getattr(config, "loop_gate_rank", 64)) * w
    if slide_tri:
        slide_core = (6 if backward else 2) * n_slide * (hs + 2 * hks) * te * ds * ds
    elif slide_simp:
        slide_core = (12 if backward else 4) * hs * ds * n_slide * causal_triples(n, min(sw, config.sliding_window_size), config.sliding_window_size) / max(1, n)
    else:
        slide_core = (12 if backward else 4) * hs * ds * n_slide * causal_pairs(n, config.sliding_window_size) / max(1, n)
    full_pairs = n_full * causal_pairs(n, n)
    if full_simp:
        full_triples = n_full * causal_triples(n, min(sw, n), n)
        full_core = (12 if backward else 4) * hf * df * (full_pairs + full_triples) / max(1, n)
    elif variant in ("sparse", "sparse_async"):
        sparse_budget = (
            int(getattr(config, "async_prefix_size", 512))
            + int(config.sliding_window_size)
            + int(getattr(config, "sparse_topk", 64))
        )
        sparse_pairs = n_full * causal_pairs(n, max(1, sparse_budget))
        full_core = (12 if backward else 4) * hf * df * sparse_pairs / max(1, n)
    else:
        full_core = (12 if backward else 4) * hf * df * full_pairs / max(1, n)
    return (6 if backward else 2) * matrices + slide_core + full_core


def inkling2_metadata(model: NativeInkling2ForCausalLM) -> dict:
    cfg = model.config
    local_params = sum(p.numel() for p in model.parameters())
    expert_local_params = sum(
        p.numel() for name, p in model.named_parameters() if "gate_up_proj" in name or "down_proj" in name
    )
    global_params = (local_params - expert_local_params) + expert_local_params * int(cfg.ep_size)
    _, _, exec_total = _inkling2_exec_layer_counts(cfg)
    return {
        "arch": "inkling2",
        "preset": cfg.preset,
        "attn_variant": str(getattr(cfg, "attn_variant", "normal")),
        "attn_scope": str(getattr(cfg, "attn_scope", "global")),
        "short_window": int(getattr(cfg, "short_window", 4)),
        "ep_size": int(cfg.ep_size),
        "ep_rank": int(cfg.ep_rank),
        "layers": int(cfg.num_hidden_layers),
        "exec_layers": int(exec_total),
        "global_layers": list(cfg.global_layers),
        "hidden_size": int(cfg.hidden_size),
        "moe_intermediate_size": int(cfg.moe_intermediate_size),
        "n_routed_experts": int(cfg.n_routed_experts),
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "vocab_size": int(cfg.vocab_size),
        "unpadded_vocab_size": int(cfg.unpadded_vocab_size),
        "global_parameters": int(global_params),
        "per_rank_parameters": int(local_params),
        "param_delta": 0,
        "ffn_param_delta": 0,
        "compensation_parameters": 0,
        "async_token_shift": int(getattr(cfg, "async_token_shift", 0)),
        "async_layer_shift": int(getattr(cfg, "async_layer_shift", 0)),
        "async_layers": list(getattr(cfg, "resolved_async_layers", ())),
        "async_prefix_size": int(getattr(cfg, "async_prefix_size", 512)),
        "sparse_topk": int(getattr(cfg, "sparse_topk", 64)),
    }


def inkling2_mm_model_flops(
    model_or_config,
    n: int,
    *,
    mm_vision_token_fraction: float = 0.0,
    backward: bool = True,
) -> float:
    """Useful per-LM-token FLOPs for multimodal Inkling-2 (text backbone + amortized ViT)."""
    text_cfg = model_or_config.config if hasattr(model_or_config, "config") else model_or_config
    base = inkling2_model_flops(text_cfg, n, backward=backward)
    v_cfg = getattr(model_or_config, "vision_config", None)
    if v_cfg is not None and mm_vision_token_fraction > 0.0:
        vit_per_vis_tok = vision_model_flops(v_cfg, 100, backward=backward) / 100.0
        base += vit_per_vis_tok * float(mm_vision_token_fraction)
    return base


def inkling2_mm_metadata(model: NativeInkling2ForConditionalGeneration) -> dict:
    meta = inkling2_metadata(model)
    vis_params = sum(p.numel() for p in model.vision_tower.parameters())
    mtp_params = sum(p.numel() for p in model.model.mtp_layers.parameters()) if model.model.mtp_layers is not None else 0
    meta.update(
        {
            "arch": "inkling2_mm",
            "vision_preset": str(model.vision_config.preset),
            "vision_hidden_size": int(model.vision_config.hidden_size),
            "vision_layers": int(model.vision_config.num_hidden_layers),
            "vision_parameters": int(vis_params),
            "mtp_parameters": int(mtp_params),
            "eos_token_id": int(getattr(model.config, "eos_token_id", 248044)),
            "image_token_id": int(model.image_token_id),
            "modality_router_sep": bool(model.modality_router_sep),
        }
    )
    return meta


__all__ = [
    "Inkling2FullAttention",
    "Inkling2MTPModule",
    "Inkling2SlidingAttention",
    "Inkling2TextModel",
    "NativeInkling2Config",
    "NativeInkling2ForCausalLM",
    "NativeInkling2ForConditionalGeneration",
    "async_shift_tokens",
    "export_inkling2_mm_safetensors",
    "inkling2_metadata",
    "inkling2_mm_metadata",
    "inkling2_mm_model_flops",
    "inkling2_model_flops",
    "load_inkling2",
    "load_inkling2_checkpoint",
    "load_inkling2_mm",
    "load_inkling2_mm_checkpoint",
    "update_inkling2_router_biases",
]
