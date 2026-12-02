"""Native Inkling-2-Mini & looped EP8 SM103 MoE architecture implementation."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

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
from archlab.architectures.tilelang_attention import inkling2_attention
from archlab.architectures.tilelang_ops import tl_sigmoid_mul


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
            num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass",
            log_scaling_n_floor=8192, max_position_embeddings=1048576,
        ),
        "tml-d24-varloop": dict(
            vocab_size=201024, unpadded_vocab_size=200058, hidden_size=2304, moe_intermediate_size=1152,
            num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
            swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128, sliding_window_size=1024,
            d_rel=16, rel_extent=1024, n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
            n_layers_per_attn_res_block=6, global_interval=6, loop_core_start=6, loop_core_end=18,
            loop_num_passes=3, loop_gate_rank=64, loop_controller="cross_pass", varloop=True,
            log_scaling_n_floor=8192, max_position_embeddings=1048576,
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
            gradient_checkpointing=False,
        )
        base.update(self.PRESETS[preset])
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
        qp = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim)
        kp = self.k_sconv(self.k_proj(kh)).view(b, s, self.num_key_value_heads, self.head_dim)
        vp = self.v_sconv(self.v_proj(vh)).view(b, s, self.num_key_value_heads, self.head_dim)
        if loom is not None:
            qp, kp, vp = loom.project(qp, kp, vp)
        q, k, v = self.q_l2_clip(qp), self.k_l2_clip(kp), self.v_norm(vp)
        gate = self.gate_proj(hidden_states)
        if self.use_simplicial:
            attn_out = forward_simplicial_branch(
                kh, q, k, v, self.short_kv_proj, self.num_key_value_heads, self.head_dim,
                self.short_window, self.sliding_window, self.scaling, self.simplicial_kernel, doc_id=doc_id,
            )
        elif self.use_triadic:
            attn_out = forward_triadic_branch(self, hidden_states, q, k, v, self.scaling, doc_id=doc_id)
        else:
            qr = self.rel_l2_clip(self.r_proj(hidden_states).view(b, s, self.num_heads, -1))
            attn_out = inkling2_attention(
                q, k, v, self.sink_proj(hidden_states), self.sliding_window, self.scaling,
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
        qp = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim)
        kp = self.k_sconv(self.k_proj(key_hidden_states), key_hidden_states).view(
            b, s, self.num_key_value_heads, self.head_dim
        )
        vp = self.v_sconv(self.v_proj(value_hidden_states), value_hidden_states).view(
            b, s, self.num_key_value_heads, self.head_dim
        )
        if loom is not None:
            qp, kp, vp = loom.project(qp, kp, vp)
        q, k, v = self.q_l2_clip(qp), self.k_l2_clip(kp), self.v_norm(vp)
        gate = self.gate_proj(hidden_states)
        r_proj = self.rel_l2_clip(self.r_proj(hidden_states).view(b, s, self.num_heads, -1))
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
        attn_out = inkling2_attention(
            q, k, v, self.sink_proj(hidden_states), 0, self.scaling,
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
        self.is_full = bool(full)
        self.attention_type = "full_attention" if full else "sliding_attention"
        self.is_block_boundary = (layer_idx % int(config.n_layers_per_attn_res_block)) == 0
        self.attention_input = (
            BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=(3 if full else 1))
            if layer_idx > 0
            else None
        )
        self.mlp_input = BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=1)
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
                c, ms = loop_ctx[0].controllers, loop_ctx[1]
                q_h, k_h, v_h = c[0](q_h, ms[0]), c[1](k_h, ms[1]), c[2](v_h, ms[2])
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
                c, ms = loop_ctx[0].controllers, loop_ctx[1]
                attn_out = self.self_attn(
                    self.input_layernorm(c[0](h_in, ms[0]), force_bf16=fb),
                    self.input_layernorm(c[1](h_in, ms[1]), force_bf16=fb),
                    self.input_layernorm(c[2](h_in, ms[2]), force_bf16=fb),
                    loom=loom,
                    doc_id=doc_id,
                )
            else:
                attn_out = self.self_attn(self.input_layernorm(h_in, force_bf16=fb), loom=loom, doc_id=doc_id)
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
            out = residual + self.post_mlp_convolution(self.mlp(self.post_attention_layernorm(m_h, force_bf16=True)))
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
        out = (residual + self.post_mlp_convolution(self.mlp(self.post_attention_layernorm(m_h, force_bf16=fb)))).to(dtype)
        return apply_visit_gain(residual.to(dtype), out, gains[1]) if gains is not None else out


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
        self.final_input = BlockAttentionResidual(config.hidden_size, eps=config.rms_norm_eps, gated=False, num_queries=1)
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

    def _run_layer(self, decoder_layer, hidden_states, block_states, position_ids, loop_ctx=None, matrix=None, gains=None, doc_id=None):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and matrix is None:
            def _fn(h, bs):
                return decoder_layer(h, bs, position_ids=position_ids, loop_ctx=loop_ctx, matrix=None, gains=gains, doc_id=doc_id)
            new_hidden_states = grad_checkpoint(_fn, hidden_states, block_states, use_reentrant=False)
        else:
            new_hidden_states = decoder_layer(
                hidden_states, block_states, position_ids=position_ids, loop_ctx=loop_ctx, matrix=matrix, gains=gains, doc_id=doc_id
            )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            if self.has_loop and block_states.shape[-2] > 7:
                block_states = block_states[..., -7:, :].contiguous()
        return new_hidden_states, block_states

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand(input_ids.shape[0], -1)
        hidden_states = self.embed_tokens(input_ids)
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
        if not self.has_loop:
            for idx, decoder_layer in enumerate(self.layers):
                hidden_states, block_states = self._run_layer(
                    decoder_layer, hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id
                )
        else:
            passes = self._sample_varloop_passes() if (self.varloop and self.training) else self.loop_num_passes
            for idx in range(0, self.loop_core_start):
                hidden_states, block_states = self._run_layer(
                    self.layers[idx], hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id
                )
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
                            loop_ctx=lctx, matrix=m_ctx(idx, p == passes - 1), gains=p_gains(p), doc_id=doc_id,
                        )
            else:
                core_entry = hidden_states
                for p in range(passes):
                    if p > 0:
                        hidden_states = self.loop_gates[p - 1](hidden_states, core_entry)
                    for idx in range(self.loop_core_start, self.loop_core_end):
                        hidden_states, block_states = self._run_layer(
                            self.layers[idx], hidden_states, block_states, position_ids,
                            matrix=m_ctx(idx, p == passes - 1), gains=p_gains(p), doc_id=doc_id,
                        )
            for idx in range(self.loop_core_end, len(self.layers)):
                hidden_states, block_states = self._run_layer(
                    self.layers[idx], hidden_states, block_states, position_ids, matrix=m_ctx(idx), doc_id=doc_id
                )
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
) -> NativeInkling2ForCausalLM:
    """Instantiate `NativeInkling2ForCausalLM` with deterministic global + EP expert seeding."""
    overrides: dict[str, object] = {
        "ep_size": int(ep_size), "ep_rank": int(ep_rank), "varloop_seed": int(seed),
        "attn_variant": str(attn_variant), "attn_scope": str(attn_scope), "short_window": int(short_window),
        "simplicial_kernel": str(simplicial_kernel), "triadic_feature_dim": int(triadic_feature_dim),
        "matrix_stream": str(matrix_stream), "matrix_visits": str(matrix_visits), "visit_gains": bool(visit_gains),
        "branch_gate": float(branch_gate), "gradient_checkpointing": bool(gradient_checkpointing),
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
    config = NativeInkling2Config(preset=preset, **overrides)
    model = NativeInkling2ForCausalLM(config)
    std = float(config.initializer_range)
    with torch.no_grad():
        for name, param in model.named_parameters():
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
    return model


def load_inkling2_checkpoint(model: NativeInkling2ForCausalLM, ckpt_dir: str | Path) -> dict:
    """Load official Inkling-2-Mini NVFP4+MXFP8 safetensors checkpoint into `NativeInkling2ForCausalLM`."""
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
    nvfp4_cnt = mxfp8_cnt = 0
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
        nvfp4_cnt += int(is_fp4)
        mxfp8_cnt += int(not is_fp4)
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
            else:
                w_f8 = get_slice(f"{mp}.{bk}")[e0:e1].to(dev).float()
                s_u8 = get_slice(f"{mp}.{bk}_scale")[e0:e1].to(dev)
                r_dim = w_f8.shape[1]
                vals = (
                    w_f8.reshape(e_loc, r_dim, -1, 32)
                    * torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127).unsqueeze(-1)
                ).reshape(e_loc, r_dim, -1)
                del w_f8, s_u8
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
    missing = [n for n, p in model.named_parameters() if id(p) not in loaded]
    if missing:
        raise ValueError(f"unloaded inkling2 parameters: {missing[:8]}")
    return {"checkpoint": str(root.resolve()), "loaded_parameters": len(loaded), "nvfp4_layers": nvfp4_cnt, "mxfp8_layers": mxfp8_cnt}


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
        "compensation_parameters": 0,
    }


__all__ = [
    "Inkling2FullAttention",
    "Inkling2SlidingAttention",
    "Inkling2TextModel",
    "NativeInkling2Config",
    "NativeInkling2ForCausalLM",
    "inkling2_metadata",
    "inkling2_model_flops",
    "load_inkling2",
    "load_inkling2_checkpoint",
    "update_inkling2_router_biases",
]
