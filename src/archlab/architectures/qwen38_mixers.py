"""Pure sequence-mixer extensions, grouped MoE forward, and cost model for Qwen3.8-Flash-Next.

Provides zero-init, function-preserving TileLang mixer branches for controlled
RL comparisons across:
- ``normal``: native 36 GDN + 12 QSA layers (control)
- ``simp``: 2-simplicial short-window TileLang attention branch on the 12 full-attention layers
- ``triadic``: GQA-native Triadic-GDN TileLang recurrence branch on the 36 linear-attention layers

Contains no training/serving runtime or Megatron imports (enforced by tests/contracts/test_source_layout.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

from archlab.architectures.tilelang_attention import (
    MAX_SHORT_WINDOW,
    _train_short_slots,
    reference_simplicial,
    tilelang_attention,
)
from archlab.architectures.tilelang_delta import (
    SUPPORTED_FEATURE_DIMS,
    triadic_gdn_attention,
    triadic_gdn_prefill,
    triadic_gdn_step,
)
from archlab.architectures.tilelang_paged import tilelang_paged_attention

DEFAULT_BF16_PEAK_FLOPS = float(os.environ.get("ARCHLAB_PEAK_BF16_FLOPS", "1.0e15"))

# Qwen3.8-Flash-Next (qwen4_exp) backbone constants
QWEN38_HIDDEN_SIZE = 2560
QWEN38_NUM_LAYERS = 48
QWEN38_NUM_GDN_LAYERS = 36
QWEN38_NUM_QSA_LAYERS = 12
QWEN38_VOCAB_SIZE = 248320
QWEN38_NUM_EXPERTS = 512
QWEN38_TOP_K = 10
QWEN38_MOE_INTERMEDIATE = 640
QWEN38_SHARED_INTERMEDIATE = 640
QWEN38_HC_COUNT = 4
QWEN38_HC_LOWRANK = 320
QWEN38_PLE_VOCAB = 320_001_536
QWEN38_PLE_HEAD_DIM = 160
QWEN38_PLE_EMBED_DIM = 2560


@dataclass(frozen=True)
class Qwen38MixerConfig:
    """Configuration for Qwen3.8-Flash-Next sequence-mixer architecture arms."""

    variant: Literal["normal", "simp", "triadic"] = "normal"
    backend: Literal["tilelang", "reference"] = "tilelang"
    hidden_size: int = QWEN38_HIDDEN_SIZE
    num_hidden_layers: int = QWEN38_NUM_LAYERS
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    rotary_dim: int = 64

    # 2-simplicial short-window branch on the 12 full_attention layers
    short_window: int = 4
    long_window: int = 512
    simplicial_query_heads: int = 24
    simplicial_kv_heads: int = 8
    simplicial_head_dim: int = 128
    simplicial_kernel: Literal["virtual", "key_owned", "joint"] = "virtual"

    # Triadic-GDN higher-order recurrence branch on the 36 linear_attention layers
    triadic_query_heads: int = 8
    triadic_kv_heads: int = 8
    triadic_head_dim: int = 128
    triadic_feature_dim: int = 8

    def __post_init__(self) -> None:
        if self.variant not in ("normal", "simp", "triadic"):
            raise ValueError(f"Unsupported variant: {self.variant!r}")
        if self.backend not in ("tilelang", "reference"):
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        if not 1 <= self.short_window <= MAX_SHORT_WINDOW:
            raise ValueError(f"short_window must be in [1, {MAX_SHORT_WINDOW}], got {self.short_window}")
        if self.long_window < self.short_window:
            raise ValueError("long_window must be >= short_window")
        if self.simplicial_head_dim != 128 or self.triadic_head_dim != 128:
            raise ValueError("TileLang attention/delta kernels require head_dim == 128")
        if self.simplicial_query_heads % self.simplicial_kv_heads != 0:
            raise ValueError("simplicial_query_heads must be divisible by simplicial_kv_heads")
        if self.triadic_query_heads % self.triadic_kv_heads != 0:
            raise ValueError("triadic_query_heads must be divisible by triadic_kv_heads")
        if self.triadic_feature_dim not in SUPPORTED_FEATURE_DIMS:
            raise ValueError(
                f"triadic_feature_dim={self.triadic_feature_dim} not in {SUPPORTED_FEATURE_DIMS}"
            )
        if self.rotary_dim % 2 != 0 or not 0 < self.rotary_dim <= 128:
            raise ValueError("rotary_dim must be an even integer in (0, 128]")

    @property
    def selected_short_tile(self) -> int | None:
        """TileLang kernel tile size selected from ``short_window``."""
        if self.variant != "simp":
            return None
        return _train_short_slots(self.short_window)


class OnePlusRMSNorm(nn.Module):
    """Zero-centered ``(1 + weight)`` RMSNorm matching Qwen4Exp normalization."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_1d_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
) -> torch.Tensor:
    """Apply partial Neox-style RoPE to ``x[..., :rotary_dim]`` from integer positions.

    Accepts ``x`` shaped ``[B, T, H, D]`` with ``positions [B, T]`` or ``x [T, H, D]``
    with ``positions [T]`` (or ``[3, T]`` MRoPE where row 0 holds text positions).
    """
    if x.ndim == 3 and positions.ndim == 2:
        positions = positions[0]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim)
    )
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    emb = torch.cat((angles, angles), dim=-1).unsqueeze(-2)
    cos = emb.cos()
    sin = emb.sin()
    x_rope = x[..., :rotary_dim].float()
    x_rotated = (x_rope * cos) + (_rotate_half(x_rope) * sin)
    return torch.cat((x_rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1)


class SimplicialShortBranch(nn.Module):
    """Zero-initialized 2-simplicial short-window attention residual branch.

    Supports both full-sequence training (``forward_sequence``) via ``tilelang_attention``
    with tight ``_train_short_slots(short_window)`` tiling and tensor-parallel paged
    serving/rollout (``forward_paged``) via ``tilelang_paged_attention``.
    """

    def __init__(
        self,
        cfg: Qwen38MixerConfig,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if cfg.simplicial_query_heads % tp_size != 0 or cfg.simplicial_kv_heads % tp_size != 0:
            raise ValueError(
                f"TP={tp_size} must divide simplicial heads ({cfg.simplicial_query_heads}, {cfg.simplicial_kv_heads})"
            )
        self.cfg = cfg
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.backend = cfg.backend
        self.short_window = int(cfg.short_window)
        self.long_window = int(cfg.long_window)
        self.head_dim = int(cfg.simplicial_head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.rope_theta = float(cfg.rope_theta)
        self.scaling = self.head_dim**-0.5
        self.total_hq = int(cfg.simplicial_query_heads)
        self.total_hk = int(cfg.simplicial_kv_heads)
        self.hq_local = self.total_hq // self.tp_size
        self.hk_local = self.total_hk // self.tp_size

        h = cfg.hidden_size
        self.q_gate_proj = nn.Linear(h, self.hq_local * 2 * self.head_dim, bias=False, dtype=dtype)
        self.k1_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.v1_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.k2_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.v2_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.q_norm = OnePlusRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=dtype)
        self.k1_norm = OnePlusRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=dtype)
        self.k2_norm = OnePlusRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=dtype)
        self.o_proj = nn.Linear(self.hq_local * self.head_dim, h, bias=False, dtype=dtype)

        self.reset_parameters()

    @property
    def selected_short_tile(self) -> int:
        return _train_short_slots(self.short_window)

    def reset_parameters(self) -> None:
        for proj in (self.q_gate_proj, self.k1_proj, self.v1_proj, self.k2_proj, self.v2_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        for norm in (self.q_norm, self.k1_norm, self.k2_norm):
            nn.init.zeros_(norm.weight)
        # Strict zero-init keeps step-0 logits identical to the parent checkpoint.
        nn.init.zeros_(self.o_proj.weight)

    def _project_qkv(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = hidden_states.shape[:-1]
        qg = self.q_gate_proj(hidden_states).view(*lead, self.hq_local, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        k1 = self.k1_proj(hidden_states).view(*lead, self.hk_local, self.head_dim)
        v1 = self.v1_proj(hidden_states).view(*lead, self.hk_local, self.head_dim)
        k2 = self.k2_proj(hidden_states).view(*lead, self.hk_local, self.head_dim)
        v2 = self.v2_proj(hidden_states).view(*lead, self.hk_local, self.head_dim)

        q = apply_1d_partial_rope(
            self.q_norm(q), positions, rotary_dim=self.rotary_dim, theta=self.rope_theta
        )
        k1 = apply_1d_partial_rope(
            self.k1_norm(k1), positions, rotary_dim=self.rotary_dim, theta=self.rope_theta
        )
        k2 = apply_1d_partial_rope(
            self.k2_norm(k2), positions, rotary_dim=self.rotary_dim, theta=self.rope_theta
        )
        return q, gate, k1, v1, k2, v2

    def forward_sequence(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Full-sequence forward over ``[B, T, H]`` with gradients enabled."""
        q, gate, k1, v1, k2, v2 = self._project_qkv(hidden_states, positions)
        if self.backend == "reference" or not q.is_cuda:
            attn_out = reference_simplicial(
                q.float(),
                k1.float(),
                k2.float(),
                v1.float(),
                v2.float(),
                self.short_window,
                min(self.long_window, q.shape[1]),
                scale=self.scaling,
            )
        else:
            attn_out = tilelang_attention(
                q.to(torch.bfloat16).contiguous(),
                k2.to(torch.bfloat16).contiguous(),
                v2.to(torch.bfloat16).contiguous(),
                scaling=self.scaling,
                long_window=self.long_window,
                short=(k1.to(torch.bfloat16).contiguous(), v1.to(torch.bfloat16).contiguous()),
                short_window=self.short_window,
                simplicial_kernel=self.cfg.simplicial_kernel,
            )
        gated = (attn_out.to(q.dtype) * torch.sigmoid(gate)).flatten(-2)
        return self.o_proj(gated)

    @torch.no_grad()
    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        short_cache: torch.Tensor,
        long_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        token_seq: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        *,
        sink_slot_base: int | None = None,
    ) -> torch.Tensor:
        """Inference/rollout paged forward over ragged ``[num_tokens, H]`` inputs."""
        num_actual = int(slot_mapping.shape[0])
        if num_actual == 0:
            return torch.zeros_like(hidden_states)
        pos_1d = positions[0] if positions.ndim == 2 else positions
        x_act = hidden_states[:num_actual]
        pos_act = pos_1d[:num_actual]
        slots = slot_mapping.long()
        if sink_slot_base is not None:
            valid = (slots >= 0) & (slots < sink_slot_base)
            sink_slots = max(1, int(short_cache.shape[1] * short_cache.shape[2]) - sink_slot_base)
            offsets = (
                torch.arange(slots.numel(), device=slots.device, dtype=slots.dtype) % sink_slots
            )
            safe_slots = torch.where(valid, slots, sink_slot_base + offsets)
            pos_safe = torch.where(valid, pos_act.to(torch.int32), 0)
            q, gate, k1, v1, k2, v2 = self._project_qkv(x_act, pos_safe)
            block_size = short_cache.shape[2]
            blk = safe_slots // block_size
            off = safe_slots % block_size
            short_cache[0, blk, off] = k1.to(short_cache.dtype)
            short_cache[1, blk, off] = v1.to(short_cache.dtype)
            long_cache[0, blk, off] = k2.to(long_cache.dtype)
            long_cache[1, blk, off] = v2.to(long_cache.dtype)
            max_req = max(0, int(block_table.shape[0]) - 1)
            tseq_safe = torch.where(
                valid, token_seq[:num_actual].to(torch.int32).clamp(0, max_req), 0
            )
            pos_arg = pos_safe
        else:
            q, gate, k1, v1, k2, v2 = self._project_qkv(x_act, pos_act)
            valid = slots >= 0
            if bool(valid.any()):
                vslots = slots[valid]
                block_size = short_cache.shape[2]
                blk = vslots // block_size
                off = vslots % block_size
                short_cache[0, blk, off] = k1[valid].to(short_cache.dtype)
                short_cache[1, blk, off] = v1[valid].to(short_cache.dtype)
                long_cache[0, blk, off] = k2[valid].to(long_cache.dtype)
                long_cache[1, blk, off] = v2[valid].to(long_cache.dtype)
            tseq_safe = token_seq[:num_actual].to(torch.int32)
            pos_arg = pos_act.to(torch.int32)

        out = tilelang_paged_attention(
            q.to(torch.bfloat16).contiguous(),
            short_cache,
            long_cache,
            block_table.to(torch.int32).contiguous(),
            tseq_safe.contiguous(),
            pos_arg.contiguous(),
            short_window=self.short_window,
            long_window=self.long_window,
            scaling=self.scaling,
            query_start_loc=query_start_loc.to(torch.int32).contiguous()
            if query_start_loc is not None
            else None,
        )
        if sink_slot_base is not None:
            out = out * valid.to(out.dtype).view(-1, 1, 1)
        out_act = self.o_proj((out.to(q.dtype) * torch.sigmoid(gate)).flatten(-2))
        if hidden_states.shape[0] == num_actual:
            return out_act
        full_out = torch.zeros_like(hidden_states)
        full_out[:num_actual] = out_act
        return full_out

    def load_from_full_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        """Load weights from an unsharded full-checkpoint state_dict, slicing for TP."""
        r = self.tp_rank
        hq_span = self.hq_local * self.head_dim
        hk_span = self.hk_local * self.head_dim
        q_span = 2 * hq_span

        self.q_gate_proj.weight.data.copy_(full_sd["q_gate_proj.weight"][r * q_span : (r + 1) * q_span])
        for name in ("k1_proj", "v1_proj", "k2_proj", "v2_proj"):
            getattr(self, name).weight.data.copy_(full_sd[f"{name}.weight"][r * hk_span : (r + 1) * hk_span])
        for name in ("q_norm", "k1_norm", "k2_norm"):
            getattr(self, name).weight.data.copy_(full_sd[f"{name}.weight"])
        self.o_proj.weight.data.copy_(full_sd["o_proj.weight"][:, r * hq_span : (r + 1) * hq_span])


class TriadicGDNBranch(nn.Module):
    """Zero-initialized GQA-native Triadic Gated DeltaNet branch over ``[B, T, H]``.

    Adds rank-``E`` bilinear state interactions powered by ``tilelang_delta`` while keeping
    step-0 outputs identically zero via zero-initialized ``o_proj``.
    """

    def __init__(
        self,
        cfg: Qwen38MixerConfig,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if cfg.triadic_query_heads % tp_size != 0 or cfg.triadic_kv_heads % tp_size != 0:
            raise ValueError(
                f"TP={tp_size} must divide triadic heads ({cfg.triadic_query_heads}, {cfg.triadic_kv_heads})"
            )
        self.cfg = cfg
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.backend = cfg.backend
        self.head_dim = int(cfg.triadic_head_dim)
        self.feature_dim = int(cfg.triadic_feature_dim)
        self.scaling = self.head_dim**-0.5
        self.hq_local = cfg.triadic_query_heads // self.tp_size
        self.hk_local = cfg.triadic_kv_heads // self.tp_size

        h = cfg.hidden_size
        e = self.feature_dim
        self.q_gate_proj = nn.Linear(h, self.hq_local * 2 * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(h, self.hk_local * self.head_dim, bias=False, dtype=dtype)
        self.k2_proj = nn.Linear(h, self.hk_local * e, bias=False, dtype=dtype)
        self.q2_proj = nn.Linear(h, self.hq_local * e, bias=False, dtype=dtype)
        self.a_proj = nn.Linear(h, self.hk_local * e, bias=False, dtype=dtype)
        self.b_proj = nn.Linear(h, self.hk_local, bias=False, dtype=dtype)
        self.A_log = nn.Parameter(torch.empty(self.hk_local, e, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.ones(self.hk_local, e, dtype=torch.float32))
        self.out_norm = OnePlusRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=dtype)
        self.o_proj = nn.Linear(self.hq_local * self.head_dim, h, bias=False, dtype=dtype)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for proj in (
            self.q_gate_proj,
            self.k_proj,
            self.v_proj,
            self.k2_proj,
            self.q2_proj,
            self.a_proj,
            self.b_proj,
        ):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.A_log.copy_(torch.empty_like(self.A_log).uniform_(0.1, 4.0).log_())
            self.dt_bias.fill_(1.0)
        nn.init.zeros_(self.out_norm.weight)
        # Strict zero-init keeps step-0 logits identical to the parent checkpoint.
        nn.init.zeros_(self.o_proj.weight)

    def _project_params(
        self, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        lead = hidden_states.shape[:-1]
        qg = self.q_gate_proj(hidden_states).view(*lead, self.hq_local, 2 * self.head_dim)
        q_raw, gate = qg.chunk(2, dim=-1)
        k_raw = self.k_proj(hidden_states).view(*lead, self.hk_local, self.head_dim)
        v = self.v_proj(hidden_states).view(*lead, self.hk_local, self.head_dim).to(torch.bfloat16)
        k2_raw = self.k2_proj(hidden_states).view(*lead, self.hk_local, self.feature_dim)
        q2_raw = self.q2_proj(hidden_states).view(*lead, self.hq_local, self.feature_dim)
        a_raw = self.a_proj(hidden_states).view(*lead, self.hk_local, self.feature_dim)
        b_raw = self.b_proj(hidden_states)

        q = F.normalize(q_raw.float(), p=2.0, dim=-1, eps=1e-6).to(torch.bfloat16)
        k = F.normalize(k_raw.float(), p=2.0, dim=-1, eps=1e-6).to(torch.bfloat16)
        k2 = F.normalize(F.softplus(k2_raw.float()), p=2.0, dim=-1, eps=1e-6)
        q2 = F.normalize(F.softplus(q2_raw.float()), p=2.0, dim=-1, eps=1e-6)
        g = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
        beta = torch.sigmoid(b_raw.float())
        return q, gate, k, v, k2, q2, g, beta

    def forward_sequence(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Full-sequence differentiable forward over ``[B, T, H]``."""
        q, gate, k, v, k2, q2, g, beta = self._project_params(hidden_states)
        backend = "reference" if (self.backend == "reference" or not q.is_cuda) else "tilelang"
        if backend == "reference":
            q, k, v = q.float(), k.float(), v.float()
        out = triadic_gdn_attention(q, k, v, k2, q2, g, beta, backend=backend, scale=self.scaling)
        gated = (self.out_norm(out.to(hidden_states.dtype)) * torch.sigmoid(gate)).flatten(-2)
        return self.o_proj(gated)

    @torch.no_grad()
    def forward_ragged(
        self,
        hidden_states: torch.Tensor,
        state_pool: torch.Tensor,
        *,
        num_actual_tokens: int,
        num_decodes: int,
        num_prefills: int,
        decode_state_indices: torch.Tensor | None = None,
        prefill_query_start_loc: torch.Tensor | None = None,
        prefill_state_indices: torch.Tensor | None = None,
        prefill_has_initial_state: torch.Tensor | None = None,
        sink_slot_base: int | None = None,
    ) -> torch.Tensor:
        """Inference/rollout ragged forward using ``triadic_gdn_prefill`` and ``triadic_gdn_step``."""
        if num_actual_tokens == 0:
            return torch.zeros_like(hidden_states)
        x_act = hidden_states[:num_actual_tokens]
        q, gate, k, v, k2, q2, g, beta = self._project_params(x_act)
        core_out = torch.zeros(
            (num_actual_tokens, self.hq_local, self.head_dim),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        # Decode tokens live at the front slice [0 : num_decodes] under non-spec vLLM batches.
        if num_decodes > 0:
            assert decode_state_indices is not None
            dec_slots = decode_state_indices[:num_decodes].long()
            if sink_slot_base is not None:
                valid = (dec_slots > 0) & (dec_slots < sink_slot_base)
                sink_slots = max(1, int(state_pool.shape[0]) - sink_slot_base)
                offsets = (
                    torch.arange(num_decodes, device=dec_slots.device, dtype=dec_slots.dtype)
                    % sink_slots
                )
                safe_slots = torch.where(valid, dec_slots, sink_slot_base + offsets)
                cur_state = state_pool.index_select(0, safe_slots)
                out_d, next_state = triadic_gdn_step(
                    q[:num_decodes],
                    k[:num_decodes],
                    v[:num_decodes],
                    k2[:num_decodes],
                    q2[:num_decodes],
                    g[:num_decodes],
                    beta[:num_decodes],
                    cur_state,
                    scale=self.scaling,
                )
                state_pool.index_copy_(0, safe_slots, next_state)
                core_out[:num_decodes] = (out_d * valid.to(out_d.dtype).view(-1, 1, 1)).to(
                    core_out.dtype
                )
            elif bool((valid := dec_slots >= 0).all()):
                cur_state = state_pool.index_select(0, dec_slots)
                out_d, next_state = triadic_gdn_step(
                    q[:num_decodes],
                    k[:num_decodes],
                    v[:num_decodes],
                    k2[:num_decodes],
                    q2[:num_decodes],
                    g[:num_decodes],
                    beta[:num_decodes],
                    cur_state,
                    scale=self.scaling,
                )
                state_pool.index_copy_(0, dec_slots, next_state)
                core_out[:num_decodes] = out_d.to(core_out.dtype)
            else:
                for i in range(num_decodes):
                    slot = int(dec_slots[i].item())
                    if slot < 0:
                        core_out[i].zero_()
                        continue
                    out_i, next_i = triadic_gdn_step(
                        q[i : i + 1],
                        k[i : i + 1],
                        v[i : i + 1],
                        k2[i : i + 1],
                        q2[i : i + 1],
                        g[i : i + 1],
                        beta[i : i + 1],
                        state_pool[slot : slot + 1],
                        scale=self.scaling,
                    )
                    state_pool[slot : slot + 1].copy_(next_i)
                    core_out[i] = out_i[0].to(core_out.dtype)

        # Prefill tokens occupy [num_decodes : num_actual_tokens].
        if num_prefills > 0:
            assert prefill_query_start_loc is not None and prefill_state_indices is not None
            cu_list = prefill_query_start_loc[: num_prefills + 1].tolist()
            slot_list = prefill_state_indices[:num_prefills].tolist()
            has_init_list = (
                prefill_has_initial_state[:num_prefills].tolist()
                if prefill_has_initial_state is not None
                else [False] * num_prefills
            )
            backend = "reference" if (self.backend == "reference" or not q.is_cuda) else "tilelang"
            for r in range(num_prefills):
                s_idx = int(num_decodes) + int(cu_list[r])
                e_idx = int(num_decodes) + int(cu_list[r + 1])
                slot = int(slot_list[r])
                if e_idx <= s_idx or slot < 0:
                    continue
                if not has_init_list[r]:
                    qr, kr, vr = (
                        t[s_idx:e_idx].unsqueeze(0) for t in (q, k, v)
                    )
                    k2r, q2r, gr, betar = (
                        t[s_idx:e_idx].unsqueeze(0) for t in (k2, q2, g, beta)
                    )
                    if backend == "reference":
                        qr, kr, vr = qr.float(), kr.float(), vr.float()
                    out_r, final_s = triadic_gdn_prefill(
                        qr, kr, vr, k2r, q2r, gr, betar, backend=backend, scale=self.scaling
                    )
                    state_pool[slot : slot + 1].copy_(final_s)
                    core_out[s_idx:e_idx] = out_r[0].to(core_out.dtype)
                else:
                    st = state_pool[slot : slot + 1].clone()
                    for t_idx in range(s_idx, e_idx):
                        out_t, st = triadic_gdn_step(
                            q[t_idx : t_idx + 1],
                            k[t_idx : t_idx + 1],
                            v[t_idx : t_idx + 1],
                            k2[t_idx : t_idx + 1],
                            q2[t_idx : t_idx + 1],
                            g[t_idx : t_idx + 1],
                            beta[t_idx : t_idx + 1],
                            st,
                            scale=self.scaling,
                        )
                        core_out[t_idx] = out_t[0].to(core_out.dtype)
                    state_pool[slot : slot + 1].copy_(st)

        gated = (self.out_norm(core_out) * torch.sigmoid(gate)).flatten(-2)
        out_act = self.o_proj(gated)
        if hidden_states.shape[0] == num_actual_tokens:
            return out_act
        full_out = torch.zeros_like(hidden_states)
        full_out[:num_actual_tokens] = out_act
        return full_out

    def load_from_full_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        """Load weights from an unsharded full-checkpoint state_dict, slicing for TP."""
        r = self.tp_rank
        q_span = 2 * self.hq_local * self.head_dim
        hk_d = self.hk_local * self.head_dim
        hk_e = self.hk_local * self.feature_dim
        hq_e = self.hq_local * self.feature_dim
        o_span = self.hq_local * self.head_dim

        self.q_gate_proj.weight.data.copy_(full_sd["q_gate_proj.weight"][r * q_span : (r + 1) * q_span])
        self.k_proj.weight.data.copy_(full_sd["k_proj.weight"][r * hk_d : (r + 1) * hk_d])
        self.v_proj.weight.data.copy_(full_sd["v_proj.weight"][r * hk_d : (r + 1) * hk_d])
        self.k2_proj.weight.data.copy_(full_sd["k2_proj.weight"][r * hk_e : (r + 1) * hk_e])
        self.q2_proj.weight.data.copy_(full_sd["q2_proj.weight"][r * hq_e : (r + 1) * hq_e])
        self.a_proj.weight.data.copy_(full_sd["a_proj.weight"][r * hk_e : (r + 1) * hk_e])
        self.b_proj.weight.data.copy_(full_sd["b_proj.weight"][r * self.hk_local : (r + 1) * self.hk_local])
        self.A_log.data.copy_(full_sd["A_log"][r * self.hk_local : (r + 1) * self.hk_local])
        self.dt_bias.data.copy_(full_sd["dt_bias"][r * self.hk_local : (r + 1) * self.hk_local])
        self.out_norm.weight.data.copy_(full_sd["out_norm.weight"])
        self.o_proj.weight.data.copy_(full_sd["o_proj.weight"][:, r * o_span : (r + 1) * o_span])


class _GroupedSwiGLUExpertsFn(torch.autograd.Function):
    """Differentiable grouped-GEMM SwiGLU MoE forward/backward using ``torch._grouped_mm``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        num_experts = gate_up_proj.shape[0]
        top_k = top_k_index.shape[1]

        if num_tokens == 0:
            ctx.save_for_backward(
                hidden_states, gate_up_proj, down_proj, top_k_index, top_k_weights
            )
            ctx.empty = True
            return torch.zeros_like(hidden_states)
        ctx.empty = False

        flat_experts = top_k_index.reshape(-1)
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, order)
        token_idx = torch.div(order, top_k, rounding_mode="floor")
        counts = torch.bincount(sorted_experts, minlength=num_experts)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        x_sorted = hidden_states.index_select(0, token_idx).contiguous()
        w_sorted = top_k_weights.reshape(-1).index_select(0, order)

        gate_up = torch._grouped_mm(x_sorted, gate_up_proj.transpose(1, 2), offs=offs)
        gate, up = gate_up.chunk(2, dim=-1)
        sig_gate = torch.sigmoid(gate.float())
        silu_gate = (gate.float() * sig_gate).to(gate_up.dtype)
        act = (silu_gate * up).contiguous()
        out_unweighted = torch._grouped_mm(act, down_proj.transpose(1, 2), offs=offs)

        weighted = out_unweighted.float() * w_sorted.float().unsqueeze(-1)
        unsorted = torch.empty_like(weighted)
        unsorted.index_copy_(0, order, weighted)
        output = unsorted.view(num_tokens, top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)

        ctx.save_for_backward(
            hidden_states,
            gate_up_proj,
            down_proj,
            top_k_weights,
            order,
            token_idx,
            offs,
            x_sorted,
            w_sorted,
            gate_up,
            act,
            out_unweighted,
        )
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.empty:
            saved = ctx.saved_tensors
            return (
                torch.zeros_like(saved[0]),
                None,
                None,
                None,
                torch.zeros_like(saved[4]),
            )
        (
            hidden_states,
            gate_up_proj,
            down_proj,
            top_k_weights,
            order,
            token_idx,
            offs,
            x_sorted,
            w_sorted,
            gate_up,
            act,
            out_unweighted,
        ) = ctx.saved_tensors
        need_x, need_w13, need_w2, _, need_rk = ctx.needs_input_grad

        grad_sorted = grad_output.index_select(0, token_idx).to(out_unweighted.dtype)

        grad_top_k_weights = None
        if need_rk:
            d_w_sorted = (grad_sorted.float() * out_unweighted.float()).sum(dim=-1)
            grad_flat_w = torch.zeros_like(w_sorted, dtype=torch.float32)
            grad_flat_w.index_copy_(0, order, d_w_sorted)
            grad_top_k_weights = grad_flat_w.view_as(top_k_weights).to(top_k_weights.dtype)

        grad_weighted = (grad_sorted * w_sorted.to(grad_sorted.dtype).unsqueeze(-1)).contiguous()

        grad_down_proj = None
        if need_w2:
            # Compute per-expert outer product grad for active experts only.
            grad_down_proj = torch.zeros_like(down_proj)
            offs_cpu = offs.tolist()
            start = 0
            for e, end in enumerate(offs_cpu):
                if end > start:
                    grad_down_proj[e] = grad_weighted[start:end].t() @ act[start:end]
                start = end

        grad_x = None
        grad_gate_up_proj = None
        if need_x or need_w13:
            d_act = torch._grouped_mm(grad_weighted, down_proj.contiguous(), offs=offs)
            gate, up = gate_up.chunk(2, dim=-1)
            g_f = gate.float()
            u_f = up.float()
            da_f = d_act.float()
            sig = torch.sigmoid(g_f)
            silu = g_f * sig
            d_silu_dg = sig * (1.0 + g_f * (1.0 - sig))
            d_gate = (da_f * u_f * d_silu_dg).to(gate_up.dtype)
            d_up = (da_f * silu).to(gate_up.dtype)
            d_gate_up = torch.cat((d_gate, d_up), dim=-1).contiguous()

            if need_x:
                dx_sorted = torch._grouped_mm(d_gate_up, gate_up_proj.contiguous(), offs=offs)
                dx_unsorted = torch.empty(
                    (hidden_states.shape[0] * ctx.top_k, hidden_states.shape[1]),
                    device=dx_sorted.device,
                    dtype=torch.float32,
                )
                dx_unsorted.index_copy_(0, order, dx_sorted.float())
                grad_x = (
                    dx_unsorted.view(hidden_states.shape[0], ctx.top_k, hidden_states.shape[1])
                    .sum(dim=1)
                    .to(hidden_states.dtype)
                )

            if need_w13:
                grad_gate_up_proj = torch.zeros_like(gate_up_proj)
                offs_cpu = offs.tolist()
                start = 0
                for e, end in enumerate(offs_cpu):
                    if end > start:
                        grad_gate_up_proj[e] = d_gate_up[start:end].t() @ x_sorted[start:end]
                    start = end

        return grad_x, grad_gate_up_proj, grad_down_proj, None, grad_top_k_weights


def grouped_swiglu_experts(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Drop-in grouped-GEMM replacement for HF ``Qwen4ExpTextExperts.forward``."""
    if (
        hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hasattr(torch, "_grouped_mm")
    ):
        return _GroupedSwiGLUExpertsFn.apply(
            hidden_states, gate_up_proj, down_proj, top_k_index, top_k_weights
        )

    # Portable CPU/FP32 fallback matching exact HF semantics.
    final = torch.zeros_like(hidden_states)
    mask = F.one_hot(top_k_index, num_classes=gate_up_proj.shape[0]).permute(2, 1, 0)
    active = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for idx_t in active:
        idx = int(idx_t[0].item())
        if idx == gate_up_proj.shape[0]:
            continue
        k_pos, tok_idx = torch.where(mask[idx])
        gate, up = F.linear(hidden_states[tok_idx], gate_up_proj[idx]).chunk(2, dim=-1)
        act = F.silu(gate) * up
        out = F.linear(act, down_proj[idx]) * top_k_weights[tok_idx, k_pos, None]
        final.index_add_(0, tok_idx, out.to(final.dtype))
    return final


def attach_qwen38_branches(
    language_model: nn.Module,
    cfg: Qwen38MixerConfig,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[int, nn.Module]:
    """Attach zero-init TileLang mixer branches onto a HF ``Qwen4ExpTextModel``.

    Does not touch native MoE FFNs (``mlp.*``); adds ``simp_branch`` on the 12
    ``full_attention`` layers or ``triadic_branch`` on the 36 ``linear_attention`` layers
    via forward hooks on ``self_attn`` / ``linear_attn`` so original HF layer routing,
    PLE, hyper-connections, and gradient checkpointing remain completely intact.
    """
    attached: dict[int, nn.Module] = {}
    if cfg.variant == "normal":
        return attached

    layers = getattr(language_model, "layers", None)
    if layers is None:
        raise ValueError("Expected Qwen4ExpTextModel with .layers ModuleList")

    for idx, layer in enumerate(layers):
        layer_type = getattr(layer, "layer_type", None)
        dev = next(layer.parameters()).device
        if cfg.variant == "simp" and layer_type != "linear_attention":
            branch = SimplicialShortBranch(cfg, dtype=dtype).to(device=dev)
            layer.simp_branch = branch
            _install_attn_hook(layer.self_attn, branch, is_simplicial=True)
            attached[idx] = branch
        elif cfg.variant == "triadic" and layer_type == "linear_attention":
            branch = TriadicGDNBranch(cfg, dtype=dtype).to(device=dev)
            layer.triadic_branch = branch
            _install_attn_hook(layer.linear_attn, branch, is_simplicial=False)
            attached[idx] = branch
    return attached


def _install_attn_hook(attn_mod: nn.Module, branch: nn.Module, *, is_simplicial: bool) -> None:
    if getattr(attn_mod, "_archlab_hook_installed", False):
        return

    def _hook(module: nn.Module, args: tuple, kwargs: dict, output):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        if is_simplicial:
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else (None, None))
            cos = pos_emb[0] if pos_emb is not None else None
            bsz, seq_len = hidden_states.shape[:2]
            pos = getattr(module, "_archlab_positions", None)
            if pos is None or pos.shape != (bsz, seq_len) or pos.device != hidden_states.device:
                # Recompute monotonic positions lazily if caller did not bind explicit positions.
                pos = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(bsz, -1)
                if cos is not None and cos.shape[1] > seq_len:
                    past = cos.shape[1] - seq_len
                    pos = pos + past
            attn_out, attn_weights = output
            branch_out = branch.forward_sequence(hidden_states, pos)
            return attn_out + branch_out.to(attn_out.dtype), attn_weights
        branch_out = branch.forward_sequence(hidden_states)
        return output + branch_out.to(output.dtype)

    attn_mod.register_forward_hook(_hook, with_kwargs=True)
    attn_mod._archlab_hook_installed = True


def branch_params_per_layer(cfg: Qwen38MixerConfig) -> int:
    """Exact added parameter count per modified layer for ``cfg``."""
    h = cfg.hidden_size
    if cfg.variant == "normal":
        return 0
    if cfg.variant == "simp":
        hq = cfg.simplicial_query_heads * cfg.simplicial_head_dim
        hk = cfg.simplicial_kv_heads * cfg.simplicial_head_dim
        return h * (2 * hq + 4 * hk + hq) + 3 * cfg.simplicial_head_dim
    # triadic
    hq = cfg.triadic_query_heads
    hk = cfg.triadic_kv_heads
    d = cfg.triadic_head_dim
    e = cfg.triadic_feature_dim
    return (
        h * (2 * hq * d + 2 * hk * d + hk * e + hq * e + hk * e + hk + hq * d)
        + 2 * hk * e
        + d
    )


def qwen38_param_breakdown(cfg: Qwen38MixerConfig) -> dict[str, Any]:
    """Exact parameter counts and ``param_delta`` vs ``normal`` Qwen3.8-Flash-Next."""
    h = QWEN38_HIDDEN_SIZE
    vocab = QWEN38_VOCAB_SIZE
    embed_lm = 2 * vocab * h
    gdn_per_layer = (
        h * (2 * 16 * 128 + 48 * 128)  # in_proj_qkv
        + h * (48 * 128)  # in_proj_z
        + 2 * h * 48  # in_proj_b, in_proj_a
        + (2 * 16 * 128 + 48 * 128) * 4  # conv1d
        + 48 + 48 + 128  # dt_bias, A_log, norm
        + (48 * 128) * h  # out_proj
    )
    qsa_per_layer = (
        h * (24 * 256 * 2)  # q_proj
        + 2 * h * (2 * 256)  # k_proj, v_proj
        + (24 * 256) * h  # o_proj
        + 2 * 256  # q_norm, k_norm
        + h * ((4 + 1) * 128)  # indexer.index_qk_proj
        + 2 * 128  # indexer norms
    )
    moe_routed_per_layer = QWEN38_NUM_EXPERTS * 3 * h * QWEN38_MOE_INTERMEDIATE
    moe_non_routed_per_layer = (
        QWEN38_NUM_EXPERTS * h  # router gate
        + 3 * h * QWEN38_SHARED_INTERMEDIATE  # shared_expert
        + h  # shared_expert_gate
    )
    hc_dim = QWEN38_HC_COUNT * h
    hc_combine = hc_dim + hc_dim * QWEN38_HC_LOWRANK + QWEN38_HC_LOWRANK * hc_dim + hc_dim * QWEN38_HC_COUNT
    hc_final = hc_combine - hc_dim * QWEN38_HC_COUNT
    ple_proj = h * hc_dim + h * h + 3 * hc_dim + hc_dim * 4
    ple_table = QWEN38_PLE_VOCAB * QWEN38_PLE_HEAD_DIM

    base_non_expert_active = (
        QWEN38_NUM_GDN_LAYERS * gdn_per_layer
        + QWEN38_NUM_QSA_LAYERS * qsa_per_layer
        + QWEN38_NUM_LAYERS * moe_non_routed_per_layer
        + 2 * QWEN38_NUM_LAYERS * hc_combine
        + hc_final
        + ple_proj
    )
    base_routed = QWEN38_NUM_LAYERS * moe_routed_per_layer
    base_language = embed_lm + base_non_expert_active + base_routed

    n_modified = (
        QWEN38_NUM_QSA_LAYERS
        if cfg.variant == "simp"
        else (QWEN38_NUM_GDN_LAYERS if cfg.variant == "triadic" else 0)
    )
    branch_added = n_modified * branch_params_per_layer(cfg)

    return {
        "variant": cfg.variant,
        "selected_short_tile": cfg.selected_short_tile,
        "language_total_params": base_language + branch_added,
        "ple_table_params": ple_table,
        "total_text_params": base_language + ple_table + branch_added,
        "routed_expert_params": base_routed,
        "trainable_backbone_params": base_non_expert_active + branch_added,
        "param_delta": branch_added,
        "ffn_param_delta": 0,
    }


def qwen38_useful_flops_per_token(
    cfg: Qwen38MixerConfig,
    *,
    seq_len: int = 2048,
) -> dict[str, float]:
    """Useful dense-equivalent active FLOPs/token for Qwen3.8-Flash-Next forward and F+B training.

    Uses ``2 * active_matmul_params`` plus causal attention / GDN state inner-product work
    for both native layers and the attached ``simp`` or ``triadic`` branch.
    """
    h = QWEN38_HIDDEN_SIZE
    routed_active_params = QWEN38_NUM_LAYERS * QWEN38_TOP_K * 3 * h * QWEN38_MOE_INTERMEDIATE
    p = qwen38_param_breakdown(cfg)
    active_linear_params = (
        p["trainable_backbone_params"] + routed_active_params + h * QWEN38_VOCAB_SIZE
    )
    fwd_linear = 2.0 * active_linear_params

    # Active sequence-mixer kernel FLOPs (per token):
    # QSA attends over bounded indexer budget (<= min(seq_len // 2, 2048)) at head_dim=256
    eff_qsa_ctx = min(max(1.0, seq_len / 2.0), 2048.0)
    fwd_qsa_core = QWEN38_NUM_QSA_LAYERS * 4.0 * 24 * eff_qsa_ctx * 256
    # Rank-1 GDN chunked state update: ~8 * HV * D * D per layer
    fwd_gdn_core = QWEN38_NUM_GDN_LAYERS * 8.0 * 48 * 128 * 128

    fwd_branch_core = 0.0
    if cfg.variant == "simp":
        eff_long = min(seq_len / 2.0, float(cfg.long_window))
        pairs = float(cfg.short_window) * eff_long
        # Simplicial score + value contraction across short*long pairs
        fwd_branch_core = QWEN38_NUM_QSA_LAYERS * 6.0 * cfg.simplicial_query_heads * pairs * 128
    elif cfg.variant == "triadic":
        fwd_branch_core = (
            QWEN38_NUM_GDN_LAYERS * 8.0 * cfg.triadic_kv_heads * cfg.triadic_feature_dim * 128 * 128
        )

    fwd_total = fwd_linear + fwd_qsa_core + fwd_gdn_core + fwd_branch_core
    # 3x FLOPs multiplier for full forward + backward activation + weight gradient pass
    train_fwd_bwd = 3.0 * fwd_total
    return {
        "active_params_per_token": float(p["trainable_backbone_params"] + routed_active_params),
        "forward_flops_per_token": fwd_total,
        "train_fwd_bwd_flops_per_token": train_fwd_bwd,
        "peak_bf16_flops_per_gpu": DEFAULT_BF16_PEAK_FLOPS,
    }


def compute_mfu(
    total_tokens: float,
    elapsed_sec: float,
    cfg: Qwen38MixerConfig,
    *,
    num_gpus: int = 8,
    seq_len: int = 2048,
    is_training: bool = True,
) -> float:
    """Compute Model FLOPs Utilization against dense BF16 reference peak per GPU (ARCHLAB_PEAK_BF16_FLOPS)."""
    if elapsed_sec <= 0 or total_tokens <= 0 or num_gpus <= 0:
        return 0.0
    flops_info = qwen38_useful_flops_per_token(cfg, seq_len=seq_len)
    per_tok = (
        flops_info["train_fwd_bwd_flops_per_token"]
        if is_training
        else flops_info["forward_flops_per_token"]
    )
    return float(total_tokens * per_tok) / (float(elapsed_sec) * float(num_gpus) * DEFAULT_BF16_PEAK_FLOPS)
