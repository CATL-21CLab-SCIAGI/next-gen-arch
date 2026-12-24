"""Shared modular architecture building blocks for modular models.

Pure TileLang 0.1.15 + ATen/CUDA implementations using original paper and operator names:
  - LoomMatrixStream / LoomMatrixVisit (`arXiv:2611.30634`, seeded `2611030634`)
  - EDCParameters / LoopVisitHistory / LoopWeave (Entry-Delta-Contrast loop weaving)
  - VisitGains / RMSTokenGate / GatedInputInjection (loop visit mixing & input injection)
  - LoopGate / Rank64Controller / CrossPassLoopLayer (Inkling-2 cross-pass loop control)
  - GlmLoopResidualGate / ManifoldHyperConnection (mHC Sinkhorn) / PooledSparseIndexer (DSA) / MultiLatentProjection (MLA)
  - SparseMoeBlock (unified block-scaled TMA-WS NVFP4/MXFP8/BF16 grouped MoE & EP8 RHT32/NVFP4 comms)
  - GQA-native Simplicial, Triadic-GDN, GDN, and KDA higher-order attention branches (zero `repeat_interleave`).
"""

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from archlab.architectures import tilelang_quant as _tlq
from archlab.architectures.tilelang_attention import (
    _fast_gqa_fwd_op,
    _FastGQAAttention,
    compiled_tilelang_attention,
    reference_normal,
    tilelang_attention,
)
from archlab.architectures.tilelang_delta import (
    SUPPORTED_FEATURE_DIMS,
    triadic_gdn_attention,
    triadic_gdn_reference,
)
from archlab.architectures.tilelang_ops import (
    BlockAttentionResidual,
    _dummy_tensor,
    tl_dual_scale_add,
    tl_dyn_short_conv4,
    tl_glm_loop_gate_blend,
    tl_gqa_qkv_split_rope,
    tl_l2_clip,
    tl_l2_normalize,
    tl_rank64_gate_blend,
    tl_rms_norm,
    tl_rope_qk,
    tl_scaled_add,
    tl_scaled_l2_clip,
    tl_short_conv4,
    tl_sigmoid_mul,
    tl_softcapped_swiglu,
    tl_weighted_qk_norm_rope,
    tl_weighted_rms_norm,
)
from archlab.architectures.tilelang_quant import (
    _dummy_f32,
    _dummy_i32,
    _next_philox_seed,
    _tl_batched_mxfp8_to_mxfp8_transpose_k,
    _tl_batched_nvfp4_dequant_transpose_bf16_k,
    _tl_batched_nvfp4_to_mxfp8_sr_transpose_k,
    _tl_moe_build_meta_k,
    _tl_moe_combine_bwd_k,
    _tl_moe_combine_fwd_k,
    _tl_moe_direct_pack_k,
    _tl_moe_gather_bwd_k,
    _tl_moe_pack_pad_k,
    _tl_prob_soft_swiglu_bwd_k,
    _tl_prob_soft_swiglu_fwd_k,
    _tl_tn_router_aux_loss_k,
    _tl_tn_router_topk2_bwd_k,
    _tl_tn_router_topk2_fwd_k,
    grouped_bf16_tma_ws,
    grouped_mxfp8_tma_ws,
    grouped_nvfp4_tma_ws,
    grouped_wgrad_bf16_tma_ws,
    grouped_wgrad_mxfp8_tma_ws,
    grouped_wgrad_nvfp4_tma_ws,
    pack_nvfp4_comm_tokens,
    pack_rht32_s2f6_tokens,
    quantize_mxfp8_dual_utccp,
    quantize_mxfp8_utccp,
    quantize_nvfp4_segmented_utccp,
    quantize_nvfp4_utccp,
    step_weight_cache,
    unpack_nvfp4_comm_tokens,
    unpack_rht32_s2f6_tokens,
)

_COMM_SEED_STATE = [0x9E3779B1]


def set_comm_seed(seed: int) -> None:
    """Initialize rank-invariant communication RHT seed so EP peers share identical masks."""
    _COMM_SEED_STATE[0] = ((int(seed) * 0x9E3779B1) ^ 0xBB67AE85) & 0xFFFFFFFF


def _next_comm_sign_mask() -> int:
    _COMM_SEED_STATE[0] = (_COMM_SEED_STATE[0] + 0x9E3779B9) & 0xFFFFFFFF
    return _COMM_SEED_STATE[0]


def current_optim_step_version() -> int:
    return int(_tlq._OPTIM_STEP_VERSION)


def _moe_workspace_rows(assignments, experts, typical_assignments, compact):
    # Sum of per-expert counts rounded up to 256 is bounded even for skewed routing.
    nonempty = min(experts, assignments)
    bound = (nonempty + (assignments - nonempty) // 256) * 256
    if not typical_assignments:
        rows = max(1024, bound)
        return rows, rows
    # Transposed stochastic quantization addresses its Philox stream by this
    # logical row extent. Preserve those coordinates as storage is compacted.
    legacy_bound = max(bound, int(typical_assignments * 1.35) + experts * 256)
    legacy_step = max(32768, 1 << max(15, (legacy_bound - 1).bit_length() - 2))
    rng_rows = ((legacy_bound + legacy_step - 1) // legacy_step) * legacy_step
    # Keep one common compact shape. Compiling each smaller 8K increment
    # separately stalls all peers when a new routing imbalance first occurs.
    grain = 1 << max(10, typical_assignments.bit_length() - 3)
    typical_bound = typical_assignments + min(typical_assignments, experts) * 255
    typical_rows = ((typical_bound + grain - 1) // grain) * grain
    rows = min(typical_rows, rng_rows) if compact and bound <= typical_rows else rng_rows
    return rows, rng_rows


def _expert_counts(indices, experts):
    flat = indices.reshape(-1).long()
    counts = torch.zeros(experts, dtype=torch.int32, device=indices.device)
    return counts.scatter_add_(0, flat, counts.new_ones(1).expand(flat.numel()))


# ---------------------------------------------------------------------------
# Basic Normalization, Clips, Convolutions, RoPE, and SwiGLU
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Weighted RMSNorm routed to fused TileLang CUDA kernels when eligible."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(int(hidden_size)))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor, force_bf16: bool = False) -> torch.Tensor:
        return tl_weighted_rms_norm(hidden_states, self.weight, self.eps, force_bf16=force_bf16)


class UnweightedRMSNorm(nn.Module):
    """Unweighted RMSNorm routed to TileLang CUDA kernels when eligible."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return tl_rms_norm(hidden_states, eps=self.eps)


class NormedEmbedding(nn.Embedding):
    """Token embedding table followed by weighted RMSNorm."""

    def __init__(self, num_embeddings: int, embedding_dim: int, norm_eps: float = 1e-6):
        super().__init__(int(num_embeddings), int(embedding_dim))
        self.embed_norm = RMSNorm(int(embedding_dim), eps=norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(super().forward(input_ids))


class L2Clip(nn.Module):
    """Per-head L2 norm clip."""

    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return tl_l2_clip(hidden_states, self.threshold)


class ScaledL2Clip(nn.Module):
    """Per-head scaled L2 norm clip."""

    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = float(threshold)
        self.scale = nn.Parameter(torch.ones(int(num_heads), int(head_dim)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return tl_scaled_l2_clip(hidden_states, self.scale, self.threshold)


class ShortConvolution(nn.Module):
    """4-tap static depthwise causal short convolution."""

    def __init__(self, hidden_size: int, conv_kernel_size: int = 4):
        super().__init__()
        if int(conv_kernel_size) != 4:
            raise ValueError("ShortConvolution requires conv_kernel_size == 4")
        self.hidden_size = int(hidden_size)
        self.conv_kernel_size = 4
        self.weight = nn.Parameter(torch.zeros(4, self.hidden_size, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return tl_short_conv4(hidden_states, self.weight)


class DynamicShortConvolution(nn.Module):
    """4-tap dynamic-plus-static depthwise causal convolution."""

    def __init__(self, hidden_size: int, input_size: int, num_heads: int, conv_kernel_size: int = 4):
        super().__init__()
        if int(conv_kernel_size) != 4:
            raise ValueError("DynamicShortConvolution requires conv_kernel_size == 4")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.conv_kernel_size = 4
        self.weight_proj = nn.Linear(int(input_size), self.num_heads * 4, bias=False)
        self.static_weight = nn.Parameter(torch.zeros(4, self.hidden_size, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, dynamic_input: torch.Tensor) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        wd = self.weight_proj(dynamic_input.to(self.weight_proj.weight.dtype)).float().view(
            b, s, self.num_heads, 4
        )
        return tl_dyn_short_conv4(hidden_states, wd, self.static_weight)


class RelativeLogits(nn.Module):
    """Relative-position logit projection for Inkling-2 sliding/full attention."""

    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.d_rel = int(d_rel)
        self.rel_extent = int(rel_extent)
        self.proj = nn.Parameter(torch.empty(self.d_rel, self.rel_extent))

    def forward(self, relative_states: torch.Tensor) -> torch.Tensor:
        return (relative_states @ self.proj.to(relative_states.dtype)).transpose(1, 2).contiguous()


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding schedule returning `(cos, sin)` as `[1, S, 1, D]`."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, :, None, :], emb.sin().to(dtype)[None, :, None, :]


def apply_rotary_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Reference half-split RoPE application in FP32."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


def apply_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply TileLang RoPE on `(q, k)` for `D in {64, 128}`, with PyTorch fallback."""
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and q.shape[-1] in (64, 128)
        and q.numel() > 0
    ):
        return tl_rope_qk(q, k, cos, sin)
    return apply_rotary_half(q, cos, sin).contiguous(), apply_rotary_half(k, cos, sin).contiguous()


class SwiGLUMlp(nn.Module):
    """Fused SwiGLU MLP supporting optional FP32/BF16 gate-up activation."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        swiglu_fp32: bool = True,
        use_gate_up_names: bool = True,
    ):
        super().__init__()
        self.swiglu_fp32 = bool(swiglu_fp32)
        if use_gate_up_names:
            self.gate_up_proj = nn.Linear(int(hidden_size), 2 * int(intermediate_size), bias=False)
            self.down_proj = nn.Linear(int(intermediate_size), int(hidden_size), bias=False)
        else:
            self.fc1 = nn.Linear(int(hidden_size), 2 * int(intermediate_size), bias=False)
            self.fc2 = nn.Linear(int(intermediate_size), int(hidden_size), bias=False)
        self._use_gate_up_names = bool(use_gate_up_names)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        lin_in = self.gate_up_proj if self._use_gate_up_names else self.fc1
        lin_out = self.down_proj if self._use_gate_up_names else self.fc2
        gu = lin_in(hidden)
        if gu.is_cuda and gu.dtype == torch.bfloat16 and gu.shape[-1] % 16 == 0 and gu.numel() > 0:
            act = tl_softcapped_swiglu(gu, g_cap=(0.0 if self.swiglu_fp32 else -1.0), u_cap=0.0)
        else:
            g, u = gu.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(g.dtype) if self.swiglu_fp32 else (F.silu(g) * u)
        return lin_out(act)


# ---------------------------------------------------------------------------
# Loom MatrixStream (arXiv:2611.30634)
# ---------------------------------------------------------------------------


def _ms_token_product(
    a: torch.Tensor, b: torch.Tensor, trans_a: bool = False, trans_b: bool = False
) -> torch.Tensor:
    lead = a.shape[:-2]
    ar, ac = a.shape[-2:]
    br, bc = b.shape[-2:]
    m_dim, k_dim = (ac, ar) if trans_a else (ar, ac)
    ki, n_dim = (bc, br) if trans_b else (br, bc)
    if ki != k_dim or b.shape[:-2] != lead or b.dtype != a.dtype:
        raise ValueError("Per-token LoomMatrixStream product shape/dtype mismatch")
    if a.is_cuda and math.prod(lead) > 0:
        t_tok = math.prod(lead)
        af = a.contiguous().view(t_tok, ar, ac)
        bf = b.contiguous().view(t_tok, br, bc)
        return torch.bmm(af.transpose(1, 2) if trans_a else af, bf.transpose(1, 2) if trans_b else bf).view(
            *lead, m_dim, n_dim
        )
    return torch.matmul(a.transpose(-1, -2) if trans_a else a, b.transpose(-1, -2) if trans_b else b)


class _MatrixTokenMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, trans_a: bool) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.trans_a = bool(trans_a)
        return _ms_token_product(a, b, trans_a, False)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        a, b = ctx.saved_tensors
        to_a = to_b = None
        if ctx.trans_a:
            if ctx.needs_input_grad[0]:
                to_a = _ms_token_product(b, grad, False, True)
            if ctx.needs_input_grad[1]:
                to_b = _ms_token_product(a, grad, False, False)
        else:
            if ctx.needs_input_grad[0]:
                to_a = _ms_token_product(grad, b, False, True)
            if ctx.needs_input_grad[1]:
                to_b = _ms_token_product(a, grad, True, False)
        return to_a, to_b, None


class _StaticPorts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ports: torch.Tensor, static: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(static, gate)
        return torch.addcmul(ports, static.to(ports.dtype), gate.unsqueeze(-1))

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        static, gate = ctx.saved_tensors
        wide = torch.promote_types(grad.dtype, torch.float32)
        lead = tuple(range(grad.ndim - 2))
        to_static = (grad * gate.unsqueeze(-1)).sum(lead, dtype=wide).to(static.dtype) if ctx.needs_input_grad[1] else None
        to_gate = (grad * static.to(grad.dtype)).sum(-1, dtype=wide).to(gate.dtype) if ctx.needs_input_grad[2] else None
        return grad, to_static, to_gate


def build_loom_matrix_stream(
    q: int,
    g: int,
    c: int,
    h: int,
    n_layers: int,
    slots: int = 24,
    pw: int = 128,
    *,
    no_read: tuple[int, ...] | set[int] = (0,),
    no_write: tuple[int, ...] | set[int] = (1,),
    active: set[int] | None = None,
) -> tuple[nn.ParameterDict, tuple[int, int, int, int, int]]:
    """Allocate `LoomMatrixStream` ParameterDict & shape metadata (seeded 2611030634)."""
    ports = 2 * int(q) + 2 * int(g)
    gen = torch.Generator(device="cpu").manual_seed(2611030634)
    def draw(*sz, std: float = 0.02):
        return nn.Parameter(torch.randn(*sz, generator=gen, dtype=torch.float32, device="cpu") * std)

    def filled(sz: int, val: float):
        return nn.Parameter(torch.full((sz,), val, dtype=torch.float32))
    tensors: dict[str, nn.Parameter] = {}
    no_read_set, no_write_set = set(no_read), set(no_write)
    for idx in range(int(n_layers)):
        name = f"block{idx}"
        if idx not in no_read_set:
            static = torch.zeros(ports, int(slots), dtype=torch.float32)
            static[int(q) + int(g) : int(q) + 2 * int(g)] = (
                torch.randn(int(g), int(slots), generator=gen, dtype=torch.float32, device="cpu")
                * (int(slots) ** -0.5)
            )
            tensors.update(
                {
                    f"{name}_read_down": draw(int(pw), int(h)),
                    f"{name}_read_gate": nn.Parameter(torch.zeros(2 * ports, int(h), dtype=torch.float32)),
                    f"{name}_read_gate_bias": nn.Parameter(
                        torch.cat(
                            (
                                torch.full((ports,), math.log(0.05 / 0.95)),
                                torch.full((ports,), math.log(0.99 / (1.1 - 0.99))),
                            )
                        ).float()
                    ),
                    f"{name}_read_up": draw(ports * int(slots), int(pw)),
                    f"{name}_read_static": nn.Parameter(static.flatten()),
                    f"{name}_read_switch": filled(4, 0.0),
                }
            )
        if idx not in no_write_set:
            tensors.update(
                {
                    f"{name}_write_down": draw(int(pw), int(h)),
                    f"{name}_write_gate": draw(int(q), int(h)),
                    f"{name}_write_gate_bias": filled(int(q), math.log(0.1 / 0.9)),
                    f"{name}_write_up": draw(int(q) * int(slots), int(pw)),
                }
            )
    keep = tensors if active is None else {k: v for k, v in tensors.items() if int(k[5 : k.index("_")]) in active}
    return nn.ParameterDict(keep), (int(q), int(g), int(c), int(slots), int(pw))


class LoomMatrixStream:
    """Mutable per-forward matrix memory stream carried across blocks/visits (`arXiv:2611.30634`)."""

    def __init__(self, table: nn.ParameterDict, shape: tuple[int, int, int, int, int], epsilon: float):
        self.table = table
        self.shape = shape
        self.epsilon = float(epsilon)
        self.memory: torch.Tensor | None = None
        self.cat_cache: dict[tuple, tuple] = {}


class LoomMatrixVisit:
    """Per-layer read/write matrix-stream projection & attention bypass port."""

    DYNAMIC = 0.1
    STATIC = 1.1 / 0.99

    def __init__(self, stream: LoomMatrixStream, name: str, hidden: torch.Tensor):
        table, self.stream = stream.table, stream
        self.reads = stream.memory is not None and f"{name}_read_down" in table
        self.writes = f"{name}_write_down" in table
        self.switch = table[f"{name}_read_switch"] if self.reads else None
        self.write_key = None
        self.query = self.key = self.value = self.bypass = None
        if not (self.reads or self.writes):
            return
        queries, groups, channels, slots, width = stream.shape
        ports = 2 * queries + 2 * groups
        eps = stream.epsilon
        wide = torch.promote_types(hidden.dtype, torch.float32)
        key = (name, self.reads, self.writes, hidden.dtype)
        cached = stream.cat_cache.get(key)
        if cached is None:
            read = (
                tuple(table[name + s] for s in ("_read_down", "_read_gate", "_read_gate_bias", "_read_up", "_read_static"))
                if self.reads
                else None
            )
            write = (
                tuple(table[name + s] for s in ("_write_down", "_write_gate", "_write_gate_bias", "_write_up"))
                if self.writes
                else None
            )
            rows = ([read[0], read[1]] if read is not None else []) + ([write[0], write[1]] if write is not None else [])
            extra = -sum(r.shape[0] for r in rows) % 8
            if extra:
                rows = rows + [rows[0].new_zeros(extra, rows[0].shape[1])]
            cat_w = torch.cat(rows).to(hidden.dtype)
            stream.cat_cache[key] = (read, write, cat_w)
        else:
            read, write, cat_w = cached
        features = F.linear(hidden, cat_w)
        h_scale = (hidden.square().sum(-1, dtype=wide) / hidden.shape[-1] + eps).rsqrt()
        features = features * h_scale.to(hidden.dtype).unsqueeze(-1)
        off, scaled = 0, None
        if read is not None:
            down, logits = features[..., :width], features[..., width : width + 2 * ports]
            off = width + 2 * ports
            gates = torch.sigmoid(logits.to(wide) + read[2].to(wide))
            raw = F.linear(F.gelu(down, approximate="tanh"), read[3].to(hidden.dtype))
            dyn = _unit_rms(raw.unflatten(-1, (ports, slots)), eps) * (
                self.DYNAMIC * gates[..., :ports]
            ).to(hidden.dtype).unsqueeze(-1)
            port = _StaticPorts.apply(dyn, read[4].view(ports, slots), (self.STATIC * gates[..., ports:]).to(hidden.dtype))
            level = (stream.memory.square().sum((-2, -1), dtype=wide) / (slots * channels) + eps).rsqrt()
            scaled = port * level.to(hidden.dtype)[..., None, None]
        if write is not None:
            down, logits = features[..., off : off + width], features[..., off + width : off + width + queries]
            w_gate = torch.sigmoid(logits.to(wide) + write[2].to(wide)).to(hidden.dtype)
            raw = F.linear(F.gelu(down, approximate="tanh"), write[3].to(hidden.dtype))
            self.write_key = _unit_rms(raw.unflatten(-1, (queries, slots)), eps) * w_gate.unsqueeze(-1)
        if scaled is not None:
            self.query, self.key, self.value, self.bypass = _MatrixTokenMatmul.apply(
                scaled, stream.memory, False
            ).split((queries, groups, groups, queries), dim=-2)

    def project(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.reads:
            return q, k, v
        return (
            tl_scaled_add(q, self.query, self.switch[0]),
            tl_scaled_add(k, self.key, self.switch[1]),
            tl_scaled_add(v, self.value, self.switch[2]),
        )

    def output(self, read_flat: torch.Tensor) -> torch.Tensor:
        if not (self.reads or self.writes):
            return read_flat
        queries, _, channels, _, _ = self.stream.shape
        if self.reads:
            read_flat = tl_scaled_add(read_flat, self.bypass.flatten(-2), self.switch[3])
        if self.writes:
            content = _unit_rms(read_flat.unflatten(-1, (queries, channels)), self.stream.epsilon)
            change = _MatrixTokenMatmul.apply(self.write_key, content, True)
            self.stream.memory = change if self.stream.memory is None else (self.stream.memory + change)
        return read_flat


# ---------------------------------------------------------------------------
# Entry-Delta-Contrast (EDC) LoopWeave, VisitGains & GatedInputInjection
# ---------------------------------------------------------------------------


def _unit_rms(value: torch.Tensor, eps: float) -> torch.Tensor:
    return tl_rms_norm(value, eps=eps)


def apply_visit_gain(
    state: torch.Tensor,
    updated: torch.Tensor,
    pair: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    reference_numerics: bool = False,
) -> torch.Tensor:
    """Apply residual visit gain pair `[a, b]` with optional per-token gate."""
    if gate is None and not reference_numerics:
        return tl_dual_scale_add(state, updated, pair[0], pair[1], round_bf16=False)
    wide = torch.promote_types(state.dtype, torch.float32)
    a, b = pair[0].to(wide), pair[1].to(wide)
    if gate is None:
        return (state.to(wide) * a + updated.to(wide) * b).to(state.dtype)
    g = gate.to(wide).unsqueeze(-1)
    return (state.to(wide) * (a + b * (1.0 - g)) + updated.to(wide) * (b * g)).to(state.dtype)


def _rms_gate_fwd(hidden: torch.Tensor, weight: torch.Tensor, epsilon: float):
    wide = torch.promote_types(hidden.dtype, torch.float32)
    dot = F.linear(hidden, weight.to(hidden.dtype).unsqueeze(0)).squeeze(-1).to(wide)
    scale = (hidden.square().sum(-1, dtype=wide) / hidden.shape[-1] + epsilon).rsqrt()
    return dot, scale, 2.0 * torch.sigmoid(dot * scale)


def _rms_gate_bwd(
    to_logit: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    dot: torch.Tensor,
    scale: torch.Tensor,
    need_h: bool,
    need_w: bool,
):
    to_dot = to_logit * scale
    to_h = (
        torch.addcmul(
            to_dot.to(hidden.dtype).unsqueeze(-1) * weight.to(hidden.dtype),
            hidden,
            (to_logit * dot * scale.pow(3) * (-1.0 / hidden.shape[-1])).to(hidden.dtype).unsqueeze(-1),
        )
        if need_h
        else None
    )
    to_w = (
        torch.matmul(to_dot.to(hidden.dtype).reshape(1, -1), hidden.reshape(-1, hidden.shape[-1]))
        .reshape(-1)
        .to(weight.dtype)
        if need_w
        else None
    )
    return to_h, to_w


class _GateSource(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, source: torch.Tensor, weight: torch.Tensor, epsilon: float):
        dot, scale, gate = _rms_gate_fwd(hidden, weight, epsilon)
        ctx.save_for_backward(hidden, source, weight, dot, scale, gate)
        return source * gate.to(source.dtype).unsqueeze(-1)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        hidden, source, weight, dot, scale, gate = ctx.saved_tensors
        to_src = grad * gate.to(grad.dtype).unsqueeze(-1) if ctx.needs_input_grad[1] else None
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[2]):
            return None, to_src, None, None
        to_logit = (grad * source).sum(-1, dtype=dot.dtype) * gate * (1.0 - 0.5 * gate)
        to_h, to_w = _rms_gate_bwd(to_logit, hidden, weight, dot, scale, ctx.needs_input_grad[0], ctx.needs_input_grad[2])
        return to_h, to_src, to_w, None


class RMSTokenGate(torch.autograd.Function):
    """Per-token RMS-normalized gate in `[0, 2]` initialized at `1`."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
        dot, scale, gate = _rms_gate_fwd(hidden, weight, epsilon)
        ctx.save_for_backward(hidden, weight, dot, scale, gate)
        return gate

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        hidden, weight, dot, scale, gate = ctx.saved_tensors
        to_logit = grad.to(dot.dtype) * gate * (1.0 - 0.5 * gate)
        to_h, to_w = _rms_gate_bwd(to_logit, hidden, weight, dot, scale, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return to_h, to_w, None


_EDC_BOUNDS = {
    "entry_age": (0.65, 0.0, 2.0),
    "entry_temperature": (2.0, 0.25, 4.0),
    "entry_gate": (0.06, 0.0, 0.25),
    "entry_mix": (0.2, 0.0, 1.0),
    "entry_release": (0.7, 0.0, 1.0),
    "delta_retention": (0.7, 0.05, 0.99),
    "contrast_strength": (4.0, 1.0, 8.0),
}


class EDCParameters(nn.Module):
    """Bounded Entry-Delta-Contrast (EDC) parameters for one recurrent loop group."""

    def __init__(
        self,
        width: int,
        *,
        entry: bool = False,
        delta: bool = False,
        contrast_groups: int = 0,
        slots: int = 1,
        share: bool = False,
        learn: bool = True,
        entry_gate: str = "learned",
    ):
        super().__init__()
        self.scheduled_entry = entry_gate in ("scheduled", "scheduled_learnable")
        self.entry_qk = self.delta_query = self.contrast_levels = None
        if entry and not share:
            self.entry_qk = nn.Parameter(torch.empty(32, int(width)))
            nn.init.normal_(self.entry_qk, std=0.02)
        if delta and not share:
            self.delta_query = nn.Parameter(torch.empty(int(width)))
            nn.init.normal_(self.delta_query, std=0.02)
        if contrast_groups and not share:
            self.contrast_levels = nn.Parameter(torch.ones(4, int(slots), int(contrast_groups)))
        enabled = {"entry": entry, "delta": delta, "contrast": bool(contrast_groups)}
        inactive = set() if entry_gate == "scheduled_learnable" else {"entry_mix", "entry_release"}
        if entry_gate != "learned":
            inactive.add("entry_gate")
        self.raw = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros(1))
                for name in _EDC_BOUNDS
                if learn and name not in inactive and enabled[name.split("_", 1)[0]]
            }
        )

    def warmup_entry(self, state: torch.Tensor) -> torch.Tensor:
        if not self.training or not torch.is_grad_enabled():
            return state
        params = [p for n, p in self.raw.items() if n.startswith("entry_")] + (
            [self.entry_qk] if self.entry_qk is not None else []
        )
        if not params:
            return state
        return state + sum(p.reshape(-1)[0] * 0 for p in params).to(state.dtype)

    def coefficient(self, name: str):
        initial, lo, hi = _EDC_BOUNDS[name]
        if name not in self.raw:
            return initial
        offset = math.log((initial - lo) / (hi - initial))
        return lo + (hi - lo) * torch.sigmoid(self.raw[name].float().reshape(()) + offset)


class LoopVisitHistory:
    """Stateful EDC loop-visit memory across one middle-group's loop iterations."""

    def __init__(
        self,
        method: "LoopWeave",
        anchor: torch.Tensor,
        projection: torch.Tensor | None,
        score_rows: torch.Tensor | None,
        norm: torch.Tensor,
        edc: EDCParameters,
        step: int,
    ):
        self.method, self.anchor = method, anchor
        self.projection, self.norm, self.score_rows, self.edc = projection, norm, score_rows, edc
        self.age = edc.coefficient("entry_age")
        self.temperature = edc.coefficient("entry_temperature")
        self.mix = edc.coefficient("entry_mix" if edc.scheduled_entry else "entry_gate")
        self.release_fraction = edc.coefficient("entry_release")
        self.retention = edc.coefficient("delta_retention")
        self.contrast_strength = edc.coefficient("contrast_strength")
        self.entries: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.blocks: list[tuple[torch.Tensor, int]] = []
        self.mean: torch.Tensor | None = None
        self.mass: torch.Tensor | None = None
        self.projection_progress = min(1.0, max(0.0, (step - 125) / 250))
        self.release = min(1.0, max(0.0, (step - 300) / 450))
        self.retrieve_now = (not edc.scheduled_entry) or (self.projection_progress > 0)

    def enter(self, start: torch.Tensor, visit: int) -> torch.Tensor:
        if not self.method.entry:
            return start
        use_fast = (
            not self.method.reference_numerics and start.is_cuda and start.dtype == torch.bfloat16
            and start.size(-1) % 8 == 0 and start.numel() > 0
        )
        w = self.projection.to(start.dtype) if self.projection is not None else None
        if self.retrieve_now and w is not None:
            key = F.normalize(F.linear(self._normalize(start), w[16:32]).float(), dim=-1, eps=1e-6)
            self.entries.append((key, start))
        if visit == 0:
            return start if self.retrieve_now else self.edc.warmup_entry(start)
        before = start
        if self.retrieve_now and w is not None:
            query = F.normalize(F.linear(self._normalize(start - self.anchor), w[:16]).float(), dim=-1, eps=1e-6)
            if use_fast:
                ks = torch.stack([k for k, _ in self.entries], dim=0)
                vs = torch.stack([v for _, v in self.entries], dim=0)
                ages = torch.arange(len(self.entries) - 1, -1, -1, device=start.device, dtype=query.dtype) * self.age
                weights = (self.temperature * torch.einsum("n...d,...d->...n", ks, query) - ages).softmax(-1).to(start.dtype)
                retrieved = torch.einsum("...n,n...d->...d", weights, vs)
            else:
                scores = torch.stack(
                    [
                        self.temperature * (query * k).sum(-1) - self.age * (len(self.entries) - 1 - i)
                        for i, (k, _) in enumerate(self.entries)
                    ],
                    -1,
                )
                weights = scores.softmax(-1).to(start.dtype)
                retrieved = sum(weights[..., i : i + 1] * v for i, (_, v) in enumerate(self.entries))
            weight = (
                self.mix * self.projection_progress * (1 - self.release_fraction * self.release)
                if self.edc.scheduled_entry
                else self.mix
            )
            if isinstance(weight, torch.Tensor):
                weight = weight.to(start.dtype)
            before = torch.lerp(start, retrieved, weight)
        t1 = 0.8 + 0.15 * self.projection_progress
        rf = self.release_fraction * self.release
        if use_fast:
            c_b = t1 + (1.0 - t1) * rf
            return torch.lerp(self.anchor, before, c_b.to(before.dtype) if isinstance(c_b, torch.Tensor) else c_b)
        anchored = torch.lerp(self.anchor, before, t1)
        return torch.lerp(anchored, before, rf.to(before.dtype) if isinstance(rf, torch.Tensor) else rf)

    def _normalize(self, value: torch.Tensor) -> torch.Tensor:
        if self.method.reference_numerics:
            return F.rms_norm(value, (value.shape[-1],), eps=1e-5)
        return _unit_rms(value, 1e-5)

    def finish(self, start: torch.Tensor, raw: torch.Tensor, visit: int) -> torch.Tensor:
        if self.method.groups:
            self.blocks.append((raw, visit))
        if self.method.update == "delta" and self.score_rows is not None:
            diff = raw - start
            diff_n = self._normalize(diff)
            score = (diff_n @ self.score_rows[0].to(diff.dtype)).float().unsqueeze(-1)
            weight = score.tanh().exp()
            if self.mean is None:
                self.mean, self.mass = diff, weight
            else:
                self.mass = self.mass * self.retention + weight
                self.mean = torch.lerp(self.mean, diff, (weight / self.mass).to(diff.dtype))
            mass_sum = (1.0 - self.retention ** (visit + 1)) / (1.0 - self.retention)
            if not self.method.reference_numerics and isinstance(mass_sum, torch.Tensor):
                mass_sum = mass_sum.to(self.mean.dtype)
            return self.anchor + mass_sum * self.mean
        return raw

    def exit(self, body: torch.Tensor) -> torch.Tensor:
        n, g = len(self.blocks), self.method.groups
        if n < 2 or g <= 0:
            return body
        norms = torch.stack([self.norm[role * g : (role + 1) * g] for _, role in self.blocks])
        weights = (self.contrast_strength * (norms.float() - 1.0)).tanh() / (n**0.5)
        weights = weights - weights.mean(0)
        if not self.method.reference_numerics and body.is_cuda and body.dtype == torch.bfloat16:
            vs = torch.stack([v for v, _ in self.blocks], dim=0).unflatten(-1, (g, -1))
            return body + torch.einsum("ng,n...gd->...gd", weights.to(body.dtype), vs).flatten(-2)
        corr = sum((v.unflatten(-1, (g, -1)) * w.to(v.dtype)[:, None]).flatten(-2) for (v, _), w in zip(self.blocks, weights, strict=True))
        return body + corr


class LoopWeave(nn.Module):
    """Entry-Delta-Contrast (EDC) recurrent group weaving manager."""

    def __init__(
        self,
        width: int,
        *,
        middle_groups: int,
        entry: bool = True,
        update: str = "delta",
        readout: str = "contrast",
        share: bool = False,
        learn: bool = True,
        entry_gate: str = "learned",
        reference_numerics: bool = False,
    ):
        super().__init__()
        self.entry, self.update = bool(entry), str(update)
        self.reference_numerics = bool(reference_numerics)
        self.groups = next(g for g in (16, 8, 4, 2, 1) if width % g == 0 and width >= 4 * g) if readout == "contrast" else 0
        self.edc = nn.ModuleList(
            EDCParameters(
                width,
                entry=self.entry,
                delta=(self.update == "delta"),
                contrast_groups=self.groups,
                share=share,
                learn=learn,
                entry_gate=entry_gate,
            )
            for _ in range(int(middle_groups))
        )

    def start(self, anchor: torch.Tensor, fc1_w: torch.Tensor | None, norm_w: torch.Tensor, step: int, *, group: int = 0) -> LoopVisitHistory:
        edc = self.edc[group]
        rows = 32 if (self.entry and edc.entry_qk is None) else int(self.update != "plain" and edc.delta_query is None)
        borrowed = fc1_w[:rows] if (rows and fc1_w is not None) else None
        proj = edc.entry_qk if edc.entry_qk is not None else borrowed
        score_rows = edc.delta_query.unsqueeze(0) if edc.delta_query is not None else borrowed
        levels = edc.contrast_levels[:, 0].reshape(-1) if edc.contrast_levels is not None else norm_w[: 4 * self.groups]
        return LoopVisitHistory(self, anchor, proj, score_rows, levels, edc, step)


class VisitGains(nn.Module):
    """Learnable per-visit or shared residual gain pairs, with optional per-token RMS gate."""

    def __init__(
        self,
        groups: int,
        visits: int,
        hidden_size: int,
        *,
        mode: str = "per_visit",
        gate: str = "none",
        initial_scale: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.groups = int(groups)
        self.mode = str(mode)
        self.eps = float(eps)
        slots = [f"visit{k}" for k in range(int(visits))] if self.mode == "per_visit" else ["shared"]
        s = float(initial_scale)
        self.gains = nn.ParameterDict(
            {
                self._key(g, f"{sl}_{f}"): nn.Parameter(torch.tensor([1.0 - s, s], dtype=torch.float32))
                for g in range(self.groups)
                for sl in slots
                for f in ("attention", "ffn")
            }
        )
        self.token_gates = (
            nn.ParameterDict(
                {
                    self._key(g, f): nn.Parameter(torch.zeros(int(hidden_size), dtype=torch.float32))
                    for g in range(self.groups)
                    for f in ("attention", "ffn")
                }
            )
            if gate == "token"
            else None
        )

    def _key(self, group: int, name: str) -> str:
        return name if self.groups == 1 else f"group{group}_{name}"

    def for_visit(self, group: int, visit: int) -> tuple:
        slot = f"visit{visit}" if self.mode == "per_visit" else "shared"
        pairs = (self.gains[self._key(group, f"{slot}_attention")], self.gains[self._key(group, f"{slot}_ffn")])
        if self.token_gates is not None:
            return pairs + ((self.token_gates[self._key(group, "attention")], self.token_gates[self._key(group, "ffn")], self.eps),)
        return pairs


class GatedInputInjection(nn.Module):
    """Lightweight gated skip injection from group anchor across loop visits (`gated_fast`)."""

    def __init__(self, groups: int, visits: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.groups = int(groups)
        self.eps = float(eps)
        def rnd(n: int) -> int:
            return n + (-n) % 4

        def z(n: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(n, dtype=torch.float32))
        self.params = nn.ParameterDict(
            {
                self._key(g, k): z(sz)
                for g in range(self.groups)
                for k, sz in (
                    ("write", rnd(int(visits))),
                    ("read_attention", rnd(int(visits) - 1)),
                    ("read_ffn", rnd(int(visits) - 1)),
                    *((f"gate{st}", int(hidden_size)) for st in range(1, int(visits) + 1)),
                )
            }
        )

    def _key(self, group: int, name: str) -> str:
        return name if self.groups == 1 else f"group{group}_{name}"

    def step_inject(self, hidden: torch.Tensor, source: torch.Tensor, group: int, visit: int) -> tuple[torch.Tensor, tuple]:
        gated = _GateSource.apply(hidden, source, self.params[self._key(group, f"gate{visit}")], self.eps)
        hidden = tl_scaled_add(hidden, gated, self.params[self._key(group, "write")][visit - 1])
        return hidden, (
            gated,
            self.params[self._key(group, "read_attention")][visit - 1],
            self.params[self._key(group, "read_ffn")][visit - 1],
        )

    def exit_inject(self, hidden: torch.Tensor, source: torch.Tensor, group: int, visits: int) -> torch.Tensor:
        gated = _GateSource.apply(hidden, source, self.params[self._key(group, f"gate{visits}")], self.eps)
        return tl_scaled_add(hidden, gated, self.params[self._key(group, "write")][visits - 1])


# ---------------------------------------------------------------------------
# Inkling-2 Loop Controllers, GLM-5 Residual Gate, mHC, DSA Indexer, MLA
# ---------------------------------------------------------------------------


class LoopGate(nn.Module):
    """Per-pass low-rank loop entry conditioning."""

    def __init__(self, hidden_size: int, gate_rank: int = 64):
        super().__init__()
        self.down = nn.Linear(int(hidden_size), int(gate_rank), bias=False)
        self.up = nn.Linear(int(gate_rank), int(hidden_size), bias=False)
        self.scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, core_input: torch.Tensor) -> torch.Tensor:
        delta = self.up(F.silu(self.down(core_input)))
        return (hidden_states.float() + self.scale.float() * delta.float()).to(hidden_states.dtype)


class Rank64Controller(nn.Module):
    """Rank-64 gated cross-pass controller: `x' = (1 - tanh(Fz)) x + tanh(Gz) m`."""

    def __init__(self, hidden_size: int, gate_rank: int = 64, eps: float = 1e-6):
        super().__init__()
        self.norm_cur = UnweightedRMSNorm(eps=eps)
        self.norm_msg = UnweightedRMSNorm(eps=eps)
        self.ctrl_down = nn.Linear(2 * int(hidden_size), int(gate_rank), bias=False)
        self.ctrl_forget = nn.Linear(int(gate_rank), int(hidden_size), bias=False)
        self.ctrl_gain = nn.Linear(int(gate_rank), int(hidden_size), bias=False)

    def forward(self, hidden_states: torch.Tensor, core_input: torch.Tensor) -> torch.Tensor:
        w_dt = self.ctrl_down.weight.dtype
        if (
            hidden_states.is_cuda
            and w_dt == torch.bfloat16
            and type(self.ctrl_down) is nn.Linear
            and type(self.ctrl_forget) is nn.Linear
            and type(self.ctrl_gain) is nn.Linear
            and self.ctrl_forget.bias is None
            and self.ctrl_gain.bias is None
            and self.ctrl_forget.weight.dtype == torch.bfloat16
            and self.ctrl_gain.weight.dtype == torch.bfloat16
        ):
            h_in = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
            m_in = core_input if core_input.dtype == torch.bfloat16 else core_input.to(torch.bfloat16)
            h_dim = h_in.shape[-1]
            w_c, w_m = self.ctrl_down.weight[:, :h_dim], self.ctrl_down.weight[:, h_dim:]
            z = F.linear(self.norm_cur(h_in), w_c) + F.linear(self.norm_msg(m_in), w_m)
            fg = F.linear(z, torch.cat((self.ctrl_forget.weight, self.ctrl_gain.weight), dim=0))
            out = tl_rank64_gate_blend(h_in.contiguous(), m_in.contiguous(), fg)
            return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)
        cat = torch.cat((self.norm_cur(hidden_states), self.norm_msg(core_input)), dim=-1).to(w_dt)
        z = self.ctrl_down(cat)
        if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and core_input.dtype == torch.bfloat16:
            fg = torch.cat((self.ctrl_forget(z), self.ctrl_gain(z)), dim=-1)
            return tl_rank64_gate_blend(hidden_states, core_input, fg)
        kappa = 1.0 - torch.tanh(self.ctrl_forget(z).float())
        gamma = torch.tanh(self.ctrl_gain(z).float())
        return (kappa * hidden_states.float() + gamma * core_input.float()).to(hidden_states.dtype)


class CrossPassLoopLayer(nn.Module):
    """Per-core-layer cross-pass Block-AttnRes query + 4x Rank-64 controllers `(Q, K, V, MoE)`."""

    def __init__(self, hidden_size: int, gate_rank: int = 64, eps: float = 1e-6):
        super().__init__()
        self.msg_query = BlockAttentionResidual(int(hidden_size), eps=eps, gated=False, num_queries=4, out_bf16=True)
        self.controllers = nn.ModuleList(
            [Rank64Controller(hidden_size, gate_rank, eps) for _ in range(4)]
        )

    def forward_qkv(
        self,
        q_h: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        msgs: tuple[torch.Tensor, ...],
        *,
        shared_qkv_input: bool = False,
        return_stacked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        c0, c1, c2 = self.controllers[0], self.controllers[1], self.controllers[2]
        fast = (
            q_h.is_cuda
            and q_h.dtype == torch.bfloat16
            and k_h.dtype == torch.bfloat16
            and v_h.dtype == torch.bfloat16
            and msgs[0].dtype == torch.bfloat16
            and msgs[1].dtype == torch.bfloat16
            and msgs[2].dtype == torch.bfloat16
            and all(
                type(c.ctrl_down) is nn.Linear
                and type(c.ctrl_forget) is nn.Linear
                and type(c.ctrl_gain) is nn.Linear
                and c.ctrl_down.bias is None
                and c.ctrl_forget.bias is None
                and c.ctrl_gain.bias is None
                and c.ctrl_down.weight.dtype == torch.bfloat16
                and c.ctrl_forget.weight.dtype == torch.bfloat16
                and c.ctrl_gain.weight.dtype == torch.bfloat16
                for c in (c0, c1, c2)
            )
        )
        if fast:
            b, s, h = q_h.shape
            n_tok = b * s
            m3 = torch.stack((msgs[0], msgs[1], msgs[2]), dim=0).contiguous()
            nm3 = c0.norm_msg(m3.view(3 * n_tok, h)).view(3, n_tok, h)
            w_down_m3 = torch.stack(
                (c0.ctrl_down.weight[:, h:], c1.ctrl_down.weight[:, h:], c2.ctrl_down.weight[:, h:]), dim=0
            )
            z_m = torch.bmm(nm3, w_down_m3.transpose(1, 2))
            if shared_qkv_input:
                cur3 = q_h.unsqueeze(0).expand(3, b, s, h).contiguous()
                nc = c0.norm_cur(q_h.reshape(n_tok, h))
                w_down_c_cat = torch.cat(
                    (c0.ctrl_down.weight[:, :h], c1.ctrl_down.weight[:, :h], c2.ctrl_down.weight[:, :h]), dim=0
                )
                z_c = F.linear(nc, w_down_c_cat).view(n_tok, 3, -1).transpose(0, 1)
                z3 = z_c + z_m
            else:
                cur3 = torch.stack((q_h, k_h, v_h), dim=0).contiguous()
                nc3 = c0.norm_cur(cur3.view(3 * n_tok, h)).view(3, n_tok, h)
                w_down_c3 = torch.stack(
                    (c0.ctrl_down.weight[:, :h], c1.ctrl_down.weight[:, :h], c2.ctrl_down.weight[:, :h]), dim=0
                )
                z3 = torch.bmm(nc3, w_down_c3.transpose(1, 2)) + z_m
            w_fg3 = torch.stack(
                (
                    torch.cat((c0.ctrl_forget.weight, c0.ctrl_gain.weight), dim=0),
                    torch.cat((c1.ctrl_forget.weight, c1.ctrl_gain.weight), dim=0),
                    torch.cat((c2.ctrl_forget.weight, c2.ctrl_gain.weight), dim=0),
                ),
                dim=0,
            )
            fg3 = torch.bmm(z3, w_fg3.transpose(1, 2)).view(3, b, s, 2 * h)
            out3 = tl_rank64_gate_blend(cur3, m3, fg3)
            return out3 if return_stacked else out3.unbind(0)
        res = (c0(q_h, msgs[0]), c1(k_h, msgs[1]), c2(v_h, msgs[2]))
        return torch.stack(res, dim=0) if return_stacked else res


class GlmLoopResidualGate(nn.Module):
    """Sigmoid-gated convex blend for GLM-5 recurrent core passes: `(1 - s) * a + s * b`."""

    def __init__(self, hidden_size: int, *, scalar: bool = False, init_bias: float = 0.0):
        super().__init__()
        self.scalar = bool(scalar)
        self.gate = nn.Parameter(
            torch.full((1,) if self.scalar else (int(hidden_size),), float(init_bias), dtype=torch.float32)
        )

    def forward(self, state: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        return tl_glm_loop_gate_blend(state, msg, self.gate)


class ManifoldHyperConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection (`arXiv:2512.24880`, Sinkhorn doubly-stochastic stream mixing)."""

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        *,
        sinkhorn_iters: int = 12,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)
        total_dim = self.num_streams * self.hidden_size
        self.norm = RMSNorm(total_dim, eps=eps)
        self.phi = nn.Linear(
            total_dim, self.num_streams * self.num_streams + 2 * self.num_streams, bias=False
        )
        self.alpha = nn.Parameter(torch.full((3,), 0.01, dtype=torch.float32))
        self.b_res = nn.Parameter(
            torch.where(
                torch.eye(self.num_streams, dtype=torch.bool),
                torch.zeros(self.num_streams, self.num_streams),
                torch.full((self.num_streams, self.num_streams), -8.0),
            )
        )
        b_pre = torch.full((self.num_streams,), -4.0)
        b_pre[0] = 0.0
        self.b_pre = nn.Parameter(b_pre)
        self.b_post = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))

    def _coefficients(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, s, d = streams.shape
        flat = self.norm(streams.reshape(b, t, s * d), force_bf16=False)
        raw = self.phi(flat).float()
        h_res_log, h_pre_log, h_post_log = raw.split((s * s, s, s), dim=-1)
        log_m = self.alpha[0] * h_res_log.view(b, t, s, s) + self.b_res
        # Sinkhorn in log-space avoids overflow/underflow in BF16/FP32.
        for _ in range(self.sinkhorn_iters):
            log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
            log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        h_res = log_m.exp()
        h_pre = torch.softmax(self.alpha[1] * h_pre_log + self.b_pre, dim=-1)
        h_post = 2.0 * torch.sigmoid(self.alpha[2] * h_post_log + self.b_post)
        return h_res, h_pre, h_post

    def width_connect(self, streams: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Mix `streams` `[B, T, S, D]` into branch input `[B, T, D]` plus cached mixing factors."""
        h_res, h_pre, h_post = self._coefficients(streams)
        x_in = torch.einsum("bts,btsd->btd", h_pre, streams.float()).to(streams.dtype)
        return x_in, (h_res, h_post)

    def depth_connect(
        self,
        streams: torch.Tensor,
        branch_out: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Apply doubly-stochastic stream mixing `H_res @ streams + H_post * branch_out`."""
        h_res, h_post = cache
        mixed = torch.einsum("btij,btjd->btid", h_res, streams.float())
        added = mixed + h_post.unsqueeze(-1) * branch_out.float().unsqueeze(-2)
        return added.to(streams.dtype)


class PooledSparseIndexer(nn.Module):
    """Learnable or tied lightweight causal DSA indexer (`selected [B, T, SEL]`) sharable across layers."""

    def __init__(
        self,
        hidden_size: int,
        index_dim: int = 32,
        num_index_heads: int = 4,
        sparse_topk: int = 2048,
        *,
        compression_ratio: int = 1,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.index_dim = int(index_dim)
        self.num_index_heads = int(num_index_heads)
        self.sparse_topk = int(sparse_topk)
        self.compression_ratio = max(1, int(compression_ratio))
        self.q_proj = nn.Linear(self.hidden_size, self.num_index_heads * self.index_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.index_dim, bias=False)
        self.k_norm = RMSNorm(self.index_dim, eps=1e-6)
        self.weights_proj = nn.Linear(self.hidden_size, self.num_index_heads, bias=False)

    @torch.no_grad()
    def select(self, hidden_states: torch.Tensor, *, doc_id: torch.Tensor | None = None) -> torch.Tensor:
        """Compute detached boolean top-k mask `[B, N, N // ratio]` reusable by `NativeSparseConversion`."""
        b, n, _ = hidden_states.shape
        q = self.q_proj(hidden_states).float().view(b, n, self.num_index_heads, self.index_dim)
        k = self.k_norm(self.k_proj(hidden_states)).float()
        w = self.weights_proj(hidden_states).float() * (self.index_dim**-0.5)
        if self.compression_ratio > 1:
            blocks = n // self.compression_ratio
            if blocks == 0:
                return torch.ones((b, n, 1), device=hidden_states.device, dtype=torch.bool)
            k_eff = k[:, : blocks * self.compression_ratio].view(b, blocks, self.compression_ratio, self.index_dim).mean(2)
            end = (torch.arange(blocks, device=hidden_states.device) + 1) * self.compression_ratio - 1
            if doc_id is not None:
                k_doc = doc_id[:, end]
        else:
            k_eff = k
            end = torch.arange(n, device=hidden_states.device)
            k_doc = doc_id
        # scores_h: [B, H, Q, K]
        scores_h = torch.einsum("bqhd,bkd->bhqk", q, k_eff).relu()
        scores = (scores_h.permute(0, 2, 3, 1) * w.unsqueeze(2)).sum(-1)
        qi = torch.arange(n, device=hidden_states.device)
        allowed = end[None, :] <= qi[:, None]
        if doc_id is not None:
            same_doc = doc_id[:, :, None] == k_doc[:, None, :]
            mask = allowed[None] & same_doc
        else:
            mask = allowed[None]
        scores = scores.masked_fill(~mask, float("-inf"))
        cnt = min(self.sparse_topk, k_eff.shape[1])
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(-1, scores.topk(cnt, dim=-1).indices, True)
        return selected & mask


class MultiLatentProjection(nn.Module):
    """Multi-Head Latent Attention (MLA) Q/KV low-rank projection supporting uniform head_dim execution."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        *,
        q_lora_rank: int = 0,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.q_lora_rank = int(q_lora_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(v_head_dim)

        if self.q_lora_rank > 0:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=rms_norm_eps)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_a_proj = self.q_a_layernorm = self.q_b_proj = None
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = hidden_states.shape
        if self.q_a_proj is not None:
            q_full = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))).view(
                b, s, self.num_heads, self.qk_head_dim
            )
        else:
            q_full = self.q_proj(hidden_states).view(b, s, self.num_heads, self.qk_head_dim)
        q_nope, q_pe = q_full.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)

        kv_comp = self.kv_a_proj_with_mqa(hidden_states)
        kv_latent, k_pe_raw = kv_comp.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        kv_up = self.kv_b_proj(self.kv_a_layernorm(kv_latent)).view(
            b, s, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv_up.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)

        cos_pe = cos[..., : self.qk_rope_head_dim]
        sin_pe = sin[..., : self.qk_rope_head_dim]
        k_pe = k_pe_raw.unsqueeze(2)
        q_pe, k_pe = apply_rope_qk(q_pe, k_pe, cos_pe, sin_pe)
        q = torch.cat((q_nope, q_pe), dim=-1).contiguous()
        k = torch.cat((k_nope, k_pe.expand(b, s, self.num_heads, self.qk_rope_head_dim)), dim=-1).contiguous()
        return q, k, v.contiguous()


# ---------------------------------------------------------------------------
# Unified block-scaled MoE Dispatch, EP8 Comm Packing, and Router
# ---------------------------------------------------------------------------


def _ep_exchange_tokens(
    x: torch.Tensor,
    send_splits: list[int],
    recv_splits: list[int],
    group,
    ep_size: int,
) -> torch.Tensor:
    if ep_size <= 1 or group is None:
        return x
    total_recv = sum(recv_splits)
    out = x.new_empty((total_recv, *x.shape[1:]))
    dist.all_to_all_single(
        out, x.contiguous(), output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group
    )
    return out


class _EPDispatchA2A(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_send,
        send_splits,
        recv_splits,
        group,
        ep_size,
        comm_quant,
        use_rht_comm,
        hidden_size,
        w_send=None,
        exp_send=None,
    ):
        cq = bool(comm_quant and x_send.is_cuda and x_send.dtype == torch.bfloat16 and (hidden_size % 32 == 0))
        if w_send is None:
            ctx.meta = (
                send_splits, recv_splits, group, int(ep_size), bool(comm_quant),
                bool(use_rht_comm), int(hidden_size), x_send.dtype, False, 0, 0,
            )
            if cq:
                return unpack_nvfp4_comm_tokens(
                    _ep_exchange_tokens(pack_nvfp4_comm_tokens(x_send, use_4over6=True), send_splits, recv_splits, group, ep_size),
                    hidden_size,
                )
            return _ep_exchange_tokens(x_send.to(torch.bfloat16), send_splits, recv_splits, group, ep_size).to(x_send.dtype)
        px = pack_nvfp4_comm_tokens(x_send, use_4over6=True) if cq else x_send.to(torch.bfloat16).contiguous().view(torch.uint8)
        sx, k_top = px.shape[1], w_send.shape[1]
        rb = _ep_exchange_tokens(
            torch.cat(
                (px, w_send.float().contiguous().view(torch.uint8), exp_send.to(torch.int16).contiguous().view(torch.uint8)),
                dim=1,
            ),
            send_splits,
            recv_splits,
            group,
            ep_size,
        )
        rx_b = rb[:, :sx].contiguous()
        x_r = unpack_nvfp4_comm_tokens(rx_b, hidden_size).to(x_send.dtype) if cq else rx_b.view(torch.bfloat16).to(x_send.dtype)
        w_r = rb[:, sx : sx + 4 * k_top].contiguous().view(torch.float32)
        exp_r = rb[:, sx + 4 * k_top :].contiguous().view(torch.int16).to(torch.int32)
        ctx.meta = (
            send_splits, recv_splits, group, int(ep_size), bool(comm_quant),
            bool(use_rht_comm), int(hidden_size), x_send.dtype, True, sx, k_top,
        )
        ctx.mark_non_differentiable(exp_r)
        return x_r, w_r, exp_r

    @staticmethod
    def backward(ctx, dy_recv, dw_recv=None, _dexp=None):
        ss, rs, g, ep, cq, rht, h, dt, has_w, _, _ = ctx.meta
        pack_dy = bool(cq and dy_recv.is_cuda and (h % 32 == 0))
        if pack_dy:
            sm = _next_comm_sign_mask()
            pdy = pack_rht32_s2f6_tokens(dy_recv.to(torch.bfloat16), sm, use_rht=rht)
        else:
            sm = 0
            pdy = dy_recv.to(torch.bfloat16).contiguous().view(torch.uint8)
        if not (has_w and dw_recv is not None):
            r = _ep_exchange_tokens(pdy, rs, ss, g, ep) if pack_dy else _ep_exchange_tokens(dy_recv.to(torch.bfloat16), rs, ss, g, ep)
            dx = (unpack_rht32_s2f6_tokens(r, h, sm, use_rht=rht) if pack_dy else r).to(dt)
            return (dx, None, None, None, None, None, None, None, None, None) if has_w else (dx, None, None, None, None, None, None, None)
        sdy = pdy.shape[1]
        rb = _ep_exchange_tokens(torch.cat((pdy, dw_recv.float().contiguous().view(torch.uint8)), dim=1), rs, ss, g, ep)
        rdx = rb[:, :sdy].contiguous()
        dx = (unpack_rht32_s2f6_tokens(rdx, h, sm, use_rht=rht) if pack_dy else rdx.view(torch.bfloat16)).to(dt)
        return dx, None, None, None, None, None, None, None, rb[:, sdy:].contiguous().view(torch.float32), None


class _EPCombineA2A(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_expert, send_splits, recv_splits, group, ep_size, comm_quant, use_rht_comm, hidden_size):
        ctx.meta = (send_splits, recv_splits, group, int(ep_size), bool(comm_quant), bool(use_rht_comm), int(hidden_size), y_expert.dtype)
        if comm_quant and y_expert.is_cuda and (hidden_size % 32 == 0):
            sm = _next_comm_sign_mask()
            packed = pack_rht32_s2f6_tokens(y_expert.to(torch.bfloat16), sm, use_rht=use_rht_comm)
            recv_packed = _ep_exchange_tokens(packed, send_splits, recv_splits, group, ep_size)
            return unpack_rht32_s2f6_tokens(recv_packed, hidden_size, sm, use_rht=use_rht_comm).to(y_expert.dtype)
        return _ep_exchange_tokens(y_expert.to(torch.bfloat16), send_splits, recv_splits, group, ep_size).to(y_expert.dtype)

    @staticmethod
    def backward(ctx, dy_home):
        send_splits, recv_splits, group, ep_size, comm_quant, use_rht_comm, hidden_size, dtype = ctx.meta
        if comm_quant and dy_home.is_cuda and (hidden_size % 32 == 0):
            sm = _next_comm_sign_mask()
            packed = pack_rht32_s2f6_tokens(dy_home.to(torch.bfloat16), sm, use_rht=use_rht_comm)
            dy_packed = _ep_exchange_tokens(packed, recv_splits, send_splits, group, ep_size)
            dy_expert = unpack_rht32_s2f6_tokens(dy_packed, hidden_size, sm, use_rht=use_rht_comm).to(dtype)
        else:
            dy_expert = _ep_exchange_tokens(dy_home.to(torch.bfloat16), recv_splits, send_splits, group, ep_size).to(dtype)
        return dy_expert, None, None, None, None, None, None, None


class _MoeHomeGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tok_u_i32, inv_home, ep_size):
        t_tok, h, m_su = int(x.shape[0]), int(x.shape[1]), int(tok_u_i32.numel())
        ctx.meta = (t_tok, h, m_su, int(ep_size), x.dtype)
        if m_su == 0:
            ctx.save_for_backward()
            return x.new_empty((0, h))
        if not (x.is_cuda and x.dtype == torch.bfloat16 and h % 8 == 0):
            ctx.save_for_backward(tok_u_i32.long())
            return x.index_select(0, tok_u_i32.long())
        ef, x_su = _dummy_f32(x.device), torch.empty((m_su, h), device=x.device, dtype=torch.bfloat16)
        _tl_moe_combine_bwd_k(h, 1, 0, 0)(x.contiguous(), _dummy_tensor(x.device, torch.bfloat16, (1, h)), ef, tok_u_i32, x_su, ef)
        ctx.save_for_backward(inv_home.view(-1))
        return x_su

    @staticmethod
    def backward(ctx, dy_su):
        t_tok, h, m_su, ep_size, x_dt = ctx.meta
        if m_su == 0 or not ctx.needs_input_grad[0]:
            return (dy_su.new_zeros((t_tok, h), dtype=x_dt) if m_su == 0 else None), None, None, None
        inv_t = ctx.saved_tensors[0]
        if inv_t.dtype == torch.int64 or not (dy_su.is_cuda and dy_su.dtype == torch.bfloat16 and h % 8 == 0):
            return torch.zeros((t_tok, h), device=dy_su.device, dtype=torch.float32).index_add(0, inv_t.long(), dy_su.float()).to(x_dt), None, None, None
        ef, dx = _dummy_f32(dy_su.device), torch.empty((t_tok, h), device=dy_su.device, dtype=torch.bfloat16)
        _tl_moe_gather_bwd_k(h, h, ep_size, 0)(dy_su.contiguous(), ef, inv_t, dx, ef)
        return (dx if dx.dtype == x_dt else dx.to(x_dt)), None, None, None


class _MoeHomeCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_su, tok_u_i32, inv_home, shared_opt, ep_size, t_tok):
        h, m_su, has_sh = int(y_su.shape[1]), int(y_su.shape[0]), int(shared_opt is not None)
        ctx.meta = (t_tok, h, m_su, has_sh, y_su.dtype, shared_opt.dtype if has_sh else y_su.dtype)
        if m_su == 0:
            ctx.save_for_backward()
            return shared_opt.to(y_su.dtype) if has_sh else y_su.new_zeros((t_tok, h))
        if not (y_su.is_cuda and y_su.dtype == torch.bfloat16 and h % 8 == 0):
            base = shared_opt.float().clone() if has_sh else torch.zeros((t_tok, h), device=y_su.device, dtype=torch.float32)
            ctx.save_for_backward(tok_u_i32.long())
            return base.index_add(0, tok_u_i32.long(), y_su.float()).to(y_su.dtype)
        ef = _dummy_f32(y_su.device)
        sh_in = shared_opt.to(torch.bfloat16).contiguous() if has_sh else _dummy_tensor(y_su.device, torch.bfloat16, (1, 1))
        out = torch.empty((t_tok, h), device=y_su.device, dtype=torch.bfloat16)
        _tl_moe_combine_fwd_k(h, h, ep_size, 0, has_sh)(y_su.contiguous(), ef, inv_home.view(-1), sh_in, out)
        ctx.save_for_backward(tok_u_i32)
        return out

    @staticmethod
    def backward(ctx, dout):
        t_tok, h, m_su, has_sh, y_dt, sh_dt = ctx.meta
        dsh = dout.to(sh_dt) if (has_sh and ctx.needs_input_grad[3]) else None
        if m_su == 0 or not ctx.needs_input_grad[0]:
            return (dout.new_empty((0, h), dtype=y_dt) if m_su == 0 else None), None, None, dsh, None, None
        tok_u = ctx.saved_tensors[0]
        if tok_u.dtype == torch.int64 or not (dout.is_cuda and dout.dtype == torch.bfloat16 and h % 8 == 0):
            return dout.index_select(0, tok_u.long()).to(y_dt), None, None, dsh, None, None
        ef, dy_su = _dummy_f32(dout.device), torch.empty((m_su, h), device=dout.device, dtype=torch.bfloat16)
        _tl_moe_combine_bwd_k(h, 1, 0, 0)(dout.contiguous(), _dummy_tensor(dout.device, torch.bfloat16, (1, h)), ef, tok_u, dy_su, ef)
        return (dy_su if dy_su.dtype == y_dt else dy_su.to(y_dt)), None, None, dsh, None, None


def _pad_moe_w12(w1: torch.Tensor, w2: torch.Tensor, e_loc: int, i_dim: int, i_pad: int, h: int, h_pad: int):
    if i_dim == i_pad and h == h_pad:
        return w1.contiguous(), w2.contiguous()
    w1_p = w1.new_zeros((e_loc, 2 * i_pad, h_pad))
    w1_p[:, :i_dim, :h].copy_(w1[:, :i_dim, :])
    w1_p[:, i_pad : i_pad + i_dim, :h].copy_(w1[:, i_dim:, :])
    w2_p = w2.new_zeros((e_loc, h_pad, i_pad))
    w2_p[:, :h, :i_dim].copy_(w2)
    return w1_p, w2_p


def _get_cached_moe_weights(
    w1: torch.Tensor, w2: torch.Tensor, e_loc: int, i_dim: int, i_pad: int, h: int, h_pad: int, mode: str, use_4o6: bool
):
    use_cache = _tlq._WEIGHT_CACHE_ACTIVE and not torch.compiler.is_compiling()
    key = (
        "moe_w", int(w1.data_ptr()), int(w2.data_ptr()), int(w1._version), int(w2._version),
        _tlq._OPTIM_STEP_VERSION, e_loc, i_dim, i_pad, h, h_pad, mode, bool(use_4o6),
    ) if use_cache else None
    if key is not None and key in _tlq._WEIGHT_QUANT_CACHE:
        return _tlq._WEIGHT_QUANT_CACHE[key]
    w1_w, w2_w = _pad_moe_w12(w1, w2, e_loc, i_dim, i_pad, h, h_pad)
    if mode == "bf16":
        res = (w1_w, w2_w)
    else:
        ef = _dummy_f32(w1.device)
        if mode == "mxfp8":
            w1q, sfw1 = quantize_mxfp8_utccp(w1_w.reshape(-1, h_pad), use_sr=False, seed=0)
            w2q, sfw2 = quantize_mxfp8_utccp(w2_w.reshape(-1, i_pad), use_sr=False, seed=0)
            sfw1 = sfw1.view(e_loc * ((2 * i_pad) // 128) * (h_pad // 256), 2, 128)
            sfw2 = sfw2.view(e_loc * (h_pad // 128) * (i_pad // 256), 2, 128)
            ow1 = ow2 = ef
        else:
            w1q, sfw1, ow1 = quantize_nvfp4_utccp(w1_w.reshape(-1, h_pad), use_4over6=use_4o6, use_sr=False, seed=0)
            w2q, sfw2, ow2 = quantize_nvfp4_utccp(w2_w.reshape(-1, i_pad), use_4over6=use_4o6, use_sr=False, seed=0)
            sfw1 = sfw1.view(e_loc * ((2 * i_pad) // 128) * (h_pad // 256), 4, 128)
            sfw2 = sfw2.view(e_loc * (h_pad // 128) * (i_pad // 256), 4, 128)
        res = (w1q, sfw1, ow1, w2q, sfw2, ow2)
    if key is not None:
        _tlq._WEIGHT_QUANT_CACHE[key] = res
    return res


def _get_cached_moe_wt(
    wq, sfw, ow, e_loc: int, n_dim: int, k_dim: int, mode: str, sr_flag: bool, use_4o6: bool, nvfp4_bwd: bool, s_seed: int
):
    dev = wq.device
    use_mxfp8_dgrad = mode == "mxfp8" or (mode != "nvfp4-naive" and not nvfp4_bwd)
    use_cache = _tlq._WEIGHT_CACHE_ACTIVE and not torch.compiler.is_compiling()
    key = (
        "moe_wt", int(wq.data_ptr()), int(sfw.data_ptr()), _tlq._OPTIM_STEP_VERSION,
        e_loc, n_dim, k_dim, mode, bool(sr_flag), bool(use_4o6), bool(nvfp4_bwd),
    ) if use_cache else None
    if key is not None and key in _tlq._WEIGHT_QUANT_CACHE:
        return _tlq._WEIGHT_QUANT_CACHE[key]
    if use_mxfp8_dgrad:
        wt = torch.empty((e_loc * k_dim, n_dim), device=dev, dtype=torch.float8_e4m3fn)
        sf_wt = torch.empty((e_loc * (k_dim // 128) * (n_dim // 256), 2, 128), device=dev, dtype=torch.uint32)
        if mode == "mxfp8":
            _tl_batched_mxfp8_to_mxfp8_transpose_k(e_loc, n_dim, k_dim)(wq, sfw, wt, sf_wt)
        else:
            _tl_batched_nvfp4_to_mxfp8_sr_transpose_k(e_loc, n_dim, k_dim, 256, int(sr_flag))(wq, sfw, ow, s_seed, wt, sf_wt)
        res = (wt, sf_wt, None)
    else:
        wt_bf = _tl_batched_nvfp4_dequant_transpose_bf16_k(e_loc, n_dim, k_dim, 256)(wq, sfw, ow)
        wt, sf_wt, owt = quantize_nvfp4_utccp(wt_bf.reshape(-1, n_dim), use_4over6=use_4o6, use_sr=sr_flag, seed=s_seed)
        sf_wt = sf_wt.view(e_loc * (k_dim // 128) * (n_dim // 256), 4, 128)
        del wt_bf
        res = (wt, sf_wt, owt)
    if key is not None:
        _tlq._WEIGHT_QUANT_CACHE[key] = res
    return res


def _fast_moe_bwd_stage(
    dy_pad, xq, sfx, ox, wq, sfw, ow,
    e_loc, n_dim, k_dim, m_upper, num_m_tiles,
    tile_expert, tile_m_tile, expert_k256_range, k256_expert, active_m,
    bn_w, mode, use_sr, use_4over6, nvfp4_bwd, rng_rows, ody=None,
):
    dev = dy_pad.device
    dw = torch.empty((e_loc, n_dim, k_dim), device=dev, dtype=torch.bfloat16)
    dx_pad = torch.empty((m_upper, k_dim), device=dev, dtype=torch.bfloat16)
    use_mxfp8_dgrad = mode == "mxfp8" or (mode != "nvfp4-naive" and not nvfp4_bwd)
    use_4o6 = bool(use_4over6) and (mode == "nvfp4-4bit")
    bn_dx = 256 if (k_dim % 256 == 0) else 128
    if use_mxfp8_dgrad:
        sr_flag = False if mode == "mxfp8" else use_sr
        s1, s2, s3, sb = ((_next_philox_seed() for _ in range(4)) if sr_flag else (0, 0, 0, 0))
        dyq, sf_dy, dyt, sf_dyt = quantize_mxfp8_dual_utccp(
            dy_pad, use_sr=sr_flag, seed_row=s1, seed_col=s2, active_m=active_m, rng_rows=rng_rows
        )
        wt, sf_wt, _ = _get_cached_moe_wt(wq, sfw, ow, e_loc, n_dim, k_dim, mode, sr_flag, use_4o6, nvfp4_bwd, s3)
        grouped_mxfp8_tma_ws(num_m_tiles, e_loc, m_upper, k_dim, n_dim, block_N=bn_dx)(
            dyq, wt, sf_dy, sf_wt, tile_expert, tile_m_tile, dx_pad
        )
        del dyq, sf_dy
        xt = torch.empty((k_dim, m_upper), device=dev, dtype=torch.float8_e4m3fn)
        sf_xt = torch.empty(((k_dim // 128) * (m_upper // 256), 2, 128), device=dev, dtype=torch.uint32)
        if mode == "mxfp8":
            _tl_batched_mxfp8_to_mxfp8_transpose_k(1, m_upper, k_dim, active_m=active_m)(xq, sfx, xt, sf_xt)
        else:
            _tl_batched_nvfp4_to_mxfp8_sr_transpose_k(1, m_upper, k_dim, 256, int(sr_flag), active_m=active_m, rng_rows=rng_rows)(
                xq, sfx, ox, sb, xt, sf_xt
            )
        grouped_wgrad_mxfp8_tma_ws(e_loc, n_dim, k_dim, m_upper, block_N=bn_w)(
            dyt, xt, sf_dyt, sf_xt, expert_k256_range, dw.view(e_loc * n_dim, k_dim)
        )
        return dx_pad, dw
    s1, s2, sa, sb = ((_next_philox_seed() for _ in range(4)) if use_sr else (0, 0, 0, 0))
    dyq, sf_dy, ody = quantize_nvfp4_utccp(
        dy_pad, use_4over6=use_4o6, use_sr=use_sr, seed=s1, active_m=active_m, outer=ody
    )
    wt, sf_wt, owt = _get_cached_moe_wt(wq, sfw, ow, e_loc, n_dim, k_dim, mode, use_sr, use_4o6, nvfp4_bwd, s2)
    grouped_nvfp4_tma_ws(num_m_tiles, e_loc, m_upper, k_dim, n_dim, block_N=bn_dx)(
        dyq, wt, sf_dy, sf_wt, ody, owt, tile_expert, tile_m_tile, dx_pad
    )
    del dyq, sf_dy, ody
    dytq, sf_dyt, odyt_e = quantize_nvfp4_segmented_utccp(
        dy_pad.t().contiguous(), expert_k256_range, k256_expert, use_4over6=use_4o6, use_sr=use_sr, seed=sa
    )
    xt_bf = _tl_batched_nvfp4_dequant_transpose_bf16_k(1, m_upper, k_dim, 256, active_m=active_m)(xq, sfx, ox)
    xtq, sf_xt, oxt_e = quantize_nvfp4_segmented_utccp(
        xt_bf, expert_k256_range, k256_expert, use_4over6=use_4o6, use_sr=use_sr, seed=sb
    )
    del xt_bf
    grouped_wgrad_nvfp4_tma_ws(e_loc, n_dim, k_dim, m_upper, block_N=bn_w)(
        dytq, xtq, sf_dyt, sf_xt, odyt_e.reshape(-1), oxt_e.reshape(-1), expert_k256_range, dw.view(e_loc * n_dim, k_dim)
    )
    return dx_pad, dw


class _FastMoEGroupedFn(torch.autograd.Function):
    """Zero-sync GPU MoE grouped GEMM supporting bf16/mxfp8/nvfp4, arbitrary aligned widths, and direct gather/combine."""

    @staticmethod
    def forward(
        ctx, x_in, w1, w2, counts_i32, prob_in, mode, use_sr, use_4over6, nvfp4_bwd, g_cap, u_cap,
        order_i32=None, topk=1, post_w=None, shared_out=None, ep_assignments=0,
    ):
        e_loc, two_i, h = w1.shape
        i_dim, direct = two_i // 2, int(order_i32 is not None)
        m_recv = int(order_i32.numel()) if direct else int(x_in.shape[0])
        t_tok = int(x_in.shape[0])
        has_prob, has_pw, has_sh = int(prob_in is not None), int(post_w is not None), int(shared_out is not None)
        pw_len = int(post_w.numel()) if has_pw else 0
        ctx.empty_cfg = (
            m_recv, t_tok, e_loc, two_i, i_dim, h, has_prob, direct, has_pw, has_sh, pw_len,
            x_in.dtype, w1.dtype, post_w.dtype if has_pw else torch.float32, shared_out.dtype if has_sh else x_in.dtype,
        )
        if m_recv == 0:
            ctx.save_for_backward()
            return shared_out.to(x_in.dtype) if (direct and has_sh) else x_in.new_zeros((t_tok if direct else 0, h))
        dev = x_in.device
        align = 128 if mode == "bf16" else 256
        h_pad, i_pad = ((h + align - 1) // align) * align, ((i_dim + align - 1) // align) * align
        two_i_pad = 2 * i_pad
        m_upper, ctx.rng_rows = _moe_workspace_rows(
            m_recv, e_loc, int(ep_assignments), compact=not (use_sr and (nvfp4_bwd or mode == "nvfp4-naive")),
        )
        num_m_tiles = m_upper // 128
        src_off, dst_off, tile_expert, tile_m_tile, expert_k256_range, k256_expert, active_m, row_valid, p2s, _ = _tl_moe_build_meta_k(e_loc, m_upper)(
            counts_i32.to(torch.int32)
        )
        x_pad = torch.empty((m_upper, h_pad), device=dev, dtype=torch.bfloat16)
        ef, dummy_bf = _dummy_f32(dev), _dummy_tensor(dev, torch.bfloat16, (1, 1))
        p_in = prob_in.float().contiguous() if has_prob else ef
        prob_pad = torch.empty((m_upper,), device=dev, dtype=torch.float32) if has_prob else ef
        is_nvfp4 = mode in ("nvfp4-4bit", "nvfp4-naive")
        use_4o6 = bool(use_4over6) and (mode == "nvfp4-4bit")
        inv_denom = (1.0 / (6.0 * 256.0 if use_4o6 else 6.0 * 448.0)) if (is_nvfp4 and direct) else 0.0
        if direct:
            ord_c = order_i32.to(torch.int32).contiguous()
            inv_len = max(m_recv, t_tok * int(topk))
            inv_row = torch.empty((inv_len,), device=dev, dtype=torch.int32)
            if inv_len > m_recv:
                inv_row.fill_(-1)
            ox_pre = torch.empty((m_upper,), device=dev, dtype=torch.float32) if is_nvfp4 else ef
            _tl_moe_direct_pack_k(h, h_pad, int(topk), has_prob, int(is_nvfp4), 0, 0, 1, inv_denom)(
                x_in.to(torch.bfloat16).contiguous(), p_in, ord_c, p2s, active_m, dummy_bf, x_pad, prob_pad, ox_pre, ef, inv_row
            )
        else:
            _tl_moe_pack_pad_k(e_loc, h, h_pad, has_prob, 0)(
                x_in.to(torch.bfloat16).contiguous(), x_pad, counts_i32, src_off, dst_off, p_in, prob_pad
            )
        w_bundle = _get_cached_moe_weights(w1, w2, e_loc, i_dim, i_pad, h, h_pad, str(mode), use_4o6)
        gu_pad = torch.empty((m_upper, two_i_pad), device=dev, dtype=torch.bfloat16)
        act_pad = torch.empty((m_upper, i_pad), device=dev, dtype=torch.bfloat16)
        y_pad = torch.empty((m_upper, h_pad), device=dev, dtype=torch.bfloat16)
        if mode == "bf16":
            w1_w, w2_w = w_bundle
            grouped_bf16_tma_ws(num_m_tiles, e_loc, m_upper, two_i_pad, h_pad, trans_b=False)(
                x_pad, w1_w.reshape(-1, h_pad), tile_expert, tile_m_tile, gu_pad
            )
            _tl_prob_soft_swiglu_fwd_k(i_dim, i_pad, has_prob, 0, float(g_cap), float(u_cap), 0.0)(
                gu_pad, prob_pad, active_m, row_valid, act_pad, ef
            )
            grouped_bf16_tma_ws(num_m_tiles, e_loc, m_upper, h_pad, i_pad, trans_b=False)(
                act_pad, w2_w.reshape(-1, i_pad), tile_expert, tile_m_tile, y_pad
            )
            saved = [
                x_pad, act_pad, gu_pad, w1_w, w2_w, counts_i32, src_off, dst_off, tile_expert, tile_m_tile,
                expert_k256_range, k256_expert, active_m, row_valid, prob_pad,
            ]
        else:
            w1q, sfw1, ow1, w2q, sfw2, ow2 = w_bundle
            bn_w1_fwd = 256 if (two_i_pad % 256 == 0) else 128
            bn_w2_fwd = 256 if (h_pad % 256 == 0) else 128
            if mode == "mxfp8":
                xq, sfx = quantize_mxfp8_utccp(x_pad, use_sr=False, seed=0, active_m=active_m)
                ox = ef
                grouped_mxfp8_tma_ws(num_m_tiles, e_loc, m_upper, two_i_pad, h_pad, block_N=bn_w1_fwd)(
                    xq, w1q, sfx, sfw1, tile_expert, tile_m_tile, gu_pad
                )
            else:
                xq, sfx, ox = quantize_nvfp4_utccp(
                    x_pad, use_4over6=use_4o6, use_sr=False, seed=0, active_m=active_m, outer=(ox_pre if direct else None)
                )
                grouped_nvfp4_tma_ws(num_m_tiles, e_loc, m_upper, two_i_pad, h_pad, block_N=bn_w1_fwd)(
                    xq, w1q, sfx, sfw1, ox, ow1, tile_expert, tile_m_tile, gu_pad
                )
            del x_pad
            oact_pre = torch.empty((m_upper,), device=dev, dtype=torch.float32) if is_nvfp4 else ef
            inv_denom_a = 1.0 / (6.0 * 256.0 if use_4o6 else 6.0 * 448.0) if is_nvfp4 else 0.0
            _tl_prob_soft_swiglu_fwd_k(i_dim, i_pad, has_prob, int(is_nvfp4), float(g_cap), float(u_cap), inv_denom_a)(
                gu_pad, prob_pad, active_m, row_valid, act_pad, oact_pre
            )
            if mode == "mxfp8":
                actq, sfact = quantize_mxfp8_utccp(act_pad, use_sr=False, seed=0, active_m=active_m)
                oact = ef
                grouped_mxfp8_tma_ws(num_m_tiles, e_loc, m_upper, h_pad, i_pad, block_N=bn_w2_fwd)(
                    actq, w2q, sfact, sfw2, tile_expert, tile_m_tile, y_pad
                )
            else:
                actq, sfact, oact = quantize_nvfp4_utccp(
                    act_pad, use_4over6=use_4o6, use_sr=False, seed=0, active_m=active_m, outer=oact_pre
                )
                grouped_nvfp4_tma_ws(num_m_tiles, e_loc, m_upper, h_pad, i_pad, block_N=bn_w2_fwd)(
                    actq, w2q, sfact, sfw2, oact, ow2, tile_expert, tile_m_tile, y_pad
                )
            del act_pad
            saved = [
                xq, sfx, ox, w1q, sfw1, ow1, gu_pad, actq, sfact, oact, w2q, sfw2, ow2,
                counts_i32, src_off, dst_off, tile_expert, tile_m_tile, expert_k256_range, k256_expert, active_m, row_valid, prob_pad,
            ]
        ctx.meta = (
            e_loc, i_dim, i_pad, h, h_pad, m_recv, t_tok, m_upper, num_m_tiles, has_prob, direct, int(topk),
            has_pw, has_sh, str(mode), bool(use_sr), bool(use_4over6), bool(nvfp4_bwd), float(g_cap), float(u_cap),
            x_in.dtype, w1.dtype,
        )
        if direct:
            pw_c = post_w.float().contiguous() if has_pw else ef
            sh_in = shared_out.to(torch.bfloat16).contiguous() if has_sh else dummy_bf
            y_out = torch.empty((t_tok, h), device=dev, dtype=torch.bfloat16)
            _tl_moe_combine_fwd_k(h, h_pad, int(topk), has_pw, has_sh)(y_pad, pw_c, inv_row, sh_in, y_out)
            saved.extend([ord_c, inv_row, p2s])
            if has_pw:
                saved.extend([y_pad, pw_c])
        else:
            y_out = torch.empty((m_recv, h), device=dev, dtype=torch.bfloat16)
            _tl_moe_pack_pad_k(e_loc, h, h_pad, 0, 1)(y_pad, y_out, counts_i32, src_off, dst_off, ef, ef)
        ctx.save_for_backward(*saved)
        return y_out if y_out.dtype == x_in.dtype else y_out.to(x_in.dtype)

    @staticmethod
    def backward(ctx, dy_out):
        (m_recv, t_tok, e_loc, two_i, i_dim, h, has_prob, direct, has_pw, has_sh, pw_len,
         x_dtype, w_dtype, pw_dtype, sh_dtype) = ctx.empty_cfg
        if m_recv == 0:
            dp = dy_out.new_zeros((0,), dtype=torch.float32) if has_prob else None
            dpw = dy_out.new_zeros((pw_len,), dtype=pw_dtype) if has_pw else None
            dsh = dy_out.to(sh_dtype) if (direct and has_sh and ctx.needs_input_grad[14]) else None
            return (
                dy_out.new_zeros((t_tok if direct else 0, h), dtype=x_dtype),
                dy_out.new_zeros((e_loc, two_i, h), dtype=w_dtype),
                dy_out.new_zeros((e_loc, h, i_dim), dtype=w_dtype),
                None, dp, None, None, None, None, None, None, None, None, dpw, dsh, None,
            )[:len(ctx.needs_input_grad)]
        (e_loc, i_dim, i_pad, h, h_pad, m_recv, t_tok, m_upper, num_m_tiles, has_prob, direct, topk,
         has_pw, has_sh, mode, use_sr, use_4over6, nvfp4_bwd, g_cap, u_cap, x_dtype, w_dtype) = ctx.meta
        two_i_pad, dev = 2 * i_pad, dy_out.device
        ef, dummy_bf = _dummy_f32(dev), _dummy_tensor(dev, torch.bfloat16, (1, 1))
        n_base = 15 if mode == "bf16" else 23
        saved = ctx.saved_tensors
        base_t, extra_t = saved[:n_base], saved[n_base:]
        dy_pad = torch.empty((m_upper, h_pad), device=dev, dtype=torch.bfloat16)
        dy_c = dy_out.to(torch.bfloat16).contiguous()
        use_mxfp8_dgrad = mode == "mxfp8" or (mode != "nvfp4-naive" and not nvfp4_bwd)
        use_4o6 = bool(use_4over6) and (mode == "nvfp4-4bit")
        if direct:
            ord_c, inv_row, p2s = extra_t[:3]
            y_pad_sv, pw_c = (extra_t[3], extra_t[4]) if has_pw else (dummy_bf, ef)
            need_ody = int(mode != "bf16" and not use_mxfp8_dgrad)
            inv_denom_b = (1.0 / (6.0 * 256.0 if use_4o6 else 6.0 * 448.0)) if need_ody else 0.0
            ody_pre = torch.empty((m_upper,), device=dev, dtype=torch.float32) if need_ody else ef
            need_dpw = int(has_pw and ctx.needs_input_grad[13])
            dpw_len = int(pw_c.numel()) if has_pw else m_recv
            dpw = (
                (torch.zeros((dpw_len,), device=dev, dtype=torch.float32) if dpw_len > m_recv else torch.empty((dpw_len,), device=dev, dtype=torch.float32))
                if need_dpw
                else ef
            )
            active_m_t = base_t[12] if mode == "bf16" else base_t[20]
            _tl_moe_direct_pack_k(h, h_pad, topk, has_pw, need_ody, 1, need_dpw, 0, inv_denom_b)(
                dy_c, pw_c, ord_c, p2s, active_m_t, y_pad_sv, dy_pad, ef, ody_pre, dpw, _dummy_i32(dev)
            )
            ody_arg = ody_pre if need_ody else None
        else:
            counts_c, src_off_c, dst_off_c = (
                (base_t[5], base_t[6], base_t[7]) if mode == "bf16" else (base_t[13], base_t[14], base_t[15])
            )
            _tl_moe_pack_pad_k(e_loc, h, h_pad, 0, 0)(dy_c, dy_pad, counts_c, src_off_c, dst_off_c, ef, ef)
            ody_arg, dpw, need_dpw = None, None, 0
        if mode == "bf16":
            (x_pad, act_pad, gu_pad, w1_w, w2_w, counts_i32, src_off, dst_off,
             tile_expert, tile_m_tile, expert_k256_range, k256_expert, active_m, row_valid, prob_pad) = base_t
            dact_pad = torch.empty((m_upper, i_pad), device=dev, dtype=torch.bfloat16)
            grouped_bf16_tma_ws(num_m_tiles, e_loc, m_upper, i_pad, h_pad, trans_b=True)(
                dy_pad, w2_w.reshape(-1, i_pad), tile_expert, tile_m_tile, dact_pad
            )
            dw2_pad = torch.empty((e_loc, h_pad, i_pad), device=dev, dtype=torch.bfloat16)
            grouped_wgrad_bf16_tma_ws(e_loc, h_pad, i_pad, m_upper)(
                dy_pad, act_pad, expert_k256_range, dw2_pad.view(-1, i_pad)
            )
            del dy_pad, act_pad
            dgu_pad = torch.empty((m_upper, two_i_pad), device=dev, dtype=torch.bfloat16)
            dprob_pad = torch.empty((m_upper,), device=dev, dtype=torch.float32) if has_prob else ef
            _tl_prob_soft_swiglu_bwd_k(i_dim, i_pad, has_prob, g_cap, u_cap)(
                dact_pad, gu_pad, prob_pad, active_m, row_valid, dgu_pad, dprob_pad
            )
            del dact_pad, gu_pad
            dx_pad = torch.empty((m_upper, h_pad), device=dev, dtype=torch.bfloat16)
            grouped_bf16_tma_ws(num_m_tiles, e_loc, m_upper, h_pad, two_i_pad, trans_b=True)(
                dgu_pad, w1_w.reshape(-1, h_pad), tile_expert, tile_m_tile, dx_pad
            )
            dw1_pad = torch.empty((e_loc, two_i_pad, h_pad), device=dev, dtype=torch.bfloat16)
            grouped_wgrad_bf16_tma_ws(e_loc, two_i_pad, h_pad, m_upper)(
                dgu_pad, x_pad, expert_k256_range, dw1_pad.view(-1, h_pad)
            )
            del dgu_pad, x_pad
        else:
            (xq, sfx, ox, w1q, sfw1, ow1, gu_pad, actq, sfact, oact, w2q, sfw2, ow2,
             counts_i32, src_off, dst_off, tile_expert, tile_m_tile, expert_k256_range, k256_expert, active_m, row_valid, prob_pad) = base_t
            bn_w2 = 128 if (i_pad % 256 != 0 or e_loc * (h_pad // 128) * (i_pad // 256) < 128) else 256
            bn_w1 = 128 if (h_pad % 256 != 0 or e_loc * (two_i_pad // 128) * (h_pad // 256) < 128) else 256
            dact_pad, dw2_pad = _fast_moe_bwd_stage(
                dy_pad, actq, sfact, oact, w2q, sfw2, ow2,
                e_loc, h_pad, i_pad, m_upper, num_m_tiles, tile_expert, tile_m_tile,
                expert_k256_range, k256_expert, active_m, bn_w2, mode, use_sr, use_4over6, nvfp4_bwd, ctx.rng_rows, ody=ody_arg,
            )
            del dy_pad
            dgu_pad = torch.empty((m_upper, two_i_pad), device=dev, dtype=torch.bfloat16)
            dprob_pad = torch.empty((m_upper,), device=dev, dtype=torch.float32) if has_prob else ef
            _tl_prob_soft_swiglu_bwd_k(i_dim, i_pad, has_prob, g_cap, u_cap)(
                dact_pad, gu_pad, prob_pad, active_m, row_valid, dgu_pad, dprob_pad
            )
            del dact_pad, gu_pad
            dx_pad, dw1_pad = _fast_moe_bwd_stage(
                dgu_pad, xq, sfx, ox, w1q, sfw1, ow1,
                e_loc, two_i_pad, h_pad, m_upper, num_m_tiles, tile_expert, tile_m_tile,
                expert_k256_range, k256_expert, active_m, bn_w1, mode, use_sr, use_4over6, nvfp4_bwd, ctx.rng_rows,
            )
            del dgu_pad
        if i_pad == i_dim and h_pad == h:
            dw1, dw2 = dw1_pad, dw2_pad
        else:
            dw1 = torch.empty((e_loc, two_i, h), device=dev, dtype=w_dtype)
            dw1[:, :i_dim, :].copy_(dw1_pad[:, :i_dim, :h])
            dw1[:, i_dim:, :].copy_(dw1_pad[:, i_pad : i_pad + i_dim, :h])
            dw2 = dw2_pad[:, :h, :i_dim].contiguous()
            del dw1_pad, dw2_pad
        if direct:
            dx_out = torch.empty((t_tok, h), device=dev, dtype=torch.bfloat16)
            need_dp = int(has_prob and ctx.needs_input_grad[4])
            dp_len = int(inv_row.numel())
            dprob_out = (
                (torch.zeros((dp_len,), device=dev, dtype=torch.float32) if dp_len > m_recv else torch.empty((dp_len,), device=dev, dtype=torch.float32))
                if need_dp
                else ef
            )
            _tl_moe_gather_bwd_k(h, h_pad, topk, need_dp)(dx_pad, dprob_pad, inv_row, dx_out, dprob_out)
            dsh = dy_out.to(sh_dtype) if (has_sh and ctx.needs_input_grad[14]) else None
            dpw_res = dpw.to(pw_dtype) if need_dpw else None
            dp_res = dprob_out if need_dp else None
        else:
            dx_out = torch.empty((m_recv, h), device=dev, dtype=torch.bfloat16)
            dprob_out = torch.empty((m_recv,), device=dev, dtype=torch.float32) if has_prob else ef
            _tl_moe_pack_pad_k(e_loc, h, h_pad, has_prob, 1)(dx_pad, dx_out, counts_i32, src_off, dst_off, dprob_pad, dprob_out)
            dp_res, dpw_res, dsh = (dprob_out if has_prob else None), None, None
        dx_res = dx_out if dx_out.dtype == x_dtype else dx_out.to(x_dtype)
        return (dx_res, dw1.to(w_dtype), dw2.to(w_dtype), None, dp_res, None, None, None, None, None, None, None, None, dpw_res, dsh, None)[:len(ctx.needs_input_grad)]


class FastTop2RouterFn(torch.autograd.Function):
    """Fused TileLang top-2 softmax router + optional auxiliary load-balance loss."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, need_aux: bool, aux_coeff: float):
        b, s, e = logits.shape
        log_c = logits.contiguous()
        w_out = torch.empty((b, s, 2), device=logits.device, dtype=torch.float32)
        idx_out = torch.empty((b, s, 2), device=logits.device, dtype=torch.int32)
        alpha = float(e * aux_coeff) / float(max(1, s) * 2)
        if need_aux:
            cnt_be = torch.zeros((b, e), device=logits.device, dtype=torch.int32)
            prob_be = torch.zeros((b, e), device=logits.device, dtype=torch.float32)
            _tl_tn_router_topk2_fwd_k(e, 1)(log_c, w_out, idx_out, cnt_be, prob_be)
            aux_loss = _tl_tn_router_aux_loss_k(b * e, alpha)(cnt_be.view(-1), prob_be.view(-1)).squeeze(0)
        else:
            cnt_be = _dummy_tensor(logits.device, torch.int32, (1, 1))
            _tl_tn_router_topk2_fwd_k(e, 0)(log_c, w_out, idx_out, cnt_be, _dummy_tensor(logits.device, torch.float32, (1, 1)))
            aux_loss = logits.new_zeros((), dtype=torch.float32)
        ctx.meta = (e, bool(need_aux), alpha)
        ctx.save_for_backward(log_c, w_out, idx_out, cnt_be)
        ctx.mark_non_differentiable(idx_out)
        return w_out, idx_out, aux_loss

    @staticmethod
    def backward(ctx, dw, _didx, daux):
        e, has_aux, alpha = ctx.meta
        log_c, w_out, idx_out, cnt_be = ctx.saved_tensors
        has_dw = int(dw is not None)
        has_da = int(has_aux and daux is not None)
        d3 = _dummy_tensor(log_c.device, torch.float32, (1, 1, 1))
        dw_c = dw.float().contiguous() if has_dw else d3
        w_c = w_out if has_dw else d3
        daux_c = daux.float().reshape(1).contiguous() if has_da else _dummy_f32(log_c.device)
        dlog = torch.empty_like(log_c)
        _tl_tn_router_topk2_bwd_k(e, has_dw, has_da, alpha)(log_c, w_c, idx_out, dw_c, cnt_be, daux_c, dlog)
        return dlog, None, None


class TopKRouter(nn.Module):
    """Sigmoid + noaux_tc bias-corrected top-k router (Inkling-2 & GLM-5) with optional modality stats."""

    def __init__(self, hidden_size: int, n_routed_experts: int, num_experts_per_tok: int, route_scale: float = 1.0):
        super().__init__()
        self.num_experts = int(n_routed_experts)
        self.top_k = int(num_experts_per_tok)
        self.hidden_dim = int(hidden_size)
        self.route_scale = float(route_scale)
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer("_step_expert_counts", torch.zeros(self.num_experts, dtype=torch.int64), persistent=False)
        self.register_buffer("_step_visual_expert_counts", torch.zeros(self.num_experts, dtype=torch.int64), persistent=False)

    def forward(
        self, hidden_states: torch.Tensor, visual_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
            router_logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight.to(torch.bfloat16)).float()
        else:
            router_logits = F.linear(hidden_states.reshape(-1, self.hidden_dim).float(), self.weight.float())
        scores = torch.sigmoid(router_logits)
        scores_for_choice = scores + self.e_score_correction_bias.float().unsqueeze(0)
        topk_indices = torch.topk(scores_for_choice, self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.route_scale).to(hidden_states.dtype)
        if self.training:
            with torch.no_grad():
                flat = topk_indices.reshape(-1)
                if visual_mask is None:
                    ones = self._step_expert_counts.new_ones(1).expand(flat.numel())
                    self._step_expert_counts.scatter_add_(0, flat, ones)
                else:
                    vm = visual_mask.reshape(-1, 1).expand(-1, self.top_k).reshape(-1).to(torch.bool)
                    vis_w = vm.to(torch.int64)
                    txt_w = 1 - vis_w
                    self._step_expert_counts.scatter_add_(0, flat, txt_w)
                    self._step_visual_expert_counts.scatter_add_(0, flat, vis_w)
        return router_logits, topk_weights, topk_indices


@torch.no_grad()
def update_router_biases(
    model: nn.Module, gamma: float = 1e-3, *, return_stats: bool = False
) -> dict[str, float] | None:
    """Apply zero-auxiliary-loss load-balancing bias update across all `TopKRouter` modules."""
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    by_e: dict[int, list[nn.Module]] = {}
    for mod in model.modules():
        if hasattr(mod, "_step_expert_counts") and hasattr(mod, "e_score_correction_bias"):
            by_e.setdefault(int(mod.num_experts), []).append(mod)
    max_ratios: list[float] = []
    min_ratios: list[float] = []
    dead_total = 0
    vis_max_ratios: list[float] = []
    for num_e, gates in by_e.items():
        stacked = torch.stack([g._step_expert_counts for g in gates], dim=0)
        if world > 1:
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        totals = stacked.sum(dim=-1, keepdim=True)
        mean = totals.float() / float(num_e)
        delta = torch.where(totals > 0, torch.sign(stacked.float() - mean), 0.0)
        if return_stats and bool((totals > 0).any()):
            sf = stacked.float()
            pos = (totals.squeeze(-1) > 0)
            ratios_max = (sf[pos].max(dim=-1).values / mean[pos].squeeze(-1).clamp_min(1.0)).mean().item()
            ratios_min = (sf[pos].min(dim=-1).values / mean[pos].squeeze(-1).clamp_min(1.0)).mean().item()
            max_ratios.append(float(ratios_max))
            min_ratios.append(float(ratios_min))
            dead_total += int((stacked[pos] == 0).sum().item())
        if return_stats and hasattr(gates[0], "_step_visual_expert_counts"):
            vis_stacked = torch.stack([g._step_visual_expert_counts for g in gates], dim=0)
            if world > 1:
                dist.all_reduce(vis_stacked, op=dist.ReduceOp.SUM)
            vis_totals = vis_stacked.sum(dim=-1)
            vpos = vis_totals > 0
            if bool(vpos.any()):
                vmean = (vis_totals[vpos].float() / float(num_e)).clamp_min(1.0)
                vis_max_ratios.append(float((vis_stacked[vpos].float().max(dim=-1).values / vmean).mean().item()))
        for idx, g in enumerate(gates):
            g.e_score_correction_bias.data.sub_(float(gamma) * delta[idx])
            g._step_expert_counts.zero_()
            if hasattr(g, "_step_visual_expert_counts"):
                g._step_visual_expert_counts.zero_()
    if not return_stats:
        return None
    stats: dict[str, float] = {}
    if max_ratios:
        stats["moe_max_mean"] = sum(max_ratios) / len(max_ratios)
        stats["moe_min_mean"] = sum(min_ratios) / len(min_ratios)
        stats["moe_dead"] = float(dead_total)
    if vis_max_ratios:
        stats["moe_vis_max_mean"] = sum(vis_max_ratios) / len(vis_max_ratios)
    return stats


@torch.no_grad()
def init_ep_moe_experts(model: nn.Module, std: float, seed: int) -> None:
    """Deterministic per-expert initialization matching global/EP8 layout."""
    cfg = model.config
    n_experts = int(getattr(cfg, "n_routed_experts", 0))
    ep_size = int(getattr(cfg, "ep_size", 1))
    ep_rank = int(getattr(cfg, "ep_rank", 0))
    if n_experts <= 0 or ep_size <= 0:
        return
    e_loc = n_experts // ep_size
    e_start = ep_rank * e_loc
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev)
    for l_idx, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not getattr(mlp, "_is_grouped_moe", False):
            continue
        for loc in range(e_loc):
            gen.manual_seed((int(seed) * 1000003 + l_idx * 1009 + (e_start + loc) * 97 + 17) & 0x7FFFFFFF)
            mlp.gate_up_proj.data[loc].normal_(0.0, float(std), generator=gen)
            mlp.down_proj.data[loc].normal_(0.0, float(std), generator=gen)


class SparseMoeBlock(nn.Module):
    """Unified block-scaled grouped MoE block supporting NVFP4/MXFP8/BF16, EP8, and sigmoid or softmax+aux routers."""

    _is_grouped_moe = True

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        intermediate_size: int,
        topk: int,
        *,
        shared_intermediate_size: int = 0,
        router_type: str = "sigmoid_bias",
        route_scale: float = 1.0,
        aux_coeff: float = 0.01,
        g_cap: float = 4.0,
        u_cap: float = 25.0,
        swiglu_fp32: bool = True,
        ep_size: int = 1,
        ep_rank: int = 0,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.intermediate_dim = int(intermediate_size)
        self.topk = int(topk)
        self.router_type = str(router_type)
        self.route_scale = float(route_scale)
        self.aux_coeff = float(aux_coeff)
        self.swiglu_fp32 = bool(swiglu_fp32)
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.register_buffer("logical_to_physical", None, persistent=False)
        if self.num_experts % self.ep_size != 0:
            raise ValueError(f"n_routed_experts={self.num_experts} not divisible by ep_size={self.ep_size}")
        self.num_local_experts = self.num_experts // self.ep_size
        self.g_cap = float(g_cap)
        self.u_cap = float(u_cap)
        if self.router_type == "sigmoid_bias":
            self.gate = TopKRouter(self.hidden_size, self.num_experts, self.topk, route_scale=self.route_scale)
            self.router = None
        elif self.router_type == "softmax_aux":
            self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
            self.gate = None
        else:
            raise ValueError(f"Unknown router_type={self.router_type!r}")
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * self.intermediate_dim, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_local_experts, self.hidden_size, self.intermediate_dim)
        )
        if self.ep_size > 1:
            self.gate_up_proj._is_ep_expert = True
            self.down_proj._is_ep_expert = True
        self.shared_expert = (
            SwiGLUMlp(
                self.hidden_size,
                int(shared_intermediate_size),
                swiglu_fp32=self.swiglu_fp32,
                use_gate_up_names=False,
            )
            if int(shared_intermediate_size) > 0
            else None
        )
        self.quant_mode = "bf16"
        self.use_sr = True
        self.use_4over6 = True
        self.nvfp4_bwd = False
        self.comm_quant = False
        self.use_rht_comm = True

    def _route(
        self,
        hidden_2d: torch.Tensor,
        b: int,
        s: int,
        aux_accum: list | None,
        input_validity: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.router_type == "sigmoid_bias":
            _, weights, indices = self.gate(hidden_2d, visual_mask=visual_mask)
            return weights, indices
        logits = F.linear(hidden_2d.float(), self.router.weight.float())
        need_aux = bool(aux_accum is not None and self.aux_coeff > 0 and torch.is_grad_enabled())
        if (
            (not need_aux or input_validity is None) and hidden_2d.is_cuda and self.topk == 2
            and self.num_experts <= 128 and logits.dtype == torch.float32
        ):
            weights, indices, aux_loss = FastTop2RouterFn.apply(
                logits.view(b, s, self.num_experts), need_aux, float(self.aux_coeff)
            )
            weights, indices = weights.view(hidden_2d.shape[0], 2), indices.view(hidden_2d.shape[0], 2)
            if need_aux:
                aux_accum.append(aux_loss)
            return weights, indices
        values, indices = torch.topk(logits, self.topk, dim=-1)
        weights = values.softmax(-1)
        if need_aux:
            probs_all = logits.softmax(-1).view(b, s, self.num_experts)
            counts_be = torch.zeros((b, self.num_experts), device=logits.device, dtype=torch.float32)
            if input_validity is None:
                valid_assignments = torch.ones((1, 1), device=logits.device, dtype=torch.float32).expand(b, s * self.topk)
                valid_tokens = float(max(1, s))
            else:
                valid_assignments = input_validity.unsqueeze(-1).expand(b, s, self.topk).reshape(b, s * self.topk).float()
                valid_tokens = input_validity.sum(dim=1).clamp_min(1)
                probs_all = probs_all * input_validity.unsqueeze(-1)
            counts_be.scatter_add_(
                1,
                indices.view(b, s * self.topk),
                valid_assignments,
            )
            weighted = (probs_all.sum(dim=1) * counts_be).sum(dim=-1) / valid_tokens
            aux_accum.append(weighted.sum() * (self.num_experts * self.aux_coeff / self.topk))
        return weights, indices

    def _run_bf16_experts_cpu(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor, shared_out: torch.Tensor | None
    ) -> torch.Tensor:
        out = torch.zeros_like(x_2d, dtype=torch.float32)
        for e in range(self.num_experts):
            tok, slot = torch.where(topk_indices == e)
            if tok.numel():
                gu = F.linear(x_2d[tok], self.gate_up_proj[e])
                g, u = gu.chunk(2, dim=-1)
                if self.g_cap > 0.0:
                    sg = self.g_cap * torch.tanh(g.float() / self.g_cap)
                    act = sg * torch.sigmoid(g.float())
                else:
                    act = F.silu(g.float()) if self.swiglu_fp32 else F.silu(g).float()
                if self.u_cap > 0.0:
                    act = act * (self.u_cap * torch.tanh(u.float() / self.u_cap))
                else:
                    act = act * u.float()
                if not self.swiglu_fp32:
                    act = act.to(x_2d.dtype).float()
                act = (act * topk_weights[tok, slot, None].float()).to(x_2d.dtype)
                out.index_add_(0, tok, F.linear(act, self.down_proj[e]).float())
        if shared_out is not None:
            out = out + shared_out.float()
        return out.to(x_2d.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        shared_out: torch.Tensor | None = None,
        aux_accum: list | None = None,
        *,
        input_validity: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape, dtype = hidden_states.shape, hidden_states.dtype
        b, s = orig_shape[0], orig_shape[1]
        x = hidden_states.reshape(-1, self.hidden_size)
        topk_weights, topk_indices = self._route(x, b, s, aux_accum, input_validity, visual_mask=visual_mask)
        if self.logical_to_physical is not None:
            topk_indices = self.logical_to_physical[topk_indices]
        k_top = topk_indices.shape[1]
        pre_scale = self.router_type == "softmax_aux"
        ep_active = self.ep_size > 1 and dist.is_available() and dist.is_initialized()
        group = dist.group.WORLD if ep_active else None

        if self.ep_size == 1 and x.is_cuda and x.dtype == torch.bfloat16 and self.gate_up_proj.dtype == torch.bfloat16:
            if shared_out is None and self.shared_expert is not None:
                shared_out = self.shared_expert(x)
            sh_2d = None if shared_out is None else shared_out.reshape(-1, self.hidden_size)
            flat_exp = topk_indices.reshape(-1)
            order = torch.argsort(flat_exp.to(torch.int32), stable=True).to(torch.int32)
            counts_i32 = _expert_counts(flat_exp, self.num_local_experts)
            flat_w = topk_weights.reshape(-1).float()
            out = _FastMoEGroupedFn.apply(
                x, self.gate_up_proj, self.down_proj, counts_i32,
                (flat_w if pre_scale else None),
                self.quant_mode, self.use_sr, self.use_4over6, self.nvfp4_bwd, self.g_cap, self.u_cap,
                order, k_top, (None if pre_scale else flat_w), sh_2d,
            )
            return out.to(dtype).reshape(orig_shape)

        if ep_active and x.is_cuda and x.dtype == torch.bfloat16 and self.gate_up_proj.dtype == torch.bfloat16:
            t_tok, dev = x.shape[0], x.device
            dst_r = torch.div(topk_indices, self.num_local_experts, rounding_mode="floor")
            loc_e = (topk_indices % self.num_local_experts).to(torch.int32)
            t_grid = torch.arange(t_tok, device=dev).unsqueeze(1).expand(t_tok, k_top)
            k_grid = torch.arange(k_top, device=dev).unsqueeze(0).expand(t_tok, k_top)
            r_hit = torch.zeros((self.ep_size, t_tok), device=dev, dtype=torch.bool)
            r_hit[dst_r, t_grid] = True
            # A peer receives one token row per participating rank and one slot
            # per selected expert. Exchange both counts in the same collective.
            # Overlap the header all-to-all with shared_expert and weight cast.
            send_counts = _expert_counts(topk_indices, self.num_experts).view(self.ep_size, -1)
            header = torch.cat((r_hit.sum(1, dtype=torch.int32)[:, None], send_counts), dim=1)
            received = torch.empty_like(header)
            header_req = dist.all_to_all_single(received, header, group=group, async_op=True)
            if shared_out is None and self.shared_expert is not None:
                shared_out = self.shared_expert(x)
            sh_2d = None if shared_out is None else shared_out.reshape(-1, self.hidden_size)
            topk_w_f = topk_weights.float()
            header_req.wait()
            cnt_loc = received[:, 1:].sum(0, dtype=torch.int32)
            sizes = torch.cat((header[:, 0], received[:, 0], cnt_loc.sum(dtype=torch.int64).view(1))).tolist()
            send_splits, recv_splits = sizes[:self.ep_size], sizes[self.ep_size:2 * self.ep_size]
            m_su = sum(send_splits)
            p_idx, tok_u = torch.nonzero_static(r_hit, size=m_su).unbind(1)
            tok_u_i32 = tok_u.to(torch.int32).contiguous()
            tp2u = torch.full((self.ep_size, t_tok), -1, device=dev, dtype=torch.int32)
            tp2u[p_idx, tok_u] = torch.arange(m_su, device=dev, dtype=torch.int32)
            inv_home = tp2u.t().contiguous()
            u_slot = tp2u[dst_r, t_grid].long()
            exp_s = torch.full((m_su, k_top), -1, device=dev, dtype=torch.int32)
            exp_s[u_slot, k_grid] = loc_e
            w_s = x.new_zeros((m_su, k_top), dtype=torch.float32).index_put((u_slot, k_grid), topk_w_f)
            x_su = _MoeHomeGatherFn.apply(x, tok_u_i32, inv_home, self.ep_size)
            x_r, w_r, exp_r = _EPDispatchA2A.apply(
                x_su, send_splits, recv_splits, group, self.ep_size, self.comm_quant, self.use_rht_comm, self.hidden_size, w_s, exp_s
            )
            eflat = exp_r.reshape(-1)
            act_ord = torch.nonzero_static(eflat >= 0, size=sizes[-1]).flatten().to(torch.int32)
            act_exp = eflat.index_select(0, act_ord.long())
            ord_loc = act_ord.index_select(0, torch.argsort(act_exp, stable=True))
            w_flat = w_r.reshape(-1)
            y_r = _FastMoEGroupedFn.apply(
                x_r, self.gate_up_proj, self.down_proj, cnt_loc,
                (w_flat if pre_scale else None),
                self.quant_mode, self.use_sr, self.use_4over6, self.nvfp4_bwd, self.g_cap, self.u_cap,
                ord_loc, k_top, (None if pre_scale else w_flat), None, t_tok * k_top,
            )
            y_su = _EPCombineA2A.apply(
                y_r, recv_splits, send_splits, group, self.ep_size, self.comm_quant, self.use_rht_comm, self.hidden_size
            )
            return _MoeHomeCombineFn.apply(y_su, tok_u_i32, inv_home, sh_2d, self.ep_size, t_tok).to(dtype).reshape(orig_shape)

        if self.ep_size > 1:
            raise RuntimeError("CPU / non-BF16 fallback does not support ep_size > 1")
        if shared_out is None and self.shared_expert is not None:
            shared_out = self.shared_expert(x)
        sh_2d = None if shared_out is None else shared_out.reshape(-1, self.hidden_size)
        return self._run_bf16_experts_cpu(x, topk_weights, topk_indices, sh_2d).to(dtype).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Higher-Order Attention Helpers (GQA-Native, Zero repeat_interleave) & Cache
# ---------------------------------------------------------------------------


def causal_pairs(n: int, window: int) -> int:
    w = min(n, window)
    return w * (2 * n - w + 1) // 2


def causal_triples(n: int, short_window: int, long_window: int) -> int:
    lw, sw = min(n, long_window), min(n, short_window)
    full = max(0, n - lw + 1) * lw * min(sw, lw)
    prefix = sum(min(pos + 1, lw) * min(pos + 1, sw) for pos in range(min(n, lw - 1)))
    return full + prefix


def _higher_attn_flags(variant: str, scope: str, is_local: bool) -> tuple[bool, bool]:
    loc_match = (scope == "all") or (scope == "local" and is_local) or (scope == "global" and not is_local)
    use_simp = (variant == "hybrid_higher" and not is_local) or (variant == "simplicial" and loc_match)
    use_tri = (variant == "hybrid_higher" and is_local) or (variant == "triadic" and loc_match)
    return use_simp, use_tri


def init_triadic_branches(
    module: nn.Module, hidden_size: int, num_heads: int, num_kv_heads: int, feature_dim: int
) -> None:
    e = int(feature_dim)
    if e not in SUPPORTED_FEATURE_DIMS:
        raise ValueError(f"triadic feature_dim={e} not in {SUPPORTED_FEATURE_DIMS}")
    module.triadic_e = e
    module.triadic_q2 = nn.Linear(int(hidden_size), int(num_heads) * e, bias=False) if e > 1 else None
    module.triadic_k2 = nn.Linear(int(hidden_size), int(num_kv_heads) * e, bias=False) if e > 1 else None
    module.triadic_decay = nn.Linear(int(hidden_size), int(num_kv_heads) * e, bias=False)
    module.triadic_beta = nn.Linear(int(hidden_size), int(num_kv_heads), bias=False)
    module.triadic_A_log = nn.Parameter(torch.zeros(int(num_kv_heads), e, dtype=torch.float32))
    module.triadic_dt_bias = nn.Parameter(torch.full((int(num_kv_heads), e), -2.0, dtype=torch.float32))


def forward_triadic_branch(
    module: nn.Module,
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
    doc_id: torch.Tensor | None = None,
    *,
    preprojected: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """GQA-native Triadic-GDN reduction without `repeat_interleave`."""
    b, s, hq, _ = q.shape
    hk = k.shape[2]
    e, dtype = int(module.triadic_e), q.dtype
    if preprojected is not None:
        q2_raw, k2_raw, decay_raw, beta_raw = preprojected
    else:
        q2_raw = module.triadic_q2(hidden) if e > 1 else None
        k2_raw = module.triadic_k2(hidden) if e > 1 else None
        decay_raw = module.triadic_decay(hidden)
        beta_raw = module.triadic_beta(hidden)
    if e == 1:
        k2 = torch.ones((b, s, hk, 1), device=q.device, dtype=torch.float32)
        q2 = torch.ones((b, s, hq, 1), device=q.device, dtype=torch.float32)
    else:
        k2 = F.normalize(F.softplus(k2_raw.float().view(b, s, hk, e)), dim=-1, eps=1e-6)
        q2 = F.normalize(F.softplus(q2_raw.float().view(b, s, hq, e)), dim=-1, eps=1e-6)
    g = -module.triadic_A_log.exp() * F.softplus(
        decay_raw.float().view(b, s, hk, e) + module.triadic_dt_bias
    )
    beta = beta_raw.float().sigmoid()
    if q.is_cuda and dtype in (torch.bfloat16, torch.float32) and q.shape[-1] in (64, 128):
        q_n = tl_l2_normalize(q, eps=1e-6)
        k_n = tl_l2_normalize(k, eps=1e-6)
    else:
        q_n = F.normalize(q.float(), dim=-1, eps=1e-6).to(dtype).contiguous()
        k_n = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype).contiguous()
    if q.is_cuda:
        return triadic_gdn_attention(
            q_n, k_n, v.contiguous(), k2.contiguous(), q2.contiguous(), g.contiguous(), beta.contiguous(),
            backend="tilelang", scale=float(scaling), doc_id=doc_id,
        )
    return triadic_gdn_reference(
        q_n.float(), k_n.float(), v.float(), k2, q2, g, beta, scale=float(scaling), doc_id=doc_id
    ).to(dtype)


def forward_simplicial_branch(
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    short_kv_proj: nn.Linear,
    hk: int,
    d: int,
    short_window: int,
    long_window: int,
    scaling: float,
    simplicial_kernel: str,
    doc_id: torch.Tensor | None = None,
) -> torch.Tensor:
    b, s = q.shape[:2]
    dtype = q.dtype
    sk1, sv1 = short_kv_proj(hidden).chunk(2, dim=-1)
    k1 = (1.0 + sk1).view(b, s, hk, d).to(dtype).contiguous()
    v1 = (1.0 + sv1).view(b, s, hk, d).to(dtype).contiguous()
    if not q.is_cuda:
        from archlab.architectures.tilelang_attention import reference_simplicial

        return reference_simplicial(
            q.float(), k1.float(), k.float(), v1.float(), v.float(),
            min(short_window, long_window), long_window, scale=float(scaling), doc_id=doc_id,
        ).to(dtype)
    if torch.compiler.is_compiling():
        return compiled_tilelang_attention(
            q.contiguous(), k.contiguous(), v.contiguous(),
            scaling=float(scaling), long_window=int(long_window), short=(k1, v1),
            short_window=min(int(short_window), int(long_window)),
            simplicial_kernel=simplicial_kernel, doc_id=doc_id,
        ).to(dtype)
    return tilelang_attention(
        q.contiguous(), k.contiguous(), v.contiguous(),
        scaling=float(scaling), long_window=int(long_window), short=(k1, v1),
        short_window=min(int(short_window), int(long_window)),
        simplicial_kernel=simplicial_kernel, shared_gradient_dtype=torch.float32, doc_id=doc_id,
    ).to(dtype)


class HybridLoopKVCache:
    """Zero-allocation inference KV + recurrent state cache supporting looped multi-pass keys."""

    def __init__(self, num_keys: int):
        self.num_keys = int(num_keys)
        self.kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.recurrent: dict[tuple[int, int], torch.Tensor] = {}

    def step_kv(self, key: tuple[int, int], k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if key in self.kv:
            k_old, v_old = self.kv[key]
            k_cat = torch.cat((k_old, k_new), dim=1)
            v_cat = torch.cat((v_old, v_new), dim=1)
        else:
            k_cat, v_cat = k_new, v_new
        self.kv[key] = (k_cat.detach(), v_cat.detach())
        return k_cat, v_cat


__all__ = [
    "BlockAttentionResidual",
    "CrossPassLoopLayer",
    "DynamicShortConvolution",
    "EDCParameters",
    "FastTop2RouterFn",
    "GatedInputInjection",
    "GlmLoopResidualGate",
    "HybridLoopKVCache",
    "L2Clip",
    "LoomMatrixStream",
    "LoomMatrixVisit",
    "LoopGate",
    "LoopVisitHistory",
    "LoopWeave",
    "ManifoldHyperConnection",
    "MultiLatentProjection",
    "NormedEmbedding",
    "PooledSparseIndexer",
    "RMSNorm",
    "RMSTokenGate",
    "Rank64Controller",
    "RelativeLogits",
    "RotaryEmbedding",
    "ScaledL2Clip",
    "ShortConvolution",
    "SparseMoeBlock",
    "SwiGLUMlp",
    "TopKRouter",
    "UnweightedRMSNorm",
    "VisitGains",
    "_fast_gqa_fwd_op",
    "_FastGQAAttention",
    "_higher_attn_flags",
    "apply_rope_qk",
    "apply_rotary_half",
    "apply_visit_gain",
    "build_loom_matrix_stream",
    "causal_pairs",
    "causal_triples",
    "current_optim_step_version",
    "forward_simplicial_branch",
    "forward_triadic_branch",
    "init_ep_moe_experts",
    "init_triadic_branches",
    "reference_normal",
    "set_comm_seed",
    "step_weight_cache",
    "tl_gqa_qkv_split_rope",
    "tl_sigmoid_mul",
    "tl_weighted_qk_norm_rope",
    "update_router_biases",
]
