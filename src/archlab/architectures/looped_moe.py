"""LoopedSparseMoe (tied recursive bank MoE w/ LoomMatrixStream & LoopWeave EDC) and UntiedMoe."""

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from archlab.architectures.components import (
    GatedInputInjection,
    LoomMatrixStream,
    LoomMatrixVisit,
    LoopWeave,
    RMSNorm,
    RMSTokenGate,
    RotaryEmbedding,
    SparseMoeBlock,
    SwiGLUMlp,
    VisitGains,
    _fast_gqa_fwd_op,
    _FastGQAAttention,
    _higher_attn_flags,
    apply_rope_qk,
    apply_rotary_half,
    apply_visit_gain,
    build_loom_matrix_stream,
    causal_pairs,
    causal_triples,
    current_optim_step_version,
    forward_simplicial_branch,
    forward_triadic_branch,
    init_ep_moe_experts,
    init_triadic_branches,
    reference_normal,
    tl_gqa_qkv_split_rope,
    tl_weighted_qk_norm_rope,
)
from archlab.architectures.tilelang_attention import tilelang_attention
from archlab.architectures.tilelang_delta import tilelang_kda_attention
from archlab.architectures.tilelang_ops import tl_scaled_add

if TYPE_CHECKING:
    from archlab.architectures.read_calibrated import ReadCalibratedKDA

READ_CALIBRATED_VARIANTS = {
    "kda-rc": (),
    "kda-rc-simplicial": ("simplicial",),
    "kda-rc-triadic": ("triadic",),
    "kda-rc-direct128": ("direct128",),
    "kda-rc-simplicial-triadic": ("simplicial", "triadic"),
}

# ---------------------------------------------------------------------------
# LoopedSparseMoe (presets 111-a/b, 222-a/b, 333-a/b)
# ---------------------------------------------------------------------------


def looped_moe_layout(options: dict) -> dict:
    """Compute physical/logical block mapping for `LoopedSparseMoe` presets."""
    independent = options["reading"] in {"hybrid", "full"}
    groups, visits = int(options["middle_groups"]), int(options["middle_visits"])
    per_group = visits if independent else 1
    middle = groups * per_group
    prelude = ["first", *(f"first_{i}" for i in range(1, int(options["prelude_layers"])))]
    moe_prelude = int(options.get("prelude_moe_layers", 0))
    dense_prelude = prelude[: len(prelude) - moe_prelude]
    coda = [*(f"tail_{i}" for i in range(int(options["coda_layers"]) - 1)), "tail"]
    bank_names = ["first", "tail", *prelude[1:], *coda[:-1], *(f"middle_{i}" for i in range(middle))]
    bank_idx = {name: i for i, name in enumerate(bank_names)}
    return {
        "physical_blocks": len(bank_names),
        "logical_blocks": len(prelude) + groups * visits + len(coda),
        "middle_banks": middle,
        "bank_names": bank_names,
        "prelude_indices": [bank_idx[n] for n in prelude],
        "dense_prelude_indices": [bank_idx[n] for n in dense_prelude],
        "coda_indices": [bank_idx[n] for n in coda],
        "middle_offset": len(prelude) + len(coda),
        "group_banks": [[g * per_group + i for i in range(per_group)] for g in range(groups)],
    }


class LoopedSparseMoeConfig:
    """Configuration for looped sparse shared-memory MoE (`111/222/333-a/b`)."""

    PRESETS = {
        "111-a": dict(prelude_layers=1, prelude_moe_layers=0, middle_groups=1, coda_layers=1, reading="hybrid", middle_experts=14, middle_expert_dim=640),
        "111-b": dict(prelude_layers=1, prelude_moe_layers=0, middle_groups=1, coda_layers=1, reading="local", middle_experts=67, middle_expert_dim=624),
        "222-a": dict(prelude_layers=2, prelude_moe_layers=1, middle_groups=2, coda_layers=2, reading="hybrid", middle_experts=14, middle_expert_dim=640),
        "222-b": dict(prelude_layers=2, prelude_moe_layers=1, middle_groups=2, coda_layers=2, reading="local", middle_experts=67, middle_expert_dim=624),
        "333-a": dict(prelude_layers=3, prelude_moe_layers=2, middle_groups=3, coda_layers=3, reading="hybrid", middle_experts=14, middle_expert_dim=640),
        "333-b": dict(prelude_layers=3, prelude_moe_layers=2, middle_groups=3, coda_layers=3, reading="local", middle_experts=67, middle_expert_dim=624),
    }

    def __init__(self, preset: str = "222-b", **overrides):
        if preset not in self.PRESETS:
            raise ValueError(f"unknown looped_moe preset: {preset}")
        base = dict(self.PRESETS[preset])
        base.update(
            preset=preset,
            hidden_size=768,
            ffn_hidden_size=2048,
            num_attention_heads=12,
            num_query_groups=4,
            kv_channels=64,
            vocab_size=50257,
            padded_vocab_size=50304,
            rotary_base=1_000_000.0,
            layernorm_epsilon=1e-6,
            init_method_std=0.02,
            max_position_embeddings=4096,
            middle_visits=4,
            shared_expert_dim=1280,
            tail_experts=14,
            tail_expert_dim=640,
            local_window=128,
            moe_router_topk=2,
            moe_aux_loss_coeff=0.01,
            eot_token_id=50256,
            swiglu_intermediate="fp32",
            reset_doc_on_eot=True,
            loop_weave="none",
            visit_gains=False,
            visit_gain_mode="per_visit",
            visit_gain_gate="none",
            visit_gain_initial_scale=1.0,
            middle_branch_scale=1.0,
            reference_numerics=False,
            input_injection="none",
            matrix_stream="none",
            matrix_slots=24,
            matrix_port_width=128,
            matrix_visits="all",
            attn_variant="normal",
            attn_scope="global",
            short_window=4,
            simplicial_kernel="key_owned",
            triadic_feature_dim=4,
            loop_simp_mode="shared",
            rc_first_history_window=4096,
            rc_repeat_history_window=64,
            tie_word_embeddings=True,
            use_cache=False,
        )
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        if base["attn_variant"] in READ_CALIBRATED_VARIANTS and (
            preset != "111-b" or base["reading"] != "local" or base["matrix_stream"] != "none"
        ):
            raise ValueError("Read-Calibrated KDA requires the 111-b local-read layout without MatrixStream")
        for k, v in base.items():
            setattr(self, k, v)
        self.head_dim = int(self.kv_channels)
        self.num_key_value_heads = int(self.num_query_groups)
        self.num_hidden_layers = int(looped_moe_layout(base)["physical_blocks"])


class LoopedSparseMoeAttention(nn.Module):
    """Fused QKV+RoPE GQA attention with optional LoomMatrixStream & GQA-native simplicial/triadic."""

    def __init__(self, config: LoopedSparseMoeConfig, *, can_global: bool = True, can_local: bool = False):
        super().__init__()
        self.heads = int(config.num_attention_heads)
        self.groups = int(config.num_query_groups)
        self.dim = int(config.kv_channels)
        h = int(config.hidden_size)
        rc_variant = config.attn_variant in READ_CALIBRATED_VARIANTS
        self.rc_branches = READ_CALIBRATED_VARIANTS.get(config.attn_variant, ()) if can_local else ()
        self.rc_kda = None
        if rc_variant and can_local:
            from archlab.architectures.read_calibrated import ReadCalibratedKDA

            self.rc_kda = ReadCalibratedKDA(
                h,
                first_history_window=config.rc_first_history_window,
                repeat_history_window=config.rc_repeat_history_window,
                eps=config.layernorm_epsilon,
            )
            if not self.rc_branches:
                return
            self.rc_gains = nn.ParameterDict({name: nn.Parameter(torch.zeros(())) for name in self.rc_branches})
            self.rc_simplicial_window = int(config.local_window)
        self.direct128 = "direct128" in self.rc_branches
        address_dim = self.dim * (2 if self.direct128 else 1)
        self.qkv = nn.Linear(h, (self.heads + self.groups) * address_dim + self.groups * self.dim, bias=False)
        if self.direct128:
            self.triadic_decay = nn.Linear(h, 2 * self.groups, bias=False)
            self.triadic_beta = nn.Linear(h, self.groups, bias=False)
            self.triadic_A_log = nn.Parameter(torch.zeros(self.groups, 2))
            self.triadic_dt_bias = nn.Parameter(torch.full((self.groups, 2), -2.0))
        self.proj = nn.Linear(self.heads * self.dim, h, bias=False)
        self.variant = "normal" if rc_variant else str(config.attn_variant)
        self.scope = str(config.attn_scope)
        self.short_window = int(config.short_window)
        self.simplicial_kernel = str(config.simplicial_kernel)
        self.loop_simp_mode = str(config.loop_simp_mode)
        self.scale = self.dim**-0.5
        gs, gt = _higher_attn_flags(self.variant, self.scope, False)
        ls, lt = _higher_attn_flags(self.variant, self.scope, True)
        want_simp = "simplicial" in self.rc_branches or (can_global and gs) or (can_local and ls)
        want_tri = "triadic" in self.rc_branches or (can_global and gt) or (can_local and lt)
        if want_simp:
            if can_local and self.loop_simp_mode == "per_visit" and int(config.middle_visits) > 1:
                self.short_kv_proj_visits = nn.ModuleList(
                    [nn.Linear(h, 2 * self.groups * self.dim, bias=False) for _ in range(int(config.middle_visits))]
                )
            else:
                self.short_kv_proj = nn.Linear(h, 2 * self.groups * self.dim, bias=False)
        if want_tri and (not want_simp or self.rc_kda is not None):
            init_triadic_branches(self, h, self.heads, self.groups, int(config.triadic_feature_dim))

    def forward(
        self,
        seen: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        window: int | None = None,
        loom: LoomMatrixVisit | None = None,
        visit_idx: int = 0,
    ) -> torch.Tensor:
        b, s, _ = seen.shape
        dtype = seen.dtype
        read_calibrated = self.rc_kda(seen, doc_id, visit_idx=visit_idx) if self.rc_kda is not None else None
        if read_calibrated is not None and not self.rc_branches:
            return read_calibrated
        if self.direct128:
            q, k, v = self.qkv(seen).split(
                (2 * self.heads * self.dim, 2 * self.groups * self.dim, self.groups * self.dim), dim=-1,
            )
            q = q.reshape(b, s, 2 * self.heads, self.dim)
            k = k.reshape(b, s, 2 * self.groups, self.dim)
            v = v.reshape(b, s, self.groups, self.dim)
            q, k = apply_rope_qk(q, k, cos, sin)
            q = F.normalize(q.reshape(b, s, self.heads, 2 * self.dim).float(), dim=-1).to(dtype)
            k = F.normalize(k.reshape(b, s, self.groups, 2 * self.dim).float(), dim=-1).to(dtype)
            decay = -self.triadic_A_log.float().exp() * F.softplus(
                self.triadic_decay(seen).float().reshape(b, s, self.groups, 2) + self.triadic_dt_bias.float()
            )
            beta = self.triadic_beta(seen).float().sigmoid()
            # The KDA kernel requires equal key and value widths. The extra
            # value channels stay zero and are discarded before projection.
            branch = tilelang_kda_attention(
                q, k, F.pad(v, (0, self.dim)), decay.repeat_interleave(self.dim, dim=-1),
                beta, scale=self.scale, doc_id=doc_id, normalize_qk=False,
            )[..., :self.dim]
            return read_calibrated + self.proj(tl_scaled_add(
                None, branch.contiguous(), self.rc_gains["direct128"].tanh(),
            ).reshape(b, s, -1))
        if (
            loom is None
            and seen.is_cuda
            and dtype == torch.bfloat16
            and cos.dtype == torch.bfloat16
            and sin.dtype == torch.bfloat16
            and self.dim in (64, 128)
            and seen.numel() > 0
        ):
            q, k, v = tl_gqa_qkv_split_rope(
                self.qkv(seen), cos, sin, num_heads=self.heads, num_kv_heads=self.groups, head_dim=self.dim
            )
        else:
            proj = self.qkv(seen).reshape(b, s, self.groups, self.heads // self.groups + 2, self.dim)
            q = proj[..., : self.heads // self.groups, :].reshape(b, s, self.heads, self.dim)
            k, v = proj[..., -2, :], proj[..., -1, :]
            if loom is not None:
                q, k, v = loom.project(q, k, v)
            q, k = apply_rope_qk(q, k, cos, sin)
            v = v.contiguous()
        if read_calibrated is not None:
            higher_order = None
            for kind in self.rc_branches:
                if kind == "simplicial":
                    branch = forward_simplicial_branch(
                        seen, q, k, v, self.short_kv_proj, self.groups, self.dim, self.short_window,
                        min(s, self.rc_simplicial_window), self.scale, self.simplicial_kernel, doc_id=doc_id,
                    )
                else:
                    branch = forward_triadic_branch(self, seen, q, k, v, self.scale, doc_id=doc_id)
                higher_order = tl_scaled_add(higher_order, branch.to(dtype), self.rc_gains[kind].tanh())
            return read_calibrated + self.proj(higher_order.reshape(b, s, -1))
        is_local = window is not None
        long_w = int(window) if is_local else s
        use_simp, use_tri = _higher_attn_flags(self.variant, self.scope, is_local)
        if use_simp:
            sk_proj = self.short_kv_proj_visits[visit_idx] if hasattr(self, "short_kv_proj_visits") else self.short_kv_proj
            read = forward_simplicial_branch(
                seen, q, k, v, sk_proj, self.groups, self.dim, self.short_window, long_w, self.scale, self.simplicial_kernel, doc_id=doc_id
            ).to(dtype)
        elif use_tri:
            read = forward_triadic_branch(self, seen, q, k, v, self.scale, doc_id=doc_id).to(dtype)
        elif q.is_cuda and dtype == torch.bfloat16 and s >= 128 and s % 64 == 0:
            read = _FastGQAAttention.apply(q, k, v, 0 if window is None else long_w, self.scale, doc_id)
        elif q.is_cuda and dtype == torch.bfloat16:
            read = tilelang_attention(q, k, v, scaling=self.scale, long_window=long_w, doc_id=doc_id).to(dtype)
        else:
            read = reference_normal(q.float(), k.float(), v.float(), long_w, self.scale, doc_id=doc_id).to(dtype)
        read_flat = read.reshape(b, s, -1)
        if loom is not None:
            read_flat = loom.output(read_flat)
        return self.proj(read_flat)


class LoopedSparseMoeBlock(nn.Module):
    """Single transformer bank block for `LoopedSparseMoeTextModel`."""

    def __init__(
        self,
        config: LoopedSparseMoeConfig,
        count: int | None = None,
        width: int | None = None,
        *,
        can_global: bool = True,
        can_local: bool = False,
    ):
        super().__init__()
        h, eps = int(config.hidden_size), float(config.layernorm_epsilon)
        self.input_norm = RMSNorm(h, eps)
        self.self_attn = LoopedSparseMoeAttention(config, can_global=can_global, can_local=can_local)
        self.ffn_norm = RMSNorm(h, eps)
        self.reference_numerics = config.reference_numerics
        swiglu_fp32 = str(config.swiglu_intermediate) == "fp32"
        if count is None:
            self.mlp = SwiGLUMlp(h, int(config.ffn_hidden_size), swiglu_fp32=swiglu_fp32, use_gate_up_names=False)
        else:
            self.mlp = SparseMoeBlock(
                h,
                int(count),
                int(width),
                int(config.moe_router_topk),
                shared_intermediate_size=int(config.shared_expert_dim),
                router_type="softmax_aux",
                aux_coeff=float(config.moe_aux_loss_coeff),
                g_cap=(-2.0 if swiglu_fp32 else -1.0),
                u_cap=-1.0,
                swiglu_fp32=swiglu_fp32,
            )

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        window: int | None = None,
        gains=None,
        inject=None,
        matrix=None,
        visit_idx: int = 0,
        aux_accum=None,
        input_validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gating = gains[2] if (gains is not None and len(gains) > 2) else None
        gate = RMSTokenGate.apply(hidden, gating[0], gating[2]) if gating is not None else None
        loom = LoomMatrixVisit(matrix[0], matrix[1], hidden) if matrix is not None else None
        seen = hidden if inject is None else tl_scaled_add(hidden, inject[0], inject[1])
        branch = self.self_attn(
            self.input_norm(seen).to(seen.dtype), cos, sin, doc_id=doc_id, window=window, loom=loom, visit_idx=visit_idx
        )
        attended = hidden + branch
        if gains is not None:
            attended = apply_visit_gain(hidden, attended, gains[0], gate, reference_numerics=self.reference_numerics)
        ffn_in = attended if inject is None else tl_scaled_add(attended, inject[0], inject[2])
        ffn_normed = self.ffn_norm(ffn_in).to(ffn_in.dtype)
        mlp_out = (
            self.mlp(ffn_normed, aux_accum=aux_accum, input_validity=input_validity)
            if isinstance(self.mlp, SparseMoeBlock)
            else self.mlp(ffn_normed)
        )
        updated = attended + mlp_out
        if gains is not None:
            gate = RMSTokenGate.apply(attended, gating[1], gating[2]) if gating is not None else None
            updated = apply_visit_gain(attended, updated, gains[1], gate, reference_numerics=self.reference_numerics)
        return updated


class LoopedSparseMoeTextModel(nn.Module):
    """Looped sparse shared-memory transformer backbone with LoomMatrixStream, LoopWeave, VisitGains & InputInjection."""

    def __init__(self, config: LoopedSparseMoeConfig):
        super().__init__()
        self.config = config
        self.options = {
            "prelude_layers": int(config.prelude_layers),
            "prelude_moe_layers": int(config.prelude_moe_layers),
            "coda_layers": int(config.coda_layers),
            "middle_groups": int(config.middle_groups),
            "middle_visits": int(config.middle_visits),
            "reading": str(config.reading),
            "matrix_visits": str(config.matrix_visits),
        }
        shape = looped_moe_layout(self.options)
        self.shape = shape
        h, v = int(config.hidden_size), int(config.padded_vocab_size)
        self.embed_tokens = nn.Embedding(v, h)
        self.rotary = RotaryEmbedding(config.kv_channels, config.rotary_base)
        dense_set, off = set(shape["dense_prelude_indices"]), shape["middle_offset"]
        boundary = [
            LoopedSparseMoeBlock(
                config,
                None if i in dense_set else config.tail_experts,
                None if i in dense_set else config.tail_expert_dim,
                can_global=True,
                can_local=False,
            )
            for i in range(off)
        ]
        visits, independent = int(config.middle_visits), (config.reading in {"hybrid", "full"})
        middle = []
        for mi in range(shape["middle_banks"]):
            can_g = (not independent) or (config.reading == "full") or (mi % visits == 0)
            can_l = (not independent) or (config.reading == "hybrid" and (mi % visits != 0))
            middle.append(LoopedSparseMoeBlock(config, config.middle_experts, config.middle_expert_dim, can_global=can_g, can_local=can_l))
        self.layers = nn.ModuleList([*boundary, *middle])
        self._tail_bank_indices = list(shape["coda_indices"])
        self.visit_gains = self.input_injection = self.matrix_stream = self.loopweave = None
        self.register_buffer("middle_branch_pair", None, persistent=False)
        groups = int(config.middle_groups)
        if config.visit_gains:
            self.visit_gains = VisitGains(
                groups, visits, h, mode=str(config.visit_gain_mode), gate=str(config.visit_gain_gate),
                initial_scale=float(config.visit_gain_initial_scale), eps=float(config.layernorm_epsilon),
            )
        elif float(config.middle_branch_scale) != 1.0:
            s = float(config.middle_branch_scale)
            self.middle_branch_pair = torch.tensor([1.0 - s, s], dtype=torch.float32)
        if config.input_injection == "gated_fast":
            self.input_injection = GatedInputInjection(groups, visits, h, eps=float(config.layernorm_epsilon))
        if config.matrix_stream == "stack":
            later = (
                set()
                if (config.matrix_visits == "all" or config.reading not in {"hybrid", "full"})
                else {off + b for b in range(shape["middle_banks"]) if b % visits}
            )
            active = None if not later else (set(range(len(self.layers))) - later)
            self.matrix_stream, self.matrix_shape = build_loom_matrix_stream(
                int(config.num_attention_heads), int(config.num_query_groups), int(config.kv_channels), h,
                len(self.layers), int(config.matrix_slots), int(config.matrix_port_width),
                no_read={0}, no_write={1}, active=active,
            )
        if config.loop_weave == "edc":
            if config.reading != "local" or visits != 4 or config.input_injection != "none":
                raise ValueError("LoopWeave EDC requires reading='local', middle_visits=4, input_injection='none'")
            self.loopweave = LoopWeave(h, middle_groups=groups, reference_numerics=config.reference_numerics)
        self.norm = RMSNorm(h, config.layernorm_epsilon)
        self._aux_loss_sum = None

    def _visit_gains(self, group: int, visit: int):
        if self.visit_gains is None:
            return (self.middle_branch_pair, self.middle_branch_pair) if self.middle_branch_pair is not None else None
        return self.visit_gains.for_visit(group, visit)

    def _doc_and_pos(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        doc_id: torch.Tensor | None,
    ):
        b, s = input_ids.shape
        dev = input_ids.device
        if doc_id is not None:
            if cu_seqlens is not None or position_ids is None:
                raise ValueError("doc_id requires position_ids and is mutually exclusive with cu_seqlens")
            if doc_id.shape != input_ids.shape or position_ids.shape != input_ids.shape:
                raise ValueError("doc_id and position_ids must match input_ids shape")
            return doc_id, position_ids
        if cu_seqlens is not None:
            idx = torch.arange(b * s, device=dev)
            doc = torch.bucketize(idx, cu_seqlens[1:].to(dev), right=True)
            pos = (idx - cu_seqlens.long()[doc]).reshape(b, s) if position_ids is None else position_ids
            return doc.reshape(b, s).to(torch.int32), pos
        if self.config.reset_doc_on_eot:
            seg = input_ids.eq(int(self.config.eot_token_id))
            seg[:, 0] = True
            doc_id = seg.cumsum(dim=1, dtype=torch.int32)
            if position_ids is None:
                pidx = torch.arange(s, device=dev, dtype=torch.int64)[None, :].expand(b, s)
                position_ids = pidx - torch.where(seg, pidx, torch.zeros_like(pidx)).cummax(dim=1).values
            return doc_id, position_ids
        pos = torch.arange(s, device=dev, dtype=torch.int64)[None, :].expand(b, s) if position_ids is None else position_ids
        return None, pos

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        loopweave_step: int | None = None,
        *,
        doc_id: torch.Tensor | None = None,
        input_validity: torch.Tensor | None = None,
    ):
        if input_validity is not None and (input_validity.shape != input_ids.shape or input_validity.dtype != torch.bool):
            raise ValueError("input_validity must be boolean and match input_ids shape")
        hidden = self.embed_tokens(input_ids)
        doc_id, pos_ids = self._doc_and_pos(input_ids, cu_seqlens, position_ids, doc_id)
        t = pos_ids.to(torch.float32)
        freqs = t.unsqueeze(-1) * self.rotary.inv_freq.to(input_ids.device)[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(hidden.dtype).unsqueeze(2), emb.sin().to(hidden.dtype).unsqueeze(2)
        stream = LoomMatrixStream(self.matrix_stream, self.matrix_shape, self.config.layernorm_epsilon) if self.matrix_stream is not None else None
        matrix = (lambda b_idx: {"matrix": (stream, f"block{b_idx}")}) if stream is not None else (lambda b_idx: {})
        aux_accum: list[torch.Tensor] = []
        block_args = dict(doc_id=doc_id, aux_accum=aux_accum, input_validity=input_validity)
        for idx in self.shape["prelude_indices"]:
            hidden = self.layers[idx](hidden, cos, sin, **block_args, **matrix(idx))
        mode, visits = self.config.reading, int(self.config.middle_visits)
        independent = mode in {"hybrid", "full"}
        first_only = self.config.matrix_visits == "first"
        lw_step = max(1, current_optim_step_version()) if loopweave_step is None else int(loopweave_step)
        for group in range(int(self.config.middle_groups)):
            source, history = hidden, None
            if self.loopweave is not None:
                bank = self.layers[self.shape["middle_offset"] + group]
                fc1_w = getattr(bank.mlp.shared_expert.fc1, "weight", None)
                history = self.loopweave.start(hidden, fc1_w, bank.ffn_norm.weight, lw_step, group=group)
            for visit in range(visits):
                m_idx = group * visits + visit if independent else group
                phys_idx = self.shape["middle_offset"] + m_idx
                bank = self.layers[phys_idx]
                extra = {} if (first_only and visit) else matrix(phys_idx)
                gains = self._visit_gains(group, visit)
                if gains is not None:
                    extra["gains"] = gains
                if self.input_injection is not None and visit:
                    hidden, inj = self.input_injection.step_inject(hidden, source, group, visit)
                    extra["inject"] = inj
                win = int(self.config.local_window) if (visit > 0 and mode in {"local", "hybrid"}) else None
                start = hidden
                if history is not None:
                    hidden = history.enter(start, visit)
                hidden = bank(hidden, cos, sin, window=win, visit_idx=visit, **block_args, **extra)
                if history is not None:
                    hidden = history.finish(start, hidden, visit)
            if history is not None:
                hidden = history.exit(hidden)
            if self.input_injection is not None:
                hidden = self.input_injection.exit_inject(hidden, source, group, visits)
        for idx in self.shape["coda_indices"]:
            hidden = self.layers[idx](hidden, cos, sin, **block_args, **matrix(idx))
        self._aux_loss_sum = torch.stack(aux_accum).sum() if (aux_accum and torch.is_grad_enabled()) else None
        return SimpleNamespace(last_hidden_state=self.norm(hidden).to(hidden.dtype), hidden_states=None)


class LoopedSparseMoeForCausalLM(nn.Module):
    """Causal LM wrapper for `LoopedSparseMoeTextModel` (tied embeddings, raw logits)."""

    def __init__(self, config: LoopedSparseMoeConfig):
        super().__init__()
        self.config = config
        self.model = LoopedSparseMoeTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.padded_vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.softcap_a, self.softcap_b, self.softcap_c = 1.0, 0.0, 1.0
        self.softcap_mode = 2
        self.logit_valid_vocab = int(config.padded_vocab_size)
        self.archlab_arch = "looped_moe"
        self._aux_loss_sum = None

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        loopweave_step: int | None = None,
        *,
        doc_id: torch.Tensor | None = None,
        input_validity: torch.Tensor | None = None,
    ):
        out = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            loopweave_step=loopweave_step,
            doc_id=doc_id,
            input_validity=input_validity,
        )
        self._aux_loss_sum = self.model._aux_loss_sum
        logits = F.linear(out.last_hidden_state.to(self.lm_head.weight.dtype), self.lm_head.weight)
        loss = None if labels is None else F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=None)


def load_looped_moe(
    preset: str = "222-b",
    device="cpu",
    *,
    seed: int = 42,
    reading: str = "",
    loop_weave: str = "none",
    visit_gains: bool = False,
    visit_gain_mode: str = "per_visit",
    visit_gain_gate: str = "none",
    branch_gate: float = 1.0,
    input_injection: str = "none",
    matrix_stream: str = "none",
    matrix_visits: str = "all",
    attn_variant: str = "normal",
    attn_scope: str = "global",
    short_window: int = 4,
    simplicial_kernel: str = "key_owned",
    triadic_feature_dim: int = 4,
    loop_simp_mode: str = "shared",
    reference_numerics: bool = False,
    rc_first_history_window: int = 4096,
    rc_repeat_history_window: int = 64,
) -> LoopedSparseMoeForCausalLM:
    """Instantiate `LoopedSparseMoeForCausalLM` with exact initialization and parameter dtypes."""
    overrides = {
        "loop_weave": str(loop_weave),
        "visit_gains": bool(visit_gains),
        "visit_gain_mode": str(visit_gain_mode),
        "visit_gain_gate": str(visit_gain_gate),
        "input_injection": str(input_injection),
        "visit_gain_initial_scale": float(branch_gate) if (visit_gains and float(branch_gate) != 1.0) else 1.0,
        "middle_branch_scale": float(branch_gate) if (not visit_gains) else 1.0,
        "matrix_stream": str(matrix_stream),
        "matrix_visits": str(matrix_visits),
        "attn_variant": str(attn_variant),
        "attn_scope": str(attn_scope),
        "short_window": int(short_window),
        "simplicial_kernel": str(simplicial_kernel),
        "triadic_feature_dim": int(triadic_feature_dim),
        "loop_simp_mode": str(loop_simp_mode),
        "reference_numerics": bool(reference_numerics),
        "rc_first_history_window": int(rc_first_history_window),
        "rc_repeat_history_window": int(rc_repeat_history_window),
    }
    if reading:
        overrides["reading"] = str(reading)
    if reference_numerics and preset == "222-b":
        # The frozen 2:2:2 arm disabled its upstream SwiGLU fusion.
        overrides["swiglu_intermediate"] = "bf16"
    config = LoopedSparseMoeConfig(preset=preset, **overrides)
    model = LoopedSparseMoeForCausalLM(config)
    std = float(config.init_method_std)
    out_std = std / math.sqrt(2.0 * float(model.model.shape["logical_blocks"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if config.attn_variant in READ_CALIBRATED_VARIANTS:
        rc_attention = model.model.layers[model.model.shape["middle_offset"]].self_attn
        rc_attention.rc_kda.reset_parameters(torch.Generator(device="cpu").manual_seed(int(seed) + 1))
        higher_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 2)
        rc_prefix = f"model.layers.{model.model.shape['middle_offset']}.self_attn."
        if model.model.loopweave is not None:
            # Construction consumes different RNG draws when companion modules are present.
            edc_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3)
            with torch.no_grad():
                for edc in model.model.loopweave.edc:
                    edc.entry_qk.normal_(std=0.02, generator=edc_gen)
                    edc.delta_query.normal_(std=0.02, generator=edc_gen)
    else:
        rc_prefix = None
    with torch.no_grad():
        for name, param in model.named_parameters():
            read_calibrated_param = rc_prefix is not None and name.startswith(rc_prefix)
            if any(
                k in name for k in (
                    "loopweave.", "visit_gains.", "input_injection.", "matrix_stream.",
                    "triadic_A_log", "triadic_dt_bias", ".rc_kda.", ".rc_gains.",
                )
            ):
                pass
            elif "short_kv_proj" in name:
                param.zero_()
            elif param.ndim == 1 and "norm" in name:
                param.fill_(1.0)
            else:
                s = out_std if (name.endswith(".proj.weight") or name.endswith(".fc2.weight") or name.endswith(".down_proj")) else std
                param_gen = higher_gen if read_calibrated_param else gen
                if param.dtype == torch.float32:
                    param.normal_(0.0, s, generator=param_gen)
                else:
                    param.copy_(torch.empty(param.shape, dtype=torch.float32).normal_(0.0, s, generator=param_gen).to(param.dtype))
            keep_fp32 = (
                ".router.weight" in name
                or "loopweave." in name
                or "visit_gains." in name
                or "input_injection." in name
                or "triadic_A_log" in name
                or "triadic_dt_bias" in name
                or ("matrix_stream." in name and (param.ndim == 1 or name.endswith("gate") or name.endswith("static")))
            )
            target_dt = torch.float32 if keep_fp32 and not reference_numerics else torch.bfloat16
            if ".rc_gains." in name or (".rc_kda." in name and getattr(param, "_keep_fp32", False)):
                target_dt = torch.float32
            if param.dtype != target_dt:
                param.data = param.data.to(target_dt)
            if param.ndim == 1 or ".rc_gains." in name or "visit_gains." in name or ("loopweave.edc" in name and ".raw." in name):
                param._no_weight_decay = True
    model.lm_head.weight = model.model.embed_tokens.weight
    model.to(device=device)
    return model


def looped_moe_model_flops(
    config: LoopedSparseMoeConfig, n: int, *, backward: bool = True,
    read_calibrated: "ReadCalibratedKDA | None" = None,
) -> float:
    w, q, g, d = int(config.hidden_size), int(config.num_attention_heads), int(config.num_query_groups), int(config.kv_channels)
    variant, scope = str(config.attn_variant), str(config.attn_scope)
    sw, te = int(config.short_window), int(config.triadic_feature_dim)
    mode = str(config.reading)
    n_pre, n_pre_moe, groups, visits, n_coda = (
        int(config.prelude_layers), int(config.prelude_moe_layers), int(config.middle_groups), int(config.middle_visits), int(config.coda_layers)
    )
    n_pre_dense = n_pre - n_pre_moe
    mid_local = groups * max(0, visits - 1) if mode in {"local", "hybrid"} else 0
    mid_global = groups * visits - mid_local
    n_global, n_local = n_pre + n_coda + mid_global, mid_local
    n_moe_tail, n_moe_mid = n_pre_moe + n_coda, groups * visits
    rc_work = 0.0
    if variant in READ_CALIBRATED_VARIANTS:
        if read_calibrated is None:
            raise ValueError("Read-Calibrated KDA FLOPs require the instantiated mixer")
        n_global, n_local = n_pre + n_coda, 0
        rc_work = sum(read_calibrated.useful_flops_per_token(n, visit_idx=i, backward=backward) for i in range(visits))
        branches = READ_CALIBRATED_VARIANTS[variant]
        linear_work = w * d * (2 * q + 2 * g) if branches else 0
        if "simplicial" in branches:
            linear_work += w * 2 * g * d
            rc_work += visits * (12 if backward else 4) * q * d * causal_triples(n, sw, int(config.local_window)) / max(1, n)
        if "triadic" in branches:
            linear_work += w * (((q + g) * te if te > 1 else 0) + g * te + g)
            rc_work += visits * (6 if backward else 2) * (q + 2 * g) * te * d * d
        if "direct128" in branches:
            linear_work += w * d * (q + g) + 3 * w * g
            rc_work += visits * (6 if backward else 2) * (q + 2 * g) * 2 * d * d
        rc_work += visits * (6 if backward else 2) * linear_work
    attn_mats = (n_global + n_local) * w * d * (2 * q + 2 * g)
    loc_simp, loc_tri = _higher_attn_flags(variant, scope, True)
    glob_simp, glob_tri = _higher_attn_flags(variant, scope, False)
    if loc_simp or glob_simp:
        attn_mats += ((n_local if loc_simp else 0) + (n_global if glob_simp else 0)) * 2 * g * d * w
    if loc_tri or glob_tri:
        attn_mats += ((n_local if loc_tri else 0) + (n_global if glob_tri else 0)) * w * (((q + g) * te if te > 1 else 0) + g * te + g)
    mlp_mats = (
        n_pre_dense * 3 * w * int(config.ffn_hidden_size)
        + n_moe_tail * (int(config.moe_router_topk) * 3 * w * int(config.tail_expert_dim) + 3 * w * int(config.shared_expert_dim))
        + n_moe_mid * (int(config.moe_router_topk) * 3 * w * int(config.middle_expert_dim) + 3 * w * int(config.shared_expert_dim))
    )
    head_mats = int(config.padded_vocab_size) * w
    matrices = attn_mats + mlp_mats + head_mats
    lw = min(n, int(config.local_window))
    loc_core = (
        (6 if backward else 2) * n_local * (q + 2 * g) * te * d * d
        if loc_tri
        else (
            (12 if backward else 4) * q * d * n_local * causal_triples(n, min(sw, lw), lw) / max(1, n)
            if loc_simp
            else (12 if backward else 4) * q * d * n_local * causal_pairs(n, lw) / max(1, n)
        )
    )
    glob_core = (
        (6 if backward else 2) * n_global * (q + 2 * g) * te * d * d
        if glob_tri
        else (
            (12 if backward else 4) * q * d * n_global * causal_triples(n, min(sw, n), n) / max(1, n)
            if glob_simp
            else (12 if backward else 4) * q * d * n_global * causal_pairs(n, n) / max(1, n)
        )
    )
    return (6 if backward else 2) * matrices + loc_core + glob_core + rc_work


def looped_moe_metadata(model: LoopedSparseMoeForCausalLM) -> dict:
    cfg = model.config
    params = sum(p.numel() for p in model.parameters())
    meta = {
        "arch": "looped_moe",
        "preset": cfg.preset,
        "reading": str(cfg.reading),
        "attn_variant": str(cfg.attn_variant),
        "attn_scope": str(cfg.attn_scope),
        "short_window": int(cfg.short_window),
        "loop_weave": str(cfg.loop_weave),
        "visit_gains": bool(cfg.visit_gains),
        "visit_gain_mode": str(cfg.visit_gain_mode),
        "visit_gain_gate": str(cfg.visit_gain_gate),
        "reference_numerics": bool(cfg.reference_numerics),
        "swiglu_intermediate": str(cfg.swiglu_intermediate),
        "input_injection": str(cfg.input_injection),
        "matrix_stream": str(cfg.matrix_stream),
        "matrix_visits": str(cfg.matrix_visits),
        "physical_blocks": int(model.model.shape["physical_blocks"]),
        "logical_blocks": int(model.model.shape["logical_blocks"]),
        "hidden_size": int(cfg.hidden_size),
        "padded_vocab_size": int(cfg.padded_vocab_size),
        "global_parameters": int(params),
        "per_rank_parameters": int(params),
        "compensation_parameters": 0,
    }
    if cfg.attn_variant in READ_CALIBRATED_VARIANTS:
        meta["read_calibrated"] = {
            "history_windows": [cfg.rc_first_history_window, *([cfg.rc_repeat_history_window] * (cfg.middle_visits - 1))],
            "companions": list(READ_CALIBRATED_VARIANTS[cfg.attn_variant]),
            "direct_address_state": [1, 128, 64] if cfg.attn_variant == "kda-rc-direct128" else None,
            "simplicial_long_window": int(cfg.local_window),
            "triadic_feature_dim": int(cfg.triadic_feature_dim),
            "flops_scope": "unpadded dense sequence estimate before document clipping",
        }
    return meta


# ---------------------------------------------------------------------------
# UntiedMoe (non-looped GQA+MoE presets r0-222..r4-mini)
# ---------------------------------------------------------------------------


class UntiedMoeConfig:
    """Configuration for non-looped hybrid global/sliding MoE models (`r0-222`..`r4-mini`)."""

    PRESETS = {
        "r0-222": dict(vocab_size=50304, unpadded_vocab_size=50257, hidden_size=768, num_hidden_layers=12, num_attention_heads=6, num_key_value_heads=2,
                       head_dim=128, sliding_window_size=128, global_layers=(0, 1, 2, 6, 10, 11), dense_layers=(0,), dense_intermediate_size=2048,
                       n_routed_experts=16, num_experts_per_tok=2, moe_intermediate_size=640, shared_intermediate_size=1280, route_scale=1.0),
        "r1-small": dict(vocab_size=50304, unpadded_vocab_size=50257, hidden_size=1024, num_hidden_layers=16, num_attention_heads=8, num_key_value_heads=2,
                         head_dim=128, sliding_window_size=256, global_layers=(3, 7, 11, 15), dense_layers=(0,), dense_intermediate_size=2560,
                         n_routed_experts=32, num_experts_per_tok=4, moe_intermediate_size=512, shared_intermediate_size=1024, route_scale=1.0),
        "r2-1b": dict(vocab_size=50304, unpadded_vocab_size=50257, hidden_size=1536, num_hidden_layers=24, num_attention_heads=12, num_key_value_heads=4,
                      head_dim=128, sliding_window_size=512, global_layers=(3, 7, 11, 15, 19, 23), dense_layers=(0,), dense_intermediate_size=4096,
                      n_routed_experts=32, num_experts_per_tok=4, moe_intermediate_size=768, shared_intermediate_size=1536, route_scale=1.0),
        "r3-2b": dict(vocab_size=50304, unpadded_vocab_size=50257, hidden_size=2048, num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=4,
                      head_dim=128, sliding_window_size=1024, global_layers=(3, 7, 11, 15, 19, 23), dense_layers=(0,), dense_intermediate_size=5120,
                      n_routed_experts=64, num_experts_per_tok=6, moe_intermediate_size=1024, shared_intermediate_size=2048, route_scale=1.0),
        "r4-mini": dict(vocab_size=50304, unpadded_vocab_size=50257, hidden_size=2304, num_hidden_layers=24, num_attention_heads=24, num_key_value_heads=8,
                        head_dim=128, sliding_window_size=1024, global_layers=(5, 11, 17, 23), dense_layers=(), dense_intermediate_size=4608,
                        n_routed_experts=128, num_experts_per_tok=8, moe_intermediate_size=1152, shared_intermediate_size=0, route_scale=8.0),
    }

    def __init__(self, preset: str = "r0-222", **overrides):
        if preset not in self.PRESETS:
            raise ValueError(f"unknown untied_moe preset: {preset}")
        base = dict(self.PRESETS[preset])
        base.update(
            preset=preset, rms_norm_eps=1e-6, rope_theta=10000.0, initializer_range=0.02, final_logit_softcapping=0.0,
            mlp_gate_softcap=4.0, mlp_up_softcap=25.0, ep_size=1, ep_rank=0, attn_variant="normal", attn_scope="global",
            short_window=4, simplicial_kernel="key_owned", triadic_feature_dim=4, tie_word_embeddings=True, use_cache=False,
        )
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        for k, v in base.items():
            setattr(self, k, v)
        self.global_layers = tuple(int(i) for i in self.global_layers)
        self.dense_layers = tuple(int(i) for i in self.dense_layers)
        self.layer_types = ["full" if i in self.global_layers else "sliding" for i in range(int(self.num_hidden_layers))]


class UntiedMoeAttention(nn.Module):
    def __init__(self, config: UntiedMoeConfig, layer_idx: int):
        super().__init__()
        self.config, self.layer_idx = config, int(layer_idx)
        self.is_global = self.layer_idx in set(config.global_layers)
        self.num_heads, self.num_kv_heads, self.head_dim = int(config.num_attention_heads), int(config.num_key_value_heads), int(config.head_dim)
        self.scaling = self.head_dim**-0.5
        self.sliding_window = int(config.sliding_window_size)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.use_simplicial, self.use_triadic = _higher_attn_flags(str(config.attn_variant), str(config.attn_scope), not self.is_global)
        self.short_window = int(config.short_window)
        self.simplicial_kernel = str(config.simplicial_kernel)
        if self.use_simplicial:
            self.short_kv_proj = nn.Linear(config.hidden_size, 2 * self.num_kv_heads * self.head_dim, bias=False)
        elif self.use_triadic:
            init_triadic_branches(self, config.hidden_size, self.num_heads, self.num_kv_heads, config.triadic_feature_dim)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_id: torch.Tensor | None = None) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        dtype = hidden_states.dtype
        if (
            hidden_states.is_cuda
            and dtype == torch.bfloat16
            and cos.dtype == torch.bfloat16
            and sin.dtype == torch.bfloat16
            and self.head_dim in (64, 128)
            and self.q_norm.weight.dtype in (torch.bfloat16, torch.float32)
            and self.k_norm.weight.dtype in (torch.bfloat16, torch.float32)
            and hidden_states.numel() > 0
        ):
            q_raw = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim)
            k_raw = self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)
            q, k = tl_weighted_qk_norm_rope(q_raw, k_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, eps=self.q_norm.eps)
            v = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim).contiguous()
        else:
            q = self.q_norm(self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim)).to(dtype)
            k = self.k_norm(self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)).to(dtype)
            v = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)
            q, k, v = apply_rotary_half(q, cos, sin).contiguous(), apply_rotary_half(k, cos, sin).contiguous(), v.contiguous()
        long_w = s if self.is_global else self.sliding_window
        if self.use_simplicial:
            out = forward_simplicial_branch(
                hidden_states, q, k, v, self.short_kv_proj, self.num_kv_heads, self.head_dim,
                self.short_window, long_w, self.scaling, self.simplicial_kernel, doc_id=doc_id,
            )
        elif self.use_triadic:
            out = forward_triadic_branch(self, hidden_states, q, k, v, self.scaling, doc_id=doc_id)
        elif q.is_cuda and dtype == torch.bfloat16:
            if s >= 128 and s % 64 == 0 and self.head_dim in (64, 128):
                if doc_id is None and torch.compiler.is_compiling():
                    out, _ = _fast_gqa_fwd_op(q, k, v, int(long_w), float(self.scaling))
                else:
                    out = _FastGQAAttention.apply(q, k, v, int(long_w), float(self.scaling), doc_id)
            else:
                out = tilelang_attention(q, k, v, scaling=self.scaling, long_window=long_w, doc_id=doc_id)
        else:
            out = reference_normal(q.float(), k.float(), v.float(), long_w, self.scaling, doc_id=doc_id).to(dtype)
        return self.o_proj(out.reshape(b, s, -1).to(dtype))


class UntiedMoeDecoderLayer(nn.Module):
    def __init__(self, config: UntiedMoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = UntiedMoeAttention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.is_dense = self.layer_idx in set(config.dense_layers)
        if self.is_dense:
            self.mlp = SwiGLUMlp(config.hidden_size, config.dense_intermediate_size, use_gate_up_names=True)
            self.shared_mlp = None
        else:
            self.mlp = SparseMoeBlock(
                config.hidden_size, config.n_routed_experts, config.moe_intermediate_size, config.num_experts_per_tok,
                router_type="sigmoid_bias", route_scale=config.route_scale,
                g_cap=config.mlp_gate_softcap, u_cap=config.mlp_up_softcap,
                ep_size=getattr(config, "ep_size", 1), ep_rank=getattr(config, "ep_rank", 0),
            )
            self.shared_mlp = (
                SwiGLUMlp(config.hidden_size, config.shared_intermediate_size, use_gate_up_names=True)
                if int(config.shared_intermediate_size) > 0
                else None
            )

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_id: torch.Tensor | None = None) -> torch.Tensor:
        dtype = hidden_states.dtype
        attn_out = self.self_attn(self.input_layernorm(hidden_states, force_bf16=(dtype == torch.bfloat16)), cos, sin, doc_id=doc_id)
        if dtype == torch.bfloat16 and hidden_states.is_cuda:
            hidden_states = hidden_states + attn_out
            normed = self.post_attention_layernorm(hidden_states, force_bf16=True)
            if not self.is_dense:
                sh = self.shared_mlp(normed) if self.shared_mlp is not None else None
                return hidden_states + self.mlp(normed, shared_out=sh)
            return hidden_states + self.mlp(normed)
        hidden_states = (hidden_states.float() + attn_out.float()).to(dtype)
        normed = self.post_attention_layernorm(hidden_states).to(dtype)
        mlp_out = self.mlp(normed)
        if self.shared_mlp is not None:
            mlp_out = (mlp_out.float() + self.shared_mlp(normed).float()).to(dtype)
        return (hidden_states.float() + mlp_out.float()).to(dtype)


class UntiedMoeTextModel(nn.Module):
    def __init__(self, config: UntiedMoeConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(config.head_dim, config.rope_theta)
        self.layers = nn.ModuleList([UntiedMoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None, doc_id: torch.Tensor | None = None):
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary(input_ids.shape[1], input_ids.device, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, doc_id=doc_id)
        return SimpleNamespace(last_hidden_state=self.norm(hidden_states).to(hidden_states.dtype), hidden_states=None)


class UntiedMoeForCausalLM(nn.Module):
    def __init__(self, config: UntiedMoeConfig):
        super().__init__()
        self.config = config
        self.model = UntiedMoeTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.softcap_a, self.softcap_b, self.softcap_c = 0.0, 0.0, 1.0
        self.softcap_mode = 2
        self.logit_valid_vocab = int(config.unpadded_vocab_size)
        self.archlab_arch = "untied_moe"

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = F.linear(outputs.last_hidden_state.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        logits = logits[..., : self.logit_valid_vocab]
        loss = None if labels is None else F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=outputs.hidden_states)


def load_untied_moe(
    preset: str = "r0-222",
    device="cpu",
    *,
    seed: int = 42,
    ep_size: int = 1,
    ep_rank: int = 0,
    num_experts: int = 0,
    num_layers: int = 0,
    attn_variant: str = "normal",
    attn_scope: str = "global",
    short_window: int = 4,
    simplicial_kernel: str = "key_owned",
    triadic_feature_dim: int = 4,
    vocab_size: int = 0,
    unpadded_vocab_size: int = 0,
) -> UntiedMoeForCausalLM:
    overrides: dict[str, object] = {
        "ep_size": int(ep_size), "ep_rank": int(ep_rank), "attn_variant": str(attn_variant),
        "attn_scope": str(attn_scope), "short_window": int(short_window),
        "simplicial_kernel": str(simplicial_kernel), "triadic_feature_dim": int(triadic_feature_dim),
    }
    if int(num_experts) > 0:
        overrides["n_routed_experts"] = int(num_experts)
    if int(num_layers) > 0:
        overrides["num_hidden_layers"] = int(num_layers)
    if int(vocab_size) > 0:
        overrides["vocab_size"] = int(vocab_size)
    if int(unpadded_vocab_size) > 0:
        overrides["unpadded_vocab_size"] = int(unpadded_vocab_size)
    config = UntiedMoeConfig(preset=preset, **overrides)
    model = UntiedMoeForCausalLM(config)
    std = float(config.initializer_range)
    with torch.no_grad():
        for name, param in model.named_parameters():
            keep_fp32 = ".gate.weight" in name or "triadic_A_log" in name or "triadic_dt_bias" in name
            param.data = param.data.to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
        model.to(device=device)
        gen = torch.Generator(device=next(model.parameters()).device).manual_seed(int(seed))
        for name, param in model.named_parameters():
            if ("mlp.gate_up_proj" in name or "mlp.down_proj" in name) and param.ndim == 3:
                continue
            if "triadic_A_log" in name or "triadic_dt_bias" in name:
                continue
            if param.ndim == 1 and "norm" in name:
                param.fill_(1.0)
            elif param.ndim >= 2:
                param.data.normal_(mean=0.0, std=std, generator=gen)
        init_ep_moe_experts(model, std, int(seed))
    return model


def untied_moe_model_flops(config: UntiedMoeConfig, n: int, *, backward: bool = True) -> float:
    w, layers = int(config.hidden_size), int(config.num_hidden_layers)
    h, hk, d = int(config.num_attention_heads), int(config.num_key_value_heads), int(config.head_dim)
    variant, scope = str(config.attn_variant), str(config.attn_scope)
    sw, te = int(config.short_window), int(config.triadic_feature_dim)
    n_global, n_local = len(config.global_layers), layers - len(config.global_layers)
    n_dense, n_moe = len(config.dense_layers), layers - len(config.dense_layers)
    attn_mats = layers * w * d * (2 * h + 2 * hk)
    local_simp, local_tri = _higher_attn_flags(variant, scope, True)
    global_simp, global_tri = _higher_attn_flags(variant, scope, False)
    if local_simp or global_simp:
        attn_mats += ((n_local if local_simp else 0) + (n_global if global_simp else 0)) * 2 * hk * d * w
    if local_tri or global_tri:
        attn_mats += ((n_local if local_tri else 0) + (n_global if global_tri else 0)) * w * (((h + hk) * te if te > 1 else 0) + hk * te + hk)
    mlp_mats = n_dense * 3 * w * int(config.dense_intermediate_size) + n_moe * (
        int(config.num_experts_per_tok) * 3 * w * int(config.moe_intermediate_size) + 3 * w * int(config.shared_intermediate_size)
    )
    head_mats = int(config.unpadded_vocab_size) * w
    matrices = attn_mats + mlp_mats + head_mats
    local_core = (
        (6 if backward else 2) * n_local * (h + 2 * hk) * te * d * d
        if local_tri
        else (
            (12 if backward else 4) * h * d * n_local * causal_triples(n, min(sw, config.sliding_window_size), config.sliding_window_size) / max(1, n)
            if local_simp
            else (12 if backward else 4) * h * d * n_local * causal_pairs(n, config.sliding_window_size) / max(1, n)
        )
    )
    global_core = (
        (6 if backward else 2) * n_global * (h + 2 * hk) * te * d * d
        if global_tri
        else (
            (12 if backward else 4) * h * d * n_global * causal_triples(n, min(sw, n), n) / max(1, n)
            if global_simp
            else (12 if backward else 4) * h * d * n_global * causal_pairs(n, n) / max(1, n)
        )
    )
    return (6 if backward else 2) * matrices + local_core + global_core


def untied_moe_metadata(model: UntiedMoeForCausalLM) -> dict:
    cfg = model.config
    local_params = sum(p.numel() for p in model.parameters())
    expert_local_params = sum(
        p.numel() for name, p in model.named_parameters() if ("mlp.gate_up_proj" in name or "mlp.down_proj" in name) and p.ndim == 3
    )
    global_params = (local_params - expert_local_params) + expert_local_params * int(cfg.ep_size)
    return {
        "arch": "untied_moe",
        "preset": cfg.preset,
        "attn_variant": str(cfg.attn_variant),
        "attn_scope": str(cfg.attn_scope),
        "short_window": int(cfg.short_window),
        "ep_size": int(cfg.ep_size),
        "ep_rank": int(cfg.ep_rank),
        "layers": int(cfg.num_hidden_layers),
        "global_layers": list(cfg.global_layers),
        "dense_layers": list(cfg.dense_layers),
        "hidden_size": int(cfg.hidden_size),
        "moe_intermediate_size": int(cfg.moe_intermediate_size),
        "shared_intermediate_size": int(cfg.shared_intermediate_size),
        "n_routed_experts": int(cfg.n_routed_experts),
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(cfg.head_dim),
        "sliding_window_size": int(cfg.sliding_window_size),
        "vocab_size": int(cfg.vocab_size),
        "unpadded_vocab_size": int(cfg.unpadded_vocab_size),
        "global_parameters": int(global_params),
        "per_rank_parameters": int(local_params),
        "compensation_parameters": 0,
    }


__all__ = [
    "LoopedSparseMoeConfig",
    "LoopedSparseMoeForCausalLM",
    "LoopedSparseMoeTextModel",
    "UntiedMoeConfig",
    "UntiedMoeForCausalLM",
    "UntiedMoeTextModel",
    "load_looped_moe",
    "load_untied_moe",
    "looped_moe_layout",
    "looped_moe_metadata",
    "looped_moe_model_flops",
    "untied_moe_metadata",
    "untied_moe_model_flops",
]
