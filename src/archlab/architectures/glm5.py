"""GLM-5 / GLM-4.7-Flash / GLM-5.3–5.4 looped architecture (`glm5_loop`).

Combines:
  - Multi-Head Latent Attention (MLA: `MultiLatentProjection`)
  - Shared Cross-Layer / Cross-Loop DeepSeek Sparse Attention (`NativeSparseConversion` + `PooledSparseIndexer`)
  - Manifold-Constrained Hyper-Connections (`ManifoldHyperConnection` Sinkhorn stream mixing)
  - Fused `GlmLoopResidualGate` across looped core passes (`tl_glm_loop_gate_blend`)
  - Fine-grained routed + shared `SparseMoeBlock` (SM103 NVFP4 / MXFP8 / BF16)
  - Multi-Token Prediction (MTP) auxiliary next-next-token prediction head (`num_nextn_predict_layers`).
"""

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from archlab.architectures.components import (
    GlmLoopResidualGate,
    ManifoldHyperConnection,
    MultiLatentProjection,
    PooledSparseIndexer,
    RMSNorm,
    RotaryEmbedding,
    SparseMoeBlock,
    SwiGLUMlp,
    causal_pairs,
    init_ep_moe_experts,
)
from archlab.architectures.tilelang_attention import NativeSparseConversion, tilelang_attention


class Glm5LoopConfig:
    """Configuration for GLM-5 / GLM-4.7-Flash / GLM-5.3–5.4 looped MLA+DSA+mHC+MoE+MTP models."""

    PRESETS = {
        "glm5-r1-small": dict(
            vocab_size=50304,
            unpadded_vocab_size=50257,
            hidden_size=1024,
            dense_intermediate_size=2816,
            moe_intermediate_size=512,
            num_hidden_layers=12,
            first_k_dense_replace=1,
            num_attention_heads=16,
            q_lora_rank=512,
            kv_lora_rank=256,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=128,
            n_routed_experts=32,
            n_shared_experts=1,
            num_experts_per_tok=4,
            routed_scaling_factor=1.8,
            loop_core_start=3,
            loop_core_end=9,
            loop_num_passes=3,
            use_mhc=True,
            mhc_streams=4,
            use_dsa=True,
            sparse_topk=512,
            local_window=128,
            shared_indexer_group_size=3,
            num_nextn_predict_layers=1,
        ),
        "glm5-r1-loop": dict(
            vocab_size=50304,
            unpadded_vocab_size=50257,
            hidden_size=1536,
            dense_intermediate_size=4096,
            moe_intermediate_size=768,
            num_hidden_layers=16,
            first_k_dense_replace=1,
            num_attention_heads=16,
            q_lora_rank=768,
            kv_lora_rank=384,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=128,
            n_routed_experts=64,
            n_shared_experts=1,
            num_experts_per_tok=6,
            routed_scaling_factor=1.8,
            loop_core_start=4,
            loop_core_end=12,
            loop_num_passes=3,
            use_mhc=True,
            mhc_streams=4,
            use_dsa=True,
            sparse_topk=512,
            local_window=256,
            shared_indexer_group_size=4,
            num_nextn_predict_layers=1,
        ),
        # Official /mnt/oss/models/GLM-4.7-Flash/config.json text geometry + DSA/mHC options.
        "glm5-4.7-flash": dict(
            vocab_size=154880,
            unpadded_vocab_size=154820,
            hidden_size=2048,
            dense_intermediate_size=10240,
            moe_intermediate_size=1536,
            num_hidden_layers=47,
            first_k_dense_replace=1,
            num_attention_heads=20,
            q_lora_rank=768,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            n_routed_experts=64,
            n_shared_experts=1,
            num_experts_per_tok=4,
            routed_scaling_factor=1.8,
            loop_core_start=0,
            loop_core_end=0,
            loop_num_passes=1,
            use_mhc=True,
            mhc_streams=4,
            use_dsa=True,
            sparse_topk=2048,
            local_window=512,
            shared_indexer_group_size=4,
            num_nextn_predict_layers=1,
            rms_norm_eps=1e-5,
            rope_theta=1_000_000.0,
        ),
    }

    def __init__(self, preset: str = "glm5-r1-loop", **overrides):
        if preset not in self.PRESETS:
            raise ValueError(f"unknown glm5_loop preset: {preset}")
        base = dict(
            preset=preset,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            initializer_range=0.02,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            final_logit_softcapping=0.0,
            ep_size=1,
            ep_rank=0,
            tie_word_embeddings=False,
            scalar_loop_gate=False,
            reuse_indexer_across_passes=True,
            index_dim=32,
            num_index_heads=4,
            mtp_loss_weight=0.1,
            use_cache=False,
            gradient_checkpointing=False,
        )
        base.update(self.PRESETS[preset])
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        for k, v in base.items():
            setattr(self, k, v)
        self.head_dim = int(self.qk_nope_head_dim) + int(self.qk_rope_head_dim)
        self.num_key_value_heads = int(self.num_attention_heads)


class Glm5Attention(nn.Module):
    """GLM-5 MLA projection + shared DSA sparse TileLang or dense SDPA attention."""

    def __init__(self, config: Glm5LoopConfig, layer_idx: int, shared_indexer: PooledSparseIndexer | None):
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.num_heads = int(config.num_attention_heads)
        self.mla = MultiLatentProjection(
            config.hidden_size,
            self.num_heads,
            config.kv_lora_rank,
            config.qk_nope_head_dim,
            config.qk_rope_head_dim,
            config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.o_proj = nn.Linear(self.num_heads * self.mla.v_head_dim, config.hidden_size, bias=False)
        self.scaling = self.mla.qk_head_dim**-0.5
        self.indexer = shared_indexer
        self.use_dsa = bool(config.use_dsa)
        self.can_use_tl_sparse = self.use_dsa and (self.mla.qk_head_dim == 128) and (self.mla.v_head_dim == 128)
        self.sparse_conv = (
            NativeSparseConversion(
                config.hidden_size,
                self.num_heads,
                self.num_heads,
                128,
                "dsa",
                sparse_topk=int(config.sparse_topk),
                local_window=int(config.local_window),
            )
            if self.can_use_tl_sparse
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        shared_selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, s, _ = hidden_states.shape
        dtype = hidden_states.dtype
        q, k, v = self.mla(hidden_states, cos, sin)
        sel_used = shared_selected
        if sel_used is None and self.use_dsa and self.indexer is not None:
            sel_used = self.indexer.select(hidden_states, doc_id=doc_id)

        if self.sparse_conv is not None and q.is_cuda and dtype == torch.bfloat16 and q.numel() > 0:
            if sel_used is not None and sel_used.shape[-1] == s:
                out, sel_used = self.sparse_conv.reduce(
                    q, k, v, scaling=self.scaling, precomputed_selected=sel_used, return_selected=True
                )
            else:
                out, sel_used = self.sparse_conv.reduce(
                    q, k, v, scaling=self.scaling, return_selected=True
                )
        elif self.mla.qk_head_dim == 128 and self.mla.v_head_dim == 128 and q.is_cuda and dtype == torch.bfloat16 and sel_used is None:
            out = tilelang_attention(q, k, v, scaling=self.scaling, long_window=s, doc_id=doc_id).to(dtype)
        else:
            # General geometry path (e.g., CPU tests or GLM-4.7-Flash 256/256 head dims).
            mask = None
            if sel_used is not None and sel_used.shape[-1] == s:
                mask = sel_used.unsqueeze(1)
            else:
                qi = torch.arange(s, device=q.device)
                mask = (qi[None, :] <= qi[:, None])[None, None]
            if doc_id is not None:
                same_doc = (doc_id[:, :, None] == doc_id[:, None, :]).unsqueeze(1)
                mask = mask & same_doc
            out = F.scaled_dot_product_attention(
                q.float().transpose(1, 2),
                k.float().transpose(1, 2),
                v.float().transpose(1, 2),
                attn_mask=mask,
                scale=self.scaling,
            ).transpose(1, 2).to(dtype)
        return self.o_proj(out.reshape(b, s, -1)), sel_used


class Glm5DecoderLayer(nn.Module):
    """Decoder layer with optional 4-stream mHC Sinkhorn mixing + MLA+DSA + fine-grained routed/shared MoE."""

    def __init__(self, config: Glm5LoopConfig, layer_idx: int, shared_indexer: PooledSparseIndexer | None):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.use_mhc = bool(config.use_mhc)
        self.is_dense = self.layer_idx < int(config.first_k_dense_replace)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Glm5Attention(config, layer_idx, shared_indexer)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.use_mhc:
            self.mhc_attn = ManifoldHyperConnection(
                config.hidden_size, num_streams=int(config.mhc_streams), eps=config.rms_norm_eps
            )
            self.mhc_mlp = ManifoldHyperConnection(
                config.hidden_size, num_streams=int(config.mhc_streams), eps=config.rms_norm_eps
            )
        if self.is_dense:
            self.mlp = SwiGLUMlp(config.hidden_size, config.dense_intermediate_size, use_gate_up_names=True)
            self.shared_mlp = None
        else:
            shared_inter = int(config.n_shared_experts) * int(config.moe_intermediate_size)
            self.mlp = SparseMoeBlock(
                config.hidden_size,
                config.n_routed_experts,
                config.moe_intermediate_size,
                config.num_experts_per_tok,
                router_type="sigmoid_bias",
                route_scale=float(config.routed_scaling_factor),
                g_cap=float(config.mlp_gate_softcap),
                u_cap=float(config.mlp_up_softcap),
                ep_size=int(config.ep_size),
                ep_rank=int(config.ep_rank),
            )
            self.shared_mlp = SwiGLUMlp(config.hidden_size, shared_inter, use_gate_up_names=True) if shared_inter > 0 else None

    def forward(
        self,
        state: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        shared_selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = state.dtype
        fb = dtype == torch.bfloat16
        if self.use_mhc:
            attn_in, attn_cache = self.mhc_attn.width_connect(state)
            attn_out, sel = self.self_attn(
                self.input_layernorm(attn_in, force_bf16=fb), cos, sin, doc_id=doc_id, shared_selected=shared_selected
            )
            state = self.mhc_attn.depth_connect(state, attn_out, attn_cache)
            mlp_in, mlp_cache = self.mhc_mlp.width_connect(state)
            normed = self.post_attention_layernorm(mlp_in, force_bf16=fb)
            if self.is_dense:
                mlp_out = self.mlp(normed)
            else:
                sh = self.shared_mlp(normed) if self.shared_mlp is not None else None
                mlp_out = self.mlp(normed, shared_out=sh)
            return self.mhc_mlp.depth_connect(state, mlp_out, mlp_cache), sel

        attn_out, sel = self.self_attn(
            self.input_layernorm(state, force_bf16=fb), cos, sin, doc_id=doc_id, shared_selected=shared_selected
        )
        hidden = (state.float() + attn_out.float()).to(dtype)
        normed = self.post_attention_layernorm(hidden, force_bf16=fb)
        if self.is_dense:
            mlp_out = self.mlp(normed)
        else:
            sh = self.shared_mlp(normed) if self.shared_mlp is not None else None
            mlp_out = self.mlp(normed, shared_out=sh)
        return (hidden.float() + mlp_out.float()).to(dtype), sel


class Glm5MTPModule(nn.Module):
    """Lightweight Multi-Token Prediction (MTP) auxiliary module predicting `t+2` from `[h_t, embed(y_{t+1})]`."""

    def __init__(self, config: Glm5LoopConfig):
        super().__init__()
        self.norm_h = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm_e = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLUMlp(config.hidden_size, config.dense_intermediate_size, use_gate_up_names=True)

    def forward(self, hidden: torch.Tensor, next_embed: torch.Tensor) -> torch.Tensor:
        cat = torch.cat((self.norm_h(hidden), self.norm_e(next_embed)), dim=-1)
        h = self.eh_proj(cat)
        return (h.float() + self.ffn(self.ffn_norm(h)).float()).to(hidden.dtype)


class Glm5LoopTextModel(nn.Module):
    """GLM-5 / GLM-5.4 backbone with shared cross-layer/cross-loop DSA indexers and mHC + loop gates."""

    def __init__(self, config: Glm5LoopConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(config.qk_rope_head_dim, config.rope_theta)
        self.shared_indexers = nn.ModuleList()
        group_sz = max(1, int(getattr(config, "shared_indexer_group_size", 4)))
        n_layers = int(config.num_hidden_layers)
        n_groups = (n_layers + group_sz - 1) // group_sz
        if config.use_dsa:
            for _ in range(n_groups):
                self.shared_indexers.append(
                    PooledSparseIndexer(
                        config.hidden_size,
                        index_dim=int(getattr(config, "index_dim", 32)),
                        num_index_heads=int(getattr(config, "num_index_heads", 4)),
                        sparse_topk=int(config.sparse_topk),
                    )
                )
        self._group_sz = group_sz
        self.layers = nn.ModuleList(
            [
                Glm5DecoderLayer(config, i, self.shared_indexers[i // group_sz] if config.use_dsa else None)
                for i in range(n_layers)
            ]
        )
        self.loop_core_start = int(config.loop_core_start)
        self.loop_core_end = int(config.loop_core_end)
        self.loop_num_passes = int(config.loop_num_passes)
        self.has_loop = 0 <= self.loop_core_start < self.loop_core_end <= n_layers and self.loop_num_passes > 1
        self.loop_gates = (
            nn.ModuleList(
                [
                    GlmLoopResidualGate(config.hidden_size, scalar=bool(getattr(config, "scalar_loop_gate", False)))
                    for _ in range(self.loop_num_passes - 1)
                ]
            )
            if self.has_loop
            else None
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = bool(getattr(config, "gradient_checkpointing", False))
        self.mtp_layers = (
            nn.ModuleList([Glm5MTPModule(config) for _ in range(int(config.num_nextn_predict_layers))])
            if int(getattr(config, "num_nextn_predict_layers", 0)) > 0
            else None
        )

    def _run_layer_seq(
        self, state: torch.Tensor, layer_indices: range, cos: torch.Tensor, sin: torch.Tensor,
        doc_id: torch.Tensor | None, sel_cache: dict[int, torch.Tensor | None], *, reuse_sel: bool = False,
    ) -> torch.Tensor:
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for idx in layer_indices:
            grp = idx // self._group_sz
            shared_sel = sel_cache.get(grp) if (reuse_sel or (idx % self._group_sz != 0)) else None
            if use_ckpt:
                layer = self.layers[idx]

                def _fn(s: torch.Tensor, _layer=layer, _sel=shared_sel):
                    return _layer(s, cos, sin, doc_id=doc_id, shared_selected=_sel)

                state, used_sel = grad_checkpoint(_fn, state, use_reentrant=False)
            else:
                state, used_sel = self.layers[idx](state, cos, sin, doc_id=doc_id, shared_selected=shared_sel)
            if shared_sel is None and used_sel is not None:
                sel_cache[grp] = used_sel
        return state

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ):
        hidden = self.embed_tokens(input_ids)
        b, s, h = hidden.shape
        cos, sin = self.rotary(s, input_ids.device, hidden.dtype)
        state = (
            F.pad(hidden.unsqueeze(-2), (0, 0, 0, int(self.config.mhc_streams) - 1)).contiguous()
            if self.config.use_mhc
            else hidden
        )
        sel_cache: dict[int, torch.Tensor | None] = {}
        if not self.has_loop:
            state = self._run_layer_seq(state, range(len(self.layers)), cos, sin, doc_id, sel_cache)
        else:
            state = self._run_layer_seq(state, range(0, self.loop_core_start), cos, sin, doc_id, sel_cache)
            entry_state = state
            reuse_passes = bool(getattr(self.config, "reuse_indexer_across_passes", True))
            for p in range(self.loop_num_passes):
                if p > 0:
                    state = self.loop_gates[p - 1](state, entry_state)
                state = self._run_layer_seq(
                    state,
                    range(self.loop_core_start, self.loop_core_end),
                    cos,
                    sin,
                    doc_id,
                    sel_cache,
                    reuse_sel=(reuse_passes and p > 0),
                )
            state = self._run_layer_seq(state, range(self.loop_core_end, len(self.layers)), cos, sin, doc_id, sel_cache)
        hidden_out = state.mean(dim=-2) if self.config.use_mhc else state
        return SimpleNamespace(last_hidden_state=self.norm(hidden_out).to(hidden.dtype), hidden_states=None)


class Glm5LoopForCausalLM(nn.Module):
    """Causal LM wrapper for `Glm5LoopTextModel` with optional MTP loss."""

    def __init__(self, config: Glm5LoopConfig):
        super().__init__()
        self.config = config
        self.model = Glm5LoopTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.softcap_a = float(config.final_logit_softcapping)
        self.softcap_b = 0.0
        self.softcap_c = 1.0
        self.softcap_mode = 1 if self.softcap_a > 0.0 else 2
        self.logit_valid_vocab = int(config.unpadded_vocab_size)
        self.archlab_arch = "glm5_loop"
        self._aux_loss_sum = None

    def compute_mtp_loss(
        self, hidden_states: torch.Tensor, target_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Compute auxiliary MTP loss using shifted targets (`t+1` embed -> `t+2` token)."""
        if self.model.mtp_layers is None or hidden_states.shape[1] <= 2:
            return None
        mtp_weight = float(getattr(self.config, "mtp_loss_weight", 0.1))
        if mtp_weight <= 0.0:
            return None
        total = hidden_states.new_zeros((), dtype=torch.float32)
        h_cur = hidden_states
        for k, mtp in enumerate(self.model.mtp_layers):
            shift = k + 1
            if h_cur.shape[1] <= shift:
                break
            tok_embed = self.model.embed_tokens(target_ids[:, shift - 1 : -1] if shift > 1 else target_ids[:, :-1])
            h_cur = mtp(h_cur[:, :-1], tok_embed)
            logits = F.linear(h_cur.to(self.lm_head.weight.dtype), self.lm_head.weight)[..., : self.logit_valid_vocab]
            lbl = target_ids[:, 1:]
            loss_k = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lbl.reshape(-1), reduction="none")
            if mask is not None:
                m_k = mask[:, 1:].reshape(-1).float()
                loss_k = (loss_k * m_k).sum() / m_k.sum().clamp_min(1.0)
            else:
                loss_k = loss_k.mean()
            total = total + loss_k
        return mtp_weight * total / max(1, len(self.model.mtp_layers))

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = F.linear(outputs.last_hidden_state.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        if self.softcap_mode == 1 and self.softcap_a > 0.0:
            logits = self.softcap_a * torch.tanh(logits / self.softcap_a)
        logits = logits[..., : self.logit_valid_vocab]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
            mtp = self.compute_mtp_loss(outputs.last_hidden_state, labels)
            if mtp is not None:
                loss = loss + mtp
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=outputs.hidden_states)


def load_glm5(
    preset: str = "glm5-r1-loop",
    device="cpu",
    *,
    seed: int = 42,
    ep_size: int = 1,
    ep_rank: int = 0,
    num_experts: int = 0,
    num_layers: int = 0,
    loop_passes: int = -1,
    sparse_topk: int = 0,
    use_mhc: bool | None = None,
    use_dsa: bool | None = None,
    shared_indexer_group_size: int | None = None,
    num_nextn_predict_layers: int | None = None,
    mtp_loss_weight: float | None = None,
    vocab_size: int = 0,
    unpadded_vocab_size: int = 0,
    gradient_checkpointing: bool = False,
) -> Glm5LoopForCausalLM:
    """Instantiate `Glm5LoopForCausalLM` cleanly with deterministic global + EP expert initialization."""
    overrides: dict[str, object] = {
        "ep_size": int(ep_size),
        "ep_rank": int(ep_rank),
        "gradient_checkpointing": bool(gradient_checkpointing),
    }
    if int(num_experts) > 0:
        overrides["n_routed_experts"] = int(num_experts)
    if int(num_layers) > 0:
        overrides["num_hidden_layers"] = int(num_layers)
    if int(loop_passes) > 0:
        overrides["loop_num_passes"] = int(loop_passes)
    if int(sparse_topk) > 0:
        overrides["sparse_topk"] = int(sparse_topk)
    if use_mhc is not None:
        overrides["use_mhc"] = bool(use_mhc)
    if use_dsa is not None:
        overrides["use_dsa"] = bool(use_dsa)
    if shared_indexer_group_size is not None:
        overrides["shared_indexer_group_size"] = int(shared_indexer_group_size)
    if num_nextn_predict_layers is not None:
        overrides["num_nextn_predict_layers"] = int(num_nextn_predict_layers)
    if mtp_loss_weight is not None:
        overrides["mtp_loss_weight"] = float(mtp_loss_weight)
    if int(vocab_size) > 0:
        overrides["vocab_size"] = int(vocab_size)
    if int(unpadded_vocab_size) > 0:
        overrides["unpadded_vocab_size"] = int(unpadded_vocab_size)
    config = Glm5LoopConfig(preset=preset, **overrides)
    model = Glm5LoopForCausalLM(config)
    std = float(config.initializer_range)
    with torch.no_grad():
        for name, param in model.named_parameters():
            keep_fp32 = (
                ".gate.weight" in name
                or "loop_gates." in name
                or "mhc_" in name and any(s in name for s in ("alpha", "b_res", "b_pre", "b_post"))
            )
            param.data = param.data.to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
        model.to(device=device)
        gen = torch.Generator(device=next(model.parameters()).device).manual_seed(int(seed))
        for name, param in model.named_parameters():
            if param.ndim == 1 or "mhc_" in name and "norm" not in name and "phi" not in name:
                param._no_weight_decay = True
            if ("mlp.gate_up_proj" in name or "mlp.down_proj" in name) and param.ndim == 3:
                continue
            if any(s in name for s in ("mhc_attn.alpha", "mhc_attn.b_", "mhc_mlp.alpha", "mhc_mlp.b_", "loop_gates.")):
                continue
            if param.ndim == 1 and "norm" in name:
                param.fill_(1.0)
            elif name.endswith("phi.weight") and "mhc_" in name:
                param.zero_()
            elif param.ndim >= 2:
                param.data.normal_(mean=0.0, std=std, generator=gen)
        init_ep_moe_experts(model, std, int(seed))
    return model


def glm5_model_flops(config: Glm5LoopConfig, n: int, *, backward: bool = True) -> float:
    """Useful FLOPs per token for `Glm5LoopConfig` (MLA + shared DSA + looped passes + MoE + MTP)."""
    w = int(config.hidden_size)
    n_layers = int(config.num_hidden_layers)
    cs, ce, npass = int(config.loop_core_start), int(config.loop_core_end), int(config.loop_num_passes)
    has_loop = npass > 1 and 0 <= cs < ce <= n_layers
    exec_dense = exec_moe = 0
    for i in range(n_layers):
        mult = npass if (has_loop and cs <= i < ce) else 1
        if i < int(config.first_k_dense_replace):
            exec_dense += mult
        else:
            exec_moe += mult
    exec_total = exec_dense + exec_moe
    nh = int(config.num_attention_heads)
    qk_d, vd = int(config.qk_nope_head_dim) + int(config.qk_rope_head_dim), int(config.v_head_dim)
    ql = int(config.q_lora_rank)
    kvl = int(config.kv_lora_rank)
    mla_mats = (
        (w * ql + ql * nh * qk_d if ql > 0 else w * nh * qk_d)
        + w * (kvl + int(config.qk_rope_head_dim))
        + kvl * nh * (int(config.qk_nope_head_dim) + vd)
        + nh * vd * w
    )
    mlp_mats = exec_dense * 3 * w * int(config.dense_intermediate_size) + exec_moe * (
        int(config.num_experts_per_tok) + int(config.n_shared_experts)
    ) * 3 * w * int(config.moe_intermediate_size)
    head_mats = int(config.unpadded_vocab_size) * w
    eff_pairs = exec_total * (min(n, int(config.sparse_topk)) if config.use_dsa else causal_pairs(n, n) / max(1, n))
    attn_core = (12 if backward else 4) * nh * (qk_d + vd) * 0.5 * eff_pairs
    return (6 if backward else 2) * (exec_total * mla_mats + mlp_mats + head_mats) + attn_core


def glm5_metadata(model: Glm5LoopForCausalLM) -> dict:
    cfg = model.config
    local_params = sum(p.numel() for p in model.parameters())
    expert_local_params = sum(
        p.numel() for name, p in model.named_parameters() if ("mlp.gate_up_proj" in name or "mlp.down_proj" in name) and p.ndim == 3
    )
    global_params = (local_params - expert_local_params) + expert_local_params * int(cfg.ep_size)
    return {
        "arch": "glm5_loop",
        "preset": cfg.preset,
        "layers": int(cfg.num_hidden_layers),
        "loop_passes": int(cfg.loop_num_passes),
        "loop_core": [int(cfg.loop_core_start), int(cfg.loop_core_end)],
        "use_mhc": bool(cfg.use_mhc),
        "mhc_streams": int(cfg.mhc_streams) if cfg.use_mhc else 1,
        "use_dsa": bool(cfg.use_dsa),
        "sparse_topk": int(cfg.sparse_topk),
        "shared_indexer_group_size": int(cfg.shared_indexer_group_size),
        "ep_size": int(cfg.ep_size),
        "ep_rank": int(cfg.ep_rank),
        "hidden_size": int(cfg.hidden_size),
        "n_routed_experts": int(cfg.n_routed_experts),
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "num_nextn_predict_layers": int(cfg.num_nextn_predict_layers),
        "global_parameters": int(global_params),
        "per_rank_parameters": int(local_params),
        "compensation_parameters": 0,
    }


__all__ = [
    "Glm5Attention",
    "Glm5DecoderLayer",
    "Glm5LoopConfig",
    "Glm5LoopForCausalLM",
    "Glm5LoopTextModel",
    "Glm5MTPModule",
    "glm5_metadata",
    "glm5_model_flops",
    "load_glm5",
]
