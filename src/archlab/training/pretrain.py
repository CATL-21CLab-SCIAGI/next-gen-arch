"""Unified pure-TileLang pretraining & qualification CLI (`limite`, `inkling2`, `looped_moe`, `untied_moe`, `glm5_loop`)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import resource
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from archlab.architectures.components import causal_pairs, set_comm_seed, update_router_biases
from archlab.architectures.glm5 import (
    Glm5LoopForCausalLM,
    glm5_metadata,
    glm5_model_flops,
    load_glm5,
)
from archlab.architectures.inkling2 import (
    inkling2_metadata,
    inkling2_mm_metadata,
    inkling2_mm_model_flops,
    inkling2_model_flops,
    load_inkling2,
    load_inkling2_checkpoint,
    load_inkling2_mm,
)
from archlab.architectures.limite import (
    DEFAULT_BF16_PEAK_FLOPS,
    NativeLimiteConfig,
    NativeLimiteForCausalLM,
    compile_limite_blocks,
    distillation_head,
    distillation_head_losses,
    hybrid_model_flops,
)
from archlab.architectures.limite_conversion import (
    COMPRESSED_VARIANTS,
    EXPANDED_VARIANTS,
    hybrid_metadata,
    load_hybrid_limite,
    replace_expanded_limite_attention,
    resolve_hybrid_schedule,
)
from archlab.architectures.looped_moe import (
    READ_CALIBRATED_VARIANTS,
    load_looped_moe,
    load_untied_moe,
    looped_moe_metadata,
    looped_moe_model_flops,
    untied_moe_metadata,
    untied_moe_model_flops,
)
from archlab.architectures.tilelang_ops import TORCH_COMPILE_BACKEND
from archlab.architectures.tilelang_quant import (
    apply_limite_quantization,
    apply_student_quantization,
    set_quant_seed,
    step_weight_cache,
)
from archlab.data.megatron_mix import AsyncTextStepPrefetcher, MegatronMixWindows
from archlab.data.multimodal import EOS_ID as MM_EOS_ID
from archlab.data.multimodal import AsyncMultimodalPrefetcher, MultimodalPackedDataset
from archlab.data.windows import ManifestStreamWindows, compute_doc_ids, open_windows
from archlab.optimizers.headwise_muon import MasterAdamW, MasterHeadwiseMuon
from archlab.training.expert_placement import SHARD_FORMAT, apply_layout, load_shard_and_layout
from archlab.training.transplant import compute_lr, verify_oss_mount

DEFAULT_DATA = ""
DEFAULT_PRESETS = {
    "inkling2": "matched-1b",
    "inkling2_mm": "mm-r2-q38",
    "looped_moe": "222-b",
    "untied_moe": "r0-222",
    "glm5_loop": "glm5-r1-loop",
}
LIMITE_SYNTHETIC_PATH = "__synthetic__"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _step_mm_indices(
    step: int,
    cur_stage: int,
    accumulation: int,
    mm_ratio: float,
    mm_stage2_ratio: float,
    *,
    has_mm: bool,
) -> set[int]:
    """Return microbatch indices assigned to multimodal batches for a training step."""
    if not has_mm:
        return set()
    cur_mm_ratio = float(mm_stage2_ratio if cur_stage == 2 else mm_ratio)
    if cur_mm_ratio <= 0.0:
        return set()
    if accumulation * cur_mm_ratio >= 0.5:
        n_mm = min(accumulation, max(1, int(round(accumulation * cur_mm_ratio))))
        return {int((j + 0.5) * accumulation / n_mm) for j in range(n_mm)}
    rate = cur_mm_ratio * accumulation
    if int(math.floor((step + 1) * rate + 1e-9)) > int(math.floor(step * rate + 1e-9)):
        return {0}
    return set()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_preset(args: argparse.Namespace) -> str:
    if args.preset:
        return args.preset
    if args.arch == "inkling2" and args.inkling2_preset:
        return args.inkling2_preset
    if args.arch == "looped_moe" and args.looped_preset:
        return args.looped_preset
    if args.arch == "untied_moe" and args.untied_preset:
        return args.untied_preset
    if args.arch == "glm5_loop" and args.glm5_preset:
        return args.glm5_preset
    return DEFAULT_PRESETS.get(args.arch, "")


class _HiddenWrapper(torch.nn.Module):
    """Wrap a causal LM so DDP forward runs only the trunk (`model(x).last_hidden_state`)."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.model(x).last_hidden_state


def _forward_hidden(
    model,
    x: torch.Tensor,
    *,
    arch: str,
    doc_id: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
    input_validity: torch.Tensor | None = None,
    loopweave_step: int | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if arch == "inkling2_mm":
        hidden = model.forward_hidden(
            x,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            position_ids=position_ids,
            doc_id=doc_id,
        )
        return hidden, getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))
    if arch == "limite":
        if isinstance(model, (torch.nn.parallel.DistributedDataParallel, _HiddenWrapper)):
            return model(x), None
        out = model.model(x)
        return out.last_hidden_state, getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))
    if arch == "looped_moe":
        out = (
            model.model(x, doc_id=doc_id, position_ids=position_ids, input_validity=input_validity, loopweave_step=loopweave_step)
            if position_ids is not None
            else model.model(x)
        )
        return out.last_hidden_state, getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))
    out = model.model(x, doc_id=doc_id)
    return out.last_hidden_state, getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))


def _streaming_mtp_loss(
    model: Glm5LoopForCausalLM,
    hidden_states: torch.Tensor,
    target_ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    head_chunk: int,
    normalizer: float,
    compiled: bool,
) -> torch.Tensor | None:
    mtp_layers = getattr(model.model, "mtp_layers", None)
    mtp_weight = float(getattr(model.config, "mtp_loss_weight", 0.0))
    if mtp_layers is None or len(mtp_layers) == 0 or mtp_weight <= 0.0 or hidden_states.shape[1] <= 2:
        return None
    total = None
    h_cur = hidden_states
    for k, mtp in enumerate(mtp_layers):
        shift = k + 1
        if h_cur.shape[1] <= shift or target_ids.shape[1] <= shift:
            break
        embed_ids = target_ids[:, shift - 1 : -1] if shift > 1 else target_ids[:, :-1]
        tok_embed = model.model.embed_tokens(embed_ids)
        h_cur = mtp(h_cur[:, :-1], tok_embed)
        lbl = target_ids[:, shift:]
        m_shift = mask[:, shift:]
        loss_k, _, _ = distillation_head(
            model,
            h_cur,
            None,
            None,
            lbl,
            m_shift,
            alpha=0.0,
            temperature=1.0,
            chunk_size=head_chunk,
            normalizer=normalizer,
            compiled=compiled,
        )
        total = loss_k if total is None else (total + loss_k)
    if total is None:
        return None
    return (mtp_weight / max(1, len(mtp_layers))) * total


def _limite_variant_flops(model: NativeLimiteForCausalLM, args: argparse.Namespace) -> float:
    cfg = model.config
    n = int(args.sequence)
    var = str(args.variant)
    if var in ("normal", "simplicial", "triadic", "hybrid_higher") or var.startswith("hybrid-"):
        schedule = resolve_hybrid_schedule(
            "hybrid-24-interleaved" if var == "hybrid_higher" else var,
            int(cfg.num_hidden_layers),
            tuple(cfg.global_layers),
        )
        feat_dim = int(args.feature_dim) if int(args.feature_dim) > 0 else 16
        return float(
            hybrid_model_flops(
                cfg,
                n,
                schedule,
                short_window=int(args.short_window),
                feature_dim=feat_dim,
                backward=True,
            ).per_token
        )
    # Compressed or expanded TileLang attention conversion on top of intact Limite FFNs/MUDD.
    w = int(cfg.hidden_size)
    layers = int(cfg.num_hidden_layers)
    shared = layers * 3 * w * int(cfg.intermediate_size) + int(cfg.vocab_size) * w
    if cfg.mudd:
        ways = 2 if cfg.mudd_mlp else 1
        shared += sum(ways * int(cfg.mudd_inter) * (w + len(cfg.mudd_tap_idx[str(i)])) for i in cfg.mudd_layers)
    lin_total = 6 * shared
    attn_total = 0.0
    for layer in model.model.layers:
        attn = layer.self_attn
        if hasattr(attn, "q_proj") and hasattr(attn, "kv_down_proj") and hasattr(attn, "kv_up_proj"):
            proj_params = (
                attn.q_proj.weight.numel()
                + attn.kv_down_proj.weight.numel()
                + attn.kv_up_proj.weight.numel()
                + attn.o_proj.weight.numel()
            )
            hq, d = int(attn.num_heads), int(attn.head_dim)
            win = n if attn.is_global else int(attn.window_span)
            lin_total += 6 * proj_params
            attn_total += (12.0 * hq * d * causal_pairs(n, win)) / n
        elif hasattr(attn, "qkv_proj") and not hasattr(attn, "native"):
            proj_params = attn.qkv_proj.weight.numel() + attn.o_proj.weight.numel()
            hq, d = int(attn.num_heads), int(attn.head_dim)
            win = n if attn.is_global else int(attn.window_span)
            lin_total += 6 * proj_params
            attn_total += (12.0 * hq * d * causal_pairs(n, win)) / n
        else:
            nat = attn.native
            proj_params = nat.qkv_proj.weight.numel() + nat.o_proj.weight.numel()
            if var in ("gdn", "kda"):
                lin_total += 6 * proj_params
                attn_total += attn.recurrent.useful_flops_per_token(int(nat.num_heads), backward=True)
            else:
                hq, d = int(nat.num_heads), int(nat.head_dim)
                win = n if var not in ("swa", "hca", "csa") else min(n, int(args.local_window))
                eff_k = min(n, win)
                if var in ("dsa", "csa"):
                    st_k = int(args.sparse_topk) if int(args.sparse_topk) > 0 else 32
                    eff_k = min(n, st_k + (int(args.local_window) if var == "csa" else 0) + max(1, n // max(1, int(args.compression_ratio))))
                elif var == "hca":
                    eff_k = min(n, int(args.local_window) + max(1, n // max(1, int(args.compression_ratio))))
                lin_total += 6 * proj_params
                attn_total += 12.0 * hq * d * min(eff_k, n / 2.0)
    return float(lin_total + attn_total)


def _build_model_and_meta(args: argparse.Namespace, device: torch.device, world: int, rank: int):
    preset = _resolve_preset(args)
    ep_size = world if (args.ep and world > 1 and args.arch in ("inkling2", "inkling2_mm", "untied_moe", "glm5_loop")) else 1
    ep_rank = rank if ep_size > 1 else 0
    feat_dim = int(args.feature_dim) if int(args.feature_dim) > 0 else (16 if args.arch == "limite" else 4)
    ckpt_info = None

    if args.arch == "inkling2_mm":
        model = load_inkling2_mm(
            preset,
            vision_preset=getattr(args, "vision_preset", "vit-base-12l"),
            device=device,
            seed=args.seed,
            ep_size=ep_size,
            ep_rank=ep_rank,
            loop_passes=args.loop_passes,
            loop_controller=args.loop_controller,
            varloop=args.varloop,
            attn_variant=args.variant,
            attn_scope=args.attn_scope,
            short_window=args.short_window,
            simplicial_kernel=args.simplicial_kernel,
            triadic_feature_dim=feat_dim,
            simp_zero_init=args.simp_zero_init,
            gradient_checkpointing=args.grad_checkpoint,
            mtp_loss_weight=float(getattr(args, "mtp_loss_weight", 0.0) or 0.0),
            modality_router_sep=bool(getattr(args, "modality_router_sep", True)),
            async_token_shift=int(getattr(args, "async_token_shift", 0) or 0),
            async_layer_shift=int(getattr(args, "async_layer_shift", 0) or 0),
            async_layers=str(getattr(args, "async_layers", "global") or "global"),
            async_prefix_size=int(getattr(args, "async_prefix_size", 512) or 512),
            sparse_topk=int(getattr(args, "sparse_topk", 64) or 64),
            async_stream_overlap=bool(getattr(args, "async_stream_overlap", False)),
        )
        meta_fn = inkling2_mm_metadata
        vis_frac = 0.25 * float(getattr(args, "mm_ratio", 0.125)) if getattr(args, "mm_data", "") else 0.0
        flops_fn = lambda m: inkling2_mm_model_flops(m, args.sequence, mm_vision_token_fraction=vis_frac, backward=True)  # noqa: E731
    elif args.arch == "inkling2":
        model = load_inkling2(
            preset,
            device=device,
            seed=args.seed,
            ep_size=ep_size,
            ep_rank=ep_rank,
            loop_passes=args.loop_passes,
            loop_controller=args.loop_controller,
            varloop=args.varloop,
            attn_variant=args.variant,
            attn_scope=args.attn_scope,
            short_window=args.short_window,
            simplicial_kernel=args.simplicial_kernel,
            triadic_feature_dim=feat_dim,
            simp_zero_init=args.simp_zero_init,
            matrix_stream=args.matrix_stream,
            matrix_visits=args.matrix_visits,
            visit_gains=args.visit_gains,
            branch_gate=args.branch_gate,
            gradient_checkpointing=args.grad_checkpoint,
            mtp_loss_weight=float(getattr(args, "mtp_loss_weight", 0.0) or 0.0),
            async_token_shift=int(getattr(args, "async_token_shift", 0) or 0),
            async_layer_shift=int(getattr(args, "async_layer_shift", 0) or 0),
            async_layers=str(getattr(args, "async_layers", "global") or "global"),
            async_prefix_size=int(getattr(args, "async_prefix_size", 512) or 512),
            sparse_topk=int(getattr(args, "sparse_topk", 64) or 64),
            async_stream_overlap=bool(getattr(args, "async_stream_overlap", False)),
        )
        if args.init_from:
            ckpt_info = load_inkling2_checkpoint(model, args.init_from)
        meta_fn = inkling2_metadata
        flops_fn = lambda m: inkling2_model_flops(m.config, args.sequence, backward=True)  # noqa: E731
    elif args.arch == "looped_moe":
        model = load_looped_moe(
            preset,
            device=device,
            seed=args.seed,
            loop_weave=args.loop_weave,
            visit_gains=args.visit_gains,
            visit_gain_mode=args.visit_gain_mode,
            reference_numerics=args.reference_numerics,
            branch_gate=args.branch_gate,
            matrix_stream=args.matrix_stream,
            matrix_visits=args.matrix_visits,
            attn_variant=args.variant,
            attn_scope=args.attn_scope,
            short_window=args.short_window,
            simplicial_kernel=args.simplicial_kernel,
            triadic_feature_dim=feat_dim,
            rc_first_history_window=args.rc_first_history_window,
            rc_repeat_history_window=args.rc_repeat_history_window,
        )
        meta_fn = looped_moe_metadata
        flops_fn = lambda m: looped_moe_model_flops(  # noqa: E731
            m.config, args.sequence, backward=True,
            read_calibrated=m.model.layers[m.model.shape["middle_offset"]].self_attn.rc_kda,
        )
    elif args.arch == "untied_moe":
        model = load_untied_moe(
            preset,
            device=device,
            seed=args.seed,
            ep_size=ep_size,
            ep_rank=ep_rank,
            attn_variant=args.variant,
            attn_scope=args.attn_scope,
            short_window=args.short_window,
            simplicial_kernel=args.simplicial_kernel,
            triadic_feature_dim=feat_dim,
        )
        meta_fn = untied_moe_metadata
        flops_fn = lambda m: untied_moe_model_flops(m.config, args.sequence, backward=True)  # noqa: E731
    elif args.arch == "glm5_loop":
        model = load_glm5(
            preset,
            device=device,
            seed=args.seed,
            ep_size=ep_size,
            ep_rank=ep_rank,
            loop_passes=(args.loop_passes if args.loop_passes > 0 else -1),
            sparse_topk=(args.sparse_topk if args.sparse_topk > 0 else 0),
            use_mhc=args.use_mhc,
            use_dsa=args.use_dsa,
            shared_indexer_group_size=(None if args.shared_dsa_indexer else 1),
            num_nextn_predict_layers=(None if args.use_mtp else 0),
            mtp_loss_weight=args.mtp_loss_weight,
            gradient_checkpointing=args.grad_checkpoint,
        )
        meta_fn = glm5_metadata
        flops_fn = lambda m: glm5_model_flops(m.config, args.sequence, backward=True)  # noqa: E731
    elif args.arch == "limite":
        snap = args.model or args.init_from
        if snap and snap != LIMITE_SYNTHETIC_PATH:
            if args.variant in EXPANDED_VARIANTS or args.variant in COMPRESSED_VARIANTS:
                from archlab.architectures.limite import native_load_model as load_native_limite

                model = load_native_limite(snap, device=device, verify_weights=False, config_overrides={"use_tilelang_fused_ops": True})
                replace_expanded_limite_attention(
                    model,
                    args.variant,
                    short_window=args.short_window,
                    feature_dim=feat_dim,
                    seed=args.seed,
                    backend="tilelang",
                    simplicial_kernel=args.simplicial_kernel,
                    compression_ratio=args.compression_ratio,
                    sparse_topk=(int(args.sparse_topk) if int(args.sparse_topk) > 0 else 32),
                    local_window=args.local_window,
                )
            else:
                topo = "hybrid-24-interleaved" if args.variant == "hybrid_higher" else args.variant
                model = load_hybrid_limite(
                    snap,
                    topo,
                    short_window=args.short_window,
                    feature_dim=feat_dim,
                    seed=args.seed,
                    device=device,
                    backend="tilelang",
                    simplicial_kernel=args.simplicial_kernel,
                    precision="bf16",
                    use_tilelang_fused_ops=True,
                )
        else:
            vocab = 50304 if not args.qualify else 1024
            win = min(512, max(128, args.sequence // 2))
            lc = NativeLimiteConfig(
                hidden_size=512,
                intermediate_size=1024,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=128,
                vocab_size=vocab,
                max_position_embeddings=max(2048, args.sequence),
                sliding_window=win + 1,
                _serialized_sliding_window=win,
                sliding_window_pattern=4,
                global_layers=[3, 7],
                layer_types=[("full_attention" if i in (3, 7) else "sliding_attention") for i in range(8)],
                attention_softmax_scale=128**-0.5,
                global_nope=True,
                rope_theta=10000.0,
                rope_base_local=10000.0,
                rope_n_pairs=64,
                ve_layers=[0, 7],
                ve_stored_heads=2,
                ve_dim=128,
                ve_gate_channels=32,
                ve_gate_scale=2.0,
                xsa=True,
                xsa_layers=list(range(8)),
                xsa_normalize_eps=1e-4,
                attn_gate_channels=12,
                attn_gate_scale=2.0,
                mudd=False,
                mudd_layers=[],
                mudd_tap_idx={},
                softcap_logits={"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"},
                lm_head_precision_mode="oracle_exact",
                use_cache=False,
                use_return_dict=True,
                _attn_implementation="sdpa",
                attention_dropout=0.0,
                use_tilelang_fused_ops=True,
            )
            model = NativeLimiteForCausalLM(lc).to(device=device, dtype=torch.bfloat16)
            replace_expanded_limite_attention(
                model,
                args.variant,
                short_window=args.short_window,
                feature_dim=feat_dim,
                seed=args.seed,
                backend="tilelang",
                simplicial_kernel=args.simplicial_kernel,
                compression_ratio=args.compression_ratio,
                sparse_topk=(int(args.sparse_topk) if int(args.sparse_topk) > 0 else 32),
                local_window=args.local_window,
            )
        meta_fn = lambda m: (hybrid_metadata(m) if hasattr(m, "hybrid_schedule") else {"format": "archlab-limite-expanded-v1", "variant": getattr(m, "archlab_variant", args.variant), "parameters": sum(p.numel() for p in m.parameters()), "compensation_parameters": 0})  # noqa: E731
        flops_fn = lambda m: _limite_variant_flops(m, args)  # noqa: E731
    else:
        raise ValueError(f"unsupported arch: {args.arch}")

    set_quant_seed(args.seed, rank)
    set_comm_seed(args.seed)
    eff_trunk = (
        ("moe_only" if args.arch in ("inkling2", "inkling2_mm", "looped_moe", "untied_moe", "glm5_loop") else "all")
        if args.quantize_trunk == "auto"
        else args.quantize_trunk
    )
    if args.arch == "limite":
        quant_info = apply_limite_quantization(
            model,
            args.precision,
            fp4_tail_layers=(8 if args.fp4_tail_layers < 0 else args.fp4_tail_layers),
            use_sr=not args.no_sr,
            use_4over6=not args.no_4over6,
        )
    else:
        quant_info = apply_student_quantization(
            model,
            args.precision,
            fp4_tail_layers=args.fp4_tail_layers,
            use_sr=not args.no_sr,
            use_4over6=not args.no_4over6,
            comm_quant=(not args.no_comm_quant) and (ep_size > 1),
            use_rht_comm=not args.no_rht_comm,
            quantize_trunk=eff_trunk,
            quantize_vision=bool(getattr(args, "quantize_vision", False)),
        )
    arch_meta = meta_fn(model)
    if ckpt_info is not None:
        arch_meta["pretrained_checkpoint"] = ckpt_info
    return model, arch_meta, quant_info, float(flops_fn(model))


def _build_optimizer(model, args: argparse.Namespace):
    if args.optimizer == "headwise_muon":
        return MasterHeadwiseMuon(
            model,
            lr=args.lr,
            weight_decay=args.weight_decay,
            muon_lr=args.muon_lr,
            momentum=args.muon_momentum,
            update_rms=args.muon_update_rms,
            muon_experts=args.muon_experts,
            vit_lr_mult=float(getattr(args, "vit_lr_mult", 0.1)),
            ns_dtype=str(getattr(args, "muon_ns_dtype", "bf16")),
            grad_clip=args.grad_clip,
            zero1=bool(getattr(args, "zero1", False)),
        )
    return MasterAdamW(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        vit_lr_mult=float(getattr(args, "vit_lr_mult", 1.0)),
        grad_clip=args.grad_clip,
        accumulate_fp32=args.fp32_grad_accumulation,
        zero1=bool(getattr(args, "zero1", False)),
    )


def _prepare_training_state(model, args: argparse.Namespace, rank: int, world: int):
    ckpt_load = args.ckpt_load
    if not ckpt_load and getattr(args, "resume", False) and getattr(args, "checkpoint_dir", ""):
        latest = Path(args.checkpoint_dir) / "latest.json"
        if latest.is_file():
            ckpt_load = str(json.loads(latest.read_text(encoding="utf-8")).get("step_dir", ""))
    state, placement = load_shard_and_layout(ckpt_load, args.expert_placement, model, rank, world)
    if placement is not None:
        apply_layout(model, placement, fresh_weights=state is None)
    if state is not None:
        model.load_state_dict(state["model"])
    optimizer = None if args.eval_megatron_checkpoint else _build_optimizer(model, args)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
    mm_state = state.get("mm_state") if isinstance(state, dict) else None
    return optimizer, int(state["step"]) if state is not None else 0, placement, mm_state


_NVML_HANDLES: dict[int, object] = {}


def _read_nvml_telemetry(local_rank: int) -> dict[str, object]:
    """Read GPU SM clock, temperature, and power via NVML without failing training if unavailable."""
    try:
        if local_rank not in _NVML_HANDLES:
            import pynvml

            pynvml.nvmlInit()
            bus_id = None
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(local_rank)
                bus_id = getattr(props, "pci_bus_id", None)
            _NVML_HANDLES[local_rank] = (
                pynvml,
                pynvml.nvmlDeviceGetHandleByIndex(int(local_rank)),
                bus_id,
            )
        pynvml, handle, _ = _NVML_HANDLES[local_rank]
        sm_mhz = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        return {"gpu_sm_mhz": sm_mhz, "gpu_temp_c": temp_c, "gpu_power_w": round(power_w, 1)}
    except Exception:
        return {}


def _setup_dist() -> tuple[int, int, int, torch.device]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        return rank, world, local_rank, torch.device("cuda", local_rank)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return 0, 1, 0, dev


def _prune_old_checkpoints(ckpt_dir: Path, keep_last: int, milestones: set[int]) -> None:
    if keep_last <= 0:
        return
    step_dirs = []
    for p in ckpt_dir.glob("step_*"):
        tail = p.name[len("step_") :]
        if tail.isdigit() and p.is_dir():
            step_dirs.append((int(tail), p))
    step_dirs.sort()
    non_milestones = [(s, p) for s, p in step_dirs if s not in milestones]
    if len(non_milestones) <= keep_last:
        return
    import shutil

    for _s, p in non_milestones[:-keep_last]:
        shutil.rmtree(p, ignore_errors=True)


def _finalize_checkpoint_dir(
    ckpt_dir: Path, step: int, keep_last: int, milestones: set[int], rank: int, world: int
) -> None:
    step_dir = ckpt_dir / f"step_{step:06d}"
    if rank == 0:
        _write_json(ckpt_dir / "latest.json", {"step": int(step), "step_dir": str(step_dir)})
        if keep_last > 0:
            _prune_old_checkpoints(ckpt_dir, keep_last, milestones)
    if world > 1:
        dist.barrier()


def _save_checkpoint(
    ckpt_dir: Path,
    step: int,
    rank: int,
    world: int,
    model,
    optimizer,
    args: argparse.Namespace,
    expert_placement: dict | None = None,
    mm_state: dict | None = None,
) -> Path:
    verify_oss_mount(ckpt_dir)
    step_dir = ckpt_dir / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    target = step_dir / f"state_rank{rank}.pt"
    tmp = step_dir / f"state_rank{rank}.pt.tmp.{os.getpid()}"
    payload = {
        "format": SHARD_FORMAT,
        "step": step,
        "rank": rank,
        "world": world,
        "arch": args.arch,
        "preset": _resolve_preset(args),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "expert_placement": expert_placement,
        "mm_state": mm_state,
        "args": vars(args),
    }
    torch.save(payload, tmp)
    tmp.replace(target)
    if world > 1:
        dist.barrier()
    return step_dir


def _run_qualify(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    torch.manual_seed(args.seed)
    prev_seq = args.sequence
    args.sequence = min(256, max(64, int(args.sequence)))
    if not args.preset and args.arch == "inkling2":
        args.preset = "r0-loop"
    elif not args.preset and args.arch == "inkling2_mm":
        args.preset = "r0-loop"
    elif not args.preset and args.arch == "looped_moe":
        args.preset = "111-a"
    elif not args.preset and args.arch == "untied_moe":
        args.preset = "r0-222"
    elif not args.preset and args.arch == "glm5_loop":
        args.preset = "glm5-r1-small"
    elif args.arch == "limite" and not args.model:
        args.model = LIMITE_SYNTHETIC_PATH

    args.ep = False
    model, arch_meta, quant_info, flops_per_tok = _build_model_and_meta(args, device, 1, 0)
    model.train()
    optimizer = _build_optimizer(model, args)
    vocab = int(getattr(model, "logit_valid_vocab", getattr(model.config, "vocab_size", 1024)))
    vocab = min(vocab, 1024)
    before_param = next(p.detach().clone() for p in model.parameters() if p.requires_grad)

    losses = []
    for _step in range(2):
        optimizer.zero_grad()
        x = torch.randint(0, vocab, (2, args.sequence), device=device)
        y = torch.randint(0, vocab, (2, args.sequence), device=device)
        m = torch.ones((2, args.sequence), device=device, dtype=torch.float32)
        extra_fwd: dict[str, object] = {}
        if args.arch == "inkling2_mm":
            img_tok = int(getattr(model, "image_token_id", 248056))
            x[:, :4] = img_tok
            m[:, :4] = 0.0
            extra_fwd["pixel_values"] = torch.randn((8, 40, 40, 3), device=device, dtype=torch.bfloat16)
            extra_fwd["image_grid_thw"] = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)
        doc_id = compute_doc_ids(x, eot_token_id=int(getattr(model.config, "eos_token_id", 50256))) if args.doc_mask else None
        with step_weight_cache():
            h, aux = _forward_hidden(model, x, arch=args.arch, doc_id=doc_id, **extra_fwd)
            loss, ce, _ = distillation_head(
                model,
                h,
                None,
                None,
                y,
                m,
                alpha=0.0,
                chunk_size=min(128, args.head_chunk),
                compiled=args.compile_head,
            )
            if aux is not None:
                loss = loss + aux / m.sum()
            if getattr(model.model, "mtp_layers", None) is not None and float(getattr(model.config, "mtp_loss_weight", 0.0)) > 0.0:
                mtp_loss = _streaming_mtp_loss(
                    model,
                    h,
                    y,
                    m,
                    head_chunk=min(128, args.head_chunk),
                    normalizer=float(m.sum().item()),
                    compiled=args.compile_head,
                )
                if mtp_loss is not None:
                    loss = loss + mtp_loss
            loss.backward()
        grad_norm = optimizer.step(args.lr)
        if args.arch != "limite":
            update_router_biases(model)
        assert torch.isfinite(loss) and torch.isfinite(grad_norm), "non-finite loss or grad norm during qualify"
        losses.append(float(ce.item()))

    after_param = next(p.detach() for p in model.parameters() if p.requires_grad)
    delta_norm = float((after_param.float() - before_param.float()).norm().item())
    args.sequence = prev_seq
    receipt = {
        "status": "qualified",
        "arch": args.arch,
        "preset": _resolve_preset(args),
        "variant": args.variant,
        "precision": args.precision,
        "optimizer": args.optimizer,
        "device": str(device),
        "losses": losses,
        "param_delta_norm": delta_norm,
        "flops_per_token": flops_per_tok,
        "quantization": quant_info,
        "architecture": arch_meta,
    }
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=["limite", "inkling2", "inkling2_mm", "looped_moe", "untied_moe", "glm5_loop"], default="looped_moe")
    p.add_argument("--vision-preset", default="vit-base-12l")
    p.add_argument("--mm-data", default="")
    p.add_argument("--mm-ratio", type=float, default=0.125)
    p.add_argument("--mm-stage2-ratio", type=float, default=0.25)
    p.add_argument("--stage2-start-frac", type=float, default=0.80)
    p.add_argument("--quantize-vision", action="store_true")
    p.add_argument("--modality-router-sep", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--preset", default="")
    p.add_argument("--inkling2-preset", default="")
    p.add_argument("--looped-preset", default="")
    p.add_argument("--untied-preset", default="")
    p.add_argument("--glm5-preset", default="")
    p.add_argument("--model", default="")
    p.add_argument("--init-from", default="")
    p.add_argument("--variant", default="normal")
    p.add_argument("--short-window", type=int, default=4)
    p.add_argument("--feature-dim", type=int, default=0)
    p.add_argument("--simplicial-kernel", choices=["joint", "key_owned"], default="key_owned")
    p.add_argument("--attn-scope", choices=["global", "local", "all"], default="global")
    p.add_argument("--simp-zero-init", action="store_true")
    p.add_argument("--compression-ratio", type=int, default=4)
    p.add_argument("--sparse-topk", type=int, default=0)
    p.add_argument("--local-window", type=int, default=64)
    p.add_argument("--async-token-shift", type=int, default=0)
    p.add_argument("--async-layer-shift", type=int, default=0)
    p.add_argument("--async-layers", default="global")
    p.add_argument("--async-prefix-size", type=int, default=512)
    p.add_argument("--async-stream-overlap", action="store_true")
    p.add_argument("--rc-first-history-window", type=int, default=4096)
    p.add_argument("--rc-repeat-history-window", type=int, default=64)

    p.add_argument("--loop-controller", choices=["auto", "scalar", "rank64", "cross_pass"], default="auto")
    p.add_argument("--varloop", action="store_true")
    p.add_argument("--loop-passes", type=int, default=0)
    p.add_argument("--loop-weave", choices=["none", "edc", "gated_fast"], default="none")
    p.add_argument("--visit-gains", action="store_true")
    p.add_argument("--visit-gain-mode", choices=["per_visit", "shared"], default="per_visit")
    p.add_argument("--reference-numerics", action="store_true", help="Preserve reference LoopedSparseMoe BF16 rounding")
    p.add_argument("--branch-gate", type=float, default=1.0)
    p.add_argument("--matrix-stream", choices=["none", "stack"], default="none")
    p.add_argument("--matrix-visits", choices=["all", "first"], default="all")
    p.add_argument("--grad-checkpoint", action="store_true")

    p.add_argument("--use-dsa", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shared-dsa-indexer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-mhc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-mtp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mtp-loss-weight", type=float, default=None)

    p.add_argument("--precision", choices=["bf16", "mxfp8", "nvfp4-4bit", "nvfp4-4bit-bwd", "nvfp4-naive"], default="nvfp4-4bit")
    p.add_argument("--quantize-trunk", choices=["auto", "all", "moe_only", "paper_hybrid"], default="auto")
    p.add_argument("--fp4-tail-layers", type=int, default=-1)
    p.add_argument("--no-sr", action="store_true")
    p.add_argument("--no-4over6", action="store_true")
    p.add_argument("--no-comm-quant", action="store_true")
    p.add_argument("--no-rht-comm", action="store_true")
    p.add_argument("--ep", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--expert-placement", metavar="JSON|canonical",
                   help="Native Inkling EP layout. Defaults to the saved layout on resume and canonical on fresh runs.")

    p.add_argument("--optimizer", choices=["adamw", "headwise_muon"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-update-rms", type=float, default=0.18)
    p.add_argument("--muon-experts", action="store_true")
    p.add_argument("--vit-lr-mult", type=float, default=0.1)
    p.add_argument("--muon-ns-dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--zero1", action="store_true", help="Shard FP32 masters/optimizer states across DP ranks (requires --no-ep)")
    p.add_argument("--router-gamma", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--schedule", choices=["wsd", "cosine", "constant"], default="wsd")
    p.add_argument("--lr-warmup-steps", type=int, help="Explicit cosine warmup with a zero learning rate at update zero")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--fp32-grad-accumulation", action="store_true", help="Accumulate AdamW microbatch gradients in FP32 on one device")

    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--data-seed", type=int, help="Training data order seed (defaults to the model seed, or 0 for TrainNova)")
    p.add_argument("--stream-contract", choices=["cyclic", "trainnova"], default="cyclic",
                   help="TrainNova uses finite, sequential, document-isolated manifest streams")
    p.add_argument("--val-split", default="final")
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--sequence", type=int, default=2048)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--stop-after", type=int, help="Limit updates in this invocation while retaining the full learning-rate schedule")
    p.add_argument("--doc-mask", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-head", action="store_true")
    p.add_argument("--head-chunk", type=int, default=32768)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--telemetry-every", type=int, default=10)
    p.add_argument("--warmup-measure-steps", type=int, default=2)
    p.add_argument("--target-mfu", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--output", default="")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--ckpt-load", default="")
    p.add_argument("--resume", action="store_true", help="Resume from latest.json inside --checkpoint-dir when --ckpt-load is unset")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--milestone-steps", default="", help="Comma-separated checkpoint step numbers exempt from pruning")
    p.add_argument("--eval-megatron-checkpoint", help="Evaluate a frozen TrainNova iter_<step> directory without training")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--qualify", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    try:
        soft_lim, hard_lim = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_lim = min(65536, hard_lim) if hard_lim > 0 else 65536
        if soft_lim < target_lim:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_lim, hard_lim))
    except (ValueError, OSError):
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.zero1 and args.ep:
        parser.error("--zero1 requires --no-ep")
    if args.expert_placement not in (None, "canonical") and (args.arch != "inkling2" or not args.ep or args.qualify):
        parser.error("--expert-placement requires native Inkling expert-parallel training")
    if args.stop_after is not None and not 0 < args.stop_after <= args.steps:
        parser.error("--stop-after must be in [1, --steps]")
    if args.lr_warmup_steps is not None and (args.schedule != "cosine" or not 0 <= args.lr_warmup_steps < args.steps):
        parser.error("--lr-warmup-steps requires cosine and fewer warmup than training steps")
    if args.fp32_grad_accumulation and (args.optimizer != "adamw" or int(os.environ.get("WORLD_SIZE", "1")) != 1):
        parser.error("--fp32-grad-accumulation requires AdamW on one device")
    if (args.reference_numerics or args.visit_gain_mode != "per_visit") and args.arch != "looped_moe":
        parser.error("--reference-numerics and --visit-gain-mode apply to looped_moe")
    packed_stream = args.stream_contract == "trainnova"
    if args.variant in READ_CALIBRATED_VARIANTS and (
        args.arch != "looped_moe" or args.precision != "bf16" or args.eval_megatron_checkpoint
    ):
        parser.error("KDA-RC variants require looped_moe BF16 and native arch weights")
    if args.eval_megatron_checkpoint and (
        not packed_stream or not args.reference_numerics or args.precision != "bf16"
        or args.ckpt_load or args.checkpoint_dir or args.qualify or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        parser.error("--eval-megatron-checkpoint requires a single-device BF16 TrainNova reference run without checkpoint writes")
    if args.data_seed is None:
        args.data_seed = 0 if packed_stream else args.seed
    if packed_stream and (args.arch != "looped_moe" or args.data_seed != 0 or args.max_rows):
        raise ValueError("TrainNova streams require looped_moe, a data seed of 0, and the full manifest splits")
    if args.model and not args.init_from:
        args.init_from = args.model
    wall_t0 = time.perf_counter()
    rank, world, local_rank, device = _setup_dist()
    mm_prefetcher: AsyncMultimodalPrefetcher | None = None
    text_prefetcher: AsyncTextStepPrefetcher | None = None
    try:
        if args.qualify:
            _run_qualify(args, device)
            return

        if not args.output:
            raise ValueError("--output is required when not running --qualify")
        output = Path(args.output)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        ckpt_dir = Path(args.checkpoint_dir) if (args.checkpoint_dir and not args.no_checkpoint) else None
        if ckpt_dir is not None and rank == 0:
            verify_oss_mount(ckpt_dir)

        if rank == 0:
            train = open_windows(args.data, "train", args.sequence, seed=args.data_seed, max_rows=args.max_rows, val_split=args.val_split)
            validation = open_windows(args.data, "validation", args.sequence, seed=0, max_rows=args.max_rows, val_split=args.val_split)
        if world > 1:
            dist.barrier()
        if rank != 0:
            train = open_windows(args.data, "train", args.sequence, seed=args.data_seed, max_rows=args.max_rows, val_split=args.val_split)
            validation = open_windows(args.data, "validation", args.sequence, seed=0, max_rows=args.max_rows, val_split=args.val_split)
        train.assert_disjoint(validation)
        if packed_stream and not (isinstance(train, ManifestStreamWindows) and isinstance(validation, ManifestStreamWindows)):
            raise ValueError("TrainNova streams require a manifest-pinned token stream")

        def load_batch(windows, indices, *, stage: int | None = None):
            if packed_stream:
                return windows.packed_batch(indices, device)
            if stage is not None and hasattr(windows, "domains"):
                x, y, mask = windows.batch(indices, device, stage=stage)
            else:
                x, y, mask = windows.batch(indices, device)
            eot_id = int(getattr(windows, "eos_token_id", 50256))
            return x, y, mask, {"doc_id": compute_doc_ids(x, eot_token_id=eot_id) if args.doc_mask else None}

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        model, arch_meta, quant_info, flops_per_tok = _build_model_and_meta(args, device, world, rank)
        if args.compile and args.arch == "limite":
            torch._dynamo.config.recompile_limit = 128
            torch._dynamo.config.accumulated_recompile_limit = 256
            compile_limite_blocks(model, backend=TORCH_COMPILE_BACKEND)

        wrapper = model
        is_moe_arch = args.arch in ("inkling2", "inkling2_mm", "looped_moe", "untied_moe", "glm5_loop")
        if world > 1 and not is_moe_arch:
            wrapper = torch.nn.parallel.DistributedDataParallel(
                _HiddenWrapper(model),
                device_ids=[local_rank],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )

        optimizer, begin_step, placement, mm_state = _prepare_training_state(model, args, rank, world)
        if placement is not None:
            arch_meta["expert_placement"] = {"format": placement["format"], "sha256": placement["sha256"]}
        seen_tokens, supervised_tokens = 0, 0
        mm_val_batches: list = []
        mm_receipt: dict[str, object] | None = None
        if args.arch == "inkling2_mm" and getattr(args, "mm_data", ""):
            mm_train_ds = MultimodalPackedDataset(
                args.mm_data,
                "train",
                args.sequence,
                seed=int(args.data_seed) + 17,
                rank=rank,
                world=world,
                start_step=begin_step,
            )
            if mm_state is not None:
                mm_train_ds.load_state_dict(mm_state)
            mm_receipt = mm_train_ds.receipt()
            mm_prefetcher = AsyncMultimodalPrefetcher(mm_train_ds, args.microbatch, prefetch=4, device=device)
            mm_val_ds = MultimodalPackedDataset(
                args.mm_data,
                "validation",
                args.sequence,
                seed=0,
                rank=rank,
                world=world,
            )
            mm_val_batches = mm_val_ds.cached_val_batches(args.microbatch, max(1, min(8, args.eval_batches)), device)

        # Build chunk metadata (<= 256M elems per chunk) with up to 2 ping-pong buffers per dtype + EP list.
        ep_active = is_moe_arch and getattr(model.config, "ep_size", 1) == world and world > 1
        ddp_buckets: list[tuple[list[torch.nn.Parameter], int, torch.dtype]] = []
        ddp_flats: dict[torch.dtype, list[torch.Tensor]] = {}
        ep_params: list[torch.nn.Parameter] = []
        max_bucket_elems = 256 * 1024 * 1024
        if world > 1 and is_moe_arch:
            rep_by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                if getattr(p, "_is_ep_expert", False) and ep_active:
                    ep_params.append(p)
                else:
                    rep_by_dtype.setdefault(p.dtype, []).append(p)
            for dt, plist in rep_by_dtype.items():
                cur_ps: list[torch.nn.Parameter] = []
                cur_sz = 0
                chunks: list[tuple[list[torch.nn.Parameter], int]] = []
                for p in plist:
                    sz = p.numel()
                    if cur_ps and cur_sz + sz > max_bucket_elems:
                        chunks.append((cur_ps, cur_sz))
                        cur_ps, cur_sz = [], 0
                    cur_ps.append(p)
                    cur_sz += sz
                if cur_ps:
                    chunks.append((cur_ps, cur_sz))
                max_sz = max(c_sz for _, c_sz in chunks)
                ddp_flats[dt] = [torch.empty(max_sz, device=device, dtype=dt) for _ in range(min(2, len(chunks)))]
                for c_ps, c_sz in chunks:
                    ddp_buckets.append((c_ps, c_sz, dt))

        tokens_per_step = world * args.microbatch * args.accumulation * args.sequence
        eval_history: list[dict[str, object]] = []

        @torch.no_grad()
        def evaluate(step: int) -> dict[str, object]:
            model.eval()
            totals = torch.zeros(2, device=device, dtype=torch.float64)
            global_microbatch = world * args.microbatch
            if packed_stream:
                full_batches = math.ceil(len(validation.windows) / global_microbatch)
                n_val = min(args.eval_batches or full_batches, full_batches)
            else:
                n_val = max(1, min(args.eval_batches, len(validation.windows) // global_microbatch))
            for vb in range(n_val):
                base = (vb * world + rank) * args.microbatch
                x, y, mask, packed = load_batch(validation, range(base, base + args.microbatch))
                h, _ = _forward_hidden(model, x, arch=args.arch, loopweave_step=max(1, step), **packed)
                _, ce, _ = distillation_head_losses(
                    model,
                    h,
                    None,
                    None,
                    y,
                    mask,
                    alpha=0.0,
                    chunk_size=args.head_chunk,
                    normalizer=1.0,
                )
                totals += torch.stack((ce.double(), mask.sum().double()))
            if world > 1:
                dist.all_reduce(totals)
            res = {
                "step": step,
                "ce": float((totals[0] / totals[1].clamp_min(1.0)).item()),
                "supervised_tokens": int(totals[1].item()),
            }
            if mm_val_batches:
                mm_totals = torch.zeros(2, device=device, dtype=torch.float64)
                for x_t, y_t, m_t, px_t, grid_t, nb in mm_val_batches:
                    x_v = x_t.to(device=device, non_blocking=nb)
                    y_v = y_t.to(device=device, non_blocking=nb)
                    m_v = m_t.to(device=device, non_blocking=nb)
                    px_v = px_t.to(device=device, non_blocking=nb)
                    doc_v = compute_doc_ids(x_v, eot_token_id=MM_EOS_ID)
                    h_v, _ = _forward_hidden(
                        model, x_v, arch=args.arch, doc_id=doc_v, pixel_values=px_v, image_grid_thw=grid_t
                    )
                    _, mm_ce, _ = distillation_head_losses(
                        model, h_v, None, None, y_v, m_v, alpha=0.0, chunk_size=args.head_chunk, normalizer=1.0
                    )
                    mm_totals += torch.stack((mm_ce.double(), m_v.sum().double()))
                if world > 1:
                    dist.all_reduce(mm_totals)
                res["mm_ce"] = float((mm_totals[0] / mm_totals[1].clamp_min(1.0)).item())
                res["mm_supervised_tokens"] = int(mm_totals[1].item())
            model.train()
            if rank == 0:
                print(json.dumps({"event": "validation", **res}), flush=True)
            eval_history.append(res)
            return res

        if rank == 0:
            _write_json(
                output / "config.json",
                {
                    "format": "archlab-pretrain-v1",
                    "args": vars(args),
                    "preset": _resolve_preset(args),
                    "world_size": world,
                    "flops_per_token": flops_per_tok,
                    "quantization": quant_info,
                    "architecture": arch_meta,
                    "train": train.receipt(),
                    "validation": validation.receipt(),
                    "multimodal": mm_receipt,
                    "backend": TORCH_COMPILE_BACKEND,
                },
            )

        if args.eval_megatron_checkpoint:
            from archlab.megatron.looped_moe import load_looped_moe_checkpoint

            checkpoint = load_looped_moe_checkpoint(model, args.eval_megatron_checkpoint)
            start = time.perf_counter()
            with step_weight_cache():
                metrics = evaluate(int(checkpoint["step"]))
            result = {
                "status": "evaluated",
                "checkpoint": checkpoint,
                "parameters": sum(p.numel() for p in model.parameters()),
                "evaluation_seconds": time.perf_counter() - start,
                **metrics,
            }
            _write_json(output / "CHECKPOINT_EVAL.json", result)
            return

        if args.resume:
            planned_end_step = int(args.steps)
            end_step = int(args.stop_after) if args.stop_after is not None else planned_end_step
            if begin_step >= end_step:
                raise ValueError(f"Checkpoint already at step {begin_step} >= target end_step {end_step}")
        else:
            planned_end_step = begin_step + args.steps
            end_step = begin_step + (args.stop_after if args.stop_after is not None else args.steps)
        if packed_stream and planned_end_step > math.ceil(train.input_tokens / tokens_per_step):
            raise ValueError("planned run exceeds the finite manifest stream")
        stage2_start_step = int(round(float(getattr(args, "stage2_start_frac", 0.80)) * planned_end_step))
        if hasattr(train, "stage2_start_window"):
            train.stage2_start_window = stage2_start_step * args.accumulation * args.microbatch * world
        measured_seconds = 0.0
        measured_tokens = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        milestones = {int(s.strip()) for s in str(getattr(args, "milestone_steps", "")).split(",") if s.strip()}
        fixed_mask_windows = (not packed_stream) and (mm_prefetcher is None) and hasattr(train, "total_windows") and (
            hasattr(train, "shard_windows") or hasattr(train, "domains")
        )
        if not packed_stream and isinstance(train, MegatronMixWindows) and begin_step < end_step:
            text_prefetcher = AsyncTextStepPrefetcher(
                train,
                begin_step,
                end_step,
                args.accumulation,
                args.microbatch,
                world,
                rank,
                stage2_start_step,
                lambda s, st: _step_mm_indices(
                    s, st, args.accumulation, args.mm_ratio, args.mm_stage2_ratio, has_mm=mm_prefetcher is not None
                ),
                device=device,
            )
        with step_weight_cache():
            evaluate(begin_step)
            log_path = output / f"metrics-rank{rank}.jsonl"
            with log_path.open("a", encoding="utf-8") as log_f:
                for step in range(begin_step, end_step):
                    if device.type == "cuda" and step == begin_step:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    optimizer.zero_grad()

                    cur_stage = 2 if step >= stage2_start_step else 1
                    mm_indices = _step_mm_indices(
                        step, cur_stage, args.accumulation, args.mm_ratio, args.mm_stage2_ratio, has_mm=mm_prefetcher is not None
                    )
                    step_text_batches = (
                        text_prefetcher.next_step(step, device, doc_mask=args.doc_mask)
                        if text_prefetcher is not None
                        else None
                    )

                    batches = []
                    is_mm_batch: list[bool] = []
                    if fixed_mask_windows:
                        for micro in range(args.accumulation):
                            if step_text_batches is not None:
                                batches.append(step_text_batches[micro])
                            else:
                                base = (step * args.accumulation + micro) * args.microbatch * world + rank * args.microbatch
                                batches.append(load_batch(train, range(base, base + args.microbatch), stage=cur_stage))
                            is_mm_batch.append(False)
                        count_val = tokens_per_step
                        normalizer = args.microbatch * args.accumulation * args.sequence
                    else:
                        tok_count = torch.zeros((), device=device, dtype=torch.float32)
                        for micro in range(args.accumulation):
                            if micro in mm_indices and mm_prefetcher is not None:
                                b = mm_prefetcher.next_batch(device)
                                is_mm_batch.append(True)
                            else:
                                if step_text_batches is not None:
                                    b = step_text_batches[micro]
                                else:
                                    base = (step * args.accumulation + micro) * args.microbatch * world + rank * args.microbatch
                                    b = load_batch(train, range(base, base + args.microbatch), stage=cur_stage)
                                is_mm_batch.append(False)
                            batches.append(b)
                            tok_count += b[2].sum()
                        if world > 1:
                            dist.all_reduce(tok_count)
                        count_val = int(tok_count.item())
                        normalizer = max(1, count_val) / world
                    step_loss = torch.zeros(6 if mm_prefetcher is not None else 2, device=device, dtype=torch.float32)

                    for micro, ((x, y, mask, packed), is_mm) in enumerate(zip(batches, is_mm_batch, strict=True)):
                        no_sync_ctx = (
                            wrapper.no_sync()
                            if (not is_moe_arch and world > 1 and micro < args.accumulation - 1)
                            else contextlib.nullcontext()
                        )
                        with no_sync_ctx:
                            h, aux = _forward_hidden(wrapper, x, arch=args.arch, loopweave_step=step + 1, **packed)
                            loss, ce, _ = distillation_head(
                                model,
                                h,
                                None,
                                None,
                                y,
                                mask,
                                alpha=0.0,
                                chunk_size=args.head_chunk,
                                normalizer=normalizer,
                                compiled=args.compile_head,
                            )
                            if aux is not None:
                                loss = loss + aux / normalizer
                            if getattr(model.model, "mtp_layers", None) is not None and float(getattr(model.config, "mtp_loss_weight", 0.0)) > 0.0:
                                mtp_loss = _streaming_mtp_loss(
                                    model,
                                    h,
                                    y,
                                    mask,
                                    head_chunk=args.head_chunk,
                                    normalizer=normalizer,
                                    compiled=args.compile_head,
                                )
                                if mtp_loss is not None:
                                    loss = loss + mtp_loss
                            loss.backward()
                            if mm_prefetcher is not None:
                                sup_m = mask.sum().detach()
                                step_loss += torch.stack((
                                    loss.detach(),
                                    ce,
                                    ce if not is_mm else ce.new_zeros(()),
                                    sup_m if not is_mm else sup_m.new_zeros(()),
                                    ce if is_mm else ce.new_zeros(()),
                                    sup_m if is_mm else sup_m.new_zeros(()),
                                ))
                            else:
                                step_loss += torch.stack((loss.detach(), ce))

                    if world > 1 and is_moe_arch:
                        ep_g = []
                        for p in ep_params:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)
                            else:
                                ep_g.append(p.grad)
                        if ep_g:
                            torch._foreach_mul_(ep_g, 1.0 / world)
                        in_flight: dict[tuple[torch.dtype, int], tuple[object, list[torch.Tensor], list[torch.Tensor]]] = {}
                        dtype_chunk_idx: dict[torch.dtype, int] = {}
                        for plist, c_sz, dt in ddp_buckets:
                            ci = dtype_chunk_idx.get(dt, 0)
                            dtype_chunk_idx[dt] = ci + 1
                            pool = ddp_flats[dt]
                            slot = (dt, ci % len(pool))
                            if slot in in_flight:
                                handle, prev_grads, prev_views = in_flight.pop(slot)
                                handle.wait()
                                torch._foreach_copy_(prev_grads, prev_views)
                            flat_slice = pool[slot[1]][:c_sz]
                            src_p, dst_p, all_grads, views = [], [], [], []
                            off = 0
                            for p in plist:
                                sz = p.numel()
                                v = flat_slice[off : off + sz].view_as(p)
                                off += sz
                                views.append(v)
                                if p.grad is None:
                                    v.zero_()
                                    p.grad = torch.empty_like(p)
                                else:
                                    src_p.append(p.grad)
                                    dst_p.append(v)
                                all_grads.append(p.grad)
                            if src_p:
                                torch._foreach_copy_(dst_p, src_p)
                            handle = dist.all_reduce(flat_slice, op=dist.ReduceOp.AVG, async_op=True)
                            in_flight[slot] = (handle, all_grads, views)
                        for handle, prev_grads, prev_views in in_flight.values():
                            handle.wait()
                            torch._foreach_copy_(prev_grads, prev_views)

                    want_telem = args.telemetry_every > 0 and ((step + 1) % args.telemetry_every == 0 or (step + 1) == end_step)
                    vit_gn_val = None
                    if want_telem and args.arch == "inkling2_mm":
                        vg = [p.grad for n, p in model.named_parameters() if n.startswith("vision_tower.") and p.grad is not None]
                        if vg:
                            vit_gn_val = float(torch.stack(torch._foreach_norm(vg, 2.0)).norm(2.0).item())
                    lr_now = compute_lr(
                        step, max(1, planned_end_step), args.lr, args.schedule,
                        min_lr_ratio=args.min_lr_ratio, warmup_steps=args.lr_warmup_steps,
                    )
                    grad_norm = optimizer.step(lr_now)
                    router_stats = (
                        update_router_biases(model, gamma=float(args.router_gamma), return_stats=want_telem)
                        if is_moe_arch
                        else None
                    )
                    if world > 1:
                        dist.all_reduce(step_loss)
                        step_loss /= world
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt = time.perf_counter() - t0
                    if world > 1:
                        t_max = torch.tensor(dt, device=device)
                        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                        dt = float(t_max.item())

                    step_input_tokens = tokens_per_step
                    if packed_stream:
                        step_input_tokens = min(tokens_per_step, train.input_tokens - step * tokens_per_step)
                    seen_tokens += step_input_tokens
                    supervised_tokens += count_val
                    if (step - begin_step) >= args.warmup_measure_steps:
                        measured_seconds += dt
                        measured_tokens += step_input_tokens

                    rec = {
                        "step": step + 1,
                        "loss": float(step_loss[0].item()),
                        "ce": float(step_loss[1].item()),
                        "grad_norm": float(grad_norm.item()),
                        "lr": float(lr_now),
                        "dt_sec": dt,
                        "step_mfu": float(flops_per_tok * step_input_tokens / max(1e-9, dt) / (world * DEFAULT_BF16_PEAK_FLOPS)),
                    }
                    if mm_prefetcher is not None:
                        t_sup = float(step_loss[3].item())
                        m_sup = float(step_loss[5].item())
                        if t_sup > 0:
                            rec["text_ce"] = float(step_loss[2].item() * (count_val / world) / t_sup)
                        if m_sup > 0:
                            rec["mm_ce"] = float(step_loss[4].item() * (count_val / world) / m_sup)
                            rec["mm_sup_tokens"] = int(round(m_sup * world))
                    if want_telem:
                        if vit_gn_val is not None:
                            rec["vit_grad_norm"] = vit_gn_val
                        if router_stats:
                            rec.update(router_stats)
                        if device.type == "cuda":
                            rec.update(_read_nvml_telemetry(local_rank))
                    log_f.write(json.dumps(rec) + "\n")
                    if rank == 0:
                        log_f.flush()
                        print(json.dumps({"event": "train", **rec}), flush=True)
                    if args.eval_every > 0 and ((step + 1) % args.eval_every == 0) and (step + 1) < end_step:
                        evaluate(step + 1)
                    if ckpt_dir is not None and args.save_every > 0 and ((step + 1) % args.save_every == 0) and (step + 1) < end_step:
                        _save_checkpoint(
                            ckpt_dir,
                            step + 1,
                            rank,
                            world,
                            model,
                            optimizer,
                            args,
                            placement,
                            *([mm_prefetcher.last_state] if mm_prefetcher is not None else ()),
                        )
                        _finalize_checkpoint_dir(ckpt_dir, step + 1, args.keep_last, milestones, rank, world)

            evaluate(end_step)

        peak_mem_gib = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        if world > 1:
            pm = torch.tensor(peak_mem_gib, device=device)
            dist.all_reduce(pm, op=dist.ReduceOp.MAX)
            peak_mem_gib = float(pm.item())

        ckpt_saved = None
        if ckpt_dir is not None:
            ckpt_saved = str(
                _save_checkpoint(
                    ckpt_dir,
                    end_step,
                    rank,
                    world,
                    model,
                    optimizer,
                    args,
                    placement,
                    *([mm_prefetcher.last_state] if mm_prefetcher is not None else ()),
                )
            )
            if (Path(ckpt_saved)).exists():
                _finalize_checkpoint_dir(ckpt_dir, end_step, args.keep_last, milestones, rank, world)
        wall_seconds = time.perf_counter() - wall_t0

        train_mfu = float(flops_per_tok * measured_tokens / max(1e-9, measured_seconds) / (world * DEFAULT_BF16_PEAK_FLOPS)) if measured_seconds > 0 else 0.0
        overall_mfu = float(flops_per_tok * seen_tokens / max(1e-9, wall_seconds) / (world * DEFAULT_BF16_PEAK_FLOPS))
        completed_steps = end_step - begin_step
        measured_steps = max(0, completed_steps - args.warmup_measure_steps)
        result = {
            "status": "complete" if end_step == planned_end_step else "stopped",
            "arch": args.arch,
            "preset": _resolve_preset(args),
            "variant": args.variant,
            "precision": args.precision,
            "optimizer": args.optimizer,
            "steps": completed_steps,
            "planned_steps": args.steps,
            "step": end_step,
            "world_size": world,
            "sequence": args.sequence,
            "microbatch": args.microbatch,
            "accumulation": args.accumulation,
            "input_tokens": seen_tokens,
            "allocated_input_tokens": completed_steps * tokens_per_step,
            "measured_tokens": measured_tokens,
            "supervised_tokens": supervised_tokens,
            "flops_per_token": flops_per_tok,
            "parameters": int(arch_meta.get("global_parameters", arch_meta.get("parameters", sum(p.numel() for p in model.parameters())))),
            "per_rank_parameters": int(arch_meta.get("per_rank_parameters", sum(p.numel() for p in model.parameters()))),
            "compensation_parameters": 0,
            "training_seconds": measured_seconds,
            "wall_seconds": wall_seconds,
            "train_ms_per_step": float((measured_seconds * 1000.0 / max(1, measured_steps)) if measured_steps > 0 else 0.0),
            "training_mfu": train_mfu,
            "overall_mfu": overall_mfu,
            "dense_bf16_peak": DEFAULT_BF16_PEAK_FLOPS,
            "warmup_measure_steps": args.warmup_measure_steps,
            "mfu_scope": "training steps after warmup in this invocation, including data fetch and optimizer",
            "overall_scope": "in-process setup through final validation and requested checkpoint writes",
            "target_mfu": float(args.target_mfu),
            "mfu_target_met": bool(train_mfu >= float(args.target_mfu)),
            "peak_mem_gib": peak_mem_gib,
            "final_val_ce": float(eval_history[-1]["ce"]) if eval_history else None,
            "evaluation": eval_history,
            "checkpoint": ckpt_saved,
        }
        if rank == 0:
            _write_json(output / "RESULT.json", result)
            print(json.dumps({"event": "complete", **result}), flush=True)
    finally:
        if text_prefetcher is not None:
            text_prefetcher.close()
        if mm_prefetcher is not None:
            mm_prefetcher.close()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
