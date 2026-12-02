"""Unified pure-TileLang pretraining & qualification CLI (`limite`, `inkling2`, `looped_moe`, `untied_moe`, `glm5_loop`)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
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
    inkling2_model_flops,
    load_inkling2,
    load_inkling2_checkpoint,
)
from archlab.architectures.limite import (
    B300_BF16_PEAK,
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
from archlab.data.windows import compute_doc_ids, open_windows
from archlab.optimizers.headwise_muon import MasterAdamW, MasterHeadwiseMuon
from archlab.training.transplant import compute_lr, verify_oss_mount

DEFAULT_DATA = "/mnt/data/trainnova-walter/ssm/data/ssm-dolma3-gpt2-3180m-20261108-v1/encoded-a1/manifest-final.json"
DEFAULT_PRESETS = {
    "inkling2": "matched-1b",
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


def _forward_hidden(model, x: torch.Tensor, *, arch: str, doc_id: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    if arch == "limite":
        if isinstance(model, (torch.nn.parallel.DistributedDataParallel, _HiddenWrapper)):
            return model(x), None
        out = model.model(x)
        return out.last_hidden_state, getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))
    if arch == "looped_moe":
        out = model.model(x)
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
        elif hasattr(attn, "qkv_proj"):
            proj_params = attn.qkv_proj.weight.numel() + attn.o_proj.weight.numel()
            hq, d = int(attn.num_heads), int(attn.head_dim)
            win = n if attn.is_global else int(attn.window_span)
            lin_total += 6 * proj_params
            attn_total += (12.0 * hq * d * causal_pairs(n, win)) / n
        else:
            nat = attn.native
            proj_params = nat.qkv_proj.weight.numel() + nat.o_proj.weight.numel()
            if var in ("gdn", "kda"):
                lin_total += 6 * proj_params + 6 * w * (2 * int(nat.num_kv_heads) * int(nat.head_dim if var == "kda" else 1))
                attn_total += attn.recurrent.useful_flops_per_token(int(nat.num_heads), backward=True)
            else:
                hq, d = int(nat.num_heads), int(nat.head_dim)
                win = n if var not in ("swa", "hca", "csa") else min(n, int(args.local_window))
                eff_k = min(n, win)
                if var in ("dsa", "csa"):
                    eff_k = min(n, int(args.sparse_topk) + (int(args.local_window) if var == "csa" else 0) + max(1, n // max(1, int(args.compression_ratio))))
                elif var == "hca":
                    eff_k = min(n, int(args.local_window) + max(1, n // max(1, int(args.compression_ratio))))
                lin_total += 6 * proj_params
                attn_total += 12.0 * hq * d * min(eff_k, n / 2.0)
    return float(lin_total + attn_total)


def _build_model_and_meta(args: argparse.Namespace, device: torch.device, world: int, rank: int):
    preset = _resolve_preset(args)
    ep_size = world if (args.ep and world > 1 and args.arch in ("inkling2", "untied_moe", "glm5_loop")) else 1
    ep_rank = rank if ep_size > 1 else 0
    feat_dim = int(args.feature_dim) if int(args.feature_dim) > 0 else (16 if args.arch == "limite" else 4)
    ckpt_info = None

    if args.arch == "inkling2":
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
            branch_gate=args.branch_gate,
            matrix_stream=args.matrix_stream,
            matrix_visits=args.matrix_visits,
            attn_variant=args.variant,
            attn_scope=args.attn_scope,
            short_window=args.short_window,
            simplicial_kernel=args.simplicial_kernel,
            triadic_feature_dim=feat_dim,
        )
        meta_fn = looped_moe_metadata
        flops_fn = lambda m: looped_moe_model_flops(m.config, args.sequence, backward=True)  # noqa: E731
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
                from archlab.architectures.limite import load_model as load_native_limite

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
                    sparse_topk=args.sparse_topk,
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
                sparse_topk=args.sparse_topk,
                local_window=args.local_window,
            )
        meta_fn = lambda m: (hybrid_metadata(m) if hasattr(m, "hybrid_schedule") else {"format": "archlab-limite-expanded-v1", "variant": getattr(m, "archlab_variant", args.variant), "parameters": sum(p.numel() for p in m.parameters()), "compensation_parameters": 0})  # noqa: E731
        flops_fn = lambda m: _limite_variant_flops(m, args)  # noqa: E731
    else:
        raise ValueError(f"unsupported arch: {args.arch}")

    set_quant_seed(args.seed, rank)
    set_comm_seed(args.seed)
    eff_trunk = (
        ("moe_only" if args.arch in ("inkling2", "looped_moe", "untied_moe", "glm5_loop") else "all")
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
            grad_clip=args.grad_clip,
        )
    return MasterAdamW(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
    )


def _setup_dist() -> tuple[int, int, int, torch.device]:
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


def _save_checkpoint(ckpt_dir: Path, step: int, rank: int, world: int, model, optimizer, args: argparse.Namespace) -> Path:
    verify_oss_mount(ckpt_dir)
    step_dir = ckpt_dir / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    target = step_dir / f"state_rank{rank}.pt"
    tmp = step_dir / f"state_rank{rank}.pt.tmp.{os.getpid()}"
    payload = {
        "step": step,
        "rank": rank,
        "world": world,
        "arch": args.arch,
        "preset": _resolve_preset(args),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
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
        doc_id = compute_doc_ids(x) if args.doc_mask else None
        with step_weight_cache():
            h, aux = _forward_hidden(model, x, arch=args.arch, doc_id=doc_id)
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
            if args.arch == "glm5_loop":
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
    p.add_argument("--arch", choices=["limite", "inkling2", "looped_moe", "untied_moe", "glm5_loop"], default="looped_moe")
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
    p.add_argument("--sparse-topk", type=int, default=32)
    p.add_argument("--local-window", type=int, default=64)

    p.add_argument("--loop-controller", choices=["auto", "scalar", "rank64", "cross_pass"], default="auto")
    p.add_argument("--varloop", action="store_true")
    p.add_argument("--loop-passes", type=int, default=0)
    p.add_argument("--loop-weave", choices=["none", "edc", "gated_fast"], default="none")
    p.add_argument("--visit-gains", action="store_true")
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
    p.add_argument("--quantize-trunk", choices=["auto", "all", "moe_only"], default="auto")
    p.add_argument("--fp4-tail-layers", type=int, default=-1)
    p.add_argument("--no-sr", action="store_true")
    p.add_argument("--no-4over6", action="store_true")
    p.add_argument("--no-comm-quant", action="store_true")
    p.add_argument("--no-rht-comm", action="store_true")
    p.add_argument("--ep", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--optimizer", choices=["adamw", "headwise_muon"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-update-rms", type=float, default=0.18)
    p.add_argument("--muon-experts", action="store_true")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--schedule", choices=["wsd", "cosine", "constant"], default="wsd")
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--val-split", default="final")
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--sequence", type=int, default=2048)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--doc-mask", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-head", action="store_true")
    p.add_argument("--head-chunk", type=int, default=32768)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--warmup-measure-steps", type=int, default=2)
    p.add_argument("--target-mfu", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--output", default="")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--ckpt-load", default="")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--qualify", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.model and not args.init_from:
        args.init_from = args.model
    rank, world, local_rank, device = _setup_dist()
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
            train = open_windows(args.data, "train", args.sequence, seed=args.seed, max_rows=args.max_rows, val_split=args.val_split)
            validation = open_windows(args.data, "validation", args.sequence, seed=0, max_rows=args.max_rows, val_split=args.val_split)
        if world > 1:
            dist.barrier()
        if rank != 0:
            train = open_windows(args.data, "train", args.sequence, seed=args.seed, max_rows=args.max_rows, val_split=args.val_split)
            validation = open_windows(args.data, "validation", args.sequence, seed=0, max_rows=args.max_rows, val_split=args.val_split)
        train.assert_disjoint(validation)

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        model, arch_meta, quant_info, flops_per_tok = _build_model_and_meta(args, device, world, rank)
        if args.compile and args.arch == "limite":
            torch._dynamo.config.recompile_limit = 128
            torch._dynamo.config.accumulated_recompile_limit = 256
            compile_limite_blocks(model, backend=TORCH_COMPILE_BACKEND)

        wrapper = model
        is_moe_arch = args.arch in ("inkling2", "looped_moe", "untied_moe", "glm5_loop")
        if world > 1 and not is_moe_arch:
            wrapper = torch.nn.parallel.DistributedDataParallel(
                _HiddenWrapper(model),
                device_ids=[local_rank],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )

        optimizer = _build_optimizer(model, args)
        begin_step, seen_tokens, supervised_tokens = 0, 0, 0
        if args.ckpt_load:
            load_path = Path(args.ckpt_load)
            if load_path.is_dir():
                load_path = load_path / f"state_rank{rank}.pt"
            state = torch.load(load_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            begin_step = int(state.get("step", 0))

        # Build flat DDP buckets for replicated params + isolated list for local EP experts.
        ep_active = is_moe_arch and getattr(model.config, "ep_size", 1) == world and world > 1
        ddp_buckets: dict[torch.dtype, tuple[list, torch.Tensor, list]] = {}
        ep_params: list[torch.nn.Parameter] = []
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
                sizes = [p.numel() for p in plist]
                flat = torch.zeros(sum(sizes), device=device, dtype=dt)
                views, off = [], 0
                for p, sz in zip(plist, sizes, strict=True):
                    views.append(flat[off : off + sz].view_as(p))
                    off += sz
                ddp_buckets[dt] = (plist, flat, views)

        tokens_per_step = world * args.microbatch * args.accumulation * args.sequence
        eval_history: list[dict[str, object]] = []

        @torch.no_grad()
        def evaluate(step: int) -> dict[str, object]:
            model.eval()
            totals = torch.zeros(2, device=device, dtype=torch.float64)
            n_val = max(1, min(args.eval_batches, len(validation.windows) // max(1, world * args.microbatch)))
            for vb in range(n_val):
                base = (vb * world + rank) * args.microbatch
                x, y, mask = validation.batch(range(base, base + args.microbatch), device)
                doc_id = compute_doc_ids(x) if args.doc_mask else None
                h, _ = _forward_hidden(model, x, arch=args.arch, doc_id=doc_id)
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
                    "backend": TORCH_COMPILE_BACKEND,
                },
            )

        end_step = begin_step + args.steps
        measured_seconds = 0.0
        measured_tokens = 0
        wall_t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        with step_weight_cache():
            evaluate(begin_step)
            log_path = output / f"metrics-rank{rank}.jsonl"
            with log_path.open("a", encoding="utf-8") as log_f:
                for step in range(begin_step, end_step):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    optimizer.zero_grad()

                    batches, tok_count = [], torch.zeros((), device=device, dtype=torch.float32)
                    for micro in range(args.accumulation):
                        base = (step * args.accumulation + micro) * args.microbatch * world + rank * args.microbatch
                        b = train.batch(range(base, base + args.microbatch), device)
                        batches.append(b)
                        tok_count += b[2].sum()
                    if world > 1:
                        dist.all_reduce(tok_count)
                    count_val = int(tok_count.item())
                    normalizer = max(1, count_val) / world
                    step_loss = torch.zeros(2, device=device, dtype=torch.float32)

                    for micro, (x, y, mask) in enumerate(batches):
                        no_sync_ctx = (
                            wrapper.no_sync()
                            if (not is_moe_arch and world > 1 and micro < args.accumulation - 1)
                            else contextlib.nullcontext()
                        )
                        doc_id = compute_doc_ids(x) if args.doc_mask else None
                        with no_sync_ctx:
                            h, aux = _forward_hidden(wrapper, x, arch=args.arch, doc_id=doc_id)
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
                            if args.arch == "glm5_loop":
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
                        for plist, flat, views in ddp_buckets.values():
                            src_p, dst_p, all_grads = [], [], []
                            for p, v in zip(plist, views, strict=True):
                                if p.grad is None:
                                    v.zero_()
                                    p.grad = torch.empty_like(p)
                                else:
                                    src_p.append(p.grad)
                                    dst_p.append(v)
                                all_grads.append(p.grad)
                            if src_p:
                                torch._foreach_copy_(dst_p, src_p)
                            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                            flat.div_(world)
                            torch._foreach_copy_(all_grads, views)

                    lr_now = compute_lr(step, max(1, end_step), args.lr, args.schedule, min_lr_ratio=args.min_lr_ratio)
                    grad_norm = optimizer.step(lr_now)
                    if is_moe_arch:
                        update_router_biases(model)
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

                    seen_tokens += tokens_per_step
                    supervised_tokens += count_val
                    if (step - begin_step) >= args.warmup_measure_steps:
                        measured_seconds += dt
                        measured_tokens += tokens_per_step

                    rec = {
                        "step": step + 1,
                        "loss": float(step_loss[0].item()),
                        "ce": float(step_loss[1].item()),
                        "grad_norm": float(grad_norm.item()),
                        "lr": float(lr_now),
                        "dt_sec": dt,
                        "step_mfu": float(flops_per_tok * tokens_per_step / max(1e-9, dt) / (world * B300_BF16_PEAK)),
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    if rank == 0:
                        log_f.flush()
                        print(json.dumps({"event": "train", **rec}), flush=True)
                    if args.eval_every > 0 and ((step + 1) % args.eval_every == 0) and (step + 1) < end_step:
                        evaluate(step + 1)

            evaluate(end_step)

        wall_seconds = time.perf_counter() - wall_t0
        peak_mem_gib = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        if world > 1:
            pm = torch.tensor(peak_mem_gib, device=device)
            dist.all_reduce(pm, op=dist.ReduceOp.MAX)
            peak_mem_gib = float(pm.item())

        ckpt_saved = None
        if ckpt_dir is not None:
            ckpt_saved = str(_save_checkpoint(ckpt_dir, end_step, rank, world, model, optimizer, args))

        train_mfu = float(flops_per_tok * measured_tokens / max(1e-9, measured_seconds) / (world * B300_BF16_PEAK)) if measured_seconds > 0 else 0.0
        overall_mfu = float(flops_per_tok * seen_tokens / max(1e-9, wall_seconds) / (world * B300_BF16_PEAK))
        measured_steps = max(0, args.steps - args.warmup_measure_steps)
        result = {
            "status": "complete",
            "arch": args.arch,
            "preset": _resolve_preset(args),
            "variant": args.variant,
            "precision": args.precision,
            "optimizer": args.optimizer,
            "steps": args.steps,
            "planned_steps": args.steps,
            "step": end_step,
            "world_size": world,
            "sequence": args.sequence,
            "microbatch": args.microbatch,
            "accumulation": args.accumulation,
            "input_tokens": seen_tokens,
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
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
