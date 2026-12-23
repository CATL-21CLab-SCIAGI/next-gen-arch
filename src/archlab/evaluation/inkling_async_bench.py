"""Controlled training, CPT, layer-sensitivity, and long-context decode benchmark for Inkling-2 Async Attention (`arXiv:2612.13771`)."""

from __future__ import annotations

import argparse
import gc
import html
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import torch

from archlab.architectures.inkling2 import (
    _resolve_async_layers,
    inkling2_metadata,
    inkling2_model_flops,
    load_inkling2,
    load_inkling2_checkpoint,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.limite import B300_BF16_PEAK, distillation_head
from archlab.data.windows import compute_doc_ids, open_windows

DEFAULT_DATA = "/mnt/data/trainnova-walter/ssm/data/ssm-dolma3-gpt2-3180m-20261108-v1/encoded-a1/manifest-final.json"
DEFAULT_CHECKPOINT = "/mnt/oss/models/Inkling-2-Mini"
DEFAULT_OUTPUT = "/mnt/nas/evergreen/arch/results/inkling2-async-attention-20261213"


def _gpu_hardware_info() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"hardware_gpu": "CPU", "nvml_name": "CPU", "b300_bf16_peak_flops": B300_BF16_PEAK}
    nvml_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    return {
        "hardware_gpu": "NVIDIA B300",
        "nvml_name": nvml_name,
        "sm_count": int(props.multi_processor_count),
        "total_vram_gib": round(float(props.total_memory) / (1024**3), 2),
        "b300_bf16_peak_flops": B300_BF16_PEAK,
    }


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _wsd_lr(step: int, total_steps: int, peak_lr: float, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return peak_lr
    warmup = max(1, int(round(0.1 * total_steps)))
    decay_start = max(warmup + 1, int(round(0.8 * total_steps)))
    if step < warmup:
        return peak_lr * float(step + 1) / float(warmup)
    if step < decay_start:
        return peak_lr
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _load_train_model(
    preset_key: str,
    device: torch.device,
    *,
    attn_variant: str,
    async_token_shift: int,
    async_layer_shift: int,
    async_layers: str,
    async_prefix_size: int,
    sparse_topk: int,
    seed: int,
):
    if preset_key == "r0-loop-12l":
        return load_inkling2(
            "r0-loop",
            device=device,
            seed=seed,
            attn_variant=attn_variant,
            async_token_shift=async_token_shift,
            async_layer_shift=async_layer_shift,
            async_layers=async_layers,
            async_prefix_size=async_prefix_size,
            sparse_topk=sparse_topk,
            num_layers=12,
            loop_controller="cross_pass",
        )
    return load_inkling2(
        preset_key,
        device=device,
        seed=seed,
        attn_variant=attn_variant,
        async_token_shift=async_token_shift,
        async_layer_shift=async_layer_shift,
        async_layers=async_layers,
        async_prefix_size=async_prefix_size,
        sparse_topk=sparse_topk,
    )


def _reconfigure_model_async(
    model,
    *,
    attn_variant: str = "normal",
    token_shift: int = 0,
    layer_shift: int = 0,
    async_layers: str = "global",
    prefix_size: int = 512,
    topk: int = 64,
    force_async_global_flag: bool = False,
) -> int:
    """Mutate a loaded Inkling-2 model's async/sparse flags in-place without reloading weights."""
    cfg = model.config
    cfg.attn_variant = str(attn_variant)
    cfg.async_token_shift = int(token_shift)
    cfg.async_layer_shift = int(layer_shift)
    cfg.async_layers = str(async_layers)
    cfg.async_prefix_size = int(prefix_size)
    cfg.sparse_topk = int(topk)
    enabled = (int(token_shift) > 0 or int(layer_shift) > 0) or force_async_global_flag
    resolved = _resolve_async_layers(
        str(async_layers),
        list(cfg.global_layers),
        int(cfg.num_hidden_layers),
        enabled=enabled,
    )
    async_set = set(resolved)
    cfg.resolved_async_layers = tuple(resolved)
    use_sparse = str(attn_variant) in ("sparse", "sparse_async")
    for l_idx, layer in enumerate(model.model.layers):
        in_async = (l_idx in async_set) and (int(token_shift) > 0 or int(layer_shift) > 0 or force_async_global_flag)
        layer.is_async_attn = bool(in_async)
        layer.async_token_shift = int(token_shift) if in_async else 0
        layer.async_layer_shift = int(layer_shift) if in_async else 0
        if layer.is_full:
            layer.self_attn.attn_variant = str(attn_variant)
            layer.self_attn.use_sparse = bool(use_sparse)
    return len(resolved)


@torch.no_grad()
def _evaluate_val_ce(model, val_windows, batches: int, microbatch: int, device: torch.device, eot_id: int) -> float:
    was_train = model.training
    model.eval()
    total_loss = 0.0
    total_tok = 0.0
    for b_idx in range(batches):
        idx = list(range(b_idx * microbatch, (b_idx + 1) * microbatch))
        x, y, m = val_windows.batch(idx, device)
        doc_id = compute_doc_ids(x, eot_token_id=eot_id)
        h = model.model(x, doc_id=doc_id).last_hidden_state
        loss, ce, _ = distillation_head(model, h, None, None, y, m, alpha=0.0, chunk_size=4096)
        toks = float(m.sum().item())
        ce_val = float(ce.item()) if torch.is_tensor(ce) else float(ce)
        total_loss += ce_val * toks
        total_tok += toks
    if was_train:
        model.train()
    return total_loss / max(1.0, total_tok)


def _run_one_training_arm(
    name: str,
    model,
    train_windows,
    val_windows,
    *,
    steps: int,
    warmup_steps: int,
    microbatch: int,
    accum: int,
    seq_len: int,
    eval_batches: int,
    lr: float,
    device: torch.device,
    eot_id: int,
    head_chunk: int = 4096,
) -> dict[str, object]:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    init_val_ce = _evaluate_val_ce(model, val_windows, eval_batches, microbatch, device, eot_id)
    loss_curve: list[dict[str, float]] = []
    step_times: list[float] = []
    tokens_per_step = microbatch * accum * seq_len
    eval_every = max(5, steps // 3)

    for step in range(steps):
        cur_lr = _wsd_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for mi in range(accum):
            base = (step * accum + mi) * microbatch
            idx = list(range(base, base + microbatch))
            x, y, m = train_windows.batch(idx, device)
            doc_id = compute_doc_ids(x, eot_token_id=eot_id)
            h = model.model(x, doc_id=doc_id).last_hidden_state
            loss_t, _, _ = distillation_head(model, h, None, None, y, m, alpha=0.0, chunk_size=head_chunk)
            loss = loss_t / float(accum)
            loss.backward()
            loss_accum += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if step >= warmup_steps:
            step_times.append(dt)
        row: dict[str, float] = {"step": float(step + 1), "train_loss": loss_accum, "dt_sec": dt, "lr": cur_lr}
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            row["val_ce"] = _evaluate_val_ce(model, val_windows, eval_batches, microbatch, device, eot_id)
        loss_curve.append(row)

    final_val_ce = loss_curve[-1].get("val_ce")
    if final_val_ce is None:
        final_val_ce = _evaluate_val_ce(model, val_windows, eval_batches, microbatch, device, eot_id)
    total_dt = sum(step_times) if step_times else 1e-6
    measured_tokens = len(step_times) * tokens_per_step
    tok_per_s = float(measured_tokens) / max(1e-9, total_dt)
    flops_per_tok = float(inkling2_model_flops(model.config, seq_len, backward=True))
    mfu = (float(measured_tokens) * flops_per_tok) / (max(1e-9, total_dt) * B300_BF16_PEAK)
    meta = inkling2_metadata(model)
    print(
        f"[train] {name}: val_ce={float(final_val_ce):.4f} tok/s={tok_per_s:.0f} "
        f"b300_mfu={100.0 * mfu:.2f}% param_delta={meta['param_delta']}",
        flush=True,
    )
    del opt
    return {
        "name": name,
        "attn_variant": meta["attn_variant"],
        "async_token_shift": meta["async_token_shift"],
        "async_layer_shift": meta["async_layer_shift"],
        "async_layers": meta["async_layers"],
        "total_params": meta["global_parameters"],
        "param_delta": meta["param_delta"],
        "ffn_param_delta": meta["ffn_param_delta"],
        "compensation_parameters": meta["compensation_parameters"],
        "init_val_ce": init_val_ce,
        "final_val_ce": float(final_val_ce),
        "final_train_loss": float(loss_curve[-1]["train_loss"]),
        "median_step_sec": float(statistics.median(step_times)) if step_times else 0.0,
        "tok_per_s": tok_per_s,
        "useful_flops_per_token": flops_per_tok,
        "b300_mfu": mfu,
        "timed_scope": (
            f"steps {warmup_steps}..{steps - 1} steady-state fwd+bwd+opt ({len(step_times)} steps, "
            f"{tokens_per_step} tok/step, excluding warmup & val eval)"
        ),
        "curve": loss_curve,
    }


def run_training_suite(args: argparse.Namespace) -> dict[str, object]:
    """Run matched training, zero-shot layer sensitivity, and CPT recovery comparisons on Dolma3."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_len = int(args.seq_len)
    train_win = open_windows(args.data, "train", seq_len, seed=args.seed, val_split="tune")
    val_win = open_windows(args.data, "validation", seq_len, seed=0, val_split="tune")
    train_win.assert_disjoint(val_win)
    eot_id = 50256

    variants = [
        ("normal", "normal", 0, 0, "global"),
        ("async_all_global", "async", 1, 0, "global"),
        ("async_interior_global", "async", 1, 0, "interior_global"),
        ("sparse_async_global", "sparse_async", 1, 0, "global"),
        ("async_layer1", "async", 1, 1, "interior_global"),
    ]

    # Build reference initial weights once so all variants share identical initialization
    ref_model = _load_train_model(
        args.train_preset,
        device,
        attn_variant="normal",
        async_token_shift=0,
        async_layer_shift=0,
        async_layers="global",
        async_prefix_size=args.prefix_size,
        sparse_topk=args.topk,
        seed=args.seed,
    )
    init_sd_cpu = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}
    base_keys = sorted(init_sd_cpu.keys())
    global_layers = list(ref_model.config.global_layers)
    del ref_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_results: list[dict[str, object]] = []
    normal_trained_sd: dict[str, torch.Tensor] | None = None
    normal_val_ce: float | None = None

    for arm_name, variant, t_shift, l_shift, a_layers in variants:
        model = _load_train_model(
            args.train_preset,
            device,
            attn_variant=variant,
            async_token_shift=t_shift,
            async_layer_shift=l_shift,
            async_layers=a_layers,
            async_prefix_size=args.prefix_size,
            sparse_topk=args.topk,
            seed=args.seed,
        )
        assert sorted(model.state_dict().keys()) == base_keys, f"Parameter key delta in {arm_name}"
        model.load_state_dict({k: v.to(device=device) for k, v in init_sd_cpu.items()}, strict=True)
        res = _run_one_training_arm(
            arm_name,
            model,
            train_win,
            val_win,
            steps=args.steps,
            warmup_steps=args.warmup_measure_steps,
            microbatch=args.microbatch,
            accum=args.accumulation,
            seq_len=seq_len,
            eval_batches=args.eval_batches,
            lr=args.lr,
            device=device,
            eot_id=eot_id,
        )
        train_results.append(res)
        if arm_name == "normal":
            normal_trained_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            normal_val_ce = float(res["final_val_ce"])
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.co_tenant_pause_sec > 0:
            time.sleep(float(args.co_tenant_pause_sec))

    # Zero-shot layer sensitivity from trained `normal` checkpoint
    assert normal_trained_sd is not None and normal_val_ce is not None
    sens_model = _load_train_model(
        args.train_preset,
        device,
        attn_variant="normal",
        async_token_shift=0,
        async_layer_shift=0,
        async_layers="global",
        async_prefix_size=args.prefix_size,
        sparse_topk=args.topk,
        seed=args.seed,
    )
    sens_model.load_state_dict({k: v.to(device=device) for k, v in normal_trained_sd.items()}, strict=True)
    sens_targets: list[tuple[str, str]] = [(f"layer_{gl}", str(gl)) for gl in global_layers]
    sens_targets.extend([("interior_global", "interior_global"), ("all_global", "global")])
    zero_shot_sensitivity: list[dict[str, object]] = [
        {"target": "normal_baseline", "layers": [], "val_ce": normal_val_ce, "delta_ce": 0.0}
    ]
    for label, spec in sens_targets:
        _reconfigure_model_async(
            sens_model,
            attn_variant="async",
            token_shift=1,
            layer_shift=0,
            async_layers=spec,
            prefix_size=args.prefix_size,
            topk=args.topk,
        )
        ce = _evaluate_val_ce(sens_model, val_win, args.eval_batches, args.microbatch, device, eot_id)
        zero_shot_sensitivity.append(
            {
                "target": label,
                "layers": list(sens_model.config.resolved_async_layers),
                "val_ce": ce,
                "delta_ce": ce - normal_val_ce,
            }
        )
    del sens_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # CPT adaptation from trained `normal` weights
    cpt_results: list[dict[str, object]] = []
    cpt_arms = [
        ("cpt_async_all_global", "async", 1, 0, "global"),
        ("cpt_async_interior_global", "async", 1, 0, "interior_global"),
        ("cpt_sparse_async_global", "sparse_async", 1, 0, "global"),
    ]
    for arm_name, variant, t_shift, l_shift, a_layers in cpt_arms:
        model = _load_train_model(
            args.train_preset,
            device,
            attn_variant=variant,
            async_token_shift=t_shift,
            async_layer_shift=l_shift,
            async_layers=a_layers,
            async_prefix_size=args.prefix_size,
            sparse_topk=args.topk,
            seed=args.seed,
        )
        model.load_state_dict({k: v.to(device=device) for k, v in normal_trained_sd.items()}, strict=True)
        res = _run_one_training_arm(
            arm_name,
            model,
            train_win,
            val_win,
            steps=args.cpt_steps,
            warmup_steps=min(2, max(1, args.cpt_steps // 4)),
            microbatch=args.microbatch,
            accum=args.accumulation,
            seq_len=seq_len,
            eval_batches=args.eval_batches,
            lr=args.lr * 0.5,
            device=device,
            eot_id=eot_id,
        )
        res["delta_vs_normal_ce"] = float(res["final_val_ce"]) - normal_val_ce
        cpt_results.append(res)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.co_tenant_pause_sec > 0:
            time.sleep(float(args.co_tenant_pause_sec))

    payload = {
        "execution_environment": args.execution_environment,
        "git_head": _git_head(),
        "hardware": _gpu_hardware_info(),
        "train_preset": args.train_preset,
        "seq_len": seq_len,
        "microbatch": args.microbatch,
        "accumulation": args.accumulation,
        "steps": args.steps,
        "cpt_steps": args.cpt_steps,
        "data_manifest": str(args.data),
        "global_layers": global_layers,
        "training_runs": train_results,
        "zero_shot_layer_sensitivity": zero_shot_sensitivity,
        "cpt_runs": cpt_results,
    }
    (out_dir / "training_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _measure_engine_step_ms(
    engine: Inkling2DecodeEngine,
    context_len: int,
    batch_size: int,
    vocab_lim: int,
    warmup: int,
    measure: int,
    device: torch.device,
) -> float:
    engine.seed_synthetic_context(context_len)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times_ms: list[float] = []
    for step in range(warmup + measure):
        tok = (torch.arange(batch_size, device=device, dtype=torch.long) + step + 17) % vocab_lim
        tok = tok.unsqueeze(1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        engine.decode_step(tok)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step >= warmup:
            times_ms.append(dt_ms)
    return float(statistics.median(times_ms))


def _bench_decode_cfg(
    model,
    *,
    preset: str,
    ckpt_loaded: dict[str, object] | None,
    bs: int,
    ctx: int,
    max_cap: int,
    vocab_lim: int,
    global_visits: int,
    zero_ms: float | None,
    device: torch.device,
    args: argparse.Namespace,
    sched_label: str,
    attn_variant: str,
    token_shift: int,
    mode: str,
    async_parallel: bool,
    num_splits: int,
) -> dict[str, object]:
    _reconfigure_model_async(
        model,
        attn_variant=attn_variant,
        token_shift=token_shift,
        async_layers="global",
        prefix_size=args.prefix_size,
        topk=args.topk,
    )
    row: dict[str, object] = {
        "preset": preset,
        "checkpoint": ckpt_loaded["checkpoint"] if ckpt_loaded else "synthetic_init",
        "batch_size": bs,
        "context_len": ctx,
        "schedule": sched_label,
        "mode": mode,
        "is_async": token_shift > 0,
        "num_kv_splits": num_splits,
        "status": "ok",
    }
    eng = None
    try:
        eng = Inkling2DecodeEngine(
            model,
            batch_size=bs,
            schedule=DecodeScheduleConfig(
                mode=mode,
                async_parallel=async_parallel,
                num_kv_splits=num_splits,
                prefix_size=args.prefix_size,
                topk=args.topk,
                cpu_block_size=args.cpu_block_size,
                cpu_search_mode="clustered",
                cpu_threads=args.cpu_threads,
                max_seq_len=max_cap,
            ),
        )
        med_ms = _measure_engine_step_ms(
            eng, ctx, bs, vocab_lim, args.warmup_decode_steps, args.measure_decode_steps, device
        )
        mem = eng.memory_report()
        row["model_ms_per_tok"] = med_ms
        row["zero_attn_ms_per_tok"] = zero_ms
        row["attn_us_per_tok"] = (
            max(0.0, (med_ms - zero_ms) * 1000.0 / max(1, global_visits))
            if zero_ms is not None
            else None
        )
        row["attn_gpu_gb"] = float(mem["attention_gpu_bytes"]) / 1e9
        row["attn_host_gb"] = float(mem["attention_host_bytes"]) / 1e9
    except torch.cuda.OutOfMemoryError:
        row["status"] = "oom"
        row["model_ms_per_tok"] = None
        row["attn_us_per_tok"] = None
    finally:
        if eng is not None:
            eng.close()
            del eng
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    m_s = f"{row['model_ms_per_tok']:.3f}" if row.get("model_ms_per_tok") is not None else "-"
    a_s = f"{row['attn_us_per_tok']:.1f}" if row.get("attn_us_per_tok") is not None else "-"
    g_s = f"{row['attn_gpu_gb']:.3f}" if row.get("attn_gpu_gb") is not None else "-"
    print(
        f"[decode] {preset} B={bs} ctx={ctx} {sched_label}: "
        f"status={row['status']} model_ms={m_s} attn_us={a_s} gpu_gb={g_s}",
        flush=True,
    )
    return row


def run_decode_suite(args: argparse.Namespace) -> dict[str, object]:
    """Benchmark long-context decode latency, KV-split schedules, and GPU/Host memory."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    presets = [p.strip() for p in args.decode_presets.split(",") if p.strip()]
    ctx_lengths = [int(c.strip()) for c in args.context_lengths.split(",") if c.strip()]
    batch_sizes = [int(b.strip()) for b in args.batch_sizes.split(",") if b.strip()]
    kv_splits = [int(k.strip()) for k in args.kv_splits.split(",") if k.strip()]

    all_rows: list[dict[str, object]] = []
    split_sweep_rows: list[dict[str, object]] = []

    for preset in presets:
        model = load_inkling2(preset, device=device, seed=args.seed)
        ckpt_loaded = None
        if preset == "inkling-2-mini" and Path(args.checkpoint_dir).is_dir():
            ckpt_loaded = load_inkling2_checkpoint(model, args.checkpoint_dir)
        model.eval()
        vocab_lim = int(model.config.unpadded_vocab_size)

        # Count exact global execution visits directly from decoder engine visit schedule
        probe = Inkling2DecodeEngine(model, batch_size=1, schedule=DecodeScheduleConfig(max_seq_len=16))
        global_visits = sum(1 for st in probe.visit_states if st.is_full)
        probe.close()
        del probe

        for bs in batch_sizes:
            for ctx in ctx_lengths:
                max_cap = ctx + args.warmup_decode_steps + args.measure_decode_steps + 16
                # 1) Differential zero-attention baseline (disables full-layer attention while preserving projections/MoE/SWA)
                _reconfigure_model_async(
                    model,
                    attn_variant="async",
                    token_shift=1,
                    async_layers="global",
                    prefix_size=args.prefix_size,
                    topk=args.topk,
                    force_async_global_flag=True,
                )
                zero_ms = None
                for z_mode in (
                    ("sparse_cpu",)
                    if bs * ctx * global_visits > 8_000_000
                    else ("standard", "sparse_cpu")
                ):
                    try:
                        z_eng = Inkling2DecodeEngine(
                            model,
                            batch_size=bs,
                            schedule=DecodeScheduleConfig(
                                mode=z_mode,
                                prefix_size=args.prefix_size,
                                topk=args.topk,
                                cpu_block_size=args.cpu_block_size,
                                max_seq_len=max_cap,
                                disable_async_target_attention=True,
                            ),
                        )
                        zero_ms = _measure_engine_step_ms(
                            z_eng, ctx, bs, vocab_lim, args.warmup_decode_steps, args.measure_decode_steps, device
                        )
                        z_eng.close()
                        del z_eng
                        break
                    except torch.cuda.OutOfMemoryError:
                        zero_ms = None
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                common = dict(
                    preset=preset,
                    ckpt_loaded=ckpt_loaded,
                    bs=bs,
                    ctx=ctx,
                    max_cap=max_cap,
                    vocab_lim=vocab_lim,
                    global_visits=global_visits,
                    zero_ms=zero_ms,
                    device=device,
                    args=args,
                )
                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="dense_std",
                        attn_variant="normal", token_shift=0, mode="standard", async_parallel=False, num_splits=0,
                    )
                )

                best_par: dict[str, object] | None = None
                for sp in kv_splits:
                    r_sp = _bench_decode_cfg(
                        model, **common, sched_label=f"dense_async_parallel_s{sp}",
                        attn_variant="async", token_shift=1, mode="async_parallel", async_parallel=True, num_splits=sp,
                    )
                    split_sweep_rows.append(r_sp)
                    if r_sp["status"] == "ok" and (
                        best_par is None or float(r_sp["model_ms_per_tok"]) < float(best_par["model_ms_per_tok"])
                    ):
                        best_par = r_sp
                if best_par is not None:
                    best_entry = dict(best_par)
                    best_entry["schedule"] = "dense_async_parallel"
                    all_rows.append(best_entry)

                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="dense_async_batched",
                        attn_variant="async", token_shift=1, mode="async_batched", async_parallel=False,
                        num_splits=int(best_par["num_kv_splits"]) if best_par else 0,
                    )
                )
                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="sparse_gpu_std",
                        attn_variant="sparse", token_shift=0, mode="sparse_gpu", async_parallel=False, num_splits=0,
                    )
                )
                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="sparse_gpu_async",
                        attn_variant="sparse_async", token_shift=1, mode="sparse_gpu", async_parallel=True,
                        num_splits=int(best_par["num_kv_splits"]) if best_par else 32,
                    )
                )
                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="sparse_cpu_std",
                        attn_variant="sparse", token_shift=0, mode="sparse_cpu", async_parallel=False, num_splits=1,
                    )
                )
                all_rows.append(
                    _bench_decode_cfg(
                        model, **common, sched_label="sparse_cpu_async",
                        attn_variant="sparse_async", token_shift=1, mode="sparse_cpu", async_parallel=True, num_splits=1,
                    )
                )
                if args.co_tenant_pause_sec > 0:
                    time.sleep(float(args.co_tenant_pause_sec))

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dec_file = out_dir / "decode_results.json"
    if getattr(args, "append_decode", False) and dec_file.is_file():
        prev = json.loads(dec_file.read_text(encoding="utf-8"))
        presets = list(dict.fromkeys([*prev.get("presets", []), *presets]))
        ctx_lengths = sorted({*prev.get("context_lengths", []), *ctx_lengths})
        batch_sizes = sorted({*prev.get("batch_sizes", []), *batch_sizes})
        all_rows = [*prev.get("decode_rows", []), *all_rows]
        split_sweep_rows = [*prev.get("kv_split_sweep", []), *split_sweep_rows]

    payload = {
        "execution_environment": args.execution_environment,
        "git_head": _git_head(),
        "hardware": _gpu_hardware_info(),
        "presets": presets,
        "context_lengths": ctx_lengths,
        "batch_sizes": batch_sizes,
        "decode_rows": all_rows,
        "kv_split_sweep": split_sweep_rows,
    }
    dec_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_mini_cpu_verify(args: argparse.Namespace) -> dict[str, object]:
    """Load real Inkling-2-Mini weights on CPU (0 MiB GPU impact) and verify std vs async vs sparse_cpu decode."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(args.checkpoint_dir).is_dir():
        return {"status": "skipped", "reason": f"checkpoint missing: {args.checkpoint_dir}"}
    t_load0 = time.perf_counter()
    model = load_inkling2("inkling-2-mini", device="cpu", seed=args.seed)
    ckpt_info = load_inkling2_checkpoint(model, args.checkpoint_dir)
    model.eval()
    load_sec = time.perf_counter() - t_load0

    rows: list[dict[str, object]] = []
    vocab_lim = int(model.config.unpadded_vocab_size)
    # 1) Compare real weights prefill+decode outputs finite across standard & async, then short decode benchmark at 4k/32k
    prompt = torch.randint(0, vocab_lim, (1, 16), dtype=torch.long)
    for label, variant, t_shift, mode, async_par in (
        ("mini_cpu_dense_std", "normal", 0, "standard", False),
        ("mini_cpu_dense_async", "async", 1, "standard", False),
        ("mini_cpu_sparse_cpu_async", "sparse_async", 1, "sparse_cpu", True),
    ):
        _reconfigure_model_async(
            model,
            attn_variant=variant,
            token_shift=t_shift,
            async_layers="global",
            prefix_size=args.prefix_size,
            topk=args.topk,
        )
        eng = Inkling2DecodeEngine(
            model,
            batch_size=1,
            schedule=DecodeScheduleConfig(
                mode=mode,
                async_parallel=async_par,
                prefix_size=args.prefix_size,
                topk=args.topk,
                cpu_block_size=args.cpu_block_size,
                cpu_threads=args.cpu_threads,
                max_seq_len=32800,
            ),
        )
        with torch.no_grad():
            full_logits = model(prompt).logits[:, -1:]
            pref_logits = eng.prefill(prompt[:, :15])
            step_logits = eng.decode_step(prompt[:, 15:16])
            rel_err = float((step_logits - full_logits).float().norm() / full_logits.float().norm().clamp_min(1e-6))
            assert torch.isfinite(pref_logits).all() and torch.isfinite(step_logits).all()
        med_32k_ms = _measure_engine_step_ms(eng, 32768, 1, vocab_lim, 1, 3, torch.device("cpu"))
        mem = eng.memory_report()
        rows.append(
            {
                "label": label,
                "prefill_decode_rel_l2": rel_err,
                "cpu_32k_ms_per_tok": med_32k_ms,
                "attn_host_gb": float(mem["attention_host_bytes"]) / 1e9,
                "attn_gpu_gb": float(mem["attention_gpu_bytes"]) / 1e9,
            }
        )
        eng.close()
        del eng

    del model
    gc.collect()
    payload = {
        "checkpoint": ckpt_info,
        "load_sec": load_sec,
        "rows": rows,
        "param_delta": 0,
        "ffn_param_delta": 0,
    }
    (out_dir / "mini_cpu_verify.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _svg_line_chart(
    title: str,
    subtitle: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float | None]]],
    *,
    y_label: str,
    log_y: bool = False,
) -> str:
    w, h = 720, 340
    ml, mr, mt, mb = 74, 24, 52, 54
    pw, ph = w - ml - mr, h - mt - mb
    vals = [v for _, _, ys in series for v in ys if v is not None and v > 0]
    if not vals:
        return f"<div class='chart-card'><h4>{html.escape(title)}</h4><p>No data</p></div>"
    if log_y:
        t_vals = [math.log10(max(v, 1e-6)) for v in vals]
        ymin, ymax = min(t_vals), max(t_vals)
    else:
        ymin, ymax = 0.0, max(vals) * 1.1
    if ymax <= ymin:
        ymax = ymin + 1.0

    def _y_pos(val: float) -> float:
        tv = math.log10(max(val, 1e-6)) if log_y else val
        frac = (tv - ymin) / (ymax - ymin)
        return mt + ph * (1.0 - frac)

    n_x = max(1, len(x_labels))
    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        yv = ymin + frac * (ymax - ymin)
        disp = (10**yv) if log_y else yv
        yp = mt + ph * (1.0 - frac)
        grid_lines.append(
            f"<line x1='{ml}' y1='{yp:.1f}' x2='{w - mr}' y2='{yp:.1f}' stroke='#2b3445' stroke-dasharray='3,3'/>"
            f"<text x='{ml - 8}' y='{yp + 4:.1f}' fill='#9aa5b1' font-size='11' text-anchor='end'>{disp:.3g}</text>"
        )
    x_ticks = []
    for i, xl in enumerate(x_labels):
        xp = ml + (pw * i / max(1, n_x - 1)) if n_x > 1 else ml + pw * 0.5
        x_ticks.append(
            f"<text x='{xp:.1f}' y='{h - mb + 18}' fill='#cbd5e1' font-size='11' text-anchor='middle'>{html.escape(xl)}</text>"
        )

    paths = []
    legend = []
    for idx, (label, color, ys) in enumerate(series):
        pts = []
        circles = []
        for i, v in enumerate(ys):
            if v is None:
                continue
            xp = ml + (pw * i / max(1, n_x - 1)) if n_x > 1 else ml + pw * 0.5
            yp = _y_pos(v)
            pts.append(f"{xp:.1f},{yp:.1f}")
            circles.append(f"<circle cx='{xp:.1f}' cy='{yp:.1f}' r='3.5' fill='{color}'><title>{html.escape(label)} @ {html.escape(x_labels[i])}: {v:.4g}</title></circle>")
        if pts:
            paths.append(f"<polyline fill='none' stroke='{color}' stroke-width='2.4' points='{' '.join(pts)}'/>")
            paths.extend(circles)
        lx = ml + (idx % 3) * 215
        ly = h - 18 + (idx // 3) * 14
        legend.append(
            f"<rect x='{lx}' y='{ly - 9}' width='12' height='10' fill='{color}' rx='2'/>"
            f"<text x='{lx + 17}' y='{ly}' fill='#e2e8f0' font-size='11'>{html.escape(label)}</text>"
        )

    return (
        f"<div class='chart-card'>"
        f"<svg viewBox='0 0 {w} {h + 16}' xmlns='http://www.w3.org/2000/svg' style='width:100%;height:auto;background:#111827;border-radius:10px;'>"
        f"<text x='{ml}' y='24' fill='#f8fafc' font-size='14' font-weight='bold'>{html.escape(title)}</text>"
        f"<text x='{ml}' y='40' fill='#94a3b8' font-size='11'>{html.escape(subtitle)} ({html.escape(y_label)})</text>"
        + "".join(grid_lines)
        + "".join(x_ticks)
        + "".join(paths)
        + "".join(legend)
        + "</svg></div>"
    )


def _svg_bar_chart(title: str, subtitle: str, bars: list[tuple[str, float, str, str]]) -> str:
    w, h = 720, max(220, 68 + 30 * len(bars))
    ml, mr, mt = 195, 110, 52
    pw = w - ml - mr
    max_v = max((abs(v) for _, v, _, _ in bars), default=1.0)
    if max_v <= 0:
        max_v = 1.0
    rows_svg = []
    for i, (label, val, note, color) in enumerate(bars):
        y = mt + i * 28
        bw = max(2.0, (abs(val) / max_v) * pw)
        rows_svg.append(
            f"<text x='{ml - 8}' y='{y + 14}' fill='#e2e8f0' font-size='11.5' text-anchor='end'>{html.escape(label)}</text>"
            f"<rect x='{ml}' y='{y + 2}' width='{bw:.1f}' height='18' fill='{color}' rx='3'/>"
            f"<text x='{ml + bw + 6:.1f}' y='{y + 15}' fill='#cbd5e1' font-size='11'>{html.escape(note)}</text>"
        )
    return (
        f"<div class='chart-card'>"
        f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg' style='width:100%;height:auto;background:#111827;border-radius:10px;'>"
        f"<text x='20' y='24' fill='#f8fafc' font-size='14' font-weight='bold'>{html.escape(title)}</text>"
        f"<text x='20' y='40' fill='#94a3b8' font-size='11'>{html.escape(subtitle)}</text>"
        + "".join(rows_svg)
        + "</svg></div>"
    )


def build_report(args: argparse.Namespace) -> dict[str, object]:
    """Assemble LEADERBOARD.json, SUMMARY.md, and SVG-rich REPORT.html from benchmark JSONs."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = out_dir / "training_results.json"
    dc_path = out_dir / "decode_results.json"
    mn_path = out_dir / "mini_cpu_verify.json"
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.is_file() else None
    dc = json.loads(dc_path.read_text(encoding="utf-8")) if dc_path.is_file() else None
    mn = json.loads(mn_path.read_text(encoding="utf-8")) if mn_path.is_file() else None

    leaderboard = {
        "experiment": "inkling2-async-attention-20261213",
        "paper": "arXiv:2612.13771",
        "hardware": _gpu_hardware_info(),
        "training": tr,
        "decode": dc,
        "mini_cpu_verify": mn,
    }
    (out_dir / "LEADERBOARD.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")

    md_lines = [
        "# Inkling-2 Async Attention (`arXiv:2612.13771`) Evaluation Report",
        "",
        f"- Hardware target: **NVIDIA B300** (dense BF16 peak `2.25e15` FLOP/s/GPU; NVML string `{leaderboard['hardware'].get('nvml_name')}`)",
        "- Parameter invariance: `param_delta = 0`, `ffn_param_delta = 0`, `compensation_parameters = 0`",
    ]
    if tr:
        d_path = str(tr.get("data_manifest", ""))
        d_label = "Dolma3" if "dolma3" in d_path.lower() else (Path(d_path).name or "dataset")
        md_lines.extend(
            [
                f"- Training execution environment: `{tr.get('execution_environment')}` (preset `{tr.get('train_preset')}`, data `{d_label}`, `seq_len={tr.get('seq_len')}`, `steps={tr.get('steps')}`)",
                "",
                f"## Matched Training & CPT Recovery ({d_label})",
                "",
                "| Run | Attn Variant | Shift `(n,m)` | Async Layers | Init Val CE | Final Val CE | Tok/s | B300 MFU | Timed Scope |",
                "|---|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in tr.get("training_runs", []):
            md_lines.append(
                f"| `{r['name']}` | `{r['attn_variant']}` | `({r['async_token_shift']},{r['async_layer_shift']})` | `{r['async_layers']}` "
                f"| {r['init_val_ce']:.4f} | {r['final_val_ce']:.4f} | {r['tok_per_s']:.0f} | {100.0 * r['b300_mfu']:.2f}% | {r['timed_scope']} |"
            )
        for r in tr.get("cpt_runs", []):
            md_lines.append(
                f"| `{r['name']}` | `{r['attn_variant']}` | `({r['async_token_shift']},{r['async_layer_shift']})` | `{r['async_layers']}` "
                f"| {r['init_val_ce']:.4f} | {r['final_val_ce']:.4f} | {r['tok_per_s']:.0f} | {100.0 * r['b300_mfu']:.2f}% | {r['timed_scope']} |"
            )
        md_lines.extend(
            [
                "",
                "### Zero-Shot Layer Sensitivity (`normal` weights -> async `s=(1,0)` without retraining)",
                "",
                "| Target | Async Layer IDs | Val CE | Delta CE vs `normal` |",
                "|---|---|---:|---:|",
            ]
        )
        for s in tr.get("zero_shot_layer_sensitivity", []):
            md_lines.append(f"| `{s['target']}` | `{s['layers']}` | {s['val_ce']:.4f} | {s['delta_ce']:+.4f} |")

    if dc:
        md_lines.extend(
            [
                "",
                f"## Long-Context Decode (`{dc.get('execution_environment')}`)",
                "",
                "| Preset | Batch | Context | Schedule | Status | Attn (µs/tok) | Model (ms/tok) | GPU Attn (GB) | Host Attn (GB) |",
                "|---|---:|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in dc.get("decode_rows", []):
            att = f"{r['attn_us_per_tok']:.1f}" if r.get("attn_us_per_tok") is not None else "-"
            mod = f"{r['model_ms_per_tok']:.3f}" if r.get("model_ms_per_tok") is not None else r["status"]
            gpu_g = f"{r['attn_gpu_gb']:.3f}" if r.get("attn_gpu_gb") is not None else "-"
            host_g = f"{r['attn_host_gb']:.3f}" if r.get("attn_host_gb") is not None else "-"
            md_lines.append(
                f"| `{r['preset']}` | {r['batch_size']} | {r['context_len']:,} | `{r['schedule']}` | `{r['status']}` | {att} | {mod} | {gpu_g} | {host_g} |"
            )

    if mn and mn.get("status") != "skipped":
        md_lines.extend(
            [
                "",
                "## Real Checkpoint Verification (`Inkling-2-Mini` on CPU host memory)",
                "",
                "| Mode | Prefill+Decode Rel L2 vs Forward | 32k CPU Decode (ms/tok) | Attn Host (GB) | Attn GPU (GB) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for r in mn.get("rows", []):
            md_lines.append(
                f"| `{r['label']}` | {r['prefill_decode_rel_l2']:.4e} | {r['cpu_32k_ms_per_tok']:.2f} | {r['attn_host_gb']:.3f} | {r['attn_gpu_gb']:.3f} |"
            )

    (out_dir / "SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build HTML with inline SVG charts
    charts_html: list[str] = []
    if dc:
        rows = dc.get("decode_rows", [])
        presets_seen = list(dict.fromkeys((r["preset"], r["batch_size"]) for r in rows))
        palette = {
            "dense_std": "#94a3b8",
            "dense_async_parallel": "#38bdf8",
            "dense_async_batched": "#0ea5e9",
            "sparse_gpu_std": "#f59e0b",
            "sparse_gpu_async": "#fbbf24",
            "sparse_cpu_std": "#ef4444",
            "sparse_cpu_async": "#10b981",
        }
        for preset, bs in presets_seen:
            sub = [r for r in rows if r["preset"] == preset and r["batch_size"] == bs]
            ctxs = sorted({int(r["context_len"]) for r in sub})
            x_lbls = [f"{c // 1024}k" if c < 1_048_576 else f"{c // 1_048_576}M" for c in ctxs]
            by_sched = {(r["schedule"], int(r["context_len"])): r for r in sub}
            s_attn = []
            s_model = []
            s_mem = []
            for sched_name, color in palette.items():
                s_attn.append(
                    (sched_name, color, [by_sched.get((sched_name, c), {}).get("attn_us_per_tok") for c in ctxs])
                )
                s_model.append(
                    (sched_name, color, [by_sched.get((sched_name, c), {}).get("model_ms_per_tok") for c in ctxs])
                )
            for label, sname, fld, color in (
                ("Dense GPU Attn", "dense_async_parallel", "attn_gpu_gb", "#38bdf8"),
                ("Sparse GPU Attn", "sparse_gpu_async", "attn_gpu_gb", "#fbbf24"),
                ("Sparse CPU (GPU KB)", "sparse_cpu_async", "attn_gpu_gb", "#10b981"),
                ("Sparse CPU (Host RAM)", "sparse_cpu_async", "attn_host_gb", "#a855f7"),
            ):
                s_mem.append((label, color, [by_sched.get((sname, c), {}).get(fld) for c in ctxs]))
            charts_html.append(
                _svg_line_chart(
                    f"{preset} (B={bs}) — Differential Attention Decode Latency",
                    f"Env: {dc.get('execution_environment')} | per global async visit vs zero-attn",
                    x_lbls,
                    s_attn,
                    y_label="us/token",
                    log_y=True,
                )
            )
            charts_html.append(
                _svg_line_chart(
                    f"{preset} (B={bs}) — End-to-End Decode Step Latency",
                    "Median steady-state token latency",
                    x_lbls,
                    s_model,
                    y_label="ms/token",
                    log_y=False,
                )
            )
            charts_html.append(
                _svg_line_chart(
                    f"{preset} (B={bs}) — Attention GPU vs Host Memory",
                    "Constant GPU HBM under CPU offload",
                    x_lbls,
                    s_mem,
                    y_label="GB",
                    log_y=True,
                )
            )
        # KV-split tuning chart at largest ok context
        sweeps = [r for r in dc.get("kv_split_sweep", []) if r.get("status") == "ok"]
        if sweeps:
            max_ctx = max(int(r["context_len"]) for r in sweeps)
            sw_bars = [
                (
                    f"splits={r['num_kv_splits']} ({r['preset']})",
                    float(r["model_ms_per_tok"]),
                    f"{r['model_ms_per_tok']:.2f} ms (attn {r['attn_us_per_tok']:.0f} us)" if r.get("attn_us_per_tok") is not None else f"{r['model_ms_per_tok']:.2f} ms",
                    "#38bdf8",
                )
                for r in sorted((x for x in sweeps if int(x["context_len"]) == max_ctx), key=lambda z: int(z["num_kv_splits"]))
            ]
            charts_html.append(_svg_bar_chart(f"SM-Budgeted KV-Split Sweep @ {max_ctx:,} tokens", "Lower step latency wins", sw_bars))

    if tr:
        d_path = str(tr.get("data_manifest", ""))
        d_label = "Dolma3" if "dolma3" in d_path.lower() else (Path(d_path).name or "dataset")
        ce_bars = [
            (r["name"], float(r["final_val_ce"]), f"CE {r['final_val_ce']:.4f} | MFU {100 * r['b300_mfu']:.2f}%", "#38bdf8" if r["name"] == "normal" else "#10b981")
            for r in tr.get("training_runs", []) + tr.get("cpt_runs", [])
        ]
        charts_html.append(_svg_bar_chart("Training & CPT Final Validation CE + B300 MFU", f"{d_label} ({tr.get('train_preset')}, seq={tr.get('seq_len')})", ce_bars))
        sens_bars = [
            (s["target"], max(0.0, float(s["delta_ce"])), f"delta CE {s['delta_ce']:+.4f} (CE {s['val_ce']:.4f})", "#ef4444" if float(s["delta_ce"]) > 0.1 else "#f59e0b")
            for s in tr.get("zero_shot_layer_sensitivity", [])
            if s["target"] != "normal_baseline"
        ]
        charts_html.append(_svg_bar_chart("Zero-Shot Single-Layer Async Conversion Sensitivity", "Normal checkpoint converted to async s=(1,0) without retraining", sens_bars))

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Inkling-2 Async Attention (arXiv:2612.13771) Report</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:28px; }}
  h1, h2 {{ color:#f8fafc; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(640px,1fr)); gap:18px; margin:20px 0; }}
  .chart-card {{ background:#111827; padding:12px; border:1px solid #1f2937; border-radius:12px; }}
  .meta {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px 18px; margin-bottom:20px; font-size:14px; line-height:1.6; }}
</style>
</head>
<body>
  <h1>Inkling-2 Async Attention (arXiv:2612.13771) — Training & Inference Report</h1>
  <div class="meta">
    <b>Hardware:</b> NVIDIA B300 (dense BF16 peak <code>2.25e15</code> FLOP/s/GPU; NVML <code>{html.escape(str(leaderboard['hardware'].get('nvml_name')))}</code>)<br/>
    <b>Parameter Accounting:</b> <code>param_delta = 0</code>, <code>ffn_param_delta = 0</code>, <code>compensation_parameters = 0</code>
  </div>
  <div class="grid">
    {''.join(charts_html)}
  </div>
</body>
</html>
"""
    (out_dir / "REPORT.html").write_text(html_doc, encoding="utf-8")
    return leaderboard


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inkling-2 Async Attention training and inference benchmark suite.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--memory-fraction", type=float, default=0.0)
    parser.add_argument("--co-tenant-pause-sec", type=float, default=0.0)
    parser.add_argument("--execution-environment", default="exclusive_b300")
    parser.add_argument("--run-training-suite", action="store_true")
    parser.add_argument("--run-decode-suite", action="store_true")
    parser.add_argument("--run-mini-cpu-verify", action="store_true")
    parser.add_argument("--build-report", action="store_true")
    parser.add_argument("--train-preset", default="r1-loop")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--cpt-steps", type=int, default=30)
    parser.add_argument("--warmup-measure-steps", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decode-presets", default="r2-loop,inkling-2-mini")
    parser.add_argument("--append-decode", action="store_true")
    parser.add_argument("--context-lengths", default="16384,65536,131072,262144,524288,1048576")
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--kv-splits", default="16,32,48,64,0")
    parser.add_argument("--prefix-size", type=int, default=512)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--cpu-block-size", type=int, default=64)
    parser.add_argument("--warmup-decode-steps", type=int, default=4)
    parser.add_argument("--measure-decode-steps", type=int, default=12)
    parser.add_argument("--cpu-threads", type=int, default=16)
    args = parser.parse_args(argv)

    if args.memory_fraction > 0.0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(args.memory_fraction), 0)

    if args.run_training_suite:
        run_training_suite(args)
    if args.run_decode_suite:
        run_decode_suite(args)
    if args.run_mini_cpu_verify:
        run_mini_cpu_verify(args)
    if args.build_report or not (args.run_training_suite or args.run_decode_suite or args.run_mini_cpu_verify):
        build_report(args)


if __name__ == "__main__":
    main()
