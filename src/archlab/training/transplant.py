"""High-MFU TileLang hybrid attention transplantation trainer, multi-horizon evaluator, and campaign summarizer.

Implements:
- Topology transplantation ('normal', 'simplicial-w2', 'triadic-e16', 'hybrid-24-full-then-lin',
  'hybrid-24-lin-then-full', 'hybrid-24-interleaved', 'hybrid-36-p31', 'hybrid-12-p13')
- Equal-compute staging:
    * 's2'       : 100% FLOPs in end-to-end distillation (Direct Stage 2)
    * 's1_s2'    : 15% FLOPs in OPAL Stage 1 layerwise latent alignment + 85% FLOPs in Stage 2
    * 's1_s2_s3' : 15% FLOPs Stage 1 + 75% FLOPs Stage 2 + 10% FLOPs Stage 3 anchored on-policy rollout distillation
- Schedules: 'cosine' vs 'warmup_cooldown' (WSD)
- Multi-horizon held-out evaluation (N = 512, 2048, 4096) + cached free-running math conclusion Pass@1 & rollout KL
- Verified OSS checkpointing with node-local scratch staging and compact NAS receipts/leaderboards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from archlab.architectures.limite import (
    B300_BF16_PEAK,
    HybridInferenceCache,
    compile_limite_blocks,
    distillation_head,
    distillation_head_losses,
    eager_limite_blocks,
    hybrid_model_flops,
    limite_hidden,
    teacher_attention_latents,
)
from archlab.architectures.limite_conversion import (
    HYBRID_TOPOLOGIES,
    hybrid_metadata,
    load_hybrid_limite,
)
from archlab.architectures.tilelang_quant import set_quant_seed
from archlab.artifacts import atomic_write_json, sha256_file
from archlab.evaluation.math_reward import extract_final_answer, math_reward
from archlab.evaluation.transplant_report import generate_campaign_report


@dataclass
class TransplantConfig:
    run_id: str = "hybrid-dev"
    topology: str = "hybrid-24-interleaved"
    stage_mode: str = "s1_s2"  # 's2' | 's1_s2' | 's1_s2_s3'
    lr_schedule: str = "warmup_cooldown"  # 'cosine' | 'warmup_cooldown'
    nominal_tokens: int = 100_139_008
    sequence: int = 512
    microbatch: int = 128
    accumulation: int = 1
    lr: float = 5e-5
    mixer_lr_mult: float = 6.0
    s1_lr: float = 1.5e-3
    s1_native_lr_mult: float = 0.2
    s1_flop_fraction: float = 0.15
    s3_flop_fraction: float = 0.10
    s3_on_policy_weight: float = 0.5
    s3_rollout_prefix: int = 256
    s3_rollout_refresh_steps: int = 4
    s2_full_cooldown: bool = False
    s3_lr_scale: float = 1.0
    s3_temperature: float = 0.8
    weight_decay: float = 0.0
    alpha: float = 0.5
    temperature: float = 1.0
    short_window: int = 2
    feature_dim: int = 16
    use_short_conv: bool = True
    simplicial_kernel: str = "key_owned"
    precision: str = "bf16"
    fp4_tail_layers: int = 8
    nvfp4_use_sr: bool = True
    nvfp4_use_4over6: bool = True
    mlp_activation: str = "swiglu"
    mlp_softcap: float = 30.0
    qk_norm_mode: str = "rmsnorm"
    qk_l2_clip_threshold: float = 8.0
    block_attn_res: bool = False
    block_attn_res_interval: int = 8
    use_tilelang_fused_ops: bool = False
    compile: bool = True
    compile_backend: str = "aot_eager"
    compile_head: bool = True
    head_chunk: int = 8192
    seed: int = 42
    data_seed: int = 42
    warmup_measure_steps: int = 2
    target_mfu: float = 0.30
    eval_horizons: list[int] = field(default_factory=lambda: [512, 2048, 4096])
    eval_batches_per_horizon: int = 0  # 0 = full validation split
    eval_rollout_cases: int = 128
    eval_rollout_prefix: int = 1536
    eval_rollout_new_tokens: int = 192
    eval_rollout_batch: int = 16
    save_checkpoint: bool = True
    stop_after_steps: int = 0  # >0 for quick MFU qualification probes
    model_snapshot: str = "/mnt/oss/models/limite-1b-base-cc612bafcd4a"
    teacher_snapshot: str = "/mnt/oss/models/limite-1b-base-cc612bafcd4a"
    data_root: str = "/mnt/oss/experiments/limite-higher-order-20261101/data/rl142-verified-solutions-v1"
    nas_campaign_root: str = "/mnt/nas/evergreen/arch/results/transplant/hybrid-20261112"
    oss_checkpoint_root: str = "/mnt/oss/evergreen/arch/checkpoints/hybrid-transplant-20261112"
    local_scratch_root: str = "/tmp/archlab-transplant"


def verify_oss_mount(target_path: str | Path) -> str:
    """Ensure target_path resides on an active OSS FUSE mount; never silently fall back to NAS."""
    resolved = str(Path(target_path).resolve())
    best_mount, best_fs = "", ""
    with open("/proc/mounts", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            mnt, fstype = parts[1], parts[2]
            if (resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best_mount):
                best_mount, best_fs = mnt, fstype
    if "ossfs" not in best_fs:
        raise RuntimeError(
            f"Refusing to write OSS artifact to {resolved}: mount={best_mount!r} fstype={best_fs!r} (expected fuse.ossfs*)"
        )
    return f"{best_mount}:{best_fs}"


def compute_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    schedule: str,
    *,
    min_lr_ratio: float = 0.05,
    warmup_steps: int | None = None,
) -> float:
    """Learning-rate schedule over [0, total_steps)."""
    if warmup_steps is not None:
        if schedule != "cosine" or not 0 <= warmup_steps < total_steps:
            raise ValueError("explicit warmup requires cosine and fewer warmup than training steps")
        # Apply the rate at the number of completed updates. A positive warmup
        # starts the first optimizer update at zero, as in Megatron's scheduler.
        if step < warmup_steps:
            return peak_lr * step / warmup_steps
        decay = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * decay)) / 2.0)
    if total_steps <= 1:
        return peak_lr
    if schedule == "constant":
        warmup = max(1, min(200, math.ceil(total_steps * 0.04)))
        return peak_lr * min(1.0, (step + 1) / warmup)
    if schedule == "wsd":
        warmup = max(1, min(200, math.ceil(total_steps * 0.05)))
        decay_steps = max(1, math.ceil(total_steps * 0.15))
        stable_end = max(warmup, total_steps - decay_steps)
        if step + 1 <= warmup:
            return peak_lr * (step + 1) / warmup
        if step + 1 <= stable_end:
            return peak_lr
        d_prog = (step + 1 - stable_end) / max(1, total_steps - stable_end)
        return peak_lr * max(min_lr_ratio, 1.0 - (1.0 - min_lr_ratio) * d_prog)
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    min_lr = peak_lr * min_lr_ratio
    warmup_frac = 0.08
    if progress < warmup_frac:
        return peak_lr * (step + 1) / max(1, round(warmup_frac * total_steps))
    if schedule == "cosine":
        t = (progress - warmup_frac) / max(1e-8, 1.0 - warmup_frac)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(t, 1.0)))
    if schedule == "warmup_cooldown":
        cooldown_start = 0.80
        if progress < cooldown_start:
            return peak_lr
        t = (progress - cooldown_start) / (1.0 - cooldown_start)
        return peak_lr - (peak_lr - min_lr) * min(max(t, 0.0), 1.0)
    raise ValueError(f"unknown lr_schedule: {schedule}")


class PackedWindows:
    """Node-local mmap cache of document-contained windows identical in order/masking to nanoarch.Windows."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        sequence: int,
        seed: int,
        scratch_root: str | Path,
        *,
        rank: int = 0,
        world_size: int = 1,
    ):
        data_root = Path(data_root)
        manifest = json.loads((data_root / "manifest.json").read_text())
        spec = manifest["files"][split]
        parquet_path = data_root / spec["name"]
        expected_sha = spec["sha256"]
        cache_key = f"{expected_sha[:16]}_{split}_N{sequence}_s{seed}"
        cache_dir = Path(scratch_root) / "packed-windows" / cache_key
        ready_path = cache_dir / "READY.json"

        if rank == 0 and not ready_path.exists():
            self._build_cache(parquet_path, expected_sha, split, sequence, seed, cache_dir)
        if world_size > 1:
            dist.barrier()

        self.meta = json.loads(ready_path.read_text())
        self.sequence = int(sequence)
        self.num_windows = int(self.meta["windows"])
        self.ids = np.load(cache_dir / "ids.npy", mmap_mode="r")
        self.masks = np.load(cache_dir / "masks.npy", mmap_mode="r")

    @staticmethod
    def _build_cache(
        parquet_path: Path,
        expected_sha: str,
        split: str,
        sequence: int,
        seed: int,
        cache_dir: Path,
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if sha256_file(parquet_path) != expected_sha:
            raise ValueError(f"dataset checksum mismatch: {parquet_path}")
        staging = cache_dir.parent / f".{cache_dir.name}.tmp.{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)

        batches = list(
            pq.ParquetFile(parquet_path).iter_batches(
                batch_size=256, columns=["input_ids", "loss_mask", "problem_sha256"]
            )
        )
        table = pa.Table.from_batches(batches).combine_chunks()
        ids_col, masks_col = table["input_ids"].chunk(0), table["loss_mask"].chunk(0)
        hashes = sorted(set(table["problem_sha256"].to_pylist()))

        windows = []
        skipped_rows = skipped_tokens = skipped_sup = 0
        repeated_ctx = overlap_masked = retained_sup = tail_wins = 0
        for row in range(len(ids_col)):
            r_ids = ids_col[row].values
            r_masks = masks_col[row].values.to_numpy(zero_copy_only=False)
            if len(r_ids) != len(r_masks):
                raise ValueError("unaligned loss_mask")
            if len(r_ids) <= sequence:
                skipped_rows += 1
                skipped_tokens += len(r_ids)
                skipped_sup += int(r_masks[1:].sum())
                continue
            row_wins = []
            starts = range(0, len(r_ids) - sequence, sequence)
            for st in starts:
                if r_masks[st + 1 : st + sequence + 1].any():
                    row_wins.append((row, st, 0))
            covered_end = starts[-1] + sequence
            if covered_end < len(r_ids) - 1:
                st = len(r_ids) - sequence - 1
                overlap = covered_end - st
                if r_masks[covered_end + 1 :].any():
                    row_wins.append((row, st, overlap))
                    tail_wins += 1
                    overlap_masked += int(r_masks[st + 1 : covered_end + 1].sum())
            last_end = -1
            for _, st, _ in row_wins:
                repeated_ctx += max(0, last_end - st + 1)
                last_end = st + sequence
            retained_sup += int(r_masks[1:].sum())
            windows.extend(row_wins)

        order = np.random.default_rng(seed).permutation(len(windows))
        ordered = [windows[int(i)] for i in order]
        order_sha = hashlib.sha256(json.dumps(ordered).encode()).hexdigest()

        n_win = len(ordered)
        ids_mm = np.lib.format.open_memmap(
            staging / "ids.npy", mode="w+", dtype=np.int32, shape=(n_win, sequence + 1)
        )
        masks_mm = np.lib.format.open_memmap(
            staging / "masks.npy", mode="w+", dtype=np.uint8, shape=(n_win, sequence)
        )
        for idx, (row, st, overlap) in enumerate(ordered):
            ids_mm[idx] = ids_col[row].values.slice(st, sequence + 1).to_numpy(zero_copy_only=False)
            m = masks_col[row].values.slice(st + 1, sequence).to_numpy(zero_copy_only=False).copy()
            if overlap:
                m[:overlap] = 0
            masks_mm[idx] = m
        ids_mm.flush()
        masks_mm.flush()
        meta = {
            "path": str(parquet_path),
            "split": split,
            "sha256": expected_sha,
            "rows": len(ids_col),
            "windows": n_win,
            "sequence": sequence,
            "order_sha256": order_sha,
            "problem_hashes_sha256": hashlib.sha256(json.dumps(hashes).encode()).hexdigest(),
            "problem_hashes": hashes,
            "tail_windows": tail_wins,
            "repeated_context_tokens": repeated_ctx,
            "overlap_masked_supervised_tokens": overlap_masked,
            "retained_supervised_tokens": retained_sup,
            "skipped_short_rows": skipped_rows,
            "skipped_short_tokens": skipped_tokens,
            "skipped_short_supervised_tokens": skipped_sup,
        }
        atomic_write_json(staging / "READY.json", meta)
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        os.replace(staging, cache_dir)

    def assert_disjoint(self, other: PackedWindows) -> None:
        if set(self.meta["problem_hashes"]) & set(other.meta["problem_hashes"]):
            raise ValueError("train/validation problem overlap detected")

    def receipt(self) -> dict:
        return {k: v for k, v in self.meta.items() if k != "problem_hashes"}

    def batch_from_offset(
        self, start_index: int, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.num_windows
        s = start_index % n
        if s + batch_size <= n:
            raw_ids = np.array(self.ids[s : s + batch_size], copy=True)
            raw_masks = np.array(self.masks[s : s + batch_size], copy=True)
        else:
            idxs = np.arange(start_index, start_index + batch_size) % n
            raw_ids = np.array(self.ids[idxs], copy=True)
            raw_masks = np.array(self.masks[idxs], copy=True)
        vals = torch.from_numpy(raw_ids).to(device=device, dtype=torch.long, non_blocking=True)
        masks = torch.from_numpy(raw_masks).to(device=device, dtype=torch.float32, non_blocking=True)
        return vals[:, :-1].contiguous(), vals[:, 1:].contiguous(), masks


def load_or_build_rollout_cases(
    data_root: str | Path,
    model_snapshot: str | Path,
    scratch_root: str | Path,
    prefix_len: int,
    max_cases: int,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> list[dict]:
    """Build deterministic held-out math conclusion rollout cases from validation.parquet."""
    data_root = Path(data_root)
    manifest = json.loads((data_root / "manifest.json").read_text())
    val_spec = manifest["files"]["validation"]
    cache_path = (
        Path(scratch_root)
        / "packed-windows"
        / f"rollout_cases_{val_spec['sha256'][:16]}_P{prefix_len}.json"
    )
    if rank == 0 and not cache_path.exists():
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_snapshot), trust_remote_code=True)
        table = pq.read_table(data_root / val_spec["name"], columns=["uuid", "input_ids"])
        cases = []
        for idx in range(table.num_rows):
            ids = table["input_ids"][idx].as_py()
            if len(ids) < prefix_len + 96:
                continue
            tail_tokens = ids[-896:]
            tail_text = tok.decode(tail_tokens, skip_special_tokens=False).replace("<|endoftext|>", "")
            gold = extract_final_answer(tail_text)
            if gold is None:
                continue
            # Cut ~128 tokens before the end so the student must synthesize the final conclusion & \boxed{gold}
            # using long-horizon (>1025 token) context from the reasoning trace!
            cut = len(ids) - min(128, max(32, len(ids) - prefix_len))
            if cut < prefix_len:
                continue
            # Verify gold answer isn't already leaked inside the last 64 tokens of the prefix
            leak_check = tok.decode(ids[cut - 64 : cut], skip_special_tokens=False)
            if r"\boxed" in leak_check:
                # Step further back before \boxed
                while cut - 32 >= prefix_len and r"\boxed" in tok.decode(
                    ids[cut - 96 : cut], skip_special_tokens=False
                ):
                    cut -= 32
            if r"\boxed" in tok.decode(ids[cut - 48 : cut], skip_special_tokens=False):
                continue
            cases.append(
                {
                    "uuid": str(table["uuid"][idx].as_py()),
                    "row": idx,
                    "cut": cut,
                    "prefix_ids": ids[cut - prefix_len : cut],
                    "gold": gold,
                }
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cache_path, {"cases": cases})
    if world_size > 1:
        dist.barrier()
    all_cases = json.loads(cache_path.read_text())["cases"]
    return all_cases[:max_cases] if max_cases > 0 else all_cases


class DifferentialMasterAdamW:
    """Multi-tensor foreach FP32 Master-Weight AdamW with separate LR multipliers per parameter group."""

    def __init__(
        self,
        named_parameters: list[tuple[str, nn.Parameter]],
        base_lr: float,
        weight_decay: float,
        *,
        mixer_lr_mult: float = 1.0,
    ):
        backbone_params, backbone_masters = [], []
        mixer_params, mixer_masters = [], []
        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            m = nn.Parameter(p.detach().float().clone())
            if "short_kv_delta" in name or "triadic_" in name or "attn_res" in name:
                mixer_params.append(p)
                mixer_masters.append(m)
            else:
                backbone_params.append(p)
                backbone_masters.append(m)

        self.groups_meta: list[tuple[list[nn.Parameter], list[nn.Parameter], float]] = []
        opt_groups = []
        if backbone_masters:
            self.groups_meta.append((backbone_params, backbone_masters, 1.0))
            opt_groups.append({"params": backbone_masters, "lr": base_lr})
        if mixer_masters:
            self.groups_meta.append((mixer_params, mixer_masters, float(mixer_lr_mult)))
            opt_groups.append({"params": mixer_masters, "lr": base_lr * mixer_lr_mult})

        self.all_params = backbone_params + mixer_params
        self.all_masters = backbone_masters + mixer_masters
        use_fused = bool(self.all_masters and self.all_masters[0].is_cuda)
        self.optimizer = torch.optim.AdamW(
            opt_groups, lr=base_lr, betas=(0.9, 0.95), weight_decay=weight_decay, fused=use_fused
        )

        # Pre-allocate persistent FP32 master gradient buffers and bucket by parameter dtype
        for m in self.all_masters:
            m.grad = torch.zeros_like(m)
        self._dtype_buckets: list[
            tuple[list[nn.Parameter], list[nn.Parameter], list[torch.Tensor]]
        ] = []
        by_dtype: dict[
            torch.dtype, tuple[list[nn.Parameter], list[nn.Parameter], list[torch.Tensor]]
        ] = {}
        for p, m in zip(self.all_params, self.all_masters, strict=True):
            bucket = by_dtype.setdefault(p.dtype, ([], [], []))
            bucket[0].append(p)
            bucket[1].append(m)
            bucket[2].append(m.grad)
        self._dtype_buckets = list(by_dtype.values())

    def zero_grad(self) -> None:
        for p in self.all_params:
            p.grad = None

    @torch.no_grad()
    def step(self, current_base_lr: float) -> torch.Tensor:
        for opt_group, (_ps, _ms, mult) in zip(
            self.optimizer.param_groups, self.groups_meta, strict=True
        ):
            opt_group["lr"] = current_base_lr * mult
        for ps, _ms, m_grads in self._dtype_buckets:
            p_grads = [p.grad for p in ps]
            if all(g is not None for g in p_grads):
                torch._foreach_copy_(m_grads, p_grads)
            else:
                for mg, pg in zip(m_grads, p_grads, strict=True):
                    if pg is None:
                        mg.zero_()
                    else:
                        mg.copy_(pg)
        norm = torch.nn.utils.clip_grad_norm_(self.all_masters, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        for ps, ms, _mgs in self._dtype_buckets:
            torch._foreach_copy_(ps, ms)
        return norm

    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "masters": [m.detach().cpu() for m in self.all_masters],
        }

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        for p, m, saved in zip(self.all_params, self.all_masters, state["masters"], strict=True):
            m.data.copy_(saved.to(m.device))
            p.data.copy_(m.data)


class _StudentForwardWrapper(nn.Module):
    def __init__(self, student: nn.Module):
        super().__init__()
        self.student = student

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return limite_hidden(self.student, input_ids).last_hidden_state


class _Stage1AlignmentWrapper(nn.Module):
    """Runs ONLY transplanted Triadic attention mixers on clean teacher pre-attention latents."""

    def __init__(self, student: nn.Module, layer_indices: list[int]):
        super().__init__()
        self.layer_indices = layer_indices
        self.mixers = nn.ModuleList([student.model.layers[idx].self_attn for idx in layer_indices])

    def forward(
        self,
        latents: dict[int, tuple[torch.Tensor, torch.Tensor]],
        value_embeds: torch.Tensor | None,
        cosine: torch.Tensor,
        sine: torch.Tensor,
    ) -> torch.Tensor:
        losses = []
        for idx, mixer in zip(self.layer_indices, self.mixers, strict=True):
            attn_in, teacher_out = latents[idx]
            student_out, _ = mixer(attn_in, value_embeds, cosine, sine, None, None, False, False)
            diff_sq = (student_out.float() - teacher_out.float()).pow(2).mean()
            ref_sq = teacher_out.float().pow(2).mean().clamp_min(1e-6)
            losses.append(diff_sq / ref_sq)
        return torch.stack(losses).mean()


@torch.no_grad()
def generate_cached_rollout(
    model: nn.Module,
    prefix_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Fast batched O(1)-state/KV-cached free-running generation returning [B, prefix_len + max_new_tokens]."""
    was_training = model.training
    model.eval()
    bsz, pre_len = prefix_ids.shape
    total_len = pre_len + max_new_tokens
    cache = HybridInferenceCache(model, batch_size=bsz, max_seq_len=total_len, device=prefix_ids.device)
    out_ids = torch.empty((bsz, total_len), dtype=torch.long, device=prefix_ids.device)
    out_ids[:, :pre_len] = prefix_ids

    logits_last = model(
        prefix_ids, logits_to_keep=1, past_key_values=cache, use_cache=True
    ).logits[:, -1, :]
    for step in range(max_new_tokens):
        if greedy or temperature <= 0.0:
            next_tok = logits_last.argmax(dim=-1, keepdim=True)
        else:
            probs = (logits_last / temperature).softmax(dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        out_ids[:, pre_len + step : pre_len + step + 1] = next_tok
        if step + 1 < max_new_tokens:
            logits_last = model(
                next_tok, logits_to_keep=1, past_key_values=cache, use_cache=True
            ).logits[:, -1, :]

    if was_training:
        model.train()
    return out_ids


@torch.no_grad()
def evaluate_multi_horizon(
    cfg: TransplantConfig,
    student: nn.Module,
    teacher: nn.Module,
    val_windows: dict[int, PackedWindows],
    rollout_cases: list[dict],
    tokenizer,
    device: torch.device,
    rank: int,
    world_size: int,
    tag: str,
    step: int,
) -> dict:
    """Evaluate student across held-out N={512,2048,4096} windows AND free-running math Pass@1 + rollout KL."""
    t0 = time.perf_counter()
    was_training = student.training
    student.eval()
    results: dict[str, object] = {"tag": tag, "step": step, "horizons": {}}

    with eager_limite_blocks(student), eager_limite_blocks(teacher):
        for horizon, win in val_windows.items():
            # Scale eval batch inversely with horizon to keep memory bounded and fast
            eb_mb = max(4, min(64, (cfg.microbatch * cfg.sequence) // horizon))
            full_batches = math.ceil(win.num_windows / (world_size * eb_mb))
            n_batches = (
                min(cfg.eval_batches_per_horizon, full_batches)
                if cfg.eval_batches_per_horizon > 0
                else full_batches
            )
            totals = torch.zeros(3, device=device, dtype=torch.float64)
            for b in range(n_batches):
                base_idx = (b * world_size + rank) * eb_mb
                x, y, mask = win.batch_from_offset(base_idx, eb_mb, device)
                valid_rows = torch.tensor(
                    [base_idx + i < win.num_windows for i in range(eb_mb)],
                    device=device,
                    dtype=mask.dtype,
                )[:, None]
                mask = mask * valid_rows
                sh = limite_hidden(student, x).last_hidden_state
                th = limite_hidden(teacher, x).last_hidden_state
                # Uncompiled _head_loss_chunk handles variable horizon shapes without Dynamo recompile
                _, ce, kl = distillation_head_losses(
                    student,
                    sh,
                    teacher,
                    th,
                    y,
                    mask,
                    alpha=cfg.alpha,
                    temperature=cfg.temperature,
                    chunk_size=min(cfg.head_chunk, 4096),
                    normalizer=1.0,
                    compile_backend=None,
                )
                totals += torch.stack((ce.double(), kl.double(), mask.sum().double()))
                del x, y, mask, sh, th, ce, kl
            if world_size > 1:
                dist.all_reduce(totals)
            sup_toks = max(1.0, totals[2].item())
            results["horizons"][str(horizon)] = {
                "ce": (totals[0] / sup_toks).item(),
                "kl": (totals[1] / sup_toks).item(),
                "ppl": math.exp(min(20.0, (totals[0] / sup_toks).item())),
                "supervised_tokens": int(totals[2].item()),
            }

        # Free-running prefix-conditioned math conclusion Pass@1 + On-Policy Rollout Teacher KL
        if rollout_cases and cfg.eval_rollout_cases > 0:
            my_cases = rollout_cases[rank::world_size]
            rb = cfg.eval_rollout_batch
            pass_sum = 0.0
            boxed_sum = 0.0
            case_count = 0.0
            rollout_kl_sum = 0.0
            rollout_tok_sum = 0.0
            eos_id = getattr(tokenizer, "eos_token_id", 0) or 0

            for start in range(0, len(my_cases), rb):
                chunk_cases = my_cases[start : start + rb]
                actual_b = len(chunk_cases)
                prefixes = torch.tensor(
                    [c["prefix_ids"] for c in chunk_cases], dtype=torch.long, device=device
                )
                full_seq = generate_cached_rollout(
                    student, prefixes, cfg.eval_rollout_new_tokens, greedy=True
                )
                gen_tokens = full_seq[:, prefixes.shape[1] :]
                # Compute teacher-vs-student forward KL on the generated rollout tokens
                x_roll = full_seq[:, :-1].contiguous()
                y_roll = full_seq[:, 1:].contiguous()
                m_roll = torch.zeros_like(y_roll, dtype=torch.float32)
                p_len = prefixes.shape[1]
                for bi in range(actual_b):
                    gen_list = gen_tokens[bi].tolist()
                    stop = gen_list.index(eos_id) + 1 if eos_id in gen_list else len(gen_list)
                    m_roll[bi, p_len - 1 : p_len - 1 + stop] = 1.0
                    text = tokenizer.decode(gen_list[:stop], skip_special_tokens=False).replace(
                        "<|endoftext|>", ""
                    )
                    # Balance any <think> opened earlier in the prefix if </think> appears in completion
                    if "</think>" in text and "<think>" not in text:
                        text = "<think>" + text
                    if extract_final_answer(text) is not None:
                        boxed_sum += 1.0
                    pass_sum += float(math_reward(text, chunk_cases[bi]["gold"]) > 0.5)
                    case_count += 1.0

                sh = limite_hidden(student, x_roll).last_hidden_state
                th = limite_hidden(teacher, x_roll).last_hidden_state
                _, _ce_r, kl_r = distillation_head_losses(
                    student,
                    sh,
                    teacher,
                    th,
                    y_roll,
                    m_roll,
                    alpha=1.0,
                    temperature=1.0,
                    chunk_size=min(cfg.head_chunk, 4096),
                    normalizer=1.0,
                    compile_backend=None,
                )
                rollout_kl_sum += float(kl_r.item())
                rollout_tok_sum += float(m_roll.sum().item())
                del full_seq, gen_tokens, x_roll, y_roll, m_roll, sh, th, kl_r

            r_stats = torch.tensor(
                [pass_sum, boxed_sum, case_count, rollout_kl_sum, rollout_tok_sum],
                device=device,
                dtype=torch.float64,
            )
            if world_size > 1:
                dist.all_reduce(r_stats)
            n_cases = max(1.0, r_stats[2].item())
            n_rtoks = max(1.0, r_stats[4].item())
            results["rollout_math"] = {
                "cases": int(r_stats[2].item()),
                "prefix_tokens": cfg.eval_rollout_prefix,
                "max_new_tokens": cfg.eval_rollout_new_tokens,
                "pass_at_1": (r_stats[0] / n_cases).item(),
                "boxed_rate": (r_stats[1] / n_cases).item(),
                "rollout_teacher_kl": (r_stats[3] / n_rtoks).item(),
                "generated_tokens": int(r_stats[4].item()),
            }

    if was_training:
        student.train()
    torch.cuda.empty_cache()
    results["eval_seconds"] = round(time.perf_counter() - t0, 3)
    h512 = results["horizons"].get("512", {})
    results["ce_512"] = h512.get("ce")
    results["kl_512"] = h512.get("kl")
    results["ce_2048"] = results["horizons"].get("2048", {}).get("ce")
    results["ce_4096"] = results["horizons"].get("4096", {}).get("ce")
    if rank == 0:
        print(json.dumps({"event": "evaluation", "run_id": cfg.run_id, **results}), flush=True)
    return results


def compute_equal_flop_plan(cfg: TransplantConfig, student: nn.Module, world_size: int) -> dict:
    """Compute exact per-stage step counts so 's2', 's1_s2', and 's1_s2_s3' spend equal total FLOPs."""
    schedule = tuple(student.hybrid_schedule)
    triadic_layers = sorted(i for i, k in enumerate(schedule) if k == "triadic")
    tokens_per_step = world_size * cfg.microbatch * cfg.accumulation * cfg.sequence

    f_teacher = hybrid_model_flops(
        student.config, cfg.sequence, ("normal",) * len(schedule), backward=False
    ).total_per_token
    f_student_train = hybrid_model_flops(
        student.config,
        cfg.sequence,
        schedule,
        short_window=cfg.short_window,
        feature_dim=cfg.feature_dim,
        backward=True,
    ).total_per_token
    f_student_fwd = hybrid_model_flops(
        student.config,
        cfg.sequence,
        schedule,
        short_window=cfg.short_window,
        feature_dim=cfg.feature_dim,
        backward=False,
    ).total_per_token

    flops_per_s2_tok = f_teacher + f_student_train
    flops_per_s2_step = tokens_per_step * flops_per_s2_tok
    direct_s2_steps = max(1, round(cfg.nominal_tokens / tokens_per_step))
    budget_flops = direct_s2_steps * flops_per_s2_step

    if triadic_layers:
        f_s1_student = hybrid_model_flops(
            student.config,
            cfg.sequence,
            schedule,
            short_window=cfg.short_window,
            feature_dim=cfg.feature_dim,
            backward=True,
            stage1_only_layers=set(triadic_layers),
        ).total_per_token
        flops_per_s1_tok = f_teacher + f_s1_student
        flops_per_s1_step = tokens_per_step * flops_per_s1_tok
    else:
        flops_per_s1_tok = 0.0
        flops_per_s1_step = 0.0

    # Stage 3 step generates (sequence - s3_rollout_prefix) tokens amortized over s3_rollout_refresh_steps
    # on half the batch (or refreshes a rollout pool) + runs 1 full student+teacher distillation step.
    gen_frac = (cfg.sequence - cfg.s3_rollout_prefix) / cfg.sequence
    flops_per_s3_tok = flops_per_s2_tok + cfg.s3_on_policy_weight * gen_frac * f_student_fwd
    flops_per_s3_step = tokens_per_step * flops_per_s3_tok

    if cfg.stage_mode == "s2":
        s1_steps, s2_steps, s3_steps = 0, direct_s2_steps, 0
    elif cfg.stage_mode == "s1_s2":
        if triadic_layers:
            s1_steps = max(1, round(cfg.s1_flop_fraction * budget_flops / flops_per_s1_step))
            rem = max(flops_per_s2_step, budget_flops - s1_steps * flops_per_s1_step)
            s2_steps = max(1, round(rem / flops_per_s2_step))
        else:
            s1_steps, s2_steps = 0, direct_s2_steps
        s3_steps = 0
    elif cfg.stage_mode == "s1_s2_s3":
        s1_steps = (
            max(1, round(cfg.s1_flop_fraction * budget_flops / flops_per_s1_step))
            if triadic_layers
            else 0
        )
        s3_steps = max(1, round(cfg.s3_flop_fraction * budget_flops / flops_per_s3_step))
        rem = max(
            flops_per_s2_step,
            budget_flops - s1_steps * flops_per_s1_step - s3_steps * flops_per_s3_step,
        )
        s2_steps = max(1, round(rem / flops_per_s2_step))
    else:
        raise ValueError(f"unknown stage_mode: {cfg.stage_mode}")

    planned_flops = (
        s1_steps * flops_per_s1_step
        + s2_steps * flops_per_s2_step
        + s3_steps * flops_per_s3_step
    )
    return {
        "stage_mode": cfg.stage_mode,
        "tokens_per_step": tokens_per_step,
        "direct_s2_steps": direct_s2_steps,
        "target_budget_flops": budget_flops,
        "planned_total_flops": planned_flops,
        "flop_parity_ratio": planned_flops / budget_flops,
        "s1_steps": s1_steps,
        "s2_steps": s2_steps,
        "s3_steps": s3_steps,
        "triadic_layers": triadic_layers,
        "flops_per_token": {
            "teacher_fwd": f_teacher,
            "student_train": f_student_train,
            "student_fwd": f_student_fwd,
            "s1_step_per_token": flops_per_s1_tok,
            "s2_step_per_token": flops_per_s2_tok,
            "s3_step_per_token": flops_per_s3_tok,
        },
        "flops_per_step": {
            "s1": flops_per_s1_step,
            "s2": flops_per_s2_step,
            "s3": flops_per_s3_step,
        },
    }


def save_oss_checkpoint(
    cfg: TransplantConfig,
    student: nn.Module,
    plan: dict,
    summary: dict,
    nas_run_dir: Path,
) -> dict:
    """Stage checkpoint on node-local scratch, verify OSS mount, publish to OSS, and link on NAS."""
    oss_mount = verify_oss_mount(cfg.oss_checkpoint_root)
    oss_dir = Path(cfg.oss_checkpoint_root) / cfg.run_id
    oss_ckpt = oss_dir / "checkpoint.pt"
    local_dir = Path(cfg.local_scratch_root) / "ckpt-stage" / f"{cfg.run_id}.{os.getpid()}"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt = local_dir / "checkpoint.pt"

    payload = {
        "format": "archlab-hybrid-transplant-ckpt-v1",
        "run_id": cfg.run_id,
        "config": asdict(cfg),
        "architecture": hybrid_metadata(student),
        "plan": plan,
        "summary": summary,
        "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
    }
    torch.save(payload, local_ckpt)
    size_bytes = local_ckpt.stat().st_size
    ckpt_sha = sha256_file(local_ckpt)

    oss_dir.mkdir(parents=True, exist_ok=True)
    oss_tmp = oss_dir / f".checkpoint.pt.tmp.{os.getpid()}"
    shutil.copyfile(local_ckpt, oss_tmp)
    os.replace(oss_tmp, oss_ckpt)
    shutil.rmtree(local_dir, ignore_errors=True)

    link_path = nas_run_dir / "checkpoint.pt"
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(oss_ckpt)
    return {
        "oss_mount": oss_mount,
        "oss_path": str(oss_ckpt),
        "nas_symlink": str(link_path),
        "bytes": size_bytes,
        "sha256": ckpt_sha,
    }


def _warmup_tilelang_kernels(
    cfg: TransplantConfig,
    student: nn.Module,
    teacher: nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
) -> None:
    """Rank-staggered TileLang JIT warmup with RNG preservation before torch.compile / DDP."""
    if device.type != "cuda":
        return
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device)

    def _dummy() -> None:
        x_w = torch.zeros((cfg.microbatch, cfg.sequence), dtype=torch.long, device=device)
        with torch.no_grad():
            th_w = limite_hidden(teacher, x_w).last_hidden_state
        out_w = limite_hidden(student, x_w).last_hidden_state
        y_w = torch.zeros_like(x_w)
        m_w = torch.ones_like(x_w, dtype=torch.float32)
        tok_w = min(256, cfg.sequence)
        loss_w, _, _ = distillation_head(
            student,
            out_w[:1, :tok_w],
            teacher,
            th_w[:1, :tok_w],
            y_w[:1, :tok_w],
            m_w[:1, :tok_w],
            alpha=float(cfg.alpha),
            temperature=float(cfg.temperature),
            chunk_size=min(256, cfg.head_chunk),
        )
        (out_w.float().sum() * 0.0 + loss_w).backward()
        student.zero_grad(set_to_none=True)
        if not cfg.stop_after_steps:
            student.eval()
            with torch.no_grad():
                tok_e = min(512, cfg.sequence)
                sh_e = limite_hidden(student, x_w[:1, :tok_e]).last_hidden_state
                th_e = limite_hidden(teacher, x_w[:1, :tok_e]).last_hidden_state
                distillation_head_losses(
                    student,
                    sh_e,
                    teacher,
                    th_e,
                    y_w[:1, :tok_e],
                    m_w[:1, :tok_e],
                    alpha=float(cfg.alpha),
                    temperature=float(cfg.temperature),
                    chunk_size=min(512, cfg.head_chunk),
                )
            student.train()
            del sh_e, th_e
        del x_w, th_w, out_w, y_w, m_w, loss_w

    if rank == 0:
        _dummy()
        torch.cuda.synchronize()
    if world_size > 1:
        dist.barrier()
    if rank != 0:
        _dummy()
        torch.cuda.synchronize()
    if world_size > 1:
        dist.barrier()

    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state, device)
    set_quant_seed(cfg.seed + 1009 * rank)
    student.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()


def run_transplant(cfg: TransplantConfig) -> dict:
    """Execute full multi-stage hybrid transplantation run under torchrun / single-GPU."""
    run_wall_start = time.perf_counter()
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed and not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    set_quant_seed(cfg.seed + 1009 * rank)

    nas_run_dir = Path(cfg.nas_campaign_root) / "runs" / cfg.run_id
    metrics_path = nas_run_dir / "metrics.jsonl"
    if rank == 0:
        if cfg.save_checkpoint:
            verify_oss_mount(cfg.oss_checkpoint_root)
        nas_run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("", encoding="utf-8")

    # 1. Node-local mmap windows + rollout cases
    train_win = PackedWindows(
        cfg.data_root,
        "train",
        cfg.sequence,
        cfg.data_seed,
        cfg.local_scratch_root,
        rank=rank,
        world_size=world_size,
    )
    val_windows: dict[int, PackedWindows] = {}
    for h in cfg.eval_horizons:
        vw = PackedWindows(
            cfg.data_root,
            "validation",
            int(h),
            cfg.data_seed,
            cfg.local_scratch_root,
            rank=rank,
            world_size=world_size,
        )
        train_win.assert_disjoint(vw)
        val_windows[int(h)] = vw

    rollout_cases = (
        load_or_build_rollout_cases(
            cfg.data_root,
            cfg.model_snapshot,
            cfg.local_scratch_root,
            cfg.eval_rollout_prefix,
            cfg.eval_rollout_cases,
            rank=rank,
            world_size=world_size,
        )
        if cfg.eval_rollout_cases > 0 and not cfg.stop_after_steps
        else []
    )
    tokenizer = None
    if rollout_cases:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_snapshot, trust_remote_code=True)

    # 2. Load student & frozen teacher on B300
    student = load_hybrid_limite(
        cfg.model_snapshot,
        cfg.topology,
        short_window=cfg.short_window,
        feature_dim=cfg.feature_dim,
        seed=cfg.seed,
        device=device,
        backend="tilelang",
        simplicial_kernel=cfg.simplicial_kernel,
        use_short_conv=cfg.use_short_conv,
        precision=cfg.precision,
        fp4_tail_layers=cfg.fp4_tail_layers,
        nvfp4_use_sr=cfg.nvfp4_use_sr,
        nvfp4_use_4over6=cfg.nvfp4_use_4over6,
        mlp_activation=cfg.mlp_activation,
        mlp_softcap=cfg.mlp_softcap,
        qk_norm_mode=cfg.qk_norm_mode,
        qk_l2_clip_threshold=cfg.qk_l2_clip_threshold,
        block_attn_res=cfg.block_attn_res,
        block_attn_res_interval=cfg.block_attn_res_interval,
        use_tilelang_fused_ops=cfg.use_tilelang_fused_ops,
    )
    teacher = load_hybrid_limite(
        cfg.teacher_snapshot,
        "normal",
        short_window=cfg.short_window,
        feature_dim=cfg.feature_dim,
        seed=cfg.seed,
        device=device,
        backend="tilelang",
        simplicial_kernel=cfg.simplicial_kernel,
        use_short_conv=False,
        precision="bf16",
        block_attn_res=False,
        use_tilelang_fused_ops=cfg.use_tilelang_fused_ops,
    )
    teacher.eval().requires_grad_(False)
    student.train()

    base_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    param_delta = student_params - base_params
    timed_scope = (
        f"s2 steps > {cfg.warmup_measure_steps} "
        "(NVIDIA B300 dense BF16 peak 2.25e15 FLOP/s/GPU)"
    )

    plan = compute_equal_flop_plan(cfg, student, world_size)
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "run_start",
                    "run_id": cfg.run_id,
                    "host": socket.gethostname(),
                    "world_size": world_size,
                    "hardware": "NVIDIA B300",
                    "topology": cfg.topology,
                    "precision": cfg.precision,
                    "stage_mode": cfg.stage_mode,
                    "lr_schedule": cfg.lr_schedule,
                    "base_params": base_params,
                    "student_params": student_params,
                    "param_delta": param_delta,
                    "useful_model_flops_per_s2_step": plan["flops_per_step"]["s2"],
                    "timed_scope": timed_scope,
                    "plan": plan,
                }
            ),
            flush=True,
        )

    _warmup_tilelang_kernels(cfg, student, teacher, device, rank, world_size)

    if cfg.compile:
        torch._dynamo.config.recompile_limit = 128
        torch._dynamo.config.accumulated_recompile_limit = 256
        compile_limite_blocks(student, backend=cfg.compile_backend)
        compile_limite_blocks(teacher, backend=cfg.compile_backend)

    head_compile_backend = cfg.compile_backend if (cfg.compile and cfg.compile_head) else None

    def log_metric(record: dict) -> None:
        if rank == 0:
            line = json.dumps(record)
            print(line, flush=True)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    global_window_cursor = 0
    measured_flops = 0.0
    measured_seconds = 0.0
    total_executed_flops = 0.0
    stage_summaries: dict[str, dict] = {}

    def next_train_microbatch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal global_window_cursor
        offset = (global_window_cursor + rank) * cfg.microbatch
        global_window_cursor += world_size
        return train_win.batch_from_offset(offset, cfg.microbatch, device)

    # ------------------------------------------------------------------
    # STAGE 1: OPAL Layerwise Latent Alignment (Triadic attention mixers)
    # ------------------------------------------------------------------
    s1_steps = plan["s1_steps"]
    if cfg.stop_after_steps > 0 and s1_steps > 0:
        s1_steps = min(s1_steps, cfg.stop_after_steps)
    if s1_steps > 0:
        triadic_layers = plan["triadic_layers"]
        # Freeze everything except the Triadic attention replacements during Stage 1
        for p in student.parameters():
            p.requires_grad_(False)
        s1_named_params = []
        for idx in triadic_layers:
            attn = student.model.layers[idx].self_attn
            for name, p in attn.named_parameters():
                p.requires_grad_(True)
                s1_named_params.append((f"layers.{idx}.self_attn.{name}", p))

        # mixer_lr_mult = 1.0 / s1_native_lr_mult so triadic_* runs at s1_lr and native qkv/o at s1_native_lr_mult * s1_lr
        s1_opt = DifferentialMasterAdamW(
            s1_named_params,
            base_lr=cfg.s1_lr * cfg.s1_native_lr_mult,
            weight_decay=cfg.weight_decay,
            mixer_lr_mult=1.0 / cfg.s1_native_lr_mult,
        )
        s1_wrapper: nn.Module = _Stage1AlignmentWrapper(student, triadic_layers)
        if world_size > 1:
            s1_wrapper = DDP(
                s1_wrapper,
                device_ids=[local_rank],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )

        s1_measured_flops, s1_measured_sec = 0.0, 0.0
        last_s1_loss = 0.0
        target_set = set(triadic_layers)
        saved_mixer_fwds = []
        if cfg.compile:
            for idx in triadic_layers:
                mixer_mod = student.model.layers[idx].self_attn
                saved_mixer_fwds.append((mixer_mod, mixer_mod.forward))
                mixer_mod.forward = torch.compile(
                    mixer_mod.forward,
                    backend=cfg.compile_backend,
                    fullgraph=True,
                    dynamic=False,
                )
        # Use eager teacher blocks in Stage 1 since teacher_attention_latents calls self_attn directly
        with eager_limite_blocks(teacher):
            try:
                for step in range(s1_steps):
                    torch.cuda.synchronize()
                    t_step = time.perf_counter()
                    s1_opt.zero_grad()
                    step_loss = torch.zeros((), device=device)
                    for micro in range(cfg.accumulation):
                        x, _y, _m = next_train_microbatch()
                        sync_ctx = (
                            s1_wrapper.no_sync()
                            if (world_size > 1 and micro + 1 < cfg.accumulation)
                            else torch.enable_grad()
                        )
                        _, ve, cos, sin, latents = teacher_attention_latents(
                            teacher, x, target_layers=target_set
                        )
                        with sync_ctx:
                            loss = s1_wrapper(latents, ve, cos, sin) / cfg.accumulation
                            loss.backward()
                        step_loss += loss.detach()
                    lr_now = compute_lr(step, s1_steps, cfg.s1_lr * cfg.s1_native_lr_mult, cfg.lr_schedule)
                    grad_norm = s1_opt.step(lr_now)
                    if world_size > 1:
                        dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t_step

                    step_flops = plan["flops_per_step"]["s1"]
                    total_executed_flops += step_flops
                    step_mfu = step_flops / (dt * world_size * B300_BF16_PEAK)
                    if step >= cfg.warmup_measure_steps:
                        s1_measured_flops += step_flops
                        s1_measured_sec += dt
                        measured_flops += step_flops
                        measured_seconds += dt
                    last_s1_loss = float(step_loss.item())
                    if step < 3 or (step + 1) % 20 == 0 or step + 1 == s1_steps:
                        log_metric(
                            {
                                "event": "step",
                                "stage": "s1",
                                "step": step + 1,
                                "total_stage_steps": s1_steps,
                                "latent_nmse": round(last_s1_loss, 6),
                                "lr_mixer": round(lr_now / cfg.s1_native_lr_mult, 7),
                                "grad_norm": round(float(grad_norm.item()), 4),
                                "step_sec": round(dt, 4),
                                "step_mfu": round(step_mfu, 4),
                            }
                        )
            finally:
                for mixer_mod, orig_fwd in saved_mixer_fwds:
                    mixer_mod.forward = orig_fwd

        stage_summaries["s1"] = {
            "steps": s1_steps,
            "final_latent_nmse": last_s1_loss,
            "training_mfu": (
                s1_measured_flops / (s1_measured_sec * world_size * B300_BF16_PEAK)
                if s1_measured_sec > 0
                else None
            ),
        }
        del s1_wrapper, s1_opt
        x = ve = cos = sin = latents = step_loss = loss = None
        torch.cuda.empty_cache()
        for p in student.parameters():
            p.requires_grad_(True)

    # ------------------------------------------------------------------
    # STAGE 2: End-to-End Logit + Ground-Truth Distillation
    # ------------------------------------------------------------------
    s2_steps = plan["s2_steps"]
    if cfg.stop_after_steps > 0:
        s2_steps = min(s2_steps, cfg.stop_after_steps)

    ddp_student: nn.Module = _StudentForwardWrapper(student)
    if world_size > 1:
        ddp_student = DDP(
            ddp_student,
            device_ids=[local_rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    s2_opt = DifferentialMasterAdamW(
        list(student.named_parameters()),
        base_lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        mixer_lr_mult=cfg.mixer_lr_mult,
    )

    s2_measured_flops, s2_measured_sec, s2_measured_steps = 0.0, 0.0, 0
    last_ce, last_kl = 0.0, 0.0
    total_s23_steps = (
        s2_steps
        if cfg.s2_full_cooldown
        else (s2_steps + (0 if cfg.stop_after_steps > 0 else plan["s3_steps"]))
    )

    for step in range(s2_steps):
        torch.cuda.synchronize()
        t_step = time.perf_counter()
        s2_opt.zero_grad()
        xs, ys, masks = [], [], []
        sup_toks = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(cfg.accumulation):
            x, y, m = next_train_microbatch()
            xs.append(x)
            ys.append(y)
            masks.append(m)
            sup_toks += m.sum()
        if world_size > 1:
            dist.all_reduce(sup_toks, op=dist.ReduceOp.AVG)
        norm_denom = sup_toks.clamp_min(1.0)

        ce_acc = torch.zeros((), device=device)
        kl_acc = torch.zeros((), device=device)
        for micro in range(cfg.accumulation):
            sync_ctx = (
                ddp_student.no_sync()
                if (world_size > 1 and micro + 1 < cfg.accumulation)
                else torch.enable_grad()
            )
            with torch.no_grad():
                th = limite_hidden(teacher, xs[micro]).last_hidden_state
            with sync_ctx:
                sh = ddp_student(xs[micro])
                loss, ce, kl = distillation_head(
                    student,
                    sh,
                    teacher,
                    th,
                    ys[micro],
                    masks[micro],
                    alpha=cfg.alpha,
                    temperature=cfg.temperature,
                    chunk_size=cfg.head_chunk,
                    normalizer=norm_denom,
                    compile_backend=head_compile_backend,
                )
                loss.backward()
            ce_acc += ce.detach()
            kl_acc += kl.detach()

        lr_now = compute_lr(step, total_s23_steps, cfg.lr, cfg.lr_schedule)
        grad_norm = s2_opt.step(lr_now)
        if world_size > 1:
            metrics_vec = torch.stack((ce_acc, kl_acc))
            dist.all_reduce(metrics_vec, op=dist.ReduceOp.AVG)
            ce_acc, kl_acc = metrics_vec[0], metrics_vec[1]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_step

        step_flops = plan["flops_per_step"]["s2"]
        total_executed_flops += step_flops
        step_mfu = step_flops / (dt * world_size * B300_BF16_PEAK)
        if step >= cfg.warmup_measure_steps:
            s2_measured_flops += step_flops
            s2_measured_sec += dt
            s2_measured_steps += 1
            measured_flops += step_flops
            measured_seconds += dt
        last_ce, last_kl = float(ce_acc.item()), float(kl_acc.item())
        if step < 3 or (step + 1) % 25 == 0 or step + 1 == s2_steps:
            log_metric(
                {
                    "event": "step",
                    "stage": "s2",
                    "step": step + 1,
                    "total_stage_steps": s2_steps,
                    "ce": round(last_ce, 5),
                    "kl": round(last_kl, 5),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "step_sec": round(dt, 4),
                    "step_mfu": round(step_mfu, 4),
                }
            )

    s2_tokens_per_sec = (
        (s2_measured_steps * plan["tokens_per_step"]) / s2_measured_sec
        if s2_measured_sec > 0
        else None
    )
    stage_summaries["s2"] = {
        "steps": s2_steps,
        "measured_steps": s2_measured_steps,
        "measured_seconds": round(s2_measured_sec, 4),
        "tokens_per_sec": s2_tokens_per_sec,
        "final_train_ce": last_ce,
        "final_train_kl": last_kl,
        "training_mfu": (
            s2_measured_flops / (s2_measured_sec * world_size * B300_BF16_PEAK)
            if s2_measured_sec > 0
            else None
        ),
    }
    xs = ys = masks = th = sh = loss = ce = kl = None
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 3: Anchored On-Policy Rollout Distillation (if requested)
    # ------------------------------------------------------------------
    s3_steps = 0 if cfg.stop_after_steps > 0 else plan["s3_steps"]
    eval_pre_s3 = None
    if s3_steps > 0:
        eval_pre_s3 = evaluate_multi_horizon(
            cfg,
            student,
            teacher,
            val_windows,
            rollout_cases,
            tokenizer,
            device,
            rank,
            world_size,
            tag="pre_s3",
            step=s1_steps + s2_steps,
        )
        s3_measured_flops, s3_measured_sec = 0.0, 0.0
        on_mb = max(1, round(cfg.microbatch * cfg.s3_on_policy_weight))
        off_mb = cfg.microbatch - on_mb
        new_len = cfg.sequence - cfg.s3_rollout_prefix
        rollout_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for step in range(s3_steps):
            torch.cuda.synchronize()
            t_step = time.perf_counter()

            if not rollout_pool:
                # Generate refresh_steps * on_mb on-policy trajectories in one fast cached batch!
                refresh_b = cfg.s3_rollout_refresh_steps * on_mb
                x_seed, _, _ = train_win.batch_from_offset(
                    (global_window_cursor + rank) * refresh_b, refresh_b, device
                )
                global_window_cursor += world_size
                prefixes = x_seed[:, : cfg.s3_rollout_prefix].contiguous()
                with eager_limite_blocks(student):
                    full_roll = generate_cached_rollout(
                        student,
                        prefixes,
                        new_len + 1,
                        greedy=(cfg.s3_temperature <= 0.0),
                        temperature=max(cfg.s3_temperature, 1e-4),
                    )
                for chunk_i in range(cfg.s3_rollout_refresh_steps):
                    sl = full_roll[chunk_i * on_mb : (chunk_i + 1) * on_mb]
                    rx = sl[:, :-1].contiguous()
                    ry = sl[:, 1:].contiguous()
                    rm = torch.zeros_like(ry, dtype=torch.float32)
                    rm[:, cfg.s3_rollout_prefix - 1 :] = 1.0
                    rollout_pool.append((rx, ry, rm))
                del full_roll, prefixes, x_seed
                torch.cuda.empty_cache()

            rx, ry, rm = rollout_pool.pop(0)
            ox, oy, om = next_train_microbatch()
            ox, oy, om = ox[:off_mb], oy[:off_mb], om[:off_mb]
            bx = torch.cat((rx, ox), dim=0).contiguous()
            by = torch.cat((ry, oy), dim=0).contiguous()
            bm = torch.cat((rm, om), dim=0).contiguous()

            s2_opt.zero_grad()
            sup_toks = bm.sum()
            if world_size > 1:
                dist.all_reduce(sup_toks, op=dist.ReduceOp.AVG)
            norm_denom = sup_toks.clamp_min(1.0)

            with torch.no_grad():
                th = limite_hidden(teacher, bx).last_hidden_state
            sh = ddp_student(bx)
            s3_chunk = min(cfg.head_chunk, 4096)
            # On-policy rows use pure teacher KL (alpha=1.0); off-policy anchor rows use cfg.alpha
            loss_on, _ce_on, kl_on = distillation_head(
                student,
                sh[:on_mb],
                teacher,
                th[:on_mb],
                by[:on_mb],
                bm[:on_mb],
                alpha=1.0,
                temperature=cfg.temperature,
                chunk_size=s3_chunk,
                normalizer=norm_denom,
                compile_backend=head_compile_backend,
            )
            loss_off, ce_off, kl_off = distillation_head(
                student,
                sh[on_mb:],
                teacher,
                th[on_mb:],
                by[on_mb:],
                bm[on_mb:],
                alpha=cfg.alpha,
                temperature=cfg.temperature,
                chunk_size=s3_chunk,
                normalizer=norm_denom,
                compile_backend=head_compile_backend,
            )
            (loss_on + loss_off).backward()
            lr_now = (
                cfg.lr * cfg.s3_lr_scale
                if cfg.s2_full_cooldown
                else compute_lr(s2_steps + step, total_s23_steps, cfg.lr, cfg.lr_schedule)
            )
            grad_norm = s2_opt.step(lr_now)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_step

            # Amortize refresh generation time naturally across steps
            step_flops = plan["flops_per_step"]["s3"]
            total_executed_flops += step_flops
            s3_measured_flops += step_flops
            s3_measured_sec += dt
            measured_flops += step_flops
            measured_seconds += dt
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == s3_steps:
                log_metric(
                    {
                        "event": "step",
                        "stage": "s3",
                        "step": step + 1,
                        "total_stage_steps": s3_steps,
                        "on_policy_kl": round(float(kl_on.item()), 5),
                        "anchor_ce": round(float(ce_off.item()), 5),
                        "anchor_kl": round(float(kl_off.item()), 5),
                        "lr": round(lr_now, 8),
                        "grad_norm": round(float(grad_norm.item()), 4),
                        "step_sec": round(dt, 4),
                    }
                )

        stage_summaries["s3"] = {
            "steps": s3_steps,
            "effective_mfu": (
                s3_measured_flops / (s3_measured_sec * world_size * B300_BF16_PEAK)
                if s3_measured_sec > 0
                else None
            ),
        }

    # ------------------------------------------------------------------
    # Final Multi-Horizon & Free-Running Math Evaluation + Checkpointing
    # ------------------------------------------------------------------
    eval_final = (
        evaluate_multi_horizon(
            cfg,
            student,
            teacher,
            val_windows,
            rollout_cases,
            tokenizer,
            device,
            rank,
            world_size,
            tag="final",
            step=s1_steps + s2_steps + s3_steps,
        )
        if not cfg.stop_after_steps
        else None
    )

    training_mfu = (
        measured_flops / (measured_seconds * world_size * B300_BF16_PEAK)
        if measured_seconds > 0
        else 0.0
    )
    overall_seconds = time.perf_counter() - run_wall_start
    overall_mfu = total_executed_flops / (overall_seconds * world_size * B300_BF16_PEAK)

    summary = {
        "format": "archlab-hybrid-transplant-run-v1",
        "run_id": cfg.run_id,
        "host": socket.gethostname(),
        "hardware": "NVIDIA B300",
        "world_size": world_size,
        "dense_bf16_peak_per_gpu": B300_BF16_PEAK,
        "config": asdict(cfg),
        "architecture": hybrid_metadata(student),
        "base_params": base_params,
        "student_params": student_params,
        "param_delta": param_delta,
        "data": {
            "train": train_win.receipt(),
            "validation": {str(h): w.receipt() for h, w in val_windows.items()},
        },
        "equal_flop_plan": plan,
        "useful_model_flops_per_s2_step": plan["flops_per_step"]["s2"],
        "timed_scope": timed_scope,
        "stages": stage_summaries,
        "training_mfu": training_mfu,
        "s2_training_mfu": stage_summaries.get("s2", {}).get("training_mfu"),
        "s2_tokens_per_sec": s2_tokens_per_sec,
        "overall_mfu": overall_mfu,
        "target_mfu": cfg.target_mfu,
        "meets_target_mfu": bool(
            (stage_summaries.get("s2", {}).get("training_mfu") or training_mfu) >= cfg.target_mfu
        ),
        "wall_seconds": round(overall_seconds, 3),
        "eval_pre_s3": eval_pre_s3,
        "eval_final": eval_final,
    }

    if rank == 0:
        if cfg.save_checkpoint and not cfg.stop_after_steps:
            summary["checkpoint"] = save_oss_checkpoint(cfg, student, plan, summary, nas_run_dir)
        atomic_write_json(nas_run_dir / "RUN.json", summary)
        print(
            json.dumps(
                {
                    "event": "run_complete",
                    "run_id": cfg.run_id,
                    "topology": cfg.topology,
                    "precision": cfg.precision,
                    "stage_mode": cfg.stage_mode,
                    "lr_schedule": cfg.lr_schedule,
                    "param_delta": param_delta,
                    "training_mfu": round(training_mfu, 4),
                    "s2_training_mfu": round(summary["s2_training_mfu"] or 0.0, 4),
                    "s2_tokens_per_sec": round(s2_tokens_per_sec, 1) if s2_tokens_per_sec else None,
                    "timed_scope": timed_scope,
                    "ce_512": eval_final.get("ce_512") if eval_final else None,
                    "ce_2048": eval_final.get("ce_2048") if eval_final else None,
                    "ce_4096": eval_final.get("ce_4096") if eval_final else None,
                    "pass_at_1": (
                        eval_final.get("rollout_math", {}).get("pass_at_1") if eval_final else None
                    ),
                }
            ),
            flush=True,
        )

    if world_size > 1:
        dist.barrier()
    return summary


def summarize_campaign(nas_campaign_root: str | Path) -> dict:
    """Scan completed RUN.json receipts and publish LEADERBOARD.json, SUMMARY.md, and REPORT.html."""
    return generate_campaign_report(nas_campaign_root)


DEFAULT_RECIPE_REL = Path("recipes/transplant/nvfp4_smart_20261116.yaml")


def load_campaign_queues(recipe_path: str | Path) -> tuple[dict[str, object], dict[str, list[dict]]]:
    """Load YAML recipe defaults and per-node experiment queues."""
    import yaml

    loaded = yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8")) or {}
    defaults = dict(loaded.get("defaults") or {})
    raw_queues = loaded.get("queues") or {}
    queues: dict[str, list[dict]] = {}
    for node_key, entries in raw_queues.items():
        queues[str(node_key)] = [dict(entry) for entry in (entries or [])]
    return defaults, queues


def freeze_qualified_snapshot(
    repo_root: Path,
    campaign_root: Path,
    *,
    recipe_path: str | Path | None = None,
) -> dict:
    """Copy qualified src/archlab and recipe YAMLs into an immutable read-only campaign snapshot."""
    snap_dir = campaign_root / "frozen-snapshot"
    if snap_dir.exists():
        # Make writable briefly if re-freezing before launch
        for p in snap_dir.rglob("*"):
            if p.is_file():
                os.chmod(p, 0o644)
        shutil.rmtree(snap_dir)
    (snap_dir / "src").mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        repo_root / "src" / "archlab",
        snap_dir / "src" / "archlab",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    recipes_dst = snap_dir / "recipes" / "transplant"
    recipes_dst.mkdir(parents=True, exist_ok=True)
    for yml in sorted((repo_root / "recipes" / "transplant").glob("*.yaml")):
        shutil.copy2(yml, recipes_dst / yml.name)

    resolved_recipe = (
        Path(recipe_path).resolve()
        if recipe_path
        else (repo_root / DEFAULT_RECIPE_REL).resolve()
    )
    try:
        recipe_rel = resolved_recipe.relative_to(repo_root.resolve())
    except ValueError:
        shutil.copy2(resolved_recipe, recipes_dst / resolved_recipe.name)
        recipe_rel = Path("recipes/transplant") / resolved_recipe.name

    defaults, queues = load_campaign_queues(snap_dir / recipe_rel)
    files_manifest = []
    for f in sorted(snap_dir.rglob("*")):
        if f.is_file():
            rel = str(f.relative_to(snap_dir))
            files_manifest.append({"path": rel, "bytes": f.stat().st_size, "sha256": sha256_file(f)})
            os.chmod(f, 0o444)
    manifest = {
        "format": "archlab-frozen-snapshot-v2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "campaign_root": str(campaign_root),
        "recipe_rel": str(recipe_rel),
        "defaults": defaults,
        "file_count": len(files_manifest),
        "files": files_manifest,
        "queues": queues,
    }
    atomic_write_json(campaign_root / "FROZEN_MANIFEST.json", manifest)
    return manifest


def stage_local_snapshot(campaign_root: Path, local_stage_dir: Path) -> Path:
    """Verify frozen manifest and stage immutable code onto node-local NVMe."""
    manifest = json.loads((campaign_root / "FROZEN_MANIFEST.json").read_text())
    snap_dir = campaign_root / "frozen-snapshot"
    if local_stage_dir.exists():
        for p in local_stage_dir.rglob("*"):
            if p.is_file():
                os.chmod(p, 0o644)
        shutil.rmtree(local_stage_dir)
    shutil.copytree(snap_dir, local_stage_dir)
    for item in manifest["files"]:
        p = local_stage_dir / item["path"]
        if not p.is_file() or sha256_file(p) != item["sha256"]:
            raise RuntimeError(f"Frozen snapshot verification failed for {p}")
    return local_stage_dir


def run_node_queue(
    node_idx: int,
    campaign_root: Path,
    *,
    compile_backend: str = "",
    tilelang_site: str = "/mnt/nas/evergreen/arch/.runtime/limite-tilelang-20260930/site-packages",
) -> None:
    """Detached node-local queue runner executing all assigned runs sequentially on 8xB300."""
    verify_oss_mount("/mnt/oss/evergreen/arch/checkpoints")
    local_snap = stage_local_snapshot(
        campaign_root,
        Path(f"/tmp/archlab-frozen-node{node_idx}"),
    )
    manifest = json.loads((campaign_root / "FROZEN_MANIFEST.json").read_text())
    queue = manifest["queues"][str(node_idx)]
    recipe_rel = manifest.get("recipe_rel") or str(DEFAULT_RECIPE_REL)
    recipe_path = local_snap / recipe_rel
    status_path = campaign_root / f"node{node_idx}_status.json"

    env = os.environ.copy()
    env.update(
        {
            "PATH": "/opt/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "OMP_NUM_THREADS": "4",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas",
            "TRITON_PTXAS_BLACKWELL_PATH": "/usr/local/cuda/bin/ptxas",
            "CPATH": "/usr/local/cuda/include",
            "TILELANG_CACHE_DIR": f"/tmp/archlab-tilelang-cache-node{node_idx}",
            "ARCHLAB_MATH_VERIFY_SITE": "/mnt/nas/evergreen/arch/.runtime/limite-rl-20260929/site-packages",
            "PYTHONPATH": f"{tilelang_site}:{local_snap / 'src'}",
        }
    )

    valid_cfg_keys = set(asdict(TransplantConfig()).keys())
    completed_ids, failed_ids = [], []
    for idx, job in enumerate(queue):
        run_id = job["run_id"]
        run_dir = campaign_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        done_receipt = run_dir / "RUN.json"
        if done_receipt.is_file():
            completed_ids.append(run_id)
            continue

        atomic_write_json(
            status_path,
            {
                "node": node_idx,
                "host": socket.gethostname(),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "state": "running",
                "job_index": idx + 1,
                "total_jobs": len(queue),
                "current_job": job,
                "completed_count": len(completed_ids),
                "failed_ids": failed_ids,
            },
        )
        job_overrides = []
        for k, v in job.items():
            if k not in valid_cfg_keys:
                continue
            if isinstance(v, list):
                val_str = ",".join(str(x) for x in v)
            elif isinstance(v, bool):
                val_str = "true" if v else "false"
            else:
                val_str = str(v)
            job_overrides.append(f"{k}={val_str}")
        if compile_backend:
            job_overrides.append(f"compile_backend={compile_backend}")
        cmd = [
            "/opt/venv/bin/python",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=8",
            "-m",
            "archlab.training.transplant",
            "--recipe",
            str(recipe_path),
            f"nas_campaign_root={campaign_root}",
            *job_overrides,
        ]
        log_file = run_dir / "train.log"
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"=== Launching {run_id} at {time.strftime('%Y-%m-%dT%H:%M:%S%z')} ===\n")
            lf.flush()
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, check=False)

        if proc.returncode == 0 and done_receipt.is_file():
            completed_ids.append(run_id)
            try:
                summarize_campaign(campaign_root)
            except Exception as exc:
                print(f"Summary warning after {run_id}: {exc}", file=sys.stderr)
        else:
            failed_ids.append({"run_id": run_id, "returncode": proc.returncode})

    atomic_write_json(
        status_path,
        {
            "node": node_idx,
            "host": socket.gethostname(),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "state": "completed",
            "total_jobs": len(queue),
            "completed_count": len(completed_ids),
            "failed_ids": failed_ids,
        },
    )


def parse_cli(argv: list[str] | None = None) -> tuple[TransplantConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="ArchLab Hybrid Attention Transplantation")
    parser.add_argument("--recipe", type=str, default="", help="Optional YAML recipe path")
    parser.add_argument("--summarize", type=str, default="", help="Summarize campaign directory and exit")
    parser.add_argument("--report", type=str, default="", help="Alias for --summarize; regenerate REPORT.html")
    parser.add_argument("--freeze-snapshot", type=str, default="", help="Freeze qualified snapshot to campaign dir")
    parser.add_argument("--run-node", type=int, default=-1, help="Run detached queue for node 0 or 1")
    parser.add_argument("--queue-set", type=str, default="recipe", help=argparse.SUPPRESS)
    parser.add_argument(
        "--campaign-root",
        type=str,
        default="/mnt/nas/evergreen/arch/results/transplant/nvfp4-smart-20261116",
    )
    parser.add_argument("--compile-backend-override", type=str, default="")
    parser.add_argument("--list-topologies", action="store_true")
    parser.add_argument("overrides", nargs="*", help="key=value overrides for TransplantConfig")
    args = parser.parse_args(argv)

    cfg_dict = asdict(TransplantConfig())
    if args.recipe:
        import yaml

        loaded = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8")) or {}
        defaults = loaded.get("defaults", loaded)
        for k, v in defaults.items():
            if k in cfg_dict:
                cfg_dict[k] = v

    for item in args.overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        k, raw = item.split("=", 1)
        if k not in cfg_dict:
            raise ValueError(f"unknown TransplantConfig field: {k!r}")
        cur = cfg_dict[k]
        if isinstance(cur, bool):
            cfg_dict[k] = raw.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            cfg_dict[k] = int(raw)
        elif isinstance(cur, float):
            cfg_dict[k] = float(raw)
        elif isinstance(cur, list):
            cfg_dict[k] = [int(x) for x in raw.split(",") if x]
        else:
            cfg_dict[k] = raw

    return TransplantConfig(**cfg_dict), args


def main(argv: list[str] | None = None) -> None:
    cfg, args = parse_cli(argv)
    if args.list_topologies:
        print(json.dumps(list(HYBRID_TOPOLOGIES), indent=2))
        return
    if args.freeze_snapshot:
        repo_root = Path(__file__).resolve().parents[3]
        manifest = freeze_qualified_snapshot(
            repo_root,
            Path(args.freeze_snapshot),
            recipe_path=args.recipe or None,
        )
        print(
            json.dumps(
                {
                    "event": "snapshot_frozen",
                    "recipe_rel": manifest["recipe_rel"],
                    "files": manifest["file_count"],
                    "node0_jobs": len(manifest["queues"].get("0", [])),
                    "node1_jobs": len(manifest["queues"].get("1", [])),
                }
            )
        )
        return
    if args.run_node in (0, 1):
        run_node_queue(
            args.run_node,
            Path(args.campaign_root),
            compile_backend=args.compile_backend_override,
        )
        return
    report_target = args.report or args.summarize
    if report_target:
        res = summarize_campaign(report_target)
        print(json.dumps({"event": "summary_updated", "completed_runs": res["completed_runs"]}))
        return
    try:
        run_transplant(cfg)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
