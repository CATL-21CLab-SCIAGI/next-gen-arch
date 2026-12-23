from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForConditionalGeneration,
    export_inkling2_mm_safetensors,
    inkling2_mm_model_flops,
    inkling2_model_flops,
    load_inkling2_checkpoint,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    preprocess_inkling2_images,
    vision_model_flops,
)
from archlab.data.inkling_posttrain_data import (
    INKLING_EOS_ID,
    INKLING_IMAGE_PLACEHOLDER_ID,
    build_tool_response_tokens,
)
from archlab.evaluation.inkling_capability_ladder import check_graders, score_eval_item
from archlab.evaluation.inkling_verifiers import (
    execute_sandboxed_python,
    parse_inkling_response,
    verify_formal_lean,
)
from archlab.evaluation.inkling_workplace_env import WorkplaceEpisode
from archlab.optimizers.headwise_muon import MasterAdamW

try:
    from verl.trainer.ppo.core_algos import compute_policy_loss_cispo
    from verl.workers.config import ActorConfig
except Exception:  # pragma: no cover - optional only when verl isn't on sys.path
    compute_policy_loss_cispo = None
    ActorConfig = None

DEFAULT_SFT_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-math-mm-tools-sft-v2")
DEFAULT_RLVR_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-math-mm-tools-rlvr-v1")
B300_BF16_PEAK = 2.25e15
_CISPO_STATIC_BUCKETS: tuple[tuple[int, int], ...] = ((8, 1024), (4, 2048), (2, 4096), (1, 8192))
_KIND_COST_PRIORITY: dict[str, int] = {"long": 0, "deep": 1, "short": 2, "concise": 3}


def _oss_safe_torch_save(obj: Any, dst_path: Path) -> None:
    """Stage PyTorch serialization on node-local /tmp before copying to fuse.ossfs2."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="ink2_pt_", suffix=".pt", dir="/tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        shutil.copyfile(tmp_name, dst_path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def freeze_unused_mtp_parameters(model: torch.nn.Module) -> int:
    """Freeze MTP parameters unused by SFT/RLVR so optimizer/grad memory stays small."""
    frozen = 0
    for name, param in model.named_parameters():
        if ".mtp." in name or name.startswith("mtp."):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen += 1
    return frozen


def zero_moe_router_gamma(model: torch.nn.Module) -> int:
    """Ensure pretrained MoE router bias updates remain frozen (router_gamma = 0.0)."""
    count = 0
    for mod in model.modules():
        if hasattr(mod, "bias_update_rate"):
            mod.bias_update_rate = 0.0
            count += 1
        if hasattr(mod, "router_gamma"):
            mod.router_gamma = 0.0
            count += 1
    return count


def freeze_structural_routing_and_loops(model: torch.nn.Module) -> int:
    """Freeze 3-pass CrossPassLoopLayer controllers, MoE router gates, and Block-AttnRes queries."""
    frozen = 0
    for name, param in model.named_parameters():
        if ("loop_layers." in name) or (".mlp.gate." in name) or ("_input.query" in name):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen += 1
    return frozen


def freeze_text_backbone_parameters(model: torch.nn.Module) -> int:
    """Freeze all text backbone and LM head parameters so only `vision_tower.*` is trained."""
    frozen = 0
    for name, param in model.named_parameters():
        if not name.startswith("vision_tower."):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen += 1
    return frozen


def filter_sft_rows_by_categories(rows: Sequence[dict[str, Any]], categories_csv: str | None) -> list[dict[str, Any]]:
    """Filter SFT rows by comma-separated `category` names while preserving order."""
    if not categories_csv:
        return list(rows)
    wanted = {part.strip() for part in categories_csv.split(",") if part.strip()}
    if not wanted:
        return list(rows)
    return [row for row in rows if row.get("category") in wanted]


def splice_onpolicy_docmatix_answer(
    prompt_len: int,
    rollout_ids: Sequence[int],
    target_tail_ids: Sequence[int],
    *,
    max_seq_len: int = 4096,
    model_token_id: int = 200001,
    tool_token_id: int = 200003,
    text_token_id: int = 200004,
    eos_token_id: int = 200006,
    think_token_id: int = 200008,
    end_msg_token_id: int = 200010,
    invoke_json_id: int = 200049,
    invoke_text_id: int = 200050,
) -> tuple[list[int], list[int]] | None:
    """Splice gold declarative answer tail onto an on-policy thinking-prefixed rollout with 0 loss on prefix/control tokens."""
    if prompt_len <= 0 or prompt_len >= len(rollout_ids) or len(target_tail_ids) < 3:
        return None
    tail = [int(x) for x in target_tail_ids]
    if tail[-2:] != [end_msg_token_id, eos_token_id]:
        return None

    gen_ids = [int(x) for x in rollout_ids[prompt_len:]]
    forbidden_tools = (tool_token_id, invoke_json_id, invoke_text_id)
    if any(tid in forbidden_tools for tid in gen_ids):
        return None

    think_rel = next((idx for idx, tid in enumerate(gen_ids) if tid == think_token_id), None)
    if think_rel is None or think_rel > 2:
        return None

    end_think_rel = next(
        (idx for idx in range(think_rel + 1, len(gen_ids)) if gen_ids[idx] == end_msg_token_id),
        None,
    )
    if end_think_rel is None or (end_think_rel - think_rel) < 6 or (end_think_rel + 2) >= len(gen_ids):
        return None
    if gen_ids[end_think_rel + 1] != model_token_id or gen_ids[end_think_rel + 2] != text_token_id:
        return None

    prefix_end = prompt_len + end_think_rel + 3
    prefix_ids = [int(x) for x in rollout_ids[:prefix_end]]
    if len(prefix_ids) + len(tail) > max_seq_len:
        return None
    full_ids = prefix_ids + tail
    loss_mask = [0] * len(prefix_ids) + [1] * len(tail)
    return full_ids, loss_mask


def mask_offpolicy_thinking_tokens(
    input_ids: Sequence[int],
    loss_mask: Sequence[int],
    *,
    model_token_id: int = 200001,
    text_token_id: int = 200004,
    think_token_id: int = 200008,
    end_msg_token_id: int = 200010,
) -> list[int]:
    """Mask entire `<|message_model|><|content_thinking|>...<|end_message|>` messages while keeping direct VQA and post-thinking outputs 100% supervised."""
    _ = text_token_id  # retained for signature compatibility
    out = [int(x) for x in loss_mask]
    in_think = False
    for i, tid in enumerate(input_ids):
        if out[i] == 0:
            in_think = False
            continue
        if in_think:
            out[i] = 0
            if tid == end_msg_token_id:
                in_think = False
            continue
        if tid == think_token_id:
            out[i] = 0
            if i > 0 and input_ids[i - 1] == model_token_id:
                out[i - 1] = 0
            in_think = True
    return out if sum(out) > 0 else [int(x) for x in loss_mask]


def chunked_lm_cross_entropy(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    unpadded_vocab_size: int,
    chunk_size: int = 4096,
    logit_softcap: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Compute exact summed next-token CE over supervised tokens in bounded vocab chunks."""
    h_dim = int(lm_head.in_features)
    h_flat = hidden_states[:, :-1, :h_dim].reshape(-1, h_dim)
    t_flat = targets[:, 1:].reshape(-1)
    m_flat = loss_mask[:, 1:].reshape(-1) > 0
    active_idx = m_flat.nonzero(as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return hidden_states.sum() * 0.0, 0

    ce_sum = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    step = max(1, int(chunk_size))
    cap = float(logit_softcap)
    for start in range(0, n_active, step):
        sel = active_idx[start : min(n_active, start + step)]
        logits = lm_head(h_flat.index_select(0, sel))[..., :unpadded_vocab_size].float()
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        ce_sum = ce_sum + F.cross_entropy(logits, t_flat.index_select(0, sel), reduction="sum")
    return ce_sum, n_active


def chunked_token_log_probs(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    target_ids: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    unpadded_vocab_size: int,
    chunk_size: int = 4096,
    logit_softcap: float = 0.0,
) -> torch.Tensor:
    """Compute differentiable `[B, T-1]` per-token log-probs only on active shifted response positions."""
    bsz, seqlen = target_ids.shape
    h_dim = int(lm_head.in_features)
    h_shift = hidden_states[:, :-1, :h_dim].reshape(-1, h_dim)
    t_shift = target_ids[:, 1:].reshape(-1)
    m_shift = response_mask[:, 1:].reshape(-1) > 0
    active_idx = m_shift.nonzero(as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())

    out_flat = torch.zeros((bsz * max(0, seqlen - 1),), device=hidden_states.device, dtype=torch.float32)
    if n_active == 0:
        return out_flat.view(bsz, max(0, seqlen - 1)) + (hidden_states.sum() * 0.0)

    vals: list[torch.Tensor] = []
    step = max(1, int(chunk_size))
    cap = float(logit_softcap)
    for start in range(0, n_active, step):
        sel = active_idx[start : min(n_active, start + step)]
        logits = lm_head(h_shift.index_select(0, sel))[..., :unpadded_vocab_size].float()
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        tgt_sel = t_shift.index_select(0, sel).unsqueeze(-1)
        chosen = logits.gather(-1, tgt_sel).squeeze(-1)
        lse = torch.logsumexp(logits, dim=-1)
        vals.append(chosen - lse)

    gathered_lp = torch.cat(vals, dim=0)
    return out_flat.scatter(0, active_idx, gathered_lp).view(bsz, seqlen - 1)


@torch.no_grad()
def sync_dp_gradients_to_owners(
    optimizer: MasterAdamW,
    *,
    bucket_elems: int = 32 * 1024 * 1024,
) -> None:
    """Average DP gradients directly to each ZeRO-1 owning rank via bucketed FP32 reduce."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    world = dist.get_world_size()
    if world <= 1:
        return
    rank = dist.get_rank()
    params = optimizer.all_parameters
    if not params:
        return
    dev = params[0].device
    owners = optimizer._owners

    by_owner: dict[int, list[torch.nn.Parameter]] = defaultdict(list)
    for p, owner in zip(params, owners, strict=True):
        by_owner[int(owner)].append(p)

    # First identify largest bucket size to reuse one bounded buffer safely.
    inv_world = 1.0 / float(world)
    buf = torch.empty((bucket_elems,), device=dev, dtype=torch.float32)

    for owner in range(world):
        plist = by_owner.get(owner, [])
        idx = 0
        while idx < len(plist):
            chunk_ps: list[torch.nn.Parameter] = []
            total = 0
            while idx < len(plist):
                n = int(plist[idx].numel())
                if total > 0 and total + n > bucket_elems:
                    break
                if n > bucket_elems:
                    # Single giant param exceeding bucket_elems handled directly.
                    if chunk_ps:
                        break
                    p_big = plist[idx]
                    g_big = (
                        p_big.grad.detach().float().contiguous()
                        if p_big.grad is not None
                        else torch.zeros(p_big.shape, device=dev, dtype=torch.float32)
                    )
                    p_big.grad = None
                    dist.reduce(g_big, dst=owner, op=dist.ReduceOp.SUM)
                    if rank == owner:
                        g_big.mul_(inv_world)
                        p_big.grad = g_big.to(dtype=p_big.dtype)
                    idx += 1
                    continue
                chunk_ps.append(plist[idx])
                total += n
                idx += 1

            if not chunk_ps:
                continue
            off = 0
            for p in chunk_ps:
                n = int(p.numel())
                if p.grad is not None:
                    buf[off : off + n].copy_(p.grad.detach().reshape(-1))
                    p.grad = None
                else:
                    buf[off : off + n].zero_()
                off += n

            dist.reduce(buf[:total], dst=owner, op=dist.ReduceOp.SUM)
            if rank == owner:
                buf[:total].mul_(inv_world)
                off = 0
                for p in chunk_ps:
                    n = int(p.numel())
                    p.grad = buf[off : off + n].view_as(p).to(dtype=p.dtype).clone()
                    off += n


def pack_sft_examples(
    examples: Sequence[dict[str, Any]],
    *,
    dataset_root: Path,
    max_seq_len: int = 4096,
    pad_id: int = 199999,
    image_token_id: int = INKLING_IMAGE_PLACEHOLDER_ID,
    dtype: torch.dtype = torch.bfloat16,
    shuffle_seed: int | None = None,
    lazy_images: bool = False,
    mask_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Greedy-pack SFT examples up to `max_seq_len` with document isolation & reset position IDs."""
    order = list(range(len(examples)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)

    bins: list[list[dict[str, Any]]] = []
    bin_lens: list[int] = []
    for idx in order:
        ex = examples[idx]
        seq_len = len(ex["input_ids"])
        if seq_len > max_seq_len:
            continue
        placed = False
        for b_idx, cur_len in enumerate(bin_lens):
            if cur_len + seq_len <= max_seq_len:
                bins[b_idx].append(ex)
                bin_lens[b_idx] = cur_len + seq_len
                placed = True
                break
        if not placed:
            bins.append([ex])
            bin_lens.append(seq_len)

    batches: list[dict[str, Any]] = []
    for doc_group in bins:
        cat_ids: list[int] = []
        cat_mask: list[int] = []
        cat_pos: list[int] = []
        cat_doc: list[int] = []
        img_rels: list[str] = []
        for doc_idx, ex in enumerate(doc_group):
            ids = ex["input_ids"]
            msk = mask_offpolicy_thinking_tokens(ids, ex["loss_mask"]) if mask_thinking else ex["loss_mask"]
            L = len(ids)
            cat_ids.extend(ids)
            cat_mask.extend(msk)
            cat_pos.extend(range(L))
            cat_doc.extend([doc_idx] * L)
            for rel in ex.get("image_paths") or []:
                img_rels.append(rel)

        total_len = len(cat_ids)
        if total_len < max_seq_len:
            # Align to multiples of 8 cleanly while masking pads out of loss
            rem = max_seq_len - total_len
            pad_doc = len(doc_group)
            cat_ids.extend([pad_id] * rem)
            cat_mask.extend([0] * rem)
            cat_pos.extend([0] * rem)
            cat_doc.extend([pad_doc] * rem)

        pv, grid = (None, None)
        if img_rels and not lazy_images:
            imgs = [Image.open(dataset_root / rel) for rel in img_rels]
            pv, grid = preprocess_inkling2_images(imgs, cell_size=40, pad_mode="inkling2")
            pv = pv.to(dtype=dtype)

        batches.append(
            {
                "input_ids": torch.tensor([cat_ids], dtype=torch.long),
                "loss_mask": torch.tensor([cat_mask], dtype=torch.long),
                "position_ids": torch.tensor([cat_pos], dtype=torch.long),
                "doc_id": torch.tensor([cat_doc], dtype=torch.long),
                "pixel_values": pv,
                "image_grid_thw": grid,
                "image_paths": img_rels,
                "n_docs": len(doc_group),
            }
        )
    return batches


def materialize_sft_batch_images(
    mb: dict[str, Any],
    *,
    dataset_root: Path,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Load and preprocess packed SFT batch images on demand."""
    if mb.get("pixel_values") is not None:
        return mb["pixel_values"], mb["image_grid_thw"]
    img_rels = mb.get("image_paths") or []
    if not img_rels:
        return None, None
    imgs = [Image.open(dataset_root / rel) for rel in img_rels]
    pv, grid = preprocess_inkling2_images(imgs, cell_size=40, pad_mode="inkling2")
    return pv.to(dtype=dtype), grid


def pad_rollout_to_bucket(
    input_ids: Sequence[int],
    response_mask: Sequence[int],
    *,
    pad_id: int,
    buckets: tuple[int, ...] = (512, 1024, 2048, 3072, 4096, 6144, 8192),
) -> tuple[list[int], list[int]]:
    """Right-pad rollout sequences to fixed bucket sizes so TileLang shapes remain static."""
    cur_len = len(input_ids)
    if len(response_mask) != cur_len:
        raise ValueError(f"Mismatched lengths: input_ids={cur_len}, response_mask={len(response_mask)}")
    target_len = next((b for b in buckets if b >= cur_len), None)
    if target_len is None:
        target_len = ((cur_len + 127) // 128) * 128
    pad_n = target_len - cur_len
    if pad_n <= 0:
        return list(input_ids), list(response_mask)
    return list(input_ids) + [int(pad_id)] * pad_n, list(response_mask) + [0] * pad_n


def compute_cosine_lr(step: int, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_decay)


def save_posttrain_checkpoint(
    model: NativeInkling2ForConditionalGeneration,
    optimizer: MasterAdamW,
    out_dir: Path,
    *,
    parent_dir: Path | None,
    step: int,
    extra_state: dict[str, Any] | None = None,
    save_optimizer: bool = True,
) -> None:
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        export_inkling2_mm_safetensors(model, out_dir, parent_dir=parent_dir)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if save_optimizer:
        optim_dir = out_dir / "optimizer_state"
        _oss_safe_torch_save(optimizer.state_dict(), optim_dir / f"optim_rank{rank}_of_{world}.pt")
    if rank == 0:
        state_meta = {"step": step, "world_size": world, **(extra_state or {})}
        (out_dir / "train_state.json").write_text(json.dumps(state_meta, indent=2) + "\n", encoding="utf-8")
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def load_posttrain_optimizer_state(optimizer: MasterAdamW, ckpt_dir: Path) -> int:
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    optim_path = ckpt_dir / "optimizer_state" / f"optim_rank{rank}_of_{world}.pt"
    if not optim_path.is_file():
        raise FileNotFoundError(f"Missing optimizer checkpoint: {optim_path}")
    state = torch.load(optim_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state)
    state_json = ckpt_dir / "train_state.json"
    if state_json.is_file():
        return int(json.loads(state_json.read_text(encoding="utf-8")).get("step", 0))
    return 0


def _sample_top_p(logits_1d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits_1d, dim=-1)
    scaled = logits_1d.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumsum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cumsum_p - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(remove, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_local = torch.multinomial(sorted_p, num_samples=1)
        return sorted_idx.gather(-1, sampled_local).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def compute_rl_rollout_reward(
    prompt_item: dict[str, Any],
    vr: Any,
    health: Mapping[str, Any],
) -> float:
    """Compute training-only RL reward: zero all truncated rollouts, dense partial credit otherwise."""
    if bool(health.get("truncated")):
        return 0.0
    vtype = prompt_item.get("verifier_type")
    details = getattr(vr, "details", None) or {}
    if vtype == "formal_lean":
        if bool(vr.passed) and bool(details.get("strict_unwrapped_passed")):
            return 1.0
        if bool(vr.passed):
            return 0.85
        lstatus = str(details.get("lean_status") or "")
        if (
            str(details.get("kind") or "") == "trajectory"
            and lstatus == "open_goals"
            and int(details.get("unique_action_count") or 0) >= 2
        ):
            return 0.20
        if lstatus in ("open_goals", "rejected"):
            return 0.05
        return 0.0
    if bool(vr.passed) or float(vr.score) >= 0.5:
        return 1.0
    if vtype == "docmatix_qa":
        f1 = float(details.get("f1") or 0.0)
        if "key_recall" in details:
            v2_sig = (
                float(details.get("key_recall") or 0.0)
                * (1.0 if bool(details.get("numeric_ok", True)) else 0.60)
                * (1.0 if bool(details.get("length_ok", True)) else 0.40)
            )
        else:
            v2_sig = 0.0
        return round(0.55 * max(0.0, min(1.0, max(f1, v2_sig))), 4)
    if vtype == "function_call":
        reason = str(getattr(vr, "reason", "") or "")
        if reason == "tool_args_mismatch":
            arg_ratio = max(0.0, min(1.0, float(details.get("arg_match_ratio") or 0.0)))
            return round(0.30 + 0.25 * arg_ratio, 4)
        if reason == "tool_name_mismatch":
            return 0.12
        return 0.0
    if vtype == "visual_arc_grid":
        reason = str(getattr(vr, "reason", "") or "")
        if reason == "grid_value_mismatch":
            cell_acc = float(details.get("cell_accuracy") or 0.0)
            return round(0.55 * max(0.0, min(1.0, cell_acc)), 4)
        if reason == "grid_shape_mismatch":
            return 0.05
    return float(vr.score)


def _prompt_rollout_budget_kind(
    pit: Mapping[str, Any],
    *,
    max_new_tokens: int,
    workplace_turn_max_new_tokens: int,
    concise_max_new_tokens: int = 0,
    deep_max_new_tokens: int = 0,
) -> tuple[str, int]:
    """Classify one prompt into concise/short/deep/long and return its Turn-1 token budget."""
    vtype = pit.get("verifier_type")
    if vtype == "workplace_env" or len(pit["prompt_input_ids"]) > 3200:
        return "long", int(workplace_turn_max_new_tokens)
    if concise_max_new_tokens > 0 and vtype in ("docmatix_qa", "function_call"):
        return "concise", int(concise_max_new_tokens)
    if deep_max_new_tokens > 0 and vtype in ("math", "visual_arc_grid"):
        return "deep", int(deep_max_new_tokens)
    return "short", int(max_new_tokens)


def _stratified_rank_assign_update(
    batch_prompts: Sequence[dict[str, Any]],
    *,
    rank: int,
    world: int,
    upd_idx: int = 0,
    max_new_tokens: int = 2560,
    workplace_turn_max_new_tokens: int = 1280,
    concise_max_new_tokens: int = 0,
    deep_max_new_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Assign one update's global prompts across ranks balanced by decode cost tier and prompt length."""
    if world <= 1:
        return list(batch_prompts)
    indexed = sorted(
        enumerate(batch_prompts),
        key=lambda ip: (
            _KIND_COST_PRIORITY[
                _prompt_rollout_budget_kind(
                    ip[1],
                    max_new_tokens=max_new_tokens,
                    workplace_turn_max_new_tokens=workplace_turn_max_new_tokens,
                    concise_max_new_tokens=concise_max_new_tokens,
                    deep_max_new_tokens=deep_max_new_tokens,
                )[0]
            ],
            str(ip[1].get("verifier_type") or ""),
            -len(ip[1]["prompt_input_ids"]),
            ip[0],
        ),
    )
    assigned: list[dict[str, Any]] = []
    shift = int(upd_idx) % world
    for pos, (_, pit) in enumerate(indexed):
        row = pos // world
        lane = pos % world
        slot_r = lane if (row % 2 == 0) else (world - 1 - lane)
        if ((slot_r + shift) % world) == rank:
            assigned.append(pit)
    return assigned


def _cispo_seq_bucket_len(
    seq_len: int,
    bucket_shapes: Sequence[tuple[int, int]] = _CISPO_STATIC_BUCKETS,
) -> int:
    for _, s_len in bucket_shapes:
        if seq_len <= s_len:
            return int(s_len)
    return ((int(seq_len) + 127) // 128) * 128


def _lpt_balance_active_groups_across_ranks(
    local_groups: Sequence[dict[str, Any]],
    *,
    rank: int,
    world: int,
) -> list[dict[str, Any]]:
    """Globally redistribute active prompt groups by estimated rollout tokens via deterministic LPT."""
    if world <= 1 or not (dist.is_available() and dist.is_initialized()):
        return list(local_groups)
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, list(local_groups))
    all_groups = [g for sub in gathered if sub for g in sub]
    if not all_groups:
        return []
    all_groups.sort(
        key=lambda g: (
            -int(g.get("est_tokens", 0)),
            str(g["prompt"].get("example_id", "")),
            int(g.get("orig_rank", 0)),
            int(g.get("orig_item_idx", 0)),
        )
    )
    rank_loads = [0] * world
    owned: list[dict[str, Any]] = []
    for g in all_groups:
        dst_r = min(range(world), key=lambda r: (rank_loads[r], r))
        rank_loads[dst_r] += max(1, int(g.get("est_tokens", 1)))
        if dst_r == rank:
            owned.append(g)
    return owned


def pack_cispo_rollout_batches(
    active_groups: Sequence[dict[str, Any]],
    *,
    pad_id: int,
    image_token_id: int = INKLING_IMAGE_PLACEHOLDER_ID,
    bucket_shapes: Sequence[tuple[int, int]] = _CISPO_STATIC_BUCKETS,
) -> list[dict[str, Any]]:
    """Pack active CISPO rollouts into static `(B, S)` microbatches (`B*S = 8192`) grouping shared images."""
    ordered_shapes = sorted(bucket_shapes, key=lambda bs: bs[1])
    per_bucket: list[list[dict[str, Any]]] = [[] for _ in ordered_shapes]
    overflow: list[dict[str, Any]] = []

    for g_idx, g in enumerate(active_groups):
        pit = g["prompt"]
        has_img = bool(pit.get("image_paths"))
        img_key = str(pit.get("example_id") or g_idx) if has_img else None
        for r_idx, (r, adv_val) in enumerate(zip(g["rollouts"], g["advantages"], strict=True)):
            ids = list(r["input_ids"])
            msk = list(r["response_mask"])
            n_tok = int(sum(msk[1:]))
            if n_tok <= 0:
                continue
            item = {
                "group_idx": g_idx,
                "rollout_idx": r_idx,
                "prompt": pit,
                "input_ids": ids,
                "response_mask": msk,
                "adv": float(adv_val),
                "n_tok": n_tok,
                "orig_len": len(ids),
                "has_image": has_img,
                "img_key": img_key,
                "has_image_tok_in_text": (not has_img) and (image_token_id in ids),
                "cached_vis": g.get("cached_vis"),
            }
            placed = False
            for b_idx, (_, s_max) in enumerate(ordered_shapes):
                if len(ids) <= s_max:
                    per_bucket[b_idx].append(item)
                    placed = True
                    break
            if not placed:
                overflow.append(item)

    for b_idx in range(len(ordered_shapes)):
        per_bucket[b_idx].sort(
            key=lambda it: (
                1 if it["has_image_tok_in_text"] else 0,
                0 if it["has_image"] else 1,
                str(it["img_key"] or ""),
                it["group_idx"],
                it["rollout_idx"],
            )
        )

    # Promote small remainders to the next bucket iff doing so strictly reduces total microbatch count.
    for b_idx in range(len(ordered_shapes) - 1):
        b_cur = int(ordered_shapes[b_idx][0])
        b_next = int(ordered_shapes[b_idx + 1][0])
        cur_items = per_bucket[b_idx]
        n_full = (len(cur_items) // b_cur) * b_cur
        rem_items = cur_items[n_full:]
        if not rem_items:
            continue
        # Only coalesce text/normal-MM rows without unexpected image token collisions.
        if any(it["has_image_tok_in_text"] for it in rem_items) and any(
            it["has_image"] for it in per_bucket[b_idx + 1]
        ):
            continue
        n_next = len(per_bucket[b_idx + 1])
        without_cnt = 1 + ((n_next + b_next - 1) // b_next)
        with_cnt = (n_next + len(rem_items) + b_next - 1) // b_next
        if with_cnt < without_cnt:
            per_bucket[b_idx] = cur_items[:n_full]
            per_bucket[b_idx + 1].extend(rem_items)
            per_bucket[b_idx + 1].sort(
                key=lambda it: (
                    1 if it["has_image_tok_in_text"] else 0,
                    0 if it["has_image"] else 1,
                    str(it["img_key"] or ""),
                    it["group_idx"],
                    it["rollout_idx"],
                )
            )

    def _build_batch(chunk: Sequence[dict[str, Any]], b_target: int, s_target: int) -> dict[str, Any]:
        rows_ids: list[list[int]] = []
        rows_msk: list[list[int]] = []
        rows_adv: list[float] = []
        row_img_keys: list[str | None] = []
        row_prompts_by_key: dict[str, dict[str, Any]] = {}
        row_cached_by_key: dict[str, Any] = {}
        real_lens: list[int] = []
        n_tok_total = 0

        for it in chunk:
            ids = it["input_ids"]
            msk = it["response_mask"]
            pad_n = max(0, s_target - len(ids))
            rows_ids.append(ids + [int(pad_id)] * pad_n)
            rows_msk.append(msk + [0] * pad_n)
            rows_adv.append(float(it["adv"]))
            real_lens.append(int(it["orig_len"]))
            n_tok_total += int(it["n_tok"])
            ikey = it["img_key"]
            row_img_keys.append(ikey)
            if ikey is not None and ikey not in row_prompts_by_key:
                row_prompts_by_key[ikey] = it["prompt"]
                if it.get("cached_vis") is not None:
                    row_cached_by_key[ikey] = it["cached_vis"]

        for _ in range(max(0, b_target - len(chunk))):
            rows_ids.append([int(pad_id)] * s_target)
            rows_msk.append([0] * s_target)
            rows_adv.append(0.0)
            row_img_keys.append(None)

        return {
            "batch_size": int(b_target),
            "seq_len": int(s_target),
            "input_ids": torch.tensor(rows_ids, dtype=torch.long),
            "response_mask": torch.tensor(rows_msk, dtype=torch.float32),
            "row_advantages": torch.tensor(rows_adv, dtype=torch.float32),
            "n_tokens": int(n_tok_total),
            "real_lens": real_lens,
            "row_img_keys": row_img_keys,
            "prompts_by_key": row_prompts_by_key,
            "cached_vis_by_key": row_cached_by_key,
        }

    batches: list[dict[str, Any]] = []
    for (b_cap, s_cap), items in zip(ordered_shapes, per_bucket, strict=True):
        if not items:
            continue
        # Isolate any rare text item containing literal image_token_id from multimodal chunks.
        bad_text = [it for it in items if it["has_image_tok_in_text"]]
        clean_items = [it for it in items if not it["has_image_tok_in_text"]]
        for sub_list in (clean_items, bad_text):
            for start in range(0, len(sub_list), int(b_cap)):
                batches.append(_build_batch(sub_list[start : start + int(b_cap)], int(b_cap), int(s_cap)))

    for it in overflow:
        s_over = ((int(it["orig_len"]) + 127) // 128) * 128
        batches.append(_build_batch([it], 1, s_over))
    return batches


def _run_batched_forward_hidden(
    model: NativeInkling2ForConditionalGeneration,
    mb: dict[str, Any],
    *,
    rlvr_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    freeze_vision_tower: bool,
    raw_image_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    vis_embed_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int]:
    """Run forward_hidden on a batched `(B, S)` microbatch with deduplicated ViT encoding per unique image."""
    ids_t = mb["input_ids"].to(device=device)
    row_img_keys: list[str | None] = mb["row_img_keys"]
    active_img_keys = [k for k in row_img_keys if k is not None]
    if not active_img_keys:
        return model.forward_hidden(ids_t), 0

    vis_by_key: dict[str, torch.Tensor] = {}
    need_vit_keys: list[str] = []
    need_pvs: list[torch.Tensor] = []
    need_grids: list[torch.Tensor] = []
    need_vis_counts: list[int] = []

    for ikey in dict.fromkeys(active_img_keys):
        if vis_embed_cache is not None and ikey in vis_embed_cache:
            vis_by_key[ikey] = vis_embed_cache[ikey].to(device=device, dtype=dtype)
            continue
        cvis = mb["cached_vis_by_key"].get(ikey)
        if cvis is not None:
            v_dev = cvis.to(device=device, dtype=dtype)
            vis_by_key[ikey] = v_dev
            if vis_embed_cache is not None:
                vis_embed_cache[ikey] = cvis
            continue
        pit = mb["prompts_by_key"][ikey]
        cpath = pit.get("cached_vision_path") if (freeze_vision_tower or vis_embed_cache is not None) else None
        if cpath and Path(cpath).is_file():
            c_loaded = torch.load(cpath, map_location="cpu", weights_only=True)
            vis_by_key[ikey] = c_loaded.to(device=device, dtype=dtype)
            if vis_embed_cache is not None:
                vis_embed_cache[ikey] = c_loaded
            continue

        if raw_image_cache is not None and ikey in raw_image_cache:
            pv_cpu, grid_cpu = raw_image_cache[ikey]
        else:
            imgs = [Image.open(rlvr_dir / rel) for rel in pit["image_paths"]]
            pv_cpu, grid_cpu = preprocess_inkling2_images(imgs, cell_size=40, pad_mode="inkling2")
            pv_cpu = pv_cpu.to(dtype=dtype)
            if raw_image_cache is not None:
                raw_image_cache[ikey] = (pv_cpu, grid_cpu)
        need_vit_keys.append(ikey)
        need_pvs.append(pv_cpu)
        need_grids.append(grid_cpu)
        need_vis_counts.append(int(grid_cpu.prod(dim=-1).sum().item()))

    vit_vis_tokens = 0
    if need_vit_keys:
        pv_all = torch.cat(need_pvs, dim=0).to(device=device, dtype=dtype)
        grid_all = torch.cat(need_grids, dim=0).to(device=device)
        vit_vis_tokens = sum(need_vis_counts)
        vis_cat = model.vision_tower(pv_all, grid_all).to(dtype)
        for ikey, vis_part in zip(need_vit_keys, torch.split(vis_cat, need_vis_counts, dim=0), strict=True):
            vis_by_key[ikey] = vis_part
            if vis_embed_cache is not None:
                vis_embed_cache[ikey] = vis_part.detach().cpu()

    ordered_vis = torch.cat([vis_by_key[k] for k in active_img_keys], dim=0)
    hidden = model.forward_hidden_with_cached_vision(ids_t, cached_vision_embeds=ordered_vis)
    return hidden, vit_vis_tokens


def _partition_rollout_buckets(
    items_or_refs: Sequence[Any],
    *,
    prompt_of: Any,
    group_size: int,
    rollout_batch_size: int,
    max_seq_len: int,
    max_new_tokens: int,
    workplace_turn_max_new_tokens: int,
    concise_max_new_tokens: int = 0,
    deep_max_new_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Split prompts into concise/short/deep/long decode buckets to match token budgets and bound KV memory."""
    grouped: dict[str, list[Any]] = {"concise": [], "short": [], "deep": [], "long": []}
    for entry in items_or_refs:
        pit = prompt_of(entry)
        kind, _ = _prompt_rollout_budget_kind(
            pit,
            max_new_tokens=max_new_tokens,
            workplace_turn_max_new_tokens=workplace_turn_max_new_tokens,
            concise_max_new_tokens=concise_max_new_tokens,
            deep_max_new_tokens=deep_max_new_tokens,
        )
        grouped[kind].append(entry)
    out_buckets: list[dict[str, Any]] = []
    for kind in ("concise", "short", "deep", "long"):
        group = grouped[kind]
        if not group:
            continue
        ordered = sorted(group, key=lambda e: len(prompt_of(e)["prompt_input_ids"]))
        max_p = len(prompt_of(ordered[-1])["prompt_input_ids"])
        if kind == "concise":
            w_max_new = concise_max_new_tokens
            w_seq_len = min(max_seq_len, max_p + concise_max_new_tokens + 256)
            w_slots = rollout_batch_size
        elif kind == "deep":
            w_max_new = deep_max_new_tokens
            w_seq_len = min(max_seq_len, max_p + deep_max_new_tokens + 256)
            w_slots = max(group_size, min(rollout_batch_size, 128))
        elif kind == "short":
            w_max_new = max_new_tokens
            w_seq_len = min(max_seq_len, max_p + max_new_tokens + 256)
            w_slots = rollout_batch_size
        else:
            w_max_new = workplace_turn_max_new_tokens
            w_seq_len = max(max_seq_len, max_p + workplace_turn_max_new_tokens + 256)
            w_slots = max(group_size, min(rollout_batch_size, 64))
        w_prompts_per_wave = max(1, w_slots // max(1, group_size))
        w_engine_bsz = max(group_size, min(w_prompts_per_wave, len(ordered)) * group_size)
        out_buckets.append(
            {
                "kind": kind,
                "entries": ordered,
                "seq_len": w_seq_len,
                "max_new_tokens": w_max_new,
                "prompts_per_wave": w_prompts_per_wave,
                "engine_batch_size": w_engine_bsz,
            }
        )
    return out_buckets


@torch.no_grad()
def rollout_prompt_groups_batched(
    model: NativeInkling2ForConditionalGeneration,
    single_engine: Inkling2DecodeEngine,
    batch_engine: Inkling2DecodeEngine,
    tokenizer: Any,
    prompt_items: Sequence[dict[str, Any]],
    *,
    rlvr_dir: Path,
    group_size: int,
    max_seq_len: int,
    max_new_tokens: int,
    max_tool_turns: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    cached_vision_list: Sequence[torch.Tensor | None] | None = None,
    docmatix_grader: str = "v2",
    tool_turn_max_new_tokens: int = 512,
    workplace_max_tool_turns: int = 5,
    workplace_turn_max_new_tokens: int = 1024,
    prompt_max_new_tokens: Sequence[int] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[torch.Tensor | None]]:
    """Generate `G` sampled multi-turn rollouts simultaneously across `K` prompts (`K*G <= batch_engine.batch_size`)."""
    k_prompts = len(prompt_items)
    total_slots = k_prompts * group_size
    if total_slots > batch_engine.batch_size:
        raise ValueError(f"total_slots={total_slots} exceeds batch_engine.batch_size={batch_engine.batch_size}")
    if prompt_max_new_tokens is not None and len(prompt_max_new_tokens) != k_prompts:
        raise ValueError(f"prompt_max_new_tokens length ({len(prompt_max_new_tokens)}) != k_prompts ({k_prompts})")

    cfg_obj = getattr(model, "config", None)
    pad_id = int(getattr(cfg_obj, "pad_token_id", getattr(model, "pad_token_id", 199999)))
    eos_id = int(getattr(cfg_obj, "eos_token_id", getattr(model, "eos_token_id", INKLING_EOS_ID)))
    batch_engine.reset()

    prompt_id_lists: list[list[int]] = []
    vis_embeds_list: list[torch.Tensor | None] = []
    gen_seqs: list[list[int]] = [[] for _ in range(total_slots)]
    finished_list = [True] * batch_engine.batch_size
    next_toks = torch.full((batch_engine.batch_size, 1), pad_id, dtype=torch.long, device=device)

    per_prompt_caps = (
        [max(1, int(c)) for c in prompt_max_new_tokens]
        if prompt_max_new_tokens is not None
        else [max(1, int(max_new_tokens))] * k_prompts
    )
    loop_max_new = max(per_prompt_caps) if per_prompt_caps else 1

    max_prompt = max(1, max_seq_len - min(64, max(4, max_seq_len // 4)))
    for p_idx, pit in enumerate(prompt_items):
        p_ids = list(pit["prompt_input_ids"])
        if len(p_ids) > max_prompt:
            p_ids = p_ids[:max_prompt]
        prompt_id_lists.append(p_ids)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)

        cvis = cached_vision_list[p_idx] if cached_vision_list is not None else None
        vis_out = cvis
        if cvis is not None:
            first_logits = single_engine.prefill(inp, cached_vision_embeds=cvis.to(device=device))
        elif pit.get("image_paths"):
            imgs = [Image.open(rlvr_dir / rel) for rel in pit["image_paths"]]
            pv, grid = preprocess_inkling2_images(imgs, cell_size=40, pad_mode="inkling2")
            pv = pv.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            grid = grid.to(device=device)
            first_logits = single_engine.prefill(inp, pixel_values=pv, image_grid_thw=grid)
            vis_out = single_engine.last_vision_embeds.detach().cpu() if single_engine.last_vision_embeds is not None else None
        else:
            first_logits = single_engine.prefill(inp)
        vis_embeds_list.append(vis_out)

        slots = list(range(p_idx * group_size, (p_idx + 1) * group_size))
        batch_engine.prefill_slots_from_single(single_engine, slots)
        first_toks = _sample_top_p(first_logits[:, -1, :].expand(group_size, -1), temperature, top_p)
        first_cpu = first_toks.tolist()
        p_cap = per_prompt_caps[p_idx]
        for g_idx, slot in enumerate(slots):
            tid = int(first_cpu[g_idx])
            gen_seqs[slot].append(tid)
            next_toks[slot, 0] = tid
            finished_list[slot] = (tid == eos_id) or (p_cap <= 1)

    finished_t = torch.tensor(finished_list, dtype=torch.bool, device=device)
    slot_first_cap_t = (
        torch.tensor(
            [per_prompt_caps[s // group_size] if s < total_slots else 1 for s in range(batch_engine.batch_size)],
            dtype=torch.int32,
            device=device,
        )
        if prompt_max_new_tokens is not None
        else None
    )
    sync_every = 16 if device.type == "cuda" else 1
    pred_steps: list[torch.Tensor] = []
    act_steps: list[torch.Tensor] = []
    for _step in range(1, loop_max_new):
        active = (~finished_t) & (batch_engine.slot_pos < max_seq_len - 2)
        if ((_step - 1) % sync_every == 0) and not bool(active.any().item()):
            break
        logits = batch_engine.decode_step(next_toks, active_mask=active)
        preds = _sample_top_p(logits[:, -1, :], temperature, top_p)
        pred_steps.append(preds[:total_slots])
        act_steps.append(active[:total_slots])
        next_toks[:total_slots, 0] = torch.where(active[:total_slots], preds[:total_slots], pad_id)
        if batch_engine.batch_size > total_slots:
            next_toks[total_slots:, 0] = pad_id
        hit_eof_or_cap = preds == eos_id
        if slot_first_cap_t is not None:
            hit_eof_or_cap = hit_eof_or_cap | ((_step + 1) >= slot_first_cap_t)
        finished_t = finished_t | (active & hit_eof_or_cap) | (batch_engine.slot_pos >= max_seq_len - 2)
    if pred_steps:
        preds_cpu = torch.stack(pred_steps, dim=1).cpu().tolist()
        acts_cpu = torch.stack(act_steps, dim=1).cpu().tolist()
        for s in range(total_slots):
            p_row = preds_cpu[s]
            a_row = acts_cpu[s]
            gen_seqs[s].extend(int(t) for t, a in zip(p_row, a_row, strict=True) if a)

    # Batched multi-turn tool continuations across run_python and stateful workplace_env slots.
    full_tokens: list[list[int]] = []
    resp_mask: list[list[int]] = []
    cur_turn_toks: list[list[int]] = []
    tool_kinds: list[str | None] = []
    episodes: list[WorkplaceEpisode | None] = []
    tool_turns = [0] * total_slots
    tool_errs = [0] * total_slots
    for s in range(total_slots):
        pit = prompt_items[s // group_size]
        p_ids = prompt_id_lists[s // group_size]
        full_tokens.append(list(p_ids) + list(gen_seqs[s]))
        resp_mask.append([0] * len(p_ids) + [1] * len(gen_seqs[s]))
        cur_turn_toks.append(list(gen_seqs[s]))
        if pit.get("verifier_type") == "workplace_env":
            tool_kinds.append("workplace_env")
            episodes.append(WorkplaceEpisode())
        elif any((t.get("function") or t).get("name") == "run_python" for t in (pit.get("tools") or [])):
            tool_kinds.append("run_python")
            episodes.append(None)
        else:
            tool_kinds.append(None)
            episodes.append(None)

    eff_max_turns = max(
        workplace_max_tool_turns if any(k == "workplace_env" for k in tool_kinds) else 0,
        max_tool_turns if any(k == "run_python" for k in tool_kinds) else 0,
    )
    if eff_max_turns > 0:
        for turn_idx in range(eff_max_turns):
            pending_py: list[tuple[int, str]] = []
            pending_wp: list[tuple[int, list[dict[str, Any]]]] = []
            for s in range(total_slots):
                kind = tool_kinds[s]
                if not kind or not cur_turn_toks[s]:
                    cur_turn_toks[s] = []
                    continue
                turn_limit = workplace_max_tool_turns if kind == "workplace_env" else max_tool_turns
                if turn_idx >= turn_limit:
                    cur_turn_toks[s] = []
                    continue
                decoded_turn = tokenizer.decode(cur_turn_toks[s], skip_special_tokens=False)
                parsed_turn = parse_inkling_response(decoded_turn)
                if kind == "run_python":
                    py_calls = [c for c in parsed_turn.tool_calls if c.get("name") == "run_python" and c.get("valid_json")]
                    code = str((py_calls[-1].get("arguments") or {}).get("code") or "") if py_calls else ""
                    if not code.strip():
                        cur_turn_toks[s] = []
                        continue
                    pending_py.append((s, code))
                else:
                    valid_calls = [c for c in parsed_turn.tool_calls if c.get("valid_json")]
                    if not valid_calls:
                        cur_turn_toks[s] = []
                        continue
                    pending_wp.append((s, valid_calls))

            if not pending_py and not pending_wp:
                break

            slot_resp: dict[int, tuple[list[int], bool]] = {}
            if pending_py:
                with ThreadPoolExecutor(max_workers=min(8, len(pending_py))) as pool:
                    exec_results = list(pool.map(lambda sc: execute_sandboxed_python(sc[1], timeout_s=4.0), pending_py))
                for (s, _), res in zip(pending_py, exec_results, strict=True):
                    tool_out = res["stdout"].strip() if res["ok"] else (res["stderr"].strip() or "Execution error")
                    if not tool_out:
                        tool_out = "(no output)"
                    rtoks = build_tool_response_tokens(tokenizer, "run_python", tool_out, is_error=not res["ok"])
                    slot_resp[s] = (rtoks, not res["ok"])

            for s, valid_calls in pending_wp:
                ep = episodes[s]
                assert ep is not None
                rtoks: list[int] = []
                had_err = False
                for call in valid_calls:
                    tname, ttext, is_err = ep.execute(call)
                    if is_err:
                        had_err = True
                    rtoks.extend(build_tool_response_tokens(tokenizer, tname, ttext, is_error=is_err))
                slot_resp[s] = (rtoks, had_err)

            turn_finished = torch.ones((batch_engine.batch_size,), dtype=torch.bool, device=device)
            next_toks.fill_(pad_id)
            active_slots: list[int] = []
            for s in sorted(slot_resp):
                resp_toks, is_err = slot_resp[s]
                feed_toks = [cur_turn_toks[s][-1]] + resp_toks
                if int(batch_engine.slot_pos[s].item()) + len(feed_toks) + 32 >= max_seq_len:
                    cur_turn_toks[s] = []
                    continue
                tool_turns[s] += 1
                if is_err:
                    tool_errs[s] += 1
                batch_engine.copy_slot_to_single(s, single_engine)
                adv_logits = single_engine.advance_single_tokens(feed_toks, chunk_size=128)
                batch_engine.prefill_slots_from_single(single_engine, [s])
                full_tokens[s].extend(resp_toks)
                resp_mask[s].extend([0] * len(resp_toks))
                next_tid = int(_sample_top_p(adv_logits[:, -1, :], temperature, top_p).item())
                cur_turn_toks[s] = [next_tid]
                full_tokens[s].append(next_tid)
                resp_mask[s].append(1)
                next_toks[s, 0] = next_tid
                if next_tid != eos_id and int(batch_engine.slot_pos[s].item()) < max_seq_len - 2:
                    turn_finished[s] = False
                    active_slots.append(s)
                else:
                    cur_turn_toks[s] = []

            if not active_slots:
                break
            slot_caps = [
                (workplace_turn_max_new_tokens if (s < total_slots and tool_kinds[s] == "workplace_env") else tool_turn_max_new_tokens)
                for s in range(batch_engine.batch_size)
            ]
            slot_cap_t = torch.tensor(slot_caps, dtype=torch.int32, device=device)
            turn_finished = turn_finished | (slot_cap_t <= 1)
            max_sub_new = max(
                workplace_turn_max_new_tokens if tool_kinds[s] == "workplace_env" else tool_turn_max_new_tokens
                for s in active_slots
            )
            sub_pred_steps: list[torch.Tensor] = []
            sub_act_steps: list[torch.Tensor] = []
            for _sub_step in range(1, max_sub_new):
                active = (~turn_finished) & (batch_engine.slot_pos < max_seq_len - 2)
                if ((_sub_step - 1) % sync_every == 0) and not bool(active.any().item()):
                    break
                logits = batch_engine.decode_step(next_toks, active_mask=active)
                preds = _sample_top_p(logits[:, -1, :], temperature, top_p)
                sub_pred_steps.append(preds[:total_slots])
                sub_act_steps.append(active[:total_slots])
                next_toks[:total_slots, 0] = torch.where(active[:total_slots], preds[:total_slots], pad_id)
                if batch_engine.batch_size > total_slots:
                    next_toks[total_slots:, 0] = pad_id
                hit_cap = (_sub_step + 1) >= slot_cap_t
                turn_finished = turn_finished | (active & ((preds == eos_id) | hit_cap)) | (batch_engine.slot_pos >= max_seq_len - 2)
            if sub_pred_steps:
                sp_cpu = torch.stack(sub_pred_steps, dim=1).cpu().tolist()
                sa_cpu = torch.stack(sub_act_steps, dim=1).cpu().tolist()
                for s in active_slots:
                    added = [int(t) for t, a in zip(sp_cpu[s], sa_cpu[s], strict=True) if a]
                    if added:
                        cur_turn_toks[s].extend(added)
                        full_tokens[s].extend(added)
                        resp_mask[s].extend([1] * len(added))

    # Pre-warm Lean 4.36.0 kernel checks in parallel so G*K rollouts overlap CPU verification.
    if any(p.get("verifier_type") == "formal_lean" for p in prompt_items):
        lean_jobs: dict[tuple[str, str], tuple[str, Any]] = {}
        for p_idx, pit in enumerate(prompt_items):
            if pit.get("verifier_type") != "formal_lean":
                continue
            p_ids = prompt_id_lists[p_idx]
            gt = pit["ground_truth"]
            gt_key = json.dumps(gt, sort_keys=True, ensure_ascii=False, separators=(",", ":")) if not isinstance(gt, str) else gt
            for g_idx in range(group_size):
                slot = p_idx * group_size + g_idx
                raw_out = tokenizer.decode(full_tokens[slot][len(p_ids) :], skip_special_tokens=False)
                ftext = parse_inkling_response(raw_out).final_text
                lean_jobs.setdefault((gt_key, ftext), (ftext, gt))
        if lean_jobs:
            with ThreadPoolExecutor(max_workers=min(8, len(lean_jobs))) as pool:
                list(pool.map(lambda job: verify_formal_lean(job[0], job[1]), lean_jobs.values()))

    grouped_rollouts: list[list[dict[str, Any]]] = []
    for p_idx, pit in enumerate(prompt_items):
        p_ids = prompt_id_lists[p_idx]
        p_rolls: list[dict[str, Any]] = []
        for g_idx in range(group_size):
            slot = p_idx * group_size + g_idx
            gen_only_toks = full_tokens[slot][len(p_ids) :]
            raw_out = tokenizer.decode(gen_only_toks, skip_special_tokens=False)
            vr, health = score_eval_item(pit, raw_out, tool_exec_errors=tool_errs[slot], docmatix_grader=docmatix_grader)
            p_rolls.append(
                {
                    "input_ids": full_tokens[slot][:max_seq_len],
                    "response_mask": resp_mask[slot][:max_seq_len],
                    "prompt_len": len(p_ids),
                    "gen_tokens": int(sum(resp_mask[slot][:max_seq_len])),
                    "tool_turns": tool_turns[slot],
                    "score": float(vr.score),
                    "reward": compute_rl_rollout_reward(pit, vr, health),
                    "passed": bool(vr.passed),
                    "truncated": bool(health["truncated"]),
                    "repetition_loop": bool(health["repetition_loop"]),
                }
            )
        grouped_rollouts.append(p_rolls)
    return grouped_rollouts, vis_embeds_list


@torch.no_grad()
def rollout_prompt_group(
    model: NativeInkling2ForConditionalGeneration,
    single_engine: Inkling2DecodeEngine,
    batch_engine: Inkling2DecodeEngine,
    tokenizer: Any,
    prompt_item: dict[str, Any],
    *,
    rlvr_dir: Path,
    group_size: int,
    max_seq_len: int,
    max_new_tokens: int,
    max_tool_turns: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    cached_vision: torch.Tensor | None = None,
    docmatix_grader: str = "v2",
    tool_turn_max_new_tokens: int = 512,
    workplace_max_tool_turns: int = 5,
    workplace_turn_max_new_tokens: int = 1024,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Generate `G` sampled multi-turn rollouts for one prompt with exact per-token response masks."""
    grouped, vis_list = rollout_prompt_groups_batched(
        model,
        single_engine,
        batch_engine,
        tokenizer,
        [prompt_item],
        rlvr_dir=rlvr_dir,
        group_size=group_size,
        max_seq_len=max_seq_len,
        max_new_tokens=max_new_tokens,
        max_tool_turns=max_tool_turns,
        temperature=temperature,
        top_p=top_p,
        device=device,
        cached_vision_list=[cached_vision],
        docmatix_grader=docmatix_grader,
        tool_turn_max_new_tokens=tool_turn_max_new_tokens,
        workplace_max_tool_turns=workplace_max_tool_turns,
        workplace_turn_max_new_tokens=workplace_turn_max_new_tokens,
    )
    return grouped[0], vis_list[0]


def resolve_prompt_efficiency_bonus(
    prompt_item: Mapping[str, Any],
    *,
    efficiency_bonus: float,
    no_deep_efficiency_bonus: bool = False,
) -> float:
    """Exempt deep reasoning (`math`, `visual_arc_grid`) prompts from efficiency length bonus when requested."""
    if no_deep_efficiency_bonus and str(prompt_item.get("verifier_type") or "") in ("math", "visual_arc_grid"):
        return 0.0
    return float(efficiency_bonus)


def compute_cispo_group_advantages(
    rollouts: list[dict[str, Any]],
    *,
    efficiency_max_bonus: float = 0.05,
) -> tuple[list[float], bool]:
    """Outcome + graded partial rewards and mild Forge V2 efficiency bonus on correct rollouts; skip flat groups."""
    raw_scores = [float(r["score"]) for r in rollouts]
    base_rewards = [
        float(r["reward"]) if "reward" in r else (1.0 if s >= 0.5 else 0.0)
        for r, s in zip(rollouts, raw_scores, strict=True)
    ]
    correct_costs = [
        float(r["gen_tokens"] + 64 * r["tool_turns"])
        for r, s, rew in zip(rollouts, raw_scores, base_rewards, strict=True)
        if s >= 0.5 and rew >= 0.5
    ]
    med_cost = statistics.median(correct_costs) if correct_costs else 1.0
    has_correct = any(s >= 0.5 for s in raw_scores)
    all_correct = all(s >= 0.5 for s in raw_scores)
    has_loop = any(bool(r.get("repetition_loop")) for r in rollouts)
    has_positive_signal = any(b > 0.0 for b in base_rewards)
    if not has_positive_signal or (all_correct and not has_loop):
        return [0.0] * len(rollouts), False
    if (not has_correct) and (max(base_rewards) - min(base_rewards) < 0.04):
        return [0.0] * len(rollouts), False

    rewards: list[float] = []
    for r, s, base in zip(rollouts, raw_scores, base_rewards, strict=True):
        bonus = 0.0
        if s >= 0.5 and efficiency_max_bonus > 0.0 and med_cost > 0.0:
            cost = float(r["gen_tokens"] + 64 * r["tool_turns"])
            bonus = efficiency_max_bonus * max(0.0, min(1.0, (med_cost - cost) / med_cost))
        rep_penalty = 0.10 if r.get("repetition_loop") else 0.0
        rewards.append(base + bonus - rep_penalty)

    mean_r = statistics.fmean(rewards)
    var_r = statistics.fmean([(x - mean_r) ** 2 for x in rewards])
    std_r = math.sqrt(var_r)
    if std_r < 1e-6:
        return [0.0] * len(rollouts), False
    advs = [(x - mean_r) / (std_r + 1e-6) for x in rewards]
    return advs, True


def run_sft_mode(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sft_dir = Path(args.sft_dir)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    train_rows = [json.loads(ln) for ln in (sft_dir / "train.jsonl").open(encoding="utf-8")]
    val_rows = [json.loads(ln) for ln in (sft_dir / "val.jsonl").open(encoding="utf-8")]
    if args.sft_categories:
        train_rows = filter_sft_rows_by_categories(train_rows, args.sft_categories)
        filtered_val = filter_sft_rows_by_categories(val_rows, args.sft_categories)
        if filtered_val:
            val_rows = filtered_val
        if not train_rows:
            raise ValueError(f"sft_categories={args.sft_categories!r} matched 0 training rows")
    if args.freeze_text_backbone:
        train_rows = [r for r in train_rows if r.get("image_paths")]
        val_rows = [r for r in val_rows if r.get("image_paths")]
        if not train_rows or not val_rows:
            raise ValueError("freeze_text_backbone requires multimodal SFT rows with non-empty image_paths")

    ckpt_src = args.resume_from or args.checkpoint
    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=True, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=True)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_inkling2_checkpoint(model, ckpt_src)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    if args.freeze_structural_loops:
        freeze_structural_routing_and_loops(model)
    if args.freeze_text_backbone:
        freeze_text_backbone_parameters(model)
    if args.freeze_vision_tower:
        model.vision_tower.requires_grad_(False)
    model.to(device)

    optimizer = MasterAdamW(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        vit_lr_mult=0.0 if args.freeze_vision_tower else args.vit_lr_mult,
        betas=(0.9, 0.95),
        eps=args.eps,
        grad_clip=args.grad_clip,
        zero1=(world > 1),
        in_place_grad_cast=True,
    )
    start_step = 0
    if args.resume_from:
        start_step = load_posttrain_optimizer_state(optimizer, Path(args.resume_from))

    batches = pack_sft_examples(
        train_rows,
        dataset_root=sft_dir,
        max_seq_len=args.max_seq_len,
        pad_id=cfg.pad_token_id,
        dtype=dtype,
        shuffle_seed=args.seed,
        lazy_images=True,
        mask_thinking=bool(args.sft_mask_thinking),
    )
    val_batches = pack_sft_examples(
        val_rows[:64],
        dataset_root=sft_dir,
        max_seq_len=args.max_seq_len,
        pad_id=cfg.pad_token_id,
        dtype=dtype,
        shuffle_seed=None,
        lazy_images=True,
        mask_thinking=bool(args.sft_mask_thinking),
    )
    grad_accum = max(1, args.global_batch_sequences // max(1, world))
    batch_cursor = (start_step * grad_accum * world) % max(1, len(batches))
    epoch_idx = (start_step * grad_accum * world) // max(1, len(batches))

    metrics_log: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for step in range(start_step, args.total_steps):
        t_step = time.time()
        lr = compute_cosine_lr(step, total_steps=args.total_steps, warmup_steps=args.warmup_steps, peak_lr=args.lr)
        # Pick `grad_accum` packed sequences per rank in this step.
        local_micros: list[dict[str, Any]] = []
        local_tokens = 0
        for _ in range(grad_accum):
            if batch_cursor + world > len(batches):
                epoch_idx += 1
                batches = pack_sft_examples(
                    train_rows,
                    dataset_root=sft_dir,
                    max_seq_len=args.max_seq_len,
                    pad_id=cfg.pad_token_id,
                    dtype=dtype,
                    shuffle_seed=args.seed + epoch_idx,
                    lazy_images=True,
                    mask_thinking=bool(args.sft_mask_thinking),
                )
                batch_cursor = 0
            mb = batches[batch_cursor + rank]
            batch_cursor += world
            local_micros.append(mb)
            local_tokens += int((mb["loss_mask"][:, 1:] > 0).sum().item())

        tok_t = torch.tensor([float(local_tokens)], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
        global_tokens = max(1.0, float(tok_t.item()))

        ce_sum_log = 0.0
        for mb in local_micros:
            inp = mb["input_ids"].to(device)
            msk = mb["loss_mask"].to(device)
            pos = mb["position_ids"].to(device)
            did = mb["doc_id"].to(device)
            pv_cpu, grid_cpu = materialize_sft_batch_images(mb, dataset_root=sft_dir, dtype=dtype)
            pv = pv_cpu.to(device) if pv_cpu is not None else None
            grid = grid_cpu.to(device) if grid_cpu is not None else None
            hidden = model.forward_hidden(inp, pixel_values=pv, image_grid_thw=grid, position_ids=pos, doc_id=did)
            ce_sum, _ = chunked_lm_cross_entropy(
                model.lm_head,
                hidden,
                inp,
                msk,
                unpadded_vocab_size=cfg.unpadded_vocab_size,
                chunk_size=args.lm_head_chunk_size,
                logit_softcap=float(cfg.final_logit_softcapping),
            )
            ce_sum_log += float(ce_sum.detach().item())
            scaled = ce_sum * (float(world) / global_tokens)
            scaled.backward()

        sync_dp_gradients_to_owners(optimizer)
        grad_norm = float(optimizer.step(lr=lr).item())

        loss_t = torch.tensor([ce_sum_log], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        global_loss = float(loss_t.item()) / global_tokens
        peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0

        done_step = step + 1
        rec = {
            "step": done_step,
            "lr": round(lr, 8),
            "loss": round(global_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "global_sup_tokens": int(global_tokens),
            "peak_hbm_gib": round(peak_gib, 2),
            "step_sec": round(time.time() - t_step, 2),
        }

        if args.eval_every > 0 and done_step % args.eval_every == 0:
            model.eval()
            val_ce = 0.0
            val_toks = 0
            with torch.no_grad():
                for v_idx in range(rank, len(val_batches), max(1, world)):
                    vmb = val_batches[v_idx]
                    inp = vmb["input_ids"].to(device)
                    msk = vmb["loss_mask"].to(device)
                    pos = vmb["position_ids"].to(device)
                    did = vmb["doc_id"].to(device)
                    pv_cpu, grid_cpu = materialize_sft_batch_images(vmb, dataset_root=sft_dir, dtype=dtype)
                    pv = pv_cpu.to(device) if pv_cpu is not None else None
                    grid = grid_cpu.to(device) if grid_cpu is not None else None
                    vh = model.forward_hidden(inp, pixel_values=pv, image_grid_thw=grid, position_ids=pos, doc_id=did)
                    v_sum, v_n = chunked_lm_cross_entropy(
                        model.lm_head,
                        vh,
                        inp,
                        msk,
                        unpadded_vocab_size=cfg.unpadded_vocab_size,
                        chunk_size=args.lm_head_chunk_size,
                        logit_softcap=float(cfg.final_logit_softcapping),
                    )
                    val_ce += float(v_sum.item())
                    val_toks += v_n
            vt = torch.tensor([val_ce, float(val_toks)], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(vt, op=dist.ReduceOp.SUM)
            rec["val_loss"] = round(float(vt[0].item()) / max(1.0, float(vt[1].item())), 5)
            model.train()

        if rank == 0:
            metrics_log.append(rec)
            print("SFT", json.dumps(rec), flush=True)

        if args.save_every > 0 and (done_step % args.save_every == 0 or done_step == args.total_steps):
            save_posttrain_checkpoint(
                model,
                optimizer,
                out_dir / f"step_{done_step:04d}",
                parent_dir=Path(args.checkpoint),
                step=done_step,
                extra_state=rec,
                save_optimizer=not args.skip_optimizer_save,
            )

    if rank == 0:
        (out_dir / "sft_metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n", encoding="utf-8")


def _stratified_rank_shard(
    candidates: Sequence[dict[str, Any]],
    rank: int,
    world: int,
) -> list[dict[str, Any]]:
    """Shard candidates across ranks evenly within each verifier_type so multi-turn work is balanced."""
    if world <= 1:
        return sorted(candidates, key=lambda c: len(c["prompt_input_ids"]))
    by_vt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_vt[str(c.get("verifier_type") or "unknown")].append(c)
    shard: list[dict[str, Any]] = []
    offset = 0
    for vt in sorted(by_vt):
        group = by_vt[vt]
        for idx, item in enumerate(group):
            if (offset + idx) % world == rank:
                shard.append(item)
        offset += len(group)
    return sorted(shard, key=lambda c: len(c["prompt_input_ids"]))


def _sync_ranks(device: torch.device, rank: int, world: int) -> None:
    if world <= 1 or not dist.is_initialized():
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.barrier()
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, rank)


def run_calibrate_rl_mode(args: argparse.Namespace) -> None:
    check_graders(workplace_mode="env")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    rlvr_dir = Path(args.rlvr_dir)
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "vision_cache"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
    _sync_ranks(device, rank, world)

    cand_path = Path(args.candidates_file) if args.candidates_file else (rlvr_dir / "rl_train_candidates.jsonl")
    candidates = [json.loads(ln) for ln in cand_path.open(encoding="utf-8") if ln.strip()]
    if args.max_prompts > 0:
        candidates = candidates[: args.max_prompts]
    if any(c.get("verifier_type") == "formal_lean" for c in candidates):
        check_graders(workplace_mode="env", require_lean=True)
    shard = _stratified_rank_shard(candidates, rank, world)

    progress_path = out_dir / f"_cal_done_rank{rank}.jsonl"
    done_ids: set[str] = set()
    local_active: list[dict[str, Any]] = []
    local_stats: dict[str, int] = defaultdict(int)
    if progress_path.is_file():
        for ln in progress_path.open(encoding="utf-8"):
            if not ln.strip():
                continue
            entry = json.loads(ln)
            eid = str(entry["example_id"])
            if eid in done_ids:
                continue
            done_ids.add(eid)
            dom = str(entry.get("domain") or "unknown")
            status = str(entry.get("status") or "all_fail")
            local_stats["total"] += 1
            local_stats[f"{dom}_total"] += 1
            if status == "all_pass":
                local_stats[f"{dom}_all_pass"] += 1
            elif status == "all_fail":
                local_stats[f"{dom}_all_fail"] += 1
            else:
                local_stats["active"] += 1
                local_stats[f"{dom}_active"] += 1
                if entry.get("graded_active"):
                    local_stats[f"{dom}_graded_active"] += 1
                if entry.get("record") is not None:
                    local_active.append(entry["record"])
        if rank == 0:
            print(f"[calibrate] rank={rank} resumed {len(done_ids)}/{len(shard)} done items from {progress_path}", flush=True)

    pending_shard = [c for c in shard if str(c["example_id"]) not in done_ids]

    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=False, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_inkling2_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=False)
    torch.manual_seed(args.seed + rank)
    buckets = _partition_rollout_buckets(
        pending_shard,
        prompt_of=lambda c: c,
        group_size=args.group_size,
        rollout_batch_size=args.rollout_batch_size,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
        concise_max_new_tokens=args.concise_max_new_tokens,
        deep_max_new_tokens=args.deep_max_new_tokens,
    )
    for bkt in buckets:
        b_items = bkt["entries"]
        b_seq_len = bkt["seq_len"]
        b_max_new = bkt["max_new_tokens"]
        b_ppw = bkt["prompts_per_wave"]
        sched = DecodeScheduleConfig(max_seq_len=b_seq_len)
        single_engine = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
        batch_engine = Inkling2DecodeEngine(model, batch_size=bkt["engine_batch_size"], schedule=sched)
        total_waves = max(1, (len(b_items) + b_ppw - 1) // b_ppw)
        try:
            for w_start in range(0, len(b_items), b_ppw):
                t_wave = time.time()
                wave_items = b_items[w_start : w_start + b_ppw]
                grouped_rolls, vis_list = rollout_prompt_groups_batched(
                    model,
                    single_engine,
                    batch_engine,
                    tok,
                    wave_items,
                    rlvr_dir=rlvr_dir,
                    group_size=args.group_size,
                    max_seq_len=b_seq_len,
                    max_new_tokens=b_max_new,
                    max_tool_turns=args.max_tool_turns,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    device=device,
                    docmatix_grader=args.docmatix_grader,
                    tool_turn_max_new_tokens=args.tool_turn_max_new_tokens,
                    workplace_max_tool_turns=args.workplace_max_tool_turns,
                    workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
                )
                wave_progress: list[dict[str, Any]] = []
                for item, rollouts, vis_embeds in zip(wave_items, grouped_rolls, vis_list, strict=True):
                    passes = sum(1 for r in rollouts if (not r["truncated"]) and r["score"] >= 0.5)
                    r_vals = [float(r.get("reward", r["score"])) for r in rollouts]
                    graded_active = (
                        (passes == 0)
                        and (max(r_vals, default=0.0) > 0.0)
                        and ((max(r_vals) - min(r_vals)) >= 0.04)
                    )
                    dom = item.get("domain", "unknown")
                    local_stats["total"] += 1
                    local_stats[f"{dom}_total"] += 1
                    if passes == args.group_size:
                        local_stats[f"{dom}_all_pass"] += 1
                        wave_progress.append({"example_id": item["example_id"], "domain": dom, "status": "all_pass"})
                    elif passes == 0 and not graded_active:
                        local_stats[f"{dom}_all_fail"] += 1
                        wave_progress.append({"example_id": item["example_id"], "domain": dom, "status": "all_fail"})
                    else:
                        local_stats["active"] += 1
                        local_stats[f"{dom}_active"] += 1
                        if graded_active:
                            local_stats[f"{dom}_graded_active"] += 1
                        rec = dict(item)
                        rec["pass_count_at_cal"] = passes
                        rec["max_cal_reward"] = round(max(r_vals, default=0.0), 4)
                        if vis_embeds is not None:
                            cpath = cache_dir / f"{item['example_id']}.pt"
                            _oss_safe_torch_save(vis_embeds.to(torch.bfloat16), cpath)
                            rec["cached_vision_path"] = str(cpath)
                        local_active.append(rec)
                        wave_progress.append(
                            {
                                "example_id": item["example_id"],
                                "domain": dom,
                                "status": "active",
                                "graded_active": graded_active,
                                "record": rec,
                            }
                        )
                with progress_path.open("a", encoding="utf-8") as pf:
                    for wp in wave_progress:
                        pf.write(json.dumps(wp, ensure_ascii=False) + "\n")
                    pf.flush()
                    os.fsync(pf.fileno())
                if rank == 0:
                    print(
                        f"[calibrate:{bkt['kind']}] wave={w_start // b_ppw + 1}/{total_waves} "
                        f"seq={b_seq_len} active={local_stats['active']}/{local_stats['total']} "
                        f"sec={time.time() - t_wave:.1f}",
                        flush=True,
                    )
        finally:
            single_engine.close()
            batch_engine.close()
            del batch_engine, single_engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    act_rank_path = out_dir / f"_active_rank{rank}.jsonl"
    stats_rank_path = out_dir / f"_stats_rank{rank}.json"
    with act_rank_path.open("w", encoding="utf-8") as af:
        for r in local_active:
            af.write(json.dumps(r, ensure_ascii=False) + "\n")
        af.flush()
        os.fsync(af.fileno())
    with stats_rank_path.open("w", encoding="utf-8") as sf:
        sf.write(json.dumps(dict(local_stats)) + "\n")
        sf.flush()
        os.fsync(sf.fileno())
    _sync_ranks(device, rank, world)

    if rank == 0:
        missing_files = [
            str(p)
            for r in range(world)
            for p in (out_dir / f"_active_rank{r}.jsonl", out_dir / f"_stats_rank{r}.json")
            if not p.is_file()
        ]
        assert not missing_files, f"Missing rank calibration outputs before merge: {missing_files}"
        merged_active: list[dict[str, Any]] = []
        merged_stats: dict[str, int] = defaultdict(int)
        for r in range(world):
            ap = out_dir / f"_active_rank{r}.jsonl"
            for ln in ap.open(encoding="utf-8"):
                if ln.strip():
                    merged_active.append(json.loads(ln))
            sp = out_dir / f"_stats_rank{r}.json"
            st = json.loads(sp.read_text(encoding="utf-8"))
            for k, v in st.items():
                merged_stats[k] += int(v)
        merged_active.sort(key=lambda r: str(r["example_id"]))
        act_path = out_dir / "calibrated_active_prompts.jsonl"
        with act_path.open("w", encoding="utf-8") as f:
            for r in merged_active:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = {"active_prompts": len(merged_active), "stats": dict(merged_stats)}
        (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for pat in ("_active_rank*.jsonl", "_stats_rank*.json", "_cal_done_rank*.jsonl"):
            for tp in out_dir.glob(pat):
                tp.unlink(missing_ok=True)
        print("CALIBRATION:", json.dumps(summary, indent=2), flush=True)

    _sync_ranks(device, rank, world)


def run_cispo_mode(args: argparse.Namespace) -> None:
    if compute_policy_loss_cispo is None or ActorConfig is None:
        raise RuntimeError("verl is required on PYTHONPATH for cispo mode")
    check_graders(workplace_mode="env")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    rlvr_dir = Path(args.rlvr_dir)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    prompts_path = Path(args.active_prompts) if args.active_prompts else (rlvr_dir / "rl_train_candidates.jsonl")
    prompts = [json.loads(ln) for ln in prompts_path.open(encoding="utf-8")]
    if any(p.get("verifier_type") == "formal_lean" for p in prompts):
        check_graders(workplace_mode="env", require_lean=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=False)

    ckpt_src = args.resume_from or args.checkpoint
    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=True, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=True)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_inkling2_checkpoint(model, ckpt_src)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    if args.freeze_structural_loops:
        freeze_structural_routing_and_loops(model)
    if args.freeze_vision_tower:
        model.vision_tower.requires_grad_(False)
    model.to(device)

    optimizer = MasterAdamW(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        vit_lr_mult=0.0 if args.freeze_vision_tower else args.vit_lr_mult,
        betas=(0.9, 0.95),
        eps=args.eps,
        grad_clip=args.grad_clip,
        zero1=(world > 1),
        in_place_grad_cast=True,
    )
    start_upd = 0
    if args.resume_from:
        start_upd = load_posttrain_optimizer_state(optimizer, Path(args.resume_from))

    actor_cfg = ActorConfig(
        strategy="fsdp2",
        rollout_n=args.group_size,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=args.clip_ratio_low,
        clip_ratio_low=args.clip_ratio_low,
        clip_ratio_high=args.clip_ratio_high,
        global_batch_info={},
    )

    sched = DecodeScheduleConfig(max_seq_len=args.max_seq_len)
    prompts_per_wave = max(1, args.rollout_batch_size // max(1, args.group_size))

    per_rank_prompts = max(1, args.prompts_per_update // max(1, world))
    updates_per_wave = max(1, args.rollout_batch_size // max(1, per_rank_prompts * args.group_size))
    rng = random.Random(args.seed)
    epoch_prompts = list(prompts)
    rng.shuffle(epoch_prompts)
    p_cursor = (start_upd * args.prompts_per_update) % max(1, len(epoch_prompts))

    metrics_log: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    upd_base = start_upd
    while upd_base < args.total_updates:
        cur_wave_updates = min(updates_per_wave, args.total_updates - upd_base)
        if args.save_every > 0:
            next_save_rem = args.save_every - (upd_base % args.save_every)
            cur_wave_updates = min(cur_wave_updates, next_save_rem)

        t_wave = time.time()
        sub_prompts: list[list[dict[str, Any]]] = []
        for sub_u in range(cur_wave_updates):
            batch_prompts: list[dict[str, Any]] = []
            while len(batch_prompts) < args.prompts_per_update:
                if p_cursor >= len(epoch_prompts):
                    rng.shuffle(epoch_prompts)
                    p_cursor = 0
                batch_prompts.append(epoch_prompts[p_cursor])
                p_cursor += 1
            local_assigned = _stratified_rank_assign_update(
                batch_prompts,
                rank=rank,
                world=world,
                upd_idx=upd_base + sub_u,
                max_new_tokens=args.max_new_tokens,
                workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
                concise_max_new_tokens=args.concise_max_new_tokens,
                deep_max_new_tokens=args.deep_max_new_tokens,
            )
            sub_prompts.append(local_assigned[:per_rank_prompts] if len(local_assigned) > per_rank_prompts else local_assigned)

        # 1. Unified per-slot-capped wave rollout phase (`eval()` + `no_grad()`, CUDA-graph accelerated, freeing KV cache)
        model.eval()
        t_roll0 = time.time()
        flat_refs = [
            (sub_idx, item_idx, pit)
            for sub_idx, lp_list in enumerate(sub_prompts)
            for item_idx, pit in enumerate(lp_list)
        ]
        flat_refs.sort(key=lambda ref: len(ref[2]["prompt_input_ids"]))

        roll_map: dict[tuple[int, int], tuple[dict[str, Any], torch.Tensor | None, list[dict[str, Any]], torch.Tensor | None]] = {}
        wave_rollout_flops = [0.0] * cur_wave_updates
        vit_fwd_100 = float(vision_model_flops(vcfg, 100, backward=False)) / 100.0
        vit_bwd_100 = float(vision_model_flops(vcfg, 100, backward=True)) / 100.0

        if flat_refs:
            wave_req_seq = max(
                max(
                    args.max_seq_len,
                    len(ref[2]["prompt_input_ids"]) + args.workplace_turn_max_new_tokens + 256,
                )
                if _prompt_rollout_budget_kind(
                    ref[2],
                    max_new_tokens=args.max_new_tokens,
                    workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
                    concise_max_new_tokens=args.concise_max_new_tokens,
                    deep_max_new_tokens=args.deep_max_new_tokens,
                )[0] == "long"
                else args.max_seq_len
                for ref in flat_refs
            )
            wave_ppw = max(1, args.rollout_batch_size // max(1, args.group_size))
            wave_engine_bsz = max(args.group_size, min(wave_ppw, len(flat_refs)) * args.group_size)
            wave_sched = DecodeScheduleConfig(max_seq_len=wave_req_seq, use_cuda_graph=True)
            single_engine = Inkling2DecodeEngine(model, batch_size=1, schedule=wave_sched)
            batch_engine = Inkling2DecodeEngine(model, batch_size=wave_engine_bsz, schedule=wave_sched)
            try:
                for w_start in range(0, len(flat_refs), wave_ppw):
                    chunk_refs = flat_refs[w_start : w_start + wave_ppw]
                    wave_pits = [ref[2] for ref in chunk_refs]
                    wave_budgets = [
                        _prompt_rollout_budget_kind(
                            pit,
                            max_new_tokens=args.max_new_tokens,
                            workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
                            concise_max_new_tokens=args.concise_max_new_tokens,
                            deep_max_new_tokens=args.deep_max_new_tokens,
                        )[1]
                        for pit in wave_pits
                    ]
                    wave_cvis: list[torch.Tensor | None] = []
                    for pit in wave_pits:
                        cvis = None
                        cpath = pit.get("cached_vision_path") if args.freeze_vision_tower else None
                        if cpath and Path(cpath).is_file():
                            cvis = torch.load(cpath, map_location="cpu", weights_only=True)
                        wave_cvis.append(cvis)

                    grouped_rolls, vis_list = rollout_prompt_groups_batched(
                        model,
                        single_engine,
                        batch_engine,
                        tokenizer,
                        wave_pits,
                        rlvr_dir=rlvr_dir,
                        group_size=args.group_size,
                        max_seq_len=wave_req_seq,
                        max_new_tokens=max(wave_budgets),
                        max_tool_turns=args.max_tool_turns,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        device=device,
                        cached_vision_list=wave_cvis,
                        docmatix_grader=args.docmatix_grader,
                        tool_turn_max_new_tokens=args.tool_turn_max_new_tokens,
                        workplace_max_tool_turns=args.workplace_max_tool_turns,
                        workplace_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
                        prompt_max_new_tokens=wave_budgets,
                    )
                    for (sub_idx, item_idx, pit), cvis, rollouts, live_vis in zip(
                        chunk_refs, wave_cvis, grouped_rolls, vis_list, strict=True
                    ):
                        roll_map[(sub_idx, item_idx)] = (pit, cvis, rollouts, live_vis)
            finally:
                # Release decode KV buffers and CUDA Graph pools before old_log_probs / backward.
                single_engine.close()
                batch_engine.close()
                del batch_engine, single_engine
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()

        local_rollout_sec = time.time() - t_roll0
        if world > 1 and dist.is_initialized():
            roll_times_all: list[Any] = [None] * world
            dist.all_gather_object(roll_times_all, float(local_rollout_sec))
            roll_times_f = [float(t) for t in roll_times_all]
            rollout_max_sec = max(roll_times_f)
            rollout_mean_sec = statistics.fmean(roll_times_f)
        else:
            rollout_max_sec = float(local_rollout_sec)
            rollout_mean_sec = float(local_rollout_sec)
        rank_rollout_skew = rollout_max_sec / max(1e-6, rollout_mean_sec)
        rollout_amort_sec = rollout_max_sec / max(1, cur_wave_updates)

        # 2. Advantage computation, cross-rank LPT balancing, and static-shape batched `old_log_probs`
        t_old0 = time.time()
        wave_active_groups: list[list[dict[str, Any]]] = [[] for _ in range(cur_wave_updates)]
        wave_raw_rewards: list[list[float]] = [[] for _ in range(cur_wave_updates)]
        wave_trunc_counts = [0] * cur_wave_updates
        wave_total_rollouts = [0] * cur_wave_updates
        wave_gen_tok_sums = [0] * cur_wave_updates
        wave_local_prompt_cnts = [0] * cur_wave_updates
        wave_local_active_group_cnts = [0] * cur_wave_updates
        wave_raw_img_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        wave_eval_vis_cache: dict[str, torch.Tensor] = {}

        for sub_idx in range(cur_wave_updates):
            local_active: list[dict[str, Any]] = []
            wave_local_prompt_cnts[sub_idx] = len(sub_prompts[sub_idx])
            for item_idx in range(len(sub_prompts[sub_idx])):
                pit, cvis, rollouts, live_vis = roll_map[(sub_idx, item_idx)]
                eff_bonus = resolve_prompt_efficiency_bonus(
                    pit,
                    efficiency_bonus=args.efficiency_bonus,
                    no_deep_efficiency_bonus=bool(getattr(args, "no_deep_efficiency_bonus", False)),
                )
                advs, is_active = compute_cispo_group_advantages(rollouts, efficiency_max_bonus=eff_bonus)
                pit_has_vis = bool(pit.get("image_paths"))
                if pit_has_vis:
                    n_img_toks_p = sum(1 for tid in pit["prompt_input_ids"] if int(tid) == int(cfg.image_token_id))
                    wave_rollout_flops[sub_idx] += float(n_img_toks_p) * vit_fwd_100
                for r in rollouts:
                    l_r = min(int(wave_req_seq if flat_refs else args.max_seq_len), len(r["input_ids"]))
                    wave_rollout_flops[sub_idx] += float(l_r) * float(inkling2_model_flops(cfg, l_r, backward=False))
                    wave_total_rollouts[sub_idx] += 1
                    wave_raw_rewards[sub_idx].append(float(r.get("reward", r["score"])))
                    wave_gen_tok_sums[sub_idx] += r["gen_tokens"]
                    if r["truncated"]:
                        wave_trunc_counts[sub_idx] += 1
                if not is_active:
                    continue

                wave_local_active_group_cnts[sub_idx] += 1
                vis_for_fwd = cvis if cvis is not None else live_vis
                if vis_for_fwd is not None and pit.get("example_id"):
                    wave_eval_vis_cache[str(pit["example_id"])] = vis_for_fwd.cpu()
                est_tokens = sum(_cispo_seq_bucket_len(len(r["input_ids"])) for r in rollouts)
                local_active.append(
                    {
                        "orig_rank": int(rank),
                        "orig_item_idx": int(item_idx),
                        "prompt": pit,
                        "rollouts": rollouts,
                        "advantages": advs,
                        "est_tokens": int(est_tokens),
                        "cached_vis": (cvis.cpu() if (args.freeze_vision_tower and cvis is not None) else None),
                    }
                )

            wave_active_groups[sub_idx] = _lpt_balance_active_groups_across_ranks(
                local_active, rank=rank, world=world
            )
        roll_map.clear()

        wave_train_batches: list[list[dict[str, Any]]] = [[] for _ in range(cur_wave_updates)]
        wave_old_lp_flops = [0.0] * cur_wave_updates
        model.eval()
        with torch.no_grad():
            for sub_idx in range(cur_wave_updates):
                active_groups = wave_active_groups[sub_idx]
                batches = pack_cispo_rollout_batches(
                    active_groups,
                    pad_id=cfg.pad_token_id,
                    image_token_id=cfg.image_token_id,
                )
                for mb in batches:
                    h, vit_toks_eval = _run_batched_forward_hidden(
                        model,
                        mb,
                        rlvr_dir=rlvr_dir,
                        device=device,
                        dtype=dtype,
                        freeze_vision_tower=True,
                        raw_image_cache=wave_raw_img_cache,
                        vis_embed_cache=wave_eval_vis_cache,
                    )
                    ids_t = mb["input_ids"].to(device=device)
                    msk_t = mb["response_mask"].to(device=device)
                    old_lp = chunked_token_log_probs(
                        model.lm_head,
                        h,
                        ids_t,
                        msk_t,
                        unpadded_vocab_size=cfg.unpadded_vocab_size,
                        chunk_size=args.lm_head_chunk_size,
                        logit_softcap=float(cfg.final_logit_softcapping),
                    )
                    mb["old_log_probs"] = old_lp.detach().cpu() if cur_wave_updates > 1 else old_lp.detach()
                    for l_real in mb["real_lens"]:
                        wave_old_lp_flops[sub_idx] += float(l_real) * float(inkling2_model_flops(cfg, l_real, backward=False))
                    if vit_toks_eval > 0:
                        wave_old_lp_flops[sub_idx] += float(vit_toks_eval) * vit_fwd_100
                wave_train_batches[sub_idx] = batches

        wave_eval_vis_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        local_old_lp_sec = time.time() - t_old0
        if world > 1 and dist.is_initialized():
            old_t = torch.tensor([float(local_old_lp_sec)], device=device, dtype=torch.float64)
            dist.all_reduce(old_t, op=dist.ReduceOp.MAX)
            old_lp_max_sec = float(old_t.item())
        else:
            old_lp_max_sec = float(local_old_lp_sec)
        old_lp_amort_sec = old_lp_max_sec / max(1, cur_wave_updates)

        # 3. Sequential CISPO mini-batch updates (`cur_wave_updates` steps) using static `(B, S)` batched shapes
        for sub_idx in range(cur_wave_updates):
            upd = upd_base + sub_idx
            train_batches = wave_train_batches[sub_idx]
            local_active_tokens = sum(int(mb["n_tokens"]) for mb in train_batches)
            stats_vec = torch.tensor(
                [
                    float(local_active_tokens),
                    float(sum(wave_raw_rewards[sub_idx])),
                    float(wave_total_rollouts[sub_idx]),
                    float(wave_trunc_counts[sub_idx]),
                    float(wave_gen_tok_sums[sub_idx]),
                    float(wave_local_active_group_cnts[sub_idx]),
                    float(wave_local_prompt_cnts[sub_idx]),
                    float(wave_rollout_flops[sub_idx]),
                    float(wave_old_lp_flops[sub_idx]),
                ],
                device=device,
                dtype=torch.float64,
            )
            if world > 1 and dist.is_initialized():
                dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
            global_active_tokens = float(stats_vec[0].item())

            done_upd = upd + 1
            if global_active_tokens < 1.0:
                if rank == 0:
                    print(f"CISPO upd={done_upd}: all groups flat, skipping step.", flush=True)
                if args.save_every > 0 and (done_upd % args.save_every == 0 or done_upd == args.total_updates):
                    save_posttrain_checkpoint(
                        model,
                        optimizer,
                        out_dir / f"upd_{done_upd:04d}",
                        parent_dir=Path(args.checkpoint),
                        step=done_upd,
                        extra_state={"update": done_upd, "skipped": True},
                        save_optimizer=not args.skip_optimizer_save,
                    )
                continue

            model.train()
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_train0 = time.time()
            pg_loss_tok_acc = 0.0
            clipfrac_tok_acc = 0.0
            kl_tok_acc = 0.0
            mb_count = 0
            local_real_train_toks = 0
            local_padded_train_toks = 0
            local_train_useful_flops = 0.0
            local_train_padded_flops = 0.0

            for mb in train_batches:
                n_tok = int(mb["n_tokens"])
                if n_tok <= 0:
                    continue
                b_mb = int(mb["batch_size"])
                s_mb = int(mb["seq_len"])
                ids_t = mb["input_ids"].to(device=device)
                msk_full = mb["response_mask"].to(device=device)
                msk_shift = msk_full[:, 1:]
                adv_2d = mb["row_advantages"].to(device=device).unsqueeze(1).expand(-1, s_mb - 1)
                old_lp = mb["old_log_probs"].to(device=device)

                h, vit_toks_train = _run_batched_forward_hidden(
                    model,
                    mb,
                    rlvr_dir=rlvr_dir,
                    device=device,
                    dtype=dtype,
                    freeze_vision_tower=bool(args.freeze_vision_tower),
                    raw_image_cache=wave_raw_img_cache,
                    vis_embed_cache=None,
                )
                new_lp = chunked_token_log_probs(
                    model.lm_head,
                    h,
                    ids_t,
                    msk_full,
                    unpadded_vocab_size=cfg.unpadded_vocab_size,
                    chunk_size=args.lm_head_chunk_size,
                    logit_softcap=float(cfg.final_logit_softcapping),
                )
                pg_loss, pg_metrics = compute_policy_loss_cispo(
                    old_log_prob=old_lp,
                    log_prob=new_lp,
                    advantages=adv_2d,
                    response_mask=msk_shift,
                    loss_agg_mode="token-mean",
                    config=actor_cfg,
                )
                scaled_loss = pg_loss * (float(n_tok) * float(world) / global_active_tokens)
                scaled_loss.backward()

                pg_loss_tok_acc += float(pg_loss.detach().item()) * float(n_tok)
                clipfrac_tok_acc += float(pg_metrics.get("actor/pg_clipfrac", 0.0)) * float(n_tok)
                kl_tok_acc += float(pg_metrics.get("actor/ppo_kl", 0.0)) * float(n_tok)
                mb_count += 1
                local_real_train_toks += sum(mb["real_lens"])
                local_padded_train_toks += b_mb * s_mb
                for l_real in mb["real_lens"]:
                    local_train_useful_flops += float(l_real) * float(inkling2_model_flops(cfg, l_real, backward=True))
                if vit_toks_train > 0 and not args.freeze_vision_tower:
                    local_train_useful_flops += float(vit_toks_train) * vit_bwd_100
                    local_train_padded_flops += float(vit_toks_train) * vit_bwd_100
                local_train_padded_flops += float(b_mb * s_mb) * float(inkling2_model_flops(cfg, s_mb, backward=True))
                mb.pop("old_log_probs", None)

            t_opt0 = time.time()
            sync_dp_gradients_to_owners(optimizer)
            grad_norm = float(optimizer.step(lr=args.lr).item())
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_train_end = time.time()
            train_sec = max(1e-6, t_train_end - t_train0)
            optim_sec = max(0.0, t_train_end - t_opt0)

            train_stats = torch.tensor(
                [
                    pg_loss_tok_acc,
                    clipfrac_tok_acc,
                    kl_tok_acc,
                    float(mb_count),
                    float(local_real_train_toks),
                    float(local_padded_train_toks),
                    local_train_useful_flops,
                    local_train_padded_flops,
                ],
                device=device,
                dtype=torch.float64,
            )
            if world > 1 and dist.is_initialized():
                dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)

            peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
            update_sec = rollout_amort_sec + old_lp_amort_sec + train_sec
            global_gen_toks = float(stats_vec[4].item())
            global_rollout_flops = float(stats_vec[7].item())
            global_old_lp_flops = float(stats_vec[8].item())
            global_real_train_toks = float(train_stats[4].item())
            global_padded_train_toks = float(train_stats[5].item())
            global_train_useful_flops = float(train_stats[6].item())
            global_train_padded_flops = float(train_stats[7].item())
            peak_denom_train = max(1e-9, train_sec * float(world) * B300_BF16_PEAK)
            peak_denom_all = max(1e-9, update_sec * float(world) * B300_BF16_PEAK)

            rec = {
                "update": done_upd,
                "mean_reward": round(float(stats_vec[1].item()) / max(1.0, float(stats_vec[2].item())), 4),
                "active_group_frac": round(float(stats_vec[5].item()) / max(1.0, float(stats_vec[6].item())), 4),
                "truncation_rate": round(float(stats_vec[3].item()) / max(1.0, float(stats_vec[2].item())), 4),
                "mean_gen_tokens": round(global_gen_toks / max(1.0, float(stats_vec[2].item())), 1),
                "pg_loss": round(float(train_stats[0].item()) / max(1.0, global_active_tokens), 6),
                "pg_clipfrac": round(float(train_stats[1].item()) / max(1.0, global_active_tokens), 5),
                "ppo_kl": round(float(train_stats[2].item()) / max(1.0, global_active_tokens), 6),
                "grad_norm": round(grad_norm, 4),
                "peak_hbm_gib": round(peak_gib, 2),
                "update_sec": round(update_sec, 2),
                "rollout_sec": round(rollout_amort_sec, 2),
                "old_lp_sec": round(old_lp_amort_sec, 2),
                "train_sec": round(train_sec, 2),
                "optim_sec": round(optim_sec, 2),
                "rank_rollout_skew": round(rank_rollout_skew, 3),
                "decode_tok_s": round(global_gen_toks / max(1e-6, rollout_amort_sec), 1),
                "train_real_tok_s": round(global_real_train_toks / train_sec, 1),
                "train_padded_tok_s": round(global_padded_train_toks / train_sec, 1),
                "train_mfu_pct": round(100.0 * global_train_useful_flops / peak_denom_train, 2),
                "train_padded_mfu_pct": round(100.0 * global_train_padded_flops / peak_denom_train, 2),
                "overall_mfu_pct": round(
                    100.0 * (global_rollout_flops + global_old_lp_flops + global_train_useful_flops) / peak_denom_all, 2
                ),
                "microbatches": int(round(float(train_stats[3].item()))),
            }
            if rank == 0:
                metrics_log.append(rec)
                print("CISPO", json.dumps(rec), flush=True)

            if args.save_every > 0 and (done_upd % args.save_every == 0 or done_upd == args.total_updates):
                save_posttrain_checkpoint(
                    model,
                    optimizer,
                    out_dir / f"upd_{done_upd:04d}",
                    parent_dir=Path(args.checkpoint),
                    step=done_upd,
                    extra_state=rec,
                    save_optimizer=not args.skip_optimizer_save,
                )

        wave_raw_img_cache.clear()
        wave_train_batches.clear()
        wave_active_groups.clear()
        upd_base += cur_wave_updates

    if rank == 0:
        (out_dir / "cispo_metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n", encoding="utf-8")


def run_qualify_mode(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    out_dir = Path(args.out_dir)
    sft_dir = Path(args.sft_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    # Gate 1: Full 26.4B construction & weight load audit
    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=True, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=True)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_res = load_inkling2_checkpoint(model, args.checkpoint)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    if args.freeze_structural_loops:
        freeze_structural_routing_and_loops(model)
    model.to(device)

    nonfinite = sum(1 for _, p in model.named_parameters() if not torch.isfinite(p).all())
    report: dict[str, Any] = {
        "world_size": world,
        "checkpoint": args.checkpoint,
        "load_audit": load_res,
        "nonfinite_params": nonfinite,
    }

    # Gate 2 & 3 on Rank 0: HF transformers-5.25.1 forward + prompt-boundary parity, and B=16 ragged decode parity
    if rank == 0:
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=False)
        from archlab.data.inkling_posttrain_data import build_generation_prompt
        from archlab.evaluation.inkling_verifiers import RUN_PYTHON_TOOL_SPEC

        model.eval()
        prompt_text = build_generation_prompt(tokenizer, [{"role": "user", "content": "Compute 19 * 23 inside \\boxed{}."}])
        prompt_ids_t = torch.tensor([prompt_text["input_ids"]], dtype=torch.long, device=device)
        with torch.no_grad():
            h_p = model.forward_hidden(prompt_ids_t)
            l_p = model.lm_head(h_p[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size].float()
            next_id = int(torch.argmax(l_p[0, -1, :]).item())
        report["prompt_boundary_check"] = {
            "last_prompt_token_id": int(prompt_text["input_ids"][-1]),
            "last_prompt_token_str": tokenizer.decode([prompt_text["input_ids"][-1]], skip_special_tokens=False),
            "predicted_first_token_id": next_id,
            "predicted_first_token_str": tokenizer.decode([next_id], skip_special_tokens=False),
            "starts_message_model": next_id == 200001,
        }

        # HF Wheelhouse numerical parity via clean subprocess (avoids sys.modules contamination with huggingface_hub/tokenizers)
        if args.hf_wheel_dir and Path(args.hf_wheel_dir).is_dir():
            import subprocess
            import tempfile
            from PIL import ImageDraw

            img = Image.new("RGBA", (160, 120), (240, 245, 250, 200))
            ImageDraw.Draw(img).rectangle([20, 20, 100, 90], fill=(20, 80, 200, 255))
            pv_nat, grid_nat = preprocess_inkling2_images([img], cell_size=40, pad_mode="inkling2")
            n_vis_nat = int(grid_nat[0].prod().item())
            p_mm = build_generation_prompt(
                tokenizer,
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the shape."}]}],
                image_token_counts=[n_vis_nat],
            )
            p_tool = build_generation_prompt(
                tokenizer,
                [{"role": "user", "content": "Sum primes under 100 using run_python."}],
                tools=[RUN_PYTHON_TOOL_SPEC],
            )
            cases = [
                ("math", prompt_ids_t, None, None, False),
                ("tool", torch.tensor([p_tool["input_ids"]], dtype=torch.long, device=device), None, None, False),
                (
                    "multimodal",
                    torch.tensor([p_mm["input_ids"]], dtype=torch.long, device=device),
                    pv_nat.to(device=device, dtype=torch.bfloat16),
                    grid_nat.to(device=device),
                    True,
                ),
            ]
            with tempfile.TemporaryDirectory(prefix="ink2_hf_ref_") as tmpd:
                tmp_path = Path(tmpd)
                img_path = tmp_path / "test_img.png"
                img.save(img_path, format="PNG")
                inputs_payload = {
                    cname: {"input_ids": c_ids.cpu(), "use_img": uimg, "n_vis_nat": n_vis_nat}
                    for cname, c_ids, _, _, uimg in cases
                }
                torch.save(inputs_payload, tmp_path / "inputs.pt")
                ref_script = f"""
import importlib, torch
from PIL import Image
import transformers
assert transformers.__version__.startswith("5.25"), transformers.__version__
ckpt = {args.checkpoint!r}
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
hf_proc = transformers.AutoProcessor.from_pretrained(ckpt, trust_remote_code=False)
hf_model = transformers.AutoModelForImageTextToText.from_pretrained(ckpt, torch_dtype=torch.bfloat16, trust_remote_code=False).to(dev).eval()
img = Image.open({str(img_path)!r})
payload = torch.load({str(tmp_path / "inputs.pt")!r}, weights_only=False)
out = {{}}
with torch.no_grad():
    for cname, d in payload.items():
        ids = d["input_ids"].to(dev)
        if d["use_img"]:
            hf_in = hf_proc.image_processor(images=[img], return_tensors="pt")
            assert int(hf_in["image_grid_thw"][0].prod().item()) == int(d["n_vis_nat"])
            res = hf_model(input_ids=ids, pixel_values=hf_in["pixel_values"].to(dev, dtype=torch.bfloat16), image_grid_thw=hf_in["image_grid_thw"].to(dev))
        else:
            res = hf_model(input_ids=ids)
        out[cname] = res.logits[:, -1:, : {cfg.unpadded_vocab_size}].float().cpu()
torch.save(out, {str(tmp_path / "hf_logits.pt")!r})
"""
                sub_env = dict(os.environ)
                sub_env["PYTHONPATH"] = str(args.hf_wheel_dir)
                sub_env["OMP_NUM_THREADS"] = "16"
                sub_res = subprocess.run(
                    [sys.executable, "-c", ref_script],
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if sub_res.returncode != 0:
                    report["hf_parity_error"] = (sub_res.stderr or sub_res.stdout)[-1500:]
                else:
                    hf_logits_map = torch.load(tmp_path / "hf_logits.pt", map_location="cpu", weights_only=False)
                    parity_cases = {}
                    for cname, c_ids, c_pv, c_grid, _ in cases:
                        with torch.no_grad():
                            nh = model.forward_hidden(c_ids, pixel_values=c_pv, image_grid_thw=c_grid)
                            n_logits = model.lm_head(nh[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size].float().cpu()
                        h_logits = hf_logits_map[cname]
                        cos = float(F.cosine_similarity(n_logits.reshape(-1), h_logits.reshape(-1), dim=0).item())
                        top1_match = int(torch.argmax(n_logits, dim=-1).item()) == int(torch.argmax(h_logits, dim=-1).item())
                        top5_n = set(torch.topk(n_logits[0, -1], 5).indices.tolist())
                        top5_h = set(torch.topk(h_logits[0, -1], 5).indices.tolist())
                        parity_cases[cname] = {
                            "cosine": round(cos, 6),
                            "top1_match": top1_match,
                            "top5_overlap": len(top5_n & top5_h) / 5.0,
                        }
                    report["hf_parity"] = parity_cases

        # Gate 3: Ragged B=16 Inkling2DecodeEngine parity + node throughput check
        sched = DecodeScheduleConfig(max_seq_len=512)
        se = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
        be = Inkling2DecodeEngine(model, batch_size=16, schedule=sched)
        ref_seqs = []
        gen_toks_b = [[] for _ in range(16)]
        t_dec0 = time.time()
        with torch.no_grad():
            for slot in range(16):
                p_list = list(prompt_text["input_ids"]) + [100 + slot] * (slot % 4)
                l0 = se.prefill(torch.tensor([p_list], dtype=torch.long, device=device))
                be.prefill_slots_from_single(se, [slot])
                gen_toks_b[slot].append(int(torch.argmax(l0[0, -1, :]).item()))
                ref_seqs.append(list(p_list))
            nt = torch.tensor([[gen_toks_b[s][-1]] for s in range(16)], dtype=torch.long, device=device)
            for _ in range(15):
                dl = be.decode_step(nt)
                preds = torch.argmax(dl[:, -1, :], dim=-1)
                for s in range(16):
                    tid = int(preds[s].item())
                    gen_toks_b[s].append(tid)
                    nt[s, 0] = tid
            dec_sec = max(1e-6, time.time() - t_dec0)

            matches = 0
            total_pos = 0
            for s in range(4):  # verify first 4 distinct lengths against causal forward
                seq_full = ref_seqs[s] + gen_toks_b[s][:-1]
                rf = model.forward_hidden(torch.tensor([seq_full], dtype=torch.long, device=device))
                rl = model.lm_head(rf[:, len(ref_seqs[s]) - 1 :, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
                ref_greedy = torch.argmax(rl[0], dim=-1).tolist()
                for a, b in zip(gen_toks_b[s], ref_greedy):
                    total_pos += 1
                    if a == b:
                        matches += 1
        report["decode_b16_parity"] = {
            "token_match_rate": round(matches / max(1, total_pos), 4),
            "decode_tok_s_single_rank": round((16 * 16) / dec_sec, 1),
        }

    if dist.is_initialized():
        dist.barrier()

    # Gate 4: 4-GPU ZeRO-1 + in_place_grad_cast peak HBM and step 2->3 checkpoint resume parity
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    opt = MasterAdamW(
        model,
        lr=1.2e-5,
        weight_decay=0.01,
        vit_lr_mult=0.25,
        betas=(0.9, 0.95),
        eps=1e-6,
        grad_clip=1.0,
        zero1=(world > 1),
        in_place_grad_cast=True,
    )
    train_rows = [json.loads(ln) for ln in (sft_dir / "train.jsonl").open(encoding="utf-8")][:32]
    q_batches = pack_sft_examples(train_rows, dataset_root=sft_dir, max_seq_len=4096, pad_id=cfg.pad_token_id, dtype=dtype, shuffle_seed=None)

    def _run_one_step(b_idx: int) -> float:
        mb = q_batches[(b_idx * world + rank) % len(q_batches)]
        inp = mb["input_ids"].to(device)
        msk = mb["loss_mask"].to(device)
        pos = mb["position_ids"].to(device)
        did = mb["doc_id"].to(device)
        pv = mb["pixel_values"].to(device) if mb["pixel_values"] is not None else None
        grid = mb["image_grid_thw"].to(device) if mb["image_grid_thw"] is not None else None
        h = model.forward_hidden(inp, pixel_values=pv, image_grid_thw=grid, position_ids=pos, doc_id=did)
        ce_sum, n_tok = chunked_lm_cross_entropy(
            model.lm_head,
            h,
            inp,
            msk,
            unpadded_vocab_size=cfg.unpadded_vocab_size,
            logit_softcap=float(cfg.final_logit_softcapping),
        )
        tt = torch.tensor([float(n_tok)], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(tt, op=dist.ReduceOp.SUM)
        gtoks = max(1.0, float(tt.item()))
        (ce_sum * (float(world) / gtoks)).backward()
        sync_dp_gradients_to_owners(opt)
        opt.step(lr=1.2e-5)
        lt = torch.tensor([float(ce_sum.detach().item())], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(lt, op=dist.ReduceOp.SUM)
        return float(lt.item()) / gtoks

    _ = _run_one_step(0)
    _ = _run_one_step(1)
    q_ckpt = out_dir / "_qual_tmp_ckpt"
    save_posttrain_checkpoint(model, opt, q_ckpt, parent_dir=Path(args.checkpoint), step=2)
    loss_step3_direct = _run_one_step(2)

    # Reload into step 2 state cleanly and verify step 3 loss diff
    load_inkling2_checkpoint(model, q_ckpt)
    load_posttrain_optimizer_state(opt, q_ckpt)
    loss_step3_resumed = _run_one_step(2)
    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
    max_hbm_t = torch.tensor([peak_gib], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(max_hbm_t, op=dist.ReduceOp.MAX)
    if rank == 0 and q_ckpt.exists():
        shutil.rmtree(q_ckpt, ignore_errors=True)
    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        report["zero1_training_audit"] = {
            "peak_hbm_gib": round(float(max_hbm_t.item()), 2),
            "step3_loss_direct": round(loss_step3_direct, 6),
            "step3_loss_resumed": round(loss_step3_resumed, 6),
            "resume_loss_abs_diff": round(abs(loss_step3_direct - loss_step3_resumed), 7),
        }
        (out_dir / "qualification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("QUALIFICATION:", json.dumps(report, indent=2), flush=True)


def run_build_onpolicy_mm_sft_mode(args: argparse.Namespace) -> None:
    """Build an on-policy thinking-prefixed multimodal SFT + self-replay dataset from a trained checkpoint."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    rlvr_dir = Path(args.rlvr_dir)
    sft_dir = Path(args.sft_dir)
    out_dir = Path(args.out_dir)

    if not args.allow_local_out:
        resolved_out = str(out_dir.resolve())
        mounts = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
        oss_mounted = False
        for ln in mounts:
            parts = ln.split()
            if len(parts) >= 3 and parts[1].startswith("/mnt/oss") and "ossfs" in parts[2]:
                mnt = parts[1].rstrip("/")
                if resolved_out == mnt or resolved_out.startswith(mnt + "/"):
                    oss_mounted = True
                    break
        if not oss_mounted:
            raise RuntimeError(f"Refusing to stage on-policy SFT dataset without actual ossfs mount for {out_dir}")

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    eval_doc_path = rlvr_dir / "eval_panels" / "docmatix_eval.jsonl"
    eval_doc = [json.loads(ln) for ln in eval_doc_path.open(encoding="utf-8") if ln.strip()]
    eval_img_set = {Path(p).name for r in eval_doc for p in (r.get("image_paths") or [])}
    eval_msg_set = {json.dumps(r.get("messages"), sort_keys=True) for r in eval_doc}

    rl_candidates = [json.loads(ln) for ln in (rlvr_dir / "rl_train_candidates.jsonl").open(encoding="utf-8") if ln.strip()]
    doc_cands = [
        dict(r, _pool="docmatix_onpolicy_qa")
        for r in rl_candidates
        if r.get("verifier_type") == "docmatix_qa"
        and eval_img_set.isdisjoint({Path(p).name for p in (r.get("image_paths") or [])})
        and json.dumps(r.get("messages"), sort_keys=True) not in eval_msg_set
    ]

    rng = random.Random(args.seed)
    replay_rl_pools: list[dict[str, Any]] = []
    for vtype, cap in (("chart_visual_math", 220), ("math", 130), ("math_tir", 130), ("function_call", 220)):
        pool_items = [dict(r, _pool=f"replay_{vtype}") for r in rl_candidates if r.get("verifier_type") == vtype]
        rng.shuffle(pool_items)
        replay_rl_pools.extend(pool_items[:cap])

    gen_ret_raw = [
        json.loads(ln)
        for ln in (sft_dir / "train.jsonl").open(encoding="utf-8")
        if ln.strip()
    ]
    gen_ret_filtered = [
        r for r in gen_ret_raw if r.get("category") == "general_retention" and 1 in (r.get("loss_mask") or [])
    ]
    rng.shuffle(gen_ret_filtered)
    gen_ret_prompts: list[dict[str, Any]] = []
    for row in gen_ret_filtered[:180]:
        first_sup = row["loss_mask"].index(1)
        gen_ret_prompts.append(
            {
                "example_id": row["example_id"],
                "verifier_type": "self_replay",
                "ground_truth": "",
                "prompt_input_ids": list(row["input_ids"][:first_sup]),
                "image_paths": [],
                "image_grid_thw": [],
                "tools": None,
                "_pool": "replay_general_retention",
            }
        )

    all_candidates = doc_cands + replay_rl_pools + gen_ret_prompts
    shard = sorted([c for i, c in enumerate(all_candidates) if i % world == rank], key=lambda c: len(c["prompt_input_ids"]))

    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=False, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_inkling2_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=False)
    prompts_per_wave = max(1, int(args.rollout_batch_size))
    sched = DecodeScheduleConfig(max_seq_len=args.max_seq_len)
    single_engine = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch_engine = Inkling2DecodeEngine(model, batch_size=prompts_per_wave, schedule=sched)
    max_new = min(int(args.max_new_tokens), 1024)

    tmp_rank_path = out_dir / f"_tmp_rank{rank}.jsonl"
    total_waves = max(1, (len(shard) + prompts_per_wave - 1) // prompts_per_wave)
    with tmp_rank_path.open("w", encoding="utf-8") as tf:
        for w_start in range(0, len(shard), prompts_per_wave):
            t_wave = time.time()
            wave_items = shard[w_start : w_start + prompts_per_wave]
            grouped_rolls, _ = rollout_prompt_groups_batched(
                model,
                single_engine,
                batch_engine,
                tok,
                wave_items,
                rlvr_dir=rlvr_dir,
                group_size=1,
                max_seq_len=args.max_seq_len,
                max_new_tokens=max_new,
                max_tool_turns=args.max_tool_turns,
                temperature=0.0,
                top_p=1.0,
                device=device,
            )
            for item, rolls in zip(wave_items, grouped_rolls, strict=True):
                tf.write(json.dumps({"item": item, "roll": rolls[0]}, ensure_ascii=False) + "\n")
            if rank == 0:
                print(
                    f"[build_onpolicy_mm_sft] wave={w_start // prompts_per_wave + 1}/{total_waves} "
                    f"items={len(wave_items)} sec={time.time() - t_wave:.1f}",
                    flush=True,
                )

    single_engine.close()
    batch_engine.close()
    del batch_engine, single_engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        out_dir_resolved = out_dir.resolve()
        gathered: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for r in range(world):
            rp = out_dir / f"_tmp_rank{r}.jsonl"
            if rp.is_file():
                for ln in rp.open(encoding="utf-8"):
                    if ln.strip():
                        rec = json.loads(ln)
                        gathered.append((rec["item"], rec["roll"]))
                rp.unlink(missing_ok=True)
        gathered.sort(key=lambda pair: (str(pair[0].get("_pool", "")), str(pair[0].get("example_id", ""))))

        def _rel_images(img_paths: Sequence[str]) -> list[str]:
            rels: list[str] = []
            for rel in img_paths:
                resolved = (rlvr_dir / rel).resolve()
                if not resolved.is_file():
                    raise FileNotFoundError(f"Missing RLVR image referenced by on-policy SFT: {resolved}")
                new_rel = os.path.relpath(resolved, out_dir_resolved)
                if not (out_dir_resolved / new_rel).resolve().is_file():
                    raise FileNotFoundError(f"Unresolvable relative image path {new_rel} from {out_dir}")
                rels.append(new_rel)
            return rels

        splice_ok: list[tuple[dict[str, Any], dict[str, Any], list[int], list[int], list[str]]] = []
        doc_stats: dict[str, int] = defaultdict(int)
        by_replay_pool: dict[str, list[tuple[dict[str, Any], dict[str, Any], list[str]]]] = defaultdict(list)

        for pit, roll in gathered:
            pool = str(pit.get("_pool") or "")
            if pool == "docmatix_onpolicy_qa":
                doc_stats["candidates_decoded"] += 1
                if roll.get("truncated") or roll.get("repetition_loop"):
                    doc_stats["dropped_trunc_or_loop"] += 1
                    continue
                tail_ids = [int(x) for x in tok.encode(str(pit["ground_truth"]).strip(), add_special_tokens=False)] + [
                    200010,
                    INKLING_EOS_ID,
                ]
                spliced = splice_onpolicy_docmatix_answer(
                    int(roll["prompt_len"]),
                    roll["input_ids"],
                    tail_ids,
                    max_seq_len=args.max_seq_len,
                )
                if spliced is None:
                    doc_stats["dropped_splice_invalid"] += 1
                    continue
                s_ids, s_mask = spliced
                img_paths = _rel_images(pit.get("image_paths") or [])
                splice_ok.append((pit, roll, s_ids, s_mask, img_paths))
            elif pool.startswith("replay_"):
                r_mask = roll.get("response_mask") or []
                n_resp = int(sum(r_mask))
                inp = roll.get("input_ids") or []
                if roll.get("truncated") or roll.get("repetition_loop") or len(inp) > args.max_seq_len:
                    continue
                if pool == "replay_general_retention":
                    if not inp or int(inp[-1]) != INKLING_EOS_ID or n_resp < 32 or n_resp > 850:
                        continue
                else:
                    if not bool(roll.get("passed")) or n_resp < 1 or n_resp > 850:
                        continue
                img_paths = _rel_images(pit.get("image_paths") or [])
                by_replay_pool[pool].append((pit, roll, img_paths))

        aligned_025 = [c for c in splice_ok if bool(c[1].get("passed")) or float(c[1].get("reward") or 0.0) >= 0.1375 - 1e-6]
        if len(aligned_025) >= 240:
            doc_selected = aligned_025
            align_thresh = 0.1375
        else:
            aligned_018 = [c for c in splice_ok if bool(c[1].get("passed")) or float(c[1].get("reward") or 0.0) >= 0.099 - 1e-6]
            if len(aligned_018) < 150:
                raise RuntimeError(
                    f"build_onpolicy_mm_sft yielded too few factually aligned docmatix examples: "
                    f"f1>=0.25={len(aligned_025)}, f1>=0.18={len(aligned_018)} (<150), splice_ok={len(splice_ok)}"
                )
            doc_selected = aligned_018
            align_thresh = 0.099

        rng_build = random.Random(args.seed)
        rng_build.shuffle(doc_selected)
        doc_rows: list[dict[str, Any]] = []
        for pit, roll, s_ids, s_mask, img_paths in doc_selected:
            doc_rows.append(
                {
                    "example_id": str(pit["example_id"]),
                    "category": "docmatix_onpolicy_qa",
                    "source": "rlvr-v1/docmatix_qa+onpolicy_prefix",
                    "input_ids": s_ids,
                    "loss_mask": s_mask,
                    "seq_len": len(s_ids),
                    "supervised_tokens": int(sum(s_mask)),
                    "image_paths": img_paths,
                    "image_grid_thw": pit.get("image_grid_thw") or [],
                    "cal_reward": float(roll.get("reward") or 0.0),
                }
            )

        n_val_doc = min(32, max(1, len(doc_rows) // 5))
        val_doc = doc_rows[:n_val_doc]
        doc_train_unique = doc_rows[n_val_doc:]

        replay_caps = {
            "replay_chart_visual_math": 80,
            "replay_math": 45,
            "replay_math_tir": 45,
            "replay_function_call": 80,
            "replay_general_retention": 80,
        }
        val_replay: list[dict[str, Any]] = []
        replay_train_rows: list[dict[str, Any]] = []
        replay_pool_counts: dict[str, dict[str, int]] = {}
        for pool_name, cap in replay_caps.items():
            kept = list(by_replay_pool.get(pool_name) or [])
            rng_build.shuffle(kept)
            kept = kept[:cap]
            n_val = min(4, max(0, len(kept) // 5))
            val_items = kept[:n_val]
            train_items = kept[n_val:]
            replay_pool_counts[pool_name] = {
                "decoded_valid": len(by_replay_pool.get(pool_name) or []),
                "kept": len(kept),
                "train": len(train_items),
                "val": len(val_items),
            }
            for split_tag, subset in (("val", val_items), ("train", train_items)):
                for r_idx, (pit, roll, img_paths) in enumerate(subset):
                    ids = [int(x) for x in roll["input_ids"]]
                    raw_mask = [int(x) for x in roll["response_mask"]]
                    use_mask = raw_mask if (r_idx % 4 == 0) else mask_offpolicy_thinking_tokens(ids, raw_mask)
                    rec = {
                        "example_id": str(pit["example_id"]),
                        "category": pool_name,
                        "source": "onpolicy_self_replay",
                        "input_ids": ids,
                        "loss_mask": use_mask,
                        "seq_len": len(ids),
                        "supervised_tokens": int(sum(use_mask)),
                        "image_paths": img_paths,
                        "image_grid_thw": pit.get("image_grid_thw") or [],
                    }
                    if split_tag == "val":
                        val_replay.append(rec)
                    else:
                        replay_train_rows.append(rec)

        total_replay_kept = len(replay_train_rows) + len(val_replay)
        if total_replay_kept < 150:
            raise RuntimeError(f"build_onpolicy_mm_sft yielded too few verified self-replay examples: {total_replay_kept} (<150)")

        replay_sup_toks = sum(int(r["supervised_tokens"]) for r in replay_train_rows)
        doc_unique_toks = sum(int(r["supervised_tokens"]) for r in doc_train_unique)
        best_rep = 1
        best_diff = float("inf")
        for rep in (1, 2, 3, 4):
            doc_tok = rep * doc_unique_toks
            share = doc_tok / max(1, doc_tok + replay_sup_toks)
            diff = abs(share - 0.44)
            if diff < best_diff:
                best_diff = diff
                best_rep = rep

        doc_repeated_rows: list[dict[str, Any]] = []
        for rep_idx in range(best_rep):
            for r in doc_train_unique:
                dup = dict(r)
                if rep_idx > 0:
                    dup["example_id"] = f"{r['example_id']}_rep{rep_idx}"
                doc_repeated_rows.append(dup)

        train_rows = replay_train_rows + doc_repeated_rows
        rng_build.shuffle(train_rows)
        val_rows = val_doc + val_replay

        with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
            for r in train_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
            for r in val_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        doc_total_sup = best_rep * doc_unique_toks
        manifest = {
            "source_checkpoint": str(args.checkpoint),
            "rlvr_dir": str(rlvr_dir),
            "sft_dir": str(sft_dir),
            "seed": int(args.seed),
            "alignment_reward_threshold": align_thresh,
            "docmatix_stats": {
                **dict(doc_stats),
                "splice_ok": len(splice_ok),
                "aligned_f1_025": len(aligned_025),
                "selected_unique": len(doc_rows),
                "train_unique": len(doc_train_unique),
                "val": len(val_doc),
                "doc_repeat": best_rep,
                "train_repeated": len(doc_repeated_rows),
                "unique_sup_tokens": doc_unique_toks,
                "repeated_sup_tokens": doc_total_sup,
            },
            "replay_pools": replay_pool_counts,
            "replay_train_count": len(replay_train_rows),
            "replay_val_count": len(val_replay),
            "replay_sup_tokens": replay_sup_toks,
            "total_train_rows": len(train_rows),
            "total_val_rows": len(val_rows),
            "doc_sup_token_share": round(doc_total_sup / max(1, doc_total_sup + replay_sup_toks), 4),
        }
        (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print("ONPOLICY_MM_SFT_MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    if world > 1 and dist.is_initialized():
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini SFT & CISPO Post-Trainer")
    parser.add_argument("--mode", choices=("qualify", "sft", "calibrate_rl", "cispo", "build_onpolicy_mm_sft"), required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--sft-dir", type=str, default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--rlvr-dir", type=str, default=str(DEFAULT_RLVR_DIR))
    parser.add_argument("--active-prompts", type=str, default=None)
    parser.add_argument("--candidates-file", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--hf-wheel-dir", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--concise-max-new-tokens", type=int, default=0)
    parser.add_argument("--deep-max-new-tokens", type=int, default=0)
    parser.add_argument("--max-tool-turns", type=int, default=3)
    parser.add_argument("--tool-turn-max-new-tokens", type=int, default=512)
    parser.add_argument("--workplace-max-tool-turns", type=int, default=5)
    parser.add_argument("--workplace-turn-max-new-tokens", type=int, default=1024)
    parser.add_argument("--docmatix-grader", choices=("v1", "v2"), default="v2")
    parser.add_argument("--efficiency-bonus", type=float, default=0.0)
    parser.add_argument("--no-deep-efficiency-bonus", action="store_true")
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--vit-lr-mult", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lm-head-chunk-size", type=int, default=4096)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--total-steps", type=int, default=320)
    parser.add_argument("--global-batch-sequences", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=160)
    parser.add_argument("--save-every", type=int, default=160)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument("--prompts-per-update", type=int, default=32)
    parser.add_argument("--total-updates", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--clip-ratio-low", type=float, default=0.2)
    parser.add_argument("--clip-ratio-high", type=float, default=0.28)
    parser.add_argument("--freeze-vision-tower", action="store_true")
    parser.add_argument("--freeze-structural-loops", action="store_true")
    parser.add_argument("--freeze-text-backbone", action="store_true")
    parser.add_argument("--sft-mask-thinking", action="store_true")
    parser.add_argument("--sft-categories", type=str, default=None)
    parser.add_argument("--skip-optimizer-save", action="store_true")
    parser.add_argument("--allow-local-out", action="store_true")
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world > 1 and not dist.is_initialized():
        if torch.cuda.is_available():
            dist.init_process_group(
                backend="nccl",
                device_id=torch.device(f"cuda:{local_rank}"),
                timeout=datetime.timedelta(minutes=300),
            )
        else:
            dist.init_process_group(backend="gloo", timeout=datetime.timedelta(minutes=300))

    if args.mode == "sft":
        run_sft_mode(args)
    elif args.mode == "calibrate_rl":
        run_calibrate_rl_mode(args)
    elif args.mode == "cispo":
        run_cispo_mode(args)
    elif args.mode == "qualify":
        run_qualify_mode(args)
    elif args.mode == "build_onpolicy_mm_sft":
        run_build_onpolicy_mm_sft_mode(args)
    if world > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
