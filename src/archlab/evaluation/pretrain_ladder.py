"""Fast distributed Intelligence Ladder for pretraining checkpoints (text MC, math, val PPL, multimodal)."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import time
from datetime import timedelta
from pathlib import Path

import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F

from archlab.architectures.inkling2 import load_inkling2, load_inkling2_mm
from archlab.architectures.inkling2_vision import preprocess_inkling2_images
from archlab.architectures.tilelang_quant import apply_student_quantization, step_weight_cache
from archlab.data.megatron_mix import MegatronMixWindows
from archlab.data.windows import compute_doc_ids

EOS_ID = 248044
IMAGE_PAD_ID = 248056

GSM8K_4SHOT_PREFIX = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates and her sister had 42. In total 32 + 42 = 74. "
    "After eating 35, 74 - 35 = 39. #### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "Answer: Jason had 20 lollipops and now has 12 lollipops. So he gave Denny 20 - 12 = 8. #### 8\n\n"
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


def resolve_checkpoint_file(ckpt: str | Path, rank: int) -> Path:
    p = Path(ckpt)
    if p.is_file():
        return p
    if (p / "latest.json").is_file():
        step_dir = Path(json.loads((p / "latest.json").read_text(encoding="utf-8"))["step_dir"])
        p = step_dir
    cand_rank = p / f"state_rank{rank}.pt"
    if cand_rank.is_file():
        return cand_rank
    cand0 = p / "state_rank0.pt"
    if cand0.is_file():
        return cand0
    pts = sorted(p.glob("*.pt"))
    if pts:
        return pts[0]
    raise FileNotFoundError(f"No checkpoint state file found under {ckpt}")


def _forward_lm_logits_selected(model, h_or_x, *, indices_2d=None):
    logits = model._softcapped_logits(h_or_x)
    return logits


@torch.no_grad()
def eval_text_mc(
    model,
    tokenizer,
    items: list[tuple[str, list[str], int]],
    *,
    device: torch.device,
    rank: int,
    world: int,
    batch_seqs: int = 32,
    eos_id: int = EOS_ID,
) -> dict[str, float]:
    """Batched causal log-likelihood evaluation for multiple-choice benchmarks."""
    local_items = items[rank::world]
    seq_records: list[tuple[int, int, list[int], int, int]] = []
    # Keep track of per-item choice stats on this rank: (nll_sum, char_len)
    item_scores: list[dict[int, tuple[float, int]]] = [{} for _ in range(len(local_items))]
    for local_i, (prompt, choices, _gold) in enumerate(local_items):
        p_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        if not p_ids:
            p_ids = [eos_id]
        for c_i, ch in enumerate(choices):
            c_ids = list(tokenizer.encode(ch, add_special_tokens=False))
            if not c_ids:
                c_ids = [eos_id]
            full = p_ids + c_ids
            # Cap length from the left if exceptionally long while retaining full choice
            if len(full) > 1024:
                drop = len(full) - 1024
                if drop < len(p_ids) - 1:
                    full = full[drop:]
                    p_len = len(p_ids) - drop
                else:
                    full = full[-1024:]
                    p_len = max(1, 1024 - len(c_ids))
            else:
                p_len = len(p_ids)
            seq_records.append((local_i, c_i, full, p_len, max(1, len(ch.strip()))))

    for start in range(0, len(seq_records), batch_seqs):
        chunk = seq_records[start : start + batch_seqs]
        max_len = max(len(r[2]) for r in chunk)
        # Round up to multiple of 64 when using CUDA TileLang kernels
        if device.type == "cuda":
            max_len = max(64, ((max_len + 63) // 64) * 64)
        bs = len(chunk)
        x = torch.full((bs, max_len), eos_id, device=device, dtype=torch.long)
        pos_mask = torch.zeros((bs, max_len - 1), device=device, dtype=torch.bool)
        row_meta: list[tuple[int, int, int, int, int]] = []
        for bi, (local_i, c_i, full, p_len, ch_len) in enumerate(chunk):
            L = len(full)
            x[bi, :L] = torch.tensor(full, device=device, dtype=torch.long)
            # Predict positions [p_len .. L-1] from inputs [p_len-1 .. L-2]
            t_start = max(0, p_len - 1)
            t_end = L - 1
            pos_mask[bi, t_start:t_end] = True
            row_meta.append((local_i, c_i, t_end - t_start, ch_len, L))

        if hasattr(model, "forward_hidden"):
            h = model.forward_hidden(x)
        else:
            h = model.model(x).last_hidden_state
        h_sel = h[:, :-1][pos_mask]
        y_sel = x[:, 1:][pos_mask]
        if h_sel.numel() == 0:
            continue
        logits_sel = model._softcapped_logits(h_sel)
        tok_nll = F.cross_entropy(logits_sel, y_sel, reduction="none")
        off = 0
        for local_i, c_i, n_tok, ch_len, _ in row_meta:
            s_val = float(tok_nll[off : off + n_tok].sum().item()) if n_tok > 0 else 0.0
            off += n_tok
            item_scores[local_i][c_i] = (s_val, ch_len)

    correct_norm = 0
    correct_raw = 0
    total = len(local_items)
    for local_i, (_p, choices, gold) in enumerate(local_items):
        scores = item_scores[local_i]
        if len(scores) != len(choices):
            continue
        pred_norm = min(range(len(choices)), key=lambda k: scores[k][0] / max(1, scores[k][1]))
        pred_raw = min(range(len(choices)), key=lambda k: scores[k][0])
        correct_norm += int(pred_norm == int(gold))
        correct_raw += int(pred_raw == int(gold))

    vec = torch.tensor([correct_norm, correct_raw, total], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot = max(1.0, float(vec[2].item()))
    return {
        "acc": float(vec[1].item() / tot) if False else float(vec[0].item() / tot),
        "acc_raw": float(vec[1].item() / tot),
        "n": int(vec[2].item()),
    }


def _extract_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].strip() if nums else ""


@torch.no_grad()
def eval_gsm8k_greedy(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    *,
    device: torch.device,
    rank: int,
    world: int,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    eos_id: int = EOS_ID,
) -> dict[str, float]:
    local_items = items[rank::world]
    correct = 0
    total = len(local_items)
    stop_tok = tokenizer.encode("\nQuestion:", add_special_tokens=False)[:2]

    for start in range(0, len(local_items), batch_size):
        chunk = local_items[start : start + batch_size]
        prompts = [tokenizer.encode(GSM8K_4SHOT_PREFIX + f"Question: {q}\nAnswer:", add_special_tokens=False) for q, _ in chunk]
        max_p = max(len(p) for p in prompts)
        pad_left = 4  # Ensure >= 4 clean EOS pad slots before doc_id transitions for causal sconv
        ctx_width = pad_left + max_p
        total_w = ctx_width + max_new_tokens
        if device.type == "cuda":
            total_w = ((total_w + 63) // 64) * 64
        bs = len(chunk)
        buf = torch.full((bs, total_w), eos_id, device=device, dtype=torch.long)
        doc_buf = torch.zeros((bs, total_w), device=device, dtype=torch.int32)
        for bi, p in enumerate(prompts):
            st = ctx_width - len(p)
            buf[bi, st:ctx_width] = torch.tensor(p, device=device, dtype=torch.long)
            doc_buf[bi, st:] = 1

        finished = [False] * bs
        gen_toks: list[list[int]] = [[] for _ in range(bs)]
        for step_k in range(max_new_tokens):
            cur_end = ctx_width + step_k
            fwd_len = max(64, ((cur_end + 63) // 64) * 64) if device.type == "cuda" else cur_end
            x_in = buf[:, :fwd_len]
            d_in = doc_buf[:, :fwd_len]
            if hasattr(model, "forward_hidden"):
                h = model.forward_hidden(x_in, doc_id=d_in)
            else:
                h = model.model(x_in, doc_id=d_in).last_hidden_state
            nxt_logits = model._softcapped_logits(h[:, cur_end - 1, :])
            nxt = torch.argmax(nxt_logits, dim=-1)
            if cur_end < total_w:
                buf[:, cur_end] = nxt
                doc_buf[:, cur_end] = 1
            for bi in range(bs):
                if not finished[bi]:
                    tok_i = int(nxt[bi].item())
                    gen_toks[bi].append(tok_i)
                    if tok_i == eos_id or (len(stop_tok) > 0 and gen_toks[bi][-len(stop_tok) :] == stop_tok):
                        finished[bi] = True
            if all(finished):
                break

        for bi, (_q, gold_ans) in enumerate(chunk):
            txt = tokenizer.decode(gen_toks[bi], skip_special_tokens=True)
            pred = _extract_gsm8k_number(txt)
            gold = _extract_gsm8k_number(f"#### {gold_ans}")
            if pred and gold and pred == gold:
                correct += 1

    vec = torch.tensor([correct, total], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot = max(1.0, float(vec[1].item()))
    return {"acc": float(vec[0].item() / tot), "n": int(vec[1].item())}


@torch.no_grad()
def eval_domain_val_ppl(
    model,
    *,
    device: torch.device,
    rank: int,
    world: int,
    sequence: int = 1024,
    windows_per_domain: int = 64,
    batch_size: int = 4,
    data_spec: str = "qwen38-383b",
) -> dict[str, dict[str, float]]:
    mix = MegatronMixWindows(data_spec, "validation", sequence=sequence, seed=0)
    per_rank = max(1, windows_per_domain // world)
    out: dict[str, dict[str, float]] = {}
    ce_vals: list[float] = []
    for dom in mix.domains:
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        idx_start = rank * per_rank
        idx_end = idx_start + per_rank
        for b0 in range(idx_start, idx_end, batch_size):
            b1 = min(idx_end, b0 + batch_size)
            x, y, m = mix.domain_val_batch(dom.name, range(b0, b1), device)
            doc_id = compute_doc_ids(x, eot_token_id=mix.eos_token_id)
            h = model.forward_hidden(x, doc_id=doc_id) if hasattr(model, "forward_hidden") else model.model(x, doc_id=doc_id).last_hidden_state
            logits = model._softcapped_logits(h)
            ce_sum = (F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none") * m.reshape(-1)).sum()
            totals += torch.stack((ce_sum.double(), m.sum().double()))
        if world > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        ce = float((totals[0] / totals[1].clamp_min(1.0)).item())
        out[dom.name] = {"ce": ce, "ppl": float(math.exp(min(20.0, ce))), "tokens": int(totals[1].item())}
        ce_vals.append(ce)
    macro_ce = sum(ce_vals) / max(1, len(ce_vals))
    out["macro_avg"] = {"ce": macro_ce, "ppl": float(math.exp(min(20.0, macro_ce)))}
    return out


@torch.no_grad()
def _eval_multimodal_mc4(
    model,
    tokenizer,
    rows: list[dict],
    make_choices_fn,
    *,
    device: torch.device,
    rank: int,
    world: int,
    img_batch: int = 8,
    max_seq: int = 512,
) -> dict[str, float]:
    local_rows = rows[rank::world]
    if hasattr(model, "vision_tower"):
        v_dtype = next(model.vision_tower.parameters()).dtype
    else:
        return {"acc": 0.0, "n": 0, "gt_nll": 0.0}
    img_pad_id = int(getattr(model, "image_token_id", IMAGE_PAD_ID))
    eos_id = int(getattr(getattr(model, "config", None), "eos_token_id", EOS_ID))

    correct = 0
    total = len(local_rows)
    gt_nll_sum = 0.0
    gt_tok_sum = 0

    for st in range(0, len(local_rows), img_batch):
        chunk = local_rows[st : st + img_batch]
        raw_imgs = [r["image_bytes"][0] for r in chunk]
        px, grid_thw = preprocess_inkling2_images(raw_imgs)
        px = px.to(device=device, dtype=v_dtype)
        vis_feats = model.vision_tower(px, grid_thw)  # (sum_cells, H)
        cells_per_img = [int(g[1] * g[2]) for g in grid_thw.tolist()]
        vis_splits = torch.split(vis_feats, cells_per_img, dim=0)

        # Score all 4 choices for this batch of images using cached vision features
        seqs: list[list[int]] = []
        vis_map: list[tuple[int, int, int, int, int]] = []  # (img_i, vis_pad_start, vis_pad_n, ans_start, seq_len)
        gold_indices: list[int] = []
        choice_char_lens: list[int] = []

        for ii, r in enumerate(chunk):
            ids = list(r["input_ids"])
            first_pad = ids.index(img_pad_id)
            # Find prefix up to prompt ("... <|vision_end|>\n...") by inspecting where loss_mask == 1 starts
            msk = list(r["loss_mask"])
            ans_pos = next((k for k, mv in enumerate(msk) if mv == 1), len(ids))
            prefix_ids = ids[:ans_pos]
            cand_texts, gold_i = make_choices_fn(r)
            gold_indices.append(int(gold_i))
            for ch in cand_texts:
                c_ids = list(tokenizer.encode(ch, add_special_tokens=False)) + [eos_id]
                full = (prefix_ids + c_ids)[:max_seq]
                vis_map.append((ii, first_pad, cells_per_img[ii], len(prefix_ids), len(full)))
                seqs.append(full)
                choice_char_lens.append(max(1, len(ch.strip())))

        n_seq = len(seqs)
        max_L = max(len(s) for s in seqs)
        if device.type == "cuda":
            max_L = max(64, ((max_L + 63) // 64) * 64)
        x_ids = torch.full((n_seq, max_L), eos_id, device=device, dtype=torch.long)
        pos_mask = torch.zeros((n_seq, max_L - 1), device=device, dtype=torch.bool)
        vis_mask = torch.zeros((n_seq, max_L), device=device, dtype=torch.bool)

        for si, (full, (_ii, fp, vn, p_len, L)) in enumerate(zip(seqs, vis_map, strict=True)):
            x_ids[si, :L] = torch.tensor(full, device=device, dtype=torch.long)
            vis_mask[si, fp : fp + vn] = True
            pos_mask[si, max(0, p_len - 1) : L - 1] = True

        emb = model.model.embed_tokens(x_ids)
        # Fill cached visual embeddings directly into emb per sequence
        for si, (ii, fp, vn, _p_len, _L) in enumerate(vis_map):
            emb[si, fp : fp + vn] = vis_splits[ii].to(emb.dtype)
        router_vm = vis_mask if getattr(model, "modality_router_sep", True) else None
        h = model.model(input_ids=None, inputs_embeds=emb, visual_mask=router_vm).last_hidden_state
        h_sel = h[:, :-1][pos_mask]
        y_sel = x_ids[:, 1:][pos_mask]
        logits_sel = model._softcapped_logits(h_sel)
        tok_nll = F.cross_entropy(logits_sel, y_sel, reduction="none")

        off = 0
        seq_nlls: list[float] = []
        seq_ntoks: list[int] = []
        for _si, (_ii, _fp, _vn, p_len, L) in enumerate(vis_map):
            nt = max(0, L - 1 - max(0, p_len - 1))
            seq_nlls.append(float(tok_nll[off : off + nt].sum().item()) if nt > 0 else 0.0)
            seq_ntoks.append(nt)
            off += nt

        # 4 choices per image
        for ii in range(len(chunk)):
            base = ii * 4
            g_idx = gold_indices[ii]
            pred = min(range(4), key=lambda k: seq_nlls[base + k] / choice_char_lens[base + k])
            correct += int(pred == g_idx)
            gt_nll_sum += seq_nlls[base + g_idx]
            gt_tok_sum += seq_ntoks[base + g_idx]

    vec = torch.tensor([correct, total, gt_nll_sum, gt_tok_sum], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot = max(1.0, float(vec[1].item()))
    gt_toks = max(1.0, float(vec[3].item()))
    return {"acc": float(vec[0].item() / tot), "n": int(vec[1].item()), "gt_nll": float(vec[2].item() / gt_toks)}


@torch.no_grad()
def _eval_docmatix_vqa(model, rows: list[dict], *, device: torch.device, rank: int, world: int, batch_size: int = 8) -> dict[str, float]:
    local_rows = rows[rank::world]
    if not hasattr(model, "forward_hidden"):
        return {"nll": 0.0, "tokens": 0}
    eos_id = int(getattr(getattr(model, "config", None), "eos_token_id", EOS_ID))
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for st in range(0, len(local_rows), batch_size):
        chunk = local_rows[st : st + batch_size]
        max_L = max(len(r["input_ids"]) for r in chunk)
        if device.type == "cuda":
            max_L = max(64, ((max_L + 63) // 64) * 64)
        bs = len(chunk)
        x = torch.full((bs, max_L), eos_id, device=device, dtype=torch.long)
        mask = torch.zeros((bs, max_L - 1), device=device, dtype=torch.bool)
        all_imgs: list[bytes] = []
        for bi, r in enumerate(chunk):
            ids = r["input_ids"]
            msk = r["loss_mask"]
            L = len(ids)
            x[bi, :L] = torch.tensor(ids, device=device, dtype=torch.long)
            mask[bi, : L - 1] = torch.tensor(msk[1:L], device=device, dtype=torch.bool)
            all_imgs.extend(r["image_bytes"])
        px, grid = preprocess_inkling2_images(all_imgs)
        px = px.to(device=device, dtype=next(model.vision_tower.parameters()).dtype)
        doc_id = compute_doc_ids(x, eot_token_id=eos_id)
        h = model.forward_hidden(x, pixel_values=px, image_grid_thw=grid, doc_id=doc_id)
        h_sel = h[:, :-1][mask]
        y_sel = x[:, 1:][mask]
        if h_sel.numel() == 0:
            continue
        logits_sel = model._softcapped_logits(h_sel)
        ce_sum = F.cross_entropy(logits_sel, y_sel, reduction="sum")
        totals += torch.stack((ce_sum.double(), torch.tensor(float(y_sel.numel()), device=device, dtype=torch.float64)))
    if world > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return {"nll": float((totals[0] / totals[1].clamp_min(1.0)).item()), "tokens": int(totals[1].item())}


def load_benchmark_suite(full: bool = False) -> dict[str, list]:
    """Load deterministic subsets (or full splits with `full=True`) from configured local dataset caches (`ARCHLAB_EVAL_DATA_ROOT`)."""
    suite: dict[str, list] = {}

    # 1. MMLU (stratified 10 per subject = 570, or all 14,042)
    mmlu_tbl = pq.read_table(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "capability-eval-v1/all/test-00000-of-00001.parquet")).to_pylist()
    if not full:
        by_subj: dict[str, list[dict]] = {}
        for row in mmlu_tbl:
            by_subj.setdefault(str(row["subject"]), []).append(row)
        mmlu_sel = []
        for s in sorted(by_subj):
            mmlu_sel.extend(by_subj[s][:10])
    else:
        mmlu_sel = mmlu_tbl
    suite["mmlu"] = [
        (f"Question: {r['question']}\nAnswer:", [f" {c}" for c in r["choices"]], int(r["answer"]))
        for r in mmlu_sel
    ]

    # 2. ARC-Easy (test = 2,376)
    arc_files = sorted(glob.glob(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "eval-cache/huggingface/datasets/allenai___ai2_arc/ARC-Easy/**/*test*.arrow"), recursive=True))
    if arc_files:
        with open(arc_files[0], "rb") as f:
            arc_rows = ipc.open_stream(f).read_all().to_pylist()
        if not full:
            arc_rows = arc_rows[:500]
        arc_items = []
        for r in arc_rows:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] in labels:
                arc_items.append((f"Question: {r['question']}\nAnswer:", [f" {t}" for t in texts], labels.index(r["answerKey"])))
        suite["arc_easy"] = arc_items

    # 3. HellaSwag (validation = 10,042)
    hs_files = sorted(glob.glob(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "eval-cache/huggingface/datasets/Rowan___hellaswag/**/*validation*.arrow"), recursive=True))
    if hs_files:
        with open(hs_files[0], "rb") as f:
            hs_rows = ipc.open_stream(f).read_all().to_pylist()
        if not full:
            hs_rows = hs_rows[:1000]
        suite["hellaswag"] = [
            (f"{r['activity_label']}: {r['ctx']}", [f" {e}" for e in r["endings"]], int(r["label"]))
            for r in hs_rows
        ]

    # 4. PIQA (validation = 1,838)
    piqa_files = sorted(glob.glob(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "eval-cache/huggingface/datasets/baber___piqa/**/*validation*.arrow"), recursive=True))
    if piqa_files:
        with open(piqa_files[0], "rb") as f:
            piqa_rows = ipc.open_stream(f).read_all().to_pylist()
        if not full:
            piqa_rows = piqa_rows[:500]
        suite["piqa"] = [
            (f"Goal: {r['goal']}\nSolution:", [f" {r['sol1']}", f" {r['sol2']}"], int(r["label"]))
            for r in piqa_rows
        ]

    # 5. WinoGrande (validation = 1,267)
    wg_files = sorted(glob.glob(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "eval-cache/huggingface/datasets/allenai___winogrande/**/*validation*.arrow"), recursive=True))
    if wg_files:
        with open(wg_files[0], "rb") as f:
            wg_rows = ipc.open_stream(f).read_all().to_pylist()
        if not full:
            wg_rows = wg_rows[:500]
        wg_items = []
        for r in wg_rows:
            if "_" in r["sentence"] and r["answer"] in ("1", "2"):
                pre, suf = r["sentence"].split("_", 1)
                c1 = f"{pre}{r['option1']} {suf.lstrip()}"
                c2 = f"{pre}{r['option2']} {suf.lstrip()}"
                wg_items.append(("Complete the sentence coherently:\n", [c1, c2], int(r["answer"]) - 1))
        suite["winogrande"] = wg_items

    # 6. MMLU-Pro (test = 12,032, 10 choices)
    mp_path = Path(os.environ.get("ARCHLAB_HF_EVAL_DIR", "data/hf_eval")) / "mmlu_pro/default"
    if mp_path.is_dir():
        from datasets import load_from_disk

        mp_rows = list(load_from_disk(str(mp_path))["test"])
        if not full:
            # 30 per category (~420 items)
            by_cat: dict[str, list] = {}
            for r in mp_rows:
                by_cat.setdefault(str(r.get("category", "other")), []).append(r)
            mp_sel = []
            for k in sorted(by_cat):
                mp_sel.extend(by_cat[k][:30])
        else:
            mp_sel = mp_rows
        suite["mmlu_pro"] = [
            (f"Question: {r['question']}\nAnswer:", [f" {o}" for o in r["options"]], int(r["answer_index"]))
            for r in mp_sel
        ]

    # 7. C-Eval validation (Chinese/STEM bilingual signal for Qwen3.8 tokenizer)
    ce_root = Path(os.environ.get("ARCHLAB_HF_EVAL_DIR", "data/hf_eval")) / "c_eval"
    if ce_root.is_dir():
        from datasets import load_from_disk

        ce_items = []
        for sub_dir in sorted(ce_root.iterdir()):
            if not sub_dir.is_dir():
                continue
            ds = load_from_disk(str(sub_dir))
            if "val" not in ds:
                continue
            sub_rows = list(ds["val"]) if full else list(ds["val"])[:8]
            for r in sub_rows:
                ans = str(r.get("answer", "")).strip()
                if ans in ("A", "B", "C", "D"):
                    ce_items.append((f"问题：{r['question']}\n答案：", [f"{r[k]}" for k in ("A", "B", "C", "D")], "ABCD".index(ans)))
        if ce_items:
            suite["c_eval"] = ce_items

    # 8. GSM8K
    gsm_rows = pq.read_table(os.path.join(os.environ.get("ARCHLAB_EVAL_DATA_ROOT", "data/eval"), "capability-eval-v1/main/test-00000-of-00001.parquet")).to_pylist()
    if not full:
        gsm_rows = gsm_rows[:200]
    suite["gsm8k"] = [(r["question"], r["answer"].split("####")[-1].strip()) for r in gsm_rows]
    return suite


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="", help="Checkpoint dir or file path (or omit with --init-random)")
    p.add_argument("--init-random", action="store_true", help="Evaluate fresh seed-42 random initialization")
    p.add_argument("--arch", choices=["inkling2", "inkling2_mm"], default="inkling2_mm")
    p.add_argument("--preset", default="mm-r2-q38")
    p.add_argument("--vision-preset", default="vit-base-12l")
    p.add_argument("--variant", default="normal")
    p.add_argument("--attn-scope", default="global")
    p.add_argument("--feature-dim", type=int, default=4)
    p.add_argument("--data", default="qwen38-383b")
    p.add_argument("--precision", choices=["bf16", "mxfp8", "nvfp4-4bit"], default="bf16")
    p.add_argument("--quantize-trunk", choices=["all", "moe_only", "paper_hybrid"], default="paper_hybrid")
    p.add_argument("--fp4-tail-layers", type=int, default=3)
    p.add_argument("--tokenizer", default=os.environ.get("ARCHLAB_TOKENIZER_PATH", ""))
    p.add_argument("--mm-data", default=os.environ.get("ARCHLAB_MM_DATA_DIR", ""))
    p.add_argument("--output", required=True)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--tokens-seen", type=int, default=0)
    p.add_argument("--full", action="store_true", help="Run full benchmark splits instead of fast ladder subsets")
    p.add_argument("--skip-gsm8k", action="store_true")
    p.add_argument("--skip-val-ppl", action="store_true")
    p.add_argument("--val-seq", type=int, default=1024)
    p.add_argument("--val-windows", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    if not args.init_random and not args.ckpt:
        raise ValueError("Provide --ckpt or --init-random")
    rank, world, _local_rank, device = _setup_dist()
    t0 = time.perf_counter()
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        if args.arch == "inkling2_mm":
            model = load_inkling2_mm(
                args.preset,
                vision_preset=args.vision_preset,
                device=device,
                seed=args.seed,
                attn_variant=args.variant,
                attn_scope=args.attn_scope,
                triadic_feature_dim=args.feature_dim,
            )
        else:
            model = load_inkling2(
                args.preset,
                device=device,
                seed=args.seed,
                attn_variant=args.variant,
                attn_scope=args.attn_scope,
                triadic_feature_dim=args.feature_dim,
            )

        step_num = int(args.step)
        if args.ckpt and not args.init_random:
            ckpt_file = resolve_checkpoint_file(args.ckpt, rank)
            payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            model.load_state_dict(state_dict, strict=True)
            if isinstance(payload, dict) and "step" in payload and args.step == 0:
                step_num = int(payload["step"])
            del payload, state_dict

        if args.precision != "bf16":
            apply_student_quantization(
                model,
                args.precision,
                fp4_tail_layers=args.fp4_tail_layers,
                use_sr=False,
                use_4over6=True,
                comm_quant=False,
                quantize_trunk=args.quantize_trunk,
            )
        model.eval()

        suite = load_benchmark_suite(full=args.full)
        results: dict[str, object] = {}
        with step_weight_cache():
            for name in ("mmlu", "arc_easy", "hellaswag", "piqa", "winogrande", "mmlu_pro", "c_eval"):
                if name in suite:
                    results[name] = eval_text_mc(model, tokenizer, suite[name], device=device, rank=rank, world=world)
            if not args.skip_gsm8k and "gsm8k" in suite:
                results["gsm8k"] = eval_gsm8k_greedy(
                    model, tokenizer, suite["gsm8k"], device=device, rank=rank, world=world, max_new_tokens=256
                )
            if not args.skip_val_ppl:
                results["val_ppl"] = eval_domain_val_ppl(
                    model,
                    device=device,
                    rank=rank,
                    world=world,
                    sequence=args.val_seq,
                    windows_per_domain=args.val_windows,
                    data_spec=args.data,
                )

            # Multimodal held-out suite
            mm_val_dir = Path(args.mm_data) / "val"
            if args.arch == "inkling2_mm" and mm_val_dir.is_dir():
                inet_p = mm_val_dir / "imagenet_val.parquet"
                if inet_p.is_file():
                    inet_rows = pq.read_table(inet_p).to_pylist()
                    if not args.full:
                        inet_rows = inet_rows[:400]
                    pool_names = [json.loads(r["meta_json"])["clean_name"] for r in inet_rows]

                    def _inet_choices(r: dict):
                        meta = json.loads(r["meta_json"])
                        gold_name = meta["clean_name"]
                        rng = random.Random(str(r["sample_id"]))
                        distractors = []
                        while len(distractors) < 3:
                            cand = pool_names[rng.randrange(len(pool_names))]
                            if cand != gold_name and cand not in distractors:
                                distractors.append(cand)
                        all_c = [gold_name] + distractors
                        order = list(range(4))
                        rng.shuffle(order)
                        return [all_c[k] for k in order], order.index(0)

                    results["imagenet_mc4"] = _eval_multimodal_mc4(
                        model, tokenizer, inet_rows, _inet_choices, device=device, rank=rank, world=world
                    )

                coco_p = mm_val_dir / "coco_val.parquet"
                if coco_p.is_file():
                    coco_rows = pq.read_table(coco_p).to_pylist()
                    if not args.full:
                        coco_rows = coco_rows[:400]
                    cap_pool = [json.loads(r["meta_json"])["captions"][0] for r in coco_rows]

                    def _coco_choices(r: dict):
                        caps = json.loads(r["meta_json"])["captions"]
                        gold_cap = caps[0]
                        rng = random.Random(str(r["sample_id"]))
                        distractors = []
                        while len(distractors) < 3:
                            cand = cap_pool[rng.randrange(len(cap_pool))]
                            if cand != gold_cap and cand not in distractors:
                                distractors.append(cand)
                        all_c = [gold_cap] + distractors
                        order = list(range(4))
                        rng.shuffle(order)
                        return [all_c[k] for k in order], order.index(0)

                    results["coco_match4"] = _eval_multimodal_mc4(
                        model, tokenizer, coco_rows, _coco_choices, device=device, rank=rank, world=world
                    )

                doc_p = mm_val_dir / "docmatix_val.parquet"
                if doc_p.is_file():
                    doc_rows = pq.read_table(doc_p).to_pylist()
                    if not args.full:
                        doc_rows = doc_rows[:256]
                    results["docmatix_vqa"] = _eval_docmatix_vqa(model, doc_rows, device=device, rank=rank, world=world)

        elapsed = time.perf_counter() - t0
        payload_out = {
            "step": step_num,
            "tokens_seen": int(args.tokens_seen),
            "arch": args.arch,
            "preset": args.preset,
            "precision": args.precision,
            "full": bool(args.full),
            "elapsed_sec": round(elapsed, 2),
            "metrics": results,
        }
        if rank == 0:
            out_dir = Path(args.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = "full" if args.full else f"step_{step_num:06d}"
            out_file = out_dir / f"ladder_{tag}.json"
            out_file.write_text(json.dumps(payload_out, indent=2) + "\n", encoding="utf-8")
            with (out_dir / "ladder_history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload_out) + "\n")
            print(json.dumps({"event": "ladder_complete", **payload_out}), flush=True)
        return payload_out
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
