from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import datasets as hfds
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoTokenizer

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForConditionalGeneration,
    load_inkling2_checkpoint,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    preprocess_inkling2_images,
)
from archlab.data.inkling_posttrain_data import (
    INKLING_EOS_ID,
    build_generation_prompt,
    build_tool_response_tokens,
)
from archlab.evaluation.inkling_verifiers import (
    RUN_PYTHON_TOOL_SPEC,
    VerificationResult,
    execute_sandboxed_python,
    parse_inkling_response,
    verify_chart_visual_math,
    verify_docmatix_qa,
    verify_docmatix_qa_v2,
    verify_formal_lean,
    verify_function_call,
    verify_ifeval_light,
    verify_inkling_math,
    verify_mbpp_code,
    verify_multiple_choice,
    verify_visual_arc_grid,
)

DEFAULT_RLVR_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-math-mm-tools-rlvr-v1")
DEFAULT_EVAL_DATA_DIR = Path("/mnt/oss/eval_data/hf_datasets")
WORKPLACE_PANEL = "workplace_27tool_eval"
FORMAL_PANELS = ("formal_papers_v2_anchor_eval", "formal_papers_expanded_eval", "formal_papers_hard_eval")
BUDGET_GRID = (256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_MSG_TOOL = "<|message_tool|>"


@dataclass(frozen=True)
class GenParams:
    """Token budgets for one item.  The defaults reproduce the original ladder."""

    max_new_tokens: int = 1536  # cap on the first assistant turn
    seq_budget: int = 1536  # positions reserved after the prompt for every turn and tool response
    tool_turn_max_new_tokens: int = 512  # cap on each assistant turn that follows a tool response
    max_tool_turns: int = 3  # assistant turns allowed after the first


@dataclass(frozen=True)
class MemoryModel:
    """Decode memory as ``batch * (slot_gib + seq_len * token_kib)``; calibrate it with a probe."""

    budget_gib: float
    slot_gib: float
    token_kib: float

    def max_batch(self, seq_len: int) -> int:
        per_slot_gib = self.slot_gib + seq_len * self.token_kib / (1024.0 * 1024.0)
        return max(1, int(self.budget_gib / per_slot_gib))


def _user_text(item: dict[str, Any]) -> str:
    for msg in reversed(item.get("messages") or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        return "\n".join(str(p.get("text") or "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _extract_boxed_str(text: str) -> str:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return text.strip()
    start = idx + len(r"\boxed{")
    depth, end = 1, start
    while end < len(text) and depth > 0:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start : end - 1].strip() if depth == 0 else text.strip()


def _subsample(items: list[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    if limit is None or limit >= len(items):
        return items
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), limit))
    return [items[i] for i in indices]


def _load_hf_split(root: Path, name: str, sub: str, split: str | None) -> Any:
    ds = hfds.load_from_disk(str(root / name / sub))
    return ds[split] if (split and hasattr(ds, "keys")) else ds


def build_eval_suite(
    tokenizer: Any,
    *,
    mode: str,
    rlvr_dir: Path = DEFAULT_RLVR_DIR,
    eval_data_dir: Path = DEFAULT_EVAL_DATA_DIR,
    seed: int = 42,
    limit_per_panel: int = 0,
    panels: Sequence[str] | None = None,
    workplace_mode: str = "single_turn",
    example_ids: Sequence[str] | dict[str, int] | None = None,
    formal_eval_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load deterministic multi-domain capability ladder items across Math, Multimodal, Tool Use, and Retention.

    ``workplace_mode="env"`` grades the workplace panel as the multi-step environment it comes from
    instead of matching the first turn against the reference's final calls.  ``example_ids`` keeps
    only the listed items, in suite order; a mapping also gives each item its own token budget.
    """
    fast = mode == "fast"
    all_items: list[dict[str, Any]] = []

    def _add_hf_math(
        panel: str,
        name: str,
        sub: str,
        split: str | None,
        q_col: str,
        a_col: str,
        limit: int | None,
        *,
        offset: int = 0,
        pool_size: int | None = None,
        extract_box: bool = False,
        gsm_hash: bool = False,
        use_python: bool = False,
    ) -> None:
        d = _load_hf_split(eval_data_dir, name, sub, split)
        raw_items = []
        for i in range(offset, len(d)):
            row = d[i]
            gt = str(row[a_col])
            if gsm_hash and "####" in gt:
                gt = gt.split("####")[-1].strip()
            elif extract_box:
                gt = _extract_boxed_str(gt)
            prompt_txt = str(row[q_col]).strip() + "\nPut your final exact answer inside \\boxed{}."
            if use_python:
                prompt_txt += " You may use run_python to verify calculations."
            tools = [RUN_PYTHON_TOOL_SPEC] if use_python else None
            msgs = [{"role": "user", "content": prompt_txt}]
            p = build_generation_prompt(tokenizer, msgs, tools=tools)
            raw_items.append(
                {
                    "example_id": f"{panel}_{i}",
                    "panel": panel,
                    "domain": "math",
                    "verifier_type": "math",
                    "prompt_input_ids": p["input_ids"],
                    "tools": tools,
                    "image_paths": [],
                    "ground_truth": gt,
                    "rlvr_root": str(rlvr_dir),
                }
            )
            if pool_size is not None and len(raw_items) >= pool_size:
                break
        if limit is not None:
            raw_items = _subsample(raw_items, limit, seed)
        all_items.extend(raw_items)

    # 1. Math & Math+TIR
    _add_hf_math("gsm8k", "gsm8k", "main", "test", "question", "answer", 200 if fast else 400, pool_size=400, gsm_hash=True)
    _add_hf_math("math500", "math", "default", "test", "problem", "solution", 200 if fast else 500, pool_size=500, extract_box=True)
    _add_hf_math("aime25", "aime25", "default", None, "problem", "answer", None)
    _add_hf_math("aime26", "aime26", "default", None, "problem", "answer", None)
    _add_hf_math("hmmt_feb_25", "hmmt_feb_25", "default", None, "problem", "answer", None)
    _add_hf_math("math_tir", "math", "default", "test", "problem", "solution", 60 if fast else 120, offset=500, pool_size=120, extract_box=True, use_python=True)

    # 2. Multimodal panels staged in rlvr_dir/eval_panels
    mm_specs = [
        ("docmatix_eval.jsonl", "docmatix_eval", 100 if fast else None),
        ("visual_arc_eval.jsonl", "visual_arc_eval", 60 if fast else None),
        ("chart_visual_math_eval.jsonl", "chart_visual_math_eval", 80 if fast else None),
    ]
    for fname, panel_name, lim in mm_specs:
        p = rlvr_dir / "eval_panels" / fname
        if p.exists():
            rows = [json.loads(ln) for ln in p.open(encoding="utf-8")]
            for r in rows:
                r.setdefault("panel", panel_name)
                r["domain"] = "multimodal"
                r["rlvr_root"] = str(rlvr_dir)
            all_items.extend(_subsample(rows, lim, seed))

    # 3. Tool-use panels
    tool_specs = [
        ("nemotron_funccall_eval.jsonl", "nemotron_funccall_eval", 100 if fast else None),
        ("workplace_27tool_eval.jsonl", "workplace_27tool_eval", 80 if fast else None),
    ]
    for fname, panel_name, lim in tool_specs:
        p = rlvr_dir / "eval_panels" / fname
        if p.exists():
            rows = [json.loads(ln) for ln in p.open(encoding="utf-8")]
            for r in rows:
                r.setdefault("panel", panel_name)
                r["domain"] = "tool_use"
                r["rlvr_root"] = str(rlvr_dir)
            all_items.extend(_subsample(rows, lim, seed))

    # 4. General Retention: GPQA-Diamond, MBPP, IFEval
    gpqa_d = _load_hf_split(eval_data_dir, "gpqa_diamond", "default", "test")
    gpqa_items = []
    for i, r in enumerate(gpqa_d):
        msgs = [{"role": "user", "content": str(r["question"]).strip() + "\nPut your final choice letter inside \\boxed{}."}]
        p = build_generation_prompt(tokenizer, msgs)
        gpqa_items.append(
            {
                "example_id": f"gpqa_{i}",
                "panel": "gpqa_diamond",
                "domain": "retention",
                "verifier_type": "multiple_choice",
                "prompt_input_ids": p["input_ids"],
                "tools": None,
                "image_paths": [],
                "ground_truth": str(r["answer"]).strip(),
            }
        )
    all_items.extend(_subsample(gpqa_items, 100 if fast else None, seed))

    mbpp_d = _load_hf_split(eval_data_dir, "mbpp", "full", "test")
    mbpp_items = []
    for i, r in enumerate(mbpp_d):
        tests_preview = "\n".join(list(r["test_list"])[:2])
        q = f"{str(r['text']).strip()}\nYour solution must satisfy tests such as:\n```python\n{tests_preview}\n```\nProvide only Python code inside a ```python``` block."
        msgs = [{"role": "user", "content": q}]
        p = build_generation_prompt(tokenizer, msgs)
        mbpp_items.append(
            {
                "example_id": f"mbpp_{r.get('task_id', i)}",
                "panel": "mbpp",
                "domain": "retention",
                "verifier_type": "mbpp",
                "prompt_input_ids": p["input_ids"],
                "tools": None,
                "image_paths": [],
                "ground_truth": {"test_list": list(r["test_list"]), "test_setup_code": str(r.get("test_setup_code") or "")},
            }
        )
    mbpp_items = mbpp_items[:250]
    all_items.extend(_subsample(mbpp_items, 100 if fast else None, seed))

    ifeval_d = _load_hf_split(eval_data_dir, "ifeval", "default", "train")
    ifeval_items = []
    for i, r in enumerate(ifeval_d):
        msgs = [{"role": "user", "content": str(r["prompt"]).strip()}]
        p = build_generation_prompt(tokenizer, msgs)
        ifeval_items.append(
            {
                "example_id": f"ifeval_{r.get('key', i)}",
                "panel": "ifeval",
                "domain": "retention",
                "verifier_type": "ifeval",
                "prompt_input_ids": p["input_ids"],
                "tools": None,
                "image_paths": [],
                "ground_truth": {"instruction_id_list": list(r["instruction_id_list"]), "kwargs": list(r["kwargs"])},
            }
        )
    all_items.extend(_subsample(ifeval_items, 100 if fast else None, seed))
    if formal_eval_dir is not None:
        # Run all formal-papers items in both fast and full modes to avoid subsampling variance.
        for pname in FORMAL_PANELS:
            fp = Path(formal_eval_dir) / "eval_panels" / f"{pname}.jsonl"
            if fp.is_file():
                for ln in fp.open(encoding="utf-8"):
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    r.setdefault("panel", pname)
                    r["domain"] = "formal_papers"
                    r["verifier_type"] = "formal_lean"
                    r["rlvr_root"] = str(formal_eval_dir)
                    all_items.append(r)
    if workplace_mode == "env":
        for it in all_items:
            if it["panel"] == WORKPLACE_PANEL:
                it["verifier_type"] = "workplace_env"
    elif workplace_mode != "single_turn":
        raise ValueError(f"unknown workplace_mode: {workplace_mode}")
    if panels:
        allowed = {p.strip() for p in panels if p.strip()}
        all_items = [it for it in all_items if it["panel"] in allowed]
    if example_ids is not None:
        budgets = example_ids if isinstance(example_ids, dict) else {str(e): 0 for e in example_ids}
        all_items = [it for it in all_items if it["example_id"] in budgets]
        for it in all_items:
            if int(budgets[it["example_id"]] or 0) > 0:
                it["max_new_tokens"] = int(budgets[it["example_id"]])
    if limit_per_panel > 0:
        capped: list[dict[str, Any]] = []
        panel_counts: dict[str, int] = defaultdict(int)
        for it in all_items:
            pname = it["panel"]
            if panel_counts[pname] < limit_per_panel:
                panel_counts[pname] += 1
                capped.append(it)
        return capped
    return all_items


def score_eval_item(
    item: dict[str, Any],
    raw_output: str,
    tool_exec_errors: int = 0,
    *,
    docmatix_grader: str = "v1",
    formal_grader: str = "kernel",
) -> tuple[VerificationResult, dict[str, Any]]:
    parsed = parse_inkling_response(raw_output)
    vtype = item["verifier_type"]
    gt = item["ground_truth"]
    if vtype in ("math", "math_tir"):
        vr = verify_inkling_math(parsed.final_text, str(gt))
    elif vtype == "multiple_choice":
        vr = verify_multiple_choice(parsed.final_text, str(gt))
    elif vtype == "visual_arc_grid":
        vr = verify_visual_arc_grid(parsed.final_text, gt)
    elif vtype == "chart_visual_math":
        vr = verify_chart_visual_math(parsed.final_text, gt)
    elif vtype == "docmatix_qa":
        # Both graders are recorded; ``docmatix_grader`` selects the one that sets the score.
        v1 = verify_docmatix_qa(parsed.final_text, str(gt))
        v2 = verify_docmatix_qa_v2(parsed.final_text, str(gt), _user_text(item))
        chosen = v2 if docmatix_grader == "v2" else v1
        vr = VerificationResult(
            chosen.score,
            chosen.passed,
            chosen.reason,
            {**v2.details, "v1_passed": bool(v1.passed), "v2_passed": bool(v2.passed)},
        )
    elif vtype == "function_call":
        vr = verify_function_call(parsed.tool_calls, gt, item.get("tools"))
    elif vtype == "workplace_env":
        from archlab.evaluation.inkling_workplace_env import workplace_state_match

        # The reward is the upstream one: the final state after every call the model made.  The first
        # turn is also graded the original way so the two protocols can be compared on one transcript.
        first_turn = parse_inkling_response(raw_output.split(_MSG_TOOL, 1)[0])
        single = verify_function_call(first_turn.tool_calls, gt, item.get("tools"))
        ok = workplace_state_match(parsed.tool_calls, gt)
        vr = VerificationResult(
            1.0 if ok else 0.0,
            ok,
            "env_state_match" if ok else "env_state_mismatch",
            {
                "n_calls": len(parsed.tool_calls),
                "single_turn_exact": bool(single.passed),
                "single_turn_exact_reason": single.reason,
                "single_turn_state_match": workplace_state_match(first_turn.tool_calls, gt),
                "noop_state_match": workplace_state_match([], gt),
            },
        )
    elif vtype == "mbpp":
        vr = verify_mbpp_code(parsed.final_text, gt["test_list"], test_setup_code=gt.get("test_setup_code", ""))
    elif vtype == "ifeval":
        vr = verify_ifeval_light(parsed.final_text, gt["instruction_id_list"], gt["kwargs"])
    elif vtype == "formal_lean":
        vr = verify_formal_lean(parsed.final_text, gt, formal_grader=formal_grader)
    else:
        vr = VerificationResult(0.0, False, f"unknown_verifier:{vtype}")

    parse_fail = bool(parsed.invalid_tool_json or parsed.has_unclosed_thinking)
    if vtype == "visual_arc_grid" and vr.reason == "grid_parse_failed":
        parse_fail = True
    health = {
        "clean_eos": parsed.clean_eos,
        "truncated": parsed.truncated,
        "parse_failed": parse_fail,
        "repetition_loop": parsed.has_repetition_loop,
        "tool_calls": len(parsed.tool_calls),
        "tool_exec_errors": tool_exec_errors,
    }
    return vr, health


def resolve_gen_params(
    item: dict[str, Any],
    default: GenParams,
    panel_max_new_tokens: dict[str, int] | None = None,
    workplace_params: GenParams | None = None,
) -> GenParams:
    if item.get("verifier_type") == "workplace_env" and workplace_params is not None:
        return workplace_params
    budget = item.get("max_new_tokens") or (panel_max_new_tokens or {}).get(item["panel"])
    return replace(default, max_new_tokens=int(budget), seq_budget=int(budget)) if budget else default


def plan_generation_buckets(
    items: list[dict[str, Any]],
    params_of: Any,
    *,
    batch_size: int,
    max_seq_len: int,
    memory_model: MemoryModel | None = None,
) -> list[dict[str, Any]]:
    """Group items that share budgets into decode buckets.

    Without a memory model each budget group is split into the original three prompt-length classes
    with fixed batch caps.  With one, a group is a single bucket whose batch is the largest that fits,
    so a long budget costs one wave per rank instead of one per length class.
    """
    groups: dict[GenParams, list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(params_of(it), []).append(it)

    buckets: list[dict[str, Any]] = []
    for gp, group in groups.items():
        if memory_model is None:
            classes = [
                ([it for it in group if len(it["prompt_input_ids"]) <= 1024], 256, min(2048, max_seq_len)),
                ([it for it in group if 1024 < len(it["prompt_input_ids"]) <= 2560], 128, max_seq_len),
                ([it for it in group if len(it["prompt_input_ids"]) > 2560], 32, max_seq_len),
            ]
        else:
            classes = [(group, batch_size, 0)]
        for class_items, cap, seq_floor in classes:
            if not class_items:
                continue
            ordered = sorted(class_items, key=lambda it: len(it["prompt_input_ids"]))
            seq_len = max(int(seq_floor), len(ordered[-1]["prompt_input_ids"]) + gp.seq_budget + 96)
            bsz = max(1, min(int(batch_size), int(cap), len(ordered)))
            if memory_model is not None:
                bsz = min(bsz, memory_model.max_batch(seq_len))
                bsz = math.ceil(len(ordered) / math.ceil(len(ordered) / bsz))  # equal-sized waves
            buckets.append({"params": gp, "items": ordered, "seq_len": seq_len, "batch": bsz})
    return buckets


def check_graders(workplace_mode: str = "single_turn", *, require_lean: bool = False) -> None:
    """Stop before generating when a grader cannot run.

    The math grader catches every exception from its symbolic checker and returns a failure, so a
    missing ``math_verify`` (it is found through a path relative to the source tree) would silently
    mark about a quarter of the correct math answers wrong.
    """
    probe = verify_inkling_math(r"\boxed{x^2+1}", "1+x^2")  # equal only symbolically, so no string fallback applies
    if probe.reason != "math_verify_pass":
        raise RuntimeError(f"symbolic math grader is not working: {probe.reason}")
    if workplace_mode == "env":
        from archlab.evaluation.inkling_workplace_env import workplace_state_match

        if not workplace_state_match([], []):
            raise RuntimeError("workplace environment is not working: an empty episode does not match itself")
    if require_lean:
        pos = verify_formal_lean("A", {"kind": "proof", "statement": "True", "actions": {"A": "trivial"}})
        neg = verify_formal_lean("A", {"kind": "proof", "statement": "True", "actions": {"A": "sorry"}})
        if not pos.passed or pos.details.get("lean_status") != "proved":
            raise RuntimeError(f"Lean 4.36.0 positive probe failed: {pos}")
        if neg.passed or neg.details.get("lean_status") != "forbidden_dependency" or "sorryAx" not in neg.details.get("axioms", []):
            raise RuntimeError(f"Lean 4.36.0 sorryAx negative probe failed: {neg}")


def _tool_kind(item: dict[str, Any]) -> str | None:
    if item.get("verifier_type") == "workplace_env":
        return "workplace_env"
    if any((t.get("function") or t).get("name") == "run_python" for t in (item.get("tools") or [])):
        return "run_python"
    return None


def _run_batch_generation(
    model: NativeInkling2ForConditionalGeneration,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    batch_size: int,
    max_seq_len: int,
    max_new_tokens: int,
    max_tool_turns: int,
    device: torch.device,
    rank_shard_path: Path | None = None,
    rank: int = 0,
    tool_turn_max_new_tokens: int = 512,
    panel_max_new_tokens: dict[str, int] | None = None,
    workplace_params: GenParams | None = None,
    memory_model: MemoryModel | None = None,
    docmatix_grader: str = "v1",
    formal_grader: str = "kernel",
    save_raw_output: bool = True,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if rank_shard_path is not None:
        rank_shard_path.parent.mkdir(parents=True, exist_ok=True)
        if rank_shard_path.is_file():
            for ln in rank_shard_path.open(encoding="utf-8"):
                if ln.strip():
                    rec = json.loads(ln)
                    records.append(rec)
                    seen_ids.add(rec["example_id"])

    remaining_items = [it for it in items if it["example_id"] not in seen_ids]
    total_shard = len(items)
    if not remaining_items:
        return records

    cfg_obj = getattr(model, "config", None)
    pad_id = int(getattr(cfg_obj, "pad_token_id", getattr(model, "pad_token_id", 199999)))
    eos_id = int(getattr(cfg_obj, "eos_token_id", getattr(model, "eos_token_id", INKLING_EOS_ID)))

    default_params = GenParams(
        max_new_tokens=int(max_new_tokens),
        seq_budget=int(max_new_tokens),
        tool_turn_max_new_tokens=int(tool_turn_max_new_tokens),
        max_tool_turns=int(max_tool_turns),
    )
    buckets = plan_generation_buckets(
        remaining_items,
        lambda it: resolve_gen_params(it, default_params, panel_max_new_tokens, workplace_params),
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        memory_model=memory_model,
    )

    for b_idx, bucket in enumerate(buckets):
        gp: GenParams = bucket["params"]
        ordered_items = bucket["items"]
        b_max_seq = int(bucket["seq_len"])
        eng_bsz = int(bucket["batch"])
        print(
            f"[eval rank={rank}] bucket={b_idx} items={len(ordered_items)} batch={eng_bsz} seq_len={b_max_seq} "
            f"max_new_tokens={gp.max_new_tokens} tool_turn_max_new_tokens={gp.tool_turn_max_new_tokens} "
            f"max_tool_turns={gp.max_tool_turns}",
            flush=True,
        )
        sched = DecodeScheduleConfig(max_seq_len=b_max_seq)
        single_engine = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
        batch_engine = Inkling2DecodeEngine(model, batch_size=eng_bsz, schedule=sched)
        max_prompt = max(1, b_max_seq - min(32, max(4, b_max_seq // 4)))

        for start in range(0, len(ordered_items), eng_bsz):
            t_wave = time.time()
            chunk = ordered_items[start : start + eng_bsz]
            cur_b = len(chunk)
            batch_engine.reset()
            gen_tokens: list[list[int]] = [[] for _ in range(cur_b)]
            finished_list = [True] * eng_bsz
            next_toks = torch.full((eng_bsz, 1), pad_id, dtype=torch.long, device=device)

            for slot in range(cur_b):
                it = chunk[slot]
                p_ids = it["prompt_input_ids"]
                if len(p_ids) > max_prompt:
                    p_ids = p_ids[:max_prompt]
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                pv, grid = None, None
                if it.get("image_paths"):
                    rl_root = Path(it.get("rlvr_root") or DEFAULT_RLVR_DIR)
                    imgs = [Image.open(rl_root / rel).convert("RGB") for rel in it["image_paths"]]
                    pv, grid = preprocess_inkling2_images(imgs, cell_size=40, pad_mode="inkling2")
                    pv = pv.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
                    grid = grid.to(device=device)
                first_logits = single_engine.prefill(inp, pixel_values=pv, image_grid_thw=grid)
                batch_engine.prefill_slots_from_single(single_engine, [slot])
                first_tok = int(torch.argmax(first_logits[0, -1, :]).item())
                gen_tokens[slot].append(first_tok)
                next_toks[slot, 0] = first_tok
                finished_list[slot] = first_tok == eos_id
            t_decode = time.time()
            n_steps = 0

            # Vectorized batched autoregressive decode across all active slots.
            finished_t = torch.tensor(finished_list, dtype=torch.bool, device=device)
            sync_every = 16 if device.type == "cuda" else 1
            pred_steps: list[torch.Tensor] = []
            act_steps: list[torch.Tensor] = []
            for _step in range(1, gp.max_new_tokens):
                active = (~finished_t) & (batch_engine.slot_pos < b_max_seq - 2)
                if ((_step - 1) % sync_every == 0) and not bool(active.any().item()):
                    break
                logits = batch_engine.decode_step(next_toks, active_mask=active)
                n_steps += 1
                preds = torch.argmax(logits[:, -1, :], dim=-1)
                pred_steps.append(preds[:cur_b])
                act_steps.append(active[:cur_b])
                next_toks[:cur_b, 0] = torch.where(active[:cur_b], preds[:cur_b], pad_id)
                if eng_bsz > cur_b:
                    next_toks[cur_b:, 0] = pad_id
                finished_t = finished_t | (active & (preds == eos_id)) | (batch_engine.slot_pos >= b_max_seq - 2)
            if pred_steps:
                preds_cpu = torch.stack(pred_steps, dim=1).cpu().tolist()
                acts_cpu = torch.stack(act_steps, dim=1).cpu().tolist()
                for s in range(cur_b):
                    gen_tokens[s].extend(int(t) for t, a in zip(preds_cpu[s], acts_cpu[s], strict=True) if a)

            # Batched multi-turn tool continuation.  run_python slots execute their last valid call in a
            # sandbox; workplace slots execute every call of the turn against the task's live environment.
            tool_kind = [_tool_kind(chunk[s]) for s in range(cur_b)]
            episodes: dict[int, Any] = {}
            if "workplace_env" in tool_kind:
                from archlab.evaluation.inkling_workplace_env import WorkplaceEpisode

                episodes = {s: WorkplaceEpisode() for s in range(cur_b) if tool_kind[s] == "workplace_env"}
            tool_errs = [0] * cur_b
            turns = [1] * cur_b
            tool_resp_tokens = [0] * cur_b
            all_toks = [list(gen_tokens[s]) for s in range(cur_b)]
            cur_turn_toks = [list(gen_tokens[s]) for s in range(cur_b)]
            if gp.max_tool_turns > 0 and any(tool_kind):
                for _turn in range(gp.max_tool_turns):
                    pending: list[tuple[int, list[tuple[str, str, bool]]]] = []
                    py_jobs: list[tuple[int, str]] = []
                    for s in range(cur_b):
                        if tool_kind[s] is None or not cur_turn_toks[s]:
                            cur_turn_toks[s] = []
                            continue
                        decoded_turn = tokenizer.decode(cur_turn_toks[s], skip_special_tokens=False)
                        parsed_turn = parse_inkling_response(decoded_turn)
                        if tool_kind[s] == "workplace_env":
                            if parsed_turn.truncated or not parsed_turn.tool_calls:
                                cur_turn_toks[s] = []
                                continue
                            pending.append((s, [episodes[s].execute(c) for c in parsed_turn.tool_calls]))
                            continue
                        py_calls = [c for c in parsed_turn.tool_calls if c.get("name") == "run_python" and c.get("valid_json")]
                        code = str((py_calls[-1].get("arguments") or {}).get("code") or "") if py_calls else ""
                        if not code.strip():
                            cur_turn_toks[s] = []
                            continue
                        py_jobs.append((s, code))
                    if py_jobs:
                        with ThreadPoolExecutor(max_workers=min(8, len(py_jobs))) as pool:
                            exec_results = list(pool.map(lambda sc: execute_sandboxed_python(sc[1], timeout_s=4.0), py_jobs))
                        for (s, _), res in zip(py_jobs, exec_results, strict=True):
                            if not res["ok"]:
                                tool_errs[s] += 1
                            tool_out = res["stdout"].strip() if res["ok"] else (res["stderr"].strip() or "Execution error")
                            pending.append((s, [("run_python", tool_out or "(no output)", not res["ok"])]))
                    if not pending:
                        break
                    pending.sort(key=lambda entry: entry[0])

                    turn_finished = torch.ones((eng_bsz,), dtype=torch.bool, device=device)
                    next_toks.fill_(pad_id)
                    active_slots: list[int] = []
                    for s, tool_results in pending:
                        resp_toks: list[int] = []
                        for tool_name, tool_out, is_err in tool_results:
                            resp_toks.extend(build_tool_response_tokens(tokenizer, tool_name, tool_out, is_error=is_err))
                        feed_toks = [cur_turn_toks[s][-1]] + resp_toks
                        if int(batch_engine.slot_pos[s].item()) + len(feed_toks) + 32 >= b_max_seq:
                            cur_turn_toks[s] = []
                            continue
                        batch_engine.copy_slot_to_single(s, single_engine)
                        adv_logits = single_engine.advance_single_tokens(feed_toks, chunk_size=32)
                        batch_engine.prefill_slots_from_single(single_engine, [s])
                        all_toks[s].extend(resp_toks)
                        tool_resp_tokens[s] += len(resp_toks)
                        next_tid = int(torch.argmax(adv_logits[0, -1, :]).item())
                        cur_turn_toks[s] = [next_tid]
                        all_toks[s].append(next_tid)
                        turns[s] += 1
                        next_toks[s, 0] = next_tid
                        if next_tid != eos_id and int(batch_engine.slot_pos[s].item()) < b_max_seq - 2:
                            turn_finished[s] = False
                            active_slots.append(s)
                        else:
                            cur_turn_toks[s] = []

                    if not active_slots:
                        break
                    sub_pred_steps: list[torch.Tensor] = []
                    sub_act_steps: list[torch.Tensor] = []
                    for _sub_step in range(gp.tool_turn_max_new_tokens - 1):
                        active = (~turn_finished) & (batch_engine.slot_pos < b_max_seq - 2)
                        if (_sub_step % sync_every == 0) and not bool(active.any().item()):
                            break
                        logits = batch_engine.decode_step(next_toks, active_mask=active)
                        n_steps += 1
                        preds = torch.argmax(logits[:, -1, :], dim=-1)
                        sub_pred_steps.append(preds[:cur_b])
                        sub_act_steps.append(active[:cur_b])
                        next_toks[:cur_b, 0] = torch.where(active[:cur_b], preds[:cur_b], pad_id)
                        if eng_bsz > cur_b:
                            next_toks[cur_b:, 0] = pad_id
                        turn_finished = turn_finished | (active & (preds == eos_id)) | (batch_engine.slot_pos >= b_max_seq - 2)
                    if sub_pred_steps:
                        sp_cpu = torch.stack(sub_pred_steps, dim=1).cpu().tolist()
                        sa_cpu = torch.stack(sub_act_steps, dim=1).cpu().tolist()
                        for s in active_slots:
                            added = [int(t) for t, a in zip(sp_cpu[s], sa_cpu[s], strict=True) if a]
                            if added:
                                cur_turn_toks[s].extend(added)
                                all_toks[s].extend(added)

            wave_records: list[dict[str, Any]] = []
            for s in range(cur_b):
                it = chunk[s]
                raw_out = tokenizer.decode(all_toks[s], skip_special_tokens=False)
                errs = episodes[s].tool_errors if s in episodes else tool_errs[s]
                vr, health = score_eval_item(
                    it,
                    raw_out,
                    tool_exec_errors=errs,
                    docmatix_grader=docmatix_grader,
                    formal_grader=formal_grader,
                )
                rec = {
                    "example_id": it["example_id"],
                    "panel": it["panel"],
                    "domain": it["domain"],
                    "verifier_type": it["verifier_type"],
                    "score": float(vr.score),
                    "passed": bool(vr.passed),
                    "reason": vr.reason,
                    "details": vr.details,
                    "gen_tokens": len(all_toks[s]),
                    "health": health,
                    "use_tir": it.get("use_tir"),
                    "model_tokens": len(all_toks[s]) - tool_resp_tokens[s],
                    "prompt_tokens": len(it["prompt_input_ids"]),
                    "turns": turns[s],
                    "max_new_tokens": gp.max_new_tokens,
                    "seq_budget": gp.seq_budget,
                }
                if it.get("verifier_type") == "formal_lean":
                    rec["paper_family"] = it.get("paper_family") or vr.details.get("paper_family")
                    rec["kind"] = it.get("kind") or vr.details.get("kind")
                if save_raw_output:
                    # Raw text lets every grader be re-run later without regenerating.
                    rec["final_text"] = parse_inkling_response(raw_out).final_text
                    rec["raw_output"] = raw_out
                records.append(rec)
                wave_records.append(rec)
            if rank_shard_path is not None:
                with rank_shard_path.open("a", encoding="utf-8") as sf:
                    for rec in wave_records:
                        sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sf.flush()
            peak_gib = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            print(
                f"[eval rank={rank}] bucket={b_idx} done={len(records)}/{total_shard} wave_sec={time.time() - t_wave:.1f} "
                f"prefill_sec={t_decode - t_wave:.1f} decode_steps={n_steps} peak_alloc_gib={peak_gib:.1f}",
                flush=True,
            )

        single_engine.close()
        batch_engine.close()
        del batch_engine, single_engine
        if device.type == "cuda" and torch.cuda.is_available():
            gc.collect()  # the engines hold reference cycles; without this the next bucket allocates on top of them
            torch.cuda.empty_cache()

    return records


def _paired_bootstrap_ci(
    base_scores: list[float],
    cand_scores: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261216,
) -> dict[str, float]:
    n = len(base_scores)
    if n == 0 or len(cand_scores) != n:
        return {"n": float(n), "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_one_sided": 1.0}
    diff = np.asarray(cand_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    p_le0 = float(np.mean(boot <= 0.0)) if obs >= 0 else float(np.mean(boot >= 0.0))
    return {
        "n": int(n),
        "base_mean": round(float(np.mean(base_scores)), 6),
        "cand_mean": round(float(np.mean(cand_scores)), 6),
        "delta": round(obs, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value_one_sided": round(p_le0, 6),
    }


MACRO_PANELS = {
    "math_macro": ("gsm8k", "math500", "aime25", "aime26", "hmmt_feb_25", "math_tir"),
    "multimodal_macro": ("docmatix_eval", "visual_arc_eval", "chart_visual_math_eval"),
    "tool_use_macro": ("nemotron_funccall_eval", "workplace_27tool_eval"),
    "retention_macro": ("gpqa_diamond", "mbpp", "ifeval"),
}


def _macros(panels: dict[str, dict[str, Any]], allowed: set[str] | None = None) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name, keys in MACRO_PANELS.items():
        vals = [panels[k]["accuracy"] for k in keys if k in panels and (allowed is None or k in allowed)]
        out[name] = round(sum(vals) / len(vals), 6) if vals else None
    target_vals = [out[k] for k in ("math_macro", "multimodal_macro", "tool_use_macro") if out[k] is not None]
    out["target_3domain_macro"] = round(sum(target_vals) / len(target_vals), 6) if target_vals else None
    if any(k in panels for k in FORMAL_PANELS):
        fvals = [panels[k]["accuracy"] for k in FORMAL_PANELS if k in panels and (allowed is None or k in allowed)]
        out["formal_papers_macro"] = round(sum(fvals) / len(fvals), 6) if fvals else None
    return out


def summarize_records(
    records: list[dict[str, Any]],
    baseline_per_item_path: Path | None = None,
) -> dict[str, Any]:
    by_panel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_panel[r["panel"]].append(r)

    panels: dict[str, dict[str, Any]] = {}
    for pname, recs in sorted(by_panel.items()):
        n = len(recs)
        finished = [r for r in recs if not r["health"]["truncated"]]
        n_pass = sum(1 for r in recs if r.get("passed", r["score"] >= 0.5))
        # Greedy decoding is prefix-consistent: an answer completed within b tokens is the answer under
        # any budget >= b, so one run at budget B gives the complete-answer accuracy at every smaller one.
        applied_budget = min(int(r.get("max_new_tokens") or 1536) for r in recs)
        panels[pname] = {
            "n": n,
            "accuracy": round(sum(r["score"] for r in recs) / max(1, n), 6),
            "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, n), 2),
            "truncation_rate": round(sum(1 for r in recs if r["health"]["truncated"]) / max(1, n), 4),
            "parse_failure_rate": round(sum(1 for r in recs if r["health"]["parse_failed"]) / max(1, n), 4),
            "repetition_loop_rate": round(sum(1 for r in recs if r["health"]["repetition_loop"]) / max(1, n), 4),
            "n_finished": len(finished),
            "accuracy_given_finished": round(sum(r["score"] for r in finished) / len(finished), 6) if finished else None,
            "tokens_per_correct": round(sum(r["gen_tokens"] for r in recs) / n_pass, 1) if n_pass else None,
            "max_new_tokens": applied_budget,
            "complete_accuracy_at_budget": {
                str(b): round(
                    sum(
                        1
                        for r in finished
                        if r.get("passed", r["score"] >= 0.5) and r.get("model_tokens", r["gen_tokens"]) <= b
                    )
                    / max(1, n),
                    6,
                )
                for b in BUDGET_GRID
                if b <= applied_budget
            },
        }

    # Sub-metrics on chart direct vs tir if available
    chart_recs = by_panel.get("chart_visual_math_eval", [])
    if chart_recs:
        c_dir = [r for r in chart_recs if r.get("use_tir") is False]
        c_tir = [r for r in chart_recs if r.get("use_tir") is True]
        if c_dir:
            panels["chart_direct"] = {"n": len(c_dir), "accuracy": round(sum(r["score"] for r in c_dir) / len(c_dir), 6)}
        if c_tir:
            panels["chart_tir"] = {"n": len(c_tir), "accuracy": round(sum(r["score"] for r in c_tir) / len(c_tir), 6)}

    n_all = max(1, len(records))
    summary: dict[str, Any] = {
        "total_items": len(records),
        "panels": panels,
        "macros": _macros(panels),
        "global_health": {
            "truncation_rate": round(sum(1 for r in records if r["health"]["truncated"]) / n_all, 4),
            "parse_failure_rate": round(sum(1 for r in records if r["health"]["parse_failed"]) / n_all, 4),
            "repetition_loop_rate": round(sum(1 for r in records if r["health"]["repetition_loop"]) / n_all, 4),
        },
    }

    if baseline_per_item_path and baseline_per_item_path.is_file():
        base_map = {r["example_id"]: r for r in (json.loads(ln) for ln in baseline_per_item_path.open(encoding="utf-8"))}
        matched = [(base_map[r["example_id"]], r) for r in records if r["example_id"] in base_map]
        if matched:
            base_sub_sum = summarize_records([b for b, _ in matched], baseline_per_item_path=None)
            summary["matched_baseline_macros"] = base_sub_sum["macros"]
            summary["matched_baseline_health"] = base_sub_sum["global_health"]
            # A panel the baseline scores near 0 or 1 cannot move with small changes, yet a strict
            # "every domain improves" rule still waits on it.  Report which panels are open.
            headroom = {
                k: {
                    "baseline_accuracy": v["accuracy"],
                    "state": "floor" if v["accuracy"] <= 0.05 else ("ceiling" if v["accuracy"] >= 0.95 else "open"),
                }
                for k, v in base_sub_sum["panels"].items()
                if k in by_panel
            }
            open_panels = {k for k, v in headroom.items() if v["state"] == "open"}
            summary["baseline_panel_headroom"] = headroom
            summary["open_panel_macros"] = _macros(panels, open_panels)
            summary["matched_baseline_open_panel_macros"] = _macros(base_sub_sum["panels"], open_panels)
        ci_by_panel: dict[str, Any] = {}
        for pname in sorted(by_panel):
            pm = [(b, c) for b, c in matched if c["panel"] == pname]
            if pm:
                ci_by_panel[pname] = _paired_bootstrap_ci(
                    [b["score"] for b, _ in pm],
                    [c["score"] for _, c in pm],
                    seed=int.from_bytes(hashlib.sha1(pname.encode()).digest()[:4], "little"),
                )
        for dom_name, dom_val in (("math", "math"), ("multimodal", "multimodal"), ("tool_use", "tool_use"), ("retention", "retention")):
            dm = [(b, c) for b, c in matched if c["domain"] == dom_val]
            if dm:
                ci_by_panel[f"domain_{dom_name}"] = _paired_bootstrap_ci([b["score"] for b, _ in dm], [c["score"] for _, c in dm])
        fm = [(b, c) for b, c in matched if c["domain"] == "formal_papers"]
        if fm:
            ci_by_panel["domain_formal_papers"] = _paired_bootstrap_ci([b["score"] for b, _ in fm], [c["score"] for _, c in fm])
        tgt_m = [(b, c) for b, c in matched if c["domain"] in ("math", "multimodal", "tool_use")]
        if tgt_m:
            ci_by_panel["overall_target_3domain"] = _paired_bootstrap_ci([b["score"] for b, _ in tgt_m], [c["score"] for _, c in tgt_m])
        summary["paired_bootstrap_ci"] = ci_by_panel
    formal_recs = [r for r in records if r.get("domain") == "formal_papers"]
    if formal_recs:
        by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in formal_recs:
            det = r.get("details") or {}
            by_kind[str(r.get("kind") or det.get("kind") or "unknown")].append(r)
            by_fam[str(r.get("paper_family") or det.get("paper_family") or "unknown")].append(r)
        nf = len(formal_recs)
        fam_accs = {fam: round(sum(x["score"] for x in rs) / len(rs), 6) for fam, rs in sorted(by_fam.items())}
        summary["formal_breakdown"] = {
            "n": nf,
            "item_accuracy": round(sum(x["score"] for x in formal_recs) / nf, 6),
            "family_macro_accuracy": round(sum(fam_accs.values()) / max(1, len(fam_accs)), 6),
            "strict_unwrapped_accuracy": round(
                sum(1 for x in formal_recs if (x.get("details") or {}).get("strict_unwrapped_passed")) / nf, 6
            ),
            "kernel_extracted_accuracy": round(
                sum(1 for x in formal_recs if (x.get("details") or {}).get("kernel_extracted_passed")) / nf, 6
            ),
            "axiom_clean_rate": round(
                sum(1 for x in formal_recs if (x.get("details") or {}).get("axiom_clean")) / nf, 6
            ),
            "megatheorem_count": sum(1 for x in formal_recs if (x.get("details") or {}).get("includes_private_megatheorem")),
            "by_kind": {
                k: {
                    "n": len(rs),
                    "passed": sum(1 for x in rs if x.get("passed", x["score"] >= 0.5)),
                    "accuracy": round(sum(x["score"] for x in rs) / len(rs), 6),
                    "strict_unwrapped_accuracy": round(
                        sum(1 for x in rs if (x.get("details") or {}).get("strict_unwrapped_passed")) / len(rs), 6
                    ),
                }
                for k, rs in sorted(by_kind.items())
            },
            "by_family": {
                fam: {
                    "n": len(rs),
                    "passed": sum(1 for x in rs if x.get("passed", x["score"] >= 0.5)),
                    "accuracy": fam_accs[fam],
                }
                for fam, rs in sorted(by_fam.items())
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini Capability Ladder Evaluator")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--compare-baseline", type=str, default=None)
    parser.add_argument("--rlvr-dir", type=str, default=str(DEFAULT_RLVR_DIR))
    parser.add_argument("--eval-data-dir", type=str, default=str(DEFAULT_EVAL_DATA_DIR))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit-per-panel", type=int, default=0)
    parser.add_argument("--panels", type=str, default="")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-tool-turns", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tool-turn-max-new-tokens", type=int, default=512)
    parser.add_argument("--panel-max-new-tokens", type=str, default="", help="per-panel budgets, e.g. aime25=8192,ifeval=4096")
    parser.add_argument("--example-ids-file", type=str, default="", help="items to run: JSON list, JSON {id: max_new_tokens}, or one id per line")
    parser.add_argument("--workplace-mode", choices=("single_turn", "env"), default="single_turn")
    parser.add_argument("--workplace-max-steps", type=int, default=6)
    parser.add_argument("--workplace-turn-max-new-tokens", type=int, default=1536)
    parser.add_argument("--workplace-seq-budget", type=int, default=8192)
    parser.add_argument("--docmatix-grader", choices=("v1", "v2"), default="v1")
    parser.add_argument("--formal-eval-dir", type=str, default="")
    parser.add_argument("--formal-grader", choices=("kernel", "strict"), default="kernel")
    parser.add_argument("--mem-budget-gib", type=float, default=0.0, help="0 keeps the fixed prompt-length buckets")
    parser.add_argument("--mem-slot-gib", type=float, default=0.0)
    parser.add_argument("--mem-token-kib", type=float, default=0.0)
    parser.add_argument("--no-raw-output", action="store_true")
    parser.add_argument("--dist-timeout-min", type=int, default=60)
    args = parser.parse_args()

    panel_budgets = {k.strip(): int(v) for k, v in (kv.split("=") for kv in args.panel_max_new_tokens.split(",") if kv.strip())}
    example_ids: list[str] | dict[str, int] | None = None
    if args.example_ids_file:
        ids_text = Path(args.example_ids_file).read_text(encoding="utf-8")
        example_ids = json.loads(ids_text) if ids_text.lstrip()[:1] in ("[", "{") else ids_text.split()
    memory_model = None
    if args.mem_budget_gib > 0:
        if args.mem_slot_gib <= 0 or args.mem_token_kib <= 0:
            parser.error("--mem-budget-gib needs --mem-slot-gib and --mem-token-kib from a memory probe")
        memory_model = MemoryModel(args.mem_budget_gib, args.mem_slot_gib, args.mem_token_kib)
    workplace_params = None
    if args.workplace_mode == "env":
        workplace_params = GenParams(
            max_new_tokens=args.workplace_turn_max_new_tokens,
            seq_budget=args.workplace_seq_budget,
            tool_turn_max_new_tokens=args.workplace_turn_max_new_tokens,
            max_tool_turns=args.workplace_max_steps - 1,
        )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo", timeout=datetime.timedelta(minutes=args.dist_timeout_min))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    t0 = time.time()
    req_panels = [p.strip() for p in args.panels.split(",") if p.strip()] or None
    formal_dir = Path(args.formal_eval_dir) if args.formal_eval_dir else None
    need_lean = formal_dir is not None and (req_panels is None or any(p in FORMAL_PANELS for p in req_panels))
    check_graders(args.workplace_mode, require_lean=need_lean)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=False)
    items = build_eval_suite(
        tokenizer,
        mode=args.mode,
        rlvr_dir=Path(args.rlvr_dir),
        eval_data_dir=Path(args.eval_data_dir),
        seed=args.seed,
        limit_per_panel=args.limit_per_panel,
        panels=req_panels,
        workplace_mode=args.workplace_mode,
        example_ids=example_ids,
        formal_eval_dir=formal_dir,
    )
    shard_items = [it for idx, it in enumerate(items) if idx % world_size == rank]

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    cfg = NativeInkling2Config("inkling-2-mini", gradient_checkpointing=False, modality_router_sep=True)
    vcfg = NativeInkling2VisionConfig("vit-mini-23l", text_hidden_size=cfg.hidden_size, gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(dtype=dtype)
    load_inkling2_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    rank_shard_path = out_dir / f"per_item.rank{rank}.jsonl"
    local_records = _run_batch_generation(
        model,
        tokenizer,
        shard_items,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        max_tool_turns=args.max_tool_turns,
        device=device,
        rank_shard_path=rank_shard_path,
        rank=rank,
        tool_turn_max_new_tokens=args.tool_turn_max_new_tokens,
        panel_max_new_tokens=panel_budgets,
        workplace_params=workplace_params,
        memory_model=memory_model,
        docmatix_grader=args.docmatix_grader,
        formal_grader=args.formal_grader,
        save_raw_output=not args.no_raw_output,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        by_id: dict[str, dict[str, Any]] = {}
        for r in range(world_size):
            sp = out_dir / f"per_item.rank{r}.jsonl"
            if sp.is_file():
                for ln in sp.open(encoding="utf-8"):
                    if ln.strip():
                        rec = json.loads(ln)
                        by_id[rec["example_id"]] = rec
        if not by_id and world_size == 1:
            for rec in local_records:
                by_id[rec["example_id"]] = rec
        ordered_ids = [it["example_id"] for it in items]
        merged = [by_id[eid] for eid in ordered_ids if eid in by_id]
        assert len(merged) == len(items), f"Merged count {len(merged)} != expected {len(items)}"
        per_item_path = out_dir / "per_item.jsonl"
        with per_item_path.open("w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        base_path = None
        if args.compare_baseline:
            bp = Path(args.compare_baseline)
            base_path = bp / "per_item.jsonl" if bp.is_dir() else bp
        summary = summarize_records(merged, baseline_per_item_path=base_path)
        summary["checkpoint"] = args.checkpoint
        summary["mode"] = args.mode
        summary["config"] = {
            "max_new_tokens": args.max_new_tokens,
            "panel_max_new_tokens": panel_budgets,
            "tool_turn_max_new_tokens": args.tool_turn_max_new_tokens,
            "max_tool_turns": args.max_tool_turns,
            "workplace_mode": args.workplace_mode,
            "docmatix_grader": args.docmatix_grader,
            "example_ids_file": args.example_ids_file or None,
        }
        summary["elapsed_sec"] = round(time.time() - t0, 2)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for sp in out_dir.glob("per_item.rank*.jsonl"):
            sp.unlink(missing_ok=True)
        print(json.dumps(summary, indent=2), flush=True)

    if world_size > 1:
        dist.barrier()
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
