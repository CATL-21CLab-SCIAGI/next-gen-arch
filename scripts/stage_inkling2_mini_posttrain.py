#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import datasets as hfds
import matplotlib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from archlab.architectures.inkling2_vision import preprocess_inkling2_images  # noqa: E402
from archlab.data.inkling_posttrain_data import (  # noqa: E402
    build_generation_prompt,
    render_sft_conversation,
)
from archlab.evaluation.inkling_verifiers import (  # noqa: E402
    RUN_PYTHON_TOOL_SPEC,
    execute_sandboxed_python,
    verify_inkling_math,
)

MODEL_DIR = Path("/mnt/oss/models/Inkling-2-Mini")
SFT_DATASET_NAME = "inkling-2-mini-math-mm-tools-sft-v1"
RLVR_DATASET_NAME = "inkling-2-mini-math-mm-tools-rlvr-v1"
MAX_SEQ_LEN = 4096

ARC_PALETTE: list[tuple[int, int, int]] = [
    (18, 22, 31),     # 0 black/dark background
    (0, 116, 217),    # 1 blue
    (255, 65, 54),    # 2 red
    (46, 204, 64),    # 3 green
    (255, 220, 0),    # 4 yellow
    (170, 170, 170),  # 5 gray
    (240, 18, 190),   # 6 magenta
    (255, 133, 27),   # 7 orange
    (127, 219, 255),  # 8 cyan
    (135, 12, 37),    # 9 maroon
]


def _verify_oss_root() -> Path:
    layout_path = REPO_ROOT / ".runtime" / "storage-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    datasets_root = Path(layout.get("datasets_root") or (Path(layout["artifact_root"]) / "datasets"))
    if layout.get("require_actual_oss_mount", True):
        mounts = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
        oss_mounted = False
        for ln in mounts:
            parts = ln.split()
            if len(parts) >= 3 and parts[1].startswith("/mnt/oss") and "ossfs" in parts[2]:
                if str(datasets_root).startswith(parts[1]):
                    oss_mounted = True
                    break
        if not oss_mounted:
            raise RuntimeError(f"Refusing to stage datasets without actual ossfs mount for {datasets_root}")
    datasets_root.mkdir(parents=True, exist_ok=True)
    return datasets_root


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text_for_decontam(text: str) -> str:
    s = text.lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return " ".join(s.split())


class DecontamIndex:
    """Normalized question/prompt hash + 13-gram word index over held-out evaluation benchmarks."""

    def __init__(self, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size
        self.exact_hashes: set[str] = set()
        self.ngrams: set[str] = set()
        self.eval_texts_count = 0

    def add_text(self, text: str) -> None:
        norm = _normalize_text_for_decontam(text)
        if len(norm) < 24:
            return
        self.eval_texts_count += 1
        self.exact_hashes.add(hashlib.sha1(norm.encode("utf-8")).hexdigest())
        words = norm.split()
        if len(words) >= self.ngram_size:
            for i in range(0, len(words) - self.ngram_size + 1, 2):
                gram = " ".join(words[i : i + self.ngram_size])
                self.ngrams.add(hashlib.sha1(gram.encode("utf-8")).hexdigest())

    def is_contaminated(self, text: str) -> bool:
        norm = _normalize_text_for_decontam(text)
        if not norm:
            return False
        if hashlib.sha1(norm.encode("utf-8")).hexdigest() in self.exact_hashes:
            return True
        words = norm.split()
        if len(words) >= self.ngram_size:
            for i in range(len(words) - self.ngram_size + 1):
                gram = " ".join(words[i : i + self.ngram_size])
                if hashlib.sha1(gram.encode("utf-8")).hexdigest() in self.ngrams:
                    return True
        return False


def _build_decontam_index() -> DecontamIndex:
    idx = DecontamIndex(ngram_size=13)
    eval_specs = [
        ("gsm8k", "main", "test", "question"),
        ("math", "default", "test", "problem"),
        ("aime25", "default", None, "problem"),
        ("aime26", "default", None, "problem"),
        ("hmmt_feb_25", "default", None, "problem"),
        ("gpqa_diamond", "default", "test", "question"),
        ("mbpp", "full", "test", "text"),
        ("ifeval", "default", "train", "prompt"),
    ]
    for name, sub, split, col in eval_specs:
        ds = hfds.load_from_disk(f"/mnt/oss/eval_data/hf_datasets/{name}/{sub}")
        d = ds[split] if (split and hasattr(ds, "keys")) else ds
        for row in d:
            val = row.get(col)
            if isinstance(val, str):
                idx.add_text(val)
    return idx


def _render_arc_image(
    train_pairs: list[dict[str, Any]],
    test_input: list[list[int]],
    out_path: Path,
) -> tuple[int, int]:
    """Render ARC-AGI train examples + test input as a crisp labeled high-contrast PNG."""
    n_ex = min(len(train_pairs), 4)
    panel_rows = n_ex + 1
    tile = 220
    pad = 24
    header_h = 28
    width = 2 * tile + 3 * pad
    height = panel_rows * (tile + header_h + pad // 2) + pad
    # Snap height/width softly up to multiples of 40 so zero visual pixels clip on cell borders.
    width = ((width + 39) // 40) * 40
    height = ((height + 39) // 40) * 40

    img = Image.new("RGB", (width, height), (24, 28, 36))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    def draw_grid(grid: list[list[int]], x0: int, y0: int, box_size: int, title: str) -> None:
        draw.text((x0, y0), title, fill=(235, 240, 245), font=font)
        rows = len(grid)
        cols = len(grid[0]) if rows else 1
        cell = max(6, min(box_size // max(rows, cols, 1), 32))
        gx0 = x0
        gy0 = y0 + header_h
        gw, gh = cols * cell, rows * cell
        draw.rectangle([gx0 - 2, gy0 - 2, gx0 + gw + 1, gy0 + gh + 1], outline=(180, 190, 205), width=2)
        for r in range(rows):
            for c in range(cols):
                val = int(grid[r][c]) % 10
                rgb = ARC_PALETTE[val]
                x1, y1 = gx0 + c * cell, gy0 + r * cell
                draw.rectangle([x1, y1, x1 + cell - 2, y1 + cell - 2], fill=rgb, outline=(45, 52, 66))

    y_cur = pad // 2
    for idx in range(n_ex):
        pair = train_pairs[idx]
        draw_grid(pair["input"], pad, y_cur, tile - 16, f"Train {idx + 1} Input ({len(pair['input'])}x{len(pair['input'][0])})")
        draw_grid(pair["output"], 2 * pad + tile, y_cur, tile - 16, f"Train {idx + 1} Output ({len(pair['output'])}x{len(pair['output'][0])})")
        y_cur += tile + header_h + pad // 2

    draw_grid(test_input, pad, y_cur, tile - 16, f"Test Input ({len(test_input)}x{len(test_input[0])})")
    draw.rectangle([2 * pad + tile, y_cur + header_h, 2 * pad + 2 * tile - 20, y_cur + tile], outline=(100, 116, 139), width=2)
    draw.text((2 * pad + tile + 14, y_cur + header_h + 18), "Predict Test Output\nGrid Digits 0..9", fill=(220, 226, 234), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return img.size


def _image_tokens_meta(img_path: Path) -> tuple[list[int], int]:
    with Image.open(img_path) as im:
        _, grid = preprocess_inkling2_images([im], cell_size=40, pad_mode="inkling2")
    g_list = [int(x) for x in grid[0].tolist()]
    return g_list, int(grid[0].prod().item())


def _generate_math_tir_items(
    n_train: int, n_val: int, n_rl: int, seed: int = 20261205
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate diverse exact multi-step math problems with genuine sandboxed Python execution."""
    rng = random.Random(seed)
    total = n_train + n_val + n_rl
    specs: list[tuple[str, str, str, str]] = []

    families = [
        "mod_sum",
        "binomial_mod",
        "diophantine",
        "recurrence",
        "det_trace",
        "divisor_prod",
        "weighted_series",
        "prob_frac",
    ]
    for idx in range(total):
        fam = families[idx % len(families)]
        if fam == "mod_sum":
            a = rng.randint(17, 65)
            b = rng.randint(3, 19)
            n = rng.randint(45, 160)
            m = rng.choice([97, 101, 103, 107, 109, 113, 127])
            q = f"Compute the remainder when $\\sum_{{k=1}}^{{{n}}} (k^{{{b}}} + {a}k)$ is divided by ${m}$. Put your final answer inside \\boxed{{}}."
            code = f"s = sum((pow(k, {b}, {m}) + {a} * k) % {m} for k in range(1, {n} + 1)) % {m}\nprint(s)"
            reason = f"Evaluating partial powers up to k={n} mod {m} manually is error-prone; use run_python to sum modulo {m}."
        elif fam == "binomial_mod":
            n = rng.randint(24, 52)
            m = rng.choice([1009, 1013, 1019, 1021])
            c = rng.randint(2, 7)
            q = f"Let $S = \\sum_{{k=0}}^{{{n}}} \\binom{{{n}}}{{k}} \\cdot {c}^k \\cdot (k^2 + 1)$. Find $S \\bmod {m}$. Put your final answer inside \\boxed{{}}."
            code = f"import math\ns = sum(math.comb({n}, k) * ({c}**k) * (k*k + 1) for k in range({n} + 1))\nprint(s % {m})"
            reason = f"We can evaluate exact binomial weighted sums up to n={n} modulo {m} using math.comb in Python."
        elif fam == "diophantine":
            a = rng.randint(7, 23)
            b = rng.randint(9, 29)
            rhs = rng.randint(600, 2400)
            q = f"How many pairs of positive integers $(x, y)$ satisfy ${a}x + {b}y \\le {rhs}$ with $x + y$ divisible by 3? Put your final answer inside \\boxed{{}}."
            code = f"cnt = 0\nfor x in range(1, {rhs} // {a} + 1):\n    max_y = ({rhs} - {a} * x) // {b}\n    for y in range(1, max_y + 1):\n        if (x + y) % 3 == 0:\n            cnt += 1\nprint(cnt)"
            reason = "Iterate over positive integers x up to the bound and count valid positive y where x+y is divisible by 3."
        elif fam == "recurrence":
            c1 = rng.randint(2, 5)
            c2 = rng.randint(-3, 4)
            if c2 == 0:
                c2 = 2
            n = rng.randint(14, 24)
            m = rng.choice([10007, 10009, 9973])
            a0, a1 = rng.randint(1, 5), rng.randint(2, 7)
            q = f"A sequence satisfies $a_0 = {a0}, a_1 = {a1}$, and $a_n = {c1} a_{{n-1}} + ({c2}) a_{{n-2}} + n$ for $n \\ge 2$. Compute $a_{{{n}}} \\bmod {m}$. Put your final answer inside \\boxed{{}}."
            code = f"a, b = {a0}, {a1}\nfor n in range(2, {n} + 1):\n    a, b = b, ({c1} * b + ({c2}) * a + n) % {m}\nprint(b % {m})"
            reason = "Unroll the linear recurrence modulo m step by step in Python to avoid arithmetic slips."
        elif fam == "det_trace":
            v = [rng.randint(-5, 8) for _ in range(9)]
            q = f"Compute the determinant of $A^2 + A$ where $A = \\begin{{pmatrix}} {v[0]} & {v[1]} & {v[2]} \\\\ {v[3]} & {v[4]} & {v[5]} \\\\ {v[6]} & {v[7]} & {v[8]} \\end{{pmatrix}}$. Put your final exact integer answer inside \\boxed{{}}."
            code = (
                f"import sympy as sp\nA = sp.Matrix([[{v[0]}, {v[1]}, {v[2]}], [{v[3]}, {v[4]}, {v[5]}], [{v[6]}, {v[7]}, {v[8]}]])\n"
                "B = A * A + A\nprint(int(B.det()))"
            )
            reason = "Compute B = A^2 + A and its exact determinant via sympy.Matrix."
        elif fam == "divisor_prod":
            lo = rng.randint(100, 400)
            hi = lo + rng.randint(180, 450)
            target_d = rng.choice([6, 8, 12])
            q = f"Find the sum of all integers $n$ in $[{lo}, {hi}]$ that have exactly {target_d} positive divisors. Put your final answer inside \\boxed{{}}."
            code = (
                f"import sympy as sp\nans = sum(n for n in range({lo}, {hi} + 1) if sp.divisor_count(n) == {target_d})\nprint(ans)"
            )
            reason = f"Count divisors cleanly across [{lo}, {hi}] using sympy.divisor_count and sum matches."
        elif fam == "weighted_series":
            n = rng.randint(10, 22)
            a = rng.randint(1, 4)
            q = f"Evaluate the exact reduced fraction $\\sum_{{k=1}}^{{{n}}} \\frac{{k}}{{k^2 + {a}}}$. Write your answer as `p/q` inside \\boxed{{}}."
            code = f"from fractions import Fraction\ns = sum(Fraction(k, k*k + {a}) for k in range(1, {n} + 1))\nprint(f'{{s.numerator}}/{{s.denominator}}' if s.denominator != 1 else str(s.numerator))"
            reason = "Sum rational terms exactly with fractions.Fraction."
        else:  # prob_frac
            n = rng.randint(12, 22)
            r = rng.randint(4, 9)
            b = rng.randint(4, 9)
            k = rng.randint(3, 6)
            q = f"An urn holds {r} red and {b} blue balls. You draw {k} balls without replacement. What is the exact probability (reduced fraction) that at least 2 are red? Put `p/q` inside \\boxed{{}}."
            code = (
                "from fractions import Fraction\nimport math\n"
                f"tot = math.comb({r + b}, {k})\n"
                f"bad = math.comb({b}, {k}) + ({r} * math.comb({b}, {k - 1}) if {k - 1} <= {b} else 0)\n"
                "p = Fraction(tot - bad, tot)\n"
                "print(f'{p.numerator}/{p.denominator}' if p.denominator != 1 else str(p.numerator))"
            )
            reason = "Compute complementary hypergeometric probability with exact integer combinations."
        specs.append((fam, q, code, reason))

    def _run(spec: tuple[str, str, str, str]) -> dict[str, Any] | None:
        fam, q, code, reason = spec
        res = execute_sandboxed_python(code, timeout_s=3.5)
        if not res["ok"]:
            return None
        out = res["stdout"].strip()
        if not out:
            return None
        return {"family": fam, "question": q, "code": code, "stdout": out, "reason": reason, "answer": out.splitlines()[-1].strip()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = [r for r in pool.map(_run, specs) if r is not None]

    train_rows = results[:n_train]
    val_rows = results[n_train : n_train + n_val]
    rl_rows = results[n_train + n_val : n_train + n_val + n_rl]
    return train_rows, val_rows, rl_rows


def _generate_chart_visual_math(
    out_dir: Path,
    *,
    count: int,
    seed: int,
    split_tag: str,
    tir_fraction: float,
) -> list[dict[str, Any]]:
    """Generate high-contrast Chart/Table/Geometry Visual Math PNGs and verified QA (optionally + run_python TIR)."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    # Disjoint label pools for train/rl vs eval
    if "eval" in split_tag:
        cats_pool = [
            ["Northgate", "Solstice", "Boreal", "Meridian", "Halcyon"],
            ["Argon", "Krypton", "Xenon", "Neon", "Helium"],
            ["Site A", "Site B", "Site C", "Site D"],
        ]
        colors = ["#1d4ed8", "#0f766e", "#b45309", "#7e22ce"]
    else:
        cats_pool = [
            ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
            ["Q1", "Q2", "Q3", "Q4", "Q5"],
            ["Unit 1", "Unit 2", "Unit 3", "Unit 4"],
        ]
        colors = ["#2563eb", "#059669", "#d97706", "#9333ea"]

    tir_tasks: list[tuple[int, dict[str, Any]]] = []
    for idx in range(count):
        kind = ["bar", "grouped_bar", "line", "table", "geom"][idx % 5]
        img_rel = f"images/{split_tag}/chart_{idx:05d}.png"
        img_path = out_dir / img_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        use_tir = (idx / max(1, count)) < tir_fraction

        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=125)  # 800 x 600 exact -> 20 x 15 = 300 visual tokens
        fig.patch.set_facecolor("white")

        if kind == "bar":
            cats = rng.choice(cats_pool)
            vals = [rng.randint(18, 96) for _ in cats]
            bars = ax.bar(cats, vals, color=colors[idx % len(colors)], edgecolor="#111827", linewidth=1.0)
            for b_rect, val in zip(bars, vals):
                ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, val + 1.5, str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
            ax.set_ylim(0, max(vals) * 1.18)
            ax.set_title(f"Monthly Throughput ({split_tag.upper()} #{idx})", fontsize=12, fontweight="bold")
            ax.set_ylabel("Units", fontsize=10)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            sorted_v = sorted(vals, reverse=True)
            if use_tir:
                # Percentage difference or exact mean of top 3
                question = "Read the values from the bar chart and compute the percentage (to 2 decimal places) that the highest bar contributes to the total across all bars. Use run_python if helpful and put your final answer inside \\boxed{}."
                ans_val = round(100.0 * max(vals) / sum(vals), 2)
                code = f"vals = {vals}\npct = 100.0 * max(vals) / sum(vals)\nprint(f'{{pct:.2f}}')"
                reason = f"Reading the bars gives {vals}. Use Python to compute 100 * max(vals) / sum(vals)."
            else:
                question = "From the bar chart, what is the sum of the two largest bar values? Put your exact answer inside \\boxed{}."
                ans_val = sorted_v[0] + sorted_v[1]
                code = ""
                reason = f"Reading all bars {dict(zip(cats, vals))}, the two highest values are {sorted_v[0]} and {sorted_v[1]}, summing to {ans_val}."

        elif kind == "grouped_bar":
            cats = ["2022", "2023", "2024", "2025"]
            a_vals = [rng.randint(20, 80) for _ in cats]
            b_vals = [rng.randint(25, 95) for _ in cats]
            x = np.arange(len(cats))
            w = 0.35
            r1 = ax.bar(x - w / 2, a_vals, w, label="Series A", color="#2563eb", edgecolor="#111827")
            r2 = ax.bar(x + w / 2, b_vals, w, label="Series B", color="#ea580c", edgecolor="#111827")
            for rect, v in list(zip(r1, a_vals)) + list(zip(r2, b_vals)):
                ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.5, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_xticks(x, cats)
            ax.set_ylim(0, max(a_vals + b_vals) * 1.22)
            ax.legend(frameon=True)
            ax.set_title("Annual Series A vs Series B Comparison", fontsize=12, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            diffs = [b - a for a, b in zip(a_vals, b_vals)]
            if use_tir:
                question = "From the grouped bar chart, compute the average absolute gap |Series B - Series A| across all four years (to 2 decimal places). Put your answer inside \\boxed{}."
                ans_val = round(sum(abs(d) for d in diffs) / len(diffs), 2)
                code = f"a = {a_vals}\nb = {b_vals}\ngap = sum(abs(x - y) for x, y in zip(a, b)) / len(a)\nprint(f'{{gap:.2f}}')"
                reason = f"Series A={a_vals}, Series B={b_vals}. Compute mean |B-A| in Python."
            else:
                question = "In the grouped bar chart, what is the maximum net difference (Series B minus Series A) in any single year? Put your answer inside \\boxed{}."
                ans_val = max(diffs)
                code = ""
                reason = f"The yearly (B - A) differences are {diffs}; the maximum is {ans_val}."

        elif kind == "line":
            xs = [1, 2, 3, 4, 5, 6]
            ys = [rng.randint(15, 85) for _ in xs]
            ax.plot(xs, ys, marker="o", linewidth=2.5, markersize=7, color="#0f766e")
            for xv, yv in zip(xs, ys):
                ax.annotate(str(yv), (xv, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10, fontweight="bold")
            ax.set_xticks(xs, [f"T{t}" for t in xs])
            ax.set_ylim(0, max(ys) * 1.2)
            ax.set_title("Sensor Trajectory Over Time", fontsize=12, fontweight="bold")
            ax.set_ylabel("Reading", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            if use_tir:
                question = "From the line chart, compute the percentage change from T1 to T6 (round to 2 decimal places). Put your answer inside \\boxed{}."
                ans_val = round(100.0 * (ys[-1] - ys[0]) / ys[0], 2)
                code = f"y0, y1 = {ys[0]}, {ys[-1]}\nprint(f'{{100.0 * (y1 - y0) / y0:.2f}}')"
                reason = f"From T1={ys[0]} to T6={ys[-1]}, compute exact percentage change in Python."
            else:
                question = "What is the range (maximum value minus minimum value) shown in the line chart? Put your exact answer inside \\boxed{}."
                ans_val = max(ys) - min(ys)
                code = ""
                reason = f"Values are {ys}; max={max(ys)}, min={min(ys)}, range={ans_val}."

        elif kind == "table":
            ax.axis("off")
            rows_lbl = ["Batch 1", "Batch 2", "Batch 3", "Batch 4"]
            qtys = [rng.randint(4, 15) for _ in rows_lbl]
            prices = [rng.randint(12, 48) for _ in rows_lbl]
            discs = [rng.choice([0, 5, 10, 15]) for _ in rows_lbl]
            cell_txt = [
                [lbl, str(q), f"${p}", f"{d}%"] for lbl, q, p, d in zip(rows_lbl, qtys, prices, discs)
            ]
            tbl = ax.table(
                cellText=cell_txt,
                colLabels=["Item", "Qty", "Unit Price", "Discount"],
                loc="center",
                cellLoc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(11)
            tbl.scale(1.15, 2.0)
            ax.set_title("Order Invoice Summary Table", fontsize=12, fontweight="bold", pad=12)
            if use_tir:
                question = "Read the table and calculate the total net invoice cost after each row's discount: sum(Qty * Unit Price * (1 - Discount/100)) rounded to 2 decimal places. Put your answer inside \\boxed{}."
                total_net = round(sum(q * p * (1.0 - d / 100.0) for q, p, d in zip(qtys, prices, discs)), 2)
                ans_val = total_net
                code = (
                    f"rows = {list(zip(qtys, prices, discs))}\n"
                    "tot = sum(q * p * (1.0 - d / 100.0) for q, p, d in rows)\n"
                    "print(f'{tot:.2f}')"
                )
                reason = f"Read (Qty, Unit Price, Discount%) rows={list(zip(qtys, prices, discs))} and evaluate net total in Python."
            else:
                question = "Using the table, what is the gross subtotal (sum of Qty * Unit Price before discounts)? Put your exact integer answer inside \\boxed{}."
                ans_val = sum(q * p for q, p in zip(qtys, prices))
                code = ""
                reason = f"Sum Qty*Price = {sum(q*p for q, p in zip(qtys, prices))}."

        else:  # geom: triangle with labeled integer vertex coordinates
            x1, y1 = rng.randint(1, 4), rng.randint(1, 4)
            x2, y2 = x1 + rng.randint(3, 6), y1 + rng.randint(-1, 3)
            x3, y3 = x1 + rng.randint(1, 5), y1 + rng.randint(3, 6)
            pts_x = [x1, x2, x3, x1]
            pts_y = [y1, y2, y3, y1]
            ax.plot(pts_x, pts_y, "-o", linewidth=2.2, markersize=7, color="#7e22ce")
            ax.fill(pts_x[:-1], pts_y[:-1], alpha=0.15, color="#7e22ce")
            for lbl, (px, py) in [("A", (x1, y1)), ("B", (x2, y2)), ("C", (x3, y3))]:
                ax.annotate(f"{lbl}({px},{py})", (px, py), textcoords="offset points", xytext=(6, 6), fontsize=10, fontweight="bold")
            ax.set_xlim(min(pts_x) - 1, max(pts_x) + 2)
            ax.set_ylim(min(pts_y) - 1, max(pts_y) + 2)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.set_title("Coordinate Triangle ABC", fontsize=12, fontweight="bold")
            twice_area = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
            if twice_area == 0:
                x3 += 1
                y3 += 2
                twice_area = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
            if use_tir:
                question = "Read the coordinates of A, B, and C from the plot and compute the perimeter of triangle ABC to 2 decimal places. Put your final answer inside \\boxed{}."
                perim = round(
                    math.hypot(x2 - x1, y2 - y1) + math.hypot(x3 - x2, y3 - y2) + math.hypot(x1 - x3, y1 - y3),
                    2,
                )
                ans_val = perim
                code = (
                    f"import math\nA, B, C = ({x1},{y1}), ({x2},{y2}), ({x3},{y3})\n"
                    "p = math.dist(A, B) + math.dist(B, C) + math.dist(C, A)\nprint(f'{p:.2f}')"
                )
                reason = f"Vertices read from figure: A=({x1},{y1}), B=({x2},{y2}), C=({x3},{y3}). Compute perimeter in Python."
            else:
                question = "Read vertices A, B, and C from the figure and compute twice the area of triangle ABC (2 * Area). Put your exact integer answer inside \\boxed{}."
                ans_val = twice_area
                code = ""
                reason = f"By the shoelace formula on A=({x1},{y1}), B=({x2},{y2}), C=({x3},{y3}), 2*Area = {twice_area}."

        fig.tight_layout()
        fig.savefig(img_path, format="PNG")
        plt.close(fig)

        grid_list, n_vis = _image_tokens_meta(img_path)
        entry = {
            "idx": idx,
            "kind": kind,
            "image_rel": img_rel,
            "image_grid_thw": [grid_list],
            "image_token_counts": [n_vis],
            "question": question,
            "answer": str(ans_val),
            "use_tir": use_tir,
            "code": code,
            "reason": reason,
        }
        items.append(entry)
        if use_tir and code:
            tir_tasks.append((len(items) - 1, entry))

    if tir_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(execute_sandboxed_python, it["code"], timeout_s=3.5): pos for pos, it in tir_tasks}
            for fut, pos in futs.items():
                res = fut.result()
                items[pos]["stdout"] = res["stdout"].strip() if res["ok"] else items[pos]["answer"]
                if res["ok"] and res["stdout"].strip():
                    items[pos]["answer"] = res["stdout"].strip().splitlines()[-1].strip()
    return items


def _responses_to_chat_messages(
    input_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Convert OpenAI Responses API history (`function_call` / `function_call_output` / `reasoning`) to chat messages."""
    msgs: list[dict[str, Any]] = []
    pending_reasoning: str = ""
    pending_calls: list[dict[str, Any]] = []

    def _flush_assistant_text(content_text: str = "") -> None:
        nonlocal pending_reasoning, pending_calls
        if pending_calls or pending_reasoning or content_text:
            m: dict[str, Any] = {"role": "assistant", "content": content_text}
            if pending_reasoning:
                m["reasoning_content"] = pending_reasoning
            if pending_calls:
                m["tool_calls"] = pending_calls
            msgs.append(m)
            pending_reasoning = ""
            pending_calls = []

    call_idx = 0
    for item in input_items:
        role = item.get("role")
        itype = item.get("type")
        if role in ("system", "user"):
            _flush_assistant_text()
            msgs.append({"role": role, "content": str(item.get("content") or "")})
        elif itype == "reasoning":
            parts = item.get("summary") or []
            pending_reasoning = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        elif itype == "message" or role == "assistant":
            raw_c = item.get("content")
            txt = ""
            if isinstance(raw_c, str):
                s = raw_c.strip()
                if s.startswith("[") and "'text':" in s:
                    try:
                        parsed_c = ast.literal_eval(s)
                        txt = "".join(str(x.get("text") or "") for x in parsed_c if isinstance(x, dict))
                    except Exception:
                        txt = raw_c
                else:
                    txt = raw_c
            elif isinstance(raw_c, list):
                txt = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x) for x in raw_c)
            _flush_assistant_text(txt)
        elif itype == "function_call":
            cid = str(item.get("call_id") or item.get("id") or f"resp_call_{call_idx}")
            call_idx += 1
            pending_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": str(item.get("name") or ""), "arguments": item.get("arguments") or {}},
                }
            )
            _flush_assistant_text("")
        elif itype == "function_call_output":
            _flush_assistant_text("")
            cid = str(item.get("call_id") or "")
            msgs.append({"role": "tool", "tool_call_id": cid, "content": str(item.get("output") or "")})

    _flush_assistant_text("")
    return msgs, len(msgs)


def _split_deepmath_solution(sol: str, final_answer: str) -> tuple[str, str] | None:
    if not sol or not final_answer:
        return None
    s = sol.strip()
    if r"\boxed{" not in s:
        return None
    if len(s) > 13000:
        return None
    # Split off the final sentence/paragraph containing the last \boxed{} into final text.
    box_idx = s.rfind(r"\boxed{")
    split_pos = s.rfind("\n\n", 0, box_idx)
    if split_pos < 0:
        split_pos = max(0, box_idx - 80)
    thinking = s[:split_pos].strip()
    final_part = s[split_pos:].strip()
    if not verify_inkling_math(final_part, final_answer).passed:
        final_part = f"Therefore, the final answer is \\boxed{{{final_answer}}}."
    if not thinking:
        thinking = s[:box_idx].strip()
    return thinking, final_part


def _collect_tool_rl_and_eval(
    tokenizer: Any,
    decontam: DecontamIndex,
    *,
    rl_limit: int = 800,
    funccall_eval_limit: int = 200,
    workplace_eval_limit: int = 150,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    func_eval_panel: list[dict[str, Any]] = []
    func_rl_rows: list[dict[str, Any]] = []
    pivot_rows = [json.loads(ln) for ln in open("/mnt/oss/xiezheng/data_raw/Nemotron-RL-Agentic-Function-Calling-Pivot-v1/train.jsonl")]
    all_traj_ids = sorted({str(r.get("trajectory_id")) for r in pivot_rows})
    n_holdout_traj = max(1, len(all_traj_ids) // 8)
    eval_traj_ids = set(all_traj_ids[-n_holdout_traj:])
    for idx, row in enumerate(pivot_rows):
        if len(func_eval_panel) >= funccall_eval_limit and len(func_rl_rows) >= rl_limit:
            break
        rcp = row.get("responses_create_params") or {}
        msgs, _ = _responses_to_chat_messages(rcp.get("input") or [])
        tools = rcp.get("tools") or []
        exp = row.get("expected_action") or {}
        if not msgs:
            continue
        if exp.get("type") == "message":
            expected_calls: list[dict[str, Any]] = []
        elif exp.get("type") == "function_call":
            expected_calls = [{"name": exp.get("name"), "arguments": exp.get("arguments") or "{}"}]
        else:
            continue
        try:
            prompt = build_generation_prompt(tokenizer, msgs, tools=tools)
        except Exception:
            continue
        if len(prompt["input_ids"]) > 3072:
            continue
        tid_str = str(row.get("trajectory_id"))
        rec = {
            "example_id": f"pivot_{tid_str}_{idx}",
            "verifier_type": "function_call",
            "messages": msgs,
            "tools": tools,
            "image_paths": [],
            "image_grid_thw": [],
            "image_token_counts": [],
            "prompt_input_ids": prompt["input_ids"],
            "ground_truth": expected_calls,
        }
        if tid_str in eval_traj_ids and len(func_eval_panel) < funccall_eval_limit:
            rec["panel"] = "nemotron_funccall_eval"
            func_eval_panel.append(rec)
            decontam.add_text(str(msgs[-1].get("content") or ""))
        elif tid_str not in eval_traj_ids and len(func_rl_rows) < rl_limit:
            rec["domain"] = "tool_use"
            func_rl_rows.append(rec)

    workplace_eval_panel: list[dict[str, Any]] = []
    with open("/mnt/oss/xiezheng/data_raw/Nemotron-RL-agent-workplace_assistant/validation.jsonl") as f:
        for idx, line in enumerate(f):
            if len(workplace_eval_panel) >= workplace_eval_limit:
                break
            row = json.loads(line)
            rcp = row.get("responses_create_params") or {}
            msgs, _ = _responses_to_chat_messages(rcp.get("input") or [])
            tools = rcp.get("tools") or []
            try:
                prompt = build_generation_prompt(tokenizer, msgs, tools=tools)
            except Exception:
                continue
            if len(prompt["input_ids"]) > 6656:
                continue
            workplace_eval_panel.append(
                {
                    "example_id": f"workplace_val_{row.get('id', idx)}",
                    "panel": "workplace_27tool_eval",
                    "verifier_type": "function_call",
                    "messages": msgs,
                    "tools": tools,
                    "image_paths": [],
                    "image_grid_thw": [],
                    "image_token_counts": [],
                    "prompt_input_ids": prompt["input_ids"],
                    "ground_truth": row.get("ground_truth") or [],
                }
            )
            decontam.add_text(str(msgs[-1].get("content") or ""))
    return func_rl_rows, func_eval_panel, workplace_eval_panel


def _build_sft_v2(datasets_root: Path, tokenizer: Any) -> None:
    """Build concise, length-balanced SFT v2 dataset reusing sft-v1 rendered PNGs without duplication."""
    sft_v1_dir = datasets_root / SFT_DATASET_NAME
    sft_v2_dir = datasets_root / "inkling-2-mini-math-mm-tools-sft-v2"
    sft_v2_dir.mkdir(parents=True, exist_ok=True)
    assert (sft_v1_dir / "train.jsonl").is_file() and (sft_v1_dir / "val.jsonl").is_file(), (
        f"Missing sft-v1 jsonl under {sft_v1_dir}"
    )

    decontam = _build_decontam_index()
    stats: dict[str, int] = Counter()
    seen_sft_prompts: set[str] = set()
    sft_v2_train: list[dict[str, Any]] = []
    sft_v2_val: list[dict[str, Any]] = []

    def _rewrite_and_verify_images(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        new_paths: list[str] = []
        for rel in row.get("image_paths") or []:
            if rel.startswith("images/"):
                new_rel = f"../{SFT_DATASET_NAME}/{rel}"
            else:
                new_rel = rel
            resolved = (sft_v2_dir / new_rel).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"Missing sft-v1 image referenced by sft-v2: {resolved}")
            new_paths.append(new_rel)
        out["image_paths"] = new_paths
        return out

    # 1. Concise <think>...</think> plain-text anchors from Nemotron-Cascade-2-SFT-Data
    print("[sft-v2 1/2] Collecting concise math_reasoning & general_retention rows from Nemotron-Cascade-2-SFT-Data ...")
    cascade_root = Path("/mnt/oss/xiezheng/data_raw/Nemotron-Cascade-2-SFT-Data")
    cascade_specs = [
        ("math/math_notool.jsonl", "math_reasoning", "Nemotron-Cascade-2-SFT-Data/math_notool", 500, 30),
        ("science/science.jsonl", "general_retention", "Nemotron-Cascade-2-SFT-Data/science", 250, 15),
        ("instruction_following/instruction_following.jsonl", "general_retention", "Nemotron-Cascade-2-SFT-Data/instruction_following", 250, 15),
    ]
    for rel_file, category, source_name, n_train_target, n_val_target in cascade_specs:
        collected = 0
        target_total = n_train_target + n_val_target
        with (cascade_root / rel_file).open(encoding="utf-8") as cf:
            for ln in cf:
                if collected >= target_total:
                    break
                if len(ln) > 4800:
                    stats[f"cascade_{category}_line_gt4800_skipped"] += 1
                    continue
                row = json.loads(ln)
                filtered = [m for m in (row.get("messages") or []) if m.get("role") in ("user", "assistant")]
                if len(filtered) != 2 or filtered[0].get("role") != "user" or filtered[1].get("role") != "assistant":
                    continue
                user_content = str(filtered[0].get("content") or "").strip()
                asst_content = str(filtered[1].get("content") or "")
                if not user_content or "<think>" not in asst_content or "</think>" not in asst_content:
                    continue
                thinking = asst_content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
                final_ans = asst_content.split("</think>", 1)[1].strip()
                if (
                    not thinking
                    or not final_ans
                    or "<think>" in thinking
                    or "</think>" in thinking
                    or "<think>" in final_ans
                    or "</think>" in final_ans
                ):
                    continue
                if decontam.is_contaminated(user_content):
                    stats[f"cascade_{category}_decontam_dropped"] += 1
                    continue
                key_hash = hashlib.sha1(_normalize_text_for_decontam(user_content).encode()).hexdigest()
                if key_hash in seen_sft_prompts:
                    continue
                msgs = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "reasoning_content": thinking, "content": final_ans},
                ]
                try:
                    rendered = render_sft_conversation(
                        tokenizer,
                        msgs,
                        tools=None,
                        image_token_counts=None,
                        reasoning_effort=0.9,
                        max_seq_len=MAX_SEQ_LEN,
                    )
                except Exception:
                    stats[f"cascade_{category}_render_rejected"] += 1
                    continue
                sup_toks = int(rendered["supervised_tokens"])
                if rendered["over_budget"] or sup_toks < 100 or sup_toks > 750:
                    stats[f"cascade_{category}_length_filtered"] += 1
                    continue
                seen_sft_prompts.add(key_hash)
                rec = {
                    "example_id": f"cascade_{source_name.rsplit('/', 1)[-1]}_{collected}",
                    "category": category,
                    "source": source_name,
                    "input_ids": rendered["input_ids"],
                    "loss_mask": rendered["loss_mask"],
                    "seq_len": rendered["seq_len"],
                    "supervised_tokens": sup_toks,
                    "image_paths": [],
                    "image_grid_thw": [],
                }
                if collected < n_train_target:
                    sft_v2_train.append(rec)
                else:
                    sft_v2_val.append(rec)
                collected += 1
                stats[f"cascade_{source_name.rsplit('/', 1)[-1]}_kept"] += 1

    # 2. Filter & rebalance remaining categories from sft-v1/{train,val}.jsonl
    print("[sft-v2 2/2] Filtering math_tir, multi-turn chart_tir, visual_arc_agi, docmatix_vqa, and concise tool_use ...")
    for split_name, dst_list in (("train", sft_v2_train), ("val", sft_v2_val)):
        tool_src_counts: dict[str, int] = Counter()
        tool_total_val = 0
        for ln in (sft_v1_dir / f"{split_name}.jsonl").open(encoding="utf-8"):
            row = json.loads(ln)
            cat = row.get("category")
            src = str(row.get("source") or "")
            sup = int(row.get("supervised_tokens") or 0)
            if cat == "math_tir":
                if sup <= 750:
                    dst_list.append(_rewrite_and_verify_images(row))
                    stats[f"{split_name}_math_tir_kept"] += 1
                else:
                    stats[f"{split_name}_math_tir_dropped"] += 1
            elif cat == "chart_visual_math":
                # Keep multi-turn chart_tir (>=2 <|content_model_end_sampling|> ids 200006); drop 1-turn chart_direct
                if list(row.get("input_ids") or []).count(200006) >= 2 and sup <= 900:
                    dst_list.append(_rewrite_and_verify_images(row))
                    stats[f"{split_name}_chart_tir_kept"] += 1
                else:
                    stats[f"{split_name}_chart_direct_dropped"] += 1
            elif cat in ("visual_arc_agi", "docmatix_vqa"):
                if sup <= 900:
                    dst_list.append(_rewrite_and_verify_images(row))
                    stats[f"{split_name}_{cat}_kept"] += 1
                else:
                    stats[f"{split_name}_{cat}_dropped"] += 1
            elif cat == "tool_use":
                if sup > 900:
                    stats[f"{split_name}_tool_over900_dropped"] += 1
                    continue
                if split_name == "train":
                    if tool_src_counts[src] < 1200:
                        tool_src_counts[src] += 1
                        dst_list.append(_rewrite_and_verify_images(row))
                        stats[f"{split_name}_tool_kept"] += 1
                else:
                    if tool_total_val < 100 and tool_src_counts[src] < 50:
                        tool_src_counts[src] += 1
                        tool_total_val += 1
                        dst_list.append(_rewrite_and_verify_images(row))
                        stats[f"{split_name}_tool_kept"] += 1

    assert sft_v2_train and sft_v2_val, "sft-v2 produced empty train or val set"
    max_sup_tr = max(int(r["supervised_tokens"]) for r in sft_v2_train)
    assert max_sup_tr <= 900, f"Expected max supervised_tokens <= 900, got {max_sup_tr}"

    random.Random(20261202).shuffle(sft_v2_train)

    def _write_jsonl_v2(path: Path, rows: Iterable[dict[str, Any]]) -> int:
        cnt = 0
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                cnt += 1
        return cnt

    tr_p = sft_v2_dir / "train.jsonl"
    va_p = sft_v2_dir / "val.jsonl"
    n_tr = _write_jsonl_v2(tr_p, sft_v2_train)
    n_va = _write_jsonl_v2(va_p, sft_v2_val)

    cat_sup_toks: dict[str, int] = Counter()
    for r in sft_v2_train:
        cat_sup_toks[str(r["category"])] += int(r["supervised_tokens"])

    manifest = {
        "dataset_name": "inkling-2-mini-math-mm-tools-sft-v2",
        "parent_dataset": SFT_DATASET_NAME,
        "max_seq_len": MAX_SEQ_LEN,
        "max_supervised_tokens": max_sup_tr,
        "train_rows": n_tr,
        "val_rows": n_va,
        "total_supervised_tokens": sum(cat_sup_toks.values()),
        "category_counts": dict(Counter(r["category"] for r in sft_v2_train)),
        "category_supervised_tokens": dict(cat_sup_toks),
        "val_category_counts": dict(Counter(r["category"] for r in sft_v2_val)),
        "stats": dict(stats),
        "decontam_eval_items": decontam.eval_texts_count,
        "sha256": {"train.jsonl": _sha256_file(tr_p), "val.jsonl": _sha256_file(va_p)},
    }
    (sft_v2_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("SFT-V2 MANIFEST:", json.dumps(manifest, indent=2))


def _add_docmatix_rl_candidates(rlvr_dir: Path, tokenizer: Any, target_count: int = 600) -> None:
    """Append shard-disjoint Docmatix VQA RL prompts into `rl_train_candidates.jsonl` without touching `eval_panels/`."""
    rl_p = rlvr_dir / "rl_train_candidates.jsonl"
    assert rl_p.is_file(), f"Missing {rl_p}"
    existing_all = [json.loads(ln) for ln in rl_p.open(encoding="utf-8") if ln.strip()]
    base_rl = [r for r in existing_all if r.get("verifier_type") != "docmatix_qa"]
    assert len(base_rl) == 3200, f"Expected 3200 non-docmatix RL candidates, found {len(base_rl)}"

    decontam = _build_decontam_index()
    doc_eval_p = rlvr_dir / "eval_panels" / "docmatix_eval.jsonl"
    assert doc_eval_p.is_file(), f"Missing {doc_eval_p}"
    for ln in doc_eval_p.open(encoding="utf-8"):
        if ln.strip():
            er = json.loads(ln)
            for m in er.get("messages") or []:
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and part.get("type") == "text":
                            decontam.add_text(str(part.get("text") or ""))

    doc_shards = sorted(glob.glob("/mnt/oss-dataset-hub-zw/datasets/HuggingFaceM4/Docmatix/data/train-*.parquet"))
    assert len(doc_shards) >= 150, f"Expected >= 150 Docmatix shards so [40:95] is disjoint from [-40:], got {len(doc_shards)}"

    def _save_doc_rl_img(raw_bytes: bytes, dest_path: Path) -> tuple[list[int], int] | None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) > 960:
                    scale = 960.0 / max(w, h)
                    im = im.resize((max(40, int(w * scale)), max(40, int(h * scale))), Image.Resampling.LANCZOS)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix="doc_rl_", suffix=".png", dir="/tmp")
                os.close(fd)
                try:
                    im.save(tmp_name, format="PNG")
                    shutil.copyfile(tmp_name, dest_path)
                finally:
                    Path(tmp_name).unlink(missing_ok=True)
            return _image_tokens_meta(dest_path)
        except Exception:
            return None

    seen_q: set[str] = set()
    doc_rl_rows: list[dict[str, Any]] = []
    for fp in doc_shards[40:95]:
        if len(doc_rl_rows) >= target_count:
            break
        rows = pq.read_table(fp, columns=["images", "texts"]).to_pylist()
        for r in rows:
            if len(doc_rl_rows) >= target_count:
                break
            imgs = r.get("images") or []
            qas = r.get("texts") or []
            if len(imgs) != 1 or not qas or not imgs[0].get("bytes"):
                continue
            good = [
                qa
                for qa in qas
                if isinstance(qa, dict) and qa.get("user") and qa.get("assistant") and 2 <= len(str(qa["assistant"]).strip()) <= 100
            ]
            if not good:
                continue
            qa = good[0]
            q_raw = str(qa["user"]).strip()
            ans = str(qa["assistant"]).strip()
            q_norm = _normalize_text_for_decontam(q_raw)
            if not q_norm or q_norm in seen_q or decontam.is_contaminated(q_raw):
                continue
            idx = len(doc_rl_rows)
            rel = f"images/docmatix_rl/doc_rl_{idx:04d}.png"
            meta = _save_doc_rl_img(imgs[0]["bytes"], rlvr_dir / rel)
            if meta is None:
                continue
            g_list, n_vis = meta
            if n_vis <= 0 or n_vis > 700:
                (rlvr_dir / rel).unlink(missing_ok=True)
                continue
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_raw + "\nAnswer concisely based strictly on the document."}]}]
            try:
                prompt = build_generation_prompt(tokenizer, msgs, image_token_counts=[n_vis])
            except Exception:
                (rlvr_dir / rel).unlink(missing_ok=True)
                continue
            if len(prompt["input_ids"]) > 2048:
                (rlvr_dir / rel).unlink(missing_ok=True)
                continue
            seen_q.add(q_norm)
            doc_rl_rows.append(
                {
                    "example_id": f"docmatix_rl_{idx}",
                    "domain": "multimodal",
                    "verifier_type": "docmatix_qa",
                    "messages": msgs,
                    "tools": None,
                    "image_paths": [rel],
                    "image_grid_thw": [g_list],
                    "image_token_counts": [n_vis],
                    "prompt_input_ids": prompt["input_ids"],
                    "ground_truth": ans,
                }
            )

    assert len(doc_rl_rows) == target_count, f"Collected {len(doc_rl_rows)} Docmatix RL rows < {target_count}"
    merged_rl = base_rl + doc_rl_rows
    random.Random(20261203).shuffle(merged_rl)
    with rl_p.open("w", encoding="utf-8") as f:
        for row in merged_rl:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    eval_counts: dict[str, int] = {}
    eval_sha: dict[str, str] = {}
    for p in sorted((rlvr_dir / "eval_panels").glob("*.jsonl")):
        with p.open(encoding="utf-8") as pf:
            eval_counts[p.name] = sum(1 for _ in pf)
        eval_sha[p.name] = _sha256_file(p)
    manifest_p = rlvr_dir / "MANIFEST.json"
    if manifest_p.is_file():
        old_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        old_eval_sha = (old_manifest.get("sha256") or {}).get("eval_panels") or {}
        if old_eval_sha:
            assert old_eval_sha == eval_sha, "Held-out eval_panels sha256 changed unexpectedly!"

    rl_manifest = {
        "dataset_name": RLVR_DATASET_NAME,
        "rl_candidates": len(merged_rl),
        "rl_domain_counts": dict(Counter(r["domain"] for r in merged_rl)),
        "rl_verifier_counts": dict(Counter(r["verifier_type"] for r in merged_rl)),
        "eval_panel_counts": eval_counts,
        "sha256": {"rl_train_candidates.jsonl": _sha256_file(rl_p), "eval_panels": eval_sha},
    }
    manifest_p.write_text(json.dumps(rl_manifest, indent=2) + "\n", encoding="utf-8")
    print("DOCMATIX RL MANIFEST:", json.dumps(rl_manifest, indent=2))
    print("FIRST 768 VERIFIER COUNTS:", dict(Counter(r["verifier_type"] for r in merged_rl[:768])))


def _build_rlvr_v2(datasets_root: Path, tokenizer: Any, workplace_target: int = 400) -> None:
    """Build clean `inkling-2-mini-math-mm-tools-rlvr-v2` (ARC seed filter, clean Docmatix, workplace_env train)."""
    rlvr_v1 = datasets_root / RLVR_DATASET_NAME
    rlvr_v2 = datasets_root / "inkling-2-mini-math-mm-tools-rlvr-v2"
    assert (rlvr_v1 / "rl_train_candidates.jsonl").is_file(), f"Missing {rlvr_v1 / 'rl_train_candidates.jsonl'}"
    assert (rlvr_v1 / "MANIFEST.json").is_file(), f"Missing {rlvr_v1 / 'MANIFEST.json'}"
    rlvr_v2.mkdir(parents=True, exist_ok=True)

    # 1. Copy eval_panels verbatim and verify SHA-256 against rlvr-v1 manifest.
    v1_manifest = json.loads((rlvr_v1 / "MANIFEST.json").read_text(encoding="utf-8"))
    v1_eval_sha = (v1_manifest.get("sha256") or {}).get("eval_panels") or {}
    eval_v2 = rlvr_v2 / "eval_panels"
    eval_v2.mkdir(parents=True, exist_ok=True)
    eval_counts: dict[str, int] = {}
    eval_sha: dict[str, str] = {}
    for src_p in sorted((rlvr_v1 / "eval_panels").glob("*.jsonl")):
        dst_p = eval_v2 / src_p.name
        shutil.copyfile(src_p, dst_p)
        eval_sha[src_p.name] = _sha256_file(dst_p)
        with dst_p.open(encoding="utf-8") as pf:
            eval_counts[src_p.name] = sum(1 for _ in pf)
        if src_p.name in v1_eval_sha:
            assert eval_sha[src_p.name] == v1_eval_sha[src_p.name], f"eval_panels sha mismatch on {src_p.name}"

    # 2. Materialize self-contained images tree (~203MB).
    shutil.copytree(rlvr_v1 / "images", rlvr_v2 / "images", dirs_exist_ok=True)

    # 3. Filter rlvr-v1 training candidates: remove overlapping ARC seeds and degenerate Docmatix prompts.
    arc_eval_rows = [json.loads(ln) for ln in (eval_v2 / "visual_arc_eval.jsonl").open(encoding="utf-8") if ln.strip()]
    arc_eval_seeds = {str(r.get("task_id") or "").strip() for r in arc_eval_rows if r.get("task_id")}
    assert len(arc_eval_seeds) == 120, f"Expected 120 ARC eval seeds, got {len(arc_eval_seeds)}"

    v1_cands = [json.loads(ln) for ln in (rlvr_v1 / "rl_train_candidates.jsonl").open(encoding="utf-8") if ln.strip()]
    cleaned_base: list[dict[str, Any]] = []
    dropped_arc = 0
    dropped_doc = 0
    for row in v1_cands:
        vtype = row.get("verifier_type")
        if vtype == "visual_arc_grid":
            seed_parts = set(str(row.get("example_id") or "").split("_")[3:])
            if seed_parts & arc_eval_seeds:
                dropped_arc += 1
                continue
        elif vtype == "docmatix_qa":
            q_txt = ""
            for msg in row.get("messages") or []:
                if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                    for part in msg["content"]:
                        if isinstance(part, dict) and part.get("type") == "text":
                            q_txt = str(part.get("text") or "").split("\nAnswer concisely")[0].strip()
            if not q_txt or len(q_txt) < 8 or re.fullmatch(r"q\d+\s*:?", q_txt, flags=re.IGNORECASE):
                dropped_doc += 1
                continue
        cleaned_base.append(row)

    remaining_arc_overlap = sum(
        1
        for r in cleaned_base
        if r.get("verifier_type") == "visual_arc_grid" and (set(str(r["example_id"]).split("_")[3:]) & arc_eval_seeds)
    )
    assert remaining_arc_overlap == 0, f"ARC eval seed overlap still {remaining_arc_overlap}"

    # 4. Add split-disjoint stateful workplace_env RL training rows from train.jsonl.
    def _wp_prompt_sig(msgs: list[dict[str, Any]]) -> str:
        user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        return _normalize_text_for_decontam(user_txt)

    blocked_wp_sigs: set[str] = set()
    wp_val_path = Path("/mnt/oss/xiezheng/data_raw/Nemotron-RL-agent-workplace_assistant/validation.jsonl")
    for ln in wp_val_path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        vr = json.loads(ln)
        vmsgs, _ = _responses_to_chat_messages((vr.get("responses_create_params") or {}).get("input") or [])
        sig = _wp_prompt_sig(vmsgs)
        if sig:
            blocked_wp_sigs.add(sig)
    for ln in (eval_v2 / "workplace_27tool_eval.jsonl").open(encoding="utf-8"):
        if not ln.strip():
            continue
        er = json.loads(ln)
        sig = _wp_prompt_sig(er.get("messages") or [])
        if sig:
            blocked_wp_sigs.add(sig)

    wp_train_path = Path("/mnt/oss/xiezheng/data_raw/Nemotron-RL-agent-workplace_assistant/train.jsonl")
    wp_rows: list[dict[str, Any]] = []
    wp_train_raw = [json.loads(ln) for ln in wp_train_path.open(encoding="utf-8") if ln.strip()]
    random.Random(20261218).shuffle(wp_train_raw)
    seen_wp_train: set[str] = set()
    for raw_wp in wp_train_raw:
        if len(wp_rows) >= workplace_target:
            break
        rcp = raw_wp.get("responses_create_params") or {}
        tools = rcp.get("tools")
        gt = raw_wp.get("ground_truth")
        if not tools or gt is None:
            continue
        msgs, _ = _responses_to_chat_messages(rcp.get("input") or [])
        sig = _wp_prompt_sig(msgs)
        if not sig or sig in blocked_wp_sigs or sig in seen_wp_train:
            continue
        try:
            prompt = build_generation_prompt(tokenizer, msgs, tools=tools)
        except Exception:
            continue
        if len(prompt["input_ids"]) > 6656:
            continue
        seen_wp_train.add(sig)
        idx = len(wp_rows)
        wp_rows.append(
            {
                "example_id": f"workplace_rl_{idx}",
                "domain": "tool_use",
                "verifier_type": "workplace_env",
                "messages": msgs,
                "tools": tools,
                "image_paths": [],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": gt,
            }
        )

    assert not (seen_wp_train & blocked_wp_sigs), "Workplace train overlaps held-out val/eval!"

    # 5. Domain-interleave across (math, multimodal, tool_use) with sub-verifier round-robin so prefixes are balanced.
    all_cands = cleaned_base + wp_rows
    by_dom_ver: dict[str, dict[str, list[dict[str, Any]]]] = {"math": {}, "multimodal": {}, "tool_use": {}}
    rng = random.Random(20261218)
    for row in all_cands:
        dom = str(row["domain"])
        vt = str(row["verifier_type"])
        by_dom_ver.setdefault(dom, {}).setdefault(vt, []).append(row)

    dom_queues: dict[str, list[dict[str, Any]]] = {}
    for dom, vdict in by_dom_ver.items():
        vnames = sorted(vdict.keys())
        for vn in vnames:
            rng.shuffle(vdict[vn])
        pos = {vn: 0 for vn in vnames}
        q: list[dict[str, Any]] = []
        remaining = sum(len(v) for v in vdict.values())
        while len(q) < remaining:
            for vn in vnames:
                if pos[vn] < len(vdict[vn]):
                    q.append(vdict[vn][pos[vn]])
                    pos[vn] += 1
        dom_queues[dom] = q

    interleaved: list[dict[str, Any]] = []
    dom_order = ("math", "multimodal", "tool_use")
    d_pos = {d: 0 for d in dom_order}
    total_len = sum(len(dom_queues.get(d, [])) for d in dom_order)
    while len(interleaved) < total_len:
        for d in dom_order:
            dq = dom_queues.get(d, [])
            if d_pos[d] < len(dq):
                interleaved.append(dq[d_pos[d]])
                d_pos[d] += 1

    rl_v2_path = rlvr_v2 / "rl_train_candidates.jsonl"
    fd, tmp_name = tempfile.mkstemp(prefix="rlvr_v2_", suffix=".jsonl", dir="/tmp")
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            for row in interleaved:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        shutil.copyfile(tmp_name, rl_v2_path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)

    manifest = {
        "dataset_name": "inkling-2-mini-math-mm-tools-rlvr-v2",
        "parent_dataset": RLVR_DATASET_NAME,
        "rl_candidates": len(interleaved),
        "rl_domain_counts": dict(Counter(r["domain"] for r in interleaved)),
        "rl_verifier_counts": dict(Counter(r["verifier_type"] for r in interleaved)),
        "prefix_1200_verifier_counts": dict(Counter(r["verifier_type"] for r in interleaved[:1200])),
        "dropped_arc_seed_overlap": dropped_arc,
        "dropped_docmatix_degenerate": dropped_doc,
        "added_workplace_env_rl": len(wp_rows),
        "leakage_checks": {
            "arc_eval_seed_overlap": remaining_arc_overlap,
            "workplace_eval_prompt_overlap": len(seen_wp_train & blocked_wp_sigs),
        },
        "eval_panel_counts": eval_counts,
        "sha256": {"rl_train_candidates.jsonl": _sha256_file(rl_v2_path), "eval_panels": eval_sha},
    }
    (rlvr_v2 / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("RLVR-V2 MANIFEST:", json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage Inkling-2-Mini post-training OSS datasets")
    parser.add_argument("--refresh-tool-eval-only", action="store_true")
    parser.add_argument("--build-sft-v2", action="store_true")
    parser.add_argument("--add-docmatix-rl", action="store_true")
    parser.add_argument("--build-rlvr-v2", action="store_true")
    cli_args = parser.parse_args()

    datasets_root = _verify_oss_root()
    sft_dir = datasets_root / SFT_DATASET_NAME
    rlvr_dir = datasets_root / RLVR_DATASET_NAME
    sft_dir.mkdir(parents=True, exist_ok=True)
    (rlvr_dir / "eval_panels").mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=False)
    if cli_args.build_sft_v2:
        _build_sft_v2(datasets_root, tokenizer)
        return
    if cli_args.add_docmatix_rl:
        _add_docmatix_rl_candidates(rlvr_dir, tokenizer, target_count=600)
        return
    if cli_args.build_rlvr_v2:
        _build_rlvr_v2(datasets_root, tokenizer, workplace_target=400)
        return
    decontam = _build_decontam_index()

    if cli_args.refresh_tool_eval_only:
        func_rl_rows, func_eval_panel, workplace_eval_panel = _collect_tool_rl_and_eval(tokenizer, decontam)
        rl_p = rlvr_dir / "rl_train_candidates.jsonl"
        existing_rl = [json.loads(ln) for ln in rl_p.open(encoding="utf-8") if json.loads(ln).get("domain") != "tool_use"]
        merged_rl = existing_rl + func_rl_rows
        random.Random(20261202).shuffle(merged_rl)
        with rl_p.open("w", encoding="utf-8") as f:
            for r in merged_rl:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for fname, panel_rows in (("nemotron_funccall_eval.jsonl", func_eval_panel), ("workplace_27tool_eval.jsonl", workplace_eval_panel)):
            with (rlvr_dir / "eval_panels" / fname).open("w", encoding="utf-8") as f:
                for r in panel_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        eval_counts = {}
        eval_sha = {}
        for p in sorted((rlvr_dir / "eval_panels").glob("*.jsonl")):
            with p.open(encoding="utf-8") as pf:
                eval_counts[p.name] = sum(1 for _ in pf)
            eval_sha[p.name] = _sha256_file(p)
        rl_manifest = {
            "dataset_name": RLVR_DATASET_NAME,
            "rl_candidates": len(merged_rl),
            "rl_domain_counts": dict(Counter(r["domain"] for r in merged_rl)),
            "rl_verifier_counts": dict(Counter(r["verifier_type"] for r in merged_rl)),
            "eval_panel_counts": eval_counts,
            "sha256": {"rl_train_candidates.jsonl": _sha256_file(rl_p), "eval_panels": eval_sha},
        }
        (rlvr_dir / "MANIFEST.json").write_text(json.dumps(rl_manifest, indent=2) + "\n", encoding="utf-8")
        print("REFRESHED RLVR MANIFEST:", json.dumps(rl_manifest, indent=2))
        return

    print(f"Staging datasets under {datasets_root} ...")
    print(f"Built decontam index over {decontam.eval_texts_count} eval items ({len(decontam.ngrams)} 13-grams).")

    sft_train: list[dict[str, Any]] = []
    sft_val: list[dict[str, Any]] = []
    stats: dict[str, int] = Counter()
    seen_sft_prompts: set[str] = set()

    def _try_add_sft(
        target: list[dict[str, Any]],
        *,
        example_id: str,
        category: str,
        source: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_paths: list[str] | None = None,
        image_grid_thw: list[list[int]] | None = None,
        image_token_counts: list[int] | None = None,
        decontam_text: str = "",
    ) -> bool:
        if decontam_text and decontam.is_contaminated(decontam_text):
            stats["decontam_dropped"] += 1
            return False
        key_hash = hashlib.sha1(_normalize_text_for_decontam(decontam_text or json.dumps(messages[:2], sort_keys=True)).encode()).hexdigest()
        if key_hash in seen_sft_prompts:
            return False
        try:
            rendered = render_sft_conversation(
                tokenizer,
                messages,
                tools=tools,
                image_token_counts=image_token_counts,
                reasoning_effort=0.9,
                max_seq_len=MAX_SEQ_LEN,
            )
        except Exception:
            stats["render_rejected"] += 1
            return False
        if rendered["over_budget"]:
            stats["over_4096_dropped"] += 1
            return False
        seen_sft_prompts.add(key_hash)
        target.append(
            {
                "example_id": example_id,
                "category": category,
                "source": source,
                "input_ids": rendered["input_ids"],
                "loss_mask": rendered["loss_mask"],
                "seq_len": rendered["seq_len"],
                "supervised_tokens": rendered["supervised_tokens"],
                "image_paths": image_paths or [],
                "image_grid_thw": image_grid_thw or [],
            }
        )
        stats[f"sft_{category}"] += 1
        return True

    # 1. Math Reasoning (DeepMath-103K -> 5000 train, 130 val)
    print("[1/7] Staging DeepMath-103K ...")
    dm_files = sorted(glob.glob("/mnt/oss/xiezheng/data_raw/zwhe99__DeepMath-103K/data/train-*.parquet"))
    dm_collected = 0
    for fp in dm_files:
        if dm_collected >= 5130:
            break
        rows = pq.read_table(fp, columns=["question", "final_answer", "difficulty", "r1_solution_1", "r1_solution_2"]).to_pylist()
        for r_idx, r in enumerate(rows):
            if dm_collected >= 5130:
                break
            diff = float(r.get("difficulty") or 0.0)
            if diff < 3.0 or diff > 8.5:
                continue
            q = str(r["question"]).strip()
            ans = str(r["final_answer"]).strip()
            if not q or not ans:
                continue
            split_pair = None
            for sol_col in ("r1_solution_1", "r1_solution_2"):
                sol_val = str(r.get(sol_col) or "")
                split_pair = _split_deepmath_solution(sol_val, ans)
                if split_pair is not None:
                    break
            if split_pair is None:
                continue
            thinking, final_part = split_pair
            msgs = [
                {"role": "user", "content": q + "\nPut your final answer inside \\boxed{}."},
                {"role": "assistant", "reasoning_content": thinking, "content": final_part},
            ]
            dest = sft_val if dm_collected >= 5000 else sft_train
            if _try_add_sft(
                dest,
                example_id=f"deepmath_{dm_collected}",
                category="math_reasoning",
                source="DeepMath-103K",
                messages=msgs,
                decontam_text=q,
            ):
                dm_collected += 1

    # 2. Math Python-TIR (1500 train, 70 val, 600 RL candidates)
    print("[2/7] Generating & executing Math Python-TIR ...")
    tir_train, tir_val, tir_rl = _generate_math_tir_items(1500, 70, 600, seed=20261205)
    for idx, it in enumerate(tir_train + tir_val):
        msgs = [
            {"role": "user", "content": it["question"]},
            {
                "role": "assistant",
                "reasoning_content": it["reason"],
                "tool_calls": [{"id": "py1", "type": "function", "function": {"name": "run_python", "arguments": {"code": it["code"]}}}],
            },
            {"role": "tool", "tool_call_id": "py1", "name": "run_python", "content": it["stdout"]},
            {
                "role": "assistant",
                "reasoning_content": f"Python returned `{it['stdout']}`, so the exact answer is `{it['answer']}`.",
                "content": f"\\boxed{{{it['answer']}}}",
            },
        ]
        dest = sft_val if idx >= len(tir_train) else sft_train
        _try_add_sft(
            dest,
            example_id=f"math_tir_{idx}",
            category="math_tir",
            source="synthetic_verified_python_tir",
            messages=msgs,
            tools=[RUN_PYTHON_TOOL_SPEC],
            decontam_text=it["question"],
        )

    # 3. Chart/Table/Geometry Visual Math (2200 train [1400 direct, 800 TIR], 70 val, 600 RL, 160 held-out eval)
    print("[3/7] Generating & rendering Chart Visual Math PNGs ...")
    chart_sft_all = _generate_chart_visual_math(sft_dir, count=2270, seed=20261210, split_tag="chart_sft", tir_fraction=800 / 2270)
    for idx, it in enumerate(chart_sft_all):
        if it["use_tir"] and it["code"]:
            msgs = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"]}]},
                {
                    "role": "assistant",
                    "reasoning_content": it["reason"],
                    "tool_calls": [{"id": "py_vis", "type": "function", "function": {"name": "run_python", "arguments": {"code": it["code"]}}}],
                },
                {"role": "tool", "tool_call_id": "py_vis", "name": "run_python", "content": it.get("stdout", it["answer"])},
                {
                    "role": "assistant",
                    "reasoning_content": f"The calculation outputs {it['answer']}.",
                    "content": f"\\boxed{{{it['answer']}}}",
                },
            ]
            tools_arg = [RUN_PYTHON_TOOL_SPEC]
        else:
            msgs = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"]}]},
                {"role": "assistant", "reasoning_content": it["reason"], "content": f"\\boxed{{{it['answer']}}}"},
            ]
            tools_arg = None
        dest = sft_val if idx >= 2200 else sft_train
        _try_add_sft(
            dest,
            example_id=f"chart_sft_{idx}",
            category="chart_visual_math",
            source="matplotlib_visual_math",
            messages=msgs,
            tools=tools_arg,
            image_paths=[it["image_rel"]],
            image_grid_thw=it["image_grid_thw"],
            image_token_counts=it["image_token_counts"],
            decontam_text="",  # synthetic unique visual values
        )

    # Chart Eval (seed 20261299) & Chart RL (seed 20261250)
    chart_rl_raw = _generate_chart_visual_math(rlvr_dir, count=600, seed=20261250, split_tag="chart_rl", tir_fraction=0.5)
    chart_eval_raw = _generate_chart_visual_math(rlvr_dir, count=160, seed=20261299, split_tag="chart_eval", tir_fraction=0.5)

    # 4. Visualized ARC-AGI (validation.jsonl -> 120 held-out eval; disjoint train.jsonl -> 1300 SFT + 65 val + 400 RL)
    print("[4/7] Rendering Visualized ARC-AGI grids ...")
    arc_val_rows = [json.loads(ln) for ln in open("/mnt/oss/xiezheng/data_raw/Nemotron-RL-ARC-AGI-v1/data/python_inductive/validation.jsonl")]
    arc_eval_task_ids = {str(r.get("task_id") or r.get("problem_id")) for r in arc_val_rows}

    arc_eval_panel: list[dict[str, Any]] = []
    for idx, r in enumerate(arc_val_rows[:120]):
        rel = f"images/arc_eval/arc_eval_{idx:04d}.png"
        _render_arc_image(r["train"], r["test_input"], rlvr_dir / rel)
        g_list, n_vis = _image_tokens_meta(rlvr_dir / rel)
        q = "Examine the ARC-AGI training input-output pairs and test input shown in the image. Deduce the transformation rule and output ONLY the exact predicted Test Output grid as a JSON 2D integer array (values 0..9)."
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        prompt = build_generation_prompt(tokenizer, msgs, image_token_counts=[n_vis])
        arc_eval_panel.append(
            {
                "example_id": f"arc_eval_{idx}_{r.get('task_id')}",
                "panel": "visual_arc_eval",
                "verifier_type": "visual_arc_grid",
                "messages": msgs,
                "tools": None,
                "image_paths": [rel],
                "image_grid_thw": [g_list],
                "image_token_counts": [n_vis],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": r["expected_output"],
                "task_id": str(r.get("task_id") or ""),
            }
        )

    arc_sft_count = 0
    arc_rl_raw: list[dict[str, Any]] = []
    with open("/mnt/oss/xiezheng/data_raw/Nemotron-RL-ARC-AGI-v1/data/python_inductive/train.jsonl") as f:
        for raw_idx, line in enumerate(f):
            if arc_sft_count >= 1365 and len(arc_rl_raw) >= 400:
                break
            r = json.loads(line)
            tid = str(r.get("task_id") or r.get("problem_id") or "")
            if tid in arc_eval_task_ids:
                continue
            train_pairs = r["train"]
            test_in = r["test_input"]
            exp_out = r["expected_output"]
            if len(test_in) > 18 or len(test_in[0]) > 18 or len(exp_out) > 18 or len(exp_out[0]) > 18:
                continue
            q = "Examine the ARC-AGI training input-output pairs and test input shown in the image. Deduce the spatial/color rule and output the exact predicted Test Output grid as a JSON 2D array."
            if arc_sft_count < 1365:
                rel = f"images/arc_sft/arc_sft_{arc_sft_count:04d}.png"
                _render_arc_image(train_pairs, test_in, sft_dir / rel)
                g_list, n_vis = _image_tokens_meta(sft_dir / rel)
                reason = (
                    f"Comparing the {len(train_pairs)} shown demonstration pairs against the "
                    f"{len(test_in)}x{len(test_in[0])} test input identifies an output shape of "
                    f"{len(exp_out)}x{len(exp_out[0])} matching the transformation."
                )
                msgs = [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
                    {"role": "assistant", "reasoning_content": reason, "content": json.dumps(exp_out)},
                ]
                dest = sft_val if arc_sft_count >= 1300 else sft_train
                if _try_add_sft(
                    dest,
                    example_id=f"arc_sft_{arc_sft_count}_{tid}",
                    category="visual_arc_agi",
                    source="Nemotron-ARC-AGI-Rendered",
                    messages=msgs,
                    image_paths=[rel],
                    image_grid_thw=[g_list],
                    image_token_counts=[n_vis],
                    decontam_text=json.dumps({"tr": train_pairs[:1], "ti": test_in}),
                ):
                    arc_sft_count += 1
            elif len(arc_rl_raw) < 400:
                rel = f"images/arc_rl/arc_rl_{len(arc_rl_raw):04d}.png"
                _render_arc_image(train_pairs, test_in, rlvr_dir / rel)
                g_list, n_vis = _image_tokens_meta(rlvr_dir / rel)
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
                prompt = build_generation_prompt(tokenizer, msgs, image_token_counts=[n_vis])
                arc_rl_raw.append(
                    {
                        "example_id": f"arc_rl_{len(arc_rl_raw)}_{tid}",
                        "domain": "multimodal",
                        "verifier_type": "visual_arc_grid",
                        "messages": msgs,
                        "tools": None,
                        "image_paths": [rel],
                        "image_grid_thw": [g_list],
                        "image_token_counts": [n_vis],
                        "prompt_input_ids": prompt["input_ids"],
                        "ground_truth": exp_out,
                    }
                )

    # 5. Docmatix Document VQA (shards >= 1050 reserved strictly for 200 eval; shards 0..30 for 2000 SFT + 65 val)
    print("[5/7] Staging Docmatix Document VQA PNGs ...")
    doc_shards = sorted(glob.glob("/mnt/oss-dataset-hub-zw/datasets/HuggingFaceM4/Docmatix/data/train-*.parquet"))

    def _process_doc_img(raw_bytes: bytes, dest_path: Path) -> tuple[list[int], int] | None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) > 960:
                    scale = 960.0 / max(w, h)
                    im = im.resize((max(40, int(w * scale)), max(40, int(h * scale))), Image.Resampling.LANCZOS)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                im.save(dest_path, format="PNG")
            return _image_tokens_meta(dest_path)
        except Exception:
            return None

    doc_sft_count = 0
    for fp in doc_shards[:25]:
        if doc_sft_count >= 2065:
            break
        rows = pq.read_table(fp, columns=["images", "texts"]).to_pylist()
        for r_idx, r in enumerate(rows):
            if doc_sft_count >= 2065:
                break
            imgs = r.get("images") or []
            qas = r.get("texts") or []
            if len(imgs) != 1 or not qas:
                continue
            raw_bytes = imgs[0].get("bytes")
            if not raw_bytes:
                continue
            # Keep clean short factual Q&A turns (up to 2 turns)
            good_turns = [
                qa for qa in qas
                if isinstance(qa, dict) and qa.get("user") and qa.get("assistant") and 2 <= len(str(qa["assistant"]).strip()) <= 200
            ]
            if not good_turns:
                continue
            rel = f"images/docmatix_sft/doc_{doc_sft_count:04d}.png"
            meta = _process_doc_img(raw_bytes, sft_dir / rel)
            if meta is None:
                continue
            g_list, n_vis = meta
            if n_vis > 700:
                continue
            qa = good_turns[0]
            msgs = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": str(qa["user"]).strip()}]},
                {"role": "assistant", "content": str(qa["assistant"]).strip()},
            ]
            dest = sft_val if doc_sft_count >= 2000 else sft_train
            if _try_add_sft(
                dest,
                example_id=f"docmatix_sft_{doc_sft_count}",
                category="docmatix_vqa",
                source="HuggingFaceM4/Docmatix",
                messages=msgs,
                image_paths=[rel],
                image_grid_thw=[g_list],
                image_token_counts=[n_vis],
                decontam_text=str(qa["user"]),
            ):
                doc_sft_count += 1

    doc_eval_panel: list[dict[str, Any]] = []
    for fp in doc_shards[-40:]:
        if len(doc_eval_panel) >= 200:
            break
        rows = pq.read_table(fp, columns=["images", "texts"]).to_pylist()
        for r in rows:
            if len(doc_eval_panel) >= 200:
                break
            imgs = r.get("images") or []
            qas = r.get("texts") or []
            if len(imgs) != 1 or not qas or not imgs[0].get("bytes"):
                continue
            good = [
                qa for qa in qas
                if isinstance(qa, dict) and qa.get("user") and qa.get("assistant") and 2 <= len(str(qa["assistant"]).strip()) <= 120
            ]
            if not good:
                continue
            qa = good[0]
            rel = f"images/docmatix_eval/doc_eval_{len(doc_eval_panel):04d}.png"
            meta = _process_doc_img(imgs[0]["bytes"], rlvr_dir / rel)
            if meta is None:
                continue
            g_list, n_vis = meta
            if n_vis > 700:
                continue
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": str(qa["user"]).strip() + "\nAnswer concisely based strictly on the document."}]}]
            prompt = build_generation_prompt(tokenizer, msgs, image_token_counts=[n_vis])
            doc_eval_panel.append(
                {
                    "example_id": f"docmatix_eval_{len(doc_eval_panel)}",
                    "panel": "docmatix_eval",
                    "verifier_type": "docmatix_qa",
                    "messages": msgs,
                    "tools": None,
                    "image_paths": [rel],
                    "image_grid_thw": [g_list],
                    "image_token_counts": [n_vis],
                    "prompt_input_ids": prompt["input_ids"],
                    "ground_truth": str(qa["assistant"]).strip(),
                }
            )
            decontam.add_text(str(qa["user"]))

    # 6. Agentic Tool-Use SFT (Nemotron-SFT-Agentic-v2: tool_calling + interactive_agent -> 6000 train + 200 val)
    print("[6/7] Staging Nemotron-SFT-Agentic-v2 tool calling & interactive agent ...")
    agentic_sources = [
        ("/mnt/oss/xiezheng/data_raw/Nemotron-SFT-Agentic-v2/data/tool_calling.jsonl", "tool_calling", 3620),
        ("/mnt/oss/xiezheng/data_raw/Nemotron-SFT-Agentic-v2/data/interactive_agent.jsonl", "interactive_agent", 2580),
    ]
    for path_str, subcat, target_n in agentic_sources:
        added = 0
        val_quota = 100
        train_quota = target_n - val_quota
        with open(path_str) as f:
            for r_idx, line in enumerate(f):
                if added >= target_n:
                    break
                row = json.loads(line)
                if row.get("filter_reason") is not None:
                    continue
                msgs = row.get("messages") or []
                tools = row.get("tools") or None
                if not msgs or not any(m.get("role") == "assistant" for m in msgs):
                    continue
                user_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")[:500]
                dest = sft_val if added >= train_quota else sft_train
                if _try_add_sft(
                    dest,
                    example_id=f"{subcat}_{added}",
                    category="tool_use",
                    source=f"Nemotron-SFT-Agentic-v2/{subcat}",
                    messages=msgs,
                    tools=tools,
                    decontam_text=user_txt,
                ):
                    added += 1

    # 7. Build Held-out Eval Panels & Disjoint RLVR Train Candidates
    print("[7/7] Building RLVR candidate pools & held-out multimodal/tool eval panels ...")
    func_rl_rows, func_eval_panel, workplace_eval_panel = _collect_tool_rl_and_eval(tokenizer, decontam)

    # Math Direct RLVR candidates (Polaris-14K [0.15..0.85 avg_score] + Nemotron-RL-Math-v2)
    math_rl_rows: list[dict[str, Any]] = []
    pol_rows = pq.read_table("/mnt/oss/xiezheng/data_raw/POLARIS-Project__Polaris-V2-RL-14K/data/train-00000-of-00001.parquet").to_pylist()
    for idx, r in enumerate(pol_rows):
        if len(math_rl_rows) >= 500:
            break
        sc = float(r.get("avg_score") or 0.5)
        if sc < 0.15 or sc > 0.85:
            continue
        q = str(r.get("prompt") or "").strip()
        ans = str(r.get("answer") or "").strip()
        if not q or not ans or decontam.is_contaminated(q):
            continue
        msgs = [{"role": "user", "content": q + "\nPut your final answer inside \\boxed{}."}]
        prompt = build_generation_prompt(tokenizer, msgs)
        if len(prompt["input_ids"]) > 1536:
            continue
        math_rl_rows.append(
            {
                "example_id": f"polaris_rl_{r.get('example_id', idx)}",
                "domain": "math",
                "verifier_type": "math",
                "messages": msgs,
                "tools": None,
                "image_paths": [],
                "image_grid_thw": [],
                "image_token_counts": [],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": ans,
            }
        )

    with open("/mnt/oss/datasets/Nemotron-RL-Math-v2/data/train.jsonl") as f:
        for idx, line in enumerate(f):
            if len(math_rl_rows) >= 800:
                break
            r = json.loads(line)
            q = str(r.get("question") or "").strip()
            ans = str(r.get("expected_answer") or "").strip()
            if not q or not ans or decontam.is_contaminated(q):
                continue
            msgs = [{"role": "user", "content": q}]
            prompt = build_generation_prompt(tokenizer, msgs)
            if len(prompt["input_ids"]) > 1536:
                continue
            math_rl_rows.append(
                {
                    "example_id": f"nemomath_rl_{idx}",
                    "domain": "math",
                    "verifier_type": "math",
                    "messages": msgs,
                    "tools": None,
                    "image_paths": [],
                    "image_grid_thw": [],
                    "image_token_counts": [],
                    "prompt_input_ids": prompt["input_ids"],
                    "ground_truth": ans,
                }
            )

    # Math TIR RLVR candidates
    math_tir_rl_rows: list[dict[str, Any]] = []
    for idx, it in enumerate(tir_rl):
        msgs = [{"role": "user", "content": it["question"]}]
        prompt = build_generation_prompt(tokenizer, msgs, tools=[RUN_PYTHON_TOOL_SPEC])
        math_tir_rl_rows.append(
            {
                "example_id": f"math_tir_rl_{idx}",
                "domain": "math",
                "verifier_type": "math_tir",
                "messages": msgs,
                "tools": [RUN_PYTHON_TOOL_SPEC],
                "image_paths": [],
                "image_grid_thw": [],
                "image_token_counts": [],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": it["answer"],
            }
        )

    # Chart Eval & RL rows formatting
    chart_rl_rows: list[dict[str, Any]] = []
    for it in chart_rl_raw:
        tools_arg = [RUN_PYTHON_TOOL_SPEC] if it["use_tir"] else None
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"]}]}]
        prompt = build_generation_prompt(tokenizer, msgs, tools=tools_arg, image_token_counts=it["image_token_counts"])
        chart_rl_rows.append(
            {
                "example_id": f"chart_rl_{it['idx']}",
                "domain": "multimodal",
                "verifier_type": "chart_visual_math",
                "messages": msgs,
                "tools": tools_arg,
                "image_paths": [it["image_rel"]],
                "image_grid_thw": it["image_grid_thw"],
                "image_token_counts": it["image_token_counts"],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": it["answer"],
            }
        )

    chart_eval_panel: list[dict[str, Any]] = []
    for it in chart_eval_raw:
        tools_arg = [RUN_PYTHON_TOOL_SPEC] if it["use_tir"] else None
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"]}]}]
        prompt = build_generation_prompt(tokenizer, msgs, tools=tools_arg, image_token_counts=it["image_token_counts"])
        chart_eval_panel.append(
            {
                "example_id": f"chart_eval_{it['idx']}",
                "panel": "chart_visual_math_eval",
                "verifier_type": "chart_visual_math",
                "kind": it["kind"],
                "use_tir": it["use_tir"],
                "messages": msgs,
                "tools": tools_arg,
                "image_paths": [it["image_rel"]],
                "image_grid_thw": it["image_grid_thw"],
                "image_token_counts": it["image_token_counts"],
                "prompt_input_ids": prompt["input_ids"],
                "ground_truth": it["answer"],
            }
        )

    # Deterministic shuffle for SFT train & RLVR candidates
    random.Random(20261201).shuffle(sft_train)
    rl_candidates = math_rl_rows + math_tir_rl_rows + chart_rl_rows + arc_rl_raw + func_rl_rows
    random.Random(20261202).shuffle(rl_candidates)

    def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
        cnt = 0
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                cnt += 1
        return cnt

    sft_train_p = sft_dir / "train.jsonl"
    sft_val_p = sft_dir / "val.jsonl"
    n_sft_tr = _write_jsonl(sft_train_p, sft_train)
    n_sft_va = _write_jsonl(sft_val_p, sft_val)

    sft_manifest = {
        "dataset_name": SFT_DATASET_NAME,
        "max_seq_len": MAX_SEQ_LEN,
        "train_rows": n_sft_tr,
        "val_rows": n_sft_va,
        "category_counts": dict(Counter(r["category"] for r in sft_train)),
        "val_category_counts": dict(Counter(r["category"] for r in sft_val)),
        "stats": dict(stats),
        "decontam_eval_items": decontam.eval_texts_count,
        "sha256": {"train.jsonl": _sha256_file(sft_train_p), "val.jsonl": _sha256_file(sft_val_p)},
    }
    (sft_dir / "MANIFEST.json").write_text(json.dumps(sft_manifest, indent=2) + "\n", encoding="utf-8")

    rl_p = rlvr_dir / "rl_train_candidates.jsonl"
    n_rl = _write_jsonl(rl_p, rl_candidates)
    panel_files = {
        "docmatix_eval.jsonl": doc_eval_panel,
        "visual_arc_eval.jsonl": arc_eval_panel,
        "chart_visual_math_eval.jsonl": chart_eval_panel,
        "nemotron_funccall_eval.jsonl": func_eval_panel,
        "workplace_27tool_eval.jsonl": workplace_eval_panel,
    }
    eval_sha: dict[str, str] = {}
    eval_counts: dict[str, int] = {}
    for fname, rows in panel_files.items():
        p = rlvr_dir / "eval_panels" / fname
        eval_counts[fname] = _write_jsonl(p, rows)
        eval_sha[fname] = _sha256_file(p)

    rl_manifest = {
        "dataset_name": RLVR_DATASET_NAME,
        "rl_candidates": n_rl,
        "rl_domain_counts": dict(Counter(r["domain"] for r in rl_candidates)),
        "rl_verifier_counts": dict(Counter(r["verifier_type"] for r in rl_candidates)),
        "eval_panel_counts": eval_counts,
        "sha256": {"rl_train_candidates.jsonl": _sha256_file(rl_p), "eval_panels": eval_sha},
    }
    (rlvr_dir / "MANIFEST.json").write_text(json.dumps(rl_manifest, indent=2) + "\n", encoding="utf-8")
    print("SFT MANIFEST:", json.dumps(sft_manifest, indent=2))
    print("RLVR MANIFEST:", json.dumps(rl_manifest, indent=2))


if __name__ == "__main__":
    main()
