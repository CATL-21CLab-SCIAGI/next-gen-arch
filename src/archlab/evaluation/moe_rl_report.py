"""Structured leaderboard, markdown summary, and HTML dashboard for Qwen3.8 MoE RL."""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from archlab.architectures.qwen38_mixers import B300_BF16_PEAK_FLOPS
from archlab.artifacts import atomic_write_json
from archlab.evaluation.limite_math import paired_cluster_bootstrap, summarize_aime
from archlab.evaluation.transplant_report import _svg_bar_chart, _svg_line_chart


def _fmt_num(val: Any, spec: str = ".2f", scale: float = 1.0, suffix: str = "") -> str:
    if val is None:
        return "-"
    try:
        f = float(val) * scale
    except (TypeError, ValueError):
        return "-"
    return f"{f:{spec}}{suffix}"


def _per_problem_means(records: list[dict[str, Any]], expected_ids: list[str]) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in records:
        grouped[str(row["problem_id"])].append(1.0 if row.get("correct") else 0.0)
    return [
        sum(grouped[pid]) / len(grouped[pid]) if grouped[pid] else 0.0
        for pid in expected_ids
    ]


def summarize_eval_records(
    records: list[dict[str, Any]],
    expected_ids: list[str],
    samples_per_problem: int,
    *,
    seed: int = 20261002,
) -> dict[str, Any]:
    """Summarize graded completions using ``summarize_aime`` plus per-problem vectors."""
    if not records or not expected_ids:
        return {"complete": False, "problems": len(expected_ids), "records": len(records)}

    summary = summarize_aime(records, expected_ids, samples_per_problem, seed=seed)
    per_problem = _per_problem_means(records, expected_ids)

    by_benchmark: dict[str, Any] = {}
    bench_ids: dict[str, list[str]] = defaultdict(list)
    bench_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        bench = str(row.get("benchmark") or str(row["problem_id"]).split(":", 1)[0])
        bench_recs[bench].append(row)
    seen_pid: set[str] = set()
    for pid in expected_ids:
        bench = pid.split(":", 1)[0]
        if pid not in seen_pid:
            bench_ids[bench].append(pid)
            seen_pid.add(pid)
    if len(bench_ids) > 1:
        for bench, pids in sorted(bench_ids.items()):
            recs = bench_recs.get(bench, [])
            if len(recs) == len(pids) * samples_per_problem:
                sub = summarize_aime(recs, pids, samples_per_problem, seed=seed)
                by_benchmark[bench] = {
                    "problems": sub["problems"],
                    "pass_at_1": sub["pass_at_1"],
                    "ci_95": sub["pass_at_1_cluster_bootstrap_95pct"],
                    "natural_eos_rate": sub["natural_eos_rate"],
                    "mean_completion_tokens": sub["mean_completion_tokens"],
                }

    return {
        **summary,
        "by_benchmark": by_benchmark,
        "_expected_ids": list(expected_ids),
        "_per_problem_scores": per_problem,
    }


def _safe_paired_diff(
    baseline_eval: dict[str, Any] | None,
    candidate_eval: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not baseline_eval or not candidate_eval:
        return None
    b_ids = baseline_eval.get("_expected_ids")
    c_ids = candidate_eval.get("_expected_ids")
    b_vec = baseline_eval.get("_per_problem_scores")
    c_vec = candidate_eval.get("_per_problem_scores")
    if not b_ids or not c_ids or b_ids != c_ids or not b_vec or not c_vec:
        return None
    return paired_cluster_bootstrap(b_vec, c_vec, draws=4000, seed=20261101)


def _strip_internal_eval_fields(eval_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    if not eval_dict:
        return None
    return {k: v for k, v in eval_dict.items() if not k.startswith("_")}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_campaign_leaderboard(
    campaign_dir: Path,
    *,
    recipe: dict[str, Any] | None = None,
    qualify_payload: dict[str, Any] | None = None,
    arm_payloads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble ``LEADERBOARD.json`` payload from qualification + per-arm run outputs."""
    campaign_dir = Path(campaign_dir)
    if qualify_payload is None:
        q_path = campaign_dir / "qualify_rollout.json"
        if q_path.exists():
            qualify_payload = json.loads(q_path.read_text(encoding="utf-8"))

    if arm_payloads is None:
        arm_payloads = []
        arms_root = campaign_dir / "arms"
        if arms_root.exists():
            for arm_dir in sorted(arms_root.iterdir()):
                summary_path = arm_dir / "arm_summary.json"
                if summary_path.exists():
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    if "steps" not in payload and (arm_dir / "metrics.jsonl").exists():
                        payload["steps"] = _load_jsonl(arm_dir / "metrics.jsonl")
                    arm_payloads.append(payload)

    # Index normal baselines for paired comparisons
    by_name = {arm["arm_name"]: arm for arm in arm_payloads}
    base_bf16 = by_name.get("qwen38_normal_bf16")
    base_nvfp4 = by_name.get("qwen38_normal_nvfp4")

    public_arms: list[dict[str, Any]] = []
    for arm in arm_payloads:
        arm_name = arm["arm_name"]
        paired_vs_bf16 = {}
        paired_vs_nvfp4 = {}
        for eval_key in ("heldout_final", "aime_final"):
            cand_eval = arm.get(eval_key)
            if base_bf16 and base_bf16.get(eval_key) and arm_name != base_bf16["arm_name"]:
                res = _safe_paired_diff(base_bf16.get(eval_key), cand_eval)
                if res is not None:
                    paired_vs_bf16[eval_key] = res
            if base_nvfp4 and base_nvfp4.get(eval_key) and arm_name != base_nvfp4["arm_name"]:
                res = _safe_paired_diff(base_nvfp4.get(eval_key), cand_eval)
                if res is not None:
                    paired_vs_nvfp4[eval_key] = res

        rollout_speedup = None
        if base_bf16 and base_bf16.get("rollout_tokens_per_sec") and arm.get("rollout_tokens_per_sec"):
            rollout_speedup = float(arm["rollout_tokens_per_sec"]) / float(
                base_bf16["rollout_tokens_per_sec"]
            )
        step_speedup = None
        if base_bf16 and base_bf16.get("total_step_sec") and arm.get("total_step_sec"):
            step_speedup = float(base_bf16["total_step_sec"]) / float(arm["total_step_sec"])

        clean_arm = {
            k: v
            for k, v in arm.items()
            if k not in ("heldout_step0", "heldout_final", "aime_step0", "aime_final", "steps")
        }
        clean_arm["rollout_speedup_vs_bf16"] = rollout_speedup
        clean_arm["step_speedup_vs_bf16"] = step_speedup
        clean_arm["heldout_step0"] = _strip_internal_eval_fields(arm.get("heldout_step0"))
        clean_arm["heldout_final"] = _strip_internal_eval_fields(arm.get("heldout_final"))
        clean_arm["aime_step0"] = _strip_internal_eval_fields(arm.get("aime_step0"))
        clean_arm["aime_final"] = _strip_internal_eval_fields(arm.get("aime_final"))
        clean_arm["paired_vs_normal_bf16"] = paired_vs_bf16
        clean_arm["paired_vs_normal_nvfp4"] = paired_vs_nvfp4
        clean_arm["steps"] = arm.get("steps", [])
        public_arms.append(clean_arm)

    return {
        "campaign": (recipe or {}).get("name") or campaign_dir.name,
        "hardware": {
            "gpu_model": "NVIDIA B300 (mislabeled L20D by NVML)",
            "gpus_per_node": 8,
            "bf16_dense_peak_flops_per_gpu": B300_BF16_PEAK_FLOPS,
        },
        "qualification": qualify_payload or {},
        "arms": public_arms,
    }


def _svg_multi_line(
    title: str,
    subtitle: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    *,
    y_label: str,
    width: int = 920,
    height: int = 290,
) -> str:
    """Variant of ``_svg_line_chart`` allowing negative y values (e.g. rewards or speedups)."""
    valid = [(name, color, [(x, y) for x, y in pts if y == y]) for name, color, pts in series]
    valid = [(n, c, pts) for n, c, pts in valid if len(pts) >= 2]
    if not valid:
        return ""
    all_x = [x for _, _, pts in valid for x, _ in pts]
    all_y = [y for _, _, pts in valid for _, y in pts]
    x_min, x_max = min(all_x), max(all_x)
    y_lo, y_hi = min(all_y), max(all_y)
    span = max(1e-6, y_hi - y_lo)
    y_min = y_lo - 0.08 * span
    y_max = y_hi + 0.08 * span
    if x_max <= x_min:
        x_max = x_min + 1.0

    pad_l, pad_r, pad_t, pad_b = 60, 230, 48, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - y_min) / (y_max - y_min)) * plot_h

    out = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(title)}">',
        f'<text x="14" y="22" class="chart-title">{html.escape(title)}</text>',
        f'<text x="14" y="38" class="chart-sub">{html.escape(subtitle)}</text>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yy = pad_t + (1.0 - frac) * plot_h
        yv = y_min + frac * (y_max - y_min)
        out.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" class="grid-line"/>')
        out.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis-lbl">{yv:.3f}</text>')
    for tick in range(5):
        frac = tick / 4.0
        xx = pad_l + frac * plot_w
        xv = x_min + frac * (x_max - x_min)
        out.append(f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="middle" class="axis-lbl">{int(round(xv))}</text>')
    out.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" class="axis-lbl" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
    )
    for idx, (name, color, pts) in enumerate(valid):
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>')
        for x, y in pts:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.8" fill="{color}"/>')
        ly = pad_t + 16 + idx * 20
        lx = pad_l + plot_w + 14
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{lx + 22}" y="{ly}" class="legend-lbl">{html.escape(name[:26])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _render_summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload['campaign']} — Qwen3.8-Flash-Next NVFP4 & Mixer RL Report",
        "",
        f"- Hardware: {payload['hardware']['gpu_model']} x {payload['hardware']['gpus_per_node']} "
        f"(BF16 dense peak `{payload['hardware']['bf16_dense_peak_flops_per_gpu']:.2e}` FLOP/s/GPU)",
        "",
    ]
    qual = payload.get("qualification") or {}
    sweep = qual.get("length_sweep") or []
    if sweep:
        lines.extend(
            [
                "## Rollout Length-Sweep Qualification (`bf16` vs `nvfp4_per_token`)",
                "",
                "| Max Tokens | BF16 Mean Gen Tok | NVFP4 Mean Gen Tok | BF16 tok/s | NVFP4 tok/s | Speedup | k3 KL | TIS Clipped |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sweep:
            lines.append(
                f"| {row.get('max_tokens', '-')} | {_fmt_num(row.get('bf16_mean_gen_tokens'), '.0f')} | "
                f"{_fmt_num(row.get('nvfp4_mean_gen_tokens'), '.0f')} | "
                f"{_fmt_num(row.get('bf16_tok_per_sec'), ',.0f')} | "
                f"{_fmt_num(row.get('nvfp4_tok_per_sec'), ',.0f')} | "
                f"{_fmt_num(row.get('speedup_vs_bf16'), '.2f', 1.0, 'x')} | "
                f"{_fmt_num(row.get('k3_kl'), '.5f')} | "
                f"{_fmt_num(row.get('tis_clipped_frac'), '.2f', 100.0, '%')} |"
            )
        lines.append("")

    arms = payload.get("arms") or []
    if arms:
        lines.extend(
            [
                "## Controlled RL Arm Comparison",
                "",
                "| Arm | Variant | Rollout Prec | Tile | Param Delta | FFN Delta | Rollout tok/s | Step (s) | Learner MFU | Mean k3 KL | Heldout-128 | AIME24-26 |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in arms:
            h_fin = (arm.get("heldout_final") or {}).get("pass_at_1")
            a_fin = (arm.get("aime_final") or {}).get("pass_at_1")
            p_delta = arm.get("param_delta")
            p_str = f"{p_delta:+,}" if isinstance(p_delta, int) else "-"
            f_delta = arm.get("ffn_param_delta")
            f_str = f"{f_delta:,}" if isinstance(f_delta, int) else "-"
            lines.append(
                f"| `{arm['arm_name']}` | `{arm.get('variant')}` | `{arm.get('rollout_precision')}` | "
                f"`{arm.get('selected_short_tile') or '-'}` | {p_str} | {f_str} | "
                f"{_fmt_num(arm.get('rollout_tokens_per_sec'), ',.0f')} "
                f"({_fmt_num(arm.get('rollout_speedup_vs_bf16'), '.2f', 1.0, 'x')}) | "
                f"{_fmt_num(arm.get('total_step_sec'), '.1f')} | "
                f"{_fmt_num(arm.get('learner_mfu'), '.2f', 100.0, '%')} | "
                f"{_fmt_num(arm.get('mean_k3_kl'), '.5f')} | "
                f"{_fmt_num(h_fin, '.2f', 100.0, '%')} | "
                f"{_fmt_num(a_fin, '.2f', 100.0, '%')} |"
            )
        lines.append("")
        lines.append("### Timed Scopes & Useful FLOPs")
        for arm in arms:
            lines.append(
                f"- `{arm['arm_name']}`: active params/tok `{_fmt_num(arm.get('active_params_per_token'), ',.0f')}`, "
                f"train F+B useful FLOPs/tok `{_fmt_num(arm.get('train_fwd_bwd_flops_per_token'), '.3e')}`, "
                f"timed scope: {arm.get('timed_scope', '-')}"
            )
        lines.append("")

    return "\n".join(lines)


def _render_html_report(payload: dict[str, Any]) -> str:
    palette = ["#475569", "#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2"]
    prec_colors = {"bf16": "#475569", "nvfp4_per_token": "#16a34a", "modelopt_fp4": "#2563eb"}
    arms = payload.get("arms") or []
    qual = payload.get("qualification") or {}
    sweep = qual.get("length_sweep") or []

    # Qualification SVG: rollout throughput vs sequence length
    sweep_series = []
    if sweep:
        bf16_pts = [
            (float(r["max_tokens"]), float(r["bf16_tok_per_sec"]))
            for r in sweep
            if r.get("bf16_tok_per_sec") is not None
        ]
        nvfp4_pts = [
            (float(r["max_tokens"]), float(r["nvfp4_tok_per_sec"]))
            for r in sweep
            if r.get("nvfp4_tok_per_sec") is not None
        ]
        if len(bf16_pts) >= 2:
            sweep_series.append(("bf16", "#475569", bf16_pts))
        if len(nvfp4_pts) >= 2:
            sweep_series.append(("nvfp4_per_token", "#16a34a", nvfp4_pts))
    sweep_svg = _svg_multi_line(
        "vLLM 8x B300 (DP=4 x TP=2, EP=2) Rollout Throughput vs Response Length (Qwen3.8-Flash-Next)",
        "4-bit W4A4 NVFP4 online MoE vs BF16 across target generation lengths on 8x B300.",
        sweep_series,
        y_label="tok/s",
    )

    rollout_bars = []
    cap_bars = []
    reward_series = []
    kl_series = []
    len_series = []

    for idx, arm in enumerate(arms):
        color = palette[idx % len(palette)]
        name = arm["arm_name"]
        tok_s = arm.get("rollout_tokens_per_sec")
        if tok_s is not None:
            spd = arm.get("rollout_speedup_vs_bf16")
            note = f"{tok_s:,.0f} tok/s" + (f" ({spd:.2f}x)" if spd else "")
            rollout_bars.append((name, float(tok_s), prec_colors.get(arm.get("rollout_precision") or "bf16", color), note))

        h_fin = (arm.get("heldout_final") or {}).get("pass_at_1")
        a_fin = (arm.get("aime_final") or {}).get("pass_at_1")
        if h_fin is not None or a_fin is not None:
            val = 100.0 * float(a_fin if a_fin is not None else h_fin)
            note = f"AIME {_fmt_num(a_fin, '.1f', 100.0, '%')} | Heldout {_fmt_num(h_fin, '.1f', 100.0, '%')}"
            cap_bars.append((name, val, color, note))

        steps = arm.get("steps") or []
        if len(steps) >= 2:
            reward_series.append((name, color, [(float(s["step"]), float(s["mean_reward"])) for s in steps if s.get("mean_reward") is not None]))
            kl_series.append((name, color, [(float(s["step"]), float(s["k3_kl"])) for s in steps if s.get("k3_kl") is not None]))
            len_series.append((name, color, [(float(s["step"]), float(s["mean_response_len"])) for s in steps if s.get("mean_response_len") is not None]))

    rollout_svg = _svg_bar_chart(
        "Mean Rollout Generation Throughput (tokens/s)",
        "vLLM 8x B300 (DP=4 x TP=2, EP=2) rollout throughput across full GRPO batches.",
        rollout_bars,
        unit=" tok/s",
    )
    cap_svg = _svg_bar_chart(
        "Final Post-RL Math Capability (AIME24-26 & Heldout-128 Pass@1)",
        "Strict symbolic math-verify grading with temperature=0.6, top_p=1.0, natural EOS tracking.",
        cap_bars,
        unit="%",
    )
    reward_svg = _svg_multi_line(
        "GRPO Mean Reward Trajectory",
        "Per-step training reward across matched Qwen3.8-Flash-Next arms.",
        reward_series,
        y_label="Reward",
    )
    kl_svg = _svg_line_chart(
        "Rollout–Learner Mismatch (k3 KL)",
        "k3 KL = mean(exp(logp_learner - logp_rollout) - (logp_learner - logp_rollout) - 1).",
        kl_series,
        y_label="k3 KL",
    )
    len_svg = _svg_multi_line(
        "Mean Completion Length per RL Step",
        "Natural chain-of-thought length evolution during GRPO training.",
        len_series,
        y_label="Tokens",
    )

    best_speed = max(
        (r.get("speedup_vs_bf16") or 0.0 for r in sweep),
        default=max((a.get("rollout_speedup_vs_bf16") or 0.0 for a in arms), default=0.0),
    )
    best_aime = max(arms, key=lambda a: (a.get("aime_final") or {}).get("pass_at_1") or -1.0, default=None)
    best_held = max(arms, key=lambda a: (a.get("heldout_final") or {}).get("pass_at_1") or -1.0, default=None)
    best_mfu = max(arms, key=lambda a: a.get("learner_mfu") or -1.0, default=None)

    qual_rows = []
    for row in sweep:
        qual_rows.append(
            "<tr>"
            f"<td class='num'>{row.get('max_tokens', '-')}</td>"
            f"<td class='num'>{_fmt_num(row.get('bf16_mean_gen_tokens'), '.0f')}</td>"
            f"<td class='num'>{_fmt_num(row.get('nvfp4_mean_gen_tokens'), '.0f')}</td>"
            f"<td class='num'>{_fmt_num(row.get('bf16_tok_per_sec'), ',.0f')}</td>"
            f"<td class='num'><b>{_fmt_num(row.get('nvfp4_tok_per_sec'), ',.0f')}</b></td>"
            f"<td class='num'><b>{_fmt_num(row.get('speedup_vs_bf16'), '.2f', 1.0, 'x')}</b></td>"
            f"<td class='num'>{_fmt_num(row.get('k3_kl'), '.5f')}</td>"
            f"<td class='num'>{_fmt_num(row.get('tis_clipped_frac'), '.2f', 100.0, '%')}</td>"
            "</tr>"
        )

    arm_rows = []
    cap_rows = []
    for arm in arms:
        p_delta = arm.get("param_delta")
        p_str = f"{p_delta:+,}" if isinstance(p_delta, int) else "-"
        prec = arm.get("rollout_precision") or "bf16"
        arm_rows.append(
            "<tr>"
            f"<td><code>{html.escape(arm['arm_name'])}</code></td>"
            f"<td><code>{html.escape(str(arm.get('variant')))}</code></td>"
            f"<td><span class='badge badge-{html.escape('nvfp4-4bit' if 'nvfp4' in prec else 'bf16')}'>{html.escape(prec)}</span></td>"
            f"<td class='num'>{html.escape(str(arm.get('selected_short_tile') or '-'))}</td>"
            f"<td class='num'>{p_str}</td>"
            f"<td class='num'>{_fmt_num(arm.get('rollout_tokens_per_sec'), ',.0f')} "
            f"({_fmt_num(arm.get('rollout_speedup_vs_bf16'), '.2f', 1.0, 'x')})</td>"
            f"<td class='num'>{_fmt_num(arm.get('rollout_step_sec'), '.1f', 1.0, 's')}</td>"
            f"<td class='num'>{_fmt_num(arm.get('logprob_sec'), '.1f', 1.0, 's')}</td>"
            f"<td class='num'>{_fmt_num(arm.get('update_step_sec'), '.1f', 1.0, 's')}</td>"
            f"<td class='num'>{_fmt_num(arm.get('sync_sec'), '.2f', 1.0, 's')}</td>"
            f"<td class='num'><b>{_fmt_num(arm.get('total_step_sec'), '.1f', 1.0, 's')}</b></td>"
            f"<td class='num'><b>{_fmt_num(arm.get('learner_mfu'), '.2f', 100.0, '%')}</b></td>"
            f"<td class='num'>{_fmt_num(arm.get('mean_k3_kl'), '.5f')}</td>"
            f"<td class='num'>{_fmt_num(arm.get('total_peak_gib_per_gpu'), '.1f', 1.0, ' GiB')}</td>"
            "</tr>"
        )
        h0 = arm.get("heldout_step0") or {}
        hf = arm.get("heldout_final") or {}
        a0 = arm.get("aime_step0") or {}
        af = arm.get("aime_final") or {}
        pv_nv = (arm.get("paired_vs_normal_nvfp4") or {}).get("aime_final") or {}
        cap_rows.append(
            "<tr>"
            f"<td><code>{html.escape(arm['arm_name'])}</code></td>"
            f"<td class='num'>{_fmt_num(arm.get('mean_reward_first4'), '.3f')} -> <b>{_fmt_num(arm.get('mean_reward_last4'), '.3f')}</b></td>"
            f"<td class='num'>{_fmt_num(arm.get('eos_rate_last4'), '.1f', 100.0, '%')}</td>"
            f"<td class='num'>{_fmt_num(h0.get('pass_at_1'), '.1f', 100.0, '%')}</td>"
            f"<td class='num'><b>{_fmt_num(hf.get('pass_at_1'), '.1f', 100.0, '%')}</b></td>"
            f"<td class='num'>{_fmt_num(a0.get('pass_at_1'), '.1f', 100.0, '%')}</td>"
            f"<td class='num'><b>{_fmt_num(af.get('pass_at_1'), '.1f', 100.0, '%')}</b></td>"
            f"<td class='num'>{_fmt_num(pv_nv.get('difference'), '+.1f', 100.0, '%')}</td>"
            f"<td class='num'>{_fmt_num(af.get('natural_eos_rate'), '.1f', 100.0, '%')}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Qwen3.8-Flash-Next NVFP4 &amp; Mixer RL Report — {html.escape(payload['campaign'])}</title>
<style>
  :root {{ --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --ink: #0f172a; --muted: #475569; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: var(--bg); color: var(--ink); line-height: 1.5; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 28px 24px 60px; }}
  h1 {{ margin: 0 0 6px; font-size: 25px; }}
  h2 {{ margin: 0 0 12px; font-size: 18px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 22px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card-lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .card-val {{ font-size: 24px; margin-top: 4px; }}
  .card-sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; word-break: break-word; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; color: #fff; }}
  .badge-bf16 {{ background: #475569; }}
  .badge-nvfp4-4bit {{ background: #16a34a; }}
  .chart-svg {{ width: 100%; height: auto; display: block; margin-bottom: 16px; }}
  .chart-title {{ font-size: 14px; font-weight: 700; fill: #0f172a; }}
  .chart-sub {{ font-size: 11.5px; fill: #64748b; }}
  .grid-line {{ stroke: #e2e8f0; stroke-width: 1; }}
  .axis-lbl {{ font-size: 10.5px; fill: #64748b; }}
  .bar-lbl {{ font-size: 11px; fill: #1e293b; font-family: ui-monospace, SFMono-Regular, monospace; }}
  .val-lbl {{ font-size: 11px; fill: #334155; font-variant-numeric: tabular-nums; }}
  .legend-lbl {{ font-size: 11px; fill: #1e293b; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Qwen3.8-Flash-Next NVFP4 &amp; Mixer RL Campaign Report</h1>
  <div class="meta">
    Campaign: <code>{html.escape(payload['campaign'])}</code> &middot;
    Hardware: {html.escape(payload['hardware']['gpu_model'])} x {payload['hardware']['gpus_per_node']}
    (BF16 Peak <code>{payload['hardware']['bf16_dense_peak_flops_per_gpu']:.2e}</code> FLOP/s/GPU)
  </div>

  <div class="cards">
    <div class="card"><div class="card-lbl">Peak NVFP4 Rollout Speedup</div><div class="card-val"><b>{_fmt_num(best_speed if best_speed > 0 else None, '.2f', 1.0, 'x')}</b></div><div class="card-sub">nvfp4_per_token vs bf16</div></div>
    <div class="card"><div class="card-lbl">Best AIME24-26 Pass@1</div><div class="card-val"><b>{_fmt_num((best_aime or {}).get('aime_final', {}).get('pass_at_1') if best_aime else None, '.1f', 100.0, '%')}</b></div><div class="card-sub">{html.escape((best_aime or {}).get('arm_name', '-'))}</div></div>
    <div class="card"><div class="card-lbl">Best Heldout-128 Pass@1</div><div class="card-val"><b>{_fmt_num((best_held or {}).get('heldout_final', {}).get('pass_at_1') if best_held else None, '.1f', 100.0, '%')}</b></div><div class="card-sub">{html.escape((best_held or {}).get('arm_name', '-'))}</div></div>
    <div class="card"><div class="card-lbl">Best Learner B300 MFU</div><div class="card-val"><b>{_fmt_num((best_mfu or {}).get('learner_mfu') if best_mfu else None, '.2f', 100.0, '%')}</b></div><div class="card-sub">{html.escape((best_mfu or {}).get('arm_name', '-'))}</div></div>
  </div>

  <div class="panel"><h2>1. 4-Bit NVFP4 Rollout Qualification (1k–4k Length Sweep)</h2>
    {sweep_svg}
    {"<table><thead><tr><th class='num'>Max Tokens</th><th class='num'>BF16 Mean Tok</th><th class='num'>NVFP4 Mean Tok</th><th class='num'>BF16 tok/s</th><th class='num'>NVFP4 tok/s</th><th class='num'>Speedup</th><th class='num'>k3 KL</th><th class='num'>TIS Clipped</th></tr></thead><tbody>" + "".join(qual_rows) + "</tbody></table>" if qual_rows else "<p class='meta'>No qualification sweep recorded.</p>"}
  </div>

  <div class="panel"><h2>2. Throughput, Step Wall-Time &amp; B300 MFU</h2>
    {rollout_svg}
    <table><thead><tr><th>Arm</th><th>Variant</th><th>Rollout Prec</th><th class="num">Tile</th><th class="num">Param Delta</th><th class="num">Rollout tok/s</th><th class="num">Rollout</th><th class="num">Logprobs</th><th class="num">Update</th><th class="num">Sync</th><th class="num">Step Total</th><th class="num">Learner MFU</th><th class="num">Mean k3 KL</th><th class="num">Peak VRAM/GPU</th></tr></thead><tbody>{"".join(arm_rows)}</tbody></table>
  </div>

  <div class="panel"><h2>3. GRPO RL Dynamics</h2>
    {reward_svg}
    {kl_svg}
    {len_svg}
  </div>

  <div class="panel"><h2>4. Capability Evaluation (Heldout-128 &amp; AIME24-26)</h2>
    {cap_svg}
    <table><thead><tr><th>Arm</th><th class="num">Reward (first4 -> last4)</th><th class="num">Train EOS%</th><th class="num">Heldout Step0</th><th class="num">Heldout Final</th><th class="num">AIME Step0</th><th class="num">AIME Final</th><th class="num">Delta vs Normal-NVFP4</th><th class="num">AIME EOS%</th></tr></thead><tbody>{"".join(cap_rows)}</tbody></table>
  </div>
</div>
</body>
</html>
"""


def render_campaign_reports(
    campaign_dir: Path,
    *,
    recipe: dict[str, Any] | None = None,
    qualify_payload: dict[str, Any] | None = None,
    arm_payloads: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Generate and write ``LEADERBOARD.json``, ``SUMMARY.md``, and ``REPORT.html``."""
    campaign_dir = Path(campaign_dir)
    campaign_dir.mkdir(parents=True, exist_ok=True)
    payload = build_campaign_leaderboard(
        campaign_dir,
        recipe=recipe,
        qualify_payload=qualify_payload,
        arm_payloads=arm_payloads,
    )
    leaderboard_path = campaign_dir / "LEADERBOARD.json"
    summary_path = campaign_dir / "SUMMARY.md"
    html_path = campaign_dir / "REPORT.html"

    atomic_write_json(leaderboard_path, payload, allow_nan=False, sort_keys=False)
    summary_path.write_text(_render_summary_markdown(payload), encoding="utf-8")
    html_path.write_text(_render_html_report(payload), encoding="utf-8")
    return {
        "leaderboard": leaderboard_path,
        "summary": summary_path,
        "html": html_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Qwen3.8 MoE RL campaign reports.")
    parser.add_argument("--campaign-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = render_campaign_reports(args.campaign_dir)
    for key, path in paths.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
