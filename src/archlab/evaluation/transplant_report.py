"""Self-contained campaign summarizer and offline HTML/SVG report generator for transplantation runs."""

from __future__ import annotations

import html
import json
import math
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_BF16_PEAK_FLOPS = float(os.environ.get("ARCHLAB_PEAK_BF16_FLOPS", "1.0e15"))


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def _format_smart_components(cfg: dict[str, Any]) -> str:
    tags: list[str] = []
    if cfg.get("mlp_activation", "swiglu") != "swiglu":
        cap = cfg.get("mlp_softcap", 30.0)
        tags.append(f"softcap({cap:g})")
    if cfg.get("qk_norm_mode", "rmsnorm") != "rmsnorm":
        clip = cfg.get("qk_l2_clip_threshold", 8.0)
        tags.append(f"qkclip({clip:g})")
    if cfg.get("block_attn_res", False):
        tags.append("attnres")
    return "+".join(tags) if tags else "none"


def _load_step_metrics(run_dir: Path) -> list[dict[str, Any]]:
    for name in ("metrics.jsonl", "steps.jsonl"):
        p = run_dir / name
        if not p.is_file():
            continue
        rows: list[dict[str, Any]] = []
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "step":
                rows.append(ev)
        if rows:
            return rows
    return []


def _steady_state_timing(
    steps: list[dict[str, Any]],
    *,
    tokens_per_step: int,
    warmup_steps: int = 2,
    world_size: int = 8,
) -> tuple[float | None, float | None]:
    """Compute steady-state step_sec and tokens/sec across timed s2 steps excluding warmup."""
    s2_steps = [s for s in steps if s.get("stage", "s2") == "s2" and (s.get("step", 0) or 0) > warmup_steps]
    if not s2_steps:
        s2_steps = [s for s in steps if (s.get("step", 0) or 0) > warmup_steps]
    if not s2_steps:
        s2_steps = steps
    secs = [float(s["step_sec"]) for s in s2_steps if s.get("step_sec") and float(s["step_sec"]) > 0.0]
    if not secs or not tokens_per_step:
        return None, None
    mean_sec = sum(secs) / len(secs)
    tok_per_sec = float(tokens_per_step) / mean_sec
    return mean_sec, tok_per_sec


def _fmt_num(val: float | None, fmt: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "-"
    return f"{val * scale:{fmt}}{suffix}"


def _svg_bar_chart(
    title: str,
    subtitle: str,
    items: list[tuple[str, float, str, str]],
    *,
    max_val: float | None = None,
    unit: str = "%",
    width: int = 920,
) -> str:
    if not items:
        return ""
    max_v = max_val if max_val is not None else max(v for _, v, _, _ in items) * 1.15
    max_v = max(max_v, 1e-6)
    row_h = 28
    pad_l, pad_r, pad_t, pad_b = 270, 95, 48, 22
    height = pad_t + len(items) * row_h + pad_b
    chart_w = width - pad_l - pad_r
    bars: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(title)}">',
        f'<text x="14" y="22" class="chart-title">{html.escape(title)}</text>',
        f'<text x="14" y="38" class="chart-sub">{html.escape(subtitle)}</text>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        x = pad_l + frac * chart_w
        bars.append(
            f'<line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{height - pad_b}" class="grid-line"/>'
        )
        label_v = frac * max_v
        bars.append(
            f'<text x="{x:.1f}" y="{height - 6}" text-anchor="middle" class="axis-lbl">{label_v:.1f}{unit}</text>'
        )
    for idx, (label, val, color, note) in enumerate(items):
        y = pad_t + idx * row_h + 4
        bar_w = max(0.0, min(chart_w, (val / max_v) * chart_w))
        bars.append(
            f'<text x="{pad_l - 8}" y="{y + 14}" text-anchor="end" class="bar-lbl">{html.escape(label[:36])}</text>'
        )
        bars.append(
            f'<rect x="{pad_l}" y="{y + 2}" width="{bar_w:.1f}" height="18" rx="3" fill="{color}"/>'
        )
        bars.append(
            f'<text x="{pad_l + bar_w + 6:.1f}" y="{y + 15}" class="val-lbl">{html.escape(note)}</text>'
        )
    bars.append("</svg>")
    return "\n".join(bars)


def _svg_line_chart(
    title: str,
    subtitle: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    *,
    y_label: str = "KL",
    width: int = 920,
    height: int = 300,
) -> str:
    valid = [(name, color, pts) for name, color, pts in series if len(pts) >= 2]
    if not valid:
        return ""
    all_x = [x for _, _, pts in valid for x, _ in pts]
    all_y = [y for _, _, pts in valid for _, y in pts if math.isfinite(y)]
    if not all_x or not all_y:
        return ""
    x_min, x_max = min(all_x), max(all_x)
    y_min = max(0.0, min(all_y) * 0.95)
    y_max = min(max(all_y) * 1.05, max(y_min + 0.1, sorted(all_y)[int(0.95 * (len(all_y) - 1))] * 1.3))
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 0.1

    pad_l, pad_r, pad_t, pad_b = 58, 220, 48, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        clamped = min(max(y, y_min), y_max)
        return pad_t + (1.0 - (clamped - y_min) / (y_max - y_min)) * plot_h

    out: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(title)}">',
        f'<text x="14" y="22" class="chart-title">{html.escape(title)}</text>',
        f'<text x="14" y="38" class="chart-sub">{html.escape(subtitle)}</text>',
    ]
    for tick in range(5):
        frac = tick / 4.0
        yy = pad_t + (1.0 - frac) * plot_h
        yv = y_min + frac * (y_max - y_min)
        out.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" class="grid-line"/>')
        out.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis-lbl">{yv:.2f}</text>')
    for tick in range(5):
        frac = tick / 4.0
        xx = pad_l + frac * plot_w
        xv = x_min + frac * (x_max - x_min)
        out.append(f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="middle" class="axis-lbl">{int(xv)}</text>')
    out.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" class="axis-lbl" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
    )
    for idx, (name, color, pts) in enumerate(valid[:10]):
        stride = max(1, len(pts) // 160)
        sampled = pts[::stride]
        if sampled[-1] != pts[-1]:
            sampled.append(pts[-1])
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(sampled))
        out.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.0" stroke-linecap="round"/>')
        ly = pad_t + 14 + idx * 20
        lx = pad_l + plot_w + 14
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{lx + 22}" y="{ly}" class="legend-lbl">{html.escape(name[:26])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _render_html_report(
    payload: dict[str, Any],
    curves: dict[str, list[tuple[float, float]]],
    campaign_name: str,
) -> str:
    records = payload["runs"]
    palette = [
        "#2563eb",
        "#16a34a",
        "#ea580c",
        "#9333ea",
        "#dc2626",
        "#0891b2",
        "#ca8a04",
        "#db2777",
        "#4f46e5",
        "#059669",
    ]
    prec_colors = {
        "bf16": "#475569",
        "mxfp8": "#2563eb",
        "nvfp4-4bit": "#16a34a",
        "nvfp4-4bit-bwd": "#ea580c",
    }

    mfu_bars = []
    for r in sorted(records, key=lambda x: x.get("s2_training_mfu") or 0.0, reverse=True)[:18]:
        mfu = r.get("s2_training_mfu")
        if mfu is None:
            continue
        tok_s = r.get("steady_tok_per_sec")
        tok_note = f"{100 * mfu:.2f}%" + (f" ({tok_s / 1e3:.1f}k tok/s)" if tok_s else "")
        mfu_bars.append(
            (
                r["run_id"],
                100.0 * mfu,
                prec_colors.get(r.get("precision") or "bf16", "#2563eb"),
                tok_note,
            )
        )

    ce_bars = []
    for r in sorted(
        [x for x in records if x.get("ce_4096") is not None],
        key=lambda x: x["ce_4096"],
    )[:18]:
        p1 = r.get("pass_at_1")
        note = f"{r['ce_4096']:.4f}" + (f" | Pass@1 {100 * p1:.1f}%" if p1 is not None else "")
        ce_bars.append(
            (
                r["run_id"],
                float(r["ce_4096"]),
                prec_colors.get(r.get("precision") or "bf16", "#16a34a"),
                note,
            )
        )

    line_series = []
    for idx, r in enumerate(records[:10]):
        pts = curves.get(r["run_id"], [])
        if pts:
            line_series.append((r["run_id"], palette[idx % len(palette)], pts))

    best_mfu_run = max(
        (r for r in records if r.get("s2_training_mfu") is not None),
        key=lambda x: x["s2_training_mfu"],
        default=None,
    )
    best_ce_run = min(
        (r for r in records if r.get("ce_4096") is not None),
        key=lambda x: x["ce_4096"],
        default=None,
    )
    best_math_run = max(
        (r for r in records if r.get("pass_at_1") is not None),
        key=lambda x: x["pass_at_1"],
        default=None,
    )
    # Pair NVFP4 vs matched BF16 baseline (same topology, sequence, nominal_tokens, smart_components)
    bf16_index = {
        (
            r.get("topology"),
            r.get("stage_mode"),
            r.get("sequence"),
            round((r.get("nominal_tokens") or 0) / 1e7),
            r.get("smart_components"),
        ): r
        for r in records
        if (r.get("precision") or "bf16") == "bf16"
    }
    speedup_rows: list[str] = []
    for r in records:
        prec = r.get("precision") or "bf16"
        if prec == "bf16":
            continue
        key = (
            r.get("topology"),
            r.get("stage_mode"),
            r.get("sequence"),
            round((r.get("nominal_tokens") or 0) / 1e7),
            r.get("smart_components"),
        )
        base = bf16_index.get(key) or bf16_index.get((*key[:4], "none"))
        if not base:
            continue
        mfu_delta = (
            ((r["s2_training_mfu"] / base["s2_training_mfu"]) - 1.0) * 100.0
            if r.get("s2_training_mfu") and base.get("s2_training_mfu")
            else None
        )
        tok_delta = (
            ((r["steady_tok_per_sec"] / base["steady_tok_per_sec"]) - 1.0) * 100.0
            if r.get("steady_tok_per_sec") and base.get("steady_tok_per_sec")
            else None
        )
        ce_delta = (
            r["ce_4096"] - base["ce_4096"]
            if r.get("ce_4096") is not None and base.get("ce_4096") is not None
            else None
        )
        speedup_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r['run_id'])}</code></td>"
            f"<td><code>{html.escape(base['run_id'])}</code></td>"
            f"<td><span class='badge badge-{html.escape(prec)}'>{html.escape(prec)}</span></td>"
            f"<td>{html.escape(str(r.get('smart_components') or 'none'))}</td>"
            f"<td class='num'>{_fmt_num(r.get('s2_training_mfu'), '.2f', 100.0, '%')}</td>"
            f"<td class='num'>{_fmt_num(base.get('s2_training_mfu'), '.2f', 100.0, '%')}</td>"
            f"<td class='num'><b>{_fmt_num(mfu_delta, '+.2f', 1.0, '%')}</b></td>"
            f"<td class='num'>{_fmt_num(tok_delta, '+.2f', 1.0, '%')}</td>"
            f"<td class='num'>{_fmt_num(ce_delta, '+.4f')}</td>"
            "</tr>"
        )

    main_rows: list[str] = []
    for r in records:
        prec = r.get("precision") or "bf16"
        p_delta = r.get("param_delta")
        p_delta_str = f"{p_delta:+,}" if isinstance(p_delta, int) else "-"
        tok_m = f"{round((r.get('nominal_tokens') or 0) / 1e6)}M"
        main_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r['run_id'])}</code></td>"
            f"<td><code>{html.escape(str(r.get('topology') or '-'))}</code></td>"
            f"<td><span class='badge badge-{html.escape(prec)}'>{html.escape(prec)}</span></td>"
            f"<td><code>{html.escape(str(r.get('smart_components') or 'none'))}</code></td>"
            f"<td class='num'>{html.escape(p_delta_str)}</td>"
            f"<td class='num'>{tok_m} (L={r.get('sequence') or '-'})</td>"
            f"<td class='num'>{_fmt_num(r.get('steady_tok_per_sec'), ',.0f', 1.0)}</td>"
            f"<td class='num'><b>{_fmt_num(r.get('s2_training_mfu'), '.2f', 100.0, '%')}</b></td>"
            f"<td class='num'>{_fmt_num(r.get('ce_512'), '.4f')}</td>"
            f"<td class='num'>{_fmt_num(r.get('ce_2048'), '.4f')}</td>"
            f"<td class='num'><b>{_fmt_num(r.get('ce_4096'), '.4f')}</b></td>"
            f"<td class='num'>{_fmt_num(r.get('pass_at_1'), '.2f', 100.0, '%')}</td>"
            f"<td class='num'>{_fmt_num(r.get('rollout_teacher_kl'), '.4f')}</td>"
            f"<td class='num'>{_fmt_num(r.get('wall_seconds'), '.1f', 1.0, 's')}</td>"
            "</tr>"
        )

    mfu_svg = _svg_bar_chart(
        "Stage-2 Training MFU & Throughput (GPU)",
        "Computed using ARCHLAB_PEAK_BF16_FLOPS dense BF16 peak over timed steady-state s2 steps (post warmup).",
        mfu_bars,
        unit="%",
    )
    ce_svg = _svg_bar_chart(
        "Held-Out Validation CE@4096 (Lower is Better)",
        "Controlled parent, token budget, data order, and mask across precisions & smart components.",
        ce_bars,
        unit="",
    )
    kl_svg = _svg_line_chart(
        "Stage-2 Distillation KL Trajectory (Teacher -> Student)",
        "Per-step distillation KL over training steps from metrics.jsonl.",
        line_series,
        y_label="KL",
    )

    best_mfu_html = (
        f"<b>{100 * best_mfu_run['s2_training_mfu']:.2f}%</b><div class='card-sub'>{html.escape(best_mfu_run['run_id'])} ({html.escape(best_mfu_run.get('precision') or 'bf16')})</div>"
        if best_mfu_run
        else "-"
    )
    best_ce_html = (
        f"<b>{best_ce_run['ce_4096']:.4f}</b><div class='card-sub'>{html.escape(best_ce_run['run_id'])}</div>"
        if best_ce_run
        else "-"
    )
    best_math_html = (
        f"<b>{100 * best_math_run['pass_at_1']:.2f}%</b><div class='card-sub'>{html.escape(best_math_run['run_id'])}</div>"
        if best_math_run
        else "-"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ArchLab Transplant Report — {html.escape(campaign_name)}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
    --ink: #0f172a; --muted: #475569; --accent: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: var(--bg); color: var(--ink); line-height: 1.5; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 28px 24px 60px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 22px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card-lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .card-val {{ font-size: 24px; margin-top: 4px; }}
  .card-sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; word-break: break-word; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; overflow-x: auto; }}
  h2 {{ margin: 0 0 12px; font-size: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; color: #fff; }}
  .badge-bf16 {{ background: #475569; }}
  .badge-mxfp8 {{ background: #2563eb; }}
  .badge-nvfp4-4bit {{ background: #16a34a; }}
  .badge-nvfp4-4bit-bwd {{ background: #ea580c; }}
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
  <h1>ArchLab Hybrid &amp; NVFP4 Smart-Component Campaign Report</h1>
  <div class="meta">
    Campaign: <code>{html.escape(campaign_name)}</code> &middot;
    Completed runs: <b>{len(records)}</b> &middot;
    Updated: <code>{html.escape(payload['updated_at'])}</code> &middot;
    Hardware: GPU (dense BF16 peak ARCHLAB_PEAK_BF16_FLOPS)
  </div>

  <div class="cards">
    <div class="card"><div class="card-lbl">Completed Runs</div><div class="card-val"><b>{len(records)}</b></div><div class="card-sub">multi-GPU node</div></div>
    <div class="card"><div class="card-lbl">Peak Stage-2 MFU</div><div class="card-val">{best_mfu_html}</div></div>
    <div class="card"><div class="card-lbl">Lowest Val CE@4096</div><div class="card-val">{best_ce_html}</div></div>
    <div class="card"><div class="card-lbl">Highest Math Pass@1</div><div class="card-val">{best_math_html}</div></div>
  </div>

  <div class="panel">
    <h2>Throughput, MFU &amp; Quality Visualizations</h2>
    {mfu_svg}
    {ce_svg}
    {kl_svg}
  </div>

  <div class="panel">
    <h2>Paired Precision Speedup vs Matched BF16 Controls</h2>
    <table>
      <thead>
        <tr>
          <th>Quantized Run</th><th>Matched BF16</th><th>Precision</th><th>Smart Components</th>
          <th class="num">Quant S2 MFU</th><th class="num">BF16 S2 MFU</th>
          <th class="num">MFU Delta</th><th class="num">Tok/s Delta</th><th class="num">CE@4096 Delta</th>
        </tr>
      </thead>
      <tbody>{''.join(speedup_rows) or '<tr><td colspan="9">No matched BF16 pairs recorded yet.</td></tr>'}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Full Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Run ID</th><th>Topology</th><th>Precision</th><th>Smart Components</th>
          <th class="num">Param Delta</th><th class="num">Budget</th>
          <th class="num">Steady Tok/s</th><th class="num">S2 MFU</th>
          <th class="num">CE@512</th><th class="num">CE@2048</th><th class="num">CE@4096</th>
          <th class="num">Math Pass@1</th><th class="num">Rollout KL</th><th class="num">Wall</th>
        </tr>
      </thead>
      <tbody>{''.join(main_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def generate_campaign_report(nas_campaign_root: str | Path) -> dict[str, Any]:
    """Scan completed RUN.json receipts and publish LEADERBOARD.json, SUMMARY.md, and REPORT.html."""
    root = Path(nas_campaign_root)
    runs_dir = root / "runs"
    records: list[dict[str, Any]] = []
    curves: dict[str, list[tuple[float, float]]] = {}

    if runs_dir.is_dir():
        for run_dir in sorted(runs_dir.iterdir()):
            run_json = run_dir / "RUN.json"
            if not run_json.is_file():
                continue
            d = json.loads(run_json.read_text(encoding="utf-8"))
            ev = d.get("eval_final") or {}
            rm = ev.get("rollout_math") or {}
            pre = d.get("eval_pre_s3") or {}
            cfg = d.get("config") or {}
            arch = d.get("architecture") or {}
            eq_plan = d.get("equal_flop_plan") or {}
            steps = _load_step_metrics(run_dir)
            warmup_steps = int(cfg.get("warmup_measure_steps", 2) or 2)
            tok_per_step = int(eq_plan.get("tokens_per_step") or 0)
            steady_sec, steady_tok_s = _steady_state_timing(
                steps,
                tokens_per_step=tok_per_step,
                warmup_steps=warmup_steps,
                world_size=int(d.get("world_size") or 8),
            )
            run_id = d["run_id"]
            if steps:
                curves[run_id] = [
                    (float(i + 1), float(s["kl"]))
                    for i, s in enumerate(steps)
                    if s.get("kl") is not None and math.isfinite(float(s["kl"]))
                ]

            base_params = d.get("base_params")
            student_params = d.get("student_params") or arch.get("parameters")
            param_delta = d.get("param_delta")
            if param_delta is None and base_params is not None and student_params is not None:
                param_delta = int(student_params) - int(base_params)

            records.append(
                {
                    "run_id": run_id,
                    "topology": cfg.get("topology"),
                    "precision": cfg.get("precision") or arch.get("precision") or "bf16",
                    "smart_components": _format_smart_components(cfg),
                    "stage_mode": cfg.get("stage_mode"),
                    "lr_schedule": cfg.get("lr_schedule"),
                    "nominal_tokens": cfg.get("nominal_tokens"),
                    "sequence": cfg.get("sequence"),
                    "s2_full_cooldown": cfg.get("s2_full_cooldown", False),
                    "seed": cfg.get("seed"),
                    "base_params": base_params,
                    "student_params": student_params,
                    "param_delta": param_delta,
                    "s2_training_mfu": d.get("s2_training_mfu"),
                    "training_mfu": d.get("training_mfu"),
                    "steady_step_sec": steady_sec,
                    "steady_tok_per_sec": steady_tok_s,
                    "timed_scope": f"s2 steps > {warmup_steps} (dense BF16 peak ARCHLAB_PEAK_BF16_FLOPS)",
                    "ce_512": ev.get("ce_512"),
                    "kl_512": ev.get("kl_512"),
                    "ce_2048": ev.get("ce_2048"),
                    "ce_4096": ev.get("ce_4096"),
                    "pre_s3_ce_4096": pre.get("ce_4096"),
                    "pass_at_1": rm.get("pass_at_1"),
                    "rollout_teacher_kl": rm.get("rollout_teacher_kl"),
                    "wall_seconds": d.get("wall_seconds"),
                    "host": d.get("host"),
                }
            )

    records.sort(key=lambda r: (r["ce_4096"] if r["ce_4096"] is not None else 999.0))
    payload: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "completed_runs": len(records),
        "dense_bf16_peak_per_gpu": DEFAULT_BF16_PEAK_FLOPS,
        "runs": records,
    }
    atomic_write_json(root / "LEADERBOARD.json", payload)

    lines = [
        f"# Transplant Campaign Leaderboard ({root.name})",
        "",
        f"- **Completed runs:** {len(records)}",
        f"- **Updated:** `{payload['updated_at']}`",
        "- **MFU Basis:** GPU dense BF16 peak `ARCHLAB_PEAK_BF16_FLOPS` over steady-state `s2` steps after warmup.",
        "",
        "| Run ID | Topology | Precision | Smart Components | Param Delta | Tokens | Steady Tok/s | S2 MFU | CE@512 | CE@2048 | CE@4096 | Math Pass@1 | Rollout KL |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        mfu_s = f"{100 * r['s2_training_mfu']:.2f}%" if r["s2_training_mfu"] else "-"
        tok_s = f"{r['steady_tok_per_sec']:,.0f}" if r["steady_tok_per_sec"] else "-"
        p_delta = f"{r['param_delta']:+,}" if isinstance(r["param_delta"], int) else "-"
        c5 = f"{r['ce_512']:.5f}" if r["ce_512"] is not None else "-"
        c2 = f"{r['ce_2048']:.5f}" if r["ce_2048"] is not None else "-"
        c4 = f"{r['ce_4096']:.5f}" if r["ce_4096"] is not None else "-"
        p1 = f"{100 * r['pass_at_1']:.2f}%" if r["pass_at_1"] is not None else "-"
        rkl = f"{r['rollout_teacher_kl']:.4f}" if r["rollout_teacher_kl"] is not None else "-"
        tok_m = f"{round((r['nominal_tokens'] or 0) / 1e6)}M"
        lines.append(
            f"| `{r['run_id']}` | `{r['topology']}` | `{r['precision']}` | `{r['smart_components']}` | "
            f"{p_delta} | {tok_m} | {tok_s} | **{mfu_s}** | {c5} | {c2} | {c4} | {p1} | {rkl} |"
        )
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    html_doc = _render_html_report(payload, curves, root.name)
    (root / "REPORT.html").write_text(html_doc, encoding="utf-8")
    return payload
