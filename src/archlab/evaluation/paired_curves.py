"""Shared training-ledger readers, equal-token TensorBoard comparisons, and paired curve plots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from archlab.artifacts import atomic_write_json


def jsonl_rows(path, *, missing_ok=False):
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    return decode_jsonl(path.read_bytes())


def decode_jsonl(raw):
    rows = []
    lines = raw.split(b"\n")
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not raw.endswith(b"\n"):
                break
            raise
        if not isinstance(value, dict):
            raise ValueError("a training ledger must contain JSON objects")
        rows.append(value)
    return rows


def read_training_run(directory, *, include_history=True):
    directory = Path(directory)
    files = [directory / "train-metrics.jsonl"]
    history = directory / "prior-phase-metrics.jsonl"
    if include_history and history.exists():
        files.insert(0, history)
    rows, sources = [], []
    for path in files:
        raw = path.read_bytes()
        part = decode_jsonl(raw)
        rows.extend(part)
        sources.append(
            {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "rows": len(part),
            }
        )
    validate_training_rows(rows)
    return rows, sources


def validate_training_rows(rows):
    if not rows:
        raise ValueError("empty training ledger")
    previous_step = rows[0]["step"] - 1
    consumed = rows[0]["consumed_supervised_tokens"] - rows[0]["supervised_tokens"]
    if consumed < 0:
        raise ValueError("negative initial token cursor")
    for row in rows:
        if row["step"] != previous_step + 1:
            raise ValueError("non-contiguous training steps")
        if row["supervised_tokens"] <= 0 or not math.isfinite(row["loss"]):
            raise ValueError("invalid token count or nonfinite loss")
        consumed += row["supervised_tokens"]
        if row["consumed_supervised_tokens"] != consumed:
            raise ValueError("token ledger differs from cumulative cursor")
        previous_step = row["step"]


def matched_rows(first, second):
    """Match actual update/data cursors; never interpolate unmatched updates."""
    validate_training_rows(first)
    validate_training_rows(second)
    left = {row["step"]: row for row in first}
    right = {row["step"]: row for row in second}
    steps = sorted(left.keys() & right.keys())
    if not steps:
        raise ValueError("runs have no common training steps")
    fields = (
        "consumed_supervised_tokens",
        "supervised_tokens",
        "input_tokens",
        "window_cursor",
        "learning_rate",
    )
    for step in steps:
        for field in fields:
            if field in left[step] or field in right[step]:
                if (
                    field not in left[step]
                    or field not in right[step]
                    or left[step][field] != right[step][field]
                ):
                    raise ValueError(f"paired {field} differs at step {step}")
    return [left[s] for s in steps], [right[s] for s in steps]


def token_window_mean(rows, low, high):
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("token window must have finite increasing bounds")
    total = weight = 0.0
    for row in rows:
        end = row["consumed_supervised_tokens"]
        overlap = max(0, min(end, high) - max(end - row["supervised_tokens"], low))
        weight += overlap
        total += overlap * row["loss"]
    if weight <= 0:
        raise ValueError("empty token window")
    return total / weight


def token_smooth(rows, width):
    import numpy as np

    if width <= 0:
        raise ValueError("smoothing token count must be positive")
    validate_training_rows(rows)
    end = np.array([r["consumed_supervised_tokens"] for r in rows], dtype=float)
    count = np.array([r["supervised_tokens"] for r in rows], dtype=float)
    loss = np.array([r["loss"] for r in rows], dtype=float)
    start = end[0] - count[0]
    cumulative = np.r_[0.0, np.cumsum(count * loss)]
    beginning = np.maximum(start, end - width)
    values = (cumulative[1:] - np.interp(beginning, np.r_[start, end], cumulative)) / (
        end - beginning
    )
    return end, values


def trailing_means(values, window):
    return [statistics.fmean(values[max(0, i + 1 - window) : i + 1]) for i in range(len(values))]


def read_run(label, directory, loss_tag, tokens_per_step, block_tokens):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    directory = Path(directory)
    if block_tokens % tokens_per_step:
        raise ValueError("comparison blocks must contain an integer number of native steps")
    per_block = block_tokens // tokens_per_step
    accumulator = EventAccumulator(str(directory / "tensorboard"), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    events = {event.step: event for event in accumulator.Scalars(loss_tag)}
    points = []
    for block in range(1, max(events) // per_block + 1):
        steps = range((block - 1) * per_block + 1, block * per_block + 1)
        if not all(step in events for step in steps):
            continue
        selected = [events[step] for step in steps]
        points.append(
            {
                "block": block,
                "step": selected[-1].step,
                "tokens": block * block_tokens,
                "ce": statistics.fmean(item.value for item in selected),
                "wall_time": selected[-1].wall_time,
            }
        )
    if not points:
        raise ValueError("no complete token blocks")
    validation_tag = f"{loss_tag} validation"
    validation = (
        [{"step": e.step, "tokens": e.step * tokens_per_step, "ce": e.value} for e in accumulator.Scalars(validation_tag)]
        if validation_tag in tags
        else []
    )
    contract_file = directory / "RUN_CONTRACT.json"
    contract = json.loads(contract_file.read_text()) if contract_file.exists() else {}
    rates = {e.step: e.value for e in accumulator.Scalars("learning-rate")} if "learning-rate" in tags else {}
    return {
        "label": label,
        "directory": str(directory),
        "loss_tag": loss_tag,
        "tokens_per_optimizer_step": tokens_per_step,
        "points": points,
        "validation": validation,
        "validation_loss_tag": validation_tag,
        "latest_learning_rate": rates.get(max(events)),
        "contract": contract,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("LABEL", "DIRECTORY")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoothing-tokens", type=int, default=5_000_000)
    parser.add_argument("--summary-tokens", type=int, default=10_000_000)
    parser.add_argument("--current-phase-only", action="store_true")
    parser.add_argument("--title", default="Paired training at matched token counts")
    args = parser.parse_args()
    if len(args.run) != 2 or len({label for label, _ in args.run}) != 2:
        parser.error("provide exactly two runs with distinct labels")
    if min(args.smoothing_tokens, args.summary_tokens) <= 0:
        parser.error("token windows must be positive")
    loaded = [
        read_training_run(path, include_history=not args.current_phase_only) for _, path in args.run
    ]
    paired = matched_rows(loaded[0][0], loaded[1][0])
    stop = paired[0][-1]["consumed_supervised_tokens"]
    start = paired[0][0]["consumed_supervised_tokens"] - paired[0][0]["supervised_tokens"]
    low = max(start, stop - args.summary_tokens)
    summary = {
        "matched_steps": [paired[0][0]["step"], paired[0][-1]["step"]],
        "matched_token_interval": [start, stop],
        "summary_token_interval": [low, stop],
        "smoothing_tokens": args.smoothing_tokens,
        "runs": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for index, (label, path) in enumerate(args.run):
        rows, sources = loaded[index]
        summary["runs"][label] = {
            "directory": str(Path(path).resolve()),
            "sources": sources,
            "latest_step": rows[-1]["step"],
            "latest_tokens": rows[-1]["consumed_supervised_tokens"],
            "matched_token_weighted_ce": token_window_mean(paired[index], low, stop),
        }
        (args.output / f"run-{index}-snapshot.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    labels = [label for label, _ in args.run]
    summary["first_minus_second_ce"] = (
        summary["runs"][labels[0]]["matched_token_weighted_ce"]
        - summary["runs"][labels[1]]["matched_token_weighted_ce"]
    )
    atomic_write_json(args.output / "SUMMARY.json", summary, allow_nan=False)
    with (args.output / "matched-training-curves.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "supervised_tokens", *labels])
        for left, right in zip(*paired, strict=True):
            writer.writerow(
                [left["step"], left["consumed_supervised_tokens"], left["loss"], right["loss"]]
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axis, delta) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    curves = []
    for (label, _), rows in zip(args.run, paired, strict=True):
        x, y = token_smooth(rows, args.smoothing_tokens)
        curves.append(y)
        axis.plot(x / 1e6, y, label=label)
    delta.plot(x / 1e6, curves[0] - curves[1])
    delta.axhline(0, color="gray", linewidth=1)
    axis.set(title=args.title, ylabel="Token-weighted training cross-entropy")
    delta.set(xlabel="Supervised training tokens (millions)", ylabel=f"{labels[0]} − {labels[1]}")
    axis.legend(frameon=False)
    for subplot in (axis, delta):
        subplot.grid(alpha=0.2)
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"learning-curve-comparison.{extension}", dpi=170)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
