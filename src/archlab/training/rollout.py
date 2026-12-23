from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

"""Validate upstream trajectories; do not copy their token transport or scheduler."""



class Trajectory(Protocol):
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None
    generation_spans: list[tuple[int, int]]
    extra_fields: dict[str, Any]
    reward_info: dict[str, Any]


@dataclass(frozen=True)
class RolloutMetadata:
    question_id: str
    group_id: str
    response_id: str
    session_id: int
    policy_version_first: int
    policy_version_last: int
    termination_reason: Literal["completed", "truncated"]
    rng_identity: str
    # Backend scheduling affects RNG consumption: this is identity, not a claim
    # that the engine seed alone can replay an asynchronous request bit-exactly.
    rng_replayable: bool
    generated_tokens: int
    observation_tokens: int
    native_eos_tokens: int
    terminal_native_eos: bool
    context_limit_reached: bool


def validate_trajectory(trajectory: Trajectory, *, question_id: str, group_id: str,
                        response_id: str, session_id: int, context: int, eos_ids: set[int],
                        rng_identity: str) -> RolloutMetadata:
    if not all(isinstance(x, str) and x for x in (question_id, group_id, response_id, rng_identity)):
        raise ValueError("rollout identity is incomplete")
    if type(session_id) is not int or session_id < 0:
        raise ValueError("invalid rollout session")
    prompt, response, mask = trajectory.prompt_ids, trajectory.response_ids, trajectory.response_mask
    if not prompt or not response or len(prompt) + len(response) > context:
        raise ValueError("empty or over-context trajectory")
    if any(type(t) is not int or t < 0 for t in (*prompt, *response)):
        raise ValueError("invalid token IDs")
    logprobs = trajectory.response_logprobs
    if logprobs is None or len(response) != len(mask) or len(mask) != len(logprobs):
        raise ValueError("response tokens, masks and behavior probabilities must align")
    expected = [0] * len(response)
    previous = 0
    for start, end in trajectory.generation_spans:
        if not 0 <= previous <= start < end <= len(response):
            raise ValueError("generation spans overlap or are out of order")
        expected[start:end] = [1] * (end - start)
        previous = end
    if not any(expected) or mask != expected:
        raise ValueError("loss mask must select exactly the generated spans")
    if any(not math.isfinite(p) or (not m and p != 0) for p, m in zip(logprobs, mask, strict=True)):
        raise ValueError("non-finite behavior probabilities or unmasked tool observations")
    versions = [trajectory.extra_fields.get(k) for k in ("min_global_steps", "max_global_steps")]
    if any(type(v) is not int or v < 0 for v in versions) or versions[0] > versions[1]:
        raise ValueError("backend must report the actual policy version span")
    reason = trajectory.reward_info.get("termination_kind")
    if reason not in {"completed", "truncated"}:
        raise ValueError("missing or inadmissible termination reason")
    generated = [t for t, m in zip(response, mask, strict=True) if m]
    return RolloutMetadata(
        question_id, group_id, response_id, session_id, *versions, reason, rng_identity, False,
        len(generated), len(response) - len(generated), sum(t in eos_ids for t in generated),
        generated[-1] in eos_ids, len(prompt) + len(response) == context,
    )


class RolloutContract:
    """Optional Uni-Agent boundary callback, shared by all rollout backends."""

    def __init__(self, config):
        root = Path(config.actor_rollout_ref.model.path)
        generation = json.loads((root / "generation_config.json").read_text())
        eos = generation["eos_token_id"]
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos)
        if not self.eos_ids or any(type(x) is not int or x < 0 for x in self.eos_ids):
            raise ValueError("invalid native generation EOS contract")
        rollout = config.actor_rollout_ref.rollout
        self.context = int(rollout.max_model_len)
        self.rng_scope = f"{rollout.name}:engine-seed={rollout.seed}:backend-managed"
        self.mask_unfinished = bool(rollout.get("custom", {}).get(
            "agent_framework", {}).get("mask_unfinished_episode", False))

    def __call__(self, *, trajectory, sample_fields, group_id, response_id, session_id):
        metadata = validate_trajectory(
            trajectory, question_id=sample_fields["extra_info"]["instance_id"],
            group_id=group_id, response_id=response_id, session_id=session_id, context=self.context,
            eos_ids=self.eos_ids, rng_identity=f"{self.rng_scope}:{response_id}",
        )
        if self.mask_unfinished and trajectory.reward_info.get("finished") is not (
            metadata.termination_reason == "completed"
        ):
            raise ValueError("agent termination must set finished before stock unfinished-episode masking")
        return asdict(metadata)


"""What agentic RL rollouts say about learning and waste, read from Uni-Agent session logs.

Sessions live in <agents>/step_N/<session>/session.json (task = dataset_index, a row of the training snapshot in use
at that step; reward_score; num_turns). One task at one step is a GRPO group. Reports:
- waste: share of groups (and session time) where every rollout failed; GRPO gives them no gradient;
- learning: per task, success on later visits minus the first visit within one data period (a training-pool change
  starts a new period). Unlike pooled training reward, this is not moved by changing the task mix;
- learnable rows: tasks worth sampling next (success on the last visit, never visited, or a deterministic re-check).
usage: python -m archlab.training.rollout {learning,waste} <agents dir> [--period first:last ...]
       python -m archlab.training.rollout learnable <agents dir> <source parquet> <label> [--write <dir>]
"""




def sessions(agents: Path, first: int = 0, last: int = 10**9, timing: bool = False) -> list[dict]:
    rows = []
    for step_dir in agents.glob("step_*"):
        step = int(step_dir.name.split("_")[1])
        if not first <= step <= last:
            continue
        for path in step_dir.glob("session-*/session.json"):
            try:
                info = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            row = {"step": step, "task": info["dataset_index"], "win": (info.get("reward_score") or 0) > 0,
                   "turns": info.get("num_turns") or 0}
            if timing:
                try:
                    with open(path.parent / "framework.log") as log:
                        start = datetime.strptime(log.read(19), "%Y-%m-%d %H:%M:%S").timestamp()
                    row["seconds"] = max(0.0, path.stat().st_mtime - start)
                except (OSError, ValueError):
                    row["seconds"] = 0.0
            rows.append(row)
    return rows


def bootstrap_mean(values: list[float], *, draws: int = 2000, seed: int = 0) -> tuple[float, list[float]]:
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return sum(values) / len(values), [boots[int(0.025 * draws)], boots[int(0.975 * draws) - 1]]


def learning(rows: list[dict]) -> dict:
    """Per task: later-visit success minus first-visit success (task-bootstrap CI); > 0 means the policy improved."""
    by_task: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rows:
        cell = by_task[row["task"]][row["step"]]
        cell[0] += row["win"]
        cell[1] += 1
    diffs = []
    for steps in by_task.values():
        order = sorted(steps)
        if len(order) < 2:
            continue
        first = steps[order[0]][0] / steps[order[0]][1]
        later = sum(steps[s][0] for s in order[1:]) / sum(steps[s][1] for s in order[1:])
        diffs.append(later - first)
    if not diffs:
        return {"tasks_revisited": 0}
    mean, ci = bootstrap_mean(diffs)
    return {"tasks_revisited": len(diffs), "later_minus_first": mean, "ci95": ci}


def waste(rows: list[dict]) -> dict:
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["step"])].append(row)
    fail = [g for g in groups.values() if not any(r["win"] for r in g)]
    seconds = sum(r.get("seconds", 0.0) for r in rows) or 1.0
    return {"groups": len(groups), "all_fail_group_share": len(fail) / max(1, len(groups)),
            "all_fail_session_seconds_share": sum(r.get("seconds", 0.0) for g in fail for r in g) / seconds,
            "success_rate": sum(r["win"] for r in rows) / max(1, len(rows))}


def learnable_rows(rows: list[dict], total: int, label: str, recheck: float = 0.15) -> list[int]:
    """Rows with a success on their last visit or never visited, plus a deterministic `recheck` share of the rest."""
    last: dict[int, tuple[int, int]] = {}
    for row in rows:
        step, wins = last.get(row["task"], (-1, 0))
        if row["step"] > step:
            last[row["task"]] = (row["step"], int(row["win"]))
        elif row["step"] == step:
            last[row["task"]] = (step, wins + int(row["win"]))

    def recheck_row(row: int) -> bool:
        return int(hashlib.sha256(f"{label}:{row}".encode()).hexdigest(), 16) % 1000 < recheck * 1000

    return [row for row in range(total) if row not in last or last[row][1] > 0 or recheck_row(row)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", choices=("learning", "waste", "learnable"))
    parser.add_argument("agents", type=Path)
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--period", action="append", default=[], help="first:last step window (one per data period)")
    parser.add_argument("--write", type=Path, help="learnable: directory for the filtered parquet and its receipt")
    args = parser.parse_args(argv)
    periods = [tuple(int(x) for x in p.split(":")) for p in args.period] or [(0, 10**9)]
    if args.report in ("learning", "waste"):
        out = {}
        for first, last in periods:
            rows = sessions(args.agents, first, last, timing=args.report == "waste")
            out[f"{first}-{last}"] = learning(rows) if args.report == "learning" else waste(rows)
        print(json.dumps(out, indent=1))
        return
    import pandas as pd

    source, label = Path(args.rest[0]), args.rest[1]
    frame = pd.read_parquet(source)
    keep = learnable_rows(sessions(args.agents, *periods[-1]), len(frame), label)
    receipt = {"source": str(source), "label": label, "source_rows": len(frame), "kept": len(keep), "rows": keep}
    if args.write:
        out = args.write / f"learnable-{label}-{len(keep)}.parquet"
        frame.iloc[keep].reset_index(drop=True).to_parquet(out)
        out.with_suffix(".json").write_text(json.dumps(receipt, indent=1) + "\n")
        print(out)
    print(json.dumps({k: v for k, v in receipt.items() if k != "rows"}))
