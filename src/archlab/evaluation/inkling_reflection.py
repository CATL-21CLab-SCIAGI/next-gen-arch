"""Decide whether to spend the second wave's budget after the first exits."""

import argparse
import json
import math
import time
from pathlib import Path

from archlab.artifacts import atomic_write_json, sha256_file


def decide(pilot, wave, step, checkpoint_root):
    reasons = []
    if pilot["passed"] is not True or wave["passed"] is not True:
        reasons.append("The trainer did not pass its reward and checkpoint checks.")
    if not pilot["identity_sha256"] or pilot["identity_sha256"] != wave["identity_sha256"]:
        reasons.append("The pilot and wave have different experiment identities.")
    checkpoint = checkpoint_root / f"checkpoint-{step}"
    if wave["step"] != step or Path(wave["checkpoint"]) != checkpoint or not checkpoint.is_dir():
        reasons.append("The completed step and its expected checkpoint could not be verified.")
    rollout = wave["rollout"]
    if not (
        0 < rollout["successful_episodes"] <= rollout["positive_rewards"] <= rollout["completed"]
        and rollout["mixed_groups"] > 0
    ):
        reasons.append("Sampled groups need a solved episode and within-group reward variation.")
    for source in ("inkling_navigation", "inkling_workplace"):
        observed = rollout["by_source"][source]
        full = rollout["by_view"]["full_action"]["by_source"][source]
        if not (0 < full["successful_episodes"] <= full["positive_rewards"] <= full["completed"]):
            reasons.append(f"{source} needs a solved full action.")
        if observed["mixed_groups"] <= 0:
            reasons.append(f"{source} needs within-group reward variation.")
    if not math.isfinite(wave["gradient_norm_max"]) or wave["gradient_norm_max"] <= 0:
        reasons.append("No finite positive policy gradient was recorded.")
    heldout = wave["heldout"]
    groups = {"all": heldout, **heldout["by_source"]}
    if set(heldout["by_source"]) != {"inkling_navigation", "inkling_workplace"}:
        reasons.append("Missing per-task held-out evaluation.")
    for name, metrics in groups.items():
        if metrics["rows"] <= 0:
            reasons.append(f"{name} has no evaluation examples.")
        for metric in ("success_rate", "mean_reward"):
            parent, current = metrics[f"parent_{metric}"], metrics[metric]
            if not (0 <= parent <= current <= 1):
                reasons.append(f"{name} {metric} failed the paired parent comparison.")
    return {
        "decision": "hold" if reasons else "continue",
        "reasons": reasons,
        "step": step,
        "checkpoint": str(checkpoint),
        "rollout": rollout,
        "heldout": heldout,
    }


def verify_endpoint(run, step, checkpoint_root, name):
    data = json.loads((run / name).read_text())
    checkpoint = checkpoint_root / f"checkpoint-{step}"
    saved = json.loads((checkpoint / "complete.json").read_text())
    identity = sha256_file(run / "identity.json")
    if not (
        data["passed"] is True
        and data["step"] == saved["step"] == step
        and Path(data["checkpoint"]) == checkpoint
        and data["identity_sha256"] == saved["identity_sha256"] == identity
        and saved["files"]
        and data["checkpoint_manifest_sha256"] == sha256_file(checkpoint / "complete.json")
    ):
        raise ValueError(f"{name} does not attest a passed matching checkpoint")
    for filename, digest in saved["files"].items():
        if Path(filename).name != filename or sha256_file(checkpoint / filename) != digest:
            raise ValueError(f"{name} checkpoint file failed verification: {filename}")
    return data


def reflect(run, step, checkpoint_root):
    # The GPU entry point publishes the exit status after all ranks have exited.
    try:
        exit_code = int((run / "first-wave.exit").read_text())
        if exit_code:
            report = {"decision": "hold", "reasons": [f"First wave exited with code {exit_code}."]}
        else:
            pilot, wave = run / "pilot.json", run / f"wave-{step}.json"
            pilot_step = json.loads(pilot.read_text())["step"]
            pilot_data = verify_endpoint(run, pilot_step, checkpoint_root, pilot.name)
            wave_data = verify_endpoint(run, step, checkpoint_root, wave.name)
            if not 0 < pilot_step < step:
                raise ValueError("pilot checkpoint must precede the first wave")
            report = decide(pilot_data, wave_data, step, checkpoint_root)
            checkpoint = checkpoint_root / f"checkpoint-{step}" / "complete.json"
            report.update(
                pilot_sha256=sha256_file(pilot),
                wave_sha256=sha256_file(wave),
                checkpoint_manifest_sha256=sha256_file(checkpoint),
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = {"decision": "hold", "reasons": [f"Invalid training evidence: {exc}"]}
    atomic_write_json(run / "first-wave-reflection.json", report)
    return report


def await_exit(run):
    marker = run / "first-wave.exit"
    deadline = run / "allocation-deadline"
    while not marker.exists():
        if deadline.exists() and time.time() >= int(deadline.read_text()):
            report = {
                "decision": "hold",
                "reasons": ["The allocation deadline passed without a first-wave exit status."],
            }
            atomic_write_json(run / "first-wave-reflection.json", report)
            return report
        time.sleep(30)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument(
        "--wait", action="store_true", help="Wait for the entry point to publish its exit status."
    )
    parser.add_argument(
        "--verify", choices=("pilot", "wave"), help="Validate a finished stage before resuming."
    )
    args = parser.parse_args()
    if args.verify:
        name = "pilot.json" if args.verify == "pilot" else f"wave-{args.step}.json"
        verify_endpoint(args.output, args.step, args.checkpoint_dir, name)
        return 0
    report = await_exit(args.output) if args.wait else None
    if report is None:
        report = reflect(args.output, args.step, args.checkpoint_dir)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report["decision"] == "continue" else 1


if __name__ == "__main__":
    raise SystemExit(main())
