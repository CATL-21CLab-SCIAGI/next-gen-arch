"""Run one arm of the frozen TrainNova LoopedSparseMoe comparison on one GPU."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.training import pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "train"])
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--cohort", type=int, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--stop-after", type=int, help="Run an admission prefix of the full schedule in train mode")
    args = parser.parse_args()

    recipe = yaml.safe_load(args.recipe.read_text())
    cohort = recipe["cohorts"].get(args.cohort)
    if not cohort or args.arm not in cohort["arms"] or args.seed not in recipe["seeds"]:
        parser.error("cohort, arm and seed must identify a row in the recipe")
    if args.mode == "replay" and (args.stop_after is not None or args.checkpoint_dir is not None):
        parser.error("--stop-after and --checkpoint-dir are only used in train mode")

    arm = cohort["arms"][args.arm]
    data = Path(os.environ["TRAINNOVA_DATA"]) / cohort["manifest"]
    if sha256_file(data) != cohort["manifest_sha256"]:
        raise ValueError(f"manifest hash differs from the reference recipe for {data}")

    options = [
        "--arch", "looped_moe", "--preset", cohort["preset"], "--precision", "bf16", "--no-ep",
        "--stream-contract", "trainnova", "--reference-numerics", "--data", str(data),
        "--sequence", str(recipe["sequence"]), "--microbatch", str(cohort["microbatch"]),
        "--accumulation", str(recipe["global_batch_size"] // cohort["microbatch"]),
        "--eval-every", str(cohort["evaluation_interval"]), "--eval-batches", "0", "--head-chunk", "8192",
        "--seed", str(args.seed), "--output", str(args.output),
    ]
    if arm.get("loopweave"):
        options += ["--loop-weave", "edc"]
    if arm.get("gains"):
        options += ["--visit-gains", "--visit-gain-mode", "shared"]

    if args.mode == "replay":
        checkpoint = os.path.expandvars(arm["checkpoint"]).format(seed=args.seed)
        options += ["--eval-megatron-checkpoint", checkpoint]
    else:
        options += [
            "--optimizer", "adamw", "--fp32-grad-accumulation", "--schedule", "cosine",
            "--lr", str(recipe["learning_rate"]), "--min-lr-ratio", str(recipe["minimum_lr_ratio"]),
            "--weight-decay", str(recipe["weight_decay"]), "--grad-clip", str(recipe["gradient_clip"]),
            "--steps", str(cohort["steps"]), "--lr-warmup-steps", str(cohort["warmup_steps"]),
        ]
        if args.stop_after is not None:
            options += ["--stop-after", str(args.stop_after)]
        if args.checkpoint_dir is not None:
            options += ["--checkpoint-dir", str(args.checkpoint_dir)]

    pretrain.main(options)
    if args.mode == "replay":
        result = json.loads((args.output / "CHECKPOINT_EVAL.json").read_text())
        if result["step"] != cohort["steps"]:
            raise ValueError("checkpoint is outside the frozen comparison step")
        if result["supervised_tokens"] != recipe["validation_supervised_tokens"]:
            raise ValueError("evaluation did not cover the pinned validation token budget")
        reference_ce = arm["ce"][recipe["seeds"].index(args.seed)]
        atomic_write_json(args.output / "COMPARISON.json", {
            "cohort": args.cohort,
            "arm": args.arm,
            "seed": args.seed,
            "issue": arm["issue"],
            "trainnova_ce": reference_ce,
            "delta_ce": result["ce"] - reference_ce,
            **result,
        }, allow_nan=False)


if __name__ == "__main__":
    main()
