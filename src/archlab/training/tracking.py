"""Consolidated MLflow run synchronization, checkpoint lineage, and online-RL tracking."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

from archlab.artifacts import atomic_write_json

"""Stable top-level groups for DeepSeek V4.1 training runs."""

FROM_SCRATCH = "DeepSeek V4.1 — From scratch"
FULL_FINE_TUNING = "DeepSeek V4.1 — Full fine-tuning"
RL = "DeepSeek V4.1 — RL"

_ALIASES = {
    "DeepSeek V4.1 — Scratch w640 d20": FROM_SCRATCH,
    "DeepSeek V4.1 — Width scaling 10B": FROM_SCRATCH,
    "DeepSeek V4.1 — Figure 5 repeated-data sweep": FROM_SCRATCH,
    "DeepSeek V4.1 — Aligned scaling 3.0": FROM_SCRATCH,
    "deepseek-v41-nemotron-rloo-20260922": RL,
    "DeepSeek-V4.1 Miles GRPO": RL,
}


def canonical_experiment(name: str) -> str:
    """Keep legacy launch configurations from recreating variant-level groups."""
    return _ALIASES.get(name, name)


"""Import and follow existing JSONL training ledgers using the official MLflow client."""




# Existing monitor files preserve insertion order and require an existing parent.
atomic_json = partial(atomic_write_json, sort_keys=False, allow_nan=False, create_parents=False)


def read_rows(paths):
    rows = []
    for path in paths:
        raw = Path(path).read_text()
        # A live writer may not yet have completed its last line.
        rows.extend(json.loads(line) for line in raw.split("\n")[:-1] if line.strip())
    if not rows:
        raise ValueError("No complete training records")
    for i, row in enumerate(rows):
        if not math.isfinite(row["loss"]) or row["supervised_tokens"] <= 0:
            raise ValueError("Invalid training metric")
        if i:
            previous = rows[i - 1]
            if (
                row["step"] != previous["step"] + 1
                or row["consumed_supervised_tokens"]
                != previous["consumed_supervised_tokens"] + row["supervised_tokens"]
            ):
                raise ValueError("Training ledger is not contiguous")
    return rows


def point_values(row):
    seconds = row.get("wall_seconds", row["seconds"])
    if seconds <= 0:
        raise ValueError("Nonpositive update duration")
    values = {
        "train/cross_entropy": row["loss"],
        "train/supervised_tokens": row["consumed_supervised_tokens"],
        "perf/target_tokens_per_second": row["supervised_tokens"] / seconds,
        "perf/seconds_per_update": seconds,
        "optim/learning_rate": row["learning_rate"],
        "optim/gradient_norm": row["gradient_norm_before_clip"],
        "memory/peak_allocated_gib": row["max_memory_allocated_gib"],
    }
    if "router_load_cv_mean" in row:
        values["router/load_cv"] = row["router_load_cv_mean"]
    if "router_unused_fraction_window" in row:
        values["router/expert_coverage"] = 1 - row["router_unused_fraction_window"]
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite scalar metric")
    return values


def diagnostic_values(row):
    seconds = row.get("wall_seconds", row["seconds"])
    values = {}
    if row.get("input_tokens", 0) > 0:
        values["perf/input_tokens_per_second"] = row["input_tokens"] / seconds
        values["data/supervised_token_fraction"] = row["supervised_tokens"] / row["input_tokens"]
    for key in ("updated_parameter_tensors", "changed_local_elements"):
        if key in row:
            values["optim/rank0_" + key] = row[key]
    kl = [v for v in row.get("indexer_kl_local", []) if v is not None]
    if kl:
        values["indexer/rank0_mean_kl"] = sum(kl) / len(kl)
        values["indexer/rank0_max_kl"] = max(kl)
    for key in (
        "recursions",
        "executed_depth",
        "stored_layers",
        "matrix_weight_decay",
        "training_gpu_seconds",
        "executed_block_tokens",
    ):
        if key in row:
            values["loop/" + key] = row[key]
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite diagnostic metric")
    return values


def historical_full_evaluation(directory, variant):
    root = Path(directory)
    if not (root / "COMPLETE.json").exists():
        return []
    run = json.loads((root / "RUN.json").read_text())
    step = int(Path(run["checkpoint_paths"][variant]).name.split("-")[-1])
    tokens = run["config"]["checkpoint_tokens"]
    math_result = json.loads((root / "HELDOUT_MATH.json").read_text())["overall"]["variants"][
        variant
    ]
    points = [("eval/math1m/" + key, value, step) for key, value in math_result.items()]
    points.append(("eval/math1m/cross_entropy_by_tokens", math_result["cross_entropy"], tokens))
    for task, result in json.loads((root / "MULTIPLE_CHOICE.json").read_text()).items():
        for key in ("accuracy", "accuracy_norm"):
            points.append((f"eval/{task}/{key}", result[key][variant + "_accuracy"], step))
    return points


def scheduled_full_evaluations(directory, variant):
    points = []
    for reference in sorted(Path(directory).glob(f"{variant}-step-*.json")):
        item = json.loads(reference.read_text())
        root = Path(item["result_directory"])
        if item["variant"] != variant:
            raise ValueError("wrong scheduled evaluation variant")
        complete = json.loads((root / "COMPLETE.json").read_text())
        if not complete.get("passed") or complete["cursors"][variant] != item["cursor"]:
            raise ValueError("scheduled evaluation cursor is not complete")
        step = item["cursor"]["step"]
        tokens = item["cursor"]["supervised_tokens"]
        values = json.loads((root / "HELDOUT_MATH.json").read_text())["overall"]["variants"][
            variant
        ]
        points.extend(("eval/math1m/" + k, v, step) for k, v in values.items())
        points.append(("eval/math1m/cross_entropy_by_tokens", values["cross_entropy"], tokens))
        for task, result in json.loads((root / "MULTIPLE_CHOICE.json").read_text()).items():
            for key in ("accuracy", "accuracy_norm"):
                points.append((f"eval/{task}/{key}", result[key][variant + "_accuracy"], step))
    return points


def run_params(spec, contract):
    runtime = contract["runtime"]
    text = runtime.get("geometry", {}).get("text_config", {})
    evaluation = contract.get("periodic_evaluation", {})
    loop = contract.get("repeated_data_sweep", {})
    performance = contract.get("performance", {})
    return {
        "variant": spec["variant"],
        "phase": spec["phase"],
        "gpu_type": "NVIDIA B300",
        "gpus": contract["world_size"],
        "parameters": contract.get("full_text_parameters", runtime.get("parameters")),
        "hidden_size": text.get("hidden_size", 5120),
        "layers": text.get("num_hidden_layers", 40),
        "routed_experts": text.get("n_routed_experts"),
        "routed_experts_per_token": text.get("num_experts_per_tok"),
        "shared_experts": text.get("n_shared_experts"),
        "expert_intermediate_size": text.get("moe_intermediate_size"),
        "engram_head_dim": text.get("engram_head_dim"),
        "engram_vocab_size": text.get("engram_vocab_size"),
        "engram_anchor_width": performance.get("engram_anchor_width"),
        "engram_lookup_parameters": (
            sum(text["engram_num_embeddings"]) * text["engram_head_dim"]
            if text.get("engram_num_embeddings") and text.get("engram_head_dim") else None
        ),
        "active_moe_width_ratio": contract.get("active_moe_width_ratio"),
        "evaluation_checkpoints": contract.get("evaluation_checkpoints"),
        "loop_recursions": loop.get("recursions"),
        "loop_reference_depth": loop.get("reference_depth"),
        "matrix_weight_decay": loop.get("weight_decay"),
        "unique_training_targets": loop.get("unique_targets"),
        "training_epochs": loop.get("epochs"),
        "token_allowance": contract.get("token_allowance", spec["budget"]),
        "source_commit": contract["project_commit"],
        "automodel_commit": runtime.get("automodel_commit"),
        "optimizer": contract["optimizer"],
        "expert_dispatcher": performance.get("expert_dispatcher"),
        "simplicial_backend": performance.get("simplicial_backend"),
        "trim_alignment": performance.get("trim_alignment"),
        "retain_activations": performance.get("retain_activations"),
        "engram_peak_base_learning_rate": contract.get("engram_peak_base_learning_rate"),
        "engram_learning_rate_multiplier": contract.get("engram_learning_rate_multiplier"),
        "cpu_offload": contract["cpu_offload"],
        "global_windows": contract.get("global_windows", 64),
        "microbatch": contract.get("microbatch", contract.get("microbatch_size")),
        "accumulation": contract["accumulation"],
        "target_supervised_tokens": spec["budget"],
        "dataset": spec["dataset"],
        "eval_targets": evaluation.get("targets"),
        "eval_interval_tokens": evaluation.get("interval_tokens"),
        "eval_plan_sha256": evaluation.get("plan_sha256"),
        "resume_supervised_tokens": spec.get("resume_tokens"),
        "timestamp_semantics": "ingestion time; optimizer-step and token axes are exact",
    }


def awaiting_training(spec):
    """Allow explicitly queued campaigns to register before their first update."""
    return (
        spec.get("defer_until_training", False)
        and not (Path(spec["path"]) / "train-metrics.jsonl").is_file()
    )


class Sync:
    def __init__(self, client, state_path):
        self.client = client
        self.state_path = state_path
        self.state = json.loads(state_path.read_text()) if state_path.exists() else {"runs": {}}

    def save(self):
        atomic_json(self.state_path, self.state)

    def ensure_run(self, spec, contract):
        from mlflow.entities import Param, RunTag

        local = self.state["runs"].get(spec["id"])
        if local:
            # Detect configuration drift rather than silently combining unrelated histories.
            if local["source_commit"] != contract["project_commit"]:
                transition = json.loads((Path(spec["path"]) / "SOURCE_TRANSITION.json").read_text())
                if (
                    transition.get("from_commit") != local["source_commit"]
                    or transition.get("to_commit") != contract["project_commit"]
                    or transition.get("training_math_unchanged") is not True
                    or transition["cursor"]["step"] < (local["last_step"] or 0)
                ):
                    raise ValueError(
                        "Existing tracking run source changed without a qualified continuation"
                    )
                history = [*local.get("source_history", []), local["source_commit"]]
                self.client.log_batch(
                    local["run_id"],
                    tags=[
                        RunTag("archlab.current_source_commit", contract["project_commit"]),
                        RunTag("archlab.prior_source_commits", json.dumps(history)),
                    ],
                )
                local.update(source_commit=contract["project_commit"], source_history=history)
                self.save()
            return local
        experiment_name = canonical_experiment(spec["experiment"])
        experiment = self.client.get_experiment_by_name(experiment_name)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(experiment_name, tags={"archlab.managed": "true"})
        )
        matches = self.client.search_runs(
            [experiment_id], filter_string=f"tags.archlab_source_id = '{spec['id']}'", max_results=2
        )
        if len(matches) > 1:
            raise ValueError("Duplicate MLflow run identities")
        run = (
            matches[0]
            if matches
            else self.client.create_run(
                experiment_id,
                run_name=spec["name"],
                tags={
                    "archlab_source_id": spec["id"],
                    "archlab.phase": spec["phase"],
                    "archlab.variant": spec["variant"],
                    "archlab.history_timestamps": "ingestion, not original wall-clock time",
                },
            )
        )
        local = {
            "run_id": run.info.run_id,
            "experiment_id": experiment_id,
            "source_commit": contract["project_commit"],
            "last_step": None,
            "history_timestamp_ms": int(time.time() * 1000),
            "aux_fingerprints": {},
        }
        if matches:
            history = self.client.get_metric_history(run.info.run_id, "train/cross_entropy")
            local["last_step"] = max((x.step for x in history), default=None)
        self.client.log_batch(
            run.info.run_id,
            params=[
                Param(k, str(v)) for k, v in run_params(spec, contract).items() if v is not None
            ],
            tags=[RunTag("archlab.variant", spec["variant"])],
        )
        self.state["runs"][spec["id"]] = local
        self.save()
        return local

    def sync_run(self, spec):
        from mlflow.entities import Metric, RunTag

        if awaiting_training(spec):
            return {"id": spec["id"], "state": "queued", "new_updates": 0}
        root = Path(spec["path"])
        contract = json.loads((root / "RUN_CONTRACT.json").read_text())
        rows = read_rows(spec["history"])
        local = self.ensure_run(spec, contract)
        run_id = local["run_id"]
        last = rows[-1]
        if local["last_step"] is not None and local["last_step"] > last["step"]:
            raise ValueError("Tracking cursor is ahead of source")
        pending = [r for r in rows if local["last_step"] is None or r["step"] > local["last_step"]]
        for first in range(0, len(pending), 60):
            group = pending[first : first + 60]
            metrics = []
            # One deterministic timestamp for a backfill batch, persisted before writes.
            saved_batch = local.get("pending_batch", {})
            timestamp = (
                saved_batch.get("timestamp_ms")
                if saved_batch.get("first_step") == group[0]["step"]
                else None
            )
            if timestamp is None:
                timestamp = (
                    local["history_timestamp_ms"] if len(pending) > 60 else int(time.time() * 1000)
                )
                local["pending_batch"] = {"first_step": group[0]["step"], "timestamp_ms": timestamp}
                self.save()
            for row in group:
                metrics.extend(
                    Metric(k, float(v), timestamp, row["step"])
                    for k, v in point_values(row).items()
                )
                metrics.append(
                    Metric(
                        "train/cross_entropy_by_tokens",
                        float(row["loss"]),
                        timestamp,
                        row["consumed_supervised_tokens"],
                    )
                )
            self.client.log_batch(run_id, metrics=metrics, synchronous=True)
            local["last_step"] = group[-1]["step"]
            local.pop("pending_batch", None)
            self.save()
        diagnostic_pending = [r for r in rows if r["step"] > local.get("diagnostics_last_step", -1)]
        for first in range(0, len(diagnostic_pending), 60):
            group = diagnostic_pending[first : first + 60]
            metrics = [
                Metric(k, float(v), local["history_timestamp_ms"], r["step"])
                for r in group
                for k, v in diagnostic_values(r).items()
            ]
            if metrics:
                self.client.log_batch(run_id, metrics=metrics, synchronous=True)
            local["diagnostics_last_step"] = group[-1]["step"]
            self.save()
        aux = []
        aux_times = {}
        validation = root / "validation.jsonl"
        if validation.exists():
            mapping = {r["step"]: r["consumed_supervised_tokens"] for r in rows}
            for r in read_jsonl(validation):
                if spec["phase"] == "full-finetuning":
                    observed = local.setdefault("validation_timestamps", {}).setdefault(
                        str(r["step"]), int(time.time() * 1000)
                    )
                    for key in (
                        "cross_entropy",
                        "perplexity",
                        "top1_token_accuracy",
                        "top5_token_accuracy",
                        "mean_predictive_entropy",
                        "targets",
                        "seconds",
                    ):
                        aux.append(("eval/math64k/" + key, r[key], r["step"]))
                        aux_times[("eval/math64k/" + key, r["step"])] = observed
                    aux.append(
                        (
                            "eval/math64k/cross_entropy_by_tokens",
                            r["loss"],
                            r["consumed_supervised_tokens"],
                        )
                    )
                    aux_times[
                        ("eval/math64k/cross_entropy_by_tokens", r["consumed_supervised_tokens"])
                    ] = observed
                else:
                    # Init eval is logged at step 0 before any optimizer update.
                    tokens = mapping.get(r["step"], 0 if r["step"] == 0 else None)
                    if tokens is None:
                        raise KeyError(f"validation step {r['step']} has no training token cursor")
                    aux.extend(
                        [
                            ("eval/fineweb_cross_entropy", r["loss"], r["step"]),
                            ("eval/fineweb_cross_entropy_by_tokens", r["loss"], tokens),
                        ]
                    )
        if spec.get("historical_full_evaluation"):
            aux.extend(
                historical_full_evaluation(spec["historical_full_evaluation"], spec["variant"])
            )
        if spec.get("scheduled_evaluations"):
            aux.extend(scheduled_full_evaluations(spec["scheduled_evaluations"], spec["variant"]))
        if spec.get("evaluation"):
            file = Path(spec["evaluation"])
            if file.exists():
                result = json.loads(file.read_text())
                step = result["cursor"]["step"]
                variant = spec["variant"]
                for k, v in result["heldout_fineweb"][variant].items():
                    if k != "targets":
                        aux.append(("eval/fineweb_" + k, v, step))
                aux.append(
                    (
                        "eval/fineweb_cross_entropy_by_tokens",
                        result["heldout_fineweb"][variant]["cross_entropy"],
                        result["cursor"]["supervised_tokens"],
                    )
                )
                for task, d in result["multiple_choice"].items():
                    for key in ["accuracy", "accuracy_norm"]:
                        aux.append((f"eval/{task}/{key}", d[key][variant + "_accuracy"], step))
        if aux:
            digest = hashlib.sha256(json.dumps(aux, sort_keys=True).encode()).hexdigest()
            if local["aux_fingerprints"].get("evaluation") != digest:
                # Stable timestamps and exact points make recovery retries deterministic.
                self.save()
                for first in range(0, len(aux), 900):
                    self.client.log_batch(
                        run_id,
                        metrics=[
                            Metric(
                                k,
                                float(v),
                                aux_times.get((k, step), local["history_timestamp_ms"]),
                                int(step),
                            )
                            for k, v, step in aux[first : first + 900]
                        ],
                    )
                local["aux_fingerprints"]["evaluation"] = digest
                self.save()
        checkpoints = sorted(root.glob("checkpoints/step-*/COMPLETE.json"))
        tags = {
            "archlab.last_ingested_step": str(last["step"]),
            "archlab.last_sync_utc": datetime.now(UTC).isoformat(),
        }
        if spec.get("engram_cohort"):
            tags["archlab.engram_cohort"] = spec["engram_cohort"]
        if spec.get("parent_run_id"):
            tags["archlab.parent_run_id"] = spec["parent_run_id"]
        if checkpoints:
            p = checkpoints[-1]
            marker = json.loads(p.read_text())
            tags.update(
                {
                    "checkpoint.latest_path": str(p.parent),
                    "checkpoint.tokens": str(marker["cursor"]["supervised_tokens"]),
                    "checkpoint.step": str(marker["cursor"]["step"]),
                }
            )
        latest_dir = root / "checkpoints" / f"step-{last['step']:06d}"
        final_checkpoint = (
            last["consumed_supervised_tokens"] >= spec["budget"]
            and (latest_dir / "COMPLETE.json").exists()
        )
        failures = list(root.glob("*failure.json"))
        if spec.get("serving_path"):
            failures.extend(Path(spec["serving_path"]).glob("*failure.json"))
        completed = (root / "COMPLETE.json").exists() or final_checkpoint
        phase = (
            "failed" if failures else ("complete" if completed else spec.get("state", "running"))
        )
        pause = root / "PAUSED.json"
        if phase == "running" and pause.is_file():
            paused = json.loads(pause.read_text())
            if last["step"] <= paused["step"]:
                phase = "paused"
                tags["checkpoint.pause_path"] = paused["checkpoint"]
        age = int(time.time() - (root / "train-metrics.jsonl").stat().st_mtime)
        activity = (
            json.loads((root / "ACTIVITY.json").read_text())
            if (root / "ACTIVITY.json").exists()
            else {}
        )
        if (
            phase not in ("failed", "complete", "paused")
            and time.time() - activity.get("heartbeat_unix", 0) < 180
            and activity.get("phase") in ("restoring", "evaluating", "chat", "running")
        ):
            phase = activity["phase"]
        elif (
            phase == "running"
            and contract.get("periodic_evaluation")
            and not read_jsonl(root / "train-metrics.jsonl")
        ):
            phase = "evaluating" if (root / "RESUME.json").exists() else "restoring"
        elif (
            phase == "running"
            and latest_dir.exists()
            and not (latest_dir / "COMPLETE.json").exists()
        ):
            phase = "checkpointing"
        elif (
            phase == "running"
            and (root / "STOP_REQUEST").exists()
            and (latest_dir / "COMPLETE.json").exists()
        ):
            phase = "paused"
        elif phase == "running" and age > max(600, 5 * last.get("wall_seconds", last["seconds"])):
            phase = "stalled"
        status = (
            "FAILED"
            if phase == "failed"
            else ("FINISHED" if phase in ("paused", "complete") else "RUNNING")
        )
        tags.update(
            {
                "archlab.state": phase,
                "archlab.source_age_seconds": str(age),
                "archlab.failure_reason": spec.get("failure_reason", ""),
                "archlab.current_source_commit": contract["project_commit"],
                "archlab.activity_stage": activity.get("stage", ""),
                "archlab.eval_schedule": json.dumps(
                    contract.get("periodic_evaluation", {"enabled": False}), sort_keys=True
                ),
            }
        )
        if spec.get("serving_path"):
            serving_failed = any(Path(spec["serving_path"]).glob("*failure.json"))
            tags["serving.state"] = (
                "failed"
                if serving_failed
                else (
                    activity.get("phase", "unknown")
                    if time.time() - activity.get("heartbeat_unix", 0) < 180
                    else "stalled"
                )
            )
            tags["serving.stage"] = activity.get("stage", "")
        self.client.log_batch(run_id, tags=[RunTag(k, v) for k, v in tags.items()])
        if local.get("status") != status:
            if status == "RUNNING":
                self.client.update_run(run_id, status=status)
            else:
                self.client.set_terminated(run_id, status=status, end_time=int(time.time() * 1000))
            local["status"] = status
            self.save()
        return {
            "id": spec["id"],
            "run_id": run_id,
            "experiment_id": local["experiment_id"],
            "step": last["step"],
            "tokens": last["consumed_supervised_tokens"],
            "new_updates": len(pending),
            "state": phase,
        }


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().split("\n")[:-1] if line.strip()]


def configure_client(credentials):
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow import MlflowClient

    config = json.loads(credentials.read_text())
    os.environ["MLFLOW_TRACKING_TOKEN"] = config["token"]
    for key in list(os.environ):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(key)
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "25"
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "5"
    return MlflowClient(tracking_uri=config["tracking_uri"])


def sync_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sync = Sync(configure_client(args.credentials), args.state)
        last_state = {}
        while True:
            summary = {"utc": datetime.now(UTC).isoformat(), "runs": [], "errors": []}
            for spec in json.loads(args.config.read_text())["runs"]:
                try:
                    row = sync.sync_run(spec)
                    summary["runs"].append(row)
                    if row["new_updates"] or last_state.get(spec["id"]) != row["state"]:
                        print(json.dumps(row), flush=True)
                    last_state[spec["id"]] = row["state"]
                except Exception as error:
                    # Never persist credential-bearing HTTP headers or request objects.
                    summary["errors"].append({"run": spec["id"], "type": type(error).__name__})
                    print(json.dumps(summary["errors"][-1]), flush=True)
                    if not args.watch:
                        raise
            atomic_json(args.state.parent / "SYNC_STATUS.json", summary)
            if not args.watch:
                return
            time.sleep(args.interval)


"""Attach checkpoint references and compressed manifests to existing MLflow runs.

Only metadata is uploaded. Model, optimizer, and RNG payloads are never opened,
modified, deleted, or copied into the MLflow artifact store by this module.
"""






def sha(data):
    return hashlib.sha256(data).hexdigest()


def metadata_file(root, relative):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Unsafe manifest path")
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Manifest escapes checkpoint")
    return path


def storage_info(path):
    path = path.resolve()
    result = subprocess.run(
        ["findmnt", "--json", "-T", str(path), "-o", "TARGET,FSTYPE"],
        capture_output=True,
        text=True,
        check=True,
    )
    filesystem = json.loads(result.stdout)["filesystems"][0]
    return {
        "resolved_path": str(path),
        "mount": filesystem["target"],
        "filesystem_type": filesystem["fstype"],
    }


def make_bundle(checkpoint, destination, expected_variant):
    checkpoint = checkpoint.resolve()
    raw = (checkpoint / "COMPLETE.json").read_bytes()
    marker = json.loads(raw)
    if (
        marker["format"] != "archlab-v41-full-sharded-v1"
        or marker["contract"]["variant"] != expected_variant
    ):
        raise ValueError("Wrong checkpoint format or variant")
    world = marker["world_size"]
    names = marker["manifests"]
    if len(names) != world or len(set(names)) != world:
        raise ValueError("Incomplete rank manifest set")
    manifests = {}
    checksums = {"COMPLETE.json": sha(raw)}
    chunks = 0
    optimizer_files = 0
    for rank, relative in enumerate(names):
        data = metadata_file(checkpoint, relative).read_bytes()
        m = json.loads(data)
        if m["rank"] != rank or any(
            m[k] != marker[k] for k in ("world_size", "cursor", "contract")
        ):
            raise ValueError("Rank manifest identity mismatch")
        manifests[relative] = data
        checksums[relative] = sha(data)
        chunks += sum(len(t["chunks"]) for t in m["tensors"])
        optimizer_files += len(m["optimizer_states"])
    # Guard against pruning or replacing a checkpoint while metadata is collected.
    if (checkpoint / "COMPLETE.json").read_bytes() != raw:
        raise ValueError("Checkpoint changed while reading metadata")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "COMPLETE.json").write_bytes(raw)
    with zipfile.ZipFile(
        destination / "rank-manifests.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for relative, data in manifests.items():
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    manifest_hash = sha((destination / "rank-manifests.zip").read_bytes())
    contract = marker["contract"]
    runtime = contract.get("runtime", {})
    storage = storage_info(checkpoint)
    reference = {
        "format": "archlab-mlflow-checkpoint-reference-v1",
        "attachment_mode": "reference-and-manifests",
        "weights_uploaded": False,
        "optimizer_payloads_uploaded": False,
        "rng_payloads_uploaded": False,
        "source_path": str(checkpoint),
        "source_uri": checkpoint.as_uri(),
        "storage": storage,
        "checkpoint_format": marker["format"],
        "variant": expected_variant,
        "cursor": marker["cursor"],
        "world_size": world,
        "expert_parallel": contract.get("ep_size", runtime.get("ep_size")),
        "source_commit": contract.get("project_commit"),
        "checkpoint_marker_sha256": sha(raw),
        "rank_manifests": world,
        "tensor_payload_chunks_referenced": chunks,
        "optimizer_payload_files_referenced": optimizer_files,
        "rank_manifests_zip_sha256": manifest_hash,
        "metadata_validation": "rank identities, training contracts, and cursors checked; model payloads not reread",
        "restore_requires": "Original payload files on the shared source mount and the trained runtime/mesh",
    }
    atomic_json(destination / "REFERENCE.json", reference)
    atomic_json(destination / "METADATA_SHA256.json", checksums)
    (destination / "RESTORE.md").write_text(f"""# Checkpoint reference: {checkpoint.name}

**Metadata only. The weight, optimizer, and RNG payloads remain on the shared filesystem.**

- Variant: **{expected_variant}**
- Optimizer step: **{marker["cursor"]["step"]:,}**
- Supervised tokens: **{marker["cursor"]["supervised_tokens"]:,}**
- Restore mesh: **{world} GPU ranks**
- Filesystem: **{storage["filesystem_type"]}**, mounted at `{storage["mount"]}`
- Source checkpoint: `{checkpoint}`
- Trained source commit: `{contract.get("project_commit")}`

Use a machine with this source mount and the exact trained container/source contract.
The scratch trainer accepts `--resume /path/to/checkpoint`; the full-finetuning
trainer accepts `--resume-full /path/to/checkpoint` and also requires its original
adapter initializer. Both restore functions verify tensor checksums. Normal and
2-simplicial checkpoint variants are not interchangeable.

`COMPLETE.json` records the full runtime/model contract and data cursor.
`rank-manifests.zip` contains every rank manifest, including weight-chunk SHA-256
hashes and optimizer filenames. `METADATA_SHA256.json` verifies the metadata files.
The metadata bundle by itself cannot restore the model; retain the source payloads.
Consult `checkpoints/CATALOG.json` for the most recently observed source availability.
""")
    return reference


class CheckpointSync:
    def __init__(self, client, state_path):
        self.client = client
        self.state_path = state_path
        self.state = json.loads(state_path.read_text()) if state_path.exists() else {"runs": {}}

    def sync_run(self, spec, run_id):
        local = self.state["runs"].setdefault(run_id, {"attached": {}})
        root = Path(spec["path"]) / "checkpoints"
        available = []
        pending = []
        new = []
        for checkpoint in sorted(root.glob("step-*")):
            if not checkpoint.is_dir():
                continue
            marker = checkpoint / "COMPLETE.json"
            if not marker.exists():
                pending.append(checkpoint.name)
                continue
            data = marker.read_bytes()
            saved = json.loads(data)
            digest = sha(data)
            entry = {
                "name": checkpoint.name,
                "step": saved["cursor"]["step"],
                "supervised_tokens": saved["cursor"]["supervised_tokens"],
                "source_path": str(checkpoint.resolve()),
                "marker_sha256": digest,
            }
            available.append(entry)
            known = local["attached"].get(checkpoint.name)
            if known:
                if known["marker_sha256"] != digest:
                    raise ValueError("An attached checkpoint was replaced under the same name")
                continue
            with tempfile.TemporaryDirectory(prefix="archlab-checkpoint-reference-") as temporary:
                folder = Path(temporary)
                reference = make_bundle(checkpoint, folder, spec["variant"])
                artifact_path = "checkpoints/" + checkpoint.name
                self.client.log_artifacts(run_id, str(folder), artifact_path=artifact_path)
                # Verify metadata readback before publishing the attachment receipt.
                with tempfile.TemporaryDirectory(prefix="archlab-checkpoint-readback-") as download:
                    returned = Path(
                        self.client.download_artifacts(
                            run_id, artifact_path + "/REFERENCE.json", dst_path=download
                        )
                    )
                    if json.loads(returned.read_text()) != reference:
                        raise ValueError("MLflow reference readback mismatch")
                receipt = {
                    "attached_at_utc": datetime.now(UTC).isoformat(),
                    "metadata_only": True,
                    "reference_readback_verified": True,
                    "checkpoint_marker_sha256": digest,
                    "rank_manifests_zip_sha256": reference["rank_manifests_zip_sha256"],
                }
                atomic_json(folder / "ATTACHED.json", receipt)
                self.client.log_artifact(
                    run_id, str(folder / "ATTACHED.json"), artifact_path=artifact_path
                )
            local["attached"][checkpoint.name] = {
                **entry,
                "marker_sha256": digest,
                "artifact_path": artifact_path,
            }
            atomic_json(self.state_path, self.state)
            new.append(checkpoint.name)
            print(
                json.dumps(
                    {
                        "event": "checkpoint_attached",
                        "run": spec["id"],
                        "checkpoint": checkpoint.name,
                        "tokens": entry["supervised_tokens"],
                        "mode": "reference",
                    }
                ),
                flush=True,
            )
        names = {x["name"] for x in available}
        catalog = {
            "attachment_mode": "reference-and-manifests",
            "weights_uploaded": False,
            "checked_at_utc": datetime.now(UTC).isoformat(),
            "checkpoints": [
                dict(v, source_complete_marker_present=k in names)
                for k, v in sorted(local["attached"].items())
            ],
            "in_progress": pending,
            "latest_complete": available[-1]["name"] if available else None,
        }
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            atomic_json(folder / "CATALOG.json", catalog)
            self.client.log_artifact(
                run_id, str(folder / "CATALOG.json"), artifact_path="checkpoints"
            )
            if available:
                last = available[-1]
                atomic_json(
                    folder / "LATEST.json",
                    {
                        "checkpoint": last["name"],
                        "artifact_path": "checkpoints/" + last["name"],
                        "source_path": last["source_path"],
                        "step": last["step"],
                        "supervised_tokens": last["supervised_tokens"],
                        "metadata_only": True,
                    },
                )
                self.client.log_artifact(
                    run_id, str(folder / "LATEST.json"), artifact_path="checkpoints"
                )
                self.client.set_tag(run_id, "checkpoint.artifacts", "checkpoints/" + last["name"])
                self.client.set_tag(
                    run_id,
                    "checkpoint.attachment_mode",
                    "external-filesystem reference + manifests",
                )
            else:
                atomic_json(
                    folder / "LATEST.json",
                    {"checkpoint": None, "source_available": False, "metadata_only": True},
                )
                self.client.log_artifact(
                    run_id, str(folder / "LATEST.json"), artifact_path="checkpoints"
                )
                self.client.set_tag(run_id, "checkpoint.artifacts", "unavailable")
        return {
            "id": spec["id"],
            "run_id": run_id,
            "attached": len(local["attached"]),
            "new": new,
            "latest_complete": catalog["latest_complete"],
            "in_progress": pending,
        }


def checkpoints_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--runs-state", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sync = CheckpointSync(configure_client(args.credentials), args.state)
        while True:
            ids = json.loads(args.runs_state.read_text())["runs"]
            report = {"utc": datetime.now(UTC).isoformat(), "runs": [], "errors": []}
            for spec in json.loads(args.config.read_text())["runs"]:
                try:
                    if awaiting_training(spec):
                        report["runs"].append({"id": spec["id"], "state": "queued"})
                        continue
                    report["runs"].append(sync.sync_run(spec, ids[spec["id"]]["run_id"]))
                except Exception as error:
                    report["errors"].append({"id": spec["id"], "type": type(error).__name__})
                    print(json.dumps(report["errors"][-1]), flush=True)
                    if not args.watch:
                        raise
            atomic_json(args.state.parent / "CHECKPOINT_SYNC_STATUS.json", report)
            if not args.watch:
                return
            time.sleep(args.interval)


"""Follow online-RL JSONL ledgers in independent MLflow runs, without CE aliases.

Credentials reuse the private ``tracking_uri``/``token`` schema. An optional
``browser_uri`` is selected only with --use-browser-uri (or the config setting).
Config ``bootstrap_dns`` may map the selected URI's hostname to one literal IP;
the process-local resolver retains the original HTTP Host and TLS hostname.
Nothing changes system DNS, trainer state, or a parent supervised-training run.
"""





_IDENTITY = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_STREAMS = {"train": "rl-metrics.jsonl", "eval": "evaluation.jsonl"}
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()
_PROFILE_TAG = "archlab.rl_profile"
_PROFILE_MAX_BYTES = 256 * 1024


def _scalar(value, key):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid scalar for {key}")
    return float(value)


def _step(row):
    value = row.get("update_step", row.get("step", row.get("policy_version")))
    if type(value) is not int or value < 0:
        raise ValueError("metric record needs nonnegative integer update_step")
    return value


def train_values(row):
    """Whitelist RL metrics; absent KL is not fabricated as zero."""
    aliases = {
        "reward_mean": "rl/reward_mean",
        "reward_std": "rl/reward_std",
        "policy_loss": "rl/policy_loss",
        "valid_answer_rate": "rl/valid_answer_rate",
        "truncation_rate": "rl/truncation_rate",
        "nonflat_prompt_groups": "rl/nonflat_prompt_groups",
        "optimizer_step": "rl/optimizer_step",
        "update_skipped": "rl/update_skipped",
        "skip_update": "rl/update_skipped",
        "replay_max_abs_error": "numerical/replay_max_abs_error",
        "replay_mean_abs_error": "numerical/replay_mean_abs_error",
        "rollout_tokens_per_second": "perf/rollout_tokens_per_second",
        "generated_tokens_per_second": "perf/generated_tokens_per_second",
        "iteration_seconds": "perf/iteration_seconds",
        "update_seconds": "perf/update_seconds",
        "rollout_seconds": "perf/rollout_seconds",
        "gradient_norm": "optim/gradient_norm",
        "learning_rate": "optim/learning_rate",
    }
    values = {}
    for source, target in aliases.items():
        value = row.get(source, row.get(target))
        if value is not None:
            number = _scalar(value, target)
            if target in values and values[target] != number:
                raise ValueError("conflicting metric aliases")
            values[target] = number
    if row.get("reference_kl_available", True):
        value = row.get("sampled_kl", row.get("kl", row.get("rl/kl")))
        if value is not None:
            values["rl/kl"] = _scalar(value, "rl/kl")
    if type(row.get("policy_version")) is int:
        values["rl/policy_version"] = _scalar(row["policy_version"], "policy_version")
    if "perf/rollout_tokens_per_second" not in values and "rollout_tokens" in row:
        seconds = values.get("perf/rollout_seconds", 0)
        if seconds <= 0:
            raise ValueError("rollout throughput requires a positive rollout_seconds")
        values["perf/rollout_tokens_per_second"] = (
            _scalar(row["rollout_tokens"], "rollout_tokens") / seconds
        )
    for key in ("rl/valid_answer_rate", "rl/update_skipped", "rl/truncation_rate"):
        if key in values and not 0 <= values[key] <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    for key, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if (key.startswith(("perf/", "numerical/")) or key == "rl/reward_std") and value < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("rl/nonflat_prompt_groups", "rl/optimizer_step"):
        if key in values and (values[key] < 0 or not values[key].is_integer()):
            raise ValueError(f"{key} must be a nonnegative integer")
    if not values:
        raise ValueError("record has no recognized RL metrics")
    return values


def evaluation_values(row):
    values = {}
    for source in ("pass_at_1", "valid_answer_rate", "truncation_rate", "examples", "seconds"):
        target = "eval/" + source
        value = row.get(source, row.get(target))
        if value is not None:
            values[target] = _scalar(value, target)
    for key in ("eval/pass_at_1", "eval/valid_answer_rate", "eval/truncation_rate"):
        if key in values and not 0 <= values[key] <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    for key in ("eval/examples", "eval/seconds"):
        if key in values and values[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if type(row.get("policy_version")) is int:
        values["eval/policy_version"] = _scalar(row["policy_version"], "policy_version")
    if "eval/pass_at_1" not in values:
        raise ValueError("evaluation record needs pass_at_1")
    return values


def profile_values(profile):
    """Upload only measured profile scalars, never raw inputs, paths, or MFU."""
    if profile.get("format") != "archlab-rl-rollout-throughput-v1":
        raise ValueError("unrecognized rollout profile format")
    values = {}
    for name in (
        "batch4_over_batch1_throughput_ratio",
        "prompt_tokens",
        "max_new_tokens",
        "world_size",
        "retained_weights",
    ):
        if profile.get(name) is not None:
            values["profile/" + name] = _scalar(profile[name], name)
    seen = set()
    for batch in profile.get("batches", []):
        size = batch.get("batch_size_per_rank")
        if type(size) is not int or not 1 <= size <= 1024 or size in seen:
            raise ValueError("profile batch sizes must be distinct positive integers <=1024")
        seen.add(size)
        for name in (
            "generated_tokens_per_second",
            "max_rank_seconds_sum",
            "actual_generated_tokens_global",
            "input_tokens_processed_global",
            "global_batch_size",
        ):
            if batch.get(name) is not None:
                values[f"profile/batch_{size}/{name}"] = _scalar(batch[name], name)
    if not values or any(value < 0 for value in values.values()):
        raise ValueError("profile needs nonnegative measured scalars")
    return values


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _metadata(spec, contract):
    """Only explicitly named provenance is uploaded; never copy arbitrary config."""
    parent = contract.get("parent_checkpoint", {})
    if isinstance(parent, str):
        parent = {"path": parent}
    data = contract.get("data_manifest", {})
    if isinstance(data, str):
        data = {"path": data}
    algorithm = contract.get("rl", {})
    recipe = contract.get("recipe") or {}
    precision = recipe.get("numerical_precision") or {}
    metadata = {
        "variant": spec["variant"],
        "phase": "online-rl",
        "architecture": contract.get("architecture", spec.get("architecture", spec["variant"])),
        "source_commit": contract.get("project_commit", contract.get("source_commit")),
        "parent_checkpoint_path": parent.get("path", contract.get("parent_checkpoint_path")),
        "parent_checkpoint_sha256": parent.get(
            "sha256", parent.get("digest", contract.get("parent_checkpoint_sha256"))
        ),
        "data_manifest_path": data.get("path", contract.get("data_manifest_path")),
        "data_manifest_sha256": data.get("sha256", contract.get("data_manifest_sha256")),
        "algorithm": contract.get("algorithm", algorithm.get("algorithm")),
        "group_size": contract.get("group_size", algorithm.get("group_size")),
        "reward_backend": contract.get("reward_backend", algorithm.get("reward_backend")),
        "metric_timestamp_semantics": "record timestamp if supplied, otherwise stable ingestion origin plus record index",
    }
    for key in (
        "max_new_tokens",
        "context_limit",
        "seed",
        "learning_rate",
        "replay_mode",
        "replay_prefixes",
        "retain_weights",
        "weight_reserve_gib",
    ):
        value = recipe.get(key)
        if value is not None:
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"recipe metadata must be scalar: {key}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"recipe metadata must be finite: {key}")
            metadata[key] = value
    for key in ("cuda_matmul_allow_tf32", "cuda_matmul_allow_bf16_reduced_precision_reduction"):
        value = precision.get(key)
        if value is not None:
            if type(value) is not bool:
                raise ValueError(f"numerical precision metadata must be boolean: {key}")
            metadata[key] = value
    return {
        key: str(value).lower() if type(value) is bool else str(value)
        for key, value in metadata.items()
        if value is not None
    }


def _blank_cursor():
    return {"offset": 0, "count": 0, "prefix_sha256": _EMPTY_SHA, "last_step": -1}


class RLMetricSync:
    """Append-only import with per-stream offsets and lost-acknowledgment recovery."""

    def __init__(self, client, state_path):
        self.client = client
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state = (
            json.loads(self.state_path.read_text())
            if self.state_path.exists()
            else {"format": "archlab-rl-mlflow-v1", "runs": {}}
        )
        if self.state.get("format") != "archlab-rl-mlflow-v1":
            raise ValueError("state belongs to a different synchronizer")

    def save(self):
        atomic_json(self.state_path, self.state)

    def ensure_run(self, spec, contract):
        from mlflow.entities import Param, RunTag

        if not isinstance(spec.get("id"), str) or _IDENTITY.fullmatch(spec["id"]) is None:
            raise ValueError("invalid RL source identity")
        root = str(Path(spec["path"]).resolve())
        digest = _digest(contract)
        local = self.state["runs"].get(spec["id"])
        if local:
            expected = (root, digest, spec["experiment"], spec["variant"])
            if (
                tuple(local[k] for k in ("source_path", "contract_sha256", "experiment", "variant"))
                != expected
            ):
                raise ValueError("immutable RL source contract or identity changed")
            return local
        experiment_name = canonical_experiment(spec["experiment"])
        experiment = self.client.get_experiment_by_name(experiment_name)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(experiment_name, tags={"archlab.managed": "true"})
        )
        matches = self.client.search_runs(
            [experiment_id],
            filter_string=f"tags.`archlab.rl_source_id` = '{spec['id']}'",
            max_results=2,
        )
        if len(matches) > 1:
            raise ValueError("duplicate RL source identities in MLflow")
        origin = int(time.time() * 1000)
        tags = {
            "archlab.rl_source_id": spec["id"],
            "archlab.phase": "online-rl",
            "archlab.variant": spec["variant"],
            "archlab.rl_source_path": root,
            "archlab.rl_contract_sha256": digest,
            "archlab.rl_ingestion_origin_ms": str(origin),
        }
        if spec.get("parent_run_id"):
            tags["archlab.parent_run_id"] = str(spec["parent_run_id"])
        run = (
            matches[0]
            if matches
            else self.client.create_run(experiment_id, run_name=spec["name"], tags=tags)
        )
        remote = run.data.tags
        if matches:
            for key in (
                "archlab.phase",
                "archlab.variant",
                "archlab.rl_source_path",
                "archlab.rl_contract_sha256",
            ):
                if remote.get(key) != tags[key]:
                    raise ValueError("existing run is not this immutable RL source")
            origin = int(remote["archlab.rl_ingestion_origin_ms"])
        streams = {}
        for name in _STREAMS:
            marker = remote.get(f"archlab.rl_cursor.{name}")
            streams[name] = json.loads(marker) if marker else _blank_cursor()
        local = {
            "run_id": run.info.run_id,
            "experiment_id": experiment_id,
            "experiment": spec["experiment"],
            "variant": spec["variant"],
            "source_path": root,
            "contract_sha256": digest,
            "origin_ms": origin,
            "streams": streams,
            "recovered": bool(matches),
            "profile": json.loads(remote[_PROFILE_TAG]) if remote.get(_PROFILE_TAG) else None,
        }
        self.client.log_batch(
            run.info.run_id,
            params=[Param(k, v) for k, v in _metadata(spec, contract).items()],
            tags=[RunTag(k, v) for k, v in tags.items() if k != "archlab.rl_ingestion_origin_ms"],
        )
        self.state["runs"][spec["id"]] = local
        self.save()
        return local

    def _send(self, local, name, row, raw, start, end, prefix_digest):
        from mlflow.entities import Metric, RunTag

        cursor = local["streams"][name]
        step = _step(row)
        if step < cursor["last_step"]:
            raise ValueError("metric steps went backwards")
        values = train_values(row) if name == "train" else evaluation_values(row)
        timestamp = row.get("timestamp_ms", local["origin_ms"] + cursor["count"])
        if type(timestamp) is not int or timestamp < 0:
            raise ValueError("timestamp_ms must be a nonnegative integer")
        pending = {
            "stream": name,
            "start": start,
            "end": end,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "timestamp_ms": timestamp,
        }
        recovering = "pending" in local or local.get("recovered", False)
        if "pending" in local and local["pending"] != pending:
            raise ValueError("pending metric record changed before acknowledgement")
        local["pending"] = pending
        self.save()
        metrics = [Metric(key, value, timestamp, step) for key, value in values.items()]
        if recovering:
            missing = []
            for metric in metrics:
                history = self.client.get_metric_history(local["run_id"], metric.key)
                if not any(
                    item.step == metric.step
                    and item.timestamp == metric.timestamp
                    and item.value == metric.value
                    for item in history
                ):
                    missing.append(metric)
            metrics = missing
        if metrics:
            self.client.log_batch(local["run_id"], metrics=metrics, synchronous=True)
        committed = {
            "offset": end,
            "count": cursor["count"] + 1,
            "prefix_sha256": prefix_digest,
            "last_step": step,
        }
        tags = [RunTag(f"archlab.rl_cursor.{name}", json.dumps(committed, sort_keys=True))]
        if "policy_version" in row:
            tags.append(
                RunTag(f"archlab.rl_last_{name}_policy_version", str(row["policy_version"]))
            )
        # Publish remote cursor only after acknowledged metric writes.
        self.client.log_batch(local["run_id"], tags=tags, synchronous=True)
        local["streams"][name] = committed
        local.pop("pending", None)
        local["recovered"] = False
        self.save()

    def _sync_stream(self, local, name, path):
        cursor = local["streams"][name]
        if not path.exists():
            if cursor["offset"]:
                raise ValueError("previously imported metric stream disappeared")
            return 0
        if path.stat().st_size < cursor["offset"]:
            raise ValueError("metric stream was truncated")
        imported = 0
        with path.open("rb") as stream:
            hasher = hashlib.sha256()
            remaining = cursor["offset"]
            while remaining:
                part = stream.read(min(remaining, 1024 * 1024))
                if not part:
                    raise ValueError("metric stream truncated during read")
                hasher.update(part)
                remaining -= len(part)
            if hasher.hexdigest() != cursor["prefix_sha256"]:
                raise ValueError("previously imported metric prefix changed")
            while True:
                start = stream.tell()
                raw = stream.readline(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise ValueError("metric record exceeds one MiB")
                if not raw or not raw.endswith(b"\n"):
                    break  # A live writer has not committed the final line yet.
                if not raw.strip():
                    raise ValueError("blank metric records are not permitted")
                row = json.loads(raw)
                hasher.update(raw)
                self._send(local, name, row, raw, start, stream.tell(), hasher.hexdigest())
                imported += 1
        return imported

    def _sync_profile(self, local, path, *, recovered=False):
        from mlflow.entities import Metric, RunTag

        if not path.exists():
            if local.get("profile") or local.get("pending_profile"):
                raise ValueError("previously observed rollout profile disappeared")
            return 0
        if path.stat().st_size > _PROFILE_MAX_BYTES:
            raise ValueError("rollout profile exceeds the bounded observer budget")
        with path.open("rb") as stream:
            raw = stream.read(_PROFILE_MAX_BYTES + 1)
        if len(raw) > _PROFILE_MAX_BYTES:
            raise ValueError("rollout profile grew beyond the bounded observer budget")
        source_sha = hashlib.sha256(raw).hexdigest()
        if local.get("profile"):
            if local["profile"]["sha256"] != source_sha:
                raise ValueError("previously imported rollout profile changed")
            return 0
        profile = json.loads(raw)
        values = profile_values(profile)
        marker = {
            "sha256": source_sha,
            "timestamp_ms": local["origin_ms"],
            "metric_count": len(values),
        }
        recovering = bool(local.get("pending_profile") or recovered)
        if local.get("pending_profile") and local["pending_profile"] != marker:
            raise ValueError("pending rollout profile changed before acknowledgement")
        local["pending_profile"] = marker
        self.save()
        metrics = [Metric(key, value, marker["timestamp_ms"], 0) for key, value in values.items()]
        if recovering:
            metrics = [
                metric
                for metric in metrics
                if not any(
                    previous.step == metric.step
                    and previous.timestamp == metric.timestamp
                    and previous.value == metric.value
                    for previous in self.client.get_metric_history(local["run_id"], metric.key)
                )
            ]
        if metrics:
            self.client.log_batch(local["run_id"], metrics=metrics, synchronous=True)
        tags = [
            RunTag(_PROFILE_TAG, json.dumps(marker, sort_keys=True)),
            RunTag("archlab.rl_profile_scope", "rollout-throughput-profile-not-MFU"),
        ]
        if type(profile.get("input_token_count_includes_padding")) is bool:
            tags.append(
                RunTag(
                    "archlab.rl_profile_input_tokens_include_padding",
                    str(profile["input_token_count_includes_padding"]).lower(),
                )
            )
        self.client.log_batch(local["run_id"], tags=tags, synchronous=True)
        local["profile"] = marker
        local.pop("pending_profile", None)
        self.save()
        return len(metrics)

    def sync_run(self, spec):
        root = Path(spec["path"])
        contract_path = root / "RUN_CONTRACT.json"
        if not contract_path.exists():
            return {
                "id": spec["id"],
                "state": "pending",
                "new_train_records": 0,
                "new_eval_records": 0,
            }
        contract = json.loads(contract_path.read_text())
        local = self.ensure_run(spec, contract)
        profile_recovery = bool(local.get("recovered"))
        counts = {}
        order = list(_STREAMS)
        if local.get("pending"):
            pending_stream = local["pending"]["stream"]
            order.remove(pending_stream)
            order.insert(0, pending_stream)
        for name in order:
            counts[name] = self._sync_stream(local, name, root / _STREAMS[name])
        profile_metrics = self._sync_profile(
            local, root / "PROFILE.json", recovered=profile_recovery
        )
        active = sum(cursor["count"] for cursor in local["streams"].values()) > 0
        phase = "tracking" if active else "pending"
        terminal = None
        if any(root.glob("rank-*-failure.json")):
            phase, terminal = "failed", "FAILED"
        elif (root / "COMPLETE.json").exists():
            phase, terminal = "complete", "FINISHED"
        elif (root / "STOPPED.json").exists():
            phase, terminal = "stopped", "FINISHED"
        if terminal and local.get("terminal_status") != terminal:
            from mlflow.entities import RunTag

            self.client.log_batch(local["run_id"], tags=[RunTag("archlab.rl_state", phase)])
            self.client.set_terminated(local["run_id"], status=terminal)
            local["terminal_status"] = terminal
            self.save()
        return {
            "id": spec["id"],
            "run_id": local["run_id"],
            "experiment_id": local["experiment_id"],
            "state": phase,
            "new_train_records": counts["train"],
            "new_eval_records": counts["eval"],
            "new_profile_metrics": profile_metrics,
            "last_update_step": local["streams"]["train"]["last_step"],
        }


@contextmanager
def bootstrap_dns(mapping, tracking_uri):
    """Optional in-process exact-host resolution, never a system hosts-file edit."""
    hostname = urlparse(tracking_uri).hostname
    mapping = mapping or {}
    if not isinstance(mapping, dict) or any(key != hostname for key in mapping):
        raise ValueError("bootstrap_dns may only override the selected tracking hostname")
    addresses = {host: str(ipaddress.ip_address(value)) for host, value in mapping.items()}
    original = socket.getaddrinfo

    def resolve(host, *args, **kwargs):
        return original(addresses.get(host, host), *args, **kwargs)

    if addresses:
        socket.getaddrinfo = resolve
    try:
        yield
    finally:
        socket.getaddrinfo = original


def rl_mlflow_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--use-browser-uri", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("interval must be positive")
    args.state.parent.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads(args.config.read_text())
        credentials = json.loads(args.credentials.read_text())
        use_browser = args.use_browser_uri or config.get("use_browser_uri", False)
        uri = credentials["browser_uri" if use_browser else "tracking_uri"]
        with (
            args.state.with_suffix(".lock").open("w") as lock,
            bootstrap_dns(config.get("bootstrap_dns"), uri),
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            client = configure_client(args.credentials)
            if use_browser:
                from mlflow import MlflowClient

                client = MlflowClient(tracking_uri=uri)
            sync = RLMetricSync(client, args.state)
            while True:
                summary = {"utc": datetime.now(UTC).isoformat(), "runs": [], "errors": []}
                for spec in json.loads(args.config.read_text())["runs"]:
                    try:
                        result = sync.sync_run(spec)
                        summary["runs"].append(result)
                        print(json.dumps(result), flush=True)
                    except Exception as error:
                        # HTTP exception messages may contain headers/tokens: log class only.
                        summary["errors"].append(
                            {"id": spec.get("id"), "type": type(error).__name__}
                        )
                atomic_json(args.state.parent / "RL_SYNC_STATUS.json", summary)
                if not args.watch:
                    return int(bool(summary["errors"]))
                time.sleep(args.interval)
    except Exception as error:
        print(json.dumps({"state": "failed", "type": type(error).__name__}), flush=True)
        return 1
