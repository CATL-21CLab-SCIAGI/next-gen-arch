"""Verified dataset part publication, reuse, legacy part import, and normalized problem hashing."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

from archlab.artifacts import atomic_write_json, sha256_file

EXPECTED_FORMAT = "archlab-nemotron-math-sft-v1"
EXPECTED_PART_FORMAT = "archlab-nemotron-math-part-v1"
LEGACY_IMPLEMENTATION_SHA256 = "8d77664898eceb1813714c6774ffb7484b3b2d2dc5a157c3bbd8fb66fa2162ba"
LEGACY_RENDERER_SHA256 = "24ec8341d94ab955a3d5e80fa553f30135b6eda8d02ac95d237187fa00ba5867"
V3_IMPLEMENTATION_SHA256 = "ecdb44fa506b1450109107315b8309b1c03fd23ff4182729fd514927a79cb19c"
V3_RENDERER_SHA256 = "a6f17b6681c3b30e632f4c38c7fc766ac935d09ff122c373dfee8611dce26178"
POLICY = "deepseek-v41-reviewed-v1-v3-success-domain-unchanged-native-endings-v4"


def json_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def problem_key(question: str) -> str:
    normalized = "\n".join(line.strip() for line in question.replace("\r\n", "\n").split("\n")).strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def verify_part(directory: Path, expected: dict) -> dict | None:
    ready = directory / "READY.json"
    if not ready.exists():
        return None
    manifest = json.loads(ready.read_text())
    if "format" in expected or manifest.get("format") == EXPECTED_PART_FORMAT:
        if manifest.get("format") != EXPECTED_PART_FORMAT or manifest.get("contract") != expected:
            raise ValueError(f"existing part contract mismatch at {directory}")
    else:
        for key in ("id", "task_sha256", "contract_sha256", "documents", "tokens"):
            if key in expected and manifest.get(key) != expected[key]:
                raise ValueError(f"existing part contract mismatch at {directory}")
    for item in manifest["files"]:
        path = directory / item["name"]
        size_key = "bytes" if "bytes" in item else "size"
        if (
            not path.exists()
            or (size_key in item and path.stat().st_size != item[size_key])
            or sha256_file(path) != item["sha256"]
        ):
            raise ValueError(f"corrupt prepared part file checksum {path}")
    return manifest


def publish_part(staging: Path, destination: Path, manifest: dict) -> None:
    manifest["files"] = [
        {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(staging.iterdir())
        if p.name not in ("READY.json", "ORIGIN_READY.json")
    ]
    atomic_write_json(staging / "READY.json", manifest, sort_keys=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, destination)


def validate_legacy_contract(current, legacy):
    if legacy.get("tokenizer_format") == "limite":
        if (
            legacy.get("schema_version") != 5
            or current.get("schema_version") != 6
            or current.get("tokenizer_format") != "limite"
            or legacy.get("implementation_sha256")
            != "3bfc63d968072add2a4d1ffd2e43386cfe19d05f4d8408fa7a52a21989a71916"
            or legacy.get("renderer_sha256")
            != "42b27479de41bca0a4c2bb0a263a5e24a60c6329ab8f3f527b8f30b8ef6364aa"
        ):
            raise ValueError("Only the audited Violetto v1 success domain can be imported")
        allowed = {"schema_version", "implementation_sha256", "renderer_sha256", "filtering", "reuse_completed"}
        if {k: v for k, v in current.items() if k not in allowed} != {
            k: v for k, v in legacy.items() if k not in allowed
        }:
            raise ValueError("Legacy source/tokenizer/split/runtime contract is not identical")
        return
    signature = (
        legacy.get("schema_version"),
        legacy.get("implementation_sha256"),
        legacy.get("renderer_sha256"),
        legacy.get("assistant_message_policy"),
    )
    reviewed = {
        (2, LEGACY_IMPLEMENTATION_SHA256, LEGACY_RENDERER_SHA256, None),
        (3, V3_IMPLEMENTATION_SHA256, V3_RENDERER_SHA256, "lossless-assistant-sequences-and-terminal-calls-v2"),
    }
    if (
        signature not in reviewed
        or current.get("schema_version") != 4
        or legacy.get("tokenizer_format") != "deepseek-v41"
        or current.get("tokenizer_format") != "deepseek-v41"
        or legacy.get("ending") != "One native BOS; native assistant EOS; no extra EOD"
        or current.get("ending") != "Exact native source ending; no added EOS/EOD; incomplete trajectories flagged"
    ):
        raise ValueError("Only audited DeepSeek V4.1 v1/v3 contracts can be imported")
    allowed = {
        "schema_version",
        "implementation_sha256",
        "renderer_sha256",
        "assistant_message_policy",
        "reuse_completed",
        "ending",
    }
    if {k: v for k, v in current.items() if k not in allowed} != {
        k: v for k, v in legacy.items() if k not in allowed
    }:
        raise ValueError("Legacy source/tokenizer/split/runtime contract is not identical")


def validate_legacy_part(task, part, contract_hash):
    if (
        part["id"] != task["id"]
        or part["task_sha256"] != json_sha(task)
        or part["contract_sha256"] != contract_hash
        or part["documents"] + part.get("excluded_documents", 0) != task["rows"]
        or part["source"] != task["source"]
        or part["row_start"] != task["row_start"]
    ):
        raise ValueError("Legacy part coverage/provenance mismatch")
    expected_files = {"excluded.metadata.jsonl.gz"} if "excluded_documents" in part else set()
    for summary in part["partitions"].values():
        for suffix in (".bin", ".idx", ".metadata.jsonl.gz"):
            expected_files.add(summary["prefix"] + suffix)
    names = [item["name"] for item in part["files"]]
    if (
        len(names) != len(set(names))
        or set(names) != expected_files
        or any(Path(name).name != name or name in ("", ".", "..") for name in names)
        or sum(p["documents"] for p in part["partitions"].values()) != part["documents"]
        or sum(p["tokens"] for p in part["partitions"].values()) != part["tokens"]
    ):
        raise ValueError("Legacy part payload inventory is invalid")


def import_contract(current, directory):
    root = Path(directory).resolve()
    legacy = json.loads((root / "manifest.json").read_text())
    validate_legacy_contract(current, legacy)
    legacy_hash = json_sha(legacy)
    parts = {}
    for task in current["tasks"]:
        marker = root / "parts" / task["id"] / "READY.json"
        if not marker.exists():
            continue
        part = json.loads(marker.read_text())
        validate_legacy_part(task, part, legacy_hash)
        parts[task["id"]] = sha256_file(marker)
    return dict(
        directory=str(root),
        contract_sha256=legacy_hash,
        policy=(
            "limite-reviewed-v1-success-domain-unchanged-v2"
            if current.get("tokenizer_format") == "limite"
            else POLICY
        ),
        implementation_sha256=sha256_file(__file__),
        parts=parts,
    )


def reuse_part(task, settings, local, destination):
    origin = settings["reuse_completed"]
    source = Path(origin["directory"]) / "parts" / task["id"]
    marker = source / "READY.json"
    if sha256_file(marker) != origin["parts"][task["id"]]:
        raise ValueError("Legacy READY marker changed since inventory")
    legacy = json.loads(marker.read_text())
    validate_legacy_part(task, legacy, origin["contract_sha256"])
    verify_part(source, legacy)
    for item in legacy["files"]:
        shutil.copyfile(source / item["name"], local / item["name"])
    verify_part(local, legacy)
    manifest = copy.deepcopy(legacy)
    manifest["contract_sha256"] = settings["contract_sha256"]
    manifest["reused_from"] = dict(
        directory=str(source),
        contract_sha256=origin["contract_sha256"],
        ready_sha256=origin["parts"][task["id"]],
        policy=origin.get("policy", POLICY),
        original_manifest=legacy,
    )
    atomic_write_json(local / "ORIGIN_READY.json", legacy)
    atomic_write_json(local / "READY.json", manifest)
    publish_part(local, destination, manifest)
    return manifest


def _same_sources(existing: list[dict], expected: list[dict]) -> bool:
    keys = ("name", "split", "revision", "files", "heldout_problems_per_source")
    left = [{key: row[key] for key in keys} for row in existing]
    right = [{key: row[key] for key in keys} for row in expected]
    return left == right


def verify_prepared_dataset(directory: Path, expected: dict) -> dict:
    ready_path = directory / "READY.json"
    manifest_path = directory / "manifest.json"
    if not ready_path.exists() or not manifest_path.exists():
        raise ValueError(f"incomplete prepared dataset at {directory}")
    ready = json.loads(ready_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != EXPECTED_FORMAT or ready.get("format") != EXPECTED_FORMAT:
        raise ValueError(f"unsupported prepared dataset format at {directory}")
    if ready.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"READY.json does not match manifest.json at {directory}")
    for key in ("target", "seed", "context_length", "template_sha256", "tokenizer_files"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"prepared dataset {key} mismatch at {directory}")
    if not _same_sources(manifest.get("sources", []), expected["sources"]):
        raise ValueError(f"prepared dataset sources mismatch at {directory}")
    for source in expected["sources"]:
        part_dir = directory / "parts" / source["name"]
        part_contract = {
            "target": expected["target"],
            "source": source["name"],
            "revision": source["revision"],
            "files": source["files"],
            "tokenizer": expected["tokenizer_files"],
            "template_sha256": expected["template_sha256"],
            "context_length": expected["context_length"],
            "heldout": source["heldout_problems_per_source"],
            "seed": expected["seed"],
        }
        if verify_part(part_dir, part_contract) is None:
            raise ValueError(f"missing verified part {part_dir}")
    heldout = directory / "heldout-problems.jsonl"
    if not heldout.exists() or sha256_file(heldout) != manifest.get("heldout_manifest_sha256"):
        raise ValueError(f"corrupt heldout manifest at {heldout}")
    exclusions = directory / "template-exclusions.json"
    if "template_exclusions" in manifest and (
        not exclusions.exists() or sha256_file(exclusions) != manifest["template_exclusions"]["sha256"]
    ):
        raise ValueError(f"corrupt template exclusions manifest at {exclusions}")
    return manifest


def reuse_verified_dataset(source: Path, destination: Path, expected: dict) -> dict:
    source = source.resolve(strict=True)
    if destination.is_symlink():
        if destination.resolve(strict=True) != source:
            raise ValueError(f"existing dataset link {destination} does not point to {source}")
        return verify_prepared_dataset(destination, expected)
    if destination.exists():
        if destination.resolve(strict=True) != source:
            raise ValueError(f"refusing to overwrite existing dataset directory {destination}")
        return verify_prepared_dataset(destination, expected)
    manifest = verify_prepared_dataset(source, expected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.link.tmp"
    staging.unlink(missing_ok=True)
    staging.symlink_to(source)
    os.replace(staging, destination)
    return manifest
