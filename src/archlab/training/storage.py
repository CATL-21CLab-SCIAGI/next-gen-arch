"""Consolidated OSS checkpointing, retention, offload, model migration, and results planning."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from archlab.artifacts import atomic_write_json

"""Newest-complete checkpoint retention for explicitly configured experiment roots.

Runs outside immutable training code. Completion markers and every shard's payload
lengths are checked before an older checkpoint is removed. Incomplete saves remain.
"""




# Retention receipts historically permit non-finite values and retain key order.
atomic_json = partial(atomic_write_json, sort_keys=False, allow_nan=True, create_parents=False)


def utc():
    return datetime.now(UTC).isoformat()


def confined(root, relative):
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"unsafe checkpoint path: {path}")
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f"symlink checkpoint parent: {parent}")
    return path


def validate(path):
    if path.is_symlink():
        raise ValueError(f"symlink checkpoint: {path}")
    marker = json.loads(confined(path, "COMPLETE.json").read_text())
    if marker["format"] != "archlab-v41-full-sharded-v1":
        raise ValueError("unsupported checkpoint format")
    if (
        len(marker["manifests"]) != marker["world_size"]
        or len(set(marker["manifests"])) != marker["world_size"]
    ):
        raise ValueError("missing or duplicated rank manifests")
    sizes = {
        "torch.bfloat16": 2,
        "torch.float16": 2,
        "torch.float32": 4,
        "torch.float64": 8,
        "torch.int64": 8,
        "torch.int32": 4,
        "torch.int16": 2,
        "torch.int8": 1,
        "torch.uint8": 1,
        "torch.bool": 1,
    }
    payloads = 0
    names = None
    for rank, relative in enumerate(marker["manifests"]):
        manifest_path = confined(path, relative)
        manifest = json.loads(manifest_path.read_text())
        for key in ("contract", "cursor", "world_size"):
            if manifest[key] != marker[key]:
                raise ValueError(f"rank {rank} {key} mismatch")
        if manifest["rank"] != rank:
            raise ValueError("rank mismatch")
        current_names = [entry["name"] for entry in manifest["tensors"]]
        if names is not None and current_names != names:
            raise ValueError("tensor names differ across ranks")
        names = current_names
        for entry in manifest["tensors"]:
            if sum(c["elements"] for c in entry["chunks"]) != math.prod(entry["shape"]):
                raise ValueError("tensor chunks incomplete")
            for chunk in entry["chunks"]:
                payload = confined(
                    path, str(manifest_path.parent.relative_to(path) / chunk["file"])
                )
                size = payload.stat().st_size
                raw = chunk["elements"] * sizes[entry["dtype"]]
                if not raw <= size < raw + 65536:
                    raise ValueError(f"bad payload length: {payload}")
                payloads += 1
        for filename in [*manifest["optimizer_states"], "rng.pt"]:
            payload = confined(path, str(manifest_path.parent.relative_to(path) / filename))
            if payload.stat().st_size <= 0:
                raise ValueError(f"empty payload: {payload}")
            payloads += 1
    return {
        "path": str(path),
        "cursor": marker["cursor"],
        "ranks": marker["world_size"],
        "payload_files_checked": payloads,
        "validated_utc": utc(),
        "validation": "all rank identities, tensor element counts and payload lengths; optimizer/RNG presence",
    }


def complete_paths(group):
    paths = [Path(p) for p in group.get("paths", [])]
    for root in group.get("roots", []):
        parent = Path(root)
        if parent.is_symlink() or parent.resolve() != parent:
            raise ValueError("root must be absolute and contain no symlinks")
        paths.extend(p for p in parent.glob("step-*") if re.fullmatch(r"step-\d+", p.name))
    result = []
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"symlink candidate: {path}")
        marker = path / "COMPLETE.json"
        if marker.exists():
            data = json.loads(marker.read_text())
            result.append((data["cursor"]["step"], data["cursor"]["supervised_tokens"], path))
    return sorted(result, key=lambda x: (x[0], x[1], str(x[2])))


def inventory_tree(path):
    # DirEntry type checks use directory metadata; avoid three serial NAS stat
    # round trips for each of the tens of thousands of files in a checkpoint.
    files = []
    folders = [path]
    while folders:
        with os.scandir(folders.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError(f"symlink inside deletion candidate: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    folders.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    files.append(Path(entry.path))
                else:
                    raise ValueError(f"unexpected checkpoint entry: {entry.path}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        size = sum(pool.map(lambda p: p.stat().st_size, files))
    return files, size


def delete_tree(path):
    # Rank subdirectories are independent. Limit concurrency to eight metadata
    # workers; no model payloads are read and no GPU memory is used.
    def remove(child):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(remove, list(path.iterdir())))
    path.rmdir()


def remove_checkpoint(path, replacement, audit):
    # Archive manifests before deletion. Refuse symlinks anywhere in the tree.
    files, size = inventory_tree(path)
    key = hashlib.sha256(str(path).encode()).hexdigest()[:20]
    archive = audit / "deleted" / key
    archive.mkdir(parents=True, exist_ok=True)
    for source in files:
        if source.name in ("COMPLETE.json", "MANIFEST.json"):
            target = archive / source.relative_to(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    staged = path.parent / (".retention-delete-" + key)
    receipt = {
        "original": str(path),
        "staged": str(staged),
        "replacement": str(replacement),
        "bytes": size,
        "started_utc": utc(),
        "complete": False,
    }
    atomic_json(archive / "RECEIPT.json", receipt)
    path.rename(staged)
    delete_tree(staged)
    receipt.update(complete=True, completed_utc=utc())
    atomic_json(archive / "RECEIPT.json", receipt)
    return receipt


def sweep(config, audit, apply=False):
    audit.mkdir(parents=True, exist_ok=True)
    # A killed deletion is resumed only from a recorded, exact rename destination.
    if apply:
        for file in (audit / "deleted").glob("*/RECEIPT.json"):
            receipt = json.loads(file.read_text())
            if receipt["complete"]:
                continue
            staged = Path(receipt["staged"])
            if staged.exists():
                if staged.is_symlink() or not staged.name.startswith(".retention-delete-"):
                    raise ValueError("unsafe pending deletion")
                delete_tree(staged)
                receipt.update(complete=True, completed_utc=utc())
                atomic_json(file, receipt)
    result = {"utc": utc(), "apply": apply, "groups": [], "errors": []}
    for group in config["groups"]:
        try:
            candidates = complete_paths(group)
            if not candidates:
                continue
            newest = candidates[-1][2]
            protected_steps = set(config.get("protected_steps", [])) | set(
                group.get("protected_steps", [])
            )
            older = [
                x[2]
                for x in candidates[:-1]
                if str(x[2]) not in config.get("protected", {})
                and x[0] not in protected_steps
                and not (x[2] / "PINNED.json").exists()
                and not (x[2] / "EVAL_PENDING.json").exists()
                and not any((x[2] / ".checkpoint-readers").glob("*.json"))
            ]
            # Validate once for each newly completed save; immutable completed files
            # are not repeatedly read while the training shares NAS bandwidth.
            digest = hashlib.sha256((newest / "COMPLETE.json").read_bytes()).hexdigest()
            cache = audit / (
                "verified-" + hashlib.sha256(str(newest).encode()).hexdigest()[:20] + ".json"
            )
            if not cache.exists() or json.loads(cache.read_text()).get("marker_sha256") != digest:
                verification = validate(newest)
                verification["marker_sha256"] = digest
                atomic_json(cache, verification)
            record = {
                "name": group["name"],
                "newest": str(newest),
                "delete": [str(x) for x in older],
            }
            if apply:
                for root in group.get("roots", []):
                    atomic_json(
                        Path(root) / "LATEST.json",
                        {"path": str(newest), "marker_sha256": digest, "utc": utc()},
                    )
                record["removed"] = [remove_checkpoint(path, newest, audit) for path in older]
            result["groups"].append(record)
        except Exception as error:
            result["errors"].append({"group": group["name"], "error": repr(error)})
    atomic_json(audit / "LATEST.json", result)
    return result


def retention_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=60)
    args = parser.parse_args()
    if not 1 <= args.interval <= 60:
        raise ValueError("interval must be 1–60 seconds")
    args.audit.mkdir(parents=True, exist_ok=True)
    with (args.audit / "LOCK").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Retention is already running for this policy.", flush=True)
            return
        while True:
            result = sweep(json.loads(args.config.read_text()), args.audit, args.apply)
            print(json.dumps(result), flush=True)
            if not args.watch:
                if result["errors"]:
                    raise SystemExit(1)
                return
            time.sleep(args.interval)


"""Write immutable evaluation checkpoints through NAS links to a verified OSS mount."""





def require_oss_mount(target):
    existing = Path(target).resolve()
    while not existing.exists():
        existing = existing.parent
    # Stacked mounts can share a mountpoint. The opened path identifies which one serves I/O.
    fd = os.open(existing, os.O_PATH)
    try:
        fdinfo = Path(f"/proc/self/fdinfo/{fd}").read_text()
        mount_id = next(line.split()[1] for line in fdinfo.splitlines() if line.startswith("mnt_id:"))
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            mount, _, superblock = line.partition(" - ")
            fields = mount.split()
            if fields[0] != mount_id:
                continue
            fstype, _, options = superblock.split()
            if not fstype.startswith("fuse.ossfs"):
                break
            if "rw" not in fields[5].split(",") or "rw" not in options.split(","):
                raise ValueError(f"checkpoint destination is on read-only OSS: {target}")
            mountpoint = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
            return {"target": mountpoint, "fstype": fstype}
    finally:
        os.close(fd)
    raise ValueError(f"checkpoint destination is not mounted OSS: {target}")


def prepare_link(local, target):
    local, target = Path(local), Path(target)
    if not target.is_absolute() or target.resolve() != target:
        raise ValueError("OSS destination must be an absolute path without symlinks")
    if local.exists() or local.is_symlink() or target.exists():
        raise FileExistsError("checkpoint names are immutable; refusing to overwrite")
    require_oss_mount(target)
    target.mkdir(parents=True, exist_ok=False)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.symlink_to(target, target_is_directory=True)
    return local


def on_rank_zero(function):
    import torch.distributed as dist

    result = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = {"value": function()}
        except Exception as error:
            result[0] = {"error": repr(error)}
    dist.broadcast_object_list(result, src=0)
    if "error" in result[0]:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]


def prepare_distributed_checkpoint(local, target):
    on_rank_zero(lambda: str(prepare_link(local, target)))
    return Path(local)


def record_evaluation_checkpoint(output, checkpoint, *, milestone, budget=10_000_000_000):
    def record():
        if budget not in (1_000_000_000, 10_000_000_000) or milestone not in range(
            budget // 5, budget + 1, budget // 5
        ):
            raise ValueError("evaluation checkpoint is outside the five declared milestones")
        if not checkpoint.is_symlink():
            raise ValueError("evaluation checkpoint must link to OSS")
        target = checkpoint.resolve(strict=True)
        require_oss_mount(target)
        receipt = validate(target)
        marker = json.loads((target / "COMPLETE.json").read_text())
        if marker.get("contract", {}).get("target_supervised_tokens", budget) != budget:
            raise ValueError("checkpoint training budget differs from its milestone schedule")
        if marker["cursor"]["supervised_tokens"] < milestone:
            raise ValueError("checkpoint predates its token milestone")
        path = output / "EVAL_CHECKPOINTS.json"
        catalog = json.loads(path.read_text()) if path.exists() else {"checkpoints": []}
        if any(row["milestone_tokens"] == milestone for row in catalog["checkpoints"]):
            raise ValueError("duplicate evaluation checkpoint milestone")
        catalog["checkpoints"].append(
            {
                "milestone_tokens": milestone,
                "path": str(checkpoint),
                "oss_path": str(target),
                "cursor": marker["cursor"],
                "verification": receipt,
            }
        )
        atomic_write_json(path, catalog)
        return receipt

    return on_rank_zero(record)


"""Resumable verified copies, optionally replacing immutable NAS files with links."""




def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def assert_not_in_use(source):
    # Atomic replacement is NOT safe for mmap users on other NFS clients.
    # A persistent guard must remain until all readers of the corpus are stopped.
    for parent in Path(source).absolute().parents:
        if (parent / ".archlab-storage-in-use.json").exists() or any(
            (parent / ".checkpoint-readers").glob("*.json")
        ):
            raise ValueError(f"Active readers protect this storage tree: {parent}")


def transfer(source, destination, link=False, expected_sha=None):
    source, destination = Path(source), Path(destination)
    if not source.is_symlink() and source.resolve() == destination.resolve():
        raise ValueError("Source and destination must be different files")
    if source.is_symlink():
        if source.resolve() != destination.resolve():
            raise ValueError("Source is an unrelated symlink")
        checksum = sha(destination)
        if expected_sha is not None and checksum != expected_sha:
            raise ValueError("Existing linked payload differs from its sealed manifest")
        return {"bytes": destination.stat().st_size, "sha256": checksum, "linked": True}
    if not source.is_file():
        raise ValueError("Source must be a regular file")
    if link:
        assert_not_in_use(source)
    original = identity(source)
    for parent in (destination, *destination.parents):
        if parent.is_symlink():
            raise ValueError("Destination contains a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    checksum = None
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != original[1]:
            raise ValueError("Existing destination has different size/type")
        checksum = sha(source)
        if sha(destination) != checksum:
            raise ValueError("Existing destination has different bytes")
    else:
        partial = destination.with_name("." + destination.name + ".copy-" + uuid.uuid4().hex)
        digest = hashlib.sha256()
        try:
            with source.open("rb") as inp, partial.open("xb") as out:
                while chunk := inp.read(8 * 1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
                out.flush()
                os.fsync(out.fileno())
            checksum = digest.hexdigest()
            if expected_sha is not None and checksum != expected_sha:
                raise ValueError("Payload differs from its sealed manifest")
            if partial.stat().st_size != original[1] or sha(partial) != checksum:
                raise ValueError("Copied payload checksum mismatch")
            if identity(source) != original:
                raise ValueError("Source changed during copy")
            if destination.exists():
                if sha(destination) != checksum:
                    raise ValueError("Destination appeared with different content")
            else:
                # Each manifest owns a distinct destination and the transfer
                # database is locked against concurrent executions of the plan.
                partial.rename(destination)
        finally:
            partial.unlink(missing_ok=True)
    if identity(source) != original:
        raise ValueError("Source changed after verification")
    if expected_sha is not None and checksum != expected_sha:
        raise ValueError("Payload differs from its sealed manifest")
    if link:
        assert_not_in_use(source)
        temporary = source.with_name("." + source.name + ".oss-link-" + uuid.uuid4().hex)
        try:
            temporary.symlink_to(destination)
            if identity(source) != original:
                raise ValueError("Source changed before link replacement")
            os.replace(temporary, source)
        finally:
            temporary.unlink(missing_ok=True)
        if not source.is_symlink() or source.resolve() != destination.resolve():
            raise ValueError("Published symlink is incorrect")
    return {"bytes": original[1], "sha256": checksum, "linked": link}


def bulk_offload_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("Use 1–32 transfer workers")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    with args.database.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(args.database)
        db.execute(
            "CREATE TABLE IF NOT EXISTS transfers (source TEXT PRIMARY KEY, destination TEXT NOT NULL, link INTEGER NOT NULL, bytes INTEGER, sha256 TEXT, state TEXT NOT NULL, error TEXT)"
        )
        plan = [json.loads(line) for line in args.plan.read_text().split("\n") if line.strip()]
        if len({item["source"] for item in plan}) != len(plan) or len(
            {item["destination"] for item in plan}
        ) != len(plan):
            raise ValueError("Plan contains duplicate sources or destinations")
        for item in plan:
            old = db.execute(
                "SELECT destination,link FROM transfers WHERE source=?", (item["source"],)
            ).fetchone()
            if old and old != (item["destination"], int(item.get("link", False))):
                raise ValueError("Transfer plan changed under the existing journal")
            db.execute(
                "INSERT OR IGNORE INTO transfers VALUES (?,?,?,?,?,?,?)",
                (
                    item["source"],
                    item["destination"],
                    int(item.get("link", False)),
                    item.get("bytes"),
                    None,
                    "pending",
                    None,
                ),
            )
        db.commit()
        # Avoid a separate read transaction (and NFS lock round trip) per file.
        verified_sources = {
            row[0]
            for row in db.execute("SELECT source FROM transfers WHERE state='verified'")
        }
        pending = [item for item in plan if item["source"] not in verified_sources]
        began = time.monotonic()
        last_report = began
        errors = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {
                pool.submit(
                    transfer,
                    item["source"],
                    item["destination"],
                    item.get("link", False),
                    item.get("sha256"),
                ): item
                for item in pending
            }
            for completed, task in enumerate(as_completed(tasks), 1):
                item = tasks[task]
                try:
                    result = task.result()
                    db.execute(
                        "UPDATE transfers SET bytes=?,sha256=?,state=?,error=NULL WHERE source=?",
                        (result["bytes"], result["sha256"], "verified", item["source"]),
                    )
                except Exception as error:
                    errors += 1
                    db.execute(
                        "UPDATE transfers SET state=?,error=? WHERE source=?",
                        ("error", repr(error), item["source"]),
                    )
                    print(json.dumps({"error": str(error), "source": item["source"]}), flush=True)
                if completed % 32 == 0:
                    db.commit()
                if time.monotonic() - last_report > 20:
                    count, size = db.execute(
                        "SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM transfers WHERE state='verified'"
                    ).fetchone()
                    print(
                        json.dumps(
                            {
                                "verified_files": count,
                                "verified_bytes": size,
                                "total_files": len(plan),
                                "seconds": time.monotonic() - began,
                                "errors": errors,
                            }
                        ),
                        flush=True,
                    )
                    last_report = time.monotonic()
        db.commit()
        count, size = db.execute(
            "SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM transfers WHERE state='verified'"
        ).fetchone()
        summary = {
            "complete": count == len(plan),
            "verified_files": count,
            "total_files": len(plan),
            "verified_bytes": size,
            "errors": errors,
            "seconds": time.monotonic() - began,
        }
        args.database.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        if errors:
            raise SystemExit(1)


"""Copy and verify an immutable model directory before replacing it with a link."""



def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Source must be a real directory")
    result = {}
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(parent) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not (
                stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)
            ):
                raise ValueError(f"Unsupported source entry: {path}")
            if stat.S_ISREG(info.st_mode):
                result[str(path.relative_to(root))] = {
                    "bytes": info.st_size,
                    "mtime_ns": info.st_mtime_ns,
                    "inode": info.st_ino,
                }
    return result


def target_file(destination, relative):
    path = destination / relative
    for parent in [path, *path.parents]:
        if parent.is_symlink():
            raise ValueError(f"Destination symlink would redirect a write: {parent}")
        if parent == destination:
            break
    return path


def prepare(source, destination, journal):
    source, destination = source.absolute(), destination.absolute()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be disjoint")
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Destination must already be an explicit real directory")
    files = inventory(source)
    before = sorted(path.name for path in destination.iterdir())
    journal.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "source": str(source),
        "destination": str(destination),
        "phase": "copying",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "destination_children_before": before,
        "files": dict(files),
        "bytes": sum(info["bytes"] for info in files.values()),
    }
    save(journal, state)
    existing = {}
    for relative, info in files.items():
        target = target_file(destination, relative)
        if target.exists():
            if not target.is_file() or target.stat().st_size != info["bytes"]:
                raise ValueError(f"Destination collision: {relative}")
            source_hash = digest(source / relative)
            if source_hash != digest(target):
                raise ValueError(f"Destination content differs: {relative}")
            existing[relative] = source_hash

    def copy_one(item):
        relative, info = item
        src, dst = source / relative, target_file(destination, relative)
        if relative in existing:
            return relative, {**info, "sha256": existing[relative], "reused_existing": True}
        dst.parent.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256()
        with src.open("rb") as inp, dst.open("xb") as out:
            while chunk := inp.read(8 * 1024 * 1024):
                out.write(chunk)
                checksum.update(chunk)
            out.flush()
            os.fsync(out.fileno())
        if src.stat().st_size != info["bytes"] or src.stat().st_mtime_ns != info["mtime_ns"]:
            raise ValueError(f"Source changed during copy: {relative}")
        if dst.stat().st_size != info["bytes"] or digest(dst) != checksum.hexdigest():
            raise ValueError(f"Destination verification failed: {relative}")
        print(json.dumps({"copied_and_verified": relative, "bytes": info["bytes"]}), flush=True)
        return relative, {**info, "sha256": checksum.hexdigest(), "reused_existing": False}

    with ThreadPoolExecutor(max_workers=3) as pool:
        for relative, info in pool.map(copy_one, files.items()):
            state["files"][relative] = info
            save(journal, state)
    if inventory(source) != files:
        raise ValueError("Source tree changed during migration")
    if not set(before) <= set(path.name for path in destination.iterdir()):
        raise ValueError("Existing destination entries disappeared")
    state.update(phase="verified", verified_at_utc=datetime.now(UTC).isoformat())
    save(journal, state)
    return state


def commit(journal):
    state = json.loads(journal.read_text())
    source, destination = Path(state["source"]), Path(state["destination"])
    if state["phase"] != "verified":
        raise ValueError("Only a fully verified copy can be committed")
    expected = {
        key: {name: value[name] for name in ("bytes", "mtime_ns", "inode")}
        for key, value in state["files"].items()
    }
    if inventory(source) != expected:
        raise ValueError("Source changed after verification")
    for relative, info in state["files"].items():
        target = target_file(destination, relative)
        if target.stat().st_size != info["bytes"] or digest(target) != info["sha256"]:
            raise ValueError(f"Verified destination changed: {relative}")
    tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = source.parent / f".{source.name}.nas-backup-{tag}"
    link = source.parent / f".{source.name}.oss-link-{tag}"
    if backup.exists() or link.exists() or link.is_symlink():
        raise ValueError("Migration staging path exists")
    link.symlink_to(destination, target_is_directory=True)
    state.update(phase="switch_prepared", backup=str(backup), temporary_link=str(link))
    save(journal, state)
    # NFSv3 cannot exchange a directory and symlink atomically. Keep a verified
    # backup and restore it if publishing the link fails.
    source.rename(backup)
    try:
        link.rename(source)
    except BaseException:
        backup.rename(source)
        link.unlink(missing_ok=True)
        raise
    if not source.is_symlink() or source.resolve() != destination.resolve():
        raise ValueError("Symlink did not resolve to the verified destination")
    for relative, info in state["files"].items():
        if (source / relative).stat().st_size != info["bytes"]:
            raise ValueError("Original model path does not resolve correctly")
    if inventory(backup) != expected:
        raise ValueError("NAS backup changed; keeping it for recovery")
    state.update(phase="linked", linked_at_utc=datetime.now(UTC).isoformat())
    save(journal, state)
    shutil.rmtree(backup)
    state.update(
        phase="complete",
        completed_at_utc=datetime.now(UTC).isoformat(),
        removed_nas_bytes=state["bytes"],
    )
    save(journal, state)
    return state


def model_migration_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "commit"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.source is None or args.destination is None:
            parser.error("prepare requires --source and --destination")
        result = prepare(args.source, args.destination, args.journal)
    else:
        result = commit(args.journal)
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))


"""Select completed bulk result payloads without traversing immutable Git repos."""

EXTENSIONS = {'.pt', '.pth', '.safetensors', '.bin', '.idx', '.npy', '.npz', '.arrow', '.parquet', '.gguf', '.u32', '.u16'}


def build(source, destination, minimum_bytes=4*1024*1024):
    source, destination = source.absolute(), destination.absolute()
    tasks, pending, repos, active = [], [], [], []
    folders = [source]
    while folders:
        folder = folders.pop()
        with os.scandir(folder) as scan:
            entries = list(scan)
        names = {entry.name for entry in entries}
        if '.archlab-storage-in-use.json' in names:
            active.append(str(folder))
            continue
        if '.git' in names:
            repos.append(str(folder))
            continue
        if folder.name.startswith('step-') and folder.parent.name == 'checkpoints' and 'COMPLETE.json' not in names:
            pending.append(str(folder))
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if not entry.name.startswith('.retention-delete-'):
                    folders.append(path)
            elif path.suffix.lower() in EXTENSIONS and entry.is_file(follow_symlinks=False):
                info = entry.stat(follow_symlinks=False)
                if info.st_size >= minimum_bytes:
                    tasks.append({'source': str(path), 'destination': str(destination/path.relative_to(source)), 'bytes': info.st_size, 'link': True})
    return tasks, {'files': len(tasks), 'bytes': sum(t['bytes'] for t in tasks),
                   'incomplete_checkpoints_skipped': pending, 'source_repositories_skipped': len(repos),
                   'active_reader_trees_skipped': active,
                   'metadata_stays_on_nas': True, 'minimum_bytes': minimum_bytes}


def results_plan_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tasks, summary = build(args.source, args.destination)
    args.output.write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
