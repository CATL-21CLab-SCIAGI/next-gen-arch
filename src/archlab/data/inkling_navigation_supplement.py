"""Materialize the 4–8-move navigation supplement for the masked-policy experiment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.data import inkling_navigation, inkling_visual_actions, inkling_visual_expansion
from archlab.data.inkling_navigation import PROMPT, compute_score, distances, neighbors
from archlab.data.inkling_visual_actions import board_group, board_image, digest, make_row

NAME = "inkling-mini-navigation-long-routes-v1"
PARENT = "inkling-mini-visual-formal-actions-v2"
PARENT_SHA = "7a79f744f310b281df2533cc65f764de8f14cdea070bd7cc2ab98bc8c433e33e"


def row_for_case(case, index):
    board, start, goal = case["board"], tuple(case["start"]), tuple(case["goal"])
    group = board_group(board)
    picture = board_image(board, start, goal)
    distance = distances(board, goal)
    length = distance[start]
    if (
        group != case["group_id"]
        or length != case["distance"]
        or not 4 <= length <= 8
        or digest(picture) != case["image_sha256"]
        or digest(PROMPT.encode()) != case["prompt_sha256"]
    ):
        raise ValueError(f"invalid navigation source identity for {case['task_id']}")
    position = start
    route = ""
    while position != goal:
        move, position = next(
            (m, p) for m, p in neighbors(board, position) if distance[p] == distance[position] - 1
        )
        route += move
    row = make_row(
        "inkling_navigation",
        PROMPT,
        picture,
        dict(board=board, start=start, goal=goal),
        case["task_id"],
        group,
        "archlab-v2-navigation-generator",
        route,
    )
    truth = row["reward_model"]["ground_truth"]
    if (
        digest(truth.encode()) != case["truth_sha256"]
        or len(route) != length
        or compute_score("inkling_navigation", route + "U", truth)["score"] != 0
        or compute_score("inkling_navigation", route, truth, {"finish_reason": "length"})["score"]
        != 0
    ):
        raise ValueError("route verifier or source state mismatch")
    row["extra_info"]["index"] = index
    return row


def build(cohort_file, parent, output):
    cohort = json.loads(cohort_file.read_text())
    if (
        cohort["dataset_sha256"] != PARENT_SHA
        or sha256_file(parent / "manifest.json") != PARENT_SHA
    ):
        raise ValueError("parent dataset differs from the experiment")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    parent_groups, train_rows = set(), {}
    for split in ("train", "validation"):
        f = parent / (split + ".parquet")
        if sha256_file(f) != parent_manifest["files"][f.name]["sha256"]:
            raise ValueError(f"changed parent {split} split")
        for row in pq.read_table(
            f, columns=["data_source", "extra_info", "prompt", "reward_model"]
        ).to_pylist():
            if row["data_source"] == "inkling_navigation":
                parent_groups.add(row["extra_info"]["group_id"])
                if split == "train":
                    train_rows[row["extra_info"]["task_id"]] = row
    schema = pq.read_schema(parent / "train.parquet")
    train = [case for rows in cohort["train"].values() for case in rows]
    cases = {
        "train": train,
        "validation": [c for c in cohort["pilot"] if c["stratum"] == "navigation"],
        "test": [c for c in cohort["final"] if c["stratum"] == "navigation"],
    }
    groups, ids = set(), set()
    output.mkdir(exist_ok=False, parents=True)
    stats = {}
    for split, all_cases in cases.items():
        rows, lengths = [], Counter()
        for case in all_cases:
            task, group = case["task_id"], case["group_id"]
            if group in groups or task in ids:
                raise ValueError("repeated task or symmetry-equivalent walls across cohort")
            groups.add(group)
            ids.add(task)
            if case["source"] == "published-training" and split == "train":
                original = train_rows[task]
                if (
                    group != original["extra_info"]["group_id"]
                    or digest(original["reward_model"]["ground_truth"].encode())
                    != case["truth_sha256"]
                    or digest(original["prompt"][0]["content"].encode())
                    != case["source_prompt_sha256"]
                ):
                    raise ValueError("published training reference mismatch")
                continue
            if case["source"] != "new-v2-generator" or group in parent_groups or task in train_rows:
                raise ValueError("new board overlaps the published pool or has unknown provenance")
            rows.append(row_for_case(case, len(rows)))
            lengths[case["distance"]] += 1
        table = pa.Table.from_pylist(rows, schema=schema)
        f = output / (split + ".parquet")
        pq.write_table(table, f, compression="zstd")
        if not pq.read_table(f).equals(table):
            raise ValueError("navigation rows changed during serialization")
        stats[split] = dict(
            rows=len(rows),
            unique_layouts=len(rows),
            shortest_route_lengths=dict(sorted(lengths.items())),
        )
    if tuple(s["rows"] for s in stats.values()) != (263, 24, 36) or len(train) != 512:
        raise ValueError("unexpected 4–8-move experiment split counts")
    plan = {
        seed: [
            dict(
                task_id=c["task_id"],
                group_id=c["group_id"],
                prompt_sha256=c["prompt_sha256"],
                source_prompt_sha256=c["source_prompt_sha256"],
                dataset=PARENT if c["source"] == "published-training" else NAME,
            )
            for c in rows
        ]
        for seed, rows in cohort["train"].items()
    }
    atomic_write_json(output / "training-plan.json", plan)
    files = {
        p.name: dict(sha256=sha256_file(p), bytes=p.stat().st_size)
        for p in sorted(output.iterdir())
    }
    manifest = dict(
        dataset=NAME,
        version=1,
        parent=dict(dataset=PARENT, manifest_sha256=PARENT_SHA),
        cohort_sha256=sha256_file(cohort_file),
        splits=stats,
        files=files,
        provenance="Synthetic board layouts from archlab.data.inkling_visual_expansion.navigation; seed 643. The render and verifier are from the project under Apache-2.0.",
        source_sha256={
            Path(m.__file__).name: sha256_file(Path(m.__file__))
            for m in (inkling_visual_expansion, inkling_visual_actions, inkling_navigation)
        },
        builder_sha256=sha256_file(Path(__file__)),
        pyarrow=pa.__version__,
        prompt_sha256=digest(PROMPT.encode()),
        evaluation="validation = masked policy pilot; test = separately reserved final panel",
        training="Two disjoint 256-board sequences combine 263 new training boards with 249 references to existing training rows. Both use the directions-only public prompt and current image.",
        verifier="Original navigation full success requires a legal shortest route. Invalid and capped responses receive zero. All positive reference routes and terminal negative controls were replayed at build.",
    )
    atomic_write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.cohort, args.parent, args.output)["splits"]))


if __name__ == "__main__":
    main()
