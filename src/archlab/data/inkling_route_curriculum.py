"""Publish image-grounded route examples selected by a frozen policy on training layouts."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.data.inkling_navigation import PROMPT, compute_score, distances, neighbors
from archlab.data.inkling_visual_actions import board_group, board_image, digest, encode, make_row

NAME = "inkling-mini-native-route-grpo-curriculum-v1"
SELECTION_SHA = "253aeada375216c8dfd491bd2fd36cca3846981a011e2543c7ad8cc85d9ad462"


def shortest_route_reward(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Return the signed pilot's binary GRPO reward and the original partial diagnostic."""
    if data_source != "inkling_navigation":
        raise ValueError("the native route curriculum expects navigation tasks")
    original = compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    return {**original, "score": float(original["success"]), "progress_score": original["score"]}


def layout_groups(tree):
    if isinstance(tree, dict):
        if "group_id" in tree:
            yield tree["group_id"]
        for value in tree.values():
            yield from layout_groups(value)
    elif isinstance(tree, list):
        for value in tree:
            yield from layout_groups(value)


def checked_row(case, index):
    board = case["board"]
    start, goal = tuple(case["start"]), tuple(case["goal"])
    truth = dict(board=board, start=start, goal=goal)
    distance = distances(board, goal)
    picture = board_image(board, start, goal)
    if (
        distance[start] != case["distance"]
        or not 2 <= distance[start] <= 4
        or board_group(board) != case["group_id"]
        or digest(picture) != case["image_sha256"]
        or digest(encode(truth).encode()) != case["truth_sha256"]
        or digest(PROMPT.encode()) != case["prompt_sha256"]
    ):
        raise ValueError(f"invalid source identity for {case['task_id']}")
    pos, route = start, ""
    while pos != goal:
        move, pos = next(
            (m, dest) for m, dest in neighbors(board, pos) if distance[dest] == distance[pos] - 1
        )
        route += move
    row = make_row(
        "inkling_navigation",
        PROMPT,
        picture,
        truth,
        case["task_id"],
        case["group_id"],
        case["source"],
        route,
    )
    ground = row["reward_model"]["ground_truth"]
    if (
        compute_score("inkling_navigation", route + "U", ground)["score"]
        or compute_score("inkling_navigation", route, ground, {"finish_reason": "length"})["score"]
    ):
        raise ValueError("invalid terminal reward semantics")
    row["extra_info"]["index"] = index
    return row


def build(cohort_file, selection_file, datasets, prior_root, output):
    if sha256_file(selection_file) != SELECTION_SHA:
        raise ValueError("the v1 release requires the signed native selection")
    cohort = json.loads(cohort_file.read_bytes())
    selection = json.loads(selection_file.read_bytes())
    contract_file = selection_file.parent / "protocol" / "contract.json"
    contract = json.loads(contract_file.read_bytes())
    if (
        sha256_file(contract_file) != selection["contract_sha256"]
        or sha256_file(cohort_file) != contract["cohort_sha256"]
    ):
        raise ValueError("experiment contract or cohort differs from the frozen selection")
    pool = datasets / "inkling-mini-visual-formal-actions-v2"
    schema = pq.read_schema(pool / "train.parquet")
    excluded = set()
    for name, expected in cohort["published_manifests"].items():
        base = datasets / name
        if sha256_file(base / "manifest.json") != expected:
            raise ValueError(f"upstream pool changed: {name}")
        manifest = json.loads((base / "manifest.json").read_bytes())
        for path in sorted(base.glob("*.parquet")):
            if sha256_file(path) != manifest["files"][path.name]["sha256"]:
                raise ValueError(f"upstream split changed: {path}")
            rows = pq.read_table(path, columns=["data_source", "extra_info"]).to_pylist()
            excluded.update(
                r["extra_info"]["group_id"]
                for r in rows
                if r["data_source"] == "inkling_navigation"
            )
    for name, expected in cohort["excluded_inputs"].items():
        path = prior_root / name
        if sha256_file(path) != expected:
            raise ValueError(f"reserved group manifest changed: {path}")
        excluded.update(layout_groups(json.loads(path.read_bytes())))
    candidates = {c["task_id"]: c for c in cohort["candidates"]}
    candidate_index = {c["task_id"]: i for i, c in enumerate(cohort["candidates"])}
    eval_rows = {
        k: [r for r in cohort[p] if r["stratum"] == "navigation"]
        for k, p in (("validation", "pilot"), ("test", "final"))
    }
    all_cases = [*candidates.values(), *eval_rows["validation"], *eval_rows["test"]]
    groups = {c["group_id"] for c in all_cases}
    if len(candidates) != 384 or len(groups) != len(all_cases) or groups & excluded:
        raise ValueError("training census or held-out layout split collision")
    census_file = selection_file.with_name("census.json")
    census = json.loads(census_file.read_bytes())
    if (
        not selection["passed"]
        or sha256_file(census_file) != selection["census_sha256"]
        or census["input_sha256"] != sha256_file(cohort_file)
        or set(census["sha256_by_task"]) != candidates.keys()
    ):
        raise ValueError("selection differs from the measured training census")
    plan, certified = {}, {}
    training_cases = {"train": {}, "continuation": {}}
    for stage in ("train", "continuation"):
        plan[stage] = {}
        for seed, ordered in sorted(selection[stage].items()):
            sequence = []
            for choice in ordered:
                task = choice["task_id"]
                c = candidates[task]
                if (
                    choice["mass_sha256"] != census["sha256_by_task"][task]
                    or choice["distance"] != c["distance"]
                ):
                    raise ValueError("selected case differs from its signed native census")
                if task not in certified:
                    index = candidate_index[task]
                    mass_file = selection_file.parent / "mass" / f"{index:03}.json"
                    if sha256_file(mass_file) != census["sha256_by_task"][task]:
                        raise ValueError("selected observation differs from native census")
                    observed = json.loads(mass_file.read_bytes())
                    if observed["group_id"] != c["group_id"] or observed["task_id"] != task:
                        raise ValueError("selected observation has the wrong identity")
                    certified[task] = math.fsum(
                        v["sampling"] + v["message"] for v in observed["paths"].values()
                    )
                probability = choice["canonical_success_lower_bound"]
                if not 0 < probability <= 1 or abs(probability - certified[task]) > 1e-10:
                    raise ValueError("unverified selection probability")
                if any(
                    c[k] != choice[k]
                    for k in ("group_id", "image_sha256", "truth_sha256", "prompt_sha256")
                ):
                    raise ValueError("selected case differs from its source")
                sequence.append(
                    {
                        k: choice[k]
                        for k in (
                            "task_id",
                            "group_id",
                            "distance",
                            "role",
                            "canonical_success_lower_bound",
                            "mass_sha256",
                        )
                    }
                )
                training_cases[stage][task] = c
            plan[stage][seed] = sequence
    if not plan["train"] or any(not v for v in plan["train"].values()):
        raise ValueError("refusing to release an empty reward-bearing curriculum")
    if training_cases["train"].keys() & training_cases["continuation"].keys():
        raise ValueError("continuation training layouts must be separate from the pilot")
    output.mkdir(exist_ok=False, parents=True)
    stats, files = {}, {}
    for split, cases in {
        **{stage: list(v.values()) for stage, v in training_cases.items()},
        **eval_rows,
    }.items():
        rows = [checked_row(case, i) for i, case in enumerate(cases)]
        table = pa.Table.from_pylist(rows, schema=schema)
        path = output / (split + ".parquet")
        pq.write_table(table, path, compression="zstd")
        if not table.equals(pq.read_table(path)):
            raise ValueError(f"changed {split} rows during serialization")
        stats[split] = dict(
            rows=len(rows),
            unique_layouts=len({c["group_id"] for c in cases}),
            shortest_route_lengths=dict(sorted(Counter(c["distance"] for c in cases).items())),
        )
        files[path.name] = {"sha256": sha256_file(path)}
    refs = {
        p: [
            {k: e[k] for k in ("task_id", "group_id", "stratum", "truth_sha256", "prompt_sha256")}
            for e in cohort[p]
            if e["stratum"] != "navigation"
        ]
        for p in ("pilot", "final")
    }
    atomic_write_json(output / "training-plan.json", dict(**plan, retention_references=refs))
    files["training-plan.json"] = {"sha256": sha256_file(output / "training-plan.json")}
    manifest = dict(
        dataset=NAME,
        version=1,
        files=files,
        splits=stats,
        license="Apache-2.0",
        sources=cohort["published_manifests"],
        generator_sha256=cohort["generator_sha256"],
        cohort_sha256=sha256_file(cohort_file),
        selection_sha256=sha256_file(selection_file),
        native_census_sha256=selection["census_sha256"],
        policy_sha256="7e336a45391afc14f355a1f1e0a54ce6072c0e0fa5dc84cc904465b5c0cde0a1",
        reward_function="archlab.data.inkling_route_curriculum.shortest_route_reward",
        continuation="Use train.parquet for pilot groups. continuation.parquet contains distinct layouts reserved for a passed pilot. The two signed seed orders are in training-plan.json.",
        verifier="Binary legal shortest completion of an uncapped native response. The verifier separately records partial progress.",
        sampling="Canonical complete-sequence probabilities under the frozen full-vocabulary policy at temperature 0.85 select training prompts. Rollouts independently sample unconstrained responses. Held-out rows use the original prompt and an independent group split.",
        source="The local v2 visual navigation generator uses the original PNG renderer and directions-only public prompt. Training-plan diagnostics stay outside prompt and image fields.",
        builder_sha256=sha256_file(__file__),
        pyarrow=pa.__version__,
    )
    atomic_write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "selection", "datasets", "prior-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(build(a.cohort, a.selection, a.datasets, a.prior_root, a.output)["splits"]))


if __name__ == "__main__":
    main()
