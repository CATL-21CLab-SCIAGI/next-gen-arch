"""Score the frozen full-response A/B panel and bootstrap paired held-out task groups."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from tokenizers import Tokenizer

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.data.inkling_navigation import compute_score
from archlab.training.inkling_mix_screen import (
    STRATA,
    describe,
    evaluation_panel,
    group_id,
    stratify,
    task_id,
    verified_rows,
)


def compare(scored, cfg):
    paired = defaultdict(lambda: defaultdict(dict))
    for row in scored:
        paired[(row["seed"], row["stratum"])][row["task_id"]][row["arm"]] = row

    summaries, gaps, bygroup = {}, {}, {}
    no_regression = True
    for seed in cfg["seeds"]:
        summaries[seed], gaps[seed] = {}, {}
        for source in STRATA:
            matched = paired[(seed, source)]
            if len(matched) != cfg["eval_per_stratum"] or any(
                set(cases) != {"baseline", "expanded"} for cases in matched.values()
            ):
                raise ValueError("incomplete paired evaluation")
            metrics = {}
            for arm in ("baseline", "expanded"):
                selected = [v[arm] for v in matched.values()]
                groups = defaultdict(list)
                for row in selected:
                    groups[row["group_id"]].append((float(row["success"]), row["score"]))
                keys = sorted(groups)
                ag = np.asarray([np.mean(groups[k], axis=0) for k in keys])
                metrics[arm] = dict(
                    rows=len(selected),
                    groups=len(keys),
                    solved=sum(row["success"] for row in selected),
                    mean_reward=float(np.mean([row["score"] for row in selected])),
                    cluster_success=float(ag.mean(axis=0)[0]),
                    cluster_mean_reward=float(ag.mean(axis=0)[1]),
                    truncated=sum(not row["ended"] for row in selected),
                )
                bygroup[(seed, source, arm)] = {k: a for k, a in zip(keys, ag, strict=True)}
            a, b = metrics["baseline"], metrics["expanded"]
            gaps[seed][source] = [b[k] - a[k] for k in ("cluster_success", "cluster_mean_reward")]
            no_regression &= min(gaps[seed][source]) >= -1e-12
            metrics.update(
                gained=sum(
                    p["expanded"]["success"] and not p["baseline"]["success"]
                    for p in matched.values()
                ),
                lost=sum(
                    p["baseline"]["success"] and not p["expanded"]["success"]
                    for p in matched.values()
                ),
            )
            summaries[seed][source] = metrics
    fresh = ("v2_navigation", "v2_workplace", "formal")
    seeds = cfg["seeds"]
    fresh_gains = {s: float(np.mean([gaps[s][k][0] for k in fresh])) for s in seeds}
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = np.zeros(cfg["bootstrap_draws"])
    improved = 0
    for k in fresh:
        keys = sorted(bygroup[(seeds[0], k, "baseline")])
        if any(
            set(keys) != set(bygroup[(s, k, arm)])
            for s in seeds
            for arm in ("baseline", "expanded")
        ):
            raise ValueError("clusters differ across arms or seeds")
        delta = np.asarray(
            [
                np.mean(
                    [
                        bygroup[(s, k, "expanded")][i][0] - bygroup[(s, k, "baseline")][i][0]
                        for s in seeds
                    ]
                )
                for i in keys
            ]
        )
        improved += int((delta > 0).sum())
        sampled = rng.integers(len(keys), size=(len(draws), len(keys)))
        draws += delta[sampled].mean(axis=1) / len(fresh)
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    checks = dict(
        each_seed_fresh_macro_gain=min(fresh_gains.values()) > 0,
        every_seed_stratum_nonregressing=bool(no_regression),
        two_independent_improved_fresh_groups=improved >= 2,
        lower_paired_bound_positive=interval[0] > 0,
    )
    return dict(
        by_seed=summaries,
        cluster_differences=gaps,
        fresh_macro_success_delta_by_seed=fresh_gains,
        fresh_macro_mean_delta=float(np.mean(list(fresh_gains.values()))),
        paired_group_bootstrap_95=interval,
        bootstrap_draws=len(draws),
        uncertainty_scope="Fresh groups resampled within each stratum; shared draws across arms and both fixed seeds; formal clustered by paper.",
        improved_fresh_groups=improved,
        criteria=checks,
        decision="review_for_scale" if all(checks.values()) else "hold",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "recipe", "baseline-data", "expanded-data", "lean"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lean-path")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--previous-run", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.recipe.read_text())
    base = verified_rows(args.baseline_data, "validation")
    extra = verified_rows(args.expanded_data, "validation")
    panel = evaluation_panel(stratify(base, extra), cfg)
    train_base = verified_rows(args.baseline_data, "train")
    train_extra = verified_rows(args.expanded_data, "train")
    overlap = {group_id(r) for _, r in panel} & {group_id(r) for r in train_base + train_extra}
    if overlap:
        raise ValueError(f"evaluation groups present in training: {len(overlap)}")
    hashes = {
        "baseline": sha256_file(args.baseline_data / "manifest.json"),
        "expanded": sha256_file(args.expanded_data / "manifest.json"),
    }
    from archlab.data import inkling_formal
    from archlab.evaluation import lean_reward

    tokenizer = Tokenizer.from_file(str(args.parent / "tokenizer.json"))
    specials = {i for i, tok in tokenizer.get_added_tokens_decoder().items() if tok.special}
    old_panel_ids = set()
    for file in ("wave-128.json", "wave-512.json"):
        source = json.loads((args.previous_run / file).read_text())["heldout"]["by_source"]
        old_panel_ids.update(i for values in source.values() for i in values["task_ids"])
    old_groups = {group_id(r) for r in base if task_id(r) in old_panel_ids}
    old_overlap = {
        s: dict(
            rows=sum(k == s and task_id(r) in old_panel_ids for k, r in panel),
            groups=sum(k == s and group_id(r) in old_groups for k, r in panel),
        )
        for s in STRATA
    }
    scores = []
    proofs = {}
    outcomes = {}
    root = args.output
    for seed in cfg["seeds"]:
        for arm in ("baseline", "expanded"):
            d = root / f"{arm}-{seed}"
            train = json.loads((d / "train.json").read_text())
            train_plan = json.loads((d / "train-plan.json").read_text())
            if (
                not train["passed"]
                or train["groups"] != cfg["updates"]
                or train["sampled_action_tokens"] != cfg["updates"] * cfg["draws_per_group"]
                or train["init_sha256"] != cfg["initial_adapter_sha256"]
                or sha256_file(Path(train["adapter"])) != train["adapter_sha256"]
                or train["plan_sha256"] != sha256_file(d / "train-plan.json")
                or train["draws_sha256"] != sha256_file(d / "train-draws.jsonl")
                or train_plan["cfg_sha256"] != sha256_file(args.recipe)
            ):
                raise ValueError("invalid training receipt")
            active = {
                key: hashes[key]
                for key in (["baseline"] if arm == "baseline" else ["baseline", "expanded"])
            }
            if active != train_plan["input_manifests"]:
                raise ValueError("training dataset identity changed")
            domain_stats = defaultdict(
                lambda: dict(groups=0, draws=0, positive=0, mixed=0, prompt_tokens=0)
            )
            draws = [
                json.loads(line) for line in (d / "train-draws.jsonl").read_text().splitlines()
            ]
            if [
                dict((k, e[k]) for k in ("stratum", "task_id", "group_id")) for e in draws
            ] != train_plan["rows"]:
                raise ValueError("training transcript differs from predeclared sample order")
            for draw in draws:
                stats = domain_stats[draw["stratum"]]
                labels = draw["scores"]
                if (
                    [draw["reward_table"][i] for i in draw["action_indices"]] != labels
                    or len(labels) != cfg["draws_per_group"]
                    or draw["max_native_head_error"] > 1e-4
                ):
                    raise ValueError("training verifier or native replay disagreement")
                stats["draws"] += len(labels)
                stats["groups"] += 1
                stats["positive"] += sum(s > 0 for s in labels)
                stats["mixed"] += int(len(set(labels)) > 1)
                stats["prompt_tokens"] += draw["prompt_tokens"]
            outcomes[d.name] = {**train, "by_stratum": dict(domain_stats)}
            covered = set()
            receipts = sorted(d.glob("eval-??.json"))
            for file in receipts:
                evidence = json.loads(file.read_text())
                transcript = file.with_suffix(".jsonl")
                if (
                    evidence["train_sha256"] != sha256_file(d / "train.json")
                    or evidence["manifests"] != hashes
                    or evidence["transcript_sha256"] != sha256_file(transcript)
                    or evidence["shards"] != len(receipts)
                ):
                    raise ValueError("invalid inference evidence")
                for line in transcript.read_text().splitlines():
                    pred = json.loads(line)
                    i = pred["panel_index"]
                    key, row = panel[i]
                    identity = describe(key, row)
                    if i in covered or any(pred[k] != v for k, v in identity.items()):
                        raise ValueError("panel mismatch")
                    covered.add(i)
                    ids = pred["sampled_ids"]
                    if (
                        not ids
                        or len(ids) > cfg["max_eval_tokens"]
                        or pred["ended"] != (ids[-1] in (200006, 200010))
                        or (not pred["ended"] and len(ids) != cfg["max_eval_tokens"])
                    ):
                        raise ValueError("unverified termination")
                    decoded = (
                        tokenizer.decode(ids[:-1], skip_special_tokens=False)
                        if pred["ended"] and specials.isdisjoint(ids[:-1])
                        else ""
                    )
                    if decoded != pred["content"] or not {200006, 200010}.isdisjoint(ids[:-1]):
                        raise ValueError("raw native completion tokens disagree with content")
                    if not pred["ended"]:
                        reward = dict(score=0.0, success=False, status="truncated")
                    elif key == "formal":
                        memo = (task_id(row), pred["content"])
                        if memo not in proofs:
                            proofs[memo] = inkling_formal.full_score(
                                row, pred["content"], lean=args.lean, lean_path=args.lean_path
                            )
                        reward = proofs[memo]
                        if reward["status"] not in {
                            "proved",
                            "invalid_action",
                            "open_goals",
                            "rejected",
                            "forbidden_dependency",
                        }:
                            raise ValueError(
                                f"formal infrastructure or unknown status {reward['status']}: {task_id(row)}"
                            )
                    else:
                        reward = compute_score(
                            row["data_source"],
                            pred["content"],
                            row["reward_model"]["ground_truth"],
                            {"finish_reason": "stop"},
                        )
                    scores.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            **identity,
                            content=pred["content"],
                            ended=pred["ended"],
                            generated_tokens=len(ids),
                            score=float(reward["score"]),
                            success=bool(reward["success"]),
                            status=reward.get("status", "scored"),
                        )
                    )
            if len(covered) != len(panel):
                raise ValueError("missing full-response evaluations")
    atomic_write_json(
        root / "formal-verification.json",
        dict(
            lean_version=subprocess.check_output([str(args.lean), "--version"], text=True).strip(),
            lean_binary_sha256=sha256_file(args.lean.resolve()),
            lean_path=args.lean_path,
            verifier_sha256=sha256_file(lean_reward.__file__),
            scorer_sha256=sha256_file(inkling_formal.__file__),
            decisions=[
                dict(task_id=key[0], content=key[1], verdict=verdict)
                for key, verdict in proofs.items()
            ],
        ),
    )
    atomic_write_json(root / "full-evaluation-scores.json", scores)
    report = compare(scores, cfg)
    report.update(
        training=outcomes,
        previous_selection_and_confirmation_overlap=old_overlap,
        formal_verification_sha256=sha256_file(root / "formal-verification.json"),
        manifest_sha256=hashes,
        scored_sha256=sha256_file(root / "full-evaluation-scores.json"),
        recipe_sha256=sha256_file(args.recipe),
        panel=[describe(k, r) for k, r in panel],
    )
    atomic_write_json(root / "matched-comparison.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "decision",
                    "fresh_macro_mean_delta",
                    "paired_group_bootstrap_95",
                    "criteria",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
