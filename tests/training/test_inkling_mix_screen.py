from collections import Counter
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

if version("transformers") != "5.25.1":
    pytest.skip("requires Inkling native runtime", allow_module_level=True)

from archlab.evaluation.inkling_mix_screen import compare
from archlab.training.inkling_mix_screen import STRATA, evaluation_panel, stratify, training_plan

CFG = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "recipes/rl/inkling_mix_screen.yaml").read_text()
)


def rows(name, n):
    family = "inkling_formal" if name == "formal" else "inkling_" + name.split("_")[1]
    return [
        dict(
            data_source=family,
            extra_info=dict(task_id=f"{name}-task-{i}", group_id=f"{name}-group-{i % 16}"),
        )
        for i in range(n)
    ]


def test_shared_anchor_and_disjoint_new_rows_retain_matched_budgets():
    v1 = rows("v1_navigation", 60) + rows("v1_workplace", 60)
    new = rows("v2_navigation", 60) + rows("v2_workplace", 60) + rows("formal", 48)
    buckets = stratify(v1, v1 + new)
    p = training_plan(buckets, CFG, "baseline", 851)
    q = training_plan(buckets, CFG, "expanded", 851)
    assert len(p) == len(q) == 96
    assert all(p[i] == q[i] for i in range(96) if i % 6 < 2)
    assert Counter(k for k, _ in q) == dict(
        v1_navigation=16, v1_workplace=16, v2_navigation=16, v2_workplace=16, formal=32
    )
    assert p != training_plan(buckets, CFG, "baseline", 852)
    assert {k for k, r in evaluation_panel(buckets, CFG)} == set(STRATA)


def test_paired_gate_rejects_ties_and_any_single_stratum_regression():
    rows = []
    for seed in CFG["seeds"]:
        for domain in STRATA:
            for i in range(CFG["eval_per_stratum"]):
                for arm in ("baseline", "expanded"):
                    rows.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            stratum=domain,
                            group_id=str(i // 2),
                            task_id=str(i),
                            ended=True,
                            score=0.0,
                            success=False,
                        )
                    )
    assert compare(rows, CFG)["decision"] == "hold"
    for row in rows:
        if row["arm"] == "expanded" and row["stratum"] in STRATA[2:]:
            row.update(success=True, score=1.0)
    assert compare(rows, CFG)["decision"] == "review_for_scale"
    rows[0].update(success=True, score=1.0)
    assert compare(rows, CFG)["decision"] == "hold"
