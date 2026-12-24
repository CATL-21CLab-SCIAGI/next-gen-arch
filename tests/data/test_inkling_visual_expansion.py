import json
from collections import Counter, defaultdict

from archlab.data.inkling_decisions import decision_view
from archlab.data.inkling_navigation import PROMPT, compute_score, distances
from archlab.data.inkling_visual_expansion import WORK_ARGS, _keys, navigation, workplace


def test_navigation_blocks_older_layouts_and_keeps_open_route_holdouts_disjoint():
    _, prior = next(navigation(set(), 1, 0))
    excluded = prior["extra_info"]["group_id"]
    rows = list(navigation({excluded}, train_groups=8, validation_groups=16))
    keys = {"train": set(), "validation": set()}
    boards = defaultdict(list)
    positions = []
    for split, row in rows:
        assert row["extra_info"]["group_id"] != excluded
        keys[split].update(_keys(row))
        truth = row["reward_model"]["ground_truth"]
        state = json.loads(truth)
        distance = distances(state["board"], tuple(state["goal"]))[tuple(state["start"])]
        boards[split, row["extra_info"]["group_id"]].append(distance)
        text = row["prompt"][0]["content"]
        if split == "validation":
            assert text == PROMPT
        if "\nCandidate routes: " in text:
            choices = text.split("\nCandidate routes: ")[1].split(".")[0].split(", ")
            assert len(set(choices)) == 4
            assert {len(choice) for choice in choices} == {distance}
            scores = [compute_score("inkling_navigation", p, truth) for p in choices]
            assert [i for i, s in enumerate(scores) if s["success"]] == [
                i for i, s in enumerate(scores) if s["score"] == 1
            ]
            assert sum(s["success"] for s in scores) == 1
            public, labels, rewards = decision_view(row)
            assert labels == tuple("ABCD")
            assert rewards == tuple(float(outcome["success"]) for outcome in scores)
            for label, route in zip(labels, choices, strict=True):
                assert f"{label}. {route}" in public["prompt"][0]["content"]
            positions.append(next(i for i, s in enumerate(scores) if s["success"]))
    assert keys["train"].isdisjoint(keys["validation"])
    assert Counter(positions) == {0: 4, 1: 4, 2: 4, 3: 4}
    for (split, _), lengths in boards.items():
        if split == "train":
            a, b, c, d = sorted(lengths)
            assert a == 1 and b == 2 and 3 <= c <= 4 and 5 <= d <= 8
        else:
            assert len(lengths) == 1


def test_workplace_visual_variants_change_the_actual_addressee_across_all_seven_operations():
    rows = list(workplace(14, 7))
    assert rows == list(workplace(14, 7))
    keys = {"train": set(), "validation": set()}
    cases = defaultdict(list)
    for split, row in rows:
        keys[split].update(_keys(row))
        raw = row["reward_model"]["ground_truth"]
        truth = json.loads(raw)
        public, labels, rewards = decision_view(row)
        assert labels == tuple("ABCD") and sum(rewards) == 1
        assert public["images"] is row["images"]
        assert "example.test" not in public["prompt"][0]["content"]
        assert "example.test" not in row["prompt"][0]["content"]
        assert set(truth["arguments"]) == set(WORK_ARGS[truth["name"]])
        assert compute_score("inkling_workplace", raw, raw)["success"] == 1
        assert (
            compute_score("inkling_workplace", raw, raw, {"finish_reason": "length"})["score"] == 0
        )
        wrong = json.loads(raw)
        wrong["arguments"][WORK_ARGS[truth["name"]][0]] = "wrong@example.test"
        assert not compute_score("inkling_workplace", json.dumps(wrong), raw)["success"]
        cases[split, row["extra_info"]["group_id"]].append(
            (truth["name"], row["prompt"][0]["content"], rewards)
        )
    assert keys["train"].isdisjoint(keys["validation"])
    assert {k for cases_ in cases.values() for k, _, _ in cases_} == set(WORK_ARGS)
    for (split, _), variants in cases.items():
        assert len({prompt for _, prompt, _ in variants}) == 1
        assert (
            len({scores for _, _, scores in variants})
            == len(variants)
            == (3 if split == "train" else 1)
        )
