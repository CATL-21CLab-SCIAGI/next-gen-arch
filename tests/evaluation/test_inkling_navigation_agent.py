import json

import pytest

from archlab.data.inkling_navigation import compute_score
from archlab.data.inkling_visual_actions import board_image
from archlab.evaluation.inkling_navigation_agent import native_rollout, read_board, rollout


def test_masked_policy_uses_visible_walls_and_its_own_choice_among_open_neighbors():
    board, start, goal = ["#..", "..."], (1, 0), (0, 2)
    picture = board_image(board, start, goal)
    assert read_board(picture) == (board, start, goal)
    seen = []

    def policy(frame):
        seen.append(read_board(frame)[1])
        return [9, 1, 0, 4]

    assert rollout(picture, policy, mode="greedy")["status"] == "collision"
    seen.clear()
    result = rollout(picture, policy, mode="legal_unvisited")
    assert seen == [(1, 0), (1, 1), (0, 1)]
    assert result["route"] == "RUR"
    assert result["steps"][1]["choices"] == ["U", "R"]
    truth = json.dumps(dict(board=board, start=start, goal=goal))
    assert compute_score("inkling_navigation", result["route"], truth)["success"] == 1


def test_terminal_states_and_budget_are_independent_of_the_goal_distance():
    picture = board_image(["....", "##.."], (0, 2), (1, 3))

    def logits(_):
        return [0, 0, 4, 1]

    assert rollout(picture, logits, mode="legal_unvisited")["status"] == "dead_end"
    partial = rollout(picture, logits, mode="legal_unvisited", max_moves=1)
    assert partial["status"] == "move_limit" and partial["route"] == "L"
    with pytest.raises(ValueError, match="four finite"):
        rollout(picture, lambda _: [float("nan")] * 4, mode="greedy")


def test_native_tool_prefills_a_new_public_observation_per_move(monkeypatch):
    import torch

    from archlab.data.inkling_decisions import MOVE_PROMPT
    from archlab.training import inkling_rl

    observed = []

    def prompt(processor, row, config, device):
        assert row.keys() == {"prompt", "images"}
        assert row["prompt"] == [{"role": "user", "content": MOVE_PROMPT}]
        position = read_board(row["images"][0]["bytes"])[1]
        observed.append(position)
        return position

    def prefill(model, head, processor, position, labels):
        assert labels == tuple("UDLR")
        logits = [0, 5, 0, 0] if position == (0, 0) else [0, 0, 0, 5]
        return torch.tensor(logits), None, None, None

    monkeypatch.setattr(inkling_rl, "visual_prompt", prompt)
    monkeypatch.setattr(inkling_rl, "visual_label_prefill", prefill)
    picture = board_image(["..", ".."], (0, 0), (1, 1))
    result = native_rollout(picture, None, None, None, {}, "cpu", mode="greedy")
    assert result["route"] == "DR" and result["status"] == "reached_goal"
    assert observed == [(0, 0), (1, 0)]


def test_single_response_receives_only_original_image_and_public_prompt(monkeypatch):
    from archlab.data.inkling_navigation import PROMPT
    from archlab.training import inkling_rl

    inputs = object()
    image = board_image(["..", ".."], (0, 0), (1, 1))
    config = {"max_new_tokens": 512}

    def prepare(_processor, row, cfg, device):
        assert row == {
            "prompt": [{"role": "user", "content": PROMPT}],
            "images": [{"bytes": image}],
        }
        assert cfg == config
        return inputs

    def generate(_model, _head, _processor, x, cfg):
        assert x is inputs and cfg == config
        return [10, 11], True, "RD"

    monkeypatch.setattr(inkling_rl, "visual_prompt", prepare)
    monkeypatch.setattr(inkling_rl, "generate_final_text", generate)
    out = native_rollout(image, None, None, None, config, "cpu", mode="single_response")
    assert out == dict(route="RD", status="submitted", calls=1, tokens=2)
