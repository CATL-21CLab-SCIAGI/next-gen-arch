import json
from copy import deepcopy

import pytest

from archlab.data.inkling_decisions import decision_view
from archlab.data.inkling_navigation import PROMPT
from archlab.data.inkling_visual_actions import WORK_INSTRUCTION, board_image, directory_image, png


def row(family, picture, prompt, truth):
    return {
        "data_source": family,
        "prompt": [{"role": "user", "content": prompt}],
        "images": [{"bytes": picture}],
        "reward_model": {"ground_truth": json.dumps(truth)},
        "extra_info": {"group_id": "source-group", "task_id": "sample", "private": "hidden"},
    }


def test_step_commits_one_move_and_accepts_each_shortest_first_step():
    board = ["...", ".#.", "..."]
    start = (0, 0)
    public_prompts = []
    for goal, rewards in [((2, 2), (0, 1, 0, 1)), ((0, 2), (0, 0, 0, 1))]:
        original = row(
            "inkling_navigation",
            board_image(board, start, goal),
            PROMPT,
            {"board": board, "start": start, "goal": goal},
        )
        public, labels, actual = decision_view(original)
        assert labels == ("U", "D", "L", "R")
        assert actual == rewards
        assert public["images"] is original["images"]
        assert public["extra_info"] == {"group_id": "source-group", "task_id": "sample"}
        assert set(public) == {"data_source", "images", "prompt", "extra_info"}
        public_prompts.append(public["prompt"])
    assert public_prompts[0] == public_prompts[1]


def workplace(order, mailbox):
    entries = [
        ("Alice", "staff211@example.test"),
        ("Bob", "staff129@example.test"),
        ("Cara", "staff715@example.test"),
        ("Daniel", "staff557@example.test"),
    ]
    return row(
        "inkling_workplace",
        png(directory_image([entries[i] for i in order])),
        WORK_INSTRUCTION + "Ask Cara for the latest draft.",
        {
            "name": "email_send_email",
            "arguments": {"recipient": mailbox, "subject": "private subject", "body": "draft"},
        },
    )


def test_routing_action_changes_with_directory_and_retains_only_the_public_request():
    public_prompts = []
    for order in [(0, 1, 2, 3), (2, 1, 0, 3)]:
        source = workplace(order, "staff715@example.test")
        # The full-episode input and its split/provenance remain available for evaluation.
        original = deepcopy(source)
        public, labels, rewards = decision_view(source)
        assert labels == tuple("ABCD")
        assert sum(rewards) == 1 and rewards[order.index(2)] == 1
        assert source == original
        assert public["images"] is source["images"]
        prompt = public["prompt"][0]["content"]
        assert prompt.endswith("Ask Cara for the latest draft.")
        assert all(s not in prompt for s in ("example.test", "email_send_email", "private subject"))
        public_prompts.append(prompt)
    assert public_prompts[0] == public_prompts[1]


@pytest.mark.parametrize(
    ("order", "mailbox", "matches"),
    [
        ((0, 1, 2, 3), "staff000@example.test", 0),
        ((2, 1, 2, 3), "staff715@example.test", 2),
    ],
)
def test_routing_fails_closed_for_a_missing_or_ambiguous_rendered_mailbox(order, mailbox, matches):
    with pytest.raises(ValueError, match=f"one matching mailbox row, found {matches}"):
        decision_view(workplace(order, mailbox))
