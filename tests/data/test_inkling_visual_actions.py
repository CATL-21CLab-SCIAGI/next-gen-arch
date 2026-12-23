import io
import json

import pytest
from PIL import Image

from archlab.data.inkling_navigation import compute_score
from archlab.data.inkling_visual_actions import board_group, board_image

GRID = {"board": ["...", ".#.", "..."], "start": [0, 0], "goal": [2, 2]}


@pytest.mark.parametrize(
    ("plan", "score", "success"),
    [
        ("DDRR", 1.0, 1),
        ("RRDD", 1.0, 1),
        ("d", 0.0625, 0),
        ("DUDDRR", 0.75, 0),
        ("DUDU", 0.0, 0),
        ("DR", 0.0, 0),
        ("U", 0.0, 0),
        ("DDRRU", 0.0, 0),
        ("reason: DDRR", 0.0, 0),
        ("DR" * 20, 0.0, 0),
    ],
)
def test_replay_accepts_shortest_alternatives_and_requires_legal_terminal_state(
    plan, score, success
):
    metrics = compute_score("inkling_navigation", plan, json.dumps(GRID))
    assert metrics["score"] == score
    assert metrics["success"] == success


def test_board_image_is_oriented_like_the_reward_and_rotations_share_a_split():
    board = [".#.", "..."]
    picture = Image.open(io.BytesIO(board_image(board, (1, 0), (0, 2))))
    assert picture.size == (96, 64)
    assert [picture.getpixel(p) for p in [(16, 48), (80, 16), (48, 16), (16, 16)]] == [
        (0, 131, 84),
        (240, 125, 19),
        (48, 55, 65),
        (255, 255, 255),
    ]
    assert board_group(board) == board_group(["..", ".#", ".."])


def test_tool_call_validates_arguments_and_completion():
    args = {"recipient": "staff123@example.test", "body": "OK", "subject": "Update"}
    name = "email_send_email"
    truth = json.dumps({"name": name, "arguments": args})
    assert compute_score("inkling_workplace", truth, truth)["success"] == 1
    assert (
        compute_score("inkling_workplace", truth, truth, {"finish_reason": "length"})["score"] == 0
    )
    swapped = json.dumps(
        {"arguments": {**args, "recipient": "staff124@example.test"}, "name": name}
    )
    assert compute_score("inkling_workplace", swapped, truth)["score"] == pytest.approx(1 / 6)
    for bogus in [
        truth + truth,
        truth.replace('"name":', '"name":"spoof","name":'),
        truth.replace("email_send_email", "other"),
        "[]",
        "42",
        "",
    ]:
        assert compute_score("inkling_workplace", bogus, truth)["score"] == 0
