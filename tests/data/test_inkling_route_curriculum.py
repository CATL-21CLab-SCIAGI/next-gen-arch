import pytest

from archlab.data.inkling_navigation import PROMPT
from archlab.data.inkling_route_curriculum import checked_row
from archlab.data.inkling_visual_actions import board_group, board_image, digest, encode


def test_public_curriculum_row_has_only_source_image_and_instruction():
    board, start, goal = ["...", "..."], (0, 0), (1, 1)
    truth = dict(board=board, start=start, goal=goal)
    image = board_image(board, start, goal)
    case = dict(
        truth,
        distance=2,
        group_id=board_group(board),
        image_sha256=digest(image),
        truth_sha256=digest(encode(truth).encode()),
        prompt_sha256=digest(PROMPT.encode()),
        task_id="unit",
        source="v2-generator",
        canonical_success_lower_bound=0.5,
    )
    row = checked_row(case, 0)
    assert row["prompt"] == [{"role": "user", "content": PROMPT}]
    assert row["images"] == [{"bytes": image}]
    assert set(row["extra_info"]) == {"task_id", "group_id", "source_id", "index"}
    with pytest.raises(ValueError, match="source identity"):
        checked_row(dict(case, group_id="another-group"), 0)


def test_verl_route_reward_keeps_partial_credit_out_of_the_objective():
    from archlab.data.inkling_route_curriculum import shortest_route_reward

    truth = encode(dict(board=["...", "..."], start=(0, 0), goal=(0, 2)))
    assert shortest_route_reward("inkling_navigation", "RR", truth)["score"] == 1.0
    for route, progress in [("R", 0.125), ("DRRU", 0.75)]:
        result = shortest_route_reward("inkling_navigation", route, truth)
        assert result["score"] == 0.0 and result["progress_score"] == progress
    assert (
        shortest_route_reward("inkling_navigation", "RR", truth, {"finish_reason": "length"})[
            "score"
        ]
        == 0
    )
