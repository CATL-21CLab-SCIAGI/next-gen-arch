import pytest
import torch

from archlab.data.inkling_visual_actions import board_image
from archlab.training.inkling_masked_episode import masked_grpo_loss, sample_group


def test_real_masked_routes_and_categorical_gradient():
    pytest.importorskip("verl.trainer.ppo.core_algos")
    board = ["...", "..."]
    start, goal = (0, 0), (0, 2)
    pos = [(r, c) for r in range(2) for c in range(3) if (r, c) != goal]
    scores = torch.zeros(len(pos), 4, requires_grad=True)
    # One path visits the longer lower corridor; the other follows the two upper edges.
    tape = torch.tensor(
        [[0.01, 0.01, 0.99, 0.99, 0.99], [0.99, 0.99, 0.99, 0.99, 0.99]], dtype=torch.float64
    )
    eps = sample_group(board_image(board, start, goal), pos, scores, tape, epsilon=0.1)
    assert [e["success"] for e in eps] == [0, 1]
    assert eps[1]["route"] == "RR" and eps[1]["status"] == "reached_goal"
    assert all(len(set(s for s, *_ in e["steps"])) == len(e["steps"]) for e in eps)
    loss, err = masked_grpo_loss(scores, eps, epsilon=0.1)
    (grad,) = torch.autograd.grad(loss, scores)
    assert err == 0 and grad[pos.index(start), 3] < 0 and grad[pos.index(start), 1] > 0
    assert grad[pos.index(start), 0] == grad[pos.index(start), 2] == 0


def test_identical_sampled_outcomes_have_zero_gradient():
    pytest.importorskip("verl.trainer.ppo.core_algos")
    grid = ["...", "..."]
    start = (0, 0)
    goal = (1, 2)
    pos = [(r, c) for r in range(2) for c in range(3) if (r, c) != goal]
    scores = torch.zeros(len(pos), 4, requires_grad=True)
    ep = sample_group(
        board_image(grid, start, goal), pos, scores, torch.ones(4, 4) * 0.1, epsilon=0.2
    )
    value, _ = masked_grpo_loss(scores, ep, epsilon=0.2)
    assert torch.autograd.grad(value, scores)[0].count_nonzero() == 0
