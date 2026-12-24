"""Sample complete visual navigation trajectories with the public legal-unvisited tool."""

import json

import torch
from torch.nn.utils.rnn import pad_sequence

from archlab.data.inkling_navigation import MOVES, compute_score, neighbors
from archlab.evaluation.inkling_navigation_agent import read_board


def masked_log_probs(logits, choices, epsilon):
    """Renormalize the four model logits over the tool's current available actions."""
    if not 0 < epsilon < 1 or not choices:
        raise ValueError("expected positive exploration and at least one legal unvisited direction")
    scores = logits[list(choices)].float()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite move logits")
    return ((1 - epsilon) * scores.softmax(dim=-1) + epsilon / len(choices)).log()


def sample_group(picture, positions, logits, tape, *, epsilon, greedy=False):
    """Use rendered state and visited history only. Score the submitted route after termination."""
    board, start, goal = read_board(picture)
    truth = json.dumps(dict(board=board, start=start, goal=goal))
    index = {tuple(p): i for i, p in enumerate(positions)}
    if logits.shape != (len(index), len(MOVES)) or tape.ndim != 2 or not 1 <= tape.size(1) <= 32:
        raise ValueError("state logits and rollout uniforms differ from the public episode")
    if not torch.isfinite(tape).all() or not ((tape >= 0) & (tape < 1)).all():
        raise ValueError("rollout uniforms must lie in [0, 1)")
    episodes = []
    # The availability mask depends on the path. Reuse logits only for identical observations.
    for uniforms in tape:
        visited = {start}
        position = start
        route = ""
        steps = []
        status = "move_limit"
        for uniform in uniforms:
            adjacent = dict(neighbors(board, position))
            choices = tuple(
                i for i, m in enumerate(MOVES) if m in adjacent and adjacent[m] not in visited
            )
            if not choices:
                status = "dead_end"
                break
            state = index[position]
            logp = masked_log_probs(logits[state].detach(), choices, epsilon)
            if greedy:
                k = int(logp.argmax())
            else:
                cdf = logp.double().exp().cumsum(0)
                cdf[-1] = 1.0
                k = int(torch.searchsorted(cdf, uniform.double(), right=True))
            steps.append((state, choices, k, float(logp[k])))
            move = tuple(MOVES)[choices[k]]
            route += move
            position = adjacent[move]
            if position == goal:
                status = "reached_goal"
                break
            visited.add(position)
        if not steps:
            raise ValueError("generated task had no initial legal move")
        verdict = compute_score("inkling_navigation", route, truth)
        if bool(verdict["goal_reached"]) != (status == "reached_goal"):
            raise ValueError("public tool and route verifier disagree on terminal state")
        episodes.append(
            dict(
                route=route,
                status=status,
                success=int(verdict["success"]),
                reward=float(verdict["score"]),
                steps=steps,
            )
        )
    return episodes


def masked_grpo_loss(logits, episodes, *, epsilon, replay_tolerance=1e-5):
    """Replay actual dispatches and use upstream per-trajectory, active-token GRPO."""
    from archlab.training.inkling_rl import clipped_group_loss

    new = []
    old = []
    for ep in episodes:
        new.append(
            torch.stack(
                [
                    masked_log_probs(logits[s], choices, epsilon)[k]
                    for s, choices, k, _ in ep["steps"]
                ]
            )
        )
        old.append(logits.new_tensor([value for _, _, _, value in ep["steps"]]))
    logp = pad_sequence(new, batch_first=True)
    stored = pad_sequence(old, batch_first=True)
    mask = (
        torch.arange(logp.size(1), device=logp.device)[None, :]
        < logp.new_tensor([len(x) for x in old])[:, None]
    )
    return clipped_group_loss(
        logp,
        stored,
        mask,
        [e["success"] for e in episodes],
        {"max_replay_logprob_error": replay_tolerance},
    )
