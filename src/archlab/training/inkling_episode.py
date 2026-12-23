"""Exact four-rollout GRPO expectation for short, deterministic visual navigation tasks."""

import json
from dataclasses import dataclass
from math import comb

import numpy as np
import torch

from archlab.data.inkling_navigation import MOVES, compute_score, neighbors


@dataclass(frozen=True)
class NavigationTree:
    """A leaf is an executed trajectory ending on collision, arrival or the horizon."""

    positions: tuple
    routes: tuple[str, ...]
    state_index: torch.Tensor
    action_index: torch.Tensor
    active: torch.Tensor
    success: torch.Tensor


def navigation_tree(board, start, goal, *, horizon=3, device=None):
    start, goal = tuple(start), tuple(goal)
    if not isinstance(horizon, int) or not 1 <= horizon <= 4 or start == goal:
        raise ValueError("short-route enumeration requires different endpoints and 1–4 moves")
    truth = json.dumps({"board": board, "start": start, "goal": goal})
    paths = []

    def visit(position, prefix):
        legal = dict(neighbors(board, position))
        for action_num, action in enumerate(MOVES):
            path = [*prefix, (position, action_num)]
            dest = legal.get(action)
            if dest is None or dest == goal or len(path) == horizon:
                route = "".join(tuple(MOVES)[a] for _, a in path)
                result = compute_score("inkling_navigation", route, truth)
                paths.append((path, route, bool(result["success"])))
            else:
                visit(dest, path)

    visit(start, [])
    positions = tuple(sorted({pos for path, _, _ in paths for pos, _ in path}))
    indices = {pos: k for k, pos in enumerate(positions)}
    states = torch.zeros((len(paths), horizon), device=device, dtype=torch.long)
    actions = torch.zeros_like(states)
    active = torch.zeros_like(states, dtype=torch.bool)
    for i, (path, _, _) in enumerate(paths):
        for j, (pos, a) in enumerate(path):
            states[i, j], actions[i, j], active[i, j] = indices[pos], a, True
    return NavigationTree(
        positions,
        tuple(route for _, route, _ in paths),
        states,
        actions,
        active,
        torch.tensor([s for _, _, s in paths], dtype=torch.bool, device=device),
    )


def conditional_advantages(p, group_size=4, epsilon=1e-6):
    """Expected pinned verl standardized advantage given the outcome of one iid path.

    Given that outcome, the number of successes among its other group members is
    binomial. For each count, use the unbiased within-group deviation used by verl.
    """
    if not 2 <= group_size <= 64:
        raise ValueError("expected an iid group of 2–64 trajectories")
    p = p.detach().double()
    values = []
    for outcome in (0, 1):
        terms = []
        for k in range(group_size):
            prob = comb(group_size - 1, k) * p**k * (1 - p) ** (group_size - 1 - k)
            successes = k + outcome
            mean = successes / group_size
            std = (successes * (group_size - successes) / (group_size * (group_size - 1))) ** 0.5
            terms.append(prob * (outcome - mean) / (std + epsilon))
        values.append(torch.stack(terms).sum())
    return torch.stack(values)


def path_distribution(tree, action_logp):
    if action_logp.shape != (len(tree.positions), len(MOVES)):
        raise ValueError("expected four action log probabilities per reachable state")
    if (
        not torch.isfinite(action_logp).all()
        or torch.logsumexp(action_logp.detach().double(), dim=-1).abs().max() > 2e-6
    ):
        raise ValueError("every reachable state requires a normalized, full-support policy")
    logs = action_logp[tree.state_index, tree.action_index]
    mass = torch.where(tree.active, logs.detach().double(), 0).sum(-1).exp()
    if not torch.isfinite(mass).all() or abs(mass.sum().item() - 1) > 2e-6:
        raise ValueError("terminal trajectories do not partition the policy distribution")
    return logs, mass


def grpo_loss(tree, action_logp, *, clip_config, draws=None, group_size=4):
    """Average the upstream PPO loss over the policy or replay one iid draw group.

    The exact loss integrates the *same* iid within-board GRPO estimator as the
    sampled loss. Every leaf contributes its behavior probability, every active
    action uses the full-route advantage, and each path retains verl's active
    length normalization. Behavior masses and group baselines are stop-gradient.
    """
    from verl.trainer.ppo.core_algos import (
        compute_grpo_outcome_advantage,
        compute_policy_loss_vanilla,
    )

    logs, mass = path_distribution(tree, action_logp)
    success_probability = mass[tree.success].sum()
    if draws is None:
        expected = conditional_advantages(success_probability, group_size)
        advantages = expected[tree.success.long()].to(logs.dtype)[:, None] * tree.active
        weights = mass[:, None].to(logs.dtype) * len(mass)
        mask = tree.active
    else:
        if len(draws) != group_size:
            raise ValueError("draw count differs from declared GRPO group size")
        logs, mask = logs[draws], tree.active[draws]
        rewards = torch.zeros_like(logs)
        rewards[:, 0] = tree.success[draws].to(logs.dtype)
        advantages, _ = compute_grpo_outcome_advantage(
            rewards, mask, np.zeros(group_size, dtype=int)
        )
        weights = None
    loss, _ = compute_policy_loss_vanilla(
        logs.detach(),
        logs,
        advantages,
        mask,
        "seq-mean-token-mean",
        clip_config,
        rollout_is_weights=weights,
    )
    return loss, success_probability.item()


def route_distillation_loss(tree, action_logp, logits_by_route, targets_by_route):
    """Teach native open-route output from the closed-loop policy's verified successes.

    Each target includes the publisher's terminator. A trajectory contributes its
    behavior mass conditioned on exact completion. The teacher distribution is fixed
    during the update. This auxiliary loss is separate from the GRPO rollout reward.
    """
    from torch.nn.functional import cross_entropy

    _, mass = path_distribution(tree, action_logp)
    wins = tree.success.nonzero(as_tuple=True)[0].tolist()
    expected_routes = {tree.routes[i] for i in wins}
    if (
        not wins
        or set(logits_by_route) != expected_routes
        or set(targets_by_route) != expected_routes
    ):
        raise ValueError(
            "distillation requires every successful route and its native token sequence"
        )
    losses = []
    for i in wins:
        route = tree.routes[i]
        logits = logits_by_route[route]
        tokens = targets_by_route[route]
        if logits.ndim != 2 or tokens.ndim != 1 or len(tokens) != len(logits) or not len(tokens):
            raise ValueError("one target per native response-token logit vector is required")
        losses.append(cross_entropy(logits.float(), tokens, reduction="mean"))
    values = torch.stack(losses)
    weights = mass[wins] / mass[wins].sum()
    return (values * weights.to(values.dtype)).sum()
