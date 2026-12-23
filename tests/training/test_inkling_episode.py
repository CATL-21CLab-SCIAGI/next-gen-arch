from itertools import product

import numpy as np
import pytest
import torch

from archlab.training.inkling_episode import grpo_loss, navigation_tree, path_distribution


def test_terminal_tree_counts_distinct_histories_and_uses_real_shortest_route_success():
    tree = navigation_tree(["...", "..."], (0, 0), (1, 2), horizon=3)
    assert {r for r, s in zip(tree.routes, tree.success, strict=True) if s} == {"DRR", "RDR", "RRD"}
    assert "U" in tree.routes and "UU" not in tree.routes
    assert "DUR" in tree.routes and "RLR" in tree.routes
    logits = torch.zeros(len(tree.positions), 4)
    _, mass = path_distribution(tree, logits.log_softmax(-1))
    torch.testing.assert_close(mass.sum(), torch.tensor(1.0, dtype=mass.dtype))
    torch.testing.assert_close(mass[tree.success].sum(), torch.tensor(3 / 64, dtype=mass.dtype))


def test_exact_gradient_matches_exhaustive_iid_four_rollout_verl_reference():
    from omegaconf import OmegaConf

    core = pytest.importorskip("verl.trainer.ppo.core_algos")
    tree = navigation_tree(["..."], (0, 0), (0, 2), horizon=2)
    params = torch.tensor([[0.1, -0.2, 0.4, 0.7], [0.6, 0.3, -0.1, 0.5]], requires_grad=True)
    clip = OmegaConf.create(
        dict(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2, global_batch_info={})
    )
    exact, p = grpo_loss(tree, params.log_softmax(-1), clip_config=clip)
    (grad,) = torch.autograd.grad(exact, params)
    assert 0 < p < 1 and grad.abs().max() > 1e-3
    draws = torch.tensor(list(product(range(len(tree.routes)), repeat=4)))
    logs, mass = path_distribution(tree, params.log_softmax(-1))
    group_prob = mass[draws].prod(dim=1)
    batch = draws.flatten()
    old = logs[batch].detach()
    mask = tree.active[batch]
    rewards = torch.zeros_like(old)
    rewards[:, 0] = tree.success[batch].to(old.dtype)
    adv, _ = core.compute_grpo_outcome_advantage(rewards, mask, np.repeat(np.arange(len(draws)), 4))
    loss, _ = core.compute_policy_loss_vanilla(
        old,
        logs[batch],
        adv,
        mask,
        "seq-mean-token-mean",
        clip,
        rollout_is_weights=group_prob.to(old.dtype).repeat_interleave(4)[:, None] * len(draws),
    )
    (independent,) = torch.autograd.grad(loss, params)
    torch.testing.assert_close(grad, independent, atol=2e-6, rtol=2e-5)
    zero, _ = grpo_loss(tree, params.log_softmax(-1), clip_config=clip, draws=[0, 0, 0, 0])
    assert torch.autograd.grad(zero, params)[0].count_nonzero() == 0


def test_distillation_conditions_on_success_and_scores_every_native_token_including_stop():
    from archlab.training.inkling_episode import route_distillation_loss

    tree = navigation_tree(["..", ".."], [0, 0], [1, 1], horizon=2)
    logits = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 2.0, 3.0]], requires_grad=True
    )
    state_logp = logits.log_softmax(-1)
    distributions = {
        "DR": torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]], requires_grad=True),
        "RD": torch.tensor([[0.0, 2.0, 1.0], [1.0, 2.0, 3.0], [0.0, 1.0, 0.0]], requires_grad=True),
    }
    targets = {"DR": torch.tensor([1, 2]), "RD": torch.tensor([0, 1, 2])}
    value = route_distillation_loss(tree, state_logp, distributions, targets)
    p = state_logp.exp().detach()
    w_dr = p[0, 1] * p[2, 3]
    w_rd = p[0, 3] * p[1, 1]
    def ce(route):
        return torch.nn.functional.cross_entropy(distributions[route], targets[route])
    torch.testing.assert_close(value, (w_dr * ce("DR") + w_rd * ce("RD")) / (w_dr + w_rd))
    value.backward()
    assert logits.grad is None
    assert all(tensor.grad[-1].abs().sum() > 0 for tensor in distributions.values())
    with pytest.raises(ValueError, match="every successful"):
        route_distillation_loss(tree, state_logp, {"DR": distributions["DR"]}, targets)
