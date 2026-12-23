import pytest
import torch

from archlab.training.inkling_workplace_ratio import (
    add_rank_limited,
    conditional_statistics,
    fisher_moment,
    measured_trust_scale,
    rank_factors,
    sequence_gradient,
    trust_scale,
)


def test_native_complete_response_direction_matches_autograd_with_softcap():
    torch.manual_seed(14)
    raw = torch.randn(7, 5)
    hidden = torch.randn(7, 3)
    tokens = torch.arange(7) % 5
    weight = torch.zeros(5, 3).requires_grad_()
    logits = ((raw + hidden @ weight.T) / 3).tanh() * (3 / 0.85)
    loss = logits.log_softmax(-1).gather(1, tokens[:, None]).sum()
    loss.backward()
    grad = sequence_gradient(raw, hidden, tokens, 0.85, 3)
    torch.testing.assert_close(grad, weight.grad)
    up, down = rank_factors(grad, 3, 42)
    direction = up @ down
    torch.testing.assert_close(direction * (grad.norm() / direction.norm()), grad)


def test_full_vocabulary_kl_and_local_fisher_scale():
    torch.manual_seed(17)
    raw = torch.randn(13, 21)
    delta = torch.randn_like(raw)
    moment, n = fisher_moment(raw, delta, 0.85, 3)
    amplitude = trust_scale(moment, n, 0.00001)
    kl, reference_h, new_h, lp = conditional_statistics(raw, amplitude * delta, 0.85, 3)
    assert kl.mean().item() == pytest.approx(0.00001, rel=0.04)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=(raw / 3).tanh() * 3 / 0.85),
        torch.distributions.Categorical(logits=lp),
    )
    torch.testing.assert_close(kl, expected, atol=1e-6, rtol=1e-4)
    assert (reference_h > 0).all() and (new_h > 0).all()


def test_projecting_factored_steps_matches_dense_best_rank_update():
    torch.manual_seed(72)
    u, d = torch.randn(20, 3), torch.randn(3, 13)
    v, e = torch.randn(20, 3), torch.randn(3, 13)
    a, b = add_rank_limited(u, d, v, e, 0.15)
    matrix = u @ d + 0.15 * v @ e
    left, singular, right = torch.linalg.svd(matrix, full_matrices=False)
    torch.testing.assert_close(
        a @ b, (left[:, :3] * singular[:3]) @ right[:3], atol=1e-5, rtol=1e-4
    )


def test_weighted_complete_response_gradient_matches_pinned_token_derivatives():
    torch.manual_seed(7)
    raw, hidden = torch.randn(11, 9), torch.randn(11, 4)
    tokens = torch.arange(11) % 9
    weights = torch.linspace(-1.1, 1.2, 11)
    w = torch.zeros(9, 4).requires_grad_()
    lp = (((raw + hidden @ w.T) / 2.5).tanh() * (2.5 / 0.85)).log_softmax(-1)
    (weights * lp.gather(1, tokens[:, None]).flatten()).sum().backward()
    torch.testing.assert_close(sequence_gradient(raw, hidden, tokens, 0.85, 2.5, weights), w.grad)


def test_zero_projected_update_preserves_warm_factors_and_prefix_logps_exactly():
    torch.manual_seed(10)
    u, d = torch.randn(23, 4), torch.randn(4, 8)
    h, base = torch.randn(9, 8), torch.randn(9, 23)
    nu, nd = add_rank_limited(u, d, -u, -d, 0.0)
    assert nu is u and nd is d
    original = ((base + h @ d.T @ u.T) / 3).tanh().log_softmax(-1)
    proposal = ((base + h @ nd.T @ nu.T) / 3).tanh().log_softmax(-1)
    assert torch.equal(original, proposal)


def test_bounded_search_handles_steep_postprojection_kl_and_an_independent_entropy_gate():
    seen = {}

    def measure(scale):
        # The coarse grid brackets the KL window, but both grid endpoints fail.
        kl = 0.00006 * (scale / 0.25) ** 11
        passes = 0.0005 <= kl <= 0.002
        assert scale not in seen
        seen[scale] = kl, passes
        return kl, passes

    chosen = measured_trust_scale(measure, initial=1.0, target_kl=0.005, minimum_kl=0.0005)
    assert chosen is not None and seen[chosen][1]
    assert 0.25 < chosen < 0.50 and len(seen) <= 24


def test_bounded_search_holds_if_no_actual_step_passes_the_full_gate():
    tested = []

    def measure(scale):
        tested.append(scale)
        return scale**2, False

    assert measured_trust_scale(measure, 1, 0.005, 0.0005) is None
    assert tested[0] == 0 and len(tested) <= 24
    with pytest.raises(ValueError, match="zero scale"):
        measured_trust_scale(lambda _: (0.1, False), 1, 0.005, 0.0005)
