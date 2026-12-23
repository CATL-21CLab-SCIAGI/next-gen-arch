"""Low-rank output updates from observed complete responses of a frozen native model."""

import math
from collections.abc import Callable

import torch


def sequence_gradient(raw, hidden, tokens, temperature, softcap, weights=None):
    """Gradient of the full submitted sequence log probability w.r.t. an additive output weight."""
    logits = raw.float()
    capped = (logits / softcap).tanh()
    policy = (capped * (softcap / temperature)).softmax(-1)
    residual = -policy
    residual.scatter_add_(1, tokens[:, None], torch.ones_like(tokens[:, None], dtype=logits.dtype))
    residual.mul_((1.0 - capped.square()) / temperature)
    if weights is not None:
        residual.mul_(weights[:, None])
    return residual.T @ hidden.float()


def rank_factors(gradient, rank, seed):
    """Return the rank-limited ascent direction factored as output and input matrices."""
    q = min(rank + 8, min(gradient.shape))
    devices = [gradient.device] if gradient.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        left, singular, right = torch.svd_lowrank(gradient, q=q, niter=3)
    if not singular[0].isfinite() or singular[0] <= 0:
        raise ValueError("empty output-gradient direction")
    up = (left[:, :rank] * (singular[:rank] / singular[0])).contiguous()
    down = right[:, :rank].T.contiguous()
    return up, down


def conditional_statistics(raw, delta, temperature, softcap):
    """Return row-wise true KL, reference/new entropy and the candidate log distribution."""
    reference = ((raw.float() / softcap).tanh() * (softcap / temperature)).log_softmax(-1)
    candidate = (((raw.float() + delta) / softcap).tanh() * (softcap / temperature)).log_softmax(-1)
    p = reference.exp()
    kl = ((reference - candidate) * p).sum(-1)
    return kl, -(p * reference).sum(-1), -(candidate.exp() * candidate).sum(-1), candidate


def fisher_moment(raw, delta, temperature, softcap):
    """Accumulate the local expected conditional variance across visited prefixes."""
    capped = (raw.float() / softcap).tanh()
    p = (capped * (softcap / temperature)).softmax(-1)
    tangent = (1 - capped.square()) * delta.float() / temperature
    variance = (p * tangent.square()).sum(-1) - (p * tangent).sum(-1).square()
    return variance.clamp_min(0).sum().item(), variance.numel()


def trust_scale(moment_sum, count, target_kl):
    mean = moment_sum / count
    if not math.isfinite(mean) or mean <= 0 or target_kl <= 0:
        raise ValueError("unmeasurable conditional Fisher variance")
    return math.sqrt(2 * target_kl / mean)


def add_rank_limited(up, down, ascent_up, ascent_down, scale):
    """Truncate the sum of two factored output matrices without forming a full vocabulary-by-hidden matrix."""
    if scale == 0:
        return up, down
    left = torch.cat((up, ascent_up * scale), dim=1)
    right = torch.cat((down.T, ascent_down.T), dim=1)
    q_left, r_left = torch.linalg.qr(left, mode="reduced")
    q_right, r_right = torch.linalg.qr(right, mode="reduced")
    u, s, v = torch.linalg.svd(r_left @ r_right.T, full_matrices=False)
    rank = up.shape[1]
    return ((q_left @ u[:, :rank]) * s[:rank]).contiguous(), (v[:rank] @ q_right.T).contiguous()


def measured_trust_scale(
    measure: Callable[[float], tuple[float, bool]],
    initial: float,
    target_kl: float,
    minimum_kl: float,
) -> float | None:
    """Select an actually accepted step using KL measured after rank compression.

    The caller evaluates training prefixes and applies all acceptance criteria, including
    entropy and the upper KL bound. Only accepted measured proposals can be returned.
    A lower target allows an entropy constraint to bind before the preferred KL.
    """
    if not (0 < minimum_kl < target_kl and math.isfinite(initial) and initial > 0):
        raise ValueError("invalid trust bracket")
    baseline, accepted = measure(0.0)
    if not math.isfinite(baseline) or abs(baseline) > 1e-6 or accepted:
        raise ValueError("zero scale must exactly preserve the reference policy")
    measured = {0.0: 0.0}
    eligible = []
    gap = target_kl - minimum_kl
    for goal, attempts in ((target_kl, 11), (minimum_kl + gap / 4, 6), (minimum_kl + gap / 16, 6)):
        for _ in range(attempts):
            # Use the first observed crossing from the unchanged policy. Compression can
            # cause a steep or nonmonotonic response. Every suggested scale is measured.
            upper = min((a for a, kl in measured.items() if kl >= goal), default=None)
            if upper is None:
                scale = 2 * max(measured) if len(measured) > 1 else initial
                if scale > initial * 8:
                    break
            else:
                lower = max(a for a, kl in measured.items() if a < upper and kl < goal)
                scale = (lower + upper) / 2
            if scale in measured:
                break
            kl, accepted = measure(scale)
            if not math.isfinite(kl) or kl < -1e-6:
                raise ValueError("nonfinite or negative full-vocabulary KL")
            measured[scale] = kl
            if accepted and kl >= minimum_kl:
                eligible.append(scale)
            if abs(kl - goal) <= 0.05 * goal:
                break
        if eligible:
            return min(eligible, key=lambda a: (abs(measured[a] - target_kl), a))
    return None
