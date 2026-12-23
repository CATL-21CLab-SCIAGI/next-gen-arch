"""An opt-in binary policy over submitting a native draft or reviewing it once."""

import torch
import torch.nn.functional as F


def fit_review_features(draft_hidden, token_count, mean_token_logp, components=8):
    """Fit an unsupervised projector using only frozen public draft features."""
    hidden = F.normalize(draft_hidden.float(), dim=-1)
    center = hidden.mean(dim=0)
    _, singular, basis = torch.linalg.svd(hidden - center, full_matrices=False)
    n = min(components, len(basis))
    scalars = torch.stack((token_count.float().log1p(), mean_token_logp.float()), -1)
    return {
        "feature_mean": center,
        "projection": basis[:n].contiguous(),
        "whitening": ((len(hidden) - 1) ** 0.5 / singular[:n].clamp_min(1e-4)).contiguous(),
        "scalar_mean": scalars.mean(0),
        "scalar_scale": scalars.std(0).clamp_min(1e-4),
        "weight": hidden.new_zeros(n + 2),
        "bias": hidden.new_zeros(1),
    }


def review_features(router, draft_hidden, token_count, mean_token_logp):
    """Encode native final draft hidden state, token count and mean generated log probability."""
    dev = router["feature_mean"].device
    hidden = F.normalize(torch.as_tensor(draft_hidden, device=dev).float(), dim=-1)
    count = torch.as_tensor(token_count, dtype=torch.float32, device=dev)
    confidence = torch.as_tensor(mean_token_logp, dtype=torch.float32, device=dev)
    if (
        not torch.isfinite(hidden).all()
        or not torch.isfinite(confidence).all()
        or not (count > 0).all()
    ):
        raise ValueError("invalid native draft features")
    pc = ((hidden - router["feature_mean"]) @ router["projection"].T) * router["whitening"]
    scalars = torch.stack((count.log1p(), confidence), -1)
    scalars = (scalars - router["scalar_mean"]) / router["scalar_scale"]
    return torch.cat((pc, scalars), -1).clamp(-3, 3)


def review_probability(router, draft_hidden, token_count, mean_token_logp):
    """Probability of one native review under the saved policy and its exploration floor."""
    x = review_features(router, draft_hidden, token_count, mean_token_logp)
    logits = x @ router["weight"] + router["bias"].squeeze(0)
    return 0.05 + 0.90 * logits.sigmoid()
