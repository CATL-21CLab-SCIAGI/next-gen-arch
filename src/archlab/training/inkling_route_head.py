"""Fit Inkling Mini's rank-eight navigation head to complete native route-token prefixes."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from archlab.artifacts import sha256_file
from archlab.training.inkling_rl import OutputAdapter


def fit_route_head(features, token_ids, vocab_size, *, ridge, margin, band):
    """Fit verified next-token scores while retaining the released logits outside route tokens."""
    hidden = features["hidden"].cpu().double()
    base = features["base_logits"].cpu().double()
    other = features["other_max"].cpu().double()
    valid = features["valid"].cpu()
    if (
        hidden.ndim != 2
        or other.shape != (len(hidden),)
        or base.shape != (len(hidden), len(token_ids))
    ):
        raise ValueError("expected one native hidden state and logit row per verified prefix")
    if valid.dtype != torch.bool or valid.shape != base.shape or not valid.any(-1).all():
        raise ValueError("every prefix needs at least one verified next token")
    rank = 8
    if (
        min(base.shape) < rank
        or len(set(token_ids)) != len(token_ids)
        or not all(0 <= i < vocab_size for i in token_ids)
    ):
        raise ValueError("route vocabulary must support a rank-eight native adapter")
    if not all(0 < x < float("inf") for x in (ridge, margin, band)):
        raise ValueError("expected positive finite regularization and logit margins")
    if not all(t.isfinite().all() for t in (hidden, base, other)):
        raise ValueError("expected finite native observations")

    highest = torch.maximum(other[:, None], base.amax(dim=1, keepdim=True))
    residual = torch.where(valid, highest + margin - base, (highest - band - base).clamp(max=0))
    gram = hidden @ hidden.T
    gram.diagonal().add_(ridge * gram.diagonal().mean().item())
    weights = torch.linalg.solve(gram, residual).T @ hidden
    # Retain the eight output directions carrying the most fitted logit energy.
    _, _, components = torch.linalg.svd(hidden @ weights.T, full_matrices=False)
    projection = components[:rank]
    head = OutputAdapter(hidden.size(1), vocab_size, rank)
    with torch.no_grad():
        head.down.weight.copy_(projection @ weights)
        head.up.weight.zero_()
        head.up.weight[list(token_ids)] = projection.T.float()
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text())
    f = args.manifest.parent / m["filename"]
    if sha256_file(f) != m["sha256"]:
        raise ValueError("native training observations differ from the manifest")
    head = fit_route_head(load_file(f), m["token_ids"], m["vocab_size"], **m["hyperparameters"])
    if args.output.exists():
        raise FileExistsError(args.output)
    save_file(head.state_dict(), args.output)
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
