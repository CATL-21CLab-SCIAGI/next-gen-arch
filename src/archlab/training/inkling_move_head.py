"""Fit a native Inkling Mini move head on verified single-image training observations."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from archlab.artifacts import sha256_file
from archlab.training.inkling_rl import OutputAdapter


def fit_move_head(hidden, base_logits, optimal_moves, token_ids, vocab_size, *, ridge, amplitude):
    """Regress four move-logit corrections and encode them in the native rank-eight adapter."""
    if hidden.ndim != 2 or not hidden.size(0) or not hidden.size(1):
        raise ValueError("expected nonempty native hidden states")
    if base_logits.shape != (hidden.size(0), 4) or optimal_moves.shape != base_logits.shape:
        raise ValueError("expected four raw logits and four shortest-move labels per observation")
    if optimal_moves.dtype != torch.bool or not optimal_moves.any(dim=1).all():
        raise ValueError("every nonterminal training position needs an optimal move")
    if (
        len(token_ids) != 4
        or len(set(token_ids)) != 4
        or not all(0 <= t < vocab_size for t in token_ids)
    ):
        raise ValueError("invalid UDLR token indices for the native output head")
    if not 0 < ridge < float("inf") or not 0 < amplitude < float("inf"):
        raise ValueError("ridge and amplitude must be finite and positive")
    x = hidden.double().cpu()
    logits = base_logits.double().cpu()
    if not torch.isfinite(x).all() or not torch.isfinite(logits).all():
        raise ValueError("training observations must be finite")
    residual = optimal_moves.double().cpu() * amplitude - logits
    residual -= residual.mean(dim=1, keepdim=True)
    gram = x @ x.T
    gram.diagonal().add_(ridge * gram.diagonal().mean().item())
    weights = torch.linalg.solve(gram, residual).T @ x
    head = OutputAdapter(x.size(1), vocab_size, 8)
    with torch.no_grad():
        head.down.weight.zero_()
        head.down.weight[:4].copy_(weights)
        head.up.weight.zero_()
        head.up.weight[list(token_ids), :4] = torch.eye(4)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Published training-observation manifest")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    source = args.manifest.parent / manifest["filename"]
    if sha256_file(source) != manifest["sha256"]:
        raise ValueError("training observations differ from the manifest")
    features = load_file(source)
    head = fit_move_head(
        features["hidden"],
        features["base_logits"],
        features["optimal_moves"],
        manifest["token_ids"],
        manifest["native_vocab_size"],
        ridge=manifest["ridge"],
        amplitude=manifest["amplitude"],
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    save_file(head.state_dict(), args.output)
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
