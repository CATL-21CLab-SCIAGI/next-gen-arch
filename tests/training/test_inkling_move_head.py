import pytest
import torch

from archlab.training.inkling_move_head import fit_move_head


def test_move_head_corrects_only_released_direction_tokens():
    features = torch.eye(4)
    labels = torch.eye(4, dtype=torch.bool)
    logits = torch.tensor([[3.0, 2, 1, 0]]).expand(4, 4)
    tokens = [3, 5, 1, 8]
    head = fit_move_head(features, logits, labels, tokens, 10, ridge=0.03, amplitude=8.0)
    corrections = head(features)
    expected = labels.double() * 8 - logits
    expected = (expected - expected.mean(dim=1, keepdim=True)) / 1.03
    torch.testing.assert_close(corrections[:, tokens], expected.float())
    assert not corrections[:, [0, 2, 4, 6, 7, 9]].count_nonzero()
    assert (corrections[:, tokens] + logits).argmax(dim=1).tolist() == list(range(4))
    with pytest.raises(ValueError, match="optimal move"):
        fit_move_head(
            features, logits, ~torch.ones_like(labels), tokens, 10, ridge=0.03, amplitude=8
        )
