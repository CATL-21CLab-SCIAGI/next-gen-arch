import pytest
import torch

from archlab.training.inkling_route_head import fit_route_head


def test_native_prefix_head_preserves_other_logits_and_fits_all_eight_token_directions():
    x = torch.eye(8)
    tokens = [3, 5, 2, 4, 11, 1, 7, 8]
    features = dict(hidden=x, base_logits=x * 0.2, other_max=torch.full((8,), 2.0), valid=x.bool())
    h = fit_route_head(features, tokens, 12, ridge=0.1, margin=3.0, band=4.0)
    corrections = h(x)
    expected = torch.full((8, 8), -2.0)
    expected.diagonal().fill_(4.8)
    torch.testing.assert_close(corrections[:, tokens], expected / 1.1)
    assert not corrections[:, [0, 6, 9, 10]].count_nonzero()
    with pytest.raises(ValueError, match="verified next token"):
        fit_route_head(
            dict(features, valid=x.bool() & False), tokens, 12, ridge=0.1, margin=3.0, band=4.0
        )
