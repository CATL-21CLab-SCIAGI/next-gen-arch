import torch
from safetensors.torch import load_file, save_file

from archlab.training.inkling_workplace_review import fit_review_features, review_probability


def test_scoped_binary_router_starts_uniform_and_roundtrips(tmp_path):
    generator = torch.Generator().manual_seed(1701)
    h = torch.randn(20, 12, generator=generator)
    count = torch.arange(1, 21)
    confidence = torch.randn(20, generator=generator)
    router = fit_review_features(h, count, confidence)
    assert torch.equal(review_probability(router, h, count, confidence), torch.full((20,), 0.5))
    router["weight"][2] = 2.5
    expected = review_probability(router, h, count, confidence)
    assert expected.min() >= 0.05 and expected.max() <= 0.95 and expected.std() > 0
    save_file(router, str(tmp_path / "router.safetensors"))
    fitted = load_file(str(tmp_path / "router.safetensors"))
    torch.testing.assert_close(
        review_probability(fitted, h[3], count[3], confidence[3]), expected[3]
    )
