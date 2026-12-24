"""Expert assignment histograms, padding bounds and stochastic-rounding parity."""

from unittest.mock import patch

import pytest
import torch

from archlab.architectures import components as comp
from archlab.architectures.tilelang_quant import set_quant_seed, step_weight_cache


@pytest.mark.parametrize("tokens", [0, 1, 7, 4096, 8192, 16384])
def test_ep_workspace_covers_imbalanced_and_empty_experts(tokens):
    gen = torch.Generator().manual_seed(tokens)
    for experts in (1, 4, 16, 32):
        choices = torch.randint(experts, (tokens, 8), generator=gen)
        for routes in [choices, choices.clamp_max(1), torch.zeros_like(choices)]:
            counts = comp._expert_counts(routes, experts)
            expected = torch.bincount(routes.flatten(), minlength=experts)
            assert torch.equal(counts, expected)
            required = int((((expected + 255) // 256) * 256).sum())
            compact, rng_extent = comp._moe_workspace_rows(routes.numel(), experts, 32768, True)
            original, _ = comp._moe_workspace_rows(routes.numel(), experts, 32768, False)
            assert compact >= required and compact % 256 == 0
            assert rng_extent == original
            assert compact == original or compact == 40960
            assert compact <= original



def test_ep_workspace_preserves_released_philox_strides():
    # Guard the stochastic coordinate stride inherited from the released
    # implementation at the common size and both high-load overflow sizes.
    assert comp._moe_workspace_rows(32_768, 16, 32_768, True) == (40_960, 65_536)
    assert comp._moe_workspace_rows(70_000, 16, 32_768, True) == (98_304, 98_304)
    assert comp._moe_workspace_rows(100_000, 16, 32_768, True) == (131_072, 131_072)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("mode", ["nvfp4-4bit", "mxfp8", "bf16"])
def test_ep_compact_workspace_preserves_forward_and_gradients(mode):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires block-scaled grouped block-scaled instructions")
    torch.manual_seed(91)
    device = torch.device("cuda", torch.cuda.current_device())
    experts, tokens, width, inter, topk = 4, 1536, 256, 256, 2

    def make(shape):
        return (torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.06).requires_grad_()

    x, w1, w2 = (
        make((tokens, width)),
        make((experts, 2 * inter, width)),
        make((experts, width, inter)),
    )
    probs = torch.rand(tokens * topk, device=device, requires_grad=True)
    choices = torch.randint(experts, (tokens * topk,), device=device)
    # Include unassigned remote slots in the inverse map.
    active = torch.arange(0, choices.numel(), 2, device=device)
    local = choices[active]
    order = active[torch.argsort(local, stable=True)].int()
    dy = make((tokens, width)).detach()
    inputs = (x, w1, w2, probs)

    def run():
        set_quant_seed(421)
        with step_weight_cache():
            y = comp._FastMoEGroupedFn.apply(
                x,
                w1,
                w2,
                comp._expert_counts(local, experts),
                None,
                mode,
                True,
                True,
                False,
                4.0,
                25.0,
                order,
                topk,
                probs,
                None,
                32768,
            )
            return (y.detach(), *torch.autograd.grad(y, inputs, dy))

    sizing = comp._moe_workspace_rows
    with patch.object(
        comp, "_moe_workspace_rows", side_effect=lambda n, e, k, compact: sizing(n, e, k, False)
    ):
        reference = run()
    candidate = run()
    assert all(torch.equal(a, b) for a, b in zip(reference, candidate, strict=True))
