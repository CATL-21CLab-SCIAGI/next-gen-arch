"""Independent native-geometry oracles for the fresh BF16 TileLang contract."""

import pytest
import torch

from archlab.architectures.tilelang_attention import reference_simplicial

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU runtime")


@pytest.mark.parametrize("simplicial", [False, True])
@pytest.mark.parametrize("active", [1, 17, 1025])
def test_preallocated_decode_masks_unused_long_and_short_slots(simplicial, active):
    from archlab.architectures.tilelang_attention import tilelang_decode

    torch.manual_seed(53)
    q = torch.randn(4, 1, 10, 128, device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn(4, 2048, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k[:, active:].fill_(100)
    v[:, active:].fill_(100)
    short = [torch.randn(4, 16, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)] if simplicial else None
    count = min(active, 16)
    if short:
        for value in short:
            value[:, :16 - count].fill_(100)
    lengths = torch.tensor([active, count, 0], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        expected = tilelang_decode(q, k[:, :active], v[:, :active], scaling=.1, short=tuple(x[:, -count:] for x in short) if short else None)
        actual = tilelang_decode(q, k, v, scaling=.1, short=tuple(short) if short else None, lengths=lengths)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def relative(actual, expected):
    return float(
        (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    )


def normal_reference(q, k, v, positions, window):
    k, v = [x.repeat_interleave(q.shape[2] // k.shape[2], dim=2) for x in (k, v)]
    scores = torch.einsum("bihd,bjhd->bhij", q[:, positions], k) * 0.1
    queries = torch.tensor(positions, device=q.device)[:, None]
    keys = torch.arange(k.shape[1], device=q.device)[None]
    scores = scores.masked_fill(
        ~((keys <= queries) & (keys > queries - window))[None, None], -float("inf")
    )
    return torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v)


@pytest.mark.parametrize(
    "variant,normal_kernel", [("normal", "shared"), ("normal", "gqa"), ("simplicial", "shared")]
)
@pytest.mark.parametrize(
    "short,long,n,positions",
    [
        (1, 1, 1, [0]),
        (1, 1, 17, [0, 1, 16]),
        (16, 17, 33, [0, 1, 15, 16, 17, 31, 32]),
        (3, 5, 37, list(range(37))),
        (16, 1025, 2048, [0, 15, 16, 1024, 1025, 2047]),
        (16, 2048, 2048, [0, 15, 16, 1025, 2047]),
        (24, 40, 97, list(range(0, 97, 3))),
        (32, 1025, 1300, [0, 1, 31, 32, 33, 1024, 1025, 1299]),
        (48, 49, 130, list(range(130))),
        (64, 2048, 2048, [0, 63, 64, 65, 1025, 2047]),
        (7, 7, 7, list(range(7))),
        (24, 25, 25, list(range(25))),
        (40, 301, 301, list(range(0, 301, 5)) + [300]),
    ],
)
def test_forward_and_all_gradients(variant, normal_kernel, short, long, n, positions, dynamic_length=False):
    from archlab.architectures.tilelang_attention import tilelang_attention

    torch.manual_seed(93)
    xs = [
        torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for h in (10, 2, 2, 2, 2)
    ]
    fp = [x.float() for x in xs]
    oracle = (
        reference_simplicial(
            fp[0] * (0.1 * 128**0.5), *fp[1:], short, long, query_positions=positions
        )
        if variant == "simplicial"
        else normal_reference(fp[0], fp[2], fp[4], positions, long)
    )
    dy = torch.randn_like(oracle)
    expected = torch.autograd.grad(oracle, xs, dy, allow_unused=True)
    out = tilelang_attention(
        xs[0],
        xs[2],
        xs[4],
        scaling=0.1,
        long_window=long,
        short=(xs[1], xs[3]) if variant == "simplicial" else None,
        short_window=short,
        normal_kernel=normal_kernel,
        dynamic_length=dynamic_length,
    )
    actual = out[:, positions]
    grads = torch.autograd.grad(actual, xs, dy, allow_unused=True)
    assert relative(actual, oracle) < 0.005
    for grad, ref in zip(grads, expected, strict=True):
        if ref is None:
            assert grad is None
        else:
            assert torch.isfinite(grad).all()
            assert relative(grad, ref) < 0.01
    if long == short == 1:
        assert torch.equal(actual, oracle)
        assert not grads[0].count_nonzero()


@pytest.mark.parametrize(
    "variant,normal_kernel", [("normal", "shared"), ("normal", "gqa"), ("simplicial", "shared")]
)
@pytest.mark.parametrize(
    "short,long,n,positions",
    [(3, 5, 37, list(range(37))),
     (16, 1025, 1026, [0, 15, 16, 1024, 1025]),
     (16, 1111, 1111, [0, 15, 16, 1024, 1110]),
     (40, 1111, 1111, [0, 39, 40, 1024, 1110])],
)
def test_runtime_sequence_forward_and_all_gradients(variant, normal_kernel, short, long, n, positions):
    test_forward_and_all_gradients(variant, normal_kernel, short, long, n, positions, dynamic_length=True)


@pytest.mark.parametrize("n,window", [(10, 10), (37, 17), (1026, 1024), (2048, 2048)])
def test_conversion_wide_shared_gradients_preserve_forward_reference_and_repeats(n, window):
    from archlab.architectures.tilelang_attention import tilelang_attention

    torch.manual_seed(20261013)
    inputs = [torch.randn(1, n, heads, 128, device="cuda", dtype=torch.bfloat16)
              for heads in (16, 2, 2, 2, 2)]
    for index in (1, 3):
        inputs[index] = 1 + .03 * inputs[index]
    inputs = [value.requires_grad_() for value in inputs]
    short_window = min(16, window)
    positions = sorted({0, min(15, n - 1), min(16, n - 1), min(1024, n - 1), n - 1})
    oracle = reference_simplicial(inputs[0].float() * (.1 * 128 ** .5),
                                 *(value.float() for value in inputs[1:]),
                                 short_window, window, query_positions=positions)
    dy = torch.randn_like(oracle)
    expected = torch.autograd.grad(oracle, inputs, dy)

    def forward(dtype):
        return tilelang_attention(inputs[0], inputs[2], inputs[4], scaling=.1,
                                  long_window=window, short=(inputs[1], inputs[3]),
                                  short_window=short_window, dynamic_length=True,
                                  shared_gradient_dtype=dtype)

    baseline_forward = forward(torch.float32).detach()
    previous = None
    for _ in range(3):
        actual = forward(torch.float64)
        torch.testing.assert_close(actual, baseline_forward, rtol=0, atol=0)
        assert relative(actual[:, positions], oracle) < .005
        gradients = torch.autograd.grad(actual[:, positions], inputs, dy)
        for got, want in zip(gradients, expected, strict=True):
            assert got.dtype == torch.bfloat16 and torch.isfinite(got).all()
            assert relative(got, want) < .01
        if previous is not None:
            for got, want in zip(gradients, previous, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        previous = gradients


@pytest.mark.parametrize("variant,short_window", [("normal", 1), ("simplicial", 16), ("simplicial", 24),
                                                  ("simplicial", 64)])
@pytest.mark.parametrize("n", [1, 17, 1025, 1026, 8192])
def test_decode_joint_softmax(variant, short_window, n):
    from archlab.architectures.tilelang_attention import tilelang_decode

    torch.manual_seed(83)
    q = torch.randn(2, 1, 10, 128, device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn(2, n, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    short = (
        tuple(
            torch.randn(2, min(short_window, n), 2, 128, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        )
        if variant == "simplicial"
        else None
    )
    kk, vv = [x.float().repeat_interleave(5, dim=2) for x in (k, v)]
    if short:
        k1, v1 = [x.float().repeat_interleave(5, dim=2) for x in short]
        scores = torch.einsum("bhd,bjhd,bkhd->bhjk", q[:, 0].float(), k1, kk) * 0.1
        probs = scores.flatten(-2).softmax(-1).reshape_as(scores)
        oracle = torch.einsum("bhjk,bjhd,bkhd->bhd", probs, v1, vv)[:, None]
    else:
        scores = torch.einsum("bhd,bkhd->bhk", q[:, 0].float(), kk) * 0.1
        oracle = torch.einsum("bhk,bkhd->bhd", scores.softmax(-1), vv)[:, None]
    with torch.no_grad():
        actual = tilelang_decode(q, k, v, scaling=0.1, short=short)
    assert relative(actual, oracle) < 0.005


@pytest.mark.parametrize("short_window,group", [(16, 4), (32, 2)])
def test_local_decode_matches_prefill_across_all_query_phases_and_masks_older_keys(short_window, group):
    from archlab.architectures.tilelang_attention import tilelang_attention, tilelang_decode

    torch.manual_seed(8317)
    q, k, v, k1, v1 = [
        torch.randn(1, 1108, heads, 128, device="cuda", dtype=torch.bfloat16)
        for heads in (10, 2, 2, 2, 2)
    ]
    with torch.no_grad():
        full = tilelang_attention(q, k, v, scaling=.1, long_window=1025,
                                  short=(k1, v1), short_window=short_window, dynamic_length=True)
        for position in (0, 15, 31, 1023, 1024, 1025, 1026, 1027, 1100, 1101, 1102, 1103):
            start = max(0, position // group * group - 1024)
            short_start = max(0, position - short_window + 1)
            actual = tilelang_decode(q[:, position:position + 1], k[:, start:position + 1],
                v[:, start:position + 1], scaling=.1,
                short=(k1[:, short_start:position + 1], v1[:, short_start:position + 1]),
                query_position=position, long_window=1025)
            torch.testing.assert_close(actual.to(torch.bfloat16),
                                       full[:, position:position + 1].to(torch.bfloat16), rtol=0, atol=0)
            effective_start = max(0, position - 1024)
            if effective_start > start:
                poisoned_k, poisoned_v = k[:, start:position + 1].clone(), v[:, start:position + 1].clone()
                poisoned_k[:, :effective_start - start].fill_(100)
                poisoned_v[:, :effective_start - start].fill_(100)
                masked = tilelang_decode(q[:, position:position + 1], poisoned_k, poisoned_v,
                    scaling=.1, short=(k1[:, short_start:position + 1], v1[:, short_start:position + 1]),
                    query_position=position, long_window=1025)
                torch.testing.assert_close(masked, actual, rtol=0, atol=0)
        with pytest.raises(ValueError, match="masked query-group history"):
            tilelang_decode(q[:, 1101:1102], k[:, 77:1102], v[:, 77:1102], scaling=.1,
                short=(k1[:, 1086:1102], v1[:, 1086:1102]), query_position=1101, long_window=1025)


@pytest.mark.parametrize("window", [1025, 10240])
def test_gqa_full_rl_context_forward_and_gradients(window):
    from archlab.architectures.tilelang_attention import tilelang_attention

    torch.manual_seed(831)
    positions = [0, 1, 16, 1024, 1025, 8191, 10239]
    inputs = [
        torch.randn(1, 10240, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (10, 2, 2)
    ]
    expected = normal_reference(*(value.float() for value in inputs), positions, window)
    dy = torch.randn_like(expected)  # General FP32 dO, including non-BF16-exact values.
    expected_gradients = torch.autograd.grad(expected, inputs, dy)
    out = tilelang_attention(
        *inputs, scaling=0.1, long_window=window, normal_kernel="gqa"
    )
    actual = out[:, positions]
    actual_gradients = torch.autograd.grad(actual, inputs, dy)
    assert torch.isfinite(out).all()
    assert relative(actual, expected) < 0.005
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        assert torch.isfinite(actual_gradient).all()
        assert relative(actual_gradient, expected_gradient) < 0.01


@pytest.mark.parametrize("window", [1024, 0])
def test_inkling_mini_relative_projection_gradient_contract(window):
    from archlab.architectures.tilelang_attention import (
        _flash_gqa_bwd_impl,
        _flash_gqa_fwd_impl,
        inkling2_attention,
    )

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the qualified block-scaled kernel")
    torch.manual_seed(3092)
    batch, length, heads, kv_heads, width, extent = 2, 2048, 24, 8, 128, 1024

    def sample(*shape, factor=1.0):
        return (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * factor).requires_grad_()

    q = sample(batch, length, heads, width)
    k = sample(batch, length, kv_heads, width)
    v = sample(batch, length, kv_heads, width)
    qr = sample(batch, length, heads, 16, factor=.2)
    projection = sample(16, extent, factor=.15)
    sink = sample(batch, length, heads)
    dy = torch.randn_like(q)
    args = (q, k, v, (qr, projection), sink)
    scale = width ** -.5
    with torch.no_grad():
        out, lse = _flash_gqa_fwd_impl(*args, None, window, scale)
        dq, dk, dv, (dqr, dproj), dsink = _flash_gqa_bwd_impl(*args, out, lse, dy, None, window, scale)
    computed = inkling2_attention(q, k, v, sink, window, scale, qr=qr, rproj=projection)
    assert torch.equal(computed, out)
    actual = torch.autograd.grad(computed, (q, k, v, qr, projection, sink), dy)
    for i, expected in [(0, dq), (1, dk), (2, dv), (5, dsink.to(sink.dtype))]:
        assert torch.equal(actual[i], expected)
    assert relative(actual[3], dqr) < .005
    assert relative(actual[4], dproj.to(projection.dtype)) < .005


@pytest.mark.parametrize("window,heads,kv_heads,extent,use_doc", [
    (512, 12, 4, 512, False),
    (0, 12, 4, 512, False),
    (512, 12, 4, 512, True),
])
def test_inkling2_generalized_dense_rel_grad_parity(window, heads, kv_heads, extent, use_doc):
    from archlab.architectures.tilelang_attention import _ink2_attn_ref_fwd, inkling2_attention

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the qualified block-scaled kernel")
    torch.manual_seed(4211)
    batch, length, width = 2, 2048, 128

    def sample(*shape, factor=1.0):
        return (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * factor).requires_grad_()

    q = sample(batch, length, heads, width)
    k = sample(batch, length, kv_heads, width)
    v = sample(batch, length, kv_heads, width)
    qr = sample(batch, length, heads, 16, factor=0.2)
    projection = sample(16, extent, factor=0.15)
    sink = sample(batch, length, heads)
    doc_id = (torch.arange(length, device="cuda", dtype=torch.int32)[None].expand(batch, -1) // 317) if use_doc else None
    scale = width**-0.5
    out = inkling2_attention(q, k, v, sink, window, scale, qr=qr, rproj=projection, doc_id=doc_id)
    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v, qr, projection, sink), dy)

    # Slice exact FP32 reference check on prefix window to verify dense_rel_grad accuracy quickly.
    ref_out, _ = _ink2_attn_ref_fwd(
        q[:, :512].detach().float(), k[:, :512].detach().float(), v[:, :512].detach().float(),
        (qr[:, :512].detach().float() @ projection.detach().float()).transpose(1, 2),
        sink[:, :512].detach().float(), window, scale,
        doc_id=(doc_id[:, :512] if doc_id is not None else None),
    )
    assert relative(out[:, :512], ref_out) < 0.01
    for g in grads:
        assert torch.isfinite(g).all()
    from archlab.architectures.tilelang_attention import _flash_gqa_bwd_impl, _flash_gqa_fwd_impl

    with torch.no_grad():
        o2, lse2 = _flash_gqa_fwd_impl(q, k, v, (qr, projection), sink, doc_id, window, scale)
        dq0, _dk0, _dv0, (dqr0, dpr0), _ds0 = _flash_gqa_bwd_impl(
            q, k, v, (qr, projection), sink, o2, lse2, dy, doc_id, window, scale, dense_rel_grad=False
        )
    assert relative(grads[0], dq0) < 0.005
    assert relative(grads[3], dqr0) < 0.01
    assert relative(grads[4], dpr0.to(projection.dtype)) < 0.01
