"""Unit & CUDA numerical parity tests for Inkling-2 Async Attention (`arXiv:2612.13771`)."""

from __future__ import annotations

import pytest
import torch

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForCausalLM,
    _init_inkling2_backbone,
    async_shift_tokens,
    inkling2_metadata,
    load_inkling2,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.tilelang_attention import (
    _ink2_decode_ref,
    inkling2_decode_attention,
    merge_lse_partials_with_sink,
)


def _tiny_inkling2(
    *,
    device: str | torch.device = "cpu",
    seed: int = 11,
    has_loop: bool = False,
    attn_variant: str = "normal",
    async_token_shift: int = 0,
    async_layer_shift: int = 0,
    async_layers: str = "global",
    async_prefix_size: int = 4,
    sparse_topk: int = 4,
):
    extra = (
        dict(loop_core_start=1, loop_core_end=3, loop_num_passes=3, loop_controller="cross_pass")
        if has_loop
        else dict(loop_core_start=0, loop_core_end=0, loop_num_passes=1, loop_controller="scalar")
    )
    cfg = NativeInkling2Config(
        preset="r0-loop",
        attn_variant=attn_variant,
        async_token_shift=async_token_shift,
        async_layer_shift=async_layer_shift,
        async_layers=async_layers,
        async_prefix_size=async_prefix_size,
        sparse_topk=sparse_topk,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=64,
        swa_head_dim=64,
        d_rel=8,
        rel_extent=8,
        sliding_window_size=8,
        global_interval=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        vocab_size=256,
        unpadded_vocab_size=250,
        **extra,
    )
    model = NativeInkling2ForCausalLM(cfg).to(device)
    _init_inkling2_backbone(model, cfg, torch.device(device), seed)
    return model


def test_zero_parameter_delta_and_ffn_invariance():
    base = load_inkling2("r0-loop", attn_variant="normal", seed=11)
    base_sd = {k: tuple(v.shape) for k, v in base.state_dict().items()}
    for variant, t_shift in (("async", 1), ("sparse", 0), ("sparse_async", 1)):
        m = load_inkling2("r0-loop", attn_variant=variant, async_token_shift=t_shift, seed=11)
        sd = {k: tuple(v.shape) for k, v in m.state_dict().items()}
        assert sd == base_sd
        meta = inkling2_metadata(m)
        assert meta["param_delta"] == 0
        assert meta["ffn_param_delta"] == 0
        assert meta["compensation_parameters"] == 0
        assert meta["async_token_shift"] == t_shift


def test_reconfigure_model_async_helper():
    from archlab.evaluation.inkling_async_bench import _reconfigure_model_async

    m = _tiny_inkling2(has_loop=True, attn_variant="normal")
    assert list(m.config.global_layers) == [1, 3]
    for spec, expected in (("1", [1]), ("interior_global", [1]), ("global", [1, 3])):
        _reconfigure_model_async(m, attn_variant="async", token_shift=1, async_layers=spec)
        assert list(m.config.resolved_async_layers) == expected
        for idx, layer in enumerate(m.model.layers):
            assert layer.is_async_attn == (idx in expected)
            assert layer.async_token_shift == (1 if idx in expected else 0)


def test_normal_variant_bit_identical():
    torch.manual_seed(7)
    m0 = _tiny_inkling2(attn_variant="normal")
    m1 = _tiny_inkling2(attn_variant="normal", async_token_shift=0, async_layer_shift=0)
    m0.eval()
    m1.eval()
    x = torch.randint(0, 250, (2, 16))
    doc_id = torch.tensor([[0] * 8 + [1] * 8, [0] * 16], dtype=torch.int32)
    with torch.no_grad():
        out0 = m0(x, doc_id=doc_id).logits
        out1 = m1(x, doc_id=doc_id).logits
    assert torch.equal(out0, out1)


def test_async_shift_tokens_and_doc_isolation():
    y = torch.arange(1, 7, dtype=torch.float32).view(1, 6, 1).expand(1, 6, 4).clone()
    s1 = async_shift_tokens(y, 1)
    assert torch.equal(s1[0, 0], torch.zeros(4))
    assert torch.equal(s1[0, 1:], y[0, :-1])

    doc_id = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int32)
    sd2 = async_shift_tokens(y, 2, doc_id=doc_id)
    assert torch.equal(sd2[0, 0], torch.zeros(4))
    assert torch.equal(sd2[0, 1], torch.zeros(4))
    assert torch.equal(sd2[0, 2], y[0, 0])
    assert torch.equal(sd2[0, 3], torch.zeros(4))
    assert torch.equal(sd2[0, 4], torch.zeros(4))
    assert torch.equal(sd2[0, 5], y[0, 3])

    # End-to-end doc boundary isolation in model: zero historical conv4 taps so unmasked conv history doesn't mix docs
    m = _tiny_inkling2(attn_variant="async", async_token_shift=1)
    m.eval()
    with torch.no_grad():
        for name, param in m.named_parameters():
            if name.endswith(("sconv.weight", "convolution.weight")):
                param[:-1].zero_()
            elif name.endswith("static_weight"):
                param[:, 1:].zero_()
            elif name.endswith("sconv.weight_proj.weight"):
                param.zero_()
    doc1 = torch.tensor([[5, 9, 12, 17, 22, 31]], dtype=torch.long)
    doc2 = torch.tensor([[41, 42, 43, 44]], dtype=torch.long)
    packed = torch.cat((doc1, doc2), dim=1)
    p_doc = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
    with torch.no_grad():
        logits_packed = m(packed, doc_id=p_doc).logits
        logits_doc2 = m(doc2).logits
    assert torch.allclose(logits_packed[:, 6], logits_doc2[:, 0], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("has_loop", [False, True])
@pytest.mark.parametrize(
    "variant,t_shift,mode,extra_sched",
    [
        ("normal", 0, "standard", {}),
        ("async", 1, "standard", {}),
        ("async", 1, "async_parallel", {"num_kv_splits": 2}),
        ("async", 1, "async_batched", {}),
        ("async", 2, "async_batched", {}),
        ("sparse_async", 1, "sparse_gpu", {"prefix_size": 4, "topk": 4}),
        ("sparse_async", 1, "sparse_cpu", {"prefix_size": 4, "topk": 4, "cpu_search_mode": "exact"}),
    ],
)
def test_decode_engine_equivalence_cpu(has_loop, variant, t_shift, mode, extra_sched):
    m = _tiny_inkling2(
        has_loop=has_loop,
        attn_variant=variant,
        async_token_shift=t_shift,
        async_prefix_size=4,
        sparse_topk=4,
    ).float()
    m.eval()
    tokens = torch.randint(0, 250, (1, 22), dtype=torch.long)
    sched = DecodeScheduleConfig(mode=mode, max_seq_len=32, **extra_sched)
    eng = Inkling2DecodeEngine(m, batch_size=1, schedule=sched)
    try:
        with torch.no_grad():
            full_logits = m(tokens).logits
            pref = eng.prefill(tokens[:, :6])
            assert torch.allclose(pref, full_logits[:, :6], atol=1e-4, rtol=1e-4)
            step_outs = [eng.decode_step(tokens[:, 6 + k : 7 + k]) for k in range(16)]
            dec_logits = torch.cat(step_outs, dim=1)
        assert torch.allclose(dec_logits, full_logits[:, 6:], atol=1e-4, rtol=1e-4)
    finally:
        eng.close()


def test_sparse_cpu_clustered_and_constant_gpu_memory():
    m = _tiny_inkling2(
        has_loop=False,
        attn_variant="sparse_async",
        async_token_shift=1,
        async_prefix_size=4,
        sparse_topk=4,
    ).float()
    m.eval()
    sched = DecodeScheduleConfig(
        mode="sparse_cpu",
        async_parallel=True,
        prefix_size=4,
        topk=4,
        cpu_block_size=4,
        cpu_search_mode="clustered",
        max_seq_len=64,
    )
    eng = Inkling2DecodeEngine(m, batch_size=1, schedule=sched)
    try:
        tokens = torch.randint(0, 250, (1, 30), dtype=torch.long)
        with torch.no_grad():
            eng.prefill(tokens[:, :14])
            gpu_bytes_0 = eng.memory_report()["attention_gpu_bytes"]
            full_st = next(st for st in eng.visit_states if st.is_full)
            off_0 = full_st.cpu_offload.length
            for step in range(16):
                out = eng.decode_step(tokens[:, 14 + step : 15 + step])
                assert torch.isfinite(out).all()
            gpu_bytes_1 = eng.memory_report()["attention_gpu_bytes"]
            off_1 = full_st.cpu_offload.length
        assert gpu_bytes_0 == gpu_bytes_1
        assert off_1 == off_0 + 16
    finally:
        eng.close()


def test_decode_engine_rejects_layer_shift():
    m = _tiny_inkling2(attn_variant="async", async_token_shift=1, async_layer_shift=1)
    with pytest.raises(NotImplementedError):
        Inkling2DecodeEngine(m, batch_size=1)


@pytest.mark.parametrize(
    "variant,t_shift,l_shift",
    [
        ("async", 1, 0),
        ("sparse_async", 1, 0),
        ("async", 1, 1),
    ],
)
def test_backward_gradients_async_variants(variant, t_shift, l_shift):
    m = _tiny_inkling2(
        has_loop=False,
        attn_variant=variant,
        async_token_shift=t_shift,
        async_layer_shift=l_shift,
        async_prefix_size=4,
        sparse_topk=4,
    ).float()
    m.train()
    x = torch.randint(0, 250, (1, 24), dtype=torch.long)
    out = m(x, labels=x)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().max()) > 0.0 for g in grads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tq", [1, 2])
@pytest.mark.parametrize("window", [0, 64])
def test_tilelang_decode_kernel_cuda_parity(tq, window):
    dev = torch.device("cuda:0")
    torch.manual_seed(23)
    b, hq, hk, d, r_ext, kv_cap, vlen = 2, 12, 4, 128, 32, 320, 275
    q = torch.randn((b, tq, hq, d), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((b, kv_cap, hk, d), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((b, kv_cap, hk, d), device=dev, dtype=torch.bfloat16) * 0.5
    rb = torch.randn((b, tq, hq, r_ext), device=dev, dtype=torch.bfloat16) * 0.1
    sinks = torch.randn((b, tq, hq), device=dev, dtype=torch.float32) * 0.1
    base_pos = torch.tensor([vlen - tq - 2, vlen - tq - 15], device=dev, dtype=torch.int32)
    positions = base_pos[:, None] + torch.arange(tq, device=dev, dtype=torch.int32)[None, :]
    out_tl = inkling2_decode_attention(
        q, k, v, rb, sinks, positions, valid_len=vlen, window=window, scale=d**-0.5, num_splits=4
    )
    u_ref, m_ref, z_ref = _ink2_decode_ref(
        q, k, v, rb, positions, valid_len=vlen, window=window, scale=d**-0.5
    )
    out_ref = merge_lse_partials_with_sink([u_ref], [m_ref], [z_ref], sinks=sinks)
    rel = float((out_tl.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6))
    assert rel < 8e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode,extra", [("async_parallel", {"num_kv_splits": 4}), ("async_batched", {})])
def test_decode_engine_cuda_bf16(mode, extra):
    dev = torch.device("cuda:0")
    m = _tiny_inkling2(has_loop=True, attn_variant="async", async_token_shift=1, device=dev)
    m.eval()
    tokens = torch.randint(0, 250, (1, 20), device=dev, dtype=torch.long)
    eng = Inkling2DecodeEngine(m, batch_size=1, schedule=DecodeScheduleConfig(mode=mode, max_seq_len=32, **extra))
    try:
        with torch.no_grad():
            full_logits = m(tokens).logits
            eng.prefill(tokens[:, :6])
            dec_logits = torch.cat([eng.decode_step(tokens[:, 6 + k : 7 + k]) for k in range(14)], dim=1)
        rel = float((dec_logits - full_logits[:, 6:]).float().norm() / full_logits[:, 6:].float().norm().clamp_min(1e-6))
        assert rel < 2e-2
    finally:
        eng.close()
