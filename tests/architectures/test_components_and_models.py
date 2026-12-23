"""Unit and integration tests for shared components, Inkling-2, LoopedSparseMoe, UntiedMoe, GLM-5, and Limite conversions."""

from __future__ import annotations

import pytest
import torch

from archlab.architectures.components import (
    GatedInputInjection,
    GlmLoopResidualGate,
    LoomMatrixStream,
    LoomMatrixVisit,
    LoopWeave,
    ManifoldHyperConnection,
    MultiLatentProjection,
    PooledSparseIndexer,
    Rank64Controller,
    VisitGains,
    build_loom_matrix_stream,
)
from archlab.architectures.glm5 import glm5_model_flops, load_glm5
from archlab.architectures.inkling2 import inkling2_model_flops, load_inkling2
from archlab.architectures.limite import (
    NativeLimiteConfig,
    NativeLimiteForCausalLM,
    distillation_head,
)
from archlab.architectures.limite_conversion import (
    joint_kv_svd,
    regroup_kv_heads,
    replace_compressed_limite_attention,
    replace_expanded_limite_attention,
)
from archlab.architectures.looped_moe import (
    LoopedSparseMoeConfig,
    LoopedSparseMoeForCausalLM,
    load_looped_moe,
    load_untied_moe,
    looped_moe_model_flops,
    untied_moe_model_flops,
)
from archlab.architectures.tilelang_quant import (
    apply_limite_quantization,
    apply_student_quantization,
    step_weight_cache,
)


def test_loom_matrix_stream_zero_init_identity() -> None:
    torch.manual_seed(0)
    params, shape = build_loom_matrix_stream(q=4, g=2, c=32, h=64, n_layers=3, slots=8, pw=32)
    stream = LoomMatrixStream(params, shape, 1e-6)
    x = torch.randn((2, 12, 64), requires_grad=True)
    q = torch.randn((2, 12, 4, 32), requires_grad=True)
    k = torch.randn((2, 12, 2, 32), requires_grad=True)
    v = torch.randn((2, 12, 2, 32), requires_grad=True)
    out = torch.randn((2, 12, 4 * 32), requires_grad=True)

    # Layer 0 has read disabled and write enabled -> no change to q/k/v, writes to stream.
    v0 = LoomMatrixVisit(stream, "block0", x)
    q0, k0, v0_out = v0.project(q, k, v)
    assert torch.equal(q0, q) and torch.equal(k0, k) and torch.equal(v0_out, v)
    res0 = v0.output(out)
    assert torch.equal(res0, out)
    assert stream.memory is not None

    # Layer 1 has read_switch initialized to zeros -> exact step-0 identity on project & output.
    v1 = LoomMatrixVisit(stream, "block1", x)
    q1, k1, v1_out = v1.project(q, k, v)
    combined = v1.output(out)
    assert torch.allclose(q1, q, atol=1e-6)
    assert torch.allclose(k1, k, atol=1e-6)
    assert torch.allclose(v1_out, v, atol=1e-6)
    assert torch.allclose(combined, out, atol=1e-6)

    (q1.sum() + combined.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_loop_weave_visit_gains_and_gated_injection() -> None:
    torch.manual_seed(1)
    x = torch.randn((2, 8, 64), requires_grad=True)
    lw = LoopWeave(64, middle_groups=2, entry=True, update="delta", readout="contrast")
    fc1_w = torch.randn((128, 64))
    norm_w = torch.ones(64)
    hist = lw.start(x, fc1_w, norm_w, step=0, group=0)
    h1 = hist.enter(x, 0)
    h1_out = hist.finish(h1, h1 + 0.1 * x, 0)
    h2 = hist.enter(h1_out, 1)
    h2_out = hist.finish(h2, h2 - 0.1 * x, 1)
    out = hist.exit(h2_out)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert x.grad is not None

    vg = VisitGains(groups=1, visits=2, hidden_size=64, mode="per_visit", gate="token")
    pair = vg.for_visit(0, 0)
    assert len(pair) == 3

    gi = GatedInputInjection(groups=1, visits=2, hidden_size=64)
    h_inj, cache = gi.step_inject(x.detach(), x.detach(), 0, 1)
    h_exit = gi.exit_inject(h_inj, x.detach(), 0, 2)
    assert len(cache) == 3 and h_exit.shape == x.shape


def test_rank64_glm_loop_gates_mhc_mla_and_indexer() -> None:
    torch.manual_seed(2)
    a = torch.randn((2, 10, 64), requires_grad=True)
    b = torch.randn((2, 10, 64), requires_grad=True)

    r64 = Rank64Controller(64, gate_rank=16)
    y64 = r64(a, b)
    assert y64.shape == a.shape and torch.isfinite(y64).all()

    gg = GlmLoopResidualGate(64, scalar=False)
    ygg = gg(a, b)
    expected = (1.0 - torch.sigmoid(gg.gate)) * a + torch.sigmoid(gg.gate) * b
    assert torch.allclose(ygg, expected, atol=1e-5)

    mhc = ManifoldHyperConnection(hidden_size=64, num_streams=4, sinkhorn_iters=12)
    streams = torch.randn((2, 8, 4, 64), requires_grad=True)
    h_res, _, _ = mhc._coefficients(streams)
    assert torch.allclose(h_res.sum(dim=-1), torch.ones((2, 8, 4)), atol=1e-4)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones((2, 8, 4)), atol=1e-4)
    x_in, cache = mhc.width_connect(streams)
    s_out = mhc.depth_connect(streams, x_in, cache)
    assert s_out.shape == streams.shape
    s_out.pow(2).mean().backward()
    assert streams.grad is not None

    mla = MultiLatentProjection(hidden_size=64, num_heads=4, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, q_lora_rank=32)
    cos = torch.ones((2, 8, 1, 16))
    sin = torch.zeros((2, 8, 1, 16))
    q, k, v = mla(x_in, cos, sin)
    assert q.shape == (2, 8, 4, 32) and k.shape == (2, 8, 4, 32) and v.shape == (2, 8, 4, 32)

    idx = PooledSparseIndexer(hidden_size=64, index_dim=16, num_index_heads=2, sparse_topk=4, compression_ratio=1)
    sel = idx.select(x_in)
    assert sel.dtype == torch.bool and sel.shape == (2, 8, 8)
    # Causal upper triangle must remain unselected.
    assert not sel[:, 0, 1:].any()


def test_glm5_shared_dsa_and_flops() -> None:
    m = load_glm5("glm5-r1-small", device="cpu", num_layers=6, shared_indexer_group_size=3, use_mhc=True, use_dsa=True)
    # Layers 0, 1, 2 share indexer 0; layers 3, 4, 5 share indexer 1.
    assert m.model.layers[0].self_attn.indexer is m.model.layers[1].self_attn.indexer
    assert m.model.layers[1].self_attn.indexer is m.model.layers[2].self_attn.indexer
    assert m.model.layers[0].self_attn.indexer is not m.model.layers[3].self_attn.indexer
    assert glm5_model_flops(m.config, 128) > 0
    assert inkling2_model_flops(load_inkling2("r0-loop", device="cpu", num_layers=2).config, 128) > 0
    assert looped_moe_model_flops(load_looped_moe("111-a", device="cpu").config, 128) > 0
    assert untied_moe_model_flops(load_untied_moe("r0-222", device="cpu", num_layers=2).config, 128) > 0


@pytest.mark.parametrize(("preset", "expected_count"), [("111-b", 171_031_369), ("222-b", 322_313_618)])
def test_looped_moe_shared_gains_match_frozen_geometry(preset: str, expected_count: int) -> None:
    config = LoopedSparseMoeConfig(preset, loop_weave="edc", visit_gains=True, visit_gain_mode="shared")
    with torch.device("meta"):
        model = LoopedSparseMoeForCausalLM(config)
    assert sum(param.numel() for param in model.parameters()) == expected_count
    for group in range(config.middle_groups):
        first = model.model.visit_gains.for_visit(group, 0)
        last = model.model.visit_gains.for_visit(group, 3)
        assert all(a is b for a, b in zip(first, last, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the combined packed TileLang path")
def test_looped_moe_read_calibrated_companions_preserve_initial_read() -> None:
    common = dict(
        device="cuda", seed=2345, loop_weave="edc", visit_gains=True, visit_gain_mode="shared",
        branch_gate=0.25, reference_numerics=True, triadic_feature_dim=2,
    )
    baseline = load_looped_moe("111-b", attn_variant="kda-rc", **common)
    combined = load_looped_moe("111-b", attn_variant="kda-rc-simplicial-triadic", **common)
    baseline_params = dict(baseline.named_parameters())
    combined_params = dict(combined.named_parameters())
    assert sum(param.numel() for param in baseline_params.values()) == 171_446_233
    assert all(torch.equal(param, combined_params[name]) for name, param in baseline_params.items())
    tokens = (torch.arange(128, device="cuda") + 1).unsqueeze(0)
    tokens[:, 64] = 50256
    with torch.no_grad():
        expected = baseline.model(tokens).last_hidden_state
        actual = combined.model(tokens).last_hidden_state
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        tokens[:, :64] += 1000
        isolated = combined.model(tokens).last_hidden_state
        torch.testing.assert_close(isolated[:, 64:], expected[:, 64:], atol=0, rtol=0)
    combined.model(tokens).last_hidden_state[:, -1].float().square().mean().backward()
    mixer = combined.model.layers[combined.model.shape["middle_offset"]].self_attn
    assert set(mixer.rc_gains) == {"simplicial", "triadic"}
    assert all(torch.isfinite(gate.grad) and gate.grad.abs() > 0 for gate in mixer.rc_gains.values())


def test_looped_moe_packed_router_aux_ignores_padding() -> None:
    torch.manual_seed(7)
    config = LoopedSparseMoeConfig(
        "111-b", hidden_size=16, ffn_hidden_size=24, num_attention_heads=2, num_query_groups=1,
        kv_channels=8, padded_vocab_size=16, middle_experts=2, middle_expert_dim=8, tail_experts=2,
        tail_expert_dim=8, shared_expert_dim=8, loop_weave="edc", reference_numerics=True,
        visit_gains=True, visit_gain_mode="shared",
    )
    model = LoopedSparseMoeForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "loopweave." not in name and "visit_gains." not in name and "norm" not in name:
                parameter.normal_(0, 0.02)

    tokens = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])
    doc_id = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=torch.int32)
    positions = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]])
    input_validity = torch.tensor([[True, True, False, False], [False, False, False, False]])
    packed = model(tokens, positions, doc_id=doc_id, input_validity=input_validity)
    packed_aux = model._aux_loss_sum
    prefix = model(tokens[:1, :2], positions[:1, :2], doc_id=doc_id[:1, :2])
    torch.testing.assert_close(packed.logits[:1, :2], prefix.logits)
    torch.testing.assert_close(packed_aux, model._aux_loss_sum)
    packed_aux.backward()
    assert torch.count_nonzero(model.model.embed_tokens.weight.grad[4:10]) == 0


def _make_limite_config(*, hidden_size: int = 256, intermediate_size: int = 512, head_dim: int = 64, vocab_size: int = 256, use_tl_ops: bool = False) -> NativeLimiteConfig:
    win = 64 if head_dim == 64 else 128
    return NativeLimiteConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_position_embeddings=256,
        sliding_window=win + 1,
        _serialized_sliding_window=win,
        sliding_window_pattern=2,
        global_layers=[1],
        layer_types=["sliding_attention", "full_attention"],
        attention_softmax_scale=head_dim**-0.5,
        global_nope=True,
        rope_theta=10000.0,
        rope_base_local=10000.0,
        rope_n_pairs=head_dim // 2,
        ve_layers=[0, 1],
        ve_stored_heads=2,
        ve_dim=head_dim,
        ve_gate_channels=32,
        ve_gate_scale=2.0,
        xsa=True,
        xsa_layers=[0, 1],
        xsa_normalize_eps=1e-4,
        attn_gate_channels=12,
        attn_gate_scale=2.0,
        mudd=False,
        mudd_layers=[],
        mudd_tap_idx={},
        softcap_logits={"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"},
        lm_head_precision_mode="oracle_exact",
        use_cache=False,
        use_return_dict=True,
        _attn_implementation="sdpa",
        attention_dropout=0.0,
        use_tilelang_fused_ops=use_tl_ops,
    )


def test_limite_regroup_svd_and_compressed_cpu() -> None:
    torch.manual_seed(3)
    w = torch.randn((4, 8, 16), dtype=torch.float64)
    g2 = regroup_kv_heads(w, 4, 8, 2, head_axis=0)
    assert g2.shape == (2, 8, 16)
    g8 = regroup_kv_heads(w, 4, 8, 8, head_axis=0)
    assert torch.equal(g8, w.repeat_interleave(2, dim=0))

    mat = torch.randn((16, 32), dtype=torch.float32)
    up, down, meta = joint_kv_svd(mat, rank=8)
    assert up.shape == (16, 8) and down.shape == (8, 32)
    assert meta["stored_relative_frobenius_error"] <= meta["svd_relative_frobenius_error"] + 1e-4

    lc = _make_limite_config(hidden_size=256, intermediate_size=512, head_dim=64, vocab_size=256, use_tl_ops=False)
    lm = NativeLimiteForCausalLM(lc).to(dtype=torch.bfloat16)
    orig_mlps = [layer.mlp for layer in lm.model.layers]
    replace_compressed_limite_attention(lm, "gqa-kv1")
    assert all(layer.mlp is m for layer, m in zip(lm.model.layers, orig_mlps, strict=True))
    assert lm.archlab_compression["ffn_compensation_parameters"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang / NVFP4 checks")
@pytest.mark.parametrize("variant", ["gdn", "kda", "dsa", "csa", "hca", "swa", "mla-kv-r64"])
def test_cuda_limite_expanded_and_quantized(variant: str) -> None:
    dev = torch.device("cuda:0")
    lc = _make_limite_config(hidden_size=512, intermediate_size=1024, head_dim=128, vocab_size=512, use_tl_ops=True)
    lm = NativeLimiteForCausalLM(lc).to(device=dev, dtype=torch.bfloat16)
    orig_mlps = [layer.mlp for layer in lm.model.layers]
    replace_expanded_limite_attention(lm, variant, backend="tilelang", compression_ratio=4, sparse_topk=16, local_window=64)
    assert all(layer.mlp is m for layer, m in zip(lm.model.layers, orig_mlps, strict=True))
    apply_limite_quantization(lm, "nvfp4-4bit", fp4_tail_layers=1)

    x = torch.randint(0, 256, (2, 128), device=dev)
    y = torch.randint(0, 256, (2, 128), device=dev)
    m = torch.ones((2, 128), device=dev, dtype=torch.float32)
    with step_weight_cache():
        h = lm.model(x).last_hidden_state
        loss, ce, _ = distillation_head(lm, h, None, None, y, m, alpha=0.0, chunk_size=64)
        loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(ce)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang / NVFP4 checks")
def test_cuda_all_new_models_forward_backward() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    m_ink = load_inkling2("r0-loop", device=dev, attn_variant="hybrid_higher", loop_controller="cross_pass", matrix_stream="stack")
    apply_student_quantization(m_ink, "nvfp4-4bit", quantize_trunk="moe_only")

    m_loop = load_looped_moe("222-b", device=dev, attn_variant="triadic", attn_scope="all", loop_weave="edc", visit_gains=True, matrix_stream="stack")
    apply_student_quantization(m_loop, "nvfp4-4bit", quantize_trunk="moe_only")

    m_untied = load_untied_moe("r0-222", device=dev)
    apply_student_quantization(m_untied, "nvfp4-4bit", quantize_trunk="moe_only")

    m_glm = load_glm5("glm5-r1-small", device=dev, use_dsa=True, use_mhc=True)
    apply_student_quantization(m_glm, "nvfp4-4bit", quantize_trunk="all")

    for model, has_mtp in ((m_ink, False), (m_loop, False), (m_untied, False), (m_glm, True)):
        model.train()
        x = torch.randint(0, 256, (2, 128), device=dev)
        y = torch.randint(0, 256, (2, 128), device=dev)
        m = torch.ones((2, 128), device=dev, dtype=torch.float32)
        with step_weight_cache():
            h = model.model(x).last_hidden_state
            loss, _, _ = distillation_head(model, h, None, None, y, m, alpha=0.0, chunk_size=64)
            aux = getattr(model.model, "_aux_loss_sum", getattr(model, "_aux_loss_sum", None))
            if aux is not None:
                loss = loss + aux / m.sum()
            if has_mtp:
                mtp = model.compute_mtp_loss(h, y, m)
                if mtp is not None:
                    loss = loss + mtp
            loss.backward()
        assert torch.isfinite(loss)


def test_glm5_gradient_checkpointing_cpu() -> None:
    torch.manual_seed(5)
    model = load_glm5(
        "glm5-r1-small",
        device="cpu",
        num_layers=4,
        num_experts=4,
        loop_passes=2,
        vocab_size=256,
        unpadded_vocab_size=256,
        use_dsa=True,
        use_mhc=True,
        sparse_topk=8,
        gradient_checkpointing=True,
    )
    model.train()
    x = torch.randint(0, 256, (1, 16))
    y = torch.randint(0, 256, (1, 16))
    out = model(x, labels=y)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_recurrent_gates_flops_backward_kwarg_and_compiled_delta_check() -> None:
    from archlab.architectures.tilelang_delta import NativeRecurrentGates, compiled_triadic_gdn

    gates = NativeRecurrentGates(width=128, kv_heads=2, head_dim=64, variant="gdn")
    fwd_flops = gates.useful_flops_per_token(8)
    bwd_flops = gates.useful_flops_per_token(8, backward=True)
    assert bwd_flops == 3 * fwd_flops
    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    q = torch.nn.functional.normalize(torch.randn((1, 64, 4, 64), device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn((1, 64, 2, 64), device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
    v = torch.randn((1, 64, 2, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.nn.functional.normalize(torch.randn((1, 64, 2, 4), device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
    q2 = torch.nn.functional.normalize(torch.randn((1, 64, 4, 4), device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
    hidden = torch.randn((1, 64, 32), device=dev, dtype=torch.float32) * 0.1
    decay_lin = torch.nn.Linear(32, 8, device=dev, dtype=torch.float32)
    torch.nn.init.constant_(decay_lin.bias, -1.5)
    beta = torch.full((1, 64, 2), 0.25, device=dev, dtype=torch.float32, requires_grad=True)

    def _run_with_softplus_reshape(a, b, c, d, e, h_in, bt):
        g_in = -torch.nn.functional.softplus(decay_lin(h_in).reshape(1, 64, 2, 4))
        return compiled_triadic_gdn(a, b, c, d, e, g_in, bt, scale=1.0)

    compiled_fn = torch.compile(_run_with_softplus_reshape, backend="aot_eager")
    out = compiled_fn(q, k, v, k2, q2, hidden, beta)
    out.float().pow(2).mean().backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all()
        for t in (q, k, v, k2, q2, beta, decay_lin.weight, decay_lin.bias)
    )
