"""CPU and GPU CUDA qualification tests for pure TileLang NVFP4/MXFP8 quantization and smart components."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from archlab.architectures.limite import (
    HybridInferenceCache,
    NativeLimiteConfig,
    NativeLimiteDecoderLayer,
    NativeLimiteForCausalLM,
    compile_limite_blocks,
    distillation_head,
    distillation_head_losses,
    native_load_model,
)
from archlab.architectures.limite_conversion import replace_hybrid_limite_attention
from archlab.architectures.tilelang_quant import (
    RMS_EPS_BF16,
    BlockAttentionResidual,
    FusedQuantizedMLP,
    QuantizedLinear,
    _tl_moe_build_meta_k,
    apply_limite_quantization,
    gemm_mxfp8,
    gemm_nvfp4,
    grouped_bf16_tma_ws,
    grouped_mxfp8_tma_ws,
    grouped_nvfp4_tma_ws,
    mxfp8_tma_ws,
    nvfp4_tma_ws,
    quantize_mxfp8_dual_utccp,
    quantize_mxfp8_transpose_utccp,
    quantize_mxfp8_utccp,
    quantize_nvfp4_dual_utccp,
    quantize_nvfp4_utccp,
    set_quant_seed,
    tl_block_attn_res,
    tl_dual_scale_add,
    tl_fused_distill_chunk,
    tl_qk_norm_rope,
    tl_rms_norm,
    tl_softcapped_swiglu,
    tl_swiglu,
    tl_xsa_gate,
    transcode_nvfp4_to_mxfp8_transpose_utccp,
    transcode_nvfp4_to_nvfp4_transpose_utccp,
    transpose_mxfp8_utccp,
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.double() - expected.double()).norm()
    denom = expected.double().norm().clamp_min(1e-12)
    return float((diff / denom).item())


@pytest.mark.parametrize("chunk", [32, 7])
def test_distillation_weight_gradient_normalizes_in_fp32(monkeypatch, chunk):
    from types import SimpleNamespace

    from archlab.architectures import limite

    # Exercise the CUDA head's buffer logic using the CPU reference for its fused kernel.
    monkeypatch.setattr(limite, "_can_use_tl_distill", lambda *args, **kwargs: True)
    generator = torch.Generator().manual_seed(628)
    x = torch.randn(31, 16, generator=generator).bfloat16()
    w = torch.randn(32, 16, generator=generator).bfloat16().requires_grad_()
    labels = torch.randint(len(w), (len(x),), generator=generator)
    mask = torch.ones_like(labels).float()
    normalizer = 19.03125
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=w))
    with torch.no_grad():
        reference = torch.zeros_like(w, dtype=torch.float32)
        for start in range(0, len(x), chunk):
            part = slice(start, start + chunk)
            _, _, ds = tl_fused_distill_chunk(F.linear(x[part], w), None, labels[part], mask[part])
            reference.add_((ds.T @ x[part]).float())
    loss, _, _ = distillation_head(
        model, x, None, None, labels, mask, alpha=0, chunk_size=chunk, normalizer=normalizer
    )
    loss.backward()
    assert torch.equal(w.grad, (reference / normalizer).bfloat16())


def _tiny_config(
    num_layers: int = 4,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    head_dim: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    mlp_activation: str = "swiglu",
    mlp_softcap: float = 30.0,
    qk_norm_mode: str = "rmsnorm",
    qk_l2_clip_threshold: float = 8.0,
    block_attn_res: bool = False,
    block_attn_res_interval: int = 2,
    use_tilelang_fused_ops: bool = False,
) -> NativeLimiteConfig:
    global_layers = [num_layers - 1]
    return NativeLimiteConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        num_hidden_layers=num_layers,
        attention_softmax_scale=head_dim**-0.5,
        attention_dropout=0.0,
        sliding_window=65,
        _serialized_sliding_window=64,
        sliding_window_pattern=4,
        global_layers=global_layers,
        layer_types=[
            "full_attention" if i in global_layers else "sliding_attention"
            for i in range(num_layers)
        ],
        global_nope=True,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_base_local=10000.0,
        rope_n_pairs=head_dim // 2,
        ve_layers=[0, num_layers - 1],
        ve_stored_heads=num_kv_heads,
        ve_dim=head_dim,
        ve_gate_channels=32,
        ve_gate_scale=2.0,
        xsa=True,
        xsa_layers=list(range(num_layers)),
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
        mlp_activation=mlp_activation,
        mlp_softcap=mlp_softcap,
        qk_norm_mode=qk_norm_mode,
        qk_l2_clip_threshold=qk_l2_clip_threshold,
        block_attn_res=block_attn_res,
        block_attn_res_interval=block_attn_res_interval,
        use_tilelang_fused_ops=use_tilelang_fused_ops,
    )


def _reference_mlp(gate_up: torch.Tensor, *, softcap: float = 0.0) -> torch.Tensor:
    g, u = gate_up.float().chunk(2, dim=-1)
    if softcap > 0.0:
        sg = softcap * torch.tanh(g / softcap)
        su = softcap * torch.tanh(u / softcap)
        return (sg * torch.sigmoid(g) * su).to(gate_up.dtype)
    return (F.silu(g) * u).to(gate_up.dtype)


def _reference_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    paired = x.view(*x.shape[:-1], x.shape[-1] // 2, 2).flip(-1).view(x.shape)
    return cos * x + sin * paired


def test_smart_component_parameter_deltas_match_spec():
    cfg_base = _tiny_config(
        num_layers=48,
        hidden_size=1280,
        intermediate_size=3328,
        num_heads=10,
        num_kv_heads=2,
    )
    cfg_smart_0 = _tiny_config(
        num_layers=48,
        hidden_size=1280,
        intermediate_size=3328,
        num_heads=10,
        num_kv_heads=2,
        mlp_activation="softcapped_swiglu",
        qk_norm_mode="rmsnorm_clip",
        block_attn_res=False,
    )
    cfg_attnres = _tiny_config(
        num_layers=48,
        hidden_size=1280,
        intermediate_size=3328,
        num_heads=10,
        num_kv_heads=2,
        mlp_activation="softcapped_swiglu",
        qk_norm_mode="rmsnorm_clip",
        block_attn_res=True,
        block_attn_res_interval=8,
    )
    with torch.device("meta"):
        m_base = NativeLimiteForCausalLM(cfg_base)
        m_smart_0 = NativeLimiteForCausalLM(cfg_smart_0)
        m_attnres = NativeLimiteForCausalLM(cfg_attnres)

    p_base = sum(p.numel() for p in m_base.parameters())
    p_smart_0 = sum(p.numel() for p in m_smart_0.parameters())
    p_attnres = sum(p.numel() for p in m_attnres.parameters())

    assert p_smart_0 - p_base == 0
    assert p_attnres - p_base == 7686
    assert list(m_attnres.model.attn_res_blocks.keys()) == ["7", "15", "23", "31", "39", "47"]


def test_apply_limite_quantization_preserves_state_dict_keys():
    torch.manual_seed(7)
    cfg = _tiny_config(num_layers=10)
    model = NativeLimiteForCausalLM(cfg)
    before_keys = set(model.state_dict().keys())

    summary = apply_limite_quantization(model, "nvfp4-4bit", fp4_tail_layers=2)
    after_keys = set(model.state_dict().keys())

    assert before_keys == after_keys
    assert summary["quantized_linears"] == 20
    assert summary["fused_quantized_mlps"] == 10
    assert summary["tail_mxfp8_layers"] == [8, 9]
    assert model.model.layers[0].mlp.gate_up_proj.mode == "nvfp4-4bit"
    assert model.model.layers[9].mlp.gate_up_proj.mode == "mxfp8"
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in NativeLimiteForCausalLM(cfg).parameters()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
def test_cuda_blk_gemms_dual_quantizers_and_transcoders():
    set_quant_seed(11)
    device = torch.device("cuda")
    m, n, k = 256, 256, 512
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.5
    ref = a.float() @ b.float().T

    aq_m, sfa_m = quantize_mxfp8_utccp(a)
    bq_m, sfb_m = quantize_mxfp8_utccp(b)
    out_m = gemm_mxfp8(aq_m, bq_m, sfa_m, sfb_m)
    assert _rel_l2(out_m, ref) < 0.06

    aq_4, sfa_4, ox_a = quantize_nvfp4_utccp(a, use_4over6=True)
    bq_4, sfb_4, ox_b = quantize_nvfp4_utccp(b, use_4over6=True)
    out_4 = gemm_nvfp4(aq_4, bq_4, sfa_4, sfb_4, ox_a, ox_b)
    assert _rel_l2(out_4, ref) < 0.15

    # Dual quantizer + transpose GEMM: A.T @ B via transposed UTCCP blocks
    x_sq = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.5
    y_sq = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.5
    ref_t = x_sq.float().T @ y_sq.float()

    _xq_m, _sfx_m, xt_m, sft_m = quantize_mxfp8_dual_utccp(x_sq)
    yt_m, sfyt_m = quantize_mxfp8_transpose_utccp(y_sq)
    assert _rel_l2(gemm_mxfp8(xt_m, yt_m, sft_m, sfyt_m), ref_t) < 0.06

    xq_m2, sfx_m2 = quantize_mxfp8_utccp(x_sq)
    xt_m2, sft_m2 = transpose_mxfp8_utccp(xq_m2, sfx_m2, 256, 256)
    assert _rel_l2(gemm_mxfp8(xt_m2, yt_m, sft_m2, sfyt_m), ref_t) < 0.06

    xq_4, sfx_4, ox_4, xt_4, sft_4, oxt_4 = quantize_nvfp4_dual_utccp(x_sq)
    yq_4, sfy_4, oy_4 = quantize_nvfp4_utccp(y_sq, use_4over6=True)
    yt_4, sfyt_4, oyt_4 = transcode_nvfp4_to_nvfp4_transpose_utccp(yq_4, sfy_4, oy_4, 256, 256)
    assert _rel_l2(gemm_nvfp4(xt_4, yt_4, sft_4, sfyt_4, oxt_4, oyt_4), ref_t) < 0.18

    xt_tr_m, sft_tr_m = transcode_nvfp4_to_mxfp8_transpose_utccp(xq_4, sfx_4, ox_4, 256, 256)
    assert _rel_l2(gemm_mxfp8(xt_tr_m, yt_m, sft_tr_m, sfyt_m), ref_t) < 0.12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
@pytest.mark.parametrize("mode", ["mxfp8", "nvfp4-4bit", "nvfp4-4bit-bwd"])
@pytest.mark.parametrize("activation", ["swiglu", "softcapped_swiglu"])
def test_cuda_quantized_linear_and_fused_mlp_modes(mode: str, activation: str):
    set_quant_seed(123)
    device = torch.device("cuda")
    is_nvfp4_bwd = mode == "nvfp4-4bit-bwd"
    base_mode = "nvfp4-4bit" if is_nvfp4_bwd else mode

    # QuantizedLinear forward, backward, M<128 eval, and torch.compile
    w0 = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.04
    x0 = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(4, 128, 512, device=device, dtype=torch.bfloat16) * 0.5

    ref_lin = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    ref_lin.weight.data.copy_(w0)
    x_ref = x0.clone().detach().requires_grad_(True)
    y_ref = ref_lin(x_ref)
    y_ref.backward(dy)

    q_src = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    q_src.weight.data.copy_(w0)
    q_lin = QuantizedLinear(q_src, base_mode, use_sr=False, use_4over6=True, nvfp4_bwd=is_nvfp4_bwd)
    x_q = x0.clone().detach().requires_grad_(True)
    y_q = q_lin(x_q)
    y_q.backward(dy)

    tol = 0.15 if "nvfp4" in mode else 0.06
    grad_tol = 0.22 if is_nvfp4_bwd else (0.15 if "nvfp4" in mode else 0.09)
    assert _rel_l2(y_q, y_ref) < tol
    assert _rel_l2(x_q.grad, x_ref.grad) < grad_tol
    assert _rel_l2(q_lin.weight.grad, ref_lin.weight.grad) < grad_tol

    with torch.no_grad():
        x_small = torch.randn(1, 64, 256, device=device, dtype=torch.bfloat16) * 0.5
        y_small = q_lin(x_small)
        assert y_small.shape == (1, 64, 512)
        assert _rel_l2(y_small, ref_lin(x_small)) < tol

    q_lin.zero_grad(set_to_none=True)
    compiled_q = torch.compile(lambda inp: q_lin(inp), fullgraph=True, backend="aot_eager")
    x_qc = x0.clone().detach().requires_grad_(True)
    y_qc = compiled_q(x_qc)
    y_qc.backward(dy)
    assert torch.isfinite(y_qc).all() and torch.isfinite(x_qc.grad).all()
    assert _rel_l2(y_qc, y_ref) < tol

    # FusedQuantizedMLP forward, backward, M<128 eval, and torch.compile
    w_gu = torch.randn(1024, 256, device=device, dtype=torch.bfloat16) * 0.04
    w_dn = torch.randn(256, 512, device=device, dtype=torch.bfloat16) * 0.04
    gu_mod = nn.Linear(256, 1024, bias=False, device=device, dtype=torch.bfloat16)
    dn_mod = nn.Linear(512, 256, bias=False, device=device, dtype=torch.bfloat16)
    gu_mod.weight.data.copy_(w_gu)
    dn_mod.weight.data.copy_(w_dn)

    softcap = 30.0 if activation == "softcapped_swiglu" else 0.0
    x_m_ref = x0.clone().detach().requires_grad_(True)
    w_gu_ref = w_gu.detach().clone().requires_grad_(True)
    w_dn_ref = w_dn.detach().clone().requires_grad_(True)
    y_m_ref = F.linear(_reference_mlp(F.linear(x_m_ref, w_gu_ref), softcap=softcap), w_dn_ref)
    dy_m = torch.randn_like(y_m_ref) * 0.5
    y_m_ref.backward(dy_m)

    fused_mlp = FusedQuantizedMLP(
        mode=base_mode,
        gate_up_proj=gu_mod,
        down_proj=dn_mod,
        use_sr=False,
        use_4over6=True,
        nvfp4_bwd=is_nvfp4_bwd,
        mlp_activation=activation,
        softcap=30.0,
    )
    assert set(fused_mlp.state_dict().keys()) == {"gate_up_proj.weight", "down_proj.weight"}

    x_m = x0.clone().detach().requires_grad_(True)
    y_m = fused_mlp(x_m)
    y_m.backward(dy_m)

    mlp_fwd_tol = 0.28 if "nvfp4" in mode else 0.10
    mlp_bwd_tol = 0.35 if is_nvfp4_bwd else (0.30 if "nvfp4" in mode else 0.15)
    assert _rel_l2(y_m, y_m_ref) < mlp_fwd_tol
    assert _rel_l2(x_m.grad, x_m_ref.grad) < mlp_bwd_tol
    assert _rel_l2(fused_mlp.gate_up_proj.weight.grad, w_gu_ref.grad) < mlp_bwd_tol
    assert _rel_l2(fused_mlp.down_proj.weight.grad, w_dn_ref.grad) < mlp_bwd_tol

    fused_mlp.eval()
    with torch.no_grad():
        x_small = torch.randn(1, 64, 256, device=device, dtype=torch.bfloat16) * 0.5
        y_small_m = fused_mlp(x_small)
        y_small_ref = F.linear(_reference_mlp(F.linear(x_small, w_gu), softcap=softcap), w_dn)
        assert y_small_m.shape == (1, 64, 256)
        assert _rel_l2(y_small_m, y_small_ref) < mlp_fwd_tol

    fused_mlp.train()
    fused_mlp.zero_grad(set_to_none=True)
    compiled_mlp = torch.compile(lambda inp: fused_mlp(inp), fullgraph=True, backend="aot_eager")
    x_c = x0.clone().detach().requires_grad_(True)
    y_c = compiled_mlp(x_c)
    y_c.backward(dy_m)
    assert torch.isfinite(y_c).all() and torch.isfinite(x_c.grad).all()
    assert _rel_l2(y_c, y_m_ref) < mlp_fwd_tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang fused kernels")
@pytest.mark.parametrize("apply_rope", [True, False])
@pytest.mark.parametrize("clip_threshold", [0.0, 8.0])
def test_cuda_tilelang_fused_norm_rope_add_and_swiglu(apply_rope: bool, clip_threshold: float):
    torch.manual_seed(55)
    device = torch.device("cuda")

    # 1. tl_rms_norm exact BF16 match
    x_rms = torch.randn(4, 128, 1280, device=device, dtype=torch.bfloat16) * 2.0
    xr_tl = x_rms.clone().detach().requires_grad_(True)
    xr_ref = x_rms.clone().detach().requires_grad_(True)
    yr_tl = tl_rms_norm(xr_tl)
    yr_ref = F.rms_norm(xr_ref, (1280,))
    assert float((yr_tl - yr_ref).abs().max().item()) == 0.0
    dy_rms = torch.randn_like(yr_ref)
    yr_tl.backward(dy_rms)
    yr_ref.backward(dy_rms)
    assert _rel_l2(xr_tl.grad, xr_ref.grad) < 2e-3

    # 2. tl_qk_norm_rope (with clip_threshold=0.0 or 8.0, with/without RoPE)
    q0 = torch.randn(2, 64, 10, 128, device=device, dtype=torch.bfloat16) * 4.0
    k0 = torch.randn(2, 64, 2, 128, device=device, dtype=torch.bfloat16) * 4.0
    cos = torch.cos(torch.linspace(0.0, 1.0, 64 * 128, device=device)).reshape(1, 64, 1, 128).bfloat16()
    sin = torch.sin(torch.linspace(0.0, 1.0, 64 * 128, device=device)).reshape(1, 64, 1, 128).bfloat16()
    qt, kt = q0.clone().detach().requires_grad_(True), k0.clone().detach().requires_grad_(True)
    qr, kr = q0.clone().detach().requires_grad_(True), k0.clone().detach().requires_grad_(True)
    qo_tl, ko_tl = tl_qk_norm_rope(qt, kt, cos, sin, apply_rope=apply_rope, clip_threshold=clip_threshold)

    qr_n = F.rms_norm(qr.float(), (128,), eps=RMS_EPS_BF16)
    kr_n = F.rms_norm(kr.float(), (128,), eps=RMS_EPS_BF16)
    if clip_threshold > 0.0:
        qr_n = clip_threshold * torch.tanh(qr_n / clip_threshold)
        kr_n = clip_threshold * torch.tanh(kr_n / clip_threshold)
    qr_n, kr_n = qr_n.to(torch.bfloat16), kr_n.to(torch.bfloat16)
    if apply_rope:
        qr_n = _reference_rotary(qr_n, cos, sin)
        kr_n = _reference_rotary(kr_n, cos, sin)
    assert _rel_l2(qo_tl, qr_n) < 5e-3
    assert _rel_l2(ko_tl, kr_n) < 5e-3
    dq, dk = torch.randn_like(qo_tl), torch.randn_like(ko_tl)
    (qo_tl * dq).sum().add((ko_tl * dk).sum()).backward()
    (qr_n * dq).sum().add((kr_n * dk).sum()).backward()
    assert _rel_l2(qt.grad, qr.grad) < 5e-3
    assert _rel_l2(kt.grad, kr.grad) < 5e-3

    # 3. tl_dual_scale_add (casts scalars to BF16 before adding in FP32, matching NativeLimiteDecoderLayer)
    a0 = torch.randn(4, 128, 1280, device=device, dtype=torch.bfloat16)
    b0 = torch.randn(4, 128, 1280, device=device, dtype=torch.bfloat16)
    sa_t = torch.tensor(0.85, device=device, dtype=torch.float32, requires_grad=True)
    sb_t = torch.tensor(1.15, device=device, dtype=torch.float32, requires_grad=True)
    sa_r = torch.tensor(0.85, device=device, dtype=torch.float32, requires_grad=True)
    sb_r = torch.tensor(1.15, device=device, dtype=torch.float32, requires_grad=True)
    at, bt = a0.clone().detach().requires_grad_(True), b0.clone().detach().requires_grad_(True)
    ar, br = a0.clone().detach().requires_grad_(True), b0.clone().detach().requires_grad_(True)
    y_add_tl = tl_dual_scale_add(at, bt, sa_t, sb_t)
    y_add_exact = (
        sa_r.detach().to(torch.bfloat16).float() * ar.detach().float()
        + sb_r.detach().to(torch.bfloat16).float() * br.detach().float()
    ).to(torch.bfloat16)
    assert float((y_add_tl - y_add_exact).abs().max().item()) == 0.0
    y_add_ref = sa_r.to(torch.bfloat16) * ar + sb_r.to(torch.bfloat16) * br
    assert _rel_l2(y_add_tl, y_add_ref) < 4e-3
    dy_a = torch.randn_like(y_add_tl)
    y_add_tl.backward(dy_a)
    y_add_ref.backward(dy_a)
    assert _rel_l2(at.grad, ar.grad) < 2e-3
    assert _rel_l2(bt.grad, br.grad) < 2e-3
    assert _rel_l2(sa_t.grad, (dy_a.float() * a0.float()).sum()) < 1e-4
    assert _rel_l2(sb_t.grad, (dy_a.float() * b0.float()).sum()) < 1e-4

    # 4. tl_swiglu & tl_softcapped_swiglu
    gu0 = torch.randn(4, 128, 1024, device=device, dtype=torch.bfloat16) * 5.0
    for use_cap in (False, True):
        gt, gr = gu0.clone().detach().requires_grad_(True), gu0.clone().detach().requires_grad_(True)
        yt = tl_softcapped_swiglu(gt, g_cap=30.0) if use_cap else tl_swiglu(gt)
        yr = _reference_mlp(gr, softcap=30.0 if use_cap else 0.0)
        assert _rel_l2(yt, yr) < 4e-3
        dy_s = torch.randn_like(yt)
        yt.backward(dy_s)
        yr.backward(dy_s)
        assert _rel_l2(gt.grad, gr.grad) < 3e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BlockAttentionResidual & Inductor tests")
def test_cuda_block_attn_res_and_compiled_smart_decoder_block():
    torch.manual_seed(77)
    set_quant_seed(77)
    device = torch.device("cuda")

    # 1. Exact step-0 identity + non-zero mix_gate grad + prefill/cached decode equivalence
    cfg_off = _tiny_config(num_layers=4, block_attn_res=False, block_attn_res_interval=2)
    cfg_on = _tiny_config(num_layers=4, block_attn_res=True, block_attn_res_interval=2)
    m_off = NativeLimiteForCausalLM(cfg_off).to(device=device)
    m_on = NativeLimiteForCausalLM(cfg_on).to(device=device)
    for model in (m_off, m_on):
        for name, p in model.named_parameters():
            if p.ndim >= 2 and "scale" not in name and "lambda" not in name and "attn_res_blocks" not in name:
                p.data = p.data.to(torch.bfloat16)
    m_on.load_state_dict(m_off.state_dict(), strict=False)
    for blk in m_on.model.attn_res_blocks.values():
        nn.init.zeros_(blk.query)
        nn.init.zeros_(blk.mix_gate)
    m_off.lm_head.weight = m_off.model.embed_tokens.weight
    m_on.lm_head.weight = m_on.model.embed_tokens.weight

    ids = torch.randint(0, cfg_off.vocab_size, (2, 32), device=device)
    m_off.eval()
    m_on.eval()
    with torch.no_grad():
        logits_off = m_off(ids).logits
        logits_on = m_on(ids).logits
    assert float((logits_on - logits_off).abs().max().item()) == 0.0

    # Enable training & verify non-zero mix_gate.grad
    m_on.train()
    out_on = m_on(ids).logits
    (out_on.float() * torch.randn_like(out_on, dtype=torch.float32)).sum().backward()
    for key, blk in m_on.model.attn_res_blocks.items():
        assert blk.mix_gate.grad is not None and float(blk.mix_gate.grad.abs().item()) > 0.0, key

    # Set non-zero query & mix_gate and verify cached decode == full forward (via TileLang hybrid attention)
    for blk in m_on.model.attn_res_blocks.values():
        blk.query.data.normal_(0.0, 0.25)
        blk.mix_gate.data.fill_(0.35)
    replace_hybrid_limite_attention(m_on, ("normal",) * 4, backend="tilelang")
    m_on.eval()
    with torch.no_grad():
        full_logits = m_on(ids).logits
        cache = HybridInferenceCache(m_on, batch_size=2, max_seq_len=64, device=device)
        pre_logits = m_on(ids[:, :24], past_key_values=cache, use_cache=True).logits
        dec_logits = [
            m_on(ids[:, s : s + 1], past_key_values=cache, use_cache=True).logits
            for s in range(24, 32)
        ]
        cat_logits = torch.cat([pre_logits, *dec_logits], dim=1)
    assert _rel_l2(cat_logits, full_logits) < 1e-2

    # 2. Direct tl_block_attn_res check vs reference
    blks = torch.randn(32, 3, 256, device=device, dtype=torch.bfloat16)
    part = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
    q_vec = torch.randn(256, device=device, dtype=torch.float32) * 0.25
    bar = BlockAttentionResidual(256).to(device=device)
    bar.query.data.copy_(q_vec)
    bar.mix_gate.data.fill_(0.5)
    res_tl = tl_block_attn_res(blks, part, bar.query, eps=RMS_EPS_BF16)
    stacked = F.rms_norm(torch.cat([blks, part.unsqueeze(-2)], dim=-2).float(), (256,), eps=RMS_EPS_BF16)
    scores = torch.einsum("h,mrh->mr", q_vec, stacked) * (256**-0.5)
    res_ref = torch.einsum("mr,mrh->mh", torch.softmax(scores, dim=-1), stacked)
    assert _rel_l2(res_tl, res_ref) < 3e-3

    # 3. Full NativeLimiteForCausalLM forward+backward + inductor compilation with NVFP4 & smart ops
    cfg_smart = _tiny_config(
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        head_dim=128,
        num_heads=4,
        num_kv_heads=2,
        mlp_activation="softcapped_swiglu",
        mlp_softcap=30.0,
        qk_norm_mode="rmsnorm_clip",
        qk_l2_clip_threshold=8.0,
        block_attn_res=True,
        block_attn_res_interval=2,
        use_tilelang_fused_ops=True,
    )
    smart_model = NativeLimiteForCausalLM(cfg_smart).to(device)
    for name, p in smart_model.named_parameters():
        if p.ndim >= 2 and "scale" not in name and "lambda" not in name and "attn_res_blocks" not in name:
            p.data = p.data.to(torch.bfloat16)
    smart_model.lm_head.weight = smart_model.model.embed_tokens.weight
    replace_hybrid_limite_attention(smart_model, ("normal",) * 2, backend="tilelang")
    apply_limite_quantization(smart_model, "nvfp4-4bit", fp4_tail_layers=0)

    assert isinstance(smart_model.model.layers[0], NativeLimiteDecoderLayer)
    smart_model.train()
    # Warmup eager before compile
    x_tok = torch.randint(0, cfg_smart.vocab_size, (2, 128), device=device)
    loss_eager = smart_model(x_tok).logits.float().square().mean()
    loss_eager.backward()
    smart_model.zero_grad(set_to_none=True)

    compile_limite_blocks(smart_model, backend="aot_eager", fullgraph=True)
    loss_comp = smart_model(x_tok).logits.float().square().mean()
    loss_comp.backward()
    assert torch.isfinite(loss_comp).all()
    for p in smart_model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang fused kernels")
def test_cuda_tl_rms_norm_large_d_fallback():
    torch.manual_seed(61)
    device = torch.device("cuda")
    x = torch.randn(2, 32, 2560, device=device, dtype=torch.bfloat16) * 2.0
    xt = x.clone().detach().requires_grad_(True)
    xr = x.clone().detach().requires_grad_(True)
    yt = tl_rms_norm(xt)
    yr = F.rms_norm(xr, (2560,))
    assert float((yt - yr).abs().max().item()) == 0.0
    dy = torch.randn_like(yr)
    yt.backward(dy)
    yr.backward(dy)
    assert _rel_l2(xt.grad, xr.grad) < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
@pytest.mark.parametrize("variant", ["xsa_gate", "xsa_only", "gate_only"])
def test_cuda_tl_xsa_gate_variants(variant: str):
    torch.manual_seed(73)
    device = torch.device("cuda")
    has_xsa = variant in ("xsa_gate", "xsa_only")
    has_gate = variant in ("xsa_gate", "gate_only")
    b, n, hq, hk, d = 2, 16, 8, 2, 128

    out0 = torch.randn(b, n, hq, d, device=device, dtype=torch.bfloat16) * 0.5
    v0 = torch.randn(b, n, hk, d, device=device, dtype=torch.bfloat16) * 0.5
    alpha0 = torch.randn(hq, device=device, dtype=torch.float32) * 0.4
    gate0 = torch.randn(b, n, hq, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn_like(out0) * 0.5

    out_tl = out0.clone().detach().requires_grad_(True)
    v_tl = v0.clone().detach().requires_grad_(True) if has_xsa else None
    alpha_tl = alpha0.clone().detach().requires_grad_(True) if has_xsa else None
    gate_tl = gate0.clone().detach().requires_grad_(True) if has_gate else None

    out_ref = out0.clone().detach().requires_grad_(True)
    v_ref = v0.clone().detach().requires_grad_(True) if has_xsa else None
    alpha_ref = alpha0.clone().detach().requires_grad_(True) if has_xsa else None
    gate_ref = gate0.clone().detach().requires_grad_(True) if has_gate else None

    y_tl = tl_xsa_gate(out_tl, v_tl, alpha_tl, gate_tl, xsa_eps=1e-12, gate_scale=2.0)

    y_ref = out_ref
    if has_xsa:
        grouped = y_ref.view(b, n, hk, hq // hk, d)
        vd = F.normalize(v_ref.float(), dim=-1, eps=1e-12).unsqueeze(3)
        proj = (grouped.float() * vd).sum(-1, keepdim=True)
        alpha = torch.tanh(alpha_ref.float()).view(1, 1, hk, hq // hk, 1)
        y_ref = (grouped - (alpha * proj * vd).to(y_ref.dtype)).reshape(b, n, hq, d)
    if has_gate:
        gate = 2.0 * torch.sigmoid(gate_ref.float())
        y_ref = y_ref * gate.to(y_ref.dtype).unsqueeze(-1)

    y_tl.backward(dy)
    y_ref.backward(dy)

    assert _rel_l2(y_tl, y_ref) < 5e-3
    assert _rel_l2(out_tl.grad, out_ref.grad) < 1e-2
    if has_xsa:
        assert _rel_l2(v_tl.grad, v_ref.grad) < 1e-2
        assert _rel_l2(alpha_tl.grad, alpha_ref.grad) < 1e-2
    if has_gate:
        assert _rel_l2(gate_tl.grad, gate_ref.grad) < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
@pytest.mark.parametrize(
    ("alpha", "temperature", "softcap_mode"),
    [(0.5, 1.0, 0), (0.5, 2.0, 0), (0.0, 1.0, 0), (0.5, 1.0, 1)],
)
def test_cuda_tl_fused_distill_chunk_and_head(alpha: float, temperature: float, softcap_mode: int):
    torch.manual_seed(89)
    device = torch.device("cuda")
    c_rows, vocab, valid_vocab = 24, 256, 240
    inv_norm = 1.0 / 12.0

    raw_s = torch.randn(c_rows, vocab, device=device, dtype=torch.bfloat16) * 2.0
    raw_t = torch.randn(c_rows, vocab, device=device, dtype=torch.bfloat16) * 2.0 if alpha != 0.0 else None
    labels = torch.randint(0, valid_vocab, (c_rows,), device=device, dtype=torch.int64)
    labels[0] = -100
    mask = torch.ones(c_rows, device=device, dtype=torch.float32)
    mask[0] = 0.0
    mask[1:4] = 0.0

    ce_tl, kl_tl, ds_tl = tl_fused_distill_chunk(
        raw_s,
        raw_t,
        labels,
        mask,
        alpha=alpha,
        temperature=temperature,
        inv_norm=inv_norm,
        softcap_a=30.0,
        softcap_b=1.0,
        softcap_c=15.0,
        softcap_mode=softcap_mode,
        valid_vocab=valid_vocab,
        compute_ds=True,
    )
    ce_nods, kl_nods, ds_none = tl_fused_distill_chunk(
        raw_s,
        raw_t,
        labels,
        mask,
        alpha=alpha,
        temperature=temperature,
        inv_norm=inv_norm,
        softcap_a=30.0,
        softcap_b=1.0,
        softcap_c=15.0,
        softcap_mode=softcap_mode,
        valid_vocab=valid_vocab,
        compute_ds=False,
    )
    assert ds_none is None
    assert float((ce_tl - ce_nods).abs().item()) < 1e-4
    assert float((kl_tl - kl_nods).abs().item()) < 1e-4

    ce_ref, kl_ref, ds_ref = tl_fused_distill_chunk(
        raw_s.cpu(),
        raw_t.cpu() if raw_t is not None else None,
        labels.cpu(),
        mask.cpu(),
        alpha=alpha,
        temperature=temperature,
        inv_norm=inv_norm,
        softcap_a=30.0,
        softcap_b=1.0,
        softcap_c=15.0,
        softcap_mode=softcap_mode,
        valid_vocab=valid_vocab,
        compute_ds=True,
    )
    assert _rel_l2(ce_tl.cpu(), ce_ref) < 2e-2
    if alpha != 0.0:
        assert _rel_l2(kl_tl.cpu(), kl_ref) < 2e-2
    else:
        assert float(kl_tl.item()) == 0.0
    assert _rel_l2(ds_tl.cpu(), ds_ref) < 2e-2

    if softcap_mode == 0:
        cfg = _tiny_config(num_layers=1)
        student_cpu = NativeLimiteForCausalLM(cfg).to(torch.bfloat16)
        teacher_cpu = NativeLimiteForCausalLM(cfg).to(torch.bfloat16)
        student = NativeLimiteForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        teacher = NativeLimiteForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        student.load_state_dict(student_cpu.state_dict())
        teacher.load_state_dict(teacher_cpu.state_dict())

        h0 = torch.randn(2, 16, cfg.hidden_size, dtype=torch.bfloat16) * 0.5
        th0 = torch.randn(2, 16, cfg.hidden_size, dtype=torch.bfloat16) * 0.5
        y_tok = torch.randint(0, vocab, (2, 16), dtype=torch.int64)
        mask_2d = torch.ones(2, 16, dtype=torch.float32)
        mask_2d[:, :3] = 0.0
        norm = float(mask_2d.sum().item())

        sh_gpu = h0.to(device).detach().requires_grad_(True)
        sh_cpu = h0.clone().detach().requires_grad_(True)
        loss_g, ce_g, kl_g = distillation_head(
            student,
            sh_gpu,
            teacher,
            th0.to(device),
            y_tok.to(device),
            mask_2d.to(device),
            alpha=alpha,
            temperature=temperature,
            chunk_size=16,
            normalizer=norm,
            compile_backend=None,
        )
        loss_g.backward()

        loss_c, ce_c, kl_c = distillation_head(
            student_cpu,
            sh_cpu,
            teacher_cpu,
            th0,
            y_tok,
            mask_2d,
            alpha=alpha,
            temperature=temperature,
            chunk_size=16,
            normalizer=norm,
            compile_backend=None,
        )
        loss_c.backward()

        assert _rel_l2(loss_g.cpu(), loss_c) < 2e-2
        assert _rel_l2(ce_g.cpu(), ce_c) < 2e-2
        if alpha != 0.0:
            assert _rel_l2(kl_g.cpu(), kl_c) < 2e-2
        assert _rel_l2(sh_gpu.grad.cpu(), sh_cpu.grad) < 2e-2
        assert _rel_l2(student.lm_head.weight.grad.cpu(), student_cpu.lm_head.weight.grad) < 2e-2

        with torch.no_grad():
            loss_lg, ce_lg, kl_lg = distillation_head_losses(
                student,
                sh_gpu.detach(),
                teacher,
                th0.to(device),
                y_tok.to(device),
                mask_2d.to(device),
                alpha=alpha,
                temperature=temperature,
                chunk_size=16,
                normalizer=norm,
                compile_backend=None,
            )
            assert _rel_l2(loss_lg, loss_g.detach()) < 1e-4
            assert _rel_l2(ce_lg, ce_g.detach()) < 1e-4
            if alpha != 0.0:
                assert _rel_l2(kl_lg, kl_g.detach()) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
def test_cuda_quantized_linear_external_weight_grad():
    set_quant_seed(141)
    device = torch.device("cuda")
    w0 = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.04
    x0 = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(2, 128, 512, device=device, dtype=torch.bfloat16) * 0.5

    src = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    src.weight.data.copy_(w0)
    q_lin = QuantizedLinear(src, "nvfp4-4bit", use_sr=False, use_4over6=True, nvfp4_bwd=True)

    scale_q = torch.tensor(1.25, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_q = x0.clone().detach().requires_grad_(True)
    y_q = q_lin(x_q, weight=q_lin.weight * scale_q)
    y_q.backward(dy)

    w_ref = w0.clone().detach().requires_grad_(True)
    scale_ref = torch.tensor(1.25, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x0.clone().detach().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref * scale_ref)
    y_ref.backward(dy)

    assert q_lin.weight.grad is not None and torch.isfinite(q_lin.weight.grad).all()
    assert scale_q.grad is not None and torch.isfinite(scale_q.grad).all()
    assert x_q.grad is not None and torch.isfinite(x_q.grad).all()
    assert _rel_l2(y_q, y_ref) < 0.15
    assert _rel_l2(x_q.grad, x_ref.grad) < 0.22
    assert _rel_l2(q_lin.weight.grad, w_ref.grad) < 0.22
    assert _rel_l2(scale_q.grad, scale_ref.grad) < 0.22

    q_lin.eval()
    with torch.no_grad():
        x_ev = x0[:1, :64]
        y_ev = q_lin(x_ev, weight=q_lin.weight * scale_q.detach())
        assert _rel_l2(y_ev, F.linear(x_ev, w0 * scale_q.detach())) < 0.15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang block-scaled kernels")
def test_cuda_blk_tilelang_gemm_equivalence():
    set_quant_seed(157)
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device)[0] < 10:
        pytest.skip("block-scaled/block-scaled Blackwell GPU required")

    for m, n, k in [(512, 512, 1536), (512, 512, 512), (512, 384, 1536), (128, 128, 512)]:
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.04
        ref = F.linear(x, w)

        xq, sfx, ox = quantize_nvfp4_utccp(x, use_4over6=True, use_sr=False)
        wq, sfw, ow = quantize_nvfp4_utccp(w, use_4over6=True, use_sr=False)
        block_n = 256 if (n % 256 == 0) else 128
        y_kt256 = nvfp4_tma_ws(m, n, k, block_N=block_n, k_tile=256)(xq, wq, sfx, sfw, ox, ow)
        y_gemm = gemm_nvfp4(xq, wq, sfx, sfw, ox, ow)
        assert _rel_l2(y_gemm, y_kt256) < 1e-2
        assert _rel_l2(y_gemm, ref) < 0.15

        xm, sfm = quantize_mxfp8_utccp(x, use_sr=False)
        wm, sfw_m = quantize_mxfp8_utccp(w, use_sr=False)
        ym_tma = mxfp8_tma_ws(m, n, k, block_N=block_n)(xm, wm, sfm, sfw_m)
        ym_gemm = gemm_mxfp8(xm, wm, sfm, sfw_m)
        assert _rel_l2(ym_gemm, ym_tma) < 1e-2
        assert _rel_l2(ym_gemm, ref) < 0.06

    # Grouped BF16 / MXFP8 / NVFP4 TMA-WS MoE GEMM parity
    e_cnt, k_g, n_g = 4, 512, 256
    counts = torch.tensor([130, 0, 260, 70], device=device, dtype=torch.int32)
    m_upper = 1024
    _so, _do, tile_exp, tile_mt, k_rng, k_exp, act_m, rv, _p2s, _s2p = _tl_moe_build_meta_k(e_cnt, m_upper)(counts)
    a_g = torch.randn(m_upper, k_g, device=device, dtype=torch.bfloat16) * 0.25
    b_g = torch.randn(e_cnt, n_g, k_g, device=device, dtype=torch.bfloat16) * 0.05
    c_ref = torch.zeros(m_upper, n_g, device=device, dtype=torch.bfloat16)
    d_off = 0
    for e_i in range(e_cnt):
        c_i = int(counts[e_i].item())
        if c_i > 0:
            c_pad = ((c_i + 255) // 256) * 256
            c_ref[d_off : d_off + c_i] = F.linear(a_g[d_off : d_off + c_i], b_g[e_i])
            d_off += c_pad

    valid_mask = rv.bool()
    num_mt = m_upper // 128
    c_bf16 = torch.zeros(m_upper, n_g, device=device, dtype=torch.bfloat16)
    grouped_bf16_tma_ws(num_mt, e_cnt, m_upper, n_g, k_g, block_N=128)(a_g, b_g.view(e_cnt * n_g, k_g), tile_exp, tile_mt, c_bf16)
    assert _rel_l2(c_bf16[valid_mask], c_ref[valid_mask]) < 2e-2

    am, sfm = quantize_mxfp8_utccp(a_g, active_m=act_m)
    bm, sfbm = quantize_mxfp8_utccp(b_g.view(e_cnt * n_g, k_g))
    sfbm = sfbm.view(e_cnt * (n_g // 128) * (k_g // 256), 2, 128)
    c_mx = torch.zeros(m_upper, n_g, device=device, dtype=torch.bfloat16)
    grouped_mxfp8_tma_ws(num_mt, e_cnt, m_upper, n_g, k_g, block_N=256)(am, bm, sfm, sfbm, tile_exp, tile_mt, c_mx)
    assert _rel_l2(c_mx[valid_mask], c_ref[valid_mask]) < 0.06

    an, sfan, oan = quantize_nvfp4_utccp(a_g, use_4over6=True, active_m=act_m)
    bn, sfbn, obn = quantize_nvfp4_utccp(b_g.view(e_cnt * n_g, k_g), use_4over6=True)
    sfbn = sfbn.view(e_cnt * (n_g // 128) * (k_g // 256), 4, 128)
    c_nv = torch.zeros(m_upper, n_g, device=device, dtype=torch.bfloat16)
    grouped_nvfp4_tma_ws(num_mt, e_cnt, m_upper, n_g, k_g, block_N=256)(an, bn, sfan, sfbn, oan, obn, tile_exp, tile_mt, c_nv)
    assert _rel_l2(c_nv[valid_mask], c_ref[valid_mask]) < 0.15


def test_native_load_model_with_block_attn_res(tmp_path):
    torch.manual_seed(173)
    cfg = _tiny_config(num_layers=4, block_attn_res=False)
    base = NativeLimiteForCausalLM(cfg)
    for name, p in base.named_parameters():
        if p.ndim >= 2 and "scale" not in name and "lambda" not in name and "attn_res_blocks" not in name:
            p.data = p.data.to(torch.bfloat16)
    base.lm_head.weight = base.model.embed_tokens.weight

    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in base.state_dict().items():
        if name == "lm_head.weight":
            continue
        if name.endswith(".qkv_proj.weight"):
            q, k, v = tensor.split((q_dim, kv_dim, kv_dim), dim=0)
            tensors[name.replace(".qkv_proj.", ".q_proj.")] = q.contiguous()
            tensors[name.replace(".qkv_proj.", ".k_proj.")] = k.contiguous()
            tensors[name.replace(".qkv_proj.", ".v_proj.")] = v.contiguous()
        elif name.endswith(".gate_up_proj.weight"):
            g, u = tensor.split((inter, inter), dim=0)
            tensors[name.replace(".gate_up_proj.", ".gate_proj.")] = g.contiguous()
            tensors[name.replace(".gate_up_proj.", ".up_proj.")] = u.contiguous()
        else:
            tensors[name] = tensor.contiguous()
    save_file(tensors, str(tmp_path / "model.safetensors"))

    loaded = native_load_model(
        tmp_path,
        device="cpu",
        config_overrides={"block_attn_res": True, "block_attn_res_interval": 2},
    )
    assert loaded.model.attn_res_blocks is not None
    assert set(loaded.model.attn_res_blocks.keys()) == {"1", "3"}
    for blk in loaded.model.attn_res_blocks.values():
        assert blk.query.device.type == "cpu" and float(blk.query.abs().max().item()) == 0.0
        assert blk.mix_gate.device.type == "cpu" and float(blk.mix_gate.abs().max().item()) == 0.0

    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    base.eval()
    loaded.eval()
    with torch.no_grad():
        logits_base = base(ids).logits
        logits_loaded = loaded(ids).logits
    assert float((logits_loaded - logits_base).abs().max().item()) == 0.0


def test_quantized_eval_weight_cache_equivalence_and_invalidation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for NVFP4/MXFP8 kernel eval cache test")
    from archlab.architectures.tilelang_quant import (
        FusedQuantizedMLP,
        QuantizedLinear,
        _quantized_linear_fwd_op,
    )

    device = torch.device("cuda")
    torch.manual_seed(314)
    lin = nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16)
    ql = QuantizedLinear(lin, "nvfp4-4bit", use_sr=True, use_4over6=True)
    ql.eval()
    assert ql._eval_cache is None

    x = torch.randn(2, 512, device=device, dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        y_cached_1 = ql(x)
        assert ql._eval_cache is not None
        cached_ptr = ql._eval_cache[1].data_ptr()
        y_cached_2 = ql(x)
        assert ql._eval_cache[1].data_ptr() == cached_ptr
        y_ref, *_ = _quantized_linear_fwd_op(x, ql.weight, "nvfp4-4bit", True, 128)
    assert torch.equal(y_cached_1, y_cached_2)
    assert torch.equal(y_cached_1, y_ref)

    # In-place weight update bumps _version and invalidates cached quantized weight
    with torch.no_grad():
        ql.weight.add_(0.05)
        y_updated = ql(x)
        y_ref_updated, *_ = _quantized_linear_fwd_op(x, ql.weight, "nvfp4-4bit", True, 128)
    assert torch.equal(y_updated, y_ref_updated)
    assert not torch.equal(y_updated, y_cached_1)

    # train() clears cache immediately; FusedQuantizedMLP shares child caches and clears cleanly
    gu = nn.Linear(512, 1024, bias=False, device=device, dtype=torch.bfloat16)
    dn = nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16)
    mlp = FusedQuantizedMLP(mode="nvfp4-4bit", gate_up_proj=gu, down_proj=dn, use_sr=True, use_4over6=True)
    mlp.eval()
    with torch.no_grad():
        m1 = mlp(x)
        assert mlp.gate_up_proj._eval_cache is not None
        assert mlp.down_proj._eval_cache is not None
        m2 = mlp(x)
    assert torch.equal(m1, m2)
    mlp.load_state_dict({"gate_up_proj.weight": gu.weight + 0.02, "down_proj.weight": dn.weight - 0.02})
    assert mlp.gate_up_proj._eval_cache is None
    with torch.no_grad():
        m3 = mlp(x)
    assert not torch.equal(m1, m3)
    mlp.train()
    assert mlp.gate_up_proj._eval_cache is None
    assert mlp.down_proj._eval_cache is None


def test_apply_student_quantization_paper_hybrid_mode():
    from archlab.architectures.inkling2 import load_inkling2
    from archlab.architectures.tilelang_quant import apply_student_quantization

    model = load_inkling2("r1-loop", device="cpu", seed=17)
    info = apply_student_quantization(
        model,
        "nvfp4-4bit",
        fp4_tail_layers=2,
        quantize_trunk="paper_hybrid",
    )
    assert info["quantize_trunk"] == "paper_hybrid"
    assert info["dense_mode"] == "mxfp8"
    assert info["tail_mxfp8_layers"] == [10, 11]
    assert info["quantized_moe_blocks"] == 12
    assert info["quantized_modules"] > 0
    # Body MoE experts are NVFP4, tail MoE experts are MXFP8, dense projections are MXFP8.
    assert model.model.layers[0].mlp.quant_mode == "nvfp4-4bit"
    assert model.model.layers[10].mlp.quant_mode == "mxfp8"
    assert model.model.layers[0].self_attn.q_proj.mode == "mxfp8"
    assert model.model.layers[0].self_attn.o_proj.mode == "mxfp8"
