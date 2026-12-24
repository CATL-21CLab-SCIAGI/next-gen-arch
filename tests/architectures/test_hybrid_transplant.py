"""CPU and CUDA qualification tests for GQA-native TileLang hybrid transplantation."""

from __future__ import annotations

import os

import pytest
import torch
from torch.nn import functional as F

from archlab.architectures.limite import (
    HybridInferenceCache,
    NativeLimiteConfig,
    NativeLimiteForCausalLM,
    hybrid_model_flops,
)
from archlab.architectures.limite_conversion import (
    HYBRID_TOPOLOGIES,
    replace_hybrid_limite_attention,
    resolve_hybrid_schedule,
)
from archlab.architectures.simplicial_virtual import virtual_simplicial
from archlab.architectures.tilelang_attention import reference_simplicial, tilelang_attention
from archlab.architectures.tilelang_delta import (
    tilelang_conv4_norm,
    tilelang_triadic_gdn,
    triadic_gdn_prefill,
    triadic_gdn_reference,
    triadic_gdn_step,
)
from archlab.training.transplant import TransplantConfig, compute_equal_flop_plan, compute_lr


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.double() - expected.double()).norm()
    denom = expected.double().norm().clamp_min(1e-12)
    return float((diff / denom).item())


def _tiny_limite_config(num_layers: int = 8) -> NativeLimiteConfig:
    cfg = NativeLimiteConfig.from_pretrained(os.environ.get("ARCHLAB_LIMITE_BASE_MODEL", "__missing__"))
    cfg.vocab_size = 256
    cfg.hidden_size = 256
    cfg.intermediate_size = 512
    cfg.num_hidden_layers = num_layers
    cfg.sliding_window = 64
    cfg.global_layers = [idx for idx in range(3, num_layers, 4)]
    cfg.layer_types = [
        "full_attention" if idx in cfg.global_layers else "sliding_attention"
        for idx in range(num_layers)
    ]
    cfg.ve_layers = [0, num_layers - 1]
    cfg.xsa_layers = list(range(num_layers))
    cfg.mudd = False
    cfg.mudd_layers = []
    cfg.mudd_tap_idx = {}
    return cfg


def test_hybrid_topologies_iso_parameter_and_iso_flop_symmetry():
    global_layers = tuple(range(3, 48, 4))
    for topo in HYBRID_TOPOLOGIES:
        sched = resolve_hybrid_schedule(topo, 48, global_layers)
        assert len(sched) == 48

    s_ftl = resolve_hybrid_schedule("hybrid-24-full-then-lin", 48, global_layers)
    s_ltf = resolve_hybrid_schedule("hybrid-24-lin-then-full", 48, global_layers)
    s_int = resolve_hybrid_schedule("hybrid-24-interleaved", 48, global_layers)
    for sched in (s_ftl, s_ltf, s_int):
        assert sched.count("simplicial") == 24
        assert sched.count("triadic") == 24
        assert sum(1 for i in global_layers if sched[i] == "simplicial") == 6
        assert sum(1 for i in global_layers if sched[i] == "triadic") == 6

    cfg = _tiny_limite_config(48)
    for seq_len in (512, 2048, 4096):
        f_ftl = hybrid_model_flops(cfg, seq_len, s_ftl, short_window=2, feature_dim=16)
        f_ltf = hybrid_model_flops(cfg, seq_len, s_ltf, short_window=2, feature_dim=16)
        f_int = hybrid_model_flops(cfg, seq_len, s_int, short_window=2, feature_dim=16)
        assert f_ftl.linear_per_token == f_ltf.linear_per_token == f_int.linear_per_token
        assert abs(f_ftl.total_per_token - f_ltf.total_per_token) < 1e-6
        assert abs(f_ftl.total_per_token - f_int.total_per_token) < 1e-6

    # Verify exact 2x2 factorial decomposition of 4-layer blocks:
    # normal + hybrid-36-p31 == hybrid-36-lin-only + hybrid-12-full-only
    s_norm = resolve_hybrid_schedule("normal", 48, global_layers)
    s_lin = resolve_hybrid_schedule("hybrid-36-lin-only", 48, global_layers)
    s_full = resolve_hybrid_schedule("hybrid-12-full-only", 48, global_layers)
    s_p31 = resolve_hybrid_schedule("hybrid-36-p31", 48, global_layers)
    assert s_lin.count("triadic") == 36 and s_lin.count("normal") == 12 and s_lin.count("simplicial") == 0
    assert s_full.count("normal") == 36 and s_full.count("simplicial") == 12 and s_full.count("triadic") == 0
    assert all(s_lin[i] == "normal" for i in global_layers)
    assert all(s_full[i] == "simplicial" for i in global_layers)
    for seq_len in (512, 2048, 4096):
        fn = hybrid_model_flops(cfg, seq_len, s_norm, short_window=2, feature_dim=16)
        fl = hybrid_model_flops(cfg, seq_len, s_lin, short_window=2, feature_dim=16)
        ff = hybrid_model_flops(cfg, seq_len, s_full, short_window=2, feature_dim=16)
        fp = hybrid_model_flops(cfg, seq_len, s_p31, short_window=2, feature_dim=16)
        assert fn.linear_per_token + fp.linear_per_token == fl.linear_per_token + ff.linear_per_token
        assert abs((fn.total_per_token + fp.total_per_token) - (fl.total_per_token + ff.total_per_token)) < 1e-6


def test_equal_flop_staging_and_lr_schedules():
    cfg_m = _tiny_limite_config(8)
    student = NativeLimiteForCausalLM(cfg_m)
    replace_hybrid_limite_attention(student, "hybrid-24-interleaved", backend="reference")

    plans = {}
    for mode in ("s2", "s1_s2", "s1_s2_s3"):
        tcfg = TransplantConfig(
            topology="hybrid-24-interleaved",
            stage_mode=mode,
            nominal_tokens=200_278_016,
            sequence=512,
            microbatch=128,
            accumulation=1,
        )
        plan = compute_equal_flop_plan(tcfg, student, world_size=8)
        assert abs(plan["flop_parity_ratio"] - 1.0) < 0.005
        plans[mode] = plan

    assert plans["s2"]["s1_steps"] == 0 and plans["s2"]["s3_steps"] == 0
    assert plans["s1_s2"]["s1_steps"] > 0 and plans["s1_s2"]["s2_steps"] < plans["s2"]["s2_steps"]
    assert plans["s1_s2_s3"]["s3_steps"] > 0

    for sched in ("cosine", "warmup_cooldown", "wsd"):
        lrs = [compute_lr(step, 100, 1e-4, sched) for step in range(100)]
        assert lrs[0] < 1e-4
        assert max(lrs) == pytest.approx(1e-4, rel=1e-3)
        assert lrs[-1] < 2e-5
    const_lrs = [compute_lr(step, 100, 1e-4, "constant") for step in range(100)]
    assert const_lrs[0] < 1e-4
    assert const_lrs[-1] == pytest.approx(1e-4, rel=1e-6)


def test_explicit_cosine_uses_the_completed_update_count():
    peak = 3e-4
    schedule = {"min_lr_ratio": 0.1, "warmup_steps": 39}
    assert compute_lr(0, 1908, peak, "cosine", **schedule) == 0
    assert compute_lr(1, 1908, peak, "cosine", **schedule) == pytest.approx(peak / 39)
    assert compute_lr(39, 1908, peak, "cosine", **schedule) == peak
    assert compute_lr(1908, 1908, peak, "cosine", **schedule) == pytest.approx(3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang kernels")
def test_virtual_simplicial_unit_rms_tiny_grad():
    torch.manual_seed(7)
    device = torch.device("cuda")
    b, t, hq, hk, d = 1, 64, 10, 2, 128
    raw = [
        torch.randn(b, t, heads, d, device=device, dtype=torch.float64) * 0.5
        for heads in (hq, hk, hk, hk, hk)
    ]
    ref_in = [x.clone().requires_grad_(True) for x in raw]
    act_in = [x.to(torch.bfloat16).detach().requires_grad_(True) for x in raw]
    # Tiny 1e-6 upstream gradient that previously underflowed to zero in BF16!
    tiny_do = torch.randn(b, t, hq, d, device=device, dtype=torch.float64) * 1e-6

    ref_out = reference_simplicial(*ref_in, 2, 32, scale=0.1)
    ref_out.backward(tiny_do)

    act_out = virtual_simplicial(*act_in, short_window=2, long_window=32, scale=0.1)
    act_out.backward(tiny_do.to(torch.bfloat16))

    assert _rel_l2(act_out, ref_out) < 0.02
    for got, want in zip(act_in, ref_in, strict=True):
        assert got.grad is not None and got.grad.abs().max().item() > 0.0
        assert _rel_l2(got.grad, want.grad) < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang kernels")
@pytest.mark.parametrize("feature_dim", [1, 4, 16])
@pytest.mark.parametrize("seq_len", [100, 192])
def test_cuda_gqa_native_triadic_delta_forward_backward_and_prefill(feature_dim: int, seq_len: int):
    torch.manual_seed(100 + feature_dim + seq_len)
    device = torch.device("cuda")
    b, hq, hk, d = 2, 10, 2, 128
    groups = hq // hk

    q0 = F.normalize(torch.randn(b, seq_len, hq, d, device=device), dim=-1).to(torch.bfloat16)
    k0 = F.normalize(torch.randn(b, seq_len, hk, d, device=device), dim=-1).to(torch.bfloat16)
    v0 = (torch.randn(b, seq_len, hk, d, device=device) * 0.5).to(torch.bfloat16)
    if feature_dim == 1:
        k2_0 = torch.ones(b, seq_len, hk, 1, device=device, dtype=torch.float32)
        q2_0 = torch.ones(b, seq_len, hq, 1, device=device, dtype=torch.float32)
    else:
        k2_0 = F.normalize(
            F.softplus(torch.randn(b, seq_len, hk, feature_dim, device=device)), dim=-1
        )
        q2_0 = F.normalize(
            F.softplus(torch.randn(b, seq_len, hq, feature_dim, device=device)), dim=-1
        )
    g0 = -F.softplus(torch.randn(b, seq_len, hk, feature_dim, device=device) - 1.5)
    beta0 = torch.randn(b, seq_len, hk, device=device).sigmoid()
    do = torch.randn(b, seq_len, hq, d, device=device, dtype=torch.bfloat16)

    tl_inputs = [
        t.clone().detach().requires_grad_(feature_dim > 1 or i not in (3, 4))
        for i, t in enumerate((q0, k0, v0, k2_0, q2_0, g0, beta0))
    ]
    ref_inputs = [
        t.double().clone().detach().requires_grad_(tl_inputs[i].requires_grad)
        for i, t in enumerate((q0, k0, v0, k2_0, q2_0, g0, beta0))
    ]

    tl_out = tilelang_triadic_gdn(*tl_inputs, scale=1.0)
    tl_out.backward(do)

    ref_out = triadic_gdn_reference(*ref_inputs, scale=1.0)
    ref_out.backward(do.double())

    assert _rel_l2(tl_out, ref_out) < 0.015
    for idx, (ti, ri) in enumerate(zip(tl_inputs, ref_inputs, strict=True)):
        if ti.requires_grad:
            assert _rel_l2(ti.grad, ri.grad) < 0.03, f"grad mismatch on input {idx}"

    # Verify repeat_interleave(5) equivalence AND parallel prefill -> O(1) decode handoff!
    with torch.no_grad():
        rep_out = tilelang_triadic_gdn(
            q0,
            k0.repeat_interleave(groups, dim=2).contiguous(),
            v0.repeat_interleave(groups, dim=2).contiguous(),
            k2_0.repeat_interleave(groups, dim=2).contiguous(),
            q2_0,
            g0.repeat_interleave(groups, dim=2).contiguous(),
            beta0.repeat_interleave(groups, dim=2).contiguous(),
            scale=1.0,
        )
        assert _rel_l2(tl_out, rep_out) < 1e-4

        split = seq_len - 5
        pre_out, state = triadic_gdn_prefill(
            q0[:, :split],
            k0[:, :split],
            v0[:, :split],
            k2_0[:, :split],
            q2_0[:, :split],
            g0[:, :split],
            beta0[:, :split],
            backend="tilelang",
            scale=1.0,
        )
        assert state.shape == (b, hk, feature_dim, d, d)
        steps = []
        for s in range(split, seq_len):
            st_out, state = triadic_gdn_step(
                q0[:, s : s + 1],
                k0[:, s : s + 1],
                v0[:, s : s + 1],
                k2_0[:, s : s + 1],
                q2_0[:, s : s + 1],
                g0[:, s : s + 1],
                beta0[:, s : s + 1],
                state,
                scale=1.0,
            )
            steps.append(st_out)
        cat_out = torch.cat([pre_out, *steps], dim=1)
        assert _rel_l2(cat_out, ref_out) < 0.015


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang kernels")
def test_cuda_key_owned_simplicial_bq64_forward_and_backward():
    torch.manual_seed(42)
    device = torch.device("cuda")
    b, t, hq, hk, d = 2, 192, 10, 2, 128
    raw = [
        torch.randn(b, t, heads, d, device=device, dtype=torch.bfloat16) * 0.5
        for heads in (hq, hk, hk, hk, hk)
    ]
    do = torch.randn(b, t, hq, d, device=device, dtype=torch.bfloat16)

    tl_in = [x.clone().detach().requires_grad_(True) for x in raw]
    ref_in = [x.double().clone().detach().requires_grad_(True) for x in raw]

    tl_out = tilelang_attention(
        tl_in[0],
        tl_in[2],
        tl_in[4],
        scaling=0.1,
        short=(tl_in[1], tl_in[3]),
        short_window=2,
        long_window=128,
        simplicial_kernel="key_owned",
    )
    tl_out.backward(do)

    ref_out = reference_simplicial(*ref_in, 2, 128, scale=0.1)
    ref_out.backward(do.double())

    assert _rel_l2(tl_out, ref_out) < 0.005
    for idx, (ti, ri) in enumerate(zip(tl_in, ref_in, strict=True)):
        assert _rel_l2(ti.grad, ri.grad) < 0.015, f"simplicial grad mismatch at {idx}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang kernels")
@pytest.mark.parametrize(
    "topology",
    [
        "hybrid-36-lin-only",
        "hybrid-12-full-only",
        "hybrid-24-full-then-lin",
        "hybrid-24-lin-then-full",
        "hybrid-36-p31",
    ],
)
def test_cuda_hybrid_cached_decode_matches_full_forward(topology: str):
    torch.manual_seed(99)
    device = torch.device("cuda")
    cfg = _tiny_limite_config(8)
    model = NativeLimiteForCausalLM(cfg).to(device)
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "scale" not in name and "lambda" not in name:
            p.data = p.data.to(torch.bfloat16)
    model.lm_head.weight = model.model.embed_tokens.weight
    replace_hybrid_limite_attention(model, topology, backend="tilelang")
    for layer in model.model.layers:
        attn = layer.self_attn
        if attn.variant == "triadic":
            attn.triadic_conv_weight.data.normal_(0.0, 0.25)
        elif attn.variant == "simplicial":
            attn.short_kv_delta.data.normal_(0.0, 0.05)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (3, 76), device=device)
    with torch.no_grad():
        full_logits = model(ids).logits
        cache = HybridInferenceCache(model, batch_size=3, max_seq_len=96, device=device)
        pre_logits = model(ids[:, :68], past_key_values=cache, use_cache=True).logits
        dec_logits = [
            model(ids[:, s : s + 1], past_key_values=cache, use_cache=True).logits
            for s in range(68, 76)
        ]
        cat_logits = torch.cat([pre_logits, *dec_logits], dim=1)
    assert _rel_l2(cat_logits, full_logits) < 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang kernels")
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("seq_len", [76, 192])
def test_cuda_tilelang_conv4_norm_forward_backward_and_compile(normalize: bool, seq_len: int):
    torch.manual_seed(300 + seq_len + int(normalize))
    device = torch.device("cuda")
    b, h, d = 3, 10, 128
    x0 = torch.randn(b, seq_len, h, d, device=device, dtype=torch.bfloat16)
    w0 = torch.randn(h, d, 4, device=device, dtype=torch.float32) * 0.5
    dout = torch.randn(b, seq_len, h, d, device=device, dtype=torch.bfloat16)

    x_ref = x0.clone().detach().requires_grad_(True)
    w_ref = w0.clone().detach().requires_grad_(True)
    p = F.pad(x_ref.float().reshape(b, seq_len, h * d), (0, 0, 3, 0))
    wf = w_ref.reshape(h * d, 4)
    u_ref = (
        p[:, :seq_len] * wf[:, 0]
        + p[:, 1 : seq_len + 1] * wf[:, 1]
        + p[:, 2 : seq_len + 2] * wf[:, 2]
        + p[:, 3 : seq_len + 3] * wf[:, 3]
    ).reshape(b, seq_len, h, d)
    out_ref = (
        F.normalize(u_ref, dim=-1, eps=1e-6).to(torch.bfloat16)
        if normalize
        else u_ref.to(torch.bfloat16)
    )
    out_ref.backward(dout)

    x_tl = x0.clone().detach().requires_grad_(True)
    w_tl = w0.clone().detach().requires_grad_(True)
    out_tl = tilelang_conv4_norm(x_tl, w_tl, normalize=normalize)
    out_tl.backward(dout)

    assert _rel_l2(out_tl, out_ref) < 2e-3
    assert _rel_l2(x_tl.grad, x_ref.grad) < 5e-3
    assert _rel_l2(w_tl.grad, w_ref.grad) < 2e-3

    compiled_fn = torch.compile(
        lambda x, w: tilelang_conv4_norm(x, w, normalize=normalize), fullgraph=True
    )
    x_c = x0.clone().detach().requires_grad_(True)
    w_c = w0.clone().detach().requires_grad_(True)
    out_c = compiled_fn(x_c, w_c)
    out_c.backward(dout)
    assert _rel_l2(out_c, out_ref) < 2e-3
    assert _rel_l2(x_c.grad, x_ref.grad) < 5e-3
    assert _rel_l2(w_c.grad, w_ref.grad) < 2e-3
