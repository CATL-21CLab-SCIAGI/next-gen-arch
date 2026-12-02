"""Unit tests for Qwen3.8-Flash-Next TileLang mixer branches and grouped MoE ops."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from archlab.architectures.qwen38_mixers import (
    B300_BF16_PEAK_FLOPS,
    Qwen38MixerConfig,
    SimplicialShortBranch,
    TriadicGDNBranch,
    attach_qwen38_branches,
    branch_params_per_layer,
    compute_b300_mfu,
    grouped_swiglu_experts,
    qwen38_param_breakdown,
    qwen38_useful_flops_per_token,
)
from archlab.architectures.tilelang_attention import _train_short_slots


def _reference_experts_loop(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    out = torch.zeros_like(hidden_states)
    mask = F.one_hot(top_k_index, num_classes=gate_up_proj.shape[0]).permute(2, 1, 0)
    active = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for idx_t in active:
        idx = int(idx_t[0].item())
        k_pos, tok_idx = torch.where(mask[idx])
        gate, up = F.linear(hidden_states[tok_idx], gate_up_proj[idx]).chunk(2, dim=-1)
        act = F.silu(gate) * up
        proj = F.linear(act, down_proj[idx]) * top_k_weights[tok_idx, k_pos, None]
        out.index_add_(0, tok_idx, proj.to(out.dtype))
    return out


def test_selected_short_tile_and_validation() -> None:
    assert Qwen38MixerConfig(variant="normal").selected_short_tile is None
    for win in (1, 4, 8, 17):
        cfg = Qwen38MixerConfig(variant="simp", short_window=win)
        assert cfg.selected_short_tile == _train_short_slots(win)
        assert win <= cfg.selected_short_tile <= 64

    with pytest.raises(ValueError):
        Qwen38MixerConfig(variant="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Qwen38MixerConfig(variant="simp", short_window=0)
    with pytest.raises(ValueError):
        Qwen38MixerConfig(variant="triadic", triadic_feature_dim=7)


def test_step0_zero_and_step1_nonzero_gradients_cpu() -> None:
    torch.manual_seed(0)
    B, T, H = 2, 16, 128

    for variant in ("simp", "triadic"):
        cfg = Qwen38MixerConfig(
            variant=variant,
            backend="reference",
            hidden_size=H,
            short_window=4,
            long_window=16,
            simplicial_query_heads=8,
            simplicial_kv_heads=4,
            triadic_query_heads=8,
            triadic_kv_heads=4,
            triadic_feature_dim=8,
        )
        branch: nn.Module = (
            SimplicialShortBranch(cfg, dtype=torch.float32)
            if variant == "simp"
            else TriadicGDNBranch(cfg, dtype=torch.float32)
        )
        x = torch.randn(B, T, H, dtype=torch.float32, requires_grad=True)
        pos = torch.arange(T).unsqueeze(0).expand(B, -1)

        # Step 0: exact zero residual keeps parent checkpoint logits untouched.
        out0 = branch.forward_sequence(x, pos) if variant == "simp" else branch.forward_sequence(x)
        assert torch.equal(out0, torch.zeros_like(out0))

        target = torch.randn_like(out0)
        ((out0 - target) ** 2).mean().backward()
        assert branch.o_proj.weight.grad is not None
        assert branch.o_proj.weight.grad.abs().max() > 0

        # Step 1: after o_proj moves off zero, all branch parameters receive gradients.
        with torch.no_grad():
            branch.o_proj.weight.add_(-0.1 * branch.o_proj.weight.grad)
        branch.zero_grad(set_to_none=True)
        x_step1 = x.detach().clone().requires_grad_(True)
        out1 = (
            branch.forward_sequence(x_step1, pos)
            if variant == "simp"
            else branch.forward_sequence(x_step1)
        )
        ((out1 - target) ** 2).mean().backward()
        assert x_step1.grad is not None and x_step1.grad.abs().max() > 0
        for name, param in branch.named_parameters():
            assert param.grad is not None, f"{variant}.{name} missing grad"
            assert param.grad.abs().max() > 0, f"{variant}.{name} has zero grad"


def test_tp_sharding_parity_cpu() -> None:
    torch.manual_seed(42)
    H = 64
    B, T = 2, 12

    for variant in ("simp", "triadic"):
        cfg = Qwen38MixerConfig(
            variant=variant,
            backend="reference",
            hidden_size=H,
            short_window=4,
            long_window=16,
            simplicial_query_heads=24,
            simplicial_kv_heads=8,
            triadic_query_heads=8,
            triadic_kv_heads=8,
            triadic_feature_dim=8,
        )
        cls = SimplicialShortBranch if variant == "simp" else TriadicGDNBranch
        full = cls(cfg, tp_rank=0, tp_size=1, dtype=torch.float32)
        with torch.no_grad():
            nn.init.normal_(full.o_proj.weight, std=0.05)
            for mod in full.modules():
                if hasattr(mod, "weight") and mod.weight.ndim == 1:
                    nn.init.normal_(mod.weight, std=0.05)

        ranks = [cls(cfg, tp_rank=r, tp_size=8, dtype=torch.float32) for r in range(8)]
        full_sd = full.state_dict()
        for rank_mod in ranks:
            rank_mod.load_from_full_state_dict(full_sd)

        x = torch.randn(B, T, H, dtype=torch.float32)
        pos = torch.arange(T).unsqueeze(0).expand(B, -1)
        if variant == "simp":
            y_full = full.forward_sequence(x, pos)
            y_tp = sum(r.forward_sequence(x, pos) for r in ranks)
        else:
            y_full = full.forward_sequence(x)
            y_tp = sum(r.forward_sequence(x) for r in ranks)

        torch.testing.assert_close(y_tp, y_full, atol=2e-2, rtol=2e-2)


def test_grouped_swiglu_experts_cpu_fallback_and_empty() -> None:
    torch.manual_seed(7)
    x = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
    w13 = torch.randn(8, 24, 32, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(8, 32, 12, dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, 8, (16, 3), dtype=torch.long)
    weights = torch.softmax(torch.randn(16, 3), dim=-1).requires_grad_(True)

    y = grouped_swiglu_experts(x, w13, w2, idx, weights)
    y_ref = _reference_experts_loop(x, w13, w2, idx, weights)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)

    empty_x = torch.zeros(0, 32, dtype=torch.float32, requires_grad=True)
    empty_idx = torch.zeros(0, 3, dtype=torch.long)
    empty_w = torch.zeros(0, 3, dtype=torch.float32)
    empty_y = grouped_swiglu_experts(empty_x, w13, w2, empty_idx, empty_w)
    assert empty_y.shape == (0, 32)


def test_attach_qwen38_branches_preserves_native_and_step0() -> None:
    class _DummySelfAttn(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.p = nn.Linear(h, h, bias=False)

        def forward(self, hidden_states: torch.Tensor, **kwargs):
            return self.p(hidden_states), None

    class _DummyGDN(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.p = nn.Linear(h, h, bias=False)

        def forward(self, hidden_states: torch.Tensor, **kwargs):
            return self.p(hidden_states)

    class _DummyLayer(nn.Module):
        def __init__(self, layer_type: str, h: int) -> None:
            super().__init__()
            self.layer_type = layer_type
            self.mlp = nn.Linear(h, h, bias=False)
            if layer_type == "linear_attention":
                self.linear_attn = _DummyGDN(h)
            else:
                self.self_attn = _DummySelfAttn(h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.layer_type == "linear_attention":
                h = self.linear_attn(x)
            else:
                h, _ = self.self_attn(x)
            return x + self.mlp(h)

    class _DummyTextModel(nn.Module):
        def __init__(self, h: int = 64) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [_DummyLayer("linear_attention" if i % 4 != 3 else "full_attention", h) for i in range(8)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(11)
    base = _DummyTextModel()
    x = torch.randn(1, 10, 64)
    y_base = base(x)

    simp_model = _DummyTextModel()
    simp_model.load_state_dict(base.state_dict())
    cfg_simp = Qwen38MixerConfig(
        variant="simp",
        backend="reference",
        hidden_size=64,
        short_window=4,
        long_window=16,
        simplicial_query_heads=8,
        simplicial_kv_heads=4,
    )
    attached_simp = attach_qwen38_branches(simp_model, cfg_simp, dtype=torch.float32)
    assert set(attached_simp.keys()) == {3, 7}
    torch.testing.assert_close(simp_model(x), y_base, atol=0.0, rtol=0.0)

    tri_model = _DummyTextModel()
    tri_model.load_state_dict(base.state_dict())
    cfg_tri = Qwen38MixerConfig(
        variant="triadic",
        backend="reference",
        hidden_size=64,
        triadic_query_heads=8,
        triadic_kv_heads=4,
        triadic_feature_dim=8,
    )
    attached_tri = attach_qwen38_branches(tri_model, cfg_tri, dtype=torch.float32)
    assert set(attached_tri.keys()) == {0, 1, 2, 4, 5, 6}
    torch.testing.assert_close(tri_model(x), y_base, atol=0.0, rtol=0.0)


def test_param_breakdown_and_flops_and_mfu() -> None:
    normal_cfg = Qwen38MixerConfig(variant="normal")
    simp_cfg = Qwen38MixerConfig(variant="simp", short_window=4)
    triadic_cfg = Qwen38MixerConfig(variant="triadic", triadic_feature_dim=8)

    p_norm = qwen38_param_breakdown(normal_cfg)
    p_simp = qwen38_param_breakdown(simp_cfg)
    p_tri = qwen38_param_breakdown(triadic_cfg)

    assert p_norm["param_delta"] == 0
    assert p_norm["ffn_param_delta"] == 0
    assert p_simp["ffn_param_delta"] == 0
    assert p_tri["ffn_param_delta"] == 0
    assert p_simp["param_delta"] == 12 * branch_params_per_layer(simp_cfg) > 0
    assert p_tri["param_delta"] == 36 * branch_params_per_layer(triadic_cfg) > 0

    flops = qwen38_useful_flops_per_token(simp_cfg, seq_len=2048)
    assert flops["train_fwd_bwd_flops_per_token"] == pytest.approx(3.0 * flops["forward_flops_per_token"])
    assert flops["b300_peak_flops_per_gpu"] == B300_BF16_PEAK_FLOPS

    mfu = compute_b300_mfu(100_000, 10.0, simp_cfg, num_gpus=8, seq_len=2048, is_training=True)
    assert 0.0 < mfu < 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TileLang & grouped_mm kernels")
def test_cuda_tilelang_branches_and_grouped_experts() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda:0")

    # 1. Grouped SwiGLU MoE forward & backward vs loop reference
    x = (torch.randn(32, 256, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w13 = (torch.randn(16, 256, 256, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    w2 = (torch.randn(16, 256, 128, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    logits = torch.randn(32, 16, device=device)
    w_raw, idx = torch.topk(torch.softmax(logits, dim=-1), k=4, dim=-1)
    w = w_raw.bfloat16().detach().requires_grad_(True)

    x_ref = x.detach().clone().requires_grad_(True)
    w13_ref = w13.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    out_fast = grouped_swiglu_experts(x, w13, w2, idx, w)
    out_ref = _reference_experts_loop(x_ref, w13_ref, w2_ref, idx, w_ref)
    torch.testing.assert_close(out_fast, out_ref, atol=3e-2, rtol=3e-2)

    grad_out = torch.randn_like(out_fast) * 0.1
    out_fast.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(w13.grad, w13_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(w2.grad, w2_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=5e-2, rtol=5e-2)

    # 2. SimplicialShortBranch CUDA TileLang sequence vs reference + paged prefill/decode
    cfg_simp = Qwen38MixerConfig(
        variant="simp",
        backend="tilelang",
        hidden_size=256,
        short_window=4,
        long_window=64,
        simplicial_query_heads=8,
        simplicial_kv_heads=4,
        simplicial_kernel="virtual",
    )
    simp_tl = SimplicialShortBranch(cfg_simp, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        nn.init.normal_(simp_tl.o_proj.weight, std=0.05)
    simp_ref = SimplicialShortBranch(
        Qwen38MixerConfig(
            variant="simp",
            backend="reference",
            hidden_size=256,
            short_window=4,
            long_window=64,
            simplicial_query_heads=8,
            simplicial_kv_heads=4,
        ),
        dtype=torch.bfloat16,
    ).to(device)
    simp_ref.load_state_dict(simp_tl.state_dict())

    xs = torch.randn(1, 32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.arange(32, device=device).unsqueeze(0)
    y_tl = simp_tl.forward_sequence(xs, pos)
    y_ref = simp_ref.forward_sequence(xs, pos)
    torch.testing.assert_close(y_tl, y_ref, atol=3e-2, rtol=3e-2)
    y_tl.sum().backward()
    assert simp_tl.q_gate_proj.weight.grad is not None and simp_tl.q_gate_proj.weight.grad.abs().max() > 0

    # Paged prefill (31 tokens) + 1 decode step equivalence
    block_size = 16
    short_cache = torch.zeros(2, 4, block_size, 4, 128, device=device, dtype=torch.bfloat16)
    long_cache = torch.zeros_like(short_cache)
    block_table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    x_prefill = xs[0, :31]
    y_prefill = simp_tl.forward_paged(
        x_prefill,
        torch.arange(31, device=device),
        short_cache,
        long_cache,
        torch.arange(31, device=device, dtype=torch.int64),
        block_table,
        torch.zeros(31, device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 31], device=device, dtype=torch.int32),
    )
    y_decode = simp_tl.forward_paged(
        xs[0, 31:32],
        torch.tensor([31], device=device),
        short_cache,
        long_cache,
        torch.tensor([31], device=device, dtype=torch.int64),
        block_table,
        torch.zeros(1, device=device, dtype=torch.int32),
    )
    torch.testing.assert_close(
        torch.cat([y_prefill, y_decode], dim=0),
        y_tl[0],
        atol=3e-2,
        rtol=3e-2,
    )

    # 3. TriadicGDNBranch CUDA TileLang sequence vs reference + ragged prefill/decode
    cfg_tri = Qwen38MixerConfig(
        variant="triadic",
        backend="tilelang",
        hidden_size=256,
        triadic_query_heads=8,
        triadic_kv_heads=4,
        triadic_feature_dim=8,
    )
    tri_tl = TriadicGDNBranch(cfg_tri, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        nn.init.normal_(tri_tl.o_proj.weight, std=0.05)
    tri_ref = TriadicGDNBranch(
        Qwen38MixerConfig(
            variant="triadic",
            backend="reference",
            hidden_size=256,
            triadic_query_heads=8,
            triadic_kv_heads=4,
            triadic_feature_dim=8,
        ),
        dtype=torch.bfloat16,
    ).to(device)
    tri_ref.load_state_dict(tri_tl.state_dict())

    xt = torch.randn(1, 64, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    yt_tl = tri_tl.forward_sequence(xt)
    yt_ref = tri_ref.forward_sequence(xt)
    torch.testing.assert_close(yt_tl, yt_ref, atol=3e-2, rtol=3e-2)
    yt_tl.sum().backward()
    assert tri_tl.k2_proj.weight.grad is not None and tri_tl.k2_proj.weight.grad.abs().max() > 0

    state_pool = torch.zeros(4, 4, 8, 128, 128, device=device, dtype=torch.float32)
    y_rag_pre = tri_tl.forward_ragged(
        xt[0, :63],
        state_pool,
        num_actual_tokens=63,
        num_decodes=0,
        num_prefills=1,
        prefill_query_start_loc=torch.tensor([0, 63], device=device, dtype=torch.int32),
        prefill_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False], device=device),
    )
    y_rag_dec = tri_tl.forward_ragged(
        xt[0, 63:64],
        state_pool,
        num_actual_tokens=1,
        num_decodes=1,
        num_prefills=0,
        decode_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
    )
    torch.testing.assert_close(
        torch.cat([y_rag_pre, y_rag_dec], dim=0),
        yt_tl[0],
        atol=3e-2,
        rtol=3e-2,
    )
