"""Unit tests for `orthogonalized_direction`, `HeadwiseMuon`, `MasterAdamW`, and `MasterHeadwiseMuon`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from archlab.architectures.components import current_optim_step_version
from archlab.optimizers import (
    HeadwiseMuon,
    MasterAdamW,
    MasterHeadwiseMuon,
    orthogonalized_direction,
)
from archlab.optimizers.headwise_muon import _clip_master_grads


def test_orthogonalized_direction_shapes_and_invariants() -> None:
    torch.manual_seed(0)
    for shape in ((16, 16), (8, 32), (32, 8), (3, 12, 24)):
        g = torch.randn(shape, dtype=torch.float32)
        out = orthogonalized_direction(g)
        assert out.shape == shape
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        gram = out @ out.mT if shape[-2] <= shape[-1] else out.mT @ out
        eye = torch.eye(gram.shape[-1], dtype=torch.float32).expand_as(gram)
        assert torch.allclose(gram, eye, atol=0.35, rtol=0.25)

    zero_out = orthogonalized_direction(torch.zeros((8, 16), dtype=torch.float32))
    assert torch.equal(zero_out, torch.zeros((8, 16), dtype=torch.float32))

    with pytest.raises(ValueError):
        orthogonalized_direction(torch.randn(16, dtype=torch.float32))
    with pytest.raises(ValueError):
        orthogonalized_direction(torch.randn((8, 8), dtype=torch.bfloat16))


def test_headwise_muon_head_dim_vs_full_matrix() -> None:
    torch.manual_seed(7)
    base = torch.randn((16, 16), dtype=torch.float32)
    p_head = nn.Parameter(base.clone())
    p_full = nn.Parameter(base.clone())
    grad = torch.randn_like(base)
    p_head.grad = grad.clone()
    p_full.grad = grad.clone()

    opt = HeadwiseMuon(
        [
            {"params": [p_head], "head_dim": 4},
            {"params": [p_full], "head_dim": None},
        ],
        lr=1e-2,
        momentum=0.95,
        weight_decay=0.1,
        update_rms=0.18,
    )
    opt.step()

    assert torch.isfinite(p_head).all() and torch.isfinite(p_full).all()
    assert not torch.allclose(p_head, p_full)

    with pytest.raises(ValueError):
        HeadwiseMuon([nn.Parameter(torch.randn(10, dtype=torch.float32))])
    bad_param = nn.Parameter(torch.randn((10, 8), dtype=torch.float32))
    with pytest.raises(ValueError):
        HeadwiseMuon([{"params": [bad_param], "head_dim": 4}])


def test_master_adamw_parity_and_checkpoint() -> None:
    torch.manual_seed(11)
    lin = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    opt = MasterAdamW(lin, lr=1e-3, weight_decay=0.05)
    v0 = current_optim_step_version()
    x = torch.randn((4, 16), dtype=torch.bfloat16)
    loss = lin(x).float().pow(2).mean()
    loss.backward()
    before = lin.weight.detach().clone()
    norm = opt.step()
    assert current_optim_step_version() == v0 + 1
    assert torch.isfinite(norm)
    assert not torch.equal(lin.weight, before)
    assert torch.allclose(lin.weight.float(), opt.masters[0].to(torch.bfloat16).float())

    snap = opt.state_dict()
    lin(x).float().pow(2).mean().backward()
    opt.step()
    opt.load_state_dict(snap)
    assert torch.equal(lin.weight.float(), opt.masters[0].to(torch.bfloat16).float())


def test_master_adamw_accumulates_bf16_microbatch_gradients_in_fp32() -> None:
    parameter = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = MasterAdamW([parameter], accumulate_fp32=True, grad_clip=0.0)
    for coefficient in (1.0, 0.001, -1.0):
        (parameter * coefficient).sum().backward()
    assert parameter.grad is None
    expected = (1.0 + torch.tensor(0.001, dtype=torch.bfloat16).float()) - 1.0
    torch.testing.assert_close(optimizer.masters[0].grad, expected.expand_as(parameter))
    assert optimizer.step().item() == pytest.approx(expected.item())
    optimizer.zero_grad()
    assert optimizer.masters[0].grad is None


def test_master_headwise_muon_partition_lr_and_experts() -> None:
    class MockTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"head_dim": 32})()
            self.embed_tokens = nn.Embedding(128, 64)
            self.qkv_proj = nn.Linear(64, 192, bias=False)
            self.o_proj = nn.Linear(64, 64, bias=False)
            self.down_proj = nn.Linear(128, 64, bias=False)
            self.router = nn.Linear(64, 8, bias=False)
            self.norm_scale = nn.Parameter(torch.ones(64))
            self.experts = nn.Parameter(torch.randn(4, 128, 64) * 0.02)
            self.experts._is_ep_expert = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(x)
            h = self.o_proj(self.qkv_proj(h)[..., :64])
            h = h + self.down_proj(torch.relu(torch.cat([h, h], dim=-1)))
            r = self.router(h).mean(dim=-1, keepdim=True)
            e = (self.experts[0].t()[:64, :64]).mean()
            return (h * self.norm_scale + r + e).pow(2).mean()

    model = MockTrunk()
    opt_default = MasterHeadwiseMuon(model, lr=1e-4, muon_lr=5e-4, muon_experts=False)
    meta_default = opt_default.metadata()
    assert meta_default["muon_headwise_tensors"] == 1  # qkv_proj (192 % 32 == 0)
    assert meta_default["muon_full_tensors"] == 2  # o_proj, down_proj
    assert meta_default["adamw_tensors"] == 4  # embed_tokens, router, norm_scale, experts

    opt_experts = MasterHeadwiseMuon(model, lr=1e-4, muon_lr=3e-4, muon_experts=True)
    meta_experts = opt_experts.metadata()
    assert meta_experts["muon_full_tensors"] == 3  # o_proj, down_proj, experts
    assert meta_experts["adamw_tensors"] == 3

    opt_experts.set_lr(2e-4)
    assert opt_experts.adam_lr == pytest.approx(2e-4)
    assert opt_experts.muon_lr == pytest.approx(6e-4)

    x = torch.randint(0, 128, (2, 16))
    opt_experts.zero_grad()
    model(x).backward()
    v0 = current_optim_step_version()
    norm = opt_experts.step()
    assert current_optim_step_version() == v0 + 1
    assert torch.isfinite(norm)

    snap = opt_experts.state_dict()
    opt_experts.load_state_dict(snap)


def test_clip_master_grads_and_no_weight_decay(monkeypatch: pytest.MonkeyPatch) -> None:
    p_ep = nn.Parameter(torch.ones((4, 4), dtype=torch.float32) * 3.0)
    p_ep._is_ep_expert = True
    p_rep = nn.Parameter(torch.ones((4, 4), dtype=torch.float32) * 2.0)
    p_rep._no_weight_decay = True

    m_ep = nn.Parameter(p_ep.detach().clone())
    m_rep = nn.Parameter(p_rep.detach().clone())
    m_ep.grad = torch.ones_like(m_ep) * 5.0
    m_rep.grad = torch.ones_like(m_rep) * 5.0

    # Non-EP path (grad_clip=1.0 and grad_clip=0.0)
    m_ep_data0 = m_ep.data.clone()
    norm0 = _clip_master_grads([p_ep, p_rep], [m_ep, m_rep], has_ep=False, grad_clip=0.0)
    assert float(norm0) > 1.0
    assert torch.equal(m_ep.data, m_ep_data0)
    assert torch.equal(m_ep.grad, torch.ones_like(m_ep) * 5.0)

    # EP multi-rank path (monkeypatched world_size=2)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None: tensor.mul_(2.0))

    m_ep_before = m_ep.data.clone()
    m_rep_before = m_rep.data.clone()
    norm_ep = _clip_master_grads([p_ep, p_rep], [m_ep, m_rep], has_ep=True, grad_clip=1.0)
    expected_unclipped = (16 * 25.0 + 2 * 16 * 25.0) ** 0.5
    assert float(norm_ep) == pytest.approx(expected_unclipped, rel=1e-5)
    # Masters must NEVER be mutated by gradient clipping; only .grad is scaled.
    assert torch.equal(m_ep.data, m_ep_before)
    assert torch.equal(m_rep.data, m_rep_before)
    expected_scale = 1.0 / expected_unclipped
    assert torch.allclose(m_ep.grad, torch.full_like(m_ep.grad, 5.0 * expected_scale))
    assert torch.allclose(m_rep.grad, torch.full_like(m_rep.grad, 5.0 * expected_scale))

    # Parameter groups honor `_no_weight_decay` in MasterAdamW and MasterHeadwiseMuon.
    mod = nn.Module()
    mod.decay_w = nn.Parameter(torch.randn((64, 64), dtype=torch.float32))
    mod.no_decay_v = nn.Parameter(torch.randn(64, dtype=torch.float32))
    mod.no_decay_v._no_weight_decay = True
    opt_a = MasterAdamW(mod, lr=1e-3, weight_decay=0.1)
    assert [g["weight_decay"] for g in opt_a.optimizer.param_groups] == [0.1, 0.0]
    opt_m = MasterHeadwiseMuon(mod, lr=1e-3, weight_decay=0.1)
    assert opt_m.adamw is not None
    assert opt_m.adamw.param_groups[0]["weight_decay"] == 0.0


def test_muon_bf16_ns_batched_and_vit_exclusion() -> None:
    torch.manual_seed(29)
    g = torch.randn((3, 64, 64), dtype=torch.float32)
    ref = orthogonalized_direction(g, ns_dtype="fp32")
    fast = orthogonalized_direction(g, ns_dtype="bf16")
    assert fast.dtype == torch.float32
    assert float((fast - ref).norm() / ref.norm().clamp_min(1e-6)) < 0.03

    # Batched multi-param HeadwiseMuon step matches single-param stepping.
    p1a = nn.Parameter(torch.randn((64, 64)))
    p2a = nn.Parameter(torch.randn((64, 64)))
    p1b = nn.Parameter(p1a.detach().clone())
    p2b = nn.Parameter(p2a.detach().clone())
    g1, g2 = torch.randn((64, 64)), torch.randn((64, 64))
    p1a.grad, p2a.grad = g1.clone(), g2.clone()
    p1b.grad, p2b.grad = g1.clone(), g2.clone()

    opt_batched = HeadwiseMuon([p1a, p2a], lr=1e-3, ns_dtype="fp32")
    opt_s1 = HeadwiseMuon([p1b], lr=1e-3, ns_dtype="fp32")
    opt_s2 = HeadwiseMuon([p2b], lr=1e-3, ns_dtype="fp32")
    opt_batched.step()
    opt_s1.step()
    opt_s2.step()
    torch.testing.assert_close(p1a, p1b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p2a, p2b, atol=1e-5, rtol=1e-5)

    # ViT parameters are excluded from Muon and scaled by vit_lr_mult.
    class MMTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Linear(64, 64, bias=False)
            self.vision_merger = nn.Linear(64, 64, bias=False)
            self.qkv_proj = nn.Linear(64, 192, bias=False)
            self.o_proj = nn.Linear(64, 64, bias=False)

    mm = MMTrunk()
    opt_mm = MasterHeadwiseMuon(mm, lr=1e-3, muon_lr=5e-3, vit_lr_mult=0.1, ns_dtype="bf16", head_dim=32)
    meta = opt_mm.metadata()
    assert meta["vit_adamw_tensors"] == 2
    assert meta["muon_headwise_tensors"] == 1
    assert meta["muon_full_tensors"] == 1
    lrs = [grp["lr"] for grp in opt_mm.adamw.param_groups]
    assert pytest.approx(1e-4) in lrs


def test_zero1_broadcast_and_grad_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ZeRO-1 releases BF16 grads early and broadcasts updated weights cleanly."""
    from archlab.optimizers.headwise_muon import _allgather_zero1_weights

    torch.manual_seed(3)
    p0 = nn.Parameter(torch.randn((64, 64), dtype=torch.bfloat16))
    p1 = nn.Parameter(torch.randn((64, 64), dtype=torch.bfloat16))
    p1._is_non_zero = True
    rank0_copy = [p0.detach().clone(), p1.detach().clone()]
    rank1_copy = [p0.detach().clone(), p1.detach().clone()]

    # Simulate rank 0 owning p0 (updated to +2) and rank 1 owning p1 (updated to -3).
    rank0_copy[0].data.fill_(2.0)
    rank1_copy[1].data.fill_(-3.0)
    owners = [0, 1]

    shared_buf = {}

    def fake_broadcast_r0(tensor, src=0):
        shared_buf[src] = tensor.clone()

    def fake_broadcast_r1(tensor, src=0):
        if src == 0:
            tensor.copy_(shared_buf[0])
        else:
            shared_buf[1] = tensor.clone()

    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast_r0)
    _allgather_zero1_weights(rank0_copy, owners, 0, 2)
    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast_r1)
    _allgather_zero1_weights(rank1_copy, owners, 1, 2)
    # Round 2 so rank 0 receives rank 1's broadcast:
    monkeypatch.setattr(torch.distributed, "broadcast", lambda t, src=0: t.copy_(shared_buf[src]) if src == 1 else None)
    _allgather_zero1_weights(rank0_copy, owners, 0, 2)

    assert torch.equal(rank0_copy[0], rank1_copy[0])
    assert torch.equal(rank0_copy[1], rank1_copy[1])
    assert torch.all(rank1_copy[0] == 2.0)
    assert torch.all(rank0_copy[1] == -3.0)

    # Verify ZeRO-1 MasterHeadwiseMuon clears p.grad right after _cast_grads_to_masters.
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, op=None: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda t, src=0: None)

    m = nn.Sequential(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16))
    opt = MasterHeadwiseMuon(m, lr=1e-3, zero1=True)
    m[0].weight.grad = torch.ones_like(m[0].weight)
    opt.step()
    assert m[0].weight.grad is None
