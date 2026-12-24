"""Distributed ZeRO-1 numerical equivalence & rank-consistency test for MasterHeadwiseMuon and MasterAdamW."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from archlab.architectures.inkling2 import load_inkling2
from archlab.optimizers.headwise_muon import MasterAdamW, MasterHeadwiseMuon


def _run_steps(opt_name: str, zero1: bool, *, ns_dtype: str = "fp32", steps: int = 3) -> tuple[list[float], list[torch.Tensor]]:
    rank = dist.get_rank()
    device = torch.device("cuda", rank % max(1, torch.cuda.device_count()))
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    model = load_inkling2("r0-loop", device=device, seed=42, ep_size=1, ep_rank=0)
    if opt_name == "headwise_muon":
        opt = MasterHeadwiseMuon(model, lr=3e-4, muon_lr=1.5e-3, ns_dtype=ns_dtype, zero1=zero1)
    else:
        opt = MasterAdamW(model, lr=3e-4, zero1=zero1)
    norms: list[float] = []
    for step in range(steps):
        opt.zero_grad()
        g_seed = torch.Generator(device="cpu").manual_seed(10000 + step * 100 + rank)
        x = torch.randint(0, 1024, (2, 128), generator=g_seed).to(device)
        out = model.model(x).last_hidden_state
        loss = (out.float() ** 2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        norm = opt.step(3e-4)
        norms.append(float(norm.item()))
    dist.barrier()
    snap = [p.detach().clone() for p in model.parameters()]
    return norms, snap


def _run_fixed_grad_steps(opt_name: str, zero1: bool, *, ns_dtype: str = "fp32", steps: int = 3) -> tuple[list[float], list[torch.Tensor]]:
    """Run multi-step optimizer updates with fixed deterministic grads to test m/v/momentum parity without MoE atomic jitter."""
    rank = dist.get_rank()
    device = torch.device("cuda", rank % max(1, torch.cuda.device_count()))
    model = load_inkling2("r0-loop", device=device, seed=42, ep_size=1, ep_rank=0)
    if opt_name == "headwise_muon":
        opt = MasterHeadwiseMuon(model, lr=3e-4, muon_lr=1.5e-3, ns_dtype=ns_dtype, zero1=zero1)
    else:
        opt = MasterAdamW(model, lr=3e-4, zero1=zero1)
    norms: list[float] = []
    for step in range(steps):
        opt.zero_grad()
        g_cpu = torch.Generator(device="cpu").manual_seed(70000 + step)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = (0.01 * torch.randn(p.shape, generator=g_cpu, dtype=torch.float32)).to(device=device, dtype=p.dtype)
        norm = opt.step(3e-4)
        norms.append(float(norm.item()))
    dist.barrier()
    snap = [p.detach().clone() for p in model.parameters()]
    return norms, snap


def _check_pair(
    opt_name: str,
    ns_dtype: str,
    norms_ref: list[float],
    snap_ref: list[torch.Tensor],
    norms_z1: list[float],
    snap_z1: list[torch.Tensor],
    *,
    tol: float,
    rel_p_tol: float,
    rank: int,
    label: str,
) -> None:
    if rank == 0:
        print(f"{label} {opt_name}({ns_dtype}) ref={norms_ref} zero1={norms_z1}", flush=True)
    for s_idx, (nr, nz) in enumerate(zip(norms_ref, norms_z1, strict=True)):
        rel = abs(nr - nz) / max(1e-6, abs(nr))
        eff_tol = 1e-5 if s_idx == 0 else tol
        assert rel < eff_tol, f"{label} {opt_name}({ns_dtype}) step {s_idx} norm mismatch on rank {rank}: {nr} vs {nz} (rel={rel})"
    sq_err = 0.0
    sq_ref = 0.0
    for i, (pr, pz) in enumerate(zip(snap_ref, snap_z1, strict=True)):
        peer = pz.clone()
        dist.broadcast(peer, src=0)
        assert torch.isfinite(pz).all(), f"{label} {opt_name}({ns_dtype}) non-finite param {i}"
        assert torch.equal(peer, pz), f"{label} {opt_name}({ns_dtype}) rank desync on rank {rank} param {i}"
        diff = pz.float() - pr.float()
        sq_err += float(diff.pow(2).sum().item())
        sq_ref += float(pr.float().pow(2).sum().item())
    global_rel = (sq_err ** 0.5) / max(1e-8, sq_ref ** 0.5)
    assert global_rel < rel_p_tol, f"{label} {opt_name}({ns_dtype}) global rel L2={global_rel}"
    if rank == 0:
        print(f"  {label} {opt_name}({ns_dtype}) global_rel_l2={global_rel:.3e} rank_sync=EXACT", flush=True)


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    world = dist.get_world_size()
    try:
        for opt_name, ns_dtype, fixed_tol, fixed_rel, step1_rel, e2e_tol, e2e_rel in (
            ("adamw", "fp32", 1e-5, 1e-5, 1e-4, 2e-2, 5e-2),
            ("headwise_muon", "fp32", 1e-5, 5e-4, 1e-4, 2e-2, 5e-2),
            ("headwise_muon", "bf16", 1e-5, 1e-3, 5e-4, 2e-2, 5e-2),
        ):
            nr_f, sr_f = _run_fixed_grad_steps(opt_name, zero1=False, ns_dtype=ns_dtype)
            nz_f, sz_f = _run_fixed_grad_steps(opt_name, zero1=True, ns_dtype=ns_dtype)
            _check_pair(opt_name, ns_dtype, nr_f, sr_f, nz_f, sz_f, tol=fixed_tol, rel_p_tol=fixed_rel, rank=rank, label="[fixed-grad]")

            nr1, sr1 = _run_steps(opt_name, zero1=False, ns_dtype=ns_dtype, steps=1)
            nz1, sz1 = _run_steps(opt_name, zero1=True, ns_dtype=ns_dtype, steps=1)
            _check_pair(opt_name, ns_dtype, nr1, sr1, nz1, sz1, tol=1e-5, rel_p_tol=step1_rel, rank=rank, label="[e2e-moe-1step]")

            nr, sr = _run_steps(opt_name, zero1=False, ns_dtype=ns_dtype, steps=3)
            nz, sz = _run_steps(opt_name, zero1=True, ns_dtype=ns_dtype, steps=3)
            _check_pair(opt_name, ns_dtype, nr, sr, nz, sz, tol=e2e_tol, rel_p_tol=e2e_rel, rank=rank, label="[e2e-moe-3step]")
        if rank == 0:
            print(f"PASS test_zero1_dist world={world}", flush=True)
    finally:
        dist.destroy_process_group()


def test_zero1_dist_pytest() -> None:
    """Skip under non-torchrun pytest; invoked directly via torchrun on GPU nodes."""
    if not dist.is_available() or not dist.is_initialized():
        import pytest

        pytest.skip("Run via python -m torch.distributed.run --nproc_per_node=2/8 tests/optimizers/test_zero1_dist.py")


if __name__ == "__main__":
    main()
