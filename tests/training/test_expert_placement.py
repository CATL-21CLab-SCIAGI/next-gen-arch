import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from archlab.architectures.components import SparseMoeBlock, update_router_biases
from archlab.training import pretrain
from archlab.training.expert_placement import (
    FORMAT,
    SHARD_FORMAT,
    load_shard_and_layout,
    placement_digest,
    redistribute,
    validate_layout,
)


def _layout(order):
    layout = {"format": FORMAT, "world_size": 2, "physical_to_logical": [order]}
    return {**layout, "sha256": placement_digest(layout)}


def _model(rank, world, device, experts=16):
    model = nn.Module()
    model.model = nn.Module()
    layer = nn.Module()
    block = SparseMoeBlock(256, experts, 256, 4, ep_size=world, ep_rank=rank).to(device)
    layer.mlp = block
    model.model.layers = nn.ModuleList([layer])
    block.quant_mode = "nvfp4-4bit"
    block.use_sr = False
    with torch.no_grad():
        torch.manual_seed(32)
        block.gate.weight.normal_(0, .035)
        torch.manual_seed(198 + rank)
        for weight in (block.gate_up_proj, block.down_proj):
            weight.data = torch.empty_like(weight, dtype=torch.bfloat16).normal_(0, .04)
    return model


def test_layout_validation():
    model = _model(0, 2, "cpu")
    order = [*range(0, 16, 2), *range(1, 16, 2)]
    valid = _layout(order)
    validate_layout(valid, model, 2, 0)
    for change, match in [
        ({"sha256": "0" * 64}, "checksum"),
        ({"world_size": 8}, "world size"),
        ({"physical_to_logical": []}, "layer count"),
        ({"physical_to_logical": [order[:-1] + [0]]}, "permutation"),
        ({"physical_to_logical": [[False] + order[1:]]}, "permutation"),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_layout({**valid, **change}, model, 2, 0)


def test_qualified_mini_layout_is_pinned():
    path = Path(__file__).resolve().parents[2] / "recipes/pretrain/inkling2_mini_ep8_placement_v1.json"
    layout = json.loads(path.read_text())
    assert layout["sha256"] == placement_digest(layout) == "8332313bf6642405551128e54645edc8191ea1e751e9c025764d1f1111b9d06f"
    assert layout["world_size"] == 8 and len(layout["physical_to_logical"]) == 24
    assert all(sorted(row) == list(range(128)) for row in layout["physical_to_logical"])


def test_resume_rejects_changed_world_and_truncated_metadata(tmp_path):
    path = tmp_path / "state_rank0.pt"
    for fields, failure in [
        ({"step": 7, "rank": 0, "world": 2}, "world size"),
        ({"step": 7, "rank": 0, "world": 1, "format": SHARD_FORMAT}, "expert_placement"),
        ({"step": "bad-step", "rank": 0, "world": 1}, "invalid literal"),
    ]:
        torch.save(fields, path)
        with pytest.raises(ValueError, match=failure):
            load_shard_and_layout(str(path), None, None, 0, 1)


def _step(model, optimizer, x, target):
    block = model.model.layers[0].mlp
    optimizer.zero_grad()
    x = x.detach().requires_grad_()
    y = block(x)
    y.backward(target)
    dist.all_reduce(block.gate.weight.grad)
    block.gate.weight.grad.div_(dist.get_world_size())
    norm = optimizer.step()
    update_router_biases(model)
    return y.detach(), x.grad, norm


def _assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_exact(a, b)
    else:
        assert left == right


def _worker(rank, work):
    world = 2
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=(work / "rendezvous").as_uri(), rank=rank, world_size=world)
    try:
        args = pretrain.build_parser().parse_args(["--arch", "inkling2", "--preset", "inkling-2-mini"])
        order = [*range(0, 16, 2), *range(1, 16, 2)]
        inverse = [order.index(i) for i in range(16)]
        placed_args = copy.copy(args)
        placed_args.expert_placement = str(work / "layout.json")
        canonical = _model(rank, world, device)
        placed = _model(rank, world, device)
        first, step, default = pretrain._prepare_training_state(canonical, args, rank, world)
        assert step == 0 and default is None
        second, step, layout = pretrain._prepare_training_state(placed, placed_args, rank, world)
        assert step == 0 and layout == _layout(order)
        torch.manual_seed(53 + rank)
        x = torch.randn((1, 256, 256), device=device, dtype=torch.bfloat16)
        target = torch.randn_like(x)
        canonical_values = _step(canonical, first, x, target)
        placed_values = _step(placed, second, x, target)
        for left, right in zip(canonical_values, placed_values, strict=True):
            assert (left.float() - right.float()).norm() <= .02 * left.float().norm()
        for name, weight in canonical.named_parameters():
            actual = placed.get_parameter(name)
            if getattr(weight, "_is_ep_expert", False):
                actual = redistribute(actual, inverse, rank, world)
            torch.testing.assert_close(weight, actual, rtol=0, atol=0)
        # An isolated temporary fixture exercises the production shard writer without publishing a model.
        with patch.object(pretrain, "verify_oss_mount"):
            directory = pretrain._save_checkpoint(work, 1, rank, world, placed, second, placed_args, layout)
        resume = copy.copy(args)
        resume.ckpt_load = str(directory)
        restored = _model(rank, world, device)
        optimizer, step, recovered = pretrain._prepare_training_state(restored, resume, rank, world)
        assert step == 1 and recovered == layout
        _assert_exact(placed.state_dict(), restored.state_dict())
        _assert_exact(second.state_dict(), optimizer.state_dict())
        _assert_exact(_step(placed, second, x, target), _step(restored, optimizer, x, target))
        _assert_exact(placed.state_dict(), restored.state_dict())
        _assert_exact(second.state_dict(), optimizer.state_dict())

        resume.expert_placement = "canonical"
        with pytest.raises(ValueError, match="differs from checkpoint"):
            pretrain._prepare_training_state(restored, resume, rank, world)

        # Legacy shards used canonical ordering and did not record an expert_placement field.
        legacy = work / "legacy"
        legacy.mkdir(exist_ok=True)
        payload = torch.load(directory / f"state_rank{rank}.pt", map_location="cpu", weights_only=False)
        payload.pop("expert_placement")
        torch.save(payload, legacy / f"state_rank{rank}.pt")
        resume.ckpt_load, resume.expert_placement = str(legacy), None
        with pytest.raises(ValueError, match="expert_placement"):
            pretrain._prepare_training_state(restored, resume, rank, world)
        payload.pop("format")
        payload.update(model=canonical.state_dict(), optimizer=first.state_dict())
        torch.save(payload, legacy / f"state_rank{rank}.pt")
        resume.ckpt_load = str(legacy)
        resume.expert_placement = None
        old_model = _model(rank, world, device)
        old_opt, step, old_layout = pretrain._prepare_training_state(old_model, resume, rank, world)
        assert step == 1 and old_layout is None and old_model.model.layers[0].mlp.logical_to_physical is None
        _assert_exact(old_model.state_dict(), canonical.state_dict())
        _assert_exact(old_opt.state_dict(), first.state_dict())
        resume.expert_placement = placed_args.expert_placement
        with pytest.raises(ValueError, match="differs from checkpoint"):
            pretrain._prepare_training_state(old_model, resume, rank, world)
        resume.ckpt_load = str(directory / f"state_rank{1 - rank}.pt")
        with pytest.raises(ValueError, match="rank or world size"):
            pretrain._prepare_training_state(old_model, resume, rank, world)
        # One mixed-in shard must reject the entire cohort, including the rank with a valid layout.
        resume.expert_placement = None
        resume.ckpt_load = str(directory if rank == 0 else legacy)
        with pytest.raises(ValueError, match="across ranks"):
            pretrain._prepare_training_state(old_model, resume, rank, world)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(0) != (10, 3),
                    reason="requires two B300s for native sharded NVFP4")
def test_two_rank_checkpoint_and_optimizer_continuation(tmp_path):
    order = [*range(0, 16, 2), *range(1, 16, 2)]
    (tmp_path / "layout.json").write_text(json.dumps(_layout(order)))
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
