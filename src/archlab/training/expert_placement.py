"""Versioned physical expert layouts for rank-sharded native pretraining checkpoints."""

import hashlib
import json
import pickle
from pathlib import Path

import torch
import torch.distributed as dist

from archlab.architectures.components import SparseMoeBlock


FORMAT = "archlab-expert-placement-v1"
SHARD_FORMAT = "archlab-native-rank-shard-v2"


def placement_digest(layout: dict) -> str:
    fields = {k: layout[k] for k in ("format", "world_size", "physical_to_logical")}
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_layout(layout: dict, model, world: int, rank: int) -> None:
    if not isinstance(layout, dict) or layout.get("format") != FORMAT:
        raise ValueError("unknown expert placement format")
    if type(layout.get("world_size")) is not int or layout["world_size"] != world or world < 2:
        raise ValueError("expert placement requires the recorded EP world size")
    layers = getattr(getattr(model, "model", None), "layers", ())
    orders = layout.get("physical_to_logical")
    if not isinstance(orders, list) or not layers or len(orders) != len(layers):
        raise ValueError("expert placement layer count differs from model")
    for layer, order in zip(layers, orders, strict=True):
        block = getattr(layer, "mlp", None)
        if not isinstance(block, SparseMoeBlock) or block.ep_size != world or block.ep_rank != rank:
            raise ValueError("expert placement requires a native expert-parallel MoE in each layer")
        if (not isinstance(order, list) or len(order) != block.num_experts
                or any(type(i) is not int for i in order) or sorted(order) != list(range(block.num_experts))):
            raise ValueError("each physical expert layout must be a complete permutation")
    if layout.get("sha256") != placement_digest(layout):
        raise ValueError("expert placement checksum mismatch")


def load_shard_and_layout(checkpoint: str, requested: str | None, model, rank: int, world: int):
    """Reach agreement on the layout and step before any rank changes a shard."""
    if not checkpoint and requested in (None, "canonical"):
        return None, None
    state, layout, step, error = None, None, None, None
    try:
        if checkpoint:
            path = Path(checkpoint)
            state = torch.load(path / f"state_rank{rank}.pt" if path.is_dir() else path,
                               map_location="cpu", weights_only=False)
            if state["rank"] != rank or state["world"] != world:
                raise ValueError("checkpoint shard rank or world size differs from current process")
            if "format" in state and state["format"] != SHARD_FORMAT:
                raise ValueError("unknown native checkpoint shard format")
            if "format" in state:
                layout = state["expert_placement"]
            elif "expert_placement" in state:
                raise ValueError("unversioned checkpoint contains expert placement")
            step = int(state["step"])
            if layout is not None:
                validate_layout(layout, model, world, rank)
        if requested is not None:
            desired = None
            if requested != "canonical":
                desired = json.loads(Path(requested).read_text())
                validate_layout(desired, model, world, rank)
            if state is not None and (desired or {}).get("sha256") != (layout or {}).get("sha256"):
                raise ValueError("requested expert placement differs from checkpoint")
            layout = desired
    except (OSError, RuntimeError, EOFError, KeyError, TypeError, ValueError, pickle.UnpicklingError) as exc:
        error = str(exc)
    report = (error, layout["sha256"] if layout is not None and error is None else None, step)
    reports = [report]
    if world > 1:
        reports = [None] * world
        dist.all_gather_object(reports, report)
    for failure, _, _ in reports:
        if failure is not None:
            raise ValueError(f"invalid training shard or expert placement: {failure}")
    if len(set(reports)) != 1:
        raise ValueError("checkpoint step or expert placement differs across ranks")
    return state, layout


def redistribute(weight: torch.Tensor, order: list[int], rank: int, world: int) -> torch.Tensor:
    """Move a rank's contiguous canonical expert shard into physical slot order."""
    local = len(order) // world
    physical = {logical: slot for slot, logical in enumerate(order)}
    send_ids = sorted(range(rank * local, (rank + 1) * local), key=physical.__getitem__)
    recv_ids = order[rank * local:(rank + 1) * local]
    # Split by destination for send and source for receive. Both preserve physical slot order.
    send_splits = [sum(physical[i] // local == peer for i in send_ids) for peer in range(world)]
    recv_splits = [sum(i // local == peer for i in recv_ids) for peer in range(world)]
    wire_ids = sorted(recv_ids, key=lambda i: i // local)
    send = weight.index_select(0, torch.tensor([i % local for i in send_ids], device=weight.device))
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, output_split_sizes=recv_splits, input_split_sizes=send_splits)
    return recv.index_select(0, torch.tensor([wire_ids.index(i) for i in recv_ids], device=weight.device))


@torch.no_grad()
def apply_layout(model, layout: dict, *, fresh_weights: bool) -> None:
    for layer, order in zip(model.model.layers, layout["physical_to_logical"], strict=True):
        block = layer.mlp
        if fresh_weights:
            for weight in (block.gate_up_proj, block.down_proj):
                weight.copy_(redistribute(weight, order, block.ep_rank, block.ep_size))
        block.logical_to_physical = torch.tensor(order, device=block.gate_up_proj.device).argsort()
