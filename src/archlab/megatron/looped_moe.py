"""Read TrainNova's single-rank Megatron checkpoints into LoopedSparseMoe."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader, load
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from archlab.architectures.looped_moe import LoopedSparseMoeForCausalLM


def _checkpoint_tensors(model: LoopedSparseMoeForCausalLM) -> dict[str, torch.Tensor]:
    trunk = model.model
    tensors = {
        "embedding.word_embeddings.weight": trunk.embed_tokens.weight.detach(),
        "decoder.final_norm.weight": trunk.norm.weight.detach(),
    }
    for index, layer in enumerate(trunk.layers):
        prefix = f"decoder.layers.{index}."
        layer_tensors = {
            "attention.linear_qkv.layer_norm_weight": layer.input_norm.weight,
            "attention.linear_qkv.weight": layer.self_attn.qkv.weight,
            "attention.linear_proj.weight": layer.self_attn.proj.weight,
        }
        mlp = layer.mlp
        if hasattr(mlp, "router"):
            layer_tensors.update({
                "ffn.pre_mlp_layernorm.weight": layer.ffn_norm.weight,
                "ffn.mlp.router.weight": mlp.router.weight,
                "ffn.mlp.shared_experts.linear_fc1.weight": mlp.shared_expert.fc1.weight,
                "ffn.mlp.shared_experts.linear_fc2.weight": mlp.shared_expert.fc2.weight,
            })
            for expert, (fc1, fc2) in enumerate(zip(mlp.gate_up_proj, mlp.down_proj, strict=True)):
                layer_tensors[f"ffn.mlp.experts.linear_fc1.weight{expert}"] = fc1
                layer_tensors[f"ffn.mlp.experts.linear_fc2.weight{expert}"] = fc2
        else:
            layer_tensors.update({
                "ffn.mlp.linear_fc1.layer_norm_weight": layer.ffn_norm.weight,
                "ffn.mlp.linear_fc1.weight": mlp.fc1.weight,
                "ffn.mlp.linear_fc2.weight": mlp.fc2.weight,
            })
        tensors.update({prefix + name: tensor.detach() for name, tensor in layer_tensors.items()})
    if trunk.loopweave is not None:
        tensors.update({f"decoder.loopweave.{name}": param.detach() for name, param in trunk.loopweave.named_parameters()})
    if trunk.visit_gains is not None:
        if trunk.visit_gains.groups == 1:
            attention, moe = trunk.visit_gains.for_visit(0, 0)
            tensors["decoder.visit_gains.shared_attention"] = attention.detach()
            tensors["decoder.visit_gains.shared_ffn"] = moe.detach()
        else:
            for group in range(trunk.visit_gains.groups):
                attention, moe = trunk.visit_gains.for_visit(group, 0)
                tensors[f"decoder.visit_gains.{group}.attention"] = attention.detach()
                tensors[f"decoder.visit_gains.{group}.moe"] = moe.detach()
    if sum(t.numel() for t in tensors.values()) != sum(p.numel() for p in model.parameters()):
        raise ValueError("TrainNova checkpoint mapping does not cover every model parameter")
    return tensors


def load_looped_moe_checkpoint(model: LoopedSparseMoeForCausalLM, path: str | Path) -> dict[str, object]:
    """Load model tensors only, validating the frozen layout before writing weights."""
    path = Path(path).resolve(strict=True)
    prefix, separator, step = path.name.partition("_")
    if prefix != "iter" or not separator or not step.isdecimal():
        raise ValueError("use the exact Megatron iter_<step> checkpoint directory")
    reader = FileSystemReader(path)
    stored = {
        key: value
        for key, value in reader.read_metadata().state_dict_metadata.items()
        if key.startswith(("embedding.", "decoder.")) and isinstance(value, TensorStorageMetadata)
    }
    tensors = _checkpoint_tensors(model)
    if tensors.keys() != stored.keys():
        missing = sorted(tensors.keys() - stored.keys())
        unexpected = sorted(stored.keys() - tensors.keys())
        raise ValueError(f"checkpoint model keys differ (missing={missing}, unexpected={unexpected})")
    for name, tensor in tensors.items():
        meta = stored[name]
        if tensor.shape != meta.size or tensor.dtype != meta.properties.dtype:
            raise ValueError(f"checkpoint shape or dtype differs for {name}")
    load(tensors, storage_reader=reader, planner=DefaultLoadPlanner(flatten_state_dict=False), no_dist=True)
    return {"format": "megatron-torch-dist", "path": str(path), "step": int(step)}
