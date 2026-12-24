"""Consolidated Limite architecture: verified snapshot loader, native model, replay/decode, head, and FLOP ledger."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
import types
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache, lru_cache, wraps
from pathlib import Path
from threading import RLock
from types import FunctionType, MethodType, ModuleType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache

from archlab.architectures.tilelang_quant import (
    RMS_EPS_BF16,
    BlockAttentionResidual,
    tl_dual_scale_add,
    tl_fused_distill_chunk,
    tl_qk_norm_rope,
    tl_rms_norm,
    tl_softcapped_swiglu,
    tl_swiglu,
    tl_xsa_gate,
)

DEFAULT_BF16_PEAK_FLOPS = float(os.environ.get("ARCHLAB_PEAK_BF16_FLOPS", "1.0e15"))
LIMITE_REVISION = "cc612bafcd4acd8445936201694c8c41aea8e479"
TILELANG_REQUIRED_VERSION = "0.1.15"

_binding_lock = RLock()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def verify_tilelang_runtime() -> dict[str, object]:
    """Verify the pinned TileLang 0.1.15 runtime and compiler shared libraries."""
    import tilelang

    expected_tree = "1cf8341470c3f7fa2d26270e810d13148e3ed945ab66a41ae43cd03d033cb0ad"
    expected_binaries = {
        "lib/libtilelang.so": "6b1d4267e5f46af4c21a97c5fd7dc3153423eafaad0bbc888c85a904752480ad",
        "lib/libtvm_compiler.so": "0df6c9f287f29ab42b29819dc84fb5a58772063fad502911ae8580a47c88bdcb",
        "lib/libtvm_runtime.so": "5fc2066d0456ca24fe7001d3358745fcf302104844e647108bca639236293f0f",
        "lib/tilelang_cython_wrapper.abi3.so": "cfaa52e9736c408b8d9684d5add4ca58617902ae8adb918105350920c55431a5",
    }
    root = Path(tilelang.__file__).resolve().parent
    files = {str(p.relative_to(root)): _file_sha256(p) for p in sorted(root.rglob("*.py"))}
    tree = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    binaries = {name: _file_sha256(root / name) for name in expected_binaries}
    if (
        tilelang.__version__ != TILELANG_REQUIRED_VERSION
        or tree != expected_tree
        or binaries != expected_binaries
    ):
        raise RuntimeError("TileLang compiler pin mismatch; use the verified TileLang 0.1.15 runtime")
    return {
        "version": TILELANG_REQUIRED_VERSION,
        "python_source_tree_sha256": tree,
        "compiler_binaries_sha256": binaries,
        "attention_backend": "tilelang",
    }


# ---------------------------------------------------------------------------
# Native function binding & verified publisher loader
# ---------------------------------------------------------------------------


def bind_native_forward(forward, replacements, tag, *, owned_namespace=False):
    """Copy a publisher namespace while retaining unchanged function bytecode."""
    if not isinstance(owned_namespace, bool):
        raise ValueError("owned_namespace must be a boolean")
    with _binding_lock:
        return _cached_bind_native_forward(forward, replacements, tag, owned_namespace)


@cache
def _cached_bind_native_forward(forward, replacements, tag, owned_namespace):
    namespace = dict(forward.__globals__)
    namespace.update(replacements)
    suffix = f"__archlab_{tag}"
    code = forward.__code__.replace(
        co_name=forward.__name__ + suffix,
        co_qualname=forward.__qualname__ + suffix,
    )
    owner = None
    if owned_namespace:
        name = f"_archlab_native_binding_{id(code):x}"
        if name in sys.modules:
            raise RuntimeError("private native binding namespace already exists")
        if "_archlab_bound_forward" in namespace:
            raise ValueError("publisher namespace contains reserved binding name")
        owner = ModuleType(name)
        owner.__dict__.update(namespace)
        owner.__dict__.update(__name__=name, __package__="", __spec__=None, __loader__=None)
        namespace = owner.__dict__
    bound = FunctionType(
        code, namespace, forward.__name__, forward.__defaults__, forward.__closure__
    )
    bound.__kwdefaults__ = forward.__kwdefaults__
    if owner is not None:
        bound.__module__ = owner.__name__
        owner.__dict__["_archlab_bound_forward"] = bound
        sys.modules[owner.__name__] = owner
    return bound


def _clear_binding_cache():
    with _binding_lock:
        _cached_bind_native_forward.cache_clear()


bind_native_forward.cache_clear = _clear_binding_cache
bind_native_forward.cache_info = _cached_bind_native_forward.cache_info


def upstream_classes(snapshot):
    """Load the verified, unmodified upstream Limite implementation as a package."""
    snapshot = Path(snapshot).resolve()
    receipt = json.loads((snapshot / "DOWNLOAD_VERIFIED.json").read_text())
    if receipt["repo"] not in {"paradigma-inc/limite-1b-base", "paradigma-inc/limite-1b-violetto"}:
        raise ValueError("expected a verified Limite base or Violetto actor snapshot")
    for spec in receipt["files"]:
        if spec["path"].endswith((".py", ".json", ".jinja")):
            if _file_sha256(snapshot / spec["path"]) != spec["sha256"]:
                raise ValueError("upstream snapshot changed")
    name = "archlab_upstream_limite_" + receipt["revision"][:12]
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(snapshot)]
        sys.modules[name] = package
    config = importlib.import_module(name + ".configuration_limite").LimiteConfig
    model = importlib.import_module(name + ".modeling_limite").LimiteForCausalLM
    return config, model


def load_model(snapshot, **kwargs):
    """Load HF LimiteForCausalLM while preserving exact mixed BF16/FP32 checkpoint dtypes."""
    from safetensors import safe_open

    config_class, model_class = upstream_classes(snapshot)
    config = config_class.from_pretrained(snapshot, local_files_only=True)
    kwargs["dtype"] = torch.bfloat16
    model = model_class.from_pretrained(snapshot, config=config, local_files_only=True, **kwargs)
    parameters = dict(model.named_parameters())
    with safe_open(
        str(Path(snapshot) / "model.safetensors"), framework="pt", device="cpu"
    ) as weights:
        for name in weights.keys():
            if weights.get_slice(name).get_dtype() == "F32":
                if name not in parameters:
                    raise ValueError("unmapped FP32 checkpoint parameter: " + name)
                parameter = parameters[name]
                parameter.data = weights.get_tensor(name).to(parameter.device)
    model.train(model.training)
    return model


# ---------------------------------------------------------------------------
# Checkpoint-exact native Limite model & hybrid inference cache
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Gain-free RMS norm with PyTorch's dtype-dependent default epsilon."""
    return F.rms_norm(x, (x.size(-1),))


def _fp32_parameter(*shape: int, initial: float = 0.0) -> nn.Parameter:
    return nn.Parameter(torch.full(shape, initial, dtype=torch.float32))


def apply_rotary(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    paired = x.view(*x.shape[:-1], x.shape[-1] // 2, 2).flip(-1).view(x.shape)
    return cosine * x + sine * paired


class NativeLimiteConfig(SimpleNamespace):
    @classmethod
    def from_pretrained(cls, snapshot, **_kwargs):
        values = json.loads((Path(snapshot) / "config.json").read_text())
        values["_serialized_sliding_window"] = values["sliding_window"]
        values["sliding_window"] += 1
        values.setdefault("attention_dropout", 0.0)
        values.setdefault("use_tilelang_fused_ops", False)
        values.setdefault("qk_norm_mode", "rmsnorm")
        values.setdefault("qk_l2_clip_threshold", 8.0)
        values.setdefault("mlp_activation", "swiglu")
        values.setdefault("mlp_softcap", 30.0)
        values.setdefault("block_attn_res", False)
        values.setdefault("block_attn_res_interval", 8)
        values.update(use_cache=False, use_return_dict=True, _attn_implementation="sdpa")
        values["layer_types"] = [
            "full_attention" if i in values["global_layers"] else "sliding_attention"
            for i in range(values["num_hidden_layers"])
        ]
        return cls(**values)

    def tap_indices(self, layer_idx: int):
        return self.mudd_tap_idx.get(str(layer_idx))

    def is_global_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.global_layers

    def to_dict(self) -> dict[str, object]:
        out = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        if hasattr(self, "_serialized_sliding_window"):
            out["sliding_window"] = self._serialized_sliding_window
        return out


def native_sdpa_oracle(module, query, key, value, mask, *, scaling, **_kwargs):
    n = query.shape[-2]
    positions = torch.arange(n, device=query.device)
    age = positions[:, None] - positions[None, :]
    allowed = age >= 0
    if not module.is_global:
        allowed = allowed & (age < module.window_span)
    result = F.scaled_dot_product_attention(
        query, key, value, attn_mask=allowed, scale=scaling, enable_gqa=True
    )
    return result.transpose(1, 2).contiguous(), None


class _NativeAttentionInterface:
    def get_interface(self, _name, _fallback):
        return native_sdpa_oracle


ALL_ATTENTION_FUNCTIONS = _NativeAttentionInterface()
eager_attention_forward = native_sdpa_oracle


def _rms_norm_cfg(hidden_states: torch.Tensor, use_fused: bool = False) -> torch.Tensor:
    return tl_rms_norm(hidden_states) if use_fused else rms_norm(hidden_states)


class NativeLimiteRMSNorm(nn.Module):
    def __init__(self, use_tilelang_fused_ops: bool = False):
        super().__init__()
        self.use_tilelang_fused_ops = bool(use_tilelang_fused_ops)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _rms_norm_cfg(hidden_states, self.use_tilelang_fused_ops)


class NativeLimiteRotaryEmbedding(nn.Module):
    """Checkpoint-exact rotary factors with static frequencies cached."""

    def __init__(self, config):
        super().__init__()
        self.rope_base_local = float(config.rope_base_local)
        self.rope_n_pairs = int(config.rope_n_pairs)
        self.head_dim = int(config.head_dim)
        self.register_buffer("frequency", self._build_frequency(), persistent=False)

    def _build_frequency(self, device=None):
        frequency = (1.0 / self.rope_base_local) ** torch.linspace(
            0, 1, steps=self.rope_n_pairs, dtype=torch.float32, device="cpu"
        )
        frequency = frequency.repeat_interleave(2)
        frequency = torch.cat([frequency, frequency.new_zeros(self.head_dim - frequency.numel())])
        return frequency if device is None else frequency.to(device=device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.frequency = self._build_frequency(device=self.frequency.device)
        return self

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = position_ids.to(torch.float32).unsqueeze(-1) * self.frequency
        cosine = theta.cos().to(torch.bfloat16).unsqueeze(-2)
        sine = theta.sin().to(torch.bfloat16)
        sine[..., 1::2] *= -1
        return cosine, sine.unsqueeze(-2)


class NativeLimiteAttention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = int(config.head_dim)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.num_key_value_groups = self.num_kv_groups
        self.scaling = float(config.attention_softmax_scale)
        self.attention_dropout = float(config.attention_dropout)
        self.is_causal = True
        self.is_global = config.is_global_layer(layer_idx)
        self.window_span = None if self.is_global else int(config.sliding_window)
        self.applies_rope = not (self.is_global and bool(config.global_nope))
        self.use_tilelang_fused_ops = bool(getattr(config, "use_tilelang_fused_ops", False))
        self.qk_norm_mode = str(getattr(config, "qk_norm_mode", "rmsnorm"))
        self.qk_l2_clip_threshold = float(getattr(config, "qk_l2_clip_threshold", 8.0))
        self.has_ve = layer_idx in set(config.ve_layers)
        self.has_xsa = bool(config.xsa) and layer_idx in set(config.xsa_layers)
        self.attn_gate_channels = int(config.attn_gate_channels)
        hidden_size = int(config.hidden_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False)
        self.qkv_scale = _fp32_parameter(initial=1.0)
        self.o_scale = _fp32_parameter(initial=1.0)
        self.register_buffer("_inference_qkv_weight", None, persistent=False)
        self.register_buffer("_inference_o_weight", None, persistent=False)
        self.register_buffer("_inference_xsa_alpha", None, persistent=False)
        self.register_buffer("_inference_ve_gate", None, persistent=False)
        self.register_buffer("_inference_attn_gate", None, persistent=False)
        if self.has_xsa:
            self.xsa_alpha = _fp32_parameter(self.num_heads)
        if self.has_ve:
            self.ve_gate = _fp32_parameter(int(config.ve_stored_heads), int(config.ve_gate_channels))
        if self.attn_gate_channels:
            self.attn_gate = _fp32_parameter(self.num_heads, self.attn_gate_channels)

    @staticmethod
    def _scaled(weight, scale, dtype):
        return (scale.to(torch.float32).view(()) * weight).to(dtype)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._inference_qkv_weight = None
            self._inference_o_weight = None
            self._inference_xsa_alpha = None
            self._inference_ve_gate = None
            self._inference_attn_gate = None
        else:
            dtype = self.qkv_proj.weight.dtype
            self._inference_qkv_weight = self._scaled(
                self.qkv_proj.weight, self.qkv_scale, dtype
            ).detach()
            self._inference_o_weight = self._scaled(
                self.o_proj.weight, self.o_scale, self.o_proj.weight.dtype
            ).detach()
            if self.has_xsa:
                self._inference_xsa_alpha = torch.tanh(self.xsa_alpha.float()).detach()
            if self.has_ve:
                self._inference_ve_gate = self.ve_gate[: self.num_kv_heads].to(dtype).detach()
            if self.attn_gate_channels:
                self._inference_attn_gate = self.attn_gate.to(dtype).detach()
        return self

    def _project_qkv(self, hidden_states):
        sizes = (self.q_size, self.kv_size, self.kv_size)
        if getattr(self.qkv_proj, "_is_quantized_linear", False):
            weight = (
                self._inference_qkv_weight
                if not self.training and self._inference_qkv_weight is not None
                else self._scaled(self.qkv_proj.weight, self.qkv_scale, hidden_states.dtype)
            )
            return self.qkv_proj(hidden_states, weight).split(sizes, dim=-1)
        if not self.training and self._inference_qkv_weight is not None:
            return F.linear(hidden_states, self._inference_qkv_weight).split(sizes, dim=-1)
        dtype = hidden_states.dtype
        return F.linear(
            hidden_states, self._scaled(self.qkv_proj.weight, self.qkv_scale, dtype)
        ).split(sizes, dim=-1)

    def _apply_value_embeddings(self, hidden_states, value_embeds, value_states):
        gate_weight = (
            self._inference_ve_gate
            if not self.training and self._inference_ve_gate is not None
            else self.ve_gate[: self.num_kv_heads].to(hidden_states.dtype)
        )
        gate = float(self.config.ve_gate_scale) * torch.sigmoid(
            F.linear(hidden_states[..., : gate_weight.size(-1)], gate_weight)
        )
        return value_states + gate.unsqueeze(-1) * value_embeds.to(value_states.dtype)

    def forward(
        self,
        hidden_states,
        value_embeds,
        cosine,
        sine,
        attention_mask,
        past_key_values,
        use_cache,
        output_attentions,
    ):
        batch_size, query_length, _ = hidden_states.shape
        query_states, key_states, value_states = self._project_qkv(hidden_states)
        query_states = query_states.view(batch_size, query_length, self.num_heads, self.head_dim)
        key_states = key_states.view(batch_size, query_length, self.num_kv_heads, self.head_dim)
        value_states = value_states.view(batch_size, query_length, self.num_kv_heads, self.head_dim)
        if self.has_ve and value_embeds is not None:
            value_states = self._apply_value_embeddings(hidden_states, value_embeds, value_states)
        current_values = value_states
        if self.use_tilelang_fused_ops or self.qk_norm_mode == "rmsnorm_clip":
            clip = self.qk_l2_clip_threshold if self.qk_norm_mode == "rmsnorm_clip" else 0.0
            query_states, key_states = tl_qk_norm_rope(
                query_states,
                key_states,
                cosine,
                sine,
                apply_rope=self.applies_rope,
                clip_threshold=clip,
            )
        else:
            query_states, key_states = rms_norm(query_states), rms_norm(key_states)
            if self.applies_rope:
                query_states = apply_rotary(query_states, cosine, sine)
                key_states = apply_rotary(key_states, cosine, sine)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attention_output, probabilities = attention_interface(
            self,
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.window_span,
            output_attentions=output_attentions,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        if self.has_xsa or self.attn_gate_channels:
            gate_logits = None
            if self.attn_gate_channels:
                gate_weight = (
                    self._inference_attn_gate
                    if not self.training and self._inference_attn_gate is not None
                    else self.attn_gate.to(hidden_states.dtype)
                )
                gate_logits = F.linear(hidden_states[..., : self.attn_gate_channels], gate_weight)
            if (
                self.use_tilelang_fused_ops
                and attention_output.is_cuda
                and attention_output.dtype == torch.bfloat16
                and self.head_dim == 128
                and self.num_heads <= 32
            ):
                attention_output = tl_xsa_gate(
                    attention_output,
                    current_values if self.has_xsa else None,
                    self.xsa_alpha if self.has_xsa else None,
                    gate_logits,
                    xsa_eps=float(self.config.xsa_normalize_eps),
                    gate_scale=float(self.config.attn_gate_scale),
                )
            else:
                if self.has_xsa:
                    alpha_values = (
                        self._inference_xsa_alpha
                        if not self.training and self._inference_xsa_alpha is not None
                        else torch.tanh(self.xsa_alpha.float())
                    )
                    grouped_output = attention_output.view(
                        batch_size, query_length, self.num_kv_heads, self.num_kv_groups, self.head_dim
                    )
                    value_direction = F.normalize(
                        current_values.float(), dim=-1, eps=float(self.config.xsa_normalize_eps)
                    ).unsqueeze(3)
                    projection = (grouped_output.float() * value_direction).sum(-1, keepdim=True)
                    alpha = alpha_values.view(1, 1, self.num_kv_heads, self.num_kv_groups, 1)
                    attention_output = (
                        grouped_output - (alpha * projection * value_direction).to(grouped_output.dtype)
                    ).reshape(batch_size, query_length, self.num_heads, self.head_dim)
                if gate_logits is not None:
                    gate = float(self.config.attn_gate_scale) * torch.sigmoid(gate_logits)
                    attention_output = attention_output * gate.to(attention_output.dtype).unsqueeze(-1)
        attention_output = attention_output.reshape(batch_size, query_length, -1)
        if getattr(self.o_proj, "_is_quantized_linear", False):
            weight = (
                self._inference_o_weight
                if not self.training and self._inference_o_weight is not None
                else self._scaled(self.o_proj.weight, self.o_scale, attention_output.dtype)
            )
            attention_output = self.o_proj(attention_output, weight)
        elif not self.training and self._inference_o_weight is not None:
            attention_output = F.linear(attention_output, self._inference_o_weight)
        else:
            attention_output = F.linear(
                attention_output,
                self._scaled(self.o_proj.weight, self.o_scale, attention_output.dtype),
            )
        return attention_output, (probabilities if output_attentions else None)


class NativeLimiteMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        intermediate_size = int(config.intermediate_size)
        self.intermediate_size = intermediate_size
        self.mlp_activation = str(getattr(config, "mlp_activation", "swiglu"))
        self.mlp_softcap = float(getattr(config, "mlp_softcap", 30.0))
        self.use_tilelang_fused_ops = bool(getattr(config, "use_tilelang_fused_ops", False))
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = F.linear(hidden_states, self.gate_up_proj.weight)
        if self.use_tilelang_fused_ops:
            if self.mlp_activation == "softcapped_swiglu":
                activated = tl_softcapped_swiglu(
                    gate_up, g_cap=self.mlp_softcap, u_cap=self.mlp_softcap
                )
            else:
                activated = tl_swiglu(gate_up)
        else:
            gate, up = gate_up.split(self.intermediate_size, dim=-1)
            if self.mlp_activation == "softcapped_swiglu":
                cap = self.mlp_softcap
                sg = cap * torch.tanh(gate.float() / cap)
                su = cap * torch.tanh(up.float() / cap)
                activated = (sg * torch.sigmoid(gate.float()) * su).to(hidden_states.dtype)
            else:
                activated = F.silu(gate) * up
        return self.down_proj(activated)


class NativeLimiteDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.use_tilelang_fused_ops = bool(getattr(config, "use_tilelang_fused_ops", False))
        self.self_attn = NativeLimiteAttention(config, layer_idx)
        self.mlp = NativeLimiteMLP(config)
        self.resid_lambda_attn = _fp32_parameter(initial=1.0)
        self.post_lambda_attn = _fp32_parameter(initial=1.0)
        self.resid_lambda_mlp = _fp32_parameter(initial=1.0)
        self.post_lambda_mlp = _fp32_parameter(initial=1.0)
        self.register_buffer("_inference_residual_scales", None, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._inference_residual_scales = None
        else:
            dtype = self.mlp.down_proj.weight.dtype
            self._inference_residual_scales = (
                torch.stack(
                    (
                        self.resid_lambda_attn,
                        self.post_lambda_attn,
                        self.resid_lambda_mlp,
                        self.post_lambda_mlp,
                    )
                )
                .to(dtype)
                .detach()
            )
        return self

    def forward(
        self,
        hidden_states,
        attention_input,
        value_embeds,
        cosine,
        sine,
        attention_mask,
        past_key_values,
        use_cache,
        output_attentions,
        attention_residual=None,
    ):
        attention_output, probabilities = self.self_attn(
            attention_input,
            value_embeds,
            cosine,
            sine,
            attention_mask,
            past_key_values,
            use_cache,
            output_attentions,
        )
        residual_base = hidden_states if attention_residual is None else attention_residual
        use_constants = not self.training and self._inference_residual_scales is not None
        if use_constants:
            residual_scales = self._inference_residual_scales
            mixed = residual_scales[0] * residual_base + residual_scales[1] * attention_output
        elif self.use_tilelang_fused_ops:
            mixed = tl_dual_scale_add(
                residual_base, attention_output, self.resid_lambda_attn, self.post_lambda_attn
            )
        else:
            mixed = (
                self.resid_lambda_attn.to(hidden_states.dtype) * residual_base
                + self.post_lambda_attn.to(attention_output.dtype) * attention_output
            )
        mlp_output = self.mlp(_rms_norm_cfg(mixed, self.use_tilelang_fused_ops))
        if use_constants:
            output = residual_scales[2] * mixed + residual_scales[3] * mlp_output
        elif self.use_tilelang_fused_ops:
            output = tl_dual_scale_add(
                mixed, mlp_output, self.resid_lambda_mlp, self.post_lambda_mlp
            )
        else:
            output = (
                self.resid_lambda_mlp.to(mixed.dtype) * mixed
                + self.post_lambda_mlp.to(mlp_output.dtype) * mlp_output
            )
        return output, probabilities


class NativeLimiteMudd(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.use_tilelang_fused_ops = bool(getattr(config, "use_tilelang_fused_ops", False))
        self.dense1 = _fp32_parameter(int(config.mudd_inter), int(config.hidden_size))
        self.dense2 = _fp32_parameter(
            int(config.num_hidden_layers), int(config.mudd_taps), int(config.mudd_inter)
        )
        self.bias = _fp32_parameter(int(config.num_hidden_layers), int(config.mudd_taps))
        self.register_buffer("_inference_dense1", None, persistent=False)
        self.register_buffer("_inference_dense2", None, persistent=False)
        self.register_buffer("_inference_bias", None, persistent=False)
        self.register_buffer("_inference_dense2_mlp", None, persistent=False)
        self.register_buffer("_inference_bias_mlp", None, persistent=False)
        self.uses_r_way = bool(config.mudd_mlp)
        if self.uses_r_way:
            self.dense2_mlp = _fp32_parameter(
                int(config.num_hidden_layers), int(config.mudd_taps), int(config.mudd_inter)
            )
            self.bias_mlp = _fp32_parameter(int(config.num_hidden_layers), int(config.mudd_taps))
        self._compiled_mix_single = None
        self._compiled_mix_pair = None

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._inference_dense1 = None
            self._inference_dense2 = None
            self._inference_bias = None
            self._inference_dense2_mlp = None
            self._inference_bias_mlp = None
        else:
            self._inference_dense1 = self.dense1.to(torch.bfloat16).detach()
            self._inference_dense2 = self.dense2.to(torch.bfloat16).detach()
            self._inference_bias = self.bias.to(torch.bfloat16).detach()
            if self.uses_r_way:
                self._inference_dense2_mlp = self.dense2_mlp.to(torch.bfloat16).detach()
                self._inference_bias_mlp = self.bias_mlp.to(torch.bfloat16).detach()
        return self

    def _inner(self, current):
        use_constants = not self.training and self._inference_dense1 is not None
        dense1 = self._inference_dense1 if use_constants else self.dense1.to(current.dtype)
        return F.gelu(F.linear(_rms_norm_cfg(current, self.use_tilelang_fused_ops), dense1))

    @staticmethod
    def _mix_single_impl(normed, dense1, dense2_layer, bias_layer, *taps):
        inner = F.gelu(F.linear(normed, dense1.to(normed.dtype)))
        weights = F.linear(inner, dense2_layer.to(inner.dtype), bias_layer.to(inner.dtype))
        output = weights[..., 0:1].type_as(taps[0]) * taps[0]
        for index in range(1, len(taps)):
            t = taps[index]
            output = output + weights[..., index : index + 1].type_as(t) * t
        return output

    @staticmethod
    def _mix_pair_impl(normed, dense1, d2_a, b_a, d2_r, b_r, *taps):
        count = len(taps)
        inner = F.gelu(F.linear(normed, dense1.to(normed.dtype)))
        both_w = torch.cat([d2_a.to(inner.dtype), d2_r.to(inner.dtype)], dim=0)
        both_b = torch.cat([b_a.to(inner.dtype), b_r.to(inner.dtype)], dim=0)
        weights_a, weights_r = F.linear(inner, both_w, both_b).split(count, dim=-1)
        out_a = weights_a[..., 0:1].type_as(taps[0]) * taps[0]
        out_r = weights_r[..., 0:1].type_as(taps[0]) * taps[0]
        for index in range(1, count):
            t = taps[index]
            out_a = out_a + weights_a[..., index : index + 1].type_as(t) * t
            out_r = out_r + weights_r[..., index : index + 1].type_as(t) * t
        return out_a, out_r

    def _mix(self, taps, inner, layer_idx: int, *, r_way: bool):
        count = len(taps)
        use_constants = not self.training and self._inference_dense1 is not None
        if r_way:
            if not self.uses_r_way:
                raise ValueError("R-way mixing requested without R-way weights")
            dense2, bias = (
                (self._inference_dense2_mlp, self._inference_bias_mlp)
                if use_constants
                else (self.dense2_mlp, self.bias_mlp)
            )
        else:
            dense2, bias = (
                (self._inference_dense2, self._inference_bias)
                if use_constants
                else (self.dense2, self.bias)
            )
        weights = F.linear(
            inner, dense2[layer_idx, :count].to(inner.dtype), bias[layer_idx, :count].to(inner.dtype)
        )
        output = weights[..., 0:1].type_as(taps[0]) * taps[0]
        for index in range(1, count):
            t = taps[index]
            output = output + weights[..., index : index + 1].type_as(t) * t
        return output

    def forward(self, taps, current, layer_idx: int, *, r_way: bool = False):
        use_constants = not self.training and self._inference_dense1 is not None
        dense1 = self._inference_dense1 if use_constants else self.dense1
        if r_way:
            if not self.uses_r_way:
                raise ValueError("R-way mixing requested without R-way weights")
            dense2, bias = (
                (self._inference_dense2_mlp, self._inference_bias_mlp)
                if use_constants
                else (self.dense2_mlp, self.bias_mlp)
            )
        else:
            dense2, bias = (
                (self._inference_dense2, self._inference_bias)
                if use_constants
                else (self.dense2, self.bias)
            )
        count = len(taps)
        normed = _rms_norm_cfg(current, self.use_tilelang_fused_ops)
        fn = self._compiled_mix_single if self._compiled_mix_single is not None else self._mix_single_impl
        return fn(normed, dense1, dense2[layer_idx, :count], bias[layer_idx, :count], *taps)

    def forward_pair(self, taps, current, layer_idx: int):
        if not self.uses_r_way:
            raise ValueError("paired MUDD mixing requires R-way weights")
        use_constants = not self.training and self._inference_dense1 is not None
        if use_constants:
            dense1 = self._inference_dense1
            d2_a, b_a = self._inference_dense2, self._inference_bias
            d2_r, b_r = self._inference_dense2_mlp, self._inference_bias_mlp
        else:
            dense1 = self.dense1
            d2_a, b_a = self.dense2, self.bias
            d2_r, b_r = self.dense2_mlp, self.bias_mlp
        count = len(taps)
        normed = _rms_norm_cfg(current, self.use_tilelang_fused_ops)
        fn = self._compiled_mix_pair if self._compiled_mix_pair is not None else self._mix_pair_impl
        return fn(
            normed,
            dense1,
            d2_a[layer_idx, :count],
            b_a[layer_idx, :count],
            d2_r[layer_idx, :count],
            b_r[layer_idx, :count],
            *taps,
        )


class HybridInferenceCache:
    """Zero-copy preallocated inference cache for hybrid normal / simplicial / triadic decoding.

    Supports arbitrary batch size B >= 1. Softmax/simplicial layers store KV in [B, HK, max_len, D]
    and short KV in [B, max_len, HK, D]; Triadic-GDN layers store O(1) recurrent state [B, HK, E, D, D].
    """

    def __init__(self, model, batch_size: int, max_seq_len: int, device=None, dtype=torch.bfloat16):
        config = model.config
        device = device or next(model.parameters()).device
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.seq_len = 0
        self.hk = int(config.num_key_value_heads)
        self.dim = int(config.head_dim)
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.short: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.triadic_state: dict[int, torch.Tensor | None] = {}
        self.triadic_conv_state: dict[int, torch.Tensor | None] = {}
        for idx, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            variant = getattr(attn, "variant", "normal")
            if variant == "triadic":
                self.triadic_state[idx] = None
                self.triadic_conv_state[idx] = None
            else:
                k_buf = torch.empty(
                    batch_size, self.hk, max_seq_len, self.dim, device=device, dtype=dtype
                )
                v_buf = torch.empty(
                    batch_size, self.hk, max_seq_len, self.dim, device=device, dtype=dtype
                )
                self.kv[idx] = (k_buf, v_buf)
                if variant == "simplicial":
                    k1_buf = torch.empty(
                        batch_size, max_seq_len, self.hk, self.dim, device=device, dtype=dtype
                    )
                    v1_buf = torch.empty(
                        batch_size, max_seq_len, self.hk, self.dim, device=device, dtype=dtype
                    )
                    self.short[idx] = (k1_buf, v1_buf)

    def reset(self):
        self.seq_len = 0
        for idx in self.triadic_state:
            self.triadic_state[idx] = None
        for idx in self.triadic_conv_state:
            self.triadic_conv_state[idx] = None


class NativeLimiteModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.embed_tokens = nn.Embedding(int(config.vocab_size), int(config.hidden_size))
        self.value_embeds = nn.Embedding(
            int(config.vocab_size), int(config.ve_stored_heads) * int(config.ve_dim)
        )
        self.layers = nn.ModuleList(
            [
                NativeLimiteDecoderLayer(config, layer_idx)
                for layer_idx in range(int(config.num_hidden_layers))
            ]
        )
        self.use_tilelang_fused_ops = bool(getattr(config, "use_tilelang_fused_ops", False))
        self.norm = NativeLimiteRMSNorm(self.use_tilelang_fused_ops)
        self.rotary_emb = NativeLimiteRotaryEmbedding(config)
        self.mudd = NativeLimiteMudd(config) if config.mudd else None
        self.retained_taps = sorted(
            {tap for layer, taps in config.mudd_tap_idx.items() for tap in taps if tap != int(layer)}
        )
        self.block_attn_res = bool(getattr(config, "block_attn_res", False))
        self.block_attn_res_interval = max(1, int(getattr(config, "block_attn_res_interval", 8)))
        if self.block_attn_res:
            num_layers = int(config.num_hidden_layers)
            self.attn_res_blocks = nn.ModuleDict(
                {
                    str(idx): BlockAttentionResidual(int(config.hidden_size), eps=RMS_EPS_BF16)
                    for idx in range(
                        self.block_attn_res_interval - 1, num_layers, self.block_attn_res_interval
                    )
                }
            )
        else:
            self.attn_res_blocks = None

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _value_embeddings(self, input_ids: torch.Tensor):
        if not self.config.ve_layers:
            return None
        config = self.config
        embeddings = self.value_embeds(input_ids).view(
            *input_ids.shape, int(config.ve_stored_heads), int(config.ve_dim)
        )
        if config.ve_dim < config.head_dim:
            embeddings = F.pad(embeddings, (0, int(config.head_dim) - int(config.ve_dim)))
        return embeddings[..., : int(config.num_key_value_heads), :].contiguous()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        inputs_embeds=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **_kwargs,
    ):
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("native Limite requires input_ids")
        if output_attentions:
            raise ValueError("native Limite does not materialize attention probability tensors")
        use_cache = bool(use_cache)
        if use_cache:
            if not isinstance(past_key_values, HybridInferenceCache):
                raise ValueError("native cached decoding requires HybridInferenceCache")
        elif past_key_values is not None:
            raise ValueError("past_key_values provided with use_cache=False")
        if attention_mask is not None and not isinstance(attention_mask, dict):
            raise ValueError("native Limite requires unpadded sequences")
        output_hidden_states = bool(output_hidden_states)
        return_dict = True if return_dict is None else return_dict
        if position_ids is None:
            start = past_key_values.seq_len if use_cache else 0
            position_ids = torch.arange(
                start, start + input_ids.shape[1], device=input_ids.device
            )[None].expand(input_ids.shape[0], -1)
        cosine, sine = self.rotary_emb(position_ids)
        value_embeds = self._value_embeddings(input_ids)
        hidden_states = _rms_norm_cfg(self.embed_tokens(input_ids), self.use_tilelang_fused_ops)
        causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
        history = {0: hidden_states} if 0 in self.retained_taps else {}
        attn_res_history = [hidden_states] if self.attn_res_blocks is not None else None
        all_hidden_states = ()
        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            taps = self.config.tap_indices(layer_idx)
            if taps is not None:
                tap_values = [history[tap] if tap != layer_idx else hidden_states for tap in taps]
                if self.mudd.uses_r_way:
                    attention_mix, residual_base = self.mudd.forward_pair(
                        tap_values, hidden_states, layer_idx
                    )
                    attention_input = _rms_norm_cfg(attention_mix, self.use_tilelang_fused_ops)
                else:
                    attention_input = _rms_norm_cfg(
                        self.mudd(tap_values, hidden_states, layer_idx), self.use_tilelang_fused_ops
                    )
                    residual_base = (
                        self.mudd(tap_values, hidden_states, layer_idx, r_way=True)
                        if self.mudd.uses_r_way
                        else hidden_states
                    )
            else:
                attention_input = _rms_norm_cfg(hidden_states, self.use_tilelang_fused_ops)
                residual_base = hidden_states
            hidden_states, _ = decoder_layer(
                hidden_states,
                attention_input,
                value_embeds,
                cosine,
                sine,
                causal_mask_mapping[self.config.layer_types[layer_idx]],
                past_key_values,
                use_cache,
                False,
                residual_base,
            )
            if self.attn_res_blocks is not None:
                block_key = str(layer_idx)
                if block_key in self.attn_res_blocks:
                    block_stack = torch.stack(attn_res_history, dim=-2)
                    hidden_states = self.attn_res_blocks[block_key](block_stack, hidden_states)
                    attn_res_history.append(hidden_states)
            if layer_idx + 1 in self.retained_taps:
                history[layer_idx + 1] = hidden_states
        if use_cache:
            past_key_values.seq_len += input_ids.shape[1]
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        if not return_dict:
            values = (hidden_states,)
            if use_cache:
                values += (past_key_values,)
            if output_hidden_states:
                values += (all_hidden_states,)
            return values
        return SimpleNamespace(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states if output_hidden_states else None,
            attentions=None,
        )


class NativeLimiteForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = NativeLimiteModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.softcap_a, self.softcap_b, self.softcap_c = (
            float(config.softcap_logits[k]) for k in ("a", "b", "c")
        )
        self.head_precision_mode = getattr(config, "lm_head_precision_mode", "default")

    def _softcapped_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.head_precision_mode == "oracle_exact":
            logits = F.linear(hidden_states, self.lm_head.weight).float()
        elif hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16):
            logits = torch.mm(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                self.lm_head.weight.t(),
                out_dtype=torch.float32,
            ).reshape(*hidden_states.shape[:-1], self.lm_head.weight.shape[0])
        else:
            logits = F.linear(hidden_states.float(), self.lm_head.weight.float())
        return self.softcap_a * torch.sigmoid((logits + self.softcap_b) / self.softcap_c)

    def forward(self, input_ids, labels=None, logits_to_keep: int | None = None, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        hidden = outputs.last_hidden_state
        if logits_to_keep is not None:
            hidden = hidden[:, -logits_to_keep:]
        logits = self._softcapped_logits(hidden)
        loss = (
            None
            if labels is None
            else F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            )
        )
        return SimpleNamespace(
            logits=logits,
            loss=loss,
            hidden_states=outputs.hidden_states,
            past_key_values=outputs.past_key_values,
        )


def native_load_classes():
    return NativeLimiteConfig, NativeLimiteForCausalLM


def native_load_model(
    snapshot,
    device="cpu",
    *,
    verify_weights: bool = False,
    config_overrides: dict | None = None,
):
    """Load NativeLimiteForCausalLM directly from safetensors with exact mixed BF16/FP32 dtypes."""
    from safetensors import safe_open

    snapshot = Path(snapshot)
    receipt_path = snapshot / "DOWNLOAD_VERIFIED.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("repo") not in {
            "paradigma-inc/limite-1b-base",
            "paradigma-inc/limite-1b-violetto",
        }:
            raise ValueError("expected a verified Limite snapshot")
        expected = {item["path"]: item["sha256"] for item in receipt["files"]}
        names = ("config.json", "model.safetensors") if verify_weights else ("config.json",)
        for name in names:
            if _file_sha256(snapshot / name) != expected[name]:
                raise ValueError("upstream snapshot changed: " + name)
    config = NativeLimiteConfig.from_pretrained(snapshot)
    if config_overrides:
        for key, value in config_overrides.items():
            if value is not None:
                setattr(config, key, value)
    with torch.device("meta"):
        model = NativeLimiteForCausalLM(config)
    expected_missing = {"lm_head.weight"}
    if model.model.attn_res_blocks is not None:
        for name, _ in model.model.attn_res_blocks.named_parameters():
            expected_missing.add(f"model.attn_res_blocks.{name}")
    weights, consumed = {}, set()
    with safe_open(
        str(snapshot / "model.safetensors"), framework="pt", device=str(device)
    ) as source:
        for name in model.state_dict():
            if name in expected_missing:
                continue
            if name.endswith(".qkv_proj.weight"):
                keys = [name.replace(".qkv_proj.", f".{part}_proj.") for part in ("q", "k", "v")]
            elif name.endswith(".gate_up_proj.weight"):
                keys = [name.replace(".gate_up_proj.", f".{part}_proj.") for part in ("gate", "up")]
            else:
                keys = [name]
            tensors = [source.get_tensor(key) for key in keys]
            weights[name] = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
            consumed.update(keys)
        if consumed != set(source.keys()):
            raise ValueError("native checkpoint source inventory differs")
    missing, extra = model.load_state_dict(weights, strict=False, assign=True)
    if set(missing) != expected_missing or extra:
        raise ValueError(f"native checkpoint inventory differs: missing={missing}, extra={extra}")
    if model.model.attn_res_blocks is not None:
        target_device = torch.device(device)
        for block in model.model.attn_res_blocks.values():
            block.to_empty(device=target_device)
            nn.init.zeros_(block.query)
            nn.init.zeros_(block.mix_gate)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb.frequency = model.model.rotary_emb._build_frequency(
        device=torch.device(device)
    )
    return model


def limite_hidden(model, input_ids: torch.Tensor, *, output_hidden_states: bool = False):
    """Causal unpadded forward without allocating sequence-squared masks or full logits."""
    return model.model(
        input_ids=input_ids,
        position_ids=torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand(
            input_ids.shape[0], -1
        ),
        attention_mask={"full_attention": None, "sliding_attention": None},
        use_cache=False,
        output_hidden_states=output_hidden_states,
        return_dict=True,
    )


def limite_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    return model._softcapped_logits(hidden)


def compile_limite_blocks(model, *, backend: str = "aot_eager", fullgraph: bool = True):
    """Compile complete native decoder blocks while preserving the outer Python layer loop."""
    for layer in model.model.layers:
        base_fn = getattr(layer, "_eager_forward", layer.forward)
        layer._eager_forward = base_fn
        layer.forward = torch.compile(base_fn, backend=backend, fullgraph=fullgraph, dynamic=False)
    mudd = getattr(model.model, "mudd", None)
    if mudd is not None:
        mudd._compiled_mix_single = torch.compile(
            mudd._mix_single_impl, backend=backend, fullgraph=fullgraph, dynamic=False
        )
        mudd._compiled_mix_pair = torch.compile(
            mudd._mix_pair_impl, backend=backend, fullgraph=fullgraph, dynamic=False
        )
    return model


@contextmanager
def eager_limite_blocks(model):
    """Temporarily restore uncompiled decoder block forwards for variable-shape eval or cached rollout."""
    saved = []
    for layer in model.model.layers:
        eager_fn = getattr(layer, "_eager_forward", None)
        if eager_fn is not None:
            saved.append((layer, layer.forward))
            layer.forward = eager_fn
    mudd = getattr(model.model, "mudd", None)
    saved_mudd = None
    if mudd is not None:
        saved_mudd = (
            getattr(mudd, "_compiled_mix_single", None),
            getattr(mudd, "_compiled_mix_pair", None),
        )
        mudd._compiled_mix_single = None
        mudd._compiled_mix_pair = None
    try:
        yield model
    finally:
        for layer, compiled_fn in saved:
            layer.forward = compiled_fn
        if mudd is not None and saved_mudd is not None:
            mudd._compiled_mix_single, mudd._compiled_mix_pair = saved_mudd


@torch.no_grad()
def teacher_attention_latents(
    teacher: NativeLimiteForCausalLM,
    input_ids: torch.Tensor,
    target_layers: set[int] | None = None,
):
    """Single teacher pass capturing clean pre-attention inputs and attention outputs for OPAL Stage 1."""
    backbone = teacher.model
    use_fused = bool(getattr(backbone.config, "use_tilelang_fused_ops", False))
    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand(
        input_ids.shape[0], -1
    )
    cosine, sine = backbone.rotary_emb(position_ids)
    value_embeds = backbone._value_embeddings(input_ids)
    hidden_states = _rms_norm_cfg(backbone.embed_tokens(input_ids), use_fused)
    history = {0: hidden_states} if 0 in backbone.retained_taps else {}
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx, decoder_layer in enumerate(backbone.layers):
        taps = backbone.config.tap_indices(layer_idx)
        if taps is not None:
            tap_values = [history[tap] if tap != layer_idx else hidden_states for tap in taps]
            if backbone.mudd.uses_r_way:
                attention_mix, residual_base = backbone.mudd.forward_pair(
                    tap_values, hidden_states, layer_idx
                )
                attention_input = _rms_norm_cfg(attention_mix, use_fused)
            else:
                attention_input = _rms_norm_cfg(
                    backbone.mudd(tap_values, hidden_states, layer_idx), use_fused
                )
                residual_base = (
                    backbone.mudd(tap_values, hidden_states, layer_idx, r_way=True)
                    if backbone.mudd.uses_r_way
                    else hidden_states
                )
        else:
            attention_input = _rms_norm_cfg(hidden_states, use_fused)
            residual_base = hidden_states
        attn_out, _ = decoder_layer.self_attn(
            attention_input, value_embeds, cosine, sine, None, None, False, False
        )
        if target_layers is None or layer_idx in target_layers:
            captured[layer_idx] = (attention_input.detach(), attn_out.detach())
        use_constants = (
            not decoder_layer.training and decoder_layer._inference_residual_scales is not None
        )
        if use_constants:
            scales = decoder_layer._inference_residual_scales
            mixed = scales[0] * residual_base + scales[1] * attn_out
            mlp_out = decoder_layer.mlp(_rms_norm_cfg(mixed, use_fused))
            hidden_states = scales[2] * mixed + scales[3] * mlp_out
        else:
            mixed = (
                tl_dual_scale_add(
                    residual_base,
                    attn_out,
                    decoder_layer.resid_lambda_attn,
                    decoder_layer.post_lambda_attn,
                )
                if use_fused
                else (
                    decoder_layer.resid_lambda_attn.to(hidden_states.dtype) * residual_base
                    + decoder_layer.post_lambda_attn.to(attn_out.dtype) * attn_out
                )
            )
            mlp_out = decoder_layer.mlp(_rms_norm_cfg(mixed, use_fused))
            hidden_states = (
                tl_dual_scale_add(
                    mixed,
                    mlp_out,
                    decoder_layer.resid_lambda_mlp,
                    decoder_layer.post_lambda_mlp,
                )
                if use_fused
                else (
                    decoder_layer.resid_lambda_mlp.to(mixed.dtype) * mixed
                    + decoder_layer.post_lambda_mlp.to(mlp_out.dtype) * mlp_out
                )
            )
        if layer_idx + 1 in backbone.retained_taps:
            history[layer_idx + 1] = hidden_states
    final_hidden = backbone.norm(hidden_states)
    return final_hidden, value_embeds, cosine, sine, captured


# ---------------------------------------------------------------------------
# Vocabulary projection & streaming softcap distillation head
# ---------------------------------------------------------------------------


def chunked_logits_processor(
    head, hidden, logits_processor, logits_processor_args, *, chunk_size=512
):
    """Apply an unchanged head and processor to bounded sequence chunks."""
    if hidden.ndim != 3 or hidden.shape[1] == 0 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("invalid native head chunk geometry")
    names = tuple(logits_processor_args)
    values = tuple(logits_processor_args.values())
    if not values or any(
        not isinstance(value, torch.Tensor) or value.shape[:2] != hidden.shape[:2]
        for value in values
    ):
        raise ValueError("native head processor arguments must match [batch, sequence]")

    def part(x, *arguments):
        kwargs = {name: value.clone() for name, value in zip(names, arguments, strict=True)}
        return logits_processor(head(x), **kwargs)

    chunks = []
    for start in range(0, hidden.shape[1], chunk_size):
        arguments = (
            hidden[:, start : start + chunk_size],
            *(value[:, start : start + chunk_size] for value in values),
        )
        result = (
            checkpoint(part, *arguments, use_reentrant=False)
            if torch.is_grad_enabled()
            else part(*arguments)
        )
        if not isinstance(result, dict) or not result:
            raise ValueError("native head processor must return token tensors")
        if any(
            not isinstance(value, torch.Tensor) or value.shape[:2] != arguments[0].shape[:2]
            for value in result.values()
        ):
            raise ValueError("native head processor output must preserve token geometry")
        chunks.append(result)
    if any(chunk.keys() != chunks[0].keys() for chunk in chunks):
        raise ValueError("native head processor outputs differ between chunks")
    return {name: torch.cat([chunk[name] for chunk in chunks], dim=1) for name in chunks[0]}


def _softcap_logits(raw_u: torch.Tensor, softcap_mode: int, a: float, b: float, c: float):
    if softcap_mode == 1:
        th = torch.tanh(raw_u / a)
        return a * th, th
    if softcap_mode == 2:
        return raw_u, None
    sig = torch.sigmoid((raw_u + b) / c)
    return a * sig, sig


def _head_chunk(
    x,
    weight,
    tx,
    tw,
    labels,
    mask,
    alpha,
    temperature,
    a,
    b,
    c,
    softcap_mode: int = 0,
    valid_vocab: int = 0,
):
    """Analytical first derivatives of softcapped/raw CE + forward KL."""
    raw = F.linear(x, weight).float()
    v_full = raw.shape[1]
    v_use = valid_vocab if (valid_vocab and valid_vocab < v_full) else v_full
    logits, aux = _softcap_logits(raw[:, :v_use], int(softcap_mode), float(a), float(b), float(c))
    logp = logits.log_softmax(-1)
    ce_rows = -logp.gather(1, labels[:, None]).squeeze(1)
    ce = (ce_rows * mask).sum()
    kl = torch.zeros((), device=x.device)
    if alpha == 0.0:
        ds = logp.exp()
        ds.scatter_add_(1, labels[:, None], (-torch.ones_like(mask))[:, None])
    elif temperature == 1.0:
        t_logits, _ = _softcap_logits(
            F.linear(tx, tw).float()[:, :v_use], int(softcap_mode), float(a), float(b), float(c)
        )
        teacher_logp = t_logits.log_softmax(-1)
        teacher_p = teacher_logp.exp()
        kl = ((teacher_p * (teacher_logp - logp)).sum(-1) * mask).sum()
        ds = logp.exp() - alpha * teacher_p
        if alpha != 1.0:
            ds.scatter_add_(1, labels[:, None], (-(1.0 - alpha) * torch.ones_like(mask))[:, None])
    else:
        if alpha == 1.0:
            ds = torch.zeros_like(logits)
        else:
            ds = (1.0 - alpha) * logp.exp()
            ds.scatter_add_(1, labels[:, None], (-(1.0 - alpha) * torch.ones_like(mask))[:, None])
        t_logits, _ = _softcap_logits(
            F.linear(tx, tw).float()[:, :v_use], int(softcap_mode), float(a), float(b), float(c)
        )
        teacher_logp = (t_logits / temperature).log_softmax(-1)
        student_logp = (logits / temperature).log_softmax(-1)
        teacher_p = teacher_logp.exp()
        kl = ((teacher_p * (teacher_logp - student_logp)).sum(-1) * mask).sum() * temperature**2
        ds = ds + alpha * temperature * (student_logp.exp() - teacher_p)
    if int(softcap_mode) == 1:
        d_act = 1.0 - aux * aux
    elif int(softcap_mode) == 2:
        d_act = 1.0
    else:
        d_act = (float(a) / float(c)) * aux * (1.0 - aux)
    d_raw = ds * mask[:, None] * d_act
    if v_use < v_full:
        d_raw = F.pad(d_raw, (0, v_full - v_use))
    ds_out = d_raw.to(x.dtype)
    return ce, kl, F.linear(ds_out, weight.t()), ds_out.t() @ x


def _head_loss_chunk(
    x,
    weight,
    tx,
    tw,
    labels,
    mask,
    alpha,
    temperature,
    a,
    b,
    c,
    softcap_mode: int = 0,
    valid_vocab: int = 0,
):
    raw = F.linear(x, weight).float()
    v_full = raw.shape[1]
    v_use = valid_vocab if (valid_vocab and valid_vocab < v_full) else v_full
    logits, _ = _softcap_logits(raw[:, :v_use], int(softcap_mode), float(a), float(b), float(c))
    logp = logits.log_softmax(-1)
    ce = (-logp.gather(1, labels[:, None]).squeeze(1) * mask).sum()
    kl = torch.zeros((), device=x.device)
    if alpha:
        t_logits, _ = _softcap_logits(
            F.linear(tx, tw).float()[:, :v_use], int(softcap_mode), float(a), float(b), float(c)
        )
        teacher_logp = (
            t_logits.log_softmax(-1) if temperature == 1.0 else (t_logits / temperature).log_softmax(-1)
        )
        student_logp = logp if temperature == 1.0 else (logits / temperature).log_softmax(-1)
        kl = ((teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1) * mask).sum() * temperature**2
    return ce, kl


@lru_cache(maxsize=4)
def _get_compiled_head_fns(backend: str):
    return (
        torch.compile(_head_chunk, backend=backend, fullgraph=True, dynamic=False),
        torch.compile(_head_loss_chunk, backend=backend, fullgraph=True, dynamic=False),
    )


def _can_use_tl_distill(
    x: torch.Tensor,
    weight: torch.Tensor,
    teacher_weight: torch.Tensor | None,
    *,
    valid_vocab: int | None = None,
    alpha: float = 0.0,
    tx: torch.Tensor | None = None,
) -> bool:
    v_full = int(weight.shape[0])
    v_use = int(valid_vocab) if valid_vocab else v_full
    has_alpha = float(alpha) != 0.0
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and v_full % 8 == 0
        and v_use <= v_full
        and len(x) > 0
        and (
            not has_alpha
            or (
                teacher_weight is not None
                and teacher_weight.dtype == torch.bfloat16
                and teacher_weight.shape[0] == v_full
                and tx is not None
                and tx.dtype == torch.bfloat16
            )
        )
    )


class _DistillationHead(torch.autograd.Function):
    """Streaming softcap/CE head: saves dHidden/dWeight without allocating sequence x vocab."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        teacher_hidden,
        teacher_weight,
        labels,
        mask,
        alpha,
        temperature,
        chunk_size,
        normalizer,
        constants,
        compile_backend,
    ):
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        tx = teacher_hidden.reshape(-1, shape[-1]) if teacher_hidden is not None else x
        labels, mask = labels.reshape(-1), mask.reshape(-1).float()
        dx = torch.empty_like(x)
        ce, kl = torch.zeros((), device=x.device), torch.zeros((), device=x.device)
        if len(constants) == 3:
            a, b, c = constants
            softcap_mode, valid_vocab = 0, int(weight.shape[0])
        else:
            a, b, c, softcap_mode, valid_vocab = constants
        if _can_use_tl_distill(
            x,
            weight,
            teacher_weight,
            valid_vocab=int(valid_vocab),
            alpha=float(alpha),
            tx=tx,
        ):
            has_alpha = float(alpha) != 0.0
            # A single partial product can become the FP32 normalization buffer.
            one_chunk = len(x) <= chunk_size
            dw = None if one_chunk else torch.zeros_like(weight, dtype=torch.float32)
            wt = weight.t()
            for start in range(0, len(x), chunk_size):
                sl = slice(start, start + chunk_size)
                xc = x[sl]
                rs = F.linear(xc, weight)
                rt = F.linear(tx[sl], teacher_weight) if has_alpha else None
                part_ce, part_kl, part_ds = tl_fused_distill_chunk(
                    rs,
                    rt,
                    labels[sl],
                    mask[sl],
                    alpha=float(alpha),
                    temperature=float(temperature),
                    inv_norm=1.0,
                    softcap_a=float(a),
                    softcap_b=float(b),
                    softcap_c=float(c),
                    softcap_mode=int(softcap_mode),
                    valid_vocab=int(valid_vocab),
                    compute_ds=True,
                    inplace=(not has_alpha),
                )
                ce.add_(part_ce)
                kl.add_(part_kl)
                dx[sl] = F.linear(part_ds, wt) / normalizer
                part_dw = part_ds.t() @ xc
                if one_chunk:
                    dw = part_dw.float()
                else:
                    dw.add_(part_dw)
            dw.div_(normalizer)
        else:
            dw = torch.zeros_like(weight, dtype=torch.float32)
            chunk = _get_compiled_head_fns(compile_backend)[0] if compile_backend else _head_chunk
            for start in range(0, len(x), chunk_size):
                sl = slice(start, start + chunk_size)
                part_ce, part_kl, part_dx, part_dw = chunk(
                    x[sl],
                    weight,
                    tx[sl],
                    teacher_weight,
                    labels[sl],
                    mask[sl],
                    alpha,
                    temperature,
                    a,
                    b,
                    c,
                    int(softcap_mode),
                    int(valid_vocab),
                )
                ce.add_(part_ce)
                kl.add_(part_kl)
                dx[sl] = part_dx / normalizer
                dw.add_(part_dw.float() / normalizer)
        ctx.save_for_backward(dx.reshape(shape), dw.to(weight.dtype))
        ce, kl = ce / normalizer, kl / normalizer
        ctx.mark_non_differentiable(ce, kl)
        return (1.0 - alpha) * ce + alpha * kl, ce, kl

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient, _ce, _kl):
        dx, dw = ctx.saved_tensors
        return dx * gradient, dw * gradient, *(None for _ in range(10))


def distillation_head(
    model,
    hidden,
    teacher,
    teacher_hidden,
    labels,
    mask,
    *,
    alpha: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    normalizer=None,
    compile_backend: str | None = None,
    compiled: bool | None = None,
):
    if compiled and compile_backend is None:
        compile_backend = "aot_eager"
    if float(alpha) != 0.0 and (teacher is None or teacher_hidden is None):
        raise ValueError("teacher and teacher_hidden are required when alpha != 0")
    normalizer = mask.sum().clamp_min(1) if normalizer is None else normalizer
    tw = teacher.lm_head.weight if (float(alpha) != 0.0 and teacher is not None) else None
    softcap_mode = int(getattr(model, "softcap_mode", 0))
    valid_vocab = int(getattr(model, "logit_valid_vocab", model.lm_head.weight.shape[0]))
    constants = (
        float(getattr(model, "softcap_a", 1.0)),
        float(getattr(model, "softcap_b", 0.0)),
        float(getattr(model, "softcap_c", 1.0)),
        softcap_mode,
        valid_vocab,
    )
    return _DistillationHead.apply(
        hidden,
        model.lm_head.weight,
        teacher_hidden,
        tw,
        labels,
        mask,
        float(alpha),
        float(temperature),
        int(chunk_size),
        normalizer,
        constants,
        compile_backend,
    )


@torch.no_grad()
def distillation_head_losses(
    model,
    hidden,
    teacher,
    teacher_hidden,
    labels,
    mask,
    *,
    alpha: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    normalizer=None,
    compile_backend: str | None = None,
    compiled: bool | None = None,
):
    if compiled and compile_backend is None:
        compile_backend = "aot_eager"
    if float(alpha) != 0.0 and (teacher is None or teacher_hidden is None):
        raise ValueError("teacher and teacher_hidden are required when alpha != 0")
    normalizer = mask.sum().clamp_min(1) if normalizer is None else normalizer
    x = hidden.reshape(-1, hidden.shape[-1])
    tx = teacher_hidden.reshape_as(x) if teacher_hidden is not None else x
    labels, mask = labels.reshape(-1), mask.reshape(-1).float()
    ce, kl = torch.zeros((), device=x.device), torch.zeros((), device=x.device)
    weight = model.lm_head.weight
    teacher_weight = teacher.lm_head.weight if (float(alpha) != 0.0 and teacher is not None) else None
    softcap_mode = int(getattr(model, "softcap_mode", 0))
    valid_vocab = int(getattr(model, "logit_valid_vocab", weight.shape[0]))
    a = float(getattr(model, "softcap_a", 1.0))
    b = float(getattr(model, "softcap_b", 0.0))
    c = float(getattr(model, "softcap_c", 1.0))
    if _can_use_tl_distill(
        x,
        weight,
        teacher_weight,
        valid_vocab=valid_vocab,
        alpha=float(alpha),
        tx=tx,
    ):
        has_alpha = float(alpha) != 0.0
        for start in range(0, len(x), chunk_size):
            sl = slice(start, start + chunk_size)
            rs = F.linear(x[sl], weight)
            rt = F.linear(tx[sl], teacher_weight) if has_alpha else None
            part_ce, part_kl, _ = tl_fused_distill_chunk(
                rs,
                rt,
                labels[sl],
                mask[sl],
                alpha=float(alpha),
                temperature=float(temperature),
                inv_norm=1.0,
                softcap_a=a,
                softcap_b=b,
                softcap_c=c,
                softcap_mode=softcap_mode,
                valid_vocab=valid_vocab,
                compute_ds=False,
            )
            ce.add_(part_ce)
            kl.add_(part_kl)
    else:
        chunk = _get_compiled_head_fns(compile_backend)[1] if compile_backend else _head_loss_chunk
        for start in range(0, len(x), chunk_size):
            sl = slice(start, start + chunk_size)
            part_ce, part_kl = chunk(
                x[sl],
                weight,
                tx[sl],
                teacher_weight,
                labels[sl],
                mask[sl],
                float(alpha),
                float(temperature),
                a,
                b,
                c,
                softcap_mode,
                valid_vocab,
            )
            ce.add_(part_ce)
            kl.add_(part_kl)
    ce, kl = ce / normalizer, kl / normalizer
    return (1.0 - float(alpha)) * ce + float(alpha) * kl, ce, kl


# ---------------------------------------------------------------------------
# Native GQA decode, state views, CUDA graphs, and checkpointed replay
# ---------------------------------------------------------------------------


class _DecodeInterface:
    def __init__(self, original):
        self.original = original

    def get_interface(self, name, fallback):
        original = self.original.get_interface(name, fallback)
        if name != "sdpa":
            return original

        def reduction(module, q, k, v, mask, *, scaling=None, dropout=0.0, **kwargs):
            if (
                not module.training
                and getattr(module, "_archlab_decode_gqa", False)
                and q.shape[2] == 1
            ):
                result = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask,
                    dropout_p=dropout,
                    scale=scaling,
                    is_causal=False,
                    enable_gqa=True,
                )
                return result.transpose(1, 2).contiguous(), None
            return original(module, q, k, v, mask, scaling=scaling, dropout=dropout, **kwargs)

        return reduction


@cache
def _bound_decode_forward(forward):
    interface = _DecodeInterface(forward.__globals__["ALL_ATTENTION_FUNCTIONS"])
    return bind_native_forward(
        forward,
        (("ALL_ATTENTION_FUNCTIONS", interface),),
        "native_masked_decode_gqa",
    )


def set_native_decode_gqa(model, enabled=True, *, backend="sdpa"):
    """Retain publisher prefill/training, geometry and framework implementations."""
    if backend != "sdpa":
        raise ValueError("unsupported native decode backend")
    backbone = getattr(model.model, "base", model.model)
    for layer in backbone.layers:
        attention = layer.self_attn
        attention._archlab_decode_gqa = bool(enabled)
        attention._archlab_decode_backend = backend
        attention.forward = MethodType(_bound_decode_forward(type(attention).forward), attention)
    model.archlab_native_decode_gqa = bool(enabled)


class InferenceBuffers:
    """Keep captured pointers stable while refreshing every native eval constant."""

    def __init__(self):
        self.buffers = {}

    def synchronize(self, model):
        if model.training:
            raise ValueError("inference buffer refresh requires eval mode")
        current = {}
        for module_name, module in model.named_modules():
            for name, value in module._buffers.items():
                if name.startswith("_inference_") and value is not None:
                    current[(module_name, name)] = (module, value)
        if self.buffers and set(current) != set(self.buffers):
            raise ValueError("native inference buffer topology changed")
        for key, (module, value) in current.items():
            stable = self.buffers.get(key)
            if stable is None:
                stable = value.detach().clone()
                self.buffers[key] = stable
            elif (
                stable.shape != value.shape
                or stable.dtype != value.dtype
                or stable.device != value.device
            ):
                raise ValueError("native inference buffer geometry changed")
            elif stable is not value:
                stable.copy_(value)
            setattr(module, key[1], stable)


def cache_rows(source, rows, *, length=None):
    """Select complete native histories, including prelude and short-axis state."""
    length = source.get_seq_length() if length is None else length
    if length < 1:
        raise ValueError("decode cache selection requires a nonempty prefix")
    if hasattr(source, "buffers"):
        layers = []
        for index, (key, value) in enumerate(source.buffers):
            extent = min(length, key.shape[2])
            sl = slice(0, extent) if index in source.global_layers else slice(-extent, None)
            layers.append(
                SimpleNamespace(
                    keys=key[:, :, sl].index_select(0, rows),
                    values=value[:, :, sl].index_select(0, rows),
                )
            )
    else:
        layers = [
            SimpleNamespace(keys=x.keys.index_select(0, rows), values=x.values.index_select(0, rows))
            for x in source.layers
        ]
    result = SimpleNamespace(
        layers=layers,
        get_seq_length=lambda: length,
        archlab_short={
            index: [value[:, -min(length, value.shape[1]) :].index_select(0, rows) for value in pair]
            for index, pair in getattr(source, "archlab_short", {}).items()
        },
    )
    if hasattr(source, "archlab_native_preludes"):
        result.archlab_native_preludes = cache_rows(
            source.archlab_native_preludes, rows, length=length
        )
    return result


class DecodeCache(DynamicCache):
    def __init__(self, source, config, capacity, position):
        super().__init__(config=config)
        self.position = position
        self.capacity = capacity
        self.local_capacity = int(config.sliding_window)
        self.prefill_length = source.get_seq_length()
        self._limite_unpadded = False
        self.archlab_no_padding = True
        self.archlab_short = {}
        device = source.layers[0].keys.device
        self.global_indices = torch.arange(capacity, device=device)
        self.local_indices = torch.arange(self.local_capacity, device=device)
        self.global_lengths = torch.empty(3, device=device, dtype=torch.int32)
        self.local_lengths = torch.empty_like(self.global_lengths)
        self.buffers = []
        self.global_layers = set(config.global_layers)
        for i, layer in enumerate(source.layers):
            size = capacity if i in config.global_layers else self.local_capacity
            shape = (layer.keys.shape[0], size, layer.keys.shape[1], layer.keys.shape[-1])
            self.buffers.append(
                [
                    layer.keys.new_zeros(shape).transpose(1, 2),
                    layer.values.new_zeros(shape).transpose(1, 2),
                ]
            )
        self.load(source)

    def load(self, source):
        self.prefill_length = source.get_seq_length()
        if self.prefill_length > self.capacity:
            raise ValueError("prefill exceeds decode capacity")
        for layer_idx, (buffers, layer) in enumerate(zip(self.buffers, source.layers, strict=True)):
            for dest, data in zip(buffers, (layer.keys, layer.values), strict=True):
                dest.zero_()
                if layer_idx in self.global_layers:
                    dest[:, :, : data.shape[2]].copy_(data)
                else:
                    dest[:, :, -data.shape[2] :].copy_(data)
        for index, values in getattr(source, "archlab_short", {}).items():
            stored = self.archlab_short.get(index)
            if stored is None:
                stored = [data.new_zeros((data.shape[0], 16, *data.shape[2:])) for data in values]
            for dest, data in zip(stored, values, strict=True):
                dest.zero_()
                dest[:, -data.shape[1] :].copy_(data)
            self.archlab_short[index] = stored

    def get_seq_length(self, layer_idx=0):
        return self.prefill_length

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        buffers = self.buffers[layer_idx]
        for dest, data in zip(buffers, (key_states, value_states), strict=True):
            if layer_idx in self.global_layers:
                dest.index_copy_(2, self.position.reshape(1), data)
            else:
                dest.copy_(torch.cat((dest[:, :, 1:], data), dim=2))
        return buffers

    def update_short(self, key, value, layer_idx):
        stored = self.archlab_short[layer_idx]
        for dest, data in zip(stored, (key, value), strict=True):
            dest.copy_(torch.cat((dest[:, 1:], data), dim=1))
        return stored

    def decode_masks(self):
        length = self.position[0] + 1
        self.global_lengths[0].copy_(length)
        self.global_lengths[1].copy_(length.clamp(max=16))
        self.global_lengths[2].zero_()
        self.local_lengths[0].copy_(length.clamp(max=self.local_capacity))
        self.local_lengths[1].copy_(length.clamp(max=16))
        self.local_lengths[2].copy_((self.local_capacity - length).clamp(min=0))
        return {
            "full_attention": (self.global_indices <= self.position[0])[None, None, None, :],
            "sliding_attention": (self.local_indices >= self.local_lengths[2])[
                None, None, None, :
            ],
        }

    def decode_lengths(self, is_global):
        return self.global_lengths if is_global else self.local_lengths


class GraphDecoder:
    """A reusable native decode graph with owned, fixed-address caches."""

    def __init__(self, model, source_cache, first_token, capacity, *, capture=True):
        if model.training or torch.is_grad_enabled():
            raise ValueError("graph decoding requires eval mode under no_grad")
        self.model = model
        self.input_ids = first_token.clone()
        self.position = torch.tensor([source_cache.get_seq_length()], device=first_token.device)
        self.cache = DecodeCache(source_cache, model.config, capacity, self.position)
        if hasattr(source_cache, "archlab_native_preludes"):
            self.cache.archlab_native_preludes = DecodeCache(
                source_cache.archlab_native_preludes, model.config, capacity, self.position
            )
        self.graph = None
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=first_token.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.forward()
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                self.logits = self.forward()
        self.inference_buffers = tuple(
            value
            for module in model.modules()
            for name, value in module._buffers.items()
            if name.startswith("_inference_") and value is not None
        )
        self.reset(source_cache, first_token)

    def reset(self, source_cache, first_token):
        if first_token.shape != self.input_ids.shape:
            raise ValueError("decode graph batch changed")
        self.position.fill_(source_cache.get_seq_length())
        self.input_ids.copy_(first_token)
        self.cache.load(source_cache)
        if hasattr(self.cache, "archlab_native_preludes"):
            self.cache.archlab_native_preludes.load(source_cache.archlab_native_preludes)

    def forward(self):
        native_masks = (
            {}
            if hasattr(self.cache, "archlab_native_preludes")
            else {"attention_mask": self.cache.decode_masks()}
        )
        return self.model(
            input_ids=self.input_ids,
            position_ids=self.position[None, :].expand(self.input_ids.shape[0], -1),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            **native_masks,
        ).logits[:, -1]

    def __call__(self, token, position):
        if not 0 <= position < self.cache.capacity:
            raise ValueError("decode position exceeds the preallocated context")
        self.input_ids.copy_(token)
        self.position.fill_(position)
        if self.graph is None:
            self.logits = self.forward()
        else:
            self.graph.replay()
        return self.logits


class GraphDecoderPool:
    """Bound graph residency and refresh captured native constants per policy."""

    def __init__(self, model, max_entries=8, capacity_quantum=1024):
        if max_entries < 1 or capacity_quantum < 1:
            raise ValueError("decode pool limits must be positive")
        self.model = model
        self.max_entries = max_entries
        self.capacity_quantum = capacity_quantum
        self.buffers = InferenceBuffers()
        self.entries = OrderedDict()
        self.hits = self.misses = 0
        self.capture_seconds = 0.0
        self.capture_allowed = True
        self.eager_misses = 0
        self._startup_keys = set()

    def freeze_capture(self):
        self.capture_allowed = False
        self._startup_keys.update(
            key for key, decoder in self.entries.items() if decoder.graph is not None
        )

    def synchronize(self):
        self.buffers.synchronize(self.model)

    def get(self, source, token, capacity):
        rounded = min(
            ((capacity + self.capacity_quantum - 1) // self.capacity_quantum)
            * self.capacity_quantum,
            self.model.config.max_position_embeddings,
        )
        if rounded < capacity:
            raise ValueError("requested decode context exceeds the model limit")
        key = (token.shape[0], rounded)
        decoder = self.entries.pop(key, None)
        if decoder is None:
            started = time.perf_counter()
            decoder = GraphDecoder(self.model, source, token, rounded, capture=self.capture_allowed)
            if self.capture_allowed:
                self.capture_seconds += time.perf_counter() - started
            else:
                self.eager_misses += 1
            self.misses += 1
        else:
            decoder.reset(source, token)
            self.hits += 1
        self.entries[key] = decoder
        while len(self.entries) > self.max_entries:
            evicted = next(key for key in self.entries if key not in self._startup_keys)
            del self.entries[evicted]
        return decoder


@dataclass(frozen=True)
class NativeReplayMask:
    """A causal key span including the query; None denotes global attention."""

    window_span: int | None
    allowed: torch.Tensor | None = None


def _native_sdpa(q, k, v, *, scaling, mask):
    context = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if q.is_cuda else nullcontext()
    with context:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,
            scale=scaling,
            dropout_p=0.0,
            enable_gqa=True,
        )


def _shared_window_mask(length, window_span, device):
    if window_span is None or window_span >= length:
        return None
    positions = torch.arange(length, device=device)
    queries, keys = positions[:, None], positions[None, :]
    allowed = keys <= queries
    return allowed.logical_and_(keys > queries - window_span)


def shared_training_masks(hidden, positions, padding_mask, window_span):
    if padding_mask is not None and (
        not isinstance(padding_mask, torch.Tensor)
        or padding_mask.shape != hidden.shape[:2]
        or not bool((padding_mask == 1).all())
    ):
        return None
    expected = torch.arange(hidden.shape[1], device=hidden.device)[None]
    if positions.shape not in (expected.shape, hidden.shape[:2]):
        return None
    if not bool((positions == expected).all()):
        return None
    length = hidden.shape[1]
    if window_span == length:
        allowed = expected.T >= expected
    else:
        allowed = _shared_window_mask(length, window_span, hidden.device)
    local = (
        None if allowed is None else allowed[None, None].expand(hidden.shape[0], 1, length, length)
    )
    return {"full_attention": None, "sliding_attention": local}


def native_replay_masks(length, window_span, device, backend):
    allowed = _shared_window_mask(length, window_span, device) if backend == "sdpa_native" else None
    return {
        "full_attention": NativeReplayMask(None),
        "sliding_attention": NativeReplayMask(window_span, allowed),
    }


def _sdpa_tile(q, k, v, *, scaling, window_span, query_start=0, key_start=0):
    mask = None
    if window_span is not None:
        queries = torch.arange(query_start, query_start + q.shape[2], device=q.device)
        keys = torch.arange(key_start, key_start + k.shape[2], device=q.device)
        age = queries[:, None] - keys[None, :]
        mask = (age >= 0) & (age < window_span)
    return _native_sdpa(q, k, v, scaling=scaling, mask=mask)


def _bounded_sdpa(q, k, v, *, scaling, window_span, query_tile=1024):
    if window_span is None or window_span >= q.shape[2]:
        return _sdpa_tile(q, k, v, scaling=scaling, window_span=None)
    outputs = []
    for start in range(0, q.shape[2], query_tile):
        end = min(start + query_tile, q.shape[2])
        key_start = max(0, start - window_span + 1)
        arguments = (q[:, :, start:end], k[:, :, key_start:end], v[:, :, key_start:end])
        kwargs = {
            "scaling": scaling,
            "window_span": window_span,
            "query_start": start,
            "key_start": key_start,
        }
        if torch.is_grad_enabled() and any(t.requires_grad for t in arguments):
            outputs.append(checkpoint(_sdpa_tile, *arguments, use_reentrant=False, **kwargs))
        else:
            outputs.append(_sdpa_tile(*arguments, **kwargs))
    return torch.cat(outputs, dim=2)


def replay_attention(q, k, v, *, scaling, window_span, backend="sdpa_native", native_mask=None):
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("native replay requires four-dimensional Q/K/V")
    if q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:] or q.shape[1] % k.shape[1]:
        raise ValueError("native replay requires matching uncached GQA sequences")
    if window_span is not None and (isinstance(window_span, bool) or window_span < 1):
        raise ValueError("native replay window must include the query")
    if backend == "sdpa_native":
        mask = native_mask
        if mask is None:
            mask = _shared_window_mask(q.shape[2], window_span, q.device)
        return _native_sdpa(q, k, v, scaling=scaling, mask=mask).transpose(1, 2).contiguous()
    if backend == "sdpa_bounded":
        return _bounded_sdpa(q, k, v, scaling=scaling, window_span=window_span).transpose(1, 2).contiguous()
    if backend != "sdpa":
        raise ValueError("native replay attention backend must be sdpa_native, sdpa_bounded or sdpa")
    mask = None
    if window_span is not None:
        positions = torch.arange(q.shape[2], device=q.device)
        age = positions[:, None] - positions[None, :]
        mask = (age >= 0) & (age < window_span)
    return (
        F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None, scale=scaling, dropout_p=0.0, enable_gqa=True
        )
        .transpose(1, 2)
        .contiguous()
    )


class _ReplayInterface:
    def __init__(self, original, backend):
        self.original, self.backend = original, backend

    def get_interface(self, name, fallback):
        original = self.original.get_interface(name, fallback)

        def reduction(module, q, k, v, mask, *, scaling=None, dropout=0.0, **kwargs):
            if not isinstance(mask, NativeReplayMask):
                return original(module, q, k, v, mask, scaling=scaling, dropout=dropout, **kwargs)
            expected = None if module.is_global else module.window_span
            if dropout or mask.window_span != expected or kwargs.get("output_attentions", False):
                raise ValueError("native replay attention contract changed")
            return (
                replay_attention(
                    q,
                    k,
                    v,
                    scaling=scaling,
                    window_span=expected,
                    backend=self.backend,
                    native_mask=mask.allowed,
                ),
                None,
            )

        return reduction


@cache
def _bound_replay_attention(forward, backend):
    original = forward.__globals__["ALL_ATTENTION_FUNCTIONS"]
    return bind_native_forward(
        forward,
        (("ALL_ATTENTION_FUNCTIONS", _ReplayInterface(original, backend)),),
        f"native_replay_{backend}",
    )


def _checkpoint_layer(layer):
    original = layer.forward

    @wraps(original)
    def forward(_self, *args, **kwargs):
        mask = kwargs.get("attention_mask", args[5] if len(args) > 5 else None)
        if _self.training and torch.is_grad_enabled() and isinstance(mask, NativeReplayMask):
            return checkpoint(original, *args, use_reentrant=False, **kwargs)
        return original(*args, **kwargs)

    layer.forward = MethodType(forward, layer)


def enable_native_replay(model, *, attention_backend="sdpa_native", checkpoint_layers=True):
    """Configure a learner after decode binding, preserving all state keys."""
    wrapper = model.model
    adapted = hasattr(wrapper, "adapters")
    if adapted:
        from archlab.architectures.limite_conversion import PreludeBackbone

        if not isinstance(wrapper, PreludeBackbone):
            raise ValueError("native replay requires the publisher or native prelude model topology")
        backbone = wrapper.base
    else:
        backbone = wrapper
        if not getattr(model, "archlab_native_checkpoint", False):
            raise ValueError("native replay requires an unmodified publisher model topology")
    if getattr(model, "archlab_native_replay", False):
        raise ValueError("native replay already configured")
    if attention_backend not in ("sdpa_native", "sdpa_bounded", "sdpa") or not isinstance(
        checkpoint_layers, bool
    ):
        raise ValueError("invalid native replay execution configuration")
    for layer in backbone.layers:
        attention = layer.self_attn
        if attention.attention_dropout:
            raise ValueError("native replay requires the publisher zero-dropout contract")
        attention.forward = MethodType(
            _bound_replay_attention(attention.forward.__func__, attention_backend),
            attention,
        )
        if checkpoint_layers:
            _checkpoint_layer(layer)
    if adapted:
        wrapper._native_replay = {"backend": attention_backend, "checkpoint": checkpoint_layers}
        for adapter in wrapper.adapters:
            if adapter.config.variant == "normal" and adapter.config.attention_backend == "native":
                attention = adapter.native
                attention.forward = MethodType(
                    _bound_replay_attention(attention.forward.__func__, attention_backend),
                    attention,
                )
    original = backbone.forward

    @wraps(original)
    def forward(_self, *args, **kwargs):
        if kwargs.get("use_cache") is not False:
            return original(*args, **kwargs)
        if len(args) > 1 or kwargs.get("past_key_values") is not None:
            raise ValueError("native replay requires uncached keyword inputs")
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2 or kwargs.get("inputs_embeds") is not None:
            raise ValueError("native replay requires two-dimensional token IDs")
        if not 0 < ids.shape[1] <= _self.config.max_position_embeddings:
            raise ValueError("native replay sequence exceeds the publisher context")
        mask = kwargs.get("attention_mask")
        descriptors = adapted and isinstance(mask, dict) and (
            set(mask) == {"full_attention", "sliding_attention"}
            and all(isinstance(item, NativeReplayMask) for item in mask.values())
            and mask["full_attention"].window_span is None
            and mask["sliding_attention"].window_span == int(_self.config.sliding_window)
        )
        if mask is not None and not descriptors and (
            not isinstance(mask, torch.Tensor)
            or mask.shape != ids.shape
            or not bool((mask == 1).all())
        ):
            raise ValueError("native replay requires unpadded token rows")
        positions = torch.arange(ids.shape[1], device=ids.device)[None].expand(ids.shape[0], -1)
        supplied = kwargs.get("position_ids")
        if supplied is not None and (
            supplied.shape != positions.shape or not torch.equal(supplied, positions)
        ):
            raise ValueError("native replay requires contiguous positions starting at zero")
        masks = (
            mask
            if descriptors
            else native_replay_masks(
                ids.shape[1], int(_self.config.sliding_window), ids.device, attention_backend
            )
        )
        kwargs = dict(kwargs, position_ids=positions, attention_mask=masks)
        return original(*args, **kwargs)

    backbone.forward = MethodType(forward, backbone)
    model.archlab_native_replay = {
        "attention_backend": attention_backend,
        "checkpoint_layers": checkpoint_layers,
        "causal_mask": (
            "implicit global; one shared boolean local mask"
            if attention_backend == "sdpa_native"
            else "implicit global; bounded local query tiles"
            if attention_backend == "sdpa_bounded"
            else "implicit"
        ),
        "local_query_tile": 1024 if attention_backend == "sdpa_bounded" else None,
        "window": "publisher span including current token",
        "publisher_functions": "owned bindings; unchanged bytecode and model state keys",
        "inserted_preludes": adapted,
    }
    return model


# ---------------------------------------------------------------------------
# Analytical useful matmul FLOPs (baseline, conversion, and per-layer hybrid)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineFlops:
    linear_per_token: int
    attention_per_token: float
    sequence_length: int

    @property
    def per_token(self) -> float:
        return self.linear_per_token + self.attention_per_token

    @property
    def total_per_token(self) -> float:
        return self.per_token

    def mfu(
        self, tokens: int, seconds: float, world_size: int, peak: float = DEFAULT_BF16_PEAK_FLOPS
    ) -> float:
        """Whole-step useful MFU against dense BF16 reference peak per GPU."""
        if tokens < 0 or seconds <= 0 or world_size < 1 or peak <= 0:
            raise ValueError("invalid MFU measurement")
        return tokens * self.per_token / (seconds * world_size * peak)


def causal_pairs(length: int, span: int | None = None) -> int:
    if length < 1 or (span is not None and span < 1):
        raise ValueError("attention length/span must be positive")
    width = min(length, span) if span is not None else length
    return width * (width + 1) // 2 + (length - width) * width


def causal_triples(length: int, short_span: int, long_span: int) -> int:
    """Count valid independent causal key pairs for every query in closed form."""
    causal_pairs(length, short_span)
    causal_pairs(length, long_span)
    a, b = sorted((min(length, short_span), min(length, long_span)))
    return (
        a * (a + 1) * (2 * a + 1) // 6
        + a * (b * (b + 1) - a * (a + 1)) // 2
        + (length - b) * a * b
    )


def baseline_flops(
    config, sequence_length: int, trainable_mode: str = "full", *, preludes: bool = True
) -> BaselineFlops:
    """Analytical ledger for one native attention prelude per native block."""
    if trainable_mode not in ("full", "adapter") or (trainable_mode == "adapter" and not preludes):
        raise ValueError("unsupported trainable mode")
    if getattr(config, "mlp_type", "swiglu") != "swiglu":
        raise ValueError("ledger requires native SwiGLU")
    length = sequence_length
    causal_pairs(length)
    width = config.hidden_size
    layers = config.num_hidden_layers
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    globals_ = set(config.global_layers)
    if any(index < 0 or index >= layers for index in globals_):
        raise ValueError("invalid global layer indices")
    attention_matrices = layers * width * head_dim * (2 * heads + 2 * kv_heads)
    gates = layers * heads * config.attn_gate_channels
    ve_gates = len(set(config.ve_layers)) * kv_heads * config.ve_gate_channels
    adapter_matrices = attention_matrices + gates + ve_gates
    mlp_matrices = layers * 3 * width * config.intermediate_size
    head_matrix = config.vocab_size * width
    mudd_matrices = 0
    if config.mudd:
        ways = 2 if config.mudd_mlp else 1
        mudd_matrices = sum(
            ways * config.mudd_inter * (width + len(config.mudd_tap_idx[str(index)]))
            for index in config.mudd_layers
        )
    backbone_matrices = (
        attention_matrices + gates + ve_gates + mlp_matrices + head_matrix + mudd_matrices
    )
    linear = (6 * adapter_matrices if preludes else 0) + (
        6 if trainable_mode == "full" else 4
    ) * backbone_matrices
    global_pairs = causal_pairs(length)
    local_span = (
        config.sliding_window
        if hasattr(config, "_serialized_sliding_window")
        else config.sliding_window + 1
    )
    local_pairs = causal_pairs(length, local_span)
    stacks = 2 if preludes else 1
    pair_count = stacks * (len(globals_) * global_pairs + (layers - len(globals_)) * local_pairs)
    attention = 12 * heads * head_dim * pair_count / length
    return BaselineFlops(linear, attention, length)


def converted_flops(config, sequence_length: int) -> BaselineFlops:
    """Useful training matmul FLOPs for one replaced attention per native block."""
    length = sequence_length
    baseline = baseline_flops(config, length, "full")
    width, layers = config.hidden_size, config.num_hidden_layers
    heads, kv_heads, dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    original_attention = (
        layers * width * dim * (2 * heads + 2 * kv_heads)
        + layers * heads * config.attn_gate_channels
        + len(set(config.ve_layers)) * kv_heads * config.ve_gate_channels
    )
    short_projection = layers * width * dim * 2 * kv_heads
    short_span = config.conversion["short_window"]
    local_span = (
        config.sliding_window
        if hasattr(config, "_serialized_sliding_window")
        else config.sliding_window + 1
    )
    globals_ = len(set(config.global_layers))
    triples = globals_ * causal_triples(length, short_span, length) + (
        layers - globals_
    ) * causal_triples(length, min(short_span, local_span), local_span)
    return BaselineFlops(
        baseline.linear_per_token - 6 * original_attention + 6 * short_projection,
        12 * heads * dim * triples / length,
        length,
    )


def hybrid_layer_flops(
    config,
    sequence_length: int,
    layer_idx: int,
    kind: str,
    *,
    short_window: int = 2,
    feature_dim: int = 16,
    backward: bool = True,
) -> tuple[int, float]:
    """Return (linear_flops_per_token, attention_or_recurrence_flops_per_token) for a single attention mixer."""
    w = int(config.hidden_size)
    h = int(config.num_attention_heads)
    hk = int(config.num_key_value_heads)
    d = int(config.head_dim)
    local_span = (
        int(config.sliding_window)
        if hasattr(config, "_serialized_sliding_window")
        else int(config.sliding_window) + 1
    )
    is_global = layer_idx in set(config.global_layers)
    has_ve = layer_idx in set(config.ve_layers)
    base_attn_params = (
        w * d * (2 * h + 2 * hk)
        + h * int(config.attn_gate_channels)
        + (hk * int(config.ve_gate_channels) if has_ve else 0)
    )
    mult_lin = 6 if backward else 2
    mult_attn = 12 if backward else 4
    if kind == "normal":
        pairs = causal_pairs(sequence_length, None if is_global else local_span)
        return mult_lin * base_attn_params, mult_attn * h * d * pairs / sequence_length
    if kind == "simplicial":
        extra_params = w * 2 * hk * d
        span = sequence_length if is_global else local_span
        triples = causal_triples(sequence_length, min(short_window, span), span)
        return (
            mult_lin * (base_attn_params + extra_params),
            mult_attn * h * d * triples / sequence_length,
        )
    if kind == "triadic":
        feat_proj = (h + hk) * feature_dim if feature_dim > 1 else 0
        extra_params = w * (feat_proj + hk * feature_dim + hk)
        recurrence = (6 if backward else 2) * (h + 2 * hk) * feature_dim * d * d
        return mult_lin * (base_attn_params + extra_params), float(recurrence)
    raise ValueError(f"unknown hybrid layer kind: {kind}")


def hybrid_model_flops(
    config,
    sequence_length: int,
    schedule: tuple[str, ...] | list[str],
    *,
    short_window: int = 2,
    feature_dim: int = 16,
    backward: bool = True,
    stage1_only_layers: set[int] | None = None,
) -> BaselineFlops:
    """Exact useful matmul FLOPs per token for full hybrid forward/train or Stage 1 layerwise alignment."""
    layers = int(config.num_hidden_layers)
    if len(schedule) != layers:
        raise ValueError(f"schedule length {len(schedule)} != num_hidden_layers {layers}")
    if stage1_only_layers is not None:
        lin_total = 0
        attn_total = 0.0
        for idx in sorted(stage1_only_layers):
            lin, attn = hybrid_layer_flops(
                config,
                sequence_length,
                idx,
                schedule[idx],
                short_window=short_window,
                feature_dim=feature_dim,
                backward=backward,
            )
            lin_total += lin
            attn_total += attn
        return BaselineFlops(lin_total, attn_total, sequence_length)

    w = int(config.hidden_size)
    mult_lin = 6 if backward else 2
    shared_matrices = layers * 3 * w * int(config.intermediate_size) + int(config.vocab_size) * w
    if config.mudd:
        ways = 2 if config.mudd_mlp else 1
        shared_matrices += sum(
            ways * int(config.mudd_inter) * (w + len(config.mudd_tap_idx[str(i)]))
            for i in config.mudd_layers
        )
    lin_total = mult_lin * shared_matrices
    attn_total = 0.0
    for idx, kind in enumerate(schedule):
        lin, attn = hybrid_layer_flops(
            config,
            sequence_length,
            idx,
            kind,
            short_window=short_window,
            feature_dim=feature_dim,
            backward=backward,
        )
        lin_total += lin
        attn_total += attn
    return BaselineFlops(lin_total, attn_total, sequence_length)
