"""Consolidated Limite interventions: 2-simplicial conversion, residual preludes, and GQA-native hybrid transplantation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from archlab.architectures.limite import (
    LIMITE_REVISION,
    HybridInferenceCache,
    _file_sha256,
    bind_native_forward,
    native_load_model,
    native_replay_masks,
    shared_training_masks,
)
from archlab.architectures.tilelang_attention import (
    NativeSparseConversion,
    compiled_tilelang_attention,
    reference_simplicial,
    tilelang_attention,
    tilelang_decode,
)
from archlab.architectures.tilelang_delta import (
    SUPPORTED_FEATURE_DIMS,
    NativeRecurrentGates,
    causal_conv,
    compiled_triadic_gdn,
    tilelang_conv4_norm,
    triadic_gdn_attention,
    triadic_gdn_prefill,
    triadic_gdn_step,
)
from archlab.architectures.tilelang_quant import apply_limite_quantization

VIOLETTO_REVISION = "4cf321846e479e78d9ec35dbd39fee2e260cbad6"
VERIFIED_LIMITE_PUBLISHERS = {
    "paradigma-inc/limite-1b-base": LIMITE_REVISION,
    "paradigma-inc/limite-1b-violetto": VIOLETTO_REVISION,
}

# ---------------------------------------------------------------------------
# Part 1: Full-layer 2-simplicial replacement on HF publisher models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimiteConversionConfig:
    short_window: int = 16
    backend: str = "tilelang"

    def __post_init__(self):
        if type(self.short_window) is not int or not 1 <= self.short_window <= 16:
            raise ValueError("conversion short_window must be an integer in [1, 16]")
        if self.backend not in {"reference", "tilelang"}:
            raise ValueError("conversion backend must be reference or tilelang")


def _validate_mask(mask, q, key_length, long_window):
    if mask is None:
        return
    length = q.shape[1]
    if (
        not isinstance(mask, torch.Tensor)
        or mask.ndim != 4
        or mask.shape[0] not in (1, q.shape[0])
        or mask.shape[1:] != (1, length, key_length)
    ):
        raise ValueError("conversion requires an unpadded causal attention mask")
    positions = torch.arange(key_length, device=q.device)
    age = positions[-length:, None] - positions[None, :]
    allowed = ((age >= 0) & (age < long_window))[None, None].expand_as(mask)
    if mask.dtype == torch.bool:
        valid = torch.equal(mask, allowed)
    elif mask.is_floating_point():
        blocked = torch.isneginf(mask) | (mask == torch.finfo(mask.dtype).min)
        valid = bool(torch.all(torch.where(allowed, mask == 0, blocked)))
    else:
        valid = False
    if not valid:
        raise ValueError("conversion does not support padding or custom attention masks")


def _joint_reduce(module, q, k, v, mask, *, scaling, dropout=0.0, **kwargs):
    if dropout or kwargs.get("output_attentions", False):
        raise ValueError("conversion requires zero dropout and no materialized attention weights")
    q, k, v = [value.transpose(1, 2).contiguous() for value in (q, k, v)]
    config = module._archlab_conversion_config
    short = module._archlab_conversion_short
    decode = module._archlab_conversion_decode
    long_window = k.shape[1] if module.is_global else module.window_span
    _validate_mask(mask, q, k.shape[1], long_window)
    short_window = min(config.short_window, long_window)
    if config.backend == "tilelang":
        from .tilelang_attention import (
            tilelang_attention as _tilelang_attention,
        )
        from .tilelang_attention import (
            tilelang_decode as _tilelang_decode,
        )

        if decode:
            alignment = (
                {}
                if module.is_global
                else {
                    "query_position": module._archlab_conversion_position,
                    "long_window": long_window,
                }
            )
            output = _tilelang_decode(q, k, v, scaling=scaling, short=short, **alignment)
        else:
            output = _tilelang_attention(
                q,
                k,
                v,
                scaling=scaling,
                short=short,
                short_window=short_window,
                long_window=long_window,
                dynamic_length=True,
                shared_gradient_dtype=torch.float64,
                simplicial_kernel="joint",
            )
    else:
        query_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        if decode:
            groups = q.shape[2] // k.shape[2]
            k1, k2, v1, v2 = [
                value.to(query_dtype).repeat_interleave(groups, dim=2)
                for value in (short[0], k, short[1], v)
            ]
            scores = torch.einsum("bhd,bjhd,bkhd->bhjk", q[:, 0].to(query_dtype), k1, k2) * scaling
            probabilities = scores.flatten(-2).softmax(-1).reshape_as(scores)
            output = torch.einsum("bhjk,bjhd,bkhd->bhd", probabilities, v1, v2)[:, None]
        else:
            output = reference_simplicial(
                q.to(query_dtype),
                short[0].to(query_dtype),
                k.to(query_dtype),
                short[1].to(query_dtype),
                v.to(query_dtype),
                short_window,
                long_window,
                scale=scaling,
            )
    return output.to(v.dtype), None


class _JointInterface:
    def get_interface(self, _name, _fallback):
        return _joint_reduce


@cache
def _native_joint_forward(forward):
    return bind_native_forward(
        forward,
        (("ALL_ATTENTION_FUNCTIONS", _JointInterface()),),
        "limite_conversion",
    )


class LimiteSimplicialAttention(nn.Module):
    """One replacement attention on the HF publisher model, preserving native parameters."""

    def __init__(self, native, config: LimiteConversionConfig):
        super().__init__()
        if native.attention_dropout != 0:
            raise ValueError("conversion requires native zero attention dropout")
        if config.backend != "reference" and native.head_dim != 128:
            raise ValueError("GPU conversion kernels require native head_dim=128")
        self.native = native
        self.conversion_config = config
        self.native.config = copy.deepcopy(native.config)
        self.native.config._attn_implementation = "archlab_limite_conversion"
        self.native._archlab_conversion_config = config
        self.native._archlab_conversion_short = None
        self.native._archlab_conversion_decode = False
        self.native._archlab_conversion_position = None
        weight = native.qkv_proj.weight
        self.short_kv_delta = nn.Parameter(weight.new_zeros(2 * native.kv_size, weight.shape[1]))
        self._joint_forward = _native_joint_forward(type(native).forward)

    @property
    def qkv_proj(self):
        return self.native.qkv_proj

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
        if not use_cache and past_key_values is not None:
            raise ValueError("conversion does not read past_key_values with use_cache=False")
        cached_length = 0
        short_cache = None
        if use_cache:
            from transformers import DynamicCache

            if not isinstance(past_key_values, DynamicCache) or torch.is_grad_enabled():
                raise ValueError("conversion cached decoding requires DynamicCache without gradients")
            cached_length = past_key_values.get_seq_length(self.native.layer_idx)
            if cached_length and hidden_states.shape[1] != 1:
                raise ValueError(
                    "conversion requires one full prefill then single-token cached decoding"
                )
            if not hasattr(past_key_values, "archlab_conversion_short"):
                past_key_values.archlab_conversion_short = {}
            short_cache = past_key_values.archlab_conversion_short
            if cached_length and self.native.layer_idx not in short_cache:
                raise ValueError("conversion cache lacks its short-axis history")
            if self.conversion_config.backend == "tilelang" and not self.native.is_global:
                from transformers.cache_utils import DynamicSlidingWindowLayer

                index = self.native.layer_idx
                if index < len(past_key_values.layers) and past_key_values.layers[index].is_sliding:
                    layer = past_key_values.layers[index]
                    capacity = self.native.window_span + 3
                    if layer.sliding_window != capacity:
                        if cached_length:
                            raise ValueError("conversion cache lacks its masked query-group history")
                        past_key_values.layers[index] = DynamicSlidingWindowLayer(
                            sliding_window=capacity
                        )
        delta = F.linear(hidden_states, self.short_kv_delta.to(hidden_states.dtype))
        shape = (*hidden_states.shape[:2], self.native.num_kv_heads, self.native.head_dim)
        short = tuple(
            1 + branch.reshape(shape) for branch in delta.split(self.native.kv_size, dim=-1)
        )
        if cached_length:
            short = tuple(
                torch.cat((old, new), dim=1)
                for old, new in zip(short_cache[self.native.layer_idx], short, strict=True)
            )
            window = min(
                self.conversion_config.short_window,
                short[0].shape[1] if self.native.is_global else self.native.window_span,
            )
            short = tuple(value[:, -window:] for value in short)
        self.native._archlab_conversion_short = short
        self.native._archlab_conversion_decode = bool(cached_length)
        self.native._archlab_conversion_position = cached_length if cached_length else None
        try:
            result = self._joint_forward(
                self.native,
                hidden_states,
                value_embeds,
                cosine,
                sine,
                attention_mask,
                past_key_values,
                use_cache,
                output_attentions,
            )
            if short_cache is not None:
                window = min(
                    self.conversion_config.short_window,
                    short[0].shape[1] if self.native.is_global else self.native.window_span,
                )
                short_cache[self.native.layer_idx] = tuple(
                    value[:, -window:].detach() for value in short
                )
            return result
        finally:
            self.native._archlab_conversion_short = None
            self.native._archlab_conversion_decode = False
            self.native._archlab_conversion_position = None


def replace_limite_attention(model, config: LimiteConversionConfig):
    """Convert every native layer in place on an unmodified HF Limite backbone."""
    backbone = model.model
    if hasattr(backbone, "adapters") or not hasattr(backbone, "layers"):
        raise ValueError("conversion requires the original native Limite backbone")
    if hasattr(backbone, "conversion_config") or any(
        isinstance(layer.self_attn, LimiteSimplicialAttention) for layer in backbone.layers
    ):
        raise ValueError("Limite attention was already converted")
    if len(backbone.layers) != backbone.config.num_hidden_layers:
        raise ValueError("native layer inventory differs from its configuration")
    for layer in backbone.layers:
        attention = layer.self_attn
        if attention.attention_dropout != 0:
            raise ValueError("conversion requires native zero attention dropout")
        if config.backend != "reference" and attention.head_dim != 128:
            raise ValueError("GPU conversion kernels require native head_dim=128")
    for layer in backbone.layers:
        layer.self_attn = LimiteSimplicialAttention(layer.self_attn, config)
    backbone.conversion_config = config
    model.train(model.training)
    return model


def conversion_metadata(model):
    backbone = model.model
    config = backbone.conversion_config
    if any(not isinstance(layer.self_attn, LimiteSimplicialAttention) for layer in backbone.layers):
        raise ValueError("conversion metadata requires every native attention to be replaced")
    return {
        "format": "archlab-limite-conversion-v1",
        "intervention": "replace_attention",
        "mechanism": "joint-softmax-2-simplicial",
        "config": asdict(config),
        "layers": list(range(len(backbone.layers))),
        "short_axis": "K1=1+linear_delta_K1;V1=1+linear_delta_V1;no_norm;no_rope",
        "initialization": "zero_short_deltas;inherited_native_attention_parameters",
        "tilelang_shared_gradient_dtype": "float64" if config.backend == "tilelang" else None,
        "cached_decode_qualified": False,
        "cached_decode_contract": "unpadded_DynamicCache;full_prefill_then_single_token;no_gradients",
        "native_geometry": {
            "hidden_size": backbone.config.hidden_size,
            "query_heads": backbone.config.num_attention_heads,
            "kv_heads": backbone.config.num_key_value_heads,
            "head_dim": backbone.config.head_dim,
            "global_layers": list(backbone.config.global_layers),
            "local_window_span": backbone.config.sliding_window,
            "softmax_scale": backbone.config.attention_softmax_scale,
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Residual attention/delta preludes before Limite's 48 blocks
# ---------------------------------------------------------------------------

SOFTMAX_VARIANTS = ("normal", "simplicial")
DELTA_VARIANTS = ("gdn", "triadic")


@dataclass(frozen=True)
class LimiteAdapterConfig:
    variant: str = "normal"
    short_window: int = 16
    seed: int = 42
    attention_backend: str = "native"
    heads: int = 0
    feature_dim: int = 1
    compensation: int = 0

    def __post_init__(self):
        if self.variant not in SOFTMAX_VARIANTS + DELTA_VARIANTS or self.short_window < 1:
            raise ValueError("invalid adapter variant/window")
        if self.compensation < 0:
            raise ValueError("compensation width must be nonnegative")
        if self.variant in SOFTMAX_VARIANTS:
            oracle = "reference" if self.variant == "simplicial" else "native"
            if self.attention_backend not in (oracle, "tilelang"):
                raise ValueError(f"{self.variant} preludes use the {oracle} or TileLang backend")
            if self.heads or self.feature_dim != 1:
                raise ValueError("softmax preludes inherit the native attention geometry")
        else:
            if self.attention_backend not in ("tilelang", "reference"):
                raise ValueError(
                    "delta preludes use the TileLang or reference backend; the CuTe "
                    "kernels are retired, so re-export with attention_backend=tilelang"
                )
            if self.heads < 1 or (self.variant == "gdn") != (self.feature_dim == 1):
                raise ValueError("GDN has one feature slice; Triadic has more than one")
            if self.feature_dim not in SUPPORTED_FEATURE_DIMS:
                raise ValueError("unsupported Triadic feature dimension")


class _AdapterInterface:
    def __init__(self, reduction):
        self.reduction = reduction

    def get_interface(self, _name, _fallback):
        return self.reduction


@cache
def _attention_forward_with_reduction(forward, reduction):
    return bind_native_forward(
        forward,
        (("ALL_ATTENTION_FUNCTIONS", _AdapterInterface(reduction)),),
        f"{forward.__module__}_{reduction.__module__}_{reduction.__qualname__}",
    )


def _reference_simplicial_reduce(module, q, k, v, _mask, *, scaling, **_kwargs):
    if getattr(module, "_archlab_decode_lengths", None) is not None:
        raise ValueError("the simplicial reference supports unbatched decode only")
    q, k, v = [x.transpose(1, 2).float() for x in (q, k, v)]
    k1, v1 = (x.float() for x in module._short_values)
    long = k.shape[1] if module.is_global else module.window_span
    if q.shape[1] == 1 and k.shape[1] != 1:
        k, v = k[:, -long:], v[:, -long:]
        groups = q.shape[2] // k.shape[2]
        k1, k, v1, v = (x.repeat_interleave(groups, dim=2) for x in (k1, k, v1, v))
        scores = torch.einsum("bhd,bjhd,bkhd->bhjk", q[:, 0], k1, k) * scaling
        probabilities = scores.flatten(-2).softmax(-1).reshape_as(scores)
        out = torch.einsum("bhjk,bjhd,bkhd->bhd", probabilities, v1, v)[:, None]
    else:
        out = reference_simplicial(
            q, k1, k, v1, v, min(module._short_window, long), long, scale=scaling
        )
    return out.to(v.dtype), None


def _tilelang_reduce(module, q, k, v, _mask, *, scaling, **_kwargs):
    q, k, v = [x.transpose(1, 2).contiguous() for x in (q, k, v)]
    short = getattr(module, "_short_values", None)
    long = k.shape[1] if module.is_global else module.window_span
    dynamic_length = getattr(module, "_archlab_dynamic_attention", False)
    if q.shape[1] == 1 and k.shape[1] != 1:
        out = tilelang_decode(
            q,
            k,
            v,
            scaling=scaling,
            short=short,
            lengths=getattr(module, "_archlab_decode_lengths", None),
        )
    else:
        out = tilelang_attention(
            q,
            k,
            v,
            scaling=scaling,
            long_window=long,
            short=short,
            short_window=getattr(module, "_short_window", 1),
            normal_kernel=getattr(module, "_archlab_gqa_kernel", "shared"),
            dynamic_length=dynamic_length,
        )
    return out.to(v.dtype), None


def enable_runtime_sequence_attention(model):
    if model.model.adapter_config["attention_backend"] != "tilelang":
        raise ValueError("runtime sequence attention requires the TileLang backend")
    for adapter in model.model.adapters:
        adapter.native._archlab_dynamic_attention = True


def _attention_preludes(model):
    return [adapter for adapter in model.model.adapters if hasattr(adapter, "native")]


def set_normal_attention_kernel(model, kernel):
    if kernel not in ("shared", "gqa"):
        raise ValueError("normal attention kernel must be shared or gqa")
    config = model.model.adapter_config
    if kernel != "shared" and (
        config["variant"] != "normal" or config["attention_backend"] != "tilelang"
    ):
        raise ValueError("gqa kernels require the normal TileLang variant")
    for adapter in _attention_preludes(model):
        adapter.native._archlab_gqa_kernel = kernel
    model.model.normal_kernel = kernel
    model.archlab_normal_attention_kernel = kernel


class _Compensation(nn.Module):
    def __init__(self, width, intermediate, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 32452843)
            self.gate = nn.Linear(width, intermediate, bias=False)
            self.up = nn.Linear(width, intermediate, bias=False)
            self.down = nn.Linear(intermediate, width, bias=False)
            nn.init.normal_(self.gate.weight, std=0.02)
            nn.init.normal_(self.up.weight, std=0.02)
            nn.init.zeros_(self.down.weight)

    def forward(self, x):
        gate, up, down = (m.weight.to(x.dtype) for m in (self.gate, self.up, self.down))
        return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _compensation(prelude, width, config, index):
    prelude.compensation = (
        _Compensation(width, config.compensation, config.seed + index)
        if config.compensation
        else None
    )


class _PreludeRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def _delta_prelude_parameter_count(width: int, heads: int, feature_dim: int, head_dim: int = 128):
    features = heads * feature_dim
    qkv_channels = 3 * heads * head_dim
    extra_channels = 2 * features if feature_dim > 1 else 0
    common = width * (5 * heads * head_dim) + width + 2 * head_dim + 2
    return (
        common
        + width * heads
        + width * features
        + 2 * features
        + width * extra_channels
        + 4 * (qkv_channels + extra_channels)
    )


def _initialization_generator(seed: int, name: str) -> torch.Generator:
    identity = hashlib.sha256(f"triadic-gdn:{seed}:{name}".encode()).digest()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(identity[:8], "little"))


class _SingleStreamTriadicCore(nn.Module):
    """Single-stream GDN / Triadic mixer preserving exact V4.1 prelude parameter layout and RNG."""

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        feature_dim: int = 4,
        seed: int = 42,
        backend: str = "tilelang",
        head_dim: int = 128,
        norm_eps: float = 1e-6,
        initializer_std: float = 0.02,
    ):
        super().__init__()
        if torch.get_default_device().type not in ("cpu", "meta"):
            raise ValueError("construct on CPU/meta, then move to the execution device")
        self.width = width
        self.query_heads = heads
        self.head_dim = head_dim
        self.feature_dim = feature_dim
        self.backend = backend
        self.norm_eps = norm_eps
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            dim_total = heads * head_dim
            self.read_logits = nn.Parameter(torch.zeros(1))
            self.write_logits = nn.Parameter(torch.zeros(1))
            self.input_norm = _PreludeRMSNorm(width, norm_eps)
            self.q = nn.Linear(width, dim_total, bias=False)
            _k1_unused = nn.Linear(width, dim_total, bias=False)
            self.k = nn.Linear(width, dim_total, bias=False)
            _v1_unused = nn.Linear(width, dim_total, bias=False)
            self.v = nn.Linear(width, dim_total, bias=False)
            self.output_gate = nn.Linear(width, dim_total, bias=False)
            self.output = nn.Linear(dim_total, width, bias=False)
            self.q_norm = _PreludeRMSNorm(head_dim, norm_eps)
            _k1_norm_unused = _PreludeRMSNorm(head_dim, norm_eps)
            self.k_norm = _PreludeRMSNorm(head_dim, norm_eps)
            for mod in (
                self.q,
                _k1_unused,
                self.k,
                _v1_unused,
                self.v,
                self.output_gate,
                self.output,
            ):
                nn.init.normal_(mod.weight, std=initializer_std)
            nn.init.zeros_(self.output.weight)
            del _k1_unused, _v1_unused, _k1_norm_unused

        self.qkv_channels = 3 * heads * head_dim
        features = heads * feature_dim
        extra_channels = 2 * features if feature_dim > 1 else 0
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 15485863)
            self.beta_projection = nn.Linear(width, heads, bias=False)
            self.decay_projection = nn.Linear(width, features, bias=False)
            if feature_dim > 1:
                self.k2 = nn.Linear(width, features, bias=False)
                self.q2 = nn.Linear(width, features, bias=False)
            else:
                self.k2 = self.q2 = None
            self.conv_weight = nn.Parameter(torch.empty(self.qkv_channels + extra_channels, 4))
            nn.init.uniform_(self.conv_weight, -0.5, 0.5)
            for proj in (self.beta_projection, self.decay_projection, self.k2, self.q2):
                if proj is not None:
                    nn.init.normal_(proj.weight, std=initializer_std)
            self.A_log = nn.Parameter(torch.rand(heads, feature_dim).mul(15).add(1).log())
            dt = torch.rand(heads, feature_dim).mul(math.log(100)).add(math.log(0.001)).exp()
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
            nn.init.normal_(
                self.beta_projection.weight,
                std=initializer_std,
                generator=_initialization_generator(seed, "beta"),
            )
            nn.init.uniform_(
                self.conv_weight[: self.qkv_channels],
                -0.5,
                0.5,
                generator=_initialization_generator(seed, "qkv-conv"),
            )

    @staticmethod
    def _l2(x: torch.Tensor, eps: float) -> torch.Tensor:
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        with torch.autocast(
            streams.device.type, dtype=torch.bfloat16, enabled=streams.dtype == torch.bfloat16
        ):
            batch, length = streams.shape[:2]
            read = self.read_logits.float().softmax(-1)
            x = self.input_norm(
                (streams.float() * read[None, None, :, None]).sum(-2).to(streams.dtype)
            )
            projections = (self.q(x), self.k(x), self.v(x))
            with torch.autocast(streams.device.type, enabled=False):
                x32 = x.float()
                parts = [p.float() for p in projections]
                if self.feature_dim > 1:
                    parts += [
                        F.linear(x32, self.k2.weight.float()),
                        F.linear(x32, self.q2.weight.float()),
                    ]
                convolved = causal_conv(
                    torch.cat(parts, -1), self.conv_weight.float(), self.qkv_channels
                )
                channels = self.query_heads * self.head_dim
                q, k, v = convolved[..., : self.qkv_channels].split(channels, -1)
                shape = (batch, length, self.query_heads, self.head_dim)
                q = self._l2(self.q_norm(q.reshape(shape)).float(), self.norm_eps)
                k = self._l2(self.k_norm(k.reshape(shape)).float(), self.norm_eps)
                v = v.reshape(shape)
                f_shape = (batch, length, self.query_heads, self.feature_dim)
                if self.feature_dim > 1:
                    k2, q2 = convolved[..., self.qkv_channels :].chunk(2, -1)
                    k2 = self._l2(F.softplus(k2.reshape(f_shape)), self.norm_eps)
                    q2 = self._l2(F.softplus(q2.reshape(f_shape)), self.norm_eps)
                else:
                    k2 = q2 = x32.new_ones(f_shape)
                g = -self.A_log.float().exp() * F.softplus(
                    F.linear(x32, self.decay_projection.weight.float()).reshape(f_shape)
                    + self.dt_bias.float()
                )
                beta = F.linear(x32, self.beta_projection.weight.float()).sigmoid()
                core_dtype = torch.bfloat16 if self.backend == "tilelang" else x.dtype
                attended = (
                    triadic_gdn_attention(
                        q.to(core_dtype),
                        k.to(core_dtype),
                        v.to(core_dtype),
                        k2,
                        q2,
                        g,
                        beta,
                        backend=self.backend,
                        scale=self.head_dim**-0.5,
                    )
                    .to(x.dtype)
                    .flatten(-2)
                )
            attended = (attended.float() * self.output_gate(x).float().sigmoid()).to(attended.dtype)
            branch = self.output(attended)
            write = 2 * self.write_logits.float().sigmoid()
            return (streams.float() + branch.float().unsqueeze(-2) * write[None, None, :, None]).to(
                streams.dtype
            )


class AttentionPrelude(nn.Module):
    def __init__(self, native_layer, config, index):
        super().__init__()
        self.config, self.index = config, index
        cls = type(native_layer)
        self.upstream = sys.modules[cls.__module__]
        native_config = copy.deepcopy(native_layer.config)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + index)
            self.native = cls(native_config, index)
            nn.init.normal_(self.native.qkv_proj.weight, std=0.02)
            nn.init.zeros_(self.native.o_proj.weight)
            short = nn.Linear(native_config.hidden_size, 2 * self.native.kv_size, bias=False)
            nn.init.normal_(short.weight, std=0.02)
        _compensation(self, native_config.hidden_size, config, index)
        if self.native.attention_dropout != 0:
            raise ValueError("comparison requires native zero dropout")
        if config.variant == "simplicial":
            self.short_kv = short
            self.register_buffer("_inference_short_weight", None, persistent=False)
            self.native._short_window = config.short_window
        if config.attention_backend != "native":
            reduction = (
                _tilelang_reduce
                if config.attention_backend == "tilelang"
                else _reference_simplicial_reduce
            )
            bound = _attention_forward_with_reduction(cls.forward, reduction)
            self.native.forward = MethodType(bound, self.native)
            self.native.config._attn_implementation = "archlab_adapter"
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            for name in (
                "_inference_qkv_weight",
                "_inference_o_weight",
                "_inference_ve_gate",
                "_inference_attn_gate",
            ):
                value = getattr(self.native, name)
                if value is not None:
                    setattr(self.native, name, value.to(torch.bfloat16))
        if self.config.variant == "simplicial":
            self._inference_short_weight = (
                None if mode else self.short_kv.weight.detach().to(torch.bfloat16)
            )
        return self

    def forward(self, hidden, context):
        u = self.upstream
        n = self.native
        x = u.rms_norm(hidden)
        cosine, sine = context["rotary"]
        cache_obj = context["cache"]
        n._archlab_decode_lengths = (
            cache_obj.decode_lengths(n.is_global)
            if hasattr(cache_obj, "decode_lengths")
            else None
        )
        if self.config.variant == "simplicial":
            short_weight = (
                self.short_kv.weight.to(x.dtype) if self.training else self._inference_short_weight
            )
            short = F.linear(x, short_weight)
            k1, v1 = [
                v.view(*x.shape[:2], n.num_kv_heads, n.head_dim)
                for v in short.split(n.kv_size, -1)
            ]
            k1 = u.rms_norm(k1)
            if n.applies_rope:
                k1 = u.apply_rotary(k1, cosine, sine)
            if cache_obj is not None:
                if hasattr(cache_obj, "update_short"):
                    k1, v1 = cache_obj.update_short(k1, v1, self.index)
                else:
                    stored = cache_obj.archlab_short.get(self.index)
                    if stored is not None:
                        if x.shape[1] != 1:
                            raise ValueError("cached continuation must have one token")
                        k1, v1 = [
                            torch.cat((old, new), 1)[:, -self.config.short_window :]
                            for old, new in zip(stored, (k1, v1), strict=True)
                        ]
                    cache_obj.archlab_short[self.index] = [
                        t[:, -self.config.short_window :].detach() for t in (k1, v1)
                    ]
            n._short_values = (k1, v1)
        mask = context["masks"]["full_attention" if n.is_global else "sliding_attention"]
        delta, _ = n(x, context["values"], cosine, sine, mask, cache_obj, cache_obj is not None, False)
        if self.compensation is not None:
            delta = delta.float() + self.compensation(x).float()
        return (hidden.float() + delta.float()).to(hidden.dtype)


class DeltaPrelude(nn.Module):
    """Single-stream GDN/Triadic mixer, without RoPE, masks or a decode cache."""

    def __init__(self, native_layer, config, index):
        super().__init__()
        self.config, self.index = config, index
        width = native_layer.config.hidden_size
        self.upstream = sys.modules[type(native_layer).__module__]
        self.core = _SingleStreamTriadicCore(
            width,
            config.heads,
            feature_dim=config.feature_dim,
            seed=config.seed + index,
            backend=config.attention_backend,
        )
        _compensation(self, width, config, index)

    def forward(self, hidden, context):
        if context["cache"] is not None:
            raise ValueError("delta preludes have no qualified cached decode")
        mixed = self.core(hidden.unsqueeze(-2)).squeeze(-2)
        if self.compensation is None:
            return mixed
        x = self.upstream.rms_norm(hidden)
        return (mixed.float() + self.compensation(x).float()).to(hidden.dtype)


def prelude_parameters(native_layer, config):
    width = native_layer.config.hidden_size
    if config.variant in DELTA_VARIANTS:
        core = _delta_prelude_parameter_count(width, config.heads, config.feature_dim)
    else:
        core = sum(parameter.numel() for parameter in native_layer.parameters())
        if config.variant == "simplicial":
            core += width * 2 * native_layer.kv_size
    return core + 3 * width * config.compensation


def matched_compensation(native_layers, configs, *, anchor=64, alignment=8):
    layers = list(native_layers)
    width = layers[0].config.hidden_size

    def total(cfg):
        return sum(prelude_parameters(layer, cfg) for layer in layers)

    target = total(
        LimiteAdapterConfig(
            variant="simplicial", short_window=16, compensation=anchor, attention_backend="reference"
        )
    )
    unit = 3 * width * alignment * len(layers)
    result = {}
    for name, cfg in configs.items():
        core = total(replace(cfg, compensation=0))
        intermediate = max(0, round((target - core) / unit)) * alignment
        matched = total(replace(cfg, compensation=intermediate))
        result[name] = (intermediate, matched, abs(matched - target) / target)
    return result


class PreludeBackbone(nn.Module):
    def __init__(self, base, config):
        super().__init__()
        self.base = base
        prelude = DeltaPrelude if config.variant in DELTA_VARIANTS else AttentionPrelude
        self.adapters = nn.ModuleList(
            [prelude(layer.self_attn, config, i) for i, layer in enumerate(base.layers)]
        )
        self.adapter_config = {
            **asdict(config),
            "native_shape": {
                "width": base.config.hidden_size,
                "query_heads": base.config.num_attention_heads,
                "kv_heads": base.config.num_key_value_heads,
                "head_dim": base.config.head_dim,
                "local_span": base.config.sliding_window,
                "global_layers": base.config.global_layers,
                "softmax_scale": base.config.attention_softmax_scale,
            },
            "placement": "embedding prelude before native input norm; subsequent preludes before next MUDD/taps",
        }
        self._context = None
        self._bounds = None
        self.trainable_mode = "adapter"
        self.normal_kernel = "shared"
        self._handles = [base.embed_tokens.register_forward_hook(self._embedding)]
        for i, layer in enumerate(base.layers[:-1]):
            self._handles.append(layer.register_forward_hook(self._after(i + 1)))

    @property
    def config(self):
        return self.base.config

    @property
    def embed_tokens(self):
        return self.base.embed_tokens

    def _apply_adapter(self, index, hidden):
        if self._bounds is None:
            replay = getattr(self, "_native_replay", None)
            if replay and replay["checkpoint"] and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                return checkpoint(self.adapters[index], hidden, self._context, use_reentrant=False)
            return self.adapters[index](hidden, self._context)
        if self._context["cache"] is not None:
            raise ValueError("generation requires unpadded prompt groups")
        outputs = []
        for row, (left, right) in enumerate(self._bounds):
            x = hidden[row : row + 1, left:right]
            positions = torch.arange(right - left, device=x.device)[None]
            rotary = self.base.rotary_emb(positions)
            values = self._context["values"]
            context = {
                "rotary": rotary,
                "cache": None,
                "values": values[row : row + 1, left:right] if values is not None else None,
                "masks": self._masks(x, positions, None, None),
            }
            outputs.append(
                F.pad(self.adapters[index](x, context), (0, 0, left, hidden.shape[1] - right))
            )
        return torch.cat(outputs)

    def _embedding(self, _module, _args, output):
        return self._apply_adapter(0, output)

    def _after(self, index):
        def apply(_module, _args, output):
            return (self._apply_adapter(index, output[0]), *output[1:])

        return apply

    def train(self, mode=True):
        super().train(mode)
        self.base.train(mode if self.trainable_mode == "full" else False)
        return self

    def _masks(self, hidden, positions, mask, cache_obj):
        if hasattr(cache_obj, "decode_masks"):
            return cache_obj.decode_masks()
        if (
            getattr(self, "_share_training_masks", False)
            and cache_obj is None
            and self.base.config._attn_implementation == "sdpa"
        ):
            shared = shared_training_masks(hidden, positions, mask, int(self.config.sliding_window))
            if shared is not None:
                return shared
        replay = getattr(self, "_native_replay", None)
        if replay and cache_obj is None:
            if mask is not None and (
                not isinstance(mask, torch.Tensor)
                or mask.shape != hidden.shape[:2]
                or not bool((mask == 1).all())
            ):
                raise ValueError("native replay requires unpadded token rows")
            expected = torch.arange(hidden.shape[1], device=hidden.device)[None].expand(
                hidden.shape[0], -1
            )
            if positions.shape != expected.shape or not torch.equal(positions, expected):
                raise ValueError("native replay requires contiguous positions starting at zero")
            return native_replay_masks(
                hidden.shape[1], int(self.config.sliding_window), hidden.device, replay["backend"]
            )
        u = self.adapters[0].upstream
        kw = {
            "config": self.base.config,
            "inputs_embeds": hidden,
            "attention_mask": mask,
            "past_key_values": cache_obj,
            "position_ids": positions,
        }
        if cache_obj is not None and hidden.shape[1] == 1:
            return {"full_attention": None, "sliding_attention": None}
        return {
            "full_attention": u.create_causal_mask(**kw),
            "sliding_attention": u.create_sliding_window_causal_mask(**kw),
        }

    def forward(self, *args, **kwargs):
        from transformers import DynamicCache

        ids = kwargs.get("input_ids", args[0] if args else None)
        use_cache = kwargs.get("use_cache", True)
        cache_obj = kwargs.get("past_key_values")
        native_cache = None
        if use_cache:
            if cache_obj is None:
                cache_obj = DynamicCache(config=self.base.config)
                kwargs["past_key_values"] = cache_obj
            if not hasattr(cache_obj, "archlab_native_preludes"):
                cache_obj.archlab_native_preludes = DynamicCache(config=self.base.config)
                cache_obj.archlab_native_preludes.archlab_short = {}
            native_cache = cache_obj.archlab_native_preludes
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("position_ids")
        if positions is None:
            if isinstance(mask, torch.Tensor):
                positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -ids.shape[1] :]
            else:
                offset = cache_obj.get_seq_length() if cache_obj is not None else 0
                positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)[
                    None
                ].expand(ids.shape[0], -1)
        shape = torch.empty(
            (*ids.shape, 0), dtype=self.base.embed_tokens.weight.dtype, device=ids.device
        )
        masks = self._masks(shape, positions, mask, native_cache)
        self._context = {
            "rotary": self.base.rotary_emb(positions),
            "values": self.base._value_embeddings(ids),
            "cache": native_cache,
            "masks": masks,
        }
        self._bounds = None
        known_unpadded = (
            cache_obj is not None
            and bool(getattr(cache_obj, "archlab_no_padding", False))
            and ids.shape[1] == 1
        )
        if (
            isinstance(mask, torch.Tensor)
            and mask.ndim == 2
            and not known_unpadded
            and not bool(mask.all())
        ):
            self._bounds = []
            for row in mask:
                p = row.nonzero().flatten()
                if not len(p):
                    raise ValueError("empty row")
                left, right = int(p[0]), int(p[-1]) + 1
                if not bool(row[left:right].all()):
                    raise ValueError("noncontiguous mask")
                self._bounds.append((left, right))
        if cache_obj is not None and self._bounds is None:
            cache_obj.archlab_no_padding = True
        if len(args) <= 1 and (cache_obj is None or hasattr(cache_obj, "decode_masks")):
            kwargs = dict(kwargs, attention_mask=masks, position_ids=positions)
        return self.base(*args, **kwargs)


_MECHANISMS = {
    "normal": "pairwise-softmax",
    "simplicial": "joint-softmax-2-simplicial",
    "gdn": "gated-delta-rule",
    "triadic": "joint-key-triadic-gated-delta-rule",
}


def _output_weights(prelude):
    yield (
        prelude.core.output.weight
        if isinstance(prelude, DeltaPrelude)
        else prelude.native.o_proj.weight
    )
    if prelude.compensation is not None:
        yield prelude.compensation.down.weight


def insertion_metadata(model):
    backbone = model.model
    zero = all(
        not weight.count_nonzero()
        for prelude in backbone.adapters
        for weight in _output_weights(prelude)
    )
    return {
        "format": "archlab-limite-insertion-v1",
        "intervention": "insert_residual_prelude",
        "mechanism": _MECHANISMS[backbone.adapter_config["variant"]],
        "config": {key: backbone.adapter_config[key] for key in asdict(LimiteAdapterConfig())},
        "layers": list(range(len(backbone.adapters))),
        "parameters": sum(p.numel() for p in backbone.adapters.parameters()),
        "trainable_mode": backbone.trainable_mode,
        "output_state": "zero" if zero else "trained",
    }


def install_adapters(model, config):
    if isinstance(model.model, PreludeBackbone):
        raise ValueError("adapters already installed")
    model.requires_grad_(False)
    device = next(model.parameters()).device
    model.model = PreludeBackbone(model.model, config).to(device=device)
    model.train()
    return model


def set_trainable_mode(model, mode):
    if mode not in ("adapter", "full"):
        raise ValueError("invalid Limite trainable mode")
    model.requires_grad_(mode == "full")
    model.model.adapters.requires_grad_(True)
    model.model.trainable_mode = mode
    model.train()
    return model


# ---------------------------------------------------------------------------
# Part 3: GQA-Native TileLang Hybrid Attention Transplantation (Direction 2)
# ---------------------------------------------------------------------------

HYBRID_TOPOLOGIES = (
    "normal",
    "simplicial-w2",
    "triadic-e16",
    "hybrid-36-lin-only",
    "hybrid-12-full-only",
    "hybrid-24-full-then-lin",
    "hybrid-24-lin-then-full",
    "hybrid-24-interleaved",
    "hybrid-36-p31",
    "hybrid-12-p13",
)


def resolve_hybrid_schedule(
    topology: str,
    num_layers: int = 48,
    global_layers: tuple[int, ...] | list[int] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47),
) -> tuple[str, ...]:
    """Resolve a named topology into an explicit per-layer tuple of ('normal'|'simplicial'|'triadic').

    Notice the exact 24:24 iso-param & iso-FLOP symmetry across ALL context lengths:
      - hybrid-24-full-then-lin: 24 simplicial (6 global + 18 local) -> 24 triadic
      - hybrid-24-lin-then-full: 24 triadic -> 24 simplicial (6 global + 18 local)
      - hybrid-24-interleaved:   24 simplicial (6 global + 18 local) interleaved with 24 triadic
    And the exact 2x2 factorial decomposition of 4-layer blocks (3 local SWA + 1 global full):
      - normal:              36 local normal  + 12 global normal
      - hybrid-36-lin-only:  36 local triadic + 12 global normal      (linear-conversion-only)
      - hybrid-12-full-only: 36 local normal  + 12 global simplicial  (full-conversion-only)
      - hybrid-36-p31:       36 local triadic + 12 global simplicial  (joint hybrid)
    """
    if num_layers < 8 or num_layers % 8 != 0:
        raise ValueError("hybrid schedule requires num_layers divisible by 8")
    half = num_layers // 2
    globals_set = set(global_layers)
    if topology == "normal":
        return ("normal",) * num_layers
    if topology in ("simplicial", "simplicial-w2"):
        return ("simplicial",) * num_layers
    if topology in ("triadic", "triadic-e16"):
        return ("triadic",) * num_layers
    if topology == "hybrid-36-lin-only":
        return tuple("normal" if idx in globals_set else "triadic" for idx in range(num_layers))
    if topology == "hybrid-12-full-only":
        return tuple("simplicial" if idx in globals_set else "normal" for idx in range(num_layers))
    if topology == "hybrid-24-full-then-lin":
        return ("simplicial",) * half + ("triadic",) * half
    if topology == "hybrid-24-lin-then-full":
        return ("triadic",) * half + ("simplicial",) * half
    if topology == "hybrid-24-interleaved":
        # Each 8-layer superblock places simplicial at (2, 3_global, 5, 6) and triadic at (0, 1, 4, 7_global)
        # yielding 24 simplicial (6 global + 18 local) and 24 triadic — identical params & FLOPs at every N!
        pattern = (
            "triadic",
            "triadic",
            "simplicial",
            "simplicial",
            "triadic",
            "simplicial",
            "simplicial",
            "triadic",
        )
        return pattern * (num_layers // 8)
    if topology == "hybrid-36-p31":
        # 3:1 anchor hybrid: 36 local layers -> Triadic-GDN, 12 global NoPE anchors -> Simplicial-W2
        return tuple("simplicial" if idx in globals_set else "triadic" for idx in range(num_layers))
    if topology == "hybrid-12-p13":
        # 1:3 hybrid: first layer of every 4-layer group -> Triadic-GDN, remaining 3 -> Simplicial-W2
        return ("triadic", "simplicial", "simplicial", "simplicial") * (num_layers // 4)
    raise ValueError(f"unknown hybrid topology: {topology!r}; expected one of {HYBRID_TOPOLOGIES}")


def _triadic_generator(seed: int, layer: int, name: str) -> torch.Generator:
    identity = hashlib.sha256(f"archlab-hybrid-triadic:{seed}:{layer}:{name}".encode()).digest()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(identity[:8], "little"))


def _hybrid_cached_decode_softmax(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    short: tuple[torch.Tensor, torch.Tensor] | None,
    cache_obj: HybridInferenceCache,
    scaling: float,
) -> torch.Tensor:
    """Exact zero-copy KV/short-window prefill & single-token decode for normal and simplicial layers."""
    layer_idx = module.layer_idx
    pos = cache_obj.seq_len
    t_q = query.shape[2]
    if pos + t_q > cache_obj.max_seq_len:
        raise ValueError("HybridInferenceCache capacity exceeded")
    k_buf, v_buf = cache_obj.kv[layer_idx]
    k_buf[:, :, pos : pos + t_q].copy_(key)
    v_buf[:, :, pos : pos + t_q].copy_(value)
    if short is not None:
        k1_buf, v1_buf = cache_obj.short[layer_idx]
        k1_buf[:, pos : pos + t_q].copy_(short[0])
        v1_buf[:, pos : pos + t_q].copy_(short[1])

    if t_q > 1:
        if pos != 0:
            raise ValueError("multi-token prefill requires empty HybridInferenceCache (pos == 0)")
        q_t = query.transpose(1, 2).contiguous()
        k_t = key.transpose(1, 2).contiguous()
        v_t = value.transpose(1, 2).contiguous()
        long_window = k_t.shape[1] if module.is_global else module.window_span
        short_window = min(getattr(module, "_archlab_short_window", 1), long_window)
        if getattr(module, "_archlab_backend", "tilelang") == "reference":
            if short is None:
                allowed = torch.arange(t_q, device=q_t.device)
                age = allowed[:, None] - allowed[None, :]
                mask = (age >= 0) & (age < long_window)
                return (
                    F.scaled_dot_product_attention(
                        query, key, value, attn_mask=mask, scale=scaling, enable_gqa=True
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
            return reference_simplicial(
                q_t.float(),
                short[0].float(),
                k_t.float(),
                short[1].float(),
                v_t.float(),
                short_window,
                long_window,
                scale=scaling,
            ).to(value.dtype)
        return tilelang_attention(
            q_t,
            k_t,
            v_t,
            scaling=scaling,
            long_window=long_window,
            short=short,
            short_window=short_window,
            normal_kernel="gqa",
            dynamic_length=True,
            shared_gradient_dtype=torch.float32,
            simplicial_kernel=getattr(module, "_archlab_simplicial_kernel", "key_owned"),
        ).to(value.dtype)

    # Single-token decode at exact position `pos`
    end = pos + 1
    long_span = end if module.is_global else module.window_span
    start = max(0, end - long_span)
    k_slice = k_buf[:, :, start:end]
    v_slice = v_buf[:, :, start:end]
    if short is None:
        return (
            F.scaled_dot_product_attention(
                query,
                k_slice,
                v_slice,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=scaling,
                enable_gqa=True,
            )
            .transpose(1, 2)
            .contiguous()
        )
    short_window = min(getattr(module, "_archlab_short_window", 1), long_span)
    s_start = max(0, end - short_window)
    k1_slice = cache_obj.short[layer_idx][0][:, s_start:end]
    v1_slice = cache_obj.short[layer_idx][1][:, s_start:end]
    b, hq, _, d = query.shape
    hk = k_slice.shape[1]
    g = hq // hk
    w1_eff = k1_slice.shape[1]
    l_slice = k_slice.shape[2]
    q_f = query[:, :, 0, :].float().view(b, hk, g, 1, d)
    k1_f = k1_slice.float().permute(0, 2, 1, 3).unsqueeze(2)
    qk1 = (q_f * k1_f).reshape(b, hk, g * w1_eff, d)
    scores = torch.matmul(qk1, k_slice.float().transpose(-1, -2)) * float(scaling)
    probs = (
        scores.view(b, hk, g, w1_eff * l_slice)
        .softmax(dim=-1)
        .view(b, hk, g * w1_eff, l_slice)
    )
    u = torch.matmul(probs, v_slice.float()).view(b, hk, g, w1_eff, d)
    v1_f = v1_slice.float().permute(0, 2, 1, 3).unsqueeze(2)
    return (u * v1_f).sum(dim=3).reshape(b, 1, hq, d).to(value.dtype)


def _causal_conv4(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cache_obj: HybridInferenceCache | None = None,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Exact 4-tap depthwise causal mix over [B, T, C] with [C, 4] weights and optional [B, 3, C] cache."""
    t = x.shape[1]
    w = weight.float()
    if cache_obj is not None:
        prev = cache_obj.triadic_conv_state.get(layer_idx)
        if t == 1 and prev is not None:
            cur = x.float()
            out = (
                prev[:, 0:1] * w[:, 0]
                + prev[:, 1:2] * w[:, 1]
                + prev[:, 2:3] * w[:, 2]
                + cur * w[:, 3]
            ).to(x.dtype)
            cache_obj.triadic_conv_state[layer_idx] = torch.cat((prev[:, 1:], cur), dim=1)
            return out
        p = F.pad(x.float(), (0, 0, 3, 0))
        cache_obj.triadic_conv_state[layer_idx] = p[:, -3:].contiguous()
    else:
        p = F.pad(x.float(), (0, 0, 3, 0))
    return (
        p[:, :t] * w[:, 0]
        + p[:, 1 : t + 1] * w[:, 1]
        + p[:, 2 : t + 2] * w[:, 2]
        + p[:, 3 : t + 3] * w[:, 3]
    ).to(x.dtype)


def _hybrid_tilelang_reduce(module, query, key, value, mask, *, scaling, dropout=0.0, **kwargs):
    """Unified GQA-native TileLang / reference reduction for normal, simplicial, triadic, and expanded variants."""
    if dropout or kwargs.get("output_attentions", False) or mask is not None:
        raise ValueError("hybrid attention requires unpadded causal sequences and zero dropout")
    use_cache = bool(kwargs.get("use_cache", False))
    cache_obj = kwargs.get("past_key_values")
    backend = getattr(module, "_archlab_backend", "tilelang")
    conversion = getattr(module, "_archlab_conversion_context", None)
    if conversion is not None:
        if use_cache or cache_obj is not None:
            raise ValueError("expanded attention conversion requires unpadded causal sequences without KV caches")
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        variant = getattr(module, "_archlab_variant", None)
        if variant in ("gdn", "kda"):
            operator, g, beta = conversion
            out = operator.reduce(q, k, v, g, beta, scale=scaling, doc_id=kwargs.get("doc_id"))
        else:
            operator, logits = conversion
            out = operator.reduce(q, k, v, logits, scaling=scaling)
        return out.to(value.dtype), None
    triadic = getattr(module, "_archlab_triadic", None)

    if triadic is not None:
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        k2, q2, g, beta, conv_weight, out_scale = triadic
        if use_cache:
            if not isinstance(cache_obj, HybridInferenceCache) or torch.is_grad_enabled():
                raise ValueError("cached triadic decode requires HybridInferenceCache under no_grad")
            if q.shape[1] != 1 and cache_obj.seq_len != 0:
                raise ValueError("multi-token prefill requires empty HybridInferenceCache")
        if (
            conv_weight is not None
            and backend == "tilelang"
            and not use_cache
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and q.shape[-1] == 128
        ):
            hq, hk = q.shape[2], k.shape[2]
            cw_q, cw_k, cw_v = conv_weight.view(hq + 2 * hk, 128, 4).split((hq, hk, hk), dim=0)
            q = tilelang_conv4_norm(q, cw_q, normalize=True)
            k = tilelang_conv4_norm(k, cw_k, normalize=True)
            v = tilelang_conv4_norm(v, cw_v, normalize=False)
        else:
            if conv_weight is not None:
                b_sz, t_len, hq, d_sz = q.shape
                hk = k.shape[2]
                qkv = torch.cat(
                    (q.reshape(b_sz, t_len, -1), k.reshape(b_sz, t_len, -1), v.reshape(b_sz, t_len, -1)),
                    dim=-1,
                )
                qkv = _causal_conv4(
                    qkv,
                    conv_weight,
                    cache_obj=cache_obj if use_cache else None,
                    layer_idx=module.layer_idx,
                )
                q_flat, k_flat, v_flat = qkv.split((hq * d_sz, hk * d_sz, hk * d_sz), dim=-1)
                q = q_flat.reshape(b_sz, t_len, hq, d_sz)
                k = k_flat.reshape(b_sz, t_len, hk, d_sz)
                v = v_flat.reshape(b_sz, t_len, hk, d_sz)
            q = F.normalize(q.float(), dim=-1, eps=1e-6).to(q.dtype)
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(k.dtype)
        # q and k already have unit L2 norm (||q||_2 = ||k||_2 = 1), so read_scale = 1.0 avoids double D^-0.5 attenuation.
        read_scale = 1.0
        if use_cache:
            if q.shape[1] == 1 and cache_obj.seq_len > 0:
                out, next_state = triadic_gdn_step(
                    q,
                    k,
                    v,
                    k2,
                    q2,
                    g,
                    beta,
                    cache_obj.triadic_state[module.layer_idx],
                    scale=read_scale,
                )
                cache_obj.triadic_state[module.layer_idx] = next_state
            else:
                out, final_state = triadic_gdn_prefill(
                    q, k, v, k2, q2, g, beta, backend=backend, scale=read_scale
                )
                cache_obj.triadic_state[module.layer_idx] = final_state
        elif backend == "tilelang" and torch.compiler.is_compiling():
            out = compiled_triadic_gdn(q, k, v, k2, q2, g, beta, scale=read_scale)
        else:
            out = triadic_gdn_attention(q, k, v, k2, q2, g, beta, backend=backend, scale=read_scale)
        if out_scale is not None:
            out = (out.float() * out_scale.float().view(1, 1, -1, 1)).to(value.dtype)
        else:
            out = out.to(value.dtype)
        return out, None

    short = getattr(module, "_archlab_short", None)
    if use_cache:
        if not isinstance(cache_obj, HybridInferenceCache) or torch.is_grad_enabled():
            raise ValueError("cached hybrid decode requires HybridInferenceCache under no_grad")
        return (
            _hybrid_cached_decode_softmax(module, query, key, value, short, cache_obj, scaling),
            None,
        )

    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    long_window = k.shape[1] if module.is_global else module.window_span
    short_window = min(getattr(module, "_archlab_short_window", 1), long_window)
    simplicial_kernel = getattr(module, "_archlab_simplicial_kernel", "key_owned")

    if backend == "reference":
        if short is None:
            positions = torch.arange(q.shape[1], device=q.device)
            age = positions[:, None] - positions[None, :]
            allowed = (age >= 0) & (age < long_window)
            return (
                F.scaled_dot_product_attention(
                    query, key, value, attn_mask=allowed, scale=scaling, enable_gqa=True
                )
                .transpose(1, 2)
                .contiguous(),
                None,
            )
        out = reference_simplicial(
            q.float(),
            short[0].float(),
            k.float(),
            short[1].float(),
            v.float(),
            short_window,
            long_window,
            scale=scaling,
        )
        return out.to(value.dtype), None

    wide = getattr(module, "_archlab_wide_grad", False)
    if torch.compiler.is_compiling():
        out = compiled_tilelang_attention(
            q,
            k,
            v,
            scaling=scaling,
            long_window=long_window,
            short=short,
            short_window=short_window,
            simplicial_kernel=simplicial_kernel,
            wide=wide,
        )
    else:
        out = tilelang_attention(
            q,
            k,
            v,
            scaling=scaling,
            long_window=long_window,
            short=short,
            short_window=short_window,
            normal_kernel="gqa",
            dynamic_length=False,
            shared_gradient_dtype=torch.float64 if (short is not None and wide) else torch.float32,
            simplicial_kernel=simplicial_kernel,
        )
    return out.to(value.dtype), None


class _HybridAttentionInterface:
    def get_interface(self, _name, _fallback):
        return _hybrid_tilelang_reduce


_HYBRID_INTERFACE = _HybridAttentionInterface()


@cache
def _bound_hybrid_forward(forward):
    return bind_native_forward(
        forward,
        (("ALL_ATTENTION_FUNCTIONS", _HYBRID_INTERFACE),),
        "hybrid_tilelang_attention",
        owned_namespace=True,
    )


class LimiteHybridAttentionReplacement(nn.Module):
    """Per-layer replacement attention ('normal' | 'simplicial' | 'triadic') preserving native Limite projections."""

    def __init__(
        self,
        native,
        variant: str,
        *,
        short_window: int = 2,
        feature_dim: int = 16,
        seed: int = 42,
        backend: str = "tilelang",
        simplicial_kernel: str = "key_owned",
        wide_grad: bool = False,
        use_short_conv: bool = True,
    ):
        super().__init__()
        if variant not in ("normal", "simplicial", "triadic"):
            raise ValueError(f"unknown hybrid layer variant: {variant}")
        if type(short_window) is not int or not 1 <= short_window <= 64:
            raise ValueError("short_window must be an integer in [1, 64]")
        if backend not in ("tilelang", "reference"):
            raise ValueError("backend must be tilelang or reference")
        if native.attention_dropout != 0 or (backend == "tilelang" and native.head_dim != 128):
            raise ValueError("TileLang replacement requires zero dropout and head_dim=128")
        self.native = native
        self.variant = variant
        self.short_window = short_window
        self.feature_dim = feature_dim if variant == "triadic" else None
        self.seed = seed
        self.backend = backend
        self.use_short_conv = bool(use_short_conv) if variant == "triadic" else False
        native.config = copy.deepcopy(native.config)
        native.config._attn_implementation = "archlab_hybrid"
        native._archlab_short = None
        native._archlab_triadic = None
        native._archlab_short_window = short_window
        native._archlab_backend = backend
        native._archlab_simplicial_kernel = simplicial_kernel
        native._archlab_wide_grad = wide_grad

        if variant == "simplicial":
            self.short_kv_delta = nn.Parameter(
                native.qkv_proj.weight.new_zeros(2 * native.kv_size, native.qkv_proj.weight.shape[1])
            )
        elif variant == "triadic":
            if type(feature_dim) is not int or feature_dim not in SUPPORTED_FEATURE_DIMS:
                raise ValueError(f"triadic feature_dim must be one of {SUPPORTED_FEATURE_DIMS}")
            width = native.qkv_proj.weight.shape[1]
            hq, hk = native.num_heads, native.num_kv_heads
            device, layer = native.qkv_proj.weight.device, native.layer_idx
            features = [("q2", hq, feature_dim), ("k2", hk, feature_dim)] if feature_dim > 1 else []
            for name, heads, slices in [*features, ("decay", hk, feature_dim), ("beta", hk, 1)]:
                tensors = [
                    torch.empty(slices, width, dtype=torch.float32).normal_(
                        std=0.02, generator=_triadic_generator(seed, layer, f"{name}:{head}")
                    )
                    for head in range(heads)
                ]
                setattr(
                    self, "triadic_" + name, nn.Parameter(torch.cat(tensors, dim=0).to(device))
                )
            a_log, dt_bias = [], []
            for head in range(hk):
                a = (
                    torch.rand(feature_dim, generator=_triadic_generator(seed, layer, f"A:{head}"))
                    .mul(15)
                    .add(1)
                )
                dt = (
                    torch.rand(feature_dim, generator=_triadic_generator(seed, layer, f"dt:{head}"))
                    .mul(math.log(100))
                    .add(math.log(0.001))
                    .exp()
                )
                a_log.append(a.log())
                dt_bias.append(dt + torch.log(-torch.expm1(-dt)))
            self.triadic_A_log = nn.Parameter(torch.stack(a_log).to(device))
            self.triadic_dt_bias = nn.Parameter(torch.stack(dt_bias).to(device))
            self.triadic_out_scale = nn.Parameter(
                torch.full((hq,), 2.0, dtype=torch.float32, device=device)
            )
            if self.use_short_conv:
                conv_channels = native.q_size + 2 * native.kv_size
                conv_init = torch.zeros(conv_channels, 4, dtype=torch.float32, device=device)
                conv_init[:, -1] = 1.0
                self.triadic_conv_weight = nn.Parameter(conv_init)
            else:
                self.register_parameter("triadic_conv_weight", None)

        self._native_forward = _bound_hybrid_forward(type(native).forward)

    @property
    def qkv_proj(self):
        return self.native.qkv_proj

    @property
    def is_global(self) -> bool:
        return self.native.is_global

    @property
    def layer_idx(self) -> int:
        return self.native.layer_idx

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
        if self.variant == "simplicial":
            delta = F.linear(hidden_states, self.short_kv_delta.to(hidden_states.dtype))
            shape = (*hidden_states.shape[:2], self.native.num_kv_heads, self.native.head_dim)
            self.native._archlab_short = tuple(
                1 + branch.reshape(shape) for branch in delta.split(self.native.kv_size, dim=-1)
            )
        elif self.variant == "triadic":

            def projection(weight):
                return F.linear(hidden_states, weight.to(hidden_states.dtype)).float()

            prefix = (*hidden_states.shape[:2],)
            key_shape = (*prefix, self.native.num_kv_heads, self.feature_dim)
            query_shape = (*prefix, self.native.num_heads, self.feature_dim)
            if self.feature_dim == 1:
                k2 = torch.ones(key_shape, dtype=torch.float32, device=hidden_states.device)
                q2 = torch.ones(query_shape, dtype=torch.float32, device=hidden_states.device)
            else:
                k2 = F.normalize(
                    F.softplus(projection(self.triadic_k2).reshape(key_shape)), dim=-1, eps=1e-6
                )
                q2 = F.normalize(
                    F.softplus(projection(self.triadic_q2).reshape(query_shape)), dim=-1, eps=1e-6
                )
            g = -self.triadic_A_log.exp() * F.softplus(
                projection(self.triadic_decay).reshape(key_shape) + self.triadic_dt_bias
            )
            beta = projection(self.triadic_beta).sigmoid()
            self.native._archlab_triadic = (
                k2,
                q2,
                g,
                beta,
                self.triadic_conv_weight,
                self.triadic_out_scale,
            )
        try:
            return self._native_forward(
                self.native,
                hidden_states,
                value_embeds,
                cosine,
                sine,
                attention_mask,
                past_key_values,
                use_cache,
                output_attentions,
            )
        finally:
            self.native._archlab_short = None
            self.native._archlab_triadic = None


def replace_hybrid_limite_attention(
    model,
    topology_or_schedule: str | tuple[str, ...] | list[str],
    *,
    short_window: int = 2,
    feature_dim: int = 16,
    seed: int = 42,
    backend: str = "tilelang",
    simplicial_kernel: str = "key_owned",
    wide_grad: bool = False,
    use_short_conv: bool = True,
):
    """Replace native Limite attention layers per a hybrid topology while keeping FFNs and MUDD intact."""
    layers = model.model.layers
    if hasattr(model.model, "adapters") or any(
        isinstance(layer.self_attn, (LimiteHybridAttentionReplacement, LimiteSimplicialAttention))
        for layer in layers
    ):
        raise ValueError("expected an unmodified Limite base")
    if isinstance(topology_or_schedule, str):
        topology = topology_or_schedule
        schedule = resolve_hybrid_schedule(
            topology, len(layers), tuple(model.config.global_layers)
        )
    else:
        topology = "custom"
        schedule = tuple(topology_or_schedule)
        if len(schedule) != len(layers):
            raise ValueError("schedule length differs from model layer count")
    for _idx, (layer, kind) in enumerate(zip(layers, schedule, strict=True)):
        layer.self_attn = LimiteHybridAttentionReplacement(
            layer.self_attn,
            kind,
            short_window=short_window,
            feature_dim=feature_dim,
            seed=seed,
            backend=backend,
            simplicial_kernel=simplicial_kernel,
            wide_grad=wide_grad,
            use_short_conv=use_short_conv,
        )
    model.hybrid_topology = topology
    model.hybrid_schedule = schedule
    model.hybrid_short_window = short_window
    model.hybrid_feature_dim = feature_dim
    model.hybrid_seed = seed
    model.hybrid_backend = backend
    model.hybrid_simplicial_kernel = simplicial_kernel
    model.hybrid_use_short_conv = bool(use_short_conv)
    model.train(model.training)
    return model


def load_hybrid_limite(
    snapshot: str | Path,
    topology: str = "normal",
    *,
    short_window: int = 2,
    feature_dim: int = 16,
    seed: int = 42,
    device: str | torch.device = "cuda",
    backend: str = "tilelang",
    simplicial_kernel: str = "key_owned",
    use_short_conv: bool = True,
    verify_weights: bool = False,
    precision: str = "bf16",
    fp4_tail_layers: int = 8,
    nvfp4_use_sr: bool = True,
    nvfp4_use_4over6: bool = True,
    mlp_activation: str = "swiglu",
    mlp_softcap: float = 30.0,
    qk_norm_mode: str = "rmsnorm",
    qk_l2_clip_threshold: float = 8.0,
    block_attn_res: bool = False,
    block_attn_res_interval: int = 8,
    use_tilelang_fused_ops: bool = False,
):
    """Load verified Limite-1B Base/Violetto onto `device` and install the requested hybrid topology."""
    snapshot = Path(snapshot)
    receipt = json.loads((snapshot / "DOWNLOAD_VERIFIED.json").read_text())
    parent_repo = receipt.get("repo")
    parent_revision = receipt.get("revision")
    if parent_repo not in VERIFIED_LIMITE_PUBLISHERS or VERIFIED_LIMITE_PUBLISHERS[parent_repo] != parent_revision:
        raise ValueError("expected a verified Limite-1B Base or Violetto snapshot")
    expected = {item["path"]: item["sha256"] for item in receipt["files"]}
    for name in ("config.json", "model.safetensors") if verify_weights else ("config.json",):
        if _file_sha256(snapshot / name) != expected[name]:
            raise ValueError("upstream snapshot changed: " + name)
    config_overrides = {
        "mlp_activation": mlp_activation,
        "mlp_softcap": mlp_softcap,
        "qk_norm_mode": qk_norm_mode,
        "qk_l2_clip_threshold": qk_l2_clip_threshold,
        "block_attn_res": block_attn_res,
        "block_attn_res_interval": block_attn_res_interval,
        "use_tilelang_fused_ops": use_tilelang_fused_ops,
    }
    model = native_load_model(
        snapshot,
        device=device,
        verify_weights=verify_weights,
        config_overrides=config_overrides,
    )
    replace_hybrid_limite_attention(
        model,
        topology,
        short_window=short_window,
        feature_dim=feature_dim,
        seed=seed,
        backend=backend,
        simplicial_kernel=simplicial_kernel,
        use_short_conv=use_short_conv,
    )
    model.hybrid_quantization = apply_limite_quantization(
        model,
        precision,
        fp4_tail_layers=fp4_tail_layers,
        use_sr=nvfp4_use_sr,
        use_4over6=nvfp4_use_4over6,
    )
    model.train(model.training)
    model.hybrid_parent_repo = str(parent_repo)
    model.hybrid_parent_revision = str(parent_revision)
    model.hybrid_snapshot = str(snapshot.resolve())
    return model


def hybrid_metadata(model) -> dict[str, object]:
    config = model.config
    schedule = tuple(model.hybrid_schedule)
    counts = {k: schedule.count(k) for k in ("normal", "simplicial", "triadic")}
    globals_set = set(config.global_layers)
    global_by_kind = {
        k: sum(1 for i, v in enumerate(schedule) if v == k and i in globals_set)
        for k in ("normal", "simplicial", "triadic")
    }
    quant = getattr(model, "hybrid_quantization", None) or {"precision": "bf16"}
    return {
        "format": "archlab-hybrid-transplant-v1",
        "parent_repo": getattr(model, "hybrid_parent_repo", "paradigma-inc/limite-1b-base"),
        "parent_revision": getattr(model, "hybrid_parent_revision", LIMITE_REVISION),
        "snapshot": getattr(model, "hybrid_snapshot", None),
        "topology": model.hybrid_topology,
        "schedule": list(schedule),
        "layer_counts": counts,
        "global_layer_counts": global_by_kind,
        "short_window": model.hybrid_short_window,
        "feature_dim": model.hybrid_feature_dim,
        "seed": model.hybrid_seed,
        "backend": model.hybrid_backend,
        "simplicial_kernel": model.hybrid_simplicial_kernel,
        "use_short_conv": getattr(model, "hybrid_use_short_conv", False),
        "gqa_native_triadic": True,
        "precision": quant.get("precision", "bf16"),
        "quantization": quant,
        "mlp_activation": getattr(config, "mlp_activation", "swiglu"),
        "mlp_softcap": float(getattr(config, "mlp_softcap", 30.0)),
        "qk_norm_mode": getattr(config, "qk_norm_mode", "rmsnorm"),
        "qk_l2_clip_threshold": float(getattr(config, "qk_l2_clip_threshold", 8.0)),
        "block_attn_res": bool(getattr(config, "block_attn_res", False)),
        "block_attn_res_interval": int(getattr(config, "block_attn_res_interval", 8)),
        "use_tilelang_fused_ops": bool(getattr(config, "use_tilelang_fused_ops", False)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "new_short_parameters": sum(
            p.numel() for name, p in model.named_parameters() if "short_kv_delta" in name
        ),
        "new_triadic_parameters": sum(
            p.numel() for name, p in model.named_parameters() if "triadic_" in name
        ),
        "new_attn_res_parameters": sum(
            p.numel() for name, p in model.named_parameters() if "attn_res_blocks" in name
        ),
    }


# ---------------------------------------------------------------------------
# Limite compressed (GQA/MHA/MLA) & expanded (GDN/KDA/DSA/CSA/HCA/SWA) conversions
# ---------------------------------------------------------------------------

COMPRESSED_VARIANTS = ("gqa-kv1", "mha-kv10", "mla-kv-r64", "mla-kv-r128", "mla-kv-r256")
EXPANDED_VARIANTS = (
    "gdn",
    "kda",
    "gqa-kv1",
    "mha-kv10",
    "mla-kv-r64",
    "mla-kv-r128",
    "mla-kv-r256",
    "dsa",
    "csa",
    "hca",
    "swa",
)


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual_f, expected_f = actual.detach().double().cpu(), expected.detach().double().cpu()
    numerator, denominator = (actual_f - expected_f).norm(), expected_f.norm()
    return float(numerator / denominator) if denominator else float(numerator)


def regroup_kv_heads(
    tensor: torch.Tensor,
    original_heads: int,
    query_heads: int,
    target_heads: int,
    head_axis: int = 0,
) -> torch.Tensor:
    """Canonical contiguous-group averaging, or aligned head duplication."""
    if any(type(n) is not int or n < 1 for n in (original_heads, query_heads, target_heads)):
        raise ValueError("head counts must be positive integers")
    if query_heads % original_heads or query_heads % target_heads:
        raise ValueError("query heads must be divisible by both KV head counts")
    if original_heads % target_heads and target_heads % original_heads:
        raise ValueError("only aligned, nested KV groups are supported")
    axis = head_axis % tensor.ndim
    heads_first = tensor.movedim(axis, 0)
    if heads_first.shape[0] != original_heads:
        raise ValueError("KV tensor does not have the declared original head count")
    if original_heads == target_heads:
        return tensor
    if target_heads > original_heads:
        result = heads_first.repeat_interleave(target_heads // original_heads, dim=0)
    else:
        result = heads_first.reshape(
            target_heads, original_heads // target_heads, *heads_first.shape[1:]
        ).mean(dim=1)
    return result.movedim(0, axis).contiguous()


def joint_kv_svd(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Deterministic-sign, balanced truncated CPU FP64 SVD of stacked K/V map."""
    if weight.ndim != 2 or type(rank) is not int or not 1 <= rank <= min(weight.shape):
        raise ValueError("rank must be an integer within the joint KV matrix dimensions")
    matrix = weight.detach().to(device="cpu", dtype=torch.float64)
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    right = vh[:rank].clone()
    left = u[:, :rank].clone()
    indices = right.abs().argmax(dim=1)
    signs = right[torch.arange(rank), indices].sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    root = singular[:rank].sqrt()
    down = (right * signs[:, None]) * root[:, None]
    up = (left * signs[None, :]) * root[None, :]
    up = up.to(device=weight.device, dtype=weight.dtype)
    down = down.to(device=weight.device, dtype=weight.dtype)
    denominator = singular.square().sum()
    discarded = singular[rank:].square().sum()
    metadata = {
        "rank": rank,
        "svd_dtype": "float64",
        "factor_dtype": str(weight.dtype),
        "svd_relative_frobenius_error": float((discarded / denominator).sqrt()) if denominator else 0.0,
        "stored_relative_frobenius_error": _relative_error(
            up.detach().to(device="cpu", dtype=torch.float64)
            @ down.detach().to(device="cpu", dtype=torch.float64),
            matrix,
        ),
        "initialization": "balanced_cpu_fp64_svd_sign_fixed_no_rng",
    }
    return up, down, metadata


def _projection_linear(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
    layer.weight = nn.Parameter(weight.detach().clone())
    return layer


def _linear_with_scale(proj: nn.Module, x: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    if scale is None:
        if getattr(proj, "_is_quantized_linear", False):
            return proj(x)
        return F.linear(x, proj.weight.to(x.dtype))
    weight = (scale.to(torch.float32).view(()) * proj.weight).to(x.dtype)
    if getattr(proj, "_is_quantized_linear", False):
        return proj(x, weight)
    return F.linear(x, weight)


class CompressedLimiteAttention(nn.Module):
    """Attention-only GQA/MHA/MLA projection conversion preserving native Limite surroundings & FFN."""

    def __init__(self, native, variant: str, *, reduction=None, mla_rank: int | None = None, kv_heads: int | None = None):
        super().__init__()
        if set(native._modules) != {"qkv_proj", "o_proj"} or set(native._parameters) - {
            "qkv_scale",
            "o_scale",
            "xsa_alpha",
            "ve_gate",
            "attn_gate",
        }:
            raise ValueError("unexpected native attention components; update the explicit transfer contract")
        if native.attention_dropout != 0 or native.qkv_proj.bias is not None:
            raise ValueError("compression requires zero native attention dropout and no QKV bias")
        if variant not in COMPRESSED_VARIANTS and variant not in ("gqa", "mla"):
            raise ValueError("unknown compressed attention variant")
        self.config = native.config
        self.layer_idx = native.layer_idx
        for name in (
            "head_dim",
            "num_heads",
            "scaling",
            "attention_dropout",
            "is_global",
            "window_span",
            "applies_rope",
            "has_ve",
            "has_xsa",
            "attn_gate_channels",
        ):
            setattr(self, name, getattr(native, name))
        self.is_causal = True
        self.variant = variant
        self._archlab_variant = variant
        self._archlab_backend = "tilelang"
        self._reduction = reduction
        self.original_kv_heads = native.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.original_kv_size = self.original_kv_heads * self.head_dim
        width = native.qkv_proj.weight.shape[1]
        original_weight = native.qkv_proj.weight.detach()
        qw, kw, vw = original_weight.split((self.q_size, self.original_kv_size, self.original_kv_size), dim=0)
        for name in ("qkv_scale", "o_scale", "xsa_alpha", "ve_gate", "attn_gate"):
            if hasattr(native, name):
                self.register_parameter(name, getattr(native, name))
        self.o_proj = native.o_proj
        before = sum(p.numel() for p in native.parameters())
        original_kv = torch.cat((kw, vw), dim=0)
        self.is_mla = variant.startswith("mla")
        if self.is_mla:
            rank = int(variant.rsplit("r", 1)[1]) if variant.startswith("mla-kv-r") else mla_rank
            if rank is None:
                raise ValueError("mla_rank must be provided when variant=='mla'")
            up, down, errors = joint_kv_svd(original_kv, rank)
            self.num_kv_heads = self.original_kv_heads
            self.q_proj = _projection_linear(qw)
            self.kv_down_proj = _projection_linear(down)
            self.kv_up_proj = _projection_linear(up)
            dense_parameters = self.q_proj.weight.numel() + down.numel() + up.numel() + self.o_proj.weight.numel()
            mechanism = "native_surroundings_joint_kv_lowrank_projection"
        else:
            target = 1 if variant == "gqa-kv1" else 10 if variant == "mha-kv10" else kv_heads
            if target is None:
                raise ValueError("kv_heads must be provided when variant=='gqa'")
            kw_new, vw_new = (
                regroup_kv_heads(
                    w.to(torch.float64 if w.dtype == torch.float64 else torch.float32).reshape(
                        self.original_kv_heads, self.head_dim, width
                    ),
                    self.original_kv_heads,
                    self.num_heads,
                    target,
                )
                .reshape(-1, width)
                .to(w.dtype)
                for w in (kw, vw)
            )
            self.num_kv_heads = target
            self.qkv_proj = _projection_linear(torch.cat((qw, kw_new, vw_new), dim=0))
            dense_parameters = self.qkv_proj.weight.numel() + self.o_proj.weight.numel()
            expanded_k, expanded_v = (
                w.reshape(target, self.head_dim, width).repeat_interleave(self.num_heads // target, dim=0)
                for w in (kw_new, vw_new)
            )
            original_k, original_v = (
                w.reshape(self.original_kv_heads, self.head_dim, width).repeat_interleave(
                    self.num_heads // self.original_kv_heads, dim=0
                )
                for w in (kw, vw)
            )
            errors = {
                "initialization": (
                    "raw_kv_contiguous_head_mean"
                    if target < self.original_kv_heads
                    else "raw_kv_aligned_head_duplication"
                ),
                "query_expanded_k_relative_frobenius_error": _relative_error(expanded_k, original_k),
                "query_expanded_v_relative_frobenius_error": _relative_error(expanded_v, original_v),
            }
            mechanism = "grouped_query_softmax" if target < self.num_heads else "multihead_softmax_untied_after_transfer"
        self.kv_size = self.num_kv_heads * self.head_dim
        self.num_kv_groups = self.num_key_value_groups = self.num_heads // self.num_kv_heads
        after = sum(p.numel() for p in self.parameters())
        self.conversion_metadata = {
            "variant": variant,
            "layer_idx": self.layer_idx,
            "mechanism": mechanism,
            "original_kv_heads": self.original_kv_heads,
            "kv_heads": self.num_kv_heads,
            "query_heads": self.num_heads,
            "head_dim": self.head_dim,
            "native_attention_parameters": before,
            "attention_parameters": after,
            "parameter_delta": after - before,
            "dense_projection_parameters": dense_parameters,
            "ffn_compensation_parameters": 0,
            "canonical_absorbed_mla_cache": False,
            "preserved": [
                "q_projection_values",
                "o_projection",
                "qkv_scale",
                "o_scale",
                "qk_rmsnorm",
                "native_rope_schedule",
                "value_embeddings_and_original_gates",
                "xsa",
                "output_gate",
                "all_nonattention_components",
            ],
            "function_identity_mathematical": not self.is_mla and self.num_kv_heads >= self.original_kv_heads,
            "errors": errors,
        }
        self.train(native.training)

    def _project_qkv(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_scale = getattr(self, "qkv_scale", None)
        if not self.is_mla:
            return _linear_with_scale(self.qkv_proj, hidden, qkv_scale).split(
                (self.q_size, self.kv_size, self.kv_size), dim=-1
            )
        query = _linear_with_scale(self.q_proj, hidden, qkv_scale)
        latent = _linear_with_scale(self.kv_down_proj, hidden, None)
        key, value = _linear_with_scale(self.kv_up_proj, latent, qkv_scale).split(self.kv_size, dim=-1)
        return query, key, value

    def _value_embedding_delta(self, hidden: torch.Tensor, value_embeds: torch.Tensor) -> torch.Tensor:
        gate_weight = self.ve_gate[: self.original_kv_heads].to(hidden.dtype)
        gate = float(self.config.ve_gate_scale) * torch.sigmoid(
            F.linear(hidden[..., : gate_weight.shape[-1]], gate_weight)
        )
        delta = gate.unsqueeze(-1) * value_embeds.to(hidden.dtype)
        return regroup_kv_heads(delta, self.original_kv_heads, self.num_heads, self.num_kv_heads, head_axis=2)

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
        if attention_mask is not None or past_key_values is not None or use_cache or output_attentions:
            raise ValueError("compressed Limite conversion requires unpadded causal training without KV caches")
        b, n, _ = hidden_states.shape
        q, k, v = self._project_qkv(hidden_states)
        q = q.reshape(b, n, self.num_heads, self.head_dim)
        k, v = (x.reshape(b, n, self.num_kv_heads, self.head_dim) for x in (k, v))
        if self.has_ve and value_embeds is not None:
            v = v + self._value_embedding_delta(hidden_states, value_embeds)
        current_values = v
        q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,))
        if self.applies_rope:
            def _rotate(x: torch.Tensor) -> torch.Tensor:
                paired = x.reshape(*x.shape[:-1], self.head_dim // 2, 2).flip(-1).reshape_as(x)
                return cosine * x + sine * paired

            q, k = _rotate(q), _rotate(k)
        reduction = self._reduction if self._reduction is not None else _hybrid_tilelang_reduce
        out, _ = reduction(
            self,
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            None,
            scaling=self.scaling,
            dropout=0.0,
            output_attentions=False,
        )
        if self.has_xsa:
            direction = F.normalize(
                current_values.repeat_interleave(self.num_kv_groups, dim=2).float(),
                dim=-1,
                eps=float(self.config.xsa_normalize_eps),
            )
            projection = (out.float() * direction).sum(-1, keepdim=True)
            out = out - (
                torch.tanh(self.xsa_alpha.float()).view(1, 1, self.num_heads, 1) * projection * direction
            ).to(out.dtype)
        if self.attn_gate_channels:
            gate = float(self.config.attn_gate_scale) * torch.sigmoid(
                F.linear(hidden_states[..., : self.attn_gate_channels], self.attn_gate.to(hidden_states.dtype))
            )
            out = out * gate.to(out.dtype).unsqueeze(-1)
        out = out.reshape(b, n, self.q_size)
        return _linear_with_scale(self.o_proj, out, getattr(self, "o_scale", None)), None


def replace_compressed_limite_attention(model, variant: str, *, reduction=None, short_window: int = 16, seed: int = 42):
    """Replace Limite attention with GQA/MHA/MLA compressed variant while keeping FFNs identical."""
    layers = model.model.layers
    if variant not in COMPRESSED_VARIANTS:
        raise ValueError(f"unknown compressed Limite variant: {variant}")
    if any(
        isinstance(
            layer.self_attn,
            (CompressedLimiteAttention, LimiteHybridAttentionReplacement, LimiteExpandedAttentionReplacement, LimiteSimplicialAttention),
        )
        for layer in layers
    ):
        raise ValueError("expected an unmodified native Limite model")
    mlps = [layer.mlp for layer in layers]
    before = sum(p.numel() for p in model.parameters())
    replacements = [CompressedLimiteAttention(layer.self_attn, variant, reduction=reduction) for layer in layers]
    for layer, replacement in zip(layers, replacements, strict=True):
        layer.self_attn = replacement
    assert all(layer.mlp is mlp for layer, mlp in zip(layers, mlps, strict=True))
    after = sum(p.numel() for p in model.parameters())
    model.archlab_variant = variant
    model.archlab_short_window = short_window
    model.archlab_seed = seed
    model.archlab_parent_parameters = before
    model.archlab_compression = {
        "variant": variant,
        "parent_parameters": before,
        "parameters": after,
        "parameter_delta": after - before,
        "ffn_compensation_parameters": 0,
        "layers": [rep.conversion_metadata for rep in replacements],
    }
    model.config.use_cache = False
    model.train(model.training)
    return model


class LimiteExpandedAttentionReplacement(nn.Module):
    """Per-layer Limite attention replacement for expanded recurrent (`gdn`/`kda`) and sparse (`dsa`/`csa`/`hca`/`swa`) variants."""

    def __init__(
        self,
        native,
        variant: str,
        *,
        short_window: int = 16,
        seed: int = 42,
        compression_ratio: int = 4,
        sparse_topk: int = 32,
        local_window: int = 64,
    ):
        super().__init__()
        if variant not in ("gdn", "kda", "dsa", "csa", "hca", "swa"):
            raise ValueError(f"unknown expanded attention variant: {variant}")
        if native.attention_dropout != 0 or native.head_dim != 128:
            raise ValueError("TileLang expanded attention replacement requires zero dropout and head_dim=128")
        self.native = native
        self.variant = variant
        self.short_window = int(short_window)
        self.seed = int(seed)
        native.config = copy.deepcopy(native.config)
        native.config._attn_implementation = "archlab_hybrid"
        native._archlab_short = None
        native._archlab_triadic = None
        native._archlab_conversion_context = None
        native._archlab_variant = variant
        native._archlab_short_window = self.short_window
        native._archlab_backend = "tilelang"
        width = native.qkv_proj.weight.shape[1]
        device = native.qkv_proj.weight.device
        if variant in ("gdn", "kda"):
            self.recurrent = NativeRecurrentGates(
                width=width,
                kv_heads=native.num_kv_heads,
                head_dim=native.head_dim,
                variant=variant,
                seed=seed,
                layer_idx=native.layer_idx,
            ).to(device)
        else:
            self.sparse = NativeSparseConversion(
                width,
                native.num_heads,
                native.num_kv_heads,
                native.head_dim,
                variant,
                compression_ratio=compression_ratio,
                sparse_topk=sparse_topk,
                local_window=local_window,
            ).to(device)
        self._native_forward = _bound_hybrid_forward(type(native).forward)

    @property
    def qkv_proj(self):
        return self.native.qkv_proj

    @property
    def is_global(self) -> bool:
        return self.native.is_global

    @property
    def layer_idx(self) -> int:
        return self.native.layer_idx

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
        if use_cache or past_key_values is not None:
            raise ValueError("expanded attention conversion requires teacher-forced sequences without KV caches")
        if self.variant in ("gdn", "kda"):
            self.native._archlab_conversion_context = (self.recurrent, *self.recurrent.prepare(hidden_states))
        else:
            self.native._archlab_conversion_context = (self.sparse, self.sparse.prepare(hidden_states))
        try:
            return self._native_forward(
                self.native,
                hidden_states,
                value_embeds,
                cosine,
                sine,
                attention_mask,
                past_key_values,
                use_cache,
                output_attentions,
            )
        finally:
            self.native._archlab_conversion_context = None


def replace_expanded_limite_attention(
    model,
    variant: str,
    *,
    short_window: int = 16,
    feature_dim: int = 16,
    seed: int = 42,
    backend: str = "tilelang",
    simplicial_kernel: str = "key_owned",
    use_short_conv: bool = True,
    compression_ratio: int = 4,
    sparse_topk: int = 32,
    local_window: int = 64,
):
    """Install compressed or expanded (`gdn`, `kda`, `dsa`, `csa`, `hca`, `swa`, `normal`, `simplicial`, `triadic`) attention on Limite."""
    if variant in ("normal", "simplicial", "triadic", "hybrid_higher") or variant.startswith("hybrid-"):
        topo = "hybrid-24-interleaved" if variant == "hybrid_higher" else variant
        return replace_hybrid_limite_attention(
            model,
            topo,
            short_window=short_window,
            feature_dim=feature_dim,
            seed=seed,
            backend=backend,
            simplicial_kernel=simplicial_kernel,
            use_short_conv=use_short_conv,
        )
    if variant not in EXPANDED_VARIANTS:
        raise ValueError(f"unknown expanded Limite variant: {variant}")
    if backend != "tilelang":
        raise ValueError("expanded Limite variants require backend='tilelang'")
    if variant in COMPRESSED_VARIANTS:
        return replace_compressed_limite_attention(model, variant, short_window=short_window, seed=seed)
    layers = model.model.layers
    if hasattr(model.model, "adapters") or any(
        isinstance(
            layer.self_attn,
            (CompressedLimiteAttention, LimiteHybridAttentionReplacement, LimiteExpandedAttentionReplacement, LimiteSimplicialAttention),
        )
        for layer in layers
    ):
        raise ValueError("expected an unmodified Limite base")
    mlps = [layer.mlp for layer in layers]
    before = sum(p.numel() for p in model.parameters())
    for layer in layers:
        layer.self_attn = LimiteExpandedAttentionReplacement(
            layer.self_attn,
            variant,
            short_window=short_window,
            seed=seed,
            compression_ratio=compression_ratio,
            sparse_topk=sparse_topk,
            local_window=local_window,
        )
    assert all(layer.mlp is mlp for layer, mlp in zip(layers, mlps, strict=True))
    after = sum(p.numel() for p in model.parameters())
    model.archlab_variant = variant
    model.archlab_short_window = short_window
    model.archlab_feature_dim = None
    model.archlab_seed = seed
    model.archlab_backend = "tilelang"
    model.archlab_parent_parameters = before
    model.archlab_expansion = {
        "variant": variant,
        "compression_ratio": compression_ratio if variant in ("hca", "csa") else None,
        "sparse_topk": sparse_topk if variant in ("dsa", "csa") else None,
        "local_window": local_window if variant in ("hca", "csa", "swa") else None,
        "parameters": after,
        "parameter_delta": after - before,
        "ffn_compensation_parameters": 0,
    }
    model.config.use_cache = False
    model.train(model.training)
    return model
