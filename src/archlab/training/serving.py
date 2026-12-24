from __future__ import annotations

from copy import copy
from types import MethodType

import torch
from torch import nn, no_grad

from archlab.architectures.limite import bind_native_forward
from archlab.training.limite import LimiteForCausalLM

"""Candidate vLLM cache bridge for native Limite attention replacement.

Two ordinary package Attention layers own each layer's long and short paged
K/V. Upstream's cache-update operation writes them without computing unused
ordinary attention; the existing TileLang joint reduction owns the conversion
arithmetic. This narrow eager path admits one complete new
prompt or one decode token, with no request state outside vLLM's caches.
GPU numerical and request lifecycle qualification remain separate.
"""





def validate_conversion_serving(vllm_config):
    """Reject settings whose paging or execution semantics are not implemented."""
    parallel = vllm_config.parallel_config
    if any(getattr(parallel, name, 1) != 1 for name in (
        "tensor_parallel_size", "pipeline_parallel_size",
        "decode_context_parallel_size", "prefill_context_parallel_size",
    )):
        raise ValueError("conversion serving requires TP=PP=DCP=PCP=1")
    scheduler = vllm_config.scheduler_config
    if scheduler.max_num_seqs != 1 or scheduler.enable_chunked_prefill:
        raise ValueError("conversion serving requires max_num_seqs=1 and no chunked prefill")
    if not vllm_config.model_config.enforce_eager:
        raise ValueError("conversion serving requires enforce_eager=True")
    cache = vllm_config.cache_config
    if cache.enable_prefix_caching or cache.cache_dtype not in {"auto", "bfloat16", "float16"}:
        raise ValueError("conversion serving requires no prefix caching and unquantized K/V")
    if vllm_config.quant_config is not None or vllm_config.speculative_config is not None:
        raise ValueError("conversion serving does not admit quantization or speculative decoding")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise ValueError("conversion serving does not admit external K/V transfer")
    attention = vllm_config.attention_config
    backend = getattr(attention.backend, "name", attention.backend)
    if backend != "FLASH_ATTN" or attention.flash_attn_version != 2:
        raise ValueError("conversion serving requires explicit FLASH_ATTN version 2")
    config = vllm_config.model_config.hf_config
    if config.adapter or config.conversion != {"short_window": 16, "backend": "tilelang"}:
        raise ValueError("conversion serving requires the W16 TileLang attention replacement")


def stock_attention_factory(vllm_config):
    """Construct upstream cache owners with exact per-layer native windows."""
    from vllm.model_executor.layers.attention import Attention

    validate_conversion_serving(vllm_config)
    # Attention's None per-layer window otherwise inherits the model-level
    # window, incorrectly narrowing Limite's global NoPE layers.
    cache_config = copy(vllm_config.cache_config)
    cache_config.sliding_window = None

    def factory(native, *, window, prefix):
        attention = Attention(
            num_heads=native.num_heads, head_size=native.head_dim,
            scale=native.scaling, num_kv_heads=native.num_kv_heads,
            cache_config=cache_config, per_layer_sliding_window=window, prefix=prefix,
        )
        if (attention.get_attn_backend().get_name() != "FLASH_ATTN"
                or attention.impl.vllm_flash_attn_version != 2):
            raise ValueError("conversion cache owner must actually use FlashAttention-2")
        if (attention.calculate_kv_scales or attention.query_quant is not None
                or attention.kv_sharing_target_layer_name is not None
                or attention.get_attn_backend().forward_includes_kv_cache_update
                or not callable(getattr(attention.impl, "do_kv_cache_update", None))):
            raise ValueError("conversion requires independent unquantized cache-update owners")
        return attention

    return factory


def _attention_context(attention):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import get_attention_context

    raw = get_forward_context().attn_metadata
    if raw is None:
        # Profiling has no request cache. The package helper requires a slot
        # mapping even in this case, so do not call it on dummy forwards.
        return None, attention, attention.kv_cache, None
    if isinstance(raw, list):
        raise ValueError("conversion serving does not accept speculative attention metadata")
    return get_attention_context(attention.layer_name)


def _validate_context(context, native, tokens, dtype, device):
    metadata, _, cache, slots = context
    if metadata is None:
        return None
    if not all(hasattr(metadata, name) for name in (
        "query_start_loc", "seq_lens", "block_table", "num_actual_tokens",
        "causal", "use_cascade", "common_prefix_len",
    )):
        raise ValueError("conversion serving requires FlashAttention metadata")
    starts = metadata.query_start_loc
    lengths = metadata.seq_lens
    table = metadata.block_table
    integer_dtypes = {torch.int32, torch.int64}
    if (starts.ndim != 1 or starts.numel() != 2 or starts.dtype not in integer_dtypes
            or starts.tolist() != [0, tokens]
            or lengths.ndim != 1 or lengths.numel() != 1 or lengths.dtype not in integer_dtypes
            or table.ndim != 2 or table.shape[0] != 1 or table.dtype not in integer_dtypes
            or metadata.num_actual_tokens != tokens
            or not metadata.causal or metadata.use_cascade or metadata.common_prefix_len):
        raise ValueError("conversion serving requires one causal uncached prompt or decode token")
    length = int(lengths[0].item())
    if length < tokens or (length != tokens and tokens != 1):
        raise ValueError("conversion serving does not accept chunked or cached multi-token prefill")
    if (cache.ndim != 5 or cache.shape[0] != 2 or min(cache.shape) < 1
            or cache.shape[3:] != (native.num_kv_heads, native.head_dim)
            or cache.shape[2] % 16 or cache.dtype != dtype or cache.device != device
            or table.device != device or dtype not in {torch.bfloat16, torch.float16}):
        raise ValueError("conversion requires logical FlashAttention [2,blocks,block,Hkv,D] K/V")
    if (not isinstance(slots, torch.Tensor) or slots.ndim != 1 or slots.numel() != tokens
            or slots.dtype not in integer_dtypes or slots.device != device):
        raise ValueError("conversion serving requires the package's per-layer slot mapping")
    last_block = (length - 1) // cache.shape[2]
    if last_block >= table.shape[1]:
        raise ValueError("conversion block table does not cover the current sequence")
    block = int(table[0, last_block].item())
    # Upstream reserves physical block zero as the null placeholder.
    if not 0 < block < cache.shape[1]:
        raise ValueError("conversion current token has no allocated cache block")
    expected_slot = block * cache.shape[2] + (length - 1) % cache.shape[2]
    if int(slots[-1].item()) != expected_slot:
        raise ValueError("conversion slot mapping disagrees with the current block table")
    return length


def _cache_window(cache, metadata, length, window):
    """Gather chronological logical slots; indexing also respects HND strides."""
    positions = torch.arange(max(0, length - window), length, device=cache.device)
    block_size = cache.shape[2]
    blocks = metadata.block_table[0, positions // block_size].long()
    if bool(((blocks <= 0) | (blocks >= cache.shape[1])).any()):
        raise ValueError("conversion window contains an unallocated cache block")
    offsets = positions % block_size
    return tuple(cache[axis, blocks, offsets].unsqueeze(0).contiguous() for axis in (0, 1))


def _prefill(q, k, v, short, *, scaling, long_window, short_window):
    from archlab.architectures.tilelang_attention import tilelang_attention

    return tilelang_attention(q, k, v, scaling=scaling, short=short,
                              short_window=short_window, long_window=long_window,
                              dynamic_length=True)


def _decode(q, k, v, short, *, scaling, query_position=None, long_window=None):
    from archlab.architectures.tilelang_attention import tilelang_decode

    return tilelang_decode(q, k, v, scaling=scaling, short=short,
                          query_position=query_position, long_window=long_window)


def _update_cache(owner, key, value):
    from vllm.model_executor.layers.attention.attention import unified_kv_cache_update

    # Use the same upstream update as Attention.forward, including its per-layer
    # slot mapping and K/V scales. Eager execution keeps the write ordered before
    # our reads; compiled execution would also need its returned dependency.
    unified_kv_cache_update(key.flatten(0, 1), value.flatten(0, 1), owner.layer_name)


def _paged_joint_attention(native, query, key, value, attention_mask, *, scaling,
                           dropout=0.0, **kwargs):
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2] < 1 or attention_mask is not None
            or scaling != native.scaling or dropout or kwargs.get("output_attentions", False)):
        raise ValueError("conversion serving requires one unmasked native-scale inference stream")
    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    short = native._archlab_conversion_short
    if (q.shape[2:] != (native.num_heads, native.head_dim)
            or k.shape != v.shape or k.shape[:2] != q.shape[:2]
            or k.shape[2:] != (native.num_kv_heads, native.head_dim)
            or short is None or any(t.shape != k.shape for t in short)
            or any(t.dtype != q.dtype or t.device != q.device for t in (k, v, *short))):
        raise ValueError("conversion serving received incompatible native projections")
    long_owner = native.archlab_conversion_long_attention
    short_owner = native.archlab_conversion_short_attention
    long_context, short_context = (_attention_context(owner) for owner in (long_owner, short_owner))
    if long_context[1] is not long_owner or short_context[1] is not short_owner:
        raise ValueError("conversion attention context has a different cache owner")
    lengths = [_validate_context(context, native, q.shape[1], q.dtype, q.device)
               for context in (long_context, short_context)]
    if lengths[0] != lengths[1]:
        raise ValueError("conversion long and short cache metadata disagree")
    length = lengths[0]
    long_window = (length or q.shape[1]) if native.is_global else native.window_span
    short_window = min(native._archlab_conversion_config.short_window, long_window)
    if length is not None:
        _update_cache(long_owner, k, v)
        _update_cache(short_owner, *short)
    if length is None or length == q.shape[1]:
        output = _prefill(q, k, v, short, scaling=scaling,
                          long_window=long_window, short_window=short_window)
    else:
        history_window = long_window if native.is_global else long_window + 3
        k, v = _cache_window(long_context[2], long_context[0], length, history_window)
        short = _cache_window(short_context[2], short_context[0], length, short_window)
        output = _decode(q, k, v, short, scaling=scaling,
                         query_position=None if native.is_global else length - 1,
                         long_window=None if native.is_global else long_window)
    return output.to(value.dtype), None


class _JointInterface:
    def get_interface(self, name, fallback):
        return _paged_joint_attention


_JOINT_INTERFACE = _JointInterface()


def bind_conversion_attention(policy, attention_factory, *, prefix=""):
    """Replace only each converted reduction; package caches remain modules."""
    from archlab.architectures.limite_conversion import LimiteSimplicialAttention

    attentions = []
    for index, layer in enumerate(policy.model.layers):
        replacement = layer.self_attn
        if (not isinstance(replacement, LimiteSimplicialAttention)
                or replacement.conversion_config.short_window != 16
                or replacement.conversion_config.backend != "tilelang"):
            raise ValueError("vLLM conversion binding requires W16 TileLang native replacements")
        native = replacement.native
        long_capacity = None if native.is_global else native.window_span + 3
        for axis, window in (("long", long_capacity), ("short", 16)):
            attention = attention_factory(
                native, window=window, prefix=f"{prefix}layers.{index}.conversion.{axis}_attention",
            )
            setattr(native, f"archlab_conversion_{axis}_attention", attention)
            attentions.append(attention)
        replacement._joint_forward = bind_native_forward(
            type(native).forward, (("ALL_ATTENTION_FUNCTIONS", _JOINT_INTERFACE),),
            "archlab_vllm_conversion",
        )
        native.config._attn_implementation = "archlab_paged_conversion"
    return tuple(attentions)


"""Narrow vLLM boundary for explicit Limite attention experiments.

The package owns paging, scheduling and attention kernels. Publisher projections,
RMSNorm, RoPE, gates, value embeddings, MUDD and sigmoid logits stay unchanged.
Tensor/pipeline parallelism is unsupported. Replacement serving uses the
separately validated short/long package-cache boundary.
"""





class _AttentionInterface:
    def get_interface(self, name, fallback):
        return _paged_attention


@no_grad()
def _refresh_inference_buffers(policy):
    """Refresh publisher folds without invalidating captured tensor addresses."""
    buffers = [(module, name, value) for module in policy.modules()
               for name, value in module.named_buffers(recurse=False, remove_duplicate=False)
               if name.startswith("_inference_")]
    policy.train()
    policy.eval()
    for module, name, original in buffers:
        updated = module.get_buffer(name)
        if (updated is None or updated.shape != original.shape
                or updated.dtype != original.dtype or updated.device != original.device):
            raise ValueError("inference buffer contract changed during weight reload: " + name)
        original.copy_(updated)
        setattr(module, name, original)


def _paged_attention(module, query, key, value, attention_mask, *, scaling, **kwargs):
    batch, heads, tokens, dim = query.shape
    if batch != 1 or scaling != module.scaling:
        raise ValueError("vLLM Limite expects one packed token stream and native scaling")
    q, k, v = (tensor.transpose(1, 2).reshape(tokens, -1) for tensor in (query, key, value))
    output = module.archlab_paged_attention(q, k, v)
    return output.view(1, tokens, heads, dim), None


_GLOBAL_WINDOW = 1 << 30


def _token_layout(metadata, tokens):
    """Per-token sequence index and absolute position from package metadata, without host syncs."""
    import torch

    starts = metadata.query_start_loc
    index = torch.arange(tokens, device=starts.device, dtype=starts.dtype)
    seq = torch.searchsorted(starts[1:].contiguous(), index, right=True)
    seq = seq.clamp_(max=metadata.seq_lens.numel() - 1)
    first = starts[seq]
    position = metadata.seq_lens[seq] - (starts[seq + 1] - first) + (index - first)
    return seq.to(torch.int32), position.to(torch.int32)


def _paged_simplicial_attention(module, query, key, value, attention_mask, *, scaling, **kwargs):
    """Adapter prelude: long K2/V2 and short K1/V1 in two package caches, joint paged reduction."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import (
        get_attention_context,
        unified_kv_cache_update,
    )

    from archlab.architectures.tilelang_paged import tilelang_paged_attention

    batch, heads, tokens, dim = query.shape
    if batch != 1 or scaling != module.scaling or attention_mask is not None:
        raise ValueError("vLLM Limite expects one packed unmasked token stream and native scaling")
    q, k, v = (tensor.transpose(1, 2)[0] for tensor in (query, key, value))  # [T, H, D]
    k1, v1 = (tensor[0] for tensor in module._short_values)
    long_window = _GLOBAL_WINDOW if module.is_global else module.window_span
    short_window = min(module._short_window, long_window)
    if get_forward_context().attn_metadata is None:
        # Profiling/dummy run: no request cache exists; reduce over the packed tokens directly.
        from archlab.architectures.tilelang_attention import tilelang_attention

        packed_long = tokens if module.is_global else long_window
        out = tilelang_attention(q[None], k[None], v[None], scaling=scaling, long_window=packed_long,
                                 short=(k1[None], v1[None]), short_window=min(short_window, packed_long),
                                 dynamic_length=True)[0]
    else:
        long_owner, short_owner = module.archlab_long_attention, module.archlab_short_attention
        long_metadata, _, long_cache, _ = get_attention_context(long_owner.layer_name)
        short_metadata, _, short_cache, _ = get_attention_context(short_owner.layer_name)
        unified_kv_cache_update(k, v, long_owner.layer_name)
        unified_kv_cache_update(k1, v1, short_owner.layer_name)
        seq, position = _token_layout(long_metadata, tokens)
        out = tilelang_paged_attention(
            q.contiguous(), short_cache, long_cache, short_metadata.block_table, seq, position,
            short_window=short_window, long_window=long_window, scaling=scaling,
            long_block_table=long_metadata.block_table, query_start_loc=long_metadata.query_start_loc)
    return out.to(value.dtype).view(1, tokens, heads, dim), None


class _SimplicialInterface:
    def get_interface(self, name, fallback):
        return _paged_simplicial_attention


def bind_normal_attention(policy, attention_factory, *, prefix=""):
    """Bind package caches to the 2×N native attentions; simplicial preludes also get a short-axis cache.

    Normal: every prelude and backbone attention uses one package cache and the package reduction.
    Simplicial: each prelude owns a long cache (native window) and a short cache (K1/V1 window) and
    uses the batched paged joint reduction; backbone attentions stay normal.
    An uninserted publisher binds only its N backbone attentions.
    """
    backbone = policy.model
    inserted = getattr(backbone, "adapter_config", None)
    variant = inserted["variant"] if inserted else None
    if inserted and variant not in ("normal", "simplicial"):
        raise ValueError("unknown Limite adapter variant: " + str(variant))
    if inserted:
        sites = [(("prelude", adapter.native), ("backbone", layer.self_attn))
                 for adapter, layer in zip(backbone.adapters, backbone.base.layers, strict=True)]
    else:
        sites = [(("backbone", layer.self_attn),) for layer in backbone.layers]
    attentions = []
    for index, site in enumerate(sites):
        for kind, attention in site:
            if kind == "prelude" and variant == "simplicial":
                # Allocation margin only; the kernel enforces the exact windows.
                long_capacity = None if attention.is_global else attention.window_span + 16
                attention.archlab_long_attention = attention_factory(
                    attention, prefix=f"{prefix}layers.{index}.prelude.long_attention",
                    window_span=long_capacity)
                attention.archlab_short_attention = attention_factory(
                    attention, prefix=f"{prefix}layers.{index}.prelude.short_attention",
                    window_span=attention._short_window + 16)
                interface, name = _SimplicialInterface(), "archlab_vllm_simplicial"
            else:
                attention.archlab_paged_attention = attention_factory(
                    attention, prefix=f"{prefix}layers.{index}.{kind}.attention")
                interface, name = _AttentionInterface(), "archlab_vllm_normal"
            # Always bind the publisher's original function, not the old
            # TileLang reduction. No parent library or global registry patch.
            forward = bind_native_forward(
                type(attention).forward, (("ALL_ATTENTION_FUNCTIONS", interface),), name)
            attention.forward = MethodType(forward, attention)
            attention.config._attn_implementation = "archlab_paged"
            attentions.append(attention)
    # Paged Attention owns masks and cached K/V. Avoid constructing dense masks
    # for a packed stream of independent requests; positions come from vLLM.
    # An uninserted publisher receives the same empty mapping from forward().
    if inserted:
        backbone._masks = MethodType(
            lambda self, hidden, positions, mask, cache: dict(full_attention=None, sliding_attention=None),
            backbone,
        )
    return tuple(attentions)


class VLLMLimiteForCausalLM(nn.Module):
    """Public vLLM model extension, restricted to one GPU per replica."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        from vllm.model_executor.layers.attention import Attention

        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("Limite serving currently requires TP=PP=1")
        if vllm_config.quant_config is not None:
            raise ValueError("Limite low-bit serving has not passed numerical qualification")
        config = vllm_config.model_config.hf_config
        wrapper = LimiteForCausalLM(config)
        # vLLM constructs on its CUDA default device. The publisher deliberately
        # creates rotary frequencies on CPU; its _apply rebuilds them on moves.
        wrapper.to(device=next(wrapper.parameters()).device)
        self.policy = wrapper.policy
        self.config = config

        def factory(attention, *, prefix, window_span=...):
            return Attention(
                num_heads=attention.num_heads, head_size=attention.head_dim,
                scale=attention.scaling, num_kv_heads=attention.num_kv_heads,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=(attention.window_span if window_span is ... else window_span),
                prefix=prefix,
            )

        if config.conversion:
            validate_conversion_serving(vllm_config)
            self._attention_count = len(bind_conversion_attention(
                self.policy, stock_attention_factory(vllm_config), prefix=prefix,
            ))
        else:
            self._attention_count = len(bind_normal_attention(self.policy, factory, prefix=prefix))

    @property
    def model(self):
        """Expose the real backbone for package introspection without an alias.

        A property avoids registering it twice, which would duplicate checkpoint
        names and break the strict publisher weight-loading contract.
        """
        return self.policy.model

    def embed_input_ids(self, input_ids):
        return self.policy.get_input_embeddings()(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if intermediate_tensors is not None or inputs_embeds is not None or input_ids is None:
            raise ValueError("native Limite requires token IDs for its value embeddings")
        if input_ids.ndim != 1 or positions.ndim != 1:
            raise ValueError("vLLM must supply flat token IDs and positions")
        inserted = getattr(self.policy.model, "adapter_config", None)
        masks = None if inserted else dict(full_attention=None, sliding_attention=None)
        output = self.policy.model(input_ids=input_ids[None], position_ids=positions[None],
                                   attention_mask=masks,
                                   use_cache=False, return_dict=True)
        return output.last_hidden_state.squeeze(0)

    def compute_logits(self, hidden_states):
        return self.policy._softcapped_logits(hidden_states)

    def load_weights(self, weights):
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

        parameters = dict(self.named_parameters(remove_duplicate=False))
        loaded = set()
        for name, tensor in weights:
            if name not in parameters:
                raise ValueError("unknown Limite serving weight: " + name)
            parameter = parameters[name]
            if parameter.dtype != tensor.dtype or parameter.shape != tensor.shape:
                raise ValueError("Limite serving weight shape/dtype mismatch: " + name)
            default_weight_loader(parameter, tensor)
            loaded.update(key for key, value in parameters.items() if value is parameter)
        # Rebuild every folded projection after both the first load and updates.
        _refresh_inference_buffers(self.policy)
        return loaded


def register():
    """Call in each serving process through the vLLM general plugin mechanism."""
    from vllm import ModelRegistry

    if "ArchlabLimiteForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("ArchlabLimiteForCausalLM", "archlab.training.serving:VLLMLimiteForCausalLM")


class QualificationWorker:
    """Trusted file-based weight reload for the package worker parity test."""

    def archlab_initialize_verl_model(self, vocab_size):
        """Exercise the exact stock rollout initializer on the real worker model."""
        import torch
        from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

        model = self.model_runner.model
        inventory = {name: (id(value), str(value.dtype))
                     for name, value in model.named_parameters(remove_duplicate=False)}
        weight = model.policy.get_output_embeddings().weight
        hidden = torch.linspace(-1., 1., weight.shape[1], device=weight.device,
                                dtype=weight.dtype)[None]
        with torch.inference_mode():
            expected = model.compute_logits(hidden)
        extension = object.__new__(vLLMColocateWorkerExtension)
        extension.model_runner = self.model_runner
        extension.monkey_patch_model(vocab_size=vocab_size, banned_token_ids=None)
        assert inventory == {name: (id(value), str(value.dtype))
                             for name, value in model.named_parameters(remove_duplicate=False)}
        with torch.inference_mode():
            actual = model.compute_logits(hidden)
        torch.testing.assert_close(actual[..., :vocab_size], expected[..., :vocab_size], rtol=0, atol=0)
        assert bool(torch.isneginf(actual[..., vocab_size:]).all())
        return dict(initializer="verl.vLLMColocateWorkerExtension.monkey_patch_model",
                    vocab_size=vocab_size, padded_vocab_size=model.config.vocab_size,
                    native_backbone=model.model is model.policy.model,
                    parameter_inventory_preserved=True, native_logits_preserved=True)

    def archlab_reload_weights(self, path):
        from safetensors.torch import load_file

        model = self.model_runner.model
        loaded = model.load_weights(load_file(path).items())
        return dict(loaded=sorted(loaded), cache_layers=model._attention_count)


class ConversionQualificationWorker(QualificationWorker):
    """Receipt-only cache and reducer instrumentation for opt-in GPU admission."""

    def archlab_start_cache_audit(self):
        import sys

        import torch

        bridge = sys.modules[__name__]
        self._raw_checks, self._histories, self._slots = [], {}, {}
        original, decode = bridge._paged_joint_attention, bridge._decode
        current = {}

        def record(kind, native, actual, expected, length):
            self._raw_checks.append(
                dict(
                    kind=kind,
                    layer=native.layer_idx,
                    length=length,
                    relative_l2=float(
                        (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                    ),
                    max_abs=float((actual - expected).abs().max()),
                )
            )

        def checked_decode(q, k, v, short, *, scaling, query_position=None, long_window=None):
            output = decode(
                q, k, v, short, scaling=scaling, query_position=query_position, long_window=long_window
            )
            native = current["native"]
            history = self._histories[native.layer_idx]
            length = history[0].shape[1]
            window = length if native.is_global else native.window_span + 3
            assert query_position == (None if native.is_global else length - 1)
            assert long_window == (None if native.is_global else native.window_span)
            expected = decode(
                q,
                history[0][:, -window:],
                history[1][:, -window:],
                tuple(t[:, -16:] for t in history[2:]),
                scaling=scaling,
                query_position=query_position,
                long_window=long_window,
            )
            record("paged_decode_vs_contiguous_history", native, output, expected, length)
            return output

        def observed(native, query, key, value, mask, **kwargs):
            from archlab.architectures.tilelang_attention import tilelang_attention, tilelang_decode

            owners = [
                native.archlab_conversion_long_attention,
                native.archlab_conversion_short_attention,
            ]
            contexts = [bridge._attention_context(owner) for owner in owners]
            if contexts[0][0] is None:
                return original(native, query, key, value, mask, **kwargs)
            q, k, v = [t.transpose(1, 2).contiguous() for t in (query, key, value)]
            short = native._archlab_conversion_short
            length = int(contexts[0][0].seq_lens[0].item())
            fresh = length == q.shape[1]
            pieces = (k, v, *short)
            self._histories[native.layer_idx] = (
                tuple(t.clone() for t in pieces)
                if fresh
                else tuple(
                    torch.cat((old, new), 1)
                    for old, new in zip(self._histories[native.layer_idx], pieces, strict=True)
                )
            )
            current["native"] = native
            output = original(native, query, key, value, mask, **kwargs)
            for owner, context, tensors in zip(owners, contexts, ((k, v), short), strict=True):
                self._slots[owner.layer_name] = (
                    owner,
                    int(context[3][-1].item()),
                    tuple(t[:, -1].squeeze(0).clone() for t in tensors),
                )
            if fresh:
                window = length if native.is_global else native.window_span
                prefill = tilelang_attention(
                    q, k, v, scaling=native.scaling, short=short, short_window=16, long_window=window, dynamic_length=True
                )[:, -1:]
                history_window = window if native.is_global else window + 3
                decoded = tilelang_decode(
                    q[:, -1:],
                    k[:, -history_window:],
                    v[:, -history_window:],
                    scaling=native.scaling,
                    short=tuple(t[:, -16:] for t in short),
                    query_position=None if native.is_global else length - 1,
                    long_window=None if native.is_global else window,
                )
                record("prefill_last_query_vs_decode", native, decoded, prefill, length)
            return output

        bridge._paged_joint_attention, bridge._decode = observed, checked_decode
        return self.archlab_cache_audit()

    def archlab_cache_audit(self):
        import torch

        model = self.model_runner.model
        owners = []
        for index, layer in enumerate(model.policy.model.layers):
            native = layer.self_attn.native
            for axis in ("long", "short"):
                owner = getattr(native, f"archlab_conversion_{axis}_attention")
                cache = owner.kv_cache
                window = (None if native.is_global else native.window_span + 3) if axis == "long" else 16
                assert owner.sliding_window == window
                assert cache.ndim == 5 and cache.shape[0] == 2
                assert cache.shape[3:] == (native.num_kv_heads, native.head_dim)
                assert cache.dtype == torch.bfloat16
                assert owner.get_attn_backend().get_name() == "FLASH_ATTN"
                assert owner.impl.vllm_flash_attn_version == 2
                owners.append(
                    dict(
                        layer=index,
                        axis=axis,
                        name=owner.layer_name,
                        window=window,
                        shape=list(cache.shape),
                        stride=list(cache.stride()),
                    )
                )
        assert len(owners) == 2 * len(model.policy.model.layers)
        assert len({owner["name"] for owner in owners}) == len(owners)
        live, ranges = [], []
        for name, (owner, slot, expected) in getattr(self, "_slots", {}).items():
            block, offset = divmod(slot, owner.kv_cache.shape[2])
            actual = tuple(owner.kv_cache[axis, block, offset] for axis in (0, 1))
            live.append(
                dict(
                    name=name,
                    slot=slot,
                    exact_values_preserved=all(
                        torch.equal(left, right) for left, right in zip(actual, expected, strict=True)
                    ),
                )
            )
            for value in actual:
                for row in value:
                    assert row.stride() == (1,)
                    ranges.append((row.data_ptr(), row.data_ptr() + row.numel() * row.element_size()))
        ranges.sort()
        return dict(
            owners=owners,
            raw_checks=list(getattr(self, "_raw_checks", [])),
            live_slots=live,
            live_slot_byte_ranges_disjoint=all(
                a[1] <= b[0] for a, b in zip(ranges, ranges[1:], strict=False)
            ),
        )
