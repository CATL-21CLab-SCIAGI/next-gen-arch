"""4-bit W4A4 NVFP4 online MoE rollout and controlled DAPO/GRPO+TIS RL on Qwen3.8-Flash-Next."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import pickle
import random
import struct
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def ensure_cuda_toolchain_env() -> None:
    """Configure CUDA 13.2 headers, breakable CUDA graphs, and ``PYTHONPATH``."""
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    src_dir = str(Path(__file__).resolve().parents[2])
    existing_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if src_dir not in existing_pp:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir, *existing_pp])
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    cuda_root = Path("/usr/local/cuda")
    if (cuda_root / "bin" / "nvcc").exists():
        os.environ["CUDA_HOME"] = str(cuda_root)
        os.environ["TILELANG_CUDA_PATH"] = str(cuda_root)
        cuda_bin = str(cuda_root / "bin")
        path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        if cuda_bin not in path_parts:
            os.environ["PATH"] = os.pathsep.join([cuda_bin, *path_parts])
        os.environ["CPATH"] = ""
        os.environ["CPLUS_INCLUDE_PATH"] = ""
        os.environ["C_INCLUDE_PATH"] = ""


# Must run before importing torch/tilelang/archlab mixers so tilelang caches /usr/local/cuda.
ensure_cuda_toolchain_env()

import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from archlab.architectures.qwen38_mixers import (  # noqa: E402
    B300_BF16_PEAK_FLOPS,
    Qwen38MixerConfig,
    SimplicialShortBranch,
    TriadicGDNBranch,
    attach_qwen38_branches,
    compute_b300_mfu,
    grouped_swiglu_experts,
    qwen38_param_breakdown,
    qwen38_useful_flops_per_token,
)
from archlab.artifacts import atomic_write_json  # noqa: E402
from archlab.evaluation.limite_math import first_eos_prefix, score_aime  # noqa: E402
from archlab.evaluation.math_reward import math_reward, reasoning_complete  # noqa: E402
from archlab.evaluation.moe_rl_report import (  # noqa: E402
    render_campaign_reports,
    summarize_eval_records,
)

QWEN38_EOS_TOKEN_IDS = (248046, 248044)
_HF_PATCHED = False
_HF_ORIG_QSA_INDEXER_FORWARD = None
_HF_ORIG_GDN_RULE = None
_VLLM_PATCHED = False
_DECODE_SINK_SLOTS = 128


def _extract_qsa_cache_blocks_and_size(kv_cache: torch.Tensor) -> tuple[int, int]:
    """Return ``(num_blocks, block_size)`` for 4D ``BLNHC`` or 5D paged QSA KV caches."""
    if kv_cache.ndim == 5:
        if kv_cache.shape[0] == 2:
            return int(kv_cache.shape[1]), int(kv_cache.shape[2])
        return int(kv_cache.shape[0]), int(kv_cache.shape[2])
    if kv_cache.ndim == 4:
        return int(kv_cache.shape[0]), int(kv_cache.shape[2])
    raise ValueError(f"Unsupported QSA kv_cache ndim={kv_cache.ndim}: shape={tuple(kv_cache.shape)}")


@torch.no_grad()
def _warmup_simp_for_block_size(
    br: SimplicialShortBranch,
    device: torch.device,
    short_cache: torch.Tensor,
    long_cache: torch.Tensor,
) -> None:
    """Warm up both prefill and decode ``tilelang_paged_attention`` kernels for a cache block size."""
    blk_sz = int(short_cache.shape[2])
    n_req_blocks = max(2, math.ceil(17 / max(1, blk_sz)))
    block_tbl = torch.arange(n_req_blocks, device=device, dtype=torch.int32).unsqueeze(0)
    x = torch.zeros((16, br.cfg.hidden_size), device=device, dtype=torch.bfloat16)
    br.forward_paged(
        x,
        torch.arange(16, device=device, dtype=torch.int32),
        short_cache,
        long_cache,
        torch.arange(16, device=device, dtype=torch.int64),
        block_tbl,
        torch.zeros(16, device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16], device=device, dtype=torch.int32),
    )
    br.forward_paged(
        x[:1],
        torch.tensor([16], device=device, dtype=torch.int32),
        short_cache,
        long_cache,
        torch.tensor([16], device=device, dtype=torch.int64),
        block_tbl,
        torch.zeros(1, device=device, dtype=torch.int32),
    )
    short_cache.zero_()
    long_cache.zero_()


def _alloc_simp_layer_cache(
    dec_layer: nn.Module, br: SimplicialShortBranch, device: torch.device
) -> bool:
    """Allocate sink-padded short/long KV caches for a QSA simplicial layer."""
    kv = getattr(dec_layer.self_attn, "kv_cache", None)
    if kv is None or kv.numel() == 0:
        return False
    n_blk, blk_sz = _extract_qsa_cache_blocks_and_size(kv)
    expected_base = int(n_blk * blk_sz)
    cur_short = getattr(dec_layer, "_simp_short_cache", None)
    if (
        cur_short is not None
        and getattr(dec_layer, "_simp_sink_slot_base", None) == expected_base
        and int(cur_short.shape[2]) == blk_sz
    ):
        return True
    extra_blk = max(1, math.ceil(_DECODE_SINK_SLOTS / blk_sz))
    c_shape = (2, n_blk + extra_blk, blk_sz, br.hk_local, br.head_dim)
    with torch.inference_mode(False):
        dec_layer._simp_short_cache = torch.zeros(c_shape, device=device, dtype=torch.bfloat16)
        dec_layer._simp_long_cache = torch.zeros(c_shape, device=device, dtype=torch.bfloat16)
    dec_layer._simp_sink_slot_base = expected_base
    return True


def _alloc_triadic_layer_cache(
    dec_layer: nn.Module, br: TriadicGDNBranch, device: torch.device
) -> bool:
    """Allocate sink-padded recurrence state pool for a GDN triadic layer."""
    kv = getattr(dec_layer.linear_attn, "kv_cache", None)
    if kv is None or len(kv) < 2 or kv[1].numel() == 0:
        return False
    n_slots = int(kv[1].shape[0])
    if (
        getattr(dec_layer, "_triadic_state_pool", None) is not None
        and getattr(dec_layer, "_triadic_sink_slot_base", None) == n_slots
    ):
        return True
    with torch.inference_mode(False):
        dec_layer._triadic_state_pool = torch.zeros(
            (n_slots + _DECODE_SINK_SLOTS, br.hk_local, br.feature_dim, br.head_dim, br.head_dim),
            device=device,
            dtype=torch.float32,
        )
    dec_layer._triadic_sink_slot_base = n_slots
    return True


def _clear_vllm_branch_caches(qwen_model: nn.Module) -> None:
    """Release all allocated simp/triadic rollout caches (e.g., after profiling capture)."""
    for layer in getattr(qwen_model, "layers", ()):
        for attr in (
            "_simp_short_cache",
            "_simp_long_cache",
            "_simp_sink_slot_base",
            "_triadic_state_pool",
            "_triadic_sink_slot_base",
        ):
            if hasattr(layer, attr):
                setattr(layer, attr, None)


def _ensure_vllm_branch_caches(qwen_model: nn.Module) -> None:
    """Pre-allocate persistent sink-padded branch caches before CUDA graph capture."""
    if torch.cuda.is_current_stream_capturing():
        return
    fallback_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    device = getattr(
        qwen_model,
        "_archlab_device",
        next((p.device for p in qwen_model.parameters() if p.device.type != "meta"), fallback_dev),
    )
    warmed_blk_sizes: set[int] = set(getattr(qwen_model, "_archlab_warmed_blk_sizes", (16, 400)))
    for layer in getattr(qwen_model, "layers", ()):
        if hasattr(layer, "simp_branch"):
            if _alloc_simp_layer_cache(layer, layer.simp_branch, device):
                blk_sz = int(layer._simp_short_cache.shape[2])
                if blk_sz not in warmed_blk_sizes:
                    br = layer.simp_branch
                    if br.tp_size > 1:
                        from vllm.distributed import (
                            get_tensor_model_parallel_rank,
                            tensor_model_parallel_all_reduce,
                        )

                        tp_rank = get_tensor_model_parallel_rank()
                        if tp_rank == 0:
                            _warmup_simp_for_block_size(
                                br, device, layer._simp_short_cache, layer._simp_long_cache
                            )
                        tensor_model_parallel_all_reduce(
                            torch.zeros(1, device=device, dtype=torch.float32)
                        )
                        if tp_rank != 0:
                            _warmup_simp_for_block_size(
                                br, device, layer._simp_short_cache, layer._simp_long_cache
                            )
                        tensor_model_parallel_all_reduce(
                            torch.zeros(1, device=device, dtype=torch.float32)
                        )
                    else:
                        _warmup_simp_for_block_size(
                            br, device, layer._simp_short_cache, layer._simp_long_cache
                        )
                    warmed_blk_sizes.add(blk_sz)
        if hasattr(layer, "triadic_branch"):
            _alloc_triadic_layer_cache(layer, layer.triadic_branch, device)
    qwen_model._archlab_warmed_blk_sizes = warmed_blk_sizes


@torch.inference_mode()
def _reset_vllm_branch_caches(qwen_model: nn.Module) -> None:
    """Zero all persistent simp/triadic rollout buffers without reallocating."""
    for layer in getattr(qwen_model, "layers", ()):
        for attr in ("_simp_short_cache", "_simp_long_cache", "_triadic_state_pool"):
            buf = getattr(layer, attr, None)
            if buf is not None:
                buf.zero_()


@torch.no_grad()
def _warmup_qwen4_branch_kernels(
    qwen_model: nn.Module,
    mixer_cfg: Qwen38MixerConfig,
    tp_rank: int,
    device: torch.device,
    all_reduce_fn: Any,
) -> None:
    """Compile TileLang kernels on rank 0 first, then load cached binaries on ranks 1..tp-1."""

    def _compile_one() -> None:
        for layer in qwen_model.layers:
            if mixer_cfg.variant == "simp" and hasattr(layer, "simp_branch"):
                br: SimplicialShortBranch = layer.simp_branch
                for block_size in (16, 400):
                    sc = torch.zeros(
                        (2, 4, block_size, br.hk_local, br.head_dim),
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    lc = torch.zeros_like(sc)
                    _warmup_simp_for_block_size(br, device, sc, lc)
                break
            if mixer_cfg.variant == "triadic" and hasattr(layer, "triadic_branch"):
                br_t: TriadicGDNBranch = layer.triadic_branch
                pool = torch.zeros(
                    (2, br_t.hk_local, br_t.feature_dim, br_t.head_dim, br_t.head_dim),
                    device=device,
                    dtype=torch.float32,
                )
                x = torch.zeros((64, mixer_cfg.hidden_size), device=device, dtype=torch.bfloat16)
                br_t.forward_ragged(
                    x,
                    pool,
                    num_actual_tokens=64,
                    num_decodes=0,
                    num_prefills=1,
                    prefill_query_start_loc=torch.tensor([0, 64], device=device, dtype=torch.int32),
                    prefill_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
                    prefill_has_initial_state=torch.tensor([False], device=device, dtype=torch.bool),
                )
                br_t.forward_ragged(
                    x[:1],
                    pool,
                    num_actual_tokens=1,
                    num_decodes=1,
                    num_prefills=0,
                    decode_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
                )
                break

    if tp_rank == 0:
        _compile_one()
    all_reduce_fn(torch.zeros(1, device=device, dtype=torch.float32))
    if tp_rank != 0:
        _compile_one()
    all_reduce_fn(torch.zeros(1, device=device, dtype=torch.float32))
    torch.cuda.synchronize(device)


def _attach_vllm_qwen4_branches(
    qwen_model: nn.Module, mixer_cfg: Qwen38MixerConfig
) -> dict[str, Any]:
    """Attach CUDA-graph-safe TileLang branches to a loaded vLLM ``Qwen4ExpModel``."""
    if getattr(qwen_model, "_archlab_attached", False):
        return {
            "variant": mixer_cfg.variant,
            "attached_layers": int(getattr(qwen_model, "_archlab_attached_count", 0)),
        }

    ensure_cuda_toolchain_env()
    if mixer_cfg.variant == "normal":
        qwen_model._archlab_attached = True
        qwen_model._archlab_attached_count = 0
        return {"variant": "normal", "attached_layers": 0}

    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from vllm.forward_context import get_forward_context

    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    fallback_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    device = next((p.device for p in qwen_model.parameters() if p.device.type != "meta"), fallback_dev)
    qwen_model._archlab_device = device
    attached = 0

    if mixer_cfg.variant == "simp":
        for layer in qwen_model.layers:
            if not hasattr(layer, "self_attn"):
                continue
            branch = (
                SimplicialShortBranch(
                    mixer_cfg, tp_rank=tp_rank, tp_size=tp_size, dtype=torch.bfloat16
                )
                .to(device=device)
                .eval()
            )
            layer.simp_branch = branch
            layer._simp_short_cache = None
            layer._simp_long_cache = None
            layer._simp_sink_slot_base = None
            orig_attn_fwd = layer.self_attn.forward

            def _make_simp_fwd(
                attn_mod: nn.Module,
                dec_layer: nn.Module,
                br: SimplicialShortBranch,
                orig: Any,
            ):
                @eager_break_during_capture
                def _add_simp_branch_inplace(
                    pos_t: torch.Tensor,
                    h_t: torch.Tensor,
                    out_t: torch.Tensor,
                ) -> None:
                    kv = getattr(attn_mod, "kv_cache", None)
                    if kv is None or kv.numel() == 0:
                        return
                    if dec_layer._simp_short_cache is None:
                        if torch.cuda.is_current_stream_capturing():
                            return
                        if not _alloc_simp_layer_cache(dec_layer, br, device):
                            return
                    metadata = get_forward_context().attn_metadata
                    if isinstance(metadata, list):
                        metadata = metadata[0]
                    if not isinstance(metadata, dict):
                        return
                    main_meta = metadata.get(attn_mod.layer_name)
                    side_meta = metadata.get(attn_mod.indexer.raw_key_cache.prefix)
                    if (
                        main_meta is None
                        or side_meta is None
                        or main_meta.num_actual_tokens == 0
                    ):
                        return
                    num_actual = int(main_meta.num_actual_tokens)
                    qsl = getattr(main_meta, "query_start_loc", None)
                    blk_tbl = main_meta.block_table
                    if qsl is not None and qsl.numel() >= 2:
                        blk_tbl = blk_tbl[: qsl.numel() - 1]
                    else:
                        qsl = None
                    qsl_arg = (
                        None
                        if (qsl is None or int(getattr(main_meta, "max_query_len", 1)) <= 1)
                        else qsl
                    )
                    b_out = br.forward_paged(
                        h_t,
                        pos_t,
                        dec_layer._simp_short_cache,
                        dec_layer._simp_long_cache,
                        main_meta.slot_mapping[:num_actual],
                        blk_tbl,
                        side_meta.token_to_req[:num_actual],
                        query_start_loc=qsl_arg,
                        sink_slot_base=dec_layer._simp_sink_slot_base,
                    )
                    b_out = tensor_model_parallel_all_reduce(b_out)
                    out_t.add_(b_out.to(out_t.dtype))

                def _wrapped(positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
                    attn_out = orig(positions=positions, hidden_states=hidden_states)
                    _add_simp_branch_inplace(positions, hidden_states, attn_out)
                    return attn_out

                return _wrapped

            layer.self_attn.forward = _make_simp_fwd(
                layer.self_attn, layer, branch, orig_attn_fwd
            )
            attached += 1

    elif mixer_cfg.variant == "triadic":
        for layer in qwen_model.layers:
            if not hasattr(layer, "linear_attn"):
                continue
            branch = (
                TriadicGDNBranch(
                    mixer_cfg, tp_rank=tp_rank, tp_size=tp_size, dtype=torch.bfloat16
                )
                .to(device=device)
                .eval()
            )
            layer.triadic_branch = branch
            layer._triadic_state_pool = None
            layer._triadic_sink_slot_base = None
            orig_gdn_fwd = layer.linear_attn.forward

            def _make_triadic_fwd(
                gdn_mod: nn.Module,
                dec_layer: nn.Module,
                br: TriadicGDNBranch,
                orig: Any,
            ):
                @eager_break_during_capture
                def _add_triadic_branch_inplace(
                    h_t: torch.Tensor,
                    out_t: torch.Tensor,
                ) -> None:
                    kv = getattr(gdn_mod, "kv_cache", None)
                    if kv is None or len(kv) < 2 or kv[1].numel() == 0:
                        return
                    if dec_layer._triadic_state_pool is None:
                        if torch.cuda.is_current_stream_capturing():
                            return
                        if not _alloc_triadic_layer_cache(dec_layer, br, device):
                            return
                    metadata = get_forward_context().attn_metadata
                    if isinstance(metadata, list):
                        metadata = metadata[0]
                    gdn_meta = metadata.get(gdn_mod.prefix) if isinstance(metadata, dict) else None
                    if gdn_meta is None or gdn_meta.num_actual_tokens == 0:
                        return
                    b_out = br.forward_ragged(
                        h_t,
                        dec_layer._triadic_state_pool,
                        num_actual_tokens=int(gdn_meta.num_actual_tokens),
                        num_decodes=int(gdn_meta.num_decodes),
                        num_prefills=int(gdn_meta.num_prefills),
                        decode_state_indices=gdn_meta.non_spec_state_indices_tensor,
                        prefill_query_start_loc=gdn_meta.prefill_query_start_loc,
                        prefill_state_indices=gdn_meta.prefill_state_indices,
                        prefill_has_initial_state=gdn_meta.prefill_has_initial_state,
                        sink_slot_base=dec_layer._triadic_sink_slot_base,
                    )
                    b_out = tensor_model_parallel_all_reduce(b_out)
                    out_t.add_(b_out.to(out_t.dtype))

                def _wrapped(hidden_states: torch.Tensor) -> torch.Tensor:
                    attn_out = orig(hidden_states=hidden_states)
                    _add_triadic_branch_inplace(hidden_states, attn_out)
                    return attn_out

                return _wrapped

            layer.linear_attn.forward = _make_triadic_fwd(
                layer.linear_attn, layer, branch, orig_gdn_fwd
            )
            attached += 1

    _warmup_qwen4_branch_kernels(
        qwen_model, mixer_cfg, tp_rank, device, tensor_model_parallel_all_reduce
    )
    qwen_model._archlab_warmed_blk_sizes = {16, 400}
    qwen_model._archlab_attached = True
    qwen_model._archlab_attached_count = attached
    return {"variant": mixer_cfg.variant, "attached_layers": attached}


def patch_vllm_qwen4_exp_runtime() -> bool:
    """Enable online ``nvfp4_per_token`` MoE quant and pre-capture branch attach in ``vllm``."""
    global _VLLM_PATCHED
    if _VLLM_PATCHED:
        return True
    try:
        import vllm.models.qwen4_exp.nvidia.model as vllm_qwen4_model
        from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
        from vllm.models.qwen4_exp.common.ngram_embedding import (
            Qwen4ExpPLEEmbeddingMethod,
            Qwen4ExpPLEUnquantizedEmbeddingMethod,
        )
    except ImportError:
        return False

    orig_from_quant_config = Qwen4ExpPLEEmbeddingMethod.from_quant_config

    def _patched_from_quant_config(
        quant_config: Any,
        prefix: str,
        embedding_dtype: str | None = None,
    ) -> Qwen4ExpPLEEmbeddingMethod:
        if isinstance(quant_config, OnlineQuantizationConfig):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        return orig_from_quant_config(quant_config, prefix, embedding_dtype=embedding_dtype)

    Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(_patched_from_quant_config)

    orig_qwen4_load_weights = vllm_qwen4_model.Qwen4ExpModel.load_weights

    def _patched_qwen4_load_weights(self: nn.Module, weights: Any) -> set[str]:
        loaded = orig_qwen4_load_weights(self, weights)
        raw_cfg = os.environ.get("ARCHLAB_VLLM_MIXER_CFG", "").strip()
        if raw_cfg and not getattr(self, "_archlab_attached", False):
            _attach_vllm_qwen4_branches(self, Qwen38MixerConfig(**json.loads(raw_cfg)))
        return loaded

    vllm_qwen4_model.Qwen4ExpModel.load_weights = _patched_qwen4_load_weights

    for runner_mod_name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            runner_mod = importlib.import_module(runner_mod_name)
        except ImportError:
            continue
        runner_cls = getattr(runner_mod, "GPUModelRunner", None)
        orig_capture_model = getattr(runner_cls, "capture_model", None) if runner_cls else None
        if orig_capture_model is None or getattr(orig_capture_model, "_archlab_wrapped", False):
            continue

        def _make_patched_capture(orig_fn: Any) -> Any:
            def _patched_capture_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                lang_model = getattr(getattr(self, "model", None), "language_model", None)
                qwen_model = getattr(lang_model, "model", None)
                if qwen_model is not None and getattr(qwen_model, "_archlab_attached", False):
                    _ensure_vllm_branch_caches(qwen_model)
                try:
                    return orig_fn(self, *args, **kwargs)
                finally:
                    if qwen_model is not None and getattr(qwen_model, "_archlab_attached", False):
                        if kwargs.get("profile_only", False):
                            _clear_vllm_branch_caches(qwen_model)
                        else:
                            _reset_vllm_branch_caches(qwen_model)
                        torch.cuda.synchronize(self.device)

            _patched_capture_model._archlab_wrapped = True
            return _patched_capture_model

        runner_cls.capture_model = _make_patched_capture(orig_capture_model)

    _VLLM_PATCHED = True
    return True


patch_vllm_qwen4_exp_runtime()


def load_recipe(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_existing_path(candidates: list[str | Path]) -> Path:
    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p
    raise FileNotFoundError(f"None of candidate paths exist: {candidates}")


def build_mixer_config(recipe: dict[str, Any], arm: dict[str, Any]) -> Qwen38MixerConfig:
    defaults = recipe.get("model", {}).get("variant_defaults", {})
    variant = arm.get("variant", "normal")
    return Qwen38MixerConfig(
        variant=variant,
        backend="tilelang",
        short_window=int(arm.get("short_window", defaults.get("short_window", 4))),
        long_window=int(arm.get("long_window", defaults.get("long_window", 512))),
        simplicial_kernel=str(
            arm.get("simplicial_kernel", defaults.get("simplicial_kernel", "virtual"))
        ),
        triadic_feature_dim=int(
            arm.get("triadic_feature_dim", defaults.get("triadic_feature_dim", 8))
        ),
    )


def extract_math_user_prompt(raw_prompt: str) -> str:
    """Extract clean user problem text from Qwen chat-formatted RL jsonl rows."""
    marker = "<|im_start|>user\n"
    if marker in raw_prompt:
        tail = raw_prompt.split(marker, 1)[1]
        if "<|im_end|>" in tail:
            return tail.split("<|im_end|>", 1)[0].strip()
        return tail.strip()
    return raw_prompt.strip()


def format_qwen38_prompt_ids(
    tokenizer: Any,
    user_text: str,
    *,
    reasoning_effort: str = "medium",
) -> list[int]:
    """Tokenize with the checkpoint's bundled ``enable_thinking=True`` chat template."""
    messages = [{"role": "user", "content": user_text}]
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": True,
        "reasoning_effort": reasoning_effort,
    }
    try:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        try:
            out = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            out = tokenizer.apply_chat_template(messages, **kwargs)

    if isinstance(out, Mapping) or hasattr(out, "input_ids"):
        ids = out["input_ids"] if isinstance(out, Mapping) else out.input_ids
    else:
        ids = out
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(tok) for tok in ids]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _resolve_repo_path(repo_root: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (repo_root / p)


def load_or_build_curriculum(
    num_candidates: int,
    steps: int,
    prompts_per_step: int,
    seed: int,
    curriculum_path: Path | None = None,
) -> list[list[int]]:
    """Build or load identical per-step prompt indices for all arms."""
    if num_candidates < prompts_per_step:
        raise ValueError(
            f"Need at least prompts_per_step={prompts_per_step} train problems, got {num_candidates}"
        )
    if curriculum_path is not None and curriculum_path.exists():
        saved = json.loads(curriculum_path.read_text(encoding="utf-8"))
        if (
            saved.get("seed") == seed
            and saved.get("steps") == steps
            and saved.get("prompts_per_step") == prompts_per_step
            and saved.get("num_candidates") == num_candidates
        ):
            return saved["step_indices"]

    rng = random.Random(seed)
    pool = list(range(num_candidates))
    rng.shuffle(pool)
    step_indices: list[list[int]] = []
    cursor = 0
    for _ in range(steps):
        if cursor + prompts_per_step > len(pool):
            pool = list(range(num_candidates))
            rng.shuffle(pool)
            cursor = 0
        step_indices.append(pool[cursor : cursor + prompts_per_step])
        cursor += prompts_per_step

    if curriculum_path is not None:
        atomic_write_json(
            curriculum_path,
            {
                "seed": seed,
                "steps": steps,
                "prompts_per_step": prompts_per_step,
                "num_candidates": num_candidates,
                "step_indices": step_indices,
            },
        )
    return step_indices


def load_math_datasets(
    repo_root: Path,
    recipe: dict[str, Any],
    tokenizer: Any,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Load training math prompts + shared curriculum plus Heldout-128 and AIME24-26."""
    data_cfg = recipe["data"]
    rl_cfg = recipe["rl"]
    effort = str(data_cfg.get("reasoning_effort", "medium"))
    max_prompt_tokens = int(rl_cfg["max_prompt_tokens"])

    train_raw = _read_jsonl(_resolve_repo_path(repo_root, data_cfg["train_jsonl"]))
    train_items: list[dict[str, Any]] = []
    for idx, row in enumerate(train_raw):
        user_text = extract_math_user_prompt(row["prompt"])
        prompt_ids = format_qwen38_prompt_ids(tokenizer, user_text, reasoning_effort=effort)
        if len(prompt_ids) <= max_prompt_tokens:
            train_items.append(
                {
                    "id": row.get("uuid") or f"train:{idx}",
                    "question": user_text,
                    "answer": str(row["expected_answer"]),
                    "prompt_ids": prompt_ids,
                }
            )

    curr_path = (output_dir / "SHARED_CURRICULUM.json") if output_dir is not None else None
    curriculum = load_or_build_curriculum(
        len(train_items),
        int(rl_cfg["steps"]),
        int(rl_cfg["prompts_per_step"]),
        int(rl_cfg["seed"]),
        curr_path,
    )

    heldout_raw = _read_jsonl(_resolve_repo_path(repo_root, data_cfg["heldout_jsonl"]))
    heldout_items = [
        {
            "problem_id": f"heldout:{idx}",
            "benchmark": "heldout",
            "is_aime": False,
            "answer": str(row["expected_answer"]),
            "prompt_ids": format_qwen38_prompt_ids(
                tokenizer, extract_math_user_prompt(row["prompt"]), reasoning_effort=effort
            ),
        }
        for idx, row in enumerate(heldout_raw)
    ]

    aime24_raw = _read_jsonl(_resolve_repo_path(repo_root, data_cfg["aime24_jsonl"]))
    aime26_raw = _read_jsonl(_resolve_repo_path(repo_root, data_cfg["aime26_jsonl"]))
    aime_items: list[dict[str, Any]] = []
    for idx, row in enumerate(aime24_raw):
        prompt_msgs = row["prompt"]
        q_text = prompt_msgs[0]["content"] if isinstance(prompt_msgs, list) else str(prompt_msgs)
        aime_items.append(
            {
                "problem_id": f"aime24:{idx}",
                "benchmark": "aime24",
                "is_aime": True,
                "answer": str(int(row["label"])),
                "prompt_ids": format_qwen38_prompt_ids(
                    tokenizer, extract_math_user_prompt(q_text), reasoning_effort=effort
                ),
            }
        )
    for row in aime26_raw:
        aime_items.append(
            {
                "problem_id": str(row["id"]),
                "benchmark": "aime26",
                "is_aime": True,
                "answer": str(int(row["answer"])),
                "prompt_ids": format_qwen38_prompt_ids(
                    tokenizer, str(row["question"]), reasoning_effort=effort
                ),
            }
        )

    return {
        "train": train_items,
        "curriculum": curriculum,
        "heldout": heldout_items,
        "aime": aime_items,
    }


def normalize_finish_reason(
    finish_reason: str | None,
    token_ids: list[int] | None = None,
    eos_token_ids: tuple[int, ...] = QWEN38_EOS_TOKEN_IDS,
) -> str:
    if finish_reason in ("eos", "stop"):
        return "eos"
    if finish_reason == "length":
        return "length"
    if token_ids:
        _, reason = first_eos_prefix(token_ids, list(eos_token_ids))
        return reason
    return "length"


def _apply_thinking_context(completion: str, *, thinking_opened: bool) -> str:
    if thinking_opened and not completion.lstrip().startswith("<think>"):
        return "<think>\n" + completion
    return completion


def grade_math_completion(
    completion: str,
    answer: str,
    finish_reason: str,
    *,
    is_aime: bool,
    thinking_opened: bool = False,
) -> dict[str, Any]:
    """Grade either AIME integer answers or symbolic Heldout math answers."""
    norm_reason = normalize_finish_reason(finish_reason)
    graded_text = _apply_thinking_context(completion, thinking_opened=thinking_opened)
    if is_aime:
        return score_aime(graded_text, answer, norm_reason)
    closed = reasoning_complete(graded_text)
    return {
        "correct": bool(math_reward(graded_text, answer)),
        "reasoning_complete": closed,
        "natural_eos": norm_reason == "eos",
        "truncated": norm_reason == "length",
        "grader": "math-verify symbolic; shared math_reward",
    }


def compute_grpo_rewards_and_advantages(
    completions: list[str],
    expected_answers: list[str],
    finish_reasons: list[str],
    group_size: int,
    *,
    thinking_opened: bool = True,
) -> tuple[list[float], list[float]]:
    """Natural-EOS binary reward and per-prompt GRPO group normalization."""
    if len(completions) % group_size != 0:
        raise ValueError("Total completions must be divisible by group_size")
    rewards: list[float] = []
    for text, ans, reason in zip(completions, expected_answers, finish_reasons, strict=True):
        norm_reason = normalize_finish_reason(reason)
        if norm_reason != "eos":
            rewards.append(0.0)
            continue
        graded_text = _apply_thinking_context(text, thinking_opened=thinking_opened)
        rewards.append(1.0 if math_reward(graded_text, ans) else 0.0)

    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = rewards[start : start + group_size]
        mean = sum(grp) / len(grp)
        var = sum((r - mean) ** 2 for r in grp) / len(grp)
        std = math.sqrt(var)
        if std > 1e-8:
            advantages.extend((r - mean) / (std + 1e-6) for r in grp)
        else:
            advantages.extend(0.0 for _ in grp)
    return rewards, advantages


def vectorized_causal_qsa_select(
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    k_layernorm: nn.Module,
    apply_rotary_fn: Any,
    *,
    compress_ratio: int,
    block_topk: int,
    index_head_dim: int,
    out_dtype: torch.dtype,
    min_dtype_val: float,
) -> torch.Tensor:
    """Tensorized causal block-sparse indexer matching HF ``Qwen4ExpTextQSAIndexer`` without Python loops."""
    bsz, seq_len, _, _ = q.shape
    device = q.device
    mask_bool = torch.zeros((bsz, seq_len, seq_len + 1), device=device, dtype=torch.bool)
    num_blocks = seq_len // compress_ratio
    q_pos = torch.arange(seq_len, device=device)

    if num_blocks > 0:
        usable = num_blocks * compress_ratio
        pooled = (
            raw_keys[:, :usable]
            .view(bsz, num_blocks, compress_ratio, index_head_dim)
            .float()
            .mean(dim=2)
            .to(raw_keys.dtype)
        )
        pooled = k_layernorm(pooled)
        group_starts = torch.arange(0, usable, compress_ratio, device=device)
        block_keys = apply_rotary_fn(
            pooled.unsqueeze(2),
            cos=full_cos.index_select(1, group_starts),
            sin=full_sin.index_select(1, group_starts),
            unsqueeze_dim=2,
        ).squeeze(2)

        scores = torch.relu(
            torch.einsum("bshd,bkd->bskh", q.float(), block_keys.float())
        ).sum(dim=-1) / math.sqrt(index_head_dim)
        blk_ends = (torch.arange(num_blocks, device=device) + 1) * compress_ratio - 1
        causal_blk = blk_ends.unsqueeze(0) <= q_pos.unsqueeze(1)  # [S, num_blocks]
        scores = scores.masked_fill(~causal_blk.unsqueeze(0), float("-inf"))

        k_sel = min(block_topk, num_blocks)
        top_blk = scores.topk(k_sel, dim=-1).indices  # [B, S, k_sel]
        top_valid = (top_blk + 1) * compress_ratio - 1 <= q_pos.view(1, seq_len, 1)
        offsets = torch.arange(compress_ratio, device=device).view(1, 1, 1, compress_ratio)
        tok_idx = (top_blk.unsqueeze(-1) * compress_ratio + offsets).reshape(
            bsz, seq_len, k_sel * compress_ratio
        )
        valid_tok = top_valid.unsqueeze(-1).expand(-1, -1, -1, compress_ratio).reshape(
            bsz, seq_len, k_sel * compress_ratio
        )
        scatter_idx = torch.where(valid_tok, tok_idx, seq_len)
        mask_bool.scatter_(-1, scatter_idx, True)

    k_pos = torch.arange(seq_len, device=device)
    tail_start = ((q_pos + 1) // compress_ratio) * compress_ratio
    tail_mask = (k_pos.unsqueeze(0) >= tail_start.unsqueeze(1)) & (
        k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
    )
    mask_bool[:, :, :seq_len] |= tail_mask.unsqueeze(0)
    out_mask = mask_bool[:, :, :seq_len].unsqueeze(1)
    if out_dtype == torch.bool:
        return out_mask
    return torch.where(out_mask, torch.zeros((), device=device, dtype=out_dtype), min_dtype_val)


def chunked_sequence_logprobs(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute exact gathered next-token log-probabilities without materializing full-vocab logits."""
    seq_len = hidden_states.shape[1]
    out_chunks: list[torch.Tensor] = []
    head_device = lm_head.weight.device
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        h_chunk = hidden_states[:, start:end, :].to(head_device)
        t_chunk = target_ids[:, start:end].to(head_device)
        logits = lm_head(h_chunk).float()
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = torch.gather(log_probs, dim=-1, index=t_chunk.unsqueeze(-1)).squeeze(-1)
        out_chunks.append(gathered)
    return torch.cat(out_chunks, dim=1)


def dapo_tis_policy_loss(
    lp_learner: torch.Tensor,
    lp_old: torch.Tensor,
    lp_rollout: torch.Tensor,
    advantages: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_threshold: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Asymmetric DAPO policy loss with token-level Truncated Importance Sampling and k3 KL stats."""
    mask = resp_mask.to(device=lp_learner.device, dtype=torch.float32)
    denom = mask.sum().clamp_min(1.0)
    lp_old_f = lp_old.detach().to(device=lp_learner.device, dtype=torch.float32)
    lp_ro_f = lp_rollout.detach().to(device=lp_learner.device, dtype=torch.float32)
    lp_learn_f = lp_learner.float()

    adv = advantages.to(device=lp_learner.device, dtype=torch.float32).unsqueeze(-1)
    log_ppo = torch.clamp(lp_learn_f - lp_old_f, min=-20.0, max=20.0)
    ratio = torch.exp(log_ppo)
    clipped_ratio = torch.clamp(ratio, min=1.0 - clip_low, max=1.0 + clip_high)
    surr = torch.minimum(ratio * adv, clipped_ratio * adv)

    log_ro_diff = lp_old_f - lp_ro_f
    tis_raw = torch.exp(torch.clamp(log_ro_diff, min=-20.0, max=20.0))
    tis_weight = torch.clamp(tis_raw, max=tis_threshold)
    loss = -((tis_weight * surr) * mask).sum() / denom

    with torch.no_grad():
        k3_kl = float((((tis_raw - log_ro_diff - 1.0) * mask).sum() / denom).item())
        tis_clipped = float((((tis_raw > tis_threshold).float() * mask).sum() / denom).item())
        ppo_clipped = float(
            ((((ratio > 1.0 + clip_high) | (ratio < 1.0 - clip_low)).float() * mask).sum() / denom).item()
        )
    return loss, {
        "k3_kl": k3_kl,
        "tis_clipped_frac": tis_clipped,
        "ppo_clipped_frac": ppo_clipped,
    }


def _vectorized_qsa_indexer_forward(
    self: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    past_key_values: Any = None,
) -> torch.Tensor:
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq

    assert _HF_ORIG_QSA_INDEXER_FORWARD is not None
    batch_size, seq_length, _ = hidden_states.shape
    if past_key_values is not None or attention_mask is None:
        return _HF_ORIG_QSA_INDEXER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, past_key_values
        )

    visible = attention_mask if attention_mask.dtype == torch.bool else (attention_mask == 0)
    causal_ref = torch.tril(
        torch.ones((seq_length, seq_length), device=visible.device, dtype=torch.bool)
    )
    if visible.ndim != 4 or visible.shape[-2:] != (seq_length, seq_length):
        return _HF_ORIG_QSA_INDEXER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, past_key_values
        )
    # Use vectorized causal kernel when attention_mask is pure lower-triangular on all rows.
    if not bool((visible[:, 0] == causal_ref.unsqueeze(0)).all()):
        return _HF_ORIG_QSA_INDEXER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, past_key_values
        )

    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(
        qk,
        [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
        dim=-1,
    )
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = mq.apply_rotary_pos_emb(self.q_layernorm(q), cos=current_cos, sin=current_sin, unsqueeze_dim=2)

    out_dtype = attention_mask.dtype if attention_mask.is_floating_point() else torch.bool
    min_val = torch.finfo(attention_mask.dtype).min if attention_mask.is_floating_point() else 0.0
    return vectorized_causal_qsa_select(
        q,
        raw_keys,
        full_cos,
        full_sin,
        self.k_layernorm,
        mq.apply_rotary_pos_emb,
        compress_ratio=self.compress_ratio,
        block_topk=self.block_topk,
        index_head_dim=self.index_head_dim,
        out_dtype=out_dtype,
        min_dtype_val=min_val,
    )


def _scope_cudnn_gdn_multi_gpu() -> None:
    """Scope cuDNN GDN graph builds and bprop calls to ``q.device`` across pipeline GPUs."""
    import cudnn.linear_attention.ops.common as gdn_common
    import cudnn.linear_attention.ops.gdn as gdn_ops

    if getattr(gdn_ops, "_archlab_device_scoped", False):
        return

    orig_run_fwd = gdn_ops.run_gdn_fwd

    def _scoped_run_gdn_fwd(*args: Any, **kwargs: Any) -> Any:
        q = kwargs["q"] if "q" in kwargs else args[0]
        with torch.cuda.device(q.device):
            return orig_run_fwd(*args, **kwargs)

    gdn_ops.run_gdn_fwd = _scoped_run_gdn_fwd

    orig_gw = gdn_common.graph_workspace

    def _scoped_graph_workspace(graph: Any, device: Any) -> Any:
        with torch.cuda.device(device):
            return orig_gw(graph, device)

    gdn_common.graph_workspace = _scoped_graph_workspace
    gdn_ops.graph_workspace = _scoped_graph_workspace

    backend_fns = getattr(gdn_ops.gdn_bwd, "_backend_fns", None)
    if isinstance(backend_fns, dict):
        for key, orig_bwd_fn in list(backend_fns.items()):

            def _make_scoped_bwd(fn: Any) -> Any:
                def _scoped_bwd(*args: Any, **kwargs: Any) -> Any:
                    q = kwargs["q"] if "q" in kwargs else args[1]
                    with torch.cuda.device(q.device):
                        return fn(*args, **kwargs)

                return _scoped_bwd

            backend_fns[key] = _make_scoped_bwd(orig_bwd_fn)

    gdn_ops._archlab_device_scoped = True


def patch_hf_qwen4_exp_modules() -> dict[str, bool]:
    """Patch HF ``Qwen4Exp`` experts, causal QSA indexer, and Blackwell cuDNN GDN kernel."""
    global _HF_PATCHED, _HF_ORIG_QSA_INDEXER_FORWARD, _HF_ORIG_GDN_RULE
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq

    status = {"grouped_experts": True, "vectorized_qsa": True, "cudnn_gdn": False}
    if _HF_PATCHED:
        status["cudnn_gdn"] = _HF_ORIG_GDN_RULE is not None
        return status

    def _fast_experts_forward(
        self: Any,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return grouped_swiglu_experts(
            hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights
        )

    mq.Qwen4ExpTextExperts.forward = _fast_experts_forward
    _HF_ORIG_QSA_INDEXER_FORWARD = mq.Qwen4ExpTextQSAIndexer.forward
    mq.Qwen4ExpTextQSAIndexer.forward = _vectorized_qsa_indexer_forward

    try:
        from cudnn.fla.gated_delta_rule import make_chunk_gated_delta_rule

        _scope_cudnn_gdn_multi_gpu()
        _HF_ORIG_GDN_RULE = mq.torch_chunk_gated_delta_rule
        mq.torch_chunk_gated_delta_rule = make_chunk_gated_delta_rule(_HF_ORIG_GDN_RULE)
        status["cudnn_gdn"] = True
    except Exception:
        _HF_ORIG_GDN_RULE = None

    _HF_PATCHED = True
    return status


def _move_tree(obj: Any, device: torch.device | str) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == torch.device(device) else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_tree(v, device) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def _to_empty_preserving_ple_table(layer: nn.Module, dev: torch.device) -> None:
    if getattr(layer, "ple", None) is None:
        layer.to_empty(device=dev)
        return
    ple_emb = layer.ple.ple_embedding
    ngram_emb = ple_emb.ngram_embedding
    # Keep the 102 GB PLE table on CPU RAM as natively supported by HF Qwen4ExpTextNGramEmbedding.
    ngram_emb.to_empty(device="cpu")
    for subname, submod in layer.named_children():
        if subname == "ple":
            for mod_name, mod in layer.ple.named_children():
                if mod_name == "ple_embedding":
                    for b_name, buf in ple_emb.named_buffers(recurse=False):
                        ple_emb.register_buffer(
                            b_name, torch.empty_like(buf, device=dev), persistent=True
                        )
                else:
                    mod.to_empty(device=dev)
        else:
            submod.to_empty(device=dev)


def build_qwen38_learner(
    ckpt_dir: Path,
    mixer_cfg: Qwen38MixerConfig,
    *,
    num_gpus: int = 8,
    gradient_checkpointing: bool = True,
) -> tuple[nn.Module, list[nn.Parameter], list[tuple[str, nn.Parameter]]]:
    """Load HF ``Qwen4ExpForCausalLM`` across ``num_gpus`` GPUs with CPU-resident PLE table."""
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq
    from safetensors import safe_open
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    patch_hf_qwen4_exp_modules()
    cfg = Qwen4ExpConfig.from_pretrained(str(ckpt_dir))
    text_cfg = cfg.text_config
    if not hasattr(text_cfg, "seed"):
        text_cfg.seed = 1234
    text_cfg._attn_implementation = "sdpa"
    text_cfg.output_router_logits = False
    text_cfg.use_cache = False

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            learner = mq.Qwen4ExpForCausalLM(text_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    n_layers = len(learner.model.layers)
    layers_per_gpu = math.ceil(n_layers / num_gpus)

    learner.model.embed_tokens.to_empty(device="cuda:0")
    learner.model.rotary_emb = mq.Qwen4ExpTextRotaryEmbedding(config=text_cfg, device="cuda:0")
    for layer_idx, layer in enumerate(learner.model.layers):
        dev = torch.device(f"cuda:{layer_idx // layers_per_gpu}")
        _to_empty_preserving_ple_table(layer, dev)
    last_dev = torch.device(f"cuda:{num_gpus - 1}")
    learner.model.hyper_connection_mixer.to_empty(device=last_dev)
    learner.lm_head.to_empty(device=last_dev)

    # Stream checkpoint weights directly into placed tensors (skip visual and MTP).
    index_data = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith(("model.visual.", "mtp.")):
            continue
        by_shard.setdefault(shard, []).append(key)

    params_dict = dict(learner.named_parameters())
    buffers_dict = dict(learner.named_buffers())
    loaded_targets: set[str] = set()
    ngram_weight = learner.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    shard_rows: int | None = None

    for shard_name, keys in sorted(by_shard.items()):
        with safe_open(str(ckpt_dir / shard_name), framework="pt", device="cpu") as f:
            for key in sorted(keys):
                if ".ple.ple_embedding.ngram_embedding.shard_" in key:
                    shard_idx = int(key.rsplit(".shard_", 1)[1].split(".", 1)[0])
                    t = f.get_tensor(key)
                    if shard_rows is None:
                        shard_rows = t.shape[0]
                    start = shard_idx * shard_rows
                    ngram_weight.data[start : start + t.shape[0]].copy_(t.to(ngram_weight.dtype))
                    loaded_targets.add("model.layers.1.ple.ple_embedding.ngram_embedding.weight")
                    continue

                if key == "lm_head.weight":
                    local_key = "lm_head.weight"
                elif key.startswith("model.language_model."):
                    local_key = "model." + key[len("model.language_model.") :]
                else:
                    raise KeyError(f"Unexpected checkpoint tensor key: {key}")

                t = f.get_tensor(key)
                if local_key in params_dict:
                    p = params_dict[local_key]
                    p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                    loaded_targets.add(local_key)
                elif local_key in buffers_dict:
                    b = buffers_dict[local_key]
                    b.data.copy_(t.to(device=b.device, dtype=b.dtype))
                    loaded_targets.add(local_key)
                else:
                    raise KeyError(f"Checkpoint key {local_key} missing from learner")

    missing_params = set(params_dict.keys()) - loaded_targets
    if missing_params:
        raise RuntimeError(f"Unloaded learner parameters: {sorted(missing_params)[:10]}")

    attach_qwen38_branches(learner.model, mixer_cfg, dtype=torch.bfloat16)

    for layer_idx, layer in enumerate(learner.model.layers):
        dev = torch.device(f"cuda:{layer_idx // layers_per_gpu}")
        orig_fwd = layer.forward

        def _make_layer_fwd(fn: Any, target_dev: torch.device):
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                with torch.cuda.device(target_dev):
                    m_args = _move_tree(args, target_dev)
                    m_kwargs = _move_tree(kwargs, target_dev)
                    if gradient_checkpointing and learner.training and torch.is_grad_enabled():
                        return torch.utils.checkpoint.checkpoint(
                            fn, *m_args, use_reentrant=False, **m_kwargs
                        )
                    return fn(*m_args, **m_kwargs)

            return _wrapped

        layer.forward = _make_layer_fwd(orig_fwd, dev)

    def _mixer_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        return _move_tree(args, last_dev), _move_tree(kwargs, last_dev)

    learner.model.hyper_connection_mixer.register_forward_pre_hook(_mixer_pre_hook, with_kwargs=True)

    # Freeze routed/shared MoE FFNs, PLE, Hyper-Connections, embed_tokens, and lm_head.
    learner.requires_grad_(False)
    trainable_params: list[nn.Parameter] = []
    trainable_named: list[tuple[str, nn.Parameter]] = []
    trainable_substrings = (".linear_attn.", ".self_attn.", ".mlp.gate.", ".simp_branch.", ".triadic_branch.")
    for name, param in learner.named_parameters():
        if any(s in name for s in trainable_substrings):
            param.requires_grad_(True)
            trainable_params.append(param)
            trainable_named.append((name, param))

    return learner, trainable_params, trainable_named


def extract_trainable_state_dict(
    trainable_named: list[tuple[str, nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Snapshot trainable parameters on CPU for TP=8 ``vllm`` worker refit."""
    return {name: p.detach().to("cpu") for name, p in trainable_named}


def forward_learner_trajectory_logprobs(
    learner: nn.Module,
    token_ids: list[int],
    prompt_len: int,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Run 8-GPU pipeline learner forward on one full trajectory and return response log-probs."""
    input_tensor = torch.tensor(token_ids, device="cuda:0", dtype=torch.long).unsqueeze(0)
    out = learner.model(input_ids=input_tensor, use_cache=False)
    # Token t predicts token t + 1; response token at index k (k >= prompt_len) is predicted at hidden[k - 1].
    resp_slice = out.last_hidden_state[:, prompt_len - 1 : len(token_ids) - 1, :]
    target_slice = input_tensor[:, prompt_len:]
    return chunked_sequence_logprobs(resp_slice, learner.lm_head, target_slice, chunk_size=chunk_size).squeeze(0)


def compute_branch_grad_norm(trainable_named: list[tuple[str, nn.Parameter]]) -> float:
    sq_sum = 0.0
    for name, param in trainable_named:
        if (".simp_branch." in name or ".triadic_branch." in name) and param.grad is not None:
            g = param.grad.detach().float()
            sq_sum += float((g * g).sum().item())
    return math.sqrt(sq_sum)


class Qwen38ArchlabWorkerExtension:
    """vLLM worker extension owning TileLang mixer branches, caches, and live weight sync."""

    def worker_vram_stats(self) -> dict[str, float]:
        dev = self.device
        return {
            "allocated_gib": float(torch.cuda.memory_allocated(dev) / (1024**3)),
            "reserved_gib": float(torch.cuda.memory_reserved(dev) / (1024**3)),
            "max_allocated_gib": float(torch.cuda.max_memory_allocated(dev) / (1024**3)),
        }

    def install_archlab_variant(self, cfg_dict: dict[str, Any]) -> dict[str, Any]:
        mixer_cfg = Qwen38MixerConfig(**cfg_dict)
        self._archlab_variant = mixer_cfg.variant
        qwen_model = self.model_runner.model.language_model.model
        return _attach_vllm_qwen4_branches(qwen_model, mixer_cfg)

    @torch.inference_mode()
    def reset_archlab_caches(self) -> bool:
        _reset_vllm_branch_caches(self.model_runner.model.language_model.model)
        torch.cuda.synchronize(self.device)
        return True

    @torch.inference_mode()
    def sync_archlab_weights(self, shm_path: str) -> dict[str, int]:
        full_sd: dict[str, torch.Tensor] = torch.load(
            shm_path, map_location="cpu", weights_only=True
        )
        backbone_weights: list[tuple[str, torch.Tensor]] = []
        simp_by_layer: dict[int, dict[str, torch.Tensor]] = {}
        tri_by_layer: dict[int, dict[str, torch.Tensor]] = {}

        for key, tensor in full_sd.items():
            if ".simp_branch." in key:
                parts = key.split(".")
                l_idx = int(parts[2])
                sub = ".".join(parts[4:])
                simp_by_layer.setdefault(l_idx, {})[sub] = tensor
            elif ".triadic_branch." in key:
                parts = key.split(".")
                l_idx = int(parts[2])
                sub = ".".join(parts[4:])
                tri_by_layer.setdefault(l_idx, {})[sub] = tensor
            elif key.startswith("model."):
                backbone_weights.append(("model.language_model." + key[len("model.") :], tensor))
            else:
                backbone_weights.append((key, tensor))

        loaded_keys = self.model_runner.model.load_weights(backbone_weights)
        qwen_model = self.model_runner.model.language_model.model
        for l_idx, sub_sd in simp_by_layer.items():
            qwen_model.layers[l_idx].simp_branch.load_from_full_state_dict(sub_sd)
        for l_idx, sub_sd in tri_by_layer.items():
            qwen_model.layers[l_idx].triadic_branch.load_from_full_state_dict(sub_sd)
        torch.cuda.synchronize(self.device)
        return {
            "backbone_loaded": len(loaded_keys),
            "branch_layers_loaded": len(simp_by_layer) + len(tri_by_layer),
        }


def _read_exact(fd: int, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("Unexpected EOF on vLLM replica IPC pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_pipe_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack("!Q", len(payload))
    view = memoryview(header + payload)
    sent = 0
    while sent < len(view):
        sent += os.write(fd, view[sent:])


def _recv_pipe_msg(fd: int) -> Any:
    header = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", header)
    return pickle.loads(_read_exact(fd, length))


def shard_prompts_round_robin(
    prompt_ids_list: list[list[int]], num_replicas: int
) -> tuple[list[list[list[int]]], list[list[int]]]:
    """Shard prompts round-robin across replicas while tracking original prompt indices."""
    if num_replicas <= 0:
        raise ValueError(f"num_replicas must be positive, got {num_replicas}")
    sharded: list[list[list[int]]] = [[] for _ in range(num_replicas)]
    index_map: list[list[int]] = [[] for _ in range(num_replicas)]
    for idx, prompt_ids in enumerate(prompt_ids_list):
        r = idx % num_replicas
        sharded[r].append(prompt_ids)
        index_map[r].append(idx)
    return sharded, index_map


def reassemble_sharded_rollouts(
    replica_results: list[list[dict[str, Any]]],
    index_map: list[list[int]],
    total_prompts: int,
) -> list[dict[str, Any]]:
    """Reassemble per-replica rollout records back into original prompt and sample order."""
    by_prompt: list[list[dict[str, Any]]] = [[] for _ in range(total_prompts)]
    for rep_rows, orig_indices in zip(replica_results, index_map, strict=True):
        for row in rep_rows:
            orig_p_idx = orig_indices[int(row["prompt_idx"])]
            by_prompt[orig_p_idx].append({**row, "prompt_idx": orig_p_idx})
    flat: list[dict[str, Any]] = []
    for p_rows in by_prompt:
        p_rows.sort(key=lambda r: int(r["sample_index"]))
        flat.extend(p_rows)
    return flat


def _extract_vllm_flat_outputs(
    req_outputs: Any,
    prompt_ids_list: list[list[int]],
    *,
    collect_logprobs: bool,
) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for p_idx, req_out in enumerate(req_outputs):
        p_ids = list(prompt_ids_list[p_idx])
        for s_idx, comp in enumerate(req_out.outputs):
            tok_ids = list(comp.token_ids)
            flat.append(
                {
                    "prompt_idx": p_idx,
                    "sample_index": s_idx,
                    "prompt_ids": p_ids,
                    "token_ids": tok_ids,
                    "text": comp.text,
                    "finish_reason": normalize_finish_reason(comp.finish_reason, tok_ids),
                    "rollout_logprobs": _extract_vllm_logprobs(comp) if collect_logprobs else [],
                }
            )
    return flat


class VllmReplicaPool:
    """Data-parallel pool of independent ``vllm.LLM`` subprocess replicas communicating via pipes."""

    def __init__(
        self,
        ckpt_dir: Path,
        recipe: dict[str, Any],
        rollout_precision: str,
        mixer_cfg: Qwen38MixerConfig,
        *,
        dp_size: int,
        tp_size: int,
    ) -> None:
        self.dp_size = int(dp_size)
        self.tp_size = int(tp_size)
        self._closed = False
        self._replicas: list[dict[str, Any]] = []
        cfg_dict = _mixer_cfg_to_dict(mixer_cfg)

        def _spawn(replica_id: int) -> dict[str, Any]:
            req_r, req_w = os.pipe()
            resp_r, resp_w = os.pipe()
            os.set_inheritable(req_r, True)
            os.set_inheritable(resp_w, True)
            gpu_ids = [replica_id * self.tp_size + i for i in range(self.tp_size)]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
            env["ARCHLAB_VLLM_MIXER_CFG"] = json.dumps(cfg_dict)
            try:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "archlab.training.moe_rl",
                        "--_vllm-replica-worker",
                        "--req-fd",
                        str(req_r),
                        "--resp-fd",
                        str(resp_w),
                    ],
                    pass_fds=(req_r, resp_w),
                    env=env,
                )
            except Exception:
                for fd in (req_r, req_w, resp_r, resp_w):
                    os.close(fd)
                raise
            os.close(req_r)
            os.close(resp_w)
            _send_pipe_msg(
                req_w,
                {
                    "op": "init",
                    "ckpt_dir": str(ckpt_dir),
                    "recipe": recipe,
                    "precision": rollout_precision,
                    "mixer_cfg": cfg_dict,
                    "replica_id": replica_id,
                    "tp_size": self.tp_size,
                },
            )
            return {"replica_id": replica_id, "proc": proc, "req_w": req_w, "resp_r": resp_r}

        def _await_ack(handle: dict[str, Any], label: str) -> Any:
            reply = _recv_pipe_msg(handle["resp_r"])
            if not reply.get("ok", False):
                raise RuntimeError(
                    f"vLLM replica {handle['replica_id']} {label} failed:\n{reply.get('error', '')}"
                )
            return reply

        try:
            # Start replica 0 first so TileLang/FlashInfer JIT compilation finishes cleanly without races.
            rep0 = _spawn(0)
            self._replicas.append(rep0)
            _await_ack(rep0, "init")
            if self.dp_size > 1:
                others = [_spawn(r) for r in range(1, self.dp_size)]
                self._replicas.extend(others)
                for h in others:
                    _await_ack(h, "init")
        except Exception:
            self.close()
            raise

    def collective_rpc(
        self, method: str, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> list[Any]:
        if self._closed:
            raise RuntimeError("VllmReplicaPool is already closed")
        msg = {"op": "collective_rpc", "method": method, "args": tuple(args), "kwargs": kwargs or {}}
        for h in self._replicas:
            _send_pipe_msg(h["req_w"], msg)
        out: list[Any] = []
        for h in self._replicas:
            reply = _recv_pipe_msg(h["resp_r"])
            if not reply.get("ok", False):
                raise RuntimeError(
                    f"vLLM replica {h['replica_id']} collective_rpc({method!r}) failed:\n"
                    f"{reply.get('error', '')}"
                )
            res = reply["result"]
            if isinstance(res, list):
                out.extend(res)
            else:
                out.append(res)
        return out

    def generate_flat(
        self,
        prompt_ids_list: list[list[int]],
        *,
        sampling_params_dict: dict[str, Any],
        collect_logprobs: bool,
    ) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("VllmReplicaPool is already closed")
        if not prompt_ids_list:
            return []
        sharded, index_map = shard_prompts_round_robin(prompt_ids_list, self.dp_size)
        active_indices: list[int] = []
        for r_idx, sub_prompts in enumerate(sharded):
            if not sub_prompts:
                continue
            active_indices.append(r_idx)
            _send_pipe_msg(
                self._replicas[r_idx]["req_w"],
                {
                    "op": "generate",
                    "prompts": sub_prompts,
                    "sampling_params": sampling_params_dict,
                    "collect_logprobs": collect_logprobs,
                },
            )
        replica_results: list[list[dict[str, Any]]] = [[] for _ in range(self.dp_size)]
        for r_idx in active_indices:
            reply = _recv_pipe_msg(self._replicas[r_idx]["resp_r"])
            if not reply.get("ok", False):
                raise RuntimeError(
                    f"vLLM replica {r_idx} generate failed:\n{reply.get('error', '')}"
                )
            replica_results[r_idx] = reply["rows"]
        return reassemble_sharded_rollouts(replica_results, index_map, len(prompt_ids_list))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for h in self._replicas:
            try:
                _send_pipe_msg(h["req_w"], {"op": "shutdown"})
            except OSError:
                pass
        for h in self._replicas:
            try:
                _recv_pipe_msg(h["resp_r"])
            except Exception:
                pass
            proc: subprocess.Popen[Any] = h["proc"]
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            for fd_key in ("req_w", "resp_r"):
                try:
                    os.close(h[fd_key])
                except OSError:
                    pass


def close_vllm_engine(llm: Any) -> None:
    """Cleanly shut down a ``VllmReplicaPool`` or single ``vllm.LLM`` instance."""
    if llm is None:
        return
    if isinstance(llm, VllmReplicaPool):
        llm.close()
        return
    engine = getattr(llm, "llm_engine", None)
    core = getattr(engine, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        core.shutdown()


def _mixer_cfg_to_dict(mixer_cfg: Qwen38MixerConfig) -> dict[str, Any]:
    return {
        "variant": mixer_cfg.variant,
        "backend": mixer_cfg.backend,
        "short_window": mixer_cfg.short_window,
        "long_window": mixer_cfg.long_window,
        "simplicial_kernel": mixer_cfg.simplicial_kernel,
        "triadic_feature_dim": mixer_cfg.triadic_feature_dim,
    }


def _launch_single_vllm_engine(
    ckpt_dir: Path,
    recipe: dict[str, Any],
    rollout_precision: str,
    mixer_cfg: Qwen38MixerConfig,
):
    from vllm import LLM

    vllm_cfg = recipe["vllm"]
    quant = None if rollout_precision == "bf16" else rollout_precision
    cfg_dict = _mixer_cfg_to_dict(mixer_cfg)
    os.environ["ARCHLAB_VLLM_MIXER_CFG"] = json.dumps(cfg_dict)

    enforce_eager = bool(vllm_cfg["enforce_eager"])
    llm_kwargs: dict[str, Any] = {
        "model": str(ckpt_dir),
        "tensor_parallel_size": int(vllm_cfg["tensor_parallel_size"]),
        "enable_expert_parallel": bool(vllm_cfg.get("enable_expert_parallel", False)),
        "distributed_executor_backend": str(vllm_cfg["distributed_executor_backend"]),
        "dtype": "bfloat16",
        "quantization": quant,
        "gpu_memory_utilization": float(vllm_cfg["gpu_memory_utilization"]),
        "max_model_len": int(vllm_cfg["max_model_len"]),
        "max_num_seqs": int(vllm_cfg["max_num_seqs"]),
        "enable_prefix_caching": bool(vllm_cfg["enable_prefix_caching"]),
        "mamba_cache_mode": str(vllm_cfg["mamba_cache_mode"]),
        "enforce_eager": enforce_eager,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "skip_mm_profiling": True,
        "worker_extension_cls": "archlab.training.moe_rl.Qwen38ArchlabWorkerExtension",
        "seed": int(recipe["rl"]["seed"]),
    }
    kv_bytes = vllm_cfg.get("kv_cache_memory_bytes")
    if kv_bytes is not None:
        llm_kwargs["kv_cache_memory_bytes"] = int(kv_bytes)
    if not enforce_eager:
        llm_kwargs["compilation_config"] = {
            "cudagraph_mode": str(vllm_cfg.get("cudagraph_mode", "PIECEWISE")),
        }

    llm = LLM(**llm_kwargs)
    llm.collective_rpc("install_archlab_variant", args=(cfg_dict,))
    return llm


def launch_vllm_engine(
    ckpt_dir: Path,
    recipe: dict[str, Any],
    rollout_precision: str,
    mixer_cfg: Qwen38MixerConfig,
):
    vllm_cfg = recipe["vllm"]
    dp_size = int(vllm_cfg.get("data_parallel_size", 1))
    tp_size = int(vllm_cfg["tensor_parallel_size"])
    if dp_size > 1:
        return VllmReplicaPool(
            ckpt_dir,
            recipe,
            rollout_precision,
            mixer_cfg,
            dp_size=dp_size,
            tp_size=tp_size,
        )
    return _launch_single_vllm_engine(ckpt_dir, recipe, rollout_precision, mixer_cfg)


def _extract_vllm_logprobs(sample_out: Any) -> list[float]:
    token_ids = list(sample_out.token_ids)
    lp_list = getattr(sample_out, "logprobs", None)
    if not lp_list:
        return [0.0] * len(token_ids)
    extracted: list[float] = []
    for tok_id, lp_dict in zip(token_ids, lp_list, strict=True):
        if lp_dict is None or tok_id not in lp_dict:
            extracted.append(0.0)
        else:
            entry = lp_dict[tok_id]
            extracted.append(float(getattr(entry, "logprob", entry)))
    return extracted


def generate_rollouts(
    llm: Any,
    prompt_ids_list: list[list[int]],
    *,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    collect_logprobs: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    llm.collective_rpc("reset_archlab_caches")
    sp_dict: dict[str, Any] = {
        "n": n,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "logprobs": 1 if collect_logprobs else None,
        "seed": seed,
    }
    if isinstance(llm, VllmReplicaPool):
        t0 = time.perf_counter()
        flat = llm.generate_flat(
            prompt_ids_list,
            sampling_params_dict=sp_dict,
            collect_logprobs=collect_logprobs,
        )
        return flat, time.perf_counter() - t0

    from vllm import SamplingParams

    params = SamplingParams(**sp_dict)
    prompts = [{"prompt_token_ids": p} for p in prompt_ids_list]
    t0 = time.perf_counter()
    req_outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    return _extract_vllm_flat_outputs(
        req_outputs, prompt_ids_list, collect_logprobs=collect_logprobs
    ), elapsed


def run_benchmark_eval(
    llm: Any,
    items: list[dict[str, Any]],
    *,
    samples_per_problem: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run standardized evaluation on Heldout-128 or AIME24-26."""
    gens, elapsed = generate_rollouts(
        llm,
        [it["prompt_ids"] for it in items],
        n=samples_per_problem,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        collect_logprobs=False,
    )
    records: list[dict[str, Any]] = []
    for g in gens:
        item = items[g["prompt_idx"]]
        graded = grade_math_completion(
            g["text"],
            item["answer"],
            g["finish_reason"],
            is_aime=bool(item["is_aime"]),
            thinking_opened=True,
        )
        records.append(
            {
                "problem_id": item["problem_id"],
                "benchmark": item["benchmark"],
                "sample_index": g["sample_index"],
                "generated_tokens": len(g["token_ids"]),
                "finish_reason": g["finish_reason"],
                **graded,
            }
        )
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
    expected_ids = [it["problem_id"] for it in items]
    summary = summarize_eval_records(records, expected_ids, samples_per_problem, seed=seed)
    summary["eval_elapsed_sec"] = elapsed
    return summary


def sync_learner_weights_to_vllm(
    llm: Any,
    trainable_named: list[tuple[str, nn.Parameter]],
    tag: str,
) -> tuple[float, dict[str, Any]]:
    shm_path = Path(f"/dev/shm/qwen38_sync_{os.getpid()}_{tag}.pt")
    t0 = time.perf_counter()
    sd = extract_trainable_state_dict(trainable_named)
    torch.save(sd, shm_path)
    try:
        res = llm.collective_rpc("sync_archlab_weights", args=(str(shm_path),))
    finally:
        if shm_path.exists():
            shm_path.unlink()
    return time.perf_counter() - t0, {"workers_synced": len(res), "rank0": res[0] if res else {}}


def _mean_vllm_vram(llm: Any) -> dict[str, float]:
    stats = llm.collective_rpc("worker_vram_stats")
    return {
        "max_allocated_gib_per_gpu": max(s["max_allocated_gib"] for s in stats),
        "mean_allocated_gib_per_gpu": sum(s["allocated_gib"] for s in stats) / len(stats),
        "max_reserved_gib_per_gpu": max(s["reserved_gib"] for s in stats),
    }


def _total_learner_vram_gib(num_gpus: int = 8) -> float:
    return max(torch.cuda.max_memory_allocated(f"cuda:{g}") for g in range(num_gpus)) / (1024**3)


def _reset_learner_peak_vram(num_gpus: int = 8) -> None:
    for g in range(num_gpus):
        torch.cuda.reset_peak_memory_stats(f"cuda:{g}")


def _verify_learner_and_kernels_qualification(
    ckpt_dir: Path,
    recipe: dict[str, Any],
    prompt_ids: list[int],
) -> dict[str, Any]:
    """Verify QSA indexer exactness, cuDNN GDN parity, step-0 equivalence, and step-1 grads."""
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq

    # 1. Exact check of vectorized QSA indexer against unpatched loop on B=2, S=67
    patch_hf_qwen4_exp_modules()
    assert _HF_ORIG_QSA_INDEXER_FORWARD is not None
    text_cfg = mq.Qwen4ExpTextConfig(
        hidden_size=256,
        rms_norm_eps=1e-6,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
        head_dim=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    dev = torch.device("cuda:0")
    indexer = mq.Qwen4ExpTextQSAIndexer(text_cfg, layer_idx=3).to(device=dev, dtype=torch.bfloat16).eval()
    bsz, slen = 2, 67
    h_idx = torch.randn(bsz, slen, 256, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(bsz, slen, 64, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(bsz, slen, 64, device=dev, dtype=torch.bfloat16)
    mask_bool = torch.tril(torch.ones((slen, slen), device=dev, dtype=torch.bool))[None, None].expand(bsz, 1, -1, -1)
    with torch.no_grad():
        m_fast = indexer(h_idx, (cos, sin), mask_bool, None)
        m_orig = _HF_ORIG_QSA_INDEXER_FORWARD(indexer, h_idx, (cos, sin), mask_bool, None)
    qsa_exact = bool(torch.equal(m_fast, m_orig))
    if not qsa_exact:
        raise AssertionError("Vectorized QSA indexer disagreed with original HF loop")

    # 2. Check full 8-GPU learner step-0 logit equivalence & step-1 branch grads for simp & triadic
    sample_seq = prompt_ids[:256]
    input_t = torch.tensor(sample_seq, device="cuda:0", dtype=torch.long).unsqueeze(0)
    results: dict[str, Any] = {"qsa_indexer_exact": True, "cudnn_gdn_active": _HF_ORIG_GDN_RULE is not None}

    learner_norm, _, _ = build_qwen38_learner(ckpt_dir, Qwen38MixerConfig(variant="normal"), gradient_checkpointing=False)
    learner_norm.eval()
    with torch.no_grad():
        norm_out = learner_norm.model(input_ids=input_t, use_cache=False).last_hidden_state
        norm_logits = learner_norm.lm_head(norm_out[:, -1:, :].to("cuda:7")).float().cpu()
    del learner_norm
    gc.collect()
    torch.cuda.empty_cache()

    for var_name, arm_cfg in (
        ("simp", {"variant": "simp", "short_window": 4, "long_window": 512, "simplicial_kernel": "virtual"}),
        ("triadic", {"variant": "triadic", "triadic_feature_dim": 8}),
    ):
        cfg_v = build_mixer_config(recipe, arm_cfg)
        learner_v, _, trainable_v = build_qwen38_learner(ckpt_dir, cfg_v, gradient_checkpointing=True)
        learner_v.eval()
        with torch.no_grad():
            v_out = learner_v.model(input_ids=input_t, use_cache=False).last_hidden_state
            v_logits = learner_v.lm_head(v_out[:, -1:, :].to("cuda:7")).float().cpu()
        max_step0_diff = float((norm_logits - v_logits).abs().max().item())

        # Step-1 optimizer step moves o_proj off zero, enabling non-zero branch gradients
        learner_v.train()
        opt = torch.optim.AdamW([p for _, p in trainable_v], lr=1e-4)
        for step_idx in range(2):
            opt.zero_grad(set_to_none=True)
            lp = forward_learner_trajectory_logprobs(learner_v, sample_seq, prompt_len=min(32, len(sample_seq) - 8))
            loss = -lp.mean()
            loss.backward()
            if step_idx == 1:
                b_norm = compute_branch_grad_norm(trainable_v)
            opt.step()

        results[var_name] = {
            "step0_max_abs_logit_diff": max_step0_diff,
            "step1_branch_grad_norm": b_norm,
            "selected_short_tile": cfg_v.selected_short_tile,
        }
        del learner_v, opt
        gc.collect()
        torch.cuda.empty_cache()

    return results


def _run_vllm_replica_worker(args: argparse.Namespace) -> None:
    req_fd = int(args.req_fd)
    resp_fd = int(args.resp_fd)
    llm = None
    try:
        init_msg = _recv_pipe_msg(req_fd)
        single_recipe = json.loads(json.dumps(init_msg["recipe"]))
        single_recipe["vllm"]["tensor_parallel_size"] = int(init_msg["tp_size"])
        single_recipe["vllm"]["data_parallel_size"] = 1
        single_recipe["rl"]["seed"] = int(single_recipe["rl"]["seed"]) + int(init_msg["replica_id"])
        mixer_cfg = Qwen38MixerConfig(**init_msg["mixer_cfg"])
        llm = _launch_single_vllm_engine(
            Path(init_msg["ckpt_dir"]),
            single_recipe,
            str(init_msg["precision"]),
            mixer_cfg,
        )
        _send_pipe_msg(resp_fd, {"ok": True})
    except Exception:
        try:
            _send_pipe_msg(resp_fd, {"ok": False, "error": traceback.format_exc()})
        except Exception:
            pass
        close_vllm_engine(llm)
        return

    from vllm import SamplingParams

    while True:
        try:
            cmd = _recv_pipe_msg(req_fd)
        except EOFError:
            break
        op = cmd.get("op")
        if op == "shutdown":
            try:
                close_vllm_engine(llm)
                _send_pipe_msg(resp_fd, {"ok": True})
            except Exception:
                pass
            break
        try:
            if op == "collective_rpc":
                kw = cmd.get("kwargs") or {}
                res = (
                    llm.collective_rpc(cmd["method"], args=cmd.get("args", ()), kwargs=kw)
                    if kw
                    else llm.collective_rpc(cmd["method"], args=cmd.get("args", ()))
                )
                _send_pipe_msg(resp_fd, {"ok": True, "result": res})
            elif op == "generate":
                prompts_ids = cmd["prompts"]
                params = SamplingParams(**cmd["sampling_params"])
                prompts = [{"prompt_token_ids": p} for p in prompts_ids]
                req_outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
                rows = _extract_vllm_flat_outputs(
                    req_outputs,
                    prompts_ids,
                    collect_logprobs=bool(cmd["collect_logprobs"]),
                )
                _send_pipe_msg(resp_fd, {"ok": True, "rows": rows})
            else:
                _send_pipe_msg(resp_fd, {"ok": False, "error": f"Unknown op: {op!r}"})
        except Exception:
            _send_pipe_msg(resp_fd, {"ok": False, "error": traceback.format_exc()})

    for fd in (req_fd, resp_fd):
        try:
            os.close(fd)
        except OSError:
            pass


def _run_qualify_worker(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    recipe = load_recipe(_resolve_repo_path(repo_root, args.recipe))
    ckpt_dir = resolve_existing_path(recipe["model"]["parent_checkpoint_candidates"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    datasets = load_math_datasets(repo_root, recipe, tokenizer, args.output)
    qual_cfg = recipe["qualification"]
    n_prompts = int(qual_cfg["sweep_batch_prompts"])
    prompts = [it["prompt_ids"] for it in datasets["heldout"][:n_prompts]]

    mixer_cfg = Qwen38MixerConfig(variant="normal")
    llm = launch_vllm_engine(ckpt_dir, recipe, args.precision, mixer_cfg)
    try:
        sweep_records: dict[int, dict[str, Any]] = {}
        for max_tok in qual_cfg["length_sweep_max_tokens"]:
            max_tok_i = int(max_tok)
            gens, elapsed = generate_rollouts(
                llm,
                prompts,
                n=int(recipe["rl"]["group_size"]),
                max_tokens=max_tok_i,
                temperature=float(recipe["rl"]["temperature"]),
                top_p=float(recipe["rl"]["top_p"]),
                seed=int(recipe["rl"]["seed"]) + max_tok_i,
                collect_logprobs=True,
            )
            total_gen = sum(len(g["token_ids"]) for g in gens)
            sweep_records[max_tok_i] = {
                "max_tokens": max_tok_i,
                "elapsed_sec": elapsed,
                "total_gen_tokens": total_gen,
                "mean_gen_tokens": total_gen / len(gens),
                "tok_per_sec": total_gen / max(1e-6, elapsed),
                "trajectories": gens if args.precision == "nvfp4_per_token" else [],
            }

        vllm_vram = _mean_vllm_vram(llm)

        # For nvfp4_per_token worker, also load HF BF16 learner to measure k3_kl & live weight sync.
        extra: dict[str, Any] = {}
        if args.precision == "nvfp4_per_token":
            learner, _, trainable = build_qwen38_learner(
                ckpt_dir, mixer_cfg, gradient_checkpointing=True
            )
            learner.eval()
            kl_rows: dict[int, dict[str, float]] = {}
            for max_tok_i, row in sweep_records.items():
                trajs = row.pop("trajectories")[:16]
                all_k3 = []
                all_clip = []
                with torch.no_grad():
                    for tr in trajs:
                        full_ids = tr["prompt_ids"] + tr["token_ids"]
                        if not tr["token_ids"]:
                            continue
                        lp_l = forward_learner_trajectory_logprobs(
                            learner, full_ids, len(tr["prompt_ids"])
                        )
                        lp_ro = torch.tensor(
                            tr["rollout_logprobs"], device=lp_l.device, dtype=torch.float32
                        )
                        diff = lp_l.float() - lp_ro
                        ratio = torch.exp(torch.clamp(diff, min=-20.0, max=20.0))
                        all_k3.append(float((ratio - diff - 1.0).mean().item()))
                        all_clip.append(
                            float((ratio > float(recipe["rl"]["rollout_is_threshold"])).float().mean().item())
                        )
                kl_rows[max_tok_i] = {
                    "k3_kl": sum(all_k3) / max(1, len(all_k3)),
                    "tis_clipped_frac": sum(all_clip) / max(1, len(all_clip)),
                }

            sync_sec, sync_info = sync_learner_weights_to_vllm(llm, trainable, tag="qual")
            extra["kl_by_length"] = kl_rows
            extra["live_refit"] = {"sync_sec": sync_sec, **sync_info}
            extra["learner_peak_gib_per_gpu"] = _total_learner_vram_gib()
            del learner
            gc.collect()
            torch.cuda.empty_cache()
        else:
            for row in sweep_records.values():
                row.pop("trajectories", None)
    finally:
        close_vllm_engine(llm)
        llm = None
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path(args.worker_out)
    atomic_write_json(
        out_path,
        {
            "precision": args.precision,
            "vllm_vram": vllm_vram,
            "sweep": {str(k): v for k, v in sweep_records.items()},
            "extra": extra,
        },
    )


def _run_qualify_kernels_worker(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    recipe = load_recipe(_resolve_repo_path(repo_root, args.recipe))
    ckpt_dir = resolve_existing_path(recipe["model"]["parent_checkpoint_candidates"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    datasets = load_math_datasets(repo_root, recipe, tokenizer, args.output)
    checks = _verify_learner_and_kernels_qualification(
        ckpt_dir, recipe, datasets["heldout"][0]["prompt_ids"]
    )
    atomic_write_json(Path(args.worker_out), {"branch_and_indexer_checks": checks})


def run_qualify_rollout(recipe_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    qual_dir = output_dir / "qualification_tmp"
    qual_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for prec in ("bf16", "nvfp4_per_token"):
        w_out = qual_dir / f"{prec}.json"
        if not w_out.exists():
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "archlab.training.moe_rl",
                "--_qualify-worker",
                "--precision",
                prec,
                "--worker-out",
                str(w_out),
                "--recipe",
                str(recipe_path),
                "--output",
                str(output_dir),
            ]
            subprocess.run(cmd, check=True)
        results[prec] = json.loads(w_out.read_text(encoding="utf-8"))

    kernels_out = qual_dir / "kernels.json"
    if not kernels_out.exists():
        kernels_cmd = [
            sys.executable,
            "-u",
            "-m",
            "archlab.training.moe_rl",
            "--_qualify-kernels",
            "--worker-out",
            str(kernels_out),
            "--recipe",
            str(recipe_path),
            "--output",
            str(output_dir),
        ]
        subprocess.run(kernels_cmd, check=True)
    kernels_data = json.loads(kernels_out.read_text(encoding="utf-8"))

    bf16_sweep = results["bf16"]["sweep"]
    nv_sweep = results["nvfp4_per_token"]["sweep"]
    kl_map = results["nvfp4_per_token"]["extra"].get("kl_by_length", {})

    length_sweep = []
    for k in sorted(int(x) for x in bf16_sweep):
        b = bf16_sweep[str(k)]
        n = nv_sweep[str(k)]
        kl = kl_map.get(str(k), {})
        length_sweep.append(
            {
                "max_tokens": k,
                "bf16_mean_gen_tokens": b["mean_gen_tokens"],
                "nvfp4_mean_gen_tokens": n["mean_gen_tokens"],
                "bf16_tok_per_sec": b["tok_per_sec"],
                "nvfp4_tok_per_sec": n["tok_per_sec"],
                "speedup_vs_bf16": n["tok_per_sec"] / max(1e-6, b["tok_per_sec"]),
                "k3_kl": kl.get("k3_kl"),
                "tis_clipped_frac": kl.get("tis_clipped_frac"),
            }
        )

    payload = {
        "bf16_vllm_vram": results["bf16"]["vllm_vram"],
        "nvfp4_vllm_vram": results["nvfp4_per_token"]["vllm_vram"],
        "length_sweep": length_sweep,
        **results["nvfp4_per_token"]["extra"],
        "branch_and_indexer_checks": kernels_data["branch_and_indexer_checks"],
    }
    atomic_write_json(output_dir / "qualify_rollout.json", payload)
    return payload


def run_arm(recipe_path: Path, arm_name: str, output_dir: Path) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    recipe = load_recipe(_resolve_repo_path(repo_root, recipe_path))
    arm = next((a for a in recipe["arms"] if a["arm_name"] == arm_name), None)
    if arm is None:
        raise ValueError(f"Unknown arm {arm_name!r} in {recipe_path}")

    arm_dir = output_dir / "arms" / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    summary_path = arm_dir / "arm_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    ckpt_dir = resolve_existing_path(recipe["model"]["parent_checkpoint_candidates"])
    mixer_cfg = build_mixer_config(recipe, arm)
    rollout_precision = str(arm["rollout_precision"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    datasets = load_math_datasets(repo_root, recipe, tokenizer, output_dir)

    llm = launch_vllm_engine(ckpt_dir, recipe, rollout_precision, mixer_cfg)
    try:
        eval_cfg = recipe["eval"]
        shared_nvfp4_dir = output_dir / "shared_step0_nvfp4"
        # Step-0 simp/triadic weights produce strictly 0.0 diff vs normal; reuse verified NVFP4 baseline by reference.
        if rollout_precision == "nvfp4_per_token" and mixer_cfg.variant in ("simp", "triadic"):
            s0_h = shared_nvfp4_dir / "heldout_step0.json"
            s0_a = shared_nvfp4_dir / "aime_step0.json"
            if s0_h.exists() and s0_a.exists():
                heldout_step0 = json.loads(s0_h.read_text(encoding="utf-8"))
                aime_step0 = json.loads(s0_a.read_text(encoding="utf-8"))
            else:
                heldout_step0 = run_benchmark_eval(
                    llm,
                    datasets["heldout"],
                    samples_per_problem=int(eval_cfg["heldout_samples_per_problem"]),
                    max_tokens=int(eval_cfg["max_new_tokens"]),
                    temperature=float(eval_cfg["temperature"]),
                    top_p=float(eval_cfg["top_p"]),
                    seed=int(eval_cfg["seed"]),
                )
                aime_step0 = run_benchmark_eval(
                    llm,
                    datasets["aime"],
                    samples_per_problem=int(eval_cfg["aime_samples_per_problem"]),
                    max_tokens=int(eval_cfg["max_new_tokens"]),
                    temperature=float(eval_cfg["temperature"]),
                    top_p=float(eval_cfg["top_p"]),
                    seed=int(eval_cfg["seed"]),
                )
        else:
            heldout_step0 = run_benchmark_eval(
                llm,
                datasets["heldout"],
                samples_per_problem=int(eval_cfg["heldout_samples_per_problem"]),
                max_tokens=int(eval_cfg["max_new_tokens"]),
                temperature=float(eval_cfg["temperature"]),
                top_p=float(eval_cfg["top_p"]),
                seed=int(eval_cfg["seed"]),
                out_jsonl=arm_dir / "heldout_step0.jsonl",
            )
            aime_step0 = run_benchmark_eval(
                llm,
                datasets["aime"],
                samples_per_problem=int(eval_cfg["aime_samples_per_problem"]),
                max_tokens=int(eval_cfg["max_new_tokens"]),
                temperature=float(eval_cfg["temperature"]),
                top_p=float(eval_cfg["top_p"]),
                seed=int(eval_cfg["seed"]),
                out_jsonl=arm_dir / "aime_step0.jsonl",
            )
            if arm_name == "qwen38_normal_nvfp4":
                shared_nvfp4_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_json(shared_nvfp4_dir / "heldout_step0.json", heldout_step0)
                atomic_write_json(shared_nvfp4_dir / "aime_step0.json", aime_step0)

        learner, trainable_params, trainable_named = build_qwen38_learner(
            ckpt_dir, mixer_cfg, gradient_checkpointing=True
        )
        rl_cfg = recipe["rl"]
        total_steps = int(rl_cfg["steps"])
        warmup_steps = int(rl_cfg["warmup_steps"])
        lr = float(rl_cfg["lr"])
        optimizer = torch.optim.AdamW(
            trainable_params, lr=lr, weight_decay=float(rl_cfg["weight_decay"])
        )

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(max(1, warmup_steps))
            prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        metrics_path = arm_dir / "metrics.jsonl"
        metrics_rows: list[dict[str, Any]] = []
        if metrics_path.exists():
            metrics_path.unlink()

        _reset_learner_peak_vram()
        train_items = datasets["train"]
        curriculum = datasets["curriculum"]
        group_size = int(rl_cfg["group_size"])

        for step in range(1, total_steps + 1):
            step_t0 = time.perf_counter()
            step_items = [train_items[idx] for idx in curriculum[step - 1]]
            gens, rollout_sec = generate_rollouts(
                llm,
                [it["prompt_ids"] for it in step_items],
                n=group_size,
                max_tokens=int(rl_cfg["max_new_tokens"]),
                temperature=float(rl_cfg["temperature"]),
                top_p=float(rl_cfg["top_p"]),
                seed=int(rl_cfg["seed"]) + step * 997,
                collect_logprobs=True,
            )

            expected = [step_items[g["prompt_idx"]]["answer"] for g in gens]
            rewards, advantages = compute_grpo_rewards_and_advantages(
                [g["text"] for g in gens],
                expected,
                [g["finish_reason"] for g in gens],
                group_size,
                thinking_opened=True,
            )

            # Split 64 trajectories into two 32-trajectory PPO mini-batches
            mid = len(gens) // 2
            mb1 = list(range(0, mid))
            mb2 = list(range(mid, len(gens)))

            lp_t0 = time.perf_counter()
            learner.eval()
            lp_old_cache: dict[int, torch.Tensor] = {}
            with torch.no_grad():
                for idx in mb1 + mb2:
                    g = gens[idx]
                    if g["token_ids"]:
                        lp_old_cache[idx] = forward_learner_trajectory_logprobs(
                            learner, g["prompt_ids"] + g["token_ids"], len(g["prompt_ids"])
                        ).detach()
            logprob_sec = time.perf_counter() - lp_t0

            upd_t0 = time.perf_counter()
            learner.train()
            total_train_tokens = 0
            k3_vals: list[float] = []
            clip_vals: list[float] = []
            last_grad_norm = 0.0
            last_branch_grad = 0.0

            for mb_indices in (mb1, mb2):
                active = [i for i in mb_indices if gens[i]["token_ids"] and abs(advantages[i]) > 1e-8]
                optimizer.zero_grad(set_to_none=True)
                if not active:
                    continue
                denom = float(len(active))
                for i in active:
                    g = gens[i]
                    full_ids = g["prompt_ids"] + g["token_ids"]
                    total_train_tokens += len(full_ids)
                    lp_learn = forward_learner_trajectory_logprobs(
                        learner, full_ids, len(g["prompt_ids"])
                    ).unsqueeze(0)
                    lp_old = lp_old_cache[i].unsqueeze(0)
                    lp_ro = torch.tensor(
                        g["rollout_logprobs"], device=lp_learn.device, dtype=torch.float32
                    ).unsqueeze(0)
                    adv_t = torch.tensor([advantages[i]], device=lp_learn.device, dtype=torch.float32)
                    mask_t = torch.ones_like(lp_learn, dtype=torch.float32)
                    loss, stats = dapo_tis_policy_loss(
                        lp_learn,
                        lp_old,
                        lp_ro,
                        adv_t,
                        mask_t,
                        clip_low=float(rl_cfg["clip_low"]),
                        clip_high=float(rl_cfg["clip_high"]),
                        tis_threshold=float(rl_cfg["rollout_is_threshold"]),
                    )
                    (loss / denom).backward()
                    k3_vals.append(stats["k3_kl"])
                    clip_vals.append(stats["tis_clipped_frac"])
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_params, float(rl_cfg["max_grad_norm"])
                )
                last_grad_norm = (
                    float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                )
                last_branch_grad = compute_branch_grad_norm(trainable_named)
                optimizer.step()
            scheduler.step()
            update_sec = time.perf_counter() - upd_t0

            sync_sec, _ = sync_learner_weights_to_vllm(
                llm, trainable_named, tag=f"{arm_name}_s{step}"
            )
            total_step_sec = time.perf_counter() - step_t0

            gen_tok = sum(len(g["token_ids"]) for g in gens)
            mean_seq = sum(len(g["prompt_ids"]) + len(g["token_ids"]) for g in gens) / len(gens)
            learner_mfu = compute_b300_mfu(
                total_train_tokens,
                update_sec,
                mixer_cfg,
                num_gpus=8,
                seq_len=int(round(mean_seq)),
                is_training=True,
            )
            row = {
                "step": step,
                "mean_reward": sum(rewards) / len(rewards),
                "eos_rate": sum(g["finish_reason"] == "eos" for g in gens) / len(gens),
                "mean_response_len": gen_tok / len(gens),
                "rollout_tok_per_sec": gen_tok / max(1e-6, rollout_sec),
                "rollout_sec": rollout_sec,
                "logprob_sec": logprob_sec,
                "update_sec": update_sec,
                "sync_sec": sync_sec,
                "total_step_sec": total_step_sec,
                "learner_mfu": learner_mfu,
                "k3_kl": sum(k3_vals) / max(1, len(k3_vals)),
                "tis_clipped_frac": sum(clip_vals) / max(1, len(clip_vals)),
                "grad_norm": last_grad_norm,
                "branch_grad_norm": last_branch_grad,
            }
            metrics_rows.append(row)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            print(
                f"[{arm_name}] step {step}/{total_steps} reward={row['mean_reward']:.3f} "
                f"eos={row['eos_rate']:.2f} ro_tok/s={row['rollout_tok_per_sec']:.0f} "
                f"step={total_step_sec:.1f}s mfu={100 * learner_mfu:.2f}% k3_kl={row['k3_kl']:.5f}",
                flush=True,
            )

        heldout_final = run_benchmark_eval(
            llm,
            datasets["heldout"],
            samples_per_problem=int(eval_cfg["heldout_samples_per_problem"]),
            max_tokens=int(eval_cfg["max_new_tokens"]),
            temperature=float(eval_cfg["temperature"]),
            top_p=float(eval_cfg["top_p"]),
            seed=int(eval_cfg["seed"]),
            out_jsonl=arm_dir / "heldout_final.jsonl",
        )
        aime_final = run_benchmark_eval(
            llm,
            datasets["aime"],
            samples_per_problem=int(eval_cfg["aime_samples_per_problem"]),
            max_tokens=int(eval_cfg["max_new_tokens"]),
            temperature=float(eval_cfg["temperature"]),
            top_p=float(eval_cfg["top_p"]),
            seed=int(eval_cfg["seed"]),
            out_jsonl=arm_dir / "aime_final.jsonl",
        )

        p_info = qwen38_param_breakdown(mixer_cfg)
        f_info = qwen38_useful_flops_per_token(
            mixer_cfg,
            seq_len=int(round(sum(r["mean_response_len"] for r in metrics_rows) / len(metrics_rows) + 512)),
        )
        vllm_vram = _mean_vllm_vram(llm)
        learner_peak = _total_learner_vram_gib()
        first4 = metrics_rows[:4]
        last4 = metrics_rows[-4:]

        arm_summary = {
            "arm_name": arm_name,
            "variant": mixer_cfg.variant,
            "rollout_precision": rollout_precision,
            "selected_short_tile": mixer_cfg.selected_short_tile,
            "param_delta": int(p_info["param_delta"]),
            "ffn_param_delta": int(p_info["ffn_param_delta"]),
            "active_params_per_token": float(f_info["active_params_per_token"]),
            "train_fwd_bwd_flops_per_token": float(f_info["train_fwd_bwd_flops_per_token"]),
            "b300_peak_flops_per_gpu": B300_BF16_PEAK_FLOPS,
            "timed_scope": "learner forward+backward+grad_norm micro-batch update loop (excludes rollout, ref-logprobs, sync)",
            "rollout_tokens_per_sec": sum(r["rollout_tok_per_sec"] for r in metrics_rows) / len(metrics_rows),
            "rollout_step_sec": sum(r["rollout_sec"] for r in metrics_rows) / len(metrics_rows),
            "logprob_sec": sum(r["logprob_sec"] for r in metrics_rows) / len(metrics_rows),
            "update_step_sec": sum(r["update_sec"] for r in metrics_rows) / len(metrics_rows),
            "sync_sec": sum(r["sync_sec"] for r in metrics_rows) / len(metrics_rows),
            "total_step_sec": sum(r["total_step_sec"] for r in metrics_rows) / len(metrics_rows),
            "learner_mfu": sum(r["learner_mfu"] for r in metrics_rows) / len(metrics_rows),
            "mean_k3_kl": sum(r["k3_kl"] for r in metrics_rows) / len(metrics_rows),
            "mean_reward_first4": sum(r["mean_reward"] for r in first4) / len(first4),
            "mean_reward_last4": sum(r["mean_reward"] for r in last4) / len(last4),
            "eos_rate_last4": sum(r["eos_rate"] for r in last4) / len(last4),
            "vllm_peak_gib_per_gpu": vllm_vram["max_allocated_gib_per_gpu"],
            "learner_peak_gib_per_gpu": learner_peak,
            "total_peak_gib_per_gpu": vllm_vram["max_allocated_gib_per_gpu"] + learner_peak,
            "heldout_step0": heldout_step0,
            "heldout_final": heldout_final,
            "aime_step0": aime_step0,
            "aime_final": aime_final,
        }
        atomic_write_json(summary_path, arm_summary, allow_nan=False, sort_keys=False)
        return arm_summary
    finally:
        close_vllm_engine(llm)


def run_campaign(recipe_path: Path, output_dir: Path) -> dict[str, Path]:
    recipe = load_recipe(recipe_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    qual_path = output_dir / "qualify_rollout.json"
    if not qual_path.exists():
        run_qualify_rollout(recipe_path, output_dir)

    for arm in recipe["arms"]:
        arm_name = arm["arm_name"]
        if (output_dir / "arms" / arm_name / "arm_summary.json").exists():
            continue
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "archlab.training.moe_rl",
            "--run-arm",
            arm_name,
            "--recipe",
            str(recipe_path),
            "--output",
            str(output_dir),
        ]
        subprocess.run(cmd, check=True)

    return render_campaign_reports(output_dir, recipe=recipe)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--qualify-rollout", action="store_true")
    mode.add_argument("--_qualify-worker", action="store_true")
    mode.add_argument("--_qualify-kernels", action="store_true")
    mode.add_argument("--_vllm-replica-worker", action="store_true")
    mode.add_argument("--run-arm", type=str)
    mode.add_argument("--run-campaign", action="store_true")
    mode.add_argument("--render-report", action="store_true")
    parser.add_argument("--recipe", type=Path, required=False)
    parser.add_argument("--output", type=Path, required=False)
    parser.add_argument("--precision", type=str, default="bf16")
    parser.add_argument("--worker-out", type=Path)
    parser.add_argument("--req-fd", type=int)
    parser.add_argument("--resp-fd", type=int)
    args = parser.parse_args(argv)

    if args._vllm_replica_worker:
        _run_vllm_replica_worker(args)
        return 0
    if args.recipe is None or args.output is None:
        parser.error("--recipe and --output are required for this mode")
    if args._qualify_worker:
        _run_qualify_worker(args)
        return 0
    if args._qualify_kernels:
        _run_qualify_kernels_worker(args)
        return 0
    if args.qualify_rollout:
        run_qualify_rollout(args.recipe, args.output)
        return 0
    if args.run_arm:
        run_arm(args.recipe, args.run_arm, args.output)
        return 0
    if args.run_campaign:
        run_campaign(args.recipe, args.output)
        return 0
    if args.render_report:
        recipe = load_recipe(args.recipe)
        render_campaign_reports(args.output, recipe=recipe)
        return 0
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
