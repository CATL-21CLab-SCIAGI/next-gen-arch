"""Consolidated TileLang BF16 GQA, joint 2-simplicial, Flash-GQA, sparse, and decode kernels.

Derived from TileLang FlashAttention/GQA scheduling examples (Copyright Tile-AI, MIT; see docs/NOTICE.md).
Tensor layout is [batch, sequence, heads, head_dim] with head_dim in {64, 128}. Architecture mechanisms
remain independent of Megatron and training execution adapters.
"""
# Note: Do NOT enable ``from __future__ import annotations`` because ``@T.prim_func``
# evaluates closure tensor shape expressions in parameter annotations at runtime.

import math
import types
from functools import cache, partial
from numbers import Real

import tilelang
import tilelang.language as T
import torch
from torch.nn import functional as F

from archlab.architectures.tilelang_ops import _dummy_tensor, _tl_ink2_delta_dsink_k

MAX_SHORT_WINDOW = 64
_FAST_MATH = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
_JOINT_PASS_CFG = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}
_SPARSE_MODES = {"swa": 0, "dsa": 1, "csa": 2, "hca": 3}


def validate_inputs(q, k1, k2, v1, v2, short_window, long_window, *, allow_value_dim=False):
    if q.ndim != 4 or any(x.ndim != 4 for x in (k1, k2, v1, v2)):
        raise ValueError("expected [batch, sequence, heads, head_dim]")
    if min(short_window, long_window) < 1 or short_window > long_window:
        raise ValueError("require 1 <= short_window <= long_window")
    b, n, heads, d = q.shape
    if min(b, n, heads, d) < 1:
        raise ValueError("empty attention dimensions are unsupported")
    if k2.shape != k1.shape or v2.shape != v1.shape or v1.shape[:3] != k1.shape[:3]:
        raise ValueError("both key/value branches must have matching batch, sequence and heads")
    if v1.shape[-1] < 1 or (not allow_value_dim and v1.shape[-1] != d):
        raise ValueError("unsupported value head dimension")
    if k1.shape[2] < 1 or k1.shape[:2] != (b, n) or k1.shape[-1] != d or heads % k1.shape[2]:
        raise ValueError("incompatible grouped-query geometry")
    if any(x.dtype != q.dtype or x.device != q.device for x in (k1, k2, v1, v2)):
        raise ValueError("all inputs must have the same dtype and device")


def _score_scale(scale, dim):
    if scale is None:
        return 1 / math.sqrt(dim)
    if not isinstance(scale, Real) or not math.isfinite(scale):
        raise ValueError("scale must be a finite real number")
    return float(scale)


def reference_simplicial(
    q, k1, k2, v1, v2, short_window, long_window, *, query_positions=None, scale=None, doc_id=None
):
    """Tiny-sequence oracle; explicitly joint-normalizes all causal key pairs (optional doc_id)."""
    validate_inputs(q, k1, k2, v1, v2, short_window, long_window, allow_value_dim=True)
    scale = _score_scale(scale, q.shape[-1])
    groups = q.shape[2] // k1.shape[2]
    k1, k2, v1, v2 = [x.repeat_interleave(groups, dim=2) for x in (k1, k2, v1, v2)]
    outputs = []
    positions = range(q.shape[1]) if query_positions is None else query_positions
    for i in positions:
        if not 0 <= i < q.shape[1]:
            raise ValueError("oracle query position outside sequence")
        j = slice(max(0, i - short_window + 1), i + 1)
        k = slice(max(0, i - long_window + 1), i + 1)
        scores = torch.einsum("bhd,bjhd,bkhd->bhjk", q[:, i], k1[:, j], k2[:, k])
        if doc_id is not None:
            di = doc_id[:, i : i + 1]
            valid = (doc_id[:, j] == di)[:, None, :, None] & (doc_id[:, k] == di)[:, None, None, :]
            scores = scores.masked_fill(~valid, -torch.inf)
        probabilities = (scores * scale).flatten(-2).softmax(-1).reshape_as(scores)
        outputs.append(torch.einsum("bhjk,bjhd,bkhd->bhd", probabilities, v1[:, j], v2[:, k]))
    return torch.stack(outputs, dim=1)


def reference_normal(q, k, v, long_window, scale=None, *, doc_id=None):
    """Ordinary causal GQA oracle (optional doc_id)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or long_window < 1:
        raise ValueError("expected [batch, sequence, heads, head_dim] and long_window >= 1")
    scale = _score_scale(scale, q.shape[-1])
    groups = q.shape[2] // k.shape[2]
    k, v = k.repeat_interleave(groups, dim=2), v.repeat_interleave(groups, dim=2)
    outputs = []
    for i in range(q.shape[1]):
        span = slice(max(0, i - long_window + 1), i + 1)
        scores = torch.einsum("bhd,bkhd->bhk", q[:, i], k[:, span]) * scale
        if doc_id is not None:
            valid = (doc_id[:, span] == doc_id[:, i : i + 1])[:, None, :]
            scores = scores.masked_fill(~valid, -torch.inf)
        probs = scores.softmax(-1)
        outputs.append(torch.einsum("bhk,bkhd->bhd", probs, v[:, span]))
    return torch.stack(outputs, dim=1)


@cache
def _unused_lengths(device):
    return torch.empty(3, device=device, dtype=torch.int32)


def _short_slots(window):
    """Padded short-axis tile: 16 for w<=16 decode/joint kernels, else power of two."""
    if not 1 <= window <= MAX_SHORT_WINDOW:
        raise ValueError(f"short window must be in [1, {MAX_SHORT_WINDOW}]")
    return max(16, 1 << (window - 1).bit_length())


def _train_short_slots(window):
    """Tight power-of-two short-axis tile (>=2) for key-owned training forward."""
    if not 1 <= window <= MAX_SHORT_WINDOW:
        raise ValueError(f"short window must be in [1, {MAX_SHORT_WINDOW}]")
    return max(2, 1 << (window - 1).bit_length())


def _simplicial_tile_config(
    short_window: int, long_window: int, head_dim: int, *, slots_fn=_short_slots
) -> tuple[int, int, int, int]:
    slots = slots_fn(short_window)
    fwd_bq = max(1, 64 // slots)
    fwd_bn = 64 if (0 < long_window <= 64) else 128
    bwd_bq = 64 if (short_window >= 16 and head_dim <= 64) else 32
    return slots, fwd_bq, fwd_bn, bwd_bq


@tilelang.jit(out_idx=[5, 6], pass_configs=_JOINT_PASS_CFG)
def _forward_kernel(
    B,
    N,
    HQ,
    HK,
    D,
    S,
    W1,
    W2,
    scale,
    BQ=4,
    BN=64,
    stages=1,
    decode=False,
    bounded_decode=False,
    key_lower=0,
    HAS_DOC: int = 0,
):
    N = T.dynamic("sequence_length") if N is None else N
    W2 = N if W2 == 0 else W2
    M = BQ * S
    N1 = T.dynamic("short_length") if decode else N
    N2 = T.dynamic("long_length") if decode else N

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K1: T.Tensor([B, N1, HK, D], T.bfloat16),
        K2: T.Tensor([B, N2, HK, D], T.bfloat16),
        V1: T.Tensor([B, N1, HK, D], T.bfloat16),
        V2: T.Tensor([B, N2, HK, D], T.bfloat16),
        OUT: T.Tensor([B, N, HQ, D], T.float32),
        LSE: T.Tensor([B, N, HQ], T.float32),
        LENGTHS: T.Tensor([3], T.int32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
    ):
        with T.Kernel(T.ceildiv(N, BQ), HQ, B, threads=128) as (bx, h, b):
            a = T.alloc_shared([M, D], T.bfloat16)
            vlo = T.alloc_fragment([M, D], T.float32)
            kv = T.alloc_shared([BN, D], T.bfloat16)
            vv = T.alloc_shared([BN, D], T.bfloat16)
            score = T.alloc_fragment([M, BN], T.float32)
            prob = T.alloc_fragment([M, BN], T.bfloat16)
            acc = T.alloc_fragment([M, D], T.float32)
            rowmax = T.alloc_fragment([M], T.float32)
            rowmax2 = T.reshape(rowmax, [BQ, S])
            rowz = T.alloc_fragment([M], T.float32)
            rowz2 = T.reshape(rowz, [BQ, S])
            mx = T.alloc_fragment([BQ], T.float32)
            old = T.alloc_fragment([BQ], T.float32)
            current_max = T.alloc_fragment([BQ], T.float32)
            z = T.alloc_fragment([BQ], T.float32)
            zz = T.alloc_fragment([BQ], T.float32)
            output = T.alloc_fragment([BQ, D], T.float32)
            result = T.reshape(vlo, [BQ, S, D])
            for r, d in T.Parallel(M, D):
                i = bx * BQ + r // S
                j = N1 - 1 - r % S if decode else i - r % S
                if S == 1:
                    a[r, d] = T.if_then_else(i < N, Q[b, i, h, d], 0)
                    vlo[r, d] = 1
                else:
                    short_ok = (
                        i < N
                        and j >= 0
                        and r % S < W1
                        and (r % S < LENGTHS[1] if bounded_decode else True)
                    )
                    if HAS_DOC and not decode:
                        short_ok = short_ok and (
                            DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(j, 0)]
                        )
                    a[r, d] = T.if_then_else(
                        short_ok,
                        Q[b, i, h, d].astype(T.float32)
                        * K1[b, j, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )
                    vlo[r, d] = T.if_then_else(short_ok, V1[b, j, h // (HQ // HK), d], 0)
            T.clear(acc)
            T.clear(z)
            T.fill(mx, -T.infinity(T.float32))
            start = (LENGTHS[2] if bounded_decode else 0) if decode else T.max(0, bx * BQ - W2 + 1)
            end = (start + LENGTHS[0] if bounded_decode else N2) if decode else T.min(N, (bx + 1) * BQ)
            for tile in T.Pipelined(T.ceildiv(end - start, BN), num_stages=stages):
                T.copy(K2[b, start + tile * BN : start + (tile + 1) * BN, h // (HQ // HK), :], kv)
                T.copy(V2[b, start + tile * BN : start + (tile + 1) * BN, h // (HQ // HK), :], vv)
                T.clear(score)
                T.gemm(a, kv, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for r, k in T.Parallel(M, BN):
                    i = bx * BQ + r // S
                    key = start + tile * BN + k
                    cond = (
                        i < N
                        and (N1 - 1 - r % S >= 0 if decode else i - r % S >= 0)
                        and r % S < W1
                        and (r % S < LENGTHS[1] if bounded_decode else True)
                        and (key >= key_lower and key < end if decode else key <= i and key > i - W2)
                    )
                    if HAS_DOC and not decode:
                        cond = (
                            cond
                            and (DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.min(T.max(key, 0), N - 1)])
                            and (DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(i - r % S, 0)])
                        )
                    score[r, k] = T.if_then_else(
                        cond,
                        score[r, k] * scale * 1.4426950408889634,
                        -T.infinity(T.float32),
                    )
                T.reduce_max(score, rowmax, dim=1)
                T.reduce_max(rowmax2, current_max, dim=1)
                T.copy(mx, old)
                for i in T.Parallel(BQ):
                    mx[i] = T.if_then_else(bx * BQ + i < N, T.max(mx[i], current_max[i]), 0)
                for r, k in T.Parallel(M, BN):
                    if HAS_DOC:
                        score[r, k] = T.if_then_else(
                            mx[r // S] > -1e30, T.exp2(score[r, k] - mx[r // S]), 0.0
                        )
                    else:
                        score[r, k] = T.exp2(score[r, k] - mx[r // S])
                T.reduce_sum(score, rowz, dim=1)
                T.reduce_sum(rowz2, zz, dim=1)
                for i in T.Parallel(BQ):
                    if HAS_DOC:
                        z[i] = z[i] * T.if_then_else(old[i] > -1e30, T.exp2(old[i] - mx[i]), 0.0) + zz[i]
                    else:
                        z[i] = z[i] * T.exp2(old[i] - mx[i]) + zz[i]
                for r, d in T.Parallel(M, D):
                    if HAS_DOC:
                        acc[r, d] *= T.if_then_else(
                            old[r // S] > -1e30, T.exp2(old[r // S] - mx[r // S]), 0.0
                        )
                    else:
                        acc[r, d] *= T.exp2(old[r // S] - mx[r // S])
                T.copy(score, prob)
                T.gemm(prob, vv, acc, policy=T.GemmWarpPolicy.FullRow)
            for r, d in T.Parallel(M, D):
                vlo[r, d] *= acc[r, d]
            T.reduce_sum(result, output, dim=1)
            for i, d in T.Parallel(BQ, D):
                if bx * BQ + i < N:
                    OUT[b, bx * BQ + i, h, d] = output[i, d] / z[i]
            for i in T.Parallel(BQ):
                if bx * BQ + i < N:
                    LSE[b, bx * BQ + i, h] = T.log2(z[i]) + mx[i]

    return main


@tilelang.jit(pass_configs=_JOINT_PASS_CFG)
def _backward_kernel(
    B,
    N,
    HQ,
    HK,
    D,
    S,
    W1,
    W2,
    scale,
    BQ=4,
    BN=32,
    stages=1,
    shared_gradient_dtype="float32",
    HAS_DOC: int = 0,
):
    N = T.dynamic("sequence_length") if N is None else N
    W2 = N if W2 == 0 else W2
    M = BQ * S

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K1: T.Tensor([B, N, HK, D], T.bfloat16),
        K2: T.Tensor([B, N, HK, D], T.bfloat16),
        V1: T.Tensor([B, N, HK, D], T.bfloat16),
        V2: T.Tensor([B, N, HK, D], T.bfloat16),
        OUT: T.Tensor([B, N, HQ, D], T.float32),
        LSE: T.Tensor([B, N, HQ], T.float32),
        DO: T.Tensor([B, N, HQ, D], T.float32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        DQ: T.Tensor([B, N, HQ, D], T.float32),
        DK1: T.Tensor([B, N, HK, D], shared_gradient_dtype),
        DK2: T.Tensor([B, N, HK, D], shared_gradient_dtype),
        DV1: T.Tensor([B, N, HK, D], shared_gradient_dtype),
        DV2: T.Tensor([B, N, HK, D], shared_gradient_dtype),
    ):
        with T.Kernel(T.ceildiv(N, BQ), HQ, B, threads=128) as (bx, h, b):
            a = T.alloc_shared([M, D], T.bfloat16)
            dov = T.alloc_shared([M, D], T.bfloat16)
            tmp = T.alloc_fragment([M, D], T.float32)
            delta = T.alloc_fragment([M], T.float32)
            lse = T.alloc_fragment([M], T.float32)
            kv = T.alloc_shared([BN, D], T.bfloat16)
            vv = T.alloc_shared([BN, D], T.bfloat16)
            p = T.alloc_fragment([M, BN], T.float32)
            dp = T.alloc_fragment([M, BN], T.float32)
            pc = T.alloc_shared([M, BN], T.bfloat16)
            ds = T.alloc_shared([M, BN], T.bfloat16)
            da = T.alloc_fragment([M, D], T.float32)
            if S != 1:
                dv1 = T.alloc_fragment([M, D], T.float32)
            dk2 = T.alloc_fragment([BN, D], T.float32)
            dv2 = T.alloc_fragment([BN, D], T.float32)
            part = T.reshape(tmp, [BQ, S, D])
            dq = T.alloc_fragment([BQ, D], T.float32)
            for r, d in T.Parallel(M, D):
                i = bx * BQ + r // S
                j = i - r % S
                tmp[r, d] = T.if_then_else(i < N, DO[b, i, h, d] * OUT[b, i, h, d], 0)
                if S == 1:
                    a[r, d] = T.if_then_else(i < N, Q[b, i, h, d], 0)
                    dov[r, d] = T.if_then_else(i < N, DO[b, i, h, d], 0)
                else:
                    short_ok = i < N and j >= 0 and r % S < W1
                    if HAS_DOC:
                        short_ok = short_ok and (
                            DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(j, 0)]
                        )
                    a[r, d] = T.if_then_else(
                        short_ok,
                        Q[b, i, h, d].astype(T.float32)
                        * K1[b, j, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )
                    dov[r, d] = T.if_then_else(
                        short_ok,
                        DO[b, i, h, d] * V1[b, j, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )
            T.reduce_sum(tmp, delta, dim=1)
            for r in T.Parallel(M):
                lse[r] = T.if_then_else(bx * BQ + r // S < N, LSE[b, bx * BQ + r // S, h], 0)
            T.clear(da)
            if S != 1:
                T.clear(dv1)
            start = T.max(0, bx * BQ - W2 + 1)
            end = T.min(N, (bx + 1) * BQ)
            for tile in T.Pipelined(T.ceildiv(end - start, BN), num_stages=stages):
                T.copy(K2[b, start + tile * BN : start + (tile + 1) * BN, h // (HQ // HK), :], kv)
                T.copy(V2[b, start + tile * BN : start + (tile + 1) * BN, h // (HQ // HK), :], vv)
                T.clear(p)
                T.clear(dp)
                T.gemm(a, kv, p, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(dov, vv, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for r, k in T.Parallel(M, BN):
                    i = bx * BQ + r // S
                    key = start + tile * BN + k
                    cond = i < N and i - r % S >= 0 and r % S < W1 and key <= i and key > i - W2
                    if HAS_DOC:
                        cond = (
                            cond
                            and (DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.min(T.max(key, 0), N - 1)])
                            and (DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(i - r % S, 0)])
                        )
                    p[r, k] = T.if_then_else(
                        cond,
                        T.exp2(p[r, k] * scale * 1.4426950408889634 - lse[r]),
                        0,
                    )
                    pc[r, k] = p[r, k]
                    if HAS_DOC:
                        ds_zero = (
                            (i == 0)
                            or ((W1 == 1) and (W2 == 1))
                            or (DOC_ID[b, T.min(i, N - 1)] != DOC_ID[b, T.max(i - 1, 0)])
                        )
                    else:
                        ds_zero = i == 0 or (W1 == 1 and W2 == 1)
                    ds[r, k] = T.if_then_else(ds_zero, 0, p[r, k] * (dp[r, k] - delta[r]) * scale)
                T.gemm(ds, kv, da, policy=T.GemmWarpPolicy.FullRow)
                if S != 1:
                    T.gemm(pc, vv, dv1, policy=T.GemmWarpPolicy.FullRow)
                T.clear(dk2)
                T.clear(dv2)
                T.gemm(ds, a, dk2, transpose_A=True)
                T.gemm(pc, dov, dv2, transpose_A=True)
                for k, d in T.Parallel(BN, D):
                    key = start + tile * BN + k
                    if key < end:
                        T.atomic_add(DK2[b, key, h // (HQ // HK), d], dk2[k, d])
                        T.atomic_add(DV2[b, key, h // (HQ // HK), d], dv2[k, d])
            for r, d in T.Parallel(M, D):
                i = bx * BQ + r // S
                j = i - r % S
                if S == 1:
                    tmp[r, d] = da[r, d]
                else:
                    short_ok = i < N and j >= 0 and r % S < W1
                    if HAS_DOC:
                        short_ok = short_ok and (
                            DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(j, 0)]
                        )
                    tmp[r, d] = da[r, d] * T.if_then_else(
                        short_ok,
                        K1[b, j, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )
            T.reduce_sum(part, dq, dim=1)
            for i, d in T.Parallel(BQ, D):
                if bx * BQ + i < N:
                    DQ[b, bx * BQ + i, h, d] = dq[i, d]
            if S != 1:
                for r, d in T.Parallel(M, D):
                    i = bx * BQ + r // S
                    j = i - r % S
                    short_ok = i < N and j >= 0 and r % S < W1
                    if HAS_DOC:
                        short_ok = short_ok and (
                            DOC_ID[b, T.min(i, N - 1)] == DOC_ID[b, T.max(j, 0)]
                        )
                    if short_ok:
                        T.atomic_add(
                            DK1[b, j, h // (HQ // HK), d],
                            da[r, d] * Q[b, i, h, d].astype(T.float32),
                        )
                        T.atomic_add(DV1[b, j, h // (HQ // HK), d], dv1[r, d] * DO[b, i, h, d])

    return main


# --- Shared delta reduction & key-owned GQA backward ---


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _delta_kernel(B, N, HQ, D=128, in_dtype="float32", block=32):
    N = T.dynamic("sequence_length") if N is None else N

    @T.prim_func
    def main(
        OUT: T.Tensor([B, N, HQ, D], in_dtype),
        DO: T.Tensor([B, N, HQ, D], in_dtype),
        Delta: T.Tensor([B, HQ, N], T.float32),
    ):
        with T.Kernel(HQ, T.ceildiv(N, block), B, threads=128) as (h, bx, b):
            out = T.alloc_fragment([block, D], T.float32)
            do = T.alloc_fragment([block, D], T.float32)
            product = T.alloc_fragment([block, D], T.float32)
            delta = T.alloc_fragment([block], T.float32)
            T.copy(OUT[b, bx * block : (bx + 1) * block, h, :], out)
            T.copy(DO[b, bx * block : (bx + 1) * block, h, :], do)
            for i, d in T.Parallel(block, D):
                product[i, d] = out[i, d] * do[i, d]
            T.reduce_sum(product, delta, dim=1)
            T.copy(delta, Delta[b, h, bx * block : (bx + 1) * block])

    return main


def _fast_delta_bf16_kernel(B, N, HQ, D=128, block=64):
    return _delta_kernel(B, N, HQ, D=D, in_dtype="bfloat16", block=block)


def _dq_layout(dq):
    return T.Layout(
        dq.shape,
        lambda b, i, h, d: [b, i // 8, h, d // 8, d % 2, 4 * (i % 8) + (d % 8) // 2],
    )


@tilelang.jit(pass_configs=_FAST_MATH)
def _restore_dq(B, N, HQ, NP, D=128):
    N = T.dynamic("sequence_length") if N is None else N
    NP = T.dynamic("gradient_length") if NP is None else NP

    @T.prim_func
    def main(
        DQ: T.Tensor([B, NP, HQ, D], T.float32),
        OUT: T.Tensor([B, N, HQ, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, 64), HQ, B, threads=128) as (bx, h, b):
            T.annotate_layout({DQ: _dq_layout(DQ)})
            T.copy(DQ[b, bx * 64 : (bx + 1) * 64, h, :], OUT[b, bx * 64 : (bx + 1) * 64, h, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _key_owned_backward(B, N, HQ, HK, NP, NK, W, scale, D=128, BK=128, BQ=32, HAS_DOC: int = 0):
    runtime_length = N is None
    N = T.dynamic("sequence_length") if N is None else N
    NP = T.dynamic("gradient_length") if NP is None else NP
    NK = T.dynamic("key_gradient_length") if NK is None else NK
    W = N if W == 0 else W

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ], T.float32),
        Delta: T.Tensor([B, HQ, N], T.float32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        DQ: T.Tensor([B, NP, HQ, D], T.float32),
        DKH: T.Tensor([B, NK, HQ, D], T.float32),
        DVH: T.Tensor([B, NK, HQ, D], T.float32),
    ):
        with T.Kernel(HQ, T.ceildiv(N, BK), B, threads=256) as (h, bx, b):
            k = T.alloc_shared([BK, D], T.bfloat16)
            v = T.alloc_shared([BK, D], T.bfloat16)
            q = T.alloc_shared([BQ, D], T.bfloat16)
            do = T.alloc_shared([BQ, D], T.bfloat16)
            score = T.alloc_fragment([BK, BQ], T.float32)
            dp = T.alloc_fragment([BK, BQ], T.float32)
            prob = T.alloc_fragment([BK, BQ], T.bfloat16)
            ds = T.alloc_fragment([BK, BQ], T.bfloat16)
            ds_shared = T.alloc_shared([BK, BQ], T.bfloat16)
            lse = T.alloc_shared([BQ], T.float32)
            delta = T.alloc_shared([BQ], T.float32)
            dv = T.alloc_fragment([BK, D], T.float32)
            dk = T.alloc_fragment([BK, D], T.float32)
            dq = T.alloc_fragment([BQ, D], T.float32)
            T.annotate_layout({DQ: _dq_layout(DQ)})
            T.copy(K[b, bx * BK : (bx + 1) * BK, h // (HQ // HK), :], k)
            T.copy(V[b, bx * BK : (bx + 1) * BK, h // (HQ // HK), :], v)
            T.clear(dv)
            T.clear(dk)
            start = bx * BK // BQ
            end = T.min(T.ceildiv((bx + 1) * BK + W - 1, BQ), T.ceildiv(N, BQ))
            for tile in T.Pipelined(start, end, num_stages=2):
                T.copy(Q[b, tile * BQ : (tile + 1) * BQ, h, :], q)
                T.clear(score)
                T.gemm(k, q, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(LSE[b, tile * BQ : (tile + 1) * BQ, h], lse)
                for i, j in T.Parallel(BK, BQ):
                    ki = bx * BK + i
                    qj = tile * BQ + j
                    cond = (ki <= qj) and (ki > qj - W) and (qj < N) and (ki < N)
                    if HAS_DOC:
                        cond = cond and (
                            DOC_ID[b, T.min(ki, N - 1)] == DOC_ID[b, T.min(qj, N - 1)]
                        )
                    score[i, j] = T.if_then_else(
                        cond,
                        T.exp2(score[i, j] * scale * 1.4426950408889634 - lse[j]),
                        0,
                    )
                T.copy(DO[b, tile * BQ : (tile + 1) * BQ, h, :], do)
                T.clear(dp)
                T.gemm(v, do, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(score, prob)
                T.gemm(prob, do, dv, policy=T.GemmWarpPolicy.FullRow)
                if runtime_length:
                    for j in T.Parallel(BQ):
                        delta[j] = T.if_then_else(tile * BQ + j < N, Delta[b, h, tile * BQ + j], 0)
                else:
                    T.copy(Delta[b, h, tile * BQ : (tile + 1) * BQ], delta)
                for i, j in T.Parallel(BK, BQ):
                    qj = tile * BQ + j
                    if HAS_DOC:
                        ds_zero = (
                            (qj == 0)
                            or (W == 1)
                            or (DOC_ID[b, T.min(qj, N - 1)] != DOC_ID[b, T.max(qj - 1, 0)])
                        )
                    else:
                        ds_zero = (qj == 0) or (W == 1)
                    ds[i, j] = T.if_then_else(
                        ds_zero,
                        0,
                        score[i, j] * (dp[i, j] - delta[j]) * scale,
                    )
                T.gemm(ds, q, dk, policy=T.GemmWarpPolicy.FullRow)
                T.copy(ds, ds_shared)
                T.clear(dq)
                T.gemm(ds_shared, k, dq, transpose_A=True)
                for i, d in T.Parallel(BQ, D):
                    if tile * BQ + i < N:
                        T.atomic_add(DQ[b, tile * BQ + i, h, d], dq[i, d])
            # Disjoint per-query-head write eliminates global atomic contention across GQA heads.
            T.copy(dv, DVH[b, bx * BK : (bx + 1) * BK, h, :])
            T.copy(dk, DKH[b, bx * BK : (bx + 1) * BK, h, :])

    return main


class _GQAAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window, scale, forward, dynamic_length, doc_id=None):
        q, k, v = [x.contiguous() for x in (q, k, v)]
        b, n, h, d = q.shape
        hk = k.shape[2]
        out, lse = forward(q, k, v, scaling=scale, long_window=window, doc_id=doc_id)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.doc_id = doc_id
        ctx.cfg = (b, n, h, hk, d, (n + 7) // 8 * 8, window, scale)
        ctx.dynamic_length = dynamic_length
        return out

    @staticmethod
    def backward(ctx, gradient_output):
        q, k, v, out, lse = ctx.saved_tensors
        b, n, h, hk, d, padded_n, window, scale = ctx.cfg
        bk = 128
        bq = 64 if (not ctx.dynamic_length and n >= 64 and n % 64 == 0) else 32
        padded_k = ((n + bk - 1) // bk) * bk
        length = None if ctx.dynamic_length else n
        gradient_length = None if ctx.dynamic_length else padded_n
        key_length = None if ctx.dynamic_length else padded_k
        has_doc = int(ctx.doc_id is not None)
        doc_t = (
            ctx.doc_id.to(torch.int32).contiguous()
            if has_doc
            else _dummy_tensor(q.device, torch.int32, (1, 1))
        )
        do = gradient_output.float().contiguous()
        delta = _delta_kernel(b, length, h, D=d)(out, do)
        dq = torch.zeros((b, padded_n, h, d), device=q.device, dtype=torch.float32)
        dkh = torch.empty((b, padded_k, h, d), device=q.device, dtype=torch.float32)
        dvh = torch.empty((b, padded_k, h, d), device=q.device, dtype=torch.float32)
        w = 0 if ctx.dynamic_length and window >= n else window
        _key_owned_backward(
            b, length, h, hk, gradient_length, key_length, w, scale, D=d, BK=bk, BQ=bq, HAS_DOC=has_doc
        )(q, k, v, do.to(torch.bfloat16), lse, delta, doc_t, dq, dkh, dvh)
        dk = dkh[:, :n].view(b, n, hk, h // hk, d).sum(dim=3).to(k.dtype)
        dv = dvh[:, :n].view(b, n, hk, h // hk, d).sum(dim=3).to(v.dtype)
        restored_dq = torch.empty_like(q)
        _restore_dq(b, length, h, gradient_length, D=d)(dq, restored_dq)
        return restored_dq, dk, dv, None, None, None, None, None


def gqa_attention(q, k, v, *, scaling, long_window, forward, dynamic_length=False, doc_id=None):
    return _GQAAttention.apply(q, k, v, long_window, scaling, forward, dynamic_length, doc_id)


# --- Atomics-free-DK2/DV2 key-owned 2-simplicial backward ---


@tilelang.jit(pass_configs=_FAST_MATH)
def _simp_key_owned_backward(
    B, N, HQ, HK, NP, NK, W, scale, SW, D=128, BK=128, BQ=64, HAS_DOC: int = 0
):
    runtime_length = N is None
    N = T.dynamic("sequence_length") if N is None else N
    NP = T.dynamic("gradient_length") if NP is None else NP
    NK = T.dynamic("key_gradient_length") if NK is None else NK
    W = N if W == 0 else W

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ // SW], T.float32),
        Delta: T.Tensor([B, HQ // SW, N], T.float32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        DQ: T.Tensor([B, NP, HQ, D], T.float32),
        DR: T.Tensor([B, NP, HQ, D], T.float32),
        DKH: T.Tensor([B, NK, HQ, D], T.float32),
        DVH: T.Tensor([B, NK, HQ, D], T.float32),
    ):
        with T.Kernel(HQ, T.ceildiv(N, BK), B, threads=256) as (h, bx, b):
            k = T.alloc_shared([BK, D], T.bfloat16)
            v = T.alloc_shared([BK, D], T.bfloat16)
            q = T.alloc_shared([BQ, D], T.bfloat16)
            do = T.alloc_shared([BQ, D], T.bfloat16)
            score = T.alloc_fragment([BK, BQ], T.float32)
            dp = T.alloc_fragment([BK, BQ], T.float32)
            prob = T.alloc_fragment([BK, BQ], T.bfloat16)
            ds = T.alloc_fragment([BK, BQ], T.bfloat16)
            ds_shared = T.alloc_shared([BK, BQ], T.bfloat16)
            lse = T.alloc_shared([BQ], T.float32)
            delta = T.alloc_shared([BQ], T.float32)
            dv = T.alloc_fragment([BK, D], T.float32)
            dk = T.alloc_fragment([BK, D], T.float32)
            dq = T.alloc_fragment([BQ, D], T.float32)
            T.annotate_layout({DQ: _dq_layout(DQ), DR: _dq_layout(DR)})
            T.copy(K[b, bx * BK : (bx + 1) * BK, h // (HQ // HK), :], k)
            T.copy(V[b, bx * BK : (bx + 1) * BK, h // (HQ // HK), :], v)
            T.clear(dv)
            T.clear(dk)
            start = bx * BK // BQ
            end = T.min(T.ceildiv((bx + 1) * BK + W - 1, BQ), T.ceildiv(N, BQ))
            for tile in T.Pipelined(start, end, num_stages=2):
                T.copy(Q[b, tile * BQ : (tile + 1) * BQ, h, :], q)
                T.clear(score)
                T.gemm(k, q, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(LSE[b, tile * BQ : (tile + 1) * BQ, h // SW], lse)
                for i, j in T.Parallel(BK, BQ):
                    ki = bx * BK + i
                    qj = tile * BQ + j
                    cond = (ki <= qj) and (ki > qj - W) and (qj < N) and (ki < N) and (h % SW <= qj)
                    if HAS_DOC:
                        cond = (
                            cond
                            and (DOC_ID[b, T.min(ki, N - 1)] == DOC_ID[b, T.min(qj, N - 1)])
                            and (
                                DOC_ID[b, T.max(qj - h % SW, 0)] == DOC_ID[b, T.min(qj, N - 1)]
                            )
                        )
                    score[i, j] = T.if_then_else(
                        cond,
                        T.exp2(score[i, j] * scale * 1.4426950408889634 - lse[j]),
                        0,
                    )
                T.copy(DO[b, tile * BQ : (tile + 1) * BQ, h, :], do)
                T.clear(dp)
                T.gemm(v, do, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(score, prob)
                T.gemm(prob, do, dv, policy=T.GemmWarpPolicy.FullRow)
                T.copy(prob, ds_shared)
                T.clear(dq)
                T.gemm(ds_shared, v, dq, transpose_A=True)
                for i, d in T.Parallel(BQ, D):
                    if tile * BQ + i < N:
                        T.atomic_add(DR[b, tile * BQ + i, h, d], dq[i, d])
                if runtime_length:
                    for j in T.Parallel(BQ):
                        delta[j] = T.if_then_else(
                            tile * BQ + j < N, Delta[b, h // SW, tile * BQ + j], 0
                        )
                else:
                    T.copy(Delta[b, h // SW, tile * BQ : (tile + 1) * BQ], delta)
                for i, j in T.Parallel(BK, BQ):
                    qj = tile * BQ + j
                    if HAS_DOC:
                        ds_zero = (
                            (qj == 0)
                            or (W == 1)
                            or (DOC_ID[b, T.min(qj, N - 1)] != DOC_ID[b, T.max(qj - 1, 0)])
                        )
                    else:
                        ds_zero = (qj == 0) or (W == 1)
                    ds[i, j] = T.if_then_else(
                        ds_zero,
                        0,
                        score[i, j] * (dp[i, j] - delta[j]) * scale,
                    )
                T.gemm(ds, q, dk, policy=T.GemmWarpPolicy.FullRow)
                T.copy(ds, ds_shared)
                T.clear(dq)
                T.gemm(ds_shared, k, dq, transpose_A=True)
                for i, d in T.Parallel(BQ, D):
                    if tile * BQ + i < N:
                        T.atomic_add(DQ[b, tile * BQ + i, h, d], dq[i, d])
            T.copy(dv, DVH[b, bx * BK : (bx + 1) * BK, h, :])
            T.copy(dk, DKH[b, bx * BK : (bx + 1) * BK, h, :])

    return main


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _simp_backward_pack(B, N, HQ, HK, SW, D=128, BI=16, HAS_DOC: int = 0):
    SP = 1 << (SW - 1).bit_length()

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K1: T.Tensor([B, N, HK, D], T.bfloat16),
        V1: T.Tensor([B, N, HK, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.float32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        QV: T.Tensor([B, N, HQ * SW, D], T.bfloat16),
        DOV: T.Tensor([B, N, HQ * SW, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BI), HQ, B, threads=128) as (bx, h, b):
            for i, t, d in T.Parallel(BI, SP, D):
                row = bx * BI + i
                if row < N and t < SW:
                    ok = t <= row
                    if HAS_DOC:
                        ok = ok and (DOC_ID[b, row] == DOC_ID[b, T.max(row - t, 0)])
                    QV[b, row, h * SW + t, d] = T.if_then_else(
                        ok,
                        Q[b, row, h, d].astype(T.float32)
                        * K1[b, row - t, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )
                    DOV[b, row, h * SW + t, d] = T.if_then_else(
                        ok,
                        DO[b, row, h, d] * V1[b, row - t, h // (HQ // HK), d].astype(T.float32),
                        0,
                    )

    return main


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _simp_backward_query_gather(B, N, NP, HQ, HK, SW, D=128, BI=16, HAS_DOC: int = 0):
    @T.prim_func
    def main(
        DA: T.Tensor([B, NP, HQ * SW, D], T.float32),
        K1: T.Tensor([B, N, HK, D], T.bfloat16),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        DQ: T.Tensor([B, N, HQ, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BI), HQ, B, threads=128) as (bx, h, b):
            T.annotate_layout({DA: _dq_layout(DA)})
            dq = T.alloc_fragment([BI, D], T.float32)
            T.clear(dq)
            for t in T.serial(SW):
                for i, d in T.Parallel(BI, D):
                    row = bx * BI + i
                    ok = (row < N) and (t <= row)
                    if HAS_DOC:
                        ok = ok and (DOC_ID[b, T.min(row, N - 1)] == DOC_ID[b, T.max(row - t, 0)])
                    if ok:
                        dq[i, d] += DA[b, row, h * SW + t, d] * K1[
                            b, row - t, h // (HQ // HK), d
                        ].astype(T.float32)
            for i, d in T.Parallel(BI, D):
                if bx * BI + i < N:
                    DQ[b, bx * BI + i, h, d] = dq[i, d]

    return main


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _simp_backward_short_gather(B, N, NP, HQ, HK, SW, D=128, BI=16, HAS_DOC: int = 0):
    @T.prim_func
    def main(
        DA: T.Tensor([B, NP, HQ * SW, D], T.float32),
        R: T.Tensor([B, NP, HQ * SW, D], T.float32),
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.float32),
        DOC_ID: T.Tensor([B if HAS_DOC else 1, N if HAS_DOC else 1], T.int32),
        DK1: T.Tensor([B, N, HK, D], T.bfloat16),
        DV1: T.Tensor([B, N, HK, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BI), HK, B, threads=128) as (bx, hk, b):
            T.annotate_layout({DA: _dq_layout(DA), R: _dq_layout(R)})
            dk = T.alloc_fragment([BI, D], T.float32)
            dv = T.alloc_fragment([BI, D], T.float32)
            T.clear(dk)
            T.clear(dv)
            for g in T.serial(HQ // HK):
                for t in T.serial(SW):
                    for i, d in T.Parallel(BI, D):
                        pos = bx * BI + i
                        row = pos + t
                        h = hk * (HQ // HK) + g
                        ok = row < N
                        if HAS_DOC:
                            ok = ok and (
                                DOC_ID[b, T.min(row, N - 1)] == DOC_ID[b, T.min(pos, N - 1)]
                            )
                        if ok:
                            dk[i, d] += DA[b, row, h * SW + t, d] * Q[b, row, h, d].astype(
                                T.float32
                            )
                            dv[i, d] += R[b, row, h * SW + t, d] * DO[b, row, h, d]
            for i, d in T.Parallel(BI, D):
                if bx * BI + i < N:
                    DK1[b, bx * BI + i, hk, d] = dk[i, d]
                    DV1[b, bx * BI + i, hk, d] = dv[i, d]

    return main


class _KeyOwnedSimplicial(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k1, k2, v1, v2, short_window, long_window, scale, accumulation_dtype, doc_id=None
    ):
        xs = [x.contiguous() for x in (q, k1, k2, v1, v2)]
        b, n, h, d = q.shape
        hk = k1.shape[2]
        has_doc = int(doc_id is not None)
        doc_t = (
            doc_id.to(torch.int32).contiguous()
            if has_doc
            else _dummy_tensor(q.device, torch.int32, (1, 1))
        )
        slots, fwd_bq, fwd_bn, bwd_bq = _simplicial_tile_config(
            short_window, long_window if long_window else n, d, slots_fn=_train_short_slots
        )
        out, lse = _forward_kernel(
            b, n, h, hk, d, slots, short_window, long_window, scale, fwd_bq, BN=fwd_bn, HAS_DOC=has_doc
        )(*xs, _unused_lengths(q.device), doc_t)
        ctx.save_for_backward(*xs, out, lse, doc_t)
        ctx.cfg = (b, n, h, hk, d, short_window, long_window, scale, bwd_bq, has_doc)
        ctx.accumulation_dtype = accumulation_dtype
        return out

    @staticmethod
    def backward(ctx, gradient_output):
        q, k1, k2, v1, v2, out, lse, doc_t = ctx.saved_tensors
        b, n, h, hk, d, sw, window, scale, bwd_bq, has_doc = ctx.cfg
        bk = 128
        padded_n = (n + 7) // 8 * 8
        padded_k = ((n + bk - 1) // bk) * bk
        do = gradient_output.float().contiguous()
        qv, dov = _simp_backward_pack(b, n, h, hk, sw, D=d, HAS_DOC=has_doc)(q, k1, v1, do, doc_t)
        delta = _delta_kernel(b, n, h, D=d)(out, do)
        da = torch.zeros((b, padded_n, h * sw, d), device=q.device, dtype=torch.float32)
        r = torch.zeros_like(da)
        dkh = torch.empty((b, padded_k, h * sw, d), device=q.device, dtype=torch.float32)
        dvh = torch.empty((b, padded_k, h * sw, d), device=q.device, dtype=torch.float32)
        _simp_key_owned_backward(
            b, n, h * sw, hk, padded_n, padded_k, window, scale, sw, D=d, BK=bk, BQ=bwd_bq, HAS_DOC=has_doc
        )(qv, k2, v2, dov, lse, delta, doc_t, da, r, dkh, dvh)
        dk2 = dkh[:, :n].view(b, n, hk, (h * sw) // hk, d).sum(dim=3, dtype=ctx.accumulation_dtype)
        dv2 = dvh[:, :n].view(b, n, hk, (h * sw) // hk, d).sum(dim=3, dtype=ctx.accumulation_dtype)
        dq = _simp_backward_query_gather(b, n, padded_n, h, hk, sw, D=d, HAS_DOC=has_doc)(
            da, k1, doc_t
        )
        dk1, dv1 = _simp_backward_short_gather(b, n, padded_n, h, hk, sw, D=d, HAS_DOC=has_doc)(
            da, r, q, do, doc_t
        )
        return dq, dk1, dk2.to(k2.dtype), dv1, dv2.to(v2.dtype), None, None, None, None, None


class _JointAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k1, k2, v1, v2, s, w1, w2, scale, dynamic_length, shared_gradient_dtype, doc_id=None
    ):
        xs = [x.contiguous() for x in (q, k1, k2, v1, v2)]
        b, n, h, d = q.shape
        hk = k1.shape[2]
        has_doc = int(doc_id is not None)
        doc_t = (
            doc_id.to(torch.int32).contiguous()
            if has_doc
            else _dummy_tensor(q.device, torch.int32, (1, 1))
        )
        if s > 1:
            _, bq, bn, _ = _simplicial_tile_config(w1, w2 if w2 else n, d, slots_fn=_short_slots)
        else:
            bq, bn = 64, 64
        cfg = (b, None if dynamic_length else n, h, hk, d, s, w1, w2, scale, bq)
        out, lse = _forward_kernel(*cfg, BN=bn, HAS_DOC=has_doc)(*xs, _unused_lengths(q.device), doc_t)
        ctx.save_for_backward(*xs, out, lse, doc_t)
        ctx.cfg = (*cfg, has_doc)
        ctx.shared_gradient_dtype = shared_gradient_dtype
        return out

    @staticmethod
    def backward(ctx, gradient_output):
        q, k1, k2, v1, v2, out, lse, doc_t = ctx.saved_tensors
        *cfg, has_doc = ctx.cfg
        dq = torch.empty_like(q, dtype=torch.float32)
        dtype = ctx.shared_gradient_dtype
        if cfg[5] == 1:
            dk = torch.zeros_like(k2, dtype=dtype)
            dv = torch.zeros_like(v2, dtype=dtype)
            gs = [dk, dk, dv, dv]
        else:
            gs = [torch.zeros_like(x, dtype=dtype) for x in (k1, k2, v1, v2)]
        _backward_kernel(*cfg, shared_gradient_dtype=str(dtype).removeprefix("torch."), HAS_DOC=has_doc)(
            q, k1, k2, v1, v2, out, lse, gradient_output.float().contiguous(), doc_t, dq, *gs
        )
        if cfg[5] == 1:
            grads = [dq.to(q.dtype), None, gs[1].to(k2.dtype), None, gs[3].to(v2.dtype)]
        else:
            grads = [g.to(x.dtype) for g, x in zip([dq, *gs], [q, k1, k2, v1, v2], strict=True)]
        return *grads, None, None, None, None, None, None, None


# --- Fast BF16 Flash-GQA + tcgen05 Blackwell block-scaled + Relative Logits + Attention Sinks ---


def _use_tcgen05_gqa(q: torch.Tensor, n: int, d: int) -> int:
    return int(
        q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] == 10
        and d in (64, 128)
        and n >= 128
        and (n % 128) == 0
    )


def _compute_doc_tile_bounds(doc_id: torch.Tensor, bq: int = 64, bk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-tile causal doc lower/upper tile bounds on GPU with zero CPU sync."""
    cache_attr = getattr(doc_id, "_tile_bounds_cache", None)
    key = (int(getattr(doc_id, "_version", 0)), int(bq), int(bk))
    if isinstance(cache_attr, dict) and key in cache_attr:
        return cache_attr[key]
    doc_c = doc_id.contiguous()
    if doc_c.dtype != torch.int32:
        doc_c = doc_c.to(torch.int32)
    q_first = doc_c[:, ::bq].contiguous()
    k_last = doc_c[:, bk - 1 :: bk].contiguous()
    q_min_kt = torch.searchsorted(k_last, q_first, right=False).to(torch.int32)
    k_end_qt = torch.searchsorted(q_first, k_last, right=True).to(torch.int32)
    res = (q_min_kt, k_end_qt)
    try:
        if not isinstance(cache_attr, dict):
            cache_attr = {}
            doc_id._tile_bounds_cache = cache_attr
        cache_attr[key] = res
    except (AttributeError, RuntimeError):
        pass
    return res


def _pack_doc_id(doc_t: torch.Tensor) -> torch.Tensor:
    cache_attr = getattr(doc_t, "_packed_doc_cache", None)
    ver = int(getattr(doc_t, "_version", 0))
    if isinstance(cache_attr, tuple) and cache_attr[0] == ver:
        return cache_attr[1]
    starts = torch.ones_like(doc_t)
    starts[:, 1:] = (doc_t[:, 1:] != doc_t[:, :-1]).to(torch.int32)
    packed = ((doc_t << 1) | starts).contiguous()
    try:
        doc_t._packed_doc_cache = (ver, packed)
    except (AttributeError, RuntimeError):
        pass
    return packed


@tilelang.jit(out_idx=[9, 10], pass_configs=_FAST_MATH)
def _tl_flash_gqa_fwd_k(
    B,
    N,
    HQ,
    HK,
    D,
    W,
    R_EXT,
    scale,
    has_sink_rel: int,
    has_doc: int,
    BQ=64,
    BN=64,
    stages=2,
    threads=128,
    tcgen05: int = 0,
):
    W = min(N, N if W == 0 else W)
    LOG2E = 1.4426950408889634
    G = HQ // HK
    NT_Q = (N + BQ - 1) // BQ
    scale_log2e = scale * LOG2E
    h_r1 = 1 if has_sink_rel == 1 else 0
    h_r2 = 1 if has_sink_rel == 2 else 0
    tc5_r2 = 1 if (tcgen05 and h_r2) else 0
    use_rp_smem = 1 if (h_r2 and not tcgen05 and R_EXT <= 1024) else 0

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        REL: T.Tensor([B if h_r1 else 1, HQ if h_r1 else 1, N if h_r1 else 1, R_EXT if h_r1 else 1], T.bfloat16),
        QR: T.Tensor([B if h_r2 else 1, N if h_r2 else 1, HQ if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16),
        RPROJ: T.Tensor([R_EXT if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16),
        SINKS: T.Tensor([B if has_sink_rel else 1, N if has_sink_rel else 1, HQ if has_sink_rel else 1], T.float32),
        DOC_ID: T.Tensor([B if has_doc else 1, N if has_doc else 1], T.int32),
        Q_MIN_KT: T.Tensor([B if has_doc else 1, NT_Q if has_doc else 1], T.int32),
        OUT: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, BQ), HQ, B, threads=threads) as (bx, h, b):
            hk = h // G
            q_s = T.alloc_shared([BQ, D], T.bfloat16)
            k_s = T.alloc_shared([BN, D], T.bfloat16)
            v_s = T.alloc_shared([BN, D], T.bfloat16)
            qr_s = T.alloc_shared([BQ if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16)
            rp_s = T.alloc_shared([R_EXT if use_rp_smem else 1, 16 if use_rp_smem else 1], T.bfloat16)
            rp_chunk_s = T.alloc_shared([128 if tc5_r2 else 1, 16 if tc5_r2 else 1], T.bfloat16)
            rel_chunk_s = T.alloc_shared([BQ if tc5_r2 else 1, 128 if tc5_r2 else 1], T.bfloat16)
            doc_q_s = T.alloc_shared([BQ if has_doc else 1], T.int32)
            doc_k_s = T.alloc_shared([BN if has_doc else 1], T.int32)
            if tcgen05:
                p_s = T.alloc_shared([BQ, BN], T.bfloat16)
                if BN >= D:
                    s_tmem = T.alloc_tmem([BQ, BN], T.float32)
                    pv_tmem = T.alloc_tmem([BQ, D], T.float32)
                else:
                    pv_tmem = T.alloc_tmem([BQ, D], T.float32)
                    s_tmem = T.alloc_tmem([BQ, BN], T.float32)
                mb0 = T.alloc_barrier([1])
                mb1 = T.alloc_barrier([1])
                if tc5_r2:
                    rel_tmem = T.alloc_tmem([BQ, 128], T.float32)
                    mb_rel0 = T.alloc_barrier([1])
                    mb_rel1 = T.alloc_barrier([1])
                    rel_f = T.alloc_fragment([BQ, 128], T.float32)
                pv_f = T.alloc_fragment([BQ, D], T.float32)
            else:
                out_s = T.alloc_shared([BQ, D], T.bfloat16)
                acc_p = T.alloc_fragment([BQ, BN], T.bfloat16)
            acc_s = T.alloc_fragment([BQ, BN], T.float32)
            acc_o = T.alloc_fragment([BQ, D], T.float32)
            scores_max = T.alloc_fragment([BQ], T.float32)
            scores_max_prev = T.alloc_fragment([BQ], T.float32)
            scores_scale = T.alloc_fragment([BQ], T.float32)
            scores_sum = T.alloc_fragment([BQ], T.float32)
            logsum = T.alloc_fragment([BQ], T.float32)
            T.copy(Q[b, bx * BQ : (bx + 1) * BQ, h, :], q_s)
            if h_r2:
                T.copy(QR[b, bx * BQ : (bx + 1) * BQ, h, :], qr_s)
                if use_rp_smem:
                    T.copy(RPROJ[:, :], rp_s)
            if has_doc:
                T.copy(DOC_ID[b, bx * BQ : (bx + 1) * BQ], doc_q_s)
            T.fill(acc_o, 0)
            if has_sink_rel > 0:
                T.fill(logsum, 1.0)
                for i in T.Parallel(BQ):
                    scores_max[i] = SINKS[b, T.min(N - 1, bx * BQ + i), h] * LOG2E
            else:
                T.fill(logsum, 0)
                T.fill(scores_max, -1e10)
            start_win = T.max(0, (bx * BQ - W + 1) // BN)
            start = T.max(start_win, Q_MIN_KT[b, bx]) if has_doc else start_win
            end = T.min(T.ceildiv(N, BN), T.ceildiv((bx + 1) * BQ, BN))
            for kt in T.Pipelined(start, end, num_stages=stages):
                T.copy(K[b, kt * BN : (kt + 1) * BN, hk, :], k_s)
                T.copy(V[b, kt * BN : (kt + 1) * BN, hk, :], v_s)
                if has_doc:
                    T.copy(DOC_ID[b, kt * BN : (kt + 1) * BN], doc_k_s)
                if tcgen05:
                    T.gemm(q_s, k_s, s_tmem, transpose_B=True, clear_accum=True, mbar=mb0[0])
                    T.copy(s_tmem, acc_s)
                else:
                    T.clear(acc_s)
                    T.gemm(q_s, k_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                d_min = bx * BQ - (kt + 1) * BN + 1
                if tc5_r2:
                    for i, j in T.Parallel(BQ, BN):
                        acc_s[i, j] *= scale
                    for c_blk in T.unroll(2):
                        for u, r in T.Parallel(128, 16):
                            d_col = d_min + c_blk * 128 + u
                            if (d_col >= 0) and (d_col < R_EXT):
                                rp_chunk_s[u, r] = RPROJ[d_col, r]
                            else:
                                rp_chunk_s[u, r] = T.cast(0.0, "bfloat16")
                        if c_blk == 0:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel0[0])
                        else:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel1[0])
                        T.copy(rel_tmem, rel_f)
                        T.copy(rel_f, rel_chunk_s)
                        for i, j in T.Parallel(BQ, BN):
                            off = i - j + (BN - 1) - c_blk * 128
                            if (off >= 0) and (off < 128):
                                acc_s[i, j] += T.cast(rel_chunk_s[i, off], "float32")
                    for i, j in T.Parallel(BQ, BN):
                        qi = bx * BQ + i
                        kj = kt * BN + j
                        dist = qi - kj
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[i] >> 1) == (doc_k_s[j] >> 1))
                        acc_s[i, j] = T.if_then_else(cond, acc_s[i, j] * LOG2E, -1e30)
                else:
                    for i, j in T.Parallel(BQ, BN):
                        qi = bx * BQ + i
                        kj = kt * BN + j
                        dist = qi - kj
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[i] >> 1) == (doc_k_s[j] >> 1))
                        if h_r1:
                            acc_s[i, j] *= scale_log2e
                            if (d_min < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                acc_s[i, j] += (
                                    T.cast(
                                        REL[b, h, T.min(N - 1, qi), T.max(0, T.min(R_EXT - 1, dist))],
                                        "float32",
                                    )
                                    * LOG2E
                                )
                            val = acc_s[i, j]
                        elif h_r2:
                            acc_s[i, j] *= scale
                            if (d_min < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                d_cl = T.max(0, T.min(R_EXT - 1, dist))
                                for r in T.unroll(16):
                                    rp_v = rp_s[d_cl, r] if use_rp_smem else RPROJ[d_cl, r]
                                    acc_s[i, j] += T.cast(qr_s[i, r], "float32") * T.cast(rp_v, "float32")
                            val = acc_s[i, j] * LOG2E
                        else:
                            val = acc_s[i, j] * scale_log2e
                        acc_s[i, j] = T.if_then_else(cond, val, -1e30)
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(BQ):
                    scores_scale[i] = T.exp2(scores_max_prev[i] - scores_max[i])
                for i, j in T.Parallel(BQ, BN):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - scores_max[i])
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(BQ):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                if tcgen05:
                    T.copy(acc_s, p_s)
                    T.gemm(p_s, v_s, pv_tmem, clear_accum=True, mbar=mb1[0])
                    for i, d in T.Parallel(BQ, D):
                        acc_o[i, d] *= scores_scale[i]
                    T.copy(pv_tmem, pv_f)
                    for i, d in T.Parallel(BQ, D):
                        acc_o[i, d] += pv_f[i, d]
                else:
                    for i, d in T.Parallel(BQ, D):
                        acc_o[i, d] *= scores_scale[i]
                    T.copy(acc_s, acc_p)
                    T.gemm(acc_p, v_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(BQ, D):
                acc_o[i, d] /= logsum[i]
            if tcgen05:
                T.copy(acc_o, q_s)
                T.copy(q_s, OUT[b, bx * BQ : (bx + 1) * BQ, h, :])
            else:
                T.copy(acc_o, out_s)
                T.copy(out_s, OUT[b, bx * BQ : (bx + 1) * BQ, h, :])
            for i in T.Parallel(BQ):
                logsum[i] = scores_max[i] + T.log2(logsum[i])
            T.copy(logsum, LSE[b, bx * BQ : (bx + 1) * BQ, h])

    return main


@tilelang.jit(out_idx=[11, 12], pass_configs=_FAST_MATH)
def _tl_flash_gqa_bwd_dkdv_k(
    B,
    N,
    HQ,
    HK,
    D,
    W,
    R_EXT,
    scale,
    has_sink_rel: int,
    has_doc: int,
    BK=64,
    BQ=64,
    stages=2,
    threads=128,
    tcgen05: int = 0,
):
    W = min(N, N if W == 0 else W)
    LOG2E = 1.4426950408889634
    G = HQ // HK
    NT_K = (N + BK - 1) // BK
    scale_log2e = scale * LOG2E
    h_r1 = 1 if has_sink_rel == 1 else 0
    h_r2 = 1 if has_sink_rel == 2 else 0
    tc5_r2 = 1 if (tcgen05 and h_r2) else 0
    use_rp_smem = 1 if (h_r2 and not tcgen05 and R_EXT <= 1024) else 0

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        REL: T.Tensor([B if h_r1 else 1, HQ if h_r1 else 1, N if h_r1 else 1, R_EXT if h_r1 else 1], T.bfloat16),
        QR: T.Tensor([B if h_r2 else 1, N if h_r2 else 1, HQ if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16),
        RPROJ: T.Tensor([R_EXT if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ], T.float32),
        Delta: T.Tensor([B, HQ, N], T.float32),
        DOC_ID: T.Tensor([B if has_doc else 1, N if has_doc else 1], T.int32),
        K_END_QT: T.Tensor([B if has_doc else 1, NT_K if has_doc else 1], T.int32),
        DK: T.Tensor([B, N, HK, D], T.bfloat16),
        DV: T.Tensor([B, N, HK, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BK), HK, B, threads=threads) as (bx, hk, b):
            k_s = T.alloc_shared([BK, D], T.bfloat16)
            v_s = T.alloc_shared([BK, D], T.bfloat16)
            q_s = T.alloc_shared([BQ, D], T.bfloat16)
            do_s = T.alloc_shared([BQ, D], T.bfloat16)
            qr_s = T.alloc_shared([BQ if h_r2 else 1, 16 if h_r2 else 1], T.bfloat16)
            rp_s = T.alloc_shared([R_EXT if use_rp_smem else 1, 16 if use_rp_smem else 1], T.bfloat16)
            rp_chunk_s = T.alloc_shared([128 if tc5_r2 else 1, 16 if tc5_r2 else 1], T.bfloat16)
            rel_chunk_s = T.alloc_shared([BQ if tc5_r2 else 1, 128 if tc5_r2 else 1], T.bfloat16)
            rel_tile_s = T.alloc_shared([BQ if h_r1 else 1, (BK + 2) if h_r1 else 1], T.bfloat16)
            lse_s = T.alloc_shared([BQ], T.float32)
            delta_s = T.alloc_shared([BQ], T.float32)
            doc_k_s = T.alloc_shared([BK if has_doc else 1], T.int32)
            doc_q_s = T.alloc_shared([BQ if has_doc else 1], T.int32)
            if tcgen05:
                p_s = T.alloc_shared([BK, BQ], T.bfloat16)
                ds_s = T.alloc_shared([BK, BQ], T.bfloat16)
                dk_tmem = T.alloc_tmem([BK, D], T.float32)
                dv_tmem = T.alloc_tmem([BK, D], T.float32)
                s_tmem = T.alloc_tmem([BK, BQ], T.float32)
                dp_tmem = T.alloc_tmem([BK, BQ], T.float32)
                mb0 = T.alloc_barrier([1])
                mb1 = T.alloc_barrier([1])
                mb2 = T.alloc_barrier([1])
                mb3 = T.alloc_barrier([1])
                if tc5_r2:
                    rel_tmem = T.alloc_tmem([BQ, 128], T.float32)
                    mb_rel0 = T.alloc_barrier([1])
                    mb_rel1 = T.alloc_barrier([1])
                    rel_f = T.alloc_fragment([BQ, 128], T.float32)
            else:
                dk_s = T.alloc_shared([BK, D], T.bfloat16)
                dv_s = T.alloc_shared([BK, D], T.bfloat16)
                prob = T.alloc_fragment([BK, BQ], T.bfloat16)
                ds = T.alloc_fragment([BK, BQ], T.bfloat16)
            score = T.alloc_fragment([BK, BQ], T.float32)
            dp = T.alloc_fragment([BK, BQ], T.float32)
            dk = T.alloc_fragment([BK, D], T.float32)
            dv = T.alloc_fragment([BK, D], T.float32)
            T.copy(K[b, bx * BK : (bx + 1) * BK, hk, :], k_s)
            T.copy(V[b, bx * BK : (bx + 1) * BK, hk, :], v_s)
            if use_rp_smem:
                T.copy(RPROJ[:, :], rp_s)
            if has_doc:
                T.copy(DOC_ID[b, bx * BK : (bx + 1) * BK], doc_k_s)
            if not tcgen05:
                T.clear(dk)
                T.clear(dv)
            q_start = (bx * BK) // BQ
            q_end_win = T.min(T.ceildiv((bx + 1) * BK + W - 1, BQ), T.ceildiv(N, BQ))
            q_end = T.min(q_end_win, K_END_QT[b, bx]) if has_doc else q_end_win
            n_qt = T.max(0, q_end - q_start)
            for t in T.Pipelined(G * n_qt, num_stages=stages):
                g = t // n_qt
                qt = q_start + (t % n_qt)
                h = hk * G + g
                T.copy(Q[b, qt * BQ : (qt + 1) * BQ, h, :], q_s)
                T.copy(DO[b, qt * BQ : (qt + 1) * BQ, h, :], do_s)
                if h_r2:
                    T.copy(QR[b, qt * BQ : (qt + 1) * BQ, h, :], qr_s)
                T.copy(LSE[b, qt * BQ : (qt + 1) * BQ, h], lse_s)
                T.copy(Delta[b, h, qt * BQ : (qt + 1) * BQ], delta_s)
                if has_doc:
                    T.copy(DOC_ID[b, qt * BQ : (qt + 1) * BQ], doc_q_s)
                if tcgen05:
                    T.gemm(k_s, q_s, s_tmem, transpose_B=True, clear_accum=True, mbar=mb0[0])
                    T.gemm(v_s, do_s, dp_tmem, transpose_B=True, clear_accum=True, mbar=mb2[0])
                    T.copy(s_tmem, score)
                    T.copy(dp_tmem, dp)
                else:
                    T.clear(score)
                    T.gemm(k_s, q_s, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                d_min = qt * BQ - (bx + 1) * BK + 1
                if tc5_r2:
                    for i, j in T.Parallel(BK, BQ):
                        score[i, j] *= scale
                    for c_blk in T.unroll(2):
                        for u, r in T.Parallel(128, 16):
                            d_col = d_min + c_blk * 128 + u
                            if (d_col >= 0) and (d_col < R_EXT):
                                rp_chunk_s[u, r] = RPROJ[d_col, r]
                            else:
                                rp_chunk_s[u, r] = T.cast(0.0, "bfloat16")
                        if c_blk == 0:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel0[0])
                        else:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel1[0])
                        T.copy(rel_tmem, rel_f)
                        T.copy(rel_f, rel_chunk_s)
                        for i, j in T.Parallel(BK, BQ):
                            off = j - i + (BK - 1) - c_blk * 128
                            if (off >= 0) and (off < 128):
                                score[i, j] += T.cast(rel_chunk_s[j, off], "float32")
                    for i, j in T.Parallel(BK, BQ):
                        qi = qt * BQ + j
                        ki = bx * BK + i
                        dist = qi - ki
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[j] >> 1) == (doc_k_s[i] >> 1))
                        score[i, j] = T.if_then_else(cond, T.exp2(score[i, j] * LOG2E - lse_s[j]), 0.0)
                else:
                    if h_r1:
                        for j, i in T.Parallel(BQ, BK):
                            qi = qt * BQ + j
                            ki = bx * BK + i
                            dist = qi - ki
                            if (d_min < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                rel_tile_s[j, i] = REL[
                                    b, h, T.min(N - 1, qi), T.max(0, T.min(R_EXT - 1, dist))
                                ]
                            else:
                                rel_tile_s[j, i] = T.cast(0.0, "bfloat16")
                    for i, j in T.Parallel(BK, BQ):
                        qi = qt * BQ + j
                        ki = bx * BK + i
                        dist = qi - ki
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[j] >> 1) == (doc_k_s[i] >> 1))
                        if h_r1:
                            score[i, j] = (
                                score[i, j] * scale_log2e
                                + T.cast(rel_tile_s[j, i], "float32") * LOG2E
                            )
                            sc = score[i, j] - lse_s[j]
                        elif h_r2:
                            score[i, j] *= scale
                            if (d_min < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                d_cl = T.max(0, T.min(R_EXT - 1, dist))
                                for r in T.unroll(16):
                                    rp_v = rp_s[d_cl, r] if use_rp_smem else RPROJ[d_cl, r]
                                    score[i, j] += T.cast(qr_s[j, r], "float32") * T.cast(rp_v, "float32")
                            sc = score[i, j] * LOG2E - lse_s[j]
                        else:
                            sc = score[i, j] * scale_log2e - lse_s[j]
                        score[i, j] = T.if_then_else(cond, T.exp2(sc), 0.0)
                if tcgen05:
                    T.copy(score, p_s)
                    T.gemm(p_s, do_s, dv_tmem, clear_accum=(t == 0), mbar=mb1[0])
                    for i, j in T.Parallel(BK, BQ):
                        if has_sink_rel > 0:
                            ds_s[i, j] = T.cast(
                                score[i, j] * (dp[i, j] - delta_s[j]) * scale, "bfloat16"
                            )
                        else:
                            qi = qt * BQ + j
                            ds_zero = (
                                (((doc_q_s[j] & 1) != 0) or (W == 1))
                                if has_doc
                                else ((qi == 0) or (W == 1))
                            )
                            ds_s[i, j] = T.cast(
                                T.if_then_else(
                                    ds_zero, 0.0, score[i, j] * (dp[i, j] - delta_s[j]) * scale
                                ),
                                "bfloat16",
                            )
                    T.gemm(ds_s, q_s, dk_tmem, clear_accum=(t == 0), mbar=mb3[0])
                else:
                    T.copy(score, prob)
                    T.gemm(prob, do_s, dv, policy=T.GemmWarpPolicy.FullRow)
                    T.clear(dp)
                    T.gemm(v_s, do_s, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i, j in T.Parallel(BK, BQ):
                        if has_sink_rel > 0:
                            ds[i, j] = score[i, j] * (dp[i, j] - delta_s[j]) * scale
                        else:
                            qi = qt * BQ + j
                            ds_zero = (
                                (((doc_q_s[j] & 1) != 0) or (W == 1))
                                if has_doc
                                else ((qi == 0) or (W == 1))
                            )
                            ds[i, j] = T.if_then_else(
                                ds_zero, 0.0, score[i, j] * (dp[i, j] - delta_s[j]) * scale
                            )
                    T.gemm(ds, q_s, dk, policy=T.GemmWarpPolicy.FullRow)
            if tcgen05:
                if n_qt > 0:
                    T.copy(dk_tmem, dk)
                    T.copy(dv_tmem, dv)
                else:
                    T.fill(dk, 0)
                    T.fill(dv, 0)
                T.copy(dk, k_s)
                T.copy(dv, v_s)
                T.copy(k_s, DK[b, bx * BK : (bx + 1) * BK, hk, :])
                T.copy(v_s, DV[b, bx * BK : (bx + 1) * BK, hk, :])
            else:
                T.copy(dk, dk_s)
                T.copy(dv, dv_s)
                T.copy(dk_s, DK[b, bx * BK : (bx + 1) * BK, hk, :])
                T.copy(dv_s, DV[b, bx * BK : (bx + 1) * BK, hk, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_flash_gqa_bwd_dq_k(
    B,
    N,
    HQ,
    HK,
    D,
    W,
    R_EXT,
    scale,
    has_sink_rel: int,
    has_doc: int,
    BQ=64,
    BK=64,
    stages=2,
    threads=128,
    tcgen05: int = 0,
    dense_rel_grad: int = 0,
):
    W = min(N, N if W == 0 else W)
    LOG2E = 1.4426950408889634
    G = HQ // HK
    NT_Q = (N + BQ - 1) // BQ
    scale_log2e = scale * LOG2E
    read_rel = 1 if has_sink_rel in (1, 3) else 0
    read_fact = 1 if has_sink_rel == 2 else 0
    write_drel = int(has_sink_rel == 1 or (has_sink_rel == 2 and dense_rel_grad))
    fused_dqr = int(has_sink_rel == 3 or (has_sink_rel == 2 and not dense_rel_grad))
    need_qr = int(read_fact or fused_dqr)
    tc5_r2 = 1 if (tcgen05 and read_fact) else 0
    tc5_dqr = 1 if (tc5_r2 and fused_dqr) else 0
    use_rp_smem = 1 if (read_fact and not tcgen05 and R_EXT <= 512) else 0

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        REL: T.Tensor([B if read_rel else 1, HQ if read_rel else 1, N if read_rel else 1, R_EXT if read_rel else 1], T.bfloat16),
        QR: T.Tensor([B if need_qr else 1, N if need_qr else 1, HQ if need_qr else 1, 16 if need_qr else 1], T.bfloat16),
        RPROJ: T.Tensor([R_EXT if need_qr else 1, 16 if need_qr else 1], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ], T.float32),
        Delta: T.Tensor([B, HQ, N], T.float32),
        DOC_ID: T.Tensor([B if has_doc else 1, N if has_doc else 1], T.int32),
        Q_MIN_KT: T.Tensor([B if has_doc else 1, NT_Q if has_doc else 1], T.int32),
        DQ: T.Tensor([B, N, HQ, D], T.bfloat16),
        DREL: T.Tensor([B if write_drel else 1, HQ if write_drel else 1, N if write_drel else 1, R_EXT if write_drel else 1], T.bfloat16),
        DQR: T.Tensor([B if fused_dqr else 1, N if fused_dqr else 1, HQ if fused_dqr else 1, 16 if fused_dqr else 1], T.bfloat16),
        DRPROJ: T.Tensor([(B * HQ) if fused_dqr else 1, R_EXT if fused_dqr else 1, 16 if fused_dqr else 1], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, BQ), HQ, B, threads=threads) as (by, h, b):
            hk = h // G
            q_s = T.alloc_shared([BQ, D], T.bfloat16)
            do_s = T.alloc_shared([BQ, D], T.bfloat16)
            k_s = T.alloc_shared([BK, D], T.bfloat16)
            v_s = T.alloc_shared([BK, D], T.bfloat16)
            qr_s = T.alloc_shared([BQ if need_qr else 1, 16 if need_qr else 1], T.bfloat16)
            rp_s = T.alloc_shared([R_EXT if use_rp_smem else 1, 16 if use_rp_smem else 1], T.bfloat16)
            rp_chunk_s = T.alloc_shared([128 if tc5_r2 else 1, 16 if tc5_r2 else 1], T.bfloat16)
            band_s = T.alloc_shared([BQ if tc5_dqr else 1, 128 if tc5_dqr else 1], T.bfloat16)
            dqr_f = T.alloc_fragment([BQ if fused_dqr else 1, 16 if fused_dqr else 1], T.float32)
            drp_f = T.alloc_fragment([(BQ + BK) if (fused_dqr and not tc5_dqr) else 1, 16 if (fused_dqr and not tc5_dqr) else 1], T.float32)
            lse_s = T.alloc_shared([BQ], T.float32)
            delta_s = T.alloc_shared([BQ], T.float32)
            rel_s = T.alloc_shared([BQ if (has_sink_rel and not tc5_dqr) else 1, (128 if (tc5_r2 and not tc5_dqr) else BK) if (has_sink_rel and not tc5_dqr) else 1], T.bfloat16)
            doc_q_s = T.alloc_shared([BQ if has_doc else 1], T.int32)
            doc_k_s = T.alloc_shared([BK if has_doc else 1], T.int32)
            if tcgen05:
                ds_s = T.alloc_shared([BQ, BK], T.bfloat16)
                dq_tmem = T.alloc_tmem([BQ, D], T.float32)
                s_tmem = T.alloc_tmem([BQ, BK], T.float32)
                dp_tmem = T.alloc_tmem([BQ, BK], T.float32)
                mb0 = T.alloc_barrier([1])
                mb1 = T.alloc_barrier([1])
                mb2 = T.alloc_barrier([1])
                if tc5_r2:
                    rel_tmem = T.alloc_tmem([BQ, 128], T.float32)
                    mb_rel0 = T.alloc_barrier([1])
                    mb_rel1 = T.alloc_barrier([1])
                    rel_f = T.alloc_fragment([BQ, 128], T.float32)
                if tc5_dqr:
                    dqr_tmem = T.alloc_tmem([BQ, 16], T.float32)
                    drp_tmem = T.alloc_tmem([128, 16], T.float32)
                    mb_dqr0 = T.alloc_barrier([1])
                    mb_dqr1 = T.alloc_barrier([1])
                    mb_drp0 = T.alloc_barrier([1])
                    mb_drp1 = T.alloc_barrier([1])
                    drp_tmp = T.alloc_fragment([128, 16], T.float32)
            else:
                dq_s = T.alloc_shared([BQ, D], T.bfloat16)
                ds = T.alloc_fragment([BQ, BK], T.bfloat16)
            score = T.alloc_fragment([BQ, BK], T.float32)
            dp = T.alloc_fragment([BQ, BK], T.float32)
            dq = T.alloc_fragment([BQ, D], T.float32)
            T.copy(Q[b, by * BQ : (by + 1) * BQ, h, :], q_s)
            T.copy(DO[b, by * BQ : (by + 1) * BQ, h, :], do_s)
            if need_qr:
                T.copy(QR[b, by * BQ : (by + 1) * BQ, h, :], qr_s)
                if use_rp_smem:
                    T.copy(RPROJ[:, :], rp_s)
            if fused_dqr:
                T.fill(dqr_f, 0.0)
            T.copy(LSE[b, by * BQ : (by + 1) * BQ, h], lse_s)
            T.copy(Delta[b, h, by * BQ : (by + 1) * BQ], delta_s)
            if has_doc:
                T.copy(DOC_ID[b, by * BQ : (by + 1) * BQ], doc_q_s)
            if not tcgen05:
                T.clear(dq)
            k_start_win = T.max(0, (by * BQ - W + 1) // BK)
            k_start = T.max(k_start_win, Q_MIN_KT[b, by]) if has_doc else k_start_win
            k_end = T.min(T.ceildiv(N, BK), T.ceildiv((by + 1) * BQ, BK))
            for kt in T.Pipelined(k_start, k_end, num_stages=stages):
                T.copy(K[b, kt * BK : (kt + 1) * BK, hk, :], k_s)
                T.copy(V[b, kt * BK : (kt + 1) * BK, hk, :], v_s)
                if has_doc:
                    T.copy(DOC_ID[b, kt * BK : (kt + 1) * BK], doc_k_s)
                if tcgen05:
                    T.gemm(q_s, k_s, s_tmem, transpose_B=True, clear_accum=True, mbar=mb0[0])
                    T.gemm(do_s, v_s, dp_tmem, transpose_B=True, clear_accum=True, mbar=mb1[0])
                    T.copy(s_tmem, score)
                    T.copy(dp_tmem, dp)
                else:
                    T.clear(score)
                    T.gemm(q_s, k_s, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                d_base = by * BQ - (kt + 1) * BK + 1
                if tc5_r2:
                    for i, j in T.Parallel(BQ, BK):
                        score[i, j] *= scale
                    for c_blk in T.unroll(2):
                        for u, r in T.Parallel(128, 16):
                            d_col = d_base + c_blk * 128 + u
                            if (d_col >= 0) and (d_col < R_EXT):
                                rp_chunk_s[u, r] = RPROJ[d_col, r]
                            else:
                                rp_chunk_s[u, r] = T.cast(0.0, "bfloat16")
                        if c_blk == 0:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel0[0])
                        else:
                            T.gemm(qr_s, rp_chunk_s, rel_tmem, transpose_B=True, clear_accum=True, mbar=mb_rel1[0])
                        T.copy(rel_tmem, rel_f)
                        if tc5_dqr:
                            T.copy(rel_f, band_s)
                        else:
                            T.copy(rel_f, rel_s)
                        for i, j in T.Parallel(BQ, BK):
                            off = i - j + (BK - 1) - c_blk * 128
                            if (off >= 0) and (off < 128):
                                if tc5_dqr:
                                    score[i, j] += T.cast(band_s[i, off], "float32")
                                else:
                                    score[i, j] += T.cast(rel_s[i, off], "float32")
                    for i, j in T.Parallel(BQ, BK):
                        qi = by * BQ + i
                        kj = kt * BK + j
                        dist = qi - kj
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[i] >> 1) == (doc_k_s[j] >> 1))
                        score[i, j] = T.if_then_else(cond, T.exp2(score[i, j] * LOG2E - lse_s[i]), 0.0)
                else:
                    for i, j in T.Parallel(BQ, BK):
                        qi = by * BQ + i
                        kj = kt * BK + j
                        dist = qi - kj
                        cond = (dist >= 0) and (dist < W) and (qi < N)
                        if has_doc:
                            cond = cond and ((doc_q_s[i] >> 1) == (doc_k_s[j] >> 1))
                        if read_rel:
                            score[i, j] *= scale_log2e
                            if (d_base < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                score[i, j] += (
                                    T.cast(
                                        REL[b, h, T.min(N - 1, qi), T.max(0, T.min(R_EXT - 1, dist))],
                                        "float32",
                                    )
                                    * LOG2E
                                )
                            sc = score[i, j] - lse_s[i]
                        elif read_fact:
                            score[i, j] *= scale
                            if (d_base < R_EXT) and (dist >= 0) and (dist < R_EXT) and (qi < N):
                                d_cl = T.max(0, T.min(R_EXT - 1, dist))
                                for r in T.unroll(16):
                                    rp_v = rp_s[d_cl, r] if use_rp_smem else RPROJ[d_cl, r]
                                    score[i, j] += T.cast(qr_s[i, r], "float32") * T.cast(rp_v, "float32")
                            sc = score[i, j] * LOG2E - lse_s[i]
                        else:
                            sc = score[i, j] * scale_log2e - lse_s[i]
                        score[i, j] = T.if_then_else(cond, T.exp2(sc), 0.0)
                if not tcgen05:
                    T.clear(dp)
                    T.gemm(do_s, v_s, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BQ, BK):
                    if has_sink_rel > 0:
                        qi = by * BQ + i
                        kj = kt * BK + j
                        dist = qi - kj
                        dl_val = score[i, j] * (dp[i, j] - delta_s[i])
                        ds_val = dl_val * scale
                        if tcgen05:
                            ds_s[i, j] = T.cast(ds_val, "bfloat16")
                        else:
                            ds[i, j] = ds_val
                        if write_drel:
                            rel_s[i, BK - 1 - j] = T.cast(dl_val, "bfloat16")
                        elif tc5_dqr:
                            score[i, j] = T.if_then_else(
                                (dist >= 0) and (dist < R_EXT) and (dist < W) and (qi < N),
                                dl_val,
                                0.0,
                            )
                        else:
                            rel_s[i, j] = T.cast(
                                T.if_then_else(
                                    (dist >= 0) and (dist < R_EXT) and (dist < W) and (qi < N),
                                    dl_val,
                                    0.0,
                                ),
                                "bfloat16",
                            )
                    else:
                        qi = by * BQ + i
                        ds_zero = (
                            (((doc_q_s[i] & 1) != 0) or (W == 1))
                            if has_doc
                            else ((qi == 0) or (W == 1))
                        )
                        ds_val = T.if_then_else(
                            ds_zero, 0.0, score[i, j] * (dp[i, j] - delta_s[i]) * scale
                        )
                        if tcgen05:
                            ds_s[i, j] = T.cast(ds_val, "bfloat16")
                        else:
                            ds[i, j] = ds_val
                if write_drel:
                    for i, c in T.Parallel(BQ, BK):
                        qi = by * BQ + i
                        dist = d_base + i + c
                        if (d_base < R_EXT) and (dist >= 0) and (dist < R_EXT) and (dist < W) and (qi < N):
                            DREL[b, h, qi, dist] = rel_s[i, c]
                elif tc5_dqr:
                    for c_blk in T.unroll(2):
                        for u, r in T.Parallel(128, 16):
                            d_col = d_base + c_blk * 128 + u
                            if (d_col >= 0) and (d_col < R_EXT):
                                rp_chunk_s[u, r] = RPROJ[d_col, r]
                            else:
                                rp_chunk_s[u, r] = T.cast(0.0, "bfloat16")
                        for i, u in T.Parallel(BQ, 128):
                            band_s[i, u] = T.cast(0.0, "bfloat16")
                        for i, j in T.Parallel(BQ, BK):
                            u = i + (BK - 1) - j - c_blk * 128
                            if (u >= 0) and (u < 128):
                                band_s[i, u] = T.cast(score[i, j], "bfloat16")
                        if c_blk == 0:
                            T.gemm(band_s, rp_chunk_s, dqr_tmem, clear_accum=(kt == k_start), mbar=mb_dqr0[0])
                            T.gemm(band_s, qr_s, drp_tmem, transpose_A=True, clear_accum=True, mbar=mb_drp0[0])
                        else:
                            T.gemm(band_s, rp_chunk_s, dqr_tmem, clear_accum=False, mbar=mb_dqr1[0])
                            T.gemm(band_s, qr_s, drp_tmem, transpose_A=True, clear_accum=True, mbar=mb_drp1[0])
                        T.copy(drp_tmem, drp_tmp)
                        for u, r in T.Parallel(128, 16):
                            d_idx = d_base + c_blk * 128 + u
                            if (d_idx >= 0) and (d_idx < R_EXT) and (d_idx < W):
                                T.atomic_add(DRPROJ[b * HQ + h, d_idx, r], drp_tmp[u, r])
                elif fused_dqr:
                    for i, r in T.Parallel(BQ, 16):
                        if d_base < R_EXT:
                            for j in T.serial(BK):
                                d_ij = by * BQ + i - (kt * BK + j)
                                if (d_ij >= 0) and (d_ij < R_EXT):
                                    d_cl = T.max(0, T.min(R_EXT - 1, d_ij))
                                    rp_v = rp_s[d_cl, r] if use_rp_smem else RPROJ[d_cl, r]
                                    dqr_f[i, r] += T.cast(rel_s[i, j], "float32") * T.cast(rp_v, "float32")
                    T.fill(drp_f, 0.0)
                    for c, r in T.Parallel(BQ + BK, 16):
                        d_idx = d_base + c
                        if (d_base < R_EXT) and (d_idx >= 0) and (d_idx < R_EXT) and (d_idx < W):
                            i0 = T.max(0, c - BK + 1)
                            i1 = T.min(BQ, c + 1)
                            for ii in T.serial(i0, i1):
                                drp_f[c, r] += T.cast(rel_s[ii, ii + BK - 1 - c], "float32") * T.cast(
                                    qr_s[ii, r], "float32"
                                )
                            T.atomic_add(DRPROJ[b * HQ + h, d_idx, r], drp_f[c, r])
                if tcgen05:
                    T.gemm(ds_s, k_s, dq_tmem, clear_accum=(kt == k_start), mbar=mb2[0])
                else:
                    T.gemm(ds, k_s, dq, policy=T.GemmWarpPolicy.FullRow)
            if tcgen05:
                if k_end > k_start:
                    T.copy(dq_tmem, dq)
                else:
                    T.fill(dq, 0)
                T.copy(dq, q_s)
                T.copy(q_s, DQ[b, by * BQ : (by + 1) * BQ, h, :])
            else:
                T.copy(dq, dq_s)
                T.copy(dq_s, DQ[b, by * BQ : (by + 1) * BQ, h, :])
            if fused_dqr:
                if tc5_dqr and (k_end > k_start):
                    T.copy(dqr_tmem, dqr_f)
                T.copy(dqr_f, qr_s)
                T.copy(qr_s, DQR[b, by * BQ : (by + 1) * BQ, h, :])

    return main


def _use_dense_rel_bias(q: torch.Tensor, qr: torch.Tensor, rproj: torch.Tensor) -> bool:
    if _use_tcgen05_gqa(q, int(q.shape[1]), int(q.shape[-1])):
        return False
    r_ext = int(rproj.shape[1])
    total = int(q.shape[0]) * int(q.shape[1]) * int(q.shape[2]) * r_ext
    return (
        int(qr.shape[-1]) == 16
        and int(rproj.shape[0]) == 16
        and r_ext > 0
        and (r_ext % 16) == 0
        and r_ext <= 2048
        and total <= 1_073_741_824  # < INT32_MAX, <= 2 GiB transient BF16
    )


def _use_dense_rel_grad(q: torch.Tensor, qr: torch.Tensor, rproj: torch.Tensor, window: int) -> bool:
    r_ext = int(rproj.shape[1])
    return _use_dense_rel_bias(q, qr, rproj) and (int(window) == 0 or int(window) >= r_ext)


def _flash_gqa_fwd_impl(q, k, v, rel, sinks, doc_id, window: int, scale: float):
    b, n, h, d = q.shape
    hk = k.shape[2]
    is_fact = isinstance(rel, tuple)
    has_rel = 2 if is_fact else int(rel is not None)
    has_doc = int(doc_id is not None)
    r_ext = int(rel[1].shape[-1] if is_fact else rel.shape[-1]) if has_rel else 1
    d_bf = _dummy_tensor(q.device, torch.bfloat16, (1, 1, 1, 1))
    if is_fact and _use_dense_rel_bias(q, rel[0], rel[1]):
        qr_c = rel[0].contiguous()
        rp_bf = rel[1].to(torch.bfloat16).contiguous()
        rel_t = torch.mm(qr_c.transpose(1, 2).reshape(-1, 16), rp_bf).view(b, h, n, r_ext)
        kern_has_rel = 1
        qr_t = d_bf
        rp_t = _dummy_tensor(q.device, torch.bfloat16, (1, 1))
    else:
        kern_has_rel = has_rel
        rel_t = d_bf if has_rel != 1 else rel.contiguous()
        qr_t = rel[0].contiguous() if has_rel == 2 else d_bf
        rp_t = (
            rel[1].to(torch.bfloat16).t().contiguous()
            if has_rel == 2
            else _dummy_tensor(q.device, torch.bfloat16, (1, 1))
        )
    sink_t = (
        sinks.float().contiguous()
        if has_rel
        else _dummy_tensor(q.device, torch.float32, (1, 1, 1))
    )
    use_tc5 = _use_tcgen05_gqa(q, n, d)
    if use_tc5:
        bq = 128
        bn = 128 if (d == 64 and (int(window) == 0 or int(window) >= 128) and not has_rel) else 64
        thr = 256
    elif 0 < int(window) <= 128:
        bq, bn, thr = 64, 64, 128
    else:
        bq = 128 if (n % 128 == 0 and d in (64, 128)) else 64
        bn = 128 if (d == 64 and bq == 128) else 64
        thr = 256 if bq == 128 else 128
    if has_doc:
        doc_t = (
            doc_id
            if (doc_id.dtype == torch.int32 and doc_id.is_contiguous())
            else doc_id.to(torch.int32).contiguous()
        )
        q_min_kt, _ = _compute_doc_tile_bounds(doc_t, bq, bn)
        doc_p = _pack_doc_id(doc_t)
    else:
        doc_p = q_min_kt = _dummy_tensor(q.device, torch.int32, (1, 1))
    return _tl_flash_gqa_fwd_k(
        b, n, h, hk, d, int(window), r_ext, float(scale), kern_has_rel, has_doc,
        BQ=bq, BN=bn, threads=thr, tcgen05=use_tc5,
    )(q.contiguous(), k.contiguous(), v.contiguous(), rel_t, qr_t, rp_t, sink_t, doc_p, q_min_kt)


def _flash_gqa_bwd_impl(q, k, v, rel, sinks, out, lse, do, doc_id, window: int, scale: float, dense_rel_grad=False):
    b, n, h, d = q.shape
    hk = k.shape[2]
    is_fact = isinstance(rel, tuple)
    has_rel = 2 if is_fact else int(rel is not None)
    has_doc = int(doc_id is not None)
    r_ext = int(rel[1].shape[-1] if is_fact else rel.shape[-1]) if has_rel else 1
    qc, kc, vc, doc_bf = q.contiguous(), k.contiguous(), v.contiguous(), do.to(torch.bfloat16).contiguous()
    d_bf = _dummy_tensor(q.device, torch.bfloat16, (1, 1, 1, 1))
    dummy_rp = _dummy_tensor(q.device, torch.bfloat16, (1, 1))
    qr_t = rel[0].contiguous() if has_rel == 2 else d_bf
    rp_t = (
        rel[1].to(torch.bfloat16).t().contiguous()
        if has_rel == 2
        else dummy_rp
    )
    dkdv_has_rel = has_rel
    if is_fact and _use_dense_rel_bias(q, rel[0], rel[1]):
        oriented = qr_t.transpose(1, 2).reshape(-1, 16)
        rel_t = torch.mm(oriented, rel[1].to(torch.bfloat16).contiguous()).view(b, h, n, r_ext)
        dq_has_rel = 1 if dense_rel_grad else 3
    else:
        oriented = None
        rel_t = rel.contiguous() if has_rel == 1 else d_bf
        dq_has_rel = has_rel
    if has_rel:
        delta, dsink = _tl_ink2_delta_dsink_k(b, n, h, d)(
            out.contiguous(), doc_bf, sinks.float().contiguous(), lse.float().contiguous()
        )
    else:
        delta, dsink = _fast_delta_bf16_kernel(b, n, h, d)(out.contiguous(), doc_bf), None
    use_tc5 = _use_tcgen05_gqa(q, n, d)
    if use_tc5:
        dkdv_bk, dkdv_st, dkdv_thr, dq_bq, dq_st, dq_thr = 128, 2, 256, 128, 2, 256
    else:
        dkdv_bk, dkdv_st, dkdv_thr = 64, (3 if d == 64 else 2), 128
        dq_bq = (
            128
            if (d == 64 and n % 128 == 0 and (int(window) == 0 or int(window) > 128) and not has_rel)
            else 64
        )
        dq_st, dq_thr = (3 if d == 64 else 2), 128
    if has_doc:
        doc_t = (
            doc_id
            if (doc_id.dtype == torch.int32 and doc_id.is_contiguous())
            else doc_id.to(torch.int32).contiguous()
        )
        _, k_end_qt = _compute_doc_tile_bounds(doc_t, 64, dkdv_bk)
        q_min_kt, _ = _compute_doc_tile_bounds(doc_t, dq_bq, 64)
        doc_p = _pack_doc_id(doc_t)
    else:
        doc_p = q_min_kt = k_end_qt = _dummy_tensor(q.device, torch.int32, (1, 1))
    dk, dv = _tl_flash_gqa_bwd_dkdv_k(
        b, n, h, hk, d, int(window), r_ext, float(scale), dkdv_has_rel, has_doc,
        BK=dkdv_bk, BQ=64, stages=dkdv_st, threads=dkdv_thr, tcgen05=use_tc5,
    )(
        qc,
        kc,
        vc,
        rel_t if dkdv_has_rel == 1 else d_bf,
        d_bf if dkdv_has_rel == 1 else qr_t,
        dummy_rp if dkdv_has_rel == 1 else rp_t,
        doc_bf,
        lse.float().contiguous(),
        delta,
        doc_p,
        k_end_qt,
    )
    dq = torch.empty_like(qc)
    drel = d_bf
    dqr = d_bf
    drp = _dummy_tensor(q.device, torch.float32, (1, 1, 1))
    if has_rel == 1 or (has_rel == 2 and dense_rel_grad):
        if (not has_doc) and (int(window) == 0 or int(window) >= r_ext):
            drel = q.new_empty((b, h, n, r_ext))
            drel[:, :, : min(n, r_ext), :].zero_()
        else:
            drel = q.new_zeros((b, h, n, r_ext))
    elif has_rel == 2:
        dqr = torch.empty_like(qr_t)
        drp = torch.zeros((b * h, r_ext, 16), device=q.device, dtype=torch.float32)
    _tl_flash_gqa_bwd_dq_k(
        b, n, h, hk, d, int(window), r_ext, float(scale), dq_has_rel, has_doc,
        BQ=dq_bq, BK=64, stages=dq_st, threads=dq_thr, tcgen05=use_tc5, dense_rel_grad=int(dense_rel_grad),
    )(
        qc,
        kc,
        vc,
        rel_t if dq_has_rel in (1, 3) else d_bf,
        d_bf if dq_has_rel == 1 else qr_t,
        dummy_rp if dq_has_rel == 1 else rp_t,
        doc_bf,
        lse.float().contiguous(),
        delta,
        doc_p,
        q_min_kt,
        dq,
        drel,
        dqr,
        drp,
    )
    if has_rel == 2 and dense_rel_grad:
        rows = drel.view(-1, r_ext)
        if oriented is None:
            oriented = qr_t.transpose(1, 2).reshape(-1, 16)
        dqr = torch.mm(rows, rp_t).view(b, h, n, 16).transpose(1, 2).contiguous()
        drp = torch.mm(oriented.t(), rows, out_dtype=torch.float32)
    elif has_rel == 2:
        drp = drp.sum(dim=0).t().contiguous()
    return dq, dk, dv, ((dqr, drp) if has_rel == 2 else (drel if has_rel == 1 else None)), dsink


class _FastGQAAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window, scale, doc_id=None):
        out, lse = _flash_gqa_fwd_impl(q, k, v, None, None, doc_id, int(window), float(scale))
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.doc_id = doc_id
        ctx.cfg = (int(window), float(scale))
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse = ctx.saved_tensors
        w, s = ctx.cfg
        dq, dk, dv, _, _ = _flash_gqa_bwd_impl(q, k, v, None, None, out, lse, do, ctx.doc_id, w, s)
        return dq, dk, dv, None, None, None


@torch.library.custom_op("archlab::fast_gqa_forward", mutates_args=())
def _fast_gqa_fwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(_flash_gqa_fwd_impl(q, k, v, None, None, None, int(window), float(scale)))


@_fast_gqa_fwd_op.register_fake
def _fast_gqa_fwd_fake(q, k, v, window, scale):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("archlab::fast_gqa_backward", mutates_args=())
def _fast_gqa_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv, _, _ = _flash_gqa_bwd_impl(q, k, v, None, None, out, lse, do, None, int(window), float(scale))
    return dq, dk, dv


@_fast_gqa_bwd_op.register_fake
def _fast_gqa_bwd_fake(q, k, v, out, lse, do, window, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fast_gqa_setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], output[0], output[1])
    ctx.settings = inputs[3:]
    ctx.mark_non_differentiable(output[1])


def _fast_gqa_autograd(ctx, do, _dlse):
    dq, dk, dv = _fast_gqa_bwd_op(*ctx.saved_tensors, do, *ctx.settings)
    return dq, dk, dv, None, None


_fast_gqa_fwd_op.register_autograd(_fast_gqa_autograd, setup_context=_fast_gqa_setup_context)


def _ink2_attn_ref_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    sinks: torch.Tensor,
    window: int,
    scale: float,
    doc_id: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, hq, _ = q.shape
    hk = k.shape[2]
    r_ext = rel.shape[-1]
    krep = k.repeat_interleave(hq // hk, dim=2).transpose(1, 2).float()
    vrep = v.repeat_interleave(hq // hk, dim=2).transpose(1, 2).float()
    scores = torch.matmul(q.transpose(1, 2).float(), krep.transpose(2, 3)) * scale
    qi = torch.arange(n, device=q.device)[:, None]
    ki = torch.arange(n, device=q.device)[None, :]
    dist = qi - ki
    w_eff = n if window == 0 else min(n, window)
    valid = (dist >= 0) & (dist < w_eff)
    if doc_id is not None:
        valid = valid[None, None] & (doc_id[:, None, :, None] == doc_id[:, None, None, :])
    rel_idx = dist.clamp(0, r_ext - 1)[None, None].expand(b, hq, n, n)
    bias = rel.float().gather(-1, rel_idx).masked_fill((dist < 0) | (dist >= r_ext), 0.0)
    scores = (scores + bias).masked_fill(~valid, -1e9)
    comb = torch.cat([scores, sinks.float().transpose(1, 2).unsqueeze(-1)], dim=-1)
    lse = torch.logsumexp(comb, dim=-1) * 1.4426950408889634
    probs = F.softmax(comb, dim=-1)[..., :-1]
    out = torch.matmul(probs, vrep).transpose(1, 2).to(q.dtype)
    return out, lse.transpose(1, 2).contiguous()


@torch.library.custom_op("archlab::inkling2_attn_fwd", mutates_args=())
def _inkling2_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    sinks: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not q.is_cuda or q.dtype != torch.bfloat16 or (q.shape[1] % 64 != 0) or q.shape[-1] not in (64, 128):
        return _ink2_attn_ref_fwd(q, k, v, rel, sinks, window, scale)
    return tuple(_flash_gqa_fwd_impl(q, k, v, rel, sinks, None, int(window), float(scale)))


@_inkling2_attn_op.register_fake
def _inkling2_attn_fake(q, k, v, rel, sinks, window, scale):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


def _ink2_attn_bwd_ref(q, k, v, rel, sinks, do, window, scale, doc_id=None):
    with torch.enable_grad():
        ts = tuple(t.detach().float().requires_grad_(True) for t in (q, k, v, rel, sinks))
        gs = torch.autograd.grad(_ink2_attn_ref_fwd(*ts, window, scale, doc_id=doc_id)[0], ts, do.float())
    return tuple(g.to(t.dtype) for g, t in zip(gs, (q, k, v, rel, sinks), strict=True))


@torch.library.custom_op("archlab::inkling2_attn_bwd", mutates_args=())
def _inkling2_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not q.is_cuda or q.dtype != torch.bfloat16 or (q.shape[1] % 64 != 0) or q.shape[-1] not in (64, 128):
        return _ink2_attn_bwd_ref(q, k, v, rel, sinks, do, window, scale)
    dq, dk, dv, drel, dsink = _flash_gqa_bwd_impl(
        q, k, v, rel, sinks, out, lse, do, None, int(window), float(scale)
    )
    return dq, dk, dv, drel, dsink.to(sinks.dtype)


@_inkling2_attn_bwd_op.register_fake
def _inkling2_attn_bwd_fake(q, k, v, rel, sinks, out, lse, do, window, scale):
    return tuple(torch.empty_like(t) for t in (q, k, v, rel, sinks))


def _inkling2_attn_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], output[0], output[1])
    ctx.cfg = (int(inputs[5]), float(inputs[6]))
    ctx.mark_non_differentiable(output[1])


def _inkling2_attn_autograd(ctx, do, _dlse):
    win, sc = ctx.cfg
    return (*_inkling2_attn_bwd_op(*ctx.saved_tensors, do, win, sc), None, None)


_inkling2_attn_op.register_autograd(_inkling2_attn_autograd, setup_context=_inkling2_attn_setup)


def _ink2_rel_bwd_ref(q, k, v, qr, rproj, sinks, do, window, scale, doc_id=None):
    with torch.enable_grad():
        q_, k_, v_, qr_, rp_, s_ = ts = tuple(
            t.detach().float().requires_grad_(True) for t in (q, k, v, qr, rproj, sinks)
        )
        gs = torch.autograd.grad(
            _ink2_attn_ref_fwd(q_, k_, v_, (qr_ @ rp_).transpose(1, 2), s_, window, scale, doc_id=doc_id)[0],
            ts,
            do.float(),
        )
    return tuple(g.to(t.dtype) for g, t in zip(gs, (q, k, v, qr, rproj, sinks), strict=True))


@torch.library.custom_op("archlab::inkling2_rel_attn_fwd", mutates_args=())
def _inkling2_rel_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qr: torch.Tensor,
    rproj: torch.Tensor,
    sinks: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or (q.shape[1] % 64 != 0)
        or q.shape[-1] not in (64, 128)
        or qr.shape[-1] != 16
    ):
        return _ink2_attn_ref_fwd(q, k, v, (qr @ rproj.to(qr.dtype)).transpose(1, 2), sinks, window, scale)
    return tuple(_flash_gqa_fwd_impl(q, k, v, (qr, rproj), sinks, None, int(window), float(scale)))


@_inkling2_rel_attn_op.register_fake
def _inkling2_rel_attn_fake(q, k, v, qr, rproj, sinks, window, scale):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("archlab::inkling2_rel_attn_bwd", mutates_args=())
def _inkling2_rel_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qr: torch.Tensor,
    rproj: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or (q.shape[1] % 64 != 0)
        or q.shape[-1] not in (64, 128)
        or qr.shape[-1] != 16
    ):
        return _ink2_rel_bwd_ref(q, k, v, qr, rproj, sinks, do, window, scale)
    dense_rel_grad = _use_dense_rel_grad(q, qr, rproj, int(window))
    dq, dk, dv, d_tup, dsink = _flash_gqa_bwd_impl(
        q, k, v, (qr, rproj), sinks, out, lse, do, None, int(window), float(scale),
        dense_rel_grad=dense_rel_grad,
    )
    return dq, dk, dv, d_tup[0], d_tup[1].to(rproj.dtype), dsink.to(sinks.dtype)


@_inkling2_rel_attn_bwd_op.register_fake
def _inkling2_rel_attn_bwd_fake(q, k, v, qr, rproj, sinks, out, lse, do, window, scale):
    return tuple(torch.empty_like(t) for t in (q, k, v, qr, rproj, sinks))


def _inkling2_rel_attn_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:6], *output)
    ctx.cfg = (int(inputs[6]), float(inputs[7]))
    ctx.mark_non_differentiable(output[1])


def _inkling2_rel_attn_autograd(ctx, do, _dlse):
    win, sc = ctx.cfg
    return (*_inkling2_rel_attn_bwd_op(*ctx.saved_tensors, do, win, sc), None, None)


_inkling2_rel_attn_op.register_autograd(_inkling2_rel_attn_autograd, setup_context=_inkling2_rel_attn_setup)


class _Inkling2RelDocFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, qr, rproj, sinks, doc_id, window, scale):
        out, lse = _flash_gqa_fwd_impl(q, k, v, (qr, rproj), sinks, doc_id, int(window), float(scale))
        ctx.save_for_backward(q, k, v, qr, rproj, sinks, out, lse, doc_id)
        ctx.cfg = (int(window), float(scale))
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, qr, rproj, sinks, out, lse, doc_id = ctx.saved_tensors
        win, sc = ctx.cfg
        dense_rel_grad = _use_dense_rel_grad(q, qr, rproj, win)
        dq, dk, dv, d_tup, dsink = _flash_gqa_bwd_impl(
            q, k, v, (qr, rproj), sinks, out, lse, do, doc_id, win, sc,
            dense_rel_grad=dense_rel_grad,
        )
        return dq, dk, dv, d_tup[0], d_tup[1].to(rproj.dtype), dsink.to(sinks.dtype), None, None, None


def inkling2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    window: int,
    scale: float,
    *,
    rel: torch.Tensor | None = None,
    qr: torch.Tensor | None = None,
    rproj: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified Inkling-2 relative+sink Flash-GQA wrapper with optional factored rel and doc_id."""
    if qr is not None and rproj is not None:
        eligible = (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and (q.shape[1] % 64 == 0)
            and q.shape[-1] in (64, 128)
            and qr.shape[-1] == 16
        )
        if not eligible:
            return _ink2_attn_ref_fwd(
                q, k, v, (qr @ rproj.to(qr.dtype)).transpose(1, 2), sinks, int(window), float(scale), doc_id=doc_id
            )[0]
        if doc_id is not None or (not torch.compiler.is_compiling()):
            return _Inkling2RelDocFn.apply(q, k, v, qr, rproj, sinks, doc_id, int(window), float(scale))
        return _inkling2_rel_attn_op(q, k, v, qr, rproj, sinks, int(window), float(scale))[0]
    if rel is None:
        raise ValueError("inkling2_attention requires either rel or (qr, rproj)")
    eligible = q.is_cuda and q.dtype == torch.bfloat16 and (q.shape[1] % 64 == 0) and q.shape[-1] in (64, 128)
    if not eligible:
        return _ink2_attn_ref_fwd(q, k, v, rel, sinks, int(window), float(scale), doc_id=doc_id)[0]
    if doc_id is not None:
        return _ink2_attn_ref_fwd(q, k, v, rel, sinks, int(window), float(scale), doc_id=doc_id)[0]
    return _inkling2_attn_op(q, k, v, rel, sinks, int(window), float(scale))[0]


_LOG2E = 1.4426950408889634
_NEG_LARGE = -1e9


def merge_lse_partials_with_sink(
    partials_out: list[torch.Tensor],
    partials_max: list[torch.Tensor],
    partials_sum: list[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine unnormalized LSE partials `(u_i, m_i_log2, z_i)` with single-count sink."""
    if not partials_out:
        raise ValueError("merge_lse_partials_with_sink requires at least one partial")
    u_stack = torch.stack([p.float() for p in partials_out], dim=0)
    m_stack = torch.stack([p.float() for p in partials_max], dim=0)
    z_stack = torch.stack([p.float() for p in partials_sum], dim=0)
    has_val = z_stack > 0.0
    m_eff = torch.where(has_val, m_stack, torch.full_like(m_stack, _NEG_LARGE))
    g_max = m_eff.amax(dim=0)
    if sinks is not None:
        sink_log2 = sinks.float() * _LOG2E
        g_max = torch.maximum(g_max, sink_log2)
    else:
        sink_log2 = None
    w = torch.where(has_val, torch.exp2(m_eff - g_max.unsqueeze(0)), torch.zeros_like(z_stack))
    num = (u_stack * w.unsqueeze(-1)).sum(dim=0)
    den = (z_stack * w).sum(dim=0)
    if sink_log2 is not None:
        den = den + torch.exp2(sink_log2 - g_max)
    return num / den.clamp_min(1e-30).unsqueeze(-1)


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_ink2_decode_split_k(
    HQ: int,
    HK: int,
    D: int,
    R_EXT: int,
    TQ: int,
    M_ROWS: int,
    HAS_KPOS: int,
    HAS_WINDOW: int,
    WINDOW: int,
    SCALE: float,
    BN: int = 64,
    threads: int = 32,
    stages: int = 1,
):
    G = HQ // HK
    ROWS = TQ * G
    LOG2E = 1.4426950408889634
    B, KV_CAP, SPLITS = T.dynamic("B, KV_CAP, SPLITS")

    @T.prim_func
    def main(
        Q: T.Tensor([B, TQ, HQ, D], T.bfloat16),
        K: T.Tensor([B, KV_CAP, HK, D], T.bfloat16),
        V: T.Tensor([B, KV_CAP, HK, D], T.bfloat16),
        REL_BIAS: T.Tensor([B, TQ, HQ, R_EXT], T.bfloat16),
        POSITIONS: T.Tensor([B, TQ], T.int32),
        VALID_LEN: T.Tensor([B], T.int32),
        KPOS: T.Tensor([B if HAS_KPOS else 1, KV_CAP if HAS_KPOS else 1], T.int32),
        OUT_UNNORM: T.Tensor([SPLITS, B, TQ, HQ, D], T.float32),
        MAX_LOG2: T.Tensor([SPLITS, B, TQ, HQ], T.float32),
        SUM_EXP2: T.Tensor([SPLITS, B, TQ, HQ], T.float32),
    ):
        with T.Kernel(B, HK, SPLITS, threads=threads) as (b, g, split):
            q_s = T.alloc_shared([M_ROWS, D], T.bfloat16)
            k_s = T.alloc_shared([BN, D], T.bfloat16)
            v_s = T.alloc_shared([BN, D], T.bfloat16)
            score = T.alloc_fragment([M_ROWS, BN], T.float32)
            prob = T.alloc_fragment([M_ROWS, BN], T.bfloat16)
            acc = T.alloc_fragment([M_ROWS, D], T.float32)
            rowmax = T.alloc_fragment([M_ROWS], T.float32)
            rowsum = T.alloc_fragment([M_ROWS], T.float32)
            mx = T.alloc_fragment([M_ROWS], T.float32)
            old_mx = T.alloc_fragment([M_ROWS], T.float32)
            z = T.alloc_fragment([M_ROWS], T.float32)

            vlen = T.min(KV_CAP, T.max(0, VALID_LEN[b]))
            split_len = T.max(BN, T.ceildiv(vlen, SPLITS))
            lo = split * split_len
            hi = T.min(vlen - 1, (split + 1) * split_len - 1)
            for r, d in T.Parallel(M_ROWS, D):
                q_s[r, d] = T.if_then_else(
                    r < ROWS,
                    Q[b, T.min(TQ - 1, r // G), g * G + T.min(G - 1, r % G), d],
                    0,
                )
            T.clear(acc)
            T.clear(z)
            T.fill(mx, -1e9)
            n_tiles = T.if_then_else(hi >= lo, T.ceildiv(hi - lo + 1, BN), 0)
            for tile in T.Pipelined(n_tiles, num_stages=stages):
                for k_idx, d in T.Parallel(BN, D):
                    key = T.min(lo + tile * BN + k_idx, hi)
                    k_s[k_idx, d] = K[b, key, g, d]
                    v_s[k_idx, d] = V[b, key, g, d]
                T.clear(score)
                T.gemm(q_s, k_s, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for r, k_idx in T.Parallel(M_ROWS, BN):
                    key = lo + tile * BN + k_idx
                    tq = T.min(TQ - 1, r // G)
                    jh = T.min(G - 1, r % G)
                    h = g * G + jh
                    pos = POSITIONS[b, tq]
                    kpos = KPOS[b, T.min(key, KV_CAP - 1)] if HAS_KPOS else key
                    dist = pos - kpos
                    ok = (r < ROWS) and (key <= hi) and (dist >= 0)
                    if HAS_WINDOW:
                        ok = ok and (dist < WINDOW)
                    rb = (
                        T.cast(REL_BIAS[b, tq, h, T.max(0, T.min(R_EXT - 1, dist))], "float32")
                        if R_EXT > 0
                        else 0.0
                    )
                    bias = T.if_then_else(ok and (dist < R_EXT), rb, 0.0)
                    score[r, k_idx] = T.if_then_else(ok, (score[r, k_idx] * SCALE + bias) * LOG2E, -1e9)
                T.reduce_max(score, rowmax, dim=1)
                T.copy(mx, old_mx)
                for r in T.Parallel(M_ROWS):
                    mx[r] = T.if_then_else(r < ROWS, T.max(old_mx[r], rowmax[r]), -1e9)
                for r, k_idx in T.Parallel(M_ROWS, BN):
                    ok_elem = (score[r, k_idx] > -1e8) and (mx[r] > -1e8)
                    score[r, k_idx] = T.if_then_else(ok_elem, T.exp2(score[r, k_idx] - mx[r]), 0.0)
                T.reduce_sum(score, rowsum, dim=1)
                for r in T.Parallel(M_ROWS):
                    scale_prev = T.if_then_else((old_mx[r] > -1e8) and (mx[r] > -1e8), T.exp2(old_mx[r] - mx[r]), 0.0)
                    z[r] = z[r] * scale_prev + rowsum[r]
                for r, d in T.Parallel(M_ROWS, D):
                    scale_prev = T.if_then_else((old_mx[r] > -1e8) and (mx[r] > -1e8), T.exp2(old_mx[r] - mx[r]), 0.0)
                    acc[r, d] = acc[r, d] * scale_prev
                T.copy(score, prob)
                T.gemm(prob, v_s, acc, policy=T.GemmWarpPolicy.FullRow)
            for r, d in T.Parallel(M_ROWS, D):
                if r < ROWS:
                    OUT_UNNORM[split, b, r // G, g * G + (r % G), d] = acc[r, d]
            for r in T.Parallel(M_ROWS):
                if r < ROWS:
                    MAX_LOG2[split, b, r // G, g * G + (r % G)] = T.if_then_else(z[r] > 0.0, mx[r], -1e9)
                    SUM_EXP2[split, b, r // G, g * G + (r % G)] = z[r]

    return main


def _decode_row_tile(rows: int) -> tuple[int, int]:
    """Select power-of-two warp-aligned rows (`M_ROWS`, 16/warp) and threads for block-scaled decode."""
    warps = 1 << max(((rows + 15) // 16) - 1, 0).bit_length()
    return 16 * warps, 32 * warps


def _ink2_decode_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_bias: torch.Tensor,
    positions: torch.Tensor,
    *,
    key_positions: torch.Tensor | None = None,
    valid_len: torch.Tensor | int | None = None,
    window: int = 0,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, tq, hq, d = q.shape
    hk = k_cache.shape[2]
    g = hq // hk
    kv_cap = k_cache.shape[1]
    r_ext = rel_bias.shape[-1]
    if valid_len is None:
        vlen_t = torch.full((b,), kv_cap, device=q.device, dtype=torch.int32)
        n_eff = kv_cap
    elif isinstance(valid_len, int):
        vlen_t = torch.full((b,), int(valid_len), device=q.device, dtype=torch.int32)
        n_eff = min(kv_cap, int(valid_len))
    else:
        vlen_t = valid_len.to(device=q.device, dtype=torch.int32)
        n_eff = min(kv_cap, int(vlen_t.max().item())) if b > 0 else 0
    if n_eff <= 0:
        return (
            torch.zeros((b, tq, hq, d), device=q.device, dtype=torch.float32),
            torch.full((b, tq, hq), _NEG_LARGE, device=q.device, dtype=torch.float32),
            torch.zeros((b, tq, hq), device=q.device, dtype=torch.float32),
        )
    k_sl = k_cache[:, :n_eff].repeat_interleave(g, dim=2).transpose(1, 2).float()
    v_sl = v_cache[:, :n_eff].repeat_interleave(g, dim=2).transpose(1, 2).float()
    scores = torch.matmul(q.transpose(1, 2).float(), k_sl.transpose(2, 3)) * float(scale)
    kpos = (
        key_positions[:, :n_eff].to(device=q.device, dtype=torch.int32)
        if key_positions is not None
        else torch.arange(n_eff, device=q.device, dtype=torch.int32)[None].expand(b, -1)
    )
    kidx = torch.arange(n_eff, device=q.device, dtype=torch.int32)[None, None, None, :]
    dist = positions.to(torch.int32)[:, None, :, None] - kpos[:, None, None, :]
    valid = (kidx < vlen_t[:, None, None, None]) & (dist >= 0)
    if window > 0:
        valid = valid & (dist < int(window))
    if r_ext > 0:
        rb = rel_bias.transpose(1, 2).float().gather(
            -1, dist.clamp(0, r_ext - 1).expand(b, hq, tq, n_eff)
        )
        scores = scores + torch.where(valid & (dist < r_ext), rb, torch.zeros_like(rb))
    scores_log2 = torch.where(valid, scores * _LOG2E, torch.full_like(scores, _NEG_LARGE))
    row_has = valid.any(dim=-1)
    max_log2 = torch.where(row_has, scores_log2.amax(dim=-1), torch.full((b, hq, tq), _NEG_LARGE, device=q.device))
    w = torch.where(valid & row_has.unsqueeze(-1), torch.exp2(scores_log2 - max_log2.unsqueeze(-1)), torch.zeros_like(scores_log2))
    sum_exp2 = w.sum(dim=-1)
    u = torch.matmul(w, v_sl)
    return (
        u.transpose(1, 2).contiguous(),
        max_log2.transpose(1, 2).contiguous(),
        sum_exp2.transpose(1, 2).contiguous(),
    )


_DEVICE_SM_COUNT_CACHE: dict[int, int] = {}


def _cached_sm_count(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    sm = _DEVICE_SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _DEVICE_SM_COUNT_CACHE[idx] = sm
    return sm


def inkling2_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_bias: torch.Tensor,
    sinks: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    key_positions: torch.Tensor | None = None,
    valid_len: torch.Tensor | int | None = None,
    max_valid_len: int | None = None,
    window: int = 0,
    scale: float,
    num_splits: int = 0,
    include_sink: bool = True,
    return_lse_partials: bool = False,
):
    """Split-KV & token-batched Inkling-2 decode attention (TileLang block-scaled/CUDA with PyTorch fallback)."""
    b, tq, hq, d = q.shape
    hk = k_cache.shape[2]
    kv_cap = k_cache.shape[1]
    if valid_len is None:
        vlen_t = torch.full((b,), kv_cap, device=q.device, dtype=torch.int32)
        max_vlen = kv_cap
    elif isinstance(valid_len, int):
        vlen_t = torch.full((b,), int(valid_len), device=q.device, dtype=torch.int32)
        max_vlen = min(kv_cap, int(valid_len))
    else:
        vlen_t = (
            valid_len
            if (valid_len.device == q.device and valid_len.dtype == torch.int32 and valid_len.is_contiguous())
            else valid_len.to(device=q.device, dtype=torch.int32).contiguous()
        )
        if max_valid_len is not None:
            max_vlen = min(kv_cap, int(max_valid_len)) if b > 0 else 0
        else:
            max_vlen = min(kv_cap, int(vlen_t.max().item())) if b > 0 else 0

    if max_vlen <= 0:
        u = torch.zeros((b, tq, hq, d), device=q.device, dtype=torch.float32)
        m = torch.full((b, tq, hq), _NEG_LARGE, device=q.device, dtype=torch.float32)
        z = torch.zeros((b, tq, hq), device=q.device, dtype=torch.float32)
        if return_lse_partials and not include_sink:
            return u, m, z
        out = merge_lse_partials_with_sink([u], [m], [z], sinks=sinks if include_sink else None).to(q.dtype)
        return (out, m, z) if return_lse_partials else out

    eligible = (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and d in (64, 128)
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
    )
    if eligible:
        bn = 64
        max_tiles = max(1, (max_vlen + bn - 1) // bn)
        if int(num_splits) > 0:
            splits = max(1, min(int(num_splits), max_tiles))
        else:
            sm_count = _cached_sm_count(q.device)
            target_progs = 2 * sm_count
            splits = max(1, min((target_progs + max(1, b * hk) - 1) // max(1, b * hk), max_tiles))
        # Ensure splits * bn covers valid_len without empty split CTAs on short contexts
        g = hq // hk
        m_rows, thr = _decode_row_tile(tq * g)
        r_ext = int(rel_bias.shape[-1])
        has_kpos = int(key_positions is not None)
        has_win = int(int(window) > 0)
        if has_kpos:
            kpos_t = (
                key_positions
                if (
                    key_positions.device == q.device
                    and key_positions.dtype == torch.int32
                    and key_positions.is_contiguous()
                )
                else key_positions.to(device=q.device, dtype=torch.int32).contiguous()
            )
        else:
            kpos_t = _dummy_tensor(q.device, torch.int32, (1, 1))
        rel_bias_t = (
            rel_bias
            if (rel_bias.dtype == torch.bfloat16 and rel_bias.is_contiguous())
            else rel_bias.to(torch.bfloat16).contiguous()
        )
        pos_t = (
            positions
            if (positions.device == q.device and positions.dtype == torch.int32 and positions.is_contiguous())
            else positions.to(device=q.device, dtype=torch.int32).contiguous()
        )
        out_unnorm = torch.empty((splits, b, tq, hq, d), device=q.device, dtype=torch.float32)
        max_log2 = torch.empty((splits, b, tq, hq), device=q.device, dtype=torch.float32)
        sum_exp2 = torch.empty((splits, b, tq, hq), device=q.device, dtype=torch.float32)
        kern = _tl_ink2_decode_split_k(
            hq, hk, d, r_ext, tq, m_rows, has_kpos, has_win, int(window), float(scale), BN=bn, threads=thr, stages=1
        )
        kern(
            q.contiguous(),
            k_cache,
            v_cache,
            rel_bias_t,
            pos_t,
            vlen_t,
            kpos_t,
            out_unnorm,
            max_log2,
            sum_exp2,
        )
        if splits == 1:
            u_comb = out_unnorm.squeeze(0)
            z_comb = sum_exp2.squeeze(0)
            has_any = z_comb > 0.0
            g_max = max_log2.squeeze(0).masked_fill(~has_any, _NEG_LARGE)
        else:
            has_val = sum_exp2 > 0.0
            m_eff = torch.where(has_val, max_log2, torch.full_like(max_log2, _NEG_LARGE))
            g_max = m_eff.amax(dim=0)
            w = torch.where(has_val, torch.exp2(m_eff - g_max.unsqueeze(0)), torch.zeros_like(sum_exp2))
            u_comb = (out_unnorm * w.unsqueeze(-1)).sum(dim=0)
            z_comb = (sum_exp2 * w).sum(dim=0)
            has_any = z_comb > 0.0
            g_max = torch.where(has_any, g_max, torch.full_like(g_max, _NEG_LARGE))
        if return_lse_partials and not include_sink:
            return u_comb, g_max, z_comb
        if include_sink and sinks is not None:
            sink_log2 = sinks.float() * _LOG2E
            g_tot = torch.maximum(g_max, sink_log2)
            w_u = torch.where(has_any, torch.exp2(g_max - g_tot), torch.zeros_like(g_max))
            den = z_comb * w_u + torch.exp2(sink_log2 - g_tot)
            out = ((u_comb * w_u.unsqueeze(-1)) / den.clamp_min(1e-30).unsqueeze(-1)).to(q.dtype)
        else:
            out = (u_comb / z_comb.clamp_min(1e-30).unsqueeze(-1)).to(q.dtype)
        if return_lse_partials:
            return out, g_max, z_comb
        return out

    u_ref, m_ref, z_ref = _ink2_decode_ref(
        q, k_cache, v_cache, rel_bias, positions,
        key_positions=key_positions, valid_len=vlen_t, window=int(window), scale=float(scale),
    )
    if return_lse_partials and not include_sink:
        return u_ref, m_ref, z_ref
    out = merge_lse_partials_with_sink([u_ref], [m_ref], [z_ref], sinks=sinks if include_sink else None).to(q.dtype)
    return (out, m_ref, z_ref) if return_lse_partials else out


def _sparse_chunk_fwd(
    q_ch: torch.Tensor,
    k_rep: torch.Tensor,
    v_rep: torch.Tensor,
    sinks_ch: torch.Tensor,
    qr_ch: torch.Tensor,
    rproj: torch.Tensor,
    q0: int,
    q1: int,
    prefix_size: int,
    window_size: int,
    topk: int,
    scale: float,
    doc_start_q: torch.Tensor | None,
    doc_q: torch.Tensor | None,
    doc_k: torch.Tensor | None,
) -> torch.Tensor:
    b, qlen, hq, d = q_ch.shape
    r_ext = int(rproj.shape[-1])
    k_prefix = k_rep[:, :, :q1, :].float()
    v_prefix = v_rep[:, :, :q1, :].float()
    s_all = torch.matmul(q_ch.transpose(1, 2).float(), k_prefix.transpose(2, 3)) * float(scale)
    qi = torch.arange(q0, q1, device=q_ch.device, dtype=torch.int32)[None, None, :, None]
    kj = torch.arange(q1, device=q_ch.device, dtype=torch.int32)[None, None, None, :]
    dist = qi - kj
    if doc_q is not None and doc_k is not None and doc_start_q is not None:
        same_doc = (doc_q.unsqueeze(-1) == doc_k.unsqueeze(-2))[:, None, :, :]
        loc_k = kj - doc_start_q[:, None, :, None]
    else:
        same_doc = True
        loc_k = kj
    with torch.no_grad():
        causal_same = (dist >= 0) & same_doc
        win_mask = causal_same & (dist < int(window_size))
        pref_mask = causal_same & (loc_k < int(prefix_size)) if int(prefix_size) > 0 else torch.zeros_like(win_mask)
        dense_mask = win_mask | pref_mask
        mid_mask = causal_same & (~dense_mask)
        k_eff = min(max(0, int(topk)), q1)
        if k_eff > 0 and mid_mask.any():
            mid_scores = s_all.detach().masked_fill(~mid_mask, -1e9)
            top_idx = torch.topk(mid_scores, k=k_eff, dim=-1).indices
            top_vals = mid_scores.gather(-1, top_idx)
            sel_mid = torch.zeros_like(mid_scores, dtype=torch.bool)
            sel_mid.scatter_(-1, top_idx, top_vals > -1e8)
            keep_mask = dense_mask | sel_mid
        else:
            keep_mask = dense_mask
    if r_ext > 0:
        rel_bias = (qr_ch.float() @ rproj.float()).transpose(1, 2)  # [B, HQ, qlen, R_EXT]
        rel_vals = rel_bias.gather(-1, dist.clamp(0, r_ext - 1).expand(b, hq, qlen, q1))
        rel_vals = torch.where((dist >= 0) & (dist < r_ext), rel_vals, torch.zeros_like(rel_vals))
        s_total = s_all + rel_vals
    else:
        s_total = s_all
    s_masked = s_total.masked_fill(~keep_mask, _NEG_LARGE)
    comb = torch.cat([s_masked, sinks_ch.float().transpose(1, 2).unsqueeze(-1)], dim=-1)
    probs = F.softmax(comb, dim=-1)[..., :-1]
    return torch.matmul(probs, v_prefix).transpose(1, 2).to(q_ch.dtype)


def inkling2_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    *,
    prefix_size: int,
    window_size: int,
    topk: int,
    scale: float,
    qr: torch.Tensor,
    rproj: torch.Tensor,
    doc_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sequence-parallel sparse Inkling-2 attention: dense prefix+window + exact top-k middle + sink."""
    b, s, hq, d = q.shape
    hk = k.shape[2]
    g = hq // hk
    if doc_id is None and s <= int(prefix_size) + int(window_size):
        return inkling2_attention(
            q, k, v, sinks, 0, float(scale), qr=qr, rproj=rproj, doc_id=None
        )
    if doc_id is not None:
        is_new = torch.ones_like(doc_id, dtype=torch.bool)
        is_new[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
        doc_start = torch.where(is_new, torch.arange(s, device=q.device, dtype=torch.int32)[None], 0).cummax(dim=1).values
        # Fast exact dense path when max distance inside any document <= prefix + window
        max_doc_pos = (torch.arange(s, device=q.device, dtype=torch.int32)[None] - doc_start).max()
        if int(max_doc_pos.item()) < int(prefix_size) + int(window_size):
            return inkling2_attention(
                q, k, v, sinks, 0, float(scale), qr=qr, rproj=rproj, doc_id=doc_id
            )
    else:
        doc_start = None
    k_rep = k.repeat_interleave(g, dim=2).transpose(1, 2)
    v_rep = v.repeat_interleave(g, dim=2).transpose(1, 2)
    chunk = 64 if s > 1024 else 128
    outs: list[torch.Tensor] = []
    use_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, sinks, qr, rproj))
    for q0 in range(0, s, chunk):
        q1 = min(s, q0 + chunk)
        q_ch = q[:, q0:q1]
        s_ch = sinks[:, q0:q1]
        qr_ch = qr[:, q0:q1]
        ds_q = doc_start[:, q0:q1] if doc_start is not None else None
        dq = doc_id[:, q0:q1] if doc_id is not None else None
        dk = doc_id[:, :q1] if doc_id is not None else None
        if use_ckpt:
            def _fn(qc, kr, vr, sc, qrc, rp, _ds=ds_q, _dq=dq, _dk=dk, _q0=q0, _q1=q1):
                return _sparse_chunk_fwd(
                    qc, kr, vr, sc, qrc, rp, _q0, _q1,
                    int(prefix_size), int(window_size), int(topk), float(scale), _ds, _dq, _dk,
                )
            outs.append(
                torch.utils.checkpoint.checkpoint(_fn, q_ch, k_rep, v_rep, s_ch, qr_ch, rproj, use_reentrant=False)
            )
        else:
            outs.append(
                _sparse_chunk_fwd(
                    q_ch, k_rep, v_rep, s_ch, qr_ch, rproj, q0, q1,
                    int(prefix_size), int(window_size), int(topk), float(scale), ds_q, dq, dk,
                )
            )
    return torch.cat(outs, dim=1)


# --- torch.compile custom op registration for joint / simplicial / fast GQA ---


@torch.library.custom_op("archlab::attention_forward", mutates_args=())
def _attention_op(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    w1: int,
    w2: int,
    scale: float,
    joint: bool,
    wide: bool,
    key_owned: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, h, d = q.shape
    slots = (_train_short_slots(w1) if key_owned else _short_slots(w1)) if joint else 1
    bq = max(1, 64 // slots) if joint else 64
    cfg = (b, n, h, k2.shape[2], d, slots, w1, w2, scale, bq)
    out, lse = _forward_kernel(*cfg, BN=128 if joint else 64)(
        q.contiguous(),
        k1.contiguous(),
        k2.contiguous(),
        v1.contiguous(),
        v2.contiguous(),
        _unused_lengths(q.device),
        _dummy_tensor(q.device, torch.int32, (1, 1)),
    )
    return out, lse


@_attention_op.register_fake
def _attention_op_fake(q, k1, k2, v1, v2, w1, w2, scale, joint, wide, key_owned):
    return (
        q.new_empty(q.shape, dtype=torch.float32),
        q.new_empty(q.shape[:-1], dtype=torch.float32),
    )


@torch.library.custom_op("archlab::attention_backward", mutates_args=())
def _attention_backward_op(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    w1: int,
    w2: int,
    scale: float,
    joint: bool,
    wide: bool,
    key_owned: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, h, d = q.shape
    dummy_doc = _dummy_tensor(q.device, torch.int32, (1, 1))
    if joint:
        if key_owned:
            _, _, _, bwd_bq = _simplicial_tile_config(w1, w2 if w2 else n, d, slots_fn=_train_short_slots)
            ctx = types.SimpleNamespace(
                saved_tensors=(q, k1, k2, v1, v2, out, lse, dummy_doc),
                cfg=(b, n, h, k2.shape[2], d, w1, w2, scale, bwd_bq, 0),
                accumulation_dtype=torch.float64 if wide else torch.float32,
            )
            return tuple(_KeyOwnedSimplicial.backward(ctx, do)[:5])
        slots = _short_slots(w1)
        ctx = types.SimpleNamespace(
            saved_tensors=(q, k1, k2, v1, v2, out, lse, dummy_doc),
            cfg=(b, n, h, k2.shape[2], d, slots, w1, w2, scale, max(1, 64 // slots), 0),
            shared_gradient_dtype=torch.float64 if wide else torch.float32,
        )
        return tuple(_JointAttention.backward(ctx, do)[:5])
    ctx = types.SimpleNamespace(
        saved_tensors=(q, k2, v2, out, lse),
        doc_id=None,
        cfg=(b, n, h, k2.shape[2], d, (n + 7) // 8 * 8, w2, scale),
        dynamic_length=False,
    )
    dq, dk, dv = _GQAAttention.backward(ctx, do)[:3]
    return dq, torch.zeros_like(k1), dk, torch.zeros_like(v1), dv


@_attention_backward_op.register_fake
def _attention_backward_fake(q, k1, k2, v1, v2, out, lse, do, w1, w2, scale, joint, wide, key_owned):
    return tuple(torch.empty_like(x) for x in (q, k1, k2, v1, v2))


def _attention_setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5], *output)
    ctx.settings = inputs[5:]
    ctx.mark_non_differentiable(output[1])


def _attention_op_autograd(ctx, do, _dlse):
    return (
        *_attention_backward_op(*ctx.saved_tensors, do.contiguous(), *ctx.settings),
        None,
        None,
        None,
        None,
        None,
        None,
    )


_attention_op.register_autograd(_attention_op_autograd, setup_context=_attention_setup_context)


def compiled_tilelang_attention(
    q,
    k,
    v,
    *,
    scaling,
    long_window,
    short=None,
    short_window=1,
    simplicial_kernel="key_owned",
    wide=True,
    doc_id=None,
):
    if doc_id is not None:
        return tilelang_attention(
            q,
            k,
            v,
            scaling=scaling,
            long_window=long_window,
            short=short,
            short_window=short_window,
            normal_kernel="gqa",
            shared_gradient_dtype=torch.float64 if (short is not None and wide) else torch.float32,
            simplicial_kernel=simplicial_kernel,
            doc_id=doc_id,
        )
    if (
        short is None
        and q.dtype == torch.bfloat16
        and q.shape[-1] in (64, 128)
        and q.shape[1] >= 64
        and q.shape[1] % 64 == 0
        and int(long_window) > 1
    ):
        return _fast_gqa_fwd_op(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            int(long_window),
            float(scaling),
        )[0]
    k1, v1 = short if short is not None else (k, v)
    w1 = min(short_window, long_window) if short is not None else 1
    out, _ = _attention_op(
        q,
        k1,
        k,
        v1,
        v,
        int(w1),
        int(long_window),
        float(scaling),
        short is not None,
        bool(wide and short is not None),
        simplicial_kernel == "key_owned",
    )
    return out


def _validate(q, k, v, short):
    inputs = (q, k, v, *(short or ()))
    if any(x.ndim != 4 for x in inputs):
        raise ValueError("expected [batch, sequence, heads, head_dim]")
    if not q.is_cuda or any(x.device != q.device or x.dtype != torch.bfloat16 for x in inputs):
        raise ValueError("TileLang attention requires CUDA BF16 inputs")
    if q.shape[-1] not in (64, 128) or min(q.shape) < 1 or min(k.shape) < 1:
        raise ValueError("TileLang attention requires nonempty native head_dim in {64, 128}")
    if (
        k.shape != v.shape
        or k.shape[0] != q.shape[0]
        or k.shape[-1] != q.shape[-1]
        or q.shape[2] % k.shape[2]
    ):
        raise ValueError("incompatible grouped-query geometry")
    if short and (
        short[0].shape != short[1].shape
        or short[0].shape[0] != q.shape[0]
        or short[0].shape[2:] != k.shape[2:]
    ):
        raise ValueError("incompatible short-axis geometry")


def normal_attention_forward(q, k, v, *, scaling, long_window, dynamic_length=False, doc_id=None):
    b, n, h, d = q.shape
    hk = k.shape[2]
    has_doc = int(doc_id is not None)
    doc_t = (
        doc_id.to(torch.int32).contiguous()
        if has_doc
        else _dummy_tensor(q.device, torch.int32, (1, 1))
    )
    length = None if dynamic_length else n
    window = 0 if dynamic_length and long_window >= n else long_window
    return _forward_kernel(b, length, h, hk, d, 1, 1, window, scaling, 64, BN=64, HAS_DOC=has_doc)(
        q, k, k, v, v, _unused_lengths(q.device), doc_t
    )


def tilelang_attention(
    q,
    k,
    v,
    *,
    scaling,
    long_window,
    short=None,
    short_window=1,
    normal_kernel="shared",
    dynamic_length=False,
    shared_gradient_dtype=torch.float32,
    simplicial_kernel="virtual",
    doc_id=None,
):
    """Ordinary GQA or joint 2-simplicial softmax in TileLang (D in {64, 128}, optional doc_id)."""
    _validate(q, k, v, short)
    if (
        not math.isfinite(scaling)
        or scaling <= 0
        or long_window < 1
        or not 1 <= short_window <= MAX_SHORT_WINDOW
    ):
        raise ValueError("invalid attention scale/window")
    if k.shape[1] != q.shape[1] or (short and short[0].shape[1] != q.shape[1]):
        raise ValueError("training attention requires matching sequence lengths")
    if doc_id is not None and (
        doc_id.ndim != 2 or doc_id.shape != q.shape[:2] or doc_id.device != q.device
    ):
        raise ValueError("doc_id must match [batch, sequence] on query device")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("TileLang attention backward uses shared-gradient atomics")
    if normal_kernel not in ("shared", "gqa"):
        raise ValueError("normal_kernel must be shared or gqa")
    if simplicial_kernel not in ("virtual", "key_owned", "joint"):
        raise ValueError("simplicial_kernel must be virtual, key_owned or joint")
    if shared_gradient_dtype not in (torch.float32, torch.float64):
        raise ValueError("shared gradient accumulation requires FP32 or FP64")
    if short is None and normal_kernel == "gqa":
        if shared_gradient_dtype != torch.float32:
            raise ValueError("wide shared gradient accumulation requires the shared kernel")
        if (
            not dynamic_length
            and q.shape[-1] in (64, 128)
            and q.shape[1] >= 64
            and q.shape[1] % 64 == 0
            and int(long_window) > 1
        ):
            return _FastGQAAttention.apply(q, k, v, int(long_window), float(scaling), doc_id).float()
        return gqa_attention(
            q,
            k,
            v,
            scaling=scaling,
            long_window=long_window,
            forward=partial(normal_attention_forward, dynamic_length=dynamic_length, doc_id=doc_id),
            dynamic_length=dynamic_length,
            doc_id=doc_id,
        )
    k1, v1 = short if short else (k, v)
    window = 0 if dynamic_length and long_window >= q.shape[1] else long_window
    w1 = min(short_window, long_window)
    if short and simplicial_kernel == "key_owned" and not dynamic_length:
        return _KeyOwnedSimplicial.apply(
            q, k1, k, v1, v, w1, long_window, scaling, shared_gradient_dtype, doc_id
        )
    if (
        short
        and simplicial_kernel == "virtual"
        and w1 > 1
        and not dynamic_length
        and doc_id is None
        and q.shape[-1] == 128
        and shared_gradient_dtype == torch.float32
    ):
        from archlab.architectures.simplicial_virtual import virtual_simplicial

        return virtual_simplicial(
            q, k1, k, v1, v, short_window=w1, long_window=long_window, scale=scaling
        )
    if (
        short
        and simplicial_kernel == "virtual"
        and shared_gradient_dtype != torch.float32
        and not dynamic_length
        and w1 > 1
    ):
        raise ValueError("wide shared gradient accumulation requires the joint or key_owned kernel")
    return _JointAttention.apply(
        q,
        k1,
        k,
        v1,
        v,
        _short_slots(w1) if short else 1,
        w1,
        window,
        scaling,
        dynamic_length,
        shared_gradient_dtype,
        doc_id,
    )


def tilelang_decode(
    q, k, v, *, scaling, short=None, lengths=None, query_position=None, long_window=None
):
    """Cached one-token attention using the same TileLang softmax arithmetic."""
    _validate(q, k, v, short)
    if q.shape[1] != 1 or torch.is_grad_enabled():
        raise ValueError("cached TileLang decode requires one token without gradients")
    s = _short_slots(short[0].shape[1]) if short else 1
    bq = 64 // s if short else 64
    key_lower = 0
    if query_position is not None or long_window is not None:
        if (
            short is None
            or lengths is not None
            or type(query_position) is not int
            or query_position < 0
            or type(long_window) is not int
            or long_window < 1
        ):
            raise ValueError("aligned local decode requires a position, window and simplicial history")
        start = max(0, query_position // bq * bq - long_window + 1)
        required = query_position + 1 - start
        if k.shape[1] < required:
            raise ValueError("aligned local decode lacks its masked query-group history")
        k, v = k[:, -required:], v[:, -required:]
        key_lower = max(0, query_position - long_window + 1) - start
    k1, v1 = short if short else (k, v)
    b, _, h, d = q.shape
    cfg = (b, 1, h, k.shape[2], d, s, s, 1, scaling, bq)
    out, _ = _forward_kernel(
        *cfg,
        BN=128 if short else 64,
        decode=True,
        bounded_decode=lengths is not None,
        key_lower=key_lower,
    )(
        *(x.contiguous() for x in (q, k1, k, v1, v)),
        _unused_lengths(q.device) if lengths is None else lengths,
        _dummy_tensor(q.device, torch.int32, (1, 1)),
    )
    return out


# ---------------------------------------------------------------------------
# Native TileLang Sparse / Compressed Attention (SWA, DSA, CSA, HCA)
# ---------------------------------------------------------------------------


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _sparse_tl_forward_kernel(B, N, HQ, HK, D, P, SEL, MODE, RATIO, WINDOW, SCALE, BQ=64, BK=64):
    NK, SN = N + P, T.ceildiv(SEL, BK)

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, NK, HK, D], T.bfloat16),
        V: T.Tensor([B, NK, HK, D], T.bfloat16),
        Selected: T.Tensor([B, N, SEL], T.bool),
        Active: T.Tensor([B, T.ceildiv(N, BQ), SN], T.bool),
        Out: T.Tensor([B, N, HQ, D], T.float32),
        LSE: T.Tensor([B, N, HQ], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, BQ), HQ, B, threads=128) as (bx, h, b):
            q = T.alloc_shared([BQ, D], T.bfloat16)
            k = T.alloc_shared([BK, D], T.bfloat16)
            v = T.alloc_shared([BK, D], T.bfloat16)
            s = T.alloc_fragment([BQ, BK], T.float32)
            p = T.alloc_fragment([BQ, BK], T.bfloat16)
            acc = T.alloc_fragment([BQ, D], T.float32)
            mx = T.alloc_fragment([BQ], T.float32)
            old = T.alloc_fragment([BQ], T.float32)
            block_max = T.alloc_fragment([BQ], T.float32)
            z = T.alloc_fragment([BQ], T.float32)
            block_z = T.alloc_fragment([BQ], T.float32)
            T.copy(Q[b, bx * BQ : (bx + 1) * BQ, h, :], q)
            T.clear(acc)
            # Zero initial max keeps rows with no selected keys in early tiles finite; zero z cancels out.
            T.clear(mx)
            T.clear(z)
            first = T.max(0, bx * BQ - WINDOW + 1) // BK
            if MODE == 1:
                first = 0
            last = T.ceildiv(T.min(N, (bx + 1) * BQ), BK)
            raw_count = last - first
            pool_count = T.ceildiv(T.min(P, ((bx + 1) * BQ) // RATIO), BK)
            for tile in T.serial(raw_count + pool_count):
                pooled = tile >= raw_count
                local = T.if_then_else(pooled, tile - raw_count, first + tile)
                base = T.if_then_else(pooled, N + local * BK, local * BK)
                run = True
                if MODE == 1:
                    run = Active[b, bx, local]
                elif MODE == 2:
                    run = T.if_then_else(pooled, Active[b, bx, T.min(local, SN - 1)], True)
                if run:
                    T.copy(K[b, base : base + BK, h // (HQ // HK), :], k)
                    T.copy(V[b, base : base + BK, h // (HQ // HK), :], v)
                    T.clear(s)
                    T.gemm(q, k, s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i, j in T.Parallel(BQ, BK):
                        qi = bx * BQ + i
                        key = base + j
                        take = qi < N and key < N and key <= qi and key > qi - WINDOW
                        if MODE == 1:
                            take = (
                                qi < N
                                and key < N
                                and key <= qi
                                and Selected[b, T.min(qi, N - 1), T.min(key, SEL - 1)]
                            )
                        elif MODE >= 2:
                            take = qi < N and T.if_then_else(
                                pooled,
                                key < NK and (key - N + 1) * RATIO - 1 <= qi,
                                key < N and key <= qi and key > qi - WINDOW,
                            )
                            if MODE == 2:
                                take = take and T.if_then_else(
                                    pooled,
                                    Selected[b, T.min(qi, N - 1), T.max(0, T.min(key - N, SEL - 1))],
                                    True,
                                )
                        s[i, j] = T.if_then_else(
                            take, s[i, j] * SCALE * 1.4426950408889634, -T.infinity(T.float32)
                        )
                    T.reduce_max(s, block_max, dim=1)
                    T.copy(mx, old)
                    for i in T.Parallel(BQ):
                        mx[i] = T.max(mx[i], block_max[i])
                    for i, j in T.Parallel(BQ, BK):
                        s[i, j] = T.exp2(s[i, j] - mx[i])
                    T.reduce_sum(s, block_z, dim=1)
                    for i in T.Parallel(BQ):
                        z[i] = z[i] * T.exp2(old[i] - mx[i]) + block_z[i]
                    for i, d in T.Parallel(BQ, D):
                        acc[i, d] *= T.exp2(old[i] - mx[i])
                    T.copy(s, p)
                    T.gemm(p, v, acc, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(BQ, D):
                if bx * BQ + i < N:
                    Out[b, bx * BQ + i, h, d] = acc[i, d] / z[i]
            for i in T.Parallel(BQ):
                if bx * BQ + i < N:
                    LSE[b, bx * BQ + i, h] = T.log2(z[i]) + mx[i]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _sparse_tl_backward_kernel(B, N, HQ, HK, D, P, SEL, MODE, RATIO, WINDOW, SCALE, TOPK=32, BQ=64, BK=64):
    NK = N + P
    SN = T.ceildiv(SEL, BK)
    RAW = T.ceildiv(N, BK)

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, NK, HK, D], T.bfloat16),
        V: T.Tensor([B, NK, HK, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        LSE: T.Tensor([B, N, HQ], T.float32),
        Delta: T.Tensor([B, HQ, N], T.float32),
        Selected: T.Tensor([B, N, SEL], T.bool),
        Active: T.Tensor([B, T.ceildiv(N, BQ), SN], T.bool),
        DQ: T.Tensor([B, N, HQ, D], T.float32),
        DK: T.Tensor([B, NK, HK, D], T.float32),
        DV: T.Tensor([B, NK, HK, D], T.float32),
    ):
        with T.Kernel(RAW + T.ceildiv(P, BK), HQ, B, threads=128) as (bx, h, b):
            pooled = bx >= RAW
            local = T.if_then_else(pooled, bx - RAW, bx)
            base = T.if_then_else(pooled, N + local * BK, local * BK)
            k = T.alloc_shared([BK, D], T.bfloat16)
            v = T.alloc_shared([BK, D], T.bfloat16)
            q = T.alloc_shared([BQ, D], T.bfloat16)
            do = T.alloc_shared([BQ, D], T.bfloat16)
            p = T.alloc_fragment([BK, BQ], T.float32)
            dp = T.alloc_fragment([BK, BQ], T.float32)
            pc = T.alloc_fragment([BK, BQ], T.bfloat16)
            ds = T.alloc_shared([BK, BQ], T.bfloat16)
            lse = T.alloc_shared([BQ], T.float32)
            delta = T.alloc_shared([BQ], T.float32)
            dk = T.alloc_fragment([BK, D], T.float32)
            dv = T.alloc_fragment([BK, D], T.float32)
            dq = T.alloc_fragment([BQ, D], T.float32)
            T.copy(K[b, base : base + BK, h // (HQ // HK), :], k)
            T.copy(V[b, base : base + BK, h // (HQ // HK), :], v)
            T.clear(dk)
            T.clear(dv)
            start = T.if_then_else(pooled, ((local * BK + 1) * RATIO - 1) // BQ, base // BQ)
            end = T.if_then_else(
                pooled, T.ceildiv(N, BQ), T.ceildiv(T.min(N, base + BK + WINDOW - 1), BQ)
            )
            if MODE == 1:
                end = T.ceildiv(N, BQ)
            for tile in T.serial(start, end):
                run = True
                if MODE == 1:
                    run = Active[b, tile, local]
                elif MODE == 2:
                    run = T.if_then_else(pooled, Active[b, tile, T.min(local, SN - 1)], True)
                if run:
                    T.copy(Q[b, tile * BQ : (tile + 1) * BQ, h, :], q)
                    T.copy(DO[b, tile * BQ : (tile + 1) * BQ, h, :], do)
                    T.clear(p)
                    T.clear(dp)
                    T.gemm(k, q, p, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(v, do, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(LSE[b, tile * BQ : (tile + 1) * BQ, h], lse)
                    for j in T.Parallel(BQ):
                        delta[j] = T.if_then_else(tile * BQ + j < N, Delta[b, h, tile * BQ + j], 0)
                    for i, j in T.Parallel(BK, BQ):
                        key = base + i
                        qi = tile * BQ + j
                        take = qi < N and key < N and key <= qi and key > qi - WINDOW
                        if MODE == 1:
                            take = (
                                qi < N
                                and key < N
                                and key <= qi
                                and Selected[b, T.min(qi, N - 1), T.min(key, SEL - 1)]
                            )
                        elif MODE >= 2:
                            take = qi < N and T.if_then_else(
                                pooled,
                                key < NK and (key - N + 1) * RATIO - 1 <= qi,
                                key < N and key <= qi and key > qi - WINDOW,
                            )
                            if MODE == 2:
                                take = take and T.if_then_else(
                                    pooled,
                                    Selected[b, T.min(qi, N - 1), T.max(0, T.min(key - N, SEL - 1))],
                                    True,
                                )
                        p[i, j] = T.if_then_else(
                            take, T.exp2(p[i, j] * SCALE * 1.4426950408889634 - lse[j]), 0
                        )
                        pc[i, j] = p[i, j]
                        ds[i, j] = T.if_then_else(
                            qi == 0
                            or (MODE == 0 and WINDOW == 1)
                            or (MODE == 1 and TOPK == 1)
                            or (MODE >= 2 and P == 0 and WINDOW == 1),
                            0,
                            p[i, j] * (dp[i, j] - delta[j]) * SCALE,
                        )
                    T.gemm(pc, do, dv, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(ds, q, dk, policy=T.GemmWarpPolicy.FullRow)
                    T.clear(dq)
                    T.gemm(ds, k, dq, transpose_A=True)
                    for j, d in T.Parallel(BQ, D):
                        if tile * BQ + j < N:
                            T.atomic_add(DQ[b, tile * BQ + j, h, d], dq[j, d])
            for i, d in T.Parallel(BK, D):
                key = base + i
                if key < T.if_then_else(pooled, NK, N):
                    T.atomic_add(DK[b, key, h // (HQ // HK), d], dk[i, d])
                    T.atomic_add(DV[b, key, h // (HQ // HK), d], dv[i, d])

    return main


def _sparse_pool_impl(k, v, logits, bias, ratio):
    b, t, h, d = k.shape
    blocks = t // ratio
    if not blocks:
        return k[:, :0], v[:, :0]
    weights = (logits[:, : blocks * ratio].reshape(b, blocks, ratio, h) + bias[None, None]).softmax(2)
    kp = (k[:, : blocks * ratio].reshape(b, blocks, ratio, h, d).float() * weights.unsqueeze(-1)).sum(2).to(k.dtype)
    vp = (v[:, : blocks * ratio].reshape(b, blocks, ratio, h, d).float() * weights.unsqueeze(-1)).sum(2).to(v.dtype)
    return kp, vp


def _sparse_selection(q, key, ratio, topk, compressed):
    """Detached tied native-Q/K indexer returning causal boolean selection [B, N, S]."""
    with torch.no_grad():
        width = min(32, q.shape[-1])
        qi = q.float().mean(2)[..., :width]
        ki = key.float().mean(2)[..., :width]
        scores = torch.matmul(qi, ki.transpose(-1, -2)).mul(width**-0.5).relu()
        query = torch.arange(q.shape[1], device=q.device)
        end = (
            (torch.arange(key.shape[1], device=q.device) + 1) * ratio - 1
            if compressed
            else torch.arange(key.shape[1], device=q.device)
        )
        allowed = end[None, :] <= query[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        count = min(topk, key.shape[1])
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(-1, scores.topk(count, dim=-1).indices, True)
        return selected & allowed[None]


def _sparse_active_tiles(selected, bq=64, bk=64):
    """Lossless union mask: only wholly unused physical tiles are skipped."""
    b, n, s = selected.shape
    padded = F.pad(selected, (0, (-s) % bk, 0, (-n) % bq))
    return padded.reshape(b, (n + bq - 1) // bq, bq, (s + bk - 1) // bk, bk).any(2).any(-1).contiguous()


def _sparse_tl_operands(q, k, v, logits, bias, mode, ratio, topk, selected=None):
    b, n, _, _ = q.shape
    p = n // ratio if mode >= 2 else 0
    if p:
        kp, vp = _sparse_pool_impl(k, v, logits, bias, ratio)
        key = torch.cat((k, kp), 1).contiguous()
        value = torch.cat((v, vp), 1).contiguous()
    else:
        key, value = k.contiguous(), v.contiguous()
    if mode == 1:
        if selected is None or selected.shape != (b, n, n):
            selected = _sparse_selection(q, k, ratio, topk, False)
    elif mode == 2 and p:
        if selected is None or selected.shape != (b, n, p):
            selected = _sparse_selection(q, key[:, n:], ratio, topk, True)
    else:
        selected = torch.zeros((b, n, 1), device=q.device, dtype=torch.bool)
    active = _sparse_active_tiles(selected)
    return key, value, selected.contiguous(), active, p


def _sparse_pool_backward(k, v, logits, bias, ratio, dk, dv):
    """Analytic softmax-pool Jacobian including learned gate logits and position bias."""
    b, n, h, d = k.shape
    blocks = n // ratio
    gl = torch.zeros_like(logits)
    gb = torch.zeros_like(bias)
    gk = dk[:, :n].float().clone()
    gv = dv[:, :n].float().clone()
    if blocks:
        count = blocks * ratio
        w = (logits[:, :count].reshape(b, blocks, ratio, h) + bias[None, None]).softmax(2)
        gkp = dk[:, n:].float().unsqueeze(2)
        gvp = dv[:, n:].float().unsqueeze(2)
        rawk = k[:, :count].reshape(b, blocks, ratio, h, d).float()
        rawv = v[:, :count].reshape(b, blocks, ratio, h, d).float()
        gw = (gkp * rawk + gvp * rawv).sum(-1)
        gz = w * (gw - (w * gw).sum(2, keepdim=True))
        gl[:, :count] = gz.reshape(b, count, h)
        gb = gz.sum((0, 1)).to(bias.dtype)
        gk[:, :count] += (w.unsqueeze(-1) * gkp).reshape(b, count, h, d)
        gv[:, :count] += (w.unsqueeze(-1) * gvp).reshape(b, count, h, d)
    return gk.to(k.dtype), gv.to(v.dtype), gl, gb


@torch.library.custom_op("archlab_sparse::forward", mutates_args=())
def _sparse_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    selected_in: torch.Tensor,
    has_precomputed: bool,
    mode: int,
    ratio: int,
    topk: int,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = selected_in if has_precomputed else None
    key, value, selected, active, p = _sparse_tl_operands(
        q, k, v, logits, bias, mode, ratio, topk, selected=pre
    )
    b, n, h, d = q.shape
    out, lse = _sparse_tl_forward_kernel(
        b, n, h, k.shape[2], d, p, selected.shape[-1], mode, ratio, window, scale
    )(q.contiguous(), key, value, selected, active)
    selected_ret = q.new_empty((0,), dtype=torch.bool) if has_precomputed else selected
    return out.to(q.dtype), selected_ret, lse


@_sparse_forward.register_fake
def _sparse_forward_fake(
    q, k, v, logits, bias, selected_in, has_precomputed, mode, ratio, topk, window, scale
):
    del selected_in, topk, window, scale
    sel = q.shape[1] if mode == 1 else max(1, q.shape[1] // ratio) if mode == 2 else 1
    sel_shape = (0,) if has_precomputed else (q.shape[0], q.shape[1], sel)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        q.new_empty(sel_shape, dtype=torch.bool),
        q.new_empty(q.shape[:3], dtype=torch.float32),
    )


@torch.library.custom_op("archlab_sparse::backward", mutates_args=())
def _sparse_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    gradient: torch.Tensor,
    selected: torch.Tensor,
    mode: int,
    ratio: int,
    topk: int,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key, value, selected, active, p = _sparse_tl_operands(
        q, k, v, logits, bias, mode, ratio, topk, selected
    )
    b, n, h, d = q.shape
    delta = _delta_kernel(b, n, h, D=d)(out.float().contiguous(), gradient.float().contiguous())
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(key, dtype=torch.float32)
    dv = torch.zeros_like(value, dtype=torch.float32)
    _sparse_tl_backward_kernel(
        b, n, h, k.shape[2], d, p, selected.shape[-1], mode, ratio, window, scale, TOPK=topk
    )(q.contiguous(), key, value, gradient.to(torch.bfloat16).contiguous(), lse, delta, selected, active, dq, dk, dv)
    dk, dv = dk.to(k.dtype), dv.to(v.dtype)
    if mode >= 2:
        dk, dv, gl, gb = _sparse_pool_backward(k, v, logits, bias, ratio, dk, dv)
    else:
        gl, gb = torch.zeros_like(logits), torch.zeros_like(bias)
    return dq.to(q.dtype), dk, dv, gl, gb


@_sparse_backward.register_fake
def _sparse_backward_fake(
    q, k, v, logits, bias, out, lse, gradient, selected, mode, ratio, topk, window, scale
):
    return tuple(torch.empty_like(x) for x in (q, k, v, logits, bias))


def _sparse_setup_context(ctx, inputs, output):
    sel_saved = inputs[5] if bool(inputs[6]) else output[1]
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], output[0], sel_saved, output[2])
    ctx.cfg = inputs[7:]
    ctx.mark_non_differentiable(output[1], output[2])


def _sparse_autograd(ctx, gradient, _unused_sel_grad, _unused_lse_grad):
    q, k, v, logits, bias, out, selected, lse = ctx.saved_tensors
    grads = _sparse_backward(q, k, v, logits, bias, out, lse, gradient.contiguous(), selected, *ctx.cfg)
    return (*grads, None, None, None, None, None, None, None)


_sparse_forward.register_autograd(_sparse_autograd, setup_context=_sparse_setup_context)


class NativeSparseConversion(torch.nn.Module):
    """Native-head attention-only SWA/DSA/CSA/HCA TileLang conversion with optional shared indexer reuse."""

    def __init__(
        self,
        hidden_size: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        variant: str,
        *,
        compression_ratio: int = 128,
        sparse_topk: int = 32,
        local_window: int = 64,
        device=None,
    ):
        super().__init__()
        if variant not in _SPARSE_MODES:
            raise ValueError("variant must be swa/dsa/csa/hca")
        if query_heads % kv_heads or min(hidden_size, head_dim, compression_ratio, sparse_topk, local_window) < 1:
            raise ValueError("invalid sparse conversion geometry")
        self.variant = variant
        self.mode = _SPARSE_MODES[variant]
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.compression_ratio = compression_ratio
        self.sparse_topk = sparse_topk
        self.local_window = local_window
        if self.mode >= 2:
            self.pool_gate = torch.nn.Parameter(
                torch.zeros(kv_heads, hidden_size, device=device, dtype=torch.float32)
            )
            self.pool_position_bias = torch.nn.Parameter(
                torch.zeros(compression_ratio, kv_heads, device=device, dtype=torch.float32)
            )
        else:
            self.register_parameter("pool_gate", None)
            self.register_parameter("pool_position_bias", None)

    def prepare(self, hidden: torch.Tensor) -> torch.Tensor | None:
        if self.pool_gate is None:
            return None
        return F.linear(hidden, self.pool_gate.to(hidden.dtype)).float()

    def reduce(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pool_logits: torch.Tensor | None = None,
        *,
        scaling: float | None = None,
        precomputed_selected: torch.Tensor | None = None,
        return_selected: bool = False,
    ):
        if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
            raise ValueError("expected native BTHD Q/K/V with K and V shapes equal")
        if q.shape[2] != self.query_heads or k.shape[2] != self.kv_heads or q.shape[-1] != self.head_dim:
            raise ValueError("head geometry differs from conversion")
        if q.shape[-1] not in (64, 128) or not q.is_cuda or any(
            x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, v)
        ):
            raise ValueError("sparse TileLang attention requires CUDA BF16 native head_dim in {64, 128}")
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("sparse TileLang backward uses FP32 shared-gradient atomics")
        scale = float(self.head_dim**-0.5 if scaling is None else scaling)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("attention scale must be finite and positive")
        if self.mode == 0 and not return_selected:
            if torch.compiler.is_compiling():
                result = compiled_tilelang_attention(
                    q, k, v, scaling=scale, long_window=self.local_window
                )
            else:
                result = tilelang_attention(
                    q, k, v, scaling=scale, long_window=self.local_window, normal_kernel="gqa"
                )
            return result.to(q.dtype)
        if self.mode >= 2:
            if pool_logits is None or pool_logits.shape != (*q.shape[:2], self.kv_heads):
                raise ValueError("prepare(hidden) logits are required for compression")
            logits = pool_logits
            bias = self.pool_position_bias
        else:
            logits = q.new_empty((0,), dtype=torch.float32)
            bias = logits
        has_pre = precomputed_selected is not None
        sel_in = (
            precomputed_selected.contiguous()
            if has_pre
            else _dummy_tensor(q.device, torch.bool, (1, 1, 1))
        )
        out, selected, _lse = _sparse_forward(
            q, k, v, logits, bias, sel_in, has_pre,
            self.mode, self.compression_ratio, self.sparse_topk, self.local_window, scale,
        )
        if return_selected:
            return out, (precomputed_selected if has_pre else selected)
        return out

    def metadata(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "backend": "TileLang 0.1.15 native sparse attention",
            "native_kv_heads": self.kv_heads,
            "native_k_equals_v": False,
            "compression_ratio": self.compression_ratio,
            "sparse_topk": self.sparse_topk,
            "local_window": self.local_window,
            "pooling": "softmax-gated disjoint complete blocks; zero logits initialize mean pooling" if self.mode >= 2 else None,
            "selection": "detached tied native-Q/K indexer (reusable across loop visits/layers)" if self.mode in (1, 2) else None,
            "normalization": "single joint softmax over raw and compressed keys",
            "backward": "native TileLang Q/K/V backward; analytic eager ATen pool-logit and position-bias derivatives",
            "selector_backend": "eager ATen; no attention fallback",
            "physical_sparsity": "64x64 query/key union tile skipping; useful pair FLOPs exclude inactive and padded pairs",
            "new_parameters": sum(p.numel() for p in self.parameters()),
            "ffn_compensation_parameters": 0,
        }


def qualify_attention(
    *,
    windows=(1, 2, 3, 4, 8, 16),
    seed=53,
    progress=None,
    simplicial_kernel="key_owned",
    include_sparse=True,
    include_inkling2=True,
):
    """Verify forward outputs and input gradients across normal, simplicial, Flash-GQA rel+sink, and sparse."""
    torch.manual_seed(seed)
    cases = [
        ("normal", 1, 1, 1, "gqa", 128, False),
        ("normal", 1, 5, 37, "gqa", 128, False),
        ("normal", 1, 5, 37, "shared", 128, False),
        ("simplicial", 1, 1, 17, "gqa", 128, False),
        ("normal", 1, 32, 128, "gqa", 64, True),
        ("simplicial", 4, 32, 67, "gqa", 64, True),
    ]
    cases.extend(("simplicial", w, 67, 67, "gqa", 128, False) for w in windows)
    report = []

    def _rel(got, want):
        return float(
            (got.detach().float() - want.detach().float()).norm()
            / want.detach().float().norm().clamp_min(1e-6)
        )

    for variant, short_window, long_window, n, normal_kernel, dim, use_doc in cases:
        xs = [
            torch.randn(1, n, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for heads in (8, 2, 2, 2, 2)
        ]
        q, k1, k2, v1, v2 = xs
        doc_id = (torch.arange(n, device="cuda", dtype=torch.int32)[None] // 19) if use_doc else None
        fp = [x.float() for x in xs]
        if variant == "normal":
            expected = reference_normal(fp[0], fp[2], fp[4], long_window, scale=0.1, doc_id=doc_id)
        else:
            expected = reference_simplicial(*fp, short_window, long_window, scale=0.1, doc_id=doc_id)
        dy = torch.randn_like(expected)
        ref_grads = torch.autograd.grad(expected, xs, dy, allow_unused=True)
        actual = tilelang_attention(
            q,
            k2,
            v2,
            scaling=0.1,
            long_window=long_window,
            short=(k1, v1) if variant == "simplicial" else None,
            short_window=short_window,
            normal_kernel=normal_kernel,
            simplicial_kernel=simplicial_kernel,
            shared_gradient_dtype=torch.float64 if variant == "simplicial" else torch.float32,
            doc_id=doc_id,
        )
        grads = torch.autograd.grad(actual, xs, dy, allow_unused=True)
        errors = []
        for got, want in zip(grads, ref_grads, strict=True):
            if want is None:
                if got is not None:
                    raise AssertionError("ordinary attention used a short-branch input")
                errors.append(None)
            else:
                if got is None or not torch.isfinite(got).all():
                    raise AssertionError("attention produced missing or nonfinite gradient")
                errors.append(_rel(got, want))
        fwd_err = _rel(actual, expected)
        row = {
            "variant": variant,
            "short_window": short_window,
            "long_window": long_window,
            "sequence": n,
            "head_dim": dim,
            "doc_id": use_doc,
            "normal_kernel": normal_kernel,
            "simplicial_kernel": simplicial_kernel if variant == "simplicial" else None,
            "forward_relative_l2": fwd_err,
            "gradient_relative_l2": errors,
        }
        if fwd_err >= 0.005 or any(e is not None and e >= 0.01 for e in errors):
            raise AssertionError(row)
        report.append(row)
        if progress is not None:
            progress(row)

    if include_inkling2:
        q = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        qr = torch.randn(1, 128, 8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        rp = torch.randn(16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
        sinks = torch.randn(1, 128, 8, device="cuda", dtype=torch.float32, requires_grad=True)
        out = inkling2_attention(q, k, v, sinks, 64, 0.1, qr=qr, rproj=rp)
        dy = torch.randn_like(out)
        gs = torch.autograd.grad(out, (q, k, v, qr, rp, sinks), dy)
        ref_out, _ = _ink2_attn_ref_fwd(q, k, v, (qr @ rp.to(qr.dtype)).transpose(1, 2), sinks, 64, 0.1)
        ref_gs = torch.autograd.grad(ref_out, (q, k, v, qr, rp, sinks), dy)
        fwd_err = _rel(out, ref_out)
        g_errs = [_rel(g, r) for g, r in zip(gs, ref_gs, strict=True)]
        if fwd_err >= 0.01 or any(e >= 0.03 for e in g_errs):
            raise AssertionError({"variant": "inkling2_rel", "fwd": fwd_err, "grads": g_errs})
        report.append({"variant": "inkling2_rel", "forward_relative_l2": fwd_err, "gradient_relative_l2": g_errs})

    if include_sparse:
        for mode_name in ("swa", "dsa", "csa", "hca"):
            conv = NativeSparseConversion(
                128, 8, 2, 128, mode_name, compression_ratio=4, sparse_topk=16, local_window=32, device="cuda"
            )
            h = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            q = torch.randn(1, 64, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 64, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 64, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            pl = conv.prepare(h)
            out = conv.reduce(q, k, v, pl, scaling=0.1)
            gs = torch.autograd.grad(out.float().sum(), [t for t in (q, k, v, pl) if t is not None])
            if not torch.isfinite(out).all() or any(not torch.isfinite(g).all() for g in gs):
                raise AssertionError(f"sparse {mode_name} produced nonfinite output/grad")
            report.append({"variant": f"sparse_{mode_name}", "ok": True})

    return report


__all__ = [
    "MAX_SHORT_WINDOW",
    "NativeSparseConversion",
    "_FAST_MATH",
    "_FastGQAAttention",
    "_JOINT_PASS_CFG",
    "_SPARSE_MODES",
    "_compute_doc_tile_bounds",
    "_fast_delta_bf16_kernel",
    "_fast_gqa_fwd_op",
    "_inkling2_attn_op",
    "_inkling2_rel_attn_op",
    "_pack_doc_id",
    "_score_scale",
    "_short_slots",
    "_simplicial_tile_config",
    "_sparse_forward",
    "_train_short_slots",
    "_use_tcgen05_gqa",
    "compiled_tilelang_attention",
    "gqa_attention",
    "inkling2_attention",
    "inkling2_decode_attention",
    "inkling2_sparse_attention",
    "merge_lse_partials_with_sink",
    "normal_attention_forward",
    "qualify_attention",
    "reference_normal",
    "reference_simplicial",
    "tilelang_attention",
    "tilelang_decode",
    "validate_inputs",
]
