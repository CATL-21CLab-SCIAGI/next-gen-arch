"""GQA-native Triadic GDN, scalar GDN, KDA, and Conv4+Norm TileLang kernels + FP64/FP32 references.

Supports both equal-head (HQ == HK) and grouped-query (HQ % HK == 0) geometries natively for
GDN / Triadic-GDN without repeating K, V, K2, g, beta, triangular chunk inverses, or (E*D x D)
recurrent states across query heads within a KV group. Tensor layout is [batch, sequence, heads, dim]
with head_dim in {64, 128}, feature_dim E in {1, 2, 4, 8, 12, 16, 32}, and optional doc_id boundary resets.
"""
# Note: Do NOT enable ``from __future__ import annotations`` because ``@T.prim_func``
# evaluates closure tensor shape expressions in parameter annotations at runtime.

import hashlib
import math

import tilelang
import tilelang.language as T
import torch
from torch import nn
from torch.nn import functional as F

CHUNK = 64
DIM = 128
_KDA_SUBTILE = 16
SUPPORTED_FEATURE_DIMS = (1, 2, 4, 8, 12, 16, 32)
_FAST_MATH = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}


def _validate(q, k, v, k2, q2, g, beta):
    if q.ndim != 4 or min(q.shape) < 1:
        raise ValueError("q must be nonempty [batch, sequence, query_heads, key_dim]")
    batch, length, hq, dim = q.shape
    if k.ndim != 4 or v.ndim != 4 or k.shape[:2] != (batch, length) or v.shape[:3] != k.shape[:3]:
        raise ValueError("k/v must share batch/sequence and kv_heads")
    hk = k.shape[2]
    if hk < 1 or hq % hk != 0 or k.shape[-1] != dim:
        raise ValueError("q/k must have compatible grouped-query heads and matching key_dim")
    if k2.ndim != 4 or k2.shape[:3] != (batch, length, hk) or k2.shape[-1] < 1:
        raise ValueError("k2 must be [batch, sequence, kv_heads, feature_dim]")
    e = k2.shape[-1]
    if q2.shape != (batch, length, hq, e) or g.shape != (batch, length, hk, e) or beta.shape != (batch, length, hk):
        raise ValueError("q2 must match [B,T,HQ,E], g [B,T,HK,E], and beta [B,T,HK]")
    if any(t.device != q.device or not t.is_floating_point() for t in (q, k, v, k2, q2, g, beta)):
        raise ValueError("all inputs must be floating tensors on one device")


def triadic_gdn_reference(q, k, v, k2, q2, g, beta, *, scale=None, doc_id=None):
    """Direct per-token slice recurrence, preserving FP64 inputs and supporting GQA + optional doc_id."""
    _validate(q, k, v, k2, q2, g, beta)
    batch, length, hq, dim = q.shape
    hk = k.shape[2]
    groups = hq // hk
    dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (q, k, v, k2, q2, g, beta))
        else torch.float32
    )
    output_dtype = q.dtype
    q, k, v, k2, q2, g, beta = [t.to(dtype) for t in (q, k, v, k2, q2, g, beta)]
    multiplier = dim**-0.5 if scale is None else float(scale)
    if not math.isfinite(multiplier):
        raise ValueError("read scale must be finite")
    if doc_id is not None and (doc_id.ndim != 2 or doc_id.shape != (batch, length) or doc_id.device != q.device):
        raise ValueError("doc_id must match [batch, sequence] on query device")
    state = q.new_zeros(batch, hk, k2.shape[-1], dim, v.shape[-1])
    outputs = []
    for index in range(length):
        if doc_id is not None and index > 0:
            keep = (doc_id[:, index] == doc_id[:, index - 1]).to(dtype)[:, None, None, None, None]
            state = state * keep
        state = state * g[:, index].exp()[..., None, None]
        predicted = torch.einsum("bhd,bhedv,bhe->bhv", k[:, index], state, k2[:, index])
        residual = v[:, index] - predicted
        state = state + torch.einsum(
            "bh,bhe,bhd,bhv->bhedv", beta[:, index], k2[:, index], k[:, index], residual
        )
        qg = q[:, index].view(batch, hk, groups, dim)
        q2g = q2[:, index].view(batch, hk, groups, k2.shape[-1])
        out = multiplier * torch.einsum("bhgd,bhedv,bhge->bhgv", qg, state, q2g).reshape(
            batch, hq, v.shape[-1]
        )
        outputs.append(out)
    return torch.stack(outputs, dim=1).to(output_dtype)


def triadic_gdn_step(q, k, v, k2, q2, g, beta, state, *, scale=None):
    """Single-token recurrent decode step with O(1) KV-group state [B, HK, E, D, V]."""
    squeeze_seq = q.ndim == 4
    if squeeze_seq:
        if q.shape[1] != 1:
            raise ValueError("triadic_gdn_step expects sequence length 1")
        q_t, k_t, v_t, k2_t, q2_t, g_t, beta_t = (t[:, 0] for t in (q, k, v, k2, q2, g, beta))
    else:
        q_t, k_t, v_t, k2_t, q2_t, g_t, beta_t = q, k, v, k2, q2, g, beta
    batch, hq, dim = q_t.shape
    hk = k_t.shape[1]
    groups = hq // hk
    e = k2_t.shape[-1]
    multiplier = dim**-0.5 if scale is None else float(scale)
    qf, kf, vf = q_t.float(), k_t.float(), v_t.float()
    k2f, q2f, gf, betaf = k2_t.float(), q2_t.float(), g_t.float(), beta_t.float()
    if state is None:
        state = qf.new_zeros(batch, hk, e, dim, vf.shape[-1])
    next_state = state * gf.exp()[..., None, None]
    predicted = torch.einsum("bhd,bhedv,bhe->bhv", kf, next_state, k2f)
    residual = vf - predicted
    next_state = next_state + torch.einsum("bh,bhe,bhd,bhv->bhedv", betaf, k2f, kf, residual)
    out = multiplier * torch.einsum(
        "bhgd,bhedv,bhge->bhgv",
        qf.view(batch, hk, groups, dim),
        next_state,
        q2f.view(batch, hk, groups, e),
    ).reshape(batch, hq, vf.shape[-1])
    out = out.to(v.dtype)
    return (out.unsqueeze(1) if squeeze_seq else out), next_state


def causal_conv(x, weight, act_channels):
    """Depthwise causal convolution over [B,T,C]; SiLU on the first act_channels."""
    if x.ndim != 3 or weight.ndim != 2 or weight.shape[0] != x.shape[-1]:
        raise ValueError("convolution needs [B,T,C] inputs and [C,W] weights")
    if not 0 <= act_channels <= x.shape[-1] or weight.shape[1] < 1:
        raise ValueError("invalid activation channels or convolution width")
    padded = F.pad(x.transpose(1, 2), (weight.shape[1] - 1, 0))
    mixed = F.conv1d(padded, weight.unsqueeze(1), groups=x.shape[-1]).transpose(1, 2)
    return torch.cat((F.silu(mixed[..., :act_channels]), mixed[..., act_channels:]), -1)


def _geometry(features: int) -> tuple[int, int]:
    """Column tile VB and pipeline depth within GPU shared memory for E up to 32."""
    if features <= 8:
        return 16, 2
    return 8, 1


@tilelang.jit(pass_configs=_FAST_MATH)
def _prepare_a_kernel(B, HK, E, D=128):
    N = T.dynamic("tokens")
    C = CHUNK

    @T.prim_func
    def main(
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        K2: T.Tensor([B, HK, N, E], T.float32),
        GC: T.Tensor([B, HK, N, E], T.float32),
        BETA: T.Tensor([B, HK, N], T.float32),
        A_OUT: T.Tensor([B, HK, N, C], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, C), HK, B, threads=128) as (n, hk, b):
            rows = n * C
            k = T.alloc_shared([C, D], T.bfloat16)
            k2 = T.alloc_shared([C, E], T.float32)
            gc = T.alloc_shared([C, E], T.float32)
            beta = T.alloc_shared([C], T.float32)
            p = T.alloc_fragment([C, C], T.float32)
            m = T.alloc_fragment([C, C], T.float32)
            lower = T.alloc_shared([C, C], T.float32)
            inverse = T.alloc_shared([C, C], T.bfloat16)
            column = T.alloc_local([C], T.float32)
            T.copy(K[b, rows : rows + C, hk, :], k)
            T.copy(K2[b, hk, rows : rows + C, :], k2)
            T.copy(GC[b, hk, rows : rows + C, :], gc)
            T.copy(BETA[b, hk, rows : rows + C], beta)
            T.gemm(k, k, p, transpose_B=True, clear_accum=True)
            T.clear(m)
            for e in T.serial(E):
                for t, s in T.Parallel(C, C):
                    decay = T.exp(T.min(gc[t, e] - gc[s, e], 0))
                    m[t, s] += k2[t, e] * k2[s, e] * decay
            for t, s in T.Parallel(C, C):
                lower[t, s] = T.if_then_else(t > s, beta[t] * p[t, s] * m[t, s], 0)
            j = T.get_thread_binding()
            if j < C:
                for i in T.unroll(C):
                    column[i] = T.if_then_else(i == j, 1.0, 0.0)
                    for r in T.unroll(C):
                        if r < i:
                            column[i] -= lower[i, r] * column[r]
                for i in T.unroll(C):
                    inverse[i, j] = column[i]
            T.copy(inverse, A_OUT[b, hk, rows : rows + C, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _prepare_pm_kernel(B, HQ, HK, E, D=128):
    N = T.dynamic("tokens")
    C = CHUNK
    G = HQ // HK

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        K2: T.Tensor([B, HK, N, E], T.float32),
        Q2: T.Tensor([B, HQ, N, E], T.float32),
        GC: T.Tensor([B, HK, N, E], T.float32),
        PM_OUT: T.Tensor([B, HQ, N, C], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, C), HQ, B, threads=128) as (n, h, b):
            rows = n * C
            hk = h // G
            k = T.alloc_shared([C, D], T.bfloat16)
            q = T.alloc_shared([C, D], T.bfloat16)
            k2 = T.alloc_shared([C, E], T.float32)
            q2 = T.alloc_shared([C, E], T.float32)
            gc = T.alloc_shared([C, E], T.float32)
            pq = T.alloc_fragment([C, C], T.float32)
            mp = T.alloc_fragment([C, C], T.float32)
            T.copy(K[b, rows : rows + C, hk, :], k)
            T.copy(Q[b, rows : rows + C, h, :], q)
            T.copy(K2[b, hk, rows : rows + C, :], k2)
            T.copy(Q2[b, h, rows : rows + C, :], q2)
            T.copy(GC[b, hk, rows : rows + C, :], gc)
            T.gemm(q, k, pq, transpose_B=True, clear_accum=True)
            T.clear(mp)
            for e in T.serial(E):
                for t, s in T.Parallel(C, C):
                    mp[t, s] += q2[t, e] * k2[s, e] * T.exp(T.min(gc[t, e] - gc[s, e], 0))
            for t, s in T.Parallel(C, C):
                pq[t, s] = T.if_then_else(t >= s, pq[t, s] * mp[t, s], 0)
            T.copy(pq, PM_OUT[b, h, rows : rows + C, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _forward_scan_kernel(B, HK, E, VB, stages, D=128):
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D
    stream = E > 16
    M_SLOTS = 8 if stream else E
    W_SLOTS = 1 if stream else E

    @T.prim_func
    def main(
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        V: T.Tensor([B, N, HK, D], T.bfloat16),
        CA: T.Tensor([B, HK, N, E], T.float32),
        CC: T.Tensor([B, HK, N, E], T.float32),
        BETA: T.Tensor([B, HK, N], T.float32),
        DECAY: T.Tensor([B, HK, NC, E], T.float32),
        A: T.Tensor([B, HK, N, C], T.bfloat16),
        STATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        W_OUT: T.Tensor([B, N, HK, D], T.bfloat16),
        U_OUT: T.Tensor([B, N, HK, D], T.bfloat16),
    ):
        with T.Kernel(D // VB, HK, B, threads=128) as (vb, hk, b):
            state = T.alloc_shared([E, D, VB], T.float32)
            mirror = T.alloc_shared([M_SLOTS, D, VB], T.bfloat16)
            k = T.alloc_shared([C, D], T.bfloat16)
            v = T.alloc_shared([C, VB], T.bfloat16)
            a = T.alloc_shared([C, C], T.bfloat16)
            ca = T.alloc_shared([C, E], T.float32)
            cc = T.alloc_shared([C, E], T.float32)
            beta = T.alloc_shared([C], T.float32)
            decay = T.alloc_shared([E], T.float32)
            x = T.alloc_shared([C, VB], T.bfloat16)
            writes = T.alloc_shared([W_SLOTS, C, VB], T.bfloat16)
            w = T.alloc_fragment([C, VB], T.float32)
            y = T.alloc_fragment([C, VB], T.float32)
            u = T.alloc_fragment([C, VB], T.float32)
            s_frag = T.alloc_fragment([D, VB], T.float32)
            update = T.alloc_fragment([D, VB], T.float32)
            T.clear(state)
            for n in T.Pipelined(NC, num_stages=stages):
                rows = n * C
                T.copy(K[b, rows : rows + C, hk, :], k)
                T.copy(V[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB], v)
                T.copy(A[b, hk, rows : rows + C, :], a)
                T.copy(CA[b, hk, rows : rows + C, :], ca)
                T.copy(CC[b, hk, rows : rows + C, :], cc)
                T.copy(BETA[b, hk, rows : rows + C], beta)
                T.copy(DECAY[b, hk, n, :], decay)
                if not stream:
                    T.copy(state, mirror)
                    for e_s in T.serial(E):
                        T.copy(
                            mirror[e_s, :, :],
                            STATES[b, n, hk, e_s * D : (e_s + 1) * D, vb * VB : (vb + 1) * VB],
                        )
                T.copy(v, w)
                for e in T.serial(E):
                    if stream:
                        slot = e % 8
                        T.copy(state[e, :, :], s_frag)
                        T.copy(s_frag, STATES[b, n, hk, e * D : (e + 1) * D, vb * VB : (vb + 1) * VB])
                        T.copy(s_frag, mirror[slot, :, :])
                        T.gemm(k, mirror[slot, :, :], y, clear_accum=True)
                    else:
                        T.gemm(k, mirror[e, :, :], y, clear_accum=True)
                    for t, j in T.Parallel(C, VB):
                        w[t, j] -= ca[t, e] * y[t, j]
                T.copy(w, W_OUT[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB])
                for t, j in T.Parallel(C, VB):
                    x[t, j] = beta[t] * w[t, j]
                T.gemm(a, x, u, clear_accum=True)
                T.copy(u, U_OUT[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB])
                if not stream:
                    for e, t, j in T.Parallel(E, C, VB):
                        writes[e, t, j] = cc[t, e] * u[t, j]
                for e in T.serial(E):
                    if stream:
                        for t, j in T.Parallel(C, VB):
                            writes[0, t, j] = cc[t, e] * u[t, j]
                        T.gemm(k, writes[0, :, :], update, transpose_A=True, clear_accum=True)
                    else:
                        T.gemm(k, writes[e, :, :], update, transpose_A=True, clear_accum=True)
                    for d, j in T.Parallel(D, VB):
                        state[e, d, j] = decay[e] * state[e, d, j] + update[d, j]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _output_kernel(B, HQ, HK, E, scale, D=128):
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D
    G = HQ // HK

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        CB: T.Tensor([B, HQ, N, E], T.float32),
        PM: T.Tensor([B, HQ, N, C], T.bfloat16),
        U: T.Tensor([B, N, HK, D], T.bfloat16),
        STATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        OUT: T.Tensor([B, N, HQ, D], T.bfloat16),
    ):
        with T.Kernel(NC, HQ, B, threads=128) as (n, h, b):
            rows = n * C
            hk = h // G
            q = T.alloc_shared([C, D], T.bfloat16)
            read = T.alloc_shared([C, D], T.bfloat16)
            s = T.alloc_shared([D, D], T.bfloat16)
            pm = T.alloc_shared([C, C], T.bfloat16)
            u = T.alloc_shared([C, D], T.bfloat16)
            cb = T.alloc_shared([C, E], T.float32)
            out = T.alloc_fragment([C, D], T.float32)
            T.copy(Q[b, rows : rows + C, h, :], q)
            T.copy(PM[b, h, rows : rows + C, :], pm)
            T.copy(U[b, rows : rows + C, hk, :], u)
            T.copy(CB[b, h, rows : rows + C, :], cb)
            T.gemm(pm, u, out, clear_accum=True)
            for e in T.Pipelined(E, num_stages=2):
                T.copy(STATES[b, n, hk, e * D : (e + 1) * D, :], s)
                for t, d in T.Parallel(C, D):
                    read[t, d] = cb[t, e] * q[t, d]
                T.gemm(read, s, out)
            for t, d in T.Parallel(C, D):
                out[t, d] *= scale
            T.copy(out, OUT[b, rows : rows + C, h, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _query_backward_kernel(B, HQ, HK, E, scale, D=128):
    """Chunk-parallel HQ-head derivatives (DQ, DQ2, DCB) and per-head query contributions to K/K2/GC."""
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D
    G = HQ // HK

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        U: T.Tensor([B, N, HK, D], T.bfloat16),
        CB: T.Tensor([B, HQ, N, E], T.float32),
        K2: T.Tensor([B, HK, N, E], T.float32),
        Q2: T.Tensor([B, HQ, N, E], T.float32),
        GC: T.Tensor([B, HK, N, E], T.float32),
        STATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        DQ: T.Tensor([B, N, HQ, D], T.float32),
        DCB: T.Tensor([B, HQ, N, E], T.float32),
        DQ2: T.Tensor([B, HQ, N, E], T.float32),
        DK_QH: T.Tensor([B, N, HQ, D], T.float32),
        DK2_QH: T.Tensor([B, HQ, N, E], T.float32),
        DGC_QH: T.Tensor([B, HQ, N, E], T.float32),
    ):
        with T.Kernel(NC, HQ, B, threads=128) as (n, h, b):
            rows = n * C
            hk = h // G
            q = T.alloc_shared([C, D], T.bfloat16)
            k = T.alloc_shared([C, D], T.bfloat16)
            do = T.alloc_shared([C, D], T.bfloat16)
            u = T.alloc_shared([C, D], T.bfloat16)
            s = T.alloc_shared([D, D], T.bfloat16)
            cb = T.alloc_shared([C, E], T.float32)
            k2 = T.alloc_shared([C, E], T.float32)
            q2 = T.alloc_shared([C, E], T.float32)
            gc = T.alloc_shared([C, E], T.float32)
            pq = T.alloc_shared([C, C], T.float32)
            dpm = T.alloc_shared([C, C], T.float32)
            square = T.alloc_shared([C, C], T.bfloat16)
            y = T.alloc_fragment([C, D], T.float32)
            product = T.alloc_fragment([C, D], T.float32)
            dq = T.alloc_fragment([C, D], T.float32)
            dk_q = T.alloc_fragment([C, D], T.float32)
            acc = T.alloc_fragment([C, C], T.float32)
            mp = T.alloc_fragment([C, C], T.float32)
            row = T.alloc_fragment([C], T.float32)
            row2 = T.alloc_fragment([C], T.float32)
            col2 = T.alloc_fragment([C], T.float32)
            T.copy(Q[b, rows : rows + C, h, :], q)
            T.copy(K[b, rows : rows + C, hk, :], k)
            T.copy(DO[b, rows : rows + C, h, :], do)
            T.copy(U[b, rows : rows + C, hk, :], u)
            T.copy(CB[b, h, rows : rows + C, :], cb)
            T.copy(K2[b, hk, rows : rows + C, :], k2)
            T.copy(Q2[b, h, rows : rows + C, :], q2)
            T.copy(GC[b, hk, rows : rows + C, :], gc)
            T.clear(dq)
            for e in T.Pipelined(E, num_stages=2):
                T.copy(STATES[b, n, hk, e * D : (e + 1) * D, :], s)
                T.gemm(do, s, y, transpose_B=True, clear_accum=True)
                for t, d in T.Parallel(C, D):
                    dq[t, d] += scale * cb[t, e] * y[t, d]
                    product[t, d] = q[t, d] * y[t, d]
                T.reduce_sum(product, row, dim=1)
                for t in T.Parallel(C):
                    DCB[b, h, rows + t, e] = scale * row[t]
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, pq)
            T.gemm(do, u, acc, transpose_B=True, clear_accum=True)
            for t, s_idx in T.Parallel(C, C):
                dpm[t, s_idx] = T.if_then_else(t >= s_idx, scale * acc[t, s_idx], 0)
            T.clear(mp)
            for e in T.serial(E):
                for t, s_idx in T.Parallel(C, C):
                    mp[t, s_idx] += q2[t, e] * k2[s_idx, e] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0))
            for t, s_idx in T.Parallel(C, C):
                square[t, s_idx] = dpm[t, s_idx] * mp[t, s_idx]
            T.gemm(square, k, dq)
            T.gemm(square, q, dk_q, transpose_A=True, clear_accum=True)
            T.copy(dq, DQ[b, rows : rows + C, h, :])
            T.copy(dk_q, DK_QH[b, rows : rows + C, h, :])
            for t, s_idx in T.Parallel(C, C):
                dpm[t, s_idx] = dpm[t, s_idx] * pq[t, s_idx]
            for e in T.serial(E):
                for t, s_idx in T.Parallel(C, C):
                    acc[t, s_idx] = dpm[t, s_idx] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0)) * k2[s_idx, e]
                T.reduce_sum(acc, row2, dim=1)
                for s_idx, t in T.Parallel(C, C):
                    acc[s_idx, t] = dpm[t, s_idx] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0)) * q2[t, e]
                T.reduce_sum(acc, col2, dim=1)
                for t in T.Parallel(C):
                    DQ2[b, h, rows + t, e] = row2[t]
                    DK2_QH[b, h, rows + t, e] = col2[t]
                    DGC_QH[b, h, rows + t, e] = q2[t, e] * row2[t] - k2[t, e] * col2[t]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _query_ds_du_kernel(B, HK, HQ, E, scale, D=128):
    """Chunk-parallel GQA reduction of query-side dU and dS injections into HK heads."""
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D
    G = HQ // HK

    if G <= 5 and E <= 16:

        @T.prim_func
        def main_cached(
            Q: T.Tensor([B, N, HQ, D], T.bfloat16),
            DO: T.Tensor([B, N, HQ, D], T.bfloat16),
            CB: T.Tensor([B, HQ, N, E], T.float32),
            PM: T.Tensor([B, HQ, N, C], T.bfloat16),
            DU_QUERY: T.Tensor([B, N, HK, D], T.float32),
            DS_QUERY: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        ):
            with T.Kernel(NC, HK, B, threads=128) as (n, hk, b):
                rows = n * C
                q_grp = T.alloc_shared([G, C, D], T.bfloat16)
                do_grp = T.alloc_shared([G, C, D], T.bfloat16)
                rhs = T.alloc_shared([C, D], T.bfloat16)
                pm = T.alloc_shared([C, C], T.bfloat16)
                cb_grp = T.alloc_shared([G, C, E], T.float32)
                du = T.alloc_fragment([C, D], T.float32)
                ds = T.alloc_fragment([D, D], T.float32)
                T.clear(du)
                for g in T.serial(G):
                    h = hk * G + g
                    T.copy(Q[b, rows : rows + C, h, :], q_grp[g, :, :])
                    T.copy(DO[b, rows : rows + C, h, :], do_grp[g, :, :])
                    T.copy(CB[b, h, rows : rows + C, :], cb_grp[g, :, :])
                    T.copy(PM[b, h, rows : rows + C, :], pm)
                    T.gemm(pm, do_grp[g, :, :], du, transpose_A=True)
                for t, d in T.Parallel(C, D):
                    du[t, d] *= scale
                T.copy(du, DU_QUERY[b, rows : rows + C, hk, :])
                for e in T.serial(E):
                    T.clear(ds)
                    for g in T.serial(G):
                        for t, d in T.Parallel(C, D):
                            rhs[t, d] = scale * cb_grp[g, t, e] * do_grp[g, t, d]
                        T.gemm(q_grp[g, :, :], rhs, ds, transpose_A=True)
                    T.copy(ds, DS_QUERY[b, n, hk, e * D : (e + 1) * D, :])

        return main_cached

    @T.prim_func
    def main_stream(
        Q: T.Tensor([B, N, HQ, D], T.bfloat16),
        DO: T.Tensor([B, N, HQ, D], T.bfloat16),
        CB: T.Tensor([B, HQ, N, E], T.float32),
        PM: T.Tensor([B, HQ, N, C], T.bfloat16),
        DU_QUERY: T.Tensor([B, N, HK, D], T.float32),
        DS_QUERY: T.Tensor([B, NC, HK, R, D], T.bfloat16),
    ):
        with T.Kernel(NC, HK, B, threads=128) as (n, hk, b):
            rows = n * C
            q = T.alloc_shared([C, D], T.bfloat16)
            do = T.alloc_shared([C, D], T.bfloat16)
            rhs = T.alloc_shared([C, D], T.bfloat16)
            pm = T.alloc_shared([C, C], T.bfloat16)
            cb = T.alloc_shared([C, E], T.float32)
            du = T.alloc_fragment([C, D], T.float32)
            ds = T.alloc_fragment([D, D], T.float32)
            T.clear(du)
            for g in T.serial(G):
                h = hk * G + g
                T.copy(PM[b, h, rows : rows + C, :], pm)
                T.copy(DO[b, rows : rows + C, h, :], do)
                T.gemm(pm, do, du, transpose_A=True)
            for t, d in T.Parallel(C, D):
                du[t, d] *= scale
            T.copy(du, DU_QUERY[b, rows : rows + C, hk, :])
            for e in T.serial(E):
                T.clear(ds)
                for g in T.serial(G):
                    h = hk * G + g
                    T.copy(Q[b, rows : rows + C, h, :], q)
                    T.copy(DO[b, rows : rows + C, h, :], do)
                    T.copy(CB[b, h, rows : rows + C, :], cb)
                    for t, d in T.Parallel(C, D):
                        rhs[t, d] = scale * cb[t, e] * do[t, d]
                    T.gemm(q, rhs, ds, transpose_A=True)
                T.copy(ds, DS_QUERY[b, n, hk, e * D : (e + 1) * D, :])

    return main_stream


@tilelang.jit(pass_configs=_FAST_MATH)
def _backward_scan_kernel(B, HK, E, VB, stages, D=128):
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D
    stream = E > 16
    M_SLOTS = 8 if stream else E
    R_SLOTS = 1 if stream else E

    @T.prim_func
    def main(
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        CA: T.Tensor([B, HK, N, E], T.float32),
        CC: T.Tensor([B, HK, N, E], T.float32),
        BETA: T.Tensor([B, HK, N], T.float32),
        DECAY: T.Tensor([B, HK, NC, E], T.float32),
        A: T.Tensor([B, HK, N, C], T.bfloat16),
        DU_QUERY: T.Tensor([B, N, HK, D], T.float32),
        DS_QUERY: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        DSTATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        DU: T.Tensor([B, N, HK, D], T.float32),
        DV: T.Tensor([B, N, HK, D], T.float32),
    ):
        with T.Kernel(D // VB, HK, B, threads=128) as (vb, hk, b):
            dstate = T.alloc_shared([E, D, VB], T.float32)
            mirror = T.alloc_shared([M_SLOTS, D, VB], T.bfloat16)
            k = T.alloc_shared([C, D], T.bfloat16)
            a = T.alloc_shared([C, C], T.bfloat16)
            ca = T.alloc_shared([C, E], T.float32)
            cc = T.alloc_shared([C, E], T.float32)
            beta = T.alloc_shared([C], T.float32)
            decay = T.alloc_shared([E], T.float32)
            du_s = T.alloc_shared([C, VB], T.float32)
            dus = T.alloc_shared([C, VB], T.bfloat16)
            rhs = T.alloc_shared([R_SLOTS, C, VB], T.bfloat16)
            du = T.alloc_fragment([C, VB], T.float32)
            y = T.alloc_fragment([C, VB], T.float32)
            dx = T.alloc_fragment([C, VB], T.float32)
            ds_frag = T.alloc_fragment([D, VB], T.float32)
            ds_q = T.alloc_fragment([D, VB], T.float32)
            update = T.alloc_fragment([D, VB], T.float32)
            T.clear(dstate)
            for step in T.Pipelined(NC, num_stages=stages):
                n = NC - 1 - step
                rows = n * C
                T.copy(K[b, rows : rows + C, hk, :], k)
                T.copy(A[b, hk, rows : rows + C, :], a)
                T.copy(CA[b, hk, rows : rows + C, :], ca)
                T.copy(CC[b, hk, rows : rows + C, :], cc)
                T.copy(BETA[b, hk, rows : rows + C], beta)
                T.copy(DECAY[b, hk, n, :], decay)
                T.copy(DU_QUERY[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB], du_s)
                if not stream:
                    T.copy(dstate, mirror)
                    for e_s in T.serial(E):
                        T.copy(
                            mirror[e_s, :, :],
                            DSTATES[b, n, hk, e_s * D : (e_s + 1) * D, vb * VB : (vb + 1) * VB],
                        )
                T.copy(du_s, du)
                for e in T.serial(E):
                    if stream:
                        slot = e % 8
                        T.copy(dstate[e, :, :], ds_frag)
                        T.copy(ds_frag, DSTATES[b, n, hk, e * D : (e + 1) * D, vb * VB : (vb + 1) * VB])
                        T.copy(ds_frag, mirror[slot, :, :])
                        T.gemm(k, mirror[slot, :, :], y, clear_accum=True)
                    else:
                        T.gemm(k, mirror[e, :, :], y, clear_accum=True)
                    for t, j in T.Parallel(C, VB):
                        du[t, j] += cc[t, e] * y[t, j]
                T.copy(du, DU[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB])
                T.copy(du, dus)
                T.gemm(a, dus, dx, transpose_A=True, clear_accum=True)
                for t, j in T.Parallel(C, VB):
                    dx[t, j] *= beta[t]
                T.copy(dx, DV[b, rows : rows + C, hk, vb * VB : (vb + 1) * VB])
                if not stream:
                    for e, t, j in T.Parallel(E, C, VB):
                        rhs[e, t, j] = -ca[t, e] * dx[t, j]
                for e in T.serial(E):
                    T.copy(DS_QUERY[b, n, hk, e * D : (e + 1) * D, vb * VB : (vb + 1) * VB], ds_q)
                    if stream:
                        for t, j in T.Parallel(C, VB):
                            rhs[0, t, j] = -ca[t, e] * dx[t, j]
                        T.gemm(k, rhs[0, :, :], update, transpose_A=True, clear_accum=True)
                    else:
                        T.gemm(k, rhs[e, :, :], update, transpose_A=True, clear_accum=True)
                    for d, j in T.Parallel(D, VB):
                        dstate[e, d, j] = decay[e] * dstate[e, d, j] + ds_q[d, j] + update[d, j]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _inter_chunk_hk_kernel(B, HK, E, D=128):
    N, NC = T.dynamic("tokens, chunks")
    C, R = CHUNK, E * D

    @T.prim_func
    def main(
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        DV: T.Tensor([B, N, HK, D], T.float32),
        U: T.Tensor([B, N, HK, D], T.bfloat16),
        CA: T.Tensor([B, HK, N, E], T.float32),
        CC: T.Tensor([B, HK, N, E], T.float32),
        STATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        DSTATES: T.Tensor([B, NC, HK, R, D], T.bfloat16),
        DK: T.Tensor([B, N, HK, D], T.float32),
        DCA: T.Tensor([B, HK, N, E], T.float32),
        DCC: T.Tensor([B, HK, N, E], T.float32),
        DDECAY: T.Tensor([B, HK, NC, E], T.float32),
    ):
        with T.Kernel(NC, HK, B, threads=128) as (n, hk, b):
            rows = n * C
            k = T.alloc_shared([C, D], T.bfloat16)
            dv = T.alloc_shared([C, D], T.bfloat16)
            u = T.alloc_shared([C, D], T.bfloat16)
            s = T.alloc_shared([D, D], T.bfloat16)
            ds = T.alloc_shared([D, D], T.bfloat16)
            ca = T.alloc_shared([C, E], T.float32)
            cc = T.alloc_shared([C, E], T.float32)
            y = T.alloc_fragment([C, D], T.float32)
            product = T.alloc_fragment([C, D], T.float32)
            row = T.alloc_fragment([C], T.float32)
            row2 = T.reshape(row, [1, C])
            total = T.alloc_fragment([1], T.float32)
            overlap = T.alloc_fragment([1], T.float32)
            dk = T.alloc_fragment([C, D], T.float32)
            T.copy(K[b, rows : rows + C, hk, :], k)
            T.copy(DV[b, rows : rows + C, hk, :], dv)
            T.copy(U[b, rows : rows + C, hk, :], u)
            T.copy(CA[b, hk, rows : rows + C, :], ca)
            T.copy(CC[b, hk, rows : rows + C, :], cc)
            T.copy(DK[b, rows : rows + C, hk, :], dk)
            for e in T.Pipelined(E, num_stages=2):
                T.copy(STATES[b, n, hk, e * D : (e + 1) * D, :], s)
                T.copy(DSTATES[b, n, hk, e * D : (e + 1) * D, :], ds)
                T.gemm(dv, s, y, transpose_B=True, clear_accum=True)
                for t, d in T.Parallel(C, D):
                    dk[t, d] -= ca[t, e] * y[t, d]
                    product[t, d] = k[t, d] * y[t, d]
                T.reduce_sum(product, row, dim=1)
                for t in T.Parallel(C):
                    DCA[b, hk, rows + t, e] = -row[t]
                T.gemm(u, ds, y, transpose_B=True, clear_accum=True)
                for t, d in T.Parallel(C, D):
                    dk[t, d] += cc[t, e] * y[t, d]
                    product[t, d] = k[t, d] * y[t, d]
                T.reduce_sum(product, row, dim=1)
                for t in T.Parallel(C):
                    DCC[b, hk, rows + t, e] = row[t]
                T.clear(overlap)
                for half in T.serial(D // C):
                    for t, d in T.Parallel(C, D):
                        product[t, d] = (
                            s[half * C + t, d].astype(T.float32)
                            * ds[half * C + t, d].astype(T.float32)
                        )
                    T.reduce_sum(product, row, dim=1)
                    T.reduce_sum(row2, total, dim=1)
                    overlap[0] += total[0]
                DDECAY[b, hk, n, e] = overlap[0]
            T.copy(dk, DK[b, rows : rows + C, hk, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _intra_chunk_hk_kernel(B, HK, E, D=128):
    N = T.dynamic("tokens")
    C = CHUNK

    @T.prim_func
    def main(
        K: T.Tensor([B, N, HK, D], T.bfloat16),
        W: T.Tensor([B, N, HK, D], T.bfloat16),
        DU: T.Tensor([B, N, HK, D], T.float32),
        A: T.Tensor([B, HK, N, C], T.bfloat16),
        K2: T.Tensor([B, HK, N, E], T.float32),
        GC: T.Tensor([B, HK, N, E], T.float32),
        BETA: T.Tensor([B, HK, N], T.float32),
        DK: T.Tensor([B, N, HK, D], T.float32),
        DK2: T.Tensor([B, HK, N, E], T.float32),
        DGC: T.Tensor([B, HK, N, E], T.float32),
        DBETA: T.Tensor([B, HK, N], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, C), HK, B, threads=256) as (n, hk, b):
            rows = n * C
            k = T.alloc_shared([C, D], T.bfloat16)
            x = T.alloc_shared([C, D], T.bfloat16)
            du = T.alloc_shared([C, D], T.bfloat16)
            a = T.alloc_shared([C, C], T.bfloat16)
            square = T.alloc_shared([C, C], T.bfloat16)
            p = T.alloc_shared([C, C], T.float32)
            dl = T.alloc_shared([C, C], T.float32)
            k2 = T.alloc_shared([C, E], T.float32)
            gc = T.alloc_shared([C, E], T.float32)
            beta = T.alloc_shared([C], T.float32)
            dbeta = T.alloc_shared([C], T.float32)
            acc = T.alloc_fragment([C, C], T.float32)
            m = T.alloc_fragment([C, C], T.float32)
            wide = T.alloc_fragment([C, D], T.float32)
            dk = T.alloc_fragment([C, D], T.float32)
            wide_row = T.alloc_fragment([C], T.float32)
            row = T.alloc_fragment([C], T.float32)
            col = T.alloc_fragment([C], T.float32)
            T.copy(K[b, rows : rows + C, hk, :], k)
            T.copy(W[b, rows : rows + C, hk, :], x)
            T.copy(DU[b, rows : rows + C, hk, :], du)
            T.copy(A[b, hk, rows : rows + C, :], a)
            T.copy(K2[b, hk, rows : rows + C, :], k2)
            T.copy(GC[b, hk, rows : rows + C, :], gc)
            T.copy(BETA[b, hk, rows : rows + C], beta)
            T.gemm(k, k, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, p)
            T.gemm(a, du, wide, transpose_A=True, clear_accum=True)
            for t, d in T.Parallel(C, D):
                wide[t, d] = x[t, d] * wide[t, d]
            T.reduce_sum(wide, wide_row, dim=1)
            for t in T.Parallel(C):
                dbeta[t] = wide_row[t]
            for t, d in T.Parallel(C, D):
                x[t, d] = beta[t] * x[t, d]
            T.gemm(du, x, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, square)
            T.gemm(a, square, acc, transpose_A=True, clear_accum=True)
            T.copy(acc, square)
            T.gemm(square, a, acc, transpose_B=True, clear_accum=True)
            for t, s_idx in T.Parallel(C, C):
                dl[t, s_idx] = T.if_then_else(t > s_idx, -acc[t, s_idx], 0)
            T.clear(m)
            for e in T.serial(E):
                for t, s_idx in T.Parallel(C, C):
                    m[t, s_idx] += k2[t, e] * k2[s_idx, e] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0))
            for t, s_idx in T.Parallel(C, C):
                acc[t, s_idx] = dl[t, s_idx] * p[t, s_idx] * m[t, s_idx]
            T.reduce_sum(acc, row, dim=1)
            for t in T.Parallel(C):
                DBETA[b, hk, rows + t] = dbeta[t] + row[t]
            T.copy(DK[b, rows : rows + C, hk, :], dk)
            for t, s_idx in T.Parallel(C, C):
                square[t, s_idx] = dl[t, s_idx] * beta[t] * m[t, s_idx]
            T.gemm(square, k, dk)
            T.gemm(square, k, dk, transpose_A=True)
            T.copy(dk, DK[b, rows : rows + C, hk, :])
            for t, s_idx in T.Parallel(C, C):
                dl[t, s_idx] = dl[t, s_idx] * beta[t] * p[t, s_idx]
            for e in T.serial(E):
                for t, s_idx in T.Parallel(C, C):
                    acc[t, s_idx] = dl[t, s_idx] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0)) * k2[s_idx, e]
                T.reduce_sum(acc, row, dim=1)
                for s_idx, t in T.Parallel(C, C):
                    acc[s_idx, t] = dl[t, s_idx] * T.exp(T.min(gc[t, e] - gc[s_idx, e], 0)) * k2[t, e]
                T.reduce_sum(acc, col, dim=1)
                for t in T.Parallel(C):
                    DK2[b, hk, rows + t, e] = DK2[b, hk, rows + t, e] + row[t] + col[t]
                    DGC[b, hk, rows + t, e] = DGC[b, hk, rows + t, e] + k2[t, e] * (row[t] - col[t])

    return main


def _chunked_delta_forward_impl(q, k, v, k2, q2, gc, beta, ca, cb, cc, decay, scale: float):
    batch, tokens, hq, dim = q.shape
    hk = k.shape[2]
    features = k2.shape[-1]
    block, stages = _geometry(features)
    a = torch.empty(batch, hk, tokens, CHUNK, device=q.device, dtype=torch.bfloat16)
    pm = torch.empty(batch, hq, tokens, CHUNK, device=q.device, dtype=torch.bfloat16)
    _prepare_a_kernel(batch, hk, features, D=dim)(k, k2, gc, beta, a)
    _prepare_pm_kernel(batch, hq, hk, features, D=dim)(q, k, k2, q2, gc, pm)
    states = torch.empty(
        batch, tokens // CHUNK, hk, features * dim, dim, device=q.device, dtype=torch.bfloat16
    )
    w = torch.empty_like(v)
    u = torch.empty_like(v)
    out = torch.empty_like(q)
    _forward_scan_kernel(batch, hk, features, block, stages, D=dim)(
        k, v, ca, cc, beta, decay, a, states, w, u
    )
    _output_kernel(batch, hq, hk, features, scale, D=dim)(q, cb, pm, u, states, out)
    return out, a, pm, states, w, u


def _chunked_delta_backward_impl(
    q, k, k2, q2, gc, beta, ca, cb, cc, decay, a, pm, states, w, u, do, scale: float
):
    batch, tokens, hq, dim = q.shape
    hk = k.shape[2]
    groups = hq // hk
    features = k2.shape[-1]
    block, stages = _geometry(features)
    do = do.to(torch.bfloat16).contiguous()
    dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dcb = torch.empty_like(cb)
    dq2 = torch.empty_like(q2)
    dk_qh = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dk2_qh = torch.empty_like(q2)
    dgc_qh = torch.empty_like(q2)
    _query_backward_kernel(batch, hq, hk, features, scale, D=dim)(
        q, k, do, u, cb, k2, q2, gc, states, dq, dcb, dq2, dk_qh, dk2_qh, dgc_qh
    )
    dk = dk_qh.reshape(batch, tokens, hk, groups, dim).sum(dim=3)
    dk2 = dk2_qh.reshape(batch, hk, groups, tokens, features).sum(dim=2)
    dgc = dgc_qh.reshape(batch, hk, groups, tokens, features).sum(dim=2)
    du_query = torch.empty(k.shape, device=q.device, dtype=torch.float32)
    ds_query = torch.empty(
        batch, tokens // CHUNK, hk, features * dim, dim, device=q.device, dtype=torch.bfloat16
    )
    _query_ds_du_kernel(batch, hk, hq, features, scale, D=dim)(q, do, cb, pm, du_query, ds_query)
    dstates = torch.empty_like(states)
    du = torch.empty(k.shape, device=q.device, dtype=torch.float32)
    dv = torch.empty_like(du)
    _backward_scan_kernel(batch, hk, features, block, stages, D=dim)(
        k, ca, cc, beta, decay, a, du_query, ds_query, dstates, du, dv
    )
    dca = torch.empty_like(ca)
    dcc = torch.empty_like(cc)
    ddecay = torch.empty_like(decay)
    _inter_chunk_hk_kernel(batch, hk, features, D=dim)(
        k, dv, u, ca, cc, states, dstates, dk, dca, dcc, ddecay
    )
    dbeta = torch.empty_like(beta)
    _intra_chunk_hk_kernel(batch, hk, features, D=dim)(
        k, w, du, a, k2, gc, beta, dk, dk2, dgc, dbeta
    )
    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(k.dtype),
        dk2,
        dq2,
        dgc,
        dbeta,
        dca,
        dcb,
        dcc,
        ddecay,
    )


class _ChunkedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, k2, q2, gc, beta, ca, cb, cc, decay, scale):
        out, a, pm, states, w, u = _chunked_delta_forward_impl(
            q, k, v, k2, q2, gc, beta, ca, cb, cc, decay, scale
        )
        ctx.save_for_backward(q, k, k2, q2, gc, beta, ca, cb, cc, decay, a, pm, states, w, u)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, gradient):
        grads = _chunked_delta_backward_impl(*ctx.saved_tensors, gradient, ctx.scale)
        return (*grads, None)


@torch.library.custom_op("archlab::delta_forward", mutates_args=())
def _delta_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    ca: torch.Tensor,
    cb: torch.Tensor,
    cc: torch.Tensor,
    decay: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _chunked_delta_forward_impl(q, k, v, k2, q2, gc, beta, ca, cb, cc, decay, scale)


@_delta_op.register_fake
def _delta_op_fake(q, k, v, k2, q2, gc, beta, ca, cb, cc, decay, scale):
    batch, tokens, hq, dim = q.shape
    hk = k.shape[2]
    features = k2.shape[-1]
    return (
        torch.empty_like(q),
        q.new_empty(batch, hk, tokens, CHUNK, dtype=torch.bfloat16),
        q.new_empty(batch, hq, tokens, CHUNK, dtype=torch.bfloat16),
        q.new_empty(batch, tokens // CHUNK, hk, features * dim, dim, dtype=torch.bfloat16),
        torch.empty_like(v),
        torch.empty_like(v),
    )


@torch.library.custom_op("archlab::delta_backward", mutates_args=())
def _delta_backward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    ca: torch.Tensor,
    cb: torch.Tensor,
    cc: torch.Tensor,
    decay: torch.Tensor,
    a: torch.Tensor,
    pm: torch.Tensor,
    states: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    do: torch.Tensor,
    scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _chunked_delta_backward_impl(
        q, k, k2, q2, gc, beta, ca, cb, cc, decay, a, pm, states, w, u, do, scale
    )


@_delta_backward_op.register_fake
def _delta_backward_fake(q, k, k2, q2, gc, beta, ca, cb, cc, decay, a, pm, states, w, u, do, scale):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(k2, memory_format=torch.contiguous_format),
        torch.empty_like(q2, memory_format=torch.contiguous_format),
        torch.empty_like(gc, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        torch.empty_like(ca, memory_format=torch.contiguous_format),
        torch.empty_like(cb, memory_format=torch.contiguous_format),
        torch.empty_like(cc, memory_format=torch.contiguous_format),
        torch.empty_like(decay, memory_format=torch.contiguous_format),
    )


def _delta_setup_context(ctx, inputs, output):
    q, k, _v, k2, q2, gc, beta, ca, cb, cc, decay, scale = inputs
    _out, a, pm, states, w, u = output
    ctx.save_for_backward(q, k, k2, q2, gc, beta, ca, cb, cc, decay, a, pm, states, w, u)
    ctx.scale = scale
    for extra in output[1:]:
        ctx.mark_non_differentiable(extra)


def _delta_op_autograd(ctx, do, *_unused):
    grads = _delta_backward_op(*ctx.saved_tensors, do.contiguous(), ctx.scale)
    return (*grads, None)


_delta_op.register_autograd(_delta_op_autograd, setup_context=_delta_setup_context)


@torch.library.custom_op("archlab::transpose12_contig", mutates_args=())
def _transpose12_contig_op(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).contiguous()


@_transpose12_contig_op.register_fake
def _transpose12_contig_fake(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).contiguous()


def _transpose12_contig_bwd(ctx, grad: torch.Tensor) -> torch.Tensor:
    return _transpose12_contig_op(grad)


_transpose12_contig_op.register_autograd(
    _transpose12_contig_bwd, setup_context=lambda ctx, inputs, output: None
)


def _prepare_delta_inputs(q, k, v, k2, q2, g, beta, doc_id=None):
    batch, length, hq, dim = q.shape
    hk = k.shape[2]
    groups = hq // hk
    features = k2.shape[-1]
    if dim not in (64, 128) or v.shape[-1] != dim:
        raise ValueError("TileLang delta kernels require D = V in {64, 128}")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("TileLang delta q/k/v must be BF16")
    if any(t.dtype != torch.float32 for t in (k2, q2, g, beta)):
        raise ValueError("TileLang delta second axes, gates and beta must be FP32")
    if not q.is_cuda:
        raise ValueError("TileLang delta kernels require CUDA")
    if doc_id is not None:
        if doc_id.ndim != 2 or doc_id.shape != (batch, length) or doc_id.device != q.device:
            raise ValueError("doc_id must match [batch, sequence] on query device")
        if length > 1:
            doc_reset = torch.zeros((batch, length), device=q.device, dtype=torch.bool)
            doc_reset[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
            g = torch.where(doc_reset[:, :, None, None], g.new_full((), -104.0), g)
    pad = -length % CHUNK
    is_comp = torch.compiler.is_compiling()
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)).contiguous() for t in (q, k, v))
        k2, q2, g = (
            (_transpose12_contig_op(F.pad(t, (0, 0, 0, 0, 0, pad))) if is_comp else F.pad(t, (0, 0, 0, 0, 0, pad)).transpose(1, 2).contiguous())
            for t in (k2, q2, g)
        )
        beta_p = F.pad(beta, (0, 0, 0, pad))
        beta = _transpose12_contig_op(beta_p) if is_comp else beta_p.transpose(1, 2).contiguous()
    else:
        q, k, v = (t.contiguous() for t in (q, k, v))
        k2, q2, g = (
            (_transpose12_contig_op(t) if is_comp else t.transpose(1, 2).contiguous())
            for t in (k2, q2, g)
        )
        beta = _transpose12_contig_op(beta) if is_comp else beta.transpose(1, 2).contiguous()
    tokens = length + pad
    chunks = tokens // CHUNK
    gc_chunks = g.reshape(batch, hk, chunks, CHUNK, features).cumsum(3)
    last = gc_chunks[:, :, :, -1:]
    decay = last[:, :, :, 0].exp().contiguous()
    hk_shape = (batch, hk, tokens, features)
    hq_shape = (batch, hq, tokens, features)
    gc = gc_chunks.reshape(hk_shape).contiguous()
    exp_gc = gc.exp()
    ca = (k2 * exp_gc).contiguous()
    exp_gc_hq = exp_gc.unsqueeze(2).expand(batch, hk, groups, tokens, features).contiguous().reshape(hq_shape)
    cb = (q2 * exp_gc_hq).contiguous()
    cc = (k2 * (last - gc_chunks).exp().reshape(hk_shape)).contiguous()
    return length, q, k, v, k2, q2, gc, beta, ca, cb, cc, decay


def tilelang_triadic_gdn(q, k, v, k2, q2, g, beta, *, scale, doc_id=None):
    """Rows [B, T, H, D] (D in {64, 128}); supports native GQA (HQ % HK == 0) + optional doc_id."""
    length, *prepared = _prepare_delta_inputs(q, k, v, k2, q2, g, beta, doc_id=doc_id)
    out = _ChunkedDelta.apply(*prepared, float(scale))
    return out[:, :length]


def compiled_triadic_gdn(q, k, v, k2, q2, g, beta, *, scale=None, doc_id=None):
    """torch.compile-friendly custom_op wrapper around GQA-native chunked delta."""
    resolved = q.shape[-1] ** -0.5 if scale is None else float(scale)
    length, *prepared = _prepare_delta_inputs(q, k, v, k2, q2, g, beta, doc_id=doc_id)
    out = _delta_op(*prepared, resolved)[0]
    return out[:, :length]


@torch.no_grad()
def triadic_gdn_prefill(q, k, v, k2, q2, g, beta, *, backend="tilelang", scale=None, doc_id=None):
    """Parallel prefill returning (output, final_state [B, HK, E, D, V]) for O(1) cached decode."""
    _validate(q, k, v, k2, q2, g, beta)
    batch, length, _hq, dim = q.shape
    hk = k.shape[2]
    e = k2.shape[-1]
    resolved_scale = dim**-0.5 if scale is None else float(scale)
    if backend == "reference":
        state = q.new_zeros(batch, hk, e, dim, v.shape[-1], dtype=torch.float32)
        outputs = []
        for idx in range(length):
            if doc_id is not None and idx > 0:
                keep = (doc_id[:, idx] == doc_id[:, idx - 1]).float()[:, None, None, None, None]
                state = state * keep
            out_t, state = triadic_gdn_step(
                q[:, idx], k[:, idx], v[:, idx], k2[:, idx], q2[:, idx], g[:, idx], beta[:, idx],
                state, scale=resolved_scale,
            )
            outputs.append(out_t)
        return torch.stack(outputs, dim=1), state
    if backend != "tilelang":
        raise ValueError("Triadic backend must be tilelang or reference")
    if e not in SUPPORTED_FEATURE_DIMS:
        raise ValueError("unsupported Triadic feature dimension")
    orig_len, *prepared = _prepare_delta_inputs(q, k, v, k2, q2, g, beta, doc_id=doc_id)
    out, _a, _pm, states, _w, _u = _chunked_delta_forward_impl(*prepared, resolved_scale)
    last_chunk = (orig_len - 1) // CHUNK
    state = states[:, last_chunk].float().reshape(batch, hk, e, dim, dim)
    for idx in range(last_chunk * CHUNK, orig_len):
        if doc_id is not None and idx > last_chunk * CHUNK:
            keep = (doc_id[:, idx] == doc_id[:, idx - 1]).float()[:, None, None, None, None]
            state = state * keep
        _, state = triadic_gdn_step(
            q[:, idx], k[:, idx], v[:, idx], k2[:, idx], q2[:, idx], g[:, idx], beta[:, idx],
            state, scale=resolved_scale,
        )
    return out[:, :orig_len], state


def triadic_gdn_attention(q, k, v, k2, q2, g, beta, *, backend="tilelang", scale=None, doc_id=None):
    """Explicit backend dispatch; production never silently falls back to Torch."""
    _validate(q, k, v, k2, q2, g, beta)
    if backend == "reference":
        return triadic_gdn_reference(q, k, v, k2, q2, g, beta, scale=scale, doc_id=doc_id)
    if backend != "tilelang":
        raise ValueError("Triadic backend must be tilelang or reference")
    if k2.shape[-1] not in SUPPORTED_FEATURE_DIMS:
        raise ValueError("unsupported Triadic feature dimension")
    resolved_scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if torch.compiler.is_compiling():
        return compiled_triadic_gdn(q, k, v, k2, q2, g, beta, scale=resolved_scale, doc_id=doc_id)
    return tilelang_triadic_gdn(q, k, v, k2, q2, g, beta, scale=resolved_scale, doc_id=doc_id)


# ---------------------------------------------------------------------------
# TileLang KDA (Key-Channel Diagonal Gated DeltaNet) + Scalar GDN + NativeRecurrentGates
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_diagonal_tl(B, H, D=128):
    N = T.dynamic("tokens")
    S = _KDA_SUBTILE

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, H, D], T.bfloat16),
        K: T.Tensor([B, N, H, D], T.bfloat16),
        G: T.Tensor([B, H, N, D], T.float32),
        PD: T.Tensor([B, H, N, S], T.float32),
        KD: T.Tensor([B, H, N, S], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, S), H, B, threads=128) as (n, h, b):
            q = T.alloc_shared([S, D], T.bfloat16)
            k = T.alloc_shared([S, D], T.bfloat16)
            g = T.alloc_shared([S, D], T.float32)
            product = T.alloc_fragment([S * S, 16], T.float32)
            reduced = T.alloc_fragment([S * S], T.float32)
            cp = T.alloc_fragment([S * S], T.float32)
            ck = T.alloc_fragment([S * S], T.float32)
            T.copy(Q[b, n * S : (n + 1) * S, h, :], q)
            T.copy(K[b, n * S : (n + 1) * S, h, :], k)
            T.copy(G[b, h, n * S : (n + 1) * S, :], g)
            T.clear(cp)
            T.clear(ck)
            for db in T.serial(D // 16):
                for a, d in T.Parallel(S * S, 16):
                    t = a // S
                    r = a % S
                    product[a, d] = T.if_then_else(
                        t >= r,
                        q[t, db * 16 + d].astype(T.float32)
                        * k[r, db * 16 + d].astype(T.float32)
                        * T.exp(T.min(g[t, db * 16 + d] - g[r, db * 16 + d], 0)),
                        0,
                    )
                T.reduce_sum(product, reduced, dim=1)
                for a in T.Parallel(S * S):
                    cp[a] += reduced[a]
                for a, d in T.Parallel(S * S, 16):
                    t = a // S
                    r = a % S
                    product[a, d] = T.if_then_else(
                        t > r,
                        k[t, db * 16 + d].astype(T.float32)
                        * k[r, db * 16 + d].astype(T.float32)
                        * T.exp(T.min(g[t, db * 16 + d] - g[r, db * 16 + d], 0)),
                        0,
                    )
                T.reduce_sum(product, reduced, dim=1)
                for a in T.Parallel(S * S):
                    ck[a] += reduced[a]
            for a in T.Parallel(S * S):
                PD[b, h, n * S + a // S, a % S] = cp[a]
                KD[b, h, n * S + a // S, a % S] = ck[a]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_prepare_tl(B, H, D=128):
    N = T.dynamic("tokens")
    C, S = CHUNK, _KDA_SUBTILE

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, H, D], T.bfloat16),
        K: T.Tensor([B, N, H, D], T.bfloat16),
        G: T.Tensor([B, H, N, D], T.float32),
        Beta: T.Tensor([B, H, N], T.float32),
        PD: T.Tensor([B, H, N, S], T.float32),
        KD: T.Tensor([B, H, N, S], T.float32),
        A: T.Tensor([B, H, N, C], T.bfloat16),
        P: T.Tensor([B, H, N, C], T.bfloat16),
        CK: T.Tensor([B, H, N, C], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, C), H, B, threads=64) as (n, h, b):
            q = T.alloc_shared([C, D], T.bfloat16)
            k = T.alloc_shared([C, D], T.bfloat16)
            g = T.alloc_shared([C, D], T.float32)
            beta = T.alloc_shared([C], T.float32)
            leftq = T.alloc_shared([S, D], T.bfloat16)
            leftk = T.alloc_shared([S, D], T.bfloat16)
            right = T.alloc_shared([S, D], T.bfloat16)
            cp = T.alloc_fragment([S, S], T.float32)
            ck = T.alloc_fragment([S, S], T.float32)
            lower = T.alloc_shared([C, C], T.float32)
            inverse = T.alloc_shared([C, C], T.bfloat16)
            column = T.alloc_local([C], T.float32)
            T.copy(Q[b, n * C : (n + 1) * C, h, :], q)
            T.copy(K[b, n * C : (n + 1) * C, h, :], k)
            T.copy(G[b, h, n * C : (n + 1) * C, :], g)
            T.copy(Beta[b, h, n * C : (n + 1) * C], beta)
            for i, j in T.Parallel(C, C):
                lower[i, j] = 0
            for rb in T.serial(C // S):
                for cb in T.serial(C // S):
                    T.clear(cp)
                    T.clear(ck)
                    if rb > cb:
                        for t, d in T.Parallel(S, D):
                            leftq[t, d] = q[rb * S + t, d] * T.exp(g[rb * S + t, d] - g[rb * S, d])
                            leftk[t, d] = k[rb * S + t, d] * T.exp(g[rb * S + t, d] - g[rb * S, d])
                            right[t, d] = k[cb * S + t, d] * T.exp(g[rb * S, d] - g[cb * S + t, d])
                        T.gemm(leftq, right, cp, transpose_B=True, clear_accum=True)
                        T.gemm(leftk, right, ck, transpose_B=True, clear_accum=True)
                    elif rb == cb:
                        for t, s in T.Parallel(S, S):
                            cp[t, s] = PD[b, h, n * C + rb * S + t, s]
                            ck[t, s] = KD[b, h, n * C + rb * S + t, s]
                    for t, s in T.Parallel(S, S):
                        P[b, h, n * C + rb * S + t, cb * S + s] = cp[t, s]
                        CK[b, h, n * C + rb * S + t, cb * S + s] = ck[t, s]
                        lower[rb * S + t, cb * S + s] = beta[rb * S + t] * ck[t, s]
            thread = T.get_thread_binding()
            if thread < C:
                for i in T.unroll(C):
                    column[i] = T.if_then_else(i == thread, 1, 0)
                    for j in T.unroll(C):
                        if j < i:
                            column[i] -= lower[i, j] * column[j]
                for i in T.unroll(C):
                    inverse[i, thread] = column[i]
            T.copy(inverse, A[b, h, n * C : (n + 1) * C, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_scan_tl(B, H, D=128, VB=16):
    N, NC = T.dynamic("tokens,chunks")
    C = CHUNK

    @T.prim_func
    def main(
        KA: T.Tensor([B, N, H, D], T.bfloat16),
        KC: T.Tensor([B, N, H, D], T.bfloat16),
        V: T.Tensor([B, N, H, D], T.bfloat16),
        Beta: T.Tensor([B, H, N], T.float32),
        Decay: T.Tensor([B, H, NC, D], T.float32),
        A: T.Tensor([B, H, N, C], T.bfloat16),
        States: T.Tensor([B, NC, H, D, D], T.bfloat16),
        W: T.Tensor([B, N, H, D], T.bfloat16),
        U: T.Tensor([B, N, H, D], T.bfloat16),
    ):
        with T.Kernel(D // VB, H, B, threads=128) as (vb, h, b):
            state = T.alloc_shared([D, VB], T.float32)
            mirror = T.alloc_shared([D, VB], T.bfloat16)
            ka = T.alloc_shared([C, D], T.bfloat16)
            kc = T.alloc_shared([C, D], T.bfloat16)
            v = T.alloc_shared([C, VB], T.bfloat16)
            x = T.alloc_shared([C, VB], T.bfloat16)
            a = T.alloc_shared([C, C], T.bfloat16)
            beta = T.alloc_shared([C], T.float32)
            decay = T.alloc_shared([D], T.float32)
            ub = T.alloc_shared([C, VB], T.bfloat16)
            w = T.alloc_fragment([C, VB], T.float32)
            u = T.alloc_fragment([C, VB], T.float32)
            update = T.alloc_fragment([D, VB], T.float32)
            T.clear(state)
            for n in T.Pipelined(NC, num_stages=1):
                T.copy(KA[b, n * C : (n + 1) * C, h, :], ka)
                T.copy(KC[b, n * C : (n + 1) * C, h, :], kc)
                T.copy(V[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB], v)
                T.copy(A[b, h, n * C : (n + 1) * C, :], a)
                T.copy(Beta[b, h, n * C : (n + 1) * C], beta)
                T.copy(Decay[b, h, n, :], decay)
                T.copy(state, mirror)
                T.copy(mirror, States[b, n, h, :, vb * VB : (vb + 1) * VB])
                T.gemm(ka, mirror, w, clear_accum=True)
                for t, j in T.Parallel(C, VB):
                    w[t, j] = v[t, j].astype(T.float32) - w[t, j]
                    x[t, j] = beta[t] * w[t, j]
                T.copy(w, W[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB])
                T.gemm(a, x, u, clear_accum=True)
                T.copy(u, ub)
                T.copy(ub, U[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB])
                T.gemm(kc, ub, update, transpose_A=True, clear_accum=True)
                for d, j in T.Parallel(D, VB):
                    state[d, j] = decay[d] * state[d, j] + update[d, j]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_output_tl(B, H, scale, D=128):
    N, NC = T.dynamic("tokens,chunks")
    C = CHUNK

    @T.prim_func
    def main(
        QA: T.Tensor([B, N, H, D], T.bfloat16),
        P: T.Tensor([B, H, N, C], T.bfloat16),
        U: T.Tensor([B, N, H, D], T.bfloat16),
        States: T.Tensor([B, NC, H, D, D], T.bfloat16),
        OUT: T.Tensor([B, N, H, D], T.bfloat16),
    ):
        with T.Kernel(NC, H, B, threads=128) as (n, h, b):
            qa = T.alloc_shared([C, D], T.bfloat16)
            p = T.alloc_shared([C, C], T.bfloat16)
            u = T.alloc_shared([C, D], T.bfloat16)
            state = T.alloc_shared([D, D], T.bfloat16)
            out = T.alloc_fragment([C, D], T.float32)
            T.copy(QA[b, n * C : (n + 1) * C, h, :], qa)
            T.copy(P[b, h, n * C : (n + 1) * C, :], p)
            T.copy(U[b, n * C : (n + 1) * C, h, :], u)
            T.copy(States[b, n, h, :, :], state)
            T.gemm(p, u, out, clear_accum=True)
            T.gemm(qa, state, out)
            for t, d in T.Parallel(C, D):
                out[t, d] *= scale
            T.copy(out, OUT[b, n * C : (n + 1) * C, h, :])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_reverse_tl(B, H, scale, D=128, VB=16):
    N, NC = T.dynamic("tokens,chunks")
    C = CHUNK

    @T.prim_func
    def main(
        KA: T.Tensor([B, N, H, D], T.bfloat16),
        QA: T.Tensor([B, N, H, D], T.bfloat16),
        KC: T.Tensor([B, N, H, D], T.bfloat16),
        DO: T.Tensor([B, N, H, D], T.bfloat16),
        Beta: T.Tensor([B, H, N], T.float32),
        Decay: T.Tensor([B, H, NC, D], T.float32),
        A: T.Tensor([B, H, N, C], T.bfloat16),
        P: T.Tensor([B, H, N, C], T.bfloat16),
        DS: T.Tensor([B, NC, H, D, D], T.bfloat16),
        DX: T.Tensor([B, N, H, D], T.float32),
        DV: T.Tensor([B, N, H, D], T.float32),
    ):
        with T.Kernel(D // VB, H, B, threads=128) as (vb, h, b):
            ds = T.alloc_shared([D, VB], T.float32)
            mirror = T.alloc_shared([D, VB], T.bfloat16)
            ka = T.alloc_shared([C, D], T.bfloat16)
            qa = T.alloc_shared([C, D], T.bfloat16)
            kc = T.alloc_shared([C, D], T.bfloat16)
            do = T.alloc_shared([C, VB], T.bfloat16)
            a = T.alloc_shared([C, C], T.bfloat16)
            p = T.alloc_shared([C, C], T.bfloat16)
            beta = T.alloc_shared([C], T.float32)
            decay = T.alloc_shared([D], T.float32)
            du = T.alloc_fragment([C, VB], T.float32)
            dx = T.alloc_fragment([C, VB], T.float32)
            rhs = T.alloc_shared([C, VB], T.bfloat16)
            update = T.alloc_fragment([D, VB], T.float32)
            T.clear(ds)
            for step in T.Pipelined(NC, num_stages=1):
                n = NC - 1 - step
                T.copy(KA[b, n * C : (n + 1) * C, h, :], ka)
                T.copy(QA[b, n * C : (n + 1) * C, h, :], qa)
                T.copy(KC[b, n * C : (n + 1) * C, h, :], kc)
                T.copy(DO[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB], do)
                T.copy(A[b, h, n * C : (n + 1) * C, :], a)
                T.copy(P[b, h, n * C : (n + 1) * C, :], p)
                T.copy(Beta[b, h, n * C : (n + 1) * C], beta)
                T.copy(Decay[b, h, n, :], decay)
                T.copy(ds, mirror)
                T.copy(mirror, DS[b, n, h, :, vb * VB : (vb + 1) * VB])
                T.gemm(p, do, du, transpose_A=True, clear_accum=True)
                for t, j in T.Parallel(C, VB):
                    du[t, j] *= scale
                T.gemm(kc, mirror, du)
                T.copy(du, rhs)
                T.gemm(a, rhs, dx, transpose_A=True, clear_accum=True)
                T.copy(dx, DX[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB])
                for t, j in T.Parallel(C, VB):
                    rhs[t, j] = -beta[t] * dx[t, j]
                T.gemm(ka, rhs, update, transpose_A=True, clear_accum=True)
                for t, j in T.Parallel(C, VB):
                    rhs[t, j] = scale * do[t, j]
                T.gemm(qa, rhs, update, transpose_A=True)
                for d, j in T.Parallel(D, VB):
                    ds[d, j] = decay[d] * ds[d, j] + update[d, j]
                for t, j in T.Parallel(C, VB):
                    dx[t, j] *= beta[t]
                T.copy(dx, DV[b, n * C : (n + 1) * C, h, vb * VB : (vb + 1) * VB])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_inter_backward_tl(B, H, scale, D=128):
    N, NC = T.dynamic("tokens,chunks")
    C = CHUNK

    @T.prim_func
    def main(
        DO: T.Tensor([B, N, H, D], T.bfloat16),
        DV: T.Tensor([B, N, H, D], T.float32),
        DX: T.Tensor([B, N, H, D], T.float32),
        U: T.Tensor([B, N, H, D], T.bfloat16),
        Beta: T.Tensor([B, H, N], T.float32),
        States: T.Tensor([B, NC, H, D, D], T.bfloat16),
        DS: T.Tensor([B, NC, H, D, D], T.bfloat16),
        DQA: T.Tensor([B, N, H, D], T.float32),
        DKA: T.Tensor([B, N, H, D], T.float32),
        DKC: T.Tensor([B, N, H, D], T.float32),
        DP: T.Tensor([B, H, N, C], T.float32),
        DC: T.Tensor([B, H, N, C], T.float32),
        DL: T.Tensor([B, H, N, C], T.float32),
    ):
        with T.Kernel(NC, H, B, threads=256) as (n, h, b):
            do = T.alloc_shared([C, D], T.bfloat16)
            dv = T.alloc_shared([C, D], T.bfloat16)
            dx = T.alloc_shared([C, D], T.bfloat16)
            u = T.alloc_shared([C, D], T.bfloat16)
            state = T.alloc_shared([D, D], T.bfloat16)
            ds = T.alloc_shared([D, D], T.bfloat16)
            beta = T.alloc_shared([C], T.float32)
            grad = T.alloc_fragment([C, D], T.float32)
            mat = T.alloc_fragment([C, C], T.float32)
            T.copy(DO[b, n * C : (n + 1) * C, h, :], do)
            T.copy(DV[b, n * C : (n + 1) * C, h, :], dv)
            T.copy(DX[b, n * C : (n + 1) * C, h, :], dx)
            T.copy(U[b, n * C : (n + 1) * C, h, :], u)
            T.copy(Beta[b, h, n * C : (n + 1) * C], beta)
            T.copy(States[b, n, h, :, :], state)
            T.copy(DS[b, n, h, :, :], ds)
            T.gemm(do, state, grad, transpose_B=True, clear_accum=True)
            for t, d in T.Parallel(C, D):
                grad[t, d] *= scale
            T.copy(grad, DQA[b, n * C : (n + 1) * C, h, :])
            T.gemm(dv, state, grad, transpose_B=True, clear_accum=True)
            for t, d in T.Parallel(C, D):
                grad[t, d] = -grad[t, d]
            T.copy(grad, DKA[b, n * C : (n + 1) * C, h, :])
            T.gemm(u, ds, grad, transpose_B=True, clear_accum=True)
            T.copy(grad, DKC[b, n * C : (n + 1) * C, h, :])
            T.gemm(do, u, mat, transpose_B=True, clear_accum=True)
            for t, s in T.Parallel(C, C):
                DP[b, h, n * C + t, s] = T.if_then_else(t >= s, scale * mat[t, s], 0)
            T.gemm(dx, u, mat, transpose_B=True, clear_accum=True)
            for t, s in T.Parallel(C, C):
                DC[b, h, n * C + t, s] = T.if_then_else(t > s, -beta[t] * mat[t, s], 0)
                DL[b, h, n * C + t, s] = T.if_then_else(t > s, -mat[t, s], 0)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_diagonal_backward_tl(B, H, D=128):
    N = T.dynamic("tokens")
    C, S = CHUNK, _KDA_SUBTILE

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, H, D], T.bfloat16),
        K: T.Tensor([B, N, H, D], T.bfloat16),
        G: T.Tensor([B, H, N, D], T.float32),
        DP: T.Tensor([B, H, N, C], T.float32),
        DC: T.Tensor([B, H, N, C], T.float32),
        DQ: T.Tensor([B, N, H, D], T.float32),
        DK: T.Tensor([B, N, H, D], T.float32),
        DG: T.Tensor([B, H, N, D], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, S), H, B, threads=128) as (n, h, b):
            q = T.alloc_shared([S, D], T.bfloat16)
            k = T.alloc_shared([S, D], T.bfloat16)
            g = T.alloc_shared([S, D], T.float32)
            dp = T.alloc_shared([S, S], T.float32)
            dc = T.alloc_shared([S, S], T.float32)
            product = T.alloc_fragment([S * 16, S], T.float32)
            drq = T.alloc_fragment([S * 16], T.float32)
            drk = T.alloc_fragment([S * 16], T.float32)
            dck = T.alloc_fragment([S * 16], T.float32)
            T.copy(Q[b, n * S : (n + 1) * S, h, :], q)
            T.copy(K[b, n * S : (n + 1) * S, h, :], k)
            T.copy(G[b, h, n * S : (n + 1) * S, :], g)
            for t, r in T.Parallel(S, S):
                dp[t, r] = DP[b, h, n * S + t, (n % (C // S)) * S + r]
                dc[t, r] = DC[b, h, n * S + t, (n % (C // S)) * S + r]
            for db in T.serial(D // 16):
                for a, r in T.Parallel(S * 16, S):
                    t = a // 16
                    d = db * 16 + a % 16
                    product[a, r] = T.if_then_else(
                        t >= r,
                        dp[t, r] * k[r, d].astype(T.float32) * T.exp(T.min(g[t, d] - g[r, d], 0)),
                        0,
                    )
                T.reduce_sum(product, drq, dim=1)
                for a, r in T.Parallel(S * 16, S):
                    t = a // 16
                    d = db * 16 + a % 16
                    product[a, r] = T.if_then_else(
                        t > r,
                        dc[t, r] * k[r, d].astype(T.float32) * T.exp(T.min(g[t, d] - g[r, d], 0)),
                        0,
                    )
                T.reduce_sum(product, drk, dim=1)
                for a, r in T.Parallel(S * 16, S):
                    t = a // 16
                    d = db * 16 + a % 16
                    product[a, r] = T.if_then_else(
                        r >= t,
                        (dp[r, t] * q[r, d].astype(T.float32) + dc[r, t] * k[r, d].astype(T.float32))
                        * T.exp(T.min(g[r, d] - g[t, d], 0)),
                        0,
                    )
                T.reduce_sum(product, dck, dim=1)
                for a in T.Parallel(S * 16):
                    t = a // 16
                    d = db * 16 + a % 16
                    DQ[b, n * S + t, h, d] = drq[a]
                    DK[b, n * S + t, h, d] = drk[a] + dck[a]
                    DG[b, h, n * S + t, d] = drq[a] * q[t, d].astype(T.float32) + (
                        drk[a] - dck[a]
                    ) * k[t, d].astype(T.float32)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _kda_coeff_backward_tl(B, H, D=128):
    N = T.dynamic("tokens")
    C, S = CHUNK, _KDA_SUBTILE

    @T.prim_func
    def main(
        Q: T.Tensor([B, N, H, D], T.bfloat16),
        K: T.Tensor([B, N, H, D], T.bfloat16),
        G: T.Tensor([B, H, N, D], T.float32),
        DP: T.Tensor([B, H, N, C], T.float32),
        DC: T.Tensor([B, H, N, C], T.float32),
        DQ: T.Tensor([B, N, H, D], T.float32),
        DK: T.Tensor([B, N, H, D], T.float32),
        DG: T.Tensor([B, H, N, D], T.float32),
    ):
        with T.Kernel(T.ceildiv(N, C) * (C // S), H, B, threads=128) as (nb, h, b):
            n = nb // (C // S)
            own = nb % (C // S)
            q = T.alloc_shared([C, D], T.bfloat16)
            k = T.alloc_shared([C, D], T.bfloat16)
            g = T.alloc_shared([C, D], T.float32)
            dp = T.alloc_shared([C, C], T.float32)
            dc = T.alloc_shared([C, C], T.float32)
            pa = T.alloc_shared([S, S], T.bfloat16)
            ca = T.alloc_shared([S, S], T.bfloat16)
            rq = T.alloc_shared([S, D], T.bfloat16)
            rk = T.alloc_shared([S, D], T.bfloat16)
            kb = T.alloc_shared([S, D], T.bfloat16)
            dq = T.alloc_fragment([S, D], T.float32)
            dk = T.alloc_fragment([S, D], T.float32)
            dg = T.alloc_fragment([S, D], T.float32)
            y = T.alloc_fragment([S, D], T.float32)
            y2 = T.alloc_fragment([S, D], T.float32)
            T.copy(Q[b, n * C : (n + 1) * C, h, :], q)
            T.copy(K[b, n * C : (n + 1) * C, h, :], k)
            T.copy(G[b, h, n * C : (n + 1) * C, :], g)
            T.copy(DP[b, h, n * C : (n + 1) * C, :], dp)
            T.copy(DC[b, h, n * C : (n + 1) * C, :], dc)
            T.copy(DQ[b, n * C + own * S : n * C + (own + 1) * S, h, :], dq)
            T.copy(DK[b, n * C + own * S : n * C + (own + 1) * S, h, :], dk)
            T.copy(DG[b, h, n * C + own * S : n * C + (own + 1) * S, :], dg)
            for other in T.serial(C // S):
                if own > other:
                    for t, d in T.Parallel(S, D):
                        kb[t, d] = k[other * S + t, d] * T.exp(g[own * S, d] - g[other * S + t, d])
                    for t, s in T.Parallel(S, S):
                        pa[t, s] = dp[own * S + t, other * S + s]
                        ca[t, s] = dc[own * S + t, other * S + s]
                    T.gemm(pa, kb, y, clear_accum=True)
                    T.gemm(ca, kb, y2, clear_accum=True)
                    for t, d in T.Parallel(S, D):
                        dq[t, d] += y[t, d] * T.exp(g[own * S + t, d] - g[own * S, d])
                        dk[t, d] += y2[t, d] * T.exp(g[own * S + t, d] - g[own * S, d])
                        dg[t, d] += (
                            y[t, d] * q[own * S + t, d].astype(T.float32)
                            + y2[t, d] * k[own * S + t, d].astype(T.float32)
                        ) * T.exp(g[own * S + t, d] - g[own * S, d])
                elif own < other:
                    for t, d in T.Parallel(S, D):
                        rq[t, d] = q[other * S + t, d] * T.exp(g[other * S + t, d] - g[other * S, d])
                        rk[t, d] = k[other * S + t, d] * T.exp(g[other * S + t, d] - g[other * S, d])
                    for t, s in T.Parallel(S, S):
                        pa[t, s] = dp[other * S + t, own * S + s]
                        ca[t, s] = dc[other * S + t, own * S + s]
                    T.gemm(pa, rq, y, transpose_A=True, clear_accum=True)
                    T.gemm(ca, rk, y, transpose_A=True)
                    for t, d in T.Parallel(S, D):
                        dk[t, d] += y[t, d] * T.exp(g[other * S, d] - g[own * S + t, d])
                        dg[t, d] -= (
                            y[t, d]
                            * k[own * S + t, d].astype(T.float32)
                            * T.exp(g[other * S, d] - g[own * S + t, d])
                        )
            T.copy(dq, DQ[b, n * C + own * S : n * C + (own + 1) * S, h, :])
            T.copy(dk, DK[b, n * C + own * S : n * C + (own + 1) * S, h, :])
            T.copy(dg, DG[b, h, n * C + own * S : n * C + (own + 1) * S, :])

    return main


def _kda_forward_impl(q, k, v, gc, beta, ka, qa, kc, decay, scale: float):
    b, n, h, d = q.shape
    a = q.new_empty((b, h, n, CHUNK))
    p = torch.empty_like(a)
    ck = gc.new_empty((b, h, n, CHUNK))
    states = q.new_empty((b, n // CHUNK, h, d, d))
    w, u, out = (torch.empty_like(v) for _ in range(3))
    pd, kd = (gc.new_empty((b, h, n, _KDA_SUBTILE)) for _ in range(2))
    _kda_diagonal_tl(b, h, D=d)(q, k, gc, pd, kd)
    _kda_prepare_tl(b, h, D=d)(q, k, gc, beta, pd, kd, a, p, ck)
    _kda_scan_tl(b, h, D=d)(ka, kc, v, beta, decay, a, states, w, u)
    _kda_output_tl(b, h, float(scale), D=d)(qa, p, u, states, out)
    return out, a, p, ck, states, w, u


@torch.library.custom_op("archlab_kda::forward", mutates_args=())
def _kda_forward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    ka: torch.Tensor,
    qa: torch.Tensor,
    kc: torch.Tensor,
    decay: torch.Tensor,
    scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _kda_forward_impl(q, k, v, gc, beta, ka, qa, kc, decay, scale)


@_kda_forward_op.register_fake
def _kda_forward_fake(q, k, v, gc, beta, ka, qa, kc, decay, scale):
    b, n, h, d = q.shape
    a = q.new_empty((b, h, n, CHUNK))
    return (
        torch.empty_like(v),
        a,
        torch.empty_like(a),
        gc.new_empty(a.shape),
        q.new_empty((b, n // CHUNK, h, d, d)),
        torch.empty_like(v),
        torch.empty_like(v),
    )


@torch.library.custom_op("archlab_kda::backward", mutates_args=())
def _kda_backward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    ka: torch.Tensor,
    qa: torch.Tensor,
    kc: torch.Tensor,
    decay: torch.Tensor,
    a: torch.Tensor,
    p: torch.Tensor,
    ck: torch.Tensor,
    states: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    do: torch.Tensor,
    scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    b, _n, h, d = q.shape
    do = do.to(torch.bfloat16).contiguous()
    ds = torch.empty_like(states)
    dx = q.new_empty(q.shape, dtype=torch.float32)
    dv = torch.empty_like(dx)
    _kda_reverse_tl(b, h, float(scale), D=d)(ka, qa, kc, do, beta, decay, a, p, ds, dx, dv)
    dqa, dka, dkc = (torch.empty_like(dx) for _ in range(3))
    dp, dc, dl = (torch.empty_like(ck) for _ in range(3))
    _kda_inter_backward_tl(b, h, float(scale), D=d)(
        do, dv, dx, u, beta, states, ds, dqa, dka, dkc, dp, dc, dl
    )
    dd = (states.float() * ds.float()).sum(-1).permute(0, 2, 1, 3).contiguous()
    db = ((dx * w.float()).sum(-1).transpose(1, 2) + (dl * ck).sum(-1)).contiguous()
    dq, dk = (torch.empty_like(dx) for _ in range(2))
    dg = torch.empty_like(gc)
    _kda_diagonal_backward_tl(b, h, D=d)(q, k, gc, dp, dc, dq, dk, dg)
    _kda_coeff_backward_tl(b, h, D=d)(q, k, gc, dp, dc, dq, dk, dg)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(q.dtype), dg, db, dka.to(ka.dtype), dqa.to(qa.dtype), dkc.to(kc.dtype), dd


@_kda_backward_op.register_fake
def _kda_backward_fake(q, k, gc, beta, ka, qa, kc, decay, a, p, ck, states, w, u, do, scale):
    return tuple(torch.empty_like(x) for x in (q, k, q, gc, beta, ka, qa, kc, decay))


def _kda_setup_context(ctx, inputs, output):
    q, k, _v, gc, beta, ka, qa, kc, decay, scale = inputs
    ctx.scale = scale
    ctx.save_for_backward(q, k, gc, beta, ka, qa, kc, decay, *output[1:])
    ctx.mark_non_differentiable(*output[1:])


def _kda_autograd(ctx, do, *_unused):
    return (*_kda_backward_op(*ctx.saved_tensors, do.contiguous(), ctx.scale), None)


_kda_forward_op.register_autograd(_kda_autograd, setup_context=_kda_setup_context)


class _RecurrentNormalize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        reciprocal = (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        y = (x.float() * reciprocal).to(x.dtype)
        ctx.save_for_backward(y, reciprocal)
        return y

    @staticmethod
    def backward(ctx, dy):
        y, r = ctx.saved_tensors
        return ((dy.float() - (dy.float() * y.float()).sum(-1, keepdim=True) * y.float()) * r).to(
            y.dtype
        )


def kda_reference(q, k, v, g, beta, *, scale=None, doc_id=None, normalize_qk: bool = True):
    """Per-token FP32/FP64 KDA reference oracle (diagonal decay g [B,T,H,D])."""
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (q, k, v, g, beta)) else torch.float32
    out_dtype = q.dtype
    b, length, h, d = q.shape
    if normalize_qk:
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
    qf, kf, vf, gf, betaf = [t.to(dtype) for t in (q, k, v, g, beta)]
    mult = d**-0.5 if scale is None else float(scale)
    state = qf.new_zeros(b, h, d, v.shape[-1])
    outputs = []
    for idx in range(length):
        if doc_id is not None and idx > 0:
            keep = (doc_id[:, idx] == doc_id[:, idx - 1]).to(dtype)[:, None, None, None]
            state = state * keep
        state = state * gf[:, idx].exp()[..., None]
        pred = torch.einsum("bhd,bhdv->bhv", kf[:, idx], state)
        res = vf[:, idx] - pred
        state = state + torch.einsum("bh,bhd,bhv->bhdv", betaf[:, idx], kf[:, idx], res)
        outputs.append(mult * torch.einsum("bhd,bhdv->bhv", qf[:, idx], state))
    return torch.stack(outputs, dim=1).to(out_dtype)


def tilelang_gdn_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    doc_id: torch.Tensor | None = None,
    normalize_qk: bool = True,
    backend: str = "tilelang",
) -> torch.Tensor:
    """GQA-native scalar Gated DeltaNet (E=1) reusing Triadic-GDN kernels without repeat_interleave."""
    if query.ndim != 4 or key.shape[:2] != query.shape[:2] or value.shape != key.shape:
        raise ValueError("expected BTHD query and matching key/value tensors")
    if g.shape != key.shape[:3] or beta.shape != key.shape[:3]:
        raise ValueError("GDN gates/beta must match [B, T, HK]")
    resolved_scale = query.shape[-1] ** -0.5 if scale is None else float(scale)
    if normalize_qk:
        query = _RecurrentNormalize.apply(query.contiguous())
        key = _RecurrentNormalize.apply(key.contiguous())
    ones_q = g.new_ones((*query.shape[:3], 1), dtype=torch.float32)
    ones_k = g.new_ones((*g.shape, 1), dtype=torch.float32)
    return triadic_gdn_attention(
        query,
        key,
        value.contiguous(),
        ones_k,
        ones_q,
        g.float().unsqueeze(-1),
        beta.float(),
        backend=backend,
        scale=resolved_scale,
        doc_id=doc_id,
    )


def tilelang_kda_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    doc_id: torch.Tensor | None = None,
    normalize_qk: bool = True,
    backend: str = "tilelang",
) -> torch.Tensor:
    """Native TileLang KDA (diagonal decay [B,T,H,D]) supporting GQA expansion & optional doc_id."""
    if not query.is_cuda or backend == "reference":
        groups = query.shape[2] // key.shape[2]
        if groups != 1:
            key, value, g, beta = (x.repeat_interleave(groups, dim=2) for x in (key, value, g, beta))
        return kda_reference(query, key, value, g, beta, scale=scale, doc_id=doc_id, normalize_qk=normalize_qk)
    if backend != "tilelang":
        raise ValueError("KDA backend must be tilelang or reference")
    if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("TileLang KDA requires CUDA BF16 q/k/v")
    groups = query.shape[2] // key.shape[2]
    if query.shape[2] % key.shape[2] != 0:
        raise ValueError("query heads must be divisible by key heads")
    if groups != 1:
        key, value, g, beta = (x.repeat_interleave(groups, dim=2) for x in (key, value, g, beta))
    b, length, h, d = query.shape
    if d not in (64, 128) or key.shape != query.shape or value.shape != query.shape:
        raise ValueError("TileLang KDA requires D=V in {64, 128}")
    if g.shape != query.shape or beta.shape != query.shape[:3]:
        raise ValueError("KDA decay must match [B,T,H,D] and beta [B,T,H]")
    if g.dtype != torch.float32 or beta.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("KDA decay must be FP32; beta must be BF16/FP32")
    resolved_scale = d**-0.5 if scale is None else float(scale)
    beta = beta.float()
    if doc_id is not None and length > 1:
        doc_reset = torch.zeros((b, length), device=query.device, dtype=torch.bool)
        doc_reset[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
        g = torch.where(doc_reset[:, :, None, None], g.new_full((), -104.0), g)
    if normalize_qk:
        q = _RecurrentNormalize.apply(query.contiguous())
        k = _RecurrentNormalize.apply(key.contiguous())
    else:
        q, k = query.contiguous(), key.contiguous()
    pad = -length % CHUNK
    q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)).contiguous() for x in (q, k, value))
    g = _transpose12_contig_op(F.pad(g, (0, 0, 0, 0, 0, pad)))
    beta = _transpose12_contig_op(F.pad(beta, (0, 0, 0, pad)))
    n = length + pad
    gc = g.reshape(b, h, n // CHUNK, CHUNK, d).cumsum(3)
    last = gc[:, :, :, -1:]
    decay = last[:, :, :, 0].exp().contiguous()
    expg = _transpose12_contig_op(gc.exp().reshape(b, h, n, d))
    expwrite = _transpose12_contig_op((last - gc).exp().reshape(b, h, n, d))
    ka = (k.float() * expg).to(k.dtype).contiguous()
    qa = (q.float() * expg).to(q.dtype).contiguous()
    kc = (k.float() * expwrite).to(k.dtype).contiguous()
    out = _kda_forward_op(q, k, v, gc.reshape(b, h, n, d).contiguous(), beta, ka, qa, kc, decay, resolved_scale)[0]
    return out[:, :length]


def _recurrent_generator(seed, layer_idx, variant, name):
    digest = hashlib.sha256(f"archlab-recurrent:{seed}:{layer_idx}:{variant}:{name}".encode()).digest()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))


class NativeRecurrentGates(nn.Module):
    """Compact gates shared by each native KV group (GQA-native GDN without repeat_interleave, or KDA)."""

    def __init__(self, width=1280, kv_heads=2, head_dim=128, variant="gdn", seed=42, layer_idx=0):
        super().__init__()
        if variant not in ("gdn", "kda"):
            raise ValueError(variant)
        self.variant = variant
        self.kv_heads = kv_heads
        self.head_dim = head_dim

        def weight(name, shape):
            value = torch.empty(shape, dtype=torch.float32, device="cpu")
            value.normal_(std=0.02, generator=_recurrent_generator(seed, layer_idx, variant, name))
            return nn.Parameter(value)

        self.beta_weight = weight("beta", (kv_heads, width))
        if variant == "gdn":
            self.decay_weight = weight("decay", (kv_heads, width))
            a = torch.empty(kv_heads, dtype=torch.float32, device="cpu").uniform_(
                0, 16, generator=_recurrent_generator(seed, layer_idx, variant, "A")
            )
            dt = torch.rand(kv_heads, dtype=torch.float32, device="cpu", generator=_recurrent_generator(seed, layer_idx, variant, "dt"))
            dt = torch.exp(dt * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        else:
            self.decay_down = weight("decay_down", (head_dim, width))
            self.decay_up = weight("decay_up", (kv_heads * head_dim, head_dim))
            a = torch.empty(kv_heads, dtype=torch.float32, device="cpu").uniform_(
                1, 16, generator=_recurrent_generator(seed, layer_idx, variant, "A")
            )
            self.dt_bias = nn.Parameter(torch.zeros(kv_heads, head_dim, dtype=torch.float32, device="cpu"))
        self.A_log = nn.Parameter(a.clamp_min(1e-6).log())

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = F.linear(hidden_states, self.beta_weight.to(hidden_states.dtype)).sigmoid()
        if self.variant == "gdn":
            raw = F.linear(hidden_states, self.decay_weight.to(hidden_states.dtype))
            g = -self.A_log.exp() * F.softplus(raw.float() + self.dt_bias)
        else:
            low = F.linear(hidden_states, self.decay_down.to(hidden_states.dtype))
            raw = F.linear(low, self.decay_up.to(hidden_states.dtype))
            raw = raw.reshape(*raw.shape[:-1], self.kv_heads, self.head_dim)
            g = -self.A_log.exp().unsqueeze(-1) * F.softplus(raw.float() + self.dt_bias)
        return g, beta

    def reduce(self, query, key, value, g, beta, scale=0.1, *, doc_id=None, backend="tilelang"):
        if query.shape[2] % key.shape[2] != 0 or key.shape[2] != self.kv_heads:
            raise ValueError("query heads must be divisible by native KV heads")
        if self.variant == "gdn":
            return tilelang_gdn_attention(
                query, key, value, g, beta, scale=float(scale), doc_id=doc_id, normalize_qk=True, backend=backend
            )
        return tilelang_kda_attention(
            query, key, value, g, beta, scale=float(scale), doc_id=doc_id, normalize_qk=True, backend=backend
        )

    def added_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def useful_flops_per_token(self, query_heads: int = 10, *, backward: bool = False) -> int:
        d, h = self.head_dim, self.kv_heads
        gate_weights = self.beta_weight.numel()
        gate_weights += (
            self.decay_weight.numel()
            if self.variant == "gdn"
            else self.decay_down.numel() + self.decay_up.numel()
        )
        per_pass = 2 * gate_weights + 2 * (query_heads + 2 * h) * d * d
        return (3 if backward else 1) * per_pass


# ---------------------------------------------------------------------------
# TileLang Fused 4-Tap Causal Depthwise Conv + Optional Unit-L2 Normalize
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_FAST_MATH)
def _conv4_norm_fwd(B, H, do_norm: bool, D=128, BT=64):
    N = T.dynamic("tokens")

    @T.prim_func
    def main(
        X: T.Tensor([B, N, H, D], T.bfloat16),
        W: T.Tensor([H, D, 4], T.float32),
        OUT: T.Tensor([B, N, H, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BT), H, B, threads=128) as (bx, h, b):
            base = bx * BT
            x_sh = T.alloc_shared([BT + 3, D], T.float32)
            w_sh = T.alloc_shared([D, 4], T.float32)
            u = T.alloc_fragment([BT, D], T.float32)
            sq = T.alloc_fragment([BT, D], T.float32)
            norm_sq = T.alloc_fragment([BT], T.float32)
            T.copy(W[h, :, :], w_sh)
            for i, d in T.Parallel(BT + 3, D):
                idx = base + i - 3
                x_sh[i, d] = T.if_then_else(
                    idx >= 0 and idx < N, X[b, idx, h, d].astype(T.float32), 0.0
                )
            for i, d in T.Parallel(BT, D):
                val = (
                    x_sh[i, d] * w_sh[d, 0]
                    + x_sh[i + 1, d] * w_sh[d, 1]
                    + x_sh[i + 2, d] * w_sh[d, 2]
                    + x_sh[i + 3, d] * w_sh[d, 3]
                )
                u[i, d] = val
                if do_norm:
                    sq[i, d] = val * val
            if do_norm:
                T.reduce_sum(sq, norm_sq, dim=1)
                for i, d in T.Parallel(BT, D):
                    if base + i < N:
                        inv = T.rsqrt(T.max(norm_sq[i], 1e-12))
                        OUT[b, base + i, h, d] = u[i, d] * inv
            else:
                for i, d in T.Parallel(BT, D):
                    if base + i < N:
                        OUT[b, base + i, h, d] = u[i, d]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _conv4_norm_du_dw(B, H, do_norm: bool, D=128, BT=64):
    N, NB = T.dynamic("tokens, nblocks")

    @T.prim_func
    def main(
        X: T.Tensor([B, N, H, D], T.bfloat16),
        W: T.Tensor([H, D, 4], T.float32),
        DOUT: T.Tensor([B, N, H, D], T.bfloat16),
        DU: T.Tensor([B, N, H, D], T.float32),
        DW_PART: T.Tensor([B, NB, H, D, 4], T.float32),
    ):
        with T.Kernel(NB, H, B, threads=128) as (bx, h, b):
            base = bx * BT
            x_sh = T.alloc_shared([BT + 3, D], T.float32)
            w_sh = T.alloc_shared([D, 4], T.float32)
            u = T.alloc_fragment([BT, D], T.float32)
            do_f = T.alloc_fragment([BT, D], T.float32)
            du = T.alloc_fragment([BT, D], T.float32)
            sq = T.alloc_fragment([BT, D], T.float32)
            dot_f = T.alloc_fragment([BT, D], T.float32)
            prod = T.alloc_fragment([BT, D], T.float32)
            norm_sq = T.alloc_fragment([BT], T.float32)
            dot_sum = T.alloc_fragment([BT], T.float32)
            dw_col = T.alloc_fragment([D], T.float32)
            T.copy(W[h, :, :], w_sh)
            for i, d in T.Parallel(BT + 3, D):
                idx = base + i - 3
                x_sh[i, d] = T.if_then_else(
                    idx >= 0 and idx < N, X[b, idx, h, d].astype(T.float32), 0.0
                )
            for i, d in T.Parallel(BT, D):
                idx = base + i
                do_f[i, d] = T.if_then_else(
                    idx < N, DOUT[b, idx, h, d].astype(T.float32), 0.0
                )
                val = (
                    x_sh[i, d] * w_sh[d, 0]
                    + x_sh[i + 1, d] * w_sh[d, 1]
                    + x_sh[i + 2, d] * w_sh[d, 2]
                    + x_sh[i + 3, d] * w_sh[d, 3]
                )
                u[i, d] = val
                if do_norm:
                    sq[i, d] = val * val
                    dot_f[i, d] = do_f[i, d] * val
            if do_norm:
                T.reduce_sum(sq, norm_sq, dim=1)
                T.reduce_sum(dot_f, dot_sum, dim=1)
                for i, d in T.Parallel(BT, D):
                    inv = T.rsqrt(T.max(norm_sq[i], 1e-12))
                    du[i, d] = T.if_then_else(
                        base + i < N,
                        T.if_then_else(
                            norm_sq[i] > 1e-12,
                            inv * (do_f[i, d] - u[i, d] * inv * inv * dot_sum[i]),
                            inv * do_f[i, d],
                        ),
                        0.0,
                    )
            else:
                for i, d in T.Parallel(BT, D):
                    du[i, d] = T.if_then_else(base + i < N, do_f[i, d], 0.0)
            for i, d in T.Parallel(BT, D):
                if base + i < N:
                    DU[b, base + i, h, d] = du[i, d]
            for m in T.unroll(4):
                for i, d in T.Parallel(BT, D):
                    prod[i, d] = du[i, d] * x_sh[i + m, d]
                T.reduce_sum(prod, dw_col, dim=0)
                for d in T.Parallel(D):
                    DW_PART[b, bx, h, d, m] = dw_col[d]

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _conv4_dx(B, H, D=128, BT=64):
    N = T.dynamic("tokens")

    @T.prim_func
    def main(
        DU: T.Tensor([B, N, H, D], T.float32),
        W: T.Tensor([H, D, 4], T.float32),
        DX: T.Tensor([B, N, H, D], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, BT), H, B, threads=128) as (bx, h, b):
            base = bx * BT
            du_sh = T.alloc_shared([BT + 3, D], T.float32)
            w_sh = T.alloc_shared([D, 4], T.float32)
            T.copy(W[h, :, :], w_sh)
            for i, d in T.Parallel(BT + 3, D):
                idx = base + i
                du_sh[i, d] = T.if_then_else(idx < N, DU[b, idx, h, d], 0.0)
            for i, d in T.Parallel(BT, D):
                if base + i < N:
                    DX[b, base + i, h, d] = (
                        du_sh[i, d] * w_sh[d, 3]
                        + du_sh[i + 1, d] * w_sh[d, 2]
                        + du_sh[i + 2, d] * w_sh[d, 1]
                        + du_sh[i + 3, d] * w_sh[d, 0]
                    )

    return main


def _conv4_norm_forward_impl(
    x: torch.Tensor, weight: torch.Tensor, normalize: bool
) -> torch.Tensor:
    b, _n, h, dim = x.shape
    if dim not in (64, 128) or weight.shape != (h, dim, 4):
        raise ValueError("TileLang conv4_norm requires x [B, N, H, D] (D in {64, 128}) and weight [H, D, 4]")
    x_c = x.contiguous()
    w_c = weight.float().contiguous()
    out = torch.empty_like(x_c)
    _conv4_norm_fwd(b, h, bool(normalize), D=dim)(x_c, w_c, out)
    return out


def _conv4_norm_backward_impl(
    x: torch.Tensor, weight: torch.Tensor, dout: torch.Tensor, normalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, h, dim = x.shape
    bt = 64
    nb = (n + bt - 1) // bt
    x_c = x.contiguous()
    w_c = weight.float().contiguous()
    do_c = dout.to(torch.bfloat16).contiguous()
    du = torch.empty((b, n, h, dim), device=x.device, dtype=torch.float32)
    dw_part = torch.empty((b, nb, h, dim, 4), device=x.device, dtype=torch.float32)
    dx = torch.empty_like(x_c)
    _conv4_norm_du_dw(b, h, bool(normalize), D=dim, BT=bt)(x_c, w_c, do_c, du, dw_part)
    _conv4_dx(b, h, D=dim, BT=bt)(du, w_c, dx)
    dw = dw_part.sum(dim=(0, 1)).to(weight.dtype)
    return dx, dw


class _Conv4Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, normalize: bool):
        out = _conv4_norm_forward_impl(x, weight, normalize)
        ctx.save_for_backward(x, weight)
        ctx.normalize = bool(normalize)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, weight = ctx.saved_tensors
        dx, dw = _conv4_norm_backward_impl(x, weight, dout, ctx.normalize)
        return dx, dw, None


@torch.library.custom_op("archlab::conv4_norm_forward", mutates_args=())
def _conv4_norm_op(
    x: torch.Tensor, weight: torch.Tensor, normalize: bool
) -> torch.Tensor:
    return _conv4_norm_forward_impl(x, weight, normalize)


@_conv4_norm_op.register_fake
def _conv4_norm_op_fake(x, weight, normalize):
    return torch.empty_like(x)


@torch.library.custom_op("archlab::conv4_norm_backward", mutates_args=())
def _conv4_norm_bwd_op(
    x: torch.Tensor, weight: torch.Tensor, dout: torch.Tensor, normalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return _conv4_norm_backward_impl(x, weight, dout, normalize)


@_conv4_norm_bwd_op.register_fake
def _conv4_norm_bwd_fake(x, weight, dout, normalize):
    return torch.empty_like(x), torch.empty_like(weight)


def _conv4_norm_setup_context(ctx, inputs, output):
    del output
    x, weight, normalize = inputs
    ctx.save_for_backward(x, weight)
    ctx.normalize = bool(normalize)


def _conv4_norm_autograd(ctx, dout):
    x, weight = ctx.saved_tensors
    dx, dw = _conv4_norm_bwd_op(x, weight, dout.contiguous(), ctx.normalize)
    return dx, dw, None


_conv4_norm_op.register_autograd(_conv4_norm_autograd, setup_context=_conv4_norm_setup_context)


def tilelang_conv4_norm(
    x: torch.Tensor, weight: torch.Tensor, *, normalize: bool = True
) -> torch.Tensor:
    """Fused 4-tap depthwise causal conv + optional L2 normalize over [B, N, H, D] in TileLang."""
    if torch.compiler.is_compiling():
        return _conv4_norm_op(x, weight, bool(normalize))
    return _Conv4Norm.apply(x, weight, bool(normalize))


__all__ = [
    "CHUNK",
    "DIM",
    "NativeRecurrentGates",
    "SUPPORTED_FEATURE_DIMS",
    "causal_conv",
    "compiled_triadic_gdn",
    "kda_reference",
    "tilelang_conv4_norm",
    "tilelang_gdn_attention",
    "tilelang_kda_attention",
    "tilelang_triadic_gdn",
    "triadic_gdn_attention",
    "triadic_gdn_prefill",
    "triadic_gdn_reference",
    "triadic_gdn_step",
]
