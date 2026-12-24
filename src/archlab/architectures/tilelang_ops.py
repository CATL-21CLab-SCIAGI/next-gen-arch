"""Pure TileLang 0.1.15 + ATen fused Transformer primitive kernels for archlab.

All elementwise, normalization, rotary, gating, short-conv4, block attention
residual, cross-pass loop blend, and streaming LM/distillation head kernels
execute via ``@tilelang.jit`` (``T.prim_func`` + ``T.import_source`` /
``T.call_extern``) with ATen reference fallbacks for CPU or non-vectorized shapes.
Zero mixed compiler backends (no CUTLASS ``load_inline``, Triton, FlashAttn, FLA,
or Inductor).
"""
# Note: Do NOT enable ``from __future__ import annotations`` because ``@T.prim_func``
# evaluates closure tensor shape expressions in parameter annotations at runtime.

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T
import torch
import torch.nn as nn
import torch.nn.functional as F

TILELANG_REQUIRED_VERSION = "0.1.15"
TORCH_COMPILE_BACKEND = "aot_eager"
RMS_EPS_BF16: float = 1.1920928955078125e-7
_FAST_MATH = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

_DUMMY_CACHE: dict[tuple[str, int, str, tuple[int, ...]], torch.Tensor] = {}


def _dummy_tensor(device: torch.device, dtype: torch.dtype = torch.float32, shape: tuple[int, ...] = (1,)) -> torch.Tensor:
    """Return a cached zero dummy tensor on `device` for optional CUDA pointers."""
    shape = tuple(shape)
    key = (str(device.type), -1 if device.index is None else int(device.index), str(dtype), shape)
    tensor = _DUMMY_CACHE.get(key)
    if tensor is None:
        tensor = torch.zeros(shape, device=device, dtype=dtype)
        _DUMMY_CACHE[key] = tensor
    return tensor


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def verify_tilelang_runtime() -> dict[str, object]:
    """Verify the pinned TileLang 0.1.15 runtime and compiler shared libraries."""
    expected_tree = "1cf8341470c3f7fa2d26270e810d13148e3ed945ab66a41ae43cd03d033cb0ad"
    expected_binaries = {
        "lib/libtilelang.so": "6b1d4267e5f46af4c21a97c5fd7dc3153423eafaad0bbc888c85a904752480ad",
        "lib/libtvm_compiler.so": "0df6c9f287f29ab42b29819dc84fb5a58772063fad502911ae8580a47c88bdcb",
        "lib/libtvm_runtime.so": "5fc2066d0456ca24fe7001d3358745fcf302104844e647108bca639236293f0f",
        "lib/tilelang_cython_wrapper.abi3.so": "cfaa52e9736c408b8d9684d5add4ca58617902ae8adb918105350920c55431a5",
    }
    root = Path(tilelang.__file__).resolve().parent
    files = {str(p.relative_to(root)): _sha256_file(p) for p in sorted(root.rglob("*.py"))}
    tree = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    binaries = {name: _sha256_file(root / name) for name in expected_binaries}
    if tilelang.__version__ != TILELANG_REQUIRED_VERSION or tree != expected_tree or binaries != expected_binaries:
        raise RuntimeError("TileLang compiler pin mismatch; use the verified TileLang 0.1.15 runtime")
    return {
        "version": TILELANG_REQUIRED_VERSION,
        "python_source_tree_sha256": tree,
        "compiler_binaries_sha256": binaries,
        "attention_backend": "tilelang",
        "graph_capture_backend": TORCH_COMPILE_BACKEND,
    }


TL_CUDA_PREAMBLE = r"""
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
namespace archlab_common {
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, off); }
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off)); }
    return v;
}
__device__ __forceinline__ void block_reduce_sum(float v, float* smem_warps) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_warps[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem_warps[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem_warps[0] = t;
    }
    __syncthreads();
}
__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem8) {
    block_reduce_sum(v, smem8);
    return smem8[0];
}
__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float out[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float in[8]) {
    uint4 v;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { b2[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1])); }
    *reinterpret_cast<uint4*>(ptr) = v;
}
__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float out[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}
__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, const float in[4]) {
    uint2 v;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
    b2[0] = __float22bfloat162_rn(make_float2(in[0], in[1]));
    b2[1] = __float22bfloat162_rn(make_float2(in[2], in[3]));
    *reinterpret_cast<uint2*>(ptr) = v;
}
template <bool BF16>
__device__ __forceinline__ float ld_s(const void* p, size_t o) {
    return BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[o]) : reinterpret_cast<const float*>(p)[o];
}
template <bool BF16>
__device__ __forceinline__ void st_s(const void* p, size_t o, float v) {
    if constexpr (BF16) reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(p))[o] = __float2bfloat16_rn(v);
    else reinterpret_cast<float*>(const_cast<void*>(p))[o] = v;
}
template <bool BF16>
__device__ __forceinline__ void ld_v4(const void* p, size_t o, float out[4]) {
    if constexpr (BF16) load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(p) + o, out);
    else {
        float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + o);
        out[0] = f.x; out[1] = f.y; out[2] = f.z; out[3] = f.w;
    }
}
template <bool BF16>
__device__ __forceinline__ void st_v4(const void* p, size_t o, const float v[4]) {
    if constexpr (BF16) store_bf16x4(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(p)) + o, v);
    else *reinterpret_cast<float4*>(reinterpret_cast<float*>(const_cast<void*>(p)) + o) = make_float4(v[0], v[1], v[2], v[3]);
}
} // namespace archlab_common
"""


ARCHLAB_OPS_CUDA = TL_CUDA_PREAMBLE + r"""
namespace archlab_ops {
using namespace archlab_common;
static constexpr float RMS_EPS_BF16 = 1.1920928955078125e-7f;

__device__ __forceinline__ void block_reduce_ml(float m, float l, float* smem_m, float* smem_l) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        float ol = __shfl_xor_sync(0xFFFFFFFFu, l, off);
        float nm = fmaxf(m, om);
        float nl = ((m > -1e29f) ? l * expf(m - nm) : 0.0f) + ((om > -1e29f) ? ol * expf(om - nm) : 0.0f);
        m = nm; l = nl;
    }
    if (lane == 0) { smem_m[wid] = m; smem_l[wid] = l; }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float wm = (lane < nwarps) ? smem_m[lane] : -1e30f;
        float wl = (lane < nwarps) ? smem_l[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            float ol = __shfl_xor_sync(0xFFFFFFFFu, wl, off);
            float nm = fmaxf(wm, om);
            float nl = ((wm > -1e29f) ? wl * expf(wm - nm) : 0.0f) + ((om > -1e29f) ? ol * expf(om - nm) : 0.0f);
            wm = nm; wl = nl;
        }
        if (lane == 0) { smem_m[0] = wm; smem_l[0] = wm + logf(fmaxf(wl, 1e-38f)); }
    }
    __syncthreads();
}

__device__ __forceinline__ void rms_norm_fwd_row(const void* x_ptr, const void* y_ptr, const void* rstd_ptr, int M, int D, float eps) {
    if (D <= 64) {
        int tx = static_cast<int>(threadIdx.x), sub = tx & 7, row = static_cast<int>(blockIdx.x) * 32 + (tx >> 3), D8 = D >> 3;
        bool active = (row < M);
        float v[8], ss = 0.0f;
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * D;
        __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(row) * D;
        if (active && sub < D8) {
            load_bf16x8(x + sub * 8, v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        float rstd = rsqrtf(ss / static_cast<float>(D) + eps);
        if (active && sub == 0) reinterpret_cast<float*>(const_cast<void*>(rstd_ptr))[row] = rstd;
        if (active && sub < D8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] *= rstd;
            store_bf16x8(y + sub * 8, v);
        }
        return;
    }
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), D8 = D >> 3;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * D;
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(row) * D;
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i8 = tx; i8 < D8; i8 += 256) {
        float v[8];
        load_bf16x8(x + i8 * 8, v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    block_reduce_sum(ss, smem);
    float rstd = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    if (tx == 0) reinterpret_cast<float*>(const_cast<void*>(rstd_ptr))[row] = rstd;
    for (int i8 = tx; i8 < D8; i8 += 256) {
        float v[8];
        load_bf16x8(x + i8 * 8, v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= rstd;
        store_bf16x8(y + i8 * 8, v);
    }
}

__device__ __forceinline__ void rms_norm_bwd_row(const void* dy_ptr, const void* x_ptr, const void* rstd_ptr, const void* dx_ptr, int M, int D) {
    if (D <= 64) {
        int tx = static_cast<int>(threadIdx.x), sub = tx & 7, row = static_cast<int>(blockIdx.x) * 32 + (tx >> 3), D8 = D >> 3;
        bool active = (row < M);
        float dv[8], xv[8], dot = 0.0f;
        const __nv_bfloat16* dy = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * D;
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * D;
        __nv_bfloat16* dx = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(row) * D;
        if (active && sub < D8) {
            load_bf16x8(dy + sub * 8, dv);
            load_bf16x8(x + sub * 8, xv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot += dv[k] * xv[k];
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (active && sub < D8) {
            float rstd = reinterpret_cast<const float*>(rstd_ptr)[row];
            float coeff = (dot / static_cast<float>(D)) * (rstd * rstd);
            #pragma unroll
            for (int k = 0; k < 8; ++k) dv[k] = rstd * (dv[k] - coeff * xv[k]);
            store_bf16x8(dx + sub * 8, dv);
        }
        return;
    }
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), D8 = D >> 3;
    const __nv_bfloat16* dy = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * D;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * D;
    __nv_bfloat16* dx = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(row) * D;
    float rstd = reinterpret_cast<const float*>(rstd_ptr)[row];
    __shared__ float smem[8];
    float dot = 0.0f;
    for (int i8 = tx; i8 < D8; i8 += 256) {
        float dv[8], xv[8];
        load_bf16x8(dy + i8 * 8, dv);
        load_bf16x8(x + i8 * 8, xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot += dv[k] * xv[k];
    }
    block_reduce_sum(dot, smem);
    float coeff = (smem[0] / static_cast<float>(D)) * (rstd * rstd);
    for (int i8 = tx; i8 < D8; i8 += 256) {
        float dv[8], xv[8];
        load_bf16x8(dy + i8 * 8, dv);
        load_bf16x8(x + i8 * 8, xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) dv[k] = rstd * (dv[k] - coeff * xv[k]);
        store_bf16x8(dx + i8 * 8, dv);
    }
}

__device__ __forceinline__ void qk_rmsnorm_rope_fwd(
    const void* q_ptr, const void* k_ptr, const void* cos_ptr, const void* sin_ptr,
    const void* q_out_ptr, const void* k_out_ptr, const void* q_rstd_ptr, const void* k_rstd_ptr,
    int BN, int S, int HQ, int HK, int has_cos_b, int apply_rope, float clip_threshold, float eps
) {
    int total_vecs = BN * (HQ + HK);
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= total_vecs) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int q_vecs = BN * HQ;
    bool is_q = wid < q_vecs;
    int local_wid = is_q ? wid : (wid - q_vecs);
    int tok = local_wid / (is_q ? HQ : HK);
    size_t cs_tok = static_cast<size_t>(has_cos_b ? tok : (tok % S)) * 128 + lane * 4;
    const __nv_bfloat16* in_p = reinterpret_cast<const __nv_bfloat16*>(is_q ? q_ptr : k_ptr) + static_cast<size_t>(local_wid) * 128 + lane * 4;
    __nv_bfloat16* out_p = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(is_q ? q_out_ptr : k_out_ptr)) + static_cast<size_t>(local_wid) * 128 + lane * 4;
    float* rstd_p = reinterpret_cast<float*>(const_cast<void*>(is_q ? q_rstd_ptr : k_rstd_ptr));
    float v[4];
    load_bf16x4(in_p, v);
    float ss = warp_reduce_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);
    if (lane == 0) rstd_p[local_wid] = rstd;
    float yn[4];
    if (clip_threshold > 0.0f) {
        float inv_c = 1.0f / clip_threshold;
        #pragma unroll
        for (int i = 0; i < 4; ++i) yn[i] = clip_threshold * tanhf((v[i] * rstd) * inv_c);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) yn[i] = v[i] * rstd;
    }
    if (apply_rope) {
        __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(yn[0], yn[1]));
        __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(yn[2], yn[3]));
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_tok;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_tok;
        float cv[4], sv[4];
        load_bf16x4(cp, cv);
        load_bf16x4(sp, sv);
        yn[0] = cv[0] * f01.x + sv[0] * f01.y;
        yn[1] = cv[1] * f01.y + sv[1] * f01.x;
        yn[2] = cv[2] * f23.x + sv[2] * f23.y;
        yn[3] = cv[3] * f23.y + sv[3] * f23.x;
    }
    store_bf16x4(out_p, yn);
}

__device__ __forceinline__ void qk_rmsnorm_rope_bwd(
    const void* dq_out_ptr, const void* dk_out_ptr, const void* q_ptr, const void* k_ptr,
    const void* cos_ptr, const void* sin_ptr, const void* q_rstd_ptr, const void* k_rstd_ptr,
    const void* dq_ptr, const void* dk_ptr,
    int BN, int S, int HQ, int HK, int has_cos_b, int apply_rope, float clip_threshold
) {
    int total_vecs = BN * (HQ + HK);
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= total_vecs) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int q_vecs = BN * HQ;
    bool is_q = wid < q_vecs;
    int local_wid = is_q ? wid : (wid - q_vecs);
    int tok = local_wid / (is_q ? HQ : HK);
    size_t cs_tok = static_cast<size_t>(has_cos_b ? tok : (tok % S)) * 128 + lane * 4;
    const __nv_bfloat16* dout_p = reinterpret_cast<const __nv_bfloat16*>(is_q ? dq_out_ptr : dk_out_ptr) + static_cast<size_t>(local_wid) * 128 + lane * 4;
    const __nv_bfloat16* in_p = reinterpret_cast<const __nv_bfloat16*>(is_q ? q_ptr : k_ptr) + static_cast<size_t>(local_wid) * 128 + lane * 4;
    __nv_bfloat16* dx_p = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(is_q ? dq_ptr : dk_ptr)) + static_cast<size_t>(local_wid) * 128 + lane * 4;
    float rstd = reinterpret_cast<const float*>(is_q ? q_rstd_ptr : k_rstd_ptr)[local_wid];
    float dy[4], x[4], dnorm[4];
    load_bf16x4(dout_p, dy);
    load_bf16x4(in_p, x);
    if (apply_rope) {
        const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_tok;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_tok;
        float cv[4], sv[4];
        load_bf16x4(cp, cv);
        load_bf16x4(sp, sv);
        dnorm[0] = cv[0] * dy[0] + sv[1] * dy[1];
        dnorm[1] = sv[0] * dy[0] + cv[1] * dy[1];
        dnorm[2] = cv[2] * dy[2] + sv[3] * dy[3];
        dnorm[3] = sv[2] * dy[2] + cv[3] * dy[3];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) dnorm[i] = dy[i];
    }
    if (clip_threshold > 0.0f) {
        float inv_c = 1.0f / clip_threshold;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float t = tanhf((x[i] * rstd) * inv_c);
            dnorm[i] *= (1.0f - t * t);
        }
    }
    float dot = warp_reduce_sum(dnorm[0]*x[0] + dnorm[1]*x[1] + dnorm[2]*x[2] + dnorm[3]*x[3]);
    float coeff = (dot * (1.0f / 128.0f)) * (rstd * rstd);
    float dx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) dx[i] = rstd * (dnorm[i] - coeff * x[i]);
    store_bf16x4(dx_p, dx);
}

__device__ __forceinline__ void xsa_gate_fwd(
    const void* out_ptr, const void* v_ptr, const void* alpha_ptr, const void* gate_ptr,
    const void* y_ptr, int BN, int HQ, int HK, int has_xsa, int has_gate, float xsa_eps, float gate_scale
) {
    int total_kv = BN * HK;
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= total_kv) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int tok = wid / HK, hk = wid % HK, G = HQ / HK;
    float vd[4] = {0, 0, 0, 0};
    if (has_xsa) {
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_ptr) + static_cast<size_t>(wid) * 128 + lane * 4;
        float vv[4];
        load_bf16x4(vp, vv);
        float sq = warp_reduce_sum(vv[0]*vv[0] + vv[1]*vv[1] + vv[2]*vv[2] + vv[3]*vv[3]);
        float inv_vn = 1.0f / fmaxf(sqrtf(sq), xsa_eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) vd[i] = vv[i] * inv_vn;
    }
    const __nv_bfloat16* out_b = reinterpret_cast<const __nv_bfloat16*>(out_ptr) + static_cast<size_t>(tok) * HQ * 128 + lane * 4;
    __nv_bfloat16* y_b = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(tok) * HQ * 128 + lane * 4;
    const float* ap = reinterpret_cast<const float*>(alpha_ptr);
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate_ptr) + static_cast<size_t>(tok) * HQ;
    for (int g = 0; g < G; ++g) {
        int hq = hk * G + g;
        float a[4];
        load_bf16x4(out_b + static_cast<size_t>(hq) * 128, a);
        if (has_xsa) {
            float alpha = tanhf(ap[hq]);
            float proj = warp_reduce_sum(a[0]*vd[0] + a[1]*vd[1] + a[2]*vd[2] + a[3]*vd[3]);
            float corr[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) corr[i] = alpha * proj * vd[i];
            __nv_bfloat162 c01 = __float22bfloat162_rn(make_float2(corr[0], corr[1]));
            __nv_bfloat162 c23 = __float22bfloat162_rn(make_float2(corr[2], corr[3]));
            float2 fc01 = __bfloat1622float2(c01), fc23 = __bfloat1622float2(c23);
            a[0] -= fc01.x; a[1] -= fc01.y; a[2] -= fc23.x; a[3] -= fc23.y;
        }
        if (has_gate) {
            float gl = __bfloat162float(gp[hq]);
            float gf = __bfloat162float(__float2bfloat16_rn(gate_scale / (1.0f + expf(-gl))));
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] *= gf;
        }
        store_bf16x4(y_b + static_cast<size_t>(hq) * 128, a);
    }
}

__device__ __forceinline__ void xsa_gate_bwd(
    const void* dy_ptr, const void* out_ptr, const void* v_ptr, const void* alpha_ptr, const void* gate_ptr,
    const void* dout_ptr, const void* dv_ptr, const void* dalpha_ptr, const void* dgate_ptr,
    int BN, int HQ, int HK, int has_xsa, int has_gate, float xsa_eps, float gate_scale
) {
    int total_kv = BN * HK;
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    int warp_in_cta = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    __shared__ float smem_alpha[8 * 32];
    if (static_cast<int>(threadIdx.x) < 8 * 32) smem_alpha[threadIdx.x] = 0.0f;
    __syncthreads();
    if (wid < total_kv) {
        int tok = wid / HK, hk = wid % HK, G = HQ / HK;
        float v[4], vd[4] = {0,0,0,0}, dvd[4] = {0,0,0,0}, v_sq = 0.0f, inv_vn = 0.0f;
        if (has_xsa) {
            load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(v_ptr) + static_cast<size_t>(wid) * 128 + lane * 4, v);
            v_sq = warp_reduce_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
            inv_vn = 1.0f / fmaxf(sqrtf(v_sq), xsa_eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) vd[i] = v[i] * inv_vn;
        }
        const __nv_bfloat16* dy_b = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(tok) * HQ * 128 + lane * 4;
        const __nv_bfloat16* out_b = reinterpret_cast<const __nv_bfloat16*>(out_ptr) + static_cast<size_t>(tok) * HQ * 128 + lane * 4;
        __nv_bfloat16* dout_b = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dout_ptr)) + static_cast<size_t>(tok) * HQ * 128 + lane * 4;
        const float* ap = reinterpret_cast<const float*>(alpha_ptr);
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate_ptr) + static_cast<size_t>(tok) * HQ;
        __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dgate_ptr)) + static_cast<size_t>(tok) * HQ;
        for (int g = 0; g < G; ++g) {
            int hq = hk * G + g;
            float a[4], dy[4], a_pre[4];
            load_bf16x4(out_b + static_cast<size_t>(hq) * 128, a);
            load_bf16x4(dy_b + static_cast<size_t>(hq) * 128, dy);
            float alpha = has_xsa ? tanhf(ap[hq]) : 0.0f, p_dot = 0.0f;
            if (has_xsa) {
                p_dot = warp_reduce_sum(a[0]*vd[0] + a[1]*vd[1] + a[2]*vd[2] + a[3]*vd[3]);
                float corr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) corr[i] = alpha * p_dot * vd[i];
                __nv_bfloat162 c01 = __float22bfloat162_rn(make_float2(corr[0], corr[1]));
                __nv_bfloat162 c23 = __float22bfloat162_rn(make_float2(corr[2], corr[3]));
                float2 fc01 = __bfloat1622float2(c01), fc23 = __bfloat1622float2(c23);
                a_pre[0] = a[0] - fc01.x; a_pre[1] = a[1] - fc01.y; a_pre[2] = a[2] - fc23.x; a_pre[3] = a[3] - fc23.y;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) a_pre[i] = a[i];
            }
            float da_pre[4];
            if (has_gate) {
                float gl = __bfloat162float(gp[hq]), sig = 1.0f / (1.0f + expf(-gl));
                float gf = __bfloat162float(__float2bfloat16_rn(gate_scale * sig));
                float dg_dot = warp_reduce_sum(dy[0]*a_pre[0] + dy[1]*a_pre[1] + dy[2]*a_pre[2] + dy[3]*a_pre[3]);
                if (lane == 0) dgp[hq] = __float2bfloat16_rn(dg_dot * gate_scale * sig * (1.0f - sig));
                #pragma unroll
                for (int i = 0; i < 4; ++i) da_pre[i] = dy[i] * gf;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) da_pre[i] = dy[i];
            }
            if (has_xsa) {
                float u_dot = warp_reduce_sum(da_pre[0]*vd[0] + da_pre[1]*vd[1] + da_pre[2]*vd[2] + da_pre[3]*vd[3]);
                if (lane == 0 && hq < 32) smem_alpha[warp_in_cta * 32 + hq] += (-u_dot * p_dot) * (1.0f - alpha * alpha);
                float da[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    da[i] = da_pre[i] - alpha * u_dot * vd[i];
                    dvd[i] += -alpha * (u_dot * a[i] + p_dot * da_pre[i]);
                }
                store_bf16x4(dout_b + static_cast<size_t>(hq) * 128, da);
            } else {
                store_bf16x4(dout_b + static_cast<size_t>(hq) * 128, da_pre);
            }
        }
        if (has_xsa) {
            __nv_bfloat16* dvp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dv_ptr)) + static_cast<size_t>(wid) * 128 + lane * 4;
            if (v_sq >= xsa_eps * xsa_eps) {
                float vd_dot = warp_reduce_sum(dvd[0]*vd[0] + dvd[1]*vd[1] + dvd[2]*vd[2] + dvd[3]*vd[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dvd[i] = (dvd[i] - vd[i] * vd_dot) * inv_vn;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) dvd[i] *= inv_vn;
            }
            store_bf16x4(dvp, dvd);
        }
    }
    if (has_xsa) {
        __syncthreads();
        int tx = static_cast<int>(threadIdx.x);
        if (tx < HQ && tx < 32) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += smem_alpha[w * 32 + tx];
            if (acc != 0.0f) atomicAdd(reinterpret_cast<float*>(const_cast<void*>(dalpha_ptr)) + tx, acc);
        }
    }
}

__device__ __forceinline__ void dual_scale_add_fwd(const void* a_ptr, const void* b_ptr, const void* sa_ptr, const void* sb_ptr, const void* out_ptr, int N8, int round_bf16) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i8 >= N8) return;
    float sa = reinterpret_cast<const float*>(sa_ptr)[0], sb = reinterpret_cast<const float*>(sb_ptr)[0];
    if (round_bf16) { sa = __bfloat162float(__float2bfloat16_rn(sa)); sb = __bfloat162float(__float2bfloat16_rn(sb)); }
    float av[8], bv[8], ov[8];
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(i8) * 8, av);
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(i8) * 8, bv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = sa * av[k] + sb * bv[k];
    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(i8) * 8, ov);
}

__device__ __forceinline__ void dual_scale_add_bwd(
    const void* dy_ptr, const void* a_ptr, const void* b_ptr, const void* sa_ptr, const void* sb_ptr,
    const void* da_ptr, const void* db_ptr, const void* dsa_ptr, const void* dsb_ptr, int N8, int grad_scales, int round_bf16
) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    float loc_a = 0.0f, loc_b = 0.0f;
    if (i8 < N8) {
        float sa = reinterpret_cast<const float*>(sa_ptr)[0], sb = reinterpret_cast<const float*>(sb_ptr)[0];
        if (round_bf16) { sa = __bfloat162float(__float2bfloat16_rn(sa)); sb = __bfloat162float(__float2bfloat16_rn(sb)); }
        float dy[8], da[8], db[8];
        load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(i8) * 8, dy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { da[k] = dy[k] * sa; db[k] = dy[k] * sb; }
        store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(da_ptr)) + static_cast<size_t>(i8) * 8, da);
        store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(db_ptr)) + static_cast<size_t>(i8) * 8, db);
        if (grad_scales) {
            float av[8], bv[8];
            load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(i8) * 8, av);
            load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(i8) * 8, bv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { loc_a += dy[k] * av[k]; loc_b += dy[k] * bv[k]; }
        }
    }
    if (grad_scales) {
        __shared__ float sa_smem[8], sb_smem[8];
        block_reduce_sum(loc_a, sa_smem);
        float sa_blk = sa_smem[0];
        block_reduce_sum(loc_b, sb_smem);
        if (threadIdx.x == 0) {
            atomicAdd(reinterpret_cast<float*>(const_cast<void*>(dsa_ptr)), sa_blk);
            atomicAdd(reinterpret_cast<float*>(const_cast<void*>(dsb_ptr)), sb_smem[0]);
        }
    }
}

__device__ __forceinline__ void scaled_add_fwd(const void* a_ptr, const void* b_ptr, const void* s_ptr, const void* out_ptr, int N8, int has_a) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i8 >= N8) return;
    float s = reinterpret_cast<const float*>(s_ptr)[0], av[8], bv[8], ov[8];
    if (has_a) load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(i8) * 8, av);
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(i8) * 8, bv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = has_a ? (av[k] + s * bv[k]) : (s * bv[k]);
    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(i8) * 8, ov);
}

__device__ __forceinline__ void scaled_add_bwd(
    const void* dy_ptr, const void* b_ptr, const void* s_ptr, const void* db_ptr, const void* ds_ptr, int N8
) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    float loc = 0.0f;
    if (i8 < N8) {
        float s = reinterpret_cast<const float*>(s_ptr)[0], dy[8], bv[8], db[8];
        load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(i8) * 8, dy);
        load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(i8) * 8, bv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { db[k] = dy[k] * s; loc += dy[k] * bv[k]; }
        store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(db_ptr)) + static_cast<size_t>(i8) * 8, db);
    }
    __shared__ float smem[8];
    block_reduce_sum(loc, smem);
    if (threadIdx.x == 0) atomicAdd(reinterpret_cast<float*>(const_cast<void*>(ds_ptr)), smem[0]);
}

__device__ __forceinline__ void sigmoid_mul_fwd_row(const void* a_ptr, const void* g_ptr, const void* y_ptr, int N8) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i8 >= N8) return;
    float av[8], gv[8], yv[8];
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(i8) * 8, av);
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(g_ptr) + static_cast<size_t>(i8) * 8, gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) yv[k] = av[k] / (1.0f + expf(-gv[k]));
    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(i8) * 8, yv);
}

__device__ __forceinline__ void sigmoid_mul_bwd_row(
    const void* dy_ptr, const void* a_ptr, const void* g_ptr, const void* da_ptr, const void* dg_ptr, int N8
) {
    int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i8 >= N8) return;
    float dy[8], av[8], gv[8], da[8], dg[8];
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(i8) * 8, dy);
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(i8) * 8, av);
    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(g_ptr) + static_cast<size_t>(i8) * 8, gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float s = 1.0f / (1.0f + expf(-gv[k]));
        da[k] = dy[k] * s;
        dg[k] = dy[k] * av[k] * s * (1.0f - s);
    }
    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(da_ptr)) + static_cast<size_t>(i8) * 8, da);
    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dg_ptr)) + static_cast<size_t>(i8) * 8, dg);
}

template <int VEC>
__device__ __forceinline__ void ld_bf16v(const __nv_bfloat16* p, float out[VEC]) {
    if constexpr (VEC == 4) load_bf16x4(p, out);
    else { float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); out[0] = f.x; out[1] = f.y; }
}
template <int VEC>
__device__ __forceinline__ void st_bf16v(__nv_bfloat16* p, const float in[VEC]) {
    if constexpr (VEC == 4) store_bf16x4(p, in);
    else *reinterpret_cast<__nv_bfloat162*>(p) = __float22bfloat162_rn(make_float2(in[0], in[1]));
}
template <int VEC, bool BWD>
__device__ __forceinline__ void apply_split_rope(
    float v[VEC], const __nv_bfloat16* cp, const __nv_bfloat16* sp, int lane
) {
    float c[VEC], s[VEC];
    ld_bf16v<VEC>(cp, c);
    ld_bf16v<VEC>(sp, s);
    float sign = BWD ? ((lane < 16) ? 1.0f : -1.0f) : ((lane < 16) ? -1.0f : 1.0f);
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v[j], 16);
        float ps = BWD ? __shfl_xor_sync(0xFFFFFFFFu, s[j], 16) : s[j];
        v[j] = v[j] * c[j] + sign * pv * ps;
    }
}

template <int D, bool BWD>
__device__ __forceinline__ void gqa_qkv_split_rope_impl(
    const void* proj_ptr, const void* q_ptr, const void* k_ptr, const void* v_ptr,
    const void* cos_ptr, const void* sin_ptr, int BN, int S, int HQ, int HK, int has_cos_b
) {
    constexpr int VEC = D / 32;
    int G = HQ / HK, per_kv = G + 2, wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= BN * HK * per_kv) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int slots_tok = HK * per_kv, tok = wid / slots_tok, rem = wid - tok * slots_tok, hk = rem / per_kv, slot = rem - hk * per_kv, s = tok % S;
    size_t cs_off = static_cast<size_t>(has_cos_b ? tok : s) * D + lane * VEC, proj_off = static_cast<size_t>(wid) * D + lane * VEC;
    size_t qkv_off = (slot < G) ? (static_cast<size_t>(tok) * HQ + hk * G + slot) * D + lane * VEC : (static_cast<size_t>(tok) * HK + hk) * D + lane * VEC;
    const void* qkv_p = (slot < G) ? q_ptr : ((slot == G) ? k_ptr : v_ptr);
    const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_off;
    const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_off;
    float x[VEC];
    if constexpr (!BWD) {
        ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(proj_ptr) + proj_off, x);
        if (slot <= G) apply_split_rope<VEC, false>(x, cp, sp, lane);
        st_bf16v<VEC>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(qkv_p)) + qkv_off, x);
    } else {
        ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(qkv_p) + qkv_off, x);
        if (slot <= G) apply_split_rope<VEC, true>(x, cp, sp, lane);
        st_bf16v<VEC>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(proj_ptr)) + proj_off, x);
    }
}

template <int D, bool BWD>
__device__ __forceinline__ void rope_qk_impl(
    const void* iq_ptr, const void* ik_ptr, const void* cos_ptr, const void* sin_ptr,
    const void* oq_ptr, const void* ok_ptr, int BN, int S, int HQ, int HK, int has_cos_b
) {
    constexpr int VEC = D / 32;
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= BN * (HQ + HK)) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    bool is_q = wid < BN * HQ;
    int lwid = is_q ? wid : (wid - BN * HQ), tok = lwid / (is_q ? HQ : HK), s = tok % S;
    size_t cs_off = static_cast<size_t>(has_cos_b ? tok : s) * D + lane * VEC, off = static_cast<size_t>(lwid) * D + lane * VEC;
    float x[VEC];
    ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(is_q ? iq_ptr : ik_ptr) + off, x);
    apply_split_rope<VEC, BWD>(x, reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_off, reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_off, lane);
    st_bf16v<VEC>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(is_q ? oq_ptr : ok_ptr)) + off, x);
}

template <int D, bool W_BF16>
__device__ __forceinline__ void weighted_qk_norm_rope_fwd(
    const void* q_ptr, const void* k_ptr, const void* qw_ptr, const void* kw_ptr,
    const void* cos_ptr, const void* sin_ptr, const void* qo_ptr, const void* ko_ptr,
    const void* qr_ptr, const void* kr_ptr, int BN, int S, int HQ, int HK, int has_cos_b, float eps
) {
    constexpr int VEC = D / 32;
    int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= BN * (HQ + HK)) return;
    int lane = static_cast<int>(threadIdx.x) & 31;
    bool is_q = wid < BN * HQ;
    int lwid = is_q ? wid : (wid - BN * HQ), tok = lwid / (is_q ? HQ : HK), s = tok % S;
    size_t off = static_cast<size_t>(lwid) * D + lane * VEC, cs_off = static_cast<size_t>(has_cos_b ? tok : s) * D + lane * VEC;
    float v[VEC], yn[VEC], ss = 0.0f;
    ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(is_q ? q_ptr : k_ptr) + off, v);
    #pragma unroll
    for (int j = 0; j < VEC; ++j) ss += v[j] * v[j];
    float rstd = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(D) + eps);
    if (lane == 0) reinterpret_cast<float*>(const_cast<void*>(is_q ? qr_ptr : kr_ptr))[lwid] = rstd;
    const void* wp = is_q ? qw_ptr : kw_ptr;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        float nv = __bfloat162float(__float2bfloat16_rn(v[j] * rstd));
        yn[j] = __bfloat162float(__float2bfloat16_rn(nv * ld_s<W_BF16>(wp, lane * VEC + j)));
    }
    apply_split_rope<VEC, false>(yn, reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_off, reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_off, lane);
    st_bf16v<VEC>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(is_q ? qo_ptr : ko_ptr)) + off, yn);
}

template <int D, bool W_BF16>
__device__ __forceinline__ void weighted_qk_norm_rope_bwd(
    const void* dqo_ptr, const void* dko_ptr, const void* q_ptr, const void* k_ptr,
    const void* qw_ptr, const void* kw_ptr, const void* cos_ptr, const void* sin_ptr,
    const void* qr_ptr, const void* kr_ptr, const void* dq_ptr, const void* dk_ptr,
    const void* dqw_part_ptr, const void* dkw_part_ptr, int BN, int S, int HQ, int HK, int has_cos_b, int grid_m
) {
    constexpr int VEC = D / 32;
    __shared__ float smem_qw[128], smem_kw[128], smem_dqw[8][128], smem_dkw[8][128];
    int bx = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), wid_blk = tx >> 5, lane = tx & 31;
    for (int idx = tx; idx < 8 * D; idx += 256) { (&smem_dqw[0][0])[idx] = 0.0f; (&smem_dkw[0][0])[idx] = 0.0f; }
    if (tx < D) { smem_qw[tx] = ld_s<W_BF16>(qw_ptr, tx); smem_kw[tx] = ld_s<W_BF16>(kw_ptr, tx); }
    __syncthreads();
    for (int tok = bx; tok < BN; tok += grid_m) {
        size_t cs_off = static_cast<size_t>(has_cos_b ? tok : (tok % S)) * D + lane * VEC;
        const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_off;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_off;
        for (int h = wid_blk; h < HQ + HK; h += 8) {
            bool is_q = h < HQ;
            size_t lwid = is_q ? (static_cast<size_t>(tok) * HQ + h) : (static_cast<size_t>(tok) * HK + (h - HQ));
            size_t off = lwid * D + lane * VEC;
            float dy[VEC], x[VEC], dx[VEC];
            ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(is_q ? dqo_ptr : dko_ptr) + off, dy);
            ld_bf16v<VEC>(reinterpret_cast<const __nv_bfloat16*>(is_q ? q_ptr : k_ptr) + off, x);
            apply_split_rope<VEC, true>(dy, cp, sp, lane);
            float rstd = reinterpret_cast<const float*>(is_q ? qr_ptr : kr_ptr)[lwid];
            const float* sw = is_q ? smem_qw : smem_kw;
            float* sdw = is_q ? smem_dqw[wid_blk] : smem_dkw[wid_blk];
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                int di = lane * VEC + j;
                float nv = __bfloat162float(__float2bfloat16_rn(x[j] * rstd));
                sdw[di] += dy[j] * nv;
                dot += dy[j] * sw[di] * x[j];
            }
            float coeff = (warp_reduce_sum(dot) / static_cast<float>(D)) * (rstd * rstd);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) dx[j] = rstd * (dy[j] * sw[lane * VEC + j] - coeff * x[j]);
            st_bf16v<VEC>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(is_q ? dq_ptr : dk_ptr)) + off, dx);
        }
    }
    __syncthreads();
    if (tx < D) {
        float sq = 0.0f, sk = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sq += smem_dqw[w][tx]; sk += smem_dkw[w][tx]; }
        reinterpret_cast<float*>(const_cast<void*>(dqw_part_ptr))[static_cast<size_t>(bx) * D + tx] = sq;
        reinterpret_cast<float*>(const_cast<void*>(dkw_part_ptr))[static_cast<size_t>(bx) * D + tx] = sk;
    }
}

__device__ __forceinline__ float softcap_val(float raw, int mode, float a, float b, float c, float* d_draw) {
    if (mode == 0) {
        float sig = 1.0f / (1.0f + expf(-(raw + b) / c));
        if (d_draw) *d_draw = (a / c) * sig * (1.0f - sig);
        return a * sig;
    } else if (mode == 1) {
        float t = tanhf(raw / a);
        if (d_draw) *d_draw = 1.0f - t * t;
        return a * t;
    } else {
        if (d_draw) *d_draw = 1.0f;
        return raw;
    }
}

__device__ __forceinline__ void fused_distill_row(
    const void* raw_s_ptr, const void* raw_t_ptr, const void* labels_ptr, const void* mask_ptr,
    const void* ds_ptr, const void* ce_ptr, const void* kl_ptr,
    int V, int valid_vocab, int has_alpha, float alpha, float temperature, float inv_norm,
    int softcap_mode, float a, float b, float c, int compute_ds
) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), V8 = V >> 3, valid8 = valid_vocab >> 3;
    float msk = reinterpret_cast<const float*>(mask_ptr)[row];
    if (msk == 0.0f) {
        if (tx == 0) {
            reinterpret_cast<float*>(const_cast<void*>(ce_ptr))[row] = 0.0f;
            reinterpret_cast<float*>(const_cast<void*>(kl_ptr))[row] = 0.0f;
        }
        if (compute_ds) {
            uint4 zero = make_uint4(0, 0, 0, 0);
            uint4* ds8 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(ds_ptr)) + static_cast<size_t>(row) * V);
            for (int i = tx; i < V8; i += 256) ds8[i] = zero;
        }
        return;
    }
    const __nv_bfloat16* rs = reinterpret_cast<const __nv_bfloat16*>(raw_s_ptr) + static_cast<size_t>(row) * V;
    const __nv_bfloat16* rt = reinterpret_cast<const __nv_bfloat16*>(raw_t_ptr) + static_cast<size_t>(row) * V;
    int64_t lbl = reinterpret_cast<const int64_t*>(labels_ptr)[row];
    float inv_T = 1.0f / temperature;
    bool same_T = (fabsf(temperature - 1.0f) < 1e-6f);
    __shared__ float smem_m[8], smem_l[8], smem_scalars[4];
    float ms = -1e30f, ls = 0.0f, mst = -1e30f, lst = 0.0f, mt = -1e30f, lt = 0.0f;
    auto upd = [](float& m, float& l, float val) {
        float nm = fmaxf(m, val);
        l = ((m > -1e29f) ? l * expf(m - nm) : 0.0f) + expf(val - nm);
        m = nm;
    };
    for (int i = tx; i < valid8; i += 256) {
        float sv[8];
        load_bf16x8(rs + i * 8, sv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float lg = softcap_val(sv[k], softcap_mode, a, b, c, nullptr);
            upd(ms, ls, lg);
            if (has_alpha && !same_T) upd(mst, lst, lg * inv_T);
        }
        if (has_alpha) {
            float tv[8];
            load_bf16x8(rt + i * 8, tv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float lgt = softcap_val(tv[k], softcap_mode, a, b, c, nullptr);
                upd(mt, lt, lgt * inv_T);
            }
        }
    }
    int tail_base = valid8 * 8;
    if (tail_base + tx < valid_vocab) {
        float lg = softcap_val(__bfloat162float(rs[tail_base + tx]), softcap_mode, a, b, c, nullptr);
        upd(ms, ls, lg);
        if (has_alpha && !same_T) upd(mst, lst, lg * inv_T);
        if (has_alpha) {
            float lgt = softcap_val(__bfloat162float(rt[tail_base + tx]), softcap_mode, a, b, c, nullptr);
            upd(mt, lt, lgt * inv_T);
        }
    }
    block_reduce_ml(ms, ls, smem_m, smem_l);
    if (tx == 0) smem_scalars[0] = smem_l[0];
    if (has_alpha) {
        if (same_T) { if (tx == 0) smem_scalars[1] = smem_scalars[0]; }
        else { block_reduce_ml(mst, lst, smem_m, smem_l); if (tx == 0) smem_scalars[1] = smem_l[0]; }
        block_reduce_ml(mt, lt, smem_m, smem_l);
        if (tx == 0) smem_scalars[2] = smem_l[0];
    }
    __syncthreads();
    float lse_s = smem_scalars[0], lse_st = has_alpha ? smem_scalars[1] : lse_s, lse_t = has_alpha ? smem_scalars[2] : 0.0f;
    if (tx == 0) {
        float lg_y = (lbl >= 0 && lbl < valid_vocab) ? softcap_val(__bfloat162float(rs[lbl]), softcap_mode, a, b, c, nullptr) : 0.0f;
        reinterpret_cast<float*>(const_cast<void*>(ce_ptr))[row] = (lse_s - lg_y) * msk;
    }
    __syncthreads();
    if (!compute_ds && !has_alpha) {
        if (tx == 0) reinterpret_cast<float*>(const_cast<void*>(kl_ptr))[row] = 0.0f;
        return;
    }
    __nv_bfloat16* ds = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(ds_ptr)) + static_cast<size_t>(row) * V;
    float row_scale = msk * inv_norm, kl_acc = 0.0f;
    for (int i = tx; i < valid8; i += 256) {
        float sv[8], tv[8], dout[8];
        load_bf16x8(rs + i * 8, sv);
        if (has_alpha) load_bf16x8(rt + i * 8, tv);
        int base_v = i * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float ddraw = 0.0f;
            float lg_s = softcap_val(sv[k], softcap_mode, a, b, c, compute_ds ? &ddraw : nullptr);
            float p_t = 0.0f, logp_t = 0.0f, logp_st = 0.0f;
            if (has_alpha) {
                float lg_t = softcap_val(tv[k], softcap_mode, a, b, c, nullptr);
                logp_t = lg_t * inv_T - lse_t;
                logp_st = lg_s * inv_T - lse_st;
                p_t = expf(logp_t);
                kl_acc += p_t * (logp_t - logp_st);
            }
            if (compute_ds) {
                float p_s = expf(lg_s - lse_s);
                float grad = (1.0f - alpha) * (p_s - ((base_v + k == lbl) ? 1.0f : 0.0f));
                if (has_alpha) grad += alpha * temperature * (expf(logp_st) - p_t);
                dout[k] = grad * row_scale * ddraw;
            }
        }
        if (compute_ds) store_bf16x8(ds + base_v, dout);
    }
    if (tail_base + tx < valid_vocab) {
        int col = tail_base + tx;
        float ddraw = 0.0f;
        float lg_s = softcap_val(__bfloat162float(rs[col]), softcap_mode, a, b, c, compute_ds ? &ddraw : nullptr);
        float p_t = 0.0f, logp_t = 0.0f, logp_st = 0.0f;
        if (has_alpha) {
            float lg_t = softcap_val(__bfloat162float(rt[col]), softcap_mode, a, b, c, nullptr);
            logp_t = lg_t * inv_T - lse_t;
            logp_st = lg_s * inv_T - lse_st;
            p_t = expf(logp_t);
            kl_acc += p_t * (logp_t - logp_st);
        }
        if (compute_ds) {
            float p_s = expf(lg_s - lse_s);
            float grad = (1.0f - alpha) * (p_s - ((col == lbl) ? 1.0f : 0.0f));
            if (has_alpha) grad += alpha * temperature * (expf(logp_st) - p_t);
            ds[col] = __float2bfloat16_rn(grad * row_scale * ddraw);
        }
    }
    if (compute_ds && valid_vocab + tx < V) {
        for (int col = valid_vocab + tx; col < V; col += 256) ds[col] = __float2bfloat16_rn(0.0f);
    }
    if (has_alpha) {
        block_reduce_sum(kl_acc, smem_m);
        if (tx == 0) reinterpret_cast<float*>(const_cast<void*>(kl_ptr))[row] = smem_m[0] * msk * temperature * temperature;
    } else if (tx == 0) {
        reinterpret_cast<float*>(const_cast<void*>(kl_ptr))[row] = 0.0f;
    }
}

template <bool TO_FP32>
__device__ __forceinline__ void multi_tensor_cast_bf16_fp32(const void* desc_ptr, int n_tensors) {
    const int64_t* desc = reinterpret_cast<const int64_t*>(desc_ptr);
    int wid_global = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    int grid_threads = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int t = 0; t < n_tensors; ++t) {
        size_t src_addr = static_cast<size_t>(desc[t * 3 + 0]);
        size_t dst_addr = static_cast<size_t>(desc[t * 3 + 1]);
        size_t n = static_cast<size_t>(desc[t * 3 + 2]);
        if (((n & 7u) == 0u) && ((src_addr & 15u) == 0u) && ((dst_addr & 15u) == 0u)) {
            size_t n8 = n >> 3;
            for (size_t i8 = static_cast<size_t>(wid_global); i8 < n8; i8 += static_cast<size_t>(grid_threads)) {
                float v[8];
                if constexpr (TO_FP32) {
                    load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(src_addr) + i8 * 8, v);
                    float* d = reinterpret_cast<float*>(dst_addr) + i8 * 8;
                    *reinterpret_cast<float4*>(d) = make_float4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<float4*>(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
                } else {
                    const float* s = reinterpret_cast<const float*>(src_addr) + i8 * 8;
                    float4 f0 = *reinterpret_cast<const float4*>(s), f1 = *reinterpret_cast<const float4*>(s + 4);
                    v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
                    v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
                    store_bf16x8(reinterpret_cast<__nv_bfloat16*>(dst_addr) + i8 * 8, v);
                }
            }
        } else {
            for (size_t i = static_cast<size_t>(wid_global); i < n; i += static_cast<size_t>(grid_threads)) {
                if constexpr (TO_FP32) reinterpret_cast<float*>(dst_addr)[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src_addr)[i]);
                else reinterpret_cast<__nv_bfloat16*>(dst_addr)[i] = __float2bfloat16_rn(reinterpret_cast<const float*>(src_addr)[i]);
            }
        }
    }
}
} // namespace archlab_ops
"""


ARCHLAB_INK2_OPS_CUDA = TL_CUDA_PREAMBLE + r"""
namespace archlab_ink2 {
using namespace archlab_common;

__device__ __forceinline__ void softcapped_swiglu_fwd_row(const void* gu_ptr, const void* out_ptr, int M, int I, float g_cap, float u_cap) {
    int row = static_cast<int>(blockIdx.x);
    int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= M || col8 >= (I >> 3)) return;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gu_ptr) + static_cast<size_t>(row) * (2 * I) + col8 * 8;
    const __nv_bfloat16* up = gp + I;
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(row) * I + col8 * 8;
    float g[8], u[8], o[8];
    load_bf16x8(gp, g);
    load_bf16x8(up, u);
    float inv_g = (g_cap > 0.0f) ? (1.0f / g_cap) : 0.0f;
    float inv_u = (u_cap > 0.0f) ? (1.0f / u_cap) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = 1.0f / (1.0f + expf(-g[k]));
        float act = (g_cap > 0.0f) ? (g_cap * tanhf(g[k] * inv_g) * sig) : (g[k] * sig);
        if (g_cap < -0.5f) act = __bfloat162float(__float2bfloat16_rn(act));
        float su = (u_cap > 0.0f) ? (u_cap * tanhf(u[k] * inv_u)) : u[k];
        o[k] = act * su;
    }
    store_bf16x8(op, o);
}

__device__ __forceinline__ void softcapped_swiglu_bwd_row(const void* dy_ptr, const void* gu_ptr, const void* dgu_ptr, int M, int I, float g_cap, float u_cap) {
    int row = static_cast<int>(blockIdx.x);
    int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= M || col8 >= (I >> 3)) return;
    const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * I + col8 * 8;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gu_ptr) + static_cast<size_t>(row) * (2 * I) + col8 * 8;
    const __nv_bfloat16* up = gp + I;
    __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dgu_ptr)) + static_cast<size_t>(row) * (2 * I) + col8 * 8;
    __nv_bfloat16* dup = dgp + I;
    float dy[8], g[8], u[8], dg[8], du[8];
    load_bf16x8(dyp, dy);
    load_bf16x8(gp, g);
    load_bf16x8(up, u);
    float inv_g = (g_cap > 0.0f) ? (1.0f / g_cap) : 0.0f;
    float inv_u = (u_cap > 0.0f) ? (1.0f / u_cap) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = 1.0f / (1.0f + expf(-g[k]));
        float tg = (g_cap > 0.0f) ? tanhf(g[k] * inv_g) : 0.0f;
        float tu = (u_cap > 0.0f) ? tanhf(u[k] * inv_u) : 0.0f;
        float sg = (g_cap > 0.0f) ? (g_cap * tg) : g[k];
        float su = (u_cap > 0.0f) ? (u_cap * tu) : u[k];
        float d_sg = 1.0f - tg * tg;
        float d_su = 1.0f - tu * tu;
        du[k] = dy[k] * sg * sig * d_su;
        dg[k] = dy[k] * su * sig * (d_sg + sg * (1.0f - sig));
    }
    store_bf16x8(dgp, dg);
    store_bf16x8(dup, du);
}

__device__ __forceinline__ void short_conv4_fwd(const void* x_ptr, const void* wt_ptr, const void* out_ptr, int B, int S, int D) {
    int num_tt = (S + 31) >> 5, bx = static_cast<int>(blockIdx.x), b = bx / num_tt, t0 = (bx % num_tt) * 32;
    int d8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (b >= B || d8 >= (D >> 3)) return;
    int d = d8 * 8;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(b) * S * D + d;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(b) * S * D + d;
    const float* wt = reinterpret_cast<const float*>(wt_ptr) + d;
    float w0[8], w1[8], w2[8], w3[8];
    *reinterpret_cast<float4*>(w0) = *reinterpret_cast<const float4*>(wt);
    *reinterpret_cast<float4*>(w0 + 4) = *reinterpret_cast<const float4*>(wt + 4);
    *reinterpret_cast<float4*>(w1) = *reinterpret_cast<const float4*>(wt + D);
    *reinterpret_cast<float4*>(w1 + 4) = *reinterpret_cast<const float4*>(wt + D + 4);
    *reinterpret_cast<float4*>(w2) = *reinterpret_cast<const float4*>(wt + 2 * D);
    *reinterpret_cast<float4*>(w2 + 4) = *reinterpret_cast<const float4*>(wt + 2 * D + 4);
    *reinterpret_cast<float4*>(w3) = *reinterpret_cast<const float4*>(wt + 3 * D);
    *reinterpret_cast<float4*>(w3 + 4) = *reinterpret_cast<const float4*>(wt + 3 * D + 4);
    float h0[8] = {0}, h1[8] = {0}, h2[8] = {0};
    if (t0 >= 3) load_bf16x8(xb + static_cast<size_t>(t0 - 3) * D, h0);
    if (t0 >= 2) load_bf16x8(xb + static_cast<size_t>(t0 - 2) * D, h1);
    if (t0 >= 1) load_bf16x8(xb + static_cast<size_t>(t0 - 1) * D, h2);
    const float inv_s5 = 0.44721359549995793f;
    int t_end = min(S, t0 + 32);
    for (int t = t0; t < t_end; ++t) {
        float xt[8], yt[8];
        load_bf16x8(xb + static_cast<size_t>(t) * D, xt);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float c = w0[k] * h0[k] + w1[k] * h1[k] + w2[k] * h2[k] + w3[k] * xt[k];
            yt[k] = (c + xt[k]) * inv_s5;
            h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = xt[k];
        }
        store_bf16x8(ob + static_cast<size_t>(t) * D, yt);
    }
}

__device__ __forceinline__ void short_conv4_bwd(
    const void* dy_ptr, const void* x_ptr, const void* wt_ptr,
    const void* dx_ptr, const void* dwt_ptr, int B, int S, int D
) {
    int num_tt = (S + 31) >> 5, bx = static_cast<int>(blockIdx.x), b = bx / num_tt, t0 = (bx % num_tt) * 32;
    int d8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (b >= B || d8 >= (D >> 3)) return;
    int d = d8 * 8;
    const __nv_bfloat16* dyb = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(b) * S * D + d;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(b) * S * D + d;
    __nv_bfloat16* dxb = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(b) * S * D + d;
    const float* wt = reinterpret_cast<const float*>(wt_ptr) + d;
    float* dwt = reinterpret_cast<float*>(const_cast<void*>(dwt_ptr)) + d;
    float w0[8], w1[8], w2[8], w3[8];
    *reinterpret_cast<float4*>(w0) = *reinterpret_cast<const float4*>(wt);
    *reinterpret_cast<float4*>(w0 + 4) = *reinterpret_cast<const float4*>(wt + 4);
    *reinterpret_cast<float4*>(w1) = *reinterpret_cast<const float4*>(wt + D);
    *reinterpret_cast<float4*>(w1 + 4) = *reinterpret_cast<const float4*>(wt + D + 4);
    *reinterpret_cast<float4*>(w2) = *reinterpret_cast<const float4*>(wt + 2 * D);
    *reinterpret_cast<float4*>(w2 + 4) = *reinterpret_cast<const float4*>(wt + 2 * D + 4);
    *reinterpret_cast<float4*>(w3) = *reinterpret_cast<const float4*>(wt + 3 * D);
    *reinterpret_cast<float4*>(w3 + 4) = *reinterpret_cast<const float4*>(wt + 3 * D + 4);
    const float inv_s5 = 0.44721359549995793f;
    float h0[8] = {0}, h1[8] = {0}, h2[8] = {0};
    if (t0 >= 3) load_bf16x8(xb + static_cast<size_t>(t0 - 3) * D, h0);
    if (t0 >= 2) load_bf16x8(xb + static_cast<size_t>(t0 - 2) * D, h1);
    if (t0 >= 1) load_bf16x8(xb + static_cast<size_t>(t0 - 1) * D, h2);
    float ldw0[8] = {0}, ldw1[8] = {0}, ldw2[8] = {0}, ldw3[8] = {0};
    int t_end = min(S, t0 + 32);
    for (int t = t0; t < t_end; ++t) {
        float dy0[8], dy1[8] = {0}, dy2[8] = {0}, dy3[8] = {0}, xt[8], dx_v[8];
        load_bf16x8(dyb + static_cast<size_t>(t) * D, dy0);
        if (t + 1 < S) load_bf16x8(dyb + static_cast<size_t>(t + 1) * D, dy1);
        if (t + 2 < S) load_bf16x8(dyb + static_cast<size_t>(t + 2) * D, dy2);
        if (t + 3 < S) load_bf16x8(dyb + static_cast<size_t>(t + 3) * D, dy3);
        load_bf16x8(xb + static_cast<size_t>(t) * D, xt);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dx_v[k] = (dy0[k] * (1.0f + w3[k]) + dy1[k] * w2[k] + dy2[k] * w1[k] + dy3[k] * w0[k]) * inv_s5;
            float dys = dy0[k] * inv_s5;
            ldw0[k] += dys * h0[k]; ldw1[k] += dys * h1[k]; ldw2[k] += dys * h2[k]; ldw3[k] += dys * xt[k];
            h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = xt[k];
        }
        store_bf16x8(dxb + static_cast<size_t>(t) * D, dx_v);
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (ldw0[k] != 0.0f) atomicAdd(dwt + k, ldw0[k]);
        if (ldw1[k] != 0.0f) atomicAdd(dwt + D + k, ldw1[k]);
        if (ldw2[k] != 0.0f) atomicAdd(dwt + 2 * D + k, ldw2[k]);
        if (ldw3[k] != 0.0f) atomicAdd(dwt + 3 * D + k, ldw3[k]);
    }
}

__device__ __forceinline__ void dyn_short_conv4_fwd(const void* x_ptr, const void* wdyn_ptr, const void* ws_ptr, const void* out_ptr, int B, int S, int H) {
    int num_tt = (S + 31) >> 5, total_tasks = B * num_tt * H, task = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (task >= total_tasks) return;
    int lane = static_cast<int>(threadIdx.x) & 31, h = task % H, rem = task / H, t0 = (rem % num_tt) * 32, b = rem / num_tt;
    int C = H * 128, col = h * 128 + lane * 4;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(b) * S * C + col;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(b) * S * C + col;
    const float* wd_base = reinterpret_cast<const float*>(wdyn_ptr) + (static_cast<size_t>(b) * S * H + h) * 4;
    const float* ws = reinterpret_cast<const float*>(ws_ptr) + col;
    float s0[4], s1[4], s2[4], s3[4];
    *reinterpret_cast<float4*>(s0) = *reinterpret_cast<const float4*>(ws);
    *reinterpret_cast<float4*>(s1) = *reinterpret_cast<const float4*>(ws + C);
    *reinterpret_cast<float4*>(s2) = *reinterpret_cast<const float4*>(ws + 2 * C);
    *reinterpret_cast<float4*>(s3) = *reinterpret_cast<const float4*>(ws + 3 * C);
    float hm1[4] = {0}, hm2[4] = {0}, hm3[4] = {0};
    if (t0 >= 1) load_bf16x4(xb + static_cast<size_t>(t0 - 1) * C, hm1);
    if (t0 >= 2) load_bf16x4(xb + static_cast<size_t>(t0 - 2) * C, hm2);
    if (t0 >= 3) load_bf16x4(xb + static_cast<size_t>(t0 - 3) * C, hm3);
    const float inv3 = 1.0f / 3.0f;
    int t_end = min(S, t0 + 32);
    for (int t = t0; t < t_end; ++t) {
        float xt[4], yt[4];
        load_bf16x4(xb + static_cast<size_t>(t) * C, xt);
        float4 wd = *reinterpret_cast<const float4*>(wd_base + static_cast<size_t>(t) * H * 4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float c = (s0[k] + wd.x) * xt[k] + (s1[k] + wd.y) * hm1[k] + (s2[k] + wd.z) * hm2[k] + (s3[k] + wd.w) * hm3[k];
            yt[k] = (c + xt[k]) * inv3;
            hm3[k] = hm2[k]; hm2[k] = hm1[k]; hm1[k] = xt[k];
        }
        store_bf16x4(ob + static_cast<size_t>(t) * C, yt);
    }
}

__device__ __forceinline__ void dyn_short_conv4_bwd(
    const void* dy_ptr, const void* x_ptr, const void* wdyn_ptr, const void* ws_ptr,
    const void* dx_ptr, const void* dwdyn_ptr, const void* dws_ptr, int B, int S, int H
) {
    int num_tt = (S + 31) >> 5, total_tasks = B * num_tt * H, task = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (task >= total_tasks) return;
    int lane = static_cast<int>(threadIdx.x) & 31, h = task % H, rem = task / H, t0 = (rem % num_tt) * 32, b = rem / num_tt;
    int C = H * 128, col = h * 128 + lane * 4;
    const __nv_bfloat16* dyb = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(b) * S * C + col;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(b) * S * C + col;
    __nv_bfloat16* dxb = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(b) * S * C + col;
    const float* wd_base = reinterpret_cast<const float*>(wdyn_ptr) + (static_cast<size_t>(b) * S * H + h) * 4;
    float* dwd_base = reinterpret_cast<float*>(const_cast<void*>(dwdyn_ptr)) + (static_cast<size_t>(b) * S * H + h) * 4;
    const float* ws = reinterpret_cast<const float*>(ws_ptr) + col;
    float* dws = reinterpret_cast<float*>(const_cast<void*>(dws_ptr)) + col;
    float s0[4], s1[4], s2[4], s3[4];
    *reinterpret_cast<float4*>(s0) = *reinterpret_cast<const float4*>(ws);
    *reinterpret_cast<float4*>(s1) = *reinterpret_cast<const float4*>(ws + C);
    *reinterpret_cast<float4*>(s2) = *reinterpret_cast<const float4*>(ws + 2 * C);
    *reinterpret_cast<float4*>(s3) = *reinterpret_cast<const float4*>(ws + 3 * C);
    float hm1[4] = {0}, hm2[4] = {0}, hm3[4] = {0};
    if (t0 >= 1) load_bf16x4(xb + static_cast<size_t>(t0 - 1) * C, hm1);
    if (t0 >= 2) load_bf16x4(xb + static_cast<size_t>(t0 - 2) * C, hm2);
    if (t0 >= 3) load_bf16x4(xb + static_cast<size_t>(t0 - 3) * C, hm3);
    float lds0[4] = {0}, lds1[4] = {0}, lds2[4] = {0}, lds3[4] = {0};
    const float inv3 = 1.0f / 3.0f;
    int t_end = min(S, t0 + 32);
    for (int t = t0; t < t_end; ++t) {
        float xt[4], dy0[4], dy1[4] = {0}, dy2[4] = {0}, dy3[4] = {0};
        load_bf16x4(xb + static_cast<size_t>(t) * C, xt);
        load_bf16x4(dyb + static_cast<size_t>(t) * C, dy0);
        float4 wd0 = *reinterpret_cast<const float4*>(wd_base + static_cast<size_t>(t) * H * 4);
        float4 wd1 = (t + 1 < S) ? *reinterpret_cast<const float4*>(wd_base + static_cast<size_t>(t + 1) * H * 4) : make_float4(0,0,0,0);
        float4 wd2 = (t + 2 < S) ? *reinterpret_cast<const float4*>(wd_base + static_cast<size_t>(t + 2) * H * 4) : make_float4(0,0,0,0);
        float4 wd3 = (t + 3 < S) ? *reinterpret_cast<const float4*>(wd_base + static_cast<size_t>(t + 3) * H * 4) : make_float4(0,0,0,0);
        if (t + 1 < S) load_bf16x4(dyb + static_cast<size_t>(t + 1) * C, dy1);
        if (t + 2 < S) load_bf16x4(dyb + static_cast<size_t>(t + 2) * C, dy2);
        if (t + 3 < S) load_bf16x4(dyb + static_cast<size_t>(t + 3) * C, dy3);
        float dx_v[4], ld0 = 0.0f, ld1 = 0.0f, ld2 = 0.0f, ld3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dx_v[k] = (dy0[k] * (1.0f + s0[k] + wd0.x) + dy1[k] * (s1[k] + wd1.y) + dy2[k] * (s2[k] + wd2.z) + dy3[k] * (s3[k] + wd3.w)) * inv3;
            float dys = dy0[k] * inv3;
            ld0 += dys * xt[k]; ld1 += dys * hm1[k]; ld2 += dys * hm2[k]; ld3 += dys * hm3[k];
            lds0[k] += dys * xt[k]; lds1[k] += dys * hm1[k]; lds2[k] += dys * hm2[k]; lds3[k] += dys * hm3[k];
            hm3[k] = hm2[k]; hm2[k] = hm1[k]; hm1[k] = xt[k];
        }
        store_bf16x4(dxb + static_cast<size_t>(t) * C, dx_v);
        float s_ld0 = warp_reduce_sum(ld0), s_ld1 = warp_reduce_sum(ld1), s_ld2 = warp_reduce_sum(ld2), s_ld3 = warp_reduce_sum(ld3);
        if (lane == 0) *reinterpret_cast<float4*>(dwd_base + static_cast<size_t>(t) * H * 4) = make_float4(s_ld0, s_ld1, s_ld2, s_ld3);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (lds0[k] != 0.0f) atomicAdd(dws + k, lds0[k]);
        if (lds1[k] != 0.0f) atomicAdd(dws + C + k, lds1[k]);
        if (lds2[k] != 0.0f) atomicAdd(dws + 2 * C + k, lds2[k]);
        if (lds3[k] != 0.0f) atomicAdd(dws + 3 * C + k, lds3[k]);
    }
}

__device__ __forceinline__ void delta_and_dsink_row(
    const void* out_ptr, const void* do_ptr, const void* sinks_ptr, const void* lse_ptr,
    const void* delta_ptr, const void* dsink_ptr, int B, int N, int HQ, int D
) {
    int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x), wid = tid >> 5;
    if (wid >= B * N * HQ) return;
    int lane = tid & 31, h = wid % HQ, bn = wid / HQ, n = bn % N, b = bn / N;
    size_t tok_off = (static_cast<size_t>(b) * N + n) * HQ + h;
    float acc = 0.0f;
    if (D == 128) {
        float o4[4], d4[4];
        load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(out_ptr) + tok_off * 128 + lane * 4, o4);
        load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(do_ptr) + tok_off * 128 + lane * 4, d4);
        acc = o4[0]*d4[0] + o4[1]*d4[1] + o4[2]*d4[2] + o4[3]*d4[3];
    } else {
        for (int idx = lane; idx < D; idx += 32) {
            acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(out_ptr)[tok_off * D + idx])
                 * __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(do_ptr)[tok_off * D + idx]);
        }
    }
    float delta = warp_reduce_sum(acc);
    if (lane == 0) {
        size_t delta_off = (static_cast<size_t>(b) * HQ + h) * N + n;
        reinterpret_cast<float*>(const_cast<void*>(delta_ptr))[delta_off] = delta;
        float s_val = reinterpret_cast<const float*>(sinks_ptr)[tok_off];
        float lse_val = reinterpret_cast<const float*>(lse_ptr)[tok_off];
        reinterpret_cast<float*>(const_cast<void*>(dsink_ptr))[tok_off] = -exp2f(s_val * 1.4426950408889634f - lse_val) * delta;
    }
}

template <bool IN_BF16, bool W_BF16, bool FORCE_BF16 = false>
__device__ __forceinline__ void ink2_rms_norm_fwd_row(const void* x_ptr, const void* w_ptr, const void* y_ptr, int D, float eps) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    size_t row_off = static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int d = tx; d < D; d += 256) { float v = ld_s<IN_BF16>(x_ptr, row_off + d); ss += v * v; }
    __shared__ float smem[8];
    float rinv = rsqrtf(block_reduce_sum_256(ss, smem) / static_cast<float>(D) + eps);
    constexpr bool OUT_BF16 = FORCE_BF16 || (IN_BF16 && W_BF16);
    for (int d = tx; d < D; d += 256) {
        float norm_v = ld_s<IN_BF16>(x_ptr, row_off + d) * rinv;
        if constexpr (IN_BF16) norm_v = __bfloat162float(__float2bfloat16_rn(norm_v));
        st_s<OUT_BF16>(y_ptr, row_off + d, norm_v * ld_s<W_BF16>(w_ptr, d));
    }
}

template <bool IN_BF16, bool W_BF16, bool FORCE_BF16 = false>
__device__ __forceinline__ void ink2_rms_norm_bwd_persistent(
    const void* dy_ptr, const void* x_ptr, const void* w_ptr,
    const void* dx_ptr, const void* dw_part_ptr, const void* smem_w_ptr, const void* smem_dw_ptr,
    int M, int D, float eps, int grid_n
) {
    int bx = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    float* sw = reinterpret_cast<float*>(const_cast<void*>(smem_w_ptr));
    float* sdw = reinterpret_cast<float*>(const_cast<void*>(smem_dw_ptr));
    for (int d = tx; d < D; d += 256) { sw[d] = ld_s<W_BF16>(w_ptr, d); sdw[d] = 0.0f; }
    __syncthreads();
    constexpr bool OUT_BF16 = FORCE_BF16 || (IN_BF16 && W_BF16);
    __shared__ float s_red[8][2], s_bcast[2];
    for (int row = bx; row < M; row += grid_n) {
        size_t row_off = static_cast<size_t>(row) * D;
        float ss = 0.0f, dywx = 0.0f;
        for (int d = tx; d < D; d += 256) {
            float xv = ld_s<IN_BF16>(x_ptr, row_off + d), dyv = ld_s<OUT_BF16>(dy_ptr, row_off + d);
            ss += xv * xv; dywx += dyv * sw[d] * xv;
        }
        ss = warp_reduce_sum(ss); dywx = warp_reduce_sum(dywx);
        if ((tx & 31) == 0) { s_red[tx >> 5][0] = ss; s_red[tx >> 5][1] = dywx; }
        __syncthreads();
        if (tx < 2) { float s0 = 0.0f; for (int w = 0; w < 8; ++w) s0 += s_red[w][tx]; s_bcast[tx] = s0; }
        __syncthreads();
        float rinv = rsqrtf(s_bcast[0] / static_cast<float>(D) + eps);
        float c_dot = (rinv * rinv * rinv / static_cast<float>(D)) * s_bcast[1];
        for (int d = tx; d < D; d += 256) {
            float xv = ld_s<IN_BF16>(x_ptr, row_off + d), dyv = ld_s<OUT_BF16>(dy_ptr, row_off + d);
            float norm_v = xv * rinv;
            if constexpr (IN_BF16) norm_v = __bfloat162float(__float2bfloat16_rn(norm_v));
            sdw[d] += dyv * norm_v;
            st_s<IN_BF16>(dx_ptr, row_off + d, rinv * dyv * sw[d] - c_dot * xv);
        }
        __syncthreads();
    }
    float* dw_out = reinterpret_cast<float*>(const_cast<void*>(dw_part_ptr)) + static_cast<size_t>(bx) * D;
    for (int d = tx; d < D; d += 256) dw_out[d] = sdw[d];
}

template <bool HAS_SCALE, bool X_BF16, bool S_BF16, int D>
__device__ __forceinline__ void ink2_l2_clip_fwd_vec(const void* x_ptr, const void* s_ptr, const void* y_ptr, int total_vecs, int H, float threshold) {
    static_assert(D == 16 || D == 128, "D must be 16 or 128");
    constexpr int WG_SIZE = (D == 128) ? 32 : 4, VECS_PER_BLK = 256 / WG_SIZE;
    int tx = static_cast<int>(threadIdx.x), vid = static_cast<int>(blockIdx.x) * VECS_PER_BLK + (tx / WG_SIZE);
    if (vid >= total_vecs) return;
    int d0 = (tx & (WG_SIZE - 1)) * 4;
    size_t x_off = static_cast<size_t>(vid) * D + d0, s_off = static_cast<size_t>(vid % H) * D + d0;
    float v[4];
    ld_v4<X_BF16>(x_ptr, x_off, v);
    if constexpr (HAS_SCALE) {
        float sv[4];
        ld_v4<S_BF16>(s_ptr, s_off, sv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= sv[k];
    }
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    #pragma unroll
    for (int mask = WG_SIZE >> 1; mask >= 1; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
    float alpha = fminf(1.0f, threshold / (sqrtf(ss) + 1e-6f));
    float out4[4] = {v[0] * alpha, v[1] * alpha, v[2] * alpha, v[3] * alpha};
    st_v4<X_BF16>(y_ptr, x_off, out4);
}

template <bool HAS_SCALE, bool X_BF16, bool S_BF16, int D>
__device__ __forceinline__ void ink2_l2_clip_bwd_kernel(
    const void* dy_ptr, const void* x_ptr, const void* s_ptr,
    const void* dx_ptr, const void* ds_part_ptr, int M, int H, float threshold, int grid_m
) {
    static_assert(D == 16 || D == 128, "D must be 16 or 128");
    constexpr int WG_SIZE = (D == 128) ? 32 : 4, ROWS_PER_STEP = 256 / WG_SIZE;
    int tx = static_cast<int>(threadIdx.x), h = HAS_SCALE ? static_cast<int>(blockIdx.x) : 0;
    int m_chunk = HAS_SCALE ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    int sg_id = tx / WG_SIZE, sg_lane = tx & (WG_SIZE - 1), d0 = sg_lane * 4;
    float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f}, dscale_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (HAS_SCALE) ld_v4<S_BF16>(s_ptr, static_cast<size_t>(h) * D + d0, sv);
    int total_items = HAS_SCALE ? M : (M * H);
    for (int base_idx = m_chunk * ROWS_PER_STEP + sg_id; base_idx < total_items; base_idx += grid_m * ROWS_PER_STEP) {
        size_t vec_idx = HAS_SCALE ? (static_cast<size_t>(base_idx) * H + h) : static_cast<size_t>(base_idx);
        size_t x_off = vec_idx * D + d0;
        float xv[4], dyv[4], z[4], ss = 0.0f, dot = 0.0f;
        ld_v4<X_BF16>(x_ptr, x_off, xv);
        ld_v4<X_BF16>(dy_ptr, x_off, dyv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { z[k] = HAS_SCALE ? (xv[k] * sv[k]) : xv[k]; ss += z[k] * z[k]; dot += dyv[k] * z[k]; }
        #pragma unroll
        for (int mask = WG_SIZE >> 1; mask >= 1; mask >>= 1) { ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask); dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask); }
        float norm = sqrtf(ss), norm_eps = norm + 1e-6f, alpha = threshold / norm_eps;
        float c = (alpha < 1.0f) ? ((alpha / (fmaxf(norm, 1e-12f) * norm_eps)) * dot) : 0.0f;
        float ds_v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) ds_v[k] = (alpha < 1.0f) ? (alpha * dyv[k] - c * z[k]) : dyv[k];
        if constexpr (HAS_SCALE) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { dscale_acc[k] += ds_v[k] * xv[k]; ds_v[k] *= sv[k]; }
        }
        st_v4<X_BF16>(dx_ptr, x_off, ds_v);
    }
    if constexpr (HAS_SCALE) {
        __shared__ float smem_ds[ROWS_PER_STEP][WG_SIZE][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) smem_ds[sg_id][sg_lane][k] = dscale_acc[k];
        __syncthreads();
        if (sg_id == 0) {
            float* dst = reinterpret_cast<float*>(const_cast<void*>(ds_part_ptr)) + (static_cast<size_t>(m_chunk) * H + h) * D + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s_sum = 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_STEP; ++r) s_sum += smem_ds[r][sg_lane][k];
                dst[k] = s_sum;
            }
        }
    }
}

template <bool X_BF16, int D>
__device__ __forceinline__ void ink2_l2_norm_fwd_vec(const void* x_ptr, const void* y_ptr, int total_vecs, float eps) {
    static_assert(D == 64 || D == 128, "D must be 64 or 128");
    constexpr int WG_SIZE = D / 4, VECS_PER_BLK = 256 / WG_SIZE;
    int tx = static_cast<int>(threadIdx.x), vid = static_cast<int>(blockIdx.x) * VECS_PER_BLK + (tx / WG_SIZE);
    if (vid >= total_vecs) return;
    int d0 = (tx & (WG_SIZE - 1)) * 4;
    size_t x_off = static_cast<size_t>(vid) * D + d0;
    float v[4];
    ld_v4<X_BF16>(x_ptr, x_off, v);
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    #pragma unroll
    for (int mask = WG_SIZE >> 1; mask >= 1; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
    float inv_n = 1.0f / fmaxf(sqrtf(ss), eps);
    float out4[4] = {v[0] * inv_n, v[1] * inv_n, v[2] * inv_n, v[3] * inv_n};
    st_v4<X_BF16>(y_ptr, x_off, out4);
}

template <bool X_BF16, int D>
__device__ __forceinline__ void ink2_l2_norm_bwd_vec(const void* dy_ptr, const void* x_ptr, const void* dx_ptr, int total_vecs, float eps) {
    static_assert(D == 64 || D == 128, "D must be 64 or 128");
    constexpr int WG_SIZE = D / 4, VECS_PER_BLK = 256 / WG_SIZE;
    int tx = static_cast<int>(threadIdx.x), vid = static_cast<int>(blockIdx.x) * VECS_PER_BLK + (tx / WG_SIZE);
    if (vid >= total_vecs) return;
    int d0 = (tx & (WG_SIZE - 1)) * 4;
    size_t x_off = static_cast<size_t>(vid) * D + d0;
    float xv[4], dyv[4];
    ld_v4<X_BF16>(x_ptr, x_off, xv);
    ld_v4<X_BF16>(dy_ptr, x_off, dyv);
    float ss = xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2] + xv[3] * xv[3];
    float dot = dyv[0] * xv[0] + dyv[1] * xv[1] + dyv[2] * xv[2] + dyv[3] * xv[3];
    #pragma unroll
    for (int mask = WG_SIZE >> 1; mask >= 1; mask >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
    }
    float norm = sqrtf(ss);
    float out4[4];
    if (norm > eps) {
        float inv_n = 1.0f / norm;
        float c = (dot * inv_n * inv_n) * inv_n;
        #pragma unroll
        for (int k = 0; k < 4; ++k) out4[k] = inv_n * dyv[k] - c * xv[k];
    } else {
        float inv_eps = 1.0f / eps;
        #pragma unroll
        for (int k = 0; k < 4; ++k) out4[k] = dyv[k] * inv_eps;
    }
    st_v4<X_BF16>(dx_ptr, x_off, out4);
}

template <bool BLK_BF16, bool PART_BF16>
__device__ __forceinline__ float bar_load_s(const void* blk_ptr, const void* part_ptr, int row, int r, int d, int K_blk, int H) {
    return (r < K_blk) ? ld_s<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_blk + r) * H + d) : ld_s<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d);
}
template <bool BLK_BF16, bool PART_BF16>
__device__ __forceinline__ void bar_load_v4(const void* blk_ptr, const void* part_ptr, int row, int r, int d, int K_blk, int H, float out[4]) {
    if (r < K_blk) ld_v4<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_blk + r) * H + d, out);
    else ld_v4<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d, out);
}

template <bool BLK_BF16, bool PART_BF16, bool Q_BF16, int Q, bool OUT_BF16 = false>
__device__ __forceinline__ void ink2_block_attn_res_fwd_row(
    const void* blk_ptr, const void* part_ptr, const void* q_ptr, const void* out_ptr,
    int M, int K_blk, int H, float eps
) {
    constexpr int MAX_R = 24;
    const int R = K_blk + 1, N_STATS = R + Q * R, row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    float l_ss[MAX_R], l_dot[Q][MAX_R];
    for (int r = 0; r < R; ++r) {
        l_ss[r] = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) l_dot[q][r] = 0.0f;
    }
    const bool reg_cache = ((H & 3) == 0) && (H <= 3072) && (R <= 6);
    float sv_c[3][6][4];
    if (reg_cache) {
        for (int d = tx * 4, it = 0; d < H; d += 1024, ++it) {
            float qv[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
            for (int r = 0; r < R; ++r) {
                float* sv = sv_c[it][r];
                bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                l_ss[r] += sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2] + sv[3] * sv[3];
                #pragma unroll
                for (int q = 0; q < Q; ++q) l_dot[q][r] += qv[q][0] * sv[0] + qv[q][1] * sv[1] + qv[q][2] * sv[2] + qv[q][3] * sv[3];
            }
        }
    } else if ((H & 3) == 0) {
        for (int d = tx * 4; d < H; d += 1024) {
            float qv[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
            for (int r = 0; r < R; ++r) {
                float sv[4];
                bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                l_ss[r] += sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2] + sv[3] * sv[3];
                #pragma unroll
                for (int q = 0; q < Q; ++q) l_dot[q][r] += qv[q][0] * sv[0] + qv[q][1] * sv[1] + qv[q][2] * sv[2] + qv[q][3] * sv[3];
            }
        }
    } else {
        for (int d = tx; d < H; d += 256) {
            float qv[Q];
            #pragma unroll
            for (int q = 0; q < Q; ++q) qv[q] = ld_s<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d);
            for (int r = 0; r < R; ++r) {
                float sv = bar_load_s<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H);
                l_ss[r] += sv * sv;
                #pragma unroll
                for (int q = 0; q < Q; ++q) l_dot[q][r] += qv[q] * sv;
            }
        }
    }
    __shared__ float s_red[8][(1 + Q) * MAX_R];
    int lane = tx & 31, warp = tx >> 5;
    for (int r = 0; r < R; ++r) {
        float v = warp_reduce_sum(l_ss[r]);
        if (lane == 0) s_red[warp][r] = v;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float dv = warp_reduce_sum(l_dot[q][r]);
            if (lane == 0) s_red[warp][R + q * R + r] = dv;
        }
    }
    __syncthreads();
    __shared__ float s_stats[(1 + Q) * MAX_R];
    if (tx < N_STATS) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tx];
        s_stats[tx] = acc;
    }
    __syncthreads();
    __shared__ float s_weight[Q][MAX_R];
    if (tx == 0) {
        float rinv[MAX_R], inv_sqrt_h = rsqrtf(static_cast<float>(H));
        for (int r = 0; r < R; ++r) rinv[r] = rsqrtf(s_stats[r] / static_cast<float>(H) + eps);
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float scores[MAX_R], mx = -1e38f;
            for (int r = 0; r < R; ++r) { scores[r] = s_stats[R + q * R + r] * rinv[r] * inv_sqrt_h; mx = fmaxf(mx, scores[r]); }
            float denom = 0.0f;
            for (int r = 0; r < R; ++r) { scores[r] = expf(scores[r] - mx); denom += scores[r]; }
            float inv_den = 1.0f / denom;
            for (int r = 0; r < R; ++r) s_weight[q][r] = scores[r] * inv_den * rinv[r];
        }
    }
    __syncthreads();
    if (reg_cache) {
        for (int d = tx * 4, it = 0; d < H; d += 1024, ++it) {
            float out_q[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) { out_q[q][0] = out_q[q][1] = out_q[q][2] = out_q[q][3] = 0.0f; }
            for (int r = 0; r < R; ++r) {
                const float* sv = sv_c[it][r];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float wq = s_weight[q][r];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) out_q[q][k] += wq * sv[k];
                }
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) st_v4<OUT_BF16>(out_ptr, (static_cast<size_t>(q) * M + row) * H + d, out_q[q]);
        }
    } else if ((H & 3) == 0) {
        for (int d = tx * 4; d < H; d += 1024) {
            float out_q[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) { out_q[q][0] = out_q[q][1] = out_q[q][2] = out_q[q][3] = 0.0f; }
            for (int r = 0; r < R; ++r) {
                float sv[4];
                bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float wq = s_weight[q][r];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) out_q[q][k] += wq * sv[k];
                }
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) st_v4<OUT_BF16>(out_ptr, (static_cast<size_t>(q) * M + row) * H + d, out_q[q]);
        }
    } else {
        for (int d = tx; d < H; d += 256) {
            float out_q[Q];
            #pragma unroll
            for (int q = 0; q < Q; ++q) out_q[q] = 0.0f;
            for (int r = 0; r < R; ++r) {
                float sv = bar_load_s<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H);
                #pragma unroll
                for (int q = 0; q < Q; ++q) out_q[q] += s_weight[q][r] * sv;
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) st_s<OUT_BF16>(out_ptr, (static_cast<size_t>(q) * M + row) * H + d, out_q[q]);
        }
    }
}

template <bool BLK_BF16, bool PART_BF16, bool Q_BF16, int Q, bool OUT_BF16 = false>
__device__ __forceinline__ void ink2_block_attn_res_bwd_persistent(
    const void* dout_ptr, const void* blk_ptr, const void* part_ptr, const void* q_ptr,
    const void* dblk_ptr, const void* dpart_ptr, const void* dq_part_ptr, const void* smem_dq_ptr,
    int M, int K_blk, int H, float eps, int grid_n
) {
    constexpr int MAX_R = 24;
    const int R = K_blk + 1, N_STATS = R + 2 * Q * R, bx = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    float* sdq = reinterpret_cast<float*>(const_cast<void*>(smem_dq_ptr));
    for (int i = tx; i < Q * H; i += 256) sdq[i] = 0.0f;
    __syncthreads();
    __shared__ float s_red[8][(1 + 2 * Q) * MAX_R], s_stats[(1 + 2 * Q) * MAX_R], s_rinv[MAX_R], s_p[Q][MAX_R], s_dscore_h[Q][MAX_R], s_w_q[Q][MAX_R], s_dk_coeff[MAX_R];
    for (int row = bx; row < M; row += grid_n) {
        float l_ss[MAX_R], l_dot[Q][MAX_R], l_dout_s[Q][MAX_R];
        for (int r = 0; r < R; ++r) {
            l_ss[r] = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q; ++q) { l_dot[q][r] = 0.0f; l_dout_s[q][r] = 0.0f; }
        }
        const bool reg_cache = ((H & 3) == 0) && (H <= 3072) && (R <= 6);
        float sv_c[3][6][4];
        if (reg_cache) {
            for (int d = tx * 4, it = 0; d < H; d += 1024, ++it) {
                float qv[Q][4], dov[Q][4];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
                    ld_v4<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d, dov[q]);
                }
                for (int r = 0; r < R; ++r) {
                    float* sv = sv_c[it][r];
                    bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                    l_ss[r] += sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2] + sv[3] * sv[3];
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        l_dot[q][r] += qv[q][0] * sv[0] + qv[q][1] * sv[1] + qv[q][2] * sv[2] + qv[q][3] * sv[3];
                        l_dout_s[q][r] += dov[q][0] * sv[0] + dov[q][1] * sv[1] + dov[q][2] * sv[2] + dov[q][3] * sv[3];
                    }
                }
            }
        } else if ((H & 3) == 0) {
            for (int d = tx * 4; d < H; d += 1024) {
                float qv[Q][4], dov[Q][4];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
                    ld_v4<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d, dov[q]);
                }
                for (int r = 0; r < R; ++r) {
                    float sv[4];
                    bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                    l_ss[r] += sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2] + sv[3] * sv[3];
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        l_dot[q][r] += qv[q][0] * sv[0] + qv[q][1] * sv[1] + qv[q][2] * sv[2] + qv[q][3] * sv[3];
                        l_dout_s[q][r] += dov[q][0] * sv[0] + dov[q][1] * sv[1] + dov[q][2] * sv[2] + dov[q][3] * sv[3];
                    }
                }
            }
        } else {
            for (int d = tx; d < H; d += 256) {
                float qv[Q], dov[Q];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    qv[q] = ld_s<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d);
                    dov[q] = ld_s<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d);
                }
                for (int r = 0; r < R; ++r) {
                    float sv = bar_load_s<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H);
                    l_ss[r] += sv * sv;
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) { l_dot[q][r] += qv[q] * sv; l_dout_s[q][r] += dov[q] * sv; }
                }
            }
        }
        int lane = tx & 31, warp = tx >> 5;
        for (int r = 0; r < R; ++r) {
            float v = warp_reduce_sum(l_ss[r]);
            if (lane == 0) s_red[warp][r] = v;
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float d1 = warp_reduce_sum(l_dot[q][r]), d2 = warp_reduce_sum(l_dout_s[q][r]);
                if (lane == 0) { s_red[warp][R + q * R + r] = d1; s_red[warp][R + Q * R + q * R + r] = d2; }
            }
        }
        __syncthreads();
        if (tx < N_STATS) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_red[w][tx];
            s_stats[tx] = acc;
        }
        __syncthreads();
        if (tx == 0) {
            float inv_h = 1.0f / static_cast<float>(H), inv_sqrt_h = rsqrtf(static_cast<float>(H)), rinv[MAX_R], dscore[Q][MAX_R];
            for (int r = 0; r < R; ++r) { rinv[r] = rsqrtf(s_stats[r] * inv_h + eps); s_rinv[r] = rinv[r]; }
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float scores[MAX_R], mx = -1e38f;
                for (int r = 0; r < R; ++r) { scores[r] = s_stats[R + q * R + r] * rinv[r] * inv_sqrt_h; mx = fmaxf(mx, scores[r]); }
                float denom = 0.0f;
                for (int r = 0; r < R; ++r) { scores[r] = expf(scores[r] - mx); denom += scores[r]; }
                float inv_den = 1.0f / denom, delta = 0.0f, dp[MAX_R];
                for (int r = 0; r < R; ++r) {
                    float pr = scores[r] * inv_den;
                    s_p[q][r] = pr;
                    dp[r] = s_stats[R + Q * R + q * R + r] * rinv[r];
                    delta += pr * dp[r];
                }
                for (int r = 0; r < R; ++r) {
                    float ds_qr = s_p[q][r] * (dp[r] - delta);
                    dscore[q][r] = ds_qr;
                    s_dscore_h[q][r] = ds_qr * inv_sqrt_h;
                    s_w_q[q][r] = ds_qr * inv_sqrt_h * rinv[r];
                }
            }
            for (int r = 0; r < R; ++r) {
                float dot_dk_s = 0.0f;
                #pragma unroll
                for (int q = 0; q < Q; ++q) dot_dk_s += s_p[q][r] * s_stats[R + Q * R + q * R + r] + dscore[q][r] * inv_sqrt_h * s_stats[R + q * R + r];
                s_dk_coeff[r] = -(rinv[r] * rinv[r] * rinv[r] * inv_h) * dot_dk_s;
            }
        }
        __syncthreads();
        if (reg_cache) {
            for (int d = tx * 4, it = 0; d < H; d += 1024, ++it) {
                float qv[Q][4], dov[Q][4];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
                    ld_v4<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d, dov[q]);
                }
                for (int r = 0; r < R; ++r) {
                    const float* sv = sv_c[it][r];
                    float ds_v[4], rc = s_rinv[r], kc = s_dk_coeff[r];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float dk = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < Q; ++q) {
                            dk += s_p[q][r] * dov[q][k] + s_dscore_h[q][r] * qv[q][k];
                            sdq[q * H + d + k] += s_w_q[q][r] * sv[k];
                        }
                        ds_v[k] = rc * dk + kc * sv[k];
                    }
                    if (r < K_blk) st_v4<BLK_BF16>(dblk_ptr, (static_cast<size_t>(row) * K_blk + r) * H + d, ds_v);
                    else st_v4<PART_BF16>(dpart_ptr, static_cast<size_t>(row) * H + d, ds_v);
                }
            }
        } else if ((H & 3) == 0) {
            for (int d = tx * 4; d < H; d += 1024) {
                float qv[Q][4], dov[Q][4];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
                    ld_v4<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d, dov[q]);
                }
                for (int r = 0; r < R; ++r) {
                    float sv[4], ds_v[4], rc = s_rinv[r], kc = s_dk_coeff[r];
                    bar_load_v4<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H, sv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float dk = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < Q; ++q) {
                            dk += s_p[q][r] * dov[q][k] + s_dscore_h[q][r] * qv[q][k];
                            sdq[q * H + d + k] += s_w_q[q][r] * sv[k];
                        }
                        ds_v[k] = rc * dk + kc * sv[k];
                    }
                    if (r < K_blk) st_v4<BLK_BF16>(dblk_ptr, (static_cast<size_t>(row) * K_blk + r) * H + d, ds_v);
                    else st_v4<PART_BF16>(dpart_ptr, static_cast<size_t>(row) * H + d, ds_v);
                }
            }
        } else {
            for (int d = tx; d < H; d += 256) {
                float qv[Q], dov[Q];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    qv[q] = ld_s<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d);
                    dov[q] = ld_s<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d);
                }
                for (int r = 0; r < R; ++r) {
                    float sv = bar_load_s<BLK_BF16, PART_BF16>(blk_ptr, part_ptr, row, r, d, K_blk, H), dk = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        dk += s_p[q][r] * dov[q] + s_dscore_h[q][r] * qv[q];
                        sdq[q * H + d] += s_w_q[q][r] * sv;
                    }
                    float ds_val = s_rinv[r] * dk + s_dk_coeff[r] * sv;
                    if (r < K_blk) st_s<BLK_BF16>(dblk_ptr, (static_cast<size_t>(row) * K_blk + r) * H + d, ds_val);
                    else st_s<PART_BF16>(dpart_ptr, static_cast<size_t>(row) * H + d, ds_val);
                }
            }
        }
        __syncthreads();
    }
    float* dq_dst = reinterpret_cast<float*>(const_cast<void*>(dq_part_ptr)) + static_cast<size_t>(bx) * Q * H;
    for (int i = tx; i < Q * H; i += 256) dq_dst[i] = sdq[i];
}

template <bool BLK_BF16, bool PART_BF16, bool Q_BF16, int Q, bool OUT_BF16, int R_FIX, int ITERS>
__device__ __forceinline__ void ink2_block_attn_res_fwd_fast(
    const void* blk_ptr, const void* part_ptr, const void* q_ptr, const void* out_ptr,
    int M, int H, float eps
) {
    static_assert(R_FIX >= 1 && R_FIX <= 8, "R_FIX must be in [1, 8]");
    static_assert(ITERS >= 1 && ITERS <= 3, "ITERS must be in [1, 3]");
    constexpr int K_FIX = R_FIX - 1;
    constexpr int N_STATS = (1 + Q) * R_FIX;
    constexpr bool CACHE_SV = (ITERS * R_FIX <= 8);
    const int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    float l_ss[R_FIX], l_dot[Q][R_FIX];
    #pragma unroll
    for (int r = 0; r < R_FIX; ++r) {
        l_ss[r] = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) l_dot[q][r] = 0.0f;
    }
    float sv_c[CACHE_SV ? ITERS : 1][CACHE_SV ? R_FIX : 1][4];
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int d = it * 1024 + tx * 4;
        if (d < H) {
            float qv[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv[q]);
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                float sv_loc[4];
                if (r < K_FIX) {
                    ld_v4<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_FIX + r) * H + d, sv_loc);
                } else {
                    ld_v4<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d, sv_loc);
                }
                if constexpr (CACHE_SV) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sv_c[it][r][k] = sv_loc[k];
                }
                l_ss[r] += sv_loc[0] * sv_loc[0] + sv_loc[1] * sv_loc[1] + sv_loc[2] * sv_loc[2] + sv_loc[3] * sv_loc[3];
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    l_dot[q][r] += qv[q][0] * sv_loc[0] + qv[q][1] * sv_loc[1] + qv[q][2] * sv_loc[2] + qv[q][3] * sv_loc[3];
                }
            }
        }
    }
    __shared__ float s_red[8][N_STATS];
    __shared__ float s_stats[N_STATS];
    __shared__ float s_weight[Q][R_FIX];
    int lane = tx & 31, warp = tx >> 5;
    #pragma unroll
    for (int r = 0; r < R_FIX; ++r) {
        float v = warp_reduce_sum(l_ss[r]);
        if (lane == 0) s_red[warp][r] = v;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float dv = warp_reduce_sum(l_dot[q][r]);
            if (lane == 0) s_red[warp][R_FIX + q * R_FIX + r] = dv;
        }
    }
    __syncthreads();
    if (tx < N_STATS) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tx];
        s_stats[tx] = acc;
    }
    __syncthreads();
    if (tx == 0) {
        float rinv[R_FIX], inv_h = 1.0f / static_cast<float>(H), inv_sqrt_h = rsqrtf(static_cast<float>(H));
        #pragma unroll
        for (int r = 0; r < R_FIX; ++r) rinv[r] = rsqrtf(s_stats[r] * inv_h + eps);
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float scores[R_FIX], mx = -1e38f;
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                scores[r] = s_stats[R_FIX + q * R_FIX + r] * rinv[r] * inv_sqrt_h;
                mx = fmaxf(mx, scores[r]);
            }
            float denom = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                scores[r] = expf(scores[r] - mx);
                denom += scores[r];
            }
            float inv_den = 1.0f / denom;
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) s_weight[q][r] = scores[r] * inv_den * rinv[r];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int d = it * 1024 + tx * 4;
        if (d < H) {
            float out_q[Q][4];
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                out_q[q][0] = out_q[q][1] = out_q[q][2] = out_q[q][3] = 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                float sv_loc[4];
                if constexpr (CACHE_SV) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sv_loc[k] = sv_c[it][r][k];
                } else {
                    if (r < K_FIX) {
                        ld_v4<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_FIX + r) * H + d, sv_loc);
                    } else {
                        ld_v4<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d, sv_loc);
                    }
                }
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float wq = s_weight[q][r];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) out_q[q][k] += wq * sv_loc[k];
                }
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) st_v4<OUT_BF16>(out_ptr, (static_cast<size_t>(q) * M + row) * H + d, out_q[q]);
        }
    }
}

template <bool BLK_BF16, bool PART_BF16, bool Q_BF16, int Q, bool OUT_BF16, int R_FIX, int ITERS>
__device__ __forceinline__ void ink2_block_attn_res_bwd_fast(
    const void* dout_ptr, const void* blk_ptr, const void* part_ptr, const void* q_ptr,
    const void* dblk_ptr, const void* dpart_ptr, const void* dq_part_ptr,
    int M, int H, float eps, int grid_n
) {
    static_assert(R_FIX >= 1 && R_FIX <= 8, "R_FIX must be in [1, 8]");
    static_assert(ITERS >= 1 && ITERS <= 3, "ITERS must be in [1, 3]");
    constexpr int K_FIX = R_FIX - 1;
    constexpr int N_STATS = (1 + 2 * Q) * R_FIX;
    constexpr bool CACHE_SV = (ITERS * R_FIX <= 8);
    const int bx = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    float qv_c[ITERS][Q][4];
    float dq_reg[ITERS][Q][4];
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int d = it * 1024 + tx * 4;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                qv_c[it][q][k] = 0.0f;
                dq_reg[it][q][k] = 0.0f;
            }
            if (d < H) ld_v4<Q_BF16>(q_ptr, static_cast<size_t>(q) * H + d, qv_c[it][q]);
        }
    }
    __shared__ float s_red[8][N_STATS];
    __shared__ float s_stats[N_STATS];
    __shared__ float s_rinv[R_FIX];
    __shared__ float s_p[Q][R_FIX];
    __shared__ float s_dscore_h[Q][R_FIX];
    __shared__ float s_w_q[Q][R_FIX];
    __shared__ float s_dk_coeff[R_FIX];
    int lane = tx & 31, warp = tx >> 5;
    for (int row = bx; row < M; row += grid_n) {
        float l_ss[R_FIX], l_dot[Q][R_FIX], l_dout_s[Q][R_FIX];
        #pragma unroll
        for (int r = 0; r < R_FIX; ++r) {
            l_ss[r] = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q; ++q) { l_dot[q][r] = 0.0f; l_dout_s[q][r] = 0.0f; }
        }
        float dov_c[ITERS][Q][4];
        float sv_c[CACHE_SV ? ITERS : 1][CACHE_SV ? R_FIX : 1][4];
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int d = it * 1024 + tx * 4;
            if (d < H) {
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    ld_v4<OUT_BF16>(dout_ptr, (static_cast<size_t>(q) * M + row) * H + d, dov_c[it][q]);
                }
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    float sv_loc[4];
                    if (r < K_FIX) {
                        ld_v4<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_FIX + r) * H + d, sv_loc);
                    } else {
                        ld_v4<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d, sv_loc);
                    }
                    if constexpr (CACHE_SV) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) sv_c[it][r][k] = sv_loc[k];
                    }
                    l_ss[r] += sv_loc[0] * sv_loc[0] + sv_loc[1] * sv_loc[1] + sv_loc[2] * sv_loc[2] + sv_loc[3] * sv_loc[3];
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        l_dot[q][r] += qv_c[it][q][0] * sv_loc[0] + qv_c[it][q][1] * sv_loc[1] + qv_c[it][q][2] * sv_loc[2] + qv_c[it][q][3] * sv_loc[3];
                        l_dout_s[q][r] += dov_c[it][q][0] * sv_loc[0] + dov_c[it][q][1] * sv_loc[1] + dov_c[it][q][2] * sv_loc[2] + dov_c[it][q][3] * sv_loc[3];
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R_FIX; ++r) {
            float v = warp_reduce_sum(l_ss[r]);
            if (lane == 0) s_red[warp][r] = v;
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float d1 = warp_reduce_sum(l_dot[q][r]), d2 = warp_reduce_sum(l_dout_s[q][r]);
                if (lane == 0) {
                    s_red[warp][R_FIX + q * R_FIX + r] = d1;
                    s_red[warp][R_FIX + Q * R_FIX + q * R_FIX + r] = d2;
                }
            }
        }
        __syncthreads();
        if (tx < N_STATS) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_red[w][tx];
            s_stats[tx] = acc;
        }
        __syncthreads();
        if (tx == 0) {
            float inv_h = 1.0f / static_cast<float>(H), inv_sqrt_h = rsqrtf(static_cast<float>(H)), rinv[R_FIX], dscore[Q][R_FIX];
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                rinv[r] = rsqrtf(s_stats[r] * inv_h + eps);
                s_rinv[r] = rinv[r];
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float scores[R_FIX], mx = -1e38f;
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    scores[r] = s_stats[R_FIX + q * R_FIX + r] * rinv[r] * inv_sqrt_h;
                    mx = fmaxf(mx, scores[r]);
                }
                float denom = 0.0f;
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    scores[r] = expf(scores[r] - mx);
                    denom += scores[r];
                }
                float inv_den = 1.0f / denom, delta = 0.0f, dp[R_FIX];
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    float pr = scores[r] * inv_den;
                    s_p[q][r] = pr;
                    dp[r] = s_stats[R_FIX + Q * R_FIX + q * R_FIX + r] * rinv[r];
                    delta += pr * dp[r];
                }
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    float ds_qr = s_p[q][r] * (dp[r] - delta);
                    dscore[q][r] = ds_qr;
                    s_dscore_h[q][r] = ds_qr * inv_sqrt_h;
                    s_w_q[q][r] = ds_qr * inv_sqrt_h * rinv[r];
                }
            }
            #pragma unroll
            for (int r = 0; r < R_FIX; ++r) {
                float dot_dk_s = 0.0f;
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    dot_dk_s += s_p[q][r] * s_stats[R_FIX + Q * R_FIX + q * R_FIX + r] + dscore[q][r] * inv_sqrt_h * s_stats[R_FIX + q * R_FIX + r];
                }
                s_dk_coeff[r] = -(rinv[r] * rinv[r] * rinv[r] * inv_h) * dot_dk_s;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int d = it * 1024 + tx * 4;
            if (d < H) {
                #pragma unroll
                for (int r = 0; r < R_FIX; ++r) {
                    float sv_loc[4], ds_v[4], rc = s_rinv[r], kc = s_dk_coeff[r];
                    if constexpr (CACHE_SV) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) sv_loc[k] = sv_c[it][r][k];
                    } else {
                        if (r < K_FIX) {
                            ld_v4<BLK_BF16>(blk_ptr, (static_cast<size_t>(row) * K_FIX + r) * H + d, sv_loc);
                        } else {
                            ld_v4<PART_BF16>(part_ptr, static_cast<size_t>(row) * H + d, sv_loc);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float dk = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < Q; ++q) {
                            dk += s_p[q][r] * dov_c[it][q][k] + s_dscore_h[q][r] * qv_c[it][q][k];
                            dq_reg[it][q][k] += s_w_q[q][r] * sv_loc[k];
                        }
                        ds_v[k] = rc * dk + kc * sv_loc[k];
                    }
                    if (r < K_FIX) {
                        st_v4<BLK_BF16>(dblk_ptr, (static_cast<size_t>(row) * K_FIX + r) * H + d, ds_v);
                    } else {
                        st_v4<PART_BF16>(dpart_ptr, static_cast<size_t>(row) * H + d, ds_v);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int d = it * 1024 + tx * 4;
        if (d < H) {
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float* dq_dst = reinterpret_cast<float*>(const_cast<void*>(dq_part_ptr)) + (static_cast<size_t>(bx) * Q + q) * H + d;
                *reinterpret_cast<float4*>(dq_dst) = make_float4(dq_reg[it][q][0], dq_reg[it][q][1], dq_reg[it][q][2], dq_reg[it][q][3]);
            }
        }
    }
}

// Fused cross-pass rank-64 gate blend: y = (1 - tanh(f)) * x + tanh(g) * m
__device__ __forceinline__ void rank64_gate_blend_fwd_row(
    const void* x_ptr, const void* m_ptr, const void* fg_ptr, const void* y_ptr, int M, int H
) {
    int row = static_cast<int>(blockIdx.x);
    int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= M || col8 >= (H >> 3)) return;
    int col = col8 * 8;
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * H + col;
    const __nv_bfloat16* mp = reinterpret_cast<const __nv_bfloat16*>(m_ptr) + static_cast<size_t>(row) * H + col;
    const __nv_bfloat16* fp = reinterpret_cast<const __nv_bfloat16*>(fg_ptr) + static_cast<size_t>(row) * (2 * H) + col;
    const __nv_bfloat16* gp = fp + H;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(row) * H + col;
    float xv[8], mv[8], fv[8], gv[8], yv[8];
    load_bf16x8(xp, xv); load_bf16x8(mp, mv); load_bf16x8(fp, fv); load_bf16x8(gp, gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) yv[k] = (1.0f - tanhf(fv[k])) * xv[k] + tanhf(gv[k]) * mv[k];
    store_bf16x8(yp, yv);
}

__device__ __forceinline__ void rank64_gate_blend_bwd_row(
    const void* dy_ptr, const void* x_ptr, const void* m_ptr, const void* fg_ptr,
    const void* dx_ptr, const void* dm_ptr, const void* dfg_ptr, int M, int H
) {
    int row = static_cast<int>(blockIdx.x);
    int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= M || col8 >= (H >> 3)) return;
    int col = col8 * 8;
    const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * H + col;
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * H + col;
    const __nv_bfloat16* mp = reinterpret_cast<const __nv_bfloat16*>(m_ptr) + static_cast<size_t>(row) * H + col;
    const __nv_bfloat16* fp = reinterpret_cast<const __nv_bfloat16*>(fg_ptr) + static_cast<size_t>(row) * (2 * H) + col;
    const __nv_bfloat16* gp = fp + H;
    __nv_bfloat16* dxp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(row) * H + col;
    __nv_bfloat16* dmp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dm_ptr)) + static_cast<size_t>(row) * H + col;
    __nv_bfloat16* dfp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dfg_ptr)) + static_cast<size_t>(row) * (2 * H) + col;
    __nv_bfloat16* dgp = dfp + H;
    float dy[8], xv[8], mv[8], fv[8], gv[8], dx[8], dm[8], df[8], dg[8];
    load_bf16x8(dyp, dy); load_bf16x8(xp, xv); load_bf16x8(mp, mv); load_bf16x8(fp, fv); load_bf16x8(gp, gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float tf = tanhf(fv[k]), tg = tanhf(gv[k]);
        dx[k] = dy[k] * (1.0f - tf);
        dm[k] = dy[k] * tg;
        df[k] = -dy[k] * xv[k] * (1.0f - tf * tf);
        dg[k] = dy[k] * mv[k] * (1.0f - tg * tg);
    }
    store_bf16x8(dxp, dx); store_bf16x8(dmp, dm); store_bf16x8(dfp, df); store_bf16x8(dgp, dg);
}

// Fused GLM-5.4 loop gate blend: y = (1 - sigmoid(g)) * a + sigmoid(g) * b
template <bool SCALAR_GATE>
__device__ __forceinline__ void glm_loop_gate_blend_fwd_row(
    const void* a_ptr, const void* b_ptr, const void* g_ptr, const void* y_ptr, int M, int H
) {
    int row = static_cast<int>(blockIdx.x), H8 = H >> 3;
    const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(row) * H;
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(row) * H;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(y_ptr)) + static_cast<size_t>(row) * H;
    float sg_scalar = SCALAR_GATE ? (1.0f / (1.0f + expf(-__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_ptr)[row])))) : 0.0f;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(g_ptr) + static_cast<size_t>(row) * H;
    for (int i8 = static_cast<int>(threadIdx.x); i8 < H8; i8 += 256) {
        float av[8], bv[8], gv[8], yv[8];
        load_bf16x8(ap + i8 * 8, av); load_bf16x8(bp + i8 * 8, bv);
        if constexpr (!SCALAR_GATE) load_bf16x8(gp + i8 * 8, gv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = SCALAR_GATE ? sg_scalar : (1.0f / (1.0f + expf(-gv[k])));
            yv[k] = (1.0f - s) * av[k] + s * bv[k];
        }
        store_bf16x8(yp + i8 * 8, yv);
    }
}

template <bool SCALAR_GATE>
__device__ __forceinline__ void glm_loop_gate_blend_bwd_row(
    const void* dy_ptr, const void* a_ptr, const void* b_ptr, const void* g_ptr,
    const void* da_ptr, const void* db_ptr, const void* dg_ptr, int M, int H
) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), H8 = H >> 3;
    const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * H;
    const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(a_ptr) + static_cast<size_t>(row) * H;
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(b_ptr) + static_cast<size_t>(row) * H;
    __nv_bfloat16* dap = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(da_ptr)) + static_cast<size_t>(row) * H;
    __nv_bfloat16* dbp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(db_ptr)) + static_cast<size_t>(row) * H;
    float sg_scalar = SCALAR_GATE ? (1.0f / (1.0f + expf(-__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_ptr)[row])))) : 0.0f;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(g_ptr) + static_cast<size_t>(row) * H;
    __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dg_ptr)) + (SCALAR_GATE ? static_cast<size_t>(row) : static_cast<size_t>(row) * H);
    float dg_acc = 0.0f;
    for (int i8 = tx; i8 < H8; i8 += 256) {
        float dy[8], av[8], bv[8], gv[8], da[8], db[8], dg[8];
        load_bf16x8(dyp + i8 * 8, dy); load_bf16x8(ap + i8 * 8, av); load_bf16x8(bp + i8 * 8, bv);
        if constexpr (!SCALAR_GATE) load_bf16x8(gp + i8 * 8, gv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = SCALAR_GATE ? sg_scalar : (1.0f / (1.0f + expf(-gv[k])));
            da[k] = dy[k] * (1.0f - s);
            db[k] = dy[k] * s;
            float g_grad = dy[k] * (bv[k] - av[k]) * s * (1.0f - s);
            if constexpr (SCALAR_GATE) dg_acc += g_grad; else dg[k] = g_grad;
        }
        store_bf16x8(dap + i8 * 8, da); store_bf16x8(dbp + i8 * 8, db);
        if constexpr (!SCALAR_GATE) store_bf16x8(dgp + i8 * 8, dg);
    }
    if constexpr (SCALAR_GATE) {
        __shared__ float smem[8];
        block_reduce_sum(dg_acc, smem);
        if (tx == 0) dgp[0] = __float2bfloat16_rn(smem[0]);
    }
}
} // namespace archlab_ink2
"""


# ---------------------------------------------------------------------------
# @tilelang.jit Kernels & torch.library Custom Ops
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_multi_tensor_cast_k(to_fp32: int):
    n = T.dynamic("N")

    @T.prim_func
    def main(Desc: T.Tensor((n, 3), "int64")):
        with T.Kernel(1024, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::multi_tensor_cast_bf16_fp32<{'true' if to_fp32 else 'false'}>", Desc.data, n)

    return main


def tl_multi_tensor_cast(pairs: list[tuple[torch.Tensor, torch.Tensor]], *, to_fp32: bool) -> None:
    """Bulk-cast contiguous (src, dst) tensor pairs between BF16 and FP32."""
    if not pairs:
        return
    if not pairs[0][0].is_cuda:
        for src, dst in pairs:
            dst.copy_(src)
        return
    desc = torch.tensor([[s.data_ptr(), d.data_ptr(), s.numel()] for s, d in pairs], dtype=torch.int64, device=pairs[0][0].device)
    _tl_multi_tensor_cast_k(int(bool(to_fp32)))(desc)


@tilelang.jit(out_idx=[1, 2], pass_configs=_FAST_MATH)
def _tl_rms_norm_fwd_k(D: int, eps: float):
    m = T.dynamic("M")
    grid = T.ceildiv(m, 32) if D <= 64 else m

    @T.prim_func
    def main(X: T.Tensor((m, D), "bfloat16"), Y: T.Tensor((m, D), "bfloat16"), Rstd: T.Tensor((m,), "float32")):
        with T.Kernel(grid, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::rms_norm_fwd_row", X.data, Y.data, Rstd.data, m, D, eps)

    return main


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_rms_norm_bwd_k(D: int):
    m = T.dynamic("M")
    grid = T.ceildiv(m, 32) if D <= 64 else m

    @T.prim_func
    def main(DY: T.Tensor((m, D), "bfloat16"), X: T.Tensor((m, D), "bfloat16"), Rstd: T.Tensor((m,), "float32"), DX: T.Tensor((m, D), "bfloat16")):
        with T.Kernel(grid, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::rms_norm_bwd_row", DY.data, X.data, Rstd.data, DX.data, m, D)

    return main


@torch.library.custom_op("archlab::tl_rms_norm", mutates_args=())
def _tl_rms_norm_op(x: torch.Tensor, eps: float = RMS_EPS_BF16) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.contiguous().view(-1, x.shape[-1])
    y, rstd = _tl_rms_norm_fwd_k(int(x2.shape[1]), float(eps))(x2)
    return y.reshape_as(x), rstd


@_tl_rms_norm_op.register_fake
def _tl_rms_norm_fake(x, eps=RMS_EPS_BF16):
    return torch.empty_like(x), x.new_empty(x.numel() // max(1, x.shape[-1]), dtype=torch.float32)


@torch.library.custom_op("archlab::tl_rms_norm_bwd", mutates_args=())
def _tl_rms_norm_bwd_op(dy: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    d = int(x.shape[-1])
    dy2 = dy.contiguous().view(-1, d)
    x2 = x.contiguous().view(-1, d)
    return _tl_rms_norm_bwd_k(d)(dy2, x2, rstd).reshape_as(x)


@_tl_rms_norm_bwd_op.register_fake
def _tl_rms_norm_bwd_fake(dy, x, rstd):
    return torch.empty_like(x)


def _tl_rms_norm_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output[1])
    ctx.mark_non_differentiable(output[1])


def _tl_rms_norm_bwd(ctx, dy, _drstd):
    x, rstd = ctx.saved_tensors
    return _tl_rms_norm_bwd_op(dy, x, rstd), None


_tl_rms_norm_op.register_autograd(_tl_rms_norm_bwd, setup_context=_tl_rms_norm_setup)


def _contig(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


class _RmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        x2 = _contig(x).view(-1, x.shape[-1])
        y, rstd = _tl_rms_norm_fwd_k(int(x2.shape[1]), float(eps))(x2)
        ctx.save_for_backward(x, rstd)
        return y.reshape_as(x)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, rstd = ctx.saved_tensors
        d = int(x.shape[-1])
        dx = _tl_rms_norm_bwd_k(d)(_contig(dy).view(-1, d), _contig(x).view(-1, d), rstd).reshape_as(x)
        return dx, None


def tl_rms_norm(x: torch.Tensor, *, eps: float = RMS_EPS_BF16) -> torch.Tensor:
    """Parameter-free RMSNorm matching BF16 epilogue normalization (`x * rsqrt(mean(x^2) + eps)`)."""
    d = int(x.shape[-1])
    if x.is_cuda and x.dtype == torch.bfloat16 and x.numel() > 0 and d % 8 == 0:
        if not torch.compiler.is_compiling():
            return _RmsNormFn.apply(x, float(eps))
        return _tl_rms_norm_op(x, float(eps))[0]
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(x.dtype)


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_ink2_rms_norm_fwd_k(D: int, eps: float, in_bf16: int, w_bf16: int, force_bf16: int = 0):
    m = T.dynamic("M")
    in_t, w_t = ("bfloat16" if in_bf16 else "float32"), ("bfloat16" if w_bf16 else "float32")
    out_t = "bfloat16" if (force_bf16 or (in_bf16 and w_bf16)) else "float32"
    in_b, w_b, fb = ("true" if in_bf16 else "false"), ("true" if w_bf16 else "false"), ("true" if force_bf16 else "false")

    @T.prim_func
    def main(X: T.Tensor([m, D], in_t), W: T.Tensor([D], w_t), Y: T.Tensor([m, D], out_t)):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_rms_norm_fwd_row<{in_b}, {w_b}, {fb}>", X.data, W.data, Y.data, D, eps)

    return main


@tilelang.jit(out_idx=[3, 4], pass_configs=_FAST_MATH)
def _tl_ink2_rms_norm_bwd_k(D: int, eps: float, grid_n: int, in_bf16: int, w_bf16: int, force_bf16: int = 0):
    m = T.dynamic("M")
    in_t, w_t = ("bfloat16" if in_bf16 else "float32"), ("bfloat16" if w_bf16 else "float32")
    out_t = "bfloat16" if (force_bf16 or (in_bf16 and w_bf16)) else "float32"
    in_b, w_b, fb = ("true" if in_bf16 else "false"), ("true" if w_bf16 else "false"), ("true" if force_bf16 else "false")

    @T.prim_func
    def main(DY: T.Tensor([m, D], out_t), X: T.Tensor([m, D], in_t), W: T.Tensor([D], w_t), DX: T.Tensor([m, D], in_t), DW_part: T.Tensor([grid_n, D], T.float32)):
        with T.Kernel(grid_n, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            smem_w = T.alloc_shared([D], "float32")
            smem_dw = T.alloc_shared([D], "float32")
            T.call_extern("void", f"archlab_ink2::ink2_rms_norm_bwd_persistent<{in_b}, {w_b}, {fb}>", DY.data, X.data, W.data, DX.data, DW_part.data, smem_w.data, smem_dw.data, m, D, eps, grid_n)

    return main


def _make_weighted_rms_norm_op(name: str, force_bf16: int):
    @torch.library.custom_op(name, mutates_args=())
    def _op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        d = int(x.shape[-1])
        return _tl_ink2_rms_norm_fwd_k(d, float(eps), int(x.dtype == torch.bfloat16), int(weight.dtype == torch.bfloat16), force_bf16)(
            x.contiguous().reshape(-1, d), weight.contiguous().reshape(d)
        ).reshape(*x.shape)

    @_op.register_fake
    def _fake(x, weight, eps):
        return torch.empty_like(x, dtype=(torch.bfloat16 if force_bf16 else torch.promote_types(x.dtype, weight.dtype)))

    def _setup(ctx, inputs, output):
        ctx.eps = float(inputs[2])
        ctx.save_for_backward(inputs[0], inputs[1])

    def _bwd(ctx, dy):
        x, weight = ctx.saved_tensors
        d = int(x.shape[-1])
        x2 = x.contiguous().reshape(-1, d)
        m = int(x2.shape[0])
        w = weight.contiguous().reshape(d)
        in_bf16, w_bf16 = int(x.dtype == torch.bfloat16), int(w.dtype == torch.bfloat16)
        out_dtype = torch.bfloat16 if (force_bf16 or (in_bf16 and w_bf16)) else torch.float32
        dx2, dw_part = _tl_ink2_rms_norm_bwd_k(d, ctx.eps, min(m, 2048), in_bf16, w_bf16, force_bf16)(dy.contiguous().to(out_dtype).reshape(m, d), x2, w)
        return dx2.reshape(*x.shape), dw_part.sum(0).to(weight.dtype), None

    _op.register_autograd(_bwd, setup_context=_setup)
    return _op


_tl_ink2_rms_norm_op = _make_weighted_rms_norm_op("archlab::weighted_rms_norm", 0)
_tl_ink2_rms_norm_bf16_op = _make_weighted_rms_norm_op("archlab::weighted_rms_norm_bf16", 1)


class _WeightedRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, force_bf16: int):
        d = int(x.shape[-1])
        in_bf, w_bf = int(x.dtype == torch.bfloat16), int(weight.dtype == torch.bfloat16)
        ctx.save_for_backward(x, weight)
        ctx.cfg = (float(eps), int(force_bf16), in_bf, w_bf)
        return _tl_ink2_rms_norm_fwd_k(d, float(eps), in_bf, w_bf, int(force_bf16))(
            _contig(x).reshape(-1, d), _contig(weight).reshape(d)
        ).reshape(*x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight = ctx.saved_tensors
        eps, force_bf16, in_bf, w_bf = ctx.cfg
        d = int(x.shape[-1])
        x2 = _contig(x).reshape(-1, d)
        m = int(x2.shape[0])
        w = _contig(weight).reshape(d)
        out_dt = torch.bfloat16 if (force_bf16 or (in_bf and w_bf)) else torch.float32
        dy_c = _contig(dy if dy.dtype == out_dt else dy.to(out_dt)).reshape(m, d)
        dx2, dw_part = _tl_ink2_rms_norm_bwd_k(d, eps, min(m, 2048), in_bf, w_bf, force_bf16)(dy_c, x2, w)
        return dx2.reshape(*x.shape), dw_part.sum(0).to(weight.dtype), None, None


def tl_weighted_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, force_bf16: bool = False) -> torch.Tensor:
    """Weighted RMSNorm matching PyTorch/TileLang Inkling-2 & MoE numerics."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and weight.dtype in (torch.bfloat16, torch.float32) and x.numel() > 0:
        if not torch.compiler.is_compiling():
            return _WeightedRmsNormFn.apply(x, weight, float(eps), int(force_bf16))
        op = _tl_ink2_rms_norm_bf16_op if force_bf16 else _tl_ink2_rms_norm_op
        return op(x, weight, float(eps))
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if x.dtype == torch.bfloat16:
        normed = normed.bfloat16().float()
    out = normed * weight.float()
    return out.bfloat16() if force_bf16 else out.to(torch.promote_types(x.dtype, weight.dtype))


def _align_rotary_pair(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if cos.ndim == 3:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    return cos.to(dtype=tensor.dtype, device=tensor.device).contiguous(), sin.to(dtype=tensor.dtype, device=tensor.device).contiguous()


@tilelang.jit(out_idx=[4, 5, 6, 7], pass_configs=_FAST_MATH)
def _tl_qk_rmsnorm_rope_fwd_k(HQ: int, HK: int, apply_rope: int, clip_threshold: float, eps: float):
    bn = T.dynamic("BN")
    cn = T.dynamic("CN")

    @T.prim_func
    def main(
        Q: T.Tensor((bn, HQ, 128), "bfloat16"), K: T.Tensor((bn, HK, 128), "bfloat16"),
        Cos: T.Tensor((cn, 128), "bfloat16"), Sin: T.Tensor((cn, 128), "bfloat16"),
        QOut: T.Tensor((bn, HQ, 128), "bfloat16"), KOut: T.Tensor((bn, HK, 128), "bfloat16"),
        QRstd: T.Tensor((bn, HQ), "float32"), KRstd: T.Tensor((bn, HK), "float32"),
        seq_len: T.int32, has_cos_b: T.int32,
    ):
        with T.Kernel(T.ceildiv(bn * (HQ + HK), 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::qk_rmsnorm_rope_fwd", Q.data, K.data, Cos.data, Sin.data, QOut.data, KOut.data, QRstd.data, KRstd.data, bn, seq_len, HQ, HK, has_cos_b, apply_rope, clip_threshold, eps)

    return main


@tilelang.jit(out_idx=[8, 9], pass_configs=_FAST_MATH)
def _tl_qk_rmsnorm_rope_bwd_k(HQ: int, HK: int, apply_rope: int, clip_threshold: float):
    bn = T.dynamic("BN")
    cn = T.dynamic("CN")

    @T.prim_func
    def main(
        DQOut: T.Tensor((bn, HQ, 128), "bfloat16"), DKOut: T.Tensor((bn, HK, 128), "bfloat16"),
        Q: T.Tensor((bn, HQ, 128), "bfloat16"), K: T.Tensor((bn, HK, 128), "bfloat16"),
        Cos: T.Tensor((cn, 128), "bfloat16"), Sin: T.Tensor((cn, 128), "bfloat16"),
        QRstd: T.Tensor((bn, HQ), "float32"), KRstd: T.Tensor((bn, HK), "float32"),
        DQ: T.Tensor((bn, HQ, 128), "bfloat16"), DK: T.Tensor((bn, HK, 128), "bfloat16"),
        seq_len: T.int32, has_cos_b: T.int32,
    ):
        with T.Kernel(T.ceildiv(bn * (HQ + HK), 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::qk_rmsnorm_rope_bwd", DQOut.data, DKOut.data, Q.data, K.data, Cos.data, Sin.data, QRstd.data, KRstd.data, DQ.data, DK.data, bn, seq_len, HQ, HK, has_cos_b, apply_rope, clip_threshold)

    return main


@torch.library.custom_op("archlab::tl_qk_norm_rope", mutates_args=())
def _tl_qk_norm_rope_op(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, apply_rope: bool, clip_threshold: float, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, hq, _ = q.shape
    hk = int(k.shape[2])
    bn = int(b) * int(n)
    qo, ko, qr, kr = _tl_qk_rmsnorm_rope_fwd_k(int(hq), hk, int(apply_rope), float(clip_threshold), float(eps))(
        q.contiguous().view(bn, hq, 128),
        k.contiguous().view(bn, hk, 128),
        cos.contiguous().view(-1, 128),
        sin.contiguous().view(-1, 128),
        int(n),
        int(cos.shape[0] > 1),
    )
    return qo.view(b, n, hq, 128), ko.view(b, n, hk, 128), qr.view(b, n, hq), kr.view(b, n, hk)


@_tl_qk_norm_rope_op.register_fake
def _tl_qk_norm_rope_fake(q, k, cos, sin, apply_rope, clip_threshold, eps):
    return torch.empty_like(q), torch.empty_like(k), q.new_empty(q.shape[:-1], dtype=torch.float32), k.new_empty(k.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("archlab::tl_qk_norm_rope_bwd", mutates_args=())
def _tl_qk_norm_rope_bwd_op(dqo: torch.Tensor, dko: torch.Tensor, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qr: torch.Tensor, kr: torch.Tensor, apply_rope: bool, clip_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, hq, _ = q.shape
    hk = int(k.shape[2])
    bn = int(b) * int(n)
    dq, dk = _tl_qk_rmsnorm_rope_bwd_k(int(hq), hk, int(apply_rope), float(clip_threshold))(
        dqo.contiguous().view(bn, hq, 128),
        dko.contiguous().view(bn, hk, 128),
        q.contiguous().view(bn, hq, 128),
        k.contiguous().view(bn, hk, 128),
        cos.contiguous().view(-1, 128),
        sin.contiguous().view(-1, 128),
        qr.contiguous().view(bn, hq),
        kr.contiguous().view(bn, hk),
        int(n),
        int(cos.shape[0] > 1),
    )
    return dq.view(b, n, hq, 128), dk.view(b, n, hk, 128)


@_tl_qk_norm_rope_bwd_op.register_fake
def _tl_qk_norm_rope_bwd_fake(dqo, dko, q, k, cos, sin, qr, kr, apply_rope, clip_threshold):
    return torch.empty_like(q), torch.empty_like(k)


def _tl_qk_norm_rope_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3], output[2], output[3])
    ctx.apply_rope = bool(inputs[4])
    ctx.clip_threshold = float(inputs[5])
    ctx.mark_non_differentiable(output[2], output[3])


def _tl_qk_norm_rope_bwd(ctx, dqo, dko, _dqr, _dkr):
    q, k, cos, sin, qr, kr = ctx.saved_tensors
    dq, dk = _tl_qk_norm_rope_bwd_op(dqo, dko, q, k, cos, sin, qr, kr, ctx.apply_rope, ctx.clip_threshold)
    return dq, dk, None, None, None, None, None


_tl_qk_norm_rope_op.register_autograd(_tl_qk_norm_rope_bwd, setup_context=_tl_qk_norm_rope_setup)


def _apply_adjacent_rotary_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    paired = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    swapped = torch.stack((paired[..., 1], paired[..., 0]), dim=-1).reshape_as(x)
    return (x * cos + swapped * sin).to(x.dtype)


def tl_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    apply_rope: bool = True,
    clip_threshold: float = 0.0,
    eps: float = RMS_EPS_BF16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K unweighted RMSNorm (+ smooth tanh clip) and adjacent-pair RoPE."""
    if cos is None or sin is None:
        cos_a = q.new_zeros((1, q.shape[1], 1, q.shape[-1]))
        sin_a = cos_a
    else:
        cos_a, sin_a = _align_rotary_pair(q, cos, sin)
    cap = float(clip_threshold)
    if q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and q.shape[-1] == 128 and q.numel() > 0:
        qo, ko, _, _ = _tl_qk_norm_rope_op(q, k, cos_a, sin_a, bool(apply_rope), cap, float(eps))
        return qo, ko
    qn = q.float() * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
    kn = k.float() * torch.rsqrt(k.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if cap > 0.0:
        qn = cap * torch.tanh(qn / cap)
        kn = cap * torch.tanh(kn / cap)
    qo, ko = qn.to(q.dtype), kn.to(k.dtype)
    if apply_rope:
        qo = _apply_adjacent_rotary_ref(qo, cos_a, sin_a)
        ko = _apply_adjacent_rotary_ref(ko, cos_a, sin_a)
    return qo, ko


@tilelang.jit(out_idx=[3, 4, 5], pass_configs=_FAST_MATH)
def _tl_gqa_qkv_split_rope_fwd_k(B: int, S: int, CosB: int, HQ: int, HK: int, D: int):
    per_kv = HQ // HK + 2

    @T.prim_func
    def main(
        Proj: T.Tensor((B, S, HK * per_kv * D), "bfloat16"),
        Cos: T.Tensor((CosB, S, 1, D), "bfloat16"), Sin: T.Tensor((CosB, S, 1, D), "bfloat16"),
        Q: T.Tensor((B, S, HQ, D), "bfloat16"), K: T.Tensor((B, S, HK, D), "bfloat16"), V: T.Tensor((B, S, HK, D), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(B * S * HK * per_kv, 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::gqa_qkv_split_rope_impl<{D}, false>", Proj.data, Q.data, K.data, V.data, Cos.data, Sin.data, B * S, S, HQ, HK, int(CosB > 1))

    return main


@tilelang.jit(out_idx=[5], pass_configs=_FAST_MATH)
def _tl_gqa_qkv_split_rope_bwd_k(B: int, S: int, CosB: int, HQ: int, HK: int, D: int):
    per_kv = HQ // HK + 2

    @T.prim_func
    def main(
        DQ: T.Tensor((B, S, HQ, D), "bfloat16"), DK: T.Tensor((B, S, HK, D), "bfloat16"), DV: T.Tensor((B, S, HK, D), "bfloat16"),
        Cos: T.Tensor((CosB, S, 1, D), "bfloat16"), Sin: T.Tensor((CosB, S, 1, D), "bfloat16"),
        DProj: T.Tensor((B, S, HK * per_kv * D), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(B * S * HK * per_kv, 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::gqa_qkv_split_rope_impl<{D}, true>", DProj.data, DQ.data, DK.data, DV.data, Cos.data, Sin.data, B * S, S, HQ, HK, int(CosB > 1))

    return main


@torch.library.custom_op("archlab::tl_gqa_qkv_split_rope", mutates_args=())
def _tl_gqa_qkv_split_rope_op(proj: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hq: int, hk: int, d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s = int(proj.shape[0]), int(proj.shape[1])
    return _tl_gqa_qkv_split_rope_fwd_k(b, s, int(cos.shape[0]), hq, hk, d)(proj.contiguous(), cos.contiguous(), sin.contiguous())


@_tl_gqa_qkv_split_rope_op.register_fake
def _tl_gqa_qkv_split_rope_fake(proj, cos, sin, hq, hk, d):
    b, s = proj.shape[0], proj.shape[1]
    return proj.new_empty((b, s, hq, d)), proj.new_empty((b, s, hk, d)), proj.new_empty((b, s, hk, d))


@torch.library.custom_op("archlab::tl_gqa_qkv_split_rope_bwd", mutates_args=())
def _tl_gqa_qkv_split_rope_bwd_op(dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hq: int, hk: int, d: int) -> torch.Tensor:
    b, s = int(dq.shape[0]), int(dq.shape[1])
    return _tl_gqa_qkv_split_rope_bwd_k(b, s, int(cos.shape[0]), hq, hk, d)(dq.contiguous(), dk.contiguous(), dv.contiguous(), cos.contiguous(), sin.contiguous())


@_tl_gqa_qkv_split_rope_bwd_op.register_fake
def _tl_gqa_qkv_split_rope_bwd_fake(dq, dk, dv, cos, sin, hq, hk, d):
    return dq.new_empty((dq.shape[0], dq.shape[1], hk * (hq // hk + 2) * d))


def _tl_gqa_qkv_split_rope_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2])
    ctx.cfg = (int(inputs[3]), int(inputs[4]), int(inputs[5]))


def _tl_gqa_qkv_split_rope_bwd(ctx, dq, dk, dv):
    cos, sin = ctx.saved_tensors
    hq, hk, d = ctx.cfg
    return _tl_gqa_qkv_split_rope_bwd_op(dq, dk, dv, cos, sin, hq, hk, d), None, None, None, None, None


_tl_gqa_qkv_split_rope_op.register_autograd(_tl_gqa_qkv_split_rope_bwd, setup_context=_tl_gqa_qkv_split_rope_setup)


def _apply_split_rotary_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


def tl_gqa_qkv_split_rope(proj: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, num_heads: int, num_kv_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed `[B, S, HK * (G + 2) * D]` GQA projection and apply split-half RoPE to Q/K."""
    cos_a, sin_a = _align_rotary_pair(proj, cos, sin)
    if proj.is_cuda and proj.dtype == torch.bfloat16 and head_dim in (64, 128) and proj.numel() > 0:
        return _tl_gqa_qkv_split_rope_op(proj, cos_a, sin_a, int(num_heads), int(num_kv_heads), int(head_dim))
    b, s = int(proj.shape[0]), int(proj.shape[1])
    groups = num_heads // num_kv_heads
    packed = proj.view(b, s, num_kv_heads, groups + 2, head_dim)
    q = packed[:, :, :, :groups, :].reshape(b, s, num_heads, head_dim)
    k = packed[:, :, :, groups, :]
    v = packed[:, :, :, groups + 1, :]
    return _apply_split_rotary_ref(q, cos_a, sin_a), _apply_split_rotary_ref(k, cos_a, sin_a), v.contiguous()


@tilelang.jit(out_idx=[4, 5], pass_configs=_FAST_MATH)
def _tl_rope_qk_k(B: int, S: int, CosB: int, HQ: int, HK: int, D: int, bwd: int):
    @T.prim_func
    def main(Q: T.Tensor((B, S, HQ, D), "bfloat16"), K: T.Tensor((B, S, HK, D), "bfloat16"), Cos: T.Tensor((CosB, S, 1, D), "bfloat16"), Sin: T.Tensor((CosB, S, 1, D), "bfloat16"), QO: T.Tensor((B, S, HQ, D), "bfloat16"), KO: T.Tensor((B, S, HK, D), "bfloat16")):
        with T.Kernel(T.ceildiv(B * S * (HQ + HK), 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::rope_qk_impl<{D}, {'true' if bwd else 'false'}>", Q.data, K.data, Cos.data, Sin.data, QO.data, KO.data, B * S, S, HQ, HK, int(CosB > 1))

    return main


@torch.library.custom_op("archlab::tl_rope_qk", mutates_args=())
def _tl_rope_qk_op(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, hq, d = q.shape
    return _tl_rope_qk_k(int(b), int(s), int(cos.shape[0]), int(hq), int(k.shape[2]), int(d), 0)(q.contiguous(), k.contiguous(), cos.contiguous(), sin.contiguous())


@_tl_rope_qk_op.register_fake
def _tl_rope_qk_fake(q, k, cos, sin):
    return torch.empty_like(q), torch.empty_like(k)


@torch.library.custom_op("archlab::tl_rope_qk_bwd", mutates_args=())
def _tl_rope_qk_bwd_op(dqo: torch.Tensor, dko: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, hq, d = dqo.shape
    return _tl_rope_qk_k(int(b), int(s), int(cos.shape[0]), int(hq), int(dko.shape[2]), int(d), 1)(dqo.contiguous(), dko.contiguous(), cos.contiguous(), sin.contiguous())


@_tl_rope_qk_bwd_op.register_fake
def _tl_rope_qk_bwd_fake(dqo, dko, cos, sin):
    return torch.empty_like(dqo), torch.empty_like(dko)


def _tl_rope_qk_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[2], inputs[3])


def _tl_rope_qk_bwd(ctx, dqo, dko):
    cos, sin = ctx.saved_tensors
    dq, dk = _tl_rope_qk_bwd_op(dqo, dko, cos, sin)
    return dq, dk, None, None


_tl_rope_qk_op.register_autograd(_tl_rope_qk_bwd, setup_context=_tl_rope_qk_setup)


def tl_rope_qk(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused split-half RoPE on Q and K (`D` in `{64, 128}`)."""
    cos_a, sin_a = _align_rotary_pair(q, cos, sin)
    if q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and q.shape[-1] in (64, 128) and q.numel() > 0:
        return _tl_rope_qk_op(q, k, cos_a, sin_a)
    return _apply_split_rotary_ref(q, cos_a, sin_a), _apply_split_rotary_ref(k, cos_a, sin_a)


@tilelang.jit(out_idx=[6, 7, 8, 9], pass_configs=_FAST_MATH)
def _tl_weighted_qk_norm_rope_fwd_k(B: int, S: int, CosB: int, HQ: int, HK: int, D: int, w_bf16: int, eps: float):
    w_t, wb = ("bfloat16" if w_bf16 else "float32"), ("true" if w_bf16 else "false")

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, HQ, D), "bfloat16"), K: T.Tensor((B, S, HK, D), "bfloat16"),
        QW: T.Tensor((D,), w_t), KW: T.Tensor((D,), w_t),
        Cos: T.Tensor((CosB, S, 1, D), "bfloat16"), Sin: T.Tensor((CosB, S, 1, D), "bfloat16"),
        QO: T.Tensor((B, S, HQ, D), "bfloat16"), KO: T.Tensor((B, S, HK, D), "bfloat16"),
        QR: T.Tensor((B, S, HQ), "float32"), KR: T.Tensor((B, S, HK), "float32"),
    ):
        with T.Kernel(T.ceildiv(B * S * (HQ + HK), 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::weighted_qk_norm_rope_fwd<{D}, {wb}>", Q.data, K.data, QW.data, KW.data, Cos.data, Sin.data, QO.data, KO.data, QR.data, KR.data, B * S, S, HQ, HK, int(CosB > 1), eps)

    return main


@tilelang.jit(out_idx=[10, 11, 12, 13], pass_configs=_FAST_MATH)
def _tl_weighted_qk_norm_rope_bwd_k(B: int, S: int, CosB: int, HQ: int, HK: int, D: int, w_bf16: int, grid_m: int):
    w_t, wb = ("bfloat16" if w_bf16 else "float32"), ("true" if w_bf16 else "false")

    @T.prim_func
    def main(
        DQO: T.Tensor((B, S, HQ, D), "bfloat16"), DKO: T.Tensor((B, S, HK, D), "bfloat16"),
        Q: T.Tensor((B, S, HQ, D), "bfloat16"), K: T.Tensor((B, S, HK, D), "bfloat16"),
        QW: T.Tensor((D,), w_t), KW: T.Tensor((D,), w_t),
        Cos: T.Tensor((CosB, S, 1, D), "bfloat16"), Sin: T.Tensor((CosB, S, 1, D), "bfloat16"),
        QR: T.Tensor((B, S, HQ), "float32"), KR: T.Tensor((B, S, HK), "float32"),
        DQ: T.Tensor((B, S, HQ, D), "bfloat16"), DK: T.Tensor((B, S, HK, D), "bfloat16"),
        DQWP: T.Tensor((grid_m, D), "float32"), DKWP: T.Tensor((grid_m, D), "float32"),
    ):
        with T.Kernel(grid_m, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", f"archlab_ops::weighted_qk_norm_rope_bwd<{D}, {wb}>", DQO.data, DKO.data, Q.data, K.data, QW.data, KW.data, Cos.data, Sin.data, QR.data, KR.data, DQ.data, DK.data, DQWP.data, DKWP.data, B * S, S, HQ, HK, int(CosB > 1), grid_m)

    return main


@torch.library.custom_op("archlab::tl_weighted_qk_norm_rope", mutates_args=())
def _tl_weighted_qk_norm_rope_op(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, hq, d = q.shape
    kwc = kw if kw.dtype == qw.dtype else kw.to(qw.dtype)
    return _tl_weighted_qk_norm_rope_fwd_k(int(b), int(s), int(cos.shape[0]), int(hq), int(k.shape[2]), int(d), int(qw.dtype == torch.bfloat16), float(eps))(
        q.contiguous(), k.contiguous(), qw.contiguous(), kwc.contiguous(), cos.contiguous(), sin.contiguous()
    )


@_tl_weighted_qk_norm_rope_op.register_fake
def _tl_weighted_qk_norm_rope_fake(q, k, qw, kw, cos, sin, eps):
    return torch.empty_like(q), torch.empty_like(k), q.new_empty(q.shape[:-1], dtype=torch.float32), k.new_empty(k.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("archlab::tl_weighted_qk_norm_rope_bwd", mutates_args=())
def _tl_weighted_qk_norm_rope_bwd_op(dqo: torch.Tensor, dko: torch.Tensor, q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qr: torch.Tensor, kr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, hq, d = q.shape
    kwc = kw if kw.dtype == qw.dtype else kw.to(qw.dtype)
    grid_m = min(int(b * s), 512)
    dq, dk, dqwp, dkwp = _tl_weighted_qk_norm_rope_bwd_k(int(b), int(s), int(cos.shape[0]), int(hq), int(k.shape[2]), int(d), int(qw.dtype == torch.bfloat16), grid_m)(
        dqo.contiguous(), dko.contiguous(), q.contiguous(), k.contiguous(), qw.contiguous(), kwc.contiguous(), cos.contiguous(), sin.contiguous(), qr, kr
    )
    return dq, dk, dqwp.sum(0).to(qw.dtype), dkwp.sum(0).to(kw.dtype)


@_tl_weighted_qk_norm_rope_bwd_op.register_fake
def _tl_weighted_qk_norm_rope_bwd_fake(dqo, dko, q, k, qw, kw, cos, sin, qr, kr):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(qw), torch.empty_like(kw)


def _tl_weighted_qk_norm_rope_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], output[2], output[3])
    ctx.mark_non_differentiable(output[2], output[3])


def _tl_weighted_qk_norm_rope_bwd(ctx, dqo, dko, _dqr, _dkr):
    q, k, qw, kw, cos, sin, qr, kr = ctx.saved_tensors
    dq, dk, dqw, dkw = _tl_weighted_qk_norm_rope_bwd_op(dqo, dko, q, k, qw, kw, cos, sin, qr, kr)
    return dq, dk, (dqw if qw.requires_grad else None), (dkw if kw.requires_grad else None), None, None, None


_tl_weighted_qk_norm_rope_op.register_autograd(_tl_weighted_qk_norm_rope_bwd, setup_context=_tl_weighted_qk_norm_rope_setup)


def tl_weighted_qk_norm_rope(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused learnable-weight Q/K RMSNorm + split-half RoPE (`D` in `{64, 128}`)."""
    cos_a, sin_a = _align_rotary_pair(q, cos, sin)
    if q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and q.shape[-1] in (64, 128) and qw.dtype in (torch.bfloat16, torch.float32) and q.numel() > 0:
        qo, ko, _, _ = _tl_weighted_qk_norm_rope_op(q, k, qw, kw, cos_a, sin_a, float(eps))
        return qo, ko
    qn = tl_weighted_rms_norm(q, qw, eps, force_bf16=True)
    kn = tl_weighted_rms_norm(k, kw, eps, force_bf16=True)
    return _apply_split_rotary_ref(qn, cos_a, sin_a), _apply_split_rotary_ref(kn, cos_a, sin_a)


@tilelang.jit(out_idx=[4], pass_configs=_FAST_MATH)
def _tl_xsa_gate_fwd_k(HQ: int, HK: int, has_xsa: int, has_gate: int):
    bn = T.dynamic("BN")
    kv_bn = T.dynamic("KVBN")
    g_bn = T.dynamic("GBN")

    @T.prim_func
    def main(
        Out: T.Tensor((bn, HQ, 128), "bfloat16"), V: T.Tensor((kv_bn, HK, 128), "bfloat16"),
        Alpha: T.Tensor((HQ,), "float32"), Gate: T.Tensor((g_bn, HQ), "bfloat16"),
        Y: T.Tensor((bn, HQ, 128), "bfloat16"), xsa_eps: T.float32, gate_scale: T.float32,
    ):
        with T.Kernel(T.ceildiv(bn * HK, 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::xsa_gate_fwd", Out.data, V.data, Alpha.data, Gate.data, Y.data, bn, HQ, HK, has_xsa, has_gate, xsa_eps, gate_scale)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_xsa_gate_bwd_k(HQ: int, HK: int, has_xsa: int, has_gate: int):
    bn = T.dynamic("BN")
    kv_bn = T.dynamic("KVBN")
    g_bn = T.dynamic("GBN")

    @T.prim_func
    def main(
        DY: T.Tensor((bn, HQ, 128), "bfloat16"), Out: T.Tensor((bn, HQ, 128), "bfloat16"),
        V: T.Tensor((kv_bn, HK, 128), "bfloat16"), Alpha: T.Tensor((HQ,), "float32"),
        Gate: T.Tensor((g_bn, HQ), "bfloat16"),
        DOut: T.Tensor((bn, HQ, 128), "bfloat16"), DV: T.Tensor((kv_bn, HK, 128), "bfloat16"),
        DAlpha: T.Tensor((HQ,), "float32"), DGate: T.Tensor((g_bn, HQ), "bfloat16"),
        xsa_eps: T.float32, gate_scale: T.float32,
    ):
        with T.Kernel(T.ceildiv(bn * HK, 8), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::xsa_gate_bwd", DY.data, Out.data, V.data, Alpha.data, Gate.data, DOut.data, DV.data, DAlpha.data, DGate.data, bn, HQ, HK, has_xsa, has_gate, xsa_eps, gate_scale)

    return main


@torch.library.custom_op("archlab::tl_xsa_gate", mutates_args=())
def _tl_xsa_gate_op(out: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, gate: torch.Tensor, has_xsa: bool, has_gate: bool, xsa_eps: float, gate_scale: float) -> torch.Tensor:
    b, n, hq, _ = out.shape
    hk = int(v.shape[2])
    bn = int(b) * int(n)
    return _tl_xsa_gate_fwd_k(int(hq), hk, int(has_xsa), int(has_gate))(
        out.contiguous().view(bn, hq, 128), v.contiguous().view(-1, hk, 128), alpha.contiguous(), gate.contiguous().view(-1, hq), float(xsa_eps), float(gate_scale)
    ).view(b, n, hq, 128)


@_tl_xsa_gate_op.register_fake
def _tl_xsa_gate_fake(out, v, alpha, gate, has_xsa, has_gate, xsa_eps, gate_scale):
    return torch.empty_like(out)


@torch.library.custom_op("archlab::tl_xsa_gate_bwd", mutates_args=())
def _tl_xsa_gate_bwd_op(dy: torch.Tensor, out: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, gate: torch.Tensor, has_xsa: bool, has_gate: bool, xsa_eps: float, gate_scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, hq, _ = out.shape
    hk = int(v.shape[2])
    bn = int(b) * int(n)
    kv_bn = int(v.shape[0]) * int(v.shape[1])
    g_bn = int(gate.shape[0]) * int(gate.shape[1])
    dout = torch.empty((bn, hq, 128), device=out.device, dtype=torch.bfloat16)
    dv = torch.empty((kv_bn, hk, 128), device=v.device, dtype=torch.bfloat16)
    dalpha = torch.zeros_like(alpha, dtype=torch.float32)
    dgate = torch.empty((g_bn, hq), device=gate.device, dtype=torch.bfloat16)
    _tl_xsa_gate_bwd_k(int(hq), hk, int(has_xsa), int(has_gate))(
        dy.contiguous().view(bn, hq, 128), out.contiguous().view(bn, hq, 128), v.contiguous().view(kv_bn, hk, 128), alpha.contiguous(), gate.contiguous().view(g_bn, hq), dout, dv, dalpha, dgate, float(xsa_eps), float(gate_scale)
    )
    return dout.view(b, n, hq, 128), dv.view_as(v), dalpha, dgate.view_as(gate)


@_tl_xsa_gate_bwd_op.register_fake
def _tl_xsa_gate_bwd_fake(dy, out, v, alpha, gate, has_xsa, has_gate, xsa_eps, gate_scale):
    b, n, hq, _ = out.shape
    hk = v.shape[2]
    return torch.empty_like(out), v.new_empty((b, n, hk, 128)), torch.empty_like(alpha, dtype=torch.float32), torch.empty_like(gate)


def _tl_xsa_gate_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3])
    ctx.cfg = (bool(inputs[4]), bool(inputs[5]), float(inputs[6]), float(inputs[7]))


def _tl_xsa_gate_bwd(ctx, dy):
    out, v, alpha, gate = ctx.saved_tensors
    has_xsa, has_gate, xsa_eps, gate_scale = ctx.cfg
    dout, dv, dalpha, dgate = _tl_xsa_gate_bwd_op(dy, out, v, alpha, gate, has_xsa, has_gate, xsa_eps, gate_scale)
    return dout, (dv if has_xsa else None), (dalpha if has_xsa else None), (dgate if has_gate else None), None, None, None, None


_tl_xsa_gate_op.register_autograd(_tl_xsa_gate_bwd, setup_context=_tl_xsa_gate_setup)


def tl_xsa_gate(
    out: torch.Tensor,
    v: torch.Tensor | None,
    alpha: torch.Tensor | None,
    gate: torch.Tensor | None,
    *,
    xsa_eps: float = 1e-12,
    gate_scale: float = 2.0,
) -> torch.Tensor:
    """Fused Exclusive Self-Attention projection + head-wise sigmoid gating."""
    has_xsa = v is not None and alpha is not None
    has_gate = gate is not None
    if not has_xsa and not has_gate:
        return out
    b, n, hq, d = out.shape
    if out.is_cuda and out.dtype == torch.bfloat16 and d == 128 and hq <= 32 and out.numel() > 0:
        v_t = v if has_xsa else _dummy_tensor(out.device, torch.bfloat16, (b, n, 1, 128))
        alpha_t = alpha.float() if has_xsa else _dummy_tensor(out.device, torch.float32, (hq,))
        gate_t = gate.to(torch.bfloat16) if has_gate else _dummy_tensor(out.device, torch.bfloat16, (b, n, hq))
        y = _tl_xsa_gate_op(out, v_t, alpha_t, gate_t, has_xsa, has_gate, float(xsa_eps), float(gate_scale))
        return y
    y = out
    if has_xsa:
        hk = int(v.shape[2])
        groups = hq // hk
        grouped = y.view(b, n, hk, groups, d)
        v_dir = F.normalize(v.float(), dim=-1, eps=float(xsa_eps)).unsqueeze(3)
        proj = (grouped.float() * v_dir).sum(dim=-1, keepdim=True) * v_dir
        corr = (torch.tanh(alpha.float()).view(1, 1, hk, groups, 1) * proj).to(y.dtype)
        y = (grouped - corr).view(b, n, hq, d)
    if has_gate:
        gf = (float(gate_scale) * torch.sigmoid(gate.float())).to(y.dtype).unsqueeze(-1)
        y = y * gf
    return y


@tilelang.jit(out_idx=[4], pass_configs=_FAST_MATH)
def _tl_dual_scale_add_fwd_k(round_bf16: int):
    n8 = T.dynamic("N8")

    @T.prim_func
    def main(A: T.Tensor((n8, 8), "bfloat16"), B: T.Tensor((n8, 8), "bfloat16"), SA: T.Tensor((1,), "float32"), SB: T.Tensor((1,), "float32"), Out: T.Tensor((n8, 8), "bfloat16")):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::dual_scale_add_fwd", A.data, B.data, SA.data, SB.data, Out.data, n8, round_bf16)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_dual_scale_add_bwd_k(grad_scales: int, round_bf16: int):
    n8 = T.dynamic("N8")

    @T.prim_func
    def main(
        DY: T.Tensor((n8, 8), "bfloat16"), A: T.Tensor((n8, 8), "bfloat16"), B: T.Tensor((n8, 8), "bfloat16"),
        SA: T.Tensor((1,), "float32"), SB: T.Tensor((1,), "float32"),
        DA: T.Tensor((n8, 8), "bfloat16"), DB: T.Tensor((n8, 8), "bfloat16"),
        DSA: T.Tensor((1,), "float32"), DSB: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::dual_scale_add_bwd", DY.data, A.data, B.data, SA.data, SB.data, DA.data, DB.data, DSA.data, DSB.data, n8, grad_scales, round_bf16)

    return main


@torch.library.custom_op("archlab::tl_dual_scale_add", mutates_args=())
def _tl_dual_scale_add_op(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, round_bf16: bool = True) -> torch.Tensor:
    return _tl_dual_scale_add_fwd_k(int(round_bf16))(
        a.contiguous().view(-1, 8), b.contiguous().view(-1, 8), sa.float().reshape(1), sb.float().reshape(1)
    ).reshape(a.shape)


@_tl_dual_scale_add_op.register_fake
def _tl_dual_scale_add_fake(a, b, sa, sb, round_bf16=True):
    return torch.empty_like(a)


@torch.library.custom_op("archlab::tl_dual_scale_add_bwd", mutates_args=())
def _tl_dual_scale_add_bwd_op(dy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, grad_scales: bool, round_bf16: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ac, bc = a.contiguous().view(-1, 8), b.contiguous().view(-1, 8)
    da, db = torch.empty_like(ac), torch.empty_like(bc)
    dsa, dsb = torch.zeros(1, device=a.device, dtype=torch.float32), torch.zeros(1, device=b.device, dtype=torch.float32)
    _tl_dual_scale_add_bwd_k(int(grad_scales), int(round_bf16))(dy.contiguous().view(-1, 8), ac, bc, sa.float().reshape(1), sb.float().reshape(1), da, db, dsa, dsb)
    return da.reshape(a.shape), db.reshape(b.shape), dsa.reshape(sa.shape).to(sa.dtype), dsb.reshape(sb.shape).to(sb.dtype)


@_tl_dual_scale_add_bwd_op.register_fake
def _tl_dual_scale_add_bwd_fake(dy, a, b, sa, sb, grad_scales, round_bf16):
    return torch.empty_like(a), torch.empty_like(b), torch.empty_like(sa), torch.empty_like(sb)


def _tl_dual_scale_add_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], inputs[3])
    ctx.grad_scales = bool(inputs[2].requires_grad or inputs[3].requires_grad)
    ctx.round_bf16 = bool(inputs[4])


def _tl_dual_scale_add_bwd(ctx, dy):
    a, b, sa, sb = ctx.saved_tensors
    da, db, dsa, dsb = _tl_dual_scale_add_bwd_op(dy, a, b, sa, sb, ctx.grad_scales, ctx.round_bf16)
    return da, db, (dsa if ctx.grad_scales else None), (dsb if ctx.grad_scales else None), None


_tl_dual_scale_add_op.register_autograd(_tl_dual_scale_add_bwd, setup_context=_tl_dual_scale_add_setup)


def tl_dual_scale_add(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, *, round_bf16: bool = True) -> torch.Tensor:
    """Compute `sa * a + sb * b` with optional BF16 scalar rounding matching Limite residual streams."""
    if a.is_cuda and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16 and a.numel() > 0 and a.numel() % 8 == 0:
        return _tl_dual_scale_add_op(a, b, sa, sb, bool(round_bf16))
    sa_t = sa.to(a.dtype) if round_bf16 else sa.float()
    sb_t = sb.to(b.dtype) if round_bf16 else sb.float()
    return (sa_t * a + sb_t * b).to(a.dtype)


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_scaled_add_fwd_k(has_a: int = 1):
    n8 = T.dynamic("N8")
    a8 = n8 if has_a else 1

    @T.prim_func
    def main(A: T.Tensor((a8, 8), "bfloat16"), B: T.Tensor((n8, 8), "bfloat16"), S: T.Tensor((1,), "float32"), Out: T.Tensor((n8, 8), "bfloat16")):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::scaled_add_fwd", A.data, B.data, S.data, Out.data, n8, has_a)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_scaled_add_bwd_k():
    n8 = T.dynamic("N8")

    @T.prim_func
    def main(DY: T.Tensor((n8, 8), "bfloat16"), B: T.Tensor((n8, 8), "bfloat16"), S: T.Tensor((1,), "float32"), DB: T.Tensor((n8, 8), "bfloat16"), DS: T.Tensor((1,), "float32")):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::scaled_add_bwd", DY.data, B.data, S.data, DB.data, DS.data, n8)

    return main


@torch.library.custom_op("archlab::tl_scaled_add", mutates_args=())
def _tl_scaled_add_op(a: torch.Tensor, b: torch.Tensor, s: torch.Tensor, has_a: bool = True) -> torch.Tensor:
    bc = b.contiguous().view(-1, 8)
    ac = a.contiguous().view(-1, 8) if has_a else _dummy_tensor(b.device, torch.bfloat16, (1, 8))
    return _tl_scaled_add_fwd_k(int(bool(has_a)))(ac, bc, s.float().reshape(1)).reshape(b.shape)


@_tl_scaled_add_op.register_fake
def _tl_scaled_add_fake(a, b, s, has_a=True):
    return torch.empty_like(b)


@torch.library.custom_op("archlab::tl_scaled_add_bwd", mutates_args=())
def _tl_scaled_add_bwd_op(dy: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bc = b.contiguous().view(-1, 8)
    db, ds = torch.empty_like(bc), torch.zeros(1, device=b.device, dtype=torch.float32)
    _tl_scaled_add_bwd_k()(dy.contiguous().view(-1, 8), bc, s.float().reshape(1), db, ds)
    return db.reshape(b.shape), ds.reshape(s.shape).to(s.dtype)


@_tl_scaled_add_bwd_op.register_fake
def _tl_scaled_add_bwd_fake(dy, b, s):
    return torch.empty_like(b), torch.empty_like(s)


def _tl_scaled_add_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2])
    ctx.has_a = bool(inputs[3])


def _tl_scaled_add_bwd(ctx, dy):
    b, s = ctx.saved_tensors
    db, ds = _tl_scaled_add_bwd_op(dy, b, s)
    return (dy if ctx.has_a else None), db, (ds if s.requires_grad else None), None


_tl_scaled_add_op.register_autograd(_tl_scaled_add_bwd, setup_context=_tl_scaled_add_setup)


def tl_scaled_add(a: torch.Tensor | None, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Compute `a + s * b` (or `s * b` if `a is None`) via fused TileLang kernel."""
    has_a = a is not None
    if b.is_cuda and b.dtype == torch.bfloat16 and b.numel() > 0 and b.numel() % 8 == 0 and (not has_a or a.dtype == torch.bfloat16):
        ac = a if has_a else _dummy_tensor(b.device, torch.bfloat16, (8,))
        return _tl_scaled_add_op(ac, b, s, has_a)
    sb = (s.float() * b.float()).to(b.dtype)
    return (a + sb) if has_a else sb


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_sigmoid_mul_fwd_k():
    n8 = T.dynamic("N8")

    @T.prim_func
    def main(A: T.Tensor((n8, 8), "bfloat16"), G: T.Tensor((n8, 8), "bfloat16"), Y: T.Tensor((n8, 8), "bfloat16")):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::sigmoid_mul_fwd_row", A.data, G.data, Y.data, n8)

    return main


@tilelang.jit(out_idx=[3, 4], pass_configs=_FAST_MATH)
def _tl_sigmoid_mul_bwd_k():
    n8 = T.dynamic("N8")

    @T.prim_func
    def main(DY: T.Tensor((n8, 8), "bfloat16"), A: T.Tensor((n8, 8), "bfloat16"), G: T.Tensor((n8, 8), "bfloat16"), DA: T.Tensor((n8, 8), "bfloat16"), DG: T.Tensor((n8, 8), "bfloat16")):
        with T.Kernel(T.ceildiv(n8, 256), threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::sigmoid_mul_bwd_row", DY.data, A.data, G.data, DA.data, DG.data, n8)

    return main


@torch.library.custom_op("archlab::tl_sigmoid_mul", mutates_args=())
def _tl_sigmoid_mul_op(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return _tl_sigmoid_mul_fwd_k()(a.contiguous().view(-1, 8), g.contiguous().view(-1, 8)).reshape(a.shape)


@_tl_sigmoid_mul_op.register_fake
def _tl_sigmoid_mul_fake(a, g):
    return torch.empty_like(a)


@torch.library.custom_op("archlab::tl_sigmoid_mul_bwd", mutates_args=())
def _tl_sigmoid_mul_bwd_op(dy: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    da, dg = _tl_sigmoid_mul_bwd_k()(dy.contiguous().view(-1, 8), a.contiguous().view(-1, 8), g.contiguous().view(-1, 8))
    return da.reshape(a.shape), dg.reshape(g.shape)


@_tl_sigmoid_mul_bwd_op.register_fake
def _tl_sigmoid_mul_bwd_fake(dy, a, g):
    return torch.empty_like(a), torch.empty_like(g)


def _tl_sigmoid_mul_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _tl_sigmoid_mul_bwd(ctx, dy):
    a, b = ctx.saved_tensors
    return _tl_sigmoid_mul_bwd_op(dy, a, b)


_tl_sigmoid_mul_op.register_autograd(_tl_sigmoid_mul_bwd, setup_context=_tl_sigmoid_mul_setup)


class _SigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor):
        ctx.save_for_backward(a, g)
        return _tl_sigmoid_mul_fwd_k()(_contig(a).view(-1, 8), _contig(g).view(-1, 8)).reshape(a.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a, g = ctx.saved_tensors
        da, dg = _tl_sigmoid_mul_bwd_k()(_contig(dy).view(-1, 8), _contig(a).view(-1, 8), _contig(g).view(-1, 8))
        return da.reshape(a.shape), dg.reshape(g.shape)


def tl_sigmoid_mul(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Compute `a * sigmoid(g)` via fused TileLang kernel."""
    if a.is_cuda and a.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and a.shape == g.shape and a.numel() > 0 and a.numel() % 8 == 0:
        if not torch.compiler.is_compiling():
            return _SigmoidMulFn.apply(a, g)
        return _tl_sigmoid_mul_op(a, g)
    return (a.float() * torch.sigmoid(g.float())).to(a.dtype)


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_soft_swiglu_fwd_k(inter_dim: int, g_cap: float, u_cap: float):
    m = T.dynamic("M")

    @T.prim_func
    def main(GU: T.Tensor((m, 2 * inter_dim), "bfloat16"), Out: T.Tensor((m, inter_dim), "bfloat16")):
        with T.Kernel(m, T.ceildiv(inter_dim // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::softcapped_swiglu_fwd_row", GU.data, Out.data, m, inter_dim, g_cap, u_cap)

    return main


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_soft_swiglu_bwd_k(inter_dim: int, g_cap: float, u_cap: float):
    m = T.dynamic("M")

    @T.prim_func
    def main(DY: T.Tensor((m, inter_dim), "bfloat16"), GU: T.Tensor((m, 2 * inter_dim), "bfloat16"), DGU: T.Tensor((m, 2 * inter_dim), "bfloat16")):
        with T.Kernel(m, T.ceildiv(inter_dim // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::softcapped_swiglu_bwd_row", DY.data, GU.data, DGU.data, m, inter_dim, g_cap, u_cap)

    return main


@torch.library.custom_op("archlab::tl_softcapped_swiglu", mutates_args=())
def _tl_softcapped_swiglu_op(gate_up: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
    i_dim = gate_up.shape[-1] // 2
    if not gate_up.is_cuda or gate_up.dtype != torch.bfloat16 or gate_up.numel() == 0 or (i_dim % 8 != 0):
        g, u = gate_up.float().chunk(2, dim=-1)
        sg = (g_cap * torch.tanh(g / g_cap)) if g_cap > 0 else g
        su = (u_cap * torch.tanh(u / u_cap)) if u_cap > 0 else u
        act = sg * torch.sigmoid(g)
        if g_cap < -0.5 and gate_up.dtype == torch.bfloat16:
            act = act.bfloat16().float()
        return (act * su).to(gate_up.dtype)
    gu2 = gate_up.contiguous().view(-1, 2 * i_dim)
    if gu2.shape[0] == 0:
        return gate_up.new_empty(*gate_up.shape[:-1], i_dim)
    return _tl_soft_swiglu_fwd_k(i_dim, float(g_cap), float(u_cap))(gu2).reshape(*gate_up.shape[:-1], i_dim)


@_tl_softcapped_swiglu_op.register_fake
def _tl_softcapped_swiglu_fake(gate_up, g_cap, u_cap):
    return gate_up.new_empty(*gate_up.shape[:-1], gate_up.shape[-1] // 2)


@torch.library.custom_op("archlab::tl_softcapped_swiglu_bwd", mutates_args=())
def _tl_softcapped_swiglu_bwd_op(dy: torch.Tensor, gu: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
    i_dim = gu.shape[-1] // 2
    if not gu.is_cuda or gu.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or gu.numel() == 0 or (i_dim % 8 != 0):
        g, u = gu.float().chunk(2, dim=-1)
        sig = torch.sigmoid(g)
        tg = torch.tanh(g / g_cap) if g_cap > 0 else torch.zeros_like(g)
        tu = torch.tanh(u / u_cap) if u_cap > 0 else torch.zeros_like(u)
        sg = (g_cap * tg) if g_cap > 0 else g
        su = (u_cap * tu) if u_cap > 0 else u
        df = dy.float()
        dg = df * su * sig * ((1.0 - tg * tg) + sg * (1.0 - sig))
        du = df * sg * sig * (1.0 - tu * tu)
        return torch.cat([dg, du], dim=-1).to(gu.dtype)
    dy2 = dy.contiguous().view(-1, i_dim)
    gu2 = gu.contiguous().view(-1, 2 * i_dim)
    if gu2.shape[0] == 0:
        return torch.empty_like(gu)
    return _tl_soft_swiglu_bwd_k(i_dim, float(g_cap), float(u_cap))(dy2, gu2).reshape_as(gu)


@_tl_softcapped_swiglu_bwd_op.register_fake
def _tl_softcapped_swiglu_bwd_fake(dy, gu, g_cap, u_cap):
    return torch.empty_like(gu)


def _tl_softcapped_swiglu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])
    ctx.caps = (float(inputs[1]), float(inputs[2]))


def _tl_softcapped_swiglu_bwd(ctx, dy):
    (gu,) = ctx.saved_tensors
    g_cap, u_cap = ctx.caps
    return _tl_softcapped_swiglu_bwd_op(dy, gu, g_cap, u_cap), None, None


_tl_softcapped_swiglu_op.register_autograd(_tl_softcapped_swiglu_bwd, setup_context=_tl_softcapped_swiglu_setup)


def tl_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused standard SwiGLU (`silu(gate) * up` with BF16 intermediate rounding match)."""
    return _tl_softcapped_swiglu_op(gate_up, -1.0, -1.0)


def tl_softcapped_swiglu(gate_up: torch.Tensor, *, g_cap: float = 30.0, u_cap: float | None = None) -> torch.Tensor:
    """Fused softcapped SwiGLU (`(g_cap*tanh(g/g_cap))*sigmoid(g)*(u_cap*tanh(u/u_cap))`)."""
    uc = float(g_cap) if u_cap is None else float(u_cap)
    return _tl_softcapped_swiglu_op(gate_up, float(g_cap), uc)


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_short_conv4_fwd_k(B: int, S: int, D: int):
    @T.prim_func
    def main(X: T.Tensor((B, S, D), "bfloat16"), WT: T.Tensor((4, D), "float32"), Out: T.Tensor((B, S, D), "bfloat16")):
        with T.Kernel(B * T.ceildiv(S, 32), T.ceildiv(D // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::short_conv4_fwd", X.data, WT.data, Out.data, B, S, D)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_short_conv4_bwd_k(B: int, S: int, D: int):
    @T.prim_func
    def main(DY: T.Tensor((B, S, D), "bfloat16"), X: T.Tensor((B, S, D), "bfloat16"), WT: T.Tensor((4, D), "float32"), DX: T.Tensor((B, S, D), "bfloat16"), DWT: T.Tensor((4, D), "float32")):
        with T.Kernel(B * T.ceildiv(S, 32), T.ceildiv(D // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::short_conv4_bwd", DY.data, X.data, WT.data, DX.data, DWT.data, B, S, D)

    return main


@torch.library.custom_op("archlab::short_conv4", mutates_args=())
def _tl_short_conv4_op(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    b, s, d = x.shape
    if not x.is_cuda or x.dtype != torch.bfloat16 or (d % 8 != 0) or s == 0:
        xf = x.float()
        w = wt.float().t()[:, None, :]
        conv = F.conv1d(xf.transpose(1, 2), w, padding=3, groups=d)[..., :s].transpose(1, 2)
        return ((conv + xf) / math.sqrt(5)).to(x.dtype)
    return _tl_short_conv4_fwd_k(int(b), int(s), int(d))(x.contiguous(), wt.float().contiguous())


@_tl_short_conv4_op.register_fake
def _tl_short_conv4_fake(x, wt):
    return torch.empty_like(x)


@torch.library.custom_op("archlab::short_conv4_bwd", mutates_args=())
def _tl_short_conv4_bwd_op(dy: torch.Tensor, x: torch.Tensor, wt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, d = x.shape
    if not x.is_cuda or x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or (d % 8 != 0) or s == 0:
        if s == 0:
            return torch.zeros_like(x), torch.zeros_like(wt)
        dys, xp = dy.float() / math.sqrt(5), F.pad(x.float(), (0, 0, 3, 0))
        dwt = torch.stack([(dys * xp[:, k : k + s]).sum((0, 1)) for k in range(4)], dim=0)
        dyp = F.pad(dys, (0, 0, 0, 3))
        dx = dys + sum(dyp[:, 3 - k : 3 - k + s] * wt[k].float() for k in range(4))
        return dx.to(x.dtype), dwt.to(wt.dtype)
    dx = torch.empty_like(x)
    dwt = torch.zeros_like(wt, dtype=torch.float32)
    _tl_short_conv4_bwd_k(int(b), int(s), int(d))(dy.contiguous(), x.contiguous(), wt.float().contiguous(), dx, dwt)
    return dx, dwt.to(wt.dtype)


@_tl_short_conv4_bwd_op.register_fake
def _tl_short_conv4_bwd_fake(dy, x, wt):
    return torch.empty_like(x), torch.empty_like(wt)


def _tl_short_conv4_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _tl_short_conv4_bwd(ctx, dy):
    x, wt = ctx.saved_tensors
    return _tl_short_conv4_bwd_op(dy, x, wt)


_tl_short_conv4_op.register_autograd(_tl_short_conv4_bwd, setup_context=_tl_short_conv4_setup)


class _ShortConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, wt: torch.Tensor):
        b, s, d = x.shape
        ctx.save_for_backward(x, wt)
        wt_f = wt if wt.dtype == torch.float32 else wt.float()
        return _tl_short_conv4_fwd_k(int(b), int(s), int(d))(_contig(x), _contig(wt_f))

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, wt = ctx.saved_tensors
        b, s, d = x.shape
        dx = torch.empty_like(x)
        dwt = torch.zeros_like(wt, dtype=torch.float32)
        wt_f = wt if wt.dtype == torch.float32 else wt.float()
        _tl_short_conv4_bwd_k(int(b), int(s), int(d))(_contig(dy), _contig(x), _contig(wt_f), dx, dwt)
        return dx, (dwt if wt.dtype == torch.float32 else dwt.to(wt.dtype))


def tl_short_conv4(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    """Causal depthwise short-conv4 `(conv4(x, wt) + x) / sqrt(5)`."""
    if (not torch.compiler.is_compiling()) and x.is_cuda and x.dtype == torch.bfloat16 and (x.shape[-1] % 8 == 0) and x.shape[1] > 0:
        return _ShortConv4Fn.apply(x, wt)
    return _tl_short_conv4_op(x, wt)


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_dyn_short_conv4_fwd_k(B: int, S: int, H: int):
    @T.prim_func
    def main(X: T.Tensor((B, S, H, 128), "bfloat16"), WD: T.Tensor((B, S, H, 4), "float32"), WS: T.Tensor((4, H * 128), "float32"), Out: T.Tensor((B, S, H, 128), "bfloat16")):
        with T.Kernel(T.ceildiv(B * T.ceildiv(S, 32) * H, 8), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::dyn_short_conv4_fwd", X.data, WD.data, WS.data, Out.data, B, S, H)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_dyn_short_conv4_bwd_k(B: int, S: int, H: int):
    @T.prim_func
    def main(DY: T.Tensor((B, S, H, 128), "bfloat16"), X: T.Tensor((B, S, H, 128), "bfloat16"), WD: T.Tensor((B, S, H, 4), "float32"), WS: T.Tensor((4, H * 128), "float32"), DX: T.Tensor((B, S, H, 128), "bfloat16"), DWD: T.Tensor((B, S, H, 4), "float32"), DWS: T.Tensor((4, H * 128), "float32")):
        with T.Kernel(T.ceildiv(B * T.ceildiv(S, 32) * H, 8), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::dyn_short_conv4_bwd", DY.data, X.data, WD.data, WS.data, DX.data, DWD.data, DWS.data, B, S, H)

    return main


@torch.library.custom_op("archlab::dyn_short_conv4", mutates_args=())
def _tl_dyn_short_conv4_op(x: torch.Tensor, wd: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    b, s, c = x.shape
    h = int(wd.shape[2])
    if not x.is_cuda or x.dtype != torch.bfloat16 or (c != h * 128) or s == 0:
        xf = x.float()
        d_hd = c // h
        ctx_x = F.pad(xf.transpose(1, 2), (3, 0)).unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(b, s, h, d_hd, 4)
        w_tot = ws.float().t().view(h, d_hd, 4) + wd.float().unsqueeze(-2)
        return (((ctx_x * w_tot).sum(-1).reshape(b, s, c) + xf) / 3.0).to(x.dtype)
    xc = x.contiguous().view(b, s, h, 128)
    return _tl_dyn_short_conv4_fwd_k(int(b), int(s), h)(xc, wd.float().contiguous(), ws.float().contiguous()).reshape(b, s, c)


@_tl_dyn_short_conv4_op.register_fake
def _tl_dyn_short_conv4_fake(x, wd, ws):
    return torch.empty_like(x)


@torch.library.custom_op("archlab::dyn_short_conv4_bwd", mutates_args=())
def _tl_dyn_short_conv4_bwd_op(dy: torch.Tensor, x: torch.Tensor, wd: torch.Tensor, ws: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, c = x.shape
    h = int(wd.shape[2])
    if not x.is_cuda or x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or (c != h * 128) or s == 0:
        if s == 0:
            return torch.zeros_like(x), torch.zeros_like(wd), torch.zeros_like(ws)
        d_hd = c // h
        dys, xp = (dy.float() / 3.0).view(b, s, h, d_hd), F.pad(x.float().view(b, s, h, d_hd), (0, 0, 0, 0, 3, 0))
        ctx_x = torch.stack([xp[:, 3 - lag : 3 - lag + s] for lag in range(4)], dim=-1)
        gw = dys.unsqueeze(-1) * ctx_x
        dwd, dws = gw.sum(-2), gw.sum((0, 1)).reshape(c, 4).t().contiguous()
        w_tot = ws.float().t().view(1, 1, h, d_hd, 4) + wd.float().unsqueeze(-2)
        dyp = F.pad(dys.unsqueeze(-1) * w_tot, (0, 0, 0, 0, 0, 0, 0, 3))
        dx = dys + sum(dyp[:, lag : lag + s, :, :, lag] for lag in range(4))
        return dx.reshape(b, s, c).to(x.dtype), dwd.to(wd.dtype), dws.to(ws.dtype)
    dx = torch.empty((b, s, h, 128), device=x.device, dtype=torch.bfloat16)
    dwd = torch.empty_like(wd, dtype=torch.float32)
    dws = torch.zeros_like(ws, dtype=torch.float32)
    _tl_dyn_short_conv4_bwd_k(int(b), int(s), h)(dy.contiguous().view(b, s, h, 128), x.contiguous().view(b, s, h, 128), wd.float().contiguous(), ws.float().contiguous(), dx, dwd, dws)
    return dx.reshape(b, s, c), dwd.to(wd.dtype), dws.to(ws.dtype)


@_tl_dyn_short_conv4_bwd_op.register_fake
def _tl_dyn_short_conv4_bwd_fake(dy, x, wd, ws):
    return torch.empty_like(x), torch.empty_like(wd), torch.empty_like(ws)


def _tl_dyn_short_conv4_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])


def _tl_dyn_short_conv4_bwd(ctx, dy):
    x, wd, ws = ctx.saved_tensors
    return _tl_dyn_short_conv4_bwd_op(dy, x, wd, ws)


_tl_dyn_short_conv4_op.register_autograd(_tl_dyn_short_conv4_bwd, setup_context=_tl_dyn_short_conv4_setup)


class _DynShortConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, wd: torch.Tensor, ws: torch.Tensor):
        b, s, c = x.shape
        h = int(wd.shape[2])
        ctx.save_for_backward(x, wd, ws)
        wd_f = wd if wd.dtype == torch.float32 else wd.float()
        ws_f = ws if ws.dtype == torch.float32 else ws.float()
        return _tl_dyn_short_conv4_fwd_k(int(b), int(s), h)(
            _contig(x).view(b, s, h, 128), _contig(wd_f), _contig(ws_f)
        ).reshape(b, s, c)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, wd, ws = ctx.saved_tensors
        b, s, c = x.shape
        h = int(wd.shape[2])
        dx = torch.empty((b, s, h, 128), device=x.device, dtype=torch.bfloat16)
        dwd = torch.empty_like(wd, dtype=torch.float32)
        dws = torch.zeros_like(ws, dtype=torch.float32)
        wd_f = wd if wd.dtype == torch.float32 else wd.float()
        ws_f = ws if ws.dtype == torch.float32 else ws.float()
        _tl_dyn_short_conv4_bwd_k(int(b), int(s), h)(
            _contig(dy).view(b, s, h, 128), _contig(x).view(b, s, h, 128), _contig(wd_f), _contig(ws_f), dx, dwd, dws
        )
        return dx.reshape(b, s, c), (dwd if wd.dtype == torch.float32 else dwd.to(wd.dtype)), (dws if ws.dtype == torch.float32 else dws.to(ws.dtype))


def tl_dyn_short_conv4(x: torch.Tensor, wd: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """Data-dependent + static causal depthwise short-conv4."""
    if (not torch.compiler.is_compiling()) and x.is_cuda and x.dtype == torch.bfloat16 and (x.shape[-1] == int(wd.shape[2]) * 128) and x.shape[1] > 0:
        return _DynShortConv4Fn.apply(x, wd, ws)
    return _tl_dyn_short_conv4_op(x, wd, ws)


@tilelang.jit(out_idx=[4, 5], pass_configs=_FAST_MATH)
def _tl_ink2_delta_dsink_k(B: int, N: int, HQ: int, D: int = 128):
    @T.prim_func
    def main(OUT: T.Tensor([B, N, HQ, D], T.bfloat16), DO: T.Tensor([B, N, HQ, D], T.bfloat16), SINKS: T.Tensor([B, N, HQ], T.float32), LSE: T.Tensor([B, N, HQ], T.float32), Delta: T.Tensor([B, HQ, N], T.float32), DSinks: T.Tensor([B, N, HQ], T.float32)):
        with T.Kernel(T.ceildiv(B * N * HQ * 32, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::delta_and_dsink_row", OUT.data, DO.data, SINKS.data, LSE.data, Delta.data, DSinks.data, B, N, HQ, D)

    return main


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_ink2_l2_clip_fwd_k(H: int, D: int, threshold: float, has_scale: int, x_bf16: int, s_bf16: int):
    n_vecs = T.dynamic("N_vecs")
    x_t, s_t = ("bfloat16" if x_bf16 else "float32"), ("bfloat16" if s_bf16 else "float32")
    hs_b, xb_b, sb_b = ("true" if has_scale else "false"), ("true" if x_bf16 else "false"), ("true" if s_bf16 else "false")
    vecs_per_blk = 256 // (32 if D == 128 else 4)

    @T.prim_func
    def main(X: T.Tensor([n_vecs, D], x_t), S: T.Tensor([H, D], s_t), Y: T.Tensor([n_vecs, D], x_t)):
        with T.Kernel(T.ceildiv(n_vecs, vecs_per_blk), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_l2_clip_fwd_vec<{hs_b}, {xb_b}, {sb_b}, {D}>", X.data, S.data, Y.data, n_vecs, H, threshold)

    return main


@tilelang.jit(out_idx=[3, 4], pass_configs=_FAST_MATH)
def _tl_ink2_l2_clip_bwd_k(H: int, D: int, threshold: float, grid_m: int, has_scale: int, x_bf16: int, s_bf16: int):
    m = T.dynamic("M")
    x_t, s_t = ("bfloat16" if x_bf16 else "float32"), ("bfloat16" if s_bf16 else "float32")
    hs_b, xb_b, sb_b = ("true" if has_scale else "false"), ("true" if x_bf16 else "false"), ("true" if s_bf16 else "false")
    gx, gy = (H if has_scale else grid_m), (grid_m if has_scale else 1)

    @T.prim_func
    def main(DY: T.Tensor([m, H, D], x_t), X: T.Tensor([m, H, D], x_t), S: T.Tensor([H, D], s_t), DX: T.Tensor([m, H, D], x_t), DS_part: T.Tensor([grid_m, H, D], T.float32)):
        with T.Kernel(gx, gy, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_l2_clip_bwd_kernel<{hs_b}, {xb_b}, {sb_b}, {D}>", DY.data, X.data, S.data, DX.data, DS_part.data, m, H, threshold, grid_m)

    return main


@torch.library.custom_op("archlab::ink2_l2_clip", mutates_args=())
def _tl_l2_clip_op(x: torch.Tensor, threshold: float) -> torch.Tensor:
    d, h = int(x.shape[-1]), int(x.shape[-2])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or d not in (16, 128) or x.numel() == 0:
        xf = x.float()
        alpha = torch.clamp(float(threshold) / (xf.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        return (xf * alpha).to(x.dtype)
    xc = x.contiguous().reshape(x.numel() // d, d)
    dummy_s = _dummy_tensor(x.device, torch.float32, (h, d))
    return _tl_ink2_l2_clip_fwd_k(h, d, float(threshold), 0, int(x.dtype == torch.bfloat16), 0)(xc, dummy_s).reshape(*x.shape)


@_tl_l2_clip_op.register_fake
def _tl_l2_clip_fake(x, threshold):
    return torch.empty_like(x)


def _tl_l2_clip_setup(ctx, inputs, output):
    ctx.threshold = float(inputs[1])
    ctx.save_for_backward(inputs[0])


def _tl_l2_clip_bwd(ctx, dy):
    (x,) = ctx.saved_tensors
    d, h = int(x.shape[-1]), int(x.shape[-2])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or d not in (16, 128) or x.numel() == 0:
        with torch.enable_grad():
            xr = x.detach().float().requires_grad_(True)
            yr = xr * torch.clamp(ctx.threshold / (xr.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            (dx,) = torch.autograd.grad(yr, xr, dy.float())
        return dx.to(x.dtype), None
    m = x.numel() // (h * d)
    xc, dyc = x.contiguous().reshape(m, h, d), dy.contiguous().to(x.dtype).reshape(m, h, d)
    dummy_s = _dummy_tensor(x.device, torch.float32, (h, d))
    grid_m = min(max(1, (m * h + 7) // 8), 2048)
    dx, _ = _tl_ink2_l2_clip_bwd_k(h, d, ctx.threshold, grid_m, 0, int(x.dtype == torch.bfloat16), 0)(dyc, xc, dummy_s)
    return dx.reshape(*x.shape), None


_tl_l2_clip_op.register_autograd(_tl_l2_clip_bwd, setup_context=_tl_l2_clip_setup)


class _L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float):
        d, h = int(x.shape[-1]), int(x.shape[-2])
        ctx.threshold = float(threshold)
        ctx.save_for_backward(x)
        xc = _contig(x).reshape(x.numel() // d, d)
        dummy_s = _dummy_tensor(x.device, torch.float32, (h, d))
        return _tl_ink2_l2_clip_fwd_k(h, d, float(threshold), 0, int(x.dtype == torch.bfloat16), 0)(xc, dummy_s).reshape(*x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        d, h = int(x.shape[-1]), int(x.shape[-2])
        m = x.numel() // (h * d)
        xc = _contig(x).reshape(m, h, d)
        dyc = _contig(dy if dy.dtype == x.dtype else dy.to(x.dtype)).reshape(m, h, d)
        dummy_s = _dummy_tensor(x.device, torch.float32, (h, d))
        grid_m = min(max(1, (m * h + 7) // 8), 2048)
        dx, _ = _tl_ink2_l2_clip_bwd_k(h, d, ctx.threshold, grid_m, 0, int(x.dtype == torch.bfloat16), 0)(dyc, xc, dummy_s)
        return dx.reshape(*x.shape), None


def tl_l2_clip(x: torch.Tensor, threshold: float = 8.0) -> torch.Tensor:
    """Head-wise smooth/hard L2 norm clip along the last dimension (`D` in `{16, 128}`)."""
    if (not torch.compiler.is_compiling()) and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and int(x.shape[-1]) in (16, 128) and x.numel() > 0:
        return _L2ClipFn.apply(x, float(threshold))
    return _tl_l2_clip_op(x, float(threshold))


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_ink2_l2_norm_fwd_k(D: int, eps: float, x_bf16: int):
    n_vecs = T.dynamic("N_vecs")
    x_t = "bfloat16" if x_bf16 else "float32"
    xb_b = "true" if x_bf16 else "false"
    vecs_per_blk = 256 // (D // 4)

    @T.prim_func
    def main(X: T.Tensor([n_vecs, D], x_t), Y: T.Tensor([n_vecs, D], x_t)):
        with T.Kernel(T.ceildiv(n_vecs, vecs_per_blk), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_l2_norm_fwd_vec<{xb_b}, {D}>", X.data, Y.data, n_vecs, eps)

    return main


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_ink2_l2_norm_bwd_k(D: int, eps: float, x_bf16: int):
    n_vecs = T.dynamic("N_vecs")
    x_t = "bfloat16" if x_bf16 else "float32"
    xb_b = "true" if x_bf16 else "false"
    vecs_per_blk = 256 // (D // 4)

    @T.prim_func
    def main(DY: T.Tensor([n_vecs, D], x_t), X: T.Tensor([n_vecs, D], x_t), DX: T.Tensor([n_vecs, D], x_t)):
        with T.Kernel(T.ceildiv(n_vecs, vecs_per_blk), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_l2_norm_bwd_vec<{xb_b}, {D}>", DY.data, X.data, DX.data, n_vecs, eps)

    return main


@torch.library.custom_op("archlab::ink2_l2_normalize", mutates_args=())
def _tl_l2_normalize_op(x: torch.Tensor, eps: float) -> torch.Tensor:
    d = int(x.shape[-1])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or d not in (64, 128) or x.numel() == 0:
        return F.normalize(x.float(), dim=-1, eps=float(eps)).to(x.dtype).contiguous()
    xc = _contig(x).reshape(x.numel() // d, d)
    return _tl_ink2_l2_norm_fwd_k(d, float(eps), int(x.dtype == torch.bfloat16))(xc).reshape(*x.shape)


@_tl_l2_normalize_op.register_fake
def _tl_l2_normalize_fake(x, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _tl_l2_normalize_setup(ctx, inputs, output):
    ctx.eps = float(inputs[1])
    ctx.save_for_backward(inputs[0])


def _tl_l2_normalize_bwd(ctx, dy):
    (x,) = ctx.saved_tensors
    d = int(x.shape[-1])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or d not in (64, 128) or x.numel() == 0:
        with torch.enable_grad():
            xr = x.detach().float().requires_grad_(True)
            yr = F.normalize(xr, dim=-1, eps=ctx.eps)
            (dx,) = torch.autograd.grad(yr, xr, dy.float())
        return dx.to(x.dtype), None
    n_vecs = x.numel() // d
    xc = _contig(x).reshape(n_vecs, d)
    dyc = _contig(dy if dy.dtype == x.dtype else dy.to(x.dtype)).reshape(n_vecs, d)
    dx = _tl_ink2_l2_norm_bwd_k(d, ctx.eps, int(x.dtype == torch.bfloat16))(dyc, xc)
    return dx.reshape(*x.shape), None


_tl_l2_normalize_op.register_autograd(_tl_l2_normalize_bwd, setup_context=_tl_l2_normalize_setup)


class _L2NormalizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        d = int(x.shape[-1])
        ctx.eps = float(eps)
        ctx.save_for_backward(x)
        xc = _contig(x).reshape(x.numel() // d, d)
        return _tl_ink2_l2_norm_fwd_k(d, float(eps), int(x.dtype == torch.bfloat16))(xc).reshape(*x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        d = int(x.shape[-1])
        n_vecs = x.numel() // d
        xc = _contig(x).reshape(n_vecs, d)
        dyc = _contig(dy if dy.dtype == x.dtype else dy.to(x.dtype)).reshape(n_vecs, d)
        dx = _tl_ink2_l2_norm_bwd_k(d, ctx.eps, int(x.dtype == torch.bfloat16))(dyc, xc)
        return dx.reshape(*x.shape), None


def tl_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Head-wise FP32-accumulated L2 normalization along the last dimension (`D` in `{64, 128}`)."""
    if (not torch.compiler.is_compiling()) and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and int(x.shape[-1]) in (64, 128) and x.numel() > 0:
        return _L2NormalizeFn.apply(x, float(eps))
    return _tl_l2_normalize_op(x, float(eps))


@torch.library.custom_op("archlab::ink2_scaled_l2_clip", mutates_args=())
def _tl_scaled_l2_clip_op(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    d, h = int(x.shape[-1]), int(x.shape[-2])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or scale.dtype not in (torch.bfloat16, torch.float32) or d not in (16, 128) or x.numel() == 0:
        zf = x.float() * scale.float()
        alpha = torch.clamp(float(threshold) / (zf.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        return (zf * alpha).to(x.dtype)
    xc, sc = x.contiguous().reshape(x.numel() // d, d), scale.contiguous().reshape(h, d)
    return _tl_ink2_l2_clip_fwd_k(h, d, float(threshold), 1, int(x.dtype == torch.bfloat16), int(sc.dtype == torch.bfloat16))(xc, sc).reshape(*x.shape)


@_tl_scaled_l2_clip_op.register_fake
def _tl_scaled_l2_clip_fake(x, scale, threshold):
    return torch.empty_like(x)


def _tl_scaled_l2_clip_setup(ctx, inputs, output):
    ctx.threshold = float(inputs[2])
    ctx.save_for_backward(inputs[0], inputs[1])


def _tl_scaled_l2_clip_bwd(ctx, dy):
    x, scale = ctx.saved_tensors
    d, h = int(x.shape[-1]), int(x.shape[-2])
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or scale.dtype not in (torch.bfloat16, torch.float32) or d not in (16, 128) or x.numel() == 0:
        with torch.enable_grad():
            xr, sr = x.detach().float().requires_grad_(True), scale.detach().float().requires_grad_(True)
            zf = xr * sr
            yr = zf * torch.clamp(ctx.threshold / (zf.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            dx, ds = torch.autograd.grad(yr, (xr, sr), dy.float())
        return dx.to(x.dtype), ds.to(scale.dtype), None
    m = x.numel() // (h * d)
    xc, sc, dyc = x.contiguous().reshape(m, h, d), scale.contiguous().reshape(h, d), dy.contiguous().to(x.dtype).reshape(m, h, d)
    grid_m = min(max(1, (m + 31) // 32), max(32, 1024 // max(1, h)))
    dx, ds_part = _tl_ink2_l2_clip_bwd_k(h, d, ctx.threshold, grid_m, 1, int(x.dtype == torch.bfloat16), int(sc.dtype == torch.bfloat16))(dyc, xc, sc)
    return dx.reshape(*x.shape), ds_part.sum(0).to(scale.dtype).reshape(*scale.shape), None


_tl_scaled_l2_clip_op.register_autograd(_tl_scaled_l2_clip_bwd, setup_context=_tl_scaled_l2_clip_setup)


class _ScaledL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, threshold: float):
        d, h = int(x.shape[-1]), int(x.shape[-2])
        ctx.threshold = float(threshold)
        ctx.save_for_backward(x, scale)
        xc, sc = _contig(x).reshape(x.numel() // d, d), _contig(scale).reshape(h, d)
        return _tl_ink2_l2_clip_fwd_k(h, d, float(threshold), 1, int(x.dtype == torch.bfloat16), int(sc.dtype == torch.bfloat16))(xc, sc).reshape(*x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, scale = ctx.saved_tensors
        d, h = int(x.shape[-1]), int(x.shape[-2])
        m = x.numel() // (h * d)
        xc = _contig(x).reshape(m, h, d)
        sc = _contig(scale).reshape(h, d)
        dyc = _contig(dy if dy.dtype == x.dtype else dy.to(x.dtype)).reshape(m, h, d)
        grid_m = min(max(1, (m + 31) // 32), max(32, 1024 // max(1, h)))
        dx, ds_part = _tl_ink2_l2_clip_bwd_k(h, d, ctx.threshold, grid_m, 1, int(x.dtype == torch.bfloat16), int(sc.dtype == torch.bfloat16))(dyc, xc, sc)
        return dx.reshape(*x.shape), ds_part.sum(0).to(scale.dtype).reshape(*scale.shape), None


def tl_scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float = 8.0) -> torch.Tensor:
    """Scaled head-wise L2 norm clip (`z = x * scale; clip(z, threshold)`)."""
    if (not torch.compiler.is_compiling()) and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and scale.dtype in (torch.bfloat16, torch.float32) and int(x.shape[-1]) in (16, 128) and x.numel() > 0:
        return _ScaledL2ClipFn.apply(x, scale, float(threshold))
    return _tl_scaled_l2_clip_op(x, scale, float(threshold))


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_ink2_block_attn_res_fwd_k(H: int, Q: int, blk_bf16: int, part_bf16: int, q_bf16: int, out_bf16: int = 0):
    m, k_blk = T.dynamic("M"), T.dynamic("K_blk")
    blk_t, part_t, q_t = ("bfloat16" if blk_bf16 else "float32"), ("bfloat16" if part_bf16 else "float32"), ("bfloat16" if q_bf16 else "float32")
    out_t = "bfloat16" if out_bf16 else "float32"
    bb, pb, qb, ob = ("true" if blk_bf16 else "false"), ("true" if part_bf16 else "false"), ("true" if q_bf16 else "false"), ("true" if out_bf16 else "false")

    @T.prim_func
    def main(Blk: T.Tensor([m, k_blk, H], blk_t), Part: T.Tensor([m, H], part_t), Qmat: T.Tensor([Q, H], q_t), Out: T.Tensor([Q, m, H], out_t), eps: T.float32):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_block_attn_res_fwd_row<{bb}, {pb}, {qb}, {Q}, {ob}>", Blk.data, Part.data, Qmat.data, Out.data, m, k_blk, H, eps)

    return main


@tilelang.jit(out_idx=[4, 5, 6], pass_configs=_FAST_MATH)
def _tl_ink2_block_attn_res_bwd_k(H: int, Q: int, grid_n: int, blk_bf16: int, part_bf16: int, q_bf16: int, out_bf16: int = 0):
    m, k_blk = T.dynamic("M"), T.dynamic("K_blk")
    blk_t, part_t, q_t = ("bfloat16" if blk_bf16 else "float32"), ("bfloat16" if part_bf16 else "float32"), ("bfloat16" if q_bf16 else "float32")
    out_t = "bfloat16" if out_bf16 else "float32"
    bb, pb, qb, ob = ("true" if blk_bf16 else "false"), ("true" if part_bf16 else "false"), ("true" if q_bf16 else "false"), ("true" if out_bf16 else "false")

    @T.prim_func
    def main(DOut: T.Tensor([Q, m, H], out_t), Blk: T.Tensor([m, k_blk, H], blk_t), Part: T.Tensor([m, H], part_t), Qmat: T.Tensor([Q, H], q_t), DBlk: T.Tensor([m, k_blk, H], blk_t), DPart: T.Tensor([m, H], part_t), DQ_part: T.Tensor([grid_n, Q, H], T.float32), eps: T.float32):
        with T.Kernel(grid_n, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            smem_dq = T.alloc_shared([Q, H], "float32")
            T.call_extern("void", f"archlab_ink2::ink2_block_attn_res_bwd_persistent<{bb}, {pb}, {qb}, {Q}, {ob}>", DOut.data, Blk.data, Part.data, Qmat.data, DBlk.data, DPart.data, DQ_part.data, smem_dq.data, m, k_blk, H, eps, grid_n)

    return main


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_ink2_block_attn_res_fwd_fast_k(H: int, Q: int, R_FIX: int, blk_bf16: int, part_bf16: int, q_bf16: int, out_bf16: int = 0):
    m, k_blk = T.dynamic("M"), T.dynamic("K_blk")
    blk_t, part_t, q_t = ("bfloat16" if blk_bf16 else "float32"), ("bfloat16" if part_bf16 else "float32"), ("bfloat16" if q_bf16 else "float32")
    out_t = "bfloat16" if out_bf16 else "float32"
    bb, pb, qb, ob = ("true" if blk_bf16 else "false"), ("true" if part_bf16 else "false"), ("true" if q_bf16 else "false"), ("true" if out_bf16 else "false")
    iters = (H + 1023) // 1024

    @T.prim_func
    def main(Blk: T.Tensor([m, k_blk, H], blk_t), Part: T.Tensor([m, H], part_t), Qmat: T.Tensor([Q, H], q_t), Out: T.Tensor([Q, m, H], out_t), eps: T.float32):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_block_attn_res_fwd_fast<{bb}, {pb}, {qb}, {Q}, {ob}, {R_FIX}, {iters}>", Blk.data, Part.data, Qmat.data, Out.data, m, H, eps)

    return main


@tilelang.jit(out_idx=[4, 5, 6], pass_configs=_FAST_MATH)
def _tl_ink2_block_attn_res_bwd_fast_k(H: int, Q: int, R_FIX: int, grid_n: int, blk_bf16: int, part_bf16: int, q_bf16: int, out_bf16: int = 0):
    m, k_blk = T.dynamic("M"), T.dynamic("K_blk")
    blk_t, part_t, q_t = ("bfloat16" if blk_bf16 else "float32"), ("bfloat16" if part_bf16 else "float32"), ("bfloat16" if q_bf16 else "float32")
    out_t = "bfloat16" if out_bf16 else "float32"
    bb, pb, qb, ob = ("true" if blk_bf16 else "false"), ("true" if part_bf16 else "false"), ("true" if q_bf16 else "false"), ("true" if out_bf16 else "false")
    iters = (H + 1023) // 1024

    @T.prim_func
    def main(DOut: T.Tensor([Q, m, H], out_t), Blk: T.Tensor([m, k_blk, H], blk_t), Part: T.Tensor([m, H], part_t), Qmat: T.Tensor([Q, H], q_t), DBlk: T.Tensor([m, k_blk, H], blk_t), DPart: T.Tensor([m, H], part_t), DQ_part: T.Tensor([grid_n, Q, H], T.float32), eps: T.float32):
        with T.Kernel(grid_n, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::ink2_block_attn_res_bwd_fast<{bb}, {pb}, {qb}, {Q}, {ob}, {R_FIX}, {iters}>", DOut.data, Blk.data, Part.data, Qmat.data, DBlk.data, DPart.data, DQ_part.data, m, H, eps, grid_n)

    return main


def _can_use_bar_fast(h_dim: int, k_blk: int) -> bool:
    return k_blk <= 7 and (h_dim % 4 == 0) and h_dim <= 3072


def _block_attn_res_ref(block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    stacked = torch.cat([block_states.float(), partial_block_states.float().unsqueeze(-2)], dim=-2)
    keys = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    qm = query.float().unsqueeze(0) if query.ndim == 1 else query.float()
    scores = torch.einsum("qd,...kd->q...k", qm, keys) / math.sqrt(keys.shape[-1])
    weights = F.softmax(scores, dim=-1)
    return torch.einsum("q...k,...kd->q...d", weights, keys)


@torch.library.custom_op("archlab::tl_block_attn_res_multi", mutates_args=())
def _tl_block_attn_res_op(block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
    if (not partial_block_states.is_cuda) or k_blk + 1 > 24 or partial_block_states.numel() == 0 or block_states.dtype not in (torch.bfloat16, torch.float32) or partial_block_states.dtype not in (torch.bfloat16, torch.float32) or query.dtype not in (torch.bfloat16, torch.float32):
        return _block_attn_res_ref(block_states, partial_block_states, query, eps)
    m = partial_block_states.numel() // h_dim
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    blk, part, qm = block_states.contiguous().reshape(m, k_blk, h_dim), partial_block_states.contiguous().reshape(m, h_dim), query.contiguous().reshape(q_cnt, h_dim)
    b_bf, p_bf, q_bf = int(blk.dtype == torch.bfloat16), int(part.dtype == torch.bfloat16), int(qm.dtype == torch.bfloat16)
    if _can_use_bar_fast(h_dim, k_blk):
        out = _tl_ink2_block_attn_res_fwd_fast_k(h_dim, q_cnt, k_blk + 1, b_bf, p_bf, q_bf)(blk, part, qm, float(eps))
    else:
        out = _tl_ink2_block_attn_res_fwd_k(h_dim, q_cnt, b_bf, p_bf, q_bf)(blk, part, qm, float(eps))
    return out.reshape(q_cnt, *partial_block_states.shape)


@_tl_block_attn_res_op.register_fake
def _tl_block_attn_res_fake(block_states, partial_block_states, query, eps):
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    return torch.empty((q_cnt, *partial_block_states.shape), device=partial_block_states.device, dtype=torch.float32)


def _tl_block_attn_res_setup(ctx, inputs, output):
    ctx.eps = float(inputs[3])
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])


def _tl_block_attn_res_bwd(ctx, dout):
    block_states, partial_block_states, query = ctx.saved_tensors
    h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
    if (not partial_block_states.is_cuda) or k_blk + 1 > 24 or partial_block_states.numel() == 0 or block_states.dtype not in (torch.bfloat16, torch.float32) or partial_block_states.dtype not in (torch.bfloat16, torch.float32) or query.dtype not in (torch.bfloat16, torch.float32):
        with torch.enable_grad():
            br, pr, qr = block_states.detach().float().requires_grad_(True), partial_block_states.detach().float().requires_grad_(True), query.detach().float().requires_grad_(True)
            db, dp, dq = torch.autograd.grad(_block_attn_res_ref(br, pr, qr, ctx.eps), (br, pr, qr), dout.float())
        return db.to(block_states.dtype), dp.to(partial_block_states.dtype), dq.to(query.dtype), None
    m = partial_block_states.numel() // h_dim
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    blk, part, qm = block_states.contiguous().reshape(m, k_blk, h_dim), partial_block_states.contiguous().reshape(m, h_dim), query.contiguous().reshape(q_cnt, h_dim)
    doutc = dout.contiguous().to(torch.float32).reshape(q_cnt, m, h_dim)
    b_bf, p_bf, q_bf = int(blk.dtype == torch.bfloat16), int(part.dtype == torch.bfloat16), int(qm.dtype == torch.bfloat16)
    if _can_use_bar_fast(h_dim, k_blk):
        grid_n = min(m, 512)
        dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_fast_k(h_dim, q_cnt, k_blk + 1, grid_n, b_bf, p_bf, q_bf)(doutc, blk, part, qm, float(ctx.eps))
    else:
        grid_n = min(m, 2048)
        dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_k(h_dim, q_cnt, grid_n, b_bf, p_bf, q_bf)(doutc, blk, part, qm, float(ctx.eps))
    return dblk.reshape(*block_states.shape), dpart.reshape(*partial_block_states.shape), dq_part.sum(0).to(query.dtype).reshape(*query.shape), None


_tl_block_attn_res_op.register_autograd(_tl_block_attn_res_bwd, setup_context=_tl_block_attn_res_setup)


@torch.library.custom_op("archlab::tl_block_attn_res_multi_bf16", mutates_args=())
def _tl_block_attn_res_bf16_op(block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
    if (not partial_block_states.is_cuda) or k_blk + 1 > 24 or partial_block_states.numel() == 0 or block_states.dtype not in (torch.bfloat16, torch.float32) or partial_block_states.dtype not in (torch.bfloat16, torch.float32) or query.dtype not in (torch.bfloat16, torch.float32):
        return _block_attn_res_ref(block_states, partial_block_states, query, eps).to(torch.bfloat16)
    m = partial_block_states.numel() // h_dim
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    blk, part, qm = block_states.contiguous().reshape(m, k_blk, h_dim), partial_block_states.contiguous().reshape(m, h_dim), query.contiguous().reshape(q_cnt, h_dim)
    b_bf, p_bf, q_bf = int(blk.dtype == torch.bfloat16), int(part.dtype == torch.bfloat16), int(qm.dtype == torch.bfloat16)
    if _can_use_bar_fast(h_dim, k_blk):
        out = _tl_ink2_block_attn_res_fwd_fast_k(h_dim, q_cnt, k_blk + 1, b_bf, p_bf, q_bf, out_bf16=1)(blk, part, qm, float(eps))
    else:
        out = _tl_ink2_block_attn_res_fwd_k(h_dim, q_cnt, b_bf, p_bf, q_bf, out_bf16=1)(blk, part, qm, float(eps))
    return out.reshape(q_cnt, *partial_block_states.shape)


@_tl_block_attn_res_bf16_op.register_fake
def _tl_block_attn_res_bf16_fake(block_states, partial_block_states, query, eps):
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    return torch.empty((q_cnt, *partial_block_states.shape), device=partial_block_states.device, dtype=torch.bfloat16)


def _tl_block_attn_res_bf16_bwd(ctx, dout):
    block_states, partial_block_states, query = ctx.saved_tensors
    h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
    if (not partial_block_states.is_cuda) or k_blk + 1 > 24 or partial_block_states.numel() == 0 or block_states.dtype not in (torch.bfloat16, torch.float32) or partial_block_states.dtype not in (torch.bfloat16, torch.float32) or query.dtype not in (torch.bfloat16, torch.float32):
        with torch.enable_grad():
            br, pr, qr = block_states.detach().float().requires_grad_(True), partial_block_states.detach().float().requires_grad_(True), query.detach().float().requires_grad_(True)
            db, dp, dq = torch.autograd.grad(_block_attn_res_ref(br, pr, qr, ctx.eps), (br, pr, qr), dout.float())
        return db.to(block_states.dtype), dp.to(partial_block_states.dtype), dq.to(query.dtype), None
    m = partial_block_states.numel() // h_dim
    q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
    blk, part, qm = block_states.contiguous().reshape(m, k_blk, h_dim), partial_block_states.contiguous().reshape(m, h_dim), query.contiguous().reshape(q_cnt, h_dim)
    doutc = dout.contiguous().to(torch.bfloat16).reshape(q_cnt, m, h_dim)
    b_bf, p_bf, q_bf = int(blk.dtype == torch.bfloat16), int(part.dtype == torch.bfloat16), int(qm.dtype == torch.bfloat16)
    if _can_use_bar_fast(h_dim, k_blk):
        grid_n = min(m, 512)
        dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_fast_k(h_dim, q_cnt, k_blk + 1, grid_n, b_bf, p_bf, q_bf, out_bf16=1)(doutc, blk, part, qm, float(ctx.eps))
    else:
        grid_n = min(m, 2048)
        dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_k(h_dim, q_cnt, grid_n, b_bf, p_bf, q_bf, out_bf16=1)(doutc, blk, part, qm, float(ctx.eps))
    return dblk.reshape(*block_states.shape), dpart.reshape(*partial_block_states.shape), dq_part.sum(0).to(query.dtype).reshape(*query.shape), None


_tl_block_attn_res_bf16_op.register_autograd(_tl_block_attn_res_bf16_bwd, setup_context=_tl_block_attn_res_setup)


def tl_block_attn_res(block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, *, eps: float = RMS_EPS_BF16) -> torch.Tensor:
    """Single-query (`(*, H)` FP32) or multi-query (`(Q, *, H)` FP32) block attention residual reduction."""
    out = _tl_block_attn_res_op(block_states, partial_block_states, query, float(eps))
    return out.squeeze(0) if query.ndim == 1 else out


class _BlockAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float, out_bf16: int):
        h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
        m = partial_block_states.numel() // h_dim
        q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
        blk, part, qm = _contig(block_states).reshape(m, k_blk, h_dim), _contig(partial_block_states).reshape(m, h_dim), _contig(query).reshape(q_cnt, h_dim)
        b_bf, p_bf, q_bf = int(blk.dtype == torch.bfloat16), int(part.dtype == torch.bfloat16), int(qm.dtype == torch.bfloat16)
        ctx.save_for_backward(block_states, partial_block_states, query)
        ctx.cfg = (float(eps), int(out_bf16), b_bf, p_bf, q_bf)
        if _can_use_bar_fast(h_dim, k_blk):
            out = _tl_ink2_block_attn_res_fwd_fast_k(h_dim, q_cnt, k_blk + 1, b_bf, p_bf, q_bf, out_bf16=int(out_bf16))(blk, part, qm, float(eps))
        else:
            out = _tl_ink2_block_attn_res_fwd_k(h_dim, q_cnt, b_bf, p_bf, q_bf, out_bf16=int(out_bf16))(blk, part, qm, float(eps))
        return out.reshape(q_cnt, *partial_block_states.shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        block_states, partial_block_states, query = ctx.saved_tensors
        eps, out_bf16, b_bf, p_bf, q_bf = ctx.cfg
        h_dim, k_blk = int(partial_block_states.shape[-1]), int(block_states.shape[-2])
        m = partial_block_states.numel() // h_dim
        q_cnt = 1 if query.ndim == 1 else int(query.shape[0])
        blk, part, qm = _contig(block_states).reshape(m, k_blk, h_dim), _contig(partial_block_states).reshape(m, h_dim), _contig(query).reshape(q_cnt, h_dim)
        out_dt = torch.bfloat16 if out_bf16 else torch.float32
        doutc = _contig(dout if dout.dtype == out_dt else dout.to(out_dt)).reshape(q_cnt, m, h_dim)
        if _can_use_bar_fast(h_dim, k_blk):
            grid_n = min(m, 512)
            dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_fast_k(h_dim, q_cnt, k_blk + 1, grid_n, b_bf, p_bf, q_bf, out_bf16=out_bf16)(doutc, blk, part, qm, eps)
        else:
            grid_n = min(m, 2048)
            dblk, dpart, dq_part = _tl_ink2_block_attn_res_bwd_k(h_dim, q_cnt, grid_n, b_bf, p_bf, q_bf, out_bf16=out_bf16)(doutc, blk, part, qm, eps)
        return dblk.reshape(*block_states.shape), dpart.reshape(*partial_block_states.shape), dq_part.sum(0).to(query.dtype).reshape(*query.shape), None, None


class BlockAttentionResidual(nn.Module):
    """Depthwise RMSNorm-softmax block residual aggregation (gated for continual Limite, ungated for Inkling-2)."""

    def __init__(self, hidden_size: int, *, eps: float = RMS_EPS_BF16, gated: bool = True, num_queries: int = 1, out_bf16: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_queries = int(num_queries)
        self.eps = float(eps)
        self.gated = bool(gated)
        self.out_bf16 = bool(out_bf16)
        shape = (self.hidden_size,) if self.num_queries == 1 else (self.num_queries, self.hidden_size)
        self.query = nn.Parameter(torch.zeros(shape, dtype=torch.float32))
        if self.gated:
            self.mix_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        block_states: list[torch.Tensor] | torch.Tensor,
        partial_block_states: torch.Tensor,
    ):
        blocks = torch.stack(block_states, dim=-2) if isinstance(block_states, (list, tuple)) else block_states
        use_bf16 = self.out_bf16 and not self.gated and partial_block_states.dtype == torch.bfloat16
        if (
            (not torch.compiler.is_compiling())
            and partial_block_states.is_cuda
            and blocks.shape[-2] + 1 <= 24
            and partial_block_states.numel() > 0
            and blocks.dtype in (torch.bfloat16, torch.float32)
            and partial_block_states.dtype in (torch.bfloat16, torch.float32)
            and self.query.dtype in (torch.bfloat16, torch.float32)
        ):
            out = _BlockAttnResFn.apply(blocks, partial_block_states, self.query, self.eps, int(use_bf16))
        elif use_bf16:
            out = _tl_block_attn_res_bf16_op(blocks, partial_block_states, self.query, self.eps)
        else:
            out = _tl_block_attn_res_op(blocks, partial_block_states, self.query, self.eps)
        if self.gated:
            gate = torch.tanh(self.mix_gate.float())
            mixed = partial_block_states.float() + gate * out[0]
            return mixed.to(partial_block_states.dtype)
        return out[0] if self.num_queries == 1 else tuple(out.unbind(0))


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_rank64_gate_blend_fwd_k(H: int):
    m = T.dynamic("M")

    @T.prim_func
    def main(X: T.Tensor((m, H), "bfloat16"), Mv: T.Tensor((m, H), "bfloat16"), FG: T.Tensor((m, 2 * H), "bfloat16"), Y: T.Tensor((m, H), "bfloat16")):
        with T.Kernel(m, T.ceildiv(H // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::rank64_gate_blend_fwd_row", X.data, Mv.data, FG.data, Y.data, m, H)

    return main


@tilelang.jit(out_idx=[4, 5, 6], pass_configs=_FAST_MATH)
def _tl_rank64_gate_blend_bwd_k(H: int):
    m = T.dynamic("M")

    @T.prim_func
    def main(DY: T.Tensor((m, H), "bfloat16"), X: T.Tensor((m, H), "bfloat16"), Mv: T.Tensor((m, H), "bfloat16"), FG: T.Tensor((m, 2 * H), "bfloat16"), DX: T.Tensor((m, H), "bfloat16"), DM: T.Tensor((m, H), "bfloat16"), DFG: T.Tensor((m, 2 * H), "bfloat16")):
        with T.Kernel(m, T.ceildiv(H // 8, 256), threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", "archlab_ink2::rank64_gate_blend_bwd_row", DY.data, X.data, Mv.data, FG.data, DX.data, DM.data, DFG.data, m, H)

    return main


@torch.library.custom_op("archlab::rank64_gate_blend", mutates_args=())
def _tl_rank64_gate_blend_op(x: torch.Tensor, m_state: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    h = int(x.shape[-1])
    if not x.is_cuda or x.dtype != torch.bfloat16 or m_state.dtype != torch.bfloat16 or fg.dtype != torch.bfloat16 or h % 8 != 0 or x.numel() == 0:
        f, g = fg.float().chunk(2, dim=-1)
        return ((1.0 - torch.tanh(f)) * x.float() + torch.tanh(g) * m_state.float()).to(x.dtype)
    rows = x.numel() // h
    return _tl_rank64_gate_blend_fwd_k(h)(x.contiguous().reshape(rows, h), m_state.contiguous().reshape(rows, h), fg.contiguous().reshape(rows, 2 * h)).reshape(*x.shape)


@_tl_rank64_gate_blend_op.register_fake
def _tl_rank64_gate_blend_fake(x, m_state, fg):
    return torch.empty_like(x)


def _tl_rank64_gate_blend_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])


def _tl_rank64_gate_blend_bwd(ctx, dy):
    x, m_state, fg = ctx.saved_tensors
    h = int(x.shape[-1])
    if not x.is_cuda or x.dtype != torch.bfloat16 or m_state.dtype != torch.bfloat16 or fg.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or h % 8 != 0 or x.numel() == 0:
        f, g = fg.float().chunk(2, dim=-1)
        tf, tg, df = torch.tanh(f), torch.tanh(g), dy.float()
        return (df * (1.0 - tf)).to(x.dtype), (df * tg).to(m_state.dtype), torch.cat([-df * x.float() * (1.0 - tf * tf), df * m_state.float() * (1.0 - tg * tg)], dim=-1).to(fg.dtype)
    rows = x.numel() // h
    dx, dm, dfg = _tl_rank64_gate_blend_bwd_k(h)(dy.contiguous().reshape(rows, h), x.contiguous().reshape(rows, h), m_state.contiguous().reshape(rows, h), fg.contiguous().reshape(rows, 2 * h))
    return dx.reshape(*x.shape), dm.reshape(*m_state.shape), dfg.reshape(*fg.shape)


_tl_rank64_gate_blend_op.register_autograd(_tl_rank64_gate_blend_bwd, setup_context=_tl_rank64_gate_blend_setup)


class _Rank64GateBlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, m_state: torch.Tensor, fg: torch.Tensor):
        h = int(x.shape[-1])
        rows = x.numel() // h
        ctx.save_for_backward(x, m_state, fg)
        return _tl_rank64_gate_blend_fwd_k(h)(
            _contig(x).reshape(rows, h), _contig(m_state).reshape(rows, h), _contig(fg).reshape(rows, 2 * h)
        ).reshape(*x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, m_state, fg = ctx.saved_tensors
        h = int(x.shape[-1])
        rows = x.numel() // h
        dx, dm, dfg = _tl_rank64_gate_blend_bwd_k(h)(
            _contig(dy).reshape(rows, h), _contig(x).reshape(rows, h), _contig(m_state).reshape(rows, h), _contig(fg).reshape(rows, 2 * h)
        )
        return dx.reshape(*x.shape), dm.reshape(*m_state.shape), dfg.reshape(*fg.shape)


def tl_rank64_gate_blend(x: torch.Tensor, m_state: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """Fused `(1 - tanh(f)) * x + tanh(g) * m` storing BF16 inputs rather than FP32 intermediates."""
    if (
        (not torch.compiler.is_compiling())
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and m_state.dtype == torch.bfloat16
        and fg.dtype == torch.bfloat16
        and int(x.shape[-1]) % 8 == 0
        and x.numel() > 0
    ):
        return _Rank64GateBlendFn.apply(x, m_state, fg)
    return _tl_rank64_gate_blend_op(x, m_state, fg)


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_glm_loop_gate_blend_fwd_k(H: int, scalar_gate: int):
    m = T.dynamic("M")
    g_cols = 1 if scalar_gate else H
    sg_b = "true" if scalar_gate else "false"

    @T.prim_func
    def main(A: T.Tensor((m, H), "bfloat16"), B: T.Tensor((m, H), "bfloat16"), G: T.Tensor((m, g_cols), "bfloat16"), Y: T.Tensor((m, H), "bfloat16")):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::glm_loop_gate_blend_fwd_row<{sg_b}>", A.data, B.data, G.data, Y.data, m, H)

    return main


@tilelang.jit(out_idx=[4, 5, 6], pass_configs=_FAST_MATH)
def _tl_glm_loop_gate_blend_bwd_k(H: int, scalar_gate: int):
    m = T.dynamic("M")
    g_cols = 1 if scalar_gate else H
    sg_b = "true" if scalar_gate else "false"

    @T.prim_func
    def main(DY: T.Tensor((m, H), "bfloat16"), A: T.Tensor((m, H), "bfloat16"), B: T.Tensor((m, H), "bfloat16"), G: T.Tensor((m, g_cols), "bfloat16"), DA: T.Tensor((m, H), "bfloat16"), DB: T.Tensor((m, H), "bfloat16"), DG: T.Tensor((m, g_cols), "bfloat16")):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_INK2_OPS_CUDA)
            T.call_extern("void", f"archlab_ink2::glm_loop_gate_blend_bwd_row<{sg_b}>", DY.data, A.data, B.data, G.data, DA.data, DB.data, DG.data, m, H)

    return main


@torch.library.custom_op("archlab::glm_loop_gate_blend", mutates_args=())
def _tl_glm_loop_gate_blend_op(a: torch.Tensor, b: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    h = int(a.shape[-1])
    sg = int(g.shape[-1] == 1)
    if not a.is_cuda or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or g.dtype != torch.bfloat16 or h % 8 != 0 or a.numel() == 0:
        s = torch.sigmoid(g.float())
        return ((1.0 - s) * a.float() + s * b.float()).to(a.dtype)
    rows = a.numel() // h
    g_cols = 1 if sg else h
    return _tl_glm_loop_gate_blend_fwd_k(h, sg)(a.contiguous().reshape(rows, h), b.contiguous().reshape(rows, h), g.contiguous().reshape(rows, g_cols)).reshape(*a.shape)


@_tl_glm_loop_gate_blend_op.register_fake
def _tl_glm_loop_gate_blend_fake(a, b, g):
    return torch.empty_like(a)


def _tl_glm_loop_gate_blend_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])


def _tl_glm_loop_gate_blend_bwd(ctx, dy):
    a, b, g = ctx.saved_tensors
    h, sg = int(a.shape[-1]), int(g.shape[-1] == 1)
    if not a.is_cuda or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or g.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or h % 8 != 0 or a.numel() == 0:
        s = torch.sigmoid(g.float())
        df = dy.float()
        da, db = df * (1.0 - s), df * s
        dg = df * (b.float() - a.float()) * s * (1.0 - s)
        if sg:
            dg = dg.sum(dim=-1, keepdim=True)
        return da.to(a.dtype), db.to(b.dtype), dg.to(g.dtype)
    rows, g_cols = a.numel() // h, (1 if sg else h)
    da, db, dg = _tl_glm_loop_gate_blend_bwd_k(h, sg)(dy.contiguous().reshape(rows, h), a.contiguous().reshape(rows, h), b.contiguous().reshape(rows, h), g.contiguous().reshape(rows, g_cols))
    return da.reshape(*a.shape), db.reshape(*b.shape), dg.reshape(*g.shape)


_tl_glm_loop_gate_blend_op.register_autograd(_tl_glm_loop_gate_blend_bwd, setup_context=_tl_glm_loop_gate_blend_setup)


def tl_glm_loop_gate_blend(a: torch.Tensor, b: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused `(1 - sigmoid(g)) * a + sigmoid(g) * b` supporting scalar (`1`) or full (`H`) gates."""
    return _tl_glm_loop_gate_blend_op(a, b, g)


@tilelang.jit(out_idx=[3, 4], pass_configs=_FAST_MATH)
def _tl_fused_distill_bwd_inplace_k(V: int, valid_vocab: int, softcap_mode: int):
    m = T.dynamic("M")

    @T.prim_func
    def main(RS: T.Tensor((m, V), "bfloat16"), Labels: T.Tensor((m,), "int64"), Mask: T.Tensor((m,), "float32"), CE: T.Tensor((m,), "float32"), KL: T.Tensor((m,), "float32"), inv_norm: T.float32, a: T.float32, b: T.float32, c: T.float32):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::fused_distill_row", RS.data, RS.data, Labels.data, Mask.data, RS.data, CE.data, KL.data, V, valid_vocab, 0, 0.0, 1.0, inv_norm, softcap_mode, a, b, c, 1)

    return main


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _tl_fused_distill_bwd_k(V: int, valid_vocab: int, has_alpha: int, softcap_mode: int, compute_ds: int):
    m = T.dynamic("M")
    ds_m = m if compute_ds else 1
    ds_v = V if compute_ds else 8

    @T.prim_func
    def main(RS: T.Tensor((m, V), "bfloat16"), RT: T.Tensor((m, V), "bfloat16"), Labels: T.Tensor((m,), "int64"), Mask: T.Tensor((m,), "float32"), DS: T.Tensor((ds_m, ds_v), "bfloat16"), CE: T.Tensor((m,), "float32"), KL: T.Tensor((m,), "float32"), alpha: T.float32, temperature: T.float32, inv_norm: T.float32, a: T.float32, b: T.float32, c: T.float32):
        with T.Kernel(m, threads=256):
            T.import_source(ARCHLAB_OPS_CUDA)
            T.call_extern("void", "archlab_ops::fused_distill_row", RS.data, RT.data, Labels.data, Mask.data, DS.data, CE.data, KL.data, V, valid_vocab, has_alpha, alpha, temperature, inv_norm, softcap_mode, a, b, c, compute_ds)

    return main


def _softcap_logits_ref(raw_u: torch.Tensor, softcap_mode: int, a: float, b: float, c: float) -> tuple[torch.Tensor, torch.Tensor | None]:
    if softcap_mode == 1:
        th = torch.tanh(raw_u / a)
        return a * th, th
    if softcap_mode == 2:
        return raw_u, None
    sig = torch.sigmoid((raw_u + b) / c)
    return a * sig, sig


def tl_fused_distill_chunk(
    raw_s: torch.Tensor,
    raw_t: torch.Tensor | None,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float = 0.0,
    temperature: float = 1.0,
    inv_norm: float = 1.0,
    softcap_a: float = 1.0,
    softcap_b: float = 0.0,
    softcap_c: float = 1.0,
    softcap_mode: int = 0,
    valid_vocab: int | None = None,
    compute_ds: bool = True,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute per-token CE, forward KL, and optional gradient `dRawS` over vocab chunk."""
    m_rows, v_full = int(raw_s.shape[0]), int(raw_s.shape[1])
    v_use = v_full if valid_vocab is None or valid_vocab <= 0 else min(v_full, int(valid_vocab))
    has_alpha = bool(alpha and raw_t is not None)
    if raw_s.is_cuda and raw_s.dtype == torch.bfloat16 and v_full % 8 == 0 and m_rows > 0 and (not has_alpha or raw_t.dtype == torch.bfloat16):
        lbl, msk = labels.contiguous(), mask.float().contiguous()
        if inplace and compute_ds and not has_alpha:
            ce_rows, kl_rows = _tl_fused_distill_bwd_inplace_k(v_full, v_use, int(softcap_mode))(
                raw_s.contiguous(), lbl, msk, float(inv_norm), float(softcap_a), float(softcap_b), float(softcap_c)
            )
            return ce_rows.sum(), kl_rows.sum(), raw_s
        rt = raw_t.contiguous() if has_alpha else raw_s
        ds = torch.empty((m_rows, v_full), device=raw_s.device, dtype=torch.bfloat16) if compute_ds else _dummy_tensor(raw_s.device, torch.bfloat16, (1, 8))
        ce_rows, kl_rows = _tl_fused_distill_bwd_k(v_full, v_use, int(has_alpha), int(softcap_mode), int(compute_ds))(
            raw_s.contiguous(), rt, lbl, msk, ds, float(alpha), float(temperature), float(inv_norm), float(softcap_a), float(softcap_b), float(softcap_c)
        )
        return ce_rows.sum(), kl_rows.sum(), (ds if compute_ds else None)
    logits, aux = _softcap_logits_ref(raw_s[:, :v_use].float(), int(softcap_mode), float(softcap_a), float(softcap_b), float(softcap_c))
    logp = logits.log_softmax(-1)
    msk = mask.float()
    valid_lbl = (labels >= 0) & (labels < v_use)
    safe_lbl = labels.clamp(0, v_use - 1)
    lbl_mask = valid_lbl.to(msk.dtype)
    ce = (-logp.gather(1, safe_lbl[:, None]).squeeze(1) * msk * lbl_mask).sum()
    kl = raw_s.new_zeros((), dtype=torch.float32)
    ds_out = None
    if compute_ds:
        ds = (1.0 - alpha) * logp.exp()
        ds.scatter_add_(1, safe_lbl[:, None], (-(1.0 - alpha) * lbl_mask)[:, None])
    if has_alpha:
        t_logits, _ = _softcap_logits_ref(raw_t[:, :v_use].float(), int(softcap_mode), float(softcap_a), float(softcap_b), float(softcap_c))
        teacher_logp = (t_logits / temperature).log_softmax(-1)
        student_logp = (logits / temperature).log_softmax(-1)
        teacher_p = teacher_logp.exp()
        kl = ((teacher_p * (teacher_logp - student_logp)).sum(-1) * msk).sum() * (temperature**2)
        if compute_ds:
            ds = ds + alpha * temperature * (student_logp.exp() - teacher_p)
    if compute_ds:
        d_act = (1.0 - aux * aux) if int(softcap_mode) == 1 else (1.0 if int(softcap_mode) == 2 else (softcap_a / softcap_c) * aux * (1.0 - aux))
        d_raw = ds * (msk * inv_norm)[:, None] * d_act
        if v_use < v_full:
            d_raw = F.pad(d_raw, (0, v_full - v_use))
        ds_out = d_raw.to(raw_s.dtype)
    return ce, kl, ds_out


__all__ = [
    "ARCHLAB_INK2_OPS_CUDA",
    "ARCHLAB_OPS_CUDA",
    "BlockAttentionResidual",
    "RMS_EPS_BF16",
    "TILELANG_REQUIRED_VERSION",
    "TL_CUDA_PREAMBLE",
    "TORCH_COMPILE_BACKEND",
    "_dummy_tensor",
    "_tl_fused_distill_bwd_inplace_k",
    "_tl_fused_distill_bwd_k",
    "_tl_ink2_delta_dsink_k",
    "tl_block_attn_res",
    "tl_dual_scale_add",
    "tl_dyn_short_conv4",
    "tl_fused_distill_chunk",
    "tl_glm_loop_gate_blend",
    "tl_gqa_qkv_split_rope",
    "tl_l2_clip",
    "tl_l2_normalize",
    "tl_multi_tensor_cast",
    "tl_qk_norm_rope",
    "tl_rank64_gate_blend",
    "tl_rms_norm",
    "tl_rope_qk",
    "tl_scaled_add",
    "tl_scaled_l2_clip",
    "tl_short_conv4",
    "tl_sigmoid_mul",
    "tl_softcapped_swiglu",
    "tl_swiglu",
    "tl_weighted_qk_norm_rope",
    "tl_weighted_rms_norm",
    "tl_xsa_gate",
    "verify_tilelang_runtime",
]
