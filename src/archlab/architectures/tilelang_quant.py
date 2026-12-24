"""Pure TileLang block-scaled NVFP4 / MXFP8 / BF16 GEMMs, quantizers, and MoE kernels.

Quantizers, dual-quantizers, transcoders, dense & grouped block-scaled TMA-WS GEMMs,
EP communication packers, and zero-sync MoE operators execute via
``@tilelang.jit`` (``T.prim_func`` + ``T.import_source`` / ``T.call_extern``)
with zero CUTLASS ``load_inline`` or training/Megatron imports.
"""
# Note: Do NOT enable ``from __future__ import annotations`` because ``@T.prim_func``
# evaluates closure tensor shape expressions in parameter annotations at runtime.

import math
from contextlib import contextmanager

import tilelang
import tilelang.language as T
import torch
import torch.nn as nn
import torch.nn.functional as F

from archlab.architectures.tilelang_ops import (
    _FAST_MATH,
    RMS_EPS_BF16,
    TILELANG_REQUIRED_VERSION,
    TL_CUDA_PREAMBLE,
    TORCH_COMPILE_BACKEND,
    BlockAttentionResidual,
    _dummy_tensor,
    tl_block_attn_res,
    tl_dual_scale_add,
    tl_dyn_short_conv4,
    tl_fused_distill_chunk,
    tl_glm_loop_gate_blend,
    tl_gqa_qkv_split_rope,
    tl_l2_clip,
    tl_multi_tensor_cast,
    tl_qk_norm_rope,
    tl_rank64_gate_blend,
    tl_rms_norm,
    tl_rope_qk,
    tl_scaled_add,
    tl_scaled_l2_clip,
    tl_short_conv4,
    tl_sigmoid_mul,
    tl_softcapped_swiglu,
    tl_swiglu,
    tl_weighted_qk_norm_rope,
    tl_weighted_rms_norm,
    tl_xsa_gate,
    verify_tilelang_runtime,
)

_JOINT_PASS_CFG = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}
_QUANT_SEED_STATE = [0x13579BDF]
_ACTIVE_M_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}

_WEIGHT_CACHE_ACTIVE = False
_OPTIM_STEP_VERSION = 0
_WEIGHT_QUANT_CACHE: dict[tuple, tuple] = {}
_ACT_QUANT_CACHE: list[object] = [None, -1, "", False, None]


def _dummy_f32(device: torch.device) -> torch.Tensor:
    return _dummy_tensor(device, torch.float32)


def _dummy_i32(device: torch.device) -> torch.Tensor:
    return _dummy_tensor(device, torch.int32)


def _active_m_t(device: torch.device, val: int) -> torch.Tensor:
    key = (str(device.type), -1 if device.index is None else int(device.index), int(val))
    t = _ACTIVE_M_CACHE.get(key)
    if t is None:
        t = torch.tensor([int(val)], device=device, dtype=torch.int32)
        _ACTIVE_M_CACHE[key] = t
    return t


def _clear_weight_quant_cache() -> None:
    _WEIGHT_QUANT_CACHE.clear()
    _ACT_QUANT_CACHE[:] = [None, -1, "", False, None]


def bump_optim_step_version() -> int:
    """Increment optimizer-step version and clear cached quantized weights."""
    global _OPTIM_STEP_VERSION
    _OPTIM_STEP_VERSION += 1
    _clear_weight_quant_cache()
    return _OPTIM_STEP_VERSION


@contextmanager
def step_weight_cache():
    """Enable per-step weight & repeated-activation quantization caching."""
    global _WEIGHT_CACHE_ACTIVE
    prev = _WEIGHT_CACHE_ACTIVE
    _WEIGHT_CACHE_ACTIVE = True
    try:
        yield
    finally:
        _WEIGHT_CACHE_ACTIVE = prev
        if not prev:
            _clear_weight_quant_cache()


def set_quant_seed(seed: int, rank: int = 0) -> None:
    """Seed deterministic Philox state used by stochastic rounding kernels."""
    _QUANT_SEED_STATE[0] = (
        ((int(seed) * 0x9E3779B1) ^ (int(rank) * 0x85EBCA6B) ^ 0x243F6A88) & 0xFFFFFFFF
    )


def _next_philox_seed() -> int:
    _QUANT_SEED_STATE[0] = (_QUANT_SEED_STATE[0] + 0x9E3779B9) & 0xFFFFFFFF
    return _QUANT_SEED_STATE[0]


def _normalize_precision_mode(precision: str) -> tuple[str, bool]:
    mode = str(precision)
    if mode == "nvfp4-4bit-bwd":
        return "nvfp4-4bit", True
    if mode in ("bf16", "mxfp8", "nvfp4-4bit", "nvfp4-naive"):
        return mode, False
    raise ValueError(f"Unsupported quantization precision: {precision!r}")


def _pad_2d(x: torch.Tensor, align_m: int = 256, align_k: int = 256) -> tuple[torch.Tensor, int, int]:
    m, k = int(x.shape[0]), int(x.shape[1])
    mp = ((m + align_m - 1) // align_m) * align_m
    kp = ((k + align_k - 1) // align_k) * align_k
    if mp == m and kp == k:
        return x.contiguous(), m, k
    out = x.new_zeros((mp, kp))
    out[:m, :k].copy_(x)
    return out, m, k


def _pad256_2d(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    return _pad_2d(x, align_m=256, align_k=256)


# ---------------------------------------------------------------------------
# block-scaled Block-Scaled TMA-WS GEMMs (@tilelang.jit)
# ---------------------------------------------------------------------------

BLK_GEMM_HELPERS = r"""
#include <cuda_bf16.h>
#include <cstdint>
#include <tl_templates/cuda/tcgen_05.h>
#include <tl_templates/cuda/copy_sm100.h>

namespace archlab_gemm {

template <int REGS>
__device__ __forceinline__ void wg_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(REGS));
}

template <int REGS>
__device__ __forceinline__ void wg_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(REGS));
}

__device__ __forceinline__ uint64_t make_smem_desc_k128sw(const void* smem_base, uint32_t byte_off) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
        reinterpret_cast<const uint8_t*>(smem_base) + byte_off
    ));
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((addr >> 4) & 0x3FFF);
    desc |= static_cast<uint64_t>(1) << 16;
    desc |= static_cast<uint64_t>(64) << 32;
    desc |= static_cast<uint64_t>(1) << 46;
    desc |= static_cast<uint64_t>(2) << 61;
    return desc;
}

__device__ __forceinline__ uint32_t make_nvfp4_idesc(int m_dim, int n_dim) {
    uint32_t d = 0;
    d |= (1u) << 7;
    d |= (1u) << 10;
    d |= (static_cast<uint32_t>(n_dim) >> 3) << 17;
    d |= (0u) << 23;
    d |= (static_cast<uint32_t>(m_dim) >> 4) << 24;
    return d;
}

__device__ __forceinline__ uint32_t make_mxfp8_idesc(int m_dim, int n_dim, int a_sf_id, int b_sf_id) {
    uint32_t d = 0;
    d |= (static_cast<uint32_t>(b_sf_id) & 3u) << 4;
    d |= (0u) << 7;
    d |= (0u) << 10;
    d |= (static_cast<uint32_t>(n_dim) >> 3) << 17;
    d |= (1u) << 23;
    d |= (static_cast<uint32_t>(m_dim) >> 4) << 24;
    d |= (static_cast<uint32_t>(a_sf_id) & 3u) << 29;
    return d;
}

__device__ __forceinline__ void mma_nvfp4_k64_mn(
    const void* tmem_d_ptr, uint32_t d_col_off,
    const void* a_smem, uint32_t a_byte_off,
    const void* b_smem, uint32_t b_byte_off,
    const void* sf_tmem_ptr, uint32_t sfa_col_off, uint32_t sfb_col_off,
    int m_dim, int n_dim, int enable_accum
) {
    if ((threadIdx.x & 31) == 0) {
        uint32_t tmem_d = (*reinterpret_cast<const uint32_t*>(tmem_d_ptr)) + d_col_off;
        uint32_t sf_base = *reinterpret_cast<const uint32_t*>(sf_tmem_ptr);
        uint32_t sfa = sf_base + sfa_col_off;
        uint32_t sfb = sf_base + sfb_col_off;
        uint64_t desc_a = make_smem_desc_k128sw(a_smem, a_byte_off);
        uint64_t desc_b = make_smem_desc_k128sw(b_smem, b_byte_off);
        uint32_t idesc = make_nvfp4_idesc(m_dim, n_dim);
        uint32_t p_in = static_cast<uint32_t>(enable_accum != 0);
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t"
            "}\n"
            :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(p_in),
               "r"(sfa), "r"(sfb)
        );
    }
}

__device__ __forceinline__ void mma_mxfp8_k32_mn(
    const void* tmem_d_ptr, uint32_t d_col_off,
    const void* a_smem, uint32_t a_byte_off,
    const void* b_smem, uint32_t b_byte_off,
    const void* sf_tmem_ptr, uint32_t sfa_col_off, uint32_t sfb_col_off,
    int m_dim, int n_dim, int a_sf_id, int b_sf_id, int enable_accum
) {
    if ((threadIdx.x & 31) == 0) {
        uint32_t tmem_d = (*reinterpret_cast<const uint32_t*>(tmem_d_ptr)) + d_col_off;
        uint32_t sf_base = *reinterpret_cast<const uint32_t*>(sf_tmem_ptr);
        uint32_t sfa = sf_base + sfa_col_off;
        uint32_t sfb = sf_base + sfb_col_off;
        uint64_t desc_a = make_smem_desc_k128sw(a_smem, a_byte_off);
        uint64_t desc_b = make_smem_desc_k128sw(b_smem, b_byte_off);
        uint32_t idesc = make_mxfp8_idesc(m_dim, n_dim, a_sf_id, b_sf_id);
        uint32_t p_in = static_cast<uint32_t>(enable_accum != 0);
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
            "}\n"
            :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(p_in),
               "r"(sfa), "r"(sfb)
        );
    }
}

__device__ __forceinline__ void tcgen05_cp_chunks(
    const void* smem_base, uint32_t smem_u32_off,
    const void* sf_tmem_ptr, uint32_t tmem_col_off, int n_chunks, int col_stride
) {
    if ((threadIdx.x & 31) == 0) {
        uint32_t sf_base = *reinterpret_cast<const uint32_t*>(sf_tmem_ptr) + tmem_col_off;
        const uint32_t* smem = reinterpret_cast<const uint32_t*>(smem_base) + smem_u32_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < n_chunks) {
                uint64_t desc = tl::make_sf_smem_desc(const_cast<uint32_t*>(smem + i * 128));
                uint32_t col = sf_base + i * col_stride;
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(col), "l"(desc));
            }
        }
    }
}

template <int BLOCK_N, bool USE_OUTER>
__device__ __forceinline__ void epilogue_bf16_scaled_wg1(
    const void* tmem_d_ptr,
    const void* c_ptr,
    const void* outer_a_ptr,
    const void* outer_b_ptr,
    int m_start,
    int n_start,
    int ob_start,
    int valid_m,
    int N_stride,
    int valid_n
) {
    extern __shared__ unsigned char buf_dyn_shmem[];
    uint4* smem_v4 = reinterpret_cast<uint4*>(buf_dyn_shmem);
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(buf_dyn_shmem);
    int local_tx = threadIdx.x & 127;
    int gm = m_start + local_tx;
    bool row_valid = gm < valid_m;
    const float* outer_a = reinterpret_cast<const float*>(outer_a_ptr);
    const float* outer_b = reinterpret_cast<const float*>(outer_b_ptr);
    float oa = (USE_OUTER && row_valid) ? outer_a[gm] : 1.0f;
    uint32_t tmem_d = *reinterpret_cast<const uint32_t*>(tmem_d_ptr);
    __nv_bfloat16* c_base = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(c_ptr));

    int c_th = local_tx & 7;
    int r_base = local_tx >> 3;

    #pragma unroll
    for (int c0 = 0; c0 < BLOCK_N; c0 += 64) {
        float acc[64];
        tl::tcgen05_ld_32dp32bNx<64, false>(tmem_d, c0, acc);
        __nv_bfloat16 out[64];
        if (row_valid) {
            if constexpr (USE_OUTER) {
                const float* obp = outer_b + ob_start + c0;
                #pragma unroll
                for (int j = 0; j < 64; j += 2) {
                    float f0 = acc[j] * oa * obp[j];
                    float f1 = acc[j + 1] * oa * obp[j + 1];
                    *reinterpret_cast<__nv_bfloat162*>(&out[j]) = __float22bfloat162_rn(make_float2(f0, f1));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 64; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(&out[j]) = __float22bfloat162_rn(make_float2(acc[j], acc[j + 1]));
                }
            }
        }
        if (c0 > 0) {
            asm volatile("bar.sync 1, 128;");
        }
        const uint4* out_v4 = reinterpret_cast<const uint4*>(out);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            smem_v4[(local_tx << 3) | (c ^ (local_tx & 7))] = out_v4[c];
        }
        asm volatile("bar.sync 1, 128;");
        if ((n_start + c0 + 64 <= valid_n) && ((N_stride & 7) == 0) && (((n_start + c0) & 7) == 0)) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                int r = r_base + (w << 4);
                int gm_r = m_start + r;
                if (gm_r < valid_m) {
                    uint4 val = smem_v4[(r << 3) | (c_th ^ (r & 7))];
                    reinterpret_cast<uint4*>(
                        c_base + static_cast<size_t>(gm_r) * N_stride + n_start + c0
                    )[c_th] = val;
                }
            }
        } else if (row_valid) {
            __nv_bfloat16* crow = c_base + static_cast<size_t>(gm) * N_stride + n_start + c0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int sw_c = c ^ (local_tx & 7);
                const __nv_bfloat16* src = smem_bf16 + (((local_tx << 3) | sw_c) << 3);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int col = (c << 3) + j;
                    if (n_start + c0 + col < valid_n) {
                        crow[col] = src[j];
                    }
                }
            }
        }
    }
}

template <int BLOCK_N>
__device__ __forceinline__ void zero_tile_bf16(const void* c_ptr, int m_start, int n_start, int N_stride) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    __nv_bfloat16* c_base = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(c_ptr));
    int n_vec = BLOCK_N >> 3;
    int tx = static_cast<int>(threadIdx.x);
    for (int idx = tx; idx < 128 * n_vec; idx += 256) {
        int r = idx / n_vec;
        int c8 = idx - r * n_vec;
        reinterpret_cast<uint4*>(c_base + static_cast<size_t>(m_start + r) * N_stride + n_start)[c8] = z;
    }
}

} // namespace archlab_gemm
"""


def _tma_ws_spec(fmt: str, block_N: int, k_tile: int, num_stages: int | None):
    nv4 = fmt == "nvfp4"
    assert fmt in ("nvfp4", "mxfp8") and block_N in (128, 256)
    k_tile = k_tile if nv4 else 256
    assert k_tile in ((256, 512) if nv4 else (256,))
    if num_stages is None:
        num_stages = 4 if (nv4 and k_tile == 256) else 2
    slot_mult = (k_tile // 256) if nv4 else 2
    sf_chunks = (k_tile // 64) if nv4 else 2
    sf_a_cols = sf_chunks * 4
    sf_b_cols = sf_a_cols * (2 if block_N == 256 else 1)
    sf_cols = sf_a_cols + sf_b_cols
    sf_tmem_cols = 1 << (max(32, sf_cols * 2) - 1).bit_length()
    sfb_stride = 8 if block_N == 256 else 4
    n_sub = 2 if block_N == 256 else 1
    elem = "uint8" if nv4 else "float8_e4m3fn"
    k_byte_step = (k_tile // 2) if nv4 else 256
    return nv4, k_tile, num_stages, slot_mult, sf_chunks, sf_a_cols, sf_cols, sf_tmem_cols, sfb_stride, n_sub, elem, k_byte_step


@tilelang.jit
def _blk_tma_ws_k(
    kind: str,
    fmt: str,
    E: int,
    M: int,
    N: int,
    K: int,
    block_N: int = 256,
    k_tile: int = 256,
    num_stages: int | None = None,
    num_m_tiles: int = 1,
):
    is_gm, is_wg = (kind == "grouped_m"), (kind == "grouped_wgrad")
    assert kind in ("dense", "grouped_m", "grouped_wgrad")
    k_tile = k_tile if kind == "dense" else 256
    (
        nv4,
        k_tile,
        num_stages,
        slot_mult,
        sf_chunks,
        sf_a_cols,
        sf_cols,
        sf_tmem_cols,
        sfb_stride,
        n_sub,
        elem,
        k_byte_step,
    ) = _tma_ws_spec(fmt, block_N, k_tile, num_stages)
    assert M % 128 == 0 and N % block_N == 0 and K % k_tile == 0
    k_dim, K_tiles, M_tiles, N_tiles = (K // 2 if nv4 else K), K // k_tile, M // 128, N // 128
    b_rows = (E * N) if is_gm else N
    sfb_rows = (E if is_gm else 1) * N_tiles * K_tiles
    oa_len = ((E * M) if is_wg else M) if nv4 else 1
    ob_len = ((E * N) if (is_gm or is_wg) else N) if nv4 else 1
    c_rows = (E * M) if is_wg else M
    scale_flag = "true" if nv4 else "false"
    te_len, kr_rows = (num_m_tiles if is_gm else 1), (E if is_wg else 1)
    grid_y, grid_z = (num_m_tiles if is_gm else M_tiles), (E if is_wg else 1)

    @T.prim_func
    def main(
        A: T.Tensor((M, k_dim), elem),
        B: T.Tensor((b_rows, k_dim), elem),
        SFA_utccp: T.Tensor((M_tiles * K_tiles, sf_chunks, 128), "uint32"),
        SFB_utccp: T.Tensor((sfb_rows, sf_chunks, 128), "uint32"),
        outer_a: T.Tensor((oa_len,), "float32"),
        outer_b: T.Tensor((ob_len,), "float32"),
        tile_expert: T.Tensor((te_len,), "int32"),
        tile_m_tile: T.Tensor((te_len,), "int32"),
        expert_k256_range: T.Tensor((kr_rows, 2), "int32"),
        C: T.Tensor((c_rows, N), "bfloat16"),
    ):
        with T.Kernel(N // block_N, grid_y, grid_z, threads=256) as (bx, by, bz):
            T.use_swizzle(panel_size=8)
            T.import_source(BLK_GEMM_HELPERS)
            A_s = T.alloc_shared((num_stages * slot_mult, 128, 128), elem)
            B_s = T.alloc_shared((num_stages * slot_mult * n_sub, 128, 128), elem)
            SFA_s = T.alloc_shared((num_stages, sf_chunks, 128), "uint32")
            SFB0_s = T.alloc_shared((num_stages, sf_chunks, 128), "uint32")
            SFB1_s = T.alloc_shared(
                (num_stages if block_N == 256 else 1, sf_chunks, 128 if block_N == 256 else 1),
                "uint32",
            )
            T.annotate_layout({
                A_s: tilelang.layout.make_full_bank_swizzled_layout(A_s),
                B_s: tilelang.layout.make_full_bank_swizzled_layout(B_s),
            })
            C_tmem = T.alloc_tmem((128, block_N), "float32")
            SF_tmem = T.alloc_tmem((128, sf_tmem_cols), "uint32")
            full_mbar = T.alloc_barrier([1] * num_stages)
            empty_mbar = T.alloc_barrier([1] * num_stages)
            done_mbar = T.alloc_barrier([1])
            A_dummy = T.alloc_shared((128, 128), "float8_e4m3fn")
            T.annotate_layout({C_tmem: T.make_blockscaled_gemm_layout(C_tmem, A_dummy)})
            tx = T.get_thread_binding()
            exp_id = tile_expert[by] if is_gm else 0
            a_mtile = tile_m_tile[by] if is_gm else by
            k_start = expert_k256_range[bz, 0] if is_wg else 0
            num_k_loop = (expert_k256_range[bz, 1] - k_start) if is_wg else K_tiles
            c_row = (bz * M + by * 128) if is_wg else (a_mtile * 128)
            ob_off = (exp_id * N + bx * block_N) if is_gm else ((bz * N + bx * block_N) if is_wg else (bx * block_N))
            cond = True if (not is_gm and not is_wg) else (exp_id >= 0 if is_gm else num_k_loop > 0)
            if cond:
                nb_base = (exp_id * N_tiles + bx * n_sub) if is_gm else (bx * n_sub)
                if tx < 128:
                    T.call_extern("void", "archlab_gemm::wg_reg_dealloc<32>")
                    if tx < 32:
                        for ko_loc in range(num_k_loop):
                            st, phase = ko_loc % num_stages, ko_loc // num_stages
                            if ko_loc >= num_stages:
                                T.mbarrier_wait_parity(empty_mbar[st], (phase - 1) & 1)
                            ko = k_start + ko_loc
                            k_byte_base = ko * k_byte_step
                            idx_a, idx_b0 = a_mtile * K_tiles + ko, nb_base * K_tiles + ko
                            T.tma_copy(SFA_utccp[idx_a : idx_a + 1, 0:sf_chunks, 0:128], SFA_s[st, 0, 0], barrier=full_mbar[st])
                            T.tma_copy(SFB_utccp[idx_b0 : idx_b0 + 1, 0:sf_chunks, 0:128], SFB0_s[st, 0, 0], barrier=full_mbar[st])
                            if block_N == 256:
                                idx_b1 = (nb_base + 1) * K_tiles + ko
                                T.tma_copy(SFB_utccp[idx_b1 : idx_b1 + 1, 0:sf_chunks, 0:128], SFB1_s[st, 0, 0], barrier=full_mbar[st])
                            for h in T.unroll(slot_mult):
                                T.tma_copy(
                                    A[a_mtile * 128 : (a_mtile + 1) * 128, k_byte_base + h * 128 : k_byte_base + h * 128 + 128],
                                    A_s[st * slot_mult + h, 0, 0],
                                    barrier=full_mbar[st],
                                )
                                b_slot = (st * slot_mult + h) * n_sub
                                T.tma_copy(
                                    B[nb_base * 128 : (nb_base + 1) * 128, k_byte_base + h * 128 : k_byte_base + h * 128 + 128],
                                    B_s[b_slot, 0, 0],
                                    barrier=full_mbar[st],
                                )
                                if block_N == 256:
                                    T.tma_copy(
                                        B[(nb_base + 1) * 128 : (nb_base + 2) * 128, k_byte_base + h * 128 : k_byte_base + h * 128 + 128],
                                        B_s[b_slot + 1, 0, 0],
                                        barrier=full_mbar[st],
                                    )
                            if tx == 0:
                                T.mbarrier_arrive(full_mbar[st])
                else:
                    T.call_extern("void", "archlab_gemm::wg_reg_alloc<232>")
                    if tx < 160:
                        for ko_loc in range(num_k_loop):
                            st, phase = ko_loc % num_stages, ko_loc // num_stages
                            T.mbarrier_wait_parity(full_mbar[st], phase & 1)
                            tmem_sf_stage = ko_loc & 1
                            if ko_loc >= 2:
                                T.mbarrier_wait_parity(empty_mbar[(ko_loc - 2) % num_stages], ((ko_loc - 2) // num_stages) & 1)
                            T.call_extern("void", "archlab_gemm::tcgen05_cp_chunks", SFA_s.data, st * sf_chunks * 128, SF_tmem.data, tmem_sf_stage * sf_cols, sf_chunks, 4)
                            T.call_extern("void", "archlab_gemm::tcgen05_cp_chunks", SFB0_s.data, st * sf_chunks * 128, SF_tmem.data, tmem_sf_stage * sf_cols + sf_a_cols, sf_chunks, sfb_stride)
                            if block_N == 256:
                                T.call_extern("void", "archlab_gemm::tcgen05_cp_chunks", SFB1_s.data, st * sf_chunks * 128, SF_tmem.data, tmem_sf_stage * sf_cols + sf_a_cols + 4, sf_chunks, sfb_stride)
                            for h in T.unroll(slot_mult):
                                a_slot_off = (st * slot_mult + h) * 16384
                                b_slot_off = (st * slot_mult + h) * n_sub * 16384
                                for ki in T.unroll(4):
                                    c_idx = h * 4 + ki
                                    if nv4:
                                        T.call_extern(
                                            "void",
                                            "archlab_gemm::mma_nvfp4_k64_mn",
                                            C_tmem.data,
                                            0,
                                            A_s.data,
                                            a_slot_off + ki * 32,
                                            B_s.data,
                                            b_slot_off + ki * 32,
                                            SF_tmem.data,
                                            tmem_sf_stage * sf_cols + c_idx * 4,
                                            tmem_sf_stage * sf_cols + sf_a_cols + c_idx * sfb_stride,
                                            128,
                                            block_N,
                                            T.if_then_else((ko_loc == 0) & (c_idx == 0), 0, 1),
                                        )
                                    else:
                                        T.call_extern(
                                            "void",
                                            "archlab_gemm::mma_mxfp8_k32_mn",
                                            C_tmem.data,
                                            0,
                                            A_s.data,
                                            a_slot_off + ki * 32,
                                            B_s.data,
                                            b_slot_off + ki * 32,
                                            SF_tmem.data,
                                            tmem_sf_stage * sf_cols + h * 4,
                                            tmem_sf_stage * sf_cols + sf_a_cols + h * sfb_stride,
                                            128,
                                            block_N,
                                            ki,
                                            ki,
                                            T.if_then_else((ko_loc == 0) & (h == 0) & (ki == 0), 0, 1),
                                        )
                            T.tcgen05_mma_arrive(empty_mbar[st])
                        T.tcgen05_mma_arrive(done_mbar[0])
                    T.mbarrier_wait_parity(done_mbar[0], 0)
                    T.tcgen05_after_thread_sync()
                    T.call_extern(
                        "void",
                        f"archlab_gemm::epilogue_bf16_scaled_wg1<{block_N}, {scale_flag}>",
                        C_tmem.data,
                        C.data,
                        outer_a.data,
                        outer_b.data,
                        c_row,
                        bx * block_N,
                        ob_off,
                        c_rows,
                        N,
                        N,
                    )
            else:
                if is_wg:
                    T.call_extern("void", f"archlab_gemm::zero_tile_bf16<{block_N}>", C.data, c_row, bx * block_N, N)
            T.sync_threads()

    return main


def _tma_ws_wrap(
    kind: str,
    fmt: str,
    E: int,
    M: int,
    N: int,
    K: int,
    block_N: int,
    k_tile: int,
    num_stages: int | None,
    num_m_tiles: int = 1,
):
    kern = _blk_tma_ws_k(kind, fmt, E, M, N, K, block_N, k_tile, num_stages, num_m_tiles)
    nv4 = fmt == "nvfp4"

    def run(*args):
        dev = args[0].device
        df, di1, di2 = _dummy_f32(dev), _dummy_tensor(dev, torch.int32, (1,)), _dummy_tensor(dev, torch.int32, (1, 2))
        A, B, SFA, SFB = args[:4]
        if kind == "dense":
            expected_with_c = 7 if nv4 else 5
            if len(args) == expected_with_c:
                oa, ob, C = args[4:7] if nv4 else (df, df, args[4])
            else:
                oa, ob = args[4:6] if nv4 else (df, df)
                C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            kern(A, B, SFA, SFB, oa, ob, di1, di1, di2, C)
            return C
        if kind == "grouped_m":
            oa, ob, te, tm, C = args[4:9] if nv4 else (df, df, *args[4:7])
            kern(A, B, SFA, SFB, oa, ob, te, tm, di2, C)
            return C
        oa, ob, rng, C = args[4:8] if nv4 else (df, df, *args[4:6])
        kern(A, B, SFA, SFB, oa, ob, di1, di1, rng, C)
        return C

    return run


def nvfp4_tma_ws(M: int, N: int, K: int, block_N: int = 256, k_tile: int = 256, num_stages: int = 4):
    """block-scaled warp-specialized TMA NVFP4 GEMM: `C = (A @ B^T) * outer_a[:, None] * outer_b[None, :]`."""
    return _tma_ws_wrap("dense", "nvfp4", 1, M, N, K, block_N, k_tile, num_stages)


def mxfp8_tma_ws(M: int, N: int, K: int, block_N: int = 256, num_stages: int = 2):
    """block-scaled warp-specialized TMA MXFP8 GEMM: `C = A @ B^T`."""
    return _tma_ws_wrap("dense", "mxfp8", 1, M, N, K, block_N, 256, num_stages)


def grouped_nvfp4_tma_ws(num_m_tiles: int, E: int, M_total: int, N: int, K: int, block_N: int = 256, num_stages: int = 4):
    """block-scaled grouped MoE TMA-WS NVFP4 forward/dX GEMM."""
    return _tma_ws_wrap("grouped_m", "nvfp4", E, M_total, N, K, block_N, 256, num_stages, num_m_tiles)


def grouped_mxfp8_tma_ws(num_m_tiles: int, E: int, M_total: int, N: int, K: int, block_N: int = 256, num_stages: int = 2):
    """block-scaled grouped MoE TMA-WS MXFP8 forward/dX GEMM."""
    return _tma_ws_wrap("grouped_m", "mxfp8", E, M_total, N, K, block_N, 256, num_stages, num_m_tiles)


def grouped_wgrad_nvfp4_tma_ws(E: int, M_out: int, N_out: int, K_total: int, block_N: int = 256, num_stages: int = 4):
    """block-scaled grouped MoE TMA-WS NVFP4 weight-gradient GEMM."""
    return _tma_ws_wrap("grouped_wgrad", "nvfp4", E, M_out, N_out, K_total, block_N, 256, num_stages)


def grouped_wgrad_mxfp8_tma_ws(E: int, M_out: int, N_out: int, K_total: int, block_N: int = 256, num_stages: int = 2):
    """block-scaled grouped MoE TMA-WS MXFP8 weight-gradient GEMM."""
    return _tma_ws_wrap("grouped_wgrad", "mxfp8", E, M_out, N_out, K_total, block_N, 256, num_stages)


@tilelang.jit(pass_configs=_JOINT_PASS_CFG)
def grouped_bf16_tma_ws(num_m_tiles: int, E: int, M_total: int, N: int, K: int, trans_b: bool = False, block_N: int = 128, block_K: int = 64):
    """block-scaled TileLang BF16 grouped MoE forward/dX GEMM."""
    assert M_total % 128 == 0 and N % block_N == 0 and K % block_K == 0
    b_rows = (E * K) if trans_b else (E * N)
    b_cols = N if trans_b else K

    @T.prim_func
    def main(
        A: T.Tensor((M_total, K), "bfloat16"),
        B: T.Tensor((b_rows, b_cols), "bfloat16"),
        tile_expert: T.Tensor((num_m_tiles,), "int32"),
        tile_m_tile: T.Tensor((num_m_tiles,), "int32"),
        C: T.Tensor((M_total, N), "bfloat16"),
    ):
        with T.Kernel(N // block_N, num_m_tiles, threads=128) as (bx, by):
            T.use_swizzle(panel_size=8)
            A_s = T.alloc_shared((128, block_K), "bfloat16")
            B_s = T.alloc_shared((block_K, block_N) if trans_b else (block_N, block_K), "bfloat16")
            C_loc = T.alloc_fragment((128, block_N), "float32")
            exp_id = tile_expert[by]
            a_mtile = tile_m_tile[by]
            if exp_id >= 0:
                T.clear(C_loc)
                for ko in T.Pipelined(K // block_K, num_stages=3):
                    T.copy(A[a_mtile * 128 : (a_mtile + 1) * 128, ko * block_K : (ko + 1) * block_K], A_s)
                    if trans_b:
                        T.copy(B[exp_id * K + ko * block_K : exp_id * K + (ko + 1) * block_K, bx * block_N : (bx + 1) * block_N], B_s)
                        T.gemm(A_s, B_s, C_loc)
                    else:
                        T.copy(B[exp_id * N + bx * block_N : exp_id * N + (bx + 1) * block_N, ko * block_K : (ko + 1) * block_K], B_s)
                        T.gemm(A_s, B_s, C_loc, transpose_B=True)
                T.copy(C_loc, C[a_mtile * 128 : (a_mtile + 1) * 128, bx * block_N : (bx + 1) * block_N])

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def grouped_wgrad_bf16_tma_ws(E: int, M_out: int, N_out: int, K_total: int, block_N: int = 128, block_K: int = 64):
    """block-scaled TileLang BF16 grouped MoE weight-gradient GEMM."""
    assert M_out % 128 == 0 and N_out % block_N == 0 and K_total % 256 == 0 and (256 % block_K == 0)
    sub_per_256 = 256 // block_K

    @T.prim_func
    def main(
        DY: T.Tensor((K_total, M_out), "bfloat16"),
        X: T.Tensor((K_total, N_out), "bfloat16"),
        expert_k256_range: T.Tensor((E, 2), "int32"),
        C: T.Tensor((E * M_out, N_out), "bfloat16"),
    ):
        with T.Kernel(N_out // block_N, M_out // 128, E, threads=128) as (bx, by, e):
            T.use_swizzle(panel_size=8)
            k0 = expert_k256_range[e, 0]
            k1 = expert_k256_range[e, 1]
            nk = (k1 - k0) * sub_per_256
            A_s = T.alloc_shared((block_K, 128), "bfloat16")
            B_s = T.alloc_shared((block_K, block_N), "bfloat16")
            C_loc = T.alloc_fragment((128, block_N), "float32")
            T.clear(C_loc)
            for ks in T.Pipelined(nk, num_stages=3):
                row_off = k0 * 256 + ks * block_K
                T.copy(DY[row_off : row_off + block_K, by * 128 : (by + 1) * 128], A_s)
                T.copy(X[row_off : row_off + block_K, bx * block_N : (bx + 1) * block_N], B_s)
                T.gemm(A_s, B_s, C_loc, transpose_A=True)
            T.copy(C_loc, C[e * M_out + by * 128 : e * M_out + (by + 1) * 128, bx * block_N : (bx + 1) * block_N])

    return main


def gemm_nvfp4(
    xq: torch.Tensor,
    wq: torch.Tensor,
    sfx: torch.Tensor,
    sfw: torch.Tensor,
    outer_x: torch.Tensor,
    outer_w: torch.Tensor,
) -> torch.Tensor:
    """Execute pure-TileLang block-scaled NVFP4 TMA-WS GEMM for padded UTCCP inputs."""
    m = int(xq.shape[0])
    n = int(wq.shape[0])
    k = int(xq.shape[1]) * 2
    block_n = 256 if (n % 256 == 0) else 128
    out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    xqc, wqc = xq.contiguous(), wq.contiguous()
    oxc, owc = outer_x.contiguous(), outer_w.contiguous()
    if k % 512 == 0:
        sfx512 = sfx.contiguous().view((m // 128) * (k // 512), 8, 128)
        sfw512 = sfw.contiguous().view((n // 128) * (k // 512), 8, 128)
        return nvfp4_tma_ws(m, n, k, block_N=block_n, k_tile=512, num_stages=2)(
            xqc, wqc, sfx512, sfw512, oxc, owc, out
        )
    return nvfp4_tma_ws(m, n, k, block_N=block_n, k_tile=256, num_stages=4)(
        xqc, wqc, sfx.contiguous(), sfw.contiguous(), oxc, owc, out
    )


def gemm_mxfp8(
    xq: torch.Tensor,
    wq: torch.Tensor,
    sfx: torch.Tensor,
    sfw: torch.Tensor,
) -> torch.Tensor:
    """Execute pure-TileLang block-scaled MXFP8 TMA-WS GEMM for padded UTCCP inputs."""
    m, k = int(xq.shape[0]), int(xq.shape[1])
    n = int(wq.shape[0])
    block_n = 256 if (n % 256 == 0) else 128
    out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    return mxfp8_tma_ws(m, n, k, block_N=block_n, num_stages=2)(
        xq.contiguous(), wq.contiguous(), sfx.contiguous(), sfw.contiguous(), out
    )


gemm_nvfp4_utccp = gemm_nvfp4
gemm_mxfp8_utccp = gemm_mxfp8


# ---------------------------------------------------------------------------
# Fast v5b Quantization, Dual-Quant, & Transcode Helpers (@tilelang.jit)
# ---------------------------------------------------------------------------

QUANT_V5B_CUDA = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace archlab_quant {

__device__ __forceinline__ uint4 d_philox4x32_x4(uint32_t seed, uint32_t idx0, uint32_t idx1) {
    uint32_t c0 = idx0 * 0x9E3779B9u + 0x243F6A88u;
    uint32_t c1 = idx1 * 0xBB67AE85u + 0x85A308D3u;
    uint32_t c2 = c0 ^ 0xA4093822u;
    uint32_t c3 = c1 ^ 0x299F31D0u;
    uint32_t k0 = seed;
    uint32_t k1 = seed ^ 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint64_t p0 = static_cast<uint64_t>(c0) * 0xD2511F53u;
        uint64_t p1 = static_cast<uint64_t>(c2) * 0xCD9E8D57u;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint8_t d_f32_to_e2m1_sr1(float x, uint16_t u16) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    if (a >= 6.0f) return sign | 7u;
    uint8_t lo = 0;
    float base = 0.0f, span_inv = 2.0f;
    if (a >= 4.0f) { lo = 6u; base = 4.0f; span_inv = 0.5f; }
    else if (a >= 3.0f) { lo = 5u; base = 3.0f; span_inv = 1.0f; }
    else if (a >= 2.0f) { lo = 4u; base = 2.0f; span_inv = 1.0f; }
    else {
        int idx = static_cast<int>(a * 2.0f);
        if (idx > 3) idx = 3;
        lo = static_cast<uint8_t>(idx);
        base = static_cast<float>(idx) * 0.5f;
        span_inv = 2.0f;
    }
    float p = (a - base) * span_inv;
    float u = static_cast<float>(u16) * (1.0f / 65536.0f);
    uint8_t code = (u < p) ? static_cast<uint8_t>(lo + 1u) : lo;
    return sign | code;
}

__device__ __forceinline__ uint8_t d_f32x2_to_e2m1x2_rn(float a, float b) {
    __nv_fp4x2_storage_t out = __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ uint8_t d_f32x2_to_e2m1x2_rs(float a, float b, uint32_t rbits) {
    uint8_t q0 = d_f32_to_e2m1_sr1(a, static_cast<uint16_t>(rbits & 0xFFFFu));
    uint8_t q1 = d_f32_to_e2m1_sr1(b, static_cast<uint16_t>(rbits >> 16));
    return q0 | (q1 << 4);
}

__device__ __forceinline__ uint16_t d_f32x4_to_e2m1x4_rn(float x0, float x1, float x2, float x3) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint16_t res4 = 0;
    asm("{ .reg .b8 b0, b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "mov.b16 %0, {b0, b1}; }"
        : "=h"(res4)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
    return res4;
#else
    uint8_t lo = d_f32x2_to_e2m1x2_rn(x0, x1);
    uint8_t hi = d_f32x2_to_e2m1x2_rn(x2, x3);
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
#endif
}

__device__ __forceinline__ uint16_t d_f32x4_to_e2m1x4_rs(float x0, float x1, float x2, float x3, uint32_t rbits) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint16_t res4 = 0;
    asm("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
        : "=h"(res4)
        : "f"(x3), "f"(x2), "f"(x1), "f"(x0), "r"(rbits));
    return res4;
#else
    uint8_t lo = d_f32x2_to_e2m1x2_rs(x0, x1, rbits);
    uint8_t hi = d_f32x2_to_e2m1x2_rs(x2, x3, rbits * 0x9E3779B1u + 0x85EBCA6Bu);
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
#endif
}

__device__ __forceinline__ float d_fast_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t d_f32_to_ue4m3_rn(float x) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(fminf(fmaxf(x, 0.0f), 448.0f), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

__device__ __forceinline__ float d_ue4m3_to_f32(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&hr));
}

__device__ __forceinline__ float d_e4m3_to_f32(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&hr));
}

__device__ __forceinline__ uint32_t d_pack_u16x2(uint16_t lo, uint16_t hi) {
    uint32_t out;
    asm("mov.b32 %0, {%1, %2};" : "=r"(out) : "h"(lo), "h"(hi));
    return out;
}

__device__ __forceinline__ void d_e2m1x8_to_h2x4(
    uint32_t packed8, __half2& h01, __half2& h23, __half2& h45, __half2& h67
) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed8));
    h01 = *reinterpret_cast<const __half2*>(&r0);
    h23 = *reinterpret_cast<const __half2*>(&r1);
    h45 = *reinterpret_cast<const __half2*>(&r2);
    h67 = *reinterpret_cast<const __half2*>(&r3);
#else
    __half2_raw a0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed8 & 0xFFu), __NV_E2M1);
    __half2_raw a1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed8 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw a2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed8 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw a3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed8 >> 24) & 0xFFu), __NV_E2M1);
    h01 = *reinterpret_cast<const __half2*>(&a0);
    h23 = *reinterpret_cast<const __half2*>(&a1);
    h45 = *reinterpret_cast<const __half2*>(&a2);
    h67 = *reinterpret_cast<const __half2*>(&a3);
#endif
}

__device__ __forceinline__ uint32_t d_f32x4_to_e4m3x4_rs(float4 v, uint32_t rbits) {
    uint32_t res = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    asm("cvt.rs.satfinite.e4m3x4.f32 %0, {%1, %2, %3, %4}, %5;"
        : "=r"(res)
        : "f"(v.w), "f"(v.z), "f"(v.y), "f"(v.x), "r"(rbits));
#else
    uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.x, __NV_SATFINITE, __NV_E4M3));
    uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.y, __NV_SATFINITE, __NV_E4M3));
    uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.z, __NV_SATFINITE, __NV_E4M3));
    uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.w, __NV_SATFINITE, __NV_E4M3));
    res = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
#endif
    return res;
}

__device__ __forceinline__ uint32_t d_f32x4_to_e4m3x4_rn(float4 v) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t d_f32_to_ue8m0_ceil(float amax, float max_repr) {
    float req = amax / max_repr;
    if (!(req >= 1.17549435e-38f)) return 0;
    uint32_t bits = __float_as_uint(req);
    int exp_bits = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) exp_bits += 1;
    if (exp_bits < 1) exp_bits = 1;
    if (exp_bits > 254) exp_bits = 254;
    return static_cast<uint8_t>(exp_bits);
}

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t e) {
    if (e == 0) return ldexpf(1.0f, -127);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float d_inv_ue8m0_f32(uint8_t e) {
    if (e >= 254u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(254u - e) << 23);
}

__device__ __forceinline__ void d_unpack_uint4_x2_to_f16(
    uint4 raw0, uint4 raw1, float v[16], float& amax_accum
) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fp0 = __bfloat1622float2(p0[p]);
        float2 fp1 = __bfloat1622float2(p1[p]);
        v[2 * p] = fp0.x;
        v[2 * p + 1] = fp0.y;
        v[8 + 2 * p] = fp1.x;
        v[8 + 2 * p + 1] = fp1.y;
        amax_accum = fmaxf(amax_accum, fmaxf(fabsf(fp0.x), fabsf(fp0.y)));
        amax_accum = fmaxf(amax_accum, fmaxf(fabsf(fp1.x), fabsf(fp1.y)));
    }
}

__device__ __forceinline__ void d_amax_uint4_x2(uint4 raw0, uint4 raw1, float& amax_accum) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
    __nv_bfloat162 m = __hmax2(__habs2(p0[0]), __habs2(p1[0]));
    #pragma unroll
    for (int p = 1; p < 4; ++p) {
        m = __hmax2(m, __hmax2(__habs2(p0[p]), __habs2(p1[p])));
    }
    float2 fp = __bfloat1622float2(m);
    amax_accum = fmaxf(amax_accum, fmaxf(fp.x, fp.y));
}

template <bool USE_4OVER6, bool USE_SR>
__device__ __forceinline__ uint8_t d_quant_group16_nvfp4(
    const float raw_v[16], float inv_outer, uint32_t rng_row_col, int g, uint32_t seed, uint2& out_q8
) {
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float val = raw_v[i] * inv_outer;
        v[i] = val;
        amax = fmaxf(amax, fabsf(val));
    }
    uint8_t s6_u8 = d_f32_to_ue4m3_rn(amax * (1.0f / 6.0f));
    float s6 = fmaxf(d_ue4m3_to_f32(s6_u8), 1e-30f);
    float inv_s6 = d_fast_rcp(s6);

    uint4 rb = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (USE_SR) {
        rb = d_philox4x32_x4(seed, rng_row_col, static_cast<uint32_t>(g));
    }

    auto quant4 = [&](int base, float inv_s, uint32_t rword) -> uint16_t {
        float x0 = v[base + 0] * inv_s;
        float x1 = v[base + 1] * inv_s;
        float x2 = v[base + 2] * inv_s;
        float x3 = v[base + 3] * inv_s;
        return USE_SR
            ? d_f32x4_to_e2m1x4_rs(x0, x1, x2, x3, rword)
            : d_f32x4_to_e2m1x4_rn(x0, x1, x2, x3);
    };

    uint16_t q6_0 = quant4(0, inv_s6, rb.x);
    uint16_t q6_1 = quant4(4, inv_s6, rb.y);
    uint16_t q6_2 = quant4(8, inv_s6, rb.z);
    uint16_t q6_3 = quant4(12, inv_s6, rb.w);
    uint32_t q6_lo = d_pack_u16x2(q6_0, q6_1);
    uint32_t q6_hi = d_pack_u16x2(q6_2, q6_3);

    uint8_t best_sf = s6_u8;
    if constexpr (USE_4OVER6) {
        uint8_t s4_u8 = d_f32_to_ue4m3_rn(amax * 0.25f);
        if (s4_u8 != s6_u8) {
            float inv_amax = d_fast_rcp(fmaxf(amax, 1e-30f));
            __half2 vn[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                vn[p] = __floats2half2_rn(v[2 * p] * inv_amax, v[2 * p + 1] * inv_amax);
            }
            auto sq_err16 = [&](uint32_t packed_lo, uint32_t packed_hi, float s) -> float {
                __half2 sc2 = __float2half2_rn(s * inv_amax);
                __half2 h0, h1, h2, h3, h4, h5, h6, h7;
                d_e2m1x8_to_h2x4(packed_lo, h0, h1, h2, h3);
                d_e2m1x8_to_h2x4(packed_hi, h4, h5, h6, h7);
                __half2 d0 = __hsub2(__hmul2(h0, sc2), vn[0]);
                __half2 d1 = __hsub2(__hmul2(h1, sc2), vn[1]);
                __half2 d2 = __hsub2(__hmul2(h2, sc2), vn[2]);
                __half2 d3 = __hsub2(__hmul2(h3, sc2), vn[3]);
                __half2 d4 = __hsub2(__hmul2(h4, sc2), vn[4]);
                __half2 d5 = __hsub2(__hmul2(h5, sc2), vn[5]);
                __half2 d6 = __hsub2(__hmul2(h6, sc2), vn[6]);
                __half2 d7 = __hsub2(__hmul2(h7, sc2), vn[7]);
                __half2 acc0 = __hfma2(d1, d1, __hmul2(d0, d0));
                acc0 = __hfma2(d2, d2, acc0);
                acc0 = __hfma2(d3, d3, acc0);
                __half2 acc1 = __hfma2(d5, d5, __hmul2(d4, d4));
                acc1 = __hfma2(d6, d6, acc1);
                acc1 = __hfma2(d7, d7, acc1);
                float2 sum2 = __half22float2(__hadd2(acc0, acc1));
                return sum2.x + sum2.y;
            };
            float err6 = sq_err16(q6_lo, q6_hi, s6);
            float s4 = fmaxf(d_ue4m3_to_f32(s4_u8), 1e-30f);
            float inv_s4 = d_fast_rcp(s4);
            uint16_t q4_0 = quant4(0, inv_s4, rb.x);
            uint16_t q4_1 = quant4(4, inv_s4, rb.y);
            uint16_t q4_2 = quant4(8, inv_s4, rb.z);
            uint16_t q4_3 = quant4(12, inv_s4, rb.w);
            uint32_t q4_lo = d_pack_u16x2(q4_0, q4_1);
            uint32_t q4_hi = d_pack_u16x2(q4_2, q4_3);
            float err4 = sq_err16(q4_lo, q4_hi, s4);
            if (err4 < err6) {
                best_sf = s4_u8;
                q6_lo = q4_lo;
                q6_hi = q4_hi;
            }
        }
    }
    out_q8 = make_uint2(q6_lo, q6_hi);
    return best_sf;
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ __nv_bfloat162 d_act_swiglu2(
    float2 gf, float2 uf, float softcap, float inv_softcap
) {
    if constexpr (HAS_SOFTCAP) {
        float sigx = 1.0f / (1.0f + expf(-gf.x));
        float sigy = 1.0f / (1.0f + expf(-gf.y));
        float sgx = softcap * tanhf(gf.x * inv_softcap);
        float sgy = softcap * tanhf(gf.y * inv_softcap);
        float sux = softcap * tanhf(uf.x * inv_softcap);
        float suy = softcap * tanhf(uf.y * inv_softcap);
        return __floats2bfloat162_rn(sgx * sigx * sux, sgy * sigy * suy);
    } else {
        float sgx = __bfloat162float(__float2bfloat16_rn(gf.x / (1.0f + expf(-gf.x))));
        float sgy = __bfloat162float(__float2bfloat16_rn(gf.y / (1.0f + expf(-gf.y))));
        return __floats2bfloat162_rn(sgx * uf.x, sgy * uf.y);
    }
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ void d_bwd_swiglu2(
    float2 fdy, float2 fg, float2 fu, float softcap, float inv_softcap,
    __nv_bfloat162& out_dg, __nv_bfloat162& out_du
) {
    float sx = 1.0f / (1.0f + expf(-fg.x));
    float sy = 1.0f / (1.0f + expf(-fg.y));
    if constexpr (HAS_SOFTCAP) {
        float tgx = tanhf(fg.x * inv_softcap);
        float tgy = tanhf(fg.y * inv_softcap);
        float tux = tanhf(fu.x * inv_softcap);
        float tuy = tanhf(fu.y * inv_softcap);
        float sgx = softcap * tgx;
        float sgy = softcap * tgy;
        float sux = softcap * tux;
        float suy = softcap * tuy;
        out_dg = __floats2bfloat162_rn(
            fdy.x * sux * sx * ((1.0f - tgx * tgx) + sgx * (1.0f - sx)),
            fdy.y * suy * sy * ((1.0f - tgy * tgy) + sgy * (1.0f - sy))
        );
        out_du = __floats2bfloat162_rn(
            fdy.x * sgx * sx * (1.0f - tux * tux),
            fdy.y * sgy * sy * (1.0f - tuy * tuy)
        );
    } else {
        out_dg = __floats2bfloat162_rn(
            fdy.x * fu.x * sx * (1.0f + fg.x * (1.0f - sx)),
            fdy.y * fu.y * sy * (1.0f + fg.y * (1.0f - sy))
        );
        out_du = __floats2bfloat162_rn(fdy.x * (fg.x * sx), fdy.y * (fg.y * sy));
    }
}

template <bool FUSED_SWIGLU, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_load_swiglu_or_raw16(
    const __nv_bfloat16* __restrict__ xrow, int k_start, int K,
    float softcap, float inv_softcap,
    uint4& raw0, uint4& raw1, float& local_amax
) {
    if constexpr (FUSED_SWIGLU) {
        uint4 g0 = *reinterpret_cast<const uint4*>(xrow + k_start);
        uint4 g1 = *reinterpret_cast<const uint4*>(xrow + k_start + 8);
        uint4 u0 = *reinterpret_cast<const uint4*>(xrow + K + k_start);
        uint4 u1 = *reinterpret_cast<const uint4*>(xrow + K + k_start + 8);
        const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        __nv_bfloat162* pr0 = reinterpret_cast<__nv_bfloat162*>(&raw0);
        __nv_bfloat162* pr1 = reinterpret_cast<__nv_bfloat162*>(&raw1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __nv_bfloat162 a0 = d_act_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pg0[p]), __bfloat1622float2(pu0[p]), softcap, inv_softcap
            );
            __nv_bfloat162 a1 = d_act_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pg1[p]), __bfloat1622float2(pu1[p]), softcap, inv_softcap
            );
            pr0[p] = a0;
            pr1[p] = a1;
            float2 af0 = __bfloat1622float2(a0);
            float2 af1 = __bfloat1622float2(a1);
            local_amax = fmaxf(local_amax, fmaxf(fabsf(af0.x), fabsf(af0.y)));
            local_amax = fmaxf(local_amax, fmaxf(fabsf(af1.x), fabsf(af1.y)));
        }
    } else {
        raw0 = *reinterpret_cast<const uint4*>(xrow + k_start);
        raw1 = *reinterpret_cast<const uint4*>(xrow + k_start + 8);
        d_amax_uint4_x2(raw0, raw1, local_amax);
    }
}

template <bool USE_4OVER6, bool USE_SR>
__device__ __forceinline__ void d_nvfp4_quant_store16(
    uint4 r0, uint4 r1, float inv_outer, int row, int k_chunk, int g,
    int chunks_per_row, int row_tile, int row_utccp_off,
    uint32_t seed, bool do_quant, bool do_sf_store,
    uint8_t* __restrict__ xqrow, uint32_t* __restrict__ sf_utccp_ptr
) {
    uint8_t best_sf = 0;
    if (do_quant) {
        float raw_v[16];
        float dummy = 0.0f;
        d_unpack_uint4_x2_to_f16(r0, r1, raw_v, dummy);
        uint2 q8;
        uint32_t rng_row_col = static_cast<uint32_t>(row * chunks_per_row + k_chunk);
        best_sf = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
            raw_v, inv_outer, rng_row_col, g, seed, q8
        );
        *reinterpret_cast<uint2*>(xqrow + k_chunk * 32 + g * 8) = q8;
    }
    uint32_t sf_packed = static_cast<uint32_t>(best_sf) << (g * 8);
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 1);
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
    if (do_sf_store) {
        sf_utccp_ptr[(row_tile * chunks_per_row + k_chunk) * 128 + row_utccp_off] = sf_packed;
    }
}

template <int ITERS, bool FUSED_SWIGLU, bool USE_4OVER6, bool USE_SR, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_quantize_nvfp4_subwarp16(
    const void* x_ptr_v, const void* xq_ptr_v, const void* sf_utccp_ptr_v, const void* outer_ptr_v,
    int M, int K, uint32_t seed, float softcap, float inv_softcap
) {
    alignas(16) __shared__ uint4 smem_r0[8][ITERS][16];
    alignas(16) __shared__ uint4 smem_r1[8][ITERS][16];
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    uint8_t* xq_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_ptr_v));
    uint32_t* sf_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr_v));
    float* outer_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_ptr_v));

    int tid = static_cast<int>(threadIdx.x);
    int tx = tid & 15;
    int ty = tid >> 4;
    int row = static_cast<int>(blockIdx.x) * 8 + ty;
    bool valid_row = (row < M);
    float local_amax = 0.0f;
    const __nv_bfloat16* xrow = FUSED_SWIGLU
        ? (x_ptr + static_cast<size_t>(row) * (2 * K))
        : (x_ptr + static_cast<size_t>(row) * K);

    if (valid_row) {
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int k_start = (it << 8) + (tx << 4);
            uint4 r0, r1;
            d_load_swiglu_or_raw16<FUSED_SWIGLU, HAS_SOFTCAP>(
                xrow, k_start, K, softcap, inv_softcap, r0, r1, local_amax
            );
            smem_r0[ty][it][tx] = r0;
            smem_r1[ty][it][tx] = r1;
        }
    }
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    }
    constexpr float inv_denom = USE_4OVER6 ? (1.0f / (6.0f * 256.0f)) : (1.0f / (6.0f * 448.0f));
    float outer = fmaxf(local_amax * inv_denom, 1e-24f);
    if (valid_row && tx == 0) outer_ptr[row] = outer;
    float inv_outer = d_fast_rcp(fmaxf(outer, 1e-30f));

    int chunks_per_row = K >> 6;
    int row_tile = row >> 7;
    int row_utccp_off = (row & 31) * 4 + ((row >> 5) & 3);
    int g = tx & 3;
    uint8_t* xqrow = xq_ptr + static_cast<size_t>(row) * (K >> 1);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int k_chunk = (it << 2) + (tx >> 2);
        uint4 r0 = valid_row ? smem_r0[ty][it][tx] : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = valid_row ? smem_r1[ty][it][tx] : make_uint4(0u, 0u, 0u, 0u);
        d_nvfp4_quant_store16<USE_4OVER6, USE_SR>(
            r0, r1, inv_outer, row, k_chunk, g,
            chunks_per_row, row_tile, row_utccp_off, seed,
            valid_row, valid_row && (g == 0), xqrow, sf_utccp_ptr
        );
    }
}

template <int K_TILES256, bool FUSED_SWIGLU, bool USE_4OVER6, bool USE_SR, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_quantize_nvfp4_warp32(
    const void* x_ptr_v, const void* xq_ptr_v, const void* sf_utccp_ptr_v, const void* outer_ptr_v,
    int M, int K, uint32_t seed, float softcap, float inv_softcap
) {
    constexpr int GROUPS16 = K_TILES256 * 16;
    constexpr int ITERS = (K_TILES256 + 1) >> 1;
    alignas(16) __shared__ uint4 smem_r0[4][GROUPS16];
    alignas(16) __shared__ uint4 smem_r1[4][GROUPS16];
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    uint8_t* xq_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_ptr_v));
    uint32_t* sf_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr_v));
    float* outer_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_ptr_v));

    int tid = static_cast<int>(threadIdx.x);
    int tx = tid & 31;
    int ty = tid >> 5;
    int row = static_cast<int>(blockIdx.x) * 4 + ty;
    bool valid_row = (row < M);
    float local_amax = 0.0f;
    const __nv_bfloat16* xrow = FUSED_SWIGLU
        ? (x_ptr + static_cast<size_t>(row) * (2 * K))
        : (x_ptr + static_cast<size_t>(row) * K);

    if (valid_row) {
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            bool in_k_iter = (it < (K_TILES256 >> 1)) || ((K_TILES256 & 1) == 0) || (tx < 16);
            if (in_k_iter) {
                int grp = (it << 5) + tx;
                int k_start = grp << 4;
                uint4 r0, r1;
                d_load_swiglu_or_raw16<FUSED_SWIGLU, HAS_SOFTCAP>(
                    xrow, k_start, K, softcap, inv_softcap, r0, r1, local_amax
                );
                smem_r0[ty][grp] = r0;
                smem_r1[ty][grp] = r1;
            }
        }
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    }
    constexpr float inv_denom = USE_4OVER6 ? (1.0f / (6.0f * 256.0f)) : (1.0f / (6.0f * 448.0f));
    float outer = fmaxf(local_amax * inv_denom, 1e-24f);
    if (valid_row && tx == 0) outer_ptr[row] = outer;
    float inv_outer = d_fast_rcp(fmaxf(outer, 1e-30f));

    int chunks_per_row = K >> 6;
    int row_tile = row >> 7;
    int row_utccp_off = (row & 31) * 4 + ((row >> 5) & 3);
    int g = tx & 3;
    uint8_t* xqrow = xq_ptr + static_cast<size_t>(row) * (K >> 1);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        bool in_k_iter = (it < (K_TILES256 >> 1)) || ((K_TILES256 & 1) == 0) || (tx < 16);
        int grp = (it << 5) + tx;
        int k_chunk = (it << 3) + (tx >> 2);
        bool in_k = valid_row && in_k_iter;
        uint4 r0 = in_k ? smem_r0[ty][grp] : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = in_k ? smem_r1[ty][grp] : make_uint4(0u, 0u, 0u, 0u);
        d_nvfp4_quant_store16<USE_4OVER6, USE_SR>(
            r0, r1, inv_outer, row, k_chunk, g,
            chunks_per_row, row_tile, row_utccp_off, seed,
            in_k, in_k && (g == 0), xqrow, sf_utccp_ptr
        );
    }
}

template <int ITERS, bool FUSED_SWIGLU, bool USE_4OVER6, bool USE_SR, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_quantize_nvfp4_2row(
    const void* x_ptr_v, const void* xq_ptr_v, const void* sf_utccp_ptr_v, const void* outer_ptr_v,
    int M, int K, uint32_t seed, float softcap, float inv_softcap
) {
    alignas(16) __shared__ float smem_amax[2][4];
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    uint8_t* xq_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_ptr_v));
    uint32_t* sf_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr_v));
    float* outer_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_ptr_v));

    int tid = static_cast<int>(threadIdx.x);
    int tx = tid & 127;
    int row_in_cta = tid >> 7;
    int lane = tx & 31;
    int warp_in_row = tx >> 5;
    int row = static_cast<int>(blockIdx.x) * 2 + row_in_cta;
    bool valid_row = (row < M);

    uint4 raw0[ITERS], raw1[ITERS];
    float local_amax = 0.0f;
    const __nv_bfloat16* xrow = FUSED_SWIGLU
        ? (x_ptr + static_cast<size_t>(row) * (2 * K))
        : (x_ptr + static_cast<size_t>(row) * K);

    if (valid_row) {
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int k_start = (it << 11) + (tx << 4);
            if (k_start < K) {
                d_load_swiglu_or_raw16<FUSED_SWIGLU, HAS_SOFTCAP>(
                    xrow, k_start, K, softcap, inv_softcap, raw0[it], raw1[it], local_amax
                );
            }
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    }
    if (lane == 0) smem_amax[row_in_cta][warp_in_row] = local_amax;
    __syncthreads();
    if (!valid_row) return;

    float row_amax = fmaxf(
        fmaxf(smem_amax[row_in_cta][0], smem_amax[row_in_cta][1]),
        fmaxf(smem_amax[row_in_cta][2], smem_amax[row_in_cta][3])
    );
    constexpr float inv_denom = USE_4OVER6 ? (1.0f / (6.0f * 256.0f)) : (1.0f / (6.0f * 448.0f));
    float outer = fmaxf(row_amax * inv_denom, 1e-24f);
    if (tx == 0) outer_ptr[row] = outer;
    float inv_outer = d_fast_rcp(fmaxf(outer, 1e-30f));

    int chunks_per_row = K >> 6;
    int row_tile = row >> 7;
    int row_utccp_off = (row & 31) * 4 + ((row >> 5) & 3);
    int g = tx & 3;
    uint8_t* xqrow = xq_ptr + static_cast<size_t>(row) * (K >> 1);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int k_start = (it << 11) + (tx << 4);
        int k_chunk = (it << 5) + (tx >> 2);
        bool in_k = (k_start < K);
        d_nvfp4_quant_store16<USE_4OVER6, USE_SR>(
            raw0[it], raw1[it], inv_outer, row, k_chunk, g,
            chunks_per_row, row_tile, row_utccp_off, seed,
            in_k, in_k && (g == 0), xqrow, sf_utccp_ptr
        );
    }
}

__device__ __forceinline__ void d_row_amax_abs(
    const void* x_ptr_v, const void* out_max_ptr_v, int K, float inv_denom
) {
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    float* out_max_ptr = reinterpret_cast<float*>(const_cast<void*>(out_max_ptr_v));
    int row = static_cast<int>(blockIdx.x);
    int tx = static_cast<int>(threadIdx.x);
    int K8 = K >> 3;
    const __nv_bfloat16* x = x_ptr + static_cast<size_t>(row) * K;
    float local_m = 0.0f;
    for (int i8 = tx; i8 < K8; i8 += 256) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + i8 * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fp = __bfloat1622float2(p[k]);
            local_m = fmaxf(local_m, fmaxf(fabsf(fp.x), fabsf(fp.y)));
        }
    }
    int lane = tx & 31;
    int warp = tx >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, d));
    }
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = local_m;
    __syncthreads();
    if (tx < 8) {
        float w = smem[tx];
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xFFu, w, d));
        }
        if (tx == 0) out_max_ptr[row] = fmaxf(w * inv_denom, 1e-24f);
    }
}

template <bool USE_4OVER6, bool USE_SR>
__device__ __forceinline__ void d_quantize_nvfp4_chunk(
    const void* x_bf16_ptr_v, const void* xq_u8_ptr_v, const void* sf_utccp_ptr_v, const void* outer_f32_ptr_v,
    int M, int K, uint32_t seed
) {
    const __nv_bfloat16* x_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr_v);
    uint8_t* xq_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_u8_ptr_v));
    uint32_t* sf_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr_v));
    const float* outer_f32_ptr = reinterpret_cast<const float*>(outer_f32_ptr_v);

    __shared__ uint32_t smem_sf[128];
    int tx = static_cast<int>(threadIdx.x);
    int g = tx & 3;
    int r_half = tx >> 2;
    int k_chunk = static_cast<int>(blockIdx.x);
    int chunks_per_row = K >> 6;
    int half_k = K >> 1;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int r_local = r_half + (h << 6);
        int row = static_cast<int>(blockIdx.y) * 128 + r_local;
        uint8_t best_sf = 0;
        if (row < M) {
            float outer = fmaxf(outer_f32_ptr[row], 1e-30f);
            float inv_outer = d_fast_rcp(outer);
            const __nv_bfloat16* xrow = x_bf16_ptr + static_cast<size_t>(row) * K + k_chunk * 64 + g * 16;
            uint4 r0 = *reinterpret_cast<const uint4*>(xrow);
            uint4 r1 = *reinterpret_cast<const uint4*>(xrow + 8);
            float raw_v[16];
            float dummy = 0.0f;
            d_unpack_uint4_x2_to_f16(r0, r1, raw_v, dummy);
            uint2 q8;
            best_sf = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
                raw_v, inv_outer, static_cast<uint32_t>(row * chunks_per_row + k_chunk), g, seed, q8
            );
            *reinterpret_cast<uint2*>(xq_u8_ptr + static_cast<size_t>(row) * half_k + k_chunk * 32 + g * 8) = q8;
        }
        uint32_t sf_packed = static_cast<uint32_t>(best_sf) << (g * 8);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 1);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
        if (g == 0) smem_sf[r_local] = sf_packed;
    }
    __syncthreads();
    if (tx < 128) {
        int src_r = (tx & 3) * 32 + (tx >> 2);
        int utccp_idx = (static_cast<int>(blockIdx.y) * chunks_per_row + k_chunk) * 128 + tx;
        sf_utccp_ptr[utccp_idx] = smem_sf[src_r];
    }
}

__device__ __forceinline__ void d_max_outer_fill(
    const void* outer_x_ptr_v, const void* outer_out_ptr_v, int M, int K, float mult
) {
    const float* outer_x_ptr = reinterpret_cast<const float*>(outer_x_ptr_v);
    float* outer_out_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_out_ptr_v));
    int tx = static_cast<int>(threadIdx.x);
    float mval = 0.0f;
    if ((M & 3) == 0 && (reinterpret_cast<uintptr_t>(outer_x_ptr) & 15) == 0) {
        const float4* ox4 = reinterpret_cast<const float4*>(outer_x_ptr);
        int M4 = M >> 2;
        for (int i = tx; i < M4; i += 1024) {
            float4 v = ox4[i];
            mval = fmaxf(mval, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tx; i < M; i += 1024) {
            mval = fmaxf(mval, outer_x_ptr[i]);
        }
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        mval = fmaxf(mval, __shfl_xor_sync(0xFFFFFFFFu, mval, d));
    }
    __shared__ float smem[32];
    int lane = tx & 31;
    int warp = tx >> 5;
    if (lane == 0) smem[warp] = mval;
    __syncthreads();
    if (tx < 32) {
        float wm = smem[tx];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, d));
        }
        if (tx == 0) smem[0] = fmaxf(wm * mult, 1e-24f);
    }
    __syncthreads();
    float fill_val = smem[0];
    if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(outer_out_ptr) & 15) == 0) {
        float4* out4 = reinterpret_cast<float4*>(outer_out_ptr);
        float4 fv4 = make_float4(fill_val, fill_val, fill_val, fill_val);
        int K4 = K >> 2;
        for (int k = tx; k < K4; k += 1024) {
            out4[k] = fv4;
        }
    } else {
        for (int k = tx; k < K; k += 1024) {
            outer_out_ptr[k] = fill_val;
        }
    }
}

__device__ __forceinline__ void d_unpack_nvfp4_u4_to_smem_h8(
    uint4 v, uint8_t s_lo_u8, uint8_t s_hi_u8, int r, int c_in, uint4 smem_h8[128][16]
) {
    __half_raw hr_lo = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s_lo_u8), __NV_E4M3);
    __half_raw hr_hi = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s_hi_u8), __NV_E4M3);
    __half2 s2_lo = __half2half2(*reinterpret_cast<__half*>(&hr_lo));
    __half2 s2_hi = __half2half2(*reinterpret_cast<__half*>(&hr_hi));
    int row_bit = (r & 1) << 1;
    int c_bit = c_in >> 1;
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        __half2 h01, h23, h45, h67;
        d_e2m1x8_to_h2x4(words[sub], h01, h23, h45, h67);
        __half2 sc2 = (sub < 2) ? s2_lo : s2_hi;
        h01 = __hmul2(h01, sc2);
        h23 = __hmul2(h23, sc2);
        h45 = __hmul2(h45, sc2);
        h67 = __hmul2(h67, sc2);
        uint4 out_u4 = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23),
            *reinterpret_cast<const uint32_t*>(&h45),
            *reinterpret_cast<const uint32_t*>(&h67)
        );
        int swz_q = (c_in * 4 + sub) ^ c_bit ^ row_bit;
        smem_h8[r][swz_q] = out_u4;
    }
}

template <bool USE_4OVER6, bool USE_SR, bool INLINE_MAX_OUTER>
__device__ __forceinline__ void d_nvfp4_to_nvfp4_transpose_128x128(
    const void* xq_u8_ptr_v, const void* sfx_utccp_ptr_v, const void* outer_x_ptr_v,
    const void* xt_u8_ptr_v, const void* sft_utccp_ptr_v, const void* outer_out_ptr_v,
    int M, int K, uint32_t seed, float mult
) {
    alignas(16) __shared__ uint4 smem_h8[128][16];
    alignas(16) __shared__ uint2 smem_sf64[128];
    alignas(16) __shared__ float smem_om[128];
    alignas(16) __shared__ float smem_wmax[8];
    alignas(16) __shared__ uint4 smem_out_u4[512];

    const uint8_t* xq_u8_ptr = reinterpret_cast<const uint8_t*>(xq_u8_ptr_v);
    const uint32_t* sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr_v);
    const float* outer_x_ptr = reinterpret_cast<const float*>(outer_x_ptr_v);
    uint8_t* xt_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xt_u8_ptr_v));
    uint32_t* sft_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sft_utccp_ptr_v));
    float* outer_out_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_out_ptr_v));

    int k_blk = static_cast<int>(blockIdx.x);
    int m_blk = static_cast<int>(blockIdx.y);
    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int tx = static_cast<int>(threadIdx.x);

    int c_in = tx & 3;
    int r_in_base = tx >> 2;
    const uint8_t* xq_base = xq_u8_ptr + static_cast<size_t>(m0) * (K >> 1) + (k0 >> 1);
    uint4 v_in0 = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r_in_base) * (K >> 1) + (c_in << 4));
    uint4 v_in1 = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r_in_base + 64) * (K >> 1) + (c_in << 4));

    int chunks_in = K >> 6;
    if (tx < 128) {
        uint32_t sf0_u32 = sfx_utccp_ptr[(m_blk * chunks_in + (k_blk * 2)) * 128 + tx];
        uint32_t sf1_u32 = sfx_utccp_ptr[(m_blk * chunks_in + (k_blk * 2 + 1)) * 128 + tx];
        int dst_r = (tx & 3) * 32 + (tx >> 2);
        smem_sf64[dst_r] = make_uint2(sf0_u32, sf1_u32);
        smem_om[dst_r] = outer_x_ptr[m0 + dst_r];
    }
    if constexpr (INLINE_MAX_OUTER) {
        float mval = 0.0f;
        int M4 = M >> 2;
        const float4* ox4 = reinterpret_cast<const float4*>(outer_x_ptr);
        for (int i = tx; i < M4; i += 256) {
            float4 ov = ox4[i];
            mval = fmaxf(mval, fmaxf(fmaxf(ov.x, ov.y), fmaxf(ov.z, ov.w)));
        }
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            mval = fmaxf(mval, __shfl_xor_sync(0xFFFFFFFFu, mval, d));
        }
        if ((tx & 31) == 0) smem_wmax[tx >> 5] = mval;
    }
    __syncthreads();

    uint32_t s_lo_shift = (c_in & 1) * 16;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int r = (step << 6) + r_in_base;
        uint2 sf_pair = smem_sf64[r];
        uint32_t sf_w = (c_in < 2) ? sf_pair.x : sf_pair.y;
        uint8_t s_lo_u8 = static_cast<uint8_t>((sf_w >> s_lo_shift) & 0xFFu);
        uint8_t s_hi_u8 = static_cast<uint8_t>((sf_w >> (s_lo_shift + 8)) & 0xFFu);
        d_unpack_nvfp4_u4_to_smem_h8((step == 0) ? v_in0 : v_in1, s_lo_u8, s_hi_u8, r, c_in, smem_h8);
    }
    if constexpr (INLINE_MAX_OUTER) {
        if (tx < 32) {
            float wm = (tx < 8) ? smem_wmax[tx] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, d));
            }
            if (tx == 0) smem_wmax[0] = fmaxf(wm * mult, 1e-24f);
        }
    }
    __syncthreads();

    int hm = tx >> 7;
    int col = tx & 127;
    int gk = k0 + col;
    float inv_outer;
    if constexpr (INLINE_MAX_OUTER) {
        float fill_val = smem_wmax[0];
        if (m_blk == 0 && hm == 0) outer_out_ptr[gk] = fill_val;
        inv_outer = d_fast_rcp(fmaxf(fill_val, 1e-30f));
    } else {
        inv_outer = d_fast_rcp(fmaxf(outer_out_ptr[gk], 1e-30f));
    }
    int chunks_per_krow = M >> 6;
    int m_chunk = (m_blk << 1) + hm;
    uint32_t rng_row_col = static_cast<uint32_t>(gk * chunks_per_krow + m_chunk);
    int u4_col = (col >> 3) ^ (col >> 6);
    int col_in_u4 = col & 7;
    uint2 q_arr[4];
    uint32_t sf_packed = 0u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float raw_v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int r = hm * 64 + g * 16 + i;
            int swz_q = u4_col ^ ((r & 1) << 1);
            __half hv = reinterpret_cast<const __half*>(smem_h8[r])[swz_q * 8 + col_in_u4];
            raw_v[i] = __half2float(hv) * smem_om[r];
        }
        uint8_t sf_u8 = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
            raw_v, inv_outer, rng_row_col, g, seed, q_arr[g]
        );
        sf_packed |= static_cast<uint32_t>(sf_u8) << (g * 8);
    }

    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(smem_sf64);
    smem_out_u4[(col << 2) | ((hm * 2 + 0) ^ (col & 3))] = make_uint4(q_arr[0].x, q_arr[0].y, q_arr[1].x, q_arr[1].y);
    smem_out_u4[(col << 2) | ((hm * 2 + 1) ^ (col & 3))] = make_uint4(q_arr[2].x, q_arr[2].y, q_arr[3].x, q_arr[3].y);
    smem_sf[hm * 128 + col] = sf_packed;
    __syncthreads();

    int half_m = M >> 1;
    int c4 = tx & 3;
    int r_base = tx >> 2;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int r = (w << 6) + r_base;
        reinterpret_cast<uint4*>(xt_u8_ptr + static_cast<size_t>(k0 + r) * half_m + m_blk * 64)[c4] =
            smem_out_u4[(r << 2) | (c4 ^ (r & 3))];
    }
    int u_idx = tx & 127;
    int src_r = (u_idx & 3) * 32 + (u_idx >> 2);
    int sf_base = (k_blk * chunks_per_krow + (m_blk << 1)) * 128;
    sft_utccp_ptr[sf_base + hm * 128 + u_idx] = smem_sf[hm * 128 + src_r];
}

template <bool FUSED_SWIGLU, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_quantize_mxfp8_direct(
    const void* x_ptr_v, const void* xq_ptr_v, const void* sf_utccp_ptr_v,
    int M, int K, int use_sr, uint32_t seed, float softcap, float inv_softcap
) {
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    uint8_t* xq_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_ptr_v));
    uint32_t* sf_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr_v));

    int tx = static_cast<int>(threadIdx.x);
    int sub = tx & 1;
    int g = (tx >> 1) & 3;
    int r_local = tx >> 3;
    int k_chunk = static_cast<int>(blockIdx.x);
    int row = static_cast<int>(blockIdx.y) * 32 + r_local;
    if (row >= M) return;

    const __nv_bfloat16* xrow = FUSED_SWIGLU
        ? (x_ptr + static_cast<size_t>(row) * (2 * K) + k_chunk * 128 + g * 32 + sub * 16)
        : (x_ptr + static_cast<size_t>(row) * K + k_chunk * 128 + g * 32 + sub * 16);

    float v[16];
    float local_amax = 0.0f;
    if constexpr (FUSED_SWIGLU) {
        uint4 g0 = *reinterpret_cast<const uint4*>(xrow);
        uint4 g1 = *reinterpret_cast<const uint4*>(xrow + 8);
        uint4 u0 = *reinterpret_cast<const uint4*>(xrow + K);
        uint4 u1 = *reinterpret_cast<const uint4*>(xrow + K + 8);
        const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __nv_bfloat162 a0 = d_act_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pg0[p]), __bfloat1622float2(pu0[p]), softcap, inv_softcap
            );
            __nv_bfloat162 a1 = d_act_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pg1[p]), __bfloat1622float2(pu1[p]), softcap, inv_softcap
            );
            float2 af0 = __bfloat1622float2(a0);
            float2 af1 = __bfloat1622float2(a1);
            v[2 * p] = af0.x;
            v[2 * p + 1] = af0.y;
            v[8 + 2 * p] = af1.x;
            v[8 + 2 * p + 1] = af1.y;
            local_amax = fmaxf(local_amax, fmaxf(fabsf(af0.x), fabsf(af0.y)));
            local_amax = fmaxf(local_amax, fmaxf(fabsf(af1.x), fabsf(af1.y)));
        }
    } else {
        uint4 r0 = *reinterpret_cast<const uint4*>(xrow);
        uint4 r1 = *reinterpret_cast<const uint4*>(xrow + 8);
        d_unpack_uint4_x2_to_f16(r0, r1, v, local_amax);
    }

    float amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
    float inv_s = d_inv_ue8m0_f32(e);
    uint32_t q4[4];
    uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
    if (use_sr) {
        r4 = d_philox4x32_x4(seed, static_cast<uint32_t>(row * (K >> 5) + (k_chunk << 2) + g), static_cast<uint32_t>(sub));
    }
    uint32_t rwords[4] = {r4.x, r4.y, r4.z, r4.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float4 fv = make_float4(v[4 * p] * inv_s, v[4 * p + 1] * inv_s,
                                v[4 * p + 2] * inv_s, v[4 * p + 3] * inv_s);
        q4[p] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rwords[p]) : d_f32x4_to_e4m3x4_rn(fv);
    }
    uint8_t* outrow = xq_ptr + static_cast<size_t>(row) * K + k_chunk * 128 + g * 32 + sub * 16;
    *reinterpret_cast<uint4*>(outrow) = make_uint4(q4[0], q4[1], q4[2], q4[3]);

    uint32_t sf_packed = (sub == 0) ? (static_cast<uint32_t>(e) << (g * 8)) : 0u;
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 4);
    if ((tx & 7) == 0) {
        int chunks_per_row = K >> 7;
        int utccp_idx = ((row >> 7) * chunks_per_row + k_chunk) * 128 + ((row & 31) * 4 + ((row >> 5) & 3));
        sf_utccp_ptr[utccp_idx] = sf_packed;
    }
}

__device__ __forceinline__ void d_store_mxfp8_transposed_128x128(
    const uint32_t out_q[32], uint32_t sf_out,
    void* smem_tile, const void* xt_f8_ptr, const void* sft_utccp_ptr,
    int m_blk, int k_blk, int M
) {
    int tx = static_cast<int>(threadIdx.x);
    uint4* smem_v4 = reinterpret_cast<uint4*>(smem_tile);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(smem_tile) + 16384);
    const uint4* q_v4 = reinterpret_cast<const uint4*>(out_q);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        smem_v4[(tx << 3) | (c ^ (tx & 7))] = q_v4[c];
    }
    smem_sf[tx] = sf_out;
    __syncthreads();

    int c_th = tx & 7;
    int r_base = tx >> 3;
    int k0 = k_blk * 128;
    int m0 = m_blk * 128;
    uint8_t* xt_u8 = reinterpret_cast<uint8_t*>(const_cast<void*>(xt_f8_ptr));
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int r = r_base + (w << 4);
        uint4 val = smem_v4[(r << 3) | (c_th ^ (r & 7))];
        reinterpret_cast<uint4*>(xt_u8 + static_cast<size_t>(k0 + r) * M + m0)[c_th] = val;
    }
    int m_tiles_out = M >> 8;
    int mo = m_blk >> 1;
    int c_out = m_blk & 1;
    int tile_idx = k_blk * m_tiles_out + mo;
    int src_r = (tx & 3) * 32 + (tx >> 2);
    reinterpret_cast<uint32_t*>(const_cast<void*>(sft_utccp_ptr))[(tile_idx * 2 + c_out) * 128 + tx] = smem_sf[src_r];
}

__device__ __forceinline__ void d_quantize_mxfp8_transpose(
    const void* x_bf16_ptr_v, const void* xt_f8_ptr_v, const void* sft_utccp_ptr_v,
    int M, int K, int use_sr, uint32_t seed
) {
    alignas(16) __shared__ uint8_t smem_tile[34816];
    const __nv_bfloat16* x_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr_v);
    int m_blk = static_cast<int>(blockIdx.x);
    int k_blk = static_cast<int>(blockIdx.y);
    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int tx = static_cast<int>(threadIdx.x);
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(smem_tile);

    int k_vec = (tx & 15) * 8;
    int r_in_step = tx >> 4;
    for (int r0 = 0; r0 < 128; r0 += 8) {
        int gm = m0 + r0 + r_in_step;
        uint4 ld = make_uint4(0, 0, 0, 0);
        if (gm < M) {
            ld = *reinterpret_cast<const uint4*>(x_bf16_ptr + static_cast<size_t>(gm) * K + k0 + k_vec);
        }
        *reinterpret_cast<uint4*>(smem + (r0 + r_in_step) * 136 + k_vec) = ld;
    }
    __syncthreads();

    int gk = k0 + tx;
    uint32_t sf_packed = 0;
    uint32_t out_q[32];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float f = __bfloat162float(smem[(g * 32 + i) * 136 + tx]);
            v[i] = f;
            amax = fmaxf(amax, fabsf(f));
        }
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            uint32_t idx0 = static_cast<uint32_t>(gk * (M >> 5) + m_blk * 4 + g);
            rb0 = d_philox4x32_x4(seed, idx0, 0u);
            rb1 = d_philox4x32_x4(seed, idx0, 1u);
        }
        uint32_t rw[8] = {rb0.x, rb0.y, rb0.z, rb0.w, rb1.x, rb1.y, rb1.z, rb1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s,
                                    v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[g * 8 + j] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw[j]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        sf_packed |= static_cast<uint32_t>(e) << (g * 8);
    }
    __syncthreads();
    d_store_mxfp8_transposed_128x128(out_q, sf_packed, smem_tile, xt_f8_ptr_v, sft_utccp_ptr_v, m_blk, k_blk, M);
}

__device__ __forceinline__ void d_quantize_mxfp8_dual(
    const void* dy_bf16_ptr_v, const void* dyq_f8_ptr_v, const void* sf_dy_ptr_v,
    const void* dyt_f8_ptr_v, const void* sf_dyt_ptr_v,
    int M, int K, int use_sr, uint32_t s_row, uint32_t s_col
) {
    alignas(16) __shared__ uint8_t smem_buf[34816];
    const __nv_bfloat16* dy_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(dy_bf16_ptr_v);
    uint8_t* dyq_f8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(dyq_f8_ptr_v));
    uint32_t* sf_dy_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_dy_ptr_v));

    int m_blk = static_cast<int>(blockIdx.x);
    int k_blk = static_cast<int>(blockIdx.y);
    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int tx = static_cast<int>(threadIdx.x);

    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_buf);
    int sub = tx & 1;
    int g = (tx >> 1) & 3;
    int r_base = tx >> 3;
    int chunks_per_row = K >> 7;
    int col_in_tile = g * 32 + sub * 16;

    #pragma unroll
    for (int p_row = 0; p_row < 128; p_row += 16) {
        int r_local = p_row + r_base;
        int row = m0 + r_local;
        const __nv_bfloat16* src = dy_bf16_ptr + static_cast<size_t>(row) * K + k0 + col_in_tile;
        uint4 ld0 = *reinterpret_cast<const uint4*>(src);
        uint4 ld1 = *reinterpret_cast<const uint4*>(src + 8);
        __nv_bfloat16* dst_sm = smem_bf16 + r_local * 136 + col_in_tile;
        *reinterpret_cast<uint4*>(dst_sm) = ld0;
        *reinterpret_cast<uint4*>(dst_sm + 8) = ld1;

        float v[16];
        float local_amax = 0.0f;
        d_unpack_uint4_x2_to_f16(ld0, ld1, v, local_amax);
        float amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint32_t q4[4];
        uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            r4 = d_philox4x32_x4(s_row, static_cast<uint32_t>(row * (K >> 5) + (k_blk << 2) + g), static_cast<uint32_t>(sub));
        }
        uint32_t rw4[4] = {r4.x, r4.y, r4.z, r4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float4 fv = make_float4(v[4 * p] * inv_s, v[4 * p + 1] * inv_s,
                                    v[4 * p + 2] * inv_s, v[4 * p + 3] * inv_s);
            q4[p] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw4[p]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        *reinterpret_cast<uint4*>(dyq_f8_ptr + static_cast<size_t>(row) * K + k0 + col_in_tile) =
            make_uint4(q4[0], q4[1], q4[2], q4[3]);

        uint32_t sf_packed = (sub == 0) ? (static_cast<uint32_t>(e) << (g * 8)) : 0u;
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 4);
        if ((tx & 7) == 0) {
            int utccp_idx = (m_blk * chunks_per_row + k_blk) * 128 + ((row & 31) * 4 + ((row >> 5) & 3));
            sf_dy_ptr[utccp_idx] = sf_packed;
        }
    }
    __syncthreads();

    int gk = k0 + tx;
    uint32_t sf_out = 0;
    uint32_t out_q[32];
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float f = __bfloat162float(smem_bf16[(cg * 32 + i) * 136 + tx]);
            v[i] = f;
            amax = fmaxf(amax, fabsf(f));
        }
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            uint32_t idx0 = static_cast<uint32_t>(gk * (M >> 5) + m_blk * 4 + cg);
            rb0 = d_philox4x32_x4(s_col, idx0, 0u);
            rb1 = d_philox4x32_x4(s_col, idx0, 1u);
        }
        uint32_t rw[8] = {rb0.x, rb0.y, rb0.z, rb0.w, rb1.x, rb1.y, rb1.z, rb1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s,
                                    v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[cg * 8 + j] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw[j]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        sf_out |= static_cast<uint32_t>(e) << (cg * 8);
    }
    __syncthreads();
    d_store_mxfp8_transposed_128x128(out_q, sf_out, smem_buf, dyt_f8_ptr_v, sf_dyt_ptr_v, m_blk, k_blk, M);
}

__device__ __forceinline__ void d_nvfp4_to_mxfp8_sr_transpose(
    const void* xq_u8_ptr_v, const void* sfx_utccp_ptr_v, const void* outer_x_ptr_v,
    const void* xt_f8_ptr_v, const void* sft_utccp_ptr_v,
    int M, int K, int use_sr, uint32_t seed
) {
    alignas(16) __shared__ uint4 smem_h8[128][16];
    alignas(16) __shared__ uint2 smem_sf64[128];
    alignas(16) __shared__ float smem_om[128];

    const uint8_t* xq_u8_ptr = reinterpret_cast<const uint8_t*>(xq_u8_ptr_v);
    const uint32_t* sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr_v);
    const float* outer_x_ptr = reinterpret_cast<const float*>(outer_x_ptr_v);

    int m_blk = static_cast<int>(blockIdx.x);
    int k_blk = static_cast<int>(blockIdx.y);
    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int tx = static_cast<int>(threadIdx.x);
    int chunks_per_row = K >> 6;

    int c_in = tx & 3;
    int r_in_base = tx >> 2;
    const uint8_t* xq_base = xq_u8_ptr + static_cast<size_t>(m0) * (K >> 1) + (k0 >> 1);
    uint4 v_in[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        int r = r_in_base + (w << 5);
        v_in[w] = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r) * (K >> 1) + (c_in << 4));
    }

    uint32_t sf0_u32 = sfx_utccp_ptr[(m_blk * chunks_per_row + (k_blk * 2)) * 128 + tx];
    uint32_t sf1_u32 = sfx_utccp_ptr[(m_blk * chunks_per_row + (k_blk * 2 + 1)) * 128 + tx];
    int dst_r = (tx & 3) * 32 + (tx >> 2);
    smem_sf64[dst_r] = make_uint2(sf0_u32, sf1_u32);
    smem_om[dst_r] = outer_x_ptr[m0 + dst_r];
    __syncthreads();

    uint32_t s_lo_shift = (c_in & 1) * 16;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        int r = r_in_base + (w << 5);
        uint2 sf_pair = smem_sf64[r];
        uint32_t sf_w = (c_in < 2) ? sf_pair.x : sf_pair.y;
        uint8_t s_lo_u8 = static_cast<uint8_t>((sf_w >> s_lo_shift) & 0xFFu);
        uint8_t s_hi_u8 = static_cast<uint8_t>((sf_w >> (s_lo_shift + 8)) & 0xFFu);
        d_unpack_nvfp4_u4_to_smem_h8(v_in[w], s_lo_u8, s_hi_u8, r, c_in, smem_h8);
    }
    __syncthreads();

    int gk = k0 + tx;
    int u4_col = (tx >> 3) ^ (tx >> 6);
    int col_in_u4 = tx & 7;
    uint32_t sf_out = 0;
    uint32_t out_q[32];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int r = g * 32 + i;
            int swz_q = u4_col ^ ((r & 1) << 1);
            __half hv = reinterpret_cast<const __half*>(smem_h8[r])[swz_q * 8 + col_in_u4];
            float f = __half2float(hv) * smem_om[r];
            v[i] = f;
            amax = fmaxf(amax, fabsf(f));
        }
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            uint32_t idx0 = static_cast<uint32_t>(gk * (M >> 5) + m_blk * 4 + g);
            rb0 = d_philox4x32_x4(seed, idx0, 0u);
            rb1 = d_philox4x32_x4(seed, idx0, 1u);
        }
        uint32_t rw[8] = {rb0.x, rb0.y, rb0.z, rb0.w, rb1.x, rb1.y, rb1.z, rb1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s,
                                    v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[g * 8 + j] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw[j]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        sf_out |= static_cast<uint32_t>(e) << (g * 8);
    }
    __syncthreads();
    d_store_mxfp8_transposed_128x128(
        out_q, sf_out, reinterpret_cast<uint8_t*>(smem_h8), xt_f8_ptr_v, sft_utccp_ptr_v, m_blk, k_blk, M
    );
}

__device__ __forceinline__ void d_mxfp8_to_mxfp8_transpose(
    const void* xq_f8_ptr_v, const void* sfx_utccp_ptr_v,
    const void* xt_f8_ptr_v, const void* sft_utccp_ptr_v, int M, int K
) {
    alignas(16) __shared__ uint8_t smem_tile[16896];
    const uint8_t* xq_f8_ptr = reinterpret_cast<const uint8_t*>(xq_f8_ptr_v);
    const uint32_t* sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr_v);

    int m_blk = static_cast<int>(blockIdx.x);
    int k_blk = static_cast<int>(blockIdx.y);
    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int tx = static_cast<int>(threadIdx.x);

    int k_tiles_in = K >> 8;
    int ko_in = k_blk >> 1;
    int c_in = k_blk & 1;
    uint32_t sf_u32 = sfx_utccp_ptr[((m_blk * k_tiles_in + ko_in) * 2 + c_in) * 128 + tx];

    uint4* smem_in_u4 = reinterpret_cast<uint4*>(smem_tile);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(smem_tile + 16384);
    smem_sf[(tx & 3) * 32 + (tx >> 2)] = sf_u32;

    int c_in_th = tx & 7;
    int r_base_in = tx >> 3;
    const uint8_t* xq_base = xq_f8_ptr + static_cast<size_t>(m0) * K + k0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int r = r_base_in + (w << 4);
        uint4 v = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r) * K + (c_in_th << 4));
        smem_in_u4[(r << 3) | (c_in_th ^ (r & 7))] = v;
    }
    __syncthreads();

    int c_col = tx >> 4;
    int b_col = tx & 15;
    int g_in_shift = (tx >> 5) * 8;
    uint32_t sf_out = 0;
    uint32_t out_q[32];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int r = g * 32 + i;
            uint8_t q_u8 = smem_tile[(((r << 3) | (c_col ^ (r & 7))) << 4) + b_col];
            float s = d_ue8m0_to_f32(static_cast<uint8_t>((smem_sf[r] >> g_in_shift) & 0xFFu));
            float f = d_e4m3_to_f32(q_u8) * s;
            v[i] = f;
            amax = fmaxf(amax, fabsf(f));
        }
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s,
                                    v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[g * 8 + j] = d_f32x4_to_e4m3x4_rn(fv);
        }
        sf_out |= static_cast<uint32_t>(e) << (g * 8);
    }
    __syncthreads();
    d_store_mxfp8_transposed_128x128(out_q, sf_out, smem_tile, xt_f8_ptr_v, sft_utccp_ptr_v, m_blk, k_blk, M);
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ void d_swiglu_bwd_tile16(
    bool is_du,
    const __nv_bfloat16* __restrict__ d_act_ptr,
    const __nv_bfloat16* __restrict__ gu_ptr,
    int row, int i0, int col_in_tile, int I, int K,
    float softcap, float inv_softcap,
    uint4& ld0, uint4& ld1
) {
    const __nv_bfloat16* dyp = d_act_ptr + static_cast<size_t>(row) * I + i0 + col_in_tile;
    const __nv_bfloat16* gp = gu_ptr + static_cast<size_t>(row) * K + i0 + col_in_tile;
    uint4 dy0 = *reinterpret_cast<const uint4*>(dyp);
    uint4 dy1 = *reinterpret_cast<const uint4*>(dyp + 8);
    uint4 g0 = *reinterpret_cast<const uint4*>(gp);
    uint4 g1 = *reinterpret_cast<const uint4*>(gp + 8);
    const __nv_bfloat162* pdy0 = reinterpret_cast<const __nv_bfloat162*>(&dy0);
    const __nv_bfloat162* pdy1 = reinterpret_cast<const __nv_bfloat162*>(&dy1);
    const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    __nv_bfloat162* pl0 = reinterpret_cast<__nv_bfloat162*>(&ld0);
    __nv_bfloat162* pl1 = reinterpret_cast<__nv_bfloat162*>(&ld1);
    if (!is_du) {
        uint4 u0 = *reinterpret_cast<const uint4*>(gp + I);
        uint4 u1 = *reinterpret_cast<const uint4*>(gp + I + 8);
        const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __nv_bfloat162 tmp_du;
            d_bwd_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pdy0[p]), __bfloat1622float2(pg0[p]), __bfloat1622float2(pu0[p]),
                softcap, inv_softcap, pl0[p], tmp_du
            );
            d_bwd_swiglu2<HAS_SOFTCAP>(
                __bfloat1622float2(pdy1[p]), __bfloat1622float2(pg1[p]), __bfloat1622float2(pu1[p]),
                softcap, inv_softcap, pl1[p], tmp_du
            );
        }
    } else if constexpr (HAS_SOFTCAP) {
        uint4 u0 = *reinterpret_cast<const uint4*>(gp + I);
        uint4 u1 = *reinterpret_cast<const uint4*>(gp + I + 8);
        const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __nv_bfloat162 tmp_dg;
            d_bwd_swiglu2<true>(
                __bfloat1622float2(pdy0[p]), __bfloat1622float2(pg0[p]), __bfloat1622float2(pu0[p]),
                softcap, inv_softcap, tmp_dg, pl0[p]
            );
            d_bwd_swiglu2<true>(
                __bfloat1622float2(pdy1[p]), __bfloat1622float2(pg1[p]), __bfloat1622float2(pu1[p]),
                softcap, inv_softcap, tmp_dg, pl1[p]
            );
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fdy0 = __bfloat1622float2(pdy0[p]);
            float2 fg0 = __bfloat1622float2(pg0[p]);
            float s0x = 1.0f / (1.0f + expf(-fg0.x));
            float s0y = 1.0f / (1.0f + expf(-fg0.y));
            pl0[p] = __floats2bfloat162_rn(fdy0.x * (fg0.x * s0x), fdy0.y * (fg0.y * s0y));
            float2 fdy1 = __bfloat1622float2(pdy1[p]);
            float2 fg1 = __bfloat1622float2(pg1[p]);
            float s1x = 1.0f / (1.0f + expf(-fg1.x));
            float s1y = 1.0f / (1.0f + expf(-fg1.y));
            pl1[p] = __floats2bfloat162_rn(fdy1.x * (fg1.x * s1x), fdy1.y * (fg1.y * s1y));
        }
    }
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ void d_swiglu_bwd_quantize_mxfp8_dual(
    const void* d_act_ptr_v, const void* gu_ptr_v,
    const void* dgu_q_ptr_v, const void* sf_dgu_ptr_v,
    const void* dgut_ptr_v, const void* sf_dgut_ptr_v,
    int M, int I, int use_sr, uint32_t s_row, uint32_t s_col,
    float softcap, float inv_softcap
) {
    alignas(16) __shared__ uint8_t smem_my[34816];
    const __nv_bfloat16* d_act_ptr = reinterpret_cast<const __nv_bfloat16*>(d_act_ptr_v);
    const __nv_bfloat16* gu_ptr = reinterpret_cast<const __nv_bfloat16*>(gu_ptr_v);
    uint8_t* dgu_q_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(dgu_q_ptr_v));
    uint32_t* sf_dgu_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_dgu_ptr_v));

    int m_blk = static_cast<int>(blockIdx.x);
    int k_blk = static_cast<int>(blockIdx.y);
    int tx = static_cast<int>(threadIdx.x);
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_my);

    int half_i_blks = I >> 7;
    bool is_du = (k_blk >= half_i_blks);
    int i_blk = is_du ? (k_blk - half_i_blks) : k_blk;
    int m0 = m_blk * 128;
    int i0 = i_blk * 128;
    int k0 = k_blk * 128;
    int K = 2 * I;
    int chunks_per_row = K >> 7;

    int sub = tx & 1;
    int g = (tx >> 1) & 3;
    int r_base = tx >> 3;
    int col_in_tile = g * 32 + sub * 16;

    #pragma unroll
    for (int p_row = 0; p_row < 128; p_row += 16) {
        int r_local = p_row + r_base;
        int row = m0 + r_local;
        uint4 ld0, ld1;
        d_swiglu_bwd_tile16<HAS_SOFTCAP>(
            is_du, d_act_ptr, gu_ptr, row, i0, col_in_tile, I, K, softcap, inv_softcap, ld0, ld1
        );
        __nv_bfloat16* dst_sm = smem_bf16 + r_local * 136 + col_in_tile;
        *reinterpret_cast<uint4*>(dst_sm) = ld0;
        *reinterpret_cast<uint4*>(dst_sm + 8) = ld1;

        float v[16];
        float local_amax = 0.0f;
        d_unpack_uint4_x2_to_f16(ld0, ld1, v, local_amax);
        float amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint32_t q4[4];
        uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            r4 = d_philox4x32_x4(s_row, static_cast<uint32_t>(row * (K >> 5) + (k_blk << 2) + g), static_cast<uint32_t>(sub));
        }
        uint32_t rw4[4] = {r4.x, r4.y, r4.z, r4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float4 fv = make_float4(v[4 * p] * inv_s, v[4 * p + 1] * inv_s,
                                    v[4 * p + 2] * inv_s, v[4 * p + 3] * inv_s);
            q4[p] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw4[p]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        *reinterpret_cast<uint4*>(dgu_q_ptr + static_cast<size_t>(row) * K + k0 + col_in_tile) =
            make_uint4(q4[0], q4[1], q4[2], q4[3]);

        uint32_t sf_packed = (sub == 0) ? (static_cast<uint32_t>(e) << (g * 8)) : 0u;
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 4);
        if ((tx & 7) == 0) {
            int utccp_idx = (m_blk * chunks_per_row + k_blk) * 128 + ((row & 31) * 4 + ((row >> 5) & 3));
            sf_dgu_ptr[utccp_idx] = sf_packed;
        }
    }
    __syncthreads();

    int gk = k0 + tx;
    uint32_t sf_out = 0;
    uint32_t out_q[32];
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        float v[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float f = __bfloat162float(smem_bf16[(cg * 32 + i) * 136 + tx]);
            v[i] = f;
            amax = fmaxf(amax, fabsf(f));
        }
        uint8_t e = d_f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = d_inv_ue8m0_f32(e);
        uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
        if (use_sr) {
            uint32_t idx0 = static_cast<uint32_t>(gk * (M >> 5) + m_blk * 4 + cg);
            rb0 = d_philox4x32_x4(s_col, idx0, 0u);
            rb1 = d_philox4x32_x4(s_col, idx0, 1u);
        }
        uint32_t rw[8] = {rb0.x, rb0.y, rb0.z, rb0.w, rb1.x, rb1.y, rb1.z, rb1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s,
                                    v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[cg * 8 + j] = use_sr ? d_f32x4_to_e4m3x4_rs(fv, rw[j]) : d_f32x4_to_e4m3x4_rn(fv);
        }
        sf_out |= static_cast<uint32_t>(e) << (cg * 8);
    }
    __syncthreads();
    d_store_mxfp8_transposed_128x128(out_q, sf_out, smem_my, dgut_ptr_v, sf_dgut_ptr_v, m_blk, k_blk, M);
}

__device__ __forceinline__ void d_row_col_amax_bf16(
    const void* x_ptr_v, const void* outer_row_ptr_v, const void* outer_col_ptr_v,
    int M, int K, float inv_denom
) {
    alignas(16) __shared__ float smem_col[8][128];
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    float* outer_row_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_row_ptr_v));
    float* outer_col_ptr = reinterpret_cast<float*>(const_cast<void*>(outer_col_ptr_v));

    int tid = static_cast<int>(threadIdx.x);
    int tx = tid & 15;
    int ty = tid >> 4;
    int k0 = static_cast<int>(blockIdx.x) * 128;
    int col0 = k0 + tx * 8;
    __nv_bfloat162 cmax2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) cmax2[i] = __floats2bfloat162_rn(0.0f, 0.0f);

    int m_blks = M >> 7;
    for (int m_blk = static_cast<int>(blockIdx.y); m_blk < m_blks; m_blk += static_cast<int>(gridDim.y)) {
        int m0 = m_blk * 128;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int row = m0 + step * 16 + ty;
            uint4 ld = *reinterpret_cast<const uint4*>(x_ptr + static_cast<size_t>(row) * K + col0);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&ld);
            __nv_bfloat162 rmax2 = __habs2(p[0]);
            cmax2[0] = __hmax2(cmax2[0], rmax2);
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                __nv_bfloat162 a = __habs2(p[i]);
                cmax2[i] = __hmax2(cmax2[i], a);
                rmax2 = __hmax2(rmax2, a);
            }
            float2 rfp = __bfloat1622float2(rmax2);
            float rmax = fmaxf(rfp.x, rfp.y);
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, d));
            }
            if (tx == 0) {
                float rval = fmaxf(rmax * inv_denom, 1e-24f);
                atomicMax(reinterpret_cast<unsigned int*>(&outer_row_ptr[row]), __float_as_uint(rval));
            }
        }
    }
    float cmax[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fp = __bfloat1622float2(cmax2[i]);
        cmax[2 * i + 0] = fmaxf(fp.x, __shfl_xor_sync(0xFFFFFFFFu, fp.x, 16));
        cmax[2 * i + 1] = fmaxf(fp.y, __shfl_xor_sync(0xFFFFFFFFu, fp.y, 16));
    }
    if ((ty & 1) == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_col[ty >> 1][tx * 8 + i] = cmax[i];
        }
    }
    __syncthreads();
    if (tid < 128) {
        float col_max = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) col_max = fmaxf(col_max, smem_col[r][tid]);
        float val = fmaxf(col_max * inv_denom, 1e-24f);
        atomicMax(reinterpret_cast<unsigned int*>(&outer_col_ptr[k0 + tid]), __float_as_uint(val));
    }
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ void d_swiglu_bwd_row_col_amax(
    const void* d_act_ptr_v, const void* gu_ptr_v, const void* odgu_ptr_v, const void* odgut_ptr_v,
    int M, int I, float inv_denom, float softcap, float inv_softcap
) {
    alignas(16) __shared__ float smem_col[2][8][128];
    const __nv_bfloat16* d_act_ptr = reinterpret_cast<const __nv_bfloat16*>(d_act_ptr_v);
    const __nv_bfloat16* gu_ptr = reinterpret_cast<const __nv_bfloat16*>(gu_ptr_v);
    float* odgu_ptr = reinterpret_cast<float*>(const_cast<void*>(odgu_ptr_v));
    float* odgut_ptr = reinterpret_cast<float*>(const_cast<void*>(odgut_ptr_v));

    int tid = static_cast<int>(threadIdx.x);
    int tx = tid & 15;
    int ty = tid >> 4;
    int i0 = static_cast<int>(blockIdx.x) * 128;
    int col_off = i0 + tx * 8;
    int K = 2 * I;
    __nv_bfloat162 cm_dg2[4], cm_du2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        cm_dg2[i] = __floats2bfloat162_rn(0.0f, 0.0f);
        cm_du2[i] = __floats2bfloat162_rn(0.0f, 0.0f);
    }

    int m_blks = M >> 7;
    for (int m_blk = static_cast<int>(blockIdx.y); m_blk < m_blks; m_blk += static_cast<int>(gridDim.y)) {
        int m0 = m_blk * 128;
        #pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            int row = m0 + step * 16 + ty;
            uint4 ld_dy = *reinterpret_cast<const uint4*>(d_act_ptr + static_cast<size_t>(row) * I + col_off);
            const __nv_bfloat16* gp = gu_ptr + static_cast<size_t>(row) * K + col_off;
            uint4 ld_g = *reinterpret_cast<const uint4*>(gp);
            uint4 ld_u = *reinterpret_cast<const uint4*>(gp + I);
            const __nv_bfloat162* pdy = reinterpret_cast<const __nv_bfloat162*>(&ld_dy);
            const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&ld_g);
            const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ld_u);
            __nv_bfloat162 rmax2 = __floats2bfloat162_rn(0.0f, 0.0f);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __nv_bfloat162 bdg, bdu;
                d_bwd_swiglu2<HAS_SOFTCAP>(
                    __bfloat1622float2(pdy[p]), __bfloat1622float2(pg[p]), __bfloat1622float2(pu[p]),
                    softcap, inv_softcap, bdg, bdu
                );
                __nv_bfloat162 ag = __habs2(bdg);
                __nv_bfloat162 au = __habs2(bdu);
                cm_dg2[p] = __hmax2(cm_dg2[p], ag);
                cm_du2[p] = __hmax2(cm_du2[p], au);
                rmax2 = __hmax2(rmax2, __hmax2(ag, au));
            }
            float2 rfp = __bfloat1622float2(rmax2);
            float rmax = fmaxf(rfp.x, rfp.y);
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, d));
            }
            if (tx == 0) {
                float rval = fmaxf(rmax * inv_denom, 1e-24f);
                atomicMax(reinterpret_cast<unsigned int*>(&odgu_ptr[row]), __float_as_uint(rval));
            }
        }
    }
    float cm_dg[8], cm_du[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fdg = __bfloat1622float2(cm_dg2[p]);
        float2 fdu = __bfloat1622float2(cm_du2[p]);
        cm_dg[2 * p + 0] = fmaxf(fdg.x, __shfl_xor_sync(0xFFFFFFFFu, fdg.x, 16));
        cm_dg[2 * p + 1] = fmaxf(fdg.y, __shfl_xor_sync(0xFFFFFFFFu, fdg.y, 16));
        cm_du[2 * p + 0] = fmaxf(fdu.x, __shfl_xor_sync(0xFFFFFFFFu, fdu.x, 16));
        cm_du[2 * p + 1] = fmaxf(fdu.y, __shfl_xor_sync(0xFFFFFFFFu, fdu.y, 16));
    }
    if ((ty & 1) == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_col[0][ty >> 1][tx * 8 + i] = cm_dg[i];
            smem_col[1][ty >> 1][tx * 8 + i] = cm_du[i];
        }
    }
    __syncthreads();
    int half = tid >> 7;
    int col_in_tile = tid & 127;
    float cmax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) cmax = fmaxf(cmax, smem_col[half][r][col_in_tile]);
    float val = fmaxf(cmax * inv_denom, 1e-24f);
    int col_out = (half == 0 ? 0 : I) + i0 + col_in_tile;
    atomicMax(reinterpret_cast<unsigned int*>(&odgut_ptr[col_out]), __float_as_uint(val));
}

template <bool HAS_SOFTCAP>
__device__ __forceinline__ void d_swiglu_bwd_pair16(
    const __nv_bfloat16* __restrict__ d_act_ptr,
    const __nv_bfloat16* __restrict__ gu_ptr,
    int row, int i0, int col_in_tile, int I, int K,
    float softcap, float inv_softcap,
    uint4& dg0, uint4& dg1, uint4& du0, uint4& du1
) {
    const __nv_bfloat16* dyp = d_act_ptr + static_cast<size_t>(row) * I + i0 + col_in_tile;
    const __nv_bfloat16* gp = gu_ptr + static_cast<size_t>(row) * K + i0 + col_in_tile;
    uint4 dy0 = *reinterpret_cast<const uint4*>(dyp);
    uint4 dy1 = *reinterpret_cast<const uint4*>(dyp + 8);
    uint4 g0 = *reinterpret_cast<const uint4*>(gp);
    uint4 g1 = *reinterpret_cast<const uint4*>(gp + 8);
    uint4 u0 = *reinterpret_cast<const uint4*>(gp + I);
    uint4 u1 = *reinterpret_cast<const uint4*>(gp + I + 8);
    const __nv_bfloat162* pdy0 = reinterpret_cast<const __nv_bfloat162*>(&dy0);
    const __nv_bfloat162* pdy1 = reinterpret_cast<const __nv_bfloat162*>(&dy1);
    const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    __nv_bfloat162* pdg0 = reinterpret_cast<__nv_bfloat162*>(&dg0);
    __nv_bfloat162* pdg1 = reinterpret_cast<__nv_bfloat162*>(&dg1);
    __nv_bfloat162* pdu0 = reinterpret_cast<__nv_bfloat162*>(&du0);
    __nv_bfloat162* pdu1 = reinterpret_cast<__nv_bfloat162*>(&du1);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        d_bwd_swiglu2<HAS_SOFTCAP>(
            __bfloat1622float2(pdy0[p]), __bfloat1622float2(pg0[p]), __bfloat1622float2(pu0[p]),
            softcap, inv_softcap, pdg0[p], pdu0[p]
        );
        d_bwd_swiglu2<HAS_SOFTCAP>(
            __bfloat1622float2(pdy1[p]), __bfloat1622float2(pg1[p]), __bfloat1622float2(pu1[p]),
            softcap, inv_softcap, pdg1[p], pdu1[p]
        );
    }
}

template <bool USE_4OVER6, bool USE_SR, bool STAGE_SF_SMEM = false>
__device__ __forceinline__ void d_quant_store_row16_nvfp4(
    uint4 ld0, uint4 ld1, float inv_outer_r,
    int row, int r_local, int half_k_tile, int k_chunk, int g,
    int chunks_per_row, int K, uint32_t s_row,
    uint8_t* __restrict__ yq_u8_ptr, uint32_t* __restrict__ sf_y_ptr,
    uint32_t* smem_sf_y = nullptr
) {
    float raw_v[16];
    float dummy = 0.0f;
    d_unpack_uint4_x2_to_f16(ld0, ld1, raw_v, dummy);
    uint2 q8;
    uint32_t rng_r = static_cast<uint32_t>(row * chunks_per_row + k_chunk);
    uint8_t best_sf = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
        raw_v, inv_outer_r, rng_r, g, s_row, q8
    );
    *reinterpret_cast<uint2*>(yq_u8_ptr + static_cast<size_t>(row) * (K >> 1) + k_chunk * 32 + g * 8) = q8;

    uint32_t sf_packed = static_cast<uint32_t>(best_sf) << (g * 8);
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 1);
    sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
    if (g == 0) {
        if constexpr (STAGE_SF_SMEM) {
            smem_sf_y[(half_k_tile << 7) | ((r_local & 31) << 2) | (r_local >> 5)] = sf_packed;
        } else {
            int m_tile = row >> 7;
            int r_in_128 = row & 127;
            int utccp_idx = (m_tile * chunks_per_row + k_chunk) * 128 + ((r_in_128 & 31) * 4 + (r_in_128 >> 5));
            sf_y_ptr[utccp_idx] = sf_packed;
        }
    }
}

template <bool USE_4OVER6, bool USE_SR>
__device__ __forceinline__ void d_quant_store_col128_nvfp4(
    const __nv_bfloat16* smem_tile, uint8_t* smem_reuse,
    const float* __restrict__ outer_col_ptr,
    uint8_t* __restrict__ yt_u8_ptr, uint32_t* __restrict__ sf_yt_ptr,
    int m_blk, int k_blk, int M, uint32_t s_col, int tx
) {
    int hm = tx >> 7;
    int col = tx & 127;
    int k0 = k_blk * 128;
    int gk = k0 + col;
    float inv_outer_c = d_fast_rcp(fmaxf(outer_col_ptr[gk], 1e-30f));
    int chunks_per_krow = M >> 6;
    int m_chunk = (m_blk << 1) + hm;
    uint32_t rng_c = static_cast<uint32_t>(gk * chunks_per_krow + m_chunk);
    uint2 q_arr[4];
    uint32_t sf_hm = 0u;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        float raw_v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            raw_v[i] = __bfloat162float(smem_tile[(hm * 64 + cg * 16 + i) * 136 + col]);
        }
        uint8_t sf_u8 = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
            raw_v, inv_outer_c, rng_c, cg, s_col, q_arr[cg]
        );
        sf_hm |= static_cast<uint32_t>(sf_u8) << (cg * 8);
    }
    __syncthreads();

    uint4* smem_out_u4 = reinterpret_cast<uint4*>(smem_reuse);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(smem_reuse + 8192);
    smem_out_u4[(col << 2) | ((hm * 2 + 0) ^ (col & 3))] = make_uint4(q_arr[0].x, q_arr[0].y, q_arr[1].x, q_arr[1].y);
    smem_out_u4[(col << 2) | ((hm * 2 + 1) ^ (col & 3))] = make_uint4(q_arr[2].x, q_arr[2].y, q_arr[3].x, q_arr[3].y);
    smem_sf[hm * 128 + col] = sf_hm;
    __syncthreads();

    int half_m = M >> 1;
    int c4 = tx & 3;
    int r_base_out = tx >> 2;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int r = r_base_out + (w << 6);
        reinterpret_cast<uint4*>(yt_u8_ptr + static_cast<size_t>(k0 + r) * half_m + m_blk * 64)[c4] =
            smem_out_u4[(r << 2) | (c4 ^ (r & 3))];
    }
    int u_idx = tx & 127;
    int src_r = (u_idx & 3) * 32 + (u_idx >> 2);
    int sf_base = (k_blk * chunks_per_krow + (m_blk << 1)) * 128;
    sf_yt_ptr[sf_base + hm * 128 + u_idx] = smem_sf[hm * 128 + src_r];
}

template <bool USE_4OVER6, bool USE_SR>
__device__ __forceinline__ void d_quantize_nvfp4_dual_256(
    const void* x_ptr_v, const void* outer_row_ptr_v, const void* outer_col_ptr_v,
    const void* yq_u8_ptr_v, const void* sf_y_ptr_v, const void* yt_u8_ptr_v, const void* sf_yt_ptr_v,
    int M, int K, uint32_t s_row, uint32_t s_col
) {
    alignas(16) __shared__ uint8_t smem_buf[34816];
    alignas(16) __shared__ uint32_t smem_sf_y[256];
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_ptr_v);
    const float* outer_row_ptr = reinterpret_cast<const float*>(outer_row_ptr_v);
    const float* outer_col_ptr = reinterpret_cast<const float*>(outer_col_ptr_v);
    uint8_t* yq_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(yq_u8_ptr_v));
    uint32_t* sf_y_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_y_ptr_v));
    uint8_t* yt_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(yt_u8_ptr_v));
    uint32_t* sf_yt_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_yt_ptr_v));

    int k_blk = static_cast<int>(blockIdx.x);
    int m_blk = static_cast<int>(blockIdx.y);
    int tx = static_cast<int>(threadIdx.x);
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_buf);

    int m0 = m_blk * 128;
    int k0 = k_blk * 128;
    int g = tx & 3;
    int half_k_tile = (tx >> 2) & 1;
    int r_base = tx >> 3;
    int col_in_tile = (tx & 7) * 16;
    int chunks_per_row = K >> 6;
    int k_chunk = (k_blk << 1) + half_k_tile;

    #pragma unroll
    for (int p_row = 0; p_row < 128; p_row += 32) {
        int r_local = p_row + r_base;
        int row = m0 + r_local;
        const __nv_bfloat16* src = x_ptr + static_cast<size_t>(row) * K + k0 + col_in_tile;
        uint4 ld0 = *reinterpret_cast<const uint4*>(src);
        uint4 ld1 = *reinterpret_cast<const uint4*>(src + 8);
        __nv_bfloat16* dst_sm = smem_bf16 + r_local * 136 + col_in_tile;
        *reinterpret_cast<uint4*>(dst_sm) = ld0;
        *reinterpret_cast<uint4*>(dst_sm + 8) = ld1;

        float inv_outer_r = d_fast_rcp(fmaxf(outer_row_ptr[row], 1e-30f));
        d_quant_store_row16_nvfp4<USE_4OVER6, USE_SR, true>(
            ld0, ld1, inv_outer_r, row, r_local, half_k_tile, k_chunk, g,
            chunks_per_row, K, s_row, yq_u8_ptr, sf_y_ptr, smem_sf_y
        );
    }
    __syncthreads();
    sf_y_ptr[(m_blk * chunks_per_row + (k_blk << 1)) * 128 + tx] = smem_sf_y[tx];

    d_quant_store_col128_nvfp4<USE_4OVER6, USE_SR>(
        smem_bf16, smem_buf, outer_col_ptr, yt_u8_ptr, sf_yt_ptr,
        m_blk, k_blk, M, s_col, tx
    );
}

template <bool USE_4OVER6, bool USE_SR, bool HAS_SOFTCAP>
__device__ __forceinline__ void d_swiglu_bwd_quantize_nvfp4_dual_64x128(
    const void* d_act_ptr_v, const void* gu_ptr_v,
    const void* odgu_ptr_v, const void* odgut_ptr_v,
    const void* yq_u8_ptr_v, const void* sf_y_ptr_v, const void* yt_u8_ptr_v, const void* sf_yt_ptr_v,
    int M, int I, uint32_t s_row, uint32_t s_col, float softcap, float inv_softcap
) {
    alignas(16) __shared__ uint8_t smem_buf[34816];
    const __nv_bfloat16* d_act_ptr = reinterpret_cast<const __nv_bfloat16*>(d_act_ptr_v);
    const __nv_bfloat16* gu_ptr = reinterpret_cast<const __nv_bfloat16*>(gu_ptr_v);
    const float* odgu_ptr = reinterpret_cast<const float*>(odgu_ptr_v);
    const float* odgut_ptr = reinterpret_cast<const float*>(odgut_ptr_v);
    uint8_t* yq_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(yq_u8_ptr_v));
    uint32_t* sf_y_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_y_ptr_v));
    uint8_t* yt_u8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(yt_u8_ptr_v));
    uint32_t* sf_yt_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sf_yt_ptr_v));

    __nv_bfloat16* smem_dg = reinterpret_cast<__nv_bfloat16*>(smem_buf);
    __nv_bfloat16* smem_du = reinterpret_cast<__nv_bfloat16*>(smem_buf + 17408);

    int m_chunk = static_cast<int>(blockIdx.x);
    int i_blk = static_cast<int>(blockIdx.y);
    int tx = static_cast<int>(threadIdx.x);
    int m0 = m_chunk * 64;
    int i0 = i_blk * 128;
    int K = 2 * I;
    int half_i_blks = I >> 7;
    int g = tx & 3;
    int half_tile = (tx >> 2) & 1;
    int r_base = tx >> 3;
    int col_in_tile = (tx & 7) * 16;
    int chunks_per_row = K >> 6;
    int k_chunk_dg = (i_blk << 1) + half_tile;
    int k_chunk_du = ((half_i_blks + i_blk) << 1) + half_tile;

    #pragma unroll
    for (int p_row = 0; p_row < 64; p_row += 32) {
        int r_local = p_row + r_base;
        int row = m0 + r_local;
        uint4 dg0, dg1, du0, du1;
        d_swiglu_bwd_pair16<HAS_SOFTCAP>(
            d_act_ptr, gu_ptr, row, i0, col_in_tile, I, K, softcap, inv_softcap, dg0, dg1, du0, du1
        );
        __nv_bfloat16* dst_dg = smem_dg + r_local * 136 + col_in_tile;
        __nv_bfloat16* dst_du = smem_du + r_local * 136 + col_in_tile;
        *reinterpret_cast<uint4*>(dst_dg) = dg0;
        *reinterpret_cast<uint4*>(dst_dg + 8) = dg1;
        *reinterpret_cast<uint4*>(dst_du) = du0;
        *reinterpret_cast<uint4*>(dst_du + 8) = du1;

        float inv_outer_r = d_fast_rcp(fmaxf(odgu_ptr[row], 1e-30f));
        d_quant_store_row16_nvfp4<USE_4OVER6, USE_SR>(
            dg0, dg1, inv_outer_r, row, r_local, m_chunk >> 1, k_chunk_dg, g,
            chunks_per_row, K, s_row, yq_u8_ptr, sf_y_ptr
        );
        d_quant_store_row16_nvfp4<USE_4OVER6, USE_SR>(
            du0, du1, inv_outer_r, row, r_local, m_chunk >> 1, k_chunk_du, g,
            chunks_per_row, K, s_row, yq_u8_ptr, sf_y_ptr
        );
    }
    __syncthreads();

    int panel = tx >> 7;
    int col = tx & 127;
    int k_blk_out = (panel == 0) ? i_blk : (half_i_blks + i_blk);
    int gk = k_blk_out * 128 + col;
    float inv_outer_c = d_fast_rcp(fmaxf(odgut_ptr[gk], 1e-30f));
    int chunks_per_krow = M >> 6;
    uint32_t rng_c = static_cast<uint32_t>(gk * chunks_per_krow + m_chunk);
    const __nv_bfloat16* src_smem = (panel == 0) ? smem_dg : smem_du;
    uint2 q_arr[4];
    uint32_t sf_hm = 0u;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        float raw_v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            raw_v[i] = __bfloat162float(src_smem[(cg * 16 + i) * 136 + col]);
        }
        uint8_t sf_u8 = d_quant_group16_nvfp4<USE_4OVER6, USE_SR>(
            raw_v, inv_outer_c, rng_c, cg, s_col, q_arr[cg]
        );
        sf_hm |= static_cast<uint32_t>(sf_u8) << (cg * 8);
    }
    __syncthreads();

    uint4* smem_out_u4 = reinterpret_cast<uint4*>(smem_buf);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(smem_buf + 8192);
    int swz_w = (col >> 2) & 1;
    smem_out_u4[(panel << 8) | (col << 1) | (0 ^ swz_w)] = make_uint4(q_arr[0].x, q_arr[0].y, q_arr[1].x, q_arr[1].y);
    smem_out_u4[(panel << 8) | (col << 1) | (1 ^ swz_w)] = make_uint4(q_arr[2].x, q_arr[2].y, q_arr[3].x, q_arr[3].y);
    smem_sf[panel * 128 + col] = sf_hm;
    __syncthreads();

    int half_m = M >> 1;
    int c2 = tx & 1;
    int r128 = tx >> 1;
    int r_swz = (r128 << 1) | (c2 ^ ((r128 >> 2) & 1));
    reinterpret_cast<uint4*>(yt_u8_ptr + static_cast<size_t>(i0 + r128) * half_m + m_chunk * 32)[c2] =
        smem_out_u4[r_swz];
    reinterpret_cast<uint4*>(yt_u8_ptr + static_cast<size_t>(I + i0 + r128) * half_m + m_chunk * 32)[c2] =
        smem_out_u4[256 | r_swz];
    int src_r = (col & 3) * 32 + (col >> 2);
    sf_yt_ptr[(k_blk_out * chunks_per_krow + m_chunk) * 128 + col] = smem_sf[panel * 128 + src_r];
}

} // namespace archlab_quant
"""


def _bool_str(val: int | bool) -> str:
    return "true" if val else "false"


@tilelang.jit(out_idx=[2, 3, 4], pass_configs=_FAST_MATH)
def _tl_nvfp4_subwarp16_k(
    K: int, iters: int, fused_swiglu: int, use_4over6: int, use_sr: int, has_softcap: int, softcap: float
):
    M = T.dynamic("M")
    in_cols = 2 * K if fused_swiglu else K
    sf_chunks = K // 256
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        X: T.Tensor((M, in_cols), "bfloat16"),
        seed: T.uint32,
        Xq: T.Tensor((M, K // 2), "uint8"),
        SF: T.Tensor(((M // 128) * sf_chunks, 4, 128), "uint32"),
        Outer: T.Tensor((M,), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, 8), threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_quantize_nvfp4_subwarp16<"
                    f"{iters}, {_bool_str(fused_swiglu)}, {_bool_str(use_4over6)}, "
                    f"{_bool_str(use_sr)}, {_bool_str(has_softcap)}>"
                ),
                X.data, Xq.data, SF.data, Outer.data,
                M, K, seed, float(softcap), float(inv_cap),
            )

    return main


@tilelang.jit(out_idx=[2, 3, 4], pass_configs=_FAST_MATH)
def _tl_nvfp4_warp32_k(
    K: int, k_tiles256: int, fused_swiglu: int, use_4over6: int, use_sr: int, has_softcap: int, softcap: float
):
    M = T.dynamic("M")
    in_cols = 2 * K if fused_swiglu else K
    sf_chunks = K // 256
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        X: T.Tensor((M, in_cols), "bfloat16"),
        seed: T.uint32,
        Xq: T.Tensor((M, K // 2), "uint8"),
        SF: T.Tensor(((M // 128) * sf_chunks, 4, 128), "uint32"),
        Outer: T.Tensor((M,), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, 4), threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_quantize_nvfp4_warp32<"
                    f"{k_tiles256}, {_bool_str(fused_swiglu)}, {_bool_str(use_4over6)}, "
                    f"{_bool_str(use_sr)}, {_bool_str(has_softcap)}>"
                ),
                X.data, Xq.data, SF.data, Outer.data,
                M, K, seed, float(softcap), float(inv_cap),
            )

    return main


@tilelang.jit(out_idx=[2, 3, 4], pass_configs=_FAST_MATH)
def _tl_nvfp4_2row_k(
    K: int, iters: int, fused_swiglu: int, use_4over6: int, use_sr: int, has_softcap: int, softcap: float
):
    M = T.dynamic("M")
    in_cols = 2 * K if fused_swiglu else K
    sf_chunks = K // 256
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        X: T.Tensor((M, in_cols), "bfloat16"),
        seed: T.uint32,
        Xq: T.Tensor((M, K // 2), "uint8"),
        SF: T.Tensor(((M // 128) * sf_chunks, 4, 128), "uint32"),
        Outer: T.Tensor((M,), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, 2), threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_quantize_nvfp4_2row<"
                    f"{iters}, {_bool_str(fused_swiglu)}, {_bool_str(use_4over6)}, "
                    f"{_bool_str(use_sr)}, {_bool_str(has_softcap)}>"
                ),
                X.data, Xq.data, SF.data, Outer.data,
                M, K, seed, float(softcap), float(inv_cap),
            )

    return main


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_row_amax_abs_k(K: int, inv_denom: float):
    M = T.dynamic("M")

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), Outer: T.Tensor((M,), "float32")):
        with T.Kernel(M, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern("void", "archlab_quant::d_row_amax_abs", X.data, Outer.data, K, float(inv_denom))

    return main


@tilelang.jit(out_idx=[3, 4], pass_configs=_FAST_MATH)
def _tl_nvfp4_chunk_k(K: int, use_4over6: int, use_sr: int):
    M = T.dynamic("M")
    sf_chunks = K // 256

    @T.prim_func
    def main(
        X: T.Tensor((M, K), "bfloat16"),
        Outer: T.Tensor((M,), "float32"),
        seed: T.uint32,
        Xq: T.Tensor((M, K // 2), "uint8"),
        SF: T.Tensor(((M // 128) * sf_chunks, 4, 128), "uint32"),
    ):
        with T.Kernel(K // 64, M // 128, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                f"archlab_quant::d_quantize_nvfp4_chunk<{_bool_str(use_4over6)}, {_bool_str(use_sr)}>",
                X.data, Xq.data, SF.data, Outer.data, M, K, seed,
            )

    return main


def _quantize_nvfp4_impl(
    x: torch.Tensor,
    *,
    fused_swiglu: bool = False,
    use_4over6: bool = True,
    use_sr: bool = False,
    seed: int = 0,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = int(x.shape[0])
    k = (int(x.shape[1]) // 2) if fused_swiglu else int(x.shape[1])
    assert m % 128 == 0 and k % 256 == 0, f"expected M%128==0 and K%256==0, got ({m}, {k})"
    has_cap = int(fused_swiglu and softcap > 0.0)
    cap_val = float(softcap) if has_cap else 0.0
    u46 = int(bool(use_4over6))
    usr = int(bool(use_sr))
    s32 = int(seed) & 0xFFFFFFFF
    x_c = x.contiguous()
    fsw = int(bool(fused_swiglu))
    if k <= 2048:
        return _tl_nvfp4_subwarp16_k(k, k // 256, fsw, u46, usr, has_cap, cap_val)(x_c, s32)
    if k <= 4096:
        return _tl_nvfp4_warp32_k(k, k // 256, fsw, u46, usr, has_cap, cap_val)(x_c, s32)
    if k <= 8192:
        iters = (k + 2047) // 2048
        return _tl_nvfp4_2row_k(k, iters, fsw, u46, usr, has_cap, cap_val)(x_c, s32)
    if fused_swiglu:
        raise ValueError(f"fused SwiGLU NVFP4 quantizer requires I <= 8192, got {k}")
    inv_denom = (1.0 / (6.0 * 256.0)) if use_4over6 else (1.0 / (6.0 * 448.0))
    outer = _tl_row_amax_abs_k(k, inv_denom)(x_c)
    xq, sf = _tl_nvfp4_chunk_k(k, u46, usr)(x_c, outer, s32)
    return xq, sf, outer


@tilelang.jit(out_idx=[2, 3], pass_configs=_FAST_MATH)
def _tl_mxfp8_direct_k(K: int, fused_swiglu: int, use_sr: int, has_softcap: int, softcap: float):
    M = T.dynamic("M")
    in_cols = 2 * K if fused_swiglu else K
    sf_chunks = K // 256
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        X: T.Tensor((M, in_cols), "bfloat16"),
        seed: T.uint32,
        Xq: T.Tensor((M, K), "float8_e4m3fn"),
        SF: T.Tensor(((M // 128) * sf_chunks, 2, 128), "uint32"),
    ):
        with T.Kernel(K // 128, M // 32, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                f"archlab_quant::d_quantize_mxfp8_direct<{_bool_str(fused_swiglu)}, {_bool_str(has_softcap)}>",
                X.data, Xq.data, SF.data, M, K, use_sr, seed, float(softcap), float(inv_cap),
            )

    return main


def _quantize_mxfp8_impl(
    x: torch.Tensor,
    *,
    fused_swiglu: bool = False,
    use_sr: bool = False,
    seed: int = 0,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = int(x.shape[0])
    k = (int(x.shape[1]) // 2) if fused_swiglu else int(x.shape[1])
    assert m % 128 == 0 and k % 256 == 0, f"expected M%128==0 and K%256==0, got ({m}, {k})"
    has_cap = int(fused_swiglu and softcap > 0.0)
    cap_val = float(softcap) if has_cap else 0.0
    return _tl_mxfp8_direct_k(k, int(bool(fused_swiglu)), int(bool(use_sr)), has_cap, cap_val)(
        x.contiguous(), int(seed) & 0xFFFFFFFF
    )


@tilelang.jit(out_idx=[2, 3], pass_configs=_FAST_MATH)
def _tl_mxfp8_transpose_k(K: int, use_sr: int):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        X: T.Tensor((M, K), "bfloat16"),
        seed: T.uint32,
        XT: T.Tensor((K, M), "float8_e4m3fn"),
        SFT: T.Tensor(((K // 128) * (M // 256), 2, 128), "uint32"),
    ):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void", "archlab_quant::d_quantize_mxfp8_transpose",
                X.data, XT.data, SFT.data, M, K, use_sr, seed,
            )

    return main


@tilelang.jit(out_idx=[3, 4, 5, 6], pass_configs=_FAST_MATH)
def _tl_mxfp8_dual_k(K: int, use_sr: int):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        DY: T.Tensor((M, K), "bfloat16"),
        s_row: T.uint32,
        s_col: T.uint32,
        DYq: T.Tensor((M, K), "float8_e4m3fn"),
        SF_dy: T.Tensor(((M // 128) * (K // 256), 2, 128), "uint32"),
        DYt: T.Tensor((K, M), "float8_e4m3fn"),
        SF_dyt: T.Tensor(((K // 128) * (M // 256), 2, 128), "uint32"),
    ):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void", "archlab_quant::d_quantize_mxfp8_dual",
                DY.data, DYq.data, SF_dy.data, DYt.data, SF_dyt.data,
                M, K, use_sr, s_row, s_col,
            )

    return main


@tilelang.jit(out_idx=[4, 5], pass_configs=_FAST_MATH)
def _tl_nvfp4_to_mxfp8_sr_transpose_k(K: int, use_sr: int):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        Xq: T.Tensor((M, K // 2), "uint8"),
        SFx: T.Tensor(((M // 128) * (K // 256), 4, 128), "uint32"),
        OuterX: T.Tensor((M,), "float32"),
        seed: T.uint32,
        XT: T.Tensor((K, M), "float8_e4m3fn"),
        SFT: T.Tensor(((K // 128) * (M // 256), 2, 128), "uint32"),
    ):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void", "archlab_quant::d_nvfp4_to_mxfp8_sr_transpose",
                Xq.data, SFx.data, OuterX.data, XT.data, SFT.data,
                M, K, use_sr, seed,
            )

    return main


@tilelang.jit(out_idx=[2, 3], pass_configs=_FAST_MATH)
def _tl_mxfp8_to_mxfp8_transpose_k(K: int):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        Xq: T.Tensor((M, K), "float8_e4m3fn"),
        SFx: T.Tensor(((M // 128) * (K // 256), 2, 128), "uint32"),
        XT: T.Tensor((K, M), "float8_e4m3fn"),
        SFT: T.Tensor(((K // 128) * (M // 256), 2, 128), "uint32"),
    ):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void", "archlab_quant::d_mxfp8_to_mxfp8_transpose",
                Xq.data, SFx.data, XT.data, SFT.data, M, K,
            )

    return main


@tilelang.jit(out_idx=[4, 5, 6, 7], pass_configs=_FAST_MATH)
def _tl_swiglu_bwd_mxfp8_dual_k(inter_dim: int, use_sr: int, has_softcap: int, softcap: float):
    M = T.dynamic("M")
    K = 2 * inter_dim
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        DAct: T.Tensor((M, inter_dim), "bfloat16"),
        GU: T.Tensor((M, K), "bfloat16"),
        s_row: T.uint32,
        s_col: T.uint32,
        DGUq: T.Tensor((M, K), "float8_e4m3fn"),
        SF_dgu: T.Tensor(((M // 128) * (K // 256), 2, 128), "uint32"),
        DGUt: T.Tensor((K, M), "float8_e4m3fn"),
        SF_dgut: T.Tensor(((K // 128) * (M // 256), 2, 128), "uint32"),
    ):
        with T.Kernel(M // 128, inter_dim // 64, threads=128):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                f"archlab_quant::d_swiglu_bwd_quantize_mxfp8_dual<{_bool_str(has_softcap)}>",
                DAct.data, GU.data, DGUq.data, SF_dgu.data, DGUt.data, SF_dgut.data,
                M, inter_dim, use_sr, s_row, s_col, float(softcap), float(inv_cap),
            )

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_row_col_amax_bf16_k(K: int, max_blocks_m: int, inv_denom: float):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        X: T.Tensor((M, K), "bfloat16"),
        OuterRow: T.Tensor((M,), "float32"),
        OuterCol: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(K // 128, T.min(M // 128, max_blocks_m), threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void", "archlab_quant::d_row_col_amax_bf16",
                X.data, OuterRow.data, OuterCol.data, M, K, float(inv_denom),
            )

    return main


@tilelang.jit(out_idx=[5, 6, 7, 8], pass_configs=_FAST_MATH)
def _tl_nvfp4_dual_256_k(K: int, use_4over6: int, use_sr: int):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        X: T.Tensor((M, K), "bfloat16"),
        OuterRow: T.Tensor((M,), "float32"),
        OuterCol: T.Tensor((K,), "float32"),
        s_row: T.uint32,
        s_col: T.uint32,
        Yq: T.Tensor((M, K // 2), "uint8"),
        SF_y: T.Tensor(((M // 128) * (K // 256), 4, 128), "uint32"),
        Yt: T.Tensor((K, M // 2), "uint8"),
        SF_yt: T.Tensor(((K // 128) * (M // 256), 4, 128), "uint32"),
    ):
        with T.Kernel(K // 128, M // 128, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                f"archlab_quant::d_quantize_nvfp4_dual_256<{_bool_str(use_4over6)}, {_bool_str(use_sr)}>",
                X.data, OuterRow.data, OuterCol.data, Yq.data, SF_y.data, Yt.data, SF_yt.data,
                M, K, s_row, s_col,
            )

    return main


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_max_outer_fill_k(K: int, mult: float):
    M = T.dynamic("M")

    @T.prim_func
    def main(OuterX: T.Tensor((M,), "float32"), OuterOut: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=1024):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern("void", "archlab_quant::d_max_outer_fill", OuterX.data, OuterOut.data, M, K, float(mult))

    return main


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _tl_nvfp4_to_nvfp4_transpose_inline_k(K: int, use_4over6: int, use_sr: int, mult: float):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        Xq: T.Tensor((M, K // 2), "uint8"),
        SFx: T.Tensor(((M // 128) * (K // 256), 4, 128), "uint32"),
        OuterX: T.Tensor((M,), "float32"),
        OuterOut: T.Tensor((K,), "float32"),
        seed: T.uint32,
        XT: T.Tensor((K, M // 2), "uint8"),
        SFT: T.Tensor(((K // 128) * (M // 256), 4, 128), "uint32"),
    ):
        with T.Kernel(K // 128, M // 128, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_nvfp4_to_nvfp4_transpose_128x128<"
                    f"{_bool_str(use_4over6)}, {_bool_str(use_sr)}, true>"
                ),
                Xq.data, SFx.data, OuterX.data, XT.data, SFT.data, OuterOut.data,
                M, K, seed, float(mult),
            )

    return main


@tilelang.jit(out_idx=[5, 6], pass_configs=_FAST_MATH)
def _tl_nvfp4_to_nvfp4_transpose_ext_k(K: int, use_4over6: int, use_sr: int, mult: float):
    M = T.dynamic("M")

    @T.prim_func
    def main(
        Xq: T.Tensor((M, K // 2), "uint8"),
        SFx: T.Tensor(((M // 128) * (K // 256), 4, 128), "uint32"),
        OuterX: T.Tensor((M,), "float32"),
        OuterOut: T.Tensor((K,), "float32"),
        seed: T.uint32,
        XT: T.Tensor((K, M // 2), "uint8"),
        SFT: T.Tensor(((K // 128) * (M // 256), 4, 128), "uint32"),
    ):
        with T.Kernel(K // 128, M // 128, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_nvfp4_to_nvfp4_transpose_128x128<"
                    f"{_bool_str(use_4over6)}, {_bool_str(use_sr)}, false>"
                ),
                Xq.data, SFx.data, OuterX.data, XT.data, SFT.data, OuterOut.data,
                M, K, seed, float(mult),
            )

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_swiglu_bwd_row_col_amax_k(
    inter_dim: int, max_blocks_m: int, inv_denom: float, has_softcap: int, softcap: float
):
    M = T.dynamic("M")
    K = 2 * inter_dim
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        DAct: T.Tensor((M, inter_dim), "bfloat16"),
        GU: T.Tensor((M, K), "bfloat16"),
        ODGU: T.Tensor((M,), "float32"),
        ODGUT: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(inter_dim // 128, T.min(M // 128, max_blocks_m), threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                f"archlab_quant::d_swiglu_bwd_row_col_amax<{_bool_str(has_softcap)}>",
                DAct.data, GU.data, ODGU.data, ODGUT.data,
                M, inter_dim, float(inv_denom), float(softcap), float(inv_cap),
            )

    return main


@tilelang.jit(out_idx=[6, 7, 8, 9], pass_configs=_FAST_MATH)
def _tl_swiglu_bwd_nvfp4_dual_k(
    inter_dim: int, use_4over6: int, use_sr: int, has_softcap: int, softcap: float
):
    M = T.dynamic("M")
    K = 2 * inter_dim
    inv_cap = (1.0 / softcap) if (has_softcap and softcap > 0.0) else 0.0

    @T.prim_func
    def main(
        DAct: T.Tensor((M, inter_dim), "bfloat16"),
        GU: T.Tensor((M, K), "bfloat16"),
        ODGU: T.Tensor((M,), "float32"),
        ODGUT: T.Tensor((K,), "float32"),
        s_row: T.uint32,
        s_col: T.uint32,
        DGUq: T.Tensor((M, K // 2), "uint8"),
        SF_dgu: T.Tensor(((M // 128) * (K // 256), 4, 128), "uint32"),
        DGUt: T.Tensor((K, M // 2), "uint8"),
        SF_dgut: T.Tensor(((K // 128) * (M // 256), 4, 128), "uint32"),
    ):
        with T.Kernel(M // 64, inter_dim // 128, threads=256):
            T.import_source(QUANT_V5B_CUDA)
            T.call_extern(
                "void",
                (
                    f"archlab_quant::d_swiglu_bwd_quantize_nvfp4_dual_64x128<"
                    f"{_bool_str(use_4over6)}, {_bool_str(use_sr)}, {_bool_str(has_softcap)}>"
                ),
                DAct.data, GU.data, ODGU.data, ODGUT.data,
                DGUq.data, SF_dgu.data, DGUt.data, SF_dgut.data,
                M, inter_dim, s_row, s_col, float(softcap), float(inv_cap),
            )

    return main


def quantize_nvfp4_utccp(
    x: torch.Tensor,
    *,
    use_4over6: bool = True,
    use_sr: bool = False,
    seed: int = 0,
    active_m: torch.Tensor | None = None,
    outer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16 matrix into block-scaled UTCCP NVFP4 layout."""
    if active_m is None and outer is None:
        return _quantize_nvfp4_impl(x, fused_swiglu=False, use_4over6=use_4over6, use_sr=use_sr, seed=seed)
    m, k = int(x.shape[0]), int(x.shape[1])
    assert m % 128 == 0 and k % 256 == 0
    xc = x.contiguous()
    am = active_m if active_m is not None else _active_m_t(x.device, m)
    if outer is None:
        denom = (6.0 * 256.0) if use_4over6 else (6.0 * 448.0)
        outer = _tl_moe_row_amax_abs_k(m, k)(xc, am, 1.0 / denom)
    xq = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    sf = torch.empty(((m // 128) * (k // 256), 4, 128), device=x.device, dtype=torch.uint32)
    _tl_moe_quantize_nvfp4_utccp_k(m, k, 256, int(bool(use_4over6)), int(bool(use_sr)))(
        xc, outer, am, int(seed) & 0xFFFFFFFF, xq, sf
    )
    return xq, sf, outer


def quantize_mxfp8_utccp(
    x: torch.Tensor,
    *,
    use_sr: bool = False,
    seed: int = 0,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16 matrix into block-scaled UTCCP MXFP8 layout."""
    if active_m is None:
        return _quantize_mxfp8_impl(x, fused_swiglu=False, use_sr=use_sr, seed=seed)
    m, k = int(x.shape[0]), int(x.shape[1])
    assert m % 128 == 0 and k % 256 == 0
    xq = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(((m // 128) * (k // 256), 2, 128), device=x.device, dtype=torch.uint32)
    _tl_moe_bf16_to_mxfp8_utccp_k(m, k, int(bool(use_sr)))(x.contiguous(), active_m, int(seed) & 0xFFFFFFFF, xq, sf)
    return xq, sf


def quantize_mxfp8_transpose_utccp(
    x: torch.Tensor,
    *,
    use_sr: bool = False,
    seed: int = 0,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and transpose `[M, K]` BF16 matrix into `[K, M]` UTCCP MXFP8 layout."""
    m, k = int(x.shape[0]), int(x.shape[1])
    assert m % 256 == 0 and k % 256 == 0
    if active_m is None:
        return _tl_mxfp8_transpose_k(k, int(bool(use_sr)))(x.contiguous(), int(seed) & 0xFFFFFFFF)
    xt = torch.empty((k, m), device=x.device, dtype=torch.float8_e4m3fn)
    sft = torch.empty(((k // 128) * (m // 256), 2, 128), device=x.device, dtype=torch.uint32)
    _tl_moe_bf16_to_mxfp8_transpose_utccp_k(m, k, int(bool(use_sr)))(
        x.contiguous(), active_m, int(seed) & 0xFFFFFFFF, xt, sft
    )
    return xt, sft


def quantize_nvfp4_dual_utccp(
    x: torch.Tensor,
    *,
    use_4over6: bool = False,
    use_sr: bool = False,
    seed_row: int = 0,
    seed_col: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-read dual-quantize `[M, K]` BF16 matrix into row-major and transposed UTCCP NVFP4."""
    m, k = int(x.shape[0]), int(x.shape[1])
    assert m % 256 == 0 and k % 256 == 0
    inv_denom = (1.0 / (6.0 * 256.0)) if use_4over6 else (1.0 / (6.0 * 448.0))
    outer_buf = torch.zeros((m + k,), device=x.device, dtype=torch.float32)
    outer_row, outer_col = outer_buf.split([m, k])
    xc = x.contiguous()
    max_bm = max(1, 1184 // max(1, k // 128))
    _tl_row_col_amax_bf16_k(k, max_bm, inv_denom)(xc, outer_row, outer_col)
    yq, sf_y, yt, sf_yt = _tl_nvfp4_dual_256_k(k, int(bool(use_4over6)), int(bool(use_sr)))(
        xc, outer_row, outer_col, int(seed_row) & 0xFFFFFFFF, int(seed_col) & 0xFFFFFFFF
    )
    return yq, sf_y, outer_row, yt, sf_yt, outer_col


def quantize_mxfp8_dual_utccp(
    x: torch.Tensor,
    *,
    use_sr: bool = False,
    seed_row: int = 0,
    seed_col: int = 0,
    active_m: torch.Tensor | None = None,
    rng_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-read dual-quantize `[M, K]` BF16 matrix into row-major and transposed UTCCP MXFP8."""
    m, k = int(x.shape[0]), int(x.shape[1])
    assert m % 256 == 0 and k % 256 == 0
    if active_m is None:
        return _tl_mxfp8_dual_k(k, int(bool(use_sr)))(
            x.contiguous(), int(seed_row) & 0xFFFFFFFF, int(seed_col) & 0xFFFFFFFF
        )
    xq = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(((m // 128) * (k // 256), 2, 128), device=x.device, dtype=torch.uint32)
    xt = torch.empty((k, m), device=x.device, dtype=torch.float8_e4m3fn)
    sft = torch.empty(((k // 128) * (m // 256), 2, 128), device=x.device, dtype=torch.uint32)
    _tl_moe_bf16_to_mxfp8_dual_utccp_k(m, k, int(bool(use_sr)), m if rng_rows is None else rng_rows)(
        x.contiguous(), active_m, int(seed_row) & 0xFFFFFFFF, xq, sf, xt, sft
    )
    return xq, sf, xt, sft


def transcode_nvfp4_to_mxfp8_transpose_utccp(
    xq: torch.Tensor,
    sfx: torch.Tensor,
    outer_x: torch.Tensor,
    m: int,
    k: int,
    *,
    use_sr: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize saved NVFP4, transpose `[M, K] -> [K, M]`, and requantize to UTCCP MXFP8."""
    assert m % 256 == 0 and k % 256 == 0
    return _tl_nvfp4_to_mxfp8_sr_transpose_k(k, int(bool(use_sr)))(
        xq.contiguous(), sfx.contiguous(), outer_x.contiguous(), int(seed) & 0xFFFFFFFF
    )


def transcode_nvfp4_to_nvfp4_transpose_utccp(
    xq: torch.Tensor,
    sfx: torch.Tensor,
    outer_x: torch.Tensor,
    m: int,
    k: int,
    *,
    use_4over6: bool = False,
    use_sr: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize saved NVFP4, transpose `[M, K] -> [K, M]`, and requantize to UTCCP NVFP4."""
    assert m % 256 == 0 and k % 256 == 0
    mult = (448.0 / 256.0) if use_4over6 else 1.0
    xqc = xq.contiguous()
    sfxc = sfx.contiguous()
    oxc = outer_x.contiguous()
    s32 = int(seed) & 0xFFFFFFFF
    if m <= 8192 and (m % 4 == 0) and (oxc.data_ptr() % 16 == 0):
        outer_out = torch.empty((k,), device=xq.device, dtype=torch.float32)
        xt, sft = _tl_nvfp4_to_nvfp4_transpose_inline_k(
            k, int(bool(use_4over6)), int(bool(use_sr)), mult
        )(xqc, sfxc, oxc, outer_out, s32)
        return xt, sft, outer_out
    outer_out = _tl_max_outer_fill_k(k, mult)(oxc)
    xt, sft = _tl_nvfp4_to_nvfp4_transpose_ext_k(
        k, int(bool(use_4over6)), int(bool(use_sr)), mult
    )(xqc, sfxc, oxc, outer_out, s32)
    return xt, sft, outer_out


def transpose_mxfp8_utccp(
    xq: torch.Tensor, sfx: torch.Tensor, m: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose saved UTCCP MXFP8 tensor `[M, K] -> [K, M]` with column re-scaling."""
    assert m % 256 == 0 and k % 256 == 0
    return _tl_mxfp8_to_mxfp8_transpose_k(k)(xq.contiguous(), sfx.contiguous())


# ---------------------------------------------------------------------------
# QuantizedLinear & FusedQuantizedMLP (@torch.library.custom_op)
# ---------------------------------------------------------------------------

def _mlp_activation_ref(gate_up: torch.Tensor, softcap: float) -> torch.Tensor:
    g, u = gate_up.chunk(2, dim=-1)
    if softcap > 0.0:
        sg = softcap * torch.tanh(g.float() / softcap)
        su = softcap * torch.tanh(u.float() / softcap)
        return (sg * torch.sigmoid(g.float()) * su).to(gate_up.dtype)
    return (F.silu(g.float()).to(gate_up.dtype) * u).to(gate_up.dtype)


@torch.library.custom_op("archlab::quantized_linear_fwd", mutates_args=())
def _quantized_linear_fwd_op(
    x: torch.Tensor, weight: torch.Tensor, mode: str, use_4over6: bool, align_m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape_prefix = x.shape[:-1]
    k_orig = int(x.shape[-1])
    n_orig = int(weight.shape[0])
    x2d = x.reshape(-1, k_orig)
    m_orig = int(x2d.shape[0])
    am = 256 if int(align_m) >= 256 else 128
    mode_s = str(mode)
    use_4o6 = bool(use_4over6) and (mode_s == "nvfp4-4bit")
    use_cache = _WEIGHT_CACHE_ACTIVE and (am == 256) and not torch.compiler.is_compiling()
    x_ver = int(x._version)
    act_hit = (
        use_cache
        and (x is _ACT_QUANT_CACHE[0])
        and (x_ver == _ACT_QUANT_CACHE[1])
        and (_ACT_QUANT_CACHE[2] == mode_s)
        and (_ACT_QUANT_CACHE[3] == use_4o6)
    )
    wkey = ("lin_w", int(weight.data_ptr()), tuple(weight.shape), int(weight._version), _OPTIM_STEP_VERSION, mode_s, use_4o6) if use_cache else None
    cached = _WEIGHT_QUANT_CACHE.get(wkey) if wkey is not None else None
    if mode_s == "mxfp8":
        if act_hit:
            xq, sfx = _ACT_QUANT_CACHE[4]  # type: ignore[misc]
        else:
            xp, _, _ = _pad_2d(x2d, align_m=am, align_k=256)
            xq, sfx = quantize_mxfp8_utccp(xp, use_sr=False, seed=0)
            if use_cache:
                _ACT_QUANT_CACHE[:] = [x, x_ver, mode_s, use_4o6, (xq, sfx)]
        if cached is not None:
            wq, sfw = cached
        else:
            wp, _, _ = _pad_2d(weight, align_m=am, align_k=256)
            wq, sfw = quantize_mxfp8_utccp(wp, use_sr=False, seed=0)
            if wkey is not None:
                _WEIGHT_QUANT_CACHE[wkey] = (wq, sfw)
        yp = gemm_mxfp8(xq, wq, sfx, sfw)
        ox_dummy = torch.empty((1,), device=x.device, dtype=torch.float32)
        ow_dummy = torch.empty((1,), device=x.device, dtype=torch.float32)
        return yp[:m_orig, :n_orig].reshape(*shape_prefix, n_orig), xq, sfx, ox_dummy, wq, sfw, ow_dummy
    if act_hit:
        xq, sfx, ox = _ACT_QUANT_CACHE[4]  # type: ignore[misc]
    else:
        xp, _, _ = _pad_2d(x2d, align_m=am, align_k=256)
        xq, sfx, ox = quantize_nvfp4_utccp(xp, use_4over6=use_4o6, use_sr=False, seed=0)
        if use_cache:
            _ACT_QUANT_CACHE[:] = [x, x_ver, mode_s, use_4o6, (xq, sfx, ox)]
    if cached is not None:
        wq, sfw, ow = cached
    else:
        wp, _, _ = _pad_2d(weight, align_m=am, align_k=256)
        wq, sfw, ow = quantize_nvfp4_utccp(wp, use_4over6=False, use_sr=False, seed=0)
        if wkey is not None:
            _WEIGHT_QUANT_CACHE[wkey] = (wq, sfw, ow)
    yp = gemm_nvfp4(xq, wq, sfx, sfw, ox, ow)
    return yp[:m_orig, :n_orig].reshape(*shape_prefix, n_orig), xq, sfx, ox, wq, sfw, ow


@_quantized_linear_fwd_op.register_fake
def _quantized_linear_fwd_fake(x, weight, mode, use_4over6, align_m):
    k_orig = int(x.shape[-1])
    n_orig = int(weight.shape[0])
    m_orig = max(1, int(x.numel()) // max(1, k_orig))
    am = 256 if int(align_m) >= 256 else 128
    mp = ((m_orig + am - 1) // am) * am
    kp = ((k_orig + 255) // 256) * 256
    np_ = ((n_orig + am - 1) // am) * am
    y_fake = x.new_empty(*x.shape[:-1], n_orig)
    if mode == "mxfp8":
        xq = x.new_empty((mp, kp), dtype=torch.float8_e4m3fn)
        sfx = x.new_empty(((mp // 128) * (kp // 256), 2, 128), dtype=torch.uint32)
        wq = x.new_empty((np_, kp), dtype=torch.float8_e4m3fn)
        sfw = x.new_empty(((np_ // 128) * (kp // 256), 2, 128), dtype=torch.uint32)
        return y_fake, xq, sfx, x.new_empty((1,), dtype=torch.float32), wq, sfw, x.new_empty((1,), dtype=torch.float32)
    xq = x.new_empty((mp, kp // 2), dtype=torch.uint8)
    sfx = x.new_empty(((mp // 128) * (kp // 256), 4, 128), dtype=torch.uint32)
    ox = x.new_empty((mp,), dtype=torch.float32)
    wq = x.new_empty((np_, kp // 2), dtype=torch.uint8)
    sfw = x.new_empty(((np_ // 128) * (kp // 256), 4, 128), dtype=torch.uint32)
    ow = x.new_empty((np_,), dtype=torch.float32)
    return y_fake, xq, sfx, ox, wq, sfw, ow


@torch.library.custom_op("archlab::quantized_linear_bwd", mutates_args=())
def _quantized_linear_bwd_op(
    dy: torch.Tensor,
    xq: torch.Tensor,
    sfx: torch.Tensor,
    ox: torch.Tensor,
    wq: torch.Tensor,
    sfw: torch.Tensor,
    ow: torch.Tensor,
    m_orig: int,
    n_orig: int,
    k_orig: int,
    mode: str,
    use_sr: bool,
    use_4over6: bool,
    nvfp4_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    mp = int(xq.shape[0])
    np_ = int(wq.shape[0])
    kp = int(xq.shape[1]) if mode == "mxfp8" else int(xq.shape[1]) * 2
    dy2d = dy.contiguous().reshape(m_orig, n_orig).to(torch.bfloat16)
    dyp, _, _ = _pad_2d(dy2d, align_m=256, align_k=256)

    use_cache = _WEIGHT_CACHE_ACTIVE and not torch.compiler.is_compiling()
    mode_s = str(mode)
    wtkey = (
        "lin_wt",
        int(wq.data_ptr()),
        int(sfw.data_ptr()),
        _OPTIM_STEP_VERSION,
        mode_s,
        bool(use_sr),
        bool(use_4over6),
        bool(nvfp4_bwd),
    ) if use_cache else None
    wcached = _WEIGHT_QUANT_CACHE.get(wtkey) if wtkey is not None else None

    if mode_s == "mxfp8" or (mode_s != "nvfp4-naive" and not nvfp4_bwd):
        sr_flag = False if mode_s == "mxfp8" else bool(use_sr)
        s1 = _next_philox_seed() if sr_flag else 0
        s2 = _next_philox_seed() if sr_flag else 0
        s3 = _next_philox_seed() if sr_flag else 0
        s4 = _next_philox_seed() if sr_flag else 0
        dyq, sf_dy, dyt, sf_dyt = quantize_mxfp8_dual_utccp(dyp, use_sr=sr_flag, seed_row=s1, seed_col=s3)
        if wcached is not None:
            wtq, sf_wt = wcached
        else:
            if mode_s == "mxfp8":
                wtq, sf_wt = transpose_mxfp8_utccp(wq, sfw, np_, kp)
            else:
                wtq, sf_wt = transcode_nvfp4_to_mxfp8_transpose_utccp(wq, sfw, ow, np_, kp, use_sr=sr_flag, seed=s2)
            if wtkey is not None:
                _WEIGHT_QUANT_CACHE[wtkey] = (wtq, sf_wt)
        dxp = gemm_mxfp8(dyq, wtq, sf_dy, sf_wt)
        del dyq, sf_dy
        if mode_s == "mxfp8":
            xtq, sf_xt = transpose_mxfp8_utccp(xq, sfx, mp, kp)
        else:
            xtq, sf_xt = transcode_nvfp4_to_mxfp8_transpose_utccp(xq, sfx, ox, mp, kp, use_sr=sr_flag, seed=s4)
        dwp = gemm_mxfp8(dyt, xtq, sf_dyt, sf_xt)
        return dxp[:m_orig, :k_orig].reshape(*dy.shape[:-1], k_orig), dwp[:n_orig, :k_orig]

    sr_nv = bool(use_sr) if mode_s != "nvfp4-naive" else False
    s1 = _next_philox_seed() if sr_nv else 0
    s2 = _next_philox_seed() if sr_nv else 0
    s3 = _next_philox_seed() if sr_nv else 0
    s4 = _next_philox_seed() if sr_nv else 0

    dyq, sf_dy, ody, dytq, sf_dyt, odyt = quantize_nvfp4_dual_utccp(
        dyp, use_4over6=False, use_sr=sr_nv, seed_row=s1, seed_col=s3
    )
    if wcached is not None:
        wtq, sf_wt, owt = wcached
    else:
        wtq, sf_wt, owt = transcode_nvfp4_to_nvfp4_transpose_utccp(
            wq, sfw, ow, np_, kp, use_4over6=False, use_sr=sr_nv, seed=s2
        )
        if wtkey is not None:
            _WEIGHT_QUANT_CACHE[wtkey] = (wtq, sf_wt, owt)
    dxp = gemm_nvfp4(dyq, wtq, sf_dy, sf_wt, ody, owt)
    del dyq, sf_dy, ody
    xtq, sf_xt, oxt = transcode_nvfp4_to_nvfp4_transpose_utccp(
        xq, sfx, ox, mp, kp, use_4over6=False, use_sr=sr_nv, seed=s4
    )
    dwp = gemm_nvfp4(dytq, xtq, sf_dyt, sf_xt, odyt, oxt)
    return dxp[:m_orig, :k_orig].reshape(*dy.shape[:-1], k_orig), dwp[:n_orig, :k_orig]


@_quantized_linear_bwd_op.register_fake
def _quantized_linear_bwd_fake(
    dy, xq, sfx, ox, wq, sfw, ow, m_orig, n_orig, k_orig, mode, use_sr, use_4over6, nvfp4_bwd
):
    return (
        dy.new_empty(*dy.shape[:-1], k_orig, dtype=torch.bfloat16),
        dy.new_empty((n_orig, k_orig), dtype=torch.bfloat16),
    )


@torch.library.custom_op("archlab::quantized_linear_wrap", mutates_args=())
def _quantized_linear_wrap_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    mode: str,
    use_sr: bool,
    use_4over6: bool,
    nvfp4_bwd: bool,
    align_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _quantized_linear_fwd_op(x, weight, mode, use_4over6, align_m)


@_quantized_linear_wrap_op.register_fake
def _quantized_linear_wrap_fake(x, weight, mode, use_sr, use_4over6, nvfp4_bwd, align_m):
    return _quantized_linear_fwd_fake(x, weight, mode, use_4over6, align_m)


def _quantized_linear_setup(ctx, inputs, output):
    x, weight, mode, use_sr, use_4over6, nvfp4_bwd, _align_m = inputs
    _, xq, sfx, ox, wq, sfw, ow = output
    ctx.save_for_backward(xq, sfx, ox, wq, sfw, ow)
    ctx.mark_non_differentiable(xq, sfx, ox, wq, sfw, ow)
    k_orig = int(x.shape[-1])
    n_orig = int(weight.shape[0])
    m_orig = max(1, int(x.numel()) // max(1, k_orig))
    ctx.cfg = (m_orig, n_orig, k_orig, mode, bool(use_sr), bool(use_4over6), bool(nvfp4_bwd))


def _quantized_linear_bwd(ctx, dy, *_unused):
    xq, sfx, ox, wq, sfw, ow = ctx.saved_tensors
    dx, dw = _quantized_linear_bwd_op(dy, xq, sfx, ox, wq, sfw, ow, *ctx.cfg)
    return dx, dw, None, None, None, None, None


_quantized_linear_wrap_op.register_autograd(_quantized_linear_bwd, setup_context=_quantized_linear_setup)


@torch.library.custom_op("archlab::quantized_mlp_fwd", mutates_args=())
def _quantized_mlp_fwd_op(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    mode: str,
    use_4over6: bool,
    softcap: float,
    align_m: int,
) -> tuple[
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    h_orig = int(x.shape[-1])
    x2d = x.reshape(-1, h_orig).contiguous()
    m_orig = int(x2d.shape[0])
    am = 256 if int(align_m) >= 256 else 128
    xp, _, _ = _pad_2d(x2d, align_m=am, align_k=256)
    w_gu_c = w_gu.contiguous()
    w_dn_c = w_down.contiguous()
    cap = float(softcap)

    if mode == "mxfp8":
        xq_h, sfx_h = quantize_mxfp8_utccp(xp, use_sr=False, seed=0)
        wq_gu, sfw_gu = quantize_mxfp8_utccp(w_gu_c, use_sr=False, seed=0)
        gate_up_p = gemm_mxfp8(xq_h, wq_gu, sfx_h, sfw_gu)
        xq_a, sfx_a = _quantize_mxfp8_impl(gate_up_p, fused_swiglu=True, use_sr=False, seed=0, softcap=cap)
        wq_dn, sfw_dn = quantize_mxfp8_utccp(w_dn_c, use_sr=False, seed=0)
        out_p = gemm_mxfp8(xq_a, wq_dn, sfx_a, sfw_dn)
        d_ox_h = xp.new_empty((1,), dtype=torch.float32)
        d_ow_gu = xp.new_empty((1,), dtype=torch.float32)
        d_ox_a = xp.new_empty((1,), dtype=torch.float32)
        d_ow_dn = xp.new_empty((1,), dtype=torch.float32)
        return (
            out_p[:m_orig, :h_orig].reshape(*x.shape[:-1], h_orig),
            gate_up_p,
            xq_h, sfx_h, d_ox_h, wq_gu, sfw_gu, d_ow_gu,
            xq_a, sfx_a, d_ox_a, wq_dn, sfw_dn, d_ow_dn,
        )

    use_4o6 = bool(use_4over6) and (mode == "nvfp4-4bit")
    xq_h, sfx_h, ox_h = quantize_nvfp4_utccp(xp, use_4over6=use_4o6, use_sr=False, seed=0)
    wq_gu, sfw_gu, ow_gu = quantize_nvfp4_utccp(w_gu_c, use_4over6=False, use_sr=False, seed=0)
    gate_up_p = gemm_nvfp4(xq_h, wq_gu, sfx_h, sfw_gu, ox_h, ow_gu)
    xq_a, sfx_a, ox_a = _quantize_nvfp4_impl(
        gate_up_p, fused_swiglu=True, use_4over6=use_4o6, use_sr=False, seed=0, softcap=cap
    )
    wq_dn, sfw_dn, ow_dn = quantize_nvfp4_utccp(w_dn_c, use_4over6=False, use_sr=False, seed=0)
    out_p = gemm_nvfp4(xq_a, wq_dn, sfx_a, sfw_dn, ox_a, ow_dn)
    return (
        out_p[:m_orig, :h_orig].reshape(*x.shape[:-1], h_orig),
        gate_up_p,
        xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu,
        xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn,
    )


@_quantized_mlp_fwd_op.register_fake
def _quantized_mlp_fwd_fake(x, w_gu, w_down, mode, use_4over6, softcap, align_m):
    h_orig = int(x.shape[-1])
    i_orig = int(w_down.shape[1])
    m_orig = max(1, int(x.numel()) // max(1, h_orig))
    am = 256 if int(align_m) >= 256 else 128
    mp = ((m_orig + am - 1) // am) * am
    out_fake = x.new_empty(*x.shape[:-1], h_orig)
    gu_fake = x.new_empty((mp, 2 * i_orig))
    if mode == "mxfp8":
        xq_h = x.new_empty((mp, h_orig), dtype=torch.float8_e4m3fn)
        sfx_h = x.new_empty(((mp // 128) * (h_orig // 256), 2, 128), dtype=torch.uint32)
        wq_gu = x.new_empty((2 * i_orig, h_orig), dtype=torch.float8_e4m3fn)
        sfw_gu = x.new_empty((((2 * i_orig) // 128) * (h_orig // 256), 2, 128), dtype=torch.uint32)
        xq_a = x.new_empty((mp, i_orig), dtype=torch.float8_e4m3fn)
        sfx_a = x.new_empty(((mp // 128) * (i_orig // 256), 2, 128), dtype=torch.uint32)
        wq_dn = x.new_empty((h_orig, i_orig), dtype=torch.float8_e4m3fn)
        sfw_dn = x.new_empty(((h_orig // 128) * (i_orig // 256), 2, 128), dtype=torch.uint32)
        return (
            out_fake, gu_fake,
            xq_h, sfx_h, x.new_empty((1,), dtype=torch.float32),
            wq_gu, sfw_gu, x.new_empty((1,), dtype=torch.float32),
            xq_a, sfx_a, x.new_empty((1,), dtype=torch.float32),
            wq_dn, sfw_dn, x.new_empty((1,), dtype=torch.float32),
        )
    xq_h = x.new_empty((mp, h_orig // 2), dtype=torch.uint8)
    sfx_h = x.new_empty(((mp // 128) * (h_orig // 256), 4, 128), dtype=torch.uint32)
    ox_h = x.new_empty((mp,), dtype=torch.float32)
    wq_gu = x.new_empty((2 * i_orig, h_orig // 2), dtype=torch.uint8)
    sfw_gu = x.new_empty((((2 * i_orig) // 128) * (h_orig // 256), 4, 128), dtype=torch.uint32)
    ow_gu = x.new_empty((2 * i_orig,), dtype=torch.float32)
    xq_a = x.new_empty((mp, i_orig // 2), dtype=torch.uint8)
    sfx_a = x.new_empty(((mp // 128) * (i_orig // 256), 4, 128), dtype=torch.uint32)
    ox_a = x.new_empty((mp,), dtype=torch.float32)
    wq_dn = x.new_empty((h_orig, i_orig // 2), dtype=torch.uint8)
    sfw_dn = x.new_empty(((h_orig // 128) * (i_orig // 256), 4, 128), dtype=torch.uint32)
    ow_dn = x.new_empty((h_orig,), dtype=torch.float32)
    return out_fake, gu_fake, xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu, xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn


@torch.library.custom_op("archlab::quantized_mlp_bwd", mutates_args=())
def _quantized_mlp_bwd_op(
    dy: torch.Tensor,
    gate_up: torch.Tensor,
    xq_h: torch.Tensor, sfx_h: torch.Tensor, ox_h: torch.Tensor,
    wq_gu: torch.Tensor, sfw_gu: torch.Tensor, ow_gu: torch.Tensor,
    xq_a: torch.Tensor, sfx_a: torch.Tensor, ox_a: torch.Tensor,
    wq_dn: torch.Tensor, sfw_dn: torch.Tensor, ow_dn: torch.Tensor,
    m_orig: int, h_orig: int, i_orig: int,
    mode: str, use_sr: bool, use_4over6: bool, nvfp4_bwd: bool, softcap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mp = int(gate_up.shape[0])
    dy2d = dy.contiguous().reshape(m_orig, h_orig).to(torch.bfloat16)
    dyp, _, _ = _pad_2d(dy2d, align_m=256, align_k=256)
    has_cap = int(softcap > 0.0)
    cap = float(softcap) if has_cap else 0.0

    if mode == "mxfp8":
        dyq, sf_dy, dyt, sf_dyt = quantize_mxfp8_dual_utccp(dyp, use_sr=False, seed_row=0, seed_col=0)
        wt_dn_q, sf_wt_dn = transpose_mxfp8_utccp(wq_dn, sfw_dn, h_orig, i_orig)
        d_act = gemm_mxfp8(dyq, wt_dn_q, sf_dy, sf_wt_dn)
        del dyq, sf_dy, wt_dn_q, sf_wt_dn
        xt_a_q, sf_xt_a = transpose_mxfp8_utccp(xq_a, sfx_a, mp, i_orig)
        dw_dn = gemm_mxfp8(dyt, xt_a_q, sf_dyt, sf_xt_a)
        del dyt, sf_dyt, xt_a_q, sf_xt_a

        dgu_q, sf_dgu, dgut, sf_dgut = _tl_swiglu_bwd_mxfp8_dual_k(i_orig, 0, has_cap, cap)(d_act, gate_up, 0, 0)
        del d_act
        wt_gu_q, sf_wt_gu = transpose_mxfp8_utccp(wq_gu, sfw_gu, 2 * i_orig, h_orig)
        dxp = gemm_mxfp8(dgu_q, wt_gu_q, sf_dgu, sf_wt_gu)
        del dgu_q, sf_dgu, wt_gu_q, sf_wt_gu
        xt_h_q, sf_xt_h = transpose_mxfp8_utccp(xq_h, sfx_h, mp, h_orig)
        dw_gu = gemm_mxfp8(dgut, xt_h_q, sf_dgut, sf_xt_h)
        return dxp[:m_orig, :h_orig].reshape(*dy.shape[:-1], h_orig), dw_gu, dw_dn

    s1 = _next_philox_seed() if use_sr else 0
    s2 = _next_philox_seed() if use_sr else 0
    s3 = _next_philox_seed() if use_sr else 0
    s4 = _next_philox_seed() if use_sr else 0
    s5 = _next_philox_seed() if use_sr else 0
    s6 = _next_philox_seed() if use_sr else 0
    s7 = _next_philox_seed() if use_sr else 0
    s8 = _next_philox_seed() if use_sr else 0
    usr = int(bool(use_sr))

    if nvfp4_bwd:
        dyq, sf_dy, ody, dyt, sf_dyt, odyt = quantize_nvfp4_dual_utccp(
            dyp, use_4over6=False, use_sr=use_sr, seed_row=s1, seed_col=s3
        )
        wt_dn_q, sf_wt_dn, owt_dn = transcode_nvfp4_to_nvfp4_transpose_utccp(
            wq_dn, sfw_dn, ow_dn, h_orig, i_orig, use_4over6=False, use_sr=use_sr, seed=s2
        )
        d_act = gemm_nvfp4(dyq, wt_dn_q, sf_dy, sf_wt_dn, ody, owt_dn)
        del dyq, sf_dy, ody, wt_dn_q, sf_wt_dn, owt_dn
        xt_a_q, sf_xt_a, oxt_a = transcode_nvfp4_to_nvfp4_transpose_utccp(
            xq_a, sfx_a, ox_a, mp, i_orig, use_4over6=False, use_sr=use_sr, seed=s4
        )
        dw_dn = gemm_nvfp4(dyt, xt_a_q, sf_dyt, sf_xt_a, odyt, oxt_a)
        del dyt, sf_dyt, odyt, xt_a_q, sf_xt_a, oxt_a

        odgu = torch.zeros((mp,), device=dy.device, dtype=torch.float32)
        odgut = torch.zeros((2 * i_orig,), device=dy.device, dtype=torch.float32)
        max_bm = max(1, 740 // max(1, i_orig // 128))
        _tl_swiglu_bwd_row_col_amax_k(i_orig, max_bm, 1.0 / (6.0 * 448.0), has_cap, cap)(
            d_act, gate_up, odgu, odgut
        )
        dgu_q, sf_dgu, dgut, sf_dgut = _tl_swiglu_bwd_nvfp4_dual_k(
            i_orig, 0, usr, has_cap, cap
        )(d_act, gate_up, odgu, odgut, int(s5) & 0xFFFFFFFF, int(s7) & 0xFFFFFFFF)
        del d_act
        wt_gu_q, sf_wt_gu, owt_gu = transcode_nvfp4_to_nvfp4_transpose_utccp(
            wq_gu, sfw_gu, ow_gu, 2 * i_orig, h_orig, use_4over6=False, use_sr=use_sr, seed=s6
        )
        dxp = gemm_nvfp4(dgu_q, wt_gu_q, sf_dgu, sf_wt_gu, odgu, owt_gu)
        del dgu_q, sf_dgu, odgu, wt_gu_q, sf_wt_gu, owt_gu
        xt_h_q, sf_xt_h, oxt_h = transcode_nvfp4_to_nvfp4_transpose_utccp(
            xq_h, sfx_h, ox_h, mp, h_orig, use_4over6=False, use_sr=use_sr, seed=s8
        )
        dw_gu = gemm_nvfp4(dgut, xt_h_q, sf_dgut, sf_xt_h, odgut, oxt_h)
        return dxp[:m_orig, :h_orig].reshape(*dy.shape[:-1], h_orig), dw_gu, dw_dn

    dyq, sf_dy, dyt, sf_dyt = quantize_mxfp8_dual_utccp(dyp, use_sr=use_sr, seed_row=s1, seed_col=s3)
    wt_dn_q, sf_wt_dn = transcode_nvfp4_to_mxfp8_transpose_utccp(wq_dn, sfw_dn, ow_dn, h_orig, i_orig, use_sr=use_sr, seed=s2)
    d_act = gemm_mxfp8(dyq, wt_dn_q, sf_dy, sf_wt_dn)
    del dyq, sf_dy, wt_dn_q, sf_wt_dn
    xt_a_q, sf_xt_a = transcode_nvfp4_to_mxfp8_transpose_utccp(xq_a, sfx_a, ox_a, mp, i_orig, use_sr=use_sr, seed=s4)
    dw_dn = gemm_mxfp8(dyt, xt_a_q, sf_dyt, sf_xt_a)
    del dyt, sf_dyt, xt_a_q, sf_xt_a

    dgu_q, sf_dgu, dgut, sf_dgut = _tl_swiglu_bwd_mxfp8_dual_k(
        i_orig, usr, has_cap, cap
    )(d_act, gate_up, int(s5) & 0xFFFFFFFF, int(s7) & 0xFFFFFFFF)
    del d_act
    wt_gu_q, sf_wt_gu = transcode_nvfp4_to_mxfp8_transpose_utccp(
        wq_gu, sfw_gu, ow_gu, 2 * i_orig, h_orig, use_sr=use_sr, seed=s6
    )
    dxp = gemm_mxfp8(dgu_q, wt_gu_q, sf_dgu, sf_wt_gu)
    del dgu_q, sf_dgu, wt_gu_q, sf_wt_gu
    xt_h_q, sf_xt_h = transcode_nvfp4_to_mxfp8_transpose_utccp(
        xq_h, sfx_h, ox_h, mp, h_orig, use_sr=use_sr, seed=s8
    )
    dw_gu = gemm_mxfp8(dgut, xt_h_q, sf_dgut, sf_xt_h)
    return dxp[:m_orig, :h_orig].reshape(*dy.shape[:-1], h_orig), dw_gu, dw_dn


@_quantized_mlp_bwd_op.register_fake
def _quantized_mlp_bwd_fake(
    dy, gate_up, xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu, xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn,
    m_orig, h_orig, i_orig, mode, use_sr, use_4over6, nvfp4_bwd, softcap,
):
    return (
        dy.new_empty(*dy.shape[:-1], h_orig, dtype=torch.bfloat16),
        dy.new_empty((2 * i_orig, h_orig), dtype=torch.bfloat16),
        dy.new_empty((h_orig, i_orig), dtype=torch.bfloat16),
    )


@torch.library.custom_op("archlab::quantized_mlp_wrap", mutates_args=())
def _quantized_mlp_wrap_op(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    mode: str,
    use_sr: bool,
    use_4over6: bool,
    nvfp4_bwd: bool,
    softcap: float,
    align_m: int,
) -> tuple[
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _quantized_mlp_fwd_op(x, w_gu, w_down, mode, use_4over6, softcap, align_m)


@_quantized_mlp_wrap_op.register_fake
def _quantized_mlp_wrap_fake(x, w_gu, w_down, mode, use_sr, use_4over6, nvfp4_bwd, softcap, align_m):
    return _quantized_mlp_fwd_fake(x, w_gu, w_down, mode, use_4over6, softcap, align_m)


def _quantized_mlp_setup(ctx, inputs, output):
    x, _w_gu, w_down, mode, use_sr, use_4over6, nvfp4_bwd, softcap, _align_m = inputs
    _, gate_up, xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu, xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn = output
    ctx.save_for_backward(gate_up, xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu, xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn)
    ctx.mark_non_differentiable(
        gate_up, xq_h, sfx_h, ox_h, wq_gu, sfw_gu, ow_gu, xq_a, sfx_a, ox_a, wq_dn, sfw_dn, ow_dn
    )
    h_orig = int(x.shape[-1])
    i_orig = int(w_down.shape[1])
    m_orig = max(1, int(x.numel()) // max(1, h_orig))
    ctx.cfg = (m_orig, h_orig, i_orig, mode, bool(use_sr), bool(use_4over6), bool(nvfp4_bwd), float(softcap))


def _quantized_mlp_bwd(ctx, dy, *_unused):
    saved = ctx.saved_tensors
    dx, dw_gu, dw_dn = _quantized_mlp_bwd_op(dy, *saved, *ctx.cfg)
    return dx, dw_gu, dw_dn, None, None, None, None, None, None


_quantized_mlp_wrap_op.register_autograd(_quantized_mlp_bwd, setup_context=_quantized_mlp_setup)


class QuantizedLinear(nn.Module):
    """Drop-in dense Linear running block-scaled NVFP4/MXFP8 TMA-WS GEMMs with zero compensation params."""

    _is_quantized_linear: bool = True

    def __init__(
        self,
        orig: nn.Linear,
        mode: str,
        *,
        use_sr: bool = True,
        use_4over6: bool = True,
        nvfp4_bwd: bool = False,
    ):
        super().__init__()
        if orig.bias is not None:
            raise ValueError("QuantizedLinear does not support bias")
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.weight = orig.weight
        self.bias = None
        self.mode = str(mode)
        self.use_sr = bool(use_sr)
        self.use_4over6 = bool(use_4over6)
        self.nvfp4_bwd = bool(nvfp4_bwd)
        self._eval_cache: tuple | None = None

    def train(self, mode: bool = True):
        self._eval_cache = None
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self._eval_cache = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._eval_cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _cached_eval_weight(
        self, w: torch.Tensor, align_m: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (w.data_ptr(), int(w._version), int(w.shape[0]), int(w.shape[1]), str(w.device), self.mode, int(align_m))
        cached = self._eval_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        wp, _, _ = _pad_2d(w.contiguous(), align_m=align_m, align_k=256)
        if self.mode == "mxfp8":
            wq, sfw = quantize_mxfp8_utccp(wp, use_sr=False, seed=0)
            ow = torch.empty((1,), device=w.device, dtype=torch.float32)
        else:
            wq, sfw, ow = quantize_nvfp4_utccp(wp, use_4over6=False, use_sr=False, seed=0)
        self._eval_cache = (key, wq, sfw, ow)
        return wq, sfw, ow

    def forward(self, hidden_states: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        w = self.weight if weight is None else weight
        if (
            self.mode == "bf16"
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or hidden_states.numel() == 0
        ):
            return F.linear(hidden_states, w, None)
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and (weight is None or weight is self.weight)
        ):
            shape_prefix = hidden_states.shape[:-1]
            k_orig = int(hidden_states.shape[-1])
            n_orig = int(w.shape[0])
            x2d = hidden_states.reshape(-1, k_orig)
            m_orig = int(x2d.shape[0])
            xp, _, _ = _pad_2d(x2d, align_m=128, align_k=256)
            wq, sfw, ow = self._cached_eval_weight(w, align_m=128)
            if self.mode == "mxfp8":
                xq, sfx = quantize_mxfp8_utccp(xp, use_sr=False, seed=0)
                yp = gemm_mxfp8(xq, wq, sfx, sfw)
            else:
                use_4o6 = bool(self.use_4over6) and (self.mode == "nvfp4-4bit")
                xq, sfx, ox = quantize_nvfp4_utccp(xp, use_4over6=use_4o6, use_sr=False, seed=0)
                yp = gemm_nvfp4(xq, wq, sfx, sfw, ox, ow)
            return yp[:m_orig, :n_orig].reshape(*shape_prefix, n_orig)
        align_m = 256 if torch.is_grad_enabled() else 128
        out, _, _, _, _, _, _ = _quantized_linear_wrap_op(
            hidden_states, w, self.mode, self.use_sr, self.use_4over6, self.nvfp4_bwd, align_m
        )
        return out


class FusedQuantizedMLP(nn.Module):
    """Fused quantized SwiGLU / softcapped-SwiGLU MLP preserving `gate_up_proj`/`down_proj` keys."""

    _is_fused_quantized_mlp: bool = True

    def __init__(
        self,
        orig: nn.Module | None = None,
        mode: str = "nvfp4-4bit",
        *,
        gate_up_proj: nn.Linear | QuantizedLinear | None = None,
        down_proj: nn.Linear | QuantizedLinear | None = None,
        use_sr: bool = True,
        use_4over6: bool = True,
        nvfp4_bwd: bool = False,
        mlp_activation: str | None = None,
        softcap: float | None = None,
    ):
        super().__init__()
        if orig is not None:
            gate_up_proj = orig.gate_up_proj if gate_up_proj is None else gate_up_proj
            down_proj = orig.down_proj if down_proj is None else down_proj
            if mlp_activation is None:
                mlp_activation = getattr(orig, "mlp_activation", "swiglu")
            if softcap is None:
                softcap = getattr(orig, "mlp_softcap", getattr(orig, "softcap", 0.0))
        if gate_up_proj is None or down_proj is None:
            raise ValueError("FusedQuantizedMLP requires gate_up_proj and down_proj")
        self.mode = str(mode)
        self.use_sr = bool(use_sr)
        self.use_4over6 = bool(use_4over6)
        self.nvfp4_bwd = bool(nvfp4_bwd)
        self.mlp_activation = str(mlp_activation or "swiglu")
        raw_cap = 30.0 if (self.mlp_activation == "softcapped_swiglu" and not softcap) else float(softcap or 0.0)
        self.softcap = raw_cap if self.mlp_activation == "softcapped_swiglu" else 0.0
        self.intermediate_size = int(down_proj.in_features)
        self.gate_up_proj = (
            gate_up_proj
            if isinstance(gate_up_proj, QuantizedLinear)
            else QuantizedLinear(gate_up_proj, self.mode, use_sr=use_sr, use_4over6=use_4over6, nvfp4_bwd=nvfp4_bwd)
        )
        self.down_proj = (
            down_proj
            if isinstance(down_proj, QuantizedLinear)
            else QuantizedLinear(down_proj, self.mode, use_sr=use_sr, use_4over6=use_4over6, nvfp4_bwd=nvfp4_bwd)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w_gu = self.gate_up_proj.weight
        w_dn = self.down_proj.weight
        h_dim = int(hidden_states.shape[-1])
        i_dim = int(w_dn.shape[1])
        if (
            self.mode != "bf16"
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and w_gu.dtype == torch.bfloat16
            and w_dn.dtype == torch.bfloat16
            and hidden_states.numel() > 0
            and (h_dim % 256 == 0)
            and (i_dim % 256 == 0)
            and i_dim <= 8192
        ):
            if not self.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
                x2d = hidden_states.reshape(-1, h_dim).contiguous()
                m_orig = int(x2d.shape[0])
                xp, _, _ = _pad_2d(x2d, align_m=128, align_k=256)
                wq_gu, sfw_gu, ow_gu = self.gate_up_proj._cached_eval_weight(w_gu, align_m=128)
                wq_dn, sfw_dn, ow_dn = self.down_proj._cached_eval_weight(w_dn, align_m=128)
                if self.mode == "mxfp8":
                    xq_h, sfx_h = quantize_mxfp8_utccp(xp, use_sr=False, seed=0)
                    gate_up_p = gemm_mxfp8(xq_h, wq_gu, sfx_h, sfw_gu)
                    xq_a, sfx_a = _quantize_mxfp8_impl(
                        gate_up_p, fused_swiglu=True, use_sr=False, seed=0, softcap=float(self.softcap)
                    )
                    out_p = gemm_mxfp8(xq_a, wq_dn, sfx_a, sfw_dn)
                else:
                    use_4o6 = bool(self.use_4over6) and (self.mode == "nvfp4-4bit")
                    xq_h, sfx_h, ox_h = quantize_nvfp4_utccp(xp, use_4over6=use_4o6, use_sr=False, seed=0)
                    gate_up_p = gemm_nvfp4(xq_h, wq_gu, sfx_h, sfw_gu, ox_h, ow_gu)
                    xq_a, sfx_a, ox_a = _quantize_nvfp4_impl(
                        gate_up_p,
                        fused_swiglu=True,
                        use_4over6=use_4o6,
                        use_sr=False,
                        seed=0,
                        softcap=float(self.softcap),
                    )
                    out_p = gemm_nvfp4(xq_a, wq_dn, sfx_a, sfw_dn, ox_a, ow_dn)
                return out_p[:m_orig, :h_dim].reshape(*hidden_states.shape[:-1], h_dim)
            align_m = 256 if torch.is_grad_enabled() else 128
            out, *_ = _quantized_mlp_wrap_op(
                hidden_states,
                w_gu,
                w_dn,
                self.mode,
                self.use_sr,
                self.use_4over6,
                self.nvfp4_bwd,
                float(self.softcap),
                align_m,
            )
            return out
        gate_up = self.gate_up_proj(hidden_states)
        act = _mlp_activation_ref(gate_up, self.softcap)
        return self.down_proj(act)


def apply_limite_quantization(
    model: nn.Module,
    precision: str,
    *,
    fp4_tail_layers: int = 8,
    use_sr: bool = True,
    use_4over6: bool = True,
) -> dict[str, object]:
    """Quantize decoder block attention projections and MLPs for Limite / hybrid Limite models."""
    norm_mode, nvfp4_bwd = _normalize_precision_mode(precision)
    if norm_mode == "bf16":
        return {
            "precision": "bf16",
            "mode": "bf16",
            "quantized_linears": 0,
            "fused_quantized_mlps": 0,
            "tail_mxfp8_layers": [],
            "fp4_tail_layers": 0,
            "use_sr": False,
            "use_4over6": False,
            "nvfp4_bwd": False,
        }

    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("Model must expose `.layers` or `.model.layers`")
    n_layers = len(layers)
    tail = max(0, min(n_layers, int(fp4_tail_layers))) if norm_mode in ("nvfp4-4bit", "nvfp4-naive") else 0
    tail_indices = list(range(n_layers - tail, n_layers)) if tail > 0 else []

    quantized_linears = 0
    fused_quantized_mlps = 0
    for idx, layer in enumerate(layers):
        layer_mode = "mxfp8" if (norm_mode == "mxfp8" or idx in tail_indices) else norm_mode
        layer_nvfp4_bwd = bool((nvfp4_bwd or layer_mode == "nvfp4-naive") and layer_mode in ("nvfp4-4bit", "nvfp4-naive"))

        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn_native = getattr(attn, "native", None)
            holders = (
                [attn_native, attn]
                if (isinstance(attn_native, nn.Module) and attn_native is not attn)
                else [attn]
            )
            for holder in holders:
                if not isinstance(holder, nn.Module):
                    continue
                for attr in ("qkv_proj", "o_proj", "q_proj", "k_proj", "v_proj", "kv_down_proj", "kv_up_proj"):
                    sub = holder._modules.get(attr)
                    if (
                        isinstance(sub, nn.Linear)
                        and not getattr(sub, "_is_quantized_linear", False)
                        and sub.bias is None
                        and sub.in_features >= 256
                        and sub.out_features >= 256
                    ):
                        setattr(
                            holder,
                            attr,
                            QuantizedLinear(
                                sub,
                                layer_mode,
                                use_sr=use_sr,
                                use_4over6=use_4over6,
                                nvfp4_bwd=layer_nvfp4_bwd,
                            ),
                        )
                        quantized_linears += 1

        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, nn.Module) and not getattr(mlp, "_is_fused_quantized_mlp", False):
            gu = mlp._modules.get("gate_up_proj")
            dn = mlp._modules.get("down_proj")
            if (
                isinstance(gu, nn.Linear)
                and isinstance(dn, nn.Linear)
                and gu.bias is None
                and dn.bias is None
                and gu.in_features >= 256
                and dn.out_features >= 256
            ):
                layer.mlp = FusedQuantizedMLP(
                    mlp,
                    layer_mode,
                    use_sr=use_sr,
                    use_4over6=use_4over6,
                    nvfp4_bwd=layer_nvfp4_bwd,
                )
                fused_quantized_mlps += 1

    model.train(model.training)
    return {
        "precision": str(precision),
        "mode": norm_mode,
        "quantized_linears": quantized_linears,
        "fused_quantized_mlps": fused_quantized_mlps,
        "tail_mxfp8_layers": tail_indices,
        "fp4_tail_layers": tail,
        "use_sr": bool(use_sr),
        "use_4over6": bool(use_4over6) and norm_mode == "nvfp4-4bit",
        "nvfp4_bwd": bool(nvfp4_bwd),
    }


# ---------------------------------------------------------------------------
# block-scaled MoE, Segmented Quantization, & EP Communication Kernels (@tilelang.jit)
# ---------------------------------------------------------------------------

QUANT_MOE_CUDA = TL_CUDA_PREAMBLE + r"""
#include <cuda_fp4.h>
#include <cuda_fp8.h>
namespace archlab_moe {
using namespace archlab_common;

__device__ __forceinline__ uint32_t philox4x32_hash(uint32_t seed, uint32_t idx0, uint32_t idx1) {
    uint32_t lo = seed ^ (idx0 * 0x9E3779B9u + 0x243F6A88u);
    uint32_t hi = (idx1 * 0xBB67AE85u) ^ 0x85A308D3u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint64_t prod = static_cast<uint64_t>(lo) * 0xD2511F53u;
        lo = static_cast<uint32_t>(prod >> 32) ^ hi ^ seed;
        hi = static_cast<uint32_t>(prod);
        seed += 0x9E3779B9u;
    }
    return lo ^ hi;
}

__device__ __forceinline__ uint8_t f32_to_e2m1_sr1(float x, uint16_t u16) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    if (a >= 6.0f) return sign | 7u;
    uint8_t lo = 0;
    float base = 0.0f, span_inv = 2.0f;
    if (a >= 4.0f) { lo = 6u; base = 4.0f; span_inv = 0.5f; }
    else if (a >= 3.0f) { lo = 5u; base = 3.0f; span_inv = 1.0f; }
    else if (a >= 2.0f) { lo = 4u; base = 2.0f; span_inv = 1.0f; }
    else { int idx = min(3, static_cast<int>(a * 2.0f)); lo = static_cast<uint8_t>(idx); base = static_cast<float>(idx) * 0.5f; }
    return sign | ((static_cast<float>(u16) * (1.0f / 65536.0f) < (a - base) * span_inv) ? static_cast<uint8_t>(lo + 1u) : lo);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rn(float a, float b) {
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rs(float a, float b, uint32_t rbits) {
    return f32_to_e2m1_sr1(a, static_cast<uint16_t>(rbits & 0xFFFFu)) | (f32_to_e2m1_sr1(b, static_cast<uint16_t>(rbits >> 16)) << 4);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, 0.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&hr));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t s) { return ue4m3_to_f32(s); }

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte_val) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h0));
}

__device__ __forceinline__ float4 e2m1x4_to_f32x4(uint16_t packed4) {
    float2 f01 = e2m1x2_to_f32x2(static_cast<uint8_t>(packed4 & 0xFFu));
    float2 f23 = e2m1x2_to_f32x2(static_cast<uint8_t>(packed4 >> 8));
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_rs(float4 v, uint32_t rbits) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint32_t res = 0;
    asm("cvt.rs.satfinite.e4m3x4.f32 %0, {%1, %2, %3, %4}, %5;"
        : "=r"(res) : "f"(v.w), "f"(v.z), "f"(v.y), "f"(v.x), "r"(rbits));
    return res;
#else
    return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.x, __NV_SATFINITE, __NV_E4M3)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.y, __NV_SATFINITE, __NV_E4M3))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.z, __NV_SATFINITE, __NV_E4M3))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(v.w, __NV_SATFINITE, __NV_E4M3))) << 24);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_rn(float4 v) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax, float max_repr) {
    float req = amax / max_repr;
    if (!(req > 1.17549435e-38f)) return 0;
    uint32_t bits = __float_as_uint(req);
    int exp_bits = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    return static_cast<uint8_t>(max(1, min(254, exp_bits)));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return (e == 0) ? ldexpf(1.0f, -127) : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <bool ALLOW_SR>
__device__ __forceinline__ float eval_nvfp4_cand(
    const float v[16], float raw_scale, uint8_t q_out[8], uint8_t& sf_out,
    int use_sr, uint32_t seed, uint32_t p0, uint32_t p1, bool need_err
) {
    sf_out = f32_to_ue4m3_rn(raw_scale);
    float s = fmaxf(ue4m3_to_f32(sf_out), 1e-30f), inv_s = 1.0f / s, err = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint8_t b = (ALLOW_SR && use_sr)
            ? f32x2_to_e2m1x2_rs(v[2 * p] * inv_s, v[2 * p + 1] * inv_s, philox4x32_hash(seed, p0 + p, p1 + p))
            : f32x2_to_e2m1x2_rn(v[2 * p] * inv_s, v[2 * p + 1] * inv_s);
        q_out[p] = b;
        if (need_err) {
            float2 dq = e2m1x2_to_f32x2(b);
            float d0 = dq.x * s - v[2 * p], d1 = dq.y * s - v[2 * p + 1];
            err += d0 * d0 + d1 * d1;
        }
    }
    return err;
}

template <bool ALLOW_SR>
__device__ __forceinline__ uint8_t quantize_nvfp4_vec16(
    const __nv_bfloat162* x2, uint2* xq_out, float inv_outer,
    int use_4over6, int use_sr, uint32_t seed, uint32_t p0, uint32_t p1
) {
    float v[16], amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float2 fp = __bfloat1622float2(x2[p]);
        v[2 * p] = fp.x * inv_outer;
        v[2 * p + 1] = fp.y * inv_outer;
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * p]), fabsf(v[2 * p + 1])));
    }
    uint8_t q6[8], best_sf = 0;
    float err6 = eval_nvfp4_cand<ALLOW_SR>(v, amax * (1.0f / 6.0f), q6, best_sf, use_sr, seed, p0, p1, use_4over6 != 0);
    if (use_4over6) {
        uint8_t q4[8], s4_u8 = 0;
        if (eval_nvfp4_cand<ALLOW_SR>(v, amax * 0.25f, q4, s4_u8, use_sr, seed, p0, p1, true) < err6) {
            best_sf = s4_u8;
            #pragma unroll
            for (int p = 0; p < 8; ++p) q6[p] = q4[p];
        }
    }
    *xq_out = make_uint2(
        static_cast<uint32_t>(q6[0]) | (static_cast<uint32_t>(q6[1]) << 8)
        | (static_cast<uint32_t>(q6[2]) << 16) | (static_cast<uint32_t>(q6[3]) << 24),
        static_cast<uint32_t>(q6[4]) | (static_cast<uint32_t>(q6[5]) << 8)
        | (static_cast<uint32_t>(q6[6]) << 16) | (static_cast<uint32_t>(q6[7]) << 24)
    );
    return best_sf;
}

template <bool SEG>
__device__ __forceinline__ void row_amax_abs_impl(
    const void* x_ptr, const void* range_ptr, const void* active_m_ptr, const void* out_max_ptr, int M, int K, float inv_denom
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5), e = SEG ? static_cast<int>(blockIdx.y) : 0;
    int m_lim = SEG ? M : reinterpret_cast<const int*>(active_m_ptr)[0];
    if (row >= m_lim) return;
    int i0 = SEG ? (reinterpret_cast<const int*>(range_ptr)[e * 2] << 5) : 0;
    int i1 = SEG ? (reinterpret_cast<const int*>(range_ptr)[e * 2 + 1] << 5) : (K >> 3);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(row) * K;
    float local_m = 0.0f;
    for (int i8 = i0 + lane; i8 < i1; i8 += 32) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + i8 * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fp = __bfloat1622float2(p[k]);
            local_m = fmaxf(local_m, fmaxf(fabsf(fp.x), fabsf(fp.y)));
        }
    }
    float w = warp_reduce_max(local_m);
    if (lane == 0) {
        size_t out_idx = SEG ? (static_cast<size_t>(e) * M + row) : static_cast<size_t>(row);
        reinterpret_cast<float*>(const_cast<void*>(out_max_ptr))[out_idx] = fmaxf(w * inv_denom, 1e-24f);
    }
}

template <bool SEGMENTED>
__device__ __forceinline__ void quantize_nvfp4_row16x4_to_utccp_impl(
    const void* x_bf16_ptr, const void* xq_u8_ptr, const void* sf_utccp_ptr,
    const void* outer_f32_ptr, const void* k256_or_am_ptr,
    int M, int K, int k_tile, int use_4over6, int use_sr, uint32_t seed
) {
    if (!SEGMENTED && (static_cast<int>(blockIdx.y) * 128 >= reinterpret_cast<const int*>(k256_or_am_ptr)[0])) return;
    __shared__ uint32_t smem_sf[128];
    int tx = static_cast<int>(threadIdx.x), g = tx & 3, r_half = tx >> 2;
    int k_chunk = static_cast<int>(blockIdx.x), num_chunks = k_tile >> 6, k_tiles = K / k_tile;
    int ko = k_chunk / num_chunks, c = k_chunk % num_chunks, tile_idx = static_cast<int>(blockIdx.y) * k_tiles + ko;
    int exp_id = SEGMENTED ? reinterpret_cast<const int*>(k256_or_am_ptr)[k_chunk >> 2] : 0;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int r_local = r_half + (h << 6), row = static_cast<int>(blockIdx.y) * 128 + r_local;
        bool active = (row < M) && (!SEGMENTED || exp_id >= 0);
        uint8_t best_sf = 0;
        if (active) {
            size_t outer_idx = SEGMENTED ? (static_cast<size_t>(exp_id) * M + row) : static_cast<size_t>(row);
            float outer = fmaxf(reinterpret_cast<const float*>(outer_f32_ptr)[outer_idx], 1e-30f);
            const __nv_bfloat16* xrow = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr) + static_cast<size_t>(row) * K + k_chunk * 64;
            uint8_t* xqrow = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_u8_ptr)) + static_cast<size_t>(row) * (K >> 1) + k_chunk * 32;
            uint32_t p0 = static_cast<uint32_t>(row * (K >> 1) + k_chunk * 32 + g * 8);
            uint32_t p1 = static_cast<uint32_t>(g * 8);
            best_sf = quantize_nvfp4_vec16<true>(
                reinterpret_cast<const __nv_bfloat162*>(xrow + g * 16),
                reinterpret_cast<uint2*>(xqrow + g * 8),
                1.0f / outer, use_4over6, use_sr, seed, p0, p1
            );
        }
        uint32_t sf_packed = static_cast<uint32_t>(active ? best_sf : 0u) << (g * 8);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 1);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
        if (g == 0) smem_sf[r_local] = sf_packed;
    }
    __syncthreads();
    if (tx < 128) {
        int src_r = (tx & 3) * 32 + (tx >> 2);
        reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr))[(tile_idx * num_chunks + c) * 128 + tx] = smem_sf[src_r];
    }
}

__device__ __forceinline__ void bf16_to_mxfp8_row128_to_utccp(
    const void* x_bf16_ptr, const void* xq_f8_ptr, const void* sf_utccp_ptr, const void* active_m_ptr, int M, int K, int use_sr, uint32_t seed
) {
    if (static_cast<int>(blockIdx.y) * 128 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    __shared__ uint32_t smem_sf[128];
    int tx = static_cast<int>(threadIdx.x), sub = tx & 1, g = (tx >> 1) & 3, r_base = tx >> 3;
    int k_chunk = static_cast<int>(blockIdx.x), ko = k_chunk >> 1, c = k_chunk & 1, tile_idx = static_cast<int>(blockIdx.y) * (K >> 8) + ko;
    #pragma unroll
    for (int p_row = 0; p_row < 128; p_row += 32) {
        int r_local = p_row + r_base, row = static_cast<int>(blockIdx.y) * 128 + r_local;
        bool row_valid = row < M;
        float v[16], local_amax = 0.0f;
        if (row_valid) {
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr) + static_cast<size_t>(row) * K + k_chunk * 128 + g * 32 + sub * 16
            );
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float2 fp = __bfloat1622float2(x2[p]);
                v[2 * p] = fp.x; v[2 * p + 1] = fp.y;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(fp.x), fabsf(fp.y)));
            }
        }
        uint8_t e = f32_to_ue8m0_ceil(fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1)), 448.0f);
        if (row_valid) {
            float inv_s = 1.0f / ue8m0_to_f32(e);
            uint32_t q4[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float4 fv = make_float4(v[4 * p] * inv_s, v[4 * p + 1] * inv_s, v[4 * p + 2] * inv_s, v[4 * p + 3] * inv_s);
                int j = (sub << 2) + p;
                q4[p] = use_sr
                    ? f32x4_to_e4m3x4_rs(fv, philox4x32_hash(seed, static_cast<uint32_t>(row * (K >> 2) + k_chunk * 32 + g * 8 + j), static_cast<uint32_t>(g * 8 + j)))
                    : f32x4_to_e4m3x4_rn(fv);
            }
            uint8_t* outrow = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_f8_ptr)) + static_cast<size_t>(row) * K + k_chunk * 128 + g * 32 + sub * 16;
            *reinterpret_cast<uint4*>(outrow) = make_uint4(q4[0], q4[1], q4[2], q4[3]);
        }
        uint32_t sf_packed = (sub == 0 && row_valid) ? (static_cast<uint32_t>(e) << (g * 8)) : 0u;
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 2);
        sf_packed |= __shfl_xor_sync(0xFFFFFFFFu, sf_packed, 4);
        if ((tx & 7) == 0) smem_sf[r_local] = sf_packed;
    }
    __syncthreads();
    if (tx < 128) {
        int src_r = (tx & 3) * 32 + (tx >> 2);
        reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr))[(tile_idx * 2 + c) * 128 + tx] = smem_sf[src_r];
    }
}

__device__ __forceinline__ void store_mxfp8_transposed_128x128_coalesced(
    const uint32_t out_q[32], uint32_t sf_out, void* smem_tile, void* xt_f8_ptr, void* sft_utccp_ptr, int m_blk, int k_blk, int M
) {
    int tx = static_cast<int>(threadIdx.x);
    uint4* smem_v4 = reinterpret_cast<uint4*>(smem_tile);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(smem_tile) + 16384);
    const uint4* q_v4 = reinterpret_cast<const uint4*>(out_q);
    #pragma unroll
    for (int c = 0; c < 8; ++c) smem_v4[(tx << 3) | (c ^ (tx & 7))] = q_v4[c];
    smem_sf[tx] = sf_out;
    __syncthreads();
    int c_th = tx & 7, r_base = tx >> 3, k0 = k_blk * 128, m0 = m_blk * 128;
    uint8_t* xt_u8 = reinterpret_cast<uint8_t*>(xt_f8_ptr);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int r = r_base + (w << 4);
        reinterpret_cast<uint4*>(xt_u8 + static_cast<size_t>(k0 + r) * M + m0)[c_th] = smem_v4[(r << 3) | (c_th ^ (r & 7))];
    }
    int tile_idx = k_blk * (M >> 8) + (m_blk >> 1), src_r = (tx & 3) * 32 + (tx >> 2);
    reinterpret_cast<uint32_t*>(sft_utccp_ptr)[(tile_idx * 2 + (m_blk & 1)) * 128 + tx] = smem_sf[src_r];
}

template <typename SMEM_T, int SMEM_STRIDE, bool ALLOW_SR>
__device__ __forceinline__ void quantize_smem_col_to_mxfp8_t(
    void* smem_tile, void* xt_f8_ptr, void* sft_utccp_ptr, int m_blk, int k_blk, int M, int use_sr, uint32_t seed, int rng_rows = 0
) {
    const SMEM_T* smem = reinterpret_cast<const SMEM_T*>(smem_tile);
    int tx = static_cast<int>(threadIdx.x), gk = k_blk * 128 + tx;
    uint32_t sf_out = 0, out_q[32];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[32], amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) { float f = to_f32(smem[(g * 32 + i) * SMEM_STRIDE + tx]); v[i] = f; amax = fmaxf(amax, fabsf(f)); }
        uint8_t eb = f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = 1.0f / ue8m0_to_f32(eb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = make_float4(v[4 * j] * inv_s, v[4 * j + 1] * inv_s, v[4 * j + 2] * inv_s, v[4 * j + 3] * inv_s);
            out_q[g * 8 + j] = (ALLOW_SR && use_sr)
                ? f32x4_to_e4m3x4_rs(fv, philox4x32_hash(seed, static_cast<uint32_t>(gk * ((rng_rows ? rng_rows : M) >> 2) + m_blk * 32 + g * 8 + j), static_cast<uint32_t>(g * 8 + j)))
                : f32x4_to_e4m3x4_rn(fv);
        }
        sf_out |= static_cast<uint32_t>(eb) << (g * 8);
    }
    __syncthreads();
    store_mxfp8_transposed_128x128_coalesced(out_q, sf_out, smem_tile, xt_f8_ptr, sft_utccp_ptr, m_blk, k_blk, M);
}

__device__ __forceinline__ void load_nvfp4_128x128_coalesced(
    const void* xq_u8_ptr, const void* sfx_utccp_ptr, const void* outer_x_ptr,
    void* smem_tile, int m_blk, int k_blk, int M, int K, int k_tile, uint4 out_xq_v4[4], float out_sc[8]
) {
    int tx = static_cast<int>(threadIdx.x), m0 = m_blk * 128, k0 = k_blk * 128;
    int num_chunks_in = k_tile >> 6, k_tiles_in = K / k_tile;
    int ko0 = (k_blk * 2) / num_chunks_in, c0 = (k_blk * 2) % num_chunks_in;
    int ko1 = (k_blk * 2 + 1) / num_chunks_in, c1 = (k_blk * 2 + 1) % num_chunks_in;
    const uint32_t* sfa_g = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr);
    uint32_t sf0_u32 = sfa_g[((m_blk * k_tiles_in + ko0) * num_chunks_in + c0) * 128 + tx];
    uint32_t sf1_u32 = sfa_g[((m_blk * k_tiles_in + ko1) * num_chunks_in + c1) * 128 + tx];
    uint4* smem_u4 = reinterpret_cast<uint4*>(smem_tile);
    uint32_t* smem_sf0 = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(smem_tile) + 8192);
    uint32_t* smem_sf1 = smem_sf0 + 128;
    int dst_r = (tx & 3) * 32 + (tx >> 2);
    smem_sf0[dst_r] = sf0_u32;
    smem_sf1[dst_r] = sf1_u32;
    int c = tx & 3, r_base = tx >> 2;
    const uint8_t* xq_base = reinterpret_cast<const uint8_t*>(xq_u8_ptr) + static_cast<size_t>(m0) * (K >> 1) + (k0 >> 1);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        int r = r_base + (w << 5);
        smem_u4[(r << 2) | (c ^ (r & 3))] = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r) * (K >> 1) + (c << 4));
    }
    __syncthreads();
    uint32_t my_sf0 = smem_sf0[tx], my_sf1 = smem_sf1[tx];
    float outer_m = reinterpret_cast<const float*>(outer_x_ptr)[m0 + tx];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        out_sc[g] = outer_m * ue4m3_to_f32(static_cast<uint8_t>((my_sf0 >> (g * 8)) & 0xFFu));
        out_sc[4 + g] = outer_m * ue4m3_to_f32(static_cast<uint8_t>((my_sf1 >> (g * 8)) & 0xFFu));
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) out_xq_v4[q] = smem_u4[(tx << 2) | (q ^ (tx & 3))];
}

__device__ __forceinline__ void bf16_to_mxfp8_transpose_128x128_utccp(
    const void* x_bf16_ptr, const void* xt_f8_ptr, const void* sft_utccp_ptr, const void* smem_tile, const void* active_m_ptr, int M, int K, int use_sr, uint32_t seed
) {
    int m_blk = static_cast<int>(blockIdx.x), k_blk = static_cast<int>(blockIdx.y), tx = static_cast<int>(threadIdx.x);
    if (m_blk * 128 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    int m0 = m_blk * 128, k0 = k_blk * 128, k_vec = (tx & 15) * 8, r_in_step = tx >> 4;
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(smem_tile));
    const __nv_bfloat16* xg = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr);
    for (int r0 = 0; r0 < 128; r0 += 8) {
        int gm = m0 + r0 + r_in_step;
        uint4 ld = (gm < M) ? *reinterpret_cast<const uint4*>(xg + static_cast<size_t>(gm) * K + k0 + k_vec) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(smem + (r0 + r_in_step) * 136 + k_vec) = ld;
    }
    __syncthreads();
    quantize_smem_col_to_mxfp8_t<__nv_bfloat16, 136, true>(const_cast<void*>(smem_tile), const_cast<void*>(xt_f8_ptr), const_cast<void*>(sft_utccp_ptr), m_blk, k_blk, M, use_sr, seed);
}

__device__ __forceinline__ void bf16_to_mxfp8_dual_128x128_utccp(
    const void* x_bf16_ptr, const void* xq_f8_ptr, const void* sf_utccp_ptr,
    const void* xt_f8_ptr, const void* sft_utccp_ptr, const void* smem_tile, const void* active_m_ptr, int M, int K, int use_sr, uint32_t seed, int rng_rows
) {
    int m_blk = static_cast<int>(blockIdx.x), k_blk = static_cast<int>(blockIdx.y), tx = static_cast<int>(threadIdx.x);
    if (m_blk * 128 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    __shared__ uint32_t smem_sf_row[128];
    int m0 = m_blk * 128, k0 = k_blk * 128, sub = tx & 15, k_vec = sub * 8, r_in_step = tx >> 4;
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(smem_tile));
    const __nv_bfloat16* xg = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr);
    uint8_t* xq_u8 = reinterpret_cast<uint8_t*>(const_cast<void*>(xq_f8_ptr));
    for (int r0 = 0; r0 < 128; r0 += 8) {
        int r_loc = r0 + r_in_step, gm = m0 + r_loc;
        uint4 ld = (gm < M) ? *reinterpret_cast<const uint4*>(xg + static_cast<size_t>(gm) * K + k0 + k_vec) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem + r_loc * 136 + k_vec) = ld;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
        float v[8], amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) { float2 fp = __bfloat1622float2(x2[p]); v[2 * p] = fp.x; v[2 * p + 1] = fp.y; amax = fmaxf(amax, fmaxf(fabsf(fp.x), fabsf(fp.y))); }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t e = f32_to_ue8m0_ceil(amax, 448.0f);
        float inv_s = 1.0f / ue8m0_to_f32(e);
        if (gm < M) {
            uint32_t row_off32 = static_cast<uint32_t>(gm * (K >> 2) + k_blk * 32 + sub * 2);
            float4 f0 = make_float4(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            float4 f1 = make_float4(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
            uint32_t q0 = use_sr ? f32x4_to_e4m3x4_rs(f0, philox4x32_hash(seed, row_off32, 0u)) : f32x4_to_e4m3x4_rn(f0);
            uint32_t q1 = use_sr ? f32x4_to_e4m3x4_rs(f1, philox4x32_hash(seed, row_off32 + 1u, 1u)) : f32x4_to_e4m3x4_rn(f1);
            *reinterpret_cast<uint2*>(xq_u8 + static_cast<size_t>(gm) * K + k0 + k_vec) = make_uint2(q0, q1);
        }
        uint32_t sfp = ((tx & 3) == 0 && gm < M) ? (static_cast<uint32_t>(e) << (((tx >> 2) & 3) * 8)) : 0u;
        sfp |= __shfl_xor_sync(0xFFFFFFFFu, sfp, 4);
        sfp |= __shfl_xor_sync(0xFFFFFFFFu, sfp, 8);
        if (sub == 0) smem_sf_row[r_loc] = sfp;
    }
    __syncthreads();
    int tile_idx_r = m_blk * (K >> 8) + (k_blk >> 1), src_r = (tx & 3) * 32 + (tx >> 2);
    reinterpret_cast<uint32_t*>(const_cast<void*>(sf_utccp_ptr))[(tile_idx_r * 2 + (k_blk & 1)) * 128 + tx] = smem_sf_row[src_r];
    quantize_smem_col_to_mxfp8_t<__nv_bfloat16, 136, true>(const_cast<void*>(smem_tile), const_cast<void*>(xt_f8_ptr), const_cast<void*>(sft_utccp_ptr), m_blk, k_blk, M, use_sr, seed ^ 0x9E3779B9u, rng_rows);
}

__device__ __forceinline__ void batched_nvfp4_to_mxfp8_sr_transpose_128x128(
    const void* xq_u8_ptr, const void* sfx_utccp_ptr, const void* outer_x_ptr,
    const void* xt_f8_ptr, const void* sft_utccp_ptr, const void* smem_tile, const void* active_m_ptr,
    int M, int K, int k_tile, int use_sr, uint32_t seed, int rng_rows
) {
    size_t e = static_cast<size_t>(blockIdx.z);
    int m_blk = static_cast<int>(blockIdx.x), k_blk = static_cast<int>(blockIdx.y), tx = static_cast<int>(threadIdx.x);
    if (m_blk * 128 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    size_t num_chunks_in = static_cast<size_t>(k_tile >> 6), k_tiles_in = static_cast<size_t>(K / k_tile);
    xq_u8_ptr = reinterpret_cast<const uint8_t*>(xq_u8_ptr) + e * static_cast<size_t>(M) * static_cast<size_t>(K >> 1);
    sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr) + e * static_cast<size_t>(M >> 7) * k_tiles_in * num_chunks_in * 128;
    outer_x_ptr = reinterpret_cast<const float*>(outer_x_ptr) + e * static_cast<size_t>(M);
    xt_f8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xt_f8_ptr)) + e * static_cast<size_t>(K) * static_cast<size_t>(M);
    sft_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sft_utccp_ptr)) + e * static_cast<size_t>(K >> 7) * static_cast<size_t>(M >> 8) * 256;
    seed ^= static_cast<uint32_t>(e * 0x9E3779B9u);
    uint4 xq_v4[4]; float sc[8];
    load_nvfp4_128x128_coalesced(xq_u8_ptr, sfx_utccp_ptr, outer_x_ptr, const_cast<void*>(smem_tile), m_blk, k_blk, M, K, k_tile, xq_v4, sc);
    __syncthreads();
    float* smem = reinterpret_cast<float*>(const_cast<void*>(smem_tile));
    const uint16_t* xq_u16 = reinterpret_cast<const uint16_t*>(xq_v4);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float s = sc[g];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 f4 = e2m1x4_to_f32x4(xq_u16[g * 4 + q]);
            int c_base = g * 16 + q * 4;
            smem[tx * 132 + c_base + 0] = f4.x * s; smem[tx * 132 + c_base + 1] = f4.y * s;
            smem[tx * 132 + c_base + 2] = f4.z * s; smem[tx * 132 + c_base + 3] = f4.w * s;
        }
    }
    __syncthreads();
    quantize_smem_col_to_mxfp8_t<float, 132, true>(const_cast<void*>(smem_tile), const_cast<void*>(xt_f8_ptr), const_cast<void*>(sft_utccp_ptr), m_blk, k_blk, M, use_sr, seed, rng_rows);
}

__device__ __forceinline__ void batched_mxfp8_to_mxfp8_transpose_128x128(
    const void* xq_f8_ptr, const void* sfx_utccp_ptr, const void* xt_f8_ptr, const void* sft_utccp_ptr, const void* smem_tile, const void* active_m_ptr, int M, int K
) {
    size_t e = static_cast<size_t>(blockIdx.z);
    int m_blk = static_cast<int>(blockIdx.x), k_blk = static_cast<int>(blockIdx.y);
    if (m_blk * 128 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    xq_f8_ptr = reinterpret_cast<const uint8_t*>(xq_f8_ptr) + e * static_cast<size_t>(M) * static_cast<size_t>(K);
    sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr) + e * static_cast<size_t>(M >> 7) * static_cast<size_t>(K >> 8) * 256;
    xt_f8_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(xt_f8_ptr)) + e * static_cast<size_t>(K) * static_cast<size_t>(M);
    sft_utccp_ptr = reinterpret_cast<uint32_t*>(const_cast<void*>(sft_utccp_ptr)) + e * static_cast<size_t>(K >> 7) * static_cast<size_t>(M >> 8) * 256;
    int m0 = m_blk * 128, k0 = k_blk * 128, tx = static_cast<int>(threadIdx.x);
    uint32_t sf_u32 = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr)[((m_blk * (K >> 8) + (k_blk >> 1)) * 2 + (k_blk & 1)) * 128 + tx];
    void* smem_mut = const_cast<void*>(smem_tile);
    uint4* smem_in_u4 = reinterpret_cast<uint4*>(smem_mut);
    uint32_t* smem_sf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(smem_mut) + 16384);
    smem_sf[(tx & 3) * 32 + (tx >> 2)] = sf_u32;
    int c_in_th = tx & 7, r_base_in = tx >> 3;
    const uint8_t* xq_base = reinterpret_cast<const uint8_t*>(xq_f8_ptr) + static_cast<size_t>(m0) * K + k0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int r = r_base_in + (w << 4);
        smem_in_u4[(r << 3) | (c_in_th ^ (r & 7))] = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(r) * K + (c_in_th << 4));
    }
    __syncthreads();
    uint32_t my_sf = smem_sf[tx];
    float sc[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) sc[g] = ue8m0_to_f32(static_cast<uint8_t>((my_sf >> (g * 8)) & 0xFFu));
    uint4 xq_v4[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) xq_v4[c] = smem_in_u4[(tx << 3) | (c ^ (tx & 7))];
    __syncthreads();
    float* smem = reinterpret_cast<float*>(smem_mut);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(xq_v4);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float s = sc[g];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint32_t w = p4[g * 8 + q];
            int c_base = g * 32 + q * 4;
            smem[tx * 132 + c_base + 0] = e4m3_to_f32(static_cast<uint8_t>(w & 0xFFu)) * s;
            smem[tx * 132 + c_base + 1] = e4m3_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu)) * s;
            smem[tx * 132 + c_base + 2] = e4m3_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)) * s;
            smem[tx * 132 + c_base + 3] = e4m3_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)) * s;
        }
    }
    __syncthreads();
    quantize_smem_col_to_mxfp8_t<float, 132, false>(smem_mut, const_cast<void*>(xt_f8_ptr), const_cast<void*>(sft_utccp_ptr), m_blk, k_blk, M, 0, 0u);
}

__device__ __forceinline__ void batched_nvfp4_dequant_transpose_bf16_128x128(
    const void* xq_u8_ptr, const void* sfx_utccp_ptr, const void* outer_x_ptr, const void* xt_bf16_ptr, const void* smem_tile, const void* active_m_ptr, int M, int K, int k_tile
) {
    size_t e = static_cast<size_t>(blockIdx.z);
    int m_blk = static_cast<int>(blockIdx.x), k_blk = static_cast<int>(blockIdx.y), m0 = m_blk * 128, k0 = k_blk * 128, tx = static_cast<int>(threadIdx.x);
    if (m0 >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    size_t num_chunks_in = static_cast<size_t>(k_tile >> 6), k_tiles_in = static_cast<size_t>(K / k_tile);
    xq_u8_ptr = reinterpret_cast<const uint8_t*>(xq_u8_ptr) + e * static_cast<size_t>(M) * static_cast<size_t>(K >> 1);
    sfx_utccp_ptr = reinterpret_cast<const uint32_t*>(sfx_utccp_ptr) + e * static_cast<size_t>(M >> 7) * k_tiles_in * num_chunks_in * 128;
    outer_x_ptr = reinterpret_cast<const float*>(outer_x_ptr) + e * static_cast<size_t>(M);
    xt_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(xt_bf16_ptr)) + e * static_cast<size_t>(K) * static_cast<size_t>(M);
    uint4 xq_v4[4]; float sc[8];
    load_nvfp4_128x128_coalesced(xq_u8_ptr, sfx_utccp_ptr, outer_x_ptr, const_cast<void*>(smem_tile), m_blk, k_blk, M, K, k_tile, xq_v4, sc);
    __syncthreads();
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(smem_tile));
    const uint16_t* xq_u16 = reinterpret_cast<const uint16_t*>(xq_v4);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float s = sc[g];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 f4 = e2m1x4_to_f32x4(xq_u16[g * 4 + q]);
            int c_base = g * 16 + q * 4;
            smem[tx * 136 + c_base + 0] = __float2bfloat16_rn(f4.x * s);
            smem[tx * 136 + c_base + 1] = __float2bfloat16_rn(f4.y * s);
            smem[tx * 136 + c_base + 2] = __float2bfloat16_rn(f4.z * s);
            smem[tx * 136 + c_base + 3] = __float2bfloat16_rn(f4.w * s);
        }
    }
    __syncthreads();
    int m_vec = (tx & 15) * 8, k_in = tx >> 4;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(xt_bf16_ptr));
    for (int k_step = 0; k_step < 128; k_step += 8) {
        int gk = k0 + k_step + k_in;
        __nv_bfloat16 tmp[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) tmp[q] = smem[(m_vec + q) * 136 + k_step + k_in];
        *reinterpret_cast<uint4*>(dst + static_cast<size_t>(gk) * M + m0 + m_vec) = *reinterpret_cast<const uint4*>(tmp);
    }
}

__device__ __forceinline__ void rht32_s2f6_token_pack_row(
    const void* x_bf16_ptr, const void* buf_u8_ptr, int M, int K, int stride_bytes, uint32_t sign_mask, int use_rht
) {
    int nb = K >> 5, wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= M * nb) return;
    int lane = static_cast<int>(threadIdx.x) & 31, row = wid / nb, blk = wid - row * nb;
    float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr)[static_cast<size_t>(wid) * 32 + lane]);
    if (use_rht) {
        v *= ((sign_mask >> lane) & 1u) ? -1.0f : 1.0f;
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1) { float peer = __shfl_xor_sync(0xFFFFFFFFu, v, d); v = ((lane & d) != 0) ? (peer - v) : (v + peer); }
        v *= 0.17677669529663687f;
    }
    float am = fabsf(v);
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
    uint8_t e = f32_to_ue8m0_ceil(am, 1.984375f);
    uint16_t sc16 = static_cast<uint16_t>(e) | (static_cast<uint16_t>(e) << 8);
    uint8_t* row_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(buf_u8_ptr)) + static_cast<size_t>(row) * stride_bytes;
    float v_odd = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if ((lane & 1) == 0) {
        uint16_t p = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32 %0, %1, %2, %3;" : "=h"(p) : "f"(v_odd), "f"(v), "h"(sc16));
#else
        float inv_s = 1.0f / ue8m0_to_f32(e);
        p = static_cast<uint16_t>(static_cast<uint8_t>(max(-128, min(127, __float2int_rn(v * inv_s * 64.0f)))))
          | (static_cast<uint16_t>(static_cast<uint8_t>(max(-128, min(127, __float2int_rn(v_odd * inv_s * 64.0f))))) << 8);
#endif
        reinterpret_cast<uint16_t*>(row_ptr + blk * 32)[lane >> 1] = p;
    }
    if (lane == 0) row_ptr[nb * 32 + blk] = e;
}

__device__ __forceinline__ void rht32_s2f6_token_unpack_row(
    const void* buf_u8_ptr, const void* out_bf16_ptr, int M, int K, int stride_bytes, uint32_t sign_mask, int use_rht
) {
    int nb = K >> 5, wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= M * nb) return;
    int lane = static_cast<int>(threadIdx.x) & 31, row = wid / nb, blk = wid - row * nb;
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(buf_u8_ptr) + static_cast<size_t>(row) * stride_bytes;
    float sc = ue8m0_to_f32(row_ptr[nb * 32 + blk]), v_even = 0.0f, v_odd = 0.0f;
    if ((lane & 1) == 0) {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_ptr + blk * 32)[lane >> 1];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        uint32_t dec = 0;
        asm volatile("cvt.rn.bf16x2.s2f6x2 %0, %1;" : "=r"(dec) : "h"(p));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&dec));
        v_even = f2.x * sc; v_odd = f2.y * sc;
#else
        v_even = (static_cast<float>(static_cast<int8_t>(p & 0xFF)) / 64.0f) * sc;
        v_odd = (static_cast<float>(static_cast<int8_t>(p >> 8)) / 64.0f) * sc;
#endif
    }
    float from_even = __shfl_up_sync(0xFFFFFFFFu, v_odd, 1), v = ((lane & 1) == 0) ? v_even : from_even;
    if (use_rht) {
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1) { float peer = __shfl_xor_sync(0xFFFFFFFFu, v, d); v = ((lane & d) != 0) ? (peer - v) : (v + peer); }
        v *= (((sign_mask >> lane) & 1u) ? -1.0f : 1.0f) * 0.17677669529663687f;
    }
    reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_bf16_ptr))[static_cast<size_t>(wid) * 32 + lane] = __float2bfloat16_rn(v);
}

__device__ __forceinline__ void nvfp4_comm_token_pack_row(
    const void* x_bf16_ptr, const void* buf_u8_ptr, int M, int K, int stride_bytes, int outer_off, int use_4over6
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (row >= M) return;
    int K8 = K >> 3;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr) + static_cast<size_t>(row) * K;
    float local_m = 0.0f;
    for (int i8 = lane; i8 < K8; i8 += 32) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + i8 * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { float2 fp = __bfloat1622float2(p[k]); local_m = fmaxf(local_m, fmaxf(fabsf(fp.x), fabsf(fp.y))); }
    }
    float w = warp_reduce_max(local_m), outer = fmaxf(w / (use_4over6 ? (6.0f * 256.0f) : (6.0f * 448.0f)), 1e-24f);
    uint8_t* row_ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(buf_u8_ptr)) + static_cast<size_t>(row) * stride_bytes;
    if (lane == 0) *reinterpret_cast<float*>(row_ptr + outer_off) = outer;
    float inv_outer = 1.0f / outer;
    int nb16 = K >> 4;
    uint8_t* sf_ptr = row_ptr + (K >> 1);
    for (int b = lane; b < nb16; b += 32) {
        sf_ptr[b] = quantize_nvfp4_vec16<false>(reinterpret_cast<const __nv_bfloat162*>(x + b * 16), reinterpret_cast<uint2*>(row_ptr + b * 8), inv_outer, use_4over6, 0, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void nvfp4_comm_token_unpack_row(const void* buf_u8_ptr, const void* out_bf16_ptr, int M, int K, int stride_bytes, int outer_off) {
    int nb16 = K >> 4, bid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (bid >= M * nb16) return;
    int row = bid / nb16, b = bid - row * nb16;
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(buf_u8_ptr) + static_cast<size_t>(row) * stride_bytes;
    float s = (*reinterpret_cast<const float*>(row_ptr + outer_off)) * ue4m3_to_f32(row_ptr[(K >> 1) + b]);
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(row_ptr + b * 8);
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_bf16_ptr)) + static_cast<size_t>(row) * K + b * 16;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 f4 = e2m1x4_to_f32x4(q16[q]);
        __nv_bfloat162 b01 = __floats2bfloat162_rn(f4.x * s, f4.y * s), b23 = __floats2bfloat162_rn(f4.z * s, f4.w * s);
        *reinterpret_cast<uint2*>(out + q * 4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    }
}

__device__ __forceinline__ void moe_build_meta_impl(
    const void* counts_ptr, const void* src_off_ptr, const void* dst_off_ptr,
    const void* tile_exp_ptr, const void* tile_mt_ptr,
    const void* k256_range_ptr, const void* k256_exp_ptr, const void* active_m_ptr, const void* row_valid_ptr,
    const void* p2s_ptr, const void* s2p_ptr, int E, int num_m_tiles, int m_upper
) {
    int tx = static_cast<int>(threadIdx.x);
    const int* counts = reinterpret_cast<const int*>(counts_ptr);
    int *src_off = reinterpret_cast<int*>(const_cast<void*>(src_off_ptr)), *dst_off = reinterpret_cast<int*>(const_cast<void*>(dst_off_ptr));
    int *tile_exp = reinterpret_cast<int*>(const_cast<void*>(tile_exp_ptr)), *tile_mt = reinterpret_cast<int*>(const_cast<void*>(tile_mt_ptr));
    int *k256_range = reinterpret_cast<int*>(const_cast<void*>(k256_range_ptr)), *k256_exp = reinterpret_cast<int*>(const_cast<void*>(k256_exp_ptr));
    int *p2s = reinterpret_cast<int*>(const_cast<void*>(p2s_ptr)), *s2p = reinterpret_cast<int*>(const_cast<void*>(s2p_ptr));
    uint8_t* rv = reinterpret_cast<uint8_t*>(const_cast<void*>(row_valid_ptr));
    if (tx == 0) {
        int s = 0, d = 0;
        for (int e = 0; e < E; ++e) {
            int c = counts[e];
            src_off[e] = s; dst_off[e] = d; s += c;
            if (c > 0) {
                int c_pad = ((c + 255) >> 8) << 8;
                k256_range[e * 2] = d >> 8;
                k256_range[e * 2 + 1] = (d + c_pad) >> 8;
                d += c_pad;
            } else {
                k256_range[e * 2] = 0; k256_range[e * 2 + 1] = 0;
            }
        }
        reinterpret_cast<int*>(const_cast<void*>(active_m_ptr))[0] = d;
    }
    for (int mt = tx; mt < num_m_tiles; mt += 256) { tile_exp[mt] = -1; tile_mt[mt] = 0; }
    for (int kt = tx; kt < (num_m_tiles >> 1); kt += 256) k256_exp[kt] = -1;
    for (int r = tx; r < m_upper; r += 256) p2s[r] = -1;
    __syncthreads();
    for (int e = 0; e < E; ++e) {
        int c = counts[e];
        if (c > 0) {
            int s = src_off[e], d = dst_off[e], t0 = d >> 7, nt = (c + 127) >> 7, k0 = d >> 8, nk = (c + 255) >> 8, c_pad = nk << 8;
            for (int t = tx; t < nt; t += 256) { int mt = t0 + t; tile_exp[mt] = e; tile_mt[mt] = mt; }
            for (int k = tx; k < nk; k += 256) k256_exp[k0 + k] = e;
            for (int r = tx; r < c_pad; r += 256) { bool v = r < c; rv[d + r] = v ? 1u : 0u; p2s[d + r] = v ? (s + r) : -1; }
            for (int r = tx; r < c; r += 256) s2p[s + r] = d + r;
        }
    }
}

__device__ __forceinline__ void moe_pack_pad_row(
    const void* in_ptr, const void* out_ptr, const void* counts_ptr,
    const void* src_off_ptr, const void* dst_off_ptr, const void* prob_in_ptr, const void* prob_out_ptr,
    int cols_in, int cols_pad, int has_prob, int direction
) {
    int e = static_cast<int>(blockIdx.x), r0 = static_cast<int>(blockIdx.y), r_stride = static_cast<int>(gridDim.y), tx = static_cast<int>(threadIdx.x);
    int count = reinterpret_cast<const int*>(counts_ptr)[e];
    if (count <= 0) return;
    int s_off = reinterpret_cast<const int*>(src_off_ptr)[e], d_off = reinterpret_cast<const int*>(dst_off_ptr)[e];
    int in_row0 = (direction == 0) ? s_off : d_off, out_row0 = (direction == 0) ? d_off : s_off;
    int in_stride = (direction == 0) ? cols_in : cols_pad, out_stride = (direction == 0) ? cols_pad : cols_in;
    int c8 = cols_in >> 3, cp8 = cols_pad >> 3;
    const __nv_bfloat16* in_base = reinterpret_cast<const __nv_bfloat16*>(in_ptr) + static_cast<size_t>(in_row0) * in_stride;
    __nv_bfloat16* out_base = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(out_row0) * out_stride;
    const float* p_in = has_prob ? (reinterpret_cast<const float*>(prob_in_ptr) + in_row0) : nullptr;
    float* p_out = has_prob ? (reinterpret_cast<float*>(const_cast<void*>(prob_out_ptr)) + out_row0) : nullptr;
    int r_end = (direction == 0) ? (((count + 255) >> 8) << 8) : count;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int r = r0; r < r_end; r += r_stride) {
        uint4* d_row = reinterpret_cast<uint4*>(out_base + static_cast<size_t>(r) * out_stride);
        if (r < count) {
            const uint4* s_row = reinterpret_cast<const uint4*>(in_base + static_cast<size_t>(r) * in_stride);
            int w8 = (direction == 0) ? cp8 : c8;
            for (int i8 = tx; i8 < w8; i8 += 256) d_row[i8] = (i8 < c8) ? s_row[i8] : z;
            if (has_prob && tx == 0) p_out[r] = p_in[r];
        } else {
            for (int i8 = tx; i8 < cp8; i8 += 256) d_row[i8] = z;
            if (has_prob && tx == 0) p_out[r] = 0.0f;
        }
    }
}

__device__ __forceinline__ void moe_direct_pack_row(
    const void* x_ptr, const void* w_ptr, const void* order_ptr, const void* p2s_ptr, const void* active_m_ptr,
    const void* y_pad_ptr, const void* x_pad_ptr, const void* w_pad_ptr, const void* outer_ptr, const void* dw_ptr, const void* inv_row_ptr,
    int h_in, int h_pad, int topk, int has_w, int has_outer, int bwd_post_w, int need_dw, int has_inv, float inv_denom
) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x);
    if (row >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    int src = reinterpret_cast<const int*>(p2s_ptr)[row], h8 = h_in >> 3, hp8 = h_pad >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    __nv_bfloat16* x_dst = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(x_pad_ptr)) + static_cast<size_t>(row) * h_pad;
    if (src < 0) {
        uint4* d4 = reinterpret_cast<uint4*>(x_dst);
        for (int i8 = tx; i8 < hp8; i8 += 256) d4[i8] = z;
        if (has_w && !bwd_post_w && tx == 0) reinterpret_cast<float*>(const_cast<void*>(w_pad_ptr))[row] = 0.0f;
        if (has_outer && tx == 0) reinterpret_cast<float*>(const_cast<void*>(outer_ptr))[row] = 0.0f;
        return;
    }
    int ord = reinterpret_cast<const int*>(order_ptr)[src], tok = ord / topk;
    if (has_inv && tx == 0) reinterpret_cast<int*>(const_cast<void*>(inv_row_ptr))[ord] = row;
    const __nv_bfloat16* x_src = reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(tok) * h_in;
    const __nv_bfloat16* y_row = (bwd_post_w && has_w && need_dw) ? (reinterpret_cast<const __nv_bfloat16*>(y_pad_ptr) + static_cast<size_t>(row) * h_pad) : nullptr;
    float wv = has_w ? reinterpret_cast<const float*>(w_ptr)[ord] : 1.0f, amax = 0.0f, dw_acc = 0.0f;
    for (int i8 = tx; i8 < hp8; i8 += 256) {
        if (i8 >= h8) { reinterpret_cast<uint4*>(x_dst)[i8] = z; continue; }
        if ((!bwd_post_w || !has_w) && !has_outer) { reinterpret_cast<uint4*>(x_dst)[i8] = reinterpret_cast<const uint4*>(x_src)[i8]; continue; }
        float v[8];
        load_bf16x8(x_src + i8 * 8, v);
        if (bwd_post_w && has_w) {
            if (need_dw) {
                float yv[8];
                load_bf16x8(y_row + i8 * 8, yv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) dw_acc += v[k] * yv[k];
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] *= wv;
                if (has_outer) amax = fmaxf(amax, fabsf(__bfloat162float(__float2bfloat16_rn(v[k]))));
            }
            store_bf16x8(x_dst + i8 * 8, v);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
            reinterpret_cast<uint4*>(x_dst)[i8] = reinterpret_cast<const uint4*>(x_src)[i8];
        }
    }
    if (has_w && !bwd_post_w && tx == 0) reinterpret_cast<float*>(const_cast<void*>(w_pad_ptr))[row] = wv;
    if (bwd_post_w && has_w && need_dw) {
        __shared__ float sm_dw[8];
        dw_acc = warp_reduce_sum(dw_acc);
        if ((tx & 31) == 0) sm_dw[tx >> 5] = dw_acc;
        __syncthreads();
        if (tx == 0) { float s = 0.0f; for (int w = 0; w < 8; ++w) s += sm_dw[w]; reinterpret_cast<float*>(const_cast<void*>(dw_ptr))[ord] = s; }
    }
    if (has_outer) {
        __shared__ float sm_mx[8];
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((tx & 31) == 0) sm_mx[tx >> 5] = amax;
        __syncthreads();
        if (tx == 0) { float r = 0.0f; for (int w = 0; w < 8; ++w) r = fmaxf(r, sm_mx[w]); reinterpret_cast<float*>(const_cast<void*>(outer_ptr))[row] = r * inv_denom; }
    }
}

__device__ __forceinline__ void prob_soft_swiglu_fwd_row(
    const void* gu_ptr, const void* prob_ptr, const void* active_m_ptr, const void* rv_ptr, const void* out_ptr, const void* outer_ptr,
    int I_act, int I_pad, int has_prob, int has_outer, float g_cap, float u_cap, float inv_denom
) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), bdim = static_cast<int>(blockDim.x);
    if (row >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(row) * I_pad;
    int pad8 = I_pad >> 3, act8 = I_act >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if (!reinterpret_cast<const uint8_t*>(rv_ptr)[row]) {
        uint4* op4 = reinterpret_cast<uint4*>(op);
        for (int col8 = tx; col8 < pad8; col8 += bdim) op4[col8] = z;
        if (has_outer && tx == 0) reinterpret_cast<float*>(const_cast<void*>(outer_ptr))[row] = 0.0f;
        return;
    }
    float pr = has_prob ? reinterpret_cast<const float*>(prob_ptr)[row] : 1.0f;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gu_ptr) + static_cast<size_t>(row) * (2 * I_pad), *up = gp + I_pad;
    float inv_g = (g_cap > 0.0f) ? (1.0f / g_cap) : 0.0f, inv_u = (u_cap > 0.0f) ? (1.0f / u_cap) : 0.0f, amax = 0.0f;
    const bool bf16_swiglu = g_cap < -0.5f && g_cap > -1.5f;
    for (int col8 = tx; col8 < pad8; col8 += bdim) {
        if (col8 >= act8) { reinterpret_cast<uint4*>(op)[col8] = z; continue; }
        float g[8], u[8], o[8];
        load_bf16x8(gp + col8 * 8, g);
        load_bf16x8(up + col8 * 8, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = 1.0f / (1.0f + expf(-g[k]));
            float act = (g_cap > 0.0f) ? (g_cap * tanhf(g[k] * inv_g) * sig) : (g[k] * sig);
            if (bf16_swiglu) act = __bfloat162float(__float2bfloat16_rn(act));
            float su = (u_cap > 0.0f) ? (u_cap * tanhf(u[k] * inv_u)) : u[k];
            act *= su;
            if (bf16_swiglu) act = __bfloat162float(__float2bfloat16_rn(act));
            o[k] = has_prob ? act * pr : act;
            if (has_outer) { float ob = __bfloat162float(__float2bfloat16_rn(o[k])); o[k] = ob; amax = fmaxf(amax, fabsf(ob)); }
        }
        store_bf16x8(op + col8 * 8, o);
    }
    if (has_outer) {
        __shared__ float sm[8];
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((tx & 31) == 0) sm[tx >> 5] = amax;
        __syncthreads();
        if (tx == 0) { float r = 0.0f; int nw = bdim >> 5; for (int w = 0; w < nw; ++w) r = fmaxf(r, sm[w]); reinterpret_cast<float*>(const_cast<void*>(outer_ptr))[row] = r * inv_denom; }
    }
}

__device__ __forceinline__ void prob_soft_swiglu_bwd_row(
    const void* dy_ptr, const void* gu_ptr, const void* prob_ptr, const void* active_m_ptr, const void* rv_ptr,
    const void* dgu_ptr, const void* dprob_ptr, int I_act, int I_pad, int has_prob, float g_cap, float u_cap
) {
    int row = static_cast<int>(blockIdx.x), tx = static_cast<int>(threadIdx.x), bdim = static_cast<int>(blockDim.x);
    if (row >= reinterpret_cast<const int*>(active_m_ptr)[0]) return;
    __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dgu_ptr)) + static_cast<size_t>(row) * (2 * I_pad), *dup = dgp + I_pad;
    int pad8 = I_pad >> 3, act8 = I_act >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if (!reinterpret_cast<const uint8_t*>(rv_ptr)[row]) {
        uint4 *dgp4 = reinterpret_cast<uint4*>(dgp), *dup4 = reinterpret_cast<uint4*>(dup);
        for (int col8 = tx; col8 < pad8; col8 += bdim) { dgp4[col8] = z; dup4[col8] = z; }
        if (has_prob && tx == 0) reinterpret_cast<float*>(const_cast<void*>(dprob_ptr))[row] = 0.0f;
        return;
    }
    float pr = has_prob ? reinterpret_cast<const float*>(prob_ptr)[row] : 1.0f;
    const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_ptr) + static_cast<size_t>(row) * I_pad;
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gu_ptr) + static_cast<size_t>(row) * (2 * I_pad), *up = gp + I_pad;
    float inv_g = (g_cap > 0.0f) ? (1.0f / g_cap) : 0.0f, inv_u = (u_cap > 0.0f) ? (1.0f / u_cap) : 0.0f, dprob_loc = 0.0f;
    const bool bf16_swiglu = g_cap < -0.5f && g_cap > -1.5f;
    for (int col8 = tx; col8 < pad8; col8 += bdim) {
        if (col8 >= act8) { reinterpret_cast<uint4*>(dgp)[col8] = z; reinterpret_cast<uint4*>(dup)[col8] = z; continue; }
        float dy[8], g[8], u[8], dg[8], du[8];
        load_bf16x8(dyp + col8 * 8, dy); load_bf16x8(gp + col8 * 8, g); load_bf16x8(up + col8 * 8, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = 1.0f / (1.0f + expf(-g[k]));
            float tg = (g_cap > 0.0f) ? tanhf(g[k] * inv_g) : 0.0f, tu = (u_cap > 0.0f) ? tanhf(u[k] * inv_u) : 0.0f;
            float sg = (g_cap > 0.0f) ? (g_cap * tg) : g[k], su = (u_cap > 0.0f) ? (u_cap * tu) : u[k];
            float df = has_prob ? (dy[k] * pr) : dy[k];
            float gate = sg * sig;
            if (bf16_swiglu) {
                gate = __bfloat162float(__float2bfloat16_rn(gate));
                df = __bfloat162float(__float2bfloat16_rn(df));
            }
            if (has_prob) {
                float act_u = gate * su;
                if (bf16_swiglu) act_u = __bfloat162float(__float2bfloat16_rn(act_u));
                dprob_loc += dy[k] * act_u;
            }
            float dgate = df * su;
            if (bf16_swiglu) dgate = __bfloat162float(__float2bfloat16_rn(dgate));
            du[k] = (bf16_swiglu ? df * gate : df * sg * sig) * (1.0f - tu * tu);
            dg[k] = dgate * sig * ((1.0f - tg * tg) + sg * (1.0f - sig));
        }
        store_bf16x8(dgp + col8 * 8, dg); store_bf16x8(dup + col8 * 8, du);
    }
    if (has_prob) {
        __shared__ float smem[8];
        block_reduce_sum(dprob_loc, smem);
        if (tx == 0) reinterpret_cast<float*>(const_cast<void*>(dprob_ptr))[row] = smem[0];
    }
}

__device__ __forceinline__ void moe_gather_fwd(
    const void* x_ptr, const void* w_ptr, const void* order_ptr, const void* xo_ptr, const void* wo_ptr, const void* inv_ptr, int M, int H, int topk, int has_w
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, r = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (r >= M) return;
    int ord = reinterpret_cast<const int*>(order_ptr)[r], tok = ord / topk, H8 = H >> 3;
    if (lane == 0) {
        reinterpret_cast<int*>(const_cast<void*>(inv_ptr))[ord] = r;
        if (has_w) reinterpret_cast<float*>(const_cast<void*>(wo_ptr))[r] = reinterpret_cast<const float*>(w_ptr)[ord];
    }
    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(tok) * H);
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(xo_ptr)) + static_cast<size_t>(r) * H);
    for (int c8 = lane; c8 < H8; c8 += 32) dst[c8] = src[c8];
}

__device__ __forceinline__ void moe_gather_bwd(
    const void* dxs_ptr, const void* dws_ptr, const void* inv_ptr, const void* dx_ptr, const void* dw_ptr, int T_tok, int H, int H_pad, int topk, int has_dw
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, t = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (t >= T_tok) return;
    const int* inv = reinterpret_cast<const int*>(inv_ptr) + static_cast<size_t>(t) * topk;
    if (has_dw) {
        const float* dws = reinterpret_cast<const float*>(dws_ptr);
        float* dw = reinterpret_cast<float*>(const_cast<void*>(dw_ptr)) + static_cast<size_t>(t) * topk;
        for (int k = lane; k < topk; k += 32) { int ir = inv[k]; dw[k] = (ir >= 0) ? dws[ir] : 0.0f; }
    }
    int H8 = H >> 3;
    const __nv_bfloat16* dxs = reinterpret_cast<const __nv_bfloat16*>(dxs_ptr);
    __nv_bfloat16* dx = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dx_ptr)) + static_cast<size_t>(t) * H;
    for (int c8 = lane; c8 < H8; c8 += 32) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < topk; ++k) {
            int ir = inv[k];
            if (ir < 0) continue;
            float v[8];
            load_bf16x8(dxs + static_cast<size_t>(ir) * H_pad + c8 * 8, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += v[j];
        }
        store_bf16x8(dx + c8 * 8, acc);
    }
}

__device__ __forceinline__ void moe_combine_fwd(
    const void* ys_ptr, const void* w_ptr, const void* inv_ptr, const void* sh_ptr, const void* out_ptr, int T_tok, int H, int H_pad, int topk, int has_w, int has_sh
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, t = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (t >= T_tok) return;
    const int* inv = reinterpret_cast<const int*>(inv_ptr) + static_cast<size_t>(t) * topk;
    const float* wp = has_w ? (reinterpret_cast<const float*>(w_ptr) + static_cast<size_t>(t) * topk) : nullptr;
    const __nv_bfloat16* ys = reinterpret_cast<const __nv_bfloat16*>(ys_ptr);
    const __nv_bfloat16* sh = has_sh ? (reinterpret_cast<const __nv_bfloat16*>(sh_ptr) + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(out_ptr)) + static_cast<size_t>(t) * H;
    int H8 = H >> 3;
    for (int c8 = lane; c8 < H8; c8 += 32) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (has_sh) load_bf16x8(sh + c8 * 8, acc);
        for (int k = 0; k < topk; ++k) {
            int ir = inv[k];
            if (ir < 0) continue;
            float w = has_w ? wp[k] : 1.0f, v[8];
            load_bf16x8(ys + static_cast<size_t>(ir) * H_pad + c8 * 8, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += w * v[j];
        }
        store_bf16x8(out + c8 * 8, acc);
    }
}

__device__ __forceinline__ void moe_combine_bwd(
    const void* dout_ptr, const void* ys_ptr, const void* w_ptr, const void* order_ptr, const void* dys_ptr, const void* dw_ptr, int M, int H, int topk, int has_w, int need_dw
) {
    int tid = static_cast<int>(threadIdx.x), lane = tid & 31, r = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (r >= M) return;
    int ord = reinterpret_cast<const int*>(order_ptr)[r], tok = ord / topk, H8 = H >> 3;
    float w = has_w ? reinterpret_cast<const float*>(w_ptr)[ord] : 1.0f, dw_acc = 0.0f;
    const __nv_bfloat16* dout = reinterpret_cast<const __nv_bfloat16*>(dout_ptr) + static_cast<size_t>(tok) * H;
    const __nv_bfloat16* ys = need_dw ? (reinterpret_cast<const __nv_bfloat16*>(ys_ptr) + static_cast<size_t>(r) * H) : nullptr;
    __nv_bfloat16* dys = reinterpret_cast<__nv_bfloat16*>(const_cast<void*>(dys_ptr)) + static_cast<size_t>(r) * H;
    for (int c8 = lane; c8 < H8; c8 += 32) {
        if (!has_w) { reinterpret_cast<uint4*>(dys)[c8] = reinterpret_cast<const uint4*>(dout)[c8]; continue; }
        float d[8], sc[8];
        load_bf16x8(dout + c8 * 8, d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sc[j] = d[j] * w;
        store_bf16x8(dys + c8 * 8, sc);
        if (need_dw) {
            float y[8];
            load_bf16x8(ys + c8 * 8, y);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dw_acc += d[j] * y[j];
        }
    }
    if (need_dw) {
        dw_acc = warp_reduce_sum(dw_acc);
        if (lane == 0) reinterpret_cast<float*>(const_cast<void*>(dw_ptr))[ord] = dw_acc;
    }
}

__device__ __forceinline__ void tn_router_topk2_fwd(
    const void* logits_ptr, const void* weights_ptr, const void* indices_ptr, const void* cnt_be_ptr, const void* prob_be_ptr, int B, int S, int E, int need_aux
) {
    __shared__ int s_cnt[128];
    __shared__ float s_pr[128];
    int tx = static_cast<int>(threadIdx.x), lane = tx & 31, warp = tx >> 5, bx = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), gdx = static_cast<int>(gridDim.x);
    if (need_aux) { if (tx < E) { s_cnt[tx] = 0; s_pr[tx] = 0.0f; } __syncthreads(); }
    float* w_out = reinterpret_cast<float*>(const_cast<void*>(weights_ptr));
    int* idx_out = reinterpret_cast<int*>(const_cast<void*>(indices_ptr));
    for (int s_base = bx * 8; s_base < S; s_base += gdx * 8) {
        int s = s_base + warp;
        if (s < S) {
            size_t bs = static_cast<size_t>(b) * S + s;
            const float* row = reinterpret_cast<const float*>(logits_ptr) + bs * E;
            float v[4], v1 = 0.0f, v2 = 0.0f;
            int i1 = E, i2 = E;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int e = lane + j * 32; if (e < E) { v[j] = row[e]; if (i1 >= E || v[j] > v1 || (v[j] == v1 && e < i1)) { v1 = v[j]; i1 = e; } } }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) { float ov = __shfl_xor_sync(0xFFFFFFFFu, v1, off); int oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off); if (oi < E && (i1 >= E || ov > v1 || (ov == v1 && oi < i1))) { v1 = ov; i1 = oi; } }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int e = lane + j * 32; if (e < E && e != i1 && (i2 >= E || v[j] > v2 || (v[j] == v2 && e < i2))) { v2 = v[j]; i2 = e; } }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) { float ov = __shfl_xor_sync(0xFFFFFFFFu, v2, off); int oi = __shfl_xor_sync(0xFFFFFFFFu, i2, off); if (oi < E && (i2 >= E || ov > v2 || (ov == v2 && oi < i2))) { v2 = ov; i2 = oi; } }
            if (lane == 0) { float e2 = expf(v2 - v1), w1 = 1.0f / (1.0f + e2); idx_out[bs * 2 + 0] = i1; idx_out[bs * 2 + 1] = i2; w_out[bs * 2 + 0] = w1; w_out[bs * 2 + 1] = e2 * w1; }
            if (need_aux) {
                float pe[4] = {0.f, 0.f, 0.f, 0.f}, se = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (lane + j * 32 < E) { pe[j] = expf(v[j] - v1); se += pe[j]; }
                float inv_se = 1.0f / warp_reduce_sum(se);
                #pragma unroll
                for (int j = 0; j < 4; ++j) { int e = lane + j * 32; if (e < E) atomicAdd(&s_pr[e], pe[j] * inv_se); }
                if (lane == 0) { atomicAdd(&s_cnt[i1], 1); atomicAdd(&s_cnt[i2], 1); }
            }
        }
    }
    if (need_aux) {
        __syncthreads();
        if (tx < E) {
            int c = s_cnt[tx]; float p = s_pr[tx];
            if (c != 0) atomicAdd(&reinterpret_cast<int*>(const_cast<void*>(cnt_be_ptr))[b * E + tx], c);
            if (p != 0.0f) atomicAdd(&reinterpret_cast<float*>(const_cast<void*>(prob_be_ptr))[b * E + tx], p);
        }
    }
}

__device__ __forceinline__ void tn_router_aux_loss_impl(const void* cnt_be_ptr, const void* prob_be_ptr, const void* out_ptr, int BE, float alpha) {
    int tx = static_cast<int>(threadIdx.x);
    const int* cnt = reinterpret_cast<const int*>(cnt_be_ptr);
    const float* pr = reinterpret_cast<const float*>(prob_be_ptr);
    float loc = 0.0f;
    for (int i = tx; i < BE; i += 128) loc += pr[i] * static_cast<float>(cnt[i]);
    __shared__ float sm[8];
    block_reduce_sum(loc, sm);
    if (tx == 0) reinterpret_cast<float*>(const_cast<void*>(out_ptr))[0] = sm[0] * alpha;
}

__device__ __forceinline__ void tn_router_topk2_bwd(
    const void* logits_ptr, const void* weights_ptr, const void* indices_ptr, const void* dw_ptr,
    const void* cnt_be_ptr, const void* d_aux_ptr, const void* dlogits_ptr, int B, int S, int E, int has_dw, int has_aux, float alpha
) {
    int tx = static_cast<int>(threadIdx.x), lane = tx & 31, s = static_cast<int>(blockIdx.x) * 8 + (tx >> 5), b = static_cast<int>(blockIdx.y);
    if (s >= S) return;
    size_t bs = static_cast<size_t>(b) * S + s;
    const int* ind = reinterpret_cast<const int*>(indices_ptr) + bs * 2;
    int i1 = ind[0], i2 = ind[1];
    float g1 = 0.0f, g2 = 0.0f;
    if (has_dw) {
        const float *wp = reinterpret_cast<const float*>(weights_ptr) + bs * 2, *dwp = reinterpret_cast<const float*>(dw_ptr) + bs * 2;
        float w1 = wp[0], w2 = wp[1], dw1 = dwp[0], dw2 = dwp[1], dot_w = w1 * dw1 + w2 * dw2;
        g1 = w1 * (dw1 - dot_w); g2 = w2 * (dw2 - dot_w);
    }
    float* drow = reinterpret_cast<float*>(const_cast<void*>(dlogits_ptr)) + bs * E;
    if (!has_aux) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { int e = lane + j * 32; if (e < E) drow[e] = (e == i1) ? g1 : ((e == i2) ? g2 : 0.0f); }
        return;
    }
    const float* row = reinterpret_cast<const float*>(logits_ptr) + bs * E;
    float m = row[i1], scale_aux = reinterpret_cast<const float*>(d_aux_ptr)[0] * alpha;
    float pe[4] = {0.f, 0.f, 0.f, 0.f}, ga[4] = {0.f, 0.f, 0.f, 0.f}, se = 0.0f, dp = 0.0f;
    const int* cnt_b = reinterpret_cast<const int*>(cnt_be_ptr) + static_cast<size_t>(b) * E;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int e = lane + j * 32;
        if (e < E) { pe[j] = expf(row[e] - m); ga[j] = scale_aux * static_cast<float>(cnt_b[e]); se += pe[j]; dp += pe[j] * ga[j]; }
    }
    float inv_se = 1.0f / warp_reduce_sum(se), dot_p = warp_reduce_sum(dp) * inv_se;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int e = lane + j * 32;
        if (e < E) { float d = (pe[j] * inv_se) * (ga[j] - dot_p); if (e == i1) d += g1; if (e == i2) d += g2; drow[e] = d; }
    }
}
} // namespace archlab_moe
"""


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_moe_row_amax_abs_k(M: int, K: int):
    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), ActiveM: T.Tensor((1,), "int32"), inv_denom: T.float32, out_max: T.Tensor((M,), "float32")):
        with T.Kernel(T.ceildiv(M, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::row_amax_abs_impl<false>", X.data, ActiveM.data, ActiveM.data, out_max.data, M, K, inv_denom)

    return main


@tilelang.jit
def _tl_moe_quantize_nvfp4_utccp_k(M: int, K: int, k_tile: int, use_4over6: int, use_sr: int):
    m_pad = ((M + 127) // 128) * 128
    m_tiles, num_chunks, k_tiles = m_pad // 128, k_tile // 64, K // k_tile

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), outer: T.Tensor((M,), "float32"), ActiveM: T.Tensor((1,), "int32"), seed: T.uint32, Xq: T.Tensor((m_pad, K // 2), "uint8"), SF_utccp: T.Tensor((m_tiles * k_tiles, num_chunks, 128), "uint32")):
        with T.Kernel(K // 64, m_tiles, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::quantize_nvfp4_row16x4_to_utccp_impl<false>", X.data, Xq.data, SF_utccp.data, outer.data, ActiveM.data, M, K, k_tile, use_4over6, use_sr, seed)

    return main


@tilelang.jit(out_idx=[3], pass_configs=_FAST_MATH)
def _tl_segmented_row_amax_abs_k(M: int, K: int, E: int):
    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), expert_k256_range: T.Tensor((E, 2), "int32"), inv_denom: T.float32, out_max: T.Tensor((E, M), "float32")):
        with T.Kernel(T.ceildiv(M, 8), E, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::row_amax_abs_impl<true>", X.data, expert_k256_range.data, expert_k256_range.data, out_max.data, M, K, inv_denom)

    return main


@tilelang.jit
def _tl_quantize_nvfp4_segmented_utccp_k(M: int, K: int, E: int, use_4over6: int, use_sr: int):
    assert M % 128 == 0 and K % 256 == 0
    m_tiles, k_tiles = M // 128, K // 256

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), outer_e: T.Tensor((E, M), "float32"), k256_expert: T.Tensor((k_tiles,), "int32"), seed: T.uint32, Xq: T.Tensor((M, K // 2), "uint8"), SF_utccp: T.Tensor((m_tiles * k_tiles, 4, 128), "uint32")):
        with T.Kernel(K // 64, m_tiles, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::quantize_nvfp4_row16x4_to_utccp_impl<true>", X.data, Xq.data, SF_utccp.data, outer_e.data, k256_expert.data, M, K, 256, use_4over6, use_sr, seed)

    return main


def quantize_nvfp4_segmented_utccp(
    x: torch.Tensor,
    expert_k256_range: torch.Tensor,
    k256_expert: torch.Tensor,
    *,
    use_4over6: bool = True,
    use_sr: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize transposed weight-grad buffer segmented across experts into UTCCP NVFP4."""
    m, k = int(x.shape[0]), int(x.shape[1])
    e = int(expert_k256_range.shape[0])
    assert m % 128 == 0 and k % 256 == 0
    denom = 6.0 * 256.0 if use_4over6 else 6.0 * 448.0
    xc = x.contiguous()
    outer_e = _tl_segmented_row_amax_abs_k(m, k, e)(xc, expert_k256_range, 1.0 / denom)
    xq = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    sf = torch.empty(((m // 128) * (k // 256), 4, 128), device=x.device, dtype=torch.uint32)
    _tl_quantize_nvfp4_segmented_utccp_k(m, k, e, int(bool(use_4over6)), int(bool(use_sr)))(
        xc, outer_e, k256_expert, int(seed) & 0xFFFFFFFF, xq, sf
    )
    return xq, sf, outer_e


@tilelang.jit
def _tl_moe_bf16_to_mxfp8_utccp_k(M: int, K: int, use_sr: int):
    m_pad = ((M + 127) // 128) * 128
    m_tiles, k_tiles = m_pad // 128, K // 256

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), ActiveM: T.Tensor((1,), "int32"), seed: T.uint32, Xq: T.Tensor((m_pad, K), "float8_e4m3fn"), SF_utccp: T.Tensor((m_tiles * k_tiles, 2, 128), "uint32")):
        with T.Kernel(K // 128, m_tiles, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::bf16_to_mxfp8_row128_to_utccp", X.data, Xq.data, SF_utccp.data, ActiveM.data, M, K, use_sr, seed)

    return main


@tilelang.jit
def _tl_moe_bf16_to_mxfp8_transpose_utccp_k(M: int, K: int, use_sr: int):
    assert K % 128 == 0 and M % 256 == 0
    k_tiles, m_tiles_out = K // 128, M // 256

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), ActiveM: T.Tensor((1,), "int32"), seed: T.uint32, XT: T.Tensor((K, M), "float8_e4m3fn"), SFT_utccp: T.Tensor((k_tiles * m_tiles_out, 2, 128), "uint32")):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            smem = T.alloc_shared((128 * 136,), "uint16")
            T.call_extern("void", "archlab_moe::bf16_to_mxfp8_transpose_128x128_utccp", X.data, XT.data, SFT_utccp.data, smem.data, ActiveM.data, M, K, use_sr, seed)

    return main


@tilelang.jit
def _tl_moe_bf16_to_mxfp8_dual_utccp_k(M: int, K: int, use_sr: int, rng_rows: int):
    assert K % 256 == 0 and M % 256 == 0
    m_tiles, k_tiles, k_tiles_t, m_tiles_t = M // 128, K // 256, K // 128, M // 256

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), ActiveM: T.Tensor((1,), "int32"), seed: T.uint32, Xq: T.Tensor((M, K), "float8_e4m3fn"), SF_utccp: T.Tensor((m_tiles * k_tiles, 2, 128), "uint32"), XT: T.Tensor((K, M), "float8_e4m3fn"), SFT_utccp: T.Tensor((k_tiles_t * m_tiles_t, 2, 128), "uint32")):
        with T.Kernel(M // 128, K // 128, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            smem = T.alloc_shared((128 * 136,), "uint16")
            T.call_extern("void", "archlab_moe::bf16_to_mxfp8_dual_128x128_utccp", X.data, Xq.data, SF_utccp.data, XT.data, SFT_utccp.data, smem.data, ActiveM.data, M, K, use_sr, seed, rng_rows)

    return main


@tilelang.jit
def _tl_batched_nvfp4_to_mxfp8_sr_transpose_core_k(E: int, M: int, K: int, k_tile_in: int, use_sr: int, rng_rows: int):
    assert M % 256 == 0 and K % k_tile_in == 0 and K % 256 == 0
    k_tiles_in, m_tiles_in, num_chunks_in = K // k_tile_in, M // 128, k_tile_in // 64
    k_tiles_out, m_tiles_out = K // 128, M // 256

    @T.prim_func
    def main(Xq: T.Tensor((E * M, K // 2), "uint8"), SFX_utccp: T.Tensor((E * m_tiles_in * k_tiles_in, num_chunks_in, 128), "uint32"), outer_x: T.Tensor((E * M,), "float32"), seed: T.uint32, XT: T.Tensor((E * K, M), "float8_e4m3fn"), SFT_utccp: T.Tensor((E * k_tiles_out * m_tiles_out, 2, 128), "uint32"), ActiveM: T.Tensor((1,), "int32")):
        with T.Kernel(M // 128, K // 128, E, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            smem = T.alloc_shared((128 * 132,), "float32")
            T.call_extern("void", "archlab_moe::batched_nvfp4_to_mxfp8_sr_transpose_128x128", Xq.data, SFX_utccp.data, outer_x.data, XT.data, SFT_utccp.data, smem.data, ActiveM.data, M, K, k_tile_in, use_sr, seed, rng_rows)

    return main


@tilelang.jit
def _tl_batched_mxfp8_to_mxfp8_transpose_core_k(E: int, M: int, K: int):
    assert M % 256 == 0 and K % 256 == 0
    k_tiles_in, m_tiles_in, k_tiles_out, m_tiles_out = K // 256, M // 128, K // 128, M // 256

    @T.prim_func
    def main(Xq: T.Tensor((E * M, K), "float8_e4m3fn"), SFX_utccp: T.Tensor((E * m_tiles_in * k_tiles_in, 2, 128), "uint32"), XT: T.Tensor((E * K, M), "float8_e4m3fn"), SFT_utccp: T.Tensor((E * k_tiles_out * m_tiles_out, 2, 128), "uint32"), ActiveM: T.Tensor((1,), "int32")):
        with T.Kernel(M // 128, K // 128, E, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            smem = T.alloc_shared((128 * 132,), "float32")
            T.call_extern("void", "archlab_moe::batched_mxfp8_to_mxfp8_transpose_128x128", Xq.data, SFX_utccp.data, XT.data, SFT_utccp.data, smem.data, ActiveM.data, M, K)

    return main


@tilelang.jit(out_idx=[4])
def _tl_batched_nvfp4_dequant_transpose_bf16_core_k(E: int, M: int, K: int, k_tile_in: int):
    assert M % 128 == 0 and K % k_tile_in == 0
    k_tiles_in, m_tiles_in, num_chunks_in = K // k_tile_in, M // 128, k_tile_in // 64

    @T.prim_func
    def main(Xq: T.Tensor((E * M, K // 2), "uint8"), SFX_utccp: T.Tensor((E * m_tiles_in * k_tiles_in, num_chunks_in, 128), "uint32"), outer_x: T.Tensor((E * M,), "float32"), ActiveM: T.Tensor((1,), "int32"), XT: T.Tensor((E * K, M), "bfloat16")):
        with T.Kernel(M // 128, K // 128, E, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            smem = T.alloc_shared((128 * 136,), "uint16")
            T.call_extern("void", "archlab_moe::batched_nvfp4_dequant_transpose_bf16_128x128", Xq.data, SFX_utccp.data, outer_x.data, XT.data, smem.data, ActiveM.data, M, K, k_tile_in)

    return main


def _tl_batched_nvfp4_to_mxfp8_sr_transpose_k(E: int, M: int, K: int, k_tile_in: int, use_sr: int, active_m=None, rng_rows=None):
    kern = _tl_batched_nvfp4_to_mxfp8_sr_transpose_core_k(E, M, K, k_tile_in, use_sr, M if rng_rows is None else rng_rows)
    return lambda xq, sfx, ox, s, xt, sft: kern(xq, sfx, ox, s, xt, sft, active_m if active_m is not None else _active_m_t(xq.device, M))


def _tl_batched_mxfp8_to_mxfp8_transpose_k(E: int, M: int, K: int, active_m=None):
    kern = _tl_batched_mxfp8_to_mxfp8_transpose_core_k(E, M, K)
    return lambda xq, sfx, xt, sft: kern(xq, sfx, xt, sft, active_m if active_m is not None else _active_m_t(xq.device, M))


def _tl_batched_nvfp4_dequant_transpose_bf16_k(E: int, M: int, K: int, k_tile_in: int, active_m=None):
    kern = _tl_batched_nvfp4_dequant_transpose_bf16_core_k(E, M, K, k_tile_in)
    return lambda xq, sfx, ox: kern(xq, sfx, ox, active_m if active_m is not None else _active_m_t(xq.device, M))


@tilelang.jit(out_idx=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], pass_configs=_FAST_MATH)
def _tl_moe_build_meta_k(E: int, m_upper: int):
    assert m_upper % 256 == 0
    num_m_tiles, num_k256 = m_upper // 128, m_upper // 256

    @T.prim_func
    def main(
        Counts: T.Tensor((E,), "int32"), SrcOff: T.Tensor((E,), "int32"), DstOff: T.Tensor((E,), "int32"),
        TileExpert: T.Tensor((num_m_tiles,), "int32"), TileMTile: T.Tensor((num_m_tiles,), "int32"),
        ExpertK256: T.Tensor((E, 2), "int32"), K256Expert: T.Tensor((num_k256,), "int32"), ActiveM: T.Tensor((1,), "int32"),
        RowValid: T.Tensor((m_upper,), "uint8"), P2S: T.Tensor((m_upper,), "int32"), S2P: T.Tensor((m_upper,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_build_meta_impl", Counts.data, SrcOff.data, DstOff.data, TileExpert.data, TileMTile.data, ExpertK256.data, K256Expert.data, ActiveM.data, RowValid.data, P2S.data, S2P.data, E, num_m_tiles, m_upper)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_direct_pack_k(h_in: int, h_pad: int, topk: int, has_w: int, has_outer: int, bwd_post_w: int, need_dw: int, has_inv: int, inv_denom: float):
    assert h_in % 8 == 0 and h_pad >= h_in
    t_tok, m, m_upper = T.dynamic("T_tok"), T.dynamic("M"), T.dynamic("m_upper")
    w_len = T.dynamic("W_len") if has_w else 1
    yp_m = m_upper if (bwd_post_w and has_w and need_dw) else 1
    yp_h = h_pad if (bwd_post_w and has_w and need_dw) else 1
    wp_len = m_upper if (has_w and not bwd_post_w) else 1
    o_len = m_upper if has_outer else 1
    dw_len = T.dynamic("DW_len") if (bwd_post_w and has_w and need_dw) else 1
    inv_len = T.dynamic("INV_len") if has_inv else 1

    @T.prim_func
    def main(
        X: T.Tensor((t_tok, h_in), "bfloat16"), W: T.Tensor((w_len,), "float32"), Order: T.Tensor((m,), "int32"),
        P2S: T.Tensor((m_upper,), "int32"), ActiveM: T.Tensor((1,), "int32"), YPad: T.Tensor((yp_m, yp_h), "bfloat16"),
        XPad: T.Tensor((m_upper, h_pad), "bfloat16"), WPad: T.Tensor((wp_len,), "float32"), Outer: T.Tensor((o_len,), "float32"),
        DW: T.Tensor((dw_len,), "float32"), InvRow: T.Tensor((inv_len,), "int32"),
    ):
        with T.Kernel(m_upper, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_direct_pack_row", X.data, W.data, Order.data, P2S.data, ActiveM.data, YPad.data, XPad.data, WPad.data, Outer.data, DW.data, InvRow.data, h_in, h_pad, topk, has_w, has_outer, bwd_post_w, need_dw, has_inv, inv_denom)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_pack_pad_k(E: int, cols_in: int, cols_pad: int, has_prob: int, direction: int):
    assert cols_in % 8 == 0 and cols_pad >= cols_in
    m_in, m_out, p_in, p_out = T.dynamic("M_in"), T.dynamic("M_out"), T.dynamic("P_in"), T.dynamic("P_out")
    in_w, out_w = (cols_in, cols_pad) if direction == 0 else (cols_pad, cols_in)
    grid_y = min(128, max(16, 2048 // max(1, E)))

    @T.prim_func
    def main(In: T.Tensor((m_in, in_w), "bfloat16"), Out: T.Tensor((m_out, out_w), "bfloat16"), Counts: T.Tensor((E,), "int32"), SrcOff: T.Tensor((E,), "int32"), DstOff: T.Tensor((E,), "int32"), ProbIn: T.Tensor((p_in,), "float32"), ProbOut: T.Tensor((p_out,), "float32")):
        with T.Kernel(E, grid_y, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_pack_pad_row", In.data, Out.data, Counts.data, SrcOff.data, DstOff.data, ProbIn.data, ProbOut.data, cols_in, cols_pad, has_prob, direction)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_prob_soft_swiglu_fwd_k(I_act: int, I_pad: int, has_prob: int, has_outer: int, g_cap: float, u_cap: float, inv_denom: float):
    assert I_act % 8 == 0 and I_pad >= I_act
    m = T.dynamic("M")
    p_m, o_m, nthr = (m if has_prob else 1), (m if has_outer else 1), (128 if I_pad <= 1024 else 256)

    @T.prim_func
    def main(GU: T.Tensor((m, 2 * I_pad), "bfloat16"), Prob: T.Tensor((p_m,), "float32"), ActiveM: T.Tensor((1,), "int32"), RowValid: T.Tensor((m,), "uint8"), Out: T.Tensor((m, I_pad), "bfloat16"), Outer: T.Tensor((o_m,), "float32")):
        with T.Kernel(m, threads=nthr):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::prob_soft_swiglu_fwd_row", GU.data, Prob.data, ActiveM.data, RowValid.data, Out.data, Outer.data, I_act, I_pad, has_prob, has_outer, g_cap, u_cap, inv_denom)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_prob_soft_swiglu_bwd_k(I_act: int, I_pad: int, has_prob: int, g_cap: float, u_cap: float):
    assert I_act % 8 == 0 and I_pad >= I_act
    m = T.dynamic("M")
    p_m, nthr = (m if has_prob else 1), (128 if I_pad <= 1024 else 256)

    @T.prim_func
    def main(DY: T.Tensor((m, I_pad), "bfloat16"), GU: T.Tensor((m, 2 * I_pad), "bfloat16"), Prob: T.Tensor((p_m,), "float32"), ActiveM: T.Tensor((1,), "int32"), RowValid: T.Tensor((m,), "uint8"), DGU: T.Tensor((m, 2 * I_pad), "bfloat16"), DProb: T.Tensor((p_m,), "float32")):
        with T.Kernel(m, threads=nthr):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::prob_soft_swiglu_bwd_row", DY.data, GU.data, Prob.data, ActiveM.data, RowValid.data, DGU.data, DProb.data, I_act, I_pad, has_prob, g_cap, u_cap)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_gather_fwd_k(H: int, topk: int, has_w: int):
    t_tok, m = T.dynamic("T_tok"), T.dynamic("M")
    w_len = m if has_w else 1

    @T.prim_func
    def main(X: T.Tensor((t_tok, H), "bfloat16"), W: T.Tensor((w_len,), "float32"), Order: T.Tensor((m,), "int32"), XOut: T.Tensor((m, H), "bfloat16"), WOut: T.Tensor((w_len,), "float32"), InvOrder: T.Tensor((m,), "int32")):
        with T.Kernel(T.ceildiv(m, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_gather_fwd", X.data, W.data, Order.data, XOut.data, WOut.data, InvOrder.data, m, H, topk, has_w)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_gather_bwd_k(H: int, H_pad: int, topk: int, has_dw: int):
    t_tok, m, m_rows = T.dynamic("T_tok"), T.dynamic("M"), T.dynamic("M_rows")
    w_len, dw_rows = (m if has_dw else 1), (m_rows if has_dw else 1)

    @T.prim_func
    def main(DXS: T.Tensor((m_rows, H_pad), "bfloat16"), DWS: T.Tensor((dw_rows,), "float32"), InvOrder: T.Tensor((m,), "int32"), DX: T.Tensor((t_tok, H), "bfloat16"), DW: T.Tensor((w_len,), "float32")):
        with T.Kernel(T.ceildiv(t_tok, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_gather_bwd", DXS.data, DWS.data, InvOrder.data, DX.data, DW.data, t_tok, H, H_pad, topk, has_dw)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_combine_fwd_k(H: int, H_pad: int, topk: int, has_w: int, has_sh: int):
    t_tok, m, m_rows = T.dynamic("T_tok"), T.dynamic("M"), T.dynamic("M_rows")
    w_len, s_t, s_h = (T.dynamic("W_len") if has_w else 1), (t_tok if has_sh else 1), (H if has_sh else 1)

    @T.prim_func
    def main(YS: T.Tensor((m_rows, H_pad), "bfloat16"), W: T.Tensor((w_len,), "float32"), InvOrder: T.Tensor((m,), "int32"), Shared: T.Tensor((s_t, s_h), "bfloat16"), Out: T.Tensor((t_tok, H), "bfloat16")):
        with T.Kernel(T.ceildiv(t_tok, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_combine_fwd", YS.data, W.data, InvOrder.data, Shared.data, Out.data, t_tok, H, H_pad, topk, has_w, has_sh)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_moe_combine_bwd_k(H: int, topk: int, has_w: int, need_dw: int):
    t_tok, m = T.dynamic("T_tok"), T.dynamic("M")
    ys_m, w_len, dw_len = (m if need_dw else 1), (m if has_w else 1), (m if need_dw else 1)

    @T.prim_func
    def main(DOut: T.Tensor((t_tok, H), "bfloat16"), YS: T.Tensor((ys_m, H), "bfloat16"), W: T.Tensor((w_len,), "float32"), Order: T.Tensor((m,), "int32"), DYS: T.Tensor((m, H), "bfloat16"), DW: T.Tensor((dw_len,), "float32")):
        with T.Kernel(T.ceildiv(m, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::moe_combine_bwd", DOut.data, YS.data, W.data, Order.data, DYS.data, DW.data, m, H, topk, has_w, need_dw)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_tn_router_topk2_fwd_k(E: int, need_aux: int):
    assert E <= 128
    b, s = T.dynamic("B"), T.dynamic("S")
    be_b, be_e = (b if need_aux else 1), (E if need_aux else 1)
    grid_s = 32 if need_aux else T.ceildiv(s, 8)

    @T.prim_func
    def main(Logits: T.Tensor((b, s, E), "float32"), Weights: T.Tensor((b, s, 2), "float32"), Indices: T.Tensor((b, s, 2), "int32"), CntBE: T.Tensor((be_b, be_e), "int32"), ProbBE: T.Tensor((be_b, be_e), "float32")):
        with T.Kernel(grid_s, b, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::tn_router_topk2_fwd", Logits.data, Weights.data, Indices.data, CntBE.data, ProbBE.data, b, s, E, need_aux)

    return main


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_tn_router_aux_loss_k(BE: int, alpha: float):
    @T.prim_func
    def main(CntBE: T.Tensor((BE,), "int32"), ProbBE: T.Tensor((BE,), "float32"), Out: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=128):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::tn_router_aux_loss_impl", CntBE.data, ProbBE.data, Out.data, BE, alpha)

    return main


@tilelang.jit(pass_configs=_FAST_MATH)
def _tl_tn_router_topk2_bwd_k(E: int, has_dw: int, has_aux: int, alpha: float):
    assert E <= 128
    b, s = T.dynamic("B"), T.dynamic("S")
    be_b, be_e = (b if has_aux else 1), (E if has_aux else 1)
    dw_b, dw_s, dw_k = (b if has_dw else 1), (s if has_dw else 1), (2 if has_dw else 1)

    @T.prim_func
    def main(Logits: T.Tensor((b, s, E), "float32"), Weights: T.Tensor((dw_b, dw_s, dw_k), "float32"), Indices: T.Tensor((b, s, 2), "int32"), DW: T.Tensor((dw_b, dw_s, dw_k), "float32"), CntBE: T.Tensor((be_b, be_e), "int32"), DAux: T.Tensor((1,), "float32"), DLogits: T.Tensor((b, s, E), "float32")):
        with T.Kernel(T.ceildiv(s, 8), b, threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::tn_router_topk2_bwd", Logits.data, Weights.data, Indices.data, DW.data, CntBE.data, DAux.data, DLogits.data, b, s, E, has_dw, has_aux, alpha)

    return main


class MoeGatherFn(torch.autograd.Function):
    """Differentiable TileLang MoE token gather + inverse scatter map."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_opt: torch.Tensor | None, order_i32: torch.Tensor, topk: int):
        m, h, t_tok, has_w = int(order_i32.numel()), int(x.shape[-1]), int(x.shape[0]), int(w_opt is not None)
        ctx.meta = (m, t_tok, h, int(topk), has_w, x.dtype, w_opt.dtype if has_w else torch.float32)
        if m == 0:
            ctx.save_for_backward()
            return x.new_empty((0, h)), (w_opt.new_empty((0,)) if has_w else None), order_i32.new_empty((0,), dtype=torch.int32)
        if not (x.is_cuda and x.dtype == torch.bfloat16 and h % 8 == 0):
            ord_l = order_i32.long()
            inv = torch.empty_like(order_i32, dtype=torch.int32)
            inv[ord_l] = torch.arange(m, device=x.device, dtype=torch.int32)
            ctx.save_for_backward(inv)
            ctx.mark_non_differentiable(inv)
            return x[torch.div(ord_l, topk, rounding_mode="floor")], (w_opt[ord_l] if has_w else None), inv
        xc, oc = x.contiguous(), order_i32.to(torch.int32).contiguous()
        xo = torch.empty((m, h), device=x.device, dtype=torch.bfloat16)
        inv = torch.empty((m,), device=x.device, dtype=torch.int32)
        w_in = w_opt.float().contiguous() if has_w else _dummy_f32(x.device)
        wo = torch.empty((m,), device=x.device, dtype=torch.float32) if has_w else _dummy_f32(x.device)
        _tl_moe_gather_fwd_k(h, int(topk), has_w)(xc, w_in, oc, xo, wo, inv)
        ctx.save_for_backward(inv)
        ctx.mark_non_differentiable(inv)
        return xo, (wo if has_w else None), inv

    @staticmethod
    def backward(ctx, dx_s, dw_s, _dinv):
        m, t_tok, h, topk, has_w, x_dt, w_dt = ctx.meta
        if m == 0:
            return dx_s.new_zeros((t_tok, h), dtype=x_dt), (dx_s.new_zeros((0,), dtype=w_dt) if has_w else None), None, None
        (inv,) = ctx.saved_tensors
        need_dw = int(bool(has_w and dw_s is not None and ctx.needs_input_grad[1]))
        if not (dx_s.is_cuda and dx_s.dtype == torch.bfloat16 and h % 8 == 0):
            dx = dx_s[inv.long()].view(t_tok, topk, h).float().sum(dim=1).to(x_dt)
            dw = (dw_s[inv.long()].to(w_dt) if need_dw else None)
            return dx, dw, None, None
        dx = torch.empty((t_tok, h), device=dx_s.device, dtype=torch.bfloat16)
        df = _dummy_f32(dx_s.device)
        dws = dw_s.float().contiguous() if need_dw else df
        dw = torch.empty((m,), device=dx_s.device, dtype=torch.float32) if need_dw else df
        _tl_moe_gather_bwd_k(h, h, topk, need_dw)(dx_s.contiguous(), dws, inv, dx, dw)
        return dx.to(x_dt), (dw.to(w_dt) if need_dw else None), None, None


class MoeCombineFn(torch.autograd.Function):
    """Differentiable TileLang MoE token weighted combine + optional shared expert sum."""

    @staticmethod
    def forward(ctx, y_sorted: torch.Tensor, w_opt: torch.Tensor | None, inv_order_i32: torch.Tensor, order_i32: torch.Tensor, shared_opt: torch.Tensor | None, topk: int):
        m, h = int(y_sorted.shape[0]), int(y_sorted.shape[-1])
        t_tok = int(order_i32.numel()) // int(topk)
        has_w, has_sh = int(w_opt is not None), int(shared_opt is not None)
        ctx.meta = (m, t_tok, h, int(topk), has_w, has_sh, y_sorted.dtype, w_opt.dtype if has_w else torch.float32, shared_opt.dtype if has_sh else y_sorted.dtype)
        if m == 0:
            ctx.save_for_backward()
            return shared_opt.to(y_sorted.dtype) if has_sh else y_sorted.new_zeros((t_tok, h))
        if not (y_sorted.is_cuda and y_sorted.dtype == torch.bfloat16 and h % 8 == 0):
            yg = y_sorted[inv_order_i32.long()].view(t_tok, topk, h).float()
            if has_w:
                yg = yg * w_opt.float().view(t_tok, topk, 1)
            out = yg.sum(dim=1)
            if has_sh:
                out = out + shared_opt.float()
            ctx.save_for_backward(*((y_sorted, w_opt, order_i32) if has_w else (order_i32,)))
            return out.to(y_sorted.dtype)
        yc, inv_c, ord_c = y_sorted.contiguous(), inv_order_i32.to(torch.int32).contiguous(), order_i32.to(torch.int32).contiguous()
        w_in = w_opt.float().contiguous() if has_w else _dummy_f32(y_sorted.device)
        sh_in = shared_opt.to(torch.bfloat16).contiguous() if has_sh else _dummy_tensor(y_sorted.device, torch.bfloat16, (1, 1))
        out = torch.empty((t_tok, h), device=y_sorted.device, dtype=torch.bfloat16)
        _tl_moe_combine_fwd_k(h, h, int(topk), has_w, has_sh)(yc, w_in, inv_c, sh_in, out)
        ctx.save_for_backward(*((yc, w_in, ord_c) if has_w else (ord_c,)))
        return out

    @staticmethod
    def backward(ctx, dout):
        m, t_tok, h, topk, has_w, has_sh, y_dt, w_dt, sh_dt = ctx.meta
        if m == 0:
            return dout.new_empty((0, h), dtype=y_dt), (dout.new_empty((0,), dtype=w_dt) if has_w else None), None, None, (dout.to(sh_dt) if has_sh else None), None
        need_dw = int(bool(has_w and ctx.needs_input_grad[1]))
        dsh = dout.to(sh_dt) if (has_sh and ctx.needs_input_grad[4]) else None
        if not (ctx.needs_input_grad[0] or need_dw):
            return None, None, None, None, dsh, None
        if has_w:
            yc, w_in, ord_c = ctx.saved_tensors
        else:
            (ord_c,) = ctx.saved_tensors
            yc, w_in = _dummy_tensor(dout.device, torch.bfloat16, (1, h)), _dummy_f32(dout.device)
        if not (dout.is_cuda and dout.dtype == torch.bfloat16 and h % 8 == 0):
            ord_l = ord_c.long()
            tok = torch.div(ord_l, topk, rounding_mode="floor")
            do_tok = dout.float()[tok]
            dys = (do_tok * w_in.float()[ord_l, None] if has_w else do_tok).to(y_dt)
            dw = None
            if need_dw:
                dw = torch.empty((m,), device=dout.device, dtype=w_dt)
                dw[ord_l] = (do_tok * yc.float()).sum(dim=-1).to(w_dt)
            return dys, dw, None, None, dsh, None
        dys = torch.empty((m, h), device=dout.device, dtype=torch.bfloat16)
        dw = torch.empty((m,), device=dout.device, dtype=torch.float32) if need_dw else _dummy_f32(dout.device)
        ys_in = yc if need_dw else _dummy_tensor(dout.device, torch.bfloat16, (1, h))
        _tl_moe_combine_bwd_k(h, topk, has_w, need_dw)(dout.contiguous(), ys_in, w_in, ord_c, dys, dw)
        return dys.to(y_dt), (dw.to(w_dt) if need_dw else None), None, None, dsh, None


def _rht32_s2f6_stride(K: int) -> int:
    assert K % 32 == 0
    return (((K // 32) * 33 + 15) // 16) * 16


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_rht32_s2f6_token_pack_k(K: int, use_rht: int = 1):
    assert K % 32 == 0
    nb, stride_bytes, m = K // 32, _rht32_s2f6_stride(K), T.dynamic("M")

    @T.prim_func
    def main(X: T.Tensor((m, K), "bfloat16"), sign_mask: T.uint32, Buf: T.Tensor((m, stride_bytes), "uint8")):
        with T.Kernel(T.ceildiv(m * nb, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::rht32_s2f6_token_pack_row", X.data, Buf.data, m, K, stride_bytes, sign_mask, use_rht)

    return main


@tilelang.jit(out_idx=[2], pass_configs=_FAST_MATH)
def _tl_rht32_s2f6_token_unpack_k(K: int, use_rht: int = 1):
    assert K % 32 == 0
    nb, stride_bytes, m = K // 32, _rht32_s2f6_stride(K), T.dynamic("M")

    @T.prim_func
    def main(Buf: T.Tensor((m, stride_bytes), "uint8"), sign_mask: T.uint32, Out: T.Tensor((m, K), "bfloat16")):
        with T.Kernel(T.ceildiv(m * nb, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::rht32_s2f6_token_unpack_row", Buf.data, Out.data, m, K, stride_bytes, sign_mask, use_rht)

    return main


def _nvfp4_comm_layout(K: int) -> tuple[int, int]:
    assert K % 32 == 0
    outer_off = (((K // 2 + K // 16) + 3) // 4) * 4
    return ((outer_off + 4 + 15) // 16) * 16, outer_off


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_nvfp4_comm_pack_k(K: int, use_4over6: int = 1):
    stride_bytes, outer_off = _nvfp4_comm_layout(K)
    m = T.dynamic("M")

    @T.prim_func
    def main(X: T.Tensor((m, K), "bfloat16"), Buf: T.Tensor((m, stride_bytes), "uint8")):
        with T.Kernel(T.ceildiv(m, 8), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::nvfp4_comm_token_pack_row", X.data, Buf.data, m, K, stride_bytes, outer_off, use_4over6)

    return main


@tilelang.jit(out_idx=[1], pass_configs=_FAST_MATH)
def _tl_nvfp4_comm_unpack_k(K: int):
    stride_bytes, outer_off = _nvfp4_comm_layout(K)
    nb16, m = K // 16, T.dynamic("M")

    @T.prim_func
    def main(Buf: T.Tensor((m, stride_bytes), "uint8"), Out: T.Tensor((m, K), "bfloat16")):
        with T.Kernel(T.ceildiv(m * nb16, 256), threads=256):
            T.import_source(QUANT_MOE_CUDA)
            T.call_extern("void", "archlab_moe::nvfp4_comm_token_unpack_row", Buf.data, Out.data, m, K, stride_bytes, outer_off)

    return main


def pack_rht32_s2f6_tokens(x: torch.Tensor, sign_mask: int, *, use_rht: bool = True) -> torch.Tensor:
    """Pack `[M, K]` BF16 tokens with optional width-32 RHT + UE8M0 S2F6 quantization for EP all-to-all."""
    k = int(x.shape[-1])
    x2 = x.contiguous().reshape(-1, k).to(torch.bfloat16)
    stride = _rht32_s2f6_stride(k)
    if x2.shape[0] == 0:
        return torch.empty((0, stride), device=x.device, dtype=torch.uint8)
    return _tl_rht32_s2f6_token_pack_k(k, int(bool(use_rht)))(x2, int(sign_mask) & 0xFFFFFFFF)


def unpack_rht32_s2f6_tokens(buf: torch.Tensor, k: int, sign_mask: int, *, use_rht: bool = True) -> torch.Tensor:
    """Unpack UE8M0 S2F6 EP packet buffer back to `[M, K]` BF16 tokens."""
    if buf.shape[0] == 0:
        return torch.empty((0, k), device=buf.device, dtype=torch.bfloat16)
    return _tl_rht32_s2f6_token_unpack_k(k, int(bool(use_rht)))(buf.contiguous(), int(sign_mask) & 0xFFFFFFFF)


def pack_nvfp4_comm_tokens(x: torch.Tensor, *, use_4over6: bool = True) -> torch.Tensor:
    """Pack `[M, K]` BF16 tokens into per-token NVFP4 EP communication packets."""
    k = int(x.shape[-1])
    x2 = x.contiguous().reshape(-1, k).to(torch.bfloat16)
    stride, _ = _nvfp4_comm_layout(k)
    if x2.shape[0] == 0:
        return torch.empty((0, stride), device=x.device, dtype=torch.uint8)
    return _tl_nvfp4_comm_pack_k(k, int(bool(use_4over6)))(x2)


def unpack_nvfp4_comm_tokens(buf: torch.Tensor, k: int) -> torch.Tensor:
    """Unpack NVFP4 EP communication packet buffer back to `[M, K]` BF16 tokens."""
    if buf.shape[0] == 0:
        return torch.empty((0, k), device=buf.device, dtype=torch.bfloat16)
    return _tl_nvfp4_comm_unpack_k(k)(buf.contiguous())


def apply_student_quantization(
    model: nn.Module,
    precision: str,
    *,
    fp4_tail_layers: int = -1,
    use_sr: bool = True,
    use_4over6: bool = True,
    nvfp4_bwd: bool = False,
    comm_quant: bool = True,
    use_rht_comm: bool = True,
    quantize_trunk: str = "all",
    quantize_vision: bool = False,
) -> dict[str, object]:
    """Configure grouped MoE precision and wrap dense decoder projections with `QuantizedLinear`.

    ``quantize_trunk`` modes:
      - ``"moe_only"``: quantize only routed grouped MoE experts (dense projections stay BF16).
      - ``"all"``: quantize both MoE experts and eligible dense trunk projections in ``layer_mode``.
      - ``"paper_hybrid"``: MiniMax-M4 / Inkling-2 paper recipe — routed MoE experts in NVFP4
        (body layers) and MXFP8 (tail layers), non-routed dense trunk projections and shared
        experts always in MXFP8 (never NVFP4).
    """
    if quantize_trunk not in ("all", "moe_only", "paper_hybrid"):
        raise ValueError(f"unknown quantize_trunk: {quantize_trunk!r}")
    norm_mode, implied_bwd = _normalize_precision_mode(precision)
    eff_nvfp4_bwd = bool(nvfp4_bwd or implied_bwd or norm_mode == "nvfp4-naive")
    outer_backbone = getattr(model, "model", model)
    backbone = getattr(outer_backbone, "language_model", outer_backbone)
    layers = backbone.layers
    if norm_mode == "bf16":
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and getattr(mlp, "_is_grouped_moe", False):
                mlp.quant_mode = "bf16"
                mlp.use_sr = False
                mlp.use_4over6 = False
                mlp.nvfp4_bwd = False
                mlp.comm_quant = False
                mlp.use_rht_comm = False
        return {
            "precision": "bf16",
            "quantize_trunk": quantize_trunk,
            "quantized_modules": 0,
            "quantized_moe_blocks": 0,
            "quantized_vision_modules": 0,
            "tail_mxfp8_layers": [],
            "dense_mode": "bf16",
            "use_sr": False,
            "use_4over6": False,
            "nvfp4_bwd": False,
            "comm_quant": False,
            "use_rht_comm": False,
        }
    n_layers = len(layers)
    tail = math.ceil(n_layers / 6) if (fp4_tail_layers < 0 and norm_mode == "nvfp4-4bit") else max(0, min(n_layers, int(fp4_tail_layers)))
    custom_tail = getattr(backbone, "_tail_bank_indices", None)
    if norm_mode in ("nvfp4-4bit", "nvfp4-naive"):
        if custom_tail is not None:
            tail_indices = list(custom_tail[-tail:]) if tail > 0 else []
        else:
            tail_indices = list(range(max(0, n_layers - tail), n_layers))
    else:
        tail_indices = []
    eff_comm_quant = bool(comm_quant) if norm_mode == "nvfp4-4bit" else False
    eff_rht_comm = bool(use_rht_comm) if eff_comm_quant else False
    replaced = 0
    moe_configured = 0
    vision_replaced = 0
    wrap_dense = quantize_trunk in ("all", "paper_hybrid")
    dense_always_mxfp8 = quantize_trunk == "paper_hybrid"
    for idx, layer in enumerate(layers):
        layer_mode = "mxfp8" if (norm_mode == "mxfp8" or idx in tail_indices) else norm_mode
        dense_mode = "mxfp8" if dense_always_mxfp8 else layer_mode
        dense_use_sr = False if dense_mode == "mxfp8" else (bool(use_sr) and norm_mode != "nvfp4-naive")
        dense_use_4o6 = False if dense_mode == "mxfp8" else (bool(use_4over6) and dense_mode == "nvfp4-4bit")
        dense_nvfp4_bwd = False if dense_mode == "mxfp8" else eff_nvfp4_bwd
        targets = []
        attn = getattr(layer, "self_attn", None)
        if attn is not None and wrap_dense:
            attn_native = getattr(attn, "native", None)
            holders = [attn_native, attn] if isinstance(attn_native, nn.Module) else [attn]
            attn_mla = getattr(attn, "mla", None)
            if isinstance(attn_mla, nn.Module):
                holders.append(attn_mla)
            for holder in holders:
                if isinstance(holder, nn.Module):
                    for attr in ("qkv_proj", "o_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "kv_down_proj", "kv_up_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "qkv", "proj"):
                        sub = holder._modules.get(attr)
                        if isinstance(sub, nn.Linear) and not getattr(sub, "_is_quantized_linear", False) and sub.bias is None and sub.in_features >= 256 and sub.out_features >= 256:
                            targets.append((holder, attr, sub))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            if getattr(mlp, "_is_grouped_moe", False):
                mlp.quant_mode = layer_mode
                mlp.use_sr = bool(use_sr) and norm_mode != "nvfp4-naive"
                mlp.use_4over6 = bool(use_4over6) and layer_mode == "nvfp4-4bit"
                mlp.nvfp4_bwd = eff_nvfp4_bwd
                mlp.comm_quant = eff_comm_quant and (getattr(mlp, "ep_size", 1) > 1)
                mlp.use_rht_comm = eff_rht_comm
                moe_configured += 1
            if wrap_dense and isinstance(mlp, nn.Module):
                for attr in ("gate_up_proj", "down_proj", "gate_proj", "up_proj", "fc1", "fc2"):
                    sub = mlp._modules.get(attr)
                    if isinstance(sub, nn.Linear) and not getattr(sub, "_is_quantized_linear", False) and sub.bias is None and sub.in_features >= 256 and sub.out_features >= 256:
                        targets.append((mlp, attr, sub))
            shared = getattr(mlp, "shared_expert", None) or getattr(layer, "shared_mlp", None)
            if wrap_dense and isinstance(shared, nn.Module):
                for attr in ("gate_up_proj", "down_proj", "gate_proj", "up_proj", "fc1", "fc2"):
                    sub = shared._modules.get(attr)
                    if isinstance(sub, nn.Linear) and not getattr(sub, "_is_quantized_linear", False) and sub.bias is None and sub.in_features >= 256 and sub.out_features >= 256:
                        targets.append((shared, attr, sub))
        for parent, attr, lin in targets:
            setattr(
                parent,
                attr,
                QuantizedLinear(
                    lin,
                    dense_mode,
                    use_sr=dense_use_sr,
                    use_4over6=dense_use_4o6,
                    nvfp4_bwd=dense_nvfp4_bwd,
                ),
            )
            replaced += 1
    vision_tower = getattr(model, "vision_tower", None) or getattr(outer_backbone, "vision_tower", None)
    if quantize_vision and isinstance(vision_tower, nn.Module):
        for mod in vision_tower.modules():
            for attr, sub in list(mod._modules.items()):
                if (
                    isinstance(sub, nn.Linear)
                    and not getattr(sub, "_is_quantized_linear", False)
                    and sub.bias is None
                    and sub.in_features >= 256
                    and sub.out_features >= 256
                ):
                    setattr(mod, attr, QuantizedLinear(sub, "mxfp8", use_sr=False, use_4over6=False, nvfp4_bwd=False))
                    vision_replaced += 1
    model.train(model.training)
    return {
        "precision": str(precision),
        "quantize_trunk": quantize_trunk,
        "quantized_modules": replaced,
        "quantized_moe_blocks": moe_configured,
        "quantized_vision_modules": vision_replaced,
        "tail_mxfp8_layers": tail_indices,
        "dense_mode": ("mxfp8" if dense_always_mxfp8 else norm_mode) if wrap_dense else "bf16",
        "use_sr": bool(use_sr) and norm_mode != "nvfp4-naive",
        "use_4over6": bool(use_4over6) and norm_mode == "nvfp4-4bit",
        "nvfp4_bwd": eff_nvfp4_bwd,
        "comm_quant": eff_comm_quant,
        "use_rht_comm": eff_rht_comm,
    }


__all__ = [
    "BlockAttentionResidual",
    "FusedQuantizedMLP",
    "MoeCombineFn",
    "MoeGatherFn",
    "QUANT_MOE_CUDA",
    "QuantizedLinear",
    "RMS_EPS_BF16",
    "TILELANG_REQUIRED_VERSION",
    "TORCH_COMPILE_BACKEND",
    "_active_m_t",
    "_clear_weight_quant_cache",
    "_dummy_f32",
    "_dummy_i32",
    "_next_philox_seed",
    "_pad256_2d",
    "_tl_batched_mxfp8_to_mxfp8_transpose_k",
    "_tl_batched_nvfp4_dequant_transpose_bf16_k",
    "_tl_batched_nvfp4_to_mxfp8_sr_transpose_k",
    "_tl_moe_build_meta_k",
    "_tl_moe_combine_bwd_k",
    "_tl_moe_combine_fwd_k",
    "_tl_moe_direct_pack_k",
    "_tl_moe_gather_bwd_k",
    "_tl_moe_gather_fwd_k",
    "_tl_moe_pack_pad_k",
    "_tl_prob_soft_swiglu_bwd_k",
    "_tl_prob_soft_swiglu_fwd_k",
    "_tl_tn_router_aux_loss_k",
    "_tl_tn_router_topk2_bwd_k",
    "_tl_tn_router_topk2_fwd_k",
    "apply_limite_quantization",
    "apply_student_quantization",
    "bump_optim_step_version",
    "gemm_mxfp8",
    "gemm_mxfp8_utccp",
    "gemm_nvfp4",
    "gemm_nvfp4_utccp",
    "grouped_bf16_tma_ws",
    "grouped_mxfp8_tma_ws",
    "grouped_nvfp4_tma_ws",
    "grouped_wgrad_bf16_tma_ws",
    "grouped_wgrad_mxfp8_tma_ws",
    "grouped_wgrad_nvfp4_tma_ws",
    "mxfp8_tma_ws",
    "nvfp4_tma_ws",
    "pack_nvfp4_comm_tokens",
    "pack_rht32_s2f6_tokens",
    "quantize_mxfp8_dual_utccp",
    "quantize_mxfp8_transpose_utccp",
    "quantize_mxfp8_utccp",
    "quantize_nvfp4_dual_utccp",
    "quantize_nvfp4_segmented_utccp",
    "quantize_nvfp4_utccp",
    "set_quant_seed",
    "step_weight_cache",
    "tl_block_attn_res",
    "tl_dual_scale_add",
    "tl_dyn_short_conv4",
    "tl_fused_distill_chunk",
    "tl_glm_loop_gate_blend",
    "tl_gqa_qkv_split_rope",
    "tl_l2_clip",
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
    "transcode_nvfp4_to_mxfp8_transpose_utccp",
    "transcode_nvfp4_to_nvfp4_transpose_utccp",
    "transpose_mxfp8_utccp",
    "unpack_nvfp4_comm_tokens",
    "unpack_rht32_s2f6_tokens",
    "verify_tilelang_runtime",
]

