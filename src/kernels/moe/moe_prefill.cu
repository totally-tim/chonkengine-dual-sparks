// Prefill / batched OCP MXFP4 Shortcut Latent MoE using expert-grouped hardware-native
// W4A8 MXFP8 x MXFP4 Tensor Core GEMMs (sm_120a / sm_121a):
//   1. moe_route -> idx[T*10], wts[T*10]
//   2. Group assignments by expert e in 0..511 -> tiles {expert, pair_begin, count} (TM = 32)
//   3. Quantize h_lat BF16 [T][768] -> MXFP8 (x_q, x_s)
//   4. Grouped Up GEMM (MXFP8 [count, 768] x MXFP4 [inter, 768]^T) -> ClampedRelu2 -> MXFP8 (act_q, act_s)
//   5. Grouped Down GEMM (MXFP8 [count, inter] x MXFP4 [768, inter]^T) -> down BF16 [T*10][768]
//   6. Weighted combine -> y_lat BF16 [T][768]

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE       = dims::kExperts;       // 512
constexpr int kTopK    = dims::kTopK;          // 10
constexpr int kLatent  = dims::kExpertLatent;  // 768
constexpr int kTileK   = 128;                  // 4 x k32 block-scale steps (2-stage pipeline)

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ std::int32_t warp_scan_excl_i32(std::int32_t v, int lane,
                                                           std::int32_t& warp_total) {
    std::int32_t x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::int32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    warp_total = __shfl_sync(0xffffffffu, x, 31);
    return x - v;
}

bool moe_w4a8_use_ref() noexcept {
    static const bool use_ref = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_W4A8_REF");
        return env != nullptr && env[0] == '1';
    }();
    return use_ref;
}

// -----------------------------------------------------------------------------
// Grouping kernels: count -> parallel 512-thread scan + tile emit -> scatter pairs.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_count_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ counts) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < num_pairs) atomicAdd(&counts[idx[i]], 1);
}

template <int TileM>
__global__ __launch_bounds__(512) void moe_scan_tiles_kernel(
    const std::int32_t* __restrict__ counts, std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ cursors, int4* __restrict__ tiles,
    std::int32_t* __restrict__ tiles_n) {
    // 512 threads = 16 warps, 1 thread per expert -> 2-level parallel exclusive scan!
    const int e    = static_cast<int>(threadIdx.x);
    const int warp = e >> 5;
    const int lane = e & 31;

    __shared__ std::int32_t s_wp[16];
    __shared__ std::int32_t s_wt[16];

    const std::int32_t c  = counts[e];
    const std::int32_t nt = (c + TileM - 1) / TileM;

    std::int32_t wp_tot = 0, wt_tot = 0;
    const std::int32_t ep = warp_scan_excl_i32(c, lane, wp_tot);
    const std::int32_t et = warp_scan_excl_i32(nt, lane, wt_tot);
    if (lane == 31) {
        s_wp[warp] = wp_tot;
        s_wt[warp] = wt_tot;
    }
    __syncthreads();

    if (warp == 0) {
        const std::int32_t vp = (lane < 16) ? s_wp[lane] : 0;
        const std::int32_t vt = (lane < 16) ? s_wt[lane] : 0;
        std::int32_t gp_tot = 0, gt_tot = 0;
        const std::int32_t sp = warp_scan_excl_i32(vp, lane, gp_tot);
        const std::int32_t st = warp_scan_excl_i32(vt, lane, gt_tot);
        if (lane < 16) {
            s_wp[lane] = sp;
            s_wt[lane] = st;
        }
        if (lane == 0) {
            offsets[kE] = gp_tot;
            *tiles_n    = gt_tot;
        }
    }
    __syncthreads();

    const std::int32_t off  = s_wp[warp] + ep;
    const std::int32_t toff = s_wt[warp] + et;
    offsets[e]              = off;
    cursors[e]              = off;

    for (std::int32_t t = 0; t < nt; ++t) {
        const std::int32_t begin = off + t * TileM;
        const std::int32_t cnt   = min(TileM, c - t * TileM);
        tiles[toff + t]          = make_int4(e, begin, cnt, 0);
    }
}

__global__ __launch_bounds__(256) void moe_scatter_pairs_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ cursors, std::int32_t* __restrict__ pair_token,
    std::int32_t* __restrict__ token_to_pair) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_pairs) return;
    const std::int32_t e   = idx[i];
    const std::int32_t pos = atomicAdd(&cursors[e], 1);
    pair_token[pos]        = i / kTopK;
    token_to_pair[i]       = pos;
}

// -----------------------------------------------------------------------------
// Helper: compute one W4A8 MMA step (A=16x32 E4M3, B=8x32 E2M1, block-32 UE8M0).
// Native path uses hardware Blackwell mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale!
// Reference path widens E2M1->FP16 and E4M3->FP16 -> FP16 MMA + exact UE8M0 scaling in FP32.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int moe_swiz128(int row, int byte_col) {
    return byte_col ^ ((row & 7) << 4);
}

__device__ __forceinline__ int moe_swiz64(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ uint4 moe_ld_nc256_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 moe_ld_nc_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void moe_cp_async16_ca_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

__device__ __forceinline__ void moe_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void moe_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Bit-exact 4-instruction E2M1x4 unpack matching mx::unpack_e2m1x4_for_mma (bits [5:2] per byte).
__device__ __forceinline__ std::uint32_t moe_fast_unpack_e2m1x4(std::uint16_t raw16) {
    const std::uint32_t x = static_cast<std::uint32_t>(raw16);
    std::uint32_t spread;
    asm("prmt.b32 %0, %1, 0, 0x1100;" : "=r"(spread) : "r"(x));
    const std::uint32_t lo_s = spread << 2;
    const std::uint32_t hi_s = spread >> 2;
    std::uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(out) : "r"(lo_s), "r"(hi_s), "r"(0x3C003C00u));
    return out & 0x3C3C3C3Cu;
}

template <int TileM, int TileN>
__device__ __forceinline__ void w4a8_mma_step_ref(
    float& d0, float& d1, float& d2, float& d3,
    const std::uint8_t (&sA)[TileM][kTileK], const std::uint8_t (&sB)[TileN][kTileK / 2],
    std::uint8_t sa0_u8, std::uint8_t sa1_u8, std::uint8_t sb0_u8, std::uint8_t sb1_u8,
    int row0, int row1, int nb_row, int ks, int thr_in_g) {
    const int k_sub = ks * 32;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int ko = k_sub + half * 16;
        const std::uint16_t* a0p =
            reinterpret_cast<const std::uint16_t*>(&sA[row0][moe_swiz128(row0, ko + thr_in_g * 2)]);
        const std::uint16_t* a1p =
            reinterpret_cast<const std::uint16_t*>(&sA[row1][moe_swiz128(row1, ko + thr_in_g * 2)]);
        const std::uint16_t* a2p = reinterpret_cast<const std::uint16_t*>(
            &sA[row0][moe_swiz128(row0, ko + 8 + thr_in_g * 2)]);
        const std::uint16_t* a3p = reinterpret_cast<const std::uint16_t*>(
            &sA[row1][moe_swiz128(row1, ko + 8 + thr_in_g * 2)]);
        const std::uint32_t ra0 = mx::f16x2_from_e4m3x2(*a0p);
        const std::uint32_t ra1 = mx::f16x2_from_e4m3x2(*a1p);
        const std::uint32_t ra2 = mx::f16x2_from_e4m3x2(*a2p);
        const std::uint32_t ra3 = mx::f16x2_from_e4m3x2(*a3p);

        const std::uint8_t bb0 = sB[nb_row][moe_swiz64(nb_row, ks * 16 + half * 8 + thr_in_g)];
        const std::uint8_t bb1 = sB[nb_row][moe_swiz64(nb_row, ks * 16 + half * 8 + 4 + thr_in_g)];
        std::uint32_t rb0, rb1;
        mx::f16x2_from_e2m1x4(
            static_cast<std::uint16_t>(bb0) | (static_cast<std::uint16_t>(bb1) << 8), rb0, rb1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
            : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
    }
    const float sa0 = mx::ue8m0_to_f32(sa0_u8);
    const float sa1 = mx::ue8m0_to_f32(sa1_u8);
    const float sb0 = mx::ue8m0_to_f32(sb0_u8);
    const float sb1 = mx::ue8m0_to_f32(sb1_u8);
    d0 = fmaf(p0, sa0 * sb0, d0);
    d1 = fmaf(p1, sa0 * sb1, d1);
    d2 = fmaf(p2, sa1 * sb0, d2);
    d3 = fmaf(p3, sa1 * sb1, d3);
}

// -----------------------------------------------------------------------------
// Grouped Up GEMM (W4A8) + ClampedRelu2 + direct MXFP8 quantization into (act_q, act_s)!
// 2-stage TileK=128 pipeline: cp.async.ca on L2-hot x_q, register-pipelined ld.nc.L2::256B.v4 on
// w1 (saturating GB10 LPDDR5X at ~96% roof), coalesced uint4 preload of all 24 block scales!
// -----------------------------------------------------------------------------
template <int TileM, int TileN, int WarpsM, int WarpsN, bool UseNativeW4A8, bool Blk8 = false>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void moe_prefill_up_w4a8_kernel(
    const std::uint8_t* __restrict__ x_q, const std::uint8_t* __restrict__ x_s,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ tiles_n,
    const std::int32_t* __restrict__ pair_token, std::int32_t inter_dim,
    std::uint8_t* __restrict__ act_q, std::uint8_t* __restrict__ act_s) {
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kNTiles  = TileN / (WarpsN * 8);
    constexpr int kStages  = 2;
    constexpr int kKS      = kTileK >> 5;  // 4
    constexpr int kBLoads  = (TileN * 4) / kThreads;
    static_assert((TileN * 4) % kThreads == 0);
    static_assert((TileN * 24) % 16 == 0);

    const std::int32_t tile_idx = static_cast<std::int32_t>(blockIdx.y);
    if (tile_idx >= *tiles_n) return;

    const int4 tile      = tiles[tile_idx];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int block_n    = static_cast<int>(blockIdx.x) * TileN;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int warp_m    = warp / WarpsN;
    const int warp_n    = warp % WarpsN;
    const int group_id  = lane >> 2;
    const int thr_in_g  = lane & 3;
    const bool active_m = (warp_m * 16 < count);

    union SmemUnion {
        struct {
            alignas(16) std::uint8_t sA[kStages][TileM][kTileK];
            alignas(16) std::uint8_t sB[kStages][TileN][kTileK / 2];
            alignas(4) std::uint8_t sSA_all[TileM][24];
            alignas(16) std::uint8_t sSB_all[TileN][24];
        } k;
        float out[(TileM == 16 && TileN == 64) ? TileM : 1][(TileM == 16 && TileN == 64) ? TileN : 1];
    };
    __shared__ SmemUnion smem;
    __shared__ std::int32_t s_tok[TileM];

    if (tid < TileM) {
        s_tok[tid] = (tid < count) ? pair_token[pair_begin + tid] : -1;
    }
    __syncthreads();

    // Coalesced preload of all 24 UE8M0 block scales for this tile (eliminates strided K-loop loads).
    constexpr int kSbVecs  = (TileN * 24) / 16;  // 96 (TN=64) or 192 (TN=128)
    const int valid_sb_vec = (min(TileN, max(0, inter_dim - block_n)) * 24) >> 4;
    for (int i = tid; i < kSbVecs; i += kThreads) {
        const std::uint8_t* base =
            w1_scale + (static_cast<std::int64_t>(expert) * inter_dim + block_n) * 24;
        reinterpret_cast<uint4*>(&smem.k.sSB_all[0][0])[i] =
            (i < valid_sb_vec) ? moe_ld_nc256_u4(base + i * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
    constexpr int kSaVecs = TileM * 3;  // 3 x 8B per row = 24B
    for (int i = tid; i < kSaVecs; i += kThreads) {
        const int r   = i / 3;
        const int c8  = (i % 3) * 8;
        const int tok = s_tok[r];
        *reinterpret_cast<uint2*>(&smem.k.sSA_all[r][c8]) =
            (tok >= 0) ? *reinterpret_cast<const uint2*>(x_s + static_cast<std::int64_t>(tok) * 24 + c8)
                       : make_uint2(0u, 0u);
    }

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    constexpr int kNumK = kLatent / kTileK;  // 6

    auto issue_cp_a = [&](int k0, int st) {
#pragma unroll
        for (int i = tid; i < TileM * 8; i += kThreads) {
            const int lr   = i >> 3;
            const int lc   = (i & 7) * 16;
            const int tok  = s_tok[lr];
            const bool ok  = (tok >= 0);
            const void* gp = ok ? (x_q + static_cast<std::int64_t>(tok) * kLatent + k0 + lc) : x_q;
            moe_cp_async16_ca_zfill(&smem.k.sA[st][lr][moe_swiz128(lr, lc)], gp, ok);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0, uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt   = i >> 5;
                const int rem  = i & 31;
                const int ks   = rem >> 3;
                const int r8   = rem & 7;
                const int lr   = (nt << 3) + r8;
                const int gn   = block_n + lr;
                const int kb   = (k0 >> 5) + ks;
                const std::int64_t wnt =
                    static_cast<std::int64_t>(expert) * (inter_dim >> 3) + (block_n >> 3) + nt;
                bv[p] = (gn < inter_dim)
                            ? moe_ld_nc256_u4(w1 + (wnt * 24 + kb) * 128 + r8 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
            } else {
                const int lr   = i >> 2;
                const int lc   = (i & 3) * 16;
                const int gn   = block_n + lr;
                const std::int64_t wrow = static_cast<std::int64_t>(expert) * inter_dim + gn;
                bv[p] = (gn < inter_dim)
                            ? moe_ld_nc256_u4(w1 + wrow * 384 + (k0 >> 1) + lc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_b_smem = [&](int st, const uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int lr  = (nt << 3) + r8;
                const int lc  = ks * 16;
                *reinterpret_cast<uint4*>(&smem.k.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                *reinterpret_cast<uint4*>(&smem.k.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            }
        }
    };

    uint4 bv_cur[kBLoads], bv_nxt[kBLoads];
    issue_cp_a(0, 0);
    load_b_reg(0, bv_cur);
    store_b_smem(0, bv_cur);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < kNumK; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < kNumK) {
            issue_cp_a(fetch_idx * kTileK, next_stage);
            load_b_reg(fetch_idx * kTileK, bv_nxt);
        }

        if (active_m) {
            const int kb_base = k_idx * 4;
#pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                const int m_base = warp_m * 16;
                const int row0   = m_base + group_id;
                const int row1   = row0 + 8;
                if constexpr (UseNativeW4A8) {
                    const int a_r = m_base + (lane & 15);
                    const int a_c = ks * 32 + (lane >> 4) * 16;
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&smem.k.sA[stage][a_r][moe_swiz128(a_r, a_c)]));
                    const std::uint32_t sf_a = static_cast<std::uint32_t>(
                        smem.k.sSA_all[(thr_in_g & 1) ? row1 : row0][kb_base + ks]);
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                        const int cb0    = moe_swiz64(nb_row, ks * 16 + thr_in_g * 2);
                        const int cb1    = moe_swiz64(nb_row, ks * 16 + 8 + thr_in_g * 2);
                        const std::uint32_t b0 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.k.sB[stage][nb_row][cb0]));
                        const std::uint32_t b1 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.k.sB[stage][nb_row][cb1]));
                        const std::uint32_t sf_b =
                            static_cast<std::uint32_t>(smem.k.sSB_all[nb_row][kb_base + ks]);
                        mx::mma_mxfp8_mxfp4_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                     a0, a1, a2, a3, b0, b1, sf_a, sf_b);
                    }
                } else {
                    const std::uint8_t sa0 = smem.k.sSA_all[row0][kb_base + ks];
                    const std::uint8_t sa1 = smem.k.sSA_all[row1][kb_base + ks];
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_base = warp_n * (kNTiles * 8) + nt * 8;
                        const int nb_row  = nb_base + group_id;
                        w4a8_mma_step_ref<TileM, TileN>(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], smem.k.sA[stage],
                            smem.k.sB[stage], sa0, sa1,
                            smem.k.sSB_all[nb_base + thr_in_g * 2][kb_base + ks],
                            smem.k.sSB_all[nb_base + thr_in_g * 2 + 1][kb_base + ks], row0, row1,
                            nb_row, ks, thr_in_g);
                    }
                }
            }
        }

        if (fetch_idx < kNumK) {
            store_b_smem(next_stage, bv_nxt);
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }
    if constexpr (TileM == 16 && TileN == 64) {
        __syncthreads();  // guard union switch from smem.k -> smem.out!
        if (active_m) {
            const int om0 = warp_m * 16 + group_id;
            const int om1 = om0 + 8;
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int on0 = warp_n * (kNTiles * 8) + nt * 8 + thr_in_g * 2;
                smem.out[om0][on0]     = mx::clamped_relu2_f32(acc[nt][0], dims::kClampedRelu2Max);
                smem.out[om0][on0 + 1] = mx::clamped_relu2_f32(acc[nt][1], dims::kClampedRelu2Max);
                smem.out[om1][on0]     = mx::clamped_relu2_f32(acc[nt][2], dims::kClampedRelu2Max);
                smem.out[om1][on0 + 1] = mx::clamped_relu2_f32(acc[nt][3], dims::kClampedRelu2Max);
            }
        }
        __syncthreads();

        // 128 threads quantize 16 rows x 2 blocks (32 blocks -> 4 threads/block = 8 elems/thread).
        // All 32 lanes participate unconditionally in __shfl_xor_sync before the row < count store guard!
        const int row       = tid >> 3;        // 0..15
        const int blk       = (tid >> 2) & 1;  // 0 or 1
        const int sub       = tid & 3;         // 0..3
        const int col_start = blk * 32 + sub * 8;
        float vals[8];
        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i]   = (row < count) ? smem.out[row][col_start + i] : 0.0f;
            local_max = fmaxf(local_max, fabsf(vals[i]));
        }
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
        if (row < count) {
            float inv_sc          = 0.0f;
            const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);
            std::uint8_t q8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
                q8[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
            }
            const std::int64_t gpair = pair_begin + row;
            *reinterpret_cast<uint2*>(act_q + gpair * inter_dim + block_n + col_start) =
                *reinterpret_cast<const uint2*>(q8);
            if (sub == 0) {
                act_s[gpair * (inter_dim >> 5) + (block_n >> 5) + blk] = e8;
            }
        }
    } else {
        // Register-direct ClampedRelu2 + OCP MXFP8 quant + 4-shuffle transpose (ZERO SMEM, ZERO barrier!):
        // Each 4-lane group (thr_in_g=0..3) owns 2 rows (om0, om1) x kNTiles*8 columns = (kNTiles/4) exact 32-elem blocks.
        static_assert(kNTiles % 4 == 0);
        constexpr int kBlocks32 = kNTiles / 4;
        const int om0           = warp_m * 16 + group_id;
        const int om1           = om0 + 8;
        const int col_base_warp = block_n + warp_n * (kNTiles * 8);

        auto quant_store_row = [&](int om, int row_half) {
            const bool valid_row = (om < count);
            const std::int64_t gpair = pair_begin + om;
#pragma unroll
            for (int blk = 0; blk < kBlocks32; ++blk) {
                float vals[8];
                float local_max = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a = mx::clamped_relu2_f32(acc[blk * 4 + j][row_half * 2 + 0], dims::kClampedRelu2Max);
                    const float b = mx::clamped_relu2_f32(acc[blk * 4 + j][row_half * 2 + 1], dims::kClampedRelu2Max);
                    vals[j * 2 + 0] = valid_row ? a : 0.0f;
                    vals[j * 2 + 1] = valid_row ? b : 0.0f;
                    local_max       = fmaxf(local_max, fmaxf(vals[j * 2 + 0], vals[j * 2 + 1]));
                }
                // All 32 lanes execute shuffles unconditionally (CUDA 13 warp-participation clean!).
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

                float inv_sc          = 0.0f;
                const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

                std::uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = fminf(fmaxf(vals[j * 2 + 0] * inv_sc, -448.0f), 448.0f);
                    const float s1 = fminf(fmaxf(vals[j * 2 + 1] * inv_sc, -448.0f), 448.0f);
                    const std::uint32_t q0 = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3));
                    const std::uint32_t q1 = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s1, __NV_SATFINITE, __NV_E4M3));
                    p[j] = q0 | (q1 << 8);
                }

                // Exact 4x4 uint16_t register transpose across thr_in_g=0..3 -> 8 contiguous E4M3 bytes/lane!
                const std::uint32_t x0     = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[0] : p[1], 1);
                const std::uint32_t x1     = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[2] : p[3], 1);
                const std::uint32_t u0     = (thr_in_g & 1) ? (x0 | (p[1] << 16)) : (p[0] | (x0 << 16));
                const std::uint32_t u1     = (thr_in_g & 1) ? (x1 | (p[3] << 16)) : (p[2] | (x1 << 16));
                const std::uint32_t y      = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
                const std::uint32_t out_lo = (thr_in_g & 2) ? y : u0;
                const std::uint32_t out_hi = (thr_in_g & 2) ? u1 : y;

                if (valid_row) {
                    const int col32 = col_base_warp + blk * 32;
                    *reinterpret_cast<uint2*>(act_q + gpair * inter_dim + col32 + thr_in_g * 8) =
                        make_uint2(out_lo, out_hi);
                    if (thr_in_g == 0) {
                        act_s[gpair * (inter_dim >> 5) + (col32 >> 5)] = e8;
                    }
                }
            }
        };
        quant_store_row(om0, 0);
        quant_store_row(om1, 1);
    }
}

// -----------------------------------------------------------------------------
// Grouped Down GEMM (W4A8): act_q/act_s [count, inter_dim] x w2[e] [768, inter_dim] -> down BF16.
// 2-stage TileK=128 pipeline: TileN=128 for TM>=32 (2x act_q reuse!), ld.nc.L2::256B.v4 on w2,
// coalesced uint4 scale preload when inter_dim == 2048 (TP=2), streaming uint32 scales otherwise!
// -----------------------------------------------------------------------------
template <int TileM, int TileN, int WarpsM, int WarpsN, bool UseNativeW4A8, bool Blk8 = false,
          bool ScalePreload = true>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void moe_prefill_down_w4a8_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ tiles_n,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ down_out) {
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kNTiles  = TileN / (WarpsN * 8);
    constexpr int kStages  = 2;
    constexpr int kKS      = kTileK >> 5;  // 4
    constexpr int kBLoads  = (TileN * 4) / kThreads;
    static_assert(TileM + TileN <= kThreads);
    static_assert((TileN * 4) % kThreads == 0);

    const std::int32_t tile_idx = static_cast<std::int32_t>(blockIdx.y);
    if (tile_idx >= *tiles_n) return;

    const int4 tile      = tiles[tile_idx];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int block_n    = static_cast<int>(blockIdx.x) * TileN;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int warp_m    = warp / WarpsN;
    const int warp_n    = warp % WarpsN;
    const int group_id  = lane >> 2;
    const int thr_in_g  = lane & 3;
    const bool active_m = (warp_m * 16 < count);

    __shared__ alignas(16) std::uint8_t sA[kStages][TileM][kTileK];
    __shared__ alignas(16) std::uint8_t sB[kStages][TileN][kTileK / 2];
    __shared__ alignas(16) std::uint8_t sSA_all[ScalePreload ? TileM : 1][ScalePreload ? 64 : 1];
    __shared__ alignas(16) std::uint8_t sSB_all[ScalePreload ? TileN : 1][ScalePreload ? 64 : 1];
    __shared__ alignas(4) std::uint8_t sSA[ScalePreload ? 1 : kStages][ScalePreload ? 1 : TileM][4];
    __shared__ alignas(4) std::uint8_t sSB[ScalePreload ? 1 : kStages][ScalePreload ? 1 : TileN][4];

    const int k_blocks_total = inter_dim >> 5;
    const int row_bytes      = inter_dim >> 1;
    const int num_k          = inter_dim >> 7;  // 16 (TP=2) or 32 (TP=1)

    if constexpr (ScalePreload) {
        constexpr int kSaVecs = TileM * 4;  // 64B/row = 4 uint4s/row
        for (int i = tid; i < kSaVecs; i += kThreads) {
            const int r   = i >> 2;
            const int c16 = (i & 3) * 16;
            const bool ok = (r < count);
            *reinterpret_cast<uint4*>(&sSA_all[r][c16]) =
                ok ? *reinterpret_cast<const uint4*>(
                         act_s + static_cast<std::int64_t>(pair_begin + r) * 64 + c16)
                   : make_uint4(0u, 0u, 0u, 0u);
        }
        constexpr int kSbVecs = TileN * 4;
        for (int i = tid; i < kSbVecs; i += kThreads) {
            const int r   = i >> 2;
            const int c16 = (i & 3) * 16;
            const int gn  = block_n + r;
            const bool ok = (gn < kLatent);
            *reinterpret_cast<uint4*>(&sSB_all[r][c16]) =
                ok ? moe_ld_nc256_u4(
                         w2_scale + (static_cast<std::int64_t>(expert) * kLatent + gn) * 64 + c16)
                   : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    auto issue_cp_a = [&](int k0, int st) {
#pragma unroll
        for (int i = tid; i < TileM * 8; i += kThreads) {
            const int lr              = i >> 3;
            const int lc              = (i & 7) * 16;
            const bool ok             = (lr < count);
            const std::int64_t gp_row = pair_begin + lr;
            const void* gp            = ok ? (act_q + gp_row * inter_dim + k0 + lc) : act_q;
            moe_cp_async16_ca_zfill(&sA[st][lr][moe_swiz128(lr, lc)], gp, ok);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0, uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt   = i >> 5;
                const int rem  = i & 31;
                const int ks   = rem >> 3;
                const int r8   = rem & 7;
                const int lr   = (nt << 3) + r8;
                const int gn   = block_n + lr;
                const int kb   = (k0 >> 5) + ks;
                const std::int64_t wnt =
                    static_cast<std::int64_t>(expert) * (kLatent >> 3) + (block_n >> 3) + nt;
                bv[p] = (gn < kLatent)
                            ? moe_ld_nc256_u4(w2 + (wnt * k_blocks_total + kb) * 128 + r8 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
            } else {
                const int lr   = i >> 2;
                const int lc   = (i & 3) * 16;
                const int gn   = block_n + lr;
                const std::int64_t wrow = static_cast<std::int64_t>(expert) * kLatent + gn;
                bv[p] = (gn < kLatent)
                            ? moe_ld_nc256_u4(w2 + wrow * row_bytes + (k0 >> 1) + lc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_b_smem = [&](int st, const uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int lr  = (nt << 3) + r8;
                const int lc  = ks * 16;
                *reinterpret_cast<uint4*>(&sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                *reinterpret_cast<uint4*>(&sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            }
        }
    };

    const bool owns_sa         = (tid < TileM);
    const bool owns_sb         = (tid >= TileM && tid < TileM + TileN);
    const int s_gn             = block_n + (tid - TileM);
    const bool sa_valid        = owns_sa && (tid < count);
    const bool sb_valid        = owns_sb && (s_gn < kLatent);
    const std::int64_t sa_row  = pair_begin + tid;
    const std::int64_t sb_wrow = static_cast<std::int64_t>(expert) * kLatent + s_gn;

    auto ld_scale_reg = [&](int k0) -> std::uint32_t {
        if constexpr (!ScalePreload) {
            const int kb0 = k0 >> 5;
            if (sa_valid) {
                return __ldg(reinterpret_cast<const std::uint32_t*>(
                    act_s + sa_row * k_blocks_total + kb0));
            }
            if (sb_valid) {
                return __ldg(reinterpret_cast<const std::uint32_t*>(
                    w2_scale + sb_wrow * k_blocks_total + kb0));
            }
        }
        return 0u;
    };

    auto st_scale_reg = [&](int st, std::uint32_t val) {
        if constexpr (!ScalePreload) {
            if (owns_sa) {
                *reinterpret_cast<std::uint32_t*>(&sSA[st][tid][0]) = val;
            } else if (owns_sb) {
                *reinterpret_cast<std::uint32_t*>(&sSB[st][tid - TileM][0]) = val;
            }
        }
    };

    uint4 bv_cur[kBLoads], bv_nxt[kBLoads];
    issue_cp_a(0, 0);
    load_b_reg(0, bv_cur);
    const std::uint32_t s0 = ld_scale_reg(0);
    std::uint32_t s_pend   = 0u;
    store_b_smem(0, bv_cur);
    st_scale_reg(0, s0);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < num_k; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < num_k) {
            issue_cp_a(fetch_idx * kTileK, next_stage);
            load_b_reg(fetch_idx * kTileK, bv_nxt);
            if constexpr (!ScalePreload) s_pend = ld_scale_reg(fetch_idx * kTileK);
        }

        if (active_m) {
            const int kb_base = k_idx * 4;
#pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                const int m_base = warp_m * 16;
                const int row0   = m_base + group_id;
                const int row1   = row0 + 8;
                if constexpr (UseNativeW4A8) {
                    const int a_r = m_base + (lane & 15);
                    const int a_c = ks * 32 + (lane >> 4) * 16;
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&sA[stage][a_r][moe_swiz128(a_r, a_c)]));
                    const int sa_r = (thr_in_g & 1) ? row1 : row0;
                    const std::uint32_t sf_a =
                        ScalePreload ? static_cast<std::uint32_t>(sSA_all[sa_r][kb_base + ks])
                                     : static_cast<std::uint32_t>(sSA[stage][sa_r][ks]);
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                        const int cb0    = moe_swiz64(nb_row, ks * 16 + thr_in_g * 2);
                        const int cb1    = moe_swiz64(nb_row, ks * 16 + 8 + thr_in_g * 2);
                        const std::uint32_t b0 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&sB[stage][nb_row][cb0]));
                        const std::uint32_t b1 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&sB[stage][nb_row][cb1]));
                        const std::uint32_t sf_b =
                            ScalePreload ? static_cast<std::uint32_t>(sSB_all[nb_row][kb_base + ks])
                                         : static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
                        mx::mma_mxfp8_mxfp4_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                     a0, a1, a2, a3, b0, b1, sf_a, sf_b);
                    }
                } else {
                    const std::uint8_t sa0 =
                        ScalePreload ? sSA_all[row0][kb_base + ks] : sSA[stage][row0][ks];
                    const std::uint8_t sa1 =
                        ScalePreload ? sSA_all[row1][kb_base + ks] : sSA[stage][row1][ks];
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_base = warp_n * (kNTiles * 8) + nt * 8;
                        const int nb_row  = nb_base + group_id;
                        const std::uint8_t sb0 =
                            ScalePreload ? sSB_all[nb_base + thr_in_g * 2][kb_base + ks]
                                         : sSB[stage][nb_base + thr_in_g * 2][ks];
                        const std::uint8_t sb1 =
                            ScalePreload ? sSB_all[nb_base + thr_in_g * 2 + 1][kb_base + ks]
                                         : sSB[stage][nb_base + thr_in_g * 2 + 1][ks];
                        w4a8_mma_step_ref<TileM, TileN>(acc[nt][0], acc[nt][1], acc[nt][2],
                                                        acc[nt][3], sA[stage], sB[stage], sa0, sa1,
                                                        sb0, sb1, row0, row1, nb_row, ks, thr_in_g);
                    }
                }
            }
        }

        if (fetch_idx < num_k) {
            store_b_smem(next_stage, bv_nxt);
            st_scale_reg(next_stage, s_pend);
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    if (active_m) {
        const int om0 = warp_m * 16 + group_id;
        const int om1 = om0 + 8;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int on0 = block_n + warp_n * (kNTiles * 8) + nt * 8 + thr_in_g * 2;
            if (om0 < count) {
                const std::int64_t dst = static_cast<std::int64_t>(pair_begin + om0) * kLatent + on0;
                *reinterpret_cast<__nv_bfloat162*>(&down_out[dst]) =
                    __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            }
            if (om1 < count) {
                const std::int64_t dst = static_cast<std::int64_t>(pair_begin + om1) * kLatent + on0;
                *reinterpret_cast<__nv_bfloat162*>(&down_out[dst]) =
                    __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
            }
        }
    }
}

template <int TileM, int TileN, int WarpsM, int WarpsN, bool UseNative, bool Blk8>
void launch_moe_down_w4a8(dim3 grid_dn, int threads, const Mxfp4Experts& experts,
                          const std::uint8_t* w2_ptr, const MoePrefillWorkspace& ws,
                          cudaStream_t stream) {
    if (experts.inter_dim == 2048) {
        moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, UseNative, Blk8, true>
            <<<grid_dn, threads, 0, stream>>>(ws.act_q, ws.act_s, w2_ptr, experts.w2_scale,
                                              ws.tiles, ws.tiles_n, experts.inter_dim, ws.down);
    } else {
        moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, UseNative, Blk8, false>
            <<<grid_dn, threads, 0, stream>>>(ws.act_q, ws.act_s, w2_ptr, experts.w2_scale,
                                              ws.tiles, ws.tiles_n, experts.inter_dim, ws.down);
    }
}

template <int TileM, int TileN, int WarpsM, int WarpsN>
void launch_moe_w4a8_tiled(std::int32_t max_tiles, const Mxfp4Experts& experts,
                           const MoePrefillWorkspace& ws, cudaStream_t stream) {
    constexpr int kThreads   = WarpsM * WarpsN * 32;
    constexpr int kDownTileN = (TileN >= 128) ? 128 : 64;
    const dim3 grid_up(div_up(experts.inter_dim, TileN), static_cast<unsigned int>(max_tiles));
    const dim3 grid_dn(div_up(kLatent, kDownTileN), static_cast<unsigned int>(max_tiles));
    const bool use_blk8_w1     = (experts.w1_blk8 != nullptr);
    const bool use_blk8_w2     = (experts.w2_blk8 != nullptr);
    const std::uint8_t* w1_ptr = use_blk8_w1 ? experts.w1_blk8 : experts.w1;
    const std::uint8_t* w2_ptr = use_blk8_w2 ? experts.w2_blk8 : experts.w2;
    if (moe_w4a8_use_ref()) {
        if (use_blk8_w1) {
            moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, false, true>
                <<<grid_up, kThreads, 0, stream>>>(ws.x_q, ws.x_s, w1_ptr, experts.w1_scale,
                                                   ws.tiles, ws.tiles_n, ws.pair_token,
                                                   experts.inter_dim, ws.act_q, ws.act_s);
        } else {
            moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, false, false>
                <<<grid_up, kThreads, 0, stream>>>(ws.x_q, ws.x_s, w1_ptr, experts.w1_scale,
                                                   ws.tiles, ws.tiles_n, ws.pair_token,
                                                   experts.inter_dim, ws.act_q, ws.act_s);
        }
        if (use_blk8_w2) {
            launch_moe_down_w4a8<TileM, kDownTileN, WarpsM, WarpsN, false, true>(
                grid_dn, kThreads, experts, w2_ptr, ws, stream);
        } else {
            launch_moe_down_w4a8<TileM, kDownTileN, WarpsM, WarpsN, false, false>(
                grid_dn, kThreads, experts, w2_ptr, ws, stream);
        }
    } else {
        if (use_blk8_w1) {
            moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, true, true>
                <<<grid_up, kThreads, 0, stream>>>(ws.x_q, ws.x_s, w1_ptr, experts.w1_scale,
                                                   ws.tiles, ws.tiles_n, ws.pair_token,
                                                   experts.inter_dim, ws.act_q, ws.act_s);
        } else {
            moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, true, false>
                <<<grid_up, kThreads, 0, stream>>>(ws.x_q, ws.x_s, w1_ptr, experts.w1_scale,
                                                   ws.tiles, ws.tiles_n, ws.pair_token,
                                                   experts.inter_dim, ws.act_q, ws.act_s);
        }
        if (use_blk8_w2) {
            launch_moe_down_w4a8<TileM, kDownTileN, WarpsM, WarpsN, true, true>(
                grid_dn, kThreads, experts, w2_ptr, ws, stream);
        } else {
            launch_moe_down_w4a8<TileM, kDownTileN, WarpsM, WarpsN, true, false>(
                grid_dn, kThreads, experts, w2_ptr, ws, stream);
        }
    }
}

__global__ __launch_bounds__(96) void moe_prefill_combine_kernel(
    const __nv_bfloat16* __restrict__ down, const std::int32_t* __restrict__ token_to_pair,
    const float* __restrict__ wts, __nv_bfloat16* __restrict__ y_lat_out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const std::int64_t pair = token_to_pair[t * kTopK + k];
        const float wt          = wts[t * kTopK + k];
        const uint4 raw         = moe_ld_nc_u4(down + pair * kLatent + col);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            sum[2 * i]     = fmaf(f.x, wt, sum[2 * i]);
            sum[2 * i + 1] = fmaf(f.y, wt, sum[2 * i + 1]);
        }
    }

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(sum[i]);
    *reinterpret_cast<uint4*>(y_lat_out + t * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens, std::int32_t tp_size) {
    const std::int32_t inter     = dims::kExpertInter / tp_size;
    const std::size_t pairs      = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles  = pairs / 16 + kE + 1;
    return align256(pairs * sizeof(std::int32_t)) +            // idx
           align256(pairs * sizeof(float)) +                   // wts
           align256(kE * sizeof(std::int32_t)) +               // counts
           align256((kE + 1) * sizeof(std::int32_t)) +         // offsets
           align256(kE * sizeof(std::int32_t)) +               // cursors
           align256(sizeof(std::int32_t)) +                    // tiles_n
           align256(max_tiles * sizeof(int4)) +                // tiles
           align256(pairs * sizeof(std::int32_t)) +            // pair_token
           align256(pairs * sizeof(std::int32_t)) +            // token_to_pair
           align256(static_cast<std::size_t>(max_tokens) * kLatent) +       // x_q
           align256(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)) + // x_s
           align256(pairs * static_cast<std::size_t>(inter)) +              // act_q
           align256(pairs * static_cast<std::size_t>(inter >> 5)) +         // act_s
           align256(pairs * kLatent * sizeof(__nv_bfloat16));               // down
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t tp_size) {
    const std::int32_t inter    = dims::kExpertInter / tp_size;
    const std::size_t pairs     = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles = pairs / 16 + kE + 1;
    auto* p                     = static_cast<std::uint8_t*>(base);
    MoePrefillWorkspace ws;
    auto take = [&](std::size_t bytes) -> void* {
        void* r = p;
        p += align256(bytes);
        return r;
    };
    ws.idx           = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.wts           = static_cast<float*>(take(pairs * sizeof(float)));
    ws.counts        = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.offsets       = static_cast<std::int32_t*>(take((kE + 1) * sizeof(std::int32_t)));
    ws.cursors       = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.tiles_n       = static_cast<std::int32_t*>(take(sizeof(std::int32_t)));
    ws.tiles         = static_cast<int4*>(take(max_tiles * sizeof(int4)));
    ws.pair_token    = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.token_to_pair = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.x_q           = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(max_tokens) * kLatent));
    ws.x_s           = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)));
    ws.act_q         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter)));
    ws.act_s         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter >> 5)));
    ws.down          = static_cast<__nv_bfloat16*>(take(pairs * kLatent * sizeof(__nv_bfloat16)));
    return ws;
}

void moe_prefill(const __nv_bfloat16* h_lat, const float* router_logits, const float* router_biases,
                 std::int32_t T, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                 const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    if ((experts.inter_dim & 127) != 0) {
        throw std::invalid_argument("moe_prefill: inter_dim must be a multiple of 128");
    }
    const std::int32_t num_pairs = T * kTopK;
    // Match TileM to mean tokens/expert (10*T/512):
    //   T <= 512   (mean <= 10): TM=16, TN=64,  1x4 warps -> eliminates 67% empty padding!
    //   513..1024  (mean 10..20): TM=32, TN=128, 2x4 warps -> register-direct MXFP8 epilogue, 19 KiB SMEM!
    //   T > 1024   (mean > 20):  TM=64, TN=128, 4x2 warps -> maximum weight reuse.
    const int tile_m = (T <= 512) ? 16 : ((T <= 1024) ? 32 : 64);

    moe_route(router_logits, router_biases, T, ws.idx, ws.wts, stream);
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, kE * sizeof(std::int32_t), stream));
    moe_count_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(ws.idx, num_pairs, ws.counts);
    if (tile_m == 16) {
        moe_scan_tiles_kernel<16><<<1, kE, 0, stream>>>(ws.counts, ws.offsets, ws.cursors, ws.tiles,
                                                        ws.tiles_n);
    } else if (tile_m == 32) {
        moe_scan_tiles_kernel<32><<<1, kE, 0, stream>>>(ws.counts, ws.offsets, ws.cursors, ws.tiles,
                                                        ws.tiles_n);
    } else {
        moe_scan_tiles_kernel<64><<<1, kE, 0, stream>>>(ws.counts, ws.offsets, ws.cursors, ws.tiles,
                                                        ws.tiles_n);
    }
    moe_scatter_pairs_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(
        ws.idx, num_pairs, ws.cursors, ws.pair_token, ws.token_to_pair);

    quantize_activations_mxfp8(h_lat, T, kLatent, ws.x_q, ws.x_s, stream);

    if (tile_m == 16) {
        const std::int32_t max_tiles = std::min(num_pairs, num_pairs / 16 + kE);
        launch_moe_w4a8_tiled<16, 64, 1, 4>(max_tiles, experts, ws, stream);
    } else if (tile_m == 32) {
        const std::int32_t max_tiles = std::min(num_pairs, num_pairs / 32 + kE);
        launch_moe_w4a8_tiled<32, 128, 2, 4>(max_tiles, experts, ws, stream);
    } else {
        const std::int32_t max_tiles = std::min(num_pairs, num_pairs / 64 + kE);
        launch_moe_w4a8_tiled<64, 128, 4, 2>(max_tiles, experts, ws, stream);
    }

    moe_prefill_combine_kernel<<<static_cast<unsigned int>(T), 96, 0, stream>>>(
        ws.down, ws.token_to_pair, ws.wts, y_lat);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
