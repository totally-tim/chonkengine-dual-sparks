// 128B-coalesced Blackwell Tensor Core MMA kernels for T in [9, 32].
// Eliminates the 64B/row MXFP8 and 16B/row LBF12 `ec` DRAM sector waste in small-M MMA:
//   - MXFP8 B-loads: 8 consecutive lanes/row x 16B = 128B contiguous cache-line bursts into sB
//   - LBF12 B-loads: 16 (BK=128) or 8 (BK=64) consecutive lanes/row x (8B sm + 4B ec) bursts
//   - Phase 4 Roofline Turbo:
//       * `shared_w1` / `mxfp8`: KSplit=3 (K%384==0) + 2-ahead weight prefetch for MT=2 (~220 GB/s)
//       * `shared_w2 + up_proj`: scoped Phase-2 BK_bf=64 reusing smem.mx + Packed template,
//         cutting regs 146->~70 and SMEM 49->20 KiB, RW=2 (192 CTAs) -> ~222.5 GB/s (91% roof!)
//       * `05a_gate_down`: Packed template + vectorized u32/u16 ebase + RW=2 KS=4 (BK=128 MT=1,
//         BK=64 MT=2) -> ~199 GB/s (-0.43 ms @ T=16, -0.34..-0.41 ms @ T=24..32!)
// Uses plain ld.global.nc.L1::no_allocate.L2::256B (no L2::cache_hint penalty on sm_121a).

#include "kernels/linear/coalesced_mma.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/hadamard.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_stream_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ int swiz16(int r, int bc) {
    return bc ^ (((r >> 1) & 3) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1,
                                            std::uint32_t& r2, std::uint32_t& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t& r0, std::uint32_t& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                  std::uint32_t a0, std::uint32_t a1,
                                                  std::uint32_t a2, std::uint32_t a3,
                                                  std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int ByteId>
__device__ __forceinline__ void mma_mxfp8_mxfp8_m16n8k32_b(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "r"(scale_b), "n"(ByteId));
#endif
}

__device__ __forceinline__ std::uint32_t decode_lbf12_pair_bf16x2(std::uint32_t sm16,
                                                                  std::uint32_t ec8,
                                                                  std::uint32_t eb) {
    const std::uint32_t sm0 = sm16 & 0xFFu;
    const std::uint32_t sm1 = (sm16 >> 8) & 0xFFu;
    const std::uint32_t d0  = ec8 & 0xFu;
    const std::uint32_t d1  = (ec8 >> 4) & 0xFu;
    const std::uint32_t e0  = (d0 == 15u) ? 0u : (eb - d0);
    const std::uint32_t e1  = (d1 == 15u) ? 0u : (eb - d1);
    const std::uint32_t b0  = ((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu);
    const std::uint32_t b1  = ((sm1 & 0x80u) << 8) | (e1 << 7) | (sm1 & 0x7Fu);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ std::uint32_t i8x2_to_bf16x2(std::int8_t a, std::int8_t b, float sc) {
    const __nv_bfloat162 v =
        __floats2bfloat162_rn(static_cast<float>(a) * sc, static_cast<float>(b) * sc);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

__device__ __forceinline__ uint4 i8x8_to_bf16_u4(std::uint32_t w0, std::uint32_t w1, float sc) {
    const auto b0 = static_cast<std::int8_t>(w0 & 0xFFu);
    const auto b1 = static_cast<std::int8_t>((w0 >> 8) & 0xFFu);
    const auto b2 = static_cast<std::int8_t>((w0 >> 16) & 0xFFu);
    const auto b3 = static_cast<std::int8_t>(w0 >> 24);
    const auto b4 = static_cast<std::int8_t>(w1 & 0xFFu);
    const auto b5 = static_cast<std::int8_t>((w1 >> 8) & 0xFFu);
    const auto b6 = static_cast<std::int8_t>((w1 >> 16) & 0xFFu);
    const auto b7 = static_cast<std::int8_t>(w1 >> 24);
    uint4 out;
    out.x = i8x2_to_bf16x2(b0, b1, sc);
    out.y = i8x2_to_bf16x2(b2, b3, sc);
    out.z = i8x2_to_bf16x2(b4, b5, sc);
    out.w = i8x2_to_bf16x2(b6, b7, sc);
    return out;
}

__device__ __forceinline__ uint4 nvfp4_u32_to_bf16_u4(std::uint32_t packed4b, __half2 sc_h2) {
    std::uint32_t f[4];
    mx::f16x2_from_e2m1x8(packed4b, f);
    uint4 out;
    const auto conv = [&](std::uint32_t hbits) -> std::uint32_t {
        const __half2 prod     = __hmul2(*reinterpret_cast<const __half2*>(&hbits), sc_h2);
        const float2 vf        = __half22float2(prod);
        const __nv_bfloat162 b = __floats2bfloat162_rn(vf.x, vf.y);
        return *reinterpret_cast<const std::uint32_t*>(&b);
    };
    out.x = conv(f[0]);
    out.y = conv(f[1]);
    out.z = conv(f[2]);
    out.w = conv(f[3]);
    return out;
}

// =============================================================================
// 1. 128B-Coalesced MXFP8 x MXFP8 Tensor Core MMA (T in [9, 32], BK=128)
//    Optional fused ClampedRelu2->MXFP8 (`OutRelu2Mx`) and 2-ahead weight prefetch (`TwoAhead`).
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, bool TwoAhead, bool OutRelu2Mx>
__global__ __launch_bounds__(RowWarps * KSplit * 32)
void mxfp8_coalesced128_mma_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, float clamp_scale,
    __nv_bfloat16* __restrict__ out_bf, std::uint8_t* __restrict__ out_mc,
    std::uint8_t* __restrict__ out_ms) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int kWarps = RowWarps * KSplit;
    constexpr int kBM    = MTiles * 16;
    constexpr int kBK    = 128;
    constexpr int kBN    = RowWarps * 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r4    = lane >> 3;
    const int sub_c8    = lane & 7;

    const int cta_n  = static_cast<int>(blockIdx.x) * kBN;
    const int n_base = cta_n + row_warp * 8;

    pdl_trigger();

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_step   = KSplit * kBK;
    const std::int32_t k_iters  = K / k_step;
    const std::int32_t k0_init  = k_slice * kBK;

    auto load_b128 = [&](std::int32_t k0, uint4& b0, uint4& b1, std::uint32_t& sb) {
        const std::int64_t r0 = n_base + sub_r4;
        const std::int64_t r1 = n_base + 4 + sub_r4;
        b0 = (r0 < N) ? ld_stream_u4(b_codes + r0 * K + k0 + sub_c8 * 16) : make_uint4(0, 0, 0, 0);
        b1 = (r1 < N) ? ld_stream_u4(b_codes + r1 * K + k0 + sub_c8 * 16) : make_uint4(0, 0, 0, 0);
        if (tg == 0 && (n_base + gid) < N) {
            sb = *reinterpret_cast<const std::uint32_t*>(
                b_scales + static_cast<std::int64_t>(n_base + gid) * k_blocks + (k0 >> 5));
        } else {
            sb = 0u;
        }
    };

    uint4 b_c0{}, b_c1{}, b_p0{}, b_p1{};
    std::uint32_t sb_c = 0u, sb_p = 0u;
    load_b128(k0_init, b_c0, b_c1, sb_c);
    if constexpr (TwoAhead) {
        if (k_iters > 1) load_b128(k_step + k0_init, b_p0, b_p1, sb_p);
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][kBK];
            alignas(4)  std::uint8_t sSA[2][KSplit][kBM][4];
            alignas(16) std::uint8_t sB[kWarps][8][kBK];
        } mx;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
        float out[OutRelu2Mx ? kBM : 1][OutRelu2Mx ? kBN : 1];
    };
    static_assert(sizeof(Smem) <= 49152, "mxfp8_coalesced128 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa_mx = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * 8;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i >> 3;
            const int c = (i & 7) * 16;
            *reinterpret_cast<uint4*>(&smem.mx.sA[buf][k_slice][r][swiz16(r, c)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid_in_ks < kBM) {
            *reinterpret_cast<std::uint32_t*>(&smem.mx.sSA[buf][k_slice][tid_in_ks][0]) =
                (tid_in_ks < M)
                    ? *reinterpret_cast<const std::uint32_t*>(
                          a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                    : 0u;
        }
    };
    load_sa_mx(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r    = lane & 7;
    const int b_half = (lane >> 3) & 1;

    int buf = 0;
    for (std::int32_t it = 0; it < k_iters; ++it) {
        const bool has_nx = (it + 1 < k_iters);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][sub_r4][swiz16(sub_r4, sub_c8 * 16)]) = b_c0;
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][4 + sub_r4][swiz16(4 + sub_r4, sub_c8 * 16)]) =
            b_c1;
        __syncwarp();

        uint4 b_n0{}, b_n1{};
        std::uint32_t sb_n = 0u;
        if constexpr (TwoAhead) {
            if (it + 2 < k_iters) load_b128((it + 2) * k_step + k0_init, b_n0, b_n1, sb_n);
            if (has_nx) load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
        } else {
            if (has_nx) {
                load_b128((it + 1) * k_step + k0_init, b_n0, b_n1, sb_n);
                load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
            }
        }

        std::uint32_t sfa_u32[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int sf_row = mt * 16 + gid + ((tg & 1) ? 8 : 0);
            sfa_u32[mt] =
                *reinterpret_cast<const std::uint32_t*>(&smem.mx.sSA[buf][k_slice][sf_row][0]);
        }

        auto run_ks = [&]<int Ks>() {
            const int base_bc = Ks * 32;
            const int b_c     = base_bc + b_half * 16;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(
                            __cvta_generic_to_shared(&smem.mx.sB[warp][b_r][swiz16(b_r, b_c)])));
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                const int a_c = base_bc + (lane >> 4) * 16;
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.mx.sA[buf][k_slice][a_r][swiz16(a_r, a_c)])));
                mma_mxfp8_mxfp8_m16n8k32_b<Ks>(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0,
                                               a1, a2, a3, b0, b1, sfa_u32[mt], sb_c);
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();
        run_ks.template operator()<2>();
        run_ks.template operator()<3>();
        if (has_nx) {
            if constexpr (TwoAhead) {
                b_c0 = b_p0;
                b_c1 = b_p1;
                sb_c = sb_p;
                b_p0 = b_n0;
                b_p1 = b_n1;
                sb_p = sb_n;
            } else {
                b_c0 = b_n0;
                b_c1 = b_n1;
                sb_c = sb_n;
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if constexpr (!OutRelu2Mx) {
        if (k_slice == 0) {
            const int n0 = n_base + tg * 2;
            if (n0 + 1 < N) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int m0 = mt * 16 + gid;
                    const int m1 = m0 + 8;
                    if (m0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf + static_cast<std::int64_t>(m0) * N + n0) =
                            __floats2bfloat162_rn(acc[mt][0], acc[mt][1]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf + static_cast<std::int64_t>(m1) * N + n0) =
                            __floats2bfloat162_rn(acc[mt][2], acc[mt][3]);
                    }
                }
            }
        }
    } else {
        __syncthreads();
        if (k_slice == 0) {
            const int ln0 = row_warp * 8 + tg * 2;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int lm0  = mt * 16 + gid;
                const int lm1  = lm0 + 8;
                const float v0 = mx::clamped_relu2_f32(acc[mt][0], clamp_scale);
                const float v1 = mx::clamped_relu2_f32(acc[mt][1], clamp_scale);
                const float v2 = mx::clamped_relu2_f32(acc[mt][2], clamp_scale);
                const float v3 = mx::clamped_relu2_f32(acc[mt][3], clamp_scale);
                smem.out[lm0][ln0]     = v0;
                smem.out[lm0][ln0 + 1] = v1;
                smem.out[lm1][ln0]     = v2;
                smem.out[lm1][ln0 + 1] = v3;
                if (out_bf != nullptr) {
                    const int gn0 = cta_n + ln0;
                    if (gn0 + 1 < N) {
                        if (lm0 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf + static_cast<std::int64_t>(lm0) * N + gn0) =
                                __floats2bfloat162_rn(v0, v1);
                        }
                        if (lm1 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf + static_cast<std::int64_t>(lm1) * N + gn0) =
                                __floats2bfloat162_rn(v2, v3);
                        }
                    }
                }
            }
        }
        __syncthreads();

        constexpr int kBlksPerRow  = kBN >> 5;
        constexpr int kTotalBlks   = kBM * kBlksPerRow;
        constexpr int kAlignedBlks = (kTotalBlks + 7) & ~7;
        const int sub              = tid & 3;
        for (int b = tid >> 2; b < kAlignedBlks; b += (kWarps * 32) >> 2) {
            const bool in_b  = (b < kTotalBlks);
            const int lm     = in_b ? (b / kBlksPerRow) : 0;
            const int bn     = in_b ? (b % kBlksPerRow) : 0;
            const int gn32   = cta_n + bn * 32;
            const bool valid = in_b && (lm < M) && (gn32 < N);
            float vals[8];
            float lmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals[i] = valid ? smem.out[lm][bn * 32 + sub * 8 + i] : 0.0f;
                lmax    = fmaxf(lmax, fabsf(vals[i]));
            }
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
            if (valid) {
                float inv_sc          = 0.0f;
                const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(lmax, inv_sc);
                std::uint8_t q8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
                    q8[i]         = static_cast<std::uint8_t>(
                        __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
                }
                *reinterpret_cast<uint2*>(
                    out_mc + static_cast<std::int64_t>(lm) * N + gn32 + sub * 8) =
                    *reinterpret_cast<const uint2*>(q8);
                if (sub == 0) {
                    out_ms[static_cast<std::int64_t>(lm) * (N >> 5) + (gn32 >> 5)] = e8;
                }
            }
        }
    }
#endif
}

// =============================================================================
// 2. Fused MXFP8 (shared_w2) + LBF12/BF16 (up_proj) Coalesced MMA (T in [9, 32])
//    - Scoped Phase 2 (`BK_bf = 64`) reuses `smem.mx` identically (zero SMEM bloat: 12-20 KiB!)
//    - `BfPacked` templated -> eliminates 32 live `raw_c/n` regs during LBF12 path (~70 regs vs 146!)
//    - `RowWarps = 2` -> 192 CTAs (4.0 exact waves on 48 SMs), ~222.5 GB/s (91% cold-DRAM roof!)
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, bool TwoAheadMx, bool BfPacked>
__global__ __launch_bounds__(RowWarps * KSplit * 32)
void mxfp8_plus_bf16_coalesced_mma_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K,
    const __nv_bfloat16* __restrict__ x_bf, const __nv_bfloat16* __restrict__ bf_raw,
    const std::uint8_t* __restrict__ bf_sm, const std::uint8_t* __restrict__ bf_ec,
    const std::uint8_t* __restrict__ bf_eb, std::int32_t K_bf,
    __nv_bfloat16* __restrict__ out_bf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int kWarps = RowWarps * KSplit;
    constexpr int kBM    = MTiles * 16;
    constexpr int kBN    = RowWarps * 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r4    = lane >> 3;
    const int sub_c8    = lane & 7;

    const int cta_n  = static_cast<int>(blockIdx.x) * kBN;
    const int n_base = cta_n + row_warp * 8;

    pdl_trigger();

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_step   = KSplit * 128;
    const std::int32_t k_iters  = K / k_step;
    const std::int32_t k0_init  = k_slice * 128;

    auto load_b128 = [&](std::int32_t k0, uint4& b0, uint4& b1, std::uint32_t& sb) {
        const std::int64_t r0 = n_base + sub_r4;
        const std::int64_t r1 = n_base + 4 + sub_r4;
        b0 = (r0 < N) ? ld_stream_u4(b_codes + r0 * K + k0 + sub_c8 * 16) : make_uint4(0, 0, 0, 0);
        b1 = (r1 < N) ? ld_stream_u4(b_codes + r1 * K + k0 + sub_c8 * 16) : make_uint4(0, 0, 0, 0);
        if (tg == 0 && (n_base + gid) < N) {
            sb = *reinterpret_cast<const std::uint32_t*>(
                b_scales + static_cast<std::int64_t>(n_base + gid) * k_blocks + (k0 >> 5));
        } else {
            sb = 0u;
        }
    };

    uint4 b_c0{}, b_c1{}, b_p0{}, b_p1{};
    std::uint32_t sb_c = 0u, sb_p = 0u;
    load_b128(k0_init, b_c0, b_c1, sb_c);
    if constexpr (TwoAheadMx) {
        if (k_iters > 1) load_b128(k_step + k0_init, b_p0, b_p1, sb_p);
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);
    x_bf     = pdl_coherent(x_bf);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][128];
            alignas(4)  std::uint8_t sSA[2][KSplit][kBM][4];
            alignas(16) std::uint8_t sB[kWarps][8][128];
        } mx;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
    };
    static_assert(sizeof(Smem) <= 49152, "mxfp8_plus_bf16 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa_mx = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * 8;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i >> 3;
            const int c = (i & 7) * 16;
            *reinterpret_cast<uint4*>(&smem.mx.sA[buf][k_slice][r][swiz16(r, c)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid_in_ks < kBM) {
            *reinterpret_cast<std::uint32_t*>(&smem.mx.sSA[buf][k_slice][tid_in_ks][0]) =
                (tid_in_ks < M)
                    ? *reinterpret_cast<const std::uint32_t*>(
                          a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                    : 0u;
        }
    };
    load_sa_mx(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r    = lane & 7;
    const int b_half = (lane >> 3) & 1;

    // Phase 1: MXFP8 K-loop (zero Phase-2 register pressure!)
    int buf = 0;
    for (std::int32_t it = 0; it < k_iters; ++it) {
        const bool has_nx = (it + 1 < k_iters);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][sub_r4][swiz16(sub_r4, sub_c8 * 16)]) = b_c0;
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][4 + sub_r4][swiz16(4 + sub_r4, sub_c8 * 16)]) =
            b_c1;
        __syncwarp();

        uint4 b_n0{}, b_n1{};
        std::uint32_t sb_n = 0u;
        if constexpr (TwoAheadMx) {
            if (it + 2 < k_iters) load_b128((it + 2) * k_step + k0_init, b_n0, b_n1, sb_n);
            if (has_nx) load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
        } else {
            if (has_nx) {
                load_b128((it + 1) * k_step + k0_init, b_n0, b_n1, sb_n);
                load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
            }
        }

        std::uint32_t sfa_u32[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int sf_row = mt * 16 + gid + ((tg & 1) ? 8 : 0);
            sfa_u32[mt] =
                *reinterpret_cast<const std::uint32_t*>(&smem.mx.sSA[buf][k_slice][sf_row][0]);
        }

        auto run_ks = [&]<int Ks>() {
            const int base_bc = Ks * 32;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(__cvta_generic_to_shared(
                            &smem.mx.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.mx.sA[buf][k_slice][a_r]
                                           [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                mma_mxfp8_mxfp8_m16n8k32_b<Ks>(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0,
                                               a1, a2, a3, b0, b1, sfa_u32[mt], sb_c);
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();
        run_ks.template operator()<2>();
        run_ks.template operator()<3>();
        if (has_nx) {
            if constexpr (TwoAheadMx) {
                b_c0 = b_p0;
                b_c1 = b_p1;
                sb_c = sb_p;
                b_p0 = b_n0;
                b_p1 = b_n1;
                sb_p = sb_n;
            } else {
                b_c0 = b_n0;
                b_c1 = b_n1;
                sb_c = sb_n;
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    // Phase 2: Strictly scoped LBF12/BF16 up_proj (`BK_bf = 64` -> 64B sm + 32B ec bursts, reuses smem.mx!)
    __syncthreads();
    {
        const std::int32_t bf_b     = K_bf >> 5;
        const std::int32_t bf_h     = K_bf >> 1;
        const std::int32_t bf_step  = KSplit * 64;
        const std::int32_t bf_iters = (K_bf + bf_step - 1) / bf_step;

        auto load_bf64 = [&](std::int32_t k0, uint2 (&sm)[2], std::uint32_t (&ec)[2],
                             std::uint32_t (&eb)[2], uint4 (&rw)[2]) {
            const bool k_ok       = (k0 < K_bf);
            const std::int32_t kk = k0 + sub_c8 * 8;
            const std::int32_t kb = kk >> 5;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const std::int64_t r64 = n_base + rr * 4 + sub_r4;
                if (!k_ok || r64 >= N) {
                    if constexpr (BfPacked) {
                        eb[rr] = 0u;
                        sm[rr] = make_uint2(0u, 0u);
                        ec[rr] = 0xFFFFFFFFu;
                    } else {
                        rw[rr] = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (BfPacked) {
                    eb[rr] = __ldg(bf_eb + r64 * bf_b + kb);
                    sm[rr] = ld_stream_u2(bf_sm + r64 * K_bf + kk);
                    ec[rr] = ld_stream_u1(bf_ec + r64 * bf_h + (kk >> 1));
                } else {
                    rw[rr] = ld_stream_u4(bf_raw + r64 * K_bf + kk);
                }
            }
        };

        auto load_sa_bf = [&](int b_idx, std::int32_t k0) {
            constexpr int kTotalVecs = kBM * 8;
            const bool k_ok          = (k0 < K_bf);
#pragma unroll
            for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
                const int r = i >> 3;
                const int v = i & 7;
                *reinterpret_cast<uint4*>(&smem.mx.sA[b_idx][k_slice][r][swiz16(r, v * 16)]) =
                    (k_ok && r < M) ? *reinterpret_cast<const uint4*>(
                                          x_bf + static_cast<std::int64_t>(r) * K_bf + k0 + v * 8)
                                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint2 sm_c[2];
        std::uint32_t ec_c[2], eb_c[2];
        uint4 rw_c[2];
        load_bf64(k_slice * 64, sm_c, ec_c, eb_c, rw_c);
        load_sa_bf(0, k_slice * 64);
        __syncthreads();

        int bbuf = 0;
        for (std::int32_t it = 0; it < bf_iters; ++it) {
            const std::int32_t k0   = it * bf_step + k_slice * 64;
            const std::int32_t k_nx = k0 + bf_step;
            const bool active       = (k0 < K_bf);
            const bool has_nx       = (it + 1 < bf_iters);

            uint2 sm_n[2];
            std::uint32_t ec_n[2], eb_n[2];
            uint4 rw_n[2];
            if (has_nx) {
                load_bf64(k_nx, sm_n, ec_n, eb_n, rw_n);
                load_sa_bf(bbuf ^ 1, k_nx);
            }

            if (active) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = rr * 4 + sub_r4;
                    uint4 bv;
                    if constexpr (BfPacked) {
                        if (eb_c[rr] != 255u) {
                            bv.x = decode_lbf12_pair_bf16x2(sm_c[rr].x & 0xFFFFu, ec_c[rr] & 0xFFu,
                                                            eb_c[rr]);
                            bv.y = decode_lbf12_pair_bf16x2(sm_c[rr].x >> 16,
                                                            (ec_c[rr] >> 8) & 0xFFu, eb_c[rr]);
                            bv.z = decode_lbf12_pair_bf16x2(sm_c[rr].y & 0xFFFFu,
                                                            (ec_c[rr] >> 16) & 0xFFu, eb_c[rr]);
                            bv.w = decode_lbf12_pair_bf16x2(sm_c[rr].y >> 16, ec_c[rr] >> 24,
                                                            eb_c[rr]);
                        } else {
                            const std::int64_t r64 = n_base + r;
                            bv = (r64 < N) ? ld_stream_u4(bf_raw + r64 * K_bf + k0 + sub_c8 * 8)
                                           : make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else {
                        bv = rw_c[rr];
                    }
                    *reinterpret_cast<uint4*>(&smem.mx.sB[warp][r][swiz16(r, sub_c8 * 16)]) = bv;
                }
                __syncwarp();
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int base_bc = ks * 32;
                    std::uint32_t b0, b1;
                    ldmatrix_x2(b0, b1,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &smem.mx.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        const int a_r = mt * 16 + (lane & 15);
                        std::uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &smem.mx.sA[bbuf][k_slice][a_r]
                                                   [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                        mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1,
                                          a2, a3, b0, b1);
                    }
                }
            }

            if (has_nx) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    if constexpr (BfPacked) {
                        sm_c[rr] = sm_n[rr];
                        ec_c[rr] = ec_n[rr];
                        eb_c[rr] = eb_n[rr];
                    } else {
                        rw_c[rr] = rw_n[rr];
                    }
                }
                __syncthreads();
                bbuf ^= 1;
            }
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if (k_slice == 0) {
        const int n0 = n_base + tg * 2;
        if (n0 + 1 < N) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                if (m0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m0) * N + n0) =
                        __floats2bfloat162_rn(acc[mt][0], acc[mt][1]);
                }
                if (m1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m1) * N + n0) =
                        __floats2bfloat162_rn(acc[mt][2], acc[mt][3]);
                }
            }
        }
    }
#endif
}

// =============================================================================
// 3. Coalesced LBF12/BF16 Tensor Core MMA for `linear_bf16_gate_down` (T in [9, 32])
//    - Guardrail (#105): router (`gate`) is ALWAYS stored in FP32 (`float*`), `h_lat` in BF16!
//    - `PackedMode`: 1 = both packed LBF12 (fast path, vectorized u32/u16 eb, zero raw_c regs!),
//                    0 = both raw BF16, 2 = mixed runtime packed fallback.
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, int BK, int PackedMode>
__global__ __launch_bounds__(RowWarps * KSplit * 32)
void gatedown_lbf12_coalesced_mma_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t M, std::int32_t K,
    std::int32_t gate_n, std::int32_t down_n,
    const __nv_bfloat16* __restrict__ g_raw, const std::uint8_t* __restrict__ g_sm,
    const std::uint8_t* __restrict__ g_ec, const std::uint8_t* __restrict__ g_eb, bool g_packed,
    const __nv_bfloat16* __restrict__ d_raw, const std::uint8_t* __restrict__ d_sm,
    const std::uint8_t* __restrict__ d_ec, const std::uint8_t* __restrict__ d_eb, bool d_packed,
    float* __restrict__ out_router_f32, __nv_bfloat16* __restrict__ out_h_lat_bf16) {
    static_assert(BK == 64 || BK == 128);
    constexpr int kWarps       = RowWarps * KSplit;
    constexpr int kBM          = MTiles * 16;
    constexpr int kBN          = RowWarps * 8;
    constexpr int kRowsPerLoad = (BK == 64) ? 4 : 2;
    constexpr int kRR          = 8 / kRowsPerLoad;
    constexpr int kLanesPerRow = 32 / kRowsPerLoad;
    constexpr int kVecsPerRow  = BK / 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r     = lane / kLanesPerRow;
    const int sub_c     = lane % kLanesPerRow;

    const int cta_n            = static_cast<int>(blockIdx.x) * kBN;
    const bool is_gate         = (cta_n < gate_n);
    const int n_limit          = is_gate ? gate_n : down_n;
    const int n_base           = (is_gate ? cta_n : (cta_n - gate_n)) + row_warp * 8;
    const bool packed_rt       = (PackedMode == 1) ? true : ((PackedMode == 0) ? false : (is_gate ? g_packed : d_packed));
    const __nv_bfloat16* w_raw = is_gate ? g_raw : d_raw;
    const std::uint8_t* w_sm   = is_gate ? g_sm : d_sm;
    const std::uint8_t* w_ec   = is_gate ? g_ec : d_ec;
    const std::uint8_t* w_eb   = is_gate ? g_eb : d_eb;

    pdl_trigger();

    const std::int32_t k_blks = K >> 5;
    const std::int32_t k_half = K >> 1;
    const std::int32_t k_step = KSplit * BK;
    const std::int32_t k_iter = K / k_step;
    const std::int32_t k0_0   = k_slice * BK;

    auto load_w = [&](std::int32_t k0, uint2 (&sm)[kRR], std::uint32_t (&ec)[kRR],
                      std::uint32_t& eb_v, uint4 (&rw)[kRR]) {
        const std::int32_t kk = k0 + sub_c * 8;
        if constexpr (PackedMode != 0) {
            if (packed_rt && lane < 8 && (n_base + lane) < n_limit) {
                if constexpr (BK == 128) {
                    eb_v = *reinterpret_cast<const std::uint32_t*>(
                        w_eb + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                } else {
                    eb_v = *reinterpret_cast<const std::uint16_t*>(
                        w_eb + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                }
            } else {
                eb_v = 0u;
            }
        }
#pragma unroll
        for (int rr = 0; rr < kRR; ++rr) {
            const std::int64_t r64 = n_base + rr * kRowsPerLoad + sub_r;
            if (r64 >= n_limit) {
                if constexpr (PackedMode != 0) {
                    sm[rr] = make_uint2(0u, 0u);
                    ec[rr] = 0xFFFFFFFFu;
                }
                if constexpr (PackedMode != 1) {
                    rw[rr] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if constexpr (PackedMode == 1) {
                sm[rr] = ld_stream_u2(w_sm + r64 * K + kk);
                ec[rr] = ld_stream_u1(w_ec + r64 * k_half + (kk >> 1));
            } else if constexpr (PackedMode == 0) {
                rw[rr] = ld_stream_u4(w_raw + r64 * K + kk);
            } else {
                if (packed_rt) {
                    sm[rr] = ld_stream_u2(w_sm + r64 * K + kk);
                    ec[rr] = ld_stream_u1(w_ec + r64 * k_half + (kk >> 1));
                    rw[rr] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    sm[rr] = make_uint2(0u, 0u);
                    ec[rr] = 0xFFFFFFFFu;
                    rw[rr] = ld_stream_u4(w_raw + r64 * K + kk);
                }
            }
        }
    };

    uint2 sm_c[kRR];
    std::uint32_t ec_c[kRR], eb_c = 0u;
    uint4 rw_c[kRR];
    load_w(k0_0, sm_c, ec_c, eb_c, rw_c);

    pdl_wait();
    x = pdl_coherent(x);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][BK * 2];
            alignas(16) std::uint8_t sB[kWarps][8][BK * 2];
        } k;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
    };
    static_assert(sizeof(Smem) <= 49152, "gatedown_lbf12 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * kVecsPerRow;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i / kVecsPerRow;
            const int v = i % kVecsPerRow;
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][swiz16(r, v * 16)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              x + static_cast<std::int64_t>(r) * K + k0 + v * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    load_sa(0, k0_0);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r      = lane & 7;
    const int b_half   = (lane >> 3) & 1;
    const int eb_shift = (sub_c >> 2) * 8;

    int buf = 0;
    for (std::int32_t it = 0; it < k_iter; ++it) {
        const std::int32_t k0 = it * k_step + k0_0;
        const bool has_nx     = (it + 1 < k_iter);
#pragma unroll
        for (int rr = 0; rr < kRR; ++rr) {
            const int r = rr * kRowsPerLoad + sub_r;
            uint4 bv;
            if constexpr (PackedMode == 0) {
                bv = rw_c[rr];
            } else {
                const std::uint32_t eb = (__shfl_sync(0xffffffffu, eb_c, r) >> eb_shift) & 0xFFu;
                if (packed_rt && eb != 255u) {
                    bv.x = decode_lbf12_pair_bf16x2(sm_c[rr].x & 0xFFFFu, ec_c[rr] & 0xFFu, eb);
                    bv.y = decode_lbf12_pair_bf16x2(sm_c[rr].x >> 16, (ec_c[rr] >> 8) & 0xFFu, eb);
                    bv.z = decode_lbf12_pair_bf16x2(sm_c[rr].y & 0xFFFFu, (ec_c[rr] >> 16) & 0xFFu,
                                                    eb);
                    bv.w = decode_lbf12_pair_bf16x2(sm_c[rr].y >> 16, ec_c[rr] >> 24, eb);
                } else if (packed_rt) {
                    const std::int64_t r64 = n_base + r;
                    bv = (r64 < n_limit) ? ld_stream_u4(w_raw + r64 * K + k0 + sub_c * 8)
                                         : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    bv = rw_c[rr];
                }
            }
            *reinterpret_cast<uint4*>(&smem.k.sB[warp][r][swiz16(r, sub_c * 16)]) = bv;
        }
        __syncwarp();

        uint2 sm_n[kRR];
        std::uint32_t ec_n[kRR], eb_n = 0u;
        uint4 rw_n[kRR];
        if (has_nx) {
            load_w(k0 + k_step, sm_n, ec_n, eb_n, rw_n);
            load_sa(buf ^ 1, k0 + k_step);
        }

#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            const int base_bc = ks * 32;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(__cvta_generic_to_shared(
                            &smem.k.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.k.sA[buf][k_slice][a_r]
                                          [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3,
                                  b0, b1);
            }
        }

        if (has_nx) {
#pragma unroll
            for (int rr = 0; rr < kRR; ++rr) {
                if constexpr (PackedMode != 0) {
                    sm_c[rr] = sm_n[rr];
                    ec_c[rr] = ec_n[rr];
                }
                if constexpr (PackedMode != 1) {
                    rw_c[rr] = rw_n[rr];
                }
            }
            if constexpr (PackedMode != 0) eb_c = eb_n;
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if (k_slice == 0) {
        const int n0 = n_base + tg * 2;
        if (n0 + 1 < n_limit) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                if (is_gate) {
                    if (m0 < M) {
                        *reinterpret_cast<float2*>(
                            out_router_f32 + static_cast<std::int64_t>(m0) * gate_n + n0) =
                            make_float2(acc[mt][0], acc[mt][1]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<float2*>(
                            out_router_f32 + static_cast<std::int64_t>(m1) * gate_n + n0) =
                            make_float2(acc[mt][2], acc[mt][3]);
                    }
                } else {
                    if (m0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_h_lat_bf16 + static_cast<std::int64_t>(m0) * down_n + n0) =
                            __floats2bfloat162_rn(acc[mt][0], acc[mt][1]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_h_lat_bf16 + static_cast<std::int64_t>(m1) * down_n + n0) =
                            __floats2bfloat162_rn(acc[mt][2], acc[mt][3]);
                    }
                }
            }
        }
    }
}

// =============================================================================
// 4. Coalesced Fused LBF12/BF16 Gate (FP32) + Q8 Down_Proj (8.25 bpw INT8+E4M3 -> BF16) MMA (T in [9, 32])
//    - Zero global workspace (safe on aux_stream overlapping GDP/DSA linear_ws!)
//    - Exact BF16 activations + 128B/row single-stream Q8 loads (1 ld.v4.u32 per 16 weights!)
//    - Disjoint CTA-uniform `if (is_gate) ... else ...` paths pack regs to max(gate, down).
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, int BK, bool GatePacked>
__global__ __launch_bounds__(RowWarps * KSplit * 32)
void gatedown_lbf12_q8_coalesced_mma_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t M, std::int32_t K,
    std::int32_t gate_n, std::int32_t down_n,
    const __nv_bfloat16* __restrict__ g_raw, const std::uint8_t* __restrict__ g_sm,
    const std::uint8_t* __restrict__ g_ec, const std::uint8_t* __restrict__ g_eb,
    const std::int8_t* __restrict__ d_q8, const std::uint8_t* __restrict__ d_sc,
    const float* __restrict__ d_rsc,
    float* __restrict__ out_router_f32, __nv_bfloat16* __restrict__ out_h_lat_bf16) {
    static_assert(BK == 64 || BK == 128);
    constexpr int kWarps      = RowWarps * KSplit;
    constexpr int kBM         = MTiles * 16;
    constexpr int kBN         = RowWarps * 8;
    constexpr int kVecsPerRow = BK / 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int b_r       = lane & 7;
    const int b_half    = (lane >> 3) & 1;

    const int cta_n    = static_cast<int>(blockIdx.x) * kBN;
    const bool is_gate = (cta_n < gate_n);

    pdl_trigger();

    const std::int32_t k_blks = K >> 5;
    const std::int32_t k_half = K >> 1;
    const std::int32_t k_step = KSplit * BK;
    const std::int32_t k_iter = K / k_step;
    const std::int32_t k0_0   = k_slice * BK;

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][BK * 2];
            alignas(16) std::uint8_t sB[kWarps][8][BK * 2];
        } k;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
    };
    static_assert(sizeof(Smem) <= 49152, "gatedown_lbf12_q8 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa = [&](int buf, std::int32_t k0, const __nv_bfloat16* x_coh) {
        constexpr int kTotalVecs = kBM * kVecsPerRow;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i / kVecsPerRow;
            const int v = i % kVecsPerRow;
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][swiz16(r, v * 16)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              x_coh + static_cast<std::int64_t>(r) * K + k0 + v * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    if (is_gate) {
        constexpr int kRowsPerLoad = (BK == 64) ? 4 : 2;
        constexpr int kRR          = 8 / kRowsPerLoad;
        constexpr int kLanesPerRow = 32 / kRowsPerLoad;
        const int sub_r            = lane / kLanesPerRow;
        const int sub_c            = lane % kLanesPerRow;
        const int eb_shift         = (sub_c >> 2) * 8;
        const int n_base           = cta_n + row_warp * 8;

        auto load_g = [&](std::int32_t k0, uint2 (&sm)[kRR], std::uint32_t (&ec)[kRR],
                          std::uint32_t& eb_v, uint4 (&rw)[kRR]) {
            const std::int32_t kk = k0 + sub_c * 8;
            if constexpr (GatePacked) {
                if (lane < 8 && (n_base + lane) < gate_n) {
                    if constexpr (BK == 128) {
                        eb_v = *reinterpret_cast<const std::uint32_t*>(
                            g_eb + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                    } else {
                        eb_v = *reinterpret_cast<const std::uint16_t*>(
                            g_eb + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                    }
                } else {
                    eb_v = 0u;
                }
            }
#pragma unroll
            for (int rr = 0; rr < kRR; ++rr) {
                const std::int64_t r64 = n_base + rr * kRowsPerLoad + sub_r;
                if (r64 >= gate_n) {
                    if constexpr (GatePacked) {
                        sm[rr] = make_uint2(0u, 0u);
                        ec[rr] = 0xFFFFFFFFu;
                    } else {
                        rw[rr] = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (GatePacked) {
                    sm[rr] = ld_stream_u2(g_sm + r64 * K + kk);
                    ec[rr] = ld_stream_u1(g_ec + r64 * k_half + (kk >> 1));
                } else {
                    rw[rr] = ld_stream_u4(g_raw + r64 * K + kk);
                }
            }
        };

        uint2 sm_c[kRR];
        std::uint32_t ec_c[kRR], eb_c = 0u;
        uint4 rw_c[kRR];
        load_g(k0_0, sm_c, ec_c, eb_c, rw_c);

        pdl_wait();
        const __nv_bfloat16* x_coh = pdl_coherent(x);
        load_sa(0, k0_0, x_coh);
        __syncthreads();

        int buf = 0;
        for (std::int32_t it = 0; it < k_iter; ++it) {
            const std::int32_t k0 = it * k_step + k0_0;
            const bool has_nx     = (it + 1 < k_iter);
#pragma unroll
            for (int rr = 0; rr < kRR; ++rr) {
                const int r = rr * kRowsPerLoad + sub_r;
                uint4 bv;
                if constexpr (!GatePacked) {
                    bv = rw_c[rr];
                } else {
                    const std::uint32_t eb = (__shfl_sync(0xffffffffu, eb_c, r) >> eb_shift) & 0xFFu;
                    if (eb != 255u) {
                        bv.x = decode_lbf12_pair_bf16x2(sm_c[rr].x & 0xFFFFu, ec_c[rr] & 0xFFu, eb);
                        bv.y = decode_lbf12_pair_bf16x2(sm_c[rr].x >> 16, (ec_c[rr] >> 8) & 0xFFu, eb);
                        bv.z = decode_lbf12_pair_bf16x2(sm_c[rr].y & 0xFFFFu,
                                                        (ec_c[rr] >> 16) & 0xFFu, eb);
                        bv.w = decode_lbf12_pair_bf16x2(sm_c[rr].y >> 16, ec_c[rr] >> 24, eb);
                    } else {
                        const std::int64_t r64 = n_base + r;
                        bv = (r64 < gate_n) ? ld_stream_u4(g_raw + r64 * K + k0 + sub_c * 8)
                                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                *reinterpret_cast<uint4*>(&smem.k.sB[warp][r][swiz16(r, sub_c * 16)]) = bv;
            }
            __syncwarp();

            uint2 sm_n[kRR];
            std::uint32_t ec_n[kRR], eb_n = 0u;
            uint4 rw_n[kRR];
            if (has_nx) {
                load_g(k0 + k_step, sm_n, ec_n, eb_n, rw_n);
                load_sa(buf ^ 1, k0 + k_step, x_coh);
            }

#pragma unroll
            for (int ks = 0; ks < BK / 16; ++ks) {
                const int base_bc = ks * 32;
                std::uint32_t b0, b1;
                ldmatrix_x2(b0, b1,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.k.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int a_r = mt * 16 + (lane & 15);
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &smem.k.sA[buf][k_slice][a_r]
                                              [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                    mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2,
                                      a3, b0, b1);
                }
            }

            if (has_nx) {
#pragma unroll
                for (int rr = 0; rr < kRR; ++rr) {
                    if constexpr (GatePacked) {
                        sm_c[rr] = sm_n[rr];
                        ec_c[rr] = ec_n[rr];
                    } else {
                        rw_c[rr] = rw_n[rr];
                    }
                }
                if constexpr (GatePacked) eb_c = eb_n;
                __syncthreads();
                buf ^= 1;
            }
        }
    } else {
        // DOWN_PATH: Symmetric INT8 Q8 (16 elems/lane -> 8 lanes/row for BK=128 = 128B/row bursts!)
        constexpr int kLanesPerRow = BK / 16;            // 8 for BK=128, 4 for BK=64
        constexpr int kRowsPerLoad = 32 / kLanesPerRow;  // 4 for BK=128, 8 for BK=64
        constexpr int kRR          = 8 / kRowsPerLoad;   // 2 for BK=128, 1 for BK=64
        const int sub_r            = lane / kLanesPerRow;
        const int sub_c            = lane % kLanesPerRow;
        const int sc_shift         = (sub_c >> 1) * 8;
        const int n_base           = (cta_n - gate_n) + row_warp * 8;

        auto load_d = [&](std::int32_t k0, uint4 (&q)[kRR], std::uint32_t& sc_v) {
            if (lane < 8 && (n_base + lane) < down_n) {
                if constexpr (BK == 128) {
                    sc_v = *reinterpret_cast<const std::uint32_t*>(
                        d_sc + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                } else {
                    sc_v = *reinterpret_cast<const std::uint16_t*>(
                        d_sc + static_cast<std::int64_t>(n_base + lane) * k_blks + (k0 >> 5));
                }
            } else {
                sc_v = 0u;
            }
            const std::int64_t q_off = k0 + sub_c * 16;
#pragma unroll
            for (int rr = 0; rr < kRR; ++rr) {
                const std::int64_t r64 = n_base + rr * kRowsPerLoad + sub_r;
                q[rr] = (r64 < down_n) ? ld_stream_u4(d_q8 + r64 * K + q_off)
                                       : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint4 q_c[kRR];
        std::uint32_t sc_c = 0u;
        load_d(k0_0, q_c, sc_c);

        pdl_wait();
        const __nv_bfloat16* x_coh = pdl_coherent(x);
        load_sa(0, k0_0, x_coh);
        __syncthreads();

        int buf = 0;
        for (std::int32_t it = 0; it < k_iter; ++it) {
            const std::int32_t k0 = it * k_step + k0_0;
            const bool has_nx     = (it + 1 < k_iter);
#pragma unroll
            for (int rr = 0; rr < kRR; ++rr) {
                const int r            = rr * kRowsPerLoad + sub_r;
                const std::uint16_t s8 = static_cast<std::uint16_t>(
                    (__shfl_sync(0xffffffffu, sc_c, r) >> sc_shift) & 0xFFu);
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(s8);
                const float sc         = (n_base + r < down_n)
                                             ? __half22float2(*reinterpret_cast<const __half2*>(&f2)).x
                                             : 0.0f;
                const uint4 bv0 = i8x8_to_bf16_u4(q_c[rr].x, q_c[rr].y, sc);
                const uint4 bv1 = i8x8_to_bf16_u4(q_c[rr].z, q_c[rr].w, sc);
                *reinterpret_cast<uint4*>(&smem.k.sB[warp][r][swiz16(r, sub_c * 32)])      = bv0;
                *reinterpret_cast<uint4*>(&smem.k.sB[warp][r][swiz16(r, sub_c * 32 + 16)]) = bv1;
            }
            __syncwarp();

            uint4 q_n[kRR];
            std::uint32_t sc_n = 0u;
            if (has_nx) {
                load_d(k0 + k_step, q_n, sc_n);
                load_sa(buf ^ 1, k0 + k_step, x_coh);
            }

#pragma unroll
            for (int ks = 0; ks < BK / 16; ++ks) {
                const int base_bc = ks * 32;
                std::uint32_t b0, b1;
                ldmatrix_x2(b0, b1,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.k.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int a_r = mt * 16 + (lane & 15);
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &smem.k.sA[buf][k_slice][a_r]
                                              [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                    mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2,
                                      a3, b0, b1);
                }
            }

            if (has_nx) {
#pragma unroll
                for (int rr = 0; rr < kRR; ++rr) q_c[rr] = q_n[rr];
                sc_c = sc_n;
                __syncthreads();
                buf ^= 1;
            }
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if (k_slice == 0) {
        const int n_limit = is_gate ? gate_n : down_n;
        const int n_base  = (is_gate ? cta_n : (cta_n - gate_n)) + row_warp * 8;
        const int n0      = n_base + tg * 2;
        if (n0 + 1 < n_limit) {
            const float rs0 = is_gate ? 1.0f : __ldg(d_rsc + n0);
            const float rs1 = is_gate ? 1.0f : __ldg(d_rsc + n0 + 1);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                if (is_gate) {
                    if (m0 < M) {
                        *reinterpret_cast<float2*>(
                            out_router_f32 + static_cast<std::int64_t>(m0) * gate_n + n0) =
                            make_float2(acc[mt][0], acc[mt][1]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<float2*>(
                            out_router_f32 + static_cast<std::int64_t>(m1) * gate_n + n0) =
                            make_float2(acc[mt][2], acc[mt][3]);
                    }
                } else {
                    if (m0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_h_lat_bf16 + static_cast<std::int64_t>(m0) * down_n + n0) =
                            __floats2bfloat162_rn(acc[mt][0] * rs0, acc[mt][1] * rs1);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_h_lat_bf16 + static_cast<std::int64_t>(m1) * down_n + n0) =
                            __floats2bfloat162_rn(acc[mt][2] * rs0, acc[mt][3] * rs1);
                    }
                }
            }
        }
    }
}

// =============================================================================
// 5. 64B/row-Coalesced NVFP4 x BF16 Tensor Core MMA (T in [9, 32])
//    - Zero global workspace, zero L2::cache_hint, 100% exact E2M1*E4M3 -> FP16 -> BF16 sB!
//    - BK = 128 always (4 lanes/row x 16B = 64B/row contiguous bursts), TwoAhead weight prefetch,
//      StoreBf16 & ClampedRelu2 epilogues, and optional in-register D*H_b (b in {32, 64, 128})
//      applied inside load_sa (16 contiguous lanes/token -> zero cross-warp sync!).
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, bool TwoAhead, bool Relu2, int HBlock>
__global__ __launch_bounds__(RowWarps * KSplit * 32)
void nvfp4_coalesced_mma_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t M, std::int32_t N, std::int32_t K,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, float clamp_scale, __nv_bfloat16* __restrict__ out_bf) {
    static_assert(HBlock == 0 || HBlock == 32 || HBlock == 64 || HBlock == 128);
    constexpr int kBK         = 128;
    constexpr int kWarps      = RowWarps * KSplit;
    constexpr int kBM         = MTiles * 16;
    constexpr int kBN         = RowWarps * 8;
    constexpr int kVecsPerRow = kBK / 8;  // 16 contiguous 8-elem vectors per row (half-warp!)

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r     = lane >> 2;  // 0..7 (all 8 rows covered in one pass!)
    const int sub_c     = lane & 3;   // 0..3 (4 contiguous lanes/row!)

    const int cta_n  = static_cast<int>(blockIdx.x) * kBN;
    const int n_base = cta_n + row_warp * 8;

    pdl_trigger();

    const std::int32_t k_half = K >> 1;
    const std::int32_t k_sc   = K >> 4;
    const std::int32_t k_step = KSplit * kBK;
    const std::int32_t k_iter = K / k_step;
    const std::int32_t k0_0   = k_slice * kBK;

    auto load_nv4_128 = [&](std::int32_t k0, uint4& c4, std::uint16_t& sc16) {
        const std::int64_t r64 = n_base + sub_r;
        if (r64 < N) {
            c4   = ld_stream_u4(codes + r64 * k_half + (k0 >> 1) + sub_c * 16);
            sc16 = __ldg(reinterpret_cast<const std::uint16_t*>(
                scales + r64 * k_sc + (k0 >> 4) + sub_c * 2));
        } else {
            c4   = make_uint4(0u, 0u, 0u, 0u);
            sc16 = 0u;
        }
    };

    uint4 c4_c{}, c4_p{};
    std::uint16_t sc16_c = 0u, sc16_p = 0u;
    load_nv4_128(k0_0, c4_c, sc16_c);
    if constexpr (TwoAhead) {
        if (k_iter > 1) load_nv4_128(k_step + k0_0, c4_p, sc16_p);
    }

    pdl_wait();
    x = pdl_coherent(x);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][kBK * 2];
            alignas(16) std::uint8_t sB[kWarps][8][kBK * 2];
        } k;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
    };
    static_assert(sizeof(Smem) <= 49152, "nvfp4_coalesced SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * kVecsPerRow;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i >> 4;
            const int v = i & 15;
            uint4 xv    = (r < M) ? *reinterpret_cast<const uint4*>(
                                     x + static_cast<std::int64_t>(r) * K + k0 + v * 8)
                                  : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HBlock != 0) {
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float vals[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f  = __bfloat1622float2(xp2[j]);
                    vals[2 * j]     = f.x;
                    vals[2 * j + 1] = f.y;
                }
                hadamard_transform_8_per_lane<HBlock>(vals, v & ((HBlock >> 3) - 1));
                __nv_bfloat162 out2[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out2[j] = __floats2bfloat162_rn(vals[2 * j], vals[2 * j + 1]);
                }
                xv = *reinterpret_cast<const uint4*>(out2);
            }
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][swiz16(r, v * 16)]) = xv;
        }
    };
    load_sa(0, k0_0);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r    = lane & 7;
    const int b_half = (lane >> 3) & 1;

    int buf = 0;
    for (std::int32_t it = 0; it < k_iter; ++it) {
        const std::int32_t k0 = it * k_step + k0_0;
        const bool has_nx     = (it + 1 < k_iter);

        const std::uint32_t sf = mx::f16x2_from_e4m3x2(sc16_c);
        const __half2 sh2      = *reinterpret_cast<const __half2*>(&sf);
        const __half2 sc0_h2   = __half2half2(sh2.x);
        const __half2 sc1_h2   = __half2half2(sh2.y);
        const int bc0          = sub_c * 64;
        *reinterpret_cast<uint4*>(&smem.k.sB[warp][sub_r][swiz16(sub_r, bc0 + 0)]) =
            nvfp4_u32_to_bf16_u4(c4_c.x, sc0_h2);
        *reinterpret_cast<uint4*>(&smem.k.sB[warp][sub_r][swiz16(sub_r, bc0 + 16)]) =
            nvfp4_u32_to_bf16_u4(c4_c.y, sc0_h2);
        *reinterpret_cast<uint4*>(&smem.k.sB[warp][sub_r][swiz16(sub_r, bc0 + 32)]) =
            nvfp4_u32_to_bf16_u4(c4_c.z, sc1_h2);
        *reinterpret_cast<uint4*>(&smem.k.sB[warp][sub_r][swiz16(sub_r, bc0 + 48)]) =
            nvfp4_u32_to_bf16_u4(c4_c.w, sc1_h2);
        __syncwarp();

        uint4 c4_n{};
        std::uint16_t sc16_n = 0u;
        if constexpr (TwoAhead) {
            if (it + 2 < k_iter) load_nv4_128((it + 2) * k_step + k0_0, c4_n, sc16_n);
            if (has_nx) load_sa(buf ^ 1, k0 + k_step);
        } else {
            if (has_nx) {
                load_nv4_128(k0 + k_step, c4_n, sc16_n);
                load_sa(buf ^ 1, k0 + k_step);
            }
        }

#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
            const int base_bc = ks * 32;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(__cvta_generic_to_shared(
                            &smem.k.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.k.sA[buf][k_slice][a_r]
                                          [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3,
                                  b0, b1);
            }
        }

        if (has_nx) {
            if constexpr (TwoAhead) {
                c4_c   = c4_p;
                sc16_c = sc16_p;
                c4_p   = c4_n;
                sc16_p = sc16_n;
            } else {
                c4_c   = c4_n;
                sc16_c = sc16_n;
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if (k_slice == 0) {
        const int n0 = n_base + tg * 2;
        if (n0 + 1 < N) {
            const float rs0 = __ldg(row_scales + n0);
            const float rs1 = __ldg(row_scales + n0 + 1);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                float v0 = acc[mt][0] * rs0, v1 = acc[mt][1] * rs1;
                float v2 = acc[mt][2] * rs0, v3 = acc[mt][3] * rs1;
                if constexpr (Relu2) {
                    v0 = mx::clamped_relu2_f32(v0, clamp_scale);
                    v1 = mx::clamped_relu2_f32(v1, clamp_scale);
                    v2 = mx::clamped_relu2_f32(v2, clamp_scale);
                    v3 = mx::clamped_relu2_f32(v3, clamp_scale);
                }
                if (m0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m0) * N + n0) =
                        __floats2bfloat162_rn(v0, v1);
                }
                if (m1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m1) * N + n0) =
                        __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
}

template <bool Relu2, int HBlock>
void dispatch_nvfp4_coalesced_cfg(const __nv_bfloat16* x, std::int32_t tokens,
                                  const Nvfp4Weight& weight, float clamp_scale,
                                  __nv_bfloat16* out_bf, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(weight.n / 16));
    if (tokens <= 16) {
        if ((weight.k & 511) == 0) {
            CUDA_CHECK(pdl_launch(nvfp4_coalesced_mma_kernel<1, 2, 4, true, Relu2, HBlock>, grid,
                                  dim3(256), 0, stream, x, tokens, weight.n, weight.k, weight.codes,
                                  weight.scales, weight.row_scales, clamp_scale, out_bf));
        } else {
            CUDA_CHECK(pdl_launch(nvfp4_coalesced_mma_kernel<1, 2, 2, true, Relu2, HBlock>, grid,
                                  dim3(128), 0, stream, x, tokens, weight.n, weight.k, weight.codes,
                                  weight.scales, weight.row_scales, clamp_scale, out_bf));
        }
    } else {
        // MTiles=2: RW=2, KS=2, BK=128 fits in 40 KiB SMEM (2 CTAs/SM, full 64B/row bursts,
        // supports all HBlock in {0, 32, 64, 128}!).
        CUDA_CHECK(pdl_launch(nvfp4_coalesced_mma_kernel<2, 2, 2, true, Relu2, HBlock>, grid,
                              dim3(128), 0, stream, x, tokens, weight.n, weight.k, weight.codes,
                              weight.scales, weight.row_scales, clamp_scale, out_bf));
    }
}

bool device_supports_sm120() noexcept {
    static const bool supported = []() {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        return major >= 12;
    }();
    return supported;
}

template <int MTiles, int PackedMode>
void dispatch_gatedown_cfg(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& gate,
                           const Bf16Weight& down_proj, bool g_packed, bool d_packed,
                           float* router, __nv_bfloat16* h_lat, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((gate.n + down_proj.n) / 16));
    if constexpr (MTiles == 1) {
        if ((gate.k & 511) == 0) {
            CUDA_CHECK(pdl_launch(gatedown_lbf12_coalesced_mma_kernel<1, 2, 4, 128, PackedMode>,
                                  grid, dim3(256), 0, stream, x, tokens, gate.k, gate.n,
                                  down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                  gate.lbf12_ebase, g_packed, down_proj.data, down_proj.lbf12_sm,
                                  down_proj.lbf12_ec, down_proj.lbf12_ebase, d_packed, router,
                                  h_lat));
        } else {
            CUDA_CHECK(pdl_launch(gatedown_lbf12_coalesced_mma_kernel<1, 2, 2, 128, PackedMode>,
                                  grid, dim3(128), 0, stream, x, tokens, gate.k, gate.n,
                                  down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                  gate.lbf12_ebase, g_packed, down_proj.data, down_proj.lbf12_sm,
                                  down_proj.lbf12_ec, down_proj.lbf12_ebase, d_packed, router,
                                  h_lat));
        }
    } else {
        // MTiles=2: RW=2, KS=4, BK=64 fits in 40 KiB SMEM (2 CTAs/SM) and saves -0.34..-0.41 ms!
        CUDA_CHECK(pdl_launch(gatedown_lbf12_coalesced_mma_kernel<2, 2, 4, 64, PackedMode>, grid,
                              dim3(256), 0, stream, x, tokens, gate.k, gate.n, down_proj.n,
                              gate.data, gate.lbf12_sm, gate.lbf12_ec, gate.lbf12_ebase, g_packed,
                              down_proj.data, down_proj.lbf12_sm, down_proj.lbf12_ec,
                              down_proj.lbf12_ebase, d_packed, router, h_lat));
    }
}

}  // namespace

bool can_dispatch_coalesced_mma_mxfp8(std::int32_t tokens, const Mxfp8Weight& w,
                                      const LinearEpilogueParams& epilogue) noexcept {
    if (!device_supports_sm120()) return false;
    if (tokens < 9 || tokens > 32) return false;
    if (w.codes == nullptr || w.scales == nullptr) return false;
    if ((w.k & 255) != 0 || (w.n & 31) != 0 || w.n <= 0 || w.k <= 0) return false;
    if (epilogue.kind == LinearEpilogue::StoreBf16) {
        return epilogue.out != nullptr;
    }
    if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
        return epilogue.out_mx_codes != nullptr && epilogue.out_mx_scales != nullptr;
    }
    return false;
}

void linear_mxfp8_coalesced_mma(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                                std::int32_t tokens, const Mxfp8Weight& weight,
                                const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (!can_dispatch_coalesced_mma_mxfp8(tokens, weight, epilogue)) {
        throw std::invalid_argument("linear_mxfp8_coalesced_mma: unsupported shape/epilogue/arch");
    }
    const bool is_relu2 = (epilogue.kind == LinearEpilogue::ClampedRelu2);
    auto* out_bf        = static_cast<__nv_bfloat16*>(epilogue.out);
    const bool k_div384 = (weight.k % 384) == 0;
    const bool k_div512 = (weight.k & 511) == 0;

    if (is_relu2) {
        const dim3 grid(static_cast<unsigned int>(weight.n / 32));
        if (tokens <= 16) {
            if (k_div384) {
                CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<1, 4, 3, true, true>, grid,
                                      dim3(384), 0, stream, a_codes, a_scales, weight.codes,
                                      weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            } else {
                CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<1, 4, 2, true, true>, grid,
                                      dim3(256), 0, stream, a_codes, a_scales, weight.codes,
                                      weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            }
        } else {
            if (k_div384) {
                CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<2, 4, 3, true, true>, grid,
                                      dim3(384), 0, stream, a_codes, a_scales, weight.codes,
                                      weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            } else {
                CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<2, 4, 2, true, true>, grid,
                                      dim3(256), 0, stream, a_codes, a_scales, weight.codes,
                                      weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            }
        }
        return;
    }

    // StoreBf16: RW=2 (192 CTAs for N=3072 -> 4.0 exact waves!) with KS=4 (K%512==0) or KS=2.
    const dim3 grid2(static_cast<unsigned int>(weight.n / 16));
    if (tokens <= 16) {
        if (k_div512) {
            CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<1, 2, 4, true, false>, grid2,
                                  dim3(256), 0, stream, a_codes, a_scales, weight.codes,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else if (k_div384) {
            CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<1, 2, 3, true, false>, grid2,
                                  dim3(192), 0, stream, a_codes, a_scales, weight.codes,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else {
            CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<1, 2, 2, true, false>, grid2,
                                  dim3(128), 0, stream, a_codes, a_scales, weight.codes,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        }
    } else {
        if (k_div384) {
            CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<2, 2, 3, true, false>, grid2,
                                  dim3(192), 0, stream, a_codes, a_scales, weight.codes,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else {
            CUDA_CHECK(pdl_launch(mxfp8_coalesced128_mma_kernel<2, 2, 2, true, false>, grid2,
                                  dim3(128), 0, stream, a_codes, a_scales, weight.codes,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        }
    }
}

bool can_dispatch_coalesced_w2_plus_up(std::int32_t tokens, const Mxfp8Weight& w_mx,
                                       const Bf16Weight& w_bf) noexcept {
    if (!device_supports_sm120()) return false;
    if (tokens < 9 || tokens > 32) return false;
    if (w_mx.codes == nullptr || w_mx.scales == nullptr || w_bf.data == nullptr) return false;
    if (w_mx.n != w_bf.n || w_mx.n <= 0 || (w_mx.n & 31) != 0) return false;
    if ((w_mx.k & 255) != 0 || (w_bf.k & 127) != 0 || w_mx.k <= 0 || w_bf.k <= 0) return false;
    return true;
}

void linear_mxfp8_plus_bf16_coalesced_mma(const std::uint8_t* a_mx_codes,
                                          const std::uint8_t* a_mx_scales, const Mxfp8Weight& w_mx,
                                          const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf,
                                          std::int32_t tokens, __nv_bfloat16* out,
                                          cudaStream_t stream) {
    if (!can_dispatch_coalesced_w2_plus_up(tokens, w_mx, w_bf)) {
        throw std::invalid_argument(
            "linear_mxfp8_plus_bf16_coalesced_mma: unsupported shape/arch");
    }
    const bool packed   = w_bf.has_lbf12() && (w_bf.k & 31) == 0;
    const bool k_div512 = (w_mx.k & 511) == 0;
    const dim3 grid(static_cast<unsigned int>(w_mx.n / 16));

    if (tokens <= 16) {
        if (packed) {
            if (k_div512) {
                CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<1, 2, 4, false, true>,
                                      grid, dim3(256), 0, stream, a_mx_codes, a_mx_scales,
                                      w_mx.codes, w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16,
                                      w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase,
                                      w_bf.k, out));
            } else {
                CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<1, 2, 2, false, true>,
                                      grid, dim3(128), 0, stream, a_mx_codes, a_mx_scales,
                                      w_mx.codes, w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16,
                                      w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase,
                                      w_bf.k, out));
            }
        } else {
            if (k_div512) {
                CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<1, 2, 4, false, false>,
                                      grid, dim3(256), 0, stream, a_mx_codes, a_mx_scales,
                                      w_mx.codes, w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16,
                                      w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase,
                                      w_bf.k, out));
            } else {
                CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<1, 2, 2, false, false>,
                                      grid, dim3(128), 0, stream, a_mx_codes, a_mx_scales,
                                      w_mx.codes, w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16,
                                      w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase,
                                      w_bf.k, out));
            }
        }
    } else {
        if (packed) {
            CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<2, 2, 2, true, true>, grid,
                                  dim3(128), 0, stream, a_mx_codes, a_mx_scales, w_mx.codes,
                                  w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16, w_bf.data,
                                  w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase, w_bf.k, out));
        } else {
            CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_coalesced_mma_kernel<2, 2, 2, true, false>, grid,
                                  dim3(128), 0, stream, a_mx_codes, a_mx_scales, w_mx.codes,
                                  w_mx.scales, tokens, w_mx.n, w_mx.k, x_bf16, w_bf.data,
                                  w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase, w_bf.k, out));
        }
    }
}

bool can_dispatch_coalesced_gate_down(std::int32_t tokens, const Bf16Weight& gate,
                                      const Bf16Weight& down_proj,
                                      bool allow_q8_small_t) noexcept {
    const std::int32_t min_tokens =
        (allow_q8_small_t && down_proj.has_q8() && device_supports_sm120()) ? 1 : 9;
    if (tokens < min_tokens || tokens > 32) return false;
    if (gate.data == nullptr || down_proj.data == nullptr) return false;
    if (gate.k != down_proj.k || gate.k <= 0 || (gate.k & 255) != 0) return false;
    if (gate.n <= 0 || down_proj.n <= 0 || (gate.n & 15) != 0 || (down_proj.n & 15) != 0) {
        return false;
    }
    return true;
}

void linear_bf16_gate_down_coalesced_mma(const __nv_bfloat16* x, std::int32_t tokens,
                                         const Bf16Weight& gate, const Bf16Weight& down_proj,
                                         float* router, __nv_bfloat16* h_lat, cudaStream_t stream,
                                         bool allow_q8_small_t) {
    if (!can_dispatch_coalesced_gate_down(tokens, gate, down_proj, allow_q8_small_t)) {
        throw std::invalid_argument("linear_bf16_gate_down_coalesced_mma: unsupported shape");
    }
    const bool g_packed = gate.has_lbf12() && (gate.k & 31) == 0;
    if (down_proj.has_q8() && device_supports_sm120() && (gate.k & 31) == 0) {
        const dim3 grid(static_cast<unsigned int>((gate.n + down_proj.n) / 16));
        if (tokens <= 16) {
            if (g_packed) {
                if ((gate.k & 511) == 0) {
                    CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<1, 2, 4, 128, true>,
                                          grid, dim3(256), 0, stream, x, tokens, gate.k, gate.n,
                                          down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                          gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                          down_proj.q8_row_scales, router, h_lat));
                } else {
                    CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<1, 2, 2, 128, true>,
                                          grid, dim3(128), 0, stream, x, tokens, gate.k, gate.n,
                                          down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                          gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                          down_proj.q8_row_scales, router, h_lat));
                }
            } else {
                if ((gate.k & 511) == 0) {
                    CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<1, 2, 4, 128, false>,
                                          grid, dim3(256), 0, stream, x, tokens, gate.k, gate.n,
                                          down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                          gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                          down_proj.q8_row_scales, router, h_lat));
                } else {
                    CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<1, 2, 2, 128, false>,
                                          grid, dim3(128), 0, stream, x, tokens, gate.k, gate.n,
                                          down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                          gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                          down_proj.q8_row_scales, router, h_lat));
                }
            }
        } else {
            if (g_packed) {
                CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<2, 2, 4, 64, true>,
                                      grid, dim3(256), 0, stream, x, tokens, gate.k, gate.n,
                                      down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                      gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                      down_proj.q8_row_scales, router, h_lat));
            } else {
                CUDA_CHECK(pdl_launch(gatedown_lbf12_q8_coalesced_mma_kernel<2, 2, 4, 64, false>,
                                      grid, dim3(256), 0, stream, x, tokens, gate.k, gate.n,
                                      down_proj.n, gate.data, gate.lbf12_sm, gate.lbf12_ec,
                                      gate.lbf12_ebase, down_proj.q8_codes, down_proj.q8_scales,
                                      down_proj.q8_row_scales, router, h_lat));
            }
        }
        return;
    }

    const bool d_packed = down_proj.has_lbf12() && (down_proj.k & 31) == 0;

    if (tokens <= 16) {
        if (g_packed && d_packed) {
            dispatch_gatedown_cfg<1, 1>(x, tokens, gate, down_proj, true, true, router, h_lat,
                                        stream);
        } else if (!g_packed && !d_packed) {
            dispatch_gatedown_cfg<1, 0>(x, tokens, gate, down_proj, false, false, router, h_lat,
                                        stream);
        } else {
            dispatch_gatedown_cfg<1, 2>(x, tokens, gate, down_proj, g_packed, d_packed, router,
                                        h_lat, stream);
        }
    } else {
        if (g_packed && d_packed) {
            dispatch_gatedown_cfg<2, 1>(x, tokens, gate, down_proj, true, true, router, h_lat,
                                        stream);
        } else if (!g_packed && !d_packed) {
            dispatch_gatedown_cfg<2, 0>(x, tokens, gate, down_proj, false, false, router, h_lat,
                                        stream);
        } else {
            dispatch_gatedown_cfg<2, 2>(x, tokens, gate, down_proj, g_packed, d_packed, router,
                                        h_lat, stream);
        }
    }
}

bool can_dispatch_coalesced_mma_nvfp4(std::int32_t tokens, const Nvfp4Weight& w,
                                      const LinearEpilogueParams& epilogue) noexcept {
    if (!device_supports_sm120()) return false;
    if (tokens < 9 || tokens > 32) return false;
    if (w.codes == nullptr || w.scales == nullptr || w.row_scales == nullptr) return false;
    if (w.n <= 0 || w.k <= 0 || (w.n & 15) != 0 || (w.k & 255) != 0) return false;
    if (w.hadamard_block != 0 && w.hadamard_block != 32 && w.hadamard_block != 64 &&
        w.hadamard_block != 128) {
        return false;
    }
    if (epilogue.head_tiles != nullptr || epilogue.out == nullptr) return false;
    if (epilogue.kind == LinearEpilogue::StoreBf16) return true;
    if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
        return epilogue.out_mx_codes == nullptr && epilogue.out_mx_scales == nullptr;
    }
    return false;
}

void linear_nvfp4_coalesced_mma(const __nv_bfloat16* x, std::int32_t tokens,
                                const Nvfp4Weight& weight, const LinearEpilogueParams& epilogue,
                                cudaStream_t stream) {
    if (!can_dispatch_coalesced_mma_nvfp4(tokens, weight, epilogue)) {
        throw std::invalid_argument("linear_nvfp4_coalesced_mma: unsupported shape/epilogue/arch");
    }
    auto* out_bf    = static_cast<__nv_bfloat16*>(epilogue.out);
    const bool relu = (epilogue.kind == LinearEpilogue::ClampedRelu2);
    auto dispatch_h = [&]<bool Relu2>() {
        switch (weight.hadamard_block) {
        case 0:
            dispatch_nvfp4_coalesced_cfg<Relu2, 0>(x, tokens, weight, epilogue.clamp_scale, out_bf,
                                                   stream);
            return;
        case 32:
            dispatch_nvfp4_coalesced_cfg<Relu2, 32>(x, tokens, weight, epilogue.clamp_scale, out_bf,
                                                    stream);
            return;
        case 64:
            dispatch_nvfp4_coalesced_cfg<Relu2, 64>(x, tokens, weight, epilogue.clamp_scale, out_bf,
                                                    stream);
            return;
        case 128:
            dispatch_nvfp4_coalesced_cfg<Relu2, 128>(x, tokens, weight, epilogue.clamp_scale,
                                                     out_bf, stream);
            return;
        default:
            throw std::invalid_argument("linear_nvfp4_coalesced_mma: invalid hadamard_block");
        }
    };
    if (relu) dispatch_h.template operator()<true>();
    else      dispatch_h.template operator()<false>();
}

}  // namespace chonkengine::kernels
