// DSA Sparse MQA paged KV cache allocation, LayerNorm(3072), and FP8/BF16 KV append kernels.
#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/dsa/dsa_load.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }
constexpr int kD = dims::kDsaHeadDim;  // 256

// Exact upward power-of-two FP32 scale for fp8_ds_mla (matching sparse_mqa_fp8_cache.py).
__device__ __forceinline__ float pow2_scale_from_amax(float amax) {
    const float raw = amax * (1.0f / 448.0f);
    const std::uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// -----------------------------------------------------------------------------
// LayerNorm(3072, eps=1e-6) with weight and bias (indexer.q_input_norm).
// 384 threads/token (12 warps x 8 elems/thread = 3072).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(384) void dsa_layernorm_3072_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int col        = tid * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(x) + t * dims::kHidden + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sum += f.x + f.y;
    }

    __shared__ float smem_m[12];
    __shared__ float smem_v[12];
    sum = warp_sum(sum);
    if (lane == 0) smem_m[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 12) ? smem_m[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) smem_m[0] = s * (1.0f / static_cast<float>(dims::kHidden));
    }
    __syncthreads();
    const float mean = smem_m[0];

    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = v[i] - mean;
        v[i]          = d;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0) smem_v[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 12) ? smem_v[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) smem_v[0] = rsqrtf(s * (1.0f / static_cast<float>(dims::kHidden)) + dims::kIndexerNormEps);
    }
    __syncthreads();
    const float inv_std = smem_v[0];

    const float4 w0 = *reinterpret_cast<const float4*>(w + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + col);
    const float4 b1 = *reinterpret_cast<const float4*>(b + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv_std * wf[i] + bf[i]);
    *reinterpret_cast<uint4*>(out + t * dims::kHidden + col) = pack_dsa_vector<uint4>(ob);
}

// -----------------------------------------------------------------------------
// Helper: write one token's K[256] and V[256] into paged DsaKvCache at (page, off).
// 128 threads = 4 warps: warp 0..1 handle K[0..127] and K[128..255],
//                        warp 2..3 handle V[0..127] and V[128..255]!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void write_kv_row(
    const DsaKvCache& cache, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
    std::int32_t phys_page, std::int32_t page_off, int tid) {
    const std::int64_t slot = static_cast<std::int64_t>(phys_page) * kDsaPageTokens + page_off;
    if (cache.format == DsaKvFormat::BF16) {
        // 128 threads x 2 BF16 = 256 elems per K and V.
        const int d = tid * 2;
        *reinterpret_cast<std::uint32_t*>(static_cast<__nv_bfloat16*>(cache.k) + slot * kD + d) =
            *reinterpret_cast<const std::uint32_t*>(k_src + d);
        *reinterpret_cast<std::uint32_t*>(static_cast<__nv_bfloat16*>(cache.v) + slot * kD + d) =
            *reinterpret_cast<const std::uint32_t*>(v_src + d);
        return;
    }

    // Fp8 (fp8_ds_mla): 4 warps = (part 0=K/1=V, group 0=[0..127]/1=[128..255]).
    // Each lane in a warp handles 4 elements (32 x 4 = 128).
    const int warp = tid >> 5;  // 0=K0, 1=K1, 2=V0, 3=V1
    const int lane = tid & 31;
    const int part = warp >> 1;
    const int grp  = warp & 1;
    const __nv_bfloat16* src = (part == 0 ? k_src : v_src) + grp * 128 + lane * 4;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[i]);
        amax    = fmaxf(amax, fabsf(vals[i]));
    }
    // Warp-wide max over 32 lanes (128 elements).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    const float sc  = pow2_scale_from_amax(amax);
    const float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
    std::uint8_t q4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
        q4[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }

    std::uint8_t* dst_codes = static_cast<std::uint8_t*>(part == 0 ? cache.k : cache.v);
    float* dst_scales       = (part == 0) ? cache.k_scale : cache.v_scale;
    *reinterpret_cast<std::uint32_t*>(dst_codes + slot * kD + grp * 128 + lane * 4) =
        pack_dsa_vector<std::uint32_t>(q4);
    if (lane == 0) {
        dst_scales[slot * 2 + grp] = sc;
    }
}

__global__ __launch_bounds__(128) void dsa_kv_append_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_dim,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table) {
    pdl_wait();
    pdl_trigger();
    const int t          = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int32_t p = pdl_coherent(positions)[t];
    if (p < 0) return;

    const std::int32_t logical_page = p / kDsaPageTokens;
    const std::int32_t page_off     = p % kDsaPageTokens;
    const std::int32_t phys_page    = block_table ? pdl_coherent(block_table)[logical_page] : logical_page;
    if (phys_page < 0) return;
    const std::int32_t qkv_ld       = q_dim + 2 * kD;
    const __nv_bfloat16* row        = pdl_coherent(qkv) + static_cast<std::int64_t>(t) * qkv_ld;
    write_kv_row(cache, row + q_dim, row + q_dim + kD, phys_page, page_off, tid);
}

__global__ __launch_bounds__(128) void dsa_kv_append_batched_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_dim,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq) {
    pdl_wait();
    pdl_trigger();
    const int t          = static_cast<int>(blockIdx.x);
    const int b          = t / T_per_seq;
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int32_t p = pdl_coherent(positions)[t];
    if (p < 0) return;

    const std::int32_t logical_page = p / kDsaPageTokens;
    const std::int32_t page_off     = p % kDsaPageTokens;
    const std::int32_t phys_page    =
        pdl_coherent(block_tables)[static_cast<std::int64_t>(b) * max_pages_per_seq + logical_page];
    if (phys_page < 0) return;
    const std::int32_t qkv_ld = q_dim + 2 * kD;
    const __nv_bfloat16* row  = pdl_coherent(qkv) + static_cast<std::int64_t>(t) * qkv_ld;
    write_kv_row(cache, row + q_dim, row + q_dim + kD, phys_page, page_off, tid);
}

__global__ __launch_bounds__(128) void dsa_kv_append_packed_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_dim,
    const std::int32_t* __restrict__ positions, DsaPackedSeqTable table) {
    const int seq = static_cast<int>(blockIdx.y);
    const int i   = static_cast<int>(blockIdx.x);
    if (seq >= table.num_seqs || i >= table.seqs[seq].length) return;
    const DsaPackedSeqDesc d = table.seqs[seq];
    const int t              = d.offset + i;
    const std::int32_t p     = positions[t];
    if (p < 0) return;

    const std::int32_t logical_page = p / kDsaPageTokens;
    const std::int32_t page_off     = p % kDsaPageTokens;
    const std::int32_t phys_page    = d.block_table ? d.block_table[logical_page] : logical_page;
    if (phys_page < 0) return;
    const std::int32_t qkv_ld       = q_dim + 2 * kD;
    const __nv_bfloat16* row        = qkv + static_cast<std::int64_t>(t) * qkv_ld;
    write_kv_row(cache, row + q_dim, row + q_dim + kD, phys_page, page_off,
                 static_cast<int>(threadIdx.x));
}

}  // namespace

std::size_t dsa_kv_bytes_per_token(DsaKvFormat format) {
    return (format == DsaKvFormat::Fp8) ? 528u : 1024u;
}

std::size_t dsa_kv_layer_bytes(DsaKvFormat format, std::int32_t num_pages) {
    const std::size_t toks = static_cast<std::size_t>(num_pages) * kDsaPageTokens;
    if (format == DsaKvFormat::BF16) {
        return align256(toks * kD * sizeof(__nv_bfloat16)) * 2u;
    }
    return align256(toks * kD) * 2u + align256(toks * 2u * sizeof(float)) * 2u;
}

DsaKvCache dsa_kv_cache_bind(DsaKvFormat format, void* base, std::size_t bytes,
                             std::int32_t num_pages) {
    if (bytes < dsa_kv_layer_bytes(format, num_pages)) {
        throw std::invalid_argument("dsa_kv_cache_bind: backing too small");
    }
    const std::size_t toks = static_cast<std::size_t>(num_pages) * kDsaPageTokens;
    auto* p                = static_cast<std::uint8_t*>(base);
    DsaKvCache c;
    c.format          = format;
    c.num_pages       = num_pages;
    c.capacity_tokens = num_pages * kDsaPageTokens;
    if (format == DsaKvFormat::BF16) {
        c.k = p;
        p += align256(toks * kD * sizeof(__nv_bfloat16));
        c.v = p;
    } else {
        c.k = p;
        p += align256(toks * kD);
        c.v = p;
        p += align256(toks * kD);
        c.k_scale = reinterpret_cast<float*>(p);
        p += align256(toks * 2u * sizeof(float));
        c.v_scale = reinterpret_cast<float*>(p);
    }
    return c;
}

std::size_t dsa_indexer_cache_bytes(std::int32_t num_pages) {
    const std::size_t toks = static_cast<std::size_t>(num_pages) * kDsaPageTokens;
    return align256(toks * dims::kIndexerHeadDim) + align256(toks * sizeof(float));
}

DsaIndexerCache dsa_indexer_cache_bind(void* base, std::size_t bytes, std::int32_t num_pages) {
    if (bytes < dsa_indexer_cache_bytes(num_pages)) {
        throw std::invalid_argument("dsa_indexer_cache_bind: backing too small");
    }
    const std::size_t toks = static_cast<std::size_t>(num_pages) * kDsaPageTokens;
    auto* p                = static_cast<std::uint8_t*>(base);
    DsaIndexerCache c;
    c.num_pages = num_pages;
    c.k_fp8     = p;
    p += align256(toks * dims::kIndexerHeadDim);
    c.k_scale = reinterpret_cast<float*>(p);
    return c;
}

void dsa_layernorm_3072(const __nv_bfloat16* x, const float* weight, const float* bias,
                        std::int32_t T, __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(dsa_layernorm_3072_kernel, dim3(static_cast<unsigned int>(T)), dim3(384),
                          0, stream, x, weight, bias, out));
}

void dsa_kv_append(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                   const std::int32_t* positions, std::int32_t T, cudaStream_t stream,
                   const std::int32_t* block_table) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(dsa_kv_append_kernel, dim3(static_cast<unsigned int>(T)), dim3(128), 0,
                          stream, cache, qkv, q_dim, positions, block_table));
}

void dsa_kv_append_batched(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                           const std::int32_t* positions, const std::int32_t* block_tables,
                           std::int32_t max_pages_per_seq, std::int32_t B, std::int32_t T_per_seq,
                           cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    CUDA_CHECK(pdl_launch(dsa_kv_append_batched_kernel,
                          dim3(static_cast<unsigned int>(B * T_per_seq)), dim3(128), 0, stream,
                          cache, qkv, q_dim, positions, block_tables, max_pages_per_seq,
                          T_per_seq));
}

void dsa_kv_append_packed(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                          const std::int32_t* positions, const DsaPackedSeqTable& table,
                          cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    std::int32_t max_len = 0;
    for (int i = 0; i < table.num_seqs; ++i) max_len = std::max(max_len, table.seqs[i].length);
    if (max_len <= 0) return;
    const dim3 grid(static_cast<unsigned int>(max_len), static_cast<unsigned int>(table.num_seqs));
    dsa_kv_append_packed_kernel<<<grid, 128, 0, stream>>>(cache, qkv, q_dim, positions, table);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
