#include "kernels_glimmer.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <stdexcept>

namespace glimmer {

namespace {

typedef float fp32x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ __bf16 f32_to_raw_bf16(float f) {
    uint16_t b = f32_to_bf16(f);
    return __builtin_bit_cast(__bf16, b);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__builtin_bit_cast(__half, h));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    return __builtin_bit_cast(uint16_t, h);
}

__device__ __forceinline__ double block_reduce_sum_f64(double v, double* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < nw) ? smem[lane] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1. Three Distinct FP32 RMSNorm Kernels (Vectorized uint4 + Register-Cached X)
//    Uses FP64 mean-square accumulation for order-invariant PyTorch-exact RMSNorm!
// ============================================================================
__device__ __forceinline__ uint4 pack_8_bf16(const float v[8]) {
    uint4 out;
    out.x = static_cast<uint32_t>(f32_to_bf16(v[0])) | (static_cast<uint32_t>(f32_to_bf16(v[1])) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16(v[2])) | (static_cast<uint32_t>(f32_to_bf16(v[3])) << 16);
    out.z = static_cast<uint32_t>(f32_to_bf16(v[4])) | (static_cast<uint32_t>(f32_to_bf16(v[5])) << 16);
    out.w = static_cast<uint32_t>(f32_to_bf16(v[6])) | (static_cast<uint32_t>(f32_to_bf16(v[7])) << 16);
    return out;
}

__device__ __forceinline__ void unpack_8_bf16(uint4 u, float out[8]) {
    out[0] = bf16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    out[1] = bf16_to_f32(static_cast<uint16_t>(u.x >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    out[3] = bf16_to_f32(static_cast<uint16_t>(u.y >> 16));
    out[4] = bf16_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    out[5] = bf16_to_f32(static_cast<uint16_t>(u.z >> 16));
    out[6] = bf16_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    out[7] = bf16_to_f32(static_cast<uint16_t>(u.w >> 16));
}

__global__ __launch_bounds__(512)
void rmsnorm_weightless_pow_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int D, float eps) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ double smem[32];

    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* yr = out + static_cast<size_t>(m) * D;

    if ((D & 7) == 0 && D <= 8192) {
        int D8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        uint4* y4 = reinterpret_cast<uint4*>(yr);
        float vx0[8], vx1[8];
        double sum_sq = 0.0;
        if (tid < D8) {
            unpack_8_bf16(x4[tid], vx0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx0[k]) * static_cast<double>(vx0[k]);
        }
        if (tid + nt < D8) {
            unpack_8_bf16(x4[tid + nt], vx1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx1[k]) * static_cast<double>(vx1[k]);
        }
        float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
        float inv = powf(ms, -0.5f);
        if (tid < D8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) vx0[k] *= inv;
            y4[tid] = pack_8_bf16(vx0);
        }
        if (tid + nt < D8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) vx1[k] *= inv;
            y4[tid + nt] = pack_8_bf16(vx1);
        }
        return;
    }

    double sum_sq = 0.0;
    for (int i = tid; i < D; i += nt) {
        double v = static_cast<double>(bf16_to_f32(xr[i]));
        sum_sq += v * v;
    }
    float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
    float inv = powf(ms, -0.5f);
    for (int i = tid; i < D; i += nt) {
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv);
    }
}

__global__ __launch_bounds__(512)
void rmsnorm_centered_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int D, float eps) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ double smem[32];

    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* yr = out + static_cast<size_t>(m) * D;

    if ((D & 7) == 0 && D <= 8192) {
        int D8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* y4 = reinterpret_cast<uint4*>(yr);
        float vx0[8], vx1[8];
        double sum_sq = 0.0;
        if (tid < D8) {
            unpack_8_bf16(x4[tid], vx0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx0[k]) * static_cast<double>(vx0[k]);
        }
        if (tid + nt < D8) {
            unpack_8_bf16(x4[tid + nt], vx1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx1[k]) * static_cast<double>(vx1[k]);
        }
        float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
        float inv = rsqrtf(ms);
        if (tid < D8) {
            float vw[8];
            unpack_8_bf16(w4[tid], vw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) vx0[k] = (vx0[k] * inv) * (1.0f + vw[k]);
            y4[tid] = pack_8_bf16(vx0);
        }
        if (tid + nt < D8) {
            float vw[8];
            unpack_8_bf16(w4[tid + nt], vw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) vx1[k] = (vx1[k] * inv) * (1.0f + vw[k]);
            y4[tid + nt] = pack_8_bf16(vx1);
        }
        return;
    }

    double sum_sq = 0.0;
    for (int i = tid; i < D; i += nt) {
        double v = static_cast<double>(bf16_to_f32(xr[i]));
        sum_sq += v * v;
    }
    float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
    float inv = rsqrtf(ms);
    for (int i = tid; i < D; i += nt) {
        float val = (bf16_to_f32(xr[i]) * inv) * (1.0f + bf16_to_f32(w[i]));
        yr[i] = f32_to_bf16(val);
    }
}

__global__ __launch_bounds__(512)
void rmsnorm_centered_residual_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ residual, int D, float eps) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ double smem[32];

    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* rr = residual + static_cast<size_t>(m) * D;

    if ((D & 7) == 0 && D <= 8192) {
        int D8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* r4 = reinterpret_cast<uint4*>(rr);
        float vx0[8], vx1[8];
        double sum_sq = 0.0;
        if (tid < D8) {
            unpack_8_bf16(x4[tid], vx0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx0[k]) * static_cast<double>(vx0[k]);
        }
        if (tid + nt < D8) {
            unpack_8_bf16(x4[tid + nt], vx1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx1[k]) * static_cast<double>(vx1[k]);
        }
        float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
        float inv = rsqrtf(ms);
        if (tid < D8) {
            float vw[8], vr[8];
            unpack_8_bf16(w4[tid], vw);
            unpack_8_bf16(r4[tid], vr);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float normed = (vx0[k] * inv) * (1.0f + vw[k]);
                vr[k] += bf16_to_f32(f32_to_bf16(normed));
            }
            r4[tid] = pack_8_bf16(vr);
        }
        if (tid + nt < D8) {
            float vw[8], vr[8];
            unpack_8_bf16(w4[tid + nt], vw);
            unpack_8_bf16(r4[tid + nt], vr);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float normed = (vx1[k] * inv) * (1.0f + vw[k]);
                vr[k] += bf16_to_f32(f32_to_bf16(normed));
            }
            r4[tid + nt] = pack_8_bf16(vr);
        }
        return;
    }

    double sum_sq = 0.0;
    for (int i = tid; i < D; i += nt) {
        double v = static_cast<double>(bf16_to_f32(xr[i]));
        sum_sq += v * v;
    }
    float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
    float inv = rsqrtf(ms);
    for (int i = tid; i < D; i += nt) {
        float normed = (bf16_to_f32(xr[i]) * inv) * (1.0f + bf16_to_f32(w[i]));
        float normed_bf16 = bf16_to_f32(f32_to_bf16(normed));
        rr[i] = f32_to_bf16(bf16_to_f32(rr[i]) + normed_bf16);
    }
}

__global__ __launch_bounds__(512)
void rmsnorm_uncentered_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int D, float eps, bool use_pow) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ double smem[32];

    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* yr = out + static_cast<size_t>(m) * D;

    if ((D & 7) == 0 && D <= 8192) {
        int D8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* y4 = reinterpret_cast<uint4*>(yr);
        float vx0[8], vx1[8];
        double sum_sq = 0.0;
        if (tid < D8) {
            unpack_8_bf16(x4[tid], vx0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx0[k]) * static_cast<double>(vx0[k]);
        }
        if (tid + nt < D8) {
            unpack_8_bf16(x4[tid + nt], vx1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += static_cast<double>(vx1[k]) * static_cast<double>(vx1[k]);
        }
        float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
        float inv = use_pow ? powf(ms, -0.5f) : rsqrtf(ms);
        if (tid < D8) {
            float vw[8];
            unpack_8_bf16(w4[tid], vw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xv = vx0[k] * inv;
                if (!use_pow) xv = bf16_to_f32(f32_to_bf16(xv));
                vx0[k] = xv * vw[k];
            }
            y4[tid] = pack_8_bf16(vx0);
        }
        if (tid + nt < D8) {
            float vw[8];
            unpack_8_bf16(w4[tid + nt], vw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xv = vx1[k] * inv;
                if (!use_pow) xv = bf16_to_f32(f32_to_bf16(xv));
                vx1[k] = xv * vw[k];
            }
            y4[tid + nt] = pack_8_bf16(vx1);
        }
        return;
    }

    double sum_sq = 0.0;
    for (int i = tid; i < D; i += nt) {
        double v = static_cast<double>(bf16_to_f32(xr[i]));
        sum_sq += v * v;
    }
    float ms = static_cast<float>(block_reduce_sum_f64(sum_sq, smem) / static_cast<double>(D)) + eps;
    float inv = use_pow ? powf(ms, -0.5f) : rsqrtf(ms);
    for (int i = tid; i < D; i += nt) {
        float xv = bf16_to_f32(xr[i]) * inv;
        if (!use_pow) {
            xv = bf16_to_f32(f32_to_bf16(xv));
        }
        yr[i] = f32_to_bf16(xv * bf16_to_f32(w[i]));
    }
}

// ============================================================================
// 2. Fused QK Weightless-Pow RMSNorm + Q*3.87 + NeoX Half-Split RoPE + KV Write
//    Grid: (M, 34): blockIdx.y < 32 -> Q head; 32..33 -> K/V head 0..1
//    Block: 32 threads (1 Wave32: each lane handles 4 dims of head_dim=128)
// ============================================================================
__global__ void qk_norm_rope_kv_write_kernel(
    uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    KvLayerView kv,
    int start_pos_arg,
    const int32_t* __restrict__ d_start_pos,
    bool apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y; // 0..31: Q heads; 32..33: KV heads 0..1
    int lane = threadIdx.x & 31;
    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_arg;
    int pos = start_pos + m;

    // NeoX half-split: pair (d, d + 64) for d in [0..63] -> 2 pairs per lane!
    int d0 = lane;       // 0..31
    int d1 = lane + 32;  // 32..63

    auto load_rope = [&](int d_idx, float& c, float& s) {
        // inv_freq[d] = 1.0 / (theta ** (2*d / 128))
        float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d_idx) * (1.0f / 128.0f));
        float freq = static_cast<float>(pos) * inv_freq;
        sincosf(freq, &s, &c);
        c = bf16_to_f32(f32_to_bf16(c));
        s = bf16_to_f32(f32_to_bf16(s));
    };

    if (h < 32) {
        uint16_t* qh = q + (static_cast<size_t>(m) * 32 + h) * 128;
        float x0 = bf16_to_f32(qh[d0]);
        float x1 = bf16_to_f32(qh[d1]);
        float x2 = bf16_to_f32(qh[d0 + 64]);
        float x3 = bf16_to_f32(qh[d1 + 64]);
        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        float inv = powf(sq * (1.0f / 128.0f) + eps, -0.5f);

        // qk_norm -> bf16 -> * qk_scale_factor (3.87f) -> bf16
        x0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(x0 * inv)) * qk_scale_factor));
        x1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(x1 * inv)) * qk_scale_factor));
        x2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(x2 * inv)) * qk_scale_factor));
        x3 = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(x3 * inv)) * qk_scale_factor));

        if (apply_rope) {
            float c0, s0, c1, s1;
            load_rope(d0, c0, s0);
            load_rope(d1, c1, s1);
            float r0 = x0 * c0 - x2 * s0;
            float r2 = x2 * c0 + x0 * s0;
            float r1 = x1 * c1 - x3 * s1;
            float r3 = x3 * c1 + x1 * s1;
            x0 = r0; x1 = r1; x2 = r2; x3 = r3;
        }
        qh[d0] = f32_to_bf16(x0);
        qh[d1] = f32_to_bf16(x1);
        qh[d0 + 64] = f32_to_bf16(x2);
        qh[d1 + 64] = f32_to_bf16(x3);
        return;
    }

    // KV head (h = 32 -> kh = 0, h = 33 -> kh = 1)
    int kh = h - 32;
    const uint16_t* kh_in = k_in + (static_cast<size_t>(m) * 2 + kh) * 128;
    const uint16_t* vh_in = v_in + (static_cast<size_t>(m) * 2 + kh) * 128;

    float k0 = bf16_to_f32(kh_in[d0]);
    float k1 = bf16_to_f32(kh_in[d1]);
    float k2 = bf16_to_f32(kh_in[d0 + 64]);
    float k3 = bf16_to_f32(kh_in[d1 + 64]);
    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    float inv = powf(sq * (1.0f / 128.0f) + eps, -0.5f);

    // K gets qk_norm ONLY (NO 3.87 scale!)
    k0 = bf16_to_f32(f32_to_bf16(k0 * inv));
    k1 = bf16_to_f32(f32_to_bf16(k1 * inv));
    k2 = bf16_to_f32(f32_to_bf16(k2 * inv));
    k3 = bf16_to_f32(f32_to_bf16(k3 * inv));

    if (apply_rope) {
        float c0, s0, c1, s1;
        load_rope(d0, c0, s0);
        load_rope(d1, c1, s1);
        float r0 = k0 * c0 - k2 * s0;
        float r2 = k2 * c0 + k0 * s0;
        float r1 = k1 * c1 - k3 * s1;
        float r3 = k3 * c1 + k1 * s1;
        k0 = r0; k1 = r1; k2 = r2; k3 = r3;
    }

    // Store K and V into KV pool
    if (kv.is_local) {
        int slot = pos % kv.ring_size;
        uint16_t* dst_k = kv.k_local + (static_cast<size_t>(slot) * 2 + kh) * 128;
        uint16_t* dst_v = kv.v_local + (static_cast<size_t>(slot) * 2 + kh) * 128;
        dst_k[d0] = f32_to_bf16(k0);
        dst_k[d1] = f32_to_bf16(k1);
        dst_k[d0 + 64] = f32_to_bf16(k2);
        dst_k[d1 + 64] = f32_to_bf16(k3);
        dst_v[d0] = vh_in[d0];
        dst_v[d1] = vh_in[d1];
        dst_v[d0 + 64] = vh_in[d0 + 64];
        dst_v[d1 + 64] = vh_in[d1 + 64];
        return;
    }

    // Global NoPE layer
    if (pos >= kv.max_ctx) return;

    if (kv.global_mode == KvMode::BF16) {
        uint16_t* dst_k = reinterpret_cast<uint16_t*>(kv.k_vram) + (static_cast<size_t>(pos) * 2 + kh) * 128;
        uint16_t* dst_v = reinterpret_cast<uint16_t*>(kv.v_vram) + (static_cast<size_t>(pos) * 2 + kh) * 128;
        dst_k[d0] = f32_to_bf16(k0);
        dst_k[d1] = f32_to_bf16(k1);
        dst_k[d0 + 64] = f32_to_bf16(k2);
        dst_k[d1 + 64] = f32_to_bf16(k3);
        dst_v[d0] = vh_in[d0];
        dst_v[d1] = vh_in[d1];
        dst_v[d0 + 64] = vh_in[d0 + 64];
        dst_v[d1 + 64] = vh_in[d1 + 64];
        return;
    }

    // Note: each of the 4 groups of 32 dims is neatly held across lanes 0..31!
    // Group 0: d0 = lane (0..31) -> k0, v0
    // Group 1: d1 = lane + 32 (32..63) -> k1, v1
    // Group 2: d0 + 64 (64..95) -> k2, v2
    // Group 3: d1 + 64 (96..127) -> k3, v3
    float v0 = bf16_to_f32(vh_in[d0]);
    float v1 = bf16_to_f32(vh_in[d1]);
    float v2 = bf16_to_f32(vh_in[d0 + 64]);
    float v3 = bf16_to_f32(vh_in[d1 + 64]);

    auto wave_max = [](float x) {
        float a = fabsf(x);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor(a, off, 32));
        return fmaxf(a, 1e-8f);
    };

    if (kv.global_mode == KvMode::Q8) {
        int8_t* dk = reinterpret_cast<int8_t*>(kv.k_vram) + (static_cast<size_t>(pos) * 2 + kh) * 128;
        int8_t* dv = reinterpret_cast<int8_t*>(kv.v_vram) + (static_cast<size_t>(pos) * 2 + kh) * 128;
        uint16_t* sk = kv.k_scale_vram + (static_cast<size_t>(pos) * 2 + kh) * 4;
        uint16_t* sv = kv.v_scale_vram + (static_cast<size_t>(pos) * 2 + kh) * 4;

        float km[4] = {wave_max(k0), wave_max(k1), wave_max(k2), wave_max(k3)};
        float vm[4] = {wave_max(v0), wave_max(v1), wave_max(v2), wave_max(v3)};
        float kv_arr[4] = {k0, k1, k2, k3};
        float vv_arr[4] = {v0, v1, v2, v3};

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sc_k = km[g] * (1.0f / 127.0f);
            float sc_v = vm[g] * (1.0f / 127.0f);
            if (lane == 0) {
                sk[g] = f32_to_f16(sc_k);
                sv[g] = f32_to_f16(sc_v);
            }
            float ik = 127.0f / km[g];
            float iv = 127.0f / vm[g];
            int qk = max(-127, min(127, static_cast<int>(nearbyintf(kv_arr[g] * ik))));
            int qv = max(-127, min(127, static_cast<int>(nearbyintf(vv_arr[g] * iv))));
            dk[g * 32 + lane] = static_cast<int8_t>(qk);
            dv[g * 32 + lane] = static_cast<int8_t>(qv);
        }
        return;
    }

    // Q4 or Q4_TIERED: symmetric INT4 in [-7, +7] stored as u4 = q + 8 in [1, 15],
    // packed 2 consecutive dims per byte: lo nibble = dim 2*i, hi nibble = dim 2*i+1!
    bool in_vram = (pos < kv.vram_cap);
    size_t idx_tok = static_cast<size_t>(in_vram ? pos : (pos - kv.vram_cap));
    uint8_t* dk = reinterpret_cast<uint8_t*>(in_vram ? kv.k_vram : kv.k_host) + (idx_tok * 2 + kh) * 64;
    uint8_t* dv = reinterpret_cast<uint8_t*>(in_vram ? kv.v_vram : kv.v_host) + (idx_tok * 2 + kh) * 64;
    uint16_t* sk = (in_vram ? kv.k_scale_vram : kv.k_scale_host) + (idx_tok * 2 + kh) * 4;
    uint16_t* sv = (in_vram ? kv.v_scale_vram : kv.v_scale_host) + (idx_tok * 2 + kh) * 4;

    float km[4] = {wave_max(k0), wave_max(k1), wave_max(k2), wave_max(k3)};
    float vm[4] = {wave_max(v0), wave_max(v1), wave_max(v2), wave_max(v3)};
    float kv_arr[4] = {k0, k1, k2, k3};
    float vv_arr[4] = {v0, v1, v2, v3};

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (lane == 0) {
            sk[g] = f32_to_f16(km[g] * (1.0f / 7.0f));
            sv[g] = f32_to_f16(vm[g] * (1.0f / 7.0f));
        }
        int qk = max(-7, min(7, static_cast<int>(nearbyintf(kv_arr[g] * (7.0f / km[g]))))) + 8;
        int qv = max(-7, min(7, static_cast<int>(nearbyintf(vv_arr[g] * (7.0f / vm[g]))))) + 8;
        int qk_hi = __shfl_xor(qk, 1, 32);
        int qv_hi = __shfl_xor(qv, 1, 32);
        if ((lane & 1) == 0) {
            dk[g * 16 + (lane >> 1)] = static_cast<uint8_t>((qk & 0xF) | ((qk_hi & 0xF) << 4));
            dv[g * 16 + (lane >> 1)] = static_cast<uint8_t>((qv & 0xF) | ((qv_hi & 0xF) << 4));
        }
    }
}

// ============================================================================
// 3. GQA-16 Tensor-Core BF16 WMMA Split-K FlashDecoding (Phase 6)
//    - Templated by KvFmt (eliminates runtime branches inside inner KV loop)
//    - Shuffle-free coalesced Q4/Q8 raw prefetch + vectorized ds_write_b64
//    - Bit-exact in-register Wave32 16x16 BF16 P transpose (no smem_p!)
//    - Ping-pong double-buffered smem_k/smem_v (1 __syncthreads() per tile!)
//    - Path A (M <= 16): Br=16 (16 waves, 512 threads), single-pass M=16 verify
//    - Path B (M > 16):  Br=64 (32 waves, 1024 threads, Q_PER_WAVE=2) prefill
// ============================================================================
enum KvFmt : int {
    kLocalBf16 = 0,
    kGlobalBf16 = 1,
    kGlobalQ8 = 2,
    kGlobalQ4 = 3,
    kGlobalQ4Tiered = 4,
};

template <int FMT>
struct PrefetchHalfRaw;

template <> struct PrefetchHalfRaw<kLocalBf16>      { uint64_t raw; bool valid; };
template <> struct PrefetchHalfRaw<kGlobalBf16>     { uint64_t raw; bool valid; };
template <> struct PrefetchHalfRaw<kGlobalQ8>       { uint32_t raw; uint64_t sc; bool valid; };
template <> struct PrefetchHalfRaw<kGlobalQ4>       { uint16_t raw; uint64_t sc; bool valid; };
template <> struct PrefetchHalfRaw<kGlobalQ4Tiered> { uint16_t raw; uint64_t sc; bool valid; };

template <int FMT>
__device__ __forceinline__ void prefetch_half_raw(
    const KvLayerView& kv, int pos, int blk_kv_end, int kh, int lane, bool is_v,
    PrefetchHalfRaw<FMT>& ph) {
    ph.valid = (pos < blk_kv_end);
    if (!ph.valid) return;

    if constexpr (FMT == kLocalBf16) {
        int slot = pos % kv.ring_size;
        const uint16_t* base = is_v ? kv.v_local : kv.k_local;
        ph.raw = reinterpret_cast<const uint64_t*>(
            base + (static_cast<size_t>(slot) * 2 + kh) * 128)[lane];
    } else if constexpr (FMT == kGlobalBf16) {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(is_v ? kv.v_vram : kv.k_vram);
        ph.raw = reinterpret_cast<const uint64_t*>(
            base + (static_cast<size_t>(pos) * 2 + kh) * 128)[lane];
    } else if constexpr (FMT == kGlobalQ8) {
        const int8_t* base = reinterpret_cast<const int8_t*>(is_v ? kv.v_vram : kv.k_vram);
        const uint16_t* sbase = is_v ? kv.v_scale_vram : kv.k_scale_vram;
        size_t head_idx = static_cast<size_t>(pos) * 2 + kh;
        ph.raw = reinterpret_cast<const uint32_t*>(base + head_idx * 128)[lane];
        ph.sc = *reinterpret_cast<const uint64_t*>(sbase + head_idx * 4);
    } else if constexpr (FMT == kGlobalQ4) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(is_v ? kv.v_vram : kv.k_vram);
        const uint16_t* sbase = is_v ? kv.v_scale_vram : kv.k_scale_vram;
        size_t head_idx = static_cast<size_t>(pos) * 2 + kh;
        ph.raw = reinterpret_cast<const uint16_t*>(base + head_idx * 64)[lane];
        ph.sc = *reinterpret_cast<const uint64_t*>(sbase + head_idx * 4);
    } else {
        bool in_vram = (pos < kv.vram_cap);
        size_t idx_tok = static_cast<size_t>(in_vram ? pos : (pos - kv.vram_cap));
        const uint8_t* base = reinterpret_cast<const uint8_t*>(
            is_v ? (in_vram ? kv.v_vram : kv.v_host) : (in_vram ? kv.k_vram : kv.k_host));
        const uint16_t* sbase = is_v
            ? (in_vram ? kv.v_scale_vram : kv.v_scale_host)
            : (in_vram ? kv.k_scale_vram : kv.k_scale_host);
        size_t head_idx = idx_tok * 2 + kh;
        ph.raw = reinterpret_cast<const uint16_t*>(base + head_idx * 64)[lane];
        ph.sc = *reinterpret_cast<const uint64_t*>(sbase + head_idx * 4);
    }
}

// Zero-LDS RDNA 4 VALU shuffle helpers (no ds_bpermute_b32!)
__device__ __forceinline__ float dpp_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float pl_xor4_f32(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float pl_xor8_f32(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
}
__device__ __forceinline__ uint32_t dpp_xor1_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ uint32_t dpp_xor2_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ uint32_t pl_xor4_u32(uint32_t v) {
    int iv = static_cast<int>(v);
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ uint32_t pl_swap_b3_b4_u32(uint32_t v, int lane) {
    int iv = static_cast<int>(v);
    int sw = __builtin_amdgcn_permlanex16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false);
    bool swap = (((lane >> 3) ^ (lane >> 4)) & 1) != 0;
    return swap ? static_cast<uint32_t>(sw) : v;
}

template <int FMT>
__device__ __forceinline__ void dequant_half_bf16(
    const PrefetchHalfRaw<FMT>& ph, int lane, uint16_t& b0, uint16_t& b1, uint16_t& b2, uint16_t& b3) {
    if (!ph.valid) {
        b0 = b1 = b2 = b3 = 0u;
        return;
    }
    if constexpr (FMT == kLocalBf16 || FMT == kGlobalBf16) {
        b0 = static_cast<uint16_t>(ph.raw & 0xFFFFu);
        b1 = static_cast<uint16_t>((ph.raw >> 16) & 0xFFFFu);
        b2 = static_cast<uint16_t>((ph.raw >> 32) & 0xFFFFu);
        b3 = static_cast<uint16_t>((ph.raw >> 48) & 0xFFFFu);
    } else if constexpr (FMT == kGlobalQ8) {
        int g = lane >> 3;
        float fs = f16_to_f32(static_cast<uint16_t>((ph.sc >> (g * 16)) & 0xFFFFu));
        uint32_t pk = ph.raw;
        b0 = f32_to_bf16(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * fs);
        b1 = f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * fs);
        b2 = f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * fs);
        b3 = f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * fs);
    } else {
        int g = lane >> 3;
        float fs = f16_to_f32(static_cast<uint16_t>((ph.sc >> (g * 16)) & 0xFFFFu));
        uint16_t pk = ph.raw;
        b0 = f32_to_bf16(static_cast<float>(static_cast<int>(pk & 0xFu) - 8) * fs);
        b1 = f32_to_bf16(static_cast<float>(static_cast<int>((pk >> 4) & 0xFu) - 8) * fs);
        b2 = f32_to_bf16(static_cast<float>(static_cast<int>((pk >> 8) & 0xFu) - 8) * fs);
        b3 = f32_to_bf16(static_cast<float>(static_cast<int>((pk >> 12) & 0xFu) - 8) * fs);
    }
}

template <int FMT>
__device__ __forceinline__ void store_k_lds(
    const PrefetchHalfRaw<FMT>& ph, int lane, __bf16* dst) {
    uint64_t val64 = 0ULL;
    if (ph.valid) {
        if constexpr (FMT == kLocalBf16 || FMT == kGlobalBf16) {
            val64 = ph.raw;
        } else {
            uint16_t b0, b1, b2, b3;
            dequant_half_bf16<FMT>(ph, lane, b0, b1, b2, b3);
            val64 = static_cast<uint64_t>(b0) |
                    (static_cast<uint64_t>(b1) << 16) |
                    (static_cast<uint64_t>(b2) << 32) |
                    (static_cast<uint64_t>(b3) << 48);
        }
    }
    *reinterpret_cast<uint64_t*>(dst + lane * 4) = val64;
}

template <int FMT>
__device__ __forceinline__ void store_v_transposed_lds(
    const PrefetchHalfRaw<FMT>& ph, int lane, int t, __bf16 dst_v_t[128][24]) {
    uint16_t b0, b1, b2, b3;
    dequant_half_bf16<FMT>(ph, lane, b0, b1, b2, b3);
    int d0 = lane * 4;
    dst_v_t[d0 + 0][t] = __builtin_bit_cast(__bf16, b0);
    dst_v_t[d0 + 1][t] = __builtin_bit_cast(__bf16, b1);
    dst_v_t[d0 + 2][t] = __builtin_bit_cast(__bf16, b2);
    dst_v_t[d0 + 3][t] = __builtin_bit_cast(__bf16, b3);
}

__device__ __forceinline__ bf16x8 transpose_p16x16_wave32(uint32_t u[4], int lane) {
    // Input: u[k] packs (P[half*8 + 2*k, idx] | (P[half*8 + 2*k + 1, idx] << 16)), lane = half*16 + idx
    // Output: p_frag[i] = P[idx][half*8 + i]
    // Zero ds_bpermute_b32: pure VALU DPP + permlane16 + permlanex16!
    bool bit0 = (lane & 1) != 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t p = dpp_xor1_u32(u[k]);
        u[k] = bit0 ? ((p >> 16) | (u[k] & 0xFFFF0000u))
                    : ((u[k] & 0xFFFFu) | ((p & 0xFFFFu) << 16));
    }

    bool bit1 = (lane & 2) != 0;
    #pragma unroll
    for (int r2 = 0; r2 < 2; ++r2) {
        uint32_t a = u[2 * r2];
        uint32_t b = u[2 * r2 + 1];
        uint32_t recv = dpp_xor2_u32(bit1 ? a : b);
        u[2 * r2]     = bit1 ? recv : a;
        u[2 * r2 + 1] = bit1 ? b : recv;
    }

    bool bit2 = (lane & 4) != 0;
    #pragma unroll
    for (int c1 = 0; c1 < 2; ++c1) {
        uint32_t a = u[c1];
        uint32_t b = u[2 + c1];
        uint32_t recv = pl_xor4_u32(bit2 ? a : b);
        u[c1]     = bit2 ? recv : a;
        u[2 + c1] = bit2 ? b : recv;
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        u[k] = pl_swap_b3_b4_u32(u[k], lane);
    }

    bf16x8 p_frag;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        p_frag[2 * k]     = __builtin_bit_cast(__bf16, static_cast<uint16_t>(u[k] & 0xFFFFu));
        p_frag[2 * k + 1] = __builtin_bit_cast(__bf16, static_cast<uint16_t>(u[k] >> 16));
    }
    return p_frag;
}

__device__ __forceinline__ bool advance_split_tile(
    int& p0, int& gblk, int& b1,
    int gblk_start, int gblk_end, int split_id, int blocks_per_split, int period) {
    ++gblk;
    if (gblk < b1) return true;
    for (;;) {
        p0 += period;
        if (p0 >= gblk_end) return false;
        int nb0 = max(gblk_start, p0 + split_id * blocks_per_split);
        int nb1 = min(gblk_end,   p0 + (split_id + 1) * blocks_per_split);
        if (nb0 < nb1) {
            gblk = nb0;
            b1 = nb1;
            return true;
        }
    }
}

// Unified Register-Resident GQA-16 WMMA FlashDecoding Kernel (NUM_WAVES = 16 or 32)
//   - Q, acc_o, m_run, l_run ALL resident in VGPRs (0 Q reloads, 0 smem_ml!)
//   - Zero ds_bpermute_b32 (pure VALU DPP + permlane16 + permlanex16)
//   - Transposed smem_v_t[2][128][24] (vectorized ds_load_b128 for PV WMMA!)
//   - Ping-pong double-buffered LDS (1 __syncthreads() per tile!)
//   - NUM_WAVES == 16 (Br=16): Local SWA & M <= 16 (each wave loads K+V for t=wave)
//   - NUM_WAVES == 32 (Br=32): Global M > 16 (wave<16 loads K, wave>=16 loads transposed V)
template <int FMT, int NUM_WAVES>
__global__ __launch_bounds__(NUM_WAVES * 32, (NUM_WAVES == 32) ? 1 : 2)
void gqa16_wmma_flash_kernel(
    const uint16_t* __restrict__ q,
    KvLayerView kv,
    int M,
    int start_pos_arg,
    const int32_t* __restrict__ d_start_pos,
    int num_splits,
    int fixed_blocks_per_split,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l) {
    constexpr bool kSplitKvWaves = (NUM_WAVES >= 32);

    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_arg;
    int m_base = blockIdx.x * NUM_WAVES;
    int kh = blockIdx.y; // 0 or 1
    int split_id = blockIdx.z;
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int half = lane >> 4;
    int idx = lane & 15;

    int m = m_base + wave;
    bool active_m = (m < M);
    int q_pos = start_pos + m;
    int q_kv_start = (FMT == kLocalBf16) ? max(0, q_pos - kv.sliding_window + 1) : 0;

    int blk_kv_start = ((FMT == kLocalBf16) ? max(0, (start_pos + m_base) - kv.sliding_window + 1) : 0) & ~15;
    int blk_kv_end = min(start_pos + M, start_pos + m_base + NUM_WAVES); // exclusive
    int gblk_start = blk_kv_start >> 4;
    int gblk_end = (blk_kv_end + 15) >> 4;
    int total_blocks = gblk_end - gblk_start;
    int blocks_per_split = (fixed_blocks_per_split > 0)
        ? fixed_blocks_per_split
        : max(1, (total_blocks + num_splits - 1) / num_splits);
    int period = num_splits * blocks_per_split;
    int first_p = (gblk_start / period) * period;

    int p0 = first_p - period;
    int gblk = 0;
    int b1 = 0;
    bool has_cur = advance_split_tile(p0, gblk, b1, gblk_start, gblk_end, split_id, blocks_per_split, period);

    // Fast early-exit for empty splits (gqa16_flash_reduce_gated_kernel ignores partial_out when partial_l == 0.0f)
    if (!has_cur) {
        if (active_m && idx == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qh_global = kh * 16 + half * 8 + j;
                size_t ml_idx = (static_cast<size_t>(m) * 32 + qh_global) * num_splits + split_id;
                partial_m[ml_idx] = -1e30f;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    bf16x8 q_frags[8];
    if (active_m) {
        const uint16_t* q_base = q + (static_cast<size_t>(m) * 32 + kh * 16 + idx) * 128;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_frags[c] = *reinterpret_cast<const bf16x8*>(q_base + c * 16 + half * 8);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_frags[c][i] = f32_to_raw_bf16(0.0f);
        }
    }

    // Total LDS: 8,704 B + 12,288 B = 20,992 B (20.5 KiB << 64 KiB; fits 2 blocks/WGP at 16w!)
    alignas(16) __shared__ __bf16 smem_k[2][16][136];
    alignas(16) __shared__ __bf16 smem_v_t[2][128][24];

    fp32x8 acc_o[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc_o[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run[8], l_run[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { m_run[j] = -1e30f; l_run[j] = 0.0f; }

    // 1 / sqrt(128) * log2(e) for 1-cycle native RDNA4 v_exp_f32 (exp2f)
    const float scale_log2 = 0.12751744836568832f;

    // Prologue: load tile 0 into stage 0
    int stage = 0;
    if constexpr (kSplitKvWaves) {
        int kv_t = wave & 15;
        bool kv_is_v = (wave >= 16);
        int pos = (gblk << 4) + kv_t;
        PrefetchHalfRaw<FMT> ph;
        prefetch_half_raw<FMT>(kv, pos, blk_kv_end, kh, lane, kv_is_v, ph);
        if (!kv_is_v) store_k_lds<FMT>(ph, lane, smem_k[0][kv_t]);
        else          store_v_transposed_lds<FMT>(ph, lane, kv_t, smem_v_t[0]);
    } else {
        int pos = (gblk << 4) + wave;
        PrefetchHalfRaw<FMT> pk, pv;
        prefetch_half_raw<FMT>(kv, pos, blk_kv_end, kh, lane, false, pk);
        prefetch_half_raw<FMT>(kv, pos, blk_kv_end, kh, lane, true,  pv);
        store_k_lds<FMT>(pk, lane, smem_k[0][wave]);
        store_v_transposed_lds<FMT>(pv, lane, wave, smem_v_t[0]);
    }
    __syncthreads();

    while (has_cur) {
        int t0 = gblk << 4;

        // 1. Issue global/PCIe prefetch for tile step+1 BEFORE WMMA on tile step
        bool has_next = advance_split_tile(p0, gblk, b1, gblk_start, gblk_end, split_id, blocks_per_split, period);
        PrefetchHalfRaw<FMT> next_kv0, next_kv1;
        if (has_next) {
            if constexpr (kSplitKvWaves) {
                int next_pos = (gblk << 4) + (wave & 15);
                prefetch_half_raw<FMT>(kv, next_pos, blk_kv_end, kh, lane, (wave >= 16), next_kv0);
            } else {
                int next_pos = (gblk << 4) + wave;
                prefetch_half_raw<FMT>(kv, next_pos, blk_kv_end, kh, lane, false, next_kv0);
                prefetch_half_raw<FMT>(kv, next_pos, blk_kv_end, kh, lane, true,  next_kv1);
            }
        }

        // 2. Compute QK^T + online softmax (DPP/permlane16) + register P transpose + PV (ds_load_b128 V)
        bool do_tile = (active_m && t0 <= q_pos && (t0 + 15) >= q_kv_start);
        if (do_tile) {
            int pos_idx = t0 + idx;
            bool valid_pos = (pos_idx >= q_kv_start && pos_idx <= q_pos);

            fp32x8 s_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                bf16x8 k_frag = *reinterpret_cast<const bf16x8*>(&smem_k[stage][idx][c * 16 + half * 8]);
                s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q_frags[c], k_frag, s_frag);
            }

            uint32_t p_packed[4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = valid_pos ? (s_frag[j] * scale_log2) : -1e30f;
                float tile_max = val;
                tile_max = fmaxf(tile_max, dpp_xor1_f32(tile_max));
                tile_max = fmaxf(tile_max, dpp_xor2_f32(tile_max));
                tile_max = fmaxf(tile_max, pl_xor4_f32(tile_max));
                tile_max = fmaxf(tile_max, pl_xor8_f32(tile_max));

                float m_new = fmaxf(m_run[j], tile_max);
                float alpha = (m_run[j] > -1e29f) ? exp2f(m_run[j] - m_new) : 0.0f;
                float p_val = (valid_pos && m_new > -1e29f) ? exp2f(val - m_new) : 0.0f;

                float p_sum = p_val;
                p_sum += dpp_xor1_f32(p_sum);
                p_sum += dpp_xor2_f32(p_sum);
                p_sum += pl_xor4_f32(p_sum);
                p_sum += pl_xor8_f32(p_sum);

                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) acc_o[dt][j] *= alpha;
                m_run[j] = m_new;
                l_run[j] = fmaf(l_run[j], alpha, p_sum);

                uint32_t pb = static_cast<uint32_t>(f32_to_bf16(p_val));
                if ((j & 1) == 0) p_packed[j >> 1] = pb;
                else              p_packed[j >> 1] |= (pb << 16);
            }

            bf16x8 p_frag = transpose_p16x16_wave32(p_packed, lane);

            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                bf16x8 v_frag = *reinterpret_cast<const bf16x8*>(&smem_v_t[stage][dt * 16 + idx][half * 8]);
                acc_o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(p_frag, v_frag, acc_o[dt]);
            }
        }

        // 3. Store prefetched tile step+1 into opposite LDS stage; ONE __syncthreads() per tile!
        if (has_next) {
            int next_stage = stage ^ 1;
            if constexpr (kSplitKvWaves) {
                int kv_t = wave & 15;
                if (wave < 16) store_k_lds<FMT>(next_kv0, lane, smem_k[next_stage][kv_t]);
                else           store_v_transposed_lds<FMT>(next_kv0, lane, kv_t, smem_v_t[next_stage]);
            } else {
                store_k_lds<FMT>(next_kv0, lane, smem_k[next_stage][wave]);
                store_v_transposed_lds<FMT>(next_kv1, lane, wave, smem_v_t[next_stage]);
            }
            __syncthreads();
            stage = next_stage;
        }
        has_cur = has_next;
    }

    if (!active_m) return;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qh_global = kh * 16 + half * 8 + j;
        size_t ml_idx = (static_cast<size_t>(m) * 32 + qh_global) * num_splits + split_id;
        if (idx == 0) {
            partial_m[ml_idx] = (m_run[j] > -1e29f) ? m_run[j] : -1e30f;
            partial_l[ml_idx] = l_run[j];
        }
        size_t out_off = ml_idx * 128;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            partial_out[out_off + dt * 16 + idx] = acc_o[dt][j];
        }
    }
}

// FlashDecoding Split-K Reduction + Fused Sigmoid Output Gate (log2 partial_m -> 1-cycle exp2f!)
// Grid: (32 (q_heads), M), Block: 128 threads (1 thread per head_dim)
__global__ void gqa16_flash_reduce_gated_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const uint16_t* __restrict__ gate,
    int num_splits,
    uint16_t* __restrict__ out) {
    int qh = blockIdx.x; // 0..31
    int m = blockIdx.y;
    int d = threadIdx.x; // 0..127

    size_t ml_base = (static_cast<size_t>(m) * 32 + qh) * num_splits;
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        g_max = fmaxf(g_max, partial_m[ml_base + s]);
    }
    float sum_l = 0.0f;
    float sum_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = partial_l[ml_base + s];
        if (ls > 0.0f) {
            float w = exp2f(partial_m[ml_base + s] - g_max);
            sum_l += ls * w;
            sum_o += partial_out[(ml_base + s) * 128 + d] * w;
        }
    }
    float o_val = (sum_l > 0.0f) ? (sum_o / sum_l) : 0.0f;
    size_t off = (static_cast<size_t>(m) * 32 + qh) * 128 + d;
    if (gate != nullptr) {
        float g_val = bf16_to_f32(gate[off]);
        float sig = 1.0f / (1.0f + expf(-g_val));
        o_val = bf16_to_f32(f32_to_bf16(o_val)) * bf16_to_f32(f32_to_bf16(sig));
    }
    out[off] = f32_to_bf16(o_val);
}

template <int FMT>
inline void launch_gqa16_flash_split(
    const uint16_t* d_q, const KvLayerView& kv, int M, int start_pos, const int32_t* d_start_pos,
    int num_splits, int fixed_bps, float* p_out, float* p_m, float* p_l, hipStream_t stream) {
    if (FMT == kLocalBf16 || M <= 16) {
        int q_blks = (M + 15) / 16;
        dim3 grid(q_blks, 2, num_splits);
        hipLaunchKernelGGL((gqa16_wmma_flash_kernel<FMT, 16>), grid, dim3(512), 0, stream,
                           d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l);
    } else {
        int q_blks = (M + 31) / 32;
        dim3 pgrid(q_blks, 2, num_splits);
        hipLaunchKernelGGL((gqa16_wmma_flash_kernel<FMT, 32>), pgrid, dim3(1024), 0, stream,
                           d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l);
    }
}

// ============================================================================
// 4. SwiGLU, FP32 Logit Softcap, and Argmax
// ============================================================================
__global__ void swiglu_bf16_kernel(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    float silu = g / (1.0f + expf(-g));
    // Match PyTorch BF16 SiLU * up
    float res = bf16_to_f32(f32_to_bf16(silu)) * u;
    out[i] = f32_to_bf16(res);
}

__global__ void logit_softcap_f32_kernel(float* __restrict__ logits, int n, float mult, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = logits[i] * mult;
    logits[i] = cap * tanhf(z / cap);
}

__global__ __launch_bounds__(1024)
void argmax_f32_kernel(const float* __restrict__ logits, int V, int32_t* __restrict__ out_ids) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* row = logits + static_cast<size_t>(m) * V;

    float best_v = -1e38f;
    int32_t best_i = 0;
    int v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = tid; i4 < v4; i4 += nt) {
        float4 q = row4[i4];
        int base = i4 << 2;
        if (q.x > best_v || (q.x == best_v && base + 0 < best_i)) { best_v = q.x; best_i = base + 0; }
        if (q.y > best_v || (q.y == best_v && base + 1 < best_i)) { best_v = q.y; best_i = base + 1; }
        if (q.z > best_v || (q.z == best_v && base + 2 < best_i)) { best_v = q.z; best_i = base + 2; }
        if (q.w > best_v || (q.w == best_v && base + 3 < best_i)) { best_v = q.w; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + tid; i < V; i += nt) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    // Wave reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = nt >> 5;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < nw) ? sv[lane] : -1e38f;
        best_i = (lane < nw) ? si[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[m] = best_i;
    }
}

} // namespace

void AttnSplitScratch::allocate(int max_m) {
    release();
    max_M = max_m;
    owns_mem = true;
    size_t out_n = static_cast<size_t>(max_m) * 32 * kMaxSplits * 128;
    size_t ml_n = static_cast<size_t>(max_m) * 32 * kMaxSplits;
    if (hipMalloc(&d_partial_out, out_n * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_partial_m, ml_n * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_partial_l, ml_n * sizeof(float)) != hipSuccess) {
        release();
        throw std::runtime_error("Failed to allocate AttnSplitScratch");
    }
}

void AttnSplitScratch::bind_alias(float* d_shared_buf, size_t total_floats, int max_m) {
    release();
    size_t out_n = static_cast<size_t>(max_m) * 32 * kMaxSplits * 128;
    size_t ml_n = static_cast<size_t>(max_m) * 32 * kMaxSplits;
    if (out_n + 2 * ml_n > total_floats) {
        throw std::runtime_error("AttnSplitScratch::bind_alias: shared buffer too small");
    }
    owns_mem = false;
    max_M = max_m;
    d_partial_out = d_shared_buf;
    d_partial_m = d_shared_buf + out_n;
    d_partial_l = d_partial_m + ml_n;
    d_prefill_alias = d_shared_buf;
    prefill_alias_floats = total_floats;
}

void AttnSplitScratch::release() {
    if (owns_mem) {
        if (d_partial_out) (void)hipFree(d_partial_out);
        if (d_partial_m)   (void)hipFree(d_partial_m);
        if (d_partial_l)   (void)hipFree(d_partial_l);
    }
    d_partial_out = nullptr;
    d_partial_m = nullptr;
    d_partial_l = nullptr;
    d_prefill_alias = nullptr;
    prefill_alias_floats = 0;
    max_M = 0;
    owns_mem = false;
}

void rmsnorm_weightless_pow_bf16_hip(
    const uint16_t* d_x, uint16_t* d_out, int M, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_weightless_pow_kernel, dim3(M), dim3(512), 0, stream, d_x, d_out, D, eps);
}

void rmsnorm_centered_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_out, int M, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_centered_kernel, dim3(M), dim3(512), 0, stream, d_x, d_w, d_out, D, eps);
}

void rmsnorm_centered_residual_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_residual, int M, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_centered_residual_kernel, dim3(M), dim3(512), 0, stream, d_x, d_w, d_residual, D, eps);
}

void rmsnorm_uncentered_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_out, int M, int D, float eps,
    bool use_pow, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_uncentered_kernel, dim3(M), dim3(512), 0, stream, d_x, d_w, d_out, D, eps, use_pow);
}

void qk_norm_rope_kv_write_hip(
    uint16_t* d_q, const uint16_t* d_k_in, const uint16_t* d_v_in, const KvLayerView& kv,
    int M, int start_pos, const int32_t* d_start_pos, bool apply_rope, float rope_theta,
    float qk_scale_factor, float eps, hipStream_t stream) {
    dim3 grid(M, 34);
    hipLaunchKernelGGL(qk_norm_rope_kv_write_kernel, grid, dim3(32), 0, stream,
                       d_q, d_k_in, d_v_in, kv, start_pos, d_start_pos,
                       apply_rope, rope_theta, qk_scale_factor, eps);
}

void gqa16_wmma_flash_attn_gated_hip(
    const uint16_t* d_q, const uint16_t* d_gate, const KvLayerView& kv,
    int M, int start_pos, const int32_t* d_start_pos, int max_kv_len_hint,
    uint16_t* d_out, AttnSplitScratch& scratch, hipStream_t stream) {
    (void)max_kv_len_hint;
    // Canonical M-invariant & context-invariant Split-K policy (depends ONLY on kv.is_local):
    //   - 39 Local SWA layers (window <= 2048): num_splits = 4,  fixed_bps = 4  (64 tok/split,  attn_chunk = 128 -> 8.13 MiB in d_shared_slab_, Br=16)
    //   - 13 Global NoPE layers (up to 1M ctx): num_splits = 32, fixed_bps = 16 (256 tok/split, attn_chunk = 64  -> 32.50 MiB contiguous alias, Br=16/32)
    // Saturates all 64 CUs from 8K..1M (128 blocks for M=16, 64 blocks for M=1) with sequential 256-tok GDDR6/PCIe bursts,
    // 0 extra VRAM, and 100% bit-identical FP32 split reductions across M=1, M=16, and M=512!
    const int num_splits = kv.is_local ? 4 : 32;
    const int fixed_bps = kv.is_local ? 4 : 16;

    float* p_out = nullptr;
    float* p_m = nullptr;
    float* p_l = nullptr;
    const size_t out_floats = static_cast<size_t>(M) * 32 * static_cast<size_t>(num_splits) * 128;
    const size_t ml_floats = static_cast<size_t>(M) * 32 * static_cast<size_t>(num_splits);
    if (scratch.d_prefill_alias != nullptr && out_floats + 2 * ml_floats <= scratch.prefill_alias_floats) {
        p_out = scratch.d_prefill_alias;
        p_m = p_out + out_floats;
        p_l = p_m + ml_floats;
    } else if (M <= scratch.max_M && num_splits <= AttnSplitScratch::kMaxSplits && scratch.d_partial_out != nullptr) {
        p_out = scratch.d_partial_out;
        p_m = scratch.d_partial_m;
        p_l = scratch.d_partial_l;
    } else {
        throw std::runtime_error("gqa16_wmma_flash_attn_gated_hip: scratch buffer too small for M=" +
                                 std::to_string(M) + " splits=" + std::to_string(num_splits));
    }

    if (kv.is_local) {
        launch_gqa16_flash_split<kLocalBf16>(d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l, stream);
    } else if (kv.global_mode == KvMode::BF16) {
        launch_gqa16_flash_split<kGlobalBf16>(d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l, stream);
    } else if (kv.global_mode == KvMode::Q8) {
        launch_gqa16_flash_split<kGlobalQ8>(d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l, stream);
    } else if (kv.global_mode == KvMode::Q4) {
        launch_gqa16_flash_split<kGlobalQ4>(d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l, stream);
    } else {
        launch_gqa16_flash_split<kGlobalQ4Tiered>(d_q, kv, M, start_pos, d_start_pos, num_splits, fixed_bps, p_out, p_m, p_l, stream);
    }

    dim3 rgrid(32, M);
    hipLaunchKernelGGL(gqa16_flash_reduce_gated_kernel, rgrid, dim3(128), 0, stream,
                       p_out, p_m, p_l, d_gate, num_splits, d_out);
}

void swiglu_bf16_hip(
    const uint16_t* d_gate, const uint16_t* d_up, uint16_t* d_out, int n_elems, hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    hipLaunchKernelGGL(swiglu_bf16_kernel, dim3(blocks), dim3(256), 0, stream, d_gate, d_up, d_out, n_elems);
}

void logit_softcap_f32_hip(float* d_logits, int n_elems, float multiplier, float softcap, hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    hipLaunchKernelGGL(logit_softcap_f32_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_logits, n_elems, multiplier, softcap);
}

void argmax_f32_hip(const float* d_logits, int M, int vocab_size, int32_t* d_out_ids, hipStream_t stream) {
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(M), dim3(1024), 0, stream, d_logits, vocab_size, d_out_ids);
}

} // namespace glimmer
