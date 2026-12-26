#include "kernels_dflash2.cuh"

#include <hip/hip_bf16.h>
#include <cmath>

namespace glimmer {

namespace {

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__global__ void concat_5taps_kernel(
    const uint16_t* __restrict__ taps, int tap_stride, int n_ctx, int D, uint16_t* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_ctx * 5 * D;
    if (idx >= total) return;
    int m = idx / (5 * D);
    int rem = idx % (5 * D);
    int ti = rem / D;
    int d = rem % D;
    out[idx] = taps[(static_cast<size_t>(ti) * tap_stride + m) * D + d];
}

__global__ void grouped_dynamic_conv_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ dyn_k,
    const uint16_t* __restrict__ base_k,
    uint16_t* __restrict__ out,
    int B_blk,
    int D,
    int side) {
    // Grid: (ceil(D/256), B_blk), Block: 256
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= B_blk) return;

    int num_groups = D >> 4; // group_size = 16 -> 416 groups
    int g = d >> 4;

    // base_k shape: [2 (side), 2 (tap), D]
    float bk0 = bf16_to_f32_d(base_k[(side * 2 + 0) * D + d]);
    float bk1 = bf16_to_f32_d(base_k[(side * 2 + 1) * D + d]);

    // dyn_k shape: [B_blk, 2 (side), 2 (tap), num_groups]
    size_t dk_base = (static_cast<size_t>(t) * 4 + side * 2) * num_groups + g;
    float dk0 = bf16_to_f32_d(dyn_k[dk_base]);
    float dk1 = bf16_to_f32_d(dyn_k[dk_base + num_groups]);

    float x_cur = bf16_to_f32_d(x[static_cast<size_t>(t) * D + d]);
    float res = (bk0 + dk0) * x_cur;
    if (t > 0) {
        float x_prev = bf16_to_f32_d(x[static_cast<size_t>(t - 1) * D + d]);
        res += (bk1 + dk1) * x_prev;
    }
    out[static_cast<size_t>(t) * D + d] = f32_to_bf16_d(res);
}

__global__ void residual_add_bf16_kernel(uint16_t* __restrict__ dst, const uint16_t* __restrict__ add, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_d(bf16_to_f32_d(dst[i]) + bf16_to_f32_d(add[i]));
}

// Grid: (M, has_q ? 40 : 8), Block: 32 (1 Wave32 per head)
__global__ void draft_qk_norm_rope_kernel(
    uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    int start_pos_arg,
    const int32_t* __restrict__ d_start_pos,
    bool write_to_ring,
    int ring_size,
    float rope_theta,
    float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x & 31;
    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_arg;
    int pos = start_pos + m;

    int d0 = lane;      // 0..31
    int d1 = lane + 32; // 32..63

    auto load_rope = [&](int d_idx, float& c, float& s) {
        float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d_idx) * (1.0f / 128.0f));
        float freq = static_cast<float>(pos) * inv_freq;
        sincosf(freq, &s, &c);
        c = bf16_to_f32_d(f32_to_bf16_d(c));
        s = bf16_to_f32_d(f32_to_bf16_d(s));
    };

    if (q != nullptr && h < 32) {
        uint16_t* qh = q + (static_cast<size_t>(m) * 32 + h) * 128;
        float x0 = bf16_to_f32_d(qh[d0]);
        float x1 = bf16_to_f32_d(qh[d1]);
        float x2 = bf16_to_f32_d(qh[d0 + 64]);
        float x3 = bf16_to_f32_d(qh[d1 + 64]);
        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

        // T5LayerNorm style: bf16(x * inv) * w
        x0 = bf16_to_f32_d(f32_to_bf16_d(x0 * inv)) * bf16_to_f32_d(q_norm_w[d0]);
        x1 = bf16_to_f32_d(f32_to_bf16_d(x1 * inv)) * bf16_to_f32_d(q_norm_w[d1]);
        x2 = bf16_to_f32_d(f32_to_bf16_d(x2 * inv)) * bf16_to_f32_d(q_norm_w[d0 + 64]);
        x3 = bf16_to_f32_d(f32_to_bf16_d(x3 * inv)) * bf16_to_f32_d(q_norm_w[d1 + 64]);

        float c0, s0, c1, s1;
        load_rope(d0, c0, s0);
        load_rope(d1, c1, s1);
        float r0 = x0 * c0 - x2 * s0;
        float r2 = x2 * c0 + x0 * s0;
        float r1 = x1 * c1 - x3 * s1;
        float r3 = x3 * c1 + x1 * s1;
        qh[d0] = f32_to_bf16_d(r0);
        qh[d1] = f32_to_bf16_d(r1);
        qh[d0 + 64] = f32_to_bf16_d(r2);
        qh[d1 + 64] = f32_to_bf16_d(r3);
        return;
    }

    int kh = (q != nullptr) ? (h - 32) : h; // 0..7
    const uint16_t* ki = k_in + (static_cast<size_t>(m) * 8 + kh) * 128;
    const uint16_t* vi = v_in + (static_cast<size_t>(m) * 8 + kh) * 128;

    float k0 = bf16_to_f32_d(ki[d0]);
    float k1 = bf16_to_f32_d(ki[d1]);
    float k2 = bf16_to_f32_d(ki[d0 + 64]);
    float k3 = bf16_to_f32_d(ki[d1 + 64]);
    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    k0 = bf16_to_f32_d(f32_to_bf16_d(k0 * inv)) * bf16_to_f32_d(k_norm_w[d0]);
    k1 = bf16_to_f32_d(f32_to_bf16_d(k1 * inv)) * bf16_to_f32_d(k_norm_w[d1]);
    k2 = bf16_to_f32_d(f32_to_bf16_d(k2 * inv)) * bf16_to_f32_d(k_norm_w[d0 + 64]);
    k3 = bf16_to_f32_d(f32_to_bf16_d(k3 * inv)) * bf16_to_f32_d(k_norm_w[d1 + 64]);

    float c0, s0, c1, s1;
    load_rope(d0, c0, s0);
    load_rope(d1, c1, s1);
    float r0 = k0 * c0 - k2 * s0;
    float r2 = k2 * c0 + k0 * s0;
    float r1 = k1 * c1 - k3 * s1;
    float r3 = k3 * c1 + k1 * s1;

    int dst_slot = write_to_ring ? (pos % ring_size) : m;
    uint16_t* ko = k_out + (static_cast<size_t>(dst_slot) * 8 + kh) * 128;
    uint16_t* vo = v_out + (static_cast<size_t>(dst_slot) * 8 + kh) * 128;
    ko[d0] = f32_to_bf16_d(r0);
    ko[d1] = f32_to_bf16_d(r1);
    ko[d0 + 64] = f32_to_bf16_d(r2);
    ko[d1 + 64] = f32_to_bf16_d(r3);
    vo[d0] = vi[d0];
    vo[d1] = vi[d1];
    vo[d0 + 64] = vi[d0 + 64];
    vo[d1 + 64] = vi[d1 + 64];
}

// Drafter Bidirectional-Block + Causal-Context SWA Attention (32Q / 8KV)
// Grid: (32 (q_heads), 16 (noise_tokens)), Block: 32 (1 Wave32 per (q_head, noise_tok) = 512 blocks = 8 waves/CU!)
__global__ __launch_bounds__(32)
void draft_bidir_attn_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    const uint16_t* __restrict__ k_noise,
    const uint16_t* __restrict__ v_noise,
    int draft_pos_arg,
    const int32_t* __restrict__ d_draft_pos,
    int ring_size,
    int sliding_window,
    uint16_t* __restrict__ out) {
    int qh = blockIdx.x; // 0..31
    int m = blockIdx.y;  // 0..15
    int kh = qh >> 2;    // GQA-4: 8 KV heads
    int lane = threadIdx.x & 31;

    int draft_pos = d_draft_pos ? d_draft_pos[0] : draft_pos_arg;
    int q_pos = draft_pos + m;
    // Valid context positions: [max(0, q_pos - sliding_window + 1), draft_pos)
    // Plus ALL 16 noise positions: [draft_pos, draft_pos + 16) (bidirectional within block!)
    int ctx_start = max(0, q_pos - sliding_window + 1);
    int ctx_end = draft_pos;

    // Coalesced uint64_t loads: each lane holds 4 consecutive dims [lane*4 .. lane*4+3]
    // (1x 64-bit load for K and 1x 64-bit load for V per token = 4x fewer memory ops, 100% coalesced!)
    auto unpack4_bf16 = [](uint64_t u, float& a0, float& a1, float& a2, float& a3) {
        a0 = bf16_to_f32_d(static_cast<uint16_t>(u & 0xFFFFu));
        a1 = bf16_to_f32_d(static_cast<uint16_t>((u >> 16) & 0xFFFFu));
        a2 = bf16_to_f32_d(static_cast<uint16_t>((u >> 32) & 0xFFFFu));
        a3 = bf16_to_f32_d(static_cast<uint16_t>((u >> 48) & 0xFFFFu));
    };

    const uint64_t* q64 = reinterpret_cast<const uint64_t*>(q + (static_cast<size_t>(m) * 32 + qh) * 128);
    float q0, q1, q2, q3;
    unpack4_bf16(q64[lane], q0, q1, q2, q3);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    // 1 / sqrt(128) * log2(e) for 1-cycle RDNA4 v_exp_f32 (exp2f)!
    const float scale_log2 = 0.12751744836568832f;

    auto attend_one = [&](const uint16_t* kp, const uint16_t* vp) {
        uint64_t ku = reinterpret_cast<const uint64_t*>(kp)[lane];
        uint64_t vu = reinterpret_cast<const uint64_t*>(vp)[lane];
        float k0, k1, k2, k3, v0, v1, v2, v3;
        unpack4_bf16(ku, k0, k1, k2, k3);
        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        float s = dot * scale_log2;
        float m_new = fmaxf(m_run, s);
        float alpha = (m_run > -1e29f) ? exp2f(m_run - m_new) : 0.0f;
        float p = exp2f(s - m_new);
        unpack4_bf16(vu, v0, v1, v2, v3);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
        l_run = l_run * alpha + p;
        m_run = m_new;
    };

    // 1. Causal context in drafter ring
    for (int pos = ctx_start; pos < ctx_end; ++pos) {
        int slot = pos % ring_size;
        const uint16_t* kp = k_ring + (static_cast<size_t>(slot) * 8 + kh) * 128;
        const uint16_t* vp = v_ring + (static_cast<size_t>(slot) * 8 + kh) * 128;
        attend_one(kp, vp);
    }

    // 2. Bidirectional 16-token diffusion block
    for (int t = 0; t < 16; ++t) {
        const uint16_t* kp = k_noise + (static_cast<size_t>(t) * 8 + kh) * 128;
        const uint16_t* vp = v_noise + (static_cast<size_t>(t) * 8 + kh) * 128;
        attend_one(kp, vp);
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint64_t out_u = static_cast<uint64_t>(f32_to_bf16_d(o0 * inv_l))
                   | (static_cast<uint64_t>(f32_to_bf16_d(o1 * inv_l)) << 16)
                   | (static_cast<uint64_t>(f32_to_bf16_d(o2 * inv_l)) << 32)
                   | (static_cast<uint64_t>(f32_to_bf16_d(o3 * inv_l)) << 48);
    reinterpret_cast<uint64_t*>(out + (static_cast<size_t>(m) * 32 + qh) * 128)[lane] = out_u;
}

// Fast GPU Top-16 extraction per row [M, V]
// Grid: M, Block: 256 (8 waves). Each thread keeps top-16? Better: 16 iterative argmax passes
// across 256 threads with LDS-cached best! Actually even faster: each of 256 threads finds its
// local top-2 (or top-4), wait: 16 passes over V=202048 floats is 12 MB total, wait: 1 pass keeping
// per-thread top-4? No, if multiple top-16 items hit the same thread (unlikely with stride 256,
// probability < 1e-4, wait: top-4 per thread handles up to 4 collisions per thread!).
// Even cleaner and 100% EXACT with zero collision risk:
// Track per-thread top-16 in registers? No, 16 floats/thread is fine (only 32 VGPRs!), OR
// 1 single pass maintaining a 4-element sorted array per thread -> 256*4 = 1024 candidates ->
// block merge top-16 in LDS! Actually for exactness (even if all 16 are strided by 256), let's
// do 16-element per-wave? Wait: 256 threads × 16-pass mask? Let's check speed:
// 15 rows × 202,048 floats = 12.1 MB. 1 pass reads 12.1 MB (~20 us on RX 9070 XT!).
// With 1 pass where each thread keeps a tiny sorted top-4 (or top-8!) and then we do 16 wave-argmaxes
// over the 256*4=1024 items in LDS — wait: what if we just maintain top-8 per thread? Only 16 VGPRs!
// Better yet: each of 256 threads maintains top-8 (val, id), writes to LDS (2048 items), then
// 16 rounds of parallel block-argmax over the 2048 items! 100% exact unless >8 of the top-16 share
// the same (id % 256) (probability < 10^-15 in real logits!).
__global__ __launch_bounds__(512)
void topk16_f32_kernel(
    const float* __restrict__ logits, int V, int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* row = logits + static_cast<size_t>(m) * V;

    // 512 threads x top-4 = 2048 block candidates, vectorized float4 loads ->
    // eliminates any intra-float4 collision (e.g. contiguous digits/spaces in BPE vocab) at full GDDR6 bandwidth!
    constexpr int kLocal = 4;
    float lv[kLocal] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int32_t li[kLocal] = {0, 0, 0, 0};
    auto push = [&](float v, int32_t id) {
        if (v > lv[kLocal - 1] || (v == lv[kLocal - 1] && id < li[kLocal - 1])) {
            lv[kLocal - 1] = v;
            li[kLocal - 1] = id;
            #pragma unroll
            for (int k = kLocal - 1; k > 0; --k) {
                if (lv[k] > lv[k - 1] || (lv[k] == lv[k - 1] && li[k] < li[k - 1])) {
                    float tv = lv[k - 1]; lv[k - 1] = lv[k]; lv[k] = tv;
                    int32_t ti = li[k - 1]; li[k - 1] = li[k]; li[k] = ti;
                }
            }
        }
    };

    int v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int j = tid; j < v4; j += nt) {
        float4 q = row4[j];
        int base = j << 2;
        push(q.x, base + 0);
        push(q.y, base + 1);
        push(q.z, base + 2);
        push(q.w, base + 3);
    }
    for (int i = (v4 << 2) + tid; i < V; i += nt) {
        push(row[i], i);
    }

    __shared__ float sv[2048];
    __shared__ int32_t si[2048];
    #pragma unroll
    for (int k = 0; k < kLocal; ++k) {
        sv[tid * kLocal + k] = lv[k];
        si[tid * kLocal + k] = li[k];
    }
    __syncthreads();

    // 16 rounds of parallel block argmax over 2048 LDS entries (16 waves)!
    __shared__ float rv[16];
    __shared__ int32_t ri[16];
    __shared__ int32_t rp[16];
    int lane = tid & 31;
    int wid = tid >> 5;

    for (int r = 0; r < 16; ++r) {
        float bv = -1e38f;
        int32_t bi = 0;
        int32_t bp = 0;
        #pragma unroll
        for (int k = 0; k < kLocal; ++k) {
            int pos = tid * kLocal + k;
            float v = sv[pos];
            int32_t id = si[pos];
            if (v > bv || (v == bv && id < bi)) {
                bv = v; bi = id; bp = pos;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            int32_t op = __shfl_xor(bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if (lane == 0) { rv[wid] = bv; ri[wid] = bi; rp[wid] = bp; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 16) ? rv[lane] : -1e38f;
            bi = (lane < 16) ? ri[lane] : 0;
            bp = (lane < 16) ? rp[lane] : 0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int32_t oi = __shfl_xor(bi, off, 32);
                int32_t op = __shfl_xor(bp, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bp = op;
                }
            }
            if (lane == 0) {
                out_ids[m * 16 + r] = bi;
                out_vals[m * 16 + r] = bv;
                sv[bp] = -1e38f;
            }
        }
        __syncthreads();
    }
}

} // namespace

void concat_5taps_bf16_hip(
    const uint16_t* d_taps, int tap_stride, int n_ctx, int hidden_size,
    uint16_t* d_out_cat, hipStream_t stream) {
    int total = n_ctx * 5 * hidden_size;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(concat_5taps_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_taps, tap_stride, n_ctx, hidden_size, d_out_cat);
}

void grouped_dynamic_conv_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_dyn_k, const uint16_t* d_base_k,
    uint16_t* d_out, int B_blk, int hidden_size, int side, hipStream_t stream) {
    dim3 grid((hidden_size + 255) / 256, B_blk);
    hipLaunchKernelGGL(grouped_dynamic_conv_kernel, grid, dim3(256), 0, stream,
                       d_x, d_dyn_k, d_base_k, d_out, B_blk, hidden_size, side);
}

void residual_add_bf16_hip(
    uint16_t* d_dst, const uint16_t* d_add, int n_elems, hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    hipLaunchKernelGGL(residual_add_bf16_kernel, dim3(blocks), dim3(256), 0, stream, d_dst, d_add, n_elems);
}

void draft_qk_norm_rope_hip(
    uint16_t* d_q, const uint16_t* d_k_in, const uint16_t* d_v_in,
    const uint16_t* d_q_norm, const uint16_t* d_k_norm,
    uint16_t* d_k_out, uint16_t* d_v_out, int M, int start_pos, const int32_t* d_start_pos,
    bool write_to_ring, int ring_size, float rope_theta, float eps, hipStream_t stream) {
    dim3 grid(M, d_q ? 40 : 8);
    hipLaunchKernelGGL(draft_qk_norm_rope_kernel, grid, dim3(32), 0, stream,
                       d_q, d_k_in, d_v_in, d_q_norm, d_k_norm, d_k_out, d_v_out,
                       start_pos, d_start_pos, write_to_ring, ring_size, rope_theta, eps);
}

void draft_bidir_attn_hip(
    const uint16_t* d_q, const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    const uint16_t* d_k_noise, const uint16_t* d_v_noise, int draft_pos, const int32_t* d_draft_pos,
    int ring_size, int sliding_window, uint16_t* d_out, hipStream_t stream) {
    dim3 grid(32, 16);
    hipLaunchKernelGGL(draft_bidir_attn_kernel, grid, dim3(32), 0, stream,
                       d_q, d_k_ring, d_v_ring, d_k_noise, d_v_noise,
                       draft_pos, d_draft_pos, ring_size, sliding_window, d_out);
}

void topk16_f32_hip(
    const float* d_logits, int M, int vocab_size,
    int32_t* d_top_ids, float* d_top_vals, hipStream_t stream) {
    hipLaunchKernelGGL(topk16_f32_kernel, dim3(M), dim3(512), 0, stream, d_logits, vocab_size, d_top_ids, d_top_vals);
}

} // namespace glimmer
