#include "vision/kernels_vision.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace glimmer::vision_kernels {

namespace {

inline void hip_check_vk(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("vision_kernels HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float fp16_bits_to_f32_d(uint16_t h) {
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
}

__device__ __forceinline__ float warp_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__global__ __launch_bounds__(256)
void dequant_int8row_to_bf16_kernel(
    const uint8_t* __restrict__ u8_ptr,
    const uint16_t* __restrict__ scale_f16,
    uint16_t* __restrict__ out_bf16,
    int rows,
    int cols)
{
    const size_t total = static_cast<size_t>(rows) * cols;
    // Fast vectorized path when cols is divisible by 4
    if ((cols & 3) == 0) {
        const size_t total4 = total >> 2;
        const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;
        const int cols4 = cols >> 2;
        const int r = static_cast<int>(idx4 / cols4);
        const float s = fp16_bits_to_f32_d(scale_f16[r]);
        const uchar4 q = reinterpret_cast<const uchar4*>(u8_ptr)[idx4];
        ushort4 o;
        o.x = f32_to_bf16_d(s * static_cast<float>(static_cast<int>(q.x) - 128));
        o.y = f32_to_bf16_d(s * static_cast<float>(static_cast<int>(q.y) - 128));
        o.z = f32_to_bf16_d(s * static_cast<float>(static_cast<int>(q.z) - 128));
        o.w = f32_to_bf16_d(s * static_cast<float>(static_cast<int>(q.w) - 128));
        reinterpret_cast<ushort4*>(out_bf16)[idx4] = o;
        return;
    }
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const float s = fp16_bits_to_f32_d(scale_f16[r]);
    out_bf16[idx] = f32_to_bf16_d(s * static_cast<float>(static_cast<int>(u8_ptr[idx]) - 128));
}

// EXACT match to MuseGlimmerVisionPatchEmbedder::forward:
//   get_vision_interpolation_indices_and_weights(
//       grid_thw[:, [0, 2, 1]], num_grid_per_side=pos_side,
//       mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")
__global__ __launch_bounds__(256)
void vision_add_pos_embed_bilinear_zeros_kernel(
    uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ pos_table,
    int N,
    int grid_h,
    int grid_w,
    int pos_side,
    int D)
{
    const int p = blockIdx.x;
    if (p >= N) return;

    // Swapped grid_thw[:, [0, 2, 1]] => height=grid_w, width=grid_h
    const int row = p / grid_h;
    const int col = p % grid_h;

    const float src_r = (static_cast<float>(row) + 0.5f) * static_cast<float>(pos_side) / static_cast<float>(grid_w) - 0.5f;
    const float src_c = (static_cast<float>(col) + 0.5f) * static_cast<float>(pos_side) / static_cast<float>(grid_h) - 0.5f;

    const float fr = floorf(src_r);
    const float fc = floorf(src_c);
    const int r0_raw = static_cast<int>(fr);
    const int r1_raw = r0_raw + 1;
    const int c0_raw = static_cast<int>(fc);
    const int c1_raw = c0_raw + 1;

    float wr0 = fmaxf(0.0f, 1.0f - fabsf(src_r - fr));
    float wr1 = fmaxf(0.0f, 1.0f - fabsf(src_r - (fr + 1.0f)));
    float wc0 = fmaxf(0.0f, 1.0f - fabsf(src_c - fc));
    float wc1 = fmaxf(0.0f, 1.0f - fabsf(src_c - (fc + 1.0f)));

    if (r0_raw < 0 || r0_raw >= pos_side) wr0 = 0.0f;
    if (r1_raw < 0 || r1_raw >= pos_side) wr1 = 0.0f;
    if (c0_raw < 0 || c0_raw >= pos_side) wc0 = 0.0f;
    if (c1_raw < 0 || c1_raw >= pos_side) wc1 = 0.0f;

    const int r0 = min(pos_side - 1, max(0, r0_raw));
    const int r1 = min(pos_side - 1, max(0, r1_raw));
    const int c0 = min(pos_side - 1, max(0, c0_raw));
    const int c1 = min(pos_side - 1, max(0, c1_raw));

    const float w00 = wr0 * wc0;
    const float w01 = wr0 * wc1;
    const float w10 = wr1 * wc0;
    const float w11 = wr1 * wc1;

    const uint16_t* pe00 = pos_table + (static_cast<size_t>(r0) * pos_side + c0) * D;
    const uint16_t* pe01 = pos_table + (static_cast<size_t>(r0) * pos_side + c1) * D;
    const uint16_t* pe10 = pos_table + (static_cast<size_t>(r1) * pos_side + c0) * D;
    const uint16_t* pe11 = pos_table + (static_cast<size_t>(r1) * pos_side + c1) * D;
    uint16_t* hrow = hidden + static_cast<size_t>(p) * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float pe = w00 * bf16_to_f32_d(pe00[d]) +
                         w01 * bf16_to_f32_d(pe01[d]) +
                         w10 * bf16_to_f32_d(pe10[d]) +
                         w11 * bf16_to_f32_d(pe11[d]);
        // Match PyTorch: embeddings + pos_embeds.to(embeddings.dtype)
        const uint16_t pe_bf16 = f32_to_bf16_d(pe);
        hrow[d] = f32_to_bf16_d(bf16_to_f32_d(hrow[d]) + bf16_to_f32_d(pe_bf16));
    }
}

__global__ __launch_bounds__(256)
void vision_layernorm_bf16_kernel(
    const uint16_t* __restrict__ in_ptr,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out_ptr,
    int N,
    int D,
    float eps)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint16_t* src = in_ptr + static_cast<size_t>(n) * D;
    uint16_t* dst = out_ptr + static_cast<size_t>(n) * D;

    float reg[16];
    int cnt = 0;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32_d(src[d]);
        if (cnt < 16) reg[cnt] = v;
        ++cnt;
        sum += v;
    }

    __shared__ float s_warp[8];
    float ws = warp_sum_32(sum);
    if (lane == 0) s_warp[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_sum_32(tot);
        if (lane == 0) s_warp[0] = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_warp[0];

    float vsum = 0.0f;
    if (cnt <= 16) {
        for (int k = 0; k < cnt; ++k) {
            float diff = reg[k] - mean;
            vsum += diff * diff;
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float diff = bf16_to_f32_d(src[d]) - mean;
            vsum += diff * diff;
        }
    }
    float wv = warp_sum_32(vsum);
    if (lane == 0) s_warp[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_sum_32(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_warp[0];

    if (cnt <= 16) {
        for (int k = 0, d = tid; d < D; ++k, d += 256) {
            float y = (reg[k] - mean) * inv_std * bf16_to_f32_d(weight[d]) + bf16_to_f32_d(bias[d]);
            dst[d] = f32_to_bf16_d(y);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float y = (bf16_to_f32_d(src[d]) - mean) * inv_std * bf16_to_f32_d(weight[d]) + bf16_to_f32_d(bias[d]);
            dst[d] = f32_to_bf16_d(y);
        }
    }
}

__global__ __launch_bounds__(256)
void vision_gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    const int32_t* __restrict__ indices,
    uint16_t* __restrict__ dst,
    int N,
    int D)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int src_row = indices[row];
    const uint16_t* s = src + static_cast<size_t>(src_row) * D;
    uint16_t* d = dst + static_cast<size_t>(row) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ __launch_bounds__(256)
void vision_compute_axial_rope_kernel(
    const int32_t* __restrict__ window_index,
    int grid_h,
    int grid_w,
    int N,
    int head_dim,
    float rope_theta,
    uint16_t* __restrict__ cos_out,
    uint16_t* __restrict__ sin_out)
{
    const int half_hd = head_dim >> 1;      // 48
    const int n_freq = half_hd >> 1;        // 24
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * half_hd;
    if (idx >= total) return;

    const int i = idx / half_hd;
    const int k = idx % half_hd;
    const int orig_p = window_index[i];
    const int h = orig_p / grid_w;
    const int w = orig_p % grid_w;

    // position_ids.flip(-1) + 1 => col 0 is (w + 1), col 1 is (h + 1)
    const bool is_second_axis = (k >= n_freq);
    const float coord = is_second_axis ? static_cast<float>(h + 1) : static_cast<float>(w + 1);
    const int fk = is_second_axis ? (k - n_freq) : k;
    const float spatial_dim = static_cast<float>(half_hd);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(fk) / spatial_dim);
    const float angle = coord * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);
    cos_out[idx] = f32_to_bf16_d(c);
    sin_out[idx] = f32_to_bf16_d(s);
}

__global__ __launch_bounds__(256)
void vision_bias_rope_bf16_kernel(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ cos_tab,
    const uint16_t* __restrict__ sin_tab,
    int N_chunk,
    int pos_offset,
    int num_heads,
    int head_dim,
    bool apply_rope)
{
    const int half_hd = head_dim >> 1;
    const int D = num_heads * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pairs = N_chunk * num_heads * half_hd;
    if (idx >= total_pairs) return;

    const int p = idx % half_hd;
    const int nh = idx / half_hd;
    const int h = nh % num_heads;
    const int n = nh / num_heads;

    const size_t base = static_cast<size_t>(n) * D + static_cast<size_t>(h) * head_dim;
    const size_t b0 = static_cast<size_t>(h) * head_dim + p;
    const size_t b1 = b0 + half_hd;

    // Match PyTorch: bias add in BF16 (when not fused into GEMM), then apply_rotary_pos_emb_vision in FP32 -> BF16
    float v0 = bf16_to_f32_d(x[base + p]);
    float v1 = bf16_to_f32_d(x[base + p + half_hd]);
    if (bias) {
        v0 = bf16_to_f32_d(f32_to_bf16_d(v0 + bf16_to_f32_d(bias[b0])));
        v1 = bf16_to_f32_d(f32_to_bf16_d(v1 + bf16_to_f32_d(bias[b1])));
    }

    if (!apply_rope) {
        x[base + p]           = f32_to_bf16_d(v0);
        x[base + p + half_hd] = f32_to_bf16_d(v1);
        return;
    }

    const size_t ridx = static_cast<size_t>(pos_offset + n) * half_hd + p;
    const float c = bf16_to_f32_d(cos_tab[ridx]);
    const float s = bf16_to_f32_d(sin_tab[ridx]);
    // rotate_half([x0, x1]) = [-x1, x0] => q*cos + rotate_half(q)*sin
    x[base + p]           = f32_to_bf16_d(v0 * c - v1 * s);
    x[base + p + half_hd] = f32_to_bf16_d(v1 * c + v0 * s);
}

template <int MAX_HD>
__global__ __launch_bounds__(256)
void vision_flash_attn_bidir_bf16_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    uint16_t* __restrict__ out_ptr,
    int q_rows,
    int kv_rows,
    int num_heads,
    int head_dim)
{
    constexpr int Br = 8;
    constexpr int Bc = 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.y;
    const int q_base = blockIdx.x * Br;
    const int row = q_base + warp;
    if (h >= num_heads) return;

    __shared__ float s_Q[Br][MAX_HD + 1];
    __shared__ float s_K[Bc][MAX_HD + 1];
    __shared__ float s_V[Bc][MAX_HD + 1];
    __shared__ float s_P[Br][Bc + 1];

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int D = num_heads * head_dim;
    const int h_off = h * head_dim;

    for (int i = tid; i < Br * head_dim; i += 256) {
        const int qr = i / head_dim;
        const int qd = i % head_dim;
        const int gr = q_base + qr;
        s_Q[qr][qd] = (gr < q_rows) ? bf16_to_f32_d(q_ptr[static_cast<size_t>(gr) * D + h_off + qd]) : 0.0f;
    }

    constexpr int kMaxRegs = (MAX_HD + 31) / 32;
    float o[kMaxRegs]{};
    float m_i = -1e30f;
    float l_i = 0.0f;
    __syncthreads();

    for (int k_base = 0; k_base < kv_rows; k_base += Bc) {
        for (int i = tid; i < Bc * head_dim; i += 256) {
            const int kr = i / head_dim;
            const int kd = i % head_dim;
            const int gk = k_base + kr;
            if (gk < kv_rows) {
                const size_t off = static_cast<size_t>(gk) * D + h_off + kd;
                s_K[kr][kd] = bf16_to_f32_d(k_ptr[off]);
                s_V[kr][kd] = bf16_to_f32_d(v_ptr[off]);
            } else {
                s_K[kr][kd] = 0.0f;
                s_V[kr][kd] = 0.0f;
            }
        }
        __syncthreads();

        const bool k_valid = (k_base + lane < kv_rows);
        float score = -1e30f;
        if (row < q_rows && k_valid) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < MAX_HD; ++d) {
                if (d < head_dim) {
                    dot = fmaf(s_Q[warp][d], s_K[lane][d], dot);
                }
            }
            score = dot * scale;
        }

        const float tile_max = warp_max_32(score);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = expf(m_i - m_new);
        const float p = (row < q_rows && k_valid) ? expf(score - m_new) : 0.0f;
        const float p_sum = warp_sum_32(p);
        s_P[warp][lane] = p;
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                float pv = 0.0f;
                #pragma unroll
                for (int j = 0; j < Bc; ++j) {
                    pv = fmaf(s_P[warp][j], s_V[j][d], pv);
                }
                o[r] = fmaf(alpha, o[r], pv);
            }
        }
        l_i = alpha * l_i + p_sum;
        m_i = m_new;
        __syncthreads();
    }

    if (row < q_rows) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* dst = out_ptr + static_cast<size_t>(row) * D + h_off;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                dst[d] = f32_to_bf16_d(o[r] * inv_l);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void vision_bias_residual_bf16_kernel(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ bias,
    size_t total,
    int D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = bf16_to_f32_d(residual[idx]) + bf16_to_f32_d(proj[idx]);
    if (bias) {
        const int d = static_cast<int>(idx % static_cast<size_t>(D));
        v += bf16_to_f32_d(bias[d]);
    }
    residual[idx] = f32_to_bf16_d(v);
}

__global__ __launch_bounds__(256)
void vision_bias_gelu_exact_bf16_kernel(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    size_t total,
    int D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = bf16_to_f32_d(x[idx]);
    if (bias) {
        const int d = static_cast<int>(idx % static_cast<size_t>(D));
        v = bf16_to_f32_d(f32_to_bf16_d(v + bf16_to_f32_d(bias[d])));
    }
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const float y = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    x[idx] = f32_to_bf16_d(y);
}

// Channel-first interleave: hidden_states.view(-1, 4, D).permute(0, 2, 1).reshape(-1, 4 * D)
__global__ __launch_bounds__(256)
void vision_pixel_shuffle_bf16_kernel(
    const uint16_t* __restrict__ in_ptr,
    uint16_t* __restrict__ out_ptr,
    int grid_h,
    int grid_w,
    int D,
    int tok_offset,
    int tok_count)
{
    const int local_m = blockIdx.x;
    if (local_m >= tok_count) return;
    const int m = tok_offset + local_m;
    const int blocks_w = grid_w >> 1;
    const int bh = m / blocks_w;
    const int bw = m % blocks_w;

    const int p0 = (bh * 2 + 0) * grid_w + (bw * 2 + 0);
    const int p1 = (bh * 2 + 0) * grid_w + (bw * 2 + 1);
    const int p2 = (bh * 2 + 1) * grid_w + (bw * 2 + 0);
    const int p3 = (bh * 2 + 1) * grid_w + (bw * 2 + 1);

    const uint16_t* r0 = in_ptr + static_cast<size_t>(p0) * D;
    const uint16_t* r1 = in_ptr + static_cast<size_t>(p1) * D;
    const uint16_t* r2 = in_ptr + static_cast<size_t>(p2) * D;
    const uint16_t* r3 = in_ptr + static_cast<size_t>(p3) * D;
    uint16_t* dst = out_ptr + static_cast<size_t>(local_m) * (4 * D);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d * 4 + 0] = r0[d];
        dst[d * 4 + 1] = r1[d];
        dst[d * 4 + 2] = r2[d];
        dst[d * 4 + 3] = r3[d];
    }
}

} // namespace

void dequant_int8row_to_bf16_hip(
    const uint8_t* d_u8,
    const uint16_t* d_scale_f16,
    uint16_t* d_out_bf16,
    int rows,
    int cols,
    hipStream_t stream)
{
    if (rows <= 0 || cols <= 0) return;
    size_t work = static_cast<size_t>(rows) * cols;
    if ((cols & 3) == 0) work >>= 2;
    const int threads = 256;
    const int blocks = static_cast<int>((work + threads - 1) / threads);
    hipLaunchKernelGGL(dequant_int8row_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
                       d_u8, d_scale_f16, d_out_bf16, rows, cols);
    hip_check_vk(hipGetLastError(), "dequant_int8row_to_bf16");
}

void vision_add_pos_embed_bilinear_zeros_bf16_hip(
    uint16_t* d_hidden,
    const uint16_t* d_pos_table_bf16,
    int N,
    int grid_h,
    int grid_w,
    int pos_side,
    int D,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(vision_add_pos_embed_bilinear_zeros_kernel, dim3(N), dim3(256), 0, stream,
                       d_hidden, d_pos_table_bf16, N, grid_h, grid_w, pos_side, D);
    hip_check_vk(hipGetLastError(), "vision_add_pos_embed_bilinear_zeros");
}

void vision_layernorm_bf16_hip(
    const uint16_t* d_in,
    const uint16_t* d_weight,
    const uint16_t* d_bias,
    uint16_t* d_out,
    int N,
    int D,
    float eps,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(vision_layernorm_bf16_kernel, dim3(N), dim3(256), 0, stream,
                       d_in, d_weight, d_bias, d_out, N, D, eps);
    hip_check_vk(hipGetLastError(), "vision_layernorm_bf16");
}

void vision_gather_rows_bf16_hip(
    const uint16_t* d_src,
    const int32_t* d_indices,
    uint16_t* d_dst,
    int N,
    int D,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(vision_gather_rows_bf16_kernel, dim3(N), dim3(256), 0, stream,
                       d_src, d_indices, d_dst, N, D);
    hip_check_vk(hipGetLastError(), "vision_gather_rows_bf16");
}

void vision_compute_axial_rope_bf16_hip(
    const int32_t* d_window_index,
    int grid_h,
    int grid_w,
    int N,
    int head_dim,
    float rope_theta,
    uint16_t* d_cos_bf16,
    uint16_t* d_sin_bf16,
    hipStream_t stream)
{
    if (N <= 0 || head_dim <= 0) return;
    const int total = N * (head_dim >> 1);
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(vision_compute_axial_rope_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_window_index, grid_h, grid_w, N, head_dim, rope_theta, d_cos_bf16, d_sin_bf16);
    hip_check_vk(hipGetLastError(), "vision_compute_axial_rope");
}

void vision_bias_rope_bf16_hip(
    uint16_t* d_x,
    const uint16_t* d_bias,
    const uint16_t* d_cos,
    const uint16_t* d_sin,
    int N_chunk,
    int pos_offset,
    int num_heads,
    int head_dim,
    bool apply_rope,
    hipStream_t stream)
{
    if (N_chunk <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const int total_pairs = N_chunk * num_heads * (head_dim >> 1);
    const int blocks = (total_pairs + 255) / 256;
    hipLaunchKernelGGL(vision_bias_rope_bf16_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_x, d_bias, d_cos, d_sin, N_chunk, pos_offset, num_heads, head_dim, apply_rope);
    hip_check_vk(hipGetLastError(), "vision_bias_rope_bf16");
}

void vision_flash_attn_bidir_bf16_hip(
    const uint16_t* d_q,
    const uint16_t* d_k,
    const uint16_t* d_v,
    uint16_t* d_out,
    int q_rows,
    int kv_rows,
    int num_heads,
    int head_dim,
    hipStream_t stream)
{
    if (q_rows <= 0 || kv_rows <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const dim3 grid((q_rows + 7) / 8, num_heads);
    if (head_dim <= 96) {
        hipLaunchKernelGGL(vision_flash_attn_bidir_bf16_kernel<96>, grid, dim3(256), 0, stream,
                           d_q, d_k, d_v, d_out, q_rows, kv_rows, num_heads, head_dim);
    } else if (head_dim <= 128) {
        hipLaunchKernelGGL(vision_flash_attn_bidir_bf16_kernel<128>, grid, dim3(256), 0, stream,
                           d_q, d_k, d_v, d_out, q_rows, kv_rows, num_heads, head_dim);
    } else {
        throw std::invalid_argument("vision_flash_attn_bidir_bf16_hip: head_dim > 128 unsupported");
    }
    hip_check_vk(hipGetLastError(), "vision_flash_attn_bidir_bf16");
}

void vision_bias_residual_bf16_hip(
    uint16_t* d_residual,
    const uint16_t* d_proj,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    const size_t total = static_cast<size_t>(N) * D;
    const int blocks = static_cast<int>((total + 255) / 256);
    hipLaunchKernelGGL(vision_bias_residual_bf16_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_residual, d_proj, d_bias, total, D);
    hip_check_vk(hipGetLastError(), "vision_bias_residual_bf16");
}

void vision_bias_gelu_exact_bf16_hip(
    uint16_t* d_x,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    const size_t total = static_cast<size_t>(N) * D;
    const int blocks = static_cast<int>((total + 255) / 256);
    hipLaunchKernelGGL(vision_bias_gelu_exact_bf16_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_x, d_bias, total, D);
    hip_check_vk(hipGetLastError(), "vision_bias_gelu_exact_bf16");
}

void vision_pixel_shuffle_bf16_hip(
    const uint16_t* d_in,
    uint16_t* d_out,
    int grid_h,
    int grid_w,
    int D,
    int tok_offset,
    int tok_count,
    hipStream_t stream)
{
    if (tok_count <= 0 || D <= 0) return;
    hipLaunchKernelGGL(vision_pixel_shuffle_bf16_kernel, dim3(tok_count), dim3(256), 0, stream,
                       d_in, d_out, grid_h, grid_w, D, tok_offset, tok_count);
    hip_check_vk(hipGetLastError(), "vision_pixel_shuffle_bf16");
}

} // namespace glimmer::vision_kernels
