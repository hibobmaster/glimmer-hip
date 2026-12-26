#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace glimmer::vision_kernels {

// Exact int8row dequantization: out = f16_to_f32(scale[r]) * float(int(u8[r, c]) - 128) -> BF16
void dequant_int8row_to_bf16_hip(
    const uint8_t* d_u8,
    const uint16_t* d_scale_f16,
    uint16_t* d_out_bf16,
    int rows,
    int cols,
    hipStream_t stream = nullptr);

// Exact MuseGlimmerVisionPatchEmbedder position embedding interpolation:
//   get_vision_interpolation_indices_and_weights(
//       grid_thw[:, [0, 2, 1]], num_grid_per_side=pos_side,
//       mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")
// Adds interpolated pos_embed in-place to d_hidden [N, D] BF16.
void vision_add_pos_embed_bilinear_zeros_bf16_hip(
    uint16_t* d_hidden,
    const uint16_t* d_pos_table_bf16,
    int N,
    int grid_h,
    int grid_w,
    int pos_side,
    int D,
    hipStream_t stream = nullptr);

// Standard nn.LayerNorm in FP32 accumulation -> BF16 output
void vision_layernorm_bf16_hip(
    const uint16_t* d_in,
    const uint16_t* d_weight,
    const uint16_t* d_bias,
    uint16_t* d_out,
    int N,
    int D,
    float eps = 1e-5f,
    hipStream_t stream = nullptr);

// Gather rows: d_dst[i, :] = d_src[d_indices[i], :]
void vision_gather_rows_bf16_hip(
    const uint16_t* d_src,
    const int32_t* d_indices,
    uint16_t* d_dst,
    int N,
    int D,
    hipStream_t stream = nullptr);

// Precompute 1-indexed flipped Axial 2D RoPE cos/sin tables [N, head_dim/2] BF16
// Matches MuseGlimmerVisionModel:
//   position_ids = position_ids.flip(-1) + 1  (col 0 = w+1, col 1 = h+1)
//   position_ids = position_ids[window_index, :]
void vision_compute_axial_rope_bf16_hip(
    const int32_t* d_window_index,
    int grid_h,
    int grid_w,
    int N,
    int head_dim,
    float rope_theta,
    uint16_t* d_cos_bf16,
    uint16_t* d_sin_bf16,
    hipStream_t stream = nullptr);

// In-place bias add + optional rotate_half Axial 2D RoPE on [N_chunk, num_heads * head_dim] BF16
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
    hipStream_t stream = nullptr);

// Bidirectional FlashAttention (online softmax FP32) over row-major [seq, num_heads * head_dim] BF16.
// Q has q_rows; K/V have kv_rows; output has q_rows.
void vision_flash_attn_bidir_bf16_hip(
    const uint16_t* d_q,
    const uint16_t* d_k,
    const uint16_t* d_v,
    uint16_t* d_out,
    int q_rows,
    int kv_rows,
    int num_heads,
    int head_dim,
    hipStream_t stream = nullptr);

// d_residual[n, d] += d_proj[n, d] + d_bias[d]
void vision_bias_residual_bf16_hip(
    uint16_t* d_residual,
    const uint16_t* d_proj,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream = nullptr);

// In-place exact GELU (erff), adding d_bias[d] first iff d_bias != nullptr.
void vision_bias_gelu_exact_bf16_hip(
    uint16_t* d_x,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream = nullptr);

// Exact MuseGlimmerVisionModel::pixel_shuffle for a slice of merged tokens [tok_offset, tok_offset + tok_count):
//   source patch s in {0..3} at (2*bh + s/2, 2*bw + s%2)
//   d_out[local_m * (4 * D) + d * 4 + s] = d_in[src_patch * D + d]  (channel-first interleave!)
void vision_pixel_shuffle_bf16_hip(
    const uint16_t* d_in,
    uint16_t* d_out,
    int grid_h,
    int grid_w,
    int D,
    int tok_offset,
    int tok_count,
    hipStream_t stream = nullptr);

} // namespace glimmer::vision_kernels
