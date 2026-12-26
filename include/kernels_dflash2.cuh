#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace glimmer {

// Concatenate 5 tap buffers [5, tap_stride, 6656] -> [n_ctx, 33280] BF16
void concat_5taps_bf16_hip(
    const uint16_t* d_taps, int tap_stride, int n_ctx, int hidden_size,
    uint16_t* d_out_cat, hipStream_t stream = nullptr);

// Grouped Dynamic Causal Convolution (kernel_size=2, group_size=16, block_size=16)
// x: [B_blk, 6656] BF16
// dyn_k: [B_blk, 2 (side), 2 (tap), 416 (groups)] BF16 (from kernel_projection)
// base_k: [2 (side), 2 (tap), 6656] BF16
// side: 0 (pre-sublayer) or 1 (post-sublayer)
void grouped_dynamic_conv_bf16_hip(
    const uint16_t* d_x,
    const uint16_t* d_dyn_k,
    const uint16_t* d_base_k,
    uint16_t* d_out,
    int B_blk,
    int hidden_size,
    int side,
    hipStream_t stream = nullptr);

// Residual add: dst[i] = bf16(dst[i] + add[i])
void residual_add_bf16_hip(
    uint16_t* d_dst, const uint16_t* d_add, int n_elems, hipStream_t stream = nullptr);

// Drafter weighted QK RMSNorm (uncentered, T5-style) + NeoX Half-Split RoPE + optional SWA ring write
// For context KV write: d_q = nullptr, write_to_ring = true, d_k_in/d_v_in [M, 8, 128]
// For noise block: d_q [16, 32, 128] in-place, d_k_in/d_v_in [16, 8, 128] -> d_k_out/d_v_out [16, 8, 128]
void draft_qk_norm_rope_hip(
    uint16_t* d_q,             // [M, 32, 128] or nullptr
    const uint16_t* d_k_in,    // [M, 8, 128]
    const uint16_t* d_v_in,    // [M, 8, 128]
    const uint16_t* d_q_norm,  // [128] BF16
    const uint16_t* d_k_norm,  // [128] BF16
    uint16_t* d_k_out,         // [M, 8, 128] or ring buffer [ring_size, 8, 128]
    uint16_t* d_v_out,         // [M, 8, 128] or ring buffer [ring_size, 8, 128]
    int M,
    int start_pos,
    const int32_t* d_start_pos,
    bool write_to_ring,
    int ring_size,
    float rope_theta,
    float eps,
    hipStream_t stream = nullptr);

// Drafter 32Q / 8KV (GQA-4) Attention:
// 16 query tokens attend causally to cached context [max(0, draft_pos - 2048), draft_pos) in ring
// AND bidirectionally to all 16 noise KV tokens (d_k_noise, d_v_noise)!
void draft_bidir_attn_hip(
    const uint16_t* d_q,        // [16, 32, 128]
    const uint16_t* d_k_ring,   // [ring_size, 8, 128]
    const uint16_t* d_v_ring,   // [ring_size, 8, 128]
    const uint16_t* d_k_noise,  // [16, 8, 128]
    const uint16_t* d_v_noise,  // [16, 8, 128]
    int draft_pos,
    const int32_t* d_draft_pos,
    int ring_size,
    int sliding_window,
    uint16_t* d_out,            // [16, 32, 128]
    hipStream_t stream = nullptr);

// Fast GPU Top-K (K = 16) over [M, vocab_size] FP32 logits (for DFlash-2 CandidateSelector!)
void topk16_f32_hip(
    const float* d_logits, int M, int vocab_size,
    int32_t* d_top_ids, float* d_top_vals, hipStream_t stream = nullptr);

} // namespace glimmer
