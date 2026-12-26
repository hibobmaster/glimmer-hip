#pragma once

#include "kv_pool.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace glimmer {

// 1. Weightless pow RMSNorm (embed_norm, eps=1e-5)
void rmsnorm_weightless_pow_bf16_hip(
    const uint16_t* d_x, uint16_t* d_out, int M, int D, float eps, hipStream_t stream = nullptr);

// 2. Centered RMSNorm: x_norm * (1.0f + w) (input_layernorm & pre_feedforward_layernorm, eps=1e-5)
void rmsnorm_centered_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_out, int M, int D, float eps, hipStream_t stream = nullptr);

// 3. Fused Centered RMSNorm + Residual Add: residual = bf16(residual + rmsnorm_centered(x, w, eps))
//    (post_attention_layernorm & post_feedforward_layernorm, eps=1e-8)
void rmsnorm_centered_residual_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_residual, int M, int D, float eps, hipStream_t stream = nullptr);

// 4. Uncentered Final / Drafter RMSNorm: x_norm * w (model.language_model.norm & DFlash2 norms, eps=1e-5)
//    use_pow=true matches MuseGlimmerRMSNorm (pow(mean(x^2)+eps, -0.5) * w);
//    use_pow=false matches MuseGlimmerAssistantRMSNorm (bf16(x * rsqrt(mean(x^2)+eps)) * w).
void rmsnorm_uncentered_bf16_hip(
    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_out, int M, int D, float eps,
    bool use_pow = true, hipStream_t stream = nullptr);

// 5. Fused QK weightless-pow RMSNorm + Q*3.87 + optional NeoX Half-Split RoPE (local only!)
//    + write K & V directly into HybridKvPool (SWA BF16 ring or Global BF16/Q8/Q4/Q4_TIERED).
//    Supports dynamic device-side d_start_pos (for hipGraph capture!) or host start_pos when d_start_pos == nullptr.
void qk_norm_rope_kv_write_hip(
    uint16_t* d_q,          // [M, 32, 128] in-place
    const uint16_t* d_k_in, // [M, 2, 128]
    const uint16_t* d_v_in, // [M, 2, 128]
    const KvLayerView& kv,
    int M,
    int start_pos,
    const int32_t* d_start_pos, // optional device pointer overriding start_pos
    bool apply_rope,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    hipStream_t stream = nullptr);

// Scratch workspace for Split-K GQA-16 WMMA FlashDecoding
struct AttnSplitScratch {
    static constexpr int kMaxSplits = 32;
    float* d_partial_out = nullptr; // [max_M, 32, kMaxSplits, 128]
    float* d_partial_m = nullptr;   // [max_M, 32, kMaxSplits]
    float* d_partial_l = nullptr;   // [max_M, 32, kMaxSplits]
    int max_M = 0;
    bool owns_mem = false;

    // Optional non-owning alias buffer (e.g. d_logits_f32_, idle during layers 0..51) for prefill Split-K
    float* d_prefill_alias = nullptr;
    size_t prefill_alias_floats = 0;

    void allocate(int max_m);
    void bind_alias(float* d_shared_buf, size_t total_floats, int max_m);
    void release();
};

// 6. GQA-16 Tensor-Core BF16 WMMA FlashDecoding + Fused Sigmoid Output Gate!
//    Computes attn_out[m, h, d] = SDPA(Q, K, V)[m, h, d] * sigmoid(gate[m, h, d])
//    Uses __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 across the 16 Q heads per KV head!
constexpr int kGlobalPrefillBr = 64;

void gqa16_wmma_flash_attn_gated_hip(
    const uint16_t* d_q,       // [M, 32, 128]
    const uint16_t* d_gate,    // [M, 4096] (nullptr to skip sigmoid gate)
    const KvLayerView& kv,
    int M,
    int start_pos,
    const int32_t* d_start_pos, // optional device pointer overriding start_pos (for hipGraph!)
    int max_kv_len_hint,        // upper bound on kv_len (for split count choice during hipGraph)
    uint16_t* d_out,            // [M, 4096]
    AttnSplitScratch& scratch,
    hipStream_t stream = nullptr);

// 7. Fused SwiGLU: out[i] = bf16(silu(gate[i]) * up[i])
void swiglu_bf16_hip(
    const uint16_t* d_gate, const uint16_t* d_up, uint16_t* d_out, int n_elems, hipStream_t stream = nullptr);

// 8. FP32 Logit Multiplier + Softcap: out[i] = 20.0f * tanhf((in[i] * 0.19611613513818404f) / 20.0f)
void logit_softcap_f32_hip(
    float* d_logits, int n_elems, float multiplier, float softcap, hipStream_t stream = nullptr);

// 9. GPU argmax over a float vector (for fast greedy decode / verification)
void argmax_f32_hip(
    const float* d_logits, int M, int vocab_size, int32_t* d_out_ids, hipStream_t stream = nullptr);

} // namespace glimmer
