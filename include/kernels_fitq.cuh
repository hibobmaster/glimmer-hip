#pragma once

#include "fitq_loader.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace glimmer {

// Pre-quantized rotated activation buffer (reused across dynamic sign_in input groups!)
struct QuantizedActA8 {
    int8_t* d_a = nullptr;       // [M, K]
    float* d_scale = nullptr;    // [M]  (= amax / 127.0f)
    int32_t* d_sum_a = nullptr;  // [M]  (= sum_j a[m, j])
    int M = 0;
    int K = 0;
};

// Unit test helper: asymmetric 16x16 WMMA iu8 lane-mapping verification on gfx1201
void test_wmma_iu8_16x16_gpu(
    const int8_t* d_A,    // [16, 16] row-major (signed int8)
    const uint8_t* d_B,   // [16, 16] row-major (unsigned uint8, B^T so C = A * B^T)
    int32_t* d_C,         // [16, 16] row-major output
    bool b_is_signed,
    hipStream_t stream = nullptr);

// Unit test helper: verify Wave32 register-level DPP + permlanex16 128-pt FWHT
void test_wave32_fwht_reg_gpu(
    const float* d_in,
    float* d_out,
    int rot_b,
    hipStream_t stream = nullptr);

// Decode a [rows_out, cols_out] top-left rotated-basis tile region directly on GPU (for unit tests)
void fitq_decode_rotated_tiles_gpu(
    const GpuFitqMatrix& mat,
    float* d_out_rot, // [N_blk, K_blk]
    int N_blk,
    int K_blk,
    hipStream_t stream = nullptr);

// Online input rotation R_in(x) + per-token global-K INT8 quantization + exact sum_a reduction
// d_scratch_rot must have at least M * K floats when K > 8192 (can be nullptr when K <= 8192).
void fwht_quant_act_bf16_hip(
    const uint16_t* d_x_bf16,
    const uint32_t* d_in_signs, // nullptr if rot_in == 1
    int M,
    int K,
    int rot_in,
    int8_t* d_a_out,
    float* d_scale_out,
    int32_t* d_sum_a_out,
    float* d_scratch_rot,
    hipStream_t stream = nullptr);

void fwht_quant_act_f32_hip(
    const float* d_x_f32,
    const uint32_t* d_in_signs,
    int M,
    int K,
    int rot_in,
    int8_t* d_a_out,
    float* d_scale_out,
    int32_t* d_sum_a_out,
    float* d_scratch_rot,
    hipStream_t stream = nullptr);

// Optional Split-K int32 scratch buffer (aliases idle workspace memory, 0 extra VRAM)
struct FitqSplitScratch {
    int32_t* d_buf = nullptr;
    size_t max_ints = 0;

    // Optional contiguous aliased prefill scratch for hipBLASLt INT8 TN (0 extra VRAM):
    // partitioned into unpacked W_i8 + output C_i32 + hipBLASLt workspace during layers 0..51.
    void* d_prefill_slab = nullptr;
    size_t prefill_slab_bytes = 0;
};

// Warm up hipBLASLt handle & gfx1201 INT8 catalog once at startup (avoids TTFT spike)
void fitq_hipblaslt_warmup(hipStream_t stream = nullptr);

// Return the shared hipblasLtHandle_t (owned by kernels_fitq) so vision avoids +164 MiB duplicate context!
void* fitq_get_hipblaslt_handle();

// Fused FITQ A8 Matrix-Vector multiply (M == 1) using RDNA4 sudot4 + register-level DPP inverse FWHT
// Output can be BF16 (d_y_bf16 != nullptr) or FP32 (d_y_f32 != nullptr).
void fitq_gemv_a8_hip(
    const GpuFitqMatrix& mat,
    const int8_t* d_a,       // [K]
    const float* d_scale,    // [1]
    const int32_t* d_sum_a,  // [1]
    uint16_t* d_y_bf16,      // [N] or nullptr
    float* d_y_f32,          // [N] or nullptr
    hipStream_t stream = nullptr,
    const FitqSplitScratch* split = nullptr);

// Fused FITQ A8 Matrix-Matrix multiply (M >= 1) using RDNA4 WMMA iu8_16x16x16 + inverse FWHT
// Supports any M >= 1 (pads internally to 16-row WMMA tiles, writes only valid M rows).
void fitq_gemm_wmma_a8_hip(
    const GpuFitqMatrix& mat,
    const int8_t* d_a,       // [M, K]
    const float* d_scale,    // [M]
    const int32_t* d_sum_a,  // [M]
    int M,
    uint16_t* d_y_bf16,      // [M, N] or nullptr
    float* d_y_f32,          // [M, N] or nullptr
    hipStream_t stream = nullptr,
    const FitqSplitScratch* split = nullptr);

// Unified dispatcher: M == 1 -> sudot4 GEMV, M >= 2 -> WMMA IU8 GEMM (with Split-K when under-occupied)
void fitq_linear_a8_hip(
    const GpuFitqMatrix& mat,
    const QuantizedActA8& act,
    uint16_t* d_y_bf16,
    float* d_y_f32,
    hipStream_t stream = nullptr,
    const FitqSplitScratch* split = nullptr);

// Fused sibling dispatcher (up to 4 matrices sharing identical QuantizedActA8, code, K, rot_out).
// Falls back to individual fitq_linear_a8_hip calls if sibling metadata differs.
void fitq_linear_a8_siblings_hip(
    const GpuFitqMatrix* const* mats,
    uint16_t* const* y_bf16s,
    float* const* y_f32s,
    int count,
    const QuantizedActA8& act,
    hipStream_t stream = nullptr,
    const FitqSplitScratch* split = nullptr);

// Prefill fused SwiGLU linear: computes d_gate_inplace[m, n] = bf16(silu(d_gate_inplace[m, n]) * bf16(up(act)[m, n]))
// directly inside hipBLASLt's epilogue (zero d_mlp_up buffer needed for M >= 64!).
// Returns false if hipBLASLt prefill is unavailable/disabled (caller falls back to separate up + swiglu).
bool fitq_linear_a8_swiglu_inplace_hip(
    const GpuFitqMatrix& up_mat,
    const QuantizedActA8& act,
    uint16_t* d_gate_inplace,
    hipStream_t stream = nullptr,
    const FitqSplitScratch* split = nullptr);

// Subset-row FITQ GEMV/GEMM (for DFlash-2 CandidateSelector shortlisted lm_head rows)
void fitq_linear_a8_rows_hip(
    const GpuFitqMatrix& mat,
    const QuantizedActA8& act,
    const int32_t* d_row_ids, // [M, K_cand]
    int K_cand,
    float* d_out_f32,         // [M, K_cand]
    hipStream_t stream = nullptr);

} // namespace glimmer
