#pragma once

#include "fitq_loader.hpp"
#include "glimmer_model.hpp"
#include "kernels_dflash2.cuh"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

class PrefixCache;

struct DFlash2Config {
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 5;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    int block_size = 16;
    int mask_token_id = 201818;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::array<int, 5> target_layer_ids = {1, 13, 25, 37, 49};
};

struct DFlash2LayerWeights {
    GpuExactTensor input_layernorm;
    GpuExactTensor post_attention_layernorm;
    GpuExactTensor q_norm;
    GpuExactTensor k_norm;
    GpuExactTensor attention_conv_base_kernel; // [2, 2, 6656] BF16
    GpuExactTensor mlp_conv_base_kernel;       // [2, 2, 6656] BF16

    GpuFitqMatrix attention_conv_proj;         // [1664, 6656] t4
    GpuFitqMatrix mlp_conv_proj;               // [1664, 6656] t4
    GpuFitqMatrix q_proj;                      // [4096, 6656] t4
    GpuFitqMatrix k_proj;                      // [1024, 6656] t4
    GpuFitqMatrix v_proj;                      // [1024, 6656] t4
    GpuFitqMatrix o_proj;                      // [6656, 4096] t4
    GpuFitqMatrix mlp_gate_proj;               // [19968, 6656] t4
    GpuFitqMatrix mlp_up_proj;                 // [19968, 6656] t4
    GpuFitqMatrix mlp_down_proj;               // [6656, 19968] t4
};

struct SamplingParams {
    float temperature = 0.0f; // 0.0 = greedy
    float top_p = 0.95f;
    int top_k = 64;
    uint64_t seed = 42;
};

struct PendingImageSpan {
    int start_pos = 0;
    int num_tokens = 0;
    // Invoked lazily ONLY if [start_pos, start_pos + num_tokens) is NOT fully covered by PrefixCache hit!
    std::function<const uint16_t*()> resolve_embeds;
};

struct SpeculativeStats {
    int total_tokens = 0;
    int total_steps = 0;
    int total_accepted_draft = 0;
    double elapsed_ms = 0.0;
    double prefill_ms = 0.0;
    double cache_restore_ms = 0.0;
    int cached_tokens = 0;
    int cache_tier = 0; // 0=cold, 1=tier0, 2=tier1, 3=tier2
    bool aborted = false;
    double avg_accept_len() const { return total_steps > 0 ? static_cast<double>(total_tokens) / total_steps : 0.0; }
    double tok_per_sec() const { return elapsed_ms > 0.0 ? (total_tokens * 1000.0 / elapsed_ms) : 0.0; }
};

class DFlash2Runner {
public:
    static constexpr int kRingSize = 2048 + 16; // 2064 slots for drafter 5-layer SWA ring (writes <= 16/step)
    static constexpr int kMaxCtxChunk = 16;

    DFlash2Runner() = default;
    ~DFlash2Runner();
    DFlash2Runner(const DFlash2Runner&) = delete;
    DFlash2Runner& operator=(const DFlash2Runner&) = delete;

    // Load drafter.fitq, verify pairing against target GlimmerModel, upload t4 + norms to VRAM.
    // Keeps [202048, 256] BF16 codebooks host-mmap'd (0 GiB VRAM, < 20us lookup for 16 candidates!).
    void load(const std::string& drafter_dir, const GlimmerModel& target, bool verify_payload = false);
    void release();
    void reset_cache();

    const DFlash2Config& config() const { return cfg_; }
    size_t weights_vram_bytes() const { return weights_vram_bytes_; }
    size_t cache_vram_bytes() const { return cache_vram_bytes_; }
    bool is_loaded() const { return d_kv_k_ring_ != nullptr; }
    uint16_t* kv_k_ring_ptr() const { return d_kv_k_ring_; }
    uint16_t* kv_v_ring_ptr() const { return d_kv_v_ring_; }

    // Unit test helper: run fc + hidden_norm + selector_hidden_projection on [M, 5*D] taps
    // to verify parity with golden_oracle/quantized_fitq_tensors.safetensors (dflash2_t4.*)!
    void run_fc_and_selector_proj_test(
        const uint16_t* d_taps_5_m_d, int M,
        std::vector<float>& out_fc_before_norm,
        std::vector<float>& out_hidden_norm,
        std::vector<float>& out_selector_last,
        hipStream_t stream = nullptr);

    // Ingest newly accepted main-model 5-tap states [5, tap_stride, 6656] (first n_ctx tokens)
    // starting at ctx_start_pos into drafter's 5-layer SWA KV ring!
    void ingest_context_taps(
        const uint16_t* d_taps, int tap_stride, int n_ctx, int ctx_start_pos, hipStream_t stream = nullptr);

    // Run 1 DFlash-2 draft step (hipGraph-accelerated 5-layer diffusion + lm_head + CandidateSelector)
    // Produces 15 draft tokens and optional normalized top-16 draft probabilities for stochastic rejection.
    struct DraftProposal {
        std::array<int32_t, 15> draft_ids{};
        // For stochastic rejection sampling: top-16 support ids & probs per position [15][16]
        std::array<std::array<int32_t, 16>, 15> cand_ids{};
        std::array<std::array<float, 16>, 15> cand_probs{};
        std::array<float, 15> chosen_prob{};
    };

    void draft_step(
        GlimmerModel& target,
        int32_t anchor_token_id,
        int draft_pos,
        const SamplingParams& sp,
        uint64_t& rng_state,
        DraftProposal& out,
        hipStream_t stream = nullptr);

    // Complete generation loop (either pure AR or DFlash-2 speculative decoding!)
    // Callback `on_token(token_id)` returns false to stop early.
    // Optional `prefix_cache` enables Tier-0 in-VRAM LCP + Tier-1 Host-RAM dual-anchor SWA snapshots.
    // Optional `should_abort` is polled between prefill chunks/layers and decode steps (< 100 ms abort).
    SpeculativeStats generate(
        GlimmerModel& target,
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        const SamplingParams& sp,
        bool use_speculative,
        const std::vector<int32_t>& stop_token_ids,
        std::vector<int32_t>& generated_ids,
        const std::function<bool(int32_t)>& on_token = nullptr,
        hipStream_t stream = nullptr,
        PrefixCache* prefix_cache = nullptr,
        const std::function<bool()>& should_abort = nullptr,
        const std::vector<PendingImageSpan>* pending_images = nullptr);

private:
    DFlash2Config cfg_;
    FitqFile fitq_;
    std::unordered_map<std::string, uint32_t*> sign_pool_;
    GpuArena weight_arena_;

    GpuFitqMatrix fc_;
    GpuExactTensor hidden_norm_;
    std::vector<DFlash2LayerWeights> layers_;
    GpuExactTensor final_norm_;
    GpuFitqMatrix selector_hidden_proj_;

    // Host mmap views of bit-exact BF16 codebooks [202048, 256] (0 GiB VRAM!)
    const uint16_t* h_pred_codebook_ = nullptr;
    const uint16_t* h_succ_codebook_ = nullptr;

    // Drafter 5-layer SWA KV ring + static workspace (single contiguous GpuArena, 0 fragmentation!)
    GpuArena workspace_arena_;
    uint16_t* d_kv_k_ring_ = nullptr;
    uint16_t* d_kv_v_ring_ = nullptr;

    // Drafter static GPU workspace
    uint16_t* h_noise_pinned_ = nullptr;   // [16, 6656]
    int32_t* h_draft_pos_pinned_ = nullptr; // [1] pinned host slot for async draft_pos H2D
    uint16_t* d_ctx_cat_ = nullptr;        // [kMaxCtxChunk, 33280]
    uint16_t* d_ctx_hid_ = nullptr;        // [kMaxCtxChunk, 6656]
    uint16_t* d_ctx_k_ = nullptr;          // [kMaxCtxChunk, 1024]
    uint16_t* d_ctx_v_ = nullptr;          // [kMaxCtxChunk, 1024]

    uint16_t* d_h_ = nullptr;              // [16, 6656]
    uint16_t* d_norm_ = nullptr;           // [16, 6656]
    uint16_t* d_conv_k_ = nullptr;         // [16, 1664]
    uint16_t* d_conv_io_ = nullptr;        // [16, 6656]
    uint16_t* d_q_ = nullptr;              // [16, 4096]
    uint16_t* d_k_noise_ = nullptr;        // [16, 1024]
    uint16_t* d_v_noise_ = nullptr;        // [16, 1024]
    uint16_t* d_attn_out_ = nullptr;       // [16, 4096]
    uint16_t* d_proj_out_ = nullptr;       // [16, 6656]
    uint16_t* d_mlp_gate_ = nullptr;       // [16, 19968]
    uint16_t* d_mlp_up_ = nullptr;         // [16, 19968]
    float* d_sel_proj_ = nullptr;          // [15, 256] FP32

    int8_t* d_act_a_ = nullptr;            // [kMaxCtxChunk, 33280]
    float* d_act_scale_ = nullptr;         // [kMaxCtxChunk]
    int32_t* d_act_sum_a_ = nullptr;       // [kMaxCtxChunk]
    float* d_act_scratch_ = nullptr;       // [kMaxCtxChunk, 33280]

    int32_t* d_top16_ids_ = nullptr;       // [15, 16]
    float* d_top16_vals_ = nullptr;        // [15, 16]
    int32_t* d_draft_pos_ = nullptr;       // [1]

    // Captured hipGraph for the fixed 16-token 5-layer diffusion + lm_head + top16 + selector_proj!
    bool draft_graph_valid_ = false;
    hipGraph_t draft_graph_ = nullptr;
    hipGraphExec_t draft_graph_exec_ = nullptr;

    size_t weights_vram_bytes_ = 0;
    size_t cache_vram_bytes_ = 0;

    void allocate_workspace();
    void release_workspace();
    void invalidate_draft_graph();
    void run_draft_backbone_gpu(GlimmerModel& target, const int32_t* d_pos_ptr, hipStream_t stream);
};

} // namespace glimmer
