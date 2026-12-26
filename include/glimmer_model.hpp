#pragma once

#include "fitq_loader.hpp"
#include "kernels_fitq.cuh"
#include "kernels_glimmer.cuh"
#include "kv_pool.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

struct GlimmerConfig {
    int vocab_size = 202048;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    float rope_theta = 500000.0f;
    float qk_scale_factor = 3.87f;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int pad_token_id = 200018;
    std::array<int, 5> tap_layers = {1, 13, 25, 37, 49};
};

struct GlimmerLayerWeights {
    bool is_local = true;

    GpuExactTensor input_layernorm;
    GpuExactTensor post_attention_layernorm;
    GpuExactTensor pre_feedforward_layernorm;
    GpuExactTensor post_feedforward_layernorm;

    GpuFitqMatrix q_proj;
    GpuFitqMatrix k_proj;
    GpuFitqMatrix v_proj;
    GpuFitqMatrix gate_proj; // attention sigmoid output gate (6656 -> 4096)
    GpuFitqMatrix o_proj;

    GpuFitqMatrix mlp_gate_proj;
    GpuFitqMatrix mlp_up_proj;
    GpuFitqMatrix mlp_down_proj;
};

struct ForwardDebugHooks {
    // Optional host-captured outputs for oracle verification
    bool capture_embed = false;
    bool capture_layer0 = false;
    bool capture_layer3 = false;
    bool capture_taps = false;

    std::vector<float> embed_raw;   // [seq, 6656]
    std::vector<float> embed_out;   // [seq, 6656]
    std::vector<float> layer0_out;  // [seq, 6656]
    std::vector<float> layer3_out;  // [seq, 6656]
    std::vector<float> tap_states;  // [5, seq, 6656]
};

struct MultimodalEmbedSpan {
    int start_pos = 0;                 // Logical sequence start position (right after <|image_start|>)
    int num_tokens = 0;                // Number of <|patch|> tokens
    const uint16_t* embeds_bf16 = nullptr; // Host buffer [num_tokens, hidden_size] BF16 (post perception_emb_norm!)
};

class GlimmerModel {
public:
    static constexpr int kMaxChunk = 512;
    static constexpr int kMaxLogitsM = 16;

    GlimmerModel() = default;
    ~GlimmerModel();
    GlimmerModel(const GlimmerModel&) = delete;
    GlimmerModel& operator=(const GlimmerModel&) = delete;

    // Load model.fitq + config.json from folder (embed_tokens & optional ViT stay host mmap)
    void load(const std::string& model_dir, bool verify_payload = false, bool keep_vision_resident = true);
    void release();

    // Non-owning view of idle activation workspace arena (for zero-extra-VRAM vision encoding before prefill).
    std::pair<uint8_t*, size_t> scratch_arena_view() const {
        return {workspace_arena_.base, workspace_arena_.capacity};
    }

    // Configure (or hot-reconfigure) Hybrid/Tiered KV pool without reloading weights
    void configure_kv(KvMode mode, int max_ctx, int vram_cap = 0);
    void reset_kv() { kv_pool_.reset_seq(); }

    const GlimmerConfig& config() const { return cfg_; }
    const FitqFile& fitq_file() const { return fitq_; }
    HybridKvPool& kv_pool() { return kv_pool_; }
    const HybridKvPool& kv_pool() const { return kv_pool_; }
    const HostInt8RowTable& embed_table() const { return embed_table_; }
    const GpuFitqMatrix& lm_head() const { return lm_head_; }
    hipStream_t default_stream() const { return default_stream_; }
    size_t weights_vram_bytes() const { return weights_vram_bytes_; }
    size_t workspace_vram_bytes() const { return workspace_vram_bytes_; }

    // Lookup raw embeddings on host (without embed_norm) for DFlash-2 noise_embeds!
    void lookup_raw_embeddings_bf16(const int32_t* token_ids, int count, uint16_t* host_out_bf16) const;

    // Run full forward over token_ids[0..n-1] starting at start_pos (chunked by kMaxChunk).
    // If d_tap_out != nullptr, appends [5, n, 6656] BF16 tap states (layout: tap_idx * tap_stride + pos_in_seq * D).
    // If compute_last_logits=true, computes FP32 softcapped logits for the LAST token into d_logits_f32() [vocab_size].
    // If compute_all_logits=true (requires n <= kMaxLogitsM), computes logits for ALL n tokens [n, vocab_size].
    // Returns the number of tokens cleanly completed (equals n_tokens unless should_abort() triggered).
    int forward_tokens(
        const int32_t* token_ids,
        int n_tokens,
        int start_pos,
        bool compute_last_logits = true,
        bool compute_all_logits = false,
        uint16_t* d_tap_out = nullptr,
        int tap_token_stride = 0,
        ForwardDebugHooks* debug = nullptr,
        hipStream_t stream = nullptr,
        const std::function<bool()>& should_abort = nullptr,
        bool* aborted_mid_chunk = nullptr,
        const std::vector<MultimodalEmbedSpan>* mm_spans = nullptr);

    // Fixed-size hipGraph-accelerated forward for M=1 (AR decode) or M=16 (DFlash-2 verify)!
    // Copies embeddings for M tokens, updates d_start_pos, launches captured hipGraph!
    void forward_fixed_graph(
        const int32_t* token_ids,
        int M, // 1 or 16
        int start_pos,
        bool compute_all_logits,
        uint16_t* d_tap_out, // optional [5, M, 6656] (must match captured pointer if non-null)
        hipStream_t stream = nullptr);

    void invalidate_graphs();

    // Accessors for preallocated output buffers
    float* d_logits_f32() { return d_logits_f32_; }
    uint16_t* d_tap_buf() { return d_tap_buf_; } // [5, kMaxLogitsM, 6656]
    int32_t* d_argmax_ids() { return d_argmax_ids_; }

    // Compute lm_head + softcap on arbitrary hidden states [M, 6656] BF16 (used by DFlash-2 drafter!)
    void compute_lm_head_f32(
        const uint16_t* d_hidden_bf16,
        int M,
        float* d_out_logits_f32,
        bool apply_softcap = true,
        hipStream_t stream = nullptr);

    // Compute shortlisted lm_head rows [M, K_cand] + softcap (for DFlash-2 CandidateSelector!)
    void compute_lm_head_rows_f32(
        const uint16_t* d_hidden_bf16,
        int M,
        const int32_t* d_row_ids,
        int K_cand,
        float* d_out_logits_f32,
        bool apply_softcap = true,
        hipStream_t stream = nullptr);

private:
    GlimmerConfig cfg_;
    FitqFile fitq_;
    HostInt8RowTable embed_table_;

    std::vector<GlimmerLayerWeights> layers_;
    GpuExactTensor final_norm_;
    GpuFitqMatrix lm_head_;
    std::unordered_map<std::string, uint32_t*> sign_pool_;
    GpuArena weight_arena_;
    hipStream_t default_stream_ = nullptr;

    HybridKvPool kv_pool_;
    size_t weights_vram_bytes_ = 0;
    size_t workspace_vram_bytes_ = 0;

    // Static GPU activation workspace (single contiguous GpuArena, 0 hipMalloc during inference!)
    GpuArena workspace_arena_;
    uint16_t* h_embed_pinned_ = nullptr; // [kMaxChunk, 6656] pinned host staging
    int32_t* h_start_pos_pinned_ = nullptr; // [1] pinned host slot for async start_pos H2D
    hipEvent_t embed_copy_done_ = nullptr;
    bool embed_copy_pending_ = false;
    hipEvent_t abort_pace_ev_[2] = {nullptr, nullptr};
    uint16_t* d_hidden_ = nullptr;       // [kMaxChunk, 6656]
    uint16_t* d_norm_ = nullptr;         // [kMaxChunk, 6656] (also aliased as d_proj_out_)
    uint16_t* d_q_ = nullptr;            // aliased inside d_mlp_gate_ ([kMaxChunk, 4096])
    uint16_t* d_k_ = nullptr;            // aliased inside d_mlp_gate_ ([kMaxChunk, 256])
    uint16_t* d_v_ = nullptr;            // aliased inside d_mlp_gate_ ([kMaxChunk, 256])
    uint16_t* d_gate_ = nullptr;         // aliased inside d_mlp_gate_ ([kMaxChunk, 4096])
    uint16_t* d_attn_out_ = nullptr;     // aliased inside d_mlp_gate_ ([kMaxChunk, 4096])
    uint16_t* d_proj_out_ = nullptr;     // aliased to d_norm_
    uint16_t* d_mlp_gate_ = nullptr;     // [kMaxChunk, 19968]
    uint16_t* d_mlp_up_ = nullptr;       // aliased at d_mlp_gate_ + 64*19968 for M <= 64

    int8_t* d_act_a_ = nullptr;          // [kMaxChunk, 19968]
    float* d_act_scale_ = nullptr;       // [kMaxChunk]
    int32_t* d_act_sum_a_ = nullptr;     // [kMaxChunk]
    float* d_shared_slab_ = nullptr;     // Contiguous 15.25 MiB slab backing d_logits_f32_ / attn_scratch_ / Split-K / hipBLASLt
    size_t shared_slab_bytes_ = 0;
    float* d_act_scratch_ = nullptr;     // non-owning view inside d_shared_slab_

    float* d_logits_f32_ = nullptr;      // non-owning view inside d_shared_slab_ ([kMaxLogitsM, vocab_size])
    uint16_t* d_tap_buf_ = nullptr;      // [5, kMaxLogitsM, 6656]
    int32_t* d_argmax_ids_ = nullptr;    // [kMaxLogitsM]
    int32_t* d_start_pos_ = nullptr;     // [1] for hipGraph dynamic pos

    AttnSplitScratch attn_scratch_;
    AttnSplitScratch global_prefill_attn_scratch_;

    // Captured hipGraphs for M=1 and M=16
    struct CapturedGraph {
        bool valid = false;
        int M = 0;
        bool all_logits = false;
        uint16_t* tap_ptr = nullptr;
        int kv_bucket = 0; // split count bucket
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
    };
    CapturedGraph graph_m1_;
    CapturedGraph graph_m16_;

    struct AbortPaceState {
        int slot = 0;
        bool prev_pending = false;
    };

    void allocate_workspace();
    void release_workspace();
    // Returns true if all 52 layers completed, or false if aborted mid-chunk via should_abort.
    bool run_layers_gpu(
        int M,
        int start_pos,
        const int32_t* d_start_pos,
        int kv_len_hint,
        bool compute_last_logits,
        bool compute_all_logits,
        uint16_t* d_tap_out,
        int tap_token_offset,
        int tap_token_stride,
        ForwardDebugHooks* debug,
        int debug_token_offset,
        int debug_total_tokens,
        hipStream_t stream,
        const std::function<bool()>& should_abort = nullptr,
        bool skip_embed_norm = false,
        AbortPaceState* pace_state = nullptr);
};

} // namespace glimmer
