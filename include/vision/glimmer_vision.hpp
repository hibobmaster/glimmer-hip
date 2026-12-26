#pragma once

#include "fitq_loader.hpp"
#include "vision/image_decoder.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

class GlimmerModel;

struct GlimmerVisionConfig {
    int hidden_size = 1536;
    int intermediate_size = 8960;
    int num_hidden_layers = 50;
    int num_attention_heads = 16;
    int head_dim = 96;
    int patch_size = 14;
    int patch_temporal = 2;
    int merge_size = 2;
    int pos_emb_height = 32;
    int pos_emb_width = 32;
    int max_image_tokens = 4096;
    int out_hidden_size = 6144;
    int projector_hidden_size = 4096;
    int text_hidden_size = 6656;
    float layer_norm_eps = 1e-5f;
    float text_rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    std::vector<bool> is_full_attention; // length 50: true at 3,7,...,47,49
};

struct VisionEncodeStats {
    double total_ms = 0.0;
    double compute_ms = 0.0;
    int num_patches = 0;
    int num_image_tokens = 0;
    size_t peak_transient_vram_bytes = 0;
    double peak_gpu_used_gib = 0.0;
    bool aliased_model_scratch = false;
    bool used_double_buffer = false;
    bool cache_hit = false;
};

struct VisionMetricsSnapshot {
    bool ready = false;
    uint64_t encodes = 0;
    double total_encode_ms = 0.0;
    uint64_t cache_hits = 0;
    size_t cache_entries = 0;
    size_t cache_host_bytes = 0;
};

struct HipBlasLtVisionCtx;

// Zero-Permanent-VRAM Double-Buffered Layer-Streamed 50-Layer int8row ViT-G/14 + Adapter + Projection.
//
// Memory invariants:
//   - init() performs ZERO GPU allocations (0 B permanent VRAM).
//   - Vision weights (809 tensors, 1.79 GiB int8row + exact) remain host-mmap'd inside model.fitq.
//   - During encode(), fixed ~51 MiB working scratch is aliased onto GlimmerModel::workspace_arena_
//     (guaranteed idle before prefill), and only a transient RAII GpuArena holds the active
//     double-buffered layer staging slots (2 x 35.5 MiB for N<=8192, 1 x 35.5 MiB for N>8192)
//     plus [N, 1536] activations -> released immediately when encode() returns!
class GlimmerVisionEncoder {
public:
    static constexpr size_t kMaxCacheEntries = 64;
    static constexpr size_t kMaxCacheBytes = 384ULL * 1024ULL * 1024ULL; // 384 MiB Host RAM LRU (lazy 0 B on text-only)

    GlimmerVisionEncoder();
    ~GlimmerVisionEncoder();
    GlimmerVisionEncoder(const GlimmerVisionEncoder&) = delete;
    GlimmerVisionEncoder& operator=(const GlimmerVisionEncoder&) = delete;

    // Index all 809 model.vision_* records in fitq and load vision_config from config.json.
    // Allocates 0 bytes of GPU VRAM!
    void init(const FitqFile& fitq, const std::string& model_dir, GlimmerModel* host_model = nullptr);
    void release();

    bool is_ready() const { return ready_; }
    const GlimmerVisionConfig& config() const { return cfg_; }
    VisionMetricsSnapshot metrics() const;
    void clear_cache();

    // Run full 50-layer ViT + pixel_shuffle + vision_adapter + vision_projection + perception_emb_norm.
    // Returns [N_img_tokens, 6656] BF16 embeddings on host.
    // Optionally captures post-pixel_shuffle [N_img_tokens, 6144] FP32 output for oracle parity tests.
    std::vector<uint16_t> encode(
        const PreprocessedImage& img,
        VisionEncodeStats* stats = nullptr,
        std::vector<float>* out_vision_tower_f32 = nullptr);

    // Lookup cached BF16 embeddings by key without decoding or encoding (increments cache_hits on hit).
    std::shared_ptr<const std::vector<uint16_t>> lookup_cached(const std::string& cache_key_hex);

    // LRU-cached encode keyed by SHA-256(image_bytes || grid_thw).
    // Returns shared_ptr to immutable host BF16 embedding buffer [N_img_tokens, 6656].
    std::shared_ptr<const std::vector<uint16_t>> encode_or_cached(
        const DecodedImage& dec,
        const GlimmerImagePreprocessConfig& pre_cfg,
        const std::string& cache_key_hex,
        VisionEncodeStats* stats = nullptr);

    std::shared_ptr<const std::vector<uint16_t>> encode_or_cached(
        const PreprocessedImage& img,
        VisionEncodeStats* stats = nullptr);

    // Helper: compute exact MuseGlimmer window_index, cu_window_seqlens, and reverse_indices (merge_size=1)
    static void compute_window_index(
        int grid_h, int grid_w, int window_size, int patch_size,
        std::vector<int32_t>& out_window_index,
        std::vector<int32_t>& out_cu_window_seqlens,
        std::vector<int32_t>& out_reverse_indices);

private:
    struct StageSlice {
        const uint8_t* host_ptr = nullptr;
        size_t nbytes = 0;
        size_t offset = 0; // offset inside packed stage buffer
    };

    struct RecordRef {
        bool is_int8row = false;
        int rows = 0;
        int cols = 0;
        StageSlice data;  // exact BF16 data
        StageSlice u8;    // int8row u8
        StageSlice scale; // int8row fp16 scale
    };

    struct LayerRefs {
        RecordRef norm1_w, norm1_b;
        RecordRef q_w, q_b;
        RecordRef k_w, k_b;
        RecordRef v_w, v_b;
        RecordRef proj_w, proj_b;
        RecordRef norm2_w, norm2_b;
        RecordRef fc1_w, fc1_b;
        RecordRef fc2_w, fc2_b;
        size_t packed_bytes = 0;
    };

    struct CacheEntry {
        std::string key;
        std::shared_ptr<const std::vector<uint16_t>> embeds;
        size_t nbytes = 0;
    };

    void ensure_runtime();
    void pack_stage_to_host(const std::vector<StageSlice*>& slices, uint8_t* dst, size_t cap);
    std::shared_ptr<const std::vector<uint16_t>> lookup_cache_locked(const std::string& key);
    void insert_cache_locked(const std::string& key, std::shared_ptr<const std::vector<uint16_t>> embeds);

    bool ready_ = false;
    GlimmerVisionConfig cfg_{};
    const FitqFile* fitq_ = nullptr;
    GlimmerModel* host_model_ = nullptr;

    RecordRef patch_embed_w_, pos_embed_w_;
    RecordRef ln_pre_w_, ln_pre_b_;
    RecordRef ln_post_w_, ln_post_b_;
    RecordRef adapter_fc1_w_, adapter_fc2_w_, vision_proj_w_;
    std::vector<LayerRefs> layers_;
    size_t stage0_bytes_ = 0;
    size_t max_layer_bytes_ = 0;
    size_t post_stage_bytes_ = 0;

    // Lazy-initialized runtime handles (allocated on first encode())
    std::unique_ptr<HipBlasLtVisionCtx> blas_ctx_;
    hipStream_t compute_stream_ = nullptr;
    hipStream_t dma_stream_ = nullptr;
    hipEvent_t dma_done_[2] = {nullptr, nullptr};
    hipEvent_t compute_done_[2] = {nullptr, nullptr};
    uint8_t* h_stage_[2] = {nullptr, nullptr};
    bool h_stage_pinned_[2] = {false, false};
    size_t h_stage_cap_ = 0;

    // Host-RAM LRU feature cache + telemetry
    mutable std::mutex mu_;
    std::list<CacheEntry> cache_lru_;
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> cache_map_;
    size_t cache_bytes_ = 0;
    uint64_t encodes_ = 0;
    double total_encode_ms_ = 0.0;
    uint64_t cache_hits_ = 0;
};

} // namespace glimmer
