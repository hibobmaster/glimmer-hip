#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>

namespace glimmer {

enum class KvMode : int {
    BF16 = 0,       // Uncompressed BF16 global KV (for exact oracle verification)
    Q8 = 1,         // Group-32 symmetric INT8 + FP16 scale (256K pure VRAM: ~1.73 GiB)
    Q4 = 2,         // Group-32 symmetric INT4 + FP16 scale (512K pure VRAM: ~1.83 GiB)
    Q4_TIERED = 3,  // Group-32 INT4: first vram_cap tokens in VRAM + overflow in pinned host RAM (1M context!)
};

std::string kv_mode_to_string(KvMode m);
KvMode kv_mode_from_string(const std::string& s);

// POD descriptor passed to GPU kernels for a single layer's KV cache
struct KvLayerView {
    bool is_local = true;
    KvMode global_mode = KvMode::Q8;
    int sliding_window = 2048;
    int num_kv_heads = 2;
    int head_dim = 128;

    // Local SWA ring buffer (BF16): [ring_size, num_kv_heads, head_dim]
    // ring_size = sliding_window + kMaxChunk (2176) prevents intra-chunk write/read collisions!
    int ring_size = 2176;
    uint16_t* k_local = nullptr;
    uint16_t* v_local = nullptr;

    // Global VRAM buffers: [vram_cap, num_kv_heads, elem_stride]
    int max_ctx = 0;
    int vram_cap = 0; // tokens stored in GPU VRAM; tokens [vram_cap, max_ctx) live in host pinned memory
    void* k_vram = nullptr;
    void* v_vram = nullptr;
    uint16_t* k_scale_vram = nullptr; // [vram_cap, num_kv_heads, head_dim/32] fp16
    uint16_t* v_scale_vram = nullptr;

    // Global Pinned Host zero-copy overflow buffers (Q4_TIERED only):
    // indexed by (pos - vram_cap)
    void* k_host = nullptr;
    void* v_host = nullptr;
    uint16_t* k_scale_host = nullptr;
    uint16_t* v_scale_host = nullptr;
};

class HybridKvPool {
public:
    static constexpr int kNumLayers = 52;
    static constexpr int kNumLocalLayers = 39;
    static constexpr int kNumGlobalLayers = 13;
    static constexpr int kSlidingWindow = 2048;
    static constexpr int kLocalRingSize = 2048 + 128; // 2176: zero intra-chunk collision up to M=128!
    static constexpr int kNumKvHeads = 2;
    static constexpr int kHeadDim = 128;
    static constexpr int kGroupSize = 32;
    static constexpr int kGroupsPerHead = kHeadDim / kGroupSize; // 4

    HybridKvPool() = default;
    ~HybridKvPool();
    HybridKvPool(const HybridKvPool&) = delete;
    HybridKvPool& operator=(const HybridKvPool&) = delete;

    // Static one-shot allocation (or instant hot reconfiguration via /admin/reconfigure)
    // For Q4_TIERED, vram_cap defaults to 458752 (448K tokens = 1.60 GiB VRAM) when <= 0.
    void configure(KvMode mode, int max_ctx, int vram_cap = 0);
    void release_all();
    void reset_seq() { seq_len_ = 0; }

    KvMode mode() const { return mode_; }
    int max_ctx() const { return max_ctx_; }
    int vram_cap() const { return vram_cap_; }
    int seq_len() const { return seq_len_; }
    void set_seq_len(int n) { seq_len_ = n; }

    size_t local_vram_bytes() const { return local_vram_bytes_; }
    size_t global_vram_bytes() const { return global_vram_bytes_; }
    size_t total_vram_bytes() const { return local_vram_bytes_ + global_vram_bytes_; }
    size_t host_pinned_bytes() const { return host_pinned_bytes_; }

    // Raw pointers to the 39-layer BF16 Local SWA ring pool [39, 2176, 2, 128]
    // for zero-extra-VRAM Tier-1 Host-RAM snapshot/restore.
    uint16_t* local_k_ptr() const { return d_local_k_; }
    uint16_t* local_v_ptr() const { return d_local_v_; }

    // Raw pointers to the 13-layer Global NoPE KV pools ([13, vram_cap, ...] & [13, host_cap, ...])
    // for Tier-2 NVMe SSD block persistence and restore.
    void* global_k_vram_ptr() const { return d_global_k_; }
    void* global_v_vram_ptr() const { return d_global_v_; }
    uint16_t* global_ks_vram_ptr() const { return d_global_ks_; }
    uint16_t* global_vs_vram_ptr() const { return d_global_vs_; }

    void* global_k_host_ptr() const { return h_global_k_; }
    void* global_v_host_ptr() const { return h_global_v_; }
    uint16_t* global_ks_host_ptr() const { return h_global_ks_; }
    uint16_t* global_vs_host_ptr() const { return h_global_vs_; }

    static inline bool is_local_layer(int layer_idx) { return (layer_idx % 4) != 3; }
    static inline int local_index(int layer_idx) { return layer_idx - (layer_idx / 4); }
    static inline int global_index(int layer_idx) { return layer_idx / 4; }

    KvLayerView layer_view(int layer_idx) const;

private:
    KvMode mode_ = KvMode::Q8;
    int max_ctx_ = 0;
    int vram_cap_ = 0;
    int seq_len_ = 0;

    // Local SWA BF16 pool (persistent across global reconfigs)
    uint16_t* d_local_k_ = nullptr; // [39, 2048, 2, 128]
    uint16_t* d_local_v_ = nullptr; // [39, 2048, 2, 128]
    size_t local_vram_bytes_ = 0;

    // Global NoPE pool (reallocated on reconfigure)
    void* d_global_k_ = nullptr;
    void* d_global_v_ = nullptr;
    uint16_t* d_global_ks_ = nullptr;
    uint16_t* d_global_vs_ = nullptr;
    size_t global_vram_bytes_ = 0;

    // Pinned host overflow pool (Q4_TIERED only)
    void* h_global_k_ = nullptr;
    void* h_global_v_ = nullptr;
    uint16_t* h_global_ks_ = nullptr;
    uint16_t* h_global_vs_ = nullptr;
    size_t host_pinned_bytes_ = 0;

    void allocate_local_if_needed();
    void release_global();
};

} // namespace glimmer
