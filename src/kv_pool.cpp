#include "kv_pool.hpp"

#include <algorithm>
#include <stdexcept>

namespace glimmer {

namespace {
inline void hip_check_kv(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HybridKvPool HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}
} // namespace

std::string kv_mode_to_string(KvMode m) {
    switch (m) {
        case KvMode::BF16: return "bf16";
        case KvMode::Q8: return "q8";
        case KvMode::Q4: return "q4";
        case KvMode::Q4_TIERED: return "q4-tiered";
    }
    return "unknown";
}

KvMode kv_mode_from_string(const std::string& s) {
    if (s == "bf16") return KvMode::BF16;
    if (s == "q8") return KvMode::Q8;
    if (s == "q4") return KvMode::Q4;
    if (s == "q4-tiered" || s == "q4_tiered") return KvMode::Q4_TIERED;
    throw std::runtime_error("Unknown KV mode: " + s);
}

HybridKvPool::~HybridKvPool() {
    release_all();
}

void HybridKvPool::allocate_local_if_needed() {
    if (d_local_k_ != nullptr) return;
    size_t elems_per_kv = static_cast<size_t>(kNumLocalLayers) * kLocalRingSize * kNumKvHeads * kHeadDim;
    size_t bytes = elems_per_kv * sizeof(uint16_t);
    hip_check_kv(hipMalloc(&d_local_k_, bytes), "hipMalloc(local_k)");
    hip_check_kv(hipMalloc(&d_local_v_, bytes), "hipMalloc(local_v)");
    hip_check_kv(hipMemset(d_local_k_, 0, bytes), "hipMemset(local_k)");
    hip_check_kv(hipMemset(d_local_v_, 0, bytes), "hipMemset(local_v)");
    local_vram_bytes_ = 2 * bytes;
}

void HybridKvPool::release_global() {
    if (d_global_k_)  { (void)hipFree(d_global_k_);  d_global_k_ = nullptr; }
    if (d_global_v_)  { (void)hipFree(d_global_v_);  d_global_v_ = nullptr; }
    if (d_global_ks_) { (void)hipFree(d_global_ks_); d_global_ks_ = nullptr; }
    if (d_global_vs_) { (void)hipFree(d_global_vs_); d_global_vs_ = nullptr; }
    if (h_global_k_)  { (void)hipHostFree(h_global_k_);  h_global_k_ = nullptr; }
    if (h_global_v_)  { (void)hipHostFree(h_global_v_);  h_global_v_ = nullptr; }
    if (h_global_ks_) { (void)hipHostFree(h_global_ks_); h_global_ks_ = nullptr; }
    if (h_global_vs_) { (void)hipHostFree(h_global_vs_); h_global_vs_ = nullptr; }
    global_vram_bytes_ = 0;
    host_pinned_bytes_ = 0;
}

void HybridKvPool::release_all() {
    release_global();
    if (d_local_k_) { (void)hipFree(d_local_k_); d_local_k_ = nullptr; }
    if (d_local_v_) { (void)hipFree(d_local_v_); d_local_v_ = nullptr; }
    local_vram_bytes_ = 0;
    max_ctx_ = 0;
    vram_cap_ = 0;
    seq_len_ = 0;
}

void HybridKvPool::configure(KvMode mode, int max_ctx, int vram_cap) {
    if (max_ctx <= 0) throw std::runtime_error("HybridKvPool: max_ctx must be > 0");
    allocate_local_if_needed();
    release_global();

    mode_ = mode;
    max_ctx_ = max_ctx;
    seq_len_ = 0;

    if (mode == KvMode::Q4_TIERED) {
        if (vram_cap <= 0) vram_cap = std::min(max_ctx, 458752); // 448K tokens (~1.60 GiB VRAM)
        vram_cap_ = std::min(max_ctx, vram_cap);
    } else {
        vram_cap_ = max_ctx;
    }

    size_t v_tok = static_cast<size_t>(vram_cap_);
    size_t h_tok = static_cast<size_t>(max_ctx_ - vram_cap_);

    if (mode == KvMode::BF16) {
        size_t bytes = static_cast<size_t>(kNumGlobalLayers) * v_tok * kNumKvHeads * kHeadDim * sizeof(uint16_t);
        hip_check_kv(hipMalloc(&d_global_k_, bytes), "hipMalloc(global_k_bf16)");
        hip_check_kv(hipMalloc(&d_global_v_, bytes), "hipMalloc(global_v_bf16)");
        global_vram_bytes_ = 2 * bytes;
    } else if (mode == KvMode::Q8) {
        size_t d_bytes = static_cast<size_t>(kNumGlobalLayers) * v_tok * kNumKvHeads * kHeadDim * sizeof(int8_t);
        size_t s_bytes = static_cast<size_t>(kNumGlobalLayers) * v_tok * kNumKvHeads * kGroupsPerHead * sizeof(uint16_t);
        hip_check_kv(hipMalloc(&d_global_k_, d_bytes), "hipMalloc(global_k_q8)");
        hip_check_kv(hipMalloc(&d_global_v_, d_bytes), "hipMalloc(global_v_q8)");
        hip_check_kv(hipMalloc(&d_global_ks_, s_bytes), "hipMalloc(global_ks_q8)");
        hip_check_kv(hipMalloc(&d_global_vs_, s_bytes), "hipMalloc(global_vs_q8)");
        global_vram_bytes_ = 2 * (d_bytes + s_bytes);
    } else {
        // Q4 or Q4_TIERED: 64 packed bytes + 4 fp16 scales per 128-dim head = 72 B/head -> 3,744 B/tok across 13 layers
        size_t d_bytes_v = static_cast<size_t>(kNumGlobalLayers) * v_tok * kNumKvHeads * (kHeadDim / 2);
        size_t s_bytes_v = static_cast<size_t>(kNumGlobalLayers) * v_tok * kNumKvHeads * kGroupsPerHead * sizeof(uint16_t);
        hip_check_kv(hipMalloc(&d_global_k_, d_bytes_v), "hipMalloc(global_k_q4)");
        hip_check_kv(hipMalloc(&d_global_v_, d_bytes_v), "hipMalloc(global_v_q4)");
        hip_check_kv(hipMalloc(&d_global_ks_, s_bytes_v), "hipMalloc(global_ks_q4)");
        hip_check_kv(hipMalloc(&d_global_vs_, s_bytes_v), "hipMalloc(global_vs_q4)");
        global_vram_bytes_ = 2 * (d_bytes_v + s_bytes_v);

        if (h_tok > 0) {
            size_t d_bytes_h = static_cast<size_t>(kNumGlobalLayers) * h_tok * kNumKvHeads * (kHeadDim / 2);
            size_t s_bytes_h = static_cast<size_t>(kNumGlobalLayers) * h_tok * kNumKvHeads * kGroupsPerHead * sizeof(uint16_t);
            unsigned int flags = hipHostMallocMapped;
            hip_check_kv(hipHostMalloc(&h_global_k_, d_bytes_h, flags), "hipHostMalloc(global_k_q4)");
            hip_check_kv(hipHostMalloc(&h_global_v_, d_bytes_h, flags), "hipHostMalloc(global_v_q4)");
            hip_check_kv(hipHostMalloc(&h_global_ks_, s_bytes_h, flags), "hipHostMalloc(global_ks_q4)");
            hip_check_kv(hipHostMalloc(&h_global_vs_, s_bytes_h, flags), "hipHostMalloc(global_vs_q4)");
            host_pinned_bytes_ = 2 * (d_bytes_h + s_bytes_h);
        }
    }
}

KvLayerView HybridKvPool::layer_view(int layer_idx) const {
    KvLayerView v;
    v.sliding_window = kSlidingWindow;
    v.num_kv_heads = kNumKvHeads;
    v.head_dim = kHeadDim;
    v.global_mode = mode_;
    v.max_ctx = max_ctx_;
    v.vram_cap = vram_cap_;

    if (is_local_layer(layer_idx)) {
        v.is_local = true;
        v.ring_size = kLocalRingSize;
        int li = local_index(layer_idx);
        size_t stride = static_cast<size_t>(kLocalRingSize) * kNumKvHeads * kHeadDim;
        v.k_local = d_local_k_ + static_cast<size_t>(li) * stride;
        v.v_local = d_local_v_ + static_cast<size_t>(li) * stride;
    } else {
        v.is_local = false;
        int gi = global_index(layer_idx);
        size_t v_tok = static_cast<size_t>(vram_cap_);
        size_t h_tok = static_cast<size_t>(max_ctx_ - vram_cap_);
        size_t s_stride_v = v_tok * kNumKvHeads * kGroupsPerHead;
        size_t s_stride_h = h_tok * kNumKvHeads * kGroupsPerHead;

        if (mode_ == KvMode::BF16) {
            size_t d_stride = v_tok * kNumKvHeads * kHeadDim * sizeof(uint16_t);
            v.k_vram = static_cast<uint8_t*>(d_global_k_) + static_cast<size_t>(gi) * d_stride;
            v.v_vram = static_cast<uint8_t*>(d_global_v_) + static_cast<size_t>(gi) * d_stride;
        } else if (mode_ == KvMode::Q8) {
            size_t d_stride = v_tok * kNumKvHeads * kHeadDim;
            v.k_vram = static_cast<uint8_t*>(d_global_k_) + static_cast<size_t>(gi) * d_stride;
            v.v_vram = static_cast<uint8_t*>(d_global_v_) + static_cast<size_t>(gi) * d_stride;
            v.k_scale_vram = d_global_ks_ + static_cast<size_t>(gi) * s_stride_v;
            v.v_scale_vram = d_global_vs_ + static_cast<size_t>(gi) * s_stride_v;
        } else {
            size_t d_stride_v = v_tok * kNumKvHeads * (kHeadDim / 2);
            v.k_vram = static_cast<uint8_t*>(d_global_k_) + static_cast<size_t>(gi) * d_stride_v;
            v.v_vram = static_cast<uint8_t*>(d_global_v_) + static_cast<size_t>(gi) * d_stride_v;
            v.k_scale_vram = d_global_ks_ + static_cast<size_t>(gi) * s_stride_v;
            v.v_scale_vram = d_global_vs_ + static_cast<size_t>(gi) * s_stride_v;
            if (h_tok > 0) {
                size_t d_stride_h = h_tok * kNumKvHeads * (kHeadDim / 2);
                v.k_host = static_cast<uint8_t*>(h_global_k_) + static_cast<size_t>(gi) * d_stride_h;
                v.v_host = static_cast<uint8_t*>(h_global_v_) + static_cast<size_t>(gi) * d_stride_h;
                v.k_scale_host = h_global_ks_ + static_cast<size_t>(gi) * s_stride_h;
                v.v_scale_host = h_global_vs_ + static_cast<size_t>(gi) * s_stride_h;
            }
        }
    }
    return v;
}

} // namespace glimmer
