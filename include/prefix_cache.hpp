#pragma once

#include "glimmer_model.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

class DFlash2Runner;

enum class PrefixCacheTier : int {
    None = 0,  // Cold prefill from pos 0
    Tier0 = 1, // In-VRAM Global LCP + Live VRAM SWA rings (0 ms restore)
    Tier1 = 2, // In-VRAM Global LCP + Host-RAM SWA Ring Snapshot restore (~3 ms PCIe 5.0)
    Tier2 = 3, // NVMe SSD Persistent Content-Addressed Block + SWA Anchor restore
};

inline const char* prefix_cache_tier_name(PrefixCacheTier t) {
    switch (t) {
        case PrefixCacheTier::None:  return "cold";
        case PrefixCacheTier::Tier0: return "tier0";
        case PrefixCacheTier::Tier1: return "tier1";
        case PrefixCacheTier::Tier2: return "tier2";
    }
    return "unknown";
}

enum class SnapshotAnchor : int {
    PromptEnd = 0, // Saved right after prefill (before reasoning generation)
    TurnEnd = 1,   // Saved right after generation finishes
};

struct PrefixCacheLookup {
    PrefixCacheTier tier = PrefixCacheTier::None;
    int hit_tokens = 0;      // Prefix length [0 .. hit_tokens) reused without recompute
    double restore_ms = 0.0; // Restore latency (0.0 for cold / tier0)
    int snapshot_slot = -1;  // Winning Tier-1 slot index (or -1)
};

struct PrefixCacheStats {
    bool enabled = true;
    int max_slots = 16;
    int allocated_slots = 0;
    int active_slots = 0;
    size_t host_bytes_allocated = 0;
    uint64_t tier0_hits = 0;
    uint64_t tier1_hits = 0;
    uint64_t tier2_hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t total_saved_tokens = 0;
    uint64_t total_prompt_tokens = 0;

    // Tier-2 NVMe SSD persistent block cache stats
    bool disk_enabled = false;
    std::string disk_cache_dir;
    uint64_t disk_max_bytes = 0;
    uint64_t disk_bytes_used = 0;
    size_t disk_blocks = 0;
    size_t disk_anchors = 0;
    uint64_t disk_evictions = 0;
    uint64_t disk_blocks_written = 0;
    uint64_t disk_blocks_skipped = 0;

    // Latency accounting (milliseconds)
    double total_tier1_restore_ms = 0.0;
    double total_tier2_restore_ms = 0.0;
    uint64_t save_count = 0;
    double total_save_ms = 0.0;
    uint64_t disk_save_count = 0;
    double total_disk_save_ms = 0.0;
};

// Exact Token-ID Continuity entry for stateful / signed multi-turn protocols
// (POST /v1/responses previous_response_id & POST /v1/messages thinking.signature).
struct TokenContinuityEntry {
    std::string key;
    std::vector<int32_t> token_ids;
    int prompt_len = 0;
    std::string pinned_date;
    uint64_t last_used_tick = 0;
};

// Non-blocking TCP peer disconnect probe using recv(fd, ..., MSG_PEEK | MSG_DONTWAIT).
// Returns true if the remote peer has closed/reset the connection.
bool is_client_disconnected(int fd);

// 3-Tier Zero-Extra-VRAM Hybrid Prefix KV Cache:
// - Tier-0: In-VRAM 13 Global NoPE layers LCP + live VRAM SWA rings (0 ms restore).
// - Tier-1: Lazy-allocated Host-RAM LRU snapshots (78.0 MiB Main SWA + 40.0 MiB Drafter SWA = 118.0 MiB/slot)
//           captured at both prompt_end (pre-reasoning) and turn_end (post-generation).
// - Tier-2: DeepSeek/3FS-style content-addressed NVMe SSD persistent cache:
//           append-only 256-token Global KV blocks (blocks/<hash>.gkv) + atomic SWA manifests (anchors/<hash>.swa),
//           pipelined double-buffered DMA (2 x 4 MiB pinned staging) + POSIX_FADV_DONTNEED.
class PrefixCache {
public:
    static constexpr size_t kMainSwaBytes =
        static_cast<size_t>(HybridKvPool::kNumLocalLayers) *
        HybridKvPool::kSlidingWindow *
        HybridKvPool::kNumKvHeads *
        HybridKvPool::kHeadDim * sizeof(uint16_t) * 2; // 78.0 MiB exact

    static constexpr size_t kDraftSwaBytes =
        static_cast<size_t>(5) * 2048 * 8 * 128 * sizeof(uint16_t) * 2; // 40.0 MiB exact

    static constexpr size_t kTotalSlotBytes = kMainSwaBytes + kDraftSwaBytes; // 118.0 MiB exact

    static constexpr int kDiskBlockTokens = 256;
    static constexpr size_t kStageBufBytes = 4ULL * 1024 * 1024; // 4 MiB per double-buffered staging slot
    static constexpr size_t kMaxContinuityEntries = 1024;

    explicit PrefixCache(int max_slots = 16, bool enabled = true);
    ~PrefixCache();
    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    void configure(int max_slots, bool enabled);
    // Enable & scan (or disable when cache_dir is empty or max_bytes == 0) the Tier-2 NVMe SSD cache.
    void configure_disk_cache(const std::string& cache_dir, uint64_t max_bytes);
    void disable_disk_cache();

    void clear();       // Invalidate in-memory Tier-0/Tier-1 state (preserves allocated buffers & Tier-2 SSD index)
    void invalidate_live_vram(); // Invalidate live VRAM tracking only (preserves Tier-1/Tier-2 snapshots)
    void release_all(); // Invalidate and free all Host-RAM snapshot + staging buffers (does not delete SSD files)

    bool enabled() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return stats_snapshot_.enabled;
    }
    int max_slots() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return stats_snapshot_.max_slots;
    }
    bool disk_enabled() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return stats_snapshot_.disk_enabled;
    }
    std::string disk_cache_dir() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return stats_snapshot_.disk_cache_dir;
    }
    uint64_t disk_max_bytes() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return stats_snapshot_.disk_max_bytes;
    }
    PrefixCacheStats stats() const;

    // Find longest valid prefix reuse point [0 .. hit_tokens) where hit_tokens <= prompt_ids.size() - 1.
    // Evaluates Tier-0, Tier-1, and Tier-2 (choosing longest match; ties prefer Tier-0 > Tier-1 > Tier-2).
    // On Tier-1/Tier-2 hit, DMA-restores the needed KV state into VRAM (and promotes Tier-2 into Tier-1).
    PrefixCacheLookup prepare_prefix(
        GlimmerModel& target,
        DFlash2Runner* drafter,
        const std::vector<int32_t>& prompt_ids,
        bool need_drafter,
        hipStream_t stream = nullptr);

    // Record clean active state in VRAM after prefill or generation.
    void commit_active_state(
        const std::vector<int32_t>& tokens,
        int dirty_main_end,
        bool drafter_synced,
        int drafter_len);

    // Record partially completed state after an aborted prefill or generation.
    // Preserves Global KV prefix [0 .. clean_prefix_len) and existing Tier-1/Tier-2 snapshots.
    void notify_aborted(
        const std::vector<int32_t>& partial_tokens,
        int clean_prefix_len,
        int dirty_main_end,
        bool drafter_synced,
        int drafter_len);

    // Capture a Tier-1 Host-RAM SWA Ring snapshot and (when Tier-2 enabled) persist delta Global KV blocks
    // + atomic SWA anchor manifest to NVMe SSD.
    // Returns D2H/save latency in milliseconds (0.0 if skipped).
    double save_snapshot(
        const GlimmerModel& target,
        const DFlash2Runner* drafter,
        const std::vector<int32_t>& tokens,
        bool drafter_synced,
        SnapshotAnchor anchor,
        hipStream_t stream = nullptr);

    const std::vector<int32_t>& active_tokens() const { return active_tokens_; }
    int active_dirty_main_end() const { return dirty_main_end_; }

    // Inspection helpers for session-pinned date preservation across midnight rollover
    std::vector<std::vector<int32_t>> cached_prefix_heads(size_t max_tokens = 64) const;
    int best_lcp_any_tier(const std::vector<int32_t>& prompt_ids) const;

    // Exact Token-ID Continuity Registry (for previous_response_id & thinking.signature)
    void register_token_sequence(
        const std::string& key,
        std::vector<int32_t> token_ids,
        int prompt_len = 0,
        std::string pinned_date = "");
    std::string register_signed_tokens(
        const std::vector<int32_t>& token_ids,
        int prompt_len = 0,
        std::string pinned_date = "");
    bool lookup_token_sequence(const std::string& key, TokenContinuityEntry& out);
    bool has_token_sequence(const std::string& key) const;
    void clear_token_continuity();
    size_t token_continuity_size() const { return continuity_entries_.size(); }

    // Splice exact prior committed token IDs with newly encoded delta tokens (optional boundary token e.g. <|eot|>).
    static std::vector<int32_t> splice_continuation_tokens(
        const std::vector<int32_t>& prior_tokens,
        const std::vector<int32_t>& delta_tokens,
        int32_t boundary_token = -1);

private:
    struct Hash128 {
        uint64_t lo = 0;
        uint64_t hi = 0;
        bool operator==(const Hash128& o) const { return lo == o.lo && hi == o.hi; }
        bool operator!=(const Hash128& o) const { return !(*this == o); }
    };

    struct SwaSnapshotSlot {
        bool occupied = false;
        SnapshotAnchor anchor = SnapshotAnchor::PromptEnd;
        uint64_t last_used_tick = 0;
        uint64_t prefix_hash = 0;
        std::vector<int32_t> tokens;
        int seq_len = 0;   // S
        int win_start = 0; // max(0, S - 2048)
        int win_len = 0;   // S - win_start (<= 2048)
        bool has_drafter = false;

        // Lazy-allocated Host RAM buffers (pinned via hipHostMalloc when available, else aligned malloc)
        uint16_t* h_main_k = nullptr;  // [39, 2048, 2, 128] = 39.0 MiB
        uint16_t* h_main_v = nullptr;  // [39, 2048, 2, 128] = 39.0 MiB
        bool main_k_pinned = false;
        bool main_v_pinned = false;

        uint16_t* h_draft_k = nullptr; // [5, 2048, 8, 128] = 20.0 MiB
        uint16_t* h_draft_v = nullptr; // [5, 2048, 8, 128] = 20.0 MiB
        bool draft_k_pinned = false;
        bool draft_v_pinned = false;

        void ensure_main_alloc();
        void ensure_draft_alloc();
        void release();
        size_t allocated_bytes() const;
    };

    struct DiskBlockEntry {
        std::string hash_hex;
        uint64_t file_bytes = 0;
        uint32_t ref_count = 0;
    };

    struct DiskAnchorEntry {
        std::string hash_hex;
        std::string file_path;
        std::string weights_sha256;
        uint32_t kv_format = 0;
        int seq_len = 0;
        int win_start = 0;
        int win_len = 0;
        bool has_drafter = false;
        SnapshotAnchor anchor = SnapshotAnchor::PromptEnd;
        uint64_t file_bytes = 0;
        uint64_t last_used_tick = 0;
        uint64_t last_used_ns = 0;

        uint64_t tail_offset = 0;
        uint32_t tail_tokens = 0;
        uint32_t tail_kv_bytes = 0;
        uint64_t main_swa_offset = 0;
        uint64_t main_swa_bytes = 0;
        uint64_t draft_swa_offset = 0;
        uint64_t draft_swa_bytes = 0;
        uint64_t tail_checksum = 0;
        uint64_t main_swa_checksum = 0;
        uint64_t draft_swa_checksum = 0;

        std::vector<int32_t> tokens;
        std::vector<std::string> block_hashes;
    };

    bool enabled_ = true;
    int max_slots_ = 16;
    uint64_t tick_ = 0;

    // Live VRAM tracking
    std::vector<int32_t> active_tokens_;
    int dirty_main_end_ = 0;
    int live_main_start_ = 0;  // Lowest logical position valid in live VRAM Main SWA ring
    bool live_main_valid_ = false;
    bool live_draft_valid_ = false;
    int active_draft_len_ = 0;
    int dirty_draft_end_ = 0;
    int live_draft_start_ = 0; // Lowest logical position valid in live VRAM Drafter SWA ring

    // Tier-1 LRU snapshot slots (lazy-allocated up to max_slots_)
    std::vector<SwaSnapshotSlot> slots_;

    // Tier-2 NVMe SSD persistent block cache state
    bool disk_enabled_ = false;
    std::string disk_cache_dir_;
    std::string disk_blocks_dir_;
    std::string disk_anchors_dir_;
    uint64_t disk_max_bytes_ = 0;
    uint64_t disk_bytes_used_ = 0;
    uint64_t tmp_seq_ = 0;
    std::unordered_map<std::string, DiskBlockEntry> disk_blocks_;
    std::vector<DiskAnchorEntry> disk_anchors_;

    // Double-buffered 2 x 4 MiB pinned host staging buffers + HIP events (lazy-allocated on first Tier-2 I/O)
    uint8_t* stage_buf_[2] = {nullptr, nullptr};
    bool stage_pinned_[2] = {false, false};
    hipEvent_t stage_done_[2] = {nullptr, nullptr};

    // Exact Token-ID Continuity LRU registry
    std::unordered_map<std::string, TokenContinuityEntry> continuity_entries_;

    // Metrics
    uint64_t tier0_hits_ = 0;
    uint64_t tier1_hits_ = 0;
    uint64_t tier2_hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t disk_evictions_ = 0;
    uint64_t disk_blocks_written_ = 0;
    uint64_t disk_blocks_skipped_ = 0;
    uint64_t total_saved_tokens_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    double total_tier1_restore_ms_ = 0.0;
    double total_tier2_restore_ms_ = 0.0;
    uint64_t save_count_ = 0;
    double total_save_ms_ = 0.0;
    uint64_t disk_save_count_ = 0;
    double total_disk_save_ms_ = 0.0;

    static uint64_t hash_tokens(const int32_t* data, size_t n);
    static int compute_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b);
    static uint32_t kv_format_id(KvMode mode);
    static std::string hash128_hex(Hash128 h);
    static Hash128 chain_block_hash(
        Hash128 prev,
        const std::string& weights_sha256,
        uint32_t kv_format,
        uint32_t block_index,
        const int32_t* block_tokens);
    static Hash128 compute_anchor_hash(
        Hash128 last_block_hash,
        const std::string& weights_sha256,
        uint32_t kv_format,
        uint32_t seq_len,
        const int32_t* tail_tokens,
        uint32_t tail_count);

    int select_slot_for_save(const std::vector<int32_t>& tokens, uint64_t h);
    void ensure_stage_alloc();
    void release_stage_alloc();
    void publish_stats_snapshot();

    // Thread-safe shadow stats snapshot for non-blocking concurrent GET /health & GET /v1/metrics
    mutable std::mutex meta_mu_;
    PrefixCacheStats stats_snapshot_{};

    void scan_disk_cache();
    bool anchor_blocks_present(const DiskAnchorEntry& a) const;
    void remove_disk_anchor_at(size_t idx, bool delete_file);
    void enforce_disk_quota(const std::string& protect_anchor_hex);

    void save_disk_snapshot(
        const GlimmerModel& target,
        const DFlash2Runner* drafter,
        const std::vector<int32_t>& tokens,
        bool want_drafter,
        SnapshotAnchor anchor,
        int win_start,
        int win_len,
        const SwaSnapshotSlot* tier1_slot,
        hipStream_t stream);

    bool restore_tier2_anchor(
        GlimmerModel& target,
        DFlash2Runner* drafter,
        DiskAnchorEntry& anchor,
        int L_vram,
        int best_L,
        bool restore_drafter,
        hipStream_t stream,
        double& out_restore_ms,
        int& out_promoted_slot);
};

} // namespace glimmer
