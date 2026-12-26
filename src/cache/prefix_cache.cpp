#include "prefix_cache.hpp"

#include "dflash2_runner.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace glimmer {

namespace {

inline void hip_check_pc(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("PrefixCache HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}

bool alloc_host_buf_raw(void*& ptr, size_t bytes, bool& is_pinned) {
    if (ptr != nullptr) return true;
    void* p = nullptr;
    if (hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess && p != nullptr) {
        ptr = p;
        is_pinned = true;
        return true;
    }
    size_t aligned_bytes = (bytes + 63ULL) & ~63ULL;
    p = std::aligned_alloc(64, aligned_bytes);
    if (!p) {
        throw std::runtime_error("PrefixCache: failed to allocate Host RAM buffer");
    }
    ptr = p;
    is_pinned = false;
    return true;
}

bool alloc_host_buf(uint16_t*& ptr, size_t bytes, bool& is_pinned) {
    void* raw = ptr;
    bool ok = alloc_host_buf_raw(raw, bytes, is_pinned);
    ptr = static_cast<uint16_t*>(raw);
    return ok;
}

void free_host_buf_raw(void*& ptr, bool& is_pinned) {
    if (!ptr) return;
    if (is_pinned) {
        (void)hipHostFree(ptr);
    } else {
        std::free(ptr);
    }
    ptr = nullptr;
    is_pinned = false;
}

void free_host_buf(uint16_t*& ptr, bool& is_pinned) {
    void* raw = ptr;
    free_host_buf_raw(raw, is_pinned);
    ptr = nullptr;
}

uint64_t now_epoch_ns() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Fast streaming 64-bit integrity checksum (> 15 GB/s on 8-byte words)
class FastHash64 {
public:
    void update(const void* data, size_t len) {
        if (len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_len_ += len;

        // Drain pending partial word
        if (rem_len_ > 0) {
            size_t need = 8 - rem_len_;
            size_t take = std::min(need, len);
            std::memcpy(rem_ + rem_len_, p, take);
            rem_len_ += take;
            p += take;
            len -= take;
            if (rem_len_ == 8) {
                uint64_t w = 0;
                std::memcpy(&w, rem_, 8);
                mix_word(w);
                rem_len_ = 0;
            }
        }

        // 4-lane unrolled bulk word loop
        while (len >= 32) {
            uint64_t w0, w1, w2, w3;
            std::memcpy(&w0, p, 8);
            std::memcpy(&w1, p + 8, 8);
            std::memcpy(&w2, p + 16, 8);
            std::memcpy(&w3, p + 24, 8);
            s0_ = rotl64(s0_ ^ (w0 * 0x9e3779b185ebca87ULL), 27) * 0xc2b2ae3d27d4eb4fULL;
            s1_ = rotl64(s1_ ^ (w1 * 0xc2b2ae3d27d4eb4fULL), 31) * 0x165667b19e3779f9ULL;
            s2_ = rotl64(s2_ ^ (w2 * 0x165667b19e3779f9ULL), 29) * 0x85ebca77c2b2ae63ULL;
            s3_ = rotl64(s3_ ^ (w3 * 0x85ebca77c2b2ae63ULL), 33) * 0x9e3779b185ebca87ULL;
            p += 32;
            len -= 32;
        }
        while (len >= 8) {
            uint64_t w = 0;
            std::memcpy(&w, p, 8);
            mix_word(w);
            p += 8;
            len -= 8;
        }
        if (len > 0) {
            std::memcpy(rem_, p, len);
            rem_len_ = len;
        }
    }

    uint64_t finalize() const {
        uint64_t h = s0_ ^ rotl64(s1_, 13) ^ rotl64(s2_, 29) ^ rotl64(s3_, 47) ^ total_len_;
        if (rem_len_ > 0) {
            uint64_t tail = 0;
            std::memcpy(&tail, rem_, rem_len_);
            h ^= tail * 0x9e3779b185ebca87ULL;
            h = rotl64(h, 23) * 0xc2b2ae3d27d4eb4fULL;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    }

    static uint64_t compute(const void* data, size_t len) {
        FastHash64 fh;
        fh.update(data, len);
        return fh.finalize();
    }

private:
    static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    void mix_word(uint64_t w) {
        s0_ = rotl64(s0_ ^ (w * 0x9e3779b185ebca87ULL), 27) * 0xc2b2ae3d27d4eb4fULL;
        s0_ += 0x165667b19e3779f9ULL;
    }

    uint64_t s0_ = 0x243f6a8885a308d3ULL;
    uint64_t s1_ = 0x13198a2e03707344ULL;
    uint64_t s2_ = 0xa4093822299f31d0ULL;
    uint64_t s3_ = 0x082efa98ec4e6c89ULL;
    uint64_t total_len_ = 0;
    uint8_t rem_[8]{};
    size_t rem_len_ = 0;
};

bool pread_full(int fd, void* buf, size_t nbytes, off_t offset) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* buf, size_t nbytes, off_t offset) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, p + done, nbytes - done, offset + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

void drop_page_cache(int fd) {
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
}

void sync_and_drop_page_cache(int fd) {
    if (fd >= 0) {
        (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
}

struct GlobalKvLayout {
    size_t data_tok_bytes = 0;  // per layer, per token, for K (and same for V)
    size_t scale_tok_bytes = 0; // per layer, per token, for K_scale (and same for V_scale)
};

GlobalKvLayout global_kv_layout(uint32_t kv_format) {
    GlobalKvLayout l;
    if (kv_format == 0) { // BF16
        l.data_tok_bytes = static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(uint16_t);
        l.scale_tok_bytes = 0;
    } else if (kv_format == 1) { // Q8
        l.data_tok_bytes = static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(int8_t);
        l.scale_tok_bytes = static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kGroupsPerHead * sizeof(uint16_t);
    } else { // Q4 & Q4_TIERED
        l.data_tok_bytes = static_cast<size_t>(HybridKvPool::kNumKvHeads) * (HybridKvPool::kHeadDim / 2);
        l.scale_tok_bytes = static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kGroupsPerHead * sizeof(uint16_t);
    }
    return l;
}

size_t global_kv_payload_bytes(uint32_t kv_format, int num_tokens) {
    if (num_tokens <= 0) return 0;
    GlobalKvLayout l = global_kv_layout(kv_format);
    return static_cast<size_t>(HybridKvPool::kNumGlobalLayers) *
           static_cast<size_t>(num_tokens) * 2 * (l.data_tok_bytes + l.scale_tok_bytes);
}

// Transfer 13-layer Global KV [pos_start .. pos_start + copy_count) between GPU/host-overflow and contiguous staging buf.
// Staging buffer layout:
//   K_data  [13, stored_count, data_tok_bytes]
//   V_data  [13, stored_count, data_tok_bytes]
//   K_scale [13, stored_count, scale_tok_bytes] (if scale_tok_bytes > 0)
//   V_scale [13, stored_count, scale_tok_bytes] (if scale_tok_bytes > 0)
void transfer_global_kv_2d(
    const HybridKvPool& pool,
    uint32_t kv_format,
    int pos_start,
    int stored_count,
    int copy_count,
    uint8_t* stage_buf,
    bool d2h,
    hipStream_t stream) {
    if (copy_count <= 0) return;
    const GlobalKvLayout lay = global_kv_layout(kv_format);
    constexpr int L = HybridKvPool::kNumGlobalLayers; // 13
    const int vram_cap = pool.vram_cap();
    const int host_cap = pool.max_ctx() - vram_cap;

    const int v_start = pos_start;
    const int v_end = std::min(pos_start + copy_count, vram_cap);
    const int v_cnt = std::max(0, v_end - v_start);

    const int h_start = std::max(pos_start, vram_cap);
    const int h_end = pos_start + copy_count;
    const int h_cnt = std::max(0, h_end - h_start);
    const int h_stage_off = h_start - pos_start;

    auto xfer_plane = [&](void* d_base, void* h_base, uint8_t* stage_plane, size_t tok_bytes, const char* tag) {
        if (tok_bytes == 0) return;
        const size_t stage_pitch = static_cast<size_t>(stored_count) * tok_bytes;
        if (v_cnt > 0) {
            const size_t dev_pitch = static_cast<size_t>(vram_cap) * tok_bytes;
            auto* d_ptr = static_cast<uint8_t*>(d_base) + static_cast<size_t>(v_start) * tok_bytes;
            const size_t width = static_cast<size_t>(v_cnt) * tok_bytes;
            if (d2h) {
                hip_check_pc(
                    hipMemcpy2DAsync(stage_plane, stage_pitch, d_ptr, dev_pitch, width, L,
                                     hipMemcpyDeviceToHost, stream),
                    tag);
            } else {
                hip_check_pc(
                    hipMemcpy2DAsync(d_ptr, dev_pitch, stage_plane, stage_pitch, width, L,
                                     hipMemcpyHostToDevice, stream),
                    tag);
            }
        }
        if (h_cnt > 0 && h_base != nullptr && host_cap > 0) {
            const size_t ov_pitch = static_cast<size_t>(host_cap) * tok_bytes;
            const size_t width = static_cast<size_t>(h_cnt) * tok_bytes;
            for (int l = 0; l < L; ++l) {
                auto* ov_ptr = static_cast<uint8_t*>(h_base) +
                               static_cast<size_t>(l) * ov_pitch +
                               static_cast<size_t>(h_start - vram_cap) * tok_bytes;
                auto* st_ptr = stage_plane +
                               static_cast<size_t>(l) * stage_pitch +
                               static_cast<size_t>(h_stage_off) * tok_bytes;
                if (d2h) std::memcpy(st_ptr, ov_ptr, width);
                else std::memcpy(ov_ptr, st_ptr, width);
            }
        }
    };

    const size_t data_plane_bytes = static_cast<size_t>(L) * static_cast<size_t>(stored_count) * lay.data_tok_bytes;
    const size_t scale_plane_bytes = static_cast<size_t>(L) * static_cast<size_t>(stored_count) * lay.scale_tok_bytes;

    uint8_t* p_kd = stage_buf;
    uint8_t* p_vd = p_kd + data_plane_bytes;
    uint8_t* p_ks = p_vd + data_plane_bytes;
    uint8_t* p_vs = p_ks + scale_plane_bytes;

    xfer_plane(pool.global_k_vram_ptr(), pool.global_k_host_ptr(), p_kd, lay.data_tok_bytes, "global K data");
    xfer_plane(pool.global_v_vram_ptr(), pool.global_v_host_ptr(), p_vd, lay.data_tok_bytes, "global V data");
    if (lay.scale_tok_bytes > 0) {
        xfer_plane(pool.global_ks_vram_ptr(), pool.global_ks_host_ptr(), p_ks, lay.scale_tok_bytes, "global K scale");
        xfer_plane(pool.global_vs_vram_ptr(), pool.global_vs_host_ptr(), p_vs, lay.scale_tok_bytes, "global V scale");
    }
}

// Copy active SWA window [win_start .. win_start + win_len) from VRAM ring [L, ring_size, slot_bytes]
// into contiguous Host-RAM layout [L, win_max, slot_bytes] using 1 or 2 strided 2D DMAs.
void copy_ring_d2h(
    uint16_t* h_dst,
    const uint16_t* d_src,
    int num_layers,
    int ring_size,
    int win_max,
    size_t slot_bytes,
    int win_start,
    int win_len,
    hipStream_t stream) {
    if (win_len <= 0 || num_layers <= 0) return;
    const size_t dev_pitch = static_cast<size_t>(ring_size) * slot_bytes;
    const size_t host_pitch = static_cast<size_t>(win_max) * slot_bytes;
    const int s0 = win_start % ring_size;
    const int n1 = std::min(win_len, ring_size - s0);
    const int n2 = win_len - n1;

    const auto* d_bytes = reinterpret_cast<const uint8_t*>(d_src);
    auto* h_bytes = reinterpret_cast<uint8_t*>(h_dst);

    if (n1 > 0) {
        hip_check_pc(
            hipMemcpy2DAsync(
                h_bytes, host_pitch,
                d_bytes + static_cast<size_t>(s0) * slot_bytes, dev_pitch,
                static_cast<size_t>(n1) * slot_bytes, static_cast<size_t>(num_layers),
                hipMemcpyDeviceToHost, stream),
            "save SWA ring seg1");
    }
    if (n2 > 0) {
        hip_check_pc(
            hipMemcpy2DAsync(
                h_bytes + static_cast<size_t>(n1) * slot_bytes, host_pitch,
                d_bytes, dev_pitch,
                static_cast<size_t>(n2) * slot_bytes, static_cast<size_t>(num_layers),
                hipMemcpyDeviceToHost, stream),
            "save SWA ring seg2");
    }
}

// Restore [win_start .. win_start + restore_len) from Host-RAM snapshot [L, win_max, slot_bytes]
// back into exact ring positions (pos % ring_size) in VRAM [L, ring_size, slot_bytes].
void copy_ring_h2d(
    uint16_t* d_dst,
    const uint16_t* h_src,
    int num_layers,
    int ring_size,
    int win_max,
    size_t slot_bytes,
    int win_start,
    int restore_len,
    hipStream_t stream) {
    if (restore_len <= 0 || num_layers <= 0) return;
    const size_t dev_pitch = static_cast<size_t>(ring_size) * slot_bytes;
    const size_t host_pitch = static_cast<size_t>(win_max) * slot_bytes;
    const int s0 = win_start % ring_size;
    const int n1 = std::min(restore_len, ring_size - s0);
    const int n2 = restore_len - n1;

    auto* d_bytes = reinterpret_cast<uint8_t*>(d_dst);
    const auto* h_bytes = reinterpret_cast<const uint8_t*>(h_src);

    if (n1 > 0) {
        hip_check_pc(
            hipMemcpy2DAsync(
                d_bytes + static_cast<size_t>(s0) * slot_bytes, dev_pitch,
                h_bytes, host_pitch,
                static_cast<size_t>(n1) * slot_bytes, static_cast<size_t>(num_layers),
                hipMemcpyHostToDevice, stream),
            "restore SWA ring seg1");
    }
    if (n2 > 0) {
        hip_check_pc(
            hipMemcpy2DAsync(
                d_bytes, dev_pitch,
                h_bytes + static_cast<size_t>(n1) * slot_bytes, host_pitch,
                static_cast<size_t>(n2) * slot_bytes, static_cast<size_t>(num_layers),
                hipMemcpyHostToDevice, stream),
            "restore SWA ring seg2");
    }
}

// On-disk binary headers (little-endian x86_64/Linux)
static constexpr uint32_t kDiskBlockMagic = 0x564B474Cu;  // "LGKV"
static constexpr uint32_t kDiskAnchorMagic = 0x4157534Cu; // "LSWA"
static constexpr uint32_t kDiskFileVersion = 1;

struct DiskBlockHeader {
    uint32_t magic = kDiskBlockMagic;
    uint32_t version = kDiskFileVersion;
    uint32_t kv_format = 0;
    uint32_t block_index = 0;
    uint32_t num_tokens = PrefixCache::kDiskBlockTokens;
    uint32_t payload_bytes = 0;
    uint64_t prev_hash_lo = 0;
    uint64_t prev_hash_hi = 0;
    uint64_t block_hash_lo = 0;
    uint64_t block_hash_hi = 0;
    uint64_t payload_checksum = 0;
    char weights_sha256[64]{};
    int32_t tokens[PrefixCache::kDiskBlockTokens]{};
};

struct DiskAnchorHeader {
    uint32_t magic = kDiskAnchorMagic;
    uint32_t version = kDiskFileVersion;
    uint32_t kv_format = 0;
    uint32_t seq_len = 0;
    uint32_t win_start = 0;
    uint32_t win_len = 0;
    uint32_t has_drafter = 0;
    uint32_t anchor_kind = 0;
    uint32_t num_full_blocks = 0;
    uint32_t tail_tokens = 0;
    uint32_t tail_kv_bytes = 0;
    uint32_t reserved = 0;
    uint64_t anchor_hash_lo = 0;
    uint64_t anchor_hash_hi = 0;
    uint64_t last_used_ns = 0;
    uint64_t main_swa_bytes = 0;
    uint64_t draft_swa_bytes = 0;
    uint64_t meta_checksum = 0;
    uint64_t tail_checksum = 0;
    uint64_t main_swa_checksum = 0;
    uint64_t draft_swa_checksum = 0;
    char weights_sha256[64]{};
};

uint64_t hex16_to_u64(const char* s) {
    uint64_t v = 0;
    for (int i = 0; i < 16; ++i) {
        char c = s[i];
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(c - 'A' + 10);
        v = (v << 4) | d;
    }
    return v;
}

bool ends_with(const std::string& s, const char* suffix) {
    size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

} // namespace

bool is_client_disconnected(int fd) {
    if (fd < 0) return false;
    char peek_byte = 0;
    ssize_t n = ::recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true; // Orderly peer close (TCP FIN)
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return false;
        return true; // ECONNRESET, EPIPE, EBADF, etc.
    }
    return false;
}

void PrefixCache::SwaSnapshotSlot::ensure_main_alloc() {
    constexpr size_t kHalfMain = PrefixCache::kMainSwaBytes / 2;
    alloc_host_buf(h_main_k, kHalfMain, main_k_pinned);
    alloc_host_buf(h_main_v, kHalfMain, main_v_pinned);
}

void PrefixCache::SwaSnapshotSlot::ensure_draft_alloc() {
    constexpr size_t kHalfDraft = PrefixCache::kDraftSwaBytes / 2;
    alloc_host_buf(h_draft_k, kHalfDraft, draft_k_pinned);
    alloc_host_buf(h_draft_v, kHalfDraft, draft_v_pinned);
}

void PrefixCache::SwaSnapshotSlot::release() {
    free_host_buf(h_main_k, main_k_pinned);
    free_host_buf(h_main_v, main_v_pinned);
    free_host_buf(h_draft_k, draft_k_pinned);
    free_host_buf(h_draft_v, draft_v_pinned);
    occupied = false;
    has_drafter = false;
    seq_len = 0;
    win_start = 0;
    win_len = 0;
    prefix_hash = 0;
    last_used_tick = 0;
    tokens.clear();
}

size_t PrefixCache::SwaSnapshotSlot::allocated_bytes() const {
    size_t b = 0;
    if (h_main_k && h_main_v) b += PrefixCache::kMainSwaBytes;
    if (h_draft_k && h_draft_v) b += PrefixCache::kDraftSwaBytes;
    return b;
}

PrefixCache::PrefixCache(int max_slots, bool enabled)
    : enabled_(enabled), max_slots_(std::max(0, max_slots)) {
    slots_.resize(static_cast<size_t>(max_slots_));
    publish_stats_snapshot();
}

PrefixCache::~PrefixCache() {
    release_all();
}

void PrefixCache::configure(int max_slots, bool enabled) {
    release_all();
    enabled_ = enabled;
    max_slots_ = std::max(0, max_slots);
    slots_.resize(static_cast<size_t>(max_slots_));
    publish_stats_snapshot();
}

void PrefixCache::disable_disk_cache() {
    disk_enabled_ = false;
    disk_cache_dir_.clear();
    disk_blocks_dir_.clear();
    disk_anchors_dir_.clear();
    disk_max_bytes_ = 0;
    disk_bytes_used_ = 0;
    disk_blocks_.clear();
    disk_anchors_.clear();
    publish_stats_snapshot();
}

void PrefixCache::configure_disk_cache(const std::string& cache_dir, uint64_t max_bytes) {
    struct StatsPub { PrefixCache* self; ~StatsPub() { self->publish_stats_snapshot(); } } pub{this};
    disable_disk_cache();
    if (!enabled_ || cache_dir.empty() || max_bytes == 0) {
        return;
    }
    disk_cache_dir_ = cache_dir;
    disk_blocks_dir_ = (fs::path(cache_dir) / "blocks").string();
    disk_anchors_dir_ = (fs::path(cache_dir) / "anchors").string();
    disk_max_bytes_ = max_bytes;

    std::error_code ec;
    fs::create_directories(disk_blocks_dir_, ec);
    if (ec) {
        throw std::runtime_error("PrefixCache: failed to create disk cache blocks dir '" +
                                 disk_blocks_dir_ + "': " + ec.message());
    }
    fs::create_directories(disk_anchors_dir_, ec);
    if (ec) {
        throw std::runtime_error("PrefixCache: failed to create disk cache anchors dir '" +
                                 disk_anchors_dir_ + "': " + ec.message());
    }

    disk_enabled_ = true;
    scan_disk_cache();
}

void PrefixCache::clear() {
    active_tokens_.clear();
    dirty_main_end_ = 0;
    live_main_start_ = 0;
    live_main_valid_ = false;
    live_draft_valid_ = false;
    active_draft_len_ = 0;
    dirty_draft_end_ = 0;
    live_draft_start_ = 0;
    for (auto& s : slots_) {
        s.occupied = false;
        s.has_drafter = false;
        s.seq_len = 0;
        s.win_start = 0;
        s.win_len = 0;
        s.prefix_hash = 0;
        s.last_used_tick = 0;
        s.tokens.clear();
    }
    publish_stats_snapshot();
}

void PrefixCache::invalidate_live_vram() {
    active_tokens_.clear();
    dirty_main_end_ = 0;
    live_main_start_ = 0;
    live_main_valid_ = false;
    live_draft_valid_ = false;
    active_draft_len_ = 0;
    dirty_draft_end_ = 0;
    live_draft_start_ = 0;
    publish_stats_snapshot();
}

void PrefixCache::ensure_stage_alloc() {
    for (int i = 0; i < 2; ++i) {
        if (!stage_buf_[i]) {
            void* p = nullptr;
            alloc_host_buf_raw(p, kStageBufBytes, stage_pinned_[i]);
            stage_buf_[i] = static_cast<uint8_t*>(p);
        }
        if (!stage_done_[i]) {
            hip_check_pc(hipEventCreateWithFlags(&stage_done_[i], hipEventDisableTiming),
                         "hipEventCreateWithFlags(stage_done)");
        }
    }
}

void PrefixCache::release_stage_alloc() {
    for (int i = 0; i < 2; ++i) {
        if (stage_done_[i]) {
            (void)hipEventDestroy(stage_done_[i]);
            stage_done_[i] = nullptr;
        }
        if (stage_buf_[i]) {
            void* p = stage_buf_[i];
            free_host_buf_raw(p, stage_pinned_[i]);
            stage_buf_[i] = nullptr;
        }
    }
}

void PrefixCache::release_all() {
    active_tokens_.clear();
    dirty_main_end_ = 0;
    live_main_start_ = 0;
    live_main_valid_ = false;
    live_draft_valid_ = false;
    active_draft_len_ = 0;
    dirty_draft_end_ = 0;
    live_draft_start_ = 0;
    for (auto& s : slots_) s.release();
    slots_.clear();
    release_stage_alloc();
    continuity_entries_.clear();
    disable_disk_cache();
    publish_stats_snapshot();
}

void PrefixCache::publish_stats_snapshot() {
    PrefixCacheStats st;
    st.enabled = enabled_;
    st.max_slots = max_slots_;
    st.tier0_hits = tier0_hits_;
    st.tier1_hits = tier1_hits_;
    st.tier2_hits = tier2_hits_;
    st.misses = misses_;
    st.evictions = evictions_;
    st.total_saved_tokens = total_saved_tokens_;
    st.total_prompt_tokens = total_prompt_tokens_;
    st.disk_enabled = disk_enabled_;
    st.disk_cache_dir = disk_cache_dir_;
    st.disk_max_bytes = disk_max_bytes_;
    st.disk_bytes_used = disk_bytes_used_;
    st.disk_blocks = disk_blocks_.size();
    st.disk_anchors = disk_anchors_.size();
    st.disk_evictions = disk_evictions_;
    st.disk_blocks_written = disk_blocks_written_;
    st.disk_blocks_skipped = disk_blocks_skipped_;
    st.total_tier1_restore_ms = total_tier1_restore_ms_;
    st.total_tier2_restore_ms = total_tier2_restore_ms_;
    st.save_count = save_count_;
    st.total_save_ms = total_save_ms_;
    st.disk_save_count = disk_save_count_;
    st.total_disk_save_ms = total_disk_save_ms_;
    for (const auto& s : slots_) {
        size_t ab = s.allocated_bytes();
        if (ab > 0) {
            st.allocated_slots++;
            st.host_bytes_allocated += ab;
        }
        if (s.occupied) st.active_slots++;
    }
    std::lock_guard<std::mutex> lk(meta_mu_);
    stats_snapshot_ = std::move(st);
}

PrefixCacheStats PrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(meta_mu_);
    return stats_snapshot_;
}

uint64_t PrefixCache::hash_tokens(const int32_t* data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(data[i]));
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

int PrefixCache::compute_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t lim = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < lim && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}

uint32_t PrefixCache::kv_format_id(KvMode mode) {
    switch (mode) {
        case KvMode::BF16:      return 0;
        case KvMode::Q8:        return 1;
        case KvMode::Q4:        return 2;
        case KvMode::Q4_TIERED: return 2; // Bit-identical Q4 format shared seamlessly between Q4 and Q4_TIERED
    }
    return 1;
}

std::string PrefixCache::hash128_hex(Hash128 h) {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf, 32);
}

PrefixCache::Hash128 PrefixCache::chain_block_hash(
    Hash128 prev,
    const std::string& weights_sha256,
    uint32_t kv_format,
    uint32_t block_index,
    const int32_t* block_tokens) {
    Sha256 sha;
    const char tag[12] = "GLKV_BLK_V1";
    sha.update(tag, sizeof(tag));
    sha.update(&prev.hi, sizeof(prev.hi));
    sha.update(&prev.lo, sizeof(prev.lo));
    sha.update(weights_sha256);
    sha.update(&kv_format, sizeof(kv_format));
    sha.update(&block_index, sizeof(block_index));
    sha.update(block_tokens, static_cast<size_t>(kDiskBlockTokens) * sizeof(int32_t));
    std::string hex = sha.final_hex();
    Hash128 out;
    out.hi = hex16_to_u64(hex.c_str());
    out.lo = hex16_to_u64(hex.c_str() + 16);
    return out;
}

PrefixCache::Hash128 PrefixCache::compute_anchor_hash(
    Hash128 last_block_hash,
    const std::string& weights_sha256,
    uint32_t kv_format,
    uint32_t seq_len,
    const int32_t* tail_tokens,
    uint32_t tail_count) {
    Sha256 sha;
    const char tag[12] = "GLKV_ANC_V1";
    sha.update(tag, sizeof(tag));
    sha.update(&last_block_hash.hi, sizeof(last_block_hash.hi));
    sha.update(&last_block_hash.lo, sizeof(last_block_hash.lo));
    sha.update(weights_sha256);
    sha.update(&kv_format, sizeof(kv_format));
    sha.update(&seq_len, sizeof(seq_len));
    if (tail_count > 0 && tail_tokens != nullptr) {
        sha.update(tail_tokens, static_cast<size_t>(tail_count) * sizeof(int32_t));
    }
    std::string hex = sha.final_hex();
    Hash128 out;
    out.hi = hex16_to_u64(hex.c_str());
    out.lo = hex16_to_u64(hex.c_str() + 16);
    return out;
}

int PrefixCache::select_slot_for_save(const std::vector<int32_t>& tokens, uint64_t h) {
    if (slots_.empty()) return -1;

    // 1. Reuse existing slot if exact same prefix is already stored
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].occupied && slots_[i].seq_len == static_cast<int>(tokens.size()) &&
            slots_[i].prefix_hash == h && slots_[i].tokens == tokens) {
            return static_cast<int>(i);
        }
    }

    // 2. Prefer an unoccupied slot (preferring one that already has allocated host buffers first)
    int empty_alloc = -1;
    int empty_fresh = -1;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i].occupied) {
            if (slots_[i].allocated_bytes() > 0 && empty_alloc < 0) empty_alloc = static_cast<int>(i);
            else if (empty_fresh < 0) empty_fresh = static_cast<int>(i);
        }
    }
    if (empty_alloc >= 0) return empty_alloc;
    if (empty_fresh >= 0) return empty_fresh;

    // 3. LRU eviction (reuses the victim's already-allocated Host RAM slab!)
    size_t victim = 0;
    uint64_t best_tick = slots_[0].last_used_tick;
    for (size_t i = 1; i < slots_.size(); ++i) {
        if (slots_[i].last_used_tick < best_tick) {
            best_tick = slots_[i].last_used_tick;
            victim = i;
        }
    }
    ++evictions_;
    return static_cast<int>(victim);
}

// ============================================================================
// Tier-2 NVMe SSD Startup Scan, Quota Enforcement & Garbage Collection
// ============================================================================

void PrefixCache::scan_disk_cache() {
    disk_blocks_.clear();
    disk_anchors_.clear();
    disk_bytes_used_ = 0;

    std::error_code ec;

    // 1. Clean stale .tmp* files and scan blocks/*.gkv
    for (const auto& entry : fs::directory_iterator(disk_blocks_dir_, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) {
            fs::remove(entry.path(), ec);
            continue;
        }
        if (!ends_with(fname, ".gkv")) continue;

        int fd = ::open(entry.path().c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        bool ok = (::fstat(fd, &st) == 0);
        DiskBlockHeader hdr{};
        if (ok) ok = pread_full(fd, &hdr, sizeof(hdr), 0);
        drop_page_cache(fd);
        ::close(fd);

        if (!ok || hdr.magic != kDiskBlockMagic || hdr.version != kDiskFileVersion ||
            hdr.num_tokens != static_cast<uint32_t>(kDiskBlockTokens)) {
            fs::remove(entry.path(), ec);
            continue;
        }
        const size_t expected_payload = global_kv_payload_bytes(hdr.kv_format, kDiskBlockTokens);
        const uint64_t expected_size = static_cast<uint64_t>(sizeof(DiskBlockHeader) + expected_payload);
        if (hdr.payload_bytes != expected_payload || static_cast<uint64_t>(st.st_size) != expected_size) {
            fs::remove(entry.path(), ec);
            continue;
        }
        Hash128 bh{hdr.block_hash_lo, hdr.block_hash_hi};
        std::string hhex = hash128_hex(bh);
        if (fname != hhex + ".gkv") {
            fs::remove(entry.path(), ec);
            continue;
        }
        DiskBlockEntry be;
        be.hash_hex = hhex;
        be.file_bytes = static_cast<uint64_t>(st.st_size);
        be.ref_count = 0;
        disk_blocks_[hhex] = std::move(be);
        disk_bytes_used_ += static_cast<uint64_t>(st.st_size);
    }

    // 2. Clean stale .tmp* files and scan anchors/*.swa (reading header + metadata ONLY!)
    for (const auto& entry : fs::directory_iterator(disk_anchors_dir_, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) {
            fs::remove(entry.path(), ec);
            continue;
        }
        if (!ends_with(fname, ".swa")) continue;

        int fd = ::open(entry.path().c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        bool ok = (::fstat(fd, &st) == 0);
        DiskAnchorHeader hdr{};
        if (ok) ok = pread_full(fd, &hdr, sizeof(hdr), 0);

        if (!ok || hdr.magic != kDiskAnchorMagic || hdr.version != kDiskFileVersion ||
            hdr.seq_len == 0 || hdr.win_len == 0 ||
            hdr.win_len > static_cast<uint32_t>(HybridKvPool::kSlidingWindow) ||
            hdr.win_start + hdr.win_len != hdr.seq_len ||
            hdr.num_full_blocks != hdr.seq_len / static_cast<uint32_t>(kDiskBlockTokens) ||
            hdr.tail_tokens != hdr.seq_len % static_cast<uint32_t>(kDiskBlockTokens)) {
            drop_page_cache(fd);
            ::close(fd);
            fs::remove(entry.path(), ec);
            continue;
        }

        const size_t expected_tail = global_kv_payload_bytes(hdr.kv_format, static_cast<int>(hdr.tail_tokens));
        const uint64_t expected_main_swa =
            static_cast<uint64_t>(HybridKvPool::kNumLocalLayers) * hdr.win_len *
            HybridKvPool::kNumKvHeads * HybridKvPool::kHeadDim * sizeof(uint16_t) * 2;
        const uint64_t expected_draft_swa = hdr.has_drafter
            ? (static_cast<uint64_t>(5) * hdr.win_len * 8 * 128 * sizeof(uint16_t) * 2)
            : 0ULL;

        const uint64_t tokens_bytes = static_cast<uint64_t>(hdr.seq_len) * sizeof(int32_t);
        const uint64_t hashes_bytes = static_cast<uint64_t>(hdr.num_full_blocks) * sizeof(Hash128);
        const uint64_t tail_off = sizeof(DiskAnchorHeader) + tokens_bytes + hashes_bytes;
        const uint64_t main_swa_off = tail_off + hdr.tail_kv_bytes;
        const uint64_t draft_swa_off = main_swa_off + hdr.main_swa_bytes;
        const uint64_t expected_total = draft_swa_off + hdr.draft_swa_bytes;

        if (hdr.tail_kv_bytes != expected_tail ||
            hdr.main_swa_bytes != expected_main_swa ||
            hdr.draft_swa_bytes != expected_draft_swa ||
            static_cast<uint64_t>(st.st_size) != expected_total) {
            drop_page_cache(fd);
            ::close(fd);
            fs::remove(entry.path(), ec);
            continue;
        }

        std::vector<int32_t> tokens(hdr.seq_len);
        std::vector<Hash128> raw_hashes(hdr.num_full_blocks);
        ok = pread_full(fd, tokens.data(), tokens_bytes, static_cast<off_t>(sizeof(DiskAnchorHeader)));
        if (ok && hdr.num_full_blocks > 0) {
            ok = pread_full(fd, raw_hashes.data(), hashes_bytes,
                            static_cast<off_t>(sizeof(DiskAnchorHeader) + tokens_bytes));
        }
        drop_page_cache(fd);
        ::close(fd);

        if (!ok) {
            fs::remove(entry.path(), ec);
            continue;
        }

        FastHash64 mh;
        mh.update(tokens.data(), tokens_bytes);
        if (hdr.num_full_blocks > 0) mh.update(raw_hashes.data(), hashes_bytes);
        if (mh.finalize() != hdr.meta_checksum) {
            fs::remove(entry.path(), ec);
            continue;
        }

        // Verify all referenced .gkv blocks exist on disk
        std::vector<std::string> bhashes;
        bhashes.reserve(hdr.num_full_blocks);
        bool all_blocks_ok = true;
        for (uint32_t b = 0; b < hdr.num_full_blocks; ++b) {
            std::string bh = hash128_hex(raw_hashes[b]);
            if (disk_blocks_.find(bh) == disk_blocks_.end()) {
                all_blocks_ok = false;
                break;
            }
            bhashes.push_back(std::move(bh));
        }
        if (!all_blocks_ok) {
            fs::remove(entry.path(), ec);
            continue;
        }

        Hash128 ah{hdr.anchor_hash_lo, hdr.anchor_hash_hi};
        std::string ahex = hash128_hex(ah);
        if (fname != ahex + ".swa") {
            fs::remove(entry.path(), ec);
            continue;
        }

        // Also incorporate filesystem mtime if newer (updated via utimensat on hits)
        uint64_t mtime_ns = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ULL +
                            static_cast<uint64_t>(st.st_mtim.tv_nsec);
        uint64_t last_ns = std::max(hdr.last_used_ns, mtime_ns);

        DiskAnchorEntry ae;
        ae.hash_hex = ahex;
        ae.file_path = entry.path().string();
        ae.weights_sha256.assign(hdr.weights_sha256, 64);
        ae.kv_format = hdr.kv_format;
        ae.seq_len = static_cast<int>(hdr.seq_len);
        ae.win_start = static_cast<int>(hdr.win_start);
        ae.win_len = static_cast<int>(hdr.win_len);
        ae.has_drafter = (hdr.has_drafter != 0);
        ae.anchor = (hdr.anchor_kind == 1) ? SnapshotAnchor::TurnEnd : SnapshotAnchor::PromptEnd;
        ae.file_bytes = static_cast<uint64_t>(st.st_size);
        ae.last_used_ns = last_ns;
        ae.tail_offset = tail_off;
        ae.tail_tokens = hdr.tail_tokens;
        ae.tail_kv_bytes = hdr.tail_kv_bytes;
        ae.main_swa_offset = main_swa_off;
        ae.main_swa_bytes = hdr.main_swa_bytes;
        ae.draft_swa_offset = draft_swa_off;
        ae.draft_swa_bytes = hdr.draft_swa_bytes;
        ae.tail_checksum = hdr.tail_checksum;
        ae.main_swa_checksum = hdr.main_swa_checksum;
        ae.draft_swa_checksum = hdr.draft_swa_checksum;
        ae.tokens = std::move(tokens);
        ae.block_hashes = std::move(bhashes);

        for (const auto& bh : ae.block_hashes) {
            disk_blocks_[bh].ref_count++;
        }
        disk_bytes_used_ += ae.file_bytes;
        disk_anchors_.push_back(std::move(ae));
    }

    // 3. Garbage-collect any unreferenced orphan .gkv blocks
    for (auto it = disk_blocks_.begin(); it != disk_blocks_.end(); ) {
        if (it->second.ref_count == 0) {
            std::string bpath = (fs::path(disk_blocks_dir_) / (it->first + ".gkv")).string();
            fs::remove(bpath, ec);
            if (disk_bytes_used_ >= it->second.file_bytes) disk_bytes_used_ -= it->second.file_bytes;
            else disk_bytes_used_ = 0;
            it = disk_blocks_.erase(it);
        } else {
            ++it;
        }
    }

    // 4. Assign monotonic ticks in last_used_ns order so persistent LRU order is preserved!
    std::vector<size_t> order(disk_anchors_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return disk_anchors_[a].last_used_ns < disk_anchors_[b].last_used_ns;
    });
    for (size_t idx : order) {
        disk_anchors_[idx].last_used_tick = ++tick_;
    }

    // 5. Enforce disk quota immediately in case --disk-cache-gb was lowered
    enforce_disk_quota("");
}

bool PrefixCache::anchor_blocks_present(const DiskAnchorEntry& a) const {
    for (const auto& bh : a.block_hashes) {
        if (disk_blocks_.find(bh) == disk_blocks_.end()) return false;
    }
    return true;
}

void PrefixCache::remove_disk_anchor_at(size_t idx, bool delete_file) {
    if (idx >= disk_anchors_.size()) return;
    std::error_code ec;
    DiskAnchorEntry victim = std::move(disk_anchors_[idx]);
    disk_anchors_.erase(disk_anchors_.begin() + static_cast<std::ptrdiff_t>(idx));

    if (delete_file) {
        fs::remove(victim.file_path, ec);
    }
    if (disk_bytes_used_ >= victim.file_bytes) disk_bytes_used_ -= victim.file_bytes;
    else disk_bytes_used_ = 0;

    for (const auto& bh : victim.block_hashes) {
        auto it = disk_blocks_.find(bh);
        if (it == disk_blocks_.end()) continue;
        if (it->second.ref_count > 0) it->second.ref_count--;
        if (it->second.ref_count == 0) {
            std::string bpath = (fs::path(disk_blocks_dir_) / (bh + ".gkv")).string();
            fs::remove(bpath, ec);
            if (disk_bytes_used_ >= it->second.file_bytes) disk_bytes_used_ -= it->second.file_bytes;
            else disk_bytes_used_ = 0;
            disk_blocks_.erase(it);
        }
    }
}

void PrefixCache::enforce_disk_quota(const std::string& protect_anchor_hex) {
    if (!disk_enabled_) return;
    while (disk_bytes_used_ > disk_max_bytes_ && !disk_anchors_.empty()) {
        // Find oldest LRU anchor (avoiding the just-saved anchor unless it is the only one AND quota == 0)
        size_t victim = disk_anchors_.size();
        uint64_t oldest_tick = UINT64_MAX;
        for (size_t i = 0; i < disk_anchors_.size(); ++i) {
            if (!protect_anchor_hex.empty() && disk_anchors_[i].hash_hex == protect_anchor_hex) continue;
            if (disk_anchors_[i].last_used_tick < oldest_tick) {
                oldest_tick = disk_anchors_[i].last_used_tick;
                victim = i;
            }
        }
        if (victim == disk_anchors_.size()) {
            // Only the protected anchor remains; stop evicting so we don't immediately delete what we just wrote
            break;
        }
        remove_disk_anchor_at(victim, /*delete_file=*/true);
        ++disk_evictions_;
    }
}

// ============================================================================
// Tier-2 NVMe SSD Save (Delta-Only Global Blocks + Atomic SWA Anchor Manifest)
// ============================================================================

void PrefixCache::save_disk_snapshot(
    const GlimmerModel& target,
    const DFlash2Runner* drafter,
    const std::vector<int32_t>& tokens,
    bool want_drafter,
    SnapshotAnchor anchor,
    int win_start,
    int win_len,
    const SwaSnapshotSlot* tier1_slot,
    hipStream_t stream) {
    if (!disk_enabled_ || tokens.empty() || win_len <= 0) return;

    const int S = static_cast<int>(tokens.size());
    const std::string& wsha = target.fitq_file().weights_sha256();
    if (wsha.size() != 64) return;
    const uint32_t kv_fmt = kv_format_id(target.kv_pool().mode());
    const int num_full_blocks = S / kDiskBlockTokens;
    const int tail_tokens = S % kDiskBlockTokens;
    const int W = HybridKvPool::kSlidingWindow;

    // 1. Compute chained 128-bit hashes for all full 256-token blocks and anchor hash
    std::vector<Hash128> block_h128;
    std::vector<std::string> block_hex;
    block_h128.reserve(static_cast<size_t>(num_full_blocks));
    block_hex.reserve(static_cast<size_t>(num_full_blocks));

    Hash128 prev_h{0, 0};
    for (int b = 0; b < num_full_blocks; ++b) {
        Hash128 bh = chain_block_hash(prev_h, wsha, kv_fmt, static_cast<uint32_t>(b),
                                      tokens.data() + static_cast<size_t>(b) * kDiskBlockTokens);
        block_h128.push_back(bh);
        block_hex.push_back(hash128_hex(bh));
        prev_h = bh;
    }

    Hash128 anc_h = compute_anchor_hash(
        prev_h, wsha, kv_fmt, static_cast<uint32_t>(S),
        tail_tokens > 0 ? (tokens.data() + static_cast<size_t>(num_full_blocks) * kDiskBlockTokens) : nullptr,
        static_cast<uint32_t>(tail_tokens));
    std::string anc_hex = hash128_hex(anc_h);

    // Check if an equally rich (or richer) anchor already exists on disk!
    int existing_idx = -1;
    for (size_t i = 0; i < disk_anchors_.size(); ++i) {
        if (disk_anchors_[i].hash_hex == anc_hex) {
            existing_idx = static_cast<int>(i);
            break;
        }
    }
    if (existing_idx >= 0) {
        auto& ea = disk_anchors_[static_cast<size_t>(existing_idx)];
        if ((!want_drafter || ea.has_drafter) && ea.win_start <= win_start && anchor_blocks_present(ea)) {
            ea.last_used_tick = ++tick_;
            ea.last_used_ns = now_epoch_ns();
            (void)::utimensat(AT_FDCWD, ea.file_path.c_str(), nullptr, 0);
            disk_blocks_skipped_ += static_cast<uint64_t>(num_full_blocks);
            return;
        }
    }

    ensure_stage_alloc();

    // If Q4_TIERED overflow is active for tokens in [0..S), sync stream once so host overflow reads are coherent
    if (S > target.kv_pool().vram_cap()) {
        hip_check_pc(hipStreamSynchronize(stream), "tier2 pre-save sync");
    }

    // 2. Delta-only pipelined double-buffered write of missing 256-token Global KV blocks!
    std::vector<int> missing_blocks;
    missing_blocks.reserve(static_cast<size_t>(num_full_blocks));
    for (int b = 0; b < num_full_blocks; ++b) {
        if (disk_blocks_.find(block_hex[static_cast<size_t>(b)]) == disk_blocks_.end()) {
            missing_blocks.push_back(b);
        } else {
            ++disk_blocks_skipped_;
        }
    }

    const size_t block_payload_bytes = global_kv_payload_bytes(kv_fmt, kDiskBlockTokens);
    const pid_t pid = ::getpid();

    auto write_staged_block = [&](int b, int buf_idx) {
        hip_check_pc(hipEventSynchronize(stage_done_[buf_idx]), "tier2 block d2h sync");
        const size_t bu = static_cast<size_t>(b);
        DiskBlockHeader hdr{};
        hdr.magic = kDiskBlockMagic;
        hdr.version = kDiskFileVersion;
        hdr.kv_format = kv_fmt;
        hdr.block_index = static_cast<uint32_t>(b);
        hdr.num_tokens = kDiskBlockTokens;
        hdr.payload_bytes = static_cast<uint32_t>(block_payload_bytes);
        Hash128 ph = (b > 0) ? block_h128[bu - 1] : Hash128{0, 0};
        hdr.prev_hash_lo = ph.lo;
        hdr.prev_hash_hi = ph.hi;
        hdr.block_hash_lo = block_h128[bu].lo;
        hdr.block_hash_hi = block_h128[bu].hi;
        hdr.payload_checksum = FastHash64::compute(stage_buf_[buf_idx], block_payload_bytes);
        std::memcpy(hdr.weights_sha256, wsha.data(), 64);
        std::memcpy(hdr.tokens, tokens.data() + bu * kDiskBlockTokens,
                    static_cast<size_t>(kDiskBlockTokens) * sizeof(int32_t));

        std::string final_path = (fs::path(disk_blocks_dir_) / (block_hex[bu] + ".gkv")).string();
        std::string tmp_path = final_path + ".tmp." + std::to_string(pid) + "." + std::to_string(++tmp_seq_);

        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            throw std::runtime_error("PrefixCache: failed to open block tmp file: " + tmp_path);
        }
        bool ok = pwrite_full(fd, &hdr, sizeof(hdr), 0) &&
                  pwrite_full(fd, stage_buf_[buf_idx], block_payload_bytes, static_cast<off_t>(sizeof(hdr)));
        sync_and_drop_page_cache(fd);
        ::close(fd);
        if (!ok) {
            (void)::unlink(tmp_path.c_str());
            throw std::runtime_error("PrefixCache: failed to write block file: " + tmp_path);
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            throw std::runtime_error("PrefixCache: failed to rename block file: " + final_path);
        }

        uint64_t fbytes = static_cast<uint64_t>(sizeof(DiskBlockHeader) + block_payload_bytes);
        DiskBlockEntry be;
        be.hash_hex = block_hex[bu];
        be.file_bytes = fbytes;
        be.ref_count = 0; // incremented when anchor commits below
        disk_blocks_[block_hex[bu]] = std::move(be);
        disk_bytes_used_ += fbytes;
        ++disk_blocks_written_;
    };

    if (!missing_blocks.empty()) {
        // Pipeline D2H(idx) on stage_[idx&1] while CPU writes block (idx-1) from stage_[(idx-1)&1] to SSD!
        for (size_t i = 0; i < missing_blocks.size(); ++i) {
            int b = missing_blocks[i];
            int cur_buf = static_cast<int>(i & 1);
            transfer_global_kv_2d(target.kv_pool(), kv_fmt, b * kDiskBlockTokens,
                                  kDiskBlockTokens, kDiskBlockTokens,
                                  stage_buf_[cur_buf], /*d2h=*/true, stream);
            hip_check_pc(hipEventRecord(stage_done_[cur_buf], stream), "tier2 block d2h record");

            if (i > 0) {
                write_staged_block(missing_blocks[i - 1], static_cast<int>((i - 1) & 1));
            }
        }
        write_staged_block(missing_blocks.back(), static_cast<int>((missing_blocks.size() - 1) & 1));
    }

    // 3. Write Atomic Anchor Manifest (anchors/<anc_hex>.swa) via .tmp + rename!
    const size_t tail_kv_bytes = global_kv_payload_bytes(kv_fmt, tail_tokens);
    const uint64_t tokens_bytes = static_cast<uint64_t>(S) * sizeof(int32_t);
    const uint64_t hashes_bytes = static_cast<uint64_t>(num_full_blocks) * sizeof(Hash128);
    const uint64_t tail_off = sizeof(DiskAnchorHeader) + tokens_bytes + hashes_bytes;
    const uint64_t main_swa_bytes =
        static_cast<uint64_t>(HybridKvPool::kNumLocalLayers) * static_cast<uint64_t>(win_len) *
        HybridKvPool::kNumKvHeads * HybridKvPool::kHeadDim * sizeof(uint16_t) * 2;
    const uint64_t draft_swa_bytes = want_drafter
        ? (static_cast<uint64_t>(5) * static_cast<uint64_t>(win_len) * 8 * 128 * sizeof(uint16_t) * 2)
        : 0ULL;
    const uint64_t main_swa_off = tail_off + tail_kv_bytes;
    const uint64_t draft_swa_off = main_swa_off + main_swa_bytes;

    std::string anc_final_path = (fs::path(disk_anchors_dir_) / (anc_hex + ".swa")).string();
    std::string anc_tmp_path = anc_final_path + ".tmp." + std::to_string(pid) + "." + std::to_string(++tmp_seq_);

    int fd = ::open(anc_tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("PrefixCache: failed to open anchor tmp file: " + anc_tmp_path);
    }

    bool ok = true;
    uint64_t tail_csum = 0;
    FastHash64 main_swa_fh;
    FastHash64 draft_swa_fh;

    // 3a. Write metadata: tokens[] and block_hashes[]
    ok = ok && pwrite_full(fd, tokens.data(), tokens_bytes, static_cast<off_t>(sizeof(DiskAnchorHeader)));
    if (ok && num_full_blocks > 0) {
        ok = pwrite_full(fd, block_h128.data(), hashes_bytes,
                         static_cast<off_t>(sizeof(DiskAnchorHeader) + tokens_bytes));
    }

    // 3b. Write unaligned tail Global KV (S % 256 tokens <= 1.73 MiB)
    if (ok && tail_tokens > 0) {
        transfer_global_kv_2d(target.kv_pool(), kv_fmt, num_full_blocks * kDiskBlockTokens,
                              tail_tokens, tail_tokens, stage_buf_[0], /*d2h=*/true, stream);
        hip_check_pc(hipEventRecord(stage_done_[0], stream), "tier2 tail d2h record");
        hip_check_pc(hipEventSynchronize(stage_done_[0]), "tier2 tail d2h sync");
        tail_csum = FastHash64::compute(stage_buf_[0], tail_kv_bytes);
        ok = pwrite_full(fd, stage_buf_[0], tail_kv_bytes, static_cast<off_t>(tail_off));
    }

    // Helper to write a compact [num_layers, win_len, slot_bytes] SWA tensor either from Tier-1 host buf
    // or streamed out of VRAM via double-buffered stage_buf_ when Tier-1 is disabled!
    auto write_swa_tensor = [&](const uint16_t* h_src_full,
                                const uint16_t* d_ring_src,
                                int num_layers,
                                int ring_size,
                                int host_win_max,
                                size_t slot_bytes,
                                uint64_t& file_off,
                                FastHash64& fh) -> bool {
        const size_t layer_compact_bytes = static_cast<size_t>(win_len) * slot_bytes;
        if (h_src_full != nullptr) {
            // Fast path: already in Tier-1 pinned Host RAM!
            if (win_len == host_win_max) {
                const size_t total = static_cast<size_t>(num_layers) * layer_compact_bytes;
                fh.update(h_src_full, total);
                if (!pwrite_full(fd, h_src_full, total, static_cast<off_t>(file_off))) return false;
                file_off += total;
            } else {
                // Pack active win_len rows into stage_buf_[0] in batches <= 4 MiB for minimal pwrite syscalls
                const int batch = std::max(1, static_cast<int>(kStageBufBytes / layer_compact_bytes));
                const size_t host_pitch = static_cast<size_t>(host_win_max) * slot_bytes;
                const auto* h_bytes = reinterpret_cast<const uint8_t*>(h_src_full);
                for (int l0 = 0; l0 < num_layers; l0 += batch) {
                    int cnt = std::min(batch, num_layers - l0);
                    for (int i = 0; i < cnt; ++i) {
                        std::memcpy(stage_buf_[0] + static_cast<size_t>(i) * layer_compact_bytes,
                                    h_bytes + static_cast<size_t>(l0 + i) * host_pitch,
                                    layer_compact_bytes);
                    }
                    size_t chunk_b = static_cast<size_t>(cnt) * layer_compact_bytes;
                    fh.update(stage_buf_[0], chunk_b);
                    if (!pwrite_full(fd, stage_buf_[0], chunk_b, static_cast<off_t>(file_off))) return false;
                    file_off += chunk_b;
                }
            }
            return true;
        }

        // Streaming VRAM -> stage_buf_[2] -> SSD path (used when Tier-1 max_slots == 0)
        const int batch = std::max(1, static_cast<int>(kStageBufBytes / layer_compact_bytes));
        const size_t dev_layer_elems = static_cast<size_t>(ring_size) * (slot_bytes / sizeof(uint16_t));
        int prev_cnt = 0;
        int prev_buf = 0;
        for (int l0 = 0, step = 0; l0 < num_layers; l0 += batch, ++step) {
            int cnt = std::min(batch, num_layers - l0);
            int cur_buf = step & 1;
            copy_ring_d2h(reinterpret_cast<uint16_t*>(stage_buf_[cur_buf]),
                          d_ring_src + static_cast<size_t>(l0) * dev_layer_elems,
                          cnt, ring_size, win_len, slot_bytes, win_start, win_len, stream);
            hip_check_pc(hipEventRecord(stage_done_[cur_buf], stream), "tier2 swa d2h record");

            if (step > 0) {
                hip_check_pc(hipEventSynchronize(stage_done_[prev_buf]), "tier2 swa d2h sync");
                size_t pb = static_cast<size_t>(prev_cnt) * layer_compact_bytes;
                fh.update(stage_buf_[prev_buf], pb);
                if (!pwrite_full(fd, stage_buf_[prev_buf], pb, static_cast<off_t>(file_off))) return false;
                file_off += pb;
            }
            prev_cnt = cnt;
            prev_buf = cur_buf;
        }
        if (prev_cnt > 0) {
            hip_check_pc(hipEventSynchronize(stage_done_[prev_buf]), "tier2 swa d2h sync last");
            size_t pb = static_cast<size_t>(prev_cnt) * layer_compact_bytes;
            fh.update(stage_buf_[prev_buf], pb);
            if (!pwrite_full(fd, stage_buf_[prev_buf], pb, static_cast<off_t>(file_off))) return false;
            file_off += pb;
        }
        return true;
    };

    // 3c. Write Main SWA (39 layers K + V)
    // Only reuse Tier-1 host buffers when their captured [win_start, win_len) matches this anchor's exact window!
    const SwaSnapshotSlot* valid_t1 =
        (tier1_slot && tier1_slot->occupied &&
         tier1_slot->win_start == win_start && tier1_slot->win_len == win_len)
            ? tier1_slot
            : nullptr;

    uint64_t cur_off = main_swa_off;
    constexpr size_t kMainSlotBytes =
        static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(uint16_t);
    if (ok) {
        ok = write_swa_tensor(valid_t1 ? valid_t1->h_main_k : nullptr,
                              target.kv_pool().local_k_ptr(),
                              HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                              kMainSlotBytes, cur_off, main_swa_fh);
    }
    if (ok) {
        ok = write_swa_tensor(valid_t1 ? valid_t1->h_main_v : nullptr,
                              target.kv_pool().local_v_ptr(),
                              HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                              kMainSlotBytes, cur_off, main_swa_fh);
    }

    // 3d. Write Drafter SWA (5 layers K + V) when present
    if (ok && want_drafter && drafter != nullptr && drafter->is_loaded()) {
        const auto& dc = drafter->config();
        const size_t draft_slot_bytes =
            static_cast<size_t>(dc.num_key_value_heads) * dc.head_dim * sizeof(uint16_t);
        const uint16_t* h_dk = (valid_t1 && valid_t1->has_drafter) ? valid_t1->h_draft_k : nullptr;
        const uint16_t* h_dv = (valid_t1 && valid_t1->has_drafter) ? valid_t1->h_draft_v : nullptr;
        ok = write_swa_tensor(h_dk, drafter->kv_k_ring_ptr(),
                              dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                              draft_slot_bytes, cur_off, draft_swa_fh);
        if (ok) {
            ok = write_swa_tensor(h_dv, drafter->kv_v_ring_ptr(),
                                  dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                                  draft_slot_bytes, cur_off, draft_swa_fh);
        }
    }

    // 3e. Finalize & write DiskAnchorHeader at offset 0
    FastHash64 meta_fh;
    meta_fh.update(tokens.data(), tokens_bytes);
    if (num_full_blocks > 0) meta_fh.update(block_h128.data(), hashes_bytes);

    uint64_t ts_ns = now_epoch_ns();
    DiskAnchorHeader ahdr{};
    ahdr.magic = kDiskAnchorMagic;
    ahdr.version = kDiskFileVersion;
    ahdr.kv_format = kv_fmt;
    ahdr.seq_len = static_cast<uint32_t>(S);
    ahdr.win_start = static_cast<uint32_t>(win_start);
    ahdr.win_len = static_cast<uint32_t>(win_len);
    ahdr.has_drafter = want_drafter ? 1u : 0u;
    ahdr.anchor_kind = (anchor == SnapshotAnchor::TurnEnd) ? 1u : 0u;
    ahdr.num_full_blocks = static_cast<uint32_t>(num_full_blocks);
    ahdr.tail_tokens = static_cast<uint32_t>(tail_tokens);
    ahdr.tail_kv_bytes = static_cast<uint32_t>(tail_kv_bytes);
    ahdr.anchor_hash_lo = anc_h.lo;
    ahdr.anchor_hash_hi = anc_h.hi;
    ahdr.last_used_ns = ts_ns;
    ahdr.main_swa_bytes = main_swa_bytes;
    ahdr.draft_swa_bytes = draft_swa_bytes;
    ahdr.meta_checksum = meta_fh.finalize();
    ahdr.tail_checksum = tail_csum;
    ahdr.main_swa_checksum = main_swa_fh.finalize();
    ahdr.draft_swa_checksum = want_drafter ? draft_swa_fh.finalize() : 0ULL;
    std::memcpy(ahdr.weights_sha256, wsha.data(), 64);

    if (ok) {
        ok = pwrite_full(fd, &ahdr, sizeof(ahdr), 0);
    }
    sync_and_drop_page_cache(fd);
    ::close(fd);

    if (!ok) {
        (void)::unlink(anc_tmp_path.c_str());
        throw std::runtime_error("PrefixCache: failed to write anchor file: " + anc_tmp_path);
    }
    if (::rename(anc_tmp_path.c_str(), anc_final_path.c_str()) != 0) {
        (void)::unlink(anc_tmp_path.c_str());
        throw std::runtime_error("PrefixCache: failed to rename anchor file: " + anc_final_path);
    }

    const uint64_t total_anchor_bytes = draft_swa_off + draft_swa_bytes;

    // 4. Commit metadata to in-memory index (updating refcounts & disk_bytes_used_)
    if (existing_idx >= 0) {
        auto& ea = disk_anchors_[static_cast<size_t>(existing_idx)];
        if (disk_bytes_used_ >= ea.file_bytes) disk_bytes_used_ -= ea.file_bytes;
        else disk_bytes_used_ = 0;
        ea.file_bytes = total_anchor_bytes;
        ea.has_drafter = want_drafter;
        ea.anchor = anchor;
        ea.last_used_tick = ++tick_;
        ea.last_used_ns = ts_ns;
        ea.tail_offset = tail_off;
        ea.tail_tokens = static_cast<uint32_t>(tail_tokens);
        ea.tail_kv_bytes = static_cast<uint32_t>(tail_kv_bytes);
        ea.main_swa_offset = main_swa_off;
        ea.main_swa_bytes = main_swa_bytes;
        ea.draft_swa_offset = draft_swa_off;
        ea.draft_swa_bytes = draft_swa_bytes;
        ea.tail_checksum = tail_csum;
        ea.main_swa_checksum = ahdr.main_swa_checksum;
        ea.draft_swa_checksum = ahdr.draft_swa_checksum;
        disk_bytes_used_ += total_anchor_bytes;
    } else {
        DiskAnchorEntry ae;
        ae.hash_hex = anc_hex;
        ae.file_path = anc_final_path;
        ae.weights_sha256 = wsha;
        ae.kv_format = kv_fmt;
        ae.seq_len = S;
        ae.win_start = win_start;
        ae.win_len = win_len;
        ae.has_drafter = want_drafter;
        ae.anchor = anchor;
        ae.file_bytes = total_anchor_bytes;
        ae.last_used_tick = ++tick_;
        ae.last_used_ns = ts_ns;
        ae.tail_offset = tail_off;
        ae.tail_tokens = static_cast<uint32_t>(tail_tokens);
        ae.tail_kv_bytes = static_cast<uint32_t>(tail_kv_bytes);
        ae.main_swa_offset = main_swa_off;
        ae.main_swa_bytes = main_swa_bytes;
        ae.draft_swa_offset = draft_swa_off;
        ae.draft_swa_bytes = draft_swa_bytes;
        ae.tail_checksum = tail_csum;
        ae.main_swa_checksum = ahdr.main_swa_checksum;
        ae.draft_swa_checksum = ahdr.draft_swa_checksum;
        ae.tokens = tokens;
        ae.block_hashes = std::move(block_hex);

        for (const auto& bh : ae.block_hashes) {
            disk_blocks_[bh].ref_count++;
        }
        disk_bytes_used_ += total_anchor_bytes;
        disk_anchors_.push_back(std::move(ae));
    }

    // 5. Enforce --disk-cache-gb LRU quota (cleaning unreferenced .gkv blocks!)
    enforce_disk_quota(anc_hex);
}

// ============================================================================
// Tier-2 NVMe SSD Pipelined Double-Buffered Restore + Tier-1 Promotion
// ============================================================================

bool PrefixCache::restore_tier2_anchor(
    GlimmerModel& target,
    DFlash2Runner* drafter,
    DiskAnchorEntry& anchor,
    int L_vram,
    int best_L,
    bool restore_drafter,
    hipStream_t stream,
    double& out_restore_ms,
    int& out_promoted_slot) {
    out_restore_ms = 0.0;
    out_promoted_slot = -1;
    ensure_stage_alloc();

    auto t0 = std::chrono::steady_clock::now();

    const uint32_t kv_fmt = anchor.kv_format;
    const size_t block_payload_bytes = global_kv_payload_bytes(kv_fmt, kDiskBlockTokens);
    const int L_global_aligned = (L_vram / kDiskBlockTokens) * kDiskBlockTokens;
    const int first_block = L_global_aligned / kDiskBlockTokens;
    const int end_block = std::min(static_cast<int>(anchor.block_hashes.size()),
                                   (best_L + kDiskBlockTokens - 1) / kDiskBlockTokens);

    // 1. Pipelined double-buffered restore of Global KV blocks [first_block .. end_block)
    bool buf_in_flight[2] = {false, false};
    bool vram_touched = false;
    SwaSnapshotSlot* promo_slot = nullptr;

    auto invalidate_partial_restore = [&]() {
        for (int i = 0; i < 2; ++i) {
            if (buf_in_flight[i]) {
                (void)hipEventSynchronize(stage_done_[i]);
                buf_in_flight[i] = false;
            }
        }
        if (vram_touched) {
            live_main_valid_ = false;
            live_draft_valid_ = false;
            active_tokens_.clear();
            dirty_main_end_ = 0;
            live_main_start_ = 0;
            active_draft_len_ = 0;
            dirty_draft_end_ = 0;
            live_draft_start_ = 0;
        }
        if (promo_slot) {
            promo_slot->occupied = false;
            promo_slot->has_drafter = false;
            promo_slot->seq_len = 0;
            promo_slot->win_start = 0;
            promo_slot->win_len = 0;
            promo_slot->tokens.clear();
        }
    };

    for (int b = first_block, step = 0; b < end_block; ++b, ++step) {
        const int cur_buf = step & 1;
        if (buf_in_flight[cur_buf]) {
            hip_check_pc(hipEventSynchronize(stage_done_[cur_buf]), "tier2 block h2d wait");
            buf_in_flight[cur_buf] = false;
        }

        const std::string& bhex = anchor.block_hashes[static_cast<size_t>(b)];
        std::string bpath = (fs::path(disk_blocks_dir_) / (bhex + ".gkv")).string();
        int fd = ::open(bpath.c_str(), O_RDONLY);
        if (fd < 0) {
            invalidate_partial_restore();
            return false;
        }

        DiskBlockHeader bhdr{};
        bool ok = pread_full(fd, &bhdr, sizeof(bhdr), 0) &&
                  bhdr.magic == kDiskBlockMagic &&
                  bhdr.version == kDiskFileVersion &&
                  bhdr.kv_format == kv_fmt &&
                  bhdr.block_index == static_cast<uint32_t>(b) &&
                  bhdr.payload_bytes == block_payload_bytes &&
                  std::memcmp(bhdr.weights_sha256, anchor.weights_sha256.data(), 64) == 0 &&
                  std::memcmp(bhdr.tokens, anchor.tokens.data() + static_cast<size_t>(b) * kDiskBlockTokens,
                              static_cast<size_t>(kDiskBlockTokens) * sizeof(int32_t)) == 0 &&
                  pread_full(fd, stage_buf_[cur_buf], block_payload_bytes, static_cast<off_t>(sizeof(DiskBlockHeader)));
        drop_page_cache(fd);
        ::close(fd);

        if (!ok || FastHash64::compute(stage_buf_[cur_buf], block_payload_bytes) != bhdr.payload_checksum) {
            invalidate_partial_restore();
            return false;
        }

        const int block_start = b * kDiskBlockTokens;
        const int copy_cnt = std::min(kDiskBlockTokens, best_L - block_start);
        transfer_global_kv_2d(target.kv_pool(), kv_fmt, block_start, kDiskBlockTokens, copy_cnt,
                              stage_buf_[cur_buf], /*d2h=*/false, stream);
        hip_check_pc(hipEventRecord(stage_done_[cur_buf], stream), "tier2 block h2d record");
        buf_in_flight[cur_buf] = true;
        vram_touched = true;
    }

    // 2. Open anchor manifest for tail Global KV + SWA rings
    int afd = ::open(anchor.file_path.c_str(), O_RDONLY);
    if (afd < 0) {
        invalidate_partial_restore();
        return false;
    }

    auto abort_anchor = [&]() -> bool {
        drop_page_cache(afd);
        ::close(afd);
        invalidate_partial_restore();
        return false;
    };

    int next_buf = 0;
    auto acquire_buf = [&]() -> int {
        int b = next_buf;
        next_buf ^= 1;
        if (buf_in_flight[b]) {
            hip_check_pc(hipEventSynchronize(stage_done_[b]), "tier2 stage wait");
            buf_in_flight[b] = false;
        }
        return b;
    };

    // 2a. Restore unaligned tail Global KV if best_L extends past the full blocks!
    const int tail_base = static_cast<int>(anchor.block_hashes.size()) * kDiskBlockTokens;
    if (best_L > tail_base && anchor.tail_tokens > 0) {
        int b = acquire_buf();
        if (!pread_full(afd, stage_buf_[b], anchor.tail_kv_bytes, static_cast<off_t>(anchor.tail_offset))) {
            return abort_anchor();
        }
        if (FastHash64::compute(stage_buf_[b], anchor.tail_kv_bytes) != anchor.tail_checksum) {
            return abort_anchor();
        }
        const int copy_cnt = std::min(static_cast<int>(anchor.tail_tokens), best_L - tail_base);
        transfer_global_kv_2d(target.kv_pool(), kv_fmt, tail_base,
                              static_cast<int>(anchor.tail_tokens), copy_cnt,
                              stage_buf_[b], /*d2h=*/false, stream);
        hip_check_pc(hipEventRecord(stage_done_[b], stream), "tier2 tail h2d record");
        buf_in_flight[b] = true;
        vram_touched = true;
    }

    // 2b. Prepare optional Tier-1 slot promotion (so follow-up turns immediately hit Tier-0/Tier-1!)
    int promo_idx = -1;
    std::vector<int32_t> promo_tokens;
    uint64_t promo_hash = 0;
    if (max_slots_ > 0) {
        promo_tokens.assign(anchor.tokens.begin(), anchor.tokens.begin() + best_L);
        promo_hash = hash_tokens(promo_tokens.data(), promo_tokens.size());
        promo_idx = select_slot_for_save(promo_tokens, promo_hash);
        if (promo_idx >= 0) {
            promo_slot = &slots_[static_cast<size_t>(promo_idx)];
            promo_slot->ensure_main_alloc();
            if (restore_drafter) promo_slot->ensure_draft_alloc();
        }
    }

    const int restore_len = best_L - anchor.win_start;
    const int win_len = anchor.win_len;
    const int W = HybridKvPool::kSlidingWindow;

    // Pipelined double-buffered SWA tensor restore: pread strip into stage_[b], launch H2D DMA,
    // and populate Tier-1 host slot in parallel while GPU DMA reads stage_[b]!
    auto restore_swa_tensor = [&](uint16_t* d_ring_dst,
                                  uint16_t* h_promo_dst,
                                  int num_layers,
                                  int ring_size,
                                  int host_win_max,
                                  size_t slot_bytes,
                                  uint64_t& file_off,
                                  FastHash64& fh) -> bool {
        const size_t layer_compact_bytes = static_cast<size_t>(win_len) * slot_bytes;
        const int batch = std::max(1, static_cast<int>(kStageBufBytes / layer_compact_bytes));
        const size_t dev_layer_elems = static_cast<size_t>(ring_size) * (slot_bytes / sizeof(uint16_t));
        const size_t host_pitch = static_cast<size_t>(host_win_max) * slot_bytes;
        auto* h_promo_bytes = reinterpret_cast<uint8_t*>(h_promo_dst);

        for (int l0 = 0; l0 < num_layers; l0 += batch) {
            int cnt = std::min(batch, num_layers - l0);
            int b = acquire_buf();
            size_t chunk_b = static_cast<size_t>(cnt) * layer_compact_bytes;
            if (!pread_full(afd, stage_buf_[b], chunk_b, static_cast<off_t>(file_off))) {
                return false;
            }
            file_off += chunk_b;
            fh.update(stage_buf_[b], chunk_b);

            copy_ring_h2d(d_ring_dst + static_cast<size_t>(l0) * dev_layer_elems,
                          reinterpret_cast<const uint16_t*>(stage_buf_[b]),
                          cnt, ring_size, win_len, slot_bytes, anchor.win_start, restore_len, stream);
            hip_check_pc(hipEventRecord(stage_done_[b], stream), "tier2 swa h2d record");
            buf_in_flight[b] = true;
            vram_touched = true;

            if (h_promo_bytes != nullptr) {
                const size_t copy_row_bytes = static_cast<size_t>(restore_len) * slot_bytes;
                for (int i = 0; i < cnt; ++i) {
                    std::memcpy(h_promo_bytes + static_cast<size_t>(l0 + i) * host_pitch,
                                stage_buf_[b] + static_cast<size_t>(i) * layer_compact_bytes,
                                copy_row_bytes);
                }
            }
        }
        return true;
    };

    // 2c. Restore Main SWA (39 layers K + V)
    FastHash64 main_swa_fh;
    uint64_t cur_off = anchor.main_swa_offset;
    constexpr size_t kMainSlotBytes =
        static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(uint16_t);
    if (!restore_swa_tensor(target.kv_pool().local_k_ptr(),
                            promo_slot ? promo_slot->h_main_k : nullptr,
                            HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                            kMainSlotBytes, cur_off, main_swa_fh)) {
        return abort_anchor();
    }
    if (!restore_swa_tensor(target.kv_pool().local_v_ptr(),
                            promo_slot ? promo_slot->h_main_v : nullptr,
                            HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                            kMainSlotBytes, cur_off, main_swa_fh)) {
        return abort_anchor();
    }
    if (main_swa_fh.finalize() != anchor.main_swa_checksum) {
        return abort_anchor();
    }

    // 2d. Restore Drafter SWA (5 layers K + V) when needed
    if (restore_drafter && anchor.has_drafter && drafter != nullptr && drafter->is_loaded()) {
        FastHash64 draft_swa_fh;
        cur_off = anchor.draft_swa_offset;
        const auto& dc = drafter->config();
        const size_t draft_slot_bytes =
            static_cast<size_t>(dc.num_key_value_heads) * dc.head_dim * sizeof(uint16_t);
        if (!restore_swa_tensor(drafter->kv_k_ring_ptr(),
                                promo_slot ? promo_slot->h_draft_k : nullptr,
                                dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                                draft_slot_bytes, cur_off, draft_swa_fh)) {
            return abort_anchor();
        }
        if (!restore_swa_tensor(drafter->kv_v_ring_ptr(),
                                promo_slot ? promo_slot->h_draft_v : nullptr,
                                dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                                draft_slot_bytes, cur_off, draft_swa_fh)) {
            return abort_anchor();
        }
        if (draft_swa_fh.finalize() != anchor.draft_swa_checksum) {
            return abort_anchor();
        }
    }

    drop_page_cache(afd);
    ::close(afd);

    hip_check_pc(hipStreamSynchronize(stream), "tier2 restore sync");
    auto t1 = std::chrono::steady_clock::now();
    out_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Update Tier-2 persistent LRU metadata
    anchor.last_used_tick = ++tick_;
    anchor.last_used_ns = now_epoch_ns();
    (void)::utimensat(AT_FDCWD, anchor.file_path.c_str(), nullptr, 0);

    // Promote into Tier-1 slot!
    if (promo_slot != nullptr) {
        promo_slot->occupied = true;
        promo_slot->anchor = anchor.anchor;
        promo_slot->last_used_tick = ++tick_;
        promo_slot->prefix_hash = promo_hash;
        promo_slot->tokens = std::move(promo_tokens);
        promo_slot->seq_len = best_L;
        promo_slot->win_start = anchor.win_start;
        promo_slot->win_len = restore_len;
        promo_slot->has_drafter = restore_drafter && anchor.has_drafter;
        out_promoted_slot = promo_idx;
    }

    // Promote live VRAM tracking state!
    active_tokens_.assign(anchor.tokens.begin(), anchor.tokens.begin() + best_L);
    live_main_valid_ = true;
    live_main_start_ = anchor.win_start;
    dirty_main_end_ = best_L;
    if (restore_drafter && anchor.has_drafter) {
        live_draft_valid_ = true;
        live_draft_start_ = anchor.win_start;
        active_draft_len_ = best_L;
        dirty_draft_end_ = best_L;
    } else {
        live_draft_valid_ = false;
        live_draft_start_ = 0;
        active_draft_len_ = 0;
        dirty_draft_end_ = 0;
    }
    target.kv_pool().set_seq_len(best_L);
    return true;
}

// ============================================================================
// Unified 3-Tier Lookup: Tier-0 (VRAM) -> Tier-1 (Host RAM) -> Tier-2 (NVMe SSD)
// ============================================================================

PrefixCacheLookup PrefixCache::prepare_prefix(
    GlimmerModel& target,
    DFlash2Runner* drafter,
    const std::vector<int32_t>& prompt_ids,
    bool need_drafter,
    hipStream_t stream) {
    struct StatsPub { PrefixCache* self; ~StatsPub() { self->publish_stats_snapshot(); } } pub{this};
    PrefixCacheLookup res;
    if (!stream) stream = target.default_stream();
    const int prompt_len = static_cast<int>(prompt_ids.size());
    total_prompt_tokens_ += static_cast<uint64_t>(std::max(0, prompt_len));

    if (!enabled_ || prompt_len <= 1 || (active_tokens_.empty() && (!disk_enabled_ || disk_anchors_.empty()))) {
        target.reset_kv();
        if (drafter) drafter->reset_cache();
        live_main_valid_ = false;
        live_main_start_ = 0;
        live_draft_valid_ = false;
        live_draft_start_ = 0;
        ++misses_;
        return res;
    }

    const int W = HybridKvPool::kSlidingWindow; // 2048

    // Clamp to prompt_len - 1 so forward_tokens always evaluates at least the final token for next-token logits!
    int L_vram = (live_main_valid_ && !active_tokens_.empty())
                     ? std::min(compute_lcp(active_tokens_, prompt_ids), prompt_len - 1)
                     : 0;

    // --- 1. Evaluate Tier-0 candidate (Live VRAM Global KV + Live VRAM SWA Rings: 0 ms restore) ---
    int tier0_L = 0;
    if (L_vram > 0) {
        const int first_needed = std::max(0, L_vram - W + 1);
        const bool main_ok = live_main_valid_ &&
                             (live_main_start_ <= first_needed) &&
                             (dirty_main_end_ - first_needed <= HybridKvPool::kLocalRingSize);
        const bool suffix_refills_drafter = (prompt_len - L_vram >= W);
        const bool draft_ok = !need_drafter || suffix_refills_drafter ||
                              (live_draft_valid_ &&
                               L_vram <= active_draft_len_ &&
                               (live_draft_start_ <= first_needed) &&
                               (dirty_draft_end_ - first_needed <= DFlash2Runner::kRingSize));
        if (main_ok && draft_ok) {
            tier0_L = L_vram;
        }
    }

    // --- 2. Evaluate Tier-1 candidate (Host-RAM LRU SWA Ring Snapshots + In-VRAM Global KV) ---
    int tier1_slot = -1;
    int tier1_L = 0;
    if (L_vram > tier0_L) {
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& s = slots_[i];
            if (!s.occupied || s.seq_len <= 0) continue;

            const int L_lim = std::min(L_vram, s.seq_len);
            if (L_lim <= tier1_L) continue;

            int L_cand = std::min(compute_lcp(s.tokens, prompt_ids), L_vram);
            if (L_cand <= tier1_L) continue;

            const int first_needed = std::max(0, L_cand - W + 1);
            if (s.win_start > first_needed) continue;

            const bool suffix_refills_drafter = (prompt_len - L_cand >= W);
            if (need_drafter && !suffix_refills_drafter && !s.has_drafter) continue;

            tier1_L = L_cand;
            tier1_slot = static_cast<int>(i);
        }
    }

    int best_mem_L = std::max(tier0_L, tier1_L);

    // --- 3. Evaluate Tier-2 NVMe SSD candidate (only beats Tier-0/Tier-1 if strictly longer!) ---
    if (disk_enabled_ && !disk_anchors_.empty() && best_mem_L < prompt_len - 1) {
        const std::string& wsha = target.fitq_file().weights_sha256();
        const uint32_t kv_fmt = kv_format_id(target.kv_pool().mode());

        // Loop allows graceful retry if a candidate disk file was externally corrupted/deleted
        while (true) {
            int tier2_idx = -1;
            int tier2_L = best_mem_L;
            for (size_t i = 0; i < disk_anchors_.size(); ++i) {
                const auto& a = disk_anchors_[i];
                if (a.kv_format != kv_fmt || a.weights_sha256 != wsha) continue;
                if (a.seq_len <= tier2_L) continue;

                int L_cand = std::min(compute_lcp(a.tokens, prompt_ids), prompt_len - 1);
                if (L_cand <= tier2_L) continue;

                const int first_needed = std::max(0, L_cand - W + 1);
                if (a.win_start > first_needed) continue;

                const bool suffix_refills_drafter = (prompt_len - L_cand >= W);
                if (need_drafter && !suffix_refills_drafter && !a.has_drafter) continue;

                if (!anchor_blocks_present(a)) continue;

                tier2_L = L_cand;
                tier2_idx = static_cast<int>(i);
            }

            if (tier2_idx < 0 || tier2_L <= best_mem_L) break;

            auto& anc = disk_anchors_[static_cast<size_t>(tier2_idx)];
            const bool restore_drafter = (need_drafter && anc.has_drafter &&
                                          drafter != nullptr && drafter->is_loaded() &&
                                          (prompt_len - tier2_L < W));
            double restore_ms = 0.0;
            int promo_slot = -1;
            if (restore_tier2_anchor(target, drafter, anc, L_vram, tier2_L,
                                     restore_drafter, stream, restore_ms, promo_slot)) {
                ++tier2_hits_;
                total_tier2_restore_ms_ += restore_ms;
                total_saved_tokens_ += static_cast<uint64_t>(tier2_L);
                res.tier = PrefixCacheTier::Tier2;
                res.hit_tokens = tier2_L;
                res.restore_ms = restore_ms;
                res.snapshot_slot = promo_slot;
                return res;
            }
            // Corrupt/missing file on disk: drop this anchor from index and try next best candidate!
            // If restore_tier2_anchor touched VRAM before aborting, invalidate in-memory fallback candidates too.
            if (!live_main_valid_) {
                L_vram = 0;
                tier0_L = 0;
                tier1_L = 0;
                tier1_slot = -1;
                best_mem_L = 0;
            }
            remove_disk_anchor_at(static_cast<size_t>(tier2_idx), /*delete_file=*/false);
        }
    }

    // --- 4. Execute winning Tier-0 hit ---
    if (tier0_L > 0 && tier0_L >= tier1_L) {
        target.kv_pool().set_seq_len(tier0_L);
        ++tier0_hits_;
        total_saved_tokens_ += static_cast<uint64_t>(tier0_L);
        res.tier = PrefixCacheTier::Tier0;
        res.hit_tokens = tier0_L;
        res.restore_ms = 0.0;
        res.snapshot_slot = -1;
        return res;
    }

    // --- 5. Execute winning Tier-1 hit ---
    if (tier1_slot >= 0 && tier1_L > 0) {
        auto& s = slots_[static_cast<size_t>(tier1_slot)];
        const int restore_len = tier1_L - s.win_start;
        const bool restore_drafter = (need_drafter && s.has_drafter &&
                                      drafter != nullptr && drafter->is_loaded() &&
                                      (prompt_len - tier1_L < W));

        auto t0 = std::chrono::steady_clock::now();

        constexpr size_t kMainSlotBytes =
            static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(uint16_t);
        copy_ring_h2d(target.kv_pool().local_k_ptr(), s.h_main_k,
                      HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                      kMainSlotBytes, s.win_start, restore_len, stream);
        copy_ring_h2d(target.kv_pool().local_v_ptr(), s.h_main_v,
                      HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                      kMainSlotBytes, s.win_start, restore_len, stream);

        if (restore_drafter) {
            const auto& dc = drafter->config();
            const size_t draft_slot_bytes =
                static_cast<size_t>(dc.num_key_value_heads) * dc.head_dim * sizeof(uint16_t);
            copy_ring_h2d(drafter->kv_k_ring_ptr(), s.h_draft_k,
                          dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                          draft_slot_bytes, s.win_start, restore_len, stream);
            copy_ring_h2d(drafter->kv_v_ring_ptr(), s.h_draft_v,
                          dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                          draft_slot_bytes, s.win_start, restore_len, stream);
        }

        hip_check_pc(hipStreamSynchronize(stream), "tier1 restore sync");
        auto t1 = std::chrono::steady_clock::now();
        double restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        s.last_used_tick = ++tick_;
        live_main_valid_ = true;
        live_main_start_ = s.win_start;
        dirty_main_end_ = tier1_L;
        if (restore_drafter) {
            live_draft_valid_ = true;
            live_draft_start_ = s.win_start;
            active_draft_len_ = tier1_L;
            dirty_draft_end_ = tier1_L;
        } else {
            live_draft_valid_ = false;
            live_draft_start_ = 0;
            active_draft_len_ = 0;
            dirty_draft_end_ = 0;
        }
        target.kv_pool().set_seq_len(tier1_L);

        ++tier1_hits_;
        total_tier1_restore_ms_ += restore_ms;
        total_saved_tokens_ += static_cast<uint64_t>(tier1_L);
        res.tier = PrefixCacheTier::Tier1;
        res.hit_tokens = tier1_L;
        res.restore_ms = restore_ms;
        res.snapshot_slot = tier1_slot;
        return res;
    }

    // --- 6. Cold Miss ---
    target.reset_kv();
    if (drafter) drafter->reset_cache();
    live_main_valid_ = false;
    live_main_start_ = 0;
    live_draft_valid_ = false;
    live_draft_start_ = 0;
    ++misses_;
    return res;
}

void PrefixCache::commit_active_state(
    const std::vector<int32_t>& tokens,
    int dirty_main_end,
    bool drafter_synced,
    int drafter_len) {
    struct StatsPub { PrefixCache* self; ~StatsPub() { self->publish_stats_snapshot(); } } pub{this};
    if (!enabled_) return;
    const bool was_main_valid = live_main_valid_;
    const bool was_draft_valid = live_draft_valid_;
    active_tokens_ = tokens;
    const int n = static_cast<int>(tokens.size());
    live_main_valid_ = (n > 0);
    dirty_main_end_ = std::max(n, dirty_main_end);
    if (!live_main_valid_) {
        live_main_start_ = 0;
    } else {
        int base_start = was_main_valid ? live_main_start_ : 0;
        live_main_start_ = std::max(base_start, std::max(0, dirty_main_end_ - HybridKvPool::kLocalRingSize));
    }
    live_draft_valid_ = drafter_synced && (drafter_len > 0);
    active_draft_len_ = drafter_synced ? drafter_len : 0;
    dirty_draft_end_ = drafter_synced ? drafter_len : 0;
    if (!live_draft_valid_) {
        live_draft_start_ = 0;
    } else {
        int base_dstart = was_draft_valid ? live_draft_start_ : 0;
        live_draft_start_ = std::max(base_dstart, std::max(0, dirty_draft_end_ - DFlash2Runner::kRingSize));
    }
}

void PrefixCache::notify_aborted(
    const std::vector<int32_t>& partial_tokens,
    int clean_prefix_len,
    int dirty_main_end,
    bool drafter_synced,
    int drafter_len) {
    struct StatsPub { PrefixCache* self; ~StatsPub() { self->publish_stats_snapshot(); } } pub{this};
    if (!enabled_) return;
    const bool was_main_valid = live_main_valid_;
    const bool was_draft_valid = live_draft_valid_;
    int clamped = std::clamp(clean_prefix_len, 0, static_cast<int>(partial_tokens.size()));
    active_tokens_.assign(partial_tokens.begin(), partial_tokens.begin() + clamped);
    live_main_valid_ = (clamped > 0);
    dirty_main_end_ = std::max(clamped, dirty_main_end);
    if (!live_main_valid_) {
        live_main_start_ = 0;
    } else {
        int base_start = was_main_valid ? live_main_start_ : 0;
        live_main_start_ = std::max(base_start, std::max(0, dirty_main_end_ - HybridKvPool::kLocalRingSize));
    }
    live_draft_valid_ = drafter_synced && (drafter_len > 0);
    active_draft_len_ = drafter_synced ? drafter_len : 0;
    dirty_draft_end_ = drafter_synced ? drafter_len : 0;
    if (!live_draft_valid_) {
        live_draft_start_ = 0;
    } else {
        int base_dstart = was_draft_valid ? live_draft_start_ : 0;
        live_draft_start_ = std::max(base_dstart, std::max(0, dirty_draft_end_ - DFlash2Runner::kRingSize));
    }
}

double PrefixCache::save_snapshot(
    const GlimmerModel& target,
    const DFlash2Runner* drafter,
    const std::vector<int32_t>& tokens,
    bool drafter_synced,
    SnapshotAnchor anchor,
    hipStream_t stream) {
    struct StatsPub { PrefixCache* self; ~StatsPub() { self->publish_stats_snapshot(); } } pub{this};
    if (!enabled_ || (max_slots_ <= 0 && !disk_enabled_) || tokens.empty()) return 0.0;
    if (!stream) stream = target.default_stream();

    const int S = static_cast<int>(tokens.size());
    const int W = HybridKvPool::kSlidingWindow; // 2048
    const int target_win_start = std::max(0, S - W);
    const int win_start = live_main_valid_ ? std::max(target_win_start, live_main_start_) : target_win_start;
    const int win_len = S - win_start;
    if (win_len <= 0) return 0.0;

    const bool want_drafter =
        (drafter_synced && drafter != nullptr && drafter->is_loaded() &&
         (!live_draft_valid_ || live_draft_start_ <= win_start));
    auto t0 = std::chrono::steady_clock::now();

    SwaSnapshotSlot* captured_slot = nullptr;

    if (max_slots_ > 0) {
        const uint64_t h = hash_tokens(tokens.data(), tokens.size());
        const int slot_idx = select_slot_for_save(tokens, h);
        if (slot_idx >= 0) {
            auto& s = slots_[static_cast<size_t>(slot_idx)];
            captured_slot = &s;

            // Skip redundant D2H copy ONLY if this exact prefix AND SWA window [win_start, win_len)
            // are already cached with equal or richer state!
            if (s.occupied && s.seq_len == S && s.win_start == win_start && s.win_len == win_len &&
                s.prefix_hash == h && s.tokens == tokens &&
                (!want_drafter || s.has_drafter)) {
                s.last_used_tick = ++tick_;
            } else {
                s.ensure_main_alloc();
                if (want_drafter) {
                    s.ensure_draft_alloc();
                }

                // Save 39 Main SWA layers (<= 78.0 MiB)
                constexpr size_t kMainSlotBytes =
                    static_cast<size_t>(HybridKvPool::kNumKvHeads) * HybridKvPool::kHeadDim * sizeof(uint16_t);
                copy_ring_d2h(s.h_main_k, target.kv_pool().local_k_ptr(),
                              HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                              kMainSlotBytes, win_start, win_len, stream);
                copy_ring_d2h(s.h_main_v, target.kv_pool().local_v_ptr(),
                              HybridKvPool::kNumLocalLayers, HybridKvPool::kLocalRingSize, W,
                              kMainSlotBytes, win_start, win_len, stream);

                // Save 5 Drafter SWA layers (<= 40.0 MiB)
                if (want_drafter) {
                    const auto& dc = drafter->config();
                    const size_t draft_slot_bytes =
                        static_cast<size_t>(dc.num_key_value_heads) * dc.head_dim * sizeof(uint16_t);
                    copy_ring_d2h(s.h_draft_k, drafter->kv_k_ring_ptr(),
                                  dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                                  draft_slot_bytes, win_start, win_len, stream);
                    copy_ring_d2h(s.h_draft_v, drafter->kv_v_ring_ptr(),
                                  dc.num_hidden_layers, DFlash2Runner::kRingSize, dc.sliding_window,
                                  draft_slot_bytes, win_start, win_len, stream);
                }

                hip_check_pc(hipStreamSynchronize(stream), "save_snapshot sync");

                s.occupied = true;
                s.anchor = anchor;
                s.last_used_tick = ++tick_;
                s.prefix_hash = h;
                s.tokens = tokens;
                s.seq_len = S;
                s.win_start = win_start;
                s.win_len = win_len;
                s.has_drafter = want_drafter;
            }
        }
    }

    // Persist delta 256-token Global KV blocks + atomic SWA anchor to Tier-2 NVMe SSD
    if (disk_enabled_) {
        auto td0 = std::chrono::steady_clock::now();
        save_disk_snapshot(target, drafter, tokens, want_drafter, anchor, win_start, win_len, captured_slot, stream);
        auto td1 = std::chrono::steady_clock::now();
        ++disk_save_count_;
        total_disk_save_ms_ += std::chrono::duration<double, std::milli>(td1 - td0).count();
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++save_count_;
    total_save_ms_ += ms;
    return ms;
}

// ============================================================================
// Inspection Helpers for Midnight Date Pinning & Token-ID Continuity Registry
// ============================================================================

std::vector<std::vector<int32_t>> PrefixCache::cached_prefix_heads(size_t max_tokens) const {
    std::vector<std::vector<int32_t>> heads;
    if (!enabled_ || max_tokens == 0) return heads;

    auto add_head = [&](const std::vector<int32_t>& toks) {
        if (toks.empty()) return;
        size_t n = std::min(toks.size(), max_tokens);
        std::vector<int32_t> head(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(n));
        for (const auto& existing : heads) {
            if (existing == head) return;
        }
        heads.push_back(std::move(head));
    };

    add_head(active_tokens_);
    for (const auto& s : slots_) {
        if (s.occupied) add_head(s.tokens);
    }
    for (const auto& a : disk_anchors_) {
        add_head(a.tokens);
    }
    return heads;
}

int PrefixCache::best_lcp_any_tier(const std::vector<int32_t>& prompt_ids) const {
    if (!enabled_ || prompt_ids.empty()) return 0;
    int best = 0;
    if (!active_tokens_.empty()) {
        best = std::max(best, compute_lcp(active_tokens_, prompt_ids));
    }
    for (const auto& s : slots_) {
        if (s.occupied) {
            best = std::max(best, compute_lcp(s.tokens, prompt_ids));
        }
    }
    for (const auto& a : disk_anchors_) {
        best = std::max(best, compute_lcp(a.tokens, prompt_ids));
    }
    return best;
}

void PrefixCache::register_token_sequence(
    const std::string& key,
    std::vector<int32_t> token_ids,
    int prompt_len,
    std::string pinned_date) {
    if (key.empty() || token_ids.empty()) return;

    auto it = continuity_entries_.find(key);
    if (it != continuity_entries_.end()) {
        it->second.token_ids = std::move(token_ids);
        it->second.prompt_len = prompt_len;
        it->second.pinned_date = std::move(pinned_date);
        it->second.last_used_tick = ++tick_;
        return;
    }

    if (continuity_entries_.size() >= kMaxContinuityEntries) {
        auto victim = continuity_entries_.begin();
        for (auto cur = continuity_entries_.begin(); cur != continuity_entries_.end(); ++cur) {
            if (cur->second.last_used_tick < victim->second.last_used_tick) {
                victim = cur;
            }
        }
        continuity_entries_.erase(victim);
    }

    TokenContinuityEntry e;
    e.key = key;
    e.token_ids = std::move(token_ids);
    e.prompt_len = prompt_len;
    e.pinned_date = std::move(pinned_date);
    e.last_used_tick = ++tick_;
    continuity_entries_.emplace(key, std::move(e));
}

std::string PrefixCache::register_signed_tokens(
    const std::vector<int32_t>& token_ids,
    int prompt_len,
    std::string pinned_date) {
    Sha256 sha;
    const char tag[12] = "GLMSIG_V1__";
    sha.update(tag, sizeof(tag));
    if (!token_ids.empty()) {
        sha.update(token_ids.data(), token_ids.size() * sizeof(int32_t));
    }
    std::string sig = "glmsig_" + sha.final_hex().substr(0, 32);
    register_token_sequence(sig, token_ids, prompt_len, std::move(pinned_date));
    return sig;
}

bool PrefixCache::lookup_token_sequence(const std::string& key, TokenContinuityEntry& out) {
    auto it = continuity_entries_.find(key);
    if (it == continuity_entries_.end()) return false;
    it->second.last_used_tick = ++tick_;
    out = it->second;
    return true;
}

bool PrefixCache::has_token_sequence(const std::string& key) const {
    return continuity_entries_.find(key) != continuity_entries_.end();
}

void PrefixCache::clear_token_continuity() {
    continuity_entries_.clear();
}

std::vector<int32_t> PrefixCache::splice_continuation_tokens(
    const std::vector<int32_t>& prior_tokens,
    const std::vector<int32_t>& delta_tokens,
    int32_t boundary_token) {
    std::vector<int32_t> out;
    bool need_boundary = (boundary_token >= 0 &&
                          !prior_tokens.empty() &&
                          prior_tokens.back() != boundary_token &&
                          (delta_tokens.empty() || delta_tokens.front() != boundary_token));
    out.reserve(prior_tokens.size() + (need_boundary ? 1 : 0) + delta_tokens.size());
    out.insert(out.end(), prior_tokens.begin(), prior_tokens.end());
    if (need_boundary) out.push_back(boundary_token);
    out.insert(out.end(), delta_tokens.begin(), delta_tokens.end());
    return out;
}

} // namespace glimmer
