#include "fitq_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace glimmer {

namespace {

constexpr FitqCodeSpec kCodeSpecs[] = {
    {FitqCode::T2,   "t2",   2, 4, 32,  8, 16, 32347, 0, 0, 0, 0u, 0u},
    {FitqCode::T2P5, "t2p5", 2, 4, 32, 10, 20, 32347, 0, 0, 0, 0u, 0u},
    {FitqCode::T3,   "t3",   3, 4, 32, 12, 24, 32347, 0, 0, 0, 0u, 0u},
    {FitqCode::T3P5, "t3p5", 3, 4, 24, 14, 28,  5376, 6, 2, 1, 1u, 4u},
    {FitqCode::T4,   "t4",   4, 4, 32, 16, 32,  7296, 8, 2, 0, 1u, 4u},
    {FitqCode::T5,   "t5",   5, 4, 32, 20, 40, 29312, 8, 3, 0, 4u, 7u},
    {FitqCode::T6,   "t6",   6, 4, 32, 24, 48, 28800, 8, 4, 0, 4u, 3u},
};

inline uint32_t stream_bit_ref(const uint32_t* w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

inline uint32_t window_ref(const uint32_t* w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) s = (s << 1) | stream_bit_ref(w, B, e - L + i);
    return s;
}

inline uint32_t word_syav_ref(uint32_t x, int t) {
    static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t fitq_coarse_q2_ref(uint32_t x, int phase) {
    static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    uint32_t A = x * K0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t fitq_coarse_q3_ref(uint32_t x, int phase) {
    static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    uint32_t A = x * K0[phase & 3];
    uint32_t B = x * K1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fitq_fine_word_ref(const uint32_t* wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

inline size_t dtype_itemsize(const std::string& dt) {
    if (dt == "BOOL" || dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
    if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2;
    if (dt == "U32" || dt == "I32" || dt == "F32") return 4;
    if (dt == "U64" || dt == "I64" || dt == "F64") return 8;
    return 0;
}

inline bool is_power_of_two(int64_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

inline void hip_check_loader(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}

// Stream file range directly to GPU VRAM via a small reusable pinned host buffer,
// avoiding mmap page-table/HSA pinning RSS bloat on 22 GiB host!
void stream_fd_to_gpu(int fd, uint64_t file_offset, void* d_dst, size_t nbytes) {
    static constexpr size_t kChunk = 16 * 1024 * 1024;
    static void* h_stage = nullptr;
    if (!h_stage) {
        hip_check_loader(hipHostMalloc(&h_stage, kChunk, hipHostMallocDefault), "hipHostMalloc(stage)");
    }
    size_t done = 0;
    while (done < nbytes) {
        size_t take = std::min(kChunk, nbytes - done);
        size_t r_tot = 0;
        while (r_tot < take) {
            ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_stage) + r_tot, take - r_tot,
                                static_cast<off_t>(file_offset + done + r_tot));
            if (r <= 0) throw std::runtime_error("FITQ: pread failed during GPU upload");
            r_tot += static_cast<size_t>(r);
        }
        hip_check_loader(hipMemcpy(static_cast<uint8_t*>(d_dst) + done, h_stage, take, hipMemcpyHostToDevice),
                         "hipMemcpy(streamed H2D)");
        done += take;
    }
    ::posix_fadvise(fd, static_cast<off_t>(file_offset), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
}

} // namespace

const FitqCodeSpec* fitq_code_spec(const std::string& name) {
    for (const auto& s : kCodeSpecs) {
        if (name == s.name) return &s;
    }
    return nullptr;
}

const FitqCodeSpec* fitq_code_spec(FitqCode code) {
    int idx = static_cast<int>(code);
    if (idx < 0 || idx >= static_cast<int>(sizeof(kCodeSpecs) / sizeof(kCodeSpecs[0]))) return nullptr;
    return &kCodeSpecs[idx];
}

int fitq_check_pad_bits(const FitqCodeSpec& c, const uint32_t* w, int nvals) {
    if (nvals <= 0 || (nvals & 31)) return 3;
    int n_steps = nvals / c.V;
    if (c.f_bits) {
        long B_c = static_cast<long>(n_steps) * c.kS_c;
        int W_c = static_cast<int>((B_c + 31L) / 32L);
        int cpad = static_cast<int>(32L * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    long B = static_cast<long>(n_steps) * c.kS;
    int nw = static_cast<int>((B + 31L) / 32L);
    int pad = static_cast<int>(32L * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

void fitq_decode_ring_cpu(const FitqCodeSpec& c, const uint32_t* w, int nvals, uint8_t* q) {
    int n_steps = nvals / c.V;
    if (c.f_bits) {
        long B_c = static_cast<long>(n_steps) * c.kS_c;
        int W_c = static_cast<int>((B_c + 31L) / 32L);
        const uint32_t* wf = w + W_c;
        for (int t = 0; t < n_steps; ++t) {
            uint32_t x = window_ref(w, B_c, static_cast<long>(t + 1) * c.kS_c, c.L);
            uint32_t cv = c.is_q2 ? fitq_coarse_q2_ref(x, t) : fitq_coarse_q3_ref(x, t);
            uint32_t fv = fitq_fine_word_ref(wf, t, c.f_bits);
            uint32_t r = c.sc * cv + c.delta * fv;
            for (int v = 0; v < 4; ++v) q[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
        }
        return;
    }
    long B = static_cast<long>(n_steps) * c.kS;
    for (int t = 0; t < n_steps; ++t) {
        uint32_t r = word_syav_ref(window_ref(w, B, static_cast<long>(t + 1) * c.kS, c.L), t);
        for (int v = 0; v < c.V; ++v) q[t * c.V + v] = static_cast<uint8_t>(r >> (8 * v));
    }
}

void fitq_decode_tile_cpu(const FitqCodeSpec& c, const uint32_t* w, uint8_t q[256]) {
    fitq_decode_ring_cpu(c, w, 256, q);
}

float f16_bits_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 31) f = s | 0x7F800000u | (m << 13);
    else if (e) f = s | ((e + 112u) << 23) | (m << 13);
    else if (!m) f = s;
    else {
        e = 113u;
        while (!(m & 1024u)) { m <<= 1; --e; }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fitq_packed_weight_cpu(const FitqCodeSpec& c, uint8_t q, double unit, uint16_t s_row) {
    float v = (static_cast<float>(q) - static_cast<float>(c.centre256 / 256.0)) * static_cast<float>(unit);
    return v * f16_bits_to_f32(s_row);
}

void fitq_hadamard_f64_inplace(double* x, size_t n, size_t b) {
    if (b <= 1) return;
    double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(b));
    for (size_t base = 0; base < n; base += b) {
        double* blk = x + base;
        for (size_t len = 1; len < b; len <<= 1) {
            for (size_t i = 0; i < b; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    double u = blk[i + j];
                    double v = blk[i + j + len];
                    blk[i + j] = u + v;
                    blk[i + j + len] = u - v;
                }
            }
        }
        for (size_t i = 0; i < b; ++i) blk[i] *= inv_sqrt_b;
    }
}

void HostInt8RowTable::lookup_f32(int64_t row_idx, float* out) const {
    if (row_idx < 0 || row_idx >= rows) {
        throw std::out_of_range("HostInt8RowTable: row_idx out of range: " + std::to_string(row_idx));
    }
    float s = f16_bits_to_f32(scale[row_idx]);
    const uint8_t* row = u8 + row_idx * dim;
    for (int64_t c = 0; c < dim; ++c) {
        out[c] = s * static_cast<float>(static_cast<int>(row[c]) - 128);
    }
}

void HostInt8RowTable::lookup_bf16(int64_t row_idx, uint16_t* out) const {
    if (row_idx < 0 || row_idx >= rows) {
        throw std::out_of_range("HostInt8RowTable: row_idx out of range: " + std::to_string(row_idx));
    }
    float s = f16_bits_to_f32(scale[row_idx]);
    const uint8_t* row = u8 + row_idx * dim;
    for (int64_t c = 0; c < dim; ++c) {
        float v = s * static_cast<float>(static_cast<int>(row[c]) - 128);
        out[c] = f32_to_bf16_bits(v);
    }
}

FitqFile::~FitqFile() { close(); }

void FitqFile::close() {
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        ::munmap(const_cast<uint8_t*>(mmap_base_), file_size_);
        mmap_base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    payload_offset_ = 0;
    records_.clear();
    expected_tensor_sha256_.clear();
}

bool FitqFile::is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

void FitqFile::open(const std::string& path_or_folder, bool verify_payload) {
    close();
    fs::path p(path_or_folder);
    bool opened_via_folder = false;
    if (fs::is_directory(p)) {
        opened_via_folder = true;
        folder_path_ = p.string();
        std::vector<fs::path> fitq_files;
        for (const auto& ent : fs::directory_iterator(p)) {
            if (ent.is_regular_file() && ent.path().extension() == ".fitq") {
                fitq_files.push_back(ent.path());
            }
        }
        if (fitq_files.size() != 1) {
            throw std::runtime_error("FITQ folder must contain exactly one *.fitq file, found " +
                                     std::to_string(fitq_files.size()) + " in " + folder_path_);
        }
        file_path_ = fitq_files[0].string();
    } else {
        file_path_ = p.string();
        folder_path_ = p.parent_path().string();
    }

    fd_ = ::open(file_path_.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("FITQ: failed to open " + file_path_);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        close();
        throw std::runtime_error("FITQ: fstat failed on " + file_path_);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    if (file_size_ < 64) {
        close();
        throw std::runtime_error("FITQ: file too small (< 64 bytes): " + file_path_);
    }

    mmap_base_ = static_cast<const uint8_t*>(::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
    if (mmap_base_ == MAP_FAILED) {
        mmap_base_ = nullptr;
        close();
        throw std::runtime_error("FITQ: mmap failed on " + file_path_);
    }

    // Check magic & container version (§3.1)
    if (std::memcmp(mmap_base_, "FITQ", 4) != 0) {
        close();
        throw std::runtime_error("FITQ: invalid magic in " + file_path_);
    }
    uint32_t ver = 0;
    uint64_t H = 0;
    std::memcpy(&ver, mmap_base_ + 4, 4);
    std::memcpy(&H, mmap_base_ + 8, 8);
    if (ver != 1) {
        close();
        throw std::runtime_error("FITQ: unsupported container version " + std::to_string(ver));
    }
    if (H == 0 || ((16ULL + H) % 64ULL) != 0 || 16ULL + H > file_size_) {
        close();
        throw std::runtime_error("FITQ: invalid header length H=" + std::to_string(H));
    }
    payload_offset_ = 16ULL + H;

    // Strip trailing ASCII spaces and check minimal padding (§3.1, §3.2)
    const char* hptr = reinterpret_cast<const char*>(mmap_base_ + 16);
    size_t jlen = static_cast<size_t>(H);
    while (jlen > 0 && hptr[jlen - 1] == ' ') --jlen;
    size_t pad = static_cast<size_t>(H) - jlen;
    if (jlen == 0 || pad >= 64) {
        close();
        throw std::runtime_error("FITQ: non-minimal header space padding (pad=" + std::to_string(pad) + ")");
    }
    std::string hdr_text(hptr, jlen);
    parse_and_validate_header(hdr_text, opened_via_folder && verify_payload);

    if (verify_payload) {
        verify_all_payload_sha256_streaming();
    }
    // Keep OS page cache clean right after open
    advise_dontneed_all_payload();
}

void FitqFile::parse_and_validate_header(const std::string& hdr_text, bool verify_source_files) {
    header_ = JsonParser::parse(hdr_text, /*forbid_duplicate_keys=*/true);
    if (!header_.is_object()) throw std::runtime_error("FITQ: header is not a JSON object");

    // Top-level keys (§4.1): exactly format, meta, tensors, version
    const auto& top = header_.as_object();
    if (top.size() != 4 || !header_.contains("format") || !header_.contains("version") ||
        !header_.contains("meta") || !header_.contains("tensors")) {
        throw std::runtime_error("FITQ: invalid top-level keys");
    }
    if (header_.at("format").as_string() != "FITQ") {
        throw std::runtime_error("FITQ: header format != FITQ");
    }
    if (header_.at("version").as_int() != 1) {
        throw std::runtime_error("FITQ: header version != 1");
    }

    const auto& meta = header_.at("meta");
    if (!meta.is_object()) throw std::runtime_error("FITQ: meta must be an object");
    if (meta.contains("sizes") || meta.contains("stats")) {
        throw std::runtime_error("FITQ: 1.0 header must not contain meta.sizes or meta.stats");
    }

    // Integrity keys (§4.2.1)
    signature_ = meta.at("signature").as_string();
    weights_sha256_ = meta.at("weights_sha256").as_string();
    if (!is_hex64(signature_)) throw std::runtime_error("FITQ: invalid meta.signature");
    if (!is_hex64(weights_sha256_)) throw std::runtime_error("FITQ: invalid meta.weights_sha256");

    // Verify header signature (§4.2.1): replace 64 hex digits after "signature":" with 64 '0's
    {
        const std::string needle = "\"signature\":\"";
        size_t pos1 = hdr_text.find(needle);
        if (pos1 == std::string::npos || hdr_text.find(needle, pos1 + 1) != std::string::npos) {
            throw std::runtime_error("FITQ: \"signature\":\" must appear exactly once in header");
        }
        std::string masked = hdr_text;
        size_t val_pos = pos1 + needle.size();
        if (val_pos + 64 > masked.size() || masked.compare(val_pos, 64, signature_) != 0) {
            throw std::runtime_error("FITQ: signature mismatch in header text");
        }
        for (size_t i = 0; i < 64; ++i) masked[val_pos + i] = '0';
        std::string computed_sig = Sha256::hash_bytes(masked.data(), masked.size());
        if (computed_sig != signature_) {
            throw std::runtime_error("FITQ: meta.signature verification failed (expected " +
                                     signature_ + ", got " + computed_sig + ")");
        }
    }

    // Verify weights_sha256 (§4.2.1)
    const auto& tsha_val = meta.at("tensor_sha256");
    const auto& tensors_val = header_.at("tensors");
    if (!tsha_val.is_object() || !tensors_val.is_object() || tensors_val.as_object().empty()) {
        throw std::runtime_error("FITQ: invalid meta.tensor_sha256 or empty tensors");
    }
    {
        Sha256 wh;
        wh.update("{\"tensor_sha256\":");
        wh.update(hdr_text.data() + tsha_val.raw_start, tsha_val.raw_end - tsha_val.raw_start);
        wh.update(",\"tensors\":");
        wh.update(hdr_text.data() + tensors_val.raw_start, tensors_val.raw_end - tensors_val.raw_start);
        wh.update("}");
        std::string computed_wsha = wh.final_hex();
        if (computed_wsha != weights_sha256_) {
            throw std::runtime_error("FITQ: meta.weights_sha256 verification failed");
        }
    }

    // meta.names (§4.2.3)
    const auto& names_val = meta.at("names");
    if (!names_val.is_object() || names_val.as_object().size() != 4) {
        throw std::runtime_error("FITQ: meta.names must have exactly 4 keys");
    }
    names_.layers = names_val.at("layers").as_string();
    names_.experts = names_val.at("experts").as_string();
    names_.embedding = names_val.at("embedding").as_string();
    names_.head = names_val.at("head").as_string();
    if (names_.layers.empty() || names_.experts.empty() || names_.embedding.empty() || names_.head.empty()) {
        throw std::runtime_error("FITQ: meta.names values must be non-empty");
    }

    // Optional model metadata
    if (meta.contains("model") && meta.at("model").is_object()) {
        const auto& m = meta.at("model");
        if (m.contains("model_type") && m.at("model_type").is_string()) {
            model_type_ = m.at("model_type").as_string();
        }
        if (m.contains("config_sha256") && m.at("config_sha256").is_string()) {
            config_sha256_ = m.at("config_sha256").as_string();
        }
    }

    // Optional drafter metadata (§4.2.4)
    if (meta.contains("drafter") && meta.at("drafter").is_object()) {
        const auto& d = meta.at("drafter");
        drafter_meta_.present = true;
        const auto& tgt = d.at("target");
        drafter_meta_.target_model_type = tgt.at("model_type").as_string();
        drafter_meta_.target_config_sha256 = tgt.at("config_sha256").as_string();
        if (drafter_meta_.target_model_type.empty() || !is_hex64(drafter_meta_.target_config_sha256)) {
            throw std::runtime_error("FITQ: malformed drafter.target");
        }
        if (tgt.contains("weights_sha256") && !tgt.at("weights_sha256").is_null()) {
            drafter_meta_.target_weights_sha256 = tgt.at("weights_sha256").as_string();
            if (!is_hex64(drafter_meta_.target_weights_sha256)) {
                throw std::runtime_error("FITQ: malformed drafter.target.weights_sha256");
            }
        }
        if (d.contains("linear") && d.at("linear").is_string()) {
            drafter_meta_.linear_code = d.at("linear").as_string();
        }
    }

    // Optional source_files validation (§11.1)
    if (verify_source_files && meta.contains("source_files") && meta.at("source_files").is_object()) {
        std::vector<uint8_t> sha_buf(1024 * 1024);
        for (const auto& [fname, finfo] : meta.at("source_files").as_object()) {
            if (!finfo.is_object() || finfo.as_object().size() != 2 ||
                !finfo.contains("bytes") || !finfo.contains("sha256")) {
                throw std::runtime_error("FITQ: malformed meta.source_files entry: " + fname);
            }
            const std::string& expected_sha = finfo.at("sha256").as_string();
            if (!is_hex64(expected_sha)) {
                throw std::runtime_error("FITQ: invalid meta.source_files sha256: " + fname);
            }
            fs::path fp = fs::path(folder_path_) / fname;
            if (!fs::exists(fp)) {
                throw std::runtime_error("FITQ: missing source_file: " + fname);
            }
            uint64_t expected_sz = static_cast<uint64_t>(finfo.at("bytes").as_int());
            uint64_t actual_sz = fs::file_size(fp);
            if (actual_sz != expected_sz) {
                throw std::runtime_error("FITQ: source_file size mismatch: " + fname);
            }
            int sfd = ::open(fp.c_str(), O_RDONLY);
            if (sfd < 0) {
                throw std::runtime_error("FITQ: failed to open source_file: " + fname);
            }
            Sha256 sh;
            uint64_t total_read = 0;
            while (true) {
                ssize_t nr = ::read(sfd, sha_buf.data(), sha_buf.size());
                if (nr < 0) {
                    if (errno == EINTR) continue;
                    ::close(sfd);
                    throw std::runtime_error("FITQ: read error on source_file: " + fname);
                }
                if (nr == 0) break;
                sh.update(sha_buf.data(), static_cast<size_t>(nr));
                total_read += static_cast<uint64_t>(nr);
            }
            ::close(sfd);
            if (total_read != expected_sz) {
                throw std::runtime_error("FITQ: short read on source_file: " + fname);
            }
            if (sh.final_hex() != expected_sha) {
                throw std::runtime_error("FITQ: source_file sha256 mismatch: " + fname);
            }
        }
    }

    // tensor_sha256 map
    for (const auto& [tname, hval] : tsha_val.as_object()) {
        const std::string& h = hval.as_string();
        if (!is_hex64(h)) throw std::runtime_error("FITQ: invalid tensor_sha256 for " + tname);
        expected_tensor_sha256_.emplace(tname, h);
    }
    if (expected_tensor_sha256_.size() != tensors_val.as_object().size()) {
        throw std::runtime_error("FITQ: tensor_sha256 keys do not match tensors keys");
    }

    // Parse tensor records & check part layout (§3.3, §4.3, §5)
    uint64_t cursor = 0;
    uint64_t payload_size = file_size_ - payload_offset_;
    for (const auto& [tname, rval] : tensors_val.as_object()) {
        if (!expected_tensor_sha256_.count(tname)) {
            throw std::runtime_error("FITQ: missing tensor_sha256 for " + tname);
        }
        if (!rval.is_object()) throw std::runtime_error("FITQ: record not object: " + tname);

        FitqTensorRecord rec;
        rec.name = tname;
        rec.kind = rval.at("kind").as_string();
        rec.role = rval.at("role").as_string();
        rec.layer = static_cast<int>(rval.at("layer").as_int());
        for (const auto& d : rval.at("shape").as_array()) {
            int64_t dim = d.as_int();
            if (dim < 0) throw std::runtime_error("FITQ: negative dim in " + tname);
            rec.shape.push_back(dim);
        }
        const auto& pval = rval.at("parts");
        if (!pval.is_object() || pval.as_object().empty()) {
            throw std::runtime_error("FITQ: invalid parts in " + tname);
        }

        // Check part ordering, alignment, zero gaps (§3.3)
        for (const auto& [pname, pinfo] : pval.as_object()) {
            const auto& arr = pinfo.as_array();
            if (arr.size() != 2) throw std::runtime_error("FITQ: part must be [offset, nbytes]");
            uint64_t off = static_cast<uint64_t>(arr[0].as_int());
            uint64_t nb = static_cast<uint64_t>(arr[1].as_int());
            if (nb == 0) throw std::runtime_error("FITQ: zero-byte part in " + tname);
            uint64_t aligned_cursor = (cursor + 63ULL) & ~63ULL;
            if (off != aligned_cursor || off + nb > payload_size) {
                throw std::runtime_error("FITQ: misaligned or out-of-bounds part " + pname + " in " + tname);
            }
            // Note: gap bytes are checked during payload verification to avoid faulting all pages on fast open
            cursor = off + nb;
            rec.parts.emplace(pname, FitqPart{off, nb});
        }

        // Kind-specific fields (§5)
        if (rec.kind == "packed") {
            rec.code_name = rval.at("code").as_string();
            const FitqCodeSpec* spec = fitq_code_spec(rec.code_name);
            if (!spec) {
                rec.is_unknown = true;
                rec.unknown_reason = "unknown code " + rec.code_name;
            } else {
                rec.code = spec->code;
                rec.unit = rval.at("unit").as_double();
                rec.centre = rval.at("centre").as_double();
                rec.L = static_cast<int>(rval.at("L").as_int());
                rec.kS = static_cast<int>(rval.at("kS").as_int());
                rec.V = static_cast<int>(rval.at("V").as_int());
                rec.rot_in = static_cast<int>(rval.at("rot_in").as_int());
                rec.rot_out = static_cast<int>(rval.at("rot_out").as_int());
                const auto& si = rval.at("sign_in");
                rec.sign_in = si.is_null() ? "" : si.as_string();

                if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 ||
                    (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
                    throw std::runtime_error("FITQ: invalid packed shape in " + tname);
                }
                if (rec.L != spec->L || rec.kS != spec->kS || rec.V != spec->V ||
                    rec.centre != static_cast<double>(spec->centre256) / 256.0) {
                    throw std::runtime_error("FITQ: redundant code constant mismatch in " + tname);
                }
                if (!std::isfinite(rec.unit) || rec.unit <= 0.0 ||
                    static_cast<double>(static_cast<float>(rec.unit)) != rec.unit) {
                    throw std::runtime_error("FITQ: invalid unit in " + tname);
                }
                if (!is_power_of_two(rec.rot_in) || (rec.shape[1] % rec.rot_in) != 0 ||
                    !is_power_of_two(rec.rot_out) || (rec.shape[0] % rec.rot_out) != 0) {
                    throw std::runtime_error("FITQ: invalid rot_in/rot_out in " + tname);
                }
                if ((rec.rot_in > 1) == rec.sign_in.empty()) {
                    throw std::runtime_error("FITQ: sign_in / rot_in mismatch in " + tname);
                }
                uint64_t expected_streams = static_cast<uint64_t>(rec.shape[0] / 16) *
                                            static_cast<uint64_t>(rec.shape[1] / 16) *
                                            static_cast<uint64_t>(spec->W) * 4ULL;
                if (rec.parts.at("streams").nbytes != expected_streams ||
                    rec.parts.at("s_row").nbytes != static_cast<uint64_t>(rec.shape[0]) * 2ULL) {
                    throw std::runtime_error("FITQ: packed part size mismatch in " + tname);
                }
                if (rec.rot_out > 1) {
                    uint64_t expected_os = 4ULL * static_cast<uint64_t>((rec.shape[0] + 31) / 32);
                    if (rec.parts.at("out_signs").nbytes != expected_os) {
                        throw std::runtime_error("FITQ: out_signs size mismatch in " + tname);
                    }
                }
            }
        } else if (rec.kind == "plain8") {
            rec.rot_in = static_cast<int>(rval.at("rot_in").as_int());
            rec.rot_out = static_cast<int>(rval.at("rot_out").as_int());
            const auto& si = rval.at("sign_in");
            rec.sign_in = si.is_null() ? "" : si.as_string();
            if (rec.shape.size() != 2 || (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
                throw std::runtime_error("FITQ: invalid plain8 shape in " + tname);
            }
            if (rec.parts.at("u8").nbytes != static_cast<uint64_t>(rec.shape[0] * rec.shape[1]) ||
                rec.parts.at("s_row").nbytes != static_cast<uint64_t>(rec.shape[0]) * 2ULL) {
                throw std::runtime_error("FITQ: plain8 part size mismatch in " + tname);
            }
        } else if (rec.kind == "int8row") {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
                throw std::runtime_error("FITQ: invalid int8row shape in " + tname);
            }
            if (rec.parts.at("scale").nbytes != static_cast<uint64_t>(rec.shape[0]) * 2ULL ||
                rec.parts.at("u8").nbytes != static_cast<uint64_t>(rec.shape[0] * rec.shape[1])) {
                throw std::runtime_error("FITQ: int8row part size mismatch in " + tname);
            }
        } else if (rec.kind == "packedrow") {
            rec.code_name = rval.at("code").as_string();
            const FitqCodeSpec* spec = fitq_code_spec(rec.code_name);
            if (!spec) {
                rec.is_unknown = true;
                rec.unknown_reason = "unknown packedrow code " + rec.code_name;
            } else {
                rec.code = spec->code;
                rec.unit = rval.at("unit").as_double();
                rec.centre = rval.at("centre").as_double();
                rec.L = static_cast<int>(rval.at("L").as_int());
                rec.kS = static_cast<int>(rval.at("kS").as_int());
                rec.V = static_cast<int>(rval.at("V").as_int());
                if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 || (rec.shape[1] % 32) != 0) {
                    throw std::runtime_error("FITQ: invalid packedrow shape in " + tname);
                }
                int64_t d = rec.shape[1];
                int64_t r = d % 256;
                int64_t wt = r ? ((r / 4) * spec->kS + 31) / 32 : 0;
                int64_t S = (d / 256) * spec->W + wt;
                if (rec.parts.at("scale").nbytes != static_cast<uint64_t>(rec.shape[0]) * 2ULL ||
                    rec.parts.at("streams").nbytes != static_cast<uint64_t>(rec.shape[0] * S * 4)) {
                    throw std::runtime_error("FITQ: packedrow part size mismatch in " + tname);
                }
            }
        } else if (rec.kind == "exact") {
            rec.dtype = rval.at("dtype").as_string();
            size_t isz = dtype_itemsize(rec.dtype);
            if (isz == 0) {
                rec.is_unknown = true;
                rec.unknown_reason = "unknown dtype " + rec.dtype;
            } else {
                uint64_t elems = 1;
                for (int64_t d : rec.shape) elems *= static_cast<uint64_t>(d);
                if (rec.parts.at("data").nbytes != elems * isz) {
                    throw std::runtime_error("FITQ: exact part size mismatch in " + tname);
                }
            }
        } else if (rec.kind == "signs") {
            rec.signs_n = rval.at("n").as_int();
            rec.signs_block = static_cast<int>(rval.at("block").as_int());
            if (rec.shape.size() != 1 || rec.shape[0] != rec.signs_n ||
                !is_power_of_two(rec.signs_block) || (rec.signs_n % rec.signs_block) != 0) {
                throw std::runtime_error("FITQ: invalid signs record " + tname);
            }
            uint64_t expected_b = 4ULL * static_cast<uint64_t>((rec.signs_n + 31) / 32);
            if (rec.parts.at("bits").nbytes != expected_b) {
                throw std::runtime_error("FITQ: signs bits size mismatch in " + tname);
            }
        } else {
            rec.is_unknown = true;
            rec.unknown_reason = "unknown kind " + rec.kind;
        }

        records_.emplace(tname, std::move(rec));
    }

    if (cursor != payload_size) {
        throw std::runtime_error("FITQ: trailing bytes after last part (cursor=" +
                                 std::to_string(cursor) + ", payload_size=" + std::to_string(payload_size) + ")");
    }

    // Validate sign_in references
    for (const auto& [tname, rec] : records_) {
        if ((rec.kind == "packed" || rec.kind == "plain8") && !rec.is_unknown && rec.rot_in > 1) {
            auto it = records_.find(rec.sign_in);
            if (it == records_.end() || it->second.kind != "signs" ||
                it->second.signs_n != rec.shape[1] || it->second.signs_block != rec.rot_in) {
                throw std::runtime_error("FITQ: invalid sign_in reference '" + rec.sign_in + "' in " + tname);
            }
        }
    }
}

void FitqFile::verify_all_payload_sha256_streaming() {
    // Stream through payload in 16 MiB chunks, checking zero gaps and per-tensor SHA-256,
    // and calling MADV_DONTNEED immediately to stay well below 22 GiB host RAM!
    constexpr size_t kChunk = 16 * 1024 * 1024;
    uint64_t prev_end = 0;
    for (const auto& [tname, rec] : records_) {
        Sha256 h;
        for (const auto& [pname, part] : rec.parts) {
            // Check zero gap bytes
            const uint8_t* gap_ptr = mmap_base_ + payload_offset_ + prev_end;
            for (uint64_t g = 0; g < part.offset - prev_end; ++g) {
                if (gap_ptr[g] != 0) {
                    throw std::runtime_error("FITQ: non-zero gap byte before " + tname + "." + pname);
                }
            }
            const uint8_t* p = mmap_base_ + payload_offset_ + part.offset;
            uint64_t rem = part.nbytes;
            uint64_t off = 0;
            while (rem > 0) {
                size_t step = static_cast<size_t>(std::min<uint64_t>(rem, kChunk));
                h.update(p + off, step);
                off += step;
                rem -= step;
            }
            prev_end = part.offset + part.nbytes;
        }
        std::string got = h.final_hex();
        if (got != expected_tensor_sha256_.at(tname)) {
            throw std::runtime_error("FITQ: tensor_sha256 mismatch for " + tname +
                                     " (expected " + expected_tensor_sha256_.at(tname) + ", got " + got + ")");
        }
        advise_dontneed(rec);
    }
}

const uint8_t* FitqFile::part_ptr(const FitqTensorRecord& rec, const std::string& part_name) const {
    const auto& p = rec.parts.at(part_name);
    return mmap_base_ + payload_offset_ + p.offset;
}

void FitqFile::advise_dontneed(const FitqTensorRecord& rec) const {
    if (!mmap_base_ || rec.parts.empty()) return;
    uint64_t min_off = UINT64_MAX, max_end = 0;
    for (const auto& [_, p] : rec.parts) {
        min_off = std::min(min_off, payload_offset_ + p.offset);
        max_end = std::max(max_end, payload_offset_ + p.offset + p.nbytes);
    }
    const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    uint64_t start = (min_off / ps) * ps;
    uint64_t end = std::min<uint64_t>(file_size_, ((max_end + ps - 1) / ps) * ps);
    if (end > start) {
        ::madvise(const_cast<uint8_t*>(mmap_base_ + start), end - start, MADV_DONTNEED);
    }
}

void FitqFile::advise_dontneed_all_payload() const {
    if (!mmap_base_ || file_size_ <= payload_offset_) return;
    const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    uint64_t start = (payload_offset_ / ps) * ps;
    ::madvise(const_cast<uint8_t*>(mmap_base_ + start), file_size_ - start, MADV_DONTNEED);
}

void FitqFile::advise_dontneed_non_vision() const {
    if (!mmap_base_ || file_size_ <= payload_offset_) return;
    for (const auto& [name, rec] : records_) {
        if (name.rfind("model.vision_", 0) == 0) continue;
        if (name == names_.embedding) continue;
        advise_dontneed(rec);
    }
}

void FitqFile::advise_dontneed_vision() const {
    if (!mmap_base_ || file_size_ <= payload_offset_) return;
    for (const auto& [name, rec] : records_) {
        if (name.rfind("model.vision_", 0) == 0) {
            advise_dontneed(rec);
        }
    }
}

void FitqFile::verify_drafter_pair(const FitqFile& target) const {
    if (!drafter_meta_.present) {
        throw std::runtime_error("FITQ: file is not a drafter file (missing meta.drafter)");
    }
    if (drafter_meta_.target_model_type != target.model_type()) {
        throw std::runtime_error("FITQ: drafter target model_type mismatch: " +
                                 drafter_meta_.target_model_type + " vs " + target.model_type());
    }
    if (drafter_meta_.target_config_sha256 != target.config_sha256()) {
        throw std::runtime_error("FITQ: drafter target config_sha256 mismatch");
    }
    if (!drafter_meta_.target_weights_sha256.empty() &&
        drafter_meta_.target_weights_sha256 != target.weights_sha256()) {
        throw std::runtime_error("FITQ: drafter pinned weights_sha256 mismatch");
    }
}

std::vector<float> FitqFile::decode_rotated_f32_cpu(const std::string& name) const {
    const auto& rec = record(name);
    if (rec.is_unknown) throw std::runtime_error("FITQ: unknown record " + name + ": " + rec.unknown_reason);

    if (rec.kind == "packed") {
        const FitqCodeSpec* spec = fitq_code_spec(rec.code);
        int64_t N = rec.shape[0], K = rec.shape[1];
        const uint32_t* streams = reinterpret_cast<const uint32_t*>(part_ptr(rec, "streams"));
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(part_ptr(rec, "s_row"));
        std::vector<float> out(static_cast<size_t>(N * K));
        int64_t nt_n = N / 16, nt_k = K / 16;
        uint8_t q[256];
        for (int64_t ti = 0; ti < nt_n; ++ti) {
            for (int64_t tj = 0; tj < nt_k; ++tj) {
                const uint32_t* tw = streams + (ti * nt_k + tj) * spec->W;
                fitq_decode_tile_cpu(*spec, tw, q);
                for (int r = 0; r < 16; ++r) {
                    int64_t row = ti * 16 + r;
                    uint16_t sr = s_row[row];
                    for (int c = 0; c < 16; ++c) {
                        out[static_cast<size_t>(row * K + tj * 16 + c)] =
                            fitq_packed_weight_cpu(*spec, q[r * 16 + c], rec.unit, sr);
                    }
                }
            }
        }
        return out;
    }
    if (rec.kind == "plain8") {
        int64_t N = rec.shape[0], K = rec.shape[1];
        const uint8_t* u8 = part_ptr(rec, "u8");
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(part_ptr(rec, "s_row"));
        std::vector<float> out(static_cast<size_t>(N * K));
        for (int64_t r = 0; r < N; ++r) {
            float sr = f16_bits_to_f32(s_row[r]);
            for (int64_t c = 0; c < K; ++c) {
                out[static_cast<size_t>(r * K + c)] = sr * static_cast<float>(static_cast<int>(u8[r * K + c]) - 128);
            }
        }
        return out;
    }
    if (rec.kind == "int8row") {
        int64_t R = rec.shape[0], D = rec.shape[1];
        auto tbl = get_host_int8row(name);
        std::vector<float> out(static_cast<size_t>(R * D));
        for (int64_t r = 0; r < R; ++r) tbl.lookup_f32(r, out.data() + r * D);
        return out;
    }
    if (rec.kind == "packedrow") {
        const FitqCodeSpec* spec = fitq_code_spec(rec.code);
        int64_t R = rec.shape[0], D = rec.shape[1];
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(part_ptr(rec, "scale"));
        const uint32_t* streams = reinterpret_cast<const uint32_t*>(part_ptr(rec, "streams"));
        int64_t nfull = D / 256;
        int64_t tail = D % 256;
        int64_t wt = tail ? ((tail / 4) * spec->kS + 31) / 32 : 0;
        int64_t stride = nfull * spec->W + wt;
        std::vector<float> out(static_cast<size_t>(R * D));
        std::vector<uint8_t> q(256);
        for (int64_t r = 0; r < R; ++r) {
            uint16_t sr = scale[r];
            const uint32_t* rw = streams + r * stride;
            for (int64_t p = 0; p < nfull; ++p) {
                fitq_decode_ring_cpu(*spec, rw + p * spec->W, 256, q.data());
                for (int i = 0; i < 256; ++i) {
                    out[static_cast<size_t>(r * D + p * 256 + i)] =
                        fitq_packed_weight_cpu(*spec, q[i], rec.unit, sr);
                }
            }
            if (tail > 0) {
                const uint32_t* tw = rw + nfull * spec->W;
                if (fitq_check_pad_bits(*spec, tw, static_cast<int>(tail)) != 0) {
                    throw std::runtime_error("FITQ: non-zero pad bits in packedrow " + name);
                }
                fitq_decode_ring_cpu(*spec, tw, static_cast<int>(tail), q.data());
                for (int i = 0; i < tail; ++i) {
                    out[static_cast<size_t>(r * D + nfull * 256 + i)] =
                        fitq_packed_weight_cpu(*spec, q[i], rec.unit, sr);
                }
            }
        }
        return out;
    }
    if (rec.kind == "exact") {
        uint64_t elems = 1;
        for (int64_t d : rec.shape) elems *= static_cast<uint64_t>(d);
        const uint8_t* ptr = part_ptr(rec, "data");
        std::vector<float> out(static_cast<size_t>(elems));
        if (rec.dtype == "F32") {
            std::memcpy(out.data(), ptr, elems * 4);
        } else if (rec.dtype == "BF16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < elems; ++i) out[i] = bf16_bits_to_f32(p16[i]);
        } else if (rec.dtype == "F16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < elems; ++i) out[i] = f16_bits_to_f32(p16[i]);
        } else if (rec.dtype == "F64") {
            const double* p64 = reinterpret_cast<const double*>(ptr);
            for (size_t i = 0; i < elems; ++i) out[i] = static_cast<float>(p64[i]);
        } else {
            throw std::runtime_error("FITQ: unsupported exact->f32 dtype " + rec.dtype);
        }
        return out;
    }
    throw std::runtime_error("FITQ: cannot decode kind " + rec.kind + " as f32");
}

std::vector<float> FitqFile::decode_original_f32_cpu(const std::string& name) const {
    const auto& rec = record(name);
    std::vector<float> w_rot = decode_rotated_f32_cpu(name);
    if (rec.kind != "packed" && rec.kind != "plain8") return w_rot;
    if (rec.rot_in <= 1 && rec.rot_out <= 1) return w_rot;

    int64_t N = rec.shape[0], K = rec.shape[1];
    std::vector<double> W(static_cast<size_t>(N * K));
    for (size_t i = 0; i < W.size(); ++i) W[i] = static_cast<double>(w_rot[i]);

    // W = diag(sigma_out) * had_out * W_tilde * had_in * diag(sigma_in) (§7.2, §7.4)
    if (rec.rot_in > 1) {
        const auto& srec = record(rec.sign_in);
        const uint32_t* sbits = reinterpret_cast<const uint32_t*>(part_ptr(srec, "bits"));
        for (int64_t r = 0; r < N; ++r) {
            double* row = W.data() + r * K;
            fitq_hadamard_f64_inplace(row, static_cast<size_t>(K), static_cast<size_t>(rec.rot_in));
            for (int64_t c = 0; c < K; ++c) {
                if ((sbits[c >> 5] >> (c & 31)) & 1u) row[c] = -row[c];
            }
        }
    }
    if (rec.rot_out > 1) {
        const uint32_t* obits = reinterpret_cast<const uint32_t*>(part_ptr(rec, "out_signs"));
        std::vector<double> col_buf(static_cast<size_t>(rec.rot_out));
        for (int64_t blk = 0; blk < N; blk += rec.rot_out) {
            for (int64_t c = 0; c < K; ++c) {
                for (int r = 0; r < rec.rot_out; ++r) col_buf[r] = W[(blk + r) * K + c];
                fitq_hadamard_f64_inplace(col_buf.data(), static_cast<size_t>(rec.rot_out), static_cast<size_t>(rec.rot_out));
                for (int r = 0; r < rec.rot_out; ++r) {
                    int64_t gr = blk + r;
                    double v = col_buf[r];
                    if ((obits[gr >> 5] >> (gr & 31)) & 1u) v = -v;
                    W[gr * K + c] = v;
                }
            }
        }
    }
    std::vector<float> out(W.size());
    for (size_t i = 0; i < W.size(); ++i) out[i] = static_cast<float>(W[i]);
    return out;
}

std::vector<float> FitqFile::decode_original_slice_f32_cpu(const std::string& name, int rows_out, int cols_out) const {
    const auto& rec = record(name);
    if (rec.kind == "int8row") {
        auto tbl = get_host_int8row(name);
        std::vector<float> out(static_cast<size_t>(rows_out * cols_out));
        std::vector<float> row_tmp(static_cast<size_t>(tbl.dim));
        for (int r = 0; r < rows_out; ++r) {
            tbl.lookup_f32(r, row_tmp.data());
            std::memcpy(out.data() + static_cast<size_t>(r) * cols_out, row_tmp.data(), static_cast<size_t>(cols_out) * 4);
        }
        return out;
    }
    if (rec.kind == "exact") {
        int64_t K = rec.shape.size() >= 2 ? rec.shape[1] : rec.shape[0];
        const uint8_t* ptr = part_ptr(rec, "data");
        std::vector<float> out(static_cast<size_t>(rows_out * cols_out));
        if (rec.dtype == "BF16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
            for (int r = 0; r < rows_out; ++r) {
                for (int c = 0; c < cols_out; ++c) {
                    out[r * cols_out + c] = bf16_bits_to_f32(p16[r * K + c]);
                }
            }
        } else if (rec.dtype == "F32") {
            const float* p32 = reinterpret_cast<const float*>(ptr);
            for (int r = 0; r < rows_out; ++r) {
                std::memcpy(out.data() + r * cols_out, p32 + r * K, static_cast<size_t>(cols_out) * 4);
            }
        }
        return out;
    }
    // For packed matrices, only decode the needed block-aligned top-left corner:
    // rows [0, ceil_mult(rows_out, rot_out)), cols [0, ceil_mult(cols_out, rot_in))
    const FitqCodeSpec* spec = fitq_code_spec(rec.code);
    int64_t N_full = rec.shape[0], K_full = rec.shape[1];
    int64_t N_blk = ((rows_out + rec.rot_out - 1) / rec.rot_out) * rec.rot_out;
    int64_t K_blk = ((cols_out + rec.rot_in - 1) / rec.rot_in) * rec.rot_in;
    N_blk = std::min(N_blk, N_full);
    K_blk = std::min(K_blk, K_full);

    const uint32_t* streams = reinterpret_cast<const uint32_t*>(part_ptr(rec, "streams"));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(part_ptr(rec, "s_row"));
    int64_t nt_k_full = K_full / 16;

    std::vector<double> W(static_cast<size_t>(N_blk * K_blk));
    uint8_t q[256];
    for (int64_t ti = 0; ti < N_blk / 16; ++ti) {
        for (int64_t tj = 0; tj < K_blk / 16; ++tj) {
            const uint32_t* tw = streams + (ti * nt_k_full + tj) * spec->W;
            fitq_decode_tile_cpu(*spec, tw, q);
            for (int r = 0; r < 16; ++r) {
                int64_t row = ti * 16 + r;
                uint16_t sr = s_row[row];
                for (int c = 0; c < 16; ++c) {
                    W[static_cast<size_t>(row * K_blk + tj * 16 + c)] =
                        static_cast<double>(fitq_packed_weight_cpu(*spec, q[r * 16 + c], rec.unit, sr));
                }
            }
        }
    }
    if (rec.rot_in > 1) {
        const auto& srec = record(rec.sign_in);
        const uint32_t* sbits = reinterpret_cast<const uint32_t*>(part_ptr(srec, "bits"));
        for (int64_t r = 0; r < N_blk; ++r) {
            double* row = W.data() + r * K_blk;
            fitq_hadamard_f64_inplace(row, static_cast<size_t>(K_blk), static_cast<size_t>(rec.rot_in));
            for (int64_t c = 0; c < K_blk; ++c) {
                if ((sbits[c >> 5] >> (c & 31)) & 1u) row[c] = -row[c];
            }
        }
    }
    if (rec.rot_out > 1) {
        const uint32_t* obits = reinterpret_cast<const uint32_t*>(part_ptr(rec, "out_signs"));
        std::vector<double> col_buf(static_cast<size_t>(rec.rot_out));
        for (int64_t blk = 0; blk < N_blk; blk += rec.rot_out) {
            for (int64_t c = 0; c < cols_out; ++c) {
                for (int r = 0; r < rec.rot_out; ++r) col_buf[r] = W[(blk + r) * K_blk + c];
                fitq_hadamard_f64_inplace(col_buf.data(), static_cast<size_t>(rec.rot_out), static_cast<size_t>(rec.rot_out));
                for (int r = 0; r < rec.rot_out; ++r) {
                    int64_t gr = blk + r;
                    double v = col_buf[r];
                    if ((obits[gr >> 5] >> (gr & 31)) & 1u) v = -v;
                    W[gr * K_blk + c] = v;
                }
            }
        }
    }
    std::vector<float> out(static_cast<size_t>(rows_out * cols_out));
    for (int r = 0; r < rows_out; ++r) {
        for (int c = 0; c < cols_out; ++c) {
            out[r * cols_out + c] = static_cast<float>(W[r * K_blk + c]);
        }
    }
    return out;
}

HostInt8RowTable FitqFile::get_host_int8row(const std::string& name) const {
    const auto& rec = record(name);
    if (rec.kind != "int8row") throw std::runtime_error("FITQ: " + name + " is not int8row");
    HostInt8RowTable tbl;
    tbl.rows = rec.shape[0];
    tbl.dim = rec.shape[1];
    tbl.scale = reinterpret_cast<const uint16_t*>(part_ptr(rec, "scale"));
    tbl.u8 = part_ptr(rec, "u8");
    return tbl;
}

size_t FitqFile::estimate_record_vram_bytes(const std::string& name, size_t align) const {
    const auto& rec = record(name);
    auto up = [align](size_t n) { return (n + align - 1) & ~(align - 1); };
    size_t tot = 0;
    for (const auto& [pname, part] : rec.parts) {
        tot += up(static_cast<size_t>(part.nbytes));
    }
    return tot;
}

uint32_t* FitqFile::upload_signs_to_gpu(const std::string& sign_name, size_t* out_bytes, GpuArena* arena) const {
    const auto& rec = record(sign_name);
    if (rec.kind != "signs") throw std::runtime_error("FITQ: " + sign_name + " is not signs");
    const auto& part = rec.parts.at("bits");
    size_t nb = static_cast<size_t>(part.nbytes);
    uint32_t* d_ptr = nullptr;
    if (arena) {
        d_ptr = reinterpret_cast<uint32_t*>(arena->alloc(nb));
    } else {
        hip_check_loader(hipMalloc(&d_ptr, nb), "hipMalloc(signs)");
    }
    stream_fd_to_gpu(fd_, payload_offset_ + part.offset, d_ptr, nb);
    if (out_bytes) *out_bytes += nb;
    return d_ptr;
}

GpuFitqMatrix FitqFile::upload_matrix_to_gpu(
    const std::string& name,
    std::unordered_map<std::string, uint32_t*>& sign_pool,
    size_t* sign_pool_bytes,
    GpuArena* arena) const {
    const auto& rec = record(name);
    if (rec.kind != "packed" && rec.kind != "plain8") {
        throw std::runtime_error("FITQ: upload_matrix_to_gpu expects packed/plain8: " + name);
    }
    GpuFitqMatrix m;
    m.name = name;
    m.is_plain8 = (rec.kind == "plain8");
    m.owns_vram = (arena == nullptr);
    m.code = rec.code;
    m.N = static_cast<int>(rec.shape[0]);
    m.K = static_cast<int>(rec.shape[1]);
    m.rot_in = rec.rot_in;
    m.rot_out = rec.rot_out;
    m.sign_in_name = rec.sign_in;

    auto alloc_buf = [&](void** ptr, size_t nb, const char* tag) {
        if (arena) *ptr = arena->alloc(nb);
        else hip_check_loader(hipMalloc(ptr, nb), tag);
    };

    if (!m.is_plain8) {
        const FitqCodeSpec* spec = fitq_code_spec(rec.code);
        m.centre256 = spec->centre256;
        m.unit = static_cast<float>(rec.unit);
        const auto& spart = rec.parts.at("streams");
        size_t sbytes = static_cast<size_t>(spart.nbytes);
        alloc_buf(reinterpret_cast<void**>(&m.d_streams), sbytes, "hipMalloc(streams)");
        stream_fd_to_gpu(fd_, payload_offset_ + spart.offset, m.d_streams, sbytes);
        m.vram_bytes += sbytes;
    } else {
        m.centre256 = 128 * 256;
        m.unit = 1.0f;
        const auto& upart = rec.parts.at("u8");
        size_t ubytes = static_cast<size_t>(upart.nbytes);
        alloc_buf(reinterpret_cast<void**>(&m.d_streams), ubytes, "hipMalloc(plain8)");
        stream_fd_to_gpu(fd_, payload_offset_ + upart.offset, m.d_streams, ubytes);
        m.vram_bytes += ubytes;
    }

    const auto& rpart = rec.parts.at("s_row");
    size_t rbytes = static_cast<size_t>(rpart.nbytes);
    alloc_buf(reinterpret_cast<void**>(&m.d_s_row), rbytes, "hipMalloc(s_row)");
    stream_fd_to_gpu(fd_, payload_offset_ + rpart.offset, m.d_s_row, rbytes);
    m.vram_bytes += rbytes;

    if (m.rot_out > 1) {
        const auto& opart = rec.parts.at("out_signs");
        size_t obytes = static_cast<size_t>(opart.nbytes);
        alloc_buf(reinterpret_cast<void**>(&m.d_out_signs), obytes, "hipMalloc(out_signs)");
        stream_fd_to_gpu(fd_, payload_offset_ + opart.offset, m.d_out_signs, obytes);
        m.vram_bytes += obytes;
    }

    if (m.rot_in > 1) {
        auto it = sign_pool.find(m.sign_in_name);
        if (it == sign_pool.end()) {
            uint32_t* ds = upload_signs_to_gpu(m.sign_in_name, sign_pool_bytes, arena);
            sign_pool.emplace(m.sign_in_name, ds);
            m.d_in_signs = ds;
        } else {
            m.d_in_signs = it->second;
        }
    }

    return m;
}

GpuExactTensor FitqFile::upload_exact_to_gpu(const std::string& name, GpuArena* arena) const {
    const auto& rec = record(name);
    if (rec.kind != "exact") throw std::runtime_error("FITQ: " + name + " is not exact");
    const auto& dpart = rec.parts.at("data");
    GpuExactTensor t;
    t.name = name;
    t.dtype = rec.dtype;
    t.owns_vram = (arena == nullptr);
    t.shape = rec.shape;
    t.nbytes = static_cast<size_t>(dpart.nbytes);
    if (arena) {
        t.d_data = arena->alloc(t.nbytes);
    } else {
        hip_check_loader(hipMalloc(&t.d_data, t.nbytes), "hipMalloc(exact)");
    }
    stream_fd_to_gpu(fd_, payload_offset_ + dpart.offset, t.d_data, t.nbytes);
    return t;
}

std::map<std::string, std::vector<std::string>> FitqFile::input_groups(bool skip_vision) const {
    std::map<std::string, std::vector<std::string>> groups;
    for (const auto& [tname, rec] : records_) {
        if (skip_vision && rec.role == "vision") continue;
        if ((rec.kind == "packed" || rec.kind == "plain8") && !rec.sign_in.empty()) {
            groups[rec.sign_in].push_back(tname);
        }
    }
    return groups;
}

void free_gpu_matrix(GpuFitqMatrix& m) {
    if (m.owns_vram) {
        if (m.d_streams) { (void)hipFree(m.d_streams); }
        if (m.d_s_row) { (void)hipFree(m.d_s_row); }
        if (m.d_out_signs) { (void)hipFree(m.d_out_signs); }
    }
    m.d_streams = nullptr;
    m.d_s_row = nullptr;
    m.d_out_signs = nullptr;
    m.d_in_signs = nullptr;
    m.vram_bytes = 0;
}

void free_gpu_exact(GpuExactTensor& t) {
    if (t.owns_vram && t.d_data) { (void)hipFree(t.d_data); }
    t.d_data = nullptr;
    t.nbytes = 0;
}

} // namespace glimmer
