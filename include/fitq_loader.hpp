#pragma once

#include "json_min.hpp"
#include "sha256.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

enum class FitqCode : int {
    None = -1,
    T2 = 0,
    T2P5 = 1,
    T3 = 2,
    T3P5 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
};

struct FitqCodeSpec {
    FitqCode code;
    const char* name;
    int bits;
    int V;
    int L;
    int kS;
    int W;
    int32_t centre256;
    int kS_c;
    int f_bits;
    int is_q2;
    uint32_t sc;
    uint32_t delta;
};

const FitqCodeSpec* fitq_code_spec(const std::string& name);
const FitqCodeSpec* fitq_code_spec(FitqCode code);

// Exact C99 reference functions from FORMAT.md §6.6
int fitq_check_pad_bits(const FitqCodeSpec& c, const uint32_t* w, int nvals);
void fitq_decode_ring_cpu(const FitqCodeSpec& c, const uint32_t* w, int nvals, uint8_t* q);
void fitq_decode_tile_cpu(const FitqCodeSpec& c, const uint32_t* w, uint8_t q[256]);
float f16_bits_to_f32(uint16_t h);
uint16_t f32_to_bf16_bits(float f);
float bf16_bits_to_f32(uint16_t b);
float fitq_packed_weight_cpu(const FitqCodeSpec& c, uint8_t q, double unit, uint16_t s_row);

// Exact FP64 Sylvester Hadamard transform per block of size b (FORMAT.md §7.1, §7.4)
void fitq_hadamard_f64_inplace(double* x, size_t n, size_t b);

struct FitqPart {
    uint64_t offset = 0; // relative to payload start (16 + H)
    uint64_t nbytes = 0;
};

struct FitqTensorRecord {
    std::string name;
    std::string kind;   // packed, plain8, int8row, packedrow, exact, signs
    std::string role;
    int layer = -1;
    std::vector<int64_t> shape;
    std::map<std::string, FitqPart> parts;

    // packed / packedrow
    FitqCode code = FitqCode::None;
    std::string code_name;
    double unit = 0.0;
    double centre = 0.0;
    int L = 0, kS = 0, V = 0;

    // packed / plain8
    int rot_in = 1;
    int rot_out = 1;
    std::string sign_in; // empty if rot_in == 1

    // exact
    std::string dtype;

    // signs
    int64_t signs_n = 0;
    int signs_block = 1;

    // Unknown record flag (§11.1)
    bool is_unknown = false;
    std::string unknown_reason;
};

struct FitqNames {
    std::string layers;
    std::string experts;
    std::string embedding;
    std::string head;
};

struct FitqDrafterMeta {
    bool present = false;
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256; // optional
    std::string linear_code;
};

// Contiguous GPU VRAM slab arena (eliminates ~400-500 MiB of per-tensor hipMalloc fragmentation!)
struct GpuArena {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;

    GpuArena() = default;
    ~GpuArena() { release(); }
    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    void reserve(size_t bytes) {
        release();
        if (bytes == 0) return;
        size_t cap = (bytes + 4095ULL) & ~4095ULL;
        if (hipMalloc(&base, cap) != hipSuccess) {
            throw std::runtime_error("GpuArena: hipMalloc failed for " + std::to_string(cap) + " bytes");
        }
        capacity = cap;
        offset = 0;
    }

    void* alloc(size_t bytes, size_t align = 256) {
        size_t pos = (offset + align - 1) & ~(align - 1);
        if (pos + bytes > capacity) {
            throw std::runtime_error("GpuArena: overflow (need " + std::to_string(pos + bytes) +
                                     ", cap " + std::to_string(capacity) + ")");
        }
        void* p = base + pos;
        offset = pos + bytes;
        return p;
    }

    void release() {
        if (base) { (void)hipFree(base); base = nullptr; }
        capacity = 0;
        offset = 0;
    }
};

// GPU-resident handle for a packed or plain8 matrix
struct GpuFitqMatrix {
    std::string name;
    bool is_plain8 = false;
    bool owns_vram = true;
    FitqCode code = FitqCode::None;
    int N = 0;
    int K = 0;
    int rot_in = 1;
    int rot_out = 1;
    int32_t centre256 = 0;
    float unit = 0.0f;
    std::string sign_in_name; // dynamic input group key

    uint32_t* d_streams = nullptr;  // packed tile streams (or u8 bytes for plain8)
    uint16_t* d_s_row = nullptr;    // fp16 [N]
    uint32_t* d_out_signs = nullptr;// [ceil(N/32)] or nullptr if rot_out==1
    uint32_t* d_in_signs = nullptr; // non-owning pointer into shared sign pool (or nullptr)
    size_t vram_bytes = 0;
};

// GPU-resident exact tensor (norms, base_kernels, codebooks)
struct GpuExactTensor {
    std::string name;
    std::string dtype;
    bool owns_vram = true;
    std::vector<int64_t> shape;
    void* d_data = nullptr;
    size_t nbytes = 0;
};

// Host-resident mmap view of an int8row lookup table (0 GiB VRAM!)
struct HostInt8RowTable {
    int64_t rows = 0;
    int64_t dim = 0;
    const uint16_t* scale = nullptr; // fp16 [rows]
    const uint8_t* u8 = nullptr;     // u8 [rows, dim]

    // Dequantize one row directly into bf16 (or fp32)
    void lookup_f32(int64_t row_idx, float* out) const;
    void lookup_bf16(int64_t row_idx, uint16_t* out) const;
};

class FitqFile {
public:
    FitqFile() = default;
    ~FitqFile();
    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;

    // Open a .fitq file or folder containing exactly one *.fitq file.
    // verify_payload=true checks all tensor_sha256 using streaming chunks and MADV_DONTNEED.
    void open(const std::string& path_or_folder, bool verify_payload = true);
    void close();

    const std::string& file_path() const { return file_path_; }
    const std::string& folder_path() const { return folder_path_; }
    const JsonValue& header() const { return header_; }
    const FitqNames& names() const { return names_; }
    const FitqDrafterMeta& drafter_meta() const { return drafter_meta_; }
    const std::string& weights_sha256() const { return weights_sha256_; }
    const std::string& signature() const { return signature_; }
    const std::string& model_type() const { return model_type_; }
    const std::string& config_sha256() const { return config_sha256_; }

    const std::map<std::string, FitqTensorRecord>& records() const { return records_; }
    bool has_record(const std::string& name) const { return records_.count(name) > 0; }
    const FitqTensorRecord& record(const std::string& name) const { return records_.at(name); }

    // Raw pointer to a part inside mmap'd payload
    const uint8_t* part_ptr(const FitqTensorRecord& rec, const std::string& part_name) const;

    // Release OS page cache for a specific tensor's payload range (critical for 22 GiB host!)
    void advise_dontneed(const FitqTensorRecord& rec) const;
    void advise_dontneed_all_payload() const;
    void advise_dontneed_non_vision() const;
    void advise_dontneed_vision() const;

    // Verify drafter pairing against a target model file (FORMAT.md §4.2.4)
    void verify_drafter_pair(const FitqFile& target) const;

    // Decode full rotated-basis (or original-basis) tensor on CPU (for tests & conformance)
    std::vector<float> decode_rotated_f32_cpu(const std::string& name) const;
    std::vector<float> decode_original_f32_cpu(const std::string& name) const;
    // Decode a [rows_out, cols_out] top-left slice of a tensor in original basis on CPU
    std::vector<float> decode_original_slice_f32_cpu(const std::string& name, int rows_out, int cols_out) const;

    // Get host-resident int8row view (e.g. embed_tokens)
    HostInt8RowTable get_host_int8row(const std::string& name) const;

    // Estimate 256B-aligned VRAM size for a record (for single-slab GpuArena reservation)
    size_t estimate_record_vram_bytes(const std::string& name, size_t align = 256) const;

    // Upload a single sign vector to GPU and release host page cache
    uint32_t* upload_signs_to_gpu(const std::string& sign_name, size_t* out_bytes = nullptr,
                                  GpuArena* arena = nullptr) const;
    // Upload a packed/plain8 matrix to GPU (linking to sign_pool), then MADV_DONTNEED
    GpuFitqMatrix upload_matrix_to_gpu(
        const std::string& name,
        std::unordered_map<std::string, uint32_t*>& sign_pool,
        size_t* sign_pool_bytes = nullptr,
        GpuArena* arena = nullptr) const;
    // Upload an exact tensor to GPU, then MADV_DONTNEED
    GpuExactTensor upload_exact_to_gpu(const std::string& name, GpuArena* arena = nullptr) const;

    // Inspect dynamic input groups (map of sign_in -> list of tensor names)
    std::map<std::string, std::vector<std::string>> input_groups(bool skip_vision = true) const;

private:
    std::string file_path_;
    std::string folder_path_;
    int fd_ = -1;
    const uint8_t* mmap_base_ = nullptr;
    size_t file_size_ = 0;
    uint64_t payload_offset_ = 0;

    JsonValue header_;
    FitqNames names_;
    FitqDrafterMeta drafter_meta_;
    std::string weights_sha256_;
    std::string signature_;
    std::string model_type_;
    std::string config_sha256_;
    std::map<std::string, FitqTensorRecord> records_;
    std::map<std::string, std::string> expected_tensor_sha256_;

    static bool is_hex64(const std::string& s);
    void parse_and_validate_header(const std::string& hdr_text, bool verify_source_files);
    void verify_all_payload_sha256_streaming();
};

void free_gpu_matrix(GpuFitqMatrix& m);
void free_gpu_exact(GpuExactTensor& t);

} // namespace glimmer
