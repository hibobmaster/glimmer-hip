#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glimmer {

struct ParsedImageUri {
    std::string mime_type;
    std::vector<uint8_t> bytes;
    bool is_data_uri = false;
};

struct DecodedImage {
    int width = 0;
    int height = 0;
    int channels = 3;                 // Always decoded to 3-channel row-major RGB8
    std::vector<uint8_t> rgb;         // [height * width * 3]
    std::vector<uint8_t> raw_bytes;   // Original encoded bytes (for SHA-256 cache keying)
    std::array<uint8_t, 32> sha256{}; // SHA-256 of raw encoded bytes
    std::string format;               // "png", "jpeg", "webp", "bmp", "gif", "pnm"
};

struct GlimmerImagePreprocessConfig {
    int patch_size = 14;
    int temporal_patch_size = 2;
    int merge_size = 2;
    int max_image_tokens = 4096;
    float rescale_factor = 1.0f / 255.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// Preprocessed patches matching MuseGlimmerImageProcessor (reference/transformers_muse_glimmer):
//   - Patches ordered in raster order (gh * grid_w + gw).
//   - Each patch has patch_dim = temporal_patch_size * 3 * patch_size * patch_size = 1176 floats
//     laid out as (temporal=2, channel=3, patch_h=14, patch_w=14) (temporal-major!).
//   - Number of LLM <|patch|> tokens = (grid_h * grid_w) / (merge_size * merge_size).
struct PreprocessedImage {
    int orig_width = 0;
    int orig_height = 0;
    int resized_width = 0;
    int resized_height = 0;
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int patch_dim = 1176;
    std::array<uint8_t, 32> cache_key_sha256{};
    std::string cache_key_hex;
    std::vector<uint16_t> patches_bf16; // [num_patches() * patch_dim]
    std::vector<float> patches_fp32;    // populated only when requested (for tests)

    int num_patches() const { return grid_t * grid_h * grid_w; }
    int num_image_tokens(int merge_size = 2) const {
        return num_patches() / (merge_size * merge_size);
    }
};

// Base64 / data URI / file / bounded HTTP GET loaders
bool base64_decode(std::string_view input, std::vector<uint8_t>& out, std::string* err = nullptr);
bool parse_data_image_uri(std::string_view uri, ParsedImageUri& out, std::string* err = nullptr);
bool load_image_bytes(std::string_view source, std::vector<uint8_t>& out, std::string* err = nullptr);

// Image decoders (PNG, JPEG [optional rocJPEG VCN + pure-C++ fallback], WebP, BMP, GIF, PNM)
bool decode_image(const uint8_t* data, size_t size, DecodedImage& out, std::string* err = nullptr);
bool decode_image(const std::vector<uint8_t>& data, DecodedImage& out, std::string* err = nullptr);
bool decode_image_from_source(std::string_view source, DecodedImage& out, std::string* err = nullptr);
bool decode_image_file(const std::string& path, DecodedImage& out, std::string* err = nullptr);

// Exact MuseGlimmerImageProcessor smart_resize, antialiased Lanczos-3 resize, and patchify
// Returns (target_height, target_width) in pixels.
std::pair<int, int> glimmer_smart_resize(
    int height, int width, int factor = 28, int max_tokens = 4096);

std::vector<uint8_t> resize_rgb_lanczos3(
    const uint8_t* src_rgb, int src_w, int src_h, int dst_w, int dst_h);

PreprocessedImage preprocess_image_for_glimmer(
    const DecodedImage& img,
    const GlimmerImagePreprocessConfig& cfg = {},
    bool keep_fp32 = false);

// Deterministic image-content-hashed negative token IDs for PrefixCache collision-free reuse:
//   cache_key = SHA-256(raw_bytes || uint32_le(grid_t) || uint32_le(grid_h) || uint32_le(grid_w))
std::array<uint8_t, 32> compute_image_cache_key(
    const uint8_t* raw_bytes, size_t raw_size, int grid_t, int grid_h, int grid_w);
std::string sha256_to_hex(const std::array<uint8_t, 32>& digest);

// Every emitted ID is strictly in [INT32_MIN + 1, -2] (never -1, never >= 0).
std::vector<int32_t> derive_image_placeholder_token_ids(
    const std::array<uint8_t, 32>& cache_key_sha256,
    int num_img_tokens);

} // namespace glimmer
