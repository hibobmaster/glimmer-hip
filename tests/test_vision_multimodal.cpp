#include "dflash2_runner.hpp"
#include "glimmer_model.hpp"
#include "json_min.hpp"
#include "prefix_cache.hpp"
#include "safetensors.hpp"
#include "server/http_server.hpp"
#include "tokenizer.hpp"
#include "vision/glimmer_vision.hpp"
#include "vision/image_decoder.hpp"

#include <arpa/inet.h>
#include <hip/hip_runtime.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace glimmer;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static double get_vram_used_gib() {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / 1073741824.0;
}

static double get_host_rss_gib() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    long total = 0, rss = 0;
    int ok = std::fscanf(f, "%ld %ld", &total, &rss);
    std::fclose(f);
    if (ok != 2) return 0.0;
    return static_cast<double>(rss) * static_cast<double>(::sysconf(_SC_PAGESIZE)) / 1073741824.0;
}

static std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | uint32_t(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < data.size()) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < data.size()) v |= uint32_t(data[i + 1]) << 8;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

static uint32_t crc32_chunk(const uint8_t* type4, const uint8_t* data, size_t len) {
    uLong c = ::crc32(0L, Z_NULL, 0);
    c = ::crc32(c, type4, 4);
    if (len > 0) c = ::crc32(c, data, static_cast<uInt>(len));
    return static_cast<uint32_t>(c);
}

static void append_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>(x & 0xFF));
}

static std::vector<uint8_t> encode_png_rgb(const uint8_t* rgb, int w, int h) {
    std::vector<uint8_t> out = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    auto push_chunk = [&](const char* type, const std::vector<uint8_t>& body) {
        append_be32(out, static_cast<uint32_t>(body.size()));
        const uint8_t* tp = reinterpret_cast<const uint8_t*>(type);
        out.insert(out.end(), tp, tp + 4);
        out.insert(out.end(), body.begin(), body.end());
        append_be32(out, crc32_chunk(tp, body.data(), body.size()));
    };
    std::vector<uint8_t> ihdr;
    append_be32(ihdr, static_cast<uint32_t>(w));
    append_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0}); // 8-bit RGB, non-interlaced
    push_chunk("IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + static_cast<size_t>(w) * 3));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0); // filter None
        const uint8_t* row = rgb + static_cast<size_t>(y) * w * 3;
        raw.insert(raw.end(), row, row + static_cast<size_t>(w) * 3);
    }
    uLongf zlen = ::compressBound(raw.size());
    std::vector<uint8_t> idat(zlen);
    ::compress2(idat.data(), &zlen, raw.data(), raw.size(), Z_DEFAULT_COMPRESSION);
    idat.resize(zlen);
    push_chunk("IDAT", idat);
    push_chunk("IEND", {});
    return out;
}

static std::vector<uint8_t> make_solid_png(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int i = 0; i < w * h; ++i) {
        rgb[i * 3 + 0] = r;
        rgb[i * 3 + 1] = g;
        rgb[i * 3 + 2] = b;
    }
    return encode_png_rgb(rgb.data(), w, h);
}

static std::pair<int, std::string> http_post_json(int port, const std::string& path, const std::string& body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {-1, ""};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {-1, ""};
    }
    std::string req = "POST " + path + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "Connection: close\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[8192];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    size_t hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return {-1, resp};
    int status = 0;
    std::sscanf(resp.c_str(), "HTTP/1.1 %d", &status);
    return {status, resp.substr(hdr_end + 4)};
}

static std::string resolve_oracle_file(const std::string& filename) {
    const std::string candidates[2] = {
        "golden_oracle/" + filename,
        "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB/golden_oracle/" + filename,
    };
    for (const auto& p : candidates) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    return {};
}

static std::string lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int main() {
    std::cout << "=== Multimodal Vision Test: Zero-Permanent-VRAM Layer-Streamed Multimodal Vision ===\n";

    // 1. Image codec, smart_resize, patchify layout, and content-hash negative token IDs
    {
        auto [rh, rw] = glimmer_smart_resize(224, 224, 28, 4096);
        CHECK(rh == 224 && rw == 224, "smart_resize 224x224");
        auto [rh2, rw2] = glimmer_smart_resize(504, 280, 28, 4096);
        CHECK(rh2 == 504 && rw2 == 280, "smart_resize 504x280");
        auto [rh3, rw3] = glimmer_smart_resize(4000, 3000, 28, 4096);
        CHECK((rh3 / 28) * (rw3 / 28) <= 4096, "smart_resize caps tokens <= 4096");

        auto red_png = make_solid_png(112, 112, 255, 0, 0);
        auto blue_png = make_solid_png(112, 112, 0, 0, 255);
        DecodedImage dec_r, dec_b;
        std::string err;
        CHECK(decode_image(red_png, dec_r, &err), "decode red PNG: " + err);
        CHECK(decode_image(blue_png, dec_b, &err), "decode blue PNG: " + err);
        CHECK(dec_r.width == 112 && dec_r.height == 112, "PNG dims");

        auto pre_r = preprocess_image_for_glimmer(dec_r, {}, /*keep_fp32=*/true);
        auto pre_b = preprocess_image_for_glimmer(dec_b, {}, /*keep_fp32=*/true);
        CHECK(pre_r.grid_h == 8 && pre_r.grid_w == 8 && pre_r.num_image_tokens() == 16, "patch grid 112x112");
        CHECK(pre_r.patch_dim == 1176, "patch_dim == 1176");
        // Verify temporal-major duplication (t=0 == t=1, first 588 == second 588)
        for (int i = 0; i < 588; ++i) {
            CHECK(pre_r.patches_fp32[i] == pre_r.patches_fp32[588 + i], "temporal-major duplication");
        }
        // Verify RGB rescale/normalize: red=(1,-1,-1)
        CHECK(std::fabs(pre_r.patches_fp32[0] - 1.0f) < 1e-4f, "R channel +1.0");
        CHECK(std::fabs(pre_r.patches_fp32[196] - (-1.0f)) < 1e-4f, "G channel -1.0");
        CHECK(std::fabs(pre_r.patches_fp32[392] - (-1.0f)) < 1e-4f, "B channel -1.0");

        // Verify collision-free negative token IDs for two same-resolution images
        CHECK(pre_r.cache_key_hex != pre_b.cache_key_hex, "distinct image SHA-256");
        auto neg_r = derive_image_placeholder_token_ids(pre_r.cache_key_sha256, 16);
        auto neg_b = derive_image_placeholder_token_ids(pre_b.cache_key_sha256, 16);
        for (int i = 0; i < 16; ++i) {
            CHECK(neg_r[i] <= -2 && neg_b[i] <= -2, "placeholder token IDs strictly <= -2");
        }
        CHECK(neg_r != neg_b, "distinct negative IDs for same-res red vs blue");
        std::cout << "[PASS] Codec, smart_resize, temporal-major patchify, and SHA-256 negative IDs\n";
    }

    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";
    const std::string drafter_dir = "models/Muse-Glimmer-1.5-30B-DFlash2-FITQ";

    BpeTokenizer tokenizer;
    tokenizer.load(model_dir);

    GlimmerModel model;
    model.load(model_dir, /*verify_payload=*/false, /*keep_vision_resident=*/true);
    model.configure_kv(KvMode::Q8, 262144);

    DFlash2Runner drafter;
    drafter.load(drafter_dir, model, /*verify_payload=*/false);

    const double idle_before_gib = get_vram_used_gib();
    GlimmerVisionEncoder vision;
    vision.init(model.fitq_file(), model_dir, &model);
    const double idle_after_gib = get_vram_used_gib();
    std::cout << std::fixed << std::setprecision(4)
              << "[VRAM] Dual-model idle before vision.init=" << idle_before_gib
              << " GiB, after=" << idle_after_gib << " GiB (delta="
              << (idle_after_gib - idle_before_gib) * 1024.0 << " MiB)\n";
    CHECK((idle_after_gib - idle_before_gib) * 1024.0 < 1.0, "vision.init() must use 0 B permanent VRAM");

    // 2. Exact mathematical parity vs vision_reference.safetensors (when oracle bundle is present)
    {
        const std::string vis_oracle_path = resolve_oracle_file("vision_reference.safetensors");
        if (vis_oracle_path.empty()) {
            std::cout << "[SKIP] vision_reference.safetensors not found "
                         "(optional: uv run scripts/download_models.py --out-dir models --oracle).\n"
                      << "       Running synthetic 224x224 VRAM leak & RSS stability check.\n";
            auto png = make_solid_png(224, 224, 180, 90, 40);
            DecodedImage dec;
            std::string derr;
            CHECK(decode_image(png, dec, &derr), "decode synthetic 224x224 PNG: " + derr);
            auto pre = preprocess_image_for_glimmer(dec);
            VisionEncodeStats vs1{}, vs2{};
            auto f1 = vision.encode(pre, &vs1, nullptr);
            const double after1 = get_vram_used_gib();
            CHECK(f1.size() == static_cast<size_t>(pre.num_image_tokens()) * 6656, "synthetic feat shape");
            CHECK(vs1.peak_gpu_used_gib < 15.72, "synthetic peak VRAM exceeded 15.72 GiB");
            (void)vision.encode(pre, &vs2, nullptr);
            const double after2 = get_vram_used_gib();
            const double leak_mib = std::fabs(after2 - after1) * 1024.0;
            const double rss_gib = get_host_rss_gib();
            std::cout << "[VRAM Repeat synthetic 224x224] first=" << std::setprecision(4) << after1
                      << " GiB repeat=" << after2 << " GiB delta=" << std::setprecision(3)
                      << leak_mib << " MiB peak=" << vs1.peak_gpu_used_gib << " GiB rss=" << rss_gib << " GiB\n";
            CHECK(leak_mib < 1.0, "VRAM leaked on repeated synthetic encode: " + std::to_string(leak_mib) + " MiB");
            CHECK(rss_gib < 3.0, "Post-encode Host RSS exceeded 3.0 GiB: " + std::to_string(rss_gib));
        } else {
            SafetensorsFile ref(vis_oracle_path);
            for (const char* tag_c : {"sq224", "rect504x280"}) {
                std::string tag(tag_c);
                auto rgb = ref.read_vec<uint8_t>(tag + ".rgb_u8");
                auto shape = ref.info(tag + ".rgb_u8").shape;
                int H = static_cast<int>(shape[0]);
                int W = static_cast<int>(shape[1]);
                DecodedImage dec;
                dec.width = W; dec.height = H; dec.channels = 3; dec.rgb = std::move(rgb);

                auto pre = preprocess_image_for_glimmer(dec, {}, /*keep_fp32=*/true);
                auto ref_pv = ref.read_vec<float>(tag + ".pixel_values");
                CHECK(pre.patches_fp32.size() == ref_pv.size(), tag + " pixel_values size");
                double pv_cos = cosine_sim(pre.patches_fp32.data(), ref_pv.data(), ref_pv.size());
                CHECK(pv_cos >= 0.99999, tag + " pixel_values cos_sim=" + std::to_string(pv_cos));

                VisionEncodeStats vstats;
                std::vector<float> tower_f32;
                auto feat_bf16 = vision.encode(pre, &vstats, &tower_f32);
                const double after_encode_gib = get_vram_used_gib();
                const double peak_gpu_gib = vstats.peak_gpu_used_gib;

                auto ref_tower = ref.read_vec<float>(tag + ".vision_tower_out");
                auto ref_feat = ref.read_vec<float>(tag + ".image_features");
                std::vector<float> feat_f32(feat_bf16.size());
                for (size_t i = 0; i < feat_bf16.size(); ++i) feat_f32[i] = bf16_bits_to_f32(feat_bf16[i]);

                CHECK(tower_f32.size() == ref_tower.size(), tag + " tower size mismatch");
                CHECK(feat_f32.size() == ref_feat.size(), tag + " feat size mismatch");
                double tower_cos = cosine_sim(tower_f32.data(), ref_tower.data(), ref_tower.size());
                double feat_cos = cosine_sim(feat_f32.data(), ref_feat.data(), ref_feat.size());

                std::cout << "[Oracle " << tag << "] pv_cos=" << std::setprecision(6) << pv_cos
                          << " tower_cos=" << tower_cos
                          << " feat_cos=" << feat_cos
                          << " ms=" << std::setprecision(2) << vstats.total_ms
                          << " transient=" << (vstats.peak_transient_vram_bytes / 1048576.0) << " MiB"
                          << " live_peak=" << std::setprecision(3) << peak_gpu_gib << " GiB"
                          << " post_encode_idle=" << after_encode_gib << " GiB"
                          << " aliased=" << (vstats.aliased_model_scratch ? "yes" : "no")
                          << " dblbuf=" << (vstats.used_double_buffer ? "yes" : "no") << "\n";

                // MuseGlimmer's 50-layer ViT-G/14 develops ~196K-magnitude outliers in L31..L49.
                // Verified L0=1.000000, L10=0.999997, L20=0.999994, L30=0.999981 vs PyTorch BF16;
                // both thresholds exceed PyTorch's own BF16-vs-FP32 floor (sq224=0.9858, rect=0.9777).
                if (tag == "sq224") {
                    CHECK(tower_cos >= 0.995, tag + " vision_tower cos_sim < 0.995: " + std::to_string(tower_cos));
                    CHECK(feat_cos >= 0.996, tag + " image_features cos_sim < 0.996: " + std::to_string(feat_cos));
                } else {
                    CHECK(tower_cos >= 0.985, tag + " vision_tower cos_sim < 0.985: " + std::to_string(tower_cos));
                    CHECK(feat_cos >= 0.985, tag + " image_features cos_sim < 0.985: " + std::to_string(feat_cos));
                }
                CHECK(peak_gpu_gib < 15.72, tag + " live peak VRAM exceeded 15.72 GiB");

                // Repeat same-shape encode immediately to prove 0 B VRAM leak once HIP caching pool is warm
                if (tag == "rect504x280") {
                    VisionEncodeStats vstats2;
                    (void)vision.encode(pre, &vstats2, nullptr);
                    const double after_repeat_gib = get_vram_used_gib();
                    const double leak_mib = std::fabs(after_repeat_gib - after_encode_gib) * 1024.0;
                    std::cout << "[VRAM Repeat rect504x280] first=" << std::setprecision(4) << after_encode_gib
                              << " GiB repeat=" << after_repeat_gib << " GiB delta=" << std::setprecision(3)
                              << leak_mib << " MiB repeat_ms=" << std::setprecision(2) << vstats2.total_ms << "\n";
                    CHECK(leak_mib < 1.0, "VRAM leaked on repeated same-shape encode: " + std::to_string(leak_mib) + " MiB");
                    const double rss_gib = get_host_rss_gib();
                    std::cout << "[RSS Post-Encode] host_rss=" << std::setprecision(3) << rss_gib << " GiB\n";
                    CHECK(rss_gib < 3.0, "Post-encode Host RSS exceeded 3.0 GiB: " + std::to_string(rss_gib));
                }
            }
            std::cout << "[PASS] Vision oracle parity (sq224 + rect504x280 multi-window) & VRAM stability\n";
        }
    }

    // 3. Multimodal 3-Tier Prefix Cache (Tier-0 + Tier-2 NVMe A->B->A bit-exact parity + 0 ViT re-exec)
    {
        namespace fs = std::filesystem;
        std::string tmp_dir = "/tmp/glimmer_test_vision_tier2_" + std::to_string(::getpid());
        fs::remove_all(tmp_dir);
        PrefixCache pc(4, true);
        pc.configure_disk_cache(tmp_dir, 4ULL << 30);

        auto red_png = make_solid_png(112, 112, 255, 0, 0);
        auto blue_png = make_solid_png(112, 112, 0, 0, 255);
        DecodedImage dec_r, dec_b;
        decode_image(red_png, dec_r);
        decode_image(blue_png, dec_b);
        auto pre_r = preprocess_image_for_glimmer(dec_r);
        auto pre_b = preprocess_image_for_glimmer(dec_b);

        auto build_mm_prompt = [&](const PreprocessedImage& pre, const std::string& q)
            -> std::pair<std::vector<int32_t>, int> {
            std::string pre_txt = "<|begin_of_text|><|start|>user<|message|>";
            std::string post_txt = q + "<|eot|><|start|>assistant<|message|>";
            auto ids = tokenizer.encode(pre_txt, false, true);
            ids.push_back(BpeTokenizer::kImageStartId);
            int span_start = static_cast<int>(ids.size());
            auto neg = derive_image_placeholder_token_ids(pre.cache_key_sha256, pre.num_image_tokens());
            ids.insert(ids.end(), neg.begin(), neg.end());
            ids.push_back(BpeTokenizer::kImageEndId);
            auto tail = tokenizer.encode(post_txt, false, true);
            ids.insert(ids.end(), tail.begin(), tail.end());
            return {ids, span_start};
        };

        auto [prompt_a1, start_a] = build_mm_prompt(pre_r, " What color is this image? Answer in one word.");
        auto [prompt_a2, start_a2] = build_mm_prompt(pre_r, " What color is this image? Answer in one word. Repeat once more.");
        auto [prompt_b, start_b] = build_mm_prompt(pre_b, " What color is this image? Answer in one word.");

        int vit_calls = 0;
        std::shared_ptr<const std::vector<uint16_t>> emb_a, emb_b;
        auto make_span = [&](const PreprocessedImage& pre, int s, std::shared_ptr<const std::vector<uint16_t>>& hold) {
            std::vector<PendingImageSpan> v(1);
            v[0].start_pos = s;
            v[0].num_tokens = pre.num_image_tokens();
            v[0].resolve_embeds = [&]() -> const uint16_t* {
                ++vit_calls;
                hold = vision.encode_or_cached(pre);
                return hold->data();
            };
            return v;
        };

        SamplingParams greedy; greedy.temperature = 0.0f;
        std::vector<int32_t> out_ids;
        auto spans_a1 = make_span(pre_r, start_a, emb_a);
        auto st1 = drafter.generate(model, prompt_a1, 4, greedy, true, {BpeTokenizer::kEotId},
                                    out_ids, nullptr, nullptr, &pc, nullptr, &spans_a1);
        CHECK(vit_calls == 1, "Turn 1 must encode image A exactly once");
        std::vector<float> cold_logits(model.config().vocab_size);
        {
            // Capture exact prefill logits for prompt_a1 (cold baseline)
            std::vector<MultimodalEmbedSpan> ms = {{start_a, pre_r.num_image_tokens(), emb_a->data()}};
            model.reset_kv();
            model.forward_tokens(prompt_a1.data(), static_cast<int>(prompt_a1.size()), 0, true, false,
                                 nullptr, 0, nullptr, nullptr, nullptr, nullptr, &ms);
            CHECK(hipStreamSynchronize(model.default_stream()) == hipSuccess, "cold sync");
            CHECK(hipMemcpy(cold_logits.data(), model.d_logits_f32(),
                            cold_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "cold D2H");
        }
        // Re-commit A1 cleanly into cache (cold run above bypassed cache)
        pc.clear();
        vit_calls = 0;
        auto st_a1 = drafter.generate(model, prompt_a1, 2, greedy, true, {BpeTokenizer::kEotId},
                                      out_ids, nullptr, nullptr, &pc, nullptr, &spans_a1);
        CHECK(vit_calls == 0, "Feature cache hit should skip ViT re-encode on A1");

        // Turn 2 follow-up on A -> must hit Tier-0 with 0 resolve_embeds calls!
        vit_calls = 0;
        auto spans_a2 = make_span(pre_r, start_a2, emb_a);
        auto st_a2 = drafter.generate(model, prompt_a2, 4, greedy, true, {BpeTokenizer::kEotId},
                                      out_ids, nullptr, nullptr, &pc, nullptr, &spans_a2);
        CHECK(vit_calls == 0, "Turn 2 multimodal follow-up must NOT call resolve_embeds");
        CHECK(st_a2.cache_tier == static_cast<int>(PrefixCacheTier::Tier0),
              "Turn 2 must hit Tier-0, got tier=" + std::to_string(st_a2.cache_tier));

        // Switch to image B (same resolution!) -> MUST NOT collide with image A!
        vit_calls = 0;
        auto spans_b = make_span(pre_b, start_b, emb_b);
        auto st_b = drafter.generate(model, prompt_b, 4, greedy, true, {BpeTokenizer::kEotId},
                                     out_ids, nullptr, nullptr, &pc, nullptr, &spans_b);
        CHECK(vit_calls == 1, "Image B (different SHA-256, same resolution) must NOT collide with A");
        // Tokens [0..start_b) are shared text header (<|begin_of_text|><|start|>user<|message|><|image_start|>);
        // image token at index start_b MUST mismatch!
        CHECK(st_b.cached_tokens <= start_b,
              "Image B must not reuse image A's KV tokens (cached=" + std::to_string(st_b.cached_tokens) +
              ", start_b=" + std::to_string(start_b) + ")");

        // Clear Tier-0 & Tier-1 RAM to force Tier-2 NVMe restore for A1!
        pc.clear();
        vision.clear_cache();
        vit_calls = 0;
        auto hit_a1 = pc.prepare_prefix(model, &drafter, prompt_a1, true);
        CHECK(hit_a1.tier == PrefixCacheTier::Tier2,
              "After pc.clear(), A1 must hit Tier-2 NVMe, got tier=" + std::to_string(static_cast<int>(hit_a1.tier)));
        CHECK(hit_a1.hit_tokens == static_cast<int>(prompt_a1.size()) - 1, "Tier-2 hit len mismatch");
        // Complete the final 1 token & compare full 202,048 logits bit-exact against cold prefill!
        int rem = static_cast<int>(prompt_a1.size()) - hit_a1.hit_tokens;
        model.forward_tokens(prompt_a1.data() + hit_a1.hit_tokens, rem, hit_a1.hit_tokens, true, false);
        CHECK(hipStreamSynchronize(model.default_stream()) == hipSuccess, "tier2 sync");
        std::vector<float> t2_logits(model.config().vocab_size);
        CHECK(hipMemcpy(t2_logits.data(), model.d_logits_f32(), t2_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "tier2 D2H");
        float max_diff = 0.0f;
        for (size_t i = 0; i < cold_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cold_logits[i] - t2_logits[i]));
        }
        std::cout << "[Cache] A1_turn1_cached=" << st_a1.cached_tokens
                  << " A2_tier=" << st_a2.cache_tier << " A2_cached=" << st_a2.cached_tokens
                  << " B_cached=" << st_b.cached_tokens
                  << " A1_tier2_max_logit_diff=" << std::scientific << max_diff << "\n" << std::fixed;
        CHECK(max_diff == 0.0f, "Tier-2 multimodal A->B->A logit parity must be bit-exact (0.0), got " + std::to_string(max_diff));
        (void)st1;
        fs::remove_all(tmp_dir);
        std::cout << "[PASS] Multimodal 3-Tier Prefix Cache (Tier-0 + zero collision + Tier-2 bit-exact)\n";
    }

    // 4. End-to-End HTTP Multimodal VQA across all 3 endpoints + --no-vision 400 check
    {
        auto red_b64 = base64_encode(make_solid_png(168, 168, 255, 0, 0));
        auto blue_b64 = base64_encode(make_solid_png(168, 168, 0, 0, 255));
        auto green_b64 = base64_encode(make_solid_png(168, 168, 0, 255, 0));

        PrefixCache http_pc(8, true);
        HttpServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.vision_enabled = true;
        cfg.default_effort = "low";

        HttpServerCallbacks cbs;
        cbs.generate_fn = [&](const GenerateRequest& req) -> GenerateOutput {
            GenerateOutput out;
            std::vector<std::shared_ptr<const std::vector<uint16_t>>> holds(req.images.size());
            std::vector<PendingImageSpan> spans;
            for (size_t i = 0; i < req.images.size(); ++i) {
                PendingImageSpan s;
                s.start_pos = req.images[i].start_pos;
                s.num_tokens = req.images[i].num_tokens;
                s.resolve_embeds = [&, i]() -> const uint16_t* {
                    const auto& pi = req.images[i];
                    if (!pi.decoded.rgb.empty()) {
                        holds[i] = vision.encode_or_cached(pi.decoded, {}, pi.cache_key_hex);
                    } else {
                        DecodedImage dec;
                        std::string derr;
                        if (!decode_image_from_source(pi.lazy_source, dec, &derr)) {
                            throw std::runtime_error("lazy decode failed: " + derr);
                        }
                        auto [rh, rw] = glimmer_smart_resize(dec.height, dec.width, 28, 4096);
                        const auto key = sha256_to_hex(compute_image_cache_key(
                            dec.raw_bytes.data(), dec.raw_bytes.size(), 1, rh / 14, rw / 14));
                        holds[i] = vision.encode_or_cached(dec, {}, key);
                    }
                    return holds[i]->data();
                };
                spans.push_back(std::move(s));
            }
            out.stats = drafter.generate(
                model, req.prompt_ids, req.max_new_tokens, req.sampling,
                req.use_speculative, req.stop_token_ids, out.generated_ids,
                req.on_token, nullptr, req.use_prefix_cache ? &http_pc : nullptr,
                req.should_abort, spans.empty() ? nullptr : &spans);
            return out;
        };
        cbs.runtime_info_fn = [&]() -> RuntimeInfo {
            RuntimeInfo ri;
            ri.max_context = model.kv_pool().max_ctx();
            ri.has_drafter = true;
            auto vm = vision.metrics();
            ri.vision_ready = vm.ready;
            ri.vision_encodes = vm.encodes;
            ri.vision_total_encode_ms = vm.total_encode_ms;
            ri.vision_cache_hits = vm.cache_hits;
            ri.vision_cache_entries = vm.cache_entries;
            return ri;
        };

        HttpServer srv(tokenizer, &http_pc, cfg, cbs);
        int port = srv.start_listening();
        std::thread th([&]() { srv.serve_forever(); });

        // 4a. POST /v1/chat/completions (RED image)
        {
            std::string body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":128,"temperature":0,"reasoning_effort":"low","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)" + red_b64 + R"("}},{"type":"text","text":"What is the single dominant color of this solid image? Reply with only the color word."}]}]})";
            auto [st, resp] = http_post_json(port, "/v1/chat/completions", body);
            CHECK(st == 200, "Chat VQA status " + std::to_string(st) + ": " + resp);
            auto j = JsonParser::parse(resp);
            std::string txt = j.at("choices").as_array()[0].at("message").at("content").as_string();
            std::cout << "[HTTP Chat RED] -> " << txt << "\n";
            CHECK(lower_str(txt).find("red") != std::string::npos, "Chat RED expected 'red', got: " + txt);
        }

        // 4b. POST /v1/responses (BLUE image)
        {
            std::string body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_output_tokens":128,"temperature":0,"reasoning":{"effort":"low"},"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,)" + blue_b64 + R"("},{"type":"input_text","text":"What is the single dominant color of this solid image? Reply with only the color word."}]}]})";
            auto [st, resp] = http_post_json(port, "/v1/responses", body);
            CHECK(st == 200, "Responses VQA status " + std::to_string(st) + ": " + resp);
            auto j = JsonParser::parse(resp);
            std::string txt;
            if (j.contains("output_text") && j.at("output_text").is_string()) {
                txt = j.at("output_text").as_string();
            } else {
                for (const auto& item : j.at("output").as_array()) {
                    if (item.contains("type") && item.at("type").as_string() != "message") continue;
                    if (item.contains("content") && item.at("content").is_array()) {
                        for (const auto& c : item.at("content").as_array()) {
                            if (c.contains("text") && c.at("text").is_string()) txt += c.at("text").as_string();
                        }
                    }
                }
            }
            std::cout << "[HTTP Responses BLUE] -> " << txt << "\n";
            CHECK(lower_str(txt).find("blue") != std::string::npos, "Responses BLUE expected 'blue', got: " + txt);
        }

        // 4c. POST /v1/messages (GREEN image)
        {
            std::string body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":128,"temperature":0,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + green_b64 + R"("}},{"type":"text","text":"What is the single dominant color of this solid image? Reply with only the color word."}]}]})";
            auto [st, resp] = http_post_json(port, "/v1/messages", body);
            CHECK(st == 200, "Messages VQA status " + std::to_string(st) + ": " + resp);
            auto j = JsonParser::parse(resp);
            std::string txt;
            for (const auto& blk : j.at("content").as_array()) {
                if (blk.at("type").as_string() == "text") txt += blk.at("text").as_string();
            }
            std::cout << "[HTTP Messages GREEN] -> " << txt << "\n";
            CHECK(lower_str(txt).find("green") != std::string::npos, "Messages GREEN expected 'green', got: " + txt);
        }

        // 4e. Regression: previous_response_id & thinking.signature splice after full KV eviction
        {
            // Responses Turn 1 (RED image) -> evict ALL KV & feature cache -> Turn 2 via previous_response_id
            std::string r1_body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_output_tokens":128,"temperature":0,"store":true,"reasoning":{"effort":"low"},"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,)" + red_b64 + R"("},{"type":"input_text","text":"What color is this solid image? Reply with one word."}]}]})";
            auto [s1, resp1] = http_post_json(port, "/v1/responses", r1_body);
            CHECK(s1 == 200, "Regression Responses T1 status " + std::to_string(s1) + ": " + resp1);
            auto j1 = JsonParser::parse(resp1);
            std::string rid1 = j1.at("id").as_string();

            http_pc.invalidate_live_vram();
            http_pc.clear();
            model.reset_kv();
            vision.clear_cache();

            std::string r2_body = R"({"model":"muse-glimmer-1.5-30b-fitq","previous_response_id":")" + rid1 + R"(","max_output_tokens":128,"temperature":0,"reasoning":{"effort":"low"},"input":[{"role":"user","content":[{"type":"input_text","text":"Repeat that color word once."}]}]})";
            auto [s2, resp2] = http_post_json(port, "/v1/responses", r2_body);
            CHECK(s2 == 200, "Regression Responses T2 post-eviction status " + std::to_string(s2) + ": " + resp2);
            auto j2 = JsonParser::parse(resp2);
            std::string txt2;
            if (j2.contains("output_text") && j2.at("output_text").is_string()) {
                txt2 = j2.at("output_text").as_string();
            } else {
                for (const auto& item : j2.at("output").as_array()) {
                    if (item.contains("type") && item.at("type").as_string() != "message") continue;
                    if (item.contains("content") && item.at("content").is_array()) {
                        for (const auto& c : item.at("content").as_array()) {
                            if (c.contains("text") && c.at("text").is_string()) txt2 += c.at("text").as_string();
                        }
                    }
                }
            }
            std::cout << "[Regression Responses T2 post-eviction RED] -> " << txt2 << "\n";
            CHECK(lower_str(txt2).find("red") != std::string::npos, "Responses T2 expected 'red', got: " + txt2);

            // Messages Turn 1 (GREEN image, thinking enabled so signature is emitted) -> evict KV -> Turn 2 with signature
            std::string m1_body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":128,"temperature":0,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + green_b64 + R"("}},{"type":"text","text":"What color is this solid image? Reply with one word."}]}]})";
            auto [ms1, mresp1] = http_post_json(port, "/v1/messages", m1_body);
            CHECK(ms1 == 200, "Regression Messages T1 status " + std::to_string(ms1) + ": " + mresp1);
            auto mj1 = JsonParser::parse(mresp1);
            std::string asst_blocks = "[";
            bool has_sig = false;
            bool first_blk = true;
            for (const auto& blk : mj1.at("content").as_array()) {
                if (!first_blk) asst_blocks += ",";
                first_blk = false;
                if (blk.at("type").as_string() == "thinking" && blk.contains("signature") && !blk.at("signature").as_string().empty()) {
                    has_sig = true;
                }
                asst_blocks += json_stringify(blk);
            }
            asst_blocks += "]";

            http_pc.invalidate_live_vram();
            http_pc.clear();
            model.reset_kv();
            vision.clear_cache();

            if (has_sig) {
                std::string m2_body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":128,"temperature":0,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + green_b64 + R"("}},{"type":"text","text":"What color is this solid image? Reply with one word."}]},{"role":"assistant","content":)" + asst_blocks + R"(},{"role":"user","content":"Repeat that color word once."}]})";
                auto [ms2, mresp2] = http_post_json(port, "/v1/messages", m2_body);
                CHECK(ms2 == 200, "Regression Messages T2 post-eviction status " + std::to_string(ms2) + ": " + mresp2);
                auto mj2 = JsonParser::parse(mresp2);
                std::string mtxt2;
                for (const auto& blk : mj2.at("content").as_array()) {
                    if (blk.at("type").as_string() == "text") mtxt2 += blk.at("text").as_string();
                }
                std::cout << "[Regression Messages T2 post-eviction GREEN] -> " << mtxt2 << "\n";
                CHECK(lower_str(mtxt2).find("green") != std::string::npos, "Messages T2 expected 'green', got: " + mtxt2);
            } else {
                std::cout << "[Regression Messages T1] note: no thinking block emitted at low budget\n";
            }

            // Midnight date-pinning check when first user message starts with an image
            JsonValue mm_msgs = JsonValue::make_array();
            JsonValue um = JsonValue::make_object();
            um.set_field("role", "user");
            JsonValue parts = JsonValue::make_array();
            JsonValue ip = JsonValue::make_object();
            ip.set_field("type", "image_url");
            ip.set_field("image_url", "data:image/png;base64," + red_b64);
            parts.push_back(std::move(ip));
            JsonValue tp = JsonValue::make_object();
            tp.set_field("type", "text");
            tp.set_field("text", "Hi");
            parts.push_back(std::move(tp));
            um.set_field("content", std::move(parts));
            mm_msgs.push_back(std::move(um));

            ChatTemplateOptions pin_opts;
            pin_opts.reasoning_effort = "low";
            pin_opts.current_date = "2026-12-24";
            std::string rendered_d1 = render_chat_template(mm_msgs, nullptr, nullptr, pin_opts);
            std::vector<int32_t> cached_d1 = tokenizer.encode(rendered_d1, false, true);
            // Replace kPatchId with expanded <|image_start|> + neg ID + <|image_end|> as cache stores it
            for (size_t i = 0; i < cached_d1.size(); ++i) {
                if (cached_d1[i] == BpeTokenizer::kPatchId) {
                    cached_d1[i] = BpeTokenizer::kImageStartId;
                    cached_d1.insert(cached_d1.begin() + static_cast<ptrdiff_t>(i + 1), {-12345, BpeTokenizer::kImageEndId});
                    break;
                }
            }
            PrefixCache pin_pc(4, true);
            pin_pc.commit_active_state(cached_d1, static_cast<int>(cached_d1.size()), false, 0);
            ChatTemplateOptions query_opts;
            query_opts.reasoning_effort = "low";
            std::string pinned = resolve_session_pinned_date(mm_msgs, nullptr, nullptr, query_opts, tokenizer, &pin_pc, "2026-12-25");
            CHECK(pinned == "2026-12-24", "Expected midnight-pinned date 2026-12-24 for image-first prompt, got: " + pinned);
            std::cout << "[PASS] Eviction-splice regression (Responses + Messages) & midnight date pinning\n";
        }

        srv.stop();
        th.join();

        // 4d. --no-vision rejects image with clean 400 invalid_request_error
        HttpServerConfig nv_cfg = cfg;
        nv_cfg.vision_enabled = false;
        HttpServer nv_srv(tokenizer, &http_pc, nv_cfg, cbs);
        int nv_port = nv_srv.start_listening();
        std::thread nv_th([&]() { nv_srv.serve_forever(); });
        {
            std::string body = R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)" + red_b64 + R"("}},{"type":"text","text":"Color?"}]}]})";
            auto [st, resp] = http_post_json(nv_port, "/v1/chat/completions", body);
            CHECK(st == 400 && resp.find("invalid_request_error") != std::string::npos,
                  "--no-vision should return 400 invalid_request_error, got " + std::to_string(st) + ": " + resp);
        }
        nv_srv.stop();
        nv_th.join();
        std::cout << "[PASS] End-to-end HTTP multimodal VQA (Chat, Responses, Messages) + --no-vision 400\n";
    }

    std::cout << "=== ALL MULTIMODAL VISION TESTS PASSED ===\n";
    return 0;
}
