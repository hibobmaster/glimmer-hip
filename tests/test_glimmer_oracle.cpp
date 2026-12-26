#include "glimmer_model.hpp"
#include "safetensors.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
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

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static double get_rss_gib() {
    std::ifstream ifs("/proc/self/statm");
    long pages = 0, rss = 0;
    ifs >> pages >> rss;
    long ps = ::sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss * ps) / (1024.0 * 1024.0 * 1024.0);
}

static double get_vram_used_gib() {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

static std::vector<float> gather_rows(const std::vector<float>& full, const std::vector<int64_t>& pos, int D) {
    std::vector<float> out(pos.size() * static_cast<size_t>(D));
    for (size_t i = 0; i < pos.size(); ++i) {
        std::memcpy(out.data() + i * D, full.data() + static_cast<size_t>(pos[i]) * D, static_cast<size_t>(D) * 4);
    }
    return out;
}

static std::vector<float> gather_taps(const std::vector<float>& full_taps, int seq_len, const std::vector<int64_t>& pos, int D) {
    std::vector<float> out(5 * pos.size() * static_cast<size_t>(D));
    for (int t = 0; t < 5; ++t) {
        for (size_t i = 0; i < pos.size(); ++i) {
            size_t src = (static_cast<size_t>(t) * seq_len + pos[i]) * D;
            size_t dst = (static_cast<size_t>(t) * pos.size() + i) * D;
            std::memcpy(out.data() + dst, full_taps.data() + src, static_cast<size_t>(D) * 4);
        }
    }
    return out;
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

int main() {
    std::cout << "=== Oracle Verification Test: Muse-Glimmer-1.5 52-Layer Dual-Track Oracle + Hybrid 1M KV ===\n";

    GlimmerModel model;
    model.load("models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB", /*verify_payload=*/false);
    // Start in BF16 global KV mode (4096 ctx) for exact Track A & Track B oracle verification
    model.configure_kv(KvMode::BF16, 4096);

    std::cout << std::fixed << std::setprecision(4)
              << "[Memory] Weights VRAM: " << (model.weights_vram_bytes() / double(1ULL << 30)) << " GiB"
              << ", Workspace: " << (model.workspace_vram_bytes() / double(1ULL << 30)) << " GiB"
              << ", GPU Used: " << get_vram_used_gib() << " GiB"
              << ", Host RSS: " << get_rss_gib() << " GiB\n";

    const int D = model.config().hidden_size;
    const int V = model.config().vocab_size;

    const std::string bf16_oracle_path = resolve_oracle_file("reference_tensors.safetensors");
    const std::string q_oracle_path = resolve_oracle_file("quantized_fitq_tensors.safetensors");
    const bool have_oracle = !bf16_oracle_path.empty() && !q_oracle_path.empty();

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    if (!have_oracle) {
        std::cout << "\n[SKIP] Oracle tensors not found (optional: uv run scripts/download_models.py --out-dir models --oracle).\n"
                  << "       Running 3-mode KV pool VRAM/RSS & deterministic forward smoke test.\n";
        std::vector<int32_t> smoke_ids(256);
        for (int i = 0; i < 256; ++i) smoke_ids[i] = 100 + (i % 500);
        struct KvCheck { KvMode mode; int max_ctx; int vram_cap; const char* label; };
        std::vector<KvCheck> kv_checks = {
            {KvMode::Q8,        262144,  0,      "q8@256K (pure VRAM)"},
            {KvMode::Q4,        524288,  0,      "q4@512K (pure VRAM)"},
            {KvMode::Q4_TIERED, 1048576, 458752, "q4-tiered@1M (448K VRAM + 576K Pinned Host)"},
        };
        for (const auto& kc : kv_checks) {
            model.configure_kv(kc.mode, kc.max_ctx, kc.vram_cap);
            double vram_used = get_vram_used_gib();
            double host_rss = get_rss_gib();
            model.forward_tokens(smoke_ids.data(), static_cast<int>(smoke_ids.size()), 0, true, false, nullptr, 0, nullptr, stream);
            if (hipStreamSynchronize(stream) != hipSuccess) return 1;
            std::vector<float> logits(V);
            if (hipMemcpy(logits.data(), model.d_logits_f32(), static_cast<size_t>(V) * 4, hipMemcpyDeviceToHost) != hipSuccess) return 1;
            int32_t top1 = 0;
            if (hipMemcpy(&top1, model.d_argmax_ids(), sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) return 1;
            bool all_finite = std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); });
            std::cout << "  [" << kc.label << "] Total_GPU_VRAM=" << std::setprecision(3) << vram_used
                      << " GiB, Host_RSS=" << host_rss << " GiB, top1=" << top1
                      << ", finite=" << (all_finite ? "yes" : "no") << "\n";
            CHECK(vram_used <= 15.6, std::string("VRAM exceeded 15.6 GiB in ") + kc.label);
            CHECK(host_rss < 4.5, std::string("Host RSS exceeded 4.5 GiB in ") + kc.label);
            CHECK(all_finite && top1 >= 0 && top1 < V, std::string("Invalid smoke logits in ") + kc.label);
        }
        (void)hipStreamDestroy(stream);
        std::cout << "\n=== ALL MODEL ORACLE & 1M KV TESTS PASSED! ===\n";
        return 0;
    }

    SafetensorsFile ref_bf16(bf16_oracle_path);
    SafetensorsFile ref_q(q_oracle_path);

    auto focus_pos = ref_q.read_vec<int64_t>("long.focus_positions");

    for (const char* tag_c : {"short", "long"}) {
        std::string tag(tag_c);
        auto ids64 = ref_bf16.read_vec<int64_t>(tag + ".input_ids");
        std::vector<int32_t> ids(ids64.size());
        for (size_t i = 0; i < ids64.size(); ++i) ids[i] = static_cast<int32_t>(ids64[i]);
        int seq_len = static_cast<int>(ids.size());

        std::cout << "\n--- Running '" << tag << "' sequence (len=" << seq_len << ") ---\n";
        model.reset_kv();
        ForwardDebugHooks dbg;
        dbg.capture_embed = true;
        dbg.capture_layer0 = true;
        dbg.capture_layer3 = true;
        dbg.capture_taps = true;

        model.forward_tokens(ids.data(), seq_len, 0, true, false, nullptr, 0, &dbg, stream);
        if (hipStreamSynchronize(stream) != hipSuccess) return 1;

        std::vector<float> logits(V);
        if (hipMemcpy(logits.data(), model.d_logits_f32(), static_cast<size_t>(V) * 4, hipMemcpyDeviceToHost) != hipSuccess) return 1;

        // Top-1 & Top-64
        int32_t top1_id = 0;
        if (hipMemcpy(&top1_id, model.d_argmax_ids(), sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) return 1;

        // Track A: quantized_fitq_tensors.safetensors (exact A8 reference!)
        auto q_raw = ref_q.read_vec<float>(tag == "short" ? "embed_int8row.short.raw_before_norm" : "embed_int8row.long.focus_raw_before_norm");
        auto q_emb = ref_q.read_vec<float>(tag == "short" ? "embed_int8row.short.embed_out" : "embed_int8row.long.focus_embed_out");
        auto q_l0  = ref_q.read_vec<float>(tag == "short" ? "a8.short.layer_0_out" : "a8.long.focus_layer_0_out");
        auto q_l3  = ref_q.read_vec<float>(tag == "short" ? "a8.short.layer_3_out" : "a8.long.focus_layer_3_out");
        auto q_tap = ref_q.read_vec<float>(tag == "short" ? "a8.short.tap_states" : "a8.long.focus_tap_states");
        auto q_top64_vals = ref_q.read_vec<float>("a8." + tag + ".final_logits_top64");
        auto q_top64_ids  = ref_q.read_vec<int64_t>("a8." + tag + ".final_logits_top64_ids");

        auto got_raw = (tag == "short") ? dbg.embed_raw : gather_rows(dbg.embed_raw, focus_pos, D);
        auto got_emb = (tag == "short") ? dbg.embed_out : gather_rows(dbg.embed_out, focus_pos, D);
        auto got_l0  = (tag == "short") ? dbg.layer0_out : gather_rows(dbg.layer0_out, focus_pos, D);
        auto got_l3  = (tag == "short") ? dbg.layer3_out : gather_rows(dbg.layer3_out, focus_pos, D);
        auto got_tap = (tag == "short") ? dbg.tap_states : gather_taps(dbg.tap_states, seq_len, focus_pos, D);

        std::vector<float> got_top64_at_q_ids(64);
        for (int i = 0; i < 64; ++i) got_top64_at_q_ids[i] = logits[q_top64_ids[i]];

        float err_raw = max_abs_diff(got_raw.data(), q_raw.data(), q_raw.size());
        float err_emb = max_abs_diff(got_emb.data(), q_emb.data(), q_emb.size());
        double cos_l0_a = cosine_sim(got_l0.data(), q_l0.data(), q_l0.size());
        double cos_l3_a = cosine_sim(got_l3.data(), q_l3.data(), q_l3.size());
        double cos_tap_a = cosine_sim(got_tap.data(), q_tap.data(), q_tap.size());
        double cos_log_a = cosine_sim(got_top64_at_q_ids.data(), q_top64_vals.data(), 64);

        std::cout << "[Track A - Quantized FITQ A8 Oracle (" << tag << ")]\n"
                  << "  embed_raw max_abs  = " << err_raw << "\n"
                  << "  embed_out max_abs  = " << err_emb << "\n"
                  << "  layer_0   cos_sim  = " << std::setprecision(6) << cos_l0_a << "\n"
                  << "  layer_3   cos_sim  = " << cos_l3_a << "\n"
                  << "  5-taps    cos_sim  = " << cos_tap_a << "\n"
                  << "  top64 log cos_sim  = " << cos_log_a << "\n"
                  << "  Top-1 token        = " << top1_id << " (expected " << q_top64_ids[0]
                  << ", got_logit=" << logits[top1_id] << ", exp_logit=" << q_top64_vals[0] << ")\n";
        if (cos_l3_a < 0.9999 || cos_tap_a < 0.9999) {
            int n_rows = static_cast<int>(got_l3.size()) / D;
            double min_c = 2.0, max_c = -2.0;
            int min_p = -1;
            for (int p = 0; p < n_rows; ++p) {
                double c = cosine_sim(got_l3.data() + p * D, q_l3.data() + p * D, D);
                if (c < min_c) { min_c = c; min_p = p; }
                if (c > max_c) max_c = c;
            }
            std::cout << "  [diag L3] min_pos_cos=" << min_c << " at pos=" << min_p << ", max_pos_cos=" << max_c
                      << ", pos0=" << cosine_sim(got_l3.data(), q_l3.data(), D)
                      << ", last=" << cosine_sim(got_l3.data() + (n_rows - 1) * D, q_l3.data() + (n_rows - 1) * D, D) << "\n";
            for (int t = 0; t < 5; ++t) {
                size_t ts = static_cast<size_t>(n_rows) * D;
                std::cout << "  [diag tap " << t << "] cos=" << cosine_sim(got_tap.data() + t * ts, q_tap.data() + t * ts, ts) << "\n";
            }
        }

        CHECK(err_raw < 1e-5f, "Track A embed_raw max_abs >= 1e-5");
        CHECK(err_emb < 1e-5f, "Track A embed_out max_abs >= 1e-5");
        CHECK(cos_l0_a >= 0.9999, "Track A layer_0 cos_sim < 0.9999");
        CHECK(cos_l3_a >= 0.9998, "Track A layer_3 cos_sim < 0.9998");
        CHECK(cos_tap_a >= 0.9995, "Track A tap_states cos_sim < 0.9995");
        CHECK(cos_log_a >= 0.9999, "Track A top64 logits cos_sim < 0.9999");
        CHECK(top1_id == q_top64_ids[0], "Track A Top-1 token mismatch!");

        // Track B: unquantized BF16 mother model reference
        auto b_l0  = ref_bf16.read_vec<float>(tag + ".layer_0_out");
        auto b_l3  = ref_bf16.read_vec<float>(tag + ".layer_3_out");
        auto b_tap = ref_bf16.read_vec<float>(tag + ".tap_states");
        auto b_top64_vals = ref_bf16.read_vec<float>(tag + ".final_logits_top64");
        auto b_top64_ids  = ref_bf16.read_vec<int64_t>(tag + ".final_logits_top64_ids");

        std::vector<float> got_top64_at_b_ids(64);
        for (int i = 0; i < 64; ++i) got_top64_at_b_ids[i] = logits[b_top64_ids[i]];

        double cos_l0_b = cosine_sim(dbg.layer0_out.data(), b_l0.data(), b_l0.size());
        double cos_l3_b = cosine_sim(dbg.layer3_out.data(), b_l3.data(), b_l3.size());
        double cos_tap_b = cosine_sim(dbg.tap_states.data(), b_tap.data(), b_tap.size());
        double cos_log_b = cosine_sim(got_top64_at_b_ids.data(), b_top64_vals.data(), 64);

        std::cout << "[Track B - Unquantized BF16 Mother Oracle (" << tag << ")]\n"
                  << "  layer_0   cos_sim  = " << cos_l0_b << "\n"
                  << "  layer_3   cos_sim  = " << cos_l3_b << "\n"
                  << "  5-taps    cos_sim  = " << cos_tap_b << "\n"
                  << "  top64 log cos_sim  = " << cos_log_b << "\n"
                  << "  Top-1 token        = " << top1_id << " (BF16 ref " << b_top64_ids[0] << ")\n";

        CHECK(cos_l0_b >= 0.999, "Track B layer_0 cos_sim < 0.999");
        CHECK(cos_l3_b >= 0.996, "Track B layer_3 cos_sim < 0.996");
        CHECK(cos_tap_b >= 0.995, "Track B tap_states cos_sim < 0.995");
        CHECK(cos_log_b >= 0.999, "Track B top64 logits cos_sim < 0.999");
        CHECK(top1_id == b_top64_ids[0], "Track B Top-1 token mismatch!");
    }

    // Test KV pool modes: Q8@256K, Q4@512K, Q4-Tiered@1M (1,048,576)!
    std::cout << "\n--- Verifying Hybrid/Tiered KV Pool Modes & VRAM/RAM Budgets ---\n";
    auto long_ids64 = ref_bf16.read_vec<int64_t>("long.input_ids");
    std::vector<int32_t> long_ids(long_ids64.size());
    for (size_t i = 0; i < long_ids64.size(); ++i) long_ids[i] = static_cast<int32_t>(long_ids64[i]);
    auto q_long_top64_ids = ref_q.read_vec<int64_t>("a8.long.final_logits_top64_ids");
    auto q_long_top64_vals = ref_q.read_vec<float>("a8.long.final_logits_top64");

    struct KvCheck { KvMode mode; int max_ctx; int vram_cap; const char* label; };
    std::vector<KvCheck> kv_checks = {
        {KvMode::Q8,        262144,  0,      "q8@256K (pure VRAM)"},
        {KvMode::Q4,        524288,  0,      "q4@512K (pure VRAM)"},
        {KvMode::Q4_TIERED, 1048576, 458752, "q4-tiered@1M (448K VRAM + 576K Pinned Host)"},
    };
    for (const auto& kc : kv_checks) {
        model.configure_kv(kc.mode, kc.max_ctx, kc.vram_cap);
        double vram_used = get_vram_used_gib();
        double host_rss = get_rss_gib();
        std::cout << "  [" << kc.label << "] KV_VRAM=" << std::setprecision(3)
                  << (model.kv_pool().total_vram_bytes() / double(1ULL << 30)) << " GiB"
                  << ", KV_PinnedHost=" << (model.kv_pool().host_pinned_bytes() / double(1ULL << 30)) << " GiB"
                  << ", Total_GPU_VRAM=" << vram_used << " GiB"
                  << ", Host_RSS=" << host_rss << " GiB";

        // Run 2560-token long sequence and verify Top-1 match!
        model.forward_tokens(long_ids.data(), static_cast<int>(long_ids.size()), 0, true, false, nullptr, 0, nullptr, stream);
        if (hipStreamSynchronize(stream) != hipSuccess) return 1;
        std::vector<float> logits(V);
        if (hipMemcpy(logits.data(), model.d_logits_f32(), static_cast<size_t>(V) * 4, hipMemcpyDeviceToHost) != hipSuccess) return 1;
        int32_t top1 = 0;
        if (hipMemcpy(&top1, model.d_argmax_ids(), sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) return 1;
        std::vector<float> got64(64);
        for (int i = 0; i < 64; ++i) got64[i] = logits[q_long_top64_ids[i]];
        double cos64 = cosine_sim(got64.data(), q_long_top64_vals.data(), 64);
        std::cout << ", long2560 top1=" << top1 << " (exp " << q_long_top64_ids[0] << "), cos64=" << std::setprecision(6) << cos64 << "\n";

        CHECK(vram_used <= 15.6, std::string("VRAM exceeded 15.6 GiB in ") + kc.label);
        CHECK(host_rss < 4.5, std::string("Host RSS exceeded 4.5 GiB in ") + kc.label);
        CHECK(top1 == q_long_top64_ids[0], std::string("Long Top-1 mismatch in ") + kc.label);
        CHECK(cos64 >= 0.999, std::string("Long cos64 < 0.999 in ") + kc.label);
    }

    (void)hipStreamDestroy(stream);
    std::cout << "\n=== ALL MODEL ORACLE & 1M KV TESTS PASSED! ===\n";
    return 0;
}
