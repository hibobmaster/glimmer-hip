#include "dflash2_runner.hpp"
#include "glimmer_model.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <vector>

using namespace glimmer;

namespace {

double host_rss_gib() {
    std::ifstream ifs("/proc/self/statm");
    long total = 0, rss = 0;
    ifs >> total >> rss;
    long page_size = sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss) * static_cast<double>(page_size) / (1024.0 * 1024.0 * 1024.0);
}

double gpu_used_gib() {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

uint16_t f32_to_bf16_h(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

std::string resolve_oracle_file(const std::string& filename) {
    const std::string candidates[2] = {
        "golden_oracle/" + filename,
        "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB/golden_oracle/" + filename,
    };
    for (const auto& p : candidates) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    return {};
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";
    const std::string drafter_dir = "models/Muse-Glimmer-1.5-30B-DFlash2-FITQ";

    std::printf("=== DFlash-2 Parity Test: test_dflash2_parity ===\n");

    // 1. Load both models simultaneously (q8@256K default) and check VRAM/RAM!
    GlimmerModel model;
    model.load(model_dir, /*verify_payload=*/false);
    model.configure_kv(KvMode::Q8, 262144, /*vram_cap=*/0);

    DFlash2Runner drafter;
    drafter.load(drafter_dir, model, /*verify_payload=*/false);

    double vram_q8 = gpu_used_gib();
    double rss_q8 = host_rss_gib();
    std::printf("[Dual-Model q8@256K] Main W=%.4f GiB | Draft W=%.4f GiB + Cache=%.4f GiB | KV=%.4f GiB | GPU Used=%.4f GiB | RSS=%.4f GiB\n",
                model.weights_vram_bytes() / 1073741824.0,
                drafter.weights_vram_bytes() / 1073741824.0,
                drafter.cache_vram_bytes() / 1073741824.0,
                model.kv_pool().total_vram_bytes() / 1073741824.0,
                vram_q8, rss_q8);

    // 2. Verify dflash2_t4.* golden oracle tensors (when oracle bundle is present)
    const std::string q_oracle_path = resolve_oracle_file("quantized_fitq_tensors.safetensors");
    const std::string bf16_oracle_path = resolve_oracle_file("reference_tensors.safetensors");
    if (q_oracle_path.empty()) {
        std::printf("[SKIP] quantized_fitq_tensors.safetensors not found "
                    "(optional: uv run scripts/download_models.py --out-dir models --oracle)\n");
    } else {
        SafetensorsFile qst(q_oracle_path);
        auto taps_f32 = qst.read_vec<float>("a8.short.tap_states"); // [5, 64, 6656]
        const int M = 64;
        std::vector<uint16_t> taps_bf16(taps_f32.size());
        for (size_t i = 0; i < taps_f32.size(); ++i) taps_bf16[i] = f32_to_bf16_h(taps_f32[i]);

        uint16_t* d_taps = nullptr;
        if (hipMalloc(&d_taps, taps_bf16.size() * 2) != hipSuccess) return 1;
        (void)hipMemcpy(d_taps, taps_bf16.data(), taps_bf16.size() * 2, hipMemcpyHostToDevice);

        std::vector<float> fc_out, hn_out, sel_last;
        drafter.run_fc_and_selector_proj_test(d_taps, M, fc_out, hn_out, sel_last);
        (void)hipFree(d_taps);

        auto ref_fc = qst.read_vec<float>("dflash2_t4.short.fc_out_before_norm");
        auto ref_hn = qst.read_vec<float>("dflash2_t4.short.fc_hidden_norm_out");
        auto ref_sel = qst.read_vec<float>("dflash2_t4.short.selector_hidden_proj_last");

        double c_fc = cosine_sim(fc_out.data(), ref_fc.data(), ref_fc.size());
        double c_hn = cosine_sim(hn_out.data(), ref_hn.data(), ref_hn.size());
        double c_sel = cosine_sim(sel_last.data(), ref_sel.data(), ref_sel.size());
        std::printf("[Oracle dflash2_t4] cos(fc)=%.6f  cos(hidden_norm)=%.6f  cos(selector_proj_last)=%.6f\n",
                    c_fc, c_hn, c_sel);
        if (c_fc < 0.999 || c_hn < 0.999 || c_sel < 0.999) {
            std::fprintf(stderr, "FAIL: dflash2_t4 oracle alignment too low!\n");
            return 1;
        }
    }

    // 3. 512-token Greedy (T=0) AR vs DFlash-2 100% Token-Exact Parity & >= 2.0x Speedup!
    std::vector<int32_t> prompt_ids;
    if (!bf16_oracle_path.empty()) {
        SafetensorsFile ist(bf16_oracle_path);
        auto short_ids_i64 = ist.read_vec<int64_t>("short.input_ids");
        prompt_ids.assign(short_ids_i64.begin(), short_ids_i64.end());
    } else {
        std::printf("[INFO] reference_tensors.safetensors not found; using built-in deterministic math prompt.\n");
        BpeTokenizer tok;
        tok.load(model_dir);
        prompt_ids = tok.encode(
            "<|begin_of_text|><|start|>user<|message|>"
            "Prove step by step that the sum of the first n odd positive integers equals n^2, "
            "and verify the identity for n = 1 through n = 10.<|eot|><|start|>assistant",
            false, true);
    }
    std::vector<int32_t> no_stops; // force full 512 tokens

    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;

    // Warmup both paths (also captures hipGraphs!)
    std::vector<int32_t> warm_ar, warm_sp;
    (void)drafter.generate(model, prompt_ids, 32, greedy_sp, false, no_stops, warm_ar);
    (void)drafter.generate(model, prompt_ids, 32, greedy_sp, true, no_stops, warm_sp);

    // Timed 512-token pure AR
    std::vector<int32_t> ar_ids;
    auto ar_stats = drafter.generate(model, prompt_ids, 512, greedy_sp, /*use_speculative=*/false, no_stops, ar_ids);

    // Timed 512-token DFlash-2 Speculative
    std::vector<int32_t> spec_ids;
    auto spec_stats = drafter.generate(model, prompt_ids, 512, greedy_sp, /*use_speculative=*/true, no_stops, spec_ids);

    int mismatches = 0;
    int first_mismatch = -1;
    int n_cmp = static_cast<int>(std::min(ar_ids.size(), spec_ids.size()));
    for (int i = 0; i < n_cmp; ++i) {
        if (ar_ids[i] != spec_ids[i]) {
            if (first_mismatch < 0) first_mismatch = i;
            ++mismatches;
        }
    }
    if (ar_ids.size() != spec_ids.size()) mismatches += std::abs(static_cast<int>(ar_ids.size()) - static_cast<int>(spec_ids.size()));

    double speedup = (ar_stats.tok_per_sec() > 0.0) ? (spec_stats.tok_per_sec() / ar_stats.tok_per_sec()) : 0.0;

    std::printf("[512-tok Greedy T=0] AR: %.2f tok/s (%.1f ms, %zu toks)\n",
                ar_stats.tok_per_sec(), ar_stats.elapsed_ms, ar_ids.size());
    std::printf("[512-tok Greedy T=0] DFlash-2: %.2f tok/s (%.1f ms, %zu toks) | steps=%d | avg_accept_len=%.2f | speedup=%.2fx\n",
                spec_stats.tok_per_sec(), spec_stats.elapsed_ms, spec_ids.size(),
                spec_stats.total_steps, spec_stats.avg_accept_len(), speedup);
    std::printf("[Parity] mismatches=%d / %d (first_mismatch=%d)\n", mismatches, n_cmp, first_mismatch);

    if (mismatches != 0) {
        std::fprintf(stderr, "FAIL: Greedy AR vs DFlash-2 mismatch at token %d: ar=%d vs spec=%d\n",
                     first_mismatch,
                     (first_mismatch >= 0 && first_mismatch < static_cast<int>(ar_ids.size())) ? ar_ids[first_mismatch] : -1,
                     (first_mismatch >= 0 && first_mismatch < static_cast<int>(spec_ids.size())) ? spec_ids[first_mismatch] : -1);
        return 1;
    }

    // 4. Stochastic Rejection Sampling test (T=1.0, top_p=0.95, top_k=64)
    SamplingParams stoch_sp;
    stoch_sp.temperature = 1.0f;
    stoch_sp.top_p = 0.95f;
    stoch_sp.top_k = 64;
    stoch_sp.seed = 2026;
    std::vector<int32_t> stoch_ids;
    auto stoch_stats = drafter.generate(model, prompt_ids, 256, stoch_sp, /*use_speculative=*/true, no_stops, stoch_ids);
    std::printf("[256-tok Stoch T=1.0] DFlash-2: %.2f tok/s | steps=%d | avg_accept_len=%.2f | toks=%zu\n",
                stoch_stats.tok_per_sec(), stoch_stats.total_steps, stoch_stats.avg_accept_len(), stoch_ids.size());

    // 5. Dual-model VRAM check across q4@512K and q4-tiered@1M!
    model.configure_kv(KvMode::Q4, 524288, 0);
    double vram_q4 = gpu_used_gib();
    double rss_q4 = host_rss_gib();
    std::printf("[Dual-Model q4@512K] KV=%.4f GiB | GPU Used=%.4f GiB | RSS=%.4f GiB\n",
                model.kv_pool().total_vram_bytes() / 1073741824.0, vram_q4, rss_q4);

    model.configure_kv(KvMode::Q4_TIERED, 1048576, 393216); // 384K VRAM + 664K Host Pinned
    double vram_1m = gpu_used_gib();
    double rss_1m = host_rss_gib();
    std::printf("[Dual-Model q4-tiered@1M] KV_VRAM=%.4f GiB | KV_Host=%.4f GiB | GPU Used=%.4f GiB | RSS=%.4f GiB\n",
                model.kv_pool().total_vram_bytes() / 1073741824.0,
                model.kv_pool().host_pinned_bytes() / 1073741824.0,
                vram_1m, rss_1m);

    if (speedup < 2.0) {
        std::fprintf(stderr, "FAIL: DFlash-2 speedup %.2fx < 2.0x gate!\n", speedup);
        return 1;
    }
    if (vram_q8 > 15.6 || vram_q4 > 15.6 || vram_1m > 15.6) {
        std::fprintf(stderr, "FAIL: Dual-model VRAM exceeded 15.6 GiB! (q8=%.3f, q4=%.3f, 1m=%.3f)\n",
                     vram_q8, vram_q4, vram_1m);
        return 1;
    }
    if (rss_1m >= 4.5) {
        std::fprintf(stderr, "FAIL: Host RSS exceeded 4.5 GiB! (1m=%.3f)\n", rss_1m);
        return 1;
    }

    std::printf("ALL DFLASH-2 PARITY CHECKS PASSED!\n");
    return 0;
}
