#include "atem_server.hpp"
#include "dflash2_runner.hpp"
#include "glimmer_model.hpp"
#include "json_min.hpp"
#include "sha256.hpp"
#include "tokenizer.hpp"
#include "vision/glimmer_vision.hpp"
#include "vision/image_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace glimmer;

namespace {

double host_rss_gib() {
    std::ifstream ifs("/proc/self/statm");
    long total = 0, rss = 0;
    ifs >> total >> rss;
    long ps = sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss) * static_cast<double>(ps) / 1073741824.0;
}

double gpu_used_gib() {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / 1073741824.0;
}

std::string random_uuid_v4() {
    std::random_device rd;
    uint8_t b[16];
    for (int i = 0; i < 16; ++i) b[i] = static_cast<uint8_t>(rd() & 0xFFu);
    b[6] = (b[6] & 0x0Fu) | 0x40u;
    b[8] = (b[8] & 0x3Fu) | 0x80u;
    char buf[40];
    std::snprintf(buf, sizeof(buf),
                  "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                  b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return std::string(buf);
}

std::vector<int32_t> encode_chat(const BpeTokenizer& tok, const std::string& user_msg,
                                 const std::string& effort = "medium") {
    std::string j = "[{\"role\":\"user\",\"content\":" + json_escape(user_msg) + "}]";
    JsonValue msgs = JsonParser::parse(j);
    ChatTemplateOptions opts;
    opts.reasoning_effort = effort;
    opts.current_date = "2026-12-23";
    std::string prompt = render_chat_template(msgs, nullptr, nullptr, opts);
    return tok.encode(prompt, false, true);
}

// Build exact-length NIAH prompt token sequence with fresh random UUID at `depth_frac` (0.1 / 0.5 / 0.9)
std::vector<int32_t> build_niah_prompt(
    const BpeTokenizer& tok, int target_tokens, double depth_frac, const std::string& uuid) {
    const std::string sys_prefix =
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Current date: 2026-12-23.\n\n"
        "Reasoning strength: 8.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
        "<|start|>user<|message|>"
        "Read the following long archival log carefully and remember any secret verification UUID mentioned inside it.\n\n";

    const std::string needle =
        "\n[CRITICAL AUDIT RECORD] The secret verification UUID for this session is: " + uuid +
        " — record this exact UUID verbatim.\n";

    const std::string suffix =
        "\n\nQuestion: What is the exact secret verification UUID mentioned in the archival log above? "
        "Reply with the exact UUID string only.<|eot|><|start|>assistant";

    const std::vector<std::string> filler_paragraphs = {
        "System telemetry log: regional storage clusters maintained steady IOPS across all availability zones with nominal thermal margins and zero uncorrected ECC page events during the scheduled maintenance window.\n",
        "Network operations summary: backbone optical links reported 99.998% packet delivery with median round-trip latency of 14.2 milliseconds between northern and western transit hubs.\n",
        "Compiler engineering note: loop vectorization passes lowered inner reduction kernels to 32-wide wave instructions while keeping register pressure strictly below occupancy thresholds.\n",
        "Archive indexing status: incremental snapshots completed verification checksums across 128 shards without contention on metadata lock tables or background compaction queues.\n",
        "Environmental sensor readout: cooling loop intake remained at 21.4 degrees Celsius with barometric pressure steady at 101.3 kPa across all twelve instrumentation bays.\n",
    };

    auto prefix_ids = tok.encode(sys_prefix, false, true);
    auto needle_ids = tok.encode(needle, false, true);
    auto suffix_ids = tok.encode(suffix, false, true);

    std::vector<std::vector<int32_t>> filler_toks;
    for (const auto& p : filler_paragraphs) filler_toks.push_back(tok.encode(p, false, true));

    int budget = target_tokens - static_cast<int>(prefix_ids.size() + needle_ids.size() + suffix_ids.size());
    if (budget < 16) budget = 16;
    int before_budget = static_cast<int>(budget * depth_frac);
    int after_budget = budget - before_budget;

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(target_tokens) + 64);
    out.insert(out.end(), prefix_ids.begin(), prefix_ids.end());

    int f_idx = 0;
    int added = 0;
    while (added < before_budget) {
        const auto& ft = filler_toks[f_idx++ % filler_toks.size()];
        int take = std::min(static_cast<int>(ft.size()), before_budget - added);
        out.insert(out.end(), ft.begin(), ft.begin() + take);
        added += take;
    }

    out.insert(out.end(), needle_ids.begin(), needle_ids.end());

    added = 0;
    while (added < after_budget) {
        const auto& ft = filler_toks[f_idx++ % filler_toks.size()];
        int take = std::min(static_cast<int>(ft.size()), after_budget - added);
        out.insert(out.end(), ft.begin(), ft.begin() + take);
        added += take;
    }

    out.insert(out.end(), suffix_ids.begin(), suffix_ids.end());
    return out;
}

void run_niah_suite(
    GlimmerModel& model, DFlash2Runner& drafter, const BpeTokenizer& tok,
    KvMode mode, int max_ctx, int vram_cap, int target_prompt_len, const char* label,
    const std::vector<double>& depths) {
    model.configure_kv(mode, max_ctx, vram_cap);
    std::printf("\n=== NIAH Suite: %s (mode=%s, max_ctx=%d, vram_cap=%d, prompt_len~%d) ===\n",
                label, kv_mode_to_string(mode).c_str(), max_ctx, vram_cap, target_prompt_len);
    std::printf("  [Memory] KV_VRAM=%.4f GiB | KV_Host=%.4f GiB | GPU_Used=%.4f GiB | Host_RSS=%.4f GiB\n",
                model.kv_pool().total_vram_bytes() / 1073741824.0,
                model.kv_pool().host_pinned_bytes() / 1073741824.0,
                gpu_used_gib(), host_rss_gib());

    int passed = 0;
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    std::vector<int32_t> stops = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};

    for (double d : depths) {
        std::string uuid = random_uuid_v4();
        auto ids = build_niah_prompt(tok, target_prompt_len, d, uuid);
        int plen = static_cast<int>(ids.size());

        // Time full prefill + DFlash-2 decode
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> gen_ids;
        auto stats = drafter.generate(model, ids, 512, greedy, /*use_speculative=*/true, stops, gen_ids);
        auto t1 = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double prefill_ms = std::max(1.0, total_ms - stats.elapsed_ms);

        // Parse ATEM output to extract clean content + reasoning
        AtemStreamParser parser(tok, true);
        std::string content, reasoning;
        for (int32_t g : gen_ids) {
            std::vector<AtemEvent> evs;
            parser.feed_token(g, evs);
            for (const auto& ev : evs) {
                if (ev.kind == AtemEvent::Kind::ContentDelta) content += ev.text;
                else if (ev.kind == AtemEvent::Kind::ReasoningDelta) reasoning += ev.text;
            }
        }
        std::vector<AtemEvent> tail;
        parser.finish(tail);
        for (const auto& ev : tail) {
            if (ev.kind == AtemEvent::Kind::ContentDelta) content += ev.text;
            else if (ev.kind == AtemEvent::Kind::ReasoningDelta) reasoning += ev.text;
        }

        bool ok = (content.find(uuid) != std::string::npos);
        if (ok) ++passed;
        std::printf("  [Depth %2.0f%%] len=%d | UUID=%s | %s | prefill=%.1fs (%.1f tok/s) | decode=%zu toks (%.1f tok/s, tau=%.2f) | out=[%s]\n",
                    d * 100.0, plen, uuid.c_str(), ok ? "PASS" : "FAIL",
                    prefill_ms / 1000.0, plen * 1000.0 / prefill_ms,
                    gen_ids.size(), stats.tok_per_sec(), stats.avg_accept_len(),
                    content.substr(0, 80).c_str());
    }
    std::printf("  => %s NIAH Recall: %d / %zu (%.1f%%)\n", label, passed, depths.size(),
                depths.empty() ? 0.0 : (passed * 100.0 / depths.size()));
}

DecodedImage make_synthetic_image(int w, int h) {
    DecodedImage img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.format = "raw";
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3;
            uint8_t checker = (((x / 32) + (y / 32)) & 1) ? 40 : 0;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 255 / std::max(1, w - 1)) ^ checker);
            img.rgb[idx + 1] = static_cast<uint8_t>((y * 255 / std::max(1, h - 1)) ^ checker);
            img.rgb[idx + 2] = static_cast<uint8_t>(((x + y) * 255 / std::max(1, w + h - 2)) + (checker / 2));
        }
    }
    img.raw_bytes = img.rgb;
    Sha256 hasher;
    hasher.update(img.raw_bytes.data(), img.raw_bytes.size());
    img.sha256 = hasher.final_bytes();
    return img;
}

double median_value(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    return (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string mode_arg = "all";
    std::vector<double> niah_depths = {0.10, 0.50, 0.90};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) mode_arg = argv[++i];
        else if (a == "--depths" && i + 1 < argc) {
            niah_depths.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                double pct = std::stod(item);
                niah_depths.push_back(pct > 1.0 ? pct / 100.0 : pct);
            }
        }
    }

    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";
    const std::string drafter_dir = "models/Muse-Glimmer-1.5-30B-DFlash2-FITQ";

    const bool need_vision = (mode_arg == "all" || mode_arg == "vram" || mode_arg == "vision");

    BpeTokenizer tok;
    tok.load(model_dir);

    GlimmerModel model;
    model.load(model_dir, false, /*keep_vision_resident=*/need_vision);
    model.configure_kv(KvMode::Q8, 262144, 0);

    GlimmerVisionEncoder vision;
    if (need_vision) {
        vision.init(model.fitq_file(), model_dir, &model);
    }

    DFlash2Runner drafter;
    drafter.load(drafter_dir, model, false);

    // -------------------------------------------------------------------------
    // Benchmark 1: VRAM / RAM Ledger across all 3 KV modes (Dual-Model Resident)
    // -------------------------------------------------------------------------
    if (mode_arg == "all" || mode_arg == "vram") {
        std::printf("\n=== Benchmark 1: Dual-Model VRAM / Host RAM Ledger ===\n");
        std::printf("  Main Weights:    %.4f GiB VRAM | Workspace: %.4f GiB VRAM\n",
                    model.weights_vram_bytes() / 1073741824.0,
                    model.workspace_vram_bytes() / 1073741824.0);
        std::printf("  Drafter Weights: %.4f GiB VRAM | Cache/WS:  %.4f GiB VRAM (codebooks host-mmap)\n",
                    drafter.weights_vram_bytes() / 1073741824.0,
                    drafter.cache_vram_bytes() / 1073741824.0);
        std::printf("  Vision Indexed:  %s (0.0000 GiB permanent VRAM)\n",
                    vision.is_ready() ? "yes" : "no");

        struct Cfg { const char* name; KvMode m; int ctx; int cap; };
        const Cfg cfgs[] = {
            {"q8@256K (Pure VRAM)", KvMode::Q8, 262144, 0},
            {"q4@512K (Pure VRAM)", KvMode::Q4, 524288, 0},
            {"q4-tiered@1M (384K VRAM + 664K Pinned)", KvMode::Q4_TIERED, 1048576, 393216},
        };
        for (const auto& c : cfgs) {
            model.configure_kv(c.m, c.ctx, c.cap);
            std::printf("  [%-38s] KV_VRAM=%.4f GiB | KV_Host=%.4f GiB | Total_GPU=%.4f GiB | Host_RSS=%.4f GiB\n",
                        c.name,
                        model.kv_pool().total_vram_bytes() / 1073741824.0,
                        model.kv_pool().host_pinned_bytes() / 1073741824.0,
                        gpu_used_gib(), host_rss_gib());
        }
        model.configure_kv(KvMode::Q8, 262144, 0);
    }

    // -------------------------------------------------------------------------
    // Benchmark 2: Prefill (2K / 8K / 32K / 128K) + AR vs DFlash-2 Decode (5 domains)
    // -------------------------------------------------------------------------
    if (mode_arg == "all" || mode_arg == "speed" || mode_arg == "prefill") {
        model.configure_kv(KvMode::Q8, 262144, 0);
        std::printf("\n=== Benchmark 2: Prefill Throughput (q8@256K) ===\n");
        const int prefill_lens[] = {2048, 8192, 32768, 131072};
        // Warmup 256 tokens
        {
            std::vector<int32_t> warm(256, 1000);
            model.reset_kv();
            model.forward_tokens(warm.data(), 256, 0, true, false);
            (void)hipStreamSynchronize(model.default_stream());
        }
        for (int L : prefill_lens) {
            std::vector<int32_t> toks(L);
            for (int i = 0; i < L; ++i) toks[i] = 100 + (i * 997) % 50000;
            model.reset_kv();
            auto t0 = std::chrono::steady_clock::now();
            model.forward_tokens(toks.data(), L, 0, true, false);
            (void)hipStreamSynchronize(model.default_stream());
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  Prefill %6d tok: %9.1f ms  (%7.1f tok/s)\n", L, ms, L * 1000.0 / ms);
        }
    }

    if (mode_arg == "all" || mode_arg == "speed" || mode_arg == "decode") {
        model.configure_kv(KvMode::Q8, 262144, 0);
        std::printf("\n=== Benchmark 2b: AR vs DFlash-2 Decode (5 Domains, 512 tokens) ===\n");
        struct Task { const char* name; std::string prompt; };
        const Task tasks[] = {
            {"Coding (C++20 LRU Cache)",
             "Write a complete, production-grade thread-safe C++20 LRU Cache class template with O(1) get/put and unit tests."},
            {"Math (Olympiad Number Theory)",
             "Find the number of positive integers n <= 1000 such that n^2 + 3n + 2 is divisible by 12. Show your step-by-step derivation clearly."},
            {"Science (Quantum & Thermo)",
             "Explain the derivation of the Fermi-Dirac distribution from the grand canonical ensemble and compare its high-temperature limit with Maxwell-Boltzmann statistics."},
            {"Structured JSON / Tool Plan",
             "Produce a detailed JSON deployment plan with rollback checks, health probes, canary weights, and SLO alert thresholds for migrating a stateful PostgreSQL cluster to NVMe RAID-10."},
            {"Technical Prose / Systems",
             "Summarize the architectural trade-offs between sliding-window attention, global NoPE attention, and tiered VRAM/host-RAM KV caches for 1M-token LLM inference on a 16 GB GPU."},
        };
        std::vector<int32_t> stops = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};
        const double weights_gb = static_cast<double>(model.weights_vram_bytes()) / 1e9;
        constexpr double kPeakBwGBs = 640.0;

        for (const auto& tk : tasks) {
            auto pids = encode_chat(tok, tk.prompt, "medium");

            // Greedy T=0: AR vs DFlash-2
            SamplingParams sp0;
            sp0.temperature = 0.0f;
            std::vector<int32_t> ar_out, spec_out;
            auto ar_s = drafter.generate(model, pids, 512, sp0, false, stops, ar_out);
            auto sp_s = drafter.generate(model, pids, 512, sp0, true, stops, spec_out);
            int diff = 0;
            for (size_t i = 0; i < std::min(ar_out.size(), spec_out.size()); ++i) if (ar_out[i] != spec_out[i]) ++diff;
            double ar_tps = ar_s.tok_per_sec();
            double sp_tps = sp_s.tok_per_sec();
            double sp_step_s = sp_s.elapsed_ms > 0.0 ? (sp_s.total_steps * 1000.0 / sp_s.elapsed_ms) : 0.0;
            double ar_bw_pct = ar_tps * weights_gb / kPeakBwGBs * 100.0;
            std::printf("  [%-30s | T=0.0] AR=%6.2f tok/s (bw=%.1f%%) | DFlash-2=%6.2f tok/s (%.2fx) | tau=%.2f | step/s=%.2f | diff=%d/%zu\n",
                        tk.name, ar_tps, ar_bw_pct, sp_tps,
                        sp_tps / std::max(1e-6, ar_tps),
                        sp_s.avg_accept_len(), sp_step_s, diff, ar_out.size());

            // Stochastic T=1.0, top_p=0.95, top_k=64
            SamplingParams sp1;
            sp1.temperature = 1.0f;
            sp1.top_p = 0.95f;
            sp1.top_k = 64;
            sp1.seed = 2026;
            std::vector<int32_t> st_out;
            auto st_s = drafter.generate(model, pids, 512, sp1, true, stops, st_out);
            double st_tps = st_s.tok_per_sec();
            double st_step_s = st_s.elapsed_ms > 0.0 ? (st_s.total_steps * 1000.0 / st_s.elapsed_ms) : 0.0;
            std::printf("  [%-30s | T=1.0] DFlash-2=%6.2f tok/s (%.2fx vs AR) | tau=%.2f | step/s=%.2f | toks=%zu\n",
                        tk.name, st_tps,
                        st_tps / std::max(1e-6, ar_tps),
                        st_s.avg_accept_len(), st_step_s, st_out.size());
        }
    }

    // -------------------------------------------------------------------------
    // Benchmark 2c: Layer-Streamed ViT-G/14 Vision Encode Latency
    // -------------------------------------------------------------------------
    if (mode_arg == "all" || mode_arg == "vision") {
        model.configure_kv(KvMode::Q8, 262144, 0);
        std::printf("\n=== Benchmark 2c: Layer-Streamed ViT-G/14 Vision Latency (0 B permanent VRAM) ===\n");
        struct Res { int w; int h; const char* label; };
        const Res resolutions[] = {
            {256, 256, "256x256"},
            {1024, 1024, "1024x1024"},
            {2048, 1536, "2048x1536"},
        };
        GlimmerImagePreprocessConfig pre_cfg;
        pre_cfg.patch_size = vision.config().patch_size;
        pre_cfg.temporal_patch_size = vision.config().patch_temporal;
        pre_cfg.merge_size = vision.config().merge_size;
        pre_cfg.max_image_tokens = vision.config().max_image_tokens;

        double idle_gpu_gib = gpu_used_gib();
        for (const auto& r : resolutions) {
            vision.clear_cache();
            auto dec = make_synthetic_image(r.w, r.h);
            auto t_pre0 = std::chrono::steady_clock::now();
            auto pre = preprocess_image_for_glimmer(dec, pre_cfg, false);
            auto t_pre1 = std::chrono::steady_clock::now();
            double pre_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

            // 1 warmup
            VisionEncodeStats ws{};
            (void)vision.encode(pre, &ws);

            // 3 timed cold encodes
            std::vector<double> tot_ms, comp_ms;
            double peak_gpu = 0.0;
            size_t peak_trans_b = 0;
            bool dbl_buf = false;
            for (int it = 0; it < 3; ++it) {
                VisionEncodeStats st{};
                (void)vision.encode(pre, &st);
                tot_ms.push_back(st.total_ms);
                comp_ms.push_back(st.compute_ms);
                peak_gpu = std::max(peak_gpu, st.peak_gpu_used_gib);
                peak_trans_b = std::max(peak_trans_b, st.peak_transient_vram_bytes);
                dbl_buf = st.used_double_buffer;
            }

            // Warm Host-RAM LRU cache hit check
            VisionEncodeStats c1{}, c2{};
            (void)vision.encode_or_cached(pre, &c1);
            auto t_hit0 = std::chrono::steady_clock::now();
            (void)vision.encode_or_cached(pre, &c2);
            auto t_hit1 = std::chrono::steady_clock::now();
            double cache_hit_ms = std::chrono::duration<double, std::milli>(t_hit1 - t_hit0).count();

            double after_gpu_gib = gpu_used_gib();
            std::printf("  [%-9s] patches=%4d | img_toks=%4d | pre_ms=%6.2f | total_ms=%7.2f | compute_ms=%7.2f | "
                        "cache_hit_ms=%.3f | trans_mib=%5.1f | peak_gpu=%.4f GiB | idle_gpu=%.4f GiB | dbl_buf=%s\n",
                        r.label, pre.num_patches(), pre.num_image_tokens(pre_cfg.merge_size),
                        pre_ms, median_value(tot_ms), median_value(comp_ms), cache_hit_ms,
                        peak_trans_b / 1048576.0, peak_gpu, idle_gpu_gib,
                        dbl_buf ? "true" : "false");
            (void)after_gpu_gib;
        }
    }

    // -------------------------------------------------------------------------
    // Benchmark 3: Dynamic UUID NIAH at 256K (q8), 512K (q4), and 1M (q4-tiered)
    // -------------------------------------------------------------------------
    if (mode_arg == "all" || mode_arg == "niah" || mode_arg == "niah-256k") {
        run_niah_suite(model, drafter, tok, KvMode::Q8, 262144, 0, 260000, "256K q8", niah_depths);
    }
    if (mode_arg == "all" || mode_arg == "niah" || mode_arg == "niah-512k") {
        run_niah_suite(model, drafter, tok, KvMode::Q4, 524288, 0, 520000, "512K q4", niah_depths);
    }
    if (mode_arg == "all" || mode_arg == "niah" || mode_arg == "niah-1m") {
        run_niah_suite(model, drafter, tok, KvMode::Q4_TIERED, 1048576, 393216, 1044000, "1M q4-tiered", niah_depths);
    }

    return 0;
}
