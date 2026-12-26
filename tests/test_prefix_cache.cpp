#include "atem_server.hpp"
#include "dflash2_runner.hpp"
#include "glimmer_model.hpp"
#include "json_min.hpp"
#include "prefix_cache.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/socket.h>
#include <thread>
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

std::vector<float> read_last_logits(GlimmerModel& model) {
    int V = model.config().vocab_size;
    std::vector<float> out(static_cast<size_t>(V));
    if (hipMemcpy(out.data(), model.d_logits_f32(), static_cast<size_t>(V) * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        throw std::runtime_error("hipMemcpy(logits) failed");
    }
    return out;
}

struct LogitDiff {
    float max_abs = 0.0f;
    double mean_abs = 0.0;
    int argmax_a = 0;
    int argmax_b = 0;
    int exact_mismatches = 0;
};

LogitDiff compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    LogitDiff d;
    size_t n = std::min(a.size(), b.size());
    float best_a = -1e38f, best_b = -1e38f;
    double sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > d.max_abs) d.max_abs = diff;
        if (a[i] != b[i]) ++d.exact_mismatches;
        sum_abs += diff;
        if (a[i] > best_a) { best_a = a[i]; d.argmax_a = static_cast<int>(i); }
        if (b[i] > best_b) { best_b = b[i]; d.argmax_b = static_cast<int>(i); }
    }
    d.mean_abs = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    return d;
}

int count_token_mismatches(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int& first_diff) {
    first_diff = -1;
    int n = static_cast<int>(std::min(a.size(), b.size()));
    int mm = 0;
    for (int i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (first_diff < 0) first_diff = i;
            ++mm;
        }
    }
    if (a.size() != b.size()) {
        if (first_diff < 0) first_diff = n;
        mm += std::abs(static_cast<int>(a.size()) - static_cast<int>(b.size()));
    }
    return mm;
}

// Build a >2400-token Turn 1 prompt so SWA ring wraps past kLocalRingSize=2176!
std::string build_long_user_doc(int repeats) {
    std::string doc =
        "Review the following RDNA 4 systems engineering specification carefully:\n\n";
    for (int i = 0; i < repeats; ++i) {
        doc += "[Section " + std::to_string(i + 1) + "] ";
        doc += "The Radeon RX 9070 XT (gfx1201) provides 64 compute units organized as 32 WGPs with "
               "640 GB/s GDDR6 bandwidth, Wave32 execution, 16x16x16 INT8/BF16 WMMA units, and a "
               "2048-token sliding window attention ring across 39 local layers paired with 13 global "
               "NoPE layers. Constraint alpha-" + std::to_string(i + 1) +
               " specifies strict zero-extra-VRAM caching and deterministic greedy decoding.\n";
    }
    doc += "\nTask: List the three most important architectural constraints from the specification above.";
    return doc;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";
    const std::string drafter_dir = "models/Muse-Glimmer-1.5-30B-DFlash2-FITQ";

    std::printf("=== Prefix Cache Test: test_prefix_cache ===\n");

    // 0. Non-blocking TCP/socket disconnect probe unit check
    {
        int sv[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
            std::perror("socketpair");
            return 1;
        }
        bool open_disc = is_client_disconnected(sv[0]);
        ::close(sv[1]);
        bool closed_disc = is_client_disconnected(sv[0]);
        ::close(sv[0]);
        std::printf("[Socket Probe] open_disconnected=%d closed_disconnected=%d\n",
                    open_disc ? 1 : 0, closed_disc ? 1 : 0);
        if (open_disc || !closed_disc) {
            std::fprintf(stderr, "FAIL: is_client_disconnected() socket probe failed!\n");
            return 1;
        }
    }

    // 1. Load Tokenizer, Main Model (q8@256K), and DFlash-2 Drafter
    BpeTokenizer tok;
    tok.load(model_dir);

    GlimmerModel model;
    model.load(model_dir, /*verify_payload=*/false);
    model.configure_kv(KvMode::Q8, 262144, /*vram_cap=*/0);

    DFlash2Runner drafter;
    drafter.load(drafter_dir, model, /*verify_payload=*/false);

    const double vram_before_cache = gpu_used_gib();
    std::printf("[Baseline Dual-Model q8@256K] GPU_used=%.4f GiB Host_RSS=%.4f GiB\n",
                vram_before_cache, host_rss_gib());
    if (vram_before_cache > 15.60) {
        std::fprintf(stderr, "FAIL: baseline dual-model VRAM %.4f GiB > 15.60 GiB!\n", vram_before_cache);
        return 1;
    }

    // Verify PrefixCache lazy allocation (0 bytes before first snapshot!)
    PrefixCache cache(/*max_slots=*/4, /*enabled=*/true);
    {
        auto st0 = cache.stats();
        if (st0.allocated_slots != 0 || st0.host_bytes_allocated != 0) {
            std::fprintf(stderr, "FAIL: PrefixCache is not lazily allocated!\n");
            return 1;
        }
    }

    ChatTemplateOptions topts;
    topts.reasoning_effort = "low";
    topts.current_date = "2026-12-24";

    // Build Turn 1 prompt (> 2400 tokens -> forces SWA ring wraparound past 2176!)
    const std::string doc1 = build_long_user_doc(42);
    std::string turn1_msgs_json = "[{\"role\":\"user\",\"content\":" + json_escape(doc1) + "}]";
    JsonValue turn1_msgs = JsonParser::parse(turn1_msgs_json);
    std::string turn1_prompt_str = render_chat_template(turn1_msgs, nullptr, nullptr, topts);
    std::vector<int32_t> p1_ids = tok.encode(turn1_prompt_str, /*add_bos=*/false, /*parse_special=*/true);
    std::printf("[Turn 1 Prompt] tokens=%zu (> kLocalRingSize=%d)\n", p1_ids.size(), HybridKvPool::kLocalRingSize);
    if (static_cast<int>(p1_ids.size()) <= HybridKvPool::kLocalRingSize + 128) {
        std::fprintf(stderr, "FAIL: Turn 1 prompt too short (%zu) to exercise SWA wraparound!\n", p1_ids.size());
        return 1;
    }

    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;
    std::vector<int32_t> no_stops;

    // 2. Run Turn 1 (220 tokens generated -> > 128 SWA ring slack, guaranteeing live SWA ring overwrite!)
    std::vector<int32_t> t1_gen;
    auto t1_stats = drafter.generate(
        model, p1_ids, /*max_new_tokens=*/220, greedy_sp, /*use_speculative=*/true,
        no_stops, t1_gen, nullptr, nullptr, &cache, nullptr);

    auto cst1 = cache.stats();
    const double vram_after_snap = gpu_used_gib();
    std::printf("[Turn 1 Cold] tier=%s cached=%d prefill=%.1f ms gen=%zu | slots=%d/%d host=%.1f MiB | GPU_used=%.4f GiB (delta=%+.4f GiB)\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(t1_stats.cache_tier)),
                t1_stats.cached_tokens, t1_stats.prefill_ms, t1_gen.size(),
                cst1.active_slots, cst1.allocated_slots,
                cst1.host_bytes_allocated / (1024.0 * 1024.0),
                vram_after_snap, vram_after_snap - vram_before_cache);

    if (t1_stats.cache_tier != static_cast<int>(PrefixCacheTier::None) || t1_stats.cached_tokens != 0) {
        std::fprintf(stderr, "FAIL: Turn 1 should be cold miss!\n");
        return 1;
    }
    if (cst1.active_slots != 2 || cst1.host_bytes_allocated != 2 * PrefixCache::kTotalSlotBytes) {
        std::fprintf(stderr, "FAIL: Expected 2 dual-anchor slots (236.0 MiB), got active=%d host=%zu bytes!\n",
                     cst1.active_slots, cst1.host_bytes_allocated);
        return 1;
    }
    if (vram_after_snap > 15.60 || (vram_after_snap - vram_before_cache) > 0.02) {
        std::fprintf(stderr, "FAIL: Zero-extra-VRAM invariant violated (before=%.4f after=%.4f GiB)!\n",
                     vram_before_cache, vram_after_snap);
        return 1;
    }

    // Capture the exact committed Turn 1 token sequence in VRAM
    const std::vector<int32_t> t1_committed = cache.active_tokens();
    std::printf("[Turn 1 Committed] len=%zu dirty_main_end=%d\n", t1_committed.size(), cache.active_dirty_main_end());

    // ------------------------------------------------------------------------
    // 3. Test A — Thinking-Preserved Turn 2 Continuation (Tier-0: 0 ms restore!)
    // ------------------------------------------------------------------------
    std::string turn2_followup =
        "<|eot|><|start|>user<|message|>Now summarize the key constraints in one short numbered list.<|eot|><|start|>assistant";
    std::vector<int32_t> followup_ids = tok.encode(turn2_followup, /*add_bos=*/false, /*parse_special=*/true);

    std::vector<int32_t> p2_preserved = t1_committed;
    p2_preserved.insert(p2_preserved.end(), followup_ids.begin(), followup_ids.end());

    // 3a. Cached Tier-0 next-token logits (1-token run) + 128-token greedy continuation
    // First run full 128-token continuation directly from Turn 1's live VRAM state!
    std::vector<int32_t> t2_pres_cached_gen;
    auto t2_pres_stats = drafter.generate(
        model, p2_preserved, /*max_new_tokens=*/128, greedy_sp, /*use_speculative=*/true,
        no_stops, t2_pres_cached_gen, nullptr, nullptr, &cache, nullptr);

    std::printf("[Turn 2 Preserved (Tier-0)] tier=%s cached=%d/%zu restore=%.3f ms prefill=%.1f ms gen=%zu\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(t2_pres_stats.cache_tier)),
                t2_pres_stats.cached_tokens, p2_preserved.size(),
                t2_pres_stats.cache_restore_ms, t2_pres_stats.prefill_ms, t2_pres_cached_gen.size());

    if (t2_pres_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier0) ||
        t2_pres_stats.cached_tokens != static_cast<int>(t1_committed.size()) ||
        t2_pres_stats.cache_restore_ms != 0.0) {
        std::fprintf(stderr, "FAIL: Thinking-preserved Turn 2 did not hit Tier-0 cleanly!\n");
        return 1;
    }

    // Also verify next-token logits for Tier-0 via exact Turn 1 -> Turn 2 1-token check
    // (First run Cold full prefill of p2_preserved for both next-token logits & 128-token greedy!)
    std::vector<int32_t> t2_pres_cold_1;
    (void)drafter.generate(model, p2_preserved, 1, greedy_sp, true, no_stops, t2_pres_cold_1,
                           nullptr, nullptr, nullptr, nullptr);
    auto logits_pres_cold = read_last_logits(model);

    std::vector<int32_t> t2_pres_cold_gen;
    (void)drafter.generate(model, p2_preserved, 128, greedy_sp, true, no_stops, t2_pres_cold_gen,
                           nullptr, nullptr, nullptr, nullptr);

    // Re-establish Turn 1 state into cache, then run 1-token Tier-0 to grab exact next-token logits!
    cache.clear();
    std::vector<int32_t> t1_gen_re;
    (void)drafter.generate(model, p1_ids, 220, greedy_sp, true, no_stops, t1_gen_re,
                           nullptr, nullptr, &cache, nullptr);
    std::vector<int32_t> t2_pres_cached_1;
    auto t2_pres_1_stats = drafter.generate(model, p2_preserved, 1, greedy_sp, true, no_stops, t2_pres_cached_1,
                                            nullptr, nullptr, &cache, nullptr);
    auto logits_pres_cached = read_last_logits(model);

    auto ld_pres = compare_logits(logits_pres_cold, logits_pres_cached);
    int first_diff_pres = -1;
    int mm_pres = count_token_mismatches(t2_pres_cold_gen, t2_pres_cached_gen, first_diff_pres);
    std::printf("[Parity Tier-0 Preserved] logit_max_abs=%.6e exact_diff=%d argmax=%d/%d | 128-tok mismatches=%d (first=%d)\n",
                ld_pres.max_abs, ld_pres.exact_mismatches, ld_pres.argmax_a, ld_pres.argmax_b,
                mm_pres, first_diff_pres);

    int failures = 0;
    if (t2_pres_1_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier0) ||
        ld_pres.argmax_a != ld_pres.argmax_b || ld_pres.exact_mismatches != 0 || mm_pres != 0) {
        std::fprintf(stderr, "FAIL: Tier-0 thinking-preserved bit-exact parity failed!\n");
        ++failures;
    }

    // ------------------------------------------------------------------------
    // 4. Test B — Thinking-Stripped Turn 2 Continuation (Tier-1: ~4 ms PCIe 5.0 restore!)
    //    Re-run Turn 1 (220 tokens -> overwrites live SWA ring), then submit Turn 2 WITHOUT reasoning_content!
    // ------------------------------------------------------------------------
    cache.clear();
    (void)drafter.generate(model, p1_ids, 220, greedy_sp, true, no_stops, t1_gen_re,
                           nullptr, nullptr, &cache, nullptr);

    // Build realistic thinking-stripped Turn 2 via render_chat_template (NO reasoning_content in assistant msg!)
    std::string turn2_stripped_msgs_json =
        "[{\"role\":\"user\",\"content\":" + json_escape(doc1) + "},"
        "{\"role\":\"assistant\",\"content\":\"The three constraints are: 64 CUs on gfx1201, 2048-token SWA across 39 local layers, and zero-extra-VRAM deterministic caching.\"},"
        "{\"role\":\"user\",\"content\":\"Which layers are global NoPE layers and how many are there?\"}]";
    JsonValue turn2_stripped_msgs = JsonParser::parse(turn2_stripped_msgs_json);
    std::string turn2_stripped_str = render_chat_template(turn2_stripped_msgs, nullptr, nullptr, topts);
    std::vector<int32_t> p2_stripped = tok.encode(turn2_stripped_str, /*add_bos=*/false, /*parse_special=*/true);

    // Verify exact token prefix boundary: p1_ids must be an exact prefix of p2_stripped!
    size_t lcp_p1_p2s = 0;
    while (lcp_p1_p2s < std::min(p1_ids.size(), p2_stripped.size()) &&
           p1_ids[lcp_p1_p2s] == p2_stripped[lcp_p1_p2s]) {
        ++lcp_p1_p2s;
    }
    std::printf("[Turn 2 Stripped Prefix Check] LCP(p1, p2_stripped)=%zu / p1=%zu (p2_stripped=%zu)\n",
                lcp_p1_p2s, p1_ids.size(), p2_stripped.size());
    if (lcp_p1_p2s != p1_ids.size()) {
        std::fprintf(stderr, "FAIL: render_chat_template thinking-stripped prompt diverged before end of p1!\n");
        return 1;
    }

    // 4a. Cached Tier-1 1-token logits check
    std::vector<int32_t> t2_strip_cached_1;
    auto t2_strip_1_stats = drafter.generate(
        model, p2_stripped, 1, greedy_sp, true, no_stops, t2_strip_cached_1,
        nullptr, nullptr, &cache, nullptr);
    auto logits_strip_cached = read_last_logits(model);

    // Re-run Turn 1 -> Cached Tier-1 full 128-token greedy continuation!
    cache.clear();
    (void)drafter.generate(model, p1_ids, 220, greedy_sp, true, no_stops, t1_gen_re,
                           nullptr, nullptr, &cache, nullptr);
    std::vector<int32_t> t2_strip_cached_gen;
    auto t2_strip_stats = drafter.generate(
        model, p2_stripped, 128, greedy_sp, true, no_stops, t2_strip_cached_gen,
        nullptr, nullptr, &cache, nullptr);

    std::printf("[Turn 2 Stripped (Tier-1)] tier=%s cached=%d/%zu restore=%.3f ms prefill=%.1f ms gen=%zu\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(t2_strip_stats.cache_tier)),
                t2_strip_stats.cached_tokens, p2_stripped.size(),
                t2_strip_stats.cache_restore_ms, t2_strip_stats.prefill_ms, t2_strip_cached_gen.size());

    if (t2_strip_1_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier1) ||
        t2_strip_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier1) ||
        t2_strip_stats.cached_tokens != static_cast<int>(p1_ids.size())) {
        std::fprintf(stderr, "FAIL: Thinking-stripped Turn 2 did not hit Tier-1 prompt_end snapshot!\n");
        return 1;
    }

    // 4b. Test Turn 3 (thinking-stripped again!) hits Tier-1 on Turn 2's prompt_end snapshot!
    // Generate 160+ tokens in Turn 2 so live SWA ring wraps past Turn 2's prompt_end, or check Turn 3 directly:
    // Turn 2 generated 128 tokens + 15 verify slack = 143 > 128 slack -> live SWA ring wrapped!
    std::string turn3_stripped_msgs_json =
        "[{\"role\":\"user\",\"content\":" + json_escape(doc1) + "},"
        "{\"role\":\"assistant\",\"content\":\"The three constraints are: 64 CUs on gfx1201, 2048-token SWA across 39 local layers, and zero-extra-VRAM deterministic caching.\"},"
        "{\"role\":\"user\",\"content\":\"Which layers are global NoPE layers and how many are there?\"},"
        "{\"role\":\"assistant\",\"content\":\"There are 13 global NoPE layers at every fourth layer.\"},"
        "{\"role\":\"user\",\"content\":\"Confirm the GDDR6 bandwidth.\"}]";
    JsonValue turn3_stripped_msgs = JsonParser::parse(turn3_stripped_msgs_json);
    std::vector<int32_t> p3_stripped = tok.encode(
        render_chat_template(turn3_stripped_msgs, nullptr, nullptr, topts), false, true);
    std::vector<int32_t> t3_strip_gen;
    auto t3_strip_stats = drafter.generate(
        model, p3_stripped, 32, greedy_sp, true, no_stops, t3_strip_gen,
        nullptr, nullptr, &cache, nullptr);
    std::printf("[Turn 3 Stripped Chain] tier=%s cached=%d/%zu restore=%.3f ms prefill=%.1f ms\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(t3_strip_stats.cache_tier)),
                t3_strip_stats.cached_tokens, p3_stripped.size(),
                t3_strip_stats.cache_restore_ms, t3_strip_stats.prefill_ms);
    if (t3_strip_stats.cached_tokens != static_cast<int>(p2_stripped.size())) {
        std::fprintf(stderr, "FAIL: Turn 3 stripped chain did not reuse all %zu tokens of Turn 2 prompt!\n",
                     p2_stripped.size());
        return 1;
    }

    // 4c. Compare Tier-1 Thinking-Stripped Turn 2 against Cold full prefill!
    std::vector<int32_t> t2_strip_cold_1;
    (void)drafter.generate(model, p2_stripped, 1, greedy_sp, true, no_stops, t2_strip_cold_1,
                           nullptr, nullptr, nullptr, nullptr);
    auto logits_strip_cold = read_last_logits(model);

    std::vector<int32_t> t2_strip_cold_gen;
    (void)drafter.generate(model, p2_stripped, 128, greedy_sp, true, no_stops, t2_strip_cold_gen,
                           nullptr, nullptr, nullptr, nullptr);

    auto ld_strip = compare_logits(logits_strip_cold, logits_strip_cached);
    int first_diff_strip = -1;
    int mm_strip = count_token_mismatches(t2_strip_cold_gen, t2_strip_cached_gen, first_diff_strip);
    std::printf("[Parity Tier-1 Stripped] logit_max_abs=%.6e exact_diff=%d argmax=%d/%d | 128-tok mismatches=%d (first=%d)\n",
                ld_strip.max_abs, ld_strip.exact_mismatches, ld_strip.argmax_a, ld_strip.argmax_b,
                mm_strip, first_diff_strip);

    if (ld_strip.argmax_a != ld_strip.argmax_b || ld_strip.exact_mismatches != 0 || mm_strip != 0) {
        std::fprintf(stderr, "FAIL: Tier-1 thinking-stripped bit-exact parity failed!\n");
        ++failures;
    }

    // ------------------------------------------------------------------------
    // 5. Test C — Exact Prompt Repeat (L = S - 1), Stale-Global-KV Safety, and LRU Eviction
    // ------------------------------------------------------------------------
    cache.clear();
    (void)drafter.generate(model, p1_ids, 220, greedy_sp, true, no_stops, t1_gen_re,
                           nullptr, nullptr, &cache, nullptr);
    // Exact repeat of p1_ids after 220 generated tokens -> must hit Tier-1 for p1_ids.size() - 1 tokens!
    std::vector<int32_t> p1_repeat_1;
    auto rep_stats = drafter.generate(model, p1_ids, 1, greedy_sp, true, no_stops, p1_repeat_1,
                                      nullptr, nullptr, &cache, nullptr);
    auto logits_p1_rep = read_last_logits(model);

    std::vector<int32_t> p1_cold_1;
    (void)drafter.generate(model, p1_ids, 1, greedy_sp, true, no_stops, p1_cold_1,
                           nullptr, nullptr, nullptr, nullptr);
    auto logits_p1_cold = read_last_logits(model);
    auto ld_rep = compare_logits(logits_p1_cold, logits_p1_rep);
    std::printf("[Exact Repeat (L=S-1)] tier=%s cached=%d/%zu restore=%.3f ms | logit_max_abs=%.6e argmax=%d/%d\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(rep_stats.cache_tier)),
                rep_stats.cached_tokens, p1_ids.size(), rep_stats.cache_restore_ms,
                ld_rep.max_abs, ld_rep.argmax_a, ld_rep.argmax_b);
    if (rep_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier1) ||
        rep_stats.cached_tokens != static_cast<int>(p1_ids.size()) - 1 ||
        ld_rep.argmax_a != ld_rep.argmax_b || ld_rep.exact_mismatches != 0) {
        std::fprintf(stderr, "FAIL: Exact prompt repeat Tier-1 bit-exact test failed!\n");
        ++failures;
    }

    // Stale Global KV safety: diverge at pos 0 with a totally different prompt, then re-query p1_ids!
    std::string unrelated_str = render_chat_template(
        JsonParser::parse("[{\"role\":\"user\",\"content\":\"What is 2 + 2?\"}]"), nullptr, nullptr, topts);
    std::vector<int32_t> unrelated_ids = tok.encode(unrelated_str, false, true);
    // Force divergence at index 0 by prepending a different token
    std::vector<int32_t> diverge0_ids = unrelated_ids;
    diverge0_ids[0] = 42;
    std::vector<int32_t> div_gen;
    (void)drafter.generate(model, diverge0_ids, 8, greedy_sp, true, no_stops, div_gen,
                           nullptr, nullptr, &cache, nullptr);
    // Now re-query p1_ids -> Global KV was overwritten from pos 0, so cache MUST miss (0 cached tokens) and match cold!
    std::vector<int32_t> p1_after_div;
    auto after_div_stats = drafter.generate(model, p1_ids, 1, greedy_sp, true, no_stops, p1_after_div,
                                            nullptr, nullptr, &cache, nullptr);
    auto logits_after_div = read_last_logits(model);
    auto ld_div = compare_logits(logits_p1_cold, logits_after_div);
    std::printf("[Stale Global KV Guard] tier=%s cached=%d | logit_max_abs=%.6e argmax=%d/%d\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(after_div_stats.cache_tier)),
                after_div_stats.cached_tokens, ld_div.max_abs, ld_div.argmax_a, ld_div.argmax_b);
    if (after_div_stats.cache_tier != static_cast<int>(PrefixCacheTier::None) ||
        after_div_stats.cached_tokens != 0 || ld_div.max_abs > 1e-6f) {
        std::fprintf(stderr, "FAIL: Stale Global KV guard failed!\n");
        return 1;
    }

    // LRU eviction check: max_slots = 4, insert 3 more distinct short turns -> evictions >= 1, allocated <= 4
    for (int k = 0; k < 4; ++k) {
        std::string sm = "[{\"role\":\"user\",\"content\":\"Short prompt #" + std::to_string(k) + "\"}]";
        auto sids = tok.encode(render_chat_template(JsonParser::parse(sm), nullptr, nullptr, topts), false, true);
        std::vector<int32_t> sg;
        (void)drafter.generate(model, sids, 16, greedy_sp, true, no_stops, sg, nullptr, nullptr, &cache, nullptr);
    }
    auto cst_lru = cache.stats();
    std::printf("[LRU Eviction] active=%d allocated=%d max=%d evictions=%llu\n",
                cst_lru.active_slots, cst_lru.allocated_slots, cst_lru.max_slots,
                static_cast<unsigned long long>(cst_lru.evictions));
    if (cst_lru.allocated_slots > 4 || cst_lru.evictions == 0) {
        std::fprintf(stderr, "FAIL: LRU eviction failed!\n");
        return 1;
    }

    // ------------------------------------------------------------------------
    // 6. Test D — Abortable Prefill Latency (< 100 ms) & Post-Abort State Integrity
    // ------------------------------------------------------------------------
    const std::string long_abort_doc = build_long_user_doc(85); // ~4500+ tokens (~2.5s cold prefill)
    std::vector<int32_t> abort_ids = tok.encode(
        render_chat_template(
            JsonParser::parse("[{\"role\":\"user\",\"content\":" + json_escape(long_abort_doc) + "}]"),
            nullptr, nullptr, topts),
        false, true);
    cache.clear();

    std::atomic<bool> cancel_flag{false};
    std::chrono::steady_clock::time_point t_cancel_fire;
    std::thread canceller([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        t_cancel_fire = std::chrono::steady_clock::now();
        cancel_flag.store(true, std::memory_order_release);
    });

    std::vector<int32_t> aborted_gen;
    auto abort_stats = drafter.generate(
        model, abort_ids, 64, greedy_sp, true, no_stops, aborted_gen,
        nullptr, nullptr, &cache,
        [&]() -> bool { return cancel_flag.load(std::memory_order_acquire); });
    auto t_abort_done = std::chrono::steady_clock::now();
    canceller.join();

    double abort_latency_ms = std::chrono::duration<double, std::milli>(t_abort_done - t_cancel_fire).count();
    std::printf("[Abortable Prefill (%zu toks)] aborted=%d abort_latency=%.2f ms (gate < 100 ms)\n",
                abort_ids.size(), abort_stats.aborted ? 1 : 0, abort_latency_ms);
    if (!abort_stats.aborted || abort_latency_ms >= 100.0) {
        std::fprintf(stderr, "FAIL: Abortable prefill failed (aborted=%d latency=%.2f ms)!\n",
                     abort_stats.aborted ? 1 : 0, abort_latency_ms);
        return 1;
    }

    // Verify post-abort generation integrity (subsequent generation matches cold prefill 100%!)
    std::vector<int32_t> post_abort_gen;
    (void)drafter.generate(model, p2_stripped, 32, greedy_sp, true, no_stops, post_abort_gen,
                           nullptr, nullptr, &cache, nullptr);
    int first_diff_pa = -1;
    std::vector<int32_t> cold32(t2_strip_cold_gen.begin(), t2_strip_cold_gen.begin() + 32);
    int mm_pa = count_token_mismatches(cold32, post_abort_gen, first_diff_pa);
    std::printf("[Post-Abort Integrity] 32-tok mismatches=%d (first=%d)\n", mm_pa, first_diff_pa);
    if (mm_pa != 0) {
        std::fprintf(stderr, "FAIL: Post-abort generation corrupted!\n");
        return 1;
    }

    // ------------------------------------------------------------------------
    // 7. Tier-2 NVMe SSD Persistent Block Cache & Hit-Rate Maximization Tests
    // ------------------------------------------------------------------------
    std::printf("\n=== Tier-2 NVMe SSD & Hit-Rate Maximization Tests ===\n");
    namespace fs = std::filesystem;
    const std::string disk_dir = "/tmp/glimmer_test_tier2_" + std::to_string(::getpid());
    struct TempDirGuard {
        std::string path;
        ~TempDirGuard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } tmp_guard{disk_dir};
    {
        std::error_code ec;
        fs::remove_all(disk_dir, ec);
    }

    // Build Session A (> 4,300 tokens -> 16+ full 256-token Global KV blocks + non-empty tail + SWA wrap!)
    const std::string sess_a_doc = build_long_user_doc(82);
    ChatTemplateOptions sess_a_opts;
    sess_a_opts.reasoning_effort = "low";
    sess_a_opts.current_date = "2026-12-23"; // Yesterday's date to also verify midnight rollover pinning!

    JsonValue sess_a_t1_msgs = JsonParser::parse(
        "[{\"role\":\"user\",\"content\":" + json_escape(sess_a_doc) + "}]");
    std::string sess_a_t1_str = render_chat_template(sess_a_t1_msgs, nullptr, nullptr, sess_a_opts);
    std::vector<int32_t> sess_a_p1 = tok.encode(sess_a_t1_str, false, true);
    std::printf("[Session A Turn 1] tokens=%zu (blocks=%zu, tail=%zu)\n",
                sess_a_p1.size(),
                sess_a_p1.size() / PrefixCache::kDiskBlockTokens,
                sess_a_p1.size() % PrefixCache::kDiskBlockTokens);
    if (sess_a_p1.size() < 4300) {
        std::fprintf(stderr, "FAIL: Session A prompt too short (%zu < 4300)!\n", sess_a_p1.size());
        return 1;
    }

    // 7A. Multi-Session Ping-Pong: Session A (4.3K+) -> Session B (diverges at pos 0) -> Session A Turn 2
    PrefixCache tier2_cache(/*max_slots=*/4, /*enabled=*/true);
    tier2_cache.configure_disk_cache(disk_dir, 4ULL * 1024 * 1024 * 1024); // 4 GiB quota

    std::vector<int32_t> sa_t1_gen;
    auto sa_t1_stats = drafter.generate(
        model, sess_a_p1, /*max_new_tokens=*/64, greedy_sp, /*use_speculative=*/true,
        no_stops, sa_t1_gen, nullptr, nullptr, &tier2_cache, nullptr);
    const std::vector<int32_t> sa_t1_committed = tier2_cache.active_tokens();
    auto st_after_sa1 = tier2_cache.stats();
    std::printf("[Tier-2 Session A T1] tier=%s blocks=%zu anchors=%zu disk=%.2f MiB written=%llu skipped=%llu\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(sa_t1_stats.cache_tier)),
                st_after_sa1.disk_blocks, st_after_sa1.disk_anchors,
                st_after_sa1.disk_bytes_used / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st_after_sa1.disk_blocks_written),
                static_cast<unsigned long long>(st_after_sa1.disk_blocks_skipped));
    if (st_after_sa1.disk_anchors < 2 || st_after_sa1.disk_blocks < 16 || st_after_sa1.disk_blocks_skipped < 16) {
        std::fprintf(stderr, "FAIL: Tier-2 Session A T1 did not write delta blocks/anchors properly!\n");
        return 1;
    }

    // Session B: completely divergent at pos 0 (overwrites ALL live VRAM Global KV and SWA!)
    std::vector<int32_t> sess_b_ids = tok.encode(
        render_chat_template(
            JsonParser::parse("[{\"role\":\"user\",\"content\":" + json_escape(build_long_user_doc(45)) + "}]"),
            nullptr, nullptr, topts),
        false, true);
    sess_b_ids[0] = 42; // Force divergence right at token 0!
    std::vector<int32_t> sb_gen;
    (void)drafter.generate(model, sess_b_ids, 32, greedy_sp, true, no_stops, sb_gen,
                           nullptr, nullptr, &tier2_cache, nullptr);

    // Session A Turn 2 (continuation of sa_t1_committed + short follow-up -> > 98% tokens cached!)
    std::vector<int32_t> sa_t2_followup = tok.encode(
        "<|eot|><|start|>user<|message|>Summarize constraint alpha-1 in one sentence.<|eot|><|start|>assistant",
        false, true);
    std::vector<int32_t> sess_a_p2 = sa_t1_committed;
    sess_a_p2.insert(sess_a_p2.end(), sa_t2_followup.begin(), sa_t2_followup.end());

    // First run 1-token Tier-2 hit to check exact next-token logits!
    std::vector<int32_t> sa_t2_tier2_1;
    auto sa_t2_1_stats = drafter.generate(
        model, sess_a_p2, 1, greedy_sp, true, no_stops, sa_t2_tier2_1,
        nullptr, nullptr, &tier2_cache, nullptr);
    auto logits_tier2_pingpong = read_last_logits(model);

    double pingpong_hit_pct = 100.0 * static_cast<double>(sa_t2_1_stats.cached_tokens) /
                              static_cast<double>(sess_a_p2.size());
    std::printf("[Tier-2 Ping-Pong (A->B->A)] tier=%s cached=%d/%zu (%.2f%%) restore=%.2f ms prefill=%.2f ms\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(sa_t2_1_stats.cache_tier)),
                sa_t2_1_stats.cached_tokens, sess_a_p2.size(), pingpong_hit_pct,
                sa_t2_1_stats.cache_restore_ms, sa_t2_1_stats.prefill_ms);
    if (sa_t2_1_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier2) || pingpong_hit_pct <= 98.0) {
        std::fprintf(stderr, "FAIL: Session A->B->A ping-pong did not achieve Tier-2 >98%% hit!\n");
        return 1;
    }

    // Re-evict VRAM with Session B, then run full 128-token greedy continuation from Tier-2!
    (void)drafter.generate(model, sess_b_ids, 32, greedy_sp, true, no_stops, sb_gen,
                           nullptr, nullptr, &tier2_cache, nullptr);
    std::vector<int32_t> sa_t2_tier2_gen128;
    auto sa_t2_128_stats = drafter.generate(
        model, sess_a_p2, 128, greedy_sp, true, no_stops, sa_t2_tier2_gen128,
        nullptr, nullptr, &tier2_cache, nullptr);
    if (sa_t2_128_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier2)) {
        std::fprintf(stderr, "FAIL: Session A->B->A 128-tok run did not hit Tier-2!\n");
        return 1;
    }

    // Verify immediate follow-up turn in Session A hits Tier-0 (promoted from Tier-2!)
    std::vector<int32_t> sa_t3_prompt = tier2_cache.active_tokens();
    std::vector<int32_t> sa_t3_delta = tok.encode(
        "<|eot|><|start|>user<|message|>Confirmed.<|eot|><|start|>assistant", false, true);
    sa_t3_prompt.insert(sa_t3_prompt.end(), sa_t3_delta.begin(), sa_t3_delta.end());
    std::vector<int32_t> sa_t3_gen1;
    auto sa_t3_stats = drafter.generate(
        model, sa_t3_prompt, 1, greedy_sp, true, no_stops, sa_t3_gen1,
        nullptr, nullptr, &tier2_cache, nullptr);
    std::printf("[Tier-2->Tier-0 Promotion] tier=%s cached=%d/%zu restore=%.3f ms\n",
                prefix_cache_tier_name(static_cast<PrefixCacheTier>(sa_t3_stats.cache_tier)),
                sa_t3_stats.cached_tokens, sa_t3_prompt.size(), sa_t3_stats.cache_restore_ms);
    if (sa_t3_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier0)) {
        std::fprintf(stderr, "FAIL: Follow-up turn after Tier-2 restore did not promote to Tier-0!\n");
        return 1;
    }

    // Cold Prefill reference for Session A Turn 2 (1-token logits + 128-token greedy!)
    std::vector<int32_t> sa_t2_cold_1;
    (void)drafter.generate(model, sess_a_p2, 1, greedy_sp, true, no_stops, sa_t2_cold_1,
                           nullptr, nullptr, nullptr, nullptr);
    auto logits_sa2_cold = read_last_logits(model);

    std::vector<int32_t> sa_t2_cold_gen128;
    (void)drafter.generate(model, sess_a_p2, 128, greedy_sp, true, no_stops, sa_t2_cold_gen128,
                           nullptr, nullptr, nullptr, nullptr);

    auto ld_t2_pp = compare_logits(logits_sa2_cold, logits_tier2_pingpong);
    int first_diff_t2 = -1;
    int mm_t2 = count_token_mismatches(sa_t2_cold_gen128, sa_t2_tier2_gen128, first_diff_t2);
    std::printf("[Parity Tier-2 Ping-Pong] logit_max_abs=%.6e exact_diff=%d argmax=%d/%d | 128-tok mismatches=%d (first=%d)\n",
                ld_t2_pp.max_abs, ld_t2_pp.exact_mismatches, ld_t2_pp.argmax_a, ld_t2_pp.argmax_b,
                mm_t2, first_diff_t2);
    if (ld_t2_pp.argmax_a != ld_t2_pp.argmax_b || ld_t2_pp.exact_mismatches != 0 || mm_t2 != 0) {
        std::fprintf(stderr, "FAIL: Tier-2 ping-pong bit-exact parity failed!\n");
        ++failures;
    }

    // 7B. Server Restart Persistence: Reset model KV + construct FRESH PrefixCache pointing at same disk_dir!
    const double rss_before_restart = host_rss_gib();
    model.reset_kv();
    drafter.reset_cache();
    {
        PrefixCache fresh_cache(/*max_slots=*/4, /*enabled=*/true);
        fresh_cache.configure_disk_cache(disk_dir, 4ULL * 1024 * 1024 * 1024);
        auto fst = fresh_cache.stats();
        std::printf("[Server Restart Scan] loaded anchors=%zu blocks=%zu disk=%.2f MiB\n",
                    fst.disk_anchors, fst.disk_blocks, fst.disk_bytes_used / (1024.0 * 1024.0));
        if (fst.disk_anchors == 0 || fst.disk_blocks == 0) {
            std::fprintf(stderr, "FAIL: Fresh PrefixCache did not reload persisted Tier-2 index!\n");
            return 1;
        }

        std::vector<int32_t> sa_t2_restart_1;
        auto restart_stats = drafter.generate(
            model, sess_a_p2, 1, greedy_sp, true, no_stops, sa_t2_restart_1,
            nullptr, nullptr, &fresh_cache, nullptr);
        auto logits_restart = read_last_logits(model);
        auto ld_restart = compare_logits(logits_sa2_cold, logits_restart);
        std::printf("[Server Restart Tier-2 Hit] tier=%s cached=%d/%zu restore=%.2f ms | logit_max_abs=%.6e exact_diff=%d\n",
                    prefix_cache_tier_name(static_cast<PrefixCacheTier>(restart_stats.cache_tier)),
                    restart_stats.cached_tokens, sess_a_p2.size(), restart_stats.cache_restore_ms,
                    ld_restart.max_abs, ld_restart.exact_mismatches);
        if (restart_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier2) ||
            restart_stats.cached_tokens < static_cast<int>(sa_t1_committed.size()) ||
            ld_restart.exact_mismatches != 0 || ld_restart.argmax_a != ld_restart.argmax_b) {
            std::fprintf(stderr, "FAIL: Server restart Tier-2 persistence bit-exact check failed!\n");
            ++failures;
        }

        // Regression check: Partial-window Tier-2 promotion (best_L = S - 1 -> promo_slot has win_len = 2047)
        // followed by a request of exact length S = best_L triggering save_snapshot -> must NOT reuse the 2047-row
        // slot as a 2048-row window when writing back to Tier-2!
        {
            std::vector<int32_t> sa_p2_minus1(sess_a_p2.begin(), sess_a_p2.end() - 1);
            // At this point fresh_cache promoted promo_slot with len = sess_a_p2.size() - 1 and win_len = 2047.
            // Run a request of exact length sa_p2_minus1: its PromptEnd save_snapshot targets S = sess_a_p2.size() - 1
            // (win_len = 2048), which must recapture from VRAM rather than reusing the 2047-row promoted slot!
            std::vector<int32_t> p2m1_gen;
            (void)drafter.generate(model, sa_p2_minus1, 1, greedy_sp, true, no_stops, p2m1_gen,
                                   nullptr, nullptr, &fresh_cache, nullptr);

            // Reload from disk in another fresh PrefixCache and verify bit-exact logits on sess_a_p2
            // hitting the newly persisted S = sess_a_p2.size() - 1 anchor!
            model.reset_kv();
            drafter.reset_cache();
            PrefixCache verify_partial_cache(/*max_slots=*/4, /*enabled=*/true);
            verify_partial_cache.configure_disk_cache(disk_dir, 4ULL * 1024 * 1024 * 1024);
            std::vector<int32_t> verify_gen;
            auto vstats = drafter.generate(model, sess_a_p2, 1, greedy_sp, true, no_stops, verify_gen,
                                           nullptr, nullptr, &verify_partial_cache, nullptr);
            auto logits_vp = read_last_logits(model);
            auto ld_vp = compare_logits(logits_sa2_cold, logits_vp);
            std::printf("[Partial-Window Promo Resave] tier=%s cached=%d/%zu | logit_max_abs=%.6e exact_diff=%d\n",
                        prefix_cache_tier_name(static_cast<PrefixCacheTier>(vstats.cache_tier)),
                        vstats.cached_tokens, sess_a_p2.size(), ld_vp.max_abs, ld_vp.exact_mismatches);
            if (vstats.cache_tier != static_cast<int>(PrefixCacheTier::Tier2) ||
                ld_vp.exact_mismatches != 0 || ld_vp.argmax_a != ld_vp.argmax_b) {
                std::fprintf(stderr, "FAIL: Partial-window promotion resave bit-exact check failed!\n");
                ++failures;
            }
        }

        // 7C. Midnight 00:00 Rollover Date Pinning check (using fresh_cache which holds Session A from 2026-12-23!)
        ChatTemplateOptions unset_date_opts;
        unset_date_opts.reasoning_effort = "low";
        unset_date_opts.current_date = ""; // Unset -> should pin to 2026-12-23 for Session A, 2026-12-24 for cold Session C!

        JsonValue sa_overnight_msgs = JsonParser::parse(
            "[{\"role\":\"user\",\"content\":" + json_escape(sess_a_doc) + "},"
            "{\"role\":\"assistant\",\"content\":\"Constraint alpha-1 requires zero-extra-VRAM deterministic caching.\"},"
            "{\"role\":\"user\",\"content\":\"Now check alpha-2.\"}]");
        std::string pinned_sa = resolve_session_pinned_date(
            sa_overnight_msgs, nullptr, nullptr, unset_date_opts, tok, &fresh_cache, "2026-12-24");

        JsonValue cold_c_msgs = JsonParser::parse(
            "[{\"role\":\"user\",\"content\":\"Hello! Start a brand new session today.\"}]");
        std::string pinned_c = resolve_session_pinned_date(
            cold_c_msgs, nullptr, nullptr, unset_date_opts, tok, &fresh_cache, "2026-12-24");

        std::printf("[Midnight Rollover Date Pinning] ongoing_session_A=%s (expect 2026-12-23) | cold_session_C=%s (expect 2026-12-24)\n",
                    pinned_sa.c_str(), pinned_c.c_str());
        if (pinned_sa != "2026-12-23" || pinned_c != "2026-12-24") {
            std::fprintf(stderr, "FAIL: Midnight rollover date pinning failed!\n");
            ++failures;
        }
    }

    // 7D. Non-Alphabetical Multi-Parameter Tool Call Round-Trip ({"z_line": 42, "a_path": "main.cpp"}) -> Exact Tier-0 Hit!
    {
        JsonValue tc_tools = JsonParser::parse(R"([
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file around a line number",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a_path": {"type": "string"},
                            "z_line": {"type": "integer"}
                        },
                        "required": ["a_path", "z_line"]
                    }
                }
            }
        ])");
        ChatTemplateOptions tc_opts;
        tc_opts.reasoning_effort = "low";
        tc_opts.current_date = "2026-12-24";

        // Simulate model emitting non-alphabetical <atem:parameter> order: z_line BEFORE a_path!
        std::string sim_tc_gen =
            " to=read_file<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"read_file\">\n"
            "<atem:parameter name=\"z_line\">42</atem:parameter>\n"
            "<atem:parameter name=\"a_path\">main.cpp</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";

        AtemStreamParser tc_parser(tok, /*prompt_started_assistant=*/true, &tc_tools);
        std::vector<AtemToolCall> parsed_tcs;
        for (int32_t id : tok.encode(sim_tc_gen, false, true)) {
            std::vector<AtemEvent> evs;
            tc_parser.feed_token(id, evs);
            for (const auto& ev : evs) {
                if (ev.kind == AtemEvent::Kind::ToolCall) parsed_tcs.push_back(ev.tool_call);
            }
        }
        if (parsed_tcs.size() != 1 || parsed_tcs[0].arguments_json != "{\"z_line\": 42, \"a_path\": \"main.cpp\"}") {
            std::fprintf(stderr, "FAIL: AtemStreamParser did not preserve non-alphabetical param order!\n");
            return 1;
        }

        // Turn 1 prompt + emitted assistant tool-call tokens committed into live VRAM
        JsonValue tc_t1_msgs = JsonParser::parse("[{\"role\":\"user\",\"content\":\"Open main.cpp at line 42.\"}]");
        std::string tc_t1_prompt = render_chat_template(tc_t1_msgs, &tc_tools, nullptr, tc_opts);
        std::vector<int32_t> tc_t1_full = tok.encode(tc_t1_prompt + sim_tc_gen, false, true);

        cache.clear();
        std::vector<int32_t> tc_t1_dummy;
        (void)drafter.generate(model, tc_t1_full, 1, greedy_sp, true, no_stops, tc_t1_dummy,
                               nullptr, nullptr, &cache, nullptr);

        // Turn 2: Client sends back tool_calls with arguments JSON string + tool result!
        std::string tc_t2_json =
            "[{\"role\":\"user\",\"content\":\"Open main.cpp at line 42.\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{"
            "\"id\":" + json_escape(parsed_tcs[0].id) + ","
            "\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":" +
            json_escape(parsed_tcs[0].arguments_json) + "}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":" + json_escape(parsed_tcs[0].id) +
            ",\"content\":\"int main() { return 0; }\"}]";
        std::string tc_t2_prompt = render_chat_template(JsonParser::parse(tc_t2_json), &tc_tools, nullptr, tc_opts);
        std::vector<int32_t> tc_t2_ids = tok.encode(tc_t2_prompt, false, true);

        std::vector<int32_t> tc_t2_gen;
        auto tc_t2_stats = drafter.generate(
            model, tc_t2_ids, 1, greedy_sp, true, no_stops, tc_t2_gen,
            nullptr, nullptr, &cache, nullptr);
        std::printf("[Non-Alpha Tool-Call Round-Trip] tier=%s cached=%d/%zu (turn1_full=%zu)\n",
                    prefix_cache_tier_name(static_cast<PrefixCacheTier>(tc_t2_stats.cache_tier)),
                    tc_t2_stats.cached_tokens, tc_t2_ids.size(), tc_t1_full.size());
        if (tc_t2_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier0) ||
            tc_t2_stats.cached_tokens != static_cast<int>(tc_t1_full.size())) {
            std::fprintf(stderr, "FAIL: Non-alphabetical multi-parameter tool call round-trip missed Tier-0!\n");
            ++failures;
        }

        // Also test Exact Token-ID Continuity Registry splice (for previous_response_id & thinking.signature)
        std::string sig = cache.register_signed_tokens(tc_t1_full, static_cast<int>(tc_t1_full.size()), "2026-12-24");
        TokenContinuityEntry centry;
        if (!cache.lookup_token_sequence(sig, centry) || centry.token_ids != tc_t1_full) {
            std::fprintf(stderr, "FAIL: Token continuity registry lookup failed!\n");
            ++failures;
        }
        std::vector<int32_t> delta = tok.encode("<|start|>user<|message|>Next step.<|eot|><|start|>assistant", false, true);
        std::vector<int32_t> spliced = PrefixCache::splice_continuation_tokens(
            centry.token_ids, delta, BpeTokenizer::kEotId);
        std::vector<int32_t> sp_gen;
        auto sp_stats = drafter.generate(model, spliced, 1, greedy_sp, true, no_stops, sp_gen,
                                         nullptr, nullptr, &cache, nullptr);
        std::printf("[Token-ID Continuity Splice] sig=%s tier=%s cached=%d/%zu\n",
                    sig.c_str(), prefix_cache_tier_name(static_cast<PrefixCacheTier>(sp_stats.cache_tier)),
                    sp_stats.cached_tokens, spliced.size());
        if (sp_stats.cache_tier != static_cast<int>(PrefixCacheTier::Tier0) ||
            sp_stats.cached_tokens < static_cast<int>(tc_t1_full.size())) {
            std::fprintf(stderr, "FAIL: Token-ID continuity splice did not hit exact Tier-0!\n");
            ++failures;
        }
    }

    // 7E. Disk Quota LRU Eviction & Orphan .gkv Block Cleanup + Host RSS & VRAM Check
    {
        // Re-open same disk_dir with a tight 220 MiB quota (fits 1 ~174 MiB Session A anchor + its 32 .gkv blocks,
        // while evicting older anchors and cleaning all unreferenced Session B .gkv blocks!).
        PrefixCache quota_cache(/*max_slots=*/2, /*enabled=*/true);
        const uint64_t tight_quota = 220ULL * 1024 * 1024;
        quota_cache.configure_disk_cache(disk_dir, tight_quota);
        auto qst = quota_cache.stats();

        size_t actual_gkv_files = 0;
        size_t actual_swa_files = 0;
        uint64_t actual_bytes = 0;
        for (const auto& e : fs::directory_iterator(fs::path(disk_dir) / "blocks")) {
            if (e.is_regular_file()) { ++actual_gkv_files; actual_bytes += e.file_size(); }
        }
        for (const auto& e : fs::directory_iterator(fs::path(disk_dir) / "anchors")) {
            if (e.is_regular_file()) { ++actual_swa_files; actual_bytes += e.file_size(); }
        }
        std::printf("[Tier-2 Quota Eviction] quota=220 MiB used=%.2f MiB (actual=%.2f MiB) anchors=%zu/%zu blocks=%zu/%zu evictions=%llu\n",
                    qst.disk_bytes_used / (1024.0 * 1024.0), actual_bytes / (1024.0 * 1024.0),
                    qst.disk_anchors, actual_swa_files, qst.disk_blocks, actual_gkv_files,
                    static_cast<unsigned long long>(qst.disk_evictions));
        if (qst.disk_bytes_used > tight_quota || actual_bytes > tight_quota ||
            qst.disk_evictions == 0 || qst.disk_anchors == 0 ||
            qst.disk_blocks != actual_gkv_files || qst.disk_anchors != actual_swa_files ||
            qst.disk_blocks >= 50) {
            std::fprintf(stderr, "FAIL: Tier-2 disk quota LRU eviction / orphan block cleanup failed!\n");
            ++failures;
        }
    }

    // Final VRAM & Host RSS check (verify 0 B extra GPU VRAM and no page-cache RSS bloat!)
    const double vram_final = gpu_used_gib();
    const double rss_final = host_rss_gib();
    std::printf("[Final Memory Check] GPU_used=%.4f GiB (baseline=%.4f GiB, delta=%+.4f GiB) | Host_RSS=%.4f GiB (pre-restart=%.4f GiB)\n",
                vram_final, vram_before_cache, vram_final - vram_before_cache, rss_final, rss_before_restart);
    if (vram_final > 15.60 || (vram_final - vram_before_cache) > 0.02 || failures > 0) {
        std::fprintf(stderr, "FAIL: failures=%d final_vram=%.4f GiB\n", failures, vram_final);
        return 1;
    }

    std::printf("ALL PREFIX CACHE, TIER-2 NVMe SSD & ABORT CHECKS PASSED!\n");
    return 0;
}
