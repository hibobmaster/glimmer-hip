#include "dflash2_runner.hpp"
#include "glimmer_model.hpp"
#include "prefix_cache.hpp"
#include "server/http_server.hpp"
#include "tokenizer.hpp"
#include "vision/glimmer_vision.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

using namespace glimmer;

namespace {

std::atomic<bool> g_stop{false};

void sig_handler(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

double host_rss_gib() {
    std::ifstream ifs("/proc/self/statm");
    long total = 0, rss = 0;
    ifs >> total >> rss;
    long ps = sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss) * static_cast<double>(ps) / 1073741824.0;
}

void gpu_mem_gib(double& used_gib, double& free_gib, double& total_gib) {
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        used_gib = free_gib = total_gib = 0.0;
        return;
    }
    free_gib = static_cast<double>(free_b) / 1073741824.0;
    total_gib = static_cast<double>(total_b) / 1073741824.0;
    used_gib = total_gib - free_gib;
}

bool is_valid_native_effort(const std::string& e) {
    return e == "low" || e == "medium" || e == "high" || e == "xhigh";
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, sig_handler);
    std::signal(SIGTERM, sig_handler);

    std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";
    std::string drafter_dir = "models/Muse-Glimmer-1.5-30B-DFlash2-FITQ";
    std::string host = "127.0.0.1";
    int port = 18090;
    std::string kv_mode_str = "q8";
    int max_ctx = 262144;
    int vram_cap = 0;
    int max_output_tokens = 32768;
    std::string default_effort = "xhigh";
    std::string model_id = "muse-glimmer-1.5-30b-fitq";
    bool no_spec = false;
    bool no_vision = false;
    int prefix_cache_slots = 16;
    bool no_prefix_cache = false;
    std::string disk_cache_dir = "cache/prefix_kv";
    double disk_cache_gb = 32.0;
    bool no_disk_cache = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model_dir = next_val();
        else if (a == "--drafter") drafter_dir = next_val();
        else if (a == "--model-id") model_id = next_val();
        else if (a == "--host") host = next_val();
        else if (a == "--port") port = std::stoi(next_val());
        else if (a == "--kv-mode") kv_mode_str = next_val();
        else if (a == "--max-context") max_ctx = std::stoi(next_val());
        else if (a == "--max-output-tokens") max_output_tokens = std::stoi(next_val());
        else if (a == "--vram-cap") vram_cap = std::stoi(next_val());
        else if (a == "--effort") default_effort = next_val();
        else if (a == "--no-speculative") no_spec = true;
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--prefix-cache-slots") prefix_cache_slots = std::stoi(next_val());
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
        else if (a == "--disk-cache-dir") disk_cache_dir = next_val();
        else if (a == "--disk-cache-gb") disk_cache_gb = std::stod(next_val());
        else if (a == "--no-disk-cache") no_disk_cache = true;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: glimmer-serve [--model DIR] [--drafter DIR] [--model-id NAME]\n"
                        "                     [--host 127.0.0.1] [--port 18090]\n"
                        "                     [--kv-mode q8|q4|q4-tiered] [--max-context 262144] [--vram-cap 0]\n"
                        "                     [--max-output-tokens 32768] [--effort low|medium|high|xhigh]\n"
                        "                     [--no-speculative] [--no-vision]\n"
                        "                     [--prefix-cache-slots 16] [--no-prefix-cache]\n"
                        "                     [--disk-cache-dir cache/prefix_kv] [--disk-cache-gb 32] [--no-disk-cache]\n");
            return 0;
        }
    }

    if (!is_valid_native_effort(default_effort)) {
        std::fprintf(stderr, "Invalid --effort '%s': expected one of low, medium, high, xhigh\n",
                     default_effort.c_str());
        return 1;
    }

    BpeTokenizer tokenizer;
    GlimmerModel model;
    GlimmerVisionEncoder vision;
    DFlash2Runner drafter;
    PrefixCache prefix_cache(no_prefix_cache ? 0 : prefix_cache_slots, !no_prefix_cache);
    bool has_drafter = false;

    if (!no_prefix_cache && !no_disk_cache && !disk_cache_dir.empty() && disk_cache_gb > 0.0) {
        uint64_t max_disk_bytes = static_cast<uint64_t>(disk_cache_gb * 1073741824.0);
        prefix_cache.configure_disk_cache(disk_cache_dir, max_disk_bytes);
    }

    std::printf("[glimmer-serve] Loading tokenizer from %s...\n", model_dir.c_str());
    tokenizer.load(model_dir);
    std::printf("[glimmer-serve] Tokenizer ready (vocab=%d)\n", tokenizer.vocab_size());

    std::printf("[glimmer-serve] Loading main FITQ model from %s...\n", model_dir.c_str());
    model.load(model_dir, /*verify_payload=*/false, /*keep_vision_resident=*/!no_vision);
    if (!no_vision) {
        vision.init(model.fitq_file(), model_dir, &model);
        std::printf("[glimmer-serve] Layer-streamed ViT-G/14 vision indexed (0 B permanent VRAM)\n");
    }
    KvMode mode = kv_mode_from_string(kv_mode_str);
    if (mode == KvMode::Q4_TIERED && vram_cap <= 0) vram_cap = 393216;
    model.configure_kv(mode, max_ctx, vram_cap);

    struct KvRuntimeSnapshot {
        std::string kv_mode;
        int max_context = 0;
        int vram_cap = 0;
        double kv_vram_gib = 0.0;
        double kv_host_pinned_gib = 0.0;
    };
    std::mutex runtime_mu;
    KvRuntimeSnapshot kv_snap{
        kv_mode_to_string(model.kv_pool().mode()),
        model.kv_pool().max_ctx(),
        model.kv_pool().vram_cap(),
        model.kv_pool().total_vram_bytes() / 1073741824.0,
        model.kv_pool().host_pinned_bytes() / 1073741824.0,
    };

    if (!no_spec && !drafter_dir.empty()) {
        std::printf("[glimmer-serve] Loading DFlash-2 drafter from %s...\n", drafter_dir.c_str());
        drafter.load(drafter_dir, model, /*verify_payload=*/false);
        has_drafter = true;
    }

    HttpServerConfig cfg;
    cfg.host = host;
    cfg.port = port;
    cfg.model_id = model_id;
    cfg.model_aliases = {
        "muse-glimmer-1.5-30b-fitq",
        "Muse-Glimmer-1.5-30B-FITQ",
        "Muse-Glimmer-1.5-30B",
        "muse-glimmer-1.5",
    };
    cfg.default_effort = default_effort;
    cfg.max_context = model.kv_pool().max_ctx();
    cfg.max_output_tokens = max_output_tokens;
    cfg.vision_enabled = !no_vision;
    cfg.default_speculative = has_drafter;
    cfg.default_prefix_cache = prefix_cache.enabled();

    HttpServerCallbacks cbs;
    cbs.generate_fn = [&](const GenerateRequest& req) -> GenerateOutput {
        GenerateOutput out;
        bool use_spec = has_drafter && req.use_speculative;
        bool use_pc = req.use_prefix_cache && prefix_cache.enabled();
        PrefixCache* cache_ptr = use_pc ? &prefix_cache : nullptr;
        if (!use_pc && prefix_cache.enabled()) {
            prefix_cache.invalidate_live_vram();
        }
        // Keep lazy-encoded BF16 buffers alive for the duration of drafter.generate()!
        std::vector<std::shared_ptr<const std::vector<uint16_t>>> pinned_embeds(req.images.size());
        std::vector<PendingImageSpan> pending_spans;
        if (!req.images.empty()) {
            pending_spans.reserve(req.images.size());
            GlimmerImagePreprocessConfig pre_cfg;
            pre_cfg.patch_size = vision.config().patch_size;
            pre_cfg.temporal_patch_size = vision.config().patch_temporal;
            pre_cfg.merge_size = vision.config().merge_size;
            pre_cfg.max_image_tokens = vision.config().max_image_tokens;
            for (size_t i = 0; i < req.images.size(); ++i) {
                const auto& img = req.images[i];
                PendingImageSpan span;
                span.start_pos = img.start_pos;
                span.num_tokens = img.num_tokens;
                span.resolve_embeds = [&, i, pre_cfg]() -> const uint16_t* {
                    const auto& pi = req.images[i];
                    if (!pi.decoded.rgb.empty()) {
                        pinned_embeds[i] = vision.encode_or_cached(
                            pi.decoded, pre_cfg, pi.cache_key_hex);
                    } else {
                        if (!pi.cache_key_hex.empty()) {
                            pinned_embeds[i] = vision.lookup_cached(pi.cache_key_hex);
                        }
                        if (!pinned_embeds[i]) {
                            DecodedImage dec;
                            std::string derr;
                            if (!decode_image_from_source(pi.lazy_source, dec, &derr)) {
                                throw std::runtime_error("Failed to lazily decode historical image[" +
                                                         std::to_string(i) + "]: " + derr);
                            }
                            auto [res_h, res_w] = glimmer_smart_resize(
                                dec.height, dec.width, pre_cfg.patch_size * pre_cfg.merge_size,
                                pre_cfg.max_image_tokens);
                            const int grid_h = res_h / pre_cfg.patch_size;
                            const int grid_w = res_w / pre_cfg.patch_size;
                            const int got_toks = (grid_h * grid_w) / (pre_cfg.merge_size * pre_cfg.merge_size);
                            if (got_toks != pi.num_tokens) {
                                throw std::runtime_error("Historical image[" + std::to_string(i) +
                                                         "] token count mismatch: expected " +
                                                         std::to_string(pi.num_tokens) + ", got " +
                                                         std::to_string(got_toks));
                            }
                            const auto key = sha256_to_hex(compute_image_cache_key(
                                dec.raw_bytes.data(), dec.raw_bytes.size(), 1, grid_h, grid_w));
                            pinned_embeds[i] = vision.encode_or_cached(dec, pre_cfg, key);
                        }
                    }
                    return pinned_embeds[i]->data();
                };
                pending_spans.push_back(std::move(span));
            }
        }
        auto abort_fn = [&]() -> bool {
            return g_stop.load(std::memory_order_relaxed) || (req.should_abort && req.should_abort());
        };
        out.stats = drafter.generate(
            model, req.prompt_ids, req.max_new_tokens, req.sampling, use_spec,
            req.stop_token_ids, out.generated_ids, req.on_token, nullptr, cache_ptr, abort_fn,
            pending_spans.empty() ? nullptr : &pending_spans);
        if (!use_pc && prefix_cache.enabled()) {
            prefix_cache.invalidate_live_vram();
        }
        return out;
    };
    cbs.reconfigure_fn = [&](const std::string& m_str, int m_ctx, int v_cap, std::string& err) -> bool {
        try {
            KvMode m = kv_mode_from_string(m_str);
            model.configure_kv(m, m_ctx, v_cap);
            std::lock_guard<std::mutex> lk(runtime_mu);
            kv_snap.kv_mode = kv_mode_to_string(model.kv_pool().mode());
            kv_snap.max_context = model.kv_pool().max_ctx();
            kv_snap.vram_cap = model.kv_pool().vram_cap();
            kv_snap.kv_vram_gib = model.kv_pool().total_vram_bytes() / 1073741824.0;
            kv_snap.kv_host_pinned_gib = model.kv_pool().host_pinned_bytes() / 1073741824.0;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    };
    cbs.runtime_info_fn = [&]() -> RuntimeInfo {
        RuntimeInfo ri;
        {
            std::lock_guard<std::mutex> lk(runtime_mu);
            ri.kv_mode = kv_snap.kv_mode;
            ri.max_context = kv_snap.max_context;
            ri.vram_cap = kv_snap.vram_cap;
            ri.kv_vram_gib = kv_snap.kv_vram_gib;
            ri.kv_host_pinned_gib = kv_snap.kv_host_pinned_gib;
        }
        gpu_mem_gib(ri.gpu_used_gib, ri.vram_free_gib, ri.vram_total_gib);
        ri.host_rss_gib = host_rss_gib();
        ri.has_drafter = has_drafter;
        const auto vm = vision.metrics();
        ri.vision_ready = vm.ready;
        ri.vision_encodes = vm.encodes;
        ri.vision_total_encode_ms = vm.total_encode_ms;
        ri.vision_cache_hits = vm.cache_hits;
        ri.vision_cache_entries = vm.cache_entries;
        return ri;
    };

    HttpServer server(tokenizer, &prefix_cache, cfg, std::move(cbs));
    int bound = server.start_listening();

    double used_g = 0, free_g = 0, tot_g = 0;
    gpu_mem_gib(used_g, free_g, tot_g);
    auto init_pcs = prefix_cache.stats();
    std::printf("[glimmer-serve] Ready! model=%s effort=%s vision=%s kv_mode=%s max_ctx=%d "
                "spec=%s prefix_cache=%s(slots=%d, tier2=%s dir=%s quota=%.1fGiB loaded=%zu anchors/%zu blocks) "
                "GPU_used=%.3f GiB Host_RSS=%.3f GiB\n",
                cfg.model_id.c_str(),
                cfg.default_effort.c_str(),
                cfg.vision_enabled ? "on" : "off",
                kv_mode_to_string(model.kv_pool().mode()).c_str(),
                model.kv_pool().max_ctx(),
                has_drafter ? "on" : "off",
                prefix_cache.enabled() ? "on" : "off",
                prefix_cache.max_slots(),
                init_pcs.disk_enabled ? "on" : "off",
                init_pcs.disk_enabled ? init_pcs.disk_cache_dir.c_str() : "none",
                init_pcs.disk_max_bytes / 1073741824.0,
                init_pcs.disk_anchors,
                init_pcs.disk_blocks,
                used_g, host_rss_gib());
    std::printf("[glimmer-serve] Listening on http://%s:%d\n", host.c_str(), bound);

    std::atomic<bool> done{false};
    std::thread sig_watcher([&]() {
        while (!done.load(std::memory_order_acquire)) {
            if (g_stop.load(std::memory_order_relaxed)) {
                server.stop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    server.serve_forever();
    done.store(true, std::memory_order_release);
    sig_watcher.join();

    std::printf("[glimmer-serve] Shutting down cleanly.\n");
    return 0;
}
