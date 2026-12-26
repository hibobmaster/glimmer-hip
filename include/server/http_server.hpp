#pragma once

#include "atem_server.hpp"
#include "dflash2_runner.hpp"
#include "prefix_cache.hpp"
#include "server/conversation_store.hpp"
#include "tokenizer.hpp"
#include "vision/image_decoder.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glimmer {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 18090; // 0 = ephemeral OS port (for unit/integration tests)
    std::string model_id = "muse-glimmer-1.5-30b-fitq";
    std::vector<std::string> model_aliases;
    std::string default_effort = "xhigh"; // low | medium | high | xhigh
    int max_context = 262144;
    int max_output_tokens = 32768;
    bool vision_enabled = true;
    bool default_speculative = true;
    bool default_prefix_cache = true;
    size_t max_body_bytes = 64ULL << 20; // 64 MiB
    int socket_timeout_sec = 300;
    int max_concurrent_conns = 32;
    size_t max_conversations = 1024;
    size_t max_responses = 4096;
};

struct PendingImageInput {
    int start_pos = 0;           // Logical token position right after <|image_start|>
    int num_tokens = 0;          // Number of <|patch|> tokens replaced by negative content-hashed IDs
    std::string cache_key_hex;   // SHA-256(raw_bytes || grid_thw) hex (empty when lazy)
    DecodedImage decoded;        // Decoded RGB + raw bytes (empty when lazy_source is set)
    std::string lazy_source;     // Historical image source deferred until a KV cache miss forces re-encode
};

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<PendingImageInput> images;
    int max_new_tokens = 4096;
    SamplingParams sampling;
    bool use_speculative = true;
    bool use_prefix_cache = true;
    std::vector<int32_t> stop_token_ids;
    std::function<bool(int32_t)> on_token;
    std::function<bool()> should_abort;
    // Context hints for deterministic tests / telemetry
    std::string endpoint;         // "completions" | "chat" | "responses" | "messages" | "compact"
    std::string reasoning_effort; // normalized "low" | "medium" | "high" | "xhigh"
};

struct GenerateOutput {
    std::vector<int32_t> generated_ids;
    SpeculativeStats stats;
};

struct RuntimeInfo {
    std::string kv_mode = "q8";
    int max_context = 262144;
    int vram_cap = 0;
    double kv_vram_gib = 0.0;
    double kv_host_pinned_gib = 0.0;
    double gpu_used_gib = 0.0;
    double vram_free_gib = 0.0;
    double vram_total_gib = 0.0;
    double host_rss_gib = 0.0;
    bool has_drafter = false;
    bool vision_ready = false;
    uint64_t vision_encodes = 0;
    double vision_total_encode_ms = 0.0;
    uint64_t vision_cache_hits = 0;
    size_t vision_cache_entries = 0;
};

struct HttpServerCallbacks {
    // Invoked under HttpServer::gpu_mu_ so GPU KV mutations are serialized safely.
    std::function<GenerateOutput(const GenerateRequest& req)> generate_fn;
    // Invoked under HttpServer::gpu_mu_ for POST /admin/reconfigure.
    std::function<bool(const std::string& kv_mode, int max_ctx, int vram_cap, std::string& err)> reconfigure_fn;
    // Snapshot runtime metrics (VRAM, Host RAM, KV pool, vision).
    std::function<RuntimeInfo()> runtime_info_fn;
};

struct ApiTelemetry {
    uint64_t requests_total = 0;
    uint64_t requests_streaming = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t total_steps = 0;
    uint64_t total_accepted_draft = 0;
    double total_prefill_ms = 0.0;
    double total_decode_ms = 0.0;
    double total_ttft_ms = 0.0;
    double peak_gpu_used_gib = 0.0;
    double peak_host_rss_gib = 0.0;
};

// Standards-compliant multi-protocol C++20 HTTP/1.1 + Chunked + SSE server:
//   - System & Telemetry: GET /health, /v1/metrics, /v1/models, /models, /v1/models/{id}, POST /admin/reconfigure
//   - OpenAI Chat & Base: POST /v1/chat/completions, POST /v1/completions
//   - OpenAI Responses:   POST /v1/responses, GET/DELETE /v1/responses/{id}, GET /input_items,
//                         POST /v1/responses/input_tokens, POST /v1/responses/compact
//   - Conversations:      POST/GET /v1/conversations, GET/POST/PATCH/DELETE /{id},
//                         GET/POST/DELETE /{id}/items, GET/PATCH/DELETE /{id}/items/{item_id}, POST /{id}/compact
//   - Anthropic Messages: POST /v1/messages, POST /v1/messages/count_tokens
class HttpServer {
public:
    HttpServer(const BpeTokenizer& tokenizer,
               PrefixCache* prefix_cache,
               HttpServerConfig cfg,
               HttpServerCallbacks callbacks);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind & listen on cfg_.host:cfg_.port. Returns bound port (useful when port == 0).
    int start_listening();

    // Blocking accept loop; call stop() from another thread or signal handler to exit cleanly.
    void serve_forever();

    // Signal accept loop to stop, close listen socket, and join active worker threads.
    void stop();

    int bound_port() const { return bound_port_; }
    const HttpServerConfig& config() const { return cfg_; }
    ConversationStore& conversation_store() { return conv_store_; }
    const ConversationStore& conversation_store() const { return conv_store_; }
    ApiTelemetry telemetry() const;

    struct CachedImageMeta {
        int width = 0;
        int height = 0;
        int grid_h = 0;
        int grid_w = 0;
        int num_tokens = 0;
        std::string cache_key_hex;
        std::vector<int32_t> neg_ids;
    };

    struct ImageMetaCache {
        static constexpr size_t kMaxEntries = 256;
        struct Entry {
            std::string key;
            CachedImageMeta meta;
        };
        std::mutex mu;
        std::list<Entry> lru;
        std::unordered_map<std::string, std::list<Entry>::iterator> map;

        bool lookup(const std::string& key, CachedImageMeta& out) {
            if (key.empty()) return false;
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(key);
            if (it == map.end()) return false;
            lru.splice(lru.begin(), lru, it->second);
            out = it->second->meta;
            return true;
        }
        void insert(const std::string& key, CachedImageMeta meta) {
            if (key.empty()) return;
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(key);
            if (it != map.end()) {
                it->second->meta = std::move(meta);
                lru.splice(lru.begin(), lru, it->second);
                return;
            }
            lru.push_front(Entry{key, std::move(meta)});
            map.emplace(key, lru.begin());
            while (lru.size() > kMaxEntries) {
                map.erase(lru.back().key);
                lru.pop_back();
            }
        }
    };

private:
    void handle_connection(int client_fd);
    int effective_max_context() const;
    bool is_known_model_id(std::string_view id) const;
    void record_telemetry(bool stream,
                          size_t prompt_toks,
                          const GenerateOutput& out,
                          double prefill_ms,
                          double decode_ms,
                          double ttft_ms);
    std::string build_health_json();
    std::string build_metrics_json();
    std::string build_model_card_json(const std::string& model_id, int64_t created_ts);
    std::string run_compaction_summary(const std::vector<ConversationItem>& items,
                                       const std::string& instructions,
                                       const std::string& effort,
                                       bool use_prefix_cache,
                                       bool use_spec,
                                       size_t& out_in_tokens,
                                       size_t& out_out_tokens);

    const BpeTokenizer& tokenizer_;
    PrefixCache* prefix_cache_ = nullptr;
    HttpServerConfig cfg_;
    HttpServerCallbacks cb_;
    ConversationStore conv_store_;

    std::atomic<int> listen_fd_{-1};
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<int> active_conns_{0};
    std::atomic<uint64_t> req_seq_{0};

    struct SigMeta {
        std::string system_fp;
        std::string tools_fp;
        std::string effort;
    };

    std::mutex gpu_mu_;
    std::unordered_map<std::string, SigMeta> sig_meta_; // guarded by gpu_mu_
    ImageMetaCache image_meta_cache_;
    mutable std::mutex stats_mu_;
    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    ApiTelemetry telemetry_{};
};

} // namespace glimmer
