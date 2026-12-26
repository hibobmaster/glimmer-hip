#include "atem_server.hpp"
#include "json_min.hpp"
#include "prefix_cache.hpp"
#include "server/http_server.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace glimmer;

namespace {

struct HttpRawResp {
    int status = 0;
    std::string headers_raw;
    std::string body;
    bool chunked = false;
};

std::string decode_chunked_body(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos) break;
        std::string sz_str = raw.substr(pos, nl - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str.resize(semi);
        size_t sz = std::strtoull(sz_str.c_str(), nullptr, 16);
        pos = nl + 2;
        if (sz == 0) break;
        if (pos + sz > raw.size()) break;
        out.append(raw, pos, sz);
        pos += sz + 2;
    }
    return out;
}

HttpRawResp http_call(int port,
                      const std::string& method,
                      const std::string& path,
                      const std::string& body = "",
                      bool send_chunked = false,
                      bool expect_continue = false) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        throw std::runtime_error("connect failed");
    }

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Connection: close\r\n";
    if (!body.empty()) {
        req << "Content-Type: application/json\r\n";
        if (expect_continue) req << "Expect: 100-continue\r\n";
        if (send_chunked) {
            req << "Transfer-Encoding: chunked\r\n\r\n";
        } else {
            req << "Content-Length: " << body.size() << "\r\n\r\n";
        }
    } else {
        req << "\r\n";
    }
    std::string hdr = req.str();
    (void)::send(fd, hdr.data(), hdr.size(), MSG_NOSIGNAL);

    if (expect_continue) {
        char cbuf[128]{};
        ssize_t cn = ::recv(fd, cbuf, sizeof(cbuf) - 1, 0);
        if (cn <= 0 || std::string(cbuf, static_cast<size_t>(cn)).find("100 Continue") == std::string::npos) {
            ::close(fd);
            throw std::runtime_error("Did not receive 100 Continue");
        }
    }

    if (!body.empty()) {
        if (send_chunked) {
            // Split body into two chunks with a chunk extension and trailing header
            size_t mid = body.size() / 2;
            std::ostringstream ch;
            ch << std::hex << mid << ";ext=1\r\n" << body.substr(0, mid) << "\r\n"
               << std::hex << (body.size() - mid) << "\r\n" << body.substr(mid) << "\r\n"
               << "0\r\nX-Trailer: ok\r\n\r\n";
            std::string cs = ch.str();
            (void)::send(fd, cs.data(), cs.size(), MSG_NOSIGNAL);
        } else {
            (void)::send(fd, body.data(), body.size(), MSG_NOSIGNAL);
        }
    }

    std::string raw;
    char buf[4096];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    HttpRawResp r;
    size_t hend = raw.find("\r\n\r\n");
    if (hend == std::string::npos) return r;
    r.headers_raw = raw.substr(0, hend);
    std::string b = raw.substr(hend + 4);
    size_t sp = r.headers_raw.find(' ');
    if (sp != std::string::npos) r.status = std::atoi(r.headers_raw.c_str() + sp + 1);
    std::string lower_h = r.headers_raw;
    for (char& c : lower_h) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    r.chunked = lower_h.find("transfer-encoding: chunked") != std::string::npos;
    r.body = r.chunked ? decode_chunked_body(b) : std::move(b);
    return r;
}

struct MockRecorder {
    std::mutex mu;
    std::vector<GenerateRequest> calls;
    std::string reply_atem;
    int simulated_cached_tokens = 0;
    int max_context = 4096;
};

struct TestServerHandle {
    PrefixCache cache{4, true};
    HttpServer* server = nullptr;
    std::thread th;
    int port = 0;

    TestServerHandle(const BpeTokenizer& tok, MockRecorder& rec, bool vision_enabled) {
        HttpServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.model_id = "muse-glimmer-1.5-30b-fitq";
        cfg.model_aliases = {"Muse-Glimmer-1.5-30B"};
        cfg.default_effort = "xhigh";
        cfg.max_context = rec.max_context;
        cfg.max_output_tokens = 2048;
        cfg.vision_enabled = vision_enabled;
        cfg.default_speculative = true;
        cfg.default_prefix_cache = true;

        HttpServerCallbacks cbs;
        cbs.generate_fn = [&tok, &rec](const GenerateRequest& req) -> GenerateOutput {
            std::string reply;
            int cached = 0;
            {
                std::lock_guard<std::mutex> lk(rec.mu);
                rec.calls.push_back(req);
                reply = rec.reply_atem;
                cached = rec.simulated_cached_tokens;
            }
            GenerateOutput out;
            std::vector<int32_t> toks = tok.encode(reply, false, true);
            for (size_t i = 0; i < toks.size() && static_cast<int>(i) < req.max_new_tokens; ++i) {
                out.generated_ids.push_back(toks[i]);
                if (req.on_token && !req.on_token(toks[i])) break;
            }
            out.stats.total_tokens = static_cast<int>(out.generated_ids.size());
            out.stats.total_steps = std::max(1, (out.stats.total_tokens + 2) / 3);
            out.stats.total_accepted_draft = std::max(0, out.stats.total_tokens - out.stats.total_steps);
            out.stats.prefill_ms = 5.0;
            out.stats.elapsed_ms = 10.0;
            out.stats.cached_tokens = req.use_prefix_cache ? std::min(cached, std::max(0, static_cast<int>(req.prompt_ids.size()) - 1)) : 0;
            out.stats.cache_tier = out.stats.cached_tokens > 0 ? static_cast<int>(PrefixCacheTier::Tier0) : 0;
            return out;
        };
        cbs.reconfigure_fn = [&rec](const std::string&, int max_ctx, int, std::string&) -> bool {
            std::lock_guard<std::mutex> lk(rec.mu);
            rec.max_context = max_ctx;
            return true;
        };
        cbs.runtime_info_fn = [&rec]() -> RuntimeInfo {
            RuntimeInfo ri;
            std::lock_guard<std::mutex> lk(rec.mu);
            ri.kv_mode = "q8";
            ri.max_context = rec.max_context;
            ri.has_drafter = true;
            ri.gpu_used_gib = 15.1;
            ri.vram_free_gib = 0.8;
            ri.vram_total_gib = 15.9;
            ri.host_rss_gib = 1.2;
            return ri;
        };

        server = new HttpServer(tok, &cache, cfg, std::move(cbs));
        port = server->start_listening();
        th = std::thread([this]() { server->serve_forever(); });
    }

    ~TestServerHandle() {
        if (server) {
            server->stop();
            if (th.joinable()) th.join();
            delete server;
        }
    }
};

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void check_effort_strength(const BpeTokenizer& tok, const GenerateRequest& req, const std::string& expected_marker) {
    std::string prompt = tok.decode(req.prompt_ids, false);
    if (prompt.find(expected_marker) == std::string::npos) {
        std::fprintf(stderr, "FAIL: expected '%s' in rendered prompt:\n%s\n", expected_marker.c_str(), prompt.c_str());
        std::exit(1);
    }
}

std::string extract_sse_chat_content(const std::string& sse_body) {
    std::string out;
    size_t pos = 0;
    while (pos < sse_body.size()) {
        size_t nl = sse_body.find('\n', pos);
        std::string line = (nl == std::string::npos) ? sse_body.substr(pos) : sse_body.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? sse_body.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            std::string payload = line.substr(6);
            if (payload == "[DONE]") continue;
            try {
                JsonValue j = JsonParser::parse(payload, false);
                if (const JsonValue* ch = j.find("choices"); ch && ch->is_array() && !ch->empty()) {
                    if (const JsonValue* d = ch->as_array()[0].find("delta"); d && d->is_object()) {
                        if (const JsonValue* c = d->find("content"); c && c->is_string()) {
                            out += c->as_string();
                        }
                    }
                }
            } catch (...) {}
        }
    }
    return out;
}

bool prefix_matches(const std::vector<int32_t>& full_prior, const std::vector<int32_t>& next_prompt) {
    if (next_prompt.size() < full_prior.size()) return false;
    for (size_t i = 0; i < full_prior.size(); ++i) {
        if (next_prompt[i] != full_prior[i]) return false;
    }
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== API Compatibility Test: test_api_compatibility ===\n");

    BpeTokenizer tok;
    tok.load("models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB");

    MockRecorder rec;
    TestServerHandle srv(tok, rec, /*vision_enabled=*/true);

    // 1. CORS OPTIONS, /health, /v1/metrics, /v1/models, /models, /v1/models/{id}, /admin/reconfigure
    {
        auto opt = http_call(srv.port, "OPTIONS", "/v1/chat/completions");
        check(opt.status == 204, "OPTIONS preflight should return 204");
        check(opt.headers_raw.find("Access-Control-Allow-Origin: *") != std::string::npos, "CORS origin header");
        check(opt.headers_raw.find("PATCH") != std::string::npos && opt.headers_raw.find("DELETE") != std::string::npos,
              "CORS methods include PATCH and DELETE");

        auto h = http_call(srv.port, "GET", "/health");
        check(h.status == 200, "/health 200");
        JsonValue hj = JsonParser::parse(h.body);
        check(hj.at("status").as_string() == "ok", "/health status ok");
        check(hj.at("vision_enabled").as_bool() == true, "/health vision_enabled true");

        auto m1 = http_call(srv.port, "GET", "/v1/models");
        auto m2 = http_call(srv.port, "GET", "/models");
        check(m1.status == 200 && m2.status == 200, "/v1/models and /models 200");
        JsonValue m1j = JsonParser::parse(m1.body);
        const auto& card = m1j.at("data").as_array()[0];
        check(card.at("vision_enabled").as_bool() == true, "model card vision_enabled");
        check(card.at("supported_efforts").as_array().size() == 4, "model card advertises 4 efforts");

        auto m_alias = http_call(srv.port, "GET", "/v1/models/Muse-Glimmer-1.5-30B");
        check(m_alias.status == 200, "model alias lookup 200");
        auto m_404 = http_call(srv.port, "GET", "/v1/models/nonexistent-model");
        check(m_404.status == 404, "unknown model returns 404");

        auto rc = http_call(srv.port, "POST", "/admin/reconfigure", R"({"kv_mode":"q8","max_context":4096})");
        check(rc.status == 200, "/admin/reconfigure 200");
        std::printf("[1/11] System, CORS, Models & Reconfigure OK\n");
    }

    // 2. HTTP Transfer-Encoding: chunked + Expect: 100-continue + /v1/completions (string & int[], echo, stop, stream)
    {
        rec.reply_atem = "world STOP trailing";
        auto r = http_call(srv.port, "POST", "/v1/completions",
                           R"({"model":"muse-glimmer-1.5-30b-fitq","prompt":"Hello ","max_tokens":32,"stop":" STOP","echo":true})",
                           /*send_chunked=*/true, /*expect_continue=*/true);
        check(r.status == 200, "/v1/completions chunked+100-continue 200");
        JsonValue rj = JsonParser::parse(r.body);
        check(rj.at("choices").as_array()[0].at("text").as_string() == "Hello world", "/v1/completions echo + stop");

        // int[] token ID prompt + streaming
        auto pids = tok.encode("raw tokens", false, false);
        std::ostringstream arr;
        arr << "[";
        for (size_t i = 0; i < pids.size(); ++i) { if (i) arr << ","; arr << pids[i]; }
        arr << "]";
        rec.reply_atem = " streamed ok";
        auto rs = http_call(srv.port, "POST", "/v1/completions",
                            "{\"prompt\":" + arr.str() + ",\"max_tokens\":16,\"stream\":true,\"use_prefix_cache\":false,\"use_speculative_decode\":false}");
        check(rs.status == 200 && rs.chunked, "/v1/completions stream chunked 200");
        check(rs.body.find("data: [DONE]") != std::string::npos, "/v1/completions stream [DONE]");
        check(rs.body.find("\"usage\"") != std::string::npos, "/v1/completions stream usage");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            const auto& last = rec.calls.back();
            check(last.prompt_ids == pids, "/v1/completions int[] bypasses chat template");
            check(!last.use_prefix_cache && !last.use_speculative, "/v1/completions ablation flags");
        }
        std::printf("[2/11] Chunked+100-Continue & /v1/completions OK\n");
    }

    // 3. /v1/chat/completions (sync + stream + reasoning_content + parallel tool_calls ordered args + response_format + cached_tokens)
    {
        rec.reply_atem =
            " to=self<|message|>Plan tool calls<|eom|>"
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"read_file\">\n"
            "<atem:parameter name=\"z_line\">42</atem:parameter>\n"
            "<atem:parameter name=\"a_path\">main.cpp</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=list_dir<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"list_dir\">\n"
            "<atem:parameter name=\"dir\">src</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        rec.simulated_cached_tokens = 25;

        std::string req = R"({
            "messages":[{"role":"user","content":"Inspect"}],
            "tools":[
                {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"z_line":{"type":"integer"},"a_path":{"type":"string"}}}}},
                {"type":"function","function":{"name":"list_dir","parameters":{"type":"object","properties":{"dir":{"type":"string"}}}}}
            ],
            "response_format":{"type":"json_object"},
            "reasoning_effort":"medium",
            "max_tokens":128
        })";
        auto r = http_call(srv.port, "POST", "/v1/chat/completions", req);
        check(r.status == 200, "/v1/chat/completions sync 200");
        JsonValue rj = JsonParser::parse(r.body);
        const auto& choice = rj.at("choices").as_array()[0];
        check(choice.at("finish_reason").as_string() == "tool_calls", "chat finish_reason tool_calls");
        const auto& msg = choice.at("message");
        check(msg.at("reasoning_content").as_string() == "Plan tool calls", "chat reasoning_content");
        const auto& tcs = msg.at("tool_calls").as_array();
        check(tcs.size() == 2, "chat parallel tool_calls count=2");
        check(tcs[0].at("function").at("arguments").as_string() == "{\"z_line\": 42, \"a_path\": \"main.cpp\"}",
              "chat insertion-ordered tool_call arguments");
        check(rj.at("usage").at("prompt_tokens_details").at("cached_tokens").as_int() == 25, "chat cached_tokens");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check_effort_strength(tok, rec.calls.back(), "Reasoning strength: 32.");
        }

        // Streaming chat with stream_options.include_usage + ablation flags
        rec.reply_atem = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Hello SSE!<|eot|>";
        auto rs = http_call(srv.port, "POST", "/v1/chat/completions",
                            R"({"messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true},"use_prefix_cache":false,"use_speculative":false})");
        check(rs.status == 200 && rs.chunked, "/v1/chat/completions stream 200");
        check(extract_sse_chat_content(rs.body) == "Hello SSE!", "chat stream content");
        check(rs.body.find("data: [DONE]") != std::string::npos, "chat stream [DONE]");
        check(rs.body.find("\"cached_tokens\":0") != std::string::npos, "chat use_prefix_cache=false -> cached_tokens=0");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check(!rec.calls.back().use_prefix_cache && !rec.calls.back().use_speculative,
                  "chat ablation flags forwarded");
        }
        std::printf("[3/11] /v1/chat/completions (sync/stream/tools/json_object/effort) OK\n");
    }

    // 4. /v1/responses + previous_response_id exact TokenContinuityEntry splicing + lifecycle + input_tokens + compact
    {
        rec.simulated_cached_tokens = 40;
        rec.reply_atem = " to=self<|message|>Remember X<|eom|><|start|>assistant to=user<|message|>ACK-77<|eot|>";
        auto r1 = http_call(srv.port, "POST", "/v1/responses",
                            R"({"instructions":"Be concise.","input":"Remember code 77.","reasoning":{"effort":"high"},"max_output_tokens":64})");
        check(r1.status == 200, "/v1/responses turn1 200");
        JsonValue r1j = JsonParser::parse(r1.body);
        std::string resp1_id = r1j.at("id").as_string();
        check(r1j.at("output_text").as_string() == "ACK-77", "responses turn1 output_text");
        std::vector<int32_t> turn1_full;
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            const auto& c1 = rec.calls.back();
            check_effort_strength(tok, c1, "Reasoning strength: 256.");
            turn1_full = c1.prompt_ids;
            auto gen1 = tok.encode(rec.reply_atem, false, true);
            turn1_full.insert(turn1_full.end(), gen1.begin(), gen1.end());
        }

        // Turn 2 via previous_response_id (streaming SSE) -> verify EXACT token prefix splice!
        rec.reply_atem = " to=user<|message|>Code was 77.<|eot|>";
        auto r2 = http_call(srv.port, "POST", "/v1/responses",
                            "{\"instructions\":\"Be concise.\",\"previous_response_id\":" + json_escape(resp1_id) +
                            ",\"input\":\"What was the code?\",\"reasoning\":{\"effort\":\"high\"},\"stream\":true,\"max_output_tokens\":64}");
        check(r2.status == 200 && r2.chunked, "/v1/responses turn2 stream 200");
        check(r2.body.find("event: response.created") != std::string::npos, "responses SSE response.created");
        check(r2.body.find("event: response.output_text.delta") != std::string::npos, "responses SSE output_text.delta");
        check(r2.body.find("event: response.completed") != std::string::npos, "responses SSE response.completed");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            const auto& c2 = rec.calls.back();
            check(prefix_matches(turn1_full, c2.prompt_ids),
                  "responses previous_response_id exact TokenContinuityEntry prefix splice");
        }

        // GET /{id}, GET /{id}/input_items, POST /input_tokens, POST /compact, DELETE /{id}
        auto rg = http_call(srv.port, "GET", "/v1/responses/" + resp1_id);
        check(rg.status == 200, "GET /v1/responses/{id} 200");
        auto ri = http_call(srv.port, "GET", "/v1/responses/" + resp1_id + "/input_items");
        check(ri.status == 200, "GET /v1/responses/{id}/input_items 200");
        auto rit = http_call(srv.port, "POST", "/v1/responses/input_tokens", R"({"input":"hello world"})");
        check(rit.status == 200 && JsonParser::parse(rit.body).at("input_tokens").as_int() > 0,
              "POST /v1/responses/input_tokens 200");
        rec.reply_atem = " to=user<|message|>Summary: code 77<|eot|>";
        auto rcmp = http_call(srv.port, "POST", "/v1/responses/compact",
                              "{\"previous_response_id\":" + json_escape(resp1_id) + ",\"input\":\"compact\"}");
        check(rcmp.status == 200 && JsonParser::parse(rcmp.body).at("object").as_string() == "response.compaction",
              "POST /v1/responses/compact 200");

        // Ablation flags on /v1/responses
        auto rab = http_call(srv.port, "POST", "/v1/responses",
                             R"({"input":"test","use_prefix_cache":false,"use_speculative_decode":false})");
        check(rab.status == 200, "/v1/responses ablation 200");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check(!rec.calls.back().use_prefix_cache && !rec.calls.back().use_speculative,
                  "responses ablation flags forwarded");
        }

        auto rd = http_call(srv.port, "DELETE", "/v1/responses/" + resp1_id);
        check(rd.status == 200, "DELETE /v1/responses/{id} 200");
        check(http_call(srv.port, "GET", "/v1/responses/" + resp1_id).status == 404, "deleted response 404");
        std::printf("[4/11] /v1/responses (sync/SSE/continuity splice/lifecycle/compact) OK\n");
    }

    // 5. /v1/conversations* all 5 route groups
    {
        auto c = http_call(srv.port, "POST", "/v1/conversations", R"({"metadata":{"owner":"test"}})");
        check(c.status == 200, "POST /v1/conversations 200");
        std::string cid = JsonParser::parse(c.body).at("id").as_string();
        check(http_call(srv.port, "GET", "/v1/conversations").status == 200, "GET /v1/conversations 200");
        check(http_call(srv.port, "GET", "/v1/conversations/" + cid).status == 200, "GET /v1/conversations/{id} 200");
        check(http_call(srv.port, "POST", "/v1/conversations/" + cid, R"({"metadata":{"phase":"3"}})").status == 200,
              "POST /v1/conversations/{id} update 200");

        auto ai = http_call(srv.port, "POST", "/v1/conversations/" + cid + "/items",
                            R"({"items":[{"type":"message","role":"user","content":"Hello conv"}]})");
        check(ai.status == 200, "POST /v1/conversations/{id}/items 200");
        std::string iid = JsonParser::parse(ai.body).at("data").as_array()[0].at("id").as_string();

        check(http_call(srv.port, "GET", "/v1/conversations/" + cid + "/items?limit=10").status == 200,
              "GET /v1/conversations/{id}/items 200");
        check(http_call(srv.port, "GET", "/v1/conversations/" + cid + "/items/" + iid).status == 200,
              "GET /v1/conversations/{id}/items/{item_id} 200");
        auto pa = http_call(srv.port, "PATCH", "/v1/conversations/" + cid + "/items/" + iid,
                            R"({"content":"Updated conv"})");
        check(pa.status == 200 && pa.body.find("Updated conv") != std::string::npos,
              "PATCH /v1/conversations/{id}/items/{item_id} 200");

        rec.reply_atem = " to=user<|message|>Compacted conv<|eot|>";
        auto cmp = http_call(srv.port, "POST", "/v1/conversations/" + cid + "/compact", "{}");
        check(cmp.status == 200 && JsonParser::parse(cmp.body).at("items_after").as_int() == 1,
              "POST /v1/conversations/{id}/compact 200");

        // /v1/responses bound to conversation
        rec.reply_atem = " to=user<|message|>Bound OK<|eot|>";
        auto cr = http_call(srv.port, "POST", "/v1/responses",
                            "{\"conversation\":" + json_escape(cid) + ",\"input\":\"Follow up\"}");
        check(cr.status == 200, "/v1/responses with conversation 200");

        // DELETE all items, then DELETE conversation
        auto di_all = http_call(srv.port, "DELETE", "/v1/conversations/" + cid + "/items");
        check(di_all.status == 200 && JsonParser::parse(di_all.body).at("deleted").as_bool(),
              "DELETE /v1/conversations/{id}/items 200");
        auto dc = http_call(srv.port, "DELETE", "/v1/conversations/" + cid);
        check(dc.status == 200, "DELETE /v1/conversations/{id} 200");
        std::printf("[5/11] /v1/conversations* (all 5 CRUD/items/compact route groups) OK\n");
    }

    // 6. /v1/messages + /v1/messages/count_tokens + thinking.signature continuity + tool_use/tool_result
    {
        auto ct = http_call(srv.port, "POST", "/v1/messages/count_tokens",
                            R"({"system":[{"type":"text","text":"Sys","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"Hello"}]})");
        check(ct.status == 200 && JsonParser::parse(ct.body).at("input_tokens").as_int() > 0,
              "POST /v1/messages/count_tokens 200");

        rec.simulated_cached_tokens = 30;
        rec.reply_atem =
            " to=self<|message|>Step 1 reasoning<|eom|>"
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        auto m1 = http_call(srv.port, "POST", "/v1/messages", R"({
            "model":"muse-glimmer-1.5-30b-fitq",
            "max_tokens":128,
            "system":[{"type":"text","text":"You use tools.","cache_control":{"type":"ephemeral"}}],
            "thinking":{"type":"enabled","budget_tokens":8192},
            "tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
            "messages":[{"role":"user","content":"Weather in Tokyo?"}]
        })");
        check(m1.status == 200, "/v1/messages turn1 200");
        JsonValue m1j = JsonParser::parse(m1.body);
        check(m1j.at("stop_reason").as_string() == "tool_use", "messages stop_reason tool_use");
        const auto& cnt = m1j.at("content").as_array();
        check(cnt[0].at("type").as_string() == "thinking" && cnt[0].contains("signature"),
              "messages thinking block has signature");
        std::string sig = cnt[0].at("signature").as_string();
        std::string tool_id = cnt[1].at("id").as_string();
        check(m1j.at("usage").at("cache_read_input_tokens").as_int() == 30, "messages cache_read_input_tokens");
        check(m1j.at("usage").at("input_tokens").as_int() >= 1, "messages input_tokens >= 1");

        std::vector<int32_t> m1_full;
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            const auto& c1 = rec.calls.back();
            check_effort_strength(tok, c1, "Reasoning strength: 256.");
            m1_full = c1.prompt_ids;
            auto g1 = tok.encode(rec.reply_atem, false, true);
            m1_full.insert(m1_full.end(), g1.begin(), g1.end());
        }

        // Turn 2 with signature + tool_result(is_error:true) + stream:true -> verify EXACT splice
        // (also verifies cache_control omission on system block does not break continuity!).
        rec.reply_atem = " to=user<|message|>Fallback answer.<|eot|>";
        std::string m2_req =
            R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":64,"stream":true,"thinking":{"type":"enabled","budget_tokens":8192},)"
            R"("system":[{"type":"text","text":"You use tools."}],)"
            R"("tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],)"
            R"("messages":[{"role":"user","content":"Weather in Tokyo?"},)"
            R"({"role":"assistant","content":[{"type":"thinking","thinking":"Step 1 reasoning","signature":)" + json_escape(sig) +
            R"(},{"type":"tool_use","id":)" + json_escape(tool_id) + R"(,"name":"get_weather","input":{"city":"Tokyo"}}]},)"
            R"({"role":"user","content":[{"type":"tool_result","tool_use_id":)" + json_escape(tool_id) +
            R"(,"is_error":true,"content":[{"type":"text","text":"timeout"}]}]}]})";
        auto m2 = http_call(srv.port, "POST", "/v1/messages", m2_req);
        check(m2.status == 200 && m2.chunked, "/v1/messages turn2 stream 200");
        check(m2.body.find("event: message_start") != std::string::npos, "messages SSE message_start");
        check(m2.body.find("event: content_block_delta") != std::string::npos, "messages SSE content_block_delta");
        check(m2.body.find("event: message_delta") != std::string::npos, "messages SSE message_delta");
        check(m2.body.find("event: message_stop") != std::string::npos, "messages SSE message_stop");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check(prefix_matches(m1_full, rec.calls.back().prompt_ids),
                  "messages thinking.signature exact TokenContinuityEntry prefix splice");
        }
        // Changing thinking.budget_tokens (high -> low) with same signature must NOT splice stale strength=256
        std::string m2_diff_effort =
            R"({"model":"muse-glimmer-1.5-30b-fitq","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":1024},)"
            R"("system":[{"type":"text","text":"You use tools."}],)"
            R"("tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],)"
            R"("messages":[{"role":"user","content":"Weather in Tokyo?"},)"
            R"({"role":"assistant","content":[{"type":"thinking","thinking":"Step 1 reasoning","signature":)" + json_escape(sig) +
            R"(},{"type":"tool_use","id":)" + json_escape(tool_id) + R"(,"name":"get_weather","input":{"city":"Tokyo"}}]},)"
            R"({"role":"user","content":[{"type":"tool_result","tool_use_id":)" + json_escape(tool_id) +
            R"(,"is_error":true,"content":[{"type":"text","text":"timeout"}]}]}]})";
        auto m2_de = http_call(srv.port, "POST", "/v1/messages", m2_diff_effort);
        check(m2_de.status == 200, "/v1/messages effort-changed signature fallback 200");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check_effort_strength(tok, rec.calls.back(), "Reasoning strength: 8.");
        }
        // Ablation flags on /v1/messages
        auto mab = http_call(srv.port, "POST", "/v1/messages",
                             R"({"max_tokens":32,"messages":[{"role":"user","content":"x"}],"use_prefix_cache":false,"use_speculative_decode":false})");
        check(mab.status == 200, "/v1/messages ablation 200");
        {
            std::lock_guard<std::mutex> lk(rec.mu);
            check(!rec.calls.back().use_prefix_cache && !rec.calls.back().use_speculative,
                  "messages ablation flags forwarded");
        }
        std::printf("[6/11] /v1/messages (count_tokens/sync/SSE/signature splice/tools) OK\n");
    }

    // 7. 4-level effort mapping + minimal/none/off/disabled/omitted -> low(8) without 400
    {
        rec.reply_atem = " to=user<|message|>ok<|eot|>";
        auto test_eff = [&](const std::string& path, const std::string& body, const std::string& expected_str) {
            auto r = http_call(srv.port, "POST", path, body);
            check(r.status == 200, ("effort request failed: " + body).c_str());
            std::lock_guard<std::mutex> lk(rec.mu);
            check_effort_strength(tok, rec.calls.back(), expected_str);
        };
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"low"})", "Reasoning strength: 8.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"medium"})", "Reasoning strength: 32.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"high"})", "Reasoning strength: 256.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"xhigh"})", "Reasoning strength: 512.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"minimal"})", "Reasoning strength: 8.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"none"})", "Reasoning strength: 8.");
        test_eff("/v1/chat/completions", R"({"messages":[{"role":"user","content":"e"}],"reasoning_effort":"off"})", "Reasoning strength: 8.");
        test_eff("/v1/responses", R"({"input":"e","reasoning":{"effort":"none"}})", "Reasoning strength: 8.");
        test_eff("/v1/messages", R"({"max_tokens":16,"messages":[{"role":"user","content":"e"}]})", "Reasoning strength: 8."); // omitted -> low
        test_eff("/v1/messages", R"({"max_tokens":16,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"e"}]})", "Reasoning strength: 8.");
        std::printf("[7/11] Effort mapping (low/med/high/xhigh + minimal/none/off/disabled -> low) OK\n");
    }

    // 8. Modality validation: image accepted with vision_enabled=true, corrupt image & video rejected 400
    {
        static constexpr const char* kValidPngB64 =
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        rec.reply_atem = " to=user<|message|>img ok<|eot|>";
        auto r_img_chat = http_call(srv.port, "POST", "/v1/chat/completions",
                                    std::string(R"({"messages":[{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)") + kValidPngB64 + R"("}}]}]})");
        check(r_img_chat.status == 200, "image accepted on chat when vision enabled");
        auto r_img_resp = http_call(srv.port, "POST", "/v1/responses",
                                    std::string(R"({"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,)") + kValidPngB64 + R"("}]}]})");
        check(r_img_resp.status == 200, "image accepted on responses when vision enabled");
        auto r_img_ant = http_call(srv.port, "POST", "/v1/messages",
                                   std::string(R"({"max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")") + kValidPngB64 + R"("}}]}]})");
        check(r_img_ant.status == 200, "image accepted on messages when vision enabled");

        auto r_bad_png = http_call(srv.port, "POST", "/v1/chat/completions",
                                   R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]})");
        check(r_bad_png.status == 400, "corrupt truncated PNG rejected 400");

        auto r_vid = http_call(srv.port, "POST", "/v1/chat/completions",
                               R"({"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]})");
        check(r_vid.status == 400, "video rejected 400");
        std::printf("[8/11] Modality validation (vision=on accepts valid images, rejects corrupt/video) OK\n");
    }

    // 9. --no-vision rejects images cleanly with 400
    {
        MockRecorder nv_rec;
        TestServerHandle nv_srv(tok, nv_rec, /*vision_enabled=*/false);
        auto r1 = http_call(nv_srv.port, "POST", "/v1/chat/completions",
                            R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA="}}]}]})");
        auto r2 = http_call(nv_srv.port, "POST", "/v1/messages",
                            R"({"max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAA="}}]}]})");
        check(r1.status == 400 && r2.status == 400, "--no-vision rejects images with 400");
        std::printf("[9/11] --no-vision rejection (400 invalid_request_error) OK\n");
    }

    // 10. Context overflow errors across OpenAI & Anthropic protocols
    {
        std::string huge;
        huge.reserve(40000);
        for (int i = 0; i < 4500; ++i) huge += "tok" + std::to_string(i) + " ";
        auto oc = http_call(srv.port, "POST", "/v1/completions", "{\"prompt\":" + json_escape(huge) + "}");
        check(oc.status == 400 && oc.body.find("context_length_exceeded") != std::string::npos,
              "completions overflow context_length_exceeded");
        auto och = http_call(srv.port, "POST", "/v1/chat/completions",
                             "{\"messages\":[{\"role\":\"user\",\"content\":" + json_escape(huge) + "}]}");
        check(och.status == 400 && och.body.find("context_length_exceeded") != std::string::npos,
              "chat overflow context_length_exceeded");
        auto orp = http_call(srv.port, "POST", "/v1/responses", "{\"input\":" + json_escape(huge) + "}");
        check(orp.status == 400 && orp.body.find("context_length_exceeded") != std::string::npos,
              "responses overflow context_length_exceeded");
        auto oan = http_call(srv.port, "POST", "/v1/messages",
                             "{\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":" + json_escape(huge) + "}]}");
        check(oan.status == 400 && oan.body.find("prompt is too long") != std::string::npos &&
              oan.body.find("model_context_window_exceeded") != std::string::npos,
              "messages overflow model_context_window_exceeded");
        std::printf("[10/11] Overflow errors (context_length_exceeded / model_context_window_exceeded) OK\n");
    }

    // 11. /v1/metrics telemetry completeness
    {
        auto m = http_call(srv.port, "GET", "/v1/metrics");
        check(m.status == 200, "/v1/metrics 200");
        JsonValue mj = JsonParser::parse(m.body);
        check(mj.at("requests_total").as_int() >= 20, "metrics requests_total populated");
        const auto& pc = mj.at("prefix_cache");
        for (const char* k : {"tier0_hits", "tier1_hits", "tier2_hits", "misses", "saved_tokens",
                              "disk_blocks", "disk_anchors", "disk_bytes_used", "disk_bytes_max",
                              "disk_evictions", "avg_restore_ms", "avg_tier1_restore_ms",
                              "avg_tier2_restore_ms", "avg_save_ms", "avg_disk_save_ms"}) {
            check(pc.contains(k), (std::string("metrics prefix_cache missing ") + k).c_str());
        }
        const auto& eng = mj.at("engine");
        check(eng.contains("dflash2_steps") && eng.contains("dflash2_mean_accept_len") &&
              eng.contains("peak_gpu_used_gib") && eng.contains("peak_host_rss_gib"),
              "metrics engine telemetry complete");
        check(mj.at("vision").contains("encode_count") && mj.at("vision").contains("avg_encode_ms"),
              "metrics vision telemetry complete");
        std::printf("[11/11] /v1/metrics structured telemetry OK\n");
    }

    std::printf("ALL API COMPATIBILITY CHECKS PASSED!\n");
    return 0;
}
