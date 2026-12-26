#include "server/http_server.hpp"

#include "sha256.hpp"
#include "vision/image_decoder.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace glimmer {

namespace {

// ============================================================================
// String, URL, and JSON Utilities
// ============================================================================

std::string to_lower_ascii(std::string_view sv) {
    std::string s(sv);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return s;
}

std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size()) {
            int hi = hex_val(sv[i + 1]);
            int lo = hex_val(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        } else if (sv[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(sv[i]);
    }
    return out;
}

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query) {
    std::unordered_map<std::string, std::string> params;
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string_view pair = (amp == std::string_view::npos)
                                    ? query.substr(pos)
                                    : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string_view::npos) {
            params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        } else if (!pair.empty()) {
            params[url_decode(pair)] = "";
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return params;
}

std::string get_string(const JsonValue& obj, const std::string& key, const std::string& def = "") {
    const JsonValue* v = obj.find(key);
    if (!v || !v->is_string()) return def;
    return v->as_string();
}

bool get_bool(const JsonValue& obj, const std::string& key, bool def) {
    const JsonValue* v = obj.find(key);
    if (!v || !v->is_bool()) return def;
    return v->as_bool();
}

int64_t get_int(const JsonValue& obj, const std::string& key, int64_t def) {
    const JsonValue* v = obj.find(key);
    if (!v) return def;
    if (v->is_int()) return v->as_int();
    if (v->is_double()) return static_cast<int64_t>(v->as_double());
    return def;
}

std::string dump_json(const JsonValue& v) {
    return v.dump(/*sort_keys=*/false);
}

std::string sha256_hex(std::string_view s) {
    Sha256 h;
    if (!s.empty()) h.update(s.data(), s.size());
    return h.final_hex();
}

std::string make_id(const char* prefix, uint64_t seq) {
    return std::string(prefix) + std::to_string(seq);
}

// ============================================================================
// HTTP/1.1 Transport, CORS, Chunked Decoding & SSE Streaming
// ============================================================================

constexpr const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, OpenAI-Beta\r\n"
    "Access-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\n";

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_http_response(int fd,
                        int status,
                        const char* status_text,
                        const char* content_type,
                        const std::string& body,
                        bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << kCorsHeaders
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << body;
    std::string resp = oss.str();
    return send_all(fd, resp.data(), resp.size());
}

bool send_sse_headers(int fd, bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "X-Accel-Buffering: no\r\n"
        << "Transfer-Encoding: chunked\r\n"
        << kCorsHeaders
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
    std::string hdr = oss.str();
    return send_all(fd, hdr.data(), hdr.size());
}

bool send_http_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    return send_all(fd, hdr, static_cast<size_t>(hlen)) &&
           send_all(fd, payload.data(), payload.size()) &&
           send_all(fd, "\r\n", 2);
}

bool send_http_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

bool send_openai_error(int fd,
                       int status,
                       const char* status_text,
                       const std::string& message,
                       const char* type,
                       const char* code,
                       bool keep_alive) {
    JsonValue err = JsonValue::make_object();
    err.set_field("message", message);
    err.set_field("type", type);
    err.set_field("param", nullptr);
    if (code && code[0] != '\0') err.set_field("code", code);
    else err.set_field("code", nullptr);
    JsonValue root = JsonValue::make_object();
    root.set_field("error", std::move(err));
    return send_http_response(fd, status, status_text, "application/json; charset=utf-8",
                              dump_json(root), keep_alive);
}

bool send_anthropic_error(int fd,
                          int status,
                          const char* status_text,
                          const char* type,
                          const std::string& message,
                          bool keep_alive) {
    JsonValue err = JsonValue::make_object();
    err.set_field("type", type);
    err.set_field("message", message);
    JsonValue root = JsonValue::make_object();
    root.set_field("type", "error");
    root.set_field("error", std::move(err));
    return send_http_response(fd, status, status_text, "application/json; charset=utf-8",
                              dump_json(root), keep_alive);
}

bool send_protocol_error(int fd,
                         bool is_anthropic,
                         int status,
                         const char* status_text,
                         const std::string& message,
                         const char* type,
                         const char* code,
                         bool keep_alive) {
    if (is_anthropic) {
        return send_anthropic_error(fd, status, status_text, type, message, keep_alive);
    }
    return send_openai_error(fd, status, status_text, message, type, code, keep_alive);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string version;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    bool keep_alive = true;
};

bool recv_more(int fd,
               std::string& io_buf,
               int timeout_sec,
               const std::atomic<bool>& running,
               bool check_running_slice) {
    if (check_running_slice) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
        while (running.load(std::memory_order_acquire)) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            int wait_ms = static_cast<int>(std::min<int64_t>(
                200, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
            if (wait_ms <= 0) wait_ms = 1;
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) continue;
            if (pfd.revents & (POLLERR | POLLNVAL)) return false;
            break;
        }
        if (!running.load(std::memory_order_acquire)) return false;
    }

    char tmp[16384];
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    io_buf.append(tmp, static_cast<size_t>(n));
    return true;
}

bool read_http_request(int fd,
                       std::string& io_buf,
                       size_t max_body_bytes,
                       int timeout_sec,
                       const std::atomic<bool>& running,
                       HttpRequest& out,
                       int& out_err_status,
                       std::string& out_err_msg) {
    out = HttpRequest{};
    out_err_status = 0;
    out_err_msg.clear();

    size_t hdr_end = std::string::npos;
    while ((hdr_end = io_buf.find("\r\n\r\n")) == std::string::npos) {
        if (io_buf.size() > 65536) {
            out_err_status = 431;
            out_err_msg = "Request header fields too large";
            return false;
        }
        if (!recv_more(fd, io_buf, timeout_sec, running, io_buf.empty())) {
            return false;
        }
    }

    const std::string hdrs = io_buf.substr(0, hdr_end);
    io_buf.erase(0, hdr_end + 4);

    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    std::istringstream rl(req_line);
    std::string raw_target;
    if (!(rl >> out.method >> raw_target >> out.version)) {
        out_err_status = 400;
        out_err_msg = "Malformed HTTP request line";
        return false;
    }
    size_t qpos = raw_target.find('?');
    if (qpos == std::string::npos) {
        out.path = std::move(raw_target);
    } else {
        out.path = raw_target.substr(0, qpos);
        out.query = raw_target.substr(qpos + 1);
    }

    out.keep_alive = (out.version == "HTTP/1.1");
    bool has_content_length = false;
    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_continue = false;

    size_t pos = (line_end == std::string::npos) ? hdrs.size() : line_end + 2;
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string name = to_lower_ascii(trim_ws(std::string_view(line).substr(0, colon)));
            std::string val = trim_ws(std::string_view(line).substr(colon + 1));
            if (!name.empty()) {
                auto it = out.headers.find(name);
                if (it == out.headers.end()) out.headers.emplace(name, val);
                else it->second += ", " + val;
            }
            if (name == "content-length") {
                has_content_length = true;
                for (unsigned char ch : val) {
                    if (ch < '0' || ch > '9') {
                        out_err_status = 400;
                        out_err_msg = "Invalid Content-Length header";
                        return false;
                    }
                }
                if (val.empty()) {
                    out_err_status = 400;
                    out_err_msg = "Invalid Content-Length header";
                    return false;
                }
                try {
                    content_length = std::stoull(val);
                } catch (...) {
                    out_err_status = 400;
                    out_err_msg = "Invalid Content-Length header";
                    return false;
                }
            } else if (name == "transfer-encoding") {
                if (to_lower_ascii(val).find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                if (lv.find("close") != std::string::npos) out.keep_alive = false;
                else if (lv.find("keep-alive") != std::string::npos) out.keep_alive = true;
            } else if (name == "expect") {
                if (to_lower_ascii(val).find("100-continue") != std::string::npos) {
                    expect_continue = true;
                }
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (expect_continue && (is_chunked || content_length > 0)) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return false;
    }

    if (is_chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = io_buf.find("\r\n")) == std::string::npos) {
                if (io_buf.size() > 8192) {
                    out_err_status = 400;
                    out_err_msg = "Malformed chunk header";
                    return false;
                }
                if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
            }
            std::string size_line = io_buf.substr(0, crlf);
            io_buf.erase(0, crlf + 2);

            size_t semi = size_line.find(';');
            std::string hex_part = trim_ws(semi == std::string::npos
                                               ? std::string_view(size_line)
                                               : std::string_view(size_line).substr(0, semi));
            if (hex_part.empty()) {
                out_err_status = 400;
                out_err_msg = "Empty chunk size";
                return false;
            }
            char* endp = nullptr;
            unsigned long long chunk_sz_ull = std::strtoull(hex_part.c_str(), &endp, 16);
            if (endp == hex_part.c_str() || *endp != '\0') {
                out_err_status = 400;
                out_err_msg = "Invalid chunk size";
                return false;
            }
            size_t chunk_sz = static_cast<size_t>(chunk_sz_ull);
            if (chunk_sz == 0) {
                while (true) {
                    size_t tcrlf = std::string::npos;
                    while ((tcrlf = io_buf.find("\r\n")) == std::string::npos) {
                        if (io_buf.size() > 16384) return false;
                        if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
                    }
                    bool is_empty = (tcrlf == 0);
                    io_buf.erase(0, tcrlf + 2);
                    if (is_empty) break;
                }
                break;
            }

            if (chunk_sz > max_body_bytes || out.body.size() > max_body_bytes - chunk_sz) {
                out_err_status = 413;
                out_err_msg = "Request body exceeds max_body_bytes";
                return false;
            }
            while (io_buf.size() < chunk_sz + 2) {
                if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
            }
            out.body.append(io_buf.data(), chunk_sz);
            if (io_buf[chunk_sz] != '\r' || io_buf[chunk_sz + 1] != '\n') {
                out_err_status = 400;
                out_err_msg = "Missing CRLF after chunk payload";
                return false;
            }
            io_buf.erase(0, chunk_sz + 2);
        }
    } else if (has_content_length) {
        if (content_length > max_body_bytes) {
            out_err_status = 413;
            out_err_msg = "Request body exceeds max_body_bytes";
            return false;
        }
        while (io_buf.size() < content_length) {
            if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
        }
        if (content_length > 0) {
            out.body.assign(io_buf.data(), content_length);
            io_buf.erase(0, content_length);
        }
    }

    return true;
}

// ============================================================================
// Stop-Sequence Holdback Helper (Safe for Streaming)
// ============================================================================

struct StopFilter {
    std::vector<std::string> seqs;
    std::string pending;
    bool stopped = false;
    std::string matched;

    size_t max_seq_len() const {
        size_t m = 0;
        for (const auto& s : seqs) m = std::max(m, s.size());
        return m;
    }

    // Push new text; returns text guaranteed safe to emit immediately.
    std::string push(std::string_view piece) {
        if (seqs.empty()) return std::string(piece);
        if (stopped) return "";
        pending.append(piece);
        size_t best_pos = std::string::npos;
        std::string best_seq;
        for (const auto& s : seqs) {
            if (s.empty()) continue;
            size_t p = pending.find(s);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_seq = s;
            }
        }
        if (best_pos != std::string::npos) {
            std::string emit = pending.substr(0, best_pos);
            pending.clear();
            stopped = true;
            matched = std::move(best_seq);
            return emit;
        }
        size_t keep = max_seq_len() > 0 ? (max_seq_len() - 1) : 0;
        if (pending.size() > keep) {
            size_t emit_len = pending.size() - keep;
            std::string emit = pending.substr(0, emit_len);
            pending.erase(0, emit_len);
            return emit;
        }
        return "";
    }

    std::string flush() {
        if (stopped) {
            pending.clear();
            return "";
        }
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }
};

void parse_stop_sequences(const JsonValue* v, std::vector<std::string>& out) {
    out.clear();
    if (!v || v->is_null()) return;
    if (v->is_string()) {
        if (!v->as_string().empty()) out.push_back(v->as_string());
    } else if (v->is_array()) {
        for (const auto& e : v->as_array()) {
            if (e.is_string() && !e.as_string().empty()) out.push_back(e.as_string());
        }
    }
}

void parse_sampling_fields(const JsonValue& body, SamplingParams& sp, uint64_t default_seed) {
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 64;
    sp.seed = default_seed;
    if (const JsonValue* v = body.find("temperature"); v && v->is_number()) {
        sp.temperature = static_cast<float>(std::clamp(v->as_double(), 0.0, 5.0));
    }
    if (const JsonValue* v = body.find("top_p"); v && v->is_number()) {
        sp.top_p = static_cast<float>(std::clamp(v->as_double(), 0.0, 1.0));
    }
    if (const JsonValue* v = body.find("top_k"); v && v->is_int()) {
        sp.top_k = static_cast<int>(std::clamp<int64_t>(v->as_int(), 0, 1024));
    }
    if (const JsonValue* v = body.find("seed"); v && v->is_int()) {
        sp.seed = static_cast<uint64_t>(v->as_int());
    }
}

bool parse_use_speculative(const JsonValue& body, bool default_spec, bool has_drafter) {
    if (!has_drafter) return false;
    bool use_spec = default_spec;
    if (const JsonValue* v = body.find("use_speculative"); v && v->is_bool()) {
        use_spec = v->as_bool();
    }
    if (const JsonValue* v = body.find("use_speculative_decode"); v && v->is_bool()) {
        use_spec = v->as_bool();
    }
    return use_spec;
}

bool parse_use_prefix_cache(const JsonValue& body, bool default_pc) {
    return get_bool(body, "use_prefix_cache", default_pc);
}

// ============================================================================
// Thinking / Effort Control Extraction
// ============================================================================

void parse_thinking_object(const JsonValue& tv,
                           std::string& raw_effort,
                           int& enable_thinking_tri,
                           bool& has_config) {
    has_config = true;
    if (tv.is_string()) {
        raw_effort = tv.as_string();
        return;
    }
    if (tv.is_bool()) {
        enable_thinking_tri = tv.as_bool() ? 1 : 0;
        return;
    }
    if (!tv.is_object()) return;

    const std::string t_type = get_string(tv, "type");
    std::string t_level = get_string(tv, "level");
    if (t_level.empty()) t_level = get_string(tv, "effort");
    int64_t budget = -1;
    if (const JsonValue* b = tv.find("budget_tokens"); b && b->is_int()) {
        budget = b->as_int();
    }

    if (!t_level.empty()) {
        raw_effort = t_level;
    } else if (t_type == "disabled" || budget == 0) {
        raw_effort = "off";
        enable_thinking_tri = 0;
    } else if (budget > 0) {
        // Map budget_tokens smoothly across all 4 native Muse-Glimmer-1.5 strengths
        if (budget <= 1024) raw_effort = "low";
        else if (budget <= 4096) raw_effort = "medium";
        else if (budget <= 16384) raw_effort = "high";
        else raw_effort = "xhigh";
        enable_thinking_tri = 1;
    } else if (t_type == "enabled" || t_type == "adaptive") {
        enable_thinking_tri = 1;
    }
}

std::string resolve_request_effort(const JsonValue& body,
                                   const std::string& default_effort,
                                   bool anthropic_route) {
    std::string raw_effort;
    int enable_thinking_tri = -1;
    bool has_config = false;

    for (const char* k : {"reasoning_effort", "thinking_level", "effort"}) {
        if (const JsonValue* v = body.find(k); v && v->is_string()) {
            raw_effort = v->as_string();
            has_config = true;
        }
    }
    if (const JsonValue* v = body.find("enable_thinking"); v && v->is_bool()) {
        enable_thinking_tri = v->as_bool() ? 1 : 0;
        has_config = true;
    }
    if (const JsonValue* v = body.find("thinking")) {
        parse_thinking_object(*v, raw_effort, enable_thinking_tri, has_config);
    }
    if (const JsonValue* v = body.find("reasoning"); v && v->is_object()) {
        has_config = true;
        if (const JsonValue* ev = v->find("effort"); ev && ev->is_string()) {
            raw_effort = ev->as_string();
        }
    }
    if (const JsonValue* v = body.find("output_config"); v && v->is_object()) {
        if (const JsonValue* ev = v->find("effort"); ev && ev->is_string()) {
            raw_effort = ev->as_string();
            has_config = true;
        }
    }
    if (const JsonValue* v = body.find("chat_template_kwargs"); v && v->is_object()) {
        if (const JsonValue* eb = v->find("enable_thinking"); eb && eb->is_bool()) {
            enable_thinking_tri = eb->as_bool() ? 1 : 0;
            has_config = true;
        }
        for (const char* k : {"reasoning_effort", "thinking_level", "effort"}) {
            if (const JsonValue* ev = v->find(k); ev && ev->is_string()) {
                raw_effort = ev->as_string();
                has_config = true;
            }
        }
    }

    (void)has_config;
    return normalize_http_reasoning_effort(raw_effort, enable_thinking_tri, default_effort, anthropic_route);
}

// ============================================================================
// Tool Normalization & Tool Choice
// ============================================================================

JsonValue normalize_openai_tools(const JsonValue* tools_val) {
    JsonValue out = JsonValue::make_array();
    if (!tools_val || !tools_val->is_array()) return out;
    for (const auto& t : tools_val->as_array()) {
        if (!t.is_object()) continue;
        const std::string ttype = get_string(t, "type");
        if (ttype == "namespace") {
            out.push_back(t);
            continue;
        }
        // Ignore built-in non-function tools (e.g. web_search, file_search) gracefully
        if (!ttype.empty() && ttype != "function" && !t.contains("function")) {
            continue;
        }
        if (t.contains("function") && t.at("function").is_object()) {
            out.push_back(t);
        } else {
            std::string name = get_string(t, "name");
            if (name.empty()) continue;
            JsonValue fn = JsonValue::make_object();
            fn.set_field("name", name);
            if (t.contains("description") && t.at("description").is_string()) {
                fn.set_field("description", t.at("description"));
            }
            if (t.contains("parameters") && t.at("parameters").is_object()) {
                fn.set_field("parameters", t.at("parameters"));
            } else {
                JsonValue empty_p = JsonValue::make_object();
                empty_p.set_field("type", "object");
                empty_p.set_field("properties", JsonValue::make_object());
                fn.set_field("parameters", std::move(empty_p));
            }
            JsonValue wrap = JsonValue::make_object();
            wrap.set_field("type", "function");
            wrap.set_field("function", std::move(fn));
            out.push_back(std::move(wrap));
        }
    }
    return out;
}

JsonValue normalize_anthropic_tools(const JsonValue* tools_val) {
    JsonValue out = JsonValue::make_array();
    if (!tools_val || !tools_val->is_array()) return out;
    for (const auto& t : tools_val->as_array()) {
        if (!t.is_object()) continue;
        std::string name = get_string(t, "name");
        if (name.empty()) continue;
        JsonValue fn = JsonValue::make_object();
        fn.set_field("name", name);
        if (t.contains("description") && t.at("description").is_string()) {
            fn.set_field("description", t.at("description"));
        }
        if (const JsonValue* sch = t.find("input_schema"); sch && sch->is_object()) {
            fn.set_field("parameters", *sch);
        } else if (const JsonValue* pr = t.find("parameters"); pr && pr->is_object()) {
            fn.set_field("parameters", *pr);
        } else {
            JsonValue empty_p = JsonValue::make_object();
            empty_p.set_field("type", "object");
            empty_p.set_field("properties", JsonValue::make_object());
            fn.set_field("parameters", std::move(empty_p));
        }
        JsonValue wrap = JsonValue::make_object();
        wrap.set_field("type", "function");
        wrap.set_field("function", std::move(fn));
        out.push_back(std::move(wrap));
    }
    return out;
}

void apply_tool_choice(const JsonValue* tc_val, JsonValue& tools, std::string& out_mode) {
    out_mode = "auto";
    if (!tc_val || tc_val->is_null()) return;

    if (tc_val->is_string()) {
        out_mode = tc_val->as_string();
        if (out_mode == "none") tools = JsonValue::make_array();
        return;
    }
    if (!tc_val->is_object()) return;

    const std::string t = get_string(*tc_val, "type");
    if (t == "none") {
        out_mode = "none";
        tools = JsonValue::make_array();
        return;
    }
    if (t == "auto" || t == "any" || t == "required") {
        out_mode = t;
        return;
    }
    if (t == "function" || t == "tool") {
        std::string forced;
        if (const JsonValue* fn = tc_val->find("function"); fn && fn->is_object()) {
            forced = get_string(*fn, "name");
        }
        if (forced.empty()) forced = get_string(*tc_val, "name");
        if (!forced.empty()) {
            out_mode = t;
            JsonValue filtered = JsonValue::make_array();
            for (const auto& item : tools.as_array()) {
                const JsonValue* fn = item.find("function");
                std::string n = (fn && fn->is_object()) ? get_string(*fn, "name") : get_string(item, "name");
                if (n == forced) filtered.push_back(item);
            }
            if (!filtered.empty()) tools = std::move(filtered);
        }
    }
}

std::string fingerprint_json(const JsonValue* v) {
    if (!v || v->is_null()) return "";
    return sha256_hex(json_stringify(*v));
}

// ============================================================================
// Modality Validation (Image & Video)
// ============================================================================

std::string extract_image_source_from_part(const JsonValue& part) {
    if (const JsonValue* iu = part.find("image_url")) {
        if (iu->is_string()) return iu->as_string();
        if (iu->is_object()) return get_string(*iu, "url");
    }
    return get_string(part, "url");
}

void collect_image_sources_from_content(const JsonValue& content, std::vector<std::string>& out) {
    if (!content.is_array()) return;
    for (const auto& part : content.as_array()) {
        if (!part.is_object()) continue;
        const std::string pt = get_string(part, "type");
        if (pt == "image" || pt == "image_url" || pt == "input_image") {
            out.push_back(extract_image_source_from_part(part));
        }
    }
}

void collect_image_sources_from_messages(const JsonValue& msgs, std::vector<std::string>& out) {
    if (!msgs.is_array()) return;
    for (const auto& m : msgs.as_array()) {
        if (!m.is_object()) continue;
        const std::string role = get_string(m, "role");
        // Matches chat_template.jinja: only user/tool content parts emit <|patch|>
        if (role == "assistant") continue;
        if (const JsonValue* c = m.find("content")) {
            collect_image_sources_from_content(*c, out);
        }
    }
}

// Replace each <|patch|> (200092) token emitted in [base_offset_in_prompt .. end)
// with: <|image_start|> (200080) + [N_img_tokens deterministic negative content-hashed IDs] + <|image_end|> (200081).
// For already-expanded historical prefixes [0 .. base_offset_in_prompt), lazily bind each contiguous
// run of negative token IDs to its corresponding image source (0 CPU decode & 0 ViT encode on KV cache hit;
// decoded & encoded on demand only if a cache eviction/reconfigure forces re-prefill).
// Returns false with err set on corrupt/unsupported image bytes or placeholder mismatch.
std::string make_image_meta_cache_key(const std::string& source, int max_image_tokens) {
    if (source.empty()) return "";
    const bool is_uri = (source.rfind("data:", 0) == 0 ||
                         source.rfind("http://", 0) == 0 ||
                         source.rfind("https://", 0) == 0 ||
                         source.rfind("file://", 0) == 0);
    const bool looks_like_local_path =
        !is_uri && source.size() < 4096 && source.find('\n') == std::string::npos &&
        (source[0] == '/' || source.rfind("./", 0) == 0 || source.rfind("../", 0) == 0);
    std::string stat_tag;
    if (looks_like_local_path) {
        struct stat st{};
        if (::stat(source.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            return "";
        }
        stat_tag = "|" + std::to_string(st.st_size) + ":" +
                   std::to_string(st.st_mtim.tv_sec) + ":" +
                   std::to_string(st.st_mtim.tv_nsec);
    }
    Sha256 sha;
    sha.update(source.data(), source.size());
    const uint8_t sep = 0;
    sha.update(&sep, 1);
    sha.update(&max_image_tokens, sizeof(max_image_tokens));
    if (!stat_tag.empty()) {
        sha.update(stat_tag.data(), stat_tag.size());
    }
    return sha.final_hex();
}

bool expand_multimodal_tokens(
    const JsonValue& msgs_for_images,
    const std::vector<int32_t>& raw_prompt_ids,
    size_t base_offset_in_prompt,
    bool vision_enabled,
    std::vector<int32_t>& out_prompt_ids,
    std::vector<PendingImageInput>& out_images,
    std::string& err,
    int max_image_tokens = 4096,
    HttpServer::ImageMetaCache* meta_cache = nullptr)
{
    std::vector<std::string> sources;
    collect_image_sources_from_messages(msgs_for_images, sources);
    out_images.clear();

    // Collect already-expanded negative image spans in the historical prefix [0 .. base_offset_in_prompt)
    struct HistSpan { int start_pos; int num_tokens; };
    std::vector<HistSpan> hist_spans;
    const size_t prefix_end = std::min(base_offset_in_prompt, raw_prompt_ids.size());
    size_t p = 0;
    while (p < prefix_end) {
        if (raw_prompt_ids[p] < 0) {
            const size_t s = p;
            while (p < prefix_end && raw_prompt_ids[p] < 0) ++p;
            hist_spans.push_back(HistSpan{static_cast<int>(s), static_cast<int>(p - s)});
        } else {
            ++p;
        }
    }

    if (sources.empty() && hist_spans.empty()) {
        out_prompt_ids = raw_prompt_ids;
        return true;
    }

    size_t patch_count = 0;
    for (size_t i = prefix_end; i < raw_prompt_ids.size(); ++i) {
        if (raw_prompt_ids[i] == BpeTokenizer::kPatchId) ++patch_count;
    }
    if (hist_spans.size() + patch_count != sources.size()) {
        err = "Image placeholder count mismatch: prefix has " +
              std::to_string(hist_spans.size()) + " historical span(s) and delta has " +
              std::to_string(patch_count) + " placeholder(s), but request contained " +
              std::to_string(sources.size()) + " image(s).";
        return false;
    }
    if (!vision_enabled && (patch_count > 0 || !hist_spans.empty())) {
        err = "Image inputs are disabled on this server (--no-vision).";
        return false;
    }

    // Lazily bind historical spans without decoding (zero overhead on Tier-0/1/2 hits!)
    for (size_t k = 0; k < hist_spans.size(); ++k) {
        PendingImageInput pi;
        pi.start_pos = hist_spans[k].start_pos;
        pi.num_tokens = hist_spans[k].num_tokens;
        pi.lazy_source = sources[k];
        out_images.push_back(std::move(pi));
    }

    std::vector<int32_t> expanded;
    expanded.reserve(raw_prompt_ids.size() + patch_count * 256);
    for (size_t i = 0; i < prefix_end; ++i) {
        expanded.push_back(raw_prompt_ids[i]);
    }

    size_t img_idx = hist_spans.size();
    for (size_t i = prefix_end; i < raw_prompt_ids.size(); ++i) {
        const int32_t tid = raw_prompt_ids[i];
        if (tid != BpeTokenizer::kPatchId) {
            expanded.push_back(tid);
            continue;
        }
        const std::string meta_key = meta_cache
            ? make_image_meta_cache_key(sources[img_idx], max_image_tokens)
            : std::string();
        HttpServer::CachedImageMeta cached_meta;
        if (meta_cache && !meta_key.empty() && meta_cache->lookup(meta_key, cached_meta)) {
            expanded.push_back(BpeTokenizer::kImageStartId);
            const int span_start = static_cast<int>(expanded.size());
            expanded.insert(expanded.end(), cached_meta.neg_ids.begin(), cached_meta.neg_ids.end());
            expanded.push_back(BpeTokenizer::kImageEndId);

            PendingImageInput pi;
            pi.start_pos = span_start;
            pi.num_tokens = cached_meta.num_tokens;
            pi.cache_key_hex = cached_meta.cache_key_hex;
            pi.lazy_source = sources[img_idx];
            out_images.push_back(std::move(pi));
            ++img_idx;
            continue;
        }

        DecodedImage dec;
        if (!decode_image_from_source(sources[img_idx], dec, &err)) {
            err = "Failed to decode image[" + std::to_string(img_idx) + "]: " + err;
            return false;
        }
        auto [res_h, res_w] = glimmer_smart_resize(dec.height, dec.width, 28, max_image_tokens);
        const int grid_h = res_h / 14;
        const int grid_w = res_w / 14;
        const int num_img_tokens = (grid_h * grid_w) / 4;
        const auto cache_key = compute_image_cache_key(
            dec.raw_bytes.data(), dec.raw_bytes.size(), 1, grid_h, grid_w);
        const auto neg_ids = derive_image_placeholder_token_ids(cache_key, num_img_tokens);
        const std::string cache_key_hex = sha256_to_hex(cache_key);

        if (meta_cache && !meta_key.empty()) {
            HttpServer::CachedImageMeta meta;
            meta.width = dec.width;
            meta.height = dec.height;
            meta.grid_h = grid_h;
            meta.grid_w = grid_w;
            meta.num_tokens = num_img_tokens;
            meta.cache_key_hex = cache_key_hex;
            meta.neg_ids = neg_ids;
            meta_cache->insert(meta_key, std::move(meta));
        }

        expanded.push_back(BpeTokenizer::kImageStartId);
        const int span_start = static_cast<int>(expanded.size());
        expanded.insert(expanded.end(), neg_ids.begin(), neg_ids.end());
        expanded.push_back(BpeTokenizer::kImageEndId);

        PendingImageInput pi;
        pi.start_pos = span_start;
        pi.num_tokens = num_img_tokens;
        pi.cache_key_hex = cache_key_hex;
        pi.decoded = std::move(dec);
        out_images.push_back(std::move(pi));
        ++img_idx;
    }

    out_prompt_ids = std::move(expanded);
    return true;
}

bool validate_image_part_openai(const JsonValue& part, bool vision_enabled, std::string& err) {
    if (!vision_enabled) {
        err = "Image inputs are disabled on this server (--no-vision).";
        return false;
    }
    std::string url;
    if (const JsonValue* iu = part.find("image_url")) {
        if (iu->is_string()) url = iu->as_string();
        else if (iu->is_object()) url = get_string(*iu, "url");
    }
    if (url.empty()) url = get_string(part, "url");
    if (url.empty()) {
        err = "Image content part is missing non-empty 'image_url' or 'url'.";
        return false;
    }
    return true;
}

bool validate_image_block_anthropic(const JsonValue& blk, bool vision_enabled, std::string& err) {
    if (!vision_enabled) {
        err = "Image inputs are disabled on this server (--no-vision).";
        return false;
    }
    const JsonValue* src = blk.find("source");
    if (!src || !src->is_object()) {
        err = "Anthropic image block is missing 'source' object.";
        return false;
    }
    const std::string srct = get_string(*src, "type");
    if (srct == "base64") {
        if (get_string(*src, "data").empty()) {
            err = "Anthropic base64 image block is missing non-empty 'source.data'.";
            return false;
        }
        return true;
    }
    if (srct == "url") {
        if (get_string(*src, "url").empty()) {
            err = "Anthropic url image block is missing non-empty 'source.url'.";
            return false;
        }
        return true;
    }
    err = "Unsupported Anthropic image source type: " + srct;
    return false;
}

bool validate_openai_content_modalities(const JsonValue& content, bool vision_enabled, std::string& err) {
    if (!content.is_array()) return true;
    for (const auto& part : content.as_array()) {
        if (!part.is_object()) continue;
        const std::string pt = get_string(part, "type");
        if (pt == "video" || pt == "input_video" || pt == "video_url") {
            err = "Video inputs are not supported by this server.";
            return false;
        }
        if (pt == "image" || pt == "image_url" || pt == "input_image") {
            if (!validate_image_part_openai(part, vision_enabled, err)) return false;
        }
    }
    return true;
}

// ============================================================================
// ConversationItem / Responses Conversion Helpers
// ============================================================================

std::string extract_text_from_openai_field(const JsonValue& val) {
    if (val.is_string()) return val.as_string();
    if (val.is_array()) {
        std::string out;
        for (const auto& elem : val.as_array()) {
            if (elem.is_string()) out += elem.as_string();
            else if (elem.is_object()) {
                std::string t = get_string(elem, "text");
                if (t.empty()) t = get_string(elem, "summary");
                if (t.empty()) t = get_string(elem, "content");
                out += t;
            }
        }
        return out;
    }
    return "";
}

bool parse_json_to_conversation_item(const JsonValue& obj,
                                     const ConversationStore& store,
                                     const std::string& active_conv_id,
                                     const std::string& active_prev_resp_id,
                                     ConversationItem& out,
                                     std::string& err) {
    if (!obj.is_object()) {
        err = "item must be a JSON object";
        return false;
    }
    std::string type = get_string(obj, "type");
    if (type == "item_reference") {
        const std::string ref_id = get_string(obj, "id");
        if (ref_id.empty()) {
            err = "item_reference missing id";
            return false;
        }
        if (!active_conv_id.empty()) {
            if (auto found = store.get_item(active_conv_id, ref_id)) {
                out = *found;
                return true;
            }
        }
        if (!active_prev_resp_id.empty()) {
            std::vector<ConversationItem> hist;
            if (store.resolve_history_chain(active_prev_resp_id, hist)) {
                for (const auto& hi : hist) {
                    if (hi.id == ref_id) {
                        out = hi;
                        return true;
                    }
                }
            }
        }
        err = "referenced item not found: " + ref_id;
        return false;
    }

    if (type.empty()) type = "message";
    out = ConversationItem{};
    out.id = get_string(obj, "id");
    out.type = type;
    out.raw_item = obj;
    if (const JsonValue* meta = obj.find("metadata"); meta && meta->is_object()) {
        out.metadata = *meta;
    }

    if (type == "message") {
        out.role = get_string(obj, "role", "user");
        if (const JsonValue* c = obj.find("content")) {
            out.content = extract_text_from_openai_field(*c);
        }
        out.reasoning = get_string(obj, "reasoning_content");
        if (out.reasoning.empty()) out.reasoning = get_string(obj, "reasoning");
    } else if (type == "function_call") {
        out.role = "assistant";
        out.name = get_string(obj, "name");
        out.call_id = get_string(obj, "call_id");
        if (out.call_id.empty()) out.call_id = out.id;
        if (const JsonValue* args = obj.find("arguments")) {
            out.arguments_json = args->is_string() ? args->as_string() : json_stringify_ordered(*args);
        } else {
            out.arguments_json = "{}";
        }
    } else if (type == "function_call_output") {
        out.role = "tool";
        out.call_id = get_string(obj, "call_id");
        if (const JsonValue* o = obj.find("output")) {
            out.content = extract_text_from_openai_field(*o);
        } else if (const JsonValue* c = obj.find("content")) {
            out.content = extract_text_from_openai_field(*c);
        }
    } else if (type == "reasoning") {
        out.role = "assistant";
        if (const JsonValue* c = obj.find("content")) {
            out.reasoning = extract_text_from_openai_field(*c);
        }
        if (out.reasoning.empty()) {
            if (const JsonValue* s = obj.find("summary")) {
                out.reasoning = extract_text_from_openai_field(*s);
            }
        }
    } else if (type == "compaction" || type == "compaction_summary") {
        out.type = type;
        out.role = get_string(obj, "role", "assistant");
        if (const JsonValue* s = obj.find("summary")) out.content = extract_text_from_openai_field(*s);
        if (out.content.empty()) {
            if (const JsonValue* c = obj.find("content")) out.content = extract_text_from_openai_field(*c);
        }
        if (out.content.empty()) out.content = get_string(obj, "encrypted_content");
    } else {
        out.role = get_string(obj, "role", "user");
        if (const JsonValue* c = obj.find("content")) out.content = extract_text_from_openai_field(*c);
    }
    return true;
}

JsonValue serialize_conversation_item(const ConversationItem& item) {
    if (item.type == "message") {
        JsonValue obj = JsonValue::make_object();
        obj.set_field("id", item.id);
        obj.set_field("type", "message");
        obj.set_field("role", item.role.empty() ? "user" : item.role);
        if (item.raw_item.is_object()) {
            if (const JsonValue* c = item.raw_item.find("content"); c && (c->is_array() || c->is_string())) {
                obj.set_field("content", *c);
            } else {
                obj.set_field("content", item.content);
            }
        } else {
            obj.set_field("content", item.content);
        }
        if (item.role == "assistant") obj.set_field("status", "completed");
        if (!item.metadata.empty()) obj.set_field("metadata", item.metadata);
        return obj;
    }
    if (item.type == "function_call") {
        JsonValue obj = JsonValue::make_object();
        obj.set_field("id", item.id);
        obj.set_field("type", "function_call");
        obj.set_field("status", "completed");
        obj.set_field("call_id", item.call_id.empty() ? item.id : item.call_id);
        obj.set_field("name", item.name);
        obj.set_field("arguments", item.arguments_json.empty() ? "{}" : item.arguments_json);
        return obj;
    }
    if (item.type == "function_call_output") {
        JsonValue obj = JsonValue::make_object();
        obj.set_field("id", item.id);
        obj.set_field("type", "function_call_output");
        obj.set_field("call_id", item.call_id);
        if (item.raw_item.is_object()) {
            if (const JsonValue* o = item.raw_item.find("output")) {
                obj.set_field("output", *o);
                return obj;
            }
        }
        obj.set_field("output", item.content);
        return obj;
    }
    if (item.type == "reasoning") {
        JsonValue obj = JsonValue::make_object();
        obj.set_field("id", item.id);
        obj.set_field("type", "reasoning");
        obj.set_field("status", "completed");
        JsonValue sum = JsonValue::make_array();
        JsonValue sp = JsonValue::make_object();
        sp.set_field("type", "summary_text");
        sp.set_field("text", item.reasoning);
        sum.push_back(std::move(sp));
        obj.set_field("summary", std::move(sum));
        JsonValue cnt = JsonValue::make_array();
        JsonValue rp = JsonValue::make_object();
        rp.set_field("type", "reasoning_text");
        rp.set_field("text", item.reasoning);
        cnt.push_back(std::move(rp));
        obj.set_field("content", std::move(cnt));
        return obj;
    }
    if (item.type == "compaction" || item.type == "compaction_summary") {
        JsonValue obj = JsonValue::make_object();
        obj.set_field("id", item.id);
        obj.set_field("type", item.type);
        obj.set_field("encrypted_content", item.content);
        obj.set_field("summary", item.content);
        obj.set_field("content", item.content);
        return obj;
    }
    JsonValue obj = item.raw_item.is_object() ? item.raw_item : JsonValue::make_object();
    obj.set_field("id", item.id);
    obj.set_field("type", item.type);
    if (!item.role.empty()) obj.set_field("role", item.role);
    if (!item.content.empty()) obj.set_field("content", item.content);
    return obj;
}

JsonValue serialize_conversation(const Conversation& conv) {
    JsonValue obj = JsonValue::make_object();
    obj.set_field("id", conv.id);
    obj.set_field("object", "conversation");
    obj.set_field("created_at", conv.created_at);
    obj.set_field("updated_at", conv.updated_at);
    obj.set_field("metadata", conv.metadata.is_object() ? conv.metadata : JsonValue::make_object());
    return obj;
}

bool conversation_items_to_chat_messages(const std::vector<ConversationItem>& items,
                                         bool vision_enabled,
                                         JsonValue& out_msgs,
                                         std::string& err) {
    bool has_pending_asst = false;
    std::string pend_reasoning;
    std::string pend_content;
    JsonValue pend_tcs = JsonValue::make_array();

    auto flush_asst = [&]() {
        if (!has_pending_asst) return;
        JsonValue am = JsonValue::make_object();
        am.set_field("role", "assistant");
        if (!pend_reasoning.empty()) am.set_field("reasoning_content", pend_reasoning);
        if (!pend_content.empty() || pend_tcs.empty()) am.set_field("content", pend_content);
        else am.set_field("content", nullptr);
        if (!pend_tcs.empty()) am.set_field("tool_calls", std::move(pend_tcs));
        out_msgs.push_back(std::move(am));
        has_pending_asst = false;
        pend_reasoning.clear();
        pend_content.clear();
        pend_tcs = JsonValue::make_array();
    };

    for (const auto& item : items) {
        if (item.type == "reasoning") {
            has_pending_asst = true;
            if (!pend_reasoning.empty() && !item.reasoning.empty()) pend_reasoning += "\n";
            pend_reasoning += item.reasoning;
            continue;
        }
        if (item.type == "function_call") {
            has_pending_asst = true;
            JsonValue fn = JsonValue::make_object();
            fn.set_field("name", item.name);
            fn.set_field("arguments", item.arguments_json.empty() ? "{}" : item.arguments_json);
            JsonValue tc = JsonValue::make_object();
            tc.set_field("id", item.call_id.empty() ? item.id : item.call_id);
            tc.set_field("type", "function");
            tc.set_field("function", std::move(fn));
            pend_tcs.push_back(std::move(tc));
            continue;
        }
        if (item.type == "function_call_output") {
            flush_asst();
            JsonValue tm = JsonValue::make_object();
            tm.set_field("role", "tool");
            tm.set_field("tool_call_id", item.call_id);
            if (item.raw_item.is_object()) {
                if (const JsonValue* o = item.raw_item.find("output")) {
                    if (!validate_openai_content_modalities(*o, vision_enabled, err)) return false;
                    tm.set_field("content", *o);
                } else {
                    tm.set_field("content", item.content);
                }
            } else {
                tm.set_field("content", item.content);
            }
            out_msgs.push_back(std::move(tm));
            continue;
        }
        if (item.type == "compaction" || item.type == "compaction_summary") {
            flush_asst();
            if (!item.content.empty()) {
                JsonValue am = JsonValue::make_object();
                am.set_field("role", "assistant");
                am.set_field("content", "Previous conversation summary:\n" + item.content);
                out_msgs.push_back(std::move(am));
            }
            continue;
        }

        const std::string role = item.role.empty() ? "user" : item.role;
        if (role == "assistant") {
            has_pending_asst = true;
            if (!item.reasoning.empty()) {
                if (!pend_reasoning.empty()) pend_reasoning += "\n";
                pend_reasoning += item.reasoning;
            }
            if (item.raw_item.is_object()) {
                if (const JsonValue* c = item.raw_item.find("content")) {
                    if (!validate_openai_content_modalities(*c, vision_enabled, err)) return false;
                    pend_content += extract_text_from_openai_field(*c);
                } else {
                    pend_content += item.content;
                }
            } else {
                pend_content += item.content;
            }
            continue;
        }

        flush_asst();
        JsonValue cm = JsonValue::make_object();
        cm.set_field("role", role);
        if (item.raw_item.is_object()) {
            if (const JsonValue* c = item.raw_item.find("content")) {
                if (!validate_openai_content_modalities(*c, vision_enabled, err)) return false;
                cm.set_field("content", *c);
            } else {
                cm.set_field("content", item.content);
            }
        } else {
            cm.set_field("content", item.content);
        }
        out_msgs.push_back(std::move(cm));
    }

    flush_asst();
    return true;
}

std::string build_transcript_from_items(const std::vector<ConversationItem>& items) {
    std::ostringstream oss;
    for (const auto& it : items) {
        if (it.type == "function_call") {
            oss << "assistant [tool_call " << it.name << "]: " << it.arguments_json << "\n";
        } else if (it.type == "function_call_output") {
            oss << "tool [" << it.call_id << "]: " << it.content << "\n";
        } else if (it.type == "reasoning") {
            if (!it.reasoning.empty()) oss << "assistant [thinking]: " << it.reasoning << "\n";
        } else if (!it.content.empty()) {
            oss << (it.role.empty() ? "user" : it.role) << ": " << it.content << "\n";
        }
    }
    return oss.str();
}

std::string extractive_compact_summary(const std::vector<ConversationItem>& items,
                                       const std::string& instructions) {
    std::string out = "[Compacted summary of " + std::to_string(items.size()) + " items]";
    if (!instructions.empty() && instructions.size() <= 120) {
        out += " (" + instructions + ")";
    }
    for (const auto& it : items) {
        std::string txt = (it.type == "function_call") ? (it.name + "(" + it.arguments_json + ")") : it.content;
        txt = trim_ws(txt);
        if (txt.empty()) continue;
        if (txt.size() > 160) txt = txt.substr(0, 157) + "...";
        out += "\n- " + (it.role.empty() ? it.type : it.role) + ": " + txt;
        if (out.size() > 2048) break;
    }
    return out;
}

// Convert Anthropic messages + system into OpenAI-style JsonValue messages array.
// Also extracts last signature string found on an assistant thinking block for continuity lookup.
bool parse_anthropic_messages(const JsonValue& body,
                              bool vision_enabled,
                              JsonValue& out_msgs,
                              std::string& out_last_sig,
                              size_t& out_last_sig_msg_idx,
                              std::string& err) {
    out_msgs = JsonValue::make_array();
    out_last_sig.clear();
    out_last_sig_msg_idx = 0;

    if (const JsonValue* sys = body.find("system")) {
        if (sys->is_string() && !sys->as_string().empty()) {
            JsonValue sm = JsonValue::make_object();
            sm.set_field("role", "system");
            sm.set_field("content", sys->as_string());
            out_msgs.push_back(std::move(sm));
        } else if (sys->is_array()) {
            std::string sys_txt;
            for (const auto& blk : sys->as_array()) {
                if (!blk.is_object()) continue;
                const std::string bt = get_string(blk, "type");
                if (bt == "text") {
                    if (!sys_txt.empty()) sys_txt += "\n";
                    sys_txt += get_string(blk, "text");
                } else if (bt == "video" || bt == "input_video" || bt == "video_url") {
                    err = "Video inputs are not supported by this server.";
                    return false;
                }
            }
            if (!sys_txt.empty()) {
                JsonValue sm = JsonValue::make_object();
                sm.set_field("role", "system");
                sm.set_field("content", sys_txt);
                out_msgs.push_back(std::move(sm));
            }
        }
    }

    const JsonValue* mv = body.find("messages");
    if (!mv || !mv->is_array()) {
        err = "Missing required field 'messages' (array)";
        return false;
    }

    for (const auto& mobj : mv->as_array()) {
        if (!mobj.is_object()) continue;
        const std::string role = get_string(mobj, "role");
        if (role.empty()) continue;
        const JsonValue* cv = mobj.find("content");
        if (!cv || cv->is_null()) continue;
        if (cv->is_string()) {
            JsonValue m = JsonValue::make_object();
            m.set_field("role", role);
            m.set_field("content", cv->as_string());
            out_msgs.push_back(std::move(m));
            continue;
        }
        if (!cv->is_array()) {
            err = "Anthropic message content must be a string or array";
            return false;
        }

        if (role == "assistant") {
            JsonValue am = JsonValue::make_object();
            am.set_field("role", "assistant");
            std::string text;
            std::string reasoning;
            JsonValue tcs = JsonValue::make_array();
            for (const auto& blk : cv->as_array()) {
                if (!blk.is_object()) continue;
                const std::string bt = get_string(blk, "type");
                if (bt == "text") {
                    text += get_string(blk, "text");
                } else if (bt == "thinking") {
                    if (!reasoning.empty()) reasoning += "\n";
                    reasoning += get_string(blk, "thinking");
                    std::string sig = get_string(blk, "signature");
                    if (!sig.empty()) {
                        out_last_sig = sig;
                        out_last_sig_msg_idx = out_msgs.size();
                    }
                } else if (bt == "redacted_thinking") {
                    // Accepted silently
                } else if (bt == "tool_use") {
                    JsonValue fn = JsonValue::make_object();
                    fn.set_field("name", get_string(blk, "name"));
                    if (const JsonValue* inv = blk.find("input")) {
                        fn.set_field("arguments", inv->is_string() ? inv->as_string() : json_stringify_ordered(*inv));
                    } else {
                        fn.set_field("arguments", "{}");
                    }
                    JsonValue tc = JsonValue::make_object();
                    tc.set_field("id", get_string(blk, "id"));
                    tc.set_field("type", "function");
                    tc.set_field("function", std::move(fn));
                    tcs.push_back(std::move(tc));
                } else if (bt == "compaction") {
                    text += get_string(blk, "content");
                } else if (bt == "video" || bt == "input_video" || bt == "video_url") {
                    err = "Video inputs are not supported by this server.";
                    return false;
                }
            }
            if (!reasoning.empty()) am.set_field("reasoning_content", reasoning);
            if (!text.empty() || tcs.empty()) am.set_field("content", text);
            else am.set_field("content", nullptr);
            if (!tcs.empty()) am.set_field("tool_calls", std::move(tcs));
            out_msgs.push_back(std::move(am));
        } else {
            JsonValue user_parts = JsonValue::make_array();
            std::string user_text;
            bool user_has_media = false;
            for (const auto& blk : cv->as_array()) {
                if (!blk.is_object()) continue;
                const std::string bt = get_string(blk, "type");
                if (bt == "tool_result") {
                    JsonValue tm = JsonValue::make_object();
                    tm.set_field("role", "tool");
                    tm.set_field("tool_call_id", get_string(blk, "tool_use_id"));
                    bool is_err = get_bool(blk, "is_error", false);
                    std::string tr_text;
                    JsonValue tr_parts = JsonValue::make_array();
                    bool tr_has_media = false;
                    if (const JsonValue* trc = blk.find("content")) {
                        if (trc->is_string()) {
                            tr_text = trc->as_string();
                        } else if (trc->is_array()) {
                            for (const auto& sub : trc->as_array()) {
                                if (!sub.is_object()) continue;
                                const std::string st = get_string(sub, "type");
                                if (st == "text") {
                                    std::string s = get_string(sub, "text");
                                    tr_text += s;
                                    JsonValue p = JsonValue::make_object();
                                    p.set_field("type", "text");
                                    p.set_field("text", s);
                                    tr_parts.push_back(std::move(p));
                                } else if (st == "image") {
                                    if (!validate_image_block_anthropic(sub, vision_enabled, err)) return false;
                                    tr_has_media = true;
                                    JsonValue p = JsonValue::make_object();
                                    p.set_field("type", "image");
                                    const auto& src = sub.at("source");
                                    if (get_string(src, "type") == "base64") {
                                        std::string mt = get_string(src, "media_type", "image/png");
                                        p.set_field("url", "data:" + mt + ";base64," + get_string(src, "data"));
                                    } else {
                                        p.set_field("url", get_string(src, "url"));
                                    }
                                    tr_parts.push_back(std::move(p));
                                } else if (st == "video" || st == "input_video" || st == "video_url") {
                                    err = "Video inputs are not supported by this server.";
                                    return false;
                                }
                            }
                        }
                    }
                    if (tr_has_media) {
                        if (is_err) {
                            JsonValue ep = JsonValue::make_object();
                            ep.set_field("type", "text");
                            ep.set_field("text", "[ERROR] ");
                            JsonValue merged = JsonValue::make_array();
                            merged.push_back(std::move(ep));
                            for (const auto& tp : tr_parts.as_array()) merged.push_back(tp);
                            tm.set_field("content", std::move(merged));
                        } else {
                            tm.set_field("content", std::move(tr_parts));
                        }
                    } else {
                        tm.set_field("content", is_err ? ("[ERROR] " + tr_text) : tr_text);
                    }
                    out_msgs.push_back(std::move(tm));
                } else if (bt == "text") {
                    std::string s = get_string(blk, "text");
                    user_text += s;
                    JsonValue p = JsonValue::make_object();
                    p.set_field("type", "text");
                    p.set_field("text", s);
                    user_parts.push_back(std::move(p));
                } else if (bt == "image") {
                    if (!validate_image_block_anthropic(blk, vision_enabled, err)) return false;
                    user_has_media = true;
                    JsonValue p = JsonValue::make_object();
                    p.set_field("type", "image");
                    const auto& src = blk.at("source");
                    if (get_string(src, "type") == "base64") {
                        std::string mt = get_string(src, "media_type", "image/png");
                        p.set_field("url", "data:" + mt + ";base64," + get_string(src, "data"));
                    } else {
                        p.set_field("url", get_string(src, "url"));
                    }
                    user_parts.push_back(std::move(p));
                } else if (bt == "video" || bt == "input_video" || bt == "video_url") {
                    err = "Video inputs are not supported by this server.";
                    return false;
                } else if (bt == "compaction") {
                    std::string s = get_string(blk, "content");
                    user_text += s;
                    JsonValue p = JsonValue::make_object();
                    p.set_field("type", "text");
                    p.set_field("text", s);
                    user_parts.push_back(std::move(p));
                }
            }
            if (user_has_media || !user_text.empty()) {
                JsonValue um = JsonValue::make_object();
                um.set_field("role", role);
                if (user_has_media) um.set_field("content", std::move(user_parts));
                else um.set_field("content", user_text);
                out_msgs.push_back(std::move(um));
            }
        }
    }
    return true;
}

std::string build_openai_timings_json(double total_ms, const SpeculativeStats& stats) {
    std::ostringstream oss;
    oss << "{\"total_ms\":" << total_ms
        << ",\"prefill_ms\":" << stats.prefill_ms
        << ",\"cache_restore_ms\":" << stats.cache_restore_ms
        << ",\"cached_tokens\":" << stats.cached_tokens
        << ",\"cache_tier\":" << json_escape(prefix_cache_tier_name(static_cast<PrefixCacheTier>(stats.cache_tier)))
        << ",\"decode_ms\":" << stats.elapsed_ms
        << ",\"decode_tok_per_sec\":" << stats.tok_per_sec()
        << ",\"avg_accept_len\":" << stats.avg_accept_len() << "}";
    return oss.str();
}

} // namespace

// ============================================================================
// HttpServer Lifecycle
// ============================================================================

HttpServer::HttpServer(const BpeTokenizer& tokenizer,
                       PrefixCache* prefix_cache,
                       HttpServerConfig cfg,
                       HttpServerCallbacks callbacks)
    : tokenizer_(tokenizer),
      prefix_cache_(prefix_cache),
      cfg_(std::move(cfg)),
      cb_(std::move(callbacks)),
      conv_store_({cfg_.max_conversations, cfg_.max_responses}) {}

HttpServer::~HttpServer() {
    stop();
}

int HttpServer::start_listening() {
    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        ::close(sfd);
        throw std::runtime_error("Invalid bind host: " + cfg_.host);
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        int e = errno;
        ::close(sfd);
        throw std::runtime_error("bind() failed: " + std::string(std::strerror(e)));
    }
    if (::listen(sfd, 64) < 0) {
        int e = errno;
        ::close(sfd);
        throw std::runtime_error("listen() failed: " + std::string(std::strerror(e)));
    }

    sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
        bound_port_ = static_cast<int>(ntohs(actual.sin_port));
    } else {
        bound_port_ = cfg_.port;
    }

    listen_fd_.store(sfd, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    return bound_port_;
}

void HttpServer::serve_forever() {
    while (running_.load(std::memory_order_acquire)) {
        int sfd = listen_fd_.load(std::memory_order_acquire);
        if (sfd < 0) break;

        struct pollfd pfd{};
        pfd.fd = sfd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        if (active_conns_.load(std::memory_order_relaxed) >= cfg_.max_concurrent_conns) {
            (void)send_openai_error(cfd, 503, "Service Unavailable",
                                    "Server connection limit reached",
                                    "server_error", "overloaded", false);
            ::close(cfd);
            continue;
        }

        active_conns_.fetch_add(1, std::memory_order_relaxed);
        std::thread([this, cfd]() {
            try {
                handle_connection(cfd);
            } catch (...) {
            }
            ::close(cfd);
            if (active_conns_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(conn_mu_);
                conn_cv_.notify_all();
            }
        }).detach();
    }

    // Wait briefly for in-flight requests to finish cleanly
    std::unique_lock<std::mutex> lk(conn_mu_);
    conn_cv_.wait_for(lk, std::chrono::seconds(5), [this]() {
        return active_conns_.load(std::memory_order_acquire) == 0;
    });
}

void HttpServer::stop() {
    running_.store(false, std::memory_order_release);
    int sfd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
    if (sfd >= 0) {
        ::shutdown(sfd, SHUT_RDWR);
        ::close(sfd);
    }
}

ApiTelemetry HttpServer::telemetry() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return telemetry_;
}

int HttpServer::effective_max_context() const {
    if (cb_.runtime_info_fn) {
        int r = cb_.runtime_info_fn().max_context;
        if (r > 0) return r;
    }
    return cfg_.max_context;
}

bool HttpServer::is_known_model_id(std::string_view id) const {
    if (id == cfg_.model_id) return true;
    for (const auto& a : cfg_.model_aliases) {
        if (id == a) return true;
    }
    return false;
}

void HttpServer::record_telemetry(bool stream,
                                  size_t prompt_toks,
                                  const GenerateOutput& out,
                                  double prefill_ms,
                                  double decode_ms,
                                  double ttft_ms) {
    RuntimeInfo ri{};
    if (cb_.runtime_info_fn) ri = cb_.runtime_info_fn();
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++telemetry_.requests_total;
    if (stream) ++telemetry_.requests_streaming;
    telemetry_.prompt_tokens_total += prompt_toks;
    telemetry_.completion_tokens_total += out.generated_ids.size();
    telemetry_.total_steps += static_cast<uint64_t>(std::max(0, out.stats.total_steps));
    telemetry_.total_accepted_draft += static_cast<uint64_t>(std::max(0, out.stats.total_accepted_draft));
    telemetry_.total_prefill_ms += prefill_ms;
    telemetry_.total_decode_ms += decode_ms;
    telemetry_.total_ttft_ms += ttft_ms;
    telemetry_.peak_gpu_used_gib = std::max(telemetry_.peak_gpu_used_gib, ri.gpu_used_gib);
    telemetry_.peak_host_rss_gib = std::max(telemetry_.peak_host_rss_gib, ri.host_rss_gib);
}

std::string HttpServer::build_health_json() {
    RuntimeInfo ri{};
    if (cb_.runtime_info_fn) ri = cb_.runtime_info_fn();
    PrefixCacheStats pcs{};
    if (prefix_cache_) pcs = prefix_cache_->stats();

    std::ostringstream oss;
    oss << "{"
        << "\"status\":\"ok\","
        << "\"model\":" << json_escape(cfg_.model_id) << ","
        << "\"speculative\":" << (ri.has_drafter && cfg_.default_speculative ? "true" : "false") << ","
        << "\"vision_enabled\":" << (cfg_.vision_enabled ? "true" : "false") << ","
        << "\"default_effort\":" << json_escape(cfg_.default_effort) << ","
        << "\"kv_mode\":" << json_escape(ri.kv_mode) << ","
        << "\"max_context\":" << (ri.max_context > 0 ? ri.max_context : cfg_.max_context) << ","
        << "\"vram_cap\":" << ri.vram_cap << ","
        << "\"kv_vram_gib\":" << ri.kv_vram_gib << ","
        << "\"kv_host_pinned_gib\":" << ri.kv_host_pinned_gib << ","
        << "\"gpu_used_gib\":" << ri.gpu_used_gib << ","
        << "\"vram_free_gib\":" << ri.vram_free_gib << ","
        << "\"vram_total_gib\":" << ri.vram_total_gib << ","
        << "\"host_rss_gib\":" << ri.host_rss_gib << ","
        << "\"prefix_cache\":{"
        << "\"enabled\":" << (pcs.enabled ? "true" : "false") << ","
        << "\"max_slots\":" << pcs.max_slots << ","
        << "\"allocated_slots\":" << pcs.allocated_slots << ","
        << "\"active_slots\":" << pcs.active_slots << ","
        << "\"host_gib\":" << (pcs.host_bytes_allocated / 1073741824.0) << ","
        << "\"tier0_hits\":" << pcs.tier0_hits << ","
        << "\"tier1_hits\":" << pcs.tier1_hits << ","
        << "\"tier2_hits\":" << pcs.tier2_hits << ","
        << "\"misses\":" << pcs.misses << ","
        << "\"evictions\":" << pcs.evictions << ","
        << "\"saved_tokens\":" << pcs.total_saved_tokens << ","
        << "\"disk_enabled\":" << (pcs.disk_enabled ? "true" : "false") << ","
        << "\"disk_cache_dir\":" << json_escape(pcs.disk_cache_dir) << ","
        << "\"disk_max_bytes\":" << pcs.disk_max_bytes << ","
        << "\"disk_bytes_used\":" << pcs.disk_bytes_used << ","
        << "\"disk_blocks\":" << pcs.disk_blocks << ","
        << "\"disk_anchors\":" << pcs.disk_anchors << ","
        << "\"disk_evictions\":" << pcs.disk_evictions
        << "}}";
    return oss.str();
}

std::string HttpServer::build_metrics_json() {
    RuntimeInfo ri{};
    if (cb_.runtime_info_fn) ri = cb_.runtime_info_fn();
    PrefixCacheStats pcs{};
    if (prefix_cache_) pcs = prefix_cache_->stats();
    ApiTelemetry tel = telemetry();

    const uint64_t total_hits = pcs.tier0_hits + pcs.tier1_hits + pcs.tier2_hits;
    const uint64_t total_lookups = total_hits + pcs.misses;
    const double req_hit_pct = total_lookups > 0 ? (100.0 * total_hits / total_lookups) : 0.0;
    const double tok_hit_pct = pcs.total_prompt_tokens > 0
                                   ? (100.0 * pcs.total_saved_tokens / pcs.total_prompt_tokens)
                                   : 0.0;
    const double avg_prefill_tps = tel.total_prefill_ms > 0.0
                                       ? (1000.0 * tel.prompt_tokens_total / tel.total_prefill_ms)
                                       : 0.0;
    const double avg_decode_tps = tel.total_decode_ms > 0.0
                                      ? (1000.0 * tel.completion_tokens_total / tel.total_decode_ms)
                                      : 0.0;
    const double mean_accept_tau = tel.total_steps > 0
                                       ? (static_cast<double>(tel.completion_tokens_total) / tel.total_steps)
                                       : 0.0;
    const double avg_ttft_ms = tel.requests_total > 0 ? (tel.total_ttft_ms / tel.requests_total) : 0.0;
    const double avg_tier1_ms = pcs.tier1_hits > 0 ? (pcs.total_tier1_restore_ms / pcs.tier1_hits) : 0.0;
    const double avg_tier2_ms = pcs.tier2_hits > 0 ? (pcs.total_tier2_restore_ms / pcs.tier2_hits) : 0.0;
    const uint64_t restores = pcs.tier1_hits + pcs.tier2_hits;
    const double avg_restore_ms = restores > 0
                                      ? ((pcs.total_tier1_restore_ms + pcs.total_tier2_restore_ms) / restores)
                                      : 0.0;
    const double avg_save_ms = pcs.save_count > 0 ? (pcs.total_save_ms / pcs.save_count) : 0.0;
    const double avg_disk_save_ms = pcs.disk_save_count > 0 ? (pcs.total_disk_save_ms / pcs.disk_save_count) : 0.0;
    const double avg_vision_ms = ri.vision_encodes > 0 ? (ri.vision_total_encode_ms / ri.vision_encodes) : 0.0;

    std::ostringstream oss;
    oss << "{"
        << "\"requests_total\":" << tel.requests_total << ","
        << "\"requests_streaming\":" << tel.requests_streaming << ","
        << "\"prompt_tokens_total\":" << tel.prompt_tokens_total << ","
        << "\"completion_tokens_total\":" << tel.completion_tokens_total << ","
        << "\"avg_ttft_ms\":" << avg_ttft_ms << ","
        << "\"avg_prefill_tok_s\":" << avg_prefill_tps << ","
        << "\"avg_decode_tok_s\":" << avg_decode_tps << ","
        << "\"engine\":{"
        << "\"model\":" << json_escape(cfg_.model_id) << ","
        << "\"kv_mode\":" << json_escape(ri.kv_mode) << ","
        << "\"max_context\":" << (ri.max_context > 0 ? ri.max_context : cfg_.max_context) << ","
        << "\"max_output_tokens\":" << cfg_.max_output_tokens << ","
        << "\"default_effort\":" << json_escape(cfg_.default_effort) << ","
        << "\"vision_enabled\":" << (cfg_.vision_enabled ? "true" : "false") << ","
        << "\"dflash2_enabled\":" << (ri.has_drafter && cfg_.default_speculative ? "true" : "false") << ","
        << "\"dflash2_steps\":" << tel.total_steps << ","
        << "\"dflash2_accepted_draft\":" << tel.total_accepted_draft << ","
        << "\"dflash2_mean_accept_len\":" << mean_accept_tau << ","
        << "\"gpu_used_gib\":" << ri.gpu_used_gib << ","
        << "\"peak_gpu_used_gib\":" << std::max(tel.peak_gpu_used_gib, ri.gpu_used_gib) << ","
        << "\"vram_free_gib\":" << ri.vram_free_gib << ","
        << "\"vram_total_gib\":" << ri.vram_total_gib << ","
        << "\"kv_vram_gib\":" << ri.kv_vram_gib << ","
        << "\"kv_host_pinned_gib\":" << ri.kv_host_pinned_gib << ","
        << "\"host_rss_gib\":" << ri.host_rss_gib << ","
        << "\"peak_host_rss_gib\":" << std::max(tel.peak_host_rss_gib, ri.host_rss_gib)
        << "},"
        << "\"vision\":{"
        << "\"enabled\":" << (cfg_.vision_enabled ? "true" : "false") << ","
        << "\"ready\":" << (ri.vision_ready ? "true" : "false") << ","
        << "\"encode_count\":" << ri.vision_encodes << ","
        << "\"total_encode_ms\":" << ri.vision_total_encode_ms << ","
        << "\"avg_encode_ms\":" << avg_vision_ms << ","
        << "\"cache_hits\":" << ri.vision_cache_hits << ","
        << "\"cache_entries\":" << ri.vision_cache_entries
        << "},"
        << "\"prefix_cache\":{"
        << "\"enabled\":" << (pcs.enabled ? "true" : "false") << ","
        << "\"max_slots\":" << pcs.max_slots << ","
        << "\"allocated_slots\":" << pcs.allocated_slots << ","
        << "\"active_slots\":" << pcs.active_slots << ","
        << "\"host_gib\":" << (pcs.host_bytes_allocated / 1073741824.0) << ","
        << "\"tier0_hits\":" << pcs.tier0_hits << ","
        << "\"tier1_hits\":" << pcs.tier1_hits << ","
        << "\"tier2_hits\":" << pcs.tier2_hits << ","
        << "\"prefix_hits\":" << total_hits << ","
        << "\"misses\":" << pcs.misses << ","
        << "\"total_requests\":" << total_lookups << ","
        << "\"request_hit_rate_pct\":" << req_hit_pct << ","
        << "\"evictions\":" << pcs.evictions << ","
        << "\"saved_tokens\":" << pcs.total_saved_tokens << ","
        << "\"total_cached_tokens\":" << pcs.total_saved_tokens << ","
        << "\"total_prompt_tokens\":" << pcs.total_prompt_tokens << ","
        << "\"token_hit_rate_pct\":" << tok_hit_pct << ","
        << "\"disk_enabled\":" << (pcs.disk_enabled ? "true" : "false") << ","
        << "\"disk_cache_dir\":" << json_escape(pcs.disk_cache_dir) << ","
        << "\"disk_blocks\":" << pcs.disk_blocks << ","
        << "\"disk_anchors\":" << pcs.disk_anchors << ","
        << "\"disk_bytes_used\":" << pcs.disk_bytes_used << ","
        << "\"disk_bytes_max\":" << pcs.disk_max_bytes << ","
        << "\"disk_evictions\":" << pcs.disk_evictions << ","
        << "\"disk_blocks_written\":" << pcs.disk_blocks_written << ","
        << "\"disk_blocks_skipped\":" << pcs.disk_blocks_skipped << ","
        << "\"avg_restore_ms\":" << avg_restore_ms << ","
        << "\"avg_tier1_restore_ms\":" << avg_tier1_ms << ","
        << "\"avg_tier2_restore_ms\":" << avg_tier2_ms << ","
        << "\"avg_save_ms\":" << avg_save_ms << ","
        << "\"avg_disk_save_ms\":" << avg_disk_save_ms
        << "}}";
    return oss.str();
}

std::string HttpServer::build_model_card_json(const std::string& model_id, int64_t created_ts) {
    const int ctx = effective_max_context();
    const int max_out = cfg_.max_output_tokens;
    const int max_in = std::max(0, ctx - max_out);

    JsonValue mods = JsonValue::make_array();
    mods.push_back(JsonValue::make_string("text"));
    if (cfg_.vision_enabled) mods.push_back(JsonValue::make_string("image"));

    JsonValue out_mods = JsonValue::make_array();
    out_mods.push_back(JsonValue::make_string("text"));

    JsonValue efforts = JsonValue::make_array();
    for (const char* e : {"low", "medium", "high", "xhigh"}) {
        efforts.push_back(JsonValue::make_string(e));
    }

    JsonValue caps = JsonValue::make_object();
    caps.set_field("vision", cfg_.vision_enabled);
    caps.set_field("tools", true);
    caps.set_field("reasoning", true);
    caps.set_field("streaming", true);

    JsonValue limits = JsonValue::make_object();
    limits.set_field("max_input_tokens", max_in);
    limits.set_field("max_output_tokens", max_out);
    limits.set_field("context_window", ctx);

    JsonValue arch = JsonValue::make_object();
    arch.set_field("modality", cfg_.vision_enabled ? "text+image->text" : "text->text");
    arch.set_field("input_modalities", mods);
    arch.set_field("output_modalities", out_mods);

    JsonValue endpoints = JsonValue::make_array();
    for (const char* ep : {"openai", "openai-completions", "openai-responses", "anthropic"}) {
        endpoints.push_back(JsonValue::make_string(ep));
    }

    JsonValue m = JsonValue::make_object();
    m.set_field("id", model_id);
    m.set_field("object", "model");
    m.set_field("created", created_ts);
    m.set_field("owned_by", "glimmer-hip");
    m.set_field("name", model_id);
    m.set_field("max_model_len", ctx);
    m.set_field("context_length", ctx);
    m.set_field("context_window", ctx);
    m.set_field("max_output_tokens", max_out);
    m.set_field("vision_enabled", cfg_.vision_enabled);
    m.set_field("input_modalities", mods);
    m.set_field("output_modalities", out_mods);
    m.set_field("architecture", std::move(arch));
    m.set_field("limits", std::move(limits));
    m.set_field("capabilities", std::move(caps));
    m.set_field("reasoning", true);
    m.set_field("reasoning_effort_levels", efforts);
    m.set_field("supported_efforts", efforts);
    m.set_field("supported_reasoning_levels", std::move(efforts));
    m.set_field("default_effort", cfg_.default_effort);
    m.set_field("supported_endpoint_types", std::move(endpoints));
    return dump_json(m);
}

std::string HttpServer::run_compaction_summary(const std::vector<ConversationItem>& items,
                                               const std::string& instructions,
                                               const std::string& effort,
                                               bool use_prefix_cache,
                                               bool use_spec,
                                               size_t& out_in_tokens,
                                               size_t& out_out_tokens) {
    out_in_tokens = 0;
    out_out_tokens = 0;
    std::string transcript = build_transcript_from_items(items);
    if (transcript.empty()) return "";

    std::string sys_text =
        "You are a lossless context compaction assistant. Summarize the conversation concisely while "
        "preserving every exact identifier, code, token, key, file path, number, URL, and decision verbatim.";
    if (!instructions.empty() && instructions.size() <= 1200) {
        sys_text += "\nAdditional instructions: " + instructions;
    }

    JsonValue msgs = JsonValue::make_array();
    JsonValue sm = JsonValue::make_object();
    sm.set_field("role", "system");
    sm.set_field("content", sys_text);
    msgs.push_back(std::move(sm));
    JsonValue um = JsonValue::make_object();
    um.set_field("role", "user");
    um.set_field("content", "Compact this conversation:\n\n" + transcript);
    msgs.push_back(std::move(um));

    ChatTemplateOptions topts;
    topts.reasoning_effort = effort.empty() ? "low" : effort;
    std::string prompt = render_chat_template(msgs, nullptr, nullptr, topts);
    std::vector<int32_t> pids = tokenizer_.encode(prompt, /*add_bos=*/false, /*parse_special=*/true);
    out_in_tokens = pids.size();

    const int max_ctx = effective_max_context();
    if (!cb_.generate_fn || static_cast<int>(pids.size()) + 16 > max_ctx) {
        std::string summary = extractive_compact_summary(items, instructions);
        out_out_tokens = tokenizer_.encode(summary, false, false).size();
        return summary;
    }

    GenerateRequest greq;
    greq.prompt_ids = std::move(pids);
    greq.max_new_tokens = std::min(1024, max_ctx - static_cast<int>(out_in_tokens) - 1);
    greq.sampling.temperature = 0.0f;
    greq.use_speculative = use_spec;
    greq.use_prefix_cache = use_prefix_cache;
    greq.stop_token_ids = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};
    greq.endpoint = "compact";
    greq.reasoning_effort = topts.reasoning_effort;

    std::string content_acc;
    AtemStreamParser parser(tokenizer_, true, nullptr);
    GenerateOutput gout;
    try {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        gout = cb_.generate_fn(greq);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-serve] compaction generate_fn error: %s\n", e.what());
        std::string summary = extractive_compact_summary(items, instructions);
        out_out_tokens = tokenizer_.encode(summary, false, false).size();
        return summary;
    }
    for (int32_t tid : gout.generated_ids) {
        std::vector<AtemEvent> evs;
        (void)parser.feed_token(tid, evs);
        for (const auto& ev : evs) {
            if (ev.kind == AtemEvent::Kind::ContentDelta) content_acc += ev.text;
        }
    }
    std::vector<AtemEvent> tail;
    parser.finish(tail);
    for (const auto& ev : tail) {
        if (ev.kind == AtemEvent::Kind::ContentDelta) content_acc += ev.text;
    }
    std::string summary = trim_ws(content_acc);
    if (summary.empty()) summary = extractive_compact_summary(items, instructions);
    out_out_tokens = gout.generated_ids.size();
    return summary;
}

// ============================================================================
// Request Dispatcher
// ============================================================================

void HttpServer::handle_connection(int cli) {
    struct timeval tv{};
    tv.tv_sec = cfg_.socket_timeout_sec;
    setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
    std::string io_buf;

    while (running_.load(std::memory_order_acquire)) try {
        HttpRequest req;
        int err_status = 0;
        std::string err_msg;
        if (!read_http_request(cli, io_buf, cfg_.max_body_bytes, cfg_.socket_timeout_sec,
                               running_, req, err_status, err_msg)) {
            if (err_status == 413) {
                (void)send_openai_error(cli, 413, "Payload Too Large", err_msg,
                                        "invalid_request_error", "request_too_large", false);
            } else if (err_status == 431) {
                (void)send_openai_error(cli, 431, "Request Header Fields Too Large", err_msg,
                                        "invalid_request_error", "invalid_request", false);
            } else if (err_status == 400) {
                (void)send_openai_error(cli, 400, "Bad Request", err_msg,
                                        "invalid_request_error", "invalid_request", false);
            }
            break;
        }

        const std::string& path = req.path;
        const auto query = parse_query_params(req.query);
        const bool is_anthropic_route = (path == "/v1/messages" || path == "/v1/messages/count_tokens");

        if (req.method == "OPTIONS") {
            if (!send_http_response(cli, 204, "No Content", "text/plain", "", req.keep_alive)) break;
            if (!req.keep_alive) break;
            continue;
        }

        // --------------------------------------------------------------------
        // 1. System, Telemetry & Model Discovery
        // --------------------------------------------------------------------
        if (req.method == "GET" && (path == "/health" || path == "/v1/health")) {
            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                    build_health_json(), req.keep_alive)) break;
        } else if (req.method == "GET" && path == "/v1/metrics") {
            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                    build_metrics_json(), req.keep_alive)) break;
        } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::string body = "{\"object\":\"list\",\"data\":[";
            body += build_model_card_json(cfg_.model_id, created_ts);
            for (const auto& alias : cfg_.model_aliases) {
                if (alias != cfg_.model_id) {
                    body += ",";
                    body += build_model_card_json(alias, created_ts);
                }
            }
            body += "]}";
            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8", body, req.keep_alive)) break;
        } else if (req.method == "GET" &&
                   (path.rfind("/v1/models/", 0) == 0 || path.rfind("/models/", 0) == 0)) {
            const size_t prefix_len = (path.rfind("/v1/models/", 0) == 0) ? 11 : 8;
            const std::string req_mid = url_decode(std::string_view(path).substr(prefix_len));
            if (!is_known_model_id(req_mid)) {
                if (!send_openai_error(cli, 404, "Not Found",
                                       "The model '" + req_mid + "' does not exist",
                                       "invalid_request_error", "model_not_found", req.keep_alive)) break;
            } else {
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        build_model_card_json(req_mid, created_ts), req.keep_alive)) break;
            }
        } else if (req.method == "POST" && path == "/admin/reconfigure") {
            try {
                JsonValue j = JsonParser::parse(req.body.empty() ? "{}" : req.body, false);
                RuntimeInfo cur = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};
                std::string mode_str = get_string(j, "kv_mode", cur.kv_mode);
                int max_ctx = static_cast<int>(get_int(j, "max_context", cur.max_context > 0 ? cur.max_context : cfg_.max_context));
                int vram_cap = static_cast<int>(get_int(j, "vram_cap", 0));
                std::string rerr;
                bool ok = true;
                {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    if (cb_.reconfigure_fn) ok = cb_.reconfigure_fn(mode_str, max_ctx, vram_cap, rerr);
                    if (ok && prefix_cache_) prefix_cache_->clear();
                }
                if (!ok) {
                    if (!send_openai_error(cli, 400, "Bad Request", rerr.empty() ? "reconfigure failed" : rerr,
                                           "invalid_request_error", "invalid_request", req.keep_alive)) break;
                } else {
                    if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                            build_health_json(), req.keep_alive)) break;
                }
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // 2a. OpenAI Base Completions (POST /v1/completions)
        // --------------------------------------------------------------------
        else if (req.method == "POST" && path == "/v1/completions") {
            JsonValue body;
            try {
                body = JsonParser::parse(req.body.empty() ? "{}" : req.body, /*forbid_duplicate_keys=*/false);
                if (!body.is_object()) throw std::runtime_error("Body must be a JSON object");
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(),
                                       "invalid_request_error", "invalid_json", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            std::vector<int32_t> prompt_ids;
            std::string echo_prompt_text;
            const JsonValue* pv = body.find("prompt");
            if (!pv || pv->is_null()) {
                if (!send_openai_error(cli, 400, "Bad Request", "Missing required field 'prompt'",
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }
            if (pv->is_string()) {
                echo_prompt_text = pv->as_string();
                prompt_ids = tokenizer_.encode(echo_prompt_text, /*add_bos=*/false, /*parse_special=*/true);
            } else if (pv->is_array() && !pv->empty()) {
                if (pv->as_array()[0].is_int()) {
                    prompt_ids.reserve(pv->as_array().size());
                    bool bad = false;
                    for (const auto& elem : pv->as_array()) {
                        if (!elem.is_int() || elem.as_int() < 0 || elem.as_int() >= tokenizer_.vocab_size()) {
                            bad = true;
                            break;
                        }
                        prompt_ids.push_back(static_cast<int32_t>(elem.as_int()));
                    }
                    if (bad) {
                        if (!send_openai_error(cli, 400, "Bad Request", "Invalid token ID in 'prompt' array",
                                               "invalid_request_error", "invalid_request", req.keep_alive)) break;
                        if (!req.keep_alive) break;
                        continue;
                    }
                    echo_prompt_text = tokenizer_.decode(prompt_ids, /*skip_special_tokens=*/false);
                } else if (pv->as_array()[0].is_string()) {
                    echo_prompt_text = pv->as_array()[0].as_string();
                    prompt_ids = tokenizer_.encode(echo_prompt_text, /*add_bos=*/false, /*parse_special=*/true);
                } else {
                    if (!send_openai_error(cli, 400, "Bad Request", "Unsupported 'prompt' array element type",
                                           "invalid_request_error", "invalid_request", req.keep_alive)) break;
                    if (!req.keep_alive) break;
                    continue;
                }
            } else {
                if (!send_openai_error(cli, 400, "Bad Request", "'prompt' must be a non-empty string or array",
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            if (prompt_ids.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request", "Prompt cannot be empty",
                                       "invalid_request_error", "empty_prompt", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context();
            if (static_cast<int>(prompt_ids.size()) + 1 >= max_ctx) {
                std::string msg = "This model's maximum context length is " + std::to_string(max_ctx) +
                                  " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                                  " tokens. Please reduce the length of the messages.";
                if (!send_openai_error(cli, 400, "Bad Request", msg,
                                       "invalid_request_error", "context_length_exceeded", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            int max_tokens = static_cast<int>(get_int(body, "max_tokens", 256));
            max_tokens = std::clamp(max_tokens, 1, std::min(cfg_.max_output_tokens, max_ctx - static_cast<int>(prompt_ids.size()) - 1));
            const bool stream = get_bool(body, "stream", false);
            const bool echo = get_bool(body, "echo", false);
            bool stream_include_usage = true;
            if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
                stream_include_usage = get_bool(*so, "include_usage", true);
            }
            std::vector<std::string> stop_seqs;
            parse_stop_sequences(body.find("stop"), stop_seqs);

            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string cmpl_id = make_id("cmpl-glimmer-", req_id);
            const std::string resp_model = get_string(body, "model", cfg_.model_id);
            RuntimeInfo ri = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};

            GenerateRequest greq;
            greq.prompt_ids = prompt_ids;
            greq.max_new_tokens = max_tokens;
            parse_sampling_fields(body, greq.sampling,
                                  static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
            greq.use_speculative = parse_use_speculative(body, cfg_.default_speculative, ri.has_drafter);
            greq.use_prefix_cache = parse_use_prefix_cache(body, cfg_.default_prefix_cache);
            greq.stop_token_ids = {BpeTokenizer::kEosId, BpeTokenizer::kEotId};
            greq.should_abort = [this, cli]() { return !running_.load(std::memory_order_relaxed) || is_client_disconnected(cli); };
            greq.endpoint = "completions";

            StopFilter sf;
            sf.seqs = stop_seqs;
            BpeTokenizer::Utf8StreamDecoder utf8_dec;

            if (stream) {
                if (!send_sse_headers(cli, req.keep_alive)) break;
                bool client_ok = true;
                auto t0 = std::chrono::steady_clock::now();
                bool got_first = false;
                double ttft_ms = 0.0;

                if (echo && !echo_prompt_text.empty()) {
                    std::string chunk =
                        "data: {\"id\":" + json_escape(cmpl_id) + ",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                        ",\"choices\":[{\"index\":0,\"text\":" + json_escape(echo_prompt_text) +
                        ",\"finish_reason\":null}]}\n\n";
                    client_ok = send_http_chunk(cli, chunk);
                }

                greq.on_token = [&](int32_t tid) -> bool {
                    if (!client_ok || sf.stopped) return false;
                    if (!got_first) {
                        got_first = true;
                        ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                    if (tid == BpeTokenizer::kEosId || tid == BpeTokenizer::kEotId) return false;
                    std::string raw = tokenizer_.decode_token_bytes(tid, /*skip_special_tokens=*/true);
                    std::string piece = utf8_dec.push(raw);
                    if (!piece.empty()) {
                        std::string safe = sf.push(piece);
                        if (!safe.empty()) {
                            std::string chunk =
                                "data: {\"id\":" + json_escape(cmpl_id) + ",\"object\":\"text_completion\",\"created\":" +
                                std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                                ",\"choices\":[{\"index\":0,\"text\":" + json_escape(safe) +
                                ",\"finish_reason\":null}]}\n\n";
                            client_ok = send_http_chunk(cli, chunk);
                        }
                    }
                    return client_ok && !sf.stopped;
                };

                GenerateOutput gout;
                bool gen_failed = false;
                std::string gen_err;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                } catch (const std::exception& e) {
                    gen_failed = true;
                    gen_err = e.what();
                    std::fprintf(stderr, "[glimmer-serve] /v1/completions stream error: %s\n", e.what());
                }
                if (gen_failed) {
                    std::string ev = "data: {\"error\":{\"message\":" + json_escape(gen_err) +
                                     ",\"type\":\"server_error\",\"code\":\"internal_error\"}}\n\ndata: [DONE]\n\n";
                    (void)send_http_chunk(cli, ev);
                    (void)send_http_chunk_end(cli);
                    break;
                }
                double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!got_first) ttft_ms = total_ms;
                record_telemetry(true, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, ttft_ms);

                if (client_ok && !gout.stats.aborted) {
                    std::string tail = sf.push(utf8_dec.flush()) + sf.flush();
                    if (!tail.empty()) {
                        std::string chunk =
                            "data: {\"id\":" + json_escape(cmpl_id) + ",\"object\":\"text_completion\",\"created\":" +
                            std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                            ",\"choices\":[{\"index\":0,\"text\":" + json_escape(tail) +
                            ",\"finish_reason\":null}]}\n\n";
                        client_ok = send_http_chunk(cli, chunk);
                    }
                }
                if (client_ok && !gout.stats.aborted) {
                    std::string fin_reason = (!sf.stopped && static_cast<int>(gout.generated_ids.size()) >= max_tokens)
                                                 ? "length" : "stop";
                    std::ostringstream fin;
                    fin << "data: {\"id\":" << json_escape(cmpl_id)
                        << ",\"object\":\"text_completion\",\"created\":" << created_ts
                        << ",\"model\":" << json_escape(resp_model)
                        << ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" << json_escape(fin_reason) << "}]";
                    if (stream_include_usage) {
                        fin << ",\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                            << ",\"completion_tokens\":" << gout.generated_ids.size()
                            << ",\"total_tokens\":" << (prompt_ids.size() + gout.generated_ids.size())
                            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gout.stats.cached_tokens << "}}";
                    }
                    fin << ",\"timings\":" << build_openai_timings_json(total_ms, gout.stats) << "}\n\n"
                        << "data: [DONE]\n\n";
                    if (!send_http_chunk(cli, fin.str()) || !send_http_chunk_end(cli)) break;
                } else {
                    break;
                }
            } else {
                auto t0 = std::chrono::steady_clock::now();
                std::string text_acc = echo ? echo_prompt_text : "";
                greq.on_token = [&](int32_t tid) -> bool {
                    if (tid == BpeTokenizer::kEosId || tid == BpeTokenizer::kEotId) return false;
                    std::string piece = utf8_dec.push(tokenizer_.decode_token_bytes(tid, /*skip_special_tokens=*/true));
                    if (!piece.empty()) text_acc += sf.push(piece);
                    return !sf.stopped;
                };
                GenerateOutput gout;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[glimmer-serve] /v1/completions error: %s\n", e.what());
                    (void)send_openai_error(cli, 500, "Internal Server Error", e.what(),
                                            "server_error", "internal_error", false);
                    break;
                }
                if (gout.stats.aborted) break;
                text_acc += sf.push(utf8_dec.flush()) + sf.flush();
                double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                record_telemetry(false, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, total_ms);

                std::string fin_reason = (!sf.stopped && static_cast<int>(gout.generated_ids.size()) >= max_tokens)
                                             ? "length" : "stop";
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(cmpl_id)
                    << ",\"object\":\"text_completion\",\"created\":" << created_ts
                    << ",\"model\":" << json_escape(resp_model)
                    << ",\"choices\":[{\"text\":" << json_escape(text_acc)
                    << ",\"index\":0,\"logprobs\":null,\"finish_reason\":" << json_escape(fin_reason) << "}],"
                    << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                    << ",\"completion_tokens\":" << gout.generated_ids.size()
                    << ",\"total_tokens\":" << (prompt_ids.size() + gout.generated_ids.size())
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gout.stats.cached_tokens << "}},"
                    << "\"timings\":" << build_openai_timings_json(total_ms, gout.stats) << "}";
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        oss.str(), req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // 2b. OpenAI Chat Completions (POST /v1/chat/completions)
        // --------------------------------------------------------------------
        else if (req.method == "POST" && path == "/v1/chat/completions") {
            JsonValue body;
            try {
                body = JsonParser::parse(req.body.empty() ? "{}" : req.body, /*forbid_duplicate_keys=*/false);
                if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array()) {
                    throw std::invalid_argument("Missing required field 'messages' (array)");
                }
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            // Modality validation (image vs --no-vision, video always rejected)
            std::string mod_err;
            for (const auto& m : body.at("messages").as_array()) {
                if (m.is_object() && m.contains("content")) {
                    if (!validate_openai_content_modalities(m.at("content"), cfg_.vision_enabled, mod_err)) break;
                }
            }
            if (!mod_err.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request", mod_err,
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            ChatTemplateOptions topts;
            topts.reasoning_effort = resolve_request_effort(body, cfg_.default_effort, /*anthropic_route=*/false);

            JsonValue tools_arr = normalize_openai_tools(body.find("tools"));
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools_arr, tool_choice_mode);
            const JsonValue* tools_ptr = tools_arr.empty() ? nullptr : &tools_arr;
            const bool parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);

            const JsonValue* resp_fmt = (body.contains("response_format") && body.at("response_format").is_object())
                                            ? &body.at("response_format") : nullptr;

            int max_tokens = 4096;
            if (const JsonValue* mv = body.find("max_completion_tokens"); mv && mv->is_int()) {
                max_tokens = static_cast<int>(mv->as_int());
            } else if (const JsonValue* mv2 = body.find("max_tokens"); mv2 && mv2->is_int()) {
                max_tokens = static_cast<int>(mv2->as_int());
            }
            const bool stream = get_bool(body, "stream", false);
            bool stream_include_usage = true;
            if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
                stream_include_usage = get_bool(*so, "include_usage", true);
            }
            std::vector<std::string> stop_seqs;
            parse_stop_sequences(body.find("stop"), stop_seqs);

            const bool use_pc = parse_use_prefix_cache(body, cfg_.default_prefix_cache);
            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string comp_id = make_id("chatcmpl-glimmer-", req_id);
            const std::string resp_model = get_string(body, "model", cfg_.model_id);
            RuntimeInfo ri = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};

            std::vector<int32_t> prompt_ids;
            std::vector<PendingImageInput> pending_images;
            std::string pinned_date;
            try {
                PrefixCache* pc_for_date = (use_pc && prefix_cache_ && prefix_cache_->enabled()) ? prefix_cache_ : nullptr;
                {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    pinned_date = resolve_session_pinned_date(
                        body.at("messages"), tools_ptr, resp_fmt, topts, tokenizer_, pc_for_date);
                }
                topts.current_date = pinned_date;
                std::string prompt = render_chat_template(body.at("messages"), tools_ptr, resp_fmt, topts);
                std::vector<int32_t> raw_ids = tokenizer_.encode(prompt, /*add_bos=*/false, /*parse_special=*/true);
                std::string mm_err;
                if (!expand_multimodal_tokens(body.at("messages"), raw_ids, 0, cfg_.vision_enabled,
                                              prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                    throw std::invalid_argument(mm_err);
                }
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context();
            if (static_cast<int>(prompt_ids.size()) + 1 >= max_ctx) {
                std::string msg = "This model's maximum context length is " + std::to_string(max_ctx) +
                                  " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                                  " tokens. Please reduce the length of the messages.";
                if (!send_openai_error(cli, 400, "Bad Request", msg,
                                       "invalid_request_error", "context_length_exceeded", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }
            max_tokens = std::clamp(max_tokens, 1, std::min(cfg_.max_output_tokens, max_ctx - static_cast<int>(prompt_ids.size()) - 1));

            AtemStreamParser parser(tokenizer_, /*prompt_started_assistant=*/true, tools_ptr,
                                    "call_glimmer_" + std::to_string(req_id) + "_");
            StopFilter sf;
            sf.seqs = stop_seqs;

            GenerateRequest greq;
            greq.prompt_ids = prompt_ids;
            greq.images = std::move(pending_images);
            greq.max_new_tokens = max_tokens;
            parse_sampling_fields(body, greq.sampling,
                                  static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
            greq.use_speculative = parse_use_speculative(body, cfg_.default_speculative, ri.has_drafter);
            greq.use_prefix_cache = use_pc;
            greq.stop_token_ids = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};
            greq.should_abort = [this, cli]() { return !running_.load(std::memory_order_relaxed) || is_client_disconnected(cli); };
            greq.endpoint = "chat";
            greq.reasoning_effort = topts.reasoning_effort;

            if (stream) {
                if (!send_sse_headers(cli, req.keep_alive)) break;
                bool client_ok = true;
                bool got_first = false;
                double ttft_ms = 0.0;
                int tc_idx = 0;
                auto t0 = std::chrono::steady_clock::now();

                std::string init_chunk =
                    "data: {\"id\":" + json_escape(comp_id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                    ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                client_ok = send_http_chunk(cli, init_chunk);

                auto emit_events = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (!client_ok) return;
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta && !ev.text.empty()) {
                            std::string esc = json_escape(ev.text);
                            std::string chunk =
                                "data: {\"id\":" + json_escape(comp_id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                                ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" + esc +
                                ",\"reasoning\":" + esc + "},\"finish_reason\":null}]}\n\n";
                            client_ok = send_http_chunk(cli, chunk);
                        } else if (ev.kind == AtemEvent::Kind::ContentDelta && !ev.text.empty()) {
                            std::string safe = sf.push(ev.text);
                            if (!safe.empty()) {
                                std::string chunk =
                                    "data: {\"id\":" + json_escape(comp_id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                                    std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                                    ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_escape(safe) +
                                    "},\"finish_reason\":null}]}\n\n";
                                client_ok = send_http_chunk(cli, chunk);
                            }
                        } else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            if (!parallel_tool_calls && tc_idx >= 1) continue;
                            std::string chunk =
                                "data: {\"id\":" + json_escape(comp_id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                                ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                                std::to_string(tc_idx++) + ",\"id\":" + json_escape(ev.tool_call.id) +
                                ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(ev.tool_call.name) +
                                ",\"arguments\":" + json_escape(ev.tool_call.arguments_json) +
                                "}}]},\"finish_reason\":null}]}\n\n";
                            client_ok = send_http_chunk(cli, chunk);
                        }
                    }
                };

                greq.on_token = [&](int32_t tok) -> bool {
                    if (!client_ok || sf.stopped) return false;
                    if (!got_first) {
                        got_first = true;
                        ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    emit_events(evs);
                    return client_ok && !hit_stop && !sf.stopped;
                };

                GenerateOutput gout;
                bool gen_failed = false;
                std::string gen_err;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                    if (!gout.stats.aborted && use_pc && prefix_cache_ && prefix_cache_->enabled()) {
                        std::vector<int32_t> full_toks = prompt_ids;
                        full_toks.insert(full_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                        prefix_cache_->register_token_sequence(comp_id, std::move(full_toks),
                                                               static_cast<int>(prompt_ids.size()), pinned_date);
                    }
                } catch (const std::exception& e) {
                    gen_failed = true;
                    gen_err = e.what();
                    std::fprintf(stderr, "[glimmer-serve] /v1/chat/completions stream error: %s\n", e.what());
                }
                if (gen_failed) {
                    std::string ev = "data: {\"error\":{\"message\":" + json_escape(gen_err) +
                                     ",\"type\":\"server_error\",\"code\":\"internal_error\"}}\n\ndata: [DONE]\n\n";
                    (void)send_http_chunk(cli, ev);
                    (void)send_http_chunk_end(cli);
                    break;
                }
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                emit_events(tail);
                std::string flushed = sf.flush();
                if (client_ok && !flushed.empty()) {
                    std::string chunk =
                        "data: {\"id\":" + json_escape(comp_id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created_ts) + ",\"model\":" + json_escape(resp_model) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_escape(flushed) +
                        "},\"finish_reason\":null}]}\n\n";
                    client_ok = send_http_chunk(cli, chunk);
                }
                double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!got_first) ttft_ms = total_ms;
                record_telemetry(true, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, ttft_ms);

                if (client_ok && !gout.stats.aborted) {
                    std::string fin_reason = (tc_idx > 0)
                                                 ? "tool_calls"
                                                 : ((!sf.stopped && static_cast<int>(gout.generated_ids.size()) >= max_tokens) ? "length" : "stop");
                    std::ostringstream fin;
                    fin << "data: {\"id\":" << json_escape(comp_id)
                        << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                        << ",\"model\":" << json_escape(resp_model)
                        << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" << json_escape(fin_reason) << "}]";
                    if (stream_include_usage) {
                        fin << ",\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                            << ",\"completion_tokens\":" << gout.generated_ids.size()
                            << ",\"total_tokens\":" << (prompt_ids.size() + gout.generated_ids.size())
                            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gout.stats.cached_tokens << "}}";
                    }
                    fin << ",\"timings\":" << build_openai_timings_json(total_ms, gout.stats) << "}\n\n"
                        << "data: [DONE]\n\n";
                    if (!send_http_chunk(cli, fin.str()) || !send_http_chunk_end(cli)) break;
                } else {
                    break;
                }
            } else {
                std::string reasoning_acc;
                std::string content_acc;
                std::vector<AtemToolCall> tool_calls_acc;
                auto collect = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta) reasoning_acc += ev.text;
                        else if (ev.kind == AtemEvent::Kind::ContentDelta) content_acc += sf.push(ev.text);
                        else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            if (!parallel_tool_calls && !tool_calls_acc.empty()) continue;
                            tool_calls_acc.push_back(ev.tool_call);
                        }
                    }
                };
                auto t0 = std::chrono::steady_clock::now();
                greq.on_token = [&](int32_t tok) -> bool {
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    collect(evs);
                    return !hit_stop && !sf.stopped;
                };
                GenerateOutput gout;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                    if (!gout.stats.aborted && use_pc && prefix_cache_ && prefix_cache_->enabled()) {
                        std::vector<int32_t> full_toks = prompt_ids;
                        full_toks.insert(full_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                        prefix_cache_->register_token_sequence(comp_id, std::move(full_toks),
                                                               static_cast<int>(prompt_ids.size()), pinned_date);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[glimmer-serve] /v1/chat/completions error: %s\n", e.what());
                    (void)send_openai_error(cli, 500, "Internal Server Error", e.what(),
                                            "server_error", "internal_error", false);
                    break;
                }
                if (gout.stats.aborted) break;
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                collect(tail);
                content_acc += sf.flush();
                double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                record_telemetry(false, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, total_ms);

                std::string fin_reason = !tool_calls_acc.empty()
                                             ? "tool_calls"
                                             : ((!sf.stopped && static_cast<int>(gout.generated_ids.size()) >= max_tokens) ? "length" : "stop");
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(comp_id)
                    << ",\"object\":\"chat.completion\",\"created\":" << created_ts
                    << ",\"model\":" << json_escape(resp_model)
                    << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"";
                if (!content_acc.empty() || tool_calls_acc.empty()) {
                    oss << ",\"content\":" << json_escape(content_acc);
                } else {
                    oss << ",\"content\":null";
                }
                if (!reasoning_acc.empty()) {
                    oss << ",\"reasoning_content\":" << json_escape(reasoning_acc)
                        << ",\"reasoning\":" << json_escape(reasoning_acc);
                }
                if (!tool_calls_acc.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                        if (i > 0) oss << ",";
                        oss << "{\"id\":" << json_escape(tool_calls_acc[i].id)
                            << ",\"type\":\"function\",\"function\":{\"name\":"
                            << json_escape(tool_calls_acc[i].name)
                            << ",\"arguments\":" << json_escape(tool_calls_acc[i].arguments_json) << "}}";
                    }
                    oss << "]";
                }
                oss << "},\"finish_reason\":" << json_escape(fin_reason) << "}],"
                    << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                    << ",\"completion_tokens\":" << gout.generated_ids.size()
                    << ",\"total_tokens\":" << (prompt_ids.size() + gout.generated_ids.size())
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gout.stats.cached_tokens << "}},"
                    << "\"timings\":" << build_openai_timings_json(total_ms, gout.stats) << "}";
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        oss.str(), req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // 3a. OpenAI Responses API (/v1/responses, /input_tokens, /compact)
        // --------------------------------------------------------------------
        else if (req.method == "POST" &&
                 (path == "/v1/responses" ||
                  path == "/v1/responses/input_tokens" ||
                  path == "/v1/responses/compact")) {
            const bool is_input_tokens = (path == "/v1/responses/input_tokens");
            const bool is_compact = (path == "/v1/responses/compact");

            JsonValue body;
            try {
                body = JsonParser::parse(req.body.empty() ? "{}" : req.body, false);
                if (!body.is_object()) throw std::invalid_argument("Body must be a JSON object");
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(),
                                       "invalid_request_error", "invalid_json", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const std::string resp_model = get_string(body, "model", cfg_.model_id);
            const std::string instructions = get_string(body, "instructions");
            const std::string prev_resp_id = get_string(body, "previous_response_id");

            std::string conv_id;
            if (const JsonValue* cv = body.find("conversation")) {
                if (cv->is_string()) conv_id = cv->as_string();
                else if (cv->is_object()) conv_id = get_string(*cv, "id");
            }
            if (!prev_resp_id.empty() && !conv_id.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request",
                                       "previous_response_id and conversation are mutually exclusive",
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            std::vector<ConversationItem> history_items;
            std::optional<StoredResponse> prev_stored;
            if (!prev_resp_id.empty()) {
                prev_stored = conv_store_.get_response(prev_resp_id);
                std::string herr;
                if (!conv_store_.resolve_history_chain(prev_resp_id, history_items, &herr)) {
                    int st = (herr.find("not found") != std::string::npos) ? 404 : 400;
                    if (!send_openai_error(cli, st, st == 404 ? "Not Found" : "Bad Request", herr,
                                           "invalid_request_error", st == 404 ? "not_found" : "invalid_request",
                                           req.keep_alive)) break;
                    if (!req.keep_alive) break;
                    continue;
                }
            } else if (!conv_id.empty()) {
                auto conv = conv_store_.get_conversation(conv_id);
                if (!conv.has_value()) {
                    if (!send_openai_error(cli, 404, "Not Found",
                                           "Conversation not found: " + conv_id,
                                           "invalid_request_error", "not_found", req.keep_alive)) break;
                    if (!req.keep_alive) break;
                    continue;
                }
                history_items = std::move(conv->items);
            }

            std::vector<ConversationItem> input_items;
            std::string item_err;
            if (const JsonValue* iv = body.find("input")) {
                if (iv->is_string()) {
                    ConversationItem ci;
                    ci.type = "message";
                    ci.role = "user";
                    ci.content = iv->as_string();
                    ci.raw_item = JsonValue::make_object();
                    ci.raw_item.set_field("type", "message");
                    ci.raw_item.set_field("role", "user");
                    ci.raw_item.set_field("content", iv->as_string());
                    input_items.push_back(std::move(ci));
                } else if (iv->is_array()) {
                    for (const auto& elem : iv->as_array()) {
                        ConversationItem ci;
                        if (!parse_json_to_conversation_item(elem, conv_store_, conv_id, prev_resp_id, ci, item_err)) {
                            break;
                        }
                        input_items.push_back(std::move(ci));
                    }
                } else if (!iv->is_null()) {
                    item_err = "input must be a string or an array of items";
                }
            }
            if (!item_err.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request", item_err,
                                       "invalid_request_error", "invalid_input", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const std::string effort = resolve_request_effort(body, cfg_.default_effort, /*anthropic_route=*/false);
            const bool use_pc = parse_use_prefix_cache(body, cfg_.default_prefix_cache);
            RuntimeInfo ri = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};
            const bool use_spec = parse_use_speculative(body, cfg_.default_speculative, ri.has_drafter);

            if (is_compact) {
                std::vector<ConversationItem> to_compact = std::move(history_items);
                to_compact.insert(to_compact.end(), input_items.begin(), input_items.end());
                size_t in_tok = 0, out_tok = 0;
                std::string summary = run_compaction_summary(to_compact, instructions, effort,
                                                             use_pc, use_spec, in_tok, out_tok);
                const uint64_t cmp_seq = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
                JsonValue cmp_item = JsonValue::make_object();
                cmp_item.set_field("id", make_id("cmp_item_", cmp_seq));
                cmp_item.set_field("type", "compaction");
                cmp_item.set_field("encrypted_content", summary);
                cmp_item.set_field("summary", summary);
                cmp_item.set_field("content", summary);
                JsonValue output = JsonValue::make_array();
                output.push_back(std::move(cmp_item));
                JsonValue usage = JsonValue::make_object();
                usage.set_field("input_tokens", static_cast<int64_t>(in_tok));
                usage.set_field("output_tokens", static_cast<int64_t>(out_tok));
                usage.set_field("total_tokens", static_cast<int64_t>(in_tok + out_tok));
                JsonValue resp = JsonValue::make_object();
                resp.set_field("id", make_id("cmp_glimmer_", cmp_seq));
                resp.set_field("object", "response.compaction");
                resp.set_field("created_at", created_ts);
                resp.set_field("output", std::move(output));
                resp.set_field("usage", std::move(usage));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(resp), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            JsonValue tools_arr = normalize_openai_tools(body.find("tools"));
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools_arr, tool_choice_mode);
            const JsonValue* tools_ptr = tools_arr.empty() ? nullptr : &tools_arr;
            const bool parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);

            const JsonValue* rf_ptr = nullptr;
            if (const JsonValue* text_obj = body.find("text"); text_obj && text_obj->is_object()) {
                if (const JsonValue* f = text_obj->find("format"); f && f->is_object()) {
                    rf_ptr = f;
                }
            }
            const std::string tools_fp = fingerprint_json(tools_ptr);
            const std::string rf_fp = fingerprint_json(rf_ptr);

            JsonValue full_msgs = JsonValue::make_array();
            if (!instructions.empty()) {
                JsonValue sm = JsonValue::make_object();
                sm.set_field("role", "system");
                sm.set_field("content", instructions);
                full_msgs.push_back(std::move(sm));
            }
            std::vector<ConversationItem> combined_items = history_items;
            combined_items.insert(combined_items.end(), input_items.begin(), input_items.end());
            std::string conv_err;
            if (!conversation_items_to_chat_messages(combined_items, cfg_.vision_enabled, full_msgs, conv_err)) {
                if (!send_openai_error(cli, 400, "Bad Request", conv_err,
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }
            if (full_msgs.empty()) {
                JsonValue um = JsonValue::make_object();
                um.set_field("role", "user");
                um.set_field("content", "Hello!");
                full_msgs.push_back(std::move(um));
            }

            // Convert just the new delta input_items for exact TokenContinuityEntry splicing
            JsonValue delta_msgs = JsonValue::make_array();
            if (!conversation_items_to_chat_messages(input_items, cfg_.vision_enabled, delta_msgs, conv_err)) {
                if (!send_openai_error(cli, 400, "Bad Request", conv_err,
                                       "invalid_request_error", "invalid_request", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            ChatTemplateOptions topts;
            topts.reasoning_effort = effort;
            std::string pinned_date;
            std::vector<int32_t> prompt_ids;
            std::vector<PendingImageInput> pending_images;
            bool used_exact_splice = false;

            try {
                // Attempt exact TokenContinuityEntry splicing for previous_response_id
                if (use_pc && prefix_cache_ && prev_stored.has_value() && !prev_stored->continuity_key.empty()) {
                    const bool same_cfg =
                        (prev_stored->instructions == instructions) &&
                        (prev_stored->tools_fingerprint == tools_fp) &&
                        (prev_stored->effort == effort) &&
                        (prev_stored->response_format_fingerprint == rf_fp);
                    if (same_cfg && !delta_msgs.empty()) {
                        TokenContinuityEntry tce;
                        bool found = false;
                        {
                            std::lock_guard<std::mutex> lk(gpu_mu_);
                            found = prefix_cache_->lookup_token_sequence(prev_stored->continuity_key, tce);
                        }
                        if (found && !tce.token_ids.empty()) {
                            std::string delta_text = render_atem_turn_delta(delta_msgs, &full_msgs, /*add_generation_prompt=*/true);
                            std::vector<int32_t> delta_ids = tokenizer_.encode(delta_text, false, true);
                            std::vector<int32_t> raw_spliced = PrefixCache::splice_continuation_tokens(
                                tce.token_ids, delta_ids, BpeTokenizer::kEotId);
                            std::string mm_err;
                            if (expand_multimodal_tokens(full_msgs, raw_spliced, tce.token_ids.size(),
                                                         cfg_.vision_enabled, prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                                pinned_date = tce.pinned_date;
                                used_exact_splice = true;
                            } else {
                                prompt_ids.clear();
                                pending_images.clear();
                            }
                        }
                    }
                }
                if (!used_exact_splice) {
                    PrefixCache* pc_for_date = (use_pc && prefix_cache_ && prefix_cache_->enabled()) ? prefix_cache_ : nullptr;
                    {
                        std::lock_guard<std::mutex> lk(gpu_mu_);
                        pinned_date = resolve_session_pinned_date(full_msgs, tools_ptr, rf_ptr, topts, tokenizer_, pc_for_date);
                    }
                    topts.current_date = pinned_date;
                    std::string prompt = render_chat_template(full_msgs, tools_ptr, rf_ptr, topts);
                    std::vector<int32_t> raw_ids = tokenizer_.encode(prompt, /*add_bos=*/false, /*parse_special=*/true);
                    std::string mm_err;
                    if (!expand_multimodal_tokens(full_msgs, raw_ids, 0, cfg_.vision_enabled,
                                                  prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                        throw std::invalid_argument(mm_err);
                    }
                }
            } catch (const std::exception& e) {
                if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                       "invalid_request_error", "invalid_input", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            if (is_input_tokens) {
                JsonValue res = JsonValue::make_object();
                res.set_field("object", "response.input_tokens");
                res.set_field("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(res), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context();
            const std::string truncation = get_string(body, "truncation", "disabled");
            if (static_cast<int>(prompt_ids.size()) + 1 >= max_ctx) {
                std::string msg = "This model's maximum context length is " + std::to_string(max_ctx) +
                                  " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                                  " tokens. Please reduce the length of the messages.";
                if (!send_openai_error(cli, 400, "Bad Request", msg,
                                       "invalid_request_error", "context_length_exceeded", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            int max_output_tokens = static_cast<int>(get_int(body, "max_output_tokens", cfg_.max_output_tokens));
            max_output_tokens = std::clamp(max_output_tokens, 1, std::min(cfg_.max_output_tokens, max_ctx - static_cast<int>(prompt_ids.size()) - 1));
            const bool stream = get_bool(body, "stream", false);
            const bool store = get_bool(body, "store", true);

            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string resp_id = make_id("resp_glimmer_", req_id);

            auto build_response_envelope = [&](const std::string& status_str,
                                               const JsonValue& output_arr,
                                               const std::string& output_text_str,
                                               const SpeculativeStats* st,
                                               size_t out_toks,
                                               size_t reas_toks) {
                JsonValue obj = JsonValue::make_object();
                obj.set_field("id", resp_id);
                obj.set_field("object", "response");
                obj.set_field("created_at", created_ts);
                obj.set_field("status", status_str);
                obj.set_field("error", nullptr);
                if (status_str == "incomplete") {
                    JsonValue inc = JsonValue::make_object();
                    inc.set_field("reason", "max_output_tokens");
                    obj.set_field("incomplete_details", std::move(inc));
                } else {
                    obj.set_field("incomplete_details", nullptr);
                }
                if (instructions.empty()) obj.set_field("instructions", nullptr);
                else obj.set_field("instructions", instructions);
                if (prev_resp_id.empty()) obj.set_field("previous_response_id", nullptr);
                else obj.set_field("previous_response_id", prev_resp_id);
                if (!conv_id.empty()) {
                    JsonValue co = JsonValue::make_object();
                    co.set_field("id", conv_id);
                    obj.set_field("conversation", std::move(co));
                } else {
                    obj.set_field("conversation", nullptr);
                }
                obj.set_field("model", resp_model);
                obj.set_field("output", output_arr);
                obj.set_field("output_text", output_text_str);
                obj.set_field("parallel_tool_calls", parallel_tool_calls);
                obj.set_field("tool_choice", tool_choice_mode);
                obj.set_field("truncation", truncation);
                if (const JsonValue* md = body.find("metadata"); md && md->is_object()) obj.set_field("metadata", *md);
                else obj.set_field("metadata", JsonValue::make_object());
                if (st) {
                    JsonValue itd = JsonValue::make_object();
                    itd.set_field("cached_tokens", static_cast<int64_t>(st->cached_tokens));
                    JsonValue otd = JsonValue::make_object();
                    otd.set_field("reasoning_tokens", static_cast<int64_t>(reas_toks));
                    JsonValue u = JsonValue::make_object();
                    u.set_field("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                    u.set_field("input_tokens_details", std::move(itd));
                    u.set_field("output_tokens", static_cast<int64_t>(out_toks));
                    u.set_field("output_tokens_details", std::move(otd));
                    u.set_field("total_tokens", static_cast<int64_t>(prompt_ids.size() + out_toks));
                    obj.set_field("usage", std::move(u));
                } else {
                    obj.set_field("usage", nullptr);
                }
                return obj;
            };

            AtemStreamParser parser(tokenizer_, true, tools_ptr,
                                    "call_glimmer_" + std::to_string(req_id) + "_");
            GenerateRequest greq;
            greq.prompt_ids = prompt_ids;
            greq.images = std::move(pending_images);
            greq.max_new_tokens = max_output_tokens;
            parse_sampling_fields(body, greq.sampling,
                                  static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
            greq.use_speculative = use_spec;
            greq.use_prefix_cache = use_pc;
            greq.stop_token_ids = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};
            greq.should_abort = [this, cli]() { return !running_.load(std::memory_order_relaxed) || is_client_disconnected(cli); };
            greq.endpoint = "responses";
            greq.reasoning_effort = effort;

            std::string reasoning_acc;
            std::string content_acc;
            std::vector<AtemToolCall> tool_calls_acc;
            JsonValue streamed_output = JsonValue::make_array();
            int64_t sse_seq = 0;
            bool stream_ok = true;

            auto emit_resp_sse = [&](const std::string& ev_type, JsonValue payload) {
                if (!stream_ok) return;
                payload.set_field("type", ev_type);
                payload.set_field("sequence_number", sse_seq++);
                stream_ok = send_http_chunk(cli, "event: " + ev_type + "\ndata: " + dump_json(payload) + "\n\n");
            };

            GenerateOutput gout;
            auto t0 = std::chrono::steady_clock::now();
            bool got_first = false;
            double ttft_ms = 0.0;

            if (stream) {
                if (!send_sse_headers(cli, req.keep_alive)) break;
                {
                    JsonValue ev = JsonValue::make_object();
                    ev.set_field("response", build_response_envelope("in_progress", JsonValue::make_array(), "", nullptr, 0, 0));
                    emit_resp_sse("response.created", std::move(ev));
                }
                {
                    JsonValue ev = JsonValue::make_object();
                    ev.set_field("response", build_response_envelope("in_progress", JsonValue::make_array(), "", nullptr, 0, 0));
                    emit_resp_sse("response.in_progress", std::move(ev));
                }

                enum class OpenItem { None, Reasoning, Message };
                OpenItem open_item = OpenItem::None;
                int64_t next_idx = 0, cur_idx = -1;
                std::string cur_id, cur_text;
                size_t tc_emitted = 0;

                auto close_item = [&]() {
                    if (open_item == OpenItem::Reasoning) {
                        JsonValue done_ev = JsonValue::make_object();
                        done_ev.set_field("item_id", cur_id);
                        done_ev.set_field("output_index", cur_idx);
                        done_ev.set_field("content_index", static_cast<int64_t>(0));
                        done_ev.set_field("text", cur_text);
                        emit_resp_sse("response.reasoning_text.done", std::move(done_ev));

                        JsonValue rs = JsonValue::make_object();
                        rs.set_field("id", cur_id);
                        rs.set_field("type", "reasoning");
                        rs.set_field("status", "completed");
                        JsonValue s_arr = JsonValue::make_array();
                        JsonValue s_p = JsonValue::make_object();
                        s_p.set_field("type", "summary_text");
                        s_p.set_field("text", cur_text);
                        s_arr.push_back(std::move(s_p));
                        rs.set_field("summary", std::move(s_arr));
                        JsonValue c_arr = JsonValue::make_array();
                        JsonValue c_p = JsonValue::make_object();
                        c_p.set_field("type", "reasoning_text");
                        c_p.set_field("text", cur_text);
                        c_arr.push_back(std::move(c_p));
                        rs.set_field("content", std::move(c_arr));
                        streamed_output.push_back(rs);

                        JsonValue ev = JsonValue::make_object();
                        ev.set_field("output_index", cur_idx);
                        ev.set_field("item", std::move(rs));
                        emit_resp_sse("response.output_item.done", std::move(ev));
                    } else if (open_item == OpenItem::Message) {
                        JsonValue done_ev = JsonValue::make_object();
                        done_ev.set_field("item_id", cur_id);
                        done_ev.set_field("output_index", cur_idx);
                        done_ev.set_field("content_index", static_cast<int64_t>(0));
                        done_ev.set_field("text", cur_text);
                        emit_resp_sse("response.output_text.done", std::move(done_ev));

                        JsonValue part = JsonValue::make_object();
                        part.set_field("type", "output_text");
                        part.set_field("text", cur_text);
                        part.set_field("annotations", JsonValue::make_array());
                        JsonValue p_ev = JsonValue::make_object();
                        p_ev.set_field("item_id", cur_id);
                        p_ev.set_field("output_index", cur_idx);
                        p_ev.set_field("content_index", static_cast<int64_t>(0));
                        p_ev.set_field("part", part);
                        emit_resp_sse("response.content_part.done", std::move(p_ev));

                        JsonValue mi = JsonValue::make_object();
                        mi.set_field("id", cur_id);
                        mi.set_field("type", "message");
                        mi.set_field("status", "completed");
                        mi.set_field("role", "assistant");
                        JsonValue c = JsonValue::make_array();
                        c.push_back(std::move(part));
                        mi.set_field("content", std::move(c));
                        streamed_output.push_back(mi);

                        JsonValue ev = JsonValue::make_object();
                        ev.set_field("output_index", cur_idx);
                        ev.set_field("item", std::move(mi));
                        emit_resp_sse("response.output_item.done", std::move(ev));
                    }
                    open_item = OpenItem::None;
                    cur_id.clear();
                    cur_text.clear();
                };

                auto open_msg = [&]() {
                    if (open_item == OpenItem::Message) return;
                    close_item();
                    open_item = OpenItem::Message;
                    cur_idx = next_idx++;
                    cur_id = make_id("msg_glimmer_", req_id * 100 + static_cast<uint64_t>(cur_idx));
                    cur_text.clear();
                    JsonValue init = JsonValue::make_object();
                    init.set_field("id", cur_id);
                    init.set_field("type", "message");
                    init.set_field("status", "in_progress");
                    init.set_field("role", "assistant");
                    init.set_field("content", JsonValue::make_array());
                    JsonValue ev = JsonValue::make_object();
                    ev.set_field("output_index", cur_idx);
                    ev.set_field("item", std::move(init));
                    emit_resp_sse("response.output_item.added", std::move(ev));

                    JsonValue p = JsonValue::make_object();
                    p.set_field("type", "output_text");
                    p.set_field("text", "");
                    p.set_field("annotations", JsonValue::make_array());
                    JsonValue pev = JsonValue::make_object();
                    pev.set_field("item_id", cur_id);
                    pev.set_field("output_index", cur_idx);
                    pev.set_field("content_index", static_cast<int64_t>(0));
                    pev.set_field("part", std::move(p));
                    emit_resp_sse("response.content_part.added", std::move(pev));
                };

                auto emit_evs = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (!stream_ok) return;
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta && !ev.text.empty()) {
                            reasoning_acc += ev.text;
                            if (open_item != OpenItem::Reasoning) {
                                close_item();
                                open_item = OpenItem::Reasoning;
                                cur_idx = next_idx++;
                                cur_id = make_id("rs_glimmer_", req_id * 100 + static_cast<uint64_t>(cur_idx));
                                cur_text.clear();
                                JsonValue init = JsonValue::make_object();
                                init.set_field("id", cur_id);
                                init.set_field("type", "reasoning");
                                init.set_field("status", "in_progress");
                                init.set_field("summary", JsonValue::make_array());
                                init.set_field("content", JsonValue::make_array());
                                JsonValue oev = JsonValue::make_object();
                                oev.set_field("output_index", cur_idx);
                                oev.set_field("item", std::move(init));
                                emit_resp_sse("response.output_item.added", std::move(oev));
                            }
                            cur_text += ev.text;
                            JsonValue dev = JsonValue::make_object();
                            dev.set_field("item_id", cur_id);
                            dev.set_field("output_index", cur_idx);
                            dev.set_field("content_index", static_cast<int64_t>(0));
                            dev.set_field("delta", ev.text);
                            emit_resp_sse("response.reasoning_text.delta", std::move(dev));
                        } else if (ev.kind == AtemEvent::Kind::ContentDelta && !ev.text.empty()) {
                            content_acc += ev.text;
                            open_msg();
                            cur_text += ev.text;
                            JsonValue dev = JsonValue::make_object();
                            dev.set_field("item_id", cur_id);
                            dev.set_field("output_index", cur_idx);
                            dev.set_field("content_index", static_cast<int64_t>(0));
                            dev.set_field("delta", ev.text);
                            emit_resp_sse("response.output_text.delta", std::move(dev));
                        } else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            if (!parallel_tool_calls && tc_emitted >= 1) continue;
                            ++tc_emitted;
                            tool_calls_acc.push_back(ev.tool_call);
                            close_item();
                            int64_t oidx = next_idx++;
                            std::string fc_id = make_id("fc_glimmer_", req_id * 100 + static_cast<uint64_t>(oidx));

                            JsonValue init = JsonValue::make_object();
                            init.set_field("id", fc_id);
                            init.set_field("type", "function_call");
                            init.set_field("status", "in_progress");
                            init.set_field("call_id", ev.tool_call.id);
                            init.set_field("name", ev.tool_call.name);
                            init.set_field("arguments", "");
                            {
                                JsonValue oev = JsonValue::make_object();
                                oev.set_field("output_index", oidx);
                                oev.set_field("item", std::move(init));
                                emit_resp_sse("response.output_item.added", std::move(oev));
                            }
                            {
                                JsonValue dev = JsonValue::make_object();
                                dev.set_field("item_id", fc_id);
                                dev.set_field("output_index", oidx);
                                dev.set_field("delta", ev.tool_call.arguments_json);
                                emit_resp_sse("response.function_call_arguments.delta", std::move(dev));
                            }
                            {
                                JsonValue done_a = JsonValue::make_object();
                                done_a.set_field("item_id", fc_id);
                                done_a.set_field("output_index", oidx);
                                done_a.set_field("name", ev.tool_call.name);
                                done_a.set_field("arguments", ev.tool_call.arguments_json);
                                emit_resp_sse("response.function_call_arguments.done", std::move(done_a));
                            }
                            JsonValue done_fc = JsonValue::make_object();
                            done_fc.set_field("id", fc_id);
                            done_fc.set_field("type", "function_call");
                            done_fc.set_field("status", "completed");
                            done_fc.set_field("call_id", ev.tool_call.id);
                            done_fc.set_field("name", ev.tool_call.name);
                            done_fc.set_field("arguments", ev.tool_call.arguments_json);
                            streamed_output.push_back(done_fc);
                            {
                                JsonValue oev = JsonValue::make_object();
                                oev.set_field("output_index", oidx);
                                oev.set_field("item", std::move(done_fc));
                                emit_resp_sse("response.output_item.done", std::move(oev));
                            }
                        }
                    }
                };

                greq.on_token = [&](int32_t tok) -> bool {
                    if (!stream_ok) return false;
                    if (!got_first) {
                        got_first = true;
                        ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    emit_evs(evs);
                    return stream_ok && !hit_stop;
                };
                bool gen_failed = false;
                std::string gen_err;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                    if (!gout.stats.aborted && use_pc && prefix_cache_ && prefix_cache_->enabled()) {
                        std::vector<int32_t> full_toks = prompt_ids;
                        full_toks.insert(full_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                        prefix_cache_->register_token_sequence(resp_id, std::move(full_toks),
                                                               static_cast<int>(prompt_ids.size()), pinned_date);
                    }
                } catch (const std::exception& e) {
                    gen_failed = true;
                    gen_err = e.what();
                    std::fprintf(stderr, "[glimmer-serve] /v1/responses stream error: %s\n", e.what());
                }
                if (gen_failed) {
                    JsonValue err_obj = JsonValue::make_object();
                    err_obj.set_field("type", "error");
                    err_obj.set_field("code", "internal_error");
                    err_obj.set_field("message", gen_err);
                    emit_resp_sse("error", std::move(err_obj));
                    (void)send_http_chunk_end(cli);
                    break;
                }
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                emit_evs(tail);
                close_item();
                if (stream_ok && streamed_output.empty()) {
                    open_msg();
                    close_item();
                }
            } else {
                auto collect = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta) reasoning_acc += ev.text;
                        else if (ev.kind == AtemEvent::Kind::ContentDelta) content_acc += ev.text;
                        else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            if (!parallel_tool_calls && !tool_calls_acc.empty()) continue;
                            tool_calls_acc.push_back(ev.tool_call);
                        }
                    }
                };
                greq.on_token = [&](int32_t tok) -> bool {
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    collect(evs);
                    return !hit_stop;
                };
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                    if (!gout.stats.aborted && use_pc && prefix_cache_ && prefix_cache_->enabled()) {
                        std::vector<int32_t> full_toks = prompt_ids;
                        full_toks.insert(full_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                        prefix_cache_->register_token_sequence(resp_id, std::move(full_toks),
                                                               static_cast<int>(prompt_ids.size()), pinned_date);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[glimmer-serve] /v1/responses error: %s\n", e.what());
                    (void)send_openai_error(cli, 500, "Internal Server Error", e.what(),
                                            "server_error", "internal_error", false);
                    break;
                }
                if (gout.stats.aborted) break;
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                collect(tail);
            }

            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!got_first) ttft_ms = total_ms;
            record_telemetry(stream, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, ttft_ms);
            if (gout.stats.aborted) break;

            const bool hit_limit = tool_calls_acc.empty() &&
                                   (static_cast<int>(gout.generated_ids.size()) >= max_output_tokens);
            const std::string final_status = hit_limit ? "incomplete" : "completed";
            const size_t reas_toks = reasoning_acc.empty() ? 0 : tokenizer_.encode(reasoning_acc, false, false).size();

            JsonValue output_arr = stream ? std::move(streamed_output) : JsonValue::make_array();
            std::vector<ConversationItem> out_items;
            if (!reasoning_acc.empty()) {
                ConversationItem ci;
                ci.id = make_id("rs_glimmer_", req_id * 100);
                ci.type = "reasoning";
                ci.role = "assistant";
                ci.reasoning = reasoning_acc;
                out_items.push_back(ci);
                if (!stream) output_arr.push_back(serialize_conversation_item(ci));
            }
            if (!content_acc.empty() || tool_calls_acc.empty()) {
                ConversationItem ci;
                ci.id = make_id("msg_glimmer_", req_id * 100 + 1);
                ci.type = "message";
                ci.role = "assistant";
                ci.content = content_acc;
                out_items.push_back(ci);
                if (!stream) {
                    JsonValue mi = JsonValue::make_object();
                    mi.set_field("id", ci.id);
                    mi.set_field("type", "message");
                    mi.set_field("status", "completed");
                    mi.set_field("role", "assistant");
                    JsonValue p = JsonValue::make_object();
                    p.set_field("type", "output_text");
                    p.set_field("text", content_acc);
                    p.set_field("annotations", JsonValue::make_array());
                    JsonValue c = JsonValue::make_array();
                    c.push_back(std::move(p));
                    mi.set_field("content", std::move(c));
                    output_arr.push_back(std::move(mi));
                }
            }
            for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                ConversationItem ci;
                ci.id = make_id("fc_glimmer_", req_id * 100 + 2 + i);
                ci.type = "function_call";
                ci.role = "assistant";
                ci.call_id = tool_calls_acc[i].id;
                ci.name = tool_calls_acc[i].name;
                ci.arguments_json = tool_calls_acc[i].arguments_json;
                out_items.push_back(ci);
                if (!stream) output_arr.push_back(serialize_conversation_item(ci));
            }

            JsonValue resp_obj = build_response_envelope(final_status, output_arr, content_acc,
                                                         &gout.stats, gout.generated_ids.size(), reas_toks);

            if (store) {
                StoredResponse sr;
                sr.id = resp_id;
                sr.model = resp_model;
                sr.status = final_status;
                sr.previous_response_id = prev_resp_id;
                sr.conversation_id = conv_id;
                sr.instructions = instructions;
                sr.tools_fingerprint = tools_fp;
                sr.effort = effort;
                sr.response_format_fingerprint = rf_fp;
                sr.pinned_date = pinned_date;
                sr.continuity_key = (use_pc && prefix_cache_ && prefix_cache_->enabled()) ? resp_id : "";
                sr.input_items = input_items;
                sr.output_items = out_items;
                sr.response_json = resp_obj;
                sr.created_at = created_ts;
                (void)conv_store_.save_response(std::move(sr));
            }
            if (!conv_id.empty()) {
                std::vector<ConversationItem> to_append = input_items;
                to_append.insert(to_append.end(), out_items.begin(), out_items.end());
                if (!to_append.empty()) (void)conv_store_.add_items(conv_id, std::move(to_append));
            }

            if (stream) {
                if (!stream_ok) break;
                JsonValue ev = JsonValue::make_object();
                ev.set_field("response", std::move(resp_obj));
                emit_resp_sse(hit_limit ? "response.incomplete" : "response.completed", std::move(ev));
                if (!stream_ok || !send_http_chunk_end(cli)) break;
            } else {
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(resp_obj), req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // 3b. OpenAI Responses GET / DELETE / input_items
        // --------------------------------------------------------------------
        else if (req.method == "GET" && path.rfind("/v1/responses/", 0) == 0 && path.size() > 14) {
            const std::string rest = path.substr(14);
            const std::string suffix = "/input_items";
            if (rest.size() > suffix.size() &&
                rest.compare(rest.size() - suffix.size(), suffix.size(), suffix) == 0) {
                const std::string rid = url_decode(rest.substr(0, rest.size() - suffix.size()));
                std::vector<ConversationItem> items;
                std::string rerr;
                if (!conv_store_.get_response_input_items(rid, items, &rerr)) {
                    if (!send_openai_error(cli, 404, "Not Found", rerr,
                                           "invalid_request_error", "not_found", req.keep_alive)) break;
                } else {
                    JsonValue arr = JsonValue::make_array();
                    for (const auto& it : items) arr.push_back(serialize_conversation_item(it));
                    JsonValue out = JsonValue::make_object();
                    out.set_field("object", "list");
                    out.set_field("data", std::move(arr));
                    if (items.empty()) out.set_field("first_id", nullptr);
                    else out.set_field("first_id", items.front().id);
                    if (items.empty()) out.set_field("last_id", nullptr);
                    else out.set_field("last_id", items.back().id);
                    out.set_field("has_more", false);
                    if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                            dump_json(out), req.keep_alive)) break;
                }
            } else if (rest.find('/') == std::string::npos) {
                const std::string rid = url_decode(rest);
                auto sr = conv_store_.get_response(rid);
                if (!sr.has_value()) {
                    if (!send_openai_error(cli, 404, "Not Found", "Response not found: " + rid,
                                           "invalid_request_error", "not_found", req.keep_alive)) break;
                } else {
                    if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                            dump_json(sr->response_json), req.keep_alive)) break;
                }
            } else {
                if (!send_openai_error(cli, 404, "Not Found", "Unknown endpoint: " + path,
                                       "invalid_request_error", "not_found", req.keep_alive)) break;
            }
        } else if (req.method == "DELETE" && path.rfind("/v1/responses/", 0) == 0 &&
                   path.size() > 14 && path.find('/', 14) == std::string::npos) {
            const std::string rid = url_decode(path.substr(14));
            if (!conv_store_.delete_response(rid)) {
                if (!send_openai_error(cli, 404, "Not Found", "Response not found: " + rid,
                                       "invalid_request_error", "not_found", req.keep_alive)) break;
            } else {
                JsonValue out = JsonValue::make_object();
                out.set_field("id", rid);
                out.set_field("object", "response.deleted");
                out.set_field("deleted", true);
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(out), req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // 4. OpenAI Conversations API (/v1/conversations*)
        // --------------------------------------------------------------------
        else if (path == "/v1/conversations") {
            if (req.method == "POST") {
                JsonValue body = JsonValue::make_object();
                try {
                    if (!req.body.empty()) body = JsonParser::parse(req.body, false);
                    if (!body.is_object()) throw std::invalid_argument("Body must be a JSON object");
                } catch (const std::exception& e) {
                    if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                           "invalid_request_error", "invalid_json", req.keep_alive)) break;
                    if (!req.keep_alive) break;
                    continue;
                }
                JsonValue meta = JsonValue::make_object();
                if (const JsonValue* mv = body.find("metadata"); mv && mv->is_object()) meta = *mv;
                std::vector<ConversationItem> init_items;
                std::string ierr;
                if (const JsonValue* iv = body.find("items"); iv && iv->is_array()) {
                    for (const auto& elem : iv->as_array()) {
                        ConversationItem ci;
                        if (!parse_json_to_conversation_item(elem, conv_store_, "", "", ci, ierr)) break;
                        init_items.push_back(std::move(ci));
                    }
                }
                if (!ierr.empty()) {
                    if (!send_openai_error(cli, 400, "Bad Request", ierr,
                                           "invalid_request_error", "invalid_item", req.keep_alive)) break;
                    if (!req.keep_alive) break;
                    continue;
                }
                Conversation conv = conv_store_.create_conversation(std::move(meta), std::move(init_items));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(serialize_conversation(conv)), req.keep_alive)) break;
            } else if (req.method == "GET") {
                size_t limit = 100;
                if (auto it = query.find("limit"); it != query.end() && !it->second.empty()) {
                    limit = static_cast<size_t>(std::max<long long>(1, std::atoll(it->second.c_str())));
                }
                std::string order = query.count("order") ? query.at("order") : "desc";
                std::string after = query.count("after") ? query.at("after") : "";
                std::string before = query.count("before") ? query.at("before") : "";
                auto listed = conv_store_.list_conversations(limit, order, after, before);
                JsonValue data = JsonValue::make_array();
                for (const auto& c : listed.conversations) data.push_back(serialize_conversation(c));
                JsonValue out = JsonValue::make_object();
                out.set_field("object", "list");
                out.set_field("data", std::move(data));
                if (listed.first_id.empty()) out.set_field("first_id", nullptr);
                else out.set_field("first_id", listed.first_id);
                if (listed.last_id.empty()) out.set_field("last_id", nullptr);
                else out.set_field("last_id", listed.last_id);
                out.set_field("has_more", listed.has_more);
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(out), req.keep_alive)) break;
            } else {
                if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                       "invalid_request_error", "method_not_allowed", req.keep_alive)) break;
            }
        } else if (path.rfind("/v1/conversations/", 0) == 0 && path.size() > 18) {
            const std::string rest = path.substr(18);
            const size_t slash1 = rest.find('/');
            if (slash1 == std::string::npos) {
                const std::string cid = url_decode(rest);
                if (req.method == "GET") {
                    auto conv = conv_store_.get_conversation(cid);
                    if (!conv.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found", "Conversation not found: " + cid,
                                               "invalid_request_error", "not_found", req.keep_alive)) break;
                    } else if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                   dump_json(serialize_conversation(*conv)), req.keep_alive)) break;
                } else if (req.method == "POST" || req.method == "PATCH") {
                    JsonValue body = JsonValue::make_object();
                    try {
                        if (!req.body.empty()) body = JsonParser::parse(req.body, false);
                        if (!body.is_object()) throw std::invalid_argument("Body must be a JSON object");
                    } catch (const std::exception& e) {
                        if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                               "invalid_request_error", "invalid_json", req.keep_alive)) break;
                        if (!req.keep_alive) break;
                        continue;
                    }
                    const JsonValue* mp = body.find("metadata");
                    JsonValue patch = (mp && mp->is_object()) ? *mp : JsonValue::make_object();
                    auto upd = conv_store_.update_conversation_metadata(cid, patch, false);
                    if (!upd.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found", "Conversation not found: " + cid,
                                               "invalid_request_error", "not_found", req.keep_alive)) break;
                    } else if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                   dump_json(serialize_conversation(*upd)), req.keep_alive)) break;
                } else if (req.method == "DELETE") {
                    if (!conv_store_.delete_conversation(cid)) {
                        if (!send_openai_error(cli, 404, "Not Found", "Conversation not found: " + cid,
                                               "invalid_request_error", "not_found", req.keep_alive)) break;
                    } else {
                        JsonValue out = JsonValue::make_object();
                        out.set_field("id", cid);
                        out.set_field("object", "conversation.deleted");
                        out.set_field("deleted", true);
                        if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                dump_json(out), req.keep_alive)) break;
                    }
                } else {
                    if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                           "invalid_request_error", "method_not_allowed", req.keep_alive)) break;
                }
            } else {
                const std::string cid = url_decode(rest.substr(0, slash1));
                const std::string sub = rest.substr(slash1);

                if (sub == "/compact" && req.method == "POST") {
                    auto conv = conv_store_.get_conversation(cid);
                    if (!conv.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found", "Conversation not found: " + cid,
                                               "invalid_request_error", "not_found", req.keep_alive)) break;
                        if (!req.keep_alive) break;
                        continue;
                    }
                    JsonValue body = JsonValue::make_object();
                    try {
                        if (!req.body.empty()) body = JsonParser::parse(req.body, false);
                    } catch (const std::exception& e) {
                        if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                               "invalid_request_error", "invalid_json", req.keep_alive)) break;
                        if (!req.keep_alive) break;
                        continue;
                    }
                    const std::string instructions = get_string(body, "instructions");
                    const std::string effort = resolve_request_effort(body, cfg_.default_effort, false);
                    const bool use_pc = parse_use_prefix_cache(body, cfg_.default_prefix_cache);
                    RuntimeInfo ri = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};
                    const bool use_spec = parse_use_speculative(body, cfg_.default_speculative, ri.has_drafter);

                    const size_t items_before = conv->items.size();
                    size_t in_tok = 0, out_tok = 0;
                    std::string summary = run_compaction_summary(conv->items, instructions, effort,
                                                                 use_pc, use_spec, in_tok, out_tok);
                    ConversationItem compacted;
                    compacted.type = "compaction";
                    compacted.role = "assistant";
                    compacted.content = summary;
                    std::string rerr;
                    std::vector<ConversationItem> new_items = {std::move(compacted)};
                    (void)conv_store_.replace_items(cid, std::move(new_items), &rerr);

                    auto upd = conv_store_.get_conversation(cid);
                    JsonValue data = JsonValue::make_array();
                    if (upd.has_value()) {
                        for (const auto& it : upd->items) data.push_back(serialize_conversation_item(it));
                    }
                    JsonValue usage = JsonValue::make_object();
                    usage.set_field("input_tokens", static_cast<int64_t>(in_tok));
                    usage.set_field("output_tokens", static_cast<int64_t>(out_tok));
                    usage.set_field("total_tokens", static_cast<int64_t>(in_tok + out_tok));

                    JsonValue out = JsonValue::make_object();
                    out.set_field("id", cid);
                    out.set_field("object", "conversation.compaction");
                    out.set_field("created_at", created_ts);
                    out.set_field("items_before", static_cast<int64_t>(items_before));
                    out.set_field("items_after", static_cast<int64_t>(data.size()));
                    out.set_field("data", std::move(data));
                    out.set_field("usage", std::move(usage));
                    if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                            dump_json(out), req.keep_alive)) break;
                } else if (sub == "/items") {
                    if (req.method == "GET") {
                        ListItemsOptions opts;
                        if (auto it = query.find("limit"); it != query.end() && !it->second.empty()) {
                            opts.limit = static_cast<size_t>(std::max<long long>(1, std::atoll(it->second.c_str())));
                        }
                        if (auto it = query.find("order"); it != query.end() && !it->second.empty()) opts.order = it->second;
                        if (auto it = query.find("after"); it != query.end()) opts.after = it->second;
                        if (auto it = query.find("before"); it != query.end()) opts.before = it->second;
                        ListItemsResult res;
                        std::string lerr;
                        if (!conv_store_.list_items(cid, opts, res, &lerr)) {
                            if (!send_openai_error(cli, 404, "Not Found", lerr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                        } else {
                            JsonValue data = JsonValue::make_array();
                            for (const auto& it : res.items) data.push_back(serialize_conversation_item(it));
                            JsonValue out = JsonValue::make_object();
                            out.set_field("object", "list");
                            out.set_field("data", std::move(data));
                            if (res.first_id.empty()) out.set_field("first_id", nullptr);
                            else out.set_field("first_id", res.first_id);
                            if (res.last_id.empty()) out.set_field("last_id", nullptr);
                            else out.set_field("last_id", res.last_id);
                            out.set_field("has_more", res.has_more);
                            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                    dump_json(out), req.keep_alive)) break;
                        }
                    } else if (req.method == "POST") {
                        JsonValue body;
                        try {
                            body = JsonParser::parse(req.body, false);
                            if (!body.is_object() || !body.contains("items") || !body.at("items").is_array()) {
                                throw std::invalid_argument("'items' array is required");
                            }
                        } catch (const std::exception& e) {
                            if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                                   "invalid_request_error", "invalid_request", req.keep_alive)) break;
                            if (!req.keep_alive) break;
                            continue;
                        }
                        std::vector<ConversationItem> items;
                        std::string ierr;
                        for (const auto& elem : body.at("items").as_array()) {
                            ConversationItem ci;
                            if (!parse_json_to_conversation_item(elem, conv_store_, cid, "", ci, ierr)) break;
                            items.push_back(std::move(ci));
                        }
                        if (!ierr.empty()) {
                            if (!send_openai_error(cli, 400, "Bad Request", ierr,
                                                   "invalid_request_error", "invalid_item", req.keep_alive)) break;
                            if (!req.keep_alive) break;
                            continue;
                        }
                        AddItemsOptions aopts;
                        if (const JsonValue* idxv = body.find("index"); idxv && idxv->is_int() && idxv->as_int() >= 0) {
                            aopts.index = static_cast<size_t>(idxv->as_int());
                        }
                        aopts.after_item_id = get_string(body, "after_item_id");
                        if (aopts.after_item_id.empty()) {
                            if (auto it = query.find("after"); it != query.end()) aopts.after_item_id = it->second;
                        }
                        aopts.before_item_id = get_string(body, "before_item_id");
                        std::vector<ConversationItem> added;
                        std::string aerr;
                        if (!conv_store_.add_items(cid, std::move(items), aopts, &added, &aerr)) {
                            int st = (aerr.find("conversation not found") != std::string::npos) ? 404 : 400;
                            if (!send_openai_error(cli, st, st == 404 ? "Not Found" : "Bad Request", aerr,
                                                   "invalid_request_error", st == 404 ? "not_found" : "invalid_request",
                                                   req.keep_alive)) break;
                        } else {
                            JsonValue data = JsonValue::make_array();
                            for (const auto& it : added) data.push_back(serialize_conversation_item(it));
                            JsonValue out = JsonValue::make_object();
                            out.set_field("object", "list");
                            out.set_field("data", std::move(data));
                            if (added.empty()) out.set_field("first_id", nullptr);
                            else out.set_field("first_id", added.front().id);
                            if (added.empty()) out.set_field("last_id", nullptr);
                            else out.set_field("last_id", added.back().id);
                            out.set_field("has_more", false);
                            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                    dump_json(out), req.keep_alive)) break;
                        }
                    } else if (req.method == "DELETE") {
                        size_t deleted = 0;
                        std::string derr;
                        if (!conv_store_.clear_items(cid, &deleted, &derr)) {
                            if (!send_openai_error(cli, 404, "Not Found", derr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                        } else {
                            JsonValue out = JsonValue::make_object();
                            out.set_field("id", cid);
                            out.set_field("object", "conversation.items.deleted");
                            out.set_field("deleted", true);
                            out.set_field("deleted_count", static_cast<int64_t>(deleted));
                            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                    dump_json(out), req.keep_alive)) break;
                        }
                    } else {
                        if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                               "invalid_request_error", "method_not_allowed", req.keep_alive)) break;
                    }
                } else if (sub.rfind("/items/", 0) == 0 && sub.size() > 7 && sub.find('/', 7) == std::string::npos) {
                    const std::string item_id = url_decode(sub.substr(7));
                    if (req.method == "GET") {
                        auto item = conv_store_.get_item(cid, item_id);
                        if (!item.has_value()) {
                            if (!send_openai_error(cli, 404, "Not Found", "Item not found: " + item_id,
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                        } else if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                       dump_json(serialize_conversation_item(*item)), req.keep_alive)) break;
                    } else if (req.method == "PATCH") {
                        JsonValue body;
                        try {
                            body = JsonParser::parse(req.body, false);
                            if (!body.is_object()) throw std::invalid_argument("Body must be a JSON object");
                        } catch (const std::exception& e) {
                            if (!send_openai_error(cli, 400, "Bad Request", e.what(),
                                                   "invalid_request_error", "invalid_json", req.keep_alive)) break;
                            if (!req.keep_alive) break;
                            continue;
                        }
                        auto existing = conv_store_.get_item(cid, item_id);
                        if (!existing.has_value()) {
                            if (!send_openai_error(cli, 404, "Not Found", "Conversation or item not found",
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                            if (!req.keep_alive) break;
                            continue;
                        }
                        ItemPatch patch;
                        JsonValue new_raw = existing->raw_item.is_object() ? existing->raw_item : JsonValue::make_object();
                        if (const JsonValue* v = body.find("type"); v && v->is_string()) { patch.type = v->as_string(); new_raw.set_field("type", *v); }
                        if (const JsonValue* v = body.find("role"); v && v->is_string()) { patch.role = v->as_string(); new_raw.set_field("role", *v); }
                        if (const JsonValue* v = body.find("content")) { patch.content = extract_text_from_openai_field(*v); new_raw.set_field("content", *v); }
                        if (const JsonValue* v = body.find("reasoning"); v && v->is_string()) { patch.reasoning = v->as_string(); new_raw.set_field("reasoning", *v); }
                        if (const JsonValue* v = body.find("name"); v && v->is_string()) { patch.name = v->as_string(); new_raw.set_field("name", *v); }
                        if (const JsonValue* v = body.find("call_id"); v && v->is_string()) { patch.call_id = v->as_string(); new_raw.set_field("call_id", *v); }
                        if (const JsonValue* v = body.find("arguments")) {
                            std::string aj = v->is_string() ? v->as_string() : json_stringify_ordered(*v);
                            patch.arguments_json = aj;
                            new_raw.set_field("arguments", aj);
                        }
                        if (const JsonValue* v = body.find("metadata"); v && v->is_object()) patch.metadata = *v;
                        patch.raw_item = std::move(new_raw);
                        ConversationItem updated;
                        std::string uerr;
                        if (!conv_store_.update_item(cid, item_id, patch, &updated, &uerr)) {
                            if (!send_openai_error(cli, 404, "Not Found", uerr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                        } else if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                       dump_json(serialize_conversation_item(updated)), req.keep_alive)) break;
                    } else if (req.method == "DELETE") {
                        std::string derr;
                        if (!conv_store_.delete_item(cid, item_id, &derr)) {
                            if (!send_openai_error(cli, 404, "Not Found", derr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) break;
                        } else {
                            JsonValue out = JsonValue::make_object();
                            out.set_field("id", item_id);
                            out.set_field("object", "conversation.item.deleted");
                            out.set_field("deleted", true);
                            if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                                    dump_json(out), req.keep_alive)) break;
                        }
                    } else {
                        if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                               "invalid_request_error", "method_not_allowed", req.keep_alive)) break;
                    }
                } else {
                    if (!send_openai_error(cli, 404, "Not Found", "Unknown endpoint: " + path,
                                           "invalid_request_error", "not_found", req.keep_alive)) break;
                }
            }
        }

        // --------------------------------------------------------------------
        // 5. Anthropic Messages API (/v1/messages, /v1/messages/count_tokens)
        // --------------------------------------------------------------------
        else if (req.method == "POST" && is_anthropic_route) {
            const bool is_count = (path == "/v1/messages/count_tokens");
            JsonValue body;
            try {
                body = JsonParser::parse(req.body.empty() ? "{}" : req.body, false);
                if (!body.is_object()) throw std::invalid_argument("Body must be a JSON object");
            } catch (const std::exception& e) {
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                          std::string("Invalid JSON: ") + e.what(), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            JsonValue msgs_arr;
            std::string last_sig;
            size_t last_sig_msg_idx = 0;
            std::string perr;
            if (!parse_anthropic_messages(body, cfg_.vision_enabled, msgs_arr, last_sig, last_sig_msg_idx, perr)) {
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error", perr, req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            JsonValue tools_arr = normalize_anthropic_tools(body.find("tools"));
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools_arr, tool_choice_mode);
            const JsonValue* tools_ptr = tools_arr.empty() ? nullptr : &tools_arr;

            const std::string effort = resolve_request_effort(body, cfg_.default_effort, /*anthropic_route=*/true);
            std::string system_fp;
            if (!msgs_arr.empty() && msgs_arr.as_array()[0].is_object() &&
                get_string(msgs_arr.as_array()[0], "role") == "system") {
                system_fp = sha256_hex(get_string(msgs_arr.as_array()[0], "content"));
            }
            const std::string tools_fp = fingerprint_json(tools_ptr);
            const bool use_pc = parse_use_prefix_cache(body, cfg_.default_prefix_cache);
            RuntimeInfo ri = cb_.runtime_info_fn ? cb_.runtime_info_fn() : RuntimeInfo{};
            const bool use_spec = parse_use_speculative(body, cfg_.default_speculative, ri.has_drafter);
            const std::string resp_model = get_string(body, "model", cfg_.model_id);
            const bool stream = get_bool(body, "stream", false);

            std::vector<std::string> stop_seqs;
            parse_stop_sequences(body.find("stop_sequences"), stop_seqs);

            // Attempt exact continuity splicing via Anthropic thinking.signature
            ChatTemplateOptions topts;
            topts.reasoning_effort = effort;
            std::string pinned_date;
            std::vector<int32_t> prompt_ids;
            std::vector<PendingImageInput> pending_images;
            bool used_sig_splice = false;

            try {
                if (use_pc && prefix_cache_ && !last_sig.empty()) {
                    // Prefer :turn_end entry registered after full assistant turn completed,
                    // ONLY when (system, tools, effort) match the signature's recorded fingerprint.
                    TokenContinuityEntry tce;
                    bool found_turn_end = false;
                    bool found_reas = false;
                    {
                        std::lock_guard<std::mutex> lk(gpu_mu_);
                        auto smit = sig_meta_.find(last_sig);
                        const bool same_sig_cfg =
                            (smit != sig_meta_.end()) &&
                            (smit->second.system_fp == system_fp) &&
                            (smit->second.tools_fp == tools_fp) &&
                            (smit->second.effort == effort);
                        if (same_sig_cfg) {
                            if (last_sig_msg_idx + 1 < msgs_arr.size()) {
                                found_turn_end = prefix_cache_->lookup_token_sequence(last_sig + ":turn_end", tce);
                            }
                            if (!found_turn_end) {
                                found_reas = prefix_cache_->lookup_token_sequence(last_sig, tce);
                            }
                        }
                    }
                    if (found_turn_end && !tce.token_ids.empty() && last_sig_msg_idx + 1 < msgs_arr.size()) {
                        JsonValue delta_msgs = JsonValue::make_array();
                        for (size_t i = last_sig_msg_idx + 1; i < msgs_arr.size(); ++i) {
                            delta_msgs.push_back(msgs_arr.as_array()[i]);
                        }
                        std::string delta_text = render_atem_turn_delta(delta_msgs, &msgs_arr, /*add_generation_prompt=*/true);
                        std::vector<int32_t> delta_ids = tokenizer_.encode(delta_text, false, true);
                        std::vector<int32_t> raw_spliced = PrefixCache::splice_continuation_tokens(
                            tce.token_ids, delta_ids, BpeTokenizer::kEotId);
                        std::string mm_err;
                        if (expand_multimodal_tokens(msgs_arr, raw_spliced, tce.token_ids.size(),
                                                     cfg_.vision_enabled, prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                            pinned_date = tce.pinned_date;
                            used_sig_splice = true;
                        } else {
                            prompt_ids.clear();
                            pending_images.clear();
                        }
                    } else if (found_reas && !tce.token_ids.empty()) {
                        // Mid-turn reasoning-only signature fallback
                        std::string after_reas = render_atem_assistant_after_reasoning(
                            msgs_arr.as_array()[last_sig_msg_idx],
                            /*end_turn_is_eot=*/(last_sig_msg_idx + 1 < msgs_arr.size() &&
                                                 get_string(msgs_arr.as_array()[last_sig_msg_idx + 1], "role") != "assistant"));
                        JsonValue delta_msgs = JsonValue::make_array();
                        for (size_t i = last_sig_msg_idx + 1; i < msgs_arr.size(); ++i) {
                            delta_msgs.push_back(msgs_arr.as_array()[i]);
                        }
                        std::string delta_text = after_reas + render_atem_turn_delta(delta_msgs, &msgs_arr, true);
                        std::vector<int32_t> delta_ids = tokenizer_.encode(delta_text, false, true);
                        std::vector<int32_t> raw_spliced = PrefixCache::splice_continuation_tokens(tce.token_ids, delta_ids, -1);
                        std::string mm_err;
                        if (expand_multimodal_tokens(msgs_arr, raw_spliced, tce.token_ids.size(),
                                                     cfg_.vision_enabled, prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                            pinned_date = tce.pinned_date;
                            used_sig_splice = true;
                        } else {
                            prompt_ids.clear();
                            pending_images.clear();
                        }
                    }
                }
                if (!used_sig_splice) {
                    PrefixCache* pc_for_date = (use_pc && prefix_cache_ && prefix_cache_->enabled()) ? prefix_cache_ : nullptr;
                    {
                        std::lock_guard<std::mutex> lk(gpu_mu_);
                        pinned_date = resolve_session_pinned_date(msgs_arr, tools_ptr, nullptr, topts, tokenizer_, pc_for_date);
                    }
                    topts.current_date = pinned_date;
                    std::string prompt = render_chat_template(msgs_arr, tools_ptr, nullptr, topts);
                    std::vector<int32_t> raw_ids = tokenizer_.encode(prompt, /*add_bos=*/false, /*parse_special=*/true);
                    std::string mm_err;
                    if (!expand_multimodal_tokens(msgs_arr, raw_ids, 0, cfg_.vision_enabled,
                                                  prompt_ids, pending_images, mm_err, 4096, &image_meta_cache_)) {
                        throw std::invalid_argument(mm_err);
                    }
                }
            } catch (const std::exception& e) {
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error", e.what(), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            if (is_count) {
                JsonValue res = JsonValue::make_object();
                res.set_field("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(res), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context();
            if (static_cast<int>(prompt_ids.size()) + 1 >= max_ctx) {
                std::string msg = "prompt is too long: " + std::to_string(prompt_ids.size()) +
                                  " tokens > " + std::to_string(max_ctx) + " maximum (model_context_window_exceeded)";
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error", msg, req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string msg_id = make_id("msg_glimmer_", req_id);

            // Handle native Anthropic compaction ({type: "summarize"})
            const JsonValue* cmp_req = body.find("compaction");
            if (cmp_req && cmp_req->is_object()) {
                std::vector<ConversationItem> cmp_items;
                for (const auto& m : msgs_arr.as_array()) {
                    ConversationItem ci;
                    ci.role = get_string(m, "role");
                    if (const JsonValue* c = m.find("content")) ci.content = extract_text_from_openai_field(*c);
                    ci.type = (ci.role == "tool") ? "function_call_output" : "message";
                    cmp_items.push_back(std::move(ci));
                }
                size_t in_tok = 0, out_tok = 0;
                std::string summary = run_compaction_summary(cmp_items, get_string(*cmp_req, "instructions"),
                                                             effort, use_pc, use_spec, in_tok, out_tok);
                std::string cmp_sig = "glmsig_cmp_" + sha256_hex(summary).substr(0, 32);
                JsonValue cb = JsonValue::make_object();
                cb.set_field("type", "compaction");
                cb.set_field("content", summary);
                cb.set_field("signature", cmp_sig);
                JsonValue content_arr = JsonValue::make_array();
                content_arr.push_back(std::move(cb));
                JsonValue usage = JsonValue::make_object();
                usage.set_field("input_tokens", static_cast<int64_t>(in_tok));
                usage.set_field("cache_creation_input_tokens", static_cast<int64_t>(0));
                usage.set_field("cache_read_input_tokens", static_cast<int64_t>(0));
                usage.set_field("output_tokens", static_cast<int64_t>(out_tok));
                JsonValue resp = JsonValue::make_object();
                resp.set_field("id", msg_id);
                resp.set_field("type", "message");
                resp.set_field("role", "assistant");
                resp.set_field("model", resp_model);
                resp.set_field("content", std::move(content_arr));
                resp.set_field("stop_reason", "compaction");
                resp.set_field("stop_sequence", nullptr);
                resp.set_field("usage", std::move(usage));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(resp), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            int max_tokens = static_cast<int>(get_int(body, "max_tokens", 4096));
            max_tokens = std::clamp(max_tokens, 1, std::min(cfg_.max_output_tokens, max_ctx - static_cast<int>(prompt_ids.size()) - 1));

            AtemStreamParser parser(tokenizer_, true, tools_ptr,
                                    "toolu_glimmer_" + std::to_string(req_id) + "_");
            StopFilter sf;
            sf.seqs = stop_seqs;

            GenerateRequest greq;
            greq.prompt_ids = prompt_ids;
            greq.images = std::move(pending_images);
            greq.max_new_tokens = max_tokens;
            parse_sampling_fields(body, greq.sampling,
                                  static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
            greq.use_speculative = use_spec;
            greq.use_prefix_cache = use_pc;
            greq.stop_token_ids = {BpeTokenizer::kEotId, BpeTokenizer::kEosId};
            greq.should_abort = [this, cli]() { return !running_.load(std::memory_order_relaxed) || is_client_disconnected(cli); };
            greq.endpoint = "messages";
            greq.reasoning_effort = effort;

            std::string reasoning_acc;
            std::string content_acc;
            std::vector<AtemToolCall> tool_calls_acc;
            std::vector<int32_t> seen_gen_toks;
            std::string active_sig;
            bool stream_ok = true;
            auto t0 = std::chrono::steady_clock::now();
            bool got_first = false;
            double ttft_ms = 0.0;

            auto emit_ant_sse = [&](const char* etype, JsonValue payload) {
                if (!stream_ok) return;
                payload.set_field("type", etype);
                stream_ok = send_http_chunk(cli, std::string("event: ") + etype + "\ndata: " + dump_json(payload) + "\n\n");
            };

            auto compute_anthropic_usage = [&](int cached_toks, size_t out_toks) {
                const int64_t p = static_cast<int64_t>(prompt_ids.size());
                int64_t cache_read = std::clamp<int64_t>(cached_toks, 0, std::max<int64_t>(0, p - 1));
                int64_t input_toks = std::max<int64_t>(1, p - cache_read);
                JsonValue u = JsonValue::make_object();
                u.set_field("input_tokens", input_toks);
                u.set_field("cache_read_input_tokens", cache_read);
                u.set_field("cache_creation_input_tokens", static_cast<int64_t>(0));
                u.set_field("output_tokens", static_cast<int64_t>(out_toks));
                return u;
            };

            GenerateOutput gout;
            if (stream) {
                if (!send_sse_headers(cli, req.keep_alive)) break;
                {
                    JsonValue start_msg = JsonValue::make_object();
                    start_msg.set_field("id", msg_id);
                    start_msg.set_field("type", "message");
                    start_msg.set_field("role", "assistant");
                    start_msg.set_field("model", resp_model);
                    start_msg.set_field("content", JsonValue::make_array());
                    start_msg.set_field("stop_reason", nullptr);
                    start_msg.set_field("stop_sequence", nullptr);
                    start_msg.set_field("usage", compute_anthropic_usage(0, 0));
                    JsonValue ev = JsonValue::make_object();
                    ev.set_field("message", std::move(start_msg));
                    emit_ant_sse("message_start", std::move(ev));
                }

                enum class OpenBlk { None, Thinking, Text };
                OpenBlk open_blk = OpenBlk::None;
                int64_t next_blk = 0, cur_blk = -1;
                bool gpu_mu_held = false;

                auto close_blk = [&]() {
                    if (open_blk == OpenBlk::None) return;
                    if (open_blk == OpenBlk::Thinking) {
                        std::vector<int32_t> sig_toks = prompt_ids;
                        int reas_n = parser.reasoning_end_token_count();
                        if (reas_n > 0 && static_cast<size_t>(reas_n) <= seen_gen_toks.size()) {
                            sig_toks.insert(sig_toks.end(), seen_gen_toks.begin(), seen_gen_toks.begin() + reas_n);
                        } else {
                            sig_toks.insert(sig_toks.end(), seen_gen_toks.begin(), seen_gen_toks.end());
                        }
                        if (prefix_cache_ && use_pc && prefix_cache_->enabled()) {
                            std::unique_lock<std::mutex> lk(gpu_mu_, std::defer_lock);
                            if (!gpu_mu_held) lk.lock();
                            active_sig = prefix_cache_->register_signed_tokens(
                                sig_toks, static_cast<int>(prompt_ids.size()), pinned_date);
                            if (sig_meta_.size() >= PrefixCache::kMaxContinuityEntries) sig_meta_.clear();
                            sig_meta_[active_sig] = {system_fp, tools_fp, effort};
                        } else {
                            active_sig = "glmsig_" + sha256_hex(reasoning_acc).substr(0, 32);
                        }
                        JsonValue sd = JsonValue::make_object();
                        sd.set_field("type", "signature_delta");
                        sd.set_field("signature", active_sig);
                        JsonValue ev = JsonValue::make_object();
                        ev.set_field("index", cur_blk);
                        ev.set_field("delta", std::move(sd));
                        emit_ant_sse("content_block_delta", std::move(ev));
                    }
                    JsonValue stop_ev = JsonValue::make_object();
                    stop_ev.set_field("index", cur_blk);
                    emit_ant_sse("content_block_stop", std::move(stop_ev));
                    open_blk = OpenBlk::None;
                    cur_blk = -1;
                };

                auto emit_evs = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (!stream_ok) return;
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta && !ev.text.empty()) {
                            reasoning_acc += ev.text;
                            if (open_blk != OpenBlk::Thinking) {
                                close_blk();
                                open_blk = OpenBlk::Thinking;
                                cur_blk = next_blk++;
                                JsonValue cb = JsonValue::make_object();
                                cb.set_field("type", "thinking");
                                cb.set_field("thinking", "");
                                JsonValue sev = JsonValue::make_object();
                                sev.set_field("index", cur_blk);
                                sev.set_field("content_block", std::move(cb));
                                emit_ant_sse("content_block_start", std::move(sev));
                            }
                            JsonValue td = JsonValue::make_object();
                            td.set_field("type", "thinking_delta");
                            td.set_field("thinking", ev.text);
                            JsonValue dev = JsonValue::make_object();
                            dev.set_field("index", cur_blk);
                            dev.set_field("delta", std::move(td));
                            emit_ant_sse("content_block_delta", std::move(dev));
                        } else if (ev.kind == AtemEvent::Kind::ContentDelta && !ev.text.empty()) {
                            std::string safe = sf.push(ev.text);
                            if (safe.empty()) continue;
                            content_acc += safe;
                            if (open_blk != OpenBlk::Text) {
                                close_blk();
                                open_blk = OpenBlk::Text;
                                cur_blk = next_blk++;
                                JsonValue cb = JsonValue::make_object();
                                cb.set_field("type", "text");
                                cb.set_field("text", "");
                                JsonValue sev = JsonValue::make_object();
                                sev.set_field("index", cur_blk);
                                sev.set_field("content_block", std::move(cb));
                                emit_ant_sse("content_block_start", std::move(sev));
                            }
                            JsonValue td = JsonValue::make_object();
                            td.set_field("type", "text_delta");
                            td.set_field("text", safe);
                            JsonValue dev = JsonValue::make_object();
                            dev.set_field("index", cur_blk);
                            dev.set_field("delta", std::move(td));
                            emit_ant_sse("content_block_delta", std::move(dev));
                        } else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            tool_calls_acc.push_back(ev.tool_call);
                            close_blk();
                            int64_t tidx = next_blk++;
                            JsonValue cb = JsonValue::make_object();
                            cb.set_field("type", "tool_use");
                            cb.set_field("id", ev.tool_call.id);
                            cb.set_field("name", ev.tool_call.name);
                            cb.set_field("input", JsonValue::make_object());
                            {
                                JsonValue sev = JsonValue::make_object();
                                sev.set_field("index", tidx);
                                sev.set_field("content_block", std::move(cb));
                                emit_ant_sse("content_block_start", std::move(sev));
                            }
                            {
                                JsonValue jd = JsonValue::make_object();
                                jd.set_field("type", "input_json_delta");
                                jd.set_field("partial_json", ev.tool_call.arguments_json.empty() ? "{}" : ev.tool_call.arguments_json);
                                JsonValue dev = JsonValue::make_object();
                                dev.set_field("index", tidx);
                                dev.set_field("delta", std::move(jd));
                                emit_ant_sse("content_block_delta", std::move(dev));
                            }
                            {
                                JsonValue eev = JsonValue::make_object();
                                eev.set_field("index", tidx);
                                emit_ant_sse("content_block_stop", std::move(eev));
                            }
                        }
                    }
                };

                greq.on_token = [&](int32_t tok) -> bool {
                    if (!stream_ok || sf.stopped) return false;
                    if (!got_first) {
                        got_first = true;
                        ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                    seen_gen_toks.push_back(tok);
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    emit_evs(evs);
                    return stream_ok && !hit_stop && !sf.stopped;
                };
                bool gen_failed = false;
                std::string gen_err;
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gpu_mu_held = true;
                    gout = cb_.generate_fn(greq);
                    gpu_mu_held = false;
                } catch (const std::exception& e) {
                    gpu_mu_held = false;
                    gen_failed = true;
                    gen_err = e.what();
                    std::fprintf(stderr, "[glimmer-serve] /v1/messages stream error: %s\n", e.what());
                }
                if (gen_failed) {
                    JsonValue err_inner = JsonValue::make_object();
                    err_inner.set_field("type", "api_error");
                    err_inner.set_field("message", gen_err);
                    JsonValue err_ev = JsonValue::make_object();
                    err_ev.set_field("error", std::move(err_inner));
                    emit_ant_sse("error", std::move(err_ev));
                    (void)send_http_chunk_end(cli);
                    break;
                }
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                emit_evs(tail);
                std::string flushed = sf.flush();
                if (stream_ok && !flushed.empty()) {
                    content_acc += flushed;
                    if (open_blk != OpenBlk::Text) {
                        close_blk();
                        open_blk = OpenBlk::Text;
                        cur_blk = next_blk++;
                        JsonValue cb = JsonValue::make_object();
                        cb.set_field("type", "text");
                        cb.set_field("text", "");
                        JsonValue sev = JsonValue::make_object();
                        sev.set_field("index", cur_blk);
                        sev.set_field("content_block", std::move(cb));
                        emit_ant_sse("content_block_start", std::move(sev));
                    }
                    JsonValue td = JsonValue::make_object();
                    td.set_field("type", "text_delta");
                    td.set_field("text", flushed);
                    JsonValue dev = JsonValue::make_object();
                    dev.set_field("index", cur_blk);
                    dev.set_field("delta", std::move(td));
                    emit_ant_sse("content_block_delta", std::move(dev));
                }
                if (stream_ok) {
                    close_blk();
                    if (next_blk == 0) {
                        int64_t bidx = next_blk++;
                        JsonValue cb = JsonValue::make_object();
                        cb.set_field("type", "text");
                        cb.set_field("text", "");
                        JsonValue sev = JsonValue::make_object();
                        sev.set_field("index", bidx);
                        sev.set_field("content_block", std::move(cb));
                        emit_ant_sse("content_block_start", std::move(sev));
                        JsonValue eev = JsonValue::make_object();
                        eev.set_field("index", bidx);
                        emit_ant_sse("content_block_stop", std::move(eev));
                    }
                }
            } else {
                auto collect = [&](const std::vector<AtemEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (ev.kind == AtemEvent::Kind::ReasoningDelta) reasoning_acc += ev.text;
                        else if (ev.kind == AtemEvent::Kind::ContentDelta) content_acc += sf.push(ev.text);
                        else if (ev.kind == AtemEvent::Kind::ToolCall) {
                            if (tool_choice_mode == "none") continue;
                            tool_calls_acc.push_back(ev.tool_call);
                        }
                    }
                };
                greq.on_token = [&](int32_t tok) -> bool {
                    seen_gen_toks.push_back(tok);
                    std::vector<AtemEvent> evs;
                    bool hit_stop = parser.feed_token(tok, evs);
                    collect(evs);
                    return !hit_stop && !sf.stopped;
                };
                try {
                    std::lock_guard<std::mutex> lk(gpu_mu_);
                    gout = cb_.generate_fn(greq);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[glimmer-serve] /v1/messages error: %s\n", e.what());
                    (void)send_anthropic_error(cli, 500, "Internal Server Error", "api_error", e.what(), false);
                    break;
                }
                if (gout.stats.aborted) break;
                std::vector<AtemEvent> tail;
                parser.finish(tail);
                collect(tail);
                content_acc += sf.flush();
            }

            // Register :turn_end full token sequence under signature for exact Turn-2 splicing!
            if (!gout.stats.aborted && use_pc && prefix_cache_ && prefix_cache_->enabled() && !reasoning_acc.empty()) {
                std::lock_guard<std::mutex> lk(gpu_mu_);
                std::vector<int32_t> reas_toks = prompt_ids;
                int reas_n = parser.reasoning_end_token_count();
                if (reas_n > 0 && static_cast<size_t>(reas_n) <= gout.generated_ids.size()) {
                    reas_toks.insert(reas_toks.end(), gout.generated_ids.begin(), gout.generated_ids.begin() + reas_n);
                } else {
                    reas_toks.insert(reas_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                }
                if (active_sig.empty()) {
                    active_sig = prefix_cache_->register_signed_tokens(
                        reas_toks, static_cast<int>(prompt_ids.size()), pinned_date);
                }
                if (sig_meta_.size() >= PrefixCache::kMaxContinuityEntries) sig_meta_.clear();
                sig_meta_[active_sig] = {system_fp, tools_fp, effort};
                std::vector<int32_t> full_toks = prompt_ids;
                full_toks.insert(full_toks.end(), gout.generated_ids.begin(), gout.generated_ids.end());
                prefix_cache_->register_token_sequence(
                    active_sig + ":turn_end", std::move(full_toks),
                    static_cast<int>(prompt_ids.size()), pinned_date);
            }

            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!got_first) ttft_ms = total_ms;
            record_telemetry(stream, prompt_ids.size(), gout, gout.stats.prefill_ms, gout.stats.elapsed_ms, ttft_ms);
            if (gout.stats.aborted) break;

            const char* stop_reason = "end_turn";
            if (!tool_calls_acc.empty()) stop_reason = "tool_use";
            else if (sf.stopped) stop_reason = "stop_sequence";
            else if (static_cast<int>(gout.generated_ids.size()) >= max_tokens) stop_reason = "max_tokens";

            JsonValue usage = compute_anthropic_usage(gout.stats.cached_tokens, gout.generated_ids.size());

            if (stream) {
                if (!stream_ok) break;
                JsonValue delta = JsonValue::make_object();
                delta.set_field("stop_reason", stop_reason);
                if (sf.matched.empty()) delta.set_field("stop_sequence", nullptr);
                else delta.set_field("stop_sequence", sf.matched);
                JsonValue md = JsonValue::make_object();
                md.set_field("delta", std::move(delta));
                md.set_field("usage", std::move(usage));
                emit_ant_sse("message_delta", std::move(md));
                emit_ant_sse("message_stop", JsonValue::make_object());
                if (!stream_ok || !send_http_chunk_end(cli)) break;
            } else {
                JsonValue content_arr = JsonValue::make_array();
                if (!reasoning_acc.empty()) {
                    JsonValue tb = JsonValue::make_object();
                    tb.set_field("type", "thinking");
                    tb.set_field("thinking", reasoning_acc);
                    if (!active_sig.empty()) tb.set_field("signature", active_sig);
                    else tb.set_field("signature", "glmsig_" + sha256_hex(reasoning_acc).substr(0, 32));
                    content_arr.push_back(std::move(tb));
                }
                if (!content_acc.empty() || tool_calls_acc.empty()) {
                    JsonValue tb = JsonValue::make_object();
                    tb.set_field("type", "text");
                    tb.set_field("text", content_acc);
                    content_arr.push_back(std::move(tb));
                }
                for (const auto& tc : tool_calls_acc) {
                    JsonValue ub = JsonValue::make_object();
                    ub.set_field("type", "tool_use");
                    ub.set_field("id", tc.id);
                    ub.set_field("name", tc.name);
                    try {
                        JsonValue parsed_in = JsonParser::parse(tc.arguments_json.empty() ? "{}" : tc.arguments_json, false);
                        ub.set_field("input", parsed_in.is_object() ? std::move(parsed_in) : JsonValue::make_object());
                    } catch (...) {
                        ub.set_field("input", JsonValue::make_object());
                    }
                    content_arr.push_back(std::move(ub));
                }
                JsonValue resp = JsonValue::make_object();
                resp.set_field("id", msg_id);
                resp.set_field("type", "message");
                resp.set_field("role", "assistant");
                resp.set_field("model", resp_model);
                resp.set_field("content", std::move(content_arr));
                resp.set_field("stop_reason", stop_reason);
                if (sf.matched.empty()) resp.set_field("stop_sequence", nullptr);
                else resp.set_field("stop_sequence", sf.matched);
                resp.set_field("usage", std::move(usage));
                if (!send_http_response(cli, 200, "OK", "application/json; charset=utf-8",
                                        dump_json(resp), req.keep_alive)) break;
            }
        } else {
            if (!send_protocol_error(cli, is_anthropic_route, 404, "Not Found",
                                     "Unknown endpoint: " + req.method + " " + path,
                                     "invalid_request_error", "not_found", req.keep_alive)) break;
        }

        if (!req.keep_alive) break;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-serve] unhandled connection error: %s\n", e.what());
        break;
    } catch (...) {
        std::fprintf(stderr, "[glimmer-serve] unhandled unknown connection error\n");
        break;
    }
}

} // namespace glimmer
