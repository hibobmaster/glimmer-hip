#include "tokenizer.hpp"
#include "unicode_tables.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;

namespace glimmer {

namespace {

inline std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 codepoint at s[pos], advancing pos
inline uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    ++pos;
    return 0xFFFDu;
}

// Streaming JSON scanner for 27 MB tokenizer.json (avoids huge DOM allocations)
class FastTokJson {
public:
    FastTokJson(const char* data, size_t len) : s_(data), len_(len) {}

    void skip_ws() {
        while (pos_ < len_ && static_cast<unsigned char>(s_[pos_]) <= 32) ++pos_;
    }

    char peek() {
        skip_ws();
        return pos_ < len_ ? s_[pos_] : '\0';
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= len_ || s_[pos_] != c) {
            throw std::runtime_error(std::string("tokenizer.json: expected '") + c +
                                     "' at offset " + std::to_string(pos_));
        }
        ++pos_;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\' && pos_ < len_) {
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) throw std::runtime_error("tokenizer.json: truncated \\u");
                        uint32_t cp = (hex_val(s_[pos_]) << 12) | (hex_val(s_[pos_ + 1]) << 8) |
                                      (hex_val(s_[pos_ + 2]) << 4) | hex_val(s_[pos_ + 3]);
                        pos_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= len_ &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = (hex_val(s_[pos_ + 2]) << 12) | (hex_val(s_[pos_ + 3]) << 8) |
                                          (hex_val(s_[pos_ + 4]) << 4) | hex_val(s_[pos_ + 5]);
                            pos_ += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        out += cp_to_utf8(cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos_ < len_ && s_[pos_] == '-') { neg = true; ++pos_; }
        int64_t v = 0;
        while (pos_ < len_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
            v = v * 10 + (s_[pos_++] - '0');
        }
        return neg ? -v : v;
    }

    bool parse_bool() {
        skip_ws();
        if (pos_ + 4 <= len_ && std::memcmp(s_ + pos_, "true", 4) == 0) { pos_ += 4; return true; }
        if (pos_ + 5 <= len_ && std::memcmp(s_ + pos_, "false", 5) == 0) { pos_ += 5; return false; }
        skip_value();
        return false;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') { ++pos_; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++pos_; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') { ++pos_; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { ++pos_; continue; }
                expect(']');
                break;
            }
        } else {
            while (pos_ < len_ && s_[pos_] != ',' && s_[pos_] != '}' && s_[pos_] != ']' &&
                   static_cast<unsigned char>(s_[pos_]) > 32) {
                ++pos_;
            }
        }
    }

private:
    const char* s_;
    size_t len_;
    size_t pos_ = 0;
};

struct CpPos {
    uint32_t cp;
    size_t byte_off;
};

inline bool is_class_A(uint32_t cp) {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return unicode::is_upper_title(cp) || unicode::is_other_letter(cp) || unicode::is_mark(cp);
}

inline bool is_class_B(uint32_t cp) {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return unicode::is_lower(cp) || unicode::is_other_letter(cp) || unicode::is_mark(cp);
}

inline bool is_non_crlf_non_LN(uint32_t cp) {
    // [^\r\n\p{L}\p{N}]
    return cp != '\r' && cp != '\n' && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

inline bool is_non_ws_non_LN(uint32_t cp) {
    // [^\s\p{L}\p{N}]
    return !unicode::is_space(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

// Match optional (?i:'s|'t|'re|'ve|'m|'ll|'d) starting at idx; returns new idx
inline size_t match_contraction(const std::vector<CpPos>& cps, size_t idx) {
    size_t n = cps.size();
    if (idx + 1 >= n || cps[idx].cp != '\'') return idx;
    auto low = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };
    uint32_t c1 = low(cps[idx + 1].cp);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return idx + 2;
    if (idx + 2 < n) {
        uint32_t c2 = low(cps[idx + 2].cp);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return idx + 3;
        }
    }
    return idx;
}

// Try Branch 1 body: A* B+ contraction? starting at `s` (returns end > s or 0 on fail)
inline size_t match_branch1_body(const std::vector<CpPos>& cps, size_t s) {
    size_t n = cps.size();
    size_t p1 = s;
    while (p1 < n && is_class_A(cps[p1].cp)) ++p1;
    size_t p2 = p1;
    while (p2 < n && is_class_B(cps[p2].cp)) ++p2;
    size_t end = 0;
    if (p2 > p1) {
        end = p2;
    } else {
        // Backtrack over trailing A's to find the rightmost char that also belongs to B (Lm|Lo|M)
        for (size_t k = p1; k > s; --k) {
            if (is_class_B(cps[k - 1].cp)) {
                end = k;
                break;
            }
        }
    }
    if (end == 0) return 0;
    return match_contraction(cps, end);
}

// Try Branch 2 body: A+ B* contraction? starting at `s` (returns end > s or 0 on fail)
inline size_t match_branch2_body(const std::vector<CpPos>& cps, size_t s) {
    size_t n = cps.size();
    size_t p1 = s;
    while (p1 < n && is_class_A(cps[p1].cp)) ++p1;
    if (p1 == s) return 0;
    size_t p2 = p1;
    while (p2 < n && is_class_B(cps[p2].cp)) ++p2;
    return match_contraction(cps, p2);
}

// Exact o200k_base pre-tokenizer regex scanner over UTF-8 segment
void split_o200k(std::string_view text, std::vector<std::string_view>& out) {
    if (text.empty()) return;
    std::vector<CpPos> cps;
    cps.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t start = pos;
        uint32_t cp = next_utf8_cp(text, pos);
        cps.push_back({cp, start});
    }
    const size_t n = cps.size();
    auto byte_end = [&](size_t idx) -> size_t {
        return (idx < n) ? cps[idx].byte_off : text.size();
    };

    size_t i = 0;
    while (i < n) {
        size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+contraction?
        if (is_non_crlf_non_LN(cps[i].cp) && i + 1 < n) {
            end = match_branch1_body(cps, i + 1);
        }
        if (end == 0) {
            end = match_branch1_body(cps, i);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*contraction?
        if (end == 0) {
            if (is_non_crlf_non_LN(cps[i].cp) && i + 1 < n) {
                end = match_branch2_body(cps, i + 1);
            }
            if (end == 0) {
                end = match_branch2_body(cps, i);
            }
        }

        // Branch 3: \p{N}{1,3}
        if (end == 0 && unicode::is_number(cps[i].cp)) {
            size_t j = i + 1;
            while (j < n && j < i + 3 && unicode::is_number(cps[j].cp)) ++j;
            end = j;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            size_t s = i;
            if (cps[i].cp == ' ' && i + 1 < n && is_non_ws_non_LN(cps[i + 1].cp)) {
                s = i + 1;
            }
            if (is_non_ws_non_LN(cps[s].cp)) {
                size_t j = s + 1;
                while (j < n && is_non_ws_non_LN(cps[j].cp)) ++j;
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n' || cps[j].cp == '/')) ++j;
                end = j;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (end == 0 && unicode::is_space(cps[i].cp)) {
            size_t j = i;
            size_t last_nl = 0;
            while (j < n && unicode::is_space(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j + 1;
                ++j;
            }
            if (last_nl > i) {
                end = last_nl;
            } else {
                // Branch 6: \s+(?!\S)
                if (j == n) {
                    end = n; // trailing spaces to EOF
                } else if (j > i + 1) {
                    end = j - 1; // leave 1 space attached to next non-space token
                } else {
                    // Branch 7: \s+
                    end = j;
                }
            }
        }

        if (end <= i) end = i + 1; // safety fallback
        out.push_back(text.substr(cps[i].byte_off, byte_end(end) - cps[i].byte_off));
        i = end;
    }
}

} // namespace

void BpeTokenizer::init_byte_level_tables() {
    cp_to_byte_.clear();
    std::vector<uint32_t> bs;
    for (uint32_t b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (uint32_t b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (uint32_t b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<uint32_t> cs = bs;
    bool present[256] = {};
    for (uint32_t b : bs) present[b] = true;
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        if (!present[b]) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        byte_to_utf8_[bs[i]] = cp_to_utf8(cs[i]);
        cp_to_byte_[cs[i]] = static_cast<uint8_t>(bs[i]);
    }
}

std::string BpeTokenizer::token_to_raw_bytes(const std::string& tok) const {
    std::string raw;
    raw.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = next_utf8_cp(tok, pos);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            raw.push_back(static_cast<char>(it->second));
        } else {
            raw += cp_to_utf8(cp);
        }
    }
    return raw;
}

void BpeTokenizer::load(const std::string& path_or_dir) {
    init_byte_level_tables();
    std::string path = path_or_dir;
    if (fs::is_directory(path)) path += "/tokenizer.json";

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("BpeTokenizer: cannot open " + path);
    size_t fsize = static_cast<size_t>(ifs.tellg());
    std::string buf(fsize, '\0');
    ifs.seekg(0);
    if (!ifs.read(buf.data(), static_cast<std::streamsize>(fsize))) {
        throw std::runtime_error("BpeTokenizer: read failed on " + path);
    }

    vocab_.clear();
    vocab_.reserve(210000);
    merges_.clear();
    merges_.reserve(450000);
    specials_.clear();
    special_map_.clear();
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    max_special_len_ = 0;
    ignore_merges_ = true;

    int32_t max_id = -1;
    std::vector<std::pair<std::string, std::string>> raw_merges;
    raw_merges.reserve(450000);

    FastTokJson jp(buf.data(), buf.size());
    jp.expect('{');
    while (jp.peek() != '}') {
        std::string key = jp.parse_string();
        jp.expect(':');
        if (key == "added_tokens") {
            jp.expect('[');
            while (jp.peek() != ']') {
                jp.expect('{');
                SpecialEntry se{"", -1, false};
                while (jp.peek() != '}') {
                    std::string ak = jp.parse_string();
                    jp.expect(':');
                    if (ak == "id") se.id = static_cast<int32_t>(jp.parse_int());
                    else if (ak == "content") se.text = jp.parse_string();
                    else if (ak == "special") se.special = jp.parse_bool();
                    else jp.skip_value();
                    if (jp.peek() == ',') jp.expect(',');
                }
                jp.expect('}');
                if (se.id >= 0 && !se.text.empty()) {
                    specials_.push_back(std::move(se));
                    max_id = std::max(max_id, specials_.back().id);
                }
                if (jp.peek() == ',') jp.expect(',');
            }
            jp.expect(']');
        } else if (key == "model") {
            jp.expect('{');
            while (jp.peek() != '}') {
                std::string mk = jp.parse_string();
                jp.expect(':');
                if (mk == "ignore_merges") {
                    ignore_merges_ = jp.parse_bool();
                } else if (mk == "vocab") {
                    jp.expect('{');
                    while (jp.peek() != '}') {
                        std::string tok = jp.parse_string();
                        jp.expect(':');
                        int32_t id = static_cast<int32_t>(jp.parse_int());
                        vocab_.emplace(std::move(tok), id);
                        max_id = std::max(max_id, id);
                        if (jp.peek() == ',') jp.expect(',');
                    }
                    jp.expect('}');
                } else if (mk == "merges") {
                    jp.expect('[');
                    while (jp.peek() != ']') {
                        if (jp.peek() == '[') {
                            jp.expect('[');
                            std::string a = jp.parse_string();
                            jp.expect(',');
                            std::string b = jp.parse_string();
                            jp.expect(']');
                            raw_merges.emplace_back(std::move(a), std::move(b));
                        } else {
                            std::string m = jp.parse_string();
                            size_t sp = m.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(m.substr(0, sp), m.substr(sp + 1));
                            }
                        }
                        if (jp.peek() == ',') jp.expect(',');
                    }
                    jp.expect(']');
                } else {
                    jp.skip_value();
                }
                if (jp.peek() == ',') jp.expect(',');
            }
            jp.expect('}');
        } else {
            jp.skip_value();
        }
        if (jp.peek() == ',') jp.expect(',');
    }
    jp.expect('}');

    // Build id_to_token_ and id_to_raw_bytes_
    id_to_token_.assign(static_cast<size_t>(max_id + 1), {});
    id_to_raw_bytes_.assign(static_cast<size_t>(max_id + 1), {});
    is_special_.assign(static_cast<size_t>(max_id + 1), 0);

    for (const auto& [tok, id] : vocab_) {
        id_to_token_[id] = tok;
        id_to_raw_bytes_[id] = token_to_raw_bytes(tok);
    }
    for (const auto& se : specials_) {
        id_to_token_[se.id] = se.text;
        id_to_raw_bytes_[se.id] = se.text;
        is_special_[se.id] = se.special ? 1 : 0;
        special_map_[se.text] = se.id;
        special_first_byte_[static_cast<uint8_t>(se.text[0])] = true;
        max_special_len_ = std::max(max_special_len_, se.text.size());
    }

    // Build single-byte token ID table
    for (int b = 0; b < 256; ++b) {
        auto it = vocab_.find(byte_to_utf8_[b]);
        if (it == vocab_.end()) {
            throw std::runtime_error("BpeTokenizer: missing byte token " + std::to_string(b));
        }
        byte_to_id_[b] = it->second;
    }

    // Build integer-pair merge table
    for (uint32_t rank = 0; rank < raw_merges.size(); ++rank) {
        auto ita = vocab_.find(raw_merges[rank].first);
        auto itb = vocab_.find(raw_merges[rank].second);
        if (ita == vocab_.end() || itb == vocab_.end()) continue;
        std::string ab = raw_merges[rank].first + raw_merges[rank].second;
        auto itab = vocab_.find(ab);
        if (itab == vocab_.end()) continue;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                       static_cast<uint32_t>(itb->second);
        merges_.emplace(key, MergeEntry{rank, itab->second});
    }
}

void BpeTokenizer::encode_pretoken(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    // Convert raw UTF-8 bytes to ByteLevel unicode string
    std::string bl;
    bl.reserve(chunk.size() * 2);
    for (unsigned char b : chunk) bl += byte_to_utf8_[b];

    if (ignore_merges_) {
        auto it = vocab_.find(bl);
        if (it != vocab_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Start with single-byte token IDs
    std::vector<int32_t> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) syms.push_back(byte_to_id_[b]);

    // Standard BPE lowest-rank merge loop (fast because pre-tokens are short, typically 1-16 bytes)
    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t best_id = -1;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                           static_cast<uint32_t>(syms[i + 1]);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_id = it->second.merged_id;
                best_pos = i;
            }
        }
        if (best_id < 0) break;

        // Merge all non-overlapping occurrences of the winning pair (syms[best_pos], syms[best_pos+1])
        int32_t a = syms[best_pos];
        int32_t b = syms[best_pos + 1];
        size_t w = 0;
        for (size_t r = 0; r < syms.size(); ) {
            if (r + 1 < syms.size() && syms[r] == a && syms[r + 1] == b) {
                syms[w++] = best_id;
                r += 2;
            } else {
                syms[w++] = syms[r++];
            }
        }
        syms.resize(w);
    }

    out.insert(out.end(), syms.begin(), syms.end());
}

void BpeTokenizer::encode_segment_bpe(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    std::vector<std::string_view> pieces;
    pieces.reserve(seg.size() / 3 + 4);
    split_o200k(seg, pieces);
    for (std::string_view p : pieces) {
        encode_pretoken(p, out);
    }
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);

    if (!parse_special || specials_.empty()) {
        if (add_bos) out.push_back(kBosId);
        encode_segment_bpe(text, out);
        return out;
    }

    size_t seg_start = 0;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        unsigned char c = static_cast<unsigned char>(text[pos]);
        if (special_first_byte_[c]) {
            // Fast check for <|...|> pattern (all 2048 added_tokens in Muse-Glimmer are <|...|>)
            int32_t matched_id = -1;
            size_t matched_len = 0;
            if (c == '<' && pos + 3 < n && text[pos + 1] == '|') {
                size_t search_lim = std::min(n, pos + max_special_len_);
                size_t close = text.find("|>", pos + 2);
                if (close != std::string_view::npos && close + 2 <= search_lim) {
                    std::string cand(text.substr(pos, close + 2 - pos));
                    auto it = special_map_.find(cand);
                    if (it != special_map_.end()) {
                        matched_id = it->second;
                        matched_len = cand.size();
                    }
                }
            }
            if (matched_id < 0) {
                // General fallback longest-match for any non-<|...|> added token
                size_t max_l = std::min(max_special_len_, n - pos);
                for (size_t len = max_l; len >= 1; --len) {
                    auto it = special_map_.find(std::string(text.substr(pos, len)));
                    if (it != special_map_.end()) {
                        matched_id = it->second;
                        matched_len = len;
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                if (pos > seg_start) {
                    encode_segment_bpe(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                seg_start = pos;
                continue;
            }
        }
        ++pos;
    }

    if (seg_start < n) {
        encode_segment_bpe(text.substr(seg_start, n - seg_start), out);
    }

    if (add_bos && (out.empty() || out[0] != kBosId)) {
        out.insert(out.begin(), kBosId);
    }
    return out;
}

std::string BpeTokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return {};
    if (skip_special_tokens && is_special_[id]) return {};
    return id_to_raw_bytes_[id];
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) continue;
        if (skip_special_tokens && is_special_[id]) continue;
        out += id_to_raw_bytes_[id];
    }
    return out;
}

bool BpeTokenizer::is_special_token(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[id] != 0;
}

const std::string& BpeTokenizer::token_string(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return kEmpty;
    return id_to_token_[id];
}

std::string BpeTokenizer::Utf8StreamDecoder::push(std::string_view raw_bytes) {
    pending_.append(raw_bytes.data(), raw_bytes.size());
    // Find longest complete valid UTF-8 prefix
    size_t valid_end = 0;
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        uint8_t b = static_cast<uint8_t>(pending_[i]);
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else {
            // Invalid leading byte -> emit replacement char and skip 1 byte
            valid_end = i + 1;
            ++i;
            continue;
        }
        if (i + need > n) break; // incomplete trailing multi-byte sequence -> hold in pending_
        i += need;
        valid_end = i;
    }
    std::string emit = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return emit;
}

std::string BpeTokenizer::Utf8StreamDecoder::flush() {
    std::string rem;
    rem.swap(pending_);
    return rem;
}

} // namespace glimmer
