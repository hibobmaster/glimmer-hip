#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glimmer {

// Lightweight C++20 JSON DOM with exact raw-slice tracking (for FITQ weights_sha256 & signature)
// and strict duplicate-key detection.
struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;
    std::vector<std::string> key_order; // Preserves original insertion order for Object keys
    // Byte range in the original parsed source string [raw_start, raw_end)
    size_t raw_start = 0;
    size_t raw_end = 0;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) { JsonValue v; v.type = Type::Bool; v.bval = b; return v; }
    static JsonValue make_int(int64_t i) { JsonValue v; v.type = Type::Int; v.ival = i; v.dval = (double)i; return v; }
    static JsonValue make_double(double d) { JsonValue v; v.type = Type::Double; v.dval = d; return v; }
    static JsonValue make_string(std::string s) { JsonValue v; v.type = Type::String; v.sval = std::move(s); return v; }
    static JsonValue make_array() { JsonValue v; v.type = Type::Array; return v; }
    static JsonValue make_object() { JsonValue v; v.type = Type::Object; return v; }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_double() const { return type == Type::Double; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool as_bool() const {
        if (!is_bool()) throw std::runtime_error("JSON: expected bool");
        return bval;
    }
    int64_t as_int() const {
        if (!is_int()) throw std::runtime_error("JSON: expected int");
        return ival;
    }
    double as_double() const {
        if (is_double()) return dval;
        if (is_int()) return static_cast<double>(ival);
        throw std::runtime_error("JSON: expected number");
    }
    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JSON: expected string");
        return sval;
    }
    const std::vector<JsonValue>& as_array() const {
        if (!is_array()) throw std::runtime_error("JSON: expected array");
        return arr;
    }
    const std::map<std::string, JsonValue>& as_object() const {
        if (!is_object()) throw std::runtime_error("JSON: expected object");
        return obj;
    }
    // Returns object keys in insertion order when available (falls back to sorted keys if obj was mutated directly).
    std::vector<std::string> ordered_keys() const {
        if (!is_object()) throw std::runtime_error("JSON: expected object");
        if (key_order.size() == obj.size()) {
            return key_order;
        }
        std::vector<std::string> keys;
        keys.reserve(obj.size());
        for (const auto& [k, _] : obj) keys.push_back(k);
        return keys;
    }
    void set_field(std::string key, JsonValue val) {
        if (!is_object()) {
            type = Type::Object;
            obj.clear();
            key_order.clear();
        }
        auto it = obj.find(key);
        if (it == obj.end()) {
            key_order.push_back(key);
            obj.emplace(std::move(key), std::move(val));
        } else {
            it->second = std::move(val);
        }
    }
    void set_field(std::string key, std::nullptr_t) { set_field(std::move(key), JsonValue::make_null()); }
    void set_field(std::string key, bool v) { set_field(std::move(key), JsonValue::make_bool(v)); }
    void set_field(std::string key, int v) { set_field(std::move(key), JsonValue::make_int(v)); }
    void set_field(std::string key, int64_t v) { set_field(std::move(key), JsonValue::make_int(v)); }
    void set_field(std::string key, double v) { set_field(std::move(key), JsonValue::make_double(v)); }
    void set_field(std::string key, const char* v) { set_field(std::move(key), JsonValue::make_string(v ? v : "")); }
    void set_field(std::string key, std::string v) { set_field(std::move(key), JsonValue::make_string(std::move(v))); }
    void set_field(std::string key, std::string_view v) { set_field(std::move(key), JsonValue::make_string(std::string(v))); }

    bool erase(const std::string& key) {
        if (!is_object()) return false;
        auto it = obj.find(key);
        if (it == obj.end()) return false;
        obj.erase(it);
        for (auto kit = key_order.begin(); kit != key_order.end(); ++kit) {
            if (*kit == key) {
                key_order.erase(kit);
                break;
            }
        }
        return true;
    }

    void push_back(JsonValue val) {
        if (!is_array()) {
            type = Type::Array;
            arr.clear();
        }
        arr.push_back(std::move(val));
    }

    bool empty() const {
        if (is_array()) return arr.empty();
        if (is_object()) return obj.empty();
        if (is_string()) return sval.empty();
        return is_null();
    }

    size_t size() const {
        if (is_array()) return arr.size();
        if (is_object()) return obj.size();
        if (is_string()) return sval.size();
        return 0;
    }

    const JsonValue* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }

    bool contains(const std::string& key) const {
        return is_object() && obj.find(key) != obj.end();
    }
    const JsonValue& at(const std::string& key) const {
        if (!is_object()) throw std::runtime_error("JSON: expected object for key " + key);
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error("JSON: missing key '" + key + "'");
        return it->second;
    }

    static std::string escape_string(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 2);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump(bool sort_keys = false) const {
        std::string out;
        dump_into(out, sort_keys);
        return out;
    }

    void dump_into(std::string& out, bool sort_keys = false) const {
        switch (type) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += (bval ? "true" : "false"); break;
            case Type::Int: out += std::to_string(ival); break;
            case Type::Double: {
                if (!std::isfinite(dval)) { out += "null"; break; }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", dval);
                out += buf;
                break;
            }
            case Type::String: out += escape_string(sval); break;
            case Type::Array: {
                out.push_back('[');
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    arr[i].dump_into(out, sort_keys);
                }
                out.push_back(']');
                break;
            }
            case Type::Object: {
                out.push_back('{');
                bool first = true;
                if (!sort_keys && key_order.size() == obj.size()) {
                    for (const auto& k : key_order) {
                        if (!first) out.push_back(',');
                        first = false;
                        out += escape_string(k);
                        out.push_back(':');
                        obj.at(k).dump_into(out, sort_keys);
                    }
                } else {
                    for (const auto& [k, v] : obj) {
                        if (!first) out.push_back(',');
                        first = false;
                        out += escape_string(k);
                        out.push_back(':');
                        v.dump_into(out, sort_keys);
                    }
                }
                out.push_back('}');
                break;
            }
        }
    }
};

class JsonParser {
public:
    static JsonValue parse(std::string_view src, bool forbid_duplicate_keys = true) {
        JsonParser p(src, forbid_duplicate_keys);
        p.skip_ws();
        JsonValue v = p.parse_value();
        p.skip_ws();
        if (p.pos_ != p.src_.size()) {
            throw std::runtime_error("JSON: trailing characters at offset " + std::to_string(p.pos_));
        }
        return v;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;
    bool forbid_dup_ = true;

    JsonParser(std::string_view s, bool dup) : src_(s), forbid_dup_(dup) {}

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("JSON: unexpected EOF");
        return src_[pos_];
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("JSON: truncated \\u escape");
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else throw std::runtime_error("JSON: invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string parse_string_raw() {
        if (peek() != '"') throw std::runtime_error("JSON: expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) {
                throw std::runtime_error("JSON: unescaped control character in string");
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON: truncated escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint16_t u1 = parse_hex4();
                        if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint16_t u2 = parse_hex4();
                                if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                                    uint32_t cp = 0x10000u + ((uint32_t(u1 - 0xD800) << 10) | uint32_t(u2 - 0xDC00));
                                    append_utf8(out, cp);
                                } else {
                                    throw std::runtime_error("JSON: invalid surrogate pair");
                                }
                            } else {
                                throw std::runtime_error("JSON: unpaired high surrogate");
                            }
                        } else {
                            append_utf8(out, u1);
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error(std::string("JSON: invalid escape \\") + e);
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
            throw std::runtime_error("JSON: invalid number");
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
                throw std::runtime_error("JSON: invalid fraction");
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
                throw std::runtime_error("JSON: invalid exponent");
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        std::string tmp(src_.substr(start, pos_ - start));
        JsonValue v;
        v.raw_start = start;
        v.raw_end = pos_;
        if (is_float) {
            v.type = JsonValue::Type::Double;
            v.dval = std::strtod(tmp.c_str(), nullptr);
        } else {
            char* endp = nullptr;
            errno = 0;
            long long iv = std::strtoll(tmp.c_str(), &endp, 10);
            if (errno == ERANGE) {
                v.type = JsonValue::Type::Double;
                v.dval = std::strtod(tmp.c_str(), nullptr);
            } else {
                v.type = JsonValue::Type::Int;
                v.ival = static_cast<int64_t>(iv);
                v.dval = static_cast<double>(iv);
            }
        }
        return v;
    }

    JsonValue parse_value() {
        skip_ws();
        size_t start = pos_;
        char c = peek();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.sval = parse_string_raw();
            v.raw_start = start;
            v.raw_end = pos_;
            return v;
        }
        if (c == '{') {
            ++pos_;
            JsonValue v;
            v.type = JsonValue::Type::Object;
            v.raw_start = start;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                v.raw_end = pos_;
                return v;
            }
            while (true) {
                skip_ws();
                std::string k = parse_string_raw();
                skip_ws();
                if (peek() != ':') throw std::runtime_error("JSON: expected ':'");
                ++pos_;
                JsonValue val = parse_value();
                if (forbid_dup_ && v.obj.find(k) != v.obj.end()) {
                    throw std::runtime_error("JSON: duplicate key '" + k + "'");
                }
                auto it = v.obj.find(k);
                if (it == v.obj.end()) {
                    v.key_order.push_back(k);
                    v.obj.emplace(std::move(k), std::move(val));
                } else {
                    it->second = std::move(val);
                }
                skip_ws();
                char sep = peek();
                if (sep == ',') { ++pos_; continue; }
                if (sep == '}') { ++pos_; break; }
                throw std::runtime_error("JSON: expected ',' or '}'");
            }
            v.raw_end = pos_;
            return v;
        }
        if (c == '[') {
            ++pos_;
            JsonValue v;
            v.type = JsonValue::Type::Array;
            v.raw_start = start;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                v.raw_end = pos_;
                return v;
            }
            while (true) {
                v.arr.push_back(parse_value());
                skip_ws();
                char sep = peek();
                if (sep == ',') { ++pos_; continue; }
                if (sep == ']') { ++pos_; break; }
                throw std::runtime_error("JSON: expected ',' or ']'");
            }
            v.raw_end = pos_;
            return v;
        }
        if (c == 't') {
            if (src_.substr(pos_, 4) != "true") throw std::runtime_error("JSON: invalid token");
            pos_ += 4;
            JsonValue v = JsonValue::make_bool(true);
            v.raw_start = start; v.raw_end = pos_;
            return v;
        }
        if (c == 'f') {
            if (src_.substr(pos_, 5) != "false") throw std::runtime_error("JSON: invalid token");
            pos_ += 5;
            JsonValue v = JsonValue::make_bool(false);
            v.raw_start = start; v.raw_end = pos_;
            return v;
        }
        if (c == 'n') {
            if (src_.substr(pos_, 4) != "null") throw std::runtime_error("JSON: invalid token");
            pos_ += 4;
            JsonValue v = JsonValue::make_null();
            v.raw_start = start; v.raw_end = pos_;
            return v;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error(std::string("JSON: unexpected character '") + c + "'");
    }
};

} // namespace glimmer
