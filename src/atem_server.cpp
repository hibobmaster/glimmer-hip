#include "atem_server.hpp"

#include "prefix_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <set>
#include <sstream>
#include <stdexcept>

namespace glimmer {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string json_stringify_impl(const JsonValue& v, bool preserve_order) {
    switch (v.type) {
        case JsonValue::Type::Null:
            return "null";
        case JsonValue::Type::Bool:
            return v.as_bool() ? "true" : "false";
        case JsonValue::Type::Int:
            return std::to_string(v.as_int());
        case JsonValue::Type::Double: {
            char buf[64];
            double dv = v.as_double();
            if (std::isfinite(dv)) {
                std::snprintf(buf, sizeof(buf), "%.17g", dv);
                return std::string(buf);
            }
            return "null";
        }
        case JsonValue::Type::String:
            return json_escape(v.as_string());
        case JsonValue::Type::Array: {
            std::string out = "[";
            const auto& arr = v.as_array();
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out += ", ";
                out += json_stringify_impl(arr[i], preserve_order);
            }
            out.push_back(']');
            return out;
        }
        case JsonValue::Type::Object: {
            std::string out = "{";
            bool first = true;
            if (preserve_order) {
                for (const auto& k : v.ordered_keys()) {
                    if (!first) out += ", ";
                    first = false;
                    out += json_escape(k);
                    out += ": ";
                    out += json_stringify_impl(v.at(k), true);
                }
            } else {
                for (const auto& [k, val] : v.as_object()) {
                    if (!first) out += ", ";
                    first = false;
                    out += json_escape(k);
                    out += ": ";
                    out += json_stringify_impl(val, false);
                }
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

std::string json_stringify(const JsonValue& v) {
    return json_stringify_impl(v, /*preserve_order=*/false);
}

std::string json_stringify_ordered(const JsonValue& v) {
    return json_stringify_impl(v, /*preserve_order=*/true);
}

namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return s;
}

std::string trim_ws(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

// Exact macros from chat_template.jinja
std::string tmpl_esc(std::string_view value) {
    std::string s(value);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string tmpl_esc_header(std::string_view value) {
    std::string s = tmpl_esc(value);
    s = replace_all(std::move(s), "\r", " ");
    s = replace_all(std::move(s), "\n", " ");
    return s;
}

std::string tmpl_esc_attr(std::string_view value) {
    std::string s = tmpl_esc_header(value);
    s = replace_all(std::move(s), "&", "&amp;");
    s = replace_all(std::move(s), "\"", "&quot;");
    s = replace_all(std::move(s), "'", "&#39;");
    s = replace_all(std::move(s), "<", "&lt;");
    s = replace_all(std::move(s), ">", "&gt;");
    return s;
}

std::string tmpl_render_content(const JsonValue* content) {
    if (!content || content->is_null()) return "";
    if (content->is_string()) return tmpl_esc(content->as_string());
    if (content->is_array()) {
        std::string out;
        for (const auto& part : content->as_array()) {
            if (!part.is_object()) continue;
            std::string pt = part.contains("type") && part.at("type").is_string() ? part.at("type").as_string() : "";
            if (pt == "image" || pt == "input_image" || pt == "image_url") {
                out += "<|patch|>";
            } else if (pt == "video" || pt == "input_video" || pt == "video_url") {
                out += "<|video|>";
            } else if (pt == "text" || pt == "input_text" || pt == "output_text") {
                if (part.contains("text") && part.at("text").is_string()) {
                    out += tmpl_esc(part.at("text").as_string());
                }
            }
        }
        return out;
    }
    return tmpl_esc(json_stringify(*content));
}

std::string tmpl_render_atem_tc(const JsonValue& tc) {
    if (!tc.is_object() || !tc.contains("function")) {
        throw std::invalid_argument("tool_call missing 'function' object");
    }
    const auto& fn = tc.at("function");
    std::string fn_name = fn.at("name").as_string();
    JsonValue parsed_args;
    const JsonValue* args = nullptr;
    if (fn.contains("arguments")) {
        const auto& a = fn.at("arguments");
        if (a.is_object()) {
            args = &a;
        } else if (a.is_string()) {
            // OpenAI API sends arguments as a JSON string — deserialize it!
            std::string trimmed = trim_ws(a.as_string());
            if (trimmed.empty()) {
                parsed_args = JsonValue::make_object();
                args = &parsed_args;
            } else {
                parsed_args = JsonParser::parse(trimmed);
                if (!parsed_args.is_object()) {
                    throw std::invalid_argument("tool_call.function.arguments JSON string must decode to an object");
                }
                args = &parsed_args;
            }
        } else {
            throw std::invalid_argument("tool_call.function.arguments must be object or JSON string");
        }
    }

    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + tmpl_esc_attr(fn_name) + "\">\n";
    if (args) {
        for (const auto& k : args->ordered_keys()) {
            const auto& v = args->at(k);
            out += "<atem:parameter name=\"" + tmpl_esc_attr(k) + "\">";
            if (v.is_bool()) {
                out += v.as_bool() ? "true" : "false";
            } else if (v.is_null()) {
                out += "null";
            } else if (v.is_object() || v.is_array()) {
                out += tmpl_esc(json_stringify_ordered(v));
            } else if (v.is_string()) {
                out += tmpl_esc(v.as_string());
            } else {
                out += tmpl_esc(json_stringify_ordered(v));
            }
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string tmpl_fn_line(const std::string& name, const JsonValue& fn, bool deferred) {
    std::string desc;
    if (fn.contains("description") && fn.at("description").is_string()) {
        desc = fn.at("description").as_string();
    }
    if (deferred) {
        std::string d = desc + " [deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + tmpl_esc(json_escape(name)) +
               ", \"description\": " + tmpl_esc(json_escape(d)) + ", \"defer_loading\": true}";
    }
    std::string p_str;
    if (!fn.contains("parameters") || !fn.at("parameters").is_object() || fn.at("parameters").as_object().empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else {
        const auto& p = fn.at("parameters");
        std::string raw_p = json_stringify(p);
        if (!p.contains("additionalProperties") && !raw_p.empty() && raw_p.back() == '}') {
            raw_p.pop_back();
            raw_p += ", \"additionalProperties\": false}";
        }
        p_str = std::move(raw_p);
    }
    return "\n{\"name\": " + tmpl_esc(json_escape(name)) +
           ", \"description\": " + tmpl_esc(json_escape(desc)) +
           ", \"parameters\": " + tmpl_esc(p_str) + "}";
}

std::string tmpl_render_tool_defs(const JsonValue& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
           "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
           "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
           "parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta, fns;
    bool loose = false;
    for (const auto& tool : tools.as_array()) {
        if (!tool.is_object()) continue;
        bool is_ns = tool.contains("type") && tool.at("type").is_string() && tool.at("type").as_string() == "namespace";
        if (is_ns) {
            bool ns_def = tool.contains("defer_loading") && tool.at("defer_loading").is_bool() &&
                          tool.at("defer_loading").as_bool();
            std::string ns_name = tool.at("name").as_string();
            std::string ns_desc = (tool.contains("description") && tool.at("description").is_string())
                                      ? tool.at("description").as_string() : "";
            if (ns_def) {
                ns_desc = (ns_desc.empty() ? "" : ns_desc + " ") + "[deferred: use tool_search to discover functions]";
            }
            meta += "\n{\"name\": " + tmpl_esc(json_escape(ns_name)) +
                    ", \"description\": " + tmpl_esc(json_escape(ns_desc)) +
                    (ns_def ? ", \"has_deferred_functions\": true}" : "}");
            if (tool.contains("tools") && tool.at("tools").is_array()) {
                bool any_t = false, any_f = false;
                for (const auto& m : tool.at("tools").as_array()) {
                    const auto& mfn = m.contains("function") ? m.at("function") : m;
                    bool is_explicit_false = mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool() &&
                                             !mfn.at("defer_loading").as_bool();
                    if (!is_explicit_false) any_t = true;
                    else any_f = true;
                }
                for (const auto& m : tool.at("tools").as_array()) {
                    const auto& mfn = m.contains("function") ? m.at("function") : m;
                    bool is_explicit_false = mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool() &&
                                             !mfn.at("defer_loading").as_bool();
                    bool eager = any_t && any_f && is_explicit_false;
                    bool mdef = mfn.contains("defer_loading") && mfn.at("defer_loading").is_bool() &&
                                mfn.at("defer_loading").as_bool();
                    if (!ns_def || eager) {
                        fns += tmpl_fn_line(ns_name + "." + mfn.at("name").as_string(), mfn, ns_def ? !eager : mdef);
                    }
                }
            }
        } else {
            const auto& fn = tool.contains("function") ? tool.at("function") : tool;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            bool def = fn.contains("defer_loading") && fn.at("defer_loading").is_bool() &&
                       fn.at("defer_loading").as_bool();
            fns += tmpl_fn_line(fn.at("name").as_string(), fn, def);
        }
    }

    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
           "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
           "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
           "than `example_tool_name_1.example_function_name_1`)\n\n"
           "to=example_tool_name_1.example_function_name_1\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
           "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "to=example_tool_name_2.example_function_name_2\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
           "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n\"multiple\" lines\n</atem:parameter>\n"
           "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "Tool Use Constraints:\n"
           "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
           "across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string tmpl_render_valid_recipients(const JsonValue* tools) {
    bool has_tools = (tools && tools->is_array() && !tools->as_array().empty());
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    std::string out;
    out += "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
           "including messages sent to the user before or between tool calls.\n";
    if (has_tools) {
        std::set<std::string> tool_recips;
        bool has_loose = false;
        for (const auto& tool : tools->as_array()) {
            if (!tool.is_object()) continue;
            bool is_ns = tool.contains("type") && tool.at("type").is_string() && tool.at("type").as_string() == "namespace";
            if (is_ns) {
                tool_recips.insert(tool.at("name").as_string() + ".*");
            } else if (!has_loose) {
                const auto& fn = tool.contains("function") ? tool.at("function") : tool;
                tool_recips.insert("[func_name] (e.g., " + fn.at("name").as_string() + ")");
                has_loose = true;
            }
        }
        for (const auto& nm : tool_recips) {
            recipients.push_back("\"" + tmpl_esc_header(nm) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
           "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
    out += "# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string today_yyyy_mm_dd() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday);
    return std::string(buf);
}

bool looks_like_json_number(std::string_view s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') ++i;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    if (s[i] == '0' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) return false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return i == s.size();
}

} // namespace

std::string render_chat_template(
    const JsonValue& messages,
    const JsonValue* tools,
    const JsonValue* response_format,
    const ChatTemplateOptions& opts) {
    if (!messages.is_array()) {
        throw std::invalid_argument("messages must be a JSON array");
    }

    static const std::unordered_map<std::string, int> kEffortMap = {
        {"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512},
    };
    auto it_eff = kEffortMap.find(opts.reasoning_effort);
    if (it_eff == kEffortMap.end()) {
        throw std::invalid_argument(
            "Unsupported reasoning_effort: " + opts.reasoning_effort +
            ". Expected one of: low, medium, high, xhigh.");
    }
    const int strength = it_eff->second;
    const bool has_tools = (tools && tools->is_array() && !tools->as_array().empty());

    const auto& msgs = messages.as_array();
    size_t rest_start = 0;
    std::string instructions;
    bool has_instructions = false;
    if (!msgs.empty() && msgs[0].is_object() && msgs[0].contains("role")) {
        const std::string& r0 = msgs[0].at("role").as_string();
        if (r0 == "system" || r0 == "developer") {
            const JsonValue* c0 = msgs[0].contains("content") ? &msgs[0].at("content") : nullptr;
            instructions = tmpl_render_content(c0);
            instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
            instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
            instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
            has_instructions = !instructions.empty();
            rest_start = 1;
        }
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: " + opts.cutoff_date + ".");
    std::string cur_date = opts.current_date.empty() ? today_yyyy_mm_dd() : opts.current_date;
    if (!cur_date.empty()) {
        sys_parts.push_back("Current date: " + cur_date + ".");
    }
    if (has_instructions) {
        sys_parts.push_back(instructions);
    }
    if (has_tools) {
        sys_parts.push_back(trim_ws(tmpl_render_tool_defs(*tools)));
    }
    if (response_format && response_format->is_object() &&
        response_format->contains("type") && response_format->at("type").is_string()) {
        const std::string& rf_type = response_format->at("type").as_string();
        if (rf_type == "json_object") {
            sys_parts.push_back(
                "In your final response to the user's latest message the output must be a valid JSON object.");
        } else if (rf_type == "json_schema") {
            const JsonValue* schema_obj = nullptr;
            if (response_format->contains("json_schema") && response_format->at("json_schema").is_object() &&
                response_format->at("json_schema").contains("schema") &&
                response_format->at("json_schema").at("schema").is_object()) {
                schema_obj = &response_format->at("json_schema").at("schema");
            } else if (response_format->contains("schema") && response_format->at("schema").is_object()) {
                schema_obj = &response_format->at("schema");
            }
            if (schema_obj) {
                sys_parts.push_back(
                    "In your final response to the user's latest message the output must adhere to the following json schema: " +
                    tmpl_esc(json_stringify(*schema_obj)));
            }
        }
    }
    if (to_lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(trim_ws(tmpl_render_valid_recipients(tools)));

    std::string out = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    for (size_t idx = rest_start; idx < msgs.size(); ++idx) {
        const auto& m = msgs[idx];
        if (!m.is_object() || !m.contains("role")) continue;
        const std::string& role = m.at("role").as_string();
        bool next_same_role = (idx + 1 < msgs.size() && msgs[idx + 1].is_object() &&
                               msgs[idx + 1].contains("role") && msgs[idx + 1].at("role").as_string() == role);
        const char* end_token = next_same_role ? "<|eom|>" : "<|eot|>";
        const JsonValue* content = m.contains("content") ? &m.at("content") : nullptr;

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + tmpl_render_content(content) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>";
            if (m.contains("render_timestamp") && m.at("render_timestamp").is_bool() &&
                m.at("render_timestamp").as_bool() && m.contains("timestamp") && m.at("timestamp").is_string()) {
                out += "[" + tmpl_esc_header(m.at("timestamp").as_string()) + "] ";
            }
            out += tmpl_render_content(content) + "<|eot|>";
        } else if (role == "tool") {
            std::string tname;
            if (m.contains("name") && m.at("name").is_string()) tname = m.at("name").as_string();
            if (tname.empty() && m.contains("tool_call_id") && m.at("tool_call_id").is_string()) {
                std::string tcid = m.at("tool_call_id").as_string();
                tname = tcid;
                for (const auto& pm : msgs) {
                    if (pm.is_object() && pm.contains("tool_calls") && pm.at("tool_calls").is_array()) {
                        for (const auto& tc : pm.at("tool_calls").as_array()) {
                            if (tc.is_object() && tc.contains("id") && tc.at("id").is_string() &&
                                tc.at("id").as_string() == tcid && tc.contains("function")) {
                                tname = tc.at("function").at("name").as_string();
                            }
                        }
                    }
                }
            }
            if (tname.empty()) {
                throw std::invalid_argument("tool message has no name and no matching tool_call_id");
            }
            out += "<|start|>tool " + tmpl_esc_header(tname) +
                   "<|message|><tool_output name=\"" + tmpl_esc_attr(tname) + "\">\n" +
                   tmpl_render_content(content) + "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            std::string reasoning;
            if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
                reasoning = m.at("reasoning_content").as_string();
            } else if (m.contains("reasoning") && m.at("reasoning").is_string()) {
                reasoning = m.at("reasoning").as_string();
            }
            if (!reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + tmpl_esc(reasoning) + "<|eom|>";
            }
            std::string body = tmpl_render_content(content);
            bool has_tcs = m.contains("tool_calls") && m.at("tool_calls").is_array() && !m.at("tool_calls").as_array().empty();
            if (has_tcs) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                const auto& tcs = m.at("tool_calls").as_array();
                for (size_t j = 0; j < tcs.size(); ++j) {
                    const auto& tc = tcs[j];
                    std::string fn_name = tc.at("function").at("name").as_string();
                    out += "<|start|>assistant to=" + tmpl_esc_header(fn_name) + "<|message|>" +
                           tmpl_render_atem_tc(tc) + ((j + 1 == tcs.size()) ? end_token : "<|eom|>");
                }
            } else if (!body.empty() || reasoning.empty()) {
                std::string recipient = "user";
                if (m.contains("recipient") && m.at("recipient").is_string() && !m.at("recipient").as_string().empty()) {
                    recipient = m.at("recipient").as_string();
                }
                bool end_turn = (recipient == "user");
                if (recipient != "user" && recipient != "self" && recipient != "commentary" &&
                    m.contains("end_turn") && m.at("end_turn").is_bool()) {
                    end_turn = m.at("end_turn").as_bool();
                }
                out += "<|start|>assistant to=" + tmpl_esc_header(recipient) + "<|message|>" +
                       body + (end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }

    if (opts.add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

namespace {

std::string extract_current_date_from_text(std::string_view text) {
    constexpr std::string_view kMarker = "Current date: ";
    size_t p = text.find(kMarker);
    if (p == std::string_view::npos) return "";
    p += kMarker.size();
    if (p + 10 > text.size()) return "";
    auto is_d = [](char c) { return c >= '0' && c <= '9'; };
    if (is_d(text[p]) && is_d(text[p + 1]) && is_d(text[p + 2]) && is_d(text[p + 3]) &&
        text[p + 4] == '-' && is_d(text[p + 5]) && is_d(text[p + 6]) &&
        text[p + 7] == '-' && is_d(text[p + 8]) && is_d(text[p + 9])) {
        return std::string(text.substr(p, 10));
    }
    return "";
}

} // namespace

std::string resolve_session_pinned_date(
    const JsonValue& messages,
    const JsonValue* tools,
    const JsonValue* response_format,
    const ChatTemplateOptions& base_opts,
    const BpeTokenizer& tok,
    const PrefixCache* cache,
    const std::string& today_override) {
    if (!base_opts.current_date.empty()) {
        return base_opts.current_date;
    }
    const std::string today = today_override.empty() ? today_yyyy_mm_dd() : today_override;
    if (!cache || !cache->enabled()) {
        return today;
    }

    std::vector<std::string> alt_dates;
    for (const auto& head : cache->cached_prefix_heads(/*max_tokens=*/64)) {
        std::string head_text = tok.decode(head, /*skip_special_tokens=*/false);
        std::string d = extract_current_date_from_text(head_text);
        if (!d.empty() && d != today) {
            if (std::find(alt_dates.begin(), alt_dates.end(), d) == alt_dates.end()) {
                alt_dates.push_back(std::move(d));
            }
        }
    }
    if (alt_dates.empty()) {
        return today;
    }

    auto render_and_score = [&](const std::string& date_str, int& out_sys_end, int& out_second_eot,
                                bool& out_hits_img_placeholder) -> int {
        ChatTemplateOptions o = base_opts;
        o.current_date = date_str;
        std::string prompt = render_chat_template(messages, tools, response_format, o);
        std::vector<int32_t> ids = tok.encode(prompt, /*add_bos=*/false, /*parse_special=*/true);
        out_sys_end = static_cast<int>(ids.size());
        out_second_eot = static_cast<int>(ids.size());
        int eot_seen = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == BpeTokenizer::kEotId) {
                ++eot_seen;
                if (eot_seen == 1) out_sys_end = static_cast<int>(i) + 1;
                else if (eot_seen == 2) { out_second_eot = static_cast<int>(i) + 1; break; }
            }
        }
        int lcp = cache->best_lcp_any_tier(ids);
        // When the first user message begins with an image, the unexpanded prompt has kPatchId (200092)
        // whereas the cached sequence has kImageStartId (200080) + negative content-hashed IDs.
        out_hits_img_placeholder = (lcp > out_sys_end &&
                                    lcp < static_cast<int>(ids.size()) &&
                                    ids[static_cast<size_t>(lcp)] == BpeTokenizer::kPatchId);
        return lcp;
    };

    int sys_end_today = 0, second_eot_today = 0;
    bool hits_img_today = false;
    int best_lcp = render_and_score(today, sys_end_today, second_eot_today, hits_img_today);
    std::string best_date = today;

    for (const auto& cand_date : alt_dates) {
        int sys_end = 0, second_eot = 0;
        bool hits_img = false;
        int lcp = render_and_score(cand_date, sys_end, second_eot, hits_img);
        const bool matches_ongoing_session =
            (lcp > sys_end) && (lcp >= second_eot || lcp >= sys_end + 32 || hits_img);
        if (matches_ongoing_session && lcp > best_lcp) {
            best_lcp = lcp;
            best_date = cand_date;
        }
    }
    return best_date;
}

std::string normalize_http_reasoning_effort(
    std::string_view raw,
    int enable_thinking_tri,
    const std::string& default_effort,
    bool anthropic_omitted_to_low) {
    auto normalize_one = [](std::string_view sv) -> std::string {
        std::string s = to_lower_ascii(trim_ws(sv));
        if (s == "low" || s == "medium" || s == "high" || s == "xhigh") return s;
        if (s == "minimal" || s == "none" || s == "off" || s == "disabled" || s == "false" || s == "0") {
            return "low";
        }
        if (s == "max" || s == "highest") return "xhigh";
        return "";
    };

    if (!raw.empty()) {
        std::string n = normalize_one(raw);
        if (!n.empty()) return n;
    }
    if (enable_thinking_tri == 0) {
        return "low";
    }
    if (enable_thinking_tri < 0 && anthropic_omitted_to_low) {
        return "low";
    }
    std::string def = normalize_one(default_effort);
    return def.empty() ? std::string("xhigh") : def;
}

namespace {

std::string render_single_atem_messages(
    const JsonValue& msgs_arr,
    size_t start_idx,
    const JsonValue* tool_lookup_msgs) {
    std::string out;
    const auto& msgs = msgs_arr.as_array();
    for (size_t idx = start_idx; idx < msgs.size(); ++idx) {
        const auto& m = msgs[idx];
        if (!m.is_object() || !m.contains("role")) continue;
        const std::string& role = m.at("role").as_string();
        bool next_same_role = (idx + 1 < msgs.size() && msgs[idx + 1].is_object() &&
                               msgs[idx + 1].contains("role") && msgs[idx + 1].at("role").as_string() == role);
        const char* end_token = next_same_role ? "<|eom|>" : "<|eot|>";
        const JsonValue* content = m.contains("content") ? &m.at("content") : nullptr;

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + tmpl_render_content(content) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>";
            if (m.contains("render_timestamp") && m.at("render_timestamp").is_bool() &&
                m.at("render_timestamp").as_bool() && m.contains("timestamp") && m.at("timestamp").is_string()) {
                out += "[" + tmpl_esc_header(m.at("timestamp").as_string()) + "] ";
            }
            out += tmpl_render_content(content) + "<|eot|>";
        } else if (role == "tool") {
            std::string tname;
            if (m.contains("name") && m.at("name").is_string()) tname = m.at("name").as_string();
            if (tname.empty() && m.contains("tool_call_id") && m.at("tool_call_id").is_string()) {
                std::string tcid = m.at("tool_call_id").as_string();
                tname = tcid;
                const JsonValue& search_src = (tool_lookup_msgs && tool_lookup_msgs->is_array())
                                                  ? *tool_lookup_msgs : msgs_arr;
                for (const auto& pm : search_src.as_array()) {
                    if (pm.is_object() && pm.contains("tool_calls") && pm.at("tool_calls").is_array()) {
                        for (const auto& tc : pm.at("tool_calls").as_array()) {
                            if (tc.is_object() && tc.contains("id") && tc.at("id").is_string() &&
                                tc.at("id").as_string() == tcid && tc.contains("function")) {
                                tname = tc.at("function").at("name").as_string();
                            }
                        }
                    }
                }
            }
            if (tname.empty()) {
                throw std::invalid_argument("tool message has no name and no matching tool_call_id");
            }
            out += "<|start|>tool " + tmpl_esc_header(tname) +
                   "<|message|><tool_output name=\"" + tmpl_esc_attr(tname) + "\">\n" +
                   tmpl_render_content(content) + "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            std::string reasoning;
            if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
                reasoning = m.at("reasoning_content").as_string();
            } else if (m.contains("reasoning") && m.at("reasoning").is_string()) {
                reasoning = m.at("reasoning").as_string();
            }
            if (!reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + tmpl_esc(reasoning) + "<|eom|>";
            }
            std::string body = tmpl_render_content(content);
            bool has_tcs = m.contains("tool_calls") && m.at("tool_calls").is_array() && !m.at("tool_calls").as_array().empty();
            if (has_tcs) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                const auto& tcs = m.at("tool_calls").as_array();
                for (size_t j = 0; j < tcs.size(); ++j) {
                    const auto& tc = tcs[j];
                    std::string fn_name = tc.at("function").at("name").as_string();
                    out += "<|start|>assistant to=" + tmpl_esc_header(fn_name) + "<|message|>" +
                           tmpl_render_atem_tc(tc) + ((j + 1 == tcs.size()) ? end_token : "<|eom|>");
                }
            } else if (!body.empty() || reasoning.empty()) {
                std::string recipient = "user";
                if (m.contains("recipient") && m.at("recipient").is_string() && !m.at("recipient").as_string().empty()) {
                    recipient = m.at("recipient").as_string();
                }
                bool end_turn = (recipient == "user");
                if (recipient != "user" && recipient != "self" && recipient != "commentary" &&
                    m.contains("end_turn") && m.at("end_turn").is_bool()) {
                    end_turn = m.at("end_turn").as_bool();
                }
                out += "<|start|>assistant to=" + tmpl_esc_header(recipient) + "<|message|>" +
                       body + (end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }
    return out;
}

} // namespace

std::string render_atem_turn_delta(
    const JsonValue& delta_messages,
    const JsonValue* full_history_for_tool_names,
    bool add_generation_prompt) {
    if (!delta_messages.is_array()) {
        throw std::invalid_argument("delta_messages must be a JSON array");
    }
    std::string out = render_single_atem_messages(delta_messages, 0, full_history_for_tool_names);
    if (add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

std::string render_atem_assistant_after_reasoning(
    const JsonValue& m,
    bool end_turn_is_eot) {
    if (!m.is_object()) return "";
    const char* end_token = end_turn_is_eot ? "<|eot|>" : "<|eom|>";
    const JsonValue* content = m.contains("content") ? &m.at("content") : nullptr;
    std::string body = tmpl_render_content(content);
    bool has_tcs = m.contains("tool_calls") && m.at("tool_calls").is_array() && !m.at("tool_calls").as_array().empty();
    std::string out;
    if (has_tcs) {
        if (!body.empty()) {
            out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
        }
        const auto& tcs = m.at("tool_calls").as_array();
        for (size_t j = 0; j < tcs.size(); ++j) {
            const auto& tc = tcs[j];
            std::string fn_name = tc.at("function").at("name").as_string();
            out += "<|start|>assistant to=" + tmpl_esc_header(fn_name) + "<|message|>" +
                   tmpl_render_atem_tc(tc) + ((j + 1 == tcs.size()) ? end_token : "<|eom|>");
        }
    } else if (!body.empty()) {
        out += "<|start|>assistant to=user<|message|>" + body + end_token;
    }
    return out;
}

// ============================================================================
// Special-Token-ID-Driven ATEM Streaming Parser
// ============================================================================

AtemStreamParser::AtemStreamParser(
    const BpeTokenizer& tok,
    bool prompt_started_assistant,
    const JsonValue* tools_schema,
    std::string call_id_prefix)
    : tok_(tok), call_id_prefix_(std::move(call_id_prefix)) {
    // Index parameter types from OpenAI tool definitions for accurate JSON typing of <atem:parameter>
    if (tools_schema && tools_schema->is_array()) {
        auto index_fn = [&](const std::string& full_name, const JsonValue& fn) {
            if (!fn.is_object() || !fn.contains("parameters") || !fn.at("parameters").is_object()) return;
            const auto& params = fn.at("parameters");
            if (!params.contains("properties") || !params.at("properties").is_object()) return;
            for (const auto& [pname, pdef] : params.at("properties").as_object()) {
                if (pdef.is_object() && pdef.contains("type") && pdef.at("type").is_string()) {
                    param_types_[full_name][pname] = pdef.at("type").as_string();
                }
            }
        };
        for (const auto& tool : tools_schema->as_array()) {
            if (!tool.is_object()) continue;
            bool is_ns = tool.contains("type") && tool.at("type").is_string() && tool.at("type").as_string() == "namespace";
            if (is_ns && tool.contains("tools") && tool.at("tools").is_array()) {
                std::string ns = tool.at("name").as_string();
                for (const auto& m : tool.at("tools").as_array()) {
                    const auto& mfn = m.contains("function") ? m.at("function") : m;
                    if (mfn.contains("name") && mfn.at("name").is_string()) {
                        index_fn(ns + "." + mfn.at("name").as_string(), mfn);
                    }
                }
            } else {
                const auto& fn = tool.contains("function") ? tool.at("function") : tool;
                if (fn.contains("name") && fn.at("name").is_string()) {
                    index_fn(fn.at("name").as_string(), fn);
                }
            }
        }
    }
    reset(prompt_started_assistant);
}

void AtemStreamParser::reset(bool prompt_started_assistant) {
    finished_ = false;
    tool_call_count_ = 0;
    tokens_fed_ = 0;
    reasoning_end_token_count_ = -1;
    recipient_.clear();
    tool_body_buf_.clear();
    utf8_dec_.reset();
    if (prompt_started_assistant) {
        state_ = State::InHeader;
        header_buf_ = "assistant";
        channel_ = Channel::None;
    } else {
        state_ = State::WaitStart;
        header_buf_.clear();
        channel_ = Channel::None;
    }
}

void AtemStreamParser::enter_body_from_header() {
    std::string hdr = trim_ws(header_buf_);
    // Parse "assistant to=<recipient>"
    recipient_ = "user";
    size_t pos = hdr.find("to=");
    if (pos != std::string::npos) {
        std::string r = trim_ws(hdr.substr(pos + 3));
        // Recipient runs until whitespace if any trailing header tokens exist
        size_t sp = r.find_first_of(" \t\r\n");
        if (sp != std::string::npos) r = r.substr(0, sp);
        if (!r.empty()) recipient_ = r;
    }

    if (recipient_ == "self") {
        channel_ = Channel::Reasoning;
    } else if (recipient_ == "user" || recipient_ == "commentary") {
        channel_ = Channel::Content;
    } else {
        channel_ = Channel::ToolCall;
        tool_body_buf_.clear();
    }
    state_ = State::InBody;
    utf8_dec_.reset();
}

AtemToolCall AtemStreamParser::parse_atem_tool_call(const std::string& body, const std::string& fallback_name) {
    AtemToolCall tc;
    tc.id = call_id_prefix_ + std::to_string(++tool_call_count_);
    tc.name = fallback_name;

    // Extract <atem:invoke name="...">
    const std::string inv_tag = "<atem:invoke";
    size_t ip = body.find(inv_tag);
    if (ip != std::string::npos) {
        size_t name_k = body.find("name=\"", ip);
        if (name_k != std::string::npos) {
            size_t q0 = name_k + 6;
            size_t q1 = body.find('"', q0);
            if (q1 != std::string::npos) {
                tc.name = body.substr(q0, q1 - q0);
            }
        }
    }

    // Extract all <atem:parameter name="...">VALUE</atem:parameter>
    std::string args = "{";
    bool first = true;
    size_t scan = 0;
    const std::string p_open = "<atem:parameter";
    const std::string p_close = "</atem:parameter>";

    auto fn_it = param_types_.find(tc.name);

    while ((scan = body.find(p_open, scan)) != std::string::npos) {
        size_t name_k = body.find("name=\"", scan);
        size_t gt = body.find('>', scan);
        if (gt == std::string::npos) break;
        std::string pname;
        if (name_k != std::string::npos && name_k < gt) {
            size_t q0 = name_k + 6;
            size_t q1 = body.find('"', q0);
            if (q1 != std::string::npos && q1 < gt) {
                pname = body.substr(q0, q1 - q0);
            }
        }
        size_t val_start = gt + 1;
        size_t val_end = body.find(p_close, val_start);
        if (val_end == std::string::npos) break;
        std::string val = body.substr(val_start, val_end - val_start);
        scan = val_end + p_close.size();

        if (!first) args += ", ";
        first = false;
        args += json_escape(pname);
        args += ": ";

        // Check schema type if known
        std::string stype;
        if (fn_it != param_types_.end()) {
            auto pit = fn_it->second.find(pname);
            if (pit != fn_it->second.end()) stype = pit->second;
        }

        if (stype == "string") {
            args += json_escape(val);
        } else {
            std::string tv = trim_ws(val);
            bool emit_raw = false;
            if (tv == "true" || tv == "false" || tv == "null") {
                emit_raw = (stype != "string");
            } else if (looks_like_json_number(tv)) {
                emit_raw = (stype.empty() || stype == "number" || stype == "integer");
            } else if (!tv.empty() && (tv.front() == '{' || tv.front() == '[')) {
                try {
                    (void)JsonParser::parse(tv);
                    emit_raw = true;
                } catch (...) {
                    emit_raw = false;
                }
            }
            if (emit_raw) args += tv;
            else args += json_escape(val);
        }
    }
    args.push_back('}');
    tc.arguments_json = std::move(args);
    return tc;
}

void AtemStreamParser::flush_body(std::vector<AtemEvent>& out_events) {
    std::string rem = utf8_dec_.flush();
    if (!rem.empty()) {
        if (channel_ == Channel::Reasoning) {
            out_events.push_back({AtemEvent::Kind::ReasoningDelta, std::move(rem), {}});
        } else if (channel_ == Channel::Content) {
            out_events.push_back({AtemEvent::Kind::ContentDelta, std::move(rem), {}});
        } else if (channel_ == Channel::ToolCall) {
            tool_body_buf_ += rem;
        }
    }
    if (channel_ == Channel::ToolCall && !tool_body_buf_.empty()) {
        AtemEvent ev;
        ev.kind = AtemEvent::Kind::ToolCall;
        ev.tool_call = parse_atem_tool_call(tool_body_buf_, recipient_);
        out_events.push_back(std::move(ev));
        tool_body_buf_.clear();
    }
    channel_ = Channel::None;
}

bool AtemStreamParser::feed_token(int32_t token_id, std::vector<AtemEvent>& out_events) {
    if (finished_) return true;
    ++tokens_fed_;

    // 1. Structural transitions driven EXCLUSIVELY by exact Special Token IDs!
    if (token_id == BpeTokenizer::kEotId || token_id == BpeTokenizer::kEosId) {
        if (state_ == State::InBody && channel_ == Channel::Reasoning && reasoning_end_token_count_ < 0) {
            reasoning_end_token_count_ = tokens_fed_;
        }
        if (state_ == State::InBody) flush_body(out_events);
        finished_ = true;
        out_events.push_back({AtemEvent::Kind::Done, "", {}});
        return true;
    }

    if (token_id == BpeTokenizer::kEomId) {
        if (state_ == State::InBody && channel_ == Channel::Reasoning && reasoning_end_token_count_ < 0) {
            reasoning_end_token_count_ = tokens_fed_;
        }
        if (state_ == State::InBody) flush_body(out_events);
        state_ = State::WaitStart;
        header_buf_.clear();
        return false;
    }

    if (token_id == BpeTokenizer::kStartId) {
        if (state_ == State::InBody && channel_ == Channel::Reasoning && reasoning_end_token_count_ < 0) {
            reasoning_end_token_count_ = tokens_fed_;
        }
        if (state_ == State::InBody) flush_body(out_events);
        state_ = State::InHeader;
        header_buf_.clear();
        return false;
    }

    if (token_id == BpeTokenizer::kMessageId) {
        if (state_ == State::InHeader || state_ == State::WaitStart) {
            enter_body_from_header();
        }
        return false;
    }

    // Ignore any other special control tokens in text mode
    if (tok_.is_special_token(token_id)) {
        return false;
    }

    // 2. Regular content token bytes (plain text NEVER triggers any state transition!)
    std::string raw = tok_.decode_token_bytes(token_id, /*skip_special_tokens=*/true);
    if (raw.empty()) return false;

    if (state_ == State::InHeader) {
        header_buf_ += raw;
    } else if (state_ == State::InBody) {
        std::string piece = utf8_dec_.push(raw);
        if (!piece.empty()) {
            if (channel_ == Channel::Reasoning) {
                out_events.push_back({AtemEvent::Kind::ReasoningDelta, std::move(piece), {}});
            } else if (channel_ == Channel::Content) {
                out_events.push_back({AtemEvent::Kind::ContentDelta, std::move(piece), {}});
            } else if (channel_ == Channel::ToolCall) {
                tool_body_buf_ += piece;
            }
        }
    }
    return false;
}

void AtemStreamParser::finish(std::vector<AtemEvent>& out_events) {
    if (finished_) return;
    if (state_ == State::InBody) flush_body(out_events);
    finished_ = true;
    out_events.push_back({AtemEvent::Kind::Done, "", {}});
}

} // namespace glimmer
