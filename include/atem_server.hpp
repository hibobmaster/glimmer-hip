#pragma once

#include "json_min.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glimmer {

class PrefixCache;

// JSON serialization utilities (zero external dependencies)
std::string json_escape(std::string_view s);
// Canonical sorted-key JSON serialization (used for stable tool schemas & JSON schemas)
std::string json_stringify(const JsonValue& v);
// Insertion-ordered JSON serialization (preserves model-emitted key order in tool-call arguments)
std::string json_stringify_ordered(const JsonValue& v);

struct ChatTemplateOptions {
    std::string reasoning_effort = "xhigh"; // low | medium | high | xhigh (never "off")
    bool add_generation_prompt = true;
    std::string cutoff_date = "2026-02-28";
    std::string current_date; // empty -> today's YYYY-MM-DD
};

// Render OpenAI-compatible messages + optional tools + optional response_format
// using exact Muse-Glimmer-1.5 chat_template.jinja rules.
// Throws std::invalid_argument on unsupported reasoning_effort (e.g. "off") or malformed messages.
std::string render_chat_template(
    const JsonValue& messages,
    const JsonValue* tools = nullptr,
    const JsonValue* response_format = nullptr,
    const ChatTemplateOptions& opts = {});

// Preserve an ongoing cached session's anchored "Current date: YYYY-MM-DD." across midnight 00:00 rollover
// when base_opts.current_date is unset; brand-new cold sessions receive today's date (or today_override if given).
std::string resolve_session_pinned_date(
    const JsonValue& messages,
    const JsonValue* tools,
    const JsonValue* response_format,
    const ChatTemplateOptions& base_opts,
    const BpeTokenizer& tok,
    const PrefixCache* cache,
    const std::string& today_override = "");

// HTTP-adapter reasoning effort normalization.
// Preserves all 4 distinct native Muse-Glimmer-1.5 strengths: low(8), medium(32), high(256), xhigh(512).
// Gracefully maps external "minimal"/"none"/"off"/"disabled" or Anthropic omitted/disabled thinking to "low"
// (while direct render_chat_template remains strict and rejects "off").
std::string normalize_http_reasoning_effort(
    std::string_view raw,
    int enable_thinking_tri,
    const std::string& default_effort,
    bool anthropic_omitted_to_low = false);

// Render ONLY newly appended turn messages (for exact TokenContinuityEntry splicing)
// using the exact same ATEM formatting as render_chat_template.
std::string render_atem_turn_delta(
    const JsonValue& delta_messages,
    const JsonValue* full_history_for_tool_names = nullptr,
    bool add_generation_prompt = true);

// Render only the post-reasoning content / tool_calls portion of an assistant message
// (everything emitted after <|start|>assistant to=self ... <|eom|>).
std::string render_atem_assistant_after_reasoning(
    const JsonValue& assistant_msg,
    bool end_turn_is_eot = false);

// Special-Token-ID-Driven ATEM Streaming State Machine.
// Driven EXCLUSIVELY by exact token IDs (200022, 200023, 200007, 200008, 200001) —
// plain text containing literal "to=self" or "<|message|>" can NEVER trigger a channel switch!
struct AtemToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct AtemEvent {
    enum class Kind {
        ReasoningDelta,
        ContentDelta,
        ToolCall,
        Done,
    };
    Kind kind = Kind::ContentDelta;
    std::string text;      // for ReasoningDelta / ContentDelta
    AtemToolCall tool_call; // for ToolCall
};

class AtemStreamParser {
public:
    explicit AtemStreamParser(
        const BpeTokenizer& tok,
        bool prompt_started_assistant = true,
        const JsonValue* tools_schema = nullptr,
        std::string call_id_prefix = "call_glimmer_");

    void reset(bool prompt_started_assistant = true);

    // Feed ONE generated token ID and collect 0..N emitted ATEM events.
    // Returns true if generation should stop (hit <|eot|> or <|end_of_text|>).
    bool feed_token(int32_t token_id, std::vector<AtemEvent>& out_events);

    // Flush any pending buffered bytes/tool call at max_tokens stop
    void finish(std::vector<AtemEvent>& out_events);

    bool is_finished() const { return finished_; }
    bool has_tool_calls() const { return tool_call_count_ > 0; }
    const std::string& current_recipient() const { return recipient_; }
    // Count of generated tokens fed so far, and snapshot captured when to=self reasoning exits via <|eom|>/<|start|>/<|eot|>.
    int tokens_fed() const { return tokens_fed_; }
    int reasoning_end_token_count() const { return reasoning_end_token_count_; }

private:
    enum class State {
        WaitStart,
        InHeader,
        InBody,
    };
    enum class Channel {
        None,
        Reasoning,
        Content,
        ToolCall,
    };

    const BpeTokenizer& tok_;
    std::string call_id_prefix_;
    State state_ = State::InHeader;
    Channel channel_ = Channel::None;
    bool finished_ = false;
    int tool_call_count_ = 0;
    int tokens_fed_ = 0;
    int reasoning_end_token_count_ = -1;

    std::string header_buf_;
    std::string recipient_;
    std::string tool_body_buf_;
    BpeTokenizer::Utf8StreamDecoder utf8_dec_;

    // Optional schema type map: tool_name -> (param_name -> json_schema_type)
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> param_types_;

    void enter_body_from_header();
    void flush_body(std::vector<AtemEvent>& out_events);
    AtemToolCall parse_atem_tool_call(const std::string& body, const std::string& fallback_name);
};

} // namespace glimmer
