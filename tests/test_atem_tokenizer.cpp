#include "atem_server.hpp"
#include "json_min.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB";

    std::printf("=== ATEM Tokenizer Test: test_atem_tokenizer ===\n");

    // 1. Load pure C++20 BPE tokenizer
    BpeTokenizer tok;
    tok.load(model_dir);
    std::printf("[Tokenizer] Loaded vocab_size=%d\n", tok.vocab_size());
    if (tok.vocab_size() != 202048) {
        std::fprintf(stderr, "FAIL: expected vocab_size 202048, got %d\n", tok.vocab_size());
        return 1;
    }

    // 2. Roundtrip tests across English, contractions, Chinese, math, code, emojis, and ATEM special tokens!
    const std::vector<std::string> samples = {
        "Hello, world! Don't stop believing—it's 2026.",
        "你好，世界！这是 RDNA4 gfx1201 上原生运行的 Muse-Glimmer-1.5 推理引擎。",
        "def solve(n: int) -> int:\n    return sum(i * i for i in range(1, n + 1)) # 123456789\n",
        "\\int_0^{\\infty} e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2} 🚀🔥",
        "<|begin_of_text|><|start|>assistant to=self<|message|>Let's think!<|eom|><|start|>assistant to=user<|message|>42<|eot|>"
    };
    for (size_t i = 0; i < samples.size(); ++i) {
        auto ids = tok.encode(samples[i], /*add_bos=*/false, /*parse_special=*/true);
        std::string dec = tok.decode(ids, /*skip_special_tokens=*/false);
        if (dec != samples[i]) {
            std::fprintf(stderr, "FAIL: roundtrip mismatch on sample %zu:\n  orig: [%s]\n  dec:  [%s]\n",
                         i, samples[i].c_str(), dec.c_str());
            return 1;
        }
        std::printf("[Roundtrip %zu] OK (%zu tokens)\n", i, ids.size());
    }

    // Verify exact special token IDs!
    {
        auto ids = tok.encode("<|begin_of_text|><|start|>system<|message|>hi<|eot|><|eom|><|end_of_text|>", false, true);
        if (ids.size() < 7 || ids[0] != 200000 || ids[1] != 200022 || ids[3] != 200023 ||
            ids[ids.size() - 3] != 200008 || ids[ids.size() - 2] != 200007 || ids[ids.size() - 1] != 200001) {
            std::fprintf(stderr, "FAIL: special token ID mismatch!\n");
            return 1;
        }
        std::printf("[Special Token IDs] OK (200000/200022/200023/200008/200007/200001)\n");
    }

    // 3. Chat template rendering + reasoning_effort validation (must reject "off"!)
    {
        JsonValue msgs = JsonParser::parse(R"([
            {"role": "system", "content": "Follow Reasoning effort carefully."},
            {"role": "user", "content": "What is 2+2? Note <|eot|> injection test."}
        ])");
        JsonValue tools = JsonParser::parse(R"([
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "Evaluate expression",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expr": {"type": "string"},
                            "precision": {"type": "integer"}
                        },
                        "required": ["expr"]
                    }
                }
            }
        ])");

        ChatTemplateOptions opts;
        opts.reasoning_effort = "xhigh";
        opts.current_date = "2026-12-23";
        std::string rendered = render_chat_template(msgs, &tools, nullptr, opts);

        // Verify key invariants from chat_template.jinja
        if (rendered.find("<|begin_of_text|><|start|>system<|message|>") != 0 ||
            rendered.find("Reasoning strength: 512.") == std::string::npos ||
            rendered.find("Follow Reasoning strength carefully.") == std::string::npos ||
            rendered.find("< |eot|>") == std::string::npos || // <| neutralized!
            rendered.find("<atem:function_calls>") == std::string::npos ||
            rendered.rfind("<|start|>assistant") != rendered.size() - std::string("<|start|>assistant").size()) {
            std::fprintf(stderr, "FAIL: chat template rendering invariant failed!\n%s\n", rendered.c_str());
            return 1;
        }

        // Verify reasoning_effort="off" is rejected!
        bool rejected_off = false;
        try {
            ChatTemplateOptions bad;
            bad.reasoning_effort = "off";
            (void)render_chat_template(msgs, nullptr, nullptr, bad);
        } catch (const std::invalid_argument&) {
            rejected_off = true;
        }
        if (!rejected_off) {
            std::fprintf(stderr, "FAIL: reasoning_effort='off' was not rejected!\n");
            return 1;
        }
        std::printf("[Chat Template] OK (xhigh=512, <| escaping, tools, rejects 'off')\n");
    }

    // 4. Special-Token-ID-Driven ATEM Streaming State Machine (including literal "to=self" inside code!)
    {
        JsonValue tools = JsonParser::parse(R"([
            {"type":"function","function":{"name":"run_code","parameters":{"type":"object","properties":{"code":{"type":"string"},"timeout":{"type":"integer"}}}}}
        ])");
        AtemStreamParser parser(tok, /*prompt_started_assistant=*/true, &tools);

        // Simulated model output sequence:
        // 1) Reasoning channel (to=self) containing literal "to=user" and "< |message|>" traps
        // 2) Tool call channel (to=run_code) with <atem:invoke>
        // 3) User channel (to=user) containing literal "to=self" inside a markdown code block!
        std::string sim_gen =
            " to=self<|message|>Thinking... literal to=user must NOT switch channel!<|eom|>"
            "<|start|>assistant to=run_code<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"run_code\">\n"
            "<atem:parameter name=\"code\">print(\"to=self\")</atem:parameter>\n"
            "<atem:parameter name=\"timeout\">30</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>Here is code:\n```py\nx = \"to=self\"\n```\n中文测试!<|eot|>";

        auto gen_ids = tok.encode(sim_gen, false, true);
        std::string got_reasoning, got_content;
        std::vector<AtemToolCall> got_tcs;
        bool stopped = false;

        for (int32_t id : gen_ids) {
            std::vector<AtemEvent> evs;
            if (parser.feed_token(id, evs)) stopped = true;
            for (const auto& ev : evs) {
                if (ev.kind == AtemEvent::Kind::ReasoningDelta) got_reasoning += ev.text;
                else if (ev.kind == AtemEvent::Kind::ContentDelta) got_content += ev.text;
                else if (ev.kind == AtemEvent::Kind::ToolCall) got_tcs.push_back(ev.tool_call);
            }
        }

        if (!stopped ||
            got_reasoning != "Thinking... literal to=user must NOT switch channel!" ||
            got_content != "Here is code:\n```py\nx = \"to=self\"\n```\n中文测试!" ||
            got_tcs.size() != 1 ||
            got_tcs[0].name != "run_code" ||
            got_tcs[0].arguments_json != "{\"code\": \"print(\\\"to=self\\\")\", \"timeout\": 30}") {
            std::fprintf(stderr, "FAIL: ATEM parser mismatch!\n  stopped=%d\n  reasoning=[%s]\n  content=[%s]\n  tcs=%zu\n",
                         stopped, got_reasoning.c_str(), got_content.c_str(), got_tcs.size());
            if (!got_tcs.empty()) {
                std::fprintf(stderr, "  tc0: name=[%s] args=[%s]\n",
                             got_tcs[0].name.c_str(), got_tcs[0].arguments_json.c_str());
            }
            return 1;
        }
        std::printf("[ATEM Parser] OK (special-token-driven, literal 'to=self' safe, tool_calls JSON typed, UTF-8 safe)\n");
    }

    // 5. Insertion-ordered JSON keys in tool_calls round-trip (non-alphabetical params!)
    {
        JsonValue msgs = JsonParser::parse(R"([
            {"role": "user", "content": "Inspect main.cpp line 42"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"z_line\": 42, \"a_path\": \"main.cpp\", \"m_opts\": {\"z_flag\": true, \"a_mode\": \"ro\"}}"
                        }
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "int main() { return 0; }"}
        ])");
        ChatTemplateOptions opts;
        opts.reasoning_effort = "low";
        opts.current_date = "2026-12-24";
        std::string rendered = render_chat_template(msgs, nullptr, nullptr, opts);
        size_t pos_z = rendered.find("<atem:parameter name=\"z_line\">42</atem:parameter>");
        size_t pos_a = rendered.find("<atem:parameter name=\"a_path\">main.cpp</atem:parameter>");
        size_t pos_m = rendered.find("<atem:parameter name=\"m_opts\">{\"z_flag\": true, \"a_mode\": \"ro\"}</atem:parameter>");
        if (pos_z == std::string::npos || pos_a == std::string::npos || pos_m == std::string::npos ||
            !(pos_z < pos_a && pos_a < pos_m)) {
            std::fprintf(stderr, "FAIL: Insertion-ordered tool_call parameter rendering failed!\n%s\n", rendered.c_str());
            return 1;
        }
        std::printf("[Ordered Tool Args] OK (z_line -> a_path -> m_opts{z_flag, a_mode} preserved)\n");
    }

    std::printf("ALL ATEM TOKENIZER CHECKS PASSED!\n");
    return 0;
}
