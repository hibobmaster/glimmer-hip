#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glimmer {

// ByteLevel BPE tokenizer for Muse-Glimmer-1.5.
// Loads tokenizer.json directly, matches HuggingFace tokenizers 100% bit-for-bit.
class BpeTokenizer {
public:
    static constexpr int32_t kBosId     = 200000; // <|begin_of_text|>
    static constexpr int32_t kEosId     = 200001; // <|end_of_text|>
    static constexpr int32_t kEomId     = 200007; // <|eom|>
    static constexpr int32_t kEotId     = 200008; // <|eot|>
    static constexpr int32_t kPadId     = 200018; // <|finetune_right_pad|>
    static constexpr int32_t kStartId      = 200022; // <|start|>
    static constexpr int32_t kMessageId    = 200023; // <|message|>
    static constexpr int32_t kImageStartId = 200080; // <|image_start|>
    static constexpr int32_t kImageEndId   = 200081; // <|image_end|>
    static constexpr int32_t kVideoId      = 200091; // <|video|>
    static constexpr int32_t kPatchId      = 200092; // <|patch|>

    BpeTokenizer() = default;

    // Load tokenizer.json from model directory or direct file path
    void load(const std::string& path_or_dir);
    bool is_loaded() const { return !id_to_token_.empty(); }
    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

    // Encode text -> token IDs.
    // add_bos=true prepends <|begin_of_text|> (200000) unless text already starts with it.
    // parse_special=true recognizes added_tokens like <|start|>, <|message|>, <|eot|>, etc.
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const;

    // Decode token IDs -> UTF-8 string
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

    // Decode a single token to raw bytes (for UTF-8-safe incremental streaming)
    std::string decode_token_bytes(int32_t id, bool skip_special_tokens = false) const;

    bool is_special_token(int32_t id) const;
    const std::string& token_string(int32_t id) const;

    // Stateful UTF-8-safe streaming byte buffer: push decoded token bytes and emit only valid complete UTF-8!
    class Utf8StreamDecoder {
    public:
        std::string push(std::string_view raw_bytes);
        std::string flush();
        void reset() { pending_.clear(); }
    private:
        std::string pending_;
    };

private:
    bool ignore_merges_ = true;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_raw_bytes_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> vocab_;
    // Merge rank table: key = (uint64_t(id_a) << 32) | uint32_t(id_b) -> (rank, merged_id)
    struct MergeEntry {
        uint32_t rank;
        int32_t merged_id;
    };
    std::unordered_map<uint64_t, MergeEntry> merges_;

    // Added / special tokens (for longest-match pre-splitting)
    struct SpecialEntry {
        std::string text;
        int32_t id;
        bool special;
    };
    std::vector<SpecialEntry> specials_;
    // Fast first-char filter + prefix map for added_tokens (all Muse-Glimmer added tokens start with '<')
    bool special_first_byte_[256] = {};
    std::unordered_map<std::string, int32_t> special_map_;
    size_t max_special_len_ = 0;

    // GPT-2 / ByteLevel byte <-> unicode tables
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    int32_t byte_to_id_[256] = {};

    void init_byte_level_tables();
    std::string token_to_raw_bytes(const std::string& tok) const;
    void encode_segment_bpe(std::string_view seg, std::vector<int32_t>& out) const;
    void encode_pretoken(std::string_view chunk, std::vector<int32_t>& out) const;
};

} // namespace glimmer
