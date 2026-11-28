#pragma once

#include "tokenizer/tokenizer_interface.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace movin::tokenizer {

struct BpeMergeRule {
    std::uint32_t left_id{0};
    std::uint32_t right_id{0};
    std::uint32_t merged_id{0};
};

struct TokenizerMetrics {
    std::size_t total_bytes{0};
    std::size_t utf8_codepoints{0};
    std::size_t total_tokens{0};
    double bytes_per_token{0.0};
    double codepoints_per_token{0.0};
};

/// Code-aware, lossless Byte-level BPE tokenizer implemented in pure C++20.
/// Vocabulary layout:
///   [0..7]                  : Special tokens (<|pad|>, <|bos|>, <|eos|>, <|unk|>, tool delimiters)
///   [8..263]                : 256 base byte tokens (exact 0x00..0xFF lossless fallback)
///   [264..vocab_size - 1]   : Learned BPE merge tokens
class ByteLevelBpeTokenizer final : public ITokenizer {
public:
    static constexpr std::uint32_t kNumSpecialTokens = 8;
    static constexpr std::uint32_t kBaseByteOffset = kNumSpecialTokens;
    static constexpr std::uint32_t kMinVocabSize = kBaseByteOffset + 256;

    explicit ByteLevelBpeTokenizer(TokenizerConfig cfg = {});

    [[nodiscard]] std::uint32_t vocab_size() const noexcept override;
    [[nodiscard]] const SpecialTokens& special_tokens() const noexcept override { return cfg_.special; }
    [[nodiscard]] const TokenizerConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::vector<std::string>& vocab_bytes() const override { return vocab_bytes_; }
    [[nodiscard]] const std::vector<BpeMergeRule>& merges() const noexcept { return merges_; }

    /// Code-aware lossless pre-tokenization (indentation runs, split digits, operators, UTF-8 words).
    [[nodiscard]] static std::vector<std::string> pretokenize(std::string_view text,
                                                              const TokenizerConfig& cfg);

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text,
                                                    bool add_bos = false,
                                                    bool add_eos = false) const override;

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& token_ids,
                                     bool skip_special_tokens = true) const override;

    /// Trains BPE merges from in-memory text samples (used directly in tests and corpora loaders).
    core::Status train_from_corpus(const std::vector<std::string>& texts,
                                   const TokenizerConfig& cfg);

    core::Status train_from_files(const std::vector<std::string>& corpus_paths,
                                  const TokenizerConfig& cfg) override;

    core::Status save(const std::string& output_dir) const override;
    core::Status load(const std::string& model_dir) override;

    [[nodiscard]] TokenizerMetrics compute_metrics(std::string_view text) const;

    [[nodiscard]] static std::string special_token_text(std::uint32_t id,
                                                        const SpecialTokens& sp) noexcept;

private:
    TokenizerConfig cfg_{};
    std::vector<std::string> vocab_bytes_{};
    std::vector<BpeMergeRule> merges_{};
    std::unordered_map<std::uint64_t, std::uint32_t> merge_ranks_{};
    std::vector<std::pair<std::string, std::uint32_t>> special_literals_{};

    void init_base_vocab();
    void rebuild_lookup_tables();
    [[nodiscard]] std::vector<std::uint32_t> encode_chunk(std::string_view chunk) const;
    void encode_segment(std::string_view segment, std::vector<std::uint32_t>& out_ids) const;

    [[nodiscard]] static constexpr std::uint64_t make_pair_key(std::uint32_t left,
                                                               std::uint32_t right) noexcept {
        return (static_cast<std::uint64_t>(left) << 32U) | static_cast<std::uint64_t>(right);
    }
};

}  // namespace movin::tokenizer
