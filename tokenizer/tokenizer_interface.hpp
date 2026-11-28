#pragma once

#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace movin::tokenizer {

struct SpecialTokens {
    std::uint32_t pad_id{0};
    std::uint32_t bos_id{1};
    std::uint32_t eos_id{2};
    std::uint32_t unk_id{3};
    std::uint32_t tool_call_start_id{4};
    std::uint32_t tool_call_end_id{5};
    std::uint32_t tool_result_start_id{6};
    std::uint32_t tool_result_end_id{7};
};

struct TokenizerConfig {
    std::uint32_t target_vocab_size{8000};
    std::uint32_t min_merge_frequency{2};
    bool byte_level_fallback{true};
    // Code & multilingual fertility optimizations (Milestone 4)
    bool split_digits{true};
    bool merge_indentation_runs{true};
    std::uint32_t max_indentation_run{8};
    SpecialTokens special{};
};

/// Public Byte-level BPE Tokenizer interface to be implemented in Milestone 4.
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    [[nodiscard]] virtual std::uint32_t vocab_size() const noexcept = 0;
    [[nodiscard]] virtual const SpecialTokens& special_tokens() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::string>& vocab_bytes() const = 0;

    [[nodiscard]] virtual std::vector<std::uint32_t> encode(std::string_view text,
                                                            bool add_bos = false,
                                                            bool add_eos = false) const = 0;
    [[nodiscard]] virtual std::string decode(const std::vector<std::uint32_t>& token_ids,
                                             bool skip_special_tokens = true) const = 0;

    virtual core::Status train_from_files(const std::vector<std::string>& corpus_paths,
                                          const TokenizerConfig& cfg) = 0;
    virtual core::Status save(const std::string& output_dir) const = 0;
    virtual core::Status load(const std::string& model_dir) = 0;
};

}  // namespace movin::tokenizer
