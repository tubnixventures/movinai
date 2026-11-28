#pragma once

#include "core/config.hpp"
#include "core/types.hpp"
#include "inference/grammar_fsm.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace movin::inference {

struct SamplingParams {
    double temperature{0.7};
    std::uint32_t top_k{40};
    double top_p{0.9};
    std::uint32_t max_new_tokens{128};
    std::uint64_t seed{42};
    bool stream{true};
    bool enable_prompt_lookup_speculation{true};
    std::uint32_t prompt_lookup_max_draft{4};
    bool enforce_json_grammar{false};
};

struct GenerationStats {
    std::uint32_t prompt_tokens{0};
    std::uint32_t generated_tokens{0};
    std::uint32_t speculative_accepted_tokens{0};
    double prefill_ms{0.0};
    double decode_ms{0.0};
    double tokens_per_second{0.0};
};

using TokenCallback = std::function<bool(std::string_view token_text)>;

/// Public CPU inference engine interface (Milestone 9).
class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;

    virtual core::Status load_weights(const std::string& checkpoint_or_weights_path) = 0;
    virtual core::Status generate(std::string_view prompt,
                                  const SamplingParams& params,
                                  const TokenCallback& on_token,
                                  GenerationStats* out_stats = nullptr,
                                  JsonGrammarFsm* grammar_constraint = nullptr) = 0;
};

}  // namespace movin::inference
