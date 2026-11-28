#pragma once

#include "agent/project_memory.hpp"
#include "attention/kv_cache.hpp"
#include "core/config.hpp"
#include "core/types.hpp"
#include "inference/grammar_fsm.hpp"
#include "inference/inference_interface.hpp"
#include "neural/transformer_model.hpp"
#include "tokenizer/tokenizer_interface.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace movin::inference {

/// Pure C++20 CPU inference engine implementing KV-cached autoregressive decoding,
/// deterministic sampling (greedy/temp/top-k/top-p), UTF-8 streaming buffering,
/// RFC-8259 JSON grammar constraint masking, and prompt-lookup speculative decoding.
class CpuInferenceEngine final : public IInferenceEngine {
public:
    explicit CpuInferenceEngine(core::MovinConfig cfg,
                                std::shared_ptr<tokenizer::ITokenizer> tokenizer = nullptr);

    core::Status load_tokenizer(const std::string& tokenizer_dir);
    void set_tokenizer(std::shared_ptr<tokenizer::ITokenizer> tokenizer);

    /// Loads FP32 weights from either a weights.bin file or a checkpoint directory containing weights.bin.
    core::Status load_weights(const std::string& checkpoint_or_weights_path) override;

    /// Initializes the underlying TransformerModel in-memory (useful before loading or for tests).
    void initialize_model(std::uint64_t seed_override = 0);

    core::Status generate(std::string_view prompt,
                          const SamplingParams& params,
                          const TokenCallback& on_token,
                          GenerationStats* out_stats = nullptr,
                          JsonGrammarFsm* grammar_constraint = nullptr) override;

    void reset_session() noexcept;
    core::Status save_kv_prefix(const std::string& path, std::uint64_t prefix_hash) const;
    core::Status load_kv_prefix(const std::string& path,
                                std::uint64_t expected_hash,
                                std::vector<std::uint32_t> prefix_tokens);

    [[nodiscard]] bool is_ready() const noexcept;
    [[nodiscard]] const core::MovinConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::shared_ptr<tokenizer::ITokenizer>& tokenizer() const noexcept {
        return tokenizer_;
    }
    [[nodiscard]] neural::TransformerModel* model() noexcept { return model_.get(); }
    [[nodiscard]] const neural::TransformerModel* model() const noexcept { return model_.get(); }
    [[nodiscard]] std::uint32_t kv_cache_length() const noexcept;
    [[nodiscard]] std::uint32_t effective_context_length() const noexcept;

    [[nodiscard]] static SamplingParams default_sampling_params(const core::MovinConfig& cfg);

private:
    core::MovinConfig cfg_{};
    std::shared_ptr<tokenizer::ITokenizer> tokenizer_{};
    std::unique_ptr<neural::TransformerModel> model_{};
    std::unique_ptr<attention::KVCache> kv_cache_{};
    std::vector<std::uint32_t> session_tokens_{};
    bool weights_ready_{false};

    [[nodiscard]] bool is_special_token(std::uint32_t token_id) const noexcept;
};

/// Multi-turn conversation session manager with MOVIN.md project memory and bounded context compaction.
class ChatSession {
public:
    ChatSession(CpuInferenceEngine& engine, std::string workspace_root = ".");

    void reset();
    void set_json_mode(bool enabled) noexcept { json_mode_ = enabled; }
    [[nodiscard]] bool json_mode() const noexcept { return json_mode_; }

    /// Appends user turn, compacts oldest unpinned turns if over threshold, renders prompt, and generates.
    core::Status send_user_message(std::string user_text,
                                   const SamplingParams& params,
                                   const TokenCallback& on_token,
                                   std::string* out_assistant_reply = nullptr,
                                   GenerationStats* out_stats = nullptr,
                                   agent::CompactionReport* out_compaction = nullptr);

    [[nodiscard]] const std::vector<agent::ProjectMemoryDocument>& project_memory() const noexcept {
        return memory_docs_;
    }
    [[nodiscard]] const agent::ContextCompactor& compactor() const noexcept { return compactor_; }
    [[nodiscard]] std::string format_prompt() const;

private:
    CpuInferenceEngine& engine_;
    std::vector<agent::ProjectMemoryDocument> memory_docs_{};
    agent::ContextCompactor compactor_;
    bool json_mode_{false};
};

}  // namespace movin::inference
