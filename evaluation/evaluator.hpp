#pragma once

#include "core/types.hpp"
#include "neural/transformer_model.hpp"
#include "tokenizer/tokenizer_interface.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace movin::evaluation {

struct DomainEvalMetrics {
    std::string domain{};
    std::uint64_t total_tokens{0};
    double mean_loss{0.0};
    double perplexity{0.0};
    double bytes_per_token{0.0};
};

struct GenerationProbe {
    std::string domain{};
    std::string prompt{};
    std::string completion{};
    std::uint32_t generated_tokens{0};
    double tokens_per_second{0.0};
};

struct BaselineEvalReport {
    std::string model_name{};
    std::uint64_t parameter_count{0};
    std::uint32_t vocab_size{0};
    std::uint64_t train_step{0};
    std::uint64_t tokens_seen{0};
    double initial_val_loss{0.0};
    double initial_val_ppl{0.0};
    double final_val_loss{0.0};
    double final_val_ppl{0.0};
    DomainEvalMetrics en_metrics{};
    DomainEvalMetrics sw_metrics{};
    DomainEvalMetrics code_metrics{};
    std::vector<GenerationProbe> probes{};
};

/// Empirical evaluator for held-out perplexity (English, Kiswahili, Code) and KV-cached probes.
class Evaluator {
public:
    /// Evaluates autoregressive cross-entropy & perplexity over held-out domain text samples.
    [[nodiscard]] static DomainEvalMetrics evaluate_texts(
        neural::TransformerModel& model,
        const tokenizer::ITokenizer& tokenizer,
        const std::string& domain_name,
        const std::vector<std::string>& texts,
        std::uint32_t max_seq_len);

    /// Evaluates autoregressive cross-entropy & perplexity on a `.mvt` validation shard.
    [[nodiscard]] static DomainEvalMetrics evaluate_shard(
        neural::TransformerModel& model,
        const std::string& domain_name,
        const std::string& shard_path,
        std::uint32_t seq_len,
        std::uint32_t max_batches = 0);

    /// Runs deterministic greedy decoding with Prefix/Single-Sequence KV Cache.
    [[nodiscard]] static GenerationProbe generate_greedy(
        neural::TransformerModel& model,
        const tokenizer::ITokenizer& tokenizer,
        const std::string& domain,
        const std::string& prompt,
        std::uint32_t max_new_tokens);

    /// Writes BaselineEvalReport cleanly as formatted JSON.
    static core::Status write_report_json(const std::string& output_path,
                                          const BaselineEvalReport& report);
};

}  // namespace movin::evaluation
