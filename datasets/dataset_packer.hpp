#pragma once

#include "core/types.hpp"
#include "datasets/token_shard.hpp"
#include "tensor/cpu_tensor.hpp"
#include "tokenizer/tokenizer_interface.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace movin::datasets {

struct PackStats {
    std::size_t documents_read{0};
    std::size_t documents_deduplicated{0};
    std::size_t train_tokens{0};
    std::size_t val_tokens{0};
};

/// Deduplicates and tokenizes text/JSONL documents into train and validation `.mvt` shards.
class DatasetPacker {
public:
    static core::Status pack_documents(const std::vector<std::string>& documents,
                                       const tokenizer::ITokenizer& tokenizer,
                                       const std::string& train_shard_path,
                                       const std::string& val_shard_path,
                                       double val_ratio = 0.05,
                                       bool deduplicate = true,
                                       PackStats* out_stats = nullptr);

    static core::Status pack_files(const std::vector<std::string>& input_paths,
                                   const tokenizer::ITokenizer& tokenizer,
                                   const std::string& train_shard_path,
                                   const std::string& val_shard_path,
                                   double val_ratio = 0.05,
                                   bool deduplicate = true,
                                   PackStats* out_stats = nullptr);
};

struct BatchPair {
    std::shared_ptr<tensor::CpuTensor> inputs;   // UINT32 [B, T]
    std::shared_ptr<tensor::CpuTensor> targets;  // UINT32 [B, T]
};

/// Deterministic resumable sequence batcher over an in-memory `.mvt` TokenShardReader.
class PackedBatchLoader {
public:
    PackedBatchLoader(TokenShardReader shard, std::uint32_t batch_size, std::uint32_t seq_len);

    /// Reads next [batch_size, seq_len] input/target shifted pair, wrapping cleanly across epochs.
    [[nodiscard]] BatchPair next_batch();

    [[nodiscard]] std::uint64_t cursor() const noexcept { return cursor_; }
    [[nodiscard]] std::uint64_t epoch() const noexcept { return epoch_; }
    [[nodiscard]] std::uint64_t total_tokens() const noexcept { return shard_.token_count(); }
    [[nodiscard]] std::uint64_t total_sequences_per_epoch() const noexcept;

    void set_state(std::uint64_t cursor, std::uint64_t epoch);

private:
    TokenShardReader shard_{};
    std::uint32_t batch_size_{1};
    std::uint32_t seq_len_{1};
    std::uint64_t cursor_{0};
    std::uint64_t epoch_{0};
};

}  // namespace movin::datasets
