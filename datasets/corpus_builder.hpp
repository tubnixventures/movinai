#pragma once

#include "core/types.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace movin::datasets {

struct CorpusCollection {
    std::vector<std::string> train_docs{};
    std::vector<std::string> val_en_docs{};
    std::vector<std::string> val_sw_docs{};
    std::vector<std::string> val_code_docs{};
    std::vector<std::string> all_val_docs{};
    std::uint64_t total_train_bytes{0};
    std::uint64_t total_val_bytes{0};
};

struct BaselineDatasetArtifacts {
    std::string tokenizer_dir{};
    std::string train_shard_path{};
    std::string val_shard_path{};
    std::string val_en_shard_path{};
    std::string val_sw_shard_path{};
    std::string val_code_shard_path{};
    std::uint32_t actual_vocab_size{0};
    std::uint64_t train_tokens{0};
    std::uint64_t val_tokens{0};
    std::uint64_t val_en_tokens{0};
    std::uint64_t val_sw_tokens{0};
    std::uint64_t val_code_tokens{0};
};

/// Loads trilingual JSONL corpora + optional repository C++/Markdown sources, verifies
/// zero train/val leakage via FNV-1a hashes, trains ByteLevelBpeTokenizer, and packs shards.
class CorpusBuilder {
public:
    /// Parses `.jsonl` (`text` or `messages`) or plain text/source files into clean documents.
    static core::Status load_documents_from_file(const std::string& path,
                                                 std::vector<std::string>& out_docs);

    /// Collects curated `datasets/corpora/*.jsonl` plus optionally repository `.hpp/.cpp/.md` files.
    static core::Status collect_baseline_corpus(const std::string& repo_root,
                                                bool include_repo_sources,
                                                CorpusCollection& out_corpus);

    /// Trains BPE tokenizer on train docs and writes deduplicated train & domain validation shards.
    static core::Status prepare_baseline_artifacts(
        const CorpusCollection& corpus,
        const std::string& output_dir,
        std::uint32_t target_vocab_size,
        std::uint32_t min_merge_frequency,
        BaselineDatasetArtifacts& out_artifacts);
};

}  // namespace movin::datasets
