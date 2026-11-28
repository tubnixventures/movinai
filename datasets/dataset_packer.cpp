#include "datasets/dataset_packer.hpp"
#include "core/json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace movin::datasets {

namespace {

std::uint64_t fnv1a_hash(std::string_view text) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : text) {
        h ^= static_cast<std::uint8_t>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string format_jsonl_record(const core::JsonValue& val) {
    if (!val.is_object()) return {};
    const auto& obj = val.as_object();
    if (const auto* txt = val.find("text"); txt != nullptr && txt->is_string()) {
        return txt->as_string();
    }
    if (const auto* msgs = val.find("messages"); msgs != nullptr && msgs->is_array()) {
        std::ostringstream oss;
        for (const auto& item : msgs->as_array()) {
            if (!item.is_object()) continue;
            const auto* role = item.find("role");
            const auto* content = item.find("content");
            if (role && role->is_string() && content && content->is_string()) {
                oss << "<|" << role->as_string() << "|>\n" << content->as_string() << "\n";
            }
        }
        return oss.str();
    }
    (void)obj;
    return {};
}

}  // namespace

core::Status DatasetPacker::pack_documents(const std::vector<std::string>& documents,
                                           const tokenizer::ITokenizer& tokenizer,
                                           const std::string& train_shard_path,
                                           const std::string& val_shard_path,
                                           double val_ratio,
                                           bool deduplicate,
                                           PackStats* out_stats) {
    if (val_ratio < 0.0 || val_ratio >= 1.0) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "val_ratio must be in [0.0, 1.0)");
    }

    PackStats stats{};
    std::unordered_set<std::uint64_t> seen_hashes;
    std::vector<std::string_view> unique_docs;
    unique_docs.reserve(documents.size());

    for (const auto& doc : documents) {
        if (doc.empty()) continue;
        ++stats.documents_read;
        if (deduplicate) {
            const std::uint64_t h = fnv1a_hash(doc);
            if (!seen_hashes.insert(h).second) {
                ++stats.documents_deduplicated;
                continue;
            }
        }
        unique_docs.push_back(doc);
    }

    std::size_t val_doc_count = 0;
    if (val_ratio > 0.0 && unique_docs.size() >= 2) {
        val_doc_count = static_cast<std::size_t>(
            std::max(1.0, std::floor(static_cast<double>(unique_docs.size()) * val_ratio)));
        if (val_doc_count >= unique_docs.size()) {
            val_doc_count = unique_docs.size() - 1;
        }
    }
    const std::size_t train_doc_count = unique_docs.size() - val_doc_count;

    std::vector<std::uint32_t> train_tokens;
    std::vector<std::uint32_t> val_tokens;

    for (std::size_t i = 0; i < unique_docs.size(); ++i) {
        auto encoded = tokenizer.encode(unique_docs[i], false, true);
        if (i < train_doc_count) {
            train_tokens.insert(train_tokens.end(), encoded.begin(), encoded.end());
        } else {
            val_tokens.insert(val_tokens.end(), encoded.begin(), encoded.end());
        }
    }

    stats.train_tokens = train_tokens.size();
    stats.val_tokens = val_tokens.size();
    if (out_stats) *out_stats = stats;

    auto st = TokenShardWriter::write_file(train_shard_path, train_tokens, tokenizer.vocab_size());
    if (!st.ok()) return st;

    if (!val_shard_path.empty()) {
        st = TokenShardWriter::write_file(val_shard_path, val_tokens, tokenizer.vocab_size());
        if (!st.ok()) return st;
    }
    return core::Status::success();
}

core::Status DatasetPacker::pack_files(const std::vector<std::string>& input_paths,
                                       const tokenizer::ITokenizer& tokenizer,
                                       const std::string& train_shard_path,
                                       const std::string& val_shard_path,
                                       double val_ratio,
                                       bool deduplicate,
                                       PackStats* out_stats) {
    if (input_paths.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "pack_files requires at least one input file");
    }

    std::vector<std::string> docs;
    for (const auto& path : input_paths) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return core::Status::error(core::ErrorCode::FileNotFound,
                                       "Dataset file not found: " + path);
        }
        const std::string ext = std::filesystem::path(path).extension().string();
        if (ext == ".jsonl") {
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty()) continue;
                try {
                    const auto parsed = core::JsonValue::parse(line);
                    std::string rec = format_jsonl_record(parsed);
                    if (!rec.empty()) docs.push_back(std::move(rec));
                } catch (const std::exception& ex) {
                    return core::Status::error(core::ErrorCode::ConfigParseError,
                                               "Invalid JSONL line in " + path + ": " + ex.what());
                }
            }
        } else {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            std::string content = oss.str();
            if (!content.empty()) docs.push_back(std::move(content));
        }
    }

    return pack_documents(docs, tokenizer, train_shard_path, val_shard_path, val_ratio,
                          deduplicate, out_stats);
}

PackedBatchLoader::PackedBatchLoader(TokenShardReader shard,
                                     std::uint32_t batch_size,
                                     std::uint32_t seq_len)
    : shard_(std::move(shard)), batch_size_(batch_size), seq_len_(seq_len) {
    if (batch_size_ == 0 || seq_len_ == 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "PackedBatchLoader requires batch_size > 0 and seq_len > 0");
    }
    if (shard_.token_count() <= static_cast<std::uint64_t>(seq_len_)) {
        throw core::MovinException(
            core::ErrorCode::InvalidArgument,
            "PackedBatchLoader shard needs at least seq_len + 1 tokens (got " +
                std::to_string(shard_.token_count()) + ")");
    }
}

std::uint64_t PackedBatchLoader::total_sequences_per_epoch() const noexcept {
    const std::uint64_t n = shard_.token_count();
    if (n <= seq_len_) return 0;
    return (n - 1) / seq_len_;
}

void PackedBatchLoader::set_state(std::uint64_t cursor, std::uint64_t epoch) {
    if (cursor >= shard_.token_count()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "PackedBatchLoader cursor exceeds shard token count");
    }
    cursor_ = cursor;
    epoch_ = epoch;
}

BatchPair PackedBatchLoader::next_batch() {
    const auto& toks = shard_.tokens();
    const std::uint64_t n = toks.size();
    const std::size_t B = batch_size_;
    const std::size_t T = seq_len_;

    std::vector<std::uint32_t> in_vec(B * T);
    std::vector<std::uint32_t> tgt_vec(B * T);

    for (std::size_t b = 0; b < B; ++b) {
        if (cursor_ + T >= n) {
            cursor_ = 0;
            ++epoch_;
        }
        for (std::size_t t = 0; t < T; ++t) {
            in_vec[b * T + t] = toks[cursor_ + t];
            tgt_vec[b * T + t] = toks[cursor_ + t + 1];
        }
        cursor_ += T;
    }

    BatchPair pair;
    pair.inputs = tensor::CpuTensor::from_u32_vector(tensor::Shape({B, T}), in_vec);
    pair.targets = tensor::CpuTensor::from_u32_vector(tensor::Shape({B, T}), tgt_vec);
    return pair;
}

}  // namespace movin::datasets
