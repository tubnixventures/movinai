#include "datasets/corpus_builder.hpp"
#include "core/json.hpp"
#include "datasets/dataset_packer.hpp"
#include "datasets/token_shard.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace movin::datasets {

namespace {

std::uint64_t fnv1a_doc_hash(std::string_view text) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : text) {
        h ^= static_cast<std::uint8_t>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string extract_jsonl_text(const core::JsonValue& val) {
    if (!val.is_object()) return {};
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
    return {};
}

bool is_allowed_repo_extension(const std::filesystem::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".hpp" || ext == ".cpp" || ext == ".md";
}

bool is_excluded_repo_dir(const std::filesystem::path& dir_name) {
    const std::string s = dir_name.filename().string();
    return s == ".git" || s == "build" || s == "build_release" || s == "node_modules" ||
           s == "artifacts" || s == "corpora" || s == "dist" || s == ".movin";
}

core::Status pack_single_shard(const std::vector<std::string>& docs,
                               const tokenizer::ITokenizer& tok,
                               const std::string& shard_path,
                               std::uint64_t& out_tokens) {
    std::vector<std::uint32_t> tokens;
    for (const auto& d : docs) {
        if (d.empty()) continue;
        auto enc = tok.encode(d, false, true);
        tokens.insert(tokens.end(), enc.begin(), enc.end());
    }
    out_tokens = static_cast<std::uint64_t>(tokens.size());
    return TokenShardWriter::write_file(shard_path, tokens, tok.vocab_size());
}

}  // namespace

core::Status CorpusBuilder::load_documents_from_file(const std::string& path,
                                                     std::vector<std::string>& out_docs) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Corpus file not found: " + path);
    }

    const std::string ext = std::filesystem::path(path).extension().string();
    if (ext == ".jsonl") {
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            try {
                const auto parsed = core::JsonValue::parse(line);
                std::string doc = extract_jsonl_text(parsed);
                if (!doc.empty()) {
                    out_docs.push_back(std::move(doc));
                }
            } catch (const std::exception& ex) {
                return core::Status::error(core::ErrorCode::ConfigParseError,
                                           "Invalid JSONL in " + path + ": " + ex.what());
            }
        }
    } else {
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string text = oss.str();
        if (!text.empty()) {
            out_docs.push_back(std::move(text));
        }
    }
    return core::Status::success();
}

core::Status CorpusBuilder::collect_baseline_corpus(const std::string& repo_root,
                                                    bool include_repo_sources,
                                                    CorpusCollection& out_corpus) {
    namespace fs = std::filesystem;
    out_corpus = CorpusCollection{};

    const fs::path root(repo_root);
    const fs::path corpora_dir = root / "datasets" / "corpora";
    if (!fs::exists(corpora_dir)) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Missing datasets/corpora directory in " + repo_root);
    }

    // 1. Load held-out validation corpora first so we can strictly block any leakage
    auto st = load_documents_from_file((corpora_dir / "val_en.jsonl").string(), out_corpus.val_en_docs);
    if (!st.ok()) return st;
    st = load_documents_from_file((corpora_dir / "val_sw.jsonl").string(), out_corpus.val_sw_docs);
    if (!st.ok()) return st;
    st = load_documents_from_file((corpora_dir / "val_code.jsonl").string(), out_corpus.val_code_docs);
    if (!st.ok()) return st;

    std::unordered_set<std::uint64_t> val_hashes;
    auto register_val = [&](const std::vector<std::string>& docs) {
        for (const auto& d : docs) {
            val_hashes.insert(fnv1a_doc_hash(d));
            out_corpus.all_val_docs.push_back(d);
            out_corpus.total_val_bytes += d.size();
        }
    };
    register_val(out_corpus.val_en_docs);
    register_val(out_corpus.val_sw_docs);
    register_val(out_corpus.val_code_docs);

    // 2. Load curated trilingual training JSONL files
    const std::array<const char*, 4> train_files = {
        "train_en.jsonl",
        "train_sw.jsonl",
        "train_code.jsonl",
        "train_math_debug.jsonl",
    };

    std::unordered_set<std::uint64_t> train_hashes;
    auto push_train_doc = [&](std::string doc) {
        if (doc.empty()) return;
        const std::uint64_t h = fnv1a_doc_hash(doc);
        if (val_hashes.count(h) > 0 || !train_hashes.insert(h).second) {
            return;
        }
        out_corpus.total_train_bytes += doc.size();
        out_corpus.train_docs.push_back(std::move(doc));
    };

    for (const char* fname : train_files) {
        std::vector<std::string> raw_docs;
        st = load_documents_from_file((corpora_dir / fname).string(), raw_docs);
        if (!st.ok()) return st;
        for (auto& d : raw_docs) {
            push_train_doc(std::move(d));
        }
    }

    // 3. Optionally enrich vocabulary & code coverage with checked-in C++20 / Markdown sources
    if (include_repo_sources) {
        std::vector<fs::path> repo_files;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(root, ec), end; it != end; it.increment(ec)) {
            if (ec) break;
            if (it->is_directory() && is_excluded_repo_dir(it->path())) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file() && is_allowed_repo_extension(it->path())) {
                repo_files.push_back(it->path());
            }
        }
        std::sort(repo_files.begin(), repo_files.end());
        for (const auto& p : repo_files) {
            std::vector<std::string> docs;
            if (load_documents_from_file(p.string(), docs).ok()) {
                for (auto& d : docs) {
                    push_train_doc(std::move(d));
                }
            }
        }
    }

    if (out_corpus.train_docs.empty() || out_corpus.all_val_docs.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Collected corpus has empty train or validation split");
    }
    return core::Status::success();
}

core::Status CorpusBuilder::prepare_baseline_artifacts(
    const CorpusCollection& corpus,
    const std::string& output_dir,
    std::uint32_t target_vocab_size,
    std::uint32_t min_merge_frequency,
    BaselineDatasetArtifacts& out_artifacts) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    if (ec) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed creating artifact directory: " + ec.message());
    }

    tokenizer::TokenizerConfig tcfg;
    tcfg.target_vocab_size = target_vocab_size;
    tcfg.min_merge_frequency = std::max<std::uint32_t>(1, min_merge_frequency);

    tokenizer::ByteLevelBpeTokenizer tok(tcfg);
    auto st = tok.train_from_corpus(corpus.train_docs, tcfg);
    if (!st.ok()) return st;

    const fs::path base(output_dir);
    out_artifacts.tokenizer_dir = (base / "tokenizer").string();
    st = tok.save(out_artifacts.tokenizer_dir);
    if (!st.ok()) return st;

    out_artifacts.actual_vocab_size = tok.vocab_size();
    out_artifacts.train_shard_path = (base / "train.mvt").string();
    out_artifacts.val_shard_path = (base / "val.mvt").string();
    out_artifacts.val_en_shard_path = (base / "val_en.mvt").string();
    out_artifacts.val_sw_shard_path = (base / "val_sw.mvt").string();
    out_artifacts.val_code_shard_path = (base / "val_code.mvt").string();

    st = pack_single_shard(corpus.train_docs, tok, out_artifacts.train_shard_path,
                           out_artifacts.train_tokens);
    if (!st.ok()) return st;

    st = pack_single_shard(corpus.all_val_docs, tok, out_artifacts.val_shard_path,
                           out_artifacts.val_tokens);
    if (!st.ok()) return st;

    st = pack_single_shard(corpus.val_en_docs, tok, out_artifacts.val_en_shard_path,
                           out_artifacts.val_en_tokens);
    if (!st.ok()) return st;

    st = pack_single_shard(corpus.val_sw_docs, tok, out_artifacts.val_sw_shard_path,
                           out_artifacts.val_sw_tokens);
    if (!st.ok()) return st;

    st = pack_single_shard(corpus.val_code_docs, tok, out_artifacts.val_code_shard_path,
                           out_artifacts.val_code_tokens);
    if (!st.ok()) return st;

    return core::Status::success();
}

}  // namespace movin::datasets
