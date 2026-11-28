#include "tokenizer/bpe_tokenizer.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_set>

namespace movin::tokenizer {

namespace {

constexpr bool is_ascii_letter_or_underscore(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

constexpr bool is_ascii_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
}

constexpr bool is_word_byte(unsigned char c) noexcept {
    return is_ascii_letter_or_underscore(c) || (c >= 0x80U);
}

constexpr bool is_operator_byte(unsigned char c) noexcept {
    switch (c) {
        case '+':
        case '-':
        case '*':
        case '/':
        case '=':
        case '<':
        case '>':
        case '!':
        case '&':
        case '|':
        case '^':
        case '~':
        case '%':
        case ':':
        case '?':
            return true;
        default:
            return false;
    }
}

std::size_t count_utf8_codepoints(std::string_view text) noexcept {
    std::size_t count = 0;
    for (const char ch : text) {
        const auto b = static_cast<unsigned char>(ch);
        if ((b & 0xC0U) != 0x80U) {
            ++count;
        }
    }
    return count;
}

std::string json_escape_bytes(std::string_view bytes) {
    std::ostringstream oss;
    oss << '"';
    for (const char ch : bytes) {
        const auto b = static_cast<unsigned char>(ch);
        switch (b) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (b < 0x20U || b >= 0x7FU) {
                    oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                        << static_cast<unsigned int>(b) << std::dec;
                } else {
                    oss << static_cast<char>(b);
                }
                break;
        }
    }
    oss << '"';
    return oss.str();
}

bool validate_special_tokens(const SpecialTokens& sp, std::string& err) {
    std::array<std::uint32_t, ByteLevelBpeTokenizer::kNumSpecialTokens> ids = {
        sp.pad_id,
        sp.bos_id,
        sp.eos_id,
        sp.unk_id,
        sp.tool_call_start_id,
        sp.tool_call_end_id,
        sp.tool_result_start_id,
        sp.tool_result_end_id,
    };
    std::array<bool, ByteLevelBpeTokenizer::kNumSpecialTokens> seen{};
    for (const std::uint32_t id : ids) {
        if (id >= ByteLevelBpeTokenizer::kNumSpecialTokens) {
            err = "Special token IDs must lie in [0, 7]";
            return false;
        }
        if (seen[id]) {
            err = "Duplicate special token ID detected";
            return false;
        }
        seen[id] = true;
    }
    return true;
}

struct HeapEntry {
    std::uint64_t freq{0};
    std::uint64_t pair_key{0};

    bool operator<(const HeapEntry& other) const noexcept {
        if (freq != other.freq) {
            return freq < other.freq;
        }
        // Smaller pair_key wins ties deterministically
        return pair_key > other.pair_key;
    }
};

}  // namespace

ByteLevelBpeTokenizer::ByteLevelBpeTokenizer(TokenizerConfig cfg) : cfg_(cfg) {
    init_base_vocab();
    rebuild_lookup_tables();
}

std::uint32_t ByteLevelBpeTokenizer::vocab_size() const noexcept {
    return static_cast<std::uint32_t>(vocab_bytes_.size());
}

std::string ByteLevelBpeTokenizer::special_token_text(std::uint32_t id,
                                                        const SpecialTokens& sp) noexcept {
    if (id == sp.pad_id) return "<|pad|>";
    if (id == sp.bos_id) return "<|bos|>";
    if (id == sp.eos_id) return "<|eos|>";
    if (id == sp.unk_id) return "<|unk|>";
    if (id == sp.tool_call_start_id) return "<|tool_call|>";
    if (id == sp.tool_call_end_id) return "<|/tool_call|>";
    if (id == sp.tool_result_start_id) return "<|tool_result|>";
    if (id == sp.tool_result_end_id) return "<|/tool_result|>";
    return "<|special|>";
}

void ByteLevelBpeTokenizer::init_base_vocab() {
    vocab_bytes_.clear();
    merges_.clear();
    vocab_bytes_.resize(kMinVocabSize);

    for (std::uint32_t i = 0; i < kNumSpecialTokens; ++i) {
        vocab_bytes_[i] = special_token_text(i, cfg_.special);
    }
    for (std::uint32_t b = 0; b < 256; ++b) {
        vocab_bytes_[kBaseByteOffset + b] = std::string(1, static_cast<char>(b));
    }
}

void ByteLevelBpeTokenizer::rebuild_lookup_tables() {
    merge_ranks_.clear();
    merge_ranks_.reserve(merges_.size() * 2 + 16);
    for (std::size_t rank = 0; rank < merges_.size(); ++rank) {
        const auto& m = merges_[rank];
        merge_ranks_[make_pair_key(m.left_id, m.right_id)] = static_cast<std::uint32_t>(rank);
    }

    special_literals_.clear();
    for (std::uint32_t i = 0; i < kNumSpecialTokens; ++i) {
        special_literals_.emplace_back(vocab_bytes_[i], i);
    }
    // Longest literal first so prefixes like <|tool_call|> never shadow longer markers
    std::sort(special_literals_.begin(), special_literals_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

std::vector<std::string> ByteLevelBpeTokenizer::pretokenize(std::string_view text,
                                                            const TokenizerConfig& cfg) {
    std::vector<std::string> chunks;
    const std::size_t n = text.size();
    std::size_t i = 0;
    const std::size_t max_indent =
        std::max<std::size_t>(1, static_cast<std::size_t>(cfg.max_indentation_run));

    while (i < n) {
        const auto c = static_cast<unsigned char>(text[i]);

        // 1. Newlines (\r\n or \n or \r)
        if (c == '\r') {
            if (i + 1 < n && text[i + 1] == '\n') {
                chunks.emplace_back(text.substr(i, 2));
                i += 2;
            } else {
                chunks.emplace_back(text.substr(i, 1));
                ++i;
            }
            continue;
        }
        if (c == '\n') {
            chunks.emplace_back(text.substr(i, 1));
            ++i;
            continue;
        }

        // 2. Tabs (merge up to max_indentation_run when enabled)
        if (c == '\t') {
            if (cfg.merge_indentation_runs) {
                std::size_t end = i + 1;
                while (end < n && text[end] == '\t' && (end - i) < max_indent) {
                    ++end;
                }
                chunks.emplace_back(text.substr(i, end - i));
                i = end;
            } else {
                chunks.emplace_back(text.substr(i, 1));
                ++i;
            }
            continue;
        }

        // 3. Spaces: single leading space + word OR indentation space run
        if (c == ' ') {
            if (i + 1 < n && is_word_byte(static_cast<unsigned char>(text[i + 1]))) {
                std::size_t end = i + 2;
                while (end < n && is_word_byte(static_cast<unsigned char>(text[end]))) {
                    ++end;
                }
                chunks.emplace_back(text.substr(i, end - i));
                i = end;
                continue;
            }
            if (cfg.merge_indentation_runs) {
                std::size_t end = i + 1;
                while (end < n && text[end] == ' ' && (end - i) < max_indent) {
                    ++end;
                }
                chunks.emplace_back(text.substr(i, end - i));
                i = end;
            } else {
                chunks.emplace_back(text.substr(i, 1));
                ++i;
            }
            continue;
        }

        // 4. Digits (single-digit splitting for arithmetic consistency)
        if (is_ascii_digit(c)) {
            if (cfg.split_digits) {
                chunks.emplace_back(text.substr(i, 1));
                ++i;
            } else {
                std::size_t end = i + 1;
                while (end < n && is_ascii_digit(static_cast<unsigned char>(text[end]))) {
                    ++end;
                }
                chunks.emplace_back(text.substr(i, end - i));
                i = end;
            }
            continue;
        }

        // 5. Letters / underscores / UTF-8 multibyte word spans
        if (is_word_byte(c)) {
            std::size_t end = i + 1;
            while (end < n && is_word_byte(static_cast<unsigned char>(text[end]))) {
                ++end;
            }
            chunks.emplace_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        // 6. Code operators grouped up to 3 chars (e.g. ->, ::, ==, !=, <=, >=, &&, ||, <<=)
        if (is_operator_byte(c)) {
            std::size_t end = i + 1;
            while (end < n && is_operator_byte(static_cast<unsigned char>(text[end])) &&
                   (end - i) < 3) {
                ++end;
            }
            chunks.emplace_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        // 7. Delimiters and all remaining single bytes
        chunks.emplace_back(text.substr(i, 1));
        ++i;
    }

    return chunks;
}

core::Status ByteLevelBpeTokenizer::train_from_corpus(const std::vector<std::string>& texts,
                                                      const TokenizerConfig& cfg) {
    if (cfg.target_vocab_size < kMinVocabSize) {
        return core::Status::error(
            core::ErrorCode::InvalidArgument,
            "target_vocab_size must be at least " + std::to_string(kMinVocabSize));
    }
    if (cfg.min_merge_frequency == 0) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "min_merge_frequency must be >= 1");
    }
    std::string sp_err;
    if (!validate_special_tokens(cfg.special, sp_err)) {
        return core::Status::error(core::ErrorCode::InvalidArgument, sp_err);
    }

    cfg_ = cfg;
    init_base_vocab();
    rebuild_lookup_tables();

    // 1. Pre-tokenize corpus into unique chunks and their total counts
    std::unordered_map<std::string, std::uint64_t> chunk_counts;
    for (const auto& doc : texts) {
        // Split around special token literals so training never merges special markers with text
        std::size_t pos = 0;
        while (pos <= doc.size()) {
            std::size_t next_special = std::string::npos;
            std::size_t special_len = 0;
            for (const auto& [lit, id] : special_literals_) {
                (void)id;
                const std::size_t found = doc.find(lit, pos);
                if (found != std::string::npos && found < next_special) {
                    next_special = found;
                    special_len = lit.size();
                }
            }
            const std::string_view seg =
                (next_special == std::string::npos)
                    ? std::string_view(doc).substr(pos)
                    : std::string_view(doc).substr(pos, next_special - pos);
            for (const auto& chunk : pretokenize(seg, cfg_)) {
                ++chunk_counts[chunk];
            }
            if (next_special == std::string::npos) break;
            pos = next_special + special_len;
        }
    }

    struct WordEntry {
        std::vector<std::uint32_t> tokens;
        std::uint64_t freq{0};
    };

    std::vector<WordEntry> words;
    words.reserve(chunk_counts.size());
    for (const auto& [chunk, freq] : chunk_counts) {
        WordEntry entry;
        entry.freq = freq;
        entry.tokens.reserve(chunk.size());
        for (const char ch : chunk) {
            entry.tokens.push_back(kBaseByteOffset + static_cast<std::uint32_t>(static_cast<unsigned char>(ch)));
        }
        if (entry.tokens.size() >= 2) {
            words.push_back(std::move(entry));
        }
    }

    // 2. Build initial pair frequency table, inverted index, and deterministic max-heap
    std::unordered_map<std::uint64_t, std::int64_t> pair_counts;
    std::unordered_map<std::uint64_t, std::unordered_set<std::size_t>> pair_to_words;

    for (std::size_t wi = 0; wi < words.size(); ++wi) {
        const auto& toks = words[wi].tokens;
        const std::int64_t f = static_cast<std::int64_t>(words[wi].freq);
        for (std::size_t j = 0; j + 1 < toks.size(); ++j) {
            const std::uint64_t key = make_pair_key(toks[j], toks[j + 1]);
            pair_counts[key] += f;
            pair_to_words[key].insert(wi);
        }
    }

    std::priority_queue<HeapEntry> heap;
    for (const auto& [key, cnt] : pair_counts) {
        if (cnt >= static_cast<std::int64_t>(cfg_.min_merge_frequency)) {
            heap.push(HeapEntry{static_cast<std::uint64_t>(cnt), key});
        }
    }

    const std::size_t max_merges = static_cast<std::size_t>(cfg_.target_vocab_size - kMinVocabSize);
    std::vector<std::uint64_t> dirty_keys;

    // 3. Iteratively merge most frequent pairs
    for (std::size_t step = 0; step < max_merges; ++step) {
        HeapEntry best{};
        bool found_best = false;
        while (!heap.empty()) {
            const HeapEntry top = heap.top();
            heap.pop();
            const auto it = pair_counts.find(top.pair_key);
            if (it == pair_counts.end() || it->second <= 0) continue;
            if (static_cast<std::uint64_t>(it->second) != top.freq) continue;
            if (top.freq < cfg_.min_merge_frequency) break;
            best = top;
            found_best = true;
            break;
        }
        if (!found_best) {
            break;
        }

        const std::uint32_t left_id = static_cast<std::uint32_t>(best.pair_key >> 32U);
        const std::uint32_t right_id = static_cast<std::uint32_t>(best.pair_key & 0xFFFFFFFFULL);
        const std::uint32_t merged_id = static_cast<std::uint32_t>(vocab_bytes_.size());

        vocab_bytes_.push_back(vocab_bytes_[left_id] + vocab_bytes_[right_id]);
        merges_.push_back(BpeMergeRule{left_id, right_id, merged_id});

        auto affected_it = pair_to_words.find(best.pair_key);
        if (affected_it == pair_to_words.end()) {
            pair_counts.erase(best.pair_key);
            continue;
        }

        std::vector<std::size_t> affected_words(affected_it->second.begin(),
                                                affected_it->second.end());
        pair_to_words.erase(affected_it);
        pair_counts.erase(best.pair_key);
        dirty_keys.clear();

        for (const std::size_t wi : affected_words) {
            auto& toks = words[wi].tokens;
            const std::int64_t f = static_cast<std::int64_t>(words[wi].freq);

            // Subtract old adjacent pairs for this word
            for (std::size_t j = 0; j + 1 < toks.size(); ++j) {
                const std::uint64_t key = make_pair_key(toks[j], toks[j + 1]);
                if (key == best.pair_key) continue;
                auto pc_it = pair_counts.find(key);
                if (pc_it != pair_counts.end()) {
                    pc_it->second -= f;
                    dirty_keys.push_back(key);
                    if (pc_it->second <= 0) {
                        pair_counts.erase(pc_it);
                    }
                }
                auto pw_it = pair_to_words.find(key);
                if (pw_it != pair_to_words.end()) {
                    pw_it->second.erase(wi);
                }
            }

            // Merge non-overlapping occurrences of (left_id, right_id) left-to-right
            std::vector<std::uint32_t> merged;
            merged.reserve(toks.size());
            std::size_t j = 0;
            while (j < toks.size()) {
                if (j + 1 < toks.size() && toks[j] == left_id && toks[j + 1] == right_id) {
                    merged.push_back(merged_id);
                    j += 2;
                } else {
                    merged.push_back(toks[j]);
                    ++j;
                }
            }
            toks.swap(merged);

            // Add new adjacent pairs for updated word
            for (std::size_t k = 0; k + 1 < toks.size(); ++k) {
                const std::uint64_t key = make_pair_key(toks[k], toks[k + 1]);
                pair_counts[key] += f;
                pair_to_words[key].insert(wi);
                dirty_keys.push_back(key);
            }
        }

        std::sort(dirty_keys.begin(), dirty_keys.end());
        dirty_keys.erase(std::unique(dirty_keys.begin(), dirty_keys.end()), dirty_keys.end());
        for (const std::uint64_t key : dirty_keys) {
            const auto it = pair_counts.find(key);
            if (it != pair_counts.end() &&
                static_cast<std::uint64_t>(it->second) >= cfg_.min_merge_frequency) {
                heap.push(HeapEntry{static_cast<std::uint64_t>(it->second), key});
            }
        }
    }

    rebuild_lookup_tables();
    return core::Status::success();
}

core::Status ByteLevelBpeTokenizer::train_from_files(const std::vector<std::string>& corpus_paths,
                                                     const TokenizerConfig& cfg) {
    if (corpus_paths.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "train_from_files requires at least one corpus path");
    }
    std::vector<std::string> texts;
    texts.reserve(corpus_paths.size());
    for (const auto& path : corpus_paths) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return core::Status::error(core::ErrorCode::FileNotFound,
                                       "Corpus file not found: " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        texts.push_back(oss.str());
    }
    return train_from_corpus(texts, cfg);
}

std::vector<std::uint32_t> ByteLevelBpeTokenizer::encode_chunk(std::string_view chunk) const {
    std::vector<std::uint32_t> ids;
    ids.reserve(chunk.size());
    for (const char ch : chunk) {
        ids.push_back(kBaseByteOffset + static_cast<std::uint32_t>(static_cast<unsigned char>(ch)));
    }
    if (ids.size() < 2 || merge_ranks_.empty()) {
        return ids;
    }

    std::vector<std::uint32_t> next_ids;
    while (ids.size() >= 2) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t best_left = 0;
        std::uint32_t best_right = 0;

        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto it = merge_ranks_.find(make_pair_key(ids[i], ids[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_left = ids[i];
                best_right = ids[i + 1];
            }
        }
        if (best_rank == std::numeric_limits<std::uint32_t>::max()) {
            break;
        }

        const std::uint32_t merged_id = merges_[best_rank].merged_id;
        next_ids.clear();
        std::size_t i = 0;
        while (i < ids.size()) {
            if (i + 1 < ids.size() && ids[i] == best_left && ids[i + 1] == best_right) {
                next_ids.push_back(merged_id);
                i += 2;
            } else {
                next_ids.push_back(ids[i]);
                ++i;
            }
        }
        ids.swap(next_ids);
    }
    return ids;
}

void ByteLevelBpeTokenizer::encode_segment(std::string_view segment,
                                           std::vector<std::uint32_t>& out_ids) const {
    if (segment.empty()) return;
    const auto chunks = pretokenize(segment, cfg_);
    for (const auto& chunk : chunks) {
        const auto chunk_ids = encode_chunk(chunk);
        out_ids.insert(out_ids.end(), chunk_ids.begin(), chunk_ids.end());
    }
}

std::vector<std::uint32_t> ByteLevelBpeTokenizer::encode(std::string_view text,
                                                         bool add_bos,
                                                         bool add_eos) const {
    std::vector<std::uint32_t> out;
    if (add_bos) {
        out.push_back(cfg_.special.bos_id);
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t best_pos = std::string_view::npos;
        std::uint32_t best_id = 0;
        std::size_t best_len = 0;

        for (const auto& [lit, id] : special_literals_) {
            const std::size_t found = text.find(lit, pos);
            if (found != std::string_view::npos &&
                (best_pos == std::string_view::npos || found < best_pos ||
                 (found == best_pos && lit.size() > best_len))) {
                best_pos = found;
                best_id = id;
                best_len = lit.size();
            }
        }

        if (best_pos == std::string_view::npos) {
            encode_segment(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_segment(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }

    if (add_eos) {
        out.push_back(cfg_.special.eos_id);
    }
    return out;
}

std::string ByteLevelBpeTokenizer::decode(const std::vector<std::uint32_t>& token_ids,
                                          bool skip_special_tokens) const {
    std::string out;
    for (const std::uint32_t id : token_ids) {
        if (id >= vocab_bytes_.size()) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "decode: token ID out of vocabulary range: " +
                                           std::to_string(id));
        }
        if (skip_special_tokens && id < kNumSpecialTokens) {
            continue;
        }
        out.append(vocab_bytes_[id]);
    }
    return out;
}

core::Status ByteLevelBpeTokenizer::save(const std::string& output_dir) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    if (ec) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed to create tokenizer output directory: " + ec.message());
    }

    // 1. Write tokenizer_config.json
    {
        std::ofstream cfg_out(fs::path(output_dir) / "tokenizer_config.json", std::ios::binary);
        if (!cfg_out.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed to open tokenizer_config.json for writing");
        }
        cfg_out << "{\n"
                << "  \"format_version\": 1,\n"
                << "  \"target_vocab_size\": " << cfg_.target_vocab_size << ",\n"
                << "  \"actual_vocab_size\": " << vocab_bytes_.size() << ",\n"
                << "  \"min_merge_frequency\": " << cfg_.min_merge_frequency << ",\n"
                << "  \"byte_level_fallback\": " << (cfg_.byte_level_fallback ? "true" : "false") << ",\n"
                << "  \"split_digits\": " << (cfg_.split_digits ? "true" : "false") << ",\n"
                << "  \"merge_indentation_runs\": " << (cfg_.merge_indentation_runs ? "true" : "false") << ",\n"
                << "  \"max_indentation_run\": " << cfg_.max_indentation_run << ",\n"
                << "  \"special_tokens\": {\n"
                << "    \"pad_id\": " << cfg_.special.pad_id << ",\n"
                << "    \"bos_id\": " << cfg_.special.bos_id << ",\n"
                << "    \"eos_id\": " << cfg_.special.eos_id << ",\n"
                << "    \"unk_id\": " << cfg_.special.unk_id << ",\n"
                << "    \"tool_call_start_id\": " << cfg_.special.tool_call_start_id << ",\n"
                << "    \"tool_call_end_id\": " << cfg_.special.tool_call_end_id << ",\n"
                << "    \"tool_result_start_id\": " << cfg_.special.tool_result_start_id << ",\n"
                << "    \"tool_result_end_id\": " << cfg_.special.tool_result_end_id << "\n"
                << "  }\n"
                << "}\n";
        if (!cfg_out.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed writing tokenizer_config.json");
        }
    }

    // 2. Write exact lossless merges.txt
    {
        std::ofstream merges_out(fs::path(output_dir) / "merges.txt", std::ios::binary);
        if (!merges_out.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed to open merges.txt for writing");
        }
        merges_out << "# movin-bpe-merges v1\n";
        for (const auto& m : merges_) {
            merges_out << m.left_id << ' ' << m.right_id << ' ' << m.merged_id << '\n';
        }
        if (!merges_out.good()) {
            return core::Status::error(core::ErrorCode::IoError, "Failed writing merges.txt");
        }
    }

    // 3. Write human-inspectable vocab_preview.json
    {
        std::ofstream vocab_out(fs::path(output_dir) / "vocab_preview.json", std::ios::binary);
        if (!vocab_out.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed to open vocab_preview.json for writing");
        }
        vocab_out << "{\n";
        for (std::size_t i = 0; i < vocab_bytes_.size(); ++i) {
            vocab_out << "  " << json_escape_bytes(vocab_bytes_[i]) << ": " << i
                      << (i + 1 < vocab_bytes_.size() ? "," : "") << '\n';
        }
        vocab_out << "}\n";
    }

    return core::Status::success();
}

core::Status ByteLevelBpeTokenizer::load(const std::string& model_dir) {
    namespace fs = std::filesystem;
    const fs::path cfg_path = fs::path(model_dir) / "tokenizer_config.json";
    const fs::path merges_path = fs::path(model_dir) / "merges.txt";

    if (!fs::exists(cfg_path)) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Missing tokenizer_config.json in " + model_dir);
    }
    if (!fs::exists(merges_path)) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Missing merges.txt in " + model_dir);
    }

    TokenizerConfig loaded_cfg{};
    try {
        const auto root = core::JsonValue::parse_file(cfg_path.string());
        loaded_cfg.target_vocab_size =
            static_cast<std::uint32_t>(root.as_object().at("target_vocab_size").as_uint64());
        loaded_cfg.min_merge_frequency =
            static_cast<std::uint32_t>(root.as_object().at("min_merge_frequency").as_uint64());
        loaded_cfg.byte_level_fallback = root.as_object().at("byte_level_fallback").as_bool();
        loaded_cfg.split_digits = root.as_object().at("split_digits").as_bool();
        loaded_cfg.merge_indentation_runs = root.as_object().at("merge_indentation_runs").as_bool();
        loaded_cfg.max_indentation_run =
            static_cast<std::uint32_t>(root.as_object().at("max_indentation_run").as_uint64());

        const auto& sp_obj = root.as_object().at("special_tokens").as_object();
        loaded_cfg.special.pad_id = static_cast<std::uint32_t>(sp_obj.at("pad_id").as_uint64());
        loaded_cfg.special.bos_id = static_cast<std::uint32_t>(sp_obj.at("bos_id").as_uint64());
        loaded_cfg.special.eos_id = static_cast<std::uint32_t>(sp_obj.at("eos_id").as_uint64());
        loaded_cfg.special.unk_id = static_cast<std::uint32_t>(sp_obj.at("unk_id").as_uint64());
        loaded_cfg.special.tool_call_start_id =
            static_cast<std::uint32_t>(sp_obj.at("tool_call_start_id").as_uint64());
        loaded_cfg.special.tool_call_end_id =
            static_cast<std::uint32_t>(sp_obj.at("tool_call_end_id").as_uint64());
        loaded_cfg.special.tool_result_start_id =
            static_cast<std::uint32_t>(sp_obj.at("tool_result_start_id").as_uint64());
        loaded_cfg.special.tool_result_end_id =
            static_cast<std::uint32_t>(sp_obj.at("tool_result_end_id").as_uint64());
    } catch (const std::exception& ex) {
        return core::Status::error(core::ErrorCode::ConfigParseError,
                                   std::string("Failed parsing tokenizer_config.json: ") + ex.what());
    }

    std::string sp_err;
    if (!validate_special_tokens(loaded_cfg.special, sp_err)) {
        return core::Status::error(core::ErrorCode::ConfigValidationError, sp_err);
    }

    cfg_ = loaded_cfg;
    init_base_vocab();

    std::ifstream merges_in(merges_path, std::ios::binary);
    std::string line;
    while (std::getline(merges_in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::uint32_t left_id = 0;
        std::uint32_t right_id = 0;
        std::uint32_t merged_id = 0;
        if (!(iss >> left_id >> right_id >> merged_id)) {
            return core::Status::error(core::ErrorCode::ConfigParseError,
                                       "Malformed line in merges.txt: " + line);
        }
        if (left_id >= vocab_bytes_.size() || right_id >= vocab_bytes_.size() ||
            merged_id != vocab_bytes_.size()) {
            return core::Status::error(core::ErrorCode::ConfigValidationError,
                                       "Invalid merge ID order in merges.txt");
        }
        vocab_bytes_.push_back(vocab_bytes_[left_id] + vocab_bytes_[right_id]);
        merges_.push_back(BpeMergeRule{left_id, right_id, merged_id});
    }

    rebuild_lookup_tables();
    return core::Status::success();
}

TokenizerMetrics ByteLevelBpeTokenizer::compute_metrics(std::string_view text) const {
    TokenizerMetrics m{};
    m.total_bytes = text.size();
    m.utf8_codepoints = count_utf8_codepoints(text);
    const auto ids = encode(text, false, false);
    m.total_tokens = ids.size();
    if (m.total_tokens > 0) {
        m.bytes_per_token = static_cast<double>(m.total_bytes) / static_cast<double>(m.total_tokens);
        m.codepoints_per_token =
            static_cast<double>(m.utf8_codepoints) / static_cast<double>(m.total_tokens);
    }
    return m;
}

}  // namespace movin::tokenizer
