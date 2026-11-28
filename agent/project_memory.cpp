#include "agent/project_memory.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace movin::agent {

namespace {

std::string read_bounded_file(const std::filesystem::path& path, std::size_t max_bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return {};
    std::string out(max_bytes, '\0');
    ifs.read(out.data(), static_cast<std::streamsize>(max_bytes));
    out.resize(static_cast<std::size_t>(ifs.gcount()));
    return out;
}

}  // namespace

std::vector<ProjectMemoryDocument> ProjectMemoryLoader::load(const std::string& workspace_root,
                                                               std::string_view primary_filename,
                                                               std::size_t max_total_bytes) {
    std::vector<ProjectMemoryDocument> docs;
    std::size_t remaining = max_total_bytes;

    const std::filesystem::path root(workspace_root);
    const std::filesystem::path primary = root / std::string(primary_filename);

    std::error_code ec;
    if (std::filesystem::is_regular_file(primary, ec) && remaining > 0) {
        std::string content = read_bounded_file(primary, remaining);
        if (!content.empty()) {
            remaining -= std::min(remaining, content.size());
            docs.push_back(ProjectMemoryDocument{
                std::string(primary_filename),
                std::move(content)});
        }
    }

    const std::filesystem::path rules_dir = root / ".movin" / "rules";
    if (std::filesystem::is_directory(rules_dir, ec) && remaining > 0) {
        std::vector<std::filesystem::path> rule_files;
        for (const auto& entry : std::filesystem::directory_iterator(rules_dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".md") {
                rule_files.push_back(entry.path());
            }
        }
        std::sort(rule_files.begin(), rule_files.end());
        for (const auto& rf : rule_files) {
            if (remaining == 0) break;
            std::string content = read_bounded_file(rf, remaining);
            if (!content.empty()) {
                remaining -= std::min(remaining, content.size());
                docs.push_back(ProjectMemoryDocument{
                    std::filesystem::relative(rf, root, ec).generic_string(),
                    std::move(content)});
            }
        }
    }

    return docs;
}

std::string ProjectMemoryLoader::render_pinned_block(
    const std::vector<ProjectMemoryDocument>& docs) {
    if (docs.empty()) return {};
    std::ostringstream oss;
    oss << "[PROJECT_MEMORY]\n";
    for (const auto& doc : docs) {
        oss << "--- " << doc.source_path << " ---\n" << doc.content << "\n";
    }
    oss << "[/PROJECT_MEMORY]";
    return oss.str();
}

ContextCompactor::ContextCompactor(std::uint32_t max_context_tokens, double trigger_ratio)
    : max_context_tokens_(max_context_tokens), trigger_ratio_(trigger_ratio) {
    if (max_context_tokens_ == 0 || trigger_ratio_ <= 0.1 || trigger_ratio_ > 1.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid ContextCompactor bounds");
    }
}

std::uint32_t ContextCompactor::estimate_tokens(std::string_view text) noexcept {
    if (text.empty()) return 0;
    // Conservative CPU estimate (~3.5 chars/token + 4 framing tokens)
    return static_cast<std::uint32_t>((text.size() + 2) / 3) + 4U;
}

void ContextCompactor::append_turn(TurnRole role,
                                   std::string content,
                                   bool pinned,
                                   std::string tag) {
    const std::uint32_t est = estimate_tokens(content);
    turns_.push_back(ConversationTurn{role, std::move(content), std::move(tag), pinned, est});
}

std::uint32_t ContextCompactor::total_tokens() const noexcept {
    std::uint32_t sum = 0;
    for (const auto& t : turns_) {
        sum += t.token_estimate;
    }
    return sum;
}

std::uint32_t ContextCompactor::trigger_threshold() const noexcept {
    return static_cast<std::uint32_t>(static_cast<double>(max_context_tokens_) * trigger_ratio_);
}

const std::vector<ConversationTurn>& ContextCompactor::turns() const noexcept {
    return turns_;
}

CompactionReport ContextCompactor::compact_if_needed(bool force) {
    CompactionReport report{};
    report.tokens_before = total_tokens();
    report.tokens_after = report.tokens_before;

    const std::uint32_t threshold = trigger_threshold();
    if (!force && report.tokens_before <= threshold) {
        return report;
    }

    // Preserve all pinned turns and the newest 2 unpinned turns; summarize earlier unpinned turns.
    std::vector<std::size_t> unpinned_indices;
    for (std::size_t i = 0; i < turns_.size(); ++i) {
        if (!turns_[i].pinned && turns_[i].role != TurnRole::CompactedSummary) {
            unpinned_indices.push_back(i);
        }
    }
    if (unpinned_indices.size() <= 2 && !force) {
        return report;
    }

    const std::size_t keep_tail = force ? 0 : (unpinned_indices.size() >= 2 ? 2 : 0);
    const std::size_t compact_count = unpinned_indices.size() - keep_tail;
    if (compact_count == 0) {
        return report;
    }

    std::vector<bool> drop(turns_.size(), false);
    std::ostringstream summary;
    summary << "[COMPACTED_HISTORY] (" << compact_count << " turns)\n";
    std::size_t compacted_chars = 0;
    for (std::size_t k = 0; k < compact_count; ++k) {
        compacted_chars += turns_[unpinned_indices[k]].content.size();
    }
    const std::size_t max_summary_chars = std::max<std::size_t>(48, compacted_chars / 3);

    for (std::size_t k = 0; k < compact_count; ++k) {
        const std::size_t idx = unpinned_indices[k];
        drop[idx] = true;
        if (summary.str().size() >= max_summary_chars) {
            continue;
        }
        const auto& t = turns_[idx];
        summary << "- ";
        if (!t.tag.empty()) {
            summary << '[' << t.tag << "] ";
        }
        const std::size_t preview_len = std::min<std::size_t>(t.content.size(), 36);
        summary << t.content.substr(0, preview_len);
        if (t.content.size() > preview_len) summary << "...";
        summary << '\n';
    }

    std::vector<ConversationTurn> next_turns;
    next_turns.reserve(turns_.size() - compact_count + 1);

    // Keep pinned system/memory turns at the front, insert compacted summary after them.
    bool inserted_summary = false;
    const std::string summary_str = summary.str();
    const ConversationTurn summary_turn{
        TurnRole::CompactedSummary,
        summary_str,
        "compaction",
        false,
        estimate_tokens(summary_str)};

    for (std::size_t i = 0; i < turns_.size(); ++i) {
        if (drop[i]) continue;
        if (turns_[i].role == TurnRole::CompactedSummary) {
            // Fold prior summary reference concisely
            continue;
        }
        if (!inserted_summary && !turns_[i].pinned) {
            next_turns.push_back(summary_turn);
            inserted_summary = true;
        }
        next_turns.push_back(std::move(turns_[i]));
    }
    if (!inserted_summary) {
        next_turns.push_back(summary_turn);
    }

    turns_ = std::move(next_turns);
    report.compacted = true;
    report.dropped_turns = compact_count;
    report.tokens_after = total_tokens();
    return report;
}

}  // namespace movin::agent
