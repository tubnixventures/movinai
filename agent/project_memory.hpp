#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace movin::agent {

struct ProjectMemoryDocument {
    std::string source_path;
    std::string content;
};

/// Loads hierarchical repository memory (`MOVIN.md` and `.movin/rules/*.md`).
class ProjectMemoryLoader {
public:
    static constexpr std::size_t kDefaultMaxBytes = 32768;

    [[nodiscard]] static std::vector<ProjectMemoryDocument> load(
        const std::string& workspace_root,
        std::string_view primary_filename = "MOVIN.md",
        std::size_t max_total_bytes = kDefaultMaxBytes);

    [[nodiscard]] static std::string render_pinned_block(
        const std::vector<ProjectMemoryDocument>& docs);
};

enum class TurnRole : std::uint8_t {
    System = 0,
    User = 1,
    Assistant = 2,
    ToolResult = 3,
    CompactedSummary = 4
};

struct ConversationTurn {
    TurnRole role{TurnRole::User};
    std::string content;
    std::string tag;           // Optional tool name or file path
    bool pinned{false};        // Pinned turns survive context compaction verbatim
    std::uint32_t token_estimate{0};
};

struct CompactionReport {
    bool compacted{false};
    std::size_t dropped_turns{0};
    std::uint32_t tokens_before{0};
    std::uint32_t tokens_after{0};
};

/// Bounded-context conversation manager with deterministic pinned-invariant compaction.
class ContextCompactor {
public:
    ContextCompactor(std::uint32_t max_context_tokens, double trigger_ratio = 0.85);

    void append_turn(TurnRole role,
                     std::string content,
                     bool pinned = false,
                     std::string tag = {});

    [[nodiscard]] std::uint32_t total_tokens() const noexcept;
    [[nodiscard]] std::uint32_t trigger_threshold() const noexcept;
    [[nodiscard]] const std::vector<ConversationTurn>& turns() const noexcept;

    /// Compacts oldest unpinned turns into a dense summary when over threshold (or forced).
    CompactionReport compact_if_needed(bool force = false);

    [[nodiscard]] static std::uint32_t estimate_tokens(std::string_view text) noexcept;

private:
    std::uint32_t max_context_tokens_;
    double trigger_ratio_;
    std::vector<ConversationTurn> turns_;
};

}  // namespace movin::agent
