#pragma once

#include "core/types.hpp"
#include "security/permissions.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace movin::tools {

struct SearchMatch {
    std::string relative_path;
    std::size_t line_number{0};
    std::size_t column{0};
    std::string line_preview;
};

struct SearchOptions {
    bool case_sensitive{true};
    std::size_t max_matches{100};
    std::size_t max_file_bytes{2 * 1024 * 1024};
    std::vector<std::string> ignored_dirs{".git", "build", "node_modules", "dist", "artifacts"};
};

/// Fast sandboxed C++ source code searcher skipping binary and ignored directories.
class CodeSearcher {
public:
    explicit CodeSearcher(const security::WorkspaceSandbox& sandbox);

    [[nodiscard]] std::vector<SearchMatch> search_literal(
        std::string_view query,
        std::string_view subdir = ".",
        const SearchOptions& opts = SearchOptions{}) const;

private:
    const security::WorkspaceSandbox& sandbox_;
};

struct ReadFileResult {
    std::string relative_path;
    std::string content;
    std::uint64_t content_hash{0};
};

struct EditResult {
    bool applied{false};
    std::string relative_path;
    std::uint64_t old_hash{0};
    std::uint64_t new_hash{0};
    std::string message;
};

/// Claude-Code-style surgical anchor editor with Read-Before-Edit & staleness verification.
class SurgicalEditor {
public:
    explicit SurgicalEditor(const security::WorkspaceSandbox& sandbox,
                            bool require_read_before_edit = true);

    /// Reads a file inside the sandbox and records its hash for safe subsequent editing.
    [[nodiscard]] ReadFileResult read_file(std::string_view requested_path,
                                           std::size_t max_bytes = 1024 * 1024);

    /// Replaces `old_text` with `new_text` only if file was read, unchanged on disk, and match is unique.
    [[nodiscard]] EditResult replace_unique(std::string_view requested_path,
                                            std::string_view old_text,
                                            std::string_view new_text);

    [[nodiscard]] bool has_read(std::string_view requested_path) const;

    [[nodiscard]] static std::uint64_t fnv1a_64(std::string_view data) noexcept;

private:
    const security::WorkspaceSandbox& sandbox_;
    bool require_read_before_edit_;
    std::unordered_map<std::string, std::uint64_t> read_hashes_;
};

}  // namespace movin::tools
