#include "tools/code_search.hpp"
#include "core/logger.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace movin::tools {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool contains_null_byte(std::string_view sv) noexcept {
    return sv.find('\0') != std::string_view::npos;
}

}  // namespace

CodeSearcher::CodeSearcher(const security::WorkspaceSandbox& sandbox) : sandbox_(sandbox) {}

std::vector<SearchMatch> CodeSearcher::search_literal(std::string_view query,
                                                      std::string_view subdir,
                                                      const SearchOptions& opts) const {
    std::vector<SearchMatch> matches;
    if (query.empty()) return matches;

    const std::filesystem::path start_dir = sandbox_.resolve_checked(subdir);
    std::error_code ec;
    if (!std::filesystem::exists(start_dir, ec)) {
        return matches;
    }

    const std::string needle = opts.case_sensitive ? std::string(query) : to_lower_ascii(query);

    auto should_ignore = [&](const std::filesystem::path& p) {
        const std::string fname = p.filename().string();
        return std::find(opts.ignored_dirs.begin(), opts.ignored_dirs.end(), fname) !=
               opts.ignored_dirs.end();
    };

    std::filesystem::recursive_directory_iterator it(
        start_dir, std::filesystem::directory_options::skip_permission_denied, ec);
    for (const auto end = std::filesystem::recursive_directory_iterator(); it != end && !ec;
         it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_directory(ec)) {
            if (should_ignore(entry.path())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(ec)) continue;
        const std::uintmax_t fsize = entry.file_size(ec);
        if (ec || fsize == 0 || fsize > opts.max_file_bytes) continue;

        std::ifstream ifs(entry.path(), std::ios::binary);
        if (!ifs.is_open()) continue;

        std::string content(static_cast<std::size_t>(fsize), '\0');
        ifs.read(content.data(), static_cast<std::streamsize>(fsize));
        content.resize(static_cast<std::size_t>(ifs.gcount()));
        if (contains_null_byte(content)) continue;  // Skip binary files

        const std::string rel =
            std::filesystem::relative(entry.path(), sandbox_.root(), ec).generic_string();

        std::size_t line_num = 1;
        std::size_t pos = 0;
        while (pos < content.size() && matches.size() < opts.max_matches) {
            const std::size_t nl = content.find('\n', pos);
            const std::size_t line_end = (nl == std::string::npos) ? content.size() : nl;
            std::string_view line_sv(content.data() + pos, line_end - pos);
            if (!line_sv.empty() && line_sv.back() == '\r') {
                line_sv.remove_suffix(1);
            }

            std::size_t col = std::string::npos;
            if (opts.case_sensitive) {
                col = line_sv.find(needle);
            } else {
                col = to_lower_ascii(line_sv).find(needle);
            }
            if (col != std::string::npos) {
                const std::size_t preview_len = std::min<std::size_t>(line_sv.size(), 160);
                matches.push_back(SearchMatch{
                    rel,
                    line_num,
                    col + 1,
                    std::string(line_sv.substr(0, preview_len))});
            }

            if (nl == std::string::npos) break;
            pos = nl + 1;
            ++line_num;
        }
        if (matches.size() >= opts.max_matches) break;
    }

    return matches;
}

SurgicalEditor::SurgicalEditor(const security::WorkspaceSandbox& sandbox,
                               bool require_read_before_edit)
    : sandbox_(sandbox), require_read_before_edit_(require_read_before_edit) {}

std::uint64_t SurgicalEditor::fnv1a_64(std::string_view data) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char ch : data) {
        hash ^= static_cast<std::uint8_t>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

ReadFileResult SurgicalEditor::read_file(std::string_view requested_path, std::size_t max_bytes) {
    const std::filesystem::path abs = sandbox_.resolve_checked(requested_path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(abs, ec)) {
        throw core::MovinException(core::ErrorCode::FileNotFound,
                                   "Target file does not exist: " + std::string(requested_path));
    }

    std::ifstream ifs(abs, std::ios::binary);
    if (!ifs.is_open()) {
        throw core::MovinException(core::ErrorCode::IoError,
                                   "Unable to read file: " + std::string(requested_path));
    }

    std::string content(max_bytes, '\0');
    ifs.read(content.data(), static_cast<std::streamsize>(max_bytes));
    content.resize(static_cast<std::size_t>(ifs.gcount()));

    const std::uint64_t hash = fnv1a_64(content);
    read_hashes_[abs.string()] = hash;

    const std::string rel = std::filesystem::relative(abs, sandbox_.root(), ec).generic_string();
    return ReadFileResult{rel, std::move(content), hash};
}

bool SurgicalEditor::has_read(std::string_view requested_path) const {
    try {
        const std::filesystem::path abs = sandbox_.resolve_checked(requested_path);
        return read_hashes_.find(abs.string()) != read_hashes_.end();
    } catch (...) {
        return false;
    }
}

EditResult SurgicalEditor::replace_unique(std::string_view requested_path,
                                          std::string_view old_text,
                                          std::string_view new_text) {
    EditResult res{};
    if (old_text.empty()) {
        res.message = "old_text must not be empty";
        return res;
    }

    const std::filesystem::path abs = sandbox_.resolve_checked(requested_path);
    std::error_code ec;
    res.relative_path = std::filesystem::relative(abs, sandbox_.root(), ec).generic_string();

    if (require_read_before_edit_ && read_hashes_.find(abs.string()) == read_hashes_.end()) {
        res.message = "Read-Before-Edit guard rejected edit: file must be read first";
        return res;
    }

    std::ifstream ifs(abs, std::ios::binary);
    if (!ifs.is_open()) {
        res.message = "Unable to open target file for reading";
        return res;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string current = oss.str();
    const std::uint64_t current_hash = fnv1a_64(current);

    if (require_read_before_edit_) {
        const std::uint64_t seen_hash = read_hashes_.at(abs.string());
        if (current_hash != seen_hash) {
            res.message = "File changed on disk since last read; re-read before editing";
            return res;
        }
    }

    const std::size_t first_pos = current.find(old_text);
    if (first_pos == std::string::npos) {
        res.message = "old_text not found in file";
        return res;
    }
    if (current.find(old_text, first_pos + old_text.size()) != std::string::npos) {
        res.message = "old_text matches multiple locations; provide a more specific anchor";
        return res;
    }

    std::string updated;
    updated.reserve(current.size() - old_text.size() + new_text.size());
    updated.append(current, 0, first_pos);
    updated.append(new_text);
    updated.append(current, first_pos + old_text.size(), std::string::npos);

    const std::filesystem::path tmp_path = abs.string() + ".movin_tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            res.message = "Unable to create temporary file for atomic edit";
            return res;
        }
        ofs.write(updated.data(), static_cast<std::streamsize>(updated.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::filesystem::remove(tmp_path, ec);
            res.message = "Failed writing temporary file";
            return res;
        }
    }
    std::filesystem::rename(tmp_path, abs, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        res.message = "Atomic rename failed: " + ec.message();
        return res;
    }

    const std::uint64_t new_hash = fnv1a_64(updated);
    read_hashes_[abs.string()] = new_hash;
    res.applied = true;
    res.old_hash = current_hash;
    res.new_hash = new_hash;
    res.message = "Edit applied successfully";

    core::Logger::instance().info("tools", "Surgical edit applied",
                                  {{"file", res.relative_path}});
    return res;
}

}  // namespace movin::tools
