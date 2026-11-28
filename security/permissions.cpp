#include "security/permissions.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"

#include <fstream>
#include <sstream>

namespace movin::security {

namespace {

bool is_path_prefix(const std::filesystem::path& base, const std::filesystem::path& child) {
    auto b_it = base.begin();
    auto c_it = child.begin();
    for (; b_it != base.end(); ++b_it, ++c_it) {
        if (c_it == child.end() || *b_it != *c_it) {
            return false;
        }
    }
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        if (ch == '"' || ch == '\\') out.push_back('\\');
        out.push_back(ch);
    }
    return out;
}

}  // namespace

WorkspaceSandbox::WorkspaceSandbox(const std::string& workspace_root) {
    std::error_code ec;
    root_ = std::filesystem::weakly_canonical(std::filesystem::path(workspace_root), ec);
    if (ec || root_.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid workspace root: " + workspace_root);
    }
}

std::filesystem::path WorkspaceSandbox::resolve_checked(std::string_view requested_path) const {
    if (requested_path.empty() || requested_path.find('\0') != std::string_view::npos) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Empty or null-byte path rejected by sandbox");
    }

    const std::filesystem::path rel_or_abs(requested_path);
    const std::filesystem::path combined =
        rel_or_abs.is_absolute() ? rel_or_abs : (root_ / rel_or_abs);

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(combined, ec);
    if (ec || !is_path_prefix(root_, canonical)) {
        core::Logger::instance().warn("security", "Sandbox blocked path outside workspace",
                                      {{"requested", std::string(requested_path)}});
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Path escapes workspace sandbox: " + std::string(requested_path));
    }
    return canonical;
}

bool WorkspaceSandbox::is_within_workspace(std::string_view requested_path) const noexcept {
    try {
        (void)resolve_checked(requested_path);
        return true;
    } catch (...) {
        return false;
    }
}

core::Status PermissionEngine::load_from_file(const std::string& settings_path) {
    try {
        const core::JsonValue root = core::JsonValue::parse_file(settings_path);
        if (!root.is_object()) {
            return core::Status::error(core::ErrorCode::ConfigValidationError,
                                       "Permission settings root must be a JSON object");
        }
        allow_.clear();
        deny_.clear();
        ask_.clear();

        auto read_list = [&](std::string_view key, std::vector<std::string>& dest) {
            if (const core::JsonValue* arr = root.find(key)) {
                for (const auto& item : arr->as_array(key)) {
                    dest.push_back(item.as_string(key));
                }
            }
        };
        read_list("allow", allow_);
        read_list("deny", deny_);
        read_list("ask", ask_);
        return core::Status::success();
    } catch (const core::MovinException& ex) {
        return core::Status::error(ex.code(), ex.what());
    }
}

core::Status PermissionEngine::save_to_file(const std::string& settings_path) const {
    const std::filesystem::path p(settings_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(settings_path, std::ios::trunc);
    if (!ofs.is_open()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Unable to write settings file: " + settings_path);
    }

    auto write_arr = [&](std::string_view key, const std::vector<std::string>& items, bool comma) {
        ofs << "  \"" << key << "\": [";
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i > 0) ofs << ", ";
            ofs << '"' << json_escape(items[i]) << '"';
        }
        ofs << ']';
        if (comma) ofs << ',';
        ofs << '\n';
    };

    ofs << "{\n";
    write_arr("allow", allow_, true);
    write_arr("deny", deny_, true);
    write_arr("ask", ask_, false);
    ofs << "}\n";
    return core::Status::success();
}

void PermissionEngine::add_allow_rule(std::string pattern) {
    allow_.push_back(std::move(pattern));
}

void PermissionEngine::add_deny_rule(std::string pattern) {
    deny_.push_back(std::move(pattern));
}

void PermissionEngine::add_ask_rule(std::string pattern) {
    ask_.push_back(std::move(pattern));
}

bool PermissionEngine::matches_rule(std::string_view rule,
                                    std::string_view tool_name,
                                    std::string_view subject) {
    const std::string full =
        subject.empty() ? std::string(tool_name)
                        : (std::string(tool_name) + ":" + std::string(subject));

    if (rule == "*" || rule == tool_name || rule == full) {
        return true;
    }
    if (!rule.empty() && rule.back() == '*') {
        const std::string_view prefix = rule.substr(0, rule.size() - 1);
        return full.rfind(prefix, 0) == 0 || tool_name.rfind(prefix, 0) == 0;
    }
    return false;
}

PermissionDecision PermissionEngine::evaluate(std::string_view tool_name,
                                              std::string_view argument_summary) const {
    // Precedence: explicit deny > explicit ask > explicit allow > default RequireApproval
    for (const auto& rule : deny_) {
        if (matches_rule(rule, tool_name, argument_summary)) {
            core::Logger::instance().info("security", "Permission denied by rule",
                                          {{"tool", std::string(tool_name)}, {"rule", rule}});
            return PermissionDecision::Deny;
        }
    }
    for (const auto& rule : ask_) {
        if (matches_rule(rule, tool_name, argument_summary)) {
            return PermissionDecision::RequireApproval;
        }
    }
    for (const auto& rule : allow_) {
        if (matches_rule(rule, tool_name, argument_summary)) {
            return PermissionDecision::Allow;
        }
    }
    return PermissionDecision::RequireApproval;
}

void HookManager::register_hook(HookEvent event, std::string name, HookCallback callback) {
    hooks_.push_back(RegisteredHook{event, std::move(name), std::move(callback)});
}

HookOutcome HookManager::run_hooks(const HookContext& ctx) const {
    for (const auto& h : hooks_) {
        if (h.event != ctx.event) continue;
        const HookOutcome outcome = h.callback(ctx);
        if (!outcome.allow_proceed) {
            core::Logger::instance().warn("hooks", "Hook blocked execution",
                                          {{"hook", h.name}, {"reason", outcome.reason}});
            return outcome;
        }
    }
    return HookOutcome{true, {}};
}

std::size_t HookManager::hook_count(HookEvent event) const noexcept {
    std::size_t count = 0;
    for (const auto& h : hooks_) {
        if (h.event == event) ++count;
    }
    return count;
}

}  // namespace movin::security
