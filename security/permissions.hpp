#pragma once

#include "core/types.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace movin::security {

/// Canonicalized workspace path boundary preventing traversal and symlink escapes.
class WorkspaceSandbox {
public:
    explicit WorkspaceSandbox(const std::string& workspace_root);

    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }

    /// Resolves `requested_path` against workspace root; throws MovinException if outside root.
    [[nodiscard]] std::filesystem::path resolve_checked(std::string_view requested_path) const;

    /// Non-throwing check returning whether `requested_path` stays inside workspace root.
    [[nodiscard]] bool is_within_workspace(std::string_view requested_path) const noexcept;

private:
    std::filesystem::path root_;
};

enum class PermissionDecision : std::uint8_t {
    Allow = 0,
    Deny = 1,
    RequireApproval = 2
};

/// Persistent repository-scoped permission engine (`.movin/settings.local.json`).
class PermissionEngine {
public:
    PermissionEngine() = default;

    core::Status load_from_file(const std::string& settings_path);
    core::Status save_to_file(const std::string& settings_path) const;

    void add_allow_rule(std::string pattern);
    void add_deny_rule(std::string pattern);
    void add_ask_rule(std::string pattern);

    /// Evaluates tool + target string (e.g. "run_command:ctest") against deny > ask > allow.
    [[nodiscard]] PermissionDecision evaluate(std::string_view tool_name,
                                              std::string_view argument_summary = "") const;

    [[nodiscard]] const std::vector<std::string>& allow_rules() const noexcept { return allow_; }
    [[nodiscard]] const std::vector<std::string>& deny_rules() const noexcept { return deny_; }
    [[nodiscard]] const std::vector<std::string>& ask_rules() const noexcept { return ask_; }

private:
    std::vector<std::string> allow_;
    std::vector<std::string> deny_;
    std::vector<std::string> ask_;

    [[nodiscard]] static bool matches_rule(std::string_view rule,
                                           std::string_view tool_name,
                                           std::string_view subject);
};

enum class HookEvent : std::uint8_t {
    PreToolUse = 0,
    PostToolUse = 1,
    Stop = 2
};

struct HookContext {
    HookEvent event{HookEvent::PreToolUse};
    std::string tool_name;
    std::string target_path;
};

struct HookOutcome {
    bool allow_proceed{true};
    std::string reason;
};

using HookCallback = std::function<HookOutcome(const HookContext&)>;

/// Deterministic lifecycle hook registry outside neural control.
class HookManager {
public:
    void register_hook(HookEvent event, std::string name, HookCallback callback);

    [[nodiscard]] HookOutcome run_hooks(const HookContext& ctx) const;
    [[nodiscard]] std::size_t hook_count(HookEvent event) const noexcept;

private:
    struct RegisteredHook {
        HookEvent event;
        std::string name;
        HookCallback callback;
    };
    std::vector<RegisteredHook> hooks_;
};

}  // namespace movin::security
