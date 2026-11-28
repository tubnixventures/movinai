#include "agent/project_memory.hpp"
#include "inference/grammar_fsm.hpp"
#include "security/permissions.hpp"
#include "tests/test_framework.hpp"
#include "tools/code_search.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace movin;

MOVIN_TEST(JsonGrammarFsmEnforcesValidToolCallAndMasksLogits) {
    inference::JsonGrammarFsm fsm;

    const std::string valid_json = R"({"tool":"read_file","args":{"path":"core/config.hpp","line":12,"ok":true}})";
    for (const char ch : valid_json) {
        MOVIN_EXPECT_TRUE(fsm.advance_byte(static_cast<std::uint8_t>(ch)));
    }
    MOVIN_EXPECT_TRUE(fsm.is_complete());
    MOVIN_EXPECT_TRUE(!fsm.is_error());

    // Multi-byte token masking test
    fsm.reset();
    MOVIN_EXPECT_TRUE(fsm.advance_bytes("{"));
    const std::vector<std::string> vocab = {
        "\"tool\"",   // 0: valid key start
        "123",        // 1: invalid inside object before key
        "}",          // 2: valid empty object close
        "bad_unquoted", // 3: invalid
        "<eos>"       // 4: EOS (not complete yet)
    };
    std::vector<std::uint8_t> mask;
    fsm.compute_allowed_token_mask(vocab, mask, 4);
    MOVIN_EXPECT_EQ(mask[0], static_cast<std::uint8_t>(1));
    MOVIN_EXPECT_EQ(mask[1], static_cast<std::uint8_t>(0));
    MOVIN_EXPECT_EQ(mask[2], static_cast<std::uint8_t>(1));
    MOVIN_EXPECT_EQ(mask[3], static_cast<std::uint8_t>(0));
    MOVIN_EXPECT_EQ(mask[4], static_cast<std::uint8_t>(0));

    std::vector<float> logits = {1.0F, 5.0F, 0.5F, 9.0F, 3.0F};
    inference::JsonGrammarFsm::apply_logit_mask(logits, mask);
    MOVIN_EXPECT_TRUE(std::isfinite(logits[0]));
    MOVIN_EXPECT_TRUE(logits[1] < -1e30F);
    MOVIN_EXPECT_TRUE(std::isfinite(logits[2]));
    MOVIN_EXPECT_TRUE(logits[3] < -1e30F);
    MOVIN_EXPECT_TRUE(logits[4] < -1e30F);
}

MOVIN_TEST(ProjectMemoryAndContextCompactorPreservePinnedRules) {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "movin_test_agent_ws";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / ".movin" / "rules", ec);

    {
        std::ofstream ofs(tmp_dir / "MOVIN.md");
        ofs << "Always compile with C++20 and run CTest.\n";
    }
    {
        std::ofstream ofs(tmp_dir / ".movin" / "rules" / "01_cpp.md");
        ofs << "Use RAII and avoid raw owning new/delete.\n";
    }

    const auto docs = agent::ProjectMemoryLoader::load(tmp_dir.string());
    MOVIN_EXPECT_EQ(docs.size(), 2ULL);
    const std::string block = agent::ProjectMemoryLoader::render_pinned_block(docs);
    MOVIN_EXPECT_TRUE(block.find("MOVIN.md") != std::string::npos);
    MOVIN_EXPECT_TRUE(block.find("Use RAII") != std::string::npos);

    agent::ContextCompactor compactor(120, 0.75);
    compactor.append_turn(agent::TurnRole::System, block, true, "project_memory");
    for (int i = 0; i < 6; ++i) {
        compactor.append_turn(agent::TurnRole::ToolResult,
                              "Compiler diagnostic iteration " + std::to_string(i) +
                                  " with verbose trace output across files.",
                              false,
                              "build_log");
    }

    const auto report = compactor.compact_if_needed();
    MOVIN_EXPECT_TRUE(report.compacted);
    MOVIN_EXPECT_TRUE(report.tokens_after < report.tokens_before);
    MOVIN_EXPECT_EQ(compactor.turns().front().role, agent::TurnRole::System);
    MOVIN_EXPECT_TRUE(compactor.turns().front().pinned);
    MOVIN_EXPECT_TRUE(compactor.turns().front().content.find("Always compile with C++20") !=
                      std::string::npos);

    std::filesystem::remove_all(tmp_dir, ec);
}

MOVIN_TEST(SandboxPermissionsHooksSearchAndSurgicalEditor) {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "movin_test_sec_tools";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "src", ec);
    std::filesystem::create_directories(tmp_dir / "build", ec);

    {
        std::ofstream ofs(tmp_dir / "src" / "example.cpp");
        ofs << "int compute(int x) {\n    return x + 1;\n}\n";
    }
    {
        std::ofstream ofs(tmp_dir / "build" / "ignored.cpp");
        ofs << "int compute(int x) { return x; }\n";
    }

    // 1. Sandbox path escape check
    const security::WorkspaceSandbox sandbox(tmp_dir.string());
    MOVIN_EXPECT_TRUE(sandbox.is_within_workspace("src/example.cpp"));
    MOVIN_EXPECT_TRUE(!sandbox.is_within_workspace("../outside.txt"));
    MOVIN_EXPECT_TRUE(!sandbox.is_within_workspace("/etc/passwd"));

    // 2. Persistent permissions (.movin/settings.local.json)
    security::PermissionEngine perms;
    perms.add_allow_rule("read_file:*");
    perms.add_allow_rule("run_tests:ctest*");
    perms.add_deny_rule("run_command:rm *");
    perms.add_ask_rule("write_patch:*");
    const std::string settings_file = (tmp_dir / ".movin" / "settings.local.json").string();
    MOVIN_EXPECT_TRUE(perms.save_to_file(settings_file).ok());

    security::PermissionEngine reloaded;
    MOVIN_EXPECT_TRUE(reloaded.load_from_file(settings_file).ok());
    MOVIN_EXPECT_EQ(static_cast<int>(reloaded.evaluate("read_file", "src/example.cpp")),
                    static_cast<int>(security::PermissionDecision::Allow));
    MOVIN_EXPECT_EQ(static_cast<int>(reloaded.evaluate("run_command", "rm -rf /")),
                    static_cast<int>(security::PermissionDecision::Deny));
    MOVIN_EXPECT_EQ(static_cast<int>(reloaded.evaluate("write_patch", "src/example.cpp")),
                    static_cast<int>(security::PermissionDecision::RequireApproval));

    // 3. Deterministic hooks
    security::HookManager hooks;
    hooks.register_hook(security::HookEvent::Stop, "require_tests",
                        [](const security::HookContext&) {
                            return security::HookOutcome{false, "Tests have not run yet"};
                        });
    const auto stop_res = hooks.run_hooks(security::HookContext{security::HookEvent::Stop, "", ""});
    MOVIN_EXPECT_TRUE(!stop_res.allow_proceed);

    // 4. CodeSearcher ignores build/ and finds src/example.cpp
    tools::CodeSearcher searcher(sandbox);
    const auto hits = searcher.search_literal("compute");
    MOVIN_EXPECT_EQ(hits.size(), 1ULL);
    MOVIN_EXPECT_EQ(hits[0].relative_path, std::string("src/example.cpp"));
    MOVIN_EXPECT_EQ(hits[0].line_number, 1ULL);

    // 5. SurgicalEditor Read-Before-Edit & uniqueness enforcement
    tools::SurgicalEditor editor(sandbox, true);
    const auto blocked = editor.replace_unique("src/example.cpp", "return x + 1;", "return x + 2;");
    MOVIN_EXPECT_TRUE(!blocked.applied);

    const auto read_res = editor.read_file("src/example.cpp");
    MOVIN_EXPECT_TRUE(editor.has_read("src/example.cpp"));
    MOVIN_EXPECT_TRUE(read_res.content.find("return x + 1;") != std::string::npos);

    const auto applied = editor.replace_unique("src/example.cpp", "return x + 1;", "return x + 2;");
    MOVIN_EXPECT_TRUE(applied.applied);
    const auto after = editor.read_file("src/example.cpp");
    MOVIN_EXPECT_TRUE(after.content.find("return x + 2;") != std::string::npos);

    std::filesystem::remove_all(tmp_dir, ec);
}

int main() {
    return movin::test::run_all_tests();
}
