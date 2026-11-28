#include "core/config.hpp"
#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"
#include "inference/inference_engine.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout << "MOVIN AI Interactive Chat CLI ("
              << movin::core::Version::kMajor << '.'
              << movin::core::Version::kMinor << '.'
              << movin::core::Version::kPatch << " - "
              << movin::core::Version::kMilestone << ")\n\n"
              << "Usage:\n"
              << "  " << prog << " --config <path> --weights <path> --tokenizer <dir> [options]\n\n"
              << "Options:\n"
              << "  --config <path>          Path to JSON config (default: configs/movin_tiny.json)\n"
              << "  --weights <path>         Path to weights.bin or checkpoint directory\n"
              << "  --tokenizer <dir>        Path to tokenizer directory\n"
              << "  --prompt <text>          Run single non-interactive generation and exit\n"
              << "  --json                   Enforce RFC-8259 JSON grammar constraint\n"
              << "  --temperature <float>    Sampling temperature (0.0 = deterministic greedy)\n"
              << "  --top-k <n>              Top-k cutoff (0 disables top-k)\n"
              << "  --top-p <float>          Nucleus top-p cutoff\n"
              << "  --max-new-tokens <n>     Maximum new tokens per turn\n"
              << "  --seed <n>               Deterministic PRNG seed\n"
              << "  --no-stream              Buffer output until generation completes\n"
              << "  --no-prompt-lookup       Disable prompt-lookup speculative decoding\n"
              << "  --workspace <dir>        Workspace root for MOVIN.md memory (default: .)\n"
              << "  --help                   Show this help message\n";
}

void print_repl_help() {
    std::cout << "Session commands:\n"
              << "  /help                Show this help\n"
              << "  /reset               Clear conversation history and KV cache\n"
              << "  /stats               Print last generation speed, KV length, and RSS RAM\n"
              << "  /json                Toggle RFC-8259 JSON grammar-constrained decoding\n"
              << "  /temp <value>        Set sampling temperature (e.g. 0.0 or 0.7)\n"
              << "  /max-tokens <n>      Set max new tokens per reply\n"
              << "  /save-prefix <path>  Save active KV cache prefix snapshot\n"
              << "  /exit | /quit        Quit chat cleanly\n";
}

void print_stats(const movin::inference::GenerationStats& stats,
                 const movin::inference::CpuInferenceEngine& engine,
                 std::size_t turns) {
    const auto sys = movin::core::Platform::query_system_info();
    std::cout << "=== Inference & Memory Stats ===\n"
              << "  Session Turns    : " << turns << '\n'
              << "  KV Cache Tokens  : " << engine.kv_cache_length() << " / "
              << engine.effective_context_length() << '\n'
              << "  Last Prompt Toks : " << stats.prompt_tokens << '\n'
              << "  Last Gen Toks    : " << stats.generated_tokens << '\n'
              << "  Spec Accepted    : " << stats.speculative_accepted_tokens << '\n'
              << "  Prefill Latency  : " << stats.prefill_ms << " ms\n"
              << "  Decode Latency   : " << stats.decode_ms << " ms\n"
              << "  Decode Speed     : " << stats.tokens_per_second << " tok/s\n"
              << "  Process RSS      : "
              << movin::core::Platform::format_bytes(sys.process_rss_bytes) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/movin_tiny.json";
    std::string weights_path;
    std::string tokenizer_dir;
    std::string single_prompt;
    std::string workspace_root = ".";
    bool has_single_prompt = false;

    bool override_json = false;
    bool override_temp = false;
    double temp_val = 0.7;
    bool override_top_k = false;
    std::uint32_t top_k_val = 40;
    bool override_top_p = false;
    double top_p_val = 0.9;
    bool override_max_tokens = false;
    std::uint32_t max_tokens_val = 128;
    bool override_seed = false;
    std::uint64_t seed_val = 42;
    bool override_no_stream = false;
    bool override_no_lookup = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](std::string_view name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << name << " requires a value.\n";
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (arg == "--config") {
            config_path = need_val(arg);
        } else if (arg == "--weights") {
            weights_path = need_val(arg);
        } else if (arg == "--tokenizer") {
            tokenizer_dir = need_val(arg);
        } else if (arg == "--prompt") {
            single_prompt = need_val(arg);
            has_single_prompt = true;
        } else if (arg == "--workspace") {
            workspace_root = need_val(arg);
        } else if (arg == "--json") {
            override_json = true;
        } else if (arg == "--temperature") {
            temp_val = std::stod(need_val(arg));
            override_temp = true;
        } else if (arg == "--top-k") {
            top_k_val = static_cast<std::uint32_t>(std::stoul(need_val(arg)));
            override_top_k = true;
        } else if (arg == "--top-p") {
            top_p_val = std::stod(need_val(arg));
            override_top_p = true;
        } else if (arg == "--max-new-tokens") {
            max_tokens_val = static_cast<std::uint32_t>(std::stoul(need_val(arg)));
            override_max_tokens = true;
        } else if (arg == "--seed") {
            seed_val = static_cast<std::uint64_t>(std::stoull(need_val(arg)));
            override_seed = true;
        } else if (arg == "--no-stream") {
            override_no_stream = true;
        } else if (arg == "--no-prompt-lookup") {
            override_no_lookup = true;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << ". Use --help.\n";
            return EXIT_FAILURE;
        }
    }

    try {
        const auto cfg = movin::core::ConfigLoader::load_from_file(config_path);
        movin::core::Logger::instance().configure(cfg.logging);
        const auto warnings = movin::core::ConfigValidator::validate(cfg);
        for (const auto& w : warnings) {
            movin::core::Logger::instance().warn("movin_chat", w);
        }
        const auto est = movin::core::ResourceEstimator::estimate(cfg);

        // Config validation only mode when neither --weights nor --tokenizer was supplied
        if (weights_path.empty() && tokenizer_dir.empty() && !has_single_prompt) {
            movin::core::Logger::instance().info(
                "movin_chat",
                "Inference configuration validated; pass --weights and --tokenizer to start chat.",
                {{"model", cfg.model.name},
                 {"kv_cache_fp32", movin::core::Platform::format_bytes(est.kv_cache_bytes_fp32)},
                 {"est_infer_ram",
                  movin::core::Platform::format_bytes(est.inference_ram_bytes_estimate)}});
            return EXIT_SUCCESS;
        }

        if (weights_path.empty() || tokenizer_dir.empty()) {
            std::cerr << "Error: Both --weights <path> and --tokenizer <dir> are required for generation.\n";
            return EXIT_FAILURE;
        }

        movin::inference::CpuInferenceEngine engine(cfg);
        auto st = engine.load_tokenizer(tokenizer_dir);
        if (!st.ok()) {
            std::cerr << "Error loading tokenizer: " << st.message << '\n';
            return EXIT_FAILURE;
        }
        st = engine.load_weights(weights_path);
        if (!st.ok()) {
            std::cerr << "Error loading weights: " << st.message << '\n';
            return EXIT_FAILURE;
        }

        auto params = movin::inference::CpuInferenceEngine::default_sampling_params(cfg);
        if (override_json) params.enforce_json_grammar = true;
        if (override_temp) params.temperature = temp_val;
        if (override_top_k) params.top_k = top_k_val;
        if (override_top_p) params.top_p = top_p_val;
        if (override_max_tokens) params.max_new_tokens = max_tokens_val;
        if (override_seed) params.seed = seed_val;
        if (override_no_stream) params.stream = false;
        if (override_no_lookup) params.enable_prompt_lookup_speculation = false;

        if (has_single_prompt) {
            movin::inference::GenerationStats stats{};
            auto gen_cb = [](std::string_view piece) -> bool {
                std::cout << piece << std::flush;
                return true;
            };
            st = engine.generate(single_prompt, params, gen_cb, &stats, nullptr);
            std::cout << '\n';
            if (!st.ok()) {
                std::cerr << "Generation error: " << st.message << '\n';
                return EXIT_FAILURE;
            }
            return EXIT_SUCCESS;
        }

        movin::inference::ChatSession session(engine, workspace_root);
        session.set_json_mode(params.enforce_json_grammar);

        std::cout << "MOVIN AI Interactive Chat (" << cfg.model.name
                  << ", params=" << est.total_parameters
                  << ", ctx=" << engine.effective_context_length() << ")\n"
                  << "Project memory docs loaded: " << session.project_memory().size() << '\n'
                  << "Type /help for commands or /exit to quit.\n\n";

        movin::inference::GenerationStats last_stats{};
        std::size_t turn_count = 0;
        std::string line;

        while (true) {
            std::cout << "User> " << std::flush;
            if (!std::getline(std::cin, line)) {
                std::cout << '\n';
                break;
            }
            if (line.empty()) continue;

            if (line[0] == '/') {
                if (line == "/exit" || line == "/quit") {
                    break;
                }
                if (line == "/help") {
                    print_repl_help();
                    continue;
                }
                if (line == "/reset") {
                    session.reset();
                    turn_count = 0;
                    last_stats = {};
                    std::cout << "[Session history and KV cache cleared]\n";
                    continue;
                }
                if (line == "/stats") {
                    print_stats(last_stats, engine, turn_count);
                    continue;
                }
                if (line == "/json") {
                    session.set_json_mode(!session.json_mode());
                    std::cout << "[JSON grammar-constrained decoding: "
                              << (session.json_mode() ? "ON" : "OFF") << "]\n";
                    continue;
                }
                if (line.rfind("/temp ", 0) == 0) {
                    try {
                        params.temperature = std::stod(line.substr(6));
                        std::cout << "[Temperature set to " << params.temperature << "]\n";
                    } catch (const std::exception&) {
                        std::cout << "[Invalid temperature value]\n";
                    }
                    continue;
                }
                if (line.rfind("/max-tokens ", 0) == 0) {
                    try {
                        params.max_new_tokens = static_cast<std::uint32_t>(std::stoul(line.substr(12)));
                        std::cout << "[max_new_tokens set to " << params.max_new_tokens << "]\n";
                    } catch (const std::exception&) {
                        std::cout << "[Invalid max_new_tokens value]\n";
                    }
                    continue;
                }
                if (line.rfind("/save-prefix ", 0) == 0) {
                    const std::string p = line.substr(13);
                    const auto save_st = engine.save_kv_prefix(p, cfg.runtime.seed);
                    if (save_st.ok()) {
                        std::cout << "[Saved KV prefix (" << engine.kv_cache_length()
                                  << " tokens) to " << p << "]\n";
                    } else {
                        std::cout << "[Error saving KV prefix: " << save_st.message << "]\n";
                    }
                    continue;
                }
                std::cout << "[Unknown command '" << line << "'. Type /help]\n";
                continue;
            }

            std::cout << "MOVIN> " << std::flush;
            movin::agent::CompactionReport comp_report{};
            auto stream_cb = [](std::string_view piece) -> bool {
                std::cout << piece << std::flush;
                return true;
            };
            st = session.send_user_message(
                line, params, stream_cb, nullptr, &last_stats, &comp_report);
            std::cout << '\n';
            if (!st.ok()) {
                std::cerr << "[Error: " << st.message << "]\n";
                continue;
            }
            ++turn_count;
            if (comp_report.compacted) {
                std::cout << "[Context compacted: summarized " << comp_report.dropped_turns
                          << " older turn(s); pinned MOVIN.md preserved]\n";
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        movin::core::Logger::instance().error("movin_chat", ex.what());
        return EXIT_FAILURE;
    }
}
