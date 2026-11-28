#include "agent/project_memory.hpp"
#include "core/config.hpp"
#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"
#include "inference/grammar_fsm.hpp"
#include "security/permissions.hpp"
#include "tools/code_search.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout << "MOVIN AI CLI (" << movin::core::Version::kMajor << '.'
              << movin::core::Version::kMinor << '.' << movin::core::Version::kPatch << " - "
              << movin::core::Version::kMilestone << ")\n\n"
              << "Usage:\n"
              << "  " << prog << " [--config <path>] [--check-config] [--system-info] [--status] [--help]\n\n"
              << "Options:\n"
              << "  --config <path>   Path to JSON configuration file (default: configs/movin_tiny.json)\n"
              << "  --check-config    Load, validate, and print analytical resource estimates\n"
              << "  --system-info     Display detected OS, CPU architecture, cores, and RAM\n"
              << "  --status          Display implementation status\n"
              << "  --help            Show this help message\n";
}

void print_system_info(const movin::core::SystemInfo& sys) {
    std::cout << "=== Host Platform ===\n"
              << "  OS              : " << sys.os_name << '\n'
              << "  Architecture    : " << sys.arch_name << '\n'
              << "  Logical Cores   : " << sys.logical_cores << '\n'
              << "  Total RAM       : " << movin::core::Platform::format_bytes(sys.total_ram_bytes) << '\n'
              << "  Available RAM   : " << movin::core::Platform::format_bytes(sys.available_ram_bytes) << '\n'
              << "  Process RSS     : " << movin::core::Platform::format_bytes(sys.process_rss_bytes) << '\n'
              << "  AVX2 Detected   : " << (sys.has_avx2 ? "yes" : "no") << '\n'
              << "  NEON Detected   : " << (sys.has_neon ? "yes" : "no") << '\n';
}

void print_config_report(const movin::core::MovinConfig& cfg,
                         const movin::core::ResourceEstimate& est) {
    std::cout << "=== Model Configuration (" << cfg.model.name << ") ===\n"
              << "  Vocab Size      : " << cfg.model.vocab_size << '\n'
              << "  Hidden Dim      : " << cfg.model.hidden_dim << '\n'
              << "  Layers          : " << cfg.model.num_layers << '\n'
              << "  Q / KV Heads    : " << cfg.model.num_heads << " / "
              << cfg.model.effective_kv_heads() << " (head_dim=" << cfg.model.head_dim() << ")\n"
              << "  FFN Dim (SwiGLU): " << cfg.model.intermediate_dim << '\n'
              << "  Context Limit   : " << cfg.model.max_context_length
              << " (rope_scale=" << cfg.model.rope_scaling_factor << ")\n"
              << "  Tied Embeddings : " << (cfg.model.tie_embeddings ? "true" : "false") << '\n'
              << "  DType           : " << movin::core::dtype_name(cfg.model.dtype) << '\n'
              << "  CPU Decoding    : prefix_kv=" << (cfg.inference.enable_prefix_kv_cache ? "on" : "off")
              << ", prompt_lookup=" << (cfg.inference.enable_prompt_lookup ? "on" : "off")
              << ", json_fsm=" << (cfg.inference.constrained_json_tools ? "on" : "off") << '\n'
              << "\n=== Parameter & Memory Estimates ===\n"
              << "  Total Params    : " << est.total_parameters << '\n'
              << "    Embeddings    : " << est.embedding_params << '\n'
              << "    Attn / Layer  : " << est.attention_params_per_layer << '\n'
              << "    FFN / Layer   : " << est.ffn_params_per_layer << '\n'
              << "    RMSNorm Total : " << est.norm_params_total << '\n'
              << "  FP32 Weights    : " << movin::core::Platform::format_bytes(est.weights_bytes) << '\n'
              << "  FP32 Gradients  : " << movin::core::Platform::format_bytes(est.gradients_bytes) << '\n'
              << "  AdamW Moments   : " << movin::core::Platform::format_bytes(est.optimizer_state_bytes) << '\n'
              << "  Train Act (est) : " << movin::core::Platform::format_bytes(est.activation_bytes_estimate) << '\n'
              << "  Train RAM (est) : " << movin::core::Platform::format_bytes(est.training_ram_bytes_estimate) << '\n'
              << "  Infer KV Cache  : " << movin::core::Platform::format_bytes(est.kv_cache_bytes_fp32) << '\n'
              << "  Infer RAM (est) : " << movin::core::Platform::format_bytes(est.inference_ram_bytes_estimate) << '\n'
              << "  Checkpoint Size : " << movin::core::Platform::format_bytes(est.checkpoint_storage_bytes) << '\n'
              << "  Fwd FLOPs/token : " << est.flops_per_token_forward << '\n';
}

void print_milestone_status() {
    std::cout << "=== MOVIN AI Implementation Status ===\n"
              << "  Implemented (Milestones 1-9 + CPU Agentic Harness):\n"
              << "    - Repository layout & CMake C++20 build system\n"
              << "    - Portable OS/CPU/RAM platform abstraction (core/platform)\n"
              << "    - Thread-safe structured logger, strict JSON, GQA/1B+ config & estimator (core/*)\n"
              << "    - 64-byte aligned allocator & atomic RAM budget tracker (memory/aligned_allocator)\n"
              << "    - Scalar reference math: GEMM, RMSNorm, SiLU, softmax, cross-entropy, RoPE (math/scalar_math)\n"
              << "    - CpuTensor views/slicing/broadcasting & ScalarCpuBackend (tensor/cpu_tensor, tensor/scalar_backend)\n"
              << "    - Node-based scalar & tensor reverse-mode autograd + finite-diff checks (autograd/*)\n"
              << "    - Code-aware lossless Byte-level BPE tokenizer & save/load (tokenizer/*)\n"
              << "    - Causal GQA, online tiled softmax attention & prefix KVCache (attention/*)\n"
              << "    - Decoder-only TransformerModel & TransformerBlock (neural/*)\n"
              << "    - Decoupled AdamW, global L2 grad clipping & CosineWarmupScheduler (optimizer/*)\n"
              << "    - Atomic .mvt shards, CorpusBuilder, DatasetPacker & PackedBatchLoader (datasets/*)\n"
              << "    - Atomic CRC32 CheckpointManager, Trainer & baseline runner (storage/*, training/*)\n"
              << "    - Held-out domain perplexity & KV-cached greedy evaluation suite (evaluation/*)\n"
              << "    - CPU inference engine, Sampler, UTF-8 streaming, prompt-lookup, ChatSession & movin_chat CLI (inference/*)\n"
              << "    - Deterministic JSON FSM constrained-decoding & logit masker (inference/grammar_fsm)\n"
              << "    - Project memory (MOVIN.md) & pinned-invariant context compactor (agent/project_memory)\n"
              << "    - Workspace sandbox, .movin/settings.local.json permissions & hooks (security/permissions)\n"
              << "    - Sandboxed literal CodeSearcher & Read-Before-Edit SurgicalEditor (tools/code_search)\n"
              << "    - CTest unit-test suite\n"
              << "  Not Yet Implemented (Planned Milestones 10-15):\n"
              << "    - Full-scale pretraining/SFT, quantization, SIMD, mmap, retrieval & UI (Milestones 10-15)\n"
              << "  Note: MOVIN-TINY baseline chat works end-to-end; conversational/code fluency requires Milestones 10-11 scaling.\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/movin_tiny.json";
    bool show_sys = false;
    bool check_cfg = false;
    bool show_status = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (arg == "--config") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --config requires a file path argument.\n";
                return EXIT_FAILURE;
            }
            config_path = argv[++i];
        } else if (arg == "--system-info") {
            show_sys = true;
        } else if (arg == "--check-config") {
            check_cfg = true;
        } else if (arg == "--status") {
            show_status = true;
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'. Use --help.\n";
            return EXIT_FAILURE;
        }
    }

    if (!show_sys && !check_cfg && !show_status) {
        show_sys = true;
        check_cfg = true;
        show_status = true;
    }

    try {
        auto& log = movin::core::Logger::instance();
        const movin::core::MovinConfig cfg = movin::core::ConfigLoader::load_from_file(config_path);
        log.configure(cfg.logging);

        const auto warnings = movin::core::ConfigValidator::validate(cfg);
        for (const auto& w : warnings) {
            log.warn("config", w);
        }

        const auto sys = movin::core::Platform::query_system_info();
        const auto est = movin::core::ResourceEstimator::estimate(cfg);

        log.info("movin_cli", "Configuration verified successfully",
                 {{"model", cfg.model.name},
                  {"total_params", std::to_string(est.total_parameters)},
                  {"os", sys.os_name},
                  {"arch", sys.arch_name}});

        if (show_sys) {
            print_system_info(sys);
            std::cout << '\n';
        }
        if (check_cfg) {
            print_config_report(cfg, est);
            std::cout << '\n';
        }
        if (show_status) {
            print_milestone_status();
        }
        return EXIT_SUCCESS;
    } catch (const movin::core::MovinException& ex) {
        movin::core::Logger::instance().error("movin_cli", ex.what());
        return EXIT_FAILURE;
    } catch (const std::exception& ex) {
        movin::core::Logger::instance().fatal("movin_cli", ex.what());
        return EXIT_FAILURE;
    }
}
