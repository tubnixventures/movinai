#pragma once

#include "core/logger.hpp"
#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace movin::core {

struct ModelConfig {
    std::string name{"movin-tiny"};
    std::uint32_t vocab_size{8000};
    std::uint32_t hidden_dim{128};
    std::uint32_t num_layers{4};
    std::uint32_t num_heads{4};
    std::uint32_t num_kv_heads{4};  // Equal to num_heads for MHA; < num_heads for GQA
    std::uint32_t intermediate_dim{384};
    std::uint32_t max_context_length{256};
    bool tie_embeddings{true};
    double rms_norm_eps{1e-5};
    double rope_theta{10000.0};
    double rope_scaling_factor{1.0};
    DType dtype{DType::FP32};

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return num_heads > 0 ? hidden_dim / num_heads : 0;
    }

    [[nodiscard]] std::uint32_t effective_kv_heads() const noexcept {
        return num_kv_heads > 0 ? num_kv_heads : num_heads;
    }

    [[nodiscard]] std::uint32_t kv_dim() const noexcept {
        return effective_kv_heads() * head_dim();
    }
};

struct RuntimeConfig {
    std::uint32_t num_threads{0};  // 0 = auto-detect logical cores
    std::uint64_t max_ram_mb{4096};
    std::string storage_dir{"./artifacts"};
    std::uint64_t seed{42};
    bool deterministic{true};
};

struct TrainingConfig {
    std::uint32_t batch_size{8};
    std::uint32_t micro_batch_size{2};
    std::uint32_t sequence_length{256};
    double learning_rate{3e-4};
    double min_learning_rate{3e-5};
    double weight_decay{0.1};
    double beta1{0.9};
    double beta2{0.95};
    double grad_clip_norm{1.0};
    std::uint64_t warmup_steps{200};
    std::uint64_t max_steps{10000};
    std::uint64_t checkpoint_interval{500};
    std::uint64_t eval_interval{250};
    bool online_attention{false};
    bool activation_checkpointing{false};

    [[nodiscard]] std::uint32_t gradient_accumulation_steps() const noexcept {
        return micro_batch_size > 0 ? batch_size / micro_batch_size : 0;
    }
};

struct InferenceConfig {
    std::uint32_t context_length{256};
    double temperature{0.7};
    std::uint32_t top_k{40};
    double top_p{0.9};
    std::uint32_t max_new_tokens{128};
    bool stream{true};
    bool enable_prefix_kv_cache{true};
    bool enable_prompt_lookup{true};
    std::uint32_t prompt_lookup_max_draft{4};
    bool constrained_json_tools{true};
};

struct AgentConfig {
    std::string project_memory_file{"MOVIN.md"};
    std::string settings_file{".movin/settings.local.json"};
    double compaction_trigger_ratio{0.85};
    bool require_read_before_edit{true};
    bool enable_hooks{true};
};

struct MovinConfig {
    ModelConfig model{};
    RuntimeConfig runtime{};
    TrainingConfig training{};
    InferenceConfig inference{};
    AgentConfig agent{};
    LoggerConfig logging{};
};

/// Exact analytical parameter and memory estimates for a validated MovinConfig.
struct ResourceEstimate {
    std::uint64_t embedding_params{0};
    std::uint64_t attention_params_per_layer{0};
    std::uint64_t ffn_params_per_layer{0};
    std::uint64_t norm_params_total{0};
    std::uint64_t lm_head_params{0};
    std::uint64_t total_parameters{0};

    std::uint64_t weights_bytes{0};
    std::uint64_t gradients_bytes{0};
    std::uint64_t optimizer_state_bytes{0};
    std::uint64_t activation_bytes_estimate{0};
    std::uint64_t kv_cache_bytes_fp32{0};
    std::uint64_t training_ram_bytes_estimate{0};
    std::uint64_t inference_ram_bytes_estimate{0};
    std::uint64_t checkpoint_storage_bytes{0};
    std::uint64_t flops_per_token_forward{0};
};

class ConfigLoader {
public:
    [[nodiscard]] static MovinConfig load_from_file(const std::string& path);
    [[nodiscard]] static MovinConfig load_from_json_string(std::string_view json_text);
};

class ConfigValidator {
public:
    /// Throws MovinException on invalid configuration; returns non-fatal warnings.
    [[nodiscard]] static std::vector<std::string> validate(const MovinConfig& cfg);
};

class ResourceEstimator {
public:
    [[nodiscard]] static ResourceEstimate estimate(const MovinConfig& cfg);
};

}  // namespace movin::core
