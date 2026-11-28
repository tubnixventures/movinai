#pragma once

#include "attention/kv_cache.hpp"
#include "autograd/variable.hpp"
#include "core/config.hpp"
#include "neural/model_interface.hpp"
#include "neural/transformer_block.hpp"
#include "tensor/cpu_tensor.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace movin::neural {

/// Autoregressive Decoder-Only Transformer implementing ILanguageModel (Milestone 5).
/// Supports RoPE, RMSNorm, SwiGLU, Grouped-Query Attention (GQA), tied embeddings,
/// memory-efficient online tiled attention, prefix KV caching, and full autograd.
class TransformerModel final : public ILanguageModel {
public:
    explicit TransformerModel(core::ModelConfig cfg,
                              std::uint64_t seed = 42,
                              bool use_online_attention = true);

    [[nodiscard]] const core::ModelConfig& config() const noexcept override { return cfg_; }
    [[nodiscard]] std::uint64_t parameter_count() const noexcept override;

    [[nodiscard]] ModelForwardOutput forward(
        const std::vector<std::uint32_t>& input_tokens,
        std::uint32_t batch_size,
        std::uint32_t seq_len,
        IKVCache* kv_cache = nullptr) override;

    /// Differentiable forward pass returning [B, T, vocab_size] logits VariablePtr.
    [[nodiscard]] autograd::VariablePtr forward_autograd(
        const std::shared_ptr<tensor::CpuTensor>& token_ids) const;

    [[nodiscard]] autograd::VariablePtr forward_autograd(
        const std::vector<std::uint32_t>& input_tokens,
        std::uint32_t batch_size,
        std::uint32_t seq_len) const;

    [[nodiscard]] std::vector<std::shared_ptr<tensor::ITensor>> parameters() override;
    [[nodiscard]] std::vector<autograd::VariablePtr> autograd_parameters() const;

    [[nodiscard]] std::unique_ptr<attention::KVCache> create_kv_cache() const;

    void set_online_attention(bool enabled) noexcept { use_online_attention_ = enabled; }
    [[nodiscard]] bool online_attention() const noexcept { return use_online_attention_; }

private:
    core::ModelConfig cfg_{};
    bool use_online_attention_{true};

    autograd::VariablePtr tok_embeddings_{};
    std::vector<TransformerBlock> layers_{};
    autograd::VariablePtr final_norm_gamma_{};
    autograd::VariablePtr lm_head_{};  // Aliases tok_embeddings_ when cfg_.tie_embeddings == true

    std::vector<float> cos_table_{};
    std::vector<float> sin_table_{};
};

}  // namespace movin::neural
