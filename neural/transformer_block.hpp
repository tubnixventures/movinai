#pragma once

#include "attention/causal_attention.hpp"
#include "attention/kv_cache.hpp"
#include "autograd/variable.hpp"
#include "core/config.hpp"
#include "tensor/cpu_tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace movin::neural {

/// Pre-norm Decoder Transformer Block:
///   h = x + CausalGQA(RMSNorm(x))
///   y = h + SwiGLU(RMSNorm(h))
class TransformerBlock {
public:
    TransformerBlock(const core::ModelConfig& cfg, std::uint32_t layer_idx, std::uint64_t seed);

    [[nodiscard]] autograd::VariablePtr forward_autograd(
        const autograd::VariablePtr& x,
        std::size_t start_pos,
        const std::vector<float>& cos_table,
        const std::vector<float>& sin_table) const;

    [[nodiscard]] std::shared_ptr<tensor::CpuTensor> forward_inference(
        const tensor::CpuTensor& x,
        std::size_t start_pos,
        const std::vector<float>& cos_table,
        const std::vector<float>& sin_table,
        attention::KVCache* kv_cache,
        bool use_online_attention) const;

    [[nodiscard]] std::vector<autograd::VariablePtr> parameters() const;
    [[nodiscard]] std::uint64_t parameter_count() const noexcept;

private:
    std::uint32_t layer_idx_{0};
    double rms_norm_eps_{1e-5};
    attention::AttentionConfig attn_cfg_{};

    autograd::VariablePtr attn_norm_gamma_{};
    autograd::VariablePtr wq_{};
    autograd::VariablePtr wk_{};
    autograd::VariablePtr wv_{};
    autograd::VariablePtr wo_{};

    autograd::VariablePtr ffn_norm_gamma_{};
    autograd::VariablePtr w_gate_{};
    autograd::VariablePtr w_up_{};
    autograd::VariablePtr w_down_{};
};

}  // namespace movin::neural
