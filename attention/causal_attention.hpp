#pragma once

#include "attention/kv_cache.hpp"
#include "autograd/variable.hpp"
#include "tensor/cpu_tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace movin::attention {

struct AttentionConfig {
    std::uint32_t num_heads{4};
    std::uint32_t num_kv_heads{4};
    std::uint32_t head_dim{32};
    std::uint32_t kv_tile_size{64};
};

/// Grouped-Query Causal Self-Attention with RoPE, differentiable autograd graph construction,
/// and memory-efficient online tiled softmax + KVCache execution for CPU inference.
class CausalSelfAttention {
public:
    /// Differentiable forward pass over [B, T, hidden_dim] producing [B, T, hidden_dim].
    [[nodiscard]] static autograd::VariablePtr forward_autograd(
        const autograd::VariablePtr& x,
        const autograd::VariablePtr& wq,
        const autograd::VariablePtr& wk,
        const autograd::VariablePtr& wv,
        const autograd::VariablePtr& wo,
        const AttentionConfig& cfg,
        std::size_t start_pos,
        const std::vector<float>& cos_table,
        const std::vector<float>& sin_table);

    /// Inference / memory-efficient forward pass using standard or online tiled softmax GQA.
    [[nodiscard]] static std::shared_ptr<tensor::CpuTensor> forward_inference(
        const tensor::CpuTensor& x,
        const tensor::CpuTensor& wq,
        const tensor::CpuTensor& wk,
        const tensor::CpuTensor& wv,
        const tensor::CpuTensor& wo,
        const AttentionConfig& cfg,
        std::uint32_t layer_idx,
        std::size_t start_pos,
        const std::vector<float>& cos_table,
        const std::vector<float>& sin_table,
        KVCache* kv_cache = nullptr,
        bool use_online_attention = true);

    /// Direct online tiled softmax attention on pre-rotated [B, T_q, H, Dh] queries and
    /// [B, T_kv, H_kv, Dh] keys/values. Exposed for mathematical equivalence verification.
    [[nodiscard]] static std::shared_ptr<tensor::CpuTensor> online_gqa_attention(
        const tensor::CpuTensor& q_rot,
        const tensor::CpuTensor& k_rot,
        const tensor::CpuTensor& v,
        std::uint32_t num_heads,
        std::uint32_t num_kv_heads,
        std::size_t start_pos,
        std::uint32_t kv_tile_size = 64);
};

}  // namespace movin::attention
