#pragma once

#include "autograd/variable.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace movin::autograd::ops {

/// Unbroadcasts `grad` back to `target_shape` by summing over broadcasted dimensions.
[[nodiscard]] std::shared_ptr<tensor::CpuTensor> reduce_grad_to_shape(
    const tensor::CpuTensor& grad, const tensor::Shape& target_shape);

[[nodiscard]] VariablePtr add(const VariablePtr& a, const VariablePtr& b);
[[nodiscard]] VariablePtr sub(const VariablePtr& a, const VariablePtr& b);
[[nodiscard]] VariablePtr mul(const VariablePtr& a, const VariablePtr& b);
[[nodiscard]] VariablePtr div(const VariablePtr& a, const VariablePtr& b);
[[nodiscard]] VariablePtr scale(const VariablePtr& a, float alpha);

[[nodiscard]] VariablePtr sum(const VariablePtr& x, std::ptrdiff_t axis, bool keepdim = false);
[[nodiscard]] VariablePtr mean(const VariablePtr& x, std::ptrdiff_t axis, bool keepdim = false);
[[nodiscard]] VariablePtr sum_all(const VariablePtr& x);
[[nodiscard]] VariablePtr mean_all(const VariablePtr& x);

[[nodiscard]] VariablePtr reshape(const VariablePtr& x, const tensor::Shape& new_shape);
[[nodiscard]] VariablePtr transpose(const VariablePtr& x, std::size_t dim0, std::size_t dim1);

/// Differentiable 2D and batched N-D matmul with batch broadcasting.
[[nodiscard]] VariablePtr matmul(const VariablePtr& a, const VariablePtr& b);

/// Differentiable linear layer: y = x * W^T (+ bias).
[[nodiscard]] VariablePtr linear(const VariablePtr& x,
                                 const VariablePtr& weight,
                                 const VariablePtr& bias = nullptr);

[[nodiscard]] VariablePtr silu(const VariablePtr& x);
[[nodiscard]] VariablePtr rmsnorm(const VariablePtr& x,
                                  const VariablePtr& gamma,
                                  float eps = 1e-5F);
[[nodiscard]] VariablePtr softmax(const VariablePtr& x, std::ptrdiff_t axis = -1);

/// Differentiable scalar mean cross-entropy loss over logits [..., V] and UINT32 targets [...].
[[nodiscard]] VariablePtr cross_entropy(const VariablePtr& logits,
                                        const std::shared_ptr<tensor::CpuTensor>& targets,
                                        std::uint32_t ignore_index = UINT32_MAX);

/// Differentiable embedding lookup: table [V, D], token_ids UINT32 [...] -> [..., D].
[[nodiscard]] VariablePtr embedding_lookup(
    const VariablePtr& table, const std::shared_ptr<tensor::CpuTensor>& token_ids);

/// Differentiable Rotary Positional Embedding on [B, T, H, head_dim].
[[nodiscard]] VariablePtr apply_rope(const VariablePtr& x,
                                     std::size_t start_pos,
                                     std::vector<float> cos_table,
                                     std::vector<float> sin_table);

}  // namespace movin::autograd::ops
