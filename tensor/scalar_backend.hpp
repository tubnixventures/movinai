#pragma once

#include "tensor/cpu_tensor.hpp"
#include "tensor/tensor_interface.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace movin::tensor {

/// Scalar reference CPU tensor backend implementing ITensorBackend plus broadcasting & NN ops.
class ScalarCpuBackend final : public ITensorBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu_scalar_ref"; }

    [[nodiscard]] std::shared_ptr<ITensor> allocate(const Shape& shape,
                                                    core::DType dtype) override;

    void add(const ITensor& a, const ITensor& b, ITensor& out) override;
    void mul(const ITensor& a, const ITensor& b, ITensor& out) override;
    void matmul(const ITensor& a, const ITensor& b, ITensor& out) override;

    /// High-level functional tensor operations (returning newly allocated CpuTensor).
    [[nodiscard]] static Shape broadcast_shape(const Shape& a, const Shape& b);

    [[nodiscard]] static std::shared_ptr<CpuTensor> add(const CpuTensor& a, const CpuTensor& b);
    [[nodiscard]] static std::shared_ptr<CpuTensor> sub(const CpuTensor& a, const CpuTensor& b);
    [[nodiscard]] static std::shared_ptr<CpuTensor> mul(const CpuTensor& a, const CpuTensor& b);
    [[nodiscard]] static std::shared_ptr<CpuTensor> div(const CpuTensor& a, const CpuTensor& b);
    [[nodiscard]] static std::shared_ptr<CpuTensor> scale(const CpuTensor& a, float alpha);

    /// Supports 2D [M, K] x [K, N] and batched N-D [..., M, K] x [..., K, N] with broadcasting.
    [[nodiscard]] static std::shared_ptr<CpuTensor> matmul(const CpuTensor& a, const CpuTensor& b);

    /// Linear layer: y = x * W^T (+ bias), where x=[..., in], W=[out, in].
    [[nodiscard]] static std::shared_ptr<CpuTensor> linear(
        const CpuTensor& x, const CpuTensor& weight, const CpuTensor* bias = nullptr);

    /// Reductions over `axis` (supports negative indexing, e.g. -1 for last dim).
    [[nodiscard]] static std::shared_ptr<CpuTensor> sum(const CpuTensor& x,
                                                        std::ptrdiff_t axis,
                                                        bool keepdim = false);
    [[nodiscard]] static std::shared_ptr<CpuTensor> mean(const CpuTensor& x,
                                                         std::ptrdiff_t axis,
                                                         bool keepdim = false);
    [[nodiscard]] static std::shared_ptr<CpuTensor> max(const CpuTensor& x,
                                                        std::ptrdiff_t axis,
                                                        bool keepdim = false);

    /// Neural ops.
    [[nodiscard]] static std::shared_ptr<CpuTensor> silu(const CpuTensor& x);
    [[nodiscard]] static std::shared_ptr<CpuTensor> rmsnorm(const CpuTensor& x,
                                                            const CpuTensor& weight,
                                                            float eps = 1e-5F);
    [[nodiscard]] static std::shared_ptr<CpuTensor> softmax(const CpuTensor& x,
                                                            std::ptrdiff_t axis = -1);

    /// Mean cross-entropy loss over logits [..., V] and UINT32 targets [...].
    [[nodiscard]] static float cross_entropy(const CpuTensor& logits,
                                             const CpuTensor& targets,
                                             std::uint32_t ignore_index = UINT32_MAX);

    /// Embedding lookup: table [V, D], token_ids UINT32 [...] -> [..., D].
    [[nodiscard]] static std::shared_ptr<CpuTensor> embedding_lookup(
        const CpuTensor& table, const CpuTensor& token_ids);

    /// Applies RoPE in-place to tensor of shape [B, T, H, head_dim] starting at `start_pos`.
    static void apply_rope_inplace(CpuTensor& x,
                                   std::size_t start_pos,
                                   std::span<const float> cos_table,
                                   std::span<const float> sin_table);
};

}  // namespace movin::tensor
