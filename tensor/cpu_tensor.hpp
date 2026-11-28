#pragma once

#include "memory/aligned_allocator.hpp"
#include "tensor/tensor_interface.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace movin::tensor {

/// Concrete CPU-resident multi-dimensional tensor backed by 64-byte aligned RAII storage.
/// Supports zero-copy views (`reshape`, `transpose`, `slice`) via shared buffer ownership.
class CpuTensor final : public ITensor {
public:
    CpuTensor(const Shape& shape, core::DType dtype = core::DType::FP32, bool zero_init = true);
    CpuTensor(TensorMetadata meta,
              std::shared_ptr<memory::AlignedBuffer> buffer,
              std::size_t byte_offset = 0);

    [[nodiscard]] const TensorMetadata& metadata() const noexcept override { return meta_; }
    [[nodiscard]] const Shape& shape() const noexcept override { return meta_.shape; }
    [[nodiscard]] core::DType dtype() const noexcept override { return meta_.dtype; }
    [[nodiscard]] std::size_t numel() const override { return meta_.shape.numel(); }
    [[nodiscard]] bool is_contiguous() const noexcept override;

    [[nodiscard]] void* raw_data() noexcept override;
    [[nodiscard]] const void* raw_data() const noexcept override;

    [[nodiscard]] std::size_t rank() const noexcept { return meta_.shape.rank(); }
    [[nodiscard]] std::size_t dim(std::size_t axis) const;
    [[nodiscard]] const std::vector<std::size_t>& strides() const noexcept { return meta_.strides; }

    /// Typed contiguous span accessors (throw if non-contiguous or dtype mismatch).
    [[nodiscard]] std::span<float> span_f32();
    [[nodiscard]] std::span<const float> span_f32() const;
    [[nodiscard]] std::span<std::uint32_t> span_u32();
    [[nodiscard]] std::span<const std::uint32_t> span_u32() const;

    /// Stride-aware element indexing for any view/layout.
    [[nodiscard]] std::size_t linear_offset(std::span<const std::size_t> indices) const;
    [[nodiscard]] float at_f32(std::span<const std::size_t> indices) const;
    void set_f32(std::span<const std::size_t> indices, float value);

    /// View & layout operations.
    [[nodiscard]] std::shared_ptr<CpuTensor> contiguous() const;
    [[nodiscard]] std::shared_ptr<CpuTensor> reshape(const Shape& new_shape) const;
    [[nodiscard]] std::shared_ptr<CpuTensor> transpose(std::size_t dim0, std::size_t dim1) const;
    [[nodiscard]] std::shared_ptr<CpuTensor> slice(std::size_t dim,
                                                   std::size_t start,
                                                   std::size_t end) const;

    /// Deterministic factory constructors.
    [[nodiscard]] static std::shared_ptr<CpuTensor> zeros(
        const Shape& shape, core::DType dtype = core::DType::FP32);
    [[nodiscard]] static std::shared_ptr<CpuTensor> ones(
        const Shape& shape, core::DType dtype = core::DType::FP32);
    [[nodiscard]] static std::shared_ptr<CpuTensor> full(
        const Shape& shape, float value);
    [[nodiscard]] static std::shared_ptr<CpuTensor> from_vector(
        const Shape& shape, const std::vector<float>& data);
    [[nodiscard]] static std::shared_ptr<CpuTensor> from_u32_vector(
        const Shape& shape, const std::vector<std::uint32_t>& data);
    [[nodiscard]] static std::shared_ptr<CpuTensor> randn(
        const Shape& shape, std::uint64_t seed, float mean = 0.0F, float stddev = 1.0F);

private:
    TensorMetadata meta_{};
    std::shared_ptr<memory::AlignedBuffer> buffer_{};
    std::size_t byte_offset_{0};
};

}  // namespace movin::tensor
