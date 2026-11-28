#pragma once

#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace movin::tensor {

/// Row-major tensor shape descriptor with verified element and byte calculations.
struct Shape {
    std::vector<std::size_t> dims;

    Shape() = default;
    explicit Shape(std::vector<std::size_t> d) : dims(std::move(d)) {}
    Shape(std::initializer_list<std::size_t> d) : dims(d) {}

    [[nodiscard]] std::size_t rank() const noexcept { return dims.size(); }

    [[nodiscard]] std::size_t numel() const {
        if (dims.empty()) return 1;  // Scalar
        std::size_t total = 1;
        for (const std::size_t dim : dims) {
            if (dim == 0) return 0;
            if (total > SIZE_MAX / dim) {
                throw core::MovinException(core::ErrorCode::InvalidArgument,
                                           "Tensor element count overflows size_t");
            }
            total *= dim;
        }
        return total;
    }

    [[nodiscard]] std::vector<std::size_t> contiguous_strides() const {
        std::vector<std::size_t> strides(dims.size(), 1);
        for (std::size_t i = dims.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * dims[i - 1];
        }
        return strides;
    }

    [[nodiscard]] std::string to_string() const {
        std::ostringstream oss;
        oss << '[';
        for (std::size_t i = 0; i < dims.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << dims[i];
        }
        oss << ']';
        return oss.str();
    }

    bool operator==(const Shape& other) const noexcept { return dims == other.dims; }
    bool operator!=(const Shape& other) const noexcept { return dims != other.dims; }
};

inline std::ostream& operator<<(std::ostream& os, const Shape& s) {
    return os << s.to_string();
}

struct TensorMetadata {
    Shape shape{};
    std::vector<std::size_t> strides{};
    core::DType dtype{core::DType::FP32};
    core::DeviceType device{core::DeviceType::CPU};
    bool requires_grad{false};

    [[nodiscard]] std::size_t byte_size() const {
        const std::size_t bits = core::dtype_bit_width(dtype);
        const std::size_t n = shape.numel();
        return (n * bits + 7) / 8;
    }
};

/// Public Tensor interface to be implemented in Milestone 2 (scalar CPU) and Milestone 12 (SIMD).
class ITensor {
public:
    virtual ~ITensor() = default;

    [[nodiscard]] virtual const TensorMetadata& metadata() const noexcept = 0;
    [[nodiscard]] virtual const Shape& shape() const noexcept = 0;
    [[nodiscard]] virtual core::DType dtype() const noexcept = 0;
    [[nodiscard]] virtual std::size_t numel() const = 0;
    [[nodiscard]] virtual bool is_contiguous() const noexcept = 0;

    [[nodiscard]] virtual void* raw_data() noexcept = 0;
    [[nodiscard]] virtual const void* raw_data() const noexcept = 0;
};

/// Execution kernel interface separating scalar reference kernels from SIMD specializations.
class ITensorBackend {
public:
    virtual ~ITensorBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual std::shared_ptr<ITensor> allocate(const Shape& shape,
                                                            core::DType dtype) = 0;
    virtual void add(const ITensor& a, const ITensor& b, ITensor& out) = 0;
    virtual void mul(const ITensor& a, const ITensor& b, ITensor& out) = 0;
    virtual void matmul(const ITensor& a, const ITensor& b, ITensor& out) = 0;
};

}  // namespace movin::tensor
