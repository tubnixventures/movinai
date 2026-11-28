#include "tensor/cpu_tensor.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cstring>
#include <random>

namespace movin::tensor {

CpuTensor::CpuTensor(const Shape& shape, core::DType dtype, bool zero_init) {
    if (dtype != core::DType::FP32 && dtype != core::DType::INT32 && dtype != core::DType::UINT32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CpuTensor Milestone 2 supports FP32, INT32, and UINT32");
    }
    meta_.shape = shape;
    meta_.strides = shape.contiguous_strides();
    meta_.dtype = dtype;
    meta_.device = core::DeviceType::CPU;
    meta_.requires_grad = false;

    const std::size_t bytes = meta_.byte_size();
    buffer_ = std::make_shared<memory::AlignedBuffer>(bytes, memory::kCacheLineBytes, zero_init);
}

CpuTensor::CpuTensor(TensorMetadata meta,
                     std::shared_ptr<memory::AlignedBuffer> buffer,
                     std::size_t byte_offset)
    : meta_(std::move(meta)), buffer_(std::move(buffer)), byte_offset_(byte_offset) {
    if (!buffer_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CpuTensor view requires valid AlignedBuffer");
    }
}

bool CpuTensor::is_contiguous() const noexcept {
    if (meta_.shape.rank() == 0) return true;
    const auto expected = meta_.shape.contiguous_strides();
    for (std::size_t i = 0; i < meta_.shape.rank(); ++i) {
        if (meta_.shape.dims[i] > 1 && meta_.strides[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

void* CpuTensor::raw_data() noexcept {
    if (!buffer_ || buffer_->empty()) return nullptr;
    return static_cast<std::uint8_t*>(buffer_->data()) + byte_offset_;
}

const void* CpuTensor::raw_data() const noexcept {
    if (!buffer_ || buffer_->empty()) return nullptr;
    return static_cast<const std::uint8_t*>(buffer_->data()) + byte_offset_;
}

std::size_t CpuTensor::dim(std::size_t axis) const {
    if (axis >= meta_.shape.rank()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "Tensor axis out of range");
    }
    return meta_.shape.dims[axis];
}

std::span<float> CpuTensor::span_f32() {
    if (meta_.dtype != core::DType::FP32 || !is_contiguous()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "span_f32 requires contiguous FP32 tensor");
    }
    return {static_cast<float*>(raw_data()), numel()};
}

std::span<const float> CpuTensor::span_f32() const {
    if (meta_.dtype != core::DType::FP32 || !is_contiguous()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "span_f32 requires contiguous FP32 tensor");
    }
    return {static_cast<const float*>(raw_data()), numel()};
}

std::span<std::uint32_t> CpuTensor::span_u32() {
    if (meta_.dtype != core::DType::UINT32 || !is_contiguous()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "span_u32 requires contiguous UINT32 tensor");
    }
    return {static_cast<std::uint32_t*>(raw_data()), numel()};
}

std::span<const std::uint32_t> CpuTensor::span_u32() const {
    if (meta_.dtype != core::DType::UINT32 || !is_contiguous()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "span_u32 requires contiguous UINT32 tensor");
    }
    return {static_cast<const std::uint32_t*>(raw_data()), numel()};
}

std::size_t CpuTensor::linear_offset(std::span<const std::size_t> indices) const {
    if (indices.size() != meta_.shape.rank()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Index rank mismatch");
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= meta_.shape.dims[i]) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "Tensor index out of bounds");
        }
        offset += indices[i] * meta_.strides[i];
    }
    return offset;
}

float CpuTensor::at_f32(std::span<const std::size_t> indices) const {
    if (meta_.dtype != core::DType::FP32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "at_f32 requires FP32");
    }
    const auto* base = static_cast<const float*>(raw_data());
    return base[linear_offset(indices)];
}

void CpuTensor::set_f32(std::span<const std::size_t> indices, float value) {
    if (meta_.dtype != core::DType::FP32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "set_f32 requires FP32");
    }
    auto* base = static_cast<float*>(raw_data());
    base[linear_offset(indices)] = value;
}

std::shared_ptr<CpuTensor> CpuTensor::contiguous() const {
    if (is_contiguous() && byte_offset_ == 0 && meta_.shape.numel() * (core::dtype_bit_width(meta_.dtype) / 8) == buffer_->size_bytes()) {
        auto copy = std::make_shared<CpuTensor>(meta_.shape, meta_.dtype, false);
        if (meta_.byte_size() > 0) {
            std::memcpy(copy->raw_data(), raw_data(), meta_.byte_size());
        }
        return copy;
    }

    auto out = std::make_shared<CpuTensor>(meta_.shape, meta_.dtype, false);
    const std::size_t n = numel();
    if (n == 0) return out;

    const std::size_t elem_bytes = core::dtype_bit_width(meta_.dtype) / 8;
    const auto* src_bytes = static_cast<const std::uint8_t*>(raw_data());
    auto* dst_bytes = static_cast<std::uint8_t*>(out->raw_data());

    const std::size_t r = rank();
    if (r == 0) {
        std::memcpy(dst_bytes, src_bytes, elem_bytes);
        return out;
    }

    std::vector<std::size_t> coords(r, 0);
    for (std::size_t linear = 0; linear < n; ++linear) {
        std::size_t src_elem = 0;
        for (std::size_t d = 0; d < r; ++d) {
            src_elem += coords[d] * meta_.strides[d];
        }
        std::memcpy(dst_bytes + linear * elem_bytes, src_bytes + src_elem * elem_bytes, elem_bytes);

        for (std::size_t d = r; d > 0; --d) {
            const std::size_t ax = d - 1;
            if (++coords[ax] < meta_.shape.dims[ax]) {
                break;
            }
            coords[ax] = 0;
        }
    }
    return out;
}

std::shared_ptr<CpuTensor> CpuTensor::reshape(const Shape& new_shape) const {
    if (new_shape.numel() != numel()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "reshape element count mismatch");
    }
    if (!is_contiguous()) {
        return contiguous()->reshape(new_shape);
    }
    TensorMetadata next = meta_;
    next.shape = new_shape;
    next.strides = new_shape.contiguous_strides();
    return std::make_shared<CpuTensor>(std::move(next), buffer_, byte_offset_);
}

std::shared_ptr<CpuTensor> CpuTensor::transpose(std::size_t dim0, std::size_t dim1) const {
    const std::size_t r = rank();
    if (dim0 >= r || dim1 >= r) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "transpose dimension out of range");
    }
    TensorMetadata next = meta_;
    std::swap(next.shape.dims[dim0], next.shape.dims[dim1]);
    std::swap(next.strides[dim0], next.strides[dim1]);
    return std::make_shared<CpuTensor>(std::move(next), buffer_, byte_offset_);
}

std::shared_ptr<CpuTensor> CpuTensor::slice(std::size_t dim,
                                            std::size_t start,
                                            std::size_t end) const {
    if (dim >= rank() || start >= end || end > meta_.shape.dims[dim]) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid slice bounds");
    }
    TensorMetadata next = meta_;
    next.shape.dims[dim] = end - start;
    const std::size_t elem_bytes = core::dtype_bit_width(meta_.dtype) / 8;
    const std::size_t next_offset = byte_offset_ + start * meta_.strides[dim] * elem_bytes;
    return std::make_shared<CpuTensor>(std::move(next), buffer_, next_offset);
}

std::shared_ptr<CpuTensor> CpuTensor::zeros(const Shape& shape, core::DType dtype) {
    return std::make_shared<CpuTensor>(shape, dtype, true);
}

std::shared_ptr<CpuTensor> CpuTensor::ones(const Shape& shape, core::DType dtype) {
    if (dtype == core::DType::FP32) {
        return full(shape, 1.0F);
    }
    auto t = std::make_shared<CpuTensor>(shape, dtype, false);
    if (dtype == core::DType::UINT32) {
        auto sp = t->span_u32();
        std::fill(sp.begin(), sp.end(), 1U);
        return t;
    }
    if (dtype == core::DType::INT32) {
        auto* ptr = static_cast<std::int32_t*>(t->raw_data());
        std::fill(ptr, ptr + t->numel(), 1);
        return t;
    }
    throw core::MovinException(core::ErrorCode::InvalidArgument,
                               "CpuTensor::ones unsupported dtype");
}

std::shared_ptr<CpuTensor> CpuTensor::full(const Shape& shape, float value) {
    auto t = std::make_shared<CpuTensor>(shape, core::DType::FP32, false);
    auto sp = t->span_f32();
    std::fill(sp.begin(), sp.end(), value);
    return t;
}

std::shared_ptr<CpuTensor> CpuTensor::from_vector(const Shape& shape,
                                                  const std::vector<float>& data) {
    if (shape.numel() != data.size()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "from_vector: shape element count does not match data size");
    }
    auto t = std::make_shared<CpuTensor>(shape, core::DType::FP32, false);
    if (!data.empty()) {
        std::memcpy(t->raw_data(), data.data(), data.size() * sizeof(float));
    }
    return t;
}

std::shared_ptr<CpuTensor> CpuTensor::from_u32_vector(const Shape& shape,
                                                      const std::vector<std::uint32_t>& data) {
    if (shape.numel() != data.size()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "from_u32_vector: shape element count does not match data size");
    }
    auto t = std::make_shared<CpuTensor>(shape, core::DType::UINT32, false);
    if (!data.empty()) {
        std::memcpy(t->raw_data(), data.data(), data.size() * sizeof(std::uint32_t));
    }
    return t;
}

std::shared_ptr<CpuTensor> CpuTensor::randn(const Shape& shape,
                                            std::uint64_t seed,
                                            float mean,
                                            float stddev) {
    auto t = std::make_shared<CpuTensor>(shape, core::DType::FP32, false);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(mean, stddev);
    for (float& v : t->span_f32()) {
        v = dist(rng);
    }
    return t;
}

}  // namespace movin::tensor
