#include "tensor/scalar_backend.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace movin::tensor {

namespace {

const CpuTensor& as_cpu(const ITensor& t) {
    const auto* ptr = dynamic_cast<const CpuTensor*>(&t);
    if (!ptr) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "ScalarCpuBackend requires CpuTensor instances");
    }
    return *ptr;
}

CpuTensor& as_cpu_mut(ITensor& t) {
    auto* ptr = dynamic_cast<CpuTensor*>(&t);
    if (!ptr) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "ScalarCpuBackend requires CpuTensor instances");
    }
    return *ptr;
}

std::size_t normalize_axis(std::ptrdiff_t axis, std::size_t rank) {
    if (rank == 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Cannot specify axis on 0D scalar tensor");
    }
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(rank);
    const std::ptrdiff_t norm = (axis < 0) ? (axis + r) : axis;
    if (norm < 0 || norm >= r) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Axis out of range for tensor rank");
    }
    return static_cast<std::size_t>(norm);
}

std::vector<std::size_t> aligned_broadcast_strides(const CpuTensor& t, std::size_t out_rank) {
    const std::size_t in_rank = t.rank();
    std::vector<std::size_t> b_strides(out_rank, 0);
    const std::size_t pad = out_rank - in_rank;
    for (std::size_t i = 0; i < in_rank; ++i) {
        if (t.shape().dims[i] == 1) {
            b_strides[pad + i] = 0;
        } else {
            b_strides[pad + i] = t.strides()[i];
        }
    }
    return b_strides;
}

template <typename Fn>
std::shared_ptr<CpuTensor> binary_broadcast_op(const CpuTensor& a,
                                               const CpuTensor& b,
                                               Fn&& fn) {
    if (a.dtype() != core::DType::FP32 || b.dtype() != core::DType::FP32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Binary tensor ops currently support FP32");
    }
    const Shape out_shape = ScalarCpuBackend::broadcast_shape(a.shape(), b.shape());
    auto out = CpuTensor::zeros(out_shape, core::DType::FP32);
    const std::size_t n = out->numel();
    if (n == 0) return out;

    // Fast path: identical shapes and both contiguous
    if (a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous()) {
        const auto sa = a.span_f32();
        const auto sb = b.span_f32();
        auto so = out->span_f32();
        for (std::size_t i = 0; i < n; ++i) {
            so[i] = fn(sa[i], sb[i]);
        }
        return out;
    }

    const std::size_t out_rank = out_shape.rank();
    const auto a_strides = aligned_broadcast_strides(a, out_rank);
    const auto b_strides = aligned_broadcast_strides(b, out_rank);
    const auto* a_ptr = static_cast<const float*>(a.raw_data());
    const auto* b_ptr = static_cast<const float*>(b.raw_data());
    auto out_span = out->span_f32();

    if (out_rank == 0) {
        out_span[0] = fn(a_ptr[0], b_ptr[0]);
        return out;
    }

    std::vector<std::size_t> coords(out_rank, 0);
    for (std::size_t linear = 0; linear < n; ++linear) {
        std::size_t a_off = 0;
        std::size_t b_off = 0;
        for (std::size_t d = 0; d < out_rank; ++d) {
            a_off += coords[d] * a_strides[d];
            b_off += coords[d] * b_strides[d];
        }
        out_span[linear] = fn(a_ptr[a_off], b_ptr[b_off]);

        for (std::size_t d = out_rank; d > 0; --d) {
            const std::size_t ax = d - 1;
            if (++coords[ax] < out_shape.dims[ax]) break;
            coords[ax] = 0;
        }
    }
    return out;
}

}  // namespace

std::shared_ptr<ITensor> ScalarCpuBackend::allocate(const Shape& shape, core::DType dtype) {
    return std::make_shared<CpuTensor>(shape, dtype, true);
}

void ScalarCpuBackend::add(const ITensor& a, const ITensor& b, ITensor& out) {
    auto res = add(as_cpu(a), as_cpu(b));
    auto& dst = as_cpu_mut(out);
    if (res->shape() != dst.shape()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "add output shape mismatch");
    }
    std::memcpy(dst.raw_data(), res->raw_data(), res->metadata().byte_size());
}

void ScalarCpuBackend::mul(const ITensor& a, const ITensor& b, ITensor& out) {
    auto res = mul(as_cpu(a), as_cpu(b));
    auto& dst = as_cpu_mut(out);
    if (res->shape() != dst.shape()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "mul output shape mismatch");
    }
    std::memcpy(dst.raw_data(), res->raw_data(), res->metadata().byte_size());
}

void ScalarCpuBackend::matmul(const ITensor& a, const ITensor& b, ITensor& out) {
    auto res = matmul(as_cpu(a), as_cpu(b));
    auto& dst = as_cpu_mut(out);
    if (res->shape() != dst.shape()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul output shape mismatch");
    }
    std::memcpy(dst.raw_data(), res->raw_data(), res->metadata().byte_size());
}

Shape ScalarCpuBackend::broadcast_shape(const Shape& a, const Shape& b) {
    const std::size_t out_rank = std::max(a.rank(), b.rank());
    std::vector<std::size_t> dims(out_rank, 1);
    for (std::size_t i = 0; i < out_rank; ++i) {
        const std::size_t da = (i < a.rank()) ? a.dims[a.rank() - 1 - i] : 1;
        const std::size_t db = (i < b.rank()) ? b.dims[b.rank() - 1 - i] : 1;
        if (da != db && da != 1 && db != 1) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "Incompatible shapes for broadcasting: " + a.to_string() +
                                           " vs " + b.to_string());
        }
        dims[out_rank - 1 - i] = (da == 1) ? db : da;
    }
    return Shape(std::move(dims));
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::add(const CpuTensor& a, const CpuTensor& b) {
    return binary_broadcast_op(a, b, [](float x, float y) { return x + y; });
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::sub(const CpuTensor& a, const CpuTensor& b) {
    return binary_broadcast_op(a, b, [](float x, float y) { return x - y; });
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::mul(const CpuTensor& a, const CpuTensor& b) {
    return binary_broadcast_op(a, b, [](float x, float y) { return x * y; });
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::div(const CpuTensor& a, const CpuTensor& b) {
    return binary_broadcast_op(a, b, [](float x, float y) { return x / y; });
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::scale(const CpuTensor& a, float alpha) {
    auto ac = a.is_contiguous() ? nullptr : a.contiguous();
    const CpuTensor& src = ac ? *ac : a;
    auto out = CpuTensor::zeros(src.shape(), core::DType::FP32);
    math::vec_scale(src.span_f32(), alpha, out->span_f32());
    return out;
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::matmul(const CpuTensor& a, const CpuTensor& b) {
    if (a.dtype() != core::DType::FP32 || b.dtype() != core::DType::FP32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul requires FP32 tensors");
    }
    if (a.rank() < 2 || b.rank() < 2) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul requires tensors of rank >= 2");
    }

    const std::size_t M = a.dim(a.rank() - 2);
    const std::size_t Ka = a.dim(a.rank() - 1);
    const std::size_t Kb = b.dim(b.rank() - 2);
    const std::size_t N = b.dim(b.rank() - 1);
    if (Ka != Kb) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul inner dimensions mismatch");
    }

    auto ac_hold = a.is_contiguous() ? nullptr : a.contiguous();
    auto bc_hold = b.is_contiguous() ? nullptr : b.contiguous();
    const CpuTensor& ac = ac_hold ? *ac_hold : a;
    const CpuTensor& bc = bc_hold ? *bc_hold : b;

    if (ac.rank() == 2 && bc.rank() == 2) {
        auto out = CpuTensor::zeros(Shape({M, N}), core::DType::FP32);
        math::matmul_nn(ac.span_f32(), bc.span_f32(), out->span_f32(), M, N, Ka);
        return out;
    }

    const Shape a_batch(
        std::vector<std::size_t>(ac.shape().dims.begin(), ac.shape().dims.end() - 2));
    const Shape b_batch(
        std::vector<std::size_t>(bc.shape().dims.begin(), bc.shape().dims.end() - 2));
    const Shape out_batch = broadcast_shape(a_batch, b_batch);

    std::vector<std::size_t> out_dims = out_batch.dims;
    out_dims.push_back(M);
    out_dims.push_back(N);
    auto out = CpuTensor::zeros(Shape(std::move(out_dims)), core::DType::FP32);

    const std::size_t batch_rank = out_batch.rank();
    const std::size_t num_batches = out_batch.numel();
    const std::size_t a_mat_stride = M * Ka;
    const std::size_t b_mat_stride = Ka * N;
    const std::size_t o_mat_stride = M * N;

    std::vector<std::size_t> a_bstrides(batch_rank, 0);
    std::vector<std::size_t> b_bstrides(batch_rank, 0);
    const auto a_batch_cstrides = a_batch.contiguous_strides();
    const auto b_batch_cstrides = b_batch.contiguous_strides();
    for (std::size_t i = 0; i < a_batch.rank(); ++i) {
        const std::size_t pad = batch_rank - a_batch.rank();
        a_bstrides[pad + i] = (a_batch.dims[i] == 1) ? 0 : a_batch_cstrides[i];
    }
    for (std::size_t i = 0; i < b_batch.rank(); ++i) {
        const std::size_t pad = batch_rank - b_batch.rank();
        b_bstrides[pad + i] = (b_batch.dims[i] == 1) ? 0 : b_batch_cstrides[i];
    }

    const auto a_span = ac.span_f32();
    const auto b_span = bc.span_f32();
    auto o_span = out->span_f32();

    std::vector<std::size_t> coords(batch_rank, 0);
    for (std::size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
        std::size_t a_b = 0;
        std::size_t b_b = 0;
        for (std::size_t d = 0; d < batch_rank; ++d) {
            a_b += coords[d] * a_bstrides[d];
            b_b += coords[d] * b_bstrides[d];
        }
        math::matmul_nn(a_span.subspan(a_b * a_mat_stride, a_mat_stride),
                        b_span.subspan(b_b * b_mat_stride, b_mat_stride),
                        o_span.subspan(batch_idx * o_mat_stride, o_mat_stride),
                        M, N, Ka);

        for (std::size_t d = batch_rank; d > 0; --d) {
            const std::size_t ax = d - 1;
            if (++coords[ax] < out_batch.dims[ax]) break;
            coords[ax] = 0;
        }
    }
    return out;
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::linear(const CpuTensor& x,
                                                    const CpuTensor& weight,
                                                    const CpuTensor* bias) {
    if (weight.rank() != 2 || x.rank() < 1) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "linear requires weight [out, in] and x [..., in]");
    }
    const std::size_t in_dim = x.dim(x.rank() - 1);
    const std::size_t out_dim = weight.dim(0);
    if (weight.dim(1) != in_dim) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "linear feature dimension mismatch");
    }

    auto xc_hold = x.is_contiguous() ? nullptr : x.contiguous();
    auto wc_hold = weight.is_contiguous() ? nullptr : weight.contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : x;
    const CpuTensor& wc = wc_hold ? *wc_hold : weight;

    const std::size_t rows = xc.numel() / in_dim;
    std::vector<std::size_t> out_dims = xc.shape().dims;
    out_dims.back() = out_dim;
    auto out = CpuTensor::zeros(Shape(std::move(out_dims)), core::DType::FP32);

    math::matmul_nt(xc.span_f32(), wc.span_f32(), out->span_f32(), rows, out_dim, in_dim);

    if (bias) {
        if (bias->rank() != 1 || bias->dim(0) != out_dim) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "linear bias must have shape [out_features]");
        }
        auto bc_hold = bias->is_contiguous() ? nullptr : bias->contiguous();
        const CpuTensor& bc = bc_hold ? *bc_hold : *bias;
        const auto b_span = bc.span_f32();
        auto o_span = out->span_f32();
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < out_dim; ++c) {
                o_span[r * out_dim + c] += b_span[c];
            }
        }
    }
    return out;
}

namespace {

enum class ReduceKind { Sum, Mean, Max };

std::shared_ptr<CpuTensor> reduce_axis(const CpuTensor& x,
                                       std::ptrdiff_t axis_raw,
                                       bool keepdim,
                                       ReduceKind kind) {
    if (x.dtype() != core::DType::FP32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Reductions require FP32 tensor");
    }
    const std::size_t axis = normalize_axis(axis_raw, x.rank());
    auto xc_hold = x.is_contiguous() ? nullptr : x.contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : x;

    std::vector<std::size_t> out_dims;
    for (std::size_t i = 0; i < xc.rank(); ++i) {
        if (i == axis) {
            if (keepdim) out_dims.push_back(1);
        } else {
            out_dims.push_back(xc.dim(i));
        }
    }
    auto out = CpuTensor::zeros(Shape(std::move(out_dims)), core::DType::FP32);

    std::size_t outer = 1;
    for (std::size_t i = 0; i < axis; ++i) outer *= xc.dim(i);
    const std::size_t axis_len = xc.dim(axis);
    std::size_t inner = 1;
    for (std::size_t i = axis + 1; i < xc.rank(); ++i) inner *= xc.dim(i);

    const auto x_span = xc.span_f32();
    auto o_span = out->span_f32();

    for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t in = 0; in < inner; ++in) {
            if (kind == ReduceKind::Max) {
                float best = -std::numeric_limits<float>::infinity();
                for (std::size_t k = 0; k < axis_len; ++k) {
                    const float v = x_span[(o * axis_len + k) * inner + in];
                    if (v > best) best = v;
                }
                o_span[o * inner + in] = best;
            } else {
                double acc = 0.0;
                for (std::size_t k = 0; k < axis_len; ++k) {
                    acc += static_cast<double>(x_span[(o * axis_len + k) * inner + in]);
                }
                if (kind == ReduceKind::Mean) {
                    acc /= static_cast<double>(axis_len);
                }
                o_span[o * inner + in] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

}  // namespace

std::shared_ptr<CpuTensor> ScalarCpuBackend::sum(const CpuTensor& x,
                                                 std::ptrdiff_t axis,
                                                 bool keepdim) {
    return reduce_axis(x, axis, keepdim, ReduceKind::Sum);
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::mean(const CpuTensor& x,
                                                  std::ptrdiff_t axis,
                                                  bool keepdim) {
    return reduce_axis(x, axis, keepdim, ReduceKind::Mean);
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::max(const CpuTensor& x,
                                                 std::ptrdiff_t axis,
                                                 bool keepdim) {
    return reduce_axis(x, axis, keepdim, ReduceKind::Max);
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::silu(const CpuTensor& x) {
    auto xc_hold = x.is_contiguous() ? nullptr : x.contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : x;
    auto out = CpuTensor::zeros(xc.shape(), core::DType::FP32);
    math::silu_forward(xc.span_f32(), out->span_f32());
    return out;
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::rmsnorm(const CpuTensor& x,
                                                     const CpuTensor& weight,
                                                     float eps) {
    if (x.rank() < 1 || weight.rank() != 1 || x.dim(x.rank() - 1) != weight.dim(0)) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "rmsnorm requires x [..., D] and weight [D]");
    }
    auto xc_hold = x.is_contiguous() ? nullptr : x.contiguous();
    auto wc_hold = weight.is_contiguous() ? nullptr : weight.contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : x;
    const CpuTensor& wc = wc_hold ? *wc_hold : weight;

    const std::size_t D = xc.dim(xc.rank() - 1);
    const std::size_t rows = xc.numel() / D;
    auto out = CpuTensor::zeros(xc.shape(), core::DType::FP32);

    const auto x_span = xc.span_f32();
    const auto w_span = wc.span_f32();
    auto o_span = out->span_f32();
    for (std::size_t r = 0; r < rows; ++r) {
        math::rmsnorm_forward(x_span.subspan(r * D, D), w_span, o_span.subspan(r * D, D), eps);
    }
    return out;
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::softmax(const CpuTensor& x, std::ptrdiff_t axis_raw) {
    const std::size_t axis = normalize_axis(axis_raw, x.rank());
    auto xc_hold = x.is_contiguous() ? nullptr : x.contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : x;
    auto out = CpuTensor::zeros(xc.shape(), core::DType::FP32);

    if (axis == xc.rank() - 1) {
        const std::size_t D = xc.dim(axis);
        const std::size_t rows = xc.numel() / D;
        const auto xs = xc.span_f32();
        auto os = out->span_f32();
        for (std::size_t r = 0; r < rows; ++r) {
            math::softmax_stable(xs.subspan(r * D, D), os.subspan(r * D, D));
        }
        return out;
    }

    std::size_t outer = 1;
    for (std::size_t i = 0; i < axis; ++i) outer *= xc.dim(i);
    const std::size_t axis_len = xc.dim(axis);
    std::size_t inner = 1;
    for (std::size_t i = axis + 1; i < xc.rank(); ++i) inner *= xc.dim(i);

    const auto xs = xc.span_f32();
    auto os = out->span_f32();
    std::vector<float> slice_in(axis_len);
    std::vector<float> slice_out(axis_len);
    for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t in = 0; in < inner; ++in) {
            for (std::size_t k = 0; k < axis_len; ++k) {
                slice_in[k] = xs[(o * axis_len + k) * inner + in];
            }
            math::softmax_stable(slice_in, slice_out);
            for (std::size_t k = 0; k < axis_len; ++k) {
                os[(o * axis_len + k) * inner + in] = slice_out[k];
            }
        }
    }
    return out;
}

float ScalarCpuBackend::cross_entropy(const CpuTensor& logits,
                                      const CpuTensor& targets,
                                      std::uint32_t ignore_index) {
    if (logits.dtype() != core::DType::FP32 || targets.dtype() != core::DType::UINT32 ||
        logits.rank() < 2) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "cross_entropy requires FP32 logits [..., V] and UINT32 targets [...]");
    }
    const std::size_t V = logits.dim(logits.rank() - 1);
    const std::size_t n_tokens = targets.numel();
    if (logits.numel() != n_tokens * V) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "cross_entropy logits/targets batch shape mismatch");
    }
    auto lc_hold = logits.is_contiguous() ? nullptr : logits.contiguous();
    auto tc_hold = targets.is_contiguous() ? nullptr : targets.contiguous();
    const auto ls = (lc_hold ? *lc_hold : logits).span_f32();
    const auto ts = (tc_hold ? *tc_hold : targets).span_u32();

    double total_loss = 0.0;
    std::size_t valid_count = 0;
    for (std::size_t i = 0; i < n_tokens; ++i) {
        if (ts[i] == ignore_index) continue;
        total_loss += static_cast<double>(math::cross_entropy_single(ls.subspan(i * V, V), ts[i]));
        ++valid_count;
    }
    if (valid_count == 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "cross_entropy: zero valid non-ignored targets");
    }
    return static_cast<float>(total_loss / static_cast<double>(valid_count));
}

std::shared_ptr<CpuTensor> ScalarCpuBackend::embedding_lookup(const CpuTensor& table,
                                                              const CpuTensor& token_ids) {
    if (table.rank() != 2 || table.dtype() != core::DType::FP32 ||
        token_ids.dtype() != core::DType::UINT32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "embedding_lookup requires FP32 table [V, D] and UINT32 token_ids");
    }
    const std::size_t V = table.dim(0);
    const std::size_t D = table.dim(1);

    auto tbl_hold = table.is_contiguous() ? nullptr : table.contiguous();
    auto ids_hold = token_ids.is_contiguous() ? nullptr : token_ids.contiguous();
    const auto tbl_span = (tbl_hold ? *tbl_hold : table).span_f32();
    const auto ids_span = (ids_hold ? *ids_hold : token_ids).span_u32();

    std::vector<std::size_t> out_dims = token_ids.shape().dims;
    out_dims.push_back(D);
    auto out = CpuTensor::zeros(Shape(std::move(out_dims)), core::DType::FP32);
    auto o_span = out->span_f32();

    for (std::size_t i = 0; i < ids_span.size(); ++i) {
        const std::uint32_t tid = ids_span[i];
        if (tid >= V) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "embedding_lookup: token id out of vocab range");
        }
        std::memcpy(o_span.data() + i * D, tbl_span.data() + tid * D, D * sizeof(float));
    }
    return out;
}

void ScalarCpuBackend::apply_rope_inplace(CpuTensor& x,
                                          std::size_t start_pos,
                                          std::span<const float> cos_table,
                                          std::span<const float> sin_table) {
    if (x.rank() != 4 || x.dtype() != core::DType::FP32 || !x.is_contiguous()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "apply_rope_inplace requires contiguous FP32 [B, T, H, head_dim]");
    }
    const std::size_t B = x.dim(0);
    const std::size_t T = x.dim(1);
    const std::size_t H = x.dim(2);
    const std::size_t D = x.dim(3);
    auto xs = x.span_f32();

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t pos = start_pos + t;
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t offset = ((b * T + t) * H + h) * D;
                math::apply_rope_head_inplace(xs.subspan(offset, D), pos, D, cos_table, sin_table);
            }
        }
    }
}

}  // namespace movin::tensor
