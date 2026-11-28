#include "autograd/ops.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "tensor/scalar_backend.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace movin::autograd::ops {

using tensor::CpuTensor;
using tensor::ScalarCpuBackend;
using tensor::Shape;

std::shared_ptr<CpuTensor> reduce_grad_to_shape(const CpuTensor& grad,
                                                const Shape& target_shape) {
    if (grad.shape() == target_shape) {
        return grad.contiguous();
    }

    auto current = grad.contiguous();

    // 1. Sum out extra leading dimensions added by broadcasting
    while (current->rank() > target_shape.rank()) {
        current = ScalarCpuBackend::sum(*current, 0, false);
    }

    // 2. Sum out dimensions where target_shape had size 1
    for (std::size_t ax = 0; ax < target_shape.rank(); ++ax) {
        if (target_shape.dims[ax] == 1 && current->dim(ax) > 1) {
            current = ScalarCpuBackend::sum(*current, static_cast<std::ptrdiff_t>(ax), true);
        }
    }

    if (current->shape() != target_shape) {
        current = current->reshape(target_shape);
    }
    return current;
}

VariablePtr add(const VariablePtr& a, const VariablePtr& b) {
    auto out = ScalarCpuBackend::add(*a->data(), *b->data());
    const Shape a_shape = a->data()->shape();
    const Shape b_shape = b->data()->shape();
    return Variable::make_node(
        std::move(out),
        {a, b},
        [a, b, a_shape, b_shape](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                a->accumulate_grad(*reduce_grad_to_shape(grad_out, a_shape));
            }
            if (b->requires_grad()) {
                b->accumulate_grad(*reduce_grad_to_shape(grad_out, b_shape));
            }
        },
        "add");
}

VariablePtr sub(const VariablePtr& a, const VariablePtr& b) {
    auto out = ScalarCpuBackend::sub(*a->data(), *b->data());
    const Shape a_shape = a->data()->shape();
    const Shape b_shape = b->data()->shape();
    return Variable::make_node(
        std::move(out),
        {a, b},
        [a, b, a_shape, b_shape](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                a->accumulate_grad(*reduce_grad_to_shape(grad_out, a_shape));
            }
            if (b->requires_grad()) {
                auto neg = ScalarCpuBackend::scale(grad_out, -1.0F);
                b->accumulate_grad(*reduce_grad_to_shape(*neg, b_shape));
            }
        },
        "sub");
}

VariablePtr mul(const VariablePtr& a, const VariablePtr& b) {
    auto out = ScalarCpuBackend::mul(*a->data(), *b->data());
    auto a_val = a->data();
    auto b_val = b->data();
    const Shape a_shape = a_val->shape();
    const Shape b_shape = b_val->shape();
    return Variable::make_node(
        std::move(out),
        {a, b},
        [a, b, a_val, b_val, a_shape, b_shape](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                auto ga = ScalarCpuBackend::mul(grad_out, *b_val);
                a->accumulate_grad(*reduce_grad_to_shape(*ga, a_shape));
            }
            if (b->requires_grad()) {
                auto gb = ScalarCpuBackend::mul(grad_out, *a_val);
                b->accumulate_grad(*reduce_grad_to_shape(*gb, b_shape));
            }
        },
        "mul");
}

VariablePtr div(const VariablePtr& a, const VariablePtr& b) {
    auto out = ScalarCpuBackend::div(*a->data(), *b->data());
    auto a_val = a->data();
    auto b_val = b->data();
    const Shape a_shape = a_val->shape();
    const Shape b_shape = b_val->shape();
    return Variable::make_node(
        std::move(out),
        {a, b},
        [a, b, a_val, b_val, a_shape, b_shape](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                auto ga = ScalarCpuBackend::div(grad_out, *b_val);
                a->accumulate_grad(*reduce_grad_to_shape(*ga, a_shape));
            }
            if (b->requires_grad()) {
                auto b_sq = ScalarCpuBackend::mul(*b_val, *b_val);
                auto num = ScalarCpuBackend::mul(grad_out, *a_val);
                auto gb = ScalarCpuBackend::scale(*ScalarCpuBackend::div(*num, *b_sq), -1.0F);
                b->accumulate_grad(*reduce_grad_to_shape(*gb, b_shape));
            }
        },
        "div");
}

VariablePtr scale(const VariablePtr& a, float alpha) {
    auto out = ScalarCpuBackend::scale(*a->data(), alpha);
    return Variable::make_node(
        std::move(out),
        {a},
        [a, alpha](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                a->accumulate_grad(*ScalarCpuBackend::scale(grad_out, alpha));
            }
        },
        "scale");
}

namespace {

std::shared_ptr<CpuTensor> expand_grad_for_reduction(const CpuTensor& grad_out,
                                                     const Shape& in_shape,
                                                     std::ptrdiff_t axis_raw,
                                                     bool keepdim) {
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(in_shape.rank());
    const std::size_t axis = static_cast<std::size_t>(axis_raw < 0 ? (axis_raw + r) : axis_raw);

    std::shared_ptr<CpuTensor> g_reshaped;
    if (!keepdim) {
        std::vector<std::size_t> unsqueezed = grad_out.shape().dims;
        unsqueezed.insert(unsqueezed.begin() + static_cast<std::ptrdiff_t>(axis), 1);
        g_reshaped = grad_out.reshape(Shape(std::move(unsqueezed)));
    } else {
        g_reshaped = grad_out.contiguous();
    }
    auto zeros = CpuTensor::zeros(in_shape, core::DType::FP32);
    return ScalarCpuBackend::add(*zeros, *g_reshaped);
}

}  // namespace

VariablePtr sum(const VariablePtr& x, std::ptrdiff_t axis, bool keepdim) {
    auto out = ScalarCpuBackend::sum(*x->data(), axis, keepdim);
    const Shape in_shape = x->data()->shape();
    return Variable::make_node(
        std::move(out),
        {x},
        [x, in_shape, axis, keepdim](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                x->accumulate_grad(*expand_grad_for_reduction(grad_out, in_shape, axis, keepdim));
            }
        },
        "sum");
}

VariablePtr mean(const VariablePtr& x, std::ptrdiff_t axis, bool keepdim) {
    auto out = ScalarCpuBackend::mean(*x->data(), axis, keepdim);
    const Shape in_shape = x->data()->shape();
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(in_shape.rank());
    const std::size_t norm_axis = static_cast<std::size_t>(axis < 0 ? (axis + r) : axis);
    const float inv_n = 1.0F / static_cast<float>(in_shape.dims[norm_axis]);
    return Variable::make_node(
        std::move(out),
        {x},
        [x, in_shape, axis, keepdim, inv_n](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                auto expanded = expand_grad_for_reduction(grad_out, in_shape, axis, keepdim);
                x->accumulate_grad(*ScalarCpuBackend::scale(*expanded, inv_n));
            }
        },
        "mean");
}

VariablePtr sum_all(const VariablePtr& x) {
    auto xc = x->data()->contiguous();
    const double s = math::sum_f64(xc->span_f32());
    auto out = CpuTensor::full(Shape({1}), static_cast<float>(s));
    const Shape in_shape = x->data()->shape();
    return Variable::make_node(
        std::move(out),
        {x},
        [x, in_shape](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                const float g = grad_out.span_f32()[0];
                x->accumulate_grad(*CpuTensor::full(in_shape, g));
            }
        },
        "sum_all");
}

VariablePtr mean_all(const VariablePtr& x) {
    auto xc = x->data()->contiguous();
    const float m = math::mean_val(xc->span_f32());
    auto out = CpuTensor::full(Shape({1}), m);
    const Shape in_shape = x->data()->shape();
    const float inv_n = 1.0F / static_cast<float>(in_shape.numel());
    return Variable::make_node(
        std::move(out),
        {x},
        [x, in_shape, inv_n](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                const float g = grad_out.span_f32()[0] * inv_n;
                x->accumulate_grad(*CpuTensor::full(in_shape, g));
            }
        },
        "mean_all");
}

VariablePtr reshape(const VariablePtr& x, const Shape& new_shape) {
    auto out = x->data()->reshape(new_shape);
    const Shape in_shape = x->data()->shape();
    return Variable::make_node(
        std::move(out),
        {x},
        [x, in_shape](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                x->accumulate_grad(*grad_out.reshape(in_shape));
            }
        },
        "reshape");
}

VariablePtr transpose(const VariablePtr& x, std::size_t dim0, std::size_t dim1) {
    auto out = x->data()->transpose(dim0, dim1);
    return Variable::make_node(
        std::move(out),
        {x},
        [x, dim0, dim1](const CpuTensor& grad_out) {
            if (x->requires_grad()) {
                x->accumulate_grad(*grad_out.transpose(dim0, dim1)->contiguous());
            }
        },
        "transpose");
}

VariablePtr matmul(const VariablePtr& a, const VariablePtr& b) {
    auto out = ScalarCpuBackend::matmul(*a->data(), *b->data());
    auto a_val = a->data();
    auto b_val = b->data();
    return Variable::make_node(
        std::move(out),
        {a, b},
        [a, b, a_val, b_val](const CpuTensor& grad_out) {
            if (a->requires_grad()) {
                auto b_t = b_val->transpose(b_val->rank() - 2, b_val->rank() - 1);
                auto ga = ScalarCpuBackend::matmul(grad_out, *b_t);
                a->accumulate_grad(*reduce_grad_to_shape(*ga, a_val->shape()));
            }
            if (b->requires_grad()) {
                auto a_t = a_val->transpose(a_val->rank() - 2, a_val->rank() - 1);
                auto gb = ScalarCpuBackend::matmul(*a_t, grad_out);
                b->accumulate_grad(*reduce_grad_to_shape(*gb, b_val->shape()));
            }
        },
        "matmul");
}

VariablePtr linear(const VariablePtr& x, const VariablePtr& weight, const VariablePtr& bias) {
    const CpuTensor* bias_ptr = bias ? bias->data().get() : nullptr;
    auto out = ScalarCpuBackend::linear(*x->data(), *weight->data(), bias_ptr);
    auto x_val = x->data();
    auto w_val = weight->data();

    std::vector<VariablePtr> parents = {x, weight};
    if (bias) parents.push_back(bias);

    return Variable::make_node(
        std::move(out),
        std::move(parents),
        [x, weight, bias, x_val, w_val](const CpuTensor& grad_out) {
            const std::size_t in_dim = w_val->dim(1);
            const std::size_t out_dim = w_val->dim(0);
            const std::size_t rows = grad_out.numel() / out_dim;

            auto gc = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            const CpuTensor& g_contig = gc ? *gc : grad_out;
            const auto g_span = g_contig.span_f32();

            if (x->requires_grad()) {
                // dX = dY * W -> [rows, out_dim] * [out_dim, in_dim]
                auto wc = w_val->is_contiguous() ? nullptr : w_val->contiguous();
                const CpuTensor& w_contig = wc ? *wc : *w_val;
                auto dx = CpuTensor::zeros(x_val->shape(), core::DType::FP32);
                math::matmul_nn(g_span, w_contig.span_f32(), dx->span_f32(),
                                rows, in_dim, out_dim);
                x->accumulate_grad(*dx);
            }
            if (weight->requires_grad()) {
                // dW = dY^T * X -> [out_dim, rows] * [rows, in_dim]
                auto xc = x_val->is_contiguous() ? nullptr : x_val->contiguous();
                const CpuTensor& x_contig = xc ? *xc : *x_val;
                auto dw = CpuTensor::zeros(w_val->shape(), core::DType::FP32);
                math::matmul_tn(g_span, x_contig.span_f32(), dw->span_f32(),
                                out_dim, in_dim, rows);
                weight->accumulate_grad(*dw);
            }
            if (bias && bias->requires_grad()) {
                auto db = CpuTensor::zeros(bias->data()->shape(), core::DType::FP32);
                auto db_span = db->span_f32();
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t c = 0; c < out_dim; ++c) {
                        db_span[c] += g_span[r * out_dim + c];
                    }
                }
                bias->accumulate_grad(*db);
            }
        },
        "linear");
}

VariablePtr silu(const VariablePtr& x) {
    auto out = ScalarCpuBackend::silu(*x->data());
    auto x_val = x->data();
    return Variable::make_node(
        std::move(out),
        {x},
        [x, x_val](const CpuTensor& grad_out) {
            if (!x->requires_grad()) return;
            auto xc_hold = x_val->is_contiguous() ? nullptr : x_val->contiguous();
            auto gc_hold = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            const CpuTensor& xc = xc_hold ? *xc_hold : *x_val;
            const CpuTensor& gc = gc_hold ? *gc_hold : grad_out;
            auto gx = CpuTensor::zeros(xc.shape(), core::DType::FP32);
            math::silu_backward_elem(xc.span_f32(), gc.span_f32(), gx->span_f32());
            x->accumulate_grad(*gx);
        },
        "silu");
}

VariablePtr rmsnorm(const VariablePtr& x, const VariablePtr& gamma, float eps) {
    auto out = ScalarCpuBackend::rmsnorm(*x->data(), *gamma->data(), eps);
    auto x_val = x->data();
    auto g_val = gamma->data();
    return Variable::make_node(
        std::move(out),
        {x, gamma},
        [x, gamma, x_val, g_val, eps](const CpuTensor& grad_out) {
            auto xc_hold = x_val->is_contiguous() ? nullptr : x_val->contiguous();
            auto gc_hold = g_val->is_contiguous() ? nullptr : g_val->contiguous();
            auto dyc_hold = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            const auto xs = (xc_hold ? *xc_hold : *x_val).span_f32();
            const auto gs = (gc_hold ? *gc_hold : *g_val).span_f32();
            const auto dys = (dyc_hold ? *dyc_hold : grad_out).span_f32();

            const std::size_t D = x_val->dim(x_val->rank() - 1);
            const std::size_t rows = x_val->numel() / D;

            std::shared_ptr<CpuTensor> dx =
                x->requires_grad() ? CpuTensor::zeros(x_val->shape(), core::DType::FP32) : nullptr;
            std::shared_ptr<CpuTensor> dg =
                gamma->requires_grad() ? CpuTensor::zeros(g_val->shape(), core::DType::FP32)
                                       : nullptr;

            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t off = r * D;
                double sq_sum = 0.0;
                for (std::size_t j = 0; j < D; ++j) {
                    const double v = static_cast<double>(xs[off + j]);
                    sq_sum += v * v;
                }
                const double inv_rms =
                    1.0 / std::sqrt(sq_sum / static_cast<double>(D) + static_cast<double>(eps));

                double dot_dy_g_xhat = 0.0;
                for (std::size_t j = 0; j < D; ++j) {
                    const double xhat = static_cast<double>(xs[off + j]) * inv_rms;
                    const double dy = static_cast<double>(dys[off + j]);
                    if (dg) {
                        dg->span_f32()[j] += static_cast<float>(dy * xhat);
                    }
                    dot_dy_g_xhat += dy * static_cast<double>(gs[j]) * xhat;
                }

                if (dx) {
                    const double coeff = dot_dy_g_xhat / static_cast<double>(D);
                    auto dxs = dx->span_f32();
                    for (std::size_t j = 0; j < D; ++j) {
                        const double xhat = static_cast<double>(xs[off + j]) * inv_rms;
                        const double dy_g =
                            static_cast<double>(dys[off + j]) * static_cast<double>(gs[j]);
                        dxs[off + j] = static_cast<float>(inv_rms * (dy_g - xhat * coeff));
                    }
                }
            }

            if (dx) x->accumulate_grad(*dx);
            if (dg) gamma->accumulate_grad(*dg);
        },
        "rmsnorm");
}

VariablePtr softmax(const VariablePtr& x, std::ptrdiff_t axis_raw) {
    auto probs = ScalarCpuBackend::softmax(*x->data(), axis_raw);
    auto probs_hold = probs;
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(x->data()->rank());
    const std::size_t axis = static_cast<std::size_t>(axis_raw < 0 ? (axis_raw + r) : axis_raw);

    return Variable::make_node(
        std::move(probs),
        {x},
        [x, probs_hold, axis](const CpuTensor& grad_out) {
            if (!x->requires_grad()) return;
            auto dyc_hold = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            const CpuTensor& dyc = dyc_hold ? *dyc_hold : grad_out;
            const auto ps = probs_hold->span_f32();
            const auto dys = dyc.span_f32();

            auto dx = CpuTensor::zeros(probs_hold->shape(), core::DType::FP32);
            auto dxs = dx->span_f32();

            std::size_t outer = 1;
            for (std::size_t i = 0; i < axis; ++i) outer *= probs_hold->dim(i);
            const std::size_t axis_len = probs_hold->dim(axis);
            std::size_t inner = 1;
            for (std::size_t i = axis + 1; i < probs_hold->rank(); ++i) inner *= probs_hold->dim(i);

            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t in = 0; in < inner; ++in) {
                    double dot = 0.0;
                    for (std::size_t k = 0; k < axis_len; ++k) {
                        const std::size_t idx = (o * axis_len + k) * inner + in;
                        dot += static_cast<double>(dys[idx]) * static_cast<double>(ps[idx]);
                    }
                    for (std::size_t k = 0; k < axis_len; ++k) {
                        const std::size_t idx = (o * axis_len + k) * inner + in;
                        dxs[idx] = static_cast<float>(
                            static_cast<double>(ps[idx]) * (static_cast<double>(dys[idx]) - dot));
                    }
                }
            }
            x->accumulate_grad(*dx);
        },
        "softmax");
}

VariablePtr cross_entropy(const VariablePtr& logits,
                          const std::shared_ptr<CpuTensor>& targets,
                          std::uint32_t ignore_index) {
    const float loss_val = ScalarCpuBackend::cross_entropy(*logits->data(), *targets, ignore_index);
    auto out = CpuTensor::full(Shape({1}), loss_val);
    auto logits_val = logits->data();
    return Variable::make_node(
        std::move(out),
        {logits},
        [logits, logits_val, targets, ignore_index](const CpuTensor& grad_out) {
            if (!logits->requires_grad()) return;
            const std::size_t V = logits_val->dim(logits_val->rank() - 1);
            const std::size_t N = targets->numel();

            auto lc_hold = logits_val->is_contiguous() ? nullptr : logits_val->contiguous();
            auto tc_hold = targets->is_contiguous() ? nullptr : targets->contiguous();
            const auto ls = (lc_hold ? *lc_hold : *logits_val).span_f32();
            const auto ts = (tc_hold ? *tc_hold : *targets).span_u32();

            std::size_t valid_count = 0;
            for (std::size_t i = 0; i < N; ++i) {
                if (ts[i] != ignore_index) ++valid_count;
            }
            if (valid_count == 0) return;
            const float upstream = grad_out.span_f32()[0];
            const float scale_val = upstream / static_cast<float>(valid_count);

            auto dx = CpuTensor::zeros(logits_val->shape(), core::DType::FP32);
            auto dxs = dx->span_f32();
            std::vector<float> probs(V);
            for (std::size_t i = 0; i < N; ++i) {
                if (ts[i] == ignore_index) continue;
                math::softmax_stable(ls.subspan(i * V, V), probs);
                const std::size_t row_off = i * V;
                for (std::size_t v = 0; v < V; ++v) {
                    const float indicator = (v == ts[i]) ? 1.0F : 0.0F;
                    dxs[row_off + v] = (probs[v] - indicator) * scale_val;
                }
            }
            logits->accumulate_grad(*dx);
        },
        "cross_entropy");
}

VariablePtr embedding_lookup(const VariablePtr& table,
                             const std::shared_ptr<CpuTensor>& token_ids) {
    auto out = ScalarCpuBackend::embedding_lookup(*table->data(), *token_ids);
    return Variable::make_node(
        std::move(out),
        {table},
        [table, token_ids](const CpuTensor& grad_out) {
            if (!table->requires_grad()) return;
            const std::size_t D = table->data()->dim(1);
            auto gc_hold = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            auto ic_hold = token_ids->is_contiguous() ? nullptr : token_ids->contiguous();
            const auto gs = (gc_hold ? *gc_hold : grad_out).span_f32();
            const auto ids = (ic_hold ? *ic_hold : *token_ids).span_u32();

            auto dtable = CpuTensor::zeros(table->data()->shape(), core::DType::FP32);
            auto dt_span = dtable->span_f32();
            for (std::size_t i = 0; i < ids.size(); ++i) {
                math::vec_axpy(1.0F, gs.subspan(i * D, D), dt_span.subspan(ids[i] * D, D));
            }
            table->accumulate_grad(*dtable);
        },
        "embedding_lookup");
}

VariablePtr apply_rope(const VariablePtr& x,
                       std::size_t start_pos,
                       std::vector<float> cos_table,
                       std::vector<float> sin_table) {
    auto out = x->data()->contiguous();
    ScalarCpuBackend::apply_rope_inplace(*out, start_pos, cos_table, sin_table);
    return Variable::make_node(
        std::move(out),
        {x},
        [x, start_pos, cos_table = std::move(cos_table), sin_table = std::move(sin_table)](
            const CpuTensor& grad_out) {
            if (!x->requires_grad()) return;
            auto dx = grad_out.contiguous();
            const std::size_t B = dx->dim(0);
            const std::size_t T = dx->dim(1);
            const std::size_t H = dx->dim(2);
            const std::size_t D = dx->dim(3);
            const std::size_t half_dim = D / 2;
            auto dxs = dx->span_f32();

            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t t = 0; t < T; ++t) {
                    const std::size_t row_off = (start_pos + t) * half_dim;
                    for (std::size_t h = 0; h < H; ++h) {
                        const std::size_t base = ((b * T + t) * H + h) * D;
                        for (std::size_t i = 0; i < half_dim; ++i) {
                            const float c = cos_table[row_off + i];
                            const float s = sin_table[row_off + i];
                            const float dy0 = dxs[base + 2 * i];
                            const float dy1 = dxs[base + 2 * i + 1];
                            // Inverse rotation R(-theta) = R(theta)^T
                            dxs[base + 2 * i] = dy0 * c + dy1 * s;
                            dxs[base + 2 * i + 1] = -dy0 * s + dy1 * c;
                        }
                    }
                }
            }
            x->accumulate_grad(*dx);
        },
        "apply_rope");
}

}  // namespace movin::autograd::ops
