#include "attention/causal_attention.hpp"
#include "autograd/ops.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "tensor/scalar_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace movin::attention {

namespace {

using autograd::Variable;
using autograd::VariablePtr;
using tensor::CpuTensor;
using tensor::ScalarCpuBackend;
using tensor::Shape;

/// Repeats KV heads [B, H_kv, T, Dh] -> [B, H_kv * group_size, T, Dh] cleanly with exact VJP.
VariablePtr repeat_kv_heads(const VariablePtr& kv, std::uint32_t group_size) {
    if (group_size == 1) return kv;

    const auto& in_shape = kv->data()->shape();
    if (in_shape.rank() != 4) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "repeat_kv_heads expects 4D [B, H_kv, T, Dh]");
    }
    const std::size_t B = in_shape.dims[0];
    const std::size_t H_kv = in_shape.dims[1];
    const std::size_t T = in_shape.dims[2];
    const std::size_t Dh = in_shape.dims[3];
    const std::size_t H_q = H_kv * group_size;

    auto xc_hold = kv->data()->is_contiguous() ? nullptr : kv->data()->contiguous();
    const CpuTensor& xc = xc_hold ? *xc_hold : *kv->data();
    const auto xs = xc.span_f32();

    auto out = CpuTensor::zeros(Shape({B, H_q, T, Dh}), core::DType::FP32);
    auto os = out->span_f32();
    const std::size_t head_elems = T * Dh;

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t hk = 0; hk < H_kv; ++hk) {
            const std::size_t src_off = (b * H_kv + hk) * head_elems;
            for (std::size_t g = 0; g < group_size; ++g) {
                const std::size_t hq = hk * group_size + g;
                const std::size_t dst_off = (b * H_q + hq) * head_elems;
                std::memcpy(os.data() + dst_off, xs.data() + src_off, head_elems * sizeof(float));
            }
        }
    }

    return Variable::make_node(
        std::move(out),
        {kv},
        [kv, B, H_kv, T, Dh, group_size, head_elems](const CpuTensor& grad_out) {
            if (!kv->requires_grad()) return;
            auto gc_hold = grad_out.is_contiguous() ? nullptr : grad_out.contiguous();
            const auto gs = (gc_hold ? *gc_hold : grad_out).span_f32();
            const std::size_t h_query_total = H_kv * group_size;

            auto dx = CpuTensor::zeros(Shape({B, H_kv, T, Dh}), core::DType::FP32);
            auto dxs = dx->span_f32();
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t hk = 0; hk < H_kv; ++hk) {
                    const std::size_t dst_off = (b * H_kv + hk) * head_elems;
                    for (std::size_t g = 0; g < group_size; ++g) {
                        const std::size_t hq = hk * group_size + g;
                        const std::size_t src_off = (b * h_query_total + hq) * head_elems;
                        for (std::size_t k = 0; k < head_elems; ++k) {
                            dxs[dst_off + k] += gs[src_off + k];
                        }
                    }
                }
            }
            kv->accumulate_grad(*dx);
        },
        "repeat_kv_heads");
}

/// Applies strict autoregressive causal mask (-1e9 on future keys j > start_pos + i).
VariablePtr apply_causal_mask(const VariablePtr& scores, std::size_t start_pos) {
    const auto& sh = scores->data()->shape();
    if (sh.rank() != 4) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "apply_causal_mask expects 4D [B, H, T_q, T_kv]");
    }
    const std::size_t B = sh.dims[0];
    const std::size_t H = sh.dims[1];
    const std::size_t Tq = sh.dims[2];
    const std::size_t Tkv = sh.dims[3];

    auto out = scores->data()->contiguous();
    auto os = out->span_f32();
    constexpr float kMaskVal = -1e9F;

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            const std::size_t mat_off = (b * H + h) * Tq * Tkv;
            for (std::size_t i = 0; i < Tq; ++i) {
                const std::size_t limit = start_pos + i;
                for (std::size_t j = limit + 1; j < Tkv; ++j) {
                    os[mat_off + i * Tkv + j] = kMaskVal;
                }
            }
        }
    }

    return Variable::make_node(
        std::move(out),
        {scores},
        [scores, B, H, Tq, Tkv, start_pos](const CpuTensor& grad_out) {
            if (!scores->requires_grad()) return;
            auto dx = grad_out.contiguous();
            auto dxs = dx->span_f32();
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t h = 0; h < H; ++h) {
                    const std::size_t mat_off = (b * H + h) * Tq * Tkv;
                    for (std::size_t i = 0; i < Tq; ++i) {
                        const std::size_t limit = start_pos + i;
                        for (std::size_t j = limit + 1; j < Tkv; ++j) {
                            dxs[mat_off + i * Tkv + j] = 0.0F;
                        }
                    }
                }
            }
            scores->accumulate_grad(*dx);
        },
        "causal_mask");
}

}  // namespace

VariablePtr CausalSelfAttention::forward_autograd(
    const VariablePtr& x,
    const VariablePtr& wq,
    const VariablePtr& wk,
    const VariablePtr& wv,
    const VariablePtr& wo,
    const AttentionConfig& cfg,
    std::size_t start_pos,
    const std::vector<float>& cos_table,
    const std::vector<float>& sin_table) {
    namespace ops = autograd::ops;
    const auto& x_sh = x->data()->shape();
    if (x_sh.rank() != 3) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CausalSelfAttention expects [B, T, hidden_dim]");
    }
    const std::size_t B = x_sh.dims[0];
    const std::size_t T = x_sh.dims[1];
    const std::size_t hidden = x_sh.dims[2];
    const std::size_t H = cfg.num_heads;
    const std::size_t H_kv = cfg.num_kv_heads;
    const std::size_t Dh = cfg.head_dim;
    if (H * Dh != hidden || H_kv == 0 || (H % H_kv) != 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid AttentionConfig head dimensions");
    }

    auto q = ops::linear(x, wq);
    auto k = ops::linear(x, wk);
    auto v = ops::linear(x, wv);

    q = ops::reshape(q, Shape({B, T, H, Dh}));
    k = ops::reshape(k, Shape({B, T, H_kv, Dh}));
    v = ops::reshape(v, Shape({B, T, H_kv, Dh}));

    q = ops::apply_rope(q, start_pos, cos_table, sin_table);
    k = ops::apply_rope(k, start_pos, cos_table, sin_table);

    // [B, H, T, Dh]
    q = ops::transpose(q, 1, 2);
    k = ops::transpose(k, 1, 2);
    v = ops::transpose(v, 1, 2);

    const std::uint32_t group_size = static_cast<std::uint32_t>(H / H_kv);
    k = repeat_kv_heads(k, group_size);
    v = repeat_kv_heads(v, group_size);

    const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(Dh));
    auto k_t = ops::transpose(k, 2, 3);
    auto scores = ops::scale(ops::matmul(q, k_t), inv_sqrt_d);
    scores = apply_causal_mask(scores, start_pos);
    auto probs = ops::softmax(scores, -1);

    auto ctx = ops::matmul(probs, v);  // [B, H, T, Dh]
    ctx = ops::transpose(ctx, 1, 2);   // [B, T, H, Dh]
    ctx = ops::reshape(ctx, Shape({B, T, hidden}));
    return ops::linear(ctx, wo);
}

std::shared_ptr<CpuTensor> CausalSelfAttention::online_gqa_attention(
    const CpuTensor& q_rot,
    const CpuTensor& k_rot,
    const CpuTensor& v,
    std::uint32_t num_heads,
    std::uint32_t num_kv_heads,
    std::size_t start_pos,
    std::uint32_t kv_tile_size) {
    if (q_rot.rank() != 4 || k_rot.rank() != 4 || v.rank() != 4) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "online_gqa_attention expects 4D [B, T, H, Dh] tensors");
    }
    const std::size_t B = q_rot.dim(0);
    const std::size_t Tq = q_rot.dim(1);
    const std::size_t H = q_rot.dim(2);
    const std::size_t Dh = q_rot.dim(3);
    const std::size_t Tkv = k_rot.dim(1);

    if (H != num_heads || k_rot.dim(0) != B || k_rot.dim(2) != num_kv_heads || k_rot.dim(3) != Dh ||
        v.dim(0) != B || v.dim(1) != Tkv || v.dim(2) != num_kv_heads || v.dim(3) != Dh ||
        num_kv_heads == 0 || (num_heads % num_kv_heads) != 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "online_gqa_attention tensor shape mismatch");
    }
    if (start_pos + Tq > Tkv) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "online_gqa_attention: start_pos + T_q exceeds T_kv");
    }

    auto qc_hold = q_rot.is_contiguous() ? nullptr : q_rot.contiguous();
    auto kc_hold = k_rot.is_contiguous() ? nullptr : k_rot.contiguous();
    auto vc_hold = v.is_contiguous() ? nullptr : v.contiguous();
    const auto qs = (qc_hold ? *qc_hold : q_rot).span_f32();
    const auto ks = (kc_hold ? *kc_hold : k_rot).span_f32();
    const auto vs = (vc_hold ? *vc_hold : v).span_f32();

    auto out = CpuTensor::zeros(Shape({B, Tq, H, Dh}), core::DType::FP32);
    auto os = out->span_f32();

    const std::size_t group_size = num_heads / num_kv_heads;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(Dh));
    const std::size_t tile = std::max<std::size_t>(1, kv_tile_size);

    std::vector<double> acc(Dh);
    std::vector<double> tile_scores(tile);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < Tq; ++i) {
            const std::size_t max_key_pos = std::min(Tkv - 1, start_pos + i);
            const std::size_t valid_kv = max_key_pos + 1;

            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t hk = h / group_size;
                const std::size_t q_off = ((b * Tq + i) * H + h) * Dh;

                double m = -std::numeric_limits<double>::infinity();
                double l = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);

                // Online softmax over KV tiles: O(tile_size) score memory
                for (std::size_t blk = 0; blk < valid_kv; blk += tile) {
                    const std::size_t blk_end = std::min(valid_kv, blk + tile);
                    const std::size_t blk_len = blk_end - blk;

                    double blk_max = -std::numeric_limits<double>::infinity();
                    for (std::size_t jj = 0; jj < blk_len; ++jj) {
                        const std::size_t j = blk + jj;
                        const std::size_t k_off = ((b * Tkv + j) * num_kv_heads + hk) * Dh;
                        double dot = 0.0;
                        for (std::size_t d = 0; d < Dh; ++d) {
                            dot += static_cast<double>(qs[q_off + d]) *
                                   static_cast<double>(ks[k_off + d]);
                        }
                        const double s = dot * inv_sqrt_d;
                        tile_scores[jj] = s;
                        if (s > blk_max) blk_max = s;
                    }

                    const double m_new = std::max(m, blk_max);
                    const double alpha =
                        std::isinf(m) ? 0.0 : std::exp(m - m_new);
                    l *= alpha;
                    for (std::size_t d = 0; d < Dh; ++d) {
                        acc[d] *= alpha;
                    }

                    for (std::size_t jj = 0; jj < blk_len; ++jj) {
                        const double w = std::exp(tile_scores[jj] - m_new);
                        l += w;
                        const std::size_t j = blk + jj;
                        const std::size_t v_off = ((b * Tkv + j) * num_kv_heads + hk) * Dh;
                        for (std::size_t d = 0; d < Dh; ++d) {
                            acc[d] += w * static_cast<double>(vs[v_off + d]);
                        }
                    }
                    m = m_new;
                }

                const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
                for (std::size_t d = 0; d < Dh; ++d) {
                    os[q_off + d] = static_cast<float>(acc[d] * inv_l);
                }
            }
        }
    }

    return out;
}

std::shared_ptr<CpuTensor> CausalSelfAttention::forward_inference(
    const CpuTensor& x,
    const CpuTensor& wq,
    const CpuTensor& wk,
    const CpuTensor& wv,
    const CpuTensor& wo,
    const AttentionConfig& cfg,
    std::uint32_t layer_idx,
    std::size_t start_pos,
    const std::vector<float>& cos_table,
    const std::vector<float>& sin_table,
    KVCache* kv_cache,
    bool use_online_attention) {
    if (x.rank() != 3) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CausalSelfAttention::forward_inference expects [B, T, hidden]");
    }
    const std::size_t B = x.dim(0);
    const std::size_t T = x.dim(1);
    const std::size_t hidden = x.dim(2);
    const std::size_t H = cfg.num_heads;
    const std::size_t H_kv = cfg.num_kv_heads;
    const std::size_t Dh = cfg.head_dim;

    if (kv_cache != nullptr && B != 1) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache inference currently requires batch_size == 1");
    }

    auto q = ScalarCpuBackend::linear(x, wq)->reshape(Shape({B, T, H, Dh}))->contiguous();
    auto k = ScalarCpuBackend::linear(x, wk)->reshape(Shape({B, T, H_kv, Dh}))->contiguous();
    auto v = ScalarCpuBackend::linear(x, wv)->reshape(Shape({B, T, H_kv, Dh}))->contiguous();

    ScalarCpuBackend::apply_rope_inplace(*q, start_pos, cos_table, sin_table);
    ScalarCpuBackend::apply_rope_inplace(*k, start_pos, cos_table, sin_table);

    std::shared_ptr<CpuTensor> ctx_4d;
    if (kv_cache != nullptr) {
        kv_cache->write_layer(layer_idx,
                              static_cast<std::uint32_t>(start_pos),
                              static_cast<std::uint32_t>(T),
                              k->span_f32(),
                              v->span_f32());
        const std::uint32_t total_len = static_cast<std::uint32_t>(start_pos + T);
        const auto k_hist = kv_cache->key_layer(layer_idx, total_len);
        const auto v_hist = kv_cache->value_layer(layer_idx, total_len);

        auto k_all = CpuTensor::zeros(Shape({1, total_len, H_kv, Dh}), core::DType::FP32);
        auto v_all = CpuTensor::zeros(Shape({1, total_len, H_kv, Dh}), core::DType::FP32);
        std::memcpy(k_all->span_f32().data(), k_hist.data(), k_hist.size() * sizeof(float));
        std::memcpy(v_all->span_f32().data(), v_hist.data(), v_hist.size() * sizeof(float));

        ctx_4d = online_gqa_attention(*q, *k_all, *v_all, cfg.num_heads, cfg.num_kv_heads,
                                      start_pos, cfg.kv_tile_size);
    } else if (use_online_attention) {
        ctx_4d = online_gqa_attention(*q, *k, *v, cfg.num_heads, cfg.num_kv_heads,
                                      start_pos, cfg.kv_tile_size);
    } else {
        // Explicit reference [B, H, T, Dh] matmul attention path
        const std::size_t group_size = H / H_kv;
        auto qh = q->transpose(1, 2)->contiguous();
        auto ctx_bh = CpuTensor::zeros(Shape({B, H, T, Dh}), core::DType::FP32);
        const auto qs = qh->span_f32();
        const auto ks = k->span_f32();
        const auto vs = v->span_f32();
        auto cs = ctx_bh->span_f32();
        const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(Dh));
        std::vector<float> scores(T);
        std::vector<float> probs(T);

        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t hk = h / group_size;
                for (std::size_t i = 0; i < T; ++i) {
                    const std::size_t q_off = ((b * H + h) * T + i) * Dh;
                    for (std::size_t j = 0; j < T; ++j) {
                        if (j > i) {
                            scores[j] = -1e9F;
                        } else {
                            const std::size_t k_off = ((b * T + j) * H_kv + hk) * Dh;
                            double dot = 0.0;
                            for (std::size_t d = 0; d < Dh; ++d) {
                                dot += static_cast<double>(qs[q_off + d]) *
                                       static_cast<double>(ks[k_off + d]);
                            }
                            scores[j] = static_cast<float>(dot) * inv_sqrt_d;
                        }
                    }
                    math::softmax_stable(scores, probs);
                    for (std::size_t d = 0; d < Dh; ++d) {
                        double acc = 0.0;
                        for (std::size_t j = 0; j < T; ++j) {
                            const std::size_t v_off = ((b * T + j) * H_kv + hk) * Dh;
                            acc += static_cast<double>(probs[j]) * static_cast<double>(vs[v_off + d]);
                        }
                        cs[q_off + d] = static_cast<float>(acc);
                    }
                }
            }
        }
        ctx_4d = ctx_bh->transpose(1, 2)->contiguous();
    }

    auto ctx_flat = ctx_4d->reshape(Shape({B, T, hidden}));
    return ScalarCpuBackend::linear(*ctx_flat, wo);
}

}  // namespace movin::attention
