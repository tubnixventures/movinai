#include "neural/transformer_block.hpp"
#include "autograd/ops.hpp"
#include "tensor/scalar_backend.hpp"

#include <cmath>
#include <sstream>

namespace movin::neural {

using autograd::Variable;
using autograd::VariablePtr;
using tensor::CpuTensor;
using tensor::ScalarCpuBackend;
using tensor::Shape;

TransformerBlock::TransformerBlock(const core::ModelConfig& cfg,
                                   std::uint32_t layer_idx,
                                   std::uint64_t seed)
    : layer_idx_(layer_idx), rms_norm_eps_(cfg.rms_norm_eps) {
    attn_cfg_.num_heads = cfg.num_heads;
    attn_cfg_.num_kv_heads = cfg.effective_kv_heads();
    attn_cfg_.head_dim = cfg.head_dim();
    attn_cfg_.kv_tile_size = 64;

    const std::size_t hidden = cfg.hidden_dim;
    const std::size_t kv_dim = cfg.kv_dim();
    const std::size_t ffn_dim = cfg.intermediate_dim;

    constexpr float kBaseStd = 0.02F;
    const float res_std =
        kBaseStd / std::sqrt(2.0F * static_cast<float>(cfg.num_layers));

    const std::uint64_t base_seed = seed ^ (static_cast<std::uint64_t>(layer_idx + 1) * 0x9E3779B97F4A7C15ULL);
    std::ostringstream pfx_ss;
    pfx_ss << 'L' << layer_idx << '.';
    const std::string pfx = pfx_ss.str();

    attn_norm_gamma_ = Variable::make_leaf(CpuTensor::ones(Shape({hidden})), true, pfx + "attn_norm");
    wq_ = Variable::make_leaf(CpuTensor::randn(Shape({hidden, hidden}), base_seed + 1, 0.0F, kBaseStd),
                              true, pfx + "wq");
    wk_ = Variable::make_leaf(CpuTensor::randn(Shape({kv_dim, hidden}), base_seed + 2, 0.0F, kBaseStd),
                              true, pfx + "wk");
    wv_ = Variable::make_leaf(CpuTensor::randn(Shape({kv_dim, hidden}), base_seed + 3, 0.0F, kBaseStd),
                              true, pfx + "wv");
    wo_ = Variable::make_leaf(CpuTensor::randn(Shape({hidden, hidden}), base_seed + 4, 0.0F, res_std),
                              true, pfx + "wo");

    ffn_norm_gamma_ = Variable::make_leaf(CpuTensor::ones(Shape({hidden})), true, pfx + "ffn_norm");
    w_gate_ = Variable::make_leaf(CpuTensor::randn(Shape({ffn_dim, hidden}), base_seed + 5, 0.0F, kBaseStd),
                                  true, pfx + "w_gate");
    w_up_ = Variable::make_leaf(CpuTensor::randn(Shape({ffn_dim, hidden}), base_seed + 6, 0.0F, kBaseStd),
                                true, pfx + "w_up");
    w_down_ = Variable::make_leaf(CpuTensor::randn(Shape({hidden, ffn_dim}), base_seed + 7, 0.0F, res_std),
                                  true, pfx + "w_down");
}

VariablePtr TransformerBlock::forward_autograd(const VariablePtr& x,
                                               std::size_t start_pos,
                                               const std::vector<float>& cos_table,
                                               const std::vector<float>& sin_table) const {
    namespace ops = autograd::ops;
    const float eps = static_cast<float>(rms_norm_eps_);

    auto h_attn_in = ops::rmsnorm(x, attn_norm_gamma_, eps);
    auto attn_out = attention::CausalSelfAttention::forward_autograd(
        h_attn_in, wq_, wk_, wv_, wo_, attn_cfg_, start_pos, cos_table, sin_table);
    auto h = ops::add(x, attn_out);

    auto h_ffn_in = ops::rmsnorm(h, ffn_norm_gamma_, eps);
    auto gate = ops::silu(ops::linear(h_ffn_in, w_gate_));
    auto up = ops::linear(h_ffn_in, w_up_);
    auto ffn_out = ops::linear(ops::mul(gate, up), w_down_);
    return ops::add(h, ffn_out);
}

std::shared_ptr<CpuTensor> TransformerBlock::forward_inference(
    const CpuTensor& x,
    std::size_t start_pos,
    const std::vector<float>& cos_table,
    const std::vector<float>& sin_table,
    attention::KVCache* kv_cache,
    bool use_online_attention) const {
    const float eps = static_cast<float>(rms_norm_eps_);

    auto h_attn_in = ScalarCpuBackend::rmsnorm(x, *attn_norm_gamma_->data(), eps);
    auto attn_out = attention::CausalSelfAttention::forward_inference(
        *h_attn_in, *wq_->data(), *wk_->data(), *wv_->data(), *wo_->data(), attn_cfg_,
        layer_idx_, start_pos, cos_table, sin_table, kv_cache, use_online_attention);
    auto h = ScalarCpuBackend::add(x, *attn_out);

    auto h_ffn_in = ScalarCpuBackend::rmsnorm(*h, *ffn_norm_gamma_->data(), eps);
    auto gate = ScalarCpuBackend::silu(*ScalarCpuBackend::linear(*h_ffn_in, *w_gate_->data()));
    auto up = ScalarCpuBackend::linear(*h_ffn_in, *w_up_->data());
    auto swiglu = ScalarCpuBackend::mul(*gate, *up);
    auto ffn_out = ScalarCpuBackend::linear(*swiglu, *w_down_->data());
    return ScalarCpuBackend::add(*h, *ffn_out);
}

std::vector<VariablePtr> TransformerBlock::parameters() const {
    return {attn_norm_gamma_, wq_, wk_, wv_, wo_, ffn_norm_gamma_, w_gate_, w_up_, w_down_};
}

std::uint64_t TransformerBlock::parameter_count() const noexcept {
    std::uint64_t total = 0;
    for (const auto& p : parameters()) {
        total += p->data()->numel();
    }
    return total;
}

}  // namespace movin::neural
