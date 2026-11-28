#include "neural/transformer_model.hpp"
#include "autograd/ops.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "tensor/scalar_backend.hpp"

#include <cmath>

namespace movin::neural {

using autograd::Variable;
using autograd::VariablePtr;
using tensor::CpuTensor;
using tensor::ScalarCpuBackend;
using tensor::Shape;

TransformerModel::TransformerModel(core::ModelConfig cfg,
                                   std::uint64_t seed,
                                   bool use_online_attention)
    : cfg_(std::move(cfg)), use_online_attention_(use_online_attention) {
    // Wrap ModelConfig into MovinConfig to run strict validator checks on geometry & RoPE
    core::MovinConfig wrapper{};
    wrapper.model = cfg_;
    wrapper.training.sequence_length = cfg_.max_context_length;
    wrapper.inference.context_length = cfg_.max_context_length;
    (void)core::ConfigValidator::validate(wrapper);

    const std::size_t V = cfg_.vocab_size;
    const std::size_t D = cfg_.hidden_dim;
    constexpr float kEmbedStd = 0.02F;

    tok_embeddings_ = Variable::make_leaf(
        CpuTensor::randn(Shape({V, D}), seed ^ 0xA5A5A5A5A5A5A5A5ULL, 0.0F, kEmbedStd),
        true, "tok_embeddings");

    layers_.reserve(cfg_.num_layers);
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        layers_.emplace_back(cfg_, l, seed);
    }

    final_norm_gamma_ = Variable::make_leaf(CpuTensor::ones(Shape({D})), true, "final_norm");

    if (cfg_.tie_embeddings) {
        lm_head_ = tok_embeddings_;
    } else {
        lm_head_ = Variable::make_leaf(
            CpuTensor::randn(Shape({V, D}), seed ^ 0x5A5A5A5A5A5A5A5AULL, 0.0F, kEmbedStd),
            true, "lm_head");
    }

    math::compute_rope_tables(cfg_.head_dim(),
                              cfg_.max_context_length,
                              cfg_.rope_theta,
                              cfg_.rope_scaling_factor,
                              cos_table_,
                              sin_table_);
}

std::uint64_t TransformerModel::parameter_count() const noexcept {
    std::uint64_t total = tok_embeddings_->data()->numel();
    for (const auto& layer : layers_) {
        total += layer.parameter_count();
    }
    total += final_norm_gamma_->data()->numel();
    if (!cfg_.tie_embeddings) {
        total += lm_head_->data()->numel();
    }
    return total;
}

std::vector<VariablePtr> TransformerModel::autograd_parameters() const {
    std::vector<VariablePtr> params;
    params.push_back(tok_embeddings_);
    for (const auto& layer : layers_) {
        const auto lp = layer.parameters();
        params.insert(params.end(), lp.begin(), lp.end());
    }
    params.push_back(final_norm_gamma_);
    if (!cfg_.tie_embeddings) {
        params.push_back(lm_head_);
    }
    return params;
}

std::vector<std::shared_ptr<tensor::ITensor>> TransformerModel::parameters() {
    std::vector<std::shared_ptr<tensor::ITensor>> out;
    const auto ap = autograd_parameters();
    out.reserve(ap.size());
    for (const auto& p : ap) {
        out.push_back(p->data());
    }
    return out;
}

std::unique_ptr<attention::KVCache> TransformerModel::create_kv_cache() const {
    return std::make_unique<attention::KVCache>(
        cfg_.num_layers, cfg_.effective_kv_heads(), cfg_.head_dim(), cfg_.max_context_length);
}

ModelForwardOutput TransformerModel::forward(const std::vector<std::uint32_t>& input_tokens,
                                             std::uint32_t batch_size,
                                             std::uint32_t seq_len,
                                             IKVCache* kv_cache) {
    if (batch_size == 0 || seq_len == 0 ||
        input_tokens.size() != static_cast<std::size_t>(batch_size) * seq_len) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "TransformerModel::forward invalid batch/seq_len or token count");
    }

    attention::KVCache* concrete_kv = nullptr;
    std::size_t start_pos = 0;
    if (kv_cache != nullptr) {
        concrete_kv = dynamic_cast<attention::KVCache*>(kv_cache);
        if (concrete_kv == nullptr) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "TransformerModel::forward received incompatible IKVCache");
        }
        if (batch_size != 1) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "KVCache inference requires batch_size == 1");
        }
        start_pos = concrete_kv->current_length();
    }

    if (start_pos + seq_len > cfg_.max_context_length) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Sequence length exceeds max_context_length");
    }

    auto token_ids = CpuTensor::from_u32_vector(Shape({batch_size, seq_len}), input_tokens);
    auto h = ScalarCpuBackend::embedding_lookup(*tok_embeddings_->data(), *token_ids);

    for (const auto& layer : layers_) {
        h = layer.forward_inference(
            *h, start_pos, cos_table_, sin_table_, concrete_kv, use_online_attention_);
    }

    if (concrete_kv != nullptr) {
        concrete_kv->advance(seq_len);
    }

    h = ScalarCpuBackend::rmsnorm(
        *h, *final_norm_gamma_->data(), static_cast<float>(cfg_.rms_norm_eps));
    auto logits = ScalarCpuBackend::linear(*h, *lm_head_->data());
    return ModelForwardOutput{std::move(logits)};
}

VariablePtr TransformerModel::forward_autograd(const std::shared_ptr<CpuTensor>& token_ids) const {
    if (!token_ids || token_ids->rank() != 2 || token_ids->dtype() != core::DType::UINT32) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "forward_autograd expects UINT32 [B, T] token_ids tensor");
    }
    const std::size_t T = token_ids->dim(1);
    if (T == 0 || T > cfg_.max_context_length) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "forward_autograd sequence length out of range");
    }

    auto h = autograd::ops::embedding_lookup(tok_embeddings_, token_ids);
    for (const auto& layer : layers_) {
        h = layer.forward_autograd(h, 0, cos_table_, sin_table_);
    }
    h = autograd::ops::rmsnorm(h, final_norm_gamma_, static_cast<float>(cfg_.rms_norm_eps));
    return autograd::ops::linear(h, lm_head_);
}

VariablePtr TransformerModel::forward_autograd(const std::vector<std::uint32_t>& input_tokens,
                                               std::uint32_t batch_size,
                                               std::uint32_t seq_len) const {
    if (batch_size == 0 || seq_len == 0 ||
        input_tokens.size() != static_cast<std::size_t>(batch_size) * seq_len) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "forward_autograd invalid token count");
    }
    auto ids = CpuTensor::from_u32_vector(Shape({batch_size, seq_len}), input_tokens);
    return forward_autograd(ids);
}

}  // namespace movin::neural
