#include "attention/causal_attention.hpp"
#include "attention/kv_cache.hpp"
#include "autograd/grad_check.hpp"
#include "autograd/ops.hpp"
#include "core/config.hpp"
#include "tests/test_framework.hpp"
#include "neural/transformer_model.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

using movin::attention::KVCache;
using movin::autograd::NumericalGradChecker;
using movin::autograd::VariablePtr;
using movin::core::ConfigLoader;
using movin::core::ModelConfig;
using movin::core::ResourceEstimator;
using movin::neural::TransformerModel;
using movin::tensor::CpuTensor;
using movin::tensor::Shape;

namespace {

float max_abs_diff(const CpuTensor& a, const CpuTensor& b) {
    MOVIN_EXPECT_EQ(a.shape(), b.shape());
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    const auto as = ac->span_f32();
    const auto bs = bc->span_f32();
    float m = 0.0F;
    for (std::size_t i = 0; i < as.size(); ++i) {
        const float d = std::fabs(as[i] - bs[i]);
        if (d > m) m = d;
    }
    return m;
}

ModelConfig make_small_gqa_config(bool tie_embeddings = true) {
    ModelConfig cfg{};
    cfg.name = "movin-test-gqa";
    cfg.vocab_size = 320;
    cfg.hidden_dim = 48;
    cfg.num_layers = 2;
    cfg.num_heads = 6;
    cfg.num_kv_heads = 2;  // 3:1 GQA, head_dim = 8
    cfg.intermediate_dim = 96;
    cfg.max_context_length = 32;
    cfg.tie_embeddings = tie_embeddings;
    cfg.rms_norm_eps = 1e-5;
    cfg.rope_theta = 10000.0;
    cfg.rope_scaling_factor = 1.0;
    return cfg;
}

}  // namespace

MOVIN_TEST(parameter_count_parity_with_estimator) {
    const std::string cfg_path = std::string(MOVIN_SOURCE_DIR) + "/configs/movin_tiny.json";
    const auto cfg = ConfigLoader::load_from_file(cfg_path);
    const auto est = ResourceEstimator::estimate(cfg);

    TransformerModel model(cfg.model, 42ULL);
    MOVIN_EXPECT_EQ(model.parameter_count(), est.total_parameters);
    MOVIN_EXPECT_EQ(model.parameter_count(), 1877120ULL);
    // 1 tok_embeddings + 4 layers * 9 tensors + 1 final_norm = 38 unique tensors (tied lm_head)
    MOVIN_EXPECT_EQ(model.parameters().size(), std::size_t{38});

    auto untied_cfg = cfg;
    untied_cfg.model.tie_embeddings = false;
    const auto untied_est = ResourceEstimator::estimate(untied_cfg);
    TransformerModel untied_model(untied_cfg.model, 42ULL);
    MOVIN_EXPECT_EQ(untied_model.parameter_count(), untied_est.total_parameters);
    MOVIN_EXPECT_EQ(untied_model.parameters().size(), std::size_t{39});
}

MOVIN_TEST(online_attention_matches_standard_and_autograd_gqa) {
    auto cfg = make_small_gqa_config(true);
    TransformerModel model(cfg, 123ULL, false);

    const std::vector<std::uint32_t> tokens = {
        5, 19, 102, 240, 17, 88, 301, 42, 9,
        11, 29, 77, 150, 211, 6, 99, 180, 44};

    model.set_online_attention(false);
    auto out_std = model.forward(tokens, 2, 9, nullptr);

    model.set_online_attention(true);
    auto out_online = model.forward(tokens, 2, 9, nullptr);

    auto out_auto = model.forward_autograd(tokens, 2, 9);

    const auto& t_std = dynamic_cast<const CpuTensor&>(*out_std.logits);
    const auto& t_online = dynamic_cast<const CpuTensor&>(*out_online.logits);
    const auto& t_auto = *out_auto->data();

    MOVIN_EXPECT_EQ(t_std.shape(), Shape({2, 9, 320}));
    MOVIN_EXPECT_TRUE(max_abs_diff(t_std, t_online) < 1e-5F);
    MOVIN_EXPECT_TRUE(max_abs_diff(t_std, t_auto) < 1e-5F);
}

MOVIN_TEST(causal_invariance_future_tokens_do_not_affect_past) {
    auto cfg = make_small_gqa_config(false);
    TransformerModel model(cfg, 777ULL, true);

    const std::vector<std::uint32_t> seq_a = {10, 20, 30, 40, 50};
    const std::vector<std::uint32_t> seq_b = {10, 20, 30, 299, 315};

    auto out_a = model.forward(seq_a, 1, 5);
    auto out_b = model.forward(seq_b, 1, 5);

    const auto& la = dynamic_cast<const CpuTensor&>(*out_a.logits);
    const auto& lb = dynamic_cast<const CpuTensor&>(*out_b.logits);

    // Logits at prefix positions [0, 1, 2] must be invariant to tokens at positions [3, 4]
    auto pa = la.slice(1, 0, 3);
    auto pb = lb.slice(1, 0, 3);
    MOVIN_EXPECT_TRUE(max_abs_diff(*pa, *pb) < 1e-6F);
}

MOVIN_TEST(kv_cache_incremental_decoding_matches_full_forward) {
    auto cfg = make_small_gqa_config(true);
    TransformerModel model(cfg, 999ULL, true);

    const std::vector<std::uint32_t> full_seq = {11, 22, 33, 44, 55, 66, 77};
    auto full_out = model.forward(full_seq, 1, 7, nullptr);
    const auto& full_logits = dynamic_cast<const CpuTensor&>(*full_out.logits);

    auto kv = model.create_kv_cache();
    MOVIN_EXPECT_EQ(kv->current_length(), std::uint32_t{0});

    // 1. Prefill first 4 tokens
    auto prefill_out = model.forward({11, 22, 33, 44}, 1, 4, kv.get());
    MOVIN_EXPECT_EQ(kv->current_length(), std::uint32_t{4});
    const auto& pre_logits = dynamic_cast<const CpuTensor&>(*prefill_out.logits);
    MOVIN_EXPECT_TRUE(max_abs_diff(pre_logits, *full_logits.slice(1, 0, 4)) < 1e-5F);

    // 2. Decode next 3 tokens one by one
    const std::vector<std::uint32_t> step_tokens = {55, 66, 77};
    for (std::size_t idx = 0; idx < step_tokens.size(); ++idx) {
        auto step_out = model.forward({step_tokens[idx]}, 1, 1, kv.get());
        MOVIN_EXPECT_EQ(kv->current_length(), static_cast<std::uint32_t>(5 + idx));
        const auto& step_logits = dynamic_cast<const CpuTensor&>(*step_out.logits);
        auto ref_slice = full_logits.slice(1, 4 + idx, 5 + idx);
        MOVIN_EXPECT_TRUE(max_abs_diff(step_logits, *ref_slice) < 1e-5F);
    }

    // 3. Truncate back to length 4 and re-decode position 4
    kv->truncate(4);
    MOVIN_EXPECT_EQ(kv->current_length(), std::uint32_t{4});
    auto re_step = model.forward({55}, 1, 1, kv.get());
    MOVIN_EXPECT_TRUE(max_abs_diff(dynamic_cast<const CpuTensor&>(*re_step.logits),
                                   *full_logits.slice(1, 4, 5)) < 1e-5F);
}

MOVIN_TEST(kv_cache_prefix_save_and_load_integrity) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_kv_prefix";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path kv_path = tmp / "system_prefix.mvkv";

    auto cfg = make_small_gqa_config(true);
    TransformerModel model(cfg, 31415ULL, true);

    const std::vector<std::uint32_t> full_seq = {3, 14, 15, 92, 65};
    auto full_out = model.forward(full_seq, 1, 5, nullptr);
    const auto& full_logits = dynamic_cast<const CpuTensor&>(*full_out.logits);

    constexpr std::uint64_t kHash = 0xCAFEBABE12345678ULL;
    {
        auto kv = model.create_kv_cache();
        (void)model.forward({3, 14, 15, 92}, 1, 4, kv.get());
        MOVIN_EXPECT_TRUE(kv->save_prefix(kv_path.string(), kHash).ok());
    }

    auto kv_loaded = model.create_kv_cache();
    MOVIN_EXPECT_TRUE(!kv_loaded->load_prefix(kv_path.string(), kHash + 1).ok());
    MOVIN_EXPECT_TRUE(kv_loaded->load_prefix(kv_path.string(), kHash).ok());
    MOVIN_EXPECT_EQ(kv_loaded->current_length(), std::uint32_t{4});

    auto step_out = model.forward({65}, 1, 1, kv_loaded.get());
    MOVIN_EXPECT_TRUE(max_abs_diff(dynamic_cast<const CpuTensor&>(*step_out.logits),
                                   *full_logits.slice(1, 4, 5)) < 1e-5F);

    fs::remove_all(tmp);
}

MOVIN_TEST(end_to_end_transformer_grad_check) {
    ModelConfig cfg{};
    cfg.name = "movin-micro-gradcheck";
    cfg.vocab_size = 260;
    cfg.hidden_dim = 8;
    cfg.num_layers = 2;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;  // 2:1 GQA, head_dim = 4
    cfg.intermediate_dim = 12;
    cfg.max_context_length = 8;
    cfg.tie_embeddings = false;

    TransformerModel model(cfg, 2026ULL, false);
    const auto params = model.autograd_parameters();

    auto ids = CpuTensor::from_u32_vector(Shape({1, 3}), {10U, 42U, 77U});
    auto targets = CpuTensor::from_u32_vector(Shape({1, 3}), {42U, 77U, 15U});

    // Check gradients on normalization weights, Wq, Wk, W_gate, and final_norm (plus full backward)
    std::vector<VariablePtr> subset_to_check;
    // Layer 0 attn_norm (idx 1), wq (idx 2), wk (idx 3), w_gate (idx 7), final_norm (idx 19)
    subset_to_check.push_back(params[1]);
    subset_to_check.push_back(params[2]);
    subset_to_check.push_back(params[3]);
    subset_to_check.push_back(params[7]);
    subset_to_check.push_back(params[params.size() - 2]);

    auto res = NumericalGradChecker::check(
        [&model, &ids, &targets](const std::vector<VariablePtr>&) {
            auto logits = model.forward_autograd(ids);
            return movin::autograd::ops::cross_entropy(logits, targets);
        },
        subset_to_check, 2e-3F, 2e-2F, 2e-4F);
    if (!res.passed) {
        ::movin::test::fail("Transformer NumericalGradChecker", __FILE__, __LINE__, res.detail);
    }
}

int main() {
    return movin::test::run_all_tests();
}
