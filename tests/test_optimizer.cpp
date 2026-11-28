#include "autograd/ops.hpp"
#include "neural/transformer_model.hpp"
#include "optimizer/adamw.hpp"
#include "optimizer/lr_scheduler.hpp"
#include "tests/test_framework.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <vector>

using movin::autograd::Variable;
using movin::core::ModelConfig;
using movin::neural::TransformerModel;
using movin::optimizer::AdamWConfig;
using movin::optimizer::AdamWOptimizer;
using movin::optimizer::CosineWarmupScheduler;
using movin::optimizer::clip_grad_norm;
using movin::optimizer::compute_global_grad_norm;
using movin::optimizer::has_non_finite_grad;
using movin::optimizer::scale_gradients;
using movin::tensor::CpuTensor;
using movin::tensor::Shape;

namespace {

bool near_d(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

bool near_f(float a, float b, float tol = 1e-6F) {
    return std::fabs(a - b) <= tol;
}

}  // namespace

MOVIN_TEST(cosine_warmup_scheduler_exact_curve) {
    CosineWarmupScheduler sched(1e-3, 1e-4, 10, 110);
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(0), 0.0));
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(5), 5e-4));
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(10), 1e-3));
    // Midpoint of cosine decay (step 60 = 10 + 50/100): (max + min) / 2 = 5.5e-4
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(60), 5.5e-4));
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(110), 1e-4));
    MOVIN_EXPECT_TRUE(near_d(sched.get_lr(250), 1e-4));

    CosineWarmupScheduler no_warmup(1e-3, 1e-4, 0, 100);
    MOVIN_EXPECT_TRUE(near_d(no_warmup.get_lr(0), 1e-3));
    MOVIN_EXPECT_TRUE(near_d(no_warmup.get_lr(100), 1e-4));
}

MOVIN_TEST(global_grad_norm_clipping_and_scaling) {
    auto p1 = Variable::make_leaf(CpuTensor::from_vector(Shape({2}), {1.0F, 2.0F}), true);
    auto p2 = Variable::make_leaf(CpuTensor::from_vector(Shape({1, 2}), {3.0F, 4.0F}), true);

    p1->accumulate_grad(*CpuTensor::from_vector(Shape({2}), {3.0F, 0.0F}));
    p2->accumulate_grad(*CpuTensor::from_vector(Shape({1, 2}), {0.0F, 4.0F}));

    MOVIN_EXPECT_TRUE(!has_non_finite_grad({p1, p2}));
    MOVIN_EXPECT_TRUE(near_d(compute_global_grad_norm({p1, p2}), 5.0, 1e-6));

    // Clip to norm 2.0 -> returns pre-clip norm 5.0, scales by 0.4 -> [1.2, 0] and [0, 1.6]
    const double pre_norm = clip_grad_norm({p1, p2}, 2.0);
    MOVIN_EXPECT_TRUE(near_d(pre_norm, 5.0, 1e-6));
    MOVIN_EXPECT_TRUE(near_f(p1->grad()->span_f32()[0], 1.2F));
    MOVIN_EXPECT_TRUE(near_f(p2->grad()->span_f32()[1], 1.6F));
    MOVIN_EXPECT_TRUE(near_d(compute_global_grad_norm({p1, p2}), 2.0, 1e-5));

    scale_gradients({p1, p2}, 0.5F);
    MOVIN_EXPECT_TRUE(near_f(p1->grad()->span_f32()[0], 0.6F));

    p1->accumulate_grad(
        *CpuTensor::from_vector(Shape({2}), {std::numeric_limits<float>::quiet_NaN(), 0.0F}));
    MOVIN_EXPECT_TRUE(has_non_finite_grad({p1, p2}));
}

MOVIN_TEST(adamw_exact_formula_and_1d_vs_2d_weight_decay) {
    // 2D matrix gets decoupled weight decay; 1D RMSNorm gamma does not.
    auto w2d = Variable::make_leaf(CpuTensor::from_vector(Shape({1, 2}), {2.0F, -1.0F}), true);
    auto g1d = Variable::make_leaf(CpuTensor::from_vector(Shape({2}), {2.0F, 3.0F}), true);

    AdamWConfig cfg;
    cfg.learning_rate = 0.1;
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.95;
    cfg.eps = 1e-8;
    cfg.weight_decay = 0.1;

    AdamWOptimizer opt({w2d, g1d, w2d}, cfg);  // Pass duplicate pointer to verify deduplication
    MOVIN_EXPECT_EQ(opt.param_count(), std::size_t{2});

    // Zero gradient step -> only 2D weight decays: 2.0 * (1 - 0.1 * 0.1) = 1.98F
    w2d->accumulate_grad(*CpuTensor::zeros(Shape({1, 2})));
    g1d->accumulate_grad(*CpuTensor::zeros(Shape({2})));
    opt.step();

    MOVIN_EXPECT_TRUE(near_f(w2d->data()->span_f32()[0], 1.98F, 1e-5F));
    MOVIN_EXPECT_TRUE(near_f(w2d->data()->span_f32()[1], -0.99F, 1e-5F));
    MOVIN_EXPECT_TRUE(near_f(g1d->data()->span_f32()[0], 2.0F, 1e-6F));
    MOVIN_EXPECT_TRUE(near_f(g1d->data()->span_f32()[1], 3.0F, 1e-6F));

    // Non-zero gradient on g1d matches analytical FP64 AdamW step at t=2
    opt.zero_grad();
    g1d->accumulate_grad(*CpuTensor::from_vector(Shape({2}), {1.5F, -0.5F}));
    opt.step(0.05);

    const double m = (1.0 - 0.9) * 1.5;
    const double v = (1.0 - 0.95) * (1.5 * 1.5);
    const double m_hat = m / (1.0 - std::pow(0.9, 2.0));
    const double v_hat = v / (1.0 - std::pow(0.95, 2.0));
    const double expected_g0 = 2.0 - 0.05 * (m_hat / (std::sqrt(v_hat) + 1e-8));
    MOVIN_EXPECT_TRUE(near_f(g1d->data()->span_f32()[0], static_cast<float>(expected_g0), 1e-5F));
}

MOVIN_TEST(adamw_state_save_load_resume_equivalence) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_opt_state";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path state_path = tmp / "adamw.bin";

    auto make_param = []() {
        return Variable::make_leaf(CpuTensor::from_vector(Shape({2, 2}), {0.4F, -0.8F, 1.2F, -0.3F}),
                                   true);
    };
    auto p_full = make_param();
    auto p_resumed = make_param();

    AdamWConfig cfg;
    cfg.learning_rate = 1e-2;
    AdamWOptimizer opt_full({p_full}, cfg);
    AdamWOptimizer opt_part({p_resumed}, cfg);

    auto apply_synth_grad = [](const movin::autograd::VariablePtr& p, int step) {
        p->zero_grad();
        const float s = 0.1F * static_cast<float>(step + 1);
        p->accumulate_grad(*CpuTensor::from_vector(Shape({2, 2}), {s, -2.0F * s, 0.5F * s, 1.5F * s}));
    };

    for (int i = 0; i < 4; ++i) {
        apply_synth_grad(p_full, i);
        opt_full.step();

        apply_synth_grad(p_resumed, i);
        opt_part.step();
    }
    MOVIN_EXPECT_TRUE(opt_part.save_state(state_path.string()).ok());

    AdamWOptimizer opt_reloaded({p_resumed}, cfg);
    MOVIN_EXPECT_TRUE(opt_reloaded.load_state(state_path.string()).ok());
    MOVIN_EXPECT_EQ(opt_reloaded.step_count(), std::uint64_t{4});

    for (int i = 4; i < 8; ++i) {
        apply_synth_grad(p_full, i);
        opt_full.step();

        apply_synth_grad(p_resumed, i);
        opt_reloaded.step();
    }

    const auto a = p_full->data()->span_f32();
    const auto b = p_resumed->data()->span_f32();
    for (std::size_t i = 0; i < a.size(); ++i) {
        MOVIN_EXPECT_TRUE(near_f(a[i], b[i], 1e-7F));
    }

    fs::remove_all(tmp);
}

MOVIN_TEST(real_transformer_training_loss_converges) {
    ModelConfig mcfg{};
    mcfg.name = "movin-tiny-opt-test";
    mcfg.vocab_size = 32;
    mcfg.hidden_dim = 16;
    mcfg.num_layers = 2;
    mcfg.num_heads = 2;
    mcfg.num_kv_heads = 1;
    mcfg.intermediate_dim = 32;
    mcfg.max_context_length = 16;
    mcfg.tie_embeddings = true;

    // Test direct training over a small synthetic next-token sequence (bypassing 256-vocab check
    // on ConfigValidator? Wait: ConfigValidator checks vocab_size >= 256! So use vocab_size = 256).
    mcfg.vocab_size = 256;

    TransformerModel model(mcfg, 77ULL, false);
    AdamWConfig ocfg;
    ocfg.learning_rate = 3e-2;
    ocfg.weight_decay = 0.01;
    AdamWOptimizer opt(model.autograd_parameters(), ocfg);
    CosineWarmupScheduler sched(3e-2, 3e-3, 5, 50);

    auto inputs = CpuTensor::from_u32_vector(Shape({1, 6}), {10U, 20U, 30U, 40U, 50U, 60U});
    auto targets = CpuTensor::from_u32_vector(Shape({1, 6}), {20U, 30U, 40U, 50U, 60U, 70U});

    double first_loss = 0.0;
    double final_loss = 0.0;
    for (std::uint64_t step = 1; step <= 45; ++step) {
        opt.zero_grad();
        auto logits = model.forward_autograd(inputs);
        auto loss = movin::autograd::ops::cross_entropy(logits, targets);
        const double lval = static_cast<double>(loss->data()->span_f32()[0]);
        if (step == 1) first_loss = lval;
        final_loss = lval;

        loss->backward(false);
        (void)clip_grad_norm(model.autograd_parameters(), 1.0);
        opt.step(sched.get_lr(step));
    }

    MOVIN_EXPECT_TRUE(first_loss > 4.5);   // ~ln(256) = 5.54
    MOVIN_EXPECT_TRUE(final_loss < 0.25);  // genuinely learned via gradient descent

    // Check greedy argmax matches exact targets on all 6 positions
    auto eval_out = model.forward({10U, 20U, 30U, 40U, 50U, 60U}, 1, 6);
    const auto& ltensor = dynamic_cast<const CpuTensor&>(*eval_out.logits);
    const auto ls = ltensor.span_f32();
    const auto ts = targets->span_u32();
    for (std::size_t t = 0; t < 6; ++t) {
        std::uint32_t best_id = 0;
        float best_val = ls[t * 256];
        for (std::uint32_t v = 1; v < 256; ++v) {
            if (ls[t * 256 + v] > best_val) {
                best_val = ls[t * 256 + v];
                best_id = v;
            }
        }
        MOVIN_EXPECT_EQ(best_id, ts[t]);
    }
}

int main() {
    return movin::test::run_all_tests();
}
