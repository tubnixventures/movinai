#include "autograd/grad_check.hpp"
#include "autograd/ops.hpp"
#include "autograd/scalar_node.hpp"
#include "autograd/variable.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "tests/test_framework.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using movin::autograd::GradCheckResult;
using movin::autograd::NumericalGradChecker;
using movin::autograd::Variable;
using movin::autograd::VariablePtr;
using movin::tensor::CpuTensor;
using movin::tensor::Shape;
namespace ops = movin::autograd::ops;

namespace {

void expect_grad_check(const GradCheckResult& res) {
    if (!res.passed) {
        ::movin::test::fail("NumericalGradChecker::check", __FILE__, __LINE__, res.detail);
    }
}

bool near_f32(float a, float b, float tol = 1e-4F) {
    return std::fabs(a - b) <= tol;
}

}  // namespace

MOVIN_TEST(dag_diamond_accumulation_and_zero_grad) {
    // y = sum_all((x * x) + 3.0 * x) => dy/dx_i = 2*x_i + 3
    auto x = Variable::make_leaf(
        CpuTensor::from_vector(Shape({2, 2}), {1.0F, -2.0F, 0.5F, 3.0F}), true, "x");

    auto sq = ops::mul(x, x);
    auto lin = ops::scale(x, 3.0F);
    auto added = ops::add(sq, lin);
    auto loss = ops::sum_all(added);
    loss->backward();

    const auto g = x->grad()->span_f32();
    MOVIN_EXPECT_TRUE(near_f32(g[0], 5.0F));
    MOVIN_EXPECT_TRUE(near_f32(g[1], -1.0F));
    MOVIN_EXPECT_TRUE(near_f32(g[2], 4.0F));
    MOVIN_EXPECT_TRUE(near_f32(g[3], 9.0F));

    x->zero_grad();
    for (float v : x->grad()->span_f32()) {
        MOVIN_EXPECT_TRUE(v == 0.0F);
    }
}

MOVIN_TEST(retain_graph_behavior) {
    auto x = Variable::make_leaf(CpuTensor::from_vector(Shape({3}), {2.0F, -1.0F, 4.0F}), true);
    auto w = Variable::make_leaf(CpuTensor::from_vector(Shape({3}), {0.5F, 1.5F, -2.0F}), true);

    auto prod = ops::mul(x, w);
    auto loss = ops::sum_all(prod);

    // Retain graph on first backward so a second backward accumulates identically.
    loss->backward(true);
    MOVIN_EXPECT_TRUE(near_f32(x->grad()->span_f32()[0], 0.5F));
    MOVIN_EXPECT_TRUE(near_f32(w->grad()->span_f32()[2], 4.0F));

    loss->backward(false);
    MOVIN_EXPECT_TRUE(near_f32(x->grad()->span_f32()[0], 1.0F));
    MOVIN_EXPECT_TRUE(near_f32(w->grad()->span_f32()[2], 8.0F));

    // After retain_graph=false freed edges, calling backward again only sets loss grad, not leaves.
    x->zero_grad();
    loss->backward(false);
    MOVIN_EXPECT_TRUE(near_f32(x->grad()->span_f32()[0], 0.0F));
}

MOVIN_TEST(grad_check_broadcast_arithmetic) {
    auto a = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 101ULL, 0.0F, 0.8F), true, "a");
    auto b = Variable::make_leaf(
        CpuTensor::from_vector(Shape({1, 4}), {1.4F, -1.8F, 2.2F, 1.6F}), true, "b");
    auto w = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 102ULL, 0.0F, 0.7F), false, "w");

    auto res = NumericalGradChecker::check(
        [&w](const std::vector<VariablePtr>& ins) {
            auto diff = ops::sub(ins[0], ins[1]);
            auto prod = ops::mul(diff, ops::add(ins[0], ins[1]));
            auto quot = ops::div(prod, ins[1]);
            auto scaled = ops::scale(quot, 0.75F);
            return ops::sum_all(ops::mul(scaled, w));
        },
        {a, b}, 2e-3F, 1e-2F, 5e-4F);
    expect_grad_check(res);
}

MOVIN_TEST(grad_check_reductions_and_views) {
    auto x = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 201ULL, 0.2F, 0.7F), true, "x");
    auto mask = Variable::make_leaf(CpuTensor::randn(Shape({2, 4}), 202ULL, 0.0F, 0.8F), false);
    auto mask_kd = Variable::make_leaf(CpuTensor::randn(Shape({2, 1, 4}), 203ULL, 0.0F, 0.8F), false);

    auto res_sum = NumericalGradChecker::check(
        [&mask](const std::vector<VariablePtr>& ins) {
            auto s = ops::sum(ins[0], 1, false);
            return ops::sum_all(ops::mul(s, mask));
        },
        {x});
    expect_grad_check(res_sum);

    auto res_mean = NumericalGradChecker::check(
        [&mask_kd](const std::vector<VariablePtr>& ins) {
            auto m = ops::mean(ins[0], -2, true);
            return ops::sum_all(ops::mul(m, mask_kd));
        },
        {x});
    expect_grad_check(res_mean);

    auto w_view = Variable::make_leaf(CpuTensor::randn(Shape({4, 6}), 204ULL, 0.0F, 0.8F), false);
    auto res_view = NumericalGradChecker::check(
        [&w_view](const std::vector<VariablePtr>& ins) {
            auto r = ops::reshape(ins[0], Shape({6, 4}));
            auto t = ops::transpose(r, 0, 1);
            return ops::mean_all(ops::mul(t, w_view));
        },
        {x});
    expect_grad_check(res_view);
}

MOVIN_TEST(grad_check_matmul_2d_and_batched_broadcast) {
    // 2D matmul
    auto a2 = Variable::make_leaf(CpuTensor::randn(Shape({3, 5}), 301ULL, 0.0F, 0.6F), true, "a2");
    auto b2 = Variable::make_leaf(CpuTensor::randn(Shape({5, 4}), 302ULL, 0.0F, 0.6F), true, "b2");
    auto w2 = Variable::make_leaf(CpuTensor::randn(Shape({3, 4}), 303ULL, 0.0F, 0.7F), false);
    expect_grad_check(NumericalGradChecker::check(
        [&w2](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::matmul(ins[0], ins[1]), w2));
        },
        {a2, b2}));

    // 4D x 3D batched broadcasted matmul: [2, 3, 2, 4] @ [1, 4, 3] -> [2, 3, 2, 3]
    auto a4 = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 2, 4}), 304ULL, 0.0F, 0.5F), true, "a4");
    auto b3 = Variable::make_leaf(CpuTensor::randn(Shape({1, 4, 3}), 305ULL, 0.0F, 0.5F), true, "b3");
    auto w4 = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 2, 3}), 306ULL, 0.0F, 0.6F), false);
    expect_grad_check(NumericalGradChecker::check(
        [&w4](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::matmul(ins[0], ins[1]), w4));
        },
        {a4, b3}, 2e-3F, 1e-2F, 5e-4F));
}

MOVIN_TEST(grad_check_linear_with_and_without_bias) {
    auto x = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 401ULL, 0.0F, 0.6F), true, "x");
    auto weight = Variable::make_leaf(CpuTensor::randn(Shape({5, 4}), 402ULL, 0.0F, 0.6F), true, "W");
    auto bias = Variable::make_leaf(CpuTensor::randn(Shape({5}), 403ULL, 0.0F, 0.6F), true, "b");
    auto coeff = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 5}), 404ULL, 0.0F, 0.7F), false);

    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::linear(ins[0], ins[1], ins[2]), coeff));
        },
        {x, weight, bias}, 2e-3F, 1e-2F, 5e-4F));

    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::linear(ins[0], ins[1], nullptr), coeff));
        },
        {x, weight}, 2e-3F, 1e-2F, 5e-4F));
}

MOVIN_TEST(grad_check_silu_rmsnorm_and_softmax) {
    auto x = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 501ULL, 0.1F, 0.8F), true, "x");
    auto gamma = Variable::make_leaf(
        CpuTensor::from_vector(Shape({4}), {0.9F, 1.2F, 0.7F, 1.4F}), true, "gamma");
    auto coeff = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 502ULL, 0.0F, 0.8F), false);

    // SiLU
    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::silu(ins[0]), coeff));
        },
        {x}));

    // RMSNorm (checks both dx and dgamma)
    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::rmsnorm(ins[0], ins[1], 1e-5F), coeff));
        },
        {x, gamma}, 2e-3F, 1e-2F, 5e-4F));

    // Softmax along last axis (-1)
    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::softmax(ins[0], -1), coeff));
        },
        {x}));

    // Softmax along non-last axis (axis 1)
    expect_grad_check(NumericalGradChecker::check(
        [&coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::softmax(ins[0], 1), coeff));
        },
        {x}));
}

MOVIN_TEST(grad_check_cross_entropy_with_ignore_index) {
    auto logits = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 5}), 601ULL, 0.0F, 0.9F), true);
    auto targets = CpuTensor::from_u32_vector(Shape({2, 3}), {1U, 4U, 999U, 0U, 2U, 999U});

    expect_grad_check(NumericalGradChecker::check(
        [&targets](const std::vector<VariablePtr>& ins) {
            return ops::cross_entropy(ins[0], targets, 999U);
        },
        {logits}, 2e-3F, 1e-2F, 5e-4F));
}

MOVIN_TEST(grad_check_embedding_lookup_repeated_ids) {
    auto table = Variable::make_leaf(CpuTensor::randn(Shape({6, 4}), 701ULL, 0.0F, 0.7F), true);
    // Token ID 2 appears three times to verify additive gradient accumulation.
    auto ids = CpuTensor::from_u32_vector(Shape({2, 3}), {2U, 0U, 2U, 5U, 2U, 1U});
    auto coeff = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 4}), 702ULL, 0.0F, 0.8F), false);

    expect_grad_check(NumericalGradChecker::check(
        [&ids, &coeff](const std::vector<VariablePtr>& ins) {
            return ops::sum_all(ops::mul(ops::embedding_lookup(ins[0], ids), coeff));
        },
        {table}));
}

MOVIN_TEST(grad_check_rope) {
    constexpr std::size_t head_dim = 6;
    constexpr std::size_t max_seq = 8;
    std::vector<float> cos_table;
    std::vector<float> sin_table;
    movin::math::compute_rope_tables(head_dim, max_seq, 10000.0, 1.0, cos_table, sin_table);

    auto x = Variable::make_leaf(CpuTensor::randn(Shape({2, 3, 2, head_dim}), 801ULL, 0.0F, 0.8F), true);
    auto coeff = Variable::make_leaf(
        CpuTensor::randn(Shape({2, 3, 2, head_dim}), 802ULL, 0.0F, 0.8F), false);

    expect_grad_check(NumericalGradChecker::check(
        [&cos_table, &sin_table, &coeff](const std::vector<VariablePtr>& ins) {
            auto rot = ops::apply_rope(ins[0], 2, cos_table, sin_table);
            return ops::sum_all(ops::mul(rot, coeff));
        },
        {x}));
}

MOVIN_TEST(grad_check_mini_swiglu_residual_block) {
    // End-to-end differentiable composition:
    // h = rmsnorm(x, gamma)
    // ffn = linear(mul(silu(linear(h, w_gate)), linear(h, w_up)), w_down)
    // y = add(x, ffn)
    // loss = cross_entropy(linear(y, lm_head), targets)
    constexpr std::size_t B = 2;
    constexpr std::size_t T = 2;
    constexpr std::size_t D = 4;
    constexpr std::size_t F = 6;
    constexpr std::size_t V = 5;

    auto x = Variable::make_leaf(CpuTensor::randn(Shape({B, T, D}), 901ULL, 0.0F, 0.5F), true, "x");
    auto gamma = Variable::make_leaf(CpuTensor::from_vector(Shape({D}), {1.0F, 0.8F, 1.2F, 0.9F}),
                                     true, "gamma");
    auto w_gate = Variable::make_leaf(CpuTensor::randn(Shape({F, D}), 902ULL, 0.0F, 0.4F), true, "wg");
    auto w_up = Variable::make_leaf(CpuTensor::randn(Shape({F, D}), 903ULL, 0.0F, 0.4F), true, "wu");
    auto w_down = Variable::make_leaf(CpuTensor::randn(Shape({D, F}), 904ULL, 0.0F, 0.4F), true, "wd");
    auto lm_head = Variable::make_leaf(CpuTensor::randn(Shape({V, D}), 905ULL, 0.0F, 0.4F), true, "lm");
    auto targets = CpuTensor::from_u32_vector(Shape({B, T}), {3U, 1U, 4U, 0U});

    auto res = NumericalGradChecker::check(
        [&targets](const std::vector<VariablePtr>& ins) {
            auto h = ops::rmsnorm(ins[0], ins[1], 1e-5F);
            auto gate = ops::silu(ops::linear(h, ins[2]));
            auto up = ops::linear(h, ins[3]);
            auto ffn = ops::linear(ops::mul(gate, up), ins[4]);
            auto y = ops::add(ins[0], ffn);
            auto logits = ops::linear(y, ins[5]);
            return ops::cross_entropy(logits, targets);
        },
        {x, gamma, w_gate, w_up, w_down, lm_head}, 2e-3F, 1.5e-2F, 5e-4F);
    expect_grad_check(res);
}

MOVIN_TEST(scalar_node_dag_and_retain_graph) {
    using movin::autograd::ScalarNode;
    namespace sops = movin::autograd::scalar_ops;

    auto x = ScalarNode::make_leaf(3.0, true, "x");
    auto y = ScalarNode::make_leaf(2.0, true, "y");

    // f(x, y) = (x * y) + (x / y) -> df/dx = y + 1/y = 2.5, df/dy = x - x/y^2 = 2.25
    auto expr = sops::add(sops::mul(x, y), sops::div(x, y));
    expr->backward(true);
    MOVIN_EXPECT_TRUE(std::fabs(x->grad() - 2.5) < 1e-12);
    MOVIN_EXPECT_TRUE(std::fabs(y->grad() - 2.25) < 1e-12);

    // Repeat with retain_graph=true to ensure exact accumulation without intermediate double-counting
    expr->backward(false);
    MOVIN_EXPECT_TRUE(std::fabs(x->grad() - 5.0) < 1e-12);
    MOVIN_EXPECT_TRUE(std::fabs(y->grad() - 4.5) < 1e-12);
}

MOVIN_TEST(scalar_node_all_ops_finite_difference) {
    using movin::autograd::ScalarNode;
    using movin::autograd::ScalarPtr;
    namespace sops = movin::autograd::scalar_ops;

    auto a = ScalarNode::make_leaf(1.3, true, "a");
    auto b = ScalarNode::make_leaf(-0.7, true, "b");
    auto c = ScalarNode::make_leaf(2.1, true, "c");

    auto res = movin::autograd::check_scalar_grad(
        [](const std::vector<ScalarPtr>& ins) {
            auto p1 = sops::silu(sops::mul(ins[0], ins[1]));
            auto p2 = sops::tanh(sops::sub(ins[2], ins[0]));
            auto p3 = sops::log(sops::add(sops::exp(ins[1]), sops::pow_const(ins[2], 2.0)));
            auto p4 = sops::relu(sops::neg(sops::div(ins[1], ins[2])));
            return sops::add(sops::add(p1, p2), sops::sub(p3, p4));
        },
        {a, b, c});
    if (!res.passed) {
        ::movin::test::fail("check_scalar_grad", __FILE__, __LINE__, res.detail);
    }
}

int main() {
    return movin::test::run_all_tests();
}
