#include "math/scalar_math.hpp"
#include "tensor/cpu_tensor.hpp"
#include "tensor/scalar_backend.hpp"
#include "tests/test_framework.hpp"

#include <cmath>
#include <vector>

using namespace movin;
using namespace movin::tensor;

namespace {

bool approx_eq(float a, float b, float tol = 1e-5F) {
    return std::fabs(a - b) <= tol;
}

}  // namespace

MOVIN_TEST(CpuTensorViewsTransposeSliceAndDeterministicSeed) {
    auto t1 = CpuTensor::randn(Shape({2, 3, 4}), 12345ULL);
    auto t2 = CpuTensor::randn(Shape({2, 3, 4}), 12345ULL);
    for (std::size_t i = 0; i < t1->numel(); ++i) {
        MOVIN_EXPECT_EQ(t1->span_f32()[i], t2->span_f32()[i]);
    }

    auto m = CpuTensor::from_vector(Shape({2, 3}), {1, 2, 3, 4, 5, 6});
    auto mt = m->transpose(0, 1);
    MOVIN_EXPECT_TRUE(!mt->is_contiguous());
    MOVIN_EXPECT_EQ(mt->dim(0), 3ULL);
    MOVIN_EXPECT_EQ(mt->dim(1), 2ULL);
    MOVIN_EXPECT_EQ(mt->at_f32({{1, 0}}), 2.0F);
    MOVIN_EXPECT_EQ(mt->at_f32({{2, 1}}), 6.0F);

    auto mt_c = mt->contiguous();
    MOVIN_EXPECT_TRUE(mt_c->is_contiguous());
    MOVIN_EXPECT_EQ(mt_c->at_f32({{2, 1}}), 6.0F);

    auto sl = m->slice(1, 1, 3);  // [[2, 3], [5, 6]]
    MOVIN_EXPECT_EQ(sl->dim(0), 2ULL);
    MOVIN_EXPECT_EQ(sl->dim(1), 2ULL);
    MOVIN_EXPECT_EQ(sl->at_f32({{0, 0}}), 2.0F);
    MOVIN_EXPECT_EQ(sl->at_f32({{1, 1}}), 6.0F);
}

MOVIN_TEST(ScalarBackendBroadcastingAndBatchedMatmul) {
    auto a = CpuTensor::from_vector(Shape({2, 3}), {1, 2, 3, 4, 5, 6});
    auto b = CpuTensor::from_vector(Shape({1, 3}), {10, 20, 30});
    auto sum_ab = ScalarCpuBackend::add(*a, *b);
    MOVIN_EXPECT_EQ(sum_ab->shape(), Shape({2, 3}));
    MOVIN_EXPECT_EQ(sum_ab->at_f32({{0, 0}}), 11.0F);
    MOVIN_EXPECT_EQ(sum_ab->at_f32({{1, 2}}), 36.0F);

    // Batched matmul: [2, 2, 3] x [1, 3, 2] -> [2, 2, 2]
    auto ba = CpuTensor::from_vector(Shape({2, 2, 3}),
                                     {1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 1, 0});
    auto bb = CpuTensor::from_vector(Shape({1, 3, 2}), {7, 8, 9, 10, 11, 12});
    auto bc = ScalarCpuBackend::matmul(*ba, *bb);
    MOVIN_EXPECT_EQ(bc->shape(), Shape({2, 2, 2}));
    MOVIN_EXPECT_TRUE(approx_eq(bc->at_f32({{0, 0, 0}}), 58.0F));
    MOVIN_EXPECT_TRUE(approx_eq(bc->at_f32({{0, 1, 1}}), 154.0F));
    MOVIN_EXPECT_TRUE(approx_eq(bc->at_f32({{1, 0, 0}}), 7.0F));
    MOVIN_EXPECT_TRUE(approx_eq(bc->at_f32({{1, 1, 1}}), 10.0F));

    // Axis reductions
    auto row_sum = ScalarCpuBackend::sum(*a, -1, true);
    MOVIN_EXPECT_EQ(row_sum->shape(), Shape({2, 1}));
    MOVIN_EXPECT_TRUE(approx_eq(row_sum->at_f32({{0, 0}}), 6.0F));
    MOVIN_EXPECT_TRUE(approx_eq(row_sum->at_f32({{1, 0}}), 15.0F));
}

MOVIN_TEST(ScalarBackendNeuralPrimitivesAndEmbeddingLookup) {
    auto table = CpuTensor::from_vector(Shape({4, 2}), {10, 11, 20, 21, 30, 31, 40, 41});
    auto ids = CpuTensor::from_u32_vector(Shape({1, 3}), {3U, 0U, 2U});
    auto emb = ScalarCpuBackend::embedding_lookup(*table, *ids);
    MOVIN_EXPECT_EQ(emb->shape(), Shape({1, 3, 2}));
    MOVIN_EXPECT_EQ(emb->at_f32({{0, 0, 0}}), 40.0F);
    MOVIN_EXPECT_EQ(emb->at_f32({{0, 1, 1}}), 11.0F);
    MOVIN_EXPECT_EQ(emb->at_f32({{0, 2, 0}}), 30.0F);

    // Linear + SiLU + RMSNorm + Softmax + CrossEntropy
    auto x = CpuTensor::from_vector(Shape({2, 2}), {1.0F, -1.0F, 2.0F, 0.5F});
    auto w = CpuTensor::from_vector(Shape({3, 2}), {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F});
    auto bias = CpuTensor::from_vector(Shape({3}), {0.5F, -0.5F, 0.0F});
    auto lin = ScalarCpuBackend::linear(*x, *w, bias.get());
    MOVIN_EXPECT_EQ(lin->shape(), Shape({2, 3}));
    MOVIN_EXPECT_TRUE(approx_eq(lin->at_f32({{0, 0}}), 1.5F));
    MOVIN_EXPECT_TRUE(approx_eq(lin->at_f32({{0, 1}}), -1.5F));
    MOVIN_EXPECT_TRUE(approx_eq(lin->at_f32({{0, 2}}), 0.0F));

    auto probs = ScalarCpuBackend::softmax(*lin, -1);
    MOVIN_EXPECT_TRUE(approx_eq(
        probs->at_f32({{0, 0}}) + probs->at_f32({{0, 1}}) + probs->at_f32({{0, 2}}),
        1.0F, 1e-5F));

    auto targets = CpuTensor::from_u32_vector(Shape({2}), {0U, 2U});
    const float loss = ScalarCpuBackend::cross_entropy(*lin, *targets);
    MOVIN_EXPECT_TRUE(std::isfinite(loss) && loss > 0.0F);

    // RoPE on [B=1, T=2, H=2, D=4] preserves per-head L2 norm
    std::vector<float> cos_t, sin_t;
    math::compute_rope_tables(4, 8, 10000.0, 1.0, cos_t, sin_t);
    auto q = CpuTensor::randn(Shape({1, 2, 2, 4}), 77ULL);
    const float before = math::l2_norm(q->span_f32());
    ScalarCpuBackend::apply_rope_inplace(*q, 3, cos_t, sin_t);
    const float after = math::l2_norm(q->span_f32());
    MOVIN_EXPECT_TRUE(approx_eq(before, after, 1e-4F));
}

int main() {
    return movin::test::run_all_tests();
}
