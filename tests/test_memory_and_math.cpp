#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "memory/aligned_allocator.hpp"
#include "tests/test_framework.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace movin;

namespace {

bool approx_eq(float a, float b, float tol = 1e-5F) {
    return std::fabs(a - b) <= tol;
}

}  // namespace

MOVIN_TEST(AlignedAllocatorEnforces64ByteAlignmentAndBudgetTracking) {
    auto& tracker = memory::MemoryBudgetTracker::instance();
    const std::uint64_t baseline = tracker.current_bytes();
    tracker.set_limit_bytes(baseline + 4096ULL);

    {
        memory::AlignedBuffer buf(1024, memory::kCacheLineBytes, true);
        MOVIN_EXPECT_TRUE(buf.data() != nullptr);
        MOVIN_EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buf.data()) % 64ULL, 0ULL);
        MOVIN_EXPECT_EQ(tracker.current_bytes(), baseline + 1024ULL);

        // Zero-initialized check
        const auto* bytes = buf.as<std::uint8_t>();
        for (std::size_t i = 0; i < 1024; ++i) {
            MOVIN_EXPECT_EQ(bytes[i], static_cast<std::uint8_t>(0));
        }

        // Exceeding RAM budget throws OutOfMemory
        MOVIN_EXPECT_THROW((void)memory::AlignedBuffer(8192), core::MovinException);
    }

    // RAII deallocation restores tracker
    MOVIN_EXPECT_EQ(tracker.current_bytes(), baseline);
    tracker.set_limit_bytes(0);
}

MOVIN_TEST(ScalarMathVectorAndGemmIdentities) {
    const std::vector<float> a = {1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> b = {5.0F, 6.0F, 7.0F, 8.0F};
    std::vector<float> out(4, 0.0F);

    math::vec_add(a, b, out);
    MOVIN_EXPECT_TRUE(approx_eq(out[0], 6.0F) && approx_eq(out[3], 12.0F));
    MOVIN_EXPECT_TRUE(approx_eq(math::dot_product(a, b), 70.0F));
    MOVIN_EXPECT_TRUE(approx_eq(math::l2_norm(a), std::sqrt(30.0F)));

    // matmul_nn: [2, 3] * [3, 2]
    const std::vector<float> A = {1, 2, 3, 4, 5, 6};
    const std::vector<float> B = {7, 8, 9, 10, 11, 12};
    std::vector<float> C(4, 0.0F);
    math::matmul_nn(A, B, C, 2, 2, 3);
    MOVIN_EXPECT_TRUE(approx_eq(C[0], 58.0F));
    MOVIN_EXPECT_TRUE(approx_eq(C[1], 64.0F));
    MOVIN_EXPECT_TRUE(approx_eq(C[2], 139.0F));
    MOVIN_EXPECT_TRUE(approx_eq(C[3], 154.0F));

    // matmul_nt: A[2, 3] * B_nt[2, 3]^T where B_nt = [[7, 9, 11], [8, 10, 12]]
    const std::vector<float> B_nt = {7, 9, 11, 8, 10, 12};
    math::matmul_nt(A, B_nt, C, 2, 2, 3);
    MOVIN_EXPECT_TRUE(approx_eq(C[0], 58.0F) && approx_eq(C[3], 154.0F));

    // matmul_tn: A_t[3, 2]^T * B[3, 2]
    const std::vector<float> A_t = {1, 4, 2, 5, 3, 6};
    math::matmul_tn(A_t, B, C, 2, 2, 3);
    MOVIN_EXPECT_TRUE(approx_eq(C[0], 58.0F) && approx_eq(C[3], 154.0F));
}

MOVIN_TEST(RmsNormSoftmaxCrossEntropyAndRopeNormPreservation) {
    // RMSNorm([3, 4]) = [3, 4] / sqrt((9+16)/2 + 1e-5) = [3, 4] / sqrt(12.5 + 1e-5)
    const std::vector<float> x = {3.0F, 4.0F};
    const std::vector<float> gamma = {2.0F, 0.5F};
    std::vector<float> y(2, 0.0F);
    math::rmsnorm_forward(x, gamma, y, 1e-5F);
    const float inv_rms = 1.0F / std::sqrt(12.50001F);
    MOVIN_EXPECT_TRUE(approx_eq(y[0], 3.0F * inv_rms * 2.0F, 1e-4F));
    MOVIN_EXPECT_TRUE(approx_eq(y[1], 4.0F * inv_rms * 0.5F, 1e-4F));

    // Extreme logits overflow stability check
    const std::vector<float> big_logits = {1000.0F, 1001.0F, 999.0F};
    std::vector<float> probs(3, 0.0F);
    math::softmax_stable(big_logits, probs);
    MOVIN_EXPECT_TRUE(std::isfinite(probs[0]) && std::isfinite(probs[1]) && std::isfinite(probs[2]));
    MOVIN_EXPECT_TRUE(approx_eq(probs[0] + probs[1] + probs[2], 1.0F, 1e-5F));
    const float ce = math::cross_entropy_single(big_logits, 1);
    MOVIN_EXPECT_TRUE(approx_eq(ce, -std::log(probs[1]), 1e-5F));

    // RoPE rotation preserves L2 norm strictly
    std::vector<float> cos_t, sin_t;
    math::compute_rope_tables(8, 16, 10000.0, 1.0, cos_t, sin_t);
    std::vector<float> q = {0.5F, -1.2F, 2.3F, 0.4F, -0.7F, 1.1F, 0.9F, -0.3F};
    const float norm_before = math::l2_norm(q);
    math::apply_rope_head_inplace(q, 7, 8, cos_t, sin_t);
    const float norm_after = math::l2_norm(q);
    MOVIN_EXPECT_TRUE(approx_eq(norm_before, norm_after, 1e-5F));
}

int main() {
    return movin::test::run_all_tests();
}
