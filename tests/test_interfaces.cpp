#include "inference/inference_interface.hpp"
#include "neural/model_interface.hpp"
#include "tensor/tensor_interface.hpp"
#include "tests/test_framework.hpp"
#include "tokenizer/tokenizer_interface.hpp"
#include "training/trainer_interface.hpp"

using namespace movin::tensor;
using namespace movin::core;

MOVIN_TEST(TensorShapeAndMetadataCalculations) {
    const Shape shape({2, 4, 256, 32});
    MOVIN_EXPECT_EQ(shape.rank(), 4ULL);
    MOVIN_EXPECT_EQ(shape.numel(), 65536ULL);

    const auto strides = shape.contiguous_strides();
    MOVIN_EXPECT_EQ(strides.size(), 4ULL);
    MOVIN_EXPECT_EQ(strides[0], 32768ULL);
    MOVIN_EXPECT_EQ(strides[1], 8192ULL);
    MOVIN_EXPECT_EQ(strides[2], 32ULL);
    MOVIN_EXPECT_EQ(strides[3], 1ULL);

    TensorMetadata fp32_meta{};
    fp32_meta.shape = shape;
    fp32_meta.strides = strides;
    fp32_meta.dtype = DType::FP32;
    MOVIN_EXPECT_EQ(fp32_meta.byte_size(), 65536ULL * 4ULL);

    TensorMetadata int4_meta{};
    int4_meta.shape = Shape({3});
    int4_meta.dtype = DType::INT4;
    MOVIN_EXPECT_EQ(int4_meta.byte_size(), 2ULL);  // 3 * 4 bits = 12 bits -> ceil(12/8) = 2 bytes
}

int main() {
    return movin::test::run_all_tests();
}
