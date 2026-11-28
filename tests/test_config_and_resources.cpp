#include "core/config.hpp"
#include "core/json.hpp"
#include "core/types.hpp"
#include "tests/test_framework.hpp"

#include <string>

using namespace movin::core;

MOVIN_TEST(LoadMovinTinyConfigAndVerifyExactParamCount) {
    const MovinConfig cfg = ConfigLoader::load_from_file(MOVIN_SOURCE_DIR "/configs/movin_tiny.json");
    const auto warnings = ConfigValidator::validate(cfg);
    (void)warnings;

    MOVIN_EXPECT_EQ(cfg.model.name, std::string("movin-tiny"));
    MOVIN_EXPECT_EQ(cfg.model.vocab_size, 8000U);
    MOVIN_EXPECT_EQ(cfg.model.hidden_dim, 128U);
    MOVIN_EXPECT_EQ(cfg.model.num_layers, 4U);
    MOVIN_EXPECT_EQ(cfg.model.num_heads, 4U);
    MOVIN_EXPECT_EQ(cfg.model.intermediate_dim, 384U);
    MOVIN_EXPECT_EQ(cfg.model.max_context_length, 256U);
    MOVIN_EXPECT_TRUE(cfg.model.tie_embeddings);

    const ResourceEstimate est = ResourceEstimator::estimate(cfg);
    // 8000*128 + 4*(4*128^2 + 3*128*384) + (2*4 + 1)*128 = 1,024,000 + 852,992 + 128 = 1,877,120
    MOVIN_EXPECT_EQ(est.embedding_params, 1024000ULL);
    MOVIN_EXPECT_EQ(est.attention_params_per_layer, 65536ULL);
    MOVIN_EXPECT_EQ(est.ffn_params_per_layer, 147456ULL);
    MOVIN_EXPECT_EQ(est.norm_params_total, 1152ULL);
    MOVIN_EXPECT_EQ(est.lm_head_params, 0ULL);
    MOVIN_EXPECT_EQ(est.total_parameters, 1877120ULL);
    MOVIN_EXPECT_EQ(est.kv_cache_bytes_fp32, 1048576ULL);
}

MOVIN_TEST(RejectInvalidHeadDivisibilityAndOddHeadDim) {
    MovinConfig bad_div{};
    bad_div.model.hidden_dim = 130;
    bad_div.model.num_heads = 4;
    MOVIN_EXPECT_THROW((void)ConfigValidator::validate(bad_div), MovinException);

    MovinConfig odd_head_dim{};
    odd_head_dim.model.hidden_dim = 12;
    odd_head_dim.model.num_heads = 4;  // head_dim = 3 (odd, invalid for RoPE)
    MOVIN_EXPECT_THROW((void)ConfigValidator::validate(odd_head_dim), MovinException);
}

MOVIN_TEST(RejectInvalidTrainingAndJsonInputs) {
    MovinConfig bad_batch{};
    bad_batch.training.batch_size = 7;
    bad_batch.training.micro_batch_size = 2;
    MOVIN_EXPECT_THROW((void)ConfigValidator::validate(bad_batch), MovinException);

    MOVIN_EXPECT_THROW((void)JsonValue::parse("{bad json"), MovinException);
    MOVIN_EXPECT_THROW((void)ConfigLoader::load_from_file("/nonexistent/movin_missing.json"),
                       MovinException);
}

int main() {
    return movin::test::run_all_tests();
}
