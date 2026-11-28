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
    MOVIN_EXPECT_EQ(cfg.model.num_kv_heads, 4U);
    MOVIN_EXPECT_EQ(cfg.model.intermediate_dim, 384U);
    MOVIN_EXPECT_EQ(cfg.model.max_context_length, 256U);
    MOVIN_EXPECT_TRUE(cfg.model.tie_embeddings);
    MOVIN_EXPECT_TRUE(cfg.inference.enable_prefix_kv_cache);
    MOVIN_EXPECT_TRUE(cfg.inference.enable_prompt_lookup);
    MOVIN_EXPECT_TRUE(cfg.inference.constrained_json_tools);
    MOVIN_EXPECT_EQ(cfg.agent.project_memory_file, std::string("MOVIN.md"));

    const ResourceEstimate est = ResourceEstimator::estimate(cfg);
    // 8000*128 + 4*(4*128^2 + 3*128*384) + (2*4 + 1)*128 = 1,024,000 + 852,992 + 1,152 = 1,877,120
    MOVIN_EXPECT_EQ(est.embedding_params, 1024000ULL);
    MOVIN_EXPECT_EQ(est.attention_params_per_layer, 65536ULL);
    MOVIN_EXPECT_EQ(est.ffn_params_per_layer, 147456ULL);
    MOVIN_EXPECT_EQ(est.norm_params_total, 1152ULL);
    MOVIN_EXPECT_EQ(est.lm_head_params, 0ULL);
    MOVIN_EXPECT_EQ(est.total_parameters, 1877120ULL);
    MOVIN_EXPECT_EQ(est.kv_cache_bytes_fp32, 1048576ULL);
}

MOVIN_TEST(GroupedQueryAttentionReducesKvParamsAndKvCache) {
    MovinConfig gqa_cfg = ConfigLoader::load_from_file(MOVIN_SOURCE_DIR "/configs/movin_tiny.json");
    gqa_cfg.model.num_kv_heads = 2;  // 2 KV heads shared across 4 Q heads
    const auto warnings = ConfigValidator::validate(gqa_cfg);
    (void)warnings;

    const ResourceEstimate est = ResourceEstimator::estimate(gqa_cfg);
    // Q+O: 2*128*128 = 32768, K+V: 2*128*64 = 16384 -> 49152 per layer
    MOVIN_EXPECT_EQ(est.attention_params_per_layer, 49152ULL);
    MOVIN_EXPECT_EQ(est.kv_cache_bytes_fp32, 524288ULL);  // Half of 1 MiB
}

MOVIN_TEST(LoadMovin1BAndMovin30MConfigs) {
    const MovinConfig cfg_30m =
        ConfigLoader::load_from_file(MOVIN_SOURCE_DIR "/configs/movin_30m.json");
    (void)ConfigValidator::validate(cfg_30m);
    const ResourceEstimate est_30m = ResourceEstimator::estimate(cfg_30m);
    MOVIN_EXPECT_TRUE(est_30m.total_parameters > 20000000ULL);
    MOVIN_EXPECT_TRUE(est_30m.training_ram_bytes_estimate < 2ULL * 1024ULL * 1024ULL * 1024ULL);

    const MovinConfig cfg_1b =
        ConfigLoader::load_from_file(MOVIN_SOURCE_DIR "/configs/movin_1b.json");
    (void)ConfigValidator::validate(cfg_1b);
    const ResourceEstimate est_1b = ResourceEstimator::estimate(cfg_1b);
    // 32000*2048 + 22*(10,485,760 + 34,603,008) + 45*2048 = 1,057,581,056 (~1.06B)
    MOVIN_EXPECT_EQ(est_1b.total_parameters, 1057581056ULL);
    MOVIN_EXPECT_TRUE(est_1b.total_parameters >= 1000000000ULL);
    MOVIN_EXPECT_EQ(est_1b.kv_cache_bytes_fp32, 184549376ULL);  // 176 MiB due to 4:1 GQA
    MOVIN_EXPECT_TRUE(cfg_1b.training.online_attention);
    MOVIN_EXPECT_TRUE(cfg_1b.training.activation_checkpointing);
}

MOVIN_TEST(RejectInvalidHeadDivisibilityAndOddHeadDim) {
    MovinConfig bad_div{};
    bad_div.model.hidden_dim = 130;
    bad_div.model.num_heads = 4;
    MOVIN_EXPECT_THROW((void)ConfigValidator::validate(bad_div), MovinException);

    MovinConfig bad_gqa{};
    bad_gqa.model.hidden_dim = 128;
    bad_gqa.model.num_heads = 4;
    bad_gqa.model.num_kv_heads = 3;  // Does not divide num_heads=4
    MOVIN_EXPECT_THROW((void)ConfigValidator::validate(bad_gqa), MovinException);

    MovinConfig odd_head_dim{};
    odd_head_dim.model.hidden_dim = 12;
    odd_head_dim.model.num_heads = 4;  // head_dim = 3 (odd, invalid for RoPE)
    odd_head_dim.model.num_kv_heads = 4;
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
