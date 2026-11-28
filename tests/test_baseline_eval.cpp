#include "core/config.hpp"
#include "datasets/corpus_builder.hpp"
#include "evaluation/evaluator.hpp"
#include "storage/checkpoint.hpp"
#include "tests/test_framework.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "training/trainer.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_set>

using movin::core::MovinConfig;
using movin::datasets::BaselineDatasetArtifacts;
using movin::datasets::CorpusBuilder;
using movin::datasets::CorpusCollection;
using movin::evaluation::BaselineEvalReport;
using movin::evaluation::Evaluator;
using movin::tokenizer::ByteLevelBpeTokenizer;
using movin::training::Trainer;

namespace {

std::uint64_t hash_text(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : s) {
        h ^= static_cast<std::uint8_t>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace

MOVIN_TEST(corpus_builder_collects_trilingual_data_without_val_leakage) {
    CorpusCollection corpus;
    const auto st = CorpusBuilder::collect_baseline_corpus(MOVIN_SOURCE_DIR, true, corpus);
    MOVIN_EXPECT_TRUE(st.ok());
    MOVIN_EXPECT_TRUE(corpus.train_docs.size() >= 80);
    MOVIN_EXPECT_TRUE(!corpus.val_en_docs.empty());
    MOVIN_EXPECT_TRUE(!corpus.val_sw_docs.empty());
    MOVIN_EXPECT_TRUE(!corpus.val_code_docs.empty());

    std::unordered_set<std::uint64_t> val_hashes;
    for (const auto& v : corpus.all_val_docs) {
        val_hashes.insert(hash_text(v));
    }
    for (const auto& t : corpus.train_docs) {
        MOVIN_EXPECT_EQ(val_hashes.count(hash_text(t)), std::size_t{0});
    }
}

MOVIN_TEST(baseline_pipeline_reduces_held_out_perplexity_and_runs_kv_probes) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_baseline_eval";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    CorpusCollection corpus;
    MOVIN_EXPECT_TRUE(CorpusBuilder::collect_baseline_corpus(MOVIN_SOURCE_DIR, false, corpus).ok());

    BaselineDatasetArtifacts art;
    MOVIN_EXPECT_TRUE(
        CorpusBuilder::prepare_baseline_artifacts(corpus, tmp.string(), 512, 1, art).ok());
    MOVIN_EXPECT_TRUE(art.actual_vocab_size > 264);
    MOVIN_EXPECT_TRUE(art.train_tokens > 100);
    MOVIN_EXPECT_TRUE(art.val_tokens > 40);

    ByteLevelBpeTokenizer tok;
    MOVIN_EXPECT_TRUE(tok.load(art.tokenizer_dir).ok());

    MovinConfig cfg;
    cfg.model.name = "movin-baseline-unit";
    cfg.model.vocab_size = tok.vocab_size();
    cfg.model.hidden_dim = 16;
    cfg.model.num_layers = 2;
    cfg.model.num_heads = 2;
    cfg.model.num_kv_heads = 2;
    cfg.model.intermediate_dim = 48;
    cfg.model.max_context_length = 32;
    cfg.model.tie_embeddings = true;
    cfg.runtime.storage_dir = tmp.string();
    cfg.runtime.seed = 42;
    cfg.training.batch_size = 4;
    cfg.training.micro_batch_size = 2;
    cfg.training.sequence_length = 16;
    cfg.training.learning_rate = 1.5e-2;
    cfg.training.min_learning_rate = 2e-3;
    cfg.training.weight_decay = 0.01;
    cfg.training.warmup_steps = 2;
    cfg.training.max_steps = 12;
    cfg.training.eval_interval = 6;
    cfg.training.checkpoint_interval = 12;
    cfg.inference.context_length = 32;

    Trainer trainer;
    MOVIN_EXPECT_TRUE(trainer.initialize(cfg, art.train_shard_path, art.val_shard_path).ok());

    const auto init_val = Evaluator::evaluate_shard(
        trainer.model(), "val_all", art.val_shard_path, cfg.training.sequence_length);
    const auto init_sw = Evaluator::evaluate_texts(
        trainer.model(), tok, "val_sw", corpus.val_sw_docs, cfg.training.sequence_length);
    MOVIN_EXPECT_TRUE(init_val.total_tokens > 20);
    MOVIN_EXPECT_TRUE(std::isfinite(init_val.perplexity));
    MOVIN_EXPECT_TRUE(std::isfinite(init_sw.perplexity));

    MOVIN_EXPECT_TRUE(trainer.train().ok());
    MOVIN_EXPECT_EQ(trainer.current_step(), std::uint64_t{12});

    const auto final_val = Evaluator::evaluate_shard(
        trainer.model(), "val_all", art.val_shard_path, cfg.training.sequence_length);
    MOVIN_EXPECT_TRUE(final_val.mean_loss < init_val.mean_loss);
    MOVIN_EXPECT_TRUE(final_val.perplexity < init_val.perplexity);

    const auto probe_en = Evaluator::generate_greedy(
        trainer.model(), tok, "en", "A pointer stores", 8);
    const auto probe_sw = Evaluator::generate_greedy(
        trainer.model(), tok, "sw", "Habari za asubuhi", 8);
    MOVIN_EXPECT_TRUE(probe_en.generated_tokens <= 8);
    MOVIN_EXPECT_TRUE(probe_sw.generated_tokens <= 8);

    BaselineEvalReport report;
    report.model_name = cfg.model.name;
    report.parameter_count = trainer.model().parameter_count();
    report.vocab_size = cfg.model.vocab_size;
    report.train_step = trainer.current_step();
    report.tokens_seen = trainer.tokens_seen();
    report.initial_val_loss = init_val.mean_loss;
    report.initial_val_ppl = init_val.perplexity;
    report.final_val_loss = final_val.mean_loss;
    report.final_val_ppl = final_val.perplexity;
    report.en_metrics = Evaluator::evaluate_texts(
        trainer.model(), tok, "val_en", corpus.val_en_docs, cfg.training.sequence_length);
    report.sw_metrics = Evaluator::evaluate_texts(
        trainer.model(), tok, "val_sw", corpus.val_sw_docs, cfg.training.sequence_length);
    report.code_metrics = Evaluator::evaluate_texts(
        trainer.model(), tok, "val_code", corpus.val_code_docs, cfg.training.sequence_length);
    report.probes = {probe_en, probe_sw};

    const fs::path report_path = tmp / "eval_report.json";
    MOVIN_EXPECT_TRUE(Evaluator::write_report_json(report_path.string(), report).ok());
    MOVIN_EXPECT_TRUE(fs::exists(report_path));

    fs::remove_all(tmp);
}

int main() {
    return movin::test::run_all_tests();
}
