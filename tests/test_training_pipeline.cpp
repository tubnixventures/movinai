#include "core/config.hpp"
#include "datasets/dataset_packer.hpp"
#include "datasets/token_shard.hpp"
#include "storage/checkpoint.hpp"
#include "tests/test_framework.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "training/trainer.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using movin::core::MovinConfig;
using movin::datasets::DatasetPacker;
using movin::datasets::PackStats;
using movin::datasets::PackedBatchLoader;
using movin::datasets::TokenShardReader;
using movin::datasets::TokenShardWriter;
using movin::storage::CheckpointManager;
using movin::tokenizer::ByteLevelBpeTokenizer;
using movin::tokenizer::TokenizerConfig;
using movin::training::Trainer;

namespace {

MovinConfig make_tiny_pipeline_config(const std::string& storage_dir, std::uint64_t max_steps) {
    MovinConfig cfg{};
    cfg.model.name = "movin-pipeline-test";
    cfg.model.vocab_size = 320;
    cfg.model.hidden_dim = 16;
    cfg.model.num_layers = 2;
    cfg.model.num_heads = 2;
    cfg.model.num_kv_heads = 1;
    cfg.model.intermediate_dim = 32;
    cfg.model.max_context_length = 16;
    cfg.model.tie_embeddings = true;

    cfg.runtime.storage_dir = storage_dir;
    cfg.runtime.seed = 42;

    cfg.training.batch_size = 4;
    cfg.training.micro_batch_size = 2;
    cfg.training.sequence_length = 8;
    cfg.training.learning_rate = 1e-2;
    cfg.training.min_learning_rate = 1e-3;
    cfg.training.weight_decay = 0.01;
    cfg.training.warmup_steps = 2;
    cfg.training.max_steps = max_steps;
    cfg.training.eval_interval = 3;
    cfg.training.checkpoint_interval = 100;

    cfg.inference.context_length = 16;
    return cfg;
}

}  // namespace

MOVIN_TEST(token_shard_write_read_and_crc32_corruption_detection) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_shard_crc";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path shard_path = tmp / "sample.mvt";

    const std::vector<std::uint32_t> tokens = {1, 8, 42, 99, 255, 300, 2, 17, 19, 23};
    MOVIN_EXPECT_TRUE(TokenShardWriter::write_file(shard_path.string(), tokens, 320).ok());

    TokenShardReader reader;
    MOVIN_EXPECT_TRUE(reader.open(shard_path.string()).ok());
    MOVIN_EXPECT_EQ(reader.vocab_size(), std::uint32_t{320});
    MOVIN_EXPECT_EQ(reader.token_count(), std::uint64_t{tokens.size()});
    MOVIN_EXPECT_EQ(reader.tokens().size(), tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        MOVIN_EXPECT_EQ(reader.tokens()[i], tokens[i]);
    }

    // Corrupt last byte of token payload and verify CRC32 catches corruption
    {
        std::fstream fs_corrupt(shard_path, std::ios::binary | std::ios::in | std::ios::out);
        fs_corrupt.seekp(-1, std::ios::end);
        char byte = 0;
        std::ifstream fs_peek(shard_path, std::ios::binary);
        fs_peek.seekg(-1, std::ios::end);
        fs_peek.get(byte);
        byte ^= 0x5A;
        fs_corrupt.put(byte);
    }

    TokenShardReader bad_reader;
    MOVIN_EXPECT_TRUE(!bad_reader.open(shard_path.string()).ok());

    fs::remove_all(tmp);
}

MOVIN_TEST(dataset_packer_deduplication_jsonl_and_batch_loader) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_packer";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path jsonl_path = tmp / "bilingual.jsonl";
    {
        std::ofstream ofs(jsonl_path, std::ios::binary);
        ofs << "{\"text\": \"Habari rafiki, leo tunajifunza C++ na akili bandia.\"}\n"
            << "{\"text\": \"Habari rafiki, leo tunajifunza C++ na akili bandia.\"}\n"  // duplicate
            << "{\"text\": \"int add(int a, int b) { return a + b; }\"}\n"
            << "{\"messages\": [{\"role\":\"user\",\"content\":\"Eleza pointer.\"},"
               "{\"role\":\"assistant\",\"content\":\"Pointer huhifadhi anwani.\"}]}\n"
            << "{\"text\": \"Testing deterministic packing for Kiswahili and English code.\"}\n";
    }

    ByteLevelBpeTokenizer tok;
    TokenizerConfig tcfg;
    tcfg.target_vocab_size = 320;
    MOVIN_EXPECT_TRUE(tok.train_from_files({jsonl_path.string()}, tcfg).ok());

    const fs::path train_mvt = tmp / "train.mvt";
    const fs::path val_mvt = tmp / "val.mvt";
    PackStats stats{};
    MOVIN_EXPECT_TRUE(DatasetPacker::pack_files(
                          {jsonl_path.string()}, tok, train_mvt.string(), val_mvt.string(),
                          0.25, true, &stats).ok());

    MOVIN_EXPECT_EQ(stats.documents_read, std::size_t{5});
    MOVIN_EXPECT_EQ(stats.documents_deduplicated, std::size_t{1});
    MOVIN_EXPECT_TRUE(stats.train_tokens > 20);
    MOVIN_EXPECT_TRUE(stats.val_tokens > 10);

    TokenShardReader tr;
    MOVIN_EXPECT_TRUE(tr.open(train_mvt.string()).ok());
    PackedBatchLoader loader(tr, 2, 6);
    const auto batch = loader.next_batch();
    MOVIN_EXPECT_EQ(batch.inputs->shape(), movin::tensor::Shape({2, 6}));
    MOVIN_EXPECT_EQ(batch.targets->shape(), movin::tensor::Shape({2, 6}));
    // Verify target[0, t] == input[0, t+1] shift alignment
    const auto in_s = batch.inputs->span_u32();
    const auto tg_s = batch.targets->span_u32();
    for (std::size_t t = 0; t < 5; ++t) {
        MOVIN_EXPECT_EQ(tg_s[t], in_s[t + 1]);
    }

    fs::remove_all(tmp);
}

MOVIN_TEST(trainer_end_to_end_train_checkpoint_resume_determinism) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_trainer_resume";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Build deterministic tokenizer & packed shards
    ByteLevelBpeTokenizer tok;
    TokenizerConfig tcfg;
    tcfg.target_vocab_size = 320;
    const std::vector<std::string> docs = {
        "int square(int x) { return x * x; }\nHabari za asubuhi rafiki.\n",
        "void sort_vec(std::vector<int>& v) { std::sort(v.begin(), v.end()); }\n",
        "Kiswahili na Kiingereza ni muhimu sana katika programu za kompyuta.\n",
        "for (int i = 0; i < n; ++i) { sum += arr[i]; }\n"
    };
    MOVIN_EXPECT_TRUE(tok.train_from_corpus(docs, tcfg).ok());

    const fs::path train_mvt = tmp / "train.mvt";
    const fs::path val_mvt = tmp / "val.mvt";
    MOVIN_EXPECT_TRUE(DatasetPacker::pack_documents(
                          docs, tok, train_mvt.string(), val_mvt.string(), 0.25, true).ok());

    // Ensure vocab_size in model config matches actual tokenizer vocab size
    auto cfg_full = make_tiny_pipeline_config((tmp / "full").string(), 6);
    cfg_full.model.vocab_size = tok.vocab_size();

    // 1. Uninterrupted 6-step run
    Trainer full_trainer;
    MOVIN_EXPECT_TRUE(full_trainer.initialize(cfg_full, train_mvt.string(), val_mvt.string()).ok());
    const double initial_val_loss = full_trainer.evaluate(2);
    MOVIN_EXPECT_TRUE(full_trainer.train().ok());
    const double final_val_loss = full_trainer.evaluate(2);

    MOVIN_EXPECT_EQ(full_trainer.current_step(), std::uint64_t{6});
    MOVIN_EXPECT_EQ(full_trainer.tokens_seen(), std::uint64_t{6 * 4 * 8});
    MOVIN_EXPECT_TRUE(final_val_loss <= initial_val_loss);
    MOVIN_EXPECT_TRUE(full_trainer.last_loss() > 0.0);

    // 2. Run 3 steps (with identical max_steps=6 schedule) -> save checkpoint -> load into fresh Trainer -> run steps 4..6
    auto cfg_part = make_tiny_pipeline_config((tmp / "resumed").string(), 6);
    cfg_part.model.vocab_size = tok.vocab_size();
    Trainer part_trainer;
    MOVIN_EXPECT_TRUE(part_trainer.initialize(cfg_part, train_mvt.string(), val_mvt.string()).ok());
    for (int s = 0; s < 3; ++s) {
        (void)part_trainer.train_step();
    }
    MOVIN_EXPECT_EQ(part_trainer.current_step(), std::uint64_t{3});

    const fs::path ckpt_dir = tmp / "ckpt_step_3";
    MOVIN_EXPECT_TRUE(part_trainer.save_checkpoint(ckpt_dir.string()).ok());
    MOVIN_EXPECT_TRUE(fs::exists(ckpt_dir / "weights.bin"));
    MOVIN_EXPECT_TRUE(fs::exists(ckpt_dir / "optimizer.bin"));
    MOVIN_EXPECT_TRUE(fs::exists(ckpt_dir / "trainer_state.json"));

    auto cfg_resume = make_tiny_pipeline_config((tmp / "resumed").string(), 6);
    cfg_resume.model.vocab_size = tok.vocab_size();
    Trainer resumed_trainer;
    MOVIN_EXPECT_TRUE(resumed_trainer.initialize(cfg_resume, train_mvt.string(), val_mvt.string()).ok());
    const auto load_st = resumed_trainer.load_checkpoint(ckpt_dir.string());
    MOVIN_EXPECT_TRUE(load_st.ok());
    MOVIN_EXPECT_EQ(resumed_trainer.current_step(), std::uint64_t{3});
    MOVIN_EXPECT_TRUE(resumed_trainer.train().ok());

    MOVIN_EXPECT_EQ(resumed_trainer.current_step(), full_trainer.current_step());
    MOVIN_EXPECT_EQ(resumed_trainer.tokens_seen(), full_trainer.tokens_seen());
    MOVIN_EXPECT_TRUE(std::fabs(resumed_trainer.last_loss() - full_trainer.last_loss()) < 1e-6);

    // Verify weights match identically between uninterrupted and checkpoint-resumed trajectories
    const auto p_full = full_trainer.model().autograd_parameters();
    const auto p_res = resumed_trainer.model().autograd_parameters();
    MOVIN_EXPECT_EQ(p_full.size(), p_res.size());
    for (std::size_t idx = 0; idx < p_full.size(); ++idx) {
        const auto a = p_full[idx]->data()->span_f32();
        const auto b = p_res[idx]->data()->span_f32();
        for (std::size_t k = 0; k < a.size(); ++k) {
            MOVIN_EXPECT_TRUE(std::fabs(a[k] - b[k]) < 1e-6F);
        }
    }

    // Verify wrong architecture config is rejected by CheckpointManager::load_weights
    auto wrong_cfg = cfg_full.model;
    wrong_cfg.vocab_size += 16;
    movin::neural::TransformerModel wrong_model(wrong_cfg, 1ULL);
    MOVIN_EXPECT_TRUE(!CheckpointManager::load_weights(
                          (ckpt_dir / "weights.bin").string(), wrong_model).ok());

    fs::remove_all(tmp);
}

int main() {
    return movin::test::run_all_tests();
}
