#include "core/config.hpp"
#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"
#include "datasets/corpus_builder.hpp"
#include "evaluation/evaluator.hpp"
#include "storage/checkpoint.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "training/trainer.hpp"

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout << "MOVIN AI Baseline Training & Evaluation Runner ("
              << movin::core::Version::kMajor << '.' << movin::core::Version::kMinor << '.'
              << movin::core::Version::kPatch << ")\n\n"
              << "Usage:\n"
              << "  " << prog << " [options]\n\n"
              << "Options:\n"
              << "  --config <path>          Config JSON (default: configs/movin_tiny.json)\n"
              << "  --repo-root <path>       Repository root containing datasets/corpora (default: .)\n"
              << "  --artifacts-dir <path>   Output dir for tokenizer, shards, checkpoint & report\n"
              << "  --max-steps <n>          Override training.max_steps\n"
              << "  --seq-len <n>            Override training.sequence_length\n"
              << "  --batch-size <n>         Override training.batch_size\n"
              << "  --micro-batch-size <n>   Override training.micro_batch_size\n"
              << "  --learning-rate <f>      Override training.learning_rate\n"
              << "  --min-learning-rate <f>  Override training.min_learning_rate\n"
              << "  --warmup-steps <n>       Override training.warmup_steps\n"
              << "  --eval-interval <n>      Override training.eval_interval\n"
              << "  --checkpoint-interval <n> Override training.checkpoint_interval\n"
              << "  --min-merge-freq <n>     BPE min merge frequency (default: 2)\n"
              << "  --corpora-only           Use only datasets/corpora/*.jsonl (exclude repo C++/MD)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/movin_tiny.json";
    std::string repo_root = ".";
    std::string artifacts_dir = "./artifacts/movin_tiny_baseline";
    bool include_repo_sources = true;
    std::uint32_t min_merge_freq = 2;

    bool has_max_steps = false;
    std::uint64_t opt_max_steps = 0;
    bool has_seq_len = false;
    std::uint32_t opt_seq_len = 0;
    bool has_batch_size = false;
    std::uint32_t opt_batch_size = 0;
    bool has_micro_batch_size = false;
    std::uint32_t opt_micro_batch_size = 0;
    bool has_lr = false;
    double opt_lr = 0.0;
    bool has_min_lr = false;
    double opt_min_lr = 0.0;
    bool has_warmup = false;
    std::uint64_t opt_warmup = 0;
    bool has_eval_int = false;
    std::uint64_t opt_eval_int = 0;
    bool has_ckpt_int = false;
    std::uint64_t opt_ckpt_int = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (arg == "--artifacts-dir" && i + 1 < argc) {
            artifacts_dir = argv[++i];
        } else if (arg == "--max-steps" && i + 1 < argc) {
            has_max_steps = true;
            opt_max_steps = std::stoull(argv[++i]);
        } else if (arg == "--seq-len" && i + 1 < argc) {
            has_seq_len = true;
            opt_seq_len = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--batch-size" && i + 1 < argc) {
            has_batch_size = true;
            opt_batch_size = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--micro-batch-size" && i + 1 < argc) {
            has_micro_batch_size = true;
            opt_micro_batch_size = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--learning-rate" && i + 1 < argc) {
            has_lr = true;
            opt_lr = std::stod(argv[++i]);
        } else if (arg == "--min-learning-rate" && i + 1 < argc) {
            has_min_lr = true;
            opt_min_lr = std::stod(argv[++i]);
        } else if (arg == "--warmup-steps" && i + 1 < argc) {
            has_warmup = true;
            opt_warmup = std::stoull(argv[++i]);
        } else if (arg == "--eval-interval" && i + 1 < argc) {
            has_eval_int = true;
            opt_eval_int = std::stoull(argv[++i]);
        } else if (arg == "--checkpoint-interval" && i + 1 < argc) {
            has_ckpt_int = true;
            opt_ckpt_int = std::stoull(argv[++i]);
        } else if (arg == "--min-merge-freq" && i + 1 < argc) {
            min_merge_freq = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--corpora-only") {
            include_repo_sources = false;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << '\n';
            return EXIT_FAILURE;
        }
    }

    try {
        auto cfg = movin::core::ConfigLoader::load_from_file(config_path);
        cfg.runtime.storage_dir = artifacts_dir;
        if (has_max_steps) cfg.training.max_steps = opt_max_steps;
        if (has_seq_len) cfg.training.sequence_length = opt_seq_len;
        if (has_batch_size) cfg.training.batch_size = opt_batch_size;
        if (has_micro_batch_size) cfg.training.micro_batch_size = opt_micro_batch_size;
        if (has_lr) cfg.training.learning_rate = opt_lr;
        if (has_min_lr) cfg.training.min_learning_rate = opt_min_lr;
        if (has_warmup) cfg.training.warmup_steps = opt_warmup;
        if (has_eval_int) cfg.training.eval_interval = opt_eval_int;
        if (has_ckpt_int) cfg.training.checkpoint_interval = opt_ckpt_int;

        auto& log = movin::core::Logger::instance();
        log.configure(cfg.logging);
        for (const auto& w : movin::core::ConfigValidator::validate(cfg)) {
            log.warn("movin_baseline", w);
        }

        const auto est = movin::core::ResourceEstimator::estimate(cfg);
        log.info("movin_baseline", "Starting MOVIN baseline pipeline",
                 {{"model", cfg.model.name},
                  {"params", std::to_string(est.total_parameters)},
                  {"max_steps", std::to_string(cfg.training.max_steps)},
                  {"seq_len", std::to_string(cfg.training.sequence_length)},
                  {"batch_size", std::to_string(cfg.training.batch_size)}});

        // 1. Collect corpus & build tokenizer + .mvt shards
        movin::datasets::CorpusCollection corpus;
        auto st = movin::datasets::CorpusBuilder::collect_baseline_corpus(
            repo_root, include_repo_sources, corpus);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        movin::datasets::BaselineDatasetArtifacts ds_art;
        st = movin::datasets::CorpusBuilder::prepare_baseline_artifacts(
            corpus, artifacts_dir, cfg.model.vocab_size, min_merge_freq, ds_art);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }
        if (ds_art.actual_vocab_size < cfg.model.vocab_size && min_merge_freq > 1) {
            log.warn("movin_baseline",
                     "Corpus yielded fewer tokens than model.vocab_size; retrying with min_merge_freq=1",
                     {{"actual_vocab", std::to_string(ds_art.actual_vocab_size)},
                      {"target_vocab", std::to_string(cfg.model.vocab_size)}});
            st = movin::datasets::CorpusBuilder::prepare_baseline_artifacts(
                corpus, artifacts_dir, cfg.model.vocab_size, 1, ds_art);
            if (!st.ok()) {
                log.error("movin_baseline", st.message);
                return EXIT_FAILURE;
            }
        }
        if (ds_art.actual_vocab_size != cfg.model.vocab_size) {
            log.warn("movin_baseline",
                     "Adjusting cfg.model.vocab_size to trained tokenizer vocab_size",
                     {{"actual_vocab", std::to_string(ds_art.actual_vocab_size)}});
            cfg.model.vocab_size = ds_art.actual_vocab_size;
        }

        movin::tokenizer::ByteLevelBpeTokenizer tok;
        st = tok.load(ds_art.tokenizer_dir);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        log.info("movin_baseline", "Prepared trilingual corpus and BPE tokenizer",
                 {{"train_docs", std::to_string(corpus.train_docs.size())},
                  {"vocab_size", std::to_string(tok.vocab_size())},
                  {"train_tokens", std::to_string(ds_art.train_tokens)},
                  {"val_tokens", std::to_string(ds_art.val_tokens)}});

        // 2. Initialize Trainer and evaluate untrained baseline
        movin::training::Trainer trainer;
        st = trainer.initialize(cfg, ds_art.train_shard_path, ds_art.val_shard_path);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        const auto init_val = movin::evaluation::Evaluator::evaluate_shard(
            trainer.model(), "val_all", ds_art.val_shard_path, cfg.training.sequence_length);
        const auto init_en = movin::evaluation::Evaluator::evaluate_texts(
            trainer.model(), tok, "val_en", corpus.val_en_docs, cfg.training.sequence_length);
        const auto init_sw = movin::evaluation::Evaluator::evaluate_texts(
            trainer.model(), tok, "val_sw", corpus.val_sw_docs, cfg.training.sequence_length);
        const auto init_code = movin::evaluation::Evaluator::evaluate_texts(
            trainer.model(), tok, "val_code", corpus.val_code_docs, cfg.training.sequence_length);

        log.info("movin_baseline", "Initial untrained baseline metrics",
                 {{"val_loss", std::to_string(init_val.mean_loss)},
                  {"val_ppl", std::to_string(init_val.perplexity)},
                  {"ppl_en", std::to_string(init_en.perplexity)},
                  {"ppl_sw", std::to_string(init_sw.perplexity)},
                  {"ppl_code", std::to_string(init_code.perplexity)}});

        // 3. Train model
        st = trainer.train();
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        // 4. Atomic checkpoint save & verified reload
        const std::filesystem::path final_ckpt_dir =
            std::filesystem::path(artifacts_dir) / "ckpt_final";
        st = trainer.save_checkpoint(final_ckpt_dir.string());
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        movin::neural::TransformerModel verified_model(
            cfg.model, cfg.runtime.seed, cfg.training.online_attention);
        st = movin::storage::CheckpointManager::load_weights(
            (final_ckpt_dir / "weights.bin").string(), verified_model);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        // 5. Evaluate trained model across held-out domains & KV-cached probes
        const auto final_val = movin::evaluation::Evaluator::evaluate_shard(
            verified_model, "val_all", ds_art.val_shard_path, cfg.training.sequence_length);
        const auto final_en = movin::evaluation::Evaluator::evaluate_texts(
            verified_model, tok, "val_en", corpus.val_en_docs, cfg.training.sequence_length);
        const auto final_sw = movin::evaluation::Evaluator::evaluate_texts(
            verified_model, tok, "val_sw", corpus.val_sw_docs, cfg.training.sequence_length);
        const auto final_code = movin::evaluation::Evaluator::evaluate_texts(
            verified_model, tok, "val_code", corpus.val_code_docs, cfg.training.sequence_length);

        movin::evaluation::BaselineEvalReport report;
        report.model_name = cfg.model.name;
        report.parameter_count = verified_model.parameter_count();
        report.vocab_size = cfg.model.vocab_size;
        report.train_step = trainer.current_step();
        report.tokens_seen = trainer.tokens_seen();
        report.initial_val_loss = init_val.mean_loss;
        report.initial_val_ppl = init_val.perplexity;
        report.final_val_loss = final_val.mean_loss;
        report.final_val_ppl = final_val.perplexity;
        report.en_metrics = final_en;
        report.sw_metrics = final_sw;
        report.code_metrics = final_code;

        report.probes.push_back(movin::evaluation::Evaluator::generate_greedy(
            verified_model, tok, "en", "A pointer stores", 24));
        report.probes.push_back(movin::evaluation::Evaluator::generate_greedy(
            verified_model, tok, "sw", "Habari za asubuhi", 24));
        report.probes.push_back(movin::evaluation::Evaluator::generate_greedy(
            verified_model, tok, "code", "int binary_search_idx(", 24));

        const std::filesystem::path report_path =
            std::filesystem::path(artifacts_dir) / "eval_report.json";
        st = movin::evaluation::Evaluator::write_report_json(report_path.string(), report);
        if (!st.ok()) {
            log.error("movin_baseline", st.message);
            return EXIT_FAILURE;
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "\n=== MOVIN Baseline Evaluation Summary ===\n"
                  << "  Model            : " << report.model_name
                  << " (" << report.parameter_count << " params, V=" << report.vocab_size << ")\n"
                  << "  Steps / Tokens   : " << report.train_step << " / " << report.tokens_seen << '\n'
                  << "  Val Loss (Init)  : " << report.initial_val_loss
                  << "  (PPL=" << report.initial_val_ppl << ")\n"
                  << "  Val Loss (Final) : " << report.final_val_loss
                  << "  (PPL=" << report.final_val_ppl << ")\n"
                  << "  Domain Val PPL   : en=" << report.en_metrics.perplexity
                  << " | sw=" << report.sw_metrics.perplexity
                  << " | code=" << report.code_metrics.perplexity << '\n'
                  << "  Token Fertility  : en=" << report.en_metrics.bytes_per_token
                  << " B/tok | sw=" << report.sw_metrics.bytes_per_token
                  << " B/tok | code=" << report.code_metrics.bytes_per_token << " B/tok\n"
                  << "  Checkpoint Dir   : " << final_ckpt_dir.string() << '\n'
                  << "  Report JSON      : " << report_path.string() << '\n'
                  << "\n=== Deterministic KV-Cached Greedy Probes ===\n";
        for (const auto& p : report.probes) {
            std::cout << "  [" << p.domain << "] \"" << p.prompt << "\" -> \""
                      << p.completion << "\" (" << p.generated_tokens << " tok, "
                      << std::setprecision(1) << p.tokens_per_second << " tok/s)\n";
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        movin::core::Logger::instance().error("movin_baseline", ex.what());
        return EXIT_FAILURE;
    }
}
