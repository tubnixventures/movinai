#include "core/config.hpp"
#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"
#include "training/trainer.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout << "MOVIN AI Trainer (" << movin::core::Version::kMajor << '.'
              << movin::core::Version::kMinor << '.' << movin::core::Version::kPatch << " - "
              << movin::core::Version::kMilestone << ")\n\n"
              << "Usage:\n"
              << "  " << prog
              << " [--config <path>] [--train-shards <path>] [--val-shards <path>]"
              << " [--resume <ckpt_dir>] [--max-steps <n>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/movin_tiny.json";
    std::string train_shards;
    std::string val_shards;
    std::string resume_dir;
    bool override_max_steps = false;
    std::uint64_t max_steps_val = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--train-shards" && i + 1 < argc) {
            train_shards = argv[++i];
        } else if (arg == "--val-shards" && i + 1 < argc) {
            val_shards = argv[++i];
        } else if (arg == "--resume" && i + 1 < argc) {
            resume_dir = argv[++i];
        } else if (arg == "--max-steps" && i + 1 < argc) {
            override_max_steps = true;
            max_steps_val = std::stoull(argv[++i]);
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << '\n';
            return EXIT_FAILURE;
        }
    }

    try {
        auto cfg = movin::core::ConfigLoader::load_from_file(config_path);
        if (override_max_steps) {
            cfg.training.max_steps = max_steps_val;
        }
        movin::core::Logger::instance().configure(cfg.logging);
        const auto warnings = movin::core::ConfigValidator::validate(cfg);
        for (const auto& w : warnings) {
            movin::core::Logger::instance().warn("movin_train", w);
        }
        const auto est = movin::core::ResourceEstimator::estimate(cfg);

        if (train_shards.empty()) {
            movin::core::Logger::instance().info(
                "movin_train",
                "Validated training configuration (pass --train-shards <.mvt> to start training)",
                {{"model", cfg.model.name},
                 {"params", std::to_string(est.total_parameters)},
                 {"est_train_ram",
                  movin::core::Platform::format_bytes(est.training_ram_bytes_estimate)}});
            return EXIT_SUCCESS;
        }

        movin::training::Trainer trainer;
        auto st = trainer.initialize(cfg, train_shards, val_shards);
        if (!st.ok()) {
            movin::core::Logger::instance().error("movin_train", st.message);
            return EXIT_FAILURE;
        }
        if (!resume_dir.empty()) {
            st = trainer.load_checkpoint(resume_dir);
            if (!st.ok()) {
                movin::core::Logger::instance().error("movin_train", st.message);
                return EXIT_FAILURE;
            }
        }
        st = trainer.train();
        if (!st.ok()) {
            movin::core::Logger::instance().error("movin_train", st.message);
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        movin::core::Logger::instance().error("movin_train", ex.what());
        return EXIT_FAILURE;
    }
}
