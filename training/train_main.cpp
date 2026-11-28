#include "core/config.hpp"
#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    std::string config_path = "configs/movin_tiny.json";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            std::cout << "MOVIN AI Trainer Entry Point (Milestone 1)\n"
                      << "Usage: " << argv[0] << " [--config <path>]\n";
            return EXIT_SUCCESS;
        }
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << '\n';
            return EXIT_FAILURE;
        }
    }

    try {
        const auto cfg = movin::core::ConfigLoader::load_from_file(config_path);
        movin::core::Logger::instance().configure(cfg.logging);
        const auto warnings = movin::core::ConfigValidator::validate(cfg);
        for (const auto& w : warnings) {
            movin::core::Logger::instance().warn("movin_train", w);
        }
        const auto est = movin::core::ResourceEstimator::estimate(cfg);
        movin::core::Logger::instance().info(
            "movin_train",
            "Validated training configuration; neural training loop is scheduled for Milestones 7-8.",
            {{"model", cfg.model.name},
             {"params", std::to_string(est.total_parameters)},
             {"est_train_ram", movin::core::Platform::format_bytes(est.training_ram_bytes_estimate)}});
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        movin::core::Logger::instance().error("movin_train", ex.what());
        return EXIT_FAILURE;
    }
}
