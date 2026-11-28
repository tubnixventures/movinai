#include "core/config.hpp"
#include "core/platform.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const std::string cfg_path = (argc > 1) ? argv[1] : "configs/movin_tiny.json";
    try {
        const auto cfg = movin::core::ConfigLoader::load_from_file(cfg_path);
        const auto warnings = movin::core::ConfigValidator::validate(cfg);
        const auto est = movin::core::ResourceEstimator::estimate(cfg);

        std::cout << "Config: " << cfg_path << '\n'
                  << "Model : " << cfg.model.name
                  << " (" << est.total_parameters << " params)\n"
                  << "Train RAM est : "
                  << movin::core::Platform::format_bytes(est.training_ram_bytes_estimate) << '\n'
                  << "Infer RAM est : "
                  << movin::core::Platform::format_bytes(est.inference_ram_bytes_estimate) << '\n'
                  << "Warnings      : " << warnings.size() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return EXIT_FAILURE;
    }
}
