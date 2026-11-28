#pragma once

#include "core/config.hpp"
#include "core/types.hpp"

#include <cstdint>
#include <string>

namespace movin::training {

struct TrainingStepMetrics {
    std::uint64_t step{0};
    double loss{0.0};
    double perplexity{0.0};
    double learning_rate{0.0};
    double grad_norm{0.0};
    double tokens_per_second{0.0};
};

struct CheckpointMetadata {
    std::uint64_t step{0};
    std::uint64_t tokens_seen{0};
    double last_loss{0.0};
    std::string model_name;
    core::DType dtype{core::DType::FP32};
};

/// Learning-rate schedule interface (warmup + cosine decay in Milestone 6/7).
class ILRScheduler {
public:
    virtual ~ILRScheduler() = default;
    [[nodiscard]] virtual double get_lr(std::uint64_t step) const noexcept = 0;
};

/// Public training loop & checkpoint management interface (Milestone 7/8).
class ITrainer {
public:
    virtual ~ITrainer() = default;

    virtual core::Status initialize(const core::MovinConfig& cfg) = 0;
    virtual core::Status train() = 0;
    virtual core::Status save_checkpoint(const std::string& dir_path) = 0;
    virtual core::Status load_checkpoint(const std::string& dir_path) = 0;
};

}  // namespace movin::training
