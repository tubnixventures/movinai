#pragma once

#include "training/trainer_interface.hpp"

#include <cstdint>

namespace movin::optimizer {

/// Linear warmup followed by cosine annealing decay to min_lr, clamped past max_steps.
class CosineWarmupScheduler final : public training::ILRScheduler {
public:
    CosineWarmupScheduler(double max_lr,
                          double min_lr,
                          std::uint64_t warmup_steps,
                          std::uint64_t max_steps);

    [[nodiscard]] double get_lr(std::uint64_t step) const noexcept override;

    [[nodiscard]] double max_lr() const noexcept { return max_lr_; }
    [[nodiscard]] double min_lr() const noexcept { return min_lr_; }
    [[nodiscard]] std::uint64_t warmup_steps() const noexcept { return warmup_steps_; }
    [[nodiscard]] std::uint64_t max_steps() const noexcept { return max_steps_; }

private:
    double max_lr_{3e-4};
    double min_lr_{3e-5};
    std::uint64_t warmup_steps_{0};
    std::uint64_t max_steps_{1};
};

}  // namespace movin::optimizer
