#include "optimizer/lr_scheduler.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace movin::optimizer {

CosineWarmupScheduler::CosineWarmupScheduler(double max_lr,
                                             double min_lr,
                                             std::uint64_t warmup_steps,
                                             std::uint64_t max_steps)
    : max_lr_(max_lr), min_lr_(min_lr), warmup_steps_(warmup_steps), max_steps_(max_steps) {
    if (!std::isfinite(max_lr) || !std::isfinite(min_lr) || max_lr <= 0.0 || min_lr < 0.0 ||
        min_lr > max_lr) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CosineWarmupScheduler invalid learning-rate bounds");
    }
    if (max_steps == 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "CosineWarmupScheduler requires max_steps > 0");
    }
}

double CosineWarmupScheduler::get_lr(std::uint64_t step) const noexcept {
    if (warmup_steps_ > 0 && step < warmup_steps_) {
        return max_lr_ * (static_cast<double>(step) / static_cast<double>(warmup_steps_));
    }
    if (step >= max_steps_) {
        return min_lr_;
    }
    if (max_steps_ <= warmup_steps_) {
        return min_lr_;
    }
    const double progress = static_cast<double>(step - warmup_steps_) /
                            static_cast<double>(max_steps_ - warmup_steps_);
    const double clamped = std::clamp(progress, 0.0, 1.0);
    const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * clamped));
    return min_lr_ + (max_lr_ - min_lr_) * cosine;
}

}  // namespace movin::optimizer
