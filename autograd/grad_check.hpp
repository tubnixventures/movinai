#pragma once

#include "autograd/variable.hpp"

#include <functional>
#include <string>
#include <vector>

namespace movin::autograd {

struct GradCheckResult {
    bool passed{false};
    float max_rel_error{0.0F};
    float max_abs_error{0.0F};
    std::string detail;
};

using ScalarLossFn = std::function<VariablePtr(const std::vector<VariablePtr>&)>;

/// Verifies analytical gradients from Variable::backward() against centered finite differences.
class NumericalGradChecker {
public:
    [[nodiscard]] static GradCheckResult check(const ScalarLossFn& loss_fn,
                                               const std::vector<VariablePtr>& inputs,
                                               float eps = 2e-3F,
                                               float max_rel_tol = 5e-3F,
                                               float abs_tol = 1e-4F);
};

}  // namespace movin::autograd
