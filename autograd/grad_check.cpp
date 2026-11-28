#include "autograd/grad_check.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace movin::autograd {

GradCheckResult NumericalGradChecker::check(const ScalarLossFn& loss_fn,
                                            const std::vector<VariablePtr>& inputs,
                                            float eps,
                                            float max_rel_tol,
                                            float abs_tol) {
    if (eps <= 0.0F || inputs.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "NumericalGradChecker requires eps > 0 and non-empty inputs");
    }

    // 1. Compute analytical gradients
    for (const auto& in : inputs) {
        in->zero_grad();
    }
    VariablePtr loss = loss_fn(inputs);
    loss->backward(false);

    GradCheckResult res{};
    res.passed = true;

    // 2. Compare each element of each requires_grad input against centered finite differences
    for (std::size_t idx = 0; idx < inputs.size(); ++idx) {
        const auto& var = inputs[idx];
        if (!var->requires_grad()) continue;
        if (!var->grad()) {
            res.passed = false;
            res.detail = "Missing gradient on input index " + std::to_string(idx);
            return res;
        }

        auto x_span = var->data_mut()->span_f32();
        const auto g_span = var->grad()->span_f32();

        for (std::size_t k = 0; k < x_span.size(); ++k) {
            const float orig = x_span[k];

            x_span[k] = orig + eps;
            const float f_plus = loss_fn(inputs)->data()->span_f32()[0];

            x_span[k] = orig - eps;
            const float f_minus = loss_fn(inputs)->data()->span_f32()[0];

            x_span[k] = orig;

            const float num_grad = (f_plus - f_minus) / (2.0F * eps);
            const float ana_grad = g_span[k];
            const float abs_err = std::fabs(ana_grad - num_grad);
            const float denom = std::max({std::fabs(ana_grad), std::fabs(num_grad), 1e-6F});
            const float rel_err = abs_err / denom;

            if (abs_err > res.max_abs_error) res.max_abs_error = abs_err;
            if (rel_err > res.max_rel_error) res.max_rel_error = rel_err;

            if (abs_err > abs_tol && rel_err > max_rel_tol) {
                std::ostringstream oss;
                oss << "Input[" << idx << "][" << k << "] analytic=" << ana_grad
                    << " numeric=" << num_grad << " abs_err=" << abs_err
                    << " rel_err=" << rel_err;
                res.passed = false;
                res.detail = oss.str();
                return res;
            }
        }
    }

    res.detail = "All gradients matched centered finite differences";
    return res;
}

}  // namespace movin::autograd
