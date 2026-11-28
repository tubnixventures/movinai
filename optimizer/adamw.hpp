#pragma once

#include "autograd/variable.hpp"
#include "core/types.hpp"
#include "tensor/cpu_tensor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace movin::optimizer {

struct AdamWConfig {
    double learning_rate{3e-4};
    double beta1{0.9};
    double beta2{0.95};
    double eps{1e-8};
    double weight_decay{0.1};
};

/// Computes global L2 gradient norm across all differentiable parameters with populated grads.
[[nodiscard]] double compute_global_grad_norm(
    const std::vector<autograd::VariablePtr>& params);

/// Returns true if any parameter gradient contains NaN or Inf.
[[nodiscard]] bool has_non_finite_grad(const std::vector<autograd::VariablePtr>& params);

/// Scales all parameter gradients by `scale_factor` (e.g., 1.0F / grad_accum_steps).
void scale_gradients(const std::vector<autograd::VariablePtr>& params, float scale_factor);

/// Clips gradients in-place if global L2 norm exceeds `max_norm`. Returns pre-clip global norm.
double clip_grad_norm(const std::vector<autograd::VariablePtr>& params, double max_norm);

/// Decoupled AdamW optimizer in pure C++20.
/// Applies weight decay only to >=2D weight matrices (skipping 1D RMSNorm scales and biases).
class AdamWOptimizer {
public:
    AdamWOptimizer(std::vector<autograd::VariablePtr> params, AdamWConfig cfg = {});

    void step();
    void step(double learning_rate);
    void zero_grad() noexcept;

    [[nodiscard]] std::uint64_t step_count() const noexcept { return step_count_; }
    [[nodiscard]] const AdamWConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t param_count() const noexcept { return states_.size(); }

    core::Status save_state(const std::string& path) const;
    core::Status load_state(const std::string& path);

private:
    struct ParamState {
        autograd::VariablePtr param{};
        std::shared_ptr<tensor::CpuTensor> m{};
        std::shared_ptr<tensor::CpuTensor> v{};
        bool apply_weight_decay{true};
    };

    AdamWConfig cfg_{};
    std::uint64_t step_count_{0};
    std::vector<ParamState> states_{};
};

}  // namespace movin::optimizer
