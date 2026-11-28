#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace movin::autograd {

class ScalarNode;
using ScalarPtr = std::shared_ptr<ScalarNode>;
using ScalarBackwardFn = std::function<void(double grad_out)>;

/// Node-based computational graph representation for scalar reverse-mode automatic differentiation.
/// Each node stores a scalar primal value, accumulated adjoint (grad), causal parents, and local
/// VJP rule (backward_fn) executed in reverse topological order.
class ScalarNode : public std::enable_shared_from_this<ScalarNode> {
public:
    ScalarNode(double value, bool requires_grad = false, std::string op_tag = "leaf");

    [[nodiscard]] static ScalarPtr make_leaf(double value,
                                             bool requires_grad = true,
                                             std::string label = "leaf");

    [[nodiscard]] static ScalarPtr make_op(double value,
                                           std::vector<ScalarPtr> parents,
                                           ScalarBackwardFn backward_fn,
                                           std::string op_tag);

    [[nodiscard]] double value() const noexcept { return value_; }
    void set_value(double v) noexcept { value_ = v; }

    [[nodiscard]] double grad() const noexcept { return grad_; }
    [[nodiscard]] bool requires_grad() const noexcept { return requires_grad_; }
    [[nodiscard]] const std::string& op_tag() const noexcept { return op_tag_; }
    [[nodiscard]] const std::vector<ScalarPtr>& parents() const noexcept { return parents_; }

    void zero_grad() noexcept { grad_ = 0.0; }
    void accumulate_grad(double delta) noexcept;

    /// Executes reverse-mode backpropagation starting with d(this)/d(this) = 1.0.
    /// Clears intermediate non-leaf adjoints before traversal so repeated calls with
    /// retain_graph=true accumulate exact leaf gradients without double-counting intermediates.
    void backward(bool retain_graph = false);

private:
    double value_{0.0};
    double grad_{0.0};
    bool requires_grad_{false};
    std::string op_tag_{};
    std::vector<ScalarPtr> parents_{};
    ScalarBackwardFn backward_fn_{};

    static void build_topo(const ScalarPtr& node,
                           std::vector<ScalarPtr>& topo,
                           std::vector<const ScalarNode*>& visited);
};

namespace scalar_ops {

[[nodiscard]] ScalarPtr add(const ScalarPtr& a, const ScalarPtr& b);
[[nodiscard]] ScalarPtr sub(const ScalarPtr& a, const ScalarPtr& b);
[[nodiscard]] ScalarPtr mul(const ScalarPtr& a, const ScalarPtr& b);
[[nodiscard]] ScalarPtr div(const ScalarPtr& a, const ScalarPtr& b);
[[nodiscard]] ScalarPtr neg(const ScalarPtr& a);
[[nodiscard]] ScalarPtr pow_const(const ScalarPtr& a, double exponent);
[[nodiscard]] ScalarPtr exp(const ScalarPtr& a);
[[nodiscard]] ScalarPtr log(const ScalarPtr& a);
[[nodiscard]] ScalarPtr tanh(const ScalarPtr& a);
[[nodiscard]] ScalarPtr relu(const ScalarPtr& a);
[[nodiscard]] ScalarPtr silu(const ScalarPtr& a);

}  // namespace scalar_ops

struct ScalarGradCheckResult {
    bool passed{false};
    double max_abs_error{0.0};
    double max_rel_error{0.0};
    std::string detail;
};

/// Verifies ScalarNode analytical gradients against centered finite differences in FP64.
[[nodiscard]] ScalarGradCheckResult check_scalar_grad(
    const std::function<ScalarPtr(const std::vector<ScalarPtr>&)>& fn,
    const std::vector<ScalarPtr>& inputs,
    double eps = 1e-6,
    double rel_tol = 1e-6,
    double abs_tol = 1e-8);

}  // namespace movin::autograd
