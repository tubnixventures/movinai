#include "autograd/scalar_node.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace movin::autograd {

ScalarNode::ScalarNode(double value, bool requires_grad, std::string op_tag)
    : value_(value), requires_grad_(requires_grad), op_tag_(std::move(op_tag)) {}

ScalarPtr ScalarNode::make_leaf(double value, bool requires_grad, std::string label) {
    return std::make_shared<ScalarNode>(value, requires_grad, std::move(label));
}

ScalarPtr ScalarNode::make_op(double value,
                              std::vector<ScalarPtr> parents,
                              ScalarBackwardFn backward_fn,
                              std::string op_tag) {
    bool any_req = false;
    for (const auto& p : parents) {
        if (p && p->requires_grad()) {
            any_req = true;
            break;
        }
    }
    auto node = std::make_shared<ScalarNode>(value, any_req, std::move(op_tag));
    if (any_req) {
        node->parents_ = std::move(parents);
        node->backward_fn_ = std::move(backward_fn);
    }
    return node;
}

void ScalarNode::accumulate_grad(double delta) noexcept {
    if (requires_grad_) {
        grad_ += delta;
    }
}

void ScalarNode::build_topo(const ScalarPtr& node,
                            std::vector<ScalarPtr>& topo,
                            std::vector<const ScalarNode*>& visited) {
    if (!node) return;
    if (std::find(visited.begin(), visited.end(), node.get()) != visited.end()) {
        return;
    }
    visited.push_back(node.get());
    for (const auto& p : node->parents_) {
        build_topo(p, topo, visited);
    }
    topo.push_back(node);
}

void ScalarNode::backward(bool retain_graph) {
    if (!requires_grad_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "ScalarNode::backward() called on non-differentiable node");
    }

    std::vector<ScalarPtr> topo;
    std::vector<const ScalarNode*> visited;
    build_topo(shared_from_this(), topo, visited);

    for (auto& node : topo) {
        if (!node->parents_.empty() && node.get() != this) {
            node->grad_ = 0.0;
        }
    }
    grad_ = 1.0;

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        ScalarPtr& node = *it;
        if (node->backward_fn_) {
            node->backward_fn_(node->grad_);
        }
        if (!retain_graph && !node->parents_.empty()) {
            node->backward_fn_ = nullptr;
            node->parents_.clear();
        }
    }
}

namespace scalar_ops {

ScalarPtr add(const ScalarPtr& a, const ScalarPtr& b) {
    return ScalarNode::make_op(
        a->value() + b->value(),
        {a, b},
        [a, b](double g) {
            a->accumulate_grad(g);
            b->accumulate_grad(g);
        },
        "add");
}

ScalarPtr sub(const ScalarPtr& a, const ScalarPtr& b) {
    return ScalarNode::make_op(
        a->value() - b->value(),
        {a, b},
        [a, b](double g) {
            a->accumulate_grad(g);
            b->accumulate_grad(-g);
        },
        "sub");
}

ScalarPtr mul(const ScalarPtr& a, const ScalarPtr& b) {
    const double av = a->value();
    const double bv = b->value();
    return ScalarNode::make_op(
        av * bv,
        {a, b},
        [a, b, av, bv](double g) {
            a->accumulate_grad(g * bv);
            b->accumulate_grad(g * av);
        },
        "mul");
}

ScalarPtr div(const ScalarPtr& a, const ScalarPtr& b) {
    const double av = a->value();
    const double bv = b->value();
    if (bv == 0.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "scalar_ops::div division by zero");
    }
    return ScalarNode::make_op(
        av / bv,
        {a, b},
        [a, b, av, bv](double g) {
            a->accumulate_grad(g / bv);
            b->accumulate_grad(-g * av / (bv * bv));
        },
        "div");
}

ScalarPtr neg(const ScalarPtr& a) {
    return ScalarNode::make_op(
        -a->value(),
        {a},
        [a](double g) { a->accumulate_grad(-g); },
        "neg");
}

ScalarPtr pow_const(const ScalarPtr& a, double exponent) {
    const double av = a->value();
    const double out = std::pow(av, exponent);
    return ScalarNode::make_op(
        out,
        {a},
        [a, av, exponent](double g) {
            const double deriv = (exponent == 0.0) ? 0.0 : (exponent * std::pow(av, exponent - 1.0));
            a->accumulate_grad(g * deriv);
        },
        "pow");
}

ScalarPtr exp(const ScalarPtr& a) {
    const double out = std::exp(a->value());
    return ScalarNode::make_op(
        out,
        {a},
        [a, out](double g) { a->accumulate_grad(g * out); },
        "exp");
}

ScalarPtr log(const ScalarPtr& a) {
    const double av = a->value();
    if (av <= 0.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "scalar_ops::log requires positive input");
    }
    return ScalarNode::make_op(
        std::log(av),
        {a},
        [a, av](double g) { a->accumulate_grad(g / av); },
        "log");
}

ScalarPtr tanh(const ScalarPtr& a) {
    const double out = std::tanh(a->value());
    return ScalarNode::make_op(
        out,
        {a},
        [a, out](double g) { a->accumulate_grad(g * (1.0 - out * out)); },
        "tanh");
}

ScalarPtr relu(const ScalarPtr& a) {
    const double av = a->value();
    const double out = av > 0.0 ? av : 0.0;
    return ScalarNode::make_op(
        out,
        {a},
        [a, av](double g) { a->accumulate_grad(av > 0.0 ? g : 0.0); },
        "relu");
}

ScalarPtr silu(const ScalarPtr& a) {
    const double av = a->value();
    const double sig = 1.0 / (1.0 + std::exp(-av));
    const double out = av * sig;
    return ScalarNode::make_op(
        out,
        {a},
        [a, av, sig](double g) {
            const double deriv = sig * (1.0 + av * (1.0 - sig));
            a->accumulate_grad(g * deriv);
        },
        "silu");
}

}  // namespace scalar_ops

ScalarGradCheckResult check_scalar_grad(
    const std::function<ScalarPtr(const std::vector<ScalarPtr>&)>& fn,
    const std::vector<ScalarPtr>& inputs,
    double eps,
    double rel_tol,
    double abs_tol) {
    if (eps <= 0.0 || inputs.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "check_scalar_grad requires eps > 0 and non-empty inputs");
    }
    for (const auto& in : inputs) {
        in->zero_grad();
    }
    ScalarPtr loss = fn(inputs);
    loss->backward(false);

    ScalarGradCheckResult res{};
    res.passed = true;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i]->requires_grad()) continue;
        const double orig = inputs[i]->value();

        inputs[i]->set_value(orig + eps);
        const double f_plus = fn(inputs)->value();

        inputs[i]->set_value(orig - eps);
        const double f_minus = fn(inputs)->value();

        inputs[i]->set_value(orig);

        const double num_grad = (f_plus - f_minus) / (2.0 * eps);
        const double ana_grad = inputs[i]->grad();
        const double abs_err = std::fabs(ana_grad - num_grad);
        const double denom = std::max({std::fabs(ana_grad), std::fabs(num_grad), 1e-12});
        const double rel_err = abs_err / denom;

        res.max_abs_error = std::max(res.max_abs_error, abs_err);
        res.max_rel_error = std::max(res.max_rel_error, rel_err);

        if (abs_err > abs_tol && rel_err > rel_tol) {
            std::ostringstream oss;
            oss << "Scalar input[" << i << "] analytic=" << ana_grad << " numeric=" << num_grad
                << " abs_err=" << abs_err << " rel_err=" << rel_err;
            res.passed = false;
            res.detail = oss.str();
            return res;
        }
    }

    res.detail = "All scalar gradients matched FP64 centered finite differences";
    return res;
}

}  // namespace movin::autograd
