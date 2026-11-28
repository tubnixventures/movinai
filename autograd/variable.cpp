#include "autograd/variable.hpp"
#include "core/types.hpp"
#include "math/scalar_math.hpp"
#include "tensor/scalar_backend.hpp"

#include <algorithm>
#include <cstring>

namespace movin::autograd {

Variable::Variable(std::shared_ptr<tensor::CpuTensor> data,
                   bool requires_grad,
                   std::string name)
    : data_(std::move(data)), requires_grad_(requires_grad), name_(std::move(name)) {
    if (!data_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Variable requires non-null CpuTensor data");
    }
}

VariablePtr Variable::make_leaf(std::shared_ptr<tensor::CpuTensor> data,
                                bool requires_grad,
                                std::string name) {
    return std::make_shared<Variable>(std::move(data), requires_grad, std::move(name));
}

VariablePtr Variable::make_node(std::shared_ptr<tensor::CpuTensor> data,
                                std::vector<VariablePtr> parents,
                                BackwardFn backward_fn,
                                std::string name) {
    bool any_req = false;
    for (const auto& p : parents) {
        if (p && p->requires_grad()) {
            any_req = true;
            break;
        }
    }
    auto node = std::make_shared<Variable>(std::move(data), any_req, std::move(name));
    if (any_req) {
        node->parents_ = std::move(parents);
        node->backward_fn_ = std::move(backward_fn);
    }
    return node;
}

void Variable::zero_grad() noexcept {
    if (grad_) {
        auto sp = grad_->span_f32();
        std::fill(sp.begin(), sp.end(), 0.0F);
    }
}

void Variable::accumulate_grad(const tensor::CpuTensor& delta) {
    if (!requires_grad_) return;
    if (delta.shape() != data_->shape()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "accumulate_grad shape mismatch: expected " +
                                       data_->shape().to_string() + ", got " +
                                       delta.shape().to_string());
    }
    auto dc_hold = delta.is_contiguous() ? nullptr : delta.contiguous();
    const tensor::CpuTensor& dc = dc_hold ? *dc_hold : delta;

    if (!grad_) {
        grad_ = tensor::CpuTensor::zeros(data_->shape(), core::DType::FP32);
    }
    auto g_span = grad_->span_f32();
    const auto d_span = dc.span_f32();
    math::vec_axpy(1.0F, d_span, g_span);
}

void Variable::build_topo(const VariablePtr& node,
                          std::vector<VariablePtr>& topo,
                          std::vector<const Variable*>& visited) {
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

void Variable::backward(bool retain_graph) {
    if (!requires_grad_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Called backward() on a Variable with requires_grad=false");
    }
    if (data_->numel() != 1) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "backward() requires a 1-element scalar loss tensor");
    }

    std::vector<VariablePtr> topo;
    std::vector<const Variable*> visited;
    build_topo(shared_from_this(), topo, visited);

    for (auto& node : topo) {
        if (!node->parents_.empty() && node.get() != this) {
            node->grad_.reset();
        }
    }
    grad_ = tensor::CpuTensor::ones(data_->shape(), core::DType::FP32);

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        VariablePtr& node = *it;
        if (node->backward_fn_ && node->grad_) {
            node->backward_fn_(*node->grad_);
        }
        if (!retain_graph && !node->parents_.empty()) {
            node->backward_fn_ = nullptr;
            node->parents_.clear();
        }
    }
}

}  // namespace movin::autograd
