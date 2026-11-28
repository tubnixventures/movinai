#pragma once

#include "tensor/cpu_tensor.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace movin::autograd {

class Variable;
using VariablePtr = std::shared_ptr<Variable>;
using BackwardFn = std::function<void(const tensor::CpuTensor& grad_output)>;

/// Computational graph node for reverse-mode automatic differentiation on CPU tensors.
class Variable : public std::enable_shared_from_this<Variable> {
public:
    Variable(std::shared_ptr<tensor::CpuTensor> data,
             bool requires_grad = false,
             std::string name = {});

    [[nodiscard]] static VariablePtr make_leaf(std::shared_ptr<tensor::CpuTensor> data,
                                               bool requires_grad = false,
                                               std::string name = {});

    [[nodiscard]] static VariablePtr make_node(std::shared_ptr<tensor::CpuTensor> data,
                                               std::vector<VariablePtr> parents,
                                               BackwardFn backward_fn,
                                               std::string name = {});

    [[nodiscard]] const std::shared_ptr<tensor::CpuTensor>& data() const noexcept { return data_; }
    [[nodiscard]] std::shared_ptr<tensor::CpuTensor>& data_mut() noexcept { return data_; }

    [[nodiscard]] const std::shared_ptr<tensor::CpuTensor>& grad() const noexcept { return grad_; }
    [[nodiscard]] bool requires_grad() const noexcept { return requires_grad_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    void set_requires_grad(bool req) noexcept { requires_grad_ = req; }
    void zero_grad() noexcept;
    void accumulate_grad(const tensor::CpuTensor& delta);

    /// Runs reverse-mode backpropagation from this scalar (or 1-element) node.
    void backward(bool retain_graph = false);

private:
    std::shared_ptr<tensor::CpuTensor> data_;
    std::shared_ptr<tensor::CpuTensor> grad_;
    bool requires_grad_{false};
    std::vector<VariablePtr> parents_;
    BackwardFn backward_fn_;
    std::string name_;

    static void build_topo(const VariablePtr& node,
                           std::vector<VariablePtr>& topo,
                           std::vector<const Variable*>& visited);
};

}  // namespace movin::autograd
