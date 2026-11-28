# autograd/ (Implemented: Milestone 3)

Reverse-mode automatic differentiation engine in pure C++20:
- `scalar_node.{hpp,cpp}`: Node-based scalar computational graph (`ScalarNode`, DAG topological DFS backward pass, `+`, `-`, `*`, `/`, `neg`, `pow_const`, `exp`, `log`, `tanh`, `relu`, `silu`, and FP64 finite-difference verification).
- `variable.{hpp,cpp}`: Tensor-level computational graph `Variable` with topological sorting, gradient accumulation, `zero_grad()`, and `retain_graph` support.
- `ops.{hpp,cpp}`: Differentiable broadcasted arithmetic, reductions, views, batched `matmul`, `linear`, `silu`, `rmsnorm`, `softmax`, `cross_entropy`, `embedding_lookup`, and `apply_rope`.
- `grad_check.{hpp,cpp}`: Centered finite-difference numerical gradient verification (`NumericalGradChecker`).
