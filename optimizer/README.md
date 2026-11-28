# optimizer/ (Implemented: Milestone 6)

Optimization algorithms & schedules in pure C++20:
- `adamw.{hpp,cpp}`: `AdamWOptimizer` with decoupled weight decay (automatically enabled on 2D+ matrices, disabled on 1D RMSNorm scales/biases), bias-corrected first/second moments (`m`, `v`), binary state `save_state` / `load_state`, `compute_global_grad_norm`, `clip_grad_norm`, `scale_gradients`, and `has_non_finite_grad`.
- `lr_scheduler.{hpp,cpp}`: `CosineWarmupScheduler` implementing `ILRScheduler` (linear warmup followed by cosine decay to `min_lr`).
