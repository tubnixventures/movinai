# neural/ (Implemented: Milestone 5)

Autoregressive Decoder-Only Transformer in pure C++20:
- `model_interface.hpp`: `ILanguageModel`, `IKVCache`, and `ModelForwardOutput`.
- `transformer_block.{hpp,cpp}`: Pre-RMSNorm decoder block with RoPE causal GQA self-attention, SwiGLU feed-forward network, and residual connections (both differentiable autograd and inference paths).
- `transformer_model.{hpp,cpp}`: Full multi-layer `TransformerModel` supporting tied/untied embeddings, online tiled attention, prefix KV cache, exact `parameter_count()` parity with `ResourceEstimator`, and differentiable `forward_autograd()`.
