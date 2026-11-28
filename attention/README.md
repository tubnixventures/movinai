# attention/ (Implemented: Milestone 5)

Causal Grouped-Query Self-Attention & Prefix KV Cache in pure C++20:
- `kv_cache.{hpp,cpp}`: `KVCache` implementing `IKVCache` with per-layer GQA `[max_context, kv_dim]` tensors, truncation, and hash-verified binary prefix snapshots (`save_prefix` / `load_prefix`).
- `causal_attention.{hpp,cpp}`: `CausalSelfAttention` supporting both end-to-end differentiable autograd (`forward_autograd` with `repeat_kv_heads`, RoPE, and causal masking) and memory-efficient online tiled softmax GQA (`online_gqa_attention`, `forward_inference`).
