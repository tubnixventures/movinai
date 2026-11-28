# MOVIN AI

**MOVIN AI** is an original, CPU-native, RAM-and-storage-based neural language model written from scratch in modern **C++20** with zero Python dependencies and zero external LLM/tensor frameworks (no PyTorch, TensorFlow, llama.cpp, Transformers, ONNX Runtime, or GGUF runtimes).

MOVIN AI is designed to learn **software engineering**, **programming**, **English**, and **Kiswahili** through genuine neural parameter optimization on standard CPU hardware.

---

## Current Project Status: Milestone 9 Complete (Interactive CLI Chat & Constrained Decoding)

> **Important Honesty & Verification Notice:**
> MOVIN AI is currently at **Milestone 9**. All core neural, training, evaluation, and interactive CPU inference subsystems (`inference/`, `movin_chat`) are implemented and verified in pure C++20. Interactive chat can run immediately against the 120-step `MOVIN-TINY` (`1,877,120` params) baseline checkpoint (`artifacts/movin_tiny_baseline/`); full conversational/code fluency requires larger multi-epoch pretraining and SFT in Milestones 10–11.

### Implemented Foundation (Milestones 1–9 + CPU Agentic Harness)
- Full 27-directory repository architecture and C++20 CMake build configuration (`CMakeLists.txt`).
- Portable platform abstraction (`core/platform.*`) for Linux, macOS, and Windows (CPU cores, OS/arch detection, AVX2/NEON detection, physical & available RAM, process RSS).
- Thread-safe structured logger (`core/logger.*`) supporting console and JSON-lines file sinks.
- Strict RFC-8259 JSON parser (`core/json.*`) with zero third-party dependencies.
- Configuration loader, GQA/RoPE-scaling/agent validator, and exact analytical parameter/memory estimator (`core/config.*`, `configs/movin_*.json`).
- **64-byte aligned RAII allocator & atomic RAM budget tracker** (`memory/aligned_allocator.*`).
- **Scalar reference math primitives** (`math/scalar_math.*`): GEMM (`nn`, `nt`, `tn`), RMSNorm, SiLU, GELU, stable softmax/log-softmax, cross-entropy, and RoPE rotation tables.
- **CPU tensor engine** (`tensor/cpu_tensor.*`, `tensor/scalar_backend.*`): zero-copy `reshape`/`transpose`/`slice` views, deterministic seeded `randn`, NumPy-style broadcasting (`add`, `sub`, `mul`, `div`), batched N-D `matmul`, `linear`, axis reductions (`sum`, `mean`, `max`), `embedding_lookup`, `rmsnorm`, `silu`, `softmax`, `cross_entropy`, and `apply_rope_inplace`.
- **Reverse-mode autograd & numerical gradient verification** (`autograd/scalar_node.*`, `autograd/variable.*`, `autograd/ops.*`, `autograd/grad_check.*`): Node-based scalar computational graph (`ScalarNode`) and tensor DAG (`Variable`), broadcasting unreduction, differentiable `add`/`sub`/`mul`/`div`/`scale`, reductions, views, batched `matmul`, `linear`, `silu`, `rmsnorm`, `softmax`, `cross_entropy`, `embedding_lookup`, `apply_rope`, and finite-difference verification (`NumericalGradChecker`, `check_scalar_grad`).
- **Code-aware Byte-level BPE tokenizer** (`tokenizer/bpe_tokenizer.*`): 256 lossless base byte tokens (`8..263`), special tool/control tokens (`0..7`), code-aware pre-tokenization (indentation runs, split digits, multi-char operators, UTF-8 Kiswahili/English word chunks), deterministic incremental BPE training, `save`/`load` persistence, and compression fertility metrics.
- **Causal GQA, online tiled softmax & prefix KV cache** (`attention/causal_attention.*`, `attention/kv_cache.*`): Differentiable GQA self-attention, O(1)-score-memory online softmax tiling, and hash-verified binary prefix KV snapshots.
- **Decoder-only Transformer architecture** (`neural/transformer_block.*`, `neural/transformer_model.*`): Pre-RMSNorm, RoPE, GQA, SwiGLU, residual connections, tied/untied embeddings, exact `ResourceEstimator` parameter parity (`1,877,120` on `MOVIN-TINY`), inference + differentiable autograd forward passes.
- **Optimization & learning-rate schedule** (`optimizer/adamw.*`, `optimizer/lr_scheduler.*`): Decoupled `AdamWOptimizer` (weight decay restricted to 2D+ matrices), global L2 `clip_grad_norm`, `scale_gradients`, NaN/Inf detection, binary optimizer state persistence, and `CosineWarmupScheduler`.
- **Dataset packing & streaming loaders** (`datasets/token_shard.*`, `datasets/dataset_packer.*`): IEEE CRC32-verified atomic `.mvt` token shards (`MVTKN001`), FNV-1a document deduplication, `.txt`/`.jsonl` packing into train/validation splits, and resumable `PackedBatchLoader`.
- **Atomic checkpointing & full training loop** (`storage/checkpoint.*`, `training/trainer.*`, `training/train_main.cpp`): CRC32-verified atomic `weights.bin`/`optimizer.bin`/`trainer_state.json`, gradient accumulation, held-out perplexity evaluation, and exact interrupted-run resume.
- **Trilingual corpus curation & evaluation (`datasets/corpus_builder.*`, `datasets/corpora/*.jsonl`, `evaluation/evaluator.*`, `training/baseline_runner.cpp`)**: Strict train/validation hash isolation across English, Kiswahili, code, and math/debugging corpora, domain-separated perplexity (`val_ppl_en`, `val_ppl_sw`, `val_code`), KV-cached greedy probing, and `eval_report.json` export.
- **Interactive CPU inference engine & CLI chat (`inference/sampler.*`, `inference/inference_engine.*`, `inference/chat_main.cpp`)**: FP32 checkpoint loading, KV-cached prefill/decode with prefix reuse, deterministic greedy/temp/top-$k$/top-$p$ sampling, `Utf8StreamBuffer`, prompt-lookup speculative decoding, `JsonGrammarFsm` RFC-8259 constrained decoding, `ChatSession` (`MOVIN.md` pinned context + `ContextCompactor`), and `movin_chat` interactive REPL + single-prompt mode.
- Deterministic RFC-8259 JSON pushdown FSM for grammar-constrained tool-call decoding (`inference/grammar_fsm.*`).
- Hierarchical repository memory loader (`MOVIN.md`, `.movin/rules/*.md`) and pinned-invariant context compactor (`agent/project_memory.*`).
- Canonical workspace path sandbox, `.movin/settings.local.json` allow/deny/ask permission engine, and deterministic lifecycle hooks (`security/permissions.*`).
- Fast sandboxed literal code searcher (`CodeSearcher`) and Read-Before-Edit atomic `SurgicalEditor` (`tools/code_search.*`).
- Public C++20 module interfaces (`tensor/tensor_interface.hpp`, `tokenizer/tokenizer_interface.hpp`, `neural/model_interface.hpp`, `training/trainer_interface.hpp`, `inference/inference_interface.hpp`).
- Application entry points (`movin_cli`, `movin_train`, `movin_baseline`, `movin_chat`, `movin_config_inspector`) and CTest unit-test suite (`tests/`).

### Remaining Roadmap (Milestones 10–15)
- **Milestone 10–11:** Conversational, instruction, English/Kiswahili, and software engineering training (`datasets/`, `evaluation/`).
- **Milestone 12:** INT8/INT4 quantization, cache-packed GEMM, mmap weight loading, and AVX2/NEON SIMD (`quantization/`, `storage/`).
- **Milestone 13:** Local AST/LSP-aware retrieval and compliant documentation crawler (`retrieval/`, `crawler/`).
- **Milestone 14:** Full multi-turn agentic loop integrating `ProjectMemoryLoader`, `ContextCompactor`, `SurgicalEditor`, `CodeSearcher`, `PermissionEngine`, `HookManager`, and isolated sub-contexts (`agent/`, `tools/`, `security/`).
- **Milestone 15:** Native desktop and mobile interfaces (`desktop/`, `mobile/`).

---

## Model Configuration Profiles (Configuration-Driven Scaling)

MOVIN AI separates engine code from model dimensions, providing three validated profiles:

| Profile | Config File | Layers ($L$) | $d_{\text{model}}$ | Q / KV Heads | $d_{\text{ff}}$ | Vocab ($V$) | Context | Exact Parameters | Est. Train RAM (FP32) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `MOVIN-TINY` | `configs/movin_tiny.json` | 4 | 128 | 4 / 4 | 384 | 8,000 | 256 | **1,877,120 (~1.88M)** | ~112 MiB |
| `MOVIN-30M` | `configs/movin_30m.json` | 10 | 384 | 6 / 2 | 1,024 | 16,000 | 512 | **21,880,704 (~21.9M)** | ~542 MiB |
| **`MOVIN-1B`** | **`configs/movin_1b.json`** | **22** | **2048** | **16 / 4** | **5,632** | **32,000** | **2,048** | **1,057,581,056 (~1.06B)** | **~16.99 GiB*** |

*\*`MOVIN-1B` enables `online_attention` + `activation_checkpointing` + 4:1 GQA (`176 MiB` KV cache) for high-RAM multi-core servers, and fits INT4 inference (~529 MiB weights) on 8 GB RAM machines once trained.*

---

## Quick Build & Verification

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/movin_cli --config configs/movin_tiny.json
./build/movin_baseline --config configs/movin_tiny.json --max-steps 120 --seq-len 64 --batch-size 4 --micro-batch-size 2 --learning-rate 0.003 --min-learning-rate 0.0003 --warmup-steps 12
```

---

## Documentation Index

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — System design, module boundaries, memory model, and hardware targets
- [`MATHEMATICS.md`](MATHEMATICS.md) — Exact equations for RoPE, RMSNorm, SwiGLU, attention, cross-entropy, and AdamW
- [`train.md`](train.md) — End-to-end training workflow, resource estimation, and Milestone status
- [`chat.md`](chat.md) — Compilation, runtime limits, inference settings, retrieval, and agentic workflow
- [`DATASET_GUIDE.md`](DATASET_GUIDE.md) — Dataset curation for software engineering, English, and Kiswahili
- [`EVALUATION.md`](EVALUATION.md) — Perplexity, numerical gradient checks, code, and bilingual evaluation
- [`SECURITY.md`](SECURITY.md) — Sandboxing, tool permission model, crawler ethics, and audit logging
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — C++20 coding standards, warning/sanitizer gates, and milestone discipline
