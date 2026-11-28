# MOVIN AI

**MOVIN AI** is an original, CPU-native, RAM-and-storage-based neural language model written from scratch in modern **C++20** with zero Python dependencies and zero external LLM/tensor frameworks (no PyTorch, TensorFlow, llama.cpp, Transformers, ONNX Runtime, or GGUF runtimes).

MOVIN AI is designed to learn **software engineering**, **programming**, **English**, and **Kiswahili** through genuine neural parameter optimization on standard CPU hardware.

---

## Current Project Status: Milestone 1 Complete (Foundation & Interfaces)

> **Important Honesty & Verification Notice:**
> MOVIN AI is currently at **Milestone 1**. No neural network layers have been executed yet, no tokenizer vocabulary has been learned, and **no model weights have been trained**. The executables built in Milestone 1 verify platform detection, configuration parsing/validation, structured logging, interface contracts, and exact analytical resource estimates.

### Implemented Foundation (Milestone 1 + CPU Agentic Harness)
- Full 27-directory repository architecture and C++20 CMake build configuration (`CMakeLists.txt`).
- Portable platform abstraction (`core/platform.*`) for Linux, macOS, and Windows (CPU cores, OS/arch detection, AVX2/NEON detection, physical & available RAM, process RSS).
- Thread-safe structured logger (`core/logger.*`) supporting console and JSON-lines file sinks.
- Strict RFC-8259 JSON parser (`core/json.*`) with zero third-party dependencies.
- Configuration loader, GQA/RoPE-scaling/agent validator, and exact analytical parameter/memory estimator (`core/config.*`, `configs/movin_tiny.json`).
- Deterministic RFC-8259 JSON pushdown FSM for grammar-constrained tool-call decoding (`inference/grammar_fsm.*`).
- Hierarchical repository memory loader (`MOVIN.md`, `.movin/rules/*.md`) and pinned-invariant context compactor (`agent/project_memory.*`).
- Canonical workspace path sandbox, `.movin/settings.local.json` allow/deny/ask permission engine, and deterministic lifecycle hooks (`security/permissions.*`).
- Fast sandboxed literal code searcher (`CodeSearcher`) and Read-Before-Edit atomic `SurgicalEditor` (`tools/code_search.*`).
- Public C++20 module interfaces (`tensor/tensor_interface.hpp`, `tokenizer/tokenizer_interface.hpp`, `neural/model_interface.hpp`, `training/trainer_interface.hpp`, `inference/inference_interface.hpp`).
- Application entry points (`movin_cli`, `movin_train`, `movin_chat`, `movin_config_inspector`) and CTest unit-test suite (`tests/`).

### Remaining Roadmap (Milestones 2–15)
- **Milestone 2:** Scalar CPU tensor engine and mathematical primitives (`tensor/`, `math/`, `memory/`).
- **Milestone 3:** Reverse-mode automatic differentiation and finite-difference gradient verification (`autograd/`).
- **Milestone 4:** Code-aware Byte-level BPE tokenizer trained from scratch on English, Kiswahili, and code (`tokenizer/`).
- **Milestone 5:** Decoder-only Transformer forward pass with RoPE, RMSNorm, SwiGLU, GQA, online tiled attention, and prefix KV cache (`neural/`, `attention/`).
- **Milestone 6:** Backpropagation, AdamW optimizer, gradient clipping, and LR scheduling (`optimizer/`).
- **Milestone 7:** Training pipeline, dataset packing, and binary checkpointing (`training/`, `datasets/`, `storage/`).
- **Milestone 8:** First genuinely trainable small model (`MOVIN-TINY`, 1.88M parameters).
- **Milestone 9:** Interactive CLI chat application with FSM constrained decoding (`inference/`).
- **Milestone 10–11:** Conversational, instruction, English/Kiswahili, and software engineering training (`datasets/`, `evaluation/`).
- **Milestone 12:** INT8/INT4 quantization, cache-packed GEMM, prompt-lookup speculative decoding, mmap weight loading, and AVX2/NEON SIMD (`quantization/`, `storage/`).
- **Milestone 13:** Local AST/LSP-aware retrieval and compliant documentation crawler (`retrieval/`, `crawler/`).
- **Milestone 14:** Full multi-turn agentic loop integrating `ProjectMemoryLoader`, `ContextCompactor`, `SurgicalEditor`, `CodeSearcher`, `PermissionEngine`, `HookManager`, and isolated sub-contexts (`agent/`, `tools/`, `security/`).
- **Milestone 15:** Native desktop and mobile interfaces (`desktop/`, `mobile/`).

---

## Initial Target Architecture: `MOVIN-TINY`

| Hyperparameter | Value |
| :--- | :--- |
| Architecture | Decoder-only Transformer (Pre-RMSNorm, RoPE, SwiGLU) |
| Layers ($L$) | 4 |
| Hidden Dimension ($d_{\text{model}}$) | 128 |
| Attention Heads ($H$) | 4 ($d_h = 32$) |
| SwiGLU Intermediate Dimension ($d_{\text{ff}}$) | 384 |
| Vocabulary Size ($V$) | 8,000 (Byte-level BPE) |
| Embeddings | Tied input embedding & LM head |
| Context Length ($T_{\max}$) | 256 tokens |
| Training Precision | FP32 |
| **Exact Parameter Count** | **1,877,120 (~1.88M)** |

---

## Quick Build & Verification (Milestone 1)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/movin_cli --config configs/movin_tiny.json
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
