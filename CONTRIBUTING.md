# Contributing to MOVIN AI (`CONTRIBUTING.md`)

Thank you for building MOVIN AI. Every contribution must uphold strict C++ systems rigor, mathematical honesty, and milestone discipline.

---

## 1. Non-Negotiable Rules

1. **C++20 Only:** All core engine, training, inference, tokenizer, retrieval, crawler, and tooling code must be written in modern C++20. Do not add Python dependencies.
2. **Zero External LLM Frameworks:** Do not link PyTorch, TensorFlow, llama.cpp, ONNX Runtime, HuggingFace Transformers, or pre-built inference engines.
3. **No Fake Results or Hardcoded Intelligence:** Never hardcode conversational answers, greetings, or synthetic benchmark numbers.
4. **Honest Status Reporting:** Clearly distinguish implemented behavior from planned interfaces.

---

## 2. C++20 Engineering Standards

- **Memory & Resource Safety:** Use RAII, `std::unique_ptr`/`std::shared_ptr`, `std::span`/`std::string_view`, and `[[nodiscard]]`. Avoid raw owning `new`/`delete`.
- **Warnings & Sanitizers:** Code must compile cleanly with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow` and pass CTest with `-DMOVIN_ENABLE_SANITIZERS=ON`.
- **Deterministic Seeds:** Any randomized initialization, shuffling, or sampling must accept an explicit seed (`runtime.seed`).
- **Scalar Reference First:** New numerical kernels must first land as an easily auditable scalar implementation with unit tests before SIMD optimization.

---

## 3. Build & Test Checklist Before Submitting Changes

```bash
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Debug -DMOVIN_ENABLE_SANITIZERS=ON -DMOVIN_WARNINGS_AS_ERRORS=ON
cmake --build build-check -j
ctest --test-dir build-check --output-on-failure
```
