# MOVIN AI Evaluation Specification (`EVALUATION.md`)

MOVIN AI enforces strict empirical verification across every milestone. Fake benchmark numbers or unverified training claims are prohibited.

---

## 1. Engineering & Mathematical Verification Gates

- **Milestone 1 (Current):** Build cleanliness (`-Wall -Wextra -Wpedantic -Wconversion`), sanitizer cleanliness (ASan/UBSan), config validation tests, resource estimator exactness (`1,877,120` params for `MOVIN-TINY`), platform detection, and thread-safe logging.
- **Milestone 2 (Tensor Engine):** Exact scalar vs reference equality across shapes, strides, broadcasting, matmul, softmax, and RMSNorm.
- **Milestone 3 (Autograd):** Finite-difference numerical gradient check across every differentiable op ($\text{rel\_err} < 10^{-4}$).
- **Milestone 4 (Tokenizer):** Lossless UTF-8 round-trip (`decode(encode(s)) == s`) on English, Kiswahili, and multi-language source code.
- **Milestone 5–6 (Transformer & Optimizer):** KV-cache equivalence (`logits_cached == logits_full` within `1e-5`), single-batch overfit sanity test (loss approaches `0.0`).

---

## 2. Model Evaluation Suites (Milestones 8, 10, 11, 12)

1. **Held-Out Language Modeling Perplexity**
   - Reported separately per domain:
     - `val_ppl_en` (English technical & general prose)
     - `val_ppl_sw` (Kiswahili prose & technical explanations)
     - `val_ppl_code` (Held-out multi-language source code)
2. **Code Completion & Repair**
   - Syntax validity and unit-test pass rate on held-out small programming tasks (compile + execute in sandbox).
3. **Bilingual Translation & Instruction Following**
   - English $\leftrightarrow$ Kiswahili technical terminology accuracy and conversational coherence checks.
4. **Quantization Degradation (Milestone 12)**
   - Measure $\Delta\text{PPL} = \text{PPL}_{\text{INT8/INT4}} - \text{PPL}_{\text{FP32}}$, throughput speedup (tokens/sec), and peak RSS reduction side-by-side.
