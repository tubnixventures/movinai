# MOVIN AI Dataset Guide (`DATASET_GUIDE.md`)

This guide defines the corpus engineering, licensing hygiene, bilingual balancing, and preprocessing standards for MOVIN AI (`datasets/`, Milestones 7, 10, 11).

---

## 1. Domain Coverage Targets

To specialize MOVIN AI in software engineering, English, and Kiswahili without hardcoded rules, training corpora are structured across four pillars:

1. **Ordinary & Conversational Language (English + Kiswahili)**
   - Natural greetings, everyday dialogue, explanations, and multi-turn conversations so conversational fluency is genuinely learned from neural weights.
   - Parallel English–Kiswahili corpora and technical glossaries.
2. **Programming Languages & Systems**
   - C++, C, Rust, Python, Java, JavaScript, TypeScript, Go, PHP, Kotlin, Swift, SQL, HTML, CSS.
   - Linux/Windows OS concepts, Bash, PowerShell, CMD, Docker, Kubernetes, Git, CI/CD, networking, databases, and embedded firmware.
3. **Debugging, Code Repair & Software Engineering**
   - Compiler error $\to$ root cause $\to$ minimal diff patch examples.
   - Unit test failures, stack-trace diagnosis, memory-safety reviews (RAII, leaks, bounds errors).
4. **Mathematics & Reasoning**
   - Step-by-step arithmetic, linear algebra, calculus, probability, statistics, and algorithm complexity derivations.

---

## 2. Data Quality & Hygiene Pipeline (Pure C++)

All preprocessing tools are implemented in C++ (`datasets/`):
- **Encoding Validation:** Reject invalid byte sequences or normalize cleanly to UTF-8.
- **Exact & Near-Duplicate Removal:** SHA-256 exact hash deduplication + SimHash/MinHash filtering.
- **PII & Secret Scrubbing:** Strip private API keys, tokens, passwords, and personal emails before packing shards.
- **License & Attribution Tracking:** Record source license (`MIT`, `Apache-2.0`, `BSD`, `CC-BY`, permissive documentation) in dataset manifests.
- **Train / Validation Split Integrity:** Split strictly at the repository or document level (`95%` train / `5%` val) so validation sequences never leak into training shards.

---

## 3. Recommended Curriculum Proportions

| Stage | English Prose | Kiswahili | Code & SE | Math & Debugging |
| :--- | ---: | ---: | ---: | ---: |
| Pretraining (Milestone 8/11) | 35% | 25% | 30% | 10% |
| Domain-Adaptive SE (Milestone 11) | 20% | 15% | 50% | 15% |
| Supervised Fine-Tuning (Milestone 10–11) | 25% | 25% | 30% | 20% |
