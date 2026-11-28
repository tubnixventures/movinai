# MOVIN AI Training Guide (`train.md`)

> **Milestone 8 Status Note:**
> At **Milestone 8**, the pure C++20 tensor engine, autograd, Byte-level BPE tokenizer, causal GQA/RoPE/SwiGLU Transformer, AdamW + CosineWarmup optimizer, `.mvt` shard packer (`CorpusBuilder` / `DatasetPacker`), atomic CRC32 `CheckpointManager`, `Trainer`, and `Evaluator` are all implemented and tested. `movin_train` and `movin_baseline` execute full CPU training and domain-separated evaluation runs.

---

## 1. System Requirements

### Baseline Hardware Target
- **CPU:** x86-64 (Intel/AMD) or ARM64 (future mobile target); CPU-only, no GPU required.
- **RAM:** 8 GB physical RAM recommended (MOVIN-TINY FP32 training uses ~112 MiB; larger datasets/tokenizers benefit from OS page cache headroom).
- **Storage:**
  - Source + Release build artifacts: ~100 MB
  - Tokenized datasets (pretraining + SFT): 200 MB – 5 GB depending on corpus size
  - Checkpoints (`MOVIN-TINY` weights + AdamW states): ~21.5 MiB per checkpoint
- **Software Toolchain:**
  - C++20 compiler (`g++ >= 11`, `clang++ >= 14`, or MSVC 2022)
  - `cmake >= 3.20`
  - Standard POSIX / Win32 threads (no Python, no PyTorch, no external ML libraries)

---

## 2. Dataset Preparation & Data Formats

MOVIN AI uses pure C++ data pipelines (`datasets/`, planned for Milestones 7, 10, 11).

### Supported Input Formats
1. **Plain Raw Text (`.txt`)** — UTF-8 documents separated by `<|endoftext|>` / EOS token boundaries for causal pretraining.
2. **JSON Lines (`.jsonl`)** — Structured records for bilingual alignment, instruction tuning, and multi-turn chat:
   ```json
   {"id": "sw-en-0001", "lang": "sw", "domain": "programming", "text": "..."}
   ```
   For supervised fine-tuning (SFT) and multi-turn conversations:
   ```json
   {
     "messages": [
       {"role": "system", "content": "You are a careful software engineer."},
       {"role": "user", "content": "Eleza maana ya pointer katika C++."},
       {"role": "assistant", "content": "Katika C++, pointer ni kigezo kinachohifadhi anwani ya kumbukumbu..."}
     ]
   }
   ```
3. **Source Code Repositories** — Filtered C++, C, Rust, Python, Java, JS/TS, Go, SQL, Bash, and Markdown files stored with repository/path metadata (loss masked or formatted cleanly).

### Packed Binary Shard Format (Milestone 7)
Once tokenized by the C++ Byte-level BPE tokenizer, training sequences are packed into flat little-endian `uint32_t` token shard files (`.mvt` — MOVIN Token Shard) with a fixed header (magic bytes, version, vocab size, token count, CRC32 checksum) so training streams directly from disk/mmap with minimal RAM.

---

## 3. Tokenizer Training (Milestone 4)

MOVIN AI trains a custom **Byte-level BPE** tokenizer directly in C++:
- Base alphabet: 256 raw byte tokens + special tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`, plus chat/tool delimiters `<|user|>`, `<|assistant|>`, `<|system|>`, `<|tool_call|>`, `<|tool_result|>`).
- Target vocabulary for `MOVIN-TINY`: `8,000` merges/tokens.
- Corpus balance during tokenizer training:
  - ~40% English prose & technical documentation
  - ~35% Source code (multi-language indentation, brackets, operators)
  - ~25% Kiswahili prose, technical explanations, and bilingual pairs (preventing excessive token fragmentation in Kiswahili agglutinative morphology).

---

## 4. Pretraining Workflow (Milestones 7–8)

1. **Validate configuration & host capacity:**
   ```bash
   ./build/movin_cli --config configs/movin_tiny.json --check-config
   ```
2. **Train Byte-level BPE tokenizer** *(Milestone 4)* on balanced English + Kiswahili + code text.
3. **Pre-tokenize and pack corpora** *(Milestone 7)* into `.mvt` training and validation shards (95% train / 5% held-out validation).
4. **Launch FP32 pretraining** *(Milestone 7–8)* with deterministic seed (`seed: 42`), warmup (`200` steps), cosine LR decay, and periodic validation evaluation.
5. **Monitor loss & perplexity curves** logged to console and structured JSONL logs; never trust unverified training runs without held-out validation loss reduction.

---

## 5. Hyperparameter Explanations (`configs/movin_tiny.json`)

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `vocab_size` | `8000` | BPE vocabulary size; balances embedding RAM ($V \times 128$) against token fertility for English, Kiswahili, and code. |
| `hidden_dim` | `128` | Residual stream width $d_{\text{model}}$. |
| `num_layers` | `4` | Stacked decoder Transformer blocks. |
| `num_heads` | `4` | Self-attention heads ($d_h = 32$, even for RoPE pairs). |
| `intermediate_dim` | `384` | SwiGLU hidden projection width ($3 d_{\text{model}}$). |
| `max_context_length` | `256` | Maximum RoPE sequence window during pretraining. |
| `learning_rate` | `3e-4` | Peak AdamW step size after warmup. |
| `min_learning_rate` | `3e-5` | Cosine decay floor ($0.1 \times \eta_{\max}$). |
| `weight_decay` | `0.1` | Decoupled L2 regularization on 2D weight matrices. |
| `beta1`, `beta2` | `0.9`, `0.95` | AdamW first/second moment decay coefficients. |
| `grad_clip_norm` | `1.0` | Global L2 gradient clipping threshold to prevent spikes. |
| `warmup_steps` | `200` | Linear ramp steps from $0 \to \eta_{\max}$. |

---

## 6. Batch Size, Sequence Length & Gradient Accumulation

In `configs/movin_tiny.json`:
- `batch_size = 8` sequences per optimizer step (`8 * 256 = 2,048` tokens/step).
- `micro_batch_size = 2` sequences held in RAM simultaneously.
- `gradient_accumulation_steps = batch_size / micro_batch_size = 4`.

`ConfigValidator` enforces `batch_size % micro_batch_size == 0` and `sequence_length <= max_context_length`. Lowering `micro_batch_size` to `1` cuts peak activation RAM roughly in half while keeping mathematical equivalence via gradient accumulation.

---

## 7. Checkpoint Management & Resuming Interrupted Training

Checkpoints (`storage/`, Milestone 7) are written atomically (write to temporary file, flush, verify CRC32, rename) into `runtime.storage_dir`:
- `weights.bin`: Model parameters in FP32.
- `optimizer.bin`: AdamW `m` and `v` state tensors + step counter.
- `trainer_state.json`: Dataset shard offset, PRNG state, best validation loss, and config hash.

Resuming interrupted training reloads weights, optimizer moments, LR step index, and exact dataset cursor so resumed trajectories remain reproducible.

---

## 8. Specialization Stages (Milestones 10–11)

1. **Stage 1 — General Pretraining:** English, Kiswahili, ordinary conversational prose (so greetings and natural dialogue emerge from learned weights, never hardcoded rules), and basic code syntax.
2. **Stage 2 — Domain-Adaptive Pretraining:** Software engineering corpora (C++, Rust, Python, JS/TS, Go, SQL, Linux/Windows shells, Docker/K8s, math/algorithms, security, and technical documentation).
3. **Stage 3 — Supervised Fine-Tuning (SFT):** Instruction-following, multi-turn chat, debugging traces, code repair diffs, mathematical reasoning, and English ↔ Kiswahili technical translation (loss computed only on assistant response tokens).
4. **Stage 4 — Preference Optimization (Experimental):** Margin-based / DPO-style preference tuning on verified passing vs failing code patches.

---

## 9. English & Kiswahili Data Preparation

- Enforce strict UTF-8 normalization (NFC) without corrupting Kiswahili diacritics/apostrophes or code indentation.
- Dedup documents using exact and MinHash/SimHash deduplication before training.
- Include parallel English–Kiswahili sentences and bilingual technical explanations so shared concepts align in the 128-dim embedding space.
- Track per-language held-out perplexity separately (`eval_en_ppl`, `eval_sw_ppl`, `eval_code_ppl`) so improvements in code do not silently degrade Kiswahili fluency.

---

## 10. Evaluation During Training

- Periodic validation loss & perplexity every `eval_interval` steps (`250`).
- Deterministic qualitative probes (unseeded greedy completion on fixed held-out prompts) logged cleanly to observe actual model progression from random noise $\to$ byte patterns $\to$ words $\to$ coherent syntax.

---

## 11. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `ConfigValidationError: hidden_dim must be divisible by num_heads` | Incompatible architecture dimensions | Choose `hidden_dim = num_heads * head_dim` with even `head_dim`. |
| `Estimated training RAM exceeds runtime.max_ram_mb` | `micro_batch_size` or `sequence_length` too high | Reduce `micro_batch_size` (e.g. `2 -> 1`) and increase `batch_size / micro_batch_size`. |
| Loss becomes `NaN` (Milestones 6–8) | Learning rate too high or missing gradient clip | Verify `grad_clip_norm <= 1.0`, inspect numerical gradient tests, lower `learning_rate`. |
| High Kiswahili perplexity vs English | Imbalanced tokenizer/training corpus | Increase Kiswahili share in tokenizer & pretraining mix. |

---

## 12. Example C++ Training Commands

### Available Training & Baseline Commands (Milestones 7–8)
```bash
# Build Release targets
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release -DMOVIN_WARNINGS_AS_ERRORS=ON
cmake --build build_release -j

# Validate configuration and print exact RAM/FLOPs estimates
./build_release/movin_train --config configs/movin_tiny.json

# Train & evaluate MOVIN-TINY (1.88M params) end-to-end on curated EN/SW/Code corpora
./build_release/movin_baseline --config configs/movin_tiny.json --artifacts-dir ./artifacts/movin_tiny_baseline

# Direct shard-based training / resume
./build_release/movin_train \
  --config configs/movin_tiny.json \
  --train-shards ./artifacts/movin_tiny_baseline/train.mvt \
  --val-shards ./artifacts/movin_tiny_baseline/val.mvt \
  --resume ./artifacts/movin_tiny_baseline/ckpt_final
```

---

## 13. Estimating RAM, Storage, Compute & Training Time

For a decoder-only Transformer with $N_{\text{non-emb}}$ matrix parameters and $N_{\text{total}}$ total parameters:

1. **RAM (FP32 AdamW):**
   $$\text{RAM}_{\text{train}} \approx 16 \cdot N_{\text{total}} + \text{Activations}(B_{\text{micro}}, T) + 32\text{ MiB}$$
   For `MOVIN-TINY` ($N = 1,877,120$, $B_{\text{micro}}=2$, $T=256$): **~112.3 MiB**.

2. **Compute per Training Token (Forward + Backward):**
   Using the standard $6N$ approximation ($2N$ forward + $4N$ backward):
   - Forward FLOPs/token (from `ResourceEstimator`): $\approx 3.89 \times 10^6$ FLOPs/token.
   - Forward + Backward FLOPs/token: $\approx 1.17 \times 10^7$ FLOPs/token.

3. **Training Time Estimate on x86-64 CPU:**
   - Conservative scalar C++ throughput on 2–4 cores: ~1–3 GFLOP/s $\Rightarrow$ ~85–250 tokens/sec.
   - Optimized AVX2 + multithreaded C++ throughput (Milestone 12): ~15–40 GFLOP/s $\Rightarrow$ ~1,300–3,400 tokens/sec.
   - Example: Training `MOVIN-TINY` on 20M tokens (`~9,765` steps at `2,048` tokens/step):
     - At 1,500 tokens/sec (AVX2): $\frac{2 \times 10^7}{1500} \approx 3.7\text{ hours}$.
     - At 200 tokens/sec (scalar reference): $\approx 27.8\text{ hours}$.
   - **Realism check:** CPU-only training cannot match multi-GPU frontier models; `MOVIN-TINY` is intentionally sized so real end-to-end learning experiments complete in hours on an 8 GB CPU laptop.
