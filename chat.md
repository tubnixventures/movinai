# MOVIN AI Chat & Inference Guide (`chat.md`)

> **Milestone 9 Status Note:**
> At **Milestone 9**, `CpuInferenceEngine`, `Sampler`, `Utf8StreamBuffer`, `JsonGrammarFsm`, `ChatSession`, and `movin_chat` are fully implemented and tested in pure C++20. Running against the 120-step `MOVIN-TINY` baseline checkpoint verifies the full neural inference pipeline end-to-end; conversational/code fluency improves in Milestones 10–11 with larger multi-epoch pretraining and SFT. MOVIN AI never uses hardcoded conversational templates or external LLM APIs.

---

## 1. How to Compile MOVIN AI

### Release Build (Recommended for Runtime/Benchmarking)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Debug Build with Sanitizers (Recommended for Development & Testing)
```bash
cmake -S . -B build-debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DMOVIN_ENABLE_SANITIZERS=ON
cmake --build build-debug -j
ctest --test-dir build-debug --output-on-failure
```

---

## 2. How to Verify Configuration & Load Weights

### Configuration Check & Weight Loading
```bash
./build/movin_cli --config configs/movin_tiny.json
./build/movin_chat --config configs/movin_tiny.json
```

### Loading Trained Weights *(Milestone 9 / Milestone 12)*
Once a model checkpoint directory (`ckpt_final/` or `weights.bin`) and tokenizer directory exist:
- Standard FP32 load reads CRC32-verified weights directly into aligned CPU memory buffers.
- Memory-mapped loading (`--mmap`, Milestone 12) will map quantized weight files read-only via OS virtual memory (`mmap` / `MapViewOfFile`).

---

## 3. Starting an Interactive Terminal Conversation *(Milestone 9)*

Interactive REPL against a trained checkpoint and tokenizer:
```bash
./build/movin_chat \
  --config configs/movin_tiny.json \
  --weights ./artifacts/movin_tiny_baseline/ckpt_final \
  --tokenizer ./artifacts/movin_tiny_baseline/tokenizer
```
Non-interactive single-prompt generation (including strict RFC-8259 JSON constrained decoding):
```bash
./build/movin_chat \
  --config configs/movin_tiny.json \
  --weights ./artifacts/movin_tiny_baseline/ckpt_final \
  --tokenizer ./artifacts/movin_tiny_baseline/tokenizer \
  --json --temperature 0.0 --max-new-tokens 64 --prompt '{"tool":'
```
Interactive terminal commands supported in the REPL:
- `/help` — Show session commands
- `/reset` — Clear conversation history and reset the KV cache
- `/stats` — Print prefill/decode latency (tokens/sec), KV cache length, speculative accepted tokens, and process RSS memory
- `/json` — Toggle RFC-8259 JSON grammar-constrained decoding
- `/temp <val>` — Adjust sampling temperature (`0.0` for greedy)
- `/max-tokens <n>` — Adjust `max_new_tokens` per reply
- `/save-prefix <path>` — Persist active KV cache prefix snapshot
- `/exit` | `/quit` — Quit cleanly

---

## 4. Configuring CPU Threads & RAM Limits

Controlled in `configs/movin_tiny.json` under `"runtime"` (and CLI overrides in later milestones):
- `"num_threads": 0` — Automatically uses `Platform::logical_cpu_cores()`, or set explicitly (e.g., `2` or `4`) to leave cores free for desktop apps.
- `"max_ram_mb": 4096` — Hard memory ceiling checked by `ConfigValidator` and enforced by the memory arena allocator (`memory/`, Milestone 2).
- Verify detected host hardware anytime with:
  ```bash
  ./build/movin_cli --system-info
  ```

---

## 5. Configuring Context Length

- `model.max_context_length` (`256` for `MOVIN-TINY`) defines the hard architectural RoPE limit.
- `inference.context_length` (`<= max_context_length`) controls the allocated KV cache size:
  - At `256` tokens in FP32, `MOVIN-TINY` KV cache consumes exactly **1.00 MiB**.

---

## 6. Sampling Settings

Defined in `configs/movin_tiny.json` under `"inference"`:
- `temperature` (`0.7`): Scales logits before softmax ($T = 0.0$ enables deterministic greedy decoding).
- `top_k` (`40`): Restricts candidate pool to the top-$k$ most probable tokens (`0` disables top-$k$).
- `top_p` (`0.9`): Nucleus sampling cumulative probability cutoff.
- `max_new_tokens` (`128`): Maximum tokens generated per turn.
- `seed` (`42` under `runtime.seed`): Deterministic PRNG seed for reproducible sampling.

---

## 7. Streaming Output

When `"stream": true`, `IInferenceEngine::generate` emits each decoded UTF-8 token piece incrementally via `TokenCallback` as soon as the single-token KV-cached decode step finishes, handling multi-byte UTF-8 boundaries cleanly before flushing to `stdout`.

---

## 8. Local Retrieval (RAG) *(Milestone 13)*

When local retrieval (`retrieval/`) is enabled:
- MOVIN AI embeds the user query and retrieves top-$k$ relevant chunks from indexed source code, local Markdown/TXT/HTML/PDF docs, or crawled documentation.
- Retrieved chunks are injected into a clearly delimited context block with `[source: path#chunk]` tags.
- The model is explicitly instructed and trained to distinguish **retrieved evidence** (with citations) from **learned parametric knowledge**.

---

## 9. Agentic Coding, `MOVIN.md`, Hooks & Tool Approval

MOVIN AI incorporates deterministic CPU-native coding-agent safeguards (`agent/`, `tools/`, `security/`, `inference/grammar_fsm.*`):
1. **Repository Memory (`MOVIN.md` & `.movin/rules/*.md`):** Loaded at session start via `ProjectMemoryLoader` and pinned so instructions survive `ContextCompactor` summarization.
2. **Constrained JSON Tool Calls:** `JsonGrammarFsm` masks invalid next-token logits during decoding so tool invocations stay syntactically valid even on compact CPU models.
3. **Sandboxed Search & Surgical Edits:** `CodeSearcher` skips `.git/`, `build/`, and binary files; `SurgicalEditor` enforces Read-Before-Edit, staleness detection, and unique-anchor replacement inside `WorkspaceSandbox`.
4. **Persistent Permissions & Lifecycle Hooks:** `.movin/settings.local.json` (`PermissionEngine`) evaluates `deny > ask > allow` rules, while `HookManager` (`PreToolUse`, `PostToolUse`, `Stop`) enforces deterministic build/test verification before task completion. The full interactive agent loop connects in Milestone 14.

---

## 10. Example Multi-Turn Conversations *(Target Post-Training Behavior, Milestones 9–14)*

> **Disclaimer:** These examples illustrate the **intended target interaction format** after Milestones 9–11 training completes. Milestone 1 does not yet perform neural inference.

**English Software Engineering Example (Target):**
```text
User: Why does std::vector::push_back invalidate iterators?
MOVIN: When size() reaches capacity(), std::vector allocates a larger contiguous buffer,
       moves or copies existing elements to the new storage, and frees the old buffer.
       Any existing pointers, references, or iterators still point to the freed storage.
```

**Kiswahili Technical Conversation Example (Target):**
```text
User: Habari! Nisaidie kuelewa tofauti kati ya stack na heap katika C++.
MOVIN: Habari! Katika C++, stack ni kumbukumbu ya haraka inayotumiwa kwa vigezo vya ndani
       vya function na huachiliwa kiotomatiki function ikimaliza. Heap ni kumbukumbu kubwa
       zaidi inayotolewa wakati wa utekelezaji (kama via std::make_unique) na inahitaji
       umiliki ulio wazi (RAII) ili kuepuka uvujaji wa kumbukumbu.
```

---

## 11. Troubleshooting & Common Errors

| Error / Behavior | Cause | Resolution |
| :--- | :--- | :--- |
| `Unable to open JSON file: configs/movin_tiny.json` | Running binary from inside `build/` without relative path | Pass `--config ../configs/movin_tiny.json` or run from repo root `./build/movin_cli`. |
| `inference.context_length must be in [1, model.max_context_length]` | Requested context exceeds RoPE training limit | Set `inference.context_length <= model.max_context_length`. |
| Garbled UTF-8 characters during streaming *(Milestone 9)* | Incomplete multi-byte UTF-8 sequence across BPE token boundaries | Ensure the streaming UTF-8 accumulator buffers incomplete code points before printing. |
| High RAM warning on startup | `runtime.max_ram_mb` exceeds physical host RAM | Lower `runtime.max_ram_mb` to stay within physical RAM (e.g., `4096` on an 8 GB machine). |
