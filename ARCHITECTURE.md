# MOVIN AI Architecture Specification

## 1. Design Philosophy

MOVIN AI is architected as a modular, layered **C++20** engine with strict separation between:
1. **Core Infrastructure (`core/`)**: Platform introspection, JSON configuration, validation, analytical resource estimation, and structured logging.
2. **Numerical & Autograd Engine (`math/`, `tensor/`, `autograd/`, `memory/`)**: Scalar reference CPU kernels first, followed by cache-aware blocking, multithreading, and optional SIMD (AVX2 / NEON) backends behind `ITensorBackend`.
3. **Model & Optimization (`tokenizer/`, `attention/`, `neural/`, `optimizer/`, `training/`)**: Byte-level BPE tokenizer, decoder-only Transformer with RoPE/RMSNorm/SwiGLU, AdamW, and checkpointing.
4. **Runtime, Compression & Retrieval (`inference/`, `quantization/`, `storage/`, `retrieval/`, `crawler/`)**: KV-cached autoregressive decoding, INT8/INT4 quantization, memory-mapped weights, and local RAG with source attribution.
5. **Agentic Engineering & Safety (`agent/`, `tools/`, `security/`, `api/`, `desktop/`, `mobile/`)**: Structured tool schemas, explicit human approval gates, execution limits, and audit logs.

---

## 2. Target Hardware Constraints & Portability

MOVIN AI targets **CPU-only** execution within an **8 GB RAM** envelope on **Intel/AMD x86-64** (with future **ARM64** deployment in `mobile/`).
Because host OS details can vary across Linux, macOS, and Windows:
- `core::Platform` encapsulates OS detection, logical core counts, physical/available RAM, process RSS, and ISA feature flags (`has_avx2`, `has_neon`).
- File I/O uses `std::filesystem` and standard binary streams in Milestones 1–11; OS-specific `mmap` / `MapViewOfFile` wrappers will reside strictly inside `storage/` behind a single portable `MappedFile` class in Milestone 12.

---

## 3. Initial Model Specification: `MOVIN-TINY`

`configs/movin_tiny.json` defines the baseline architecture:
- **Layers ($L$)**: 4
- **Hidden size ($d_{\text{model}}$)**: 128
- **Attention heads ($H$)**: 4 ($\text{head\_dim } d_h = 32$, even for RoPE rotation pairs)
- **SwiGLU intermediate size ($d_{\text{ff}}$)**: 384 ($3 \times d_{\text{model}}$)
- **Vocabulary ($V$)**: 8,000 byte-level BPE tokens
- **Tied embeddings**: Input token matrix $W_E \in \mathbb{R}^{8000 \times 128}$ is shared with the output projection.
- **Context window ($T_{\max}$)**: 256 tokens

### Exact Parameter Breakdown
| Component | Formula | Parameter Count |
| :--- | :--- | ---: |
| Token Embeddings (tied) | $V \times d_{\text{model}} = 8000 \times 128$ | 1,024,000 |
| Attention ($W_Q, W_K, W_V, W_O$) $\times 4$ | $4 \times (4 \times 128^2)$ | 262,144 |
| SwiGLU FFN ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) $\times 4$ | $4 \times (3 \times 128 \times 384)$ | 589,824 |
| RMSNorm weights ($2L + 1$) | $9 \times 128$ | 1,152 |
| **Total** | | **1,877,120 (~1.88M)** |

### Analytical RAM & Storage Budget (FP32)
With `micro_batch_size = 2`, `sequence_length = 256`, `batch_size = 8` (4 gradient accumulation steps):
- **FP32 Weights**: $1,877,120 \times 4\text{ B} = 7.16\text{ MiB}$
- **FP32 Gradients**: $7.16\text{ MiB}$
- **AdamW First & Second Moments ($m, v$)**: $14.32\text{ MiB}$
- **Micro-batch Activations + Logits (est.)**: $\approx 51.63\text{ MiB}$
- **Total Training RAM (with 32 MiB runtime overhead)**: **~112.3 MiB** (well within 8 GiB RAM)
- **Inference KV Cache (FP32, $T=256$, batch=1)**: $2 \times 4 \times 256 \times 128 \times 4\text{ B} = 1.00\text{ MiB}$
- **Total Inference RAM (est.)**: **~24.2 MiB**
- **Full Training Checkpoint (Weights + AdamW state)**: **~21.5 MiB per snapshot**

### Scaling to `MOVIN-30M` and `MOVIN-1B` (`configs/movin_1b.json`, 1.06B Parameters)
Because all neural dimensions are configuration-driven, the identical C++20 engine scales cleanly to larger hardware:
- **`MOVIN-30M` (`configs/movin_30m.json`)**: $L=10, d=384, H=6, H_{\text{kv}}=2, d_{\text{ff}}=1024, V=16,000, T_{\max}=512$ (**21,880,704 (~21.9M) params**, ~542 MiB train RAM, fits in 8 GB RAM for CPU-only specialist training).
- **`MOVIN-1B` (`configs/movin_1b.json`)**: $L=22, d=2048, H=16, H_{\text{kv}}=4$ (4:1 GQA), $d_{\text{ff}}=5632, V=32,000, T_{\max}=2048$, tied embeddings — **1,057,581,056 (~1.06B) parameters**. With `online_attention=true` and `activation_checkpointing=true`, FP32 training fits on 32–64 GB RAM multi-core machines (~16.99 GiB estimated), while 4:1 GQA caps the 2,048-token FP32 KV cache at **176 MiB** and INT4 inference weights at **~529 MiB**.

---

## 4. Module Boundary & Dependency Graph

```text
core (types, platform, json, config, logger)          <-- Implemented (Milestone 1)
 ├── math, memory, tensor                             <-- Implemented (Milestone 2: Scalar CPU Engine)
 │    └── autograd                                    <-- Implemented (Milestone 3: Scalar & Tensor Autograd)
 ├── tokenizer                                        <-- Implemented (Milestone 4: Code-Aware Byte-Level BPE)
 └── attention, neural                                <-- Implemented (Milestone 5: GQA, Online Attention, Prefix KV & Transformer)
      └── optimizer                                   <-- Implemented (Milestone 6: AdamW, Grad Clip & Cosine/Warmup LR)
           └── datasets, storage, training            <-- Implemented (Milestone 7–8: .mvt Shards, CorpusBuilder, Checkpoints & Trainer)
           └── evaluation                               <-- Implemented (Milestone 8: Domain Perplexity & KV-Cached Probes)
           └── inference                                  <-- Implemented (Milestone 9: Engine, Sampler, FSM, Prompt-Lookup, Chat CLI)
                └── retrieval, crawler                    <-- Milestone 13
                     └── security, tools, agent       <-- Sandbox/Permissions/Hooks/Memory/Search/Edit Implemented; Loop in Milestone 14
                          └── api, desktop, mobile    <-- Milestone 15
```

Every layer depends strictly downward; circular module dependencies are forbidden.

---

## 5. CPU-Only Agentic Reliability Systems (No GPU Required)

1. **Constrained Tool-Call Decoding (`inference/grammar_fsm.*`)**: `JsonGrammarFsm` masks invalid next-token logits to $-\infty$ before sampling so small CPU models cannot emit malformed JSON tool calls.
2. **Project Memory & Pinned Compaction (`agent/project_memory.*`)**: `ProjectMemoryLoader` reads `MOVIN.md` and `.movin/rules/*.md`; `ContextCompactor` summarizes stale unpinned tool traces while preserving pinned rules.
3. **Sandboxed Surgical Editing & Search (`tools/code_search.*`, `security/permissions.*`)**: `WorkspaceSandbox` blocks path/symlink escapes; `SurgicalEditor` enforces Read-Before-Edit, FNV-1a staleness detection, unique-anchor matching, and atomic file writes; `PermissionEngine` persists `.movin/settings.local.json`; `HookManager` runs deterministic `PreToolUse`, `PostToolUse`, and `Stop` checks.
4. **CPU Inference Scaling Path (Milestones 5 & 12)**: Grouped-Query Attention (`num_kv_heads`), prefix KV-cache persistence, online tiled CPU attention, cache-packed INT4 weights, and prompt-lookup speculative decoding.
