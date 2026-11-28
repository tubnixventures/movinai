# `inference/` — CPU Inference Engine, Constrained Decoding & Interactive CLI Chat

Pure C++20 inference runtime for **MOVIN AI** (`Milestone 9`).

## Implemented Components
- `inference_interface.hpp`: `SamplingParams`, `GenerationStats`, `TokenCallback`, and `IInferenceEngine`.
- `sampler.hpp` / `sampler.cpp`:
  - `Sampler::argmax_token` and `Sampler::sample_token` (temperature scaling, top-$k$, nucleus top-$p$, finite-logit masking, deterministic seeded `std::mt19937_64`).
  - `Utf8StreamBuffer` to buffer incomplete multi-byte UTF-8 sequences emitted across byte-level BPE token boundaries.
- `grammar_fsm.hpp` / `grammar_fsm.cpp`:
  - `JsonGrammarFsm`: deterministic RFC-8259 JSON pushdown automaton and vocabulary logit masker (`compute_allowed_token_mask`, `apply_logit_mask`).
- `inference_engine.hpp` / `inference_engine.cpp`:
  - `CpuInferenceEngine`: FP32 checkpoint loading, KV-cached autoregressive prefill & decode, prefix KV-cache reuse & persistence (`save_kv_prefix` / `load_kv_prefix`), prompt-lookup speculative decoding (`enable_prompt_lookup_speculation`), and JSON grammar-constrained decoding.
  - `ChatSession`: multi-turn conversation formatter integrated with `ProjectMemoryLoader` (`MOVIN.md`) and `ContextCompactor`.
- `chat_main.cpp`: `movin_chat` interactive REPL (`/help`, `/reset`, `/stats`, `/json`, `/temp`, `/max-tokens`, `/save-prefix`, `/exit`) and single-prompt CLI (`--prompt`, `--json`).
