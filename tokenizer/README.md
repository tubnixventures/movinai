# tokenizer/ (Implemented: Milestone 4)

Code-aware, lossless Byte-level BPE tokenizer in pure C++20:
- `tokenizer_interface.hpp`: `ITokenizer`, `TokenizerConfig`, and `SpecialTokens` (`0..7`).
- `bpe_tokenizer.{hpp,cpp}`: `ByteLevelBpeTokenizer` with 256 lossless base bytes (`8..263`), code-aware pre-tokenization (indentation runs, single-digit splitting, operator runs, UTF-8 multibyte word support), deterministic incremental BPE training (`train_from_corpus`, `train_from_files`), special-token literal preservation, `save`/`load` (`tokenizer_config.json`, `merges.txt`, `vocab_preview.json`), and compression fertility metrics (`compute_metrics`).
