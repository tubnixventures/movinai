# datasets/ (Implemented: Milestones 7–8)

Binary dataset packing, trilingual corpora, and resumable streaming loaders in pure C++20:
- `token_shard.{hpp,cpp}`: Atomic `.mvt` token shard writer and CRC32-verified reader (`MVTKN001`).
- `dataset_packer.{hpp,cpp}`: `DatasetPacker` (FNV-1a deduplication, `.txt`/`.jsonl` document packing into train/val `.mvt` shards) and deterministic resumable `PackedBatchLoader`.
- `corpus_builder.{hpp,cpp}`: `CorpusBuilder` loading curated English, Kiswahili, code, and math/debugging `.jsonl` corpora (`datasets/corpora/`), enforcing zero train/validation leakage, training `ByteLevelBpeTokenizer`, and packing train + domain validation shards.
