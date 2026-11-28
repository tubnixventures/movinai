# storage/ (Implemented: Milestone 7)

Atomic binary persistence and checkpoint integrity in pure C++20:
- `checkpoint.{hpp,cpp}`: `CheckpointManager` implementing atomic temp-write + rename persistence for FP32 model weights (`weights.bin` with `MVWT0001` magic + IEEE CRC32), AdamW moment buffers (`optimizer.bin`), and `trainer_state.json` cursor/loss/hash metadata.
