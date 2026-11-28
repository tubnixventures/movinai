#pragma once

#include "core/config.hpp"
#include "core/types.hpp"
#include "neural/transformer_model.hpp"
#include "optimizer/adamw.hpp"
#include "training/trainer_interface.hpp"

#include <cstdint>
#include <string>

namespace movin::storage {

struct FullCheckpointState {
    training::CheckpointMetadata meta{};
    std::uint64_t dataset_cursor{0};
    std::uint64_t dataset_epoch{0};
    double best_val_loss{1e30};
    std::uint64_t model_config_hash{0};
};

/// Computes deterministic hash of architectural ModelConfig dimensions to catch mismatches.
[[nodiscard]] std::uint64_t compute_model_config_hash(const core::ModelConfig& cfg) noexcept;

/// Atomic CRC32-verified binary checkpoint manager for model weights, AdamW state, and trainer state.
class CheckpointManager {
public:
    static core::Status save_weights(const std::string& weights_path,
                                     const neural::TransformerModel& model);

    static core::Status load_weights(const std::string& weights_path,
                                     neural::TransformerModel& model);

    static core::Status save_checkpoint(const std::string& ckpt_dir,
                                        const neural::TransformerModel& model,
                                        const optimizer::AdamWOptimizer& opt,
                                        const FullCheckpointState& state);

    static core::Status load_checkpoint(const std::string& ckpt_dir,
                                        neural::TransformerModel& model,
                                        optimizer::AdamWOptimizer& opt,
                                        FullCheckpointState& out_state);
};

}  // namespace movin::storage
