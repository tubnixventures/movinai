#pragma once

#include "core/config.hpp"
#include "datasets/dataset_packer.hpp"
#include "neural/transformer_model.hpp"
#include "optimizer/adamw.hpp"
#include "optimizer/lr_scheduler.hpp"
#include "training/trainer_interface.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace movin::training {

using StepCallback = std::function<void(const TrainingStepMetrics&)>;

/// End-to-end pure C++20 causal language modeling Trainer implementing ITrainer.
/// Supports micro-batch gradient accumulation, global L2 clipping, CosineWarmup LR,
/// held-out validation perplexity evaluation, and atomic resumable checkpoints.
class Trainer final : public ITrainer {
public:
    void set_shard_paths(std::string train_shard_path, std::string val_shard_path = {});
    void set_step_callback(StepCallback cb) { step_cb_ = std::move(cb); }

    core::Status initialize(const core::MovinConfig& cfg) override;
    core::Status initialize(const core::MovinConfig& cfg,
                            const std::string& train_shard_path,
                            const std::string& val_shard_path = {});

    [[nodiscard]] TrainingStepMetrics train_step();
    [[nodiscard]] double evaluate(std::uint32_t max_batches = 8);

    core::Status train() override;
    core::Status save_checkpoint(const std::string& dir_path) override;
    core::Status load_checkpoint(const std::string& dir_path) override;

    [[nodiscard]] std::uint64_t current_step() const noexcept { return current_step_; }
    [[nodiscard]] std::uint64_t tokens_seen() const noexcept { return tokens_seen_; }
    [[nodiscard]] double last_loss() const noexcept { return last_loss_; }
    [[nodiscard]] double best_val_loss() const noexcept { return best_val_loss_; }

    [[nodiscard]] neural::TransformerModel& model() { return *model_; }
    [[nodiscard]] const neural::TransformerModel& model() const { return *model_; }

private:
    core::MovinConfig cfg_{};
    std::string train_shard_path_{};
    std::string val_shard_path_{};

    std::unique_ptr<neural::TransformerModel> model_{};
    std::unique_ptr<optimizer::AdamWOptimizer> optimizer_{};
    std::unique_ptr<optimizer::CosineWarmupScheduler> scheduler_{};
    std::unique_ptr<datasets::PackedBatchLoader> train_loader_{};
    std::unique_ptr<datasets::PackedBatchLoader> val_loader_{};

    std::uint64_t current_step_{0};
    std::uint64_t tokens_seen_{0};
    double last_loss_{0.0};
    double best_val_loss_{1e30};
    StepCallback step_cb_{};
};

}  // namespace movin::training
