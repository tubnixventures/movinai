#include "training/trainer.hpp"
#include "autograd/ops.hpp"
#include "core/logger.hpp"
#include "math/scalar_math.hpp"
#include "storage/checkpoint.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace movin::training {

namespace {

std::string format_step_dir(const std::string& base_dir, std::uint64_t step) {
    std::ostringstream oss;
    oss << "ckpt_step_" << std::setw(6) << std::setfill('0') << step;
    return (std::filesystem::path(base_dir) / oss.str()).string();
}

}  // namespace

void Trainer::set_shard_paths(std::string train_shard_path, std::string val_shard_path) {
    train_shard_path_ = std::move(train_shard_path);
    val_shard_path_ = std::move(val_shard_path);
}

core::Status Trainer::initialize(const core::MovinConfig& cfg) {
    return initialize(cfg, train_shard_path_, val_shard_path_);
}

core::Status Trainer::initialize(const core::MovinConfig& cfg,
                                 const std::string& train_shard_path,
                                 const std::string& val_shard_path) {
    try {
        (void)core::ConfigValidator::validate(cfg);
    } catch (const core::MovinException& ex) {
        return core::Status::error(ex.code(), ex.what());
    }

    if (train_shard_path.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Trainer requires a non-empty train_shard_path");
    }

    cfg_ = cfg;
    train_shard_path_ = train_shard_path;
    val_shard_path_ = val_shard_path;
    current_step_ = 0;
    tokens_seen_ = 0;
    last_loss_ = 0.0;
    best_val_loss_ = 1e30;

    datasets::TokenShardReader train_reader;
    auto st = train_reader.open(train_shard_path_);
    if (!st.ok()) return st;
    if (train_reader.vocab_size() != cfg_.model.vocab_size) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Train shard vocab_size does not match model.vocab_size");
    }

    try {
        train_loader_ = std::make_unique<datasets::PackedBatchLoader>(
            std::move(train_reader), cfg_.training.micro_batch_size, cfg_.training.sequence_length);

        if (!val_shard_path_.empty()) {
            datasets::TokenShardReader val_reader;
            st = val_reader.open(val_shard_path_);
            if (!st.ok()) return st;
            if (val_reader.vocab_size() != cfg_.model.vocab_size) {
                return core::Status::error(core::ErrorCode::ConfigValidationError,
                                           "Val shard vocab_size does not match model.vocab_size");
            }
            val_loader_ = std::make_unique<datasets::PackedBatchLoader>(
                std::move(val_reader), cfg_.training.micro_batch_size, cfg_.training.sequence_length);
        } else {
            val_loader_.reset();
        }

        // Training uses differentiable forward_autograd path; keep online_attention off in forward_inference
        model_ = std::make_unique<neural::TransformerModel>(
            cfg_.model, cfg_.runtime.seed, cfg_.training.online_attention);

        optimizer::AdamWConfig opt_cfg;
        opt_cfg.learning_rate = cfg_.training.learning_rate;
        opt_cfg.beta1 = cfg_.training.beta1;
        opt_cfg.beta2 = cfg_.training.beta2;
        opt_cfg.weight_decay = cfg_.training.weight_decay;
        optimizer_ = std::make_unique<optimizer::AdamWOptimizer>(model_->autograd_parameters(), opt_cfg);

        scheduler_ = std::make_unique<optimizer::CosineWarmupScheduler>(
            cfg_.training.learning_rate,
            cfg_.training.min_learning_rate,
            cfg_.training.warmup_steps,
            cfg_.training.max_steps);
    } catch (const core::MovinException& ex) {
        return core::Status::error(ex.code(), ex.what());
    }

    return core::Status::success();
}

TrainingStepMetrics Trainer::train_step() {
    if (!model_ || !optimizer_ || !scheduler_ || !train_loader_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Trainer::train_step called before initialize()");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::uint32_t accum_steps = cfg_.training.gradient_accumulation_steps();
    auto params = model_->autograd_parameters();

    optimizer_->zero_grad();
    double accum_loss = 0.0;
    std::uint64_t step_tokens = 0;

    for (std::uint32_t micro = 0; micro < accum_steps; ++micro) {
        const auto batch = train_loader_->next_batch();
        auto logits = model_->forward_autograd(batch.inputs);
        auto loss = autograd::ops::cross_entropy(logits, batch.targets);
        accum_loss += static_cast<double>(loss->data()->span_f32()[0]);
        loss->backward(false);
        step_tokens += static_cast<std::uint64_t>(batch.inputs->numel());
    }

    const double mean_loss = accum_loss / static_cast<double>(accum_steps);
    if (accum_steps > 1) {
        optimizer::scale_gradients(params, 1.0F / static_cast<float>(accum_steps));
    }

    ++current_step_;
    const double lr = scheduler_->get_lr(current_step_);
    double pre_clip_norm = 0.0;

    if (optimizer::has_non_finite_grad(params)) {
        core::Logger::instance().warn("trainer", "Skipping optimizer step due to non-finite gradient",
                                      {{"step", std::to_string(current_step_)}});
        optimizer_->zero_grad();
    } else {
        pre_clip_norm = optimizer::clip_grad_norm(params, cfg_.training.grad_clip_norm);
        optimizer_->step(lr);
    }

    tokens_seen_ += step_tokens;
    last_loss_ = mean_loss;

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    TrainingStepMetrics metrics;
    metrics.step = current_step_;
    metrics.loss = mean_loss;
    metrics.perplexity = std::exp(std::min(mean_loss, 20.0));
    metrics.learning_rate = lr;
    metrics.grad_norm = pre_clip_norm;
    metrics.tokens_per_second = (secs > 0.0) ? (static_cast<double>(step_tokens) / secs) : 0.0;
    return metrics;
}

double Trainer::evaluate(std::uint32_t max_batches) {
    if (!model_ || !val_loader_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Trainer::evaluate requires an initialized validation shard");
    }

    const std::uint32_t n_batches = std::max<std::uint32_t>(1, max_batches);
    double total_loss = 0.0;
    const std::size_t V = cfg_.model.vocab_size;

    for (std::uint32_t b = 0; b < n_batches; ++b) {
        const auto batch = val_loader_->next_batch();
        const auto in_span = batch.inputs->span_u32();
        std::vector<std::uint32_t> tok_vec(in_span.begin(), in_span.end());
        auto out = model_->forward(
            tok_vec, cfg_.training.micro_batch_size, cfg_.training.sequence_length, nullptr);
        const auto& logits_t = dynamic_cast<const tensor::CpuTensor&>(*out.logits);
        const auto ls = logits_t.span_f32();
        const auto ts = batch.targets->span_u32();

        double batch_ce = 0.0;
        for (std::size_t i = 0; i < ts.size(); ++i) {
            batch_ce += static_cast<double>(
                math::cross_entropy_single(ls.subspan(i * V, V), ts[i]));
        }
        total_loss += batch_ce / static_cast<double>(ts.size());
    }

    const double val_loss = total_loss / static_cast<double>(n_batches);
    if (val_loss < best_val_loss_) {
        best_val_loss_ = val_loss;
    }
    return val_loss;
}

core::Status Trainer::save_checkpoint(const std::string& dir_path) {
    if (!model_ || !optimizer_ || !train_loader_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Cannot save checkpoint before initialization");
    }
    storage::FullCheckpointState st;
    st.meta.step = current_step_;
    st.meta.tokens_seen = tokens_seen_;
    st.meta.last_loss = last_loss_;
    st.meta.model_name = cfg_.model.name;
    st.meta.dtype = cfg_.model.dtype;
    st.dataset_cursor = train_loader_->cursor();
    st.dataset_epoch = train_loader_->epoch();
    st.best_val_loss = best_val_loss_;
    st.model_config_hash = storage::compute_model_config_hash(cfg_.model);
    return storage::CheckpointManager::save_checkpoint(dir_path, *model_, *optimizer_, st);
}

core::Status Trainer::load_checkpoint(const std::string& dir_path) {
    if (!model_ || !optimizer_ || !train_loader_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Cannot load checkpoint before initialization");
    }
    storage::FullCheckpointState st;
    auto res = storage::CheckpointManager::load_checkpoint(dir_path, *model_, *optimizer_, st);
    if (!res.ok()) return res;

    current_step_ = st.meta.step;
    tokens_seen_ = st.meta.tokens_seen;
    last_loss_ = st.meta.last_loss;
    best_val_loss_ = st.best_val_loss;
    train_loader_->set_state(st.dataset_cursor, st.dataset_epoch);
    return core::Status::success();
}

core::Status Trainer::train() {
    if (!model_ || !optimizer_ || !scheduler_ || !train_loader_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Trainer::train() called before initialize()");
    }

    auto& log = core::Logger::instance();
    while (current_step_ < cfg_.training.max_steps) {
        const auto m = train_step();
        if (step_cb_) {
            step_cb_(m);
        }
        log.info("trainer", "Training step",
                 {{"step", std::to_string(m.step)},
                  {"loss", std::to_string(m.loss)},
                  {"ppl", std::to_string(m.perplexity)},
                  {"lr", std::to_string(m.learning_rate)},
                  {"grad_norm", std::to_string(m.grad_norm)}});

        if (val_loader_ && cfg_.training.eval_interval > 0 &&
            (m.step % cfg_.training.eval_interval) == 0) {
            const double val_loss = evaluate(4);
            log.info("trainer", "Validation evaluation",
                     {{"step", std::to_string(m.step)},
                      {"val_loss", std::to_string(val_loss)},
                      {"val_ppl", std::to_string(std::exp(std::min(val_loss, 20.0)))}});
        }

        if (cfg_.training.checkpoint_interval > 0 &&
            (m.step % cfg_.training.checkpoint_interval) == 0) {
            const std::string ckpt_dir = format_step_dir(cfg_.runtime.storage_dir, m.step);
            auto st = save_checkpoint(ckpt_dir);
            if (!st.ok()) return st;
            log.info("trainer", "Saved checkpoint", {{"dir", ckpt_dir}});
        }
    }
    return core::Status::success();
}

}  // namespace movin::training
