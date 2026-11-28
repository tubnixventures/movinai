#include "optimizer/adamw.hpp"
#include "math/scalar_math.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_set>

namespace movin::optimizer {

namespace {

constexpr char kOptMagic[8] = {'M', 'V', 'O', 'P', '0', '0', '0', '1'};

}  // namespace

double compute_global_grad_norm(const std::vector<autograd::VariablePtr>& params) {
    double sum_sq = 0.0;
    for (const auto& p : params) {
        if (!p || !p->requires_grad() || !p->grad()) continue;
        const auto gs = p->grad()->span_f32();
        for (const float g : gs) {
            const double dg = static_cast<double>(g);
            sum_sq += dg * dg;
        }
    }
    return std::sqrt(sum_sq);
}

bool has_non_finite_grad(const std::vector<autograd::VariablePtr>& params) {
    for (const auto& p : params) {
        if (!p || !p->requires_grad() || !p->grad()) continue;
        for (const float g : p->grad()->span_f32()) {
            if (!std::isfinite(g)) return true;
        }
    }
    return false;
}

void scale_gradients(const std::vector<autograd::VariablePtr>& params, float scale_factor) {
    for (const auto& p : params) {
        if (!p || !p->requires_grad() || !p->grad()) continue;
        auto gs = p->grad()->span_f32();
        math::vec_scale(gs, scale_factor, gs);
    }
}

double clip_grad_norm(const std::vector<autograd::VariablePtr>& params, double max_norm) {
    const double total_norm = compute_global_grad_norm(params);
    if (max_norm > 0.0 && total_norm > max_norm && std::isfinite(total_norm)) {
        const float factor = static_cast<float>(max_norm / total_norm);
        scale_gradients(params, factor);
    }
    return total_norm;
}

AdamWOptimizer::AdamWOptimizer(std::vector<autograd::VariablePtr> params, AdamWConfig cfg)
    : cfg_(cfg) {
    if (!std::isfinite(cfg.learning_rate) || cfg.learning_rate < 0.0 ||
        cfg.beta1 < 0.0 || cfg.beta1 >= 1.0 ||
        cfg.beta2 < 0.0 || cfg.beta2 >= 1.0 ||
        cfg.eps <= 0.0 || cfg.weight_decay < 0.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid AdamW hyperparameters");
    }

    // Deduplicate parameter pointers (important for tied embeddings)
    std::unordered_set<const autograd::Variable*> seen;
    states_.reserve(params.size());
    for (auto& p : params) {
        if (!p || !p->requires_grad()) continue;
        if (!seen.insert(p.get()).second) continue;

        if (!p->data()->is_contiguous() || p->data()->dtype() != core::DType::FP32) {
            throw core::MovinException(core::ErrorCode::InvalidArgument,
                                       "AdamW requires contiguous FP32 parameter tensors");
        }
        ParamState st;
        st.param = p;
        st.m = tensor::CpuTensor::zeros(p->data()->shape(), core::DType::FP32);
        st.v = tensor::CpuTensor::zeros(p->data()->shape(), core::DType::FP32);
        st.apply_weight_decay = (p->data()->rank() >= 2);
        states_.push_back(std::move(st));
    }
}

void AdamWOptimizer::zero_grad() noexcept {
    for (const auto& st : states_) {
        st.param->zero_grad();
    }
}

void AdamWOptimizer::step() {
    step(cfg_.learning_rate);
}

void AdamWOptimizer::step(double learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate < 0.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "AdamW step received invalid learning_rate");
    }

    ++step_count_;
    const double t = static_cast<double>(step_count_);
    const double bias_corr1 = 1.0 - std::pow(cfg_.beta1, t);
    const double bias_corr2 = 1.0 - std::pow(cfg_.beta2, t);
    const double one_minus_b1 = 1.0 - cfg_.beta1;
    const double one_minus_b2 = 1.0 - cfg_.beta2;

    for (auto& st : states_) {
        if (!st.param->grad()) continue;
        auto ps = st.param->data_mut()->span_f32();
        const auto gs = st.param->grad()->span_f32();
        auto ms = st.m->span_f32();
        auto vs = st.v->span_f32();

        const double wd = st.apply_weight_decay ? cfg_.weight_decay : 0.0;
        const std::size_t n = ps.size();
        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(gs[i]);
            const double m_val = cfg_.beta1 * static_cast<double>(ms[i]) + one_minus_b1 * g;
            const double v_val = cfg_.beta2 * static_cast<double>(vs[i]) + one_minus_b2 * g * g;
            ms[i] = static_cast<float>(m_val);
            vs[i] = static_cast<float>(v_val);

            const double m_hat = m_val / bias_corr1;
            const double v_hat = v_val / bias_corr2;
            const double p_val = static_cast<double>(ps[i]);
            const double update = m_hat / (std::sqrt(v_hat) + cfg_.eps) + wd * p_val;
            ps[i] = static_cast<float>(p_val - learning_rate * update);
        }
    }
}

core::Status AdamWOptimizer::save_state(const std::string& path) const {
    namespace fs = std::filesystem;
    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed creating optimizer state directory: " + ec.message());
        }
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed opening optimizer state file for write: " + path);
    }

    const std::uint64_t n_params = static_cast<std::uint64_t>(states_.size());
    ofs.write(kOptMagic, sizeof(kOptMagic));
    ofs.write(reinterpret_cast<const char*>(&step_count_), sizeof(step_count_));
    ofs.write(reinterpret_cast<const char*>(&n_params), sizeof(n_params));

    for (const auto& st : states_) {
        const std::uint64_t numel = static_cast<std::uint64_t>(st.param->data()->numel());
        ofs.write(reinterpret_cast<const char*>(&numel), sizeof(numel));
        const std::streamsize bytes = static_cast<std::streamsize>(numel * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(st.m->span_f32().data()), bytes);
        ofs.write(reinterpret_cast<const char*>(st.v->span_f32().data()), bytes);
    }

    if (!ofs.good()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed writing optimizer state file: " + path);
    }
    return core::Status::success();
}

core::Status AdamWOptimizer::load_state(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Optimizer state file not found: " + path);
    }

    char magic[8]{};
    ifs.read(magic, sizeof(magic));
    if (!ifs.good() || std::memcmp(magic, kOptMagic, sizeof(kOptMagic)) != 0) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Invalid optimizer state magic header");
    }

    std::uint64_t loaded_step = 0;
    std::uint64_t loaded_params = 0;
    ifs.read(reinterpret_cast<char*>(&loaded_step), sizeof(loaded_step));
    ifs.read(reinterpret_cast<char*>(&loaded_params), sizeof(loaded_params));
    if (!ifs.good() || loaded_params != states_.size()) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Optimizer parameter count mismatch on load");
    }

    for (auto& st : states_) {
        std::uint64_t numel = 0;
        ifs.read(reinterpret_cast<char*>(&numel), sizeof(numel));
        if (!ifs.good() || numel != st.param->data()->numel()) {
            return core::Status::error(core::ErrorCode::ConfigValidationError,
                                       "Optimizer tensor numel mismatch on load");
        }
        const std::streamsize bytes = static_cast<std::streamsize>(numel * sizeof(float));
        ifs.read(reinterpret_cast<char*>(st.m->span_f32().data()), bytes);
        ifs.read(reinterpret_cast<char*>(st.v->span_f32().data()), bytes);
        if (!ifs.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Truncated optimizer moment buffer on load");
        }
    }

    step_count_ = loaded_step;
    return core::Status::success();
}

}  // namespace movin::optimizer
