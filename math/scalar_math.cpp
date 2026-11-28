#include "math/scalar_math.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace movin::math {

namespace {

void check_same_size(std::size_t a, std::size_t b, const char* op) {
    if (a != b) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   std::string(op) + ": span size mismatch (" +
                                       std::to_string(a) + " vs " + std::to_string(b) + ")");
    }
}

}  // namespace

void vec_add(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    check_same_size(a.size(), b.size(), "vec_add");
    check_same_size(a.size(), out.size(), "vec_add");
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + b[i];
    }
}

void vec_sub(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    check_same_size(a.size(), b.size(), "vec_sub");
    check_same_size(a.size(), out.size(), "vec_sub");
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] - b[i];
    }
}

void vec_mul(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    check_same_size(a.size(), b.size(), "vec_mul");
    check_same_size(a.size(), out.size(), "vec_mul");
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] * b[i];
    }
}

void vec_div(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    check_same_size(a.size(), b.size(), "vec_div");
    check_same_size(a.size(), out.size(), "vec_div");
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] / b[i];
    }
}

void vec_scale(std::span<const float> a, float alpha, std::span<float> out) {
    check_same_size(a.size(), out.size(), "vec_scale");
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] * alpha;
    }
}

void vec_axpy(float alpha, std::span<const float> x, std::span<float> y) {
    check_same_size(x.size(), y.size(), "vec_axpy");
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] += alpha * x[i];
    }
}

float dot_product(std::span<const float> a, std::span<const float> b) {
    check_same_size(a.size(), b.size(), "dot_product");
    double acc = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

double sum_f64(std::span<const float> a) {
    double acc = 0.0;
    for (const float v : a) {
        acc += static_cast<double>(v);
    }
    return acc;
}

float mean_val(std::span<const float> a) {
    if (a.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "mean_val on empty span");
    }
    return static_cast<float>(sum_f64(a) / static_cast<double>(a.size()));
}

float max_val(std::span<const float> a) {
    if (a.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument, "max_val on empty span");
    }
    float best = -std::numeric_limits<float>::infinity();
    for (const float v : a) {
        if (v > best) best = v;
    }
    return best;
}

float l2_norm(std::span<const float> a) {
    double sq_sum = 0.0;
    for (const float v : a) {
        const double dv = static_cast<double>(v);
        sq_sum += dv * dv;
    }
    return static_cast<float>(std::sqrt(sq_sum));
}

void silu_forward(std::span<const float> x, std::span<float> out) {
    check_same_size(x.size(), out.size(), "silu_forward");
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        const double sig = 1.0 / (1.0 + std::exp(-v));
        out[i] = static_cast<float>(v * sig);
    }
}

void silu_backward_elem(std::span<const float> x,
                        std::span<const float> grad_out,
                        std::span<float> grad_in) {
    check_same_size(x.size(), grad_out.size(), "silu_backward_elem");
    check_same_size(x.size(), grad_in.size(), "silu_backward_elem");
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        const double sig = 1.0 / (1.0 + std::exp(-v));
        const double dsilu = sig * (1.0 + v * (1.0 - sig));
        grad_in[i] = static_cast<float>(static_cast<double>(grad_out[i]) * dsilu);
    }
}

void gelu_forward(std::span<const float> x, std::span<float> out) {
    check_same_size(x.size(), out.size(), "gelu_forward");
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        out[i] = static_cast<float>(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
    }
}

void rmsnorm_forward(std::span<const float> x,
                     std::span<const float> gamma,
                     std::span<float> out,
                     float eps) {
    check_same_size(x.size(), gamma.size(), "rmsnorm_forward");
    check_same_size(x.size(), out.size(), "rmsnorm_forward");
    if (x.empty() || eps <= 0.0F) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "rmsnorm_forward requires non-empty input and eps > 0");
    }
    double sq_sum = 0.0;
    for (const float v : x) {
        const double dv = static_cast<double>(v);
        sq_sum += dv * dv;
    }
    const double mean_sq = sq_sum / static_cast<double>(x.size());
    const double inv_rms = 1.0 / std::sqrt(mean_sq + static_cast<double>(eps));
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms *
                                    static_cast<double>(gamma[i]));
    }
}

void softmax_stable(std::span<const float> logits, std::span<float> probs) {
    check_same_size(logits.size(), probs.size(), "softmax_stable");
    if (logits.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "softmax_stable on empty span");
    }
    const float m = max_val(logits);
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double e = std::exp(static_cast<double>(logits[i] - m));
        probs[i] = static_cast<float>(e);
        sum_exp += e;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) * inv_sum);
    }
}

void log_softmax_stable(std::span<const float> logits, std::span<float> log_probs) {
    check_same_size(logits.size(), log_probs.size(), "log_softmax_stable");
    if (logits.empty()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "log_softmax_stable on empty span");
    }
    const float m = max_val(logits);
    double sum_exp = 0.0;
    for (const float v : logits) {
        sum_exp += std::exp(static_cast<double>(v - m));
    }
    const double log_z = static_cast<double>(m) + std::log(sum_exp);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        log_probs[i] = static_cast<float>(static_cast<double>(logits[i]) - log_z);
    }
}

float cross_entropy_single(std::span<const float> logits, std::uint32_t target_id) {
    if (logits.empty() || target_id >= logits.size()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "cross_entropy_single: target_id out of range");
    }
    const float m = max_val(logits);
    double sum_exp = 0.0;
    for (const float v : logits) {
        sum_exp += std::exp(static_cast<double>(v - m));
    }
    const double log_z = static_cast<double>(m) + std::log(sum_exp);
    return static_cast<float>(log_z - static_cast<double>(logits[target_id]));
}

void compute_rope_tables(std::size_t head_dim,
                         std::size_t max_seq_len,
                         double theta,
                         double scaling_factor,
                         std::vector<float>& cos_table,
                         std::vector<float>& sin_table) {
    if (head_dim == 0 || (head_dim % 2) != 0 || max_seq_len == 0 ||
        theta <= 1.0 || scaling_factor < 1.0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Invalid RoPE table parameters");
    }
    const std::size_t half_dim = head_dim / 2;
    cos_table.resize(max_seq_len * half_dim);
    sin_table.resize(max_seq_len * half_dim);

    std::vector<double> inv_freq(half_dim);
    for (std::size_t i = 0; i < half_dim; ++i) {
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
        inv_freq[i] = std::pow(theta, exponent) / scaling_factor;
    }

    for (std::size_t pos = 0; pos < max_seq_len; ++pos) {
        const double p = static_cast<double>(pos);
        for (std::size_t i = 0; i < half_dim; ++i) {
            const double angle = p * inv_freq[i];
            cos_table[pos * half_dim + i] = static_cast<float>(std::cos(angle));
            sin_table[pos * half_dim + i] = static_cast<float>(std::sin(angle));
        }
    }
}

void apply_rope_head_inplace(std::span<float> vec,
                             std::size_t pos,
                             std::size_t head_dim,
                             std::span<const float> cos_table,
                             std::span<const float> sin_table) {
    if (head_dim == 0 || (head_dim % 2) != 0 || vec.size() != head_dim) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "apply_rope_head_inplace: vector size must match even head_dim");
    }
    const std::size_t half_dim = head_dim / 2;
    const std::size_t row_offset = pos * half_dim;
    if (row_offset + half_dim > cos_table.size() || row_offset + half_dim > sin_table.size()) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "apply_rope_head_inplace: position exceeds RoPE table length");
    }

    for (std::size_t i = 0; i < half_dim; ++i) {
        const float c = cos_table[row_offset + i];
        const float s = sin_table[row_offset + i];
        const float x0 = vec[2 * i];
        const float x1 = vec[2 * i + 1];
        vec[2 * i] = x0 * c - x1 * s;
        vec[2 * i + 1] = x0 * s + x1 * c;
    }
}

void matmul_nn(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K) {
    if (A.size() != M * K || B.size() != K * N || C.size() != M * N) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul_nn: shape mismatch");
    }
    std::fill(C.begin(), C.end(), 0.0F);
    // Cache-friendly i-k-j scalar loop ordering
    for (std::size_t i = 0; i < M; ++i) {
        const std::size_t a_row = i * K;
        const std::size_t c_row = i * N;
        for (std::size_t k = 0; k < K; ++k) {
            const float a_ik = A[a_row + k];
            const std::size_t b_row = k * N;
            for (std::size_t j = 0; j < N; ++j) {
                C[c_row + j] += a_ik * B[b_row + j];
            }
        }
    }
}

void matmul_nt(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K) {
    if (A.size() != M * K || B.size() != N * K || C.size() != M * N) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul_nt: shape mismatch");
    }
    for (std::size_t i = 0; i < M; ++i) {
        const float* a_row = A.data() + i * K;
        float* c_row = C.data() + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            const float* b_row = B.data() + j * K;
            double acc = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                acc += static_cast<double>(a_row[k]) * static_cast<double>(b_row[k]);
            }
            c_row[j] = static_cast<float>(acc);
        }
    }
}

void matmul_tn(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K) {
    if (A.size() != K * M || B.size() != K * N || C.size() != M * N) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "matmul_tn: shape mismatch");
    }
    std::fill(C.begin(), C.end(), 0.0F);
    for (std::size_t k = 0; k < K; ++k) {
        const std::size_t a_row = k * M;
        const std::size_t b_row = k * N;
        for (std::size_t i = 0; i < M; ++i) {
            const float a_ki = A[a_row + i];
            float* c_row = C.data() + i * N;
            for (std::size_t j = 0; j < N; ++j) {
                c_row[j] += a_ki * B[b_row + j];
            }
        }
    }
}

}  // namespace movin::math
