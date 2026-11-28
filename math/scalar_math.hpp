#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace movin::math {

/// Element-wise scalar reference vector operations (FP32).
void vec_add(std::span<const float> a, std::span<const float> b, std::span<float> out);
void vec_sub(std::span<const float> a, std::span<const float> b, std::span<float> out);
void vec_mul(std::span<const float> a, std::span<const float> b, std::span<float> out);
void vec_div(std::span<const float> a, std::span<const float> b, std::span<float> out);
void vec_scale(std::span<const float> a, float alpha, std::span<float> out);
void vec_axpy(float alpha, std::span<const float> x, std::span<float> y);

[[nodiscard]] float dot_product(std::span<const float> a, std::span<const float> b);
[[nodiscard]] double sum_f64(std::span<const float> a);
[[nodiscard]] float mean_val(std::span<const float> a);
[[nodiscard]] float max_val(std::span<const float> a);
[[nodiscard]] float l2_norm(std::span<const float> a);

/// Activations & normalizations (exact scalar reference implementations).
void silu_forward(std::span<const float> x, std::span<float> out);
void silu_backward_elem(std::span<const float> x,
                        std::span<const float> grad_out,
                        std::span<float> grad_in);
void gelu_forward(std::span<const float> x, std::span<float> out);

void rmsnorm_forward(std::span<const float> x,
                     std::span<const float> gamma,
                     std::span<float> out,
                     float eps = 1e-5F);

/// Numerically stable two-pass softmax and log-softmax over a 1D slice.
void softmax_stable(std::span<const float> logits, std::span<float> probs);
void log_softmax_stable(std::span<const float> logits, std::span<float> log_probs);

/// Stable cross-entropy loss for a single logit vector against target_id.
[[nodiscard]] float cross_entropy_single(std::span<const float> logits,
                                         std::uint32_t target_id);

/// Precomputes RoPE cos/sin tables of shape [max_seq_len, head_dim / 2].
void compute_rope_tables(std::size_t head_dim,
                         std::size_t max_seq_len,
                         double theta,
                         double scaling_factor,
                         std::vector<float>& cos_table,
                         std::vector<float>& sin_table);

/// Applies rotary positional rotation in-place to a single head vector at `pos`.
void apply_rope_head_inplace(std::span<float> vec,
                             std::size_t pos,
                             std::size_t head_dim,
                             std::span<const float> cos_table,
                             std::span<const float> sin_table);

/// Scalar reference matrix multiplications (row-major):
/// matmul_nn: C[M, N] = A[M, K] * B[K, N]
void matmul_nn(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K);

/// matmul_nt: C[M, N] = A[M, K] * B[N, K]^T
void matmul_nt(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K);

/// matmul_tn: C[M, N] = A[K, M]^T * B[K, N]
void matmul_tn(std::span<const float> A,
               std::span<const float> B,
               std::span<float> C,
               std::size_t M,
               std::size_t N,
               std::size_t K);

}  // namespace movin::math
