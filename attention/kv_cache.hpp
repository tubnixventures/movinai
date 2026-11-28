#pragma once

#include "neural/model_interface.hpp"
#include "tensor/cpu_tensor.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace movin::attention {

/// Pre-allocated per-layer CPU Key/Value cache supporting GQA and prefix snapshot persistence.
class KVCache final : public neural::IKVCache {
public:
    KVCache(std::uint32_t num_layers,
            std::uint32_t num_kv_heads,
            std::uint32_t head_dim,
            std::uint32_t max_context_length);

    [[nodiscard]] std::uint32_t num_layers() const noexcept override { return num_layers_; }
    [[nodiscard]] std::uint32_t num_kv_heads() const noexcept override { return num_kv_heads_; }
    [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
    [[nodiscard]] std::uint32_t kv_dim() const noexcept { return num_kv_heads_ * head_dim_; }
    [[nodiscard]] std::uint32_t max_context_length() const noexcept override {
        return max_context_length_;
    }
    [[nodiscard]] std::uint32_t current_length() const noexcept override { return current_length_; }

    void reset() noexcept override;
    void truncate(std::uint32_t new_length) override;

    /// Appends [seq_len, kv_dim] new keys and values for `layer_idx` starting at `start_pos`.
    void write_layer(std::uint32_t layer_idx,
                     std::uint32_t start_pos,
                     std::uint32_t seq_len,
                     std::span<const float> k_new,
                     std::span<const float> v_new);

    /// Updates active cached token count after all layers complete a forward pass.
    void advance(std::uint32_t new_tokens);

    [[nodiscard]] std::span<const float> key_layer(std::uint32_t layer_idx,
                                                   std::uint32_t total_len) const;
    [[nodiscard]] std::span<const float> value_layer(std::uint32_t layer_idx,
                                                     std::uint32_t total_len) const;

    core::Status save_prefix(const std::string& path, std::uint64_t prefix_hash) const override;
    core::Status load_prefix(const std::string& path, std::uint64_t expected_hash) override;

private:
    std::uint32_t num_layers_{0};
    std::uint32_t num_kv_heads_{0};
    std::uint32_t head_dim_{0};
    std::uint32_t max_context_length_{0};
    std::uint32_t current_length_{0};

    std::vector<std::shared_ptr<tensor::CpuTensor>> keys_{};
    std::vector<std::shared_ptr<tensor::CpuTensor>> values_{};
};

}  // namespace movin::attention
