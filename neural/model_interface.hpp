#pragma once

#include "core/config.hpp"
#include "core/types.hpp"
#include "tensor/tensor_interface.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace movin::neural {

/// Per-layer Key/Value cache interface for autoregressive decoding (Milestone 5 & 9).
class IKVCache {
public:
    virtual ~IKVCache() = default;

    [[nodiscard]] virtual std::uint32_t num_layers() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t max_context_length() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t current_length() const noexcept = 0;
    virtual void reset() noexcept = 0;
};

struct ModelForwardOutput {
    std::shared_ptr<tensor::ITensor> logits;
};

/// Public autoregressive decoder-only Transformer interface (Milestone 5).
class ILanguageModel {
public:
    virtual ~ILanguageModel() = default;

    [[nodiscard]] virtual const core::ModelConfig& config() const noexcept = 0;
    [[nodiscard]] virtual std::uint64_t parameter_count() const noexcept = 0;

    [[nodiscard]] virtual ModelForwardOutput forward(
        const std::vector<std::uint32_t>& input_tokens,
        std::uint32_t batch_size,
        std::uint32_t seq_len,
        IKVCache* kv_cache = nullptr) = 0;

    [[nodiscard]] virtual std::vector<std::shared_ptr<tensor::ITensor>> parameters() = 0;
};

}  // namespace movin::neural
