#pragma once

#include "inference/inference_interface.hpp"

#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>

namespace movin::inference {

/// Pure C++20 token sampling primitives (greedy argmax, temperature, top-k, top-p nucleus).
class Sampler {
public:
    /// Samples one token ID from `logits` (mutates/reads finite entries only).
    /// When `params.temperature <= 0.0`, performs deterministic argmax greedy selection.
    /// If `active_vocab_limit > 0`, restricts candidates to `[0, min(active_vocab_limit, logits.size()))`.
    [[nodiscard]] static std::uint32_t sample_token(std::span<const float> logits,
                                                    const SamplingParams& params,
                                                    std::mt19937_64& rng,
                                                    std::uint32_t active_vocab_limit = 0);

    /// Deterministic argmax over `[0, limit)`.
    [[nodiscard]] static std::uint32_t argmax_token(std::span<const float> logits,
                                                    std::uint32_t active_vocab_limit = 0) noexcept;
};

/// Accumulates raw bytes emitted by byte-level BPE tokens and flushes only complete UTF-8 sequences.
/// Prevents splitting multi-byte UTF-8 codepoints (e.g. Kiswahili diacritics, symbols) mid-stream.
class Utf8StreamBuffer {
public:
    void reset() noexcept;

    /// Appends raw decoded bytes and returns all complete valid UTF-8 prefix bytes.
    /// Incomplete trailing multi-byte sequences remain buffered until completed or flushed.
    [[nodiscard]] std::string push(std::string_view bytes);

    /// Returns any remaining buffered bytes at end-of-stream and clears the buffer.
    [[nodiscard]] std::string flush();

private:
    std::string pending_{};
};

}  // namespace movin::inference
