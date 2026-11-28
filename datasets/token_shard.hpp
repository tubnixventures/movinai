#pragma once

#include "core/types.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace movin::datasets {

struct TokenShardHeader {
    std::uint32_t version{1};
    std::uint32_t vocab_size{0};
    std::uint64_t token_count{0};
    std::uint32_t crc32{0};
};

/// Computes IEEE 802.3 CRC32 over an arbitrary byte buffer in pure C++20.
[[nodiscard]] std::uint32_t compute_crc32(const void* data, std::size_t bytes) noexcept;

/// Atomic writer for `.mvt` (MOVIN Token Shard) flat little-endian uint32 token files.
class TokenShardWriter {
public:
    static core::Status write_file(const std::string& path,
                                   std::span<const std::uint32_t> tokens,
                                   std::uint32_t vocab_size);
};

/// Verified reader for `.mvt` token shards validating magic, header, size, and CRC32.
class TokenShardReader {
public:
    core::Status open(const std::string& path);

    [[nodiscard]] const TokenShardHeader& header() const noexcept { return header_; }
    [[nodiscard]] std::uint64_t token_count() const noexcept { return header_.token_count; }
    [[nodiscard]] std::uint32_t vocab_size() const noexcept { return header_.vocab_size; }
    [[nodiscard]] const std::vector<std::uint32_t>& tokens() const noexcept { return tokens_; }

private:
    TokenShardHeader header_{};
    std::vector<std::uint32_t> tokens_{};
};

}  // namespace movin::datasets
