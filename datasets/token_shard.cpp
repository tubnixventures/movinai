#include "datasets/token_shard.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

namespace movin::datasets {

namespace {

constexpr char kShardMagic[8] = {'M', 'V', 'T', 'K', 'N', '0', '0', '1'};
constexpr std::uint32_t kShardVersion = 1;

}  // namespace

std::uint32_t compute_crc32(const void* data, std::size_t bytes) noexcept {
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < bytes; ++i) {
        crc ^= ptr[i];
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = static_cast<std::uint32_t>(-(static_cast<std::int32_t>(crc & 1U)));
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

core::Status TokenShardWriter::write_file(const std::string& path,
                                          std::span<const std::uint32_t> tokens,
                                          std::uint32_t vocab_size) {
    if (vocab_size == 0) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "TokenShardWriter requires vocab_size > 0");
    }
    for (const std::uint32_t t : tokens) {
        if (t >= vocab_size) {
            return core::Status::error(core::ErrorCode::InvalidArgument,
                                       "TokenShardWriter token ID exceeds vocab_size");
        }
    }

    namespace fs = std::filesystem;
    const fs::path dst(path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
        if (ec) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed creating shard directory: " + ec.message());
        }
    }

    const fs::path tmp = fs::path(path + ".tmp");
    const std::uint64_t token_count = static_cast<std::uint64_t>(tokens.size());
    const std::uint32_t crc =
        tokens.empty() ? 0U : compute_crc32(tokens.data(), tokens.size() * sizeof(std::uint32_t));

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed opening temporary shard file: " + tmp.string());
        }
        ofs.write(kShardMagic, sizeof(kShardMagic));
        ofs.write(reinterpret_cast<const char*>(&kShardVersion), sizeof(kShardVersion));
        ofs.write(reinterpret_cast<const char*>(&vocab_size), sizeof(vocab_size));
        ofs.write(reinterpret_cast<const char*>(&token_count), sizeof(token_count));
        ofs.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
        if (!tokens.empty()) {
            ofs.write(reinterpret_cast<const char*>(tokens.data()),
                      static_cast<std::streamsize>(tokens.size() * sizeof(std::uint32_t)));
        }
        ofs.flush();
        if (!ofs.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed writing token shard payload: " + tmp.string());
        }
    }

    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return core::Status::error(core::ErrorCode::IoError,
                                   "Atomic rename failed for shard: " + ec.message());
    }
    return core::Status::success();
}

core::Status TokenShardReader::open(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Token shard not found: " + path);
    }

    char magic[8]{};
    ifs.read(magic, sizeof(magic));
    if (!ifs.good() || std::memcmp(magic, kShardMagic, sizeof(kShardMagic)) != 0) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Invalid .mvt token shard magic header");
    }

    TokenShardHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr.version), sizeof(hdr.version));
    ifs.read(reinterpret_cast<char*>(&hdr.vocab_size), sizeof(hdr.vocab_size));
    ifs.read(reinterpret_cast<char*>(&hdr.token_count), sizeof(hdr.token_count));
    ifs.read(reinterpret_cast<char*>(&hdr.crc32), sizeof(hdr.crc32));
    if (!ifs.good()) {
        return core::Status::error(core::ErrorCode::IoError, "Truncated .mvt header");
    }
    if (hdr.version != kShardVersion) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Unsupported .mvt shard version");
    }

    std::vector<std::uint32_t> buf(hdr.token_count);
    if (hdr.token_count > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()),
                 static_cast<std::streamsize>(hdr.token_count * sizeof(std::uint32_t)));
        if (!ifs.good()) {
            return core::Status::error(core::ErrorCode::IoError, "Truncated .mvt token payload");
        }
    }

    const std::uint32_t actual_crc =
        buf.empty() ? 0U : compute_crc32(buf.data(), buf.size() * sizeof(std::uint32_t));
    if (actual_crc != hdr.crc32) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Token shard CRC32 mismatch (corrupted file): " + path);
    }

    header_ = hdr;
    tokens_ = std::move(buf);
    return core::Status::success();
}

}  // namespace movin::datasets
