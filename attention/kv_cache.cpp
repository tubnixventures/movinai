#include "attention/kv_cache.hpp"
#include "core/types.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

namespace movin::attention {

namespace {

constexpr char kKvMagic[8] = {'M', 'V', 'K', 'V', '0', '0', '0', '1'};

}  // namespace

KVCache::KVCache(std::uint32_t num_layers,
                 std::uint32_t num_kv_heads,
                 std::uint32_t head_dim,
                 std::uint32_t max_context_length)
    : num_layers_(num_layers),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      max_context_length_(max_context_length) {
    if (num_layers == 0 || num_kv_heads == 0 || head_dim == 0 || max_context_length == 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache requires all dimensions > 0");
    }
    const tensor::Shape layer_shape({max_context_length_, kv_dim()});
    keys_.reserve(num_layers_);
    values_.reserve(num_layers_);
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        keys_.push_back(tensor::CpuTensor::zeros(layer_shape, core::DType::FP32));
        values_.push_back(tensor::CpuTensor::zeros(layer_shape, core::DType::FP32));
    }
}

void KVCache::reset() noexcept {
    current_length_ = 0;
}

void KVCache::truncate(std::uint32_t new_length) {
    if (new_length > current_length_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::truncate new_length exceeds current_length");
    }
    current_length_ = new_length;
}

void KVCache::write_layer(std::uint32_t layer_idx,
                          std::uint32_t start_pos,
                          std::uint32_t seq_len,
                          std::span<const float> k_new,
                          std::span<const float> v_new) {
    if (layer_idx >= num_layers_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::write_layer layer_idx out of range");
    }
    if (start_pos + seq_len > max_context_length_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache capacity exceeded: " +
                                       std::to_string(start_pos + seq_len) + " > " +
                                       std::to_string(max_context_length_));
    }
    const std::size_t expected_elems = static_cast<std::size_t>(seq_len) * kv_dim();
    if (k_new.size() != expected_elems || v_new.size() != expected_elems) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::write_layer input span size mismatch");
    }
    if (expected_elems == 0) return;

    const std::size_t offset = static_cast<std::size_t>(start_pos) * kv_dim();
    auto k_dst = keys_[layer_idx]->span_f32();
    auto v_dst = values_[layer_idx]->span_f32();
    std::memcpy(k_dst.data() + offset, k_new.data(), expected_elems * sizeof(float));
    std::memcpy(v_dst.data() + offset, v_new.data(), expected_elems * sizeof(float));
}

void KVCache::advance(std::uint32_t new_tokens) {
    if (current_length_ + new_tokens > max_context_length_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::advance exceeds max_context_length");
    }
    current_length_ += new_tokens;
}

std::span<const float> KVCache::key_layer(std::uint32_t layer_idx, std::uint32_t total_len) const {
    if (layer_idx >= num_layers_ || total_len > max_context_length_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::key_layer argument out of range");
    }
    return keys_[layer_idx]->span_f32().subspan(0, static_cast<std::size_t>(total_len) * kv_dim());
}

std::span<const float> KVCache::value_layer(std::uint32_t layer_idx, std::uint32_t total_len) const {
    if (layer_idx >= num_layers_ || total_len > max_context_length_) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "KVCache::value_layer argument out of range");
    }
    return values_[layer_idx]->span_f32().subspan(0, static_cast<std::size_t>(total_len) * kv_dim());
}

core::Status KVCache::save_prefix(const std::string& path, std::uint64_t prefix_hash) const {
    namespace fs = std::filesystem;
    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed creating KV prefix parent directory: " + ec.message());
        }
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed opening KV prefix file for write: " + path);
    }

    ofs.write(kKvMagic, sizeof(kKvMagic));
    ofs.write(reinterpret_cast<const char*>(&num_layers_), sizeof(num_layers_));
    ofs.write(reinterpret_cast<const char*>(&num_kv_heads_), sizeof(num_kv_heads_));
    ofs.write(reinterpret_cast<const char*>(&head_dim_), sizeof(head_dim_));
    ofs.write(reinterpret_cast<const char*>(&max_context_length_), sizeof(max_context_length_));
    ofs.write(reinterpret_cast<const char*>(&current_length_), sizeof(current_length_));
    ofs.write(reinterpret_cast<const char*>(&prefix_hash), sizeof(prefix_hash));

    const std::size_t elems_per_layer = static_cast<std::size_t>(current_length_) * kv_dim();
    const std::streamsize bytes_per_layer = static_cast<std::streamsize>(elems_per_layer * sizeof(float));
    if (bytes_per_layer > 0) {
        for (std::uint32_t l = 0; l < num_layers_; ++l) {
            ofs.write(reinterpret_cast<const char*>(keys_[l]->span_f32().data()), bytes_per_layer);
            ofs.write(reinterpret_cast<const char*>(values_[l]->span_f32().data()), bytes_per_layer);
        }
    }

    if (!ofs.good()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed writing KV prefix binary payload: " + path);
    }
    return core::Status::success();
}

core::Status KVCache::load_prefix(const std::string& path, std::uint64_t expected_hash) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "KV prefix file not found: " + path);
    }

    char magic[8]{};
    ifs.read(magic, sizeof(magic));
    if (!ifs.good() || std::memcmp(magic, kKvMagic, sizeof(kKvMagic)) != 0) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Invalid KV prefix magic header");
    }

    std::uint32_t f_layers = 0;
    std::uint32_t f_kv_heads = 0;
    std::uint32_t f_head_dim = 0;
    std::uint32_t f_max_ctx = 0;
    std::uint32_t f_cur_len = 0;
    std::uint64_t f_hash = 0;

    ifs.read(reinterpret_cast<char*>(&f_layers), sizeof(f_layers));
    ifs.read(reinterpret_cast<char*>(&f_kv_heads), sizeof(f_kv_heads));
    ifs.read(reinterpret_cast<char*>(&f_head_dim), sizeof(f_head_dim));
    ifs.read(reinterpret_cast<char*>(&f_max_ctx), sizeof(f_max_ctx));
    ifs.read(reinterpret_cast<char*>(&f_cur_len), sizeof(f_cur_len));
    ifs.read(reinterpret_cast<char*>(&f_hash), sizeof(f_hash));
    if (!ifs.good()) {
        return core::Status::error(core::ErrorCode::IoError, "Truncated KV prefix header");
    }

    if (f_layers != num_layers_ || f_kv_heads != num_kv_heads_ || f_head_dim != head_dim_ ||
        f_cur_len > max_context_length_) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "KV prefix geometry mismatch with active model");
    }
    if (f_hash != expected_hash) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "KV prefix hash mismatch");
    }

    const std::size_t elems_per_layer = static_cast<std::size_t>(f_cur_len) * kv_dim();
    const std::streamsize bytes_per_layer = static_cast<std::streamsize>(elems_per_layer * sizeof(float));
    if (bytes_per_layer > 0) {
        for (std::uint32_t l = 0; l < num_layers_; ++l) {
            ifs.read(reinterpret_cast<char*>(keys_[l]->span_f32().data()), bytes_per_layer);
            ifs.read(reinterpret_cast<char*>(values_[l]->span_f32().data()), bytes_per_layer);
            if (!ifs.good()) {
                reset();
                return core::Status::error(core::ErrorCode::IoError,
                                           "Truncated KV prefix layer data");
            }
        }
    }

    current_length_ = f_cur_len;
    return core::Status::success();
}

}  // namespace movin::attention
