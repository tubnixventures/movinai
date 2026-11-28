#include "storage/checkpoint.hpp"
#include "core/json.hpp"
#include "datasets/token_shard.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace movin::storage {

namespace {

constexpr char kWeightsMagic[8] = {'M', 'V', 'W', 'T', '0', '0', '0', '1'};
constexpr std::uint32_t kWeightsVersion = 1;

void hash_combine_u64(std::uint64_t& seed, std::uint64_t val) noexcept {
    seed ^= val + 0x9E3779B97F4A7C15ULL + (seed << 6U) + (seed >> 2U);
}

core::Status atomic_rename_replace(const std::filesystem::path& tmp,
                                   const std::filesystem::path& dst) {
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return core::Status::error(core::ErrorCode::IoError,
                                   "Atomic checkpoint rename failed: " + ec.message());
    }
    return core::Status::success();
}

}  // namespace

std::uint64_t compute_model_config_hash(const core::ModelConfig& cfg) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    hash_combine_u64(h, cfg.vocab_size);
    hash_combine_u64(h, cfg.hidden_dim);
    hash_combine_u64(h, cfg.num_layers);
    hash_combine_u64(h, cfg.num_heads);
    hash_combine_u64(h, cfg.num_kv_heads);
    hash_combine_u64(h, cfg.intermediate_dim);
    hash_combine_u64(h, cfg.max_context_length);
    hash_combine_u64(h, cfg.tie_embeddings ? 1ULL : 0ULL);
    return h;
}

core::Status CheckpointManager::save_weights(const std::string& weights_path,
                                             const neural::TransformerModel& model) {
    namespace fs = std::filesystem;
    const fs::path dst(weights_path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
        if (ec) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed creating weights directory: " + ec.message());
        }
    }

    const auto params = model.autograd_parameters();
    const std::uint64_t cfg_hash = compute_model_config_hash(model.config());
    const std::uint64_t num_tensors = static_cast<std::uint64_t>(params.size());

    // Compute running CRC32 over all float weight payloads
    std::uint32_t payload_crc = 0xFFFFFFFFU;
    auto update_crc = [&payload_crc](const void* data, std::size_t bytes) {
        const auto* ptr = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            payload_crc ^= ptr[i];
            for (int b = 0; b < 8; ++b) {
                const std::uint32_t mask =
                    static_cast<std::uint32_t>(-(static_cast<std::int32_t>(payload_crc & 1U)));
                payload_crc = (payload_crc >> 1U) ^ (0xEDB88320U & mask);
            }
        }
    };

    const fs::path tmp(weights_path + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed opening weights file for write: " + tmp.string());
        }
        ofs.write(kWeightsMagic, sizeof(kWeightsMagic));
        ofs.write(reinterpret_cast<const char*>(&kWeightsVersion), sizeof(kWeightsVersion));
        ofs.write(reinterpret_cast<const char*>(&cfg_hash), sizeof(cfg_hash));
        ofs.write(reinterpret_cast<const char*>(&num_tensors), sizeof(num_tensors));

        for (const auto& p : params) {
            const std::uint64_t numel = static_cast<std::uint64_t>(p->data()->numel());
            const auto span = p->data()->span_f32();
            ofs.write(reinterpret_cast<const char*>(&numel), sizeof(numel));
            ofs.write(reinterpret_cast<const char*>(span.data()),
                      static_cast<std::streamsize>(numel * sizeof(float)));
            update_crc(&numel, sizeof(numel));
            update_crc(span.data(), numel * sizeof(float));
        }

        const std::uint32_t final_crc = ~payload_crc;
        ofs.write(reinterpret_cast<const char*>(&final_crc), sizeof(final_crc));
        ofs.flush();
        if (!ofs.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed writing weights payload: " + tmp.string());
        }
    }

    return atomic_rename_replace(tmp, dst);
}

core::Status CheckpointManager::load_weights(const std::string& weights_path,
                                             neural::TransformerModel& model) {
    std::ifstream ifs(weights_path, std::ios::binary);
    if (!ifs.is_open()) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Weights file not found: " + weights_path);
    }

    char magic[8]{};
    ifs.read(magic, sizeof(magic));
    if (!ifs.good() || std::memcmp(magic, kWeightsMagic, sizeof(kWeightsMagic)) != 0) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Invalid weights file magic header");
    }

    std::uint32_t ver = 0;
    std::uint64_t f_cfg_hash = 0;
    std::uint64_t num_tensors = 0;
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&f_cfg_hash), sizeof(f_cfg_hash));
    ifs.read(reinterpret_cast<char*>(&num_tensors), sizeof(num_tensors));
    if (!ifs.good() || ver != kWeightsVersion) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Unsupported or truncated weights header");
    }

    if (f_cfg_hash != compute_model_config_hash(model.config())) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Model architecture mismatch with checkpoint weights");
    }

    auto params = model.autograd_parameters();
    if (num_tensors != params.size()) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Weights tensor count mismatch");
    }

    std::uint32_t payload_crc = 0xFFFFFFFFU;
    auto update_crc = [&payload_crc](const void* data, std::size_t bytes) {
        const auto* ptr = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            payload_crc ^= ptr[i];
            for (int b = 0; b < 8; ++b) {
                const std::uint32_t mask =
                    static_cast<std::uint32_t>(-(static_cast<std::int32_t>(payload_crc & 1U)));
                payload_crc = (payload_crc >> 1U) ^ (0xEDB88320U & mask);
            }
        }
    };

    // Read into staging buffers first so failed CRC never partially corrupts live weights
    std::vector<std::vector<float>> staged(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        std::uint64_t numel = 0;
        ifs.read(reinterpret_cast<char*>(&numel), sizeof(numel));
        if (!ifs.good() || numel != params[i]->data()->numel()) {
            return core::Status::error(core::ErrorCode::ConfigValidationError,
                                       "Weight tensor numel mismatch at index " + std::to_string(i));
        }
        staged[i].resize(numel);
        ifs.read(reinterpret_cast<char*>(staged[i].data()),
                 static_cast<std::streamsize>(numel * sizeof(float)));
        if (!ifs.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Truncated weight tensor payload");
        }
        update_crc(&numel, sizeof(numel));
        update_crc(staged[i].data(), numel * sizeof(float));
    }

    std::uint32_t expected_crc = 0;
    ifs.read(reinterpret_cast<char*>(&expected_crc), sizeof(expected_crc));
    if (!ifs.good() || (~payload_crc) != expected_crc) {
        return core::Status::error(core::ErrorCode::ConfigValidationError,
                                   "Weights checkpoint CRC32 mismatch (corrupted file)");
    }

    for (std::size_t i = 0; i < params.size(); ++i) {
        auto dst = params[i]->data_mut()->span_f32();
        std::memcpy(dst.data(), staged[i].data(), staged[i].size() * sizeof(float));
    }
    return core::Status::success();
}

core::Status CheckpointManager::save_checkpoint(const std::string& ckpt_dir,
                                                const neural::TransformerModel& model,
                                                const optimizer::AdamWOptimizer& opt,
                                                const FullCheckpointState& state) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(ckpt_dir, ec);
    if (ec) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed creating checkpoint dir: " + ec.message());
    }

    const fs::path weights_path = fs::path(ckpt_dir) / "weights.bin";
    auto st = save_weights(weights_path.string(), model);
    if (!st.ok()) return st;

    const fs::path opt_tmp = fs::path(ckpt_dir) / "optimizer.bin.tmp";
    const fs::path opt_dst = fs::path(ckpt_dir) / "optimizer.bin";
    st = opt.save_state(opt_tmp.string());
    if (!st.ok()) return st;
    st = atomic_rename_replace(opt_tmp, opt_dst);
    if (!st.ok()) return st;

    const fs::path meta_tmp = fs::path(ckpt_dir) / "trainer_state.json.tmp";
    const fs::path meta_dst = fs::path(ckpt_dir) / "trainer_state.json";
    {
        std::ofstream ofs(meta_tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed opening trainer_state.json.tmp");
        }
        const std::uint64_t cfg_hash =
            state.model_config_hash != 0 ? state.model_config_hash
                                         : compute_model_config_hash(model.config());
        std::ostringstream hash_hex;
        hash_hex << "0x" << std::hex << std::setw(16) << std::setfill('0') << cfg_hash;
        ofs << std::setprecision(17)
            << "{\n"
            << "  \"step\": " << state.meta.step << ",\n"
            << "  \"tokens_seen\": " << state.meta.tokens_seen << ",\n"
            << "  \"last_loss\": " << state.meta.last_loss << ",\n"
            << "  \"model_name\": \"" << model.config().name << "\",\n"
            << "  \"dataset_cursor\": " << state.dataset_cursor << ",\n"
            << "  \"dataset_epoch\": " << state.dataset_epoch << ",\n"
            << "  \"best_val_loss\": " << state.best_val_loss << ",\n"
            << "  \"model_config_hash\": \"" << hash_hex.str() << "\"\n"
            << "}\n";
        ofs.flush();
        if (!ofs.good()) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed writing trainer_state.json");
        }
    }
    return atomic_rename_replace(meta_tmp, meta_dst);
}

core::Status CheckpointManager::load_checkpoint(const std::string& ckpt_dir,
                                                neural::TransformerModel& model,
                                                optimizer::AdamWOptimizer& opt,
                                                FullCheckpointState& out_state) {
    namespace fs = std::filesystem;
    const fs::path weights_path = fs::path(ckpt_dir) / "weights.bin";
    const fs::path opt_path = fs::path(ckpt_dir) / "optimizer.bin";
    const fs::path meta_path = fs::path(ckpt_dir) / "trainer_state.json";

    auto st = load_weights(weights_path.string(), model);
    if (!st.ok()) return st;

    st = opt.load_state(opt_path.string());
    if (!st.ok()) return st;

    if (!fs::exists(meta_path)) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Missing trainer_state.json in " + ckpt_dir);
    }
    try {
        const auto root = core::JsonValue::parse_file(meta_path.string());
        const auto& obj = root.as_object();
        out_state.meta.step = obj.at("step").as_uint64();
        out_state.meta.tokens_seen = obj.at("tokens_seen").as_uint64();
        out_state.meta.last_loss = obj.at("last_loss").as_double();
        out_state.meta.model_name = obj.at("model_name").as_string();
        out_state.meta.dtype = core::DType::FP32;
        out_state.dataset_cursor = obj.at("dataset_cursor").as_uint64();
        out_state.dataset_epoch = obj.at("dataset_epoch").as_uint64();
        out_state.best_val_loss = obj.at("best_val_loss").as_double();
        const auto& hash_val = obj.at("model_config_hash");
        if (hash_val.is_string()) {
            out_state.model_config_hash = std::stoull(hash_val.as_string(), nullptr, 16);
        } else {
            out_state.model_config_hash = hash_val.as_uint64();
        }
        if (out_state.model_config_hash != compute_model_config_hash(model.config())) {
            return core::Status::error(core::ErrorCode::ConfigValidationError,
                                       "Model architecture mismatch in trainer_state.json");
        }
    } catch (const std::exception& ex) {
        return core::Status::error(core::ErrorCode::ConfigParseError,
                                   std::string("Failed parsing trainer_state.json: ") + ex.what());
    }

    return core::Status::success();
}

}  // namespace movin::storage
