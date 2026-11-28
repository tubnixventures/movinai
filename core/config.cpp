#include "core/config.hpp"
#include "core/json.hpp"
#include "core/platform.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <sstream>

namespace movin::core {

namespace {

std::uint32_t get_u32(const JsonValue& obj, std::string_view key, std::uint32_t def_val) {
    const JsonValue* v = obj.find(key);
    if (!v) return def_val;
    const std::uint64_t val = v->as_uint64(key);
    if (val > UINT32_MAX) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Value out of uint32 range for '" + std::string(key) + "'");
    }
    return static_cast<std::uint32_t>(val);
}

std::uint64_t get_u64(const JsonValue& obj, std::string_view key, std::uint64_t def_val) {
    const JsonValue* v = obj.find(key);
    if (!v) return def_val;
    return v->as_uint64(key);
}

double get_double(const JsonValue& obj, std::string_view key, double def_val) {
    const JsonValue* v = obj.find(key);
    if (!v) return def_val;
    return v->as_double(key);
}

bool get_bool(const JsonValue& obj, std::string_view key, bool def_val) {
    const JsonValue* v = obj.find(key);
    if (!v) return def_val;
    return v->as_bool(key);
}

std::string get_string(const JsonValue& obj, std::string_view key, std::string def_val) {
    const JsonValue* v = obj.find(key);
    if (!v) return def_val;
    return v->as_string(key);
}

DType parse_dtype(std::string_view s) {
    std::string lower(s);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "fp32") return DType::FP32;
    if (lower == "fp16") return DType::FP16;
    if (lower == "bf16") return DType::BF16;
    if (lower == "int8") return DType::INT8;
    if (lower == "int4") return DType::INT4;
    throw MovinException(ErrorCode::ConfigValidationError,
                         "Unsupported model dtype: '" + std::string(s) + "'");
}

}  // namespace

MovinConfig ConfigLoader::load_from_file(const std::string& path) {
    const JsonValue root = JsonValue::parse_file(path);
    if (!root.is_object()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Configuration root must be a JSON object");
    }

    MovinConfig cfg{};
    if (const JsonValue* m = root.find("model")) {
        if (!m->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'model' must be an object");
        }
        cfg.model.name = get_string(*m, "name", cfg.model.name);
        cfg.model.vocab_size = get_u32(*m, "vocab_size", cfg.model.vocab_size);
        cfg.model.hidden_dim = get_u32(*m, "hidden_dim", cfg.model.hidden_dim);
        cfg.model.num_layers = get_u32(*m, "num_layers", cfg.model.num_layers);
        cfg.model.num_heads = get_u32(*m, "num_heads", cfg.model.num_heads);
        cfg.model.intermediate_dim = get_u32(*m, "intermediate_dim", cfg.model.intermediate_dim);
        cfg.model.max_context_length =
            get_u32(*m, "max_context_length", cfg.model.max_context_length);
        cfg.model.tie_embeddings = get_bool(*m, "tie_embeddings", cfg.model.tie_embeddings);
        cfg.model.rms_norm_eps = get_double(*m, "rms_norm_eps", cfg.model.rms_norm_eps);
        cfg.model.rope_theta = get_double(*m, "rope_theta", cfg.model.rope_theta);
        cfg.model.dtype = parse_dtype(get_string(*m, "dtype", "fp32"));
    }

    if (const JsonValue* r = root.find("runtime")) {
        if (!r->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'runtime' must be an object");
        }
        cfg.runtime.num_threads = get_u32(*r, "num_threads", cfg.runtime.num_threads);
        cfg.runtime.max_ram_mb = get_u64(*r, "max_ram_mb", cfg.runtime.max_ram_mb);
        cfg.runtime.storage_dir = get_string(*r, "storage_dir", cfg.runtime.storage_dir);
        cfg.runtime.seed = get_u64(*r, "seed", cfg.runtime.seed);
        cfg.runtime.deterministic = get_bool(*r, "deterministic", cfg.runtime.deterministic);
    }

    if (const JsonValue* t = root.find("training")) {
        if (!t->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'training' must be an object");
        }
        cfg.training.batch_size = get_u32(*t, "batch_size", cfg.training.batch_size);
        cfg.training.micro_batch_size =
            get_u32(*t, "micro_batch_size", cfg.training.micro_batch_size);
        cfg.training.sequence_length =
            get_u32(*t, "sequence_length", cfg.training.sequence_length);
        cfg.training.learning_rate = get_double(*t, "learning_rate", cfg.training.learning_rate);
        cfg.training.min_learning_rate =
            get_double(*t, "min_learning_rate", cfg.training.min_learning_rate);
        cfg.training.weight_decay = get_double(*t, "weight_decay", cfg.training.weight_decay);
        cfg.training.beta1 = get_double(*t, "beta1", cfg.training.beta1);
        cfg.training.beta2 = get_double(*t, "beta2", cfg.training.beta2);
        cfg.training.grad_clip_norm = get_double(*t, "grad_clip_norm", cfg.training.grad_clip_norm);
        cfg.training.warmup_steps = get_u64(*t, "warmup_steps", cfg.training.warmup_steps);
        cfg.training.max_steps = get_u64(*t, "max_steps", cfg.training.max_steps);
        cfg.training.checkpoint_interval =
            get_u64(*t, "checkpoint_interval", cfg.training.checkpoint_interval);
        cfg.training.eval_interval = get_u64(*t, "eval_interval", cfg.training.eval_interval);
    }

    if (const JsonValue* inf = root.find("inference")) {
        if (!inf->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'inference' must be an object");
        }
        cfg.inference.context_length =
            get_u32(*inf, "context_length", cfg.inference.context_length);
        cfg.inference.temperature = get_double(*inf, "temperature", cfg.inference.temperature);
        cfg.inference.top_k = get_u32(*inf, "top_k", cfg.inference.top_k);
        cfg.inference.top_p = get_double(*inf, "top_p", cfg.inference.top_p);
        cfg.inference.max_new_tokens =
            get_u32(*inf, "max_new_tokens", cfg.inference.max_new_tokens);
        cfg.inference.stream = get_bool(*inf, "stream", cfg.inference.stream);
    }

    if (const JsonValue* l = root.find("logging")) {
        if (!l->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'logging' must be an object");
        }
        cfg.logging.min_level = Logger::parse_level(get_string(*l, "level", "info"));
        cfg.logging.file_path = get_string(*l, "file", cfg.logging.file_path);
        cfg.logging.json_format = get_bool(*l, "json_format", cfg.logging.json_format);
    }

    return cfg;
}

MovinConfig ConfigLoader::load_from_json_string(std::string_view json_text) {
    const JsonValue root = JsonValue::parse(json_text);
    if (!root.is_object()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Configuration root must be a JSON object");
    }

    MovinConfig cfg{};
    if (const JsonValue* m = root.find("model")) {
        if (!m->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'model' must be an object");
        }
        cfg.model.name = get_string(*m, "name", cfg.model.name);
        cfg.model.vocab_size = get_u32(*m, "vocab_size", cfg.model.vocab_size);
        cfg.model.hidden_dim = get_u32(*m, "hidden_dim", cfg.model.hidden_dim);
        cfg.model.num_layers = get_u32(*m, "num_layers", cfg.model.num_layers);
        cfg.model.num_heads = get_u32(*m, "num_heads", cfg.model.num_heads);
        cfg.model.intermediate_dim = get_u32(*m, "intermediate_dim", cfg.model.intermediate_dim);
        cfg.model.max_context_length =
            get_u32(*m, "max_context_length", cfg.model.max_context_length);
        cfg.model.tie_embeddings = get_bool(*m, "tie_embeddings", cfg.model.tie_embeddings);
        cfg.model.rms_norm_eps = get_double(*m, "rms_norm_eps", cfg.model.rms_norm_eps);
        cfg.model.rope_theta = get_double(*m, "rope_theta", cfg.model.rope_theta);
        cfg.model.dtype = parse_dtype(get_string(*m, "dtype", "fp32"));
    }
    if (const JsonValue* r = root.find("runtime")) {
        if (!r->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'runtime' must be an object");
        }
        cfg.runtime.num_threads = get_u32(*r, "num_threads", cfg.runtime.num_threads);
        cfg.runtime.max_ram_mb = get_u64(*r, "max_ram_mb", cfg.runtime.max_ram_mb);
        cfg.runtime.storage_dir = get_string(*r, "storage_dir", cfg.runtime.storage_dir);
        cfg.runtime.seed = get_u64(*r, "seed", cfg.runtime.seed);
        cfg.runtime.deterministic = get_bool(*r, "deterministic", cfg.runtime.deterministic);
    }
    if (const JsonValue* t = root.find("training")) {
        if (!t->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'training' must be an object");
        }
        cfg.training.batch_size = get_u32(*t, "batch_size", cfg.training.batch_size);
        cfg.training.micro_batch_size =
            get_u32(*t, "micro_batch_size", cfg.training.micro_batch_size);
        cfg.training.sequence_length =
            get_u32(*t, "sequence_length", cfg.training.sequence_length);
        cfg.training.learning_rate = get_double(*t, "learning_rate", cfg.training.learning_rate);
        cfg.training.min_learning_rate =
            get_double(*t, "min_learning_rate", cfg.training.min_learning_rate);
        cfg.training.weight_decay = get_double(*t, "weight_decay", cfg.training.weight_decay);
        cfg.training.beta1 = get_double(*t, "beta1", cfg.training.beta1);
        cfg.training.beta2 = get_double(*t, "beta2", cfg.training.beta2);
        cfg.training.grad_clip_norm = get_double(*t, "grad_clip_norm", cfg.training.grad_clip_norm);
        cfg.training.warmup_steps = get_u64(*t, "warmup_steps", cfg.training.warmup_steps);
        cfg.training.max_steps = get_u64(*t, "max_steps", cfg.training.max_steps);
        cfg.training.checkpoint_interval =
            get_u64(*t, "checkpoint_interval", cfg.training.checkpoint_interval);
        cfg.training.eval_interval = get_u64(*t, "eval_interval", cfg.training.eval_interval);
    }
    if (const JsonValue* inf = root.find("inference")) {
        if (!inf->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'inference' must be an object");
        }
        cfg.inference.context_length =
            get_u32(*inf, "context_length", cfg.inference.context_length);
        cfg.inference.temperature = get_double(*inf, "temperature", cfg.inference.temperature);
        cfg.inference.top_k = get_u32(*inf, "top_k", cfg.inference.top_k);
        cfg.inference.top_p = get_double(*inf, "top_p", cfg.inference.top_p);
        cfg.inference.max_new_tokens =
            get_u32(*inf, "max_new_tokens", cfg.inference.max_new_tokens);
        cfg.inference.stream = get_bool(*inf, "stream", cfg.inference.stream);
    }
    if (const JsonValue* l = root.find("logging")) {
        if (!l->is_object()) {
            throw MovinException(ErrorCode::ConfigValidationError, "'logging' must be an object");
        }
        cfg.logging.min_level = Logger::parse_level(get_string(*l, "level", "info"));
        cfg.logging.file_path = get_string(*l, "file", cfg.logging.file_path);
        cfg.logging.json_format = get_bool(*l, "json_format", cfg.logging.json_format);
    }
    return cfg;
}

std::vector<std::string> ConfigValidator::validate(const MovinConfig& cfg) {
    auto fail = [](const std::string& msg) -> void {
        throw MovinException(ErrorCode::ConfigValidationError, msg);
    };

    if (cfg.model.name.empty()) {
        fail("model.name must not be empty");
    }
    if (cfg.model.vocab_size < 256) {
        fail("model.vocab_size must be >= 256 for byte-level BPE");
    }
    if (cfg.model.hidden_dim == 0 || cfg.model.num_heads == 0 || cfg.model.num_layers == 0 ||
        cfg.model.intermediate_dim == 0 || cfg.model.max_context_length == 0) {
        fail("model dimensions (hidden_dim, num_heads, num_layers, intermediate_dim, max_context_length) must be > 0");
    }
    if (cfg.model.hidden_dim % cfg.model.num_heads != 0) {
        fail("model.hidden_dim must be divisible by model.num_heads");
    }
    if ((cfg.model.hidden_dim / cfg.model.num_heads) % 2 != 0) {
        fail("model head_dim (hidden_dim / num_heads) must be even for RoPE");
    }
    if (!std::isfinite(cfg.model.rms_norm_eps) || cfg.model.rms_norm_eps <= 0.0) {
        fail("model.rms_norm_eps must be finite and > 0");
    }
    if (!std::isfinite(cfg.model.rope_theta) || cfg.model.rope_theta <= 1.0) {
        fail("model.rope_theta must be finite and > 1.0");
    }

    if (cfg.runtime.max_ram_mb < 64) {
        fail("runtime.max_ram_mb must be >= 64 MiB");
    }
    if (cfg.runtime.storage_dir.empty()) {
        fail("runtime.storage_dir must not be empty");
    }

    if (cfg.training.micro_batch_size == 0 || cfg.training.batch_size == 0) {
        fail("training.batch_size and training.micro_batch_size must be > 0");
    }
    if (cfg.training.batch_size < cfg.training.micro_batch_size ||
        cfg.training.batch_size % cfg.training.micro_batch_size != 0) {
        fail("training.batch_size must be an integer multiple of training.micro_batch_size");
    }
    if (cfg.training.sequence_length == 0 ||
        cfg.training.sequence_length > cfg.model.max_context_length) {
        fail("training.sequence_length must be in [1, model.max_context_length]");
    }
    if (!std::isfinite(cfg.training.learning_rate) || cfg.training.learning_rate <= 0.0) {
        fail("training.learning_rate must be > 0");
    }
    if (!std::isfinite(cfg.training.min_learning_rate) ||
        cfg.training.min_learning_rate < 0.0 ||
        cfg.training.min_learning_rate > cfg.training.learning_rate) {
        fail("training.min_learning_rate must be in [0, learning_rate]");
    }
    if (!std::isfinite(cfg.training.weight_decay) || cfg.training.weight_decay < 0.0) {
        fail("training.weight_decay must be >= 0");
    }
    if (cfg.training.beta1 <= 0.0 || cfg.training.beta1 >= 1.0 ||
        cfg.training.beta2 <= 0.0 || cfg.training.beta2 >= 1.0) {
        fail("training.beta1 and training.beta2 must be in (0, 1)");
    }
    if (!std::isfinite(cfg.training.grad_clip_norm) || cfg.training.grad_clip_norm <= 0.0) {
        fail("training.grad_clip_norm must be > 0");
    }
    if (cfg.training.max_steps == 0) {
        fail("training.max_steps must be > 0");
    }

    if (cfg.inference.context_length == 0 ||
        cfg.inference.context_length > cfg.model.max_context_length) {
        fail("inference.context_length must be in [1, model.max_context_length]");
    }
    if (!std::isfinite(cfg.inference.temperature) || cfg.inference.temperature < 0.0) {
        fail("inference.temperature must be >= 0");
    }
    if (!std::isfinite(cfg.inference.top_p) || cfg.inference.top_p <= 0.0 ||
        cfg.inference.top_p > 1.0) {
        fail("inference.top_p must be in (0, 1]");
    }
    if (cfg.inference.max_new_tokens == 0) {
        fail("inference.max_new_tokens must be > 0");
    }

    std::vector<std::string> warnings;
    const ResourceEstimate est = ResourceEstimator::estimate(cfg);
    const std::uint64_t budget_bytes = cfg.runtime.max_ram_mb * 1024ULL * 1024ULL;
    if (est.training_ram_bytes_estimate > budget_bytes) {
        std::ostringstream oss;
        oss << "Estimated training RAM (" << Platform::format_bytes(est.training_ram_bytes_estimate)
            << ") exceeds runtime.max_ram_mb (" << cfg.runtime.max_ram_mb << " MiB)";
        warnings.push_back(oss.str());
    }

    const std::uint64_t host_ram = Platform::total_ram_bytes();
    if (host_ram > 0 && budget_bytes > host_ram) {
        std::ostringstream oss;
        oss << "Configured runtime.max_ram_mb (" << cfg.runtime.max_ram_mb
            << " MiB) exceeds detected physical host RAM ("
            << Platform::format_bytes(host_ram) << ")";
        warnings.push_back(oss.str());
    }

    return warnings;
}

ResourceEstimate ResourceEstimator::estimate(const MovinConfig& cfg) {
    ResourceEstimate est{};
    const std::uint64_t V = cfg.model.vocab_size;
    const std::uint64_t d = cfg.model.hidden_dim;
    const std::uint64_t L = cfg.model.num_layers;
    const std::uint64_t H = cfg.model.num_heads;
    const std::uint64_t d_ff = cfg.model.intermediate_dim;

    est.embedding_params = V * d;
    est.attention_params_per_layer = 4ULL * d * d;
    est.ffn_params_per_layer = 3ULL * d * d_ff;
    est.norm_params_total = (2ULL * L + 1ULL) * d;
    est.lm_head_params = cfg.model.tie_embeddings ? 0ULL : (V * d);

    est.total_parameters = est.embedding_params +
                           L * (est.attention_params_per_layer + est.ffn_params_per_layer) +
                           est.norm_params_total + est.lm_head_params;

    constexpr std::uint64_t kFp32Bytes = 4ULL;
    est.weights_bytes = est.total_parameters * kFp32Bytes;
    est.gradients_bytes = est.total_parameters * kFp32Bytes;
    est.optimizer_state_bytes = est.total_parameters * 2ULL * kFp32Bytes;  // AdamW m and v

    const std::uint64_t B = cfg.training.micro_batch_size;
    const std::uint64_t T = cfg.training.sequence_length;
    const std::uint64_t layer_scalars =
        (8ULL * B * T * d) + (2ULL * B * H * T * T) + (4ULL * B * T * d_ff);
    const std::uint64_t logits_scalars = B * T * V;
    est.activation_bytes_estimate = (L * layer_scalars + logits_scalars) * kFp32Bytes;

    const std::uint64_t T_inf = cfg.inference.context_length;
    est.kv_cache_bytes_fp32 = 2ULL * L * T_inf * d * kFp32Bytes;

    constexpr std::uint64_t kRuntimeOverheadBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB
    est.training_ram_bytes_estimate = est.weights_bytes + est.gradients_bytes +
                                      est.optimizer_state_bytes + est.activation_bytes_estimate +
                                      kRuntimeOverheadBytes;
    est.inference_ram_bytes_estimate =
        est.weights_bytes + est.kv_cache_bytes_fp32 + (16ULL * 1024ULL * 1024ULL);

    // Checkpoint includes weights + AdamW moments + header metadata
    est.checkpoint_storage_bytes = est.weights_bytes + est.optimizer_state_bytes + 4096ULL;

    const std::uint64_t matmul_params =
        L * (est.attention_params_per_layer + est.ffn_params_per_layer) + (V * d);
    est.flops_per_token_forward = (2ULL * matmul_params) + (4ULL * L * T * d);
    return est;
}

}  // namespace movin::core
