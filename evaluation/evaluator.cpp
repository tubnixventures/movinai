#include "evaluation/evaluator.hpp"
#include "datasets/token_shard.hpp"
#include "math/scalar_math.hpp"
#include "tensor/cpu_tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace movin::evaluation {

namespace {

std::string json_escape(std::string_view input) {
    std::ostringstream oss;
    oss << '"';
    for (const char ch : input) {
        const auto b = static_cast<unsigned char>(ch);
        switch (b) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (b < 0x20U) {
                    oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                        << static_cast<unsigned int>(b) << std::dec;
                } else {
                    oss << ch;
                }
                break;
        }
    }
    oss << '"';
    return oss.str();
}

DomainEvalMetrics evaluate_token_stream(neural::TransformerModel& model,
                                        const std::string& domain_name,
                                        const std::vector<std::uint32_t>& tokens,
                                        std::size_t raw_bytes,
                                        std::uint32_t max_seq_len,
                                        std::uint32_t max_chunks) {
    DomainEvalMetrics metrics;
    metrics.domain = domain_name;
    if (tokens.size() < 2) {
        return metrics;
    }

    const std::size_t V = model.config().vocab_size;
    const std::size_t ctx_lim =
        std::min<std::size_t>(std::max<std::uint32_t>(1, max_seq_len),
                              model.config().max_context_length);

    double sum_nll = 0.0;
    std::uint64_t evaluated_tokens = 0;
    std::uint32_t chunk_idx = 0;

    std::size_t pos = 0;
    while (pos + 1 < tokens.size()) {
        if (max_chunks > 0 && chunk_idx >= max_chunks) {
            break;
        }
        const std::size_t remain = tokens.size() - pos - 1;
        const std::size_t T = std::min(ctx_lim, remain);

        std::vector<std::uint32_t> in_tok(tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                                          tokens.begin() + static_cast<std::ptrdiff_t>(pos + T));
        std::vector<std::uint32_t> tgt_tok(tokens.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                                           tokens.begin() + static_cast<std::ptrdiff_t>(pos + 1 + T));

        auto out = model.forward(in_tok, 1, static_cast<std::uint32_t>(T), nullptr);
        const auto& logits_t = dynamic_cast<const tensor::CpuTensor&>(*out.logits);
        const auto ls = logits_t.span_f32();

        for (std::size_t t = 0; t < T; ++t) {
            sum_nll += static_cast<double>(
                math::cross_entropy_single(ls.subspan(t * V, V), tgt_tok[t]));
        }

        evaluated_tokens += static_cast<std::uint64_t>(T);
        pos += T;
        ++chunk_idx;
    }

    metrics.total_tokens = evaluated_tokens;
    if (evaluated_tokens > 0) {
        metrics.mean_loss = sum_nll / static_cast<double>(evaluated_tokens);
        metrics.perplexity = std::exp(std::min(metrics.mean_loss, 20.0));
    }
    if (raw_bytes > 0 && !tokens.empty()) {
        metrics.bytes_per_token =
            static_cast<double>(raw_bytes) / static_cast<double>(tokens.size());
    }
    return metrics;
}

}  // namespace

DomainEvalMetrics Evaluator::evaluate_texts(neural::TransformerModel& model,
                                            const tokenizer::ITokenizer& tokenizer,
                                            const std::string& domain_name,
                                            const std::vector<std::string>& texts,
                                            std::uint32_t max_seq_len) {
    std::vector<std::uint32_t> stream;
    std::size_t total_bytes = 0;
    for (const auto& t : texts) {
        if (t.empty()) continue;
        total_bytes += t.size();
        const auto enc = tokenizer.encode(t, false, true);
        stream.insert(stream.end(), enc.begin(), enc.end());
    }
    return evaluate_token_stream(model, domain_name, stream, total_bytes, max_seq_len, 0);
}

DomainEvalMetrics Evaluator::evaluate_shard(neural::TransformerModel& model,
                                            const std::string& domain_name,
                                            const std::string& shard_path,
                                            std::uint32_t seq_len,
                                            std::uint32_t max_batches) {
    datasets::TokenShardReader reader;
    auto st = reader.open(shard_path);
    if (!st.ok()) {
        throw core::MovinException(st.code, st.message);
    }
    return evaluate_token_stream(model, domain_name, reader.tokens(), 0, seq_len, max_batches);
}

GenerationProbe Evaluator::generate_greedy(neural::TransformerModel& model,
                                           const tokenizer::ITokenizer& tokenizer,
                                           const std::string& domain,
                                           const std::string& prompt,
                                           std::uint32_t max_new_tokens) {
    GenerationProbe probe;
    probe.domain = domain;
    probe.prompt = prompt;

    auto prompt_ids = tokenizer.encode(prompt, true, false);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tokenizer.special_tokens().bos_id);
    }

    const std::size_t max_ctx = model.config().max_context_length;
    const std::size_t reserve = std::min<std::size_t>(max_new_tokens, max_ctx / 2);
    const std::size_t max_prompt = std::max<std::size_t>(1, max_ctx - reserve);
    if (prompt_ids.size() > max_prompt) {
        prompt_ids.erase(prompt_ids.begin(),
                         prompt_ids.end() - static_cast<std::ptrdiff_t>(max_prompt));
    }

    auto kv = model.create_kv_cache();
    const auto t0 = std::chrono::steady_clock::now();

    auto out = model.forward(
        prompt_ids, 1, static_cast<std::uint32_t>(prompt_ids.size()), kv.get());
    const std::size_t V = model.config().vocab_size;

    auto argmax_last_logit = [V](const tensor::CpuTensor& logits, std::size_t seq_pos) {
        const auto ls = logits.span_f32().subspan(seq_pos * V, V);
        std::uint32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < V; ++i) {
            if (ls[i] > best_val) {
                best_val = ls[i];
                best_id = static_cast<std::uint32_t>(i);
            }
        }
        return best_id;
    };

    const auto& first_logits = dynamic_cast<const tensor::CpuTensor&>(*out.logits);
    std::uint32_t next_id = argmax_last_logit(first_logits, prompt_ids.size() - 1);

    std::vector<std::uint32_t> generated;
    const std::uint32_t eos_id = tokenizer.special_tokens().eos_id;

    for (std::uint32_t step = 0; step < max_new_tokens; ++step) {
        if (next_id == eos_id) {
            break;
        }
        // Only emit tokens valid in tokenizer vocab (clamp gracefully if model V > tok V)
        if (next_id < tokenizer.vocab_size()) {
            generated.push_back(next_id);
        }
        if (kv->current_length() >= max_ctx) {
            break;
        }
        auto step_out = model.forward({next_id}, 1, 1, kv.get());
        const auto& step_logits = dynamic_cast<const tensor::CpuTensor&>(*step_out.logits);
        next_id = argmax_last_logit(step_logits, 0);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    probe.generated_tokens = static_cast<std::uint32_t>(generated.size());
    probe.completion = tokenizer.decode(generated, true);
    probe.tokens_per_second =
        (secs > 0.0 && probe.generated_tokens > 0)
            ? (static_cast<double>(probe.generated_tokens) / secs)
            : 0.0;
    return probe;
}

core::Status Evaluator::write_report_json(const std::string& output_path,
                                          const BaselineEvalReport& report) {
    namespace fs = std::filesystem;
    const fs::path dst(output_path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
        if (ec) {
            return core::Status::error(core::ErrorCode::IoError,
                                       "Failed creating report directory: " + ec.message());
        }
    }

    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed opening evaluation report for write: " + output_path);
    }

    auto write_domain = [&ofs](const char* key, const DomainEvalMetrics& m, bool comma) {
        ofs << "  \"" << key << "\": {\n"
            << "    \"domain\": " << json_escape(m.domain) << ",\n"
            << "    \"total_tokens\": " << m.total_tokens << ",\n"
            << "    \"mean_loss\": " << m.mean_loss << ",\n"
            << "    \"perplexity\": " << m.perplexity << ",\n"
            << "    \"bytes_per_token\": " << m.bytes_per_token << "\n"
            << "  }" << (comma ? "," : "") << "\n";
    };

    ofs << std::setprecision(10)
        << "{\n"
        << "  \"model_name\": " << json_escape(report.model_name) << ",\n"
        << "  \"parameter_count\": " << report.parameter_count << ",\n"
        << "  \"vocab_size\": " << report.vocab_size << ",\n"
        << "  \"train_step\": " << report.train_step << ",\n"
        << "  \"tokens_seen\": " << report.tokens_seen << ",\n"
        << "  \"initial_val_loss\": " << report.initial_val_loss << ",\n"
        << "  \"initial_val_ppl\": " << report.initial_val_ppl << ",\n"
        << "  \"final_val_loss\": " << report.final_val_loss << ",\n"
        << "  \"final_val_ppl\": " << report.final_val_ppl << ",\n";

    write_domain("val_en", report.en_metrics, true);
    write_domain("val_sw", report.sw_metrics, true);
    write_domain("val_code", report.code_metrics, true);

    ofs << "  \"probes\": [\n";
    for (std::size_t i = 0; i < report.probes.size(); ++i) {
        const auto& p = report.probes[i];
        ofs << "    {\n"
            << "      \"domain\": " << json_escape(p.domain) << ",\n"
            << "      \"prompt\": " << json_escape(p.prompt) << ",\n"
            << "      \"completion\": " << json_escape(p.completion) << ",\n"
            << "      \"generated_tokens\": " << p.generated_tokens << ",\n"
            << "      \"tokens_per_second\": " << p.tokens_per_second << "\n"
            << "    }" << (i + 1 < report.probes.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";

    ofs.flush();
    if (!ofs.good()) {
        return core::Status::error(core::ErrorCode::IoError,
                                   "Failed writing evaluation report: " + output_path);
    }
    return core::Status::success();
}

}  // namespace movin::evaluation
