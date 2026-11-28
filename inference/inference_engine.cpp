#include "inference/inference_engine.hpp"
#include "inference/sampler.hpp"
#include "storage/checkpoint.hpp"
#include "tensor/cpu_tensor.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <random>
#include <sstream>

namespace movin::inference {

namespace {

std::vector<std::uint32_t> find_prompt_lookup_draft(const std::vector<std::uint32_t>& context,
                                                    std::uint32_t next_id,
                                                    std::uint32_t max_draft,
                                                    std::uint32_t max_total_draft,
                                                    std::uint32_t kNumSpecialTokens) {
    std::vector<std::uint32_t> draft;
    draft.push_back(next_id);
    if (max_draft == 0 || max_total_draft <= 1 || context.empty() || next_id < kNumSpecialTokens) {
        return draft;
    }

    // Search backwards for n-gram ending with [context tail..., next_id]
    const std::size_t max_tail = std::min<std::size_t>(max_draft, max_total_draft - 1);
    for (std::size_t gram = 3; gram >= 2; --gram) {
        const std::size_t prefix_in_ctx = gram - 1;
        if (context.size() < prefix_in_ctx) continue;

        // Scan most recent match in context
        for (std::size_t end = context.size(); end-- > prefix_in_ctx;) {
            if (context[end] != next_id) continue;
            bool match = true;
            for (std::size_t k = 0; k < prefix_in_ctx; ++k) {
                if (context[context.size() - prefix_in_ctx + k] !=
                    context[end - prefix_in_ctx + k]) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;

            // Draft up to max_tail tokens following `end` in `context`
            for (std::size_t off = 1; off <= max_tail && end + off < context.size(); ++off) {
                const std::uint32_t cand = context[end + off];
                if (cand < kNumSpecialTokens) break;
                draft.push_back(cand);
            }
            if (draft.size() >= 2) {
                return draft;
            }
            draft.resize(1);
        }
    }
    return draft;
}

}  // namespace

CpuInferenceEngine::CpuInferenceEngine(core::MovinConfig cfg,
                                       std::shared_ptr<tokenizer::ITokenizer> tokenizer)
    : cfg_(std::move(cfg)), tokenizer_(std::move(tokenizer)) {}

SamplingParams CpuInferenceEngine::default_sampling_params(const core::MovinConfig& cfg) {
    SamplingParams params;
    params.temperature = cfg.inference.temperature;
    params.top_k = cfg.inference.top_k;
    params.top_p = cfg.inference.top_p;
    params.max_new_tokens = cfg.inference.max_new_tokens;
    params.seed = cfg.runtime.seed;
    params.stream = cfg.inference.stream;
    params.enable_prompt_lookup_speculation = cfg.inference.enable_prompt_lookup;
    params.prompt_lookup_max_draft = cfg.inference.prompt_lookup_max_draft;
    params.enforce_json_grammar = false;
    return params;
}

void CpuInferenceEngine::set_tokenizer(std::shared_ptr<tokenizer::ITokenizer> tokenizer) {
    tokenizer_ = std::move(tokenizer);
}

core::Status CpuInferenceEngine::load_tokenizer(const std::string& tokenizer_dir) {
    auto tok = std::make_shared<tokenizer::ByteLevelBpeTokenizer>();
    auto st = tok->load(tokenizer_dir);
    if (!st.ok()) {
        return st;
    }
    tokenizer_ = std::move(tok);
    return core::Status::success();
}

void CpuInferenceEngine::initialize_model(std::uint64_t seed_override) {
    const std::uint64_t seed = (seed_override != 0) ? seed_override : cfg_.runtime.seed;
    model_ = std::make_unique<neural::TransformerModel>(
        cfg_.model, seed, cfg_.training.online_attention);
    kv_cache_ = model_->create_kv_cache();
    session_tokens_.clear();
    weights_ready_ = true;
}

core::Status CpuInferenceEngine::load_weights(const std::string& checkpoint_or_weights_path) {
    namespace fs = std::filesystem;
    if (checkpoint_or_weights_path.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Weights path cannot be empty");
    }

    std::error_code ec;
    fs::path resolved(checkpoint_or_weights_path);
    if (fs::is_directory(resolved, ec)) {
        resolved /= "weights.bin";
    }
    if (!fs::exists(resolved, ec)) {
        return core::Status::error(core::ErrorCode::FileNotFound,
                                   "Weights file not found: " + resolved.string());
    }

    auto candidate_model = std::make_unique<neural::TransformerModel>(
        cfg_.model, cfg_.runtime.seed, cfg_.training.online_attention);
    auto st = storage::CheckpointManager::load_weights(resolved.string(), *candidate_model);
    if (!st.ok()) {
        return st;
    }

    model_ = std::move(candidate_model);
    kv_cache_ = model_->create_kv_cache();
    session_tokens_.clear();
    weights_ready_ = true;
    return core::Status::success();
}

void CpuInferenceEngine::reset_session() noexcept {
    session_tokens_.clear();
    if (kv_cache_) {
        kv_cache_->reset();
    }
}

core::Status CpuInferenceEngine::save_kv_prefix(const std::string& path,
                                                std::uint64_t prefix_hash) const {
    if (!kv_cache_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "KV cache not initialized");
    }
    return kv_cache_->save_prefix(path, prefix_hash);
}

core::Status CpuInferenceEngine::load_kv_prefix(const std::string& path,
                                                std::uint64_t expected_hash,
                                                std::vector<std::uint32_t> prefix_tokens) {
    if (!kv_cache_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "KV cache not initialized");
    }
    auto st = kv_cache_->load_prefix(path, expected_hash);
    if (!st.ok()) return st;

    if (prefix_tokens.size() != kv_cache_->current_length()) {
        kv_cache_->reset();
        session_tokens_.clear();
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Loaded KV prefix length does not match token list size");
    }
    session_tokens_ = std::move(prefix_tokens);
    return core::Status::success();
}

bool CpuInferenceEngine::is_ready() const noexcept {
    return weights_ready_ && model_ != nullptr && kv_cache_ != nullptr && tokenizer_ != nullptr;
}

std::uint32_t CpuInferenceEngine::kv_cache_length() const noexcept {
    return kv_cache_ ? kv_cache_->current_length() : 0U;
}

std::uint32_t CpuInferenceEngine::effective_context_length() const noexcept {
    if (cfg_.inference.context_length == 0) return cfg_.model.max_context_length;
    return std::min(cfg_.inference.context_length, cfg_.model.max_context_length);
}

bool CpuInferenceEngine::is_special_token(std::uint32_t token_id) const noexcept {
    if (!tokenizer_) return false;
    const auto& sp = tokenizer_->special_tokens();
    return token_id == sp.pad_id || token_id == sp.bos_id || token_id == sp.eos_id ||
           token_id == sp.unk_id || token_id == sp.tool_call_start_id ||
           token_id == sp.tool_call_end_id || token_id == sp.tool_result_start_id ||
           token_id == sp.tool_result_end_id;
}

core::Status CpuInferenceEngine::generate(std::string_view prompt,
                                          const SamplingParams& params,
                                          const TokenCallback& on_token,
                                          GenerationStats* out_stats,
                                          JsonGrammarFsm* grammar_constraint) {
    if (!weights_ready_ || !model_ || !kv_cache_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Model weights have not been loaded");
    }
    if (!tokenizer_) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Tokenizer has not been loaded");
    }

    const std::uint32_t eff_ctx = effective_context_length();
    if (eff_ctx == 0) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "Effective context length must be > 0");
    }

    auto prompt_ids = tokenizer_->encode(prompt, true, false);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tokenizer_->special_tokens().bos_id);
    }

    const std::size_t reserve =
        params.max_new_tokens > 0
            ? std::min<std::size_t>(params.max_new_tokens, std::max<std::size_t>(1, eff_ctx / 2))
            : 0;
    const std::size_t max_prompt =
        (eff_ctx > reserve) ? (eff_ctx - reserve) : std::max<std::size_t>(1, eff_ctx - 1);
    if (prompt_ids.size() > max_prompt) {
        prompt_ids.erase(prompt_ids.begin(),
                         prompt_ids.end() - static_cast<std::ptrdiff_t>(max_prompt));
    }

    // Reuse prefix KV cache if enabled and matching leading prompt tokens
    std::size_t lcp = 0;
    if (cfg_.inference.enable_prefix_kv_cache && !session_tokens_.empty() &&
        kv_cache_->current_length() == session_tokens_.size()) {
        const std::size_t common_lim = std::min(session_tokens_.size(), prompt_ids.size());
        while (lcp < common_lim && session_tokens_[lcp] == prompt_ids[lcp]) {
            ++lcp;
        }
        if (lcp == prompt_ids.size()) {
            // Rewind by 1 token so the final prompt position yields next-token logits
            lcp = prompt_ids.size() - 1;
        }
        kv_cache_->truncate(static_cast<std::uint32_t>(lcp));
        session_tokens_.resize(lcp);
    } else {
        kv_cache_->reset();
        session_tokens_.clear();
    }

    std::vector<std::uint32_t> prefill_ids(
        prompt_ids.begin() + static_cast<std::ptrdiff_t>(lcp), prompt_ids.end());

    const auto t_prefill_0 = std::chrono::steady_clock::now();
    auto prefill_out = model_->forward(
        prefill_ids, 1, static_cast<std::uint32_t>(prefill_ids.size()), kv_cache_.get());
    session_tokens_.insert(session_tokens_.end(), prefill_ids.begin(), prefill_ids.end());
    const auto t_prefill_1 = std::chrono::steady_clock::now();

    const double prefill_ms =
        std::chrono::duration<double, std::milli>(t_prefill_1 - t_prefill_0).count();

    const std::size_t V = cfg_.model.vocab_size;
    const std::uint32_t active_vocab_lim =
        std::min<std::uint32_t>(tokenizer_->vocab_size(), cfg_.model.vocab_size);
    const std::uint32_t eos_id = tokenizer_->special_tokens().eos_id;
    const auto& vocab_bytes = tokenizer_->vocab_bytes();

    JsonGrammarFsm owned_fsm;
    JsonGrammarFsm* active_fsm = grammar_constraint;
    if (active_fsm == nullptr && params.enforce_json_grammar) {
        active_fsm = &owned_fsm;
    }

    std::vector<float> masked_logits(V);
    std::vector<std::uint8_t> allowed_mask;
    std::mt19937_64 rng(params.seed);

    auto select_next = [&](std::span<const float> logits_row) -> std::uint32_t {
        if (active_fsm != nullptr) {
            active_fsm->compute_allowed_token_mask(vocab_bytes, allowed_mask, eos_id);
            const auto& sp = tokenizer_->special_tokens();
            auto mask_out = [&](std::uint32_t id) {
                if (id < allowed_mask.size() && id != eos_id) {
                    allowed_mask[id] = 0;
                }
            };
            mask_out(sp.pad_id);
            mask_out(sp.bos_id);
            mask_out(sp.unk_id);
            mask_out(sp.tool_call_start_id);
            mask_out(sp.tool_call_end_id);
            mask_out(sp.tool_result_start_id);
            mask_out(sp.tool_result_end_id);

            bool any_allowed = false;
            const std::size_t check_lim = std::min<std::size_t>(active_vocab_lim, allowed_mask.size());
            for (std::size_t i = 0; i < check_lim; ++i) {
                if (allowed_mask[i] != 0) {
                    any_allowed = true;
                    break;
                }
            }
            if (!any_allowed) {
                return eos_id;
            }
            std::copy(logits_row.begin(), logits_row.end(), masked_logits.begin());
            JsonGrammarFsm::apply_logit_mask(masked_logits, allowed_mask);
            return Sampler::sample_token(masked_logits, params, rng, active_vocab_lim);
        }
        return Sampler::sample_token(logits_row, params, rng, active_vocab_lim);
    };

    const auto& prefill_tensor = dynamic_cast<const tensor::CpuTensor&>(*prefill_out.logits);
    std::uint32_t next_id = select_next(
        prefill_tensor.span_f32().subspan((prefill_ids.size() - 1) * V, V));

    Utf8StreamBuffer utf8_buf;
    std::string non_stream_accum;
    GenerationStats stats{};
    stats.prompt_tokens = static_cast<std::uint32_t>(prompt_ids.size());
    stats.prefill_ms = prefill_ms;

    bool aborted = false;
    bool fsm_error = false;

    auto emit_token = [&](std::uint32_t tok_id) {
        ++stats.generated_tokens;
        if (tok_id >= vocab_bytes.size() || is_special_token(tok_id)) {
            return;
        }
        const std::string& tok_bytes = vocab_bytes[tok_id];
        if (active_fsm != nullptr) {
            if (!active_fsm->advance_bytes(tok_bytes)) {
                fsm_error = true;
                return;
            }
        }
        const std::string ready = utf8_buf.push(tok_bytes);
        if (!ready.empty()) {
            if (params.stream) {
                if (on_token && !on_token(ready)) {
                    aborted = true;
                }
            } else {
                non_stream_accum.append(ready);
            }
        }
    };

    const auto t_dec_0 = std::chrono::steady_clock::now();
    const bool use_speculation =
        params.enable_prompt_lookup_speculation &&
        params.temperature <= 0.0 &&
        params.prompt_lookup_max_draft > 0 &&
        active_fsm == nullptr;

    while (stats.generated_tokens < params.max_new_tokens && !aborted && !fsm_error) {
        if (next_id == eos_id) {
            break;
        }
        if (active_fsm != nullptr && active_fsm->is_complete()) {
            break;
        }

        const std::uint32_t remain_gen = params.max_new_tokens - stats.generated_tokens;
        const std::uint32_t cur_kv = kv_cache_->current_length();
        const std::uint32_t remain_kv = (eff_ctx > cur_kv) ? (eff_ctx - cur_kv) : 0;

        if (use_speculation && remain_gen >= 2 && remain_kv >= 2) {
            const std::uint32_t max_total = std::min(remain_gen, remain_kv);
            const auto draft = find_prompt_lookup_draft(
                session_tokens_,
                next_id,
                params.prompt_lookup_max_draft,
                max_total,
                tokenizer::ByteLevelBpeTokenizer::kNumSpecialTokens);

            if (draft.size() >= 2) {
                const std::uint32_t kv_before = kv_cache_->current_length();
                auto spec_out = model_->forward(
                    draft, 1, static_cast<std::uint32_t>(draft.size()), kv_cache_.get());
                const auto& spec_tensor = dynamic_cast<const tensor::CpuTensor&>(*spec_out.logits);
                const auto spec_span = spec_tensor.span_f32();

                std::uint32_t accepted_in_kv = 0;
                for (std::size_t j = 0; j < draft.size(); ++j) {
                    emit_token(draft[j]);
                    ++accepted_in_kv;
                    session_tokens_.push_back(draft[j]);

                    const std::uint32_t pred = select_next(spec_span.subspan(j * V, V));
                    if (j + 1 < draft.size() && pred == draft[j + 1] && !aborted &&
                        stats.generated_tokens < params.max_new_tokens && pred != eos_id) {
                        ++stats.speculative_accepted_tokens;
                        continue;
                    }
                    if (j + 1 < draft.size()) {
                        kv_cache_->truncate(kv_before + accepted_in_kv);
                    }
                    next_id = pred;
                    break;
                }
                continue;
            }
        }

        emit_token(next_id);
        if (aborted || fsm_error) {
            break;
        }
        if (active_fsm != nullptr && active_fsm->is_complete()) {
            break;
        }
        if (stats.generated_tokens >= params.max_new_tokens) {
            break;
        }
        if (kv_cache_->current_length() >= eff_ctx) {
            break;
        }

        auto step_out = model_->forward({next_id}, 1, 1, kv_cache_.get());
        session_tokens_.push_back(next_id);
        const auto& step_tensor = dynamic_cast<const tensor::CpuTensor&>(*step_out.logits);
        next_id = select_next(step_tensor.span_f32().subspan(0, V));
    }

    const std::string tail = utf8_buf.flush();
    if (!tail.empty() && !aborted) {
        if (params.stream) {
            if (on_token) {
                (void)on_token(tail);
            }
        } else {
            non_stream_accum.append(tail);
        }
    }
    if (!params.stream && !non_stream_accum.empty() && on_token && !aborted) {
        (void)on_token(non_stream_accum);
    }

    const auto t_dec_1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec_1 - t_dec_0).count();
    const double decode_secs = stats.decode_ms / 1000.0;
    stats.tokens_per_second =
        (decode_secs > 0.0 && stats.generated_tokens > 0)
            ? (static_cast<double>(stats.generated_tokens) / decode_secs)
            : 0.0;

    if (out_stats != nullptr) {
        *out_stats = stats;
    }

    if (fsm_error) {
        return core::Status::error(core::ErrorCode::InternalError,
                                   "Grammar FSM entered invalid state during decoding");
    }
    return core::Status::success();
}

ChatSession::ChatSession(CpuInferenceEngine& engine, std::string workspace_root)
    : engine_(engine),
      compactor_(std::max<std::uint32_t>(32U, engine.effective_context_length()),
                 engine.config().agent.compaction_trigger_ratio) {
    const std::uint32_t ctx = engine_.effective_context_length();
    // Bound loaded MOVIN.md bytes conservatively so compact models still retain turn budget
    const std::size_t max_mem_bytes =
        std::min<std::size_t>(agent::ProjectMemoryLoader::kDefaultMaxBytes,
                              static_cast<std::size_t>(ctx) * 2U);
    memory_docs_ = agent::ProjectMemoryLoader::load(
        workspace_root, engine_.config().agent.project_memory_file, max_mem_bytes);
    reset();
}

void ChatSession::reset() {
    compactor_ = agent::ContextCompactor(
        std::max<std::uint32_t>(32U, engine_.effective_context_length()),
        engine_.config().agent.compaction_trigger_ratio);

    const std::string pinned = agent::ProjectMemoryLoader::render_pinned_block(memory_docs_);
    if (!pinned.empty()) {
        compactor_.append_turn(agent::TurnRole::System, pinned, true, "project_memory");
    }
    engine_.reset_session();
}

std::string ChatSession::format_prompt() const {
    std::ostringstream oss;
    for (const auto& turn : compactor_.turns()) {
        switch (turn.role) {
            case agent::TurnRole::System:
                oss << turn.content << "\n\n";
                break;
            case agent::TurnRole::CompactedSummary:
                oss << turn.content << "\n";
                break;
            case agent::TurnRole::User:
                oss << "User: " << turn.content << "\n";
                break;
            case agent::TurnRole::Assistant:
                oss << "Assistant: " << turn.content << "\n";
                break;
            case agent::TurnRole::ToolResult:
                oss << "Tool[" << turn.tag << "]: " << turn.content << "\n";
                break;
        }
    }
    oss << "Assistant: ";
    return oss.str();
}

core::Status ChatSession::send_user_message(std::string user_text,
                                            const SamplingParams& params,
                                            const TokenCallback& on_token,
                                            std::string* out_assistant_reply,
                                            GenerationStats* out_stats,
                                            agent::CompactionReport* out_compaction) {
    if (user_text.empty()) {
        return core::Status::error(core::ErrorCode::InvalidArgument,
                                   "User message cannot be empty");
    }

    compactor_.append_turn(agent::TurnRole::User, std::move(user_text), false);
    const auto comp_report = compactor_.compact_if_needed(false);
    if (out_compaction != nullptr) {
        *out_compaction = comp_report;
    }

    SamplingParams effective_params = params;
    if (json_mode_) {
        effective_params.enforce_json_grammar = true;
    }

    const std::string prompt = format_prompt();
    std::string reply_text;
    auto wrapped_cb = [&reply_text, &on_token](std::string_view chunk) -> bool {
        reply_text.append(chunk.data(), chunk.size());
        if (on_token) {
            return on_token(chunk);
        }
        return true;
    };

    JsonGrammarFsm fsm;
    JsonGrammarFsm* fsm_ptr = effective_params.enforce_json_grammar ? &fsm : nullptr;
    auto st = engine_.generate(prompt, effective_params, wrapped_cb, out_stats, fsm_ptr);
    if (!st.ok()) {
        return st;
    }

    compactor_.append_turn(agent::TurnRole::Assistant, reply_text, false);
    if (out_assistant_reply != nullptr) {
        *out_assistant_reply = std::move(reply_text);
    }
    return core::Status::success();
}

}  // namespace movin::inference
