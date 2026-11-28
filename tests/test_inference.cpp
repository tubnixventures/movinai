#include "autograd/ops.hpp"
#include "core/config.hpp"
#include "core/json.hpp"
#include "datasets/token_shard.hpp"
#include "inference/grammar_fsm.hpp"
#include "inference/inference_engine.hpp"
#include "inference/sampler.hpp"
#include "neural/transformer_model.hpp"
#include "optimizer/adamw.hpp"
#include "storage/checkpoint.hpp"
#include "tensor/cpu_tensor.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << '\n';
        ++g_failures;
    }
}

movin::core::MovinConfig make_tiny_inference_config() {
    movin::core::MovinConfig cfg{};
    cfg.model.name = "movin-infer-test";
    cfg.model.vocab_size = 360;
    cfg.model.hidden_dim = 32;
    cfg.model.num_layers = 2;
    cfg.model.num_heads = 4;
    cfg.model.num_kv_heads = 2;  // Exercise GQA
    cfg.model.intermediate_dim = 64;
    cfg.model.max_context_length = 96;
    cfg.model.tie_embeddings = true;

    cfg.runtime.seed = 42;
    cfg.training.sequence_length = 32;
    cfg.inference.context_length = 96;
    cfg.inference.temperature = 0.0;
    cfg.inference.top_k = 20;
    cfg.inference.top_p = 0.9;
    cfg.inference.max_new_tokens = 24;
    cfg.inference.stream = true;
    cfg.inference.enable_prefix_kv_cache = true;
    cfg.inference.enable_prompt_lookup = true;
    cfg.inference.prompt_lookup_max_draft = 4;
    return cfg;
}

std::shared_ptr<movin::tokenizer::ByteLevelBpeTokenizer> build_test_tokenizer(
    std::uint32_t target_vocab_size) {
    auto tok = std::make_shared<movin::tokenizer::ByteLevelBpeTokenizer>();
    movin::tokenizer::TokenizerConfig tcfg{};
    tcfg.target_vocab_size = target_vocab_size;
    tcfg.min_merge_frequency = 2;
    const std::vector<std::string> corpus = {
        "{\"tool\":\"read_file\",\"path\":\"src/main.cpp\",\"ok\":true}",
        "{\"status\":\"ok\",\"items\":[1,2,3],\"lang\":\"sw\"}",
        "Habari rafiki! Kumbukumbu ya CPU na msimbo wa C++ hufanya kazi vizuri.",
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta",
        "int sum_vec(const std::vector<int>& v) { return v.size(); }",
    };
    const auto st = tok->train_from_corpus(corpus, tcfg);
    check(st.ok(), "test tokenizer training succeeded");
    return tok;
}

void test_sampler_deterministic() {
    std::vector<float> logits = {
        -std::numeric_limits<float>::infinity(),
        1.2F,
        4.5F,
        2.0F,
        -std::numeric_limits<float>::infinity(),
    };
    movin::inference::SamplingParams greedy{};
    greedy.temperature = 0.0;
    std::mt19937_64 rng1(777);
    check(movin::inference::Sampler::sample_token(logits, greedy, rng1) == 2U,
          "greedy sampler picks argmax among finite logits");
    check(movin::inference::Sampler::sample_token(logits, greedy, rng1, 2U) == 1U,
          "active_vocab_limit restricts candidate range");

    movin::inference::SamplingParams topk1{};
    topk1.temperature = 0.8;
    topk1.top_k = 1;
    topk1.top_p = 1.0;
    check(movin::inference::Sampler::sample_token(logits, topk1, rng1) == 2U,
          "top_k=1 selects top candidate deterministically");

    movin::inference::SamplingParams top_p_params{};
    top_p_params.temperature = 0.7;
    top_p_params.top_k = 4;
    top_p_params.top_p = 0.9;
    std::mt19937_64 rng_a(12345);
    std::mt19937_64 rng_b(12345);
    const auto s_a = movin::inference::Sampler::sample_token(logits, top_p_params, rng_a);
    const auto s_b = movin::inference::Sampler::sample_token(logits, top_p_params, rng_b);
    check(s_a == s_b, "identical seeds yield identical sampled token");
    check(s_a >= 1U && s_a <= 3U, "sampled token respects finite logit mask");
}

void test_utf8_stream_buffer() {
    const std::string original = "Kiswahili: neno la kwanza — njia njema 👍";
    movin::inference::Utf8StreamBuffer buf;
    std::string reassembled;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const std::string piece = buf.push(std::string_view(original.data() + i, 1));
        if (!piece.empty()) {
            // Every emitted chunk must end on a valid UTF-8 codepoint boundary
            const auto last_byte = static_cast<unsigned char>(piece.back());
            if ((last_byte & 0x80U) != 0) {
                // Multi-byte codepoint end must be a valid continuation byte (never leading byte)
                check((last_byte & 0xC0U) == 0x80U,
                      "streaming chunk never cuts multi-byte UTF-8 sequence at lead byte");
            }
            reassembled.append(piece);
        }
    }
    reassembled.append(buf.flush());
    check(reassembled == original, "UTF-8 byte-by-byte buffering reconstructs original string");
}

void test_checkpoint_load_streaming_and_prefix(const std::filesystem::path& tmp_root) {
    auto cfg = make_tiny_inference_config();
    auto tok = build_test_tokenizer(cfg.model.vocab_size);
    cfg.model.vocab_size = tok->vocab_size();

    const auto tok_dir = tmp_root / "tokenizer";
    const auto ckpt_dir = tmp_root / "ckpt_test";
    check(tok->save(tok_dir.string()).ok(), "save test tokenizer");

    movin::neural::TransformerModel model(cfg.model, 99ULL, false);
    const auto weights_path = ckpt_dir / "weights.bin";
    check(movin::storage::CheckpointManager::save_weights(weights_path.string(), model).ok(),
          "save checkpoint weights.bin");

    movin::inference::CpuInferenceEngine engine(cfg);
    check(engine.load_tokenizer(tok_dir.string()).ok(), "load tokenizer into CpuInferenceEngine");
    check(engine.load_weights(ckpt_dir.string()).ok(),
          "load weights from checkpoint directory path");
    check(engine.is_ready(), "engine reports ready after tokenizer and weights load");

    // 1. Streaming and early abort check
    std::size_t callback_calls = 0;
    movin::inference::SamplingParams p = movin::inference::CpuInferenceEngine::default_sampling_params(cfg);
    p.temperature = 0.0;
    p.max_new_tokens = 12;
    movin::inference::GenerationStats stats{};
    std::string out_full;
    const auto st1 = engine.generate(
        "Habari",
        p,
        [&](std::string_view chunk) {
            ++callback_calls;
            out_full.append(chunk.data(), chunk.size());
            return true;
        },
        &stats);
    check(st1.ok(), "greedy generation succeeded");
    check(stats.prompt_tokens > 0 && stats.generated_tokens > 0 && stats.generated_tokens <= 12,
          "GenerationStats populated accurately");
    check(callback_calls > 0, "streaming callback invoked incrementally");

    // Early abort on first chunk
    std::size_t abort_calls = 0;
    movin::inference::GenerationStats abort_stats{};
    check(engine.generate(
              "Habari",
              p,
              [&](std::string_view) {
                  ++abort_calls;
                  return false;
              },
              &abort_stats)
              .ok(),
          "early abort callback exits cleanly");
    check(abort_calls == 1, "early abort stops further streaming callbacks");

    // 2. Prefix KV cache reuse yields identical output to fresh reset session
    engine.reset_session();
    p.enable_prompt_lookup_speculation = false;
    std::string a1;
    check(engine.generate("alpha beta", p, [&](std::string_view c) {
        a1.append(c.data(), c.size());
        return true;
    }).ok(),
          "first prefix run succeeded");

    // Now extend prefix ("alpha beta gamma") reusing cached KV prefix
    std::string ext_reused;
    check(engine.generate("alpha beta gamma", p, [&](std::string_view c) {
        ext_reused.append(c.data(), c.size());
        return true;
    }).ok(),
          "extended prefix run with KV reuse succeeded");

    engine.reset_session();
    std::string ext_fresh;
    check(engine.generate("alpha beta gamma", p, [&](std::string_view c) {
        ext_fresh.append(c.data(), c.size());
        return true;
    }).ok(),
          "extended prefix run from clean KV cache succeeded");
    check(ext_reused == ext_fresh,
          "prefix KV-cache reuse produces bit-identical output to fresh prefill");
}

void test_json_grammar_constrained_decoding(const std::filesystem::path& tmp_root) {
    auto cfg = make_tiny_inference_config();
    auto tok = build_test_tokenizer(cfg.model.vocab_size);
    cfg.model.vocab_size = tok->vocab_size();

    // Train model briefly on a target JSON sample so greedy constrained decoding completes valid JSON
    const std::string target_json = "{\"ok\":true,\"n\":1}";
    const auto ids = tok->encode(target_json, true, true);
    check(ids.size() >= 4, "JSON training sequence encoded");

    movin::neural::TransformerModel model(cfg.model, 17ULL, false);
    movin::optimizer::AdamWConfig ocfg{};
    ocfg.learning_rate = 0.02;
    ocfg.beta1 = 0.9;
    ocfg.beta2 = 0.99;
    ocfg.weight_decay = 0.0;
    movin::optimizer::AdamWOptimizer opt(model.autograd_parameters(), ocfg);
    const std::size_t V = cfg.model.vocab_size;
    const std::size_t T = ids.size() - 1;
    std::vector<std::uint32_t> x_tok(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(T));
    std::vector<std::uint32_t> y_tok(ids.begin() + 1, ids.begin() + 1 + static_cast<std::ptrdiff_t>(T));
    auto y_tensor = movin::tensor::CpuTensor::from_u32_vector(movin::tensor::Shape({T}), y_tok);

    for (int step = 0; step < 30; ++step) {
        opt.zero_grad();
        auto logits = model.forward_autograd(x_tok, 1, static_cast<std::uint32_t>(T));
        auto logits_2d = movin::autograd::ops::reshape(logits, movin::tensor::Shape({T, V}));
        auto loss = movin::autograd::ops::cross_entropy(logits_2d, y_tensor);
        loss->backward();
        opt.step();
    }

    const auto ckpt_path = tmp_root / "json_weights.bin";
    check(movin::storage::CheckpointManager::save_weights(ckpt_path.string(), model).ok(),
          "save trained JSON tiny weights");

    movin::inference::CpuInferenceEngine engine(cfg, tok);
    check(engine.load_weights(ckpt_path.string()).ok(), "load trained JSON tiny weights");

    movin::inference::SamplingParams json_params{};
    json_params.temperature = 0.0;
    json_params.max_new_tokens = 40;
    json_params.stream = true;
    json_params.enforce_json_grammar = true;

    std::string generated_json;
    movin::inference::GenerationStats stats{};
    check(engine.generate(
              "{\"ok\"",
              json_params,
              [&](std::string_view c) {
                  generated_json.append(c.data(), c.size());
                  return true;
              },
              &stats)
              .ok(),
          "JSON grammar-constrained generation succeeded");

    // Note: prompt ended before ":", model completes JSON value; wait — with external/root FSM,
    // constrained decoding starts a fresh root JSON value from prompt!
    check(!generated_json.empty(), "constrained JSON generation produced output");
    movin::inference::JsonGrammarFsm validator;
    check(validator.advance_bytes(generated_json),
          "every emitted byte is accepted by RFC-8259 JsonGrammarFsm");
    if (validator.is_complete()) {
        const auto parsed = movin::core::JsonValue::parse(generated_json);
        check(parsed.is_object() || parsed.is_array(),
              "completed grammar-constrained output parses strictly as RFC-8259 JSON");
    }

    // Explicit root JSON prompt test (empty text -> BOS triggers root '{')
    movin::inference::JsonGrammarFsm explicit_fsm;
    json_params.enforce_json_grammar = false;
    json_params.temperature = 0.0;
    std::string root_json;
    check(engine.generate(
              "",
              json_params,
              [&](std::string_view c) {
                  root_json.append(c.data(), c.size());
                  return true;
              },
              nullptr,
              &explicit_fsm)
              .ok(),
          "explicit JsonGrammarFsm decoding from BOS succeeded");
    check(explicit_fsm.is_complete(),
          "trained tiny model completed root JSON object under FSM mask");
    const auto root_parsed = movin::core::JsonValue::parse(root_json);
    check(root_parsed.is_object(),
          "root JSON generation parses cleanly via JsonValue::parse");
}

void test_prompt_lookup_speculative_equivalence() {
    auto cfg = make_tiny_inference_config();
    auto tok = build_test_tokenizer(cfg.model.vocab_size);
    cfg.model.vocab_size = tok->vocab_size();

    movin::inference::CpuInferenceEngine engine_nospec(cfg, tok);
    movin::inference::CpuInferenceEngine engine_spec(cfg, tok);
    engine_nospec.initialize_model(4242ULL);
    engine_spec.initialize_model(4242ULL);

    const std::string prompt =
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta ";
    movin::inference::SamplingParams p{};
    p.temperature = 0.0;
    p.max_new_tokens = 20;
    p.stream = true;
    p.prompt_lookup_max_draft = 4;

    p.enable_prompt_lookup_speculation = false;
    std::string out_nospec;
    movin::inference::GenerationStats stats_nospec{};
    check(engine_nospec.generate(
              prompt,
              p,
              [&](std::string_view c) {
                  out_nospec.append(c.data(), c.size());
                  return true;
              },
              &stats_nospec)
              .ok(),
          "baseline greedy generation without prompt-lookup succeeded");

    p.enable_prompt_lookup_speculation = true;
    std::string out_spec;
    movin::inference::GenerationStats stats_spec{};
    check(engine_spec.generate(
              prompt,
              p,
              [&](std::string_view c) {
                  out_spec.append(c.data(), c.size());
                  return true;
              },
              &stats_spec)
              .ok(),
          "greedy generation with prompt-lookup speculation succeeded");

    check(out_spec == out_nospec,
          "prompt-lookup speculative decoding matches non-speculative greedy output identically");
    check(stats_spec.generated_tokens == stats_nospec.generated_tokens,
          "speculative and baseline greedy emit identical token counts");
}

void test_chat_session_memory_and_compaction(const std::filesystem::path& tmp_root) {
    const auto ws = tmp_root / "workspace";
    std::filesystem::create_directories(ws / ".movin" / "rules");
    {
        std::ofstream ofs(ws / "MOVIN.md");
        ofs << "Rule: Use C++20 and verify tests.\n";
    }
    {
        std::ofstream ofs(ws / ".movin" / "rules" / "01.md");
        ofs << "Rule: Support Kiswahili.\n";
    }

    auto cfg = make_tiny_inference_config();
    auto tok = build_test_tokenizer(cfg.model.vocab_size);
    cfg.model.vocab_size = tok->vocab_size();
    cfg.agent.compaction_trigger_ratio = 0.35;

    movin::inference::CpuInferenceEngine engine(cfg, tok);
    engine.initialize_model(77ULL);

    movin::inference::ChatSession session(engine, ws.string());
    check(!session.project_memory().empty(), "ChatSession loaded MOVIN.md project memory");

    movin::inference::SamplingParams p{};
    p.temperature = 0.0;
    p.max_new_tokens = 6;
    p.stream = false;

    bool saw_compaction = false;
    for (int i = 0; i < 6; ++i) {
        std::string reply;
        movin::agent::CompactionReport crep{};
        const auto st = session.send_user_message(
            "Habari rafiki please inspect C++ code module " + std::to_string(i),
            p,
            nullptr,
            &reply,
            nullptr,
            &crep);
        check(st.ok(), "ChatSession multi-turn send_user_message succeeded");
        if (crep.compacted) saw_compaction = true;
    }
    check(saw_compaction, "ChatSession triggered ContextCompactor cleanly on long history");
    check(!session.compactor().turns().empty() && session.compactor().turns().front().pinned,
          "pinned MOVIN.md turn survived compaction at front of history");

    // Verify reset clears unpinned turns while keeping pinned MOVIN.md
    session.reset();
    check(session.compactor().turns().size() == 1 && session.compactor().turns().front().pinned,
          "ChatSession::reset preserves pinned project memory only");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_root = fs::temp_directory_path() / "movin_test_inference";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    test_sampler_deterministic();
    test_utf8_stream_buffer();
    test_checkpoint_load_streaming_and_prefix(tmp_root);
    test_json_grammar_constrained_decoding(tmp_root);
    test_prompt_lookup_speculative_equivalence();
    test_chat_session_memory_and_compaction(tmp_root);

    fs::remove_all(tmp_root, ec);

    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) FAILED in test_inference\n";
        return EXIT_FAILURE;
    }
    std::cout << "All Milestone 9 inference & CLI chat tests passed!\n";
    return EXIT_SUCCESS;
}
