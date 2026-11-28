#include "tests/test_framework.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using movin::tokenizer::ByteLevelBpeTokenizer;
using movin::tokenizer::TokenizerConfig;

namespace {

std::string join_chunks(const std::vector<std::string>& chunks) {
    std::string out;
    for (const auto& c : chunks) out.append(c);
    return out;
}

}  // namespace

MOVIN_TEST(pretokenize_code_digits_indentation_and_kiswahili) {
    TokenizerConfig cfg;
    cfg.split_digits = true;
    cfg.merge_indentation_runs = true;
    cfg.max_indentation_run = 8;

    const std::string sample =
        "    int x = 2026;\n"
        "        std::vector<int> v;\n"
        "Habari za asubuhi, rafiki! Msimbo -> safi == kweli.\n";

    const auto chunks = ByteLevelBpeTokenizer::pretokenize(sample, cfg);
    MOVIN_EXPECT_EQ(join_chunks(chunks), sample);

    // Check 4-space and 8-space indentation runs and split digits
    MOVIN_EXPECT_EQ(chunks[0], std::string("    "));
    bool saw_2 = false;
    bool saw_6 = false;
    bool saw_arrow = false;
    bool saw_scope = false;
    bool saw_eq = false;
    bool saw_asubuhi = false;
    for (const auto& c : chunks) {
        if (c == "2") saw_2 = true;
        if (c == "6") saw_6 = true;
        if (c == "->") saw_arrow = true;
        if (c == "::") saw_scope = true;
        if (c == "==") saw_eq = true;
        if (c == " asubuhi") saw_asubuhi = true;
    }
    MOVIN_EXPECT_TRUE(saw_2);
    MOVIN_EXPECT_TRUE(saw_6);
    MOVIN_EXPECT_TRUE(saw_arrow);
    MOVIN_EXPECT_TRUE(saw_scope);
    MOVIN_EXPECT_TRUE(saw_eq);
    MOVIN_EXPECT_TRUE(saw_asubuhi);
}

MOVIN_TEST(lossless_byte_fallback_roundtrip_without_merges) {
    ByteLevelBpeTokenizer tok;
    MOVIN_EXPECT_EQ(tok.vocab_size(), ByteLevelBpeTokenizer::kMinVocabSize);

    // Include ASCII, Kiswahili UTF-8, emojis, tabs, CRLF, NUL byte, and invalid UTF-8 bytes
    std::string raw = "Kazi njema!\r\n\tauto ptr = ctx->get();\x00\xFF\xFE\x80🚀";
    raw.insert(raw.begin() + 30, '\0');

    const auto ids = tok.encode(raw, false, false);
    const std::string decoded = tok.decode(ids, false);
    MOVIN_EXPECT_EQ(decoded, raw);
}

MOVIN_TEST(special_tokens_bos_eos_and_tool_delimiters) {
    ByteLevelBpeTokenizer tok;
    const auto& sp = tok.special_tokens();

    const std::string msg =
        "<|tool_call|>{\"tool\":\"read_file\",\"path\":\"core/types.hpp\"}<|/tool_call|>";
    const auto ids = tok.encode(msg, true, true);

    MOVIN_EXPECT_EQ(ids.front(), sp.bos_id);
    MOVIN_EXPECT_EQ(ids.back(), sp.eos_id);

    bool found_tc_start = false;
    bool found_tc_end = false;
    for (const std::uint32_t id : ids) {
        if (id == sp.tool_call_start_id) found_tc_start = true;
        if (id == sp.tool_call_end_id) found_tc_end = true;
    }
    MOVIN_EXPECT_TRUE(found_tc_start);
    MOVIN_EXPECT_TRUE(found_tc_end);

    MOVIN_EXPECT_EQ(tok.decode(ids, false), std::string("<|bos|>") + msg + "<|eos|>");
    MOVIN_EXPECT_EQ(tok.decode(ids, true),
                    std::string("{\"tool\":\"read_file\",\"path\":\"core/types.hpp\"}"));
}

MOVIN_TEST(train_from_corpus_determinism_and_compression) {
    const std::vector<std::string> corpus = {
        "int compute_sum(const std::vector<int>& values) {\n"
        "    int total = 0;\n"
        "    for (int value : values) {\n"
        "        total += value;\n"
        "    }\n"
        "    return total;\n"
        "}\n",
        "int compute_sum(const std::vector<int>& values) {\n"
        "    int total = 0;\n"
        "    for (int value : values) {\n"
        "        total += value;\n"
        "    }\n"
        "    return total;\n"
        "}\n",
        "Habari rafiki! Leo tunajenga mfumo wa akili bandia kwa lugha ya Kiswahili na Kiingereza.\n"
        "Programu nzuri inahitaji majaribio ya uhakika na msimbo safi.\n",
        "Habari rafiki! Leo tunajenga mfumo wa akili bandia kwa lugha ya Kiswahili na Kiingereza.\n"
        "Programu nzuri inahitaji majaribio ya uhakika na msimbo safi.\n",
        "<|tool_call|>{\"tool\":\"search_code\",\"query\":\"compute_sum\"}<|/tool_call|>"
    };

    TokenizerConfig cfg;
    cfg.target_vocab_size = 420;
    cfg.min_merge_frequency = 2;

    ByteLevelBpeTokenizer tok1;
    MOVIN_EXPECT_TRUE(tok1.train_from_corpus(corpus, cfg).ok());
    MOVIN_EXPECT_TRUE(tok1.vocab_size() > ByteLevelBpeTokenizer::kMinVocabSize);
    MOVIN_EXPECT_TRUE(tok1.vocab_size() <= cfg.target_vocab_size);

    ByteLevelBpeTokenizer tok2;
    MOVIN_EXPECT_TRUE(tok2.train_from_corpus(corpus, cfg).ok());
    MOVIN_EXPECT_EQ(tok1.vocab_size(), tok2.vocab_size());
    MOVIN_EXPECT_EQ(tok1.vocab_bytes().size(), tok2.vocab_bytes().size());
    for (std::size_t i = 0; i < tok1.vocab_bytes().size(); ++i) {
        MOVIN_EXPECT_EQ(tok1.vocab_bytes()[i], tok2.vocab_bytes()[i]);
    }

    // Verify lossless round-trip and >1 byte/token compression on code & Kiswahili
    const std::string probe =
        "    for (int value : values) { total += value; }\n"
        "Habari rafiki! Msimbo safi kwa lugha ya Kiswahili.";
    const auto m = tok1.compute_metrics(probe);
    MOVIN_EXPECT_TRUE(m.bytes_per_token > 1.8);
    MOVIN_EXPECT_EQ(tok1.decode(tok1.encode(probe, false, false), false), probe);
}

MOVIN_TEST(train_from_files_save_and_load_roundtrip) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "movin_test_tokenizer";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path corpus_file = tmp / "corpus.txt";
    {
        std::ofstream ofs(corpus_file, std::ios::binary);
        for (int i = 0; i < 6; ++i) {
            ofs << "fn solve(n: usize) -> usize { return n * 2; }\n"
                << "Kwa kawaida tunaandika msimbo wa C++ kwa umakini mkubwa.\n";
        }
    }

    TokenizerConfig cfg;
    cfg.target_vocab_size = 380;
    cfg.min_merge_frequency = 2;

    ByteLevelBpeTokenizer trained;
    MOVIN_EXPECT_TRUE(trained.train_from_files({corpus_file.string()}, cfg).ok());

    const fs::path save_dir = tmp / "saved_tok";
    MOVIN_EXPECT_TRUE(trained.save(save_dir.string()).ok());
    MOVIN_EXPECT_TRUE(fs::exists(save_dir / "tokenizer_config.json"));
    MOVIN_EXPECT_TRUE(fs::exists(save_dir / "merges.txt"));
    MOVIN_EXPECT_TRUE(fs::exists(save_dir / "vocab_preview.json"));

    ByteLevelBpeTokenizer reloaded;
    MOVIN_EXPECT_TRUE(reloaded.load(save_dir.string()).ok());
    MOVIN_EXPECT_EQ(reloaded.vocab_size(), trained.vocab_size());

    const std::string test_str =
        "<|bos|>fn solve(n: usize) -> usize { return n * 2; }\n"
        "Kwa kawaida tunaandika msimbo.<|eos|>";
    const auto ids_a = trained.encode(test_str, false, false);
    const auto ids_b = reloaded.encode(test_str, false, false);
    MOVIN_EXPECT_EQ(ids_a.size(), ids_b.size());
    for (std::size_t i = 0; i < ids_a.size(); ++i) {
        MOVIN_EXPECT_EQ(ids_a[i], ids_b[i]);
    }
    MOVIN_EXPECT_EQ(reloaded.decode(ids_b, false), test_str);

    // Invalid config validation
    TokenizerConfig bad_cfg;
    bad_cfg.target_vocab_size = 100;
    ByteLevelBpeTokenizer invalid_tok;
    MOVIN_EXPECT_TRUE(!invalid_tok.train_from_corpus({"abc"}, bad_cfg).ok());

    fs::remove_all(tmp);
}

int main() {
    return movin::test::run_all_tests();
}
