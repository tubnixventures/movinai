#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace movin::inference {

/// Deterministic RFC-8259 JSON pushdown FSM for grammar-constrained token decoding.
/// Guarantees syntactically valid JSON tool calls by masking invalid next-token logits.
class JsonGrammarFsm {
public:
    JsonGrammarFsm();

    void reset();

    [[nodiscard]] bool is_complete() const noexcept;
    [[nodiscard]] bool is_error() const noexcept;

    /// Tests if a single byte is accepted from the current state without mutating state.
    [[nodiscard]] bool can_accept_byte(std::uint8_t byte) const;

    /// Tests if an entire multi-byte token string is accepted transactionally.
    [[nodiscard]] bool can_accept_bytes(std::string_view token_bytes) const;

    /// Advances state by one byte; returns false and enters Error state if rejected.
    bool advance_byte(std::uint8_t byte);

    /// Advances state across all bytes of a sampled token; returns false if invalid.
    bool advance_bytes(std::string_view token_bytes);

    /// Builds a 0/1 mask over vocabulary token strings (empty strings are disallowed).
    void compute_allowed_token_mask(const std::vector<std::string>& vocab_bytes,
                                    std::vector<std::uint8_t>& out_allowed,
                                    std::uint32_t eos_token_id = UINT32_MAX) const;

    /// Sets disallowed token logits to -infinity in-place before softmax/sampling.
    static void apply_logit_mask(std::span<float> logits,
                                 const std::vector<std::uint8_t>& allowed_mask);

private:
    enum class ContainerKind : std::uint8_t {
        Object = 0,
        Array = 1
    };

    enum class State : std::uint8_t {
        ExpectRoot = 0,
        ObjectExpectKeyOrClose = 1,
        ObjectInKeyString = 2,
        ObjectInKeyEscape = 3,
        ObjectExpectColon = 4,
        ExpectValue = 5,
        ArrayExpectValueOrClose = 6,
        InString = 7,
        InStringEscape = 8,
        InUnicodeHex = 9,
        InNumberSign = 10,
        InNumberZero = 11,
        InNumberInt = 12,
        InNumberDot = 13,
        InNumberFrac = 14,
        InNumberExpSign = 15,
        InNumberExpDigits = 16,
        InLiteral = 17,
        AfterValue = 18,
        Done = 19,
        Error = 20
    };

    State state_{State::ExpectRoot};
    std::vector<ContainerKind> stack_;
    std::string_view literal_target_{};
    std::size_t literal_pos_{0};
    std::uint8_t unicode_hex_remaining_{0};
    bool unicode_in_key_{false};

    [[nodiscard]] bool step(std::uint8_t byte);
    [[nodiscard]] bool finish_value_transition();
};

}  // namespace movin::inference
