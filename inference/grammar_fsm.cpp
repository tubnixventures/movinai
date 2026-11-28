#include "inference/grammar_fsm.hpp"

#include <limits>

namespace movin::inference {

namespace {

constexpr bool is_ws(std::uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

constexpr bool is_digit(std::uint8_t b) noexcept {
    return b >= '0' && b <= '9';
}

constexpr bool is_hex(std::uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

}  // namespace

JsonGrammarFsm::JsonGrammarFsm() {
    reset();
}

void JsonGrammarFsm::reset() {
    state_ = State::ExpectRoot;
    stack_.clear();
    literal_target_ = {};
    literal_pos_ = 0;
    unicode_hex_remaining_ = 0;
    unicode_in_key_ = false;
}

bool JsonGrammarFsm::is_complete() const noexcept {
    return state_ == State::Done;
}

bool JsonGrammarFsm::is_error() const noexcept {
    return state_ == State::Error;
}

bool JsonGrammarFsm::can_accept_byte(std::uint8_t byte) const {
    JsonGrammarFsm copy = *this;
    return copy.advance_byte(byte);
}

bool JsonGrammarFsm::can_accept_bytes(std::string_view token_bytes) const {
    if (token_bytes.empty()) return false;
    JsonGrammarFsm copy = *this;
    return copy.advance_bytes(token_bytes);
}

bool JsonGrammarFsm::advance_byte(std::uint8_t byte) {
    if (!step(byte)) {
        state_ = State::Error;
        return false;
    }
    return true;
}

bool JsonGrammarFsm::advance_bytes(std::string_view token_bytes) {
    if (token_bytes.empty()) {
        state_ = State::Error;
        return false;
    }
    for (const char ch : token_bytes) {
        if (!advance_byte(static_cast<std::uint8_t>(ch))) {
            return false;
        }
    }
    return true;
}

void JsonGrammarFsm::compute_allowed_token_mask(const std::vector<std::string>& vocab_bytes,
                                                std::vector<std::uint8_t>& out_allowed,
                                                std::uint32_t eos_token_id) const {
    out_allowed.assign(vocab_bytes.size(), 0);
    for (std::size_t i = 0; i < vocab_bytes.size(); ++i) {
        if (i == eos_token_id) {
            out_allowed[i] = is_complete() ? 1 : 0;
            continue;
        }
        if (can_accept_bytes(vocab_bytes[i])) {
            out_allowed[i] = 1;
        }
    }
}

void JsonGrammarFsm::apply_logit_mask(std::span<float> logits,
                                      const std::vector<std::uint8_t>& allowed_mask) {
    const std::size_t n = logits.size() < allowed_mask.size() ? logits.size() : allowed_mask.size();
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (allowed_mask[i] == 0) {
            logits[i] = kNegInf;
        }
    }
}

bool JsonGrammarFsm::finish_value_transition() {
    if (stack_.empty()) {
        state_ = State::Done;
    } else {
        state_ = State::AfterValue;
    }
    return true;
}

bool JsonGrammarFsm::step(std::uint8_t byte) {
    switch (state_) {
        case State::Error:
            return false;

        case State::Done:
            return is_ws(byte);

        case State::ExpectRoot:
            if (is_ws(byte)) return true;
            if (byte == '{') {
                stack_.push_back(ContainerKind::Object);
                state_ = State::ObjectExpectKeyOrClose;
                return true;
            }
            if (byte == '[') {
                stack_.push_back(ContainerKind::Array);
                state_ = State::ArrayExpectValueOrClose;
                return true;
            }
            return false;

        case State::ObjectExpectKeyOrClose:
            if (is_ws(byte)) return true;
            if (byte == '"') {
                state_ = State::ObjectInKeyString;
                return true;
            }
            if (byte == '}') {
                if (stack_.empty() || stack_.back() != ContainerKind::Object) return false;
                stack_.pop_back();
                return finish_value_transition();
            }
            return false;

        case State::ObjectInKeyString:
            if (byte == '"') {
                state_ = State::ObjectExpectColon;
                return true;
            }
            if (byte == '\\') {
                state_ = State::ObjectInKeyEscape;
                return true;
            }
            return byte >= 0x20;

        case State::ObjectInKeyEscape:
            if (byte == '"' || byte == '\\' || byte == '/' || byte == 'b' ||
                byte == 'f' || byte == 'n' || byte == 'r' || byte == 't') {
                state_ = State::ObjectInKeyString;
                return true;
            }
            if (byte == 'u') {
                unicode_hex_remaining_ = 4;
                unicode_in_key_ = true;
                state_ = State::InUnicodeHex;
                return true;
            }
            return false;

        case State::ObjectExpectColon:
            if (is_ws(byte)) return true;
            if (byte == ':') {
                state_ = State::ExpectValue;
                return true;
            }
            return false;

        case State::ArrayExpectValueOrClose:
            if (is_ws(byte)) return true;
            if (byte == ']') {
                if (stack_.empty() || stack_.back() != ContainerKind::Array) return false;
                stack_.pop_back();
                return finish_value_transition();
            }
            state_ = State::ExpectValue;
            return step(byte);

        case State::ExpectValue:
            if (is_ws(byte)) return true;
            if (byte == '{') {
                stack_.push_back(ContainerKind::Object);
                state_ = State::ObjectExpectKeyOrClose;
                return true;
            }
            if (byte == '[') {
                stack_.push_back(ContainerKind::Array);
                state_ = State::ArrayExpectValueOrClose;
                return true;
            }
            if (byte == '"') {
                state_ = State::InString;
                return true;
            }
            if (byte == '-') {
                state_ = State::InNumberSign;
                return true;
            }
            if (byte == '0') {
                state_ = State::InNumberZero;
                return true;
            }
            if (byte >= '1' && byte <= '9') {
                state_ = State::InNumberInt;
                return true;
            }
            if (byte == 't') {
                literal_target_ = "true";
                literal_pos_ = 1;
                state_ = State::InLiteral;
                return true;
            }
            if (byte == 'f') {
                literal_target_ = "false";
                literal_pos_ = 1;
                state_ = State::InLiteral;
                return true;
            }
            if (byte == 'n') {
                literal_target_ = "null";
                literal_pos_ = 1;
                state_ = State::InLiteral;
                return true;
            }
            return false;

        case State::InString:
            if (byte == '"') {
                return finish_value_transition();
            }
            if (byte == '\\') {
                state_ = State::InStringEscape;
                return true;
            }
            return byte >= 0x20;

        case State::InStringEscape:
            if (byte == '"' || byte == '\\' || byte == '/' || byte == 'b' ||
                byte == 'f' || byte == 'n' || byte == 'r' || byte == 't') {
                state_ = State::InString;
                return true;
            }
            if (byte == 'u') {
                unicode_hex_remaining_ = 4;
                unicode_in_key_ = false;
                state_ = State::InUnicodeHex;
                return true;
            }
            return false;

        case State::InUnicodeHex:
            if (!is_hex(byte)) return false;
            if (--unicode_hex_remaining_ == 0) {
                state_ = unicode_in_key_ ? State::ObjectInKeyString : State::InString;
            }
            return true;

        case State::InNumberSign:
            if (byte == '0') {
                state_ = State::InNumberZero;
                return true;
            }
            if (byte >= '1' && byte <= '9') {
                state_ = State::InNumberInt;
                return true;
            }
            return false;

        case State::InNumberZero:
            if (byte == '.') {
                state_ = State::InNumberDot;
                return true;
            }
            if (byte == 'e' || byte == 'E') {
                state_ = State::InNumberExpSign;
                return true;
            }
            if (!finish_value_transition()) return false;
            return step(byte);

        case State::InNumberInt:
            if (is_digit(byte)) return true;
            if (byte == '.') {
                state_ = State::InNumberDot;
                return true;
            }
            if (byte == 'e' || byte == 'E') {
                state_ = State::InNumberExpSign;
                return true;
            }
            if (!finish_value_transition()) return false;
            return step(byte);

        case State::InNumberDot:
            if (!is_digit(byte)) return false;
            state_ = State::InNumberFrac;
            return true;

        case State::InNumberFrac:
            if (is_digit(byte)) return true;
            if (byte == 'e' || byte == 'E') {
                state_ = State::InNumberExpSign;
                return true;
            }
            if (!finish_value_transition()) return false;
            return step(byte);

        case State::InNumberExpSign:
            if (byte == '+' || byte == '-') {
                state_ = State::InNumberExpDigits;
                return true;
            }
            if (is_digit(byte)) {
                state_ = State::InNumberExpDigits;
                return true;
            }
            return false;

        case State::InNumberExpDigits:
            if (is_digit(byte)) return true;
            if (!finish_value_transition()) return false;
            return step(byte);

        case State::InLiteral:
            if (literal_pos_ < literal_target_.size() &&
                byte == static_cast<std::uint8_t>(literal_target_[literal_pos_])) {
                ++literal_pos_;
                if (literal_pos_ == literal_target_.size()) {
                    return finish_value_transition();
                }
                return true;
            }
            return false;

        case State::AfterValue:
            if (is_ws(byte)) return true;
            if (stack_.empty()) {
                state_ = State::Done;
                return is_ws(byte);
            }
            if (stack_.back() == ContainerKind::Object) {
                if (byte == ',') {
                    state_ = State::ObjectExpectKeyOrClose;
                    return true;
                }
                if (byte == '}') {
                    stack_.pop_back();
                    return finish_value_transition();
                }
                return false;
            }
            if (byte == ',') {
                state_ = State::ExpectValue;
                return true;
            }
            if (byte == ']') {
                stack_.pop_back();
                return finish_value_transition();
            }
            return false;
    }
    return false;
}

}  // namespace movin::inference
