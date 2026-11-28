#include "core/json.hpp"
#include "core/types.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace movin::core {

namespace {

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : src_(input) {}

    JsonValue parse_root() {
        skip_ws();
        JsonValue val = parse_value();
        skip_ws();
        if (pos_ != src_.size()) {
            throw MovinException(ErrorCode::ConfigParseError,
                                 error_at("Unexpected trailing characters after JSON root"));
        }
        return val;
    }

private:
    std::string_view src_;
    std::size_t pos_{0};
    std::size_t line_{1};
    std::size_t col_{1};

    [[nodiscard]] char peek() const noexcept {
        return pos_ < src_.size() ? src_[pos_] : '\0';
    }

    char advance() noexcept {
        const char ch = src_[pos_++];
        if (ch == '\n') {
            ++line_;
            col_ = 1;
        } else {
            ++col_;
        }
        return ch;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char ch = src_[pos_];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                advance();
            } else {
                break;
            }
        }
    }

    [[nodiscard]] std::string error_at(std::string_view msg) const {
        std::ostringstream oss;
        oss << "JSON parse error at line " << line_ << ", column " << col_ << ": " << msg;
        return oss.str();
    }

    JsonValue parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Unexpected end of input"));
        }
        const char ch = peek();
        if (ch == '{') return parse_object();
        if (ch == '[') return parse_array();
        if (ch == '"') return JsonValue(parse_string());
        if (ch == 't') return parse_literal("true", true);
        if (ch == 'f') return parse_literal("false", false);
        if (ch == 'n') return parse_null();
        if (ch == '-' || (ch >= '0' && ch <= '9')) return parse_number();
        throw MovinException(ErrorCode::ConfigParseError,
                             error_at(std::string("Unexpected character '") + ch + "'"));
    }

    JsonValue parse_null() {
        constexpr std::string_view kNull = "null";
        if (src_.substr(pos_, kNull.size()) != kNull) {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Invalid literal"));
        }
        for (std::size_t i = 0; i < kNull.size(); ++i) advance();
        return JsonValue(nullptr);
    }

    JsonValue parse_literal(std::string_view lit, bool val) {
        if (src_.substr(pos_, lit.size()) != lit) {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Invalid boolean literal"));
        }
        for (std::size_t i = 0; i < lit.size(); ++i) advance();
        return JsonValue(val);
    }

    std::string parse_string() {
        if (advance() != '"') {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Expected '\"'"));
        }
        std::string out;
        while (pos_ < src_.size()) {
            const char ch = advance();
            if (ch == '"') {
                return out;
            }
            if (static_cast<unsigned char>(ch) < 0x20) {
                throw MovinException(ErrorCode::ConfigParseError,
                                     error_at("Unescaped control character in string"));
            }
            if (ch == '\\') {
                if (pos_ >= src_.size()) {
                    throw MovinException(ErrorCode::ConfigParseError,
                                         error_at("Unterminated escape sequence"));
                }
                const char esc = advance();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) {
                            throw MovinException(ErrorCode::ConfigParseError,
                                                 error_at("Incomplete \\uXXXX escape"));
                        }
                        std::uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char hx = advance();
                            cp <<= 4;
                            if (hx >= '0' && hx <= '9') cp |= static_cast<std::uint32_t>(hx - '0');
                            else if (hx >= 'a' && hx <= 'f') cp |= static_cast<std::uint32_t>(hx - 'a' + 10);
                            else if (hx >= 'A' && hx <= 'F') cp |= static_cast<std::uint32_t>(hx - 'A' + 10);
                            else {
                                throw MovinException(ErrorCode::ConfigParseError,
                                                     error_at("Invalid hex digit in \\uXXXX"));
                            }
                        }
                        if (cp <= 0x7F) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp <= 0x7FF) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        throw MovinException(ErrorCode::ConfigParseError,
                                             error_at("Unsupported escape sequence"));
                }
            } else {
                out.push_back(ch);
            }
        }
        throw MovinException(ErrorCode::ConfigParseError, error_at("Unterminated string"));
    }

    JsonValue parse_number() {
        const std::size_t start = pos_;
        if (peek() == '-') advance();
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(peek()))) {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Invalid number"));
        }
        if (peek() == '0') {
            advance();
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
                advance();
            }
        }
        if (peek() == '.') {
            advance();
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(peek()))) {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Invalid fraction in number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
                advance();
            }
        }
        if (peek() == 'e' || peek() == 'E') {
            advance();
            if (peek() == '+' || peek() == '-') advance();
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(peek()))) {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Invalid exponent in number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(peek()))) {
                advance();
            }
        }
        const std::string token(src_.substr(start, pos_ - start));
        char* end_ptr = nullptr;
        const double val = std::strtod(token.c_str(), &end_ptr);
        if (end_ptr != token.c_str() + token.size() || !std::isfinite(val)) {
            throw MovinException(ErrorCode::ConfigParseError, error_at("Numeric overflow or malformed number"));
        }
        return JsonValue(val);
    }

    JsonValue parse_array() {
        advance();  // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            advance();
            return JsonValue(std::move(arr));
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            if (peek() == ']') {
                advance();
                return JsonValue(std::move(arr));
            }
            if (peek() != ',') {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Expected ',' or ']' in array"));
            }
            advance();
        }
    }

    JsonValue parse_object() {
        advance();  // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            advance();
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            if (peek() != '"') {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Expected string key in object"));
            }
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Expected ':' after key"));
            }
            advance();
            JsonValue value = parse_value();
            obj.insert_or_assign(std::move(key), std::move(value));
            skip_ws();
            if (peek() == '}') {
                advance();
                return JsonValue(std::move(obj));
            }
            if (peek() != ',') {
                throw MovinException(ErrorCode::ConfigParseError, error_at("Expected ',' or '}' in object"));
            }
            advance();
        }
    }
};

}  // namespace

bool JsonValue::as_bool(std::string_view key_ctx) const {
    if (!is_bool()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected boolean for '" + std::string(key_ctx) + "'");
    }
    return std::get<bool>(data_);
}

double JsonValue::as_double(std::string_view key_ctx) const {
    if (!is_number()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected number for '" + std::string(key_ctx) + "'");
    }
    return std::get<double>(data_);
}

std::int64_t JsonValue::as_int64(std::string_view key_ctx) const {
    const double d = as_double(key_ctx);
    if (std::floor(d) != d || d < static_cast<double>(INT64_MIN) || d > 9007199254740992.0) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected exact integer for '" + std::string(key_ctx) + "'");
    }
    return static_cast<std::int64_t>(d);
}

std::uint64_t JsonValue::as_uint64(std::string_view key_ctx) const {
    const std::int64_t v = as_int64(key_ctx);
    if (v < 0) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected non-negative integer for '" + std::string(key_ctx) + "'");
    }
    return static_cast<std::uint64_t>(v);
}

const std::string& JsonValue::as_string(std::string_view key_ctx) const {
    if (!is_string()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected string for '" + std::string(key_ctx) + "'");
    }
    return std::get<std::string>(data_);
}

const JsonValue::Array& JsonValue::as_array(std::string_view key_ctx) const {
    if (!is_array()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected array for '" + std::string(key_ctx) + "'");
    }
    return std::get<Array>(data_);
}

const JsonValue::Object& JsonValue::as_object(std::string_view key_ctx) const {
    if (!is_object()) {
        throw MovinException(ErrorCode::ConfigValidationError,
                             "Expected object for '" + std::string(key_ctx) + "'");
    }
    return std::get<Object>(data_);
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (!is_object()) return nullptr;
    const auto& obj = std::get<Object>(data_);
    const auto it = obj.find(key);
    return it != obj.end() ? &it->second : nullptr;
}

JsonValue JsonValue::parse(std::string_view input) {
    JsonParser parser(input);
    return parser.parse_root();
}

JsonValue JsonValue::parse_file(const std::string& file_path) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw MovinException(ErrorCode::FileNotFound,
                             "Unable to open JSON file: " + file_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse(oss.str());
}

}  // namespace movin::core
