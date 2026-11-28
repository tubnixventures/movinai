#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace movin::core {

/// Minimal strict RFC-8259 JSON value representation implemented in pure C++20.
class JsonValue {
public:
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Array = std::vector<JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    JsonValue() : data_(nullptr) {}
    explicit JsonValue(std::nullptr_t) : data_(nullptr) {}
    explicit JsonValue(bool b) : data_(b) {}
    explicit JsonValue(double d) : data_(d) {}
    explicit JsonValue(std::string s) : data_(std::move(s)) {}
    explicit JsonValue(Array a) : data_(std::move(a)) {}
    explicit JsonValue(Object o) : data_(std::move(o)) {}

    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data_); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data_); }
    [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(data_); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    [[nodiscard]] bool as_bool(std::string_view key_ctx = "") const;
    [[nodiscard]] double as_double(std::string_view key_ctx = "") const;
    [[nodiscard]] std::int64_t as_int64(std::string_view key_ctx = "") const;
    [[nodiscard]] std::uint64_t as_uint64(std::string_view key_ctx = "") const;
    [[nodiscard]] const std::string& as_string(std::string_view key_ctx = "") const;
    [[nodiscard]] const Array& as_array(std::string_view key_ctx = "") const;
    [[nodiscard]] const Object& as_object(std::string_view key_ctx = "") const;

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept;

    [[nodiscard]] static JsonValue parse(std::string_view input);
    [[nodiscard]] static JsonValue parse_file(const std::string& file_path);

private:
    Storage data_;
};

}  // namespace movin::core
