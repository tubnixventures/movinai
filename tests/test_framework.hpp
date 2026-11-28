#pragma once

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace movin::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(std::string name, std::function<void()> fn) {
        registry().push_back(TestCase{std::move(name), std::move(fn)});
    }
};

inline void fail(const char* expr, const char* file, int line, const std::string& detail = {}) {
    std::ostringstream oss;
    oss << file << ':' << line << ": assertion failed: " << expr;
    if (!detail.empty()) {
        oss << " (" << detail << ')';
    }
    throw std::runtime_error(oss.str());
}

inline int run_all_tests() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        try {
            tc.fn();
            std::cout << "[PASS] " << tc.name << '\n';
            ++passed;
        } catch (const std::exception& ex) {
            std::cerr << "[FAIL] " << tc.name << " -> " << ex.what() << '\n';
            ++failed;
        } catch (...) {
            std::cerr << "[FAIL] " << tc.name << " -> unknown exception\n";
            ++failed;
        }
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed\n";
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

template <typename T>
inline void format_value(std::ostringstream& oss, const T& val) {
    if constexpr (std::is_enum_v<T>) {
        oss << static_cast<std::int64_t>(val);
    } else {
        oss << val;
    }
}

}  // namespace movin::test

#define MOVIN_TEST(name)                                                           \
    static void test_fn_##name();                                                  \
    static ::movin::test::Registrar registrar_##name(#name, test_fn_##name);       \
    static void test_fn_##name()

#define MOVIN_EXPECT_TRUE(cond)                                                    \
    do {                                                                           \
        if (!(cond)) {                                                             \
            ::movin::test::fail(#cond, __FILE__, __LINE__);                        \
        }                                                                          \
    } while (false)

#define MOVIN_EXPECT_EQ(a, b)                                                      \
    do {                                                                           \
        const auto& val_a = (a);                                                   \
        const auto& val_b = (b);                                                   \
        if (!(val_a == val_b)) {                                                   \
            std::ostringstream oss_;                                               \
            ::movin::test::format_value(oss_, val_a);                              \
            oss_ << " != ";                                                        \
            ::movin::test::format_value(oss_, val_b);                              \
            ::movin::test::fail(#a " == " #b, __FILE__, __LINE__, oss_.str());     \
        }                                                                          \
    } while (false)

#define MOVIN_EXPECT_THROW(stmt, exc_type)                                         \
    do {                                                                           \
        bool caught_ = false;                                                      \
        try {                                                                      \
            stmt;                                                                  \
        } catch (const exc_type&) {                                                \
            caught_ = true;                                                        \
        }                                                                          \
        if (!caught_) {                                                            \
            ::movin::test::fail("Expected " #exc_type, __FILE__, __LINE__);        \
        }                                                                          \
    } while (false)
