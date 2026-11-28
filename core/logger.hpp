#pragma once

#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace movin::core {

enum class LogLevel : std::uint8_t {
    Trace = 0,
    Debug = 1,
    Info = 2,
    Warn = 3,
    Error = 4,
    Fatal = 5
};

struct LogField {
    std::string key;
    std::string value;
};

struct LoggerConfig {
    LogLevel min_level{LogLevel::Info};
    std::string file_path{};
    bool json_format{false};
    bool console_enabled{true};
};

/// Thread-safe structured logger supporting console and optional file output.
class Logger {
public:
    static Logger& instance();

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    void configure(const LoggerConfig& cfg);
    void set_level(LogLevel level) noexcept;
    [[nodiscard]] LogLevel level() const noexcept;

    void log(LogLevel level,
             std::string_view component,
             std::string_view message,
             const std::vector<LogField>& fields = {});

    void trace(std::string_view component, std::string_view message,
               const std::vector<LogField>& fields = {});
    void debug(std::string_view component, std::string_view message,
               const std::vector<LogField>& fields = {});
    void info(std::string_view component, std::string_view message,
              const std::vector<LogField>& fields = {});
    void warn(std::string_view component, std::string_view message,
              const std::vector<LogField>& fields = {});
    void error(std::string_view component, std::string_view message,
               const std::vector<LogField>& fields = {});
    void fatal(std::string_view component, std::string_view message,
               const std::vector<LogField>& fields = {});

    void flush();

    [[nodiscard]] static std::string_view level_to_string(LogLevel level) noexcept;
    [[nodiscard]] static LogLevel parse_level(std::string_view str);

private:
    Logger() = default;
    ~Logger();

    [[nodiscard]] static std::string escape_json(std::string_view s);

    mutable std::mutex mutex_;
    LoggerConfig config_{};
    std::unique_ptr<std::ofstream> file_stream_;
};

}  // namespace movin::core
