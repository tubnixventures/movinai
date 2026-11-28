#include "core/logger.hpp"
#include "core/platform.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace movin::core {

Logger& Logger::instance() {
    static Logger logger;
    return logger;
}

Logger::~Logger() {
    flush();
}

void Logger::configure(const LoggerConfig& cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_stream_) {
        file_stream_->flush();
        file_stream_.reset();
    }
    config_ = cfg;
    if (!config_.file_path.empty()) {
        const std::filesystem::path p(config_.file_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        auto stream = std::make_unique<std::ofstream>(config_.file_path, std::ios::app);
        if (!stream->is_open()) {
            throw MovinException(ErrorCode::IoError,
                                 "Unable to open log file: " + config_.file_path);
        }
        file_stream_ = std::move(stream);
    }
}

void Logger::set_level(LogLevel level) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.min_level = level;
}

LogLevel Logger::level() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.min_level;
}

void Logger::log(LogLevel level,
                 std::string_view component,
                 std::string_view message,
                 const std::vector<LogField>& fields) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (static_cast<std::uint8_t>(level) < static_cast<std::uint8_t>(config_.min_level)) {
        return;
    }

    const std::string ts = Platform::utc_timestamp_iso8601();
    const std::string_view lvl = level_to_string(level);

    std::ostringstream line;
    if (config_.json_format) {
        line << "{\"ts\":\"" << ts
             << "\",\"level\":\"" << lvl
             << "\",\"component\":\"" << escape_json(component)
             << "\",\"message\":\"" << escape_json(message) << "\"";
        if (!fields.empty()) {
            line << ",\"fields\":{";
            for (std::size_t i = 0; i < fields.size(); ++i) {
                if (i > 0) line << ',';
                line << "\"" << escape_json(fields[i].key) << "\":\""
                     << escape_json(fields[i].value) << "\"";
            }
            line << '}';
        }
        line << '}';
    } else {
        line << '[' << ts << "] [" << lvl << "] [" << component << "] " << message;
        if (!fields.empty()) {
            line << " {";
            for (std::size_t i = 0; i < fields.size(); ++i) {
                if (i > 0) line << ", ";
                line << fields[i].key << '=' << fields[i].value;
            }
            line << '}';
        }
    }

    const std::string formatted = line.str();
    if (config_.console_enabled) {
        std::ostream& out =
            (static_cast<std::uint8_t>(level) >= static_cast<std::uint8_t>(LogLevel::Warn))
                ? std::cerr
                : std::cout;
        out << formatted << '\n';
    }
    if (file_stream_ && file_stream_->is_open()) {
        (*file_stream_) << formatted << '\n';
    }
}

void Logger::trace(std::string_view component, std::string_view message,
                   const std::vector<LogField>& fields) {
    log(LogLevel::Trace, component, message, fields);
}

void Logger::debug(std::string_view component, std::string_view message,
                   const std::vector<LogField>& fields) {
    log(LogLevel::Debug, component, message, fields);
}

void Logger::info(std::string_view component, std::string_view message,
                  const std::vector<LogField>& fields) {
    log(LogLevel::Info, component, message, fields);
}

void Logger::warn(std::string_view component, std::string_view message,
                  const std::vector<LogField>& fields) {
    log(LogLevel::Warn, component, message, fields);
}

void Logger::error(std::string_view component, std::string_view message,
                   const std::vector<LogField>& fields) {
    log(LogLevel::Error, component, message, fields);
}

void Logger::fatal(std::string_view component, std::string_view message,
                   const std::vector<LogField>& fields) {
    log(LogLevel::Fatal, component, message, fields);
}

void Logger::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::cout.flush();
    std::cerr.flush();
    if (file_stream_ && file_stream_->is_open()) {
        file_stream_->flush();
    }
}

std::string_view Logger::level_to_string(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info: return "INFO";
        case LogLevel::Warn: return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Fatal: return "FATAL";
    }
    return "INFO";
}

LogLevel Logger::parse_level(std::string_view str) {
    std::string lower(str);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "trace") return LogLevel::Trace;
    if (lower == "debug") return LogLevel::Debug;
    if (lower == "info") return LogLevel::Info;
    if (lower == "warn" || lower == "warning") return LogLevel::Warn;
    if (lower == "error") return LogLevel::Error;
    if (lower == "fatal") return LogLevel::Fatal;
    throw MovinException(ErrorCode::ConfigValidationError,
                         "Unknown log level: '" + std::string(str) + "'");
}

std::string Logger::escape_json(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    out += ' ';
                } else {
                    out += ch;
                }
                break;
        }
    }
    return out;
}

}  // namespace movin::core
