#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace movin::core {

/// Numeric storage and compute data types planned for MOVIN AI.
enum class DType : std::uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    INT8 = 3,
    INT4 = 4,
    INT32 = 5,
    UINT32 = 6
};

/// Execution target abstraction. MOVIN AI is CPU-native by design.
enum class DeviceType : std::uint8_t {
    CPU = 0
};

/// Quantization schemes supported in the roadmap (Milestone 12).
enum class QuantizationType : std::uint8_t {
    None = 0,
    Int8Symmetric = 1,
    Int4GroupWise = 2
};

/// Structured status codes for non-throwing error propagation where appropriate.
enum class ErrorCode : std::uint16_t {
    Ok = 0,
    InvalidArgument = 1,
    ConfigParseError = 2,
    ConfigValidationError = 3,
    FileNotFound = 4,
    IoError = 5,
    OutOfMemory = 6,
    NotImplementedInCurrentMilestone = 7,
    InternalError = 8
};

struct Status {
    ErrorCode code{ErrorCode::Ok};
    std::string message{};

    [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }

    static Status success() { return Status{ErrorCode::Ok, {}}; }

    static Status error(ErrorCode err, std::string msg) {
        return Status{err, std::move(msg)};
    }
};

/// Exception base class for MOVIN AI subsystems.
class MovinException : public std::runtime_error {
public:
    MovinException(ErrorCode code, const std::string& msg)
        : std::runtime_error(msg), code_(code) {}

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

/// Project semantic version.
struct Version {
    static constexpr std::uint32_t kMajor = 0;
    static constexpr std::uint32_t kMinor = 9;
    static constexpr std::uint32_t kPatch = 0;
    static constexpr std::string_view kMilestone =
        "Milestone 9 - Interactive CLI Chat & Constrained Decoding";
};

[[nodiscard]] constexpr std::string_view dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::FP32: return "fp32";
        case DType::FP16: return "fp16";
        case DType::BF16: return "bf16";
        case DType::INT8: return "int8";
        case DType::INT4: return "int4";
        case DType::INT32: return "int32";
        case DType::UINT32: return "uint32";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::size_t dtype_bit_width(DType dtype) noexcept {
    switch (dtype) {
        case DType::FP32:
        case DType::INT32:
        case DType::UINT32:
            return 32;
        case DType::FP16:
        case DType::BF16:
            return 16;
        case DType::INT8:
            return 8;
        case DType::INT4:
            return 4;
    }
    return 0;
}

}  // namespace movin::core
