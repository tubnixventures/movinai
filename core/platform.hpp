#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace movin::core {

enum class OSKind : std::uint8_t {
    Linux = 0,
    MacOS = 1,
    Windows = 2,
    Unknown = 3
};

enum class ArchKind : std::uint8_t {
    X86_64 = 0,
    ARM64 = 1,
    Unknown = 2
};

struct SystemInfo {
    OSKind os{OSKind::Unknown};
    ArchKind arch{ArchKind::Unknown};
    std::string os_name;
    std::string arch_name;
    std::uint32_t logical_cores{1};
    std::uint64_t total_ram_bytes{0};
    std::uint64_t available_ram_bytes{0};
    std::uint64_t process_rss_bytes{0};
    bool has_avx2{false};
    bool has_neon{false};
};

/// Portable operating-system and hardware introspection layer.
class Platform {
public:
    [[nodiscard]] static OSKind detect_os() noexcept;
    [[nodiscard]] static ArchKind detect_arch() noexcept;
    [[nodiscard]] static std::string_view os_name(OSKind os) noexcept;
    [[nodiscard]] static std::string_view arch_name(ArchKind arch) noexcept;

    [[nodiscard]] static std::uint32_t logical_cpu_cores() noexcept;
    [[nodiscard]] static std::uint64_t total_ram_bytes() noexcept;
    [[nodiscard]] static std::uint64_t available_ram_bytes() noexcept;
    [[nodiscard]] static std::uint64_t process_rss_bytes() noexcept;

    [[nodiscard]] static SystemInfo query_system_info();

    /// Returns UTC timestamp in ISO-8601 format (YYYY-MM-DDTHH:MM:SS.mmmZ).
    [[nodiscard]] static std::string utc_timestamp_iso8601();

    /// Returns human-readable byte quantity (e.g. "14.32 MiB").
    [[nodiscard]] static std::string format_bytes(std::uint64_t bytes);
};

}  // namespace movin::core
