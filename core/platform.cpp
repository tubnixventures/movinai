#include "core/platform.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>

#if defined(__linux__)
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace movin::core {

OSKind Platform::detect_os() noexcept {
#if defined(__linux__)
    return OSKind::Linux;
#elif defined(__APPLE__)
    return OSKind::MacOS;
#elif defined(_WIN32)
    return OSKind::Windows;
#else
    return OSKind::Unknown;
#endif
}

ArchKind Platform::detect_arch() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return ArchKind::X86_64;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return ArchKind::ARM64;
#else
    return ArchKind::Unknown;
#endif
}

std::string_view Platform::os_name(OSKind os) noexcept {
    switch (os) {
        case OSKind::Linux: return "Linux";
        case OSKind::MacOS: return "macOS";
        case OSKind::Windows: return "Windows";
        case OSKind::Unknown: return "Unknown";
    }
    return "Unknown";
}

std::string_view Platform::arch_name(ArchKind arch) noexcept {
    switch (arch) {
        case ArchKind::X86_64: return "x86_64";
        case ArchKind::ARM64: return "arm64";
        case ArchKind::Unknown: return "unknown";
    }
    return "unknown";
}

std::uint32_t Platform::logical_cpu_cores() noexcept {
    const unsigned int cores = std::thread::hardware_concurrency();
    return cores > 0 ? static_cast<std::uint32_t>(cores) : 1U;
}

std::uint64_t Platform::total_ram_bytes() noexcept {
#if defined(__linux__)
    struct sysinfo info {};
    if (sysinfo(&info) == 0) {
        return static_cast<std::uint64_t>(info.totalram) *
               static_cast<std::uint64_t>(info.mem_unit);
    }
    return 0;
#elif defined(__APPLE__)
    std::uint64_t mem = 0;
    size_t len = sizeof(mem);
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    if (sysctl(mib, 2, &mem, &len, nullptr, 0) == 0) {
        return mem;
    }
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX statex {};
    statex.dwLength = sizeof(statex);
    if (GlobalMemoryStatusEx(&statex)) {
        return static_cast<std::uint64_t>(statex.ullTotalPhys);
    }
    return 0;
#else
    return 0;
#endif
}

std::uint64_t Platform::available_ram_bytes() noexcept {
#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string label;
        std::uint64_t kb = 0;
        std::string unit;
        while (meminfo >> label >> kb >> unit) {
            if (label == "MemAvailable:") {
                return kb * 1024ULL;
            }
        }
    }
    struct sysinfo info {};
    if (sysinfo(&info) == 0) {
        return static_cast<std::uint64_t>(info.freeram) *
               static_cast<std::uint64_t>(info.mem_unit);
    }
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX statex {};
    statex.dwLength = sizeof(statex);
    if (GlobalMemoryStatusEx(&statex)) {
        return static_cast<std::uint64_t>(statex.ullAvailPhys);
    }
    return 0;
#else
    return 0;
#endif
}

std::uint64_t Platform::process_rss_bytes() noexcept {
#if defined(__linux__)
    std::ifstream statm("/proc/self/statm");
    if (statm.is_open()) {
        std::uint64_t size_pages = 0;
        std::uint64_t rss_pages = 0;
        if (statm >> size_pages >> rss_pages) {
            const long page_size = sysconf(_SC_PAGESIZE);
            if (page_size > 0) {
                return rss_pages * static_cast<std::uint64_t>(page_size);
            }
        }
    }
    return 0;
#elif defined(__APPLE__)
    mach_task_basic_info info {};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<std::uint64_t>(info.resident_size);
    }
    return 0;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<std::uint64_t>(pmc.WorkingSetSize);
    }
    return 0;
#else
    return 0;
#endif
}

namespace {

bool detect_avx2_support() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1U << 5)) != 0;
    }
    return false;
#else
    return false;
#endif
}

bool detect_neon_support() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    return true;
#else
    return false;
#endif
}

}  // namespace

SystemInfo Platform::query_system_info() {
    SystemInfo info;
    info.os = detect_os();
    info.arch = detect_arch();
    info.os_name = std::string(os_name(info.os));
    info.arch_name = std::string(arch_name(info.arch));
    info.logical_cores = logical_cpu_cores();
    info.total_ram_bytes = total_ram_bytes();
    info.available_ram_bytes = available_ram_bytes();
    info.process_rss_bytes = process_rss_bytes();
    info.has_avx2 = detect_avx2_support();
    info.has_neon = detect_neon_support();
    return info;
}

std::string Platform::utc_timestamp_iso8601() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm {};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &t);
#else
    gmtime_r(&t, &utc_tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&utc_tm, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms.count() << 'Z';
    return oss.str();
}

std::string Platform::format_bytes(std::uint64_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<std::uint64_t>(kGiB)) {
        oss << (static_cast<double>(bytes) / kGiB) << " GiB";
    } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
        oss << (static_cast<double>(bytes) / kMiB) << " MiB";
    } else if (bytes >= static_cast<std::uint64_t>(kKiB)) {
        oss << (static_cast<double>(bytes) / kKiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

}  // namespace movin::core
