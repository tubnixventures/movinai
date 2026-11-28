#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace movin::memory {

inline constexpr std::size_t kCacheLineBytes = 64;

/// Tracks active and peak CPU tensor allocations against an optional RAM budget ceiling.
class MemoryBudgetTracker {
public:
    static MemoryBudgetTracker& instance();

    void set_limit_bytes(std::uint64_t max_bytes) noexcept;
    [[nodiscard]] std::uint64_t limit_bytes() const noexcept;

    [[nodiscard]] std::uint64_t current_bytes() const noexcept;
    [[nodiscard]] std::uint64_t peak_bytes() const noexcept;
    void reset_peak() noexcept;

    void record_allocation(std::size_t bytes);
    void record_deallocation(std::size_t bytes) noexcept;

private:
    MemoryBudgetTracker() = default;

    std::atomic<std::uint64_t> limit_bytes_{0};  // 0 = unlimited
    std::atomic<std::uint64_t> current_bytes_{0};
    std::atomic<std::uint64_t> peak_bytes_{0};
};

/// RAII cache-line-aligned CPU memory buffer tracked by MemoryBudgetTracker.
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t byte_size,
                           std::size_t alignment = kCacheLineBytes,
                           bool zero_init = true);
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    [[nodiscard]] void* data() noexcept { return ptr_; }
    [[nodiscard]] const void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr || size_bytes_ == 0; }

    template <typename T>
    [[nodiscard]] T* as() noexcept {
        return static_cast<T*>(ptr_);
    }

    template <typename T>
    [[nodiscard]] const T* as() const noexcept {
        return static_cast<const T*>(ptr_);
    }

private:
    void release() noexcept;

    void* ptr_{nullptr};
    std::size_t size_bytes_{0};
    std::size_t alignment_{kCacheLineBytes};
};

}  // namespace movin::memory
