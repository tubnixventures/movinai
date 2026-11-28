#include "memory/aligned_allocator.hpp"
#include "core/types.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace movin::memory {

MemoryBudgetTracker& MemoryBudgetTracker::instance() {
    static MemoryBudgetTracker tracker;
    return tracker;
}

void MemoryBudgetTracker::set_limit_bytes(std::uint64_t max_bytes) noexcept {
    limit_bytes_.store(max_bytes, std::memory_order_relaxed);
}

std::uint64_t MemoryBudgetTracker::limit_bytes() const noexcept {
    return limit_bytes_.load(std::memory_order_relaxed);
}

std::uint64_t MemoryBudgetTracker::current_bytes() const noexcept {
    return current_bytes_.load(std::memory_order_relaxed);
}

std::uint64_t MemoryBudgetTracker::peak_bytes() const noexcept {
    return peak_bytes_.load(std::memory_order_relaxed);
}

void MemoryBudgetTracker::reset_peak() noexcept {
    peak_bytes_.store(current_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

void MemoryBudgetTracker::record_allocation(std::size_t bytes) {
    if (bytes == 0) return;
    const std::uint64_t limit = limit_bytes_.load(std::memory_order_relaxed);
    std::uint64_t cur = current_bytes_.load(std::memory_order_relaxed);
    while (true) {
        if (limit > 0 && cur + bytes > limit) {
            throw core::MovinException(
                core::ErrorCode::OutOfMemory,
                "CPU RAM budget exceeded: requested " + std::to_string(bytes) +
                    " bytes (active=" + std::to_string(cur) +
                    ", limit=" + std::to_string(limit) + ")");
        }
        if (current_bytes_.compare_exchange_weak(cur, cur + bytes, std::memory_order_relaxed)) {
            const std::uint64_t next = cur + bytes;
            std::uint64_t peak = peak_bytes_.load(std::memory_order_relaxed);
            while (next > peak &&
                   !peak_bytes_.compare_exchange_weak(peak, next, std::memory_order_relaxed)) {
            }
            return;
        }
    }
}

void MemoryBudgetTracker::record_deallocation(std::size_t bytes) noexcept {
    if (bytes == 0) return;
    current_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
}

namespace {

void* allocate_aligned_raw(std::size_t size_bytes, std::size_t alignment) {
    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0) {
        throw core::MovinException(core::ErrorCode::InvalidArgument,
                                   "Alignment must be a power of 2 >= sizeof(void*)");
    }
    const std::size_t padded =
        ((size_bytes + alignment - 1) / alignment) * alignment;
#if defined(_WIN32)
    return _aligned_malloc(padded, alignment);
#else
    return std::aligned_alloc(alignment, padded);
#endif
}

void free_aligned_raw(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

AlignedBuffer::AlignedBuffer(std::size_t byte_size, std::size_t alignment, bool zero_init)
    : size_bytes_(byte_size), alignment_(alignment) {
    if (byte_size == 0) {
        return;
    }
    MemoryBudgetTracker::instance().record_allocation(byte_size);
    ptr_ = allocate_aligned_raw(byte_size, alignment);
    if (!ptr_) {
        MemoryBudgetTracker::instance().record_deallocation(byte_size);
        size_bytes_ = 0;
        throw core::MovinException(core::ErrorCode::OutOfMemory,
                                   "Aligned CPU allocation failed for " +
                                       std::to_string(byte_size) + " bytes");
    }
    if (zero_init) {
        std::memset(ptr_, 0, byte_size);
    }
}

AlignedBuffer::~AlignedBuffer() {
    release();
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr_(other.ptr_), size_bytes_(other.size_bytes_), alignment_(other.alignment_) {
    other.ptr_ = nullptr;
    other.size_bytes_ = 0;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        size_bytes_ = other.size_bytes_;
        alignment_ = other.alignment_;
        other.ptr_ = nullptr;
        other.size_bytes_ = 0;
    }
    return *this;
}

void AlignedBuffer::release() noexcept {
    if (ptr_) {
        free_aligned_raw(ptr_);
        MemoryBudgetTracker::instance().record_deallocation(size_bytes_);
        ptr_ = nullptr;
        size_bytes_ = 0;
    }
}

}  // namespace movin::memory
