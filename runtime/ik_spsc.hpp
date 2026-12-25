#pragma once

// ============================================================================
// incremental-kernel - Zero-Dependency Lock-Free SPSC Ring Queue (C++17)
//
// Design invariants:
//   - Single Producer, Single Consumer only (enforced by usage contract).
//   - Fixed power-of-two capacity pre-allocated at construction; zero heap
//     allocation on hot paths.
//   - Trivially copyable element type constraint (`std::is_trivially_copyable_v<T>`)
//     for unambiguous object lifetime and minimal copy overhead on BatchEvent /
//     ResultRecord payloads.
//   - Verified lock-free 64-bit monotonic unsigned indices (`is_always_lock_free`)
//     with cache-line (64B) isolation between producer-written tail, consumer-
//     written head, and each side's private cached peer index (no false sharing).
//   - Strict acquire/release memory ordering:
//       * Producer writes elements first, then publishes `tail_` with release.
//       * Consumer reads `tail_` with acquire, reads elements, then publishes
//         `head_` with release.
//   - Never silently drops elements when full; callers receive 0 / false for
//     explicit backpressure handling.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ik::runtime {

inline constexpr std::size_t kCacheLineBytes = 64;

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

enum class WaitStrategy : uint8_t {
    BusySpin = 0,      // Lowest latency: _mm_pause() loop (high idle CPU)
    YieldBackoff = 1,  // Spin briefly then std::this_thread::yield()
    SleepBackoff = 2,  // Spin briefly, yield, then sleep 50us (near-zero idle CPU)
};

inline void wait_backoff(WaitStrategy strat, uint32_t& idle_iters) noexcept {
    ++idle_iters;
    if (strat == WaitStrategy::BusySpin) {
        cpu_pause();
        return;
    }
    if (idle_iters < 64u) {
        cpu_pause();
        return;
    }
    if (strat == WaitStrategy::YieldBackoff || idle_iters < 256u) {
        std::this_thread::yield();
        return;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
}

template <typename T>
class SpscRing {
    static_assert(std::is_trivially_copyable_v<T>,
                  "SpscRing<T> requires trivially copyable T for deterministic lock-free lifetime.");
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "Target platform must support lock-free 64-bit std::atomic<uint64_t>.");

public:
    explicit SpscRing(std::size_t requested_capacity) {
        if (requested_capacity == 0) {
            throw std::invalid_argument("SpscRing capacity must be >= 1");
        }
        std::size_t cap = 1;
        while (cap < requested_capacity) {
            if (cap > (static_cast<std::size_t>(1) << 30)) {
                throw std::bad_alloc();
            }
            cap <<= 1;
        }
        capacity_ = cap;
        mask_ = cap - 1;
        const std::size_t alloc_align = std::max<std::size_t>(kCacheLineBytes, alignof(T));
        const std::size_t bytes = cap * sizeof(T);
        buf_ = static_cast<T*>(::operator new(bytes, std::align_val_t(alloc_align)));
        alloc_align_ = alloc_align;
    }

    ~SpscRing() noexcept {
        if (buf_) {
            ::operator delete(buf_, std::align_val_t(alloc_align_));
            buf_ = nullptr;
        }
    }

    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;
    SpscRing(SpscRing&&) = delete;
    SpscRing& operator=(SpscRing&&) = delete;

    static constexpr bool is_lock_free() noexcept {
        return std::atomic<uint64_t>::is_always_lock_free;
    }

    inline std::size_t capacity() const noexcept { return capacity_; }

    // Non-synchronized reset; must only be called when no producer/consumer is active.
    inline void reset_unsafe() noexcept {
        tail_.store(0, std::memory_order_relaxed);
        head_.store(0, std::memory_order_relaxed);
        cached_head_ = 0;
        cached_tail_ = 0;
    }

    // Approximate occupancy (safe for diagnostics).
    inline std::size_t size_approx() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t h = head_.load(std::memory_order_acquire);
        return static_cast<std::size_t>(t - h);
    }

    inline bool empty_approx() const noexcept {
        return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire);
    }

    // Producer-only: push a single element. Returns false if full (backpressure).
    inline bool try_push(const T& item) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        if ((t - cached_head_) >= capacity_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if ((t - cached_head_) >= capacity_) {
                return false;
            }
        }
        buf_[static_cast<std::size_t>(t) & mask_] = item;
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    // Producer-only: push up to `count` elements in one release store.
    // Returns number of elements actually pushed (0 if full).
    inline std::size_t try_push_batch(const T* items, std::size_t count) noexcept {
        if (count == 0) return 0;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        std::size_t avail = capacity_ - static_cast<std::size_t>(t - cached_head_);
        if (avail < count) {
            cached_head_ = head_.load(std::memory_order_acquire);
            avail = capacity_ - static_cast<std::size_t>(t - cached_head_);
            if (avail == 0) return 0;
        }
        const std::size_t n = (count < avail) ? count : avail;
        for (std::size_t i = 0; i < n; ++i) {
            buf_[static_cast<std::size_t>(t + i) & mask_] = items[i];
        }
        // Single release fence publishes all n written slots to consumer.
        tail_.store(t + n, std::memory_order_release);
        return n;
    }

    // Consumer-only: pop a single element. Returns false if empty.
    inline bool try_pop(T& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h == cached_tail_) {
                return false;
            }
        }
        out = buf_[static_cast<std::size_t>(h) & mask_];
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    // Consumer-only: pop up to `max_count` elements in one release store.
    // Returns number of elements actually popped (0 if empty).
    inline std::size_t try_pop_batch(T* out, std::size_t max_count) noexcept {
        if (max_count == 0) return 0;
        const uint64_t h = head_.load(std::memory_order_relaxed);
        std::size_t avail = static_cast<std::size_t>(cached_tail_ - h);
        if (avail < max_count) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            avail = static_cast<std::size_t>(cached_tail_ - h);
            if (avail == 0) return 0;
        }
        const std::size_t n = (max_count < avail) ? max_count : avail;
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = buf_[static_cast<std::size_t>(h + i) & mask_];
        }
        // Single release store frees all n slots back to producer.
        head_.store(h + n, std::memory_order_release);
        return n;
    }

private:
    // Read-mostly immutable metadata (separate cache line from hot indices)
    alignas(kCacheLineBytes) T* buf_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t mask_ = 0;
    std::size_t alloc_align_ = kCacheLineBytes;

    // Producer-owned cache line: written only by producer
    alignas(kCacheLineBytes) std::atomic<uint64_t> tail_{0};
    uint64_t cached_head_ = 0;

    // Consumer-owned cache line: written only by consumer
    alignas(kCacheLineBytes) std::atomic<uint64_t> head_{0};
    uint64_t cached_tail_ = 0;
};

}  // namespace ik::runtime
