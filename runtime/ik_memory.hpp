#pragma once

// ============================================================================
// incremental-kernel - Cross-Platform RAII StateBuffer & Prefetch Helpers (C++17)
//
// Zero external dependencies. Designed for generated AOT C++17 kernels:
//   - Default path uses standard aligned heap allocation (no 2 MiB bloat for small K).
//   - On Linux, PagePolicy::TransparentHugePage / PagePolicy::NoHugePage uses a
//     2 MiB-aligned anonymous mmap + madvise(MADV_HUGEPAGE / MADV_NOHUGEPAGE) when
//     logical_bytes >= mmap_threshold_bytes (default 2 MiB), with automatic safe
//     fallback to standard heap allocation if mmap fails or platform is non-Linux.
//   - Strictly distinguishes allocation request path (`using_mmap_path()`,
//     `requested_hugepage_path()`) from OS-verified huge pages (`inspect_smaps_range()`).
//   - Full C++17 RAII: copyable, movable, exception-safe construction/destruction,
//     preserving value semantics of generated kernels.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

#if defined(__linux__)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/mman.h>
#endif

#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace ik::runtime {

enum class PagePolicy : uint8_t {
    Default = 0,              // Standard aligned heap allocation (zero 2 MiB bloat)
    TransparentHugePage = 1,  // Linux mmap(2 MiB aligned) + MADV_HUGEPAGE when >= threshold
    NoHugePage = 2,           // Linux mmap(2 MiB aligned) + MADV_NOHUGEPAGE when >= threshold
};

// Cross-platform software prefetch helpers (compile-time no-op fallback if unsupported)
inline void prefetch_rw(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 1, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

inline void prefetch_ro(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

struct SmapsReport {
    std::size_t vma_size_kb = 0;
    std::size_t rss_kb = 0;
    std::size_t anon_huge_pages_kb = 0;
    int thp_eligible = -1;
    int matched_vmas = 0;
};

// Linux-only /proc/self/smaps inspection for OS-level verification of actual hugepage backing.
inline SmapsReport inspect_smaps_range(const void* addr, std::size_t len) noexcept {
    SmapsReport st;
#if defined(__linux__)
    if (!addr || len == 0) return st;
    const uintptr_t target_lo = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t target_hi = target_lo + len;
    std::ifstream f("/proc/self/smaps");
    if (!f) return st;
    std::string line;
    bool in_match = false;
    while (std::getline(f, line)) {
        const std::size_t dash = line.find('-');
        const std::size_t sp = line.find(' ');
        const std::size_t colon = line.find(':');
        if (dash != std::string::npos && sp != std::string::npos && dash < sp &&
            (colon == std::string::npos || colon > sp)) {
            char* end1 = nullptr;
            char* end2 = nullptr;
            const uintptr_t lo = std::strtoull(line.c_str(), &end1, 16);
            const uintptr_t hi = std::strtoull(line.c_str() + dash + 1, &end2, 16);
            in_match = (lo < target_hi && hi > target_lo);
            if (in_match) ++st.matched_vmas;
            continue;
        }
        if (!in_match) continue;
        std::size_t val = 0;
        if (std::sscanf(line.c_str(), "Size: %zu kB", &val) == 1) st.vma_size_kb += val;
        else if (std::sscanf(line.c_str(), "Rss: %zu kB", &val) == 1) st.rss_kb += val;
        else if (std::sscanf(line.c_str(), "AnonHugePages: %zu kB", &val) == 1) st.anon_huge_pages_kb += val;
        else if (std::sscanf(line.c_str(), "THPeligible: %zu", &val) == 1) st.thp_eligible = static_cast<int>(val);
    }
#else
    (void)addr;
    (void)len;
#endif
    return st;
}

// ----------------------------------------------------------------------------
// RAII StateBuffer<T>:
// Hot-path indexing `buf[key]` compiles to a single pointer load + offset,
// identical to `std::vector<T>::operator[]`.
// ----------------------------------------------------------------------------
template <typename T>
class StateBuffer {
public:
    static constexpr std::size_t kHugePageSize = 2ULL * 1024ULL * 1024ULL;
    static constexpr std::size_t kDefaultMmapThreshold = kHugePageSize;

    StateBuffer() noexcept = default;

    explicit StateBuffer(
        std::size_t count,
        PagePolicy policy = PagePolicy::Default,
        std::size_t mmap_threshold_bytes = kDefaultMmapThreshold
    ) {
        allocate_and_construct_(count, policy, mmap_threshold_bytes);
    }

    ~StateBuffer() noexcept { destroy_and_deallocate_(); }

    StateBuffer(const StateBuffer& other) {
        allocate_and_copy_(other);
    }

    StateBuffer& operator=(const StateBuffer& other) {
        if (this != &other) {
            StateBuffer tmp(other);
            swap(tmp);
        }
        return *this;
    }

    StateBuffer(StateBuffer&& other) noexcept
        : data_(other.data_),
          raw_ptr_(other.raw_ptr_),
          raw_bytes_(other.raw_bytes_),
          mapped_bytes_(other.mapped_bytes_),
          size_(other.size_),
          mmap_threshold_(other.mmap_threshold_),
          requested_policy_(other.requested_policy_),
          used_mmap_(other.used_mmap_),
          madvise_rc_(other.madvise_rc_) {
        other.data_ = nullptr;
        other.raw_ptr_ = nullptr;
        other.raw_bytes_ = 0;
        other.mapped_bytes_ = 0;
        other.size_ = 0;
        other.used_mmap_ = false;
        other.madvise_rc_ = 0;
    }

    StateBuffer& operator=(StateBuffer&& other) noexcept {
        if (this != &other) {
            destroy_and_deallocate_();
            data_ = other.data_;
            raw_ptr_ = other.raw_ptr_;
            raw_bytes_ = other.raw_bytes_;
            mapped_bytes_ = other.mapped_bytes_;
            size_ = other.size_;
            mmap_threshold_ = other.mmap_threshold_;
            requested_policy_ = other.requested_policy_;
            used_mmap_ = other.used_mmap_;
            madvise_rc_ = other.madvise_rc_;
            other.data_ = nullptr;
            other.raw_ptr_ = nullptr;
            other.raw_bytes_ = 0;
            other.mapped_bytes_ = 0;
            other.size_ = 0;
            other.used_mmap_ = false;
            other.madvise_rc_ = 0;
        }
        return *this;
    }

    void swap(StateBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(raw_ptr_, other.raw_ptr_);
        std::swap(raw_bytes_, other.raw_bytes_);
        std::swap(mapped_bytes_, other.mapped_bytes_);
        std::swap(size_, other.size_);
        std::swap(mmap_threshold_, other.mmap_threshold_);
        std::swap(requested_policy_, other.requested_policy_);
        std::swap(used_mmap_, other.used_mmap_);
        std::swap(madvise_rc_, other.madvise_rc_);
    }

    inline T& operator[](std::size_t idx) noexcept { return data_[idx]; }
    inline const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

    inline T* data() noexcept { return data_; }
    inline const T* data() const noexcept { return data_; }
    inline std::size_t size() const noexcept { return size_; }
    inline bool empty() const noexcept { return size_ == 0; }

    inline T* begin() noexcept { return data_; }
    inline T* end() noexcept { return data_ + size_; }
    inline const T* begin() const noexcept { return data_; }
    inline const T* end() const noexcept { return data_ + size_; }

    // Diagnostic introspection (strictly separates request path from OS-verified backing)
    inline std::size_t logical_bytes() const noexcept { return size_ * sizeof(T); }
    inline std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    inline PagePolicy requested_page_policy() const noexcept { return requested_policy_; }
    inline bool using_mmap_path() const noexcept { return used_mmap_; }
    inline bool requested_hugepage_path() const noexcept {
        return used_mmap_ && requested_policy_ == PagePolicy::TransparentHugePage;
    }
    inline int madvise_rc() const noexcept { return madvise_rc_; }
    inline SmapsReport inspect_smaps() const noexcept {
        return inspect_smaps_range(data_, mapped_bytes_);
    }

private:
    static constexpr std::size_t kHeapAlign = (alignof(T) > 64) ? alignof(T) : 64;

    void allocate_raw_(std::size_t count, PagePolicy policy, std::size_t threshold) {
        requested_policy_ = policy;
        mmap_threshold_ = threshold;
        size_ = count;
        used_mmap_ = false;
        madvise_rc_ = 0;
        if (count == 0) {
            data_ = nullptr;
            raw_ptr_ = nullptr;
            raw_bytes_ = 0;
            mapped_bytes_ = 0;
            return;
        }
        const std::size_t logical = count * sizeof(T);
#if defined(__linux__)
        if (policy != PagePolicy::Default && logical >= threshold) {
            const std::size_t rounded = ((logical + kHugePageSize - 1) / kHugePageSize) * kHugePageSize;
            const std::size_t alloc_len = rounded + kHugePageSize;
            void* p = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(p);
                const uintptr_t aligned_addr = (raw_addr + kHugePageSize - 1) & ~(kHugePageSize - 1);
                void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);
                const int advice = (policy == PagePolicy::TransparentHugePage) ? MADV_HUGEPAGE : MADV_NOHUGEPAGE;
                madvise_rc_ = ::madvise(aligned_ptr, rounded, advice);
                raw_ptr_ = p;
                raw_bytes_ = alloc_len;
                mapped_bytes_ = rounded;
                data_ = static_cast<T*>(aligned_ptr);
                used_mmap_ = true;
                return;
            }
            // mmap failed: fall through safely to standard aligned heap allocation
        }
#endif
        void* p = ::operator new(logical, std::align_val_t(kHeapAlign));
        raw_ptr_ = p;
        raw_bytes_ = logical;
        mapped_bytes_ = logical;
        data_ = static_cast<T*>(p);
        used_mmap_ = false;
    }

    void deallocate_raw_() noexcept {
        if (!raw_ptr_) return;
#if defined(__linux__)
        if (used_mmap_) {
            ::munmap(raw_ptr_, raw_bytes_);
        } else {
            ::operator delete(raw_ptr_, std::align_val_t(kHeapAlign));
        }
#else
        ::operator delete(raw_ptr_, std::align_val_t(kHeapAlign));
#endif
        raw_ptr_ = nullptr;
        data_ = nullptr;
        raw_bytes_ = 0;
        mapped_bytes_ = 0;
        size_ = 0;
        used_mmap_ = false;
    }

    void allocate_and_construct_(std::size_t count, PagePolicy policy, std::size_t threshold) {
        allocate_raw_(count, policy, threshold);
        std::size_t constructed = 0;
        try {
            for (; constructed < count; ++constructed) {
                ::new (static_cast<void*>(data_ + constructed)) T();
            }
        } catch (...) {
            while (constructed > 0) {
                data_[--constructed].~T();
            }
            deallocate_raw_();
            throw;
        }
    }

    void allocate_and_copy_(const StateBuffer& other) {
        allocate_raw_(other.size_, other.requested_policy_, other.mmap_threshold_);
        std::size_t constructed = 0;
        try {
            for (; constructed < other.size_; ++constructed) {
                ::new (static_cast<void*>(data_ + constructed)) T(other.data_[constructed]);
            }
        } catch (...) {
            while (constructed > 0) {
                data_[--constructed].~T();
            }
            deallocate_raw_();
            throw;
        }
    }

    void destroy_and_deallocate_() noexcept {
        if (data_) {
            for (std::size_t i = size_; i > 0; --i) {
                data_[i - 1].~T();
            }
        }
        deallocate_raw_();
    }

    T* data_ = nullptr;
    void* raw_ptr_ = nullptr;
    std::size_t raw_bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t size_ = 0;
    std::size_t mmap_threshold_ = kDefaultMmapThreshold;
    PagePolicy requested_policy_ = PagePolicy::Default;
    bool used_mmap_ = false;
    int madvise_rc_ = 0;
};

}  // namespace ik::runtime
