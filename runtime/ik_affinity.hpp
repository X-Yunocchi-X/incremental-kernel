#pragma once

// ============================================================================
// incremental-kernel - Cross-Platform Thread CPU Affinity Helpers (C++17)
//
// Provides explicit Linux pthread_setaffinity_np pinning with portable
// no-op fallback on non-Linux platforms (e.g., Windows).
// Never assumes logical CPU IDs map 1:1 to physical cores; callers explicitly
// specify desired logical CPU IDs (or -1 for unpinned).
// ============================================================================

#include <cstdint>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ik::runtime {

// Pins the calling thread to `logical_cpu_id` (>= 0).
// Returns true if pinning succeeded, false if unpinned (cpu_id < 0),
// unsupported on this OS, or OS affinity API returned an error.
inline bool pin_current_thread_to_cpu(int logical_cpu_id) noexcept {
    if (logical_cpu_id < 0) {
        return false;
    }
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<unsigned>(logical_cpu_id), &cpuset);
    return (::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset) == 0);
#elif defined(_WIN32)
    if (logical_cpu_id >= 64) return false;
    const DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << static_cast<unsigned>(logical_cpu_id));
    return (::SetThreadAffinityMask(::GetCurrentThread(), mask) != 0);
#else
    return false;
#endif
}

inline int current_logical_cpu() noexcept {
#if defined(__linux__)
    return ::sched_getcpu();
#elif defined(_WIN32)
    return static_cast<int>(::GetCurrentProcessorNumber());
#else
    return -1;
#endif
}

}  // namespace ik::runtime
