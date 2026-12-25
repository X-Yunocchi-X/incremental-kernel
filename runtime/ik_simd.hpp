#pragma once

// ============================================================================
// incremental-kernel - Cross-Window AVX2 Vector Statistics Primitives (C++17)
//
// Zero external dependencies. Standalone header included by generated kernels
// ONLY when SimdPolicy::CROSS_WINDOW_AVX2 is enabled and >=1 vector state group
// is planned.
//
// Design invariants:
//   - Fixed 4-wide AVX2 float64 lanes (kPaddedM = ((M + 3) / 4) * 4) with
//     ScalarPack eviction inputs (never vgatherdpd).
//   - Exact scalar numerical semantics under -ffp-contract=off:
//       * Never approximates `if (evict) sum -= old_x; sum += x;` with
//         `(sum - 0.0) + x`; uses `_mm256_blendv_pd` on AVX2 so non-evicting
//         lanes completely skip the subtraction (preserving -0.0 sign bits and
//         preventing 0.0 * NaN/Inf contamination).
//       * Exact-zero constant-window variance guard (ddof = 1), identical to
//         `ik::runtime::ShiftedMoments`.
//       * Exact division `/ static_cast<double>(w)` (never reciprocal multiply).
//   - Identical struct layout, alignment (alignas(32)), and sizeof() between
//     AVX2 and non-AVX2 (-mno-avx2) builds so ABI size models remain invariant.
// ============================================================================

#include "ik_primitives.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ik::runtime {

// ----------------------------------------------------------------------------
// 1. VectorRollingSum<M>: M independent rolling sums over the same input stream
// ----------------------------------------------------------------------------
template <size_t M>
struct alignas(32) VectorRollingSum {
    static_assert(M >= 1, "VectorRollingSum M must be >= 1");
    static constexpr size_t kNumLanes = M;
    static constexpr size_t kVecChunks = (M + 3) / 4;
    static constexpr size_t kPaddedM = kVecChunks * 4;

    alignas(32) double sum[kPaddedM]{};

    inline void reset() noexcept {
        std::memset(sum, 0, sizeof(sum));
    }

    // evict_mask[i]: 0xFFFFFFFFFFFFFFFFULL if lane i evicts, else 0ULL.
    // old_x[i]     : evicted value for lane i (ignored when evict_mask[i] == 0).
    inline void update_pack(double x,
                            const uint64_t (&evict_mask)[kPaddedM],
                            const double (&old_x)[kPaddedM]) noexcept {
#if defined(__AVX2__)
        const __m256d vx = _mm256_set1_pd(x);
        for (size_t c = 0; c < kPaddedM; c += 4) {
            const __m256d v_sum = _mm256_load_pd(sum + c);
            const __m256d v_old = _mm256_load_pd(old_x + c);
            const __m256d v_mask = _mm256_castsi256_pd(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(evict_mask + c)));
            // Skip subtraction completely on non-evicting lanes (exact -0.0 & NaN semantics)
            const __m256d v_after_evict = _mm256_blendv_pd(v_sum, _mm256_sub_pd(v_sum, v_old), v_mask);
            const __m256d v_next = _mm256_add_pd(v_after_evict, vx);
            _mm256_store_pd(sum + c, v_next);
        }
#else
        for (size_t i = 0; i < M; ++i) {
            if (evict_mask[i]) {
                sum[i] -= old_x[i];
            }
            sum[i] += x;
        }
#endif
    }

    inline double value(size_t lane) const noexcept { return sum[lane]; }
    inline double mean(size_t lane, size_t w) const noexcept {
        return sum[lane] / static_cast<double>(w);
    }
};

// ----------------------------------------------------------------------------
// 2. VectorShiftedMoments<M>: M independent shifted-mean moments (ddof = 1)
//    over the same input stream, with exact-zero constant-window guard.
// ----------------------------------------------------------------------------
template <size_t M>
struct alignas(32) VectorShiftedMoments {
    static_assert(M >= 1, "VectorShiftedMoments M must be >= 1");
    static constexpr size_t kNumLanes = M;
    static constexpr size_t kVecChunks = (M + 3) / 4;
    static constexpr size_t kPaddedM = kVecChunks * 4;

    // 32-byte aligned vector arrays placed first for optimal AVX2 loads/stores
    alignas(32) double s1[kPaddedM]{};
    alignas(32) double s2[kPaddedM]{};
    // Shared scalar state across all M lanes (all lanes receive the exact same x
    // on every event in the same window family, so anchor / last_val /
    // consecutive_same / initialized are mathematically identical across lanes).
    // Layout: 8*kPaddedM + 8*kPaddedM + 8 + 8 + 8 + 1 (+ 7 tail pad) = 16*kPaddedM + 32 B.
    double anchor = 0.0;
    double last_val = 0.0;
    uint64_t consecutive_same = 0;
    bool initialized = false;

    inline void reset() noexcept {
        std::memset(s1, 0, sizeof(s1));
        std::memset(s2, 0, sizeof(s2));
        anchor = 0.0;
        last_val = 0.0;
        consecutive_same = 0;
        initialized = false;
    }

    inline void update_pack(double x,
                            const uint64_t (&evict_mask)[kPaddedM],
                            const double (&old_x)[kPaddedM]) noexcept {
        if (!initialized) {
            anchor = x;
            last_val = x;
            consecutive_same = 1;
            initialized = true;
        } else {
            consecutive_same = (x == last_val) ? (consecutive_same + 1) : 1;
            last_val = x;
        }

#if defined(__AVX2__)
        const __m256d vx = _mm256_set1_pd(x);
        const __m256d v_anc = _mm256_set1_pd(anchor);
        const __m256d v_d = _mm256_sub_pd(vx, v_anc);
        const __m256d v_d2 = _mm256_mul_pd(v_d, v_d);

        for (size_t c = 0; c < kPaddedM; c += 4) {
            const __m256d v_s1 = _mm256_load_pd(s1 + c);
            const __m256d v_s2 = _mm256_load_pd(s2 + c);
            const __m256d v_old = _mm256_load_pd(old_x + c);
            const __m256d v_mask = _mm256_castsi256_pd(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(evict_mask + c)));

            const __m256d v_od = _mm256_sub_pd(v_old, v_anc);
            const __m256d v_od2 = _mm256_mul_pd(v_od, v_od);

            // Blend BEFORE adding new sample so non-evicting lanes skip subtraction completely
            const __m256d v_s1_ev = _mm256_blendv_pd(v_s1, _mm256_sub_pd(v_s1, v_od), v_mask);
            const __m256d v_s2_ev = _mm256_blendv_pd(v_s2, _mm256_sub_pd(v_s2, v_od2), v_mask);

            _mm256_store_pd(s1 + c, _mm256_add_pd(v_s1_ev, v_d));
            _mm256_store_pd(s2 + c, _mm256_add_pd(v_s2_ev, v_d2));
        }
#else
        const double anc = anchor;
        const double d = x - anc;
        const double d2 = d * d;
        for (size_t i = 0; i < M; ++i) {
            if (evict_mask[i]) {
                const double od = old_x[i] - anc;
                s1[i] -= od;
                s2[i] -= od * od;
            }
            s1[i] += d;
            s2[i] += d2;
        }
#endif
    }

    inline double mean(size_t lane, size_t w) const noexcept {
        return anchor + s1[lane] / static_cast<double>(w);
    }

    template <bool ExactZeroGuard = true>
    inline double variance(size_t lane, size_t w, uint64_t count) const noexcept {
        if (w < 2 || count < w) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double wf = static_cast<double>(w);
        const double sv1 = s1[lane];
        const double v = (s2[lane] - (sv1 * sv1) / wf) / static_cast<double>(w - 1);
        return (v > 0.0) ? v : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double variance(size_t lane, size_t w) const noexcept {
        if (w < 2) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double wf = static_cast<double>(w);
        const double sv1 = s1[lane];
        const double v = (s2[lane] - (sv1 * sv1) / wf) / static_cast<double>(w - 1);
        return (v > 0.0) ? v : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double stddev(size_t lane, size_t w, uint64_t count) const noexcept {
        if (w < 2 || count < w) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double v = variance<false>(lane, w);
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double stddev(size_t lane, size_t w) const noexcept {
        if (w < 2) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double v = variance<false>(lane, w);
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    }
};

} // namespace ik::runtime
