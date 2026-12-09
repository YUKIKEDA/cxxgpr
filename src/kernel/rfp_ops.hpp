// SPDX-License-Identifier: Apache-2.0
/// @file rfp_ops.hpp
/// @brief Internal contiguous-slice descriptors, deterministic reductions, and 1D operations for normal-lower RFP
/// views.
/// @details Provides unified `(row, col)` / `(partner, anchor)` slice descriptors for normal lower Rectangular Full
/// Packed (RFP) matrices, closed-form work-balanced OpenMP slice partitioning, flat 1D elementwise arithmetic over
/// `rfp_size(n)` storage, and deterministic slice-ordered Frobenius/sum reductions.

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/kernel.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief Internal implementation details for cxxgpr kernel evaluation.
namespace cxxgpr::detail
{

    /// @brief Contiguous stride-1 slice descriptor within a normal lower RFP buffer.
    /// @tparam ElemT Element value type (`T` or `const T`).
    template <typename ElemT> struct RfpSlice
    {
        /// @brief Pointer to the first contiguous entry of the slice.
        ElemT* ptr = nullptr;
        /// @brief Number of contiguous entries in the slice.
        std::size_t len = 0;
        /// @brief Anchor observation index shared across every entry in this slice (`s`).
        std::size_t anchor = 0;
        /// @brief Starting partner observation index corresponding to `ptr[0]`.
        std::size_t partner_begin = 0;
        /// @brief Offset within `ptr[0..len)` holding the diagonal entry `(anchor, anchor)`.
        std::size_t diag_pos = 0;
        /// @brief True for `s < n1` (`(row = partner_begin + k, col = anchor)`), false for `T22` row slices.
        bool is_col_slice = true;
    };

    /// @brief Returns packed column-major lower-triangle linear offset for `row >= col`.
    /// @param[in] n Matrix side length.
    /// @param[in] row Zero-based row index (`row >= col`).
    /// @param[in] col Zero-based column index (`col < n`).
    /// @return Linear offset in column-major packed lower storage of length `n * (n + 1) / 2`.
    [[nodiscard]] inline std::size_t rfp_packed_lower_index(std::size_t n, std::size_t row, std::size_t col) noexcept
    {
        return ((col * ((2U * n) - col - 1U)) / 2U) + row;
    }

    /// @brief Returns the `s`-th contiguous normal lower RFP slice (`s in [0, rfp.order())`) as a mutable descriptor.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] rfp Mutable normal lower RFP matrix view.
    /// @param[in] s Slice index in `[0, rfp.order())`.
    /// @return Mutable contiguous slice descriptor covering `(anchor, partner_begin + k)` for `0 <= k < len`.
    template <KernelScalarConcept T> [[nodiscard]] inline RfpSlice<T> rfp_slice(RfpMut<T> rfp, std::size_t s) noexcept
    {
        const std::size_t n = rfp.order();
        const std::size_t n1 = (n + 1U) / 2U;
        const bool is_odd = (n & 1U) != 0U;
        const std::size_t lda = is_odd ? n : (n + 1U);
        T* const base = rfp.data();
        if (s < n1)
        {
            T* const a11 = is_odd ? base : (base + 1U);
            return RfpSlice<T>{
                .ptr = &a11[(s * lda) + s],
                .len = n - s,
                .anchor = s,
                .partner_begin = s,
                .diag_pos = 0U,
                .is_col_slice = true,
            };
        }
        const std::size_t r = s - n1;
        T* const t22 = is_odd ? (base + n) : base;
        return RfpSlice<T>{
            .ptr = &t22[r * lda],
            .len = r + 1U,
            .anchor = s,
            .partner_begin = n1,
            .diag_pos = r,
            .is_col_slice = false,
        };
    }

    /// @brief Returns the `s`-th contiguous normal lower RFP slice (`s in [0, rfp.order())`) as a read-only descriptor.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] rfp Read-only normal lower RFP matrix view.
    /// @param[in] s Slice index in `[0, rfp.order())`.
    /// @return Const contiguous slice descriptor covering `(anchor, partner_begin + k)` for `0 <= k < len`.
    template <KernelScalarConcept T>
    [[nodiscard]] inline RfpSlice<const T> rfp_slice(RfpRef<T> rfp, std::size_t s) noexcept
    {
        const std::size_t n = rfp.order();
        const std::size_t n1 = (n + 1U) / 2U;
        const bool is_odd = (n & 1U) != 0U;
        const std::size_t lda = is_odd ? n : (n + 1U);
        const T* const base = rfp.data();
        if (s < n1)
        {
            const T* const a11 = is_odd ? base : (base + 1U);
            return RfpSlice<const T>{
                .ptr = &a11[(s * lda) + s],
                .len = n - s,
                .anchor = s,
                .partner_begin = s,
                .diag_pos = 0U,
                .is_col_slice = true,
            };
        }
        const std::size_t r = s - n1;
        const T* const t22 = is_odd ? (base + n) : base;
        return RfpSlice<const T>{
            .ptr = &t22[r * lda],
            .len = r + 1U,
            .anchor = s,
            .partner_begin = n1,
            .diag_pos = r,
            .is_col_slice = false,
        };
    }

    /// @brief Returns cumulative RFP entry count across slices `[0, s)`.
    /// @param[in] n Matrix order.
    /// @param[in] s Exclusive slice index in `[0, n]`.
    /// @return Total number of scalar entries in slices `[0, s)`.
    [[nodiscard]] inline std::size_t rfp_cum_work(std::size_t n, std::size_t s) noexcept
    {
        if (s >= n)
        {
            return (n * (n + 1U)) / 2U;
        }
        const std::size_t n1 = (n + 1U) / 2U;
        if (s <= n1)
        {
            return (s * ((2U * n) - s + 1U)) / 2U;
        }
        const std::size_t w_n1 = (n1 * ((2U * n) - n1 + 1U)) / 2U;
        const std::size_t r = s - n1;
        return w_n1 + ((r * (r + 1U)) / 2U);
    }

    /// @brief Maps a balanced partition boundary `block_idx / n_blocks` to an RFP slice index in `[0, n]`.
    /// @param[in] n Matrix order.
    /// @param[in] block_idx Partition index in `[0, n_blocks]`.
    /// @param[in] n_blocks Number of partitions (`>= 1`).
    /// @return Deterministic slice boundary in `[0, n]`.
    [[nodiscard]] inline std::size_t rfp_slice_block_start(
        std::size_t n, std::size_t block_idx, std::size_t n_blocks
    ) noexcept
    {
        if (n == 0U || block_idx == 0U)
        {
            return 0U;
        }
        if (block_idx >= n_blocks)
        {
            return n;
        }
        const std::size_t n1 = (n + 1U) / 2U;
        const std::size_t w_total = (n * (n + 1U)) / 2U;
        const std::size_t w_n1 = rfp_cum_work(n, n1);
        const std::size_t target = (block_idx * w_total) / n_blocks;
        std::size_t s = 0U;
        if (target <= w_n1)
        {
            const auto b = static_cast<double>((2U * n) + 1U);
            const double disc = std::max(0.0, (b * b) - (8.0 * static_cast<double>(target)));
            const double approx = 0.5 * (b - std::sqrt(disc));
            s = std::min(n1, static_cast<std::size_t>(std::max<long long>(0LL, std::llround(approx))));
        }
        else
        {
            const double rem = static_cast<double>(target - w_n1);
            const double approx = 0.5 * (-1.0 + std::sqrt(std::max(0.0, 1.0 + (8.0 * rem))));
            s = std::min(n, n1 + static_cast<std::size_t>(std::max<long long>(0LL, std::llround(approx))));
        }
        while (s < n && rfp_cum_work(n, s) < target)
        {
            ++s;
        }
        while (s > 0U && rfp_cum_work(n, s - 1U) >= target)
        {
            --s;
        }
        return s;
    }

    /// @brief Executes `fn(s_begin, s_end)` over work-balanced disjoint RFP slice ranges covering `[0, n)`.
    /// @tparam RangeFn Callable invocable as `fn(std::size_t s_begin, std::size_t s_end)`.
    /// @param[in] n Matrix order (`[0, n)` slice range).
    /// @param[in] parallel_threshold Minimum `n` required before spawning OpenMP threads.
    /// @param[in] fn Work callback executed for each non-empty slice range.
    template <typename RangeFn>
    void parallel_for_rfp_slices(std::size_t n, std::size_t parallel_threshold, RangeFn&& fn)
    {
        if (n == 0U)
        {
            return;
        }
        const std::size_t max_threads = linalg::openmp_max_threads();
        if (n < parallel_threshold || max_threads <= 1U)
        {
            fn(std::size_t{0}, n);
            return;
        }
#ifdef _OPENMP
        const std::size_t cap = (n < 384U) ? std::size_t{4U} : ((n < 768U) ? std::size_t{8U} : max_threads);
        const auto nt_req = static_cast<int>(std::min({max_threads, cap, n}));
#    pragma omp parallel num_threads(nt_req)
        {
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
            const auto n_threads = static_cast<std::size_t>(omp_get_num_threads());
            const std::size_t s_begin = rfp_slice_block_start(n, tid, n_threads);
            const std::size_t s_end = rfp_slice_block_start(n, tid + 1U, n_threads);
            if (s_begin < s_end)
            {
                fn(s_begin, s_end);
            }
        }
#else
        fn(std::size_t{0}, n);
#endif
    }

    /// @brief Validates that `scratch` matches `out` RFP order and does not alias `out`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] out Reference RFP matrix view.
    /// @param[in] scratch Mutable RFP scratch matrix view.
    /// @return Empty expected on success, or workspace/aliasing error.
    template <KernelScalarConcept T>
    [[nodiscard]] inline std::expected<void, GprError> require_rfp_scratch(RfpRef<T> out, RfpMut<T> scratch)
    {
        if (scratch.order() != out.order())
        {
            return std::unexpected(GprError::workspace_too_small());
        }
        if (scratch.data() == out.data() && !out.is_empty())
        {
            return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
        }
        return {};
    }

    /// @brief Copies all `rfp_size(n)` entries from `src` into `dst`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] dst Destination RFP matrix view.
    /// @param[in] src Source RFP matrix view of identical order.
    template <KernelScalarConcept T> inline void copy_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] = s[i];
        }
    }

    /// @brief Accumulates `dst += src` across all `rfp_size(n)` entries.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in,out] dst Destination RFP matrix accumulated in place.
    /// @param[in] src Summand RFP matrix of identical order.
    template <KernelScalarConcept T> inline void add_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] += s[i];
        }
    }

    /// @brief Multiplies `dst *= src` elementwise across all `rfp_size(n)` entries.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in,out] dst Destination RFP matrix scaled in place.
    /// @param[in] src Multiplier RFP matrix of identical order.
    template <KernelScalarConcept T> inline void mul_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] *= s[i];
        }
    }

    /// @brief Scales all `rfp_size(n)` entries in `dst` by scalar `scale` in place.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in,out] dst Destination RFP matrix scaled in place.
    /// @param[in] scale Scalar multiplier.
    template <KernelScalarConcept T> inline void scale_rfp(RfpMut<T> dst, T scale) noexcept
    {
        if (scale == T{1})
        {
            return;
        }
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] *= scale;
        }
    }

    /// @brief Fills all `rfp_size(n)` entries in `dst` with constant scalar `val`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] dst Destination RFP matrix view.
    /// @param[in] val Constant fill value.
    template <KernelScalarConcept T> inline void fill_rfp(RfpMut<T> dst, T val) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] = val;
        }
    }

    /// @brief Computes deterministic symmetric Frobenius inner product $\langle A, B \rangle_F$ from normal lower RFP
    /// views.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] a First symmetric RFP matrix view.
    /// @param[in] b Second symmetric RFP matrix view of equal order.
    /// @param[in,out] col_partials Per-slice partial sum scratch of length `>= a.order()`.
    /// @return Full symmetric Frobenius inner product in `double`, bit-identical across thread counts.
    template <KernelScalarConcept T>
    [[nodiscard]] inline double lower_frobenius_rfp(RfpRef<T> a, RfpRef<T> b, std::span<double> col_partials) noexcept
    {
        const std::size_t n = a.order();
        parallel_for_rfp_slices(
            n, 384U, [&](std::size_t s_begin, std::size_t s_end)
        {
            for (std::size_t s = s_begin; s < s_end; ++s)
            {
                const auto sa = rfp_slice(a, s);
                const auto sb = rfp_slice(b, s);
                const T* const ap = sa.ptr;
                const T* const bp = sb.ptr;
                const double diag = static_cast<double>(ap[sa.diag_pos]) * static_cast<double>(bp[sa.diag_pos]);
                double off = 0.0;
                for (std::size_t k = 0U; k < sa.len; ++k)
                {
                    if (k != sa.diag_pos)
                    {
                        off += static_cast<double>(ap[k]) * static_cast<double>(bp[k]);
                    }
                }
                col_partials[s] = diag + (2.0 * off);
            }
        }
        );
        double total = 0.0;
        for (std::size_t s = 0U; s < n; ++s)
        {
            total += col_partials[s];
        }
        return total;
    }

    /// @brief Computes deterministic symmetric sum $\sum_{i,j} W_{ij}$ from a normal lower RFP view.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] w Symmetric RFP matrix view.
    /// @param[in,out] col_partials Per-slice partial sum scratch of length `>= w.order()`.
    /// @return Sum of all $n^2$ entries in `double`, bit-identical across thread counts.
    template <KernelScalarConcept T>
    [[nodiscard]] inline double lower_sum_rfp(RfpRef<T> w, std::span<double> col_partials) noexcept
    {
        const std::size_t n = w.order();
        parallel_for_rfp_slices(
            n, 384U, [&](std::size_t s_begin, std::size_t s_end)
        {
            for (std::size_t s = s_begin; s < s_end; ++s)
            {
                const auto sw = rfp_slice(w, s);
                const T* const wp = sw.ptr;
                const auto diag = static_cast<double>(wp[sw.diag_pos]);
                double off = 0.0;
                for (std::size_t k = 0U; k < sw.len; ++k)
                {
                    if (k != sw.diag_pos)
                    {
                        off += static_cast<double>(wp[k]);
                    }
                }
                col_partials[s] = diag + (2.0 * off);
            }
        }
        );
        double total = 0.0;
        for (std::size_t s = 0U; s < n; ++s)
        {
            total += col_partials[s];
        }
        return total;
    }

    /// @brief Computes trace $\sum_i W_{ii}$ directly from the diagonal entries of a normal lower RFP view.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] w Symmetric RFP matrix view.
    /// @return Trace of `w` in `double`.
    template <KernelScalarConcept T> [[nodiscard]] inline double lower_diag_sum_rfp(RfpRef<T> w) noexcept
    {
        const std::size_t n = w.order();
        double total = 0.0;
        for (std::size_t s = 0U; s < n; ++s)
        {
            const auto sw = rfp_slice(w, s);
            total += static_cast<double>(sw.ptr[sw.diag_pos]);
        }
        return total;
    }

}  // namespace cxxgpr::detail
