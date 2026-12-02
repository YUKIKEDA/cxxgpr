// SPDX-License-Identifier: Apache-2.0
/// @file mixed_krylov.hpp
/// @brief Preconditioner-shifted float Cholesky, scaled triangular solves, and restarted double FGMRES-IR.
/// @details Internal numerical helpers shared by the coordinate and supplied-distance engines to solve
/// ill-conditioned mixed-precision systems without perturbing the linear equation B * alpha = y unless the
/// true double-precision system is genuinely non-positive-definite.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/cholesky.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

/// @brief Internal mixed-precision Krylov refinement helpers.
namespace cxxgpr::detail
{

    /// @brief Residual contraction ratio above which stationary IR escalates immediately to FGMRES-IR.
    inline constexpr double refinement_slow_contraction_ratio = 0.25;

    /// @brief Returns the symmetric column-panel width used for blocked lower-triangle exact matvecs.
    /// @param[in] n Linear system dimension.
    /// @return Panel column width clamped to keep panel allocations below one eighth of a full n x n double matrix.
    [[nodiscard]] inline std::size_t refinement_sym_block_cols(std::size_t n) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        return std::min<std::size_t>(
            std::min<std::size_t>(128U, std::max<std::size_t>(refinement_column_block, n / 8U)), n
        );
    }

    /// @brief Computes `a * b + c` matching active SIMD FMA contraction for deterministic reductions.
    /// @param[in] a First multiplicand.
    /// @param[in] b Second multiplicand.
    /// @param[in] c Addend.
    /// @return `a * b + c`.
    [[nodiscard]] inline double sym_scalar_fmadd(double a, double b, double c) noexcept
    {
#if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) && (defined(__FMA__) || defined(_MSC_VER))
        return std::fma(a, b, c);
#else
        return c + (a * b);
#endif
    }

    /// @brief Accumulates four consecutive lower-panel columns into `lower_sum` and `lower_abs` deterministically.
    /// @param[in] col0 Pointer to local column `c` at sub-panel start `r_begin`.
    /// @param[in] col1 Pointer to local column `c + 1` at `r_begin`.
    /// @param[in] col2 Pointer to local column `c + 2` at `r_begin`.
    /// @param[in] col3 Pointer to local column `c + 3` at `r_begin`.
    /// @param[in] v0 Vector weight for column `c`.
    /// @param[in] v1 Vector weight for column `c + 1`.
    /// @param[in] v2 Vector weight for column `c + 2`.
    /// @param[in] v3 Vector weight for column `c + 3`.
    /// @param[in,out] lsum Strictly lower matvec accumulator slice starting at global row `col_begin + r_begin`.
    /// @param[in,out] labs Strictly lower l1-norm accumulator slice starting at `col_begin + r_begin`.
    /// @param[in] len Number of contiguous rows in `[r_begin, r_end)`.
    /// @param[in] compute_b_inf True when updating `labs`.
    inline void accumulate_sym_4cols_simd(
        const double* col0,
        const double* col1,
        const double* col2,
        const double* col3,
        double v0,
        double v1,
        double v2,
        double v3,
        double* lsum,
        double* labs,
        std::size_t len,
        bool compute_b_inf
    ) noexcept
    {
        std::size_t idx = 0U;
#ifdef __AVX2__
        const __m256d vv0 = _mm256_set1_pd(v0);
        const __m256d vv1 = _mm256_set1_pd(v1);
        const __m256d vv2 = _mm256_set1_pd(v2);
        const __m256d vv3 = _mm256_set1_pd(v3);
        const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 4U <= len; idx += 4U)
        {
            const __m256d x0 = _mm256_loadu_pd(col0 + idx);
            const __m256d x1 = _mm256_loadu_pd(col1 + idx);
            const __m256d x2 = _mm256_loadu_pd(col2 + idx);
            const __m256d x3 = _mm256_loadu_pd(col3 + idx);
            __m256d s = _mm256_loadu_pd(lsum + idx);
#    if defined(__FMA__) || defined(_MSC_VER)
            s = _mm256_fmadd_pd(x0, vv0, s);
            s = _mm256_fmadd_pd(x1, vv1, s);
            s = _mm256_fmadd_pd(x2, vv2, s);
            s = _mm256_fmadd_pd(x3, vv3, s);
#    else
            s = _mm256_add_pd(s, _mm256_mul_pd(x0, vv0));
            s = _mm256_add_pd(s, _mm256_mul_pd(x1, vv1));
            s = _mm256_add_pd(s, _mm256_mul_pd(x2, vv2));
            s = _mm256_add_pd(s, _mm256_mul_pd(x3, vv3));
#    endif
            _mm256_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                __m256d a = _mm256_loadu_pd(labs + idx);
                a = _mm256_add_pd(a, _mm256_and_pd(x0, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x1, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x2, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x3, abs_mask));
                _mm256_storeu_pd(labs + idx, a);
            }
        }
#elif defined(_M_X64) || defined(__x86_64__)
        const __m128d vv0 = _mm_set1_pd(v0);
        const __m128d vv1 = _mm_set1_pd(v1);
        const __m128d vv2 = _mm_set1_pd(v2);
        const __m128d vv3 = _mm_set1_pd(v3);
        const __m128d abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 2U <= len; idx += 2U)
        {
            const __m128d x0 = _mm_loadu_pd(col0 + idx);
            const __m128d x1 = _mm_loadu_pd(col1 + idx);
            const __m128d x2 = _mm_loadu_pd(col2 + idx);
            const __m128d x3 = _mm_loadu_pd(col3 + idx);
            __m128d s = _mm_loadu_pd(lsum + idx);
            s = _mm_add_pd(s, _mm_mul_pd(x0, vv0));
            s = _mm_add_pd(s, _mm_mul_pd(x1, vv1));
            s = _mm_add_pd(s, _mm_mul_pd(x2, vv2));
            s = _mm_add_pd(s, _mm_mul_pd(x3, vv3));
            _mm_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                __m128d a = _mm_loadu_pd(labs + idx);
                a = _mm_add_pd(a, _mm_and_pd(x0, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x1, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x2, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x3, abs_mask));
                _mm_storeu_pd(labs + idx, a);
            }
        }
#endif
        for (; idx < len; ++idx)
        {
            const double x0 = col0[idx];
            const double x1 = col1[idx];
            const double x2 = col2[idx];
            const double x3 = col3[idx];
            double s = sym_scalar_fmadd(x0, v0, lsum[idx]);
            s = sym_scalar_fmadd(x1, v1, s);
            s = sym_scalar_fmadd(x2, v2, s);
            s = sym_scalar_fmadd(x3, v3, s);
            lsum[idx] = s;
            if (compute_b_inf)
            {
                labs[idx] = ((labs[idx] + std::abs(x0)) + std::abs(x1)) + (std::abs(x2) + std::abs(x3));
            }
        }
    }

    /// @brief Accumulates one lower-panel column into `lsum` and `labs` in ascending row order.
    /// @param[in] col Pointer to column base at `r_begin`.
    /// @param[in] v_col Vector weight for this column.
    /// @param[in,out] lsum Strictly lower matvec accumulator slice.
    /// @param[in,out] labs Strictly lower l1-norm accumulator slice.
    /// @param[in] len Number of rows in `[r_begin, r_end)`.
    /// @param[in] compute_b_inf True when updating `labs`.
    inline void accumulate_sym_1col_simd(
        const double* col, double v_col, double* lsum, double* labs, std::size_t len, bool compute_b_inf
    ) noexcept
    {
        std::size_t idx = 0U;
#ifdef __AVX2__
        const __m256d vv = _mm256_set1_pd(v_col);
        const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 4U <= len; idx += 4U)
        {
            const __m256d x = _mm256_loadu_pd(col + idx);
            __m256d s = _mm256_loadu_pd(lsum + idx);
#    if defined(__FMA__) || defined(_MSC_VER)
            s = _mm256_fmadd_pd(x, vv, s);
#    else
            s = _mm256_add_pd(s, _mm256_mul_pd(x, vv));
#    endif
            _mm256_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                const __m256d a = _mm256_add_pd(_mm256_loadu_pd(labs + idx), _mm256_and_pd(x, abs_mask));
                _mm256_storeu_pd(labs + idx, a);
            }
        }
#elif defined(_M_X64) || defined(__x86_64__)
        const __m128d vv = _mm_set1_pd(v_col);
        const __m128d abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 2U <= len; idx += 2U)
        {
            const __m128d x = _mm_loadu_pd(col + idx);
            const __m128d s = _mm_add_pd(_mm_loadu_pd(lsum + idx), _mm_mul_pd(x, vv));
            _mm_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                const __m128d a = _mm_add_pd(_mm_loadu_pd(labs + idx), _mm_and_pd(x, abs_mask));
                _mm_storeu_pd(labs + idx, a);
            }
        }
#endif
        for (; idx < len; ++idx)
        {
            const double x = col[idx];
            lsum[idx] = sym_scalar_fmadd(x, v_col, lsum[idx]);
            if (compute_b_inf)
            {
                labs[idx] += std::abs(x);
            }
        }
    }

    /// @brief Accumulates the rectangular strictly lower sub-panel across 256-row chunks deterministically.
    /// @param[in] k_panel Column-major lower-trapezoidal panel of shape `(rows_cur, cols_cur)`.
    /// @param[in] v_ptr Input vector data pointer.
    /// @param[in] col_begin Global starting row and column index of this panel.
    /// @param[in] rows_cur Panel height (`n - col_begin`).
    /// @param[in] cols_cur Panel width (`min(block_cols, rows_cur)`).
    /// @param[in] compute_b_inf True to update `labs_ptr`.
    /// @param[in,out] lsum_ptr Strictly lower row sum buffer of length `n`.
    /// @param[in,out] labs_ptr Strictly lower l1 row sum buffer (or nullptr when `!compute_b_inf`).
    inline void accumulate_sym_lower_rect_panel(
        const double* k_panel,
        const double* v_ptr,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        bool compute_b_inf,
        double* lsum_ptr,
        double* labs_ptr
    ) noexcept
    {
        if (rows_cur <= cols_cur)
        {
            return;
        }
        constexpr std::size_t k_row_chunk = 256U;
        const std::size_t rem_rows = rows_cur - cols_cur;
        const std::size_t n_chunks = 1U + ((rem_rows - 1U) / k_row_chunk);
        const auto n_chunks_s = static_cast<std::ptrdiff_t>(n_chunks);
        const bool use_parallel = ((rem_rows * cols_cur) >= 16384U) && (n_chunks > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
        for (std::ptrdiff_t chunk_idx = 0; chunk_idx < n_chunks_s; ++chunk_idx)
        {
            const std::size_t r_begin = cols_cur + (static_cast<std::size_t>(chunk_idx) * k_row_chunk);
            const std::size_t len = std::min(k_row_chunk, rows_cur - r_begin);
            double* const dst_sum = lsum_ptr + col_begin + r_begin;
            double* const dst_abs = compute_b_inf ? (labs_ptr + col_begin + r_begin) : nullptr;
            std::size_t c = 0U;
            for (; c + 4U <= cols_cur; c += 4U)
            {
                accumulate_sym_4cols_simd(
                    k_panel + (c * rows_cur) + r_begin, k_panel + ((c + 1U) * rows_cur) + r_begin,
                    k_panel + ((c + 2U) * rows_cur) + r_begin, k_panel + ((c + 3U) * rows_cur) + r_begin,
                    v_ptr[col_begin + c], v_ptr[col_begin + c + 1U], v_ptr[col_begin + c + 2U],
                    v_ptr[col_begin + c + 3U], dst_sum, dst_abs, len, compute_b_inf
                );
            }
            for (; c < cols_cur; ++c)
            {
                accumulate_sym_1col_simd(
                    k_panel + (c * rows_cur) + r_begin, v_ptr[col_begin + c], dst_sum, dst_abs, len, compute_b_inf
                );
            }
        }
    }

    /// @brief Accumulates the strictly lower slice of one column into transposed upper-triangle sums deterministically.
    /// @param[in] col_ptr Column entries starting at local row `c + 1`.
    /// @param[in] v_sub Vector entries starting at global index `col_begin + c + 1`.
    /// @param[in] len Number of strictly lower rows (`rows_cur - (c + 1)`).
    /// @param[in] compute_b_inf True to accumulate absolute values into `out_abs`.
    /// @param[out] out_sum Accumulated inner product `sum_k col_ptr[k] * v_sub[k]`.
    /// @param[out] out_abs Accumulated absolute sum `sum_k |col_ptr[k]|` (zero when `!compute_b_inf`).
    inline void accumulate_sym_upper_col(
        const double* col_ptr,
        const double* v_sub,
        std::size_t len,
        bool compute_b_inf,
        double& out_sum,
        double& out_abs
    ) noexcept
    {
        double u_sum = 0.0;
        if (!compute_b_inf)
        {
            for (std::size_t k = 0U; k < len; ++k)
            {
                u_sum += col_ptr[k] * v_sub[k];
            }
            out_sum = u_sum;
            out_abs = 0.0;
            return;
        }
        double u_abs = 0.0;
        for (std::size_t k = 0U; k < len; ++k)
        {
            const double entry = col_ptr[k];
            u_sum += entry * v_sub[k];
            u_abs += std::abs(entry);
        }
        out_sum = u_sum;
        out_abs = u_abs;
    }

    /// @brief Accumulates diagonal and transposed strictly lower (upper-triangle) contributions for one panel.
    /// @param[in] k_panel Column-major lower-trapezoidal panel of shape `(rows_cur, cols_cur)`.
    /// @param[in] v_ptr Input vector data pointer.
    /// @param[in] diag_ov_ptr Optional length-`n` diagonal kernel vector (or nullptr).
    /// @param[in] col_begin Global starting row and column index of this panel.
    /// @param[in] rows_cur Panel height (`n - col_begin`).
    /// @param[in] cols_cur Panel width (`min(block_cols, rows_cur)`).
    /// @param[in] diag_offset Noise variance plus factor jitter added to diagonals.
    /// @param[in] compute_b_inf True to update `uabs_ptr` and `dabs_ptr`.
    /// @param[in,out] usum_ptr Strictly upper row sum buffer of length `n`.
    /// @param[in,out] dterm_ptr Diagonal product buffer of length `n`.
    /// @param[in,out] uabs_ptr Strictly upper l1 row sum buffer (or nullptr when `!compute_b_inf`).
    /// @param[in,out] dabs_ptr Diagonal absolute value buffer (or nullptr when `!compute_b_inf`).
    inline void accumulate_sym_upper_diag_panel(
        const double* k_panel,
        const double* v_ptr,
        const double* diag_ov_ptr,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        double diag_offset,
        bool compute_b_inf,
        double* usum_ptr,
        double* dterm_ptr,
        double* uabs_ptr,
        double* dabs_ptr
    ) noexcept
    {
        const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
        const bool use_parallel = ((rows_cur * cols_cur) >= 16384U) && (cols_cur > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
        for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
        {
            const auto c = static_cast<std::size_t>(c_s);
            const std::size_t global_col = col_begin + c;
            const double* const col_ptr = k_panel + (c * rows_cur);
            const double diag_val = ((diag_ov_ptr != nullptr) ? diag_ov_ptr[global_col] : col_ptr[c]) + diag_offset;
            dterm_ptr[global_col] = diag_val * v_ptr[global_col];
            if (compute_b_inf)
            {
                dabs_ptr[global_col] = std::abs(diag_val);
            }
            double u_sum = 0.0;
            double u_abs = 0.0;
            accumulate_sym_upper_col(
                col_ptr + c + 1U, v_ptr + col_begin + c + 1U, rows_cur - (c + 1U), compute_b_inf, u_sum, u_abs
            );
            usum_ptr[global_col] = u_sum;
            if (compute_b_inf)
            {
                uabs_ptr[global_col] = u_abs;
            }
        }
    }

    /// @brief Accumulates symmetric lower-triangle, diagonal, and transposed-upper contributions from one panel.
    /// @details Processes strictly lower entries into `lower_sum` / `lower_abs` across disjoint row chunks and
    /// strictly upper (transposed) plus diagonal entries into `upper_sum` / `diag_term` across disjoint columns,
    /// guaranteeing bitwise-identical sums across any OpenMP thread count.
    /// @param[in] k_panel Column-major lower-trapezoidal panel of shape `(rows_cur, cols_cur)`.
    /// @param[in] col_begin Global starting row and column index of this panel (`rows_cur == n - col_begin`).
    /// @param[in] rows_cur Panel height (`n - col_begin`).
    /// @param[in] cols_cur Panel width (`min(block_cols, rows_cur)`).
    /// @param[in] diag_offset Observation noise variance plus factor jitter added to diagonal entries.
    /// @param[in] diag_override Optional length-`n` diagonal kernel vector (used by `Gpr`; empty for `DistanceGpr`).
    /// @param[in] v Input vector of length `n`.
    /// @param[in] compute_b_inf True to accumulate row l1 sums into `lower_abs`, `diag_abs`, `upper_abs`.
    /// @param[in,out] lower_sum Length-`n` strictly lower row sums updated deterministically.
    /// @param[in,out] upper_sum Length-`n` strictly upper row sums populated for `[col_begin, col_begin + cols_cur)`.
    /// @param[in,out] diag_term Length-`n` diagonal contributions populated for `[col_begin, col_begin + cols_cur)`.
    /// @param[in,out] lower_abs Length-`n` strictly lower row l1 sums (unused if `!compute_b_inf`).
    /// @param[in,out] upper_abs Length-`n` strictly upper row l1 sums (unused if `!compute_b_inf`).
    /// @param[in,out] diag_abs Length-`n` diagonal absolute entries (unused if `!compute_b_inf`).
    inline void accumulate_sym_lower_panel(
        const double* k_panel,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        double diag_offset,
        std::span<const double> diag_override,
        std::span<const double> v,
        bool compute_b_inf,
        std::span<double> lower_sum,
        std::span<double> upper_sum,
        std::span<double> diag_term,
        std::span<double> lower_abs,
        std::span<double> upper_abs,
        std::span<double> diag_abs
    ) noexcept
    {
        // Step A (corner): strictly lower entries within rows [1, min(cols_cur, rows_cur)).
        const std::size_t corner_rows = std::min(cols_cur, rows_cur);
        for (std::size_t c = 0U; c < cols_cur; ++c)
        {
            const double v_col = v[col_begin + c];
            const double* const col_ptr = k_panel + (c * rows_cur);
            for (std::size_t r = c + 1U; r < corner_rows; ++r)
            {
                const std::size_t g_row = col_begin + r;
                const double entry = col_ptr[r];
                lower_sum[g_row] = sym_scalar_fmadd(entry, v_col, lower_sum[g_row]);
                if (compute_b_inf)
                {
                    lower_abs[g_row] += std::abs(entry);
                }
            }
        }

        // Step A (rectangular): strictly lower entries below the square corner partitioned into fixed 256-row chunks.
        accumulate_sym_lower_rect_panel(
            k_panel, v.data(), col_begin, rows_cur, cols_cur, compute_b_inf, lower_sum.data(),
            compute_b_inf ? lower_abs.data() : nullptr
        );

        // Step B: diagonal + transposed strictly lower entries (contributing to row `global_col`'s upper triangle).
        accumulate_sym_upper_diag_panel(
            k_panel, v.data(), diag_override.empty() ? nullptr : diag_override.data(), col_begin, rows_cur, cols_cur,
            diag_offset, compute_b_inf, upper_sum.data(), diag_term.data(), compute_b_inf ? upper_abs.data() : nullptr,
            compute_b_inf ? diag_abs.data() : nullptr
        );
    }

    /// @brief Combines lower, diagonal, and upper accumulators into final `out_bv` and optional `||B||_inf`.
    /// @param[in] lower_sum Length-`n` strictly lower row sums.
    /// @param[in] diag_term Length-`n` diagonal products.
    /// @param[in] upper_sum Length-`n` strictly upper row sums.
    /// @param[in] lower_abs Length-`n` strictly lower l1 row sums.
    /// @param[in] diag_abs Length-`n` diagonal absolute entries.
    /// @param[in] upper_abs Length-`n` strictly upper l1 row sums.
    /// @param[out] out_bv Final matrix-vector product of length `n`.
    /// @param[out] row_abs Final row l1 sums (populated when `compute_b_inf`).
    /// @param[in] compute_b_inf True to compute and return `||B||_inf`.
    /// @return `||B||_inf` when `compute_b_inf` is true, otherwise `0.0`.
    [[nodiscard]] inline double combine_sym_matvec(
        std::span<const double> lower_sum,
        std::span<const double> diag_term,
        std::span<const double> upper_sum,
        std::span<const double> lower_abs,
        std::span<const double> diag_abs,
        std::span<const double> upper_abs,
        std::span<double> out_bv,
        std::span<double> row_abs,
        bool compute_b_inf
    ) noexcept
    {
        const std::size_t n = out_bv.size();
        for (std::size_t i = 0U; i < n; ++i)
        {
            out_bv[i] = (lower_sum[i] + diag_term[i]) + upper_sum[i];
        }
        if (!compute_b_inf)
        {
            return 0.0;
        }
        for (std::size_t i = 0U; i < n; ++i)
        {
            row_abs[i] = (lower_abs[i] + diag_abs[i]) + upper_abs[i];
        }
        return inf_norm(row_abs);
    }

    /// @brief Computes deterministic double-precision dot product a^T * b in ascending index order.
    /// @param[in] a First vector span of length n.
    /// @param[in] b Second vector span of length n.
    /// @return Inner product sum_{i=0}^{n-1} a[i] * b[i].
    [[nodiscard]] inline double dot_f64(std::span<const double> a, std::span<const double> b) noexcept
    {
        double acc = 0.0;
        const std::size_t n = a.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            acc += a[i] * b[i];
        }
        return acc;
    }

    /// @brief Computes deterministic double-precision Euclidean norm ||v||_2 in ascending index order.
    /// @param[in] v Input vector span.
    /// @return Euclidean norm sqrt(v^T * v).
    [[nodiscard]] inline double norm2_f64(std::span<const double> v) noexcept
    {
        const double max_abs = inf_norm(v);
        if (!std::isfinite(max_abs) || max_abs == 0.0)
        {
            return max_abs;
        }
        double sum_sq = 0.0;
        for (const double x : v)
        {
            const double scaled = x / max_abs;
            sum_sq += scaled * scaled;
        }
        return max_abs * std::sqrt(sum_sq);
    }

    /// @brief Computes scaled in-place vector update y <- y + alpha * x.
    /// @param[in] alpha Scalar multiplier.
    /// @param[in] x Direction vector of length n.
    /// @param[in,out] y Accumulator vector of length n updated in place.
    inline void axpy_f64(double alpha, std::span<const double> x, std::span<double> y) noexcept
    {
        const std::size_t n = y.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            y[i] += alpha * x[i];
        }
    }

    /// @brief Copies the lower triangle of a square column-major float matrix in parallel.
    /// @param[in] src Source float buffer.
    /// @param[in] src_stride Source column stride.
    /// @param[out] dst Destination float buffer.
    /// @param[in] dst_stride Destination column stride.
    /// @param[in] n Matrix dimension.
    inline void copy_lower_f32_parallel(
        const float* src, std::size_t src_stride, float* dst, std::size_t dst_stride, std::size_t n
    ) noexcept
    {
        const auto n_cols_s = static_cast<std::ptrdiff_t>(n);
        const bool use_parallel = (n >= 256U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            const float* const s_col = src + (col * src_stride);
            float* const d_col = dst + (col * dst_stride);
            for (std::size_t row = col; row < n; ++row)
            {
                d_col[row] = s_col[row];
            }
        }
    }

    /// @brief Populates scaled shifted lower triangle `D^{-1/2} B D^{-1/2} + delta I` in float.
    /// @param[in] backup_ptr Lower triangle backup pointer.
    /// @param[in] backup_stride Backup column stride.
    /// @param[out] k_ptr Output matrix pointer.
    /// @param[in] k_stride Output matrix column stride.
    /// @param[in] inv_d_sqrt Precomputed inverse square roots of diagonals.
    /// @param[in] n Matrix dimension.
    /// @param[in] delta Relative diagonal shift.
    /// @return True when all entries are finite, false on float overflow/non-finite entry.
    [[nodiscard]] inline bool fill_scaled_shifted_f32(
        const float* backup_ptr,
        std::size_t backup_stride,
        float* k_ptr,
        std::size_t k_stride,
        const double* inv_d_sqrt,
        std::size_t n,
        double delta
    ) noexcept
    {
        const auto n_cols_s = static_cast<std::ptrdiff_t>(n);
        const bool use_parallel = (n >= 256U);
        int scaled_bad = 0;
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(| : scaled_bad) if (use_parallel)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            const double inv_col = inv_d_sqrt[col];
            const float* const b_col = backup_ptr + (col * backup_stride);
            float* const out_col = k_ptr + (col * k_stride);
            out_col[col] = static_cast<float>(1.0 + delta);
            for (std::size_t row = col + 1U; row < n; ++row)
            {
                const auto scaled_entry =
                    static_cast<float>(static_cast<double>(b_col[row]) * inv_d_sqrt[row] * inv_col);
                if (!std::isfinite(scaled_entry))
                {
                    scaled_bad = 1;
                    break;
                }
                out_col[row] = scaled_entry;
            }
        }
        return scaled_bad == 0;
    }

    /// @brief Rescales lower-triangular factor rows by `D^{1/2}` in place.
    /// @param[in,out] k_ptr Lower-triangular factor pointer updated in place.
    /// @param[in] k_stride Factor column stride.
    /// @param[in] d_sqrt Precomputed diagonal square roots.
    /// @param[in] n Matrix dimension.
    /// @return True when all rescaled entries are finite and diagonals stay strictly positive.
    [[nodiscard]] inline bool rescale_lower_f32(
        float* k_ptr, std::size_t k_stride, const double* d_sqrt, std::size_t n
    ) noexcept
    {
        const auto n_cols_s = static_cast<std::ptrdiff_t>(n);
        const bool use_parallel = (n >= 256U);
        int rescale_bad = 0;
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(| : rescale_bad) if (use_parallel)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            float* const out_col = k_ptr + (col * k_stride);
            for (std::size_t row = col; row < n; ++row)
            {
                const auto rescaled = static_cast<float>(static_cast<double>(out_col[row]) * d_sqrt[row]);
                if (!std::isfinite(rescaled) || (row == col && !(rescaled > 0.0F)))
                {
                    rescale_bad = 1;
                    break;
                }
                out_col[row] = rescaled;
            }
        }
        return rescale_bad == 0;
    }

    /// @brief Populates unscaled diagonal shifted matrix `B + diag_bump * I` from backup in float.
    /// @param[in] backup_ptr Lower triangle backup pointer.
    /// @param[in] backup_stride Backup column stride.
    /// @param[out] k_ptr Output matrix pointer.
    /// @param[in] k_stride Output matrix column stride.
    /// @param[in] n Matrix dimension.
    /// @param[in] diag_bump Additive shift added to diagonal entries.
    /// @return True when all shifted diagonal entries are finite and strictly positive.
    [[nodiscard]] inline bool fill_direct_shifted_f32(
        const float* backup_ptr,
        std::size_t backup_stride,
        float* k_ptr,
        std::size_t k_stride,
        std::size_t n,
        double diag_bump
    ) noexcept
    {
        const auto n_cols_s = static_cast<std::ptrdiff_t>(n);
        const bool use_parallel = (n >= 256U);
        int direct_bad = 0;
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(| : direct_bad) if (use_parallel)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            const float* const b_col = backup_ptr + (col * backup_stride);
            float* const out_col = k_ptr + (col * k_stride);
            const auto shifted_diag = static_cast<float>(static_cast<double>(b_col[col]) + diag_bump);
            if (!std::isfinite(shifted_diag) || !(shifted_diag > 0.0F))
            {
                direct_bad = 1;
            }
            else
            {
                out_col[col] = shifted_diag;
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    out_col[row] = b_col[row];
                }
            }
        }
        return direct_bad == 0;
    }

    /// @brief Factors a float system matrix with diagonal scaling and a preconditioner-only shift when needed.
    /// @details Tries unshifted lower-triangular float Cholesky first using backup_mut as scratch. On failure,
    /// verifies positive finite diagonal entries, then attempts geometric relative shifts delta in
    /// {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0} applied to the diagonally scaled matrix
    /// D^{-1/2} B D^{-1/2} + delta I, rescaling rows back to L_eff = D^{1/2} L_hat so L_eff * L_eff^T approximates
    /// B + delta D. Falls back to unscaled relative shift delta * max_diag if rescaling overflows float.
    /// @param[in,out] k_mut Square n x n float system matrix lower triangle on entry, factor L on success.
    /// @param[out] backup_mut Preallocated n x n float backup buffer holding the lower triangle of B.
    /// @param[out] out_shift Adopted preconditioner-only diagonal shift (0.0 when unshifted succeeded).
    /// @return Empty expected on success, or CholeskyFailed / NonFiniteInput on unfactorizable diagonal or failure.
    [[nodiscard]] inline std::expected<void, GprError> factor_float_with_preconditioner_shift(
        MatrixMut<float> k_mut, MatrixMut<float> backup_mut, double& out_shift
    )
    {
        out_shift = 0.0;
        const std::size_t n = k_mut.rows();
        if (n == 0U || k_mut.data() == nullptr || backup_mut.data() == nullptr || !k_mut.is_square()
            || backup_mut.rows() != n || !backup_mut.is_square())
        {
            return std::unexpected(GprError::empty_input());
        }

        // Preserve lower triangle before attempting unshifted factorization.
        copy_lower_f32_parallel(k_mut.data(), k_mut.col_stride(), backup_mut.data(), backup_mut.col_stride(), n);

        if (auto direct = linalg::cholesky_lower_in_place(k_mut, CholeskyStage::Fit); direct.has_value())
        {
            out_shift = 0.0;
            return {};
        }

        std::vector<double> d_sqrt(n, 0.0);
        std::vector<double> inv_d_sqrt(n, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const float raw_diag = backup_mut(i, i);
            if (!std::isfinite(raw_diag))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            if (!(raw_diag > 0.0F))
            {
                return std::unexpected(GprError::cholesky_failed(0.0, n, CholeskyStage::Fit));
            }
            const auto d_i = static_cast<double>(raw_diag);
            d_sqrt[i] = std::sqrt(d_i);
            inv_d_sqrt[i] = 1.0 / d_sqrt[i];
            max_diag = std::max(max_diag, d_i);
        }

        static constexpr std::array<double, 7> preconditioner_shifts{1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0};
        for (const double delta : preconditioner_shifts)
        {
            // Attempt diagonally scaled shifted preconditioner D^{-1/2} B D^{-1/2} + delta I.
            const bool scaled_ok = fill_scaled_shifted_f32(
                backup_mut.data(), backup_mut.col_stride(), k_mut.data(), k_mut.col_stride(), inv_d_sqrt.data(), n,
                delta
            );

            bool need_unscaled_fallback = !scaled_ok;
            if (scaled_ok)
            {
                if (auto res = linalg::cholesky_lower_in_place(k_mut, CholeskyStage::Fit); res.has_value())
                {
                    if (rescale_lower_f32(k_mut.data(), k_mut.col_stride(), d_sqrt.data(), n))
                    {
                        out_shift = delta;
                        return {};
                    }
                    need_unscaled_fallback = true;
                }
            }

            // Fallback within the same shift level only when scaling or rescaling overflowed float.
            if (need_unscaled_fallback)
            {
                if (fill_direct_shifted_f32(
                        backup_mut.data(), backup_mut.col_stride(), k_mut.data(), k_mut.col_stride(), n,
                        delta * max_diag
                    ))
                {
                    if (auto res = linalg::cholesky_lower_in_place(k_mut, CholeskyStage::Fit); res.has_value())
                    {
                        out_shift = delta;
                        return {};
                    }
                }
            }
        }

        return std::unexpected(GprError::cholesky_failed(0.0, n, CholeskyStage::Fit));
    }

    /// @brief Applies the float Cholesky preconditioner L * L^T with infinity-norm scaling to prevent float overflow.
    /// @details Scales input r by 1 / ||r||_inf prior to float triangular substitution and rescales out_z by ||r||_inf.
    /// @param[in] l_f32 Lower-triangular float Cholesky factor view of dimension n x n.
    /// @param[in] r Input double-precision residual or Arnoldi vector of length n.
    /// @param[out] tmp_f32 Preallocated float scratch span of length n.
    /// @param[out] out_z Output double-precision preconditioned vector of length n.
    /// @return Empty expected on success, or GprError on non-finite input/output or solve failure.
    [[nodiscard]] inline std::expected<void, GprError> apply_scaled_f32_preconditioner(
        MatrixRef<float> l_f32, std::span<const double> r, std::span<float> tmp_f32, std::span<double> out_z
    )
    {
        const std::size_t n = r.size();
        const double scale = inf_norm(r);
        if (!std::isfinite(scale))
        {
            return std::unexpected(GprError::non_finite_kernel_value());
        }
        if (scale == 0.0)
        {
            std::ranges::fill(out_z, 0.0);
            return {};
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            tmp_f32[i] = static_cast<float>(r[i] / scale);
        }
        if (auto sv = linalg::solve_llt_in_place(l_f32, tmp_f32); !sv.has_value())
        {
            return sv;
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            const double val = static_cast<double>(tmp_f32[i]) * scale;
            if (!std::isfinite(val))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out_z[i] = val;
        }
        return {};
    }

    /// @brief Outcome of evaluating the scaled infinity-norm convergence criterion for Krylov refinement.
    struct KrylovResidualEvaluation
    {
        /// @brief Scaled relative residual ||r||_inf / (||B||_inf * ||w||_inf + ||b||_inf), or +Inf when invalid.
        double relative_residual = 0.0;
        /// @brief True iff all operands are finite, denominator > 0, and relative_residual < tol.
        bool converged = false;
    };

    /// @brief Evaluates backward-error convergence ||r||_inf / (b_inf * ||w||_inf + ||b||_inf) < tol.
    /// @details Rejects non-finite operands, negative operator norms, non-positive tolerances, and zero denominators
    /// even when r_inf == 0.0.
    /// @param[in] b_inf Matrix infinity norm ||B||_inf.
    /// @param[in] r_inf Residual infinity norm ||r||_inf.
    /// @param[in] w Candidate solution vector.
    /// @param[in] b_norm_inf Right-hand side infinity norm ||b||_inf.
    /// @param[in] tol Convergence tolerance strictly greater than zero.
    /// @return Evaluation containing relative_residual and converged verdict.
    [[nodiscard]] inline KrylovResidualEvaluation evaluate_krylov_residual(
        double b_inf, double r_inf, std::span<const double> w, double b_norm_inf, double tol
    ) noexcept
    {
        if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(tol) || tol <= 0.0 || !std::isfinite(r_inf)
            || !std::isfinite(b_norm_inf))
        {
            return {
                .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                .converged = false,
            };
        }
        const double denom = (b_inf * inf_norm(w)) + b_norm_inf;
        if (!std::isfinite(denom) || denom <= 0.0)
        {
            return {
                .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                .converged = false,
            };
        }
        const double rel = r_inf / denom;
        return {.relative_residual = rel, .converged = rel < tol};
    }

    /// @brief Refines alpha under MixedPrecision<ReevaluateKernel> using hybrid IR and restarted double FGMRES-IR.
    /// @details Runs stationary IR first when preconditioner_shift == 0.0, escalates to restarted double FGMRES-IR
    /// (checking positive definiteness z^T B z > 0 at each Krylov vector) on stagnation or nonzero shift, and
    /// delegates to ops.fallback(w) only if FGMRES-IR cannot reach tolerance within max_krylov_iterations.
    /// @tparam Ops Operations adapter providing rhs(), matvec_and_inf_norm(), apply_preconditioner(), fallback().
    /// @param[in,out] ops System adapter exposing exact blocked double matvecs, float preconditioning, and fallback.
    /// @param[in,out] w Initial iterate overwritten in place with the converged or fallback double weights.
    /// @param[in] preconditioner_shift Diagonal relative shift applied when building the float preconditioner.
    /// @return RefinementSummary describing convergence status, iteration counts, shift, and Krylov usage.
    template <typename Ops>
    [[nodiscard]] std::expected<RefinementSummary, GprError> refine_reevaluate_with_krylov(
        Ops& ops, std::span<double> w, double preconditioner_shift
    )
    {
        const std::span<const double> b = ops.rhs();
        const std::size_t n = b.size();
        if (w.empty() || b.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (w.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("refinement iterate length must match rhs length"));
        }

        const double tol = refinement_tolerance(n);
        const double b_norm_inf = inf_norm(b);

        std::vector<double> bv(n, 0.0);
        std::vector<double> resid(n, 0.0);
        std::vector<double> corr(n, 0.0);

        auto initial_norm = ops.matvec_and_inf_norm(w, bv, true);
        if (!initial_norm.has_value())
        {
            return std::unexpected(std::move(initial_norm).error());
        }
        const double b_inf = *initial_norm;
        for (std::size_t i = 0; i < n; ++i)
        {
            resid[i] = b[i] - bv[i];
        }

        double r_inf = inf_norm(resid);
        const KrylovResidualEvaluation init_eval = evaluate_krylov_residual(b_inf, r_inf, w, b_norm_inf, tol);
        double rel = init_eval.relative_residual;
        if (init_eval.converged)
        {
            return RefinementSummary{
                .status = RefinementStatus::Converged,
                .iterations = 0U,
                .final_relative_residual = rel,
                .preconditioner_shift = preconditioner_shift,
                .used_krylov = false,
            };
        }
        if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(b_norm_inf) || r_inf == 0.0)
        {
            std::vector<double>{}.swap(bv);
            std::vector<double>{}.swap(resid);
            std::vector<double>{}.swap(corr);
            if (auto fb = ops.fallback(w); !fb.has_value())
            {
                return std::unexpected(std::move(fb).error());
            }
            return RefinementSummary{
                .status = RefinementStatus::Stagnated,
                .iterations = 0U,
                .final_relative_residual = rel,
                .preconditioner_shift = preconditioner_shift,
                .used_krylov = false,
            };
        }

        std::vector<double> w_best(w.begin(), w.end());
        std::vector<double> r_best(resid.begin(), resid.end());
        double best_r_inf = std::isfinite(r_inf) ? r_inf : std::numeric_limits<double>::infinity();
        double best_rel = rel;
        std::size_t ir_iters = 0U;
        bool stagnated = false;

        // Phase 1: classic stationary iterative refinement when unshifted float Cholesky succeeded.
        if (preconditioner_shift == 0.0)
        {
            double prev_r_inf = r_inf;
            for (std::size_t step = 0; step < max_refinement_corrections; ++step)
            {
                if (auto pc = ops.apply_preconditioner(resid, corr); !pc.has_value())
                {
                    break;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    w[i] += corr[i];
                }
                ++ir_iters;

                auto norm_res = ops.matvec_and_inf_norm(w, bv, false);
                if (!norm_res.has_value())
                {
                    return std::unexpected(std::move(norm_res).error());
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    resid[i] = b[i] - bv[i];
                }
                r_inf = inf_norm(resid);
                const KrylovResidualEvaluation step_eval = evaluate_krylov_residual(b_inf, r_inf, w, b_norm_inf, tol);
                rel = step_eval.relative_residual;
                if (std::isfinite(r_inf) && r_inf < best_r_inf)
                {
                    best_r_inf = r_inf;
                    best_rel = rel;
                    std::ranges::copy(w, w_best.begin());
                    std::ranges::copy(resid, r_best.begin());
                }
                if (step_eval.converged)
                {
                    return RefinementSummary{
                        .status = RefinementStatus::Converged,
                        .iterations = ir_iters,
                        .final_relative_residual = rel,
                        .preconditioner_shift = 0.0,
                        .used_krylov = false,
                    };
                }

                const bool non_finite = !std::isfinite(r_inf) || !std::isfinite(prev_r_inf);
                const double ratio = (!non_finite && (prev_r_inf > 0.0)) ? (r_inf / prev_r_inf) : 0.0;
                if (non_finite || !std::isfinite(ratio) || ratio > refinement_slow_contraction_ratio || r_inf == 0.0)
                {
                    break;
                }
                prev_r_inf = r_inf;
            }
            // Start Krylov refinement from the best iterate seen during Phase 1.
            std::ranges::copy(w_best, w.begin());
            std::ranges::copy(r_best, resid.begin());
            r_inf = best_r_inf;
            rel = best_rel;
        }

        // Phase 2: restarted double-precision FGMRES-IR using one-column-per-vector storage (8*n bytes max alloc).
        const std::size_t restart_m = std::min(krylov_restart_dim, n);
        std::vector<std::vector<double>> basis_v(restart_m + 1U, std::vector<double>(n, 0.0));
        std::vector<std::vector<double>> basis_z(restart_m, std::vector<double>(n, 0.0));
        std::vector<double> hess_h((restart_m + 1U) * restart_m, 0.0);
        std::vector<double> cs(restart_m, 0.0);
        std::vector<double> sn(restart_m, 0.0);
        std::vector<double> g_vec(restart_m + 1U, 0.0);
        std::vector<double> eta(restart_m, 0.0);
        std::vector<double> u(n, 0.0);

        auto h_at = [&hess_h, stride = restart_m + 1U](std::size_t row, std::size_t col) -> double&
        {
            return hess_h[(col * stride) + row];
        };

        std::size_t krylov_iters = 0U;
        bool indefinite_detected = false;
        std::size_t cycle_stagnation = 0U;
        double prev_cycle_beta = norm2_f64(resid);

        while (krylov_iters < max_krylov_iterations)
        {
            const double beta = norm2_f64(resid);
            if (!std::isfinite(beta))
            {
                stagnated = true;
                break;
            }
            if (beta == 0.0)
            {
                const KrylovResidualEvaluation zero_eval = evaluate_krylov_residual(b_inf, 0.0, w, b_norm_inf, tol);
                if (zero_eval.converged)
                {
                    return RefinementSummary{
                        .status = RefinementStatus::Converged,
                        .iterations = ir_iters + krylov_iters,
                        .final_relative_residual = zero_eval.relative_residual,
                        .preconditioner_shift = preconditioner_shift,
                        .used_krylov = true,
                    };
                }
                stagnated = true;
                break;
            }

            std::ranges::fill(hess_h, 0.0);
            std::ranges::fill(cs, 0.0);
            std::ranges::fill(sn, 0.0);
            std::ranges::fill(g_vec, 0.0);
            g_vec[0] = beta;

            for (std::size_t i = 0; i < n; ++i)
            {
                basis_v[0][i] = resid[i] / beta;
            }

            std::size_t k_sub = 0U;
            for (std::size_t j = 0; j < restart_m && krylov_iters < max_krylov_iterations; ++j)
            {
                if (auto pc = ops.apply_preconditioner(basis_v[j], basis_z[j]); !pc.has_value())
                {
                    stagnated = true;
                    break;
                }
                if (auto mv = ops.matvec_and_inf_norm(basis_z[j], u, false); !mv.has_value())
                {
                    return std::unexpected(std::move(mv).error());
                }

                // Check SPD Rayleigh quotient z^T B z > 0 before admitting this direction.
                const double zz = dot_f64(basis_z[j], basis_z[j]);
                const double zbz = dot_f64(basis_z[j], u);
                if (!std::isfinite(zbz) || (zz > 0.0 && zbz <= 0.0))
                {
                    indefinite_detected = true;
                    break;
                }

                // Two-pass Modified Gram-Schmidt for orthogonality across severe condition numbers.
                for (std::size_t i = 0; i <= j; ++i)
                {
                    const double hij = dot_f64(u, basis_v[i]);
                    h_at(i, j) += hij;
                    axpy_f64(-hij, basis_v[i], u);
                }
                for (std::size_t i = 0; i <= j; ++i)
                {
                    const double corr_hij = dot_f64(u, basis_v[i]);
                    h_at(i, j) += corr_hij;
                    axpy_f64(-corr_hij, basis_v[i], u);
                }

                const double h_next = norm2_f64(u);
                h_at(j + 1U, j) = h_next;
                if (h_next > 0.0 && std::isfinite(h_next))
                {
                    for (std::size_t row = 0; row < n; ++row)
                    {
                        basis_v[j + 1U][row] = u[row] / h_next;
                    }
                }

                for (std::size_t i = 0; i < j; ++i)
                {
                    const double h0 = h_at(i, j);
                    const double h1 = h_at(i + 1U, j);
                    h_at(i, j) = (cs[i] * h0) + (sn[i] * h1);
                    h_at(i + 1U, j) = (-sn[i] * h0) + (cs[i] * h1);
                }
                const double diag_val = h_at(j, j);
                const double sub_val = h_at(j + 1U, j);
                const double radius = std::hypot(diag_val, sub_val);
                if (!(radius > 0.0) || !std::isfinite(radius))
                {
                    if (!std::isfinite(radius))
                    {
                        stagnated = true;
                    }
                    break;
                }
                cs[j] = diag_val / radius;
                sn[j] = sub_val / radius;
                h_at(j, j) = radius;
                h_at(j + 1U, j) = 0.0;
                const double gj = g_vec[j];
                g_vec[j] = cs[j] * gj;
                g_vec[j + 1U] = -sn[j] * gj;

                k_sub = j + 1U;
                ++krylov_iters;

                const double denom_est = (b_inf * inf_norm(w)) + b_norm_inf;
                const double est_res = std::abs(g_vec[j + 1U]);
                if (h_next == 0.0 || !std::isfinite(h_next) || (denom_est > 0.0 && est_res <= tol * denom_est))
                {
                    break;
                }
            }

            if (indefinite_detected || stagnated || k_sub == 0U)
            {
                break;
            }

            // Back-substitute upper triangular H(0..k_sub-1, 0..k_sub-1) * eta = g_vec(0..k_sub-1).
            bool bad_tri = false;
            for (std::size_t rev = k_sub; rev > 0U; --rev)
            {
                const std::size_t row = rev - 1U;
                double sum = g_vec[row];
                for (std::size_t col = row + 1U; col < k_sub; ++col)
                {
                    sum -= h_at(row, col) * eta[col];
                }
                const double diag = h_at(row, row);
                if (diag == 0.0 || !std::isfinite(diag))
                {
                    bad_tri = true;
                    break;
                }
                eta[row] = sum / diag;
                if (!std::isfinite(eta[row]))
                {
                    bad_tri = true;
                    break;
                }
            }
            if (bad_tri)
            {
                stagnated = true;
                break;
            }

            for (std::size_t col = 0; col < k_sub; ++col)
            {
                axpy_f64(eta[col], basis_z[col], w);
            }

            if (auto mv = ops.matvec_and_inf_norm(w, bv, false); !mv.has_value())
            {
                return std::unexpected(std::move(mv).error());
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                resid[i] = b[i] - bv[i];
            }
            r_inf = inf_norm(resid);
            const KrylovResidualEvaluation cycle_eval = evaluate_krylov_residual(b_inf, r_inf, w, b_norm_inf, tol);
            rel = cycle_eval.relative_residual;
            if (cycle_eval.converged)
            {
                return RefinementSummary{
                    .status = RefinementStatus::Converged,
                    .iterations = ir_iters + krylov_iters,
                    .final_relative_residual = rel,
                    .preconditioner_shift = preconditioner_shift,
                    .used_krylov = true,
                };
            }

            const double new_beta = norm2_f64(resid);
            if (!std::isfinite(new_beta) || (prev_cycle_beta > 0.0 && new_beta >= 0.99 * prev_cycle_beta))
            {
                ++cycle_stagnation;
                if (cycle_stagnation >= refinement_stagnation_steps)
                {
                    stagnated = true;
                    break;
                }
            }
            else
            {
                cycle_stagnation = 0U;
            }
            prev_cycle_beta = new_beta;
        }

        // Release Krylov bases before allocating double-precision fallback buffers.
        std::vector<std::vector<double>>{}.swap(basis_v);
        std::vector<std::vector<double>>{}.swap(basis_z);
        std::vector<double>{}.swap(hess_h);
        std::vector<double>{}.swap(u);
        std::vector<double>{}.swap(bv);
        std::vector<double>{}.swap(resid);
        std::vector<double>{}.swap(corr);

        if (auto fb = ops.fallback(w); !fb.has_value())
        {
            return std::unexpected(std::move(fb).error());
        }
        return RefinementSummary{
            .status = (stagnated || indefinite_detected) ? RefinementStatus::Stagnated
                                                         : RefinementStatus::MaxCorrectionsReached,
            .iterations = ir_iters + krylov_iters,
            .final_relative_residual = rel,
            .preconditioner_shift = preconditioner_shift,
            .used_krylov = krylov_iters > 0U,
        };
    }

}  // namespace cxxgpr::detail
