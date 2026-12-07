// SPDX-License-Identifier: Apache-2.0
/// @file mixed_refine.hpp
/// @brief Scaled float RFP Cholesky solves, blocked double symmetric matvecs, and Krylov-free IR.
/// @details Internal numerical helpers shared by the coordinate and supplied-distance engines to refine
/// double-precision iterates from a float RFP Cholesky factor and fall back immediately to direct double
/// RFP Cholesky when factorization fails or residual contraction stalls.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"

/// @brief Internal Krylov-free mixed-precision refinement helpers.
namespace cxxgpr::detail
{

    /// @brief Residual contraction ratio above which ReevaluateKernel IR bails out immediately to double RFP fallback.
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
    /// @param[in] col1 Pointer to local column `c + 1` at sub-panel start `r_begin`.
    /// @param[in] col2 Pointer to local column `c + 2` at sub-panel start `r_begin`.
    /// @param[in] col3 Pointer to local column `c + 3` at sub-panel start `r_begin`.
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

        accumulate_sym_lower_rect_panel(
            k_panel, v.data(), col_begin, rows_cur, cols_cur, compute_b_inf, lower_sum.data(),
            compute_b_inf ? lower_abs.data() : nullptr
        );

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

    /// @brief Applies the float RFP Cholesky preconditioner L * L^T with infinity-norm scaling to prevent float
    /// overflow.
    /// @details Scales input r by 1 / ||r||_inf prior to float RFP triangular substitution and rescales out_z by
    /// ||r||_inf.
    /// @param[in] l_f32 Normal lower RFP float Cholesky factor view of order n.
    /// @param[in] r Input double-precision residual vector of length n.
    /// @param[out] tmp_f32 Preallocated float scratch span of length n.
    /// @param[out] out_z Output double-precision solved vector of length n.
    /// @return Empty expected on success, or GprError on non-finite input/output or solve failure.
    [[nodiscard]] inline std::expected<void, GprError> apply_scaled_f32_preconditioner(
        RfpRef<float> l_f32, std::span<const double> r, std::span<float> tmp_f32, std::span<double> out_z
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
        if (auto sv =
                linalg::rfp::rfp_solve_llt_in_place(l_f32, tmp_f32, linalg::detail::FactorValidation::AlreadyValidated);
            !sv.has_value())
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

    /// @brief Outcome of evaluating the scaled infinity-norm convergence criterion for stationary refinement.
    struct StationaryResidualEvaluation
    {
        /// @brief Scaled relative residual ||r||_inf / (||B||_inf * ||w||_inf + ||b||_inf), or +Inf when invalid.
        double relative_residual = 0.0;
        /// @brief True iff all operands are finite, denominator > 0, and relative_residual < tol.
        bool converged = false;
    };

    /// @brief Evaluates backward-error convergence ||r||_inf / (b_inf * ||w||_inf + ||b||_inf) < tol.
    /// @param[in] b_inf Matrix infinity norm ||B||_inf.
    /// @param[in] r_inf Residual infinity norm ||r||_inf.
    /// @param[in] w Candidate solution vector.
    /// @param[in] b_norm_inf Right-hand side infinity norm ||b||_inf.
    /// @param[in] tol Convergence tolerance strictly greater than zero.
    /// @return Evaluation containing relative_residual and converged verdict.
    [[nodiscard]] inline StationaryResidualEvaluation evaluate_stationary_residual(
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

    /// @brief Refines alpha under MixedPrecision<ReevaluateKernel> using Krylov-free stationary IR and early bailout.
    /// @details Runs up to max_refinement_corrections stationary steps using scaled float RFP triangular solves
    /// against exact blocked double matvecs. Immediately frees refinement scratch and invokes ops.fallback(w)
    /// (direct double RFP Cholesky) upon slow contraction (`r_inf / prev_r_inf > 0.25`), non-finite residuals,
    /// solve failure, or exhaustion of max_refinement_corrections.
    /// @tparam Ops Adapter exposing rhs(), matvec_and_inf_norm(), apply_preconditioner(), fallback().
    /// @param[in,out] ops Linear system adapter in double and float RFP precisions.
    /// @param[in,out] w Initial iterate overwritten in place with refined or direct double RFP fallback weights.
    /// @return RefinementSummary recording status (Converged, Stagnated, or MaxCorrectionsReached) and steps.
    template <typename Ops>
    [[nodiscard]] std::expected<RefinementSummary, GprError> refine_reevaluate_stationary(Ops& ops, std::span<double> w)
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
        const StationaryResidualEvaluation init_eval = evaluate_stationary_residual(b_inf, r_inf, w, b_norm_inf, tol);
        double rel = init_eval.relative_residual;
        if (init_eval.converged)
        {
            return RefinementSummary{
                .status = RefinementStatus::Converged,
                .iterations = 0U,
                .final_relative_residual = rel,
            };
        }

        auto run_fallback = [&](RefinementStatus status,
                                std::size_t iters) -> std::expected<RefinementSummary, GprError>
        {
            std::vector<double>{}.swap(bv);
            std::vector<double>{}.swap(resid);
            std::vector<double>{}.swap(corr);
            if (auto fb = ops.fallback(w); !fb.has_value())
            {
                return std::unexpected(std::move(fb).error());
            }
            return RefinementSummary{
                .status = status,
                .iterations = iters,
                .final_relative_residual = rel,
            };
        };

        if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(b_norm_inf) || r_inf == 0.0)
        {
            return run_fallback(RefinementStatus::Stagnated, 0U);
        }

        std::size_t ir_iters = 0U;
        double prev_r_inf = r_inf;
        for (std::size_t step = 0; step < max_refinement_corrections; ++step)
        {
            if (auto pc = ops.apply_preconditioner(resid, corr); !pc.has_value())
            {
                return run_fallback(RefinementStatus::Stagnated, ir_iters);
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
            const StationaryResidualEvaluation step_eval =
                evaluate_stationary_residual(b_inf, r_inf, w, b_norm_inf, tol);
            rel = step_eval.relative_residual;
            if (step_eval.converged)
            {
                return RefinementSummary{
                    .status = RefinementStatus::Converged,
                    .iterations = ir_iters,
                    .final_relative_residual = rel,
                };
            }

            const bool non_finite = !std::isfinite(r_inf) || !std::isfinite(prev_r_inf);
            const double ratio = (!non_finite && (prev_r_inf > 0.0)) ? (r_inf / prev_r_inf) : 0.0;
            if (non_finite || !std::isfinite(ratio) || ratio > refinement_slow_contraction_ratio || r_inf == 0.0)
            {
                return run_fallback(RefinementStatus::Stagnated, ir_iters);
            }
            prev_r_inf = r_inf;
        }

        return run_fallback(RefinementStatus::MaxCorrectionsReached, ir_iters);
    }

    /// @brief Stages pre-factorization `A_f64` into `l_f32` and returns `max_i A_ii` for fallback variance scaling.
    /// @param[in] a_f64 Pre-Cholesky RFP double system matrix `A = K + (noise + j) I`.
    /// @param[out] l_f32 Single-precision RFP buffer receiving truncated `A_f32` before factoring `a_f64`.
    /// @return Maximum finite positive diagonal entry of `A`, or `1.0` when all diagonals are non-positive.
    [[nodiscard]] inline double stage_a_f32_from_f64(RfpRef<double> a_f64, RfpMut<float> l_f32) noexcept
    {
        const std::size_t n = a_f64.order();
        const std::span<const double> src = a_f64.as_span();
        float* const dst = l_f32.data();
        for (std::size_t idx = 0U; idx < src.size(); ++idx)
        {
            const auto val = static_cast<float>(src[idx]);
            dst[idx] = std::isfinite(val) ? val : 0.0F;
        }
        double max_diag_a = 0.0;
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double d = a_f64(i, i);
            if (std::isfinite(d) && d > max_diag_a)
            {
                max_diag_a = d;
            }
        }
        return (max_diag_a > 0.0) ? max_diag_a : 1.0;
    }

    /// @brief Refreshes the predictive-variance `l_f32` RFP factor after a direct double RFP fallback solve.
    /// @details Uses truncated `L_f64` when well-conditioned (`min_diag / max_diag >= 1e-3`). Otherwise frees
    /// `a_f64` first and factors the staged `A_f32` with jittered RFP retries so posterior variance/sampling solves
    /// stay positive-definite and bounded in float.
    /// @param[in,out] a_f64 Factored double RFP `L_f64` buffer (released if stabilized float refactorization runs).
    /// @param[in] max_diag_a Maximum diagonal of unfactored `A_f64` captured via `stage_a_f32_from_f64()`.
    /// @param[in,out] l_f32 Staged `A_f32` RFP buffer overwritten in place with the consistent `float` factor.
    inline void refresh_f32_rfp_from_fallback(std::vector<double>& a_f64, double max_diag_a, RfpMut<float> l_f32)
    {
        const std::size_t n = l_f32.order();
        const RfpRef<double> l_f64_ref(a_f64.data(), n);
        double min_diag_l = std::numeric_limits<double>::infinity();
        double max_diag_l = 0.0;
        bool diag_ok = (n > 0U);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double d = l_f64_ref(i, i);
            if (!std::isfinite(d) || !(d > 0.0))
            {
                diag_ok = false;
                break;
            }
            min_diag_l = std::min(min_diag_l, d);
            max_diag_l = std::max(max_diag_l, d);
        }

        if (diag_ok && max_diag_l > 0.0 && min_diag_l >= (max_diag_l * 1e-3))
        {
            float* const dst = l_f32.data();
            for (std::size_t idx = 0U; idx < a_f64.size(); ++idx)
            {
                const auto val = static_cast<float>(a_f64[idx]);
                dst[idx] = std::isfinite(val) ? val : 0.0F;
            }
            for (std::size_t i = 0U; i < n; ++i)
            {
                const auto diag = static_cast<float>(l_f64_ref(i, i));
                l_f32(i, i) = (std::isfinite(diag) && diag > 0.0F) ? diag : std::numeric_limits<float>::min();
            }
            return;
        }

        // Keep fallback snapshot in case jitter retries still fail on pathological inputs, after freeing a_f64.
        std::vector<double>{}.swap(a_f64);
        const std::size_t rfp_len = l_f32.size();
        const double init_j = std::max(1e-5 * max_diag_a, 1e-6);
        const double max_j = std::max(max_diag_a * static_cast<double>(std::max<std::size_t>(n, 1U)), 1.0);
        const auto jit_policy = JitterPolicy::adaptive(init_j, 10.0, 12U, max_j);
        if (jit_policy.has_value())
        {
            std::vector<float> backup_f32(rfp_len, 0.0F);
            (void)linalg::rfp::rfp_cholesky_with_jitter_retries_only(
                l_f32, RfpMut<float>(backup_f32.data(), n), *jit_policy, CholeskyStage::Fit
            );
        }
        for (std::size_t i = 0U; i < n; ++i)
        {
            const float diag = l_f32(i, i);
            if (!std::isfinite(diag) || !(diag > 0.0F))
            {
                l_f32(i, i) = std::numeric_limits<float>::min();
            }
        }
    }

}  // namespace cxxgpr::detail
