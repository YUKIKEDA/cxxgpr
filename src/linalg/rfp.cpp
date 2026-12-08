// SPDX-License-Identifier: Apache-2.0
/// @file rfp.cpp
/// @brief Implementations and explicit instantiations of normal lower RFP linear algebra routines.
/// @details Implements dense <-> RFP conversion, Cholesky factorization with hysteresis jitter, triangular solves,
/// in-place inverse-Gram W = alpha * alpha^T - A^-1 without n x n scratch, LOO diagonal inversion, deterministic
/// symmetric Frobenius inner products, RFP SYMV, and float-to-double promoted residuals.

#include "linalg/rfp.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "linalg/blas_backend.hpp"
#include "linalg/eigen_map.hpp"

namespace cxxgpr::linalg::rfp
{

    namespace
    {

        /// @brief Selects the tiered OpenMP thread count for RFP routines of order `n`.
        /// @param[in] n Matrix order.
        /// @param[in] min_n Minimum order required to use more than one thread.
        /// @return Thread count to request (`1` below `min_n`, at most `4` below 384, at most `8` below 768, full team
        /// at
        /// `>= 768`).
        [[nodiscard]] inline std::size_t rfp_openmp_threads(std::size_t n, std::size_t min_n) noexcept
        {
            const std::size_t max_t = cxxgpr::linalg::openmp_max_threads();
            if (max_t <= 1U || n < min_n)
            {
                return 1U;
            }
            if (n < 384U)
            {
                return std::min<std::size_t>(max_t, 4U);
            }
            if (n < 768U)
            {
                return std::min<std::size_t>(max_t, 8U);
            }
            return max_t;
        }

        /// @brief Validates non-emptiness and RFP scalar count overflow on an RFP view.
        /// @tparam ViewT `RfpView<T>` or `RfpMut<T>`.
        /// @param[in] view RFP matrix view to validate.
        /// @return `rfp_size(order)` on success, or `EmptyInput` / `SizeOverflow`.
        template <typename ViewT> [[nodiscard]] std::expected<std::size_t, GprError> validate_rfp_view(ViewT view)
        {
            if (view.is_empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return checked_rfp_size(view.order());
        }

        /// @brief Validates all diagonal entries `L_ii` of an RFP Cholesky factor are finite and strictly positive.
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP factor view of non-zero order.
        /// @return Empty expected on success, or `NonPositiveDefiniteMatrix` on non-positive/non-finite pivot.
        template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> require_positive_diag(RfpView<T> l)
        {
            const auto blk = rfp_blocks(l);
            for (std::size_t j = 0U; j < blk.n1; ++j)
            {
                const T d = blk.a11[(j * blk.lda) + j];
                if (!std::isfinite(d) || !(d > T{0}))
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            for (std::size_t j = 0U; j < blk.k; ++j)
            {
                const T d = blk.t22[(j * blk.lda) + j];
                if (!std::isfinite(d) || !(d > T{0}))
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            return {};
        }

        /// @brief Validates an RFP Cholesky factor view (`validate_rfp_view`, optional `rfp_require_finite`, and
        /// `require_positive_diag`).
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP factor view.
        /// @param[in] validation Whether full-buffer finiteness check is requested.
        /// @return Empty expected on success, or `GprError`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_factor(
            RfpView<T> l, linalg::detail::FactorValidation validation
        )
        {
            if (const auto sz = validate_rfp_view(l); !sz.has_value())
            {
                return std::unexpected(sz.error());
            }
            if (validation == linalg::detail::FactorValidation::Check)
            {
                if (const auto fin = rfp_require_finite(l); !fin.has_value())
                {
                    return fin;
                }
                return require_positive_diag(l);
            }
            return {};
        }

        /// @brief Validates both RFP factor `l` and dense right-hand side `rhs` prior to in-place solve.
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP factor view.
        /// @param[in] rhs Mutable dense right-hand side matrix view.
        /// @param[in] validation Whether factor finiteness scan is required.
        /// @return Empty expected on success, or `GprError`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_solve_matrix(
            RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
        )
        {
            if (const auto l_ok = validate_rfp_factor(l, validation); !l_ok.has_value())
            {
                return l_ok;
            }
            if (const auto rhs_ok = linalg::detail::validate_matrix_view(rhs, false); !rhs_ok.has_value())
            {
                return rhs_ok;
            }
            if (rhs.rows() != l.order())
            {
                return std::unexpected(
                    GprError::length_mismatch("right-hand side row count must match factor dimension")
                );
            }
            return linalg::detail::require_matrix_finite(linalg::detail::as_ref(rhs));
        }

        /// @brief Validates both RFP factor `l` and vector right-hand side `rhs` prior to in-place solve.
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP factor view.
        /// @param[in] rhs Mutable right-hand side span.
        /// @param[in] validation Whether factor finiteness scan is required.
        /// @return Empty expected on success, or `GprError`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_solve_vec(
            RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
        )
        {
            if (const auto l_ok = validate_rfp_factor(l, validation); !l_ok.has_value())
            {
                return l_ok;
            }
            if (rhs.empty() || rhs.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (rhs.size() != l.order())
            {
                return std::unexpected(GprError::length_mismatch("right-hand side length must match factor order"));
            }
            return linalg::detail::require_span_finite(std::span<const T>(rhs));
        }

        /// @brief Executes raw in-place RFP Cholesky decomposition (`DPFTRF` / `SPFTRF` equivalent).
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in,out] a Validated RFP matrix overwritten in place with `L`.
        /// @return Zero on success, 1-based failing column index on non-SPD failure, or `size_t::max()` on overflow.
        template <KernelScalarConcept T> [[nodiscard]] std::size_t run_rfp_cholesky_raw(RfpMut<T> a) noexcept
        {
            return cxxgpr::detail::blas_rfp_cholesky_in_place(a.order(), a.data());
        }

        /// @brief Raw forward solve `L * rhs = b` on validated RFP `L` and matrix `rhs`.
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP Cholesky factor.
        /// @param[in,out] rhs Matrix updated in place.
        template <KernelScalarConcept T> void run_rfp_solve_lower_matrix(RfpView<T> l, MatrixMut<T> rhs) noexcept
        {
            const auto blk = rfp_blocks(l);
            const std::size_t nrhs = rhs.cols();
            const std::size_t ldx = rhs.col_stride();
            T* const x1 = rhs.data();
            if (nrhs == 1U)
            {
                cxxgpr::detail::blas_trsv_lower(false, false, blk.n1, blk.a11, blk.lda, x1);
                if (blk.k > 0U)
                {
                    T* const x2 = x1 + blk.n1;
                    cxxgpr::detail::blas_gemv(false, blk.k, blk.n1, T{-1}, blk.a21, blk.lda, x1, T{1}, x2);
                    cxxgpr::detail::blas_trsv_upper(true, false, blk.k, blk.t22, blk.lda, x2);
                }
                return;
            }
            cxxgpr::detail::blas_trsm_lower(false, false, false, blk.n1, nrhs, T{1}, blk.a11, blk.lda, x1, ldx);
            if (blk.k > 0U)
            {
                T* const x2 = x1 + blk.n1;
                cxxgpr::detail::blas_gemm(
                    false, false, blk.k, nrhs, blk.n1, T{-1}, blk.a21, blk.lda, x1, ldx, T{1}, x2, ldx
                );
                cxxgpr::detail::blas_trsm_upper(false, true, false, blk.k, nrhs, T{1}, blk.t22, blk.lda, x2, ldx);
            }
        }

        /// @brief Raw backward solve `L^T * rhs = b` on validated RFP `L` and matrix `rhs`.
        /// @tparam T Scalar type (`double` or `float`).
        /// @param[in] l Read-only RFP Cholesky factor.
        /// @param[in,out] rhs Matrix updated in place.
        template <KernelScalarConcept T>
        void run_rfp_solve_lower_transpose_matrix(RfpView<T> l, MatrixMut<T> rhs) noexcept
        {
            const auto blk = rfp_blocks(l);
            const std::size_t nrhs = rhs.cols();
            const std::size_t ldx = rhs.col_stride();
            T* const x1 = rhs.data();
            if (nrhs == 1U)
            {
                if (blk.k > 0U)
                {
                    T* const x2 = x1 + blk.n1;
                    cxxgpr::detail::blas_trsv_upper(false, false, blk.k, blk.t22, blk.lda, x2);
                    cxxgpr::detail::blas_gemv(true, blk.k, blk.n1, T{-1}, blk.a21, blk.lda, x2, T{1}, x1);
                }
                cxxgpr::detail::blas_trsv_lower(true, false, blk.n1, blk.a11, blk.lda, x1);
                return;
            }
            if (blk.k > 0U)
            {
                T* const x2 = x1 + blk.n1;
                cxxgpr::detail::blas_trsm_upper(false, false, false, blk.k, nrhs, T{1}, blk.t22, blk.lda, x2, ldx);
                cxxgpr::detail::blas_gemm(
                    true, false, blk.n1, nrhs, blk.k, T{-1}, blk.a21, blk.lda, x2, ldx, T{1}, x1, ldx
                );
            }
            cxxgpr::detail::blas_trsm_lower(false, true, false, blk.n1, nrhs, T{1}, blk.a11, blk.lda, x1, ldx);
        }

        /// @brief Evaluates infinity norm `max_i |values[i]|`, propagating NaN immediately.
        /// @param[in] values Contiguous double span.
        /// @return Maximum absolute element or 0.0 when empty.
        [[nodiscard]] double span_inf_norm(std::span<const double> values) noexcept
        {
            double max_abs = 0.0;
            for (const double v : values)
            {
                const double av = std::abs(v);
                if (std::isnan(av))
                {
                    return av;
                }
                max_abs = std::max(av, max_abs);
            }
            return max_abs;
        }

        /// @brief Computes `a * b + c` in binary64 matching active AVX2/AVX-512 FMA contraction.
        /// @param[in] a First factor.
        /// @param[in] b Second factor.
        /// @param[in] c Addend.
        /// @return `a * b + c`.
        [[nodiscard]] inline double rfp_fmadd_f64(double a, double b, double c) noexcept
        {
#if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) && (defined(__FMA__) || defined(_MSC_VER))
            return std::fma(a, b, c);
#else
            return c + (a * b);
#endif
        }

        /// @brief Accumulates `4` contiguous float rows across columns `[col_begin, col_end)` in promoted binary64.
        /// @param[in] base Base pointer to start of column 0 (row offset `row0` added internally).
        /// @param[in] lda Column stride in floats.
        /// @param[in] col_begin Inclusive starting column index.
        /// @param[in] col_end Exclusive ending column index.
        /// @param[in] row0 Starting row offset within each column (`4` contiguous rows).
        /// @param[in] alpha_cols Weight vector aligned to column indexing (`alpha_cols[col]`).
        /// @param[in,out] row_abs_4 Per-row absolute sum accumulators (length 4).
        /// @param[in,out] row_sum_4 Per-row dot-product accumulators (length 4).
        inline void accumulate_contiguous_4rows_by_cols(
            const float* base,
            std::size_t lda,
            std::size_t col_begin,
            std::size_t col_end,
            std::size_t row0,
            const double* alpha_cols,
            double* row_abs_4,
            double* row_sum_4
        ) noexcept
        {
            if (col_begin >= col_end)
            {
                return;
            }
#ifdef __AVX2__
            const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
            __m256d rabs = _mm256_setzero_pd();
            __m256d rsum = _mm256_setzero_pd();
            for (std::size_t col = col_begin; col < col_end; ++col)
            {
                const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(base + (col * lda) + row0));
                const __m256d va = _mm256_set1_pd(alpha_cols[col]);
                rabs = _mm256_add_pd(rabs, _mm256_and_pd(x, abs_mask));
#    if defined(__FMA__) || defined(_MSC_VER)
                rsum = _mm256_fmadd_pd(x, va, rsum);
#    else
                rsum = _mm256_add_pd(rsum, _mm256_mul_pd(x, va));
#    endif
            }
            alignas(32) std::array<double, 4U> abs_arr{};
            alignas(32) std::array<double, 4U> sum_arr{};
            _mm256_storeu_pd(abs_arr.data(), rabs);
            _mm256_storeu_pd(sum_arr.data(), rsum);
            for (std::size_t a = 0U; a < 4U; ++a)
            {
                row_abs_4[a] += abs_arr[a];
                row_sum_4[a] += sum_arr[a];
            }
#else
            for (std::size_t a = 0U; a < 4U; ++a)
            {
                double abs_acc = 0.0;
                double sum_acc = 0.0;
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    const auto v = static_cast<double>(base[(col * lda) + row0 + a]);
                    abs_acc += std::abs(v);
                    sum_acc = rfp_fmadd_f64(v, alpha_cols[col], sum_acc);
                }
                row_abs_4[a] += abs_acc;
                row_sum_4[a] += sum_acc;
            }
#endif
        }

        /// @brief Accumulates promoted binary64 dot product and l1 sum over one contiguous float segment.
        /// @param[in] seg Float vector segment of length `len`.
        /// @param[in] alpha Binary64 multiplier segment of length `len`.
        /// @param[in] len Number of elements in the segment.
        /// @param[in,out] abs_acc Accumulated sum of `|seg[c]|`.
        /// @param[in,out] sum_acc Accumulated sum of `seg[c] * alpha[c]`.
        inline void accumulate_contiguous_row_dot_promoted(
            const float* seg, const double* alpha, std::size_t len, double& abs_acc, double& sum_acc
        ) noexcept
        {
#ifdef __AVX2__
            const std::size_t vec_end = len & ~std::size_t{3U};
            if (vec_end > 0U)
            {
                const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
                __m256d rabs = _mm256_setzero_pd();
                __m256d rsum = _mm256_setzero_pd();
                for (std::size_t c = 0U; c < vec_end; c += 4U)
                {
                    const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(seg + c));
                    const __m256d va = _mm256_loadu_pd(alpha + c);
                    rabs = _mm256_add_pd(rabs, _mm256_and_pd(x, abs_mask));
#    if defined(__FMA__) || defined(_MSC_VER)
                    rsum = _mm256_fmadd_pd(x, va, rsum);
#    else
                    rsum = _mm256_add_pd(rsum, _mm256_mul_pd(x, va));
#    endif
                }
                alignas(32) std::array<double, 4U> abs_arr{};
                alignas(32) std::array<double, 4U> sum_arr{};
                _mm256_storeu_pd(abs_arr.data(), rabs);
                _mm256_storeu_pd(sum_arr.data(), rsum);
                abs_acc += (abs_arr[0] + abs_arr[1]) + (abs_arr[2] + abs_arr[3]);
                sum_acc += (sum_arr[0] + sum_arr[1]) + (sum_arr[2] + sum_arr[3]);
            }
            const std::size_t tail = len - vec_end;
            for (std::size_t t = 0U; t < tail; ++t)
            {
                const auto v = static_cast<double>(seg[vec_end + t]);
                abs_acc += std::abs(v);
                sum_acc = rfp_fmadd_f64(v, alpha[vec_end + t], sum_acc);
            }
#else
            for (std::size_t c = 0U; c < len; ++c)
            {
                const auto v = static_cast<double>(seg[c]);
                abs_acc += std::abs(v);
                sum_acc = rfp_fmadd_f64(v, alpha[c], sum_acc);
            }
#endif
        }

        /// @brief Computes promoted `residual` and `row_abs_scratch` for row block `[r0, min(r0 + 4, n1))` in A11/A21.
        /// @tparam BlocksT Split RFP block pointer struct type.
        /// @param[in] blk Split RFP block pointers over `a_f32`.
        /// @param[in] n Matrix order (`n1 + k`).
        /// @param[in] r0 Starting row index in `[0, n1)`.
        /// @param[in] alpha Double iterate vector of length `n`.
        /// @param[in] y Double RHS target vector of length `n`.
        /// @param[out] residual Output binary64 residual vector of length `n`.
        /// @param[out] row_abs_scratch Output binary64 row l1 norm scratch of length `n`.
        template <typename BlocksT>
        inline void eval_promoted_lower_row_block(
            const BlocksT& blk,
            std::size_t n,
            std::size_t r0,
            const double* alpha,
            const double* y,
            double* residual,
            double* row_abs_scratch
        ) noexcept
        {
            if (r0 >= blk.n1)
            {
                return;
            }
            const std::size_t rm = std::min<std::size_t>(4U, blk.n1 - r0);
            std::array<double, 4U> row_abs{};
            std::array<double, 4U> row_sum{};

            if (rm == 4U)
            {
                accumulate_contiguous_4rows_by_cols(
                    blk.a11, blk.lda, 0U, r0, r0, alpha, row_abs.data(), row_sum.data()
                );
            }
            else
            {
                for (std::size_t a = 0U; a < rm; ++a)
                {
                    const std::size_t row = r0 + a;
                    for (std::size_t col = 0U; col < r0; ++col)
                    {
                        const auto v = static_cast<double>(blk.a11[(col * blk.lda) + row]);
                        row_abs[a] += std::abs(v);
                        row_sum[a] = rfp_fmadd_f64(v, alpha[col], row_sum[a]);
                    }
                }
            }

            const std::size_t diag_end = r0 + rm;
            for (std::size_t a = 0U; a < rm; ++a)
            {
                const std::size_t row = r0 + a;
                for (std::size_t b = 0U; b < rm; ++b)
                {
                    const std::size_t col = r0 + b;
                    const std::size_t lo = std::min(row, col);
                    const std::size_t hi = std::max(row, col);
                    const auto v = static_cast<double>(blk.a11[(lo * blk.lda) + hi]);
                    row_abs[a] += std::abs(v);
                    row_sum[a] = rfp_fmadd_f64(v, alpha[col], row_sum[a]);
                }
                if (diag_end < n)
                {
                    accumulate_contiguous_row_dot_promoted(
                        blk.a11 + (row * blk.lda) + diag_end, alpha + diag_end, n - diag_end, row_abs[a], row_sum[a]
                    );
                }
                row_abs_scratch[row] = row_abs[a];
                residual[row] = y[row] - row_sum[a];
            }
        }

        /// @brief Computes promoted `residual` and `row_abs_scratch` for row block `[r2_0, min(r2_0 + 4, k))` in T22.
        /// @tparam BlocksT Split RFP block pointer struct type.
        /// @param[in] blk Split RFP block pointers over `a_f32`.
        /// @param[in] r2_0 Starting row offset inside `T22` (`[0, k)`).
        /// @param[in] alpha Double iterate vector of length `n`.
        /// @param[in] y Double RHS target vector of length `n`.
        /// @param[out] residual Output binary64 residual vector of length `n`.
        /// @param[out] row_abs_scratch Output binary64 row l1 norm scratch of length `n`.
        template <typename BlocksT>
        inline void eval_promoted_upper_row_block(
            const BlocksT& blk,
            std::size_t r2_0,
            const double* alpha,
            const double* y,
            double* residual,
            double* row_abs_scratch
        ) noexcept
        {
            if (r2_0 >= blk.k)
            {
                return;
            }
            const std::size_t rm = std::min<std::size_t>(4U, blk.k - r2_0);
            std::array<double, 4U> row_abs{};
            std::array<double, 4U> row_sum{};

            if (rm == 4U)
            {
                accumulate_contiguous_4rows_by_cols(
                    blk.a21, blk.lda, 0U, blk.n1, r2_0, alpha, row_abs.data(), row_sum.data()
                );
            }
            else
            {
                for (std::size_t a = 0U; a < rm; ++a)
                {
                    const std::size_t r2 = r2_0 + a;
                    for (std::size_t col = 0U; col < blk.n1; ++col)
                    {
                        const auto v = static_cast<double>(blk.a21[(col * blk.lda) + r2]);
                        row_abs[a] += std::abs(v);
                        row_sum[a] = rfp_fmadd_f64(v, alpha[col], row_sum[a]);
                    }
                }
            }

            for (std::size_t a = 0U; a < rm; ++a)
            {
                const std::size_t r2 = r2_0 + a;
                accumulate_contiguous_row_dot_promoted(
                    blk.t22 + (r2 * blk.lda), alpha + blk.n1, r2_0, row_abs[a], row_sum[a]
                );
                for (std::size_t b = 0U; b < rm; ++b)
                {
                    const std::size_t c2 = r2_0 + b;
                    const std::size_t lo = std::min(r2, c2);
                    const std::size_t hi = std::max(r2, c2);
                    const auto v = static_cast<double>(blk.t22[(hi * blk.lda) + lo]);
                    row_abs[a] += std::abs(v);
                    row_sum[a] = rfp_fmadd_f64(v, alpha[blk.n1 + c2], row_sum[a]);
                }
            }

            const std::size_t tail_begin = r2_0 + rm;
            if (rm == 4U)
            {
                accumulate_contiguous_4rows_by_cols(
                    blk.t22, blk.lda, tail_begin, blk.k, r2_0, alpha + blk.n1, row_abs.data(), row_sum.data()
                );
            }
            else
            {
                for (std::size_t a = 0U; a < rm; ++a)
                {
                    const std::size_t r2 = r2_0 + a;
                    for (std::size_t c2 = tail_begin; c2 < blk.k; ++c2)
                    {
                        const auto v = static_cast<double>(blk.t22[(c2 * blk.lda) + r2]);
                        row_abs[a] += std::abs(v);
                        row_sum[a] = rfp_fmadd_f64(v, alpha[blk.n1 + c2], row_sum[a]);
                    }
                }
            }

            for (std::size_t a = 0U; a < rm; ++a)
            {
                const std::size_t row = blk.n1 + r2_0 + a;
                row_abs_scratch[row] = row_abs[a];
                residual[row] = y[row] - row_sum[a];
            }
        }

    }  // namespace

    /// @brief Packs the lower triangle of a dense column-major matrix into normal lower RFP storage.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] dense Read-only column-major `n x n` dense matrix view.
    /// @param[out] rfp Mutable normal lower RFP destination view.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T> std::expected<void, GprError> dense_lower_to_rfp(MatrixRef<T> dense, RfpMut<T> rfp)
    {
        if (const auto d_ok = linalg::detail::validate_matrix_view(dense, true); !d_ok.has_value())
        {
            return d_ok;
        }
        if (const auto r_ok = validate_rfp_view(rfp); !r_ok.has_value())
        {
            return std::unexpected(r_ok.error());
        }
        if (dense.rows() != rfp.order())
        {
            return std::unexpected(GprError::length_mismatch("dense and RFP matrix orders must match"));
        }
        const std::size_t n = rfp.order();
        const auto blk = rfp_blocks(rfp);
        const auto n1_s = static_cast<std::ptrdiff_t>(blk.n1);
        const auto k_s = static_cast<std::ptrdiff_t>(blk.k);
        // Copy A11+A21 directly down columns and transpose A22's lower triangle into upper T22 rows.
#ifdef _OPENMP
        const std::size_t nt = rfp_openmp_threads(n, 512U);
#    pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt))
        {
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < n1_s; ++c)
            {
                const auto col = static_cast<std::size_t>(c);
                const T* const src = &dense(col, col);
                T* const dst = blk.a11 + (col * blk.lda) + col;
                std::copy_n(src, n - col, dst);
            }
#    pragma omp for schedule(static)
            for (std::ptrdiff_t r = 0; r < k_s; ++r)
            {
                const auto r2 = static_cast<std::size_t>(r);
                T* const dst = blk.t22 + (r2 * blk.lda);
                for (std::size_t c2 = 0U; c2 <= r2; ++c2)
                {
                    dst[c2] = dense(blk.n1 + r2, blk.n1 + c2);
                }
            }
        }
#else
        (void)n1_s;
        (void)k_s;
        for (std::size_t col = 0U; col < blk.n1; ++col)
        {
            std::copy_n(&dense(col, col), n - col, blk.a11 + (col * blk.lda) + col);
        }
        for (std::size_t r2 = 0U; r2 < blk.k; ++r2)
        {
            T* const dst = blk.t22 + (r2 * blk.lda);
            for (std::size_t c2 = 0U; c2 <= r2; ++c2)
            {
                dst[c2] = dense(blk.n1 + r2, blk.n1 + c2);
            }
        }
#endif
        return {};
    }

    /// @brief Unpacks a normal lower RFP buffer into the lower triangle of a dense column-major matrix and zeros the
    /// strictly upper triangle.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] rfp Read-only normal lower RFP source view.
    /// @param[out] dense Mutable column-major `n x n` destination view.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_to_dense_lower(RfpView<T> rfp, MatrixMut<T> dense)
    {
        if (const auto r_ok = validate_rfp_view(rfp); !r_ok.has_value())
        {
            return std::unexpected(r_ok.error());
        }
        if (const auto d_ok = linalg::detail::validate_matrix_view(dense, true); !d_ok.has_value())
        {
            return d_ok;
        }
        if (dense.rows() != rfp.order())
        {
            return std::unexpected(GprError::length_mismatch("dense and RFP matrix orders must match"));
        }
        const std::size_t n = rfp.order();
        const auto blk = rfp_blocks(rfp);
        const auto n1_s = static_cast<std::ptrdiff_t>(blk.n1);
        const auto k_s = static_cast<std::ptrdiff_t>(blk.k);
#ifdef _OPENMP
        const std::size_t nt = rfp_openmp_threads(n, 512U);
#    pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt))
        {
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < n1_s; ++c)
            {
                const auto col = static_cast<std::size_t>(c);
                T* const d_col = dense.col(col).data();
                std::fill_n(d_col, col, T{0});
                std::copy_n(blk.a11 + (col * blk.lda) + col, n - col, d_col + col);
            }
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < k_s; ++c)
            {
                const auto c2 = static_cast<std::size_t>(c);
                const std::size_t col = blk.n1 + c2;
                T* const d_col = dense.col(col).data();
                std::fill_n(d_col, col, T{0});
                for (std::size_t r2 = c2; r2 < blk.k; ++r2)
                {
                    d_col[blk.n1 + r2] = blk.t22[(r2 * blk.lda) + c2];
                }
            }
        }
#else
        (void)n1_s;
        (void)k_s;
        for (std::size_t col = 0U; col < blk.n1; ++col)
        {
            T* const d_col = dense.col(col).data();
            std::fill_n(d_col, col, T{0});
            std::copy_n(blk.a11 + (col * blk.lda) + col, n - col, d_col + col);
        }
        for (std::size_t c2 = 0U; c2 < blk.k; ++c2)
        {
            const std::size_t col = blk.n1 + c2;
            T* const d_col = dense.col(col).data();
            std::fill_n(d_col, col, T{0});
            for (std::size_t r2 = c2; r2 < blk.k; ++r2)
            {
                d_col[blk.n1 + r2] = blk.t22[(r2 * blk.lda) + c2];
            }
        }
#endif
        return {};
    }

    /// @brief Validates that every scalar in an RFP buffer is finite (`!isnan && !isinf`).
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a Read-only RFP view.
    /// @return Empty expected on success, or `NonFiniteInput` / `EmptyInput` / `SizeOverflow`.
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_require_finite(RfpView<T> a)
    {
        const auto sz = validate_rfp_view(a);
        if (!sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        const std::size_t total = *sz;
#ifdef _OPENMP
        if (total >= 262144U && cxxgpr::linalg::openmp_max_threads() > 1U)
        {
            std::atomic<bool> all_ok{true};
#    pragma omp parallel shared(a, total, all_ok)
            {
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                const auto nthreads = static_cast<std::size_t>(omp_get_num_threads());
                const std::size_t begin = (total * tid) / nthreads;
                const std::size_t end = (total * (tid + 1U)) / nthreads;
                if (begin < end && all_ok.load(std::memory_order_relaxed))
                {
                    if (!linalg::detail::all_finite_contiguous(a.data() + begin, end - begin))
                    {
                        all_ok.store(false, std::memory_order_relaxed);
                    }
                }
            }
            if (!all_ok.load(std::memory_order_relaxed))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }
#endif
        if (!linalg::detail::all_finite_contiguous(a.data(), total))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        return {};
    }

    /// @brief Copies all packed scalars between two matching-order RFP views (no-op when aliasing).
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] src Source RFP view.
    /// @param[out] dst Destination RFP view.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_copy(RfpView<T> src, RfpMut<T> dst)
    {
        const auto s_ok = validate_rfp_view(src);
        if (!s_ok.has_value())
        {
            return std::unexpected(s_ok.error());
        }
        const auto d_ok = validate_rfp_view(dst);
        if (!d_ok.has_value())
        {
            return std::unexpected(d_ok.error());
        }
        if (src.order() != dst.order())
        {
            return std::unexpected(GprError::length_mismatch("RFP copy source and destination orders must match"));
        }
        if (src.data() == dst.data())
        {
            return {};
        }
        const std::size_t total = *s_ok;
#ifdef _OPENMP
        if (total >= 262144U && cxxgpr::linalg::openmp_max_threads() > 1U)
        {
#    pragma omp parallel shared(src, dst, total)
            {
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                const auto nthreads = static_cast<std::size_t>(omp_get_num_threads());
                const std::size_t begin = (total * tid) / nthreads;
                const std::size_t end = (total * (tid + 1U)) / nthreads;
                if (begin < end)
                {
                    std::copy_n(src.data() + begin, end - begin, dst.data() + begin);
                }
            }
            return {};
        }
#endif
        std::copy_n(src.data(), total, dst.data());
        return {};
    }

    /// @brief Adds a finite scalar shift `delta` to every diagonal entry of an RFP matrix in place.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix view.
    /// @param[in] delta Finite scalar shift added to diagonal entries.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_add_to_diag(RfpMut<T> a, T delta)
    {
        if (const auto sz = validate_rfp_view(a); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (!std::isfinite(delta))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        const auto blk = rfp_blocks(a);
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            blk.a11[(j * blk.lda) + j] += delta;
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            blk.t22[(j * blk.lda) + j] += delta;
        }
        return {};
    }

    /// @brief Computes `log det(L L^T) = 2 * sum_i log(L_ii)` from an RFP factor using Neumaier summation.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in] validation Whether full-buffer finiteness check is required.
    /// @return Log-determinant value on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<double, GprError> rfp_log_det_from_l(RfpView<T> l, linalg::detail::FactorValidation validation)
    {
        if (const auto sz = validate_rfp_view(l); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (validation == linalg::detail::FactorValidation::Check)
        {
            if (const auto fin = rfp_require_finite(l); !fin.has_value())
            {
                return std::unexpected(fin.error());
            }
        }
        const auto blk = rfp_blocks(l);
        double sum = 0.0;
        double comp = 0.0;
        // Compensate rounding loss when summing large log-diagonal vectors.
        auto neumaier_add = [&](double term) noexcept
        {
            const double t = sum + term;
            if (std::abs(sum) >= std::abs(term))
            {
                comp += (sum - t) + term;
            }
            else
            {
                comp += (term - t) + sum;
            }
            sum = t;
        };
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            const T d = blk.a11[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            neumaier_add(2.0 * std::log(static_cast<double>(d)));
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            const T d = blk.t22[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            neumaier_add(2.0 * std::log(static_cast<double>(d)));
        }
        return sum + comp;
    }

    /// @brief Computes deterministic symmetric Frobenius inner product `sum_{i,j} A_ij * B_ij` in binary64.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a First symmetric RFP matrix view.
    /// @param[in] b Second symmetric RFP matrix view.
    /// @param[out] col_partials Preallocated per-column partial buffer of length `n` preserving thread determinism.
    /// @return Frobenius inner product `tr(A B)` in double precision.
    template <KernelScalarConcept T>
    double rfp_frobenius(RfpView<T> a, RfpView<T> b, std::span<double> col_partials) noexcept
    {
        if (a.is_empty() || b.is_empty() || a.order() != b.order())
        {
            return 0.0;
        }
        const std::size_t n = a.order();
        const auto ba = rfp_blocks(a);
        const auto bb = rfp_blocks(b);
        // Each column sums diagonal plus 2x strictly off-diagonal inner products in deterministic ascending index
        // order.
        auto col_contribution = [&](std::size_t col) noexcept -> double
        {
            if (col < ba.n1)
            {
                const T* const ca = ba.a11 + (col * ba.lda) + col;
                const T* const cb = bb.a11 + (col * bb.lda) + col;
                const double diag = static_cast<double>(ca[0]) * static_cast<double>(cb[0]);
                const double off =
                    (n - col > 1U) ? cxxgpr::detail::dot_promoted_f64(ca + 1U, cb + 1U, n - col - 1U) : 0.0;
                return diag + (2.0 * off);
            }
            const std::size_t r2 = col - ba.n1;
            const T* const ta = ba.t22 + (r2 * ba.lda);
            const T* const tb = bb.t22 + (r2 * bb.lda);
            const double off = (r2 > 0U) ? cxxgpr::detail::dot_promoted_f64(ta, tb, r2) : 0.0;
            const double diag = static_cast<double>(ta[r2]) * static_cast<double>(tb[r2]);
            return diag + (2.0 * off);
        };

        const std::size_t nt = rfp_openmp_threads(n, 384U);
        if (col_partials.size() >= n && nt > 1U)
        {
            const auto n_s = static_cast<std::ptrdiff_t>(n);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) num_threads(static_cast<int>(nt))
#endif
            for (std::ptrdiff_t c = 0; c < n_s; ++c)
            {
                const auto col = static_cast<std::size_t>(c);
                col_partials[col] = col_contribution(col);
            }
            double total = 0.0;
            for (std::size_t c = 0U; c < n; ++c)
            {
                total += col_partials[c];
            }
            return total;
        }
        double total = 0.0;
        for (std::size_t c = 0U; c < n; ++c)
        {
            total += col_contribution(c);
        }
        return total;
    }

    /// @brief Computes `y <- alpha * A * x + beta * y` for a symmetric matrix stored in normal lower RFP layout.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a Symmetric RFP matrix view.
    /// @param[in] alpha Multiplier for `A * x`.
    /// @param[in] x Contiguous input vector.
    /// @param[in] beta Multiplier for `y`.
    /// @param[in,out] y Contiguous output vector.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_symv(RfpView<T> a, T alpha, std::span<const T> x, T beta, std::span<T> y)
    {
        if (const auto sz = validate_rfp_view(a); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (x.empty() || y.empty() || x.data() == nullptr || y.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = a.order();
        if (x.size() != n || y.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("vector lengths must match RFP order"));
        }
        if (x.data() == y.data())
        {
            return std::unexpected(GprError::invalid_config("rfp_symv input x and output y must not alias"));
        }
        if (!std::isfinite(alpha) || !std::isfinite(beta))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        if (const auto fin_a = rfp_require_finite(a); !fin_a.has_value())
        {
            return fin_a;
        }
        if (const auto fin_x = linalg::detail::require_span_finite(x); !fin_x.has_value())
        {
            return fin_x;
        }
        if (beta != T{0})
        {
            if (const auto fin_y = linalg::detail::require_span_finite(std::span<const T>(y)); !fin_y.has_value())
            {
                return fin_y;
            }
        }

        if (beta == T{0})
        {
            std::fill_n(y.data(), n, T{0});
        }
        else if (beta != T{1})
        {
            for (std::size_t i = 0U; i < n; ++i)
            {
                y[i] *= beta;
            }
        }
        if (alpha == T{0})
        {
            return {};
        }

        const auto blk = rfp_blocks(a);
        for (std::size_t col = 0U; col < blk.n1; ++col)
        {
            const T* const a_col = blk.a11 + (col * blk.lda);
            const T ax = alpha * x[col];
            y[col] += a_col[col] * ax;
            T acc = T{0};
            for (std::size_t row = col + 1U; row < n; ++row)
            {
                const T v = a_col[row];
                y[row] += v * ax;
                acc += v * x[row];
            }
            y[col] += alpha * acc;
        }
        for (std::size_t r2 = 0U; r2 < blk.k; ++r2)
        {
            const std::size_t row = blk.n1 + r2;
            const T* const t_col = blk.t22 + (r2 * blk.lda);
            const T ax = alpha * x[row];
            T acc = T{0};
            for (std::size_t c2 = 0U; c2 < r2; ++c2)
            {
                const T v = t_col[c2];
                y[blk.n1 + c2] += v * ax;
                acc += v * x[blk.n1 + c2];
            }
            y[row] += (alpha * acc) + (t_col[r2] * ax);
        }
        return {};
    }

    /// @brief Accumulates `y - K_f32 * alpha` in promoted binary64 FMA precision and returns `||K_f32||_inf`.
    /// @param[in] a_f32 Symmetric float32 matrix in normal lower RFP layout.
    /// @param[in] alpha Current binary64 solution iterate.
    /// @param[in] y Binary64 right-hand side target vector.
    /// @param[out] residual Binary64 residual vector `y - K_f32 * alpha`.
    /// @param[out] row_abs_scratch Scratch vector of length `n` accumulating row absolute sums.
    /// @param[out] sum_scratch Scratch vector of length `n` accumulating promoted matrix-vector product.
    /// @return Infinity norm `||K_f32||_inf` on success, or `GprError`.
    std::expected<double, GprError> rfp_promoted_residual_into(
        RfpView<float> a_f32,
        std::span<const double> alpha,
        std::span<const double> y,
        std::span<double> residual,
        std::span<double> row_abs_scratch,
        std::span<double> sum_scratch
    )
    {
        if (y.empty() || alpha.empty() || residual.empty() || a_f32.is_empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const auto sz = checked_rfp_size(a_f32.order());
        if (!sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        const std::size_t n = y.size();
        if (a_f32.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP matrix order must match y length"));
        }
        if (auto ok = cxxgpr::require_count(alpha.size(), n, "alpha"); !ok.has_value())
        {
            return std::unexpected(std::move(ok).error());
        }
        if (auto ok = cxxgpr::require_count(residual.size(), n, "residual"); !ok.has_value())
        {
            return std::unexpected(std::move(ok).error());
        }
        if (row_abs_scratch.size() < n || sum_scratch.size() < n)
        {
            return std::unexpected(GprError::workspace_too_small());
        }

        (void)sum_scratch;
        const auto blk = rfp_blocks(a_f32);
        const std::size_t nb1 = (blk.n1 + 3U) / 4U;
        const std::size_t nb2 = (blk.k + 3U) / 4U;
        const auto total_blocks = static_cast<std::ptrdiff_t>(nb1 + nb2);
        const std::size_t nt = rfp_openmp_threads(n, 256U);

        const double* const alpha_ptr = alpha.data();
        const double* const y_ptr = y.data();
        double* const res_ptr = residual.data();
        double* const abs_ptr = row_abs_scratch.data();

#ifdef _OPENMP
#    pragma omp parallel for schedule(dynamic, 1) if (nt > 1U) num_threads(static_cast<int>(nt))
#else
        (void)nt;
#endif
        for (std::ptrdiff_t bi = 0; bi < total_blocks; ++bi)
        {
            const auto idx = static_cast<std::size_t>(bi);
            if (idx < nb1)
            {
                eval_promoted_lower_row_block(blk, n, idx * 4U, alpha_ptr, y_ptr, res_ptr, abs_ptr);
            }
            else
            {
                eval_promoted_upper_row_block(blk, (idx - nb1) * 4U, alpha_ptr, y_ptr, res_ptr, abs_ptr);
            }
        }
        return span_inf_norm(row_abs_scratch.first(n));
    }

    /// @brief Attempts non-throwing in-place RFP Cholesky factorization without modifying `GprError` on SPD failure.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix overwritten with `L` on success.
    /// @return True if SPD and factored, false if non-SPD or non-positive diagonal, or `GprError` on invalid input.
    template <KernelScalarConcept T> std::expected<bool, GprError> rfp_try_cholesky_in_place(RfpMut<T> a)
    {
        if (const auto sz = validate_rfp_view(a); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (const auto fin = rfp_require_finite(a.as_ref()); !fin.has_value())
        {
            return std::unexpected(fin.error());
        }
        const std::size_t fail = run_rfp_cholesky_raw(a);
        if (fail != 0U)
        {
            return false;
        }
        const auto blk = rfp_blocks(a);
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            const T d = blk.a11[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return false;
            }
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            const T d = blk.t22[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return false;
            }
        }
        return true;
    }

    /// @brief Factors an RFP matrix in place and fails with `CholeskyFailed` if not strictly positive definite.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix overwritten with `L` on success.
    /// @param[in] stage Context stage attached to error diagnostics.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_cholesky_in_place(RfpMut<T> a, CholeskyStage stage)
    {
        auto ok = rfp_try_cholesky_in_place(a);
        if (!ok.has_value())
        {
            return std::unexpected(std::move(ok).error());
        }
        if (!*ok)
        {
            return std::unexpected(GprError::cholesky_failed(0.0, a.order(), stage));
        }
        return {};
    }

    /// @brief Factors an RFP matrix in place, retrying with escalating diagonal jitter using `backup` on failure.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix overwritten with `L` on success.
    /// @param[out] backup Preallocated same-order RFP backup buffer used across retries.
    /// @param[in] policy Adaptive jitter policy defining the retry schedule.
    /// @param[in] stage Context stage attached to error diagnostics.
    /// @return Applied jitter value (`0.0` on unshifted success), or `GprError`.
    template <KernelScalarConcept T>
    std::expected<double, GprError> rfp_cholesky_with_jitter(
        RfpMut<T> a, RfpMut<T> backup, const JitterPolicy& policy, CholeskyStage stage
    )
    {
        if (const auto sz_a = validate_rfp_view(a); !sz_a.has_value())
        {
            return std::unexpected(sz_a.error());
        }
        if (const auto sz_b = validate_rfp_view(backup); !sz_b.has_value())
        {
            return std::unexpected(sz_b.error());
        }
        if (a.order() != backup.order())
        {
            return std::unexpected(GprError::length_mismatch("RFP backup order must match target matrix order"));
        }
        if (a.data() == backup.data())
        {
            return std::unexpected(GprError::invalid_config("backup RFP buffer must not alias target"));
        }
        if (const auto fin = rfp_require_finite(a.as_ref()); !fin.has_value())
        {
            return std::unexpected(fin.error());
        }
        if (auto cp = rfp_copy(a.as_ref(), backup); !cp.has_value())
        {
            return std::unexpected(cp.error());
        }

        auto first = rfp_try_cholesky_in_place(a);
        if (!first.has_value())
        {
            return std::unexpected(std::move(first).error());
        }
        if (*first)
        {
            return 0.0;
        }

        auto sched = policy.retry_schedule();
        double last_jitter = 0.0;
        while (const auto step = sched.next())
        {
            last_jitter = *step;
            if (auto cp = rfp_copy(backup.as_ref(), a); !cp.has_value())
            {
                return std::unexpected(cp.error());
            }
            if (auto sh = rfp_add_to_diag(a, static_cast<T>(last_jitter)); !sh.has_value())
            {
                return std::unexpected(sh.error());
            }
            auto attempt = rfp_try_cholesky_in_place(a);
            if (!attempt.has_value())
            {
                if (attempt.error().code() == GprErrorCode::NonFiniteInput)
                {
                    return std::unexpected(GprError::cholesky_failed(last_jitter, a.order(), stage));
                }
                return std::unexpected(std::move(attempt).error());
            }
            if (*attempt)
            {
                return last_jitter;
            }
        }
        return std::unexpected(GprError::cholesky_failed(last_jitter, a.order(), stage));
    }

    /// @brief Executes only the retry jitter steps of `policy` on a caller-prepared shifted RFP matrix.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix overwritten with `L` on success.
    /// @param[out] backup Preallocated same-order RFP backup buffer used when schedule has multiple steps.
    /// @param[in] policy Adaptive jitter policy supplying retry steps.
    /// @param[in] stage Context stage attached to error diagnostics.
    /// @return Applied jitter value on success, or `CholeskyFailed` / `GprError`.
    template <KernelScalarConcept T>
    std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only(
        RfpMut<T> a, RfpMut<T> backup, const JitterPolicy& policy, CholeskyStage stage
    )
    {
        if (const auto sz_a = validate_rfp_view(a); !sz_a.has_value())
        {
            return std::unexpected(sz_a.error());
        }
        if (const auto fin = rfp_require_finite(a.as_ref()); !fin.has_value())
        {
            return std::unexpected(fin.error());
        }

        auto sched = policy.retry_schedule();
        const auto first_step = sched.next();
        if (!first_step.has_value())
        {
            return std::unexpected(GprError::cholesky_failed(0.0, a.order(), stage));
        }

        const auto second_step = sched.next();
        const bool multi_step = second_step.has_value();
        if (multi_step)
        {
            if (const auto sz_b = validate_rfp_view(backup); !sz_b.has_value())
            {
                return std::unexpected(sz_b.error());
            }
            if (a.order() != backup.order())
            {
                return std::unexpected(GprError::length_mismatch("RFP backup order must match target matrix order"));
            }
            if (a.data() == backup.data())
            {
                return std::unexpected(GprError::invalid_config("backup RFP buffer must not alias target"));
            }
            if (auto cp = rfp_copy(a.as_ref(), backup); !cp.has_value())
            {
                return std::unexpected(cp.error());
            }
        }

        auto try_step = [&](double jitter_val, bool copy_from_backup) -> std::expected<bool, GprError>
        {
            if (copy_from_backup)
            {
                if (auto cp = rfp_copy(backup.as_ref(), a); !cp.has_value())
                {
                    return std::unexpected(cp.error());
                }
            }
            if (auto sh = rfp_add_to_diag(a, static_cast<T>(jitter_val)); !sh.has_value())
            {
                return std::unexpected(sh.error());
            }
            auto ok = rfp_try_cholesky_in_place(a);
            if (!ok.has_value())
            {
                if (ok.error().code() == GprErrorCode::NonFiniteInput)
                {
                    return false;
                }
                return std::unexpected(std::move(ok).error());
            }
            return *ok;
        };

        double last_jitter = *first_step;
        const auto first_ok = try_step(last_jitter, false);
        if (!first_ok.has_value())
        {
            return std::unexpected(first_ok.error());
        }
        if (*first_ok)
        {
            return last_jitter;
        }

        if (second_step.has_value())
        {
            last_jitter = *second_step;
            const auto second_ok = try_step(last_jitter, true);
            if (!second_ok.has_value())
            {
                return std::unexpected(second_ok.error());
            }
            if (*second_ok)
            {
                return last_jitter;
            }
            while (const auto next_step = sched.next())
            {
                last_jitter = *next_step;
                const auto next_ok = try_step(last_jitter, true);
                if (!next_ok.has_value())
                {
                    return std::unexpected(next_ok.error());
                }
                if (*next_ok)
                {
                    return last_jitter;
                }
            }
        }
        return std::unexpected(GprError::cholesky_failed(last_jitter, a.order(), stage));
    }

    /// @brief Solves `L * X = B` in place for a dense right-hand side matrix `B` and RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Mutable dense matrix overwritten with `L^{-1} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_matrix(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, rhs);
        return {};
    }

    /// @brief Vector overload of `rfp_solve_lower_in_place`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Contiguous vector overwritten with `L^{-1} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_vec(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, MatrixMut<T>(rhs.data(), l.order(), 1U, l.order()));
        return {};
    }

    /// @brief Solves `L^T * X = B` in place for a dense right-hand side matrix `B` and RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Mutable dense matrix overwritten with `L^{-T} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_transpose_in_place(
        RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_matrix(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_transpose_matrix(l, rhs);
        return {};
    }

    /// @brief Vector overload of `rfp_solve_lower_transpose_in_place`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Contiguous vector overwritten with `L^{-T} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_transpose_in_place(
        RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_vec(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_transpose_matrix(l, MatrixMut<T>(rhs.data(), l.order(), 1U, l.order()));
        return {};
    }

    /// @brief Solves `(L L^T) * X = B` in place for a dense right-hand side matrix `B` and RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Mutable dense matrix overwritten with `(L L^T)^{-1} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_matrix(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, rhs);
        run_rfp_solve_lower_transpose_matrix(l, rhs);
        return {};
    }

    /// @brief Vector overload of `rfp_solve_llt_in_place`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Contiguous vector overwritten with `(L L^T)^{-1} * rhs`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_vec(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        MatrixMut<T> mat(rhs.data(), l.order(), 1U, l.order());
        run_rfp_solve_lower_matrix(l, mat);
        run_rfp_solve_lower_transpose_matrix(l, mat);
        return {};
    }

    /// @brief Validates inputs shared by `rfp_compute_w` overloads and returns matrix order `n`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in] alpha Solved weight vector `A^{-1} y`.
    /// @param[out] w_out Output RFP matrix view receiving symmetric `W`.
    /// @param[in] validation Factor validation mode.
    /// @return Order `n` on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<std::size_t, GprError> validate_rfp_w_inputs(
        RfpView<T> l, std::span<const T> alpha, RfpMut<T> w_out, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_factor(l, validation); !ok.has_value())
        {
            return std::unexpected(ok.error());
        }
        if (const auto w_ok = validate_rfp_view(w_out); !w_ok.has_value())
        {
            return std::unexpected(w_ok.error());
        }
        const std::size_t n = l.order();
        if (w_out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output W order must match L order"));
        }
        if (alpha.empty() || alpha.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor order"));
        }
        if (const auto fin_a = linalg::detail::require_span_finite(alpha); !fin_a.has_value())
        {
            return std::unexpected(fin_a.error());
        }
        return n;
    }

    /// @brief Computes `W = alpha * alpha^T - (L L^T)^{-1}` into `w_out` (may alias `l`) without `n x n` scratch.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in] alpha Solved weight vector `A^{-1} y`.
    /// @param[out] w_out Output RFP matrix view receiving symmetric `W` (may alias `l`).
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_compute_w(
        RfpView<T> l, std::span<const T> alpha, RfpMut<T> w_out, linalg::detail::FactorValidation validation
    )
    {
        const auto n_res = validate_rfp_w_inputs(l, alpha, w_out, validation);
        if (!n_res.has_value())
        {
            return std::unexpected(n_res.error());
        }
        if (auto cp = rfp_copy(l, w_out); !cp.has_value())
        {
            return cp;
        }
        if (!cxxgpr::detail::blas_rfp_compute_w(*n_res, w_out.data(), alpha.data()))
        {
            return std::unexpected(GprError::non_positive_definite_matrix());
        }
        return {};
    }

    /// @brief Computes `W = alpha * alpha^T - (L L^T)^{-1}` into `w_out` using a non-aliasing RFP scratch buffer.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in] alpha Solved weight vector `A^{-1} y`.
    /// @param[out] z_rfp_scratch Non-aliasing RFP scratch buffer overwritten with `L^{-1}`.
    /// @param[out] w_out Output RFP matrix view receiving symmetric `W` (may alias `l`).
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_compute_w(
        RfpView<T> l,
        std::span<const T> alpha,
        RfpMut<T> z_rfp_scratch,
        RfpMut<T> w_out,
        linalg::detail::FactorValidation validation
    )
    {
        const auto n_res = validate_rfp_w_inputs(l, alpha, w_out, validation);
        if (!n_res.has_value())
        {
            return std::unexpected(n_res.error());
        }
        if (const auto z_ok = validate_rfp_view(z_rfp_scratch); !z_ok.has_value())
        {
            return std::unexpected(z_ok.error());
        }
        const std::size_t n = *n_res;
        if (z_rfp_scratch.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP scratch Z order must match L order"));
        }
        if (z_rfp_scratch.data() == l.data() || z_rfp_scratch.data() == w_out.data())
        {
            return std::unexpected(GprError::invalid_config("RFP scratch Z must not alias L or W"));
        }
        if (!cxxgpr::detail::blas_rfp_compute_w_with_scratch(
                n, l.data(), alpha.data(), z_rfp_scratch.data(), w_out.data()
            ))
        {
            return std::unexpected(GprError::non_positive_definite_matrix());
        }
        return {};
    }

    /// @brief Computes diagonal entries `diag((L L^T)^{-1})` in binary64 using only an RFP scratch buffer.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[out] z_rfp_scratch Same-order RFP scratch buffer overwritten with `L^{-1}`.
    /// @param[out] out_diag Output binary64 span receiving `[(A^{-1})_ii]` of length `n`.
    /// @param[in] validation Factor validation mode.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_inv_diag_from_l(
        RfpView<T> l, RfpMut<T> z_rfp_scratch, std::span<double> out_diag, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_factor(l, validation); !ok.has_value())
        {
            return ok;
        }
        if (const auto z_ok = validate_rfp_view(z_rfp_scratch); !z_ok.has_value())
        {
            return std::unexpected(z_ok.error());
        }
        const std::size_t n = l.order();
        if (z_rfp_scratch.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP scratch order must match L order"));
        }
        if (out_diag.empty() || out_diag.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out_diag.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("out_diag length must match L order"));
        }

        if (auto cp = rfp_copy(l, z_rfp_scratch); !cp.has_value())
        {
            return cp;
        }
        if (!cxxgpr::detail::blas_rfp_invert_in_place(n, z_rfp_scratch.data()))
        {
            return std::unexpected(GprError::non_positive_definite_matrix());
        }

        const auto blk = rfp_blocks(z_rfp_scratch);
        const auto n1_s = static_cast<std::ptrdiff_t>(blk.n1);
        const auto k_s = static_cast<std::ptrdiff_t>(blk.k);
#ifdef _OPENMP
        const std::size_t nt = rfp_openmp_threads(n, 384U);
#    pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt))
        {
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < n1_s; ++c)
            {
                const auto i = static_cast<std::size_t>(c);
                const T* const z_col = blk.a11 + (i * blk.lda) + i;
                out_diag[i] = cxxgpr::detail::dot_promoted_f64(z_col, z_col, n - i);
            }
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < k_s; ++c)
            {
                const auto c2 = static_cast<std::size_t>(c);
                double sum = 0.0;
                for (std::size_t r2 = c2; r2 < blk.k; ++r2)
                {
                    const auto v = static_cast<double>(blk.t22[(r2 * blk.lda) + c2]);
                    sum += v * v;
                }
                out_diag[blk.n1 + c2] = sum;
            }
        }
#else
        (void)n1_s;
        (void)k_s;
        for (std::size_t i = 0U; i < blk.n1; ++i)
        {
            const T* const z_col = blk.a11 + (i * blk.lda) + i;
            out_diag[i] = cxxgpr::detail::dot_promoted_f64(z_col, z_col, n - i);
        }
        for (std::size_t c2 = 0U; c2 < blk.k; ++c2)
        {
            double sum = 0.0;
            for (std::size_t r2 = c2; r2 < blk.k; ++r2)
            {
                const auto v = static_cast<double>(blk.t22[(r2 * blk.lda) + c2]);
                sum += v * v;
            }
            out_diag[blk.n1 + c2] = sum;
        }
#endif
        return {};
    }

    template std::expected<void, GprError> dense_lower_to_rfp<double>(MatrixRef<double>, RfpMut<double>);
    template std::expected<void, GprError> dense_lower_to_rfp<float>(MatrixRef<float>, RfpMut<float>);

    template std::expected<void, GprError> rfp_to_dense_lower<double>(RfpView<double>, MatrixMut<double>);
    template std::expected<void, GprError> rfp_to_dense_lower<float>(RfpView<float>, MatrixMut<float>);

    template std::expected<void, GprError> rfp_require_finite<double>(RfpView<double>);
    template std::expected<void, GprError> rfp_require_finite<float>(RfpView<float>);

    template std::expected<void, GprError> rfp_copy<double>(RfpView<double>, RfpMut<double>);
    template std::expected<void, GprError> rfp_copy<float>(RfpView<float>, RfpMut<float>);

    template std::expected<void, GprError> rfp_add_to_diag<double>(RfpMut<double>, double);
    template std::expected<void, GprError> rfp_add_to_diag<float>(RfpMut<float>, float);

    template std::expected<double, GprError> rfp_log_det_from_l<double>(
        RfpView<double>, linalg::detail::FactorValidation
    );
    template std::expected<double, GprError> rfp_log_det_from_l<float>(
        RfpView<float>, linalg::detail::FactorValidation
    );

    template double rfp_frobenius<double>(RfpView<double>, RfpView<double>, std::span<double>) noexcept;
    template double rfp_frobenius<float>(RfpView<float>, RfpView<float>, std::span<double>) noexcept;

    template std::expected<void, GprError> rfp_symv<double>(
        RfpView<double>, double, std::span<const double>, double, std::span<double>
    );
    template std::expected<void, GprError> rfp_symv<float>(
        RfpView<float>, float, std::span<const float>, float, std::span<float>
    );

    template std::expected<bool, GprError> rfp_try_cholesky_in_place<double>(RfpMut<double>);
    template std::expected<bool, GprError> rfp_try_cholesky_in_place<float>(RfpMut<float>);

    template std::expected<void, GprError> rfp_cholesky_in_place<double>(RfpMut<double>, CholeskyStage);
    template std::expected<void, GprError> rfp_cholesky_in_place<float>(RfpMut<float>, CholeskyStage);

    template std::expected<double, GprError> rfp_cholesky_with_jitter<double>(
        RfpMut<double>, RfpMut<double>, const JitterPolicy&, CholeskyStage
    );
    template std::expected<double, GprError> rfp_cholesky_with_jitter<float>(
        RfpMut<float>, RfpMut<float>, const JitterPolicy&, CholeskyStage
    );

    template std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only<double>(
        RfpMut<double>, RfpMut<double>, const JitterPolicy&, CholeskyStage
    );
    template std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only<float>(
        RfpMut<float>, RfpMut<float>, const JitterPolicy&, CholeskyStage
    );

    template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> rfp_compute_w<double>(
        RfpView<double>, std::span<const double>, RfpMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_compute_w<float>(
        RfpView<float>, std::span<const float>, RfpMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_compute_w<double>(
        RfpView<double>, std::span<const double>, RfpMut<double>, RfpMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_compute_w<float>(
        RfpView<float>, std::span<const float>, RfpMut<float>, RfpMut<float>, linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> rfp_inv_diag_from_l<double>(
        RfpView<double>, RfpMut<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_inv_diag_from_l<float>(
        RfpView<float>, RfpMut<float>, std::span<double>, linalg::detail::FactorValidation
    );

}  // namespace cxxgpr::linalg::rfp
