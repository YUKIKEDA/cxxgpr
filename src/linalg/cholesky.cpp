// SPDX-License-Identifier: Apache-2.0
/// @file cholesky.cpp
/// @brief Implementations of in-place Cholesky factorization, jitter retries, solves, and log-determinants.
/// @details Wraps the active BLAS/LAPACKE or BuiltIn SIMD Cholesky decomposition and triangular solvers over
/// column-major MatrixRef/MatrixMut views, with backup-restoring jitter escalation and Neumaier compensated
/// log-determinant summation.

#include "cxxgpr/linalg/cholesky.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/dense.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "linalg/blas_backend.hpp"
#include "linalg/eigen_map.hpp"
#include "linalg/factor_validation.hpp"

namespace cxxgpr::linalg
{

    namespace
    {

        /// @brief Validates a square lower-triangular Cholesky factor L prior to solves or determinant queries.
        /// @details Enforces square view geometry, lower-triangle finiteness, and strictly positive diagonal entries.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in] l Square read-only Cholesky factor view.
        /// @return Empty expected on success, or GprError if l is invalid or singular.
        /// @retval GprErrorCode::EmptyInput When l is empty or null.
        /// @retval GprErrorCode::SizeOverflow When col_stride * cols overflows std::size_t.
        /// @retval GprErrorCode::LengthMismatch When col_stride < rows or l is non-square.
        /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of l is non-finite.
        /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_lower_factor(MatrixRef<T> l)
        {
            // Enforce validation order: square view geometry -> lower finiteness -> positive diagonal.
            if (const auto check = detail::validate_matrix_view(l, true); !check.has_value())
            {
                return check;
            }
            if (const auto fin = detail::require_lower_finite(l); !fin.has_value())
            {
                return fin;
            }
            const std::size_t n = l.rows();
            for (std::size_t i = 0; i < n; ++i)
            {
                if (l(i, i) <= T{0})
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            return {};
        }

        /// @brief Validates a Cholesky factor L and a mutable right-hand side matrix B before in-place solves.
        /// @details Checks L via validate_lower_factor, verifies rhs geometry and row count parity, and checks rhs
        /// finiteness.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in] l Square read-only lower Cholesky factor view.
        /// @param[in] validation Whether the factor was already checked by the model producer.
        /// @param[in] rhs Mutable right-hand side matrix view.
        /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
        /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
        /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or rhs.
        /// @retval GprErrorCode::LengthMismatch When l is non-square, strides are invalid, or rhs.rows() != l.rows().
        /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
        /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_solve_inputs(
            MatrixRef<T> l, MatrixMut<T> rhs, detail::FactorValidation validation = detail::FactorValidation::Check
        )
        {
            // Validate factor first, then right-hand side geometry, row parity, and finiteness.
            if (validation == detail::FactorValidation::Check)
            {
                if (const auto l_check = validate_lower_factor(l); !l_check.has_value())
                {
                    return l_check;
                }
            }
            if (const auto rhs_check = detail::validate_matrix_view(rhs, false); !rhs_check.has_value())
            {
                return rhs_check;
            }
            if (rhs.rows() != l.rows())
            {
                return std::unexpected(
                    GprError::length_mismatch("right-hand side row count must match factor dimension")
                );
            }
            if (const auto fin = detail::require_matrix_finite(detail::as_ref(rhs)); !fin.has_value())
            {
                return fin;
            }
            return {};
        }

        /// @brief Selects triangular solve mode shared by forward, backward, and combined LLT wrappers.
        enum class TriSolveMode : std::uint8_t
        {
            /// @brief Solves L * X = B in place.
            Forward,
            /// @brief Solves L^T * X = B in place.
            Backward,
            /// @brief Solves (L * L^T) * X = B in place.
            Llt,
        };

        /// @brief Dispatches in-place forward, backward, or LLT triangular solves to CBLAS TRSV/TRSM.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in] l Square n x n lower Cholesky factor view with positive finite diagonal.
        /// @param[in,out] rhs Mutable right-hand side matrix overwritten with the solution.
        /// @param[in] mode Triangular substitution direction or combined LLT solve.
        template <KernelScalarConcept T>
        void apply_tri_solve(MatrixRef<T> l, MatrixMut<T> rhs, TriSolveMode mode) noexcept
        {
            const std::size_t n_rows = l.rows();
            const std::size_t n_cols = rhs.cols();
            auto solve_one = [&](bool trans_a) noexcept
            {
                if (n_cols == 1U)
                {
                    cxxgpr::detail::blas_trsv_lower(trans_a, false, n_rows, l.data(), l.col_stride(), rhs.data());
                }
                else
                {
                    cxxgpr::detail::blas_trsm_lower(
                        false, trans_a, false, n_rows, n_cols, T{1}, l.data(), l.col_stride(), rhs.data(),
                        rhs.col_stride()
                    );
                }
            };
            if (mode == TriSolveMode::Forward)
            {
                solve_one(false);
            }
            else if (mode == TriSolveMode::Backward)
            {
                solve_one(true);
            }
            else
            {
                solve_one(false);
                solve_one(true);
            }
        }

        /// @brief Factors lower triangle of A in place into L and checks positive finite pivots without allocating.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in,out] a Square mutable matrix view populated in its lower triangle on entry and overwritten with L.
        /// @return True on SPD success with finite positive pivots, false on Cholesky failure.
        template <KernelScalarConcept T> [[nodiscard]] bool try_blas_cholesky_in_place(MatrixMut<T> a) noexcept
        {
            const std::size_t n = a.rows();
            if (cxxgpr::detail::blas_cholesky_lower(n, a.data(), a.col_stride()) != 0U)
            {
                return false;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                const T diag = a(i, i);
                if (!std::isfinite(diag) || diag <= T{0})
                {
                    return false;
                }
            }
            return true;
        }

        /// @brief Validates target and backup square matrix views and checks lower-triangle finiteness on `a`.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in] a Square target matrix view to factor.
        /// @param[in] backup Square backup matrix view of matching order.
        /// @return Empty expected on success, or `GprError` on invalid geometry or non-finite entries.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_jitter_views(MatrixMut<T> a, MatrixMut<T> backup)
        {
            if (const auto check = detail::validate_matrix_view(a, true); !check.has_value())
            {
                return check;
            }
            if (const auto check = detail::validate_matrix_view(backup, true); !check.has_value())
            {
                return check;
            }
            if (a.rows() != backup.rows())
            {
                return std::unexpected(GprError::length_mismatch("backup matrix dimension must match target matrix"));
            }
            return detail::require_lower_finite(detail::as_ref(a));
        }

        /// @brief Restores `a` from `backup` before each candidate step in `schedule` and retries Cholesky.
        /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
        /// @param[in,out] a Square matrix view overwritten on each attempt.
        /// @param[in] backup Saved lower triangle of clean `A`.
        /// @param[in] first_step First candidate jitter to try from `backup`.
        /// @param[in,out] schedule Remaining escalating jitter schedule.
        /// @param[in] initial_last_j Last jitter attempted prior to entering this loop.
        /// @param[in] stage Factorization call site recorded in `CholeskyFailed` diagnostics.
        /// @return Accepted positive jitter on success, or `GprError` on failure.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<double, GprError> run_jitter_retry_ladder(
            MatrixMut<T> a,
            MatrixMut<T> backup,
            std::optional<double> first_step,
            JitterSchedule& schedule,
            double initial_last_j,
            CholeskyStage stage
        )
        {
            const std::size_t n = a.rows();
            double last_j = initial_last_j;
            for (std::optional<double> next_j = first_step; next_j.has_value(); next_j = schedule.next())
            {
                const double j = *next_j;
                last_j = j;
                if (const auto restore = copy_lower_triangle(detail::as_ref(backup), a); !restore.has_value())
                {
                    return std::unexpected(restore.error());
                }
                if (const auto add = add_to_diag(a, static_cast<T>(j)); !add.has_value())
                {
                    return std::unexpected(add.error());
                }
                if (try_blas_cholesky_in_place(a))
                {
                    return j;
                }
            }
            return std::unexpected(GprError::cholesky_failed(last_j, n, stage));
        }

    }  // namespace

    /// @brief Attempts in-place lower Cholesky factorization without allocating a `CholeskyFailed` error message.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Square mutable matrix view containing the lower triangle of A on entry and L on success.
    /// @return `true` if factorization succeeded, `false` if non-SPD, or `GprError` on invalid view or non-finite
    /// input.
    template <KernelScalarConcept T> std::expected<bool, GprError> detail::try_cholesky_lower_in_place(MatrixMut<T> a)
    {
        if (const auto check = detail::validate_matrix_view(a, true); !check.has_value())
        {
            return std::unexpected(check.error());
        }
        if (const auto fin = detail::require_lower_finite(detail::as_ref(a)); !fin.has_value())
        {
            return std::unexpected(fin.error());
        }
        return try_blas_cholesky_in_place(a);
    }

    template std::expected<bool, GprError> detail::try_cholesky_lower_in_place<float>(MatrixMut<float>);
    template std::expected<bool, GprError> detail::try_cholesky_lower_in_place<double>(MatrixMut<double>);

    /// @brief Factors a symmetric positive-definite matrix A in place into its lower Cholesky factor L.
    /// @details Validates square matrix geometry and lower-triangle finiteness before invoking in-place Cholesky
    /// factorization.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Square mutable matrix view containing the lower triangle of A on entry and L on success.
    /// @param[in] stage Factorization call site recorded in CholeskyFailed diagnostics.
    /// @return Empty expected on success, or GprError on invalid input or non-positive-definite matrix.
    /// @retval GprErrorCode::EmptyInput When a is empty or null.
    /// @retval GprErrorCode::SizeOverflow When col_stride * cols overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When col_stride < rows or a is not square.
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of a is non-finite.
    /// @retval GprErrorCode::CholeskyFailed When factorization fails or yields non-positive/non-finite pivots.
    template <KernelScalarConcept T>
    std::expected<void, GprError> cholesky_lower_in_place(MatrixMut<T> a, CholeskyStage stage)
    {
        const auto ok = detail::try_cholesky_lower_in_place(a);
        if (!ok.has_value())
        {
            return std::unexpected(ok.error());
        }
        if (!*ok)
        {
            return std::unexpected(GprError::cholesky_failed(0.0, a.rows(), stage));
        }
        return {};
    }

    /// @brief Factors A in place trying j = 0 first and escalating via policy using a caller-provided backup buffer.
    /// @details Copies A's lower triangle to backup before j = 0; on each jittered retry, restores A's lower triangle
    /// from backup before adding j to the diagonal so failed partial factorizations never accumulate.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Square mutable matrix view factored in place into L.
    /// @param[out] backup Preallocated n x n square mutable matrix view used to preserve the original lower triangle.
    /// @param[in] policy Diagonal jitter retry policy evaluated if j = 0 fails.
    /// @param[in] stage Factorization call site recorded in CholeskyFailed diagnostics.
    /// @return Accepted diagonal jitter (0.0 if unjittered factorization succeeded), or GprError on failure.
    /// @retval GprErrorCode::EmptyInput When a or backup is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on a or backup.
    /// @retval GprErrorCode::LengthMismatch When stride < rows, either view is non-square, or dimensions differ.
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of a is non-finite.
    /// @retval GprErrorCode::CholeskyFailed When j = 0 and all jittered retry attempts fail.
    template <KernelScalarConcept T>
    std::expected<double, GprError> cholesky_lower_with_jitter(
        MatrixMut<T> a, MatrixMut<T> backup, const JitterPolicy& policy, CholeskyStage stage
    )
    {
        // Validate target view, backup view, dimension match, and lower-triangle finiteness.
        if (const auto check = validate_jitter_views(a, backup); !check.has_value())
        {
            return std::unexpected(check.error());
        }

        // Skip backing up the lower triangle when no jitter retry steps are configured (e.g., Fixed(0.0)).
        JitterSchedule schedule = policy.retry_schedule();
        const std::optional<double> first_retry = schedule.next();
        if (first_retry.has_value())
        {
            if (const auto cp = copy_lower_triangle(detail::as_ref(a), backup); !cp.has_value())
            {
                return std::unexpected(cp.error());
            }
        }

        // Attempt unjittered factorization (j = 0) first; propagate non-Cholesky failures cleanly.
        if (try_blas_cholesky_in_place(a))
        {
            return 0.0;
        }

        // Retry with escalating jitter, restoring the uncorrupted lower triangle before each attempt.
        return run_jitter_retry_ladder(a, backup, first_retry, schedule, 0.0, stage);
    }

    /// @brief Factors A across escalating jitter retries, skipping the unjittered j = 0 attempt.
    /// @details Validates views and lower-triangle finiteness, backs up A only when a second retry step exists,
    /// attempts the first retry step directly on A, and delegates remaining retries to the backup-restoring ladder.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Reassembled square matrix view A overwritten in place with L.
    /// @param[out] backup Preallocated n x n square mutable matrix view used when multiple retries exist.
    /// @param[in] policy Diagonal jitter escalation policy evaluated from the first retry step onward.
    /// @param[in] stage Factorization call site recorded in CholeskyFailed diagnostics.
    /// @return Accepted positive diagonal jitter, or GprError on invalid inputs or retry exhaustion.
    template <KernelScalarConcept T>
    std::expected<double, GprError> detail::cholesky_lower_with_jitter_retries_only(
        MatrixMut<T> a, MatrixMut<T> backup, const JitterPolicy& policy, CholeskyStage stage
    )
    {
        if (const auto check = validate_jitter_views(a, backup); !check.has_value())
        {
            return std::unexpected(check.error());
        }

        JitterSchedule schedule = policy.retry_schedule();
        const std::optional<double> first_retry = schedule.next();
        if (!first_retry.has_value())
        {
            return std::unexpected(GprError::cholesky_failed(0.0, a.rows(), stage));
        }

        const std::optional<double> second_retry = schedule.next();
        if (second_retry.has_value())
        {
            if (const auto cp = copy_lower_triangle(detail::as_ref(a), backup); !cp.has_value())
            {
                return std::unexpected(cp.error());
            }
        }

        const double j0 = *first_retry;
        if (const auto add = add_to_diag(a, static_cast<T>(j0)); !add.has_value())
        {
            return std::unexpected(add.error());
        }
        if (try_blas_cholesky_in_place(a))
        {
            return j0;
        }

        return run_jitter_retry_ladder(a, backup, second_retry, schedule, j0, stage);
    }

    template std::expected<double, GprError> detail::cholesky_lower_with_jitter_retries_only<float>(
        MatrixMut<float>, MatrixMut<float>, const JitterPolicy&, CholeskyStage
    );
    template std::expected<double, GprError> detail::cholesky_lower_with_jitter_retries_only<double>(
        MatrixMut<double>, MatrixMut<double>, const JitterPolicy&, CholeskyStage
    );

    /// @brief Factors A in place trying j = 0 first and escalating via policy with an internal backup buffer.
    /// @details Allocates an n x n temporary backup buffer after validating a and delegates to the backup overload.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Square mutable matrix view factored in place into L.
    /// @param[in] policy Diagonal jitter retry policy evaluated if j = 0 fails.
    /// @param[in] stage Factorization call site recorded in CholeskyFailed diagnostics.
    /// @return Accepted diagonal jitter (0.0 if unjittered factorization succeeded), or GprError on failure.
    /// @retval GprErrorCode::EmptyInput When a is empty or null.
    /// @retval GprErrorCode::SizeOverflow When col_stride * cols or rows * cols overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When col_stride < rows or a is not square.
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of a is non-finite.
    /// @retval GprErrorCode::CholeskyFailed When j = 0 and all jittered retry attempts fail.
    template <KernelScalarConcept T>
    std::expected<double, GprError> cholesky_lower_with_jitter(
        MatrixMut<T> a, const JitterPolicy& policy, CholeskyStage stage
    )
    {
        if (const auto check = detail::validate_matrix_view(a, true); !check.has_value())
        {
            return std::unexpected(check.error());
        }
        const auto len = column_major_len(a.rows(), a.cols());
        if (!len.has_value())
        {
            return std::unexpected(len.error());
        }
        // Allocate a packed n x n backup buffer once and reuse the zero-allocation retry loop.
        std::vector<T> backup_storage(*len);
        MatrixMut<T> backup(backup_storage.data(), a.rows(), a.cols());
        return cholesky_lower_with_jitter(a, backup, policy, stage);
    }

    /// @brief Solves L * X = B in place for a lower-triangular Cholesky factor L.
    /// @details Validates factor and right-hand side views, then performs deterministic blocked lower-triangular
    /// forward substitution.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in] validation Whether the caller owns an already validated factor.
    /// @param[in,out] rhs Mutable matrix view holding B on entry and X on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or rhs.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, strides are invalid, or rhs.rows() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::solve_lower(MatrixRef<T> l, MatrixMut<T> rhs, FactorValidation validation)
    {
        if (const auto check = validate_solve_inputs(l, rhs, validation); !check.has_value())
        {
            return check;
        }
        solve_lower_in_place_unchecked(l, rhs);
        return {};
    }

    template std::expected<void, GprError> detail::solve_lower(
        MatrixRef<float>, MatrixMut<float>, detail::FactorValidation
    );
    template std::expected<void, GprError> detail::solve_lower(
        MatrixRef<double>, MatrixMut<double>, detail::FactorValidation
    );

    /// @brief Solves L * X = B in place for a lower-triangular Cholesky factor L.
    /// @details Validates factor and right-hand side views, then performs deterministic blocked lower-triangular
    /// forward substitution.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable matrix view holding B on entry and X on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or rhs.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, strides are invalid, or rhs.rows() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> solve_lower_in_place(MatrixRef<T> l, MatrixMut<T> rhs)
    {
        return detail::solve_lower(l, rhs, detail::FactorValidation::Check);
    }

    /// @brief Solves L * x = b in place for a lower-triangular Cholesky factor L and vector b.
    /// @details Guards empty spans before forwarding rhs as an n x 1 MatrixMut view.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable vector span holding b on entry and x on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When l.col_stride() * l.cols() overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, stride is invalid, or rhs.size() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> solve_lower_in_place(MatrixRef<T> l, std::span<T> rhs)
    {
        if (rhs.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        return solve_lower_in_place(l, MatrixMut<T>(rhs.data(), rhs.size(), 1));
    }

    /// @brief Solves L^T * X = B in place for a lower-triangular Cholesky factor L.
    /// @details Interprets l.transpose() as an upper-triangular factor so strictly upper entries of l are never read.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable matrix view holding B on entry and X on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or rhs.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, strides are invalid, or rhs.rows() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> solve_lower_transpose_in_place(MatrixRef<T> l, MatrixMut<T> rhs)
    {
        if (const auto check = validate_solve_inputs(l, rhs); !check.has_value())
        {
            return check;
        }
        solve_lower_transpose_in_place_unchecked(l, rhs);
        return {};
    }

    /// @brief Solves L^T * x = b in place for a lower-triangular Cholesky factor L and vector b.
    /// @details Guards empty spans before forwarding rhs as an n x 1 MatrixMut view.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable vector span holding b on entry and x on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When l.col_stride() * l.cols() overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, stride is invalid, or rhs.size() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> solve_lower_transpose_in_place(MatrixRef<T> l, std::span<T> rhs)
    {
        if (rhs.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        return solve_lower_transpose_in_place(l, MatrixMut<T>(rhs.data(), rhs.size(), 1));
    }

    /// @brief Solves (L * L^T) * X = B in place for a lower-triangular Cholesky factor L.
    /// @details Performs forward substitution L * Y = B followed by backward substitution L^T * X = Y in place.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable matrix view holding B on entry and X on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or rhs.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, strides are invalid, or rhs.rows() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T> std::expected<void, GprError> solve_llt_in_place(MatrixRef<T> l, MatrixMut<T> rhs)
    {
        if (const auto check = validate_solve_inputs(l, rhs); !check.has_value())
        {
            return check;
        }
        // Perform two-stage triangular solve: L * Y = B, then L^T * X = Y.
        solve_llt_in_place_unchecked(l, rhs);
        return {};
    }

    /// @brief Solves (L * L^T) * x = b in place for a lower-triangular Cholesky factor L and vector b.
    /// @details Guards empty spans before forwarding rhs as an n x 1 MatrixMut view.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in,out] rhs Mutable vector span holding b on entry and x on success.
    /// @return Empty expected on success, or GprError on invalid factor or right-hand side.
    /// @retval GprErrorCode::EmptyInput When l or rhs is empty or null.
    /// @retval GprErrorCode::SizeOverflow When l.col_stride() * l.cols() overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l is non-square, stride is invalid, or rhs.size() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower entry of l or any entry of rhs is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T> std::expected<void, GprError> solve_llt_in_place(MatrixRef<T> l, std::span<T> rhs)
    {
        if (rhs.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        return solve_llt_in_place(l, MatrixMut<T>(rhs.data(), rhs.size(), 1));
    }

    /// @brief Computes diag((L * L^T)^-1) using a caller-provided n x n scratch matrix.
    /// @details Initializes scratch_n_by_n to I_n, solves L * X = I_n in place to obtain L^-1 in the lower triangle,
    /// and sums squared column norms in double precision.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[out] out_diag Preallocated output span of length l.rows() receiving the inverse diagonal entries.
    /// @param[in,out] scratch_n_by_n Caller-provided n x n mutable workspace overwritten during computation.
    /// @return Empty expected on success, or GprError on invalid factor, output length, or scratch buffer.
    /// @retval GprErrorCode::EmptyInput When l, out_diag, or scratch_n_by_n is empty or null.
    /// @retval GprErrorCode::SizeOverflow When stride * cols overflows std::size_t on l or scratch_n_by_n.
    /// @retval GprErrorCode::LengthMismatch When l or scratch_n_by_n is non-square, strides are invalid,
    /// out_diag.size() != l.rows(), or scratch_n_by_n.rows() != l.rows().
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of l is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T>
    std::expected<void, GprError> inv_diag_from_chol_l(
        MatrixRef<T> l, std::span<T> out_diag, MatrixMut<T> scratch_n_by_n
    )
    {
        // Validate factor, output span length, and square scratch matrix dimensions.
        if (const auto l_check = validate_lower_factor(l); !l_check.has_value())
        {
            return l_check;
        }
        if (out_diag.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (const auto cnt = require_count(out_diag.size(), l.rows(), "inv_diag output length"); !cnt.has_value())
        {
            return cnt;
        }
        if (const auto sc_check = detail::validate_matrix_view(scratch_n_by_n, true); !sc_check.has_value())
        {
            return sc_check;
        }
        if (scratch_n_by_n.rows() != l.rows())
        {
            return std::unexpected(GprError::length_mismatch("scratch matrix dimension must match factor dimension"));
        }

        // Seed scratch_n_by_n = I_n, solve L * X = I_n via BLAS-3 TRSM, then sum column squares in double.
        const std::size_t n = l.rows();
        for (std::size_t col = 0; col < n; ++col)
        {
            T* const dst = scratch_n_by_n.col(col).data();
            std::fill_n(dst, n, T{0});
            dst[col] = T{1};
        }

        cxxgpr::detail::blas_trsm_lower(
            false, false, false, n, n, T{1}, l.data(), l.col_stride(), scratch_n_by_n.data(),
            scratch_n_by_n.col_stride()
        );

        const auto n_cols_s = static_cast<std::ptrdiff_t>(n);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 256U)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            const double sum_sq = cxxgpr::detail::dot_promoted_f64<T>(
                scratch_n_by_n.col(col).data() + col, scratch_n_by_n.col(col).data() + col, n - col
            );
            out_diag[col] = static_cast<T>(sum_sq);
        }
        return {};
    }

    /// @brief Computes log|A| = sum_{i=0}^{n-1} 2 * log(L_ii) with optional lower-triangle validation skip.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @param[in] validation Whether full lower-triangle finiteness checking is required or already guaranteed.
    /// @return Log-determinant of A = L * L^T in double precision, or GprError on invalid factor.
    template <KernelScalarConcept T>
    std::expected<double, GprError> detail::log_det_from_l(MatrixRef<T> l, FactorValidation validation)
    {
        if (validation == FactorValidation::Check)
        {
            if (const auto check = validate_lower_factor(l); !check.has_value())
            {
                return std::unexpected(check.error());
            }
        }
        else if (const auto check = detail::validate_matrix_view(l, true); !check.has_value())
        {
            return std::unexpected(check.error());
        }

        // Accumulate 2 * log(L_ii) with Neumaier compensation, ordering subtraction by larger magnitude.
        const std::size_t n = l.rows();
        double sum = 0.0;
        double comp = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const T diag = l(i, i);
            if (validation == FactorValidation::AlreadyValidated)
            {
                if (!std::isfinite(diag))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                if (diag <= T{0})
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            const double term = 2.0 * std::log(static_cast<double>(diag));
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
        }
        return sum + comp;
    }

    template std::expected<double, GprError> detail::log_det_from_l<float>(MatrixRef<float>, detail::FactorValidation);
    template std::expected<double, GprError> detail::log_det_from_l<double>(
        MatrixRef<double>, detail::FactorValidation
    );

    /// @brief Computes log|A| = sum_{i=0}^{n-1} 2 * log(L_ii) using Neumaier compensated summation.
    /// @details Validates L and sums 2 * log(L_ii) in double precision using Neumaier error compensation to mitigate
    /// rounding loss across varying magnitudes.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @return Log-determinant of A = L * L^T in double precision, or GprError on invalid factor.
    /// @retval GprErrorCode::EmptyInput When l is empty or null.
    /// @retval GprErrorCode::SizeOverflow When l.col_stride() * l.cols() overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l is non-square or has invalid stride.
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of l is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T> std::expected<double, GprError> log_det_from_l(MatrixRef<T> l)
    {
        return detail::log_det_from_l(l, detail::FactorValidation::Check);
    }

    /// @brief Computes 0.5 * log|A| from a lower Cholesky factor L using Neumaier compensated summation.
    /// @details Halves the result of log_det_from_l(l) after propagating any validation failure.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor matrix view with strictly positive finite diagonal.
    /// @return Half log-determinant of A = L * L^T in double precision, or GprError on invalid factor.
    /// @retval GprErrorCode::EmptyInput When l is empty or null.
    /// @retval GprErrorCode::SizeOverflow When l.col_stride() * l.cols() overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l is non-square or has invalid stride.
    /// @retval GprErrorCode::NonFiniteInput When any lower-triangular entry of l is non-finite.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When any diagonal entry of l is <= 0.
    template <KernelScalarConcept T> std::expected<double, GprError> half_log_det_from_l(MatrixRef<T> l)
    {
        const auto ld = log_det_from_l(l);
        if (!ld.has_value())
        {
            return std::unexpected(ld.error());
        }
        return 0.5 * (*ld);
    }

    template std::expected<void, GprError> cholesky_lower_in_place<float>(MatrixMut<float>, CholeskyStage);
    template std::expected<void, GprError> cholesky_lower_in_place<double>(MatrixMut<double>, CholeskyStage);

    template std::expected<double, GprError> cholesky_lower_with_jitter<float>(
        MatrixMut<float>, MatrixMut<float>, const JitterPolicy&, CholeskyStage
    );
    template std::expected<double, GprError> cholesky_lower_with_jitter<double>(
        MatrixMut<double>, MatrixMut<double>, const JitterPolicy&, CholeskyStage
    );

    template std::expected<double, GprError> cholesky_lower_with_jitter<float>(
        MatrixMut<float>, const JitterPolicy&, CholeskyStage
    );
    template std::expected<double, GprError> cholesky_lower_with_jitter<double>(
        MatrixMut<double>, const JitterPolicy&, CholeskyStage
    );

    /// @brief Performs the forward solve in place for validated inputs.
    /// @pre The views must be nonempty, correctly strided, nonoverlapping and backed by valid storage.
    /// L must be square with finite lower entries and positive diagonal; RHS must be finite with matching rows.
    /// @tparam T Storage scalar type.
    /// @param[in] l Lower Cholesky factor.
    /// @param[in,out] rhs Right-hand sides overwritten with the solution.
    template <KernelScalarConcept T> void solve_lower_in_place_unchecked(MatrixRef<T> l, MatrixMut<T> rhs) noexcept
    {
        apply_tri_solve(l, rhs, TriSolveMode::Forward);
    }

    template void solve_lower_in_place_unchecked(MatrixRef<float>, MatrixMut<float>) noexcept;
    template void solve_lower_in_place_unchecked(MatrixRef<double>, MatrixMut<double>) noexcept;

    /// @brief Performs the backward solve in place for validated inputs.
    /// @pre The views must be nonempty, correctly strided, nonoverlapping and backed by valid storage.
    /// L must be square with finite lower entries and positive diagonal; RHS must be finite with matching rows.
    /// @tparam T Storage scalar type.
    /// @param[in] l Lower Cholesky factor.
    /// @param[in,out] rhs Right-hand sides overwritten with the solution.
    template <KernelScalarConcept T>
    void solve_lower_transpose_in_place_unchecked(MatrixRef<T> l, MatrixMut<T> rhs) noexcept
    {
        apply_tri_solve(l, rhs, TriSolveMode::Backward);
    }

    template void solve_lower_transpose_in_place_unchecked(MatrixRef<float>, MatrixMut<float>) noexcept;
    template void solve_lower_transpose_in_place_unchecked(MatrixRef<double>, MatrixMut<double>) noexcept;

    /// @brief Performs the llt solve in place for validated inputs.
    /// @pre The views must be nonempty, correctly strided, nonoverlapping and backed by valid storage.
    /// L must be square with finite lower entries and positive diagonal; RHS must be finite with matching rows.
    /// @tparam T Storage scalar type.
    /// @param[in] l Lower Cholesky factor.
    /// @param[in,out] rhs Right-hand sides overwritten with the solution.
    template <KernelScalarConcept T> void solve_llt_in_place_unchecked(MatrixRef<T> l, MatrixMut<T> rhs) noexcept
    {
        apply_tri_solve(l, rhs, TriSolveMode::Llt);
    }

    template void solve_llt_in_place_unchecked(MatrixRef<float>, MatrixMut<float>) noexcept;
    template void solve_llt_in_place_unchecked(MatrixRef<double>, MatrixMut<double>) noexcept;

    template std::expected<void, GprError> solve_lower_in_place<float>(MatrixRef<float>, MatrixMut<float>);
    template std::expected<void, GprError> solve_lower_in_place<double>(MatrixRef<double>, MatrixMut<double>);

    template std::expected<void, GprError> solve_lower_in_place<float>(MatrixRef<float>, std::span<float>);
    template std::expected<void, GprError> solve_lower_in_place<double>(MatrixRef<double>, std::span<double>);

    template std::expected<void, GprError> solve_lower_transpose_in_place<float>(MatrixRef<float>, MatrixMut<float>);
    template std::expected<void, GprError> solve_lower_transpose_in_place<double>(MatrixRef<double>, MatrixMut<double>);

    template std::expected<void, GprError> solve_lower_transpose_in_place<float>(MatrixRef<float>, std::span<float>);
    template std::expected<void, GprError> solve_lower_transpose_in_place<double>(MatrixRef<double>, std::span<double>);

    template std::expected<void, GprError> solve_llt_in_place<float>(MatrixRef<float>, MatrixMut<float>);
    template std::expected<void, GprError> solve_llt_in_place<double>(MatrixRef<double>, MatrixMut<double>);

    template std::expected<void, GprError> solve_llt_in_place<float>(MatrixRef<float>, std::span<float>);
    template std::expected<void, GprError> solve_llt_in_place<double>(MatrixRef<double>, std::span<double>);

    template std::expected<void, GprError> inv_diag_from_chol_l<float>(
        MatrixRef<float>, std::span<float>, MatrixMut<float>
    );
    template std::expected<void, GprError> inv_diag_from_chol_l<double>(
        MatrixRef<double>, std::span<double>, MatrixMut<double>
    );

    template std::expected<double, GprError> log_det_from_l<float>(MatrixRef<float>);
    template std::expected<double, GprError> log_det_from_l<double>(MatrixRef<double>);

    template std::expected<double, GprError> half_log_det_from_l<float>(MatrixRef<float>);
    template std::expected<double, GprError> half_log_det_from_l<double>(MatrixRef<double>);

}  // namespace cxxgpr::linalg
