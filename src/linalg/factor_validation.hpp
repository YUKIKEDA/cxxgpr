// SPDX-License-Identifier: Apache-2.0
/// @file factor_validation.hpp
/// @brief Internal forward solve for borrowed or already verified Cholesky factors.
#pragma once

#include "cxxgpr/linalg/cholesky.hpp"
#include "cxxgpr/linalg/jitter.hpp"

#include <expected>
#include <utility>

/// @brief Internal helpers for predicting with an owned Cholesky factor.
namespace cxxgpr::linalg::detail
{
    /// @brief Determines whether a factor needs its public input checks.
    enum class FactorValidation
    {
        /// @brief Check caller-supplied storage.
        Check,
        /// @brief The immutable model owns a finite factor with positive diagonal.
        AlreadyValidated
    };

    /// @brief Applies a forward solve, checking the right-hand side in both modes.
    /// @tparam T Storage scalar type.
    /// @param[in] l Lower Cholesky factor.
    /// @param[in,out] rhs Right-hand sides overwritten by solutions.
    /// @param[in] validation Provenance of the factor.
    /// @return Success or the public solve validation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> solve_lower(
        MatrixRef<T> l, MatrixMut<T> rhs, FactorValidation validation
    );

    /// @brief Computes `log|A| = sum_i 2 * log(L_ii)` using Neumaier compensated summation.
    /// @details Skips the full lower-triangle finiteness scan when `validation == FactorValidation::AlreadyValidated`,
    /// still checking each diagonal entry for finiteness and strict positivity in the summation loop.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in] l Square read-only lower Cholesky factor view with strictly positive finite diagonal.
    /// @param[in] validation Whether the factor lower triangle was already validated by the caller.
    /// @return Log-determinant of `L * L^T` in double precision, or `GprError` on invalid factor.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> log_det_from_l(MatrixRef<T> l, FactorValidation validation);

    /// @brief Factors `A` in place across the escalating jitter retry ladder, skipping the unjittered `j = 0` attempt.
    /// @details Validates views and lower-triangle finiteness, backs up `A` only when multiple retry steps exist,
    /// attempts the first retry step directly on `A`, and retries subsequent steps from backup with zero heap
    /// allocation per retry step.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Reassembled square matrix view `A` overwritten in place with `L`.
    /// @param[out] backup Preallocated `n x n` square backup buffer used when multiple retry steps exist.
    /// @param[in] policy Diagonal jitter escalation policy whose retry ladder is evaluated.
    /// @param[in] stage Factorization call site recorded in `CholeskyFailed` diagnostics.
    /// @return Accepted positive diagonal jitter, or `GprError` on invalid inputs or retry exhaustion.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> cholesky_lower_with_jitter_retries_only(
        MatrixMut<T> a, MatrixMut<T> backup, const JitterPolicy& policy, CholeskyStage stage = CholeskyStage::Fit
    );

    /// @brief Attempts in-place lower Cholesky factorization without allocating a `CholeskyFailed` error message.
    /// @details Validates matrix geometry and lower-triangle finiteness first, returning `false` on non-SPD failure
    /// without constructing a heap-allocated diagnostic string.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @param[in,out] a Square mutable matrix view overwritten in place with `L` on success.
    /// @return `true` if factorization succeeded with positive finite pivots, `false` if non-SPD, or `GprError` on
    /// invalid view or non-finite entries.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<bool, GprError> try_cholesky_lower_in_place(MatrixMut<T> a);

    /// @brief Factors preassembled `A` with hysteresis jitter retry, skipping speculative backup when `cached_jitter ==
    /// 0.0`.
    /// @details When `cached_jitter == 0.0` (or no retry steps exist), attempts unjittered
    /// `try_cholesky_lower_in_place` directly without copying `a` to `backup` or allocating error strings; only on
    /// non-SPD failure does it invoke `rebuild_a()` and delegate to `cholesky_lower_with_jitter_retries_only`. When
    /// `cached_jitter > 0.0`, uses the backup-first jitter path directly so ill-conditioned streaks avoid rebuilding
    /// `A`.
    /// @tparam T Floating-point kernel scalar type satisfying KernelScalarConcept.
    /// @tparam RebuildAFn Zero-allocation callable returning `std::expected<void, GprError>` that reassembles `A` in
    /// `a`.
    /// @param[in,out] a Square mutable matrix view containing `A = K + noise * I` on entry and `L` on success.
    /// @param[out] backup Preallocated `n x n` square backup buffer used when retrying jitter steps.
    /// @param[in,out] cached_jitter Prior accepted jitter in `FitBuffers`; updated in place on success.
    /// @param[in] policy Diagonal jitter escalation policy.
    /// @param[in] stage Factorization call site recorded in `CholeskyFailed` diagnostics.
    /// @param[in] rebuild_a Callable invoked only on rare unjittered failure when retries are enabled.
    /// @return Accepted diagonal jitter (`0.0` if unjittered succeeded), or `GprError` on failure.
    template <KernelScalarConcept T, typename RebuildAFn>
    [[nodiscard]] inline std::expected<double, GprError> factor_with_jitter_hysteresis(
        MatrixMut<T> a,
        MatrixMut<T> backup,
        double& cached_jitter,
        const JitterPolicy& policy,
        CholeskyStage stage,
        RebuildAFn&& rebuild_a
    )
    {
        const bool has_retries = policy.retry_schedule().next().has_value();
        if (!has_retries || cached_jitter == 0.0)
        {
            auto first = try_cholesky_lower_in_place(a);
            if (!first.has_value())
            {
                return std::unexpected(std::move(first).error());
            }
            if (*first)
            {
                cached_jitter = 0.0;
                return 0.0;
            }
            if (!has_retries)
            {
                return std::unexpected(GprError::cholesky_failed(0.0, a.rows(), stage));
            }
            if (auto rebuilt = rebuild_a(); !rebuilt.has_value())
            {
                return std::unexpected(std::move(rebuilt).error());
            }
            auto retry_res = cholesky_lower_with_jitter_retries_only(a, backup, policy, stage);
            if (!retry_res.has_value())
            {
                return std::unexpected(std::move(retry_res).error());
            }
            cached_jitter = *retry_res;
            return *retry_res;
        }
        auto jit_res = cholesky_lower_with_jitter(a, backup, policy, stage);
        if (!jit_res.has_value())
        {
            return std::unexpected(std::move(jit_res).error());
        }
        cached_jitter = *jit_res;
        return *jit_res;
    }
}  // namespace cxxgpr::linalg::detail
