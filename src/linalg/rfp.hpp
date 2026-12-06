// SPDX-License-Identifier: Apache-2.0
/// @file rfp.hpp
/// @brief Internal LAPACK Rectangular Full Packed (RFP) views, factorizations, triangular solves, and W computation.
/// @details Uses column-major normal lower RFP storage (`TRANSR='N'`, `UPLO='L'`) occupying `n * (n + 1) / 2` scalars
/// and dispatching across BuiltIn SIMD, OpenBLAS, and oneMKL BLAS-3 kernels without intermediate `n x n` heap
/// allocation.
#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/jitter.hpp"
#include "cxxgpr/precision/policy.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <utility>

#include "linalg/factor_validation.hpp"

/// @brief Internal Rectangular Full Packed linear algebra primitives for Exact GPR.
namespace cxxgpr::linalg::rfp
{

    /// @brief Computes `n * (n + 1) / 2` cleanly without `std::size_t` overflow.
    /// @param[in] n Square matrix order.
    /// @return Packed lower-triangular scalar count, or `SizeOverflow` on overflow.
    [[nodiscard]] inline std::expected<std::size_t, GprError> checked_rfp_size(std::size_t n) noexcept
    {
        return cxxgpr::packed_len(n);
    }

    /// @brief Returns `n * (n + 1) / 2` assuming non-overflowing `n`.
    /// @param[in] n Square matrix order validated via `checked_rfp_size`.
    /// @return Total scalar capacity of an order-`n` RFP buffer.
    [[nodiscard]] constexpr std::size_t rfp_size(std::size_t n) noexcept
    {
        return (n % 2U == 0U) ? ((n / 2U) * (n + 1U)) : (n * ((n + 1U) / 2U));
    }

    /// @brief Returns top-left partition order `n1 = ceil(n / 2)` for normal lower RFP storage.
    /// @param[in] n Matrix order.
    /// @return Order `(n + 1) / 2` of the leading lower-triangular block `A11`.
    [[nodiscard]] constexpr std::size_t rfp_split_n1(std::size_t n) noexcept
    {
        return (n + 1U) / 2U;
    }

    /// @brief Returns bottom-right partition order `k = floor(n / 2)` for normal lower RFP storage.
    /// @param[in] n Matrix order.
    /// @return Order `n / 2` of the transposed trailing block `T22 = A22^T`.
    [[nodiscard]] constexpr std::size_t rfp_split_k(std::size_t n) noexcept
    {
        return n / 2U;
    }

    /// @brief Returns the leading dimension (`n` if odd, `n + 1` if even) of the 2D RFP array view.
    /// @param[in] n Matrix order (`n >= 1`).
    /// @return Leading column stride of blocks `A11`, `A21`, and `T22`.
    [[nodiscard]] constexpr std::size_t rfp_lda(std::size_t n) noexcept
    {
        return ((n & 1U) != 0U) ? n : (n + 1U);
    }

    /// @brief Maps lower-triangular coordinates `(row, col)` with `row >= col` to LAPACK `TRANSR='N', UPLO='L'` index.
    /// @param[in] n Matrix order (`n >= 1`).
    /// @param[in] row Zero-based row index in `[col, n)`.
    /// @param[in] col Zero-based column index in `[0, n)`.
    /// @return Flat zero-based index in `[0, n * (n + 1) / 2)`.
    [[nodiscard]] constexpr std::size_t rfp_index(std::size_t n, std::size_t row, std::size_t col) noexcept
    {
        if ((n & 1U) != 0U)
        {
            const std::size_t n1 = (n + 1U) / 2U;
            if (col < n1)
            {
                return (col * n) + row;
            }
            return ((row - n1 + 1U) * n) + (col - n1);
        }
        const std::size_t k = n / 2U;
        const std::size_t lda = n + 1U;
        if (col < k)
        {
            return (col * lda) + row + 1U;
        }
        return ((row - k) * lda) + (col - k);
    }

    /// @brief Sub-block pointers and extents decomposing normal lower RFP storage (`A11`, `A21`, `T22 = A22^T`).
    /// @tparam Ptr Pointer type (`double*`, `const double*`, `float*`, or `const float*`).
    template <typename Ptr> struct RfpBlocks
    {
        /// @brief Lower-triangular top-left block `A11` of order `n1 x n1` (stride `lda`).
        Ptr a11{};
        /// @brief Rectangular bottom-left block `A21` of shape `k x n1` (stride `lda`).
        Ptr a21{};
        /// @brief Upper-triangular transposed bottom-right block `T22 = A22^T` of order `k x k` (stride `lda`).
        Ptr t22{};
        /// @brief Order of block `A11` (`(n + 1) / 2`).
        std::size_t n1{0U};
        /// @brief Order of block `T22` and row count of `A21` (`n / 2`).
        std::size_t k{0U};
        /// @brief Shared leading dimension (`n` for odd `n`, `n + 1` for even `n`).
        std::size_t lda{0U};
    };

    /// @brief Returns sub-block pointers and dimensions over a non-empty RFP array.
    /// @tparam Ptr Pointer element type.
    /// @param[in] arf Base pointer to `rfp_size(n)` scalars in normal lower RFP order.
    /// @param[in] n Square matrix order (`n >= 1`).
    /// @return Structured block pointers and strides for `A11`, `A21`, and `T22`.
    template <typename Ptr> [[nodiscard]] constexpr RfpBlocks<Ptr> rfp_blocks(Ptr arf, std::size_t n) noexcept
    {
        const std::size_t n1 = rfp_split_n1(n);
        const std::size_t k = rfp_split_k(n);
        const std::size_t lda = rfp_lda(n);
        if ((n & 1U) != 0U)
        {
            return {
                .a11 = arf,
                .a21 = arf + n1,
                .t22 = arf + n,
                .n1 = n1,
                .k = k,
                .lda = lda,
            };
        }
        return {
            .a11 = arf + 1U,
            .a21 = arf + k + 1U,
            .t22 = arf,
            .n1 = n1,
            .k = k,
            .lda = lda,
        };
    }

    /// @brief Immutable non-owning view over a symmetric or lower-triangular matrix stored in normal lower RFP layout.
    /// @tparam T Floating-point scalar type (`double` or `float`).
    template <KernelScalarConcept T> class RfpView
    {
    public:
        /// @brief Scalar element type stored in the view.
        using value_type = T;

        /// @brief Constructs an empty view pointing to null.
        constexpr RfpView() noexcept = default;

        /// @brief Wraps an existing RFP buffer of length at least `rfp_size(order)`.
        /// @param[in] data Pointer to the beginning of the RFP buffer (never owned).
        /// @param[in] order Square matrix dimension `n`.
        constexpr RfpView(const T* data, std::size_t order) noexcept : data_(data), order_(order) {}

        /// @brief Returns the base data pointer.
        /// @return Non-owning pointer to `data_[0]`, or null if empty.
        [[nodiscard]] constexpr const T* data() const noexcept { return data_; }

        /// @brief Returns the logical square matrix dimension `n`.
        /// @return Matrix order `n`.
        [[nodiscard]] constexpr std::size_t order() const noexcept { return order_; }

        /// @brief Returns the flat element count `n * (n + 1) / 2`.
        /// @return Element count in RFP representation.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return rfp_size(order_); }

        /// @brief Returns true when order is zero or data pointer is null.
        /// @return Empty status flag.
        [[nodiscard]] constexpr bool is_empty() const noexcept { return order_ == 0U || data_ == nullptr; }

        /// @brief Reads a lower-triangular entry `(row, col)` with `row >= col && row < order()`.
        /// @param[in] row Zero-based row index satisfying `row >= col`.
        /// @param[in] col Zero-based column index satisfying `col < order()`.
        /// @return Scalar entry stored at `(row, col)`.
        [[nodiscard]] constexpr T operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[rfp_index(order_, row, col)];
        }

        /// @brief Reads a symmetric entry `(row, col)` across either triangle (`row, col < order()`).
        /// @param[in] row Zero-based row index.
        /// @param[in] col Zero-based column index.
        /// @return Symmetric value stored at `(max(row, col), min(row, col))`.
        [[nodiscard]] constexpr T at_symmetric(std::size_t row, std::size_t col) const noexcept
        {
            return (row >= col) ? (*this)(row, col) : (*this)(col, row);
        }

        /// @brief Returns sub-block base pointers for BLAS-3 decomposition routines.
        /// @return Immutable `RfpBlocks<const T*>` covering `A11`, `A21`, and `T22`.
        [[nodiscard]] constexpr RfpBlocks<const T*> blocks() const noexcept { return rfp_blocks(data_, order_); }

    private:
        /// @brief Non-owning pointer to RFP scalar storage.
        const T* data_{nullptr};
        /// @brief Logical matrix order `n`.
        std::size_t order_{0U};
    };

    /// @brief Mutable non-owning view over a symmetric or lower-triangular matrix stored in normal lower RFP layout.
    /// @tparam T Floating-point scalar type (`double` or `float`).
    template <KernelScalarConcept T> class RfpMut
    {
    public:
        /// @brief Scalar element type stored in the view.
        using value_type = T;

        /// @brief Constructs an empty mutable view pointing to null.
        constexpr RfpMut() noexcept = default;

        /// @brief Wraps an existing mutable RFP buffer of length at least `rfp_size(order)`.
        /// @param[in] data Mutable pointer to the beginning of the RFP buffer (never owned).
        /// @param[in] order Square matrix dimension `n`.
        constexpr RfpMut(T* data, std::size_t order) noexcept : data_(data), order_(order) {}

        /// @brief Returns the mutable base data pointer.
        /// @return Non-owning mutable pointer to `data_[0]`, or null if empty.
        [[nodiscard]] constexpr T* data() const noexcept { return data_; }

        /// @brief Returns the logical square matrix dimension `n`.
        /// @return Matrix order `n`.
        [[nodiscard]] constexpr std::size_t order() const noexcept { return order_; }

        /// @brief Returns the flat element count `n * (n + 1) / 2`.
        /// @return Element count in RFP representation.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return rfp_size(order_); }

        /// @brief Returns true when order is zero or data pointer is null.
        /// @return Empty status flag.
        [[nodiscard]] constexpr bool is_empty() const noexcept { return order_ == 0U || data_ == nullptr; }

        /// @brief Converts this mutable view to a read-only `RfpView<T>` aliasing the same buffer.
        /// @return Read-only `RfpView<T>`.
        [[nodiscard]] constexpr RfpView<T> as_ref() const noexcept { return {data_, order_}; }

        /// @brief Implicit conversion to `RfpView<T>` for read-only consumers.
        /// @return Read-only `RfpView<T>` aliasing the same buffer.
        [[nodiscard]] constexpr operator RfpView<T>() const noexcept { return as_ref(); }

        /// @brief Reads or mutates a lower-triangular entry `(row, col)` with `row >= col && row < order()`.
        /// @param[in] row Zero-based row index satisfying `row >= col`.
        /// @param[in] col Zero-based column index satisfying `col < order()`.
        /// @return Mutable reference to the scalar at `(row, col)`.
        [[nodiscard]] constexpr T& operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[rfp_index(order_, row, col)];
        }

        /// @brief Returns mutable sub-block base pointers for BLAS-3 decomposition routines.
        /// @return Mutable `RfpBlocks<T*>` covering `A11`, `A21`, and `T22`.
        [[nodiscard]] constexpr RfpBlocks<T*> blocks() const noexcept { return rfp_blocks(data_, order_); }

    private:
        /// @brief Non-owning mutable pointer to RFP scalar storage.
        T* data_{nullptr};
        /// @brief Logical matrix order `n`.
        std::size_t order_{0U};
    };

    /// @brief Copies the lower triangle of a dense column-major matrix into normal lower RFP storage.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] dense Square dense input matrix view (reads only `row >= col`).
    /// @param[out] rfp Mutable RFP destination view of matching order.
    /// @return Empty expected on success, or `GprError` on empty, overflow, or shape mismatch.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> dense_lower_to_rfp(MatrixRef<T> dense, RfpMut<T> rfp);

    /// @brief Expands a normal lower RFP buffer into the lower triangle of a dense matrix, zeroing strictly upper
    /// entries.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] rfp Input RFP view of order `n`.
    /// @param[out] dense Mutable `n x n` dense column-major destination view.
    /// @return Empty expected on success, or `GprError` on empty, overflow, or shape mismatch.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_to_dense_lower(RfpView<T> rfp, MatrixMut<T> dense);

    /// @brief Verifies that every stored scalar in an RFP view is finite (`!NaN && !Inf`).
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a RFP matrix view to validate.
    /// @return Empty expected if all entries are finite, or `GprError`.
    template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> rfp_require_finite(RfpView<T> a);

    /// @brief Copies all `rfp_size(n)` scalars from `src` to `dst` (no-op when aliasing identically).
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] src Source RFP view.
    /// @param[out] dst Destination RFP view of matching order.
    /// @return Empty expected on success, or `GprError` on invalid views or order mismatch.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_copy(RfpView<T> src, RfpMut<T> dst);

    /// @brief Adds scalar `delta` to every diagonal entry of an RFP matrix in place.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Mutable RFP matrix view.
    /// @param[in] delta Finite scalar shift added to diagonal `(i, i)`.
    /// @return Empty expected on success, or `GprError` on invalid view or non-finite shift.
    template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> rfp_add_to_diag(RfpMut<T> a, T delta);

    /// @brief Computes `log |A| = 2 * sum_i log(L_ii)` from an RFP Cholesky factor via Neumaier summation.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in] validation Controls whether full-buffer finiteness check is run before diagonal summation.
    /// @return Log-determinant in double precision, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> rfp_log_det_from_l(
        RfpView<T> l, linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Computes deterministic full symmetric Frobenius inner product `<A, B>_F` between two RFP views.
    /// @details Counts diagonal entries once and off-diagonal entries twice in fixed ascending index order, supporting
    /// bitwise thread-count invariance across OpenMP thread counts.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a First symmetric RFP matrix view.
    /// @param[in] b Second symmetric RFP matrix view of matching order.
    /// @param[in,out] col_partials Optional caller scratch of length `>= a.order()` (reduces serially when sized).
    /// @return Symmetric Frobenius inner product `<A, B>_F` accumulated in double precision.
    template <KernelScalarConcept T>
    [[nodiscard]] double rfp_frobenius(RfpView<T> a, RfpView<T> b, std::span<double> col_partials) noexcept;

    /// @brief Evaluates symmetric matrix-vector product `y = alpha * A * x + beta * y` directly from RFP storage.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] a Symmetric RFP matrix view of order `n`.
    /// @param[in] alpha Multiplier for `A * x`.
    /// @param[in] x Contiguous input vector of length `n`.
    /// @param[in] beta Multiplier for existing entries of `y`.
    /// @param[in,out] y Contiguous output vector of length `n`.
    /// @return Empty expected on success, or `GprError` on invalid views or non-finite inputs.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_symv(
        RfpView<T> a, T alpha, std::span<const T> x, T beta, std::span<T> y
    );

    /// @brief Computes exact promoted residual `r = y - A_f32 * alpha` and `||A_f32||_inf` directly from float RFP
    /// storage with zero heap allocations.
    /// @param[in] a_f32 Symmetric float RFP matrix view of order `n`.
    /// @param[in] alpha Double iterate vector of length `n`.
    /// @param[in] y Double right-hand side vector of length `n`.
    /// @param[out] residual Output double residual vector of length `n`.
    /// @param[in,out] row_abs_scratch Caller scratch of length `>= n` for row absolute sums.
    /// @param[in,out] sum_scratch Caller scratch of length `>= n` for promoted matrix-vector product.
    /// @return Operator infinity norm `||A_f32||_inf` on success, or `GprError`.
    [[nodiscard]] std::expected<double, GprError> rfp_promoted_residual_into(
        RfpView<float> a_f32,
        std::span<const double> alpha,
        std::span<const double> y,
        std::span<double> residual,
        std::span<double> row_abs_scratch,
        std::span<double> sum_scratch
    );

    /// @brief Attempts in-place RFP Cholesky factorization without allocating diagnostic strings on non-SPD failure.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Symmetric RFP matrix overwritten in place with its RFP Cholesky factor on success.
    /// @return `true` on success, `false` if non-SPD, or `GprError` on empty/overflow/non-finite inputs.
    template <KernelScalarConcept T> [[nodiscard]] std::expected<bool, GprError> rfp_try_cholesky_in_place(RfpMut<T> a);

    /// @brief Performs in-place RFP Cholesky factorization, returning `CholeskyFailed` if not SPD.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Symmetric RFP matrix overwritten in place with its RFP Cholesky factor on success.
    /// @param[in] stage Factorization call site recorded in diagnostics.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_cholesky_in_place(
        RfpMut<T> a, CholeskyStage stage = CholeskyStage::Fit
    );

    /// @brief Factors RFP matrix `a` with escalating diagonal jitter using `backup` on retries.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Symmetric RFP matrix overwritten with the factored Cholesky factor on success.
    /// @param[out] backup Preallocated RFP backup buffer used across retry steps.
    /// @param[in] policy Diagonal jitter escalation policy.
    /// @param[in] stage Factorization call site recorded in diagnostics.
    /// @return Adopted diagonal jitter (`0.0` if unjittered succeeded), or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> rfp_cholesky_with_jitter(
        RfpMut<T> a, RfpMut<T> backup, const JitterPolicy& policy, CholeskyStage stage = CholeskyStage::Fit
    );

    /// @brief Factors reassembled RFP matrix `a` across the escalating jitter retry ladder, skipping `j = 0`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in,out] a Reassembled RFP matrix overwritten with the factored Cholesky factor on success.
    /// @param[out] backup Preallocated RFP backup buffer used when multiple retry steps exist.
    /// @param[in] policy Diagonal jitter escalation policy.
    /// @param[in] stage Factorization call site recorded in diagnostics.
    /// @return Accepted positive diagonal jitter, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only(
        RfpMut<T> a, RfpMut<T> backup, const JitterPolicy& policy, CholeskyStage stage = CholeskyStage::Fit
    );

    /// @brief Factors preassembled RFP matrix `a` with hysteresis jitter retry, skipping speculative backup when
    /// `cached_jitter == 0.0`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @tparam RebuildAFn Zero-allocation callable returning `std::expected<void, GprError>` that reassembles `A`.
    /// @param[in,out] a Mutable RFP matrix holding `A` on entry and factored RFP `L` on success.
    /// @param[out] backup Preallocated RFP backup buffer used when retrying jitter steps.
    /// @param[in,out] cached_jitter Prior accepted jitter updated in place on success.
    /// @param[in] policy Diagonal jitter escalation policy.
    /// @param[in] stage Factorization call site recorded in diagnostics.
    /// @param[in] rebuild_a Callable invoked only on rare unjittered failure when retries are enabled.
    /// @return Accepted diagonal jitter (`0.0` if unjittered succeeded), or `GprError`.
    template <KernelScalarConcept T, typename RebuildAFn>
    [[nodiscard]] inline std::expected<double, GprError> rfp_factor_with_jitter_hysteresis(
        RfpMut<T> a,
        RfpMut<T> backup,
        double& cached_jitter,
        const JitterPolicy& policy,
        CholeskyStage stage,
        RebuildAFn&& rebuild_a
    )
    {
        const bool has_retries = policy.retry_schedule().next().has_value();
        if (!has_retries || cached_jitter == 0.0)
        {
            auto first = rfp_try_cholesky_in_place(a);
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
                return std::unexpected(GprError::cholesky_failed(0.0, a.order(), stage));
            }
            if (auto rebuilt = rebuild_a(); !rebuilt.has_value())
            {
                return std::unexpected(std::move(rebuilt).error());
            }
            auto retry_res = rfp_cholesky_with_jitter_retries_only(a, backup, policy, stage);
            if (!retry_res.has_value())
            {
                return std::unexpected(std::move(retry_res).error());
            }
            cached_jitter = *retry_res;
            return *retry_res;
        }
        auto jit_res = rfp_cholesky_with_jitter(a, backup, policy, stage);
        if (!jit_res.has_value())
        {
            return std::unexpected(std::move(jit_res).error());
        }
        cached_jitter = *jit_res;
        return *jit_res;
    }

    /// @brief Solves `L * X = B` in place given an RFP Cholesky factor `L` and column-major right-hand side `rhs`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Column-major right-hand side matrix overwritten with solution `X`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l,
        MatrixMut<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Vector overload solving `L * x = b` in place from an RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Right-hand side vector overwritten in place with `x`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l,
        std::span<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Solves `L^T * X = B` in place given an RFP Cholesky factor `L` and column-major right-hand side `rhs`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Column-major right-hand side matrix overwritten with solution `X`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_transpose_in_place(
        RfpView<T> l,
        MatrixMut<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Vector overload solving `L^T * x = b` in place from an RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Right-hand side vector overwritten in place with `x`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_transpose_in_place(
        RfpView<T> l,
        std::span<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Solves `(L * L^T) * X = B` in place given an RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Column-major right-hand side matrix overwritten with solution `X`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l,
        MatrixMut<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Vector overload solving `(L * L^T) * x = b` in place given an RFP Cholesky factor `L`.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Read-only RFP Cholesky factor view.
    /// @param[in,out] rhs Right-hand side vector overwritten in place with `x`.
    /// @param[in] validation Controls whether factor validation runs before solving.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l,
        std::span<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Computes `W = alpha * alpha^T - (L * L^T)^-1` directly into RFP storage without `n x n` scratch.
    /// @details Supports both in-place (`w_out.data() == l.data()`) and out-of-place execution.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Input RFP Cholesky factor view.
    /// @param[in] alpha Weight vector `A^-1 * y` of length `n`.
    /// @param[out] w_out Mutable RFP destination view receiving `W` (may alias `l`).
    /// @param[in] validation Controls whether factor validation runs prior to inversion.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_compute_w(
        RfpView<T> l,
        std::span<const T> alpha,
        RfpMut<T> w_out,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief Computes the inverse diagonal `(A^-1)_ii = ||L^-1 e_i||_2^2` in double precision using an RFP scratch.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] l Input RFP Cholesky factor view of order `n`.
    /// @param[out] z_rfp_scratch Preallocated RFP scratch of order `n` overwritten with `Z = L^-1` (may alias
    /// non-aliasing copy).
    /// @param[out] out_diag Output span of length `n` receiving diagonal entries of `A^-1`.
    /// @param[in] validation Controls whether factor validation runs before inversion.
    /// @return Empty expected on success, or `GprError`.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_inv_diag_from_l(
        RfpView<T> l,
        RfpMut<T> z_rfp_scratch,
        std::span<double> out_diag,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    extern template std::expected<void, GprError> dense_lower_to_rfp<double>(MatrixRef<double>, RfpMut<double>);
    extern template std::expected<void, GprError> dense_lower_to_rfp<float>(MatrixRef<float>, RfpMut<float>);

    extern template std::expected<void, GprError> rfp_to_dense_lower<double>(RfpView<double>, MatrixMut<double>);
    extern template std::expected<void, GprError> rfp_to_dense_lower<float>(RfpView<float>, MatrixMut<float>);

    extern template std::expected<void, GprError> rfp_require_finite<double>(RfpView<double>);
    extern template std::expected<void, GprError> rfp_require_finite<float>(RfpView<float>);

    extern template std::expected<void, GprError> rfp_copy<double>(RfpView<double>, RfpMut<double>);
    extern template std::expected<void, GprError> rfp_copy<float>(RfpView<float>, RfpMut<float>);

    extern template std::expected<void, GprError> rfp_add_to_diag<double>(RfpMut<double>, double);
    extern template std::expected<void, GprError> rfp_add_to_diag<float>(RfpMut<float>, float);

    extern template std::expected<double, GprError> rfp_log_det_from_l<double>(
        RfpView<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<double, GprError> rfp_log_det_from_l<float>(
        RfpView<float>, linalg::detail::FactorValidation
    );

    extern template double rfp_frobenius<double>(RfpView<double>, RfpView<double>, std::span<double>) noexcept;
    extern template double rfp_frobenius<float>(RfpView<float>, RfpView<float>, std::span<double>) noexcept;

    extern template std::expected<void, GprError> rfp_symv<double>(
        RfpView<double>, double, std::span<const double>, double, std::span<double>
    );
    extern template std::expected<void, GprError> rfp_symv<float>(
        RfpView<float>, float, std::span<const float>, float, std::span<float>
    );

    extern template std::expected<bool, GprError> rfp_try_cholesky_in_place<double>(RfpMut<double>);
    extern template std::expected<bool, GprError> rfp_try_cholesky_in_place<float>(RfpMut<float>);

    extern template std::expected<void, GprError> rfp_cholesky_in_place<double>(RfpMut<double>, CholeskyStage);
    extern template std::expected<void, GprError> rfp_cholesky_in_place<float>(RfpMut<float>, CholeskyStage);

    extern template std::expected<double, GprError> rfp_cholesky_with_jitter<double>(
        RfpMut<double>, RfpMut<double>, const JitterPolicy&, CholeskyStage
    );
    extern template std::expected<double, GprError> rfp_cholesky_with_jitter<float>(
        RfpMut<float>, RfpMut<float>, const JitterPolicy&, CholeskyStage
    );

    extern template std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only<double>(
        RfpMut<double>, RfpMut<double>, const JitterPolicy&, CholeskyStage
    );
    extern template std::expected<double, GprError> rfp_cholesky_with_jitter_retries_only<float>(
        RfpMut<float>, RfpMut<float>, const JitterPolicy&, CholeskyStage
    );

    extern template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_transpose_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_compute_w<double>(
        RfpView<double>, std::span<const double>, RfpMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_compute_w<float>(
        RfpView<float>, std::span<const float>, RfpMut<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_inv_diag_from_l<double>(
        RfpView<double>, RfpMut<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_inv_diag_from_l<float>(
        RfpView<float>, RfpMut<float>, std::span<double>, linalg::detail::FactorValidation
    );

}  // namespace cxxgpr::linalg::rfp
