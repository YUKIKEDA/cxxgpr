// SPDX-License-Identifier: Apache-2.0
/// @file compiled.cpp
/// @brief Execution-layer compiled kernel tree evaluation, differentiation, and adjoint walks.
/// @details Implements `NestedBuffers`, associative sum/product flattening inside `CompiledKernel::Impl`, cached and
/// uncached kernel Gram evaluation, analytical first and second log-hyperparameter derivatives, `keep_plan` factor Gram
/// retention, and single-pass `weighted_grads` reverse contraction walks.

#include "cxxgpr/kernel/compiled.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <variant>

#include "core/noinline.hpp"
#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/rfp.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief Root namespace for the cxxgpr library.
namespace cxxgpr
{

    namespace
    {

        /// @brief Returns true if evaluating `leaf` can consume a shared scalar squared-distance cache.
        /// @details Isotropic distance leaves and `CustomKernel` read scalar squared distances; coordinate-only and
        /// constant/white leaves do not.
        /// @param[in] leaf Kernel leaf variant.
        /// @return True when `leaf` consumes scalar squared distances.
        [[nodiscard]] bool leaf_reads_distances(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfKernel>(leaf) || std::holds_alternative<MaternKernel>(leaf)
                || std::holds_alternative<PeriodicKernel>(leaf) || std::holds_alternative<RationalQuadraticKernel>(leaf)
                || std::holds_alternative<CustomKernel>(leaf);
        }

        /// @brief Returns true if evaluating `leaf` can consume packed per-dimension ARD squared differences.
        /// @details Matches `RbfArdKernel`, `MaternArdKernel`, and `RationalQuadraticArdKernel`.
        /// @param[in] leaf Kernel leaf variant.
        /// @return True when `leaf` consumes packed ARD squared differences.
        [[nodiscard]] bool leaf_needs_ard(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfArdKernel>(leaf) || std::holds_alternative<MaternArdKernel>(leaf)
                || std::holds_alternative<RationalQuadraticArdKernel>(leaf);
        }

        /// @brief Combines two leaf or subtree `CoordMode` values across composition operators.
        /// @details `Either` acts as an identity element, matching modes preserve themselves, and conflicting
        /// `Dist` and `Points` requirements promote to `CoordMode::Mixed`.
        /// @param[in] a First child coordinate mode.
        /// @param[in] b Second child coordinate mode.
        /// @return Combined `CoordMode` for the parent node.
        [[nodiscard]] CoordMode combine_coord_mode(CoordMode a, CoordMode b) noexcept
        {
            // Either is neutral under + and *; distinct Dist and Points modes combine into Mixed.
            if (a == b)
            {
                return a;
            }
            if (a == CoordMode::Either)
            {
                return b;
            }
            if (b == CoordMode::Either)
            {
                return a;
            }
            return CoordMode::Mixed;
        }

        /// @brief Populates a full symmetric squared Euclidean distance matrix from training points `x`.
        /// @details Sets diagonal entries to zero and computes each strictly lower-triangular pair once before
        /// mirroring to the upper triangle.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[out] dist Target square squared-distance matrix of shape `(n, n)`.
        template <KernelScalarConcept T> void fill_square_sq_dist(MatrixRef<T> x, MatrixMut<T> dist) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            if (n == 0U || d == 0U)
            {
                return;
            }
            auto run_lower = [&](std::size_t col_begin, std::size_t col_end)
            {
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    const std::size_t len = n - col;
                    T* col_ptr = &dist(col, col);
                    detail::set_scaled_sq_diff_slice(col_ptr, x.col(0U).data() + col, x(col, 0U), T{1}, len);
                    for (std::size_t k = 1U; k < d; ++k)
                    {
                        detail::add_scaled_sq_diff_slice(col_ptr, x.col(k).data() + col, x(col, k), T{1}, len);
                    }
                    dist(col, col) = T{0};
                }
            };
            if (n >= 256U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, run_lower);
            }
            else
            {
                run_lower(0U, n);
            }
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    const std::size_t r1 = row;
                    const std::size_t r2 = col;
                    dist(r2, r1) = dist(r1, r2);
                }
            }
        }

        /// @brief Populates a rectangular cross squared Euclidean distance matrix between `x1` and `x2`.
        /// @details Vectorizes each column slice along feature dimensions using `set_scaled_sq_diff_slice` and
        /// `add_scaled_sq_diff_slice`, parallelizing across columns when `(x1.rows() * x2.rows()) >= 65536U`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[out] dist Target rectangular squared-distance matrix of shape `(n1, n2)`.
        template <KernelScalarConcept T>
        void fill_cross_sq_dist(MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> dist) noexcept
        {
            const std::size_t n1 = x1.rows();
            const std::size_t n2 = x2.rows();
            const std::size_t d = x1.cols();
            if (n1 == 0U || n2 == 0U || d == 0U)
            {
                return;
            }
            const auto n2_s = static_cast<std::ptrdiff_t>(n2);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n1 * n2) >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n2_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                T* col_ptr = &dist(0U, col);
                detail::set_scaled_sq_diff_slice(col_ptr, x1.col(0U).data(), x2(col, 0U), T{1}, n1);
                for (std::size_t k = 1U; k < d; ++k)
                {
                    detail::add_scaled_sq_diff_slice(col_ptr, x1.col(k).data(), x2(col, k), T{1}, n1);
                }
            }
        }

        /// @brief Validates that every entry of a column-major matrix view is finite using branchless SSE2 scans.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] mat Matrix view whose entries are inspected in column-major order.
        /// @return Empty expected when all entries are finite, or `GprErrorCode::NonFiniteInput`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_matrix_finite_simd(MatrixRef<T> mat)
        {
            if (mat.is_contiguous())
            {
                if (!detail::all_finite_slice(mat.data(), mat.rows() * mat.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < mat.cols(); ++col)
            {
                if (!detail::all_finite_slice(mat.col(col).data(), mat.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates that a scratch matrix matches `out` shape and does not alias `out`.
        /// @details Returns `WorkspaceTooSmall` if dimensions differ and `InvalidConfig` on pointer aliasing.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] out Reference output matrix view whose dimensions must be matched.
        /// @param[in] scratch Mutable scratch matrix view to check.
        /// @return Empty expected on success, or workspace/aliasing error.
        /// @retval GprErrorCode::WorkspaceTooSmall If `scratch` rows or columns differ from `out`.
        /// @retval GprErrorCode::InvalidConfig If `scratch.data() == out.data()`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError>
            require_scratch(MatrixRef<T> out, MatrixMut<T> scratch, std::string_view /*label*/)
        {
            if (scratch.rows() != out.rows() || scratch.cols() != out.cols())
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            if (scratch.data() == out.data())
            {
                return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
            }
            return {};
        }

        /// @brief Applies an element-wise binary mutation `op(dst(row, col), src(row, col))` over `uplo`.
        /// @details Uses area-balanced `linalg::parallel_for_lower_blocks` (`n_cols >= 384U`) for square `Lower`
        /// matrices and column-parallel OpenMP (`n_cols >= 384U`) for `Upper` or `Full`.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam Op Callable mutating `T& dst_elem` using `T src_elem`.
        /// @param[in,out] dst Destination matrix updated in place.
        /// @param[in] src Source matrix read over the active region.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        /// @param[in] op Element-wise update functor.
        template <KernelScalarConcept T, typename Op>
        void apply_binary_op(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo, Op&& op) noexcept
        {
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            // Restrict updates to the active triangle on square outputs and parallelize disjoint columns.
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                auto run_lower = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        for (std::size_t row = col; row < n_rows; ++row)
                        {
                            op(dst(row, col), src(row, col));
                        }
                    }
                };
                if (n_cols >= 384U)
                {
                    linalg::parallel_for_lower_blocks(n_cols, 0U, run_lower);
                }
                else
                {
                    run_lower(0U, n_cols);
                }
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            if (uplo == Triangle::Upper && n_rows == n_cols)
            {
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
                for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                {
                    const auto col = static_cast<std::size_t>(col_s);
                    for (std::size_t row = 0; row <= col; ++row)
                    {
                        op(dst(row, col), src(row, col));
                    }
                }
                return;
            }
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    op(dst(row, col), src(row, col));
                }
            }
        }

        /// @brief Copies `src` into `dst` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel assignment to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[out] dst Destination matrix.
        /// @param[in] src Source matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void copy_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d = s; });
        }

        /// @brief Accumulates `dst += src` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel addition to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Destination matrix accumulated in place.
        /// @param[in] src Summand matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void add_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d += s; });
        }

        /// @brief Accumulates Hadamard product `dst *= src` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel element-wise multiplication to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Destination matrix scaled in place.
        /// @param[in] src Multiplier matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void mul_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d *= s; });
        }

        /// @brief Multiplies the lower triangle (including diagonal) of `dst` by scalar `scale`.
        /// @details Uses vectorized `scale_set_slice` per contiguous column slice and area-balanced OpenMP (`n >=
        /// 384U`).
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Square matrix whose lower triangle is scaled in place.
        /// @param[in] scale Scalar multiplier.
        template <KernelScalarConcept T> void scale_lower(MatrixMut<T> dst, T scale) noexcept
        {
            const std::size_t n = dst.rows();
            auto run_range = [&](std::size_t col_begin, std::size_t col_end)
            {
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    T* const col_ptr = &dst(col, col);
                    detail::scale_set_slice(col_ptr, col_ptr, scale, n - col);
                }
            };
            if (n >= 384U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, run_range);
            }
            else
            {
                run_range(0U, n);
            }
        }

        /// @brief Scales all active entries in `dst` over `uplo` by scalar `scale` in place.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Target matrix view scaled in place.
        /// @param[in] scale Scalar multiplier (returns immediately when `scale == 1`).
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void scale_region(MatrixMut<T> dst, T scale, Triangle uplo) noexcept
        {
            if (scale == T{1})
            {
                return;
            }
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                scale_lower(dst, scale);
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const std::size_t len = (uplo == Triangle::Upper && n_rows == n_cols) ? (col + 1U) : n_rows;
                T* const col_ptr = &dst(0U, col);
                detail::scale_set_slice(col_ptr, col_ptr, scale, len);
            }
        }

        /// @brief Populates all active entries in `dst` over `uplo` with scalar constant `val`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[out] dst Destination matrix view populated in place.
        /// @param[in] val Constant fill scalar.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void fill_region(MatrixMut<T> dst, T val, Triangle uplo) noexcept
        {
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                auto run_range = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        std::fill_n(&dst(col, col), n_rows - col, val);
                    }
                };
                if (n_cols >= 384U)
                {
                    linalg::parallel_for_lower_blocks(n_cols, 0U, run_range);
                }
                else
                {
                    run_range(0U, n_cols);
                }
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const std::size_t len = (uplo == Triangle::Upper && n_rows == n_cols) ? (col + 1U) : n_rows;
                std::fill_n(&dst(0U, col), len, val);
            }
        }

        /// @brief Computes the symmetric Frobenius inner product $\langle A, B \rangle_F$ from lower triangles.
        /// @details Evaluates each column's `diag + 2 * strictly_lower` inner product in `double` across OpenMP
        /// workers (`n >= 384U`) into `col_partials`, then reduces `col_partials` serially in ascending column index
        /// order so the floating-point result is bit-for-bit independent of thread count.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] a First symmetric matrix (only lower triangle read).
        /// @param[in] b Second symmetric matrix (only lower triangle read).
        /// @param[in,out] col_partials Pre-allocated per-column partial sum buffer of length at least `a.rows()`.
        /// @return Full symmetric Frobenius inner product in `double`.
        template <KernelScalarConcept T>
        [[nodiscard]] double lower_frobenius(MatrixRef<T> a, MatrixRef<T> b, std::span<double> col_partials) noexcept
        {
            const std::size_t n = a.rows();
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
            // Compute column-wise symmetric contributions (diag + 2 * strictly lower) in parallel.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const double diag = static_cast<double>(a(col, col)) * static_cast<double>(b(col, col));
                double off = 0.0;
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    off += static_cast<double>(a(row, col)) * static_cast<double>(b(row, col));
                }
                col_partials[col] = diag + (2.0 * off);
            }
            // Reduce column partials serially in ascending column order for bit-identical OpenMP determinism.
            double total = 0.0;
            for (std::size_t col = 0; col < n; ++col)
            {
                total += col_partials[col];
            }
            return total;
        }

        /// @brief Computes the sum of all entries $\sum_{i,j} W_{ij}$ of a symmetric matrix from its lower triangle.
        /// @details Used to contract against constant matrices (`ConstantKernel`). Computes column-wise partials in
        /// parallel (`n >= 384U`) and sums them serially in ascending column order for deterministic OpenMP reductions.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] w Symmetric matrix whose lower triangle is summed.
        /// @param[in,out] col_partials Pre-allocated per-column partial sum buffer of length at least `w.rows()`.
        /// @return Sum of all $n^2$ symmetric entries in `double`.
        template <KernelScalarConcept T>
        [[nodiscard]] double lower_sum(MatrixRef<T> w, std::span<double> col_partials) noexcept
        {
            const std::size_t n = w.rows();
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
            // Accumulate diag + 2 * strictly lower per column in parallel.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const auto diag = static_cast<double>(w(col, col));
                double off = 0.0;
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    off += static_cast<double>(w(row, col));
                }
                col_partials[col] = diag + (2.0 * off);
            }
            // Reduce column partials serially in ascending column order for bit-identical results.
            double total = 0.0;
            for (std::size_t col = 0; col < n; ++col)
            {
                total += col_partials[col];
            }
            return total;
        }

        /// @brief Computes the trace $\sum_i W_{ii}$ from the diagonal of `w`.
        /// @details Used to contract against `WhiteKernel`, whose derivative is nonzero only on the diagonal.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] w Symmetric square matrix.
        /// @return Sum of diagonal entries in `double`.
        template <KernelScalarConcept T> [[nodiscard]] double lower_diag_sum(MatrixRef<T> w) noexcept
        {
            const std::size_t n = w.rows();
            double total = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                total += static_cast<double>(w(i, i));
            }
            return total;
        }

    }  // namespace

    // --- NestedBuffers ---

    /// @brief Constructs `depth` contiguous intermediate matrix buffers of shape `rows x cols`.
    /// @details Delegates capacity allocation to `resize`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested buffer levels to allocate.
    /// @param[in] rows Row capacity per buffer level.
    /// @param[in] cols Column capacity per buffer level.
    template <KernelScalarConcept T>
    NestedBuffers<T>::NestedBuffers(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        resize(depth, rows, cols);
    }

    /// @brief Reconfigures nested buffer dimensions and grows backing storage monotonically if needed.
    /// @details Never shrinks existing capacity so repeated resize calls for smaller subproblems avoid reallocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested buffer levels.
    /// @param[in] rows Row dimension per level.
    /// @param[in] cols Column dimension per level.
    template <KernelScalarConcept T>
    void NestedBuffers<T>::resize(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        depth_ = depth;
        rows_ = rows;
        cols_ = cols;
        // Grow storage monotonically so smaller sub-problems reuse already allocated capacity.
        const std::size_t needed = depth * rows * cols;
        if (storage_.size() < needed)
        {
            storage_.resize(needed);
        }
    }

    /// @brief Returns a mutable column-major view into buffer level `index`.
    /// @details Indexes into the contiguous slab at `index * rows_ * cols_` with shape `(rows, cols)` and stride
    /// `rows`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] index Zero-based buffer level index (`< depth()`).
    /// @param[in] rows Active view row count (`<= rows()`).
    /// @param[in] cols Active view column count (`<= cols()`).
    /// @return Mutable matrix view backed by level `index`.
    template <KernelScalarConcept T>
    MatrixMut<T> NestedBuffers<T>::level(std::size_t index, std::size_t rows, std::size_t cols)
    {
        T* ptr = storage_.data() + (index * rows_ * cols_);
        return {ptr, rows, cols, rows};
    }

    /// @brief Allocates or resizes packed RFP nested scratch buffers for the specified depth and matrix order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested RFP levels required by composite terms.
    /// @param[in] order Matrix order `n` determining per-level packed length `rfp_size(n)`.
    template <KernelScalarConcept T> void NestedBuffers<T>::resize_rfp(std::size_t depth, std::size_t order)
    {
        rfp_depth_ = depth;
        rfp_stride_ = rfp_size(order);
        const std::size_t needed = rfp_depth_ * rfp_stride_;
        if (rfp_storage_.size() < needed)
        {
            rfp_storage_.resize(needed);
        }
    }

    /// @brief Returns a mutable normal lower RFP view for nested buffer `index`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] index Zero-based nested RFP slot index.
    /// @param[in] order Matrix order `n` of the RFP view.
    /// @return Mutable `RfpMut<T>` backed by level `index`.
    template <KernelScalarConcept T> RfpMut<T> NestedBuffers<T>::rfp_level(std::size_t index, std::size_t order)
    {
        T* ptr = rfp_storage_.data() + (index * rfp_stride_);
        return {ptr, order};
    }

    /// @brief Internal flattened tree representation and evaluation engine for `CompiledKernel<T>`.
    /// @details Compiles nested `KernelSpec` sum/product trees into associatively flattened `SumTerm` and
    /// `ProductTerm` nodes, binds hyperparameters in depth-first left-to-right order, caches ARD lengthscales for
    /// zero-allocation evaluation, and implements value, gradient, Hessian, `keep_plan`, and `weighted_grads` passes.
    /// @tparam T Storage floating-point scalar type.
    template <KernelScalarConcept T> struct CompiledKernel<T>::Impl
    {
        /// @brief Flattened reference to a single compiled kernel leaf and its parameter slice.
        /// @details Maps a leaf slot into the contiguous `leaves` vector and the global parameter vector range.
        struct LeafRef
        {
            /// @brief Zero-based index into `Impl::leaves`.
            std::size_t leaf_idx = 0;
            /// @brief Starting index of this leaf's hyperparameters in the global parameter vector.
            std::size_t param_begin = 0;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0;
        };

        /// @brief Forward declaration of a flattened additive composite node.
        struct SumTerm;
        /// @brief Forward declaration of a flattened multiplicative composite node.
        struct ProductTerm;
        /// @brief Variant representing a compiled kernel AST node (`LeafRef`, `SumTerm`, or `ProductTerm`).
        using Term = std::variant<LeafRef, SumTerm, ProductTerm>;

        /// @brief Associatively flattened additive composite kernel term.
        /// @details Holds non-sum summands collected in left-to-right order along with the half-open global parameter
        /// range `[param_begin, param_end)` covered by all summands.
        struct SumTerm
        {
            /// @brief Child terms to be summed element-wise.
            std::vector<Term> terms;
            /// @brief Inclusive start index of hyperparameters owned by this subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of hyperparameters owned by this subtree.
            std::size_t param_end = 0;
        };

        /// @brief Associatively flattened multiplicative composite kernel term.
        /// @details Holds non-product factors collected in left-to-right order along with the half-open global
        /// parameter range `[param_begin, param_end)` covered by all factors.
        struct ProductTerm
        {
            /// @brief Child terms to be multiplied element-wise.
            std::vector<Term> terms;
            /// @brief Inclusive start index of hyperparameters owned by this subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of hyperparameters owned by this subtree.
            std::size_t param_end = 0;
        };

        /// @brief Sentinel slot index denoting a non-ARD kernel leaf.
        static constexpr std::size_t k_no_ard_slot = ~std::size_t{0};

        /// @brief Compiled leaf kernels stored in depth-first left-to-right evaluation order.
        std::vector<KernelLeaf> leaves;
        /// @brief Pre-extracted ARD lengthscale vectors per leaf to avoid heap allocations in hot loops.
        std::vector<std::vector<double>> cached_ls;
        /// @brief ARD leaf slot mapping in [0, ard_leaf_count) per leaf, or k_no_ard_slot if non-ARD.
        std::vector<std::size_t> leaf_ard_slots;
        /// @brief Feature dimension count per leaf for ARD leaves, or 0 for non-ARD leaves.
        std::vector<std::size_t> leaf_dims;
        /// @brief Number of ARD kernel leaves in `leaves`.
        std::size_t ard_leaf_count = 0;
        /// @brief Global-to-leaf hyperparameter bindings in depth-first left-to-right order.
        std::vector<ParameterBinding> bindings;
        /// @brief Root compiled AST node.
        Term root;
        /// @brief Input coordinate requirement inferred across all leaves.
        CoordMode coord_mode = CoordMode::Either;
        /// @brief Minimum number of nested `n x n` (or `n1 x n2`) buffers needed for tree evaluation.
        std::size_t nested_depth = 0;
        /// @brief Exponential evaluation backend used by built-in leaves.
        KernelExp exp_mode = KernelExp::Accurate;
        /// @brief True if at least one leaf can consume scalar squared-distance caches.
        bool reads_dist = false;
        /// @brief True if at least one leaf can consume packed per-dimension ARD squared differences.
        bool needs_ard = false;

        /// @brief Default-constructs an empty compiled implementation.
        Impl() = default;

        /// @brief Copy-constructs a compiled implementation iteratively so deep ASTs do not overflow the stack.
        /// @param[in] other Source compiled implementation.
        Impl(const Impl& other) :
            leaves(other.leaves),
            cached_ls(other.cached_ls),
            leaf_ard_slots(other.leaf_ard_slots),
            leaf_dims(other.leaf_dims),
            ard_leaf_count(other.ard_leaf_count),
            bindings(other.bindings),
            root(clone_term_iterative(other.root)),
            coord_mode(other.coord_mode),
            nested_depth(other.nested_depth),
            exp_mode(other.exp_mode),
            reads_dist(other.reads_dist),
            needs_ard(other.needs_ard)
        {
        }

        /// @brief Move-constructs a compiled implementation.
        Impl(Impl&&) noexcept = default;

        /// @brief Copy-assigns a compiled implementation iteratively.
        /// @param[in] other Source compiled implementation.
        /// @return Reference to *this.
        Impl& operator=(const Impl& other)
        {
            if (this == &other)
            {
                return *this;
            }
            Impl copy(other);
            *this = std::move(copy);
            return *this;
        }

        /// @brief Move-assigns a compiled implementation.
        /// @return Reference to *this.
        Impl& operator=(Impl&&) noexcept = default;

        /// @brief Destroys the compiled AST iteratively to keep stack depth O(1) on deep trees.
        ~Impl() noexcept { destroy_term_iterative(root); }

        /// @brief Iteratively deep-copies a compiled Term tree without recursive calls.
        /// @param[in] src Root compiled term to clone.
        /// @return Cloned compiled term.
        [[nodiscard]] static Term clone_term_iterative(const Term& src)
        {
            if (const auto* leaf = std::get_if<LeafRef>(&src))
            {
                return *leaf;
            }

            struct Frame
            {
                const std::vector<Term>* src_terms;
                std::size_t idx;
                bool is_sum;
                std::size_t param_begin;
                std::size_t param_end;
                std::vector<Term> dst_terms;
            };

            std::vector<Frame> stack;
            auto push_composite = [&stack](const Term& t)
            {
                if (const auto* s = std::get_if<SumTerm>(&t))
                {
                    stack.push_back(
                        Frame{
                            .src_terms = &s->terms,
                            .idx = 0U,
                            .is_sum = true,
                            .param_begin = s->param_begin,
                            .param_end = s->param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(s->terms.size());
                }
                else
                {
                    const auto& p = std::get<ProductTerm>(t);
                    stack.push_back(
                        Frame{
                            .src_terms = &p.terms,
                            .idx = 0U,
                            .is_sum = false,
                            .param_begin = p.param_begin,
                            .param_end = p.param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(p.terms.size());
                }
            };
            push_composite(src);
            while (true)
            {
                auto& top = stack.back();
                if (top.idx >= top.src_terms->size())
                {
                    Term finished = top.is_sum ? Term(
                                                     SumTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 )
                                               : Term(
                                                     ProductTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 );
                    stack.pop_back();
                    if (stack.empty())
                    {
                        return finished;
                    }
                    stack.back().dst_terms.push_back(std::move(finished));
                    continue;
                }
                const Term& child = (*top.src_terms)[top.idx++];
                if (const auto* leaf = std::get_if<LeafRef>(&child))
                {
                    top.dst_terms.push_back(*leaf);
                }
                else
                {
                    push_composite(child);
                }
            }
        }

        /// @brief Iteratively destroys nested SumTerm/ProductTerm subtrees without recursive calls.
        /// @param[in,out] target Root compiled term to drain.
        static void destroy_term_iterative(Term& target) noexcept
        {
            std::vector<Term> pending;
            try
            {
                pending.push_back(std::move(target));
                while (!pending.empty())
                {
                    Term cur = std::move(pending.back());
                    pending.pop_back();
                    if (auto* s = std::get_if<SumTerm>(&cur))
                    {
                        for (auto& child : s->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        s->terms.clear();
                    }
                    else if (auto* p = std::get_if<ProductTerm>(&cur))
                    {
                        for (auto& child : p->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        p->terms.clear();
                    }
                }
            }
            catch (...)
            {
                // Fallback to bounded cleanup if OOM occurs while draining; noexcept boundary must not throw.
                return;
            }
        }

        /// @brief Refreshes `cached_ls` snapshots from current ARD leaf hyperparameters.
        /// @details Populates per-leaf vectors for ARD leaves and clears non-ARD entries so hot-path evaluation reads
        /// contiguous spans without calling `lengthscales()` allocations.
        void refresh_cached_ls() { detail::refresh_cached_ls_entries(leaves, cached_ls); }

        /// @brief Validates that populated distance and ARD caches match the shape of point matrix `x`.
        /// @details Checks square distance cache dimensions `(n, n)`, ARD point count `n`, ARD feature count `d`, and
        /// packed triangular length `d * n * (n + 1) / 2`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Precomputed distance and ARD cache to validate.
        /// @return Empty expected on compatibility, or length/dimension mismatch error.
        /// @retval GprErrorCode::LengthMismatch If cached distance or ARD packed lengths disagree with `x.rows()`.
        /// @retval GprErrorCode::DimensionMismatch If `cache.num_dims() != x.cols()`.
        [[nodiscard]] std::expected<void, GprError> validate_cache_shape(
            MatrixRef<T> x, const DistanceCache<T>& cache
        ) const
        {
            if (cache.has_dist())
            {
                const auto dist = cache.dist_view();
                if (dist.rows() != x.rows() || dist.cols() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("distance cache shape mismatch"));
                }
            }
            if (cache.has_ard())
            {
                if (cache.num_points() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache row count mismatch"));
                }
                if (cache.num_dims() != x.cols())
                {
                    return std::unexpected(GprError::dimension_mismatch(cache.num_dims(), x.cols()));
                }
                const std::size_t per_dim = (x.rows() * (x.rows() + 1U)) / 2U;
                if (cache.ard_packed().size() != cache.num_dims() * per_dim)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache length mismatch"));
                }
            }
            return {};
        }

        /// @brief Returns the half-open global parameter range `[begin, end)` owned by `term`.
        /// @details Inspects `LeafRef`, `SumTerm`, or `ProductTerm` variant fields.
        /// @param[in] term Compiled AST node.
        /// @return Pair `(begin, end)` of global parameter indices.
        static std::pair<std::size_t, std::size_t> param_range(const Term& term) noexcept
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return {leaf->param_begin, leaf->param_begin + leaf->param_count};
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                return {s->param_begin, s->param_end};
            }
            if (const auto* p = std::get_if<ProductTerm>(&term))
            {
                return {p->param_begin, p->param_end};
            }
            return {0, 0};
        }

        /// @brief Checks whether global hyperparameter index `param_idx` lies inside `term`'s subtree.
        /// @details Evaluates `param_idx >= begin && param_idx < end` using `param_range`.
        /// @param[in] term Compiled AST node.
        /// @param[in] param_idx Global hyperparameter index to query.
        /// @return True if `term` owns `param_idx`.
        static bool contains_param(const Term& term, std::size_t param_idx) noexcept
        {
            const auto [begin, end] = param_range(term);
            return param_idx >= begin && param_idx < end;
        }

        /// @brief Computes the nested intermediate buffer depth required to evaluate `term` without allocation.
        /// @details Leaf terms require depth 0 (they evaluate directly into caller-provided `out` or `scratch`); each
        /// non-leaf child adds one nested level above its own required depth.
        /// @param[in] term Compiled AST node.
        /// @return Maximum nested buffer depth required across all subtrees of `term`.
        static std::size_t compute_nested_depth(const Term& term) noexcept
        {
            struct DepthFrame
            {
                const Term* node;
                std::size_t depth;
            };

            std::vector<DepthFrame> work;
            std::size_t max_depth = 0U;
            try
            {
                work.push_back(DepthFrame{.node = &term, .depth = 0U});
                while (!work.empty())
                {
                    const DepthFrame cur = work.back();
                    work.pop_back();
                    const std::vector<Term>* children = nullptr;
                    if (const auto* s = std::get_if<SumTerm>(cur.node))
                    {
                        children = &s->terms;
                    }
                    else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                    {
                        children = &p->terms;
                    }
                    else
                    {
                        continue;
                    }
                    for (const auto& child : *children)
                    {
                        if (!std::holds_alternative<LeafRef>(child))
                        {
                            const std::size_t child_depth = cur.depth + 1U;
                            max_depth = std::max(max_depth, child_depth);
                            work.push_back(DepthFrame{.node = &child, .depth = child_depth});
                        }
                    }
                }
            }
            catch (...)
            {
                return max_depth;
            }
            return max_depth;
        }

        /// @brief Iteratively compiles a `KernelSpec` AST into a flattened `Term` tree.
        /// @details Uses explicit work and flatten stacks so deep alternating sum/product trees do not overflow
        /// small thread stacks, while preserving strict depth-first left-to-right leaf and parameter ordering.
        /// @param[in] spec Root kernel specification node.
        /// @param[in,out] out_leaves Destination vector of compiled leaf objects.
        /// @param[in,out] out_bindings Destination vector of global hyperparameter bindings.
        /// @param[in,out] next_param_idx Running global parameter counter.
        /// @return Compiled `Term` tree.
        static Term compile_node(
            const KernelSpec& spec,
            std::vector<KernelLeaf>& out_leaves,
            std::vector<ParameterBinding>& out_bindings,
            std::size_t& next_param_idx
        )
        {
            enum class FrameKind : std::uint8_t
            {
                Sum,
                Product,
            };

            struct CompileFrame
            {
                FrameKind kind;
                std::vector<Term> terms;
                std::size_t param_begin;
            };

            struct WorkItem
            {
                const KernelSpec* node{nullptr};
                bool close_frame{false};
            };

            std::vector<CompileFrame> frames;
            std::vector<WorkItem> work;
            std::vector<const KernelSpec*> flatten;
            Term root;

            auto emit_term = [&frames, &root](Term&& t)
            {
                if (frames.empty())
                {
                    root = std::move(t);
                }
                else
                {
                    frames.back().terms.push_back(std::move(t));
                }
            };

            work.push_back(WorkItem{.node = &spec, .close_frame = false});
            while (!work.empty())
            {
                const WorkItem item = work.back();
                work.pop_back();

                if (item.close_frame)
                {
                    CompileFrame done = std::move(frames.back());
                    frames.pop_back();
                    if (done.kind == FrameKind::Sum)
                    {
                        emit_term(
                            SumTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    else
                    {
                        emit_term(
                            ProductTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    continue;
                }

                const KernelSpec& cur = *item.node;
                if (const auto* leaf = std::get_if<KernelLeaf>(&cur.node_))
                {
                    const std::size_t leaf_idx = out_leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(*leaf);
                    out_leaves.push_back(*leaf);
                    // Bind all hyperparameters of this leaf consecutively in depth-first left-to-right order.
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out_bindings.push_back(
                            ParameterBinding{
                                .index = next_param_idx++,
                                .leaf_id = leaf_idx,
                                .local_index = local,
                            }
                        );
                    }
                    emit_term(LeafRef{.leaf_idx = leaf_idx, .param_begin = p_begin, .param_count = p_count});
                    continue;
                }

                const bool is_sum = std::holds_alternative<KernelSpec::SumNode>(cur.node_);
                frames.push_back(
                    CompileFrame{
                        .kind = is_sum ? FrameKind::Sum : FrameKind::Product,
                        .terms = {},
                        .param_begin = next_param_idx,
                    }
                );
                work.push_back(WorkItem{.node = nullptr, .close_frame = true});

                // Flatten nested binary sums/products into work in reverse order so popping visits left-to-right.
                flatten.push_back(&cur);
                while (!flatten.empty())
                {
                    const KernelSpec* f = flatten.back();
                    flatten.pop_back();
                    if (is_sum)
                    {
                        if (const auto* s = std::get_if<KernelSpec::SumNode>(&f->node_))
                        {
                            flatten.push_back(s->lhs.get());
                            flatten.push_back(s->rhs.get());
                            continue;
                        }
                    }
                    else
                    {
                        if (const auto* p = std::get_if<KernelSpec::ProductNode>(&f->node_))
                        {
                            flatten.push_back(p->lhs.get());
                            flatten.push_back(p->rhs.get());
                            continue;
                        }
                    }
                    work.push_back(WorkItem{.node = f, .close_frame = false});
                }
            }
            return root;
        }

        /// @brief Verifies that every ARD leaf in `leaves` expects `x_dim` input features.
        /// @details Checks `RbfArdKernel`, `MaternArdKernel`, and `RationalQuadraticArdKernel` lengthscale counts.
        /// @param[in] x_dim Feature dimensionality of the point coordinate matrix.
        /// @return Empty expected on match, or dimension-mismatch error.
        /// @retval GprErrorCode::DimensionMismatch If any ARD leaf expects a different feature count.
        [[nodiscard]] std::expected<void, GprError> validate_ard_dims(std::size_t x_dim) const
        {
            for (const auto& leaf : leaves)
            {
                std::size_t expected_dim = 0;
                if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
                {
                    expected_dim = k->num_params();
                }
                else if (const auto* k_m = std::get_if<MaternArdKernel>(&leaf))
                {
                    expected_dim = k_m->num_params();
                }
                else if (const auto* k_rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
                {
                    // Subtract the scalar alpha parameter without allocating lengthscales() on the hot path.
                    expected_dim = k_rq->num_params() - 1U;
                }
                if (expected_dim > 0 && x_dim != expected_dim)
                {
                    return std::unexpected(GprError::dimension_mismatch(x_dim, expected_dim));
                }
            }
            return {};
        }

        /// @brief Validates kernel mode compatibility, dimensions, and finiteness for squared-distance calls.
        /// @details Rejects kernels with coordinate-only leaves (`Points` or `Mixed`), enforces non-empty and optional
        /// squareness constraints on `dist`, verifies matching `out` shape, and scans the active region of `dist` for
        /// finite values.
        /// @param[in] dist Input squared-distance matrix view.
        /// @param[in] out Reference output matrix view.
        /// @param[in] uplo Active matrix triangle when `square == true`.
        /// @param[in] square True for square self-covariance/derivative calls, false for cross-covariance calls.
        /// @return Empty expected on success, or mode/empty/shape/finiteness error.
        /// @retval GprErrorCode::UnsupportedKernelOperation If the compiled tree depends on raw coordinates.
        /// @retval GprErrorCode::EmptyInput If `dist` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `square && dist.rows() != dist.cols()` or `out` shape mismatches.
        /// @retval GprErrorCode::NonFiniteInput If any accessed entry of `dist` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_dist_call(
            MatrixRef<T> dist, MatrixRef<T> out, Triangle uplo, bool square
        ) const
        {
            // Reject distance-only evaluation when any leaf requires coordinate vectors.
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0 || dist.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (square && dist.rows() != dist.cols())
            {
                return std::unexpected(
                    GprError::length_mismatch("distance matrix for square evaluation must be square")
                );
            }
            if (out.rows() != dist.rows() || out.cols() != dist.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            if (!square && dist.is_contiguous())
            {
                if (!detail::all_finite_slice(dist.data(), n_rows * n_cols))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < n_cols; ++col)
            {
                const std::size_t row_begin = (square && uplo == Triangle::Lower) ? col : 0U;
                const std::size_t row_end = (square && uplo == Triangle::Upper) ? (col + 1U) : n_rows;
                if (!detail::all_finite_slice(&dist(row_begin, col), row_end - row_begin))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates point matrix emptiness, square output shape, and ARD feature dimensionality.
        /// @details Checks structural preconditions without scanning coordinate values; callers performing full-matrix
        /// evaluation follow up with `require_matrix_finite_simd(x)`.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[in] out Reference square output matrix of shape `(n, n)`.
        /// @return Empty expected on success, or shape/dimension validation error.
        /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x.rows(), x.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimensionality.
        [[nodiscard]] std::expected<void, GprError> validate_points_shape(MatrixRef<T> x, MatrixRef<T> out) const
        {
            if (x.rows() == 0 || x.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != x.rows() || out.cols() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            return validate_ard_dims(x.cols());
        }

        /// @brief Validates point matrix shape, square output shape, ARD dimensions, and coordinate finiteness.
        /// @details Enforces empty -> shape -> ARD dimension -> finite scan order before point-based tree evaluation.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[in] out Reference square output matrix of shape `(n, n)`.
        /// @return Empty expected on success, or validation error.
        /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x.rows(), x.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimensionality.
        /// @retval GprErrorCode::NonFiniteInput If any entry in `x` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_points_call(MatrixRef<T> x, MatrixRef<T> out) const
        {
            if (auto shape = validate_points_shape(x, out); !shape.has_value())
            {
                return shape;
            }
            return require_matrix_finite_simd(x);
        }

        /// @brief Validates point matrices `x1` and `x2` and rectangular output `out` for cross-covariance evaluation.
        /// @details Enforces empty -> output shape -> matching feature dimension -> ARD dimension -> finiteness checks.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[in] out Reference output matrix of shape `(n1, n2)`.
        /// @return Empty expected on success, or validation error.
        /// @retval GprErrorCode::EmptyInput If `x1` or `x2` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x1.rows(), x2.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x1.cols() != x2.cols()` or ARD leaf dimension mismatches.
        /// @retval GprErrorCode::NonFiniteInput If any entry in `x1` or `x2` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_cross_points_call(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixRef<T> out
        ) const
        {
            if (x1.rows() == 0 || x1.cols() == 0 || x2.rows() == 0 || x2.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != x1.rows() || out.cols() != x2.rows())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            if (x1.cols() != x2.cols())
            {
                return std::unexpected(GprError::dimension_mismatch(x2.cols(), x1.cols()));
            }
            if (auto ard = validate_ard_dims(x1.cols()); !ard.has_value())
            {
                return ard;
            }
            if (auto f1 = require_matrix_finite_simd(x1); !f1.has_value())
            {
                return f1;
            }
            return require_matrix_finite_simd(x2);
        }

        // --- Evaluation helpers ---

        /// @brief Verifies that `nested` has enough buffer depth and element capacity for `level_idx`.
        /// @details Returns `GprErrorCode::WorkspaceTooSmall` without allocating if capacity is insufficient.
        /// @param[in,out] nested Caller-supplied nested buffer pool.
        /// @param[in] level_idx Required zero-based buffer level index.
        /// @param[in] rows Required row capacity.
        /// @param[in] cols Required column capacity.
        /// @return Empty expected when `nested` suffices, or workspace error.
        /// @retval GprErrorCode::WorkspaceTooSmall If depth or matrix dimensions are too small.
        [[nodiscard]] std::expected<void, GprError> ensure_nested(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t rows, std::size_t cols
        ) const
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            return {};
        }

        /// @brief Writes WorkspaceTooSmall into `err` out-of-line so recursive frames construct no `GprError`.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_workspace_too_small(std::optional<GprError>& err) noexcept
        {
            err = GprError::workspace_too_small();
            return false;
        }

        /// @brief Writes UnsupportedKernelOperation for an empty composite into `err` out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_empty_composite(std::optional<GprError>& err)
        {
            err = GprError::unsupported_kernel_operation("composite kernel has no terms");
            return false;
        }

        /// @brief Writes IndexOutOfRange for a parameter index into `err` out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_param_out_of_range(std::optional<GprError>& err)
        {
            err = GprError::index_out_of_range("kernel parameter index out of range");
            return false;
        }

        /// @brief Verifies that `nested` has enough buffer depth and element capacity without constructing expected.
        /// @param[in,out] nested Caller-supplied nested buffer pool.
        /// @param[in] level_idx Required zero-based buffer level index.
        /// @param[in] rows Required row capacity.
        /// @param[in] cols Required column capacity.
        /// @param[out] err Populated with WorkspaceTooSmall on failure.
        /// @return True when `nested` suffices, false otherwise.
        [[nodiscard]] bool ensure_nested_ok(
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::size_t rows,
            std::size_t cols,
            std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief Assigns an error into `err` from a failed `std::expected` in an out-of-line helper.
        /// @param[in] res Failed expected result.
        /// @param[out] err Destination error slot.
        /// @return True if `res` succeeded, false after writing `err`.
        [[nodiscard]] static CXXGPR_NOINLINE bool capture_expected(
            std::expected<void, GprError>&& res, std::optional<GprError>& err
        ) noexcept
        {
            if (res.has_value())
            {
                return true;
            }
            err = std::move(res).error();
            return false;
        }

        /// @brief Invariant context passed by single reference across `eval_term_rec` calls.
        /// @tparam LeafEval Callable evaluating a single leaf term.
        template <typename LeafEval> struct TermEvalCtx
        {
            /// @brief Active matrix region (`Lower`, `Upper`, or `Full`).
            Triangle uplo;
            /// @brief Pre-allocated intermediate buffer pool for nested subtrees.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot populated on failure.
            std::optional<GprError>& err;
            /// @brief Leaf evaluator invoked out-of-line at leaves.
            const LeafEval& eval_leaf;
        };

        /// @brief Shared iterative AST evaluator parameterized by a leaf evaluation callback.
        /// @details Uses a compact inline frame stack (falling back to heap storage only beyond 16 levels) so deep
        /// alternating kernel trees stay well within tight thread stack budgets in Debug builds while keeping zero
        /// heap allocations on normal hot paths (including MSVC Debug).
        /// @tparam LeafEval Callable invoked as `eval_leaf(std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t
        /// depth, std::optional<GprError>& err)`.
        /// @param[in] root_term Root AST node to evaluate.
        /// @param[out] root_out Destination matrix view receiving the evaluation.
        /// @param[in,out] root_scratch Reusable matrix view for sibling leaf evaluation.
        /// @param[in] root_level_idx Initial nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rec(
            const Term& root_term,
            const MatrixMut<T>& root_out,
            const MatrixMut<T>& root_scratch,
            std::size_t root_level_idx,
            const TermEvalCtx<LeafEval>& ctx
        ) const
        {
            struct EvalTermFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                std::size_t out_stride{0U};
                T* scratch_data{nullptr};
                std::size_t scratch_stride{0U};
                T* pending_rhs_data{nullptr};
                std::size_t pending_rhs_stride{0U};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                T scale{T{1}};
                bool is_sum{false};
                bool has_varying{false};
            };

            const std::size_t rows = root_out.rows();
            const std::size_t cols = root_out.cols();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<EvalTermFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<EvalTermFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const EvalTermFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> EvalTermFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out_data = root_out.data();
            std::size_t cur_out_stride = root_out.col_stride();
            T* cur_scratch_data = root_scratch.data();
            std::size_t cur_scratch_stride = root_scratch.col_stride();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;

                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!ctx.eval_leaf(
                            leaf->leaf_idx, MatrixMut<T>(cur_out_data, rows, cols, cur_out_stride), cur_level, ctx.err
                        ))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    EvalTermFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out_data;
                    frame.out_stride = cur_out_stride;
                    frame.scratch_data = cur_scratch_data;
                    frame.scratch_stride = cur_scratch_stride;
                    frame.level_idx = cur_level;
                    frame.is_sum = is_sum;
                    if (is_sum)
                    {
                        frame.child_idx = 1U;
                        push_frame(frame);
                        cur_term = &terms[0];
                        continue;
                    }
                    frame.scale = constant_scale(terms);
                    frame.child_idx = 0U;
                    frame.has_varying = false;
                    push_frame(frame);
                    has_completed = true;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    EvalTermFrame& top = top_frame();
                    const MatrixMut<T> out_mat(top.out_data, rows, cols, top.out_stride);
                    if (top.pending_rhs_data != nullptr)
                    {
                        const MatrixRef<T> rhs_ref(top.pending_rhs_data, rows, cols, top.pending_rhs_stride);
                        if (top.is_sum)
                        {
                            add_into(out_mat, rhs_ref, ctx.uplo);
                        }
                        else
                        {
                            mul_into(out_mat, rhs_ref, ctx.uplo);
                        }
                        top.pending_rhs_data = nullptr;
                    }

                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;

                    if (top.is_sum)
                    {
                        if (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs_data = top.scratch_data;
                                top.pending_rhs_stride = top.scratch_stride;
                                cur_term = &child;
                                cur_out_data = top.scratch_data;
                                cur_out_stride = top.scratch_stride;
                                cur_scratch_data = top.out_data;
                                cur_scratch_stride = top.out_stride;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_nested_ok(ctx.nested, top.level_idx, rows, cols, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.level(top.level_idx, rows, cols);
                                top.pending_rhs_data = buf.data();
                                top.pending_rhs_stride = buf.col_stride();
                                cur_term = &child;
                                cur_out_data = buf.data();
                                cur_out_stride = buf.col_stride();
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                        }
                        else
                        {
                            pop_frame();
                        }
                    }
                    else
                    {
                        while (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (is_constant_term(child))
                            {
                                continue;
                            }
                            if (!top.has_varying)
                            {
                                top.has_varying = true;
                                top.pending_rhs_data = nullptr;
                                cur_term = &child;
                                cur_out_data = top.out_data;
                                cur_out_stride = top.out_stride;
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx;
                            }
                            else if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs_data = top.scratch_data;
                                top.pending_rhs_stride = top.scratch_stride;
                                cur_term = &child;
                                cur_out_data = top.scratch_data;
                                cur_out_stride = top.scratch_stride;
                                cur_scratch_data = top.out_data;
                                cur_scratch_stride = top.out_stride;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_nested_ok(ctx.nested, top.level_idx, rows, cols, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.level(top.level_idx, rows, cols);
                                top.pending_rhs_data = buf.data();
                                top.pending_rhs_stride = buf.col_stride();
                                cur_term = &child;
                                cur_out_data = buf.data();
                                cur_out_stride = buf.col_stride();
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                            break;
                        }
                        if (has_completed)
                        {
                            if (!top.has_varying)
                            {
                                fill_region(out_mat, top.scale, ctx.uplo);
                            }
                            else if (top.scale != T{1})
                            {
                                scale_region(out_mat, top.scale, ctx.uplo);
                            }
                            pop_frame();
                        }
                    }
                }
            }
        }

        /// @brief Evaluates one distance leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] out Destination matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_dist_step(
            std::size_t leaf_idx, MatrixRef<T> dist, MatrixMut<T> out, Triangle uplo, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_apply_dist(leaves[leaf_idx], dist, out, uplo, exp_mode), err);
        }

        /// @brief Recursive body of `eval_term_dist` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] out Destination Gram matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_dist_rec(
            const Term& term,
            const MatrixRef<T>& dist,
            const MatrixMut<T>& out,
            Triangle uplo,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &dist, uplo](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_dist_step(leaf_idx, dist, dst, uplo, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = uplo,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` into `out` from squared Euclidean distances.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] out Destination Gram matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or evaluation/workspace error.
        [[nodiscard]] std::expected<void, GprError> eval_term_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            Triangle uplo,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_dist_rec(term, dist, out, uplo, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates a single compiled leaf at `leaf_idx` using caches when available.
        /// @details Prefers `DistanceCache::dist_view()` for distance leaves and `DistanceCache::ard_packed()` for ARD
        /// leaves; materializes square distances in `nested` for uncached `CustomKernel` leaves.
        /// @param[in] leaf_idx Zero-based index into `leaves`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[out] out Destination square matrix of shape `(n, n)`.
        /// @param[in] uplo Active matrix triangle to populate.
        /// @param[in,out] nested Pre-allocated buffer pool used if `CustomKernel` needs uncached squared distances.
        /// @param[in] level_idx Nesting depth inside `nested` for `CustomKernel` distance buffer.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] ard_s2_buf Optional packed buffer capturing forward ARD $s^2$ slices.
        /// @param[in,out] ard_s2_ready Optional per-ARD-slot readiness flags set when `ard_s2_buf` is populated.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_at(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            MatrixMut<T> out,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            // Route to cached distance or packed ARD tables whenever compatible caches are provided.
            if (cache != nullptr && cache->has_dist() && leaf_reads_distances(kl))
            {
                return detail::leaf_apply_dist(kl, cache->dist_view(), out, uplo, exp_mode);
            }
            if (leaf_needs_ard(kl))
            {
                std::span<T> out_ard_s2{};
                const std::size_t slot = leaf_ard_slots[leaf_idx];
                const std::size_t per_dim = (x.rows() * (x.rows() + 1U)) / 2U;
                if (slot < ard_s2_ready.size() && per_dim > 0U && (ard_s2_buf.size() / per_dim) > slot)
                {
                    out_ard_s2 = ard_s2_buf.subspan(slot * per_dim, per_dim);
                }
                std::expected<void, GprError> res;
                if (cache != nullptr && cache->has_ard())
                {
                    res = detail::leaf_apply_ard_packed(
                        kl, cached_ls[leaf_idx], cache->ard_packed(), x.rows(), out, uplo, exp_mode, out_ard_s2
                    );
                }
                else
                {
                    res = detail::leaf_apply_points(kl, x, out, uplo, exp_mode, cached_ls[leaf_idx], out_ard_s2);
                }
                if (res.has_value() && !out_ard_s2.empty())
                {
                    ard_s2_ready[slot] = 1U;
                }
                return res;
            }
            // Custom leaves expect a squared-distance matrix; build it in nested scratch when uncached.
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                if (auto ok = ensure_nested(nested, level_idx, x.rows(), x.rows()); !ok.has_value())
                {
                    return ok;
                }
                auto dist_buf = nested.level(level_idx, x.rows(), x.rows());
                fill_square_sq_dist(x, dist_buf);
                return custom->template term<T>().apply(dist_buf.as_ref(), out, uplo);
            }
            return detail::leaf_apply_points(kl, x, out, uplo, exp_mode, cached_ls[leaf_idx]);
        }

        /// @brief Evaluates a single compiled leaf with incremental ARD $s^2$ state across Cached or Uncached modes.
        /// @details Routes ARD leaves to `leaf_apply_ard_incremental` (with `ard_packed` when `cache != nullptr &&
        /// cache->has_ard()` or uncached coordinates otherwise) and delegates non-ARD leaves cleanly to `eval_leaf_at`.
        /// @param[in] leaf_idx Zero-based index into `leaves`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Optional precomputed distance and ARD cache pointer.
        /// @param[out] out Destination square matrix `(n, n)`.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        /// @param[in,out] nested Pre-allocated nested buffer pool.
        /// @param[in,out] ard_s2_cache Caller-owned packed $s^2$ buffer for this leaf.
        /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer for this leaf.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
        /// @param[in] commit_s2 True to mutate `ard_s2_cache`/`prev_ls`; false for non-destructive trials.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_ard_incremental(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            MatrixMut<T> out,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
                return detail::leaf_apply_ard_incremental(
                    kl, cached_ls[leaf_idx], x, ard_packed, x.rows(), out, uplo, exp_mode, ard_s2_cache, prev_ls,
                    s2_valid, inc_steps, commit_s2
                );
            }
            if (!(cache != nullptr && cache->has_dist() && leaf_reads_distances(kl)))
            {
                if (auto fin = require_matrix_finite_simd(x); !fin.has_value())
                {
                    return fin;
                }
            }
            return eval_leaf_at(leaf_idx, x, out, uplo, nested, 0U, cache);
        }

        /// @brief Commits accepted lengthscales of `leaf_idx` to its `ard_s2_cache` baseline.
        /// @details No-op for non-ARD leaves.
        /// @param[in] leaf_idx Zero-based index into `leaves`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Optional precomputed distance and ARD cache pointer.
        /// @param[in,out] ard_s2_cache Caller-owned packed $s^2$ buffer for this leaf.
        /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer for this leaf.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
        /// @return Empty expected on success, or error on invalid inputs.
        [[nodiscard]] std::expected<void, GprError> commit_leaf_ard_s2_impl(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (!leaf_needs_ard(kl))
            {
                return {};
            }
            const std::span<const T> ard_packed =
                (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
            return detail::leaf_commit_ard_s2(
                kl, cached_ls[leaf_idx], x, ard_packed, x.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
            );
        }

        /// @brief Invariant context for `eval_combine_term_rec` to keep recursive stack frames minimal.
        struct CombineCtx
        {
            /// @brief Precomputed leaf Gram matrix views indexed by `leaf_idx`.
            std::span<const MatrixRef<T>> leaf_grams;
            /// @brief Active matrix triangle to combine.
            Triangle uplo;
            /// @brief Pre-allocated intermediate buffer pool for nested subtrees.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Recursive body of `eval_combine_term` with minimal per-level stack frame size.
        /// @param[in] term Compiled AST node.
        /// @param[out] out Destination matrix view.
        /// @param[in] level_idx Current nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant combine context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_combine_term_rec(
            const Term& term, const MatrixMut<T>& out, std::size_t level_idx, const CombineCtx& ctx
        ) const
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                copy_into(out, ctx.leaf_grams[leaf->leaf_idx], ctx.uplo);
                return true;
            }
            const bool is_sum = std::holds_alternative<SumTerm>(term);
            const auto& terms = is_sum ? std::get<SumTerm>(term).terms : std::get<ProductTerm>(term).terms;
            if (terms.empty())
            {
                return fail_empty_composite(ctx.err);
            }
            if (!eval_combine_term_rec(terms[0], out, level_idx, ctx))
            {
                return false;
            }
            for (std::size_t k = 1; k < terms.size(); ++k)
            {
                if (const auto* leaf = std::get_if<LeafRef>(&terms[k]))
                {
                    if (is_sum)
                    {
                        add_into(out, ctx.leaf_grams[leaf->leaf_idx], ctx.uplo);
                    }
                    else
                    {
                        mul_into(out, ctx.leaf_grams[leaf->leaf_idx], ctx.uplo);
                    }
                }
                else
                {
                    if (!ensure_nested_ok(ctx.nested, level_idx, out.rows(), out.cols(), ctx.err))
                    {
                        return false;
                    }
                    const auto buf = ctx.nested.level(level_idx, out.rows(), out.cols());
                    if (!eval_combine_term_rec(terms[k], buf, level_idx + 1U, ctx))
                    {
                        return false;
                    }
                    if (is_sum)
                    {
                        add_into(out, buf.as_ref(), ctx.uplo);
                    }
                    else
                    {
                        mul_into(out, buf.as_ref(), ctx.uplo);
                    }
                }
            }
            return true;
        }

        /// @brief Recursively combines precomputed leaf Gram matrices into `out` according to `term`.
        /// @param[in] term Compiled AST node.
        /// @param[in] leaf_grams Precomputed Gram matrix views indexed by `leaf_idx`.
        /// @param[out] out Destination matrix view.
        /// @param[in] uplo Active matrix triangle to combine.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool for nested subtrees.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/operation error.
        [[nodiscard]] std::expected<void, GprError> eval_combine_term(
            const Term& term,
            std::span<const MatrixRef<T>> leaf_grams,
            MatrixMut<T> out,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const CombineCtx ctx{
                .leaf_grams = leaf_grams,
                .uplo = uplo,
                .nested = nested,
                .err = err,
            };
            if (!eval_combine_term_rec(term, out, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one point leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] x Input point matrix.
        /// @param[out] out Destination matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] ard_s2_buf Optional packed forward $s^2$ capture buffer.
        /// @param[in,out] ard_s2_ready Optional per-ARD-leaf readiness flags.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_points_step(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            MatrixMut<T> out,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_buf,
            std::span<std::uint8_t> ard_s2_ready,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(
                eval_leaf_at(leaf_idx, x, out, uplo, nested, level_idx, cache, ard_s2_buf, ard_s2_ready), err
            );
        }

        /// @brief Recursive body of `eval_term_points` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x Input point matrix.
        /// @param[out] out Destination matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] err Populated with the error on failure.
        /// @param[out] ard_s2_buf Optional packed forward $s^2$ capture buffer.
        /// @param[in,out] ard_s2_ready Optional per-ARD-leaf readiness flags.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_points_rec(
            const Term& term,
            const MatrixRef<T>& x,
            const MatrixMut<T>& out,
            Triangle uplo,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const auto leaf_eval =
                [this, &x, uplo, &nested, cache, ard_s2_buf, ard_s2_ready](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t depth, std::optional<GprError>& e
                )
            {
                return eval_leaf_points_step(leaf_idx, x, dst, uplo, nested, depth, cache, ard_s2_buf, ard_s2_ready, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = uplo,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` from point coordinates (and optional cache).
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x Input point matrix.
        /// @param[out] out Destination matrix view.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] ard_s2_buf Optional packed forward $s^2$ capture buffer.
        /// @param[in,out] ard_s2_ready Optional per-ARD-leaf readiness flags.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_term_points(
            const Term& term,
            MatrixRef<T> x,
            MatrixMut<T> out,
            Triangle uplo,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_points_rec(
                    term, x, out, uplo, scratch, nested, level_idx, cache, err, ard_s2_buf, ard_s2_ready
                ))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one cross-distance leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_dist_step(
            std::size_t leaf_idx, MatrixRef<T> dist, MatrixMut<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_apply_cross_dist(leaves[leaf_idx], dist, out, exp_mode), err);
        }

        /// @brief Recursive body of `eval_term_cross_dist` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_cross_dist_rec(
            const Term& term,
            const MatrixRef<T>& dist,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &dist](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_dist_step(leaf_idx, dist, dst, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = Triangle::Full,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` cross-covariance from rectangular squared distances.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_dist_rec(term, dist, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one cross-points leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_points_step(
            std::size_t leaf_idx,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                if (!ensure_nested_ok(nested, level_idx, x1.rows(), x2.rows(), err))
                {
                    return false;
                }
                auto dist_buf = nested.level(level_idx, x1.rows(), x2.rows());
                fill_cross_sq_dist(x1, x2, dist_buf);
                return capture_expected(custom->template term<T>().apply_cross(dist_buf.as_ref(), out), err);
            }
            return capture_expected(
                detail::leaf_apply_cross_points(kl, x1, x2, out, exp_mode, cached_ls[leaf_idx], true), err
            );
        }

        /// @brief Recursive body of `eval_term_cross_points` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_cross_points_rec(
            const Term& term,
            const MatrixRef<T>& x1,
            const MatrixRef<T>& x2,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &x1, &x2, &nested](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t depth, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_points_step(leaf_idx, x1, x2, dst, nested, depth, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = Triangle::Full,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` cross-covariance from two point coordinate matrices.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_points(
            const Term& term,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_points_rec(term, x1, x2, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Writes LengthMismatch for an undersized diagonal scratch buffer out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_diag_scratch_too_small(std::optional<GprError>& err)
        {
            err = GprError::length_mismatch("diagonal evaluation scratch buffer is too small");
            return false;
        }

        /// @brief Evaluates one diagonal leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] x Input point coordinate matrix.
        /// @param[out] out Output diagonal span.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool fill_diag_leaf_step(
            std::size_t leaf_idx, const MatrixRef<T>& x, std::span<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_fill_diag(leaves[leaf_idx], x, out, cached_ls[leaf_idx]), err);
        }

        /// @brief Invariant context for `eval_fill_diag_rec` to keep recursive stack frames minimal.
        struct FillDiagCtx
        {
            /// @brief Input point coordinate matrix.
            MatrixRef<T> x;
            /// @brief Caller-supplied scratch vector sliced by recursion level.
            std::span<T> scratch_vec;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Iterative body of `eval_fill_diag` with bounded stack usage on deep kernel trees.
        /// @param[in] root_term Root compiled AST node.
        /// @param[out] root_out Output diagonal span of length `n`.
        /// @param[in] root_level_idx Initial nesting depth into `ctx.scratch_vec`.
        /// @param[in] ctx Invariant diagonal evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_fill_diag_rec(
            const Term& root_term, std::span<T> root_out, std::size_t root_level_idx, const FillDiagCtx& ctx
        ) const
        {
            struct DiagFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* pending_sub{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                bool is_sum{false};
            };

            const std::size_t n = root_out.size();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<DiagFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<DiagFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const DiagFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> DiagFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;
                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!fill_diag_leaf_step(leaf->leaf_idx, ctx.x, std::span<T>(cur_out, n), ctx.err))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    DiagFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.level_idx = cur_level;
                    frame.child_idx = 1U;
                    frame.is_sum = is_sum;
                    push_frame(frame);
                    cur_term = &terms[0];
                    continue;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    DiagFrame& top = top_frame();
                    if (top.pending_sub != nullptr)
                    {
                        for (std::size_t idx = 0U; idx < n; ++idx)
                        {
                            if (top.is_sum)
                            {
                                top.out_data[idx] += top.pending_sub[idx];
                            }
                            else
                            {
                                top.out_data[idx] *= top.pending_sub[idx];
                            }
                        }
                        top.pending_sub = nullptr;
                    }
                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;
                    if (top.child_idx < terms.size())
                    {
                        const std::size_t slice_offset = top.level_idx * n;
                        if (ctx.scratch_vec.size() < slice_offset + n)
                        {
                            return fail_diag_scratch_too_small(ctx.err);
                        }
                        T* sub_ptr = ctx.scratch_vec.data() + slice_offset;
                        top.pending_sub = sub_ptr;
                        cur_term = &terms[top.child_idx++];
                        cur_out = sub_ptr;
                        cur_level = top.level_idx + 1U;
                        has_completed = false;
                    }
                    else
                    {
                        pop_frame();
                    }
                }
            }
        }

        /// @brief Recursively evaluates the self-covariance diagonal $k(x_i, x_i)$ of a compiled `Term`.
        /// @param[in] term Compiled AST node.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[out] out Output diagonal span of length `n`.
        /// @param[in,out] scratch_vec Caller-supplied scratch vector sliced by recursion level.
        /// @param[in] level_idx Current nesting depth into `scratch_vec`.
        /// @return Empty expected on success, or workspace/evaluation error.
        /// @retval GprErrorCode::LengthMismatch If `scratch_vec` is shorter than `(level_idx + 1) * out.size()`.
        [[nodiscard]] std::expected<void, GprError> eval_fill_diag(
            const Term& term, MatrixRef<T> x, std::span<T> out, std::span<T> scratch_vec, std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const FillDiagCtx ctx{
                .x = x,
                .scratch_vec = scratch_vec,
                .err = err,
            };
            if (!eval_fill_diag_rec(term, out, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one distance-leaf gradient out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf Leaf AST reference.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] d_k Destination derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool grad_leaf_dist_step(
            const LeafRef& leaf,
            MatrixRef<T> dist,
            MatrixMut<T> d_k,
            std::size_t param_idx,
            Triangle uplo,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(
                detail::leaf_grad_dist(leaves[leaf.leaf_idx], dist, d_k, param_idx - leaf.param_begin, uplo, exp_mode),
                err
            );
        }

        /// @brief Invariant context for `eval_grad_dist_rec` to keep recursive frames minimal.
        struct GradDistCtx
        {
            /// @brief Square squared-distance matrix.
            MatrixRef<T> dist;
            /// @brief Active matrix triangle.
            Triangle uplo;
            /// @brief First reusable square scratch buffer.
            MatrixMut<T> scratch_a;
            /// @brief Second reusable square scratch buffer.
            MatrixMut<T> scratch_b;
            /// @brief Pre-allocated intermediate buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Recursive body of `eval_grad_dist` with minimal stack frame size.
        /// @param[in] term Compiled AST node.
        /// @param[out] d_k Output derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] level_idx Current nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant gradient evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_grad_dist_rec(
            const Term& term,
            const MatrixMut<T>& d_k,
            std::size_t param_idx,
            std::size_t level_idx,
            const GradDistCtx& ctx
        ) const
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return grad_leaf_dist_step(*leaf, ctx.dist, d_k, param_idx, ctx.uplo, ctx.err);
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                // In a sum, only the summand containing param_idx contributes to dK/dtheta.
                for (const auto& child : s->terms)
                {
                    if (contains_param(child, param_idx))
                    {
                        return eval_grad_dist_rec(child, d_k, param_idx, level_idx, ctx);
                    }
                }
                return fail_param_out_of_range(ctx.err);
            }
            const auto& p = std::get<ProductTerm>(term);
            std::size_t owner = p.terms.size();
            for (std::size_t m = 0; m < p.terms.size(); ++m)
            {
                if (contains_param(p.terms[m], param_idx))
                {
                    owner = m;
                    break;
                }
            }
            if (owner == p.terms.size())
            {
                return fail_param_out_of_range(ctx.err);
            }
            // Differentiate the owning factor into d_k, then multiply by all sibling factor Grams.
            if (!eval_grad_dist_rec(p.terms[owner], d_k, param_idx, level_idx, ctx))
            {
                return false;
            }
            for (std::size_t m = 0; m < p.terms.size(); ++m)
            {
                if (m == owner)
                {
                    continue;
                }
                if (!eval_term_dist_rec(
                        p.terms[m], ctx.dist, ctx.scratch_a, ctx.uplo, ctx.scratch_b, ctx.nested, level_idx, ctx.err
                    ))
                {
                    return false;
                }
                mul_into(d_k, ctx.scratch_a.as_ref(), ctx.uplo);
            }
            return true;
        }

        /// @brief Recursively evaluates $\partial K / \partial \theta_p$ from squared Euclidean distances.
        /// @param[in] term Compiled AST node.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] d_k Output derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch_a First reusable square scratch buffer.
        /// @param[in,out] scratch_b Second reusable square scratch buffer.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or index/workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_grad_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> d_k,
            std::size_t param_idx,
            Triangle uplo,
            MatrixMut<T> scratch_a,
            MatrixMut<T> scratch_b,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const GradDistCtx ctx{
                .dist = dist,
                .uplo = uplo,
                .scratch_a = scratch_a,
                .scratch_b = scratch_b,
                .nested = nested,
                .err = err,
            };
            if (!eval_grad_dist_rec(term, d_k, param_idx, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one point-leaf gradient out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf Leaf AST reference.
        /// @param[in] x Input point matrix.
        /// @param[out] d_k Output derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool grad_leaf_points_step(
            const LeafRef& leaf,
            MatrixRef<T> x,
            MatrixMut<T> d_k,
            std::size_t param_idx,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf.leaf_idx];
            if (cache != nullptr)
            {
                if (cache->has_dist() && leaf_reads_distances(kl))
                {
                    return capture_expected(
                        detail::leaf_grad_dist(
                            kl, cache->dist_view(), d_k, param_idx - leaf.param_begin, uplo, exp_mode
                        ),
                        err
                    );
                }
                if (cache->has_ard() && leaf_needs_ard(kl))
                {
                    return capture_expected(
                        detail::leaf_grad_ard_packed(
                            kl, cached_ls[leaf.leaf_idx], cache->ard_packed(), x.rows(), d_k,
                            param_idx - leaf.param_begin, uplo, exp_mode
                        ),
                        err
                    );
                }
            }
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                if (!ensure_nested_ok(nested, level_idx, x.rows(), x.rows(), err))
                {
                    return false;
                }
                auto dist_buf = nested.level(level_idx, x.rows(), x.rows());
                fill_square_sq_dist(x, dist_buf);
                return capture_expected(
                    custom->template term<T>().grad(dist_buf.as_ref(), d_k, param_idx - leaf.param_begin, uplo), err
                );
            }
            return capture_expected(
                detail::leaf_grad_points(
                    kl, x, d_k, param_idx - leaf.param_begin, uplo, exp_mode, cached_ls[leaf.leaf_idx]
                ),
                err
            );
        }

        /// @brief Invariant context for `eval_grad_points_rec` to keep recursive frames minimal.
        struct GradPointsCtx
        {
            /// @brief Input point matrix.
            MatrixRef<T> x;
            /// @brief Active matrix triangle.
            Triangle uplo;
            /// @brief First reusable square scratch buffer.
            MatrixMut<T> scratch_a;
            /// @brief Second reusable square scratch buffer.
            MatrixMut<T> scratch_b;
            /// @brief Pre-allocated intermediate buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Optional precomputed distance and ARD cache.
            const DistanceCache<T>* cache;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Iterative body of `eval_grad_points` with bounded stack usage on deep kernel trees.
        /// @param[in] term Compiled AST node.
        /// @param[out] d_k Output derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] level_idx Current nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant gradient evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_grad_points_rec(
            const Term& term,
            const MatrixMut<T>& d_k,
            std::size_t param_idx,
            std::size_t level_idx,
            const GradPointsCtx& ctx
        ) const
        {
            struct PendingProduct
            {
                const ProductTerm* prod{nullptr};
                std::size_t owner{0U};
            };

            constexpr std::size_t k_inline_depth = 16U;
            std::array<PendingProduct, k_inline_depth> inline_pending{};
            std::optional<std::vector<PendingProduct>> overflow_pending;
            std::size_t pending_count = 0U;

            auto push_pending = [&](const ProductTerm* prod, std::size_t owner)
            {
                const PendingProduct item{prod, owner};
                if (pending_count < k_inline_depth)
                {
                    inline_pending[pending_count] = item;
                }
                else
                {
                    if (!overflow_pending.has_value())
                    {
                        overflow_pending.emplace();
                    }
                    overflow_pending->push_back(item);
                }
                ++pending_count;
            };
            auto pop_pending = [&]() noexcept -> PendingProduct
            {
                --pending_count;
                if (pending_count < k_inline_depth)
                {
                    return inline_pending[pending_count];
                }
                const PendingProduct item = overflow_pending->back();
                overflow_pending->pop_back();
                return item;
            };

            const Term* cur = &term;
            for (;;)
            {
                if (const auto* leaf = std::get_if<LeafRef>(cur))
                {
                    if (!grad_leaf_points_step(
                            *leaf, ctx.x, d_k, param_idx, ctx.uplo, ctx.nested, level_idx, ctx.cache, ctx.err
                        ))
                    {
                        return false;
                    }
                    break;
                }
                if (const auto* s = std::get_if<SumTerm>(cur))
                {
                    // Route sum gradient directly to the child owning param_idx.
                    const Term* next = nullptr;
                    for (const auto& child : s->terms)
                    {
                        if (contains_param(child, param_idx))
                        {
                            next = &child;
                            break;
                        }
                    }
                    if (next == nullptr)
                    {
                        return fail_param_out_of_range(ctx.err);
                    }
                    cur = next;
                    continue;
                }
                const auto& p = std::get<ProductTerm>(*cur);
                std::size_t owner = p.terms.size();
                for (std::size_t m = 0; m < p.terms.size(); ++m)
                {
                    if (contains_param(p.terms[m], param_idx))
                    {
                        owner = m;
                        break;
                    }
                }
                if (owner == p.terms.size())
                {
                    return fail_param_out_of_range(ctx.err);
                }
                push_pending(&p, owner);
                cur = &p.terms[owner];
            }

            // Product rule: scale the owning factor's derivative by sibling factor values.
            while (pending_count > 0U)
            {
                const PendingProduct item = pop_pending();
                for (std::size_t m = 0; m < item.prod->terms.size(); ++m)
                {
                    if (m == item.owner)
                    {
                        continue;
                    }
                    if (!eval_term_points_rec(
                            item.prod->terms[m], ctx.x, ctx.scratch_a, ctx.uplo, ctx.scratch_b, ctx.nested, level_idx,
                            ctx.cache, ctx.err
                        ))
                    {
                        return false;
                    }
                    mul_into(d_k, ctx.scratch_a.as_ref(), ctx.uplo);
                }
            }
            return true;
        }

        /// @brief Recursively evaluates $\partial K / \partial \theta_p$ from point coordinates (and optional cache).
        /// @param[in] term Compiled AST node.
        /// @param[in] x Input point matrix.
        /// @param[out] d_k Output derivative matrix.
        /// @param[in] param_idx Global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch_a First reusable square scratch buffer.
        /// @param[in,out] scratch_b Second reusable square scratch buffer.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @return Empty expected on success, or index/workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_grad_points(
            const Term& term,
            MatrixRef<T> x,
            MatrixMut<T> d_k,
            std::size_t param_idx,
            Triangle uplo,
            MatrixMut<T> scratch_a,
            MatrixMut<T> scratch_b,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr
        ) const
        {
            std::optional<GprError> err;
            const GradPointsCtx ctx{
                .x = x,
                .uplo = uplo,
                .scratch_a = scratch_a,
                .scratch_b = scratch_b,
                .nested = nested,
                .cache = cache,
                .err = err,
            };
            if (!eval_grad_points_rec(term, d_k, param_idx, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one distance-leaf Hessian out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf Leaf AST reference.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] i First global hyperparameter index.
        /// @param[in] j Second global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool hess_leaf_dist_step(
            const LeafRef& leaf,
            MatrixRef<T> dist,
            MatrixMut<T> d2_k,
            std::size_t i,
            std::size_t j,
            Triangle uplo,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(
                detail::leaf_hess_dist(
                    leaves[leaf.leaf_idx], dist, d2_k, i - leaf.param_begin, j - leaf.param_begin, uplo, exp_mode
                ),
                err
            );
        }

        /// @brief Invariant context for `eval_hess_dist_rec` to keep recursive frames minimal.
        struct HessDistCtx
        {
            /// @brief Square squared-distance matrix.
            MatrixRef<T> dist;
            /// @brief First global hyperparameter index.
            std::size_t i;
            /// @brief Second global hyperparameter index.
            std::size_t j;
            /// @brief Active matrix triangle.
            Triangle uplo;
            /// @brief First reusable square scratch buffer.
            MatrixMut<T> scratch_a;
            /// @brief Second reusable square scratch buffer.
            MatrixMut<T> scratch_b;
            /// @brief Third reusable square scratch buffer.
            MatrixMut<T> scratch_c;
            /// @brief Pre-allocated intermediate buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Recursive body of `eval_hess_dist` with minimal stack frame size.
        /// @param[in] term Compiled AST node.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] level_idx Current nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant Hessian evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_hess_dist_rec(
            const Term& term, const MatrixMut<T>& d2_k, std::size_t level_idx, const HessDistCtx& ctx
        ) const
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return hess_leaf_dist_step(*leaf, ctx.dist, d2_k, ctx.i, ctx.j, ctx.uplo, ctx.err);
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                for (const auto& child : s->terms)
                {
                    const bool has_i = contains_param(child, ctx.i);
                    const bool has_j = contains_param(child, ctx.j);
                    if (has_i && has_j)
                    {
                        return eval_hess_dist_rec(child, d2_k, level_idx, ctx);
                    }
                    if (has_i || has_j)
                    {
                        // Cross-derivatives between separate summands vanish identically.
                        fill_region(d2_k, T{0}, ctx.uplo);
                        return true;
                    }
                }
                return fail_param_out_of_range(ctx.err);
            }
            const auto& p = std::get<ProductTerm>(term);
            std::size_t owner_i = p.terms.size();
            std::size_t owner_j = p.terms.size();
            for (std::size_t m = 0; m < p.terms.size(); ++m)
            {
                if (contains_param(p.terms[m], ctx.i))
                {
                    owner_i = m;
                }
                if (contains_param(p.terms[m], ctx.j))
                {
                    owner_j = m;
                }
            }
            if (owner_i == p.terms.size() || owner_j == p.terms.size())
            {
                return fail_param_out_of_range(ctx.err);
            }
            // Case 1: both i and j belong to the same factor -> second derivative of owner_i times remaining factors.
            if (owner_i == owner_j)
            {
                if (!eval_hess_dist_rec(p.terms[owner_i], d2_k, level_idx, ctx))
                {
                    return false;
                }
                for (std::size_t m = 0; m < p.terms.size(); ++m)
                {
                    if (m == owner_i)
                    {
                        continue;
                    }
                    if (!eval_term_dist_rec(
                            p.terms[m], ctx.dist, ctx.scratch_b, ctx.uplo, ctx.scratch_c, ctx.nested, level_idx, ctx.err
                        ))
                    {
                        return false;
                    }
                    mul_into(d2_k, ctx.scratch_b.as_ref(), ctx.uplo);
                }
                return true;
            }
            // Case 2: i and j belong to distinct factors -> product of first derivatives times remaining factors.
            const GradDistCtx gctx{
                .dist = ctx.dist,
                .uplo = ctx.uplo,
                .scratch_a = ctx.scratch_b,
                .scratch_b = ctx.scratch_c,
                .nested = ctx.nested,
                .err = ctx.err,
            };
            if (!eval_grad_dist_rec(p.terms[owner_i], d2_k, ctx.i, level_idx, gctx))
            {
                return false;
            }
            if (!eval_grad_dist_rec(p.terms[owner_j], ctx.scratch_a, ctx.j, level_idx, gctx))
            {
                return false;
            }
            mul_into(d2_k, ctx.scratch_a.as_ref(), ctx.uplo);
            for (std::size_t m = 0; m < p.terms.size(); ++m)
            {
                if (m == owner_i || m == owner_j)
                {
                    continue;
                }
                if (!eval_term_dist_rec(
                        p.terms[m], ctx.dist, ctx.scratch_b, ctx.uplo, ctx.scratch_c, ctx.nested, level_idx, ctx.err
                    ))
                {
                    return false;
                }
                mul_into(d2_k, ctx.scratch_b.as_ref(), ctx.uplo);
            }
            return true;
        }

        /// @brief Recursively evaluates the second log-hyperparameter derivative from squared Euclidean distances.
        /// @param[in] term Compiled AST node.
        /// @param[in] dist Square squared-distance matrix.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] i First global hyperparameter index.
        /// @param[in] j Second global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch_a First reusable square scratch buffer.
        /// @param[in,out] scratch_b Second reusable square scratch buffer.
        /// @param[in,out] scratch_c Third reusable square scratch buffer.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or index/workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_hess_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> d2_k,
            std::size_t i,
            std::size_t j,
            Triangle uplo,
            MatrixMut<T> scratch_a,
            MatrixMut<T> scratch_b,
            MatrixMut<T> scratch_c,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const HessDistCtx ctx{
                .dist = dist,
                .i = i,
                .j = j,
                .uplo = uplo,
                .scratch_a = scratch_a,
                .scratch_b = scratch_b,
                .scratch_c = scratch_c,
                .nested = nested,
                .err = err,
            };
            if (!eval_hess_dist_rec(term, d2_k, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one point-leaf Hessian out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf Leaf AST reference.
        /// @param[in] x Input point matrix.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] i First global hyperparameter index.
        /// @param[in] j Second global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool hess_leaf_points_step(
            const LeafRef& leaf,
            MatrixRef<T> x,
            MatrixMut<T> d2_k,
            std::size_t i,
            std::size_t j,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf.leaf_idx];
            if (cache != nullptr)
            {
                if (cache->has_dist() && leaf_reads_distances(kl))
                {
                    return capture_expected(
                        detail::leaf_hess_dist(
                            kl, cache->dist_view(), d2_k, i - leaf.param_begin, j - leaf.param_begin, uplo, exp_mode
                        ),
                        err
                    );
                }
                if (cache->has_ard() && leaf_needs_ard(kl))
                {
                    return capture_expected(
                        detail::leaf_hess_ard_packed(
                            kl, cached_ls[leaf.leaf_idx], cache->ard_packed(), x.rows(), d2_k, i - leaf.param_begin,
                            j - leaf.param_begin, uplo, exp_mode
                        ),
                        err
                    );
                }
            }
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                if (!ensure_nested_ok(nested, level_idx, x.rows(), x.rows(), err))
                {
                    return false;
                }
                auto dist_buf = nested.level(level_idx, x.rows(), x.rows());
                fill_square_sq_dist(x, dist_buf);
                return capture_expected(
                    custom->template term<T>().hess(
                        dist_buf.as_ref(), d2_k, i - leaf.param_begin, j - leaf.param_begin, uplo
                    ),
                    err
                );
            }
            return capture_expected(
                detail::leaf_hess_points(
                    kl, x, d2_k, i - leaf.param_begin, j - leaf.param_begin, uplo, exp_mode, cached_ls[leaf.leaf_idx]
                ),
                err
            );
        }

        /// @brief Invariant context for `eval_hess_points_rec` to keep recursive frames minimal.
        struct HessPointsCtx
        {
            /// @brief Input point matrix.
            MatrixRef<T> x;
            /// @brief First global hyperparameter index.
            std::size_t i;
            /// @brief Second global hyperparameter index.
            std::size_t j;
            /// @brief Active matrix triangle.
            Triangle uplo;
            /// @brief First reusable square scratch buffer.
            MatrixMut<T> scratch_a;
            /// @brief Second reusable square scratch buffer.
            MatrixMut<T> scratch_b;
            /// @brief Third reusable square scratch buffer.
            MatrixMut<T> scratch_c;
            /// @brief Pre-allocated intermediate buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Optional precomputed distance and ARD cache.
            const DistanceCache<T>* cache;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Iterative body of `eval_hess_points` with bounded stack usage on deep kernel trees.
        /// @param[in] term Compiled AST node.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] level_idx Current nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant Hessian evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_hess_points_rec(
            const Term& term, const MatrixMut<T>& d2_k, std::size_t level_idx, const HessPointsCtx& ctx
        ) const
        {
            struct PendingProduct
            {
                const ProductTerm* prod{nullptr};
                std::size_t owner{0U};
            };

            constexpr std::size_t k_inline_depth = 16U;
            std::array<PendingProduct, k_inline_depth> inline_pending{};
            std::optional<std::vector<PendingProduct>> overflow_pending;
            std::size_t pending_count = 0U;

            auto push_pending = [&](const ProductTerm* prod, std::size_t owner)
            {
                const PendingProduct item{prod, owner};
                if (pending_count < k_inline_depth)
                {
                    inline_pending[pending_count] = item;
                }
                else
                {
                    if (!overflow_pending.has_value())
                    {
                        overflow_pending.emplace();
                    }
                    overflow_pending->push_back(item);
                }
                ++pending_count;
            };
            auto pop_pending = [&]() noexcept -> PendingProduct
            {
                --pending_count;
                if (pending_count < k_inline_depth)
                {
                    return inline_pending[pending_count];
                }
                const PendingProduct item = overflow_pending->back();
                overflow_pending->pop_back();
                return item;
            };

            const Term* cur = &term;
            for (;;)
            {
                if (const auto* leaf = std::get_if<LeafRef>(cur))
                {
                    if (!hess_leaf_points_step(
                            *leaf, ctx.x, d2_k, ctx.i, ctx.j, ctx.uplo, ctx.nested, level_idx, ctx.cache, ctx.err
                        ))
                    {
                        return false;
                    }
                    break;
                }
                if (const auto* s = std::get_if<SumTerm>(cur))
                {
                    const Term* next = nullptr;
                    bool vanished = false;
                    for (const auto& child : s->terms)
                    {
                        const bool has_i = contains_param(child, ctx.i);
                        const bool has_j = contains_param(child, ctx.j);
                        if (has_i && has_j)
                        {
                            next = &child;
                            break;
                        }
                        if (has_i || has_j)
                        {
                            // Mixed partial derivatives across separate summands vanish identically.
                            fill_region(d2_k, T{0}, ctx.uplo);
                            vanished = true;
                            break;
                        }
                    }
                    if (next != nullptr)
                    {
                        cur = next;
                        continue;
                    }
                    if (vanished)
                    {
                        break;
                    }
                    return fail_param_out_of_range(ctx.err);
                }

                const auto& p = std::get<ProductTerm>(*cur);
                std::size_t owner_i = p.terms.size();
                std::size_t owner_j = p.terms.size();
                for (std::size_t m = 0; m < p.terms.size(); ++m)
                {
                    if (contains_param(p.terms[m], ctx.i))
                    {
                        owner_i = m;
                    }
                    if (contains_param(p.terms[m], ctx.j))
                    {
                        owner_j = m;
                    }
                }
                if (owner_i == p.terms.size() || owner_j == p.terms.size())
                {
                    return fail_param_out_of_range(ctx.err);
                }
                // Same-factor Hessian times remaining sibling factor Grams.
                if (owner_i == owner_j)
                {
                    push_pending(&p, owner_i);
                    cur = &p.terms[owner_i];
                    continue;
                }
                // Cross-factor Hessian: multiply gradients of owner_i and owner_j by any remaining factors.
                const GradPointsCtx gctx{
                    .x = ctx.x,
                    .uplo = ctx.uplo,
                    .scratch_a = ctx.scratch_b,
                    .scratch_b = ctx.scratch_c,
                    .nested = ctx.nested,
                    .cache = ctx.cache,
                    .err = ctx.err,
                };
                if (!eval_grad_points_rec(p.terms[owner_i], d2_k, ctx.i, level_idx, gctx))
                {
                    return false;
                }
                if (!eval_grad_points_rec(p.terms[owner_j], ctx.scratch_a, ctx.j, level_idx, gctx))
                {
                    return false;
                }
                mul_into(d2_k, ctx.scratch_a.as_ref(), ctx.uplo);
                for (std::size_t m = 0; m < p.terms.size(); ++m)
                {
                    if (m == owner_i || m == owner_j)
                    {
                        continue;
                    }
                    if (!eval_term_points_rec(
                            p.terms[m], ctx.x, ctx.scratch_b, ctx.uplo, ctx.scratch_c, ctx.nested, level_idx, ctx.cache,
                            ctx.err
                        ))
                    {
                        return false;
                    }
                    mul_into(d2_k, ctx.scratch_b.as_ref(), ctx.uplo);
                }
                break;
            }

            while (pending_count > 0U)
            {
                const PendingProduct item = pop_pending();
                for (std::size_t m = 0; m < item.prod->terms.size(); ++m)
                {
                    if (m == item.owner)
                    {
                        continue;
                    }
                    if (!eval_term_points_rec(
                            item.prod->terms[m], ctx.x, ctx.scratch_b, ctx.uplo, ctx.scratch_c, ctx.nested, level_idx,
                            ctx.cache, ctx.err
                        ))
                    {
                        return false;
                    }
                    mul_into(d2_k, ctx.scratch_b.as_ref(), ctx.uplo);
                }
            }
            return true;
        }

        /// @brief Recursively evaluates the second log-hyperparameter derivative from point coordinates.
        /// @param[in] term Compiled AST node.
        /// @param[in] x Input point matrix.
        /// @param[out] d2_k Output second-derivative matrix.
        /// @param[in] i First global hyperparameter index.
        /// @param[in] j Second global hyperparameter index.
        /// @param[in] uplo Active matrix triangle.
        /// @param[in,out] scratch_a First reusable square scratch buffer.
        /// @param[in,out] scratch_b Second reusable square scratch buffer.
        /// @param[in,out] scratch_c Third reusable square scratch buffer.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @return Empty expected on success, or index/workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_hess_points(
            const Term& term,
            MatrixRef<T> x,
            MatrixMut<T> d2_k,
            std::size_t i,
            std::size_t j,
            Triangle uplo,
            MatrixMut<T> scratch_a,
            MatrixMut<T> scratch_b,
            MatrixMut<T> scratch_c,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr
        ) const
        {
            std::optional<GprError> err;
            const HessPointsCtx ctx{
                .x = x,
                .i = i,
                .j = j,
                .uplo = uplo,
                .scratch_a = scratch_a,
                .scratch_b = scratch_b,
                .scratch_c = scratch_c,
                .nested = nested,
                .cache = cache,
                .err = err,
            };
            if (!eval_hess_points_rec(term, d2_k, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        // --- keep_plan and weighted_grads ---

        /// @brief Returns true if `term` is a `LeafRef` wrapping a `ConstantKernel`.
        /// @details Constant factors fold into a single scalar multiplier in product retention and adjoint contraction.
        /// @param[in] term Compiled AST node.
        /// @return True when `term` is a `ConstantKernel` leaf.
        [[nodiscard]] bool is_constant_term(const Term& term) const noexcept
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return std::holds_alternative<ConstantKernel>(leaves[leaf->leaf_idx]);
            }
            return false;
        }

        /// @brief Counts non-constant child factors in a product's term list.
        /// @details Excludes `ConstantKernel` leaves because they reduce to a scalar multiplier without needing Gram
        /// matrix buffers.
        /// @param[in] terms Child factors of a `ProductTerm`.
        /// @return Number of spatially varying factors.
        [[nodiscard]] std::size_t varying_factors(const std::vector<Term>& terms) const noexcept
        {
            std::size_t count = 0;
            for (const auto& t : terms)
            {
                if (!is_constant_term(t))
                {
                    ++count;
                }
            }
            return count;
        }

        /// @brief Computes the scalar product of all `ConstantKernel` factors in `terms`.
        /// @details Returns `T{1}` when no constant leaf appears directly in `terms`.
        /// @param[in] terms Child factors of a `ProductTerm`.
        /// @return Combined scalar constant multiplier cast to `T`.
        [[nodiscard]] T constant_scale(std::span<const Term> terms) const noexcept
        {
            T scale = T{1};
            for (const auto& t : terms)
            {
                if (const auto* leaf = std::get_if<LeafRef>(&t))
                {
                    if (const auto* ck = std::get_if<ConstantKernel>(&leaves[leaf->leaf_idx]))
                    {
                        scale *= static_cast<T>(ck->constant());
                    }
                }
            }
            return scale;
        }

        /// @brief Returns a span of top-level additive summands (`SumTerm::terms` or single-element `{&root, 1}`).
        /// @details Allows `keep_plan` and `weighted_grads` to iterate uniformly over sum-of-products roots and single
        /// non-sum roots.
        /// @return Contiguous span of top-level `Term` nodes.
        [[nodiscard]] std::span<const Term> root_terms() const noexcept
        {
            if (const auto* s = std::get_if<SumTerm>(&root))
            {
                return s->terms;
            }
            return std::span<const Term>(&root, 1U);
        }

        /// @brief Estimates peak `n x n` buffers needed for an unkept reverse contraction walk over `term`.
        /// @details Establishes the memory budget against which `compute_kept_products` caps retained factor Grams.
        /// Iterative to keep deep kernel trees within tight Debug thread stack budgets.
        /// @param[in] term Compiled AST node.
        /// @return Peak `n x n` buffer count without factor Gram retention.
        [[nodiscard]] static std::size_t unkept_buffers_of(const Term& term) noexcept
        {
            struct Frame
            {
                const Term* node{nullptr};
                std::size_t acc{0U};
            };

            constexpr std::size_t k_inline_depth = 16U;
            std::array<Frame, k_inline_depth> inline_work{};
            std::optional<std::vector<Frame>> overflow_work;
            std::size_t count = 0U;
            std::size_t peak = 0U;

            auto push = [&](const Term* node, std::size_t acc)
            {
                const Frame f{node, acc};
                if (count < k_inline_depth)
                {
                    inline_work[count] = f;
                }
                else
                {
                    if (!overflow_work.has_value())
                    {
                        overflow_work.emplace();
                    }
                    overflow_work->push_back(f);
                }
                ++count;
            };
            try
            {
                push(&term, 0U);
                while (count > 0U)
                {
                    --count;
                    Frame cur{};
                    if (count < k_inline_depth)
                    {
                        cur = inline_work[count];
                    }
                    else if (overflow_work.has_value())
                    {
                        cur = overflow_work->back();
                        overflow_work->pop_back();
                    }
                    if (const auto* s = std::get_if<SumTerm>(cur.node))
                    {
                        if (s->terms.empty())
                        {
                            peak = std::max(peak, cur.acc);
                        }
                        else
                        {
                            for (const auto& child : s->terms)
                            {
                                push(&child, cur.acc);
                            }
                        }
                    }
                    else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                    {
                        const std::size_t next_acc = cur.acc + p->terms.size() + 1U;
                        if (p->terms.empty())
                        {
                            peak = std::max(peak, next_acc);
                        }
                        else
                        {
                            for (const auto& child : p->terms)
                            {
                                push(&child, next_acc);
                            }
                        }
                    }
                    else
                    {
                        peak = std::max(peak, cur.acc + 1U);
                    }
                }
            }
            catch (...)
            {
                return std::max(peak, std::size_t{1U});
            }
            return peak;
        }

        /// @brief Computes `n x n` working buffers needed during `walk_weighted` for `term`.
        /// @details When `keeps == true`, a top-level product already has its varying factor Grams stored in
        /// `kept_bufs`, so the walk only needs 1 effective-weight buffer plus child walk buffers. Iterative to keep
        /// deep kernel trees within tight Debug thread stack budgets.
        /// @param[in] term Compiled AST node.
        /// @param[in] keeps True if this node's varying factor Grams were pre-retained by `apply_keeping`.
        /// @return Peak working buffer count required while walking `term`.
        [[nodiscard]] std::size_t node_buffers_of(const Term& term, bool keeps) const noexcept
        {
            struct Frame
            {
                const Term* node{nullptr};
                std::size_t acc{0U};
                bool kept{false};
            };

            constexpr std::size_t k_inline_depth = 16U;
            std::array<Frame, k_inline_depth> inline_work{};
            std::optional<std::vector<Frame>> overflow_work;
            std::size_t count = 0U;
            std::size_t peak = 0U;

            auto push = [&](const Term* node, std::size_t acc, bool kept)
            {
                const Frame f{node, acc, kept};
                if (count < k_inline_depth)
                {
                    inline_work[count] = f;
                }
                else
                {
                    if (!overflow_work.has_value())
                    {
                        overflow_work.emplace();
                    }
                    overflow_work->push_back(f);
                }
                ++count;
            };
            try
            {
                push(&term, 0U, keeps);
                while (count > 0U)
                {
                    --count;
                    Frame cur{};
                    if (count < k_inline_depth)
                    {
                        cur = inline_work[count];
                    }
                    else if (overflow_work.has_value())
                    {
                        cur = overflow_work->back();
                        overflow_work->pop_back();
                    }
                    if (const auto* s = std::get_if<SumTerm>(cur.node))
                    {
                        if (s->terms.empty())
                        {
                            peak = std::max(peak, cur.acc);
                        }
                        else
                        {
                            for (const auto& child : s->terms)
                            {
                                push(&child, cur.acc, false);
                            }
                        }
                    }
                    else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                    {
                        const std::size_t add = cur.kept ? 1U : (varying_factors(p->terms) + 1U);
                        const std::size_t next_acc = cur.acc + add;
                        if (p->terms.empty())
                        {
                            peak = std::max(peak, next_acc);
                        }
                        else
                        {
                            for (const auto& child : p->terms)
                            {
                                push(&child, next_acc, false);
                            }
                        }
                    }
                    else
                    {
                        peak = std::max(peak, cur.acc + 1U);
                    }
                }
            }
            catch (...)
            {
                return std::max(peak, std::size_t{1U});
            }
            return peak;
        }

        /// @brief Counts total `n x n` factor Gram slots retained for the first `products` multi-factor top-level
        /// products.
        /// @details Sums `varying_factors` over the first `products` top-level `ProductTerm` nodes with at least two
        /// varying factors.
        /// @param[in] products Number of eligible top-level `ProductTerm` nodes to retain.
        /// @return Total number of retained `n x n` factor Gram matrices.
        [[nodiscard]] std::size_t kept_grams_count(std::size_t products) const noexcept
        {
            std::size_t kept = 0;
            std::size_t grams = 0;
            for (const auto& t : root_terms())
            {
                if (const auto* p = std::get_if<ProductTerm>(&t))
                {
                    const std::size_t v = varying_factors(p->terms);
                    if (v >= 2U && kept < products)
                    {
                        ++kept;
                        grams += v;
                    }
                }
            }
            return grams;
        }

        /// @brief Computes peak working buffers required across all `root_terms()` when `products` top-level products
        /// retain factor Grams.
        /// @details Takes the maximum `node_buffers_of` across top-level terms, marking the first `products` eligible
        /// `ProductTerm` nodes as kept.
        /// @param[in] products Number of eligible top-level `ProductTerm` nodes whose factor Grams are kept.
        /// @return Peak scratch buffer depth needed by `walk_weighted` outside the kept Gram slots.
        [[nodiscard]] std::size_t walk_buffers_count(std::size_t products) const noexcept
        {
            std::size_t kept = 0;
            std::size_t mx = 0;
            for (const auto& t : root_terms())
            {
                bool keeps = false;
                if (const auto* p = std::get_if<ProductTerm>(&t))
                {
                    if (varying_factors(p->terms) >= 2U && kept < products)
                    {
                        ++kept;
                        keeps = true;
                    }
                }
                mx = std::max(mx, node_buffers_of(t, keeps));
            }
            return mx;
        }

        /// @brief Determines the maximum number of top-level multi-factor products to keep within the unkept buffer
        /// budget.
        /// @details Finds the largest `p <= candidates` satisfying `kept_grams_count(p) + walk_buffers_count(p) <=
        /// unkept_buffers_of(root)` so factor Gram retention never increases worst-case `n x n` buffer usage.
        /// @return Optimal count of top-level products whose factor Grams should be retained during forward evaluation.
        [[nodiscard]] std::size_t compute_kept_products() const noexcept
        {
            // Keep as many top-level multi-factor products as fit inside the unkept buffer budget.
            const std::size_t budget = unkept_buffers_of(root);
            std::size_t candidates = 0;
            for (const auto& t : root_terms())
            {
                if (const auto* p = std::get_if<ProductTerm>(&t))
                {
                    if (varying_factors(p->terms) >= 2U)
                    {
                        ++candidates;
                    }
                }
            }
            for (std::size_t p = candidates; p > 0U; --p)
            {
                if (kept_grams_count(p) + walk_buffers_count(p) <= budget)
                {
                    return p;
                }
            }
            return 0U;
        }

        /// @brief Evaluates the local derivative $\partial K_{\text{leaf}} / \partial \theta_{\text{local\_idx}}$
        /// using caches when available.
        /// @details Mirrors `eval_leaf_at` dispatch for gradients inside the `walk_weighted` adjoint pass.
        /// @param[in] leaf_idx Zero-based index into `leaves`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] d_k Output derivative matrix view.
        /// @param[in] local_idx Local hyperparameter index within `leaves[leaf_idx]`.
        /// @param[in] uplo Active matrix triangle to write.
        /// @param[in,out] nested Pre-allocated nested buffer pool for uncached `CustomKernel` distance construction.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> grad_leaf_at(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            MatrixMut<T> d_k,
            std::size_t local_idx,
            Triangle uplo,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (cache != nullptr)
            {
                if (cache->has_dist() && leaf_reads_distances(kl))
                {
                    return detail::leaf_grad_dist(kl, cache->dist_view(), d_k, local_idx, uplo, exp_mode);
                }
                if (cache->has_ard() && leaf_needs_ard(kl))
                {
                    return detail::leaf_grad_ard_packed(
                        kl, cached_ls[leaf_idx], cache->ard_packed(), x.rows(), d_k, local_idx, uplo, exp_mode
                    );
                }
            }
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                if (auto ok = ensure_nested(nested, level_idx, x.rows(), x.rows()); !ok.has_value())
                {
                    return ok;
                }
                auto dist_buf = nested.level(level_idx, x.rows(), x.rows());
                fill_square_sq_dist(x, dist_buf);
                return custom->template term<T>().grad(dist_buf.as_ref(), d_k, local_idx, uplo);
            }
            return detail::leaf_grad_points(kl, x, d_k, local_idx, uplo, exp_mode, cached_ls[leaf_idx]);
        }

        /// @brief Evaluates the training Gram matrix while saving kept factor Grams for `keep_plan` products.
        /// @details For the first `products` top-level multi-factor `ProductTerm` nodes, evaluates each non-constant
        /// factor once into `kept_bufs`, applies any folded `ConstantKernel` scale, and multiplies into the product
        /// accumulator before adding into `out`. Unkept terms evaluate normally via `eval_term_points`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Optional precomputed distance and ARD cache.
        /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
        /// @param[in] uplo Active matrix triangle to populate.
        /// @param[in,out] scratch Reusable square scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool for nested subtrees.
        /// @param[in,out] kept_bufs Pre-allocated retention buffer pool receiving kept factor Grams.
        /// @param[in] products Maximum number of top-level multi-factor products to retain.
        /// @param[out] ard_s2_buf Optional packed buffer capturing forward ARD $s^2$ slices.
        /// @param[in,out] ard_s2_ready Optional per-ARD-slot readiness flags set when `ard_s2_buf` is populated.
        /// @return Empty expected on success, or workspace/evaluation error.
        /// @retval GprErrorCode::WorkspaceTooSmall If `kept_bufs` or `nested` capacity is insufficient.
        [[nodiscard]] std::expected<void, GprError> eval_keeping_impl(
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            MatrixMut<T> out,
            Triangle uplo,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            NestedBuffers<T>& kept_bufs,
            std::size_t products,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const auto roots = root_terms();
            if (roots.empty())
            {
                return std::unexpected(GprError::unsupported_kernel_operation("composite kernel has no terms"));
            }
            if (!ard_s2_ready.empty())
            {
                std::ranges::fill(ard_s2_ready, std::uint8_t{0});
            }
            const std::size_t n = out.rows();
            std::size_t kept = 0;
            std::size_t offset = 0;
            for (std::size_t r_idx = 0; r_idx < roots.size(); ++r_idx)
            {
                const Term& t = roots[r_idx];
                MatrixMut<T> target = (r_idx == 0U) ? out : scratch;
                bool keeps = false;
                if (const auto* p = std::get_if<ProductTerm>(&t))
                {
                    const std::size_t v = varying_factors(p->terms);
                    if (v >= 2U && kept < products)
                    {
                        keeps = true;
                        ++kept;
                        // Fold ConstantKernel scalars into one multiplier and retain only varying factor Grams.
                        const T scale = constant_scale(p->terms);
                        std::size_t v_idx = 0;
                        for (const auto& f : p->terms)
                        {
                            if (is_constant_term(f))
                            {
                                continue;
                            }
                            if (kept_bufs.depth() <= (offset + v_idx) || kept_bufs.rows() < n || kept_bufs.cols() < n)
                            {
                                return std::unexpected(GprError::workspace_too_small());
                            }
                            auto kbuf = kept_bufs.level(offset + v_idx, n, n);
                            MatrixMut<T> tmp = scratch;
                            std::size_t sub_level = 0U;
                            // For r_idx > 0 and v_idx > 0, `target` (= scratch) already holds the running product,
                            // so composite factors must use nested level 0 instead of overwriting `scratch`.
                            if (r_idx > 0U && v_idx > 0U && !std::holds_alternative<LeafRef>(f))
                            {
                                if (auto ok = ensure_nested(nested, 0U, n, n); !ok.has_value())
                                {
                                    return ok;
                                }
                                tmp = nested.level(0U, n, n);
                                sub_level = 1U;
                            }
                            if (auto res = eval_term_points(
                                    f, x, kbuf, uplo, tmp, nested, sub_level, cache, ard_s2_buf, ard_s2_ready
                                );
                                !res.has_value())
                            {
                                return res;
                            }
                            if (v_idx == 0U)
                            {
                                copy_into(target, kbuf.as_ref(), uplo);
                                if (scale != T{1})
                                {
                                    scale_lower(target, scale);
                                }
                            }
                            else
                            {
                                mul_into(target, kbuf.as_ref(), uplo);
                            }
                            ++v_idx;
                        }
                        offset += v;
                    }
                }
                if (!keeps)
                {
                    if (r_idx == 0U || std::holds_alternative<LeafRef>(t))
                    {
                        if (auto res = eval_term_points(
                                t, x, target, uplo, scratch, nested, 0U, cache, ard_s2_buf, ard_s2_ready
                            );
                            !res.has_value())
                        {
                            return res;
                        }
                    }
                    else
                    {
                        if (auto ok = ensure_nested(nested, 0U, n, n); !ok.has_value())
                        {
                            return ok;
                        }
                        auto nbuf = nested.level(0U, n, n);
                        if (auto res = eval_term_points(
                                t, x, nbuf, uplo, scratch, nested, 1U, cache, ard_s2_buf, ard_s2_ready
                            );
                            !res.has_value())
                        {
                            return res;
                        }
                        add_into(out, nbuf.as_ref(), uplo);
                        continue;
                    }
                }
                if (r_idx > 0U)
                {
                    add_into(out, target.as_ref(), uplo);
                }
            }
            return {};
        }

        /// @brief Captures a `std::expected<double, GprError>` into `out_val` or `err` out-of-line.
        /// @param[in] res Expected scalar result.
        /// @param[out] out_val Destination value written on success.
        /// @param[out] err Destination error slot written on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] static CXXGPR_NOINLINE bool capture_expected_double(
            std::expected<double, GprError>&& res, double& out_val, std::optional<GprError>& err
        ) noexcept
        {
            if (res.has_value())
            {
                out_val = *res;
                return true;
            }
            err = std::move(res).error();
            return false;
        }

        /// @brief Invariant context for `walk_weighted_rec` to keep recursive frames minimal.
        struct WalkWeightedCtx
        {
            /// @brief Input point matrix.
            MatrixRef<T> x;
            /// @brief Optional precomputed distance/ARD cache.
            const DistanceCache<T>* cache;
            /// @brief Optional forward-captured packed ARD $s^2$ storage.
            std::span<const T> ard_s2_buf;
            /// @brief Optional readiness flags for `ard_s2_buf`.
            std::span<const std::uint8_t> ard_s2_ready;
            /// @brief Full output gradient span indexed by `grad_offset`.
            std::span<double> out_grads;
            /// @brief Reusable `n x n` scratch matrix for leaf evaluation.
            MatrixMut<T> kernel_scratch;
            /// @brief Nested buffer pool for `eval_term_points_rec`.
            NestedBuffers<T>& nested;
            /// @brief Working buffer pool for adjoint effective weights and intermediate factor Grams.
            NestedBuffers<T>& weighted_bufs;
            /// @brief Scratch span for deterministic OpenMP column reductions.
            std::span<double> col_partials;
            /// @brief Root product pointer when pre-kept factor Grams are active, otherwise nullptr.
            const Term* kept_root;
            /// @brief Starting buffer slot for `kept_root`.
            std::size_t kept_offset;
            /// @brief Count of pre-retained factor Grams for `kept_root`.
            std::size_t kept_count;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Evaluates one weighted leaf adjoint contraction out-of-line so recursive frames stay minimal.
        /// @param[in] leaf Compiled leaf reference.
        /// @param[in] weight Lower-triangular adjoint weight matrix `W`.
        /// @param[out] out_grads Output gradient slice for `leaf`.
        /// @param[in] need_value True when caller requires $\langle W, K_{\text{leaf}} \rangle_F$.
        /// @param[in] ctx Invariant walk context.
        /// @param[out] out_val Contracted scalar value on success.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] CXXGPR_NOINLINE bool walk_weighted_leaf_step(
            const LeafRef& leaf,
            const MatrixRef<T>& weight,
            std::span<double> out_grads,
            bool need_value,
            const WalkWeightedCtx& ctx,
            double& out_val
        ) const
        {
            const KernelLeaf& kl = leaves[leaf.leaf_idx];
            if (const auto* ck = std::get_if<ConstantKernel>(&kl))
            {
                const double val = ck->constant() * lower_sum(weight, ctx.col_partials);
                out_grads[0] = val;
                out_val = val;
                return true;
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&kl))
            {
                const double val = wk->variance() * lower_diag_sum(weight);
                out_grads[0] = val;
                out_val = need_value ? val : 0.0;
                return true;
            }
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (ctx.cache != nullptr && ctx.cache->has_ard()) ? ctx.cache->ard_packed() : std::span<const T>{};
                std::span<const T> precomputed_s2{};
                const std::size_t slot = leaf_ard_slots[leaf.leaf_idx];
                const std::size_t per_dim = (ctx.x.rows() * (ctx.x.rows() + 1U)) / 2U;
                if (slot < ctx.ard_s2_ready.size() && ctx.ard_s2_ready[slot] != 0U && per_dim > 0U
                    && (ctx.ard_s2_buf.size() / per_dim) > slot)
                {
                    precomputed_s2 = ctx.ard_s2_buf.subspan(slot * per_dim, per_dim);
                }
                return capture_expected_double(
                    detail::leaf_ard_weighted_grads(
                        kl, cached_ls[leaf.leaf_idx], ctx.x, ard_packed, weight, ctx.kernel_scratch, ctx.col_partials,
                        out_grads, need_value, exp_mode, precomputed_s2
                    ),
                    out_val, ctx.err
                );
            }
            if (std::holds_alternative<RbfKernel>(kl) || std::holds_alternative<MaternKernel>(kl)
                || std::holds_alternative<PeriodicKernel>(kl) || std::holds_alternative<RationalQuadraticKernel>(kl)
                || std::holds_alternative<LinearKernel>(kl))
            {
                const MatrixRef<T> dist_view =
                    (ctx.cache != nullptr && ctx.cache->has_dist()) ? ctx.cache->dist_view() : MatrixRef<T>{};
                return capture_expected_double(
                    detail::leaf_iso_weighted_grads(
                        kl, ctx.x, dist_view, weight, ctx.kernel_scratch, ctx.col_partials, out_grads, need_value,
                        exp_mode
                    ),
                    out_val, ctx.err
                );
            }
            for (std::size_t p = 0; p < leaf.param_count; ++p)
            {
                if (!capture_expected(
                        grad_leaf_at(
                            leaf.leaf_idx, ctx.x, ctx.cache, ctx.kernel_scratch, p, Triangle::Lower, ctx.nested, 0
                        ),
                        ctx.err
                    ))
                {
                    return false;
                }
                out_grads[p] = lower_frobenius(weight, ctx.kernel_scratch.as_ref(), ctx.col_partials);
            }
            if (need_value)
            {
                if (!capture_expected(
                        eval_leaf_at(
                            leaf.leaf_idx, ctx.x, ctx.kernel_scratch, Triangle::Lower, ctx.nested, 0, ctx.cache
                        ),
                        ctx.err
                    ))
                {
                    return false;
                }
                out_val = lower_frobenius(weight, ctx.kernel_scratch.as_ref(), ctx.col_partials);
                return true;
            }
            out_val = 0.0;
            return true;
        }

        /// @brief Evaluates all-constant product adjoint contractions out-of-line.
        /// @param[in] p Product term containing only constant factors.
        /// @param[in] weight Lower-triangular adjoint weight matrix.
        /// @param[in] scale Product of all constant factor values.
        /// @param[in] grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] ctx Invariant walk context.
        /// @param[out] out_val Contracted scalar value.
        CXXGPR_NOINLINE void walk_weighted_const_only_product(
            const ProductTerm& p,
            const MatrixRef<T>& weight,
            T scale,
            std::size_t grad_offset,
            const WalkWeightedCtx& ctx,
            double& out_val
        ) const
        {
            const double val = static_cast<double>(scale) * lower_sum(weight, ctx.col_partials);
            std::size_t p_off = 0U;
            for (const auto& f : p.terms)
            {
                const auto [fb, fe] = param_range(f);
                ctx.out_grads[grad_offset + p_off] = val;
                p_off += (fe - fb);
            }
            out_val = val;
        }

        /// @brief Applies constant scaling and fills constant factor gradients for a single-varying product
        /// out-of-line.
        /// @param[in] p Product term with one varying factor.
        /// @param[in] scale Product of constant factor values.
        /// @param[in] grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] varying_off Offset of the single varying factor within `p`.
        /// @param[in] varying_count Parameter count of the single varying factor.
        /// @param[in] has_const True if `p` has at least one constant factor.
        /// @param[in] ctx Invariant walk context.
        /// @param[in,out] val Contracted scalar value scaled in place.
        CXXGPR_NOINLINE void walk_weighted_scale_and_fill_consts(
            const ProductTerm& p,
            T scale,
            std::size_t grad_offset,
            std::size_t varying_off,
            std::size_t varying_count,
            bool has_const,
            const WalkWeightedCtx& ctx,
            double& val
        ) const
        {
            if (has_const && scale != T{1})
            {
                const auto scale_d = static_cast<double>(scale);
                val *= scale_d;
                for (double& g : ctx.out_grads.subspan(grad_offset + varying_off, varying_count))
                {
                    g *= scale_d;
                }
            }
            if (has_const)
            {
                std::size_t c_off = 0U;
                for (const auto& f : p.terms)
                {
                    const auto [fb, fe] = param_range(f);
                    if (is_constant_term(f))
                    {
                        ctx.out_grads[grad_offset + c_off] = val;
                    }
                    c_off += (fe - fb);
                }
            }
        }

        /// @brief Evaluates sibling factor Grams and validates workspace slots for a multi-factor product out-of-line.
        /// @param[in] p Product term with two or more varying factors.
        /// @param[in] g_base Base buffer slot in `ctx.weighted_bufs`.
        /// @param[in] next_cursor Buffer slot reserved for `w_eff`.
        /// @param[in] varying Number of varying factors in `p`.
        /// @param[in] use_kept True when factor Grams were pre-retained in `ctx.weighted_bufs`.
        /// @param[in] ctx Invariant walk context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] CXXGPR_NOINLINE bool walk_weighted_prepare_factors(
            const ProductTerm& p,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            bool use_kept,
            const WalkWeightedCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            if (!use_kept)
            {
                std::size_t v_idx = 0U;
                for (const auto& f : p.terms)
                {
                    if (is_constant_term(f))
                    {
                        continue;
                    }
                    if (!ensure_nested_ok(ctx.weighted_bufs, g_base + v_idx, n, n, ctx.err))
                    {
                        return false;
                    }
                    const auto g_buf = ctx.weighted_bufs.level(g_base + v_idx, n, n);
                    if (!eval_term_points_rec(
                            f, ctx.x, g_buf, Triangle::Lower, ctx.kernel_scratch, ctx.nested, 0, ctx.cache, ctx.err
                        ))
                    {
                        return false;
                    }
                    ++v_idx;
                }
            }
            else if (ctx.kept_count < varying)
            {
                return fail_workspace_too_small(ctx.err);
            }
            return ensure_nested_ok(ctx.weighted_bufs, next_cursor, n, n, ctx.err);
        }

        /// @brief Builds the effective adjoint weight matrix `w_eff` in slot `next_cursor` out-of-line.
        /// @param[in] weight Parent adjoint weight matrix.
        /// @param[in] scale Product of constant factor values.
        /// @param[in] g_base Base buffer slot holding varying factor Grams.
        /// @param[in] next_cursor Buffer slot receiving `w_eff`.
        /// @param[in] varying Number of varying factors.
        /// @param[in] cur_v Index of the excluded factor being differentiated.
        /// @param[in] ctx Invariant walk context.
        /// @return Read-only view of the populated `w_eff` buffer.
        [[nodiscard]] CXXGPR_NOINLINE MatrixRef<T> walk_weighted_build_weff(
            const MatrixRef<T>& weight,
            T scale,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            std::size_t cur_v,
            const WalkWeightedCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            const auto w_eff = ctx.weighted_bufs.level(next_cursor, n, n);
            copy_into(w_eff, weight, Triangle::Lower);
            if (scale != T{1})
            {
                scale_lower(w_eff, scale);
            }
            for (std::size_t r = 0U; r < varying; ++r)
            {
                if (r == cur_v)
                {
                    continue;
                }
                mul_into(w_eff, ctx.weighted_bufs.level(g_base + r, n, n).as_ref(), Triangle::Lower);
            }
            return w_eff.as_ref();
        }

        /// @brief Contracts the multi-factor product value and fills constant factor gradients out-of-line.
        /// @param[in] p Product term with two or more varying factors.
        /// @param[in] weight Parent adjoint weight matrix.
        /// @param[in] scale Product of constant factor values.
        /// @param[in] g_base Base buffer slot holding varying factor Grams.
        /// @param[in] next_cursor Buffer slot reused as temporary `w_eff`.
        /// @param[in] varying Number of varying factors.
        /// @param[in] grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] has_const True if `p` contains constant factors.
        /// @param[in] ctx Invariant walk context.
        /// @return Contracted scalar value $\langle W, K_{\text{prod}} \rangle_F$.
        [[nodiscard]] CXXGPR_NOINLINE double walk_weighted_finish_product(
            const ProductTerm& p,
            const MatrixRef<T>& weight,
            T scale,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            std::size_t grad_offset,
            bool has_const,
            const WalkWeightedCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            const auto w_eff = ctx.weighted_bufs.level(next_cursor, n, n);
            copy_into(w_eff, weight, Triangle::Lower);
            if (scale != T{1})
            {
                scale_lower(w_eff, scale);
            }
            for (std::size_t r = 1U; r < varying; ++r)
            {
                mul_into(w_eff, ctx.weighted_bufs.level(g_base + r, n, n).as_ref(), Triangle::Lower);
            }
            const double val =
                lower_frobenius(w_eff.as_ref(), ctx.weighted_bufs.level(g_base, n, n).as_ref(), ctx.col_partials);
            if (has_const)
            {
                std::size_t c_off = 0U;
                for (const auto& f : p.terms)
                {
                    const auto [fb, fe] = param_range(f);
                    if (is_constant_term(f))
                    {
                        ctx.out_grads[grad_offset + c_off] = val;
                    }
                    c_off += (fe - fb);
                }
            }
            return val;
        }

        /// @brief Recursive body of `walk_weighted` with minimal per-level stack frame size.
        /// @param[in] term Compiled AST node.
        /// @param[in] weight Lower-triangular adjoint weight matrix `W`.
        /// @param[in] grad_offset Starting offset inside `ctx.out_grads` for `term`.
        /// @param[in] walk_cursor Next free buffer slot in `ctx.weighted_bufs`.
        /// @param[in] need_value True when caller requires $\langle W, K_{\text{term}} \rangle_F$.
        /// @param[in] ctx Invariant walk context.
        /// @param[out] out_val Contracted scalar value on success.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool walk_weighted_rec(
            const Term& term,
            const MatrixRef<T>& weight,
            std::size_t grad_offset,
            std::size_t walk_cursor,
            bool need_value,
            const WalkWeightedCtx& ctx,
            double& out_val
        ) const
        {
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                std::size_t p_off = 0U;
                double value = 0.0;
                for (const auto& child : s->terms)
                {
                    const auto [cb, ce] = param_range(child);
                    double child_val = 0.0;
                    if (!walk_weighted_rec(child, weight, grad_offset + p_off, walk_cursor, need_value, ctx, child_val))
                    {
                        return false;
                    }
                    value += child_val;
                    p_off += (ce - cb);
                }
                out_val = value;
                return true;
            }
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return walk_weighted_leaf_step(
                    *leaf, weight, ctx.out_grads.subspan(grad_offset, leaf->param_count), need_value, ctx, out_val
                );
            }

            const auto& p = std::get<ProductTerm>(term);
            const std::size_t varying = varying_factors(p.terms);
            const T scale = constant_scale(p.terms);
            const bool has_const = (varying < p.terms.size());

            if (varying == 0U)
            {
                walk_weighted_const_only_product(p, weight, scale, grad_offset, ctx, out_val);
                return true;
            }

            if (varying == 1U)
            {
                double val = 0.0;
                std::size_t p_off = 0U;
                std::size_t varying_off = 0U;
                std::size_t varying_count = 0U;
                for (const auto& f : p.terms)
                {
                    const auto [fb, fe] = param_range(f);
                    const std::size_t count = fe - fb;
                    if (!is_constant_term(f))
                    {
                        varying_off = p_off;
                        varying_count = count;
                        if (!walk_weighted_rec(
                                f, weight, grad_offset + p_off, walk_cursor, need_value || has_const, ctx, val
                            ))
                        {
                            return false;
                        }
                    }
                    p_off += count;
                }
                walk_weighted_scale_and_fill_consts(
                    p, scale, grad_offset, varying_off, varying_count, has_const, ctx, val
                );
                out_val = val;
                return true;
            }

            const bool use_kept = (ctx.kept_root == &term);
            const std::size_t g_base = use_kept ? ctx.kept_offset : walk_cursor;
            const std::size_t next_cursor = use_kept ? walk_cursor : (walk_cursor + varying);
            if (!walk_weighted_prepare_factors(p, g_base, next_cursor, varying, use_kept, ctx))
            {
                return false;
            }

            std::size_t p_off = 0U;
            std::size_t cur_v = 0U;
            for (const auto& f : p.terms)
            {
                const auto [fb, fe] = param_range(f);
                if (!is_constant_term(f))
                {
                    const MatrixRef<T> w_eff_ref =
                        walk_weighted_build_weff(weight, scale, g_base, next_cursor, varying, cur_v, ctx);
                    double ignored_val = 0.0;
                    if (!walk_weighted_rec(
                            f, w_eff_ref, grad_offset + p_off, next_cursor + 1U, false, ctx, ignored_val
                        ))
                    {
                        return false;
                    }
                    ++cur_v;
                }
                p_off += (fe - fb);
            }

            out_val = (need_value || has_const)
                ? walk_weighted_finish_product(
                      p, weight, scale, g_base, next_cursor, varying, grad_offset, has_const, ctx
                  )
                : 0.0;
            return true;
        }

        /// @brief Computes weighted parameter gradients $\langle W, \partial K / \partial \theta \rangle_F$ for `term`.
        /// @param[in] term Compiled AST node.
        /// @param[in] x Input point matrix.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[in] weight Lower-triangular adjoint weight matrix `W`.
        /// @param[out] out_grads Output gradient span for `term`.
        /// @param[in,out] kernel_scratch Reusable `n x n` scratch matrix.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in,out] weighted_bufs Working buffer pool for adjoint weights and intermediate Grams.
        /// @param[in] kept_offset Starting slot in `weighted_bufs` when `has_kept` is true.
        /// @param[in] kept_count Number of pre-retained factor Grams when `has_kept` is true.
        /// @param[in] has_kept True when `apply_keeping` pre-retained this product's factor Grams.
        /// @param[in] walk_cursor Next free buffer slot in `weighted_bufs`.
        /// @param[in,out] col_partials Scratch span for deterministic OpenMP reductions.
        /// @param[in] need_value True when caller requires $\langle W, K_{\text{term}} \rangle_F$.
        /// @param[in] ard_s2_buf Optional forward-captured ARD $s^2$ storage.
        /// @param[in] ard_s2_ready Optional readiness bytes for `ard_s2_buf`.
        /// @return Contracted term value, or GprError on failure.
        [[nodiscard]] std::expected<double, GprError> walk_weighted(
            const Term& term,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            MatrixRef<T> weight,
            std::span<double> out_grads,
            MatrixMut<T> kernel_scratch,
            NestedBuffers<T>& nested,
            NestedBuffers<T>& weighted_bufs,
            std::size_t kept_offset,
            std::size_t kept_count,
            bool has_kept,
            std::size_t walk_cursor,
            std::span<double> col_partials,
            bool need_value,
            std::span<const T> ard_s2_buf = {},
            std::span<const std::uint8_t> ard_s2_ready = {}
        ) const
        {
            std::optional<GprError> err;
            const WalkWeightedCtx ctx{
                .x = x,
                .cache = cache,
                .ard_s2_buf = ard_s2_buf,
                .ard_s2_ready = ard_s2_ready,
                .out_grads = out_grads,
                .kernel_scratch = kernel_scratch,
                .nested = nested,
                .weighted_bufs = weighted_bufs,
                .col_partials = col_partials,
                .kept_root = has_kept ? &term : nullptr,
                .kept_offset = kept_offset,
                .kept_count = kept_count,
                .err = err,
            };
            double val = 0.0;
            if (!walk_weighted_rec(term, weight, 0U, walk_cursor, need_value, ctx, val))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return val;
        }

        // --- RFP Evaluation & Adjoint Contraction Helpers ---

        /// @brief Validates squared-distance matrix and destination RFP view before distance-only evaluation.
        /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on mode, shape, or finiteness failure.
        [[nodiscard]] std::expected<void, GprError> validate_rfp_dist_call(MatrixRef<T> dist, RfpRef<T> out) const
        {
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0U || dist.cols() == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (dist.rows() != dist.cols())
            {
                return std::unexpected(
                    GprError::length_mismatch("distance matrix for square evaluation must be square")
                );
            }
            if (out.order() != dist.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            const std::size_t n = dist.rows();
            for (std::size_t col = 0U; col < n; ++col)
            {
                if (!detail::all_finite_slice(&dist(col, col), n - col))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates coordinate matrix shape, RFP output order, and ARD dimensions without scanning entries.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on empty, order, or ARD dimension mismatch.
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_shape(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (x.rows() == 0U || x.cols() == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            return validate_ard_dims(x.cols());
        }

        /// @brief Validates coordinate matrix shape, ARD dimensions, and elementwise finiteness for RFP calls.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on shape or finiteness failure.
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_call(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (auto shape = validate_rfp_points_shape(x, out); !shape.has_value())
            {
                return shape;
            }
            return require_matrix_finite_simd(x);
        }

        /// @brief Checks that nested RFP buffer pool covers `level_idx` for matrix order `order`.
        /// @param[in] nested Nested buffer pool to verify.
        /// @param[in] level_idx Required nested slot index.
        /// @param[in] order Matrix order `n`.
        /// @param[out] err Error slot populated on insufficient capacity.
        /// @return True when capacity suffices, false after setting `err`.
        [[nodiscard]] bool ensure_rfp_nested_ok(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t order, std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.rfp_depth() <= level_idx || nested.rfp_stride() < rfp_size(order))
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief Context bundle passed across recursive RFP kernel evaluation calls.
        /// @tparam LeafEval Callable evaluating a single leaf into an RFP destination view.
        template <typename LeafEval> struct RfpEvalCtx
        {
            /// @brief Pre-allocated nested buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Shared optional error slot capturing the first failure.
            std::optional<GprError>& err;
            /// @brief Leaf evaluation callback invoked for LeafRef nodes.
            const LeafEval& eval_leaf;
        };

        /// @brief Iteratively evaluates a kernel term tree into normal lower RFP storage.
        /// @details Uses a compact inline frame stack (falling back to heap storage only beyond 16 levels) so deep
        /// alternating kernel trees stay well within tight thread stack budgets in Debug builds while keeping zero
        /// heap allocations on normal hot paths (including MSVC Debug).
        /// @tparam LeafEval Callable evaluating a leaf node into `out`.
        /// @param[in] root_term Root AST term node.
        /// @param[out] root_out Normal lower RFP destination buffer.
        /// @param[in,out] root_scratch Temporary non-aliasing RFP buffer.
        /// @param[in] root_level_idx Initial nested recursion depth.
        /// @param[in] ctx Shared evaluation context.
        /// @return True on success, false if `ctx.err` captured a failure.
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rfp_rec(
            const Term& root_term,
            const RfpMut<T>& root_out,
            const RfpMut<T>& root_scratch,
            std::size_t root_level_idx,
            const RfpEvalCtx<LeafEval>& ctx
        ) const
        {
            struct EvalRfpFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* scratch_data{nullptr};
                T* pending_rhs{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                T scale{T{1}};
                bool is_sum{false};
                bool has_varying{false};
            };

            const std::size_t n = root_out.order();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<EvalRfpFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<EvalRfpFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const EvalRfpFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> EvalRfpFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            T* cur_scratch = root_scratch.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;

                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!ctx.eval_leaf(leaf->leaf_idx, RfpMut<T>(cur_out, n), cur_level, ctx.err))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    EvalRfpFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.scratch_data = cur_scratch;
                    frame.level_idx = cur_level;
                    frame.is_sum = is_sum;
                    if (is_sum)
                    {
                        frame.child_idx = 1U;
                        frame.pending_rhs = nullptr;
                        push_frame(frame);
                        cur_term = &terms[0];
                        continue;
                    }
                    frame.scale = constant_scale(terms);
                    frame.child_idx = 0U;
                    frame.has_varying = false;
                    frame.pending_rhs = nullptr;
                    push_frame(frame);
                    has_completed = true;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    EvalRfpFrame& top = top_frame();
                    const RfpMut<T> out_rfp(top.out_data, n);
                    if (top.pending_rhs != nullptr)
                    {
                        if (top.is_sum)
                        {
                            detail::add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        else
                        {
                            detail::mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        top.pending_rhs = nullptr;
                    }

                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;

                    if (top.is_sum)
                    {
                        if (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs = top.scratch_data;
                                cur_term = &child;
                                cur_out = top.scratch_data;
                                cur_scratch = top.out_data;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                                top.pending_rhs = buf.data();
                                cur_term = &child;
                                cur_out = buf.data();
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                        }
                        else
                        {
                            pop_frame();
                        }
                    }
                    else
                    {
                        while (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (is_constant_term(child))
                            {
                                continue;
                            }
                            if (!top.has_varying)
                            {
                                top.has_varying = true;
                                top.pending_rhs = nullptr;
                                cur_term = &child;
                                cur_out = top.out_data;
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx;
                            }
                            else if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs = top.scratch_data;
                                cur_term = &child;
                                cur_out = top.scratch_data;
                                cur_scratch = top.out_data;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                                top.pending_rhs = buf.data();
                                cur_term = &child;
                                cur_out = buf.data();
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                            break;
                        }
                        if (has_completed)
                        {
                            if (!top.has_varying)
                            {
                                detail::fill_rfp(out_rfp, top.scale);
                            }
                            else if (top.scale != T{1})
                            {
                                detail::scale_rfp(out_rfp, top.scale);
                            }
                            pop_frame();
                        }
                    }
                }
            }
        }

        /// @brief Evaluates a `CustomKernel` leaf into dense nested scratch and packs lower triangle into RFP.
        /// @param[in] custom Custom kernel leaf wrapper.
        /// @param[in] n Matrix order.
        /// @param[in] x Training coordinate matrix (unused when `dist_ptr != nullptr`).
        /// @param[in] dist_ptr Optional precomputed squared-distance matrix pointer.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Nested dense scratch providing one or two n x n levels.
        /// @return Empty expected on success, or GprError on evaluation/packing failure.
        [[nodiscard]] std::expected<void, GprError> eval_custom_leaf_rfp(
            const CustomKernel& custom,
            std::size_t n,
            MatrixRef<T> x,
            const MatrixRef<T>* dist_ptr,
            RfpMut<T> out,
            NestedBuffers<T>& nested
        ) const
        {
            if (dist_ptr != nullptr)
            {
                if (auto ok = ensure_nested(nested, 0U, n, n); !ok.has_value())
                {
                    return ok;
                }
                auto dense_out = nested.level(0U, n, n);
                if (auto res = custom.template term<T>().apply(*dist_ptr, dense_out, Triangle::Lower); !res.has_value())
                {
                    return res;
                }
                return linalg::rfp::dense_lower_to_rfp(dense_out.as_ref(), out);
            }
            if (auto ok = ensure_nested(nested, 1U, n, n); !ok.has_value())
            {
                return ok;
            }
            auto dist_buf = nested.level(0U, n, n);
            auto dense_out = nested.level(1U, n, n);
            fill_square_sq_dist(x, dist_buf);
            if (auto res = custom.template term<T>().apply(dist_buf.as_ref(), dense_out, Triangle::Lower);
                !res.has_value())
            {
                return res;
            }
            return linalg::rfp::dense_lower_to_rfp(dense_out.as_ref(), out);
        }

        /// @brief Evaluates one kernel leaf from squared distances into RFP storage.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] dist n x n squared-distance matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense scratch pool used if the leaf is custom.
        /// @param[out] err Shared error slot.
        /// @return True on success, false when `err` records a failure.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_dist_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> dist,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                return capture_expected(eval_custom_leaf_rfp(*custom, dist.rows(), {}, &dist, out, nested), err);
            }
            return capture_expected(detail::leaf_apply_dist_rfp(kl, dist, out, exp_mode), err);
        }

        /// @brief Evaluates one coordinate kernel leaf into RFP storage while optionally capturing ARD $s^2$.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested buffer pool used for custom leaves.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional buffer capturing RFP-ordered ARD $s^2$.
        /// @param[in,out] ard_s2_ready Readiness byte flags updated when ARD $s^2$ is captured.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_at_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (cache != nullptr && cache->has_dist() && leaf_reads_distances(kl))
            {
                const MatrixRef<T> dv = cache->dist_view();
                if (const auto* custom = std::get_if<CustomKernel>(&kl))
                {
                    return eval_custom_leaf_rfp(*custom, x.rows(), x, &dv, out, nested);
                }
                return detail::leaf_apply_dist_rfp(kl, dv, out, exp_mode);
            }
            if (leaf_needs_ard(kl))
            {
                std::span<T> out_ard_s2{};
                const std::size_t slot = leaf_ard_slots[leaf_idx];
                const std::size_t per_dim = rfp_size(x.rows());
                if (slot < ard_s2_ready.size() && per_dim > 0U && (ard_s2_buf.size() / per_dim) > slot)
                {
                    out_ard_s2 = ard_s2_buf.subspan(slot * per_dim, per_dim);
                }
                std::expected<void, GprError> res;
                if (cache != nullptr && cache->has_ard())
                {
                    res = detail::leaf_apply_ard_packed_rfp(
                        kl, cached_ls[leaf_idx], cache->ard_packed(), x.rows(), out, exp_mode, out_ard_s2
                    );
                }
                else
                {
                    res = detail::leaf_apply_points_rfp(kl, x, out, exp_mode, cached_ls[leaf_idx], out_ard_s2);
                }
                if (res.has_value() && !out_ard_s2.empty())
                {
                    ard_s2_ready[slot] = 1U;
                }
                return res;
            }
            if (const auto* custom = std::get_if<CustomKernel>(&kl))
            {
                return eval_custom_leaf_rfp(*custom, x.rows(), x, nullptr, out, nested);
            }
            return detail::leaf_apply_points_rfp(kl, x, out, exp_mode, cached_ls[leaf_idx]);
        }

        /// @brief Evaluates one coordinate leaf in RFP mode and captures any error into `err`.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested scratch pool.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @param[out] err Error slot.
        /// @return True on success, false on error.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_points_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_buf,
            std::span<std::uint8_t> ard_s2_ready,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(eval_leaf_at_rfp(leaf_idx, x, out, nested, cache, ard_s2_buf, ard_s2_ready), err);
        }

        /// @brief Recursively evaluates a coordinate kernel AST term into RFP storage.
        /// @param[in] term AST term node.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in] level_idx Recursion depth index.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] err Shared error slot.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return True on success, false when `err` records a failure.
        [[nodiscard]] bool eval_term_points_rfp_rec(
            const Term& term,
            const MatrixRef<T>& x,
            const RfpMut<T>& out,
            const RfpMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const auto leaf_eval =
                [this, &x, &nested, cache, ard_s2_buf, ard_s2_ready](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_points_rfp_step(leaf_idx, x, dst, nested, cache, ard_s2_buf, ard_s2_ready, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rfp_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Evaluates a squared-distance kernel AST term into RFP storage.
        /// @param[in] term Root AST term.
        /// @param[in] dist Squared-distance matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_term_dist_rfp(
            const Term& term, MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const
        {
            std::optional<GprError> err;
            const auto leaf_eval =
                [this, &dist, &nested](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_dist_rfp_step(leaf_idx, dist, dst, nested, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{.nested = nested, .err = err, .eval_leaf = leaf_eval};
            if (!eval_term_rfp_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates a coordinate kernel AST term into RFP storage.
        /// @param[in] term Root AST term.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in] level_idx Initial nested level index.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_term_points_rfp(
            const Term& term,
            MatrixRef<T> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_points_rfp_rec(
                    term, x, out, scratch, nested, level_idx, cache, err, ard_s2_buf, ard_s2_ready
                ))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one coordinate leaf into RFP storage, incrementally updating ARD $s^2$ when enabled.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Coordinate matrix.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested buffer pool.
        /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
        /// @param[in,out] prev_ls Baseline lengthscales matching `ard_s2_cache`.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental delta updates applied.
        /// @param[in] commit_s2 True to commit accepted baseline updates into `ard_s2_cache`.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_ard_incremental_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], x, ard_packed, x.rows(), out, exp_mode, ard_s2_cache, prev_ls, s2_valid,
                    inc_steps, commit_s2
                );
            }
            return eval_leaf_at_rfp(leaf_idx, x, out, nested, cache);
        }

        /// @brief Context passed when combining precomputed per-leaf RFP Gram matrices.
        struct CombineRfpCtx
        {
            /// @brief Span of immutable per-leaf RFP Gram views.
            std::span<const RfpRef<T>> leaf_grams;
            /// @brief Pre-allocated nested RFP buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Error slot capturing the first composite combination failure.
            std::optional<GprError>& err;
        };

        /// @brief Iteratively combines precomputed leaf RFP Gram matrices according to sum/product AST nodes.
        /// @param[in] root_term Root AST node to combine.
        /// @param[out] root_out Normal lower RFP destination view.
        /// @param[in] root_level_idx Initial nested recursion depth.
        /// @param[in] ctx Combination context.
        /// @return True on success, false if `ctx.err` records an error.
        [[nodiscard]] bool eval_combine_rfp_rec(
            const Term& root_term, const RfpMut<T>& root_out, std::size_t root_level_idx, const CombineRfpCtx& ctx
        ) const
        {
            struct CombineFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* pending_rhs{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                bool is_sum{false};
            };

            const std::size_t n = root_out.order();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<CombineFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<CombineFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const CombineFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> CombineFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;
                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    detail::copy_rfp(RfpMut<T>(cur_out, n), ctx.leaf_grams[leaf->leaf_idx]);
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    CombineFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.level_idx = cur_level;
                    frame.child_idx = 1U;
                    frame.is_sum = is_sum;
                    push_frame(frame);
                    cur_term = &terms[0];
                    continue;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    CombineFrame& top = top_frame();
                    const RfpMut<T> out_rfp(top.out_data, n);
                    if (top.pending_rhs != nullptr)
                    {
                        if (top.is_sum)
                        {
                            detail::add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        else
                        {
                            detail::mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        top.pending_rhs = nullptr;
                    }
                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;
                    while (top.child_idx < terms.size())
                    {
                        const Term& child = terms[top.child_idx++];
                        if (const auto* leaf = std::get_if<LeafRef>(&child))
                        {
                            if (top.is_sum)
                            {
                                detail::add_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            else
                            {
                                detail::mul_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            continue;
                        }
                        if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                        {
                            return false;
                        }
                        const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                        top.pending_rhs = buf.data();
                        cur_term = &child;
                        cur_out = buf.data();
                        cur_level = top.level_idx + 1U;
                        has_completed = false;
                        break;
                    }
                    if (has_completed)
                    {
                        pop_frame();
                    }
                }
            }
        }

        /// @brief Evaluates composite Gram matrix in RFP storage while retaining top-level product factor Grams.
        /// @param[in] x Coordinate matrix.
        /// @param[in] cache Optional precomputed distance cache.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in,out] kept_bufs Nested RFP buffer pool retaining product factors for adjoints.
        /// @param[in] products Number of product terms to keep.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ storage.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_keeping_rfp_impl(
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            NestedBuffers<T>& kept_bufs,
            std::size_t products,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const auto roots = root_terms();
            if (roots.empty())
            {
                return std::unexpected(GprError::unsupported_kernel_operation("composite kernel has no terms"));
            }
            if (!ard_s2_ready.empty())
            {
                std::ranges::fill(ard_s2_ready, std::uint8_t{0});
            }
            const std::size_t n = out.order();
            const std::size_t rfp_len = rfp_size(n);
            std::size_t kept = 0U;
            std::size_t offset = 0U;
            for (std::size_t r_idx = 0U; r_idx < roots.size(); ++r_idx)
            {
                const Term& t = roots[r_idx];
                RfpMut<T> target = (r_idx == 0U) ? out : scratch;
                bool keeps = false;
                if (const auto* p = std::get_if<ProductTerm>(&t))
                {
                    const std::size_t v = varying_factors(p->terms);
                    if (v >= 2U && kept < products)
                    {
                        keeps = true;
                        ++kept;
                        const T scale = constant_scale(p->terms);
                        std::size_t v_idx = 0U;
                        for (const auto& f : p->terms)
                        {
                            if (is_constant_term(f))
                            {
                                continue;
                            }
                            if (kept_bufs.rfp_depth() <= (offset + v_idx) || kept_bufs.rfp_stride() < rfp_len)
                            {
                                return std::unexpected(GprError::workspace_too_small());
                            }
                            auto kbuf = kept_bufs.rfp_level(offset + v_idx, n);
                            RfpMut<T> tmp = scratch;
                            std::size_t sub_level = 0U;
                            if (r_idx > 0U && v_idx > 0U && !std::holds_alternative<LeafRef>(f))
                            {
                                std::optional<GprError> nested_err;
                                if (!ensure_rfp_nested_ok(nested, 0U, n, nested_err))
                                {
                                    return std::unexpected(nested_err.value_or(GprError::workspace_too_small()));
                                }
                                tmp = nested.rfp_level(0U, n);
                                sub_level = 1U;
                            }
                            if (auto res = eval_term_points_rfp(
                                    f, x, kbuf, tmp, nested, sub_level, cache, ard_s2_buf, ard_s2_ready
                                );
                                !res.has_value())
                            {
                                return res;
                            }
                            if (v_idx == 0U)
                            {
                                detail::copy_rfp(target, kbuf.as_ref());
                                if (scale != T{1})
                                {
                                    detail::scale_rfp(target, scale);
                                }
                            }
                            else
                            {
                                detail::mul_rfp(target, kbuf.as_ref());
                            }
                            ++v_idx;
                        }
                        offset += v;
                    }
                }
                if (!keeps)
                {
                    if (r_idx == 0U || std::holds_alternative<LeafRef>(t))
                    {
                        if (auto res = eval_term_points_rfp(
                                t, x, target, scratch, nested, 0U, cache, ard_s2_buf, ard_s2_ready
                            );
                            !res.has_value())
                        {
                            return res;
                        }
                    }
                    else
                    {
                        std::optional<GprError> nested_err;
                        if (!ensure_rfp_nested_ok(nested, 0U, n, nested_err))
                        {
                            return std::unexpected(nested_err.value_or(GprError::workspace_too_small()));
                        }
                        auto nbuf = nested.rfp_level(0U, n);
                        if (auto res =
                                eval_term_points_rfp(t, x, nbuf, scratch, nested, 1U, cache, ard_s2_buf, ard_s2_ready);
                            !res.has_value())
                        {
                            return res;
                        }
                        detail::add_rfp(out, nbuf.as_ref());
                        continue;
                    }
                }
                if (r_idx > 0U)
                {
                    detail::add_rfp(out, target.as_ref());
                }
            }
            return {};
        }

        /// @brief Mutable state carried across single-pass RFP weighted gradient contractions.
        struct WalkWeightedRfpCtx
        {
            /// @brief Training feature matrix view.
            MatrixRef<T> x;
            /// @brief Optional precomputed distance/ARD cache.
            const DistanceCache<T>* cache;
            /// @brief Forward-captured RFP-ordered ARD $s^2$ buffer.
            std::span<const T> ard_s2_buf;
            /// @brief Readiness bytes for `ard_s2_buf`.
            std::span<const std::uint8_t> ard_s2_ready;
            /// @brief Output hyperparameter gradient accumulator span.
            std::span<double> out_grads;
            /// @brief Non-aliasing RFP scratch matrix view.
            RfpMut<T> rfp_scratch;
            /// @brief Dense n x n scratch matrix view used only for custom leaves.
            MatrixMut<T> custom_dense_scratch;
            /// @brief Nested buffer pool for forward term/leaf evaluations.
            NestedBuffers<T>& nested;
            /// @brief Nested RFP adjoint pool for reverse-mode factor products.
            NestedBuffers<T>& weighted_bufs;
            /// @brief Per-column partial sum scratch for deterministic reductions.
            std::span<double> col_partials;
            /// @brief Product root term whose kept factor Grams reside in `weighted_bufs`, or nullptr.
            const Term* kept_root;
            /// @brief Slot offset inside `weighted_bufs` for kept product factors.
            std::size_t kept_offset;
            /// @brief Number of kept factor Grams available.
            std::size_t kept_count;
            /// @brief Shared error slot capturing the first failure.
            std::optional<GprError>& err;
        };

        /// @brief Evaluates weighted parameter gradients and optional value contraction for one coordinate leaf in RFP.
        /// @param[in] leaf Leaf AST reference.
        /// @param[in] weight Incoming symmetric RFP adjoint weight matrix.
        /// @param[out] out_grads Subspan receiving gradients for `leaf`.
        /// @param[in] need_value True when parent product needs `<weight, K_leaf>_F`.
        /// @param[in] ctx Shared contraction context.
        /// @param[out] out_val Receives `<weight, K_leaf>_F` when `need_value` is true.
        /// @return True on success, false if `ctx.err` captured a failure.
        [[nodiscard]] CXXGPR_NOINLINE bool walk_weighted_rfp_leaf_step(
            const LeafRef& leaf,
            const RfpRef<T>& weight,
            std::span<double> out_grads,
            bool need_value,
            const WalkWeightedRfpCtx& ctx,
            double& out_val
        ) const
        {
            const KernelLeaf& kl = leaves[leaf.leaf_idx];
            if (const auto* ck = std::get_if<ConstantKernel>(&kl))
            {
                const double val = ck->constant() * detail::lower_sum_rfp(weight, ctx.col_partials);
                out_grads[0] = val;
                out_val = val;
                return true;
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&kl))
            {
                const double val = wk->variance() * detail::lower_diag_sum_rfp(weight);
                out_grads[0] = val;
                out_val = need_value ? val : 0.0;
                return true;
            }
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (ctx.cache != nullptr && ctx.cache->has_ard()) ? ctx.cache->ard_packed() : std::span<const T>{};
                std::span<const T> precomputed_s2{};
                const std::size_t slot = leaf_ard_slots[leaf.leaf_idx];
                const std::size_t per_dim = rfp_size(ctx.x.rows());
                if (slot < ctx.ard_s2_ready.size() && ctx.ard_s2_ready[slot] != 0U && per_dim > 0U
                    && (ctx.ard_s2_buf.size() / per_dim) > slot)
                {
                    precomputed_s2 = ctx.ard_s2_buf.subspan(slot * per_dim, per_dim);
                }
                return capture_expected_double(
                    detail::leaf_ard_weighted_grads_rfp(
                        kl, cached_ls[leaf.leaf_idx], ctx.x, ard_packed, weight, ctx.rfp_scratch, ctx.col_partials,
                        out_grads, need_value, exp_mode, precomputed_s2
                    ),
                    out_val, ctx.err
                );
            }
            if (std::holds_alternative<RbfKernel>(kl) || std::holds_alternative<MaternKernel>(kl)
                || std::holds_alternative<PeriodicKernel>(kl) || std::holds_alternative<RationalQuadraticKernel>(kl)
                || std::holds_alternative<LinearKernel>(kl))
            {
                const MatrixRef<T> dist_view =
                    (ctx.cache != nullptr && ctx.cache->has_dist()) ? ctx.cache->dist_view() : MatrixRef<T>{};
                return capture_expected_double(
                    detail::leaf_iso_weighted_grads_rfp(
                        kl, ctx.x, dist_view, weight, ctx.rfp_scratch, ctx.col_partials, out_grads, need_value, exp_mode
                    ),
                    out_val, ctx.err
                );
            }
            const std::size_t n = ctx.x.rows();
            if (ctx.custom_dense_scratch.rows() != n || ctx.custom_dense_scratch.cols() != n
                || ctx.custom_dense_scratch.data() == nullptr)
            {
                return fail_workspace_too_small(ctx.err);
            }
            for (std::size_t p = 0U; p < leaf.param_count; ++p)
            {
                if (!capture_expected(
                        grad_leaf_at(
                            leaf.leaf_idx, ctx.x, ctx.cache, ctx.custom_dense_scratch, p, Triangle::Lower, ctx.nested, 0
                        ),
                        ctx.err
                    ))
                {
                    return false;
                }
                if (!capture_expected(
                        linalg::rfp::dense_lower_to_rfp(ctx.custom_dense_scratch.as_ref(), ctx.rfp_scratch), ctx.err
                    ))
                {
                    return false;
                }
                out_grads[p] = detail::lower_frobenius_rfp(weight, ctx.rfp_scratch.as_ref(), ctx.col_partials);
            }
            if (need_value)
            {
                if (!capture_expected(
                        eval_leaf_at(
                            leaf.leaf_idx, ctx.x, ctx.custom_dense_scratch, Triangle::Lower, ctx.nested, 0, ctx.cache
                        ),
                        ctx.err
                    ))
                {
                    return false;
                }
                if (!capture_expected(
                        linalg::rfp::dense_lower_to_rfp(ctx.custom_dense_scratch.as_ref(), ctx.rfp_scratch), ctx.err
                    ))
                {
                    return false;
                }
                out_val = detail::lower_frobenius_rfp(weight, ctx.rfp_scratch.as_ref(), ctx.col_partials);
                return true;
            }
            out_val = 0.0;
            return true;
        }

        /// @brief Writes weighted gradient for an all-constant product term in RFP mode.
        /// @param[in] p Product AST node whose children are all ConstantKernels.
        /// @param[in] weight Incoming RFP adjoint weight matrix.
        /// @param[in] scale Precomputed product of constant leaf values.
        /// @param[in] grad_offset Parameter offset into `ctx.out_grads`.
        /// @param[in] ctx Shared contraction context.
        /// @param[out] out_val Receives the full product contraction value.
        CXXGPR_NOINLINE void walk_weighted_rfp_const_only(
            const ProductTerm& p,
            const RfpRef<T>& weight,
            T scale,
            std::size_t grad_offset,
            const WalkWeightedRfpCtx& ctx,
            double& out_val
        ) const
        {
            const double val = static_cast<double>(scale) * detail::lower_sum_rfp(weight, ctx.col_partials);
            std::size_t p_off = 0U;
            for (const auto& f : p.terms)
            {
                const auto [fb, fe] = param_range(f);
                ctx.out_grads[grad_offset + p_off] = val;
                p_off += (fe - fb);
            }
            out_val = val;
        }

        /// @brief Applies constant-factor scaling to varying child gradients and fills constant-factor gradients.
        /// @param[in] p Product AST node.
        /// @param[in] scale Product of constant child factors.
        /// @param[in] grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] varying_off Offset of the single varying child parameters relative to `grad_offset`.
        /// @param[in] varying_count Parameter count of the single varying child.
        /// @param[in] has_const True if `p` includes at least one constant child.
        /// @param[in] ctx Shared contraction context.
        /// @param[in,out] val Unscaled contraction value updated in place by `scale`.
        CXXGPR_NOINLINE void walk_weighted_rfp_scale_and_fill_consts(
            const ProductTerm& p,
            T scale,
            std::size_t grad_offset,
            std::size_t varying_off,
            std::size_t varying_count,
            bool has_const,
            const WalkWeightedRfpCtx& ctx,
            double& val
        ) const
        {
            if (has_const && scale != T{1})
            {
                const auto scale_d = static_cast<double>(scale);
                val *= scale_d;
                for (double& g : ctx.out_grads.subspan(grad_offset + varying_off, varying_count))
                {
                    g *= scale_d;
                }
            }
            if (has_const)
            {
                std::size_t c_off = 0U;
                for (const auto& f : p.terms)
                {
                    const auto [fb, fe] = param_range(f);
                    if (is_constant_term(f))
                    {
                        ctx.out_grads[grad_offset + c_off] = val;
                    }
                    c_off += (fe - fb);
                }
            }
        }

        /// @brief Ensures all varying child factor RFP Grams reside in `ctx.weighted_bufs` prior to adjoint walk.
        /// @param[in] p Product AST node.
        /// @param[in] g_base Base slot index in `ctx.weighted_bufs`.
        /// @param[in] next_cursor Scratch slot index following factor slots.
        /// @param[in] varying Number of non-constant child terms.
        /// @param[in] use_kept True when child Grams were already retained during forward `eval_keeping_rfp_impl`.
        /// @param[in] ctx Shared contraction context.
        /// @return True on success, false when `ctx.err` captures an error.
        [[nodiscard]] CXXGPR_NOINLINE bool walk_weighted_rfp_prepare_factors(
            const ProductTerm& p,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            bool use_kept,
            const WalkWeightedRfpCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            if (!use_kept)
            {
                std::size_t v_idx = 0U;
                for (const auto& f : p.terms)
                {
                    if (is_constant_term(f))
                    {
                        continue;
                    }
                    if (!ensure_rfp_nested_ok(ctx.weighted_bufs, g_base + v_idx, n, ctx.err))
                    {
                        return false;
                    }
                    const auto g_buf = ctx.weighted_bufs.rfp_level(g_base + v_idx, n);
                    if (!eval_term_points_rfp_rec(f, ctx.x, g_buf, ctx.rfp_scratch, ctx.nested, 0, ctx.cache, ctx.err))
                    {
                        return false;
                    }
                    ++v_idx;
                }
            }
            else if (ctx.kept_count < varying)
            {
                return fail_workspace_too_small(ctx.err);
            }
            return ensure_rfp_nested_ok(ctx.weighted_bufs, next_cursor, n, ctx.err);
        }

        /// @brief Forms effective RFP adjoint `weight * scale * prod_{r != cur_v} G_r` in slot `next_cursor`.
        /// @param[in] weight Incoming RFP adjoint weight matrix.
        /// @param[in] scale Product of constant child factors.
        /// @param[in] g_base Base slot index of varying child RFP Grams.
        /// @param[in] next_cursor Output slot index receiving `w_eff`.
        /// @param[in] varying Number of varying children.
        /// @param[in] cur_v Index of excluded varying child.
        /// @param[in] ctx Shared contraction context.
        /// @return Immutable `RfpRef<T>` view over `w_eff`.
        [[nodiscard]] CXXGPR_NOINLINE RfpRef<T> walk_weighted_rfp_build_weff(
            const RfpRef<T>& weight,
            T scale,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            std::size_t cur_v,
            const WalkWeightedRfpCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            const auto w_eff = ctx.weighted_bufs.rfp_level(next_cursor, n);
            detail::copy_rfp(w_eff, weight);
            if (scale != T{1})
            {
                detail::scale_rfp(w_eff, scale);
            }
            for (std::size_t r = 0U; r < varying; ++r)
            {
                if (r == cur_v)
                {
                    continue;
                }
                detail::mul_rfp(w_eff, ctx.weighted_bufs.rfp_level(g_base + r, n).as_ref());
            }
            return w_eff.as_ref();
        }

        /// @brief Finishes product contraction `<weight, K_p>_F` and populates constant-child gradients.
        /// @param[in] p Product AST node.
        /// @param[in] weight Incoming RFP adjoint weight matrix.
        /// @param[in] scale Product of constant child factors.
        /// @param[in] g_base Base slot index of varying child RFP Grams.
        /// @param[in] next_cursor Scratch slot index used to accumulate factor product.
        /// @param[in] varying Number of varying children.
        /// @param[in] grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] has_const True if `p` includes at least one constant child.
        /// @param[in] ctx Shared contraction context.
        /// @return Full weighted contraction `<weight, K_p>_F`.
        [[nodiscard]] CXXGPR_NOINLINE double walk_weighted_rfp_finish_product(
            const ProductTerm& p,
            const RfpRef<T>& weight,
            T scale,
            std::size_t g_base,
            std::size_t next_cursor,
            std::size_t varying,
            std::size_t grad_offset,
            bool has_const,
            const WalkWeightedRfpCtx& ctx
        ) const
        {
            const std::size_t n = ctx.x.rows();
            const auto w_eff = ctx.weighted_bufs.rfp_level(next_cursor, n);
            detail::copy_rfp(w_eff, weight);
            if (scale != T{1})
            {
                detail::scale_rfp(w_eff, scale);
            }
            for (std::size_t r = 1U; r < varying; ++r)
            {
                detail::mul_rfp(w_eff, ctx.weighted_bufs.rfp_level(g_base + r, n).as_ref());
            }
            const double val = detail::lower_frobenius_rfp(
                w_eff.as_ref(), ctx.weighted_bufs.rfp_level(g_base, n).as_ref(), ctx.col_partials
            );
            if (has_const)
            {
                std::size_t c_off = 0U;
                for (const auto& f : p.terms)
                {
                    const auto [fb, fe] = param_range(f);
                    if (is_constant_term(f))
                    {
                        ctx.out_grads[grad_offset + c_off] = val;
                    }
                    c_off += (fe - fb);
                }
            }
            return val;
        }

        /// @brief Stack frame for iterative RFP adjoint weight propagation across deep kernel trees.
        struct WalkWeightedRfpFrame
        {
            /// @brief Active AST node category for this frame.
            enum class Kind : std::uint8_t
            {
                /// @brief SumTerm frame accumulating child value contractions.
                Sum,
                /// @brief ProductTerm frame with a single varying child and optional constant scale.
                ProductSingle,
                /// @brief ProductTerm frame with multiple varying children sharing prepared factor buffers.
                ProductMulti,
            };

            /// @brief Active AST node category.
            Kind kind{Kind::Sum};
            /// @brief True when the parent requires `<weight, K_term>_F`.
            bool need_value{false};
            /// @brief True when the ProductTerm contains constant factors.
            bool has_const{false};
            /// @brief Pointer to the AST node represented by this frame.
            const Term* term{nullptr};
            /// @brief Incoming symmetric RFP adjoint matrix for this node.
            RfpRef<T> weight;
            /// @brief Base offset into `ctx.out_grads`.
            std::size_t grad_offset{0U};
            /// @brief Base adjoint buffer slot in `ctx.weighted_bufs`.
            std::size_t walk_cursor{0U};
            /// @brief Index of the next child term to visit.
            std::size_t child_idx{0U};
            /// @brief Accumulated parameter offset across visited children.
            std::size_t p_off{0U};
            /// @brief Parameter offset of the single varying factor in a ProductSingle frame.
            std::size_t varying_off{0U};
            /// @brief Parameter count of the single varying factor in a ProductSingle frame.
            std::size_t varying_count{0U};
            /// @brief Base slot in `ctx.weighted_bufs` storing prepared ProductMulti factor Grams.
            std::size_t g_base{0U};
            /// @brief First free adjoint slot after prepared ProductMulti factor Grams.
            std::size_t next_cursor{0U};
            /// @brief Number of varying factors in a ProductMulti frame.
            std::size_t varying{0U};
            /// @brief Index of the next varying factor in a ProductMulti frame.
            std::size_t cur_v{0U};
            /// @brief Folded constant factor product for ProductSingle and ProductMulti frames.
            T scale{T{1}};
            /// @brief Running sum of child `<weight, K_child>_F` contractions for Sum frames.
            double accum{0.0};
        };

        /// @brief Iteratively propagates RFP adjoint weights down an AST term to accumulate parameter gradients.
        /// @details Uses a compact inline frame stack (falling back to heap storage only beyond 16 levels) so deep
        /// alternating kernel trees stay within tight thread stack budgets even in unoptimized Debug builds while
        /// preserving zero heap allocations on normal hot paths.
        /// @param[in] root_term Root AST term.
        /// @param[in] root_weight Incoming symmetric RFP adjoint matrix.
        /// @param[in] root_grad_offset Base offset into `ctx.out_grads`.
        /// @param[in] root_walk_cursor Next free slot in `ctx.weighted_bufs`.
        /// @param[in] root_need_value True when caller requires `<weight, K_term>_F`.
        /// @param[in] ctx Shared contraction context.
        /// @param[out] out_val Receives `<weight, K_term>_F` when `root_need_value` is true.
        /// @return True on success, false if `ctx.err` records an error.
        [[nodiscard]] bool walk_weighted_rfp_rec(
            const Term& root_term,
            const RfpRef<T>& root_weight,
            std::size_t root_grad_offset,
            std::size_t root_walk_cursor,
            bool root_need_value,
            const WalkWeightedRfpCtx& ctx,
            double& out_val
        ) const
        {
            constexpr std::size_t k_inline_depth = 16U;
            std::array<WalkWeightedRfpFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<WalkWeightedRfpFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const WalkWeightedRfpFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> WalkWeightedRfpFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            RfpRef<T> cur_weight = root_weight;
            std::size_t cur_grad_offset = root_grad_offset;
            std::size_t cur_walk_cursor = root_walk_cursor;
            bool cur_need_value = root_need_value;

            for (;;)
            {
                bool has_completed = false;
                double completed_val = 0.0;

                if (const auto* s = std::get_if<SumTerm>(cur_term))
                {
                    if (s->terms.empty())
                    {
                        completed_val = 0.0;
                        has_completed = true;
                    }
                    else
                    {
                        const auto [cb, ce] = param_range(s->terms[0]);
                        WalkWeightedRfpFrame frame{};
                        frame.kind = WalkWeightedRfpFrame::Kind::Sum;
                        frame.need_value = cur_need_value;
                        frame.term = cur_term;
                        frame.weight = cur_weight;
                        frame.grad_offset = cur_grad_offset;
                        frame.walk_cursor = cur_walk_cursor;
                        frame.child_idx = 1U;
                        frame.p_off = ce - cb;
                        frame.accum = 0.0;
                        push_frame(frame);
                        cur_term = &s->terms[0];
                        continue;
                    }
                }
                else if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!walk_weighted_rfp_leaf_step(
                            *leaf, cur_weight, ctx.out_grads.subspan(cur_grad_offset, leaf->param_count),
                            cur_need_value, ctx, completed_val
                        ))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const auto& p = std::get<ProductTerm>(*cur_term);
                    const std::size_t varying = varying_factors(p.terms);
                    const T scale = constant_scale(p.terms);
                    const bool has_const = (varying < p.terms.size());

                    if (varying == 0U)
                    {
                        walk_weighted_rfp_const_only(p, cur_weight, scale, cur_grad_offset, ctx, completed_val);
                        has_completed = true;
                    }
                    else if (varying == 1U)
                    {
                        std::size_t p_off = 0U;
                        std::size_t varying_off = 0U;
                        std::size_t varying_count = 0U;
                        const Term* varying_term = nullptr;
                        for (const auto& f : p.terms)
                        {
                            const auto [fb, fe] = param_range(f);
                            const std::size_t count = fe - fb;
                            if (!is_constant_term(f))
                            {
                                varying_off = p_off;
                                varying_count = count;
                                varying_term = &f;
                                break;
                            }
                            p_off += count;
                        }
                        WalkWeightedRfpFrame frame{};
                        frame.kind = WalkWeightedRfpFrame::Kind::ProductSingle;
                        frame.need_value = cur_need_value;
                        frame.has_const = has_const;
                        frame.term = cur_term;
                        frame.grad_offset = cur_grad_offset;
                        frame.varying_off = varying_off;
                        frame.varying_count = varying_count;
                        frame.scale = scale;
                        push_frame(frame);
                        cur_term = varying_term;
                        cur_grad_offset += varying_off;
                        cur_need_value = cur_need_value || has_const;
                        continue;
                    }
                    else
                    {
                        const bool use_kept = (ctx.kept_root == cur_term);
                        const std::size_t g_base = use_kept ? ctx.kept_offset : cur_walk_cursor;
                        const std::size_t next_cursor = use_kept ? cur_walk_cursor : (cur_walk_cursor + varying);
                        if (!walk_weighted_rfp_prepare_factors(p, g_base, next_cursor, varying, use_kept, ctx))
                        {
                            return false;
                        }
                        WalkWeightedRfpFrame frame{};
                        frame.kind = WalkWeightedRfpFrame::Kind::ProductMulti;
                        frame.need_value = cur_need_value;
                        frame.has_const = has_const;
                        frame.term = cur_term;
                        frame.weight = cur_weight;
                        frame.grad_offset = cur_grad_offset;
                        frame.g_base = g_base;
                        frame.next_cursor = next_cursor;
                        frame.varying = varying;
                        frame.scale = scale;
                        push_frame(frame);
                        has_completed = true;
                    }
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        out_val = completed_val;
                        return true;
                    }
                    WalkWeightedRfpFrame& top = top_frame();
                    if (top.kind == WalkWeightedRfpFrame::Kind::Sum)
                    {
                        top.accum += completed_val;
                        const auto& s = std::get<SumTerm>(*top.term);
                        if (top.child_idx < s.terms.size())
                        {
                            const Term& next_child = s.terms[top.child_idx++];
                            const auto [cb, ce] = param_range(next_child);
                            cur_term = &next_child;
                            cur_weight = top.weight;
                            cur_grad_offset = top.grad_offset + top.p_off;
                            cur_walk_cursor = top.walk_cursor;
                            cur_need_value = top.need_value;
                            top.p_off += (ce - cb);
                            has_completed = false;
                        }
                        else
                        {
                            completed_val = top.accum;
                            pop_frame();
                        }
                    }
                    else if (top.kind == WalkWeightedRfpFrame::Kind::ProductSingle)
                    {
                        const auto& p = std::get<ProductTerm>(*top.term);
                        double val = completed_val;
                        walk_weighted_rfp_scale_and_fill_consts(
                            p, top.scale, top.grad_offset, top.varying_off, top.varying_count, top.has_const, ctx, val
                        );
                        completed_val = val;
                        pop_frame();
                    }
                    else
                    {
                        const auto& p = std::get<ProductTerm>(*top.term);
                        while (top.child_idx < p.terms.size())
                        {
                            const Term& f = p.terms[top.child_idx++];
                            const auto [fb, fe] = param_range(f);
                            const std::size_t cur_p_off = top.p_off;
                            top.p_off += (fe - fb);
                            if (!is_constant_term(f))
                            {
                                cur_term = &f;
                                cur_weight = walk_weighted_rfp_build_weff(
                                    top.weight, top.scale, top.g_base, top.next_cursor, top.varying, top.cur_v, ctx
                                );
                                ++top.cur_v;
                                cur_grad_offset = top.grad_offset + cur_p_off;
                                cur_walk_cursor = top.next_cursor + 1U;
                                cur_need_value = false;
                                has_completed = false;
                                break;
                            }
                        }
                        if (has_completed)
                        {
                            completed_val = (top.need_value || top.has_const)
                                ? walk_weighted_rfp_finish_product(
                                      p, top.weight, top.scale, top.g_base, top.next_cursor, top.varying,
                                      top.grad_offset, top.has_const, ctx
                                  )
                                : 0.0;
                            pop_frame();
                        }
                    }
                }
            }
        }

        /// @brief Drives single-pass RFP weighted gradient contraction across the root kernel term.
        /// @param[in] term Root kernel term.
        /// @param[in] x Coordinate matrix.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[in] weight Symmetric RFP adjoint matrix (e.g. `W = alpha*alpha^T - A^-1`).
        /// @param[out] out_grads Output log-parameter gradient span.
        /// @param[in,out] rfp_scratch Non-aliasing RFP scratch view.
        /// @param[in,out] custom_dense_scratch Dense n x n scratch view used for custom leaves.
        /// @param[in,out] nested Nested buffer pool for leaf evaluations.
        /// @param[in,out] weighted_bufs Nested RFP pool for factor products and retained Grams.
        /// @param[in] kept_offset Starting slot of retained factor Grams.
        /// @param[in] kept_count Count of retained factor Grams.
        /// @param[in] has_kept True when top-level product factors were retained.
        /// @param[in] walk_cursor Initial free adjoint slot after kept buffers.
        /// @param[in,out] col_partials Column partial sum scratch of length >= n.
        /// @param[in] need_value True to compute and return `<weight, K>_F`.
        /// @param[in] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return Scalar `<weight, K>_F` on success, or GprError on failure.
        [[nodiscard]] std::expected<double, GprError> walk_weighted_rfp(
            const Term& term,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpRef<T> weight,
            std::span<double> out_grads,
            RfpMut<T> rfp_scratch,
            MatrixMut<T> custom_dense_scratch,
            NestedBuffers<T>& nested,
            NestedBuffers<T>& weighted_bufs,
            std::size_t kept_offset,
            std::size_t kept_count,
            bool has_kept,
            std::size_t walk_cursor,
            std::span<double> col_partials,
            bool need_value,
            std::span<const T> ard_s2_buf = {},
            std::span<const std::uint8_t> ard_s2_ready = {}
        ) const
        {
            std::optional<GprError> err;
            const WalkWeightedRfpCtx ctx{
                .x = x,
                .cache = cache,
                .ard_s2_buf = ard_s2_buf,
                .ard_s2_ready = ard_s2_ready,
                .out_grads = out_grads,
                .rfp_scratch = rfp_scratch,
                .custom_dense_scratch = custom_dense_scratch,
                .nested = nested,
                .weighted_bufs = weighted_bufs,
                .col_partials = col_partials,
                .kept_root = has_kept ? &term : nullptr,
                .kept_offset = kept_offset,
                .kept_count = kept_count,
                .err = err,
            };
            double val = 0.0;
            if (!walk_weighted_rfp_rec(term, weight, 0U, walk_cursor, need_value, ctx, val))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return val;
        }
    };

    // --- CompiledKernel<T> public methods ---

    /// @brief Constructs a compiled kernel from its private `Impl` state.
    /// @details Internal constructor invoked by `CompiledKernel::from_spec`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] impl Owning pointer to compiled AST state.
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief Move-constructs a `CompiledKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer without copying leaves or bindings.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled kernel moved from.
    template <KernelScalarConcept T> CompiledKernel<T>::CompiledKernel(CompiledKernel&& other) noexcept = default;

    /// @brief Move-assigns a `CompiledKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer without copying leaves or bindings.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled kernel moved from.
    /// @return Reference to `*this`.
    template <KernelScalarConcept T>
    CompiledKernel<T>& CompiledKernel<T>::operator=(CompiledKernel&& other) noexcept = default;

    /// @brief Destroys the `CompiledKernel<T>` and its private `Impl`.
    /// @details Defined out-of-line where `CompiledKernel<T>::Impl` is a complete type.
    /// @tparam T Storage floating-point scalar type.
    template <KernelScalarConcept T> CompiledKernel<T>::~CompiledKernel() = default;

    /// @brief Copy-constructs a `CompiledKernel<T>` with independent mutable leaf state.
    /// @details Deep-copies the compiled `Impl` AST, leaves, bindings, and cached lengthscales.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Compiled kernel instance to clone.
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(const CompiledKernel& other) : impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief Copy-assigns a `CompiledKernel<T>` with independent mutable leaf state.
    /// @details Deep-copies `other`'s `Impl` state while guarding against self-assignment.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Compiled kernel instance to clone.
    /// @return Reference to `*this`.
    template <KernelScalarConcept T> CompiledKernel<T>& CompiledKernel<T>::operator=(const CompiledKernel& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief Compiles a `KernelSpec` expression tree into a flattened `CompiledKernel<T>`.
    /// @details Flattens associative sums and products, derives `CoordMode`, `reads_distances`, `needs_ard_sq_diff`,
    /// `nested_depth` (adding one level when `CustomKernel` requires a temporary squared-distance matrix), and
    /// populates cached ARD lengthscale vectors.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] spec Declaration-layer kernel expression tree.
    /// @return Compiled execution-layer kernel instance.
    template <KernelScalarConcept T> CompiledKernel<T> CompiledKernel<T>::from_spec(const KernelSpec& spec)
    {
        auto impl = std::make_unique<Impl>();
        std::size_t next_param_idx = 0;
        impl->root = Impl::compile_node(spec, impl->leaves, impl->bindings, next_param_idx);
        // Infer tree-wide coordinate mode and cache compatibility flags across all compiled leaves.
        CoordMode mode = CoordMode::Either;
        bool has_custom_leaf = false;
        bool reads_dist = false;
        bool needs_ard = false;
        for (const auto& leaf : impl->leaves)
        {
            mode = combine_coord_mode(mode, detail::leaf_coord_mode(leaf));
            if (std::holds_alternative<CustomKernel>(leaf))
            {
                has_custom_leaf = true;
            }
            if (leaf_reads_distances(leaf))
            {
                reads_dist = true;
            }
            if (leaf_needs_ard(leaf))
            {
                needs_ard = true;
            }
        }
        impl->coord_mode = mode;
        impl->reads_dist = reads_dist;
        impl->needs_ard = needs_ard;
        // Reserve one extra nested buffer level when any leaf is CustomKernel so point paths can materialize dist.
        impl->nested_depth = Impl::compute_nested_depth(impl->root) + (has_custom_leaf ? 1U : 0U);
        impl->refresh_cached_ls();
        impl->leaf_dims.assign(impl->leaves.size(), 0U);
        impl->leaf_ard_slots.assign(impl->leaves.size(), Impl::k_no_ard_slot);
        std::size_t next_ard_slot = 0U;
        for (std::size_t i = 0U; i < impl->leaves.size(); ++i)
        {
            if (leaf_needs_ard(impl->leaves[i]))
            {
                impl->leaf_dims[i] = impl->cached_ls[i].size();
                impl->leaf_ard_slots[i] = next_ard_slot++;
            }
        }
        impl->ard_leaf_count = next_ard_slot;
        return CompiledKernel<T>(std::move(impl));
    }

    /// @brief Returns the exponential evaluation backend used by built-in leaves.
    /// @details Defaults to `KernelExp::Accurate`.
    /// @tparam T Storage floating-point scalar type.
    /// @return Active `KernelExp` mode.
    template <KernelScalarConcept T> KernelExp CompiledKernel<T>::kernel_exp() const noexcept
    {
        return impl_->exp_mode;
    }

    /// @brief Sets the exponential evaluation backend used by built-in leaves.
    /// @details Selects between exact `std::exp` (`Accurate`) and polynomial approximation (`FastApprox`).
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] mode Exponential evaluation backend to use.
    template <KernelScalarConcept T> void CompiledKernel<T>::set_kernel_exp(KernelExp mode) noexcept
    {
        impl_->exp_mode = mode;
    }

    /// @brief Returns the total number of log-space hyperparameters in the compiled kernel.
    /// @details Equals `parameter_bindings().size()`.
    /// @tparam T Storage floating-point scalar type.
    /// @return Total hyperparameter count.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_params() const noexcept
    {
        return impl_->bindings.size();
    }

    /// @brief Returns the number of compiled kernel leaves in depth-first left-to-right order.
    /// @details Counts every leaf occurrence in the flattened AST.
    /// @tparam T Storage floating-point scalar type.
    /// @return Number of leaf nodes.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_leaves() const noexcept
    {
        return impl_->leaves.size();
    }

    /// @brief Returns the input coordinate mode required by the compiled kernel tree.
    /// @details Reflects the combined requirements across all leaf kernels (`Dist`, `Points`, `Either`, or `Mixed`).
    /// @tparam T Storage floating-point scalar type.
    /// @return Combined `CoordMode`.
    template <KernelScalarConcept T> CoordMode CompiledKernel<T>::coord_mode() const noexcept
    {
        return impl_->coord_mode;
    }

    /// @brief Returns the minimum number of `NestedBuffers<T>` levels required for tree evaluation.
    /// @details Callers allocating workspace ahead of time use this depth to guarantee zero hot-path allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @return Required nested buffer count.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::nested_depth() const noexcept
    {
        return impl_->nested_depth;
    }

    /// @brief Returns true if any leaf in the tree can consume a scalar squared-distance cache.
    /// @details Used by `DistanceCache` construction to skip allocating unused scalar distance buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @return True when scalar squared distances are read by at least one leaf.
    template <KernelScalarConcept T> bool CompiledKernel<T>::reads_distances() const noexcept
    {
        return impl_->reads_dist;
    }

    /// @brief Returns true if any leaf in the tree can consume packed ARD squared-difference caches.
    /// @details Used by `DistanceCache` construction to skip allocating unused ARD packed buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @return True when packed ARD squared differences are read by at least one leaf.
    template <KernelScalarConcept T> bool CompiledKernel<T>::needs_ard_sq_diff() const noexcept
    {
        return impl_->needs_ard;
    }

    /// @brief Returns the number of ARD kernel leaves in the compiled tree.
    /// @tparam T Storage floating-point scalar type.
    /// @return Count of ARD leaves.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::ard_leaf_count() const noexcept
    {
        return impl_->ard_leaf_count;
    }

    /// @brief Returns per-leaf ARD dimension counts in depth-first leaf order (`0` for non-ARD leaves).
    /// @tparam T Storage floating-point scalar type.
    /// @return Immutable span of length `num_leaves()`.
    template <KernelScalarConcept T> std::span<const std::size_t> CompiledKernel<T>::ard_dims_per_leaf() const noexcept
    {
        return impl_->leaf_dims;
    }

    /// @brief Allocates a `NestedBuffers<T>` workspace sized for this compiled kernel and matrix shape `(rows, cols)`.
    /// @details Pre-allocates `nested_depth()` contiguous matrices.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] rows Matrix row capacity.
    /// @param[in] cols Matrix column capacity.
    /// @return Pre-sized `NestedBuffers<T>` instance.
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_nested_buffers(std::size_t rows, std::size_t cols) const
    {
        return NestedBuffers<T>(impl_->nested_depth, rows, cols);
    }

    /// @brief Reports whether any flattened kernel leaf is a user-defined `CustomKernel`.
    /// @tparam T Storage floating-point scalar type.
    /// @return True iff at least one leaf holds a `CustomKernel`.
    template <KernelScalarConcept T> bool CompiledKernel<T>::has_custom_leaf() const noexcept
    {
        return std::ranges::any_of(impl_->leaves, [](const KernelLeaf& kl) {
            return std::holds_alternative<CustomKernel>(kl);
        });
    }

    /// @brief Allocates packed RFP nested buffers (plus dense scratch only when a `CustomKernel` leaf is present).
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] order Matrix order `n`.
    /// @return Pre-sized `NestedBuffers<T>` configured for RFP evaluation.
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_rfp_nested_buffers(std::size_t order) const
    {
        NestedBuffers<T> nested;
        nested.resize_rfp(impl_->nested_depth, order);
        if (has_custom_leaf())
        {
            nested.resize(2U, order, order);
        }
        return nested;
    }

    /// @brief Writes all flattened log-space hyperparameters into `out`.
    /// @details Collects parameter slices across `leaves` in depth-first left-to-right order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] out Destination span of length `num_params()`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_get_params(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Atomically updates all leaf hyperparameters from log-space `params`.
    /// @details Validates and updates a staged copy of `leaves` first, committing `impl_->leaves` and refreshing
    /// `cached_ls` only if every leaf accepts its parameter slice.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] params Log-space hyperparameter span of length `num_params()`.
    /// @return Empty expected on success, or length/bounds error leaving state unchanged.
    /// @retval GprErrorCode::LengthMismatch If `params.size() != num_params()`.
    /// @retval GprErrorCode::InvalidHyperparameter If any value violates its open parameter interval.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::set_params(std::span<const double> params)
    {
        if (auto res = detail::set_leaves_params_atomic(impl_->leaves, params, impl_->bindings.size());
            !res.has_value())
        {
            return res;
        }
        impl_->refresh_cached_ls();
        return {};
    }

    /// @brief Writes open hyperparameter intervals for all bound parameters into `out`.
    /// @details Iterates over `leaves` in depth-first left-to-right order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] out Destination span of length `num_params()`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_bounds_into(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Returns the flat list of parameter-to-leaf bindings for this compiled kernel.
    /// @details Entries are ordered consecutively by global index `[0, num_params())`.
    /// @tparam T Storage floating-point scalar type.
    /// @return Const reference to the parameter binding vector.
    template <KernelScalarConcept T>
    const std::vector<ParameterBinding>& CompiledKernel<T>::parameter_bindings() const noexcept
    {
        return impl_->bindings;
    }

    /// @brief Evaluates the square Gram matrix from squared Euclidean distances using caller-supplied buffers.
    /// @details Checks non-aliasing scratch, validates distance compatibility and finiteness, and evaluates `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] out Destination square Gram matrix view.
    /// @param[in] uplo Active matrix triangle (`Lower`, `Upper`, or `Full`).
    /// @param[in,out] scratch Non-aliasing scratch matrix matching `out` shape.
    /// @param[in,out] nested Pre-allocated nested buffer pool for composite subtrees.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(
        MatrixRef<T> dist, MatrixMut<T> out, Triangle uplo, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_dist_call(dist, out.as_ref(), uplo, true); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_dist(impl_->root, dist, out, uplo, scratch, nested, 0);
    }

    /// @brief Evaluates the square Gram matrix from squared Euclidean distances using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] out Destination square Gram matrix view.
    /// @param[in] uplo Active matrix triangle (`Lower`, `Upper`, or `Full`).
    /// @param[in,out] scratch Non-aliasing scratch matrix matching `out` shape.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(
        MatrixRef<T> dist, MatrixMut<T> out, Triangle uplo, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply(dist, out, uplo, scratch, nested);
    }

    /// @brief Evaluates the square training Gram matrix from point coordinates using caller-supplied buffers.
    /// @details Checks scratch non-aliasing, validates coordinates and ARD dimensions, and evaluates `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle (`Lower`, `Upper`, or `Full`).
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, MatrixMut<T> out, Triangle uplo, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_points(impl_->root, x, out, uplo, scratch, nested, 0);
    }

    /// @brief Evaluates the square training Gram matrix from point coordinates using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle (`Lower`, `Upper`, or `Full`).
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n, n)`.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, MatrixMut<T> out, Triangle uplo, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_points(x, out, uplo, scratch, nested);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from squared distances using caller buffers.
    /// @details Checks scratch non-aliasing, validates distance compatibility and finiteness, and evaluates `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input rectangular squared-distance matrix of shape `(n1, n2)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_dist_call(dist, out.as_ref(), Triangle::Full, false); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_dist(impl_->root, dist, out, scratch, nested, 0);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from squared distances using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input rectangular squared-distance matrix.
    /// @param[out] out Destination cross-covariance matrix view.
    /// @param[in,out] scratch Non-aliasing scratch matrix matching `out` shape.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross(dist, out, scratch, nested);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from point matrices `x1` and `x2`.
    /// @details Uses caller-supplied `scratch` and `nested` buffers with zero heap allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_cross_points_call(x1, x2, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_points(impl_->root, x1, x2, out, scratch, nested, 0);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from point matrices using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross_points(x1, x2, out, scratch, nested);
    }

    /// @brief Fills the diagonal $k(x_i, x_i)$ for query points `x` using caller-provided scratch.
    /// @details Validates empty inputs, output span length, ARD feature count, scratch length `(nested_depth + 1) * n`,
    /// and coordinate finiteness before running `eval_fill_diag` with zero heap allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Output diagonal span of length `n`.
    /// @param[in,out] scratch Scratch vector span of length at least `(nested_depth() + 1) * n`.
    /// @return Empty expected on success, or validation/length/evaluation error.
    /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
    /// @retval GprErrorCode::LengthMismatch If `out` or `scratch` is improperly sized.
    /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimension.
    /// @retval GprErrorCode::NonFiniteInput If any entry of `x` is non-finite.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(
        MatrixRef<T> x, std::span<T> out, std::span<T> scratch
    ) const
    {
        // Enforce deterministic input checks: empty -> out length -> ARD dim -> scratch size -> finiteness.
        if (x.rows() == 0 || x.cols() == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto cnt = require_count(out.size(), x.rows(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        if (auto ard = impl_->validate_ard_dims(x.cols()); !ard.has_value())
        {
            return ard;
        }
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        if (scratch.size() < min_scratch)
        {
            return std::unexpected(GprError::length_mismatch("diagonal evaluation scratch buffer is too small"));
        }
        if (auto fin = require_matrix_finite_simd(x); !fin.has_value())
        {
            return fin;
        }
        return impl_->eval_fill_diag(impl_->root, x, out, scratch, 0);
    }

    /// @brief Fills the diagonal $k(x_i, x_i)$ for query points `x` using a temporary scratch buffer.
    /// @details Allocates `(nested_depth() + 1) * out.size()` elements and forwards to the zero-alloc `fill_diag`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Output diagonal span of length `n`.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(MatrixRef<T> x, std::span<T> out) const
    {
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        std::vector<T> scratch_vec(min_scratch);
        return fill_diag(x, out, scratch_vec);
    }

    /// @brief Evaluates the first log-hyperparameter derivative $\partial K / \partial \theta_{\text{param\_idx}}$
    /// from squared Euclidean distances.
    /// @details Validates scratch non-aliasing, distance compatibility/finiteness, and parameter bounds before
    /// traversing `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] d_k Output derivative matrix view.
    /// @param[in] param_idx Global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer matching `d_k` shape.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer matching `d_k` shape.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/index/workspace error.
    /// @retval GprErrorCode::InvalidConfig If `scratch_a` and `scratch_b` alias each other or `d_k`.
    /// @retval GprErrorCode::IndexOutOfRange If `param_idx >= num_params()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad(
        MatrixRef<T> dist,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (scratch_a.data() == scratch_b.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_dist_call(dist, d_k.as_ref(), uplo, true); !v.has_value())
        {
            return v;
        }
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_grad_dist(impl_->root, dist, d_k, param_idx, uplo, scratch_a, scratch_b, nested, 0);
    }

    /// @brief Evaluates $\partial K / \partial \theta_{\text{param\_idx}}$ from squared distances using temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d_k.rows(), d_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] d_k Output derivative matrix view.
    /// @param[in] param_idx Global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer matching `d_k` shape.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer matching `d_k` shape.
    /// @return Empty expected on success, or validation/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad(
        MatrixRef<T> dist,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b
    ) const
    {
        auto nested = make_nested_buffers(d_k.rows(), d_k.cols());
        return grad(dist, d_k, param_idx, uplo, scratch_a, scratch_b, nested);
    }

    /// @brief Evaluates $\partial K / \partial \theta_{\text{param\_idx}}$ directly from point coordinates.
    /// @details Validates non-aliasing scratch buffers, point inputs, ARD dimensions, and parameter index bounds.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] d_k Output derivative matrix of shape `(n, n)`.
    /// @param[in] param_idx Global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/index/workspace error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad_points(
        MatrixRef<T> x,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (scratch_a.data() == scratch_b.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_points_call(x, d_k.as_ref()); !v.has_value())
        {
            return v;
        }
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_grad_points(impl_->root, x, d_k, param_idx, uplo, scratch_a, scratch_b, nested, 0);
    }

    /// @brief Evaluates $\partial K / \partial \theta_{\text{param\_idx}}$ from point coordinates using temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d_k.rows(), d_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] d_k Output derivative matrix of shape `(n, n)`.
    /// @param[in] param_idx Global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer of shape `(n, n)`.
    /// @return Empty expected on success, or validation/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad_points(
        MatrixRef<T> x,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b
    ) const
    {
        auto nested = make_nested_buffers(d_k.rows(), d_k.cols());
        return grad_points(x, d_k, param_idx, uplo, scratch_a, scratch_b, nested);
    }

    /// @brief Evaluates the second log-hyperparameter derivative $\partial^2 K / (\partial \theta_i \partial \theta_j)$
    /// from squared Euclidean distances.
    /// @details Requires three mutually distinct non-aliasing scratch buffers matching `d2_k` shape.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] d2_k Output second-derivative matrix view.
    /// @param[in] i First global hyperparameter index in `[0, num_params())`.
    /// @param[in] j Second global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/index/workspace error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess(
        MatrixRef<T> dist,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d2_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d2_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (auto sc_c = require_scratch(d2_k.as_ref(), scratch_c, "scratch_c"); !sc_c.has_value())
        {
            return sc_c;
        }
        if (scratch_a.data() == scratch_b.data() || scratch_a.data() == scratch_c.data()
            || scratch_b.data() == scratch_c.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_dist_call(dist, d2_k.as_ref(), uplo, true); !v.has_value())
        {
            return v;
        }
        if (i >= impl_->bindings.size() || j >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_hess_dist(impl_->root, dist, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested, 0);
    }

    /// @brief Evaluates $\partial^2 K / (\partial \theta_i \partial \theta_j)$ from squared distances using temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d2_k.rows(), d2_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input square squared-distance matrix.
    /// @param[out] d2_k Output second-derivative matrix view.
    /// @param[in] i First global hyperparameter index.
    /// @param[in] j Second global hyperparameter index.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @return Empty expected on success, or validation/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess(
        MatrixRef<T> dist,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c
    ) const
    {
        auto nested = make_nested_buffers(d2_k.rows(), d2_k.cols());
        return hess(dist, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested);
    }

    /// @brief Evaluates $\partial^2 K / (\partial \theta_i \partial \theta_j)$ directly from point coordinates.
    /// @details Requires three mutually distinct non-aliasing scratch buffers and valid parameter indices `(i, j)`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] d2_k Output second-derivative matrix of shape `(n, n)`.
    /// @param[in] i First global hyperparameter index in `[0, num_params())`.
    /// @param[in] j Second global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/index/workspace error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess_points(
        MatrixRef<T> x,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d2_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d2_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (auto sc_c = require_scratch(d2_k.as_ref(), scratch_c, "scratch_c"); !sc_c.has_value())
        {
            return sc_c;
        }
        if (scratch_a.data() == scratch_b.data() || scratch_a.data() == scratch_c.data()
            || scratch_b.data() == scratch_c.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_points_call(x, d2_k.as_ref()); !v.has_value())
        {
            return v;
        }
        if (i >= impl_->bindings.size() || j >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_hess_points(impl_->root, x, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested, 0);
    }

    /// @brief Evaluates $\partial^2 K / (\partial \theta_i \partial \theta_j)$ from point coordinates using temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d2_k.rows(), d2_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] d2_k Output second-derivative matrix of shape `(n, n)`.
    /// @param[in] i First global hyperparameter index.
    /// @param[in] j Second global hyperparameter index.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @return Empty expected on success, or validation/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess_points(
        MatrixRef<T> x,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c
    ) const
    {
        auto nested = make_nested_buffers(d2_k.rows(), d2_k.cols());
        return hess_points(x, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested);
    }

    /// @brief Evaluates the square training Gram matrix using precomputed `DistanceCache<T>` when populated.
    /// @details Validates scratch, points, ARD dimensions, and cache shapes before walking `root` with `&cache`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed scalar distance and packed ARD cache.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch Non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/cache/workspace error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> out,
        Triangle uplo,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_term_points(impl_->root, x, out, uplo, scratch, nested, 0, &cache);
    }

    /// @brief Evaluates the training Gram matrix using `DistanceCache<T>` and temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch Non-aliasing scratch buffer of shape `(n, n)`.
    /// @return Empty expected on success, or validation/cache error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, MatrixMut<T> out, Triangle uplo, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cached(x, cache, out, uplo, scratch, nested);
    }

    /// @brief Evaluates $\partial K / \partial \theta_{\text{param\_idx}}$ using precomputed `DistanceCache<T>`.
    /// @details Validates scratch non-aliasing, point shapes, cache shapes, and parameter bounds before walking `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] d_k Output derivative matrix of shape `(n, n)`.
    /// @param[in] param_idx Global hyperparameter index in `[0, num_params())`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/cache/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad_cached(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (scratch_a.data() == scratch_b.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_points_call(x, d_k.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_grad_points(impl_->root, x, d_k, param_idx, uplo, scratch_a, scratch_b, nested, 0, &cache);
    }

    /// @brief Evaluates $\partial K / \partial \theta_{\text{param\_idx}}$ using `DistanceCache<T>` and temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d_k.rows(), d_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] d_k Output derivative matrix of shape `(n, n)`.
    /// @param[in] param_idx Global hyperparameter index.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @return Empty expected on success, or validation/cache/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::grad_cached(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> d_k,
        std::size_t param_idx,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b
    ) const
    {
        auto nested = make_nested_buffers(d_k.rows(), d_k.cols());
        return grad_cached(x, cache, d_k, param_idx, uplo, scratch_a, scratch_b, nested);
    }

    /// @brief Evaluates $\partial^2 K / (\partial \theta_i \partial \theta_j)$ using precomputed `DistanceCache<T>`.
    /// @details Validates three non-aliasing scratch buffers, point inputs, cache compatibility, and parameter indices.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] d2_k Output second-derivative matrix of shape `(n, n)`.
    /// @param[in] i First global hyperparameter index.
    /// @param[in] j Second global hyperparameter index.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/cache/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess_cached(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc_a = require_scratch(d2_k.as_ref(), scratch_a, "scratch_a"); !sc_a.has_value())
        {
            return sc_a;
        }
        if (auto sc_b = require_scratch(d2_k.as_ref(), scratch_b, "scratch_b"); !sc_b.has_value())
        {
            return sc_b;
        }
        if (auto sc_c = require_scratch(d2_k.as_ref(), scratch_c, "scratch_c"); !sc_c.has_value())
        {
            return sc_c;
        }
        if (scratch_a.data() == scratch_b.data() || scratch_a.data() == scratch_c.data()
            || scratch_b.data() == scratch_c.data())
        {
            return std::unexpected(GprError::invalid_config("scratch buffers must not alias"));
        }
        if (auto v = impl_->validate_points_call(x, d2_k.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        if (i >= impl_->bindings.size() || j >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->eval_hess_points(
            impl_->root, x, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested, 0, &cache
        );
    }

    /// @brief Evaluates $\partial^2 K / (\partial \theta_i \partial \theta_j)$ using `DistanceCache<T>` and temporary
    /// nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(d2_k.rows(), d2_k.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] d2_k Output second-derivative matrix of shape `(n, n)`.
    /// @param[in] i First global hyperparameter index.
    /// @param[in] j Second global hyperparameter index.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch_a First non-aliasing scratch buffer.
    /// @param[in,out] scratch_b Second non-aliasing scratch buffer.
    /// @param[in,out] scratch_c Third non-aliasing scratch buffer.
    /// @return Empty expected on success, or validation/cache/index error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::hess_cached(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> d2_k,
        std::size_t i,
        std::size_t j,
        Triangle uplo,
        MatrixMut<T> scratch_a,
        MatrixMut<T> scratch_b,
        MatrixMut<T> scratch_c
    ) const
    {
        auto nested = make_nested_buffers(d2_k.rows(), d2_k.cols());
        return hess_cached(x, cache, d2_k, i, j, uplo, scratch_a, scratch_b, scratch_c, nested);
    }

    /// @brief Returns the compiled leaf index owning flattened global parameter `param_idx`.
    /// @details Used by incremental leaf-cache evaluators to map changed parameter indices to dirty leaves.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] param_idx Global hyperparameter index.
    /// @return Zero-based leaf index in `[0, num_leaves())`, or `GprErrorCode::IndexOutOfRange`.
    /// @retval GprErrorCode::IndexOutOfRange If `param_idx >= num_params()`.
    template <KernelScalarConcept T>
    std::expected<std::size_t, GprError> CompiledKernel<T>::leaf_index_for_param(std::size_t param_idx) const
    {
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->bindings[param_idx].leaf_id;
    }

    /// @brief Evaluates a single compiled leaf Gram matrix directly from point coordinates `x`.
    /// @details Supports selective per-leaf recomputation for incremental optimizers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Destination square leaf Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or index/validation/evaluation error.
    /// @retval GprErrorCode::IndexOutOfRange If `leaf_idx >= num_leaves()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_points(
        std::size_t leaf_idx, MatrixRef<T> x, MatrixMut<T> out, Triangle uplo, NestedBuffers<T>& nested
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_leaf_at(leaf_idx, x, out, uplo, nested, 0);
    }

    /// @brief Evaluates a single compiled leaf Gram matrix using precomputed `DistanceCache<T>`.
    /// @details Validates leaf bounds, point shape, and cache shape before evaluating `leaves[leaf_idx]`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Destination square leaf Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or index/validation/cache error.
    /// @retval GprErrorCode::IndexOutOfRange If `leaf_idx >= num_leaves()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_cached(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> out,
        Triangle uplo,
        NestedBuffers<T>& nested
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_leaf_at(leaf_idx, x, out, uplo, nested, 0, &cache);
    }

    /// @brief Evaluates a single compiled leaf using `DistanceCache<T>` and incremental ARD $s^2$ state.
    /// @details Validates leaf bounds, point shape, and cache shape before delegating to
    /// `eval_leaf_ard_incremental`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Destination square leaf Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @param[in,out] ard_s2_cache Caller-owned packed $s^2$ buffer for this leaf.
    /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer for this leaf.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
    /// @param[in] commit_s2 True to update `ard_s2_cache`/`prev_ls`; false for non-destructive trial evaluation.
    /// @return Empty expected on success, or index/validation/cache error.
    /// @retval GprErrorCode::IndexOutOfRange If `leaf_idx >= num_leaves()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_cached_incremental(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> out,
        Triangle uplo,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    ) const
    {
        return apply_leaf_incremental(
            leaf_idx, x, &cache, out, uplo, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Evaluates a single compiled leaf incrementally using an optional `DistanceCache<T>`.
    /// @details Validates leaf bounds, point shape, and cache shape before delegating to `eval_leaf_ard_incremental`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Optional precomputed distance and ARD cache pointer, or `nullptr` for uncached evaluation.
    /// @param[out] out Destination square leaf Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @param[in,out] ard_s2_cache Caller-owned packed $s^2$ buffer for this leaf.
    /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer for this leaf.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
    /// @param[in] commit_s2 True to update `ard_s2_cache`/`prev_ls`; false for non-destructive trial evaluation.
    /// @return Empty expected on success, or index/validation/cache error.
    /// @retval GprErrorCode::IndexOutOfRange If `leaf_idx >= num_leaves()`.
    /// @brief Evaluates a single leaf into RFP storage, using incremental ARD delta updates when valid.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Leaf index.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
    /// @param[in,out] prev_ls Baseline lengthscales matching `ard_s2_cache`.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental delta updates applied.
    /// @param[in] commit_s2 True to commit updates into `ard_s2_cache` and `prev_ls`.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_incremental(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        MatrixMut<T> out,
        Triangle uplo,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_points_shape(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        return impl_->eval_leaf_ard_incremental(
            leaf_idx, x, cache, out, uplo, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Commits accepted lengthscales of `leaf_idx` to its `ard_s2_cache` baseline.
    /// @details No-op for non-ARD leaves. Validates leaf index, point matrix, and optional cache shape.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Optional precomputed distance and ARD cache pointer, or `nullptr`.
    /// @param[in,out] ard_s2_cache Caller-owned packed $s^2$ buffer for this leaf.
    /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer for this leaf.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
    /// @return Empty expected on success, or index/validation/cache error.
    /// @retval GprErrorCode::IndexOutOfRange If `leaf_idx >= num_leaves()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::commit_leaf_ard_s2(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        return impl_->commit_leaf_ard_s2_impl(leaf_idx, x, cache, ard_s2_cache, prev_ls, s2_valid, inc_steps);
    }

    /// @brief Combines precomputed per-leaf Gram matrices into the full composite Gram matrix.
    /// @details Validates output squareness, non-aliasing scratch, `leaf_grams.size() == num_leaves()`, and every
    /// leaf Gram's `(n, n)` shape before walking `root` via `eval_combine_term`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_grams Span of precomputed square Gram matrix views ordered by leaf index.
    /// @param[out] out Destination composite Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to combine.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or empty/shape/workspace error.
    /// @retval GprErrorCode::EmptyInput If `out` is empty or null.
    /// @retval GprErrorCode::LengthMismatch If `out` is non-square, leaf count mismatches, or any leaf Gram shape
    /// differs from `out`.
    /// @brief Reconstructs the composite RFP Gram matrix by combining precomputed per-leaf RFP views.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_grams Span of immutable per-leaf RFP Gram views matching kernel leaves.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Nested RFP buffer pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::combine_from_leaf_grams(
        std::span<const MatrixRef<T>> leaf_grams,
        MatrixMut<T> out,
        Triangle uplo,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out.rows() != out.cols())
        {
            return std::unexpected(GprError::length_mismatch("output matrix must be square"));
        }
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (leaf_grams.size() != impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf Gram count does not match compiled kernel leaves"));
        }
        for (const auto& gram : leaf_grams)
        {
            if (gram.rows() != out.rows() || gram.cols() != out.cols() || gram.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf Gram matrix shape mismatch"));
            }
        }
        return impl_->eval_combine_term(impl_->root, leaf_grams, out, uplo, nested, 0);
    }

    /// @brief Returns the `keep_plan` count of top-level multi-factor products whose factor Grams should be retained.
    /// @details Maximizes retained products without exceeding the unkept reverse-walk `n x n` buffer budget.
    /// @tparam T Storage floating-point scalar type.
    /// @return Optimal count of top-level products to keep during `apply_keeping` / `apply_cached_keeping`.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::kept_products() const noexcept
    {
        return impl_->compute_kept_products();
    }

    /// @brief Returns the number of `n x n` buffers required to retain factor Grams for `products` top-level products.
    /// @details Callers pass this depth to `kept_bufs` in `apply_keeping` and `apply_cached_keeping`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] products Number of top-level multi-factor products to retain.
    /// @return Number of `n x n` buffers needed for retained factor Grams.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::kept_buffers(std::size_t products) const noexcept
    {
        return impl_->kept_grams_count(products);
    }

    /// @brief Returns total `n x n` buffers required in `weighted_bufs` when calling `weighted_grads`.
    /// @details Equals `kept_grams_count(products) + walk_buffers_count(products)`, partitioning `weighted_bufs` into a
    /// retained-Gram prefix followed by reverse-walk working buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] products Number of top-level multi-factor products retained during forward evaluation.
    /// @return Total `NestedBuffers<T>` depth required for `weighted_grads`.
    template <KernelScalarConcept T>
    std::size_t CompiledKernel<T>::weighted_buffers(std::size_t products) const noexcept
    {
        return impl_->kept_grams_count(products) + impl_->walk_buffers_count(products);
    }

    /// @brief Evaluates the training Gram matrix from point coordinates while saving `keep_plan` factor Grams.
    /// @details Saves varying factor Grams of the first `products` top-level multi-factor products into `kept_bufs` so
    /// a subsequent `weighted_grads` call avoids re-evaluating those factors.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch Non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @param[in,out] kept_bufs Retention buffer pool of depth at least `kept_buffers(products)`.
    /// @param[in] products Number of top-level multi-factor products to retain.
    /// @param[out] ard_s2_buf Optional packed forward ARD $s^2$ storage.
    /// @param[in,out] ard_s2_ready Optional per-ARD-leaf readiness bytes.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_keeping(
        MatrixRef<T> x,
        MatrixMut<T> out,
        Triangle uplo,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& kept_bufs,
        std::size_t products,
        std::span<T> ard_s2_buf,
        std::span<std::uint8_t> ard_s2_ready
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_keeping_impl(
            x, nullptr, out, uplo, scratch, nested, kept_bufs, products, ard_s2_buf, ard_s2_ready
        );
    }

    /// @brief Evaluates the training Gram matrix using `DistanceCache<T>` while saving `keep_plan` factor Grams.
    /// @details Combines distance/ARD cache acceleration with factor Gram retention in `kept_bufs`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Destination square Gram matrix of shape `(n, n)`.
    /// @param[in] uplo Active matrix triangle to populate.
    /// @param[in,out] scratch Non-aliasing scratch buffer of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @param[in,out] kept_bufs Retention buffer pool of depth at least `kept_buffers(products)`.
    /// @param[in] products Number of top-level multi-factor products to retain.
    /// @param[out] ard_s2_buf Optional packed forward ARD $s^2$ storage.
    /// @param[in,out] ard_s2_ready Optional per-ARD-leaf readiness bytes.
    /// @return Empty expected on success, or validation/cache/workspace error.
    /// @brief Evaluates the cached RFP Gram matrix while retaining top-level product factor Grams and ARD $s^2$.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] kept_bufs Nested RFP buffer pool storing retained factor Grams.
    /// @param[in] products Number of top-level product terms to retain.
    /// @param[out] ard_s2_buf Optional pre-allocated RFP-ordered ARD $s^2$ storage.
    /// @param[in,out] ard_s2_ready Readiness flags populated for captured ARD slots.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached_keeping(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        MatrixMut<T> out,
        Triangle uplo,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& kept_bufs,
        std::size_t products,
        std::span<T> ard_s2_buf,
        std::span<std::uint8_t> ard_s2_ready
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_keeping_impl(
            x, &cache, out, uplo, scratch, nested, kept_bufs, products, ard_s2_buf, ard_s2_ready
        );
    }

    /// @brief Computes $\langle W, \partial K / \partial \theta_p \rangle_F$ for all parameters in a single tree pass.
    /// @details Walks top-level `root_terms()`, matching each multi-factor `ProductTerm` with its retained factor Grams
    /// in the prefix `[0, kept_total)` of `weighted_bufs` and delegating adjoint contraction to `walk_weighted` using
    /// working slots starting at `kept_total`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[in] cache Optional precomputed distance and ARD cache (`nullptr` for uncached evaluation).
    /// @param[in] weight_lower Lower triangle of the symmetric adjoint matrix $W$ of shape `(n, n)`.
    /// @param[out] out_grads Output span of length `num_params()` receiving $\langle W, \partial K / \partial \theta_p
    /// \rangle_F$.
    /// @param[in,out] kernel_scratch Non-aliasing square scratch buffer of shape `(n, n)`.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @param[in,out] weighted_bufs Pre-allocated pool containing kept factor Grams in `[0, kept_buffers(products))`
    /// followed by walk scratch up to `weighted_buffers(products)`.
    /// @param[in] products Number of top-level multi-factor products previously retained in `weighted_bufs`.
    /// @param[in,out] col_partials Per-column partial sum buffer of length at least `n` for deterministic reduction.
    /// @param[in] ard_s2_buf Optional forward-captured ARD $s^2$ storage passed from `apply_keeping`.
    /// @param[in] ard_s2_ready Optional readiness bytes identifying valid slices inside `ard_s2_buf`.
    /// @return Empty expected on success, or length/shape/cache/workspace error.
    /// @retval GprErrorCode::LengthMismatch If `out_grads.size() != num_params()` or cache/input dimensions mismatch.
    /// @retval GprErrorCode::WorkspaceTooSmall If `col_partials` or `weighted_bufs` is smaller than required.
    /// @brief Contracts `<weight, dK/dtheta_p>_F` across all log-parameters directly over RFP buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[in] weight Normal lower RFP symmetric adjoint weight matrix.
    /// @param[out] out_grads Output log-parameter gradient span of length `num_params()`.
    /// @param[in,out] rfp_scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] custom_dense_scratch Optional n x n dense scratch for `CustomKernel` leaves.
    /// @param[in,out] nested Nested buffer pool for forward term/leaf evaluations.
    /// @param[in,out] weighted_bufs Nested RFP adjoint pool retaining factor Grams.
    /// @param[in] products Number of top-level product terms whose factors were kept.
    /// @param[in,out] col_partials Per-column partial sum scratch of length >= n.
    /// @param[in] ard_s2_buf Optional captured RFP-ordered ARD $s^2$ storage.
    /// @param[in] ard_s2_ready Optional captured ARD $s^2$ readiness bytes.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::weighted_grads(
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        MatrixRef<T> weight_lower,
        std::span<double> out_grads,
        MatrixMut<T> kernel_scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& weighted_bufs,
        std::size_t products,
        std::span<double> col_partials,
        std::span<const T> ard_s2_buf,
        std::span<const std::uint8_t> ard_s2_ready
    ) const
    {
        // Enforce deterministic input, cache, scratch, col_partials, and weighted_bufs capacity checks.
        if (out_grads.size() != impl_->bindings.size())
        {
            return std::unexpected(GprError::length_mismatch("weighted_grads output length mismatch"));
        }
        if (auto v = impl_->validate_points_call(x, weight_lower); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        if (auto sc = require_scratch(weight_lower, kernel_scratch, "kernel_scratch"); !sc.has_value())
        {
            return sc;
        }
        if (col_partials.size() < x.rows())
        {
            return std::unexpected(GprError::workspace_too_small());
        }
        const std::size_t needed_bufs = weighted_buffers(products);
        if (weighted_bufs.depth() < needed_bufs || weighted_bufs.rows() < x.rows() || weighted_bufs.cols() < x.rows())
        {
            return std::unexpected(GprError::workspace_too_small());
        }

        // Partition weighted_bufs: [0, kept_total) holds pre-kept factor Grams; walk scratch begins at kept_total.
        const std::size_t kept_total = impl_->kept_grams_count(products);
        std::size_t p_off = 0;
        std::size_t kept_idx = 0;
        std::size_t kept_off = 0;
        for (const auto& t : impl_->root_terms())
        {
            const auto [tb, te] = Impl::param_range(t);
            const std::size_t count = te - tb;
            std::size_t v = 0;
            bool has_kept = false;
            if (const auto* p = std::get_if<typename Impl::ProductTerm>(&t))
            {
                v = impl_->varying_factors(p->terms);
                if (v >= 2U && kept_idx < products)
                {
                    has_kept = true;
                    ++kept_idx;
                }
            }
            auto res = impl_->walk_weighted(
                t, x, cache, weight_lower, out_grads.subspan(p_off, count), kernel_scratch, nested, weighted_bufs,
                has_kept ? kept_off : 0U, has_kept ? v : 0U, has_kept, kept_total, col_partials, false, ard_s2_buf,
                ard_s2_ready
            );
            if (!res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            if (has_kept)
            {
                kept_off += v;
            }
            p_off += count;
        }
        return {};
    }

    /// @brief Evaluates the distance-based kernel matrix directly into normal lower RFP storage.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(
        MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_dist_call(dist, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_dist_rfp(impl_->root, dist, out, scratch, nested);
    }

    /// @brief Evaluates the distance-based kernel matrix directly into RFP storage with local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply(dist, out, scratch, nested);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into normal lower RFP storage.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into RFP storage with local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_points(x, out, scratch, nested);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into RFP storage reusing a DistanceCache.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD squared-difference cache.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0, &cache);
    }

    /// @brief Evaluates the coordinate kernel matrix into RFP storage using a DistanceCache and local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD squared-difference cache.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_cached(x, cache, out, scratch, nested);
    }

    /// @brief Evaluates the RFP Gram matrix while retaining top-level product factor Grams and optional ARD $s^2$.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] kept_bufs Nested RFP buffer pool storing retained factor Grams.
    /// @param[in] products Number of top-level product terms to retain.
    /// @param[out] ard_s2_buf Optional pre-allocated RFP-ordered ARD $s^2$ storage.
    /// @param[in,out] ard_s2_ready Readiness flags populated for captured ARD slots.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_keeping(
        MatrixRef<T> x,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& kept_bufs,
        std::size_t products,
        std::span<T> ard_s2_buf,
        std::span<std::uint8_t> ard_s2_ready
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_keeping_rfp_impl(
            x, nullptr, out, scratch, nested, kept_bufs, products, ard_s2_buf, ard_s2_ready
        );
    }

    /// @brief Evaluates the cached RFP Gram matrix while retaining top-level product factor Grams and ARD $s^2$.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD cache.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] kept_bufs Nested RFP buffer pool storing retained factor Grams.
    /// @param[in] products Number of top-level product terms to retain.
    /// @param[out] ard_s2_buf Optional pre-allocated RFP-ordered ARD $s^2$ storage.
    /// @param[in,out] ard_s2_ready Readiness flags populated for captured ARD slots.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached_keeping(
        MatrixRef<T> x,
        const DistanceCache<T>& cache,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& kept_bufs,
        std::size_t products,
        std::span<T> ard_s2_buf,
        std::span<std::uint8_t> ard_s2_ready
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_keeping_rfp_impl(
            x, &cache, out, scratch, nested, kept_bufs, products, ard_s2_buf, ard_s2_ready
        );
    }

    /// @brief Evaluates a single leaf into RFP storage, using incremental ARD delta updates when valid.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Leaf index.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
    /// @param[in,out] prev_ls Baseline lengthscales matching `ard_s2_cache`.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental delta updates applied.
    /// @param[in] commit_s2 True to commit updates into `ard_s2_cache` and `prev_ls`.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_incremental(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_rfp_points_shape(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        return impl_->eval_leaf_ard_incremental_rfp(
            leaf_idx, x, cache, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Commits accepted lengthscales of `leaf_idx` to its RFP-ordered `ard_s2_cache` baseline.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Leaf index.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
    /// @param[in,out] prev_ls Baseline lengthscales updated upon commit.
    /// @param[in,out] s2_valid Set true when the baseline cache is valid.
    /// @param[in,out] inc_steps Reset incremental delta counter on commit.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::commit_leaf_ard_s2_rfp(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        const KernelLeaf& kl = impl_->leaves[leaf_idx];
        if (!leaf_needs_ard(kl))
        {
            return {};
        }
        const std::span<const T> ard_packed =
            (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
        return detail::leaf_commit_ard_s2_rfp(
            kl, impl_->cached_ls[leaf_idx], x, ard_packed, x.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief Reconstructs the composite RFP Gram matrix by combining precomputed per-leaf RFP views.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_grams Span of immutable per-leaf RFP Gram views matching kernel leaves.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Nested RFP buffer pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::combine_from_leaf_grams(
        std::span<const RfpRef<T>> leaf_grams, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (leaf_grams.size() != impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf Gram count does not match compiled kernel leaves"));
        }
        for (const auto& gram : leaf_grams)
        {
            if (gram.order() != out.order() || gram.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf Gram matrix order mismatch"));
            }
        }
        std::optional<GprError> err;
        const typename Impl::CombineRfpCtx ctx{
            .leaf_grams = leaf_grams,
            .nested = nested,
            .err = err,
        };
        if (!impl_->eval_combine_rfp_rec(impl_->root, out, 0U, ctx))
        {
            return std::unexpected(
                err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("kernel evaluation failed")
            );
        }
        return {};
    }

    /// @brief Contracts `<weight, dK/dtheta_p>_F` across all log-parameters directly over RFP buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[in] weight Normal lower RFP symmetric adjoint weight matrix.
    /// @param[out] out_grads Output log-parameter gradient span of length `num_params()`.
    /// @param[in,out] rfp_scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] custom_dense_scratch Optional n x n dense scratch for `CustomKernel` leaves.
    /// @param[in,out] nested Nested buffer pool for forward term/leaf evaluations.
    /// @param[in,out] weighted_bufs Nested RFP adjoint pool retaining factor Grams.
    /// @param[in] products Number of top-level product terms whose factors were kept.
    /// @param[in,out] col_partials Per-column partial sum scratch of length >= n.
    /// @param[in] ard_s2_buf Optional captured RFP-ordered ARD $s^2$ storage.
    /// @param[in] ard_s2_ready Optional captured ARD $s^2$ readiness bytes.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::weighted_grads(
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        RfpRef<T> weight,
        std::span<double> out_grads,
        RfpMut<T> rfp_scratch,
        MatrixMut<T> custom_dense_scratch,
        NestedBuffers<T>& nested,
        NestedBuffers<T>& weighted_bufs,
        std::size_t products,
        std::span<double> col_partials,
        std::span<const T> ard_s2_buf,
        std::span<const std::uint8_t> ard_s2_ready
    ) const
    {
        if (out_grads.size() != impl_->bindings.size())
        {
            return std::unexpected(GprError::length_mismatch("weighted_grads output length mismatch"));
        }
        if (auto v = impl_->validate_rfp_points_call(x, weight); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        if (auto sc = detail::require_rfp_scratch(weight, rfp_scratch); !sc.has_value())
        {
            return sc;
        }
        if (col_partials.size() < x.rows())
        {
            return std::unexpected(GprError::workspace_too_small());
        }
        const std::size_t needed_bufs = weighted_buffers(products);
        if (weighted_bufs.rfp_depth() < needed_bufs || weighted_bufs.rfp_stride() < rfp_size(x.rows()))
        {
            return std::unexpected(GprError::workspace_too_small());
        }
        const std::size_t kept_total = impl_->kept_grams_count(products);
        std::size_t p_off = 0U;
        std::size_t kept_idx = 0U;
        std::size_t kept_off = 0U;
        for (const auto& t : impl_->root_terms())
        {
            const auto [tb, te] = Impl::param_range(t);
            const std::size_t count = te - tb;
            std::size_t v = 0U;
            bool has_kept = false;
            if (const auto* p = std::get_if<typename Impl::ProductTerm>(&t))
            {
                v = impl_->varying_factors(p->terms);
                if (v >= 2U && kept_idx < products)
                {
                    has_kept = true;
                    ++kept_idx;
                }
            }
            auto res = impl_->walk_weighted_rfp(
                t, x, cache, weight, out_grads.subspan(p_off, count), rfp_scratch, custom_dense_scratch, nested,
                weighted_bufs, has_kept ? kept_off : 0U, has_kept ? v : 0U, has_kept, kept_total, col_partials, false,
                ard_s2_buf, ard_s2_ready
            );
            if (!res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            if (has_kept)
            {
                kept_off += v;
            }
            p_off += count;
        }
        return {};
    }

    template class NestedBuffers<double>;
    template class NestedBuffers<float>;
    template class CompiledKernel<double>;
    template class CompiledKernel<float>;

}  // namespace cxxgpr
