// SPDX-License-Identifier: Apache-2.0
/// @file blas_backend.cpp
/// @brief Implementation of internal dense linear algebra wrappers across MKL, OpenBLAS, and BuiltIn SIMD backends.

#include "linalg/blas_backend.hpp"

#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>

#ifdef _OPENMP
#    include <omp.h>
#endif

#ifdef CXXGPR_HAS_MKL
#    include <mkl.h>
#    include <mkl_cblas.h>
#    include <mkl_lapacke.h>
#    include <mkl_service.h>
#elifdef CXXGPR_HAS_OPENBLAS
#    if __has_include(<cblas.h>)
#        include <cblas.h>
#    elif __has_include(<openblas/cblas.h>)
#        include <openblas/cblas.h>
#    else
#        error "OpenBLAS selected but <cblas.h> could not be located."
#    endif
#endif

#ifdef CXXGPR_HAS_BUILTIN_SIMD_KERNELS
#    include "linalg/packed_blas3.hpp"
#    include "linalg/simd_blas3.hpp"
#endif

namespace cxxgpr::detail
{

    namespace
    {

        /// @brief Column-major mutable Eigen map with dynamic dimensions and runtime outer stride.
        /// @tparam T Scalar floating-point element type.
        template <typename T>
        using ColMap =
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;

        /// @brief Column-major immutable Eigen map with dynamic dimensions and runtime outer stride.
        /// @tparam T Scalar floating-point element type.
        template <typename T>
        using ConstColMap = Eigen::
            Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;

#ifdef CXXGPR_HAS_MKL
        /// @brief Vendor BLAS integer type matching Intel oneMKL CBLAS signatures.
        using BlasInt = MKL_INT;

        /// @brief Scoped thread-local MKL thread-count limiter for small matrices.
        /// @details Prevents libiomp5md worker synchronization overhead on small BLAS/LAPACK calls while keeping
        /// outer OpenMP regions and sibling threads untouched.
        class MklLocalThreadsGuard
        {
        public:
            /// @brief Constructs the guard and optionally forces thread-local MKL execution to one thread.
            /// @param[in] force_single True to restrict the calling thread's MKL calls to one thread.
            explicit MklLocalThreadsGuard(bool force_single) noexcept :
                active_(force_single),
                prev_(force_single ? mkl_set_num_threads_local(1) : 0)
            {
            }

            /// @brief Restores the previous thread-local MKL thread setting on scope exit.
            ~MklLocalThreadsGuard() noexcept
            {
                if (active_)
                {
                    (void)mkl_set_num_threads_local(prev_);
                }
            }

            /// @brief Copy construction is deleted for thread-local MKL guard instances.
            MklLocalThreadsGuard(const MklLocalThreadsGuard&) = delete;
            /// @brief Copy assignment is deleted for thread-local MKL guard instances.
            /// @return Deleted copy-assignment reference.
            MklLocalThreadsGuard& operator=(const MklLocalThreadsGuard&) = delete;

        private:
            /// @brief True when thread-local MKL thread count was overridden on entry.
            bool active_{false};
            /// @brief Saved thread-local MKL thread count restored on destruction.
            int prev_{0};
        };

        /// @brief Returns true when a matrix extent fits safely into `lapack_int`.
        /// @param[in] value Non-negative matrix dimension or stride.
        /// @return True when `value <= std::numeric_limits<lapack_int>::max()`.
        [[nodiscard]] bool fits_lapack_int(std::size_t value) noexcept
        {
            return value <= static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
        }
#elifdef CXXGPR_HAS_OPENBLAS
        /// @brief Vendor BLAS integer type matching OpenBLAS CBLAS signatures.
        using BlasInt = blasint;
#endif

        /// @brief Panel block size used by right-looking blocked Cholesky when LAPACKE is unavailable.
        constexpr std::size_t k_cholesky_panel_block = 64U;

        /// @brief Unblocked column-major lower-triangular Cholesky panel factorization over `n x n`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Panel order.
        /// @param[in,out] a Column-major symmetric positive definite panel overwritten with lower factor `L`.
        /// @param[in] lda Leading dimension of `a`.
        /// @return Zero on success, or the 1-based failing pivot column index.
        template <typename T> std::size_t panel_cholesky_lower(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t j = 0U; j < n; ++j)
            {
                // Compute diagonal L_jj after subtracting prior column contributions.
                T* const col_j = a + (j * lda);
                T diag = col_j[j];
                for (std::size_t k = 0U; k < j; ++k)
                {
                    const T l_jk = a[(k * lda) + j];
                    diag -= l_jk * l_jk;
                }
                if (!(diag > T{0}) || !std::isfinite(diag))
                {
                    return j + 1U;
                }
                const T l_jj = std::sqrt(diag);
                col_j[j] = l_jj;
                const T inv_l_jj = T{1} / l_jj;
                // Accumulate unit-stride trailing column updates down column k before scaling column j.
                for (std::size_t k = 0U; k < j; ++k)
                {
                    const T* const col_k = a + (k * lda);
                    const T l_jk = col_k[j];
                    for (std::size_t i = j + 1U; i < n; ++i)
                    {
                        col_j[i] -= col_k[i] * l_jk;
                    }
                }
                for (std::size_t i = j + 1U; i < n; ++i)
                {
                    col_j[i] *= inv_l_jj;
                }
            }
            return 0U;
        }

        /// @brief Blocked right-looking lower-triangular Cholesky factorization backed by BLAS TRSM and SYRK.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major symmetric matrix overwritten in lower triangle with `L`.
        /// @param[in] lda Leading dimension of `a`.
        /// @return Zero on success, or the 1-based failing pivot column index.
        template <typename T> std::size_t blocked_cholesky_lower_impl(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t k = 0U; k < n; k += k_cholesky_panel_block)
            {
                const std::size_t jb = std::min(k_cholesky_panel_block, n - k);
                const std::size_t panel_fail = panel_cholesky_lower(jb, a + (k * lda) + k, lda);
                if (panel_fail != 0U)
                {
                    return k + panel_fail;
                }
                if (k + jb < n)
                {
                    // Solve trailing subdiagonal block L21 and apply symmetric rank-k update to trailing A22.
                    const std::size_t tail = n - (k + jb);
                    T* const l21 = a + (k * lda) + (k + jb);
                    const T* const l11 = a + (k * lda) + k;
                    blas_trsm_lower(true, true, false, tail, jb, T{1}, l11, lda, l21, lda);
                    T* const a22 = a + ((k + jb) * lda) + (k + jb);
                    blas_syrk_lower(false, tail, jb, T{-1}, l21, lda, T{1}, a22, lda);
                }
            }
            return 0U;
        }

        /// @brief Unblocked column-major upper-triangular Cholesky panel factorization over `n x n`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Panel order.
        /// @param[in,out] a Column-major symmetric positive definite panel overwritten with upper factor `U`.
        /// @param[in] lda Leading dimension of `a`.
        /// @return Zero on success, or the 1-based failing pivot column index.
        template <typename T> std::size_t panel_cholesky_upper(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t j = 0U; j < n; ++j)
            {
                T* const col_j = a + (j * lda);
                for (std::size_t i = 0U; i < j; ++i)
                {
                    const T* const col_i = a + (i * lda);
                    T sum = col_j[i];
                    for (std::size_t p = 0U; p < i; ++p)
                    {
                        sum -= col_i[p] * col_j[p];
                    }
                    col_j[i] = sum / col_i[i];
                }
                T diag = col_j[j];
                for (std::size_t p = 0U; p < j; ++p)
                {
                    const T u_pj = col_j[p];
                    diag -= u_pj * u_pj;
                }
                if (!(diag > T{0}) || !std::isfinite(diag))
                {
                    return j + 1U;
                }
                col_j[j] = std::sqrt(diag);
            }
            return 0U;
        }

        /// @brief Blocked right-looking upper-triangular Cholesky factorization backed by BLAS TRSM and SYRK.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major symmetric matrix overwritten in upper triangle with `U`.
        /// @param[in] lda Leading dimension of `a`.
        /// @return Zero on success, or the 1-based failing pivot column index.
        template <typename T> std::size_t blocked_cholesky_upper_impl(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t k = 0U; k < n; k += k_cholesky_panel_block)
            {
                const std::size_t jb = std::min(k_cholesky_panel_block, n - k);
                const std::size_t panel_fail = panel_cholesky_upper(jb, a + (k * lda) + k, lda);
                if (panel_fail != 0U)
                {
                    return k + panel_fail;
                }
                if (k + jb < n)
                {
                    const std::size_t tail = n - (k + jb);
                    const T* const u11 = a + (k * lda) + k;
                    T* const u12 = a + ((k + jb) * lda) + k;
                    blas_trsm_upper(false, true, false, jb, tail, T{1}, u11, lda, u12, lda);
                    T* const a22 = a + ((k + jb) * lda) + (k + jb);
                    blas_syrk_upper(true, tail, jb, T{-1}, u12, lda, T{1}, a22, lda);
                }
            }
            return 0U;
        }

        /// @brief Unblocked in-place lower-triangular inversion `L <- L^{-1}`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] unit_diag True when the diagonal of `L` is assumed to be unity.
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major lower-triangular matrix overwritten in place.
        /// @param[in] lda Leading dimension of `a`.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool trti2_lower(bool unit_diag, std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t jj = n; jj > 0U; --jj)
            {
                const std::size_t j = jj - 1U;
                T* const col_j = a + (j * lda);
                T z_jj = T{1};
                if (!unit_diag)
                {
                    const T diag = col_j[j];
                    if (diag == T{0} || !std::isfinite(diag))
                    {
                        return false;
                    }
                    z_jj = T{1} / diag;
                    col_j[j] = z_jj;
                }
                if (j + 1U < n)
                {
                    const std::size_t m = n - (j + 1U);
                    // Lower TRMV: y = Z22 * col_j[j+1:], computing from bottom row upward so reads precede writes.
                    for (std::size_t rr = m; rr > 0U; --rr)
                    {
                        const std::size_t r = j + rr;
                        T acc = T{0};
                        for (std::size_t c = j + 1U; c < r; ++c)
                        {
                            acc += a[(c * lda) + r] * col_j[c];
                        }
                        if (unit_diag)
                        {
                            acc += col_j[r];
                        }
                        else
                        {
                            acc += a[(r * lda) + r] * col_j[r];
                        }
                        col_j[r] = -z_jj * acc;
                    }
                }
            }
            return true;
        }

        /// @brief Unblocked in-place upper-triangular inversion `U <- U^{-1}`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] unit_diag True when the diagonal of `U` is assumed to be unity.
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major upper-triangular matrix overwritten in place.
        /// @param[in] lda Leading dimension of `a`.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool trti2_upper(bool unit_diag, std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t j = 0U; j < n; ++j)
            {
                T* const col_j = a + (j * lda);
                T z_jj = T{1};
                if (!unit_diag)
                {
                    const T diag = col_j[j];
                    if (diag == T{0} || !std::isfinite(diag))
                    {
                        return false;
                    }
                    z_jj = T{1} / diag;
                    col_j[j] = z_jj;
                }
                if (j > 0U)
                {
                    // Upper TRMV: y = Z11 * col_j[0:j], computing from row 0 downward so reads precede writes.
                    for (std::size_t r = 0U; r < j; ++r)
                    {
                        T acc = unit_diag ? col_j[r] : (a[(r * lda) + r] * col_j[r]);
                        for (std::size_t c = r + 1U; c < j; ++c)
                        {
                            acc += a[(c * lda) + r] * col_j[c];
                        }
                        col_j[r] = -z_jj * acc;
                    }
                }
            }
            return true;
        }

        /// @brief Blocked in-place lower-triangular inversion `L <- L^{-1}` using TRMM, TRSM, and `trti2_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] unit_diag True when diagonal of `L` is assumed to be unity.
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major lower-triangular matrix overwritten with its inverse.
        /// @param[in] lda Leading dimension of `a`.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool blocked_trtri_lower_impl(bool unit_diag, std::size_t n, T* a, std::size_t lda) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
            constexpr std::size_t blk = 64U;
            const std::size_t nb = (n + blk - 1U) / blk;
            for (std::size_t b = nb; b > 0U; --b)
            {
                const std::size_t j = (b - 1U) * blk;
                const std::size_t jb = std::min(blk, n - j);
                T* const l11 = a + (j * lda) + j;
                if (j + jb < n)
                {
                    const std::size_t tail = n - (j + jb);
                    T* const l21 = a + (j * lda) + (j + jb);
                    const T* const l22_inv = a + ((j + jb) * lda) + (j + jb);
                    blas_trmm_lower(false, false, unit_diag, tail, jb, T{-1}, l22_inv, lda, l21, lda);
                    blas_trsm_lower(true, false, unit_diag, tail, jb, T{1}, l11, lda, l21, lda);
                }
                if (!trti2_lower(unit_diag, jb, l11, lda))
                {
                    return false;
                }
            }
            return true;
        }

        /// @brief Blocked in-place upper-triangular inversion `U <- U^{-1}` using TRMM, TRSM, and `trti2_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] unit_diag True when diagonal of `U` is assumed to be unity.
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major upper-triangular matrix overwritten with its inverse.
        /// @param[in] lda Leading dimension of `a`.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool blocked_trtri_upper_impl(bool unit_diag, std::size_t n, T* a, std::size_t lda) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
            constexpr std::size_t blk = 64U;
            for (std::size_t j = 0U; j < n; j += blk)
            {
                const std::size_t jb = std::min(blk, n - j);
                T* const u22 = a + (j * lda) + j;
                if (j > 0U)
                {
                    T* const u12 = a + (j * lda);
                    blas_trmm_upper(false, false, unit_diag, j, jb, T{1}, a, lda, u12, lda);
                    blas_trsm_upper(true, false, unit_diag, j, jb, T{-1}, u22, lda, u12, lda);
                }
                if (!trti2_upper(unit_diag, jb, u22, lda))
                {
                    return false;
                }
            }
            return true;
        }

        /// @brief Unblocked in-place lower product `L <- L^T * L` storing result in the lower triangle.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major lower-triangular matrix updated in place.
        /// @param[in] lda Leading dimension of `a`.
        template <typename T> void lauu2_lower(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t i = 0U; i < n; ++i)
            {
                T* const col_i = a + (i * lda);
                for (std::size_t c = 0U; c < i; ++c)
                {
                    T* const col_c = a + (c * lda);
                    T acc = T{0};
                    for (std::size_t r = i; r < n; ++r)
                    {
                        acc += col_i[r] * col_c[r];
                    }
                    col_c[i] = acc;
                }
                T diag = T{0};
                for (std::size_t r = i; r < n; ++r)
                {
                    const T v = col_i[r];
                    diag += v * v;
                }
                col_i[i] = diag;
            }
        }

        /// @brief Unblocked in-place upper product `U <- U * U^T` storing result in the upper triangle.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major upper-triangular matrix updated in place.
        /// @param[in] lda Leading dimension of `a`.
        template <typename T> void lauu2_upper(std::size_t n, T* a, std::size_t lda) noexcept
        {
            for (std::size_t i = 0U; i < n; ++i)
            {
                T* const col_i = a + (i * lda);
                const T u_ii = col_i[i];
                for (std::size_t r = 0U; r < i; ++r)
                {
                    col_i[r] *= u_ii;
                }
                T diag = u_ii * u_ii;
                for (std::size_t c = i + 1U; c < n; ++c)
                {
                    const T* const col_c = a + (c * lda);
                    const T u_ic = col_c[i];
                    for (std::size_t r = 0U; r < i; ++r)
                    {
                        col_i[r] += col_c[r] * u_ic;
                    }
                    diag += u_ic * u_ic;
                }
                col_i[i] = diag;
            }
        }

        /// @brief Blocked in-place lower product `L <- L^T * L` using TRMM, GEMM, SYRK, and `lauu2_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major lower-triangular matrix updated in place.
        /// @param[in] lda Leading dimension of `a`.
        template <typename T> void blocked_lauum_lower_impl(std::size_t n, T* a, std::size_t lda) noexcept
        {
            constexpr std::size_t blk = 64U;
            for (std::size_t i = 0U; i < n; i += blk)
            {
                const std::size_t ib = std::min(blk, n - i);
                const std::size_t tail = n - (i + ib);
                T* const l10 = a + i;
                T* const l11 = a + (i * lda) + i;
                if (i > 0U)
                {
                    blas_trmm_lower(false, true, false, ib, i, T{1}, l11, lda, l10, lda);
                }
                lauu2_lower(ib, l11, lda);
                if (tail > 0U)
                {
                    const T* const l21 = a + (i * lda) + (i + ib);
                    if (i > 0U)
                    {
                        const T* const l20 = a + (i + ib);
                        blas_gemm(true, false, ib, i, tail, T{1}, l21, lda, l20, lda, T{1}, l10, lda);
                    }
                    blas_syrk_lower(true, ib, tail, T{1}, l21, lda, T{1}, l11, lda);
                }
            }
        }

        /// @brief Blocked in-place upper product `U <- U * U^T` using TRMM, GEMM, SYRK, and `lauu2_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] a Column-major upper-triangular matrix updated in place.
        /// @param[in] lda Leading dimension of `a`.
        template <typename T> void blocked_lauum_upper_impl(std::size_t n, T* a, std::size_t lda) noexcept
        {
            constexpr std::size_t blk = 64U;
            for (std::size_t i = 0U; i < n; i += blk)
            {
                const std::size_t ib = std::min(blk, n - i);
                const std::size_t tail = n - (i + ib);
                T* const u01 = a + (i * lda);
                T* const u11 = a + (i * lda) + i;
                if (i > 0U)
                {
                    blas_trmm_upper(true, true, false, i, ib, T{1}, u11, lda, u01, lda);
                }
                lauu2_upper(ib, u11, lda);
                if (tail > 0U)
                {
                    const T* const u12 = a + ((i + ib) * lda) + i;
                    if (i > 0U)
                    {
                        const T* const u02 = a + ((i + ib) * lda);
                        blas_gemm(false, true, i, ib, tail, T{1}, u02, lda, u12, lda, T{1}, u01, lda);
                    }
                    blas_syrk_upper(false, ib, tail, T{1}, u12, lda, T{1}, u11, lda);
                }
            }
        }

        /// @brief Generic Eigen fallback implementation of `blas_gemm`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for A.
        /// @param[in] trans_b Transpose flag for B.
        /// @param[in] m Rows of op(A) and C.
        /// @param[in] n Columns of op(B) and C.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Multiplier for product.
        /// @param[in] a Column-major matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] b Column-major matrix B.
        /// @param[in] ldb Leading dimension of B.
        /// @param[in] beta Multiplier for C.
        /// @param[in,out] c Column-major output matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void eigen_gemm_impl(
            bool trans_a,
            bool trans_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* a,
            std::size_t lda,
            const T* b,
            std::size_t ldb,
            T beta,
            T* c,
            std::size_t ldc
        ) noexcept
        {
            const auto rows_a = static_cast<Eigen::Index>(trans_a ? k : m);
            const auto cols_a = static_cast<Eigen::Index>(trans_a ? m : k);
            const auto rows_b = static_cast<Eigen::Index>(trans_b ? n : k);
            const auto cols_b = static_cast<Eigen::Index>(trans_b ? k : n);
            ConstColMap<T> a_mat(a, rows_a, cols_a, Eigen::OuterStride<>(static_cast<Eigen::Index>(lda)));
            ConstColMap<T> b_mat(b, rows_b, cols_b, Eigen::OuterStride<>(static_cast<Eigen::Index>(ldb)));
            ColMap<T> c_mat(
                c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == T{0})
            {
                c_mat.setZero();
            }
            else if (beta != T{1})
            {
                c_mat *= beta;
            }
            if (trans_a && trans_b)
            {
                c_mat.noalias() += alpha * a_mat.transpose() * b_mat.transpose();
            }
            else if (trans_a)
            {
                c_mat.noalias() += alpha * a_mat.transpose() * b_mat;
            }
            else if (trans_b)
            {
                c_mat.noalias() += alpha * a_mat * b_mat.transpose();
            }
            else
            {
                c_mat.noalias() += alpha * a_mat * b_mat;
            }
        }

        /// @brief Generic Eigen fallback implementation of `blas_syrk_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a If true uses A^T * A, else A * A^T.
        /// @param[in] n Order of C.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Multiplier for rank-k update.
        /// @param[in] a Factor matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] beta Multiplier for existing C.
        /// @param[in,out] c Lower-triangular matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void eigen_syrk_lower_impl(
            bool trans_a,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* a,
            std::size_t lda,
            T beta,
            T* c,
            std::size_t ldc
        ) noexcept
        {
            ColMap<T> c_mat(
                c, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == T{0})
            {
                c_mat.template triangularView<Eigen::Lower>().setZero();
            }
            else if (beta != T{1})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    T* const c_col = c + (col * ldc);
                    for (std::size_t row = col; row < n; ++row)
                    {
                        c_col[row] *= beta;
                    }
                }
            }
            if (k == 0U || alpha == T{0})
            {
                return;
            }
            const auto rows_a = static_cast<Eigen::Index>(trans_a ? k : n);
            const auto cols_a = static_cast<Eigen::Index>(trans_a ? n : k);
            ConstColMap<T> a_mat(a, rows_a, cols_a, Eigen::OuterStride<>(static_cast<Eigen::Index>(lda)));
            if (trans_a)
            {
                c_mat.template selfadjointView<Eigen::Lower>().rankUpdate(a_mat.transpose(), alpha);
            }
            else
            {
                c_mat.template selfadjointView<Eigen::Lower>().rankUpdate(a_mat, alpha);
            }
        }

        /// @brief Pure column-major fallback implementation of `blas_symv_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Order of A, x, and y.
        /// @param[in] alpha Multiplier for A * x.
        /// @param[in] a Lower-triangular matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] x Input vector.
        /// @param[in] beta Multiplier for y.
        /// @param[in,out] y Output vector.
        template <typename T>
        void eigen_symv_lower_impl(
            std::size_t n, T alpha, const T* a, std::size_t lda, const T* x, T beta, T* y
        ) noexcept
        {
            if (beta == T{0})
            {
                std::fill_n(y, n, T{0});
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
                return;
            }
            for (std::size_t col = 0U; col < n; ++col)
            {
                const T* const a_col = a + (col * lda);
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
        }

        /// @brief Zero-allocation column-major upper-triangle fallback implementation of `blas_symv_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Order of A, x, and y.
        /// @param[in] alpha Multiplier for A * x.
        /// @param[in] a Upper-triangular matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] x Input vector.
        /// @param[in] beta Multiplier for y.
        /// @param[in,out] y Output vector.
        template <typename T>
        void eigen_symv_upper_impl(
            std::size_t n, T alpha, const T* a, std::size_t lda, const T* x, T beta, T* y
        ) noexcept
        {
            if (beta == T{0})
            {
                std::fill_n(y, n, T{0});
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
                return;
            }
            for (std::size_t col = 0U; col < n; ++col)
            {
                const T* const a_col = a + (col * lda);
                const T ax = alpha * x[col];
                T acc = T{0};
                for (std::size_t row = 0U; row < col; ++row)
                {
                    const T v = a_col[row];
                    y[row] += v * ax;
                    acc += v * x[row];
                }
                y[col] += (alpha * acc) + (a_col[col] * ax);
            }
        }

        /// @brief Generic Eigen fallback implementation of `blas_trsm_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] right_side Solves X * op(L) = alpha * B if true, else op(L) * X = alpha * B.
        /// @param[in] trans_a Transpose flag for L.
        /// @param[in] unit_diag Unit diagonal assumption for L.
        /// @param[in] m Rows of B.
        /// @param[in] n Columns of B.
        /// @param[in] alpha Multiplier for B.
        /// @param[in] a Triangular matrix L.
        /// @param[in] lda Leading dimension of L.
        /// @param[in,out] b Matrix B overwritten with solution.
        /// @param[in] ldb Leading dimension of B.
        template <typename T>
        void eigen_trsm_lower_impl(
            bool right_side,
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb
        ) noexcept
        {
            const std::size_t dim_a = right_side ? n : m;
            ConstColMap<T> a_mat(
                a, static_cast<Eigen::Index>(dim_a), static_cast<Eigen::Index>(dim_a),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(lda))
            );
            ColMap<T> b_mat(
                b, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldb))
            );
            if (alpha != T{1})
            {
                b_mat *= alpha;
            }
            if (unit_diag)
            {
                if (right_side)
                {
                    if (trans_a)
                    {
                        a_mat.template triangularView<Eigen::UnitLower>()
                            .transpose()
                            .template solveInPlace<Eigen::OnTheRight>(b_mat);
                    }
                    else
                    {
                        a_mat.template triangularView<Eigen::UnitLower>().template solveInPlace<Eigen::OnTheRight>(
                            b_mat
                        );
                    }
                }
                else if (trans_a)
                {
                    a_mat.template triangularView<Eigen::UnitLower>().transpose().solveInPlace(b_mat);
                }
                else
                {
                    a_mat.template triangularView<Eigen::UnitLower>().solveInPlace(b_mat);
                }
            }
            else
            {
                if (right_side)
                {
                    if (trans_a)
                    {
                        a_mat.template triangularView<Eigen::Lower>()
                            .transpose()
                            .template solveInPlace<Eigen::OnTheRight>(b_mat);
                    }
                    else
                    {
                        a_mat.template triangularView<Eigen::Lower>().template solveInPlace<Eigen::OnTheRight>(b_mat);
                    }
                }
                else if (trans_a)
                {
                    a_mat.template triangularView<Eigen::Lower>().transpose().solveInPlace(b_mat);
                }
                else
                {
                    a_mat.template triangularView<Eigen::Lower>().solveInPlace(b_mat);
                }
            }
        }

        /// @brief Generic Eigen fallback implementation of `blas_gemv`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for A.
        /// @param[in] m Rows of A.
        /// @param[in] n Columns of A.
        /// @param[in] alpha Multiplier for op(A) * x.
        /// @param[in] a Column-major matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] x Input vector.
        /// @param[in] beta Multiplier for y.
        /// @param[in,out] y Output vector.
        template <typename T>
        void eigen_gemv_impl(
            bool trans_a, std::size_t m, std::size_t n, T alpha, const T* a, std::size_t lda, const T* x, T beta, T* y
        ) noexcept
        {
            ConstColMap<T> a_mat(
                a, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(lda))
            );
            const auto len_x = static_cast<Eigen::Index>(trans_a ? m : n);
            const auto len_y = static_cast<Eigen::Index>(trans_a ? n : m);
            const Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> x_vec(x, len_x);
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> y_vec(y, len_y);
            if (beta == T{0})
            {
                y_vec.setZero();
            }
            else if (beta != T{1})
            {
                y_vec *= beta;
            }
            if (trans_a)
            {
                y_vec.noalias() += alpha * (a_mat.transpose() * x_vec);
            }
            else
            {
                y_vec.noalias() += alpha * (a_mat * x_vec);
            }
        }

#ifdef CXXGPR_HAS_BUILTIN_SIMD_KERNELS

        /// @brief Column count shared by direct Cholesky panels and their scratch arrays.
        constexpr std::size_t k_direct_panel_block = 32U;

        /// @brief Copies a column-major `rows x cols` rectangular submatrix between arbitrary strides.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] src Source top-left element pointer.
        /// @param[in] src_ld Column stride of `src`.
        /// @param[out] dst Destination top-left element pointer.
        /// @param[in] dst_ld Column stride of `dst`.
        /// @param[in] rows Number of rows to copy.
        /// @param[in] cols Number of columns to copy.
        template <typename T>
        inline void copy_colmajor_block(
            const T* src, std::size_t src_ld, T* dst, std::size_t dst_ld, std::size_t rows, std::size_t cols
        ) noexcept
        {
            for (std::size_t c = 0U; c < cols; ++c)
            {
                std::copy_n(src + (c * src_ld), rows, dst + (c * dst_ld));
            }
        }

        /// @brief Copies a triangular `dim x dim` diagonal block into contiguous zero-padded `tri_diag` without reading
        /// the opposite triangle.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] upper True if `a` stores its upper triangle; false if lower triangle.
        /// @param[in] trans_a True to transpose the extracted triangular block into `op(A)`.
        /// @param[in] unit_diag True to force diagonal entries of `tri_diag` to `1`.
        /// @param[in] a Column-major source triangular matrix pointer.
        /// @param[in] lda Leading dimension of `a`.
        /// @param[in] base_idx Row and column start index of the diagonal block in `a`.
        /// @param[in] dim Diagonal block order (`dim <= k_blas3_mc`).
        /// @param[out] tri_diag Contiguous `dim x dim` (`ld = dim`) column-major output buffer.
        template <typename T>
        inline void copy_triangular_diag_block(
            bool upper,
            bool trans_a,
            bool unit_diag,
            const T* a,
            std::size_t lda,
            std::size_t base_idx,
            std::size_t dim,
            T* tri_diag
        ) noexcept
        {
            const bool out_lower = (upper == trans_a);
            for (std::size_t c = 0U; c < dim; ++c)
            {
                T* const dst_col = tri_diag + (c * dim);
                if (out_lower)
                {
                    std::fill_n(dst_col, c, T{0});
                    dst_col[c] = unit_diag ? T{1} : a[((base_idx + c) * lda) + base_idx + c];
                    if (trans_a)
                    {
                        for (std::size_t r = c + 1U; r < dim; ++r)
                        {
                            dst_col[r] = a[((base_idx + r) * lda) + base_idx + c];
                        }
                    }
                    else
                    {
                        const T* const src_col = a + ((base_idx + c) * lda) + base_idx;
                        std::copy_n(src_col + c + 1U, dim - (c + 1U), dst_col + c + 1U);
                    }
                }
                else
                {
                    if (trans_a)
                    {
                        for (std::size_t r = 0U; r < c; ++r)
                        {
                            dst_col[r] = a[((base_idx + r) * lda) + base_idx + c];
                        }
                    }
                    else
                    {
                        const T* const src_col = a + ((base_idx + c) * lda) + base_idx;
                        std::copy_n(src_col, c, dst_col);
                    }
                    dst_col[c] = unit_diag ? T{1} : a[((base_idx + c) * lda) + base_idx + c];
                    std::fill_n(dst_col + c + 1U, dim - (c + 1U), T{0});
                }
            }
        }

        /// @brief Factors diagonal submatrix `a[k:k+bs, k:k+bs]` in place via Eigen::LLT and validates diagonal pivots.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Symmetric matrix storage updated in place inside the diagonal block.
        /// @param[in] k Starting row and column index of the submatrix.
        /// @param[in] bs Submatrix dimension.
        /// @return Zero on success, or 1-based failing column index in `a`.
        template <typename T>
        [[nodiscard]] std::size_t factor_subblock_eigen(MatrixMut<T> a, std::size_t k, std::size_t bs) noexcept
        {
            const auto bs_idx = static_cast<Eigen::Index>(bs);
            ColMap<T> sub_map(
                &a(k, k), bs_idx, bs_idx, Eigen::OuterStride<>(static_cast<Eigen::Index>(a.col_stride()))
            );
            using RefType =
                Eigen::Ref<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;
            Eigen::LLT<RefType, Eigen::Lower> llt(sub_map);
            if (llt.info() != Eigen::Success)
            {
                return k + 1U;
            }
            for (std::size_t i = 0U; i < bs; ++i)
            {
                const T diag = a(k + i, k + i);
                if (!std::isfinite(diag) || diag <= T{0})
                {
                    return k + i + 1U;
                }
            }
            return 0U;
        }

        /// @brief Factors upper diagonal submatrix `a[k:k+bs, k:k+bs]` in place via Eigen::LLT and validates diagonal
        /// pivots.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Symmetric matrix storage updated in place inside the upper diagonal block.
        /// @param[in] k Starting row and column index of the submatrix.
        /// @param[in] bs Submatrix dimension.
        /// @return Zero on success, or 1-based failing column index in `a`.
        template <typename T>
        [[nodiscard]] std::size_t factor_subblock_upper_eigen(MatrixMut<T> a, std::size_t k, std::size_t bs) noexcept
        {
            const auto bs_idx = static_cast<Eigen::Index>(bs);
            ColMap<T> sub_map(
                &a(k, k), bs_idx, bs_idx, Eigen::OuterStride<>(static_cast<Eigen::Index>(a.col_stride()))
            );
            using RefType =
                Eigen::Ref<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;
            Eigen::LLT<RefType, Eigen::Upper> llt(sub_map);
            if (llt.info() != Eigen::Success)
            {
                return k + 1U;
            }
            for (std::size_t i = 0U; i < bs; ++i)
            {
                const T diag = a(k + i, k + i);
                if (!std::isfinite(diag) || diag <= T{0})
                {
                    return k + i + 1U;
                }
            }
            return 0U;
        }

        /// @brief Solves lower-panel rows `[r_begin, r_end)` x cols `[k, k + bs)` against the factored diagonal block.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Matrix storage containing the factored diagonal block and updated lower panel.
        /// @param[in] k Starting column of the active panel.
        /// @param[in] bs Panel width (at most 32).
        /// @param[in] r_begin Inclusive starting row owned by the calling thread.
        /// @param[in] r_end Exclusive ending row owned by the calling thread.
        template <typename T>
        void solve_panel_rows(
            MatrixMut<T> a, std::size_t k, std::size_t bs, std::size_t r_begin, std::size_t r_end
        ) noexcept
        {
            constexpr std::size_t row_tile = 64U;
            std::array<const T*, k_direct_panel_block> l_ptrs{};
            std::array<T, k_direct_panel_block> coeffs{};
            for (std::size_t r_tile = r_begin; r_tile < r_end; r_tile += row_tile)
            {
                const std::size_t r_stop = std::min(r_tile + row_tile, r_end);
                const std::size_t tile_len = r_stop - r_tile;
                for (std::size_t col = 0U; col < bs; ++col)
                {
                    const std::size_t gc = k + col;
                    T* const col_c = a.col(gc).data();
                    for (std::size_t p = 0U; p < col; ++p)
                    {
                        l_ptrs[p] = a.col(k + p).data();
                        coeffs[p] = a(gc, k + p);
                    }
                    if (col > 0U)
                    {
                        rank_k_update_1col_simd(col_c, l_ptrs.data(), col, coeffs.data(), r_tile, r_stop);
                    }
                    const T inv_diag = T{1} / col_c[gc];
                    scale_in_place_simd(col_c + r_tile, tile_len, inv_diag);
                }
            }
        }

        /// @brief Applies the trailing symmetric rank-bs update to lower-triangular columns `[j_begin, j_end)`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Target n x n matrix view updated in place.
        /// @param[in] k Starting column of the active panel.
        /// @param[in] bs Panel width (at most 32).
        /// @param[in] j_begin Inclusive first trailing column assigned to this thread.
        /// @param[in] j_end Exclusive last trailing column assigned to this thread.
        /// @param[in] n Matrix order.
        template <typename T>
        void rank_k_lower_update(
            MatrixMut<T> a, std::size_t k, std::size_t bs, std::size_t j_begin, std::size_t j_end, std::size_t n
        ) noexcept
        {
            constexpr std::size_t row_tile = 256U;
            std::array<const T*, k_direct_panel_block> l_ptrs{};
            std::array<T, k_direct_panel_block> v0_arr{};
            std::array<T, k_direct_panel_block> v1_arr{};
            std::array<T, k_direct_panel_block> v2_arr{};
            std::array<T, k_direct_panel_block> v3_arr{};

            std::size_t j = j_begin;
            for (; j + 4U <= j_end; j += 4U)
            {
                const std::size_t j0 = j;
                const std::size_t j1 = j + 1U;
                const std::size_t j2 = j + 2U;
                const std::size_t j3 = j + 3U;
                T* const col0 = a.col(j0).data();
                T* const col1 = a.col(j1).data();
                T* const col2 = a.col(j2).data();
                T* const col3 = a.col(j3).data();

                for (std::size_t p = 0U; p < bs; ++p)
                {
                    const T* const lp = a.col(k + p).data();
                    const T v0 = lp[j0];
                    const T v1 = lp[j1];
                    const T v2 = lp[j2];
                    l_ptrs[p] = lp;
                    v0_arr[p] = v0;
                    v1_arr[p] = v1;
                    v2_arr[p] = v2;
                    v3_arr[p] = lp[j3];
                    col0[j0] = scalar_fnmadd(v0, v0, col0[j0]);
                    col0[j1] = scalar_fnmadd(v1, v0, col0[j1]);
                    col0[j2] = scalar_fnmadd(v2, v0, col0[j2]);
                    col1[j1] = scalar_fnmadd(v1, v1, col1[j1]);
                    col1[j2] = scalar_fnmadd(v2, v1, col1[j2]);
                    col2[j2] = scalar_fnmadd(v2, v2, col2[j2]);
                }

                for (std::size_t r_start = j3; r_start < n; r_start += row_tile)
                {
                    const std::size_t r_stop = std::min(r_start + row_tile, n);
                    rank_k_update_4cols_simd(
                        col0, col1, col2, col3, l_ptrs.data(), bs, v0_arr.data(), v1_arr.data(), v2_arr.data(),
                        v3_arr.data(), r_start, r_stop
                    );
                }
            }
            for (; j < j_end; ++j)
            {
                T* const col_j = a.col(j).data();
                for (std::size_t p = 0U; p < bs; ++p)
                {
                    const T* const lp = a.col(k + p).data();
                    l_ptrs[p] = lp;
                    v0_arr[p] = lp[j];
                }
                for (std::size_t r_start = j; r_start < n; r_start += row_tile)
                {
                    const std::size_t r_stop = std::min(r_start + row_tile, n);
                    rank_k_update_1col_simd(col_j, l_ptrs.data(), bs, v0_arr.data(), r_start, r_stop);
                }
            }
        }

        /// @brief Applies one trailing symmetric rank-bs lower tile update inside packed Cholesky factorization.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Target n x n matrix view updated in place.
        /// @param[in] k Starting column of the factored panel.
        /// @param[in] bs Factored panel width.
        /// @param[in] row_start Starting row and column index of the trailing submatrix.
        /// @param[in] tail Dimension of the trailing submatrix.
        /// @param[in] tile Block tile extent.
        /// @param[in] n_blocks Number of lower-triangular blocks along the trailing dimension.
        /// @param[in] tile_idx Linear lower tile index.
        /// @param[in,out] last_bj Cached block column index for `packed_b` reuse.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[in,out] packed_b Per-thread packed B buffer.
        template <typename T>
        inline void apply_cholesky_trailing_tile(
            MatrixMut<T> a,
            std::size_t k,
            std::size_t bs,
            std::size_t row_start,
            std::size_t tail,
            std::size_t tile,
            std::size_t n_blocks,
            std::size_t tile_idx,
            std::size_t& last_bj,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            const auto coords = lower_tile_coords(tile_idx, n_blocks);
            const std::size_t bi = coords.row_block;
            const std::size_t bj = coords.col_block;
            const std::size_t ib = bi * tile;
            const std::size_t jb = bj * tile;
            const std::size_t rm = std::min(tile, tail - ib);
            const std::size_t cn = std::min(tile, tail - jb);
            if (bj != last_bj)
            {
                pack_panel_b_colmajor_t(&a(row_start + jb, k), a.col_stride(), bs, cn, packed_b);
                last_bj = bj;
            }
            pack_panel_a_colmajor(&a(row_start + ib, k), a.col_stride(), rm, bs, packed_a);
            T* const c_dst = &a(row_start + ib, row_start + jb);
            if (bi == bj)
            {
                syrk_packed_lower_diag_sub(rm, bs, packed_a, packed_b, c_dst, a.col_stride());
            }
            else
            {
                gemm_packed_sub(rm, cn, bs, packed_a, packed_b, c_dst, a.col_stride());
            }
        }

        /// @brief Applies one trailing symmetric rank-bs upper tile update inside packed Cholesky factorization.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Target n x n matrix view updated in place.
        /// @param[in] k Starting row of the factored panel `U12`.
        /// @param[in] bs Factored panel height.
        /// @param[in] col_start Starting row and column index of the trailing submatrix.
        /// @param[in] tail Dimension of the trailing submatrix.
        /// @param[in] tile Block tile extent.
        /// @param[in] n_blocks Number of upper-triangular blocks along the trailing dimension.
        /// @param[in] tile_idx Linear upper tile index.
        /// @param[in,out] last_bi Cached block row index for `packed_a` reuse.
        /// @param[in,out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        template <typename T>
        inline void apply_cholesky_upper_trailing_tile(
            MatrixMut<T> a,
            std::size_t k,
            std::size_t bs,
            std::size_t col_start,
            std::size_t tail,
            std::size_t tile,
            std::size_t n_blocks,
            std::size_t tile_idx,
            std::size_t& last_bi,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            const auto coords = lower_tile_coords(tile_idx, n_blocks);
            const std::size_t bi = coords.col_block;
            const std::size_t bj = coords.row_block;
            const std::size_t ib = bi * tile;
            const std::size_t jb = bj * tile;
            const std::size_t rm = std::min(tile, tail - ib);
            const std::size_t cn = std::min(tile, tail - jb);
            if (bi != last_bi)
            {
                pack_panel_a_transpose(&a(k, col_start + ib), a.col_stride(), rm, bs, packed_a, 0U);
                last_bi = bi;
            }
            pack_panel_b_colmajor(&a(k, col_start + jb), a.col_stride(), bs, cn, packed_b, 0U);
            T* const c_dst = &a(col_start + ib, col_start + jb);
            if (bi == bj)
            {
                syrk_packed_upper_diag_sub(rm, bs, packed_a, packed_b, c_dst, a.col_stride());
            }
            else
            {
                gemm_packed_sub(rm, cn, bs, packed_a, packed_b, c_dst, a.col_stride());
            }
        }

        /// @brief Solves upper-panel columns `[c_begin, c_end)` of `U11^T * U12 = A12` in stack-packed strips.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Target symmetric matrix view holding upper factor `U11` and panel `U12`.
        /// @param[in] k Starting row and column index of `U11`.
        /// @param[in] bs Panel height (`<= k_blas3_kc`).
        /// @param[in] c_begin Inclusive starting column owned by caller.
        /// @param[in] c_end Exclusive ending column owned by caller.
        /// @param[out] packed_a Per-thread packed A scratch buffer.
        /// @param[out] packed_b Per-thread packed B scratch buffer.
        template <typename T>
        void solve_upper_panel_cols_packed(
            MatrixMut<T> a,
            std::size_t k,
            std::size_t bs,
            std::size_t c_begin,
            std::size_t c_end,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            if (bs == 0U || c_begin >= c_end)
            {
                return;
            }
            constexpr std::size_t sub_w = 16U;
            alignas(64) std::array<T, k_blas3_kc * k_blas3_nc> tile_buf{};
            for (std::size_t cb = c_begin; cb < c_end; cb += k_blas3_nc)
            {
                const std::size_t cn = std::min(k_blas3_nc, c_end - cb);
                copy_colmajor_block(&a(k, cb), a.col_stride(), tile_buf.data(), bs, bs, cn);

                for (std::size_t pb = 0U; pb < bs; pb += sub_w)
                {
                    const std::size_t pw = std::min(sub_w, bs - pb);
                    std::size_t c = 0U;
                    for (; c + 4U <= cn; c += 4U)
                    {
                        T* const x0 = tile_buf.data() + (c * bs) + pb;
                        T* const x1 = tile_buf.data() + ((c + 1U) * bs) + pb;
                        T* const x2 = tile_buf.data() + ((c + 2U) * bs) + pb;
                        T* const x3 = tile_buf.data() + ((c + 3U) * bs) + pb;
                        for (std::size_t r = 0U; r < pw; ++r)
                        {
                            const T* const u_col = &a(k + pb, k + pb + r);
                            T s0 = x0[r];
                            T s1 = x1[r];
                            T s2 = x2[r];
                            T s3 = x3[r];
                            for (std::size_t q = 0U; q < r; ++q)
                            {
                                const T u_qr = u_col[q];
                                s0 = scalar_fnmadd(u_qr, x0[q], s0);
                                s1 = scalar_fnmadd(u_qr, x1[q], s1);
                                s2 = scalar_fnmadd(u_qr, x2[q], s2);
                                s3 = scalar_fnmadd(u_qr, x3[q], s3);
                            }
                            const T inv_d = T{1} / u_col[r];
                            x0[r] = s0 * inv_d;
                            x1[r] = s1 * inv_d;
                            x2[r] = s2 * inv_d;
                            x3[r] = s3 * inv_d;
                        }
                    }
                    for (; c < cn; ++c)
                    {
                        T* const xc = tile_buf.data() + (c * bs) + pb;
                        for (std::size_t r = 0U; r < pw; ++r)
                        {
                            const T* const u_col = &a(k + pb, k + pb + r);
                            T sc = xc[r];
                            for (std::size_t q = 0U; q < r; ++q)
                            {
                                sc = scalar_fnmadd(u_col[q], xc[q], sc);
                            }
                            xc[r] = sc / u_col[r];
                        }
                    }

                    const std::size_t next_pb = pb + pw;
                    if (next_pb < bs)
                    {
                        const std::size_t rem_r = bs - next_pb;
                        pack_panel_a_transpose(&a(k + pb, k + next_pb), a.col_stride(), rem_r, pw, packed_a, 0U);
                        pack_panel_b_colmajor(tile_buf.data() + pb, bs, pw, cn, packed_b, 0U);
                        gemm_packed_sub(rem_r, cn, pw, packed_a, packed_b, tile_buf.data() + next_pb, bs);
                    }
                }

                copy_colmajor_block(tile_buf.data(), bs, &a(k, cb), a.col_stride(), bs, cn);
            }
        }

        /// @brief Parallel body for three-tier cache-aware SIMD + OpenMP lower Cholesky factorization.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Column-major symmetric matrix view overwritten in lower triangle with `L`.
        /// @param[out] fail_idx Shared output receiving `0` on success or 1-based failing column index.
        /// @param[out] packed_a Per-thread packed A scratch buffer.
        /// @param[out] packed_b Per-thread packed B scratch buffer.
        template <typename T>
        void builtin_cholesky_lower_parallel_body(
            MatrixMut<T> a, std::size_t& fail_idx, T* packed_a, T* packed_b
        ) noexcept
        {
            const std::size_t n = a.rows();
            if (n >= 384U)
            {
                constexpr std::size_t panel_block = k_blas3_kc;
                constexpr std::size_t tail_cutoff = 64U;
                for (std::size_t k = 0U; k < n; k += panel_block)
                {
                    const std::size_t rem = n - k;
                    if (rem <= tail_cutoff)
                    {
#    ifdef _OPENMP
#        pragma omp single
#    endif
                        {
                            fail_idx = factor_subblock_eigen(a, k, rem);
                        }
                        break;
                    }
                    const std::size_t bs = std::min(panel_block, rem);
#    ifdef _OPENMP
#        pragma omp single
#    endif
                    {
                        fail_idx = factor_subblock_eigen(a, k, bs);
                    }
                    if (fail_idx != 0U)
                    {
                        break;
                    }
                    const std::size_t row_start = k + bs;
                    const std::size_t tail = n - row_start;
                    const std::size_t n_strips = (tail + k_blas3_mc - 1U) / k_blas3_mc;
                    const auto n_strips_s = static_cast<std::ptrdiff_t>(n_strips);
#    ifdef _OPENMP
#        pragma omp for schedule(dynamic, 1)
#    endif
                    for (std::ptrdiff_t s = 0; s < n_strips_s; ++s)
                    {
                        const std::size_t r_begin = row_start + (static_cast<std::size_t>(s) * k_blas3_mc);
                        const std::size_t r_end = std::min(r_begin + k_blas3_mc, n);
                        solve_panel_rows_packed(a, k, bs, r_begin, r_end, packed_a, packed_b);
                    }

                    const std::size_t tile = (tail >= 384U) ? k_blas3_mc : 24U;
                    const std::size_t n_blocks = (tail + tile - 1U) / tile;
                    const std::size_t total_tiles = (n_blocks * (n_blocks + 1U)) / 2U;
                    const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
                    std::size_t last_bj = n_blocks;
#    ifdef _OPENMP
#        pragma omp for schedule(dynamic, 1)
#    endif
                    for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                    {
                        apply_cholesky_trailing_tile(
                            a, k, bs, row_start, tail, tile, n_blocks, static_cast<std::size_t>(t_s), last_bj, packed_a,
                            packed_b
                        );
                    }
                }
                return;
            }

            if (n >= 256U)
            {
                constexpr std::size_t tail_cutoff = 64U;
                constexpr std::size_t row_granule = 16U;
#    ifdef _OPENMP
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                const auto nthreads = static_cast<std::size_t>(omp_get_num_threads());
#    endif
                for (std::size_t k = 0U; k < n; k += k_direct_panel_block)
                {
                    const std::size_t rem = n - k;
                    if (rem <= tail_cutoff)
                    {
#    ifdef _OPENMP
#        pragma omp single
#    endif
                        {
                            fail_idx = factor_subblock_eigen(a, k, rem);
                        }
                        break;
                    }
                    const std::size_t bs = std::min(k_direct_panel_block, rem);
#    ifdef _OPENMP
#        pragma omp single
#    endif
                    {
                        fail_idx = factor_subblock_eigen(a, k, bs);
                    }
                    if (fail_idx != 0U)
                    {
                        break;
                    }
                    const std::size_t row_start = k + bs;
                    const std::size_t tail = n - row_start;
#    ifdef _OPENMP
                    const std::size_t n_gran = (tail + row_granule - 1U) / row_granule;
                    const std::size_t chunk_begin =
                        row_start + std::min(tail, ((n_gran * tid) / nthreads) * row_granule);
                    const std::size_t chunk_end =
                        row_start + std::min(tail, ((n_gran * (tid + 1U)) / nthreads) * row_granule);
                    if (chunk_begin < chunk_end)
                    {
                        solve_panel_rows(a, k, bs, chunk_begin, chunk_end);
                    }
#        pragma omp barrier
                    const std::size_t rel_begin = linalg::lower_block_start(tail, tid, nthreads);
                    const std::size_t rel_end = linalg::lower_block_start(tail, tid + 1U, nthreads);
                    rank_k_lower_update(a, k, bs, row_start + rel_begin, row_start + rel_end, n);
#        pragma omp barrier
#    else
                    (void)row_granule;
                    solve_panel_rows(a, k, bs, row_start, n);
                    rank_k_lower_update(a, k, bs, row_start, row_start + tail, n);
#    endif
                }
                return;
            }

#    ifdef _OPENMP
#        pragma omp single
#    endif
            {
                fail_idx = factor_subblock_eigen(a, 0U, n);
            }
        }

        /// @brief BuiltIn three-tier cache-aware SIMD + OpenMP lower Cholesky factorization.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Order of symmetric matrix A.
        /// @param[in,out] a_ptr Pointer to column-major matrix A overwritten with L.
        /// @param[in] lda Leading dimension of A.
        /// @return Zero on success, or 1-based failing column index.
        template <typename T>
        [[nodiscard]] std::size_t builtin_cholesky_lower_impl(std::size_t n, T* a_ptr, std::size_t lda) noexcept
        {
            MatrixMut<T> a(a_ptr, n, n, lda);
            if (n < 256U)
            {
                return factor_subblock_eigen(a, 0U, n);
            }
            std::size_t fail_idx = 0U;
#    ifdef _OPENMP
#        pragma omp parallel if (linalg::openmp_max_threads() > 1U) shared(a, fail_idx)
#    endif
            {
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                builtin_cholesky_lower_parallel_body(a, fail_idx, packed_a.data(), packed_b.data());
            }
            return fail_idx;
        }

#    ifdef CXXGPR_HAS_BLAS_BUILTIN

        /// @brief Smallest RHS batch handled by the packed forward solver.
        constexpr std::size_t k_min_packed_rhs = 6U;

        /// @brief Solves `L * X = B` across RHS columns `[col_begin, col_end)` via blocked SIMD updates.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] l Square lower Cholesky factor view.
        /// @param[in,out] rhs Right-hand side matrix view updated in place.
        /// @param[in] col_begin Inclusive start column index.
        /// @param[in] col_end Exclusive end column index.
        template <typename T>
        void solve_lower_cols(MatrixRef<T> l, MatrixMut<T> rhs, std::size_t col_begin, std::size_t col_end) noexcept
        {
            const std::size_t n = l.rows();
            if (n >= 64U && (col_end - col_begin) >= k_min_packed_rhs)
            {
                solve_lower_block_packed(l, rhs, 0U, col_begin, col_end);
                return;
            }
            constexpr std::size_t k_block = 32U;
            constexpr std::size_t row_tile = 256U;
            std::array<const T*, k_block> l_ptrs{};
            std::array<T, k_block> v0_arr{};
            std::array<T, k_block> v1_arr{};
            std::array<T, k_block> v2_arr{};
            std::array<T, k_block> v3_arr{};

            std::size_t c = col_begin;
            for (; c + 4U <= col_end; c += 4U)
            {
                T* const x0 = rhs.col(c).data();
                T* const x1 = rhs.col(c + 1U).data();
                T* const x2 = rhs.col(c + 2U).data();
                T* const x3 = rhs.col(c + 3U).data();

                for (std::size_t kb = 0U; kb < n; kb += k_block)
                {
                    const std::size_t ke = std::min(kb + k_block, n);
                    const std::size_t bs = ke - kb;
                    for (std::size_t p = 0U; p < bs; ++p)
                    {
                        const std::size_t k = kb + p;
                        const T* const lk = l.col(k).data();
                        const T lkk = lk[k];
                        const T v0p = x0[k] / lkk;
                        const T v1p = x1[k] / lkk;
                        const T v2p = x2[k] / lkk;
                        const T v3p = x3[k] / lkk;
                        x0[k] = v0p;
                        x1[k] = v1p;
                        x2[k] = v2p;
                        x3[k] = v3p;
                        l_ptrs[p] = lk;
                        v0_arr[p] = v0p;
                        v1_arr[p] = v1p;
                        v2_arr[p] = v2p;
                        v3_arr[p] = v3p;
                        for (std::size_t r = k + 1U; r < ke; ++r)
                        {
                            const T lrk = lk[r];
                            x0[r] = scalar_fnmadd(lrk, v0p, x0[r]);
                            x1[r] = scalar_fnmadd(lrk, v1p, x1[r]);
                            x2[r] = scalar_fnmadd(lrk, v2p, x2[r]);
                            x3[r] = scalar_fnmadd(lrk, v3p, x3[r]);
                        }
                    }
                    if (ke < n)
                    {
                        for (std::size_t r_start = ke; r_start < n; r_start += row_tile)
                        {
                            const std::size_t r_stop = std::min(r_start + row_tile, n);
                            rank_k_update_4cols_simd(
                                x0, x1, x2, x3, l_ptrs.data(), bs, v0_arr.data(), v1_arr.data(), v2_arr.data(),
                                v3_arr.data(), r_start, r_stop
                            );
                        }
                    }
                }
            }

            const std::size_t single_panel = (n <= 1024U) ? 8U : k_block;
            for (; c < col_end; ++c)
            {
                T* const xc = rhs.col(c).data();
                for (std::size_t kb = 0U; kb < n; kb += single_panel)
                {
                    const std::size_t ke = std::min(kb + single_panel, n);
                    const std::size_t bs = ke - kb;
                    for (std::size_t p = 0U; p < bs; ++p)
                    {
                        const std::size_t k = kb + p;
                        const T* const lk = l.col(k).data();
                        const T v0p = xc[k] / lk[k];
                        xc[k] = v0p;
                        l_ptrs[p] = lk;
                        v0_arr[p] = v0p;
                        for (std::size_t r = k + 1U; r < ke; ++r)
                        {
                            xc[r] = scalar_fnmadd(lk[r], v0p, xc[r]);
                        }
                    }
                    if (ke < n)
                    {
                        for (std::size_t r_start = ke; r_start < n; r_start += row_tile)
                        {
                            const std::size_t r_stop = std::min(r_start + row_tile, n);
                            rank_k_update_1col_simd(xc, l_ptrs.data(), bs, v0_arr.data(), r_start, r_stop);
                        }
                    }
                }
            }
        }

        /// @brief Resolves one 4-row backward-substitution step given precomputed tail dot products.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] x Destination solution column pointer.
        /// @param[in] l0 Column `i0` of L.
        /// @param[in] l1 Column `i0 + 1` of L.
        /// @param[in] l2 Column `i0 + 2` of L.
        /// @param[in] l3 Column `i0 + 3` of L.
        /// @param[in] i0 Starting row index.
        /// @param[in] d0 Precomputed tail dot for `i0`.
        /// @param[in] d1 Precomputed tail dot for `i0 + 1`.
        /// @param[in] d2 Precomputed tail dot for `i0 + 2`.
        /// @param[in] d3 Precomputed tail dot for `i0 + 3`.
        template <typename T>
        inline void finish_backward_4rows(
            T* x, const T* l0, const T* l1, const T* l2, const T* l3, std::size_t i0, T d0, T d1, T d2, T d3
        ) noexcept
        {
            const std::size_t i1 = i0 + 1U;
            const std::size_t i2 = i0 + 2U;
            const std::size_t i3 = i0 + 3U;

            const T s3 = (x[i3] - d3) / l3[i3];
            x[i3] = s3;

            const T a2 = scalar_fmadd(l2[i3], s3, d2);
            const T s2 = (x[i2] - a2) / l2[i2];
            x[i2] = s2;

            const T a1 = scalar_fmadd(l1[i2], s2, scalar_fmadd(l1[i3], s3, d1));
            const T s1 = (x[i1] - a1) / l1[i1];
            x[i1] = s1;

            const T a0 = scalar_fmadd(l0[i1], s1, scalar_fmadd(l0[i2], s2, scalar_fmadd(l0[i3], s3, d0)));
            x[i0] = (x[i0] - a0) / l0[i0];
        }

        /// @brief Solves `L^T * X = B` across RHS columns `[col_begin, col_end)` via deterministic SIMD dots.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] l Square lower Cholesky factor view.
        /// @param[in,out] rhs Right-hand side matrix view updated in place.
        /// @param[in] col_begin Inclusive start column index.
        /// @param[in] col_end Exclusive end column index.
        template <typename T>
        void solve_lower_transpose_cols(
            MatrixRef<T> l, MatrixMut<T> rhs, std::size_t col_begin, std::size_t col_end
        ) noexcept
        {
            const std::size_t n = l.rows();
            std::size_t rem = n;
            while (rem >= 4U)
            {
                const std::size_t i0 = rem - 4U;
                const std::size_t i1 = rem - 3U;
                const std::size_t i2 = rem - 2U;
                const std::size_t i3 = rem - 1U;
                const std::size_t tail_start = rem;
                const std::size_t tail_len = n - tail_start;
                const T* const l0 = l.col(i0).data();
                const T* const l1 = l.col(i1).data();
                const T* const l2 = l.col(i2).data();
                const T* const l3 = l.col(i3).data();
                std::size_t c = col_begin;
                for (; c + 2U <= col_end; c += 2U)
                {
                    T* const x0 = rhs.col(c).data();
                    T* const x1 = rhs.col(c + 1U).data();
                    std::array<std::array<T, 2>, 4> dots{};
                    if (tail_len > 0U)
                    {
                        dot_4x2_simd(
                            l0 + tail_start, l1 + tail_start, l2 + tail_start, l3 + tail_start, x0 + tail_start,
                            x1 + tail_start, tail_len, dots
                        );
                    }
                    finish_backward_4rows(x0, l0, l1, l2, l3, i0, dots[0][0], dots[1][0], dots[2][0], dots[3][0]);
                    finish_backward_4rows(x1, l0, l1, l2, l3, i0, dots[0][1], dots[1][1], dots[2][1], dots[3][1]);
                }
                if (c < col_end)
                {
                    T* const xc = rhs.col(c).data();
                    std::array<T, 4> dots{};
                    if (tail_len > 0U)
                    {
                        dot_4x1_simd(
                            l0 + tail_start, l1 + tail_start, l2 + tail_start, l3 + tail_start, xc + tail_start,
                            tail_len, dots
                        );
                    }
                    finish_backward_4rows(xc, l0, l1, l2, l3, i0, dots[0], dots[1], dots[2], dots[3]);
                }
                rem -= 4U;
            }
            while (rem > 0U)
            {
                --rem;
                const T* const li = l.col(rem).data();
                const std::size_t start = rem + 1U;
                for (std::size_t c = col_begin; c < col_end; ++c)
                {
                    T* const xc = rhs.col(c).data();
                    const T acc = dot_1x1_simd(li + start, xc + start, n - start);
                    xc[rem] = (xc[rem] - acc) / li[rem];
                }
            }
        }

        /// @brief Selects deterministic dynamic strip grouping factor (1, 2, or 3) from strip count only.
        /// @param[in] n_strips Total strip count in the tiled operation.
        /// @return Number of adjacent strips grouped per OpenMP task.
        [[nodiscard]] constexpr std::size_t select_strip_group(std::size_t n_strips) noexcept
        {
            if (n_strips >= 12U)
            {
                return 3U;
            }
            if (n_strips >= 8U)
            {
                return 2U;
            }
            return 1U;
        }

        /// @brief Selects a deterministic TRMM strip width scaled to matrix dimension.
        /// @param[in] dim Active outer dimension.
        /// @param[in] full_step Full microkernel tile dimension used for large matrices.
        /// @param[in] small_step Strip width used when `dim` is below 48.
        /// @return Selected strip width independent of active thread count.
        [[nodiscard]] constexpr std::size_t select_trmm_panel_step(
            std::size_t dim, std::size_t full_step, std::size_t small_step
        ) noexcept
        {
            if (dim >= 192U)
            {
                return full_step;
            }
            if (dim >= 48U)
            {
                return 24U;
            }
            return small_step;
        }

        /// @brief Selects outer block size for BuiltIn RFP inversion and `W` contraction.
        /// @param[in] dim Block dimension (`n1` or `k`).
        /// @return Outer block size bounded by 48..192 regardless of thread count.
        [[nodiscard]] constexpr std::size_t select_rfp_outer_block(std::size_t dim) noexcept
        {
            if (dim >= 768U)
            {
                return 192U;
            }
            if (dim >= 256U)
            {
                return 96U;
            }
            return k_blas3_mc;
        }

        /// @brief Parallel strip-grouped body for right-side lower TRSM `X * op(L) = alpha * B`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for L.
        /// @param[in] unit_diag Unit diagonal assumption for L.
        /// @param[in] m Rows of B.
        /// @param[in] n Columns of B.
        /// @param[in] alpha Multiplier for B.
        /// @param[in] a Pointer to L.
        /// @param[in] lda Leading dimension of L.
        /// @param[in,out] b Pointer to B overwritten with solution.
        /// @param[in] ldb Leading dimension of B.
        /// @param[out] packed_a_arr Per-thread packed A scratch buffer holding at least `3 * k_blas3_pack_a_cap<T>`
        /// scalars.
        /// @param[out] packed_b Per-thread packed B scratch buffer.
        template <typename T>
        void builtin_trsm_lower_right_parallel_body(
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb,
            T* packed_a_arr,
            T* packed_b
        ) noexcept
        {
            if (alpha == T{0})
            {
                const auto n_s = static_cast<std::ptrdiff_t>(n);
#        ifdef _OPENMP
#            pragma omp for schedule(static)
#        endif
                for (std::ptrdiff_t col_s = 0; col_s < n_s; ++col_s)
                {
                    std::fill_n(b + (static_cast<std::size_t>(col_s) * ldb), m, T{0});
                }
                return;
            }
            constexpr std::size_t sub_w = 16U;
            const std::size_t row_strip = k_blas3_mc;
            const std::size_t col_step = k_blas3_kc;
            const std::size_t n_strips = (m + row_strip - 1U) / row_strip;
            const std::size_t group = select_strip_group(n_strips);
            const std::size_t n_groups = (n_strips + group - 1U) / group;
            const auto n_groups_s = static_cast<std::ptrdiff_t>(n_groups);
            alignas(64) std::array<T, k_blas3_mc * k_blas3_kc> tile_buf{};
            std::array<const T*, sub_w> p_ptrs{};
            std::array<T, sub_w> coeffs{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
            for (std::ptrdiff_t g_idx_s = 0; g_idx_s < n_groups_s; ++g_idx_s)
            {
                const std::size_t s_begin = static_cast<std::size_t>(g_idx_s) * group;
                const std::size_t g_cnt = std::min(group, n_strips - s_begin);
                if (alpha != T{1})
                {
                    for (std::size_t g = 0U; g < g_cnt; ++g)
                    {
                        const std::size_t ib = (s_begin + g) * row_strip;
                        const std::size_t rm = std::min(row_strip, m - ib);
                        for (std::size_t c = 0U; c < n; ++c)
                        {
                            scale_in_place_simd(b + (c * ldb) + ib, rm, alpha);
                        }
                    }
                }
                if (trans_a)
                {
                    // Solve X * L^T = B (forward over column panels of B and rows of L).
                    for (std::size_t kb = 0U; kb < n; kb += col_step)
                    {
                        const std::size_t bs = std::min(col_step, n - kb);
                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t ib = (s_begin + g) * row_strip;
                            const std::size_t rm = std::min(row_strip, m - ib);
                            T* const pa = packed_a_arr + (g * k_blas3_pack_a_cap<T>);
                            copy_colmajor_block(b + (kb * ldb) + ib, ldb, tile_buf.data(), rm, rm, bs);

                            for (std::size_t sb = 0U; sb < bs; sb += sub_w)
                            {
                                const std::size_t sw = std::min(sub_w, bs - sb);
                                for (std::size_t p = 0U; p < sw; ++p)
                                {
                                    const std::size_t j = kb + sb + p;
                                    T* const xj = tile_buf.data() + ((sb + p) * rm);
                                    for (std::size_t q = 0U; q < p; ++q)
                                    {
                                        p_ptrs[q] = tile_buf.data() + ((sb + q) * rm);
                                        coeffs[q] = a[((kb + sb + q) * lda) + j];
                                    }
                                    if (p > 0U)
                                    {
                                        rank_k_update_1col_simd(xj, p_ptrs.data(), p, coeffs.data(), 0U, rm);
                                    }
                                    if (!unit_diag)
                                    {
                                        scale_in_place_simd(xj, rm, T{1} / a[(j * lda) + j]);
                                    }
                                }
                                const std::size_t next_sb = sb + sw;
                                if (next_sb < bs)
                                {
                                    const std::size_t rem_c = bs - next_sb;
                                    pack_panel_a_colmajor(tile_buf.data() + (sb * rm), rm, rm, sw, pa);
                                    pack_panel_b_colmajor_t(
                                        a + ((kb + sb) * lda) + (kb + next_sb), lda, sw, rem_c, packed_b
                                    );
                                    gemm_packed_sub(rm, rem_c, sw, pa, packed_b, tile_buf.data() + (next_sb * rm), rm);
                                }
                            }

                            copy_colmajor_block(tile_buf.data(), rm, b + (kb * ldb) + ib, ldb, rm, bs);
                            if (kb + bs < n)
                            {
                                pack_panel_a_colmajor(tile_buf.data(), rm, rm, bs, pa);
                            }
                        }
                        if (kb + bs < n)
                        {
                            for (std::size_t cb = kb + bs; cb < n; cb += k_blas3_nc)
                            {
                                const std::size_t cn = std::min(k_blas3_nc, n - cb);
                                pack_panel_b_colmajor_t(a + (kb * lda) + cb, lda, bs, cn, packed_b);
                                for (std::size_t g = 0U; g < g_cnt; ++g)
                                {
                                    const std::size_t ib = (s_begin + g) * row_strip;
                                    const std::size_t rm = std::min(row_strip, m - ib);
                                    T* const pa = packed_a_arr + (g * k_blas3_pack_a_cap<T>);
                                    gemm_packed_sub(rm, cn, bs, pa, packed_b, b + (cb * ldb) + ib, ldb);
                                }
                            }
                        }
                    }
                }
                else
                {
                    // Solve X * L = B (backward over column panels of B).
                    const std::size_t n_panels = (n + col_step - 1U) / col_step;
                    for (std::size_t pb = n_panels; pb > 0U; --pb)
                    {
                        const std::size_t kb = (pb - 1U) * col_step;
                        const std::size_t bs = std::min(col_step, n - kb);
                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t ib = (s_begin + g) * row_strip;
                            const std::size_t rm = std::min(row_strip, m - ib);
                            T* const pa = packed_a_arr + (g * k_blas3_pack_a_cap<T>);
                            copy_colmajor_block(b + (kb * ldb) + ib, ldb, tile_buf.data(), rm, rm, bs);

                            const std::size_t n_sub = (bs + sub_w - 1U) / sub_w;
                            for (std::size_t sp = n_sub; sp > 0U; --sp)
                            {
                                const std::size_t sb = (sp - 1U) * sub_w;
                                const std::size_t sw = std::min(sub_w, bs - sb);
                                for (std::size_t pp = sw; pp > 0U; --pp)
                                {
                                    const std::size_t p = pp - 1U;
                                    const std::size_t j = kb + sb + p;
                                    T* const xj = tile_buf.data() + ((sb + p) * rm);
                                    const std::size_t n_terms = sw - (p + 1U);
                                    for (std::size_t q = 0U; q < n_terms; ++q)
                                    {
                                        p_ptrs[q] = tile_buf.data() + ((sb + p + 1U + q) * rm);
                                        coeffs[q] = a[(j * lda) + (kb + sb + p + 1U + q)];
                                    }
                                    if (n_terms > 0U)
                                    {
                                        rank_k_update_1col_simd(xj, p_ptrs.data(), n_terms, coeffs.data(), 0U, rm);
                                    }
                                    if (!unit_diag)
                                    {
                                        scale_in_place_simd(xj, rm, T{1} / a[(j * lda) + j]);
                                    }
                                }
                                if (sb > 0U)
                                {
                                    pack_panel_a_colmajor(tile_buf.data() + (sb * rm), rm, rm, sw, pa);
                                    pack_panel_b_colmajor(a + (kb * lda) + (kb + sb), lda, sw, sb, packed_b, 0U);
                                    gemm_packed_sub(rm, sb, sw, pa, packed_b, tile_buf.data(), rm);
                                }
                            }

                            copy_colmajor_block(tile_buf.data(), rm, b + (kb * ldb) + ib, ldb, rm, bs);
                            if (kb > 0U)
                            {
                                pack_panel_a_colmajor(tile_buf.data(), rm, rm, bs, pa);
                            }
                        }
                        if (kb > 0U)
                        {
                            for (std::size_t cb = 0U; cb < kb; cb += k_blas3_nc)
                            {
                                const std::size_t cn = std::min(k_blas3_nc, kb - cb);
                                pack_panel_b_colmajor(a + (cb * lda) + kb, lda, bs, cn, packed_b, 0U);
                                for (std::size_t g = 0U; g < g_cnt; ++g)
                                {
                                    const std::size_t ib = (s_begin + g) * row_strip;
                                    const std::size_t rm = std::min(row_strip, m - ib);
                                    T* const pa = packed_a_arr + (g * k_blas3_pack_a_cap<T>);
                                    gemm_packed_sub(rm, cn, bs, pa, packed_b, b + (cb * ldb) + ib, ldb);
                                }
                            }
                        }
                    }
                }
            }
        }

        /// @brief BuiltIn strip-grouped SIMD + OpenMP implementation of right-side lower TRSM `X * op(L) = alpha * B`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for L.
        /// @param[in] unit_diag Unit diagonal assumption for L.
        /// @param[in] m Rows of B.
        /// @param[in] n Columns of B.
        /// @param[in] alpha Multiplier for B.
        /// @param[in] a Pointer to L.
        /// @param[in] lda Leading dimension of L.
        /// @param[in,out] b Pointer to B overwritten with solution.
        /// @param[in] ldb Leading dimension of B.
        template <typename T>
        void builtin_trsm_lower_right_impl(
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb
        ) noexcept
        {
            if (alpha == T{0})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    std::fill_n(b + (col * ldb), m, T{0});
                }
                return;
            }
            const double flops = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(n);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && m >= 32U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, 3U * k_blas3_pack_a_cap<T>> packed_a_arr{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                builtin_trsm_lower_right_parallel_body(
                    trans_a, unit_diag, m, n, alpha, a, lda, b, ldb, packed_a_arr.data(), packed_b.data()
                );
            }
            (void)flops;
        }

        /// @brief BuiltIn SIMD + OpenMP implementation of `blas_trsm_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] right_side Solves X * op(L) = alpha * B if true, else op(L) * X = alpha * B.
        /// @param[in] trans_a Transpose flag for L.
        /// @param[in] unit_diag Unit diagonal assumption for L.
        /// @param[in] m Rows of B.
        /// @param[in] n Columns of B.
        /// @param[in] alpha Multiplier for B.
        /// @param[in] a Pointer to L.
        /// @param[in] lda Leading dimension of L.
        /// @param[in,out] b Pointer to B overwritten with solution.
        /// @param[in] ldb Leading dimension of B.
        template <typename T>
        void builtin_trsm_lower_impl(
            bool right_side,
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb
        ) noexcept
        {
            if (right_side)
            {
                builtin_trsm_lower_right_impl(trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
                return;
            }
            if (unit_diag)
            {
                eigen_trsm_lower_impl(right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
                return;
            }

            if (alpha != T{1})
            {
                ColMap<T> b_mat(
                    b, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                    Eigen::OuterStride<>(static_cast<Eigen::Index>(ldb))
                );
                b_mat *= alpha;
            }

            const MatrixRef<T> l(a, m, m, lda);
            MatrixMut<T> rhs(b, m, n, ldb);
            const double approx_flops = static_cast<double>(m) * static_cast<double>(m) * static_cast<double>(n);

            if (!trans_a)
            {
#        ifdef _OPENMP
                if (n >= 8U && approx_flops >= 4194304.0)
                {
                    if (n > 24U && linalg::openmp_max_threads() == 1U)
                    {
                        constexpr std::size_t strip = k_blas3_nc;
                        const std::size_t tail = n % strip;
                        const std::size_t packed_end = (tail < k_min_packed_rhs) ? n - tail : n;
                        solve_lower_cols(l, rhs, 0U, packed_end);
                        if (packed_end < n)
                        {
                            solve_lower_cols(l, rhs, packed_end, n);
                        }
                        return;
                    }
                    std::size_t col_block = 4U;
                    if (n >= 512U)
                    {
                        col_block = 24U;
                    }
                    else if (n >= 192U)
                    {
                        col_block = 12U;
                    }
                    const std::size_t n_blocks = (n + col_block - 1U) / col_block;
                    const auto n_blocks_s = static_cast<std::ptrdiff_t>(n_blocks);
#            pragma omp parallel for schedule(dynamic, 1) if (linalg::openmp_max_threads() > 1U)
                    for (std::ptrdiff_t blk = 0; blk < n_blocks_s; ++blk)
                    {
                        const std::size_t col_begin = static_cast<std::size_t>(blk) * col_block;
                        const std::size_t col_end = std::min(col_begin + col_block, n);
                        solve_lower_cols(l, rhs, col_begin, col_end);
                    }
                    return;
                }
#        else
                (void)approx_flops;
#        endif
                solve_lower_cols(l, rhs, 0U, n);
                return;
            }

#        ifdef _OPENMP
            if (n >= 4U && linalg::openmp_max_threads() > 1U && approx_flops >= 4194304.0)
            {
                const std::size_t small_block = (n <= 12U) ? 2U : 4U;
                const std::size_t col_block = (n >= 64U) ? 16U : small_block;
                const std::size_t n_blocks = (n + col_block - 1U) / col_block;
                const auto n_blocks_s = static_cast<std::ptrdiff_t>(n_blocks);
#            pragma omp parallel for schedule(dynamic, 1)
                for (std::ptrdiff_t blk = 0; blk < n_blocks_s; ++blk)
                {
                    const std::size_t col_begin = static_cast<std::size_t>(blk) * col_block;
                    const std::size_t col_end = std::min(col_begin + col_block, n);
                    solve_lower_transpose_cols(l, rhs, col_begin, col_end);
                }
                return;
            }
#        endif
            solve_lower_transpose_cols(l, rhs, 0U, n);
        }

        /// @brief Parallel body for direct `C (+/-)= op(A) * op(A)^T` in-place SYRK with panel reuse.
        /// @details Assumes invocation inside an active OpenMP parallel team (or serial when OpenMP is off).
        /// Accumulates directly into target triangle of `C` across ascending `kb` strips without temporary `c_tile`
        /// copy-back.
        /// @tparam Upper True to update upper triangle; false to update lower triangle.
        /// @tparam Add True for `C += op(A) * op(A)^T`; false for `C -= op(A) * op(A)^T`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a True to form `A^T * A`, else `A * A^T`.
        /// @param[in] n Order of `C`.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] a Pointer to matrix `A`.
        /// @param[in] lda Leading dimension of `A`.
        /// @param[in,out] c Pointer to symmetric target matrix `C`.
        /// @param[in] ldc Leading dimension of `C`.
        /// @param[out] packed_a Per-thread packed A scratch buffer.
        /// @param[out] packed_b Per-thread packed B scratch buffer.
        template <bool Upper, bool Add, typename T>
        void builtin_syrk_direct_parallel_body(
            bool trans_a,
            std::size_t n,
            std::size_t k,
            const T* a,
            std::size_t lda,
            T* c,
            std::size_t ldc,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            constexpr std::size_t k_syrk_group = 3U;
            const std::size_t tile = (n >= 256U) ? k_blas3_mc : 24U;
            const std::size_t n_blocks = (n + tile - 1U) / tile;
            std::size_t total_groups = 0U;
            for (std::size_t b = 0U; b < n_blocks; ++b)
            {
                const std::size_t rem_blocks = n_blocks - b;
                total_groups += (rem_blocks + k_syrk_group - 1U) / k_syrk_group;
            }
            const auto total_groups_s = static_cast<std::ptrdiff_t>(total_groups);
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
            for (std::ptrdiff_t g_s = 0; g_s < total_groups_s; ++g_s)
            {
                auto rem_g = static_cast<std::size_t>(g_s);
                std::size_t b = 0U;
                for (; b < n_blocks; ++b)
                {
                    const std::size_t groups_b = ((n_blocks - b) + k_syrk_group - 1U) / k_syrk_group;
                    if (rem_g < groups_b)
                    {
                        break;
                    }
                    rem_g -= groups_b;
                }
                const std::size_t v_begin = b + (rem_g * k_syrk_group);
                const std::size_t v_end = std::min(v_begin + k_syrk_group, n_blocks);
                const std::size_t b_off = b * tile;
                const std::size_t b_dim = std::min(tile, n - b_off);

                for (std::size_t kb = 0U; kb < k; kb += k_blas3_kc)
                {
                    const std::size_t bs = std::min(k_blas3_kc, k - kb);
                    if constexpr (Upper)
                    {
                        if (trans_a)
                        {
                            pack_panel_a_transpose(a + (b_off * lda) + kb, lda, b_dim, bs, packed_a, 0U);
                        }
                        else
                        {
                            pack_panel_a_colmajor(a + (kb * lda) + b_off, lda, b_dim, bs, packed_a);
                        }
                    }
                    else
                    {
                        if (trans_a)
                        {
                            pack_panel_b_colmajor(a + (b_off * lda) + kb, lda, bs, b_dim, packed_b, 0U);
                        }
                        else
                        {
                            pack_panel_b_colmajor_t(a + (kb * lda) + b_off, lda, bs, b_dim, packed_b);
                        }
                    }

                    for (std::size_t v = v_begin; v < v_end; ++v)
                    {
                        const std::size_t v_off = v * tile;
                        const std::size_t v_dim = std::min(tile, n - v_off);
                        const std::size_t bi = Upper ? b : v;
                        const std::size_t bj = Upper ? v : b;
                        const std::size_t ib = Upper ? b_off : v_off;
                        const std::size_t jb = Upper ? v_off : b_off;
                        const std::size_t rm = Upper ? b_dim : v_dim;
                        const std::size_t cn = Upper ? v_dim : b_dim;
                        if constexpr (Upper)
                        {
                            if (trans_a)
                            {
                                pack_panel_b_colmajor(a + (jb * lda) + kb, lda, bs, cn, packed_b, 0U);
                            }
                            else
                            {
                                pack_panel_b_colmajor_t(a + (kb * lda) + jb, lda, bs, cn, packed_b);
                            }
                        }
                        else
                        {
                            if (trans_a)
                            {
                                pack_panel_a_transpose(a + (ib * lda) + kb, lda, rm, bs, packed_a, 0U);
                            }
                            else
                            {
                                pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a);
                            }
                        }
                        T* const dst = c + (jb * ldc) + ib;
                        if (bi == bj)
                        {
                            if constexpr (Upper)
                            {
                                if constexpr (Add)
                                {
                                    syrk_packed_upper_diag_add(rm, bs, packed_a, packed_b, dst, ldc);
                                }
                                else
                                {
                                    syrk_packed_upper_diag_sub(rm, bs, packed_a, packed_b, dst, ldc);
                                }
                            }
                            else
                            {
                                if constexpr (Add)
                                {
                                    syrk_packed_lower_diag_add(rm, bs, packed_a, packed_b, dst, ldc);
                                }
                                else
                                {
                                    syrk_packed_lower_diag_sub(rm, bs, packed_a, packed_b, dst, ldc);
                                }
                            }
                        }
                        else if constexpr (Add)
                        {
                            gemm_packed_add(rm, cn, bs, packed_a, packed_b, dst, ldc);
                        }
                        else
                        {
                            gemm_packed_sub(rm, cn, bs, packed_a, packed_b, dst, ldc);
                        }
                    }
                }
            }
        }

        /// @brief BuiltIn cache-packed OpenMP SIMD implementation of `blas_syrk_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a If true computes A^T * A, else A * A^T.
        /// @param[in] n Order of C.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Multiplier for rank-k term.
        /// @param[in] a Pointer to matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] beta Multiplier for existing C.
        /// @param[in,out] c Lower-triangular matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void builtin_syrk_lower_impl(
            bool trans_a,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* a,
            std::size_t lda,
            T beta,
            T* c,
            std::size_t ldc
        ) noexcept
        {
            if (k == 0U || alpha == T{0})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    T* const c_col = c + (col * ldc);
                    if (beta == T{0})
                    {
                        std::fill(c_col + col, c_col + n, T{0});
                    }
                    else if (beta != T{1})
                    {
                        for (std::size_t row = col; row < n; ++row)
                        {
                            c_col[row] *= beta;
                        }
                    }
                }
                return;
            }

            const double flops = static_cast<double>(k) * static_cast<double>(n) * static_cast<double>(n);
            if (beta == T{1} && (alpha == T{-1} || alpha == T{1}))
            {
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && flops >= 262144.0)
#        endif
                {
                    alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                    alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                    if (alpha == T{1})
                    {
                        builtin_syrk_direct_parallel_body<false, true>(
                            trans_a, n, k, a, lda, c, ldc, packed_a.data(), packed_b.data()
                        );
                    }
                    else
                    {
                        builtin_syrk_direct_parallel_body<false, false>(
                            trans_a, n, k, a, lda, c, ldc, packed_a.data(), packed_b.data()
                        );
                    }
                }
                (void)flops;
                return;
            }

            const std::size_t tile = (n >= 256U) ? k_blas3_mc : 24U;
            const std::size_t n_blocks = (n + tile - 1U) / tile;
            const std::size_t total_tiles = (n_blocks * (n_blocks + 1U)) / 2U;
            const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, k_blas3_mc * k_blas3_nc> c_tile{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                {
                    const auto coords = lower_tile_coords(static_cast<std::size_t>(t_s), n_blocks);
                    const std::size_t bi = coords.row_block;
                    const std::size_t bj = coords.col_block;
                    const std::size_t ib = bi * tile;
                    const std::size_t jb = bj * tile;
                    const std::size_t rm = std::min(tile, n - ib);
                    const std::size_t cn = std::min(tile, n - jb);
                    std::fill_n(c_tile.data(), rm * cn, T{0});

                    for (std::size_t kb = 0U; kb < k; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, k - kb);
                        if (trans_a)
                        {
                            pack_panel_a_transpose(a + (ib * lda) + kb, lda, rm, bs, packed_a.data(), 0U);
                            pack_panel_b_colmajor(a + (jb * lda) + kb, lda, bs, cn, packed_b.data(), 0U);
                        }
                        else
                        {
                            pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a.data());
                            pack_panel_b_colmajor_t(a + (kb * lda) + jb, lda, bs, cn, packed_b.data());
                        }
                        gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), c_tile.data(), rm);
                    }

                    for (std::size_t col_off = 0U; col_off < cn; ++col_off)
                    {
                        const std::size_t col = jb + col_off;
                        const std::size_t r_start = (bi == bj) ? col_off : 0U;
                        const T* const tile_col = c_tile.data() + (col_off * rm);
                        T* const dst_col = c + (col * ldc);
                        if (beta == T{0})
                        {
                            for (std::size_t r = r_start; r < rm; ++r)
                            {
                                dst_col[ib + r] = alpha * tile_col[r];
                            }
                        }
                        else if (beta == T{1})
                        {
                            for (std::size_t r = r_start; r < rm; ++r)
                            {
                                dst_col[ib + r] = scalar_fmadd(alpha, tile_col[r], dst_col[ib + r]);
                            }
                        }
                        else
                        {
                            for (std::size_t r = r_start; r < rm; ++r)
                            {
                                dst_col[ib + r] = scalar_fmadd(alpha, tile_col[r], beta * dst_col[ib + r]);
                            }
                        }
                    }
                }
            }
            (void)flops;
        }

        /// @brief BuiltIn cache-packed OpenMP SIMD implementation of `blas_gemm`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for A.
        /// @param[in] trans_b Transpose flag for B.
        /// @param[in] m Rows of op(A) and C.
        /// @param[in] n Columns of op(B) and C.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Multiplier for product.
        /// @param[in] a Column-major matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] b Column-major matrix B.
        /// @param[in] ldb Leading dimension of B.
        /// @param[in] beta Multiplier for C.
        /// @param[in,out] c Column-major output matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void builtin_gemm_impl(
            bool trans_a,
            bool trans_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* a,
            std::size_t lda,
            const T* b,
            std::size_t ldb,
            T beta,
            T* c,
            std::size_t ldc
        ) noexcept
        {
            if (k == 0U || alpha == T{0})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    T* const c_col = c + (col * ldc);
                    if (beta == T{0})
                    {
                        std::fill_n(c_col, m, T{0});
                    }
                    else if (beta != T{1})
                    {
                        for (std::size_t row = 0U; row < m; ++row)
                        {
                            c_col[row] *= beta;
                        }
                    }
                }
                return;
            }

            const std::size_t tile_m = k_blas3_mc;
            const std::size_t tile_n = k_blas3_nc;
            const std::size_t n_bi = (m + tile_m - 1U) / tile_m;
            const std::size_t n_bj = (n + tile_n - 1U) / tile_n;
            const std::size_t total_tiles = n_bi * n_bj;
            const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
            const double flops = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, k_blas3_mc * k_blas3_nc> c_tile{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                {
                    const auto t = static_cast<std::size_t>(t_s);
                    const std::size_t bi = t % n_bi;
                    const std::size_t bj = t / n_bi;
                    const std::size_t ib = bi * tile_m;
                    const std::size_t jb = bj * tile_n;
                    const std::size_t rm = std::min(tile_m, m - ib);
                    const std::size_t cn = std::min(tile_n, n - jb);
                    std::fill_n(c_tile.data(), rm * cn, T{0});

                    for (std::size_t kb = 0U; kb < k; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, k - kb);
                        if (trans_a)
                        {
                            pack_panel_a_transpose(a + (ib * lda) + kb, lda, rm, bs, packed_a.data(), 0U);
                        }
                        else
                        {
                            pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a.data());
                        }
                        if (trans_b)
                        {
                            pack_panel_b_colmajor_t(b + (kb * ldb) + jb, ldb, bs, cn, packed_b.data());
                        }
                        else
                        {
                            pack_panel_b_colmajor(b + (jb * ldb) + kb, ldb, bs, cn, packed_b.data(), 0U);
                        }
                        gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), c_tile.data(), rm);
                    }

                    for (std::size_t col_off = 0U; col_off < cn; ++col_off)
                    {
                        const std::size_t col = jb + col_off;
                        const T* const tile_col = c_tile.data() + (col_off * rm);
                        T* const dst_col = c + (col * ldc) + ib;
                        if (beta == T{0})
                        {
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                dst_col[r] = alpha * tile_col[r];
                            }
                        }
                        else if (beta == T{1})
                        {
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                dst_col[r] = scalar_fmadd(alpha, tile_col[r], dst_col[r]);
                            }
                        }
                        else
                        {
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                dst_col[r] = scalar_fmadd(alpha, tile_col[r], beta * dst_col[r]);
                            }
                        }
                    }
                }
            }
            (void)flops;
        }

        /// @brief BuiltIn cache-packed OpenMP SIMD implementation of `blas_trsm_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] right_side Solves X * op(U) = alpha * B if true, else op(U) * X = alpha * B.
        /// @param[in] trans_a Transpose flag for U.
        /// @param[in] unit_diag Unit diagonal assumption for U.
        /// @param[in] m Rows of B.
        /// @param[in] n Columns of B.
        /// @param[in] alpha Multiplier for B.
        /// @param[in] a Pointer to upper-triangular U.
        /// @param[in] lda Leading dimension of U.
        /// @param[in,out] b Pointer to B overwritten with solution.
        /// @param[in] ldb Leading dimension of B.
        template <typename T>
        void builtin_trsm_upper_impl(
            bool right_side,
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb
        ) noexcept
        {
            if (alpha == T{0})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    std::fill_n(b + (col * ldb), m, T{0});
                }
                return;
            }
            const double flops =
                static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(right_side ? n : m);
            if (!right_side)
            {
                const std::size_t col_step = (n >= 256U) ? k_blas3_nc : 16U;
                const std::size_t n_strips = (n + col_step - 1U) / col_step;
                const auto n_strips_s = static_cast<std::ptrdiff_t>(n_strips);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && n >= 4U && flops >= 262144.0)
#        endif
                {
                    alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                    alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                    for (std::ptrdiff_t s = 0; s < n_strips_s; ++s)
                    {
                        const std::size_t cb = static_cast<std::size_t>(s) * col_step;
                        const std::size_t cn = std::min(col_step, n - cb);
                        if (alpha != T{1})
                        {
                            for (std::size_t c = 0U; c < cn; ++c)
                            {
                                T* const col_ptr = b + ((cb + c) * ldb);
                                for (std::size_t r = 0U; r < m; ++r)
                                {
                                    col_ptr[r] *= alpha;
                                }
                            }
                        }
                        if (trans_a)
                        {
                            // Forward solve U^T * X = B
                            for (std::size_t kb = 0U; kb < m; kb += k_blas3_kc)
                            {
                                const std::size_t bs = std::min(k_blas3_kc, m - kb);
                                for (std::size_t c = 0U; c < cn; ++c)
                                {
                                    T* const xc = b + ((cb + c) * ldb);
                                    for (std::size_t p = 0U; p < bs; ++p)
                                    {
                                        const std::size_t r = kb + p;
                                        const T* const u_col = a + (r * lda);
                                        T acc = xc[r];
                                        for (std::size_t q = 0U; q < p; ++q)
                                        {
                                            acc = scalar_fnmadd(u_col[kb + q], xc[kb + q], acc);
                                        }
                                        xc[r] = unit_diag ? acc : (acc / u_col[r]);
                                    }
                                }
                                if (kb + bs < m)
                                {
                                    // U12 is bs x tail, so U12^T is tail x bs. Partition packed_a by row strip mc.
                                    pack_panel_b_colmajor(b + (cb * ldb) + kb, ldb, bs, cn, packed_b.data(), 0U);
                                    for (std::size_t rb = kb + bs; rb < m; rb += k_blas3_mc)
                                    {
                                        const std::size_t rm = std::min(k_blas3_mc, m - rb);
                                        pack_panel_a_transpose(a + (rb * lda) + kb, lda, rm, bs, packed_a.data(), 0U);
                                        gemm_packed_sub(
                                            rm, cn, bs, packed_a.data(), packed_b.data(), b + (cb * ldb) + rb, ldb
                                        );
                                    }
                                }
                            }
                        }
                        else
                        {
                            // Backward solve U * X = B
                            const std::size_t n_panels = (m + k_blas3_kc - 1U) / k_blas3_kc;
                            for (std::size_t pb = n_panels; pb > 0U; --pb)
                            {
                                const std::size_t kb = (pb - 1U) * k_blas3_kc;
                                const std::size_t bs = std::min(k_blas3_kc, m - kb);
                                for (std::size_t c = 0U; c < cn; ++c)
                                {
                                    T* const xc = b + ((cb + c) * ldb);
                                    for (std::size_t pp = bs; pp > 0U; --pp)
                                    {
                                        const std::size_t p = pp - 1U;
                                        const std::size_t r = kb + p;
                                        T acc = T{0};
                                        for (std::size_t q = p + 1U; q < bs; ++q)
                                        {
                                            acc = scalar_fmadd(a[((kb + q) * lda) + r], xc[kb + q], acc);
                                        }
                                        const T numer = xc[r] - acc;
                                        xc[r] = unit_diag ? numer : (numer / a[(r * lda) + r]);
                                    }
                                }
                                if (kb > 0U)
                                {
                                    pack_panel_b_colmajor(b + (cb * ldb) + kb, ldb, bs, cn, packed_b.data(), 0U);
                                    for (std::size_t rb = 0U; rb < kb; rb += k_blas3_mc)
                                    {
                                        const std::size_t rm = std::min(k_blas3_mc, kb - rb);
                                        pack_panel_a_colmajor(a + (kb * lda) + rb, lda, rm, bs, packed_a.data());
                                        gemm_packed_sub(
                                            rm, cn, bs, packed_a.data(), packed_b.data(), b + (cb * ldb) + rb, ldb
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                (void)flops;
                return;
            }

            // Right side: X * op(U) = B
            const std::size_t row_strip = k_blas3_mc;
            const std::size_t col_step = k_blas3_nc;
            const std::size_t n_strips = (m + row_strip - 1U) / row_strip;
            const auto n_strips_s = static_cast<std::ptrdiff_t>(n_strips);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && m >= 32U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t s = 0; s < n_strips_s; ++s)
                {
                    const std::size_t ib = static_cast<std::size_t>(s) * row_strip;
                    const std::size_t rm = std::min(row_strip, m - ib);
                    if (alpha != T{1})
                    {
                        for (std::size_t c = 0U; c < n; ++c)
                        {
                            T* const col_ptr = b + (c * ldb) + ib;
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                col_ptr[r] *= alpha;
                            }
                        }
                    }
                    if (!trans_a)
                    {
                        // Forward solve X * U = B
                        for (std::size_t kb = 0U; kb < n; kb += col_step)
                        {
                            const std::size_t bs = std::min(col_step, n - kb);
                            for (std::size_t p = 0U; p < bs; ++p)
                            {
                                const std::size_t j = kb + p;
                                T* const xj = b + (j * ldb) + ib;
                                const T* const uj = a + (j * lda);
                                for (std::size_t q = 0U; q < p; ++q)
                                {
                                    const T* const xq = b + ((kb + q) * ldb) + ib;
                                    const T u_qj = uj[kb + q];
                                    for (std::size_t r = 0U; r < rm; ++r)
                                    {
                                        xj[r] = scalar_fnmadd(u_qj, xq[r], xj[r]);
                                    }
                                }
                                if (!unit_diag)
                                {
                                    const T inv_jj = T{1} / uj[j];
                                    for (std::size_t r = 0U; r < rm; ++r)
                                    {
                                        xj[r] *= inv_jj;
                                    }
                                }
                            }
                            if (kb + bs < n)
                            {
                                pack_panel_a_colmajor(b + (kb * ldb) + ib, ldb, rm, bs, packed_a.data());
                                for (std::size_t cb = kb + bs; cb < n; cb += col_step)
                                {
                                    const std::size_t cn = std::min(col_step, n - cb);
                                    pack_panel_b_colmajor(a + (cb * lda) + kb, lda, bs, cn, packed_b.data(), 0U);
                                    gemm_packed_sub(
                                        rm, cn, bs, packed_a.data(), packed_b.data(), b + (cb * ldb) + ib, ldb
                                    );
                                }
                            }
                        }
                    }
                    else
                    {
                        // Backward solve X * U^T = B
                        const std::size_t n_panels = (n + col_step - 1U) / col_step;
                        for (std::size_t pb = n_panels; pb > 0U; --pb)
                        {
                            const std::size_t kb = (pb - 1U) * col_step;
                            const std::size_t bs = std::min(col_step, n - kb);
                            for (std::size_t pp = bs; pp > 0U; --pp)
                            {
                                const std::size_t p = pp - 1U;
                                const std::size_t j = kb + p;
                                T* const xj = b + (j * ldb) + ib;
                                for (std::size_t q = p + 1U; q < bs; ++q)
                                {
                                    const T* const xq = b + ((kb + q) * ldb) + ib;
                                    const T u_jq = a[((kb + q) * lda) + j];
                                    for (std::size_t r = 0U; r < rm; ++r)
                                    {
                                        xj[r] = scalar_fnmadd(u_jq, xq[r], xj[r]);
                                    }
                                }
                                if (!unit_diag)
                                {
                                    const T inv_jj = T{1} / a[(j * lda) + j];
                                    for (std::size_t r = 0U; r < rm; ++r)
                                    {
                                        xj[r] *= inv_jj;
                                    }
                                }
                            }
                            if (kb > 0U)
                            {
                                pack_panel_a_colmajor(b + (kb * ldb) + ib, ldb, rm, bs, packed_a.data());
                                for (std::size_t cb = 0U; cb < kb; cb += col_step)
                                {
                                    const std::size_t cn = std::min(col_step, kb - cb);
                                    pack_panel_b_colmajor_t(a + (kb * lda) + cb, lda, bs, cn, packed_b.data());
                                    gemm_packed_sub(
                                        rm, cn, bs, packed_a.data(), packed_b.data(), b + (cb * ldb) + ib, ldb
                                    );
                                }
                            }
                        }
                    }
                }
            }
            (void)flops;
        }

        /// @brief BuiltIn cache-packed OpenMP SIMD implementation of `blas_syrk_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] trans_a If true computes A^T * A, else A * A^T.
        /// @param[in] n Order of C.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Multiplier for rank-k term.
        /// @param[in] a Pointer to matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] beta Multiplier for existing C.
        /// @param[in,out] c Upper-triangular matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void builtin_syrk_upper_impl(
            bool trans_a,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* a,
            std::size_t lda,
            T beta,
            T* c,
            std::size_t ldc
        ) noexcept
        {
            if (k == 0U || alpha == T{0})
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    T* const c_col = c + (col * ldc);
                    if (beta == T{0})
                    {
                        std::fill_n(c_col, col + 1U, T{0});
                    }
                    else if (beta != T{1})
                    {
                        for (std::size_t row = 0U; row <= col; ++row)
                        {
                            c_col[row] *= beta;
                        }
                    }
                }
                return;
            }

            const double flops = static_cast<double>(k) * static_cast<double>(n) * static_cast<double>(n);
            if (beta == T{1} && (alpha == T{-1} || alpha == T{1}))
            {
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && flops >= 262144.0)
#        endif
                {
                    alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                    alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                    if (alpha == T{1})
                    {
                        builtin_syrk_direct_parallel_body<true, true>(
                            trans_a, n, k, a, lda, c, ldc, packed_a.data(), packed_b.data()
                        );
                    }
                    else
                    {
                        builtin_syrk_direct_parallel_body<true, false>(
                            trans_a, n, k, a, lda, c, ldc, packed_a.data(), packed_b.data()
                        );
                    }
                }
                (void)flops;
                return;
            }

            const std::size_t tile = (n >= 256U) ? k_blas3_mc : 24U;
            const std::size_t n_blocks = (n + tile - 1U) / tile;
            const std::size_t total_tiles = (n_blocks * (n_blocks + 1U)) / 2U;
            const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, k_blas3_mc * k_blas3_nc> c_tile{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                {
                    // Swap lower tile coordinates so (bi, bj) walks upper-triangular tiles (bi <= bj) column-by-column.
                    const auto coords = lower_tile_coords(static_cast<std::size_t>(t_s), n_blocks);
                    const std::size_t bj = coords.row_block;
                    const std::size_t bi = coords.col_block;
                    const std::size_t ib = bi * tile;
                    const std::size_t jb = bj * tile;
                    const std::size_t rm = std::min(tile, n - ib);
                    const std::size_t cn = std::min(tile, n - jb);
                    std::fill_n(c_tile.data(), rm * cn, T{0});

                    for (std::size_t kb = 0U; kb < k; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, k - kb);
                        if (trans_a)
                        {
                            pack_panel_a_transpose(a + (ib * lda) + kb, lda, rm, bs, packed_a.data(), 0U);
                            pack_panel_b_colmajor(a + (jb * lda) + kb, lda, bs, cn, packed_b.data(), 0U);
                        }
                        else
                        {
                            pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a.data());
                            pack_panel_b_colmajor_t(a + (kb * lda) + jb, lda, bs, cn, packed_b.data());
                        }
                        gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), c_tile.data(), rm);
                    }

                    for (std::size_t col_off = 0U; col_off < cn; ++col_off)
                    {
                        const std::size_t col = jb + col_off;
                        const std::size_t r_end = (bi == bj) ? (col_off + 1U) : rm;
                        const T* const tile_col = c_tile.data() + (col_off * rm);
                        T* const dst_col = c + (col * ldc);
                        if (beta == T{0})
                        {
                            for (std::size_t r = 0U; r < r_end; ++r)
                            {
                                dst_col[ib + r] = alpha * tile_col[r];
                            }
                        }
                        else if (beta == T{1})
                        {
                            for (std::size_t r = 0U; r < r_end; ++r)
                            {
                                dst_col[ib + r] = scalar_fmadd(alpha, tile_col[r], dst_col[ib + r]);
                            }
                        }
                        else
                        {
                            for (std::size_t r = 0U; r < r_end; ++r)
                            {
                                dst_col[ib + r] = scalar_fmadd(alpha, tile_col[r], beta * dst_col[ib + r]);
                            }
                        }
                    }
                }
            }
            (void)flops;
        }

        /// @brief Parallel body for three-tier cache-aware SIMD + OpenMP upper Cholesky factorization `A = U^T U`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in,out] a Column-major symmetric matrix view overwritten in upper triangle with `U`.
        /// @param[out] fail_idx Shared output receiving `0` on success or 1-based failing column index.
        /// @param[out] packed_a Per-thread packed A scratch buffer.
        /// @param[out] packed_b Per-thread packed B scratch buffer.
        template <typename T>
        void builtin_cholesky_upper_parallel_body(
            MatrixMut<T> a, std::size_t& fail_idx, T* packed_a, T* packed_b
        ) noexcept
        {
            const std::size_t n = a.rows();
            if (n < 256U)
            {
#        ifdef _OPENMP
#            pragma omp single
#        endif
                {
                    fail_idx = factor_subblock_upper_eigen(a, 0U, n);
                }
                return;
            }
            constexpr std::size_t panel_block = k_blas3_kc;
            constexpr std::size_t tail_cutoff = 64U;
            for (std::size_t k = 0U; k < n; k += panel_block)
            {
                const std::size_t rem = n - k;
                if (rem <= tail_cutoff)
                {
#        ifdef _OPENMP
#            pragma omp single
#        endif
                    {
                        fail_idx = factor_subblock_upper_eigen(a, k, rem);
                    }
                    break;
                }
                const std::size_t bs = std::min(panel_block, rem);
#        ifdef _OPENMP
#            pragma omp single
#        endif
                {
                    fail_idx = factor_subblock_upper_eigen(a, k, bs);
                }
                if (fail_idx != 0U)
                {
                    break;
                }
                const std::size_t col_start = k + bs;
                const std::size_t tail = n - col_start;
                const std::size_t n_strips = (tail + k_blas3_nc - 1U) / k_blas3_nc;
                const auto n_strips_s = static_cast<std::ptrdiff_t>(n_strips);
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t s = 0; s < n_strips_s; ++s)
                {
                    const std::size_t c_begin = col_start + (static_cast<std::size_t>(s) * k_blas3_nc);
                    const std::size_t c_end = std::min(c_begin + k_blas3_nc, n);
                    solve_upper_panel_cols_packed(a, k, bs, c_begin, c_end, packed_a, packed_b);
                }

                const std::size_t tile = (tail >= 256U) ? k_blas3_mc : 24U;
                const std::size_t n_blocks = (tail + tile - 1U) / tile;
                const std::size_t total_tiles = (n_blocks * (n_blocks + 1U)) / 2U;
                const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
                std::size_t last_bi = n_blocks;
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                {
                    apply_cholesky_upper_trailing_tile(
                        a, k, bs, col_start, tail, tile, n_blocks, static_cast<std::size_t>(t_s), last_bi, packed_a,
                        packed_b
                    );
                }
            }
        }

        /// @brief BuiltIn three-tier cache-aware SIMD + OpenMP upper Cholesky factorization `A = U^T U`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Order of symmetric matrix A.
        /// @param[in,out] a_ptr Pointer to column-major matrix A overwritten in its upper triangle with U.
        /// @param[in] lda Leading dimension of A.
        /// @return Zero on success, or 1-based failing pivot column index.
        template <typename T>
        [[nodiscard]] std::size_t builtin_cholesky_upper_impl(std::size_t n, T* a_ptr, std::size_t lda) noexcept
        {
            MatrixMut<T> a(a_ptr, n, n, lda);
            if (n < 256U)
            {
                return factor_subblock_upper_eigen(a, 0U, n);
            }
            std::size_t fail_idx = 0U;
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U) shared(a, fail_idx)
#        endif
            {
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                builtin_cholesky_upper_parallel_body(a, fail_idx, packed_a.data(), packed_b.data());
            }
            return fail_idx;
        }

        /// @brief Strip-grouped parallel body for `B <- alpha * op(A) * B` or `alpha * B * op(A)`.
        /// @details Groups up to 3 consecutive strips per task so packed `A` (`!right_side` or `right_side`) is reused
        /// across all strips in the group without leaving the active OpenMP parallel team.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] upper True when A is upper-triangular; false when A is lower-triangular.
        /// @param[in] right_side True for alpha * B * op(A); false for alpha * op(A) * B.
        /// @param[in] trans_a Transpose flag for triangular matrix A.
        /// @param[in] unit_diag True when diagonal of A is assumed to be unity.
        /// @param[in] m Row count of B.
        /// @param[in] n Column count of B.
        /// @param[in] alpha Scalar multiplier.
        /// @param[in] a Pointer to triangular matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in,out] b Pointer to column-major matrix B overwritten in place.
        /// @param[in] ldb Leading dimension of B.
        /// @param[out] c_tiles Per-thread scratch buffer of size at least `3 * k_blas3_mc * k_blas3_nc`.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        template <typename T>
        void builtin_trmm_parallel_body(
            bool upper,
            bool right_side,
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb,
            T* c_tiles,
            T* packed_a,
            T* packed_b,
            T* tri_diag
        ) noexcept
        {
            if (alpha == T{0})
            {
                const auto n_s = static_cast<std::ptrdiff_t>(n);
#        ifdef _OPENMP
#            pragma omp for schedule(static)
#        endif
                for (std::ptrdiff_t col_s = 0; col_s < n_s; ++col_s)
                {
                    std::fill_n(b + (static_cast<std::size_t>(col_s) * ldb), m, T{0});
                }
                return;
            }
            constexpr std::size_t tile_stride = k_blas3_mc * k_blas3_nc;
            const bool eff_lower = (upper == trans_a);
            if (!right_side)
            {
                const std::size_t col_step = select_trmm_panel_step(n, k_blas3_nc, 12U);
                const std::size_t n_strips = (n + col_step - 1U) / col_step;
                const std::size_t group = select_strip_group(n_strips);
                const std::size_t n_groups = (n_strips + group - 1U) / group;
                const auto n_groups_s = static_cast<std::ptrdiff_t>(n_groups);
                const std::size_t n_rb = (m + k_blas3_mc - 1U) / k_blas3_mc;
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t g_s = 0; g_s < n_groups_s; ++g_s)
                {
                    const std::size_t s_begin = static_cast<std::size_t>(g_s) * group;
                    const std::size_t g_cnt = std::min(group, n_strips - s_begin);
                    for (std::size_t r_ord = 0U; r_ord < n_rb; ++r_ord)
                    {
                        const std::size_t bi = eff_lower ? (n_rb - 1U - r_ord) : r_ord;
                        const std::size_t ib = bi * k_blas3_mc;
                        const std::size_t rm = std::min(k_blas3_mc, m - ib);
                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t jb = (s_begin + g) * col_step;
                            const std::size_t cn = std::min(col_step, n - jb);
                            std::fill_n(c_tiles + (g * tile_stride), rm * cn, T{0});
                        }

                        const std::size_t kb_start = eff_lower ? 0U : (ib + rm);
                        const std::size_t kb_end = eff_lower ? ib : m;
                        for (std::size_t kb = kb_start; kb < kb_end; kb += k_blas3_kc)
                        {
                            const std::size_t bs = std::min(k_blas3_kc, kb_end - kb);
                            if (trans_a)
                            {
                                pack_panel_a_transpose(a + (ib * lda) + kb, lda, rm, bs, packed_a, 0U);
                            }
                            else
                            {
                                pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a);
                            }
                            for (std::size_t g = 0U; g < g_cnt; ++g)
                            {
                                const std::size_t jb = (s_begin + g) * col_step;
                                const std::size_t cn = std::min(col_step, n - jb);
                                pack_panel_b_colmajor(b + (jb * ldb) + kb, ldb, bs, cn, packed_b, 0U);
                                gemm_packed_add(rm, cn, bs, packed_a, packed_b, c_tiles + (g * tile_stride), rm);
                            }
                        }

                        copy_triangular_diag_block(upper, trans_a, unit_diag, a, lda, ib, rm, tri_diag);
                        pack_panel_a_colmajor(tri_diag, rm, rm, rm, packed_a);
                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t jb = (s_begin + g) * col_step;
                            const std::size_t cn = std::min(col_step, n - jb);
                            T* const c_tile = c_tiles + (g * tile_stride);
                            pack_panel_b_colmajor(b + (jb * ldb) + ib, ldb, rm, cn, packed_b, 0U);
                            gemm_packed_add(rm, cn, rm, packed_a, packed_b, c_tile, rm);
                        }

                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t jb = (s_begin + g) * col_step;
                            const std::size_t cn = std::min(col_step, n - jb);
                            const T* const c_tile = c_tiles + (g * tile_stride);
                            for (std::size_t c = 0U; c < cn; ++c)
                            {
                                const T* const tile_col = c_tile + (c * rm);
                                T* const dst_col = b + ((jb + c) * ldb) + ib;
                                if (alpha == T{1})
                                {
                                    std::copy_n(tile_col, rm, dst_col);
                                }
                                else
                                {
                                    for (std::size_t r = 0U; r < rm; ++r)
                                    {
                                        dst_col[r] = alpha * tile_col[r];
                                    }
                                }
                            }
                        }
                    }
                }
                return;
            }

            // Right side: B <- alpha * B * op(A)
            const std::size_t row_strip = select_trmm_panel_step(m, k_blas3_mc, 16U);
            const std::size_t n_strips = (m + row_strip - 1U) / row_strip;
            const std::size_t group = select_strip_group(n_strips);
            const std::size_t n_groups = (n_strips + group - 1U) / group;
            const auto n_groups_s = static_cast<std::ptrdiff_t>(n_groups);
            const std::size_t n_cb = (n + k_blas3_nc - 1U) / k_blas3_nc;
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
            for (std::ptrdiff_t g_s = 0; g_s < n_groups_s; ++g_s)
            {
                const std::size_t s_begin = static_cast<std::size_t>(g_s) * group;
                const std::size_t g_cnt = std::min(group, n_strips - s_begin);
                for (std::size_t c_ord = 0U; c_ord < n_cb; ++c_ord)
                {
                    const std::size_t bj = eff_lower ? c_ord : (n_cb - 1U - c_ord);
                    const std::size_t jb = bj * k_blas3_nc;
                    const std::size_t cn = std::min(k_blas3_nc, n - jb);
                    for (std::size_t g = 0U; g < g_cnt; ++g)
                    {
                        const std::size_t ib = (s_begin + g) * row_strip;
                        const std::size_t rm = std::min(row_strip, m - ib);
                        std::fill_n(c_tiles + (g * tile_stride), rm * cn, T{0});
                    }

                    const std::size_t kb_start = eff_lower ? (jb + cn) : 0U;
                    const std::size_t kb_end = eff_lower ? n : jb;
                    for (std::size_t kb = kb_start; kb < kb_end; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, kb_end - kb);
                        if (trans_a)
                        {
                            pack_panel_b_colmajor_t(a + (kb * lda) + jb, lda, bs, cn, packed_b);
                        }
                        else
                        {
                            pack_panel_b_colmajor(a + (jb * lda) + kb, lda, bs, cn, packed_b, 0U);
                        }
                        for (std::size_t g = 0U; g < g_cnt; ++g)
                        {
                            const std::size_t ib = (s_begin + g) * row_strip;
                            const std::size_t rm = std::min(row_strip, m - ib);
                            pack_panel_a_colmajor(b + (kb * ldb) + ib, ldb, rm, bs, packed_a);
                            gemm_packed_add(rm, cn, bs, packed_a, packed_b, c_tiles + (g * tile_stride), rm);
                        }
                    }

                    copy_triangular_diag_block(upper, trans_a, unit_diag, a, lda, jb, cn, tri_diag);
                    pack_panel_b_colmajor(tri_diag, cn, cn, cn, packed_b, 0U);
                    for (std::size_t g = 0U; g < g_cnt; ++g)
                    {
                        const std::size_t ib = (s_begin + g) * row_strip;
                        const std::size_t rm = std::min(row_strip, m - ib);
                        T* const c_tile = c_tiles + (g * tile_stride);
                        pack_panel_a_colmajor(b + (jb * ldb) + ib, ldb, rm, cn, packed_a);
                        gemm_packed_add(rm, cn, cn, packed_a, packed_b, c_tile, rm);
                    }

                    for (std::size_t g = 0U; g < g_cnt; ++g)
                    {
                        const std::size_t ib = (s_begin + g) * row_strip;
                        const std::size_t rm = std::min(row_strip, m - ib);
                        const T* const c_tile = c_tiles + (g * tile_stride);
                        for (std::size_t c = 0U; c < cn; ++c)
                        {
                            const T* const tile_col = c_tile + (c * rm);
                            T* const dst_col = b + ((jb + c) * ldb) + ib;
                            if (alpha == T{1})
                            {
                                std::copy_n(tile_col, rm, dst_col);
                            }
                            else
                            {
                                for (std::size_t r = 0U; r < rm; ++r)
                                {
                                    dst_col[r] = alpha * tile_col[r];
                                }
                            }
                        }
                    }
                }
            }
        }

        /// @brief BuiltIn cache-packed OpenMP SIMD implementation of `blas_trmm_lower` and `blas_trmm_upper`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] upper True when A is upper-triangular; false when A is lower-triangular.
        /// @param[in] right_side True for alpha * B * op(A); false for alpha * op(A) * B.
        /// @param[in] trans_a Transpose flag for triangular matrix A.
        /// @param[in] unit_diag True when diagonal of A is assumed to be unity.
        /// @param[in] m Row count of B.
        /// @param[in] n Column count of B.
        /// @param[in] alpha Scalar multiplier.
        /// @param[in] a Pointer to triangular matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in,out] b Pointer to column-major matrix B overwritten in place.
        /// @param[in] ldb Leading dimension of B.
        template <typename T>
        void builtin_trmm_impl(
            bool upper,
            bool right_side,
            bool trans_a,
            bool unit_diag,
            std::size_t m,
            std::size_t n,
            T alpha,
            const T* a,
            std::size_t lda,
            T* b,
            std::size_t ldb
        ) noexcept
        {
            const double flops =
                static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(right_side ? n : m);
            const std::size_t par_dim = right_side ? m : n;
#        ifdef _OPENMP
#            pragma omp parallel if (linalg::openmp_max_threads() > 1U && par_dim >= 4U && flops >= 262144.0)
#        endif
            {
                alignas(64) std::array<T, 3U * k_blas3_mc * k_blas3_nc> c_tiles{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                alignas(64) std::array<T, k_blas3_mc * k_blas3_mc> tri_diag{};
                builtin_trmm_parallel_body(
                    upper, right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb, c_tiles.data(), packed_a.data(),
                    packed_b.data(), tri_diag.data()
                );
            }
            (void)flops;
            (void)par_dim;
        }

        /// @brief Serial 48-blocked SIMD in-place lower triangular inversion `L <- L^{-1}` (target triangle only).
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] m Matrix order (`m <= 192`).
        /// @param[in,out] a Lower-triangular matrix overwritten with its lower inverse.
        /// @param[in] lda Leading dimension of `a`.
        /// @param[out] c_tile Per-thread `k_blas3_mc * k_blas3_nc` scratch tile.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool trtri_lower_local(
            std::size_t m, T* a, std::size_t lda, T* c_tile, T* packed_a, T* packed_b, T* tri_diag
        ) noexcept
        {
            const std::size_t nb = (m + k_blas3_mc - 1U) / k_blas3_mc;
            for (std::size_t b = nb; b > 0U; --b)
            {
                const std::size_t j = (b - 1U) * k_blas3_mc;
                const std::size_t jb = std::min(k_blas3_mc, m - j);
                T* const l11 = a + (j * lda) + j;
                if (!trti2_lower(false, jb, l11, lda))
                {
                    return false;
                }
                const std::size_t tail = m - (j + jb);
                if (tail > 0U)
                {
                    T* const l21 = a + (j * lda) + (j + jb);
                    const T* const z22 = a + ((j + jb) * lda) + (j + jb);
                    const std::size_t n_rb = (tail + k_blas3_mc - 1U) / k_blas3_mc;
                    for (std::size_t r_ord = 0U; r_ord < n_rb; ++r_ord)
                    {
                        const std::size_t bi = n_rb - 1U - r_ord;
                        const std::size_t ib = bi * k_blas3_mc;
                        const std::size_t rm = std::min(k_blas3_mc, tail - ib);
                        std::fill_n(c_tile, rm * jb, T{0});
                        for (std::size_t kb = 0U; kb < ib; kb += k_blas3_kc)
                        {
                            const std::size_t bs = std::min(k_blas3_kc, ib - kb);
                            pack_panel_a_colmajor(z22 + (kb * lda) + ib, lda, rm, bs, packed_a);
                            pack_panel_b_colmajor(l21 + kb, lda, bs, jb, packed_b, 0U);
                            gemm_packed_add(rm, jb, bs, packed_a, packed_b, c_tile, rm);
                        }
                        copy_triangular_diag_block(false, false, false, z22, lda, ib, rm, tri_diag);
                        pack_panel_a_colmajor(tri_diag, rm, rm, rm, packed_a);
                        pack_panel_b_colmajor(l21 + ib, lda, rm, jb, packed_b, 0U);
                        gemm_packed_add(rm, jb, rm, packed_a, packed_b, c_tile, rm);
                        for (std::size_t c = 0U; c < jb; ++c)
                        {
                            const T* const tile_col = c_tile + (c * rm);
                            T* const dst_col = l21 + (c * lda) + ib;
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                dst_col[r] = -tile_col[r];
                            }
                        }
                    }

                    copy_triangular_diag_block(false, false, false, l11, lda, 0U, jb, tri_diag);
                    pack_panel_b_colmajor(tri_diag, jb, jb, jb, packed_b, 0U);
                    for (std::size_t ib = 0U; ib < tail; ib += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, tail - ib);
                        pack_panel_a_colmajor(l21 + ib, lda, rm, jb, packed_a);
                        std::fill_n(c_tile, rm * jb, T{0});
                        gemm_packed_add(rm, jb, jb, packed_a, packed_b, c_tile, rm);
                        copy_colmajor_block(c_tile, rm, l21 + ib, lda, rm, jb);
                    }
                }
            }
            return true;
        }

        /// @brief Serial 48-blocked SIMD in-place upper triangular inversion `U <- U^{-1}` (target triangle only).
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] m Matrix order (`m <= 192`).
        /// @param[in,out] a Upper-triangular matrix overwritten with its upper inverse.
        /// @param[in] lda Leading dimension of `a`.
        /// @param[out] c_tile Per-thread `k_blas3_mc * k_blas3_nc` scratch tile.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        /// @return True on success, false if any diagonal entry is zero or non-finite.
        template <typename T>
        [[nodiscard]] bool trtri_upper_local(
            std::size_t m, T* a, std::size_t lda, T* c_tile, T* packed_a, T* packed_b, T* tri_diag
        ) noexcept
        {
            for (std::size_t j = 0U; j < m; j += k_blas3_mc)
            {
                const std::size_t jb = std::min(k_blas3_mc, m - j);
                T* const u22 = a + (j * lda) + j;
                if (!trti2_upper(false, jb, u22, lda))
                {
                    return false;
                }
                if (j > 0U)
                {
                    T* const u12 = a + (j * lda);
                    for (std::size_t ib = 0U; ib < j; ib += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, j - ib);
                        std::fill_n(c_tile, rm * jb, T{0});
                        for (std::size_t kb = ib + rm; kb < j; kb += k_blas3_kc)
                        {
                            const std::size_t bs = std::min(k_blas3_kc, j - kb);
                            pack_panel_a_colmajor(a + (kb * lda) + ib, lda, rm, bs, packed_a);
                            pack_panel_b_colmajor(u12 + kb, lda, bs, jb, packed_b, 0U);
                            gemm_packed_add(rm, jb, bs, packed_a, packed_b, c_tile, rm);
                        }
                        copy_triangular_diag_block(true, false, false, a, lda, ib, rm, tri_diag);
                        pack_panel_a_colmajor(tri_diag, rm, rm, rm, packed_a);
                        pack_panel_b_colmajor(u12 + ib, lda, rm, jb, packed_b, 0U);
                        gemm_packed_add(rm, jb, rm, packed_a, packed_b, c_tile, rm);
                        for (std::size_t c = 0U; c < jb; ++c)
                        {
                            const T* const tile_col = c_tile + (c * rm);
                            T* const dst_col = u12 + (c * lda) + ib;
                            for (std::size_t r = 0U; r < rm; ++r)
                            {
                                dst_col[r] = -tile_col[r];
                            }
                        }
                    }

                    copy_triangular_diag_block(true, false, false, u22, lda, 0U, jb, tri_diag);
                    pack_panel_b_colmajor(tri_diag, jb, jb, jb, packed_b, 0U);
                    for (std::size_t ib = 0U; ib < j; ib += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, j - ib);
                        pack_panel_a_colmajor(u12 + ib, lda, rm, jb, packed_a);
                        std::fill_n(c_tile, rm * jb, T{0});
                        gemm_packed_add(rm, jb, jb, packed_a, packed_b, c_tile, rm);
                        copy_colmajor_block(c_tile, rm, u12 + ib, lda, rm, jb);
                    }
                }
            }
            return true;
        }

        /// @brief Serial 48-blocked SIMD in-place lower LAUUM `L <- L^T * L` (lower triangle only).
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] m Matrix order (`m <= 192`).
        /// @param[in,out] a Lower-triangular matrix updated in place in its lower triangle.
        /// @param[in] lda Leading dimension of `a`.
        /// @param[out] c_tile Per-thread `k_blas3_mc * k_blas3_nc` scratch tile.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        template <typename T>
        void lauum_lower_local(
            std::size_t m, T* a, std::size_t lda, T* c_tile, T* packed_a, T* packed_b, T* tri_diag
        ) noexcept
        {
            for (std::size_t i = 0U; i < m; i += k_blas3_mc)
            {
                const std::size_t ib = std::min(k_blas3_mc, m - i);
                const std::size_t tail = m - (i + ib);
                T* const l10 = a + i;
                T* const l11 = a + (i * lda) + i;
                if (i > 0U)
                {
                    copy_triangular_diag_block(false, true, false, a, lda, i, ib, tri_diag);
                    pack_panel_a_colmajor(tri_diag, ib, ib, ib, packed_a);
                    for (std::size_t cb = 0U; cb < i; cb += k_blas3_nc)
                    {
                        const std::size_t cn = std::min(k_blas3_nc, i - cb);
                        pack_panel_b_colmajor(l10 + (cb * lda), lda, ib, cn, packed_b, 0U);
                        std::fill_n(c_tile, ib * cn, T{0});
                        gemm_packed_add(ib, cn, ib, packed_a, packed_b, c_tile, ib);
                        copy_colmajor_block(c_tile, ib, l10 + (cb * lda), lda, ib, cn);
                    }
                }
                lauu2_lower(ib, l11, lda);
                if (tail > 0U)
                {
                    const T* const l21 = a + (i * lda) + (i + ib);
                    const T* const l20 = a + (i + ib);
                    for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                        pack_panel_a_transpose(l21 + kb, lda, ib, bs, packed_a, 0U);
                        for (std::size_t cb = 0U; cb < i; cb += k_blas3_nc)
                        {
                            const std::size_t cn = std::min(k_blas3_nc, i - cb);
                            pack_panel_b_colmajor(l20 + (cb * lda) + kb, lda, bs, cn, packed_b, 0U);
                            gemm_packed_add(ib, cn, bs, packed_a, packed_b, l10 + (cb * lda), lda);
                        }
                        pack_panel_b_colmajor(l21 + kb, lda, bs, ib, packed_b, 0U);
                        syrk_packed_lower_diag_add(ib, bs, packed_a, packed_b, l11, lda);
                    }
                }
            }
        }

        /// @brief Serial 48-blocked SIMD in-place upper LAUUM `U <- U * U^T` (upper triangle only).
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] m Matrix order (`m <= 192`).
        /// @param[in,out] a Upper-triangular matrix updated in place in its upper triangle.
        /// @param[in] lda Leading dimension of `a`.
        /// @param[out] c_tile Per-thread `k_blas3_mc * k_blas3_nc` scratch tile.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        template <typename T>
        void lauum_upper_local(
            std::size_t m, T* a, std::size_t lda, T* c_tile, T* packed_a, T* packed_b, T* tri_diag
        ) noexcept
        {
            for (std::size_t i = 0U; i < m; i += k_blas3_nc)
            {
                const std::size_t ib = std::min(k_blas3_nc, m - i);
                const std::size_t tail = m - (i + ib);
                T* const u01 = a + (i * lda);
                T* const u11 = a + (i * lda) + i;
                if (i > 0U)
                {
                    copy_triangular_diag_block(true, true, false, a, lda, i, ib, tri_diag);
                    pack_panel_b_colmajor(tri_diag, ib, ib, ib, packed_b, 0U);
                    for (std::size_t rb = 0U; rb < i; rb += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, i - rb);
                        pack_panel_a_colmajor(u01 + rb, lda, rm, ib, packed_a);
                        std::fill_n(c_tile, rm * ib, T{0});
                        gemm_packed_add(rm, ib, ib, packed_a, packed_b, c_tile, rm);
                        copy_colmajor_block(c_tile, rm, u01 + rb, lda, rm, ib);
                    }
                }
                lauu2_upper(ib, u11, lda);
                if (tail > 0U)
                {
                    const T* const u12 = a + ((i + ib) * lda) + i;
                    const T* const u02 = a + ((i + ib) * lda);
                    for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                        pack_panel_b_colmajor_t(u12 + (kb * lda), lda, bs, ib, packed_b);
                        for (std::size_t rb = 0U; rb < i; rb += k_blas3_mc)
                        {
                            const std::size_t rm = std::min(k_blas3_mc, i - rb);
                            pack_panel_a_colmajor(u02 + (kb * lda) + rb, lda, rm, bs, packed_a);
                            gemm_packed_add(rm, ib, bs, packed_a, packed_b, u01 + rb, lda);
                        }
                        pack_panel_a_colmajor(u12 + (kb * lda), lda, ib, bs, packed_a);
                        syrk_packed_upper_diag_add(ib, bs, packed_a, packed_b, u11, lda);
                    }
                }
            }
        }

        /// @brief Lightweight RFP block decomposition matching LAPACK `TRANSR='N', UPLO='L'`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        template <typename T> struct BuiltinRfpBlocks
        {
            /// @brief Lower-triangular top-left block `A11` of order `n1 x n1` (stride `lda`).
            T* a11{nullptr};
            /// @brief Rectangular bottom-left block `A21` of shape `k x n1` (stride `lda`).
            T* a21{nullptr};
            /// @brief Upper-triangular transposed bottom-right block `T22 = A22^T` of order `k x k` (stride `lda`).
            T* t22{nullptr};
            /// @brief Order of block `A11` (`(n + 1) / 2`).
            std::size_t n1{0U};
            /// @brief Order of block `T22` and row count of `A21` (`n / 2`).
            std::size_t k{0U};
            /// @brief Shared leading dimension (`n` for odd `n`, `n + 1` for even `n`).
            std::size_t lda{0U};
        };

        /// @brief Extracts RFP block pointers (`A11`, `A21`, `T22`) from flat buffer `arf` of order `n`.
        /// @tparam T Element type (`double`, `float`, `const double`, or `const float`).
        /// @param[in] n Matrix order (`n >= 1`).
        /// @param[in] arf Contiguous RFP buffer of length `n * (n + 1) / 2`.
        /// @return Block pointers and dimensions for `A11`, `A21`, and `T22`.
        template <typename T> [[nodiscard]] inline BuiltinRfpBlocks<T> split_rfp_blocks(std::size_t n, T* arf) noexcept
        {
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            if ((n & 1U) != 0U)
            {
                return {.a11 = arf, .a21 = arf + n1, .t22 = arf + n, .n1 = n1, .k = k, .lda = n};
            }
            return {.a11 = arf + 1U, .a21 = arf + k + 1U, .t22 = arf, .n1 = n1, .k = k, .lda = n + 1U};
        }

        /// @brief Inverts normal lower RFP factor `L <- L^{-1}` inside an active OpenMP team without heap scratch.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] blk Partitioned RFP block view over the factor buffer.
        /// @param[in,out] ok Shared validity flag cleared to false if any diagonal pivot is zero or non-finite.
        /// @param[out] c_tiles Per-thread `3 * k_blas3_mc * k_blas3_nc` scratch tiles.
        /// @param[out] packed_a Per-thread packed A buffer.
        /// @param[out] packed_b Per-thread packed B buffer.
        /// @param[out] tri_diag Per-thread `k_blas3_mc * k_blas3_mc` triangular diagonal buffer.
        template <typename T>
        void builtin_rfp_invert_parallel_body(
            const BuiltinRfpBlocks<T>& blk, bool& ok, T* c_tiles, T* packed_a, T* packed_b, T* tri_diag
        ) noexcept
        {
            // Phase 1a: L11 <- L11^{-1} in place (large outer block minimizes barriers and enables full-NC TRMM).
            const std::size_t inv_blk1 = select_rfp_outer_block(blk.n1);
            const std::size_t nb1 = (blk.n1 + inv_blk1 - 1U) / inv_blk1;
            for (std::size_t b = nb1; b > 0U; --b)
            {
                const std::size_t j = (b - 1U) * inv_blk1;
                const std::size_t jb = std::min(inv_blk1, blk.n1 - j);
                T* const l11 = blk.a11 + (j * blk.lda) + j;
#        ifdef _OPENMP
#            pragma omp single
#        endif
                {
                    if (!trtri_lower_local(jb, l11, blk.lda, c_tiles, packed_a, packed_b, tri_diag))
                    {
                        ok = false;
                    }
                }
                if (!ok)
                {
                    return;
                }
                if (j + jb < blk.n1)
                {
                    const std::size_t tail = blk.n1 - (j + jb);
                    T* const l21 = blk.a11 + (j * blk.lda) + (j + jb);
                    const T* const z22 = blk.a11 + ((j + jb) * blk.lda) + (j + jb);
                    builtin_trmm_parallel_body(
                        false, false, false, false, tail, jb, T{-1}, z22, blk.lda, l21, blk.lda, c_tiles, packed_a,
                        packed_b, tri_diag
                    );
                    builtin_trmm_parallel_body(
                        false, true, false, false, tail, jb, T{1}, l11, blk.lda, l21, blk.lda, c_tiles, packed_a,
                        packed_b, tri_diag
                    );
                }
            }

            if (blk.k == 0U)
            {
                return;
            }

            // Phase 1b: T22 <- T22^{-1} in place (top-to-bottom large-block TRMM).
            const std::size_t inv_blk2 = select_rfp_outer_block(blk.k);
            for (std::size_t j = 0U; j < blk.k; j += inv_blk2)
            {
                const std::size_t jb = std::min(inv_blk2, blk.k - j);
                T* const u22 = blk.t22 + (j * blk.lda) + j;
#        ifdef _OPENMP
#            pragma omp single
#        endif
                {
                    if (!trtri_upper_local(jb, u22, blk.lda, c_tiles, packed_a, packed_b, tri_diag))
                    {
                        ok = false;
                    }
                }
                if (!ok)
                {
                    return;
                }
                if (j > 0U)
                {
                    T* const u12 = blk.t22 + (j * blk.lda);
                    builtin_trmm_parallel_body(
                        true, false, false, false, j, jb, T{-1}, blk.t22, blk.lda, u12, blk.lda, c_tiles, packed_a,
                        packed_b, tri_diag
                    );
                    builtin_trmm_parallel_body(
                        true, true, false, false, j, jb, T{1}, u22, blk.lda, u12, blk.lda, c_tiles, packed_a, packed_b,
                        tri_diag
                    );
                }
            }

            // Phase 1c: A21 <- -A21 * Z11
            builtin_trmm_parallel_body(
                false, true, false, false, blk.k, blk.n1, T{-1}, blk.a11, blk.lda, blk.a21, blk.lda, c_tiles, packed_a,
                packed_b, tri_diag
            );
            // Phase 1d: A21 <- V22^T * A21
            builtin_trmm_parallel_body(
                true, false, true, false, blk.k, blk.n1, T{1}, blk.t22, blk.lda, blk.a21, blk.lda, c_tiles, packed_a,
                packed_b, tri_diag
            );
        }

        /// @brief Caps OpenMP team width for small/medium RFP orders to prevent thread-spawn thrashing.
        /// @param[in] n Matrix order.
        /// @return Thread count to request (`1` below 96, at most `4` below 384, at most `8` below 768, full team at
        /// `>= 768`).
        [[nodiscard]] inline std::size_t rfp_select_num_threads(std::size_t n) noexcept
        {
            const std::size_t max_t = linalg::openmp_max_threads();
            if (max_t <= 1U || n < 96U)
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

        /// @brief Computes `W = alpha * alpha^T - A^{-1}` in place on a normal lower RFP Cholesky factor in ONE OpenMP
        /// parallel region with zero heap scratch.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] w_rfp Normal lower RFP Cholesky factor overwritten with symmetric `W`.
        /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
        /// @return True on success, false if any triangular factor entry cannot be inverted.
        template <typename T>
        [[nodiscard]] bool builtin_rfp_compute_w_impl(std::size_t n, T* w_rfp, const T* alpha) noexcept
        {
            const auto blk = split_rfp_blocks(n, w_rfp);
            bool ok = true;
            const std::size_t nt = (n >= 384U) ? rfp_select_num_threads(n) : 1U;
#        ifdef _OPENMP
#            pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt)) shared(blk, ok, w_rfp, alpha, n)
#        else
            (void)nt;
#        endif
            {
                alignas(64) std::array<T, 3U * k_blas3_mc * k_blas3_nc> c_tiles{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                alignas(64) std::array<T, k_blas3_mc * k_blas3_mc> tri_diag{};

                // Phase 1: L -> Z = L^{-1} in place.
                builtin_rfp_invert_parallel_body(
                    blk, ok, c_tiles.data(), packed_a.data(), packed_b.data(), tri_diag.data()
                );

                if (ok)
                {
                    // Phase 2a: A11 <- Z11^T * Z11
                    const std::size_t lauum_blk1 = select_rfp_outer_block(blk.n1);
                    for (std::size_t i = 0U; i < blk.n1; i += lauum_blk1)
                    {
                        const std::size_t ib = std::min(lauum_blk1, blk.n1 - i);
                        const std::size_t tail = blk.n1 - (i + ib);
                        T* const l10 = blk.a11 + i;
                        T* const l11 = blk.a11 + (i * blk.lda) + i;
                        if (i > 0U)
                        {
                            builtin_trmm_parallel_body(
                                false, false, true, false, ib, i, T{1}, l11, blk.lda, l10, blk.lda, c_tiles.data(),
                                packed_a.data(), packed_b.data(), tri_diag.data()
                            );
                        }
#        ifdef _OPENMP
#            pragma omp single
#        endif
                        {
                            lauum_lower_local(
                                ib, l11, blk.lda, c_tiles.data(), packed_a.data(), packed_b.data(), tri_diag.data()
                            );
                        }
                        if (tail > 0U)
                        {
                            const T* const l21 = blk.a11 + (i * blk.lda) + (i + ib);
                            const T* const l20 = blk.a11 + (i + ib);
                            const std::size_t n_ib = (ib + k_blas3_mc - 1U) / k_blas3_mc;
                            const std::size_t n_col_strips = (i > 0U) ? ((i + k_blas3_nc - 1U) / k_blas3_nc) : 0U;
                            const std::size_t col_group = select_strip_group(n_col_strips);
                            const std::size_t n_cg = (i > 0U) ? ((n_col_strips + col_group - 1U) / col_group) : 0U;
                            const std::size_t rect_tasks = n_ib * n_cg;
                            const std::size_t tri_tasks = (n_ib * (n_ib + 1U)) / 2U;
                            const std::size_t total_tasks = rect_tasks + tri_tasks;
                            const auto total_tasks_s = static_cast<std::ptrdiff_t>(total_tasks);
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                            for (std::ptrdiff_t task_s = 0; task_s < total_tasks_s; ++task_s)
                            {
                                const auto task = static_cast<std::size_t>(task_s);
                                if (task < rect_tasks)
                                {
                                    const std::size_t r_sub = task / n_cg;
                                    const std::size_t cg = task % n_cg;
                                    const std::size_t r_off = r_sub * k_blas3_mc;
                                    const std::size_t rm = std::min(k_blas3_mc, ib - r_off);
                                    const std::size_t s_begin = cg * col_group;
                                    const std::size_t g_cnt = std::min(col_group, n_col_strips - s_begin);
                                    for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                                    {
                                        const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                                        pack_panel_a_transpose(
                                            l21 + (r_off * blk.lda) + kb, blk.lda, rm, bs, packed_a.data(), 0U
                                        );
                                        for (std::size_t g = 0U; g < g_cnt; ++g)
                                        {
                                            const std::size_t cb = (s_begin + g) * k_blas3_nc;
                                            const std::size_t cn = std::min(k_blas3_nc, i - cb);
                                            pack_panel_b_colmajor(
                                                l20 + (cb * blk.lda) + kb, blk.lda, bs, cn, packed_b.data(), 0U
                                            );
                                            gemm_packed_add(
                                                rm, cn, bs, packed_a.data(), packed_b.data(),
                                                l10 + (cb * blk.lda) + r_off, blk.lda
                                            );
                                        }
                                    }
                                }
                                else
                                {
                                    const std::size_t tri_idx = task - rect_tasks;
                                    const auto coords = lower_tile_coords(tri_idx, n_ib);
                                    const std::size_t bi = coords.row_block;
                                    const std::size_t bj = coords.col_block;
                                    const std::size_t r_off = bi * k_blas3_mc;
                                    const std::size_t c_off = bj * k_blas3_mc;
                                    const std::size_t rm = std::min(k_blas3_mc, ib - r_off);
                                    const std::size_t cn = std::min(k_blas3_mc, ib - c_off);
                                    for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                                    {
                                        const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                                        pack_panel_a_transpose(
                                            l21 + (r_off * blk.lda) + kb, blk.lda, rm, bs, packed_a.data(), 0U
                                        );
                                        pack_panel_b_colmajor(
                                            l21 + (c_off * blk.lda) + kb, blk.lda, bs, cn, packed_b.data(), 0U
                                        );
                                        T* const dst = l11 + (c_off * blk.lda) + r_off;
                                        if (bi == bj)
                                        {
                                            syrk_packed_lower_diag_add(
                                                rm, bs, packed_a.data(), packed_b.data(), dst, blk.lda
                                            );
                                        }
                                        else
                                        {
                                            gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), dst, blk.lda);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (blk.k > 0U)
                    {
                        // Phase 2b: A11 += Z21^T * Z21 (1 barrier)
                        builtin_syrk_direct_parallel_body<false, true>(
                            true, blk.n1, blk.k, blk.a21, blk.lda, blk.a11, blk.lda, packed_a.data(), packed_b.data()
                        );
                        // Phase 2c: A21 <- V22 * Z21
                        builtin_trmm_parallel_body(
                            true, false, false, false, blk.k, blk.n1, T{1}, blk.t22, blk.lda, blk.a21, blk.lda,
                            c_tiles.data(), packed_a.data(), packed_b.data(), tri_diag.data()
                        );
                        // Phase 2d: T22 <- V22 * V22^T
                        const std::size_t lauum_blk2 = select_rfp_outer_block(blk.k);
                        for (std::size_t i = 0U; i < blk.k; i += lauum_blk2)
                        {
                            const std::size_t ib = std::min(lauum_blk2, blk.k - i);
                            const std::size_t tail = blk.k - (i + ib);
                            T* const u01 = blk.t22 + (i * blk.lda);
                            T* const u11 = blk.t22 + (i * blk.lda) + i;
                            if (i > 0U)
                            {
                                builtin_trmm_parallel_body(
                                    true, true, true, false, i, ib, T{1}, u11, blk.lda, u01, blk.lda, c_tiles.data(),
                                    packed_a.data(), packed_b.data(), tri_diag.data()
                                );
                            }
#        ifdef _OPENMP
#            pragma omp single
#        endif
                            {
                                lauum_upper_local(
                                    ib, u11, blk.lda, c_tiles.data(), packed_a.data(), packed_b.data(), tri_diag.data()
                                );
                            }
                            if (tail > 0U)
                            {
                                const T* const u12 = blk.t22 + ((i + ib) * blk.lda) + i;
                                const T* const u02 = blk.t22 + ((i + ib) * blk.lda);
                                const std::size_t n_ib = (ib + k_blas3_nc - 1U) / k_blas3_nc;
                                const std::size_t n_row_strips = (i > 0U) ? ((i + k_blas3_mc - 1U) / k_blas3_mc) : 0U;
                                const std::size_t row_group = select_strip_group(n_row_strips);
                                const std::size_t n_rg = (i > 0U) ? ((n_row_strips + row_group - 1U) / row_group) : 0U;
                                const std::size_t rect_tasks = n_ib * n_rg;
                                const std::size_t tri_tasks = (n_ib * (n_ib + 1U)) / 2U;
                                const std::size_t total_tasks = rect_tasks + tri_tasks;
                                const auto total_tasks_s = static_cast<std::ptrdiff_t>(total_tasks);
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                                for (std::ptrdiff_t task_s = 0; task_s < total_tasks_s; ++task_s)
                                {
                                    const auto task = static_cast<std::size_t>(task_s);
                                    if (task < rect_tasks)
                                    {
                                        const std::size_t c_sub = task / n_rg;
                                        const std::size_t rg = task % n_rg;
                                        const std::size_t c_off = c_sub * k_blas3_nc;
                                        const std::size_t cn = std::min(k_blas3_nc, ib - c_off);
                                        const std::size_t s_begin = rg * row_group;
                                        const std::size_t g_cnt = std::min(row_group, n_row_strips - s_begin);
                                        for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                                        {
                                            const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                                            pack_panel_b_colmajor_t(
                                                u12 + (kb * blk.lda) + c_off, blk.lda, bs, cn, packed_b.data()
                                            );
                                            for (std::size_t g = 0U; g < g_cnt; ++g)
                                            {
                                                const std::size_t rb = (s_begin + g) * k_blas3_mc;
                                                const std::size_t rm = std::min(k_blas3_mc, i - rb);
                                                pack_panel_a_colmajor(
                                                    u02 + (kb * blk.lda) + rb, blk.lda, rm, bs, packed_a.data()
                                                );
                                                gemm_packed_add(
                                                    rm, cn, bs, packed_a.data(), packed_b.data(),
                                                    u01 + (c_off * blk.lda) + rb, blk.lda
                                                );
                                            }
                                        }
                                    }
                                    else
                                    {
                                        const std::size_t tri_idx = task - rect_tasks;
                                        const auto coords = lower_tile_coords(tri_idx, n_ib);
                                        const std::size_t bi = coords.col_block;
                                        const std::size_t bj = coords.row_block;
                                        const std::size_t r_off = bi * k_blas3_mc;
                                        const std::size_t c_off = bj * k_blas3_mc;
                                        const std::size_t rm = std::min(k_blas3_mc, ib - r_off);
                                        const std::size_t cn = std::min(k_blas3_mc, ib - c_off);
                                        for (std::size_t kb = 0U; kb < tail; kb += k_blas3_kc)
                                        {
                                            const std::size_t bs = std::min(k_blas3_kc, tail - kb);
                                            pack_panel_a_colmajor(
                                                u12 + (kb * blk.lda) + r_off, blk.lda, rm, bs, packed_a.data()
                                            );
                                            pack_panel_b_colmajor_t(
                                                u12 + (kb * blk.lda) + c_off, blk.lda, bs, cn, packed_b.data()
                                            );
                                            T* const dst = u11 + (c_off * blk.lda) + r_off;
                                            if (bi == bj)
                                            {
                                                syrk_packed_upper_diag_add(
                                                    rm, bs, packed_a.data(), packed_b.data(), dst, blk.lda
                                                );
                                            }
                                            else
                                            {
                                                gemm_packed_add(
                                                    rm, cn, bs, packed_a.data(), packed_b.data(), dst, blk.lda
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Phase 3: W <- alpha * alpha^T - P across lower/upper RFP storage blocks.
                    const auto n1_s = static_cast<std::ptrdiff_t>(blk.n1);
                    const auto k_s = static_cast<std::ptrdiff_t>(blk.k);
#        ifdef _OPENMP
#            pragma omp for schedule(static)
#        endif
                    for (std::ptrdiff_t c = 0; c < n1_s; ++c)
                    {
                        const auto col = static_cast<std::size_t>(c);
                        const T alpha_j = alpha[col];
                        T* const w_col = blk.a11 + (col * blk.lda);
                        for (std::size_t row = col; row < n; ++row)
                        {
                            w_col[row] = scalar_fmadd(alpha[row], alpha_j, -w_col[row]);
                        }
                    }
#        ifdef _OPENMP
#            pragma omp for schedule(static)
#        endif
                    for (std::ptrdiff_t r = 0; r < k_s; ++r)
                    {
                        const auto r2 = static_cast<std::size_t>(r);
                        const T alpha_r = alpha[blk.n1 + r2];
                        T* const t_col = blk.t22 + (r2 * blk.lda);
                        for (std::size_t c2 = 0U; c2 <= r2; ++c2)
                        {
                            t_col[c2] = scalar_fmadd(alpha_r, alpha[blk.n1 + c2], -t_col[c2]);
                        }
                    }
                }
            }
            return ok;
        }

        /// @brief Shared maximum strip width for BuiltIn out-of-place RFP inversion.
        inline constexpr std::size_t k_rfp_max_strip_w = 24U;

        /// @brief Diagonal sub-block width for inline triangular solves inside RFP strip inversion.
        inline constexpr std::size_t k_rfp_tri_block = 16U;

        /// @brief Inverts columns `[cb, ce)` of `[L11; L21]` into normal lower RFP scratch `z_blk`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Total RFP matrix order.
        /// @param[in] l_blk Read-only RFP blocks for Cholesky factor `L`.
        /// @param[out] z_blk Writable RFP blocks receiving columns `[cb, ce)` of `Z = L^{-1}`.
        /// @param[in] cb Inclusive starting column in `A11`/`A21`.
        /// @param[in] ce Exclusive ending column in `A11`/`A21` (`ce - cb <= k_rfp_max_strip_w`).
        /// @param[out] packed_a Per-thread packed-A buffer (`>= k_blas3_pack_a_cap<T>`).
        /// @param[out] packed_b Per-thread packed-B buffer (`>= k_blas3_pack_b_cap`).
        /// @return True on success, false if any diagonal entry is non-positive or non-finite.
        template <typename T>
        [[nodiscard]] bool builtin_rfp_invert_left_strip(
            std::size_t n,
            const BuiltinRfpBlocks<const T>& l_blk,
            const BuiltinRfpBlocks<T>& z_blk,
            std::size_t cb,
            std::size_t ce,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            const std::size_t cw = ce - cb;
            const std::size_t lda = l_blk.lda;
            alignas(64) std::array<T, k_rfp_max_strip_w * k_rfp_max_strip_w> z_diag{};
            for (std::size_t c = 0U; c < cw; ++c)
            {
                const std::size_t jc = cb + c;
                const T* const l_col = l_blk.a11 + (jc * lda);
                const T diag = l_col[jc];
                if (!std::isfinite(diag) || diag <= T{0})
                {
                    return false;
                }
                T* const z_col = z_diag.data() + (c * cw);
                const T z_jj = T{1} / diag;
                z_col[c] = z_jj;
                for (std::size_t r = c + 1U; r < cw; ++r)
                {
                    z_col[r] = -(l_col[cb + r] * z_jj);
                }
                for (std::size_t p = c + 1U; p < cw; ++p)
                {
                    const T* const lp = l_blk.a11 + ((cb + p) * lda);
                    const T p_diag = lp[cb + p];
                    if (!std::isfinite(p_diag) || p_diag <= T{0})
                    {
                        return false;
                    }
                    const T z_pc = z_col[p] / p_diag;
                    z_col[p] = z_pc;
                    for (std::size_t r = p + 1U; r < cw; ++r)
                    {
                        z_col[r] = scalar_fnmadd(lp[cb + r], z_pc, z_col[r]);
                    }
                }
            }

            // Write only the lower triangle of Z11[cb:ce, cb:ce] so disjoint t22 storage is untouched.
            for (std::size_t c = 0U; c < cw; ++c)
            {
                const T* const src_col = z_diag.data() + (c * cw);
                T* const dst_col = z_blk.a11 + ((cb + c) * lda);
                std::copy_n(src_col + c, cw - c, dst_col + cb + c);
            }

            // Compute trailing rows [ce, n) covering lower L11 rows and rectangular L21 in one contiguous pass.
            if (ce < n)
            {
                for (std::size_t c = 0U; c < cw; ++c)
                {
                    std::fill_n(z_blk.a11 + ((cb + c) * lda) + ce, n - ce, T{0});
                }
                pack_panel_b_colmajor(z_diag.data(), cw, cw, cw, packed_b, 0U);
                for (std::size_t ib = ce; ib < n; ib += k_blas3_mc)
                {
                    const std::size_t rm = std::min(k_blas3_mc, n - ib);
                    pack_panel_a_colmajor(l_blk.a11 + (cb * lda) + ib, lda, rm, cw, packed_a);
                    gemm_packed_sub(rm, cw, cw, packed_a, packed_b, z_blk.a11 + (cb * lda) + ib, lda);
                }
            }

            // Solve remaining L11[ce:n1, ce:n1] and update L21 in one combined pass over contiguous [L11; L21].
            for (std::size_t pb = ce; pb < l_blk.n1; pb += k_rfp_tri_block)
            {
                const std::size_t bm = std::min(k_rfp_tri_block, l_blk.n1 - pb);
                for (std::size_t p = 0U; p < bm; ++p)
                {
                    const T diag = l_blk.a11[((pb + p) * lda) + pb + p];
                    if (!std::isfinite(diag) || diag <= T{0})
                    {
                        return false;
                    }
                }
                for (std::size_t c = 0U; c < cw; ++c)
                {
                    T* const x_col = z_blk.a11 + ((cb + c) * lda) + pb;
                    for (std::size_t p = 0U; p < bm; ++p)
                    {
                        const T* const lp = l_blk.a11 + ((pb + p) * lda) + pb;
                        const T xp = x_col[p] / lp[p];
                        x_col[p] = xp;
                        for (std::size_t r = p + 1U; r < bm; ++r)
                        {
                            x_col[r] = scalar_fnmadd(lp[r], xp, x_col[r]);
                        }
                    }
                }
                const std::size_t row_next = pb + bm;
                if (row_next < n)
                {
                    pack_panel_b_colmajor(z_blk.a11 + (cb * lda) + pb, lda, bm, cw, packed_b, 0U);
                    for (std::size_t ib = row_next; ib < n; ib += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, n - ib);
                        pack_panel_a_colmajor(l_blk.a11 + (pb * lda) + ib, lda, rm, bm, packed_a);
                        gemm_packed_sub(rm, cw, bm, packed_a, packed_b, z_blk.a11 + (cb * lda) + ib, lda);
                    }
                }
            }

            // Solve L22 * Z21[:, cb:ce] = T22^T * Z21[:, cb:ce] via forward substitution + packed transpose GEMM.
            for (std::size_t pb = 0U; pb < l_blk.k; pb += k_rfp_tri_block)
            {
                const std::size_t bm = std::min(k_rfp_tri_block, l_blk.k - pb);
                for (std::size_t r = 0U; r < bm; ++r)
                {
                    const T diag = l_blk.t22[((pb + r) * lda) + pb + r];
                    if (!std::isfinite(diag) || diag <= T{0})
                    {
                        return false;
                    }
                }
                for (std::size_t c = 0U; c < cw; ++c)
                {
                    T* const x_col = z_blk.a21 + ((cb + c) * lda) + pb;
                    for (std::size_t r = 0U; r < bm; ++r)
                    {
                        const T* const t_col = l_blk.t22 + ((pb + r) * lda) + pb;
                        T sum = x_col[r];
                        for (std::size_t q = 0U; q < r; ++q)
                        {
                            sum = scalar_fnmadd(t_col[q], x_col[q], sum);
                        }
                        x_col[r] = sum / t_col[r];
                    }
                }
                const std::size_t row_next = pb + bm;
                if (row_next < l_blk.k)
                {
                    pack_panel_b_colmajor(z_blk.a21 + (cb * lda) + pb, lda, bm, cw, packed_b, 0U);
                    for (std::size_t ib = row_next; ib < l_blk.k; ib += k_blas3_mc)
                    {
                        const std::size_t rm = std::min(k_blas3_mc, l_blk.k - ib);
                        pack_panel_a_transpose(l_blk.t22 + (ib * lda) + pb, lda, rm, bm, packed_a, 0U);
                        gemm_packed_sub(rm, cw, bm, packed_a, packed_b, z_blk.a21 + (cb * lda) + ib, lda);
                    }
                }
            }
            return true;
        }

        /// @brief Inverts upper-triangular columns `[cb, ce)` of `T22 = L22^T` into `z_blk.t22`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] l_blk Read-only RFP blocks for Cholesky factor `L`.
        /// @param[out] z_blk Writable RFP blocks receiving columns `[cb, ce)` of `V22 = T22^{-1} = Z22^T`.
        /// @param[in] cb Inclusive starting column in `T22`.
        /// @param[in] ce Exclusive ending column in `T22` (`ce - cb <= k_rfp_max_strip_w`).
        /// @param[out] packed_a Per-thread packed-A buffer (`>= k_blas3_pack_a_cap<T>`).
        /// @param[out] packed_b Per-thread packed-B buffer (`>= k_blas3_pack_b_cap`).
        /// @return True on success, false if any diagonal entry is non-positive or non-finite.
        template <typename T>
        [[nodiscard]] bool builtin_rfp_invert_t22_strip(
            const BuiltinRfpBlocks<const T>& l_blk,
            const BuiltinRfpBlocks<T>& z_blk,
            std::size_t cb,
            std::size_t ce,
            T* packed_a,
            T* packed_b
        ) noexcept
        {
            const std::size_t cw = ce - cb;
            const std::size_t lda = l_blk.lda;
            alignas(64) std::array<T, k_rfp_max_strip_w * k_rfp_max_strip_w> v_diag{};
            for (std::size_t c = 0U; c < cw; ++c)
            {
                const std::size_t jc = cb + c;
                const T* const t_col = l_blk.t22 + (jc * lda);
                const T diag = t_col[jc];
                if (!std::isfinite(diag) || diag <= T{0})
                {
                    return false;
                }
                T* const v_col = v_diag.data() + (c * cw);
                const T v_cc = T{1} / diag;
                v_col[c] = v_cc;
                for (std::size_t r = 0U; r < c; ++r)
                {
                    v_col[r] = -(t_col[cb + r] * v_cc);
                }
                for (std::size_t p_rev = c; p_rev > 0U; --p_rev)
                {
                    const std::size_t p = p_rev - 1U;
                    const T* const tp = l_blk.t22 + ((cb + p) * lda);
                    const T v_pc = v_col[p] / tp[cb + p];
                    v_col[p] = v_pc;
                    for (std::size_t r = 0U; r < p; ++r)
                    {
                        v_col[r] = scalar_fnmadd(tp[cb + r], v_pc, v_col[r]);
                    }
                }
            }

            for (std::size_t c = 0U; c < cw; ++c)
            {
                const T* const src_col = v_diag.data() + (c * cw);
                T* const dst_col = z_blk.t22 + ((cb + c) * lda) + cb;
                std::copy_n(src_col, c + 1U, dst_col);
            }

            if (cb > 0U)
            {
                for (std::size_t c = 0U; c < cw; ++c)
                {
                    std::fill_n(z_blk.t22 + ((cb + c) * lda), cb, T{0});
                }
                pack_panel_b_colmajor(v_diag.data(), cw, cw, cw, packed_b, 0U);
                for (std::size_t ib = 0U; ib < cb; ib += k_blas3_mc)
                {
                    const std::size_t rm = std::min(k_blas3_mc, cb - ib);
                    pack_panel_a_colmajor(l_blk.t22 + (cb * lda) + ib, lda, rm, cw, packed_a);
                    gemm_packed_sub(rm, cw, cw, packed_a, packed_b, z_blk.t22 + (cb * lda) + ib, lda);
                }

                for (std::size_t pb_end = cb; pb_end > 0U;)
                {
                    const std::size_t bm = std::min(k_rfp_tri_block, pb_end);
                    const std::size_t pb = pb_end - bm;
                    for (std::size_t q = 0U; q < bm; ++q)
                    {
                        const T diag = l_blk.t22[((pb + q) * lda) + pb + q];
                        if (!std::isfinite(diag) || diag <= T{0})
                        {
                            return false;
                        }
                    }
                    for (std::size_t c = 0U; c < cw; ++c)
                    {
                        T* const x_col = z_blk.t22 + ((cb + c) * lda) + pb;
                        for (std::size_t p_rev = bm; p_rev > 0U; --p_rev)
                        {
                            const std::size_t q = p_rev - 1U;
                            const T* const t_col = l_blk.t22 + ((pb + q) * lda) + pb;
                            const T xq = x_col[q] / t_col[q];
                            x_col[q] = xq;
                            for (std::size_t r = 0U; r < q; ++r)
                            {
                                x_col[r] = scalar_fnmadd(t_col[r], xq, x_col[r]);
                            }
                        }
                    }
                    if (pb > 0U)
                    {
                        pack_panel_b_colmajor(z_blk.t22 + (cb * lda) + pb, lda, bm, cw, packed_b, 0U);
                        for (std::size_t ib = 0U; ib < pb; ib += k_blas3_mc)
                        {
                            const std::size_t rm = std::min(k_blas3_mc, pb - ib);
                            pack_panel_a_colmajor(l_blk.t22 + (pb * lda) + ib, lda, rm, bm, packed_a);
                            gemm_packed_sub(rm, cw, bm, packed_a, packed_b, z_blk.t22 + (cb * lda) + ib, lda);
                        }
                    }
                    pb_end = pb;
                }
            }
            return true;
        }

        /// @brief Copies an upper-triangular submatrix block `[0, rows) x [0, cols)` into contiguous column-major
        /// scratch without reading strictly lower entries.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] src Top-left pointer in column-major upper-triangular matrix `T22`.
        /// @param[in] lda Leading dimension of `src`.
        /// @param[in] rows Row count (`<= k_blas3_mc`).
        /// @param[in] cols Column count (`<= k_blas3_kc`).
        /// @param[out] dst Dense `rows x cols` destination with stride `rows`.
        template <typename T>
        inline void copy_upper_diag_masked(
            const T* src, std::size_t lda, std::size_t rows, std::size_t cols, T* dst
        ) noexcept
        {
            for (std::size_t p = 0U; p < cols; ++p)
            {
                const T* const s_col = src + (p * lda);
                T* const d_col = dst + (p * rows);
                const std::size_t upper_rows = std::min(p + 1U, rows);
                std::copy_n(s_col, upper_rows, d_col);
                if (upper_rows < rows)
                {
                    std::fill_n(d_col + upper_rows, rows - upper_rows, T{0});
                }
            }
        }

        /// @brief Computes one Stage-2 tile of `W = alpha * alpha^T - Z^T Z` into `w_blk`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Total RFP matrix order.
        /// @param[in] z_blk Read-only inverted RFP blocks storing `Z11`, `Z21`, and `V22 = Z22^T`.
        /// @param[out] w_blk Writable RFP blocks receiving symmetric `W`.
        /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
        /// @param[in] tile Block dimension (`<= k_blas3_mc`).
        /// @param[in] t Linear tile index across `A11`, `A21`, and `T22`.
        /// @param[in] tiles_a11 Tile count in `A11`.
        /// @param[in] tiles_a21 Tile count in `A21`.
        /// @param[in] n_b1 Block count along `n1`.
        /// @param[in] n_bk Block count along `k`.
        /// @param[out] c_tile Per-thread accumulator tile (`>= k_blas3_mc * k_blas3_nc`).
        /// @param[out] packed_a Per-thread packed-A buffer (`>= k_blas3_pack_a_cap<T>`).
        /// @param[out] packed_b Per-thread packed-B buffer (`>= k_blas3_pack_b_cap`).
        /// @param[out] tri_buf Per-thread upper-masked staging buffer (`>= k_blas3_mc * k_blas3_kc`).
        template <typename T>
        void builtin_rfp_contract_w_tile(
            std::size_t n,
            const BuiltinRfpBlocks<const T>& z_blk,
            const BuiltinRfpBlocks<T>& w_blk,
            const T* alpha,
            std::size_t tile,
            std::size_t t,
            std::size_t tiles_a11,
            std::size_t tiles_a21,
            std::size_t n_b1,
            std::size_t n_bk,
            T* c_tile,
            T* packed_a,
            T* packed_b,
            T* tri_buf
        ) noexcept
        {
            const std::size_t lda = z_blk.lda;
            if (t < tiles_a11)
            {
                const auto coords = lower_tile_coords(t, n_b1);
                const std::size_t bi = coords.row_block;
                const std::size_t bj = coords.col_block;
                const std::size_t ib = bi * tile;
                const std::size_t jb = bj * tile;
                const std::size_t rm = std::min(tile, z_blk.n1 - ib);
                const std::size_t cn = std::min(tile, z_blk.n1 - jb);
                std::fill_n(c_tile, rm * cn, T{0});
                for (std::size_t kb = ib; kb < n; kb += k_blas3_kc)
                {
                    const std::size_t bs = std::min(k_blas3_kc, n - kb);
                    pack_panel_a_transpose(z_blk.a11 + (ib * lda) + kb, lda, rm, bs, packed_a, (kb == ib) ? rm : 0U);
                    pack_panel_b_colmajor(z_blk.a11 + (jb * lda) + kb, lda, bs, cn, packed_b, (kb == jb) ? cn : 0U);
                    gemm_packed_add(rm, cn, bs, packed_a, packed_b, c_tile, rm);
                }
                for (std::size_t c = 0U; c < cn; ++c)
                {
                    const std::size_t col = jb + c;
                    const T alpha_j = alpha[col];
                    const std::size_t r_start = (bi == bj) ? c : 0U;
                    const T* const tile_col = c_tile + (c * rm);
                    T* const w_col = w_blk.a11 + (col * lda);
                    for (std::size_t r = r_start; r < rm; ++r)
                    {
                        const std::size_t row = ib + r;
                        w_col[row] = scalar_fmadd(alpha[row], alpha_j, -tile_col[r]);
                    }
                }
                return;
            }

            if (t < tiles_a11 + tiles_a21)
            {
                const std::size_t idx = t - tiles_a11;
                const std::size_t bi = idx % n_bk;
                const std::size_t bj = idx / n_bk;
                const std::size_t ib = bi * tile;
                const std::size_t jb = bj * tile;
                const std::size_t rm = std::min(tile, z_blk.k - ib);
                const std::size_t cn = std::min(tile, z_blk.n1 - jb);
                std::fill_n(c_tile, rm * cn, T{0});
                for (std::size_t kb = ib; kb < z_blk.k; kb += k_blas3_kc)
                {
                    const std::size_t bs = std::min(k_blas3_kc, z_blk.k - kb);
                    if (kb == ib)
                    {
                        copy_upper_diag_masked(z_blk.t22 + (ib * lda) + ib, lda, rm, bs, tri_buf);
                        pack_panel_a_colmajor(tri_buf, rm, rm, bs, packed_a);
                    }
                    else
                    {
                        pack_panel_a_colmajor(z_blk.t22 + (kb * lda) + ib, lda, rm, bs, packed_a);
                    }
                    pack_panel_b_colmajor(z_blk.a21 + (jb * lda) + kb, lda, bs, cn, packed_b, 0U);
                    gemm_packed_add(rm, cn, bs, packed_a, packed_b, c_tile, rm);
                }
                for (std::size_t c = 0U; c < cn; ++c)
                {
                    const std::size_t col = jb + c;
                    const T alpha_j = alpha[col];
                    const T* const tile_col = c_tile + (c * rm);
                    T* const w_col = w_blk.a21 + (col * lda) + ib;
                    for (std::size_t r = 0U; r < rm; ++r)
                    {
                        w_col[r] = scalar_fmadd(alpha[z_blk.n1 + ib + r], alpha_j, -tile_col[r]);
                    }
                }
                return;
            }

            const std::size_t idx = t - tiles_a11 - tiles_a21;
            const auto coords = lower_tile_coords(idx, n_bk);
            const std::size_t bi = coords.col_block;
            const std::size_t bj = coords.row_block;
            const std::size_t ib = bi * tile;
            const std::size_t jb = bj * tile;
            const std::size_t rm = std::min(tile, z_blk.k - ib);
            const std::size_t cn = std::min(tile, z_blk.k - jb);
            std::fill_n(c_tile, rm * cn, T{0});
            for (std::size_t kb = jb; kb < z_blk.k; kb += k_blas3_kc)
            {
                const std::size_t bs = std::min(k_blas3_kc, z_blk.k - kb);
                if (bi == bj && kb == jb)
                {
                    copy_upper_diag_masked(z_blk.t22 + (jb * lda) + ib, lda, rm, bs, tri_buf);
                    pack_panel_a_colmajor(tri_buf, rm, rm, bs, packed_a);
                    pack_panel_b_colmajor_t(tri_buf, cn, bs, cn, packed_b);
                }
                else
                {
                    pack_panel_a_colmajor(z_blk.t22 + (kb * lda) + ib, lda, rm, bs, packed_a);
                    if (kb == jb)
                    {
                        copy_upper_diag_masked(z_blk.t22 + (jb * lda) + jb, lda, cn, bs, tri_buf);
                        pack_panel_b_colmajor_t(tri_buf, cn, bs, cn, packed_b);
                    }
                    else
                    {
                        pack_panel_b_colmajor_t(z_blk.t22 + (kb * lda) + jb, lda, bs, cn, packed_b);
                    }
                }
                gemm_packed_add(rm, cn, bs, packed_a, packed_b, c_tile, rm);
            }
            for (std::size_t c = 0U; c < cn; ++c)
            {
                const std::size_t col = jb + c;
                const T alpha_c = alpha[z_blk.n1 + col];
                const std::size_t r_end = (bi == bj) ? (c + 1U) : rm;
                const T* const tile_col = c_tile + (c * rm);
                T* const w_col = w_blk.t22 + (col * lda) + ib;
                for (std::size_t r = 0U; r < r_end; ++r)
                {
                    w_col[r] = scalar_fmadd(alpha[z_blk.n1 + ib + r], alpha_c, -tile_col[r]);
                }
            }
        }

        /// @brief BuiltIn 2-barrier out-of-place RFP `W = alpha * alpha^T - (L L^T)^{-1}` via RFP scratch `z_rfp`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order (`>= 1`).
        /// @param[in] l_rfp Read-only normal lower RFP factor `L`.
        /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
        /// @param[out] z_rfp Non-aliasing normal lower RFP scratch overwritten with `L^{-1}`.
        /// @param[out] w_rfp Normal lower RFP output receiving `W` (may alias `l_rfp`).
        /// @return True on success, false if any diagonal entry is non-positive or non-finite.
        template <typename T>
        [[nodiscard]] bool builtin_rfp_compute_w_with_scratch_impl(
            std::size_t n, const T* l_rfp, const T* alpha, T* z_rfp, T* w_rfp
        ) noexcept
        {
            const auto l_blk = split_rfp_blocks(n, l_rfp);
            const auto z_blk = split_rfp_blocks(n, z_rfp);
            const auto z_cref = split_rfp_blocks(n, static_cast<const T*>(z_rfp));
            const auto w_blk = split_rfp_blocks(n, w_rfp);

            const std::size_t col_block = (n >= 768U) ? 24U : 16U;
            const std::size_t n_strips_1 = (l_blk.n1 + col_block - 1U) / col_block;
            const std::size_t n_strips_2 = (l_blk.k + col_block - 1U) / col_block;
            const auto total_strips_s = static_cast<std::ptrdiff_t>(n_strips_1 + n_strips_2);

            const std::size_t tile = (n >= 768U) ? k_blas3_mc : 24U;
            const std::size_t n_b1 = (l_blk.n1 + tile - 1U) / tile;
            const std::size_t n_bk = (l_blk.k + tile - 1U) / tile;
            const std::size_t tiles_a11 = (n_b1 * (n_b1 + 1U)) / 2U;
            const std::size_t tiles_a21 = n_bk * n_b1;
            const std::size_t tiles_t22 = (n_bk * (n_bk + 1U)) / 2U;
            const auto total_tiles_s = static_cast<std::ptrdiff_t>(tiles_a11 + tiles_a21 + tiles_t22);

            const std::size_t nt = rfp_select_num_threads(n);
            std::atomic<bool> ok{true};
#        ifdef _OPENMP
#            pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt))                                        \
                shared(n, l_blk, z_blk, z_cref, w_blk, alpha, col_block, n_strips_1, total_strips_s, tile, n_b1, n_bk, \
                        tiles_a11, tiles_a21, total_tiles_s, ok)
#        else
            (void)nt;
#        endif
            {
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};

#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                for (std::ptrdiff_t s_s = 0; s_s < total_strips_s; ++s_s)
                {
                    if (!ok.load(std::memory_order_relaxed))
                    {
                        continue;
                    }
                    const auto s_idx = static_cast<std::size_t>(s_s);
                    bool strip_ok = true;
                    if (s_idx < n_strips_1)
                    {
                        const std::size_t cb = s_idx * col_block;
                        const std::size_t ce = std::min(cb + col_block, l_blk.n1);
                        strip_ok =
                            builtin_rfp_invert_left_strip(n, l_blk, z_blk, cb, ce, packed_a.data(), packed_b.data());
                    }
                    else
                    {
                        const std::size_t cb = (s_idx - n_strips_1) * col_block;
                        const std::size_t ce = std::min(cb + col_block, l_blk.k);
                        strip_ok = builtin_rfp_invert_t22_strip(l_blk, z_blk, cb, ce, packed_a.data(), packed_b.data());
                    }
                    if (!strip_ok)
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }

                if (ok.load(std::memory_order_relaxed))
                {
                    alignas(64) std::array<T, k_blas3_mc * k_blas3_nc> c_tile{};
                    alignas(64) std::array<T, k_blas3_mc * k_blas3_kc> tri_buf{};
#        ifdef _OPENMP
#            pragma omp for schedule(dynamic, 1)
#        endif
                    for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                    {
                        builtin_rfp_contract_w_tile(
                            n, z_cref, w_blk, alpha, tile, static_cast<std::size_t>(t_s), tiles_a11, tiles_a21, n_b1,
                            n_bk, c_tile.data(), packed_a.data(), packed_b.data(), tri_buf.data()
                        );
                    }
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

        /// @brief BuiltIn single-region parallel RFP Cholesky factorization `A = L L^T`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] arf Normal lower RFP matrix overwritten in place with `L`.
        /// @return Zero on success, or 1-based failing column index.
        template <typename T> [[nodiscard]] std::size_t builtin_rfp_cholesky_in_place(std::size_t n, T* arf) noexcept
        {
            const auto blk = split_rfp_blocks(n, arf);
            if (n < 128U)
            {
                const std::size_t f1 = builtin_cholesky_lower_impl(blk.n1, blk.a11, blk.lda);
                if (f1 != 0U || blk.k == 0U)
                {
                    return f1;
                }
                builtin_trsm_lower_right_impl(true, false, blk.k, blk.n1, T{1}, blk.a11, blk.lda, blk.a21, blk.lda);
                builtin_syrk_upper_impl(false, blk.k, blk.n1, T{-1}, blk.a21, blk.lda, T{1}, blk.t22, blk.lda);
                const std::size_t f2 = builtin_cholesky_upper_impl(blk.k, blk.t22, blk.lda);
                return (f2 == 0U || f2 == std::numeric_limits<std::size_t>::max()) ? f2 : (blk.n1 + f2);
            }
            std::size_t f1 = 0U;
            std::size_t f2 = 0U;
            MatrixMut<T> a11_mut(blk.a11, blk.n1, blk.n1, blk.lda);
            MatrixMut<T> t22_mut(blk.t22, blk.k, blk.k, blk.lda);
            const std::size_t nt = rfp_select_num_threads(n);
#        ifdef _OPENMP
#            pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt)) shared(blk, a11_mut, t22_mut, f1, f2)
#        else
            (void)nt;
#        endif
            {
                alignas(64) std::array<T, 3U * k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                builtin_cholesky_lower_parallel_body(a11_mut, f1, packed_a.data(), packed_b.data());
                if (f1 == 0U && blk.k > 0U)
                {
                    builtin_trsm_lower_right_parallel_body(
                        true, false, blk.k, blk.n1, T{1}, blk.a11, blk.lda, blk.a21, blk.lda, packed_a.data(),
                        packed_b.data()
                    );
                    builtin_syrk_direct_parallel_body<true, false>(
                        false, blk.k, blk.n1, blk.a21, blk.lda, blk.t22, blk.lda, packed_a.data(), packed_b.data()
                    );
                    builtin_cholesky_upper_parallel_body(t22_mut, f2, packed_a.data(), packed_b.data());
                }
            }
            if (f1 != 0U)
            {
                return f1;
            }
            if (f2 != 0U)
            {
                return (f2 == std::numeric_limits<std::size_t>::max()) ? f2 : (blk.n1 + f2);
            }
            return 0U;
        }

#    endif  // CXXGPR_HAS_BLAS_BUILTIN

        /// @brief BuiltIn parallel 2-stage SIMD implementation of `blas_compute_w_lower`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in] l_ptr Square n x n lower Cholesky factor column-major pointer.
        /// @param[in] ldl Leading dimension of L.
        /// @param[in] alpha Solved weight vector A^-1 y of length n.
        /// @param[out] z_ptr Preallocated n x n scratch matrix overwritten with Z = L^-1.
        /// @param[in] ldz Leading dimension of z_scratch.
        /// @param[out] w_ptr Preallocated n x n output matrix receiving lower-triangular W (may alias L).
        /// @param[in] ldw Leading dimension of w_out.
        template <typename T>
        void builtin_compute_w_lower_impl(
            std::size_t n,
            const T* l_ptr,
            std::size_t ldl,
            const T* alpha,
            T* z_ptr,
            std::size_t ldz,
            T* w_ptr,
            std::size_t ldw
        ) noexcept
        {
            const MatrixRef<T> l(l_ptr, n, n, ldl);
            MatrixMut<T> z_scratch(z_ptr, n, n, ldz);
            MatrixMut<T> w_out(w_ptr, n, n, ldw);

            if (n >= 384U)
            {
                const std::size_t col_block = (n >= 768U) ? 24U : 12U;
                const std::size_t n_col_blocks = (n + col_block - 1U) / col_block;
                const auto n_col_blocks_s = static_cast<std::ptrdiff_t>(n_col_blocks);
                const std::size_t tile = (n >= 768U) ? k_blas3_mc : 24U;
                const std::size_t n_tile_blocks = (n + tile - 1U) / tile;
                const std::size_t total_tiles = (n_tile_blocks * (n_tile_blocks + 1U)) / 2U;
                const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
#    ifdef _OPENMP
#        pragma omp parallel if (linalg::openmp_max_threads() > 1U)
#    endif
                {
#    ifdef _OPENMP
#        pragma omp for schedule(dynamic, 1)
#    endif
                    for (std::ptrdiff_t b = 0; b < n_col_blocks_s; ++b)
                    {
                        const std::size_t col_begin = static_cast<std::size_t>(b) * col_block;
                        const std::size_t col_end = std::min(col_begin + col_block, n);
                        invert_lower_col_strip_packed(l, z_scratch, col_begin, col_end);
                    }

                    alignas(64) std::array<T, k_blas3_mc * k_blas3_nc> c_tile{};
                    alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                    alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
#    ifdef _OPENMP
#        pragma omp for schedule(dynamic, 1)
#    endif
                    for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                    {
                        const auto coords = lower_tile_coords(static_cast<std::size_t>(t_s), n_tile_blocks);
                        const std::size_t bi = coords.row_block;
                        const std::size_t bj = coords.col_block;
                        const std::size_t ib = bi * tile;
                        const std::size_t jb = bj * tile;
                        const std::size_t rm = std::min(tile, n - ib);
                        const std::size_t cn = std::min(tile, n - jb);
                        std::fill_n(c_tile.data(), rm * cn, T{0});

                        for (std::size_t kb = ib; kb < n; kb += k_blas3_kc)
                        {
                            const std::size_t bs = std::min(k_blas3_kc, n - kb);
                            pack_panel_a_transpose(
                                &z_scratch(kb, ib), z_scratch.col_stride(), rm, bs, packed_a.data(),
                                (kb == ib) ? rm : 0U
                            );
                            pack_panel_b_colmajor(
                                &z_scratch(kb, jb), z_scratch.col_stride(), bs, cn, packed_b.data(),
                                (kb == jb) ? cn : 0U
                            );
                            gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), c_tile.data(), rm);
                        }

                        for (std::size_t c = 0U; c < cn; ++c)
                        {
                            const std::size_t col = jb + c;
                            const T alpha_j = alpha[col];
                            const std::size_t r_start = (bi == bj) ? c : 0U;
                            const T* const tile_col = c_tile.data() + (c * rm);
                            T* const w_col = w_out.col(col).data();
                            for (std::size_t r = r_start; r < rm; ++r)
                            {
                                const std::size_t row = ib + r;
                                w_col[row] = scalar_fmadd(alpha[row], alpha_j, -tile_col[r]);
                            }
                        }
                    }
                }
                return;
            }

            auto invert_range = [n, l, z_scratch](std::size_t col_begin, std::size_t col_end) mutable noexcept
            {
                constexpr std::size_t k_block = 32U;
                constexpr std::size_t row_tile = 256U;
                std::array<const T*, k_block> l_ptrs{};
                std::array<T, k_block> v0_arr{};
                std::array<T, k_block> v1_arr{};
                std::array<T, k_block> v2_arr{};
                std::array<T, k_block> v3_arr{};

                std::size_t j = col_begin;
                for (; j + 4U <= col_end; j += 4U)
                {
                    const std::size_t j0 = j;
                    const std::size_t j1 = j + 1U;
                    const std::size_t j2 = j + 2U;
                    const std::size_t j3 = j + 3U;
                    T* const z0 = z_scratch.col(j0).data();
                    T* const z1 = z_scratch.col(j1).data();
                    T* const z2 = z_scratch.col(j2).data();
                    T* const z3 = z_scratch.col(j3).data();

                    for (std::size_t c = 0U; c < 4U; ++c)
                    {
                        const std::size_t jc = j + c;
                        T* const zc = z_scratch.col(jc).data();
                        const T* const l_col_jc = l.col(jc).data();
                        const T z_jj = T{1} / l_col_jc[jc];
                        zc[jc] = z_jj;
                        scale_neg_set_simd(zc, l_col_jc, z_jj, jc + 1U, n);
                    }

                    for (std::size_t c = 0U; c < 3U; ++c)
                    {
                        const std::size_t jc = j + c;
                        T* const zc = z_scratch.col(jc).data();
                        const std::size_t lead_w = j3 - jc;
                        for (std::size_t p = 0U; p < lead_w; ++p)
                        {
                            const std::size_t k = jc + 1U + p;
                            const T* const lk = l.col(k).data();
                            const T zck = zc[k] / lk[k];
                            zc[k] = zck;
                            l_ptrs[p] = lk;
                            v0_arr[p] = zck;
                            for (std::size_t r = k + 1U; r <= j3; ++r)
                            {
                                zc[r] = scalar_fnmadd(lk[r], zck, zc[r]);
                            }
                        }
                        for (std::size_t r_start = j3 + 1U; r_start < n; r_start += row_tile)
                        {
                            const std::size_t r_stop = std::min(r_start + row_tile, n);
                            rank_k_update_1col_simd(zc, l_ptrs.data(), lead_w, v0_arr.data(), r_start, r_stop);
                        }
                    }

                    for (std::size_t kb = j3 + 1U; kb < n; kb += k_block)
                    {
                        const std::size_t ke = std::min(kb + k_block, n);
                        const std::size_t bs = ke - kb;
                        for (std::size_t p = 0U; p < bs; ++p)
                        {
                            const std::size_t k = kb + p;
                            const T* const lk = l.col(k).data();
                            const T lkk = lk[k];
                            const T v0p = z0[k] / lkk;
                            const T v1p = z1[k] / lkk;
                            const T v2p = z2[k] / lkk;
                            const T v3p = z3[k] / lkk;
                            z0[k] = v0p;
                            z1[k] = v1p;
                            z2[k] = v2p;
                            z3[k] = v3p;
                            l_ptrs[p] = lk;
                            v0_arr[p] = v0p;
                            v1_arr[p] = v1p;
                            v2_arr[p] = v2p;
                            v3_arr[p] = v3p;
                            for (std::size_t r = k + 1U; r < ke; ++r)
                            {
                                const T lrk = lk[r];
                                z0[r] = scalar_fnmadd(lrk, v0p, z0[r]);
                                z1[r] = scalar_fnmadd(lrk, v1p, z1[r]);
                                z2[r] = scalar_fnmadd(lrk, v2p, z2[r]);
                                z3[r] = scalar_fnmadd(lrk, v3p, z3[r]);
                            }
                        }
                        if (ke < n)
                        {
                            for (std::size_t r_start = ke; r_start < n; r_start += row_tile)
                            {
                                const std::size_t r_stop = std::min(r_start + row_tile, n);
                                rank_k_update_4cols_simd(
                                    z0, z1, z2, z3, l_ptrs.data(), bs, v0_arr.data(), v1_arr.data(), v2_arr.data(),
                                    v3_arr.data(), r_start, r_stop
                                );
                            }
                        }
                    }
                }

                for (; j < col_end; ++j)
                {
                    T* const z_col = z_scratch.col(j).data();
                    const T* const l_col_j = l.col(j).data();
                    const T z_jj = T{1} / l_col_j[j];
                    z_col[j] = z_jj;
                    scale_neg_set_simd(z_col, l_col_j, z_jj, j + 1U, n);
                    for (std::size_t kb = j + 1U; kb < n; kb += k_block)
                    {
                        const std::size_t ke = std::min(kb + k_block, n);
                        const std::size_t bs = ke - kb;
                        for (std::size_t p = 0U; p < bs; ++p)
                        {
                            const std::size_t k = kb + p;
                            const T* const lk = l.col(k).data();
                            const T z_kj = z_col[k] / lk[k];
                            z_col[k] = z_kj;
                            l_ptrs[p] = lk;
                            v0_arr[p] = z_kj;
                            for (std::size_t r = k + 1U; r < ke; ++r)
                            {
                                z_col[r] = scalar_fnmadd(lk[r], z_kj, z_col[r]);
                            }
                        }
                        if (ke < n)
                        {
                            for (std::size_t r_start = ke; r_start < n; r_start += row_tile)
                            {
                                const std::size_t r_stop = std::min(r_start + row_tile, n);
                                rank_k_update_1col_simd(z_col, l_ptrs.data(), bs, v0_arr.data(), r_start, r_stop);
                            }
                        }
                    }
                }
            };

            if (n >= 96U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, invert_range);
            }
            else
            {
                invert_range(0U, n);
            }

            auto contract_range =
                [n, alpha, z_scratch, w_out](std::size_t col_begin, std::size_t col_end) mutable noexcept
            {
                auto eval_single = [n, &alpha, &z_scratch, &w_out](std::size_t row, std::size_t col_idx) noexcept
                {
                    const T* const z_row = z_scratch.col(row).data();
                    const T* const z_col = z_scratch.col(col_idx).data();
                    const T acc = dot_1x1_simd(z_row + row, z_col + row, n - row);
                    w_out.col(col_idx)[row] = scalar_fmadd(alpha[row], alpha[col_idx], -acc);
                };

                auto finish_4rows = [&alpha](
                                        T* w_col, const T* z0, const T* z1, const T* z2, const T* zj, std::size_t i0,
                                        T alpha_j, T tail0, T tail1, T tail2, T tail3
                                    ) noexcept
                {
                    const std::size_t i1 = i0 + 1U;
                    const std::size_t i2 = i0 + 2U;
                    const std::size_t i3 = i0 + 3U;
                    const T sum0 =
                        scalar_fmadd(z0[i0], zj[i0], scalar_fmadd(z0[i1], zj[i1], scalar_fmadd(z0[i2], zj[i2], tail0)));
                    const T sum1 = scalar_fmadd(z1[i1], zj[i1], scalar_fmadd(z1[i2], zj[i2], tail1));
                    const T sum2 = scalar_fmadd(z2[i2], zj[i2], tail2);
                    w_col[i0] = scalar_fmadd(alpha[i0], alpha_j, -sum0);
                    w_col[i1] = scalar_fmadd(alpha[i1], alpha_j, -sum1);
                    w_col[i2] = scalar_fmadd(alpha[i2], alpha_j, -sum2);
                    w_col[i3] = scalar_fmadd(alpha[i3], alpha_j, -tail3);
                };

                auto eval_4x1 =
                    [n, &alpha, &z_scratch, &w_out, &finish_4rows](std::size_t row, std::size_t col_idx) noexcept
                {
                    const std::size_t i0 = row;
                    const std::size_t i1 = row + 1U;
                    const std::size_t i2 = row + 2U;
                    const std::size_t i3 = row + 3U;
                    const T* const z0 = z_scratch.col(i0).data();
                    const T* const z1 = z_scratch.col(i1).data();
                    const T* const z2 = z_scratch.col(i2).data();
                    const T* const z3 = z_scratch.col(i3).data();
                    const T* const zj = z_scratch.col(col_idx).data();
                    std::array<T, 4> tail_dots{};
                    dot_4x1_simd(z0 + i3, z1 + i3, z2 + i3, z3 + i3, zj + i3, n - i3, tail_dots);
                    finish_4rows(
                        w_out.col(col_idx).data(), z0, z1, z2, zj, i0, alpha[col_idx], tail_dots[0], tail_dots[1],
                        tail_dots[2], tail_dots[3]
                    );
                };

                std::size_t j = col_begin;
                for (; j + 2U <= col_end; j += 2U)
                {
                    const std::size_t j0 = j;
                    const std::size_t j1 = j + 1U;
                    const std::size_t r4_0 = std::min(n, (j0 + 3U) & ~std::size_t{3U});
                    const std::size_t r4_1 = std::min(n, (j1 + 3U) & ~std::size_t{3U});

                    for (std::size_t row = j0; row < r4_0; ++row)
                    {
                        eval_single(row, j0);
                    }
                    std::size_t row_pair_start = r4_1;
                    if (r4_0 < r4_1)
                    {
                        if (r4_0 + 4U <= n)
                        {
                            eval_4x1(r4_0, j0);
                        }
                        else
                        {
                            for (std::size_t row = r4_0; row < n; ++row)
                            {
                                eval_single(row, j0);
                            }
                            row_pair_start = n;
                        }
                    }
                    for (std::size_t row = j1; row < std::min(n, row_pair_start); ++row)
                    {
                        eval_single(row, j1);
                    }

                    const T* const z_j0 = z_scratch.col(j0).data();
                    const T* const z_j1 = z_scratch.col(j1).data();
                    T* const w_col0 = w_out.col(j0).data();
                    T* const w_col1 = w_out.col(j1).data();
                    const T alpha_j0 = alpha[j0];
                    const T alpha_j1 = alpha[j1];

                    std::size_t row = row_pair_start;
                    for (; row + 4U <= n; row += 4U)
                    {
                        const std::size_t i0 = row;
                        const std::size_t i1 = row + 1U;
                        const std::size_t i2 = row + 2U;
                        const std::size_t i3 = row + 3U;
                        const T* const z0 = z_scratch.col(i0).data();
                        const T* const z1 = z_scratch.col(i1).data();
                        const T* const z2 = z_scratch.col(i2).data();
                        const T* const z3 = z_scratch.col(i3).data();

                        std::array<std::array<T, 2>, 4> tail_dots{};
                        dot_4x2_simd(z0 + i3, z1 + i3, z2 + i3, z3 + i3, z_j0 + i3, z_j1 + i3, n - i3, tail_dots);

                        finish_4rows(
                            w_col0, z0, z1, z2, z_j0, i0, alpha_j0, tail_dots[0][0], tail_dots[1][0], tail_dots[2][0],
                            tail_dots[3][0]
                        );
                        finish_4rows(
                            w_col1, z0, z1, z2, z_j1, i0, alpha_j1, tail_dots[0][1], tail_dots[1][1], tail_dots[2][1],
                            tail_dots[3][1]
                        );
                    }
                    for (; row < n; ++row)
                    {
                        eval_single(row, j0);
                        eval_single(row, j1);
                    }
                }

                for (; j < col_end; ++j)
                {
                    const std::size_t r4 = std::min(n, (j + 3U) & ~std::size_t{3U});
                    for (std::size_t row = j; row < r4; ++row)
                    {
                        eval_single(row, j);
                    }
                    std::size_t row = r4;
                    for (; row + 4U <= n; row += 4U)
                    {
                        eval_4x1(row, j);
                    }
                    for (; row < n; ++row)
                    {
                        eval_single(row, j);
                    }
                }
            };
            if (n >= 96U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, contract_range);
            }
            else
            {
                contract_range(0U, n);
            }
        }

#endif  // CXXGPR_HAS_BUILTIN_SIMD_KERNELS

#ifdef CXXGPR_HAS_MKL

        /// @brief Computes lower-triangular W = alpha * alpha^T - A^-1 using MKL LAPACKE potri in 2/3 n^3 FLOPs.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in] l Square lower Cholesky factor column-major pointer.
        /// @param[in] ldl Leading dimension of L.
        /// @param[in] alpha Solved weight vector A^-1 y of length n.
        /// @param[out] w_out Preallocated n x n matrix receiving lower-triangular W (may alias L).
        /// @param[in] ldw Leading dimension of W.
        /// @return True on success, or false if `LAPACKE_?potri` fails or extents overflow `lapack_int`.
        template <typename T>
        [[nodiscard]] bool mkl_compute_w_lower_impl(
            std::size_t n, const T* l, std::size_t ldl, const T* alpha, T* w_out, std::size_t ldw
        ) noexcept
        {
            if (!fits_lapack_int(n) || !fits_lapack_int(ldw))
            {
                return false;
            }
            if (w_out != l)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    const T* const src_col = l + (col * ldl);
                    T* const dst_col = w_out + (col * ldw);
                    std::copy(src_col + col, src_col + n, dst_col + col);
                }
            }
            lapack_int info = 0;
            {
                const MklLocalThreadsGuard mkl_guard(n <= 384U);
                if constexpr (std::same_as<T, double>)
                {
                    info = LAPACKE_dpotri(
                        LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), w_out, static_cast<lapack_int>(ldw)
                    );
                }
                else
                {
                    info = LAPACKE_spotri(
                        LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), w_out, static_cast<lapack_int>(ldw)
                    );
                }
            }
            if (info != 0)
            {
                return false;
            }

            const auto n_s = static_cast<std::ptrdiff_t>(n);
#    ifdef _OPENMP
#        pragma omp parallel for schedule(static) if (n >= 384U)
#    endif
            for (std::ptrdiff_t col_s = 0; col_s < n_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const T alpha_j = alpha[col];
                T* const w_col = w_out + (col * ldw);
                for (std::size_t row = col; row < n; ++row)
                {
                    w_col[row] = (alpha[row] * alpha_j) - w_col[row];
                }
            }
            return true;
        }

#endif  // CXXGPR_HAS_MKL

#ifdef CXXGPR_HAS_OPENBLAS

        /// @brief Computes lower-triangular W = alpha * alpha^T - A^-1 via blocked trtri + lauum in 2/3 n^3 FLOPs.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in] l Square lower Cholesky factor column-major pointer.
        /// @param[in] ldl Leading dimension of L.
        /// @param[in] alpha Solved weight vector A^-1 y of length n.
        /// @param[out] z_scratch Preallocated n x n scratch matrix overwritten with Z = L^-1.
        /// @param[in] ldz Leading dimension of z_scratch.
        /// @param[out] w_out Preallocated n x n matrix receiving lower-triangular W (may alias L).
        /// @param[in] ldw Leading dimension of w_out.
        template <typename T>
        void openblas_compute_w_lower_impl(
            std::size_t n,
            const T* l,
            std::size_t ldl,
            const T* alpha,
            T* z_scratch,
            std::size_t ldz,
            T* w_out,
            std::size_t ldw
        ) noexcept
        {
            constexpr std::size_t k_blk = 64U;
            // Stage 1: Solve Z = L^-1 in block column strips (zeros upper entries inside diagonal blocks, 1/3 n^3).
            for (std::size_t j = 0U; j < n; j += k_blk)
            {
                const std::size_t jb = std::min(k_blk, n - j);
                const std::size_t m = n - j;
                for (std::size_t c = 0U; c < jb; ++c)
                {
                    T* const z_col = z_scratch + ((j + c) * ldz) + j;
                    std::fill_n(z_col, m, T{0});
                    z_col[c] = T{1};
                }
                blas_trsm_lower(
                    false, false, false, m, jb, T{1}, l + (j * ldl) + j, ldl, z_scratch + (j * ldz) + j, ldz
                );
            }

            // Stage 2: Contract lower-triangular W = -Z^T * Z by row blocks (1/3 n^3).
            for (std::size_t i = 0U; i < n; i += k_blk)
            {
                const std::size_t ib = std::min(k_blk, n - i);
                const std::size_t k_len = n - i;
                if (i > 0U)
                {
                    blas_gemm(
                        true, false, ib, i, k_len, T{-1}, z_scratch + (i * ldz) + i, ldz, z_scratch + i, ldz, T{0},
                        w_out + i, ldw
                    );
                }
                blas_syrk_lower(
                    true, ib, k_len, T{-1}, z_scratch + (i * ldz) + i, ldz, T{0}, w_out + (i * ldw) + i, ldw
                );
            }

            // Stage 3: Add symmetric rank-1 alpha * alpha^T into lower triangle of W.
            blas_syr_lower(n, T{1}, alpha, w_out, ldw);
        }

#endif  // CXXGPR_HAS_OPENBLAS

        /// @brief Initializes lower triangle of `cov_ptr` to `kss_ptr + noise_var * I`.
        /// @tparam Storage Input prior matrix scalar type (`double` or `float`).
        /// @tparam Refine Output covariance scalar type (`double` or `float`).
        /// @param[in] m Order of square matrices `kss_ptr` and `cov_ptr`.
        /// @param[in] kss_ptr Column-major `m x m` prior covariance matrix (stride `m`).
        /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
        /// @param[out] cov_ptr Column-major `m x m` output covariance matrix (stride `ldc`).
        /// @param[in] ldc Column stride of `cov_ptr`.
        template <typename Storage, typename Refine>
        void init_posterior_cov_lower(
            const std::size_t m,
            const Storage* const kss_ptr,
            const Refine noise_var,
            Refine* const cov_ptr,
            const std::size_t ldc
        ) noexcept
        {
            for (std::size_t col = 0U; col < m; ++col)
            {
                const Storage* const kss_col = kss_ptr + (col * m);
                Refine* const dst_col = cov_ptr + (col * ldc);
                for (std::size_t row = col; row < m; ++row)
                {
                    auto entry = static_cast<Refine>(kss_col[row]);
                    if (row == col)
                    {
                        entry += noise_var;
                    }
                    dst_col[row] = entry;
                }
            }
        }

#ifdef CXXGPR_HAS_BUILTIN_SIMD_KERNELS

        /// @brief Computes lower-triangular `kss_ptr + noise_var * I - V^T * V` in one parallel SIMD tile pass.
        /// @tparam Storage Scalar type of `v_ptr` and `kss_ptr` (`double` or `float`).
        /// @tparam Refine Output covariance scalar type (`double` or `float`).
        /// @param[in] n Inner contraction dimension (rows of `n x m` matrix `V`).
        /// @param[in] m Query point count (order of `kss_ptr` and `cov_ptr`).
        /// @param[in] v_ptr Column-major `n x m` matrix `V` (stride `n`).
        /// @param[in] kss_ptr Column-major `m x m` prior covariance matrix (stride `m`).
        /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
        /// @param[out] cov_ptr Column-major `m x m` output covariance matrix (stride `ldc`).
        /// @param[in] ldc Column stride of `cov_ptr`.
        template <typename Storage, typename Refine>
        void fused_builtin_posterior_cov_lower(
            const std::size_t n,
            const std::size_t m,
            const Storage* const v_ptr,
            const Storage* const kss_ptr,
            const Refine noise_var,
            Refine* const cov_ptr,
            const std::size_t ldc
        ) noexcept
        {
            const std::size_t tile = (m >= 512U) ? k_blas3_mc : 24U;
            const std::size_t n_blocks = (m + tile - 1U) / tile;
            const std::size_t total_tiles = (n_blocks * (n_blocks + 1U)) / 2U;
            const auto total_tiles_s = static_cast<std::ptrdiff_t>(total_tiles);
            const double cov_flops = static_cast<double>(n) * static_cast<double>(m) * static_cast<double>(m);
#    ifdef _OPENMP
#        pragma omp parallel if (linalg::openmp_max_threads() > 1U && cov_flops >= 262144.0)
#    endif
            {
                alignas(64) std::array<Refine, k_blas3_mc * k_blas3_nc> c_tile{};
                alignas(64) std::array<Refine, k_blas3_pack_a_cap<Refine>> packed_a{};
                alignas(64) std::array<Refine, k_blas3_pack_b_cap> packed_b{};
#    ifdef _OPENMP
#        pragma omp for schedule(dynamic, 1)
#    endif
                for (std::ptrdiff_t t_s = 0; t_s < total_tiles_s; ++t_s)
                {
                    const auto coords = lower_tile_coords(static_cast<std::size_t>(t_s), n_blocks);
                    const std::size_t bi = coords.row_block;
                    const std::size_t bj = coords.col_block;
                    const std::size_t ib = bi * tile;
                    const std::size_t jb = bj * tile;
                    const std::size_t rm = std::min(tile, m - ib);
                    const std::size_t cn = std::min(tile, m - jb);
                    std::fill_n(c_tile.data(), rm * cn, Refine{0});

                    for (std::size_t kb = 0U; kb < n; kb += k_blas3_kc)
                    {
                        const std::size_t bs = std::min(k_blas3_kc, n - kb);
                        if constexpr (std::same_as<Storage, Refine>)
                        {
                            pack_panel_a_transpose(v_ptr + (ib * n) + kb, n, rm, bs, packed_a.data(), 0U);
                            pack_panel_b_colmajor(v_ptr + (jb * n) + kb, n, bs, cn, packed_b.data(), 0U);
                        }
                        else
                        {
                            pack_panel_a_transpose_promote_f32_to_f64(
                                v_ptr + (ib * n) + kb, n, rm, bs, packed_a.data()
                            );
                            pack_panel_b_colmajor_promote_f32_to_f64(v_ptr + (jb * n) + kb, n, bs, cn, packed_b.data());
                        }
                        gemm_packed_add(rm, cn, bs, packed_a.data(), packed_b.data(), c_tile.data(), rm);
                    }

                    for (std::size_t c = 0U; c < cn; ++c)
                    {
                        const std::size_t col = jb + c;
                        const std::size_t r_start = (bi == bj) ? c : 0U;
                        const Refine* const tile_col = c_tile.data() + (c * rm);
                        const Storage* const kss_col = kss_ptr + (col * m);
                        Refine* const dst_col = cov_ptr + (col * ldc);
                        for (std::size_t r = r_start; r < rm; ++r)
                        {
                            const std::size_t row = ib + r;
                            Refine entry = static_cast<Refine>(kss_col[row]) - tile_col[r];
                            if (row == col)
                            {
                                entry += noise_var;
                            }
                            dst_col[row] = entry;
                        }
                    }
                }
            }
            (void)cov_flops;
        }

#endif  // CXXGPR_HAS_BUILTIN_SIMD_KERNELS

        /// @brief Same-precision helper forming lower-triangular `kss_ptr + noise_var * I - V^T * V`.
        /// @tparam T Floating-point scalar type (`double` or `float`).
        /// @param[in] n Inner contraction dimension (rows of `n x m` matrix `V`).
        /// @param[in] m Query point count (order of `kss_ptr` and `cov_ptr`).
        /// @param[in] v_ptr Column-major `n x m` matrix `V` (stride `n`).
        /// @param[in] kss_ptr Column-major `m x m` prior covariance matrix (stride `m`).
        /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
        /// @param[out] cov_ptr Column-major `m x m` output covariance matrix (stride `ldc`).
        /// @param[in] ldc Column stride of `cov_ptr`.
        template <typename T>
        void blas_posterior_cov_lower_same_precision_impl(
            const std::size_t n,
            const std::size_t m,
            const T* const v_ptr,
            const T* const kss_ptr,
            const T noise_var,
            T* const cov_ptr,
            const std::size_t ldc
        ) noexcept
        {
            if (m == 0U)
            {
                return;
            }
            if (n == 0U)
            {
                init_posterior_cov_lower(m, kss_ptr, noise_var, cov_ptr, ldc);
                return;
            }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
            if (m >= 64U && n >= 64U)
            {
                fused_builtin_posterior_cov_lower<T, T>(n, m, v_ptr, kss_ptr, noise_var, cov_ptr, ldc);
                return;
            }
#endif
            init_posterior_cov_lower(m, kss_ptr, noise_var, cov_ptr, ldc);
            blas_syrk_lower(true, m, n, T{-1}, v_ptr, n, T{1}, cov_ptr, ldc);
        }

#if defined(CXXGPR_HAS_OPENBLAS) && !defined(NDEBUG)
        /// @brief Upper bound on `m * n * k` for OpenBLAS `dgemm`/`sgemm` small-matrix kernels.
        /// @details OpenBLAS x86_64 small-matrix kernels (`dgemm_small_kernel_*`, `sgemm_small_kernel_*`)
        /// are dispatched when `m * n * k <= 1,000,000`. In unoptimized `-O0` Debug builds (e.g., vcpkg
        /// `x64-linux` Debug), those AVX-512 kernels spill vector temporaries onto a >90 KiB stack frame,
        /// overflowing small thread stacks (128 KiB). Routing those Debug calls to a compact scalar GEMM
        /// keeps stack usage bounded without affecting Release performance.
        constexpr std::size_t k_open_blas_debug_small_gemm_max_ops = 1'000'000U;

        /// @brief Returns true when `m * n * k <= k_open_blas_debug_small_gemm_max_ops` without overflow.
        /// @param[in] m Positive row count of `op(A)` and `C`.
        /// @param[in] n Positive column count of `op(B)` and `C`.
        /// @param[in] k Positive inner contraction dimension.
        /// @return True if `m * n * k` falls within OpenBLAS's small-matrix kernel threshold.
        [[nodiscard]] constexpr bool is_openblas_debug_small_gemm(
            const std::size_t m, const std::size_t n, const std::size_t k
        ) noexcept
        {
            return (m <= k_open_blas_debug_small_gemm_max_ops) && (n <= k_open_blas_debug_small_gemm_max_ops / m)
                && (k <= (k_open_blas_debug_small_gemm_max_ops / m) / n);
        }

        /// @brief Compact scalar column-major GEMM `C = alpha * op(A) * op(B) + beta * C`.
        /// @tparam T Floating-point scalar type (`double` or `float`).
        /// @param[in] trans_a Transpose flag for matrix A.
        /// @param[in] trans_b Transpose flag for matrix B.
        /// @param[in] m Number of rows of `op(A)` and `C`.
        /// @param[in] n Number of columns of `op(B)` and `C`.
        /// @param[in] k Inner contraction dimension.
        /// @param[in] alpha Scalar multiplier for `op(A) * op(B)`.
        /// @param[in] a Pointer to column-major matrix A.
        /// @param[in] lda Leading dimension of A.
        /// @param[in] b Pointer to column-major matrix B.
        /// @param[in] ldb Leading dimension of B.
        /// @param[in] beta Scalar multiplier for C.
        /// @param[in,out] c Pointer to column-major output matrix C.
        /// @param[in] ldc Leading dimension of C.
        template <typename T>
        void openblas_debug_small_gemm(
            const bool trans_a,
            const bool trans_b,
            const std::size_t m,
            const std::size_t n,
            const std::size_t k,
            const T alpha,
            const T* const a,
            const std::size_t lda,
            const T* const b,
            const std::size_t ldb,
            const T beta,
            T* const c,
            const std::size_t ldc
        ) noexcept
        {
            for (std::size_t j = 0U; j < n; ++j)
            {
                T* const c_col = c + (j * ldc);
                if (beta == T{0})
                {
                    for (std::size_t i = 0U; i < m; ++i)
                    {
                        c_col[i] = T{0};
                    }
                }
                else if (beta != T{1})
                {
                    for (std::size_t i = 0U; i < m; ++i)
                    {
                        c_col[i] *= beta;
                    }
                }
                if (alpha == T{0})
                {
                    continue;
                }
                for (std::size_t p = 0U; p < k; ++p)
                {
                    const T b_pj = trans_b ? b[j + (p * ldb)] : b[p + (j * ldb)];
                    const T scaled_b = alpha * b_pj;
                    if (!trans_a)
                    {
                        const T* const a_col = a + (p * lda);
                        for (std::size_t i = 0U; i < m; ++i)
                        {
                            c_col[i] += a_col[i] * scaled_b;
                        }
                    }
                    else
                    {
                        for (std::size_t i = 0U; i < m; ++i)
                        {
                            c_col[i] += a[p + (i * lda)] * scaled_b;
                        }
                    }
                }
            }
        }
#endif  // defined(CXXGPR_HAS_OPENBLAS) && !defined(NDEBUG)

    }  // namespace

    /// @brief Computes C = alpha * op(A) * op(B) + beta * C for column-major double matrices.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] trans_b Transpose flag for matrix B.
    /// @param[in] m Number of rows of op(A) and C.
    /// @param[in] n Number of columns of op(B) and C.
    /// @param[in] k Inner contraction dimension.
    /// @param[in] alpha Scalar multiplier for op(A) * op(B).
    /// @param[in] a Pointer to column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] b Pointer to column-major matrix B.
    /// @param[in] ldb Leading dimension of B.
    /// @param[in] beta Scalar multiplier for C.
    /// @param[in,out] c Pointer to column-major output matrix C.
    /// @param[in] ldc Leading dimension of C.
    void blas_gemm(
        const bool trans_a,
        const bool trans_b,
        const std::size_t m,
        const std::size_t n,
        const std::size_t k,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const b,
        const std::size_t ldb,
        const double beta,
        double* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        if (k == 0U)
        {
            ColMap<double> c_mat(
                c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == 0.0)
            {
                c_mat.setZero();
            }
            else if (beta != 1.0)
            {
                c_mat *= beta;
            }
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    if defined(CXXGPR_HAS_OPENBLAS) && !defined(NDEBUG)
        if (is_openblas_debug_small_gemm(m, n, k))
        {
            openblas_debug_small_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            return;
        }
#    endif
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && k <= 256U);
#    endif
        cblas_dgemm(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
            static_cast<BlasInt>(m), static_cast<BlasInt>(n), static_cast<BlasInt>(k), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb), beta, c, static_cast<BlasInt>(ldc)
        );
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        builtin_gemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
        eigen_gemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#endif
    }

    /// @brief Single-precision overload of `blas_gemm`.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] trans_b Transpose flag for matrix B.
    /// @param[in] m Number of rows of op(A) and C.
    /// @param[in] n Number of columns of op(B) and C.
    /// @param[in] k Inner contraction dimension.
    /// @param[in] alpha Scalar multiplier for op(A) * op(B).
    /// @param[in] a Pointer to column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] b Pointer to column-major matrix B.
    /// @param[in] ldb Leading dimension of B.
    /// @param[in] beta Scalar multiplier for C.
    /// @param[in,out] c Pointer to column-major output matrix C.
    /// @param[in] ldc Leading dimension of C.
    void blas_gemm(
        const bool trans_a,
        const bool trans_b,
        const std::size_t m,
        const std::size_t n,
        const std::size_t k,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const b,
        const std::size_t ldb,
        const float beta,
        float* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        if (k == 0U)
        {
            ColMap<float> c_mat(
                c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == 0.0F)
            {
                c_mat.setZero();
            }
            else if (beta != 1.0F)
            {
                c_mat *= beta;
            }
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    if defined(CXXGPR_HAS_OPENBLAS) && !defined(NDEBUG)
        if (is_openblas_debug_small_gemm(m, n, k))
        {
            openblas_debug_small_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            return;
        }
#    endif
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && k <= 256U);
#    endif
        cblas_sgemm(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
            static_cast<BlasInt>(m), static_cast<BlasInt>(n), static_cast<BlasInt>(k), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb), beta, c, static_cast<BlasInt>(ldc)
        );
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        builtin_gemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
        eigen_gemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#endif
    }

    /// @brief Updates lower triangle C = alpha * op(A) * op(A)^T + beta * C for column-major double matrices.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its lower triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syrk_lower(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double beta,
        double* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
#    endif
        cblas_dsyrk(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
#else
        builtin_syrk_lower_impl(trans_a, n, k, alpha, a, lda, beta, c, ldc);
#endif
    }

    /// @brief Single-precision overload of `blas_syrk_lower`.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its lower triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syrk_lower(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float beta,
        float* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
#    endif
        cblas_ssyrk(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
#else
        builtin_syrk_lower_impl(trans_a, n, k, alpha, a, lda, beta, c, ldc);
#endif
    }

    /// @brief Applies symmetric rank-1 update C += alpha * x * x^T on the lower triangle of double matrix C.
    /// @param[in] n Order of symmetric matrix C and length of x.
    /// @param[in] alpha Scalar multiplier.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in,out] c Column-major symmetric matrix C updated in its lower triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syr_lower(
        const std::size_t n, const double alpha, const double* const x, double* const c, const std::size_t ldc
    ) noexcept
    {
        if (n == 0U || alpha == 0.0)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_dsyr(CblasColMajor, CblasLower, static_cast<BlasInt>(n), alpha, x, 1, c, static_cast<BlasInt>(ldc));
#else
        for (std::size_t col = 0U; col < n; ++col)
        {
            const double xc = alpha * x[col];
            double* const c_col = c + (col * ldc);
            for (std::size_t row = col; row < n; ++row)
            {
                c_col[row] += x[row] * xc;
            }
        }
#endif
    }

    /// @brief Single-precision overload of `blas_syr_lower`.
    /// @param[in] n Order of symmetric matrix C and length of x.
    /// @param[in] alpha Scalar multiplier.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in,out] c Column-major symmetric matrix C updated in its lower triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syr_lower(
        const std::size_t n, const float alpha, const float* const x, float* const c, const std::size_t ldc
    ) noexcept
    {
        if (n == 0U || alpha == 0.0F)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_ssyr(CblasColMajor, CblasLower, static_cast<BlasInt>(n), alpha, x, 1, c, static_cast<BlasInt>(ldc));
#else
        for (std::size_t col = 0U; col < n; ++col)
        {
            const float xc = alpha * x[col];
            float* const c_col = c + (col * ldc);
            for (std::size_t row = col; row < n; ++row)
            {
                c_col[row] += x[row] * xc;
            }
        }
#endif
    }

    /// @brief Computes y = alpha * A * x + beta * y reading only the lower triangle of symmetric double matrix A.
    /// @param[in] n Order of symmetric matrix A and vectors x, y.
    /// @param[in] alpha Scalar multiplier for A * x.
    /// @param[in] a Column-major symmetric matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector of length n.
    void blas_symv_lower(
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_dsymv(
            CblasColMajor, CblasLower, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_symv_lower_impl(n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Single-precision overload of `blas_symv_lower`.
    /// @param[in] n Order of symmetric matrix A and vectors x, y.
    /// @param[in] alpha Scalar multiplier for A * x.
    /// @param[in] a Column-major symmetric matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector of length n.
    void blas_symv_lower(
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const x,
        const float beta,
        float* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_ssymv(
            CblasColMajor, CblasLower, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_symv_lower_impl(n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Solves B <- op(L)^{-1} B or B <- B op(L)^{-T} in place for double lower-triangular L.
    /// @param[in] right_side If true solves X * op(L) = alpha * B; else op(L) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
    void blas_trsm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_dtrsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trsm_lower_impl(right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Single-precision overload of `blas_trsm_lower`.
    /// @param[in] right_side If true solves X * op(L) = alpha * B; else op(L) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
    void blas_trsm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_strsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trsm_lower_impl(right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Solves x <- op(L)^{-1} x in place for double lower-triangular L and contiguous vector x.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
    void blas_trsv_lower(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const double* const a,
        const std::size_t lda,
        double* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_dtrsv(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
#else
        builtin_trsm_lower_impl(false, trans_a, unit_diag, n, 1U, 1.0, a, lda, x, n);
#endif
    }

    /// @brief Single-precision overload of `blas_trsv_lower`.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
    void blas_trsv_lower(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const float* const a,
        const std::size_t lda,
        float* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_strsv(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
#else
        builtin_trsm_lower_impl(false, trans_a, unit_diag, n, 1U, 1.0F, a, lda, x, n);
#endif
    }

    /// @brief Computes y = alpha * op(A) * x + beta * y for column-major double matrix A.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] m Number of rows of matrix A.
    /// @param[in] n Number of columns of matrix A.
    /// @param[in] alpha Scalar multiplier for op(A) * x.
    /// @param[in] a Column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector.
    void blas_gemv(
        const bool trans_a,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(
            (m <= 512U && n <= 512U) || (m <= (262144U / std::max<std::size_t>(1U, n)))
        );
#    endif
        cblas_dgemv(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha,
            a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_gemv_impl(trans_a, m, n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Single-precision overload of `blas_gemv`.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] m Number of rows of matrix A.
    /// @param[in] n Number of columns of matrix A.
    /// @param[in] alpha Scalar multiplier for op(A) * x.
    /// @param[in] a Column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector.
    void blas_gemv(
        const bool trans_a,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const x,
        const float beta,
        float* const y
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(
            (m <= 512U && n <= 512U) || (m <= (262144U / std::max<std::size_t>(1U, n)))
        );
#    endif
        cblas_sgemv(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha,
            a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_gemv_impl(trans_a, m, n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Computes the Euclidean dot product of two double vectors.
    /// @param[in] n Vector length.
    /// @param[in] x First contiguous vector pointer.
    /// @param[in] y Second contiguous vector pointer.
    /// @return Inner product sum_k x[k] * y[k].
    double blas_dot(const std::size_t n, const double* const x, const double* const y) noexcept
    {
        if (n == 0U)
        {
            return 0.0;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
        return cblas_ddot(static_cast<BlasInt>(n), x, 1, y, 1);
#else
        return Eigen::Map<const Eigen::VectorXd>(x, static_cast<Eigen::Index>(n))
            .dot(Eigen::Map<const Eigen::VectorXd>(y, static_cast<Eigen::Index>(n)));
#endif
    }

    /// @brief Single-precision overload of `blas_dot`.
    /// @param[in] n Vector length.
    /// @param[in] x First contiguous vector pointer.
    /// @param[in] y Second contiguous vector pointer.
    /// @return Inner product sum_k x[k] * y[k].
    float blas_dot(const std::size_t n, const float* const x, const float* const y) noexcept
    {
        if (n == 0U)
        {
            return 0.0F;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
        return cblas_sdot(static_cast<BlasInt>(n), x, 1, y, 1);
#else
        return Eigen::Map<const Eigen::VectorXf>(x, static_cast<Eigen::Index>(n))
            .dot(Eigen::Map<const Eigen::VectorXf>(y, static_cast<Eigen::Index>(n)));
#endif
    }

    /// @brief Computes dense double lower-triangular Cholesky factorization A = L L^T preserving upper triangle.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in lower triangle with L.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
    std::size_t blas_cholesky_lower(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
#ifdef CXXGPR_HAS_MKL
        if (n <= 256U && linalg::openmp_max_threads() > 1U)
        {
            return builtin_cholesky_lower_impl(n, a, lda);
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        return builtin_cholesky_lower_impl(n, a, lda);
#else
        return blocked_cholesky_lower_impl(n, a, lda);
#endif
    }

    /// @brief Single-precision overload of `blas_cholesky_lower`.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in lower triangle with L.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
    std::size_t blas_cholesky_lower(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n < 192U || (n <= 256U && linalg::openmp_max_threads() <= 1U));
        const lapack_int info =
            LAPACKE_spotrf(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        return builtin_cholesky_lower_impl(n, a, lda);
#else
        return blocked_cholesky_lower_impl(n, a, lda);
#endif
    }

    /// @brief Forms lower triangle of posterior covariance `kss + noise_var * I - V^T * V` in double precision.
    /// @param[in] n Inner contraction dimension (rows of `n x m` matrix `V`).
    /// @param[in] m Query covariance order (columns of `V` and order of `kss_ptr` and `cov_ptr`).
    /// @param[in] v_ptr Double-precision column-major matrix `V` of size `n x m` (stride `n`).
    /// @param[in] kss_ptr Double-precision column-major prior matrix `K_**` of size `m x m` (stride `m`).
    /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
    /// @param[out] cov_ptr Double-precision `m x m` matrix receiving lower-triangular posterior covariance.
    /// @param[in] ldc Leading dimension of `cov_ptr`.
    void blas_posterior_cov_lower(
        const std::size_t n,
        const std::size_t m,
        const double* const v_ptr,
        const double* const kss_ptr,
        const double noise_var,
        double* const cov_ptr,
        const std::size_t ldc
    ) noexcept
    {
        blas_posterior_cov_lower_same_precision_impl(n, m, v_ptr, kss_ptr, noise_var, cov_ptr, ldc);
    }

    /// @brief Single-precision overload of `blas_posterior_cov_lower`.
    /// @param[in] n Inner contraction dimension (rows of `n x m` matrix `V`).
    /// @param[in] m Query covariance order (columns of `V` and order of `kss_ptr` and `cov_ptr`).
    /// @param[in] v_ptr Single-precision column-major matrix `V` of size `n x m` (stride `n`).
    /// @param[in] kss_ptr Single-precision column-major prior matrix `K_**` of size `m x m` (stride `m`).
    /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
    /// @param[out] cov_ptr Single-precision `m x m` matrix receiving lower-triangular posterior covariance.
    /// @param[in] ldc Leading dimension of `cov_ptr`.
    void blas_posterior_cov_lower(
        const std::size_t n,
        const std::size_t m,
        const float* const v_ptr,
        const float* const kss_ptr,
        const float noise_var,
        float* const cov_ptr,
        const std::size_t ldc
    ) noexcept
    {
        blas_posterior_cov_lower_same_precision_impl(n, m, v_ptr, kss_ptr, noise_var, cov_ptr, ldc);
    }

    /// @brief Mixed-precision overload forming double posterior covariance `kss + noise_var * I - V^T * V` from float
    /// `V` and `kss_ptr` using fixed stack tiles.
    /// @param[in] n Inner contraction dimension (rows of `n x m` matrix `V`).
    /// @param[in] m Covariance order (columns of `V` and order of `kss_ptr` and `cov_ptr`).
    /// @param[in] v_ptr Single-precision column-major matrix `V` of size `n x m` (stride `n`).
    /// @param[in] kss_ptr Single-precision column-major prior matrix `K_**` of size `m x m` (stride `m`).
    /// @param[in] noise_var Double-precision diagonal observation noise variance added when `row == col`.
    /// @param[out] cov_ptr Double-precision `m x m` matrix receiving lower-triangular posterior covariance.
    /// @param[in] ldc Leading dimension of `cov_ptr`.
    void blas_posterior_cov_lower(
        const std::size_t n,
        const std::size_t m,
        const float* const v_ptr,
        const float* const kss_ptr,
        const double noise_var,
        double* const cov_ptr,
        const std::size_t ldc
    ) noexcept
    {
        if (m == 0U)
        {
            return;
        }
        if (n == 0U)
        {
            init_posterior_cov_lower<float, double>(m, kss_ptr, noise_var, cov_ptr, ldc);
            return;
        }
#ifdef CXXGPR_HAS_BUILTIN_SIMD_KERNELS
        if (m >= 64U && n >= 64U)
        {
            fused_builtin_posterior_cov_lower<float, double>(n, m, v_ptr, kss_ptr, noise_var, cov_ptr, ldc);
            return;
        }
#endif
        init_posterior_cov_lower<float, double>(m, kss_ptr, noise_var, cov_ptr, ldc);
        // Accumulate lower-triangular tiles of V^T * V in promoted double precision with zero heap allocation.
        constexpr std::size_t k_tile = 64U;
        std::array<double, k_tile * k_tile> a_tile{};
        std::array<double, k_tile * k_tile> b_tile{};
        std::array<double, k_tile * k_tile> c_tile{};
        for (std::size_t ib = 0U; ib < m; ib += k_tile)
        {
            const std::size_t rm = std::min(k_tile, m - ib);
            for (std::size_t jb = 0U; jb <= ib; jb += k_tile)
            {
                const std::size_t cn = std::min(k_tile, m - jb);
                c_tile.fill(0.0);
                for (std::size_t kb = 0U; kb < n; kb += k_tile)
                {
                    const std::size_t bs = std::min(k_tile, n - kb);
                    for (std::size_t c = 0U; c < rm; ++c)
                    {
                        const float* const src = v_ptr + ((ib + c) * n) + kb;
                        double* const dst = a_tile.data() + (c * bs);
                        for (std::size_t r = 0U; r < bs; ++r)
                        {
                            dst[r] = static_cast<double>(src[r]);
                        }
                    }
                    for (std::size_t c = 0U; c < cn; ++c)
                    {
                        const float* const src = v_ptr + ((jb + c) * n) + kb;
                        double* const dst = b_tile.data() + (c * bs);
                        for (std::size_t r = 0U; r < bs; ++r)
                        {
                            dst[r] = static_cast<double>(src[r]);
                        }
                    }
                    blas_gemm(
                        true, false, rm, cn, bs, 1.0, a_tile.data(), bs, b_tile.data(), bs, 1.0, c_tile.data(), rm
                    );
                }
                for (std::size_t c = 0U; c < cn; ++c)
                {
                    const std::size_t col = jb + c;
                    double* const dst_col = cov_ptr + (col * ldc);
                    const std::size_t r_start = (ib == jb) ? c : 0U;
                    for (std::size_t r = r_start; r < rm; ++r)
                    {
                        dst_col[ib + r] -= c_tile[(c * rm) + r];
                    }
                }
            }
        }
    }

    /// @brief Computes lower triangle of W = alpha * alpha^T - (L L^T)^-1 in double precision.
    /// @param[in] n Order of matrices L, Z, and W.
    /// @param[in] l Square n x n lower Cholesky factor column-major pointer.
    /// @param[in] ldl Leading dimension of L.
    /// @param[in] alpha Solved weight vector A^-1 y of length n.
    /// @param[out] z_scratch Preallocated n x n scratch matrix overwritten with Z = L^-1.
    /// @param[in] ldz Leading dimension of z_scratch.
    /// @param[out] w_out Preallocated n x n output matrix receiving lower-triangular W (may alias L).
    /// @param[in] ldw Leading dimension of w_out.
    /// @return True on success, or false if the backend inversion fails or extents overflow.
    bool blas_compute_w_lower(
        const std::size_t n,
        const double* const l,
        const std::size_t ldl,
        const double* const alpha,
        double* const z_scratch,
        const std::size_t ldz,
        double* const w_out,
        const std::size_t ldw
    ) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
        builtin_compute_w_lower_impl(n, l, ldl, alpha, z_scratch, ldz, w_out, ldw);
        return true;
#elifdef CXXGPR_HAS_MKL
        if (n <= 384U && linalg::openmp_max_threads() > 1U)
        {
            builtin_compute_w_lower_impl(n, l, ldl, alpha, z_scratch, ldz, w_out, ldw);
            return true;
        }
        (void)z_scratch;
        (void)ldz;
        return mkl_compute_w_lower_impl(n, l, ldl, alpha, w_out, ldw);
#else
        openblas_compute_w_lower_impl(n, l, ldl, alpha, z_scratch, ldz, w_out, ldw);
        return true;
#endif
    }

    /// @brief Single-precision overload of `blas_compute_w_lower`.
    /// @param[in] n Order of matrices L, Z, and W.
    /// @param[in] l Square n x n lower Cholesky factor column-major pointer.
    /// @param[in] ldl Leading dimension of L.
    /// @param[in] alpha Solved weight vector A^-1 y of length n.
    /// @param[out] z_scratch Preallocated n x n scratch matrix overwritten with Z = L^-1.
    /// @param[in] ldz Leading dimension of z_scratch.
    /// @param[out] w_out Preallocated n x n output matrix receiving lower-triangular W (may alias L).
    /// @param[in] ldw Leading dimension of w_out.
    /// @return True on success, or false if the backend inversion fails or extents overflow.
    bool blas_compute_w_lower(
        const std::size_t n,
        const float* const l,
        const std::size_t ldl,
        const float* const alpha,
        float* const z_scratch,
        const std::size_t ldz,
        float* const w_out,
        const std::size_t ldw
    ) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
        builtin_compute_w_lower_impl(n, l, ldl, alpha, z_scratch, ldz, w_out, ldw);
        return true;
#elifdef CXXGPR_HAS_MKL
        (void)z_scratch;
        (void)ldz;
        return mkl_compute_w_lower_impl(n, l, ldl, alpha, w_out, ldw);
#else
        openblas_compute_w_lower_impl(n, l, ldl, alpha, z_scratch, ldz, w_out, ldw);
        return true;
#endif
    }

    /// @brief Mirrors the lower triangle into the strictly upper triangle of an n x n column-major double matrix.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Column-major square matrix buffer.
    /// @param[in] lda Leading dimension of `a`.
    void symmetrize_lower_to_upper(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        for (std::size_t j = 0U; j < n; ++j)
        {
            for (std::size_t i = j + 1U; i < n; ++i)
            {
                a[(i * lda) + j] = a[(j * lda) + i];
            }
        }
    }

    /// @brief Single-precision overload of `symmetrize_lower_to_upper`.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Column-major square matrix buffer.
    /// @param[in] lda Leading dimension of `a`.
    void symmetrize_lower_to_upper(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        for (std::size_t j = 0U; j < n; ++j)
        {
            for (std::size_t i = j + 1U; i < n; ++i)
            {
                a[(i * lda) + j] = a[(j * lda) + i];
            }
        }
    }

    /// @brief Reports whether Intel oneMKL is the active compiled BLAS/LAPACK backend.
    /// @return True when MKL is active, false otherwise.
    bool blas_backend_has_mkl() noexcept
    {
#ifdef CXXGPR_HAS_MKL
        return true;
#else
        return false;
#endif
    }

    /// @brief Updates upper triangle C = alpha * op(A) * op(A)^T + beta * C for column-major double matrices.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its upper triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syrk_upper(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double beta,
        double* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
#    endif
        cblas_dsyrk(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
#else
        builtin_syrk_upper_impl(trans_a, n, k, alpha, a, lda, beta, c, ldc);
#endif
    }

    /// @brief Single-precision overload of `blas_syrk_upper`.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its upper triangle.
    /// @param[in] ldc Leading dimension of C.
    void blas_syrk_upper(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float beta,
        float* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
#    endif
        cblas_ssyrk(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
#else
        builtin_syrk_upper_impl(trans_a, n, k, alpha, a, lda, beta, c, ldc);
#endif
    }

    /// @brief Computes y = alpha * A * x + beta * y reading only the upper triangle of symmetric double matrix A.
    /// @param[in] n Order of symmetric matrix A and vectors x, y.
    /// @param[in] alpha Scalar multiplier for A * x.
    /// @param[in] a Column-major symmetric matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector of length n.
    void blas_symv_upper(
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_dsymv(
            CblasColMajor, CblasUpper, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_symv_upper_impl(n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Single-precision overload of `blas_symv_upper`.
    /// @param[in] n Order of symmetric matrix A and vectors x, y.
    /// @param[in] alpha Scalar multiplier for A * x.
    /// @param[in] a Column-major symmetric matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector of length n.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector of length n.
    void blas_symv_upper(
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const x,
        const float beta,
        float* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_ssymv(
            CblasColMajor, CblasUpper, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
#else
        eigen_symv_upper_impl(n, alpha, a, lda, x, beta, y);
#endif
    }

    /// @brief Solves B <- op(U)^{-1} B or B <- B op(U)^{-T} in place for double upper-triangular U.
    /// @param[in] right_side If true solves X * op(U) = alpha * B; else op(U) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
    void blas_trsm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_dtrsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trsm_upper_impl(right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Single-precision overload of `blas_trsm_upper`.
    /// @param[in] right_side If true solves X * op(U) = alpha * B; else op(U) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
    void blas_trsm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_strsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trsm_upper_impl(right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Solves x <- op(U)^{-1} x in place for double upper-triangular U and contiguous vector x.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
    void blas_trsv_upper(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const double* const a,
        const std::size_t lda,
        double* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_dtrsv(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
#else
        builtin_trsm_upper_impl(false, trans_a, unit_diag, n, 1U, 1.0, a, lda, x, n);
#endif
    }

    /// @brief Single-precision overload of `blas_trsv_upper`.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
    void blas_trsv_upper(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const float* const a,
        const std::size_t lda,
        float* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
#    endif
        cblas_strsv(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
#else
        builtin_trsm_upper_impl(false, trans_a, unit_diag, n, 1U, 1.0F, a, lda, x, n);
#endif
    }

    /// @brief Multiplies B <- alpha * op(L) * B or alpha * B * op(L) in place for double lower-triangular L.
    /// @param[in] right_side If true computes alpha * B * op(L); else alpha * op(L) * B.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
    void blas_trmm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_dtrmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trmm_impl(false, right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Single-precision overload of `blas_trmm_lower`.
    /// @param[in] right_side If true computes alpha * B * op(L); else alpha * op(L) * B.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
    void blas_trmm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_strmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trmm_impl(false, right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Multiplies B <- alpha * op(U) * B or alpha * B * op(U) in place for double upper-triangular U.
    /// @param[in] right_side If true computes alpha * B * op(U); else alpha * op(U) * B.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
    void blas_trmm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_dtrmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trmm_impl(true, right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Single-precision overload of `blas_trmm_upper`.
    /// @param[in] right_side If true computes alpha * B * op(U); else alpha * op(U) * B.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
    void blas_trmm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
#if defined(CXXGPR_HAS_MKL) || defined(CXXGPR_HAS_OPENBLAS)
#    ifdef CXXGPR_HAS_MKL
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
#    endif
        cblas_strmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
#else
        builtin_trmm_impl(true, right_side, trans_a, unit_diag, m, n, alpha, a, lda, b, ldb);
#endif
    }

    /// @brief Computes dense double upper-triangular Cholesky factorization A = U^T U preserving lower triangle.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in upper triangle with U.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
    std::size_t blas_cholesky_upper(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        return builtin_cholesky_upper_impl(n, a, lda);
#else
        return blocked_cholesky_upper_impl(n, a, lda);
#endif
    }

    /// @brief Single-precision overload of `blas_cholesky_upper`.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in upper triangle with U.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
    std::size_t blas_cholesky_upper(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
#elifdef CXXGPR_HAS_BLAS_BUILTIN
        return builtin_cholesky_upper_impl(n, a, lda);
#else
        return blocked_cholesky_upper_impl(n, a, lda);
#endif
    }

    /// @brief Inverts a column-major double lower-triangular matrix L <- L^{-1} in place.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Lower-triangular matrix overwritten with its lower-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
    bool blas_trtri_lower(const bool unit_diag, const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_dtrtri(
            LAPACK_COL_MAJOR, 'L', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
#else
        return blocked_trtri_lower_impl(unit_diag, n, a, lda);
#endif
    }

    /// @brief Single-precision overload of `blas_trtri_lower`.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Lower-triangular matrix overwritten with its lower-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
    bool blas_trtri_lower(const bool unit_diag, const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_strtri(
            LAPACK_COL_MAJOR, 'L', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
#else
        return blocked_trtri_lower_impl(unit_diag, n, a, lda);
#endif
    }

    /// @brief Inverts a column-major double upper-triangular matrix U <- U^{-1} in place.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Upper-triangular matrix overwritten with its upper-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
    bool blas_trtri_upper(const bool unit_diag, const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_dtrtri(
            LAPACK_COL_MAJOR, 'U', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
#else
        return blocked_trtri_upper_impl(unit_diag, n, a, lda);
#endif
    }

    /// @brief Single-precision overload of `blas_trtri_upper`.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Upper-triangular matrix overwritten with its upper-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
    bool blas_trtri_upper(const bool unit_diag, const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
#ifdef CXXGPR_HAS_MKL
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_strtri(
            LAPACK_COL_MAJOR, 'U', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
#else
        return blocked_trtri_upper_impl(unit_diag, n, a, lda);
#endif
    }

    /// @brief Computes L <- L^T * L in place on the lower triangle of double matrix A.
    /// @param[in] n Order of lower-triangular matrix L.
    /// @param[in,out] a Column-major lower-triangular matrix L overwritten in lower triangle with L^T * L.
    /// @param[in] lda Leading dimension of A.
    void blas_lauum_lower(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#ifdef CXXGPR_HAS_MKL
        if (fits_lapack_int(n) && fits_lapack_int(lda))
        {
            const MklLocalThreadsGuard mkl_guard(n <= 256U);
            (void)LAPACKE_dlauum(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
            return;
        }
#endif
        blocked_lauum_lower_impl(n, a, lda);
    }

    /// @brief Single-precision overload of `blas_lauum_lower`.
    /// @param[in] n Order of lower-triangular matrix L.
    /// @param[in,out] a Column-major lower-triangular matrix L overwritten in lower triangle with L^T * L.
    /// @param[in] lda Leading dimension of A.
    void blas_lauum_lower(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#ifdef CXXGPR_HAS_MKL
        if (fits_lapack_int(n) && fits_lapack_int(lda))
        {
            const MklLocalThreadsGuard mkl_guard(n <= 256U);
            (void)LAPACKE_slauum(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
            return;
        }
#endif
        blocked_lauum_lower_impl(n, a, lda);
    }

    /// @brief Computes U <- U * U^T in place on the upper triangle of double matrix A.
    /// @param[in] n Order of upper-triangular matrix U.
    /// @param[in,out] a Column-major upper-triangular matrix U overwritten in upper triangle with U * U^T.
    /// @param[in] lda Leading dimension of A.
    void blas_lauum_upper(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#ifdef CXXGPR_HAS_MKL
        if (fits_lapack_int(n) && fits_lapack_int(lda))
        {
            const MklLocalThreadsGuard mkl_guard(n <= 256U);
            (void)LAPACKE_dlauum(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
            return;
        }
#endif
        blocked_lauum_upper_impl(n, a, lda);
    }

    /// @brief Single-precision overload of `blas_lauum_upper`.
    /// @param[in] n Order of upper-triangular matrix U.
    /// @param[in,out] a Column-major upper-triangular matrix U overwritten in upper triangle with U * U^T.
    /// @param[in] lda Leading dimension of A.
    void blas_lauum_upper(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return;
        }
#ifdef CXXGPR_HAS_MKL
        if (fits_lapack_int(n) && fits_lapack_int(lda))
        {
            const MklLocalThreadsGuard mkl_guard(n <= 256U);
            (void)LAPACKE_slauum(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
            return;
        }
#endif
        blocked_lauum_upper_impl(n, a, lda);
    }

    namespace
    {

        /// @brief Backend-neutral RFP inversion `L <- L^{-1}` dispatching BuiltIn fused team or BLAS-3/LAPACKE calls.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] arf Normal lower RFP Cholesky factor overwritten with `L^{-1}`.
        /// @return True on success, false if triangular inversion fails.
        template <typename T> [[nodiscard]] bool blas_rfp_invert_impl(const std::size_t n, T* const arf) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
            const auto blk = split_rfp_blocks(n, arf);
            bool ok = true;
            const std::size_t nt = (n >= 384U) ? rfp_select_num_threads(n) : 1U;
#    ifdef _OPENMP
#        pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt)) shared(blk, ok, n)
#    else
            (void)nt;
#    endif
            {
                alignas(64) std::array<T, 3U * k_blas3_mc * k_blas3_nc> c_tiles{};
                alignas(64) std::array<T, k_blas3_pack_a_cap<T>> packed_a{};
                alignas(64) std::array<T, k_blas3_pack_b_cap> packed_b{};
                alignas(64) std::array<T, k_blas3_mc * k_blas3_mc> tri_diag{};
                builtin_rfp_invert_parallel_body(
                    blk, ok, c_tiles.data(), packed_a.data(), packed_b.data(), tri_diag.data()
                );
            }
            return ok;
#else
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
            T* const a11 = ((n & 1U) != 0U) ? arf : (arf + 1U);
            T* const a21 = ((n & 1U) != 0U) ? (arf + n1) : (arf + k + 1U);
            T* const t22 = ((n & 1U) != 0U) ? (arf + n) : arf;
            if (!blas_trtri_lower(false, n1, a11, lda))
            {
                return false;
            }
            if (k == 0U)
            {
                return true;
            }
            if (!blas_trtri_upper(false, k, t22, lda))
            {
                return false;
            }
            blas_trmm_lower(true, false, false, k, n1, T{-1}, a11, lda, a21, lda);
            blas_trmm_upper(false, true, false, k, n1, T{1}, t22, lda, a21, lda);
            return true;
#endif
        }

        /// @brief Backend-neutral in-place RFP `W = alpha * alpha^T - (L L^T)^{-1}` computation.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] w_rfp Normal lower RFP factor `L` overwritten with symmetric `W`.
        /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
        /// @return True on success, false if triangular inversion fails.
        template <typename T>
        [[nodiscard]] bool blas_rfp_compute_w_impl(const std::size_t n, T* const w_rfp, const T* const alpha) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
            return builtin_rfp_compute_w_impl(n, w_rfp, alpha);
#else
            if (!blas_rfp_invert_impl(n, w_rfp))
            {
                return false;
            }
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
            T* const a11 = ((n & 1U) != 0U) ? w_rfp : (w_rfp + 1U);
            T* const a21 = ((n & 1U) != 0U) ? (w_rfp + n1) : (w_rfp + k + 1U);
            T* const t22 = ((n & 1U) != 0U) ? (w_rfp + n) : w_rfp;
            blas_lauum_lower(n1, a11, lda);
            if (k > 0U)
            {
                blas_syrk_lower(true, n1, k, T{1}, a21, lda, T{1}, a11, lda);
                blas_trmm_upper(false, false, false, k, n1, T{1}, t22, lda, a21, lda);
                blas_lauum_upper(k, t22, lda);
            }
            const auto n1_s = static_cast<std::ptrdiff_t>(n1);
            const auto k_s = static_cast<std::ptrdiff_t>(k);
#    ifdef _OPENMP
#        pragma omp parallel if (n >= 384U && linalg::openmp_max_threads() > 1U)
            {
#        pragma omp for schedule(static)
                for (std::ptrdiff_t c = 0; c < n1_s; ++c)
                {
                    const auto col = static_cast<std::size_t>(c);
                    const T alpha_j = alpha[col];
                    T* const w_col = a11 + (col * lda);
                    for (std::size_t row = col; row < n; ++row)
                    {
                        w_col[row] = std::fma(alpha[row], alpha_j, -w_col[row]);
                    }
                }
#        pragma omp for schedule(static)
                for (std::ptrdiff_t r = 0; r < k_s; ++r)
                {
                    const auto r2 = static_cast<std::size_t>(r);
                    const T alpha_r = alpha[n1 + r2];
                    T* const t_col = t22 + (r2 * lda);
                    for (std::size_t c2 = 0U; c2 <= r2; ++c2)
                    {
                        t_col[c2] = std::fma(alpha_r, alpha[n1 + c2], -t_col[c2]);
                    }
                }
            }
#    else
            (void)n1_s;
            (void)k_s;
            for (std::size_t col = 0U; col < n1; ++col)
            {
                const T alpha_j = alpha[col];
                T* const w_col = a11 + (col * lda);
                for (std::size_t row = col; row < n; ++row)
                {
                    w_col[row] = std::fma(alpha[row], alpha_j, -w_col[row]);
                }
            }
            for (std::size_t r2 = 0U; r2 < k; ++r2)
            {
                const T alpha_r = alpha[n1 + r2];
                T* const t_col = t22 + (r2 * lda);
                for (std::size_t c2 = 0U; c2 <= r2; ++c2)
                {
                    t_col[c2] = std::fma(alpha_r, alpha[n1 + c2], -t_col[c2]);
                }
            }
#    endif
            return true;
#endif
        }

        /// @brief Backend-neutral out-of-place RFP `W = alpha * alpha^T - (L L^T)^{-1}` computation using RFP scratch.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in] l_rfp Read-only normal lower RFP factor `L`.
        /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
        /// @param[out] z_rfp Non-aliasing normal lower RFP scratch overwritten with `L^{-1}`.
        /// @param[out] w_rfp Normal lower RFP output receiving `W` (may alias `l_rfp`).
        /// @return True on success, false if triangular inversion fails.
        template <typename T>
        [[nodiscard]] bool blas_rfp_compute_w_with_scratch_impl(
            const std::size_t n, const T* const l_rfp, const T* const alpha, T* const z_rfp, T* const w_rfp
        ) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
            return builtin_rfp_compute_w_with_scratch_impl(n, l_rfp, alpha, z_rfp, w_rfp);
#else
            (void)z_rfp;
            if (w_rfp != l_rfp)
            {
                std::copy_n(l_rfp, (n * (n + 1U)) / 2U, w_rfp);
            }
            return blas_rfp_compute_w_impl(n, w_rfp, alpha);
#endif
        }

        /// @brief Backend-neutral in-place normal lower RFP Cholesky factorization `A = L L^T`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
        /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
        template <typename T>
        [[nodiscard]] std::size_t blas_rfp_cholesky_impl(const std::size_t n, T* const arf) noexcept
        {
            if (n == 0U)
            {
                return 0U;
            }
#ifdef CXXGPR_HAS_BLAS_BUILTIN
            return builtin_rfp_cholesky_in_place(n, arf);
#else
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
            T* const a11 = ((n & 1U) != 0U) ? arf : (arf + 1U);
            T* const a21 = ((n & 1U) != 0U) ? (arf + n1) : (arf + k + 1U);
            T* const t22 = ((n & 1U) != 0U) ? (arf + n) : arf;
            const std::size_t f1 = blas_cholesky_lower(n1, a11, lda);
            if (f1 != 0U || k == 0U)
            {
                return f1;
            }
            blas_trsm_lower(true, true, false, k, n1, T{1}, a11, lda, a21, lda);
            blas_syrk_upper(false, k, n1, T{-1}, a21, lda, T{1}, t22, lda);
            const std::size_t f2 = blas_cholesky_upper(k, t22, lda);
            return (f2 == 0U || f2 == std::numeric_limits<std::size_t>::max()) ? f2 : (n1 + f2);
#endif
        }

    }  // namespace

    /// @brief Inverts a double-precision normal lower RFP Cholesky factor `L <- L^{-1}` in place.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L^{-1}`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_invert_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief Single-precision overload of `blas_rfp_invert_in_place`.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L^{-1}`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_invert_in_place(const std::size_t n, float* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief Computes normal lower RFP Cholesky factorization `A = L L^T` in place.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
    /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_cholesky_impl(n, arf);
    }

    /// @brief Single-precision overload of `blas_rfp_cholesky_in_place`.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
    /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, float* const arf) noexcept
    {
        return blas_rfp_cholesky_impl(n, arf);
    }

    /// @brief Computes `W = alpha * alpha^T - (L L^T)^{-1}` in place on a double normal lower RFP factor.
    /// @param[in] n Matrix order.
    /// @param[in,out] w_rfp Contiguous buffer of length `n * (n + 1) / 2` overwritten with symmetric `W`.
    /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_compute_w(const std::size_t n, double* const w_rfp, const double* const alpha) noexcept
    {
        return blas_rfp_compute_w_impl(n, w_rfp, alpha);
    }

    /// @brief Single-precision overload of `blas_rfp_compute_w`.
    /// @param[in] n Matrix order.
    /// @param[in,out] w_rfp Contiguous buffer of length `n * (n + 1) / 2` overwritten with symmetric `W`.
    /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_compute_w(const std::size_t n, float* const w_rfp, const float* const alpha) noexcept
    {
        return blas_rfp_compute_w_impl(n, w_rfp, alpha);
    }

    /// @brief Computes `W = alpha * alpha^T - (L L^T)^{-1}` using RFP scratch on a double normal lower RFP factor.
    /// @param[in] n Matrix order.
    /// @param[in] l_rfp Read-only normal lower RFP factor `L`.
    /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
    /// @param[out] z_rfp Non-aliasing RFP scratch overwritten with `L^{-1}`.
    /// @param[out] w_rfp RFP output buffer receiving symmetric `W` (may alias `l_rfp`).
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_compute_w_with_scratch(
        const std::size_t n,
        const double* const l_rfp,
        const double* const alpha,
        double* const z_rfp,
        double* const w_rfp
    ) noexcept
    {
        return blas_rfp_compute_w_with_scratch_impl(n, l_rfp, alpha, z_rfp, w_rfp);
    }

    /// @brief Single-precision overload of `blas_rfp_compute_w_with_scratch`.
    /// @param[in] n Matrix order.
    /// @param[in] l_rfp Read-only normal lower RFP factor `L`.
    /// @param[in] alpha Solved weight vector `A^{-1} y` of length `n`.
    /// @param[out] z_rfp Non-aliasing RFP scratch overwritten with `L^{-1}`.
    /// @param[out] w_rfp RFP output buffer receiving symmetric `W` (may alias `l_rfp`).
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_compute_w_with_scratch(
        const std::size_t n, const float* const l_rfp, const float* const alpha, float* const z_rfp, float* const w_rfp
    ) noexcept
    {
        return blas_rfp_compute_w_with_scratch_impl(n, l_rfp, alpha, z_rfp, w_rfp);
    }

}  // namespace cxxgpr::detail
