// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-06, REQ-07, REQ-08, REQ-11, DES-02, DES-03, DES-04, DES-13, DES-16, DES-20
/// @file rfp_test.cpp
/// @brief Unit, property, zero-allocation, thread-invariance, and negative tests for internal RFP linear algebra.
/// @details Verifies normal lower LAPACK RFP layout bijectivity, Cholesky factorization with hysteresis jitter,
/// triangular forward/backward/LLT solves, in-place W = alpha * alpha^T - A^-1 without n x n scratch, LOO
/// diagonal inversion, symmetric matvec, promoted residuals, OpenMP thread invariance, and zero heap allocation.

#include "linalg/rfp.hpp"

#include "cxxgpr/core/build_info.hpp"
#include "cxxgpr/linalg/cholesky.hpp"
#include "cxxgpr/linalg/dense.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "allocation_audit.hpp"
#include "linalg/blas_backend.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace
{

    /// @brief Brings CholeskyStage into the anonymous test namespace.
    using cxxgpr::CholeskyStage;
    /// @brief Brings GprErrorCode into the anonymous test namespace.
    using cxxgpr::GprErrorCode;
    /// @brief Brings JitterPolicy into the anonymous test namespace.
    using cxxgpr::JitterPolicy;
    /// @brief Brings mutable MatrixMut view into the anonymous test namespace.
    using cxxgpr::MatrixMut;
    /// @brief Brings read-only MatrixRef view into the anonymous test namespace.
    using cxxgpr::MatrixRef;
    /// @brief Brings internal factor validation toggle into the anonymous test namespace.
    using cxxgpr::linalg::detail::FactorValidation;
    /// @brief Brings RFP element count overflow check into the anonymous test namespace.
    using cxxgpr::linalg::rfp::checked_rfp_size;
    /// @brief Brings dense-to-RFP lower triangle packer into the anonymous test namespace.
    using cxxgpr::linalg::rfp::dense_lower_to_rfp;
    /// @brief Brings RFP diagonal shift helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_add_to_diag;
    /// @brief Brings in-place RFP Cholesky routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_cholesky_in_place;
    /// @brief Brings adaptive jitter RFP Cholesky routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_cholesky_with_jitter;
    /// @brief Brings in-place RFP inverse-Gram `W` routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_compute_w;
    /// @brief Brings contiguous RFP copy routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_copy;
    /// @brief Brings hysteresis jitter RFP factorization routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_factor_with_jitter_hysteresis;
    /// @brief Brings deterministic symmetric RFP Frobenius inner product into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_frobenius;
    /// @brief Brings normal lower RFP index mapper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_index;
    /// @brief Brings RFP LOO diagonal inverse helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_inv_diag_from_l;
    /// @brief Brings compensated RFP log-determinant helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_log_det_from_l;
    /// @brief Brings float-to-double promoted RFP residual helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_promoted_residual_into;
    /// @brief Brings contiguous RFP finiteness validator into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_require_finite;
    /// @brief Brings RFP packed scalar count helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_size;
    /// @brief Brings combined RFP `L L^T` solve routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_solve_llt_in_place;
    /// @brief Brings RFP lower forward solve routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_solve_lower_in_place;
    /// @brief Brings RFP backward transpose solve routine into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_solve_lower_transpose_in_place;
    /// @brief Brings RFP symmetric matrix-vector product helper into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_symv;
    /// @brief Brings RFP-to-dense lower unpacker into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_to_dense_lower;
    /// @brief Brings non-throwing RFP Cholesky probe into the anonymous test namespace.
    using cxxgpr::linalg::rfp::rfp_try_cholesky_in_place;
    /// @brief Brings mutable RFP view into the anonymous test namespace.
    using cxxgpr::linalg::rfp::RfpMut;
    /// @brief Brings read-only RFP view into the anonymous test namespace.
    using cxxgpr::linalg::rfp::RfpView;
    /// @brief Brings allocation audit mode into the anonymous test namespace.
    using cxxgpr::test_support::AuditMode;
    /// @brief Brings RAII heap allocation audit scope into the anonymous test namespace.
    using cxxgpr::test_support::NoAllocationScope;

    /// @brief Returns true when the compiled library links an external BLAS backend.
    /// @return True when an external vendor BLAS backend is linked, false for BuiltIn.
    [[nodiscard]] bool has_external_blas_backend() noexcept
    {
        const auto info = cxxgpr::build_info();
        for (const auto& dep : info.dependencies)
        {
            if (dep.name == "blas_backend")
            {
                return dep.version != "BuiltIn";
            }
        }
        return false;
    }

    /// @brief Returns the raw IEEE-754 bit pattern of a binary32 or binary64 scalar.
    /// @tparam T Scalar type (`double` or `float`).
    /// @param[in] value Input floating-point value.
    /// @return Bit representation for bitwise equality checks.
    template <typename T> [[nodiscard]] auto bit_pattern(T value) noexcept
    {
        if constexpr (std::same_as<T, double>)
        {
            return std::bit_cast<std::uint64_t>(value);
        }
        else
        {
            return std::bit_cast<std::uint32_t>(value);
        }
    }

    /// @brief Constructs the lower triangle of a synthetic well-conditioned RBF Gram matrix in dense column-major
    /// layout.
    /// @tparam Scalar Storage scalar type (`double` or `float`).
    /// @param[in] n Matrix order.
    /// @param[in] diag_shift Positive diagonal shift ensuring strict positive definiteness.
    /// @return Dense column-major `n x n` matrix vector with populated lower triangle.
    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_rbf_gram_dense(std::size_t n, Scalar diag_shift)
    {
        std::vector<Scalar> a(n * n, Scalar{0});
        for (std::size_t col = 0U; col < n; ++col)
        {
            for (std::size_t row = col; row < n; ++row)
            {
                const auto d = static_cast<double>(row - col) * 0.27;
                double v = std::exp(-0.5 * d * d);
                if (row == col)
                {
                    v += static_cast<double>(diag_shift);
                }
                a[(col * n) + row] = static_cast<Scalar>(v);
            }
        }
        return a;
    }

    /// @brief Constructs a synthetic well-conditioned RBF Gram matrix packed in normal lower RFP layout.
    /// @tparam Scalar Storage scalar type (`double` or `float`).
    /// @param[in] n Matrix order.
    /// @param[in] diag_shift Positive diagonal shift ensuring strict positive definiteness.
    /// @return Flat RFP vector of length `n * (n + 1) / 2`.
    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_rbf_gram_rfp(std::size_t n, Scalar diag_shift)
    {
        const auto dense = make_rbf_gram_dense<Scalar>(n, diag_shift);
        std::vector<Scalar> arf(rfp_size(n), Scalar{0});
        EXPECT_TRUE(
            dense_lower_to_rfp(MatrixRef<Scalar>(dense.data(), n, n), RfpMut<Scalar>(arf.data(), n)).has_value()
        );
        return arf;
    }

    /// @brief Generates a deterministic oscillatory right-hand-side test vector of length `len`.
    /// @tparam Scalar Vector element type (`double` or `float`).
    /// @param[in] len Vector length.
    /// @return Deterministically populated vector of length `len`.
    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_test_vec(std::size_t len)
    {
        std::vector<Scalar> v(len);
        for (std::size_t i = 0U; i < len; ++i)
        {
            v[i] = static_cast<Scalar>(std::sin(0.37 * static_cast<double>(i + 1U)) + 0.15);
        }
        return v;
    }

    /// @brief Verifies RFP index bijection across odd/even sizes and dense-to-RFP round trips.
    TEST(RfpLinalgTest, IndexBijectionAndDenseRoundTrip)
    {
        const auto ov = checked_rfp_size(std::numeric_limits<std::size_t>::max());
        ASSERT_FALSE(ov.has_value());
        EXPECT_EQ(ov.error().code(), GprErrorCode::SizeOverflow);

        constexpr std::array<std::size_t, 12> sizes{1U, 2U, 3U, 4U, 5U, 7U, 8U, 15U, 16U, 63U, 64U, 65U};
        for (const std::size_t n : sizes)
        {
            const std::size_t packed = rfp_size(n);
            EXPECT_EQ(packed, (n * (n + 1U)) / 2U);
            std::vector<bool> seen(packed, false);
            std::vector<double> dense(n * n, 999.0);
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    const std::size_t idx = rfp_index(n, row, col);
                    ASSERT_LT(idx, packed);
                    EXPECT_FALSE(seen[idx]) << "Collision at n=" << n << " (" << row << "," << col << ")";
                    seen[idx] = true;
                    dense[(col * n) + row] = static_cast<double>((row * n) + col + 1U);
                }
            }
            for (const bool b : seen)
            {
                EXPECT_TRUE(b);
            }

            std::vector<double> arf(packed, 0.0);
            ASSERT_TRUE(
                dense_lower_to_rfp(MatrixRef<double>(dense.data(), n, n), RfpMut<double>(arf.data(), n)).has_value()
            );
            const RfpView<double> rv(arf.data(), n);
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    EXPECT_DOUBLE_EQ(rv(row, col), dense[(col * n) + row]);
                    const std::size_t sym_r = col;
                    const std::size_t sym_c = row;
                    EXPECT_DOUBLE_EQ(rv.at_symmetric(sym_r, sym_c), dense[(col * n) + row]);
                }
            }

            std::vector<double> restored(n * n, -1.0);
            ASSERT_TRUE(rfp_to_dense_lower(rv, MatrixMut<double>(restored.data(), n, n)).has_value());
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = 0U; row < n; ++row)
                {
                    if (row < col)
                    {
                        EXPECT_DOUBLE_EQ(restored[(col * n) + row], 0.0);
                    }
                    else
                    {
                        EXPECT_DOUBLE_EQ(restored[(col * n) + row], dense[(col * n) + row]);
                    }
                }
            }
        }
    }

    /// @brief Verifies Cholesky, triangular solves, log-det, W, LOO diagonal, SYMV, and Frobenius parity vs dense.
    /// @tparam Scalar Floating-point scalar type under test (`double` or `float`).
    template <typename Scalar> void verify_cholesky_solve_w_loo_parity()
    {
        constexpr std::array<std::size_t, 12> sizes{1U, 2U, 3U, 4U, 5U, 7U, 15U, 16U, 63U, 64U, 65U, 129U};
        const bool is_f64 = std::same_as<Scalar, double>;
        const Scalar shift = is_f64 ? static_cast<Scalar>(0.05) : static_cast<Scalar>(0.05F);
        const double l_tol = is_f64 ? 1e-12 : 1e-5;
        const double w_tol = is_f64 ? 1e-11 : 1e-4;

        for (const std::size_t n : sizes)
        {
            std::vector<Scalar> dense_a = make_rbf_gram_dense<Scalar>(n, shift);
            std::vector<Scalar> rfp_a = make_rbf_gram_rfp<Scalar>(n, shift);

            std::vector<Scalar> dense_l = dense_a;
            ASSERT_TRUE(cxxgpr::linalg::cholesky_lower_in_place(MatrixMut<Scalar>(dense_l.data(), n, n)).has_value());

            std::vector<Scalar> rfp_l = rfp_a;
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<Scalar>(rfp_l.data(), n)).has_value());

            std::vector<Scalar> rfp_l_expanded(n * n, Scalar{0});
            ASSERT_TRUE(
                rfp_to_dense_lower(RfpView<Scalar>(rfp_l.data(), n), MatrixMut<Scalar>(rfp_l_expanded.data(), n, n))
                    .has_value()
            );
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    EXPECT_NEAR(
                        static_cast<double>(rfp_l_expanded[(col * n) + row]),
                        static_cast<double>(dense_l[(col * n) + row]), l_tol
                    ) << "n="
                      << n << " (" << row << "," << col << ")";
                }
            }

            // Log determinant parity
            const auto dense_ldet = cxxgpr::linalg::log_det_from_l(MatrixRef<Scalar>(dense_l.data(), n, n));
            const auto rfp_ldet = rfp_log_det_from_l(RfpView<Scalar>(rfp_l.data(), n));
            ASSERT_TRUE(dense_ldet.has_value());
            ASSERT_TRUE(rfp_ldet.has_value());
            EXPECT_NEAR(*rfp_ldet, *dense_ldet, l_tol * static_cast<double>(n));

            // Forward, backward, and LLT vector solves
            const auto rhs_init = make_test_vec<Scalar>(n);
            {
                auto d_fwd = rhs_init;
                auto r_fwd = rhs_init;
                ASSERT_TRUE(
                    cxxgpr::linalg::solve_lower_in_place(
                        MatrixRef<Scalar>(dense_l.data(), n, n), MatrixMut<Scalar>(d_fwd.data(), n, 1U)
                    )
                        .has_value()
                );
                ASSERT_TRUE(
                    rfp_solve_lower_in_place(RfpView<Scalar>(rfp_l.data(), n), std::span<Scalar>(r_fwd)).has_value()
                );

                auto d_bwd = d_fwd;
                auto r_bwd = r_fwd;
                ASSERT_TRUE(
                    cxxgpr::linalg::solve_lower_transpose_in_place(
                        MatrixRef<Scalar>(dense_l.data(), n, n), MatrixMut<Scalar>(d_bwd.data(), n, 1U)
                    )
                        .has_value()
                );
                ASSERT_TRUE(
                    rfp_solve_lower_transpose_in_place(RfpView<Scalar>(rfp_l.data(), n), std::span<Scalar>(r_bwd))
                        .has_value()
                );

                auto r_llt = rhs_init;
                ASSERT_TRUE(
                    rfp_solve_llt_in_place(RfpView<Scalar>(rfp_l.data(), n), std::span<Scalar>(r_llt)).has_value()
                );

                for (std::size_t i = 0U; i < n; ++i)
                {
                    EXPECT_NEAR(static_cast<double>(r_fwd[i]), static_cast<double>(d_fwd[i]), l_tol);
                    EXPECT_NEAR(static_cast<double>(r_bwd[i]), static_cast<double>(d_bwd[i]), l_tol);
                    EXPECT_NEAR(static_cast<double>(r_llt[i]), static_cast<double>(d_bwd[i]), l_tol);
                }

                // Multi-RHS matrix solve parity (cols = 7)
                constexpr std::size_t nrhs = 7U;
                std::vector<Scalar> rhs_mat(n * nrhs, Scalar{0});
                for (std::size_t c = 0U; c < nrhs; ++c)
                {
                    for (std::size_t r = 0U; r < n; ++r)
                    {
                        rhs_mat[(c * n) + r] = rhs_init[r] + static_cast<Scalar>(0.1 * static_cast<double>(c));
                    }
                }
                auto d_mat = rhs_mat;
                auto r_mat = rhs_mat;
                ASSERT_TRUE(
                    cxxgpr::linalg::solve_llt_in_place(
                        MatrixRef<Scalar>(dense_l.data(), n, n), MatrixMut<Scalar>(d_mat.data(), n, nrhs)
                    )
                        .has_value()
                );
                ASSERT_TRUE(
                    rfp_solve_llt_in_place(RfpView<Scalar>(rfp_l.data(), n), MatrixMut<Scalar>(r_mat.data(), n, nrhs))
                        .has_value()
                );
                for (std::size_t idx = 0U; idx < n * nrhs; ++idx)
                {
                    EXPECT_NEAR(static_cast<double>(r_mat[idx]), static_cast<double>(d_mat[idx]), l_tol);
                }

                // rfp_symv parity check: A * (A^-1 rhs) == rhs
                std::vector<Scalar> symv_out(n, Scalar{1.25});
                ASSERT_TRUE(rfp_symv(
                    RfpView<Scalar>(rfp_a.data(), n), Scalar{1}, std::span<const Scalar>(r_llt), Scalar{0},
                    std::span<Scalar>(symv_out)
                )
                        .has_value());
                for (std::size_t i = 0U; i < n; ++i)
                {
                    EXPECT_NEAR(static_cast<double>(symv_out[i]), static_cast<double>(rhs_init[i]), l_tol * 4.0);
                }

                // W matrix parity (both out-of-place and in-place w == l)
                std::vector<Scalar> z_scratch(n * n, Scalar{0});
                std::vector<Scalar> dense_w(n * n, Scalar{0});
                ASSERT_TRUE(
                    cxxgpr::detail::blas_compute_w_lower(
                        n, dense_l.data(), n, d_bwd.data(), z_scratch.data(), n, dense_w.data(), n
                    )
                );

                std::vector<Scalar> rfp_w_out(rfp_size(n), Scalar{0});
                ASSERT_TRUE(rfp_compute_w(
                    RfpView<Scalar>(rfp_l.data(), n), std::span<const Scalar>(r_llt),
                    RfpMut<Scalar>(rfp_w_out.data(), n)
                )
                        .has_value());
                std::vector<Scalar> rfp_w_inplace = rfp_l;
                ASSERT_TRUE(rfp_compute_w(
                    RfpView<Scalar>(rfp_w_inplace.data(), n), std::span<const Scalar>(r_llt),
                    RfpMut<Scalar>(rfp_w_inplace.data(), n)
                )
                        .has_value());

                const RfpView<Scalar> wv_out(rfp_w_out.data(), n);
                const RfpView<Scalar> wv_inp(rfp_w_inplace.data(), n);
                for (std::size_t col = 0U; col < n; ++col)
                {
                    for (std::size_t row = col; row < n; ++row)
                    {
                        const auto ref_w = static_cast<double>(dense_w[(col * n) + row]);
                        const double entry_tol = is_f64 ? w_tol : (1e-4 * (1.0 + std::abs(ref_w)));
                        EXPECT_NEAR(static_cast<double>(wv_out(row, col)), ref_w, entry_tol)
                            << "n=" << n << " (" << row << "," << col << ")";
                        EXPECT_EQ(bit_pattern(wv_inp(row, col)), bit_pattern(wv_out(row, col)));
                    }
                }

                // Frobenius inner product parity: <W, A>_F == <dense_w, dense_a>_F
                std::vector<double> col_p(n, 0.0);
                const double rfp_frob =
                    rfp_frobenius(wv_out, RfpView<Scalar>(rfp_a.data(), n), std::span<double>(col_p));
                const auto dense_frob = cxxgpr::linalg::frobenius_lower(
                    MatrixRef<Scalar>(dense_w.data(), n, n), MatrixRef<Scalar>(dense_a.data(), n, n)
                );
                ASSERT_TRUE(dense_frob.has_value());
                EXPECT_NEAR(rfp_frob, *dense_frob, w_tol * static_cast<double>(n));

                // LOO inverse diagonal parity
                std::vector<Scalar> dense_q(n, Scalar{0});
                std::vector<double> rfp_q(n, 0.0);
                std::vector<Scalar> z_rfp_scratch(rfp_size(n), Scalar{0});
                ASSERT_TRUE(
                    cxxgpr::linalg::inv_diag_from_chol_l(
                        MatrixRef<Scalar>(dense_l.data(), n, n), std::span<Scalar>(dense_q),
                        MatrixMut<Scalar>(z_scratch.data(), n, n)
                    )
                        .has_value()
                );
                ASSERT_TRUE(rfp_inv_diag_from_l(
                    RfpView<Scalar>(rfp_l.data(), n), RfpMut<Scalar>(z_rfp_scratch.data(), n), std::span<double>(rfp_q)
                )
                        .has_value());
                for (std::size_t i = 0U; i < n; ++i)
                {
                    EXPECT_NEAR(rfp_q[i], static_cast<double>(dense_q[i]), w_tol);
                }
            }
        }
    }

    /// @brief Verifies full RFP vs dense numerical parity in binary64 precision across odd and even sizes.
    TEST(RfpLinalgTest, ParityWithDenseDoubleAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_w_loo_parity<double>();
    }

    /// @brief Verifies full RFP vs dense numerical parity in binary32 precision across odd and even sizes.
    TEST(RfpLinalgTest, ParityWithDenseFloatAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_w_loo_parity<float>();
    }

    /// @brief Verifies binary64 RFP parity vs dense on large multi-block sizes (`389`, `512`, `513`) including
    /// multi-RHS.
    TEST(RfpLinalgTest, LargeOddAndEvenSizesParityAndMultiBlockW)
    {
        for (const std::size_t n : {std::size_t{389U}, std::size_t{512U}, std::size_t{513U}})
        {
            const std::vector<double> dense_a = make_rbf_gram_dense<double>(n, 0.05);
            const std::vector<double> rfp_a = make_rbf_gram_rfp<double>(n, 0.05);

            std::vector<double> dense_l = dense_a;
            ASSERT_TRUE(cxxgpr::linalg::cholesky_lower_in_place(MatrixMut<double>(dense_l.data(), n, n)).has_value());

            std::vector<double> rfp_l = rfp_a;
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(rfp_l.data(), n)).has_value());

            const auto rhs = make_test_vec<double>(n);
            auto d_alpha = rhs;
            auto r_alpha = rhs;
            ASSERT_TRUE(
                cxxgpr::linalg::solve_llt_in_place(
                    MatrixRef<double>(dense_l.data(), n, n), MatrixMut<double>(d_alpha.data(), n, 1U)
                )
                    .has_value()
            );
            ASSERT_TRUE(
                rfp_solve_llt_in_place(RfpView<double>(rfp_l.data(), n), std::span<double>(r_alpha)).has_value()
            );

            std::vector<double> z_dense(n * n, 0.0);
            std::vector<double> w_dense(n * n, 0.0);
            ASSERT_TRUE(
                cxxgpr::detail::blas_compute_w_lower(
                    n, dense_l.data(), n, d_alpha.data(), z_dense.data(), n, w_dense.data(), n
                )
            );

            std::vector<double> w_rfp = rfp_l;
            ASSERT_TRUE(rfp_compute_w(
                RfpView<double>(w_rfp.data(), n), std::span<const double>(r_alpha), RfpMut<double>(w_rfp.data(), n)
            )
                    .has_value());

            double max_diff = 0.0;
            const RfpView<double> wv(w_rfp.data(), n);
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    max_diff = std::max(max_diff, std::abs(wv(row, col) - w_dense[(col * n) + row]));
                }
            }
            EXPECT_LT(max_diff, 1e-10) << "n=" << n;

            // Multi-RHS solve parity across OpenMP & block size 64/48 boundaries (nrhs = 150)
            constexpr std::size_t nrhs = 150U;
            std::vector<double> b_dense(n * nrhs);
            for (std::size_t c = 0U; c < nrhs; ++c)
            {
                for (std::size_t r = 0U; r < n; ++r)
                {
                    b_dense[(c * n) + r] = std::sin(0.03 * static_cast<double>(r + (c * 3U) + 1U));
                }
            }
            auto b_rfp = b_dense;
            ASSERT_TRUE(
                cxxgpr::linalg::solve_llt_in_place(
                    MatrixRef<double>(dense_l.data(), n, n), MatrixMut<double>(b_dense.data(), n, nrhs)
                )
                    .has_value()
            );
            ASSERT_TRUE(
                rfp_solve_llt_in_place(RfpView<double>(rfp_l.data(), n), MatrixMut<double>(b_rfp.data(), n, nrhs))
                    .has_value()
            );
            double max_solve_diff = 0.0;
            for (std::size_t idx = 0U; idx < n * nrhs; ++idx)
            {
                max_solve_diff = std::max(max_solve_diff, std::abs(b_rfp[idx] - b_dense[idx]));
            }
            EXPECT_LT(max_solve_diff, 1e-10) << "n=" << n;
        }
    }

    /// @brief Verifies float-to-double promoted RFP residual parity against dense symmetric storage with zero heap
    /// allocs.
    TEST(RfpLinalgTest, PromotedResidualParityAndZeroAlloc)
    {
        for (const std::size_t n : {std::size_t{63U}, std::size_t{64U}, std::size_t{129U}})
        {
            const std::vector<float> a_dense = make_rbf_gram_dense<float>(n, 0.02F);
            const std::vector<float> a_rfp = make_rbf_gram_rfp<float>(n, 0.02F);
            std::vector<float> a_sym = a_dense;
            cxxgpr::symmetrize_lower(MatrixMut<float>(a_sym.data(), n, n));

            const auto alpha = make_test_vec<double>(n);
            const auto y = make_test_vec<double>(n);
            std::vector<double> res_dense(n, 0.0);
            std::vector<double> res_rfp(n, 0.0);
            std::vector<double> row_abs(n, 0.0);
            std::vector<double> sum_s(n, 0.0);

            const auto norm_d = cxxgpr::promoted_residual_into(
                MatrixRef<float>(a_sym.data(), n, n), std::span<const double>(alpha), std::span<const double>(y),
                std::span<double>(res_dense), std::span<double>(row_abs), std::span<double>(sum_s)
            );
            ASSERT_TRUE(norm_d.has_value());

            std::expected<double, cxxgpr::GprError> norm_r;
            {
                const NoAllocationScope audit(AuditMode::CppAndEigen);
                norm_r = rfp_promoted_residual_into(
                    RfpView<float>(a_rfp.data(), n), std::span<const double>(alpha), std::span<const double>(y),
                    std::span<double>(res_rfp), std::span<double>(row_abs), std::span<double>(sum_s)
                );
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            ASSERT_TRUE(norm_r.has_value());
            EXPECT_NEAR(*norm_r, *norm_d, 1e-11);
            for (std::size_t i = 0U; i < n; ++i)
            {
                EXPECT_NEAR(res_rfp[i], res_dense[i], 1e-11);
            }
        }
    }

    /// @brief Verifies adaptive hysteresis jitter schedule (`backup`-first reuse and escalation) with zero heap allocs.
    TEST(RfpLinalgTest, HysteresisJitterRetriesAndZeroAlloc)
    {
        for (const std::size_t n : {std::size_t{65U}, std::size_t{128U}})
        {
            // Construct rank-deficient Gram + small negative shift so j = 0 fails in T22/A11 and jitter rescues it.
            std::vector<double> base_dense(n * n, 0.0);
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    const double v = (row < n - 1U && col < n - 1U) ? 1.0 : 0.0;
                    base_dense[(col * n) + row] = (row == col && row == n - 1U) ? -1e-4 : v;
                }
            }
            std::vector<double> base_rfp(rfp_size(n), 0.0);
            ASSERT_TRUE(
                dense_lower_to_rfp(MatrixRef<double>(base_dense.data(), n, n), RfpMut<double>(base_rfp.data(), n))
                    .has_value()
            );

            const auto policy = JitterPolicy::adaptive(1e-6, 10.0, 6U, 1.0);
            ASSERT_TRUE(policy.has_value());

            std::vector<double> work = base_rfp;
            std::vector<double> backup(rfp_size(n), 0.0);
            double cached_jitter = 0.0;
            std::size_t rebuild_count = 0U;

            std::expected<double, cxxgpr::GprError> res1;
            {
                const NoAllocationScope audit(AuditMode::CppAndEigen);
                res1 = rfp_factor_with_jitter_hysteresis(
                    RfpMut<double>(work.data(), n), RfpMut<double>(backup.data(), n), cached_jitter, *policy,
                    CholeskyStage::Fit, [&]() -> std::expected<void, cxxgpr::GprError>
                {
                    ++rebuild_count;
                    return rfp_copy(RfpView<double>(base_rfp.data(), n), RfpMut<double>(work.data(), n));
                }
                );
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            ASSERT_TRUE(res1.has_value());
            EXPECT_GT(*res1, 1e-4);
            EXPECT_EQ(rebuild_count, 1U);
            EXPECT_DOUBLE_EQ(cached_jitter, *res1);

            // Second ill-conditioned call uses backup-first without calling rebuild_a.
            work = base_rfp;
            std::expected<double, cxxgpr::GprError> res2;
            {
                const NoAllocationScope audit(AuditMode::CppAndEigen);
                res2 = rfp_factor_with_jitter_hysteresis(
                    RfpMut<double>(work.data(), n), RfpMut<double>(backup.data(), n), cached_jitter, *policy,
                    CholeskyStage::Fit, [&]() -> std::expected<void, cxxgpr::GprError>
                {
                    ++rebuild_count;
                    return {};
                }
                );
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            ASSERT_TRUE(res2.has_value());
            EXPECT_DOUBLE_EQ(*res2, *res1);
            EXPECT_EQ(rebuild_count, 1U);
        }
    }

    /// @brief Verifies zero heap allocations across all RFP Cholesky, solve, log-det, W, LOO, and Frobenius paths.
    TEST(RfpLinalgTest, ZeroAllocationOnHotPathOperations)
    {
        for (const std::size_t n : {std::size_t{64U}, std::size_t{129U}, std::size_t{512U}})
        {
            const std::vector<double> base_rfp = make_rbf_gram_rfp<double>(n, 0.05);
            std::vector<double> work = base_rfp;
            std::vector<double> w_rfp(rfp_size(n), 0.0);
            std::vector<double> z_rfp(rfp_size(n), 0.0);
            std::vector<double> rhs = make_test_vec<double>(n);
            std::vector<double> mat_rhs(n * 16U, 1.0);
            std::vector<double> q_diag(n, 0.0);
            std::vector<double> partials(n, 0.0);

            const NoAllocationScope audit(AuditMode::CppAndEigen);
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(work.data(), n)).has_value());
            const auto ldet = rfp_log_det_from_l(RfpView<double>(work.data(), n), FactorValidation::AlreadyValidated);
            EXPECT_TRUE(ldet.has_value());
            ASSERT_TRUE(rfp_solve_llt_in_place(
                RfpView<double>(work.data(), n), std::span<double>(rhs), FactorValidation::AlreadyValidated
            )
                    .has_value());
            ASSERT_TRUE(rfp_solve_llt_in_place(
                RfpView<double>(work.data(), n), MatrixMut<double>(mat_rhs.data(), n, 16U),
                FactorValidation::AlreadyValidated
            )
                    .has_value());
            ASSERT_TRUE(rfp_compute_w(
                RfpView<double>(work.data(), n), std::span<const double>(rhs), RfpMut<double>(w_rfp.data(), n),
                FactorValidation::AlreadyValidated
            )
                    .has_value());
            ASSERT_TRUE(rfp_inv_diag_from_l(
                RfpView<double>(work.data(), n), RfpMut<double>(z_rfp.data(), n), std::span<double>(q_diag),
                FactorValidation::AlreadyValidated
            )
                    .has_value());
            const double frob =
                rfp_frobenius(RfpView<double>(w_rfp.data(), n), RfpView<double>(base_rfp.data(), n), partials);
            EXPECT_TRUE(std::isfinite(frob));
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief Verifies bitwise invariance across OpenMP thread counts (`1` vs `4`) on the BuiltIn backend.
    TEST(RfpLinalgTest, ParallelBitwiseThreadCountInvariance)
    {
        constexpr std::size_t n = 513U;
        const auto base_rfp = make_rbf_gram_rfp<double>(n, 0.05);
        const auto rhs_init = make_test_vec<double>(n);

        struct Snapshot
        {
            std::vector<double> l;
            std::vector<double> x;
            std::vector<double> w;
            std::vector<double> q;
            double frob{0.0};
        };

        auto run_threads = [&](int threads) -> Snapshot
        {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            Snapshot snap;
            snap.l = base_rfp;
            snap.x = rhs_init;
            snap.w.assign(rfp_size(n), 0.0);
            snap.q.assign(n, 0.0);
            std::vector<double> z_rfp(rfp_size(n), 0.0);
            std::vector<double> partials(n, 0.0);
            {
                const NoAllocationScope audit(AuditMode::CppAndEigen);
                EXPECT_TRUE(rfp_cholesky_in_place(RfpMut<double>(snap.l.data(), n)).has_value());
                EXPECT_TRUE(
                    rfp_solve_llt_in_place(RfpView<double>(snap.l.data(), n), std::span<double>(snap.x)).has_value()
                );
                EXPECT_TRUE(rfp_compute_w(
                    RfpView<double>(snap.l.data(), n), std::span<const double>(snap.x), RfpMut<double>(snap.w.data(), n)
                )
                        .has_value());
                EXPECT_TRUE(rfp_inv_diag_from_l(
                    RfpView<double>(snap.l.data(), n), RfpMut<double>(z_rfp.data(), n), std::span<double>(snap.q)
                )
                        .has_value());
                snap.frob = rfp_frobenius(
                    RfpView<double>(snap.w.data(), n), RfpView<double>(base_rfp.data(), n), std::span<double>(partials)
                );
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            return snap;
        };

#ifdef _OPENMP
        const int saved_threads = omp_get_max_threads();
#endif
        const Snapshot s1 = run_threads(1);
        const Snapshot s4 = run_threads(4);
        const Snapshot s4_repeat = run_threads(4);
#ifdef _OPENMP
        omp_set_num_threads(saved_threads);
#endif

        const bool ext_blas = has_external_blas_backend();
        ASSERT_EQ(s1.l.size(), s4.l.size());
        for (std::size_t i = 0U; i < s4.l.size(); ++i)
        {
            EXPECT_EQ(bit_pattern(s4.l[i]), bit_pattern(s4_repeat.l[i]));
            EXPECT_EQ(bit_pattern(s4.w[i]), bit_pattern(s4_repeat.w[i]));
            if (!ext_blas)
            {
                EXPECT_EQ(bit_pattern(s1.l[i]), bit_pattern(s4.l[i]));
                EXPECT_EQ(bit_pattern(s1.w[i]), bit_pattern(s4.w[i]));
            }
            else
            {
                EXPECT_NEAR(s1.l[i], s4.l[i], 1e-11);
                EXPECT_NEAR(s1.w[i], s4.w[i], 1e-10);
            }
        }
        for (std::size_t i = 0U; i < n; ++i)
        {
            EXPECT_EQ(bit_pattern(s4.x[i]), bit_pattern(s4_repeat.x[i]));
            EXPECT_EQ(bit_pattern(s4.q[i]), bit_pattern(s4_repeat.q[i]));
            if (!ext_blas)
            {
                EXPECT_EQ(bit_pattern(s1.x[i]), bit_pattern(s4.x[i]));
                EXPECT_EQ(bit_pattern(s1.q[i]), bit_pattern(s4.q[i]));
            }
            else
            {
                EXPECT_NEAR(s1.x[i], s4.x[i], 1e-11);
                EXPECT_NEAR(s1.q[i], s4.q[i], 1e-10);
            }
        }
        EXPECT_EQ(bit_pattern(s4.frob), bit_pattern(s4_repeat.frob));
        if (!ext_blas)
        {
            EXPECT_EQ(bit_pattern(s1.frob), bit_pattern(s4.frob));
        }
        else
        {
            EXPECT_NEAR(s1.frob, s4.frob, 1e-10);
        }
    }

    /// @brief Verifies negative error handling for empty inputs, non-finite elements, mismatches, and non-SPD matrices.
    TEST(RfpLinalgTest, NegativeValidationAndNonSpdFailures)
    {
        const RfpMut<double> empty_rfp;
        EXPECT_EQ(rfp_require_finite(empty_rfp.as_ref()).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(rfp_cholesky_in_place(empty_rfp).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(rfp_try_cholesky_in_place(empty_rfp).error().code(), GprErrorCode::EmptyInput);

        // Non-finite inputs across A11, A21, T22
        constexpr std::size_t n = 9U;
        for (const auto& [r, c] : std::array<std::pair<std::size_t, std::size_t>, 3>{
                 {{1U, 1U}, {6U, 1U}, {7U, 6U}}
        })
        {
            auto a = make_rbf_gram_rfp<double>(n, 0.1);
            RfpMut<double> view(a.data(), n);
            view(r, c) = std::numeric_limits<double>::quiet_NaN();
            EXPECT_EQ(rfp_require_finite(view.as_ref()).error().code(), GprErrorCode::NonFiniteInput);
            EXPECT_EQ(rfp_cholesky_in_place(view).error().code(), GprErrorCode::NonFiniteInput);
        }

        // Non-SPD pivot in A11 and non-SPD pivot in T22
        for (const std::size_t bad_diag : {std::size_t{2U}, std::size_t{7U}})
        {
            auto a = make_rbf_gram_rfp<double>(n, 0.1);
            RfpMut<double> view(a.data(), n);
            view(bad_diag, bad_diag) = -0.5;
            const auto try_res = rfp_try_cholesky_in_place(view);
            ASSERT_TRUE(try_res.has_value());
            EXPECT_FALSE(*try_res);

            auto a2 = make_rbf_gram_rfp<double>(n, 0.1);
            RfpMut<double> view2(a2.data(), n);
            view2(bad_diag, bad_diag) = -0.5;
            const auto chol_res = rfp_cholesky_in_place(view2, CholeskyStage::Fit);
            ASSERT_FALSE(chol_res.has_value());
            EXPECT_EQ(chol_res.error().code(), GprErrorCode::CholeskyFailed);
        }

        // Mismatched lengths & zero diagonal in solve / log_det / compute_w
        auto l = make_rbf_gram_rfp<double>(n, 0.1);
        ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(l.data(), n)).has_value());
        std::vector<double> short_vec(n - 1U, 1.0);
        EXPECT_EQ(
            rfp_solve_llt_in_place(RfpView<double>(l.data(), n), std::span<double>(short_vec)).error().code(),
            GprErrorCode::LengthMismatch
        );

        RfpMut<double> bad_l(l.data(), n);
        bad_l(7U, 7U) = 0.0;
        std::vector<double> rhs(n, 1.0);
        std::vector<double> w_out(rfp_size(n), 0.0);
        EXPECT_EQ(rfp_log_det_from_l(bad_l.as_ref()).error().code(), GprErrorCode::NonPositiveDefiniteMatrix);
        EXPECT_EQ(
            rfp_solve_lower_in_place(bad_l.as_ref(), std::span<double>(rhs)).error().code(),
            GprErrorCode::NonPositiveDefiniteMatrix
        );
        EXPECT_EQ(
            rfp_compute_w(bad_l.as_ref(), std::span<const double>(rhs), RfpMut<double>(w_out.data(), n)).error().code(),
            GprErrorCode::NonPositiveDefiniteMatrix
        );

        // Aliasing backup rejected in rfp_cholesky_with_jitter
        const auto pol = JitterPolicy::adaptive(1e-6, 10.0, 3U, 1.0);
        ASSERT_TRUE(pol.has_value());
        auto a_alias = make_rbf_gram_rfp<double>(n, 0.1);
        EXPECT_EQ(
            rfp_cholesky_with_jitter(RfpMut<double>(a_alias.data(), n), RfpMut<double>(a_alias.data(), n), *pol)
                .error()
                .code(),
            GprErrorCode::InvalidConfig
        );

        // Scratch aliasing rejected in out-of-place rfp_compute_w
        auto l_ok = make_rbf_gram_rfp<double>(n, 0.1);
        ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(l_ok.data(), n)).has_value());
        std::vector<double> w_alias(rfp_size(n), 0.0);
        EXPECT_EQ(
            rfp_compute_w(
                RfpView<double>(l_ok.data(), n), std::span<const double>(rhs), RfpMut<double>(l_ok.data(), n),
                RfpMut<double>(w_alias.data(), n)
            )
                .error()
                .code(),
            GprErrorCode::InvalidConfig
        );
        EXPECT_EQ(
            rfp_compute_w(
                RfpView<double>(l_ok.data(), n), std::span<const double>(rhs), RfpMut<double>(w_alias.data(), n),
                RfpMut<double>(w_alias.data(), n)
            )
                .error()
                .code(),
            GprErrorCode::InvalidConfig
        );
    }

    /// @brief Verifies scratch-accelerated RFP `W` against dense reference for Retain, Reuse, float/double, and
    /// odd/even orders.
    TEST(RfpLinalgTest, ComputeWWithScratchMatchesDenseAndSupportsReuse)
    {
        auto verify_precision = []<typename Scalar>(double tol)
        {
            for (const std::size_t n : std::array<std::size_t, 8U>{1U, 2U, 3U, 17U, 64U, 256U, 384U, 512U})
            {
                const auto a_rfp = make_rbf_gram_rfp<Scalar>(n, static_cast<Scalar>(0.05));
                const auto rhs = make_test_vec<Scalar>(n);
                std::vector<Scalar> l_rfp = a_rfp;
                ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<Scalar>(l_rfp.data(), n)).has_value());
                std::vector<Scalar> alpha = rhs;
                ASSERT_TRUE(rfp_solve_llt_in_place(
                    RfpView<Scalar>(l_rfp.data(), n), std::span<Scalar>(alpha), FactorValidation::AlreadyValidated
                )
                        .has_value());

                // Dense reference W = alpha * alpha^T - A^-1 via dense linalg
                std::vector<Scalar> l_dense(n * n, Scalar{0});
                ASSERT_TRUE(
                    rfp_to_dense_lower(RfpView<Scalar>(l_rfp.data(), n), MatrixMut<Scalar>(l_dense.data(), n, n))
                        .has_value()
                );
                std::vector<Scalar> z_dense(n * n, Scalar{0});
                std::vector<Scalar> w_dense(n * n, Scalar{0});
                ASSERT_TRUE(
                    cxxgpr::detail::blas_compute_w_lower(
                        n, l_dense.data(), n, alpha.data(), z_dense.data(), n, w_dense.data(), n
                    )
                );

                // Out-of-place Retain path (l_rfp must remain bitwise identical)
                const std::vector<Scalar> l_saved = l_rfp;
                std::vector<Scalar> z_scratch(rfp_size(n), Scalar{0});
                std::vector<Scalar> w_retain(rfp_size(n), Scalar{0});
                {
                    const NoAllocationScope audit(AuditMode::CppAndEigen);
                    ASSERT_TRUE(rfp_compute_w(
                        RfpView<Scalar>(l_rfp.data(), n), std::span<const Scalar>(alpha),
                        RfpMut<Scalar>(z_scratch.data(), n), RfpMut<Scalar>(w_retain.data(), n),
                        FactorValidation::AlreadyValidated
                    )
                            .has_value());
                    EXPECT_EQ(audit.delta_allocations(), 0U);
                }
                EXPECT_EQ(l_rfp, l_saved);

                std::vector<Scalar> w_unpacked(n * n, Scalar{0});
                ASSERT_TRUE(
                    rfp_to_dense_lower(RfpView<Scalar>(w_retain.data(), n), MatrixMut<Scalar>(w_unpacked.data(), n, n))
                        .has_value()
                );
                for (std::size_t c = 0U; c < n; ++c)
                {
                    for (std::size_t r = c; r < n; ++r)
                    {
                        EXPECT_NEAR(
                            static_cast<double>(w_unpacked[(c * n) + r]), static_cast<double>(w_dense[(c * n) + r]), tol
                        ) << "n="
                          << n << " r=" << r << " c=" << c;
                    }
                }

                // In-place Reuse path (w_out aliases l_rfp) must match Retain closely
                std::vector<Scalar> l_reuse = l_rfp;
                {
                    const NoAllocationScope audit(AuditMode::CppAndEigen);
                    ASSERT_TRUE(rfp_compute_w(
                        RfpView<Scalar>(l_reuse.data(), n), std::span<const Scalar>(alpha),
                        RfpMut<Scalar>(z_scratch.data(), n), RfpMut<Scalar>(l_reuse.data(), n),
                        FactorValidation::AlreadyValidated
                    )
                            .has_value());
                    EXPECT_EQ(audit.delta_allocations(), 0U);
                }
                for (std::size_t i = 0U; i < w_retain.size(); ++i)
                {
                    EXPECT_EQ(bit_pattern(l_reuse[i]), bit_pattern(w_retain[i]));
                }
            }
        };

        verify_precision.template operator()<double>(1e-10);
        verify_precision.template operator()<float>(2e-4);
    }

    /// @brief Verifies thread-count invariance across `1`, `4`, and max OpenMP threads for scratch-backed
    /// `rfp_compute_w`.
    TEST(RfpLinalgTest, ComputeWWithScratchParallelBitwiseThreadCountInvariance)
    {
        for (const std::size_t n : std::array<std::size_t, 2U>{512U, 513U})
        {
            const auto base_rfp = make_rbf_gram_rfp<double>(n, 0.05);
            std::vector<double> l_rfp = base_rfp;
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(l_rfp.data(), n)).has_value());
            std::vector<double> alpha = make_test_vec<double>(n);
            ASSERT_TRUE(rfp_solve_llt_in_place(
                RfpView<double>(l_rfp.data(), n), std::span<double>(alpha), FactorValidation::AlreadyValidated
            )
                    .has_value());

            auto run_w = [&](int threads) -> std::vector<double>
            {
#ifdef _OPENMP
                omp_set_num_threads(threads);
#else
                (void)threads;
#endif
                std::vector<double> z_scratch(rfp_size(n), 0.0);
                std::vector<double> w_out(rfp_size(n), 0.0);
                EXPECT_TRUE(rfp_compute_w(
                    RfpView<double>(l_rfp.data(), n), std::span<const double>(alpha),
                    RfpMut<double>(z_scratch.data(), n), RfpMut<double>(w_out.data(), n),
                    FactorValidation::AlreadyValidated
                )
                        .has_value());
                return w_out;
            };

#ifdef _OPENMP
            const int saved = omp_get_max_threads();
            const int max_t = std::max(saved, 4);
#else
            const int max_t = 4;
#endif
            const auto w1 = run_w(1);
            const auto w4 = run_w(4);
            const auto wmax = run_w(max_t);
#ifdef _OPENMP
            omp_set_num_threads(saved);
#endif
            const bool ext_blas = has_external_blas_backend();
            for (std::size_t i = 0U; i < w1.size(); ++i)
            {
                if (!ext_blas)
                {
                    EXPECT_EQ(bit_pattern(w1[i]), bit_pattern(w4[i]));
                    EXPECT_EQ(bit_pattern(w1[i]), bit_pattern(wmax[i]));
                }
                else
                {
                    EXPECT_NEAR(w1[i], w4[i], 1e-10);
                    EXPECT_NEAR(w1[i], wmax[i], 1e-10);
                }
            }
        }
    }

    /// @brief Verifies promoted float-to-double RFP residuals match exact dense binary64 references and are
    /// thread-count invariant.
    TEST(RfpLinalgTest, PromotedResidualMatchesDenseReferenceAndIsThreadInvariant)
    {
        for (const std::size_t n : std::array<std::size_t, 6U>{1U, 2U, 3U, 17U, 257U, 512U})
        {
            const std::vector<float> a_rfp = make_rbf_gram_rfp<float>(n, 0.05F);
            const std::vector<double> alpha = make_test_vec<double>(n);
            const std::vector<double> y = make_test_vec<double>(n);
            std::vector<float> a_dense(n * n, 0.0F);
            ASSERT_TRUE(
                rfp_to_dense_lower(RfpView<float>(a_rfp.data(), n), MatrixMut<float>(a_dense.data(), n, n)).has_value()
            );

            std::vector<double> expected_res(n, 0.0);
            double expected_inf = 0.0;
            for (std::size_t i = 0U; i < n; ++i)
            {
                double row_abs = 0.0;
                double row_sum = 0.0;
                for (std::size_t j = 0U; j < n; ++j)
                {
                    const std::size_t lo = std::min(i, j);
                    const std::size_t hi = std::max(i, j);
                    const auto v = static_cast<double>(a_dense[(lo * n) + hi]);
                    row_abs += std::abs(v);
                    row_sum += v * alpha[j];
                }
                expected_inf = std::max(expected_inf, row_abs);
                expected_res[i] = y[i] - row_sum;
            }

            auto run_res = [&](int threads, double& out_inf) -> std::vector<double>
            {
#ifdef _OPENMP
                omp_set_num_threads(threads);
#else
                (void)threads;
#endif
                std::vector<double> res(n, 0.0);
                std::vector<double> abs_buf(n, 0.0);
                std::vector<double> sum_buf(n, 0.0);
                const NoAllocationScope audit(AuditMode::CppAndEigen);
                auto inf_res =
                    rfp_promoted_residual_into(RfpView<float>(a_rfp.data(), n), alpha, y, res, abs_buf, sum_buf);
                EXPECT_TRUE(inf_res.has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
                out_inf = *inf_res;
                return res;
            };

#ifdef _OPENMP
            const int saved = omp_get_max_threads();
            const int max_t = std::max(saved, 4);
#else
            const int max_t = 4;
#endif
            double inf1 = 0.0;
            double inf4 = 0.0;
            double infmax = 0.0;
            const auto r1 = run_res(1, inf1);
            const auto r4 = run_res(4, inf4);
            const auto rmax = run_res(max_t, infmax);
#ifdef _OPENMP
            omp_set_num_threads(saved);
#endif

            EXPECT_NEAR(inf1, expected_inf, 1e-12 * std::max(1.0, expected_inf));
            EXPECT_EQ(bit_pattern(inf1), bit_pattern(inf4));
            EXPECT_EQ(bit_pattern(inf1), bit_pattern(infmax));
            for (std::size_t i = 0U; i < n; ++i)
            {
                EXPECT_NEAR(r1[i], expected_res[i], 1e-12 * std::max(1.0, expected_inf)) << "n=" << n << " i=" << i;
                EXPECT_EQ(bit_pattern(r1[i]), bit_pattern(r4[i]));
                EXPECT_EQ(bit_pattern(r1[i]), bit_pattern(rmax[i]));
            }
        }
    }

}  // namespace
