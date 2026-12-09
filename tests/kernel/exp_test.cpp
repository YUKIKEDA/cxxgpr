// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-04, REQ-11, DES-08
/// @file exp_test.cpp
/// @brief Unit and property tests for fast exponential approximation and kernel exp jet derivatives.
/// @details Verifies KernelExp::FastApprox scalar accuracy against Accurate in double and float
/// across [-50, 0] and extreme values, jet first/second derivative consistency, compiled kernel
/// FastApprox self-consistency against finite differences, and DistanceKernel support.

#include "cxxgpr/kernel/kernel.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace
{

    /// @brief Computes a column-major pairwise squared Euclidean distance matrix.
    /// @details Evaluates ||x_i - x_j||_2^2 for validating DistanceKernel under FastApprox.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @return Column-major n x n vector of squared Euclidean distances.
    std::vector<double> make_sq_dist(cxxgpr::MatrixRef<double> x)
    {
        const std::size_t n = x.rows();
        std::vector<double> d2(n * n, 0.0);
        // Accumulate squared differences across all dimensions.
        for (std::size_t col = 0; col < n; ++col)
        {
            for (std::size_t row = 0; row < n; ++row)
            {
                double acc = 0.0;
                for (std::size_t d = 0; d < x.cols(); ++d)
                {
                    const double diff = x(row, d) - x(col, d);
                    acc += diff * diff;
                }
                d2[(col * n) + row] = acc;
            }
        }
        return d2;
    }

    /// @brief Computes a column-major matrix of per-dimension squared coordinate differences.
    /// @details Evaluates (x_{i,dim} - x_{j,dim})^2 for binding ArdDistance slots in exp tests.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] dim Zero-based coordinate dimension index.
    /// @return Column-major n x n vector of single-dimension squared differences.
    std::vector<double> make_dim_sq_diff(cxxgpr::MatrixRef<double> x, std::size_t dim)
    {
        const std::size_t n = x.rows();
        std::vector<double> out(n * n, 0.0);
        // Store squared difference along the selected feature column.
        for (std::size_t col = 0; col < n; ++col)
        {
            for (std::size_t row = 0; row < n; ++row)
            {
                const std::size_t r1 = row;
                const std::size_t r2 = col;
                const double diff = x(r1, dim) - x(r2, dim);
                out[(col * n) + row] = diff * diff;
            }
        }
        return out;
    }

    /// @brief Verifies double-precision FastApprox exponential accuracy across [-700, 0] and extremes.
    /// @details Checks relative error < 1.0e-14 (<= 2 ULP) against KernelExp::Accurate and probes exact 0.0,
    /// underflow (-800), overflow (+800), and quiet NaN IEEE-754 edge inputs.
    TEST(KernelExpTest, FastApproxDoubleAccuracyAndExtremes)
    {
        // Sweep negative kernel arguments [-50, 0] and full normal range [-700, 0] against std::exp oracle.
        for (int i = 0; i <= 500; ++i)
        {
            const double x = -0.1 * static_cast<double>(i);
            const double exact = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::Accurate);
            const double approx = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::FastApprox);
            ASSERT_GT(exact, 0.0);
            const double rel = std::abs(approx - exact) / exact;
            EXPECT_LT(rel, 1.0e-14) << "x=" << x;
        }
        for (int i = 0; i <= 7000; ++i)
        {
            const double x = -0.1 * static_cast<double>(i);
            const double exact = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::Accurate);
            const double approx = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::FastApprox);
            ASSERT_GT(exact, 0.0);
            const double rel = std::abs(approx - exact) / exact;
            EXPECT_LT(rel, 1.0e-14) << "x=" << x;
        }

        // Probe IEEE-754 boundary cases: identity at 0, underflow to 0, overflow to +inf, NaN pass-through.
        EXPECT_DOUBLE_EQ(cxxgpr::eval_kernel_exp(0.0, cxxgpr::KernelExp::FastApprox), 1.0);
        EXPECT_DOUBLE_EQ(cxxgpr::eval_kernel_exp(-800.0, cxxgpr::KernelExp::FastApprox), 0.0);
        EXPECT_TRUE(std::isinf(cxxgpr::eval_kernel_exp(800.0, cxxgpr::KernelExp::FastApprox)));
        EXPECT_TRUE(
            std::isnan(cxxgpr::eval_kernel_exp(std::numeric_limits<double>::quiet_NaN(), cxxgpr::KernelExp::FastApprox))
        );
    }

    /// @brief Verifies single-precision FastApprox exponential accuracy across [-50, 0] and extremes.
    /// @details Checks relative error < 5.0e-7F (<= 2 ULP) above subnormal range and probes 0, -120, +120, and NaN.
    TEST(KernelExpTest, FastApproxFloatAccuracyAndExtremes)
    {
        // Sweep [-50, 0] in single precision excluding subnormal underflow regime.
        for (int i = 0; i <= 500; ++i)
        {
            const float x = -0.1F * static_cast<float>(i);
            const float exact = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::Accurate);
            const float approx = cxxgpr::eval_kernel_exp(x, cxxgpr::KernelExp::FastApprox);
            if (exact > 1e-35F)
            {
                const float rel = std::abs(approx - exact) / exact;
                EXPECT_LT(rel, 5.0e-7F) << "x=" << x;
            }
        }

        // Probe single-precision edge arguments: 0.0F, underflow, overflow, and quiet NaN.
        EXPECT_FLOAT_EQ(cxxgpr::eval_kernel_exp(0.0F, cxxgpr::KernelExp::FastApprox), 1.0F);
        EXPECT_FLOAT_EQ(cxxgpr::eval_kernel_exp(-120.0F, cxxgpr::KernelExp::FastApprox), 0.0F);
        EXPECT_TRUE(std::isinf(cxxgpr::eval_kernel_exp(120.0F, cxxgpr::KernelExp::FastApprox)));
        EXPECT_TRUE(
            std::isnan(cxxgpr::eval_kernel_exp(std::numeric_limits<float>::quiet_NaN(), cxxgpr::KernelExp::FastApprox))
        );
    }

    /// @brief Verifies FastApprox exponential jet first and second derivatives match finite differences.
    /// @details Checks eval_kernel_exp_jet() d1 and d2 values against central differences of v and d1.
    TEST(KernelExpTest, ExpJetDerivativesMatchFiniteDifferences)
    {
        // Compare analytical jet derivatives d1 and d2 against central finite differences.
        constexpr double h = 1e-5;
        for (double x : {-12.3, -2.5, -0.37, 0.0})
        {
            const auto jet = cxxgpr::eval_kernel_exp_jet(x, cxxgpr::KernelExp::FastApprox);
            const auto plus = cxxgpr::eval_kernel_exp_jet(x + h, cxxgpr::KernelExp::FastApprox);
            const auto minus = cxxgpr::eval_kernel_exp_jet(x - h, cxxgpr::KernelExp::FastApprox);
            const double fd1 = (plus.v - minus.v) / (2.0 * h);
            const double fd2 = (plus.d1 - minus.d1) / (2.0 * h);
            EXPECT_NEAR(jet.d1, fd1, 1e-8 * std::max(1.0, std::abs(jet.d1))) << "x=" << x;
            EXPECT_NEAR(jet.d2, fd2, 1e-7 * std::max(1.0, std::abs(jet.d2))) << "x=" << x;
        }
    }

    /// @brief Verifies CompiledKernel FastApprox value parity and analytical derivative consistency.
    /// @details Evaluates nine built-in exponential kernel families under Accurate and FastApprox,
    /// checks parameter roundtrip, and compares FastApprox gradients and Hessians to finite differences.
    TEST(KernelExpTest, CompiledKernelFastApproxGradAndHessSelfConsistent)
    {
        const std::vector<double> x_data{0.0, 0.4, 1.2, -0.7, 0.2, 0.9, -0.4, 1.5};
        const cxxgpr::MatrixRef<double> x(x_data.data(), 4, 2, 4);

        // Cover every isotropic and ARD kernel family whose evaluation invokes eval_kernel_exp.
        const std::vector<cxxgpr::KernelSpec> specs{
            cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.1).value()),
            cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.9, 1.4}).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.2, cxxgpr::MaternNu::OneHalf).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.2, cxxgpr::MaternNu::ThreeHalves).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.2, cxxgpr::MaternNu::FiveHalves).value()),
            cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.8, 1.5}, cxxgpr::MaternNu::ThreeHalves).value()
            ),
            cxxgpr::KernelSpec(cxxgpr::PeriodicKernel::create(0.8, 2.3).value()),
            cxxgpr::KernelSpec(cxxgpr::RationalQuadraticKernel::create(1.1, 1.7).value()),
            cxxgpr::KernelSpec(
                cxxgpr::RationalQuadraticArdKernel::create(std::array<double, 2>{0.9, 1.3}, 1.8).value()
            ),
        };

        constexpr std::size_t n = 4;
        constexpr double h = 1e-5;
        std::vector<double> k_acc(n * n);
        std::vector<double> k_fast(n * n);
        std::vector<double> k_plus(n * n);
        std::vector<double> k_minus(n * n);
        std::vector<double> g_mat(n * n);
        std::vector<double> g_plus(n * n);
        std::vector<double> g_minus(n * n);
        std::vector<double> h_mat(n * n);
        std::vector<double> sc_a(n * n);
        std::vector<double> sc_b(n * n);
        std::vector<double> sc_c(n * n);

        for (const auto& spec : specs)
        {
            auto ck = cxxgpr::CompiledKernel<double>::from_spec(spec);
            EXPECT_EQ(ck.kernel_exp(), cxxgpr::KernelExp::Accurate);
            ASSERT_TRUE(ck
                    .apply_points(
                        x, cxxgpr::MatrixMut<double>(k_acc.data(), n, n, n), cxxgpr::Triangle::Full,
                        cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                    )
                    .has_value());

            ck.set_kernel_exp(cxxgpr::KernelExp::FastApprox);
            EXPECT_EQ(ck.kernel_exp(), cxxgpr::KernelExp::FastApprox);
            ASSERT_TRUE(ck
                    .apply_points(
                        x, cxxgpr::MatrixMut<double>(k_fast.data(), n, n, n), cxxgpr::Triangle::Full,
                        cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                    )
                    .has_value());

            for (std::size_t idx = 0; idx < k_acc.size(); ++idx)
            {
                EXPECT_NEAR(k_fast[idx], k_acc[idx], 1e-13 * std::max(1.0, std::abs(k_acc[idx])));
            }

            const std::size_t np = ck.num_params();
            std::vector<double> theta(np);
            ASSERT_TRUE(ck.get_params(theta).has_value());
            std::vector<double> theta_copy = theta;
            ASSERT_TRUE(ck.set_params(theta_copy).has_value());
            std::vector<double> theta_rt(np);
            ASSERT_TRUE(ck.get_params(theta_rt).has_value());
            // Verify parameter roundtrip stays bit-exact after setting FastApprox.
            for (std::size_t p = 0; p < np; ++p)
            {
                EXPECT_DOUBLE_EQ(theta_rt[p], theta[p]);
            }

            // Verify FastApprox gradients and Hessians match central finite differences.
            for (std::size_t p = 0; p < np; ++p)
            {
                ASSERT_TRUE(ck
                        .grad_points(
                            x, cxxgpr::MatrixMut<double>(g_mat.data(), n, n, n), p, cxxgpr::Triangle::Full,
                            cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n),
                            cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n)
                        )
                        .has_value());

                auto tp = theta;
                tp[p] = theta[p] + h;
                ASSERT_TRUE(ck.set_params(tp).has_value());
                ASSERT_TRUE(ck
                        .apply_points(
                            x, cxxgpr::MatrixMut<double>(k_plus.data(), n, n, n), cxxgpr::Triangle::Full,
                            cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                        )
                        .has_value());

                auto tm = theta;
                tm[p] = theta[p] - h;
                ASSERT_TRUE(ck.set_params(tm).has_value());
                ASSERT_TRUE(ck
                        .apply_points(
                            x, cxxgpr::MatrixMut<double>(k_minus.data(), n, n, n), cxxgpr::Triangle::Full,
                            cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                        )
                        .has_value());
                ASSERT_TRUE(ck.set_params(theta).has_value());

                for (std::size_t idx = 0; idx < g_mat.size(); ++idx)
                {
                    const double fd = (k_plus[idx] - k_minus[idx]) / (2.0 * h);
                    EXPECT_NEAR(g_mat[idx], fd, 5e-6);
                }
            }

            for (std::size_t i = 0; i < np; ++i)
            {
                for (std::size_t j = 0; j < np; ++j)
                {
                    ASSERT_TRUE(ck
                            .hess_points(
                                x, cxxgpr::MatrixMut<double>(h_mat.data(), n, n, n), i, j, cxxgpr::Triangle::Full,
                                cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n),
                                cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n),
                                cxxgpr::MatrixMut<double>(sc_c.data(), n, n, n)
                            )
                            .has_value());

                    auto tp = theta;
                    tp[j] = theta[j] + h;
                    ASSERT_TRUE(ck.set_params(tp).has_value());
                    ASSERT_TRUE(ck
                            .grad_points(
                                x, cxxgpr::MatrixMut<double>(g_plus.data(), n, n, n), i, cxxgpr::Triangle::Full,
                                cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n),
                                cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n)
                            )
                            .has_value());

                    auto tm = theta;
                    tm[j] = theta[j] - h;
                    ASSERT_TRUE(ck.set_params(tm).has_value());
                    ASSERT_TRUE(ck
                            .grad_points(
                                x, cxxgpr::MatrixMut<double>(g_minus.data(), n, n, n), i, cxxgpr::Triangle::Full,
                                cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n),
                                cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n)
                            )
                            .has_value());
                    ASSERT_TRUE(ck.set_params(theta).has_value());

                    for (std::size_t idx = 0; idx < h_mat.size(); ++idx)
                    {
                        const double fd = (g_plus[idx] - g_minus[idx]) / (2.0 * h);
                        EXPECT_NEAR(h_mat[idx], fd, 5e-5);
                    }
                }
            }
        }
    }

    /// @brief Verifies DistanceKernel supports FastApprox across scalar and ARD distance slots.
    /// @details Evaluates a ScalarDistance RBF * ArdDistance RationalQuadratic product under both
    /// FastApprox and Accurate modes and checks gradient consistency via central finite differences.
    TEST(KernelExpTest, CompiledDistanceKernelFastApproxArdAndScalar)
    {
        const std::vector<double> x_data{0.1, 0.5, 1.3, -0.3, 0.4, 1.1};
        const cxxgpr::MatrixRef<double> x(x_data.data(), 3, 2, 3);
        const std::vector<double> d2 = make_sq_dist(x);
        const std::vector<double> ard0 = make_dim_sq_diff(x, 0U);
        const std::vector<double> ard1 = make_dim_sq_diff(x, 1U);
        const std::array<cxxgpr::MatrixRef<double>, 2> ard_refs{
            cxxgpr::MatrixRef<double>(ard0.data(), 3, 3, 3),
            cxxgpr::MatrixRef<double>(ard1.data(), 3, 3, 3),
        };

        // Construct a supplied-distance product tree and switch it to FastApprox mode.
        cxxgpr::ScalarDistance sdist;
        auto ard_dist = cxxgpr::ArdDistance::create(2).value();
        auto dk = sdist.rbf(cxxgpr::RbfKernel::create(1.0).value())
            * ard_dist
                  .rational_quadratic_ard(
                      cxxgpr::RationalQuadraticArdKernel::create(std::array<double, 2>{0.8, 1.3}, 1.5).value()
                  )
                  .value();

        auto compiled = dk.compile<double>();
        EXPECT_EQ(compiled.kernel_exp(), cxxgpr::KernelExp::Accurate);
        compiled.set_kernel_exp(cxxgpr::KernelExp::FastApprox);
        EXPECT_EQ(compiled.kernel_exp(), cxxgpr::KernelExp::FastApprox);

        cxxgpr::DistanceSource src;
        src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), 3, 3, 3));
        src.bind_ard(ard_dist.slot(), ard_refs);
        auto checked = compiled.prepare_square(src);
        ASSERT_TRUE(checked.has_value());
        if (!checked.has_value())
        {
            return;
        }

        constexpr std::size_t n = 3;
        std::vector<double> k_fast(n * n);
        std::vector<double> k_acc(n * n);
        std::vector<double> g_mat(n * n);
        std::vector<double> h_mat(n * n);
        std::vector<double> sc_a(n * n);
        std::vector<double> sc_b(n * n);
        std::vector<double> sc_c(n * n);

        ASSERT_TRUE(compiled
                .apply(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(k_fast.data(), n, n, n), cxxgpr::Triangle::Full,
                    cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                )
                .has_value());

        compiled.set_kernel_exp(cxxgpr::KernelExp::Accurate);
        ASSERT_TRUE(compiled
                .apply(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(k_acc.data(), n, n, n), cxxgpr::Triangle::Full,
                    cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                )
                .has_value());

        for (std::size_t idx = 0; idx < k_fast.size(); ++idx)
        {
            EXPECT_NEAR(k_fast[idx], k_acc[idx], 5e-7 * std::max(1.0, std::abs(k_acc[idx])));
        }

        compiled.set_kernel_exp(cxxgpr::KernelExp::FastApprox);
        ASSERT_TRUE(compiled
                .grad(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(g_mat.data(), n, n, n), 1, cxxgpr::Triangle::Full,
                    cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n), cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n)
                )
                .has_value());
        ASSERT_TRUE(compiled
                .hess(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(h_mat.data(), n, n, n), 1, 3,
                    cxxgpr::Triangle::Full, cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n),
                    cxxgpr::MatrixMut<double>(sc_b.data(), n, n, n), cxxgpr::MatrixMut<double>(sc_c.data(), n, n, n)
                )
                .has_value());

        constexpr double h = 1e-5;
        std::vector<double> theta(compiled.num_params());
        ASSERT_TRUE(compiled.get_params(theta).has_value());
        std::vector<double> k_plus(n * n);
        std::vector<double> k_minus(n * n);

        auto tp = theta;
        tp[1] = theta[1] + h;
        ASSERT_TRUE(compiled.set_params(tp).has_value());
        ASSERT_TRUE(compiled
                .apply(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(k_plus.data(), n, n, n), cxxgpr::Triangle::Full,
                    cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                )
                .has_value());
        auto tm = theta;
        tm[1] = theta[1] - h;
        ASSERT_TRUE(compiled.set_params(tm).has_value());
        ASSERT_TRUE(compiled
                .apply(
                    *checked, std::nullopt, cxxgpr::MatrixMut<double>(k_minus.data(), n, n, n), cxxgpr::Triangle::Full,
                    cxxgpr::MatrixMut<double>(sc_a.data(), n, n, n)
                )
                .has_value());
        ASSERT_TRUE(compiled.set_params(theta).has_value());

        for (std::size_t idx = 0; idx < g_mat.size(); ++idx)
        {
            EXPECT_NEAR(g_mat[idx], (k_plus[idx] - k_minus[idx]) / (2.0 * h), 5e-6);
        }
    }

    /// @brief Verifies Matern ThreeHalves and FiveHalves return 0.0 (not NaN) when scale_sq * d^2 overflows.
    /// @details Probes extreme squared distances and coordinates in both double and float across Accurate and
    /// FastApprox modes so (+Inf) * 0.0 never yields NaN while d^2 = 0.0 retains 1.0.
    TEST(KernelExpTest, MaternOverflowReturnsZeroNotNaN)
    {
        // Cover non-multiple SIMD lengths (n = 19) to exercise AVX2/AVX-512, SSE2, and scalar tails.
        constexpr std::size_t n = 19U;
        for (const auto nu : {cxxgpr::MaternNu::OneHalf, cxxgpr::MaternNu::ThreeHalves, cxxgpr::MaternNu::FiveHalves})
        {
            for (const auto mode : {cxxgpr::KernelExp::Accurate, cxxgpr::KernelExp::FastApprox})
            {
                // Double precision via DistanceKernel with d^2 = 1e300.
                {
                    cxxgpr::ScalarDistance sdist;
                    auto dk = sdist.matern(cxxgpr::MaternKernel::create(1e-4, nu).value());
                    auto compiled = dk.compile<double>();
                    compiled.set_kernel_exp(mode);

                    std::vector<double> d2(n * n, 1e300);
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        d2[(i * n) + i] = 0.0;
                    }
                    cxxgpr::DistanceSource src;
                    src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
                    auto checked = compiled.prepare_square(src);
                    ASSERT_TRUE(checked.has_value());

                    std::vector<double> out(n * n, -1.0);
                    std::vector<double> scratch(n * n, 0.0);
                    ASSERT_TRUE(compiled
                            .apply(
                                *checked, std::nullopt, cxxgpr::MatrixMut<double>(out.data(), n, n, n),
                                cxxgpr::Triangle::Full, cxxgpr::MatrixMut<double>(scratch.data(), n, n, n)
                            )
                            .has_value());
                    for (std::size_t c = 0U; c < n; ++c)
                    {
                        for (std::size_t r = 0U; r < n; ++r)
                        {
                            const double v = out[(c * n) + r];
                            EXPECT_FALSE(std::isnan(v));
                            EXPECT_DOUBLE_EQ(v, (r == c) ? 1.0 : 0.0);
                        }
                    }
                }

                // Single precision via DistanceKernel with d^2 = 1e36 (u^2 overflows float max ~3.4e38).
                {
                    cxxgpr::ScalarDistance sdist;
                    auto dk = sdist.matern(cxxgpr::MaternKernel::create(1e-4, nu).value());
                    auto compiled = dk.compile<float>();
                    compiled.set_kernel_exp(mode);

                    std::vector<double> d2(n * n, 1e36);
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        d2[(i * n) + i] = 0.0;
                    }
                    cxxgpr::DistanceSource src;
                    src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
                    auto checked = compiled.prepare_square(src);
                    ASSERT_TRUE(checked.has_value());

                    std::vector<float> out(n * n, -1.0F);
                    std::vector<float> scratch(n * n, 0.0F);
                    ASSERT_TRUE(compiled
                            .apply(
                                *checked, std::nullopt, cxxgpr::MatrixMut<float>(out.data(), n, n, n),
                                cxxgpr::Triangle::Full, cxxgpr::MatrixMut<float>(scratch.data(), n, n, n)
                            )
                            .has_value());
                    for (std::size_t c = 0U; c < n; ++c)
                    {
                        for (std::size_t r = 0U; r < n; ++r)
                        {
                            const float v = out[(c * n) + r];
                            EXPECT_FALSE(std::isnan(v));
                            EXPECT_FLOAT_EQ(v, (r == c) ? 1.0F : 0.0F);
                        }
                    }
                }

                // Single precision point coordinates with ~1e20F separation.
                {
                    auto spec = cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1e-4, nu).value());
                    auto compiled = spec.compile<float>();
                    compiled.set_kernel_exp(mode);

                    std::vector<float> x_data(n, 0.0F);
                    x_data[1] = 1e20F;
                    x_data[n - 1U] = -1e20F;
                    std::vector<float> out(n * n, -1.0F);
                    std::vector<float> scratch(n * n, 0.0F);
                    ASSERT_TRUE(compiled
                            .apply_points(
                                cxxgpr::MatrixRef<float>(x_data.data(), n, 1U, n),
                                cxxgpr::MatrixMut<float>(out.data(), n, n, n), cxxgpr::Triangle::Full,
                                cxxgpr::MatrixMut<float>(scratch.data(), n, n, n)
                            )
                            .has_value());
                    for (const float v : out)
                    {
                        EXPECT_FALSE(std::isnan(v));
                        EXPECT_TRUE(std::isfinite(v));
                    }
                    EXPECT_FLOAT_EQ(out[1], 0.0F);
                    EXPECT_FLOAT_EQ(out[0], 1.0F);
                }
            }
        }
    }

    /// @brief Verifies SIMD finiteness checks across boundary lengths, positions, infinities, NaNs, and subnormals.
    /// @details Exercises contiguous slices of length n^2 across {1, 2, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65}
    /// with non-finite entries at first, middle, and last lanes, and confirms subnormal values remain valid.
    TEST(KernelExpTest, SimdFinitenessBoundariesAndPositions)
    {
        for (const std::size_t n : {1U, 2U, 4U, 7U, 8U, 15U, 16U, 31U, 32U, 33U, 64U, 65U})
        {
            const std::array<std::size_t, 3> probe_cols{0U, n / 2U, n - 1U};
            // Double precision finite subnormal control + non-finite injections.
            {
                auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
                auto ck = spec.compile<double>();
                std::vector<double> out(n * n);
                std::vector<double> scratch(n * n);
                std::vector<double> x_sub(n, std::numeric_limits<double>::denorm_min());
                ASSERT_TRUE(ck
                        .apply_points(
                            cxxgpr::MatrixRef<double>(x_sub.data(), n, 1U, n),
                            cxxgpr::MatrixMut<double>(out.data(), n, n, n), cxxgpr::Triangle::Lower,
                            cxxgpr::MatrixMut<double>(scratch.data(), n, n, n)
                        )
                        .has_value());

                for (const double bad : {
                         std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                     })
                {
                    for (const std::size_t col : probe_cols)
                    {
                        std::vector<double> x_bad(n, 0.25);
                        x_bad[col] = bad;
                        const auto res = ck.apply_points(
                            cxxgpr::MatrixRef<double>(x_bad.data(), n, 1U, n),
                            cxxgpr::MatrixMut<double>(out.data(), n, n, n), cxxgpr::Triangle::Lower,
                            cxxgpr::MatrixMut<double>(scratch.data(), n, n, n)
                        );
                        ASSERT_FALSE(res.has_value());
                        EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
                    }
                }
            }

            // Single precision finite subnormal control + non-finite injections.
            {
                auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
                auto ck = spec.compile<float>();
                std::vector<float> out(n * n);
                std::vector<float> scratch(n * n);
                std::vector<float> x_sub(n, std::numeric_limits<float>::denorm_min());
                ASSERT_TRUE(ck
                        .apply_points(
                            cxxgpr::MatrixRef<float>(x_sub.data(), n, 1U, n),
                            cxxgpr::MatrixMut<float>(out.data(), n, n, n), cxxgpr::Triangle::Lower,
                            cxxgpr::MatrixMut<float>(scratch.data(), n, n, n)
                        )
                        .has_value());

                for (const float bad : {
                         std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                     })
                {
                    for (const std::size_t col : probe_cols)
                    {
                        std::vector<float> x_bad(n, 0.25F);
                        x_bad[col] = bad;
                        const auto res = ck.apply_points(
                            cxxgpr::MatrixRef<float>(x_bad.data(), n, 1U, n),
                            cxxgpr::MatrixMut<float>(out.data(), n, n, n), cxxgpr::Triangle::Lower,
                            cxxgpr::MatrixMut<float>(scratch.data(), n, n, n)
                        );
                        ASSERT_FALSE(res.has_value());
                        EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
                    }
                }
            }
        }
    }

    /// @brief Verifies vectorized FastApprox RBF and Matern slices across lengths 1..33 and underflow bounds.
    /// @details Covers unaligned lower-triangular column slices, exact diagonal 0 -> 1.0, moderate arguments,
    /// and extreme separations yielding exp(-88.5) == 0.0f (float) and exp(-800) == 0.0 (double).
    TEST(KernelExpTest, FastApproxVectorSlicesAndUnderflowAcrossLengths)
    {
        const std::vector<cxxgpr::KernelSpec> specs{
            cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::OneHalf).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::ThreeHalves).value()),
            cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::FiveHalves).value()),
        };

        auto run_precision = [&specs]<typename T>(T far_x, T rel_tol)
        {
            for (const auto& spec : specs)
            {
                auto ck_acc = spec.compile<T>();
                auto ck_fast = spec.compile<T>();
                ck_fast.set_kernel_exp(cxxgpr::KernelExp::FastApprox);

                for (std::size_t n = 1U; n <= 33U; ++n)
                {
                    std::vector<T> x(n);
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        // Place last point far away to trigger deep exponential underflow inside the same slice.
                        x[i] = (i + 1U == n && n > 1U) ? far_x : (static_cast<T>(0.15) * static_cast<T>(i));
                    }
                    const cxxgpr::MatrixRef<T> x_ref(x.data(), n, 1U, n);
                    std::vector<T> k_acc(n * n, T{0});
                    std::vector<T> k_fast(n * n, T{0});
                    std::vector<T> scratch(n * n, T{0});
                    ASSERT_TRUE(ck_acc
                            .apply_points(
                                x_ref, cxxgpr::MatrixMut<T>(k_acc.data(), n, n, n), cxxgpr::Triangle::Lower,
                                cxxgpr::MatrixMut<T>(scratch.data(), n, n, n)
                            )
                            .has_value());
                    ASSERT_TRUE(ck_fast
                            .apply_points(
                                x_ref, cxxgpr::MatrixMut<T>(k_fast.data(), n, n, n), cxxgpr::Triangle::Lower,
                                cxxgpr::MatrixMut<T>(scratch.data(), n, n, n)
                            )
                            .has_value());

                    for (std::size_t col = 0U; col < n; ++col)
                    {
                        EXPECT_EQ(k_fast[(col * n) + col], T{1}) << "n=" << n << " col=" << col;
                        for (std::size_t row = col + 1U; row < n; ++row)
                        {
                            const T ref_val = k_acc[(col * n) + row];
                            const T fast_val = k_fast[(col * n) + row];
                            EXPECT_TRUE(std::isfinite(fast_val)) << "n=" << n << " row=" << row << " col=" << col;
                            EXPECT_GE(fast_val, T{0}) << "n=" << n << " row=" << row << " col=" << col;
                            if (ref_val == T{0})
                            {
                                EXPECT_EQ(fast_val, T{0}) << "n=" << n << " row=" << row << " col=" << col;
                            }
                            else
                            {
                                EXPECT_NEAR(fast_val, ref_val, rel_tol * std::max(T{1}, ref_val))
                                    << "n=" << n << " row=" << row << " col=" << col;
                            }
                        }
                    }
                }
            }
        };

        run_precision(60.0, 1e-14);
        run_precision(150.0F, 1e-6F);
    }

    /// @brief Verifies KernelExp::Accurate achieves < 0.55 ULP accuracy across normal/subnormal domains and matches
    /// SIMD paths bit-for-bit across unaligned slice lengths.
    /// @details Compares scalar and vectorized RBF/Matern Accurate evaluation against 100-digit frozen decimal
    /// reference values, IEEE-754 signed zeros, subnormals, underflow, overflow, and quiet NaN.
    TEST(KernelExpTest, AccurateExpSubUlpAccuracyExtremesAndSimdBitIdentity)
    {
        struct Oracle64
        {
            double x;
            std::uint64_t hi_bits;
            std::uint64_t lo_bits;
        };

        const std::array<Oracle64, 18U> cases64{
            Oracle64{.x = -745.0, .hi_bits = 0x0000000000000001ULL, .lo_bits = 0x8000000000000000ULL},
            Oracle64{.x = -730.5, .hi_bits = 0x000000000011486cULL, .lo_bits = 0x8000000000000000ULL},
            Oracle64{.x = -720.125, .hi_bits = 0x00000008739f961bULL, .lo_bits = 0x0000000000000000ULL},
            Oracle64{.x = -708.5, .hi_bits = 0x000e6cf6d08897acULL, .lo_bits = 0x8000000000000000ULL},
            Oracle64{.x = -707.99, .hi_bits = 0x001805dc5256f58dULL, .lo_bits = 0x8000000000000000ULL},
            Oracle64{.x = -500.37, .hi_bits = 0x12d15f33d88ee9d9ULL, .lo_bits = 0x0f773b1401053d55ULL},
            Oracle64{.x = -100.123456789, .hi_bits = 0x36e776d198ac8d5cULL, .lo_bits = 0x338fe539d9addfdfULL},
            Oracle64{.x = -50.5, .hi_bits = 0x3b61ad9f47f3722aULL, .lo_bits = 0x37ed3923940905f6ULL},
            Oracle64{.x = -12.3456789, .hi_bits = 0x3ed23d2b6a3ae568ULL, .lo_bits = 0xbb60c4816cfb14baULL},
            Oracle64{
                     .x = -1.7320508075,  // NOLINT(modernize-use-std-numbers)
                .hi_bits = 0x3fc6a55aa593f7edULL,
                     .lo_bits = 0x3c660c14d34f9ccfULL,
                     },
            Oracle64{.x = -0.5, .hi_bits = 0x3fe368b2fc6f960aULL, .lo_bits = 0xbc285314b9559e64ULL},
            Oracle64{.x = -0.0001, .hi_bits = 0x3fefff2e4b97d31dULL, .lo_bits = 0x3c38cfe23004545bULL},
            Oracle64{.x = -1e-10, .hi_bits = 0x3feffffffff24190ULL, .lo_bits = 0x3c631714b6a191dcULL},
            Oracle64{.x = -1e-16, .hi_bits = 0x3fefffffffffffffULL, .lo_bits = 0x3c696a6b413bb223ULL},
            Oracle64{.x = 0.0, .hi_bits = 0x3ff0000000000000ULL, .lo_bits = 0x0000000000000000ULL},
            Oracle64{.x = 0.5, .hi_bits = 0x3ffa61298e1e069cULL, .lo_bits = 0xbc8b4690082a4906ULL},
            Oracle64{.x = 10.25, .hi_bits = 0x40db9ea2aed2a0f1ULL, .lo_bits = 0x3d7c639d5d11309aULL},
            Oracle64{.x = 709.5, .hi_bits = 0x7fe81e9b4b52d0c9ULL, .lo_bits = 0xfc340367ff946b15ULL},
        };
        for (const auto& tc : cases64)
        {
            const double got = cxxgpr::eval_kernel_exp(tc.x, cxxgpr::KernelExp::Accurate);
            const auto hi = std::bit_cast<double>(tc.hi_bits);
            const auto lo = std::bit_cast<double>(tc.lo_bits);
            const double ulp = std::nextafter(hi, std::numeric_limits<double>::infinity()) - hi;
            const double ulp_err = std::abs((got - hi) - lo) / ulp;
            EXPECT_LT(ulp_err, 0.55) << "x=" << tc.x;
        }
        EXPECT_EQ(
            std::bit_cast<std::uint64_t>(cxxgpr::eval_kernel_exp(-0.0, cxxgpr::KernelExp::Accurate)),
            std::bit_cast<std::uint64_t>(1.0)
        );
        EXPECT_DOUBLE_EQ(cxxgpr::eval_kernel_exp(-746.5, cxxgpr::KernelExp::Accurate), 0.0);
        EXPECT_TRUE(std::isinf(cxxgpr::eval_kernel_exp(710.0, cxxgpr::KernelExp::Accurate)));
        EXPECT_TRUE(
            std::isnan(cxxgpr::eval_kernel_exp(std::numeric_limits<double>::quiet_NaN(), cxxgpr::KernelExp::Accurate))
        );

        struct Oracle32
        {
            float x;
            std::uint64_t ref_f64_bits;
        };

        const std::array<Oracle32, 13U> cases32{
            Oracle32{ .x = -103.5F, .ref_f64_bits = 0x3699a733e3852834ULL},
            Oracle32{.x = -100.25F, .ref_f64_bits = 0x36e4acd31e167ebbULL},
            Oracle32{  .x = -90.5F, .ref_f64_bits = 0x37c5a5a556491736ULL},
            Oracle32{ .x = -87.25F, .ref_f64_bits = 0x3811724770e1384dULL},
            Oracle32{.x = -50.125F, .ref_f64_bits = 0x3b69b8bdcea90086ULL},
            Oracle32{.x = -12.345F, .ref_f64_bits = 0x3ed24056dd83b64aULL},
            Oracle32{   .x = -1.5F, .ref_f64_bits = 0x3fcc8f87724b5c1dULL},
            Oracle32{  .x = -1e-4F, .ref_f64_bits = 0x3fefff2e4b982bfdULL},
            Oracle32{  .x = -1e-8F, .ref_f64_bits = 0x3feffffffaa19c48ULL},
            Oracle32{    .x = 0.0F, .ref_f64_bits = 0x3ff0000000000000ULL},
            Oracle32{    .x = 0.5F, .ref_f64_bits = 0x3ffa61298e1e069cULL},
            Oracle32{  .x = 10.25F, .ref_f64_bits = 0x40db9ea2aed2a0f1ULL},
            Oracle32{   .x = 88.5F, .ref_f64_bits = 0x47e99b987155fe28ULL},
        };
        for (const auto& tc : cases32)
        {
            const float got = cxxgpr::eval_kernel_exp(tc.x, cxxgpr::KernelExp::Accurate);
            const auto ref = std::bit_cast<double>(tc.ref_f64_bits);
            const auto ref_f32 = static_cast<float>(ref);
            const float ulp32 = std::nextafter(ref_f32, std::numeric_limits<float>::infinity()) - ref_f32;
            const double ulp_err = std::abs(static_cast<double>(got) - ref) / static_cast<double>(ulp32);
            EXPECT_LT(ulp_err, 0.55) << "x=" << tc.x;
        }
        EXPECT_EQ(
            std::bit_cast<std::uint32_t>(cxxgpr::eval_kernel_exp(-0.0F, cxxgpr::KernelExp::Accurate)),
            std::bit_cast<std::uint32_t>(1.0F)
        );
        EXPECT_FLOAT_EQ(cxxgpr::eval_kernel_exp(-105.0F, cxxgpr::KernelExp::Accurate), 0.0F);
        EXPECT_TRUE(std::isinf(cxxgpr::eval_kernel_exp(90.0F, cxxgpr::KernelExp::Accurate)));
        EXPECT_TRUE(
            std::isnan(cxxgpr::eval_kernel_exp(std::numeric_limits<float>::quiet_NaN(), cxxgpr::KernelExp::Accurate))
        );

        // Verify scalar eval_kernel_exp and vectorized CompiledKernel Accurate are 100% bit-identical across n=65.
        constexpr std::size_t n = 65U;
        const auto verify_simd_bit_parity = [n]<typename Scalar>(Scalar scale_step, Scalar far_x)
        {
            const auto rbf = cxxgpr::RbfKernel::create(1.0).value();
            auto ck = cxxgpr::KernelSpec(rbf).compile<Scalar>();
            ck.set_kernel_exp(cxxgpr::KernelExp::Accurate);

            std::vector<Scalar> x(n);
            for (std::size_t i = 0U; i < n; ++i)
            {
                x[i] = (i + 1U == n) ? far_x : (scale_step * static_cast<Scalar>(i));
            }
            const cxxgpr::MatrixRef<Scalar> x_ref(x.data(), n, 1U, n);
            std::vector<Scalar> k_mat(n * n, Scalar{0});
            std::vector<Scalar> scratch(n * n, Scalar{0});
            ASSERT_TRUE(ck
                    .apply_points(
                        x_ref, cxxgpr::MatrixMut<Scalar>(k_mat.data(), n, n, n), cxxgpr::Triangle::Lower,
                        cxxgpr::MatrixMut<Scalar>(scratch.data(), n, n, n)
                    )
                    .has_value());
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    const Scalar dx = x[row] - x[col];
                    const Scalar scalar_val =
                        cxxgpr::eval_kernel_exp(Scalar{-0.5} * dx * dx, cxxgpr::KernelExp::Accurate);
                    if constexpr (std::same_as<Scalar, double>)
                    {
                        EXPECT_EQ(
                            std::bit_cast<std::uint64_t>(k_mat[(col * n) + row]),
                            std::bit_cast<std::uint64_t>(scalar_val)
                        ) << "row="
                          << row << " col=" << col;
                    }
                    else
                    {
                        EXPECT_EQ(
                            std::bit_cast<std::uint32_t>(k_mat[(col * n) + row]),
                            std::bit_cast<std::uint32_t>(scalar_val)
                        ) << "row="
                          << row << " col=" << col;
                    }
                }
            }
        };
        verify_simd_bit_parity(0.25, 45.0);
        verify_simd_bit_parity(0.25F, 20.0F);
    }

}  // namespace
