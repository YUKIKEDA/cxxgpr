// SPDX-License-Identifier: Apache-2.0
/// @file exp.hpp
/// @brief Kernel exponential evaluation selector, derivative jet, and full-accuracy range-reduced approximations.
/// @details Declares KernelExp, ExpJet<T>, and inline eval_kernel_exp() / eval_kernel_exp_jet() entry points
/// dispatching KernelExp::Accurate to <0.55 ULP range-reduced table+minimax evaluation and KernelExp::FastApprox
/// to 1-2 ULP range-reduced Estrin minimax evaluation using Cody-Waite subtraction and IEEE-754 magic bias.

#pragma once

#include "cxxgpr/precision/policy.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

/// @brief Root namespace of the cxxgpr Gaussian Process Regression library.
namespace cxxgpr
{

    /// @brief Selects accurate (<0.55 ULP) vs fast-approximate (1-2 ULP) exponential evaluation inside built-in
    /// kernels.
    /// @details Accurate uses self-contained SIMD range-reduced table/minimax evaluation within 0.55 ULP;
    /// FastApprox uses 1-2 ULP minimax polynomial evaluation without lookup tables while parameter transforms and
    /// Custom leaves continue using std::exp.
    enum class KernelExp : std::uint8_t
    {
        /// @brief Vectorized <0.55 ULP range-reduced exponential in the storage scalar (default).
        Accurate,
        /// @brief Vectorized 1-2 ULP Estrin minimax exponential approximation in the storage scalar.
        FastApprox,
    };

    /// @brief Zeroth, first, and second derivatives wrt scalar argument x for exp(x).
    /// @details Holds function value `v = f(x)`, first derivative `d1 = df/dx`, and second derivative
    /// `d2 = d^2f/dx^2` paired consistently for exact MLL gradients and Hessians under KernelExp::FastApprox.
    /// @tparam T Storage floating-point scalar type satisfying KernelScalarConcept.
    template <KernelScalarConcept T> struct ExpJet
    {
        /// @brief Function value f(x).
        T v = T{0};
        /// @brief First derivative f'(x) wrt x.
        T d1 = T{0};
        /// @brief Second derivative f''(x) wrt x.
        T d2 = T{0};
    };

    /// @brief Internal implementation helpers for inline full-accuracy fast exponential approximation.
    namespace detail
    {

        /// @brief Compile-time pinned degree-11 minimax polynomial coefficients on `[-ln(2)/2, ln(2)/2]` in binary64.
        inline constexpr std::array<double, 12U> k_fast_exp_poly_f64{
            1.0,
            1.0,
            5.00000000000000111e-01,
            1.66666666666666713e-01,
            4.16666666666241567e-02,
            8.33333333332614105e-03,
            1.38888889171985878e-03,
            1.98412698748021734e-04,
            2.48015213198796721e-05,
            2.75572554238798413e-06,
            2.76200769161133283e-07,
            2.51052070646442396e-08,
        };

        /// @brief Compile-time pinned degree-6 minimax polynomial coefficients on `[-ln(2)/2, ln(2)/2]` in binary32.
        inline constexpr std::array<float, 7U> k_fast_exp_poly_f32{
            1.0F,
            1.0F,
            5.000000000e-01F,
            1.666657627e-01F,
            4.166646674e-02F,
            8.363175206e-03F,
            1.393364393e-03F,
        };

        /// @brief High part of `ln(2)` in binary64 with 11 trailing zero mantissa bits so `n * hi` is exact for `|n| <
        /// 2048`.
        inline constexpr double k_fast_exp_ln2_hi_f64 = std::bit_cast<double>(0x3fe62e42fefa3800ULL);
        /// @brief Low correction part of `ln(2)` in binary64 paired with `k_fast_exp_ln2_hi_f64`.
        inline constexpr double k_fast_exp_ln2_lo_f64 = std::bit_cast<double>(0x3d2ef35793c76730ULL);
        /// @brief Single-precision `1 / ln(2)` multiplier for integer-power range reduction.
        inline constexpr float k_fast_exp_log2e_f32 = std::bit_cast<float>(0x3fb8aa3bU);
        /// @brief High part of `ln(2)` in binary32 with 8 trailing zero mantissa bits so `n * hi` is exact for `|n| <
        /// 256`.
        inline constexpr float k_fast_exp_ln2_hi_f32 = std::bit_cast<float>(0x3f317200U);
        /// @brief Low correction part of `ln(2)` in binary32 paired with `k_fast_exp_ln2_hi_f32`.
        inline constexpr float k_fast_exp_ln2_lo_f32 = std::bit_cast<float>(0x35bfbe8eU);

        /// @brief Evaluates full-accuracy (<= 2 ULP) fast approximate `exp(x)` in binary64.
        /// @details Uses Cody-Waite range reduction, IEEE-754 magic-bias scaling `2^n`, and a pinned degree-11
        /// minimax polynomial evaluated via Estrin's binary tree on `[-708.0, 709.0]`, handling extremes cleanly.
        /// @param[in] x Scalar exponent in binary64 precision.
        /// @return Approximate `exp(x)` preserving exact `1.0` at `0.0`, underflow to `0.0`, overflow to `+inf`, and
        /// `NaN`.
        [[nodiscard]] inline double fast_exp_f64(double x) noexcept
        {
            if (x >= -708.0 && x <= 709.0)
            {
                constexpr double k_magic = 6755399441055744.0;
                const double d = std::fma(x, std::numbers::log2e, k_magic);
                const double n = d - k_magic;
                const double g = std::fma(-n, k_fast_exp_ln2_lo_f64, std::fma(-n, k_fast_exp_ln2_hi_f64, x));

                const double g2 = g * g;
                const double g4 = g2 * g2;
                const double g8 = g4 * g4;

                const auto& c = k_fast_exp_poly_f64;
                const double p01 = 1.0 + g;
                const double p23 = std::fma(c[3], g, c[2]);
                const double p45 = std::fma(c[5], g, c[4]);
                const double p67 = std::fma(c[7], g, c[6]);
                const double p89 = std::fma(c[9], g, c[8]);
                const double p_ab = std::fma(c[11], g, c[10]);

                const double p03 = std::fma(p23, g2, p01);
                const double p47 = std::fma(p67, g2, p45);
                const double p8b = std::fma(p_ab, g2, p89);
                const double p07 = std::fma(p47, g4, p03);
                const double vp = std::fma(p8b, g8, p07);

                const std::uint64_t exp_bits = (std::bit_cast<std::uint64_t>(d) + 1023ULL) << 52U;
                return vp * std::bit_cast<double>(exp_bits);
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -746.0)
            {
                return 0.0;
            }
            if (x > 709.78271289338397)
            {
                return std::numeric_limits<double>::infinity();
            }
            return std::exp(x);
        }

        /// @brief Evaluates full-accuracy (<= 2 ULP) fast approximate `exp(x)` in binary32.
        /// @details Uses Cody-Waite range reduction, IEEE-754 magic-bias scaling `2^n`, and a pinned degree-6
        /// minimax polynomial evaluated via Estrin's binary tree on `[-87.0F, 88.0F]`, handling extremes cleanly.
        /// @param[in] x Scalar exponent in binary32 precision.
        /// @return Approximate `exp(x)` preserving exact `1.0F` at `0.0F`, underflow to `0.0F`, overflow to `+inf`, and
        /// `NaN`.
        [[nodiscard]] inline float fast_exp_f32(float x) noexcept
        {
            if (x >= -87.0F && x <= 88.0F)
            {
                constexpr float k_magic = 12582912.0F;
                const float d = std::fma(x, k_fast_exp_log2e_f32, k_magic);
                const float n = d - k_magic;
                const float g = std::fma(-n, k_fast_exp_ln2_lo_f32, std::fma(-n, k_fast_exp_ln2_hi_f32, x));

                const float g2 = g * g;
                const float g4 = g2 * g2;

                const auto& cf = k_fast_exp_poly_f32;
                const float p01 = 1.0F + g;
                const float p23 = std::fma(cf[3], g, cf[2]);
                const float p45 = std::fma(cf[5], g, cf[4]);

                const float p03 = std::fma(p23, g2, p01);
                const float p46 = std::fma(cf[6], g2, p45);
                const float vp = std::fma(p46, g4, p03);

                const std::uint32_t exp_bits = (std::bit_cast<std::uint32_t>(d) + 127U) << 23U;
                return vp * std::bit_cast<float>(exp_bits);
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -104.0F)
            {
                return 0.0F;
            }
            if (x > 88.722839F)
            {
                return std::numeric_limits<float>::infinity();
            }
            return std::exp(x);
        }

        /// @brief Scale factor `64 / ln(2)` in binary64 for 64-entry table range reduction.
        inline constexpr double k_acc_exp_64_over_ln2 = std::bit_cast<double>(0x40571547652b82feULL);
        /// @brief High part of `ln(2) / 64` in binary64 with 24 trailing zero mantissa bits for exact `k * hi`.
        inline constexpr double k_acc_exp_ln2_64_hi = std::bit_cast<double>(0x3f862e42fe000000ULL);
        /// @brief Middle correction part of `ln(2) / 64` in binary64 paired with `k_acc_exp_ln2_64_hi`.
        inline constexpr double k_acc_exp_ln2_64_mid = std::bit_cast<double>(0x3dbf473de6af278fULL);
        /// @brief Low correction part of `ln(2) / 64` in binary64 paired with `k_acc_exp_ln2_64_mid`.
        inline constexpr double k_acc_exp_ln2_64_lo = std::bit_cast<double>(0xba48cff81a12a17eULL);
        /// @brief IEEE-754 magic bias shifted by `1023 * 64` so bits `0..5` encode table index `j` and `6..17`
        /// encode biased exponent `m + 1023`.
        inline constexpr double k_acc_exp_magic = 6755399441055744.0 + 65472.0;
        /// @brief Shifted IEEE-754 magic bias `k_acc_exp_magic + 512 * 64` for subnormal range reconstruction.
        inline constexpr double k_acc_exp_magic_sub = 6755399441055744.0 + 98240.0;

        /// @brief High double parts of `2^(j / 64)` for `j in [0, 64)` generated at 100-digit decimal precision.
        inline constexpr std::array<std::uint64_t, 64U> k_acc_exp_hi_bits{
            0x3ff0000000000000ULL,
            0x3ff02c9a3e778061ULL,
            0x3ff059b0d3158574ULL,
            0x3ff0874518759bc8ULL,
            0x3ff0b5586cf9890fULL,
            0x3ff0e3ec32d3d1a2ULL,
            0x3ff11301d0125b51ULL,
            0x3ff1429aaea92de0ULL,
            0x3ff172b83c7d517bULL,
            0x3ff1a35beb6fcb75ULL,
            0x3ff1d4873168b9aaULL,
            0x3ff2063b88628cd6ULL,
            0x3ff2387a6e756238ULL,
            0x3ff26b4565e27cddULL,
            0x3ff29e9df51fdee1ULL,
            0x3ff2d285a6e4030bULL,
            0x3ff306fe0a31b715ULL,
            0x3ff33c08b26416ffULL,
            0x3ff371a7373aa9cbULL,
            0x3ff3a7db34e59ff7ULL,
            0x3ff3dea64c123422ULL,
            0x3ff4160a21f72e2aULL,
            0x3ff44e086061892dULL,
            0x3ff486a2b5c13cd0ULL,
            0x3ff4bfdad5362a27ULL,
            0x3ff4f9b2769d2ca7ULL,
            0x3ff5342b569d4f82ULL,
            0x3ff56f4736b527daULL,
            0x3ff5ab07dd485429ULL,
            0x3ff5e76f15ad2148ULL,
            0x3ff6247eb03a5585ULL,
            0x3ff6623882552225ULL,
            0x3ff6a09e667f3bcdULL,
            0x3ff6dfb23c651a2fULL,
            0x3ff71f75e8ec5f74ULL,
            0x3ff75feb564267c9ULL,
            0x3ff7a11473eb0187ULL,
            0x3ff7e2f336cf4e62ULL,
            0x3ff82589994cce13ULL,
            0x3ff868d99b4492edULL,
            0x3ff8ace5422aa0dbULL,
            0x3ff8f1ae99157736ULL,
            0x3ff93737b0cdc5e5ULL,
            0x3ff97d829fde4e50ULL,
            0x3ff9c49182a3f090ULL,
            0x3ffa0c667b5de565ULL,
            0x3ffa5503b23e255dULL,
            0x3ffa9e6b5579fdbfULL,
            0x3ffae89f995ad3adULL,
            0x3ffb33a2b84f15fbULL,
            0x3ffb7f76f2fb5e47ULL,
            0x3ffbcc1e904bc1d2ULL,
            0x3ffc199bdd85529cULL,
            0x3ffc67f12e57d14bULL,
            0x3ffcb720dcef9069ULL,
            0x3ffd072d4a07897cULL,
            0x3ffd5818dcfba487ULL,
            0x3ffda9e603db3285ULL,
            0x3ffdfc97337b9b5fULL,
            0x3ffe502ee78b3ff6ULL,
            0x3ffea4afa2a490daULL,
            0x3ffefa1bee615a27ULL,
            0x3fff50765b6e4540ULL,
            0x3fffa7c1819e90d8ULL,
        };

        /// @brief Compensation double table `T_lo[j]` paired with `k_acc_exp_hi_bits`.
        inline constexpr std::array<std::uint64_t, 64U> k_acc_exp_lo_bits{
            0x0000000000000000ULL,
            0xbc719083535b085dULL,
            0x3c8d73e2a475b465ULL,
            0x3c6186be4bb284ffULL,
            0x3c98a62e4adc610bULL,
            0x3c403a1727c57b53ULL,
            0xbc96c51039449b3aULL,
            0xbc932fbf9af1369eULL,
            0xbc819041b9d78a76ULL,
            0x3c8e5b4c7b4968e4ULL,
            0x3c9e016e00a2643cULL,
            0x3c8dc775814a8495ULL,
            0x3c99b07eb6c70573ULL,
            0x3c82bd339940e9d9ULL,
            0x3c8612e8afad1255ULL,
            0x3c90024754db41d5ULL,
            0x3c86f46ad23182e4ULL,
            0x3c932721843659a6ULL,
            0xbc963aeabf42eae2ULL,
            0xbc75e436d661f5e3ULL,
            0x3c8ada0911f09ebcULL,
            0xbc5ef3691c309278ULL,
            0x3c489b7a04ef80d0ULL,
            0x3c73c1a3b69062f0ULL,
            0x3c7d4397afec42e2ULL,
            0xbc94b309d25957e3ULL,
            0xbc807abe1db13cadULL,
            0x3c99bb2c011d93adULL,
            0x3c96324c054647adULL,
            0x3c9ba6f93080e65eULL,
            0xbc9383c17e40b497ULL,
            0xbc9bb60987591c34ULL,
            0xbc9bdd3413b26456ULL,
            0xbc6bbe3a683c88abULL,
            0xbc816e4786887a99ULL,
            0xbc90245957316dd3ULL,
            0xbc841577ee04992fULL,
            0x3c705d02ba15797eULL,
            0xbc9d4c1dd41532d8ULL,
            0xbc9fc6f89bd4f6baULL,
            0x3c96e9f156864b27ULL,
            0x3c85cc13a2e3976cULL,
            0xbc675fc781b57ebcULL,
            0xbc9d185b7c1b85d1ULL,
            0x3c7c7c46b071f2beULL,
            0xbc9359495d1cd533ULL,
            0xbc9d2f6edb8d41e1ULL,
            0x3c90fac90ef7fd31ULL,
            0x3c97a1cd345dcc81ULL,
            0xbc62805e3084d708ULL,
            0xbc75584f7e54ac3bULL,
            0x3c823dd07a2d9e84ULL,
            0x3c811065895048ddULL,
            0x3c92884dff483cadULL,
            0x3c7503cbd1e949dbULL,
            0xbc9cbc3743797a9cULL,
            0x3c82ed02d75b3707ULL,
            0x3c9c2300696db532ULL,
            0xbc91a5cd4f184b5cULL,
            0x3c839e8980a9cc8fULL,
            0xbc9e9c23179c2893ULL,
            0x3c9dc7f486a4b6b0ULL,
            0x3c99d3e12dd8a18bULL,
            0x3c874853f3a5931eULL,
        };

        /// @brief Converts 64 raw IEEE-754 bit patterns into a `double` lookup table at compile time.
        /// @param[in] bits Raw IEEE-754 `double` bit patterns.
        /// @return Decoded 64-entry `double` lookup array.
        [[nodiscard]] consteval std::array<double, 64U> build_acc_exp_table(
            const std::array<std::uint64_t, 64U>& bits
        ) noexcept
        {
            std::array<double, 64U> table{};
            for (std::size_t idx = 0U; idx < 64U; ++idx)
            {
                table[idx] = std::bit_cast<double>(bits[idx]);
            }
            return table;
        }

        /// @brief Cache-line-aligned wrapper around the 64-entry `exp` table for SIMD gather instructions.
        struct alignas(64) AccExpTable : std::array<double, 64U>
        {
        };

        /// @brief Compile-time 64-byte aligned `T_hi[64]` double lookup table in `.rdata` for vectorized gathers.
        inline constexpr AccExpTable k_acc_exp_hi_table{build_acc_exp_table(k_acc_exp_hi_bits)};

        /// @brief Compile-time 64-byte aligned `T_lo[64]` double lookup table in `.rdata` for vectorized gathers.
        inline constexpr AccExpTable k_acc_exp_lo_table{build_acc_exp_table(k_acc_exp_lo_bits)};

        /// @brief Computes `a * b + c` matching the active SIMD ISA FMA contraction for scalar/SIMD bitwise parity.
        /// @param[in] a First multiplicand.
        /// @param[in] b Second multiplicand.
        /// @param[in] c Addend.
        /// @return `std::fma(a, b, c)` when FMA instructions are active, else `(a * b) + c`.
        [[nodiscard]] inline double accurate_exp_fmadd(double a, double b, double c) noexcept
        {
#if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) && (defined(__FMA__) || defined(_MSC_VER))
            return std::fma(a, b, c);
#else
            return (a * b) + c;
#endif
        }

        /// @brief Computes `c - a * b` matching the active SIMD ISA FMA contraction for scalar/SIMD bitwise parity.
        /// @param[in] a First multiplicand.
        /// @param[in] b Second multiplicand.
        /// @param[in] c Minuend.
        /// @return `std::fma(-a, b, c)` when FMA instructions are active, else `c - (a * b)`.
        [[nodiscard]] inline double accurate_exp_fnmadd(double a, double b, double c) noexcept
        {
#if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) && (defined(__FMA__) || defined(_MSC_VER))
            return std::fma(-a, b, c);
#else
            return c - (a * b);
#endif
        }

        /// @brief Evaluates compensated degree-6 table+Estrin exponential in binary64 using caller magic bias and
        /// scale.
        /// @param[in] x Scalar exponent in binary64.
        /// @param[in] magic Biased IEEE-754 rounding constant.
        /// @param[in] post_scale Final exact power-of-2 multiplier (`1.0`, `2^-512`, or `2^+512`).
        /// @return Evaluated exponential matching AVX-512, AVX2, and SSE2 vector lanes bit-for-bit.
        [[nodiscard]] inline double accurate_exp_core_f64(double x, double magic, double post_scale) noexcept
        {
            const double d = accurate_exp_fmadd(x, k_acc_exp_64_over_ln2, magic);
            const std::uint64_t ki = std::bit_cast<std::uint64_t>(d);
            const double kf = d - magic;
            const double r = accurate_exp_fnmadd(
                kf, k_acc_exp_ln2_64_lo,
                accurate_exp_fnmadd(kf, k_acc_exp_ln2_64_mid, accurate_exp_fnmadd(kf, k_acc_exp_ln2_64_hi, x))
            );
            const double r2 = r * r;
            const double r4 = r2 * r2;
            const double p12 = accurate_exp_fmadd(0.5, r, 1.0);
            const double p34 = accurate_exp_fmadd(1.0 / 24.0, r, 1.0 / 6.0);
            const double p56 = accurate_exp_fmadd(1.0 / 720.0, r, 1.0 / 120.0);
            const double p14 = accurate_exp_fmadd(p34, r2, p12);
            const double p16 = accurate_exp_fmadd(p56, r4, p14);
            const double poly = r * p16;
            const std::size_t j = static_cast<std::size_t>(ki & 63ULL);
            const double th = std::bit_cast<double>(k_acc_exp_hi_bits[j]);
            const double tl = std::bit_cast<double>(k_acc_exp_lo_bits[j]);
            const double res = th + accurate_exp_fmadd(th, poly, tl);
            const double scale = std::bit_cast<double>((ki & ~63ULL) << 46U);
            return (res * scale) * post_scale;
        }

        /// @brief Evaluates `< 0.55 ULP` accurate `exp(x)` in binary64 across normal, subnormal, and IEEE-754 bounds.
        /// @param[in] x Scalar exponent in binary64 precision.
        /// @return `exp(x)` within 0.55 ULP across finite range, `1.0` at `+-0.0`, `0.0` on underflow, `+inf` on
        /// overflow, and `NaN` on `NaN`.
        [[nodiscard]] inline double accurate_exp_f64(double x) noexcept
        {
            if (x >= -708.0 && x <= 709.0)
            {
                return accurate_exp_core_f64(x, k_acc_exp_magic, 1.0);
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -746.0)
            {
                return 0.0;
            }
            if (x < -708.0)
            {
                return accurate_exp_core_f64(x, k_acc_exp_magic_sub, std::bit_cast<double>((1023ULL - 512ULL) << 52U));
            }
            if (x > 709.78271289338397)
            {
                return std::numeric_limits<double>::infinity();
            }
            return accurate_exp_core_f64(
                x, k_acc_exp_magic - 32768.0, std::bit_cast<double>((1023ULL + 512ULL) << 52U)
            );
        }

        /// @brief Evaluates `< 0.55 ULP` accurate `exp(x)` in binary32 by promoting to compensated binary64 math.
        /// @param[in] x Scalar exponent in binary32 precision.
        /// @return `exp(x)` within 0.55 ULP across normal and subnormal binary32 outputs.
        [[nodiscard]] inline float accurate_exp_f32(float x) noexcept
        {
            if (x >= -104.0F && x <= 88.722839F)
            {
                return static_cast<float>(accurate_exp_core_f64(static_cast<double>(x), k_acc_exp_magic, 1.0));
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -104.0F)
            {
                return 0.0F;
            }
            return std::numeric_limits<float>::infinity();
        }

        /// @brief Evaluates binary64 `< 0.55 ULP` accurate `exp(x)` value and first two derivatives.
        /// @param[in] x Scalar exponent argument.
        /// @return `ExpJet<double>` populated consistently with `accurate_exp_f64(x)`.
        [[nodiscard]] inline ExpJet<double> accurate_exp_jet_f64(double x) noexcept
        {
            const double e = accurate_exp_f64(x);
            return {.v = e, .d1 = e, .d2 = e};
        }

        /// @brief Evaluates binary32 `< 0.55 ULP` accurate `exp(x)` value and first two derivatives.
        /// @param[in] x Scalar exponent argument.
        /// @return `ExpJet<float>` populated consistently with `accurate_exp_f32(x)`.
        [[nodiscard]] inline ExpJet<float> accurate_exp_jet_f32(float x) noexcept
        {
            const float e = accurate_exp_f32(x);
            return {.v = e, .d1 = e, .d2 = e};
        }

        /// @brief Evaluates binary64 fast approximate `exp(x)` value and first two derivatives.
        /// @param[in] x Scalar exponent argument.
        /// @return `ExpJet<double>` populated consistently with `fast_exp_f64(x)`.
        [[nodiscard]] inline ExpJet<double> fast_exp_jet_f64(double x) noexcept
        {
            const double e = fast_exp_f64(x);
            return {.v = e, .d1 = e, .d2 = e};
        }

        /// @brief Evaluates binary32 fast approximate `exp(x)` value and first two derivatives.
        /// @param[in] x Scalar exponent argument.
        /// @return `ExpJet<float>` populated consistently with `fast_exp_f32(x)`.
        [[nodiscard]] inline ExpJet<float> fast_exp_jet_f32(float x) noexcept
        {
            const float e = fast_exp_f32(x);
            return {.v = e, .d1 = e, .d2 = e};
        }

    }  // namespace detail

    /// @brief Evaluates exp(x) under the active KernelExp mode in scalar T.
    /// @details Dispatches `KernelExp::Accurate` to the <0.55 ULP table-assisted Estrin evaluation and
    /// `KernelExp::FastApprox` to the 1-2 ULP minimax polynomial evaluation.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in] x Scalar exponent argument.
    /// @param[in] mode Exponential evaluation backend selector.
    /// @return Evaluated kernel exponential exp(x).
    template <KernelScalarConcept T> [[nodiscard]] inline T eval_kernel_exp(T x, KernelExp mode) noexcept
    {
        if (mode == KernelExp::Accurate)
        {
            if constexpr (std::same_as<T, double>)
            {
                return detail::accurate_exp_f64(x);
            }
            else
            {
                return detail::accurate_exp_f32(x);
            }
        }
        if constexpr (std::same_as<T, double>)
        {
            return detail::fast_exp_f64(x);
        }
        else
        {
            return detail::fast_exp_f32(x);
        }
    }

    /// @brief Evaluates (v, d1, d2) for exp(x) under the active KernelExp mode in scalar T.
    /// @details Returns `{e, e, e}` consistent with `eval_kernel_exp(x, mode)` under both `KernelExp::Accurate` and
    /// `KernelExp::FastApprox`.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in] x Scalar exponent argument.
    /// @param[in] mode Exponential evaluation backend selector.
    /// @return ExpJet<T> holding value, first derivative, and second derivative wrt x.
    template <KernelScalarConcept T> [[nodiscard]] inline ExpJet<T> eval_kernel_exp_jet(T x, KernelExp mode) noexcept
    {
        if (mode == KernelExp::Accurate)
        {
            if constexpr (std::same_as<T, double>)
            {
                return detail::accurate_exp_jet_f64(x);
            }
            else
            {
                return detail::accurate_exp_jet_f32(x);
            }
        }
        if constexpr (std::same_as<T, double>)
        {
            return detail::fast_exp_jet_f64(x);
        }
        else
        {
            return detail::fast_exp_jet_f32(x);
        }
    }

}  // namespace cxxgpr
