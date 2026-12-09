// SPDX-License-Identifier: Apache-2.0
/// @file exp_simd.hpp
/// @brief Internal AVX-512, AVX2+FMA, SSE2, and portable SIMD batch helpers for kernel evaluation.
/// @details Provides contiguous column-slice primitives (`scale_set_slice`, `axpy_slice`, `set_scaled_sq_diff_slice`,
/// `add_scaled_sq_diff_slice`, `set_dot_slice`, `add_dot_slice`, `exp_scaled_nonpos_in_place`, and
/// `matern_s2_in_place`) dispatching both `Accurate` (<0.55 ULP table+Estrin) and `FastApprox` (1-2 ULP Estrin)
/// across AVX-512, AVX2+FMA, SSE2, and portable C++23 scalar fallbacks.
#pragma once

#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/precision/policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

/// @brief Internal SIMD and batch kernel evaluation helpers.
namespace cxxgpr::detail
{

#if defined(__AVX512F__) && defined(__AVX512DQ__)

    /// @brief Computes `a * b + c` across 8 binary64 lanes using FMA when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Addend vector.
    /// @return Lane-wise `a * b + c`.
    [[nodiscard]] inline __m512d simd_fmadd_pd(__m512d a, __m512d b, __m512d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fmadd_pd(a, b, c);
#    else
        return _mm512_add_pd(_mm512_mul_pd(a, b), c);
#    endif
    }

    /// @brief Computes `c - a * b` across 8 binary64 lanes using FMA when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Minuend vector.
    /// @return Lane-wise `c - a * b`.
    [[nodiscard]] inline __m512d simd_fnmadd_pd(__m512d a, __m512d b, __m512d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fnmadd_pd(a, b, c);
#    else
        return _mm512_sub_pd(c, _mm512_mul_pd(a, b));
#    endif
    }

    /// @brief Computes `a * b + c` across 16 binary32 lanes using FMA when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Addend vector.
    /// @return Lane-wise `a * b + c`.
    [[nodiscard]] inline __m512 simd_fmadd_ps(__m512 a, __m512 b, __m512 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fmadd_ps(a, b, c);
#    else
        return _mm512_add_ps(_mm512_mul_ps(a, b), c);
#    endif
    }

    /// @brief Computes `c - a * b` across 16 binary32 lanes using FMA when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Minuend vector.
    /// @return Lane-wise `c - a * b`.
    [[nodiscard]] inline __m512 simd_fnmadd_ps(__m512 a, __m512 b, __m512 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fnmadd_ps(a, b, c);
#    else
        return _mm512_sub_ps(c, _mm512_mul_ps(a, b));
#    endif
    }

    /// @brief Evaluates full-accuracy degree-11 minimax `exp(x)` on eight non-positive binary64 lanes in AVX-512.
    /// @param[in] vx_raw Eight packed non-positive binary64 exponents.
    /// @return Eight packed binary64 exponentials matching `fast_exp_f64`.
    [[nodiscard]] inline __m512d fast_exp_nonpos_avx512_f64(__m512d vx_raw) noexcept
    {
        const __m512d vmin_x = _mm512_set1_pd(-708.0);
        const __m512d vlog2e = _mm512_set1_pd(std::numbers::log2e);
        const __m512d vmagic = _mm512_set1_pd(6755399441055744.0);
        const __m512d vln2_hi = _mm512_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m512d vln2_lo = _mm512_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m512i v1023 = _mm512_set1_epi64(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __mmask8 vmask = _mm512_cmp_pd_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m512d vx = _mm512_max_pd(vmin_x, vx_raw);
        const __m512d vd_int = simd_fmadd_pd(vx, vlog2e, vmagic);
        const __m512d vn = _mm512_sub_pd(vd_int, vmagic);
        const __m512d vg = simd_fnmadd_pd(vn, vln2_lo, simd_fnmadd_pd(vn, vln2_hi, vx));

        const __m512d vg2 = _mm512_mul_pd(vg, vg);
        const __m512d vg4 = _mm512_mul_pd(vg2, vg2);
        const __m512d vg8 = _mm512_mul_pd(vg4, vg4);

        const __m512d p01 = _mm512_add_pd(_mm512_set1_pd(c[0]), vg);
        const __m512d p23 = simd_fmadd_pd(_mm512_set1_pd(c[3]), vg, _mm512_set1_pd(c[2]));
        const __m512d p45 = simd_fmadd_pd(_mm512_set1_pd(c[5]), vg, _mm512_set1_pd(c[4]));
        const __m512d p67 = simd_fmadd_pd(_mm512_set1_pd(c[7]), vg, _mm512_set1_pd(c[6]));
        const __m512d p89 = simd_fmadd_pd(_mm512_set1_pd(c[9]), vg, _mm512_set1_pd(c[8]));
        const __m512d pab = simd_fmadd_pd(_mm512_set1_pd(c[11]), vg, _mm512_set1_pd(c[10]));

        const __m512d p03 = simd_fmadd_pd(p23, vg2, p01);
        const __m512d p47 = simd_fmadd_pd(p67, vg2, p45);
        const __m512d p8b = simd_fmadd_pd(pab, vg2, p89);
        const __m512d p07 = simd_fmadd_pd(p47, vg4, p03);
        const __m512d vp = simd_fmadd_pd(p8b, vg8, p07);

        const __m512i vexp_bits = _mm512_slli_epi64(_mm512_add_epi64(_mm512_castpd_si512(vd_int), v1023), 52);
        return _mm512_maskz_mul_pd(vmask, vp, _mm512_castsi512_pd(vexp_bits));
    }

    /// @brief Evaluates full-accuracy degree-6 minimax `exp(x)` on sixteen non-positive binary32 lanes in AVX-512.
    /// @param[in] vx_raw Sixteen packed non-positive binary32 exponents.
    /// @return Sixteen packed binary32 exponentials matching `fast_exp_f32`.
    [[nodiscard]] inline __m512 fast_exp_nonpos_avx512_f32(__m512 vx_raw) noexcept
    {
        const __m512 vmin_x = _mm512_set1_ps(-87.0F);
        const __m512 vlog2e = _mm512_set1_ps(k_fast_exp_log2e_f32);
        const __m512 vmagic = _mm512_set1_ps(12582912.0F);
        const __m512 vln2_hi = _mm512_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m512 vln2_lo = _mm512_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m512i v127 = _mm512_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __mmask16 vmask = _mm512_cmp_ps_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m512 vx = _mm512_max_ps(vmin_x, vx_raw);
        const __m512 vd_int = simd_fmadd_ps(vx, vlog2e, vmagic);
        const __m512 vn = _mm512_sub_ps(vd_int, vmagic);
        const __m512 vg = simd_fnmadd_ps(vn, vln2_lo, simd_fnmadd_ps(vn, vln2_hi, vx));

        const __m512 vg2 = _mm512_mul_ps(vg, vg);
        const __m512 vg4 = _mm512_mul_ps(vg2, vg2);

        const __m512 p01 = _mm512_add_ps(_mm512_set1_ps(cf[0]), vg);
        const __m512 p23 = simd_fmadd_ps(_mm512_set1_ps(cf[3]), vg, _mm512_set1_ps(cf[2]));
        const __m512 p45 = simd_fmadd_ps(_mm512_set1_ps(cf[5]), vg, _mm512_set1_ps(cf[4]));

        const __m512 p03 = simd_fmadd_ps(p23, vg2, p01);
        const __m512 p46 = simd_fmadd_ps(_mm512_set1_ps(cf[6]), vg2, p45);
        const __m512 vp = simd_fmadd_ps(p46, vg4, p03);

        const __m512i vexp_bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_castps_si512(vd_int), v127), 23);
        return _mm512_maskz_mul_ps(vmask, vp, _mm512_castsi512_ps(vexp_bits));
    }

    /// @brief Evaluates `<0.55 ULP` compensated degree-6 `exp(x)` on eight binary64 lanes guaranteed finite in `[-708,
    /// 709]`.
    /// @param[in] vx Eight packed binary64 exponents in `[-708.0, 709.0]`.
    /// @return Eight packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m512d accurate_exp_core_avx512_f64(__m512d vx) noexcept
    {
        const __m512d v64ln2 = _mm512_set1_pd(k_acc_exp_64_over_ln2);
        const __m512d vmagic = _mm512_set1_pd(k_acc_exp_magic);
        const __m512d vhi = _mm512_set1_pd(k_acc_exp_ln2_64_hi);
        const __m512d vmid = _mm512_set1_pd(k_acc_exp_ln2_64_mid);
        const __m512d vlo = _mm512_set1_pd(k_acc_exp_ln2_64_lo);
        const __m512i v63 = _mm512_set1_epi64(63LL);
        const __m512i vnot63 = _mm512_set1_epi64(~63LL);

        const __m512d vd = simd_fmadd_pd(vx, v64ln2, vmagic);
        const __m512i ki = _mm512_castpd_si512(vd);
        const __m512d kf = _mm512_sub_pd(vd, vmagic);
        const __m512d r = simd_fnmadd_pd(kf, vlo, simd_fnmadd_pd(kf, vmid, simd_fnmadd_pd(kf, vhi, vx)));
        const __m512d r2 = _mm512_mul_pd(r, r);
        const __m512d r4 = _mm512_mul_pd(r2, r2);
        const __m512d p12 = simd_fmadd_pd(_mm512_set1_pd(0.5), r, _mm512_set1_pd(1.0));
        const __m512d p34 = simd_fmadd_pd(_mm512_set1_pd(1.0 / 24.0), r, _mm512_set1_pd(1.0 / 6.0));
        const __m512d p56 = simd_fmadd_pd(_mm512_set1_pd(1.0 / 720.0), r, _mm512_set1_pd(1.0 / 120.0));
        const __m512d p14 = simd_fmadd_pd(p34, r2, p12);
        const __m512d p16 = simd_fmadd_pd(p56, r4, p14);
        const __m512d poly = _mm512_mul_pd(r, p16);
        const __m512i vj = _mm512_and_si512(ki, v63);
        const __m512d th = _mm512_i64gather_pd(vj, k_acc_exp_hi_table.data(), 8);
        const __m512d tl = _mm512_i64gather_pd(vj, k_acc_exp_lo_table.data(), 8);
        const __m512d res = _mm512_add_pd(th, simd_fmadd_pd(th, poly, tl));
        const __m512d scale = _mm512_castsi512_pd(_mm512_slli_epi64(_mm512_and_si512(ki, vnot63), 46));
        return _mm512_mul_pd(res, scale);
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on eight binary64 lanes in AVX-512 with bitwise scalar parity on extremes.
    /// @param[in] vx Eight packed binary64 exponents.
    /// @return Eight packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m512d accurate_exp_nonpos_avx512_f64(__m512d vx) noexcept
    {
        const __mmask8 ok_lo = _mm512_cmp_pd_mask(vx, _mm512_set1_pd(-708.0), _CMP_GE_OQ);
        const __mmask8 ok_hi = _mm512_cmp_pd_mask(vx, _mm512_set1_pd(709.0), _CMP_LE_OQ);
        if ((ok_lo & ok_hi) == 0xFFU)
        {
            return accurate_exp_core_avx512_f64(vx);
        }
        alignas(64) std::array<double, 8U> tmp{};
        _mm512_store_pd(tmp.data(), vx);
        for (double& val : tmp)
        {
            val = accurate_exp_f64(val);
        }
        return _mm512_load_pd(tmp.data());
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on sixteen binary32 lanes in AVX-512 via promoted binary64 math.
    /// @param[in] vx Sixteen packed binary32 exponents.
    /// @return Sixteen packed exponentials matching `accurate_exp_f32` bit-for-bit.
    [[nodiscard]] inline __m512 accurate_exp_nonpos_avx512_f32(__m512 vx) noexcept
    {
        const __mmask16 ok_lo = _mm512_cmp_ps_mask(vx, _mm512_set1_ps(-104.0F), _CMP_GE_OQ);
        const __mmask16 ok_hi = _mm512_cmp_ps_mask(vx, _mm512_set1_ps(88.722839F), _CMP_LE_OQ);
        if ((ok_lo & ok_hi) == 0xFFFFU)
        {
            const __m256 lo_ps = _mm512_castps512_ps256(vx);
            const __m256 hi_ps = _mm512_extractf32x8_ps(vx, 1);
            const __m512d lo_pd = accurate_exp_core_avx512_f64(_mm512_cvtps_pd(lo_ps));
            const __m512d hi_pd = accurate_exp_core_avx512_f64(_mm512_cvtps_pd(hi_ps));
            return _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo_pd)), _mm512_cvtpd_ps(hi_pd), 1);
        }
        alignas(64) std::array<float, 16U> tmp{};
        _mm512_store_ps(tmp.data(), vx);
        for (float& val : tmp)
        {
            val = accurate_exp_f32(val);
        }
        return _mm512_load_ps(tmp.data());
    }
#endif

#ifdef __AVX2__

    /// @brief Computes `a * b + c` across 4 binary64 lanes using FMA3 when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Addend vector.
    /// @return Lane-wise `a * b + c`.
    [[nodiscard]] inline __m256d simd_fmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fmadd_pd(a, b, c);
#    else
        return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#    endif
    }

    /// @brief Computes `c - a * b` across 4 binary64 lanes using FMA3 when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Minuend vector.
    /// @return Lane-wise `c - a * b`.
    [[nodiscard]] inline __m256d simd_fnmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fnmadd_pd(a, b, c);
#    else
        return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
#    endif
    }

    /// @brief Computes `a * b + c` across 8 binary32 lanes using FMA3 when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Addend vector.
    /// @return Lane-wise `a * b + c`.
    [[nodiscard]] inline __m256 simd_fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fmadd_ps(a, b, c);
#    else
        return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#    endif
    }

    /// @brief Computes `c - a * b` across 8 binary32 lanes using FMA3 when enabled.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Minuend vector.
    /// @return Lane-wise `c - a * b`.
    [[nodiscard]] inline __m256 simd_fnmadd_ps(__m256 a, __m256 b, __m256 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fnmadd_ps(a, b, c);
#    else
        return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#    endif
    }

    /// @brief Evaluates full-accuracy degree-11 minimax `exp(x)` on four non-positive binary64 lanes in AVX2+FMA.
    /// @param[in] vx_raw Four packed non-positive binary64 exponents.
    /// @return Four packed binary64 exponentials matching `fast_exp_f64`.
    [[nodiscard]] inline __m256d fast_exp_nonpos_avx2_f64(__m256d vx_raw) noexcept
    {
        const __m256d vmin_x = _mm256_set1_pd(-708.0);
        const __m256d vlog2e = _mm256_set1_pd(std::numbers::log2e);
        const __m256d vmagic = _mm256_set1_pd(6755399441055744.0);
        const __m256d vln2_hi = _mm256_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m256d vln2_lo = _mm256_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m256i v1023 = _mm256_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m256d vmask = _mm256_cmp_pd(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m256d vx = _mm256_max_pd(vmin_x, vx_raw);
        const __m256d vd_int = simd_fmadd_pd(vx, vlog2e, vmagic);
        const __m256d vn = _mm256_sub_pd(vd_int, vmagic);
        const __m256d vg = simd_fnmadd_pd(vn, vln2_lo, simd_fnmadd_pd(vn, vln2_hi, vx));

        const __m256d vg2 = _mm256_mul_pd(vg, vg);
        const __m256d vg4 = _mm256_mul_pd(vg2, vg2);
        const __m256d vg8 = _mm256_mul_pd(vg4, vg4);

        const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(c[0]), vg);
        const __m256d p23 = simd_fmadd_pd(_mm256_set1_pd(c[3]), vg, _mm256_set1_pd(c[2]));
        const __m256d p45 = simd_fmadd_pd(_mm256_set1_pd(c[5]), vg, _mm256_set1_pd(c[4]));
        const __m256d p67 = simd_fmadd_pd(_mm256_set1_pd(c[7]), vg, _mm256_set1_pd(c[6]));
        const __m256d p89 = simd_fmadd_pd(_mm256_set1_pd(c[9]), vg, _mm256_set1_pd(c[8]));
        const __m256d pab = simd_fmadd_pd(_mm256_set1_pd(c[11]), vg, _mm256_set1_pd(c[10]));

        const __m256d p03 = simd_fmadd_pd(p23, vg2, p01);
        const __m256d p47 = simd_fmadd_pd(p67, vg2, p45);
        const __m256d p8b = simd_fmadd_pd(pab, vg2, p89);
        const __m256d p07 = simd_fmadd_pd(p47, vg4, p03);
        const __m256d vp = simd_fmadd_pd(p8b, vg8, p07);

        const __m256i vexp_bits = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd_int), v1023), 52);
        return _mm256_and_pd(_mm256_mul_pd(vp, _mm256_castsi256_pd(vexp_bits)), vmask);
    }

    /// @brief Evaluates full-accuracy degree-11 minimax `exp(x)` on two interleaved AVX2 binary64 vectors.
    /// @param[in] vx_raw0 First packed non-positive binary64 exponent vector.
    /// @param[in] vx_raw1 Second packed non-positive binary64 exponent vector.
    /// @param[out] out0 Exponentials corresponding to `vx_raw0`.
    /// @param[out] out1 Exponentials corresponding to `vx_raw1`.
    inline void fast_exp_nonpos_avx2_f64_x2(__m256d vx_raw0, __m256d vx_raw1, __m256d& out0, __m256d& out1) noexcept
    {
        const __m256d vmin_x = _mm256_set1_pd(-708.0);
        const __m256d vlog2e = _mm256_set1_pd(std::numbers::log2e);
        const __m256d vmagic = _mm256_set1_pd(6755399441055744.0);
        const __m256d vln2_hi = _mm256_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m256d vln2_lo = _mm256_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m256i v1023 = _mm256_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m256d vmask0 = _mm256_cmp_pd(vx_raw0, vmin_x, _CMP_NLT_UQ);
        const __m256d vmask1 = _mm256_cmp_pd(vx_raw1, vmin_x, _CMP_NLT_UQ);
        const __m256d vx0 = _mm256_max_pd(vmin_x, vx_raw0);
        const __m256d vx1 = _mm256_max_pd(vmin_x, vx_raw1);

        const __m256d vd0 = simd_fmadd_pd(vx0, vlog2e, vmagic);
        const __m256d vd1 = simd_fmadd_pd(vx1, vlog2e, vmagic);
        const __m256d vn0 = _mm256_sub_pd(vd0, vmagic);
        const __m256d vn1 = _mm256_sub_pd(vd1, vmagic);
        const __m256d vg0 = simd_fnmadd_pd(vn0, vln2_lo, simd_fnmadd_pd(vn0, vln2_hi, vx0));
        const __m256d vg1 = simd_fnmadd_pd(vn1, vln2_lo, simd_fnmadd_pd(vn1, vln2_hi, vx1));

        const __m256d vg2_0 = _mm256_mul_pd(vg0, vg0);
        const __m256d vg2_1 = _mm256_mul_pd(vg1, vg1);
        const __m256d vg4_0 = _mm256_mul_pd(vg2_0, vg2_0);
        const __m256d vg4_1 = _mm256_mul_pd(vg2_1, vg2_1);
        const __m256d vg8_0 = _mm256_mul_pd(vg4_0, vg4_0);
        const __m256d vg8_1 = _mm256_mul_pd(vg4_1, vg4_1);

        const __m256d vc0 = _mm256_set1_pd(c[0]);
        const __m256d p01_0 = _mm256_add_pd(vc0, vg0);
        const __m256d p01_1 = _mm256_add_pd(vc0, vg1);
        const __m256d vc2 = _mm256_set1_pd(c[2]);
        const __m256d vc3 = _mm256_set1_pd(c[3]);
        const __m256d p23_0 = simd_fmadd_pd(vc3, vg0, vc2);
        const __m256d p23_1 = simd_fmadd_pd(vc3, vg1, vc2);
        const __m256d vc4 = _mm256_set1_pd(c[4]);
        const __m256d vc5 = _mm256_set1_pd(c[5]);
        const __m256d p45_0 = simd_fmadd_pd(vc5, vg0, vc4);
        const __m256d p45_1 = simd_fmadd_pd(vc5, vg1, vc4);
        const __m256d vc6 = _mm256_set1_pd(c[6]);
        const __m256d vc7 = _mm256_set1_pd(c[7]);
        const __m256d p67_0 = simd_fmadd_pd(vc7, vg0, vc6);
        const __m256d p67_1 = simd_fmadd_pd(vc7, vg1, vc6);
        const __m256d vc8 = _mm256_set1_pd(c[8]);
        const __m256d vc9 = _mm256_set1_pd(c[9]);
        const __m256d p89_0 = simd_fmadd_pd(vc9, vg0, vc8);
        const __m256d p89_1 = simd_fmadd_pd(vc9, vg1, vc8);
        const __m256d vc10 = _mm256_set1_pd(c[10]);
        const __m256d vc11 = _mm256_set1_pd(c[11]);
        const __m256d pab_0 = simd_fmadd_pd(vc11, vg0, vc10);
        const __m256d pab_1 = simd_fmadd_pd(vc11, vg1, vc10);

        const __m256d p03_0 = simd_fmadd_pd(p23_0, vg2_0, p01_0);
        const __m256d p03_1 = simd_fmadd_pd(p23_1, vg2_1, p01_1);
        const __m256d p47_0 = simd_fmadd_pd(p67_0, vg2_0, p45_0);
        const __m256d p47_1 = simd_fmadd_pd(p67_1, vg2_1, p45_1);
        const __m256d p8b_0 = simd_fmadd_pd(pab_0, vg2_0, p89_0);
        const __m256d p8b_1 = simd_fmadd_pd(pab_1, vg2_1, p89_1);

        const __m256d p07_0 = simd_fmadd_pd(p47_0, vg4_0, p03_0);
        const __m256d p07_1 = simd_fmadd_pd(p47_1, vg4_1, p03_1);
        const __m256d vp0 = simd_fmadd_pd(p8b_0, vg8_0, p07_0);
        const __m256d vp1 = simd_fmadd_pd(p8b_1, vg8_1, p07_1);

        const __m256i vexp0 = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd0), v1023), 52);
        const __m256i vexp1 = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd1), v1023), 52);
        out0 = _mm256_and_pd(_mm256_mul_pd(vp0, _mm256_castsi256_pd(vexp0)), vmask0);
        out1 = _mm256_and_pd(_mm256_mul_pd(vp1, _mm256_castsi256_pd(vexp1)), vmask1);
    }

    /// @brief Evaluates full-accuracy degree-6 minimax `exp(x)` on eight non-positive binary32 lanes in AVX2+FMA.
    /// @param[in] vx_raw Eight packed non-positive binary32 exponents.
    /// @return Eight packed binary32 exponentials matching `fast_exp_f32`.
    [[nodiscard]] inline __m256 fast_exp_nonpos_avx2_f32(__m256 vx_raw) noexcept
    {
        const __m256 vmin_x = _mm256_set1_ps(-87.0F);
        const __m256 vlog2e = _mm256_set1_ps(k_fast_exp_log2e_f32);
        const __m256 vmagic = _mm256_set1_ps(12582912.0F);
        const __m256 vln2_hi = _mm256_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m256 vln2_lo = _mm256_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m256i v127 = _mm256_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m256 vmask = _mm256_cmp_ps(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m256 vx = _mm256_max_ps(vmin_x, vx_raw);
        const __m256 vd_int = simd_fmadd_ps(vx, vlog2e, vmagic);
        const __m256 vn = _mm256_sub_ps(vd_int, vmagic);
        const __m256 vg = simd_fnmadd_ps(vn, vln2_lo, simd_fnmadd_ps(vn, vln2_hi, vx));

        const __m256 vg2 = _mm256_mul_ps(vg, vg);
        const __m256 vg4 = _mm256_mul_ps(vg2, vg2);

        const __m256 p01 = _mm256_add_ps(_mm256_set1_ps(cf[0]), vg);
        const __m256 p23 = simd_fmadd_ps(_mm256_set1_ps(cf[3]), vg, _mm256_set1_ps(cf[2]));
        const __m256 p45 = simd_fmadd_ps(_mm256_set1_ps(cf[5]), vg, _mm256_set1_ps(cf[4]));

        const __m256 p03 = simd_fmadd_ps(p23, vg2, p01);
        const __m256 p46 = simd_fmadd_ps(_mm256_set1_ps(cf[6]), vg2, p45);
        const __m256 vp = simd_fmadd_ps(p46, vg4, p03);

        const __m256i vexp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd_int), v127), 23);
        return _mm256_and_ps(_mm256_mul_ps(vp, _mm256_castsi256_ps(vexp_bits)), vmask);
    }

    /// @brief Evaluates full-accuracy degree-6 minimax `exp(x)` on two interleaved AVX2 binary32 vectors.
    /// @param[in] vx_raw0 First packed non-positive binary32 exponent vector.
    /// @param[in] vx_raw1 Second packed non-positive binary32 exponent vector.
    /// @param[out] out0 Exponentials corresponding to `vx_raw0`.
    /// @param[out] out1 Exponentials corresponding to `vx_raw1`.
    inline void fast_exp_nonpos_avx2_f32_x2(__m256 vx_raw0, __m256 vx_raw1, __m256& out0, __m256& out1) noexcept
    {
        const __m256 vmin_x = _mm256_set1_ps(-87.0F);
        const __m256 vlog2e = _mm256_set1_ps(k_fast_exp_log2e_f32);
        const __m256 vmagic = _mm256_set1_ps(12582912.0F);
        const __m256 vln2_hi = _mm256_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m256 vln2_lo = _mm256_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m256i v127 = _mm256_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m256 vmask0 = _mm256_cmp_ps(vx_raw0, vmin_x, _CMP_NLT_UQ);
        const __m256 vmask1 = _mm256_cmp_ps(vx_raw1, vmin_x, _CMP_NLT_UQ);
        const __m256 vx0 = _mm256_max_ps(vmin_x, vx_raw0);
        const __m256 vx1 = _mm256_max_ps(vmin_x, vx_raw1);

        const __m256 vd0 = simd_fmadd_ps(vx0, vlog2e, vmagic);
        const __m256 vd1 = simd_fmadd_ps(vx1, vlog2e, vmagic);
        const __m256 vn0 = _mm256_sub_ps(vd0, vmagic);
        const __m256 vn1 = _mm256_sub_ps(vd1, vmagic);
        const __m256 vg0 = simd_fnmadd_ps(vn0, vln2_lo, simd_fnmadd_ps(vn0, vln2_hi, vx0));
        const __m256 vg1 = simd_fnmadd_ps(vn1, vln2_lo, simd_fnmadd_ps(vn1, vln2_hi, vx1));

        const __m256 vg2_0 = _mm256_mul_ps(vg0, vg0);
        const __m256 vg2_1 = _mm256_mul_ps(vg1, vg1);
        const __m256 vg4_0 = _mm256_mul_ps(vg2_0, vg2_0);
        const __m256 vg4_1 = _mm256_mul_ps(vg2_1, vg2_1);

        const __m256 vc0 = _mm256_set1_ps(cf[0]);
        const __m256 p01_0 = _mm256_add_ps(vc0, vg0);
        const __m256 p01_1 = _mm256_add_ps(vc0, vg1);
        const __m256 vc2 = _mm256_set1_ps(cf[2]);
        const __m256 vc3 = _mm256_set1_ps(cf[3]);
        const __m256 p23_0 = simd_fmadd_ps(vc3, vg0, vc2);
        const __m256 p23_1 = simd_fmadd_ps(vc3, vg1, vc2);
        const __m256 vc4 = _mm256_set1_ps(cf[4]);
        const __m256 vc5 = _mm256_set1_ps(cf[5]);
        const __m256 p45_0 = simd_fmadd_ps(vc5, vg0, vc4);
        const __m256 p45_1 = simd_fmadd_ps(vc5, vg1, vc4);
        const __m256 vc6 = _mm256_set1_ps(cf[6]);

        const __m256 p03_0 = simd_fmadd_ps(p23_0, vg2_0, p01_0);
        const __m256 p03_1 = simd_fmadd_ps(p23_1, vg2_1, p01_1);
        const __m256 p46_0 = simd_fmadd_ps(vc6, vg2_0, p45_0);
        const __m256 p46_1 = simd_fmadd_ps(vc6, vg2_1, p45_1);
        const __m256 vp0 = simd_fmadd_ps(p46_0, vg4_0, p03_0);
        const __m256 vp1 = simd_fmadd_ps(p46_1, vg4_1, p03_1);

        const __m256i vexp0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd0), v127), 23);
        const __m256i vexp1 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd1), v127), 23);
        out0 = _mm256_and_ps(_mm256_mul_ps(vp0, _mm256_castsi256_ps(vexp0)), vmask0);
        out1 = _mm256_and_ps(_mm256_mul_ps(vp1, _mm256_castsi256_ps(vexp1)), vmask1);
    }

    /// @brief Evaluates `<0.55 ULP` compensated degree-6 `exp(x)` on four binary64 lanes finite in `[-708, 709]`.
    /// @param[in] vx Four packed binary64 exponents in `[-708.0, 709.0]`.
    /// @return Four packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m256d accurate_exp_core_avx2_f64(__m256d vx) noexcept
    {
        const __m256d v64ln2 = _mm256_set1_pd(k_acc_exp_64_over_ln2);
        const __m256d vmagic = _mm256_set1_pd(k_acc_exp_magic);
        const __m256d vhi = _mm256_set1_pd(k_acc_exp_ln2_64_hi);
        const __m256d vmid = _mm256_set1_pd(k_acc_exp_ln2_64_mid);
        const __m256d vlo = _mm256_set1_pd(k_acc_exp_ln2_64_lo);
        const __m256i v63 = _mm256_set1_epi64x(63LL);
        const __m256i vnot63 = _mm256_set1_epi64x(~63LL);

        const __m256d vd = simd_fmadd_pd(vx, v64ln2, vmagic);
        const __m256i ki = _mm256_castpd_si256(vd);
        const __m256d kf = _mm256_sub_pd(vd, vmagic);
        const __m256d r = simd_fnmadd_pd(kf, vlo, simd_fnmadd_pd(kf, vmid, simd_fnmadd_pd(kf, vhi, vx)));
        const __m256d r2 = _mm256_mul_pd(r, r);
        const __m256d r4 = _mm256_mul_pd(r2, r2);
        const __m256d p12 = simd_fmadd_pd(_mm256_set1_pd(0.5), r, _mm256_set1_pd(1.0));
        const __m256d p34 = simd_fmadd_pd(_mm256_set1_pd(1.0 / 24.0), r, _mm256_set1_pd(1.0 / 6.0));
        const __m256d p56 = simd_fmadd_pd(_mm256_set1_pd(1.0 / 720.0), r, _mm256_set1_pd(1.0 / 120.0));
        const __m256d p14 = simd_fmadd_pd(p34, r2, p12);
        const __m256d p16 = simd_fmadd_pd(p56, r4, p14);
        const __m256d poly = _mm256_mul_pd(r, p16);
        const __m256i vj = _mm256_and_si256(ki, v63);
        const __m256d th = _mm256_i64gather_pd(k_acc_exp_hi_table.data(), vj, 8);
        const __m256d tl = _mm256_i64gather_pd(k_acc_exp_lo_table.data(), vj, 8);
        const __m256d res = _mm256_add_pd(th, simd_fmadd_pd(th, poly, tl));
        const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_and_si256(ki, vnot63), 46));
        return _mm256_mul_pd(res, scale);
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on four binary64 lanes in AVX2 with bitwise scalar parity on extremes.
    /// @param[in] vx Four packed binary64 exponents.
    /// @return Four packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m256d accurate_exp_nonpos_avx2_f64(__m256d vx) noexcept
    {
        const __m256d ok = _mm256_and_pd(
            _mm256_cmp_pd(vx, _mm256_set1_pd(-708.0), _CMP_GE_OQ), _mm256_cmp_pd(vx, _mm256_set1_pd(709.0), _CMP_LE_OQ)
        );
        if (_mm256_movemask_pd(ok) == 0xF)
        {
            return accurate_exp_core_avx2_f64(vx);
        }
        alignas(32) std::array<double, 4U> tmp{};
        _mm256_store_pd(tmp.data(), vx);
        for (double& val : tmp)
        {
            val = accurate_exp_f64(val);
        }
        return _mm256_load_pd(tmp.data());
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on two AVX2 binary64 vectors cleanly preserving scalar bitwise identity.
    /// @param[in] vx0 First packed binary64 vector.
    /// @param[in] vx1 Second packed binary64 vector.
    /// @param[out] out0 Exponentials corresponding to `vx0`.
    /// @param[out] out1 Exponentials corresponding to `vx1`.
    inline void accurate_exp_nonpos_avx2_f64_x2(__m256d vx0, __m256d vx1, __m256d& out0, __m256d& out1) noexcept
    {
        const __m256d vmin = _mm256_set1_pd(-708.0);
        const __m256d vmax = _mm256_set1_pd(709.0);
        const __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(vx0, vmin, _CMP_GE_OQ), _mm256_cmp_pd(vx0, vmax, _CMP_LE_OQ));
        const __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(vx1, vmin, _CMP_GE_OQ), _mm256_cmp_pd(vx1, vmax, _CMP_LE_OQ));
        if ((_mm256_movemask_pd(ok0) & _mm256_movemask_pd(ok1)) == 0xF)
        {
            out0 = accurate_exp_core_avx2_f64(vx0);
            out1 = accurate_exp_core_avx2_f64(vx1);
            return;
        }
        out0 = accurate_exp_nonpos_avx2_f64(vx0);
        out1 = accurate_exp_nonpos_avx2_f64(vx1);
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on eight binary32 lanes in AVX2 via promoted binary64 math.
    /// @param[in] vx Eight packed binary32 exponents.
    /// @return Eight packed exponentials matching `accurate_exp_f32` bit-for-bit.
    [[nodiscard]] inline __m256 accurate_exp_nonpos_avx2_f32(__m256 vx) noexcept
    {
        const __m256 ok = _mm256_and_ps(
            _mm256_cmp_ps(vx, _mm256_set1_ps(-104.0F), _CMP_GE_OQ),
            _mm256_cmp_ps(vx, _mm256_set1_ps(88.722839F), _CMP_LE_OQ)
        );
        if (_mm256_movemask_ps(ok) == 0xFF)
        {
            const __m128 lo_ps = _mm256_castps256_ps128(vx);
            const __m128 hi_ps = _mm256_extractf128_ps(vx, 1);
            const __m256d lo_pd = accurate_exp_core_avx2_f64(_mm256_cvtps_pd(lo_ps));
            const __m256d hi_pd = accurate_exp_core_avx2_f64(_mm256_cvtps_pd(hi_ps));
            return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo_pd)), _mm256_cvtpd_ps(hi_pd), 1);
        }
        alignas(32) std::array<float, 8U> tmp{};
        _mm256_store_ps(tmp.data(), vx);
        for (float& val : tmp)
        {
            val = accurate_exp_f32(val);
        }
        return _mm256_load_ps(tmp.data());
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on two AVX2 binary32 vectors cleanly preserving scalar bitwise identity.
    /// @param[in] vx0 First packed binary32 vector.
    /// @param[in] vx1 Second packed binary32 vector.
    /// @param[out] out0 Exponentials corresponding to `vx0`.
    /// @param[out] out1 Exponentials corresponding to `vx1`.
    inline void accurate_exp_nonpos_avx2_f32_x2(__m256 vx0, __m256 vx1, __m256& out0, __m256& out1) noexcept
    {
        out0 = accurate_exp_nonpos_avx2_f32(vx0);
        out1 = accurate_exp_nonpos_avx2_f32(vx1);
    }
#endif

#if defined(_M_X64) || defined(__x86_64__)

    /// @brief Evaluates full-accuracy degree-11 minimax `exp(x)` on two non-positive binary64 lanes in SSE2.
    /// @param[in] vx_raw Two packed non-positive binary64 exponents.
    /// @return Two packed binary64 exponentials matching `fast_exp_f64`.
    [[nodiscard]] inline __m128d fast_exp_nonpos_sse2_f64(__m128d vx_raw) noexcept
    {
        const __m128d vmin_x = _mm_set1_pd(-708.0);
        const __m128d vlog2e = _mm_set1_pd(std::numbers::log2e);
        const __m128d vmagic = _mm_set1_pd(6755399441055744.0);
        const __m128d vln2_hi = _mm_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m128d vln2_lo = _mm_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m128i v1023 = _mm_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m128d vmask = _mm_cmpnlt_pd(vx_raw, vmin_x);
        const __m128d vx = _mm_max_pd(vmin_x, vx_raw);
        const __m128d vd_int = _mm_add_pd(_mm_mul_pd(vx, vlog2e), vmagic);
        const __m128d vn = _mm_sub_pd(vd_int, vmagic);
        const __m128d vg = _mm_sub_pd(_mm_sub_pd(vx, _mm_mul_pd(vn, vln2_hi)), _mm_mul_pd(vn, vln2_lo));

        const __m128d vg2 = _mm_mul_pd(vg, vg);
        const __m128d vg4 = _mm_mul_pd(vg2, vg2);
        const __m128d vg8 = _mm_mul_pd(vg4, vg4);

        const __m128d p01 = _mm_add_pd(_mm_set1_pd(c[0]), vg);
        const __m128d p23 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[3]), vg), _mm_set1_pd(c[2]));
        const __m128d p45 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[5]), vg), _mm_set1_pd(c[4]));
        const __m128d p67 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[7]), vg), _mm_set1_pd(c[6]));
        const __m128d p89 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[9]), vg), _mm_set1_pd(c[8]));
        const __m128d pab = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[11]), vg), _mm_set1_pd(c[10]));

        const __m128d p03 = _mm_add_pd(_mm_mul_pd(p23, vg2), p01);
        const __m128d p47 = _mm_add_pd(_mm_mul_pd(p67, vg2), p45);
        const __m128d p8b = _mm_add_pd(_mm_mul_pd(pab, vg2), p89);
        const __m128d p07 = _mm_add_pd(_mm_mul_pd(p47, vg4), p03);
        const __m128d vp = _mm_add_pd(_mm_mul_pd(p8b, vg8), p07);

        const __m128i vexp_bits = _mm_slli_epi64(_mm_add_epi64(_mm_castpd_si128(vd_int), v1023), 52);
        return _mm_and_pd(_mm_mul_pd(vp, _mm_castsi128_pd(vexp_bits)), vmask);
    }

    /// @brief Evaluates full-accuracy degree-6 minimax `exp(x)` on four non-positive binary32 lanes in SSE2.
    /// @param[in] vx_raw Four packed non-positive binary32 exponents.
    /// @return Four packed binary32 exponentials matching `fast_exp_f32`.
    [[nodiscard]] inline __m128 fast_exp_nonpos_sse2_f32(__m128 vx_raw) noexcept
    {
        const __m128 vmin_x = _mm_set1_ps(-87.0F);
        const __m128 vlog2e = _mm_set1_ps(k_fast_exp_log2e_f32);
        const __m128 vmagic = _mm_set1_ps(12582912.0F);
        const __m128 vln2_hi = _mm_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m128 vln2_lo = _mm_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m128i v127 = _mm_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m128 vmask = _mm_cmpnlt_ps(vx_raw, vmin_x);
        const __m128 vx = _mm_max_ps(vmin_x, vx_raw);
        const __m128 vd_int = _mm_add_ps(_mm_mul_ps(vx, vlog2e), vmagic);
        const __m128 vn = _mm_sub_ps(vd_int, vmagic);
        const __m128 vg = _mm_sub_ps(_mm_sub_ps(vx, _mm_mul_ps(vn, vln2_hi)), _mm_mul_ps(vn, vln2_lo));

        const __m128 vg2 = _mm_mul_ps(vg, vg);
        const __m128 vg4 = _mm_mul_ps(vg2, vg2);

        const __m128 p01 = _mm_add_ps(_mm_set1_ps(cf[0]), vg);
        const __m128 p23 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[3]), vg), _mm_set1_ps(cf[2]));
        const __m128 p45 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[5]), vg), _mm_set1_ps(cf[4]));

        const __m128 p03 = _mm_add_ps(_mm_mul_ps(p23, vg2), p01);
        const __m128 p46 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[6]), vg2), p45);
        const __m128 vp = _mm_add_ps(_mm_mul_ps(p46, vg4), p03);

        const __m128i vexp_bits = _mm_slli_epi32(_mm_add_epi32(_mm_castps_si128(vd_int), v127), 23);
        return _mm_and_ps(_mm_mul_ps(vp, _mm_castsi128_ps(vexp_bits)), vmask);
    }

    /// @brief Computes `a * b + c` across two SSE2 binary64 lanes matching active FMA contraction.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Addend vector.
    /// @return Lane-wise `a * b + c`.
    [[nodiscard]] inline __m128d simd_fmadd_sse2_pd(__m128d a, __m128d b, __m128d c) noexcept
    {
#    if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) \
        && (defined(__FMA__) || defined(_MSC_VER))
        return _mm_fmadd_pd(a, b, c);
#    else
        return _mm_add_pd(_mm_mul_pd(a, b), c);
#    endif
    }

    /// @brief Computes `c - a * b` across two SSE2 binary64 lanes matching active FMA contraction.
    /// @param[in] a First multiplicand vector.
    /// @param[in] b Second multiplicand vector.
    /// @param[in] c Minuend vector.
    /// @return Lane-wise `c - a * b`.
    [[nodiscard]] inline __m128d simd_fnmadd_sse2_pd(__m128d a, __m128d b, __m128d c) noexcept
    {
#    if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) \
        && (defined(__FMA__) || defined(_MSC_VER))
        return _mm_fnmadd_pd(a, b, c);
#    else
        return _mm_sub_pd(c, _mm_mul_pd(a, b));
#    endif
    }

    /// @brief Evaluates `<0.55 ULP` compensated degree-6 `exp(x)` on two binary64 lanes finite in `[-708, 709]`.
    /// @param[in] vx Two packed binary64 exponents in `[-708.0, 709.0]`.
    /// @return Two packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m128d accurate_exp_core_sse2_f64(__m128d vx) noexcept
    {
        const __m128d v64ln2 = _mm_set1_pd(k_acc_exp_64_over_ln2);
        const __m128d vmagic = _mm_set1_pd(k_acc_exp_magic);
        const __m128d vhi = _mm_set1_pd(k_acc_exp_ln2_64_hi);
        const __m128d vmid = _mm_set1_pd(k_acc_exp_ln2_64_mid);
        const __m128d vlo = _mm_set1_pd(k_acc_exp_ln2_64_lo);
        const __m128i vnot63 = _mm_set1_epi64x(~63LL);

        const __m128d vd = simd_fmadd_sse2_pd(vx, v64ln2, vmagic);
        const __m128i ki = _mm_castpd_si128(vd);
        const __m128d kf = _mm_sub_pd(vd, vmagic);
        const __m128d r = simd_fnmadd_sse2_pd(kf, vlo, simd_fnmadd_sse2_pd(kf, vmid, simd_fnmadd_sse2_pd(kf, vhi, vx)));
        const __m128d r2 = _mm_mul_pd(r, r);
        const __m128d r4 = _mm_mul_pd(r2, r2);
        const __m128d p12 = simd_fmadd_sse2_pd(_mm_set1_pd(0.5), r, _mm_set1_pd(1.0));
        const __m128d p34 = simd_fmadd_sse2_pd(_mm_set1_pd(1.0 / 24.0), r, _mm_set1_pd(1.0 / 6.0));
        const __m128d p56 = simd_fmadd_sse2_pd(_mm_set1_pd(1.0 / 720.0), r, _mm_set1_pd(1.0 / 120.0));
        const __m128d p14 = simd_fmadd_sse2_pd(p34, r2, p12);
        const __m128d p16 = simd_fmadd_sse2_pd(p56, r4, p14);
        const __m128d poly = _mm_mul_pd(r, p16);
        alignas(16) std::array<std::uint64_t, 2U> k_lanes{};
        _mm_store_si128(reinterpret_cast<__m128i*>(k_lanes.data()), ki);
        const std::size_t j0 = static_cast<std::size_t>(k_lanes[0] & 63ULL);
        const std::size_t j1 = static_cast<std::size_t>(k_lanes[1] & 63ULL);
        const __m128d th = _mm_set_pd(k_acc_exp_hi_table[j1], k_acc_exp_hi_table[j0]);
        const __m128d tl = _mm_set_pd(k_acc_exp_lo_table[j1], k_acc_exp_lo_table[j0]);
        const __m128d res = _mm_add_pd(th, simd_fmadd_sse2_pd(th, poly, tl));
        const __m128d scale = _mm_castsi128_pd(_mm_slli_epi64(_mm_and_si128(ki, vnot63), 46));
        return _mm_mul_pd(res, scale);
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on two binary64 lanes in SSE2 with bitwise scalar parity on extremes.
    /// @param[in] vx Two packed binary64 exponents.
    /// @return Two packed exponentials matching `accurate_exp_f64` bit-for-bit.
    [[nodiscard]] inline __m128d accurate_exp_nonpos_sse2_f64(__m128d vx) noexcept
    {
        const __m128d ok = _mm_and_pd(_mm_cmpge_pd(vx, _mm_set1_pd(-708.0)), _mm_cmple_pd(vx, _mm_set1_pd(709.0)));
        if (_mm_movemask_pd(ok) == 0x3)
        {
            return accurate_exp_core_sse2_f64(vx);
        }
        alignas(16) std::array<double, 2U> tmp{};
        _mm_store_pd(tmp.data(), vx);
        tmp[0] = accurate_exp_f64(tmp[0]);
        tmp[1] = accurate_exp_f64(tmp[1]);
        return _mm_load_pd(tmp.data());
    }

    /// @brief Evaluates `<0.55 ULP` `exp(x)` on four binary32 lanes in SSE2 via promoted binary64 math.
    /// @param[in] vx Four packed binary32 exponents.
    /// @return Four packed exponentials matching `accurate_exp_f32` bit-for-bit.
    [[nodiscard]] inline __m128 accurate_exp_nonpos_sse2_f32(__m128 vx) noexcept
    {
        const __m128 ok = _mm_and_ps(_mm_cmpge_ps(vx, _mm_set1_ps(-104.0F)), _mm_cmple_ps(vx, _mm_set1_ps(88.722839F)));
        if (_mm_movemask_ps(ok) == 0xF)
        {
            const __m128d lo_pd = accurate_exp_core_sse2_f64(_mm_cvtps_pd(vx));
            const __m128 hi_ps = _mm_movehl_ps(vx, vx);
            const __m128d hi_pd = accurate_exp_core_sse2_f64(_mm_cvtps_pd(hi_ps));
            return _mm_movelh_ps(_mm_cvtpd_ps(lo_pd), _mm_cvtpd_ps(hi_pd));
        }
        alignas(16) std::array<float, 4U> tmp{};
        _mm_store_ps(tmp.data(), vx);
        for (float& val : tmp)
        {
            val = accurate_exp_f32(val);
        }
        return _mm_load_ps(tmp.data());
    }
#endif

    /// @brief Checks whether every binary64 entry in contiguous slice `ptr[0..len)` is finite.
    /// @details Uses 4-way unrolled branchless SIMD exponent-mask checks (AVX-512 / AVX2 / SSE2) with IEEE 754
    /// `std::isfinite` tail handling so normal, zero, and subnormal values pass while NaN and +/-Inf return false.
    /// @param[in] ptr Pointer to the start of the contiguous binary64 slice (may be nullptr only when `len == 0`).
    /// @param[in] len Number of contiguous elements to inspect.
    /// @return True iff all elements in `ptr[0..len)` are finite.
    [[nodiscard]] bool all_finite_slice(const double* ptr, std::size_t len) noexcept;

    /// @brief Checks whether every binary32 entry in contiguous slice `ptr[0..len)` is finite.
    /// @details Uses 4-way unrolled branchless SIMD exponent-mask checks (AVX-512 / AVX2 / SSE2) with IEEE 754
    /// `std::isfinite` tail handling so normal, zero, and subnormal values pass while NaN and +/-Inf return false.
    /// @param[in] ptr Pointer to the start of the contiguous binary32 slice (may be nullptr only when `len == 0`).
    /// @param[in] len Number of contiguous elements to inspect.
    /// @return True iff all elements in `ptr[0..len)` are finite.
    [[nodiscard]] bool all_finite_slice(const float* ptr, std::size_t len) noexcept;

    /// @brief Assigns `dst[k] = src[k] * weight` across a contiguous slice of length `len`.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[out] dst Output buffer of length at least `len`.
    /// @param[in] src Input buffer of length at least `len`.
    /// @param[in] weight Scalar multiplier applied to each entry.
    /// @param[in] len Number of contiguous elements to process.
    template <KernelScalarConcept T>
    inline void scale_set_slice(T* dst, const T* src, T weight, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vw = _mm512_set1_pd(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_loadu_pd(src + k), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vw = _mm256_set1_pd(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_loadu_pd(src + k), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vw = _mm_set1_pd(weight);
                for (; k + 2U <= len; k += 2U)
                {
                    _mm_storeu_pd(dst + k, _mm_mul_pd(_mm_loadu_pd(src + k), vw));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_loadu_ps(src + k), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    _mm_storeu_ps(dst + k, _mm_mul_ps(_mm_loadu_ps(src + k), vw));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            dst[k] = src[k] * weight;
        }
    }

    /// @brief Accumulates `dst[k] += src[k] * weight` across a contiguous slice of length `len`.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] dst Accumulator buffer of length at least `len`.
    /// @param[in] src Summand buffer of length at least `len`.
    /// @param[in] weight Scalar multiplier applied to `src`.
    /// @param[in] len Number of contiguous elements to accumulate.
    template <KernelScalarConcept T> inline void axpy_slice(T* dst, const T* src, T weight, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vw = _mm512_set1_pd(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_loadu_pd(dst + k);
                    const __m512d vs = _mm512_loadu_pd(src + k);
                    _mm512_storeu_pd(dst + k, simd_fmadd_pd(vs, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vw = _mm256_set1_pd(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_loadu_pd(dst + k);
                    const __m256d vs = _mm256_loadu_pd(src + k);
                    _mm256_storeu_pd(dst + k, simd_fmadd_pd(vs, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vw = _mm_set1_pd(weight);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_loadu_pd(dst + k);
                    const __m128d vs = _mm_loadu_pd(src + k);
                    _mm_storeu_pd(dst + k, _mm_add_pd(vd, _mm_mul_pd(vs, vw)));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m512 vs = _mm512_loadu_ps(src + k);
                    _mm512_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m256 vs = _mm256_loadu_ps(src + k);
                    _mm256_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 vs = _mm_loadu_ps(src + k);
                    _mm_storeu_ps(dst + k, _mm_add_ps(vd, _mm_mul_ps(vs, vw)));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            dst[k] += src[k] * weight;
        }
    }

    /// @brief Narrowing variant of `scale_set_slice` assigning `dst[k] = static_cast<T>(src[k]) * weight`.
    /// @tparam T Destination floating-point scalar type (`double` or `float`).
    /// @param[out] dst Output buffer of length at least `len`.
    /// @param[in] src Input binary64 slice of length at least `len`.
    /// @param[in] weight Scalar multiplier applied to each narrowed element.
    /// @param[in] len Number of contiguous elements to process.
    template <KernelScalarConcept T>
    inline void scale_set_slice_from_f64(T* dst, const double* src, T weight, std::size_t len) noexcept
    {
        if constexpr (std::same_as<T, double>)
        {
            scale_set_slice(dst, src, weight, len);
            return;
        }
        else
        {
            std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 lo = _mm512_cvtpd_ps(_mm512_loadu_pd(src + k));
                    const __m256 hi = _mm512_cvtpd_ps(_mm512_loadu_pd(src + k + 8U));
                    const __m512 vs = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
                    _mm512_storeu_ps(dst + k, _mm512_mul_ps(vs, vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m128 lo = _mm256_cvtpd_ps(_mm256_loadu_pd(src + k));
                    const __m128 hi = _mm256_cvtpd_ps(_mm256_loadu_pd(src + k + 4U));
                    const __m256 vs = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                    _mm256_storeu_ps(dst + k, _mm256_mul_ps(vs, vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 f0 = _mm_cvtpd_ps(_mm_loadu_pd(src + k));
                    const __m128 f1 = _mm_cvtpd_ps(_mm_loadu_pd(src + k + 2U));
                    const __m128 vs = _mm_movelh_ps(f0, f1);
                    _mm_storeu_ps(dst + k, _mm_mul_ps(vs, vw));
                }
            }
#endif
            for (; k < len; ++k)
            {
                dst[k] = static_cast<T>(src[k]) * weight;
            }
        }
    }

    /// @brief Narrowing variant of `axpy_slice` accumulating `dst[k] += static_cast<T>(src[k]) * weight`.
    /// @tparam T Destination floating-point scalar type (`double` or `float`).
    /// @param[in,out] dst Accumulator buffer of length at least `len`.
    /// @param[in] src Input binary64 slice of length at least `len`.
    /// @param[in] weight Scalar multiplier applied to each narrowed element.
    /// @param[in] len Number of contiguous elements to accumulate.
    template <KernelScalarConcept T>
    inline void axpy_slice_from_f64(T* dst, const double* src, T weight, std::size_t len) noexcept
    {
        if constexpr (std::same_as<T, double>)
        {
            axpy_slice(dst, src, weight, len);
            return;
        }
        else
        {
            std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m256 lo = _mm512_cvtpd_ps(_mm512_loadu_pd(src + k));
                    const __m256 hi = _mm512_cvtpd_ps(_mm512_loadu_pd(src + k + 8U));
                    const __m512 vs = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
                    _mm512_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m128 lo = _mm256_cvtpd_ps(_mm256_loadu_pd(src + k));
                    const __m128 hi = _mm256_cvtpd_ps(_mm256_loadu_pd(src + k + 4U));
                    const __m256 vs = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                    _mm256_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 f0 = _mm_cvtpd_ps(_mm_loadu_pd(src + k));
                    const __m128 f1 = _mm_cvtpd_ps(_mm_loadu_pd(src + k + 2U));
                    const __m128 vs = _mm_movelh_ps(f0, f1);
                    _mm_storeu_ps(dst + k, _mm_add_ps(vd, _mm_mul_ps(vs, vw)));
                }
            }
#endif
            for (; k < len; ++k)
            {
                dst[k] += static_cast<T>(src[k]) * weight;
            }
        }
    }

    /// @brief Assigns `dst[k] = (x[k] - x_ref)^2 * inv_ell2` along one contiguous feature column slice.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[out] dst Output buffer of length at least `len`.
    /// @param[in] x Contiguous column slice of feature coordinates.
    /// @param[in] x_ref Reference coordinate subtracted from each entry in `x`.
    /// @param[in] inv_ell2 Non-negative scalar multiplier `1 / ell^2` (or `1` for unweighted squared distances).
    /// @param[in] len Number of elements in the slice.
    template <KernelScalarConcept T>
    inline void set_scaled_sq_diff_slice(T* dst, const T* x, T x_ref, T inv_ell2, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vref = _mm512_set1_pd(x_ref);
                const __m512d vw = _mm512_set1_pd(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
                    _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_mul_pd(diff, diff), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vref = _mm256_set1_pd(x_ref);
                const __m256d vw = _mm256_set1_pd(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(x + k), vref);
                    _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_mul_pd(diff, diff), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vref = _mm_set1_pd(x_ref);
                const __m128d vw = _mm_set1_pd(inv_ell2);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d diff = _mm_sub_pd(_mm_loadu_pd(x + k), vref);
                    _mm_storeu_pd(dst + k, _mm_mul_pd(_mm_mul_pd(diff, diff), vw));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vref = _mm512_set1_ps(x_ref);
                const __m512 vw = _mm512_set1_ps(inv_ell2);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
                    _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_mul_ps(diff, diff), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vref = _mm256_set1_ps(x_ref);
                const __m256 vw = _mm256_set1_ps(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + k), vref);
                    _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_mul_ps(diff, diff), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vref = _mm_set1_ps(x_ref);
                const __m128 vw = _mm_set1_ps(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 diff = _mm_sub_ps(_mm_loadu_ps(x + k), vref);
                    _mm_storeu_ps(dst + k, _mm_mul_ps(_mm_mul_ps(diff, diff), vw));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            const T diff = x[k] - x_ref;
            dst[k] = (diff * diff) * inv_ell2;
        }
    }

    /// @brief Accumulates `dst[k] += (x[k] - x_ref)^2 * inv_ell2` along one contiguous feature column slice.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] dst Accumulator buffer of length at least `len`.
    /// @param[in] x Contiguous column slice of feature coordinates.
    /// @param[in] x_ref Reference coordinate subtracted from each entry in `x`.
    /// @param[in] inv_ell2 Non-negative scalar multiplier `1 / ell^2` (or `1` for unweighted squared distances).
    /// @param[in] len Number of elements in the slice.
    template <KernelScalarConcept T>
    inline void add_scaled_sq_diff_slice(T* dst, const T* x, T x_ref, T inv_ell2, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vref = _mm512_set1_pd(x_ref);
                const __m512d vw = _mm512_set1_pd(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_loadu_pd(dst + k);
                    const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
                    const __m512d sq = _mm512_mul_pd(diff, diff);
                    _mm512_storeu_pd(dst + k, simd_fmadd_pd(sq, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vref = _mm256_set1_pd(x_ref);
                const __m256d vw = _mm256_set1_pd(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_loadu_pd(dst + k);
                    const __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(x + k), vref);
                    const __m256d sq = _mm256_mul_pd(diff, diff);
                    _mm256_storeu_pd(dst + k, simd_fmadd_pd(sq, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vref = _mm_set1_pd(x_ref);
                const __m128d vw = _mm_set1_pd(inv_ell2);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_loadu_pd(dst + k);
                    const __m128d diff = _mm_sub_pd(_mm_loadu_pd(x + k), vref);
                    const __m128d sq = _mm_mul_pd(_mm_mul_pd(diff, diff), vw);
                    _mm_storeu_pd(dst + k, _mm_add_pd(vd, sq));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vref = _mm512_set1_ps(x_ref);
                const __m512 vw = _mm512_set1_ps(inv_ell2);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
                    const __m512 sq = _mm512_mul_ps(diff, diff);
                    _mm512_storeu_ps(dst + k, simd_fmadd_ps(sq, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vref = _mm256_set1_ps(x_ref);
                const __m256 vw = _mm256_set1_ps(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + k), vref);
                    const __m256 sq = _mm256_mul_ps(diff, diff);
                    _mm256_storeu_ps(dst + k, simd_fmadd_ps(sq, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vref = _mm_set1_ps(x_ref);
                const __m128 vw = _mm_set1_ps(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 diff = _mm_sub_ps(_mm_loadu_ps(x + k), vref);
                    const __m128 sq = _mm_mul_ps(_mm_mul_ps(diff, diff), vw);
                    _mm_storeu_ps(dst + k, _mm_add_ps(vd, sq));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            const T diff = x[k] - x_ref;
            dst[k] += (diff * diff) * inv_ell2;
        }
    }

    /// @brief Assigns `dst[k] = x[k] * x_ref` for the initial feature dimension of a dot-product slice.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[out] dst Output buffer of length at least `len`.
    /// @param[in] x Contiguous column slice of feature coordinates.
    /// @param[in] x_ref Reference coordinate multiplied with each entry in `x`.
    /// @param[in] len Number of elements in the slice.
    template <KernelScalarConcept T> inline void set_dot_slice(T* dst, const T* x, T x_ref, std::size_t len) noexcept
    {
        scale_set_slice(dst, x, x_ref, len);
    }

    /// @brief Accumulates `dst[k] += x[k] * x_ref` for subsequent feature dimensions of a dot-product slice.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] dst Accumulator buffer of length at least `len`.
    /// @param[in] x Contiguous column slice of feature coordinates.
    /// @param[in] x_ref Reference coordinate multiplied with each entry in `x`.
    /// @param[in] len Number of elements in the slice.
    template <KernelScalarConcept T> inline void add_dot_slice(T* dst, const T* x, T x_ref, std::size_t len) noexcept
    {
        axpy_slice(dst, x, x_ref, len);
    }

    /// @brief Shared SIMD+scalar exponential kernel evaluating `out[k] = exp(neg_scale * max(out[k], 0))` in place.
    /// @tparam Accurate True for `<0.55 ULP` table+Estrin `KernelExp::Accurate`, false for 1-2 ULP `FastApprox`.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] buf Buffer containing non-negative values overwritten with kernel exponentials.
    /// @param[in] len Number of contiguous entries to transform.
    /// @param[in] neg_scale Non-positive multiplier applied before exponentiation (e.g., `-0.5 / ell^2`).
    template <bool Accurate, KernelScalarConcept T>
    inline void exp_scaled_nonpos_impl(T* buf, std::size_t len, T neg_scale) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vzero = _mm512_setzero_pd();
                const __m512d vscale_in = _mm512_set1_pd(neg_scale);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_max_pd(vzero, _mm512_loadu_pd(buf + k));
                    const __m512d arg = _mm512_mul_pd(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm512_storeu_pd(buf + k, accurate_exp_nonpos_avx512_f64(arg));
                    }
                    else
                    {
                        _mm512_storeu_pd(buf + k, fast_exp_nonpos_avx512_f64(arg));
                    }
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vzero = _mm256_setzero_pd();
                const __m256d vscale_in = _mm256_set1_pd(neg_scale);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vd0 = _mm256_max_pd(vzero, _mm256_loadu_pd(buf + k));
                    const __m256d vd1 = _mm256_max_pd(vzero, _mm256_loadu_pd(buf + k + 4U));
                    __m256d vo0{};
                    __m256d vo1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f64_x2(
                            _mm256_mul_pd(vd0, vscale_in), _mm256_mul_pd(vd1, vscale_in), vo0, vo1
                        );
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f64_x2(
                            _mm256_mul_pd(vd0, vscale_in), _mm256_mul_pd(vd1, vscale_in), vo0, vo1
                        );
                    }
                    _mm256_storeu_pd(buf + k, vo0);
                    _mm256_storeu_pd(buf + k + 4U, vo1);
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_max_pd(vzero, _mm256_loadu_pd(buf + k));
                    const __m256d arg = _mm256_mul_pd(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm256_storeu_pd(buf + k, accurate_exp_nonpos_avx2_f64(arg));
                    }
                    else
                    {
                        _mm256_storeu_pd(buf + k, fast_exp_nonpos_avx2_f64(arg));
                    }
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vzero = _mm_setzero_pd();
                const __m128d vscale_in = _mm_set1_pd(neg_scale);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_max_pd(vzero, _mm_loadu_pd(buf + k));
                    const __m128d arg = _mm_mul_pd(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm_storeu_pd(buf + k, accurate_exp_nonpos_sse2_f64(arg));
                    }
                    else
                    {
                        _mm_storeu_pd(buf + k, fast_exp_nonpos_sse2_f64(arg));
                    }
                }
            }
#endif
            for (; k < len; ++k)
            {
                const double d = buf[k] < 0.0 ? 0.0 : buf[k];
                buf[k] = Accurate ? accurate_exp_f64(d * neg_scale) : fast_exp_f64(d * neg_scale);
            }
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vzero = _mm512_setzero_ps();
                const __m512 vscale_in = _mm512_set1_ps(neg_scale);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_max_ps(vzero, _mm512_loadu_ps(buf + k));
                    const __m512 arg = _mm512_mul_ps(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm512_storeu_ps(buf + k, accurate_exp_nonpos_avx512_f32(arg));
                    }
                    else
                    {
                        _mm512_storeu_ps(buf + k, fast_exp_nonpos_avx512_f32(arg));
                    }
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vscale_in = _mm256_set1_ps(neg_scale);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vd0 = _mm256_max_ps(vzero, _mm256_loadu_ps(buf + k));
                    const __m256 vd1 = _mm256_max_ps(vzero, _mm256_loadu_ps(buf + k + 8U));
                    __m256 vo0{};
                    __m256 vo1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f32_x2(
                            _mm256_mul_ps(vd0, vscale_in), _mm256_mul_ps(vd1, vscale_in), vo0, vo1
                        );
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f32_x2(
                            _mm256_mul_ps(vd0, vscale_in), _mm256_mul_ps(vd1, vscale_in), vo0, vo1
                        );
                    }
                    _mm256_storeu_ps(buf + k, vo0);
                    _mm256_storeu_ps(buf + k + 8U, vo1);
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_max_ps(vzero, _mm256_loadu_ps(buf + k));
                    const __m256 arg = _mm256_mul_ps(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm256_storeu_ps(buf + k, accurate_exp_nonpos_avx2_f32(arg));
                    }
                    else
                    {
                        _mm256_storeu_ps(buf + k, fast_exp_nonpos_avx2_f32(arg));
                    }
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vzero = _mm_setzero_ps();
                const __m128 vscale_in = _mm_set1_ps(neg_scale);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_max_ps(vzero, _mm_loadu_ps(buf + k));
                    const __m128 arg = _mm_mul_ps(vd, vscale_in);
                    if constexpr (Accurate)
                    {
                        _mm_storeu_ps(buf + k, accurate_exp_nonpos_sse2_f32(arg));
                    }
                    else
                    {
                        _mm_storeu_ps(buf + k, fast_exp_nonpos_sse2_f32(arg));
                    }
                }
            }
#endif
            for (; k < len; ++k)
            {
                const float d = buf[k] < 0.0F ? 0.0F : buf[k];
                buf[k] = Accurate ? accurate_exp_f32(d * neg_scale) : fast_exp_f32(d * neg_scale);
            }
        }
    }

    /// @brief Evaluates `out[k] = exp(neg_scale * max(out[k], 0))` in place across a contiguous slice.
    /// @details Dispatches outside the inner loop on `exp_mode`; both `Accurate` (<0.55 ULP) and `FastApprox`
    /// (1-2 ULP) run fused inline AVX-512 / 2x-unrolled AVX2+FMA / SSE2 loops with identical scalar tail semantics.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] buf Buffer containing non-negative values overwritten with kernel exponentials.
    /// @param[in] len Number of contiguous entries to transform.
    /// @param[in] neg_scale Non-positive multiplier applied before exponentiation (e.g., `-0.5 / ell^2`).
    /// @param[in] exp_mode Exponential evaluation backend (`Accurate` or `FastApprox`).
    template <KernelScalarConcept T>
    inline void exp_scaled_nonpos_in_place(T* buf, std::size_t len, T neg_scale, KernelExp exp_mode) noexcept
    {
        if (exp_mode == KernelExp::Accurate)
        {
            exp_scaled_nonpos_impl<true>(buf, len, neg_scale);
            return;
        }
        exp_scaled_nonpos_impl<false>(buf, len, neg_scale);
    }

    /// @brief Evaluates radial Matern correlation `k(u)` over a squared-distance slice in binary64.
    /// @details Fuses hardware `sqrt`, 2x-unrolled SIMD `exp(-u)`, and polynomial multiplication in registers.
    /// @tparam Accurate True for `<0.55 ULP` `KernelExp::Accurate`, false for 1-2 ULP `FastApprox`.
    /// @param[in,out] buf Buffer containing non-negative `s^2` entries overwritten with Matern kernel values.
    /// @param[in] len Number of contiguous elements in `buf`.
    /// @param[in] scale_sq Positive Matern factor `2 * nu` (`1`, `3`, or `5`).
    /// @param[in] nu Matern smoothness parameter (`OneHalf`, `ThreeHalves`, or `FiveHalves`).
    template <bool Accurate>
    inline void matern_s2_simd_f64(double* buf, std::size_t len, double scale_sq, MaternNu nu) noexcept
    {
        std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (k + 8U <= len)
        {
            const __m512d vzero = _mm512_setzero_pd();
            const __m512d vc = _mm512_set1_pd(scale_sq);
            const __m512d vone = _mm512_set1_pd(1.0);
            const __m512d vinv3 = _mm512_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu =
                        _mm512_sqrt_pd(_mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(buf + k)), vc));
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve =
                        Accurate ? accurate_exp_nonpos_avx512_f64(neg_u) : fast_exp_nonpos_avx512_f64(neg_u);
                    _mm512_storeu_pd(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu =
                        _mm512_sqrt_pd(_mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(buf + k)), vc));
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve =
                        Accurate ? accurate_exp_nonpos_avx512_f64(neg_u) : fast_exp_nonpos_avx512_f64(neg_u);
                    const __mmask8 mask_nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                    _mm512_storeu_pd(buf + k, _mm512_maskz_mul_pd(mask_nz, _mm512_add_pd(vone, vu), ve));
                }
            }
            else
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu2 = _mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(buf + k)), vc);
                    const __m512d vu = _mm512_sqrt_pd(vu2);
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve =
                        Accurate ? accurate_exp_nonpos_avx512_f64(neg_u) : fast_exp_nonpos_avx512_f64(neg_u);
                    const __mmask8 mask_nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                    const __m512d vpoly = simd_fmadd_pd(vu2, vinv3, _mm512_add_pd(vone, vu));
                    _mm512_storeu_pd(buf + k, _mm512_maskz_mul_pd(mask_nz, vpoly, ve));
                }
            }
        }
#endif
#ifdef __AVX2__
        if (k + 4U <= len)
        {
            const __m256d vzero = _mm256_setzero_pd();
            const __m256d vc = _mm256_set1_pd(scale_sq);
            const __m256d vone = _mm256_set1_pd(1.0);
            const __m256d vinv3 = _mm256_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    _mm256_storeu_pd(buf + k, ve0);
                    _mm256_storeu_pd(buf + k + 4U, ve1);
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc));
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = Accurate ? accurate_exp_nonpos_avx2_f64(neg_u) : fast_exp_nonpos_avx2_f64(neg_u);
                    _mm256_storeu_pd(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    const __m256d nz0 = _mm256_cmp_pd(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256d nz1 = _mm256_cmp_pd(ve1, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_pd(buf + k, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu0), ve0), nz0));
                    _mm256_storeu_pd(buf + k + 4U, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu1), ve1), nz1));
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc));
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = Accurate ? accurate_exp_nonpos_avx2_f64(neg_u) : fast_exp_nonpos_avx2_f64(neg_u);
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_pd(buf + k, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    }
                    const __m256d nz0 = _mm256_cmp_pd(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256d nz1 = _mm256_cmp_pd(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256d poly0 = simd_fmadd_pd(_mm256_mul_pd(vu0, vu0), vinv3, _mm256_add_pd(vone, vu0));
                    const __m256d poly1 = simd_fmadd_pd(_mm256_mul_pd(vu1, vu1), vinv3, _mm256_add_pd(vone, vu1));
                    _mm256_storeu_pd(buf + k, _mm256_and_pd(_mm256_mul_pd(poly0, ve0), nz0));
                    _mm256_storeu_pd(buf + k + 4U, _mm256_and_pd(_mm256_mul_pd(poly1, ve1), nz1));
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu2 = _mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(buf + k)), vc);
                    const __m256d vu = _mm256_sqrt_pd(vu2);
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = Accurate ? accurate_exp_nonpos_avx2_f64(neg_u) : fast_exp_nonpos_avx2_f64(neg_u);
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    const __m256d vpoly = simd_fmadd_pd(vu2, vinv3, _mm256_add_pd(vone, vu));
                    _mm256_storeu_pd(buf + k, _mm256_and_pd(_mm256_mul_pd(vpoly, ve), nz));
                }
            }
        }
#endif
#if defined(_M_X64) || defined(__x86_64__)
        if (k + 2U <= len)
        {
            const __m128d vzero = _mm_setzero_pd();
            const __m128d vc = _mm_set1_pd(scale_sq);
            const __m128d vone = _mm_set1_pd(1.0);
            const __m128d vinv3 = _mm_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu = _mm_sqrt_pd(_mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(buf + k)), vc));
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = Accurate ? accurate_exp_nonpos_sse2_f64(neg_u) : fast_exp_nonpos_sse2_f64(neg_u);
                    _mm_storeu_pd(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu = _mm_sqrt_pd(_mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(buf + k)), vc));
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = Accurate ? accurate_exp_nonpos_sse2_f64(neg_u) : fast_exp_nonpos_sse2_f64(neg_u);
                    const __m128d nz = _mm_cmpneq_pd(ve, vzero);
                    _mm_storeu_pd(buf + k, _mm_and_pd(_mm_mul_pd(_mm_add_pd(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu2 = _mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(buf + k)), vc);
                    const __m128d vu = _mm_sqrt_pd(vu2);
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = Accurate ? accurate_exp_nonpos_sse2_f64(neg_u) : fast_exp_nonpos_sse2_f64(neg_u);
                    const __m128d nz = _mm_cmpneq_pd(ve, vzero);
                    const __m128d vpoly = _mm_add_pd(_mm_add_pd(vone, vu), _mm_mul_pd(vu2, vinv3));
                    _mm_storeu_pd(buf + k, _mm_and_pd(_mm_mul_pd(vpoly, ve), nz));
                }
            }
        }
#endif
        for (; k < len; ++k)
        {
            const double raw = buf[k] < 0.0 ? 0.0 : buf[k];
            const double u2 = raw * scale_sq;
            const double u = std::sqrt(u2);
            const double e = Accurate ? accurate_exp_f64(-u) : fast_exp_f64(-u);
            if (nu == MaternNu::OneHalf)
            {
                buf[k] = e;
            }
            else if (e == 0.0)
            {
                buf[k] = 0.0;
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                buf[k] = (1.0 + u) * e;
            }
            else
            {
                buf[k] = (1.0 + u + (u2 / 3.0)) * e;
            }
        }
    }

    /// @brief Evaluates radial Matern correlation `k(u)` over a squared-distance slice in binary32.
    /// @details Fuses hardware `sqrt`, 2x-unrolled SIMD `exp(-u)`, and polynomial multiplication in registers.
    /// @tparam Accurate True for `<0.55 ULP` `KernelExp::Accurate`, false for 1-2 ULP `FastApprox`.
    /// @param[in,out] buf Buffer containing non-negative `s^2` entries overwritten with Matern kernel values.
    /// @param[in] len Number of contiguous elements in `buf`.
    /// @param[in] scale_sq Positive Matern factor `2 * nu` (`1`, `3`, or `5`).
    /// @param[in] nu Matern smoothness parameter (`OneHalf`, `ThreeHalves`, or `FiveHalves`).
    template <bool Accurate>
    inline void matern_s2_simd_f32(float* buf, std::size_t len, float scale_sq, MaternNu nu) noexcept
    {
        std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (k + 16U <= len)
        {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vc = _mm512_set1_ps(scale_sq);
            const __m512 vone = _mm512_set1_ps(1.0F);
            const __m512 vinv3 = _mm512_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu = _mm512_sqrt_ps(_mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(buf + k)), vc));
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve =
                        Accurate ? accurate_exp_nonpos_avx512_f32(neg_u) : fast_exp_nonpos_avx512_f32(neg_u);
                    _mm512_storeu_ps(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu = _mm512_sqrt_ps(_mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(buf + k)), vc));
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve =
                        Accurate ? accurate_exp_nonpos_avx512_f32(neg_u) : fast_exp_nonpos_avx512_f32(neg_u);
                    const __mmask16 mask_nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                    _mm512_storeu_ps(buf + k, _mm512_maskz_mul_ps(mask_nz, _mm512_add_ps(vone, vu), ve));
                }
            }
            else
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu2 = _mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(buf + k)), vc);
                    const __m512 vu = _mm512_sqrt_ps(vu2);
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve =
                        Accurate ? accurate_exp_nonpos_avx512_f32(neg_u) : fast_exp_nonpos_avx512_f32(neg_u);
                    const __mmask16 mask_nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                    const __m512 vpoly = simd_fmadd_ps(vu2, vinv3, _mm512_add_ps(vone, vu));
                    _mm512_storeu_ps(buf + k, _mm512_maskz_mul_ps(mask_nz, vpoly, ve));
                }
            }
        }
#endif
#ifdef __AVX2__
        if (k + 8U <= len)
        {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vc = _mm256_set1_ps(scale_sq);
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 vinv3 = _mm256_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    _mm256_storeu_ps(buf + k, ve0);
                    _mm256_storeu_ps(buf + k + 8U, ve1);
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc));
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = Accurate ? accurate_exp_nonpos_avx2_f32(neg_u) : fast_exp_nonpos_avx2_f32(neg_u);
                    _mm256_storeu_ps(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    const __m256 nz0 = _mm256_cmp_ps(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256 nz1 = _mm256_cmp_ps(ve1, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_ps(buf + k, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu0), ve0), nz0));
                    _mm256_storeu_ps(buf + k + 8U, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu1), ve1), nz1));
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc));
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = Accurate ? accurate_exp_nonpos_avx2_f32(neg_u) : fast_exp_nonpos_avx2_f32(neg_u);
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_ps(buf + k, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    if constexpr (Accurate)
                    {
                        accurate_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    else
                    {
                        fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    }
                    const __m256 nz0 = _mm256_cmp_ps(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256 nz1 = _mm256_cmp_ps(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256 poly0 = simd_fmadd_ps(_mm256_mul_ps(vu0, vu0), vinv3, _mm256_add_ps(vone, vu0));
                    const __m256 poly1 = simd_fmadd_ps(_mm256_mul_ps(vu1, vu1), vinv3, _mm256_add_ps(vone, vu1));
                    _mm256_storeu_ps(buf + k, _mm256_and_ps(_mm256_mul_ps(poly0, ve0), nz0));
                    _mm256_storeu_ps(buf + k + 8U, _mm256_and_ps(_mm256_mul_ps(poly1, ve1), nz1));
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu2 = _mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(buf + k)), vc);
                    const __m256 vu = _mm256_sqrt_ps(vu2);
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = Accurate ? accurate_exp_nonpos_avx2_f32(neg_u) : fast_exp_nonpos_avx2_f32(neg_u);
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    const __m256 vpoly = simd_fmadd_ps(vu2, vinv3, _mm256_add_ps(vone, vu));
                    _mm256_storeu_ps(buf + k, _mm256_and_ps(_mm256_mul_ps(vpoly, ve), nz));
                }
            }
        }
#endif
#if defined(_M_X64) || defined(__x86_64__)
        if (k + 4U <= len)
        {
            const __m128 vzero = _mm_setzero_ps();
            const __m128 vc = _mm_set1_ps(scale_sq);
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128 vinv3 = _mm_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu = _mm_sqrt_ps(_mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(buf + k)), vc));
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = Accurate ? accurate_exp_nonpos_sse2_f32(neg_u) : fast_exp_nonpos_sse2_f32(neg_u);
                    _mm_storeu_ps(buf + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu = _mm_sqrt_ps(_mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(buf + k)), vc));
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = Accurate ? accurate_exp_nonpos_sse2_f32(neg_u) : fast_exp_nonpos_sse2_f32(neg_u);
                    const __m128 nz = _mm_cmpneq_ps(ve, vzero);
                    _mm_storeu_ps(buf + k, _mm_and_ps(_mm_mul_ps(_mm_add_ps(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu2 = _mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(buf + k)), vc);
                    const __m128 vu = _mm_sqrt_ps(vu2);
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = Accurate ? accurate_exp_nonpos_sse2_f32(neg_u) : fast_exp_nonpos_sse2_f32(neg_u);
                    const __m128 nz = _mm_cmpneq_ps(ve, vzero);
                    const __m128 vpoly = _mm_add_ps(_mm_add_ps(vone, vu), _mm_mul_ps(vu2, vinv3));
                    _mm_storeu_ps(buf + k, _mm_and_ps(_mm_mul_ps(vpoly, ve), nz));
                }
            }
        }
#endif
        for (; k < len; ++k)
        {
            const float raw = buf[k] < 0.0F ? 0.0F : buf[k];
            const float u2 = raw * scale_sq;
            const float u = std::sqrt(u2);
            const float e = Accurate ? accurate_exp_f32(-u) : fast_exp_f32(-u);
            if (nu == MaternNu::OneHalf)
            {
                buf[k] = e;
            }
            else if (e == 0.0F)
            {
                buf[k] = 0.0F;
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                buf[k] = (1.0F + u) * e;
            }
            else
            {
                buf[k] = (1.0F + u + (u2 / 3.0F)) * e;
            }
        }
    }

    /// @brief Evaluates the radial Matern correlation `k(u)` over a squared-distance buffer `buf` in place.
    /// @details Overwrites `buf[k]` (containing `s^2 >= 0`) with Matern `nu` evaluated at `u = sqrt(scale_sq * s^2)`,
    /// using fused SIMD vector paths under both `<0.55 ULP` `Accurate` and 1-2 ULP `FastApprox`.
    /// @tparam T Storage floating-point scalar type (`double` or `float`).
    /// @param[in,out] buf Buffer containing non-negative `s^2` entries overwritten with Matern kernel values.
    /// @param[in] len Number of contiguous elements in `buf`.
    /// @param[in] scale_sq Positive Matern factor `2 * nu` (`1`, `3`, or `5`).
    /// @param[in] nu Matern smoothness parameter (`OneHalf`, `ThreeHalves`, or `FiveHalves`).
    /// @param[in] exp_mode Exponential evaluation backend (`Accurate` or `FastApprox`).
    template <KernelScalarConcept T>
    inline void matern_s2_in_place(T* buf, std::size_t len, T scale_sq, MaternNu nu, KernelExp exp_mode) noexcept
    {
        if (exp_mode == KernelExp::Accurate)
        {
            if constexpr (std::same_as<T, double>)
            {
                matern_s2_simd_f64<true>(buf, len, scale_sq, nu);
            }
            else
            {
                matern_s2_simd_f32<true>(buf, len, scale_sq, nu);
            }
            return;
        }
        if constexpr (std::same_as<T, double>)
        {
            matern_s2_simd_f64<false>(buf, len, scale_sq, nu);
        }
        else
        {
            matern_s2_simd_f32<false>(buf, len, scale_sq, nu);
        }
    }

}  // namespace cxxgpr::detail
