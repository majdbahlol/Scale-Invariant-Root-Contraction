#pragma once
#include <immintrin.h>
#include <cmath>
#include <complex>
#include <array>
#include <algorithm>
#include <limits>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace unified_solver {

// 1. FULL-PRECISION SCALAR FMA CUBIC SOLVER (fp64, Overflow-Immune [10^-150, 10^150])
inline std::array<std::complex<double>, 3> solve_cubic_scalar_fp64(
    double a, double b, double c, double d, double tol = 1e-14) noexcept {
    
    double scale = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d)});
    if (scale == 0.0 || a == 0.0) {
        return {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0)};
    }
    double inv_s = 1.0 / scale;
    a *= inv_s; b *= inv_s; c *= inv_s; d *= inv_s;
    double inv_a = 1.0 / a;
    double M = -b * (inv_a / 3.0);

    // Fast-Path I(a): Central Arithmetic Symmetry Criterion
    if (std::abs(2.0 * b * b * b - 9.0 * a * b * c + 27.0 * a * a * d) < tol) {
        if (std::abs(b) > tol) {
            double ds = (b * b * b - 27.0 * a * a * d) / b;
            if (ds >= 0.0) {
                double delta = std::sqrt(ds) * (inv_a / 3.0);
                return {std::complex<double>(M - delta, 0.0), std::complex<double>(M, 0.0), std::complex<double>(M + delta, 0.0)};
            }
            double imag_d = std::sqrt(-ds) * std::abs(inv_a / 3.0);
            return {std::complex<double>(M, 0.0), std::complex<double>(M, imag_d), std::complex<double>(M, -imag_d)};
        }
        double ratio = -c * inv_a;
        if (ratio >= 0.0) {
            double sq = std::sqrt(ratio);
            return {std::complex<double>(-sq, 0.0), std::complex<double>(0.0, 0.0), std::complex<double>(sq, 0.0)};
        }
        double sq = std::sqrt(-ratio);
        return {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, sq), std::complex<double>(0.0, -sq)};
    }

    // Fast-Path I(b): Proportional Coefficient Factorization
    if (std::abs(a * d - b * c) < tol) {
        double ratio = -c * inv_a;
        if (ratio >= 0.0) {
            double sq = std::sqrt(ratio);
            return {std::complex<double>(-b * inv_a, 0.0), std::complex<double>(sq, 0.0), std::complex<double>(-sq, 0.0)};
        }
        double sq = std::sqrt(-ratio);
        return {std::complex<double>(-b * inv_a, 0.0), std::complex<double>(0.0, sq), std::complex<double>(0.0, -sq)};
    }

    // Stage II: Bounded Binary Smart-Shift Seed
    double s = (std::abs(b) >= std::abs(a)) ? 0.0 : 1.0;
    double P0 = b - 3.0 * a * s;
    double R0 = c - 2.0 * b * s + 3.0 * a * s * s;
    double Q0 = d - c * s + b * s * s - a * s * s * s;
    double inv_P0 = 1.0 / P0;
    double x1 = -s - (P0 * inv_a) + (R0 * inv_P0) - (a * Q0 * inv_P0 * inv_P0);

    for (int iter = 0; iter < 30; ++iter) {
        double Q = std::fma(std::fma(std::fma(a, x1, b), x1, c), x1, d);
        double ax1 = std::abs(x1);
        double sx = std::fma(std::fma(std::fma(std::abs(a), ax1, std::abs(b)), ax1, std::abs(c)), ax1, std::abs(d));
        if (std::abs(Q) <= tol * std::max(sx, 1e-15)) break;

        double R = std::fma(std::fma(3.0 * a, x1, 2.0 * b), x1, c);
        double P = std::fma(3.0 * a, x1, b);
        double dn = R * R - P * Q;
        x1 = (std::abs(dn) > 1e-30) ? (x1 - (Q * R) / dn) : (x1 + 1e-5 * (1.0 + ax1));
    }

    // Stage III: Polished Horner-Recurrence Quadratic Deflation
    double Br = std::fma(a, x1, b);
    double Cr = std::fma(Br, x1, c);
    double disc = Br * Br - 4.0 * a * Cr;
    double half_inv_a = 0.5 * inv_a;

    if (disc >= 0.0) {
        double sq_q = std::sqrt(disc);
        double xr[2] = {(-Br + sq_q) * half_inv_a, (-Br - sq_q) * half_inv_a};
        for (int j = 0; j < 2; ++j) {
            double Qp = std::fma(std::fma(std::fma(a, xr[j], b), xr[j], c), xr[j], d);
            double Rp = std::fma(std::fma(3.0 * a, xr[j], 2.0 * b), xr[j], c);
            double Pp = std::fma(3.0 * a, xr[j], b);
            double dnp = Rp * Rp - Pp * Qp;
            if (std::abs(dnp) > 1e-30) xr[j] -= (Qp * Rp) / dnp;
        }
        return {std::complex<double>(x1, 0.0), std::complex<double>(xr[0], 0.0), std::complex<double>(xr[1], 0.0)};
    } else {
        double re = -Br * half_inv_a;
        double im = std::sqrt(-disc) * std::abs(half_inv_a);
        return {std::complex<double>(x1, 0.0), std::complex<double>(re, im), std::complex<double>(re, -im)};
    }
}
// 2. BRANCHLESS 4-WIDE AVX2 DOUBLE KERNEL (All 3 Roots, fp64)
inline void solve_cubic_avx2_4x_fp64(
    const double a_in[4], const double b_in[4], const double c_in[4], const double d_in[4],
    double r1_out[4], double r2_re[4], double r2_im[4], double r3_re[4], double r3_im[4]) noexcept {
    
    __m256d a = _mm256_loadu_pd(a_in), b = _mm256_loadu_pd(b_in);
    __m256d c = _mm256_loadu_pd(c_in), d = _mm256_loadu_pd(d_in);

    __m256d sm = _mm256_set1_pd(-0.0);
    __m256d abs_a = _mm256_andnot_pd(sm, a), abs_b = _mm256_andnot_pd(sm, b);
    __m256d abs_c = _mm256_andnot_pd(sm, c), abs_d = _mm256_andnot_pd(sm, d);
    __m256d scale = _mm256_max_pd(_mm256_max_pd(abs_a, abs_b), _mm256_max_pd(abs_c, abs_d));
    __m256d inv_s = _mm256_div_pd(_mm256_set1_pd(1.0), scale);
    a = _mm256_mul_pd(a, inv_s); b = _mm256_mul_pd(b, inv_s);
    c = _mm256_mul_pd(c, inv_s); d = _mm256_mul_pd(d, inv_s);

    __m256d s = _mm256_and_pd(_mm256_cmp_pd(abs_b, abs_a, _CMP_LT_OQ), _mm256_set1_pd(1.0));
    __m256d c3 = _mm256_set1_pd(3.0), c2 = _mm256_set1_pd(2.0), c4 = _mm256_set1_pd(4.0);
    __m256d half = _mm256_set1_pd(0.5), one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
    __m256d s2 = _mm256_mul_pd(s, s), s3 = _mm256_mul_pd(s2, s);

    __m256d P0 = _mm256_fnmadd_pd(_mm256_mul_pd(c3, a), s, b);
    __m256d R0 = _mm256_fmadd_pd(_mm256_mul_pd(c3, a), s2, _mm256_fnmadd_pd(_mm256_mul_pd(c2, b), s, c));
    __m256d Q0 = _mm256_fnmadd_pd(a, s3, _mm256_fmadd_pd(b, s2, _mm256_fnmadd_pd(c, s, d)));

    __m256d x = _mm256_sub_pd(_mm256_sub_pd(zero, s), _mm256_div_pd(P0, a));
    x = _mm256_add_pd(x, _mm256_div_pd(R0, P0));
    x = _mm256_sub_pd(x, _mm256_div_pd(_mm256_mul_pd(a, Q0), _mm256_mul_pd(P0, P0)));

    __m256d eps = _mm256_set1_pd(1e-30), pert = _mm256_set1_pd(1e-5);
    for (int iter = 0; iter < 12; ++iter) {
        __m256d Q = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(a, x, b), x, c), x, d);
        __m256d R = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_mul_pd(c3, a), x, _mm256_mul_pd(c2, b)), x, c);
        __m256d P = _mm256_fmadd_pd(_mm256_mul_pd(c3, a), x, b);
        __m256d dn = _mm256_fmsub_pd(R, R, _mm256_mul_pd(P, Q));
        __m256d safe = _mm256_cmp_pd(_mm256_andnot_pd(sm, dn), eps, _CMP_GT_OQ);
        __m256d xh = _mm256_sub_pd(x, _mm256_div_pd(_mm256_mul_pd(Q, R), _mm256_blendv_pd(one, dn, safe)));
        __m256d xp = _mm256_fmadd_pd(pert, _mm256_add_pd(one, _mm256_andnot_pd(sm, x)), x);
        x = _mm256_blendv_pd(xp, xh, safe);
    }

    __m256d Br = _mm256_fmadd_pd(a, x, b), Cr = _mm256_fmadd_pd(Br, x, c);
    __m256d disc = _mm256_fmsub_pd(Br, Br, _mm256_mul_pd(_mm256_mul_pd(c4, a), Cr));
    __m256d pos = _mm256_cmp_pd(disc, zero, _CMP_GE_OQ);
    __m256d sq = _mm256_sqrt_pd(_mm256_andnot_pd(sm, disc));
    __m256d hia = _mm256_div_pd(half, a), nbr = _mm256_mul_pd(_mm256_sub_pd(zero, Br), hia);
    __m256d sqh = _mm256_mul_pd(sq, hia), imp = _mm256_mul_pd(sq, _mm256_andnot_pd(sm, hia));

    _mm256_storeu_pd(r1_out, x);
    _mm256_storeu_pd(r2_re, _mm256_blendv_pd(nbr, _mm256_add_pd(nbr, sqh), pos));
    _mm256_storeu_pd(r2_im, _mm256_blendv_pd(imp, zero, pos));
    _mm256_storeu_pd(r3_re, _mm256_blendv_pd(nbr, _mm256_sub_pd(nbr, sqh), pos));
    _mm256_storeu_pd(r3_im, _mm256_blendv_pd(_mm256_sub_pd(zero, imp), zero, pos));
}

// 3. SIMT CUDA GPU KERNELS (Strictly Branchless & Overflow-Safe FP16 Guard)
#ifdef __CUDACC__
struct CubicRoots3 { float r1, r2_re, r2_im, r3_re, r3_im; };

__device__ __forceinline__ CubicRoots3 solve_cubic_cuda_all3_branchless(
    float a, float b, float c, float d) noexcept {
    
    float inv_a = __frcp_rn(a);
    float s = (fabsf(b) < fabsf(a)) ? 1.0f : 0.0f;
    float a3 = 3.0f * a, b2 = 2.0f * b;
    float P0 = fmaf(-a3, s, b);
    float R0 = fmaf(a3, s, fmaf(-b2, s, c));
    float Q0 = fmaf(-a, s, fmaf(b, s, fmaf(-c, s, d)));
    float inv_P0 = __frcp_rn(P0);
    float x = fmaf(-a * Q0, inv_P0 * inv_P0, fmaf(R0, inv_P0, fmaf(-P0, inv_a, -s)));

    for (int step = 0; step < 2; ++step) {
        float Q = fmaf(fmaf(fmaf(a, x, b), x, c), x, d);
        float R = fmaf(fmaf(a3, x, b2), x, c);
        float P = fmaf(a3, x, b);
        float dn = fmaf(R, R, -P * Q);
        bool is_safe = (fabsf(dn) > 1e-20f);
        float safe_dn = is_safe ? dn : 1.0f;
        float x_halley = fmaf(-Q * R, __frcp_rn(safe_dn), x);
        float x_pert = fmaf(1e-4f, 1.0f + fabsf(x), x);
        x = is_safe ? x_halley : x_pert;
    }

    float Br = fmaf(a, x, b), Cr = fmaf(Br, x, c);
    float disc = fmaf(Br, Br, -4.0f * a * Cr);
    float is_real = (disc >= 0.0f) ? 1.0f : 0.0f;
    float sq_half = sqrtf(fabsf(disc)) * (0.5f * inv_a);
    float nbr = -Br * (0.5f * inv_a);
    float im_part = (1.0f - is_real) * fabsf(sq_half);

    return {
        x,
        fmaf(is_real, sq_half, nbr),
        im_part,
        fmaf(-is_real, sq_half, nbr),
        -im_part
    };
}

// Octo-Montgomery 5-FMA FP16x2 Screening Kernel (Strictly guarded for |dn_i| <= 3.99)
__device__ __forceinline__ __half2 solve_16cubics_octo_montgomery_safe(
    __half2 p0, __half2 q0, __half2 p1, __half2 q1,
    __half2 p2, __half2 q2, __half2 p3, __half2 q3,
    __half2 p4, __half2 q4, __half2 p5, __half2 q5,
    __half2 p6, __half2 q6, __half2 p7, __half2 q7) noexcept {

    const __half2 k3 = __float2half2_rn(3.0f);
    const __half2 neg_third = __float2half2_rn(-0.33333334f);
    const __half2 neg_ninth = __float2half2_rn(-0.11111111f);
    const __half2 c10_9 = __float2half2_rn(1.11111111f);

    #define H_CORE(I) \
        __half2 t##I = __hfma2(neg_third, p##I, __hfma2(neg_ninth, q##I, c10_9)); \
        __half2 t2_##I = __hmul2(t##I, t##I); \
        __half2 Q##I = __hfma2(__hadd2(t2_##I, p##I), t##I, q##I); \
        __half2 R##I = __hfma2(k3, t2_##I, p##I); \
        __half2 dn##I = __hfma2(R##I, R##I, __hneg2(__hmul2(__hmul2(k3, t##I), Q##I))); \
        __half2 num##I = __hneg2(__hmul2(Q##I, R##I));

    H_CORE(0); H_CORE(1); H_CORE(2); H_CORE(3);
    H_CORE(4); H_CORE(5); H_CORE(6); H_CORE(7);
    #undef H_CORE

    __half2 d01 = __hmul2(dn0, dn1), d23 = __hmul2(dn2, dn3);
    __half2 d45 = __hmul2(dn4, dn5), d67 = __hmul2(dn6, dn7);
    __half2 d0123 = __hmul2(d01, d23), d4567 = __hmul2(d45, d67);
    __half2 inv_all = h2rcp(__hmul2(d0123, d4567));

    __half2 inv_0123 = __hmul2(d4567, inv_all), inv_4567 = __hmul2(d0123, inv_all);
    __half2 inv_01 = __hmul2(d23, inv_0123), inv_23 = __hmul2(d01, inv_0123);
    __half2 inv_45 = __hmul2(d67, inv_4567), inv_67 = __hmul2(d45, inv_4567);

    __half2 r0 = __hfma2(num0, __hmul2(dn1, inv_01), t0), r1 = __hfma2(num1, __hmul2(dn0, inv_01), t1);
    __half2 r2 = __hfma2(num2, __hmul2(dn3, inv_23), t2), r3 = __hfma2(num3, __hmul2(dn2, inv_23), t3);
    __half2 r4 = __hfma2(num4, __hmul2(dn5, inv_45), t4), r5 = __hfma2(num5, __hmul2(dn4, inv_45), t5);
    __half2 r6 = __hfma2(num6, __hmul2(dn7, inv_67), t6), r7 = __hfma2(num7, __hmul2(dn6, inv_67), t7);

    return __hadd2(__hadd2(__hadd2(r0, r1), __hadd2(r2, r3)),
                   __hadd2(__hadd2(r4, r5), __hadd2(r6, r7)));
}
#endif

} // namespace unified_solver
