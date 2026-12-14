/*
 * CrossJIT v4 Portable Explicit SIMD Block-Vectorized Execution Engine.
 *
 * Design:
 *  1. L1-tiled Node-Outer, Vector-Inner SIMD engine (TILE = 32 elements) for
 *     arbitrary 1-to-12-node DAGs using macro-templated NEON/AVX2 kernels.
 *  2. Unified N-D row driver (cj_dispatch_nd_iterate_rows) for contiguous and strided
 *     outputs (STORE_SUBSCR fusion).
 *  3. Strict IEEE-754 semantics: FP_CONTRACT OFF (set in jit_kernel.c),
 *     exact NumPy NaN-preserving minimum/maximum, hardware FPE checked by caller.
 */
#ifndef CROSSJIT_RUNTIME_CJ_SIMD_H
#define CROSSJIT_RUNTIME_CJ_SIMD_H

#include <stddef.h>
#include <stdint.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#include <math.h>
#include "cj_ir.h"
#include "cj_dispatch.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#define CJ_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__)
#define CJ_SIMD_AVX2 1
#include <immintrin.h>
#endif

#define CJ_SIMD_TILE 32

static inline double
cj_simd_scalar_min_f64(double a, double b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == 0.0 && b == 0.0) return signbit(a) ? a : b;
    return a < b ? a : b;
}

static inline double
cj_simd_scalar_max_f64(double a, double b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == 0.0 && b == 0.0) return signbit(a) ? b : a;
    return a > b ? a : b;
}

static inline float
cj_simd_scalar_min_f32(float a, float b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == 0.0f && b == 0.0f) return signbit(a) ? a : b;
    return a < b ? a : b;
}

static inline float
cj_simd_scalar_max_f32(float a, float b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == 0.0f && b == 0.0f) return signbit(a) ? b : a;
    return a > b ? a : b;
}

/* =========================================================================
 * Macro-templated NEON / AVX2 Tile Kernels (float64 & float32)
 * ========================================================================= */
#if defined(CJ_SIMD_NEON)

static inline float64x2_t
cj_neon_min_f64(float64x2_t a, float64x2_t b)
{
    return vminq_f64(a, b);
}

static inline float64x2_t
cj_neon_max_f64(float64x2_t a, float64x2_t b)
{
    return vmaxq_f64(a, b);
}

static inline float32x4_t
cj_neon_min_f32(float32x4_t a, float32x4_t b)
{
    return vminq_f32(a, b);
}

static inline float32x4_t
cj_neon_max_f32(float32x4_t a, float32x4_t b)
{
    return vmaxq_f32(a, b);
}

#define CJ_DEFINE_SIMD_TILE_OP(NAME, CT, VT, LANES, VLD, VST, VDUP,           \
                               VADD, VSUB, VMUL, VDIV, VNEG, VSQRT, VABS,     \
                               VMIN, VMAX, SMIN, SMAX, SSQRT, SABS,           \
                               SEXP, STANH)                                   \
static inline int                                                             \
NAME(uint8_t op, const CT *restrict lp, int l_scalar,                         \
     const CT *restrict rp, int r_scalar,                                     \
     CT *restrict op_out, intptr_t count)                                     \
{                                                                             \
    intptr_t k = 0;                                                           \
    if (!l_scalar && !r_scalar) {                                             \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VADD(VLD(lp + k),             VLD(rp + k))); \
                    VST(op_out + k + LANES,     VADD(VLD(lp + k + LANES),     VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VADD(VLD(lp + k + 2 * LANES), VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VADD(VLD(lp + k + 3 * LANES), VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] + rp[k];             \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VSUB(VLD(lp + k),             VLD(rp + k))); \
                    VST(op_out + k + LANES,     VSUB(VLD(lp + k + LANES),     VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VSUB(VLD(lp + k + 2 * LANES), VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VSUB(VLD(lp + k + 3 * LANES), VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] - rp[k];             \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VMUL(VLD(lp + k),             VLD(rp + k))); \
                    VST(op_out + k + LANES,     VMUL(VLD(lp + k + LANES),     VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VMUL(VLD(lp + k + 2 * LANES), VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VMUL(VLD(lp + k + 3 * LANES), VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] * rp[k];             \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VDIV(VLD(lp + k),             VLD(rp + k))); \
                    VST(op_out + k + LANES,     VDIV(VLD(lp + k + LANES),     VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VDIV(VLD(lp + k + 2 * LANES), VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VDIV(VLD(lp + k + 3 * LANES), VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] / rp[k];             \
                return 1;                                                     \
            case CJ_OP_NEGATIVE:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VNEG(VLD(lp + k)));           \
                    VST(op_out + k + LANES,     VNEG(VLD(lp + k + LANES)));   \
                    VST(op_out + k + 2 * LANES, VNEG(VLD(lp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VNEG(VLD(lp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VNEG(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = -lp[k];                    \
                return 1;                                                     \
            case CJ_OP_SQRT:                                                  \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VSQRT(VLD(lp + k)));          \
                    VST(op_out + k + LANES,     VSQRT(VLD(lp + k + LANES)));  \
                    VST(op_out + k + 2 * LANES, VSQRT(VLD(lp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VSQRT(VLD(lp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSQRT(VLD(lp + k)));                      \
                for (; k < count; k++) op_out[k] = SSQRT(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_SQUARE:                                                \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VT v0 = VLD(lp + k), v1 = VLD(lp + k + LANES);            \
                    VT v2 = VLD(lp + k + 2 * LANES), v3 = VLD(lp + k + 3 * LANES); \
                    VST(op_out + k,             VMUL(v0, v0));                \
                    VST(op_out + k + LANES,     VMUL(v1, v1));                \
                    VST(op_out + k + 2 * LANES, VMUL(v2, v2));                \
                    VST(op_out + k + 3 * LANES, VMUL(v3, v3));                \
                }                                                             \
                for (; k + LANES <= count; k += LANES) {                      \
                    VT v0 = VLD(lp + k); VST(op_out + k, VMUL(v0, v0));       \
                }                                                             \
                for (; k < count; k++) op_out[k] = lp[k] * lp[k];             \
                return 1;                                                     \
            case CJ_OP_ABS:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VABS(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = SABS(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_EXP:                                                   \
                for (; k < count; k++) op_out[k] = SEXP(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_TANH:                                                  \
                for (; k < count; k++) op_out[k] = STANH(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = SMIN(lp[k], rp[k]);        \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = SMAX(lp[k], rp[k]);        \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    if (l_scalar && !r_scalar) {                                              \
        CT ls = lp[0];                                                        \
        VT lv = VDUP(ls);                                                     \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VADD(lv, VLD(rp + k)));       \
                    VST(op_out + k + LANES,     VADD(lv, VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VADD(lv, VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VADD(lv, VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls + rp[k];                \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VSUB(lv, VLD(rp + k)));       \
                    VST(op_out + k + LANES,     VSUB(lv, VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VSUB(lv, VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VSUB(lv, VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls - rp[k];                \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VMUL(lv, VLD(rp + k)));       \
                    VST(op_out + k + LANES,     VMUL(lv, VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VMUL(lv, VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VMUL(lv, VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls * rp[k];                \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VDIV(lv, VLD(rp + k)));       \
                    VST(op_out + k + LANES,     VDIV(lv, VLD(rp + k + LANES))); \
                    VST(op_out + k + 2 * LANES, VDIV(lv, VLD(rp + k + 2 * LANES))); \
                    VST(op_out + k + 3 * LANES, VDIV(lv, VLD(rp + k + 3 * LANES))); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls / rp[k];                \
                return 1;                                                     \
            case CJ_OP_NEGATIVE: {                                            \
                VT nv = VNEG(lv);                                             \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, nv);   \
                for (; k < count; k++) op_out[k] = -ls;                       \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_SQRT: {                                                \
                CT sv = SSQRT(ls);                                            \
                VT v = VDUP(sv);                                              \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, v);    \
                for (; k < count; k++) op_out[k] = sv;                        \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_SQUARE: {                                              \
                CT sv = ls * ls; VT v = VDUP(sv);                             \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, v);    \
                for (; k < count; k++) op_out[k] = sv;                        \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_ABS: {                                                 \
                CT sv = SABS(ls); VT v = VDUP(sv);                            \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, v);    \
                for (; k < count; k++) op_out[k] = sv;                        \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_EXP: {                                                 \
                CT sv = SEXP(ls); VT v = VDUP(sv);                            \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, v);    \
                for (; k < count; k++) op_out[k] = sv;                        \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_TANH: {                                                \
                CT sv = STANH(ls); VT v = VDUP(sv);                           \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, v);    \
                for (; k < count; k++) op_out[k] = sv;                        \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = SMIN(ls, rp[k]);           \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = SMAX(ls, rp[k]);           \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    if (!l_scalar && r_scalar) {                                              \
        CT rs = rp[0];                                                        \
        VT rv = VDUP(rs);                                                     \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VADD(VLD(lp + k),             rv)); \
                    VST(op_out + k + LANES,     VADD(VLD(lp + k + LANES),     rv)); \
                    VST(op_out + k + 2 * LANES, VADD(VLD(lp + k + 2 * LANES), rv)); \
                    VST(op_out + k + 3 * LANES, VADD(VLD(lp + k + 3 * LANES), rv)); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] + rs;                \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VSUB(VLD(lp + k),             rv)); \
                    VST(op_out + k + LANES,     VSUB(VLD(lp + k + LANES),     rv)); \
                    VST(op_out + k + 2 * LANES, VSUB(VLD(lp + k + 2 * LANES), rv)); \
                    VST(op_out + k + 3 * LANES, VSUB(VLD(lp + k + 3 * LANES), rv)); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] - rs;                \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VMUL(VLD(lp + k),             rv)); \
                    VST(op_out + k + LANES,     VMUL(VLD(lp + k + LANES),     rv)); \
                    VST(op_out + k + 2 * LANES, VMUL(VLD(lp + k + 2 * LANES), rv)); \
                    VST(op_out + k + 3 * LANES, VMUL(VLD(lp + k + 3 * LANES), rv)); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] * rs;                \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + 4 * LANES <= count; k += 4 * LANES) {              \
                    VST(op_out + k,             VDIV(VLD(lp + k),             rv)); \
                    VST(op_out + k + LANES,     VDIV(VLD(lp + k + LANES),     rv)); \
                    VST(op_out + k + 2 * LANES, VDIV(VLD(lp + k + 2 * LANES), rv)); \
                    VST(op_out + k + 3 * LANES, VDIV(VLD(lp + k + 3 * LANES), rv)); \
                }                                                             \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] / rs;                \
                return 1;                                                     \
            case CJ_OP_NEGATIVE:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VNEG(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = -lp[k];                    \
                return 1;                                                     \
            case CJ_OP_SQRT:                                                  \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSQRT(VLD(lp + k)));                      \
                for (; k < count; k++) op_out[k] = SSQRT(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_SQUARE:                                                \
                for (; k + LANES <= count; k += LANES) {                      \
                    VT v0 = VLD(lp + k); VST(op_out + k, VMUL(v0, v0));       \
                }                                                             \
                for (; k < count; k++) op_out[k] = lp[k] * lp[k];             \
                return 1;                                                     \
            case CJ_OP_ABS:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VABS(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = SABS(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_EXP:                                                   \
                for (; k < count; k++) op_out[k] = SEXP(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_TANH:                                                  \
                for (; k < count; k++) op_out[k] = STANH(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = SMIN(lp[k], rs);           \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = SMAX(lp[k], rs);           \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    CT lv = lp[0], rv = rp[0], res;                                           \
    switch (op) {                                                             \
        case CJ_OP_ADD: res = lv + rv; break;                                 \
        case CJ_OP_SUBTRACT: res = lv - rv; break;                            \
        case CJ_OP_MULTIPLY: res = lv * rv; break;                            \
        case CJ_OP_TRUE_DIVIDE: res = lv / rv; break;                         \
        case CJ_OP_NEGATIVE: res = -lv; break;                                \
        case CJ_OP_SQRT: res = SSQRT(lv); break;                              \
        case CJ_OP_SQUARE: res = lv * lv; break;                              \
        case CJ_OP_ABS: res = SABS(lv); break;                                \
        case CJ_OP_EXP: res = SEXP(lv); break;                                \
        case CJ_OP_TANH: res = STANH(lv); break;                              \
        case CJ_OP_MINIMUM: res = SMIN(lv, rv); break;                        \
        case CJ_OP_MAXIMUM: res = SMAX(lv, rv); break;                        \
        default: return 0;                                                    \
    }                                                                         \
    VT v = VDUP(res);                                                         \
    for (; k + LANES <= count; k += LANES) VST(op_out + k, v);                \
    for (; k < count; k++) op_out[k] = res;                                   \
    return 1;                                                                 \
}

CJ_DEFINE_SIMD_TILE_OP(cj_simd_tile_op_f64, double, float64x2_t, 2,
                       vld1q_f64, vst1q_f64, vdupq_n_f64,
                       vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64, vnegq_f64,
                       vsqrtq_f64, vabsq_f64, cj_neon_min_f64, cj_neon_max_f64,
                       cj_simd_scalar_min_f64, cj_simd_scalar_max_f64,
                       sqrt, fabs, exp, tanh)

CJ_DEFINE_SIMD_TILE_OP(cj_simd_tile_op_f32, float, float32x4_t, 4,
                       vld1q_f32, vst1q_f32, vdupq_n_f32,
                       vaddq_f32, vsubq_f32, vmulq_f32, vdivq_f32, vnegq_f32,
                       vsqrtq_f32, vabsq_f32, cj_neon_min_f32, cj_neon_max_f32,
                       cj_simd_scalar_min_f32, cj_simd_scalar_max_f32,
                       sqrtf, fabsf, expf, tanhf)

#elif defined(CJ_SIMD_AVX2)

static inline __m256d
cj_avx2_neg_f64(__m256d a)
{
    return _mm256_xor_pd(a, _mm256_set1_pd(-0.0));
}

static inline __m256d
cj_avx2_min_f64(__m256d a, __m256d b)
{
    __m256d mask = _mm256_cmp_pd(a, b, _CMP_GT_OQ);
    return _mm256_blendv_pd(a, b, mask);
}

static inline __m256d
cj_avx2_max_f64(__m256d a, __m256d b)
{
    __m256d mask = _mm256_cmp_pd(a, b, _CMP_LT_OQ);
    return _mm256_blendv_pd(a, b, mask);
}

static inline __m256
cj_avx2_neg_f32(__m256 a)
{
    return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f));
}

static inline __m256
cj_avx2_min_f32(__m256 a, __m256 b)
{
    __m256 mask = _mm256_cmp_ps(a, b, _CMP_GT_OQ);
    return _mm256_blendv_ps(a, b, mask);
}

static inline __m256
cj_avx2_max_f32(__m256 a, __m256 b)
{
    __m256 mask = _mm256_cmp_ps(a, b, _CMP_LT_OQ);
    return _mm256_blendv_ps(a, b, mask);
}

static inline __m256d
cj_avx2_abs_f64(__m256d a)
{
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a);
}

static inline __m256
cj_avx2_abs_f32(__m256 a)
{
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a);
}

#define CJ_DEFINE_SIMD_TILE_OP(NAME, CT, VT, LANES, VLD, VST, VDUP,           \
                               VADD, VSUB, VMUL, VDIV, VNEG, VSQRT, VABS,     \
                               VMIN, VMAX, SMIN, SMAX, SSQRT, SABS,           \
                               SEXP, STANH)                                   \
static inline int                                                             \
NAME(uint8_t op, const CT *restrict lp, int l_scalar,                         \
     const CT *restrict rp, int r_scalar,                                     \
     CT *restrict op_out, intptr_t count)                                     \
{                                                                             \
    intptr_t k = 0;                                                           \
    if (!l_scalar && !r_scalar) {                                             \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] + rp[k];             \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] - rp[k];             \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] * rp[k];             \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = lp[k] / rp[k];             \
                return 1;                                                     \
            case CJ_OP_NEGATIVE:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VNEG(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = -lp[k];                    \
                return 1;                                                     \
            case CJ_OP_SQRT:                                                  \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSQRT(VLD(lp + k)));                      \
                for (; k < count; k++) op_out[k] = SSQRT(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_SQUARE:                                                \
                for (; k + LANES <= count; k += LANES) {                      \
                    VT v0 = VLD(lp + k); VST(op_out + k, VMUL(v0, v0));       \
                }                                                             \
                for (; k < count; k++) op_out[k] = lp[k] * lp[k];             \
                return 1;                                                     \
            case CJ_OP_ABS:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VABS(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = SABS(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_EXP:                                                   \
                for (; k < count; k++) op_out[k] = SEXP(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_TANH:                                                  \
                for (; k < count; k++) op_out[k] = STANH(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = SMIN(lp[k], rp[k]);        \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(VLD(lp + k), VLD(rp + k)));          \
                for (; k < count; k++) op_out[k] = SMAX(lp[k], rp[k]);        \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    if (l_scalar && !r_scalar) {                                              \
        CT ls = lp[0]; VT lv = VDUP(ls);                                      \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls + rp[k];                \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls - rp[k];                \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls * rp[k];                \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = ls / rp[k];                \
                return 1;                                                     \
            case CJ_OP_NEGATIVE: {                                            \
                VT nv = VNEG(lv);                                             \
                for (; k + LANES <= count; k += LANES) VST(op_out + k, nv);   \
                for (; k < count; k++) op_out[k] = -ls;                       \
                return 1;                                                     \
            }                                                                 \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = SMIN(ls, rp[k]);           \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(lv, VLD(rp + k)));                   \
                for (; k < count; k++) op_out[k] = SMAX(ls, rp[k]);           \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    if (!l_scalar && r_scalar) {                                              \
        CT rs = rp[0]; VT rv = VDUP(rs);                                      \
        switch (op) {                                                         \
            case CJ_OP_ADD:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VADD(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] + rs;                \
                return 1;                                                     \
            case CJ_OP_SUBTRACT:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSUB(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] - rs;                \
                return 1;                                                     \
            case CJ_OP_MULTIPLY:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMUL(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] * rs;                \
                return 1;                                                     \
            case CJ_OP_TRUE_DIVIDE:                                           \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VDIV(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = lp[k] / rs;                \
                return 1;                                                     \
            case CJ_OP_NEGATIVE:                                              \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VNEG(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = -lp[k];                    \
                return 1;                                                     \
            case CJ_OP_SQRT:                                                  \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VSQRT(VLD(lp + k)));                      \
                for (; k < count; k++) op_out[k] = SSQRT(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_SQUARE:                                                \
                for (; k + LANES <= count; k += LANES) {                      \
                    VT v0 = VLD(lp + k); VST(op_out + k, VMUL(v0, v0));       \
                }                                                             \
                for (; k < count; k++) op_out[k] = lp[k] * lp[k];             \
                return 1;                                                     \
            case CJ_OP_ABS:                                                   \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VABS(VLD(lp + k)));                       \
                for (; k < count; k++) op_out[k] = SABS(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_EXP:                                                   \
                for (; k < count; k++) op_out[k] = SEXP(lp[k]);               \
                return 1;                                                     \
            case CJ_OP_TANH:                                                  \
                for (; k < count; k++) op_out[k] = STANH(lp[k]);              \
                return 1;                                                     \
            case CJ_OP_MINIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMIN(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = SMIN(lp[k], rs);           \
                return 1;                                                     \
            case CJ_OP_MAXIMUM:                                               \
                for (; k + LANES <= count; k += LANES)                        \
                    VST(op_out + k, VMAX(VLD(lp + k), rv));                   \
                for (; k < count; k++) op_out[k] = SMAX(lp[k], rs);           \
                return 1;                                                     \
            default:                                                          \
                return 0;                                                     \
        }                                                                     \
    }                                                                         \
    CT lv = lp[0], rv = rp[0], res;                                           \
    switch (op) {                                                             \
        case CJ_OP_ADD: res = lv + rv; break;                                 \
        case CJ_OP_SUBTRACT: res = lv - rv; break;                            \
        case CJ_OP_MULTIPLY: res = lv * rv; break;                            \
        case CJ_OP_TRUE_DIVIDE: res = lv / rv; break;                         \
        case CJ_OP_NEGATIVE: res = -lv; break;                                \
        case CJ_OP_MINIMUM: res = SMIN(lv, rv); break;                        \
        case CJ_OP_MAXIMUM: res = SMAX(lv, rv); break;                        \
        default: return 0;                                                    \
    }                                                                         \
    VT v = VDUP(res);                                                         \
    for (; k + LANES <= count; k += LANES) VST(op_out + k, v);                \
    for (; k < count; k++) op_out[k] = res;                                   \
    return 1;                                                                 \
}

CJ_DEFINE_SIMD_TILE_OP(cj_simd_tile_op_f64, double, __m256d, 4,
                       _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd,
                       _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd,
                       cj_avx2_neg_f64, _mm256_sqrt_pd, cj_avx2_abs_f64,
                       cj_avx2_min_f64, cj_avx2_max_f64,
                       cj_simd_scalar_min_f64, cj_simd_scalar_max_f64,
                       sqrt, fabs, exp, tanh)

CJ_DEFINE_SIMD_TILE_OP(cj_simd_tile_op_f32, float, __m256, 8,
                       _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps,
                       _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_div_ps,
                       cj_avx2_neg_f32, _mm256_sqrt_ps, cj_avx2_abs_f32,
                       cj_avx2_min_f32, cj_avx2_max_f32,
                       cj_simd_scalar_min_f32, cj_simd_scalar_max_f32,
                       sqrtf, fabsf, expf, tanhf)

#else /* Portable scalar fallback */

#define CJ_DEFINE_SCALAR_TILE_OP(NAME, CT, SMIN, SMAX, SSQRT, SABS, SEXP, STANH) \
static inline int                                                             \
NAME(uint8_t op, const CT *restrict lp, int l_scalar,                         \
     const CT *restrict rp, int r_scalar,                                     \
     CT *restrict op_out, intptr_t count)                                     \
{                                                                             \
    for (intptr_t k = 0; k < count; k++) {                                    \
        CT a = l_scalar ? lp[0] : lp[k];                                      \
        CT b = r_scalar ? rp[0] : rp[k];                                      \
        switch (op) {                                                         \
            case CJ_OP_ADD: op_out[k] = a + b; break;                         \
            case CJ_OP_SUBTRACT: op_out[k] = a - b; break;                    \
            case CJ_OP_MULTIPLY: op_out[k] = a * b; break;                    \
            case CJ_OP_TRUE_DIVIDE: op_out[k] = a / b; break;                 \
            case CJ_OP_NEGATIVE: op_out[k] = -a; break;                       \
            case CJ_OP_SQRT: op_out[k] = SSQRT(a); break;                     \
            case CJ_OP_SQUARE: op_out[k] = a * a; break;                      \
            case CJ_OP_ABS: op_out[k] = SABS(a); break;                       \
            case CJ_OP_EXP: op_out[k] = SEXP(a); break;                       \
            case CJ_OP_TANH: op_out[k] = STANH(a); break;                     \
            case CJ_OP_MINIMUM: op_out[k] = SMIN(a, b); break;                \
            case CJ_OP_MAXIMUM: op_out[k] = SMAX(a, b); break;                \
            default: return 0;                                                \
        }                                                                     \
    }                                                                         \
    return 1;                                                                 \
}

CJ_DEFINE_SCALAR_TILE_OP(cj_simd_tile_op_f64, double,
                         cj_simd_scalar_min_f64, cj_simd_scalar_max_f64,
                         sqrt, fabs, exp, tanh)
CJ_DEFINE_SCALAR_TILE_OP(cj_simd_tile_op_f32, float,
                         cj_simd_scalar_min_f32, cj_simd_scalar_max_f32,
                         sqrtf, fabsf, expf, tanhf)

#endif

/* =========================================================================
 * Templated L1-Tiled Float Row Executor + Unified N-D Row Callbacks
 * ========================================================================= */
typedef struct {
    const CjKernelNode *nodes;
    uint8_t node_count;
    uint8_t input_count;
    uint8_t output_slot;
} CjSimdRowCtx;

#define CJ_DEFINE_FLOAT_ROW_EXECUTOR(SUFFIX, CT, TILE_OP)                     \
static int                                                                    \
cj_simd_row_##SUFFIX(                                                         \
    const CjKernelNode *nodes, uint8_t node_count,                 \
    uint8_t input_count, uint8_t output_slot,                                 \
    const void *const *inputs, const intptr_t *inner_strides,                 \
    CT *restrict out, intptr_t size)                                          \
{                                                                             \
    CT gather_buf[CJ_MAX_INPUTS][CJ_SIMD_TILE];                   \
    CT tmp_buf[CJ_MAX_NODES][CJ_SIMD_TILE];                       \
    uint8_t input_kind[CJ_MAX_INPUTS];                            \
    for (uint8_t in = 0; in < input_count; in++) {                            \
        if (inner_strides[in] == 0) input_kind[in] = 0;                       \
        else if (inner_strides[in] == (intptr_t)sizeof(CT)) input_kind[in] = 1; \
        else input_kind[in] = 2;                                              \
    }                                                                         \
    for (intptr_t base = 0; base < size; base += CJ_SIMD_TILE) {              \
        intptr_t count = (size - base) < CJ_SIMD_TILE ? (size - base) : CJ_SIMD_TILE; \
        const CT *ptrs[CJ_MAX_SLOTS];                             \
        uint8_t is_scalar[CJ_MAX_SLOTS] = {0};                    \
        for (uint8_t in = 0; in < input_count; in++) {                        \
            if (input_kind[in] == 0) {                                        \
                ptrs[in] = (const CT *)inputs[in];                            \
                is_scalar[in] = 1;                                            \
            }                                                                 \
            else if (input_kind[in] == 1) {                                   \
                ptrs[in] = (const CT *)inputs[in] + base;                     \
            }                                                                 \
            else {                                                            \
                const char *src = (const char *)inputs[in] + base * inner_strides[in]; \
                intptr_t st = inner_strides[in];                              \
                for (intptr_t k = 0; k < count; k++) {                        \
                    gather_buf[in][k] = *(const CT *)(src + k * st);          \
                }                                                             \
                ptrs[in] = gather_buf[in];                                    \
            }                                                                 \
        }                                                                     \
        for (uint8_t n = 0; n < node_count; n++) {                            \
            const CjKernelNode *node = &nodes[n];                  \
            CT *dst = (node->output == output_slot) ? (out + base) : tmp_buf[n]; \
            if (!TILE_OP(node->op, ptrs[node->left], is_scalar[node->left],   \
                         ptrs[node->right], is_scalar[node->right],           \
                         dst, count)) {                                       \
                return 0;                                                     \
            }                                                                 \
            ptrs[node->output] = dst;                                         \
            is_scalar[node->output] = 0;                                      \
        }                                                                     \
    }                                                                         \
    return 1;                                                                 \
}                                                                             \
static int                                                                    \
cj_simd_row_cb_##SUFFIX(                                                      \
    const void *const *row_inputs, const intptr_t *inner_strides,             \
    char *dst_row, intptr_t out_inner_stride, intptr_t inner_size, void *vctx)\
{                                                                             \
    const CjSimdRowCtx *c = (const CjSimdRowCtx *)vctx;                       \
    if (out_inner_stride == (intptr_t)sizeof(CT)) {                           \
        return cj_simd_row_##SUFFIX(                                          \
            c->nodes, c->node_count, c->input_count, c->output_slot,          \
            row_inputs, inner_strides, (CT *)dst_row, inner_size);            \
    }                                                                         \
    /* P2.4: hoist input_kind classification outside the tile loop. */        \
    CT gather_buf[CJ_MAX_INPUTS][CJ_SIMD_TILE];                   \
    CT tmp_buf[CJ_MAX_NODES][CJ_SIMD_TILE];                       \
    CT tile_out[CJ_SIMD_TILE];                                                \
    uint8_t input_kind[CJ_MAX_INPUTS];                            \
    for (uint8_t in = 0; in < c->input_count; in++) {                         \
        if (inner_strides[in] == 0) input_kind[in] = 0;                       \
        else if (inner_strides[in] == (intptr_t)sizeof(CT)) input_kind[in] = 1; \
        else input_kind[in] = 2;                                              \
    }                                                                         \
    for (intptr_t base = 0; base < inner_size; base += CJ_SIMD_TILE) {        \
        intptr_t count = (inner_size - base) < CJ_SIMD_TILE ?                 \
            (inner_size - base) : CJ_SIMD_TILE;                               \
        const CT *ptrs[CJ_MAX_SLOTS];                             \
        uint8_t is_scalar[CJ_MAX_SLOTS] = {0};                    \
        for (uint8_t in = 0; in < c->input_count; in++) {                     \
            if (input_kind[in] == 0) {                                        \
                ptrs[in] = (const CT *)row_inputs[in];                        \
                is_scalar[in] = 1;                                            \
            }                                                                 \
            else if (input_kind[in] == 1) {                                   \
                ptrs[in] = (const CT *)row_inputs[in] + base;                 \
            }                                                                 \
            else {                                                            \
                const char *src = (const char *)row_inputs[in] + base * inner_strides[in]; \
                intptr_t st = inner_strides[in];                              \
                for (intptr_t k = 0; k < count; k++) {                        \
                    gather_buf[in][k] = *(const CT *)(src + k * st);          \
                }                                                             \
                ptrs[in] = gather_buf[in];                                    \
            }                                                                 \
        }                                                                     \
        for (uint8_t n = 0; n < c->node_count; n++) {                         \
            const CjKernelNode *node = &c->nodes[n];               \
            CT *dst = (node->output == c->output_slot) ? tile_out : tmp_buf[n]; \
            if (!TILE_OP(node->op, ptrs[node->left], is_scalar[node->left],   \
                         ptrs[node->right], is_scalar[node->right],           \
                         dst, count)) {                                       \
                return 0;                                                     \
            }                                                                 \
            ptrs[node->output] = dst;                                         \
            is_scalar[node->output] = 0;                                      \
        }                                                                     \
        char *dst = dst_row + base * out_inner_stride;                        \
        for (intptr_t k = 0; k < count; k++) {                                \
            *(CT *)(dst + k * out_inner_stride) = tile_out[k];                \
        }                                                                     \
    }                                                                         \
    return 1;                                                                 \
}

CJ_DEFINE_FLOAT_ROW_EXECUTOR(f64, double, cj_simd_tile_op_f64)
CJ_DEFINE_FLOAT_ROW_EXECUTOR(f32, float, cj_simd_tile_op_f32)

/* =========================================================================
 * Compact Unsigned-Wrap Integer Row Executor (int32 & int64)
 * ========================================================================= */
#define CJ_DEFINE_INT_ROW_CB(SUFFIX, UT, ST)                                  \
static int                                                                    \
cj_simd_row_cb_##SUFFIX(                                                      \
    const void *const *row_inputs, const intptr_t *inner_strides,             \
    char *dst_row, intptr_t out_inner_stride, intptr_t inner_size, void *vctx)\
{                                                                             \
    const CjSimdRowCtx *c = (const CjSimdRowCtx *)vctx;                       \
    UT slots[CJ_MAX_SLOTS];                                       \
    for (intptr_t k = 0; k < inner_size; k++) {                               \
        for (uint8_t in = 0; in < c->input_count; in++) {                     \
            slots[in] = *(const UT *)((const char *)row_inputs[in] + k * inner_strides[in]); \
        }                                                                     \
        for (uint8_t n = 0; n < c->node_count; n++) {                         \
            const CjKernelNode *node = &c->nodes[n];               \
            UT a = slots[node->left], b = slots[node->right], r = 0;          \
            switch (node->op) {                                               \
                case CJ_OP_ADD: r = a + b; break;                             \
                case CJ_OP_SUBTRACT: r = a - b; break;                        \
                case CJ_OP_MULTIPLY: r = a * b; break;                        \
                case CJ_OP_NEGATIVE: r = (UT)(0 - a); break;                  \
                case CJ_OP_SQUARE: r = a * a; break;                          \
                case CJ_OP_ABS: r = ((ST)a < 0) ? (UT)(0 - a) : a; break;     \
                case CJ_OP_MINIMUM: r = ((ST)a <= (ST)b) ? a : b; break;      \
                case CJ_OP_MAXIMUM: r = ((ST)a >= (ST)b) ? a : b; break;      \
                default: return 0;                                            \
            }                                                                 \
            slots[node->output] = r;                                          \
        }                                                                     \
        *(UT *)(dst_row + k * out_inner_stride) = slots[c->output_slot];      \
    }                                                                         \
    return 1;                                                                 \
}

CJ_DEFINE_INT_ROW_CB(i32, uint32_t, int32_t)
CJ_DEFINE_INT_ROW_CB(i64, uint64_t, int64_t)


/* =========================================================================
 * Unified CjKernelFn Entrypoints (Tier-A SIMD DAG & Scalar-Ordered Loop)
 * ========================================================================= */
static inline CjRowCallback
cj_simd_select_row_cb(uint8_t dtype_kind)
{
    switch (dtype_kind) {
        case CJ_DTYPE_F64: return cj_simd_row_cb_f64;
        case CJ_DTYPE_F32: return cj_simd_row_cb_f32;
        case CJ_DTYPE_I32: return cj_simd_row_cb_i32;
        case CJ_DTYPE_I64: return cj_simd_row_cb_i64;
        default: return NULL;
    }
}

/* Tier-A explicit SIMD baseline conforming to CjKernelFn. */
static inline int
cj_kernel_exec_tiera_simd(const CjKernelExecCtx *ctx)
{
    if (ctx == NULL || ctx->nodes == NULL || ctx->inputs == NULL ||
        ctx->input_strides == NULL ||
        (ctx->dimensions == NULL && ctx->ndim != 0) ||
        (ctx->out_strides == NULL && ctx->ndim != 0) ||
        (ctx->out == NULL && ctx->size != 0) ||
        ctx->node_count == 0 || ctx->node_count > CJ_MAX_NODES ||
        ctx->input_count == 0 || ctx->input_count > CJ_MAX_INPUTS ||
        ctx->output_slot >= CJ_MAX_SLOTS) {
        return 0;
    }
    CjRowCallback cb = cj_simd_select_row_cb(ctx->dtype_kind);
    if (cb == NULL) {
        return 0;
    }
    CjSimdRowCtx rctx = {
        ctx->nodes, ctx->node_count, ctx->input_count, ctx->output_slot
    };
    return cj_dispatch_nd_iterate_rows(
        ctx->input_count, ctx->inputs, ctx->input_strides, ctx->stride_row_len,
        ctx->ndim, ctx->dimensions, (char *)ctx->out, ctx->out_strides,
        ctx->size, cb, &rctx);
}

/* Tier-A scalar-ordered fallback conforming to CjKernelFn for loop-carried
 * and scalar-ordered counted loops (used before Tier-B promotion or when
 * LLVM ORC is unavailable). */
static inline int
cj_kernel_exec_tiera_scalar_loop(const CjKernelExecCtx *ctx)
{
    int has_lc = (ctx->loop_carried_input != 0 &&
                  ctx->loop_carried_input <= ctx->input_count);
    uint8_t lc_slot = has_lc ? (uint8_t)(ctx->loop_carried_input - 1) : 0;
    intptr_t len = ctx->size;
    intptr_t out_st = ctx->out_strides[0];
    if (ctx->dtype_kind == CJ_DTYPE_F64) {
        double lc = has_lc ? *(const double *)ctx->inputs[lc_slot] : 0.0;
        for (intptr_t k = 0; k < len; k++) {
            double slots[CJ_MAX_SLOTS];
            for (uint8_t in = 0; in < ctx->input_count; in++) {
                if (has_lc && in == lc_slot) {
                    slots[in] = lc;
                }
                else {
                    intptr_t st = ctx->input_strides[(size_t)in * (size_t)ctx->stride_row_len];
                    slots[in] = *(const double *)((const char *)ctx->inputs[in] + k * st);
                }
            }
            for (uint8_t n = 0; n < ctx->node_count; n++) {
                double a = slots[ctx->nodes[n].left];
                double b = slots[ctx->nodes[n].right];
                double r = 0.0;
                switch (ctx->nodes[n].op) {
                    case CJ_OP_ADD: r = a + b; break;
                    case CJ_OP_SUBTRACT: r = a - b; break;
                    case CJ_OP_MULTIPLY: r = a * b; break;
                    case CJ_OP_TRUE_DIVIDE: r = a / b; break;
                    case CJ_OP_NEGATIVE: r = -a; break;
                    case CJ_OP_SQUARE: r = a * a; break;
                    case CJ_OP_ABS: r = fabs(a); break;
                    case CJ_OP_MINIMUM: r = cj_simd_scalar_min_f64(a, b); break;
                    case CJ_OP_MAXIMUM: r = cj_simd_scalar_max_f64(a, b); break;
                    case CJ_OP_SQRT: r = sqrt(a); break;
                    case CJ_OP_EXP: r = exp(a); break;
                    case CJ_OP_TANH: r = tanh(a); break;
                    default: return 0;
                }
                slots[ctx->nodes[n].output] = r;
            }
            double res = slots[ctx->output_slot];
            if (has_lc) lc = res;
            if (!ctx->is_reduction) {
                *(double *)((char *)ctx->out + k * out_st) = res;
            }
        }
        if (has_lc && ctx->is_reduction) {
            *(double *)ctx->out = lc;
        }
        return 1;
    }
    if (ctx->dtype_kind == CJ_DTYPE_F32) {
        float lc = has_lc ? *(const float *)ctx->inputs[lc_slot] : 0.0f;
        for (intptr_t k = 0; k < len; k++) {
            float slots[CJ_MAX_SLOTS];
            for (uint8_t in = 0; in < ctx->input_count; in++) {
                if (has_lc && in == lc_slot) {
                    slots[in] = lc;
                }
                else {
                    intptr_t st = ctx->input_strides[(size_t)in * (size_t)ctx->stride_row_len];
                    slots[in] = *(const float *)((const char *)ctx->inputs[in] + k * st);
                }
            }
            for (uint8_t n = 0; n < ctx->node_count; n++) {
                float a = slots[ctx->nodes[n].left];
                float b = slots[ctx->nodes[n].right];
                float r = 0.0f;
                switch (ctx->nodes[n].op) {
                    case CJ_OP_ADD: r = a + b; break;
                    case CJ_OP_SUBTRACT: r = a - b; break;
                    case CJ_OP_MULTIPLY: r = a * b; break;
                    case CJ_OP_TRUE_DIVIDE: r = a / b; break;
                    case CJ_OP_NEGATIVE: r = -a; break;
                    case CJ_OP_SQUARE: r = a * a; break;
                    case CJ_OP_ABS: r = fabsf(a); break;
                    case CJ_OP_MINIMUM: r = cj_simd_scalar_min_f32(a, b); break;
                    case CJ_OP_MAXIMUM: r = cj_simd_scalar_max_f32(a, b); break;
                    case CJ_OP_SQRT: r = sqrtf(a); break;
                    case CJ_OP_EXP: r = expf(a); break;
                    case CJ_OP_TANH: r = tanhf(a); break;
                    default: return 0;
                }
                slots[ctx->nodes[n].output] = r;
            }
            float res = slots[ctx->output_slot];
            if (has_lc) lc = res;
            if (!ctx->is_reduction) {
                *(float *)((char *)ctx->out + k * out_st) = res;
            }
        }
        if (has_lc && ctx->is_reduction) {
            *(float *)ctx->out = lc;
        }
        return 1;
    }
    return 0;
}

#endif /* CROSSJIT_RUNTIME_CJ_SIMD_H */
