#ifndef CROSSJIT_RUNTIME_CJ_LLVM_ORC_H
#define CROSSJIT_RUNTIME_CJ_LLVM_ORC_H

#include <stddef.h>
#include <stdint.h>

#include "cj_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1D row-level native SIMD kernel compiled by Tier-B LLVM ORC JIT. */
typedef void (*CjTierBRowFn)(
    const void *const *inputs,
    const intptr_t *strides,
    void *out,
    intptr_t out_stride,
    intptr_t size);

/* 2D native SIMD kernel with outer loop sunk inside LLVM ORC (Opt 4). */
typedef void (*CjTierB2DFn)(
    const void *const *inputs,
    const intptr_t *inner_strides,
    const intptr_t *outer_strides,
    void *out,
    intptr_t out_inner_stride,
    intptr_t out_outer_stride,
    intptr_t outer_size,
    intptr_t inner_size);

/* External native C operation invoked from an LLVM-compiled graph step
 * (e.g., BLAS cblas_dgemm, Accelerate, or Roaring native C API).
 * Returns 1 on success, 0 on fallback/miss. */
typedef int (*CjExtCallFn)(void *args);

typedef struct {
    CjKernelNode nodes[CJ_MAX_NODES];
    uint8_t node_count;
    uint8_t input_count;
    uint8_t output_slot;
    uint8_t dtype_kind;         /* CjDtypeKind: 0=f64, 1=f32, 2=i32, 3=i64 (Opt 5) */
    uint32_t scalar_mask;       /* bit i: inner_stride[i] == 0 */
    uint32_t contig_input_mask; /* bit i: inner_stride[i] == elem_size */
    uint8_t out_is_contig;      /* 1: out_stride == elem_size */
    uint8_t is_2d;              /* 1: 2D sunk-outer-loop kernel (Opt 4) */
    uint8_t allow_out_alias;    /* 1: an input may alias out (Loop-over-DAG / in-place) */
    uint8_t loop_carried_input; /* 0: none; >=1: input slot (val-1) is scalar PHI */
    uint8_t is_reduction;       /* 1: write final loop-carried PHI to out[0] only */
    uint8_t is_scalar_ordered;  /* 1: strict scalar iteration order (no cross-iter SIMD) */
} CjTierBKernelKey;

typedef enum {
    CJ_STEP_KERNEL   = 1, /* Fused CjKernelNode DAG */
    CJ_STEP_EXT_CALL = 2, /* External native C library call (BLAS / Roaring) */
} CjGraphStepKind;

#define CJ_MAX_GRAPH_STEPS 8u

typedef struct {
    uint8_t kind;            /* CjGraphStepKind */
    CjTierBKernelKey kernel; /* used when kind == CJ_STEP_KERNEL */
} CjGraphStepDesc;

typedef struct {
    CjExtCallFn ext_fn;          /* used when kind == CJ_STEP_EXT_CALL */
    void *ext_args;
    const void *const *inputs;   /* used when kind == CJ_STEP_KERNEL */
    const intptr_t *strides;
    void *out;
    intptr_t out_stride;
    intptr_t size;
} CjGraphStepRuntime;

/* Unified LLVM-compiled mixed graph (external BLAS/native calls + fused SIMD kernels).
 * Returns 1 on success, 0 if an external step requested fallback. */
typedef int (*CjGraphFn)(const CjGraphStepRuntime *steps);

typedef struct {
    uint64_t compiled_kernels;
    uint64_t cache_hits;
    uint64_t compile_failures;
    uint64_t compile_time_ns;
} CjTierBStats;

/* Exported symbols resolved via dlopen() from libcrossjit_llvm.dylib/.so */
typedef CjTierBRowFn (*CjTierBCompileFn)(const CjTierBKernelKey *key);
typedef CjTierB2DFn (*CjTierBCompile2DFn)(const CjTierBKernelKey *key);
typedef CjGraphFn (*CjTierBCompileGraphFn)(const CjGraphStepDesc *steps, uint8_t step_count);
typedef void (*CjTierBGetStatsFn)(CjTierBStats *out);

#ifdef __cplusplus
}
#endif

#endif /* CROSSJIT_RUNTIME_CJ_LLVM_ORC_H */
