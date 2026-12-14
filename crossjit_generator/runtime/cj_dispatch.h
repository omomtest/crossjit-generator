/*
 * CrossJIT Unified Kernel Execution & Dispatch Runtime.
 *
 * All numerical execution tiers (Tier-A SIMD, Tier-B LLVM 1D, Tier-B LLVM 2D,
 * or future backends) share a single calling convention (CjKernelFn) and a
 * single layout-keyed polymorphic inline cache (CjDispatchTable).
 *
 * Kept free of Python/NumPy headers so any numerical Provider can consume it
 * directly from crossjit-generator as the single source of truth.
 */
#ifndef CROSSJIT_RUNTIME_CJ_DISPATCH_H
#define CROSSJIT_RUNTIME_CJ_DISPATCH_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cj_ir.h"
#include "cj_llvm_orc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CJ_DISPATCH_IC_SIZE 4u
#define CJ_DISPATCH_MAX_DIMS 64
#define CJ_DISPATCH_PROMOTE_THRESHOLD 8u

typedef struct CjKernelExecCtx {
    const CjKernelNode *nodes;
    uint8_t node_count;
    uint8_t input_count;
    uint32_t scalar_mask;
    uint8_t output_slot;
    uint8_t dtype_kind;            /* CjDtypeKind */
    intptr_t elem_bytes;
    const void *const *inputs;
    const intptr_t *input_strides; /* [input_count * stride_row_len] */
    int stride_row_len;            /* e.g. NPY_MAXDIMS */
    uint8_t ndim;
    const intptr_t *dimensions;
    void *out;
    const intptr_t *out_strides;
    intptr_t size;
    void *backend_fn;              /* compiled native code pointer for this slot */
    void *user_data;               /* optional Provider-specific context */
    uint8_t allow_out_alias;       /* 1 if an input aliases out (Loop-over-DAG accumulation) */
    uint8_t loop_carried_input;    /* 0: none; >=1: input slot (val-1) is scalar PHI */
    uint8_t is_reduction;          /* 1: write final loop-carried PHI to out[0] only */
    uint8_t is_scalar_ordered;     /* 1: strict scalar iteration order (no cross-iter SIMD) */
} CjKernelExecCtx;

/* Unified kernel calling convention across all optimization tiers.
 * Returns 1 on success, 0 on unsupported/fallback. */
typedef int (*CjKernelFn)(const CjKernelExecCtx *ctx);

typedef struct {
    CjKernelFn exec_fn;
    void *backend_fn;
    uint32_t scalar_mask;
    uint32_t contig_mask;
    uint8_t out_contig;
    uint8_t is_2d;
    uint8_t allow_out_alias;
    uint8_t loop_carried_input;
    uint8_t is_reduction;
    uint8_t is_scalar_ordered;
} CjDispatchSlot;

typedef struct {
    CjDispatchSlot ic[CJ_DISPATCH_IC_SIZE];
    uint32_t exec_count;
    uint8_t tier_state; /* 0 = cold/Tier-A, 1 = Tier-B active, 2 = Tier-B disabled */
    uint8_t ic_count;
    uint8_t ic_next;
} CjDispatchTable;

/* Generic N-D row iterator shared by Tier-A and Tier-B 1D kernels. */
typedef int (*CjRowCallback)(
    const void *const *row_inputs,
    const intptr_t *inner_strides,
    char *dst_row,
    intptr_t out_inner_stride,
    intptr_t inner_size,
    void *vctx);

static inline int
cj_dispatch_nd_iterate_rows(
    uint8_t input_count,
    const void *const *inputs,
    const intptr_t *input_strides,
    int stride_row_len,
    uint8_t ndim,
    const intptr_t *dimensions,
    char *out,
    const intptr_t *out_strides,
    intptr_t size,
    CjRowCallback row_cb,
    void *vctx)
{
    if (size == 0) {
        return 1;
    }
    intptr_t inner_strides[CJ_MAX_INPUTS];
    if (ndim == 0) {
        for (uint8_t i = 0; i < input_count; i++) {
            inner_strides[i] = 0;
        }
        return row_cb(inputs, inner_strides, out, 0, 1, vctx);
    }
    int inner_axis = (int)ndim - 1;
    intptr_t inner_size = dimensions[inner_axis];
    intptr_t out_inner_stride = out_strides[inner_axis];
    for (uint8_t i = 0; i < input_count; i++) {
        inner_strides[i] = input_strides[(size_t)i * (size_t)stride_row_len + inner_axis];
    }
    if (ndim == 1) {
        return row_cb(inputs, inner_strides, out, out_inner_stride, inner_size, vctx);
    }
    int outer_ndim = (int)ndim - 1;
    intptr_t coords[CJ_DISPATCH_MAX_DIMS];
    const void *row_ptrs[CJ_MAX_INPUTS];
    for (int d = 0; d < outer_ndim; d++) {
        coords[d] = 0;
    }
    for (uint8_t i = 0; i < input_count; i++) {
        row_ptrs[i] = inputs[i];
    }
    char *dst_row = out;
    for (;;) {
        if (!row_cb(row_ptrs, inner_strides, dst_row, out_inner_stride, inner_size, vctx)) {
            return 0;
        }
        int axis = outer_ndim - 1;
        for (; axis >= 0; axis--) {
            coords[axis]++;
            if (coords[axis] < dimensions[axis]) {
                for (uint8_t i = 0; i < input_count; i++) {
                    row_ptrs[i] = (const char *)row_ptrs[i] +
                        input_strides[(size_t)i * (size_t)stride_row_len + axis];
                }
                dst_row += out_strides[axis];
                break;
            }
            intptr_t back = coords[axis] - 1;
            coords[axis] = 0;
            for (uint8_t i = 0; i < input_count; i++) {
                row_ptrs[i] = (const char *)row_ptrs[i] -
                    back * input_strides[(size_t)i * (size_t)stride_row_len + axis];
            }
            dst_row -= back * out_strides[axis];
        }
        if (axis < 0) {
            break;
        }
    }
    return 1;
}

static inline int
cj_dispatch_tierb_row_cb(
    const void *const *row_inputs,
    const intptr_t *inner_strides,
    char *dst_row,
    intptr_t out_inner_stride,
    intptr_t inner_size,
    void *vctx)
{
    CjTierBRowFn row_fn = (CjTierBRowFn)vctx;
    row_fn(row_inputs, inner_strides, dst_row, out_inner_stride, inner_size);
    return 1;
}

/* Unified CjKernelFn wrapper for Tier-B 1D LLVM ORC kernels. */
static inline int
cj_kernel_exec_tierb_1d(const CjKernelExecCtx *ctx)
{
    return cj_dispatch_nd_iterate_rows(
        ctx->input_count, ctx->inputs, ctx->input_strides, ctx->stride_row_len,
        ctx->ndim, ctx->dimensions, (char *)ctx->out, ctx->out_strides,
        ctx->size, cj_dispatch_tierb_row_cb, ctx->backend_fn);
}

/* Unified CjKernelFn wrapper for Tier-B 2D sunk-outer-loop LLVM ORC kernels. */
static inline int
cj_kernel_exec_tierb_2d(const CjKernelExecCtx *ctx)
{
    intptr_t in_st[CJ_MAX_INPUTS];
    intptr_t out_st[CJ_MAX_INPUTS];
    for (uint8_t i = 0; i < ctx->input_count; i++) {
        size_t base = (size_t)i * (size_t)ctx->stride_row_len;
        out_st[i] = ctx->input_strides[base + 0];
        in_st[i] = ctx->input_strides[base + 1];
    }
    ((CjTierB2DFn)ctx->backend_fn)(
        ctx->inputs, in_st, out_st, ctx->out,
        ctx->out_strides[1], ctx->out_strides[0],
        ctx->dimensions[0], ctx->dimensions[1]);
    return 1;
}

/* Single unified dispatch entry point:
 * - Resolves layout key from ctx
 * - Dispatches through the 4-way polymorphic IC (all targets share CjKernelFn)
 * - Lazily promotes from baseline_fn (Tier-A) to LLVM ORC (Tier-B 1D/2D) */
static inline int
cj_dispatch_execute(
    CjDispatchTable *dt,
    CjKernelExecCtx *ctx,
    CjKernelFn baseline_fn,
    int (*ensure_tierb_loaded)(void),
    CjTierBCompileFn compile_1d,
    CjTierBCompile2DFn compile_2d,
    uint64_t *tierb_hit_counter)
{
    if (dt != NULL && dt->tier_state != 2) {
        int inner_axis = ctx->ndim > 0 ? (int)ctx->ndim - 1 : 0;
        uint32_t cur_scalar_mask = 0;
        uint32_t cur_contig_mask = 0;
        for (uint8_t i = 0; i < ctx->input_count; i++) {
            intptr_t st = ctx->ndim > 0 ?
                ctx->input_strides[(size_t)i * (size_t)ctx->stride_row_len + inner_axis] : 0;
            if (st == 0) {
                cur_scalar_mask |= (1u << i);
            }
            else if (st == ctx->elem_bytes) {
                cur_contig_mask |= (1u << i);
            }
        }
        uint8_t cur_out_contig =
            (ctx->ndim == 0 || ctx->out_strides[inner_axis] == ctx->elem_bytes) ? 1 : 0;
        uint8_t want_2d = (ctx->ndim == 2 && compile_2d != NULL &&
                           ctx->loop_carried_input == 0 && !ctx->is_scalar_ordered) ? 1 : 0;

        /* Fast path: polymorphic IC lookup. */
        if (dt->tier_state == 1) {
            for (uint8_t slot = 0; slot < dt->ic_count; slot++) {
                const CjDispatchSlot *e = &dt->ic[slot];
                if (e->scalar_mask == cur_scalar_mask &&
                    e->contig_mask == cur_contig_mask &&
                    e->out_contig == cur_out_contig &&
                    e->is_2d == want_2d &&
                    e->allow_out_alias == ctx->allow_out_alias &&
                    e->loop_carried_input == ctx->loop_carried_input &&
                    e->is_reduction == ctx->is_reduction &&
                    e->is_scalar_ordered == ctx->is_scalar_ordered) {
                    ctx->backend_fn = e->backend_fn;
                    int ok = e->exec_fn(ctx);
                    if (ok && tierb_hit_counter != NULL) {
                        (*tierb_hit_counter)++;
                    }
                    return ok;
                }
            }
        }
        else {
            uint32_t step = (ctx->size >= 4096) ? 4u : 1u;
            dt->exec_count += step;
            if (dt->exec_count < CJ_DISPATCH_PROMOTE_THRESHOLD) {
                ctx->backend_fn = NULL;
                return baseline_fn(ctx);
            }
        }

        /* Promote / specialize via Tier-B LLVM ORC if available. */
        if (ensure_tierb_loaded != NULL && !ensure_tierb_loaded()) {
            dt->tier_state = 2;
        }
        else if (compile_1d != NULL || compile_2d != NULL) {
            want_2d = (ctx->ndim == 2 && compile_2d != NULL &&
                       ctx->loop_carried_input == 0 && !ctx->is_scalar_ordered) ? 1 : 0;
            CjTierBKernelKey key;
            memset(&key, 0, sizeof(key));
            memcpy(key.nodes, ctx->nodes, (size_t)ctx->node_count * sizeof(key.nodes[0]));
            key.node_count = ctx->node_count;
            key.input_count = ctx->input_count;
            key.output_slot = ctx->output_slot;
            key.dtype_kind = ctx->dtype_kind;
            key.scalar_mask = cur_scalar_mask;
            key.contig_input_mask = cur_contig_mask;
            key.out_is_contig = cur_out_contig;
            key.is_2d = want_2d;
            key.allow_out_alias = ctx->allow_out_alias;
            key.loop_carried_input = ctx->loop_carried_input;
            key.is_reduction = ctx->is_reduction;
            key.is_scalar_ordered = ctx->is_scalar_ordered;

            void *fn = want_2d ? (void *)compile_2d(&key) :
                       (compile_1d != NULL ? (void *)compile_1d(&key) : NULL);
            if (fn != NULL) {
                uint8_t slot = dt->ic_next % CJ_DISPATCH_IC_SIZE;
                dt->ic_next++;
                if (dt->ic_count < CJ_DISPATCH_IC_SIZE) {
                    dt->ic_count++;
                }
                CjKernelFn exec_fn = want_2d ? cj_kernel_exec_tierb_2d : cj_kernel_exec_tierb_1d;
                dt->ic[slot].exec_fn = exec_fn;
                dt->ic[slot].backend_fn = fn;
                dt->ic[slot].scalar_mask = cur_scalar_mask;
                dt->ic[slot].contig_mask = cur_contig_mask;
                dt->ic[slot].out_contig = cur_out_contig;
                dt->ic[slot].is_2d = want_2d;
                dt->ic[slot].allow_out_alias = ctx->allow_out_alias;
                dt->ic[slot].loop_carried_input = ctx->loop_carried_input;
                dt->ic[slot].is_reduction = ctx->is_reduction;
                dt->ic[slot].is_scalar_ordered = ctx->is_scalar_ordered;
                dt->tier_state = 1;

                ctx->backend_fn = fn;
                int ok = exec_fn(ctx);
                if (ok && tierb_hit_counter != NULL) {
                    (*tierb_hit_counter)++;
                }
                return ok;
            }
            if (dt->ic_count == 0) {
                dt->tier_state = 2;
            }
        }
    }

    ctx->backend_fn = NULL;
    return baseline_fn(ctx);
}

/* Resolve (and if ready, lazily compile) a Tier-B 1D row function pointer
 * for hoisted multi-statement loop dispatch without executing it. */
static inline CjTierBRowFn
cj_dispatch_resolve_tierb_1d(
    CjDispatchTable *dt,
    const CjKernelExecCtx *ctx,
    int (*ensure_tierb_loaded)(void),
    CjTierBCompileFn compile_1d)
{
    if (dt == NULL || dt->tier_state == 2 || compile_1d == NULL) {
        return NULL;
    }
    int inner_axis = ctx->ndim > 0 ? (int)ctx->ndim - 1 : 0;
    uint32_t cur_scalar_mask = 0;
    uint32_t cur_contig_mask = 0;
    for (uint8_t i = 0; i < ctx->input_count; i++) {
        intptr_t st = ctx->ndim > 0 ?
            ctx->input_strides[(size_t)i * (size_t)ctx->stride_row_len + inner_axis] : 0;
        if (st == 0) {
            cur_scalar_mask |= (1u << i);
        }
        else if (st == ctx->elem_bytes) {
            cur_contig_mask |= (1u << i);
        }
    }
    uint8_t cur_out_contig =
        (ctx->ndim == 0 || ctx->out_strides[inner_axis] == ctx->elem_bytes) ? 1 : 0;

    if (dt->tier_state == 1) {
        for (uint8_t slot = 0; slot < dt->ic_count; slot++) {
            const CjDispatchSlot *e = &dt->ic[slot];
            if (e->scalar_mask == cur_scalar_mask &&
                e->contig_mask == cur_contig_mask &&
                e->out_contig == cur_out_contig &&
                e->is_2d == 0 &&
                e->allow_out_alias == ctx->allow_out_alias &&
                e->loop_carried_input == ctx->loop_carried_input &&
                e->is_reduction == ctx->is_reduction &&
                e->is_scalar_ordered == ctx->is_scalar_ordered) {
                return (CjTierBRowFn)e->backend_fn;
            }
        }
    }
    else {
        uint32_t step = (ctx->size >= 4096) ? 4u : 1u;
        dt->exec_count += step;
        if (dt->exec_count < CJ_DISPATCH_PROMOTE_THRESHOLD) {
            return NULL;
        }
    }

    if (ensure_tierb_loaded != NULL && !ensure_tierb_loaded()) {
        dt->tier_state = 2;
        return NULL;
    }
    CjTierBKernelKey key;
    memset(&key, 0, sizeof(key));
    memcpy(key.nodes, ctx->nodes, (size_t)ctx->node_count * sizeof(key.nodes[0]));
    key.node_count = ctx->node_count;
    key.input_count = ctx->input_count;
    key.output_slot = ctx->output_slot;
    key.dtype_kind = ctx->dtype_kind;
    key.scalar_mask = cur_scalar_mask;
    key.contig_input_mask = cur_contig_mask;
    key.out_is_contig = cur_out_contig;
    key.is_2d = 0;
    key.allow_out_alias = ctx->allow_out_alias;
    key.loop_carried_input = ctx->loop_carried_input;
    key.is_reduction = ctx->is_reduction;
    key.is_scalar_ordered = ctx->is_scalar_ordered;

    CjTierBRowFn fn = compile_1d(&key);
    if (fn != NULL) {
        uint8_t slot = dt->ic_next % CJ_DISPATCH_IC_SIZE;
        dt->ic_next++;
        if (dt->ic_count < CJ_DISPATCH_IC_SIZE) {
            dt->ic_count++;
        }
        dt->ic[slot].exec_fn = cj_kernel_exec_tierb_1d;
        dt->ic[slot].backend_fn = (void *)fn;
        dt->ic[slot].scalar_mask = cur_scalar_mask;
        dt->ic[slot].contig_mask = cur_contig_mask;
        dt->ic[slot].out_contig = cur_out_contig;
        dt->ic[slot].is_2d = 0;
        dt->ic[slot].allow_out_alias = ctx->allow_out_alias;
        dt->ic[slot].loop_carried_input = ctx->loop_carried_input;
        dt->ic[slot].is_reduction = ctx->is_reduction;
        dt->ic[slot].is_scalar_ordered = ctx->is_scalar_ordered;
        dt->tier_state = 1;
        return fn;
    }
    if (dt->ic_count == 0) {
        dt->tier_state = 2;
    }
    return NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* CROSSJIT_RUNTIME_CJ_DISPATCH_H */
