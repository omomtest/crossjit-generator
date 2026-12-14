/*
 * CrossJIT Unified Hybrid Graph IR & Partitioner (cj_graph.h).
 *
 * Bridges macro-op stages (BLAS contractions, reductions, opaque native ops)
 * and fused elementwise sub-DAGs (Tier-A SIMD / Tier-B LLVM ORC via
 * CjDispatchTable) in a single Python/NumPy-free representation.
 *
 * Key passes provided:
 *   1. Contraction algebraic absorption:
 *      - alpha * A @ B, (alpha * A) @ B, A @ (alpha * B)
 *      - (alpha * A @ B) + C, (alpha * A @ B) + beta * C, C += alpha * A @ B
 *   2. Adjacent elementwise sub-DAG clustering (Prologue / Epilogue fusion):
 *      - Merges consecutive elementwise nodes around contractions/reductions
 *        into maximal single-output CJ_STAGE_FUSED_EW stages backed by
 *        CjDispatchTable (Tier-A SIMD -> Tier-B LLVM ORC).
 *   3. Exact liveness & last-use release masks for temporary buffer reuse.
 */
#ifndef CROSSJIT_RUNTIME_CJ_GRAPH_H
#define CROSSJIT_RUNTIME_CJ_GRAPH_H

#include <stdint.h>
#include <string.h>

#include "cj_ir.h"
#include "cj_dispatch.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CJ_SLOT_NONE 0xFFu

typedef enum {
    CJ_STAGE_FUSED_EW    = 1, /* Fused elementwise sub-DAG -> CjDispatchTable */
    CJ_STAGE_CONTRACTION = 2, /* Matrix/vector contraction (matmul/dot/gemm/gemv) */
    CJ_STAGE_REDUCTION   = 3, /* Axis reduction (sum/max) */
    CJ_STAGE_NATIVE_OP   = 4, /* Provider-specific native op (add.outer, bitmap, etc.) */
} CjHybridStageKind;

/* Raw node emitted by a Provider before hybrid graph optimization. */
typedef struct {
    uint8_t kind;        /* CjHybridStageKind */
    uint8_t ew_op;       /* CjPrimitiveOpcode when kind == CJ_STAGE_FUSED_EW */
    uint8_t is_unary;    /* 1 if only left operand is used */
    uint8_t is_inplace;  /* 1 if root node mutates left operand in place */
    uint8_t left;        /* global value slot */
    uint8_t right;       /* global value slot (unused if is_unary) */
    uint8_t output;      /* global value slot (= input_count + raw_idx) */
    uint16_t provider_op;/* Provider-private semantic op id / metadata index */
    uint16_t orig_index; /* original node index in PyJitRegionView */
} CjRawNode;

/* Optimized fused elementwise sub-DAG stage. */
typedef struct {
    uint8_t input_count;
    uint8_t node_count;
    uint8_t output_slot;                    /* local slot index */
    uint8_t is_inplace;                     /* 1 if final node mutates input_slots[inplace_input_idx] */
    uint8_t inplace_input_idx;              /* local input index, or CJ_SLOT_NONE */
    uint8_t input_slots[CJ_MAX_INPUTS];     /* local input -> global value slot */
    CjKernelNode nodes[CJ_MAX_NODES];       /* local-slot DAG for Tier-A / Tier-B */
    CjDispatchTable dispatch;               /* per-stage Tier-A <-> Tier-B IC */
} CjFusedEwStage;

/* Optimized BLAS / contraction stage:
 *   out = alpha * (lhs @ rhs) + beta * accum
 * where alpha defaults to 1.0, beta defaults to 0.0 (or 1.0 when accum != NONE
 * and beta_slot == NONE). */
typedef struct {
    uint8_t lhs_slot;         /* global value slot */
    uint8_t rhs_slot;         /* global value slot */
    uint8_t accum_slot;       /* global value slot, or CJ_SLOT_NONE */
    uint8_t alpha_slot;       /* global scalar slot, or CJ_SLOT_NONE (=> 1.0) */
    uint8_t beta_slot;        /* global scalar slot, or CJ_SLOT_NONE */
    uint8_t has_beta_one;     /* 1 if accum_slot != NONE and beta == 1.0 */
    uint8_t is_inplace_accum; /* 1 if C += ... directly mutates accum_slot */
    uint8_t neg_product;      /* 1 if accum - alpha * (lhs @ rhs) */
    uint16_t provider_op;
    uint16_t orig_index;
} CjContractionStage;

/* Generic single-op stage (reduction or provider-native op). */
typedef struct {
    uint8_t left;
    uint8_t right;
    uint8_t is_unary;
    uint16_t provider_op;
    uint16_t orig_index;
} CjNativeStage;

typedef struct {
    uint8_t kind;        /* CjHybridStageKind */
    uint8_t output_slot; /* global value slot produced by this stage */
    union {
        CjFusedEwStage ew;
        CjContractionStage contraction;
        CjNativeStage native;
    } u;
} CjHybridStage;

typedef struct {
    uint8_t input_count;
    uint8_t stage_count;
    uint8_t output_slot;                       /* final global output slot */
    uint64_t stage_release_mask[CJ_MAX_NODES]; /* global slots freed after stage i */
    CjHybridStage stages[CJ_MAX_NODES];
} CjHybridPlan;

/* Helper: add or reuse a global slot in a CjFusedEwStage's local input table. */
static inline int
cj_ew_stage_intern_input(CjFusedEwStage *ew, uint8_t global_slot)
{
    for (uint8_t i = 0; i < ew->input_count; i++) {
        if (ew->input_slots[i] == global_slot) {
            return (int)i;
        }
    }
    if (ew->input_count >= CJ_MAX_INPUTS) {
        return -1;
    }
    uint8_t idx = ew->input_count++;
    ew->input_slots[idx] = global_slot;
    return (int)idx;
}

/*
 * Build an optimized CjHybridPlan from raw Provider nodes.
 *
 * Parameters:
 *   input_count         - number of region live-in slots [0 .. input_count-1]
 *   scalar_input_mask   - bitmask of input slots known to be scalars
 *   raw_nodes           - topological array of raw nodes (len raw_count)
 *   raw_count           - number of raw nodes (1 .. CJ_MAX_NODES)
 *   final_output_slot   - global slot of the region's output
 *   enable_blas_absorb  - 1 to absorb alpha/beta/accum into contractions
 *   out_plan            - output optimized hybrid plan
 *
 * Returns 1 on success, 0 on invalid/unsupported graph.
 */
static inline int
cj_hybrid_build_plan(
    uint8_t input_count,
    uint32_t scalar_input_mask,
    uint64_t non_accum_mask,
    const CjRawNode *raw_nodes,
    uint8_t raw_count,
    uint8_t final_output_slot,
    int enable_blas_absorb,
    CjHybridPlan *out_plan)
{
    if (out_plan == NULL || raw_nodes == NULL ||
        raw_count == 0 || raw_count > CJ_MAX_NODES ||
        input_count > CJ_MAX_INPUTS) {
        return 0;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->input_count = input_count;
    out_plan->output_slot = final_output_slot;

    /* Count how many raw nodes consume each global slot. */
    uint8_t use_count[CJ_MAX_SLOTS];
    int8_t producer[CJ_MAX_SLOTS];
    memset(use_count, 0, sizeof(use_count));
    for (int s = 0; s < CJ_MAX_SLOTS; s++) {
        producer[s] = -1;
    }
    for (uint8_t i = 0; i < raw_count; i++) {
        if (raw_nodes[i].output >= CJ_MAX_SLOTS ||
            raw_nodes[i].left >= CJ_MAX_SLOTS ||
            (!raw_nodes[i].is_unary && raw_nodes[i].right >= CJ_MAX_SLOTS)) {
            return 0;
        }
        producer[raw_nodes[i].output] = (int8_t)i;
        use_count[raw_nodes[i].left]++;
        if (!raw_nodes[i].is_unary) {
            use_count[raw_nodes[i].right]++;
        }
    }
    if (final_output_slot < CJ_MAX_SLOTS) {
        use_count[final_output_slot]++;
    }

    /* Track which raw nodes have been absorbed into another stage. */
    uint8_t consumed[CJ_MAX_NODES];
    memset(consumed, 0, sizeof(consumed));

    /* Per-raw-node contraction state (populated if contraction or absorbed). */
    CjContractionStage cinfo[CJ_MAX_NODES];
    uint8_t is_absorbed_contraction[CJ_MAX_NODES];
    memset(cinfo, 0, sizeof(cinfo));
    memset(is_absorbed_contraction, 0, sizeof(is_absorbed_contraction));

    for (uint8_t i = 0; i < raw_count; i++) {
        if (raw_nodes[i].kind == CJ_STAGE_CONTRACTION) {
            cinfo[i].lhs_slot = raw_nodes[i].left;
            cinfo[i].rhs_slot = raw_nodes[i].right;
            cinfo[i].accum_slot = CJ_SLOT_NONE;
            cinfo[i].alpha_slot = CJ_SLOT_NONE;
            cinfo[i].beta_slot = CJ_SLOT_NONE;
            cinfo[i].has_beta_one = 0;
            cinfo[i].is_inplace_accum = 0;
            cinfo[i].neg_product = 0;
            cinfo[i].provider_op = raw_nodes[i].provider_op;
            cinfo[i].orig_index = raw_nodes[i].orig_index;
            is_absorbed_contraction[i] = 1;
        }
    }

    /* Pass 1: Contraction algebraic absorption (standard BLAS semantics).
     * Handles:
     *  (a) (alpha * A) @ B  or  A @ (alpha * B)  -> alpha * (A @ B)
     *  (b) alpha * (A @ B)  or  (A @ B) * alpha  -> alpha * (A @ B)
     *  (c) (alpha * A @ B) + C / C + (alpha * A @ B) / C - (alpha * A @ B)
     *      and (alpha * A @ B) + (beta * C)
     *  (d) C += alpha * A @ B  /  C -= alpha * A @ B  (inplace root)
     */
    if (enable_blas_absorb) {
        /* 1a: Absorb pre-scaling on LHS or RHS: (alpha * A) @ B */
        for (uint8_t i = 0; i < raw_count; i++) {
            if (!is_absorbed_contraction[i] || cinfo[i].alpha_slot != CJ_SLOT_NONE) {
                continue;
            }
            for (int side = 0; side < 2; side++) {
                uint8_t operand_slot = side == 0 ? cinfo[i].lhs_slot : cinfo[i].rhs_slot;
                int8_t p = producer[operand_slot];
                if (p >= 0 && !consumed[p] && use_count[operand_slot] == 1 &&
                    raw_nodes[p].kind == CJ_STAGE_FUSED_EW &&
                    raw_nodes[p].ew_op == CJ_OP_MULTIPLY &&
                    !raw_nodes[p].is_unary && !raw_nodes[p].is_inplace) {
                    uint8_t pl = raw_nodes[p].left;
                    uint8_t pr = raw_nodes[p].right;
                    int l_is_sc = (pl < input_count) && ((scalar_input_mask & (1u << pl)) != 0);
                    int r_is_sc = (pr < input_count) && ((scalar_input_mask & (1u << pr)) != 0);
                    if (l_is_sc ^ r_is_sc) {
                        uint8_t sc = l_is_sc ? pl : pr;
                        uint8_t mat = l_is_sc ? pr : pl;
                        cinfo[i].alpha_slot = sc;
                        if (side == 0) cinfo[i].lhs_slot = mat;
                        else cinfo[i].rhs_slot = mat;
                        consumed[p] = 1;
                        break;
                    }
                }
            }
        }

        /* 1b & 1c & 1d: Forward absorption into consumers of a contraction. */
        for (uint8_t i = 0; i < raw_count; i++) {
            if (consumed[i] || raw_nodes[i].kind != CJ_STAGE_FUSED_EW || raw_nodes[i].is_unary) {
                continue;
            }
            uint8_t op = raw_nodes[i].ew_op;
            uint8_t l = raw_nodes[i].left;
            uint8_t r = raw_nodes[i].right;
            int8_t pl = producer[l];
            int8_t pr = producer[r];

            /* 1b: alpha * (A @ B) or (A @ B) * alpha */
            if (op == CJ_OP_MULTIPLY && !raw_nodes[i].is_inplace) {
                int l_is_c = (pl >= 0 && is_absorbed_contraction[pl] && !consumed[pl] &&
                              use_count[l] == 1 && cinfo[pl].alpha_slot == CJ_SLOT_NONE &&
                              cinfo[pl].accum_slot == CJ_SLOT_NONE);
                int r_is_c = (pr >= 0 && is_absorbed_contraction[pr] && !consumed[pr] &&
                              use_count[r] == 1 && cinfo[pr].alpha_slot == CJ_SLOT_NONE &&
                              cinfo[pr].accum_slot == CJ_SLOT_NONE);
                int l_is_sc = (l < input_count) && ((scalar_input_mask & (1u << l)) != 0);
                int r_is_sc = (r < input_count) && ((scalar_input_mask & (1u << r)) != 0);
                if (l_is_c && r_is_sc) {
                    cinfo[i] = cinfo[pl];
                    cinfo[i].alpha_slot = r;
                    is_absorbed_contraction[i] = 1;
                    consumed[pl] = 1;
                    continue;
                }
                if (r_is_c && l_is_sc) {
                    cinfo[i] = cinfo[pr];
                    cinfo[i].alpha_slot = l;
                    is_absorbed_contraction[i] = 1;
                    consumed[pr] = 1;
                    continue;
                }
            }

            /* 1c / 1d: (alpha * A @ B) + C, C + (alpha * A @ B),
             * (alpha * A @ B) + beta * C, C += alpha * A @ B, C -= alpha * A @ B */
            if (op == CJ_OP_ADD || op == CJ_OP_SUBTRACT) {
                int l_is_c = (pl >= 0 && is_absorbed_contraction[pl] && !consumed[pl] &&
                              use_count[l] == 1 && cinfo[pl].accum_slot == CJ_SLOT_NONE);
                int r_is_c = (pr >= 0 && is_absorbed_contraction[pr] && !consumed[pr] &&
                              use_count[r] == 1 && cinfo[pr].accum_slot == CJ_SLOT_NONE);
                if (l_is_c ^ r_is_c) {
                    /* For SUBTRACT: only absorb C - (A @ B) (r_is_c), not (A @ B) - C */
                    if (op == CJ_OP_SUBTRACT && !r_is_c) {
                        continue;
                    }
                    int8_t c_idx = l_is_c ? pl : pr;
                    uint8_t other_slot = l_is_c ? r : l;
                    /* Do not absorb scalar or non-accum (e.g. broadcast 1D bias)
                     * as GEMM accum so Epilogue EW clustering can fuse it instead. */
                    if ((other_slot < input_count &&
                         (scalar_input_mask & (1u << other_slot)) != 0) ||
                        (other_slot < 64 &&
                         (non_accum_mask & (UINT64_C(1) << other_slot)) != 0)) {
                        continue;
                    }
                    /* For inplace root (C += ... or C -= ...), LHS must be the accum. */
                    if (raw_nodes[i].is_inplace && !r_is_c) {
                        continue;
                    }
                    CjContractionStage merged = cinfo[c_idx];
                    merged.accum_slot = other_slot;
                    merged.has_beta_one = 1;
                    merged.is_inplace_accum = raw_nodes[i].is_inplace ? 1 : 0;
                    merged.neg_product = (op == CJ_OP_SUBTRACT) ? 1 : 0;

                    /* Check if other_slot is itself (beta * C) with single use. */
                    int8_t po = producer[other_slot];
                    if (!raw_nodes[i].is_inplace &&
                        po >= 0 && !consumed[po] && use_count[other_slot] == 1 &&
                        raw_nodes[po].kind == CJ_STAGE_FUSED_EW &&
                        raw_nodes[po].ew_op == CJ_OP_MULTIPLY &&
                        !raw_nodes[po].is_unary && !raw_nodes[po].is_inplace) {
                        uint8_t ol = raw_nodes[po].left;
                        uint8_t or_ = raw_nodes[po].right;
                        int ol_sc = (ol < input_count) && ((scalar_input_mask & (1u << ol)) != 0);
                        int or_sc = (or_ < input_count) && ((scalar_input_mask & (1u << or_)) != 0);
                        if (ol_sc ^ or_sc) {
                            merged.beta_slot = ol_sc ? ol : or_;
                            merged.accum_slot = ol_sc ? or_ : ol;
                            merged.has_beta_one = 0;
                            consumed[po] = 1;
                        }
                    }
                    cinfo[i] = merged;
                    is_absorbed_contraction[i] = 1;
                    consumed[c_idx] = 1;
                    continue;
                }
            }
        }
    }

    /* Pass 2: Emit stages while clustering consecutive/connected elementwise
     * nodes into maximal single-output CJ_STAGE_FUSED_EW stages. */
    uint8_t emitted[CJ_MAX_NODES];
    memset(emitted, 0, sizeof(emitted));

    /* Recompute effective consumer counts among non-consumed raw nodes so we
     * know which EW intermediates stay strictly internal to a cluster. */
    uint8_t eff_uses[CJ_MAX_SLOTS];
    memset(eff_uses, 0, sizeof(eff_uses));
    for (uint8_t i = 0; i < raw_count; i++) {
        if (consumed[i]) continue;
        if (is_absorbed_contraction[i]) {
            eff_uses[cinfo[i].lhs_slot]++;
            eff_uses[cinfo[i].rhs_slot]++;
            if (cinfo[i].accum_slot != CJ_SLOT_NONE) eff_uses[cinfo[i].accum_slot]++;
            if (cinfo[i].alpha_slot != CJ_SLOT_NONE) eff_uses[cinfo[i].alpha_slot]++;
            if (cinfo[i].beta_slot != CJ_SLOT_NONE) eff_uses[cinfo[i].beta_slot]++;
        }
        else {
            eff_uses[raw_nodes[i].left]++;
            if (!raw_nodes[i].is_unary) {
                eff_uses[raw_nodes[i].right]++;
            }
        }
    }
    if (final_output_slot < CJ_MAX_SLOTS) {
        eff_uses[final_output_slot]++;
    }

    for (uint8_t i = 0; i < raw_count; i++) {
        if (consumed[i] || emitted[i]) {
            continue;
        }
        if (out_plan->stage_count >= CJ_MAX_NODES) {
            return 0;
        }
        if (is_absorbed_contraction[i]) {
            CjHybridStage *st = &out_plan->stages[out_plan->stage_count++];
            st->kind = CJ_STAGE_CONTRACTION;
            st->output_slot = raw_nodes[i].output;
            st->u.contraction = cinfo[i];
            emitted[i] = 1;
            continue;
        }
        if (raw_nodes[i].kind != CJ_STAGE_FUSED_EW) {
            CjHybridStage *st = &out_plan->stages[out_plan->stage_count++];
            st->kind = raw_nodes[i].kind;
            st->output_slot = raw_nodes[i].output;
            st->u.native.left = raw_nodes[i].left;
            st->u.native.right = raw_nodes[i].right;
            st->u.native.is_unary = raw_nodes[i].is_unary;
            st->u.native.provider_op = raw_nodes[i].provider_op;
            st->u.native.orig_index = raw_nodes[i].orig_index;
            emitted[i] = 1;
            continue;
        }

        /* Cluster maximal contiguous chain/tree of elementwise nodes starting
         * at i: merge subsequent EW node j if all non-emitted EW predecessors
         * are in this cluster and intermediate outputs have no external uses. */
        uint8_t cluster[CJ_MAX_NODES];
        uint8_t cluster_len = 0;
        uint8_t in_cluster[CJ_MAX_NODES];
        memset(in_cluster, 0, sizeof(in_cluster));

        cluster[cluster_len++] = i;
        in_cluster[i] = 1;
        uint8_t cur_out = raw_nodes[i].output;

        for (uint8_t j = (uint8_t)(i + 1); j < raw_count; j++) {
            if (consumed[j] || emitted[j]) continue;
            if (is_absorbed_contraction[j] || raw_nodes[j].kind != CJ_STAGE_FUSED_EW) {
                /* Stop if a non-EW node consumes our current cluster output. */
                break;
            }
            /* Only extend if cur_out is consumed solely by j (keeps single-output
             * property and preserves topological order cleanly). */
            if (eff_uses[cur_out] != 1) {
                break;
            }
            int uses_cur = (raw_nodes[j].left == cur_out) ||
                           (!raw_nodes[j].is_unary && raw_nodes[j].right == cur_out);
            if (!uses_cur) {
                break;
            }
            /* Also ensure any other operand of j is already available (either
             * live-in or produced by an already emitted stage or in_cluster). */
            uint8_t other = (raw_nodes[j].left == cur_out) ?
                (raw_nodes[j].is_unary ? cur_out : raw_nodes[j].right) :
                raw_nodes[j].left;
            int8_t po = producer[other];
            if (po >= 0 && !emitted[po] && !in_cluster[po]) {
                break;
            }
            cluster[cluster_len++] = j;
            in_cluster[j] = 1;
            cur_out = raw_nodes[j].output;
        }

        /* Lower cluster into a CjFusedEwStage with compact local slots. */
        CjHybridStage *st = &out_plan->stages[out_plan->stage_count++];
        st->kind = CJ_STAGE_FUSED_EW;
        st->output_slot = cur_out;
        CjFusedEwStage *ew = &st->u.ew;
        ew->inplace_input_idx = CJ_SLOT_NONE;

        /* First pass: collect external inputs into ew->input_slots[]. */
        int8_t global_to_local[CJ_MAX_SLOTS];
        for (int s = 0; s < CJ_MAX_SLOTS; s++) {
            global_to_local[s] = -1;
        }
        for (uint8_t c = 0; c < cluster_len; c++) {
            const CjRawNode *rn = &raw_nodes[cluster[c]];
            int8_t pl = producer[rn->left];
            if (pl < 0 || !in_cluster[pl]) {
                int loc = cj_ew_stage_intern_input(ew, rn->left);
                if (loc < 0) return 0;
                global_to_local[rn->left] = (int8_t)loc;
            }
            if (!rn->is_unary) {
                int8_t pr = producer[rn->right];
                if (pr < 0 || !in_cluster[pr]) {
                    int loc = cj_ew_stage_intern_input(ew, rn->right);
                    if (loc < 0) return 0;
                    global_to_local[rn->right] = (int8_t)loc;
                }
            }
        }
        /* Second pass: assign local node output slots [input_count .. ]. */
        ew->node_count = cluster_len;
        for (uint8_t c = 0; c < cluster_len; c++) {
            const CjRawNode *rn = &raw_nodes[cluster[c]];
            uint8_t out_loc = (uint8_t)(ew->input_count + c);
            int8_t l_loc = global_to_local[rn->left];
            int8_t r_loc = rn->is_unary ? l_loc : global_to_local[rn->right];
            if (l_loc < 0 || r_loc < 0) {
                return 0;
            }
            ew->nodes[c].op = rn->ew_op;
            ew->nodes[c].left = (uint8_t)l_loc;
            ew->nodes[c].right = (uint8_t)r_loc;
            ew->nodes[c].output = out_loc;
            global_to_local[rn->output] = (int8_t)out_loc;
            emitted[cluster[c]] = 1;
            if (rn->is_inplace && c + 1 == cluster_len) {
                ew->is_inplace = 1;
                ew->inplace_input_idx = (uint8_t)l_loc;
            }
        }
        ew->output_slot = (uint8_t)(ew->input_count + ew->node_count - 1);
    }

    /* Pass 3: Compute last-use release masks across the final emitted stages. */
    int8_t last_use[CJ_MAX_SLOTS];
    for (int s = 0; s < CJ_MAX_SLOTS; s++) {
        last_use[s] = -1;
    }
    for (uint8_t s = 0; s < out_plan->stage_count; s++) {
        const CjHybridStage *st = &out_plan->stages[s];
        if (st->kind == CJ_STAGE_FUSED_EW) {
            for (uint8_t k = 0; k < st->u.ew.input_count; k++) {
                last_use[st->u.ew.input_slots[k]] = (int8_t)s;
            }
        }
        else if (st->kind == CJ_STAGE_CONTRACTION) {
            last_use[st->u.contraction.lhs_slot] = (int8_t)s;
            last_use[st->u.contraction.rhs_slot] = (int8_t)s;
            if (st->u.contraction.accum_slot != CJ_SLOT_NONE)
                last_use[st->u.contraction.accum_slot] = (int8_t)s;
            if (st->u.contraction.alpha_slot != CJ_SLOT_NONE)
                last_use[st->u.contraction.alpha_slot] = (int8_t)s;
            if (st->u.contraction.beta_slot != CJ_SLOT_NONE)
                last_use[st->u.contraction.beta_slot] = (int8_t)s;
        }
        else {
            last_use[st->u.native.left] = (int8_t)s;
            if (!st->u.native.is_unary) {
                last_use[st->u.native.right] = (int8_t)s;
            }
        }
    }
    for (uint8_t s = 0; s < out_plan->stage_count; s++) {
        uint8_t out_s = out_plan->stages[s].output_slot;
        if (out_s == final_output_slot) {
            continue;
        }
        int8_t lu = last_use[out_s];
        if (lu >= (int8_t)s && lu < (int8_t)out_plan->stage_count) {
            out_plan->stage_release_mask[lu] |= (UINT64_C(1) << out_s);
        }
        else {
            out_plan->stage_release_mask[s] |= (UINT64_C(1) << out_s);
        }
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* CROSSJIT_RUNTIME_CJ_GRAPH_H */
