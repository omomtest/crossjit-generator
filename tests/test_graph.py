"""Unit tests for the CrossJIT unified hybrid graph IR & optimizer (cj_graph.h)."""
from pathlib import Path
import shutil
import subprocess
import pytest


RUNTIME_DIR = Path(__file__).resolve().parents[1] / 'crossjit_generator' / 'runtime'


def test_cj_graph_contraction_absorption_and_ew_clustering(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')

    src = tmp_path / 'test_cj_graph.c'
    exe = tmp_path / 'test_cj_graph'
    src.write_text(r'''
#include <assert.h>
#include <stdio.h>
#include "cj_graph.h"

/* Test 1: gemm: alpha * A @ B + beta * C -> 1 single CONTRACTION stage */
static void test_gemm_absorption(void) {
    /* Inputs: 0=alpha(sc), 1=A, 2=B, 3=beta(sc), 4=C */
    CjRawNode raw[4] = {
        { CJ_STAGE_FUSED_EW, CJ_OP_MULTIPLY, 0, 0, 0, 1, 5, 0, 0 },      /* t5 = alpha * A */
        { CJ_STAGE_CONTRACTION, 0, 0, 0, 5, 2, 6, 10, 1 },               /* t6 = t5 @ B */
        { CJ_STAGE_FUSED_EW, CJ_OP_MULTIPLY, 0, 0, 3, 4, 7, 0, 2 },      /* t7 = beta * C */
        { CJ_STAGE_FUSED_EW, CJ_OP_ADD, 0, 0, 6, 7, 8, 0, 3 },           /* t8 = t6 + t7 */
    };
    CjHybridPlan plan;
    uint32_t scalar_mask = (1u << 0) | (1u << 3);
    assert(cj_hybrid_build_plan(5, scalar_mask, 0, raw, 4, 8, 1, &plan) == 1);
    assert(plan.stage_count == 1);
    assert(plan.stages[0].kind == CJ_STAGE_CONTRACTION);
    assert(plan.stages[0].output_slot == 8);
    const CjContractionStage *c = &plan.stages[0].u.contraction;
    assert(c->lhs_slot == 1);
    assert(c->rhs_slot == 2);
    assert(c->alpha_slot == 0);
    assert(c->beta_slot == 3);
    assert(c->accum_slot == 4);
    assert(c->has_beta_one == 0);
    assert(c->is_inplace_accum == 0);
    assert(c->neg_product == 0);
}

/* Test 2: gemver / mvt inplace: w += alpha * A @ x -> 1 inplace CONTRACTION stage */
static void test_inplace_gemv_absorption(void) {
    /* Inputs: 0=w, 1=alpha(sc), 2=A, 3=x */
    CjRawNode raw[3] = {
        { CJ_STAGE_FUSED_EW, CJ_OP_MULTIPLY, 0, 0, 1, 2, 4, 0, 0 },      /* t4 = alpha * A */
        { CJ_STAGE_CONTRACTION, 0, 0, 0, 4, 3, 5, 10, 1 },               /* t5 = t4 @ x */
        { CJ_STAGE_FUSED_EW, CJ_OP_ADD, 0, 1, 0, 5, 6, 0, 2 },           /* w += t5 */
    };
    CjHybridPlan plan;
    uint32_t scalar_mask = (1u << 1);
    assert(cj_hybrid_build_plan(4, scalar_mask, 0, raw, 3, 6, 1, &plan) == 1);
    assert(plan.stage_count == 1);
    assert(plan.stages[0].kind == CJ_STAGE_CONTRACTION);
    const CjContractionStage *c = &plan.stages[0].u.contraction;
    assert(c->lhs_slot == 2);
    assert(c->rhs_slot == 3);
    assert(c->alpha_slot == 1);
    assert(c->accum_slot == 0);
    assert(c->has_beta_one == 1);
    assert(c->is_inplace_accum == 1);
}

/* Test 3: epilogue fusion without absorption: relu(x @ W + b) -> CONTRACTION + 2-node FUSED_EW */
static void test_epilogue_ew_clustering(void) {
    /* Inputs: 0=x, 1=W, 2=b, 3=zero(sc) */
    CjRawNode raw[3] = {
        { CJ_STAGE_CONTRACTION, 0, 0, 0, 0, 1, 4, 10, 0 },               /* t4 = x @ W */
        { CJ_STAGE_FUSED_EW, CJ_OP_ADD, 0, 0, 4, 2, 5, 0, 1 },           /* t5 = t4 + b */
        { CJ_STAGE_FUSED_EW, CJ_OP_MAXIMUM, 0, 0, 5, 3, 6, 0, 2 },       /* t6 = max(t5, 0) */
    };
    CjHybridPlan plan;
    uint32_t scalar_mask = (1u << 3);
    /* Mark 1D broadcast bias b (slot 2) in non_accum_mask; even with
     * enable_blas_absorb=1, ADD + MAXIMUM fuse into 1 FUSED_EW stage */
    assert(cj_hybrid_build_plan(4, scalar_mask, UINT64_C(1) << 2, raw, 3, 6, 1, &plan) == 1);
    assert(plan.stage_count == 2);
    assert(plan.stages[0].kind == CJ_STAGE_CONTRACTION);
    assert(plan.stages[0].output_slot == 4);
    assert(plan.stages[1].kind == CJ_STAGE_FUSED_EW);
    assert(plan.stages[1].output_slot == 6);
    assert(plan.stages[1].u.ew.node_count == 2);
    assert(plan.stages[1].u.ew.input_count == 3); /* t4, b, zero */
    assert(plan.stages[1].u.ew.nodes[0].op == CJ_OP_ADD);
    assert(plan.stages[1].u.ew.nodes[1].op == CJ_OP_MAXIMUM);
    /* t4 must be released after stage 1 */
    assert((plan.stage_release_mask[1] & (UINT64_C(1) << 4)) != 0);
}

int main(void) {
    test_gemm_absorption();
    test_inplace_gemv_absorption();
    test_epilogue_ew_clustering();
    printf("OK\n");
    return 0;
}
''')
    res = subprocess.run(
        [cc, '-std=c11', '-Wall', '-Wextra', '-Werror',
         f'-I{RUNTIME_DIR}', str(src), '-o', str(exe)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert 'OK' in run.stdout
