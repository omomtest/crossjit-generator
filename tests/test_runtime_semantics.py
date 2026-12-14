"""Execution-level semantic tests for crossjit-generator's shared runtime.

Verifies that:
1. cj_dispatch.h compiles cleanly standalone without Python/NumPy headers.
2. libcrossjit_llvm compiles directly from crossjit-generator and executes
   1D, 2D, and counted-loop kernels with exact IEEE 754-2019 semantics
   (including NaN propagation and signed-zero ordering for min/max).
"""
import ctypes
import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from crossjit_generator.runtime import (
    build_llvm_orc_library,
    runtime_include_dir,
)

CJ_MAX_NODES = 24
CJ_OP_ADD = 0
CJ_OP_SUBTRACT = 1
CJ_OP_MULTIPLY = 2
CJ_OP_TRUE_DIVIDE = 3
CJ_OP_NEGATIVE = 4
CJ_OP_MINIMUM = 5
CJ_OP_MAXIMUM = 6
CJ_OP_SQRT = 7
CJ_OP_SQUARE = 8
CJ_OP_ABS = 9
CJ_OP_EXP = 10
CJ_OP_TANH = 11

CJ_STEP_KERNEL = 1
CJ_STEP_EXT_CALL = 2

CJ_DTYPE_F64 = 0
CJ_DTYPE_F32 = 1
CJ_DTYPE_I32 = 2
CJ_DTYPE_I64 = 3


class CjKernelNode(ctypes.Structure):
    _fields_ = [
        ('op', ctypes.c_uint8),
        ('left', ctypes.c_uint8),
        ('right', ctypes.c_uint8),
        ('output', ctypes.c_uint8),
    ]


class CjTierBKernelKey(ctypes.Structure):
    _fields_ = [
        ('nodes', CjKernelNode * CJ_MAX_NODES),
        ('node_count', ctypes.c_uint8),
        ('input_count', ctypes.c_uint8),
        ('output_slot', ctypes.c_uint8),
        ('dtype_kind', ctypes.c_uint8),
        ('scalar_mask', ctypes.c_uint32),
        ('contig_input_mask', ctypes.c_uint32),
        ('out_is_contig', ctypes.c_uint8),
        ('is_2d', ctypes.c_uint8),
        ('allow_out_alias', ctypes.c_uint8),
        ('loop_carried_input', ctypes.c_uint8),
        ('is_reduction', ctypes.c_uint8),
        ('is_scalar_ordered', ctypes.c_uint8),
    ]


CjExtCallFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


class CjGraphStepDesc(ctypes.Structure):
    _fields_ = [
        ('kind', ctypes.c_uint8),
        ('kernel', CjTierBKernelKey),
    ]


class CjGraphStepRuntime(ctypes.Structure):
    _fields_ = [
        ('ext_fn', ctypes.c_void_p),
        ('ext_args', ctypes.c_void_p),
        ('inputs', ctypes.POINTER(ctypes.c_void_p)),
        ('strides', ctypes.POINTER(ctypes.c_ssize_t)),
        ('out', ctypes.c_void_p),
        ('out_stride', ctypes.c_ssize_t),
        ('size', ctypes.c_ssize_t),
    ]


CjGraphFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(CjGraphStepRuntime))


CjTierBRowFn = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.c_void_p,
    ctypes.c_ssize_t,
    ctypes.c_ssize_t,
)

CjTierB2DFn = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.c_void_p,
    ctypes.c_ssize_t,
    ctypes.c_ssize_t,
    ctypes.c_ssize_t,
    ctypes.c_ssize_t,
)


def _find_llvm_config():
    for candidate in (
        shutil.which('llvm-config'),
        '/opt/homebrew/opt/llvm@21/bin/llvm-config',
        '/opt/homebrew/opt/llvm/bin/llvm-config',
        '/usr/local/opt/llvm@21/bin/llvm-config',
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


@pytest.fixture(scope='module')
def llvm_lib(tmp_path_factory):
    llvm_cfg = _find_llvm_config()
    if not llvm_cfg:
        pytest.skip('llvm-config not available')
    out_dir = tmp_path_factory.mktemp('cj_llvm_lib')
    lib_path = build_llvm_orc_library(out_dir, llvm_config=llvm_cfg)
    lib = ctypes.CDLL(str(lib_path))
    lib.cj_tierb_get_or_compile.argtypes = [ctypes.POINTER(CjTierBKernelKey)]
    lib.cj_tierb_get_or_compile.restype = ctypes.c_void_p
    lib.cj_tierb_get_or_compile_2d.argtypes = [ctypes.POINTER(CjTierBKernelKey)]
    lib.cj_tierb_get_or_compile_2d.restype = ctypes.c_void_p
    lib.cj_tierb_compile_graph.argtypes = [ctypes.POINTER(CjGraphStepDesc), ctypes.c_uint8]
    lib.cj_tierb_compile_graph.restype = ctypes.c_void_p
    return lib


def test_dispatch_header_compiles_standalone(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')
    src = tmp_path / 'check_dispatch.c'
    src.write_text(
        '#include "cj_dispatch.h"\n'
        'static int dummy_kernel(const CjKernelExecCtx *ctx) { return ctx != NULL; }\n'
        'int main(void) {\n'
        '    CjDispatchTable dt = {0};\n'
        '    CjKernelExecCtx ctx = {0};\n'
        '    return cj_dispatch_execute(&dt, &ctx, dummy_kernel, NULL, NULL, NULL, NULL) == 1 ? 0 : 1;\n'
        '}\n'
    )
    res = subprocess.run(
        [
            cc, '-std=c11', '-Wall', '-Wextra', '-Werror',
            f'-I{runtime_include_dir()}',
            '-fsyntax-only', str(src),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    ('dtype_kind', 'ctype', 'fmt', 'elem_bytes'),
    [
        (CJ_DTYPE_F32, ctypes.c_float, 'f', 4),
        (CJ_DTYPE_F64, ctypes.c_double, 'd', 8),
    ],
)
@pytest.mark.parametrize('op', [CJ_OP_MINIMUM, CJ_OP_MAXIMUM])
def test_llvm_minmax_nan_and_signed_zero_bit_exact(llvm_lib, dtype_kind, ctype, fmt, elem_bytes, op):
    key = CjTierBKernelKey()
    key.nodes[0] = CjKernelNode(op=op, left=0, right=1, output=2)
    key.node_count = 1
    key.input_count = 2
    key.output_slot = 2
    key.dtype_kind = dtype_kind
    key.scalar_mask = 0
    key.contig_input_mask = 0b11
    key.out_is_contig = 1
    key.is_2d = 0

    fn_addr = llvm_lib.cj_tierb_get_or_compile(ctypes.byref(key))
    assert fn_addr, 'failed to compile min/max kernel'
    fn = CjTierBRowFn(fn_addr)

    a_vals = [0.0, -0.0, 1.0, float('nan'), -2.0, float('inf'), 0.0, -0.0]
    b_vals = [-0.0, 0.0, float('nan'), 1.0, 3.0, float('nan'), 0.0, -0.0]
    n = len(a_vals)
    a_buf = (ctype * n)(*a_vals)
    b_buf = (ctype * n)(*b_vals)
    out_buf = (ctype * n)()

    inputs = (ctypes.c_void_p * 2)(ctypes.addressof(a_buf), ctypes.addressof(b_buf))
    strides = (ctypes.c_ssize_t * 2)(elem_bytes, elem_bytes)
    fn(inputs, strides, ctypes.addressof(out_buf), elem_bytes, n)

    for i, (av, bv) in enumerate(zip(a_vals, b_vals)):
        got = out_buf[i]
        if math.isnan(av) or math.isnan(bv):
            assert math.isnan(got), f'index {i}: expected NaN for ({av}, {bv}), got {got}'
        elif av == 0.0 and bv == 0.0:
            got_neg = math.copysign(1.0, got) < 0.0
            a_neg = math.copysign(1.0, av) < 0.0
            b_neg = math.copysign(1.0, bv) < 0.0
            want_neg = (a_neg or b_neg) if op == CJ_OP_MINIMUM else (a_neg and b_neg)
            assert got_neg == want_neg, f'index {i}: signed-zero mismatch for ({av}, {bv})'
        else:
            want = min(av, bv) if op == CJ_OP_MINIMUM else max(av, bv)
            assert struct.pack(fmt, got) == struct.pack(fmt, want)


@pytest.mark.parametrize(
    ('dtype_kind', 'ctype', 'elem_bytes'),
    [
        (CJ_DTYPE_I32, ctypes.c_int32, 4),
        (CJ_DTYPE_I64, ctypes.c_int64, 8),
    ],
)
def test_llvm_integer_dag_and_2d_sunk_loop(llvm_lib, dtype_kind, ctype, elem_bytes):
    # DAG: (a + b) * c on 2D array (rows=4, cols=8)
    key = CjTierBKernelKey()
    key.nodes[0] = CjKernelNode(op=CJ_OP_ADD, left=0, right=1, output=3)
    key.nodes[1] = CjKernelNode(op=CJ_OP_MULTIPLY, left=3, right=2, output=4)
    key.node_count = 2
    key.input_count = 3
    key.output_slot = 4
    key.dtype_kind = dtype_kind
    key.scalar_mask = 0b100  # c is scalar
    key.contig_input_mask = 0b011
    key.out_is_contig = 1
    key.is_2d = 1

    fn_addr = llvm_lib.cj_tierb_get_or_compile_2d(ctypes.byref(key))
    assert fn_addr, 'failed to compile 2D integer DAG kernel'
    fn = CjTierB2DFn(fn_addr)

    rows, cols = 4, 8
    n = rows * cols
    a_buf = (ctype * n)(*range(1, n + 1))
    b_buf = (ctype * n)(*(i * 2 - 10 for i in range(n)))
    c_val = ctype(3)
    out_buf = (ctype * n)()

    inputs = (ctypes.c_void_p * 3)(
        ctypes.addressof(a_buf), ctypes.addressof(b_buf), ctypes.addressof(c_val)
    )
    in_st = (ctypes.c_ssize_t * 3)(elem_bytes, elem_bytes, 0)
    out_st = (ctypes.c_ssize_t * 3)(cols * elem_bytes, cols * elem_bytes, 0)
    fn(inputs, in_st, out_st, ctypes.addressof(out_buf), elem_bytes, cols * elem_bytes, rows, cols)

    for i in range(n):
        assert out_buf[i] == (a_buf[i] + b_buf[i]) * 3


def test_llvm_2d_loop_over_dag_inplace_accumulation(llvm_lib):
    # Generic 2D Loop-over-DAG (syr2k-style):
    # for k in range(M):
    #     c[m] += A[m, k] * alpha * B[i, k] + B[m, k] * alpha * A[i, k]
    # Inputs: 0=c(out), 1=A_col, 2=B_sc, 3=B_col, 4=A_sc, 5=alpha
    key = CjTierBKernelKey()
    key.nodes[0] = CjKernelNode(op=CJ_OP_MULTIPLY, left=1, right=5, output=6)
    key.nodes[1] = CjKernelNode(op=CJ_OP_MULTIPLY, left=6, right=2, output=7)
    key.nodes[2] = CjKernelNode(op=CJ_OP_MULTIPLY, left=3, right=5, output=8)
    key.nodes[3] = CjKernelNode(op=CJ_OP_MULTIPLY, left=8, right=4, output=9)
    key.nodes[4] = CjKernelNode(op=CJ_OP_ADD, left=7, right=9, output=10)
    key.nodes[5] = CjKernelNode(op=CJ_OP_ADD, left=0, right=10, output=11)
    key.node_count = 6
    key.input_count = 6
    key.output_slot = 11
    key.dtype_kind = CJ_DTYPE_F64
    key.scalar_mask = (1 << 2) | (1 << 4) | (1 << 5)
    key.contig_input_mask = (1 << 0)
    key.out_is_contig = 1
    key.is_2d = 1
    key.allow_out_alias = 1

    fn_addr = llvm_lib.cj_tierb_get_or_compile_2d(ctypes.byref(key))
    assert fn_addr, 'failed to compile 2D Loop-over-DAG in-place kernel'
    fn = CjTierB2DFn(fn_addr)

    N, M = 10, 7
    row_i = 6
    m_len = row_i + 1
    alpha = ctypes.c_double(1.5)
    A = (ctypes.c_double * (N * M))(*(float((r * 3 + c + 1) % 11) for r in range(N) for c in range(M)))
    B = (ctypes.c_double * (N * M))(*(float((r * 5 + c + 2) % 13) for r in range(N) for c in range(M)))
    c_got = (ctypes.c_double * m_len)(*(float(m + 1) for m in range(m_len)))
    c_ref = [float(m + 1) for m in range(m_len)]

    for k in range(M):
        a0 = 1.5 * B[row_i * M + k]
        a1 = 1.5 * A[row_i * M + k]
        for m in range(m_len):
            c_ref[m] += A[m * M + k] * a0 + B[m * M + k] * a1

    inputs = (ctypes.c_void_p * 6)(
        ctypes.addressof(c_got),
        ctypes.addressof(A),
        ctypes.addressof(B) + row_i * M * 8,
        ctypes.addressof(B),
        ctypes.addressof(A) + row_i * M * 8,
        ctypes.addressof(alpha),
    )
    in_st = (ctypes.c_ssize_t * 6)(8, M * 8, 0, M * 8, 0, 0)
    out_st = (ctypes.c_ssize_t * 6)(0, 8, 8, 8, 8, 0)
    fn(inputs, in_st, out_st, ctypes.addressof(c_got), 8, 0, M, m_len)

    for m in range(m_len):
        assert abs(c_got[m] - c_ref[m]) < 1e-12, f'm={m}: got {c_got[m]} vs ref {c_ref[m]}'


def test_llvm_loop_carried_recurrence_and_tanh_reduction(llvm_lib):
    # 1) Register-carried recurrence: a[k] = (a[k] + prev) / 9.0
    key = CjTierBKernelKey()
    key.nodes[0] = CjKernelNode(op=CJ_OP_ADD, left=0, right=1, output=3)
    key.nodes[1] = CjKernelNode(op=CJ_OP_TRUE_DIVIDE, left=3, right=2, output=4)
    key.node_count = 2
    key.input_count = 3
    key.output_slot = 4
    key.dtype_kind = CJ_DTYPE_F64
    key.scalar_mask = (1 << 1) | (1 << 2)
    key.contig_input_mask = (1 << 0)
    key.out_is_contig = 1
    key.allow_out_alias = 1
    key.loop_carried_input = 2  # slot 1 = prev

    fn_addr = llvm_lib.cj_tierb_get_or_compile(ctypes.byref(key))
    assert fn_addr, 'failed to compile recurrence kernel'
    fn = CjTierBRowFn(fn_addr)

    n = 16
    arr = (ctypes.c_double * n)(*(float(i + 1) for i in range(n)))
    ref = [float(i + 1) for i in range(n)]
    for k in range(1, n):
        ref[k] = (ref[k] + ref[k - 1]) / 9.0

    c_val = ctypes.c_double(9.0)
    base_ptr = ctypes.addressof(arr) + 8
    prev_ptr = ctypes.addressof(arr)
    inputs = (ctypes.c_void_p * 3)(base_ptr, prev_ptr, ctypes.addressof(c_val))
    strides = (ctypes.c_ssize_t * 3)(8, 0, 0)
    fn(inputs, strides, base_ptr, 8, n - 1)
    for k in range(n):
        assert abs(arr[k] - ref[k]) < 1e-13

    # 2) Scalar reduction with tanh: acc += tanh(x[k])
    rkey = CjTierBKernelKey()
    rkey.nodes[0] = CjKernelNode(op=CJ_OP_TANH, left=0, right=0, output=2)
    rkey.nodes[1] = CjKernelNode(op=CJ_OP_ADD, left=1, right=2, output=3)
    rkey.node_count = 2
    rkey.input_count = 2
    rkey.output_slot = 3
    rkey.dtype_kind = CJ_DTYPE_F64
    rkey.scalar_mask = (1 << 1)
    rkey.contig_input_mask = (1 << 0)
    rkey.loop_carried_input = 2
    rkey.is_reduction = 1
    rkey.is_scalar_ordered = 1

    rfn_addr = llvm_lib.cj_tierb_get_or_compile(ctypes.byref(rkey))
    assert rfn_addr, 'failed to compile tanh reduction kernel'
    rfn = CjTierBRowFn(rfn_addr)

    x_buf = (ctypes.c_double * n)(*(0.1 * i - 0.5 for i in range(n)))
    acc_in = ctypes.c_double(1.25)
    acc_out = ctypes.c_double(0.0)
    rinputs = (ctypes.c_void_p * 2)(ctypes.addressof(x_buf), ctypes.addressof(acc_in))
    rstrides = (ctypes.c_ssize_t * 2)(8, 0)
    rfn(rinputs, rstrides, ctypes.addressof(acc_out), 0, n)
    expected_acc = 1.25 + sum(math.tanh(0.1 * i - 0.5) for i in range(n))
    assert abs(acc_out.value - expected_acc) < 1e-13


def test_llvm_mixed_graph_ext_call_plus_fused_kernel(llvm_lib):
    # Step 0: External native call (simulating BLAS dgemm writing tmp)
    # Step 1: Fused LLVM kernel: out = exp(tmp) + bias
    n = 12
    tmp_buf = (ctypes.c_double * n)()
    bias_buf = (ctypes.c_double * n)(*(float(i) * 0.25 for i in range(n)))
    out_buf = (ctypes.c_double * n)()

    @CjExtCallFn
    def fake_blas_step(_args):
        for i in range(n):
            tmp_buf[i] = 0.1 * (i + 1)
        return 1

    steps_desc = (CjGraphStepDesc * 2)()
    steps_desc[0].kind = CJ_STEP_EXT_CALL
    steps_desc[1].kind = CJ_STEP_KERNEL
    k = steps_desc[1].kernel
    k.nodes[0] = CjKernelNode(op=CJ_OP_EXP, left=0, right=0, output=2)
    k.nodes[1] = CjKernelNode(op=CJ_OP_ADD, left=2, right=1, output=3)
    k.node_count = 2
    k.input_count = 2
    k.output_slot = 3
    k.dtype_kind = CJ_DTYPE_F64
    k.contig_input_mask = 0b11
    k.out_is_contig = 1

    gfn_addr = llvm_lib.cj_tierb_compile_graph(steps_desc, 2)
    assert gfn_addr, 'failed to compile mixed CjGraphFn'
    gfn = CjGraphFn(gfn_addr)

    rt = (CjGraphStepRuntime * 2)()
    rt[0].ext_fn = ctypes.cast(fake_blas_step, ctypes.c_void_p)
    rt[0].ext_args = None
    in_ptrs = (ctypes.c_void_p * 2)(ctypes.addressof(tmp_buf), ctypes.addressof(bias_buf))
    in_st = (ctypes.c_ssize_t * 2)(8, 8)
    rt[1].inputs = in_ptrs
    rt[1].strides = in_st
    rt[1].out = ctypes.addressof(out_buf)
    rt[1].out_stride = 8
    rt[1].size = n

    rc = gfn(rt)
    assert rc == 1
    for i in range(n):
        want = math.exp(0.1 * (i + 1)) + i * 0.25
        assert abs(out_buf[i] - want) < 1e-12
