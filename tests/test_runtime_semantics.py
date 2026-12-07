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
    ]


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
