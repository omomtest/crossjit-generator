import shutil
import subprocess
import pytest

from crossjit_generator.runtime import runtime_include_dir


def test_runtime_headers_compile_standalone(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')
    src = tmp_path / 'check_runtime.c'
    src.write_text(
        '#include "cj_llvm_orc.h"\n'
        'int main(void) {\n'
        '    CjTierBKernelKey key = {0};\n'
        '    key.dtype_kind = CJ_DTYPE_F64;\n'
        '    key.nodes[0].op = CJ_OP_ADD;\n'
        '    return (int)key.dtype_kind;\n'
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


def test_simd_and_loader_headers_compile_and_run(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')
    src = tmp_path / 'check_simd_loader.c'
    exe = tmp_path / 'check_simd_loader'
    src.write_text(
        '#include <math.h>\n'
        '#include "cj_simd.h"\n'
        '#include "cj_loader.h"\n'
        'int main(void) {\n'
        '    CjTierBLoader loader = {0};\n'
        '    (void)loader;\n'
        '    double a[4] = {1.0, 2.0, 3.0, 4.0};\n'
        '    double b[4] = {10.0, 20.0, 30.0, 40.0};\n'
        '    double out[4] = {0};\n'
        '    CjKernelNode nodes[1] = {{CJ_OP_ADD, 0, 1, 2}};\n'
        '    const void *inputs[2] = {a, b};\n'
        '    intptr_t in_strides[2] = {(intptr_t)sizeof(double), (intptr_t)sizeof(double)};\n'
        '    intptr_t dims[1] = {4};\n'
        '    intptr_t out_strides[1] = {(intptr_t)sizeof(double)};\n'
        '    CjKernelExecCtx ctx = {0};\n'
        '    ctx.nodes = nodes;\n'
        '    ctx.node_count = 1;\n'
        '    ctx.input_count = 2;\n'
        '    ctx.output_slot = 2;\n'
        '    ctx.dtype_kind = CJ_DTYPE_F64;\n'
        '    ctx.elem_bytes = (intptr_t)sizeof(double);\n'
        '    ctx.inputs = inputs;\n'
        '    ctx.input_strides = in_strides;\n'
        '    ctx.stride_row_len = 1;\n'
        '    ctx.ndim = 1;\n'
        '    ctx.dimensions = dims;\n'
        '    ctx.out = out;\n'
        '    ctx.out_strides = out_strides;\n'
        '    ctx.size = 4;\n'
        '    if (!cj_kernel_exec_tiera_simd(&ctx)) return 1;\n'
        '    for (int i = 0; i < 4; i++) {\n'
        '        if (fabs(out[i] - (a[i] + b[i])) > 1e-12) return 2;\n'
        '    }\n'
        '    return 0;\n'
        '}\n'
    )
    res = subprocess.run(
        [
            cc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
            f'-I{runtime_include_dir()}',
            str(src), '-lm', '-o', str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
