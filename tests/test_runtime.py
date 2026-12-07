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
