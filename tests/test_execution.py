import shutil
import subprocess
import pytest

from crossjit_generator.execution import (
    ExecutionLimits,
    Primitive,
    STANDARD_PRIMITIVES,
    ScalarLoop,
    ScalarType,
    generate_backend_header,
    generate_execution_header,
)


def test_default_execution_header_uses_standard_primitives():
    header = generate_execution_header()
    assert '#define CJ_MAX_NODES 12' in header
    assert '#define CJ_MAX_INPUTS 16' in header
    for prim in STANDARD_PRIMITIVES:
        assert f'CJ_OP_{prim.name} = {prim.code},' in header
    assert 'cj_synthesize_plan' in header


def test_pyroaring_compatible_call_signature():
    loops = (
        ScalarLoop('u32', ScalarType('unsigned', 32), (Primitive('ADD', 0, 'left + right'),)),
    )
    header = generate_execution_header(ExecutionLimits(), loops)
    assert 'CJ_OP_ADD = 0,' in header
    assert 'cj_execute_plan' in header


def test_backend_header_generation():
    header = generate_backend_header(index_type='intptr_t')
    assert 'intptr_t' in header


def test_execution_header_compiles_cleanly(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')
    hdr = tmp_path / 'generated_crossjit_execution.h'
    hdr.write_text(generate_execution_header())
    src = tmp_path / 'check.c'
    src.write_text(
        '#include "generated_crossjit_execution.h"\n'
        'int main(void) {\n'
        '    CjExecutionDescription d = {0};\n'
        '    CjExecutionPlan p = {0};\n'
        '    return cj_synthesize_plan(&d, &p);\n'
        '}\n'
    )
    res = subprocess.run(
        [cc, '-std=c11', '-Wall', '-Wextra', '-Werror', f'-I{tmp_path}', '-fsyntax-only', str(src)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
