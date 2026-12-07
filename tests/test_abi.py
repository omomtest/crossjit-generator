from pathlib import Path
import shutil
import subprocess
import pytest

from crossjit_generator.abi import (
    OperationSpec,
    ProviderAbiSpec,
    ProviderCallbacks,
    SemanticSummarySpec,
    generate_provider_abi_header,
)


def _sample_spec() -> ProviderAbiSpec:
    summary = SemanticSummarySpec(
        mutation='none',
        result_alias='fresh',
        materialization='virtualizable',
        replayability='replayable',
        may_raise=True,
        exact_result_type_expr='sample_type',
    )
    return ProviderAbiSpec(
        prefix='sample_cj',
        provider_name='sample',
        abi_version=5,
        supports_single_node_regions=True,
        operations=(
            OperationSpec(
                name='bit_or',
                kind='binary',
                op_expr='NB_OR',
                left_type_expr='sample_type',
                right_type_expr='sample_type',
                summary=summary,
            ),
            OperationSpec(
                name='neg',
                kind='unary',
                op_expr='PYJIT_UNARY_NEGATIVE',
                left_type_expr='sample_type',
                summary=summary,
            ),
            OperationSpec(
                name='lt',
                kind='compare',
                op_expr='Py_LT',
                left_type_expr='sample_type',
                right_type_expr='sample_type',
                summary=summary,
            ),
            OperationSpec(
                name='custom_fn',
                kind='callable',
                callable_expr='sample_callable',
                operand_count=1,
                summary=summary,
            ),
        ),
        callbacks=ProviderCallbacks(
            prepare_region='sample_prepare',
            lower_guards='sample_lower_guards',
            lower_region='sample_lower_region',
            run_guards='sample_run_guards',
            run_region='sample_run_region',
            destroy_contract='sample_destroy_contract',
            destroy_guard_plan='sample_destroy_guard_plan',
            destroy_exec_plan='sample_destroy_exec_plan',
            run_guarded_region='sample_run_guarded',
            run_store_region='sample_run_store',
        ),
    )


def test_declarative_abi_generation_deterministic():
    spec = _sample_spec()
    h1 = generate_provider_abi_header(spec)
    h2 = generate_provider_abi_header(spec)
    assert h1 == h2
    assert '#define SAMPLE_CJ_ABI_VERSION 5u' in h1
    assert '#define SAMPLE_CJ_KEY_COUNT 4u' in h1
    assert 'SAMPLE_CJ_SEM_BIT_OR = 1,' in h1
    assert 'SAMPLE_CJ_SEM_CUSTOM_FN = 4,' in h1
    assert 'spec->run_store_region = sample_run_store;' in h1
    assert 'spec->supports_single_node_regions = 1;' in h1


def test_declarative_abi_validation():
    with pytest.raises(ValueError):
        SemanticSummarySpec(mutation='invalid')
    with pytest.raises(ValueError):
        OperationSpec(name='bad-name', kind='binary', left_type_expr='t', right_type_expr='t')
    with pytest.raises(ValueError):
        ProviderCallbacks(
            prepare_region='a', lower_guards='b', lower_region='c',
            run_guards='d', run_region='e', destroy_contract='f',
            destroy_guard_plan='g', destroy_exec_plan='h',
            prepare_counted_loop='p',  # missing run_counted_loop & destroy_loop_plan
        )


def test_generated_abi_header_compiles_against_cpython_jit_h(tmp_path):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('C compiler not available')
    workspace = Path(__file__).resolve().parents[2]
    install_inc = workspace / 'build' / 'install-v4' / 'include' / 'python3.16'
    if not (install_inc / 'cpython' / 'jit.h').is_file():
        pytest.skip('CPython ABI v5 headers not built at build/install-v4')

    hdr = tmp_path / 'generated_sample_abi.h'
    hdr.write_text(generate_provider_abi_header(_sample_spec()))
    src = tmp_path / 'check_abi.c'
    src.write_text(
        '#include <Python.h>\n'
        '#include <opcode.h>\n'
        'static PyTypeObject *sample_type = NULL;\n'
        'static PyObject *sample_callable = NULL;\n'
        'static PyJitResult sample_prepare(const PyJitRegionView *r, PyJitPrepareResult *res) { (void)r; (void)res; return PYJIT_RESULT_MISS; }\n'
        'static PyJitResult sample_lower_guards(const PyJitSpecializationView *s, PyJitGuardPlan **p) { (void)s; (void)p; return PYJIT_RESULT_MISS; }\n'
        'static PyJitResult sample_lower_region(const PyJitSpecializationView *s, PyJitExecPlan **p) { (void)s; (void)p; return PYJIT_RESULT_MISS; }\n'
        'static PyJitResult sample_run_guards(PyJitGuardPlan *p, PyObject *const *in, Py_ssize_t n) { (void)p; (void)in; (void)n; return PYJIT_RESULT_MISS; }\n'
        'static PyJitResult sample_run_region(PyJitExecPlan *p, PyObject *const *in, Py_ssize_t n, PyObject **out) { (void)p; (void)in; (void)n; (void)out; return PYJIT_RESULT_MISS; }\n'
        'static void sample_destroy_contract(void *c) { (void)c; }\n'
        'static void sample_destroy_guard_plan(PyJitGuardPlan *p) { (void)p; }\n'
        'static void sample_destroy_exec_plan(PyJitExecPlan *p) { (void)p; }\n'
        'static PyJitResult sample_run_guarded(PyJitGuardPlan *g, PyJitExecPlan *p, PyObject *const *in, Py_ssize_t n, PyJitResult *gs, PyObject **out) { (void)g; (void)p; (void)in; (void)n; (void)gs; (void)out; return PYJIT_RESULT_MISS; }\n'
        'static PyJitResult sample_run_store(PyJitGuardPlan *g, PyJitExecPlan *p, PyObject *const *in, Py_ssize_t n, const PyJitStoreTarget *t, PyJitResult *gs) { (void)g; (void)p; (void)in; (void)n; (void)t; (void)gs; return PYJIT_RESULT_MISS; }\n'
        '#include "generated_sample_abi.h"\n'
        'int check_build(void) {\n'
        '    PyJitProviderKey keys[SAMPLE_CJ_KEY_COUNT];\n'
        '    PyJitProviderSpec spec;\n'
        '    size_t n = sample_cj_fill_provider_keys(keys);\n'
        '    sample_cj_build_provider_spec(&spec, keys, n);\n'
        '    return (int)spec.key_count;\n'
        '}\n'
    )
    res = subprocess.run(
        [
            cc, '-std=c11', '-Wall', '-Wextra', '-Werror',
            f'-I{install_inc}', f'-I{tmp_path}',
            '-fsyntax-only', str(src),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
