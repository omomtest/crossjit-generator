import crossjit_generator
from crossjit_generator import runtime


def test_package_exports():
    assert crossjit_generator.__version__.startswith('0.4.')
    assert callable(crossjit_generator.generate_execution_header)
    assert callable(crossjit_generator.generate_provider_abi_header)
    assert callable(crossjit_generator.build_llvm_orc_library)


def test_runtime_assets_exist():
    inc = runtime.runtime_include_dir()
    assert (inc / 'cj_ir.h').is_file()
    assert (inc / 'cj_llvm_orc.h').is_file()
    assert runtime.llvm_orc_source_path().is_file()
