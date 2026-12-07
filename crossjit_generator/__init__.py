"""CrossJIT Execution Synthesizer, Shared Runtime, and Declarative ABI Generator."""
from .abi import (
    OperationSpec,
    ProviderAbiSpec,
    ProviderCallbacks,
    SemanticSummarySpec,
    generate_provider_abi_header,
)
from .execution import (
    ExecutionLimits,
    Primitive,
    STANDARD_PRIMITIVES,
    ScalarLoop,
    ScalarType,
    generate_backend_header,
    generate_execution_header,
)
from .runtime import (
    build_llvm_orc_library,
    llvm_orc_source_path,
    runtime_dir,
    runtime_include_dir,
    shared_library_name,
)

__version__ = '0.4.0.dev0'

__all__ = [
    'ExecutionLimits',
    'OperationSpec',
    'Primitive',
    'ProviderAbiSpec',
    'ProviderCallbacks',
    'STANDARD_PRIMITIVES',
    'ScalarLoop',
    'ScalarType',
    'SemanticSummarySpec',
    '__version__',
    'build_llvm_orc_library',
    'generate_backend_header',
    'generate_execution_header',
    'generate_provider_abi_header',
    'llvm_orc_source_path',
    'runtime_dir',
    'runtime_include_dir',
    'shared_library_name',
]
