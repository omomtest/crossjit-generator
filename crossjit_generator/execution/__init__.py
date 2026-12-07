"""Bounded execution synthesis; descriptors contain no extension objects."""
from .model import ExecutionLimits, Primitive, STANDARD_PRIMITIVES, ScalarLoop, ScalarType
from .c import generate_backend_header, generate_execution_header

__all__ = [
    'ExecutionLimits',
    'Primitive',
    'STANDARD_PRIMITIVES',
    'ScalarLoop',
    'ScalarType',
    'generate_backend_header',
    'generate_execution_header',
]
