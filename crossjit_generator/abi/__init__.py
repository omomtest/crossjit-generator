"""Minimal declarative ABI v5 boilerplate generator for CrossJIT Providers."""
from .model import OperationSpec, ProviderAbiSpec, ProviderCallbacks, SemanticSummarySpec
from .c import generate_provider_abi_header

__all__ = [
    'OperationSpec',
    'ProviderAbiSpec',
    'ProviderCallbacks',
    'SemanticSummarySpec',
    'generate_provider_abi_header',
]
