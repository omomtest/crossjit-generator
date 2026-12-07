"""Minimal declarative specification model for CrossJIT ABI v5 Providers.

Providers declare their operations, exact type patterns, semantic summaries
(S_H), and callback bindings once in Python; `generate_provider_abi_header()`
synthesizes deterministic, warning-free C11 boilerplate for key tables,
`recognize()`, `project_semantics()`, and `PyJitProviderSpec` assembly.
"""
from dataclasses import dataclass, field
import re


def _c_ident(value: str, label: str = 'identifier') -> str:
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value):
        raise ValueError(f'invalid C {label}: {value!r}')
    return value


_MUTATION_MAP = {
    'none': 'PYJIT_MUTATION_NONE',
    'argument': 'PYJIT_MUTATION_ARGUMENT',
    'global': 'PYJIT_MUTATION_GLOBAL',
    'unknown': 'PYJIT_MUTATION_UNKNOWN',
}

_ALIAS_MAP = {
    'fresh': 'PYJIT_ALIAS_FRESH',
    'may_alias_argument': 'PYJIT_ALIAS_MAY_ALIAS_ARGUMENT',
    'unknown': 'PYJIT_ALIAS_UNKNOWN',
}

_MATERIALIZATION_MAP = {
    'virtualizable': 'PYJIT_MATERIALIZATION_VIRTUALIZABLE',
    'required': 'PYJIT_MATERIALIZATION_REQUIRED',
    'unknown': 'PYJIT_MATERIALIZATION_UNKNOWN',
}

_REPLAYABILITY_MAP = {
    'replayable': 'PYJIT_REPLAYABLE',
    'not_replayable': 'PYJIT_NOT_REPLAYABLE',
    'unknown': 'PYJIT_REPLAYABILITY_UNKNOWN',
}

_OP_KIND_MAP = {
    'binary': ('PYJIT_OPERATION_BINARY', 'PYJIT_KEY_BINARY'),
    'unary': ('PYJIT_OPERATION_UNARY', 'PYJIT_KEY_UNARY'),
    'compare': ('PYJIT_OPERATION_COMPARE', 'PYJIT_KEY_COMPARE'),
    'callable': ('PYJIT_OPERATION_CALL', 'PYJIT_KEY_CALLABLE'),
}


@dataclass(frozen=True)
class SemanticSummarySpec:
    """Declarative S_H projection for one operation or operation family."""
    mutation: str = 'none'
    result_alias: str = 'fresh'
    materialization: str = 'virtualizable'
    replayability: str = 'replayable'
    may_raise: bool = True
    may_call_host: bool = False
    may_release_gil: bool = False
    exact_result_type_expr: str = 'NULL'

    def __post_init__(self):
        if self.mutation not in _MUTATION_MAP:
            raise ValueError(f'unsupported mutation class: {self.mutation!r}')
        if self.result_alias not in _ALIAS_MAP:
            raise ValueError(f'unsupported alias class: {self.result_alias!r}')
        if self.materialization not in _MATERIALIZATION_MAP:
            raise ValueError(f'unsupported materialization class: {self.materialization!r}')
        if self.replayability not in _REPLAYABILITY_MAP:
            raise ValueError(f'unsupported replayability class: {self.replayability!r}')
        if not self.exact_result_type_expr.strip():
            raise ValueError('exact_result_type_expr must be a non-empty C expression')

    @property
    def c_mutation(self) -> str:
        return _MUTATION_MAP[self.mutation]

    @property
    def c_result_alias(self) -> str:
        return _ALIAS_MAP[self.result_alias]

    @property
    def c_materialization(self) -> str:
        return _MATERIALIZATION_MAP[self.materialization]

    @property
    def c_replayability(self) -> str:
        return _REPLAYABILITY_MAP[self.replayability]


@dataclass(frozen=True)
class OperationSpec:
    """One declarative operation entry in a CrossJIT Provider."""
    name: str
    kind: str
    op_expr: str = '0'
    left_type_expr: str = 'NULL'
    right_type_expr: str = 'NULL'
    callable_expr: str = 'NULL'
    operand_count: int | None = None
    result_count: int = 1
    allow_keywords: bool = False
    semantic_id: int | None = None
    summary: SemanticSummarySpec = field(default_factory=SemanticSummarySpec)

    def __post_init__(self):
        _c_ident(self.name, 'operation name')
        if self.kind not in _OP_KIND_MAP:
            raise ValueError(f'unsupported operation kind: {self.kind!r}')
        if self.kind in ('binary', 'compare'):
            if self.operand_count is not None and self.operand_count != 2:
                raise ValueError(f'{self.kind} operation must have operand_count == 2')
            if self.left_type_expr == 'NULL' or self.right_type_expr == 'NULL':
                raise ValueError(f'{self.kind} operation requires left_type_expr and right_type_expr')
        elif self.kind == 'unary':
            if self.operand_count is not None and self.operand_count != 1:
                raise ValueError('unary operation must have operand_count == 1')
            if self.left_type_expr == 'NULL':
                raise ValueError('unary operation requires left_type_expr')
        elif self.kind == 'callable':
            if self.callable_expr == 'NULL':
                raise ValueError('callable operation requires callable_expr')
        if self.result_count < 1 or self.result_count > 4:
            raise ValueError('result_count must be between 1 and 4')
        if self.semantic_id is not None and self.semantic_id <= 0:
            raise ValueError('semantic_id must be a positive integer')

    @property
    def effective_operand_count(self) -> int | None:
        if self.operand_count is not None:
            return self.operand_count
        if self.kind in ('binary', 'compare'):
            return 2
        if self.kind == 'unary':
            return 1
        return None

    @property
    def c_operation_kind(self) -> str:
        return _OP_KIND_MAP[self.kind][0]

    @property
    def c_key_kind(self) -> str:
        return _OP_KIND_MAP[self.kind][1]


@dataclass(frozen=True)
class ProviderCallbacks:
    """C callback function names wired into `PyJitProviderSpec`."""
    prepare_region: str
    lower_guards: str
    lower_region: str
    run_guards: str
    run_region: str
    destroy_contract: str
    destroy_guard_plan: str
    destroy_exec_plan: str
    run_guarded_region: str | None = None
    run_store_region: str | None = None
    prepare_counted_loop: str | None = None
    run_counted_loop: str | None = None
    destroy_loop_plan: str | None = None

    def __post_init__(self):
        required = (
            'prepare_region', 'lower_guards', 'lower_region',
            'run_guards', 'run_region', 'destroy_contract',
            'destroy_guard_plan', 'destroy_exec_plan',
        )
        for attr in required:
            _c_ident(getattr(self, attr), f'callback {attr}')
        optional = (
            'run_guarded_region', 'run_store_region',
            'prepare_counted_loop', 'run_counted_loop', 'destroy_loop_plan',
        )
        for attr in optional:
            val = getattr(self, attr)
            if val is not None:
                _c_ident(val, f'callback {attr}')
        loop_cbs = (self.prepare_counted_loop, self.run_counted_loop, self.destroy_loop_plan)
        if any(loop_cbs) and not all(loop_cbs):
            raise ValueError(
                'counted-loop callbacks (prepare_counted_loop, run_counted_loop, '
                'destroy_loop_plan) must be specified together or all omitted'
            )


@dataclass(frozen=True)
class ProviderAbiSpec:
    """Top-level declarative ABI v5 contract for a CrossJIT Provider."""
    prefix: str
    provider_name: str
    operations: tuple[OperationSpec, ...]
    callbacks: ProviderCallbacks
    abi_version: int = 5
    supports_single_node_regions: bool = False

    def __post_init__(self):
        _c_ident(self.prefix, 'prefix')
        if not self.provider_name:
            raise ValueError('provider_name must be non-empty')
        if self.abi_version not in (4, 5):
            raise ValueError(f'unsupported CrossJIT ABI version: {self.abi_version}')
        if not self.operations:
            raise ValueError('ProviderAbiSpec requires at least one operation')
        names = [op.name for op in self.operations]
        if len(set(names)) != len(names):
            raise ValueError('duplicate operation names in ProviderAbiSpec')
        explicit_ids = [op.semantic_id for op in self.operations if op.semantic_id is not None]
        if len(set(explicit_ids)) != len(explicit_ids):
            raise ValueError('duplicate explicit semantic_id in ProviderAbiSpec')

    def resolved_operations(self) -> tuple[tuple[int, OperationSpec], ...]:
        """Assign deterministic positive semantic_ids to every operation."""
        used = {op.semantic_id for op in self.operations if op.semantic_id is not None}
        next_id = 1
        resolved: list[tuple[int, OperationSpec]] = []
        for op in self.operations:
            if op.semantic_id is not None:
                sid = op.semantic_id
            else:
                while next_id in used:
                    next_id += 1
                sid = next_id
                used.add(sid)
            resolved.append((sid, op))
        return tuple(resolved)
