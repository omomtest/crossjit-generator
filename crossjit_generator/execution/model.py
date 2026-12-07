"""Build-time contracts for the bounded execution stage planner.

Runtime values, stages, capabilities and synthesized lifetimes are emitted as
plain C descriptors. Providers validate semantic legality before projection.
"""
from dataclasses import dataclass
import re


def identifier(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value):
        raise ValueError(f'invalid C identifier: {value!r}')
    return value


@dataclass(frozen=True)
class ExecutionLimits:
    nodes: int = 12
    inputs: int = 16
    rank: int = 64

    def __post_init__(self):
        if not (1 <= self.nodes <= 255 and 1 <= self.inputs <= 255
                and self.nodes + self.inputs <= 32 and 1 <= self.rank <= 255):
            raise ValueError('execution bounds exceed compact descriptor capacity')


@dataclass(frozen=True)
class ScalarType:
    kind: str
    width: int

    def __post_init__(self):
        if (self.kind, self.width) not in {
                ('float', 32), ('float', 64), ('int', 32), ('int', 64),
                ('unsigned', 32), ('unsigned', 64)}:
            raise ValueError('unsupported scalar storage contract')

    @property
    def c_type(self) -> str:
        if self.kind == 'float':
            return 'float' if self.width == 32 else 'double'
        if self.kind == 'int':
            return f'int{self.width}_t'
        return f'uint{self.width}_t'


@dataclass(frozen=True)
class Primitive:
    """Provider-authorized primitive opcode descriptor."""
    name: str
    code: int
    expression: str = ''

    def __post_init__(self):
        identifier(self.name)
        if not 0 <= self.code <= 255:
            raise ValueError('invalid primitive contract')


@dataclass(frozen=True)
class ScalarLoop:
    name: str
    scalar: ScalarType
    primitives: tuple[Primitive, ...]

    def __post_init__(self):
        identifier(self.name)
        if not self.primitives or len({p.code for p in self.primitives}) != len(self.primitives):
            raise ValueError('empty or duplicate primitive codes')


# Canonical v4 elementwise primitive opcodes (synchronized with runtime/cj_ir.h).
STANDARD_PRIMITIVES: tuple[Primitive, ...] = (
    Primitive('ADD', 0, 'left + right'),
    Primitive('SUBTRACT', 1, 'left - right'),
    Primitive('MULTIPLY', 2, 'left * right'),
    Primitive('TRUE_DIVIDE', 3, 'left / right'),
    Primitive('NEGATIVE', 4, '-left'),
    Primitive('MINIMUM', 5, 'left < right ? left : right'),
    Primitive('MAXIMUM', 6, 'left > right ? left : right'),
    Primitive('SQRT', 7, 'sqrt(left)'),
    Primitive('SQUARE', 8, 'left * left'),
    Primitive('ABS', 9, 'fabs(left)'),
)
