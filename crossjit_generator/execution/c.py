"""Emit deterministic C artifacts for prepare-time stage & ownership planning."""
from pathlib import Path
from .model import ExecutionLimits, Primitive, STANDARD_PRIMITIVES, ScalarLoop, identifier


def generate_execution_header(
    limits: ExecutionLimits = ExecutionLimits(),
    loops: tuple[ScalarLoop, ...] = (),
    *,
    primitives: tuple[Primitive, ...] | None = None,
) -> str:
    """Generate `generated_crossjit_execution.h` with `cj_synthesize_plan`."""
    prim_map: dict[str, int] = {}
    if primitives is not None:
        for primitive in primitives:
            prev = prim_map.setdefault(primitive.name, primitive.code)
            if prev != primitive.code:
                raise ValueError('primitive opcode conflicts')
    elif loops:
        for loop in loops:
            for primitive in loop.primitives:
                prev = prim_map.setdefault(primitive.name, primitive.code)
                if prev != primitive.code:
                    raise ValueError('primitive opcode conflicts across scalar contracts')
    else:
        for primitive in STANDARD_PRIMITIVES:
            prim_map[primitive.name] = primitive.code

    if len(set(prim_map.values())) != len(prim_map):
        raise ValueError('primitive names share opcode')
    template = Path(__file__).with_name('plan.c.in').read_text()
    opcodes = '\n'.join(
        f'    CJ_OP_{name} = {code},'
        for name, code in sorted(prim_map.items(), key=lambda item: item[1])
    )
    return (
        template
        .replace('@NODES@', str(limits.nodes))
        .replace('@INPUTS@', str(limits.inputs))
        .replace('@RANK@', str(limits.rank))
        .replace('@OPCODES@', opcodes)
    )


def generate_backend_header(*, index_type: str) -> str:
    """Generate raw-buffer handoff/traversal around a mature typed capability."""
    identifier(index_type)
    return Path(__file__).with_name('backend.c.in').read_text().replace('@INDEX_TYPE@', index_type)
