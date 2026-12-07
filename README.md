# CrossJIT Generator (v4)

CrossJIT Generator is the **Provider-neutral execution synthesizer, shared tiered runtime, and declarative ABI v5 generator** for CrossJIT extensions.

In v4, legacy build-time static C template enumeration and offline `DecisionDB` calibration are retired in favor of three focused, reusable components:

1. **Layer 1 — Stage & Ownership Planner (`crossjit_generator.execution`)**:
   Emits `generated_crossjit_execution.h` (`CjExecutionDescription`, `CjExecutionPlan`, `cj_synthesize_plan`, `cj_execute_plan`) for provider-neutral topological scheduling, last-use private buffer reuse, and safe cleanup on `MISS`/`ERROR` (used by PyRoaring and multi-stage native backends).
2. **Layer 2 — Shared Tiered Runtime (`crossjit_generator.runtime`)**:
   Ships the standalone, Python/NumPy-free DAG IR (`cj_ir.h`) and Tier-B LLVM ORC runtime SIMD compiler (`cj_llvm_orc.h` / `cj_llvm_orc.c`), plus `build_llvm_orc_library()` for compiling `libcrossjit_llvm`.
3. **Minimal Declarative ABI Generator (`crossjit_generator.abi`)**:
   Synthesizes deterministic C11 ABI v5 registration boilerplate (`PyJitProviderKey` table, `recognize()`, `project_semantics()`, and `PyJitProviderSpec` wiring) from a concise declarative Python `ProviderAbiSpec`.

## Running Tests

```bash
python -m pytest
```
