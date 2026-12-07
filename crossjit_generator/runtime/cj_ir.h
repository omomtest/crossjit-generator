/* Standalone CrossJIT v4 elementwise DAG IR definitions.
 * Kept free of Python/NumPy headers so both NumPy and libcrossjit_llvm share it. */
#ifndef CROSSJIT_RUNTIME_CJ_IR_H
#define CROSSJIT_RUNTIME_CJ_IR_H

#include <stdint.h>

#define CJ_MAX_NODES 24
#define CJ_MAX_INPUTS 24
#define CJ_MAX_SLOTS (CJ_MAX_INPUTS + CJ_MAX_NODES)

/*
 * Operator semantic contract:
 * - Floating-point arithmetic (ADD/SUBTRACT/MULTIPLY/TRUE_DIVIDE/NEGATIVE/
 *   SQUARE/SQRT/ABS) follows IEEE 754 without fast-math contraction; callers
 *   are responsible for clearing and inspecting hardware FPE flags.
 * - MINIMUM / MAXIMUM follow IEEE 754-2019 minimum/maximum for floating-point
 *   dtypes: NaN-propagating (if either operand is NaN, result is NaN) and
 *   signed-zero ordered (-0.0 < +0.0). For signed integers, two's-complement
 *   signed comparison is used.
 * - Integer arithmetic (i32/i64) uses two's-complement wraparound semantics.
 */
typedef enum {
    CJ_OP_ADD = 0,
    CJ_OP_SUBTRACT = 1,
    CJ_OP_MULTIPLY = 2,
    CJ_OP_TRUE_DIVIDE = 3,
    CJ_OP_NEGATIVE = 4,
    CJ_OP_MINIMUM = 5,
    CJ_OP_MAXIMUM = 6,
    CJ_OP_SQRT = 7,
    CJ_OP_SQUARE = 8,
    CJ_OP_ABS = 9,
    CJ_OP_EXP = 10,
    CJ_OP_TANH = 11,
} CjPrimitiveOpcode;

typedef enum {
    CJ_DTYPE_F64 = 0,
    CJ_DTYPE_F32 = 1,
    CJ_DTYPE_I32 = 2,
    CJ_DTYPE_I64 = 3,
} CjDtypeKind;

typedef struct {
    uint8_t op;
    uint8_t left;
    uint8_t right;
    uint8_t output;
} CjKernelNode;

#endif /* CROSSJIT_RUNTIME_CJ_IR_H */
