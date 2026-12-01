#ifndef RK_IR_RKOPS_H
#define RK_IR_RKOPS_H

// The TableGen declarations below use these types and traits.
#include "mlir/IR/BuiltinAttributes.h" // IWYU pragma: keep
#include "mlir/IR/BuiltinTypes.h" // IWYU pragma: keep
#include "mlir/IR/Dialect.h" // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h" // IWYU pragma: keep
#include "mlir/Interfaces/SideEffectInterfaces.h" // IWYU pragma: keep

#include "RKDialect.h.inc"

#define GET_OP_CLASSES
#include "RKOps.h.inc"

#endif // RK_IR_RKOPS_H
