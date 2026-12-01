#include "rk/IR/RKOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CheckedArithmetic.h"

#include "RKDialect.cpp.inc"

#define GET_OP_CLASSES
#include "RKOps.cpp.inc"

void rk::RKDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "RKOps.cpp.inc"
      >();
}

namespace {
llvm::SmallVector<int64_t> getIntValues(mlir::ArrayAttr attr) {
  llvm::SmallVector<int64_t> values;
  for (mlir::Attribute element : attr)
    values.push_back(mlir::cast<mlir::IntegerAttr>(element).getInt());
  return values;
}

bool hasIntValues(mlir::ArrayAttr attr, llvm::ArrayRef<int64_t> expected) {
  return llvm::equal(getIntValues(attr), expected);
}

bool isStatic4DTensor(mlir::RankedTensorType type) {
  return type && type.getRank() == 4 &&
         llvm::all_of(type.getShape(), [](int64_t dim) { return dim > 0; });
}
} // namespace

mlir::LogicalResult rk::Conv2DOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto weight = mlir::dyn_cast<mlir::RankedTensorType>(getWeight().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStatic4DTensor(input) || !isStatic4DTensor(weight) ||
      !isStatic4DTensor(output))
    return emitOpError("requires static rank-4 tensors with positive dimensions");

  if (getGroup() != 1)
    return emitOpError("requires group to be 1");

  auto kernel = getIntValues(getKernelShapeAttr());
  auto strides = getIntValues(getStridesAttr());
  auto pads = getIntValues(getPadsAttr());
  auto dilations = getIntValues(getDilationsAttr());
  if (kernel.size() != 2 || kernel[0] != weight.getDimSize(2) ||
      kernel[1] != weight.getDimSize(3))
    return emitOpError("requires kernel_shape to match the filter height and width");
  if (strides.size() != 2 || llvm::any_of(strides, [](int64_t x) { return x <= 0; }))
    return emitOpError("requires two positive strides");
  if (pads.size() != 4 || llvm::any_of(pads, [](int64_t x) { return x < 0; }))
    return emitOpError("requires four nonnegative padding values");
  if (dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1)
    return emitOpError("requires unit dilations");

  if (input.getDimSize(1) != weight.getDimSize(1) ||
      output.getDimSize(0) != input.getDimSize(0) ||
      output.getDimSize(1) != weight.getDimSize(0))
    return emitOpError("has inconsistent batch or channel dimensions");

  for (unsigned axis = 0; axis < 2; ++axis) {
    auto padded = llvm::checkedAdd(input.getDimSize(axis + 2), pads[axis]);
    if (padded)
      padded = llvm::checkedAdd(*padded, pads[axis + 2]);
    if (!padded || *padded < kernel[axis] ||
        output.getDimSize(axis + 2) != (*padded - kernel[axis]) / strides[axis] + 1)
      return emitOpError("has an invalid spatial output shape for its convolution");
  }
  return mlir::success();
}

mlir::LogicalResult rk::DeviceConv2DOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto weight = mlir::dyn_cast<mlir::RankedTensorType>(getWeight().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStatic4DTensor(input) || !isStatic4DTensor(weight) ||
      !isStatic4DTensor(output))
    return emitOpError("requires static rank-4 logical tensors");
  if (input.getShape() != llvm::ArrayRef<int64_t>({1, 1, 64, 64}) ||
      weight.getShape() != llvm::ArrayRef<int64_t>({8, 1, 3, 3}))
    return emitOpError("requires the validated RK3588 single-channel geometry");

  auto strides = getIntValues(getStridesAttr());
  if (strides.size() != 2 || strides[0] != strides[1] ||
      (strides[0] != 1 && strides[0] != 2) ||
      !hasIntValues(getPadsAttr(), {1, 1, 1, 1}))
    return emitOpError("requires equal strides of 1 or 2 and unit padding");
  if (!getStorageTypeAttr().getValue().isF16() || getCoreCount() != 1)
    return emitOpError("requires FP16 storage and one core");

  int64_t width = (input.getDimSize(3) - 1) / strides[1] + 1;
  int64_t height = (input.getDimSize(2) - 1) / strides[0] + 1;
  if (output.getShape() != llvm::ArrayRef<int64_t>({1, 8, height, width}))
    return emitOpError("has an inconsistent logical output shape");
  if (!hasIntValues(getInputPackedShapeAttr(), {1, 1, 64, 64, 1}) ||
      !hasIntValues(getWeightPackedShapeAttr(), {1, 1, 3, 3, 8, 8}) ||
      !hasIntValues(getOutputPackedShapeAttr(), {1, 2, height, width, 8}))
    return emitOpError("has inconsistent packed shapes for the FP16 layout");
  if (!hasIntValues(getOutputTileAttr(), {0, 0, height, width}))
    return emitOpError("requires one tile covering the full output");
  if (getInputOffset() != 0 || getWeightOffset() != 0 ||
      getOutputOffset() != input.getNumElements() * 2)
    return emitOpError("requires consecutive input and output feature buffers");
  return mlir::success();
}
