#include "rk/IR/RKOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>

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

bool isStaticTensor(mlir::RankedTensorType type, int64_t rank) {
  return type && type.getRank() == rank &&
         llvm::all_of(type.getShape(), [](int64_t dim) { return dim > 0; });
}

bool hasFlattenShape(mlir::RankedTensorType input, mlir::RankedTensorType output) {
  if (!isStaticTensor(input, 4) || !output || output.getRank() != 2)
    return false;
  auto features = llvm::checkedMul(input.getDimSize(1), input.getDimSize(2));
  if (features)
    features = llvm::checkedMul(*features, input.getDimSize(3));
  return features && output.getShape() ==
                         llvm::ArrayRef<int64_t>({input.getDimSize(0), *features});
}

} // namespace

mlir::LogicalResult rk::Conv2DOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto weight = mlir::dyn_cast<mlir::RankedTensorType>(getWeight().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStaticTensor(input, 4) || !isStaticTensor(weight, 4) ||
      !isStaticTensor(output, 4))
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
  if (!isStaticTensor(input, 4) || !isStaticTensor(weight, 4) ||
      !isStaticTensor(output, 4))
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

mlir::LogicalResult rk::MaxPool2DOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStaticTensor(input, 4) || !isStaticTensor(output, 4))
    return emitOpError("requires static rank-4 tensors with positive dimensions");
  if (input.getShape().take_front(2) != output.getShape().take_front(2))
    return emitOpError("preserves batch and channel dimensions");

  auto kernel = getIntValues(getKernelShapeAttr());
  auto strides = getIntValues(getStridesAttr());
  if (kernel.size() != 2 || strides.size() != 2 ||
      llvm::any_of(kernel, [](int64_t x) { return x <= 0; }) ||
      llvm::any_of(strides, [](int64_t x) { return x <= 0; }))
    return emitOpError("requires two positive kernel sizes and strides");
  if (!hasIntValues(getPadsAttr(), {0, 0, 0, 0}))
    return emitOpError("requires zero padding");

  for (unsigned axis = 0; axis < 2; ++axis) {
    int64_t extent = input.getDimSize(axis + 2);
    if (extent < kernel[axis] ||
        output.getDimSize(axis + 2) != (extent - kernel[axis]) / strides[axis] + 1)
      return emitOpError("has an invalid spatial output shape for max pooling");
  }
  return mlir::success();
}

mlir::LogicalResult rk::DeviceMaxPool2DOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStaticTensor(input, 4) || !isStaticTensor(output, 4))
    return emitOpError("requires static rank-4 logical tensors");
  auto spatial = input.getShape().drop_front(2);
  if (input.getShape().take_front(2) != llvm::ArrayRef<int64_t>({1, 8}) ||
      llvm::any_of(spatial, [](int64_t dim) { return dim != 32 && dim != 64; }))
    return emitOpError("requires batch 1, 8 channels and spatial extents of 32 or 64");
  if (!hasIntValues(getKernelShapeAttr(), {2, 2}) ||
      !hasIntValues(getStridesAttr(), {2, 2}) ||
      !hasIntValues(getPadsAttr(), {0, 0, 0, 0}))
    return emitOpError("requires a 2x2 window, stride 2 and zero padding");
  if (!getStorageTypeAttr().getValue().isF16() || getCoreCount() != 1)
    return emitOpError("requires FP16 storage and one core");

  int64_t height = spatial[0] / 2;
  int64_t width = spatial[1] / 2;
  if (output.getShape() != llvm::ArrayRef<int64_t>({1, 8, height, width}))
    return emitOpError("has an inconsistent logical output shape");
  if (!hasIntValues(getInputPackedShapeAttr(), {1, 1, spatial[0], spatial[1], 8}) ||
      !hasIntValues(getOutputPackedShapeAttr(), {1, 1, height, width, 8}))
    return emitOpError("has inconsistent packed shapes for the FP16 layout");
  if (!hasIntValues(getOutputTileAttr(), {0, 0, height, width}))
    return emitOpError("requires one tile covering the full output");
  if (getInputOffset() != 0 || getOutputOffset() != input.getNumElements() * 2)
    return emitOpError("requires consecutive input and output feature buffers");
  return mlir::success();
}

mlir::LogicalResult rk::FlattenOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (getAxis() != 1 || !hasFlattenShape(input, output))
    return emitOpError("requires axis 1 and static [N,C,H,W] to [N,C*H*W] shapes");
  return mlir::success();
}

mlir::LogicalResult rk::DeviceFlattenOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (getAxis() != 1 || !hasFlattenShape(input, output))
    return emitOpError("requires axis 1 and static [N,C,H,W] to [N,C*H*W] shapes");
  auto spatial = input.getShape().drop_front(2);
  if (input.getShape().take_front(2) != llvm::ArrayRef<int64_t>({1, 8}) ||
      llvm::any_of(spatial, [](int64_t dim) { return dim != 16 && dim != 32; }))
    return emitOpError("requires batch 1, 8 channels and spatial extents of 16 or 32");
  if (!getStorageTypeAttr().getValue().isF16() || getCoreCount() != 1)
    return emitOpError("requires FP16 storage and one core");

  int64_t features = output.getDimSize(1);
  if (!hasIntValues(getInputPackedShapeAttr(), {1, 1, spatial[0], spatial[1], 8}) ||
      !hasIntValues(getOutputPackedShapeAttr(), {1, features}))
    return emitOpError("requires NC1HWC2 input and a contiguous output vector");
  if (!hasIntValues(getDmaShapeAttr(),
                    {std::min(spatial[0], spatial[1]), std::max(spatial[0], spatial[1])}))
    return emitOpError("requires the supported DMA view of the input plane");
  if (!hasIntValues(getOutputTileAttr(), {0, 0, 1, features}))
    return emitOpError("requires one task covering the full output vector");
  int64_t inputBytes = input.getNumElements() * 2;
  if (getInputOffset() != 0 || getSecondaryOffset() != inputBytes ||
      getOutputOffset() != 2 * inputBytes)
    return emitOpError("requires consecutive input, secondary and output feature buffers");
  return mlir::success();
}

mlir::LogicalResult rk::MatMulOp::verify() {
  auto input = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
  auto weight = mlir::dyn_cast<mlir::RankedTensorType>(getWeight().getType());
  auto bias = mlir::dyn_cast<mlir::RankedTensorType>(getBias().getType());
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!isStaticTensor(input, 2) || !isStaticTensor(weight, 2) ||
      !isStaticTensor(bias, 1) || !isStaticTensor(output, 2))
    return emitOpError("requires static rank-2 matrices and a rank-1 bias");
  if (input.getDimSize(1) != weight.getDimSize(0) ||
      bias.getDimSize(0) != weight.getDimSize(1) ||
      output.getShape() != llvm::ArrayRef<int64_t>({input.getDimSize(0), bias.getDimSize(0)}))
    return emitOpError("requires [M,K] times [K,N] plus [N] to produce [M,N]");
  return mlir::success();
}

mlir::LogicalResult rk::DeviceMatMulOp::verify() {
  auto hasShape = [](mlir::Value value, llvm::ArrayRef<int64_t> expected) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    return type && type.getShape() == expected;
  };
  if (!hasShape(getInput(), {1, 8192}) || !hasShape(getWeight(), {8192, 3}) ||
      !hasShape(getBias(), {3}) || !hasShape(getOutput(), {1, 3}))
    return emitOpError("requires the 8192-feature, three-score classifier");
  if (!getStorageTypeAttr().getValue().isF16() ||
      !getBiasStorageTypeAttr().getValue().isF32() || getCoreCount() != 1)
    return emitOpError("requires one core, FP16 features and weights, and FP32 bias");
  if (!hasIntValues(getFeatureViewAttr(), {1, 64, 8, 16}) ||
      !hasIntValues(getFeaturePackedShapeAttr(), {1, 8, 8, 16, 8}) ||
      !hasIntValues(getWeightPackedShapeAttr(), {1, 2, 8, 16, 3, 32}))
    return emitOpError("requires the supported full-window convolution layout");
  if (!hasIntValues(getFeatureOffsetsAttr(), {0, 16384, 32768}) ||
      !hasIntValues(getScoreOffsetsAttr(), {0, 64, 128}))
    return emitOpError("requires the supported two-task workspace plan");
  return mlir::success();
}
