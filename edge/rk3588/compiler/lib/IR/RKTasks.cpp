#include "rk/IR/ConvTile.h"
#include "rk/IR/RKOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace {
using namespace mlir;

SmallVector<int64_t> ints(ArrayAttr values) {
  return llvm::map_to_vector(values, [](Attribute value) {
    return cast<IntegerAttr>(value).getInt();
  });
}

bool equals(ArrayAttr values, ArrayRef<int64_t> expected) {
  return llvm::equal(ints(values), expected);
}

bool isHalf(rk::BufferOp buffer, StringRef layout) {
  return buffer && buffer.getStorageTypeAttr().getValue().isF16() &&
         buffer.getLayout() == layout;
}

int64_t byteSize(rk::BufferOp buffer) {
  return cast<MemRefType>(buffer.getBuffer().getType()).getDimSize(0);
}

bool disjoint(rk::BufferOp source, rk::BufferOp destination) {
  return !destination.getBlobAttr() && !destination.getSource() &&
         (source.getBlobAttr() ||
          source.getOffset() + byteSize(source) <= destination.getOffset() ||
          destination.getOffset() + byteSize(destination) <= source.getOffset());
}

bool fullTile(ArrayAttr tile, ArrayRef<int64_t> shape) {
  return equals(tile, {0, 0, shape[2], shape[3]});
}

bool isHeightTile(ArrayRef<int64_t> tile, int64_t height, int64_t width) {
  return tile.size() == 4 && tile[1] == 0 && tile[3] == width && tile[0] >= 0 &&
         tile[2] > 0 && tile[2] < height && tile[0] <= height - tile[2];
}
} // namespace

mlir::LogicalResult
rk::verifyConvTileGroup(llvm::ArrayRef<mlir::Operation *> tasks) {
  if (tasks.empty())
    return mlir::failure();
  auto first = mlir::dyn_cast<rk::TaskConv2DOp>(tasks.front());
  if (!first || !first.getInputTileAttr())
    return tasks.front()->emitOpError("requires a tiled convolution task");

  auto output = first.getOutput().getDefiningOp<rk::BufferOp>();
  if (!output)
    return first.emitOpError("requires an output buffer");
  auto shape = ints(output.getLogicalShapeAttr());
  if (shape.size() != 4)
    return first.emitOpError("requires a rank-four convolution output");

  SmallVector<std::pair<int64_t, int64_t>> rows;
  for (auto *operation : tasks) {
    auto task = mlir::dyn_cast<rk::TaskConv2DOp>(operation);
    if (!task || !task.getInputTileAttr() ||
        task.getNode() != first.getNode() ||
        !llvm::equal(task.getOperands(), first.getOperands()) ||
        task.getStridesAttr() != first.getStridesAttr() ||
        task.getDoRelu() != first.getDoRelu())
      return operation->emitOpError(
          "tiles of one convolution must share "
          "the node, buffers, strides and activation");
    auto tile = ints(task.getTileAttr());
    if (!isHeightTile(tile, shape[2], shape[3]))
      return task.emitOpError(
          "requires a full-width output tile inside the output");
    rows.emplace_back(tile[0], tile[0] + tile[2]);
  }

  llvm::sort(rows);
  int64_t nextRow = 0;
  for (const auto &[begin, end] : rows) {
    if (begin < nextRow)
      return first.emitOpError("convolution output tiles overlap");
    if (begin > nextRow)
      return first.emitOpError("convolution output tiles leave a gap");
    nextRow = end;
  }
  if (nextRow != shape[2])
    return first.emitOpError(
        "convolution output tiles do not cover the full output");
  return mlir::success();
}

mlir::LogicalResult rk::BufferOp::verify() {
  auto type = mlir::dyn_cast<mlir::MemRefType>(getBuffer().getType());
  if (!type || type.getRank() != 1 || !type.getElementType().isInteger(8) ||
      type.getDimSize(0) <= 0 || !type.getLayout().isIdentity() ||
      type.getMemorySpace())
    return emitOpError("requires a static byte memref in the default memory space");
  constexpr uint64_t maxOffset = std::numeric_limits<uint32_t>::max();
  if (getId() == 0 || getId() > maxOffset || getOffset() > maxOffset ||
      getOffset() + type.getDimSize(0) > maxOffset)
    return emitOpError("requires a positive buffer ID and a 32-bit byte range");

  auto storage = getStorageTypeAttr().getValue();
  if (!storage.isF16() && !storage.isF32() && !storage.isInteger(64))
    return emitOpError("requires f16, f32 or i64 storage");
  StringRef layout = getLayout();
  auto logical = ints(getLogicalShapeAttr());
  auto packed = ints(getPackedShapeAttr());
  auto positive = [](int64_t dim) { return dim > 0; };
  if (logical.empty() || packed.empty() || !llvm::all_of(logical, positive) ||
      !llvm::all_of(packed, positive))
    return emitOpError("requires static positive logical and packed dimensions");
  if (layout == "blocked_weight") {
    if (logical.size() != 4 || packed.size() != 6 || !getPackingAttr())
      return emitOpError("requires a packed constant filter");
  } else if (layout == "nc1hwc2") {
    if (packed.size() != 5)
      return emitOpError("requires five NC1HWC2 dimensions");
  } else if (layout != "linear" && layout != "nchw") {
    return emitOpError("has an unsupported buffer layout");
  }
  int64_t size = storage.getIntOrFloatBitWidth() / 8;
  for (int64_t dim : packed) {
    auto product = llvm::checkedMul(size, dim);
    if (!product)
      return emitOpError("has an overflowing packed byte size");
    size = *product;
  }
  // The CPU reshape uses a one-byte NCHW auxiliary record in the classifier.
  if (type.getDimSize(0) < size &&
      !(layout == "nchw" && type.getDimSize(0) == 1 && !getSource() && !getBlobAttr()))
    return emitOpError("has insufficient storage for the packed shape");
  if (getOffset() % (storage.getIntOrFloatBitWidth() / 8) != 0)
    return emitOpError("has a misaligned storage offset");

  if (auto blob = getBlobAttr()) {
    if (blob.getValue().empty() || getOffset() != 0)
      return emitOpError("requires a named constant blob at offset zero");
    if (auto values = getValuesAttr()) {
      if (getSource() || getPackingAttr() || getWeightKeyAttr() || !storage.isInteger(64) ||
          layout != "linear" || logical != packed ||
          logical != llvm::ArrayRef<int64_t>({static_cast<int64_t>(values.size())}) ||
          type.getDimSize(0) != size)
        return emitOpError("has an invalid i64 shape constant");
    } else {
      auto packing = getPackingAttr();
      auto key = getWeightKeyAttr();
      auto *source = getSource() ? getSource().getDefiningOp() : nullptr;
      if (!packing || !key || key.getValue().empty() ||
          !source || source->getName().getStringRef() != "top.Weight")
        return emitOpError("requires a TOP weight key and its packing rule");
    }
  } else {
    if (getValuesAttr() || getPackingAttr() || getWeightKeyAttr())
      return emitOpError("requires a blob name for constant data");
    if (auto source = getSource()) {
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(source.getType());
      if (!type || !llvm::equal(type.getShape(), logical))
        return emitOpError("must preserve the logical type of its input tensor");
    }
  }
  return mlir::success();
}

mlir::LogicalResult rk::ModelNodeOp::verify() {
  if (getKind().empty() || getInputCount() > getBuffers().size() ||
      llvm::any_of(getBuffers(), [](mlir::Value value) {
        return !value.getDefiningOp<rk::BufferOp>();
      }))
    return emitOpError("requires a kind and valid input/output buffer bindings");
  return mlir::success();
}

mlir::LogicalResult rk::ResultOp::verify() {
  auto buffer = getBuffer().getDefiningOp<rk::BufferOp>();
  auto output = mlir::dyn_cast<mlir::RankedTensorType>(getOutput().getType());
  if (!buffer || buffer.getBlobAttr() || !output ||
      !equals(buffer.getLogicalShapeAttr(), output.getShape()))
    return emitOpError("must return a feature buffer with the logical result shape");
  return mlir::success();
}

mlir::LogicalResult rk::TaskConv2DOp::verify() {
  auto input = getInput().getDefiningOp<rk::BufferOp>();
  auto weight = getWeight().getDefiningOp<rk::BufferOp>();
  auto output = getOutput().getDefiningOp<rk::BufferOp>();
  if (!isHalf(input, "nc1hwc2") || !isHalf(weight, "blocked_weight") ||
      !isHalf(output, "nc1hwc2") || !disjoint(input, output) ||
      !weight.getBlobAttr() || getNode() == 0)
    return emitOpError("requires disjoint FP16 features and a packed filter");

  auto shape = ints(output.getLogicalShapeAttr());
  auto inputTile = getInputTileAttr();
  if (shape.size() != 4 || (!inputTile && !fullTile(getTileAttr(), shape)))
    return emitOpError("requires one tile covering the full output");
  auto strides = ints(getStridesAttr());
  if (getInputMode() == "single_channel") {
    if (getBias() || (strides != llvm::ArrayRef<int64_t>({1, 1}) &&
                      strides != llvm::ArrayRef<int64_t>({2, 2})))
      return emitOpError("requires a bias-free convolution with stride one or two");
    int64_t side = 64 / strides[0];
    // Pooling consumes the first plane while the convolution reserves both.
    bool supportedOutputLayout = equals(output.getPackedShapeAttr(), {1, 2, side, side, 8}) ||
        equals(output.getPackedShapeAttr(), {1, 1, side, side, 8});
    if (!equals(input.getLogicalShapeAttr(), {1, 1, 64, 64}) ||
        !equals(input.getPackedShapeAttr(), {1, 1, 64, 64, 1}) ||
        !equals(weight.getLogicalShapeAttr(), {8, 1, 3, 3}) ||
        !equals(weight.getPackedShapeAttr(), {1, 1, 3, 3, 8, 8}) ||
        shape != llvm::ArrayRef<int64_t>({1, 8, side, side}) ||
        !supportedOutputLayout ||
        byteSize(output) != 32 * side * side)
      return emitOpError("requires the supported single-channel convolution plan");
    if (inputTile) {
      auto tile = ints(getTileAttr());
      if (!isHeightTile(tile, side, side))
        return emitOpError("requires a full-width output tile inside the output");
      auto window = rk::convInputWindow({64, 64}, {3, 3}, strides, {1, 1, 1, 1}, tile);
      if (!equals(inputTile, window.tile) ||
          !equals(getInputHwAttr(), llvm::ArrayRef<int64_t>(window.tile).drop_front(2)) ||
          !equals(getPadsAttr(), window.pads))
        return emitOpError("has an inconsistent input window or padding for its output tile");
      if (getFeatureGrainsAttr() || getDataEntriesAttr() ||
          getLineStrideAttr() || getSurfaceStrideAttr())
        return emitOpError("requires a height-tiling plan without register-specific fields");
    } else if (!equals(getInputHwAttr(), {64, 64}) ||
               !equals(getPadsAttr(), {1, 1, 1, 1}) || getFeatureGrains() != 64 ||
               getDataEntries() != 4096 || getLineStride() != 64 || getSurfaceStride() != 4032) {
      return emitOpError("requires the supported single-channel convolution plan");
    }
  } else if (getInputMode() == "blocked" || getInputMode() == "pool_view") {
    auto bias = getBias() ? getBias().getDefiningOp<rk::BufferOp>() : rk::BufferOp();
    bool poolView = getInputMode() == "pool_view";
    bool supportedInput = poolView
        ? equals(input.getLogicalShapeAttr(), {1, 8, 32, 32}) &&
              equals(input.getPackedShapeAttr(), {1, 1, 32, 32, 8}) &&
              byteSize(input) == 16384 && weight.getPackingAttr() &&
              weight.getPackingAttr().getValue() == "matmul_pool_kn"
        : equals(input.getLogicalShapeAttr(), {1, 64, 8, 16}) &&
              equals(input.getPackedShapeAttr(), {1, 8, 8, 16, 8});
    if (inputTile || !bias || !bias.getBlobAttr() ||
        !bias.getStorageTypeAttr().getValue().isF32() ||
        bias.getLayout() != "linear" || !equals(bias.getLogicalShapeAttr(), {3}) ||
        !equals(bias.getPackedShapeAttr(), {16}) || byteSize(bias) != 64 ||
        !supportedInput ||
        !equals(weight.getLogicalShapeAttr(), {3, 64, 8, 16}) ||
        !equals(weight.getPackedShapeAttr(), {1, 2, 8, 16, 3, 32}) ||
        shape != llvm::ArrayRef<int64_t>({1, 3, 1, 1}) ||
        !equals(output.getPackedShapeAttr(), {1, 1, 1, 1, 8}) || byteSize(output) != 32 ||
        !equals(getInputHwAttr(), {8, 16}) || !equals(getPadsAttr(), {0, 0, 0, 0}) ||
        !equals(getStridesAttr(), {1, 1}) || getDoRelu() ||
        getFeatureGrains() != 16 || getDataEntries() != 32 ||
        getLineStride() != 64 || getSurfaceStride() != 64)
      return emitOpError("requires the supported biased full-window convolution plan");
  } else {
    return emitOpError("has an unsupported convolution input mode");
  }
  return mlir::success();
}

mlir::LogicalResult rk::TaskMaxPool2DOp::verify() {
  auto input = getInput().getDefiningOp<rk::BufferOp>();
  auto output = getOutput().getDefiningOp<rk::BufferOp>();
  if (!isHalf(input, "nc1hwc2") || !isHalf(output, "nc1hwc2") ||
      !disjoint(input, output) || getNode() == 0)
    return emitOpError("requires disjoint FP16 feature buffers");
  auto shape = ints(input.getLogicalShapeAttr());
  if (shape.size() != 4 || shape[0] != 1 || shape[1] != 8 ||
      llvm::any_of(llvm::ArrayRef(shape).drop_front(2),
                   [](int64_t dim) { return dim != 32 && dim != 64; }))
    return emitOpError("requires the supported eight-channel input shape");
  int64_t height = shape[2], width = shape[3];
  if (!equals(input.getPackedShapeAttr(), {1, 1, height, width, 8}) ||
      !equals(output.getLogicalShapeAttr(), {1, 8, height / 2, width / 2}) ||
      !equals(output.getPackedShapeAttr(), {1, 1, height / 2, width / 2, 8}) ||
      !equals(getTileAttr(), {0, 0, height / 2, width / 2}) ||
      byteSize(input) < 16 * height * width || byteSize(output) != 4 * height * width ||
      !equals(getKernelShapeAttr(), {2, 2}) || !equals(getStridesAttr(), {2, 2}) ||
      !equals(getPadsAttr(), {0, 0, 0, 0}))
    return emitOpError("requires the supported 2x2 stride-two max-pooling plan");
  return mlir::success();
}

mlir::LogicalResult rk::TaskRepackOp::verify() {
  auto source = getSource().getDefiningOp<rk::BufferOp>();
  auto destination = getDestination().getDefiningOp<rk::BufferOp>();
  if (!source || !destination || !disjoint(source, destination) || getNode() == 0)
    return emitOpError("requires disjoint source and destination buffers");
  if (isHalf(source, "nc1hwc2") && isHalf(destination, "linear")) {
    auto shape = ints(source.getLogicalShapeAttr());
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 8 ||
        llvm::any_of(llvm::ArrayRef(shape).drop_front(2),
                     [](int64_t dim) { return dim != 16 && dim != 32; }))
      return emitOpError("requires the supported eight-channel flatten source");
    int64_t h = std::min(shape[2], shape[3]), w = std::max(shape[2], shape[3]);
    int64_t area = h * w, features = area * 8;
    if (!equals(source.getPackedShapeAttr(), {1, 1, shape[2], shape[3], 8}) ||
        !equals(destination.getLogicalShapeAttr(), {1, features}) ||
        !equals(destination.getPackedShapeAttr(), {1, features}) ||
        byteSize(source) != 2 * features || byteSize(destination) != 2 * features ||
        !equals(getTileAttr(), {0, 0, 1, features}) || !equals(getDmaHwcAttr(), {h, w, 8}) ||
        getSurfacePixels() != area || getDestinationStride() != area * 2 ||
        !equals(getWriteHwAttr(), {w / 4, h / 2}) || getDestinationSurface() != features * 2 ||
        getChannelGroups() != 1 || !equals(getCubeNotchesAttr(), {0, 0}) ||
        getSourceLineNotch() != 0 || getSourceSurfaceNotchAttr().getInt() != 0)
      return emitOpError("requires the supported flatten layout conversion");
  } else if (isHalf(source, "linear") && isHalf(destination, "nc1hwc2")) {
    if (!equals(source.getLogicalShapeAttr(), {1, 8192}) ||
        !equals(source.getPackedShapeAttr(), {1, 8192}) ||
        !equals(destination.getLogicalShapeAttr(), {1, 64, 8, 16}) ||
        !equals(destination.getPackedShapeAttr(), {1, 8, 8, 16, 8}) ||
        byteSize(source) != 16384 || byteSize(destination) != 16384 ||
        !equals(getTileAttr(), {0, 0, 8, 16}) || !equals(getDmaHwcAttr(), {64, 1, 128}) ||
        getSurfacePixels() != 1024 || getDestinationStride() != 16 ||
        !equals(getWriteHwAttr(), {8, 1}) || getDestinationSurface() != 128 ||
        getChannelGroups() != 16 || !equals(getCubeNotchesAttr(), {127, 127}) ||
        getSourceLineNotch() != 15 || getSourceSurfaceNotchAttr().getInt() != -16128)
      return emitOpError("requires the supported linear-to-blocked layout conversion");
  } else {
    return emitOpError("has an unsupported layout conversion");
  }
  return mlir::success();
}
