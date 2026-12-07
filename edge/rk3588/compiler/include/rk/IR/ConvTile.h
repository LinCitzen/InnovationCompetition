#ifndef RK_IR_CONVTILE_H
#define RK_IR_CONVTILE_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace mlir {
class Operation;
} // namespace mlir

namespace rk {

// Validate full height coverage for one node after validating the individual
// tasks. The caller checks scheduling and the runtime graph bindings.
mlir::LogicalResult
verifyConvTileGroup(llvm::ArrayRef<mlir::Operation *> tasks);

struct ConvInputWindow {
  std::array<int64_t, 4> tile;
  std::array<int64_t, 4> pads;
};

// The tile is [top, left, height, width] in the unpadded input.
// Padding is [top, left, bottom, right]. This plan uses unit dilation.
inline ConvInputWindow convInputWindow(llvm::ArrayRef<int64_t> inputHw,
                                       llvm::ArrayRef<int64_t> kernelHw,
                                       llvm::ArrayRef<int64_t> strides,
                                       llvm::ArrayRef<int64_t> pads,
                                       llvm::ArrayRef<int64_t> outputTile) {
  ConvInputWindow window;
  for (unsigned axis = 0; axis < 2; ++axis) {
    int64_t origin = outputTile[axis];
    int64_t extent = outputTile[axis + 2];
    int64_t begin = origin * strides[axis] - pads[axis];
    int64_t end = begin + (extent - 1) * strides[axis] + kernelHw[axis];
    int64_t clippedBegin = std::max<int64_t>(begin, 0);
    int64_t clippedEnd = std::min(end, inputHw[axis]);
    window.tile[axis] = clippedBegin;
    window.tile[axis + 2] = clippedEnd - clippedBegin;
    window.pads[axis] = clippedBegin - begin;
    window.pads[axis + 2] = end - clippedEnd;
  }
  return window;
}

} // namespace rk

#endif // RK_IR_CONVTILE_H
