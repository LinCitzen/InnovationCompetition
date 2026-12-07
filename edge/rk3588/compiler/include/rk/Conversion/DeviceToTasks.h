#ifndef RK_CONVERSION_DEVICETOTASKS_H
#define RK_CONVERSION_DEVICETOTASKS_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace rk {
std::unique_ptr<mlir::Pass> createDeviceToTasksPass(int64_t convTileHeight = 0);
void registerDeviceToTasksPass();
} // namespace rk

#endif // RK_CONVERSION_DEVICETOTASKS_H
