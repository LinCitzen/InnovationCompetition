#ifndef RK_CONVERSION_RKTODEVICE_H
#define RK_CONVERSION_RKTODEVICE_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace rk {
std::unique_ptr<mlir::Pass> createRKToDevicePass();
void registerRKToDevicePass();
} // namespace rk

#endif // RK_CONVERSION_RKTODEVICE_H
