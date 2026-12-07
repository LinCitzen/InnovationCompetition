#ifndef RK_TRANSFORMS_FUSECLASSIFIERVIEW_H
#define RK_TRANSFORMS_FUSECLASSIFIERVIEW_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace rk {
std::unique_ptr<mlir::Pass> createFuseClassifierViewPass();
void registerFuseClassifierViewPass();
} // namespace rk

#endif // RK_TRANSFORMS_FUSECLASSIFIERVIEW_H
