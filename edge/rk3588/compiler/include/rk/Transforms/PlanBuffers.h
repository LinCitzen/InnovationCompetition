#ifndef RK_TRANSFORMS_PLANBUFFERS_H
#define RK_TRANSFORMS_PLANBUFFERS_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace rk {
std::unique_ptr<mlir::Pass> createPlanBuffersPass(bool compact = false);
std::unique_ptr<mlir::Pass> createVerifyTaskPlanPass(bool compact = false);
void registerBufferPlanningPasses();
} // namespace rk

#endif // RK_TRANSFORMS_PLANBUFFERS_H
