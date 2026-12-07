#include "rk/Transforms/Pipelines.h"
#include "rk/Conversion/DeviceToTasks.h"
#include "rk/Conversion/RKToDevice.h"
#include "rk/IR/RKOps.h"
#include "rk/Transforms/FuseClassifierView.h"
#include "rk/Transforms/PlanBuffers.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

namespace {
using namespace mlir;

class VerifyLogicalRKIR
    : public PassWrapper<VerifyLogicalRKIR, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyLogicalRKIR)

  StringRef getArgument() const override { return "rk-verify-logical-ir"; }
  StringRef getDescription() const override {
    return "Check that logical RK optimization runs before device lowering";
  }

  void runOnOperation() override {
    auto result = getOperation().walk([](Operation *op) {
      StringRef name = op->getName().getStringRef();
      if (!name.starts_with("rk.device_") && !name.starts_with("rk.task_") &&
          !isa<rk::BufferOp, rk::ModelNodeOp, rk::ResultOp>(op))
        return WalkResult::advance();
      op->emitOpError(
          "logical RK optimization must run before device lowering");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    markAllAnalysesPreserved();
  }
};

void addLogicalOptimization(OpPassManager &manager) {
  manager.addPass(std::make_unique<VerifyLogicalRKIR>());
  manager.addPass(createCanonicalizerPass());
  manager.addPass(createCSEPass());
}

struct LowerToTasksOptions : PassPipelineOptions<LowerToTasksOptions> {
  Option<bool> optimizeLogical{
      *this, "optimize-logical",
      llvm::cl::desc("Run canonicalization and CSE on logical RK IR"),
      llvm::cl::init(false)};
  Option<bool> reuseBuffers{
      *this, "reuse-buffers",
      llvm::cl::desc("Reuse workspace slots in a serial RK task plan"),
      llvm::cl::init(false)};
  Option<bool> compactWorkspace{
      *this, "compact-workspace",
      llvm::cl::desc(
          "Pack late Runtime slots when the model ABI permits reuse"),
      llvm::cl::init(false)};
  Option<bool> fuseClassifierView{
      *this, "fuse-classifier-view",
      llvm::cl::desc(
          "Fold the workstation repacks into the classifier weights"),
      llvm::cl::init(false)};
  Option<int64_t> convTileHeight{
      *this, "conv-tile-height",
      llvm::cl::desc(
          "Set the convolution output tile height (0 uses the full height)"),
      llvm::cl::init(0)};
};
} // namespace

void rk::registerRKPipelines() {
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  rk::registerBufferPlanningPasses();
  mlir::PassRegistration<VerifyLogicalRKIR>();
  mlir::PassPipelineRegistration<>(
      "rk-optimize-logical", "Clean up logical RK IR before device lowering",
      addLogicalOptimization);
  mlir::PassPipelineRegistration<LowerToTasksOptions>(
      "rk-lower-to-tasks",
      "Lower RK IR to tasks with optional logical optimization",
      [](mlir::OpPassManager &manager, const LowerToTasksOptions &options) {
        if (options.optimizeLogical)
          addLogicalOptimization(manager);
        manager.addPass(rk::createRKToDevicePass());
        manager.addPass(rk::createDeviceToTasksPass(options.convTileHeight));
        if (options.fuseClassifierView)
          manager.addPass(rk::createFuseClassifierViewPass());
        if (options.reuseBuffers || options.compactWorkspace) {
          manager.addPass(rk::createPlanBuffersPass(options.compactWorkspace));
          manager.addPass(
              rk::createVerifyTaskPlanPass(options.compactWorkspace));
        }
      });
}
