#include "rk/Conversion/DeviceToTasks.h"
#include "rk/Conversion/RKToDevice.h"
#include "rk/Conversion/TopToRK.h"
#include "rk/IR/RKOps.h"
#include "rk/Transforms/FuseClassifierView.h"
#include "rk/Transforms/Pipelines.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  rk::RKDialect>();
  rk::registerTopToRKPass();
  rk::registerRKToDevicePass();
  rk::registerDeviceToTasksPass();
  rk::registerFuseClassifierViewPass();
  rk::registerRKPipelines();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "RK3588 lowering driver\n", registry));
}
