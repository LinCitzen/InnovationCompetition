#include "rk/Conversion/RKToDevice.h"
#include "rk/Conversion/TopToRK.h"
#include "rk/IR/RKOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, rk::RKDialect>();
  rk::registerTopToRKPass();
  rk::registerRKToDevicePass();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "RK3588 lowering driver\n", registry));
}
