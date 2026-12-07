cmake_minimum_required(VERSION 3.20)
project(RKTopLowering LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

set(LLVM_TARGET_DEFINITIONS include/rk/IR/RKOps.td)
list(APPEND LLVM_TABLEGEN_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/include")
mlir_tablegen(RKDialect.h.inc -gen-dialect-decls -dialect=rk)
mlir_tablegen(RKDialect.cpp.inc -gen-dialect-defs -dialect=rk)
mlir_tablegen(RKOps.h.inc -gen-op-decls)
mlir_tablegen(RKOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(RKOpsIncGen)

add_executable(rk-opt
  tools/rk-opt.cpp
  lib/IR/RKOps.cpp
  lib/IR/RKTasks.cpp
  lib/Conversion/DeviceToTasks.cpp
  lib/Conversion/TopToRK.cpp
  lib/Conversion/RKToDevice.cpp
  lib/Transforms/FuseClassifierView.cpp
  lib/Transforms/Pipelines.cpp
  lib/Transforms/PlanBuffers.cpp
)
add_dependencies(rk-opt RKOpsIncGen)
llvm_update_compile_flags(rk-opt)
target_include_directories(rk-opt PRIVATE include "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(rk-opt PRIVATE
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIROptLib
  MLIRPass
  MLIRSideEffectInterfaces
  MLIRTransforms
  MLIRTransformUtils
)
