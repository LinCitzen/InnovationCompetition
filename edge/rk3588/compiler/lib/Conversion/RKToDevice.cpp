#include "rk/Conversion/RKToDevice.h"
#include "rk/IR/RKOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include <algorithm>

namespace {
using namespace mlir;

class ConvToDevice : public OpConversionPattern<rk::Conv2DOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      rk::Conv2DOp conv, OpAdaptor operands,
      ConversionPatternRewriter &rewriter) const override {
    auto input = cast<RankedTensorType>(conv.getInput().getType());
    auto weight = cast<RankedTensorType>(conv.getWeight().getType());
    auto output = cast<RankedTensorType>(conv.getOutput().getType());
    if (input.getShape() != ArrayRef<int64_t>({1, 1, 64, 64}) ||
        weight.getShape() != ArrayRef<int64_t>({8, 1, 3, 3}))
      return conv.emitOpError("RK3588 device lowering requires 1x1x64x64 input "
                              "and an 8x1x3x3 filter");
    if (conv.getDoRelu() &&
        conv.getReluLimitAttr().getValueAsDouble() != -1.0)
      return conv.emitOpError("RK3588 device lowering requires uncapped ReLU");

    int64_t height = output.getDimSize(2);
    int64_t width = output.getDimSize(3);
    Type storageType = rewriter.getF16Type();
    int64_t inputBytes = input.getNumElements() * 2;
    SmallVector<NamedAttribute> attrs = {
        rewriter.getNamedAttr("strides", conv.getStridesAttr()),
        rewriter.getNamedAttr("pads", conv.getPadsAttr()),
        rewriter.getNamedAttr("do_relu", conv.getDoReluAttr()),
        rewriter.getNamedAttr("storage_type", TypeAttr::get(storageType)),
        rewriter.getNamedAttr("input_packed_shape",
                              rewriter.getI64ArrayAttr({1, 1, 64, 64, 1})),
        rewriter.getNamedAttr("weight_packed_shape",
                              rewriter.getI64ArrayAttr({1, 1, 3, 3, 8, 8})),
        rewriter.getNamedAttr("output_packed_shape",
                              rewriter.getI64ArrayAttr({1, 2, height, width, 8})),
        rewriter.getNamedAttr("output_tile",
                              rewriter.getI64ArrayAttr({0, 0, height, width})),
        rewriter.getNamedAttr("core_count", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("input_offset", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("weight_offset", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("output_offset",
                              rewriter.getI64IntegerAttr(inputBytes)),
    };
    rewriter.replaceOpWithNewOp<rk::DeviceConv2DOp>(
        conv, conv->getResultTypes(), operands.getOperands(), attrs);
    return success();
  }
};

class MaxPoolToDevice : public OpConversionPattern<rk::MaxPool2DOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      rk::MaxPool2DOp pool, OpAdaptor operands,
      ConversionPatternRewriter &rewriter) const override {
    auto input = cast<RankedTensorType>(pool.getInput().getType());
    auto output = cast<RankedTensorType>(pool.getOutput().getType());
    int64_t inHeight = input.getDimSize(2);
    int64_t inWidth = input.getDimSize(3);
    int64_t height = output.getDimSize(2);
    int64_t width = output.getDimSize(3);
    if (input.getDimSize(0) != 1 || input.getDimSize(1) != 8 ||
        (inHeight != 32 && inHeight != 64) || (inWidth != 32 && inWidth != 64))
      return pool.emitOpError("RK3588 max pooling requires batch 1, 8 channels "
                              "and spatial extents of 32 or 64");
    auto two = rewriter.getI64ArrayAttr({2, 2});
    if (pool.getKernelShapeAttr() != two || pool.getStridesAttr() != two)
      return pool.emitOpError("RK3588 max pooling requires a 2x2 window and stride 2");
    SmallVector<NamedAttribute> attrs = {
        rewriter.getNamedAttr("kernel_shape", pool.getKernelShapeAttr()),
        rewriter.getNamedAttr("strides", pool.getStridesAttr()),
        rewriter.getNamedAttr("pads", pool.getPadsAttr()),
        rewriter.getNamedAttr("storage_type", TypeAttr::get(rewriter.getF16Type())),
        rewriter.getNamedAttr("input_packed_shape",
                              rewriter.getI64ArrayAttr({1, 1, inHeight, inWidth, 8})),
        rewriter.getNamedAttr("output_packed_shape",
                              rewriter.getI64ArrayAttr({1, 1, height, width, 8})),
        rewriter.getNamedAttr("output_tile",
                              rewriter.getI64ArrayAttr({0, 0, height, width})),
        rewriter.getNamedAttr("core_count", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("input_offset", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("output_offset",
                              rewriter.getI64IntegerAttr(input.getNumElements() * 2)),
    };
    rewriter.replaceOpWithNewOp<rk::DeviceMaxPool2DOp>(
        pool, pool->getResultTypes(), operands.getOperands(), attrs);
    return success();
  }
};

class FlattenToDevice : public OpConversionPattern<rk::FlattenOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      rk::FlattenOp flatten, OpAdaptor operands,
      ConversionPatternRewriter &rewriter) const override {
    auto input = cast<RankedTensorType>(flatten.getInput().getType());
    auto output = cast<RankedTensorType>(flatten.getOutput().getType());
    int64_t height = input.getDimSize(2);
    int64_t width = input.getDimSize(3);
    if (input.getDimSize(0) != 1 || input.getDimSize(1) != 8 ||
        (height != 16 && height != 32) || (width != 16 && width != 32))
      return flatten.emitOpError("RK3588 flatten requires batch 1, 8 channels "
                                 "and spatial extents of 16 or 32");

    int64_t inputBytes = input.getNumElements() * 2;
    SmallVector<NamedAttribute> attrs = {
        rewriter.getNamedAttr("axis", flatten.getAxisAttr()),
        rewriter.getNamedAttr("storage_type", TypeAttr::get(rewriter.getF16Type())),
        rewriter.getNamedAttr("input_packed_shape",
                              rewriter.getI64ArrayAttr({1, 1, height, width, 8})),
        rewriter.getNamedAttr("output_packed_shape",
                              rewriter.getI64ArrayAttr(output.getShape())),
        // The DMA view can factor the contiguous spatial plane separately
        // from the logical H and W dimensions.
        rewriter.getNamedAttr("dma_shape",
                              rewriter.getI64ArrayAttr({std::min(height, width),
                                                        std::max(height, width)})),
        rewriter.getNamedAttr("output_tile",
                              rewriter.getI64ArrayAttr({0, 0, 1, output.getDimSize(1)})),
        rewriter.getNamedAttr("core_count", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("input_offset", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("secondary_offset", rewriter.getI64IntegerAttr(inputBytes)),
        rewriter.getNamedAttr("output_offset", rewriter.getI64IntegerAttr(2 * inputBytes)),
    };
    rewriter.replaceOpWithNewOp<rk::DeviceFlattenOp>(
        flatten, flatten->getResultTypes(), operands.getOperands(), attrs);
    return success();
  }
};

class MatMulToDevice : public OpConversionPattern<rk::MatMulOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      rk::MatMulOp matmul, OpAdaptor operands,
      ConversionPatternRewriter &rewriter) const override {
    auto input = cast<RankedTensorType>(matmul.getInput().getType());
    auto weight = cast<RankedTensorType>(matmul.getWeight().getType());
    if (input.getShape() != ArrayRef<int64_t>({1, 8192}) ||
        weight.getShape() != ArrayRef<int64_t>({8192, 3}))
      return matmul.emitOpError("RK3588 matmul device lowering requires the 8192-by-3 classifier");

    // The C,H,W view covers all features in a single receptive field.
    // Its post-convolution score buffers may reuse the original input region.
    int64_t inputBytes = input.getNumElements() * 2;
    SmallVector<NamedAttribute> attrs = {
        rewriter.getNamedAttr("storage_type", TypeAttr::get(rewriter.getF16Type())),
        rewriter.getNamedAttr("bias_storage_type", TypeAttr::get(rewriter.getF32Type())),
        rewriter.getNamedAttr("core_count", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("feature_view", rewriter.getI64ArrayAttr({1, 64, 8, 16})),
        rewriter.getNamedAttr("feature_packed_shape",
                              rewriter.getI64ArrayAttr({1, 8, 8, 16, 8})),
        rewriter.getNamedAttr("weight_packed_shape",
                              rewriter.getI64ArrayAttr({1, 2, 8, 16, 3, 32})),
        rewriter.getNamedAttr("feature_offsets",
                              rewriter.getI64ArrayAttr({0, inputBytes, 2 * inputBytes})),
        rewriter.getNamedAttr("score_offsets", rewriter.getI64ArrayAttr({0, 64, 128})),
    };
    rewriter.replaceOpWithNewOp<rk::DeviceMatMulOp>(
        matmul, matmul->getResultTypes(), operands.getOperands(), attrs);
    return success();
  }
};

class LowerRKToDevice
    : public PassWrapper<LowerRKToDevice, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerRKToDevice)

  StringRef getArgument() const override { return "lower-rk-to-device"; }
  StringRef getDescription() const override {
    return "Plan supported single-core FP16 RK3588 operations";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<rk::RKDialect>();
  }

  void runOnOperation() override {
    auto &context = getContext();
    ConversionTarget target(context);
    target.addLegalOp<rk::DeviceConv2DOp, rk::DeviceMaxPool2DOp, rk::DeviceFlattenOp,
                      rk::DeviceMatMulOp>();
    target.addIllegalOp<rk::Conv2DOp, rk::MaxPool2DOp, rk::FlattenOp, rk::MatMulOp>();

    RewritePatternSet patterns(&context);
    patterns.add<ConvToDevice, MaxPoolToDevice, FlattenToDevice, MatMulToDevice>(&context);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> rk::createRKToDevicePass() {
  return std::make_unique<LowerRKToDevice>();
}

void rk::registerRKToDevicePass() {
  mlir::PassRegistration<LowerRKToDevice>(createRKToDevicePass);
}
