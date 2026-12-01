#include "rk/Conversion/RKToDevice.h"
#include "rk/IR/RKOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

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

class LowerRKToDevice
    : public PassWrapper<LowerRKToDevice, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerRKToDevice)

  StringRef getArgument() const override { return "lower-rk-to-device"; }
  StringRef getDescription() const override {
    return "Plan the validated single-core FP16 RK3588 convolution";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<rk::RKDialect>();
  }

  void runOnOperation() override {
    auto &context = getContext();
    ConversionTarget target(context);
    target.addLegalOp<rk::DeviceConv2DOp>();
    target.addIllegalOp<rk::Conv2DOp>();

    RewritePatternSet patterns(&context);
    patterns.add<ConvToDevice>(&context);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

void rk::registerRKToDevicePass() {
  mlir::PassRegistration<LowerRKToDevice>();
}
