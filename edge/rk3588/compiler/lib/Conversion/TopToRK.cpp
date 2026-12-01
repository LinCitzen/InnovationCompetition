#include "rk/Conversion/TopToRK.h"
#include "rk/IR/RKOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace {
using namespace mlir;

class TopConvToRK : public ConversionPattern {
public:
  explicit TopConvToRK(MLIRContext *context)
      : ConversionPattern("top.Conv", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(
      Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const override {
    if (operands.size() != 3 || op->getNumResults() != 1 ||
        !isa<NoneType>(operands[2].getType()))
      return rewriter.notifyMatchFailure(op, "requires a bias-free TOP convolution");

    auto *weight = operands[1].getDefiningOp();
    if (!weight || weight->getName().getStringRef() != "top.Weight")
      return rewriter.notifyMatchFailure(op, "requires a constant top.Weight filter");

    if (Attribute autoPad = op->getAttr("auto_pad")) {
      auto mode = dyn_cast<StringAttr>(autoPad);
      if (!mode || mode.getValue() != "NOTSET")
        return rewriter.notifyMatchFailure(op, "requires explicit padding");
    }
    if (Attribute reordered = op->getAttr("dynweight_reorderd")) {
      auto flag = dyn_cast<BoolAttr>(reordered);
      if (!flag || flag.getValue())
        return rewriter.notifyMatchFailure(op, "requires an OIHW filter");
    }

    SmallVector<NamedAttribute> attrs;
    for (StringRef name : {"kernel_shape", "strides", "pads", "dilations",
                           "group", "do_relu", "relu_limit"}) {
      Attribute value = op->getAttr(name);
      if (!value)
        return rewriter.notifyMatchFailure(op, [&](Diagnostic &diagnostic) {
          diagnostic << "missing TOP convolution attribute " << name;
        });
      attrs.push_back(rewriter.getNamedAttr(name, value));
    }

    rewriter.replaceOpWithNewOp<rk::Conv2DOp>(
        op, op->getResultTypes(), operands.take_front(2), attrs);
    return success();
  }
};

class ConvertTopToRK
    : public PassWrapper<ConvertTopToRK, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertTopToRK)

  StringRef getArgument() const override { return "convert-top-to-rk"; }
  StringRef getDescription() const override {
    return "Lower static TOP convolutions to the RK dialect";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<rk::RKDialect>();
  }

  void runOnOperation() override {
    auto &context = getContext();
    ConversionTarget target(context);
    target.addLegalDialect<rk::RKDialect>();
    target.addIllegalOp(OperationName("top.Conv", &context));

    RewritePatternSet patterns(&context);
    patterns.add<TopConvToRK>(&context);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

void rk::registerTopToRKPass() { mlir::PassRegistration<ConvertTopToRK>(); }
