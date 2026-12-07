#include "rk/Conversion/TopToRK.h"
#include "rk/IR/RKOps.h"

#include "mlir/IR/Builders.h"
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

bool supportsTopMaxPool(Operation *op) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 1)
    return false;
  for (Type valueType : {op->getOperand(0).getType(), op->getResult(0).getType()}) {
    auto type = dyn_cast<RankedTensorType>(valueType);
    if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
        !type.getElementType().isF32())
      return false;
  }
  for (StringRef name : {"is_adaptive", "do_relu", "ceil_mode"}) {
    if (Attribute value = op->getAttr(name)) {
      auto flag = dyn_cast<BoolAttr>(value);
      if (!flag || flag.getValue())
        return false;
    }
  }
  Builder builder(op->getContext());
  if (Attribute keepDims = op->getAttr("keepdims"))
    if (keepDims != builder.getBoolAttr(true))
      return false;
  if (Attribute autoPad = op->getAttr("auto_pad"))
    if (autoPad != builder.getStringAttr("NOTSET"))
      return false;
  if (Attribute dilations = op->getAttr("dilations"))
    if (dilations != builder.getI64ArrayAttr({1, 1}))
      return false;
  return op->getAttr("pads") == builder.getI64ArrayAttr({0, 0, 0, 0}) &&
         op->hasAttr("kernel_shape") && op->hasAttr("strides");
}

class TopMaxPoolToRK : public ConversionPattern {
public:
  explicit TopMaxPoolToRK(MLIRContext *context)
      : ConversionPattern("top.MaxPool", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(
      Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const override {
    if (!supportsTopMaxPool(op))
      return rewriter.notifyMatchFailure(op, "requires static unpadded max pooling");
    SmallVector<NamedAttribute> attrs;
    for (StringRef name : {"kernel_shape", "strides", "pads"})
      attrs.push_back(rewriter.getNamedAttr(name, op->getAttr(name)));
    rewriter.replaceOpWithNewOp<rk::MaxPool2DOp>(
        op, op->getResultTypes(), operands, attrs);
    return success();
  }
};

bool supportsTopFlatten(Operation *op) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 1)
    return false;
  auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto output = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!input || !output || input.getRank() != 4 || output.getRank() != 2 ||
      !input.hasStaticShape() || !output.hasStaticShape() ||
      !input.getElementType().isF32() || !output.getElementType().isF32())
    return false;
  Builder builder(op->getContext());
  if (op->getAttr("flatten_start_dim") != builder.getI64IntegerAttr(1))
    return false;
  Attribute shape = op->getAttr("shape");
  return !shape || shape == builder.getI64ArrayAttr(output.getShape());
}

class TopFlattenToRK : public ConversionPattern {
public:
  explicit TopFlattenToRK(MLIRContext *context)
      : ConversionPattern("top.Reshape", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(
      Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const override {
    if (!supportsTopFlatten(op))
      return rewriter.notifyMatchFailure(op, "requires static NCHW flatten with axis 1");
    auto axis = rewriter.getNamedAttr("axis", op->getAttr("flatten_start_dim"));
    rewriter.replaceOpWithNewOp<rk::FlattenOp>(
        op, op->getResultTypes(), operands, ArrayRef<NamedAttribute>{axis});
    return success();
  }
};

bool supportsTopMatMul(Operation *op) {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return false;
  for (unsigned index : {1u, 2u}) {
    auto *def = op->getOperand(index).getDefiningOp();
    if (!def || def->getName().getStringRef() != "top.Weight")
      return false;
  }
  Builder builder(op->getContext());
  for (StringRef name : {"do_relu", "hdim_is_batch", "is_lora", "left_transpose",
                        "right_transpose", "output_transpose"}) {
    if (Attribute flag = op->getAttr(name))
      if (flag != builder.getBoolAttr(false))
        return false;
  }
  if (Attribute keep = op->getAttr("keep_dims"))
    if (keep != builder.getBoolAttr(true))
      return false;
  if (Attribute quant = op->getAttr("dq_type"))
    if (quant != builder.getStringAttr("NONE"))
      return false;
  auto hasRank = [](Type type, int64_t rank) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape() && tensor.getRank() == rank &&
           tensor.getElementType().isF32();
  };
  return hasRank(op->getOperand(0).getType(), 2) &&
         hasRank(op->getOperand(1).getType(), 2) &&
         hasRank(op->getOperand(2).getType(), 1) &&
         hasRank(op->getResult(0).getType(), 2);
}

class TopMatMulToRK : public ConversionPattern {
public:
  explicit TopMatMulToRK(MLIRContext *context)
      : ConversionPattern("top.MatMul", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(
      Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const override {
    if (!supportsTopMatMul(op))
      return rewriter.notifyMatchFailure(op, "requires static matmul with constant weight and bias");
    rewriter.replaceOpWithNewOp<rk::MatMulOp>(
        op, op->getResultTypes(), operands, ArrayRef<NamedAttribute>{});
    return success();
  }
};

class ConvertTopToRK
    : public PassWrapper<ConvertTopToRK, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertTopToRK)

  StringRef getArgument() const override { return "convert-top-to-rk"; }
  StringRef getDescription() const override {
    return "Lower supported TOP operations to the RK dialect";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<rk::RKDialect>();
  }

  void runOnOperation() override {
    auto &context = getContext();
    ConversionTarget target(context);
    target.addLegalDialect<rk::RKDialect>();
    target.addIllegalOp(OperationName("top.Conv", &context));
    target.addDynamicallyLegalOp(OperationName("top.MaxPool", &context),
                                [](Operation *op) { return !supportsTopMaxPool(op); });
    target.addDynamicallyLegalOp(OperationName("top.Reshape", &context),
                                [](Operation *op) { return !supportsTopFlatten(op); });
    target.addDynamicallyLegalOp(OperationName("top.MatMul", &context),
                                [](Operation *op) { return !supportsTopMatMul(op); });

    RewritePatternSet patterns(&context);
    patterns.add<TopConvToRK, TopMaxPoolToRK, TopFlattenToRK, TopMatMulToRK>(&context);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

void rk::registerTopToRKPass() { mlir::PassRegistration<ConvertTopToRK>(); }
