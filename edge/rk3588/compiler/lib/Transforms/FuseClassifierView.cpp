#include "rk/Transforms/FuseClassifierView.h"
#include "rk/IR/RKOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace {
using namespace mlir;

LogicalResult fuseClassifierView(ModuleOp module) {
  auto main = module.lookupSymbol<func::FuncOp>("main");
  auto profile =
      main ? main->getAttrOfType<StringAttr>("rk.model_profile") : StringAttr();
  if (!profile || profile.getValue() != "workstation" ||
      !llvm::hasSingleElement(*module.getBody()) ||
      !llvm::hasSingleElement(main.getBody()))
    return module.emitError(
        "classifier view fusion requires the workstation task profile");

  auto &block = main.getBody().front();
  auto nodes = llvm::to_vector(block.getOps<rk::ModelNodeOp>());
  auto convolutions = llvm::to_vector(block.getOps<rk::TaskConv2DOp>());
  auto pools = llvm::to_vector(block.getOps<rk::TaskMaxPool2DOp>());
  auto repacks = llvm::to_vector(block.getOps<rk::TaskRepackOp>());
  if (nodes.size() != 8 || convolutions.size() != 2 || pools.size() != 1 ||
      repacks.size() != 2)
    return main.emitOpError(
        "classifier view fusion requires the five workstation tasks");

  auto pool = pools.front();
  auto flatten = repacks.front();
  auto repack = repacks.back();
  auto classifier = convolutions.back();
  auto flatNode = nodes[3];
  auto repackNode = nodes[4];
  auto classifierNode = nodes[5];
  if (pool.getNode() != 2 || flatten.getNode() != 3 || repack.getNode() != 4 ||
      classifier.getNode() != 5 || classifier.getInputMode() != "blocked" ||
      !convolutions.front().getChainToNext().value_or(false) ||
      !pool.getChainToNext().value_or(false) ||
      classifier.getChainToNext().value_or(false) ||
      !flatten.getChainToNext() || !repack.getChainToNext() ||
      !classifier.getBias() || flatten.getSource() != pool.getOutput() ||
      repack.getSource() != flatten.getDestination() ||
      classifier.getInput() != repack.getDestination())
    return main.emitOpError("classifier view fusion requires pool, Flatten and "
                            "classifier in a chain");

  auto matchesReshape = [](rk::ModelNodeOp node, rk::TaskRepackOp task) {
    return node.getKind() == "Reshape" && node.getInputCount() == 3 &&
           node.getBuffers().size() == 4 &&
           node.getBuffers().front() == task.getSource() &&
           node.getBuffers().back() == task.getDestination();
  };
  auto classifierInputs = classifierNode.getBuffers();
  if (!matchesReshape(flatNode, flatten) || flatNode.getAxis() != 1 ||
      !matchesReshape(repackNode, repack) ||
      classifierNode.getKind() != "Conv" ||
      classifierNode.getInputCount() != 3 || classifierInputs.size() != 4 ||
      classifierInputs[0] != classifier.getInput() ||
      classifierInputs[1] != classifier.getWeight() ||
      classifierInputs[2] != classifier.getBias() ||
      classifierInputs[3] != classifier.getOutput())
    return main.emitOpError(
        "classifier view fusion does not match the runtime nodes");

  auto pooled = pool.getOutput().getDefiningOp<rk::BufferOp>();
  auto packed = cast<MemRefType>(pool.getOutput().getType());
  OpBuilder builder(module.getContext());
  auto flatShape = flatNode.getBuffers()[1].getDefiningOp<rk::BufferOp>();
  auto viewShape = repackNode.getBuffers()[1].getDefiningOp<rk::BufferOp>();
  if (pooled.getLogicalShapeAttr() != builder.getI64ArrayAttr({1, 8, 32, 32}) ||
      packed.getDimSize(0) != 16384 ||
      flatShape.getValuesAttr() != builder.getI64ArrayAttr({1, 8192}) ||
      viewShape.getValuesAttr() != builder.getI64ArrayAttr({1, 64, 8, 16}))
    return pool.emitOpError("requires a dense 32x32x8 pooled allocation");

  llvm::SmallDenseSet<Operation *, 8> deadUsers{
      flatten, repack, flatNode, repackNode, classifier, classifierNode};
  SmallVector<rk::BufferOp> removed;
  const SmallVector<Value> obsolete{
      flatNode.getBuffers()[1],   flatNode.getBuffers()[2],
      flatten.getDestination(),   repackNode.getBuffers()[1],
      repackNode.getBuffers()[2], repack.getDestination()};
  for (Value value : obsolete) {
    auto buffer = value.getDefiningOp<rk::BufferOp>();
    if (llvm::is_contained(removed, buffer) ||
        llvm::any_of(value.getUsers(), [&](Operation *user) {
          return !deadUsers.contains(user) ||
                 ((user == classifier || user == classifierNode) &&
                  value != repack.getDestination());
        }))
      return buffer.emitOpError(
          "classifier view fusion requires private reshape buffers");
    removed.push_back(buffer);
  }
  auto score = classifier.getOutput().getDefiningOp<rk::BufferOp>();
  auto scoreNode = nodes[6];
  if (scoreNode.getKind() != "Reshape" || scoreNode.getBuffers().size() != 4 ||
      scoreNode.getBuffers().front() != score.getBuffer())
    return scoreNode.emitOpError("requires the terminal CPU score reshape");
  auto scoreAux = scoreNode.getBuffers()[2].getDefiningOp<rk::BufferOp>();
  auto output = scoreNode.getBuffers()[3].getDefiningOp<rk::BufferOp>();
  if (!scoreAux || !output || scoreAux == output || scoreAux == score ||
      output == score || llvm::is_contained(removed, scoreAux) ||
      llvm::is_contained(removed, output))
    return scoreNode.emitOpError(
        "requires separate score and CPU reshape allocations");

  auto weight = classifier.getWeight().getDefiningOp<rk::BufferOp>();
  if (!weight.getPackingAttr() ||
      weight.getPackingAttr().getValue() != "matmul_kn" ||
      llvm::any_of(weight.getBuffer().getUsers(), [&](Operation *user) {
        return user != classifier && user != classifierNode;
      }))
    return weight.emitOpError(
        "requires private Flatten-order classifier weights");

  classifier->setOperand(0, pooled.getBuffer());
  classifier->setAttr("input_mode", builder.getStringAttr("pool_view"));
  classifier->setAttr("node", builder.getI64IntegerAttr(3));
  classifierNode->setOperand(0, pooled.getBuffer());
  weight->setAttr("packing", builder.getStringAttr("matmul_pool_kn"));
  flatten.erase();
  repack.erase();
  flatNode.erase();
  repackNode.erase();
  for (auto buffer : removed)
    buffer.erase();

  int64_t id = 1;
  uint64_t tail = 0;
  for (auto buffer : block.getOps<rk::BufferOp>()) {
    buffer->setAttr("id", builder.getI64IntegerAttr(id++));
    if (!buffer.getBlobAttr() && buffer != score && buffer != scoreAux &&
        buffer != output) {
      auto extent =
          cast<MemRefType>(buffer.getBuffer().getType()).getDimSize(0);
      tail = std::max(tail, buffer.getOffset() + extent);
    }
  }
  for (auto buffer : {score, scoreAux, output}) {
    tail = llvm::alignTo(tail, 64);
    buffer->setAttr("offset", builder.getI64IntegerAttr(tail));
    tail += cast<MemRefType>(buffer.getBuffer().getType()).getDimSize(0);
  }
  main->setAttr("rk.model_profile",
                builder.getStringAttr("workstation_pool_view"));
  return success();
}

class FuseClassifierView
    : public PassWrapper<FuseClassifierView, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseClassifierView)

  StringRef getArgument() const override { return "rk-fuse-classifier-view"; }
  StringRef getDescription() const override {
    return "Use pooled bytes directly as the workstation classifier input";
  }
  void runOnOperation() override {
    if (failed(fuseClassifierView(getOperation())))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> rk::createFuseClassifierViewPass() {
  return std::make_unique<FuseClassifierView>();
}

void rk::registerFuseClassifierViewPass() {
  mlir::PassRegistration<FuseClassifierView>(createFuseClassifierViewPass);
}
