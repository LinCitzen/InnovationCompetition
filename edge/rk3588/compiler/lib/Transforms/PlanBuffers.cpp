#include "rk/Transforms/PlanBuffers.h"
#include "rk/IR/ConvTile.h"
#include "rk/IR/RKOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <limits>

namespace {
using namespace mlir;

constexpr uint64_t alignment = 64;

struct Lifetime {
  rk::BufferOp op;
  uint64_t offset;
  uint64_t size;
  int first = -1;
  int last = -1;
  bool runtime = false;
  bool input = false;

  uint64_t end() const { return offset + size; }
};

bool overlaps(const Lifetime &a, const Lifetime &b) {
  bool liveTogether = a.first <= b.last && b.first <= a.last;
  return liveTogether && a.offset < b.end() && b.offset < a.end();
}

LogicalResult verifyPlacement(ArrayRef<Lifetime> buffers) {
  for (auto [index, buffer] : llvm::enumerate(buffers)) {
    if (buffer.offset % alignment ||
        buffer.end() > std::numeric_limits<uint32_t>::max())
      return buffer.op->emitOpError(
          "requires an aligned 32-bit workspace range");
    for (const Lifetime &other : buffers.take_front(index))
      if (overlaps(buffer, other))
        return buffer.op->emitOpError("workspace overlap with live buffer ")
               << rk::BufferOp(other.op).getId();
  }
  return success();
}

LogicalResult verifyEffects(Operation *task, ValueRange reads,
                            ValueRange writes) {
  auto interface = dyn_cast<MemoryEffectOpInterface>(task);
  if (!interface)
    return task->emitOpError("task must declare memory effects");

  SmallVector<MemoryEffects::EffectInstance> effects;
  interface.getEffects(effects);
  llvm::DenseSet<Value> seenReads, seenWrites;
  for (const auto &effect : effects) {
    Value buffer = effect.getValue();
    if (isa<MemoryEffects::Read>(effect.getEffect()) &&
        llvm::is_contained(reads, buffer))
      seenReads.insert(buffer);
    else if (isa<MemoryEffects::Write>(effect.getEffect()) &&
             llvm::is_contained(writes, buffer))
      seenWrites.insert(buffer);
    else
      return task->emitOpError(
          "memory effect is outside the runtime node's data bindings");
  }
  if (llvm::any_of(reads,
                   [&](Value value) { return !seenReads.contains(value); }) ||
      llvm::any_of(writes,
                   [&](Value value) { return !seenWrites.contains(value); }) ||
      llvm::any_of(task->getOperands(), [&](Value value) {
        return !seenReads.contains(value) && !seenWrites.contains(value);
      }))
    return task->emitOpError("memory effects do not match the runtime node");
  return success();
}

using TaskSchedule = SmallVector<SmallVector<Operation *>>;

LogicalResult groupTasks(ArrayRef<Operation *> tasks, TaskSchedule &schedule) {
  int64_t previousNode = 0;
  Operation *previous = nullptr;
  for (Operation *task : tasks) {
    auto attr = task->getAttrOfType<IntegerAttr>("node");
    int64_t node = attr ? attr.getInt() : 0;
    if (node <= 0 || node >= static_cast<int64_t>(schedule.size()) - 1 ||
        node < previousNode)
      return task->emitOpError("requires tasks in runtime node order");
    if (previous) {
      auto chain = previous->getAttrOfType<BoolAttr>("chain_to_next");
      auto tile = dyn_cast<rk::TaskConv2DOp>(previous);
      // Codegen links consecutive Conv tiles at the same node implicitly.
      bool implicitTileLink =
          node == previousNode && tile && tile.getInputTileAttr();
      if (!(chain && chain.getValue()) && !implicitTileLink)
        return previous->emitOpError(
            "requires a serial task chain for workspace planning");
    }

    schedule[node].push_back(task);
    previousNode = node;
    previous = task;
  }
  auto tail = tasks.back()->getAttrOfType<BoolAttr>("chain_to_next");
  if (tail && tail.getValue())
    return tasks.back()->emitOpError("last task cannot chain to another task");
  return success();
}

LogicalResult analyze(ModuleOp module, SmallVectorImpl<Lifetime> &buffers,
                      bool compact) {
  auto main = module.lookupSymbol<func::FuncOp>("main");
  auto profile =
      main ? main->getAttrOfType<StringAttr>("rk.model_profile") : StringAttr();
  if (!profile || !llvm::hasSingleElement(*module.getBody()) ||
      !llvm::hasSingleElement(main.getBody()) || main.getNumArguments() != 1)
    return module.emitError(
        "workspace planning requires a single-block RK task plan");

  // These are Runtime storage policies for existing RKNN descriptors. The
  // task topology and all data dependencies come from the IR below.
  bool inputReusable = profile.getValue() == "matmul";
  bool lateRuntimeSlots =
      compact && (profile.getValue() == "workstation" ||
                  profile.getValue() == "workstation_pool_view");

  auto &block = main.getBody().front();
  SmallVector<rk::ModelNodeOp> nodes;
  SmallVector<Operation *> tasks;
  SmallVector<rk::ResultOp> results;
  llvm::DenseMap<Value, unsigned> indices;
  llvm::DenseSet<uint64_t> ids;
  for (Operation &op : block) {
    if (auto buffer = dyn_cast<rk::BufferOp>(op)) {
      if (!ids.insert(buffer.getId()).second)
        return buffer.emitOpError("duplicate buffer ID in task plan");
      if (!buffer.getBlobAttr()) {
        indices[buffer.getBuffer()] = buffers.size();
        auto size =
            cast<MemRefType>(buffer.getBuffer().getType()).getDimSize(0);
        buffers.push_back({buffer, buffer.getOffset(),
                           llvm::alignTo(uint64_t(size), alignment)});
      }
    } else if (auto node = dyn_cast<rk::ModelNodeOp>(op)) {
      nodes.push_back(node);
    } else if (auto result = dyn_cast<rk::ResultOp>(op)) {
      results.push_back(result);
    } else {
      StringRef name = op.getName().getStringRef();
      if (name.starts_with("rk.task_"))
        tasks.push_back(&op);
      else if (!isa<func::ReturnOp>(op) && name != "top.Input" &&
               name != "top.Weight" && name != "top.None")
        return op.emitOpError("unsupported operation in workspace task plan");
    }
  }

  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (nodes.size() < 3 || tasks.empty() || results.size() != 1 || !ret ||
      !llvm::hasSingleElement(ret.getOperands()) ||
      ret.getOperand(0) != results.front().getOutput())
    return main.emitOpError(
        "requires model nodes, hardware tasks and one RK result");

  auto entryNode = nodes.front();
  auto exitNode = nodes.back();
  Value result = results.front().getBuffer();
  if (entryNode.getKind() != "InputOperator" ||
      entryNode.getInputCount() != 0 ||
      !llvm::hasSingleElement(entryNode.getBuffers()))
    return entryNode.emitOpError("requires one runtime input binding");
  if (exitNode.getKind() != "OutputOperator" || exitNode.getInputCount() != 1 ||
      !llvm::hasSingleElement(exitNode.getBuffers()) ||
      exitNode.getBuffers().front() != result)
    return exitNode.emitOpError("runtime output must match the RK result");

  Value initial = entryNode.getBuffers().front();
  auto input = initial.getDefiningOp<rk::BufferOp>();
  auto *entry = input.getSource() ? input.getSource().getDefiningOp() : nullptr;
  if (!indices.count(initial) || input.getOffset() != 0 || !entry ||
      entry->getName().getStringRef() != "top.Input" ||
      !llvm::equal(entry->getOperands(), main.getArguments()))
    return input.emitOpError(
        "requires the imported graph input at workspace offset zero");

  // Model nodes supply the serial stages. All tiles in a group must finish
  // before the next node can observe that node's output.
  TaskSchedule schedule(nodes.size());
  if (failed(groupTasks(tasks, schedule)))
    return failure();

  int readback = nodes.size() - 1;
  Lifetime &inputLife = buffers[indices.lookup(initial)];
  inputLife.first = 0;
  inputLife.last = inputReusable ? 0 : readback;
  inputLife.input = true;
  llvm::DenseSet<Value> auxiliaries;
  bool inHostSuffix = false;
  for (int step = 1; step < readback; ++step) {
    rk::ModelNodeOp node = nodes[step];
    const auto &group = schedule[step];
    bool host = group.empty();
    if (node.getKind() == "InputOperator" || node.getKind() == "OutputOperator")
      return node.emitOpError("runtime boundary node is out of order");
    if ((host && node.getKind() != "Reshape") || (!host && inHostSuffix))
      return node.emitOpError(
          "unsupported host scheduling outside the terminal Reshape sequence");
    inHostSuffix |= host;

    ValueRange reads = node.getBuffers().take_front(node.getInputCount());
    ValueRange writes = node.getBuffers().drop_front(node.getInputCount());
    if (writes.empty())
      return node.emitOpError("requires a produced data buffer");
    if (node.getKind() == "Reshape") {
      if (reads.size() != 3 || writes.size() != 1 ||
          !reads[1].getDefiningOp<rk::BufferOp>().getValuesAttr())
        return node.emitOpError("requires a Reshape data input, constant shape "
                                "and auxiliary buffer");
      Value auxiliary = reads[2];
      auto aux = indices.find(auxiliary);
      if (aux == indices.end() || buffers[aux->second].op.getSource() ||
          buffers[aux->second].first >= 0 ||
          !auxiliaries.insert(auxiliary).second)
        return node.emitOpError("requires a dedicated auxiliary buffer");
      Lifetime &lifetime = buffers[aux->second];
      lifetime.runtime = true;
      lifetime.first = (lateRuntimeSlots || (host && inputReusable)) ? step : 0;
      lifetime.last = readback;
      reads = reads.take_front(1);
    }

    if (!host) {
      for (Operation *task : group)
        if (failed(verifyEffects(task, reads, writes)))
          return failure();
      auto conv = dyn_cast<rk::TaskConv2DOp>(group.front());
      if ((group.size() > 1 || (conv && conv.getInputTileAttr())) &&
          failed(rk::verifyConvTileGroup(group)))
        return failure();
    }

    for (Value read : reads) {
      auto buffer = read.getDefiningOp<rk::BufferOp>();
      if (buffer.getBlobAttr())
        continue;
      Lifetime &lifetime = buffers[indices.lookup(read)];
      if (lifetime.first < 0 || auxiliaries.contains(read))
        return node.emitOpError("reads an uninitialized feature buffer");
      lifetime.last = std::max(lifetime.last, step);
      lifetime.runtime |= host && !lifetime.input;
    }
    for (Value output : writes) {
      auto dest = indices.find(output);
      if (dest == indices.end() || buffers[dest->second].first >= 0 ||
          buffers[dest->second].op.getSource())
        return node.emitOpError("requires one producer per feature buffer");
      Lifetime &lifetime = buffers[dest->second];
      lifetime.first = lifetime.last = step;
      lifetime.runtime = host;
    }
  }

  Lifetime &resultLife = buffers[indices.lookup(result)];
  if (resultLife.first < 0 || auxiliaries.contains(result))
    return exitNode.emitOpError("reads an uninitialized result buffer");
  resultLife.last = readback;
  // The guarded Runtime leaves task-backed Reshape auxiliaries untouched.
  // For its compact modes the Runtime slots share a conservative common
  // interval starting at the earliest of their data/metadata events.
  int runtimeStart = readback;
  if (lateRuntimeSlots)
    for (const auto &buffer : buffers)
      if (buffer.runtime)
        runtimeStart = std::min(runtimeStart, buffer.first);
  for (auto &buffer : buffers) {
    if (buffer.first < 0)
      return buffer.op.emitOpError("feature buffer has no known runtime use");
    if (!buffer.runtime)
      continue;
    if (lateRuntimeSlots)
      buffer.first = runtimeStart;
    else if (!inputReusable)
      buffer.first = 0;
    buffer.last = readback;
  }
  return success();
}

uint64_t workspaceSize(ArrayRef<Lifetime> buffers) {
  uint64_t size = 0;
  for (const Lifetime &buffer : buffers)
    size = std::max(size, buffer.end());
  return size;
}

void placeFirstFit(Lifetime &buffer, SmallVectorImpl<Lifetime> &placed) {
  buffer.offset = 0;
  while (true) {
    auto conflict = llvm::find_if(placed, [&](const Lifetime &previous) {
      return overlaps(buffer, previous);
    });
    if (conflict == placed.end())
      break;
    buffer.offset = conflict->end();
  }
  placed.push_back(buffer);
}

void allocate(SmallVectorImpl<Lifetime> &buffers, bool compact) {
  SmallVector<Lifetime> placed;
  SmallVector<Lifetime *> temporaries;
  for (auto &buffer : buffers) {
    if (buffer.input)
      placed.push_back(buffer);
    else if (!buffer.runtime)
      temporaries.push_back(&buffer);
  }
  llvm::stable_sort(temporaries, [](const Lifetime *a, const Lifetime *b) {
    return a->first < b->first;
  });
  for (Lifetime *buffer : temporaries)
    placeFirstFit(*buffer, placed);
  if (compact) {
    for (auto &buffer : buffers)
      if (buffer.runtime)
        placeFirstFit(buffer, placed);
    return;
  }
  uint64_t tail = workspaceSize(placed);
  for (auto &buffer : buffers)
    if (buffer.runtime) {
      buffer.offset = tail;
      tail = buffer.end();
    }
}

class PlanBuffers : public PassWrapper<PlanBuffers, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanBuffers)
  explicit PlanBuffers(bool compactWorkspace = false) {
    compact = compactWorkspace;
  }
  PlanBuffers(const PlanBuffers &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "rk-plan-buffers"; }
  StringRef getDescription() const override {
    return "Reuse workspace slots in a serial RK task plan";
  }
  void runOnOperation() override {
    SmallVector<Lifetime> buffers;
    if (failed(analyze(getOperation(), buffers, compact)) ||
        failed(verifyPlacement(buffers))) {
      signalPassFailure();
      return;
    }
    uint64_t original = workspaceSize(buffers);
    allocate(buffers, compact);
    if (workspaceSize(buffers) >= original) {
      markAllAnalysesPreserved();
      return;
    }
    if (failed(verifyPlacement(buffers))) {
      signalPassFailure();
      return;
    }
    for (auto &buffer : buffers)
      buffer.op.setOffsetAttr(
          IntegerAttr::get(IntegerType::get(&getContext(), 64), buffer.offset));
  }

private:
  Option<bool> compact{
      *this, "compact",
      llvm::cl::desc("Reuse the retired convolution range for Runtime slots"),
      llvm::cl::init(false)};
};

class VerifyTaskPlan
    : public PassWrapper<VerifyTaskPlan, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyTaskPlan)
  explicit VerifyTaskPlan(bool compactWorkspace = false) {
    compact = compactWorkspace;
  }
  VerifyTaskPlan(const VerifyTaskPlan &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "rk-verify-task-plan"; }
  StringRef getDescription() const override {
    return "Verify workspace lifetimes and offsets in a serial RK task plan";
  }
  void runOnOperation() override {
    SmallVector<Lifetime> buffers;
    if (failed(analyze(getOperation(), buffers, compact)) ||
        failed(verifyPlacement(buffers))) {
      signalPassFailure();
      return;
    }
    markAllAnalysesPreserved();
  }

private:
  Option<bool> compact{
      *this, "compact",
      llvm::cl::desc("Check the compact Runtime lifetime policy"),
      llvm::cl::init(false)};
};
} // namespace

std::unique_ptr<mlir::Pass> rk::createPlanBuffersPass(bool compact) {
  return std::make_unique<PlanBuffers>(compact);
}

std::unique_ptr<mlir::Pass> rk::createVerifyTaskPlanPass(bool compact) {
  return std::make_unique<VerifyTaskPlan>(compact);
}

void rk::registerBufferPlanningPasses() {
  mlir::PassRegistration<PlanBuffers>();
  mlir::PassRegistration<VerifyTaskPlan>();
}
