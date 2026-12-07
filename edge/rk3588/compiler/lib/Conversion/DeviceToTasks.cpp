#include "rk/Conversion/DeviceToTasks.h"
#include "rk/IR/ConvTile.h"
#include "rk/IR/RKOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <utility>

namespace {
using namespace mlir;

SmallVector<int64_t> intValues(ArrayAttr attr) {
  return llvm::map_to_vector(attr, [](Attribute item) {
    return cast<IntegerAttr>(item).getInt();
  });
}

ArrayRef<int64_t> shape(Value value) {
  return cast<RankedTensorType>(value.getType()).getShape();
}

int64_t elements(ArrayRef<int64_t> dims) {
  return std::accumulate(dims.begin(), dims.end(), int64_t{1},
                         std::multiplies<int64_t>());
}

StringAttr weightKey(Location loc) {
  if (auto name = dyn_cast<NameLoc>(loc))
    return name.getName();
  if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location member : fused.getLocations())
      if (auto key = weightKey(member))
        return key;
  }
  if (auto call = dyn_cast<CallSiteLoc>(loc)) {
    if (auto key = weightKey(call.getCallee()))
      return key;
    return weightKey(call.getCaller());
  }
  if (auto file = dyn_cast<FileLineColLoc>(loc))
    return file.getFilename();
  return {};
}

class TaskBuilder {
public:
  explicit TaskBuilder(Operation *device) : builder(device), loc(device->getLoc()) {}

  NamedAttribute named(StringRef name, Attribute value) {
    return builder.getNamedAttr(name, value);
  }
  NamedAttribute integer(StringRef name, int64_t value) {
    return named(name, builder.getI64IntegerAttr(value));
  }
  NamedAttribute array(StringRef name, ArrayRef<int64_t> values) {
    return named(name, builder.getI64ArrayAttr(values));
  }
  NamedAttribute string(StringRef name, StringRef value) {
    return named(name, builder.getStringAttr(value));
  }
  NamedAttribute flag(StringRef name, bool value) {
    return named(name, builder.getBoolAttr(value));
  }

  Value buffer(int64_t id, ArrayRef<int64_t> logical, ArrayRef<int64_t> packed,
               Type storage, StringRef layout, int64_t offset, Value source = {},
               ArrayRef<NamedAttribute> extra = {}, int64_t bytes = 0) {
    SmallVector<NamedAttribute> attrs{
        integer("id", id), array("logical_shape", logical),
        array("packed_shape", packed), named("storage_type", TypeAttr::get(storage)),
        string("layout", layout), integer("offset", offset),
    };
    llvm::append_range(attrs, extra);
    auto *definition = source ? source.getDefiningOp() : nullptr;
    if (definition && definition->getName().getStringRef() == "top.Weight")
      attrs.push_back(named("weight_key", weightKey(definition->getLoc())));
    if (bytes == 0)
      bytes = elements(packed) * (storage.getIntOrFloatBitWidth() / 8);
    Type type = MemRefType::get({bytes}, builder.getI8Type());
    ValueRange operands = source ? ValueRange(source) : ValueRange();
    return builder.create<rk::BufferOp>(loc, type, operands, attrs).getBuffer();
  }

  Value feature(int64_t id, ArrayRef<int64_t> logical, ArrayRef<int64_t> packed,
                int64_t offset, Value source = {}, int64_t bytes = 0) {
    return buffer(id, logical, packed, builder.getF16Type(), "nc1hwc2", offset,
                  source, {}, bytes);
  }

  Value constantShape(int64_t id, StringRef blob, ArrayRef<int64_t> dims) {
    int64_t length = dims.size();
    return buffer(id, {length}, {length}, builder.getI64Type(), "linear", 0,
                  {}, {string("blob", blob), array("values", dims)});
  }

  void node(StringRef kind, ValueRange buffers, int64_t inputCount,
            IntegerAttr axis = {}) {
    SmallVector<NamedAttribute> attrs{
        string("kind", kind), integer("input_count", inputCount)};
    if (axis)
      attrs.push_back(named("axis", axis));
    builder.create<rk::ModelNodeOp>(loc, TypeRange{}, buffers, attrs);
  }

  template <typename Op>
  void task(ValueRange buffers, ArrayRef<NamedAttribute> attrs) {
    builder.create<Op>(loc, TypeRange{}, buffers, attrs);
  }

  void finish(Operation *device, Value output, StringRef profile) {
    auto function = device->getParentOfType<func::FuncOp>();
    function->setAttr("rk.model_profile", builder.getStringAttr(profile));
    auto result = builder.create<rk::ResultOp>(loc, device->getResult(0).getType(),
                                              output);
    device->getResult(0).replaceAllUsesWith(result.getOutput());
    device->erase();
  }

  OpBuilder builder;
  Location loc;
};

Value convWeight(TaskBuilder &tb, rk::DeviceConv2DOp conv) {
  return tb.buffer(
      1, shape(conv.getWeight()), intValues(conv.getWeightPackedShapeAttr()),
      tb.builder.getF16Type(), "blocked_weight", conv.getWeightOffset(), conv.getWeight(),
      {tb.string("blob", "conv.weight"), tb.string("packing", "conv_oihw")});
}

void addConvTasks(TaskBuilder &tb, rk::DeviceConv2DOp conv, Value input, Value weight,
                  Value output, int64_t tileHeight, bool chainToNext = false) {
  auto inputShape = shape(conv.getInput());
  auto outputShape = shape(conv.getOutput());
  int64_t height = inputShape[2], width = inputShape[3];
  SmallVector<NamedAttribute> common{
      tb.integer("node", 1), tb.named("strides", conv.getStridesAttr()),
      tb.named("do_relu", conv.getDoReluAttr()), tb.string("input_mode", "single_channel")};
  if (chainToNext)
    common.push_back(tb.flag("chain_to_next", true));
  if (tileHeight > 0 && tileHeight < outputShape[2]) {
    auto strides = intValues(conv.getStridesAttr());
    auto pads = intValues(conv.getPadsAttr());
    for (int64_t row = 0; row < outputShape[2]; row += tileHeight) {
      int64_t rows = std::min(tileHeight, outputShape[2] - row);
      SmallVector<int64_t, 4> tile{row, 0, rows, outputShape[3]};
      auto window = rk::convInputWindow(inputShape.drop_front(2),
                                        shape(conv.getWeight()).drop_front(2), strides, pads, tile);
      auto attrs = common;
      attrs.append({tb.array("tile", tile), tb.array("input_tile", window.tile),
                    tb.array("input_hw", ArrayRef<int64_t>(window.tile).drop_front(2)),
                    tb.array("pads", window.pads)});
      tb.task<rk::TaskConv2DOp>({input, weight, output}, attrs);
    }
  } else {
    common.append({tb.array("input_hw", {height, width}),
                   tb.named("tile", conv.getOutputTileAttr()), tb.named("pads", conv.getPadsAttr()),
                   tb.integer("feature_grains", 64), tb.integer("data_entries", height * width),
                   tb.integer("line_stride", width), tb.integer("surface_stride", width * (height - 1))});
    tb.task<rk::TaskConv2DOp>({input, weight, output}, common);
  }
}

void lower(rk::DeviceConv2DOp conv, int64_t tileHeight) {
  TaskBuilder tb(conv);
  Value weight = convWeight(tb, conv);
  Value input = tb.feature(2, shape(conv.getInput()), intValues(conv.getInputPackedShapeAttr()),
                           conv.getInputOffset(), conv.getInput());
  Value output = tb.feature(3, shape(conv.getOutput()), intValues(conv.getOutputPackedShapeAttr()),
                            conv.getOutputOffset());
  tb.node("InputOperator", {input}, 0);
  tb.node("Conv", {input, weight, output}, 2);
  tb.node("OutputOperator", {output}, 1);
  addConvTasks(tb, conv, input, weight, output, tileHeight);
  tb.finish(conv, output, "conv2d");
}

void addPoolTask(TaskBuilder &tb, rk::DeviceMaxPool2DOp pool, Value input, Value output,
                 int64_t node, bool chainToNext = false) {
  SmallVector<NamedAttribute> attrs{
      tb.integer("node", node), tb.named("tile", pool.getOutputTileAttr()),
      tb.named("kernel_shape", pool.getKernelShapeAttr()), tb.named("strides", pool.getStridesAttr()),
      tb.named("pads", pool.getPadsAttr())};
  if (chainToNext)
    attrs.push_back(tb.flag("chain_to_next", true));
  tb.task<rk::TaskMaxPool2DOp>({input, output}, attrs);
}

void lower(rk::DeviceMaxPool2DOp pool) {
  TaskBuilder tb(pool);
  Value input = tb.feature(1, shape(pool.getInput()), intValues(pool.getInputPackedShapeAttr()),
                           pool.getInputOffset(), pool.getInput());
  Value output = tb.feature(2, shape(pool.getOutput()), intValues(pool.getOutputPackedShapeAttr()),
                            pool.getOutputOffset());
  tb.node("InputOperator", {input}, 0);
  tb.node("MaxPool", {input, output}, 1);
  tb.node("OutputOperator", {output}, 1);
  addPoolTask(tb, pool, input, output, 1);
  tb.finish(pool, output, "max_pool2d");
}

void lower(rk::DeviceConv2DOp conv, rk::DeviceMaxPool2DOp pool) {
  TaskBuilder tb(conv);
  Value weight = convWeight(tb, conv);
  Value input = tb.feature(2, shape(conv.getInput()), intValues(conv.getInputPackedShapeAttr()),
                           conv.getInputOffset(), conv.getInput());
  // The DPU reserves two channel planes. The PPU reads only the first one.
  int64_t intermediateBytes = 2 * elements(intValues(conv.getOutputPackedShapeAttr()));
  Value intermediate = tb.feature(
      3, shape(conv.getOutput()), intValues(pool.getInputPackedShapeAttr()),
      conv.getOutputOffset(), {}, intermediateBytes);
  Value output = tb.feature(
      4, shape(pool.getOutput()), intValues(pool.getOutputPackedShapeAttr()),
      conv.getOutputOffset() + intermediateBytes);
  tb.node("InputOperator", {input}, 0);
  tb.node("Conv", {input, weight, intermediate}, 2);
  tb.node("MaxPool", {intermediate, output}, 1);
  tb.node("OutputOperator", {output}, 1);
  addConvTasks(tb, conv, input, weight, intermediate, 0, /*chainToNext=*/true);
  addPoolTask(tb, pool, intermediate, output, 2);
  tb.finish(pool, output, "conv_max_pool2d");
  conv.erase();
}

void addFlattenTask(TaskBuilder &tb, rk::DeviceFlattenOp flatten, Value input,
                    Value output, int64_t node, bool chainToNext) {
  auto inputShape = shape(flatten.getInput());
  auto outputShape = shape(flatten.getOutput());
  auto dma = intValues(flatten.getDmaShapeAttr());
  int64_t area = dma[0] * dma[1];
  tb.task<rk::TaskRepackOp>(
      {input, output},
      {tb.integer("node", node), tb.named("tile", flatten.getOutputTileAttr()),
       tb.array("dma_hwc", {dma[0], dma[1], inputShape[1]}),
       tb.integer("surface_pixels", area), tb.integer("destination_stride", area * 2),
       tb.array("write_hw", {dma[1] / 4, dma[0] / 2}),
       tb.integer("destination_surface", elements(outputShape) * 2),
       tb.integer("channel_groups", 1), tb.array("cube_notches", {0, 0}),
       tb.integer("source_line_notch", 0), tb.integer("source_surface_notch", 0),
       tb.flag("chain_to_next", chainToNext)});
}

void lower(rk::DeviceFlattenOp flatten) {
  TaskBuilder tb(flatten);
  auto inputShape = shape(flatten.getInput());
  auto outputShape = shape(flatten.getOutput());
  auto packed = intValues(flatten.getInputPackedShapeAttr());
  Value dimensions = tb.constantShape(1, "flattened_2rs_i1", outputShape);
  Value input = tb.feature(2, inputShape, packed, flatten.getInputOffset(), flatten.getInput());
  Value secondary = tb.feature(3, inputShape, packed, flatten.getSecondaryOffset());
  Value output = tb.buffer(4, outputShape, intValues(flatten.getOutputPackedShapeAttr()),
                            tb.builder.getF16Type(), "linear", flatten.getOutputOffset());
  tb.node("InputOperator", {input}, 0);
  tb.node("Reshape", {input, dimensions, secondary, output}, 3, flatten.getAxisAttr());
  tb.node("OutputOperator", {output}, 1);
  addFlattenTask(tb, flatten, input, output, 1, /*chainToNext=*/false);
  tb.finish(flatten, output, "flatten");
}

std::pair<Value, Value> classifierWeights(TaskBuilder &tb, rk::DeviceMatMulOp matmul,
                                         int64_t weightId, int64_t biasId) {
  auto viewShape = intValues(matmul.getFeatureViewAttr());
  int64_t outputs = shape(matmul.getOutput())[1];
  Value weight = tb.buffer(
      weightId, {outputs, viewShape[1], viewShape[2], viewShape[3]},
      intValues(matmul.getWeightPackedShapeAttr()), tb.builder.getF16Type(),
      "blocked_weight", 0, matmul.getWeight(),
      {tb.string("blob", "weight"), tb.string("packing", "matmul_kn")});
  Value bias = tb.buffer(biasId, shape(matmul.getBias()), {16}, tb.builder.getF32Type(),
                         "linear", 0, matmul.getBias(),
                         {tb.string("blob", "bias"), tb.string("packing", "bias_f32")});
  return {weight, bias};
}

void addClassifierTasks(TaskBuilder &tb, rk::DeviceMatMulOp matmul, Value input,
                        Value view, Value weight, Value bias, Value scores,
                        int64_t inputNode) {
  auto viewShape = intValues(matmul.getFeatureViewAttr());
  auto viewPacked = intValues(matmul.getFeaturePackedShapeAttr());
  int64_t channels = viewShape[1], height = viewShape[2], width = viewShape[3];
  tb.task<rk::TaskRepackOp>(
      {input, view},
      {tb.integer("node", inputNode), tb.array("tile", {0, 0, height, width}),
       tb.array("dma_hwc", {channels, 1, height * width}),
       tb.integer("surface_pixels", elements(viewPacked) / viewPacked.back()),
       tb.integer("destination_stride", 16), tb.array("write_hw", {8, 1}),
       tb.integer("destination_surface", 128), tb.integer("channel_groups", 16),
       tb.array("cube_notches", {127, 127}), tb.integer("source_line_notch", 15),
       tb.integer("source_surface_notch", -16128), tb.flag("chain_to_next", true)});
  tb.task<rk::TaskConv2DOp>(
      {view, weight, scores, bias},
      {tb.integer("node", inputNode + 1), tb.array("input_hw", {height, width}),
       tb.array("tile", {0, 0, 1, 1}), tb.array("strides", {1, 1}),
       tb.array("pads", {0, 0, 0, 0}), tb.flag("do_relu", false),
       tb.string("input_mode", "blocked"), tb.integer("feature_grains", 16),
       tb.integer("data_entries", 32), tb.integer("line_stride", 64),
       tb.integer("surface_stride", 64)});
}

void lower(rk::DeviceMatMulOp matmul) {
  TaskBuilder tb(matmul);
  auto inputShape = shape(matmul.getInput());
  auto outputShape = shape(matmul.getOutput());
  auto viewShape = intValues(matmul.getFeatureViewAttr());
  auto viewPacked = intValues(matmul.getFeaturePackedShapeAttr());
  auto featureOffsets = intValues(matmul.getFeatureOffsetsAttr());
  auto scoreOffsets = intValues(matmul.getScoreOffsetsAttr());
  Type half = tb.builder.getF16Type();
  auto [weight, bias] = classifierWeights(tb, matmul, 1, 2);
  Value inputDims = tb.constantShape(3, "input_shape", viewShape);
  Value outputDims = tb.constantShape(4, "output_shape", outputShape);
  Value input = tb.buffer(5, inputShape, inputShape, half, "linear",
                          featureOffsets[0], matmul.getInput());
  Value inputAux = tb.feature(6, inputShape, {1, inputShape[1] / 8, 1, 1, 8}, featureOffsets[1]);
  Value view = tb.feature(7, viewShape, viewPacked, featureOffsets[2]);
  SmallVector<int64_t> scoreShape{1, outputShape[1], 1, 1};
  Value scores = tb.feature(8, scoreShape, {1, 1, 1, 1, 8}, scoreOffsets[0], {}, 32);
  // The CPU reshape uses the reference runtime's auxiliary tensor record.
  Value scoreAux = tb.buffer(9, scoreShape, scoreShape, half, "nchw",
                             scoreOffsets[1], {}, {}, 1);
  Value output = tb.buffer(10, outputShape, outputShape, half, "linear",
                           scoreOffsets[2], {}, {}, 64);
  tb.node("InputOperator", {input}, 0);
  tb.node("Reshape", {input, inputDims, inputAux, view}, 3);
  tb.node("Conv", {view, weight, bias, scores}, 3);
  tb.node("Reshape", {scores, outputDims, scoreAux, output}, 3);
  tb.node("OutputOperator", {output}, 1);
  addClassifierTasks(tb, matmul, input, view, weight, bias, scores, 1);
  tb.finish(matmul, output, "matmul");
}

void lower(rk::DeviceConv2DOp conv, rk::DeviceMaxPool2DOp pool,
           rk::DeviceFlattenOp flatten, rk::DeviceMatMulOp matmul,
           int64_t convTileHeight) {
  TaskBuilder tb(matmul);
  Type half = tb.builder.getF16Type();
  auto flatShape = shape(flatten.getOutput());
  auto viewShape = intValues(matmul.getFeatureViewAttr());
  auto viewPacked = intValues(matmul.getFeaturePackedShapeAttr());
  auto outputShape = shape(matmul.getOutput());
  Value filter = convWeight(tb, conv);
  auto [weight, bias] = classifierWeights(tb, matmul, 2, 3);
  Value flatDims = tb.constantShape(4, "flattened_2rs_i1", flatShape);
  Value inputDims = tb.constantShape(5, "input_shape", viewShape);
  Value outputDims = tb.constantShape(6, "output_shape", outputShape);

  Value input = tb.feature(7, shape(conv.getInput()), intValues(conv.getInputPackedShapeAttr()),
                           conv.getInputOffset(), conv.getInput());
  // Preserve the convolution allocation while exposing one channel plane to pooling.
  int64_t convBytes = 2 * elements(intValues(conv.getOutputPackedShapeAttr()));
  Value convOut = tb.feature(8, shape(conv.getOutput()), intValues(pool.getInputPackedShapeAttr()),
                             conv.getOutputOffset(), {}, convBytes);
  auto pooledShape = shape(pool.getOutput());
  auto pooledPacked = intValues(pool.getOutputPackedShapeAttr());
  int64_t poolOffset = conv.getOutputOffset() + convBytes;
  Value pooled = tb.feature(9, pooledShape, pooledPacked, poolOffset);
  Value flatAux = tb.feature(10, pooledShape, pooledPacked, poolOffset + flatten.getSecondaryOffset());
  int64_t flatOffset = poolOffset + flatten.getOutputOffset();
  Value flat = tb.buffer(11, flatShape, flatShape, half, "linear", flatOffset);

  auto featureOffsets = intValues(matmul.getFeatureOffsetsAttr());
  auto scoreOffsets = intValues(matmul.getScoreOffsetsAttr());
  Value featureAux = tb.feature(12, flatShape, {1, flatShape[1] / 8, 1, 1, 8},
                                flatOffset + featureOffsets[1]);
  Value view = tb.feature(13, viewShape, viewPacked, flatOffset + featureOffsets[2]);
  // The standalone classifier can reuse its input region for scores. Keep
  // it separate here so the first full-graph schedule has no storage aliases.
  int64_t scoreBase = flatOffset + featureOffsets[2] + 2 * elements(viewPacked);
  SmallVector<int64_t> scoreShape{1, outputShape[1], 1, 1};
  Value scores = tb.feature(14, scoreShape, {1, 1, 1, 1, 8}, scoreBase + scoreOffsets[0], {}, 32);
  Value scoreAux = tb.buffer(15, scoreShape, scoreShape, half, "nchw",
                             scoreBase + scoreOffsets[1], {}, {}, 1);
  Value output = tb.buffer(16, outputShape, outputShape, half, "linear",
                           scoreBase + scoreOffsets[2], {}, {}, 64);

  tb.node("InputOperator", {input}, 0);
  tb.node("Conv", {input, filter, convOut}, 2);
  tb.node("MaxPool", {convOut, pooled}, 1);
  tb.node("Reshape", {pooled, flatDims, flatAux, flat}, 3, flatten.getAxisAttr());
  tb.node("Reshape", {flat, inputDims, featureAux, view}, 3);
  tb.node("Conv", {view, weight, bias, scores}, 3);
  tb.node("Reshape", {scores, outputDims, scoreAux, output}, 3);
  tb.node("OutputOperator", {output}, 1);
  addConvTasks(tb, conv, input, filter, convOut, convTileHeight, /*chainToNext=*/true);
  addPoolTask(tb, pool, convOut, pooled, 2, /*chainToNext=*/true);
  addFlattenTask(tb, flatten, pooled, flat, 3, /*chainToNext=*/true);
  addClassifierTasks(tb, matmul, flat, view, weight, bias, scores, 4);
  tb.finish(matmul, output, "workstation");
  flatten.erase();
  pool.erase();
  conv.erase();
}

LogicalResult verifyConvTiles(func::FuncOp function) {
  auto tasks = function.getOps<rk::TaskConv2DOp>();
  auto tiled = llvm::find_if(tasks, [](rk::TaskConv2DOp task) {
    return static_cast<bool>(task.getInputTileAttr());
  });
  if (tiled == tasks.end())
    return success();

  auto first = *tiled;
  auto profile = function->getAttrOfType<StringAttr>("rk.model_profile");
  auto nodes = llvm::to_vector(function.getOps<rk::ModelNodeOp>());
  auto results = function.getOps<rk::ResultOp>();
  auto ret = dyn_cast<func::ReturnOp>(function.getBody().front().back());
  if (!profile || first.getNode() >= nodes.size() ||
      nodes[first.getNode()].getKind() != "Conv" ||
      nodes[first.getNode()].getInputCount() != 2 ||
      !llvm::equal(nodes[first.getNode()].getBuffers(), first.getOperands()) ||
      !llvm::hasSingleElement(results) ||
      !ret || ret.getNumOperands() != 1 || ret.getOperand(0) != (*results.begin()).getOutput())
    return first.emitOpError("tiled convolution requires its model node and buffer bindings");

  bool workstation = profile.getValue() == "workstation";
  if (workstation) {
    auto pools = function.getOps<rk::TaskMaxPool2DOp>();
    if (first.getNode() != 1 || !llvm::hasSingleElement(pools) ||
        (*pools.begin()).getNode() != 2 || (*pools.begin()).getInput() != first.getOutput())
      return first.emitOpError("workstation tiles must feed the first pooling task");
  } else if (profile.getValue() != "conv2d" ||
             !function.getOps<rk::TaskMaxPool2DOp>().empty() ||
             !function.getOps<rk::TaskRepackOp>().empty() ||
             (*results.begin()).getBuffer() != first.getOutput()) {
    return first.emitOpError("tiled convolution requires one model node and its result buffer");
  }
  auto input = first.getInput().getDefiningOp<rk::BufferOp>();
  auto *entry = input.getSource() ? input.getSource().getDefiningOp() : nullptr;
  if (!entry || entry->getName().getStringRef() != "top.Input" ||
      !llvm::equal(entry->getOperands(), function.getArguments()))
    return first.emitOpError("tiled convolution requires a buffer bound to the function input");

  SmallVector<Operation *> group;
  bool passedPool = false;
  for (Operation &operation : function.getBody().front()) {
    if (isa<rk::TaskMaxPool2DOp>(operation))
      passedPool = true;
    auto task = dyn_cast<rk::TaskConv2DOp>(operation);
    if (!task)
      continue;
    if (workstation && task.getNode() != first.getNode() && !task.getInputTileAttr())
      continue;
    if (passedPool)
      return task.emitOpError("tiles of one convolution must precede pooling");
    group.push_back(task);
  }
  return rk::verifyConvTileGroup(group);
}

LogicalResult verifyWeightOperand(Operation *device, Operation *constant, Value operand) {
  if (!constant || constant->getName().getStringRef() != "top.Weight" ||
      constant->getNumOperands() != 0 || constant->getNumResults() != 1 ||
      operand != constant->getResult(0))
    return device->emitOpError("requires named TOP weight operands");
  auto key = weightKey(constant->getLoc());
  if (!key || key.getValue().empty())
    return constant->emitOpError("requires a TOP weight key in its location");
  return success();
}

LogicalResult lowerFunction(func::FuncOp function, int64_t convTileHeight) {
  if (function.getBody().empty() || !llvm::hasSingleElement(function.getBody()) ||
      function.getNumArguments() != 1)
    return function.emitOpError("requires a single block and input for task lowering");
  auto &block = function.getBody().front();
  SmallVector<Operation *> operations;
  for (Operation &op : block) {
    // Logical cleanup can leave unreferenced constants from TOP in place.
    StringRef name = op.getName().getStringRef();
    if (op.getNumOperands() == 0 && op.getNumResults() == 1 &&
        op.getResult(0).use_empty() &&
        (name == "top.Weight" ||
         (name == "top.None" && isa<NoneType>(op.getResult(0).getType()))))
      continue;
    operations.push_back(&op);
  }
  if (function->hasAttr("rk.model_profile")) {
    if (llvm::any_of(operations, [](Operation *op) {
          return op->getName().getStringRef().starts_with("rk.device_");
        }))
      return function.emitOpError("mixes task IR and device operations");
    return verifyConvTiles(function);
  }
  if (operations.size() < 3)
    return function.emitOpError("requires one isolated RK device operation");
  Operation *input = operations.front();
  Operation *device = operations[operations.size() - 2];
  auto ret = dyn_cast<func::ReturnOp>(operations.back());
  if (input->getName().getStringRef() != "top.Input" || input->getNumOperands() != 1 ||
      input->getOperand(0) != function.getArgument(0) || input->getNumResults() != 1 ||
      input->getResult(0).getType() != function.getArgument(0).getType() ||
      device->getNumResults() != 1 || !ret || ret.getNumOperands() != 1 ||
      ret.getOperand(0) != device->getResult(0))
    return function.emitOpError("requires direct input and output bindings for the RK device plan");

  if (operations.size() == 9 && isa<rk::DeviceMatMulOp>(device)) {
    auto matmul = cast<rk::DeviceMatMulOp>(device);
    SmallVector<Operation *> layers;
    for (Operation *op : ArrayRef<Operation *>(operations).drop_front().drop_back())
      if (op->getName().getStringRef() != "top.Weight")
        layers.push_back(op);
    if (layers.size() != 4)
      return matmul.emitOpError("requires four workstation device operations");
    auto conv = dyn_cast<rk::DeviceConv2DOp>(layers[0]);
    auto pool = dyn_cast<rk::DeviceMaxPool2DOp>(layers[1]);
    auto flatten = dyn_cast<rk::DeviceFlattenOp>(layers[2]);
    if (!conv || !pool || !flatten || conv.getInput() != input->getResult(0) ||
        pool.getInput() != conv.getOutput() || flatten.getInput() != pool.getOutput() ||
        matmul.getInput() != flatten.getOutput() || !conv.getOutput().hasOneUse() ||
        !pool.getOutput().hasOneUse() || !flatten.getOutput().hasOneUse())
      return matmul.emitOpError("requires a linear convolution, pooling, flatten and classifier graph");
    auto strides = intValues(conv.getStridesAttr());
    if ((convTileHeight != 0 && convTileHeight != 32) ||
        strides != llvm::ArrayRef<int64_t>({1, 1}))
      return conv.emitOpError("requires a stride-one workstation convolution with no tiling or a tile height of 32");
    if (failed(verifyWeightOperand(conv, conv.getWeight().getDefiningOp(), conv.getWeight())) ||
        failed(verifyWeightOperand(matmul, matmul.getWeight().getDefiningOp(), matmul.getWeight())) ||
        failed(verifyWeightOperand(matmul, matmul.getBias().getDefiningOp(), matmul.getBias())))
      return failure();
    lower(conv, pool, flatten, matmul, convTileHeight);
    return verifyConvTiles(function);
  }

  if (operations.size() == 5) {
    auto conv = dyn_cast<rk::DeviceConv2DOp>(operations[2]);
    auto pool = dyn_cast<rk::DeviceMaxPool2DOp>(device);
    if (conv && pool) {
      if (conv.getInput() != input->getResult(0) || pool.getInput() != conv.getOutput() ||
          !conv.getOutput().hasOneUse())
        return pool.emitOpError("requires a direct convolution to max-pooling chain");
      if (failed(verifyWeightOperand(conv, operations[1], conv.getWeight())))
        return failure();
      auto strides = intValues(conv.getStridesAttr());
      if (convTileHeight != 0 || strides != llvm::ArrayRef<int64_t>({1, 1}))
        return conv.emitOpError("requires an untiled, stride-one convolution before max pooling");
      lower(conv, pool);
      return success();
    }
  }

  if (!isa<rk::DeviceConv2DOp, rk::DeviceMaxPool2DOp, rk::DeviceFlattenOp,
           rk::DeviceMatMulOp>(device) ||
      operations.size() != device->getNumOperands() + 2 ||
      device->getOperand(0) != input->getResult(0))
    return function.emitOpError("requires an isolated operation, Conv to MaxPool, or the workstation graph");
  for (unsigned index = 1; index < device->getNumOperands(); ++index) {
    if (failed(verifyWeightOperand(device, operations[index], device->getOperand(index))))
      return failure();
  }

  if (auto conv = dyn_cast<rk::DeviceConv2DOp>(device)) {
    lower(conv, convTileHeight);
    return verifyConvTiles(function);
  }
  if (auto pool = dyn_cast<rk::DeviceMaxPool2DOp>(device))
    lower(pool);
  else if (auto flatten = dyn_cast<rk::DeviceFlattenOp>(device))
    lower(flatten);
  else
    lower(cast<rk::DeviceMatMulOp>(device));
  return success();
}

class LowerDeviceToTasks
    : public PassWrapper<LowerDeviceToTasks, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerDeviceToTasks)

  LowerDeviceToTasks() = default;
  explicit LowerDeviceToTasks(int64_t height) { convTileHeight = height; }
  LowerDeviceToTasks(const LowerDeviceToTasks &other) : PassWrapper(other) {}

  StringRef getArgument() const override { return "lower-device-to-tasks"; }
  StringRef getDescription() const override {
    return "Lower a supported RK device graph to a buffer and task plan";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, rk::RKDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    if (convTileHeight < 0) {
      module.emitError("conv-tile-height must be non-negative");
      signalPassFailure();
      return;
    }
    auto main = module.lookupSymbol<func::FuncOp>("main");
    if (!main || !llvm::hasSingleElement(*module.getBody())) {
      module.emitError("task lowering requires a single @main function");
      signalPassFailure();
      return;
    }
    if (failed(lowerFunction(main, convTileHeight)))
      signalPassFailure();
  }

private:
  Option<int64_t> convTileHeight{
      *this, "conv-tile-height",
      llvm::cl::desc("Plan height tiles for convolution (zero uses the whole output)"),
      llvm::cl::init(0)};
};
} // namespace

std::unique_ptr<mlir::Pass> rk::createDeviceToTasksPass(int64_t convTileHeight) {
  return std::make_unique<LowerDeviceToTasks>(convTileHeight);
}

void rk::registerDeviceToTasksPass() {
  mlir::PassRegistration<LowerDeviceToTasks>();
}
