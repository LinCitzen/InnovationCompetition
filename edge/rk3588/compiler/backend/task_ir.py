"""Read verified RK task MLIR and materialize its declared buffers."""

from dataclasses import dataclass
import struct

import numpy as np

from .device_ir import load_weight, read_int_array
from .ops.conv2d import WEIGHT_LAYOUT, Conv2DAttributes, pack_oihw
from .ops.max_pool2d import MaxPool2DAttributes
from .program import FEATURE_LAYOUT, FP16, DeviceTensor, GraphNode, ModelGraph

STORAGE_CODES = {"f16": FP16, "f32": 1, "i64": 7}
LAYOUT_CODES = {"linear": 0, "nchw": 2, "nc1hwc2": FEATURE_LAYOUT, "blocked_weight": WEIGHT_LAYOUT}


@dataclass(frozen=True)
class Task:
    kind: str
    node: int
    buffers: tuple[int, ...]
    attrs: dict[str, object]


@dataclass(frozen=True)
class TaskPlan:
    profile: str
    graph: ModelGraph
    constants: dict[str, bytes]
    constant_ids: frozenset[int]
    tasks: tuple[Task, ...]


def _buffer_id(value):
    from mlir import ir

    owner = ir.OpResult(value).owner
    if owner.name != "rk.buffer":
        raise ValueError("任务和模型节点应引用 rk.buffer")
    return ir.IntegerAttr(owner.attributes["id"]).value


def _task_attributes(attrs):
    from mlir import ir

    data = {}
    for field in attrs:
        value = field.attr
        if ir.BoolAttr.isinstance(value):
            data[field.name] = ir.BoolAttr(value).value
        elif ir.IntegerAttr.isinstance(value):
            data[field.name] = ir.IntegerAttr(value).value
        elif ir.StringAttr.isinstance(value):
            data[field.name] = ir.StringAttr(value).value
        else:
            data[field.name] = read_int_array(value)
    return data


def _pack_matmul_filter(weight, tensor):
    _, groups, height, width, outputs, group_width = tensor.packed_shape
    if weight.shape != (groups * group_width * height * width, outputs) or weight.dtype.kind != "f":
        raise ValueError("分类层权重的形状或类型与任务缓冲区不一致")
    with np.errstate(over="ignore"):
        packed = weight.T.reshape(outputs, groups, group_width, height, width)
        packed = packed.transpose(1, 3, 4, 0, 2).astype("<f2")
    if not np.isfinite(packed).all():
        raise ValueError("分类层权重超出 FP16 的有限范围")
    return packed.tobytes()


def _pack_matmul_pool_filter(weight, tensor):
    if weight.shape != (8192, 3) or tensor.packed_shape != (1, 2, 8, 16, 3, 32):
        raise ValueError("池化视图仅支持固定的 8192×3 分类权重")
    # Pool writes [H, W, C] bytes. The classifier reads the same bytes as
    # [C_outer, H_view, W_view, C_inner]. Map its logical NCHW order back
    # to the original Flatten order before packing the classifier filter.
    pool_indices = np.arange(8192).reshape(8, 32, 32).transpose(1, 2, 0)
    indices = pool_indices.reshape(8, 8, 16, 8).transpose(0, 3, 1, 2).reshape(-1)
    return _pack_matmul_filter(weight[indices], tensor)


def _pack_bias(bias, tensor):
    if bias.shape != tensor.logical_shape or bias.dtype.kind != "f":
        raise ValueError("偏置的形状或类型与任务缓冲区不一致")
    with np.errstate(over="ignore"):
        packed = bias.astype("<f4")
    if not np.isfinite(packed).all() or packed.nbytes > tensor.size:
        raise ValueError("偏置超出缓冲区大小或 FP32 的有限范围")
    return packed.tobytes().ljust(tensor.size, b"\0")


WEIGHT_PACKERS = {
    "conv_oihw": pack_oihw,
    "matmul_kn": _pack_matmul_filter,
    "matmul_pool_kn": _pack_matmul_pool_filter,
    "bias_f32": _pack_bias,
}


def _constant(module, buffer, tensor, weight_dir):
    from mlir import ir

    attrs = buffer.attributes
    if "values" in attrs:
        values = read_int_array(attrs["values"])
        return struct.pack(f"<{len(values)}q", *values)
    weight_file = ir.StringAttr(module.operation.attributes["module.weight_file"]).value
    weight_key = ir.StringAttr(attrs["weight_key"]).value
    weight = load_weight(weight_dir / weight_file, weight_key)
    packing = ir.StringAttr(attrs["packing"]).value
    if packing not in WEIGHT_PACKERS:
        raise ValueError(f"未注册常量打包规则 {packing}")
    return WEIGHT_PACKERS[packing](weight, tensor)


def _read_buffers(module, buffers, weight_dir, entry):
    from mlir import ir

    tensors = {}
    constants = {}
    constant_ids = set()
    inputs = []
    for buffer in buffers:
        attrs = buffer.attributes
        index = ir.IntegerAttr(attrs["id"]).value
        if index <= 0 or index in tensors:
            raise ValueError(f"任务计划中的缓冲区 ID 无效或重复 {index}")
        shape = ir.MemRefType(buffer.results[0].type).shape
        size, = shape
        tensor = DeviceTensor(
            read_int_array(attrs["logical_shape"]), read_int_array(attrs["packed_shape"]),
            ir.IntegerAttr(attrs["offset"]).value, size,
            STORAGE_CODES[str(ir.TypeAttr(attrs["storage_type"]).value)],
            LAYOUT_CODES[ir.StringAttr(attrs["layout"]).value],
        )
        tensors[index] = tensor
        if "blob" in attrs:
            name = ir.StringAttr(attrs["blob"]).value
            data = _constant(module, buffer, tensor, weight_dir)
            if name in constants or name in ("task", "regcmd") or len(data) != tensor.size:
                raise ValueError(f"常量缓冲区名称或长度无效 {name}")
            constants[name] = data
            constant_ids.add(index)
        elif buffer.operands:
            if list(buffer.operands) != list(entry.results):
                raise ValueError("输入缓冲区应绑定 @main 的 top.Input")
            inputs.append(index)
    return tensors, constants, frozenset(constant_ids), tuple(inputs)


def _read_nodes(profile, declarations, tasks):
    from mlir import ir

    nodes = []
    for index, declaration in enumerate(declarations):
        attrs = declaration.attributes
        kind = ir.StringAttr(attrs["kind"]).value
        arity = ir.IntegerAttr(attrs["input_count"]).value
        buffers = tuple(_buffer_id(value) for value in declaration.operands)
        parameters = {}
        if "axis" in attrs:
            parameters["axis"] = ir.IntegerAttr(attrs["axis"]).value
        if profile == "conv2d":
            parameters["conv2d"] = None
        if kind == "Conv" and profile in ("conv2d", "conv_max_pool2d", "workstation",
                                         "workstation_pool_view"):
            conv_tasks = sorted(
                (task for task in tasks if task.node == index and task.kind == "rk.task_conv2d"),
                key=lambda task: task.attrs["tile"][0],
            )
            if not conv_tasks:
                raise ValueError("卷积模型节点需要对应的卷积任务")
            if len(conv_tasks) > 1 and any("input_tile" not in task.attrs for task in conv_tasks):
                raise ValueError("同一卷积节点的多条任务需要分块计划")
            first, last = conv_tasks[0].attrs, conv_tasks[-1].attrs
            pads = first["pads"][:2] + last["pads"][2:]
            parameters["conv2d"] = Conv2DAttributes(first["strides"], pads)
            if first["do_relu"]:
                kind = "ConvRelu"
        if kind == "MaxPool":
            task, = (task for task in tasks if task.node == index and task.kind == "rk.task_max_pool2d")
            parameters["max_pool2d"] = MaxPool2DAttributes(
                task.attrs["kernel_shape"], task.attrs["strides"], task.attrs["pads"],
            )
        nodes.append(GraphNode(kind, buffers[:arity], buffers[arity:], parameters))
    return tuple(nodes)


def read_task_plan(module, block, operations, weight_dir):
    from mlir import ir

    function, = module.body.operations
    if "rk.model_profile" not in function.operation.attributes:
        raise ValueError("需要带 rk.model_profile 的任务 IR")
    profile = ir.StringAttr(function.operation.attributes["rk.model_profile"]).value
    ops = {}
    tasks = []
    for op in operations:
        name = op.operation.name
        if name.startswith("rk.task_"):
            attrs = _task_attributes(op.attributes)
            tasks.append(Task(name, attrs.pop("node"), tuple(_buffer_id(value) for value in op.operands), attrs))
        elif name in ("top.Input", "top.Weight", "rk.buffer", "rk.model_node", "rk.result", "func.return"):
            ops.setdefault(name, []).append(op)
        else:
            raise ValueError(f"任务 IR 中存在未下降的操作 {name}")

    entry, = ops["top.Input"]
    result, = ops["rk.result"]
    ret, = ops["func.return"]
    if not tasks or list(entry.operands) != list(block.arguments) or list(ret.operands) != list(result.results):
        raise ValueError("任务 IR 需要设备任务和完整的函数输入输出绑定")
    tensors, constants, constant_ids, inputs = _read_buffers(module, ops["rk.buffer"], weight_dir, entry)
    outputs = (_buffer_id(result.operands[0]),)
    nodes = _read_nodes(profile, ops["rk.model_node"], tasks)
    if (len(inputs) != 1 or len(nodes) < 3
            or (nodes[0].type, nodes[0].inputs, nodes[0].outputs) != ("InputOperator", (), inputs)
            or (nodes[-1].type, nodes[-1].inputs, nodes[-1].outputs) != ("OutputOperator", outputs, ())):
        raise ValueError("模型节点的输入输出与任务 IR 不一致")
    return TaskPlan(profile, ModelGraph(nodes, tensors, inputs, outputs), constants, constant_ids, tuple(tasks))
