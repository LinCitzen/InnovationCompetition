"""Encode RK3588 convolution tasks from a verified device operation."""

from dataclasses import dataclass, replace
from math import prod

import numpy as np

from ..device_ir import device_function, load_weight
from ..program import (
    FEATURE_LAYOUT,
    FP16,
    BufferReference,
    DeviceTensor,
    GraphNode,
    ModelGraph,
    RegisterWrite,
    TaskProgram,
    assemble_program,
    single_core_tail,
)

WEIGHT_TENSOR = 1
INPUT_TENSOR = 2
OUTPUT_TENSOR = 3
WEIGHT_LAYOUT = 65


@dataclass(frozen=True)
class Conv2DTaskPlan:
    input_hw: tuple[int, ...]
    output_tile: tuple[int, ...]
    pads: tuple[int, ...]
    input: BufferReference
    weight: BufferReference
    output: BufferReference


@dataclass(frozen=True)
class Conv2DPlan:
    input: DeviceTensor
    weight: DeviceTensor
    output: DeviceTensor
    dtype: np.dtype
    strides: tuple[int, ...]
    relu: bool
    tasks: tuple[Conv2DTaskPlan, ...]


@dataclass(frozen=True)
class Conv2DAttributes:
    strides: tuple[int, ...]
    pads: tuple[int, ...]


@dataclass(frozen=True)
class CnaEncoding:
    control: int
    grains: int
    channel_config: int
    data_entries: int
    line_stride: int
    surface_stride: int


def read_plan(module, block, operations, weight_dir):
    from mlir import ir
    from utils.mlir_parser import Operation

    names = [op.operation.name for op in operations]
    if names != ["top.Input", "top.Weight", "rk.device_conv2d", "func.return"]:
        raise ValueError("需要只有一条 rk.device_conv2d 的最终设备 IR")
    image, weight, conv, ret = operations
    if (len(block.arguments) != 1 or list(image.operands) != list(block.arguments)
            or len(image.results) != 1 or image.results[0].type != block.arguments[0].type):
        raise ValueError("卷积输入必须来自函数的唯一输入")
    if weight.operands or len(weight.results) != 1:
        raise ValueError("需要单个常量 top.Weight")
    if (list(conv.operands) != [image.results[0], weight.results[0]]
            or list(ret.operands) != list(conv.results)):
        raise ValueError("卷积必须直接消费输入与常量，结果必须直接返回")

    attrs = conv.attributes
    storage_type = str(ir.TypeAttr(attrs["storage_type"]).value)
    dtype = np.dtype({"f16": "<f2"}[storage_type])
    buffers = []
    for name, value in zip(("input", "weight", "output"), (*conv.operands, *conv.results), strict=True):
        packed_shape = tuple(Operation.int_array(attrs[f"{name}_packed_shape"]))
        buffers.append(DeviceTensor(
            tuple(ir.RankedTensorType(value.type).shape),
            packed_shape,
            ir.IntegerAttr(attrs[f"{name}_offset"]).value,
            prod(packed_shape) * dtype.itemsize,
            FP16,
            WEIGHT_LAYOUT if name == "weight" else FEATURE_LAYOUT,
        ))
    task = Conv2DTaskPlan(
        input_hw=buffers[0].packed_shape[2:4],
        output_tile=tuple(Operation.int_array(attrs["output_tile"])),
        pads=tuple(Operation.int_array(attrs["pads"])),
        input=BufferReference(INPUT_TENSOR),
        weight=BufferReference(WEIGHT_TENSOR),
        output=BufferReference(OUTPUT_TENSOR),
    )
    plan = Conv2DPlan(
        *buffers,
        dtype=dtype,
        strides=tuple(Operation.int_array(attrs["strides"])),
        relu=ir.BoolAttr(attrs["do_relu"]).value,
        tasks=(task,),
    )
    weight_key = Operation.name(weight)
    weight_file = ir.StringAttr(module.operation.attributes["module.weight_file"]).value
    return plan, load_weight(weight_dir / weight_file, weight_key)


def read_device_ir(text, weight_dir):
    """Read a device convolution for callers of the earlier Python API."""
    with device_function(text) as (module, block, operations):
        return read_plan(module, block, operations, weight_dir)


def pack_weights(plan, weight):
    return pack_oihw(weight, plan.weight, plan.dtype)


def pack_oihw(weight, tensor, dtype=np.dtype("<f2")):
    if weight.shape != tensor.logical_shape or weight.dtype.kind != "f" or not np.isfinite(weight).all():
        raise ValueError("权重需要匹配设备 IR 的逻辑形状，并使用有限浮点值")
    with np.errstate(over="ignore"):
        converted = weight.astype(dtype)
    if not np.isfinite(converted).all():
        raise ValueError("权重超出设备精度可表示的有限范围")
    packed = np.zeros(tensor.packed_shape, dtype=dtype)
    packed[0, 0, :, :, :, 0] = converted[:, 0].transpose(1, 2, 0)
    return packed.tobytes()


def encode_task(plan, task, weight_size, op_idx, *, cna=None, bias=None):
    # CNA, CORE and DPU register offsets use the Mesa Rocket register map.
    channels, _, kernel_h, kernel_w = plan.weight.logical_shape
    in_h, in_w = task.input_hw
    stride_h, stride_w = plan.strides
    _, _, out_h, out_w = task.output_tile
    out_area = out_h * out_w
    output_geometry = ((out_h - 1) << 16) | (out_w - 1)
    input_geometry = (in_w << 16) | in_h
    if cna is None:
        cna = CnaEncoding(0x60008120, 0x400, plan.weight.packed_shape[-1],
                          in_h * in_w, in_w, in_w * (in_h - 1))
    padded_input_channels = cna.channel_config & 0xFFFF
    padded_output_channels = plan.output.size // (prod(plan.output.logical_shape[2:]) * 2)
    output_channel_limit = padded_output_channels - 1
    output_surface_stride = prod(plan.output.packed_shape[2:]) * plan.dtype.itemsize
    cache_banks = 0xB1
    padding = (task.pads[1] << 4) | task.pads[0]
    activation = 0x12 if plan.relu else 0x53  # DPU_BN_CFG, including ReLU bypass.
    enable_mask = 0x0D if bias is None else 0x1D
    rdma_pointer = () if bias is None else ((0x5004, 0xE),)
    bs_config = 0x53 if bias is None else 0x20150

    registers = [
        (0x1040, cache_banks), (0x1104, 0), (0x1100, 0),
        (0x100C, cna.control), (0x4004, 0xE), *rdma_pointer, (0x100C, cna.control),
        (0x1010, cna.grains), (0x1014, (stride_h << 3) | stride_w),
        (0x1020, input_geometry), (0x1024, cna.channel_config), (0x1028, out_w), (0x102C, out_area),
        (0x1030, weight_size), (0x1034, weight_size // channels),
        (0x1038, (kernel_w << 24) | (kernel_h << 16) | channels),
        (0x1040, cache_banks), (0x1044, cna.data_entries), (0x104C, 0xB),
        (0x1050, 0x10000), (0x1054, 0x10000), (0x1058, 0x10000), (0x105C, 0x10000),
        (0x1060, 0), (0x1064, 0), (0x1068, padding),
        (0x1070, task.input), (0x1074, 0), (0x1078, 0xF000F), (0x107C, cna.line_stride),
        (0x1080, cna.surface_stride), (0x1084, input_geometry), (0x1088, padded_input_channels),
        (0x1100, 0), (0x1104, 0), (0x1110, task.weight),
        *((reg, 0) for reg in range(0x1140, 0x1180, 4)),
        (0x1180, 0), (0x1184, 0),
        (0x3010, 0x200), (0x3014, output_geometry), (0x3018, output_channel_limit), (0x301C, 0), (0x3030, 0),
        (0x400C, 0x1E4), (0x4010, 0x48000002), (0x4014, 0), (0x4020, task.output),
        (0x4024, output_surface_stride), (0x4030, out_w - 1), (0x4034, out_h - 1), (0x4038, 0),
        (0x403C, ((channels - 1) << 16) | output_channel_limit),
        (0x4040, bs_config), (0x4044, 0), (0x4048, 0), (0x404C, 0),
        (0x4050, 0x126), (0x4054, 0), (0x4058, output_channel_limit), (0x405C, output_geometry),
        (0x4060, activation), (0x4064, 0), (0x4068, 0), (0x406C, 0),
        (0x4070, 0x383), (0x4074, 0), (0x4078, 1), (0x407C, 0),
        (0x4080, 0), (0x4084, 0x10001), (0x4088, 0),
        *((reg, 0) for reg in range(0x4090, 0x40B0, 4)),
        (0x40C0, plan.output.size), (0x40C4, 0),
        *((reg, 0) for reg in range(0x4100, 0x4130, 4)),
    ]
    if bias is not None:
        registers.extend((
            (0x500C, out_w - 1), (0x5010, out_h - 1), (0x5014, output_channel_limit),
            (0x5018, 0), (0x501C, 2), (0x5020, bias), (0x5028, 0), (0x502C, 0),
            (0x5034, 1), (0x5038, 0), (0x5040, 0), (0x5044, 0x17850),
            (0x5048, 0), (0x504C, 0), (0x5064, 0), (0x5068, 0x01010101), (0x506C, 0),
        ))
    targets = {1: 0x201, 3: 0x801, 4: 0x1001, 5: 0x2001}
    writes = [RegisterWrite(reg, value, targets[reg >> 12]) for reg, value in registers]
    # The PC tail follows the writes counted by regcfg_amount.
    writes.extend(single_core_tail(enable_mask))
    return TaskProgram(op_idx, task.output_tile, enable_mask, 0x300, len(registers), tuple(writes))


def encode_height_tile(plan, task, input_tile, op_idx):
    row = task.output_tile[0]
    in_row = input_tile[0]
    if (plan.strides != (1, 1) or plan.output.logical_shape != (1, 8, 64, 64)
            or task.output_tile not in ((0, 0, 32, 64), (32, 0, 32, 64))
            or input_tile != (max(row - 1, 0), 0, 33, 64)):
        raise ValueError("卷积分块发射支持步长 1 的 64×64 输出沿高度等分两块")

    in_height, in_width = task.input_hw
    item_size = plan.dtype.itemsize
    task = replace(
        task,
        input=replace(task.input, offset=in_row * prod(plan.input.packed_shape[-2:]) * item_size),
        output=replace(task.output, offset=row * prod(plan.output.packed_shape[-2:]) * item_size),
    )
    # The standalone 33-row Toolkit2 probes reproduce the low bits of
    # CONV_CON2 in the corresponding slices of its 64-row convolution.
    grain_count = in_height + plan.weight.logical_shape[2] + task.pads[0]
    cna = CnaEncoding(
        control=0x60008120, grains=grain_count << 4, channel_config=plan.weight.packed_shape[-1],
        data_entries=in_height * in_width, line_stride=in_width,
        surface_stride=in_width * (plan.input.packed_shape[2] - 1),
    )
    return encode_task(plan, task, plan.weight.size, op_idx, cna=cna)


def emit_program(plan, weight):
    """Assemble a convolution supplied through the earlier Python API."""
    packed = pack_weights(plan, weight)
    activation = "ConvRelu" if plan.relu else "Conv"
    nodes = [GraphNode("InputOperator", (), (INPUT_TENSOR,), {"conv2d": None})]
    conv_index = len(nodes)
    conv = Conv2DAttributes(strides=plan.strides, pads=plan.tasks[0].pads)
    nodes.append(GraphNode(activation, (INPUT_TENSOR, WEIGHT_TENSOR), (OUTPUT_TENSOR,), {"conv2d": conv}))
    nodes.append(GraphNode("OutputOperator", (OUTPUT_TENSOR,), (), {"conv2d": None}))
    graph = ModelGraph(
        nodes=tuple(nodes),
        tensors={WEIGHT_TENSOR: plan.weight, INPUT_TENSOR: plan.input, OUTPUT_TENSOR: plan.output},
        inputs=(INPUT_TENSOR,),
        outputs=(OUTPUT_TENSOR,),
    )
    task_programs = [encode_task(plan, task, len(packed), conv_index) for task in plan.tasks]
    return assemble_program(graph, {"conv.weight": packed}, task_programs)
