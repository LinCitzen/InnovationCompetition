"""Emit and assemble tasks from verified rk.device_conv2d IR."""

import argparse
from dataclasses import dataclass
from io import BytesIO
import json
from math import prod
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from .rk3588_program import (
    BufferReference,
    Conv2DAttributes,
    DeviceTensor,
    GraphNode,
    ModelGraph,
    RegisterWrite,
    TaskProgram,
    assemble_program,
)

WEIGHT_TENSOR = 1
INPUT_TENSOR = 2
OUTPUT_TENSOR = 3
FP16 = 10
FEATURE_LAYOUT = 64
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


def run_rk_opt(path, rk_opt, *passes):
    command = [str(rk_opt.resolve()), "--allow-unregistered-dialect",
               "--mlir-print-debuginfo", *passes, str(path)]
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout


def read_device_ir(text, weight_dir):
    import tpu_mlir  # 初始化发行包中的 MLIR Python 绑定
    from mlir import ir
    from utils.mlir_parser import Operation

    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(text)
        function, = module.body.operations
        if function.operation.name != "func.func" or ir.StringAttr(function.sym_name).value != "main":
            raise ValueError("需要单一的 @main 函数")
        block, = function.regions[0].blocks
        operations = []
        for op in block.operations:
            if (op.operation.name == "top.None" and not op.operands and len(op.results) == 1
                    and ir.NoneType.isinstance(op.results[0].type) and not list(op.results[0].uses)):
                continue
            operations.append(op)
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


def load_weight(path, key):
    try:
        with np.load(path, allow_pickle=False) as weights:
            return weights[key]
    except BadZipFile:
        # TPU-MLIR 1.30.2 can emit a ZIP64 footer Python's zipfile rejects.
        # libarchive can stream the named NPY entry using the local headers.
        entry = subprocess.run(["bsdtar", "-xOf", str(path), "--", f"{key}.npy"],
                               check=True, stdout=subprocess.PIPE)
        return np.load(BytesIO(entry.stdout), allow_pickle=False)


def pack_weights(plan, weight):
    if weight.shape != plan.weight.logical_shape or weight.dtype.kind != "f" or not np.isfinite(weight).all():
        raise ValueError("权重需要匹配设备 IR 的逻辑形状，并使用有限浮点值")
    with np.errstate(over="ignore"):
        converted = weight.astype(plan.dtype)
    if not np.isfinite(converted).all():
        raise ValueError("权重超出设备精度可表示的有限范围")
    packed = np.zeros(plan.weight.packed_shape, dtype=plan.dtype)
    packed[0, 0, :, :, :, 0] = converted[:, 0].transpose(1, 2, 0)
    return packed.tobytes()


def encode_task(plan, task, weight_size, op_idx):
    # CNA, CORE and DPU register offsets use the Mesa Rocket register map.
    # Constants describe the observed unquantized, untiled, single-channel path.
    channels, _, kernel_h, kernel_w = plan.weight.logical_shape
    in_h, in_w = task.input_hw
    stride_h, stride_w = plan.strides
    _, _, out_h, out_w = task.output_tile
    out_area = out_h * out_w
    output_geometry = ((out_h - 1) << 16) | (out_w - 1)
    input_geometry = (in_w << 16) | in_h
    padded_input_channels = plan.weight.packed_shape[-1]
    padded_output_channels = plan.output.packed_shape[1] * plan.output.packed_shape[-1]
    output_channel_limit = padded_output_channels - 1
    cache_banks = 0xB1
    conv_mode = 0x60008120
    padding = (task.pads[1] << 4) | task.pads[0]
    activation = 0x12 if plan.relu else 0x53  # DPU_BN_CFG, including ReLU bypass.
    enable_mask = 0x0D

    registers = [
        (0x1040, cache_banks), (0x1104, 0), (0x1100, 0),
        (0x100C, conv_mode), (0x4004, 0xE), (0x100C, conv_mode),
        (0x1010, 0x400), (0x1014, (stride_h << 3) | stride_w),
        (0x1020, input_geometry), (0x1024, padded_input_channels), (0x1028, out_w), (0x102C, out_area),
        (0x1030, weight_size), (0x1034, weight_size // channels),
        (0x1038, (kernel_w << 24) | (kernel_h << 16) | channels),
        (0x1040, cache_banks), (0x1044, in_h * in_w), (0x104C, 0xB),
        (0x1050, 0x10000), (0x1054, 0x10000), (0x1058, 0x10000), (0x105C, 0x10000),
        (0x1060, 0), (0x1064, 0), (0x1068, padding),
        (0x1070, task.input), (0x1074, 0), (0x1078, 0xF000F), (0x107C, in_w),
        (0x1080, in_w * (in_h - 1)), (0x1084, input_geometry), (0x1088, padded_input_channels),
        (0x1100, 0), (0x1104, 0), (0x1110, task.weight),
        *((reg, 0) for reg in range(0x1140, 0x1180, 4)),
        (0x1180, 0), (0x1184, 0),
        (0x3010, 0x200), (0x3014, output_geometry), (0x3018, output_channel_limit), (0x301C, 0), (0x3030, 0),
        (0x400C, 0x1E4), (0x4010, 0x48000002), (0x4014, 0), (0x4020, task.output),
        (0x4024, out_area << 4), (0x4030, out_w - 1), (0x4034, out_h - 1), (0x4038, 0),
        (0x403C, ((channels - 1) << 16) | output_channel_limit),
        (0x4040, 0x53), (0x4044, 0), (0x4048, 0), (0x404C, 0),
        (0x4050, 0x126), (0x4054, 0), (0x4058, output_channel_limit), (0x405C, output_geometry),
        (0x4060, activation), (0x4064, 0), (0x4068, 0), (0x406C, 0),
        (0x4070, 0x383), (0x4074, 0), (0x4078, 1), (0x407C, 0),
        (0x4080, 0), (0x4084, 0x10001), (0x4088, 0),
        *((reg, 0) for reg in range(0x4090, 0x40B0, 4)),
        (0x40C0, plan.output.size), (0x40C4, 0),
        *((reg, 0) for reg in range(0x4100, 0x4130, 4)),
    ]
    targets = {1: 0x201, 3: 0x801, 4: 0x1001}
    writes = [RegisterWrite(reg, value, targets[reg >> 12]) for reg, value in registers]
    # The PC tail follows the writes counted by regcfg_amount.
    writes += [RegisterWrite(0, 0, 0), RegisterWrite(0x14, 0, 0x101),
               RegisterWrite(0, 0, 0x41), RegisterWrite(0x08, enable_mask, 0x81)]
    return TaskProgram(op_idx, task.output_tile, enable_mask, 0x300, len(registers), tuple(writes))


def emit_program(plan, weight):
    packed = pack_weights(plan, weight)
    activation = "ConvRelu" if plan.relu else "Conv"
    nodes = [GraphNode("InputOperator", (), (INPUT_TENSOR,))]
    conv_index = len(nodes)
    conv = Conv2DAttributes(strides=plan.strides, pads=plan.tasks[0].pads)
    nodes.append(GraphNode(activation, (INPUT_TENSOR, WEIGHT_TENSOR), (OUTPUT_TENSOR,), conv))
    nodes.append(GraphNode("OutputOperator", (OUTPUT_TENSOR,), ()))
    graph = ModelGraph(
        nodes=tuple(nodes),
        tensors={WEIGHT_TENSOR: plan.weight, INPUT_TENSOR: plan.input, OUTPUT_TENSOR: plan.output},
        inputs=(INPUT_TENSOR,),
        outputs=(OUTPUT_TENSOR,),
    )
    task_programs = [encode_task(plan, task, len(packed), conv_index) for task in plan.tasks]
    return assemble_program(graph, {"conv.weight": packed}, task_programs)


def main():
    parser = argparse.ArgumentParser(description="从最终 RK3588 设备 IR 生成权重、任务和寄存器命令")
    parser.add_argument("ir", type=Path)
    parser.add_argument("--rk-opt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError("请指定新的设备数据输出目录")
        device_ir = run_rk_opt(args.ir, args.rk_opt)
        plan, weight = read_device_ir(device_ir, args.ir.parent)
        program = emit_program(plan, weight)
        with TemporaryDirectory(dir=args.output_dir.parent) as temporary_directory:
            staged = Path(temporary_directory) / args.output_dir.name
            staged.mkdir()
            for name, data in program.buffers.items():
                (staged / f"{name}.bin").write_bytes(data)
            (staged / "program.json").write_text(
                json.dumps(program.manifest(), ensure_ascii=False, indent=2) + "\n"
            )
            staged.rename(args.output_dir)
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"已生成权重、任务、寄存器命令及 program.json {args.output_dir}")


if __name__ == "__main__":
    main()
