"""Emit RK3588 commands from a scheduled task plan."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .device_ir import device_function, run_rk_opt as run_rk_opt
from .ops.conv2d import (
    CnaEncoding, Conv2DPlan, Conv2DTaskPlan, encode_height_tile, encode_task,
    emit_program as emit_program, read_device_ir as read_device_ir,
)
from .ops.max_pool2d import MaxPool2DAttributes, encode_pool_task
from .ops.repack import RepackMode, encode_repack_task
from .program import BufferReference, TaskProgram, assemble_program
from .rknn.conv2d import describe_conv2d
from .rknn.conv_max_pool2d import describe_conv_max_pool2d
from .rknn.flatten import describe_flatten
from .rknn.matmul import describe_matmul
from .rknn.max_pool2d import describe_max_pool2d
from .rknn.workstation import describe_workstation
from .rknn.workstation_pool_view import describe_workstation_pool_view
from .task_ir import read_task_plan


@dataclass(frozen=True)
class TaskEncoding:
    output_operand: int
    emit: Callable[..., TaskProgram]


def _emit_conv(task, tensors):
    input_id, weight_id, output_id, *bias_ids = task.buffers
    image, weight, output = (tensors[index] for index in (input_id, weight_id, output_id))
    attrs = task.attrs
    conv = Conv2DTaskPlan(
        input_hw=attrs["input_hw"], output_tile=attrs["tile"], pads=attrs["pads"],
        input=BufferReference(input_id), weight=BufferReference(weight_id), output=BufferReference(output_id),
    )
    plan = Conv2DPlan(image, weight, output, np.dtype("<f2"), attrs["strides"], attrs["do_relu"], (conv,))
    if "input_tile" in attrs:
        return encode_height_tile(plan, conv, attrs["input_tile"], task.node)
    if attrs["input_mode"] == "single_channel":
        control = 0x60008120
        channel_config = weight.packed_shape[-1]
    else:
        if attrs["input_mode"] == "pool_view":
            channels = weight.logical_shape[1]
        else:
            channels = image.logical_shape[1]
        control = 0x120
        channel_config = ((channels - 1) << 16) | channels
    cna = CnaEncoding(
        control=control, grains=attrs["feature_grains"] << 4, channel_config=channel_config,
        data_entries=attrs["data_entries"], line_stride=attrs["line_stride"],
        surface_stride=attrs["surface_stride"],
    )
    bias = BufferReference(bias_ids[0]) if bias_ids else None
    return encode_task(plan, conv, weight.size, task.node, cna=cna, bias=bias)


def _emit_pool(task, tensors):
    source, destination = task.buffers
    attrs = task.attrs
    parameters = MaxPool2DAttributes(attrs["kernel_shape"], attrs["strides"], attrs["pads"])
    return encode_pool_task(tensors[source], tensors[destination], attrs["tile"], parameters,
                            BufferReference(source), BufferReference(destination), task.node)


def _emit_repack(task, _tensors):
    source, destination = task.buffers
    attrs = task.attrs
    notch_low, notch_high = attrs["cube_notches"]
    return encode_repack_task(
        op_idx=task.node, source=BufferReference(source), destination=BufferReference(destination),
        dma_hwc=attrs["dma_hwc"], tile=attrs["tile"],
        mode=RepackMode(
            surface_pixels=attrs["surface_pixels"], destination_stride=attrs["destination_stride"],
            write_hw=attrs["write_hw"], destination_surface=attrs["destination_surface"],
            channel_groups=attrs["channel_groups"], cube_notch=(notch_high << 16) | notch_low,
            source_line_notch=attrs["source_line_notch"] << 19,
            source_surface_notch=attrs["source_surface_notch"] & 0xFFFFFFFF,
        ),
        chain_to_next=attrs["chain_to_next"],
    )


TASK_ENCODERS = {
    "rk.task_conv2d": TaskEncoding(2, _emit_conv),
    "rk.task_max_pool2d": TaskEncoding(1, _emit_pool),
    "rk.task_repack": TaskEncoding(1, _emit_repack),
}

RKNN_DESCRIPTORS = {
    "conv2d": describe_conv2d,
    "conv_max_pool2d": describe_conv_max_pool2d,
    "max_pool2d": describe_max_pool2d,
    "flatten": describe_flatten,
    "matmul": describe_matmul,
    "workstation": describe_workstation,
    "workstation_pool_view": describe_workstation_pool_view,
}


def emit_task_plan(plan, encoders=TASK_ENCODERS):
    graph = plan.graph
    initialized = set(graph.inputs) | plan.constant_ids
    programs = []
    previous_node = 0
    for task_index, task in enumerate(plan.tasks):
        if task.kind not in encoders:
            raise ValueError(f"未注册任务发射规则 {task.kind}")
        encoding = encoders[task.kind]
        if not previous_node <= task.node < len(graph.nodes) - 1 or task.node == 0:
            raise ValueError(f"任务 {task.kind} 的模型节点或执行顺序无效")
        node = graph.nodes[task.node]
        index = encoding.output_operand
        output = task.buffers[index]
        reads = set(task.buffers[:index] + task.buffers[index + 1:])
        if output not in node.outputs or not reads.issubset(node.inputs):
            raise ValueError(f"任务 {task.kind} 的缓冲区与模型节点 {task.node} 不匹配")
        if not reads.issubset(initialized):
            raise ValueError(f"任务 {task.kind} 读取了尚未就绪的缓冲区")
        program = encoding.emit(task, graph.tensors)
        next_tile = (task.kind == "rk.task_conv2d" and "input_tile" in task.attrs
                     and task_index + 1 < len(plan.tasks) and plan.tasks[task_index + 1].node == task.node)
        if task.attrs.get("chain_to_next", False) or next_tile:
            program = replace(program, chain_to_next=True)
        programs.append(program)
        initialized.add(output)
        previous_node = task.node
    return assemble_program(graph, plan.constants, programs)


def compile_task_ir(text, weight_dir):
    """Compile task MLIR that has passed rk-opt verification."""
    with device_function(text) as (module, block, operations):
        plan = read_task_plan(module, block, operations, weight_dir)
    if plan.profile not in RKNN_DESCRIPTORS:
        raise ValueError(f"未注册 RKNN 模型描述规则 {plan.profile}")
    return emit_task_plan(plan), RKNN_DESCRIPTORS[plan.profile]
