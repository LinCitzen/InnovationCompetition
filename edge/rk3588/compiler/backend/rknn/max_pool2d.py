"""Describe the RKNN v6 graph for a standalone RK3588 MaxPool."""

from math import prod

from ..ops.max_pool2d import (
    DESTINATION_ADDRESS,
    PPU_ENABLE_MASK,
    PPU_INT_MASK,
    SOURCE_ADDRESS,
    MaxPool2DAttributes,
)
from ..program import DeviceTensor
from .model import AttributeTable, GraphDescription, NodeRecord, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, address_bindings, boundary_node, bson_int_attributes, describe_model, single_task_registers,
)

INPUT_TENSOR, OUTPUT_TENSOR = 1, 2
NAMES = {INPUT_TENSOR: "image", OUTPUT_TENSOR: "pooled"}


def describe_max_pool2d(program):
    graph = program.graph
    inputs, outputs = (INPUT_TENSOR,), (OUTPUT_TENSOR,)
    if (graph.inputs != inputs or graph.outputs != outputs or graph.tensors.keys() != NAMES.keys()
            or [(node.type, node.inputs, node.outputs) for node in graph.nodes] != [
                ("InputOperator", (), inputs), ("MaxPool", inputs, outputs),
                ("OutputOperator", outputs, ()),
            ] or program.buffers.keys() != {"regcmd", "task"}):
        raise ValueError("需要只含输入、单层 MaxPool 和输出的无权重模型")
    entry, pool, exit_node = graph.nodes
    image, output = graph.tensors[INPUT_TENSOR], graph.tensors[OUTPUT_TENSOR]
    registers = single_task_registers(program, (0, 0, *output.logical_shape[2:]))
    task, = program.tasks
    if (task["enable_mask"], task["int_mask"]) != (PPU_ENABLE_MASK, PPU_INT_MASK):
        raise ValueError("MaxPool 任务需要启用 PPU 和 PPU_RDMA")
    register_tensors = {SOURCE_ADDRESS: INPUT_TENSOR, DESTINATION_ADDRESS: OUTPUT_TENSOR}

    command_tensor = DeviceTensor((), (), 0, 0, 13, 0)
    description = GraphDescription(
        tensors=(
            TensorRecord("", 0),
            TensorRecord(NAMES[INPUT_TENSOR], 1, image),
            TensorRecord(NAMES[OUTPUT_TENSOR], 2, output, stride_fields=((19, 4),)),
            TensorRecord("regcmd", 9, command_tensor, buffer_index=1),
            TensorRecord("task", 10, command_tensor, buffer_index=2),
        ),
        nodes=(
            boundary_node(entry, NAMES[INPUT_TENSOR]),
            pool_node(pool, image, "MaxPool:pooled"),
            boundary_node(exit_node, NAMES[OUTPUT_TENSOR]),
        ),
        inputs=inputs,
        outputs=outputs,
        quantization=QUANTIZATION_DEFAULTS,
        bindings=address_bindings(program, NAMES, (register_tensors, registers)),
        input_registers=(),
        kernel_registers=(),
        task_info=(0, 0, 0, 1, 1),
        output_producers=((NAMES[OUTPUT_TENSOR], task["op_idx"]),),
    )
    return describe_model(
        description,
        buffers=(program.buffers["regcmd"], program.buffers["task"]),
        constant_bytes=0,
        workspace_bytes=output.offset + output.size,
    )


def pool_node(pool, image, name):
    attributes = pool.attributes.get("max_pool2d")
    if not isinstance(attributes, MaxPool2DAttributes):
        raise ValueError("MaxPool 节点缺少池化属性")
    # The first word in slot 12 is 38 * H * W for this eight-channel pool.
    task_stat = 38 * prod(image.logical_shape[2:])
    dilations = (1, 1)
    pool_attrs = AttributeTable(7, (
        (0, "NOTSET"), (2, dilations), (3, attributes.kernel_shape),
        (4, attributes.pads), (6, attributes.strides),
    ))
    blob = bson_int_attributes(dict(
        ceil_mode=0, dilations=dilations, kernel_shape=attributes.kernel_shape,
        pads=attributes.pads, strides=attributes.strides,
    ))
    return NodeRecord(
        pool, name, attributes=pool_attrs,
        data_fields=((9, blob), (10, (1, 0, 0, 0, 0, 0)), (11, (0,) * 6), (12, (task_stat, *(0,) * 8))),
        byte_fields=((3, 2), (7, 3)),
    )
