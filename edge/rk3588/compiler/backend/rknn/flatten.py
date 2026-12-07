"""Describe flatten as the RKNN v6 Reshape node with one layout conversion task."""

from ..ops.repack import DESTINATION_ADDRESS, ENABLE_MASK, INT_MASK, SOURCE_ADDRESS
from ..program import DeviceTensor
from .model import GraphDescription, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, address_bindings, boundary_node, describe_model, reshape_node, single_task_registers,
)

SHAPE_TENSOR, INPUT_TENSOR, SECONDARY_TENSOR, OUTPUT_TENSOR = 1, 2, 3, 4
SHAPE_NAME = "flattened_2rs_i1"
NAMES = {
    SHAPE_TENSOR: SHAPE_NAME, INPUT_TENSOR: "features",
    SECONDARY_TENSOR: "features_exSecondary", OUTPUT_TENSOR: "flattened",
}


def describe_flatten(program):
    graph = program.graph
    inputs, outputs = (INPUT_TENSOR,), (OUTPUT_TENSOR,)
    if (graph.inputs != inputs or graph.outputs != outputs or graph.tensors.keys() != NAMES.keys()
            or [(n.type, n.inputs, n.outputs) for n in graph.nodes] != [
                ("InputOperator", (), inputs),
                ("Reshape", (INPUT_TENSOR, SHAPE_TENSOR, SECONDARY_TENSOR), outputs),
                ("OutputOperator", outputs, ()),
            ] or program.buffers.keys() != {SHAPE_NAME, "regcmd", "task"}):
        raise ValueError("需要输入、单层 Flatten 和输出构成的模型")

    entry, reshape, exit_node = graph.nodes
    shape = graph.tensors[SHAPE_TENSOR]
    image = graph.tensors[INPUT_TENSOR]
    secondary = graph.tensors[SECONDARY_TENSOR]
    output = graph.tensors[OUTPUT_TENSOR]
    dimensions = program.buffers[SHAPE_NAME]
    if len(dimensions) != shape.size or reshape.attributes.get("axis") != 1:
        raise ValueError("展平的形状常量或轴参数不匹配")
    registers = single_task_registers(program, (0, 0, *output.logical_shape))
    task, = program.tasks
    if (task["enable_mask"], task["int_mask"]) != (ENABLE_MASK, INT_MASK):
        raise ValueError("Flatten 任务需要启用 DPU 和 DPU_RDMA")
    register_tensors = {SOURCE_ADDRESS: INPUT_TENSOR, DESTINATION_ADDRESS: OUTPUT_TENSOR}
    command_tensor = DeviceTensor((), (), 0, 0, 13, 0)
    description = GraphDescription(
        tensors=(
            TensorRecord("", 0),
            TensorRecord(SHAPE_NAME, 5, shape, buffer_index=1),
            TensorRecord(NAMES[INPUT_TENSOR], 1, image),
            TensorRecord(NAMES[SECONDARY_TENSOR], 3, secondary, stride_fields=((19, 4),)),
            TensorRecord(NAMES[OUTPUT_TENSOR], 2, output),
            TensorRecord("regcmd", 9, command_tensor, buffer_index=2),
            TensorRecord("task", 10, command_tensor, buffer_index=3),
        ),
        nodes=(
            boundary_node(entry, "features"),
            reshape_node(reshape, "flattened_2rs", output.logical_shape[1]),
            boundary_node(exit_node, "flattened"),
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
        buffers=(dimensions, program.buffers["regcmd"], program.buffers["task"]),
        constant_bytes=64,  # The 16-byte shape constant occupies one aligned allocation.
        workspace_bytes=max(tensor.offset + tensor.size for tensor in (image, secondary, output)),
    )
