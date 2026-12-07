"""Describe the workstation graph with a shared pool/classifier buffer."""

from ..ops.max_pool2d import (
    DESTINATION_ADDRESS as POOL_DESTINATION,
    PPU_ENABLE_MASK,
    PPU_INT_MASK,
    SOURCE_ADDRESS as POOL_SOURCE,
)
from ..program import REGISTER, DeviceTensor
from .conv2d import TEMP_BLOB, TEMP_BLOB_NAMES, TEMP_TENSOR, WEIGHT_NAME, conv_node, conv_register_tables
from .matmul import classifier_conv_node
from .max_pool2d import pool_node
from .model import GraphDescription, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, address_bindings, boundary_node, command_registers, describe_model, reshape_node,
)
from .writer import FILE_BLOB_ALIGNMENT

FILTER, WEIGHT, BIAS, SCORE_SHAPE = range(1, 5)
IMAGE, CONV_OUT, POOLED, SCORE_VIEW, SCORE_AUX, SCORES = range(5, 11)
CONSTANTS = (FILTER, WEIGHT, BIAS, SCORE_SHAPE)
NAMES = {
    FILTER: WEIGHT_NAME,
    WEIGHT: "weight",
    BIAS: "bias",
    SCORE_SHAPE: "output_shape",
    IMAGE: "image",
    CONV_OUT: "/relu/Relu_output_0",
    POOLED: "/pool/MaxPool_output_0",
    SCORE_VIEW: "scores_view",
    SCORE_AUX: "scores_view_exSecondary",
    SCORES: "scores",
}


def _tensor_records(tensors, names):
    kinds = {FILTER: 4, WEIGHT: 4, BIAS: 4, SCORE_SHAPE: 5, IMAGE: 1, SCORES: 2}
    strides = {IMAGE: ((20, 8),), CONV_OUT: ((19, 4),), POOLED: ((19, 4),)}
    records = [TensorRecord("", 0)]
    records.extend(
        TensorRecord(names[index], kinds.get(index, 3), tensor,
                     buffer_index=index if index in CONSTANTS else 0,
                     stride_fields=strides.get(index, ()))
        for index, tensor in sorted(tensors.items())
    )
    records.extend(
        TensorRecord(name, 4, TEMP_TENSOR, buffer_index=index)
        for index, name in enumerate(TEMP_BLOB_NAMES, start=len(CONSTANTS) + 1)
    )
    command_tensor = DeviceTensor((), (), 0, 0, 13, 0)
    records.extend((
        TensorRecord("regcmd", 9, command_tensor, buffer_index=len(CONSTANTS) + 3),
        TensorRecord("task", 10, command_tensor, buffer_index=len(CONSTANTS) + 4),
    ))
    return tuple(records)


def describe_workstation_pool_view(program):
    graph = program.graph
    tensors = graph.tensors
    if (graph.inputs != (IMAGE,) or graph.outputs != (SCORES,)
            or tensors.keys() != NAMES.keys() or len(graph.nodes) != 6
            or program.buffers.keys() != {*(NAMES[i] for i in CONSTANTS), "task", "regcmd"}):
        raise ValueError("池化视图需要固定的工位模型张量")

    entry, conv, pool, classifier, reshape, exit_node = graph.nodes
    if (conv.type not in ("Conv", "ConvRelu")
            or [(node.type, node.inputs, node.outputs) for node in graph.nodes] != [
                ("InputOperator", (), graph.inputs),
                (conv.type, (IMAGE, FILTER), (CONV_OUT,)),
                ("MaxPool", (CONV_OUT,), (POOLED,)),
                ("Conv", (POOLED, WEIGHT, BIAS), (SCORE_VIEW,)),
                ("Reshape", (SCORE_VIEW, SCORE_SHAPE, SCORE_AUX), (SCORES,)),
                ("OutputOperator", graph.outputs, ()),
            ]):
        raise ValueError("池化结果应直接用于分类卷积")
    if tuple((task["op_idx"], task["enable_mask"], task["int_mask"])
             for task in program.tasks) != (
                 (1, 0x0D, 0x300), (2, PPU_ENABLE_MASK, PPU_INT_MASK), (3, 0x1D, 0x300)):
        raise ValueError("池化视图需要卷积、池化和分类卷积三条任务")

    commands = program.buffers["regcmd"]
    registers = []
    for index, task in enumerate(program.tasks):
        start = task["regcmd_offset"]
        count = task["regcfg_amount"]
        if index + 1 < len(program.tasks):
            successor = program.tasks[index + 1]
            if REGISTER.unpack_from(commands, start + count * REGISTER.size) != (
                0x10, successor["regcmd_offset"], 0x101,
            ):
                raise ValueError("池化视图需要一条串行 PC 任务链")
        registers.append(command_registers(commands, start, count))
    names = dict(NAMES)
    if conv.type == "Conv":
        names[CONV_OUT] = "/conv/Conv_output_0"
    bindings = address_bindings(
        program, names,
        ({0x1070: IMAGE, 0x1110: FILTER, 0x4020: CONV_OUT}, registers[0]),
        ({POOL_SOURCE: CONV_OUT, POOL_DESTINATION: POOLED}, registers[1]),
        ({0x1070: POOLED, 0x1110: WEIGHT, 0x4020: SCORE_VIEW, 0x5020: BIAS}, registers[2]),
        submit_node=1,
    )
    if any(binding["tensor_offset"] for binding in program.bindings):
        raise ValueError("池化视图地址引用必须指向张量起点")
    blobs = tuple(program.buffers[names[index]] for index in CONSTANTS)
    if any(len(blob) != tensors[index].size for index, blob in zip(CONSTANTS, blobs, strict=True)):
        raise ValueError("池化视图常量大小与张量记录不匹配")
    input_table, kernel_table = conv_register_tables(names[IMAGE], registers[:1])
    task_count = len(program.tasks)
    description = GraphDescription(
        tensors=_tensor_records(tensors, names),
        nodes=(
            boundary_node(entry, names[IMAGE]),
            conv_node(conv, tensors[IMAGE], tensors[FILTER], tensors[CONV_OUT], 1),
            pool_node(pool, tensors[CONV_OUT], "MaxPool:/pool/MaxPool"),
            classifier_conv_node(classifier, tensors[WEIGHT], tensors[SCORE_VIEW]),
            reshape_node(reshape, names[SCORES]),
            boundary_node(exit_node, names[SCORES]),
        ),
        inputs=graph.inputs,
        outputs=graph.outputs,
        quantization=QUANTIZATION_DEFAULTS,
        bindings=tuple(sorted(bindings, key=lambda binding: binding.tensor_name)),
        input_registers=(input_table,),
        kernel_registers=(kernel_table,),
        task_info=(0, 0, 0, task_count, task_count),
        output_producers=((names[SCORES], task_count),),
    )
    const_blobs = (*blobs, TEMP_BLOB, TEMP_BLOB)
    return describe_model(
        description,
        buffers=(*const_blobs, commands, program.buffers["task"]),
        constant_bytes=sum(len(blob) + (-len(blob) % FILE_BLOB_ALIGNMENT) for blob in const_blobs),
        workspace_bytes=max(tensor.offset + tensor.size for index, tensor in tensors.items()
                            if index not in CONSTANTS),
    )
