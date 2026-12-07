"""Describe the full static WorkstationCNN graph for the RKNN v6 writer."""

from ..ops.max_pool2d import (
    DESTINATION_ADDRESS as POOL_DESTINATION,
    PPU_ENABLE_MASK,
    PPU_INT_MASK,
    SOURCE_ADDRESS as POOL_SOURCE,
)
from ..ops.repack import DESTINATION_ADDRESS, ENABLE_MASK, INT_MASK, SOURCE_ADDRESS
from ..program import REGISTER, DeviceTensor, single_core_tail
from .conv2d import TEMP_BLOB, TEMP_BLOB_NAMES, TEMP_TENSOR, WEIGHT_NAME, conv_node, conv_register_tables
from .flatten import SHAPE_NAME
from .matmul import classifier_conv_node
from .max_pool2d import pool_node
from .model import GraphDescription, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, address_bindings, apply_binding_addends, boundary_node, command_registers,
    describe_model, reshape_node,
)
from .writer import FILE_BLOB_ALIGNMENT


CONV_WEIGHT, CLASSIFIER_WEIGHT, BIAS, FLAT_SHAPE, VIEW_SHAPE, SCORE_SHAPE = range(1, 7)
IMAGE, CONV_OUT, POOLED, POOL_AUX, FLAT, FLAT_AUX, FEATURE_VIEW, SCORE_VIEW, SCORE_AUX, SCORES = range(7, 17)
NAMES = {
    CONV_WEIGHT: WEIGHT_NAME, CLASSIFIER_WEIGHT: "weight", BIAS: "bias",
    FLAT_SHAPE: SHAPE_NAME, VIEW_SHAPE: "input_shape", SCORE_SHAPE: "output_shape",
    IMAGE: "image", CONV_OUT: "/relu/Relu_output_0", POOLED: "/pool/MaxPool_output_0",
    POOL_AUX: "/pool/MaxPool_output_0_exSecondary", FLAT: "/flatten/Flatten_output_0",
    FLAT_AUX: "/flatten/Flatten_output_0_exSecondary", FEATURE_VIEW: "features_view",
    SCORE_VIEW: "scores_view", SCORE_AUX: "scores_view_exSecondary", SCORES: "scores",
}
CONSTANTS = (CONV_WEIGHT, CLASSIFIER_WEIGHT, BIAS, FLAT_SHAPE, VIEW_SHAPE, SCORE_SHAPE)


def _registers(program):
    tiles = tuple(task["output_tile"] for task in program.tasks if task["op_idx"] == 1)
    if tiles not in (((0, 0, 64, 64),), ((0, 0, 32, 64), (32, 0, 32, 64))):
        raise ValueError("工位图首层卷积需要完整输出或沿高度等分两块")
    expected_tasks = ((1, 0x0D, 0x300),) * len(tiles) + (
        (2, PPU_ENABLE_MASK, PPU_INT_MASK), (3, ENABLE_MASK, INT_MASK),
        (4, ENABLE_MASK, INT_MASK), (5, 0x1D, 0x300),
    )
    if tuple((task["op_idx"], task["enable_mask"], task["int_mask"])
             for task in program.tasks) != expected_tasks:
        raise ValueError("工位图需要首层卷积、池化、两次重排和分类卷积依次执行")
    commands = program.buffers["regcmd"]
    registers = []
    for index, task in enumerate(program.tasks):
        start = task["regcmd_offset"]
        count = task["regcfg_amount"]
        end = start + count * REGISTER.size
        tail = tuple((write.register, write.value, write.target) for write in single_core_tail(task["enable_mask"]))
        if index + 1 < len(program.tasks):
            successor = program.tasks[index + 1]
            tail = (
                (0x10, successor["regcmd_offset"], 0x101),
                (0x14, (successor["regcfg_amount"] + 1) // 2 + 1, 0x101),
                *tail[2:],
            )
        if tuple(REGISTER.iter_unpack(commands[end:end + 4 * REGISTER.size])) != tail:
            raise ValueError(f"工位图任务 {index + 1} 的 PC 尾部与单核提交链不符")
        registers.append(command_registers(commands, start, count))
    return registers, len(tiles)


def _tensor_records(graph, names):
    kinds = {CONV_WEIGHT: 4, CLASSIFIER_WEIGHT: 4, BIAS: 4, FLAT_SHAPE: 5, VIEW_SHAPE: 5,
             SCORE_SHAPE: 5, IMAGE: 1, SCORES: 2}
    strides = {kind: ((19, 4),) for kind in (CONV_OUT, POOLED, POOL_AUX, FEATURE_VIEW)}
    strides[IMAGE] = ((20, 8),)
    records = [TensorRecord("", 0)]
    for index in sorted(graph.tensors):
        records.append(TensorRecord(
            names[index], kinds.get(index, 3), graph.tensors[index],
            buffer_index=index if index in CONSTANTS else 0, stride_fields=strides.get(index, ()),
        ))
    for index, name in enumerate(TEMP_BLOB_NAMES, start=len(CONSTANTS) + 1):
        records.append(TensorRecord(name, 4, TEMP_TENSOR, buffer_index=index))
    command_tensor = DeviceTensor((), (), 0, 0, 13, 0)
    records.extend((
        TensorRecord("regcmd", 9, command_tensor, buffer_index=len(CONSTANTS) + 3),
        TensorRecord("task", 10, command_tensor, buffer_index=len(CONSTANTS) + 4),
    ))
    return tuple(records)


def describe_workstation(program):
    graph = program.graph
    if (graph.inputs != (IMAGE,) or graph.outputs != (SCORES,) or graph.tensors.keys() != NAMES.keys()
            or program.buffers.keys() != {*(NAMES[index] for index in CONSTANTS), "regcmd", "task"}
            or len(graph.nodes) != 8):
        raise ValueError("需要单输入、四层计算和单输出的工位图")
    entry, conv, pool, flatten, repack, classifier, reshape, exit_node = graph.nodes
    if (conv.type not in ("Conv", "ConvRelu")
            or [(node.type, node.inputs, node.outputs) for node in graph.nodes] != [
                ("InputOperator", (), graph.inputs),
                (conv.type, (IMAGE, CONV_WEIGHT), (CONV_OUT,)),
                ("MaxPool", (CONV_OUT,), (POOLED,)),
                ("Reshape", (POOLED, FLAT_SHAPE, POOL_AUX), (FLAT,)),
                ("Reshape", (FLAT, VIEW_SHAPE, FLAT_AUX), (FEATURE_VIEW,)),
                ("Conv", (FEATURE_VIEW, CLASSIFIER_WEIGHT, BIAS), (SCORE_VIEW,)),
                ("Reshape", (SCORE_VIEW, SCORE_SHAPE, SCORE_AUX), graph.outputs),
                ("OutputOperator", graph.outputs, ()),
            ] or flatten.attributes.get("axis") != 1):
        raise ValueError("工位图各节点必须按顺序传递中间张量")

    registers, conv_tasks = _registers(program)
    conv_addresses = {0x1070: IMAGE, 0x1110: CONV_WEIGHT, 0x4020: CONV_OUT}
    pool_regs, flat_regs, view_regs, classifier_regs = registers[conv_tasks:]
    tensors = graph.tensors
    names = dict(NAMES)
    if conv.type == "Conv":
        names[CONV_OUT] = "/conv/Conv_output_0"
    bindings = address_bindings(
        program, names,
        *((conv_addresses, row) for row in registers[:conv_tasks]),
        ({POOL_SOURCE: CONV_OUT, POOL_DESTINATION: POOLED}, pool_regs),
        ({SOURCE_ADDRESS: POOLED, DESTINATION_ADDRESS: FLAT}, flat_regs),
        ({SOURCE_ADDRESS: FLAT, DESTINATION_ADDRESS: FEATURE_VIEW}, view_regs),
        ({0x1070: FEATURE_VIEW, 0x1110: CLASSIFIER_WEIGHT, 0x4020: SCORE_VIEW, 0x5020: BIAS}, classifier_regs),
        submit_node=1,
    )
    tile_addends = {(1, 0x1070): 31 * 64 * 2, (1, 0x4020): 32 * 64 * 8 * 2} if conv_tasks == 2 else {}
    if any(binding["tensor_offset"] != tile_addends.get((binding["task_index"], binding["register"]), 0)
           for binding in program.bindings):
        raise ValueError("工位图的张量内地址偏移与首层卷积分块不符")
    commands = apply_binding_addends(program, registers)
    blobs = tuple(program.buffers[names[index]] for index in CONSTANTS)
    if any(len(blob) != tensors[index].size for index, blob in zip(CONSTANTS, blobs, strict=True)):
        raise ValueError("工位图常量大小与张量记录不匹配")
    input_table, kernel_table = conv_register_tables(names[IMAGE], registers[:conv_tasks])
    elements = tensors[FLAT].logical_shape[1]
    task_count = len(program.tasks)
    description = GraphDescription(
        tensors=_tensor_records(graph, names),
        nodes=(
            boundary_node(entry, names[IMAGE]),
            conv_node(conv, tensors[IMAGE], tensors[CONV_WEIGHT], tensors[CONV_OUT], conv_tasks),
            pool_node(pool, tensors[CONV_OUT], "MaxPool:/pool/MaxPool"),
            reshape_node(flatten, "/flatten/Flatten_2rs", elements),
            reshape_node(repack, names[FEATURE_VIEW], elements),
            classifier_conv_node(classifier, tensors[CLASSIFIER_WEIGHT], tensors[SCORE_VIEW]),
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
        # The final CPU reshape exposes the output of the last hardware task.
        output_producers=((names[SCORES], program.tasks[-1]["op_idx"]),),
    )
    const_blobs = (*blobs, TEMP_BLOB, TEMP_BLOB)
    return describe_model(
        description,
        buffers=(*const_blobs, commands, program.buffers["task"]),
        constant_bytes=sum(len(blob) + (-len(blob) % FILE_BLOB_ALIGNMENT) for blob in const_blobs),
        workspace_bytes=max(tensor.offset + tensor.size for index, tensor in tensors.items()
                            if index not in CONSTANTS),
    )
