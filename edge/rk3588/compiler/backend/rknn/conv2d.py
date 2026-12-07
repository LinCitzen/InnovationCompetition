"""Describe a static FP16 RK3588 convolution in the known RKNN v6 tables."""

from math import prod

from ..ops.conv2d import Conv2DAttributes
from ..program import (
    REGISTER, REGCMD_ALIGNMENT, REGCMD_BLOB_ALIGNMENT, TASK, TASK_FIELDS, DeviceTensor, single_core_tail,
)
from .model import AttributeTable, GraphDescription, NodeRecord, RegisterTable, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, address_bindings, apply_binding_addends, boundary_node, bson_int_attributes,
    command_registers, describe_model, single_task_registers,
)

WEIGHT_NAME = "conv.weight"
TEMP_BLOB_SIZE = 1024
TEMP_BLOB_NAMES = ("tempMC11_output", "tempMC11_input")
# The first 32 values are meaningful. Normalize allocator padding to zero.
TEMP_BLOB = bytes([1]) * 32 + bytes(TEMP_BLOB_SIZE - 32)
TEMP_TENSOR = DeviceTensor((1, 32, 1, 1), (1, 2, 1, 1, 16), 0, TEMP_BLOB_SIZE, 3, 64)
# I/O stride fields for the single-channel FP16 storage profile.
TENSOR_STRIDE_FIELDS = {1: ((20, 8),), 2: ((19, 4),), 3: ((19, 4),)}


def _conv_tensors(graph):
    if len(graph.nodes) != 3 or len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise ValueError("写入器需要独立的一层卷积图")
    input_id, = graph.inputs
    output_id, = graph.outputs
    entry, conv, exit_node = graph.nodes
    attributes = conv.attributes.get("conv2d")
    if (len(conv.inputs) != 2 or conv.inputs[0] != input_id or conv.outputs != graph.outputs
            or conv.type not in ("Conv", "ConvRelu") or not isinstance(attributes, Conv2DAttributes)
            or (entry.type, entry.inputs, entry.outputs) != ("InputOperator", (), graph.inputs)
            or (exit_node.type, exit_node.inputs, exit_node.outputs) != ("OutputOperator", graph.outputs, ())):
        raise ValueError("写入器需要输入、单层卷积和输出三个节点")
    weight_id = conv.inputs[1]
    if {input_id, weight_id, output_id} != {1, 2, 3} or graph.tensors.keys() != {1, 2, 3}:
        raise ValueError("写入器需要三个独立的卷积张量")
    image, weight, output = (graph.tensors[index] for index in (input_id, weight_id, output_id))
    stride = attributes.strides
    if stride not in ((1, 1), (2, 2)) or attributes.pads != (1, 1, 1, 1):
        raise ValueError("写入器支持步长 1 或 2，四边各填充 1")
    side = 64 // stride[0]
    expected = (
        ((1, 1, 64, 64), (1, 1, 64, 64, 1), 64),
        ((8, 1, 3, 3), (1, 1, 3, 3, 8, 8), 65),
        ((1, 8, side, side), (1, 2, side, side, 8), 64),
    )
    for tensor, (logical, packed, layout) in zip((image, weight, output), expected, strict=True):
        if ((tensor.logical_shape, tensor.packed_shape, tensor.dtype_code, tensor.layout_code)
                != (logical, packed, 10, layout) or tensor.size != 2 * prod(packed)):
            raise ValueError("写入器需要已验证的 FP16 单卷积布局")
    if image.offset != 0 or weight.offset != 0 or output.offset != image.size:
        raise ValueError("写入器需要连续的输入和输出缓冲区，以及独立的权重")
    return input_id, weight_id, output_id


def conv_register_tables(input_name, task_registers):
    # Two input-keyed v6 side tables contain (value, command_index) pairs.
    # Some words vary even when the graph and task are unchanged. Keep
    # their slots present and initialize those words to zero.
    input_rows = []
    kernel_rows = []
    for registers in task_registers:
        geometry = registers[0x1020]
        mode = registers[0x100C]
        input_rows.append((
            geometry, mode, (0, 0), registers[0x107C], registers[0x1080],
            registers[0x1070], registers[0x1044],
        ))
        kernel_rows.append((
            *(registers[reg] for reg in (0x104C, 0x1050, 0x1054, 0x1058, 0x105C, 0x1180)),
            (0, 0), (0, 0), (0, 0),
            registers[0x301C], registers[0x1038], (0, geometry[0]), (0, mode[0]),
        ))
    return RegisterTable(input_name, tuple(input_rows)), RegisterTable(input_name, tuple(kernel_rows))


def conv_tensor_records(graph, input_id, weight_id, output_id, names):
    kinds = {input_id: 1, weight_id: 4, output_id: 2}
    tensors = [TensorRecord("", 0)]
    for index, tensor in sorted(graph.tensors.items()):
        kind = kinds.get(index, 3)
        tensors.append(TensorRecord(
            names[index], kind, tensor, buffer_index=int(index == weight_id),
            stride_fields=TENSOR_STRIDE_FIELDS.get(kind, ()),
        ))
    for slot, name in enumerate(TEMP_BLOB_NAMES, start=2):
        tensors.append(TensorRecord(name, 4, TEMP_TENSOR, buffer_index=slot))
    commands = DeviceTensor((), (), 0, 0, 13, 0)
    tensors.extend((
        TensorRecord("regcmd", 9, commands, buffer_index=4),
        TensorRecord("task", 10, commands, buffer_index=5),
    ))
    return tuple(tensors)


def conv_node(conv, image, weight, output, task_count):
    attributes = conv.attributes["conv2d"]
    strides = attributes.strides
    kernel = weight.logical_shape[2:]
    top_left = attributes.pads[:2]
    # Only serialize padding reached by an output window.
    axes = zip(output.logical_shape[2:], strides, kernel, top_left, image.logical_shape[2:], strict=True)
    bottom_right = tuple(max(0, (size - 1) * stride + window - start - extent)
                         for size, stride, window, start, extent in axes)
    dilations = (1, 1)
    pads = top_left + bottom_right
    attrs = AttributeTable(6, ((0, "NOTSET"), (1, dilations), (3, kernel), (4, pads), (5, strides)))
    fields = (
        (9, b""), (10, (task_count, 0, 0, 0, 0, 0)), (11, (0,) * 6),
        (12, (2 * prod(output.logical_shape), *(0,) * 8)),
    )
    if conv.type == "Conv":
        # Preserve the observed order of the vectors and the BSON blob.
        blob = bson_int_attributes(dict(dilations=dilations, group=1, kernel_shape=kernel,
                                       pads=pads, strides=strides))
        fields = (*fields[1:], (9, blob))
    return NodeRecord(
        conv, "Conv:/conv/Conv", attributes=attrs, data_fields=fields,
        byte_fields=((3, 2), (7, 1), (13, 1)),
    )


def _describe_graph(program, tensor_ids, names, task_registers, bindings):
    input_id, weight_id, output_id = tensor_ids
    graph = program.graph
    task_count = len(program.tasks)
    input_registers, conv_registers = conv_register_tables(names[input_id], task_registers)
    entry, conv, exit_node = graph.nodes
    image, weight, output = (graph.tensors[index] for index in tensor_ids)
    # Slots 4 and 12 retain the quantization defaults and output producer in
    # the corresponding static FP16 graph.
    return GraphDescription(
        tensors=conv_tensor_records(graph, input_id, weight_id, output_id, names),
        nodes=(boundary_node(entry, names[input_id]), conv_node(conv, image, weight, output, task_count),
               boundary_node(exit_node, names[output_id])),
        inputs=graph.inputs,
        outputs=graph.outputs,
        quantization=QUANTIZATION_DEFAULTS,
        bindings=bindings,
        input_registers=(input_registers,),
        kernel_registers=(conv_registers,),
        task_info=(0, 0, 0, task_count, task_count),
        output_producers=((names[output_id], program.tasks[0]["op_idx"]),),
    )


def _conv_registers(program, output):
    if len(program.tasks) == 1:
        return (single_task_registers(program, (0, 0, *output.logical_shape[2:])),)
    tasks = program.tasks
    task_data = program.buffers["task"]
    commands = program.buffers["regcmd"]
    if (len(tasks) != 2 or len(task_data) != 2 * TASK.size
            or output.logical_shape[2:] != (64, 64)
            or {t["output_tile"] for t in tasks} != {(0, 0, 32, 64), (32, 0, 32, 64)}):
        raise ValueError("卷积分块封装需要两条覆盖 64×64 输出的任务")
    registers = []
    offset = 0
    for index, (task, record) in enumerate(zip(tasks, TASK.iter_unpack(task_data), strict=True)):
        count = task["regcfg_amount"]
        end = offset + count * REGISTER.size
        tail_end = end + 4 * REGISTER.size
        if (record != tuple(task[field] for field in TASK_FIELDS) or task["op_idx"] != 1
                or task["regcfg_offset"] != 0 or task["regcmd_offset"] != offset
                or count != 108 or task["enable_mask"] != 0x0D or tail_end > len(commands)):
            raise ValueError("卷积分块任务记录与命令布局不一致")
        tail = tuple((write.register, write.value, write.target) for write in single_core_tail(0x0D))
        if index == 0:
            next_offset = tail_end + (-tail_end % REGCMD_ALIGNMENT)
            next_count = tasks[1]["regcfg_amount"]
            tail = ((0x10, next_offset, 0x101), (0x14, (next_count + 1) // 2 + 1, 0x101), *tail[2:])
        else:
            next_offset = tail_end + (-tail_end % REGCMD_BLOB_ALIGNMENT)
        if tuple(REGISTER.iter_unpack(commands[end:tail_end])) != tail:
            raise ValueError("卷积分块任务的 PC 命令与任务顺序不一致")
        registers.append(command_registers(commands, offset, count))
        offset = next_offset
    if offset != len(commands):
        raise ValueError("卷积分块命令段的总长度不一致")
    return tuple(registers)


def describe_conv_storage(program, graph_description, commands, weight_id):
    weight = program.buffers[WEIGHT_NAME]
    if len(weight) != program.graph.tensors[weight_id].size:
        raise ValueError("权重数据长度与张量描述不一致")
    output_id, = program.graph.outputs
    output = program.graph.tensors[output_id]
    return describe_model(
        graph_description,
        buffers=(weight, TEMP_BLOB, TEMP_BLOB, bytes(commands), program.buffers["task"]),
        constant_bytes=len(weight) + 2 * TEMP_BLOB_SIZE,
        workspace_bytes=output.offset + output.size,
    )


def describe_conv2d(program):
    """Validate the supported convolution and prepare its RKNN records."""
    tensor_ids = _conv_tensors(program.graph)
    input_id, weight_id, output_id = tensor_ids
    graph = program.graph
    output = graph.tensors[output_id]
    registers = _conv_registers(program, output)
    names = {
        input_id: "image", weight_id: WEIGHT_NAME,
        output_id: "/relu/Relu_output_0" if graph.nodes[1].type == "ConvRelu" else "/conv/Conv_output_0",
    }
    expected = {0x1070: input_id, 0x1110: weight_id, 0x4020: output_id}
    bindings = address_bindings(program, names, *((expected, row) for row in registers))
    commands = apply_binding_addends(program, registers)
    return describe_conv_storage(
        program, _describe_graph(program, tensor_ids, names, registers, bindings), commands, weight_id,
    )
