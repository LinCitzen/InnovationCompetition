"""Write the RKNN v6 subset for a static FP16 single-core RK3588 convolution."""

import json
from math import prod
import struct

from flatbuffers import Builder

from .rk3588_program import REGISTER_VALUE_OFFSET, REGCMD_ALIGNMENT
from .rknn_format import HEADER_SIZE, REGISTER, SIGNATURE, TASK, TASK_FIELDS, VERSION

TARGET = "rk3588"
PLATFORM = "ONNX"
SDK_VERSION = "2.5.0"
FILE_BLOB_ALIGNMENT = 64
WEIGHT_NAME = "conv.weight"
TEMP_BLOB_SIZE = 1024
TEMP_BLOB_NAMES = ("tempMC11_output", "tempMC11_input")
# I/O stride fields for the single-channel FP16 storage profile.
TENSOR_STRIDE_FIELDS = {1: ((20, 8),), 2: ((19, 4),)}


class _Flatbuffer:
    """Build the observed v6 tables by field ID and scalar width."""

    def __init__(self):
        self.builder = Builder()
        # Empty strings also serve as zero-length vectors. Preserve a
        # terminating zero even if the shared empty object is last.
        self.empty = self.string("")

    def string(self, value):
        return self.builder.CreateString(value)

    def vector(self, values, *, offsets=False):
        b = self.builder
        b.StartVector(4, len(values), 4)
        for value in reversed(values):
            if offsets:
                b.PrependUOffsetTRelative(value)
            else:
                b.PrependUint32(value)
        return b.EndVector()

    def pair_vector(self, pairs):
        b = self.builder
        b.StartVector(8, len(pairs), 4)
        for left, right in reversed(pairs):
            b.PrependUint32(right)
            b.PrependUint32(left)
        return b.EndVector()

    def blob(self, data, alignment=4):
        self.builder.Prep(alignment, len(data))
        return self.builder.CreateByteVector(data)

    def table(self, fields, refs, *, u8=(), u32=(), u64=(), refs64=(), pairs=()):
        b = self.builder
        b.StartObject(fields)
        for slot, value in sorted(refs.items(), reverse=True):
            b.PrependUOffsetTRelativeSlot(slot, value, 0)
        for slot, value in refs64:
            # v6 blob data and the final model string use Offset64.
            b.Prep(8, 0)
            b.PrependUint64Slot(slot, b.Offset() - value + 8, 0)
        for slot, value in u32:
            b.PrependUint32Slot(slot, value, 0)
        for slot, value in u64:
            b.PrependUint64Slot(slot, value, 0)
        for slot, value in u8:
            b.PrependUint8Slot(slot, value, 0)
        for slot, (left, right) in reversed(pairs):
            b.Prep(4, 8)
            b.PrependUint32(right)
            b.PrependUint32(left)
            b.PrependStructSlot(slot, b.Offset(), 0)
        return b.EndObject()

    def finish(self, root):
        self.builder.Finish(root, file_identifier=b"RKNN")
        return bytes(self.builder.Output())


def _conv_tensors(graph):
    if len(graph.nodes) != 3 or len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise ValueError("写入器需要独立的一层卷积图")
    input_id, = graph.inputs
    output_id, = graph.outputs
    entry, conv, exit_node = graph.nodes
    if (len(conv.inputs) != 2 or conv.inputs[0] != input_id or conv.outputs != graph.outputs
            or conv.type not in ("Conv", "ConvRelu") or conv.conv2d is None
            or (entry.type, entry.inputs, entry.outputs) != ("InputOperator", (), graph.inputs)
            or (exit_node.type, exit_node.inputs, exit_node.outputs) != ("OutputOperator", graph.outputs, ())):
        raise ValueError("写入器需要输入、单层卷积和输出三个节点")
    weight_id = conv.inputs[1]
    if {input_id, weight_id, output_id} != {1, 2, 3} or graph.tensors.keys() != {1, 2, 3}:
        raise ValueError("写入器需要三个独立的卷积张量")
    image, weight, output = (graph.tensors[index] for index in (input_id, weight_id, output_id))
    stride = conv.conv2d.strides
    if stride not in ((1, 1), (2, 2)) or conv.conv2d.pads != (1, 1, 1, 1):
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


def _task_registers(program, output):
    task_data = program.buffers["task"]
    commands = program.buffers["regcmd"]
    if len(program.tasks) != 1 or len(task_data) != TASK.size:
        raise ValueError("写入器支持一条设备任务")
    task, = program.tasks
    fields = TASK.unpack(task_data)
    if (fields != tuple(task[field] for field in TASK_FIELDS) or task["op_idx"] != 1
            or task["regcfg_offset"] or task["regcmd_offset"]
            or task["output_tile"] != (0, 0, *output.logical_shape[2:])):
        raise ValueError("任务记录必须对应覆盖整张输出的卷积节点")
    config_end = task["regcfg_amount"] * REGISTER.size
    if config_end + 4 * REGISTER.size > len(commands) or len(commands) % REGCMD_ALIGNMENT:
        raise ValueError("寄存器命令长度与单核任务不匹配")
    # Keep the last write if the task configures the same register twice.
    return {register: (value, index) for index, (register, value, _) in
            enumerate(REGISTER.iter_unpack(commands[:config_end]))}


def _address_tables(fb, program, tensor_names, tensor_ids, registers):
    input_id, weight_id, output_id = tensor_ids
    expected = {0x1070: input_id, 0x1110: weight_id, 0x4020: output_id}
    if (len(program.bindings) != len(expected)
            or {binding["register"] for binding in program.bindings} != expected.keys()):
        raise ValueError("单核任务需要输入、权重和输出三处地址绑定")
    tables = []
    for binding in reversed(program.bindings):
        register = binding["register"]
        tensor_id = binding["tensor_index"]
        value, command_index = registers[register]
        tensor_offset = binding["tensor_offset"]
        if (binding["task_index"] != 0 or tensor_id != expected[register] or tensor_offset != 0
                or value != 0 or binding["buffer_offset"] != program.graph.tensors[tensor_id].offset
                or binding["regcmd_value_offset"] != command_index * REGISTER.size + REGISTER_VALUE_OFFSET):
            raise ValueError(f"地址绑定与设备任务不一致，寄存器 {register:#06x}")
        # The runtime adds the tensor allocation address. The relocation
        # stores the tensor-relative offset and the index of the full command.
        tables.append(fb.table(3, {
            0: fb.string(tensor_names[tensor_id]),
            1: fb.pair_vector(((tensor_offset, command_index),)),
            2: fb.pair_vector(((program.tasks[0]["op_idx"], 0),)),
        }))
    return fb.vector(tables, offsets=True)


def _input_register_tables(fb, input_name, registers):
    # Two input-keyed v6 side tables contain (value, command_index) pairs.
    # Some words vary even when the graph and task are unchanged. Keep
    # their slots present and initialize those words to zero.
    geometry = registers[0x1020]
    mode = registers[0x100C]
    input_params = (
        geometry, mode, (0, 0), registers[0x107C], registers[0x1080],
        registers[0x1070], registers[0x1044],
    )
    conv_params = (
        *(registers[reg] for reg in (0x104C, 0x1050, 0x1054, 0x1058, 0x105C, 0x1180)),
        (0, 0), (0, 0), (0, 0),
        registers[0x301C], registers[0x1038], (0, geometry[0]), (0, mode[0]),
    )
    name = fb.string(input_name)
    tables = []
    for params in (input_params, conv_params):
        entry = fb.table(len(params), {}, pairs=tuple(enumerate(params)))
        table = fb.table(2, {0: name, 1: fb.vector((entry,), offsets=True)})
        tables.append(fb.vector((table,), offsets=True))
    return tables


def _tensor(fb, name, kind, *, logical=(), packed=(), dtype=0, layout=0, size=0, offset=0, blob=0):
    refs = {
        3: fb.vector(packed), 4: fb.vector(logical), 5: fb.string(name),
        **dict.fromkeys((6, 7, 8, 9, 10, 11, 15, 16, 17), fb.empty),
    }
    return fb.table(21, refs, u8=((0, dtype), (1, layout), (2, kind)),
                    u32=((12, size), (13, offset), (18, blob), *TENSOR_STRIDE_FIELDS.get(kind, ())))


def _graph_tensors(fb, graph, tensor_ids, names):
    input_id, weight_id, output_id = tensor_ids
    kinds = {input_id: 1, weight_id: 4, output_id: 2}
    tables = [_tensor(fb, "", 0)]
    for index, tensor in sorted(graph.tensors.items()):
        tables.append(_tensor(
            fb, names[index], kinds[index], logical=tensor.logical_shape, packed=tensor.packed_shape,
            dtype=tensor.dtype_code, layout=tensor.layout_code, size=tensor.size, offset=tensor.offset,
            blob=int(index == weight_id),
        ))
    for slot, name in enumerate(TEMP_BLOB_NAMES, start=2):
        tables.append(_tensor(fb, name, 4, logical=(1, 32, 1, 1), packed=(1, 2, 1, 1, 16),
                              dtype=3, layout=64, size=TEMP_BLOB_SIZE, blob=slot))
    tables.extend((_tensor(fb, "regcmd", 9, dtype=13, blob=4), _tensor(fb, "task", 10, dtype=13, blob=5)))
    return fb.vector(tables, offsets=True)


def _bson_document(elements):
    payload = b"".join(elements)
    return struct.pack("<i", len(payload) + 5) + payload + b"\0"


def _bson_element(kind, name, payload):
    return bytes([kind]) + name.encode("ascii") + b"\0" + payload


def _conv_attribute_blob(dilations, kernel, pads, strides):
    # Unfused Conv carries BSON attributes in addition to the v6 Conv table.
    fields = dict(dilations=dilations, group=1, kernel_shape=kernel, pads=pads, strides=strides)
    elements = []
    for name, value in fields.items():
        if isinstance(value, int):
            dtype = b"i"
            encoded = _bson_element(16, "value", struct.pack("<i", value))
        else:
            dtype = b"is"
            array = _bson_document(_bson_element(16, str(i), struct.pack("<i", item))
                                   for i, item in enumerate(value))
            encoded = _bson_element(4, "value", array)
        dtype_element = _bson_element(2, "dtype", struct.pack("<i", len(dtype) + 1) + dtype + b"\0")
        elements.append(_bson_element(3, name, _bson_document((dtype_element, encoded))))
    return _bson_document(elements)


def _graph_nodes(fb, graph, tensor_ids, names):
    input_id, weight_id, output_id = tensor_ids
    image, weight, output = (graph.tensors[index] for index in tensor_ids)
    _, conv, _ = graph.nodes
    strides = conv.conv2d.strides
    kernel = weight.logical_shape[2:]
    top_left = conv.conv2d.pads[:2]
    # Only serialize padding reached by an output window.
    axes = zip(output.logical_shape[2:], strides, kernel, top_left, image.logical_shape[2:], strict=True)
    bottom_right = tuple(max(0, (size - 1) * stride + window - start - extent)
                         for size, stride, window, start, extent in axes)
    dilations = (1, 1)
    pads = top_left + bottom_right
    attrs = fb.table(6, {0: fb.string("NOTSET"), 1: fb.vector(dilations), 3: fb.vector(kernel),
                         4: fb.vector(pads), 5: fb.vector(strides)})
    labels = (f"InputOperator:{names[input_id]}", "Conv:/conv/Conv", f"OutputOperator:{names[output_id]}")
    tables = []
    for index, (node, label) in enumerate(zip(graph.nodes, labels)):
        is_conv = index == 1
        refs = {
            1: fb.string(node.type), 2: fb.string(label), 4: fb.vector(node.inputs), 5: fb.vector(node.outputs),
            9: fb.blob(bytes(16)) if index == 2 else fb.empty,
            10: fb.vector((int(is_conv), 0, 0, 0, 0, 0)), 11: fb.vector((0,) * 6),
            12: fb.vector((2 * prod(output.logical_shape) if is_conv else 0, *(0,) * 8)),
        }
        if is_conv:
            refs[8] = attrs
        if node.type == "Conv":
            refs[9] = fb.blob(_conv_attribute_blob(dilations, kernel, pads, strides))
        tables.append(fb.table(14, refs, u8=((3, 2), (7, 1), (13, 1)) if is_conv else ()))
    return fb.vector(tables, offsets=True)


def _graph(fb, program, tensor_ids, names, registers):
    input_id, _, output_id = tensor_ids
    graph = program.graph
    input_registers, conv_registers = _input_register_tables(fb, names[input_id], registers)
    # Slots 4 and 12 retain the quantization defaults and output producer in
    # the corresponding static FP16 graph.
    zeros = (0,) * 4
    quant = fb.table(3, {0: fb.vector(zeros), 1: fb.vector((0x3F800000,) * 4), 2: fb.vector(tuple(range(4)))})
    producer = fb.table(2, {0: fb.string(names[output_id])}, u32=((1, program.tasks[0]["op_idx"]),))
    return fb.table(17, {
        0: _graph_tensors(fb, graph, tensor_ids, names),
        1: _graph_nodes(fb, graph, tensor_ids, names),
        2: fb.vector(graph.inputs),
        3: fb.vector(graph.outputs),
        4: fb.vector((quant,), offsets=True),
        6: fb.empty,
        7: _address_tables(fb, program, names, tensor_ids, registers),
        8: input_registers,
        9: conv_registers,
        10: fb.vector((0, 0, 0, 1, len(program.tasks))),
        12: fb.vector((producer,), offsets=True),
        **dict.fromkeys((13, 14, 15, 16), fb.empty),
    })


def _io_metadata(io):
    attrs = {}
    quant_tab = {}
    for role, name, shape in io:
        is_output = role == "output"
        if is_output:
            attrs[name] = dict(is_output=True, idx=0, shape=shape, dtype="float32", layout="nchw")
        else:
            attrs[name] = dict(idx=0, shape=shape, layout="nchw", layout_ori="nchw", is_output=False,
                               range=[0, 1], origin_dynamic=False, dtype="float32", mean=[0], std=[1],
                               rgb2bgr=False)
        quant_tab[name] = dict(dtype="float16" if is_output else "float32", qmethod="", qtype="",
                               min=[], max=[], scale=[], zero_point=[], name=name, shape=shape)
    return repr(dict(attrs=attrs, quant_tab=quant_tab, dynamic_shapes={}))


def _metadata_trailer(io):
    graph = []
    connection = []
    tensors = []
    for index, (role, name, shape) in enumerate(io):
        graph.append(dict(left=role, left_tensor_id=0, right="norm_tensor", right_tensor_id=index))
        connection.append(dict(left=role, left_tensor_id=0, node_id=0,
                               right_tensor=dict(tensor_id=index, type="norm_tensor")))
        tensors.append(dict(dim_num=len(shape), dtype=dict(qnt_method="", qnt_type="", vx_type=""),
                            size=shape, tensor_id=index, url=name))
    node = dict(input_num=1, lid="npu_network_bin_graph", name="nnbg", nn=dict(nbg=dict(type="RKNN_OP_NNBG")),
                op="RKNN_OP_NNBG", output_num=1, uid=0)
    metadata = dict(connection=connection, const_tensor=[], graph=graph, input_num=1, name="rknn model",
                    network_platform=PLATFORM, node_num=1, nodes=[node], norm_tensor=tensors,
                    norm_tensor_num=len(tensors), ori_network_platform=PLATFORM, output_num=1,
                    target_platform=[TARGET], version=SDK_VERSION, virtual_tensor=[])
    return json.dumps(metadata, separators=(",", ":")).encode()


def write_model(program):
    """Serialize one assembled program without reading a reference model."""
    tensor_ids = _conv_tensors(program.graph)
    input_id, weight_id, output_id = tensor_ids
    graph = program.graph
    output = graph.tensors[output_id]
    registers = _task_registers(program, output)
    names = {
        input_id: "image", weight_id: WEIGHT_NAME,
        output_id: "/relu/Relu_output_0" if graph.nodes[1].type == "ConvRelu" else "/conv/Conv_output_0",
    }
    io = tuple((role, names[index], list(graph.tensors[index].logical_shape))
               for role, index in (("input", input_id), ("output", output_id)))
    weight = program.buffers[WEIGHT_NAME]
    if len(weight) != graph.tensors[weight_id].size:
        raise ValueError("权重数据长度与张量描述不一致")
    # The two auxiliary tensors each have 32 int8 elements; the rest is
    # allocator padding in reference files.
    temp = bytes([1]) * 32 + bytes(TEMP_BLOB_SIZE - 32)
    fb = _Flatbuffer()
    blobs = [fb.table(1, {})]
    for data in (weight, temp, temp, program.buffers["regcmd"], program.buffers["task"]):
        blobs.append(fb.table(1, {}, refs64=((0, fb.blob(data, FILE_BLOB_ALIGNMENT)),)))
    memory = fb.table(2, {}, u64=((0, len(weight) + 2 * len(temp)), (1, output.offset + output.size)))
    root = fb.table(22, {
        1: fb.string("RKNPU v2"),
        2: fb.vector((_graph(fb, program, tensor_ids, names, registers),), offsets=True),
        3: fb.string(_io_metadata(io)),
        7: fb.string(f"{SDK_VERSION}(compiler version: {SDK_VERSION} (rk3588-mlir))"),
        8: fb.string(TARGET),
        9: fb.string(PLATFORM),
        11: fb.empty,
        12: fb.string(json.dumps({names[input_id]: dict(dtype="float16", layout="NHWC")})),
        13: fb.string(json.dumps({names[output_id]: dict(dtype="float16", layout="NCHW")})),
        14: fb.string("0"),
        16: fb.string("static_shape"),
        19: memory,
        20: fb.vector(blobs, offsets=True),
        **dict.fromkeys((15, 17, 18), fb.empty),
    }, u8=((10, 2),), u32=((0, VERSION), (6, 20500)), refs64=((21, fb.empty),))
    payload = fb.finish(root)
    trailer = _metadata_trailer(io)
    header = struct.pack(f"<8sQQ{HEADER_SIZE - 24}x", SIGNATURE, VERSION, len(payload))
    return header + payload + struct.pack("<Q", len(trailer)) + trailer
