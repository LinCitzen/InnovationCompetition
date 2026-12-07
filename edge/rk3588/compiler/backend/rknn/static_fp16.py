"""Build the records shared by static FP16 RKNN models."""

import struct

from ..program import REGISTER, REGISTER_VALUE_OFFSET, REGCMD_BLOB_ALIGNMENT, TASK, TASK_FIELDS
from .model import PLATFORM, SDK_VERSION, TARGET, AddressBinding, ModelDescription, NodeRecord

QUANTIZATION_DEFAULTS = (((0,) * 4, (0x3F800000,) * 4, tuple(range(4))),)


def command_registers(commands, offset, count):
    end = offset + count * REGISTER.size
    # The tables use a global command index and the last write to each register.
    return {register: (value, index) for index, (register, value, _) in
            enumerate(REGISTER.iter_unpack(commands[offset:end]), offset // REGISTER.size)}


def apply_binding_addends(program, task_registers):
    """Store tensor-relative addends in the RKNN command segment."""
    commands = bytearray(program.buffers["regcmd"])
    for binding in program.bindings:
        register = binding["register"]
        registers = task_registers[binding["task_index"]]
        _, command_index = registers[register]
        addend = binding["tensor_offset"]
        struct.pack_into("<I", commands, binding["regcmd_value_offset"], addend)
        registers[register] = (addend, command_index)
    return bytes(commands)


def single_task_registers(program, output_tile):
    task_data = program.buffers["task"]
    commands = program.buffers["regcmd"]
    if len(program.tasks) != 1 or len(task_data) != TASK.size:
        raise ValueError("写入器支持一条设备任务")
    task, = program.tasks
    fields = TASK.unpack(task_data)
    if (fields != tuple(task[field] for field in TASK_FIELDS) or task["op_idx"] != 1
            or task["regcfg_offset"] or task["regcmd_offset"]
            or task["output_tile"] != output_tile):
        raise ValueError("任务记录必须对应覆盖整张输出的计算节点")
    config_end = task["regcfg_amount"] * REGISTER.size
    if config_end + 4 * REGISTER.size > len(commands) or len(commands) % REGCMD_BLOB_ALIGNMENT:
        raise ValueError("寄存器命令长度与单核任务不匹配")
    return command_registers(commands, 0, task["regcfg_amount"])


def address_bindings(program, tensor_names, *task_specs, submit_node=None):
    remaining = {(index, register): tensor for index, (expected, _) in enumerate(task_specs)
                 for register, tensor in expected.items()}
    grouped = {}
    # The runtime groups by tensor, visiting registers in reverse order within each task.
    ordered = sorted(program.bindings, key=lambda entry: (entry["task_index"], -entry["regcmd_value_offset"]))
    for binding in ordered:
        task_index = binding["task_index"]
        register = binding["register"]
        key = task_index, register
        if key not in remaining:
            raise ValueError("单核任务的地址绑定与预期的寄存器集合不一致")
        expected_tensor = remaining.pop(key)
        tensor_id = binding["tensor_index"]
        value, command_index = task_specs[task_index][1][register]
        tensor_offset = binding["tensor_offset"]
        tensor = program.graph.tensors[tensor_id]
        if (tensor_id != expected_tensor or (len(task_specs) == 1 and tensor_offset != 0)
                or not 0 <= tensor_offset < tensor.size or value != 0
                or binding["buffer_offset"] != tensor.offset + tensor_offset
                or binding["regcmd_value_offset"] != command_index * REGISTER.size + REGISTER_VALUE_OFFSET):
            raise ValueError(f"地址绑定与设备任务不一致，寄存器 {register:#06x}")
        node = program.tasks[task_index]["op_idx"] if submit_node is None else submit_node
        entries = grouped.setdefault(tensor_names[tensor_id], [])
        entries.append(((tensor_offset, command_index), (node, 0)))
    if remaining:
        raise ValueError("单核任务缺少预期的寄存器地址绑定")
    bindings = []
    for name, entries in grouped.items():
        entries.sort(key=lambda entry: entry[0][1])
        bindings.append(AddressBinding(name, tuple(command for command, _ in entries),
                                      tuple(node for _, node in entries)))
    return tuple(bindings)


def boundary_node(node, name):
    data = bytes(16) if node.type == "OutputOperator" else b""
    return NodeRecord(
        node, f"{node.type}:{name}", data_fields=((9, data), (10, (0,) * 6), (11, (0,) * 6), (12, (0,) * 9)),
    )


def reshape_node(node, name, elements=None):
    task_count = int(elements is not None)
    return NodeRecord(
        node, f"Reshape:{name}",
        data_fields=((9, b""), (10, (task_count, 0, 0, 0, 0, 0)),
                     (11, (0,) * 6), (12, (elements or 0, *(0,) * 8))),
        byte_fields=((3, 2),) if task_count else (),
    )


def _bson_document(elements):
    payload = b"".join(elements)
    return struct.pack("<i", len(payload) + 5) + payload + b"\0"


def _bson_element(kind, name, payload):
    return bytes([kind]) + name.encode("ascii") + b"\0" + payload


def bson_int_attributes(fields):
    """Encode scalar and array integers in an RKNN node attribute document."""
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


def _metadata(io):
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
    return dict(connection=connection, const_tensor=[], graph=graph, input_num=1, name="rknn model",
                network_platform=PLATFORM, node_num=1, nodes=[node], norm_tensor=tensors,
                norm_tensor_num=len(tensors), ori_network_platform=PLATFORM, output_num=1,
                target_platform=[TARGET], version=SDK_VERSION, virtual_tensor=[])


def describe_model(graph, *, buffers, constant_bytes, workspace_bytes, input_layout="NHWC"):
    input_id, = graph.inputs
    output_id, = graph.outputs
    image, output = graph.tensors[input_id], graph.tensors[output_id]
    io = tuple((role, record.name, list(record.tensor.logical_shape))
               for role, record in (("input", image), ("output", output)))
    return ModelDescription(
        graph=graph,
        buffers=buffers,
        constant_bytes=constant_bytes,
        workspace_bytes=workspace_bytes,
        io_attributes=_io_metadata(io),
        input_io={image.name: dict(dtype="float16", layout=input_layout)},
        output_io={output.name: dict(dtype="float16", layout="NCHW")},
        metadata=_metadata(io),
    )
