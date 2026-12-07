"""Build the RKNN v6 tables for the two-task classifier."""

from collections import defaultdict
from math import prod

from ..ops.repack import DESTINATION_ADDRESS, SOURCE_ADDRESS
from ..program import REGISTER, REGISTER_VALUE_OFFSET, DeviceTensor
from .conv2d import TEMP_BLOB, TEMP_BLOB_NAMES, TEMP_TENSOR
from .model import AddressBinding, AttributeTable, GraphDescription, NodeRecord, TensorRecord
from .static_fp16 import (
    QUANTIZATION_DEFAULTS, boundary_node, bson_int_attributes, describe_model, reshape_node,
)

WEIGHT, BIAS, INPUT_SHAPE, OUTPUT_SHAPE = range(1, 5)
FEATURES, FEATURE_SECONDARY, FEATURE_VIEW = range(5, 8)
SCORE_VIEW, SCORE_SECONDARY, SCORES = range(8, 11)
NAMES = {
    WEIGHT: "weight", BIAS: "bias", INPUT_SHAPE: "input_shape", OUTPUT_SHAPE: "output_shape",
    FEATURES: "features", FEATURE_SECONDARY: "features_exSecondary", FEATURE_VIEW: "features_view",
    SCORE_VIEW: "scores_view", SCORE_SECONDARY: "scores_view_exSecondary", SCORES: "scores",
}


def _bindings(program):
    expected = {
        (0, SOURCE_ADDRESS): FEATURES, (0, DESTINATION_ADDRESS): FEATURE_VIEW,
        (1, 0x1070): FEATURE_VIEW, (1, 0x1110): WEIGHT,
        (1, 0x4020): SCORE_VIEW, (1, 0x5020): BIAS,
    }
    found = set()
    references = defaultdict(list)
    for binding in program.bindings:
        task_index, register = binding["task_index"], binding["register"]
        key = (task_index, register)
        tensor_id = binding["tensor_index"]
        if key in found or expected.get(key) != tensor_id or binding["tensor_offset"] != 0:
            raise ValueError("分类层的任务地址绑定不匹配")
        found.add(key)
        command_offset = binding["regcmd_value_offset"] - REGISTER_VALUE_OFFSET
        task = program.tasks[task_index]
        relative = command_offset - task["regcmd_offset"]
        if (command_offset % REGISTER.size or not 0 <= relative < task["regcfg_amount"] * REGISTER.size
                or REGISTER.unpack_from(program.buffers["regcmd"], command_offset)[:2] != (register, 0)
                or binding["buffer_offset"] != program.graph.tensors[tensor_id].offset):
            raise ValueError("分类层地址引用没有指向对应的寄存器写入")
        references[NAMES[tensor_id]].append((0, command_offset // REGISTER.size))
    if found != expected.keys():
        raise ValueError("分类层缺少必需的任务地址绑定")
    # This v6 schedule associates each command reference with the same (1, 0) pair.
    return tuple(AddressBinding(name, tuple(refs), ((1, 0),) * len(refs))
                 for name, refs in sorted(references.items()))


def classifier_conv_node(conv, weight, score_view):
    kernel = weight.logical_shape[2:]
    unit, padding = (1, 1), (0,) * 4
    attrs = AttributeTable(6, ((0, "NOTSET"), (1, unit), (3, kernel), (4, padding), (5, unit)))
    blob = bson_int_attributes(dict(dilations=unit, kernel_shape=kernel, pads=padding, strides=unit))
    score_plane = 2 * prod(score_view.packed_shape)
    return NodeRecord(
        conv, "Conv:scores_view", attributes=attrs, byte_fields=((3, 2), (7, 1), (13, 1)),
        data_fields=((10, (1, 0, 0, 0, 0, 0)), (11, (0,) * 6),
                     (12, (score_plane, *(0,) * 8)), (9, blob)),
    )


def _nodes(graph):
    entry, load_view, conv, store_scores, exit_node = graph.nodes
    feature_count = prod(graph.tensors[FEATURES].logical_shape)
    return (
        boundary_node(entry, "features"),
        reshape_node(load_view, "features_view", feature_count),
        classifier_conv_node(conv, graph.tensors[WEIGHT], graph.tensors[SCORE_VIEW]),
        reshape_node(store_scores, "scores"),
        boundary_node(exit_node, "scores"),
    )


def describe_matmul(program):
    graph = program.graph
    inputs, outputs = (FEATURES,), (SCORES,)
    if (graph.inputs != inputs or graph.outputs != outputs or graph.tensors.keys() != NAMES.keys()
            or [(node.type, node.inputs, node.outputs) for node in graph.nodes] != [
                ("InputOperator", (), inputs),
                ("Reshape", (FEATURES, INPUT_SHAPE, FEATURE_SECONDARY), (FEATURE_VIEW,)),
                ("Conv", (FEATURE_VIEW, WEIGHT, BIAS), (SCORE_VIEW,)),
                ("Reshape", (SCORE_VIEW, OUTPUT_SHAPE, SCORE_SECONDARY), outputs),
                ("OutputOperator", outputs, ()),
            ] or [(t["op_idx"], t["enable_mask"], t["int_mask"]) for t in program.tasks]
            != [(1, 0x18, 0x300), (2, 0x1D, 0x300)]):
        raise ValueError("需要输入重排、一次带偏置卷积和输出重排的分类层设备图")

    constants = (WEIGHT, BIAS, INPUT_SHAPE, OUTPUT_SHAPE)
    kinds = {WEIGHT: 4, BIAS: 4, INPUT_SHAPE: 5, OUTPUT_SHAPE: 5, FEATURES: 1, SCORES: 2}
    blobs = tuple(program.buffers[NAMES[i]] for i in constants)
    if any(len(blob) != graph.tensors[i].size for i, blob in zip(constants, blobs, strict=True)):
        raise ValueError("分类层的常量数据长度与张量记录不一致")
    tensors = [TensorRecord("", 0)]
    for index, tensor in sorted(graph.tensors.items()):
        # The first four tensor IDs also index their constant buffers.
        tensors.append(TensorRecord(
            NAMES[index], kinds.get(index, 3), tensor, buffer_index=index if index in constants else 0,
            stride_fields=((19, 4),) if index == FEATURE_VIEW else (),
        ))
    for index, name in enumerate(TEMP_BLOB_NAMES, start=5):
        tensors.append(TensorRecord(name, 4, TEMP_TENSOR, buffer_index=index))
    commands = DeviceTensor((), (), 0, 0, 13, 0)
    tensors.extend((TensorRecord("regcmd", 9, commands, buffer_index=7),
                    TensorRecord("task", 10, commands, buffer_index=8)))
    description = GraphDescription(
        tensors=tuple(tensors),
        nodes=_nodes(graph),
        inputs=inputs,
        outputs=outputs,
        quantization=QUANTIZATION_DEFAULTS,
        bindings=_bindings(program),
        input_registers=(),
        kernel_registers=(),
        task_info=(0, 0, 0, 2, 2),
        output_producers=((NAMES[SCORES], 2),),
    )
    const_blobs = (*blobs, TEMP_BLOB, TEMP_BLOB)
    return describe_model(
        description,
        buffers=(*const_blobs, program.buffers["regcmd"], program.buffers["task"]),
        constant_bytes=sum(len(blob) + (-len(blob) % 64) for blob in const_blobs),
        workspace_bytes=max(t.offset + t.size for i, t in graph.tensors.items() if i not in constants),
        input_layout="UNDEFINED",
    )
