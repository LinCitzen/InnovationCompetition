"""Serialize the backend's RKNN v6 model description."""

import json
import struct

from flatbuffers import Builder

from .format import HEADER_SIZE, SIGNATURE, VERSION
from .model import PLATFORM, SDK_VERSION, TARGET, ModelDescription

FILE_BLOB_ALIGNMENT = 64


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


def _tensor(fb, record):
    tensor = record.tensor
    refs = {
        3: fb.vector(tensor.packed_shape),
        4: fb.vector(tensor.logical_shape),
        5: fb.string(record.name),
        **dict.fromkeys((6, 7, 8, 9, 10, 11, 15, 16, 17), fb.empty),
    }
    return fb.table(
        21, refs,
        u8=((0, tensor.dtype_code), (1, tensor.layout_code), (2, record.kind)),
        u32=((12, tensor.size), (13, tensor.offset), (18, record.buffer_index), *record.stride_fields),
    )


def _attribute_table(fb, attributes):
    refs = {slot: fb.string(value) if isinstance(value, str) else fb.vector(value)
            for slot, value in attributes.references}
    return fb.table(attributes.slot_count, refs)


def _graph_nodes(fb, nodes):
    attributes = [_attribute_table(fb, record.attributes) if record.attributes is not None else None
                  for record in nodes]
    tables = []
    for record, attribute_offset in zip(nodes, attributes, strict=True):
        node = record.node
        refs = {
            1: fb.string(node.type),
            2: fb.string(record.name),
            4: fb.vector(node.inputs),
            5: fb.vector(node.outputs),
        }
        for slot, value in record.data_fields:
            if isinstance(value, bytes):
                refs[slot] = fb.blob(value) if value else fb.empty
            else:
                refs[slot] = fb.vector(value)
        if attribute_offset is not None:
            refs[8] = attribute_offset
        tables.append(fb.table(14, refs, u8=record.byte_fields))
    return fb.vector(tables, offsets=True)


def _address_tables(fb, bindings):
    return fb.vector(tuple(fb.table(3, {
        0: fb.string(binding.tensor_name),
        1: fb.pair_vector(binding.command_refs),
        2: fb.pair_vector(binding.node_refs),
    }) for binding in bindings), offsets=True)


def _register_tables(fb, *groups):
    names = {}
    vectors = []
    for group in groups:
        tables = []
        for record in group:
            if record.tensor_name not in names:
                names[record.tensor_name] = fb.string(record.tensor_name)
            entries = tuple(fb.table(len(entry), {}, pairs=tuple(enumerate(entry))) for entry in record.entries)
            tables.append(fb.table(2, {0: names[record.tensor_name], 1: fb.vector(entries, offsets=True)}))
        vectors.append(fb.vector(tables, offsets=True))
    return vectors


def _graph(fb, graph):
    input_registers, kernel_registers = _register_tables(fb, graph.input_registers, graph.kernel_registers)
    quantization = tuple(fb.table(3, {i: fb.vector(values) for i, values in enumerate(entry)})
                         for entry in graph.quantization)
    producers = tuple(fb.table(2, {0: fb.string(name)}, u32=((1, node_index),))
                      for name, node_index in graph.output_producers)
    return fb.table(17, {
        0: fb.vector(tuple(_tensor(fb, tensor) for tensor in graph.tensors), offsets=True),
        1: _graph_nodes(fb, graph.nodes),
        2: fb.vector(graph.inputs),
        3: fb.vector(graph.outputs),
        4: fb.vector(quantization, offsets=True),
        6: fb.empty,
        7: _address_tables(fb, graph.bindings),
        8: input_registers,
        9: kernel_registers,
        10: fb.vector(graph.task_info),
        12: fb.vector(producers, offsets=True),
        **dict.fromkeys((13, 14, 15, 16), fb.empty),
    })


def write_model(model: ModelDescription):
    fb = _Flatbuffer()
    blobs = [fb.table(1, {})]
    for data in model.buffers:
        blobs.append(fb.table(1, {}, refs64=((0, fb.blob(data, FILE_BLOB_ALIGNMENT)),)))
    memory = fb.table(2, {}, u64=((0, model.constant_bytes), (1, model.workspace_bytes)))
    root = fb.table(22, {
        1: fb.string("RKNPU v2"),
        2: fb.vector((_graph(fb, model.graph),), offsets=True),
        3: fb.string(model.io_attributes),
        7: fb.string(f"{SDK_VERSION}(compiler version: {SDK_VERSION} (rk3588-mlir))"),
        8: fb.string(TARGET),
        9: fb.string(PLATFORM),
        11: fb.empty,
        12: fb.string(json.dumps(model.input_io)),
        13: fb.string(json.dumps(model.output_io)),
        14: fb.string("0"),
        16: fb.string("static_shape"),
        19: memory,
        20: fb.vector(blobs, offsets=True),
        **dict.fromkeys((15, 17, 18), fb.empty),
    }, u8=((10, 2),), u32=((0, VERSION), (6, 20500)), refs64=((21, fb.empty),))
    payload = fb.finish(root)
    trailer = json.dumps(model.metadata, separators=(",", ":")).encode()
    header = struct.pack(f"<8sQQ{HEADER_SIZE - 24}x", SIGNATURE, VERSION, len(payload))
    return header + payload + struct.pack("<Q", len(trailer)) + trailer
