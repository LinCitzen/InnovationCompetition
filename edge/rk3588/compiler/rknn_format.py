"""Inspect the RKNN v6 fields used by the single-convolution probes and writer."""

import argparse
import json
import struct
from pathlib import Path

HEADER_SIZE = 64
SIGNATURE = b"RKNN\0\0\0\0"
VERSION = 6
REGISTER = struct.Struct("<HIH")
TASK = struct.Struct("<8IQ")
TASK_FIELDS = (
    "flags", "op_idx", "enable_mask", "int_mask", "int_clear", "int_status",
    "regcfg_amount", "regcfg_offset", "regcmd_offset",
)


class RknnModel:
    def __init__(self, data: bytes):
        version, payload_size = struct.unpack_from("<QQ", data, 8)
        if data[:8] != SIGNATURE or version != VERSION:
            raise ValueError("需要版本 6 的明文 RKNN 容器")
        self.data = data
        self.payload_end = HEADER_SIZE + payload_size
        metadata_size, = struct.unpack_from("<Q", data, self.payload_end)
        metadata_start = self.payload_end + 8
        if metadata_start + metadata_size != len(data):
            raise ValueError("RKNN 的 JSON 元数据长度不匹配")
        self.metadata = json.loads(data[metadata_start:])
        self.payload = memoryview(data)[HEADER_SIZE:self.payload_end]
        if self.payload[4:8] != b"RKNN":
            raise ValueError("需要 RKNN FlatBuffers 载荷")

        model = self._read("<I", 0)
        self.format = self._string(model, 1)
        self.compiler = self._string(model, 7)
        self.target = self._string(model, 8)
        self.input_io = json.loads(self._string(model, 12))
        self.output_io = json.loads(self._string(model, 13))
        graphs = list(self._tables(model, 2))
        if len(graphs) != 1:
            raise ValueError("当前只解析单子图 RKNN")
        graph, = graphs
        self.tensors = [self._tensor(table) for table in self._tables(graph, 0)]
        self.nodes = [self._node(table) for table in self._tables(graph, 1)]
        self.graph_inputs = self._ints(graph, 2)
        self.graph_outputs = self._ints(graph, 3)

        # Model slot 20 points to Buffer tables indexed by Tensor.index.
        # Their byte vectors use 64-bit relative offsets.
        self.buffers = {}
        buffers = [self._vector(table, 0, 1, offset_fmt="<Q") for table in self._tables(model, 20)]
        for tensor in self.tensors:
            slot = tensor["buffer_index"]
            if slot:
                start, size = buffers[slot]
                self.buffers[tensor["name"]] = (HEADER_SIZE + start, size)

    def _read(self, fmt, offset):
        if offset < 0:
            raise ValueError("RKNN 的 FlatBuffers 偏移越界")
        return struct.unpack_from(fmt, self.payload, offset)[0]

    def _field(self, table, slot):
        vtable = table - self._read("<i", table)
        entry = 4 + 2 * slot
        if entry >= self._read("<H", vtable):
            return None
        offset = self._read("<H", vtable + entry)
        return table + offset if offset else None

    def _scalar(self, table, slot, fmt="<i"):
        field = self._field(table, slot)
        return self._read(fmt, field) if field is not None else 0

    def _follow(self, offset):
        return offset + self._read("<I", offset)

    def _vector(self, table, slot, element_size, *, offset_fmt="<I"):
        field = self._field(table, slot)
        if field is None:
            return 0, 0
        vector = field + self._read(offset_fmt, field)
        count = self._read("<I", vector)
        start = vector + 4
        if start + count * element_size > len(self.payload):
            raise ValueError("RKNN 的 FlatBuffers 向量越界")
        return start, count

    def _tables(self, table, slot):
        start, count = self._vector(table, slot, 4)
        return (self._follow(start + i * 4) for i in range(count))

    def _ints(self, table, slot):
        start, count = self._vector(table, slot, 4)
        return struct.unpack_from(f"<{count}i", self.payload, start)

    def _string(self, table, slot, *, offset_fmt="<I"):
        start, count = self._vector(table, slot, 1, offset_fmt=offset_fmt)
        return self.payload[start:start + count].tobytes().decode("utf-8")

    def _tensor(self, table):
        return {
            "name": self._string(table, 5),
            "dtype_code": self._scalar(table, 0, "<b"),
            "layout_code": self._scalar(table, 1, "<b"),
            "kind": self._scalar(table, 2, "<b"),
            "packed_shape": self._ints(table, 3),
            "logical_shape": self._ints(table, 4),
            "size": self._scalar(table, 12),
            "offset": self._scalar(table, 13),
            "buffer_index": self._scalar(table, 18),
        }

    def _node(self, table):
        return {
            "type": self._string(table, 1),
            "name": self._string(table, 2),
            "inputs": self._ints(table, 4),
            "outputs": self._ints(table, 5),
        }

    def buffer(self, name):
        offset, size = self.buffers[name]
        return self.data[offset:offset + size]

    def summary(self):
        tasks = [dict(zip(TASK_FIELDS, task)) for task in TASK.iter_unpack(self.buffer("task"))]
        return {
            "target": self.target,
            "format": self.format,
            "compiler": self.compiler,
            "payload_bytes": len(self.payload),
            "runtime_input": self.input_io,
            "runtime_output": self.output_io,
            "tensors": self.tensors,
            "nodes": self.nodes,
            "file_buffers": self.buffers,
            "task_count": len(tasks),
            "tasks": tasks,
        }


def main():
    parser = argparse.ArgumentParser(description="查看 RKNN v6 单图模型的张量与任务")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        model = RknnModel(args.model.read_bytes())
        print(json.dumps(model.summary(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, IndexError, KeyError, struct.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
