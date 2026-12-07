"""Compare a generated static FP16 RKNN with its Toolkit2 reference."""

import argparse
from pathlib import Path

from ..backend.rknn.format import HEADER_SIZE, RknnModel

# The numbers are FlatBuffers field IDs. A vector type gives its element
# width in bytes, and a list contains one child table type.
LAYOUT = {
    "model": {
        0: "I", 1: "text", 2: ["graph"], 3: "text", 6: "I", 7: "sdk_version",
        8: "text", 9: "text", 10: "B", 11: "text", 12: "text", 13: "text", 14: "text",
        15: 1, 16: "text", 17: 1, 18: 1, 19: "memory", 20: ["blob"], 21: "text64",
    },
    "memory": {0: "Q", 1: "Q"},
    "blob": {0: "blob_length"},
    "graph": {
        0: ["tensor"], 1: ["node"], 2: 4, 3: 4, 4: ["quant"], 6: 1, 7: ["binding"],
        8: ["input_registers"], 9: ["conv_registers"], 10: 4, 12: ["producer"],
        13: 1, 14: 1, 15: 1, 16: 1,
    },
    "tensor": {
        0: "B", 1: "B", 2: "B", 3: 4, 4: 4, 5: "text", 6: 1, 7: "text",
        8: 1, 9: 1, 10: 1, 11: 1, 12: "I", 13: "I", 15: 1, 16: 1, 17: 1,
        18: "I", 19: "I", 20: "I",
    },
    "node": {
        1: "text", 2: "text", 3: "B", 4: 4, 5: 4, 7: "B", 8: "node_attrs",
        9: 1, 10: 4, 11: 4, 12: 4, 13: "B",
    },
    "conv_attrs": {0: "text", 1: 4, 3: 4, 4: 4, 5: 4},
    "max_pool_attrs": {0: "text", 2: 4, 3: 4, 4: 4, 6: 4},
    "quant": {0: 4, 1: 4, 2: 4},
    "binding": {0: "text", 1: 8, 2: 8},
    "producer": {0: "text", 1: "I"},
    "input_registers": {0: "text", 1: ["input_params"]},
    "conv_registers": {0: "text", 1: ["conv_params"]},
    "input_params": dict.fromkeys(range(7), "8s"),
    "conv_params": dict.fromkeys(range(13), "8s"),
}
NODE_ATTRIBUTES = {"Conv": "conv_attrs", "ConvRelu": "conv_attrs", "MaxPool": "max_pool_attrs"}
# These prefixes vary across official builds that have identical tasks and
# graph shapes. The remaining bytes, including command indices, still match.
VOLATILE_PREFIX = {
    "input_params": {2: 8},
    "conv_params": {6: 8, 7: 8, 8: 8, 11: 4, 12: 4},
}


def _present(model, table):
    vtable = table - model._read("<i", table)
    field_count = (model._read("<H", vtable) - 4) // 2
    return {slot for slot in range(field_count) if model._field(table, slot) is not None}


def _value(model, table, slot, encoding):
    if isinstance(encoding, int):
        start, count = model._vector(table, slot, encoding)
        return model.payload[start:start + count * encoding].tobytes()
    if encoding in ("blob_length", "text64"):
        if model._field(table, slot) % 8:
            raise ValueError("RKNN 的 64 位偏移字段未按 8 字节对齐")
        if encoding == "blob_length":
            start, count = model._vector(table, slot, 1, offset_fmt="<Q")
            if (start + HEADER_SIZE) % 64:
                raise ValueError("RKNN 数据缓冲区未按 64 字节对齐")
            return count
        return model._string(table, slot, offset_fmt="<Q")
    if encoding in ("text", "sdk_version"):
        value = model._string(table, slot)
        return value.partition("(")[0] if encoding == "sdk_version" else value
    return model._scalar(table, slot, "<" + encoding)


def _compare_table(actual, reference, at, rt, table_type, path):
    fields = _present(actual, at)
    if fields != _present(reference, rt) or not fields.issubset(LAYOUT[table_type]):
        raise ValueError(f"{path} 的字段集合与官方对照不一致")
    for slot in sorted(fields):
        encoding = LAYOUT[table_type][slot]
        field = f"{path}.{slot}"
        if encoding == "node_attrs":
            op_type = actual._string(at, 1)
            encoding = NODE_ATTRIBUTES.get(op_type)
            if encoding is None:
                raise ValueError(f"{field} 暂无 {op_type} 的属性表定义")
        if isinstance(encoding, list):
            actual_children = tuple(actual._tables(at, slot))
            ref_children = tuple(reference._tables(rt, slot))
            if len(actual_children) != len(ref_children):
                raise ValueError(f"{field} 的表向量长度不一致")
            for i, (a_child, r_child) in enumerate(zip(actual_children, ref_children)):
                _compare_table(actual, reference, a_child, r_child, encoding[0], f"{field}[{i}]")
        elif isinstance(encoding, str) and encoding in LAYOUT:
            _compare_table(actual, reference,
                           actual._follow(actual._field(at, slot)), reference._follow(reference._field(rt, slot)),
                           encoding, field)
        else:
            generated = _value(actual, at, slot, encoding)
            expected = _value(reference, rt, slot, encoding)
            prefix = VOLATILE_PREFIX.get(table_type, {}).get(slot, 0)
            if prefix:
                expected = bytes(prefix) + expected[prefix:]
            if generated != expected:
                raise ValueError(f"{field} 内容不匹配，生成 {generated!r}，期望 {expected!r}")


def compare(actual, reference):
    if actual.metadata != reference.metadata:
        raise ValueError("RKNN 末尾的 JSON 图和接口元数据不一致")
    _compare_table(actual, reference, actual._read("<I", 0), reference._read("<I", 0), "model", "model")
    if actual.buffers.keys() != reference.buffers.keys():
        raise ValueError("RKNN 数据缓冲区集合不匹配")
    for name in actual.buffers:
        generated = actual.buffer(name)
        expected = reference.buffer(name)
        if name.startswith("tempMC11_"):
            expected = expected[:32] + bytes(len(expected) - 32)
        if generated != expected:
            raise ValueError(f"缓冲区 {name} 的内容不匹配")


def main():
    parser = argparse.ArgumentParser(description="对照 RKNN v6 字段、地址绑定和数据段")
    parser.add_argument("generated", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        compare(RknnModel(args.generated.read_bytes()), RknnModel(args.reference.read_bytes()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.generated.name}：图、张量、绑定、设备数据和元数据与官方对照匹配")


if __name__ == "__main__":
    main()
