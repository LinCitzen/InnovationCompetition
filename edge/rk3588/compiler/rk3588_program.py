"""Assemble RK3588 tasks, command buffers, and references for model export."""

from dataclasses import asdict, dataclass

from .rknn_format import REGISTER, TASK, TASK_FIELDS

# Observed in the RK3588 v6 reference models. The register ID is a uint16.
REGCMD_ALIGNMENT = 128
REGISTER_VALUE_OFFSET = 2


@dataclass(frozen=True)
class DeviceTensor:
    logical_shape: tuple[int, ...]
    packed_shape: tuple[int, ...]
    offset: int
    size: int
    dtype_code: int
    layout_code: int


@dataclass(frozen=True)
class Conv2DAttributes:
    strides: tuple[int, ...]
    pads: tuple[int, ...]


@dataclass(frozen=True)
class GraphNode:
    type: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    conv2d: Conv2DAttributes | None = None


@dataclass(frozen=True)
class ModelGraph:
    nodes: tuple[GraphNode, ...]
    tensors: dict[int, DeviceTensor]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


@dataclass(frozen=True)
class BufferReference:
    tensor_index: int
    offset: int = 0


@dataclass(frozen=True)
class RegisterWrite:
    register: int
    value: int | BufferReference
    target: int


@dataclass(frozen=True)
class TaskProgram:
    op_idx: int
    output_tile: tuple[int, ...]
    enable_mask: int
    int_mask: int
    register_count: int
    writes: tuple[RegisterWrite, ...]


@dataclass(frozen=True)
class ModelProgram:
    graph: ModelGraph
    tasks: tuple[dict[str, int | tuple[int, ...]], ...]
    bindings: tuple[dict[str, int], ...]
    buffers: dict[str, bytes]

    def manifest(self):
        return {
            "nodes": [asdict(node) for node in self.graph.nodes],
            "graph_inputs": self.graph.inputs,
            "graph_outputs": self.graph.outputs,
            "tensors": {index: asdict(tensor) for index, tensor in self.graph.tensors.items()},
            "tasks": self.tasks,
            "address_bindings": self.bindings,
            "buffer_sizes": {name: len(data) for name, data in self.buffers.items()},
        }


def assemble_program(graph, constants, task_programs):
    regcmd = bytearray()
    task_bytes = bytearray()
    records = []
    bindings = []
    for task_index, task in enumerate(task_programs):
        if not 0 <= task.op_idx < len(graph.nodes):
            raise ValueError(f"任务 {task_index} 引用了不存在的图节点 {task.op_idx}")
        if not 0 < task.register_count <= len(task.writes):
            raise ValueError(f"任务 {task_index} 的寄存器数量超出命令范围")
        command_offset = len(regcmd)
        for write in task.writes:
            value = write.value
            if isinstance(value, BufferReference):
                tensor = graph.tensors[value.tensor_index]
                if not 0 <= value.offset < tensor.size:
                    raise ValueError(f"张量 {value.tensor_index} 的地址引用越界")
                bindings.append({
                    "task_index": task_index,
                    "register": write.register,
                    "regcmd_value_offset": len(regcmd) + REGISTER_VALUE_OFFSET,
                    "tensor_index": value.tensor_index,
                    "tensor_offset": value.offset,
                    "buffer_offset": tensor.offset + value.offset,
                })
                value = 0
            regcmd.extend(REGISTER.pack(write.register, value, write.target))
        # regcfg_amount counts register writes before the PC tail.
        fields = (0, task.op_idx, task.enable_mask, task.int_mask, 0x1FFFF, 0,
                  task.register_count, 0, command_offset)
        task_bytes.extend(TASK.pack(*fields))
        records.append({**dict(zip(TASK_FIELDS, fields, strict=True)),
                        "output_tile": task.output_tile})
        regcmd.extend(bytes(-len(regcmd) % REGCMD_ALIGNMENT))

    buffers = {**constants, "task": bytes(task_bytes), "regcmd": bytes(regcmd)}
    return ModelProgram(graph, tuple(records), tuple(bindings), buffers)
