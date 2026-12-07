"""Assemble RK3588 tasks, command buffers, and references for model export."""

from dataclasses import asdict, dataclass, field
import struct

# RK3588 device record encoding. The register ID is a uint16.
REGISTER = struct.Struct("<HIH")
TASK = struct.Struct("<8IQ")
TASK_FIELDS = (
    "flags", "op_idx", "enable_mask", "int_mask", "int_clear", "int_status",
    "regcfg_amount", "regcfg_offset", "regcmd_offset",
)
REGCMD_ALIGNMENT = 128
REGCMD_BLOB_ALIGNMENT = 64
REGISTER_VALUE_OFFSET = 2
FP16 = 10
FEATURE_LAYOUT = 64   # NC1HWC2


@dataclass(frozen=True)
class DeviceTensor:
    logical_shape: tuple[int, ...]
    packed_shape: tuple[int, ...]
    offset: int
    size: int
    dtype_code: int
    layout_code: int


@dataclass(frozen=True)
class GraphNode:
    type: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    attributes: dict[str, object] = field(default_factory=dict)

    def manifest(self):
        # Keep operator attributes at the same level in program.json.
        fields = asdict(self)
        attributes = fields.pop("attributes")
        return {**fields, **attributes}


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
    chain_to_next: bool = False


@dataclass(frozen=True)
class ModelProgram:
    graph: ModelGraph
    tasks: tuple[dict[str, int | tuple[int, ...]], ...]
    bindings: tuple[dict[str, int], ...]
    buffers: dict[str, bytes]

    def manifest(self):
        return {
            "nodes": [node.manifest() for node in self.graph.nodes],
            "graph_inputs": self.graph.inputs,
            "graph_outputs": self.graph.outputs,
            "tensors": {index: asdict(tensor) for index, tensor in self.graph.tensors.items()},
            "tasks": self.tasks,
            "address_bindings": self.bindings,
            "buffer_sizes": {name: len(data) for name, data in self.buffers.items()},
        }


def single_core_tail(enable_mask):
    """Encode the PC records that follow a single-core task's register writes."""
    return (
        RegisterWrite(0, 0, 0),
        RegisterWrite(0x14, 0, 0x101),
        RegisterWrite(0, 0, 0x41),
        RegisterWrite(0x08, enable_mask, 0x81),
    )


def assemble_program(graph, constants, task_programs):
    task_programs = tuple(task_programs)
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
        writes = task.writes
        if task.chain_to_next:
            if (task_index + 1 == len(task_programs)
                    or writes[task.register_count:] != single_core_tail(task.enable_mask)):
                raise ValueError(f"任务 {task_index} 需要有效的 PC 尾部和后续任务")
            end = command_offset + len(writes) * REGISTER.size
            next_offset = end + (-end % REGCMD_ALIGNMENT)
            next_registers = task_programs[task_index + 1].register_count
            # The PC amount rounds register records to pairs and adds one control unit.
            writes = (
                *writes[:task.register_count],
                RegisterWrite(0x10, next_offset, 0x101),
                RegisterWrite(0x14, (next_registers + 1) // 2 + 1, 0x101),
                *writes[-2:],
            )
        for write in writes:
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
        # Task starts are 128-byte aligned. The final blob ends on a 64-byte boundary.
        alignment = REGCMD_BLOB_ALIGNMENT if task_index + 1 == len(task_programs) else REGCMD_ALIGNMENT
        regcmd.extend(bytes(-len(regcmd) % alignment))

    buffers = {**constants, "task": bytes(task_bytes), "regcmd": bytes(regcmd)}
    return ModelProgram(graph, tuple(records), tuple(bindings), buffers)
