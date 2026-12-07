"""Data needed to serialize the RKNN v6 tables used by the backend."""

from dataclasses import dataclass

from ..program import DeviceTensor, GraphNode

TARGET = "rk3588"
PLATFORM = "ONNX"
SDK_VERSION = "2.5.0"

UIntVector = tuple[int, ...]
UIntPair = tuple[int, int]


@dataclass(frozen=True)
class TensorRecord:
    name: str
    kind: int
    tensor: DeviceTensor = DeviceTensor((), (), 0, 0, 0, 0)
    buffer_index: int = 0
    stride_fields: tuple[UIntPair, ...] = ()


@dataclass(frozen=True)
class AttributeTable:
    """An operator attribute subtable with strings and integer vectors."""

    slot_count: int
    references: tuple[tuple[int, str | UIntVector], ...]


@dataclass(frozen=True)
class NodeRecord:
    node: GraphNode
    name: str
    attributes: AttributeTable | None = None
    data_fields: tuple[tuple[int, UIntVector | bytes], ...] = ()
    byte_fields: tuple[UIntPair, ...] = ()


@dataclass(frozen=True)
class AddressBinding:
    tensor_name: str
    command_refs: tuple[UIntPair, ...]
    node_refs: tuple[UIntPair, ...]


@dataclass(frozen=True)
class RegisterTable:
    tensor_name: str
    entries: tuple[tuple[UIntPair, ...], ...]


@dataclass(frozen=True)
class GraphDescription:
    tensors: tuple[TensorRecord, ...]
    nodes: tuple[NodeRecord, ...]
    inputs: UIntVector
    outputs: UIntVector
    quantization: tuple[tuple[UIntVector, UIntVector, UIntVector], ...]
    bindings: tuple[AddressBinding, ...]
    input_registers: tuple[RegisterTable, ...]
    kernel_registers: tuple[RegisterTable, ...]
    task_info: UIntVector
    output_producers: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class ModelDescription:
    graph: GraphDescription
    buffers: tuple[bytes, ...]
    constant_bytes: int
    workspace_bytes: int
    io_attributes: str
    input_io: dict[str, dict[str, str]]
    output_io: dict[str, dict[str, str]]
    metadata: dict[str, object]
