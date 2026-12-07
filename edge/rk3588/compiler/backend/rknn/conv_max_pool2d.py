"""Describe a single-core convolution feeding max pooling in one RKNN graph."""

from ..ops.max_pool2d import DESTINATION_ADDRESS, PPU_ENABLE_MASK, PPU_INT_MASK, SOURCE_ADDRESS
from ..program import REGISTER
from .conv2d import WEIGHT_NAME, conv_node, conv_register_tables, conv_tensor_records, describe_conv_storage
from .max_pool2d import pool_node
from .model import GraphDescription
from .static_fp16 import QUANTIZATION_DEFAULTS, address_bindings, boundary_node, command_registers


def describe_conv_max_pool2d(program):
    graph = program.graph
    if (len(graph.nodes) != 4 or graph.inputs != (2,) or graph.outputs != (4,)
            or graph.tensors.keys() != {1, 2, 3, 4}
            or program.buffers.keys() != {WEIGHT_NAME, "task", "regcmd"}):
        raise ValueError("需要单输入、卷积、池化和单输出组成的小图")
    entry, conv, pool, exit_node = graph.nodes
    if (conv.type not in ("Conv", "ConvRelu") or conv.inputs != (2, 1) or conv.outputs != (3,)
            or (pool.type, pool.inputs, pool.outputs) != ("MaxPool", (3,), (4,))
            or (entry.type, entry.inputs, entry.outputs) != ("InputOperator", (), graph.inputs)
            or (exit_node.type, exit_node.inputs, exit_node.outputs) != ("OutputOperator", graph.outputs, ())):
        raise ValueError("池化必须直接读取该图中卷积写出的唯一中间张量")
    weight, image, intermediate, output = (graph.tensors[index] for index in (1, 2, 3, 4))
    if (image.offset != 0 or intermediate.offset != image.size
            or output.offset != intermediate.offset + intermediate.size
            or intermediate.packed_shape != (1, 1, 64, 64, 8) or intermediate.size != 131072):
        raise ValueError("卷积与池化需要连续的特征缓冲区及共享的 NC1HWC2 中间张量")
    if len(program.tasks) != 2:
        raise ValueError("卷积与池化分别需要一条设备任务")
    conv_task, pool_task = program.tasks
    if (conv_task["op_idx"], conv_task["enable_mask"], conv_task["int_mask"]) != (1, 0x0D, 0x300):
        raise ValueError("第一条任务需要对应卷积节点")
    if (pool_task["op_idx"], pool_task["enable_mask"], pool_task["int_mask"]) != (2, PPU_ENABLE_MASK, PPU_INT_MASK):
        raise ValueError("第二条任务需要对应池化节点")
    commands = program.buffers["regcmd"]
    conv_end = conv_task["regcmd_offset"] + conv_task["regcfg_amount"] * REGISTER.size
    expected_tail = (
        (0x10, pool_task["regcmd_offset"], 0x101),
        (0x14, (pool_task["regcfg_amount"] + 1) // 2 + 1, 0x101),
    )
    if tuple(REGISTER.iter_unpack(commands[conv_end:conv_end + 2 * REGISTER.size])) != expected_tail:
        raise ValueError("卷积任务的 PC 尾部必须链接到池化命令")
    if any(binding["tensor_offset"] != 0 for binding in program.bindings):
        raise ValueError("卷积与池化的地址引用需要指向各自张量的起点")
    conv_registers, pool_registers = (
        command_registers(commands, task["regcmd_offset"], task["regcfg_amount"]) for task in program.tasks
    )
    names = {
        1: WEIGHT_NAME, 2: "image",
        3: "/relu/Relu_output_0" if conv.type == "ConvRelu" else "/conv/Conv_output_0",
        4: "pooled",
    }
    input_table, kernel_table = conv_register_tables(names[2], (conv_registers,))
    description = GraphDescription(
        tensors=conv_tensor_records(graph, 2, 1, 4, names),
        nodes=(boundary_node(entry, names[2]), conv_node(conv, image, weight, intermediate, 1),
               pool_node(pool, intermediate, "MaxPool:/pool/MaxPool"), boundary_node(exit_node, names[4])),
        inputs=graph.inputs,
        outputs=graph.outputs,
        quantization=QUANTIZATION_DEFAULTS,
        bindings=address_bindings(
            program, names,
            ({0x1070: 2, 0x1110: 1, 0x4020: 3}, conv_registers),
            ({SOURCE_ADDRESS: 3, DESTINATION_ADDRESS: 4}, pool_registers),
            submit_node=conv_task["op_idx"],
        ),
        input_registers=(input_table,),
        kernel_registers=(kernel_table,),
        task_info=(0, 0, 0, 2, 2),
        output_producers=((names[4], pool_task["op_idx"]),),
    )
    return describe_conv_storage(program, description, commands, 1)
