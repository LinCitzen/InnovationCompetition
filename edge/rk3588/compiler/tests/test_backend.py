"""Check common task emission and RKNN writing with synthetic data."""

from dataclasses import replace
import unittest

import numpy as np

from ..backend.codegen import TaskEncoding, emit_task_plan
from ..backend.ops.conv2d import Conv2DAttributes
from ..backend.program import REGISTER, DeviceTensor, GraphNode, ModelGraph, RegisterWrite, TaskProgram
from ..backend.rknn.conv2d import describe_conv2d
from ..backend.rknn.format import RknnModel
from ..backend.rknn.model import AttributeTable, GraphDescription, ModelDescription, NodeRecord, TensorRecord
from ..backend.rknn.writer import write_model
from ..backend.task_ir import Task, TaskPlan, _pack_matmul_pool_filter


class TaskInterfaceTest(unittest.TestCase):
    def setUp(self):
        # These records exercise the interfaces and are never submitted to an NPU.
        self.nodes = (
            GraphNode("InputOperator", (), (1,)),
            GraphNode("TestFirst", (1,), (2,), {"test": {"size": 1}}),
            GraphNode("TestSecond", (2,), (3,)),
            GraphNode("OutputOperator", (3,), ()),
        )
        self.tensors = {i: DeviceTensor((1,), (1,), 2 * (i - 1), 2, 10, 64) for i in (1, 2, 3)}
        self.plan = TaskPlan(
            "test", ModelGraph(self.nodes, self.tensors, (1,), (3,)), {}, frozenset(),
            (Task("rk.task_test_first", 1, (1, 2), {}), Task("rk.task_test_second", 2, (2, 3), {})),
        )
        self.emitted = []

        def emit(task, tensors):
            self.assertIs(tensors, self.tensors)
            self.emitted.append(task.kind)
            return TaskProgram(task.node, (0, 0, 1, 1), 1, 0, 1, (RegisterWrite(0, 0, 0),))

        self.encoders = {task.kind: TaskEncoding(1, emit) for task in self.plan.tasks}

    def test_registered_tasks_use_common_assembly_and_writer(self):
        program = emit_task_plan(self.plan, self.encoders)
        self.assertEqual(self.emitted, [task.kind for task in self.plan.tasks])
        self.assertEqual(program.manifest()["nodes"][1]["test"], {"size": 1})
        commands = DeviceTensor((), (), 0, 0, 13, 0)
        description = ModelDescription(
            graph=GraphDescription(
                tensors=(
                    TensorRecord("", 0),
                    TensorRecord("input", 1, self.tensors[1]),
                    TensorRecord("intermediate", 0, self.tensors[2]),
                    TensorRecord("output", 2, self.tensors[3]),
                    TensorRecord("regcmd", 9, commands, buffer_index=1),
                    TensorRecord("task", 10, commands, buffer_index=2),
                ),
                nodes=(
                    NodeRecord(self.nodes[0], "input"),
                    NodeRecord(self.nodes[1], "first", AttributeTable(2, ((0, "test"), (1, (1,))))),
                    NodeRecord(self.nodes[2], "second"),
                    NodeRecord(self.nodes[3], "output"),
                ),
                inputs=program.graph.inputs, outputs=program.graph.outputs,
                quantization=(), bindings=(), input_registers=(), kernel_registers=(),
                task_info=(0, 0, 0, 1, len(program.tasks)), output_producers=(("output", 2),),
            ),
            buffers=(program.buffers["regcmd"], program.buffers["task"]),
            constant_bytes=0, workspace_bytes=6, io_attributes="{}",
            input_io={}, output_io={}, metadata={"test_fixture": True},
        )
        decoded = RknnModel(write_model(description))
        self.assertEqual([entry["type"] for entry in decoded.nodes], [node.type for node in self.nodes])
        self.assertEqual(decoded.summary()["task_count"], 2)
        self.assertEqual(decoded.buffer("regcmd"), program.buffers["regcmd"])
        self.assertEqual(decoded.buffer("task"), program.buffers["task"])

    def test_unknown_task_is_rejected(self):
        task = replace(self.plan.tasks[0], kind="rk.task_unknown")
        with self.assertRaisesRegex(ValueError, "未注册任务发射规则 rk.task_unknown"):
            emit_task_plan(replace(self.plan, tasks=(task,)), self.encoders)

    def test_task_cannot_read_a_buffer_before_its_producer(self):
        with self.assertRaisesRegex(ValueError, "读取了尚未就绪的缓冲区"):
            emit_task_plan(replace(self.plan, tasks=self.plan.tasks[1:]), self.encoders)


class TiledConvolutionTest(unittest.TestCase):
    def test_two_tiles_share_one_node_and_keep_their_output_offsets(self):
        tensors = {
            1: DeviceTensor((8, 1, 3, 3), (1, 1, 3, 3, 8, 8), 0, 1152, 10, 65),
            2: DeviceTensor((1, 1, 64, 64), (1, 1, 64, 64, 1), 0, 8192, 10, 64),
            3: DeviceTensor((1, 8, 64, 64), (1, 2, 64, 64, 8), 8192, 131072, 10, 64),
        }
        attributes = Conv2DAttributes((1, 1), (1, 1, 1, 1))
        nodes = (
            GraphNode("InputOperator", (), (2,)),
            GraphNode("ConvRelu", (2, 1), (3,), {"conv2d": attributes}),
            GraphNode("OutputOperator", (3,), ()),
        )
        tasks = tuple(
            Task("rk.task_conv2d", 1, (2, 1, 3), {
                "input_hw": (33, 64), "input_tile": (input_row, 0, 33, 64),
                "tile": (output_row, 0, 32, 64), "pads": pads, "strides": (1, 1),
                "do_relu": True, "input_mode": "single_channel",
            })
            for input_row, output_row, pads in ((0, 0, (1, 1, 0, 1)), (31, 32, (0, 1, 1, 1)))
        )
        plan = TaskPlan("conv2d", ModelGraph(nodes, tensors, (2,), (3,)),
                        {"conv.weight": bytes(1152)}, frozenset({1}), tasks)
        description = describe_conv2d(emit_task_plan(plan))
        self.assertEqual(description.graph.task_info, (0, 0, 0, 2, 2))
        bindings = {binding.tensor_name: binding for binding in description.graph.bindings}
        self.assertEqual(bindings["image"].command_refs, ((0, 25), (3968, 137)))
        self.assertEqual(bindings["/relu/Relu_output_0"].command_refs, ((0, 61), (32768, 173)))
        self.assertEqual(bindings["/relu/Relu_output_0"].node_refs, ((1, 0), (1, 0)))
        decoded = RknnModel(write_model(description))
        self.assertEqual([task["regcmd_offset"] for task in decoded.summary()["tasks"]], [0, 896])
        commands = decoded.buffer("regcmd")
        self.assertEqual(REGISTER.unpack_from(commands, 864), (0x10, 896, 0x101))
        self.assertEqual(REGISTER.unpack_from(commands, 8 * 173), (0x4020, 32768, 0x1001))


class ClassifierPoolViewTest(unittest.TestCase):
    def test_every_weight_follows_its_pooled_element(self):
        tensor = DeviceTensor((3, 64, 8, 16), (1, 2, 8, 16, 3, 32), 0, 49152, 10, 65)
        # Assign every weight a distinct finite FP16 bit pattern.
        weights = np.arange(8192 * 3, dtype="<u2").reshape(8192, 3)
        packed = _pack_matmul_pool_filter(weights.view("<f2"), tensor)
        filters = np.frombuffer(packed, dtype="<u2").reshape(2, 8, 16, 3, 32)
        for channel in range(64):
            group, pool_channel = divmod(channel, 8)
            for row in range(8):
                for column in range(16):
                    pool_position = group * 128 + row * 16 + column
                    flatten_index = pool_channel * 1024 + pool_position
                    np.testing.assert_array_equal(
                        filters[channel // 32, row, column, :, channel % 32],
                        weights[flatten_index],
                    )


if __name__ == "__main__":
    unittest.main()
