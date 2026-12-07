from dataclasses import replace
import unittest

from edge.rk3588.compiler.backend.program import (
    REGISTER,
    TASK,
    BufferReference,
    DeviceTensor,
    GraphNode,
    ModelGraph,
    RegisterWrite,
    TaskProgram,
    assemble_program,
    single_core_tail,
)


class ProgramAssemblyTest(unittest.TestCase):
    def setUp(self):
        output = DeviceTensor((1, 8, 64, 64), (1, 2, 64, 64, 8), 8192, 131072, 10, 64)
        self.graph = ModelGraph(
            nodes=(GraphNode("Conv", (), (3,)),),
            tensors={3: output},
            inputs=(),
            outputs=(3,),
        )

    def task(self, origin, offset):
        # Synthetic command fragments exercise placement without running hardware.
        return TaskProgram(
            op_idx=0,
            output_tile=(origin, 0, 32, 64),
            enable_mask=0x0D,
            int_mask=0x300,
            register_count=2,
            writes=(
                RegisterWrite(0x3014, 0x001F003F, 0x0801),
                RegisterWrite(0x4020, BufferReference(3, offset), 0x1001),
            ),
        )

    def test_assemble_offsets_and_bindings(self):
        program = assemble_program(self.graph, {}, (self.task(0, 0), self.task(32, 4096)))
        task_records = list(TASK.iter_unpack(program.buffers["task"]))
        self.assertEqual([record[-1] for record in task_records], [0, 128])
        self.assertEqual([record[6] for record in task_records], [2, 2])
        for offset in (0, 128):
            self.assertEqual(REGISTER.unpack_from(program.buffers["regcmd"], offset + 8),
                             (0x4020, 0, 0x1001))
        self.assertEqual([binding["regcmd_value_offset"] for binding in program.bindings], [10, 138])
        self.assertEqual([binding["tensor_index"] for binding in program.bindings], [3, 3])
        self.assertEqual([binding["buffer_offset"] for binding in program.bindings], [8192, 12288])

    def test_reject_out_of_bounds_binding(self):
        with self.assertRaisesRegex(ValueError, "地址引用越界"):
            assemble_program(self.graph, {}, (self.task(0, 131072),))

    def test_linked_task_points_to_the_next_aligned_command_offset(self):
        first = self.task(0, 0)
        first = replace(first, writes=first.writes + single_core_tail(first.enable_mask),
                        chain_to_next=True)
        second = self.task(32, 4096)
        second = replace(second, register_count=3, writes=second.writes + (RegisterWrite(0, 0, 0),))
        program = assemble_program(self.graph, {}, (first, second))
        commands = program.buffers["regcmd"]
        self.assertEqual(REGISTER.unpack_from(commands, 16), (0x10, 128, 0x101))
        self.assertEqual(REGISTER.unpack_from(commands, 24), (0x14, 3, 0x101))
        self.assertEqual(program.tasks[1]["regcmd_offset"], 128)
        self.assertEqual(len(commands), 192)


if __name__ == "__main__":
    unittest.main()
