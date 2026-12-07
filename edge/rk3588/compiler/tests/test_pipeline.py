"""Exercise logical cleanup, task lowering and buffer planning."""

import os
from pathlib import Path
import re
import subprocess
import unittest


DEAD_CONV = """
module attributes {module.weight_file = "fixture.npz"} {
  func.func @main(%input: tensor<1x1x64x64xf32>) -> tensor<1x8x64x64xf32> {
    %image = "top.Input"(%input) : (tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
    %weight = "top.Weight"() : () -> tensor<8x1x3x3xf32> loc("live.weight")
    %unused = "top.Weight"() : () -> tensor<8x1x3x3xf32> loc("unused.weight")
    %dead = "rk.conv2d"(%image, %unused) {
      dilations = [1, 1], do_relu = true, group = 1 : i64, kernel_shape = [3, 3],
      pads = [1, 1, 1, 1], relu_limit = -1.0 : f64, strides = [1, 1]
    } : (tensor<1x1x64x64xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x64x64xf32>
    %live = "rk.conv2d"(%image, %weight) {
      dilations = [1, 1], do_relu = true, group = 1 : i64, kernel_shape = [3, 3],
      pads = [1, 1, 1, 1], relu_limit = -1.0 : f64, strides = [1, 1]
    } : (tensor<1x1x64x64xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x64x64xf32>
    return %live : tensor<1x8x64x64xf32>
  }
}
"""

WORKSTATION = """
module @workstation attributes {module.weight_file = "fixture.npz"} {
  func.func @main(%input: tensor<1x1x64x64xf32>) -> tensor<1x3xf32> {
    %image = "top.Input"(%input) : (tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
    %filter = "top.Weight"() : () -> tensor<8x1x3x3xf32> loc("conv.weight")
    %conv = "rk.conv2d"(%image, %filter) {
      dilations = [1, 1], do_relu = true, group = 1 : i64, kernel_shape = [3, 3],
      pads = [1, 1, 1, 1], relu_limit = -1.0 : f64, strides = [1, 1]
    } : (tensor<1x1x64x64xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x64x64xf32>
    %pool = "rk.max_pool2d"(%conv) {kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      strides = [2, 2]} : (tensor<1x8x64x64xf32>) -> tensor<1x8x32x32xf32>
    %flat = "rk.flatten"(%pool) {axis = 1 : i64} :
      (tensor<1x8x32x32xf32>) -> tensor<1x8192xf32>
    %weight = "top.Weight"() : () -> tensor<8192x3xf32> loc("classifier.weight")
    %bias = "top.Weight"() : () -> tensor<3xf32> loc("classifier.bias")
    %scores = "rk.matmul"(%flat, %weight, %bias) :
      (tensor<1x8192xf32>, tensor<8192x3xf32>, tensor<3xf32>) -> tensor<1x3xf32>
    return %scores : tensor<1x3xf32>
  }
}
"""

MATMUL = """
module attributes {module.weight_file = "fixture.npz"} {
  func.func @main(%input: tensor<1x8192xf32>) -> tensor<1x3xf32> {
    %features = "top.Input"(%input) : (tensor<1x8192xf32>) -> tensor<1x8192xf32>
    %weight = "top.Weight"() : () -> tensor<8192x3xf32> loc("classifier.weight")
    %bias = "top.Weight"() : () -> tensor<3xf32> loc("classifier.bias")
    %scores = "rk.matmul"(%features, %weight, %bias) :
      (tensor<1x8192xf32>, tensor<8192x3xf32>, tensor<3xf32>) -> tensor<1x3xf32>
    return %scores : tensor<1x3xf32>
  }
}
"""

FANOUT = """
module @fanout {
  func.func @main(%arg: tensor<1x8x64x64xf32>) -> tensor<1x8x16x16xf32>
      attributes {rk.model_profile = "test_pool_fanout"} {
    %input = "top.Input"(%arg) : (tensor<1x8x64x64xf32>) -> tensor<1x8x64x64xf32>
    %image = "rk.buffer"(%input) {id = 1 : i64, layout = "nc1hwc2",
      logical_shape = [1, 8, 64, 64], packed_shape = [1, 1, 64, 64, 8],
      offset = 0 : i64, storage_type = f16} : (tensor<1x8x64x64xf32>) -> memref<65536xi8>
    %shared = "rk.buffer"() {id = 2 : i64, layout = "nc1hwc2",
      logical_shape = [1, 8, 32, 32], packed_shape = [1, 1, 32, 32, 8],
      offset = 65536 : i64, storage_type = f16} : () -> memref<16384xi8>
    %left = "rk.buffer"() {id = 3 : i64, layout = "nc1hwc2",
      logical_shape = [1, 8, 16, 16], packed_shape = [1, 1, 16, 16, 8],
      offset = 81920 : i64, storage_type = f16} : () -> memref<4096xi8>
    %independent = "rk.buffer"() {id = 4 : i64, layout = "nc1hwc2",
      logical_shape = [1, 8, 32, 32], packed_shape = [1, 1, 32, 32, 8],
      offset = 86016 : i64, storage_type = f16} : () -> memref<16384xi8>
    %right = "rk.buffer"() {id = 5 : i64, layout = "nc1hwc2",
      logical_shape = [1, 8, 16, 16], packed_shape = [1, 1, 16, 16, 8],
      offset = 102400 : i64, storage_type = f16} : () -> memref<4096xi8>
    "rk.model_node"(%image) {input_count = 0 : i64, kind = "InputOperator"} : (memref<65536xi8>) -> ()
    "rk.model_node"(%image, %shared) {input_count = 1 : i64, kind = "MaxPool"} : (memref<65536xi8>, memref<16384xi8>) -> ()
    "rk.model_node"(%shared, %left) {input_count = 1 : i64, kind = "MaxPool"} : (memref<16384xi8>, memref<4096xi8>) -> ()
    "rk.model_node"(%image, %independent) {input_count = 1 : i64, kind = "MaxPool"} : (memref<65536xi8>, memref<16384xi8>) -> ()
    "rk.model_node"(%shared, %right) {input_count = 1 : i64, kind = "MaxPool"} : (memref<16384xi8>, memref<4096xi8>) -> ()
    "rk.model_node"(%right) {input_count = 1 : i64, kind = "OutputOperator"} : (memref<4096xi8>) -> ()
    "rk.task_max_pool2d"(%image, %shared) {chain_to_next = true,
      kernel_shape = [2, 2], node = 1 : i64, pads = [0, 0, 0, 0], strides = [2, 2],
      tile = [0, 0, 32, 32]} : (memref<65536xi8>, memref<16384xi8>) -> ()
    "rk.task_max_pool2d"(%shared, %left) {chain_to_next = true,
      kernel_shape = [2, 2], node = 2 : i64, pads = [0, 0, 0, 0], strides = [2, 2],
      tile = [0, 0, 16, 16]} : (memref<16384xi8>, memref<4096xi8>) -> ()
    "rk.task_max_pool2d"(%image, %independent) {chain_to_next = true,
      kernel_shape = [2, 2], node = 3 : i64, pads = [0, 0, 0, 0], strides = [2, 2],
      tile = [0, 0, 32, 32]} : (memref<65536xi8>, memref<16384xi8>) -> ()
    "rk.task_max_pool2d"(%shared, %right) {
      kernel_shape = [2, 2], node = 4 : i64, pads = [0, 0, 0, 0], strides = [2, 2],
      tile = [0, 0, 16, 16]} : (memref<16384xi8>, memref<4096xi8>) -> ()
    %result = "rk.result"(%right) : (memref<4096xi8>) -> tensor<1x8x16x16xf32>
    return %result : tensor<1x8x16x16xf32>
  }
}
"""


def buffers(ir):
    return {
        int(re.search(r"\bid = (\d+) : i64", line).group(1)): line
        for line in ir.splitlines() if '"rk.buffer"' in line
    }


def offset(buffer):
    return int(re.search(r"\boffset = (\d+) : i64", buffer).group(1))


def workspace_bytes(ir):
    return max(
        offset(buffer) + int(re.search(r" -> memref<(\d+)xi8>", buffer).group(1))
        for buffer in buffers(ir).values() if "blob = " not in buffer
    )


def without_offsets(ir):
    return "\n".join(
        re.sub(r"\boffset = \d+ : i64", "offset = 0 : i64", line)
        if '"rk.buffer"' in line else line
        for line in ir.splitlines()
    )


class PassPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rk_opt = Path(os.environ.get("RK_OPT", "local/rk-opt-build-gcc/rk-opt"))
        if not rk_opt.is_file():
            raise unittest.SkipTest("Build rk-opt or set RK_OPT to its path")
        cls.rk_opt = rk_opt.resolve()

    def run_rk_opt(self, ir, *passes):
        return subprocess.run(
            [self.rk_opt, "--allow-unregistered-dialect", "--mlir-print-debuginfo",
             *passes],
            input=ir, text=True, capture_output=True,
        )

    def lower_workstation(self):
        result = self.run_rk_opt(
            WORKSTATION, "--pass-pipeline=builtin.module(rk-lower-to-tasks)",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_dead_convolution_and_unused_weight_allow_task_lowering(self):
        result = self.run_rk_opt(
            DEAD_CONV,
            "--pass-pipeline=builtin.module(rk-lower-to-tasks{optimize-logical=true})",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('"rk.task_conv2d"'), 1)
        self.assertIn('weight_key = "live.weight"', result.stdout)
        self.assertNotIn('weight_key = "unused.weight"', result.stdout)

    def test_workstation_planning_compacts_workspace_and_preserves_task_ir(self):
        baseline = self.lower_workstation()
        result = self.run_rk_opt(baseline, "--rk-plan-buffers")
        self.assertEqual(result.returncode, 0, result.stderr)
        planned = result.stdout
        result = self.run_rk_opt(planned, "--rk-verify-task-plan")
        self.assertEqual(result.returncode, 0, result.stderr)

        self.assertLessEqual(
            workspace_bytes(planned), workspace_bytes(baseline) - 32 * 1024,
        )
        self.assertEqual(without_offsets(planned), without_offsets(baseline))
        planned_buffers = buffers(planned)
        for buffer_id, buffer in buffers(baseline).items():
            if "blob = " in buffer or buffer_id == 7:  # graph input
                self.assertEqual(planned_buffers[buffer_id], buffer)

        result = self.run_rk_opt(planned, "--rk-plan-buffers")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, planned)
        result = self.run_rk_opt(
            WORKSTATION,
            "--pass-pipeline=builtin.module(rk-lower-to-tasks{reuse-buffers=true})",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, planned)

    def test_task_plan_verifier_rejects_cross_operation_overlaps(self):
        baseline = self.lower_workstation()
        result = self.run_rk_opt(baseline, "--rk-verify-task-plan")
        self.assertEqual(result.returncode, 0, result.stderr)
        original = buffers(baseline)
        for owner, intruder in ((7, 11), (14, 15)):
            # Flatten cannot overwrite the graph input. The final CPU Reshape
            # auxiliary buffer cannot overlap the classifier scores it reads.
            with self.subTest(owner=owner, intruder=intruder):
                line = original[intruder]
                changed = re.sub(
                    r"\boffset = \d+ : i64", f"offset = {offset(original[owner])} : i64", line,
                )
                self.assertNotEqual(changed, line)
                corrupted = baseline.replace(line, changed)
                local = self.run_rk_opt(corrupted)
                self.assertEqual(local.returncode, 0, local.stderr)
                result = self.run_rk_opt(corrupted, "--rk-verify-task-plan")
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("overlap", result.stderr.lower())

    def test_compact_workstation_reaches_pooling_peak(self):
        baseline = self.lower_workstation()
        result = self.run_rk_opt(
            WORKSTATION,
            "--pass-pipeline=builtin.module(rk-lower-to-tasks{compact-workspace=true})",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        compact = result.stdout
        self.assertEqual(workspace_bytes(compact), 155648)
        self.assertEqual(without_offsets(compact), without_offsets(baseline))
        compact_buffers = buffers(compact)
        for buffer_id in range(1, 10):
            self.assertEqual(compact_buffers[buffer_id], buffers(baseline)[buffer_id])
        verified = self.run_rk_opt(
            compact, "--rk-plan-buffers=compact=true",
            "--rk-verify-task-plan=compact=true",
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertEqual(verified.stdout, compact)
        old_policy = self.run_rk_opt(compact, "--rk-verify-task-plan")
        self.assertNotEqual(old_policy.returncode, 0, old_policy.stdout)
        self.assertIn("overlap", old_policy.stderr.lower())

        unverified_profile = compact.replace(
            'rk.model_profile = "workstation"', 'rk.model_profile = "unknown_runtime"',
        )
        unproven = self.run_rk_opt(unverified_profile, "--rk-verify-task-plan=compact=true")
        self.assertNotEqual(unproven.returncode, 0, unproven.stdout)
        self.assertIn("overlap", unproven.stderr.lower())

        aux = compact_buffers[10]
        overlapping = re.sub(r"\boffset = \d+ : i64", "offset = 139264 : i64", aux)
        invalid = self.run_rk_opt(
            compact.replace(aux, overlapping), "--rk-verify-task-plan=compact=true",
        )
        self.assertNotEqual(invalid.returncode, 0, invalid.stdout)
        self.assertIn("overlap", invalid.stderr.lower())

    def test_workstation_pooling_waits_for_both_convolution_tiles(self):
        result = self.run_rk_opt(
            WORKSTATION,
            "--pass-pipeline=builtin.module(rk-lower-to-tasks{conv-tile-height=32})",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        tiled = result.stdout
        self.assertEqual(tiled.count('"rk.task_conv2d"'), 3)
        self.assertEqual(workspace_bytes(tiled), workspace_bytes(self.lower_workstation()))
        lines = tiled.splitlines()
        last_tile, = (i for i, line in enumerate(lines) if "input_tile = [31," in line)
        self.assertIn('"rk.task_max_pool2d"', lines[last_tile + 1])
        lines[last_tile], lines[last_tile + 1] = lines[last_tile + 1], lines[last_tile]
        invalid = self.run_rk_opt("\n".join(lines), "--lower-device-to-tasks")
        self.assertNotEqual(invalid.returncode, 0, invalid.stdout)

        incomplete = "\n".join(line for line in tiled.splitlines() if "input_tile = [31," not in line)
        partial = self.run_rk_opt(incomplete, "--rk-verify-task-plan=compact=true")
        self.assertNotEqual(partial.returncode, 0, partial.stdout)

    def test_standalone_matmul_accepts_legacy_input_alias(self):
        baseline = self.run_rk_opt(MATMUL, "--pass-pipeline=builtin.module(rk-lower-to-tasks)")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        layout = buffers(baseline.stdout)
        self.assertEqual(offset(layout[5]), offset(layout[8]))
        verified = self.run_rk_opt(baseline.stdout, "--rk-verify-task-plan")
        self.assertEqual(verified.returncode, 0, verified.stderr)

        planned = self.run_rk_opt(
            baseline.stdout, "--rk-plan-buffers=compact=true", "--rk-verify-task-plan=compact=true",
        )
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertEqual(without_offsets(planned.stdout), without_offsets(baseline.stdout))
        self.assertLessEqual(workspace_bytes(planned.stdout), workspace_bytes(baseline.stdout))

    def test_planning_composes_with_tiling_and_classifier_fusion(self):
        for option in ("conv-tile-height=32", "fuse-classifier-view=true"):
            with self.subTest(option=option):
                baseline = self.run_rk_opt(
                    WORKSTATION, f"--pass-pipeline=builtin.module(rk-lower-to-tasks{{{option}}})",
                )
                self.assertEqual(baseline.returncode, 0, baseline.stderr)
                planned = self.run_rk_opt(
                    WORKSTATION,
                    f"--pass-pipeline=builtin.module(rk-lower-to-tasks{{{option} compact-workspace=true}})",
                )
                self.assertEqual(planned.returncode, 0, planned.stderr)
                self.assertEqual(without_offsets(planned.stdout), without_offsets(baseline.stdout))
                self.assertLess(workspace_bytes(planned.stdout), workspace_bytes(baseline.stdout))

    def test_unknown_profile_with_fanout_reuses_dead_feature_slots(self):
        baseline = self.run_rk_opt(FANOUT)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        planned = self.run_rk_opt(FANOUT, "--rk-plan-buffers", "--rk-verify-task-plan")
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertEqual(without_offsets(planned.stdout), without_offsets(baseline.stdout))
        self.assertLess(workspace_bytes(planned.stdout), workspace_bytes(baseline.stdout))
        layout = buffers(planned.stdout)
        # Both consumers read buffer 2. Buffer 4 is written between them.
        self.assertNotEqual(offset(layout[2]), offset(layout[4]))

        aliased = FANOUT.replace("offset = 86016", "offset = 65536")
        self.assertEqual(self.run_rk_opt(aliased).returncode, 0)
        invalid = self.run_rk_opt(aliased, "--rk-verify-task-plan")
        self.assertNotEqual(invalid.returncode, 0, invalid.stdout)
        self.assertIn("overlap", invalid.stderr.lower())

    def test_task_plan_rejects_read_before_producer_and_broken_chain(self):
        baseline = self.run_rk_opt(FANOUT)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        lines = baseline.stdout.splitlines()
        nodes = [i for i, line in enumerate(lines) if '"rk.model_node"' in line]
        tasks = [i for i, line in enumerate(lines) if '"rk.task_max_pool2d"' in line]
        lines[nodes[1]], lines[nodes[2]] = lines[nodes[2]], lines[nodes[1]]
        start, read = tasks[:2]
        lines[start], lines[read] = (
            lines[read].replace("node = 2", "node = 1"),
            lines[start].replace("node = 1", "node = 2"),
        )
        early_read = "\n".join(lines)
        self.assertEqual(self.run_rk_opt(early_read).returncode, 0)
        invalid = self.run_rk_opt(early_read, "--rk-verify-task-plan")
        self.assertNotEqual(invalid.returncode, 0, invalid.stdout)
        self.assertRegex(invalid.stderr.lower(), r"read|produc")

        detached = FANOUT.replace("chain_to_next = true,", "", 1)
        self.assertEqual(self.run_rk_opt(detached).returncode, 0)
        invalid = self.run_rk_opt(detached, "--rk-verify-task-plan")
        self.assertNotEqual(invalid.returncode, 0, invalid.stdout)
        self.assertIn("chain", invalid.stderr.lower())
