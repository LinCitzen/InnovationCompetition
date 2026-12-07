"""Check a height-tiled convolution plan against saved PyTorch outputs."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from ..backend.device_ir import device_function, load_weight, read_int_array, run_rk_opt
from .conv2d import check


def read_plan(path, rk_opt):
    text = run_rk_opt(path, rk_opt, "--lower-device-to-tasks")
    with device_function(text) as (module, _, operations):
        from mlir import ir

        tasks = [op for op in operations if op.operation.name == "rk.task_conv2d"]
        if len(tasks) < 2 or any("input_tile" not in task.attributes for task in tasks):
            raise ValueError("需要含多个高度分块的卷积任务 IR")
        first = tasks[0]
        source, constant, destination = [ir.OpResult(value).owner for value in first.operands]
        weight_file = ir.StringAttr(module.operation.attributes["module.weight_file"]).value
        weight_key = ir.StringAttr(constant.attributes["weight_key"]).value
        weight = load_weight(path.parent / weight_file, weight_key)
        if weight.shape != read_int_array(constant.attributes["logical_shape"]):
            raise ValueError("权重形状与任务计划不一致")
        input_shape = read_int_array(source.attributes["logical_shape"])
        output_shape = read_int_array(destination.attributes["logical_shape"])
        strides = read_int_array(first.attributes["strides"])
        relu = ir.BoolAttr(first.attributes["do_relu"]).value
        tiles = [
            tuple(read_int_array(task.attributes[name]) for name in ("input_tile", "tile", "pads"))
            for task in tasks
        ]
        return input_shape, output_shape, weight, strides, relu, tiles


def evaluate_tile(image, weight, input_tile, pads, strides):
    row, column, height, width = input_tile
    top, left, bottom, right = pads
    cropped = image[:, :, row:row + height, column:column + width]
    padded = np.pad(cropped, ((0, 0), (0, 0), (top, bottom), (left, right)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[-2:], axis=(2, 3))
    windows = windows[:, :, ::strides[0], ::strides[1]]
    return np.einsum("nchwkl,ockl->nohw", windows, weight)


def check_tiles(path, rk_opt, cases, atol):
    input_shape, output_shape, weight, strides, relu, tiles = read_plan(path, rk_opt)
    manifest = json.loads((cases / "manifest.json").read_text())
    with TemporaryDirectory(prefix="rk-conv-tiles-") as directory:
        outputs = Path(directory)
        for name in manifest["cases"]:
            image = np.load(cases / name / "input_nchw.npy", allow_pickle=False)
            if image.shape != input_shape:
                raise ValueError(f"{name} 的输入形状与任务计划不一致")
            result = np.empty(output_shape, dtype=np.float32)
            for input_tile, tile, pads in tiles:
                values = evaluate_tile(image, weight, input_tile, pads, strides)
                row, column, height, width = tile
                region = result[:, :, row:row + height, column:column + width]
                if values.shape != region.shape:
                    raise ValueError(f"输出块 {tile} 的计算形状有误 {values.shape}")
                region[:] = values
            if relu:
                np.maximum(result, 0, out=result)
            (outputs / name).mkdir()
            np.save(outputs / name / "rt_output0.npy", result, allow_pickle=False)
        return check(cases, outputs, "relu" if relu else "none", "nchw", atol)


def main():
    parser = argparse.ArgumentParser(description="用卷积任务 IR 在 CPU 上对拍已有 PyTorch 参考")
    parser.add_argument("tasks", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--rk-opt", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol 应为有限的非负数")
    try:
        return check_tiles(args.tasks, args.rk_opt, args.cases, args.atol)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
