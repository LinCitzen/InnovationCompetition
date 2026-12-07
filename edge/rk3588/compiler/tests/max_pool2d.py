"""Generate MaxPool inputs or compare benchmark outputs against PyTorch."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .check_board import check as check_board
else:
    from check_board import check as check_board


def generate(directory: Path, height: int, width: int):
    import onnx
    from onnx import TensorProto, helper
    import torch
    from torch.nn.functional import max_pool2d

    input_shape = (1, 8, height, width)
    output_shape = (1, 8, height // 2, width // 2)
    pool = helper.make_node(
        "MaxPool", ["image"], ["pooled"], kernel_shape=[2, 2], strides=[2, 2],
        pads=[0, 0, 0, 0], ceil_mode=0,
    )
    graph = helper.make_graph(
        [pool], "isolated_pool",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("pooled", TensorProto.FLOAT, output_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    directory.mkdir(parents=True, exist_ok=False)
    onnx.save(model, str(directory / "pool.onnx"))

    zeros = np.zeros(input_shape, dtype=np.float32)
    corners = zeros.copy()
    corners[0, 1, 0, 0] = 2
    corners[0, 3, 0, -1] = 3
    corners[0, 5, -1, 0] = 5
    corners[0, 7, -1, -1] = 7
    ramp = np.arange(zeros.size, dtype=np.int32).reshape(input_shape)
    channel_values = (np.arange(8, dtype=np.float32) - 3.5).reshape(1, 8, 1, 1)
    random = np.random.default_rng(13).integers(-512, 513, size=input_shape)
    # Use binary fractions exactly representable in FP16 for exact comparisons.
    cases = {
        "zeros": zeros,
        "negative": -(1 + ramp % 257) / 32,
        "corners": corners,
        "channels": np.broadcast_to(channel_values, input_shape),
        "ramp": (ramp % 193 - 96) / 32,
        "random": random / 64,
    }
    for name, image in cases.items():
        case = directory / "inputs" / name
        case.mkdir(parents=True)
        nchw = np.array(image, dtype=np.float32, order="C", copy=True)
        nhwc = np.ascontiguousarray(nchw.transpose(0, 2, 3, 1))
        expected = max_pool2d(torch.from_numpy(nchw), kernel_size=2, stride=2).numpy()
        np.save(case / "input_nhwc.npy", nhwc, allow_pickle=False)
        np.save(case / "expected_nchw.npy", expected, allow_pickle=False)
    (directory / "cases.txt").write_text("\n".join(cases) + "\n")
    print(f"已生成 MaxPool ONNX 和 {len(cases)} 组 PyTorch 参考输出 {directory.resolve()}")


def check(directory: Path, results: Path) -> int:
    return check_board(directory, results, "expected_nchw.npy")


def main() -> int:
    parser = argparse.ArgumentParser(description="生成单层 MaxPool 样例或对拍板端输出")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("directory", type=Path)
    generate_parser.add_argument("--height", type=int, choices=(32, 64), default=64)
    generate_parser.add_argument("--width", type=int, choices=(32, 64), default=64)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("directory", type=Path, help="包含 cases.txt 的测试包")
    check_parser.add_argument("results", type=Path, help="板端生成的 results-maxpool-*")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory, args.height, args.width)
        return 0
    return check(args.directory, args.results)


if __name__ == "__main__":
    raise SystemExit(main())
