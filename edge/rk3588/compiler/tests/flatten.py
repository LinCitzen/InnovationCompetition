"""Generate ONNX and board test data for NCHW flatten along axis 1."""

import argparse
from pathlib import Path

import numpy as np


def generate(directory: Path, height: int, width: int):
    import onnx
    from onnx import TensorProto, helper
    import torch

    shape = (1, 8, height, width)
    zeros = np.zeros(shape, dtype=np.float32)
    flat_shape = (1, zeros.size)
    node = helper.make_node("Flatten", ["features"], ["flattened"], axis=1)
    graph = helper.make_graph(
        [node], "isolated_flatten",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("flattened", TensorProto.FLOAT, flat_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    directory.mkdir(parents=True, exist_ok=False)
    onnx.save(model, str(directory / "flatten.onnx"))

    # Assign a different normal FP16 value to every element to detect any
    # change of order. Passing FP32 to the runtime preserves each value exactly.
    first_normal_code = 0x3000
    tags = np.arange(first_normal_code, first_normal_code + zeros.size, dtype=np.uint16)
    layout = tags.view(np.float16).astype(np.float32).reshape(shape)
    signed = layout.copy()
    signed[:, ::2, ::2, 1::2] *= -1
    corners = zeros.copy()
    corners[0, 1, 0, 0] = -2
    corners[0, 3, 0, -1] = 3
    corners[0, 5, -1, 0] = -5
    corners[0, 7, -1, -1] = 7
    planes = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1, 1)
    random = np.random.default_rng(17).integers(-512, 513, size=shape) / 64
    cases = {
        "zeros": zeros,
        "layout": layout,
        "signed": signed,
        "corners": corners,
        "channels": np.broadcast_to(planes, shape),
        "random": random,
    }
    for name, image in cases.items():
        case = directory / "inputs" / name
        case.mkdir(parents=True)
        nchw = np.array(image, dtype=np.float32, order="C", copy=True)
        nhwc = np.ascontiguousarray(nchw.transpose(0, 2, 3, 1))
        expected = torch.from_numpy(nchw).flatten(start_dim=1).numpy()
        np.save(case / "input_nhwc.npy", nhwc, allow_pickle=False)
        np.save(case / "expected.npy", expected, allow_pickle=False)
    (directory / "cases.txt").write_text("\n".join(cases) + "\n")
    print(f"已生成 Flatten ONNX 和 {len(cases)} 组 PyTorch 参考输出 {directory.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="生成单层 Flatten 的 ONNX 和上板用例")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--height", type=int, choices=(16, 32), default=32)
    parser.add_argument("--width", type=int, choices=(16, 32), default=32)
    args = parser.parse_args()
    generate(args.directory, args.height, args.width)


if __name__ == "__main__":
    main()
