"""Generate the small Conv to MaxPool graph and its board test cases."""

import argparse
import json
from pathlib import Path

import numpy as np


def generate(source: Path, directory: Path, with_relu: bool):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import torch
    from torch.nn.functional import conv2d, max_pool2d

    cases = json.loads((source / "manifest.json").read_text())["cases"]
    weight = np.load(source / "weight_oihw.npy", allow_pickle=False)
    if not cases or weight.shape != (8, 1, 3, 3):
        raise ValueError("需要单卷积测试用例及 8×1×3×3 权重")
    conv_output = "/conv/Conv_output_0"
    nodes = [
        helper.make_node("Conv", ["image", "conv.weight"], [conv_output], name="/conv/Conv",
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
    ]
    if with_relu:
        relu_output = "/relu/Relu_output_0"
        nodes.append(helper.make_node("Relu", [conv_output], [relu_output], name="/relu/Relu"))
        conv_output = relu_output
    nodes.append(helper.make_node("MaxPool", [conv_output], ["pooled"], name="/pool/MaxPool",
                                  kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0]))
    graph = helper.make_graph(
        nodes, "conv_pool",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, (1, 1, 64, 64))],
        [helper.make_tensor_value_info("pooled", TensorProto.FLOAT, (1, 8, 32, 32))],
        [numpy_helper.from_array(weight, name="conv.weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    directory.mkdir(parents=True, exist_ok=False)
    onnx.save(model, directory / "conv_pool.onnx")
    kernel = torch.from_numpy(weight)
    for name in cases:
        input_file = source / name / "input_nhwc.npy"
        nhwc = np.load(input_file, allow_pickle=False)
        if nhwc.shape != (1, 64, 64, 1) or nhwc.dtype != np.float32:
            raise ValueError(f"需要 1×64×64×1 的 FP32 输入 {input_file}")
        image = torch.from_numpy(np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2)))
        features = conv2d(image, kernel, padding=1)
        if with_relu:
            features = torch.relu(features)
        expected = max_pool2d(features, kernel_size=2, stride=2).numpy()
        case = directory / "inputs" / name
        case.mkdir(parents=True)
        np.save(case / "input_nhwc.npy", nhwc, allow_pickle=False)
        np.save(case / "expected.npy", expected, allow_pickle=False)
    (directory / "cases.txt").write_text("\n".join(cases) + "\n")


def main():
    parser = argparse.ArgumentParser(description="生成 Conv → MaxPool 的 ONNX 与 PyTorch 参考输出")
    parser.add_argument("source", type=Path, help="单卷积的权重和输入目录")
    parser.add_argument("directory", type=Path, help="保存小图用例的新目录")
    parser.add_argument("--relu", action="store_true", help="在卷积和池化之间加入可融合的 ReLU")
    args = parser.parse_args()
    generate(args.source, args.directory, args.relu)


if __name__ == "__main__":
    main()
