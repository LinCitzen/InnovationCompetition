"""Generate the classifier and its equivalent folded convolution reference."""

import argparse
from pathlib import Path

import numpy as np


def generate(directory: Path, indexed_weights: bool):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import torch

    from edge.rk3588.workstation.model import WorkstationCNN

    torch.manual_seed(0)
    classifier = WorkstationCNN().classifier
    weight = np.ascontiguousarray(classifier.weight.detach().numpy().T)
    bias = classifier.bias.detach().numpy()
    input_size, score_count = weight.shape
    if indexed_weights:
        row = np.arange(input_size, dtype=np.int32)[:, None]
        column = np.arange(score_count, dtype=np.int32)
        weight = (((row * 31 + row // 29 + column * 17) % 257 - 128) / 16384).astype(np.float32)
        bias = np.array([0.125, -0.25, 0.0625], dtype=np.float32)

    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, input_size])
    scores = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, score_count])
    feature_view = (1, 64, 8, 16)
    folded_weight = np.ascontiguousarray(weight.T.reshape(score_count, *feature_view[1:]))
    graphs = {
        "matmul.onnx": helper.make_graph(
            [helper.make_node("Gemm", ["features", "weight", "bias"], ["scores"])],
            "isolated_classifier", [features], [scores],
            [numpy_helper.from_array(weight, "weight"), numpy_helper.from_array(bias, "bias")],
        ),
        "folded.onnx": helper.make_graph(
            [
                helper.make_node("Reshape", ["features", "input_shape"], ["features_view"]),
                helper.make_node("Conv", ["features_view", "weight", "bias"], ["scores_view"],
                                 kernel_shape=[8, 16]),
                helper.make_node("Reshape", ["scores_view", "output_shape"], ["scores"]),
            ],
            "folded_matmul", [features], [scores],
            [
                numpy_helper.from_array(folded_weight, "weight"), numpy_helper.from_array(bias, "bias"),
                numpy_helper.from_array(np.array(feature_view, dtype=np.int64), "input_shape"),
                numpy_helper.from_array(np.array((1, score_count), dtype=np.int64), "output_shape"),
            ],
        ),
    }
    directory.mkdir(parents=True, exist_ok=False)
    for name, graph in graphs.items():
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, str(directory / name))

    zero = np.zeros((1, input_size), dtype=np.float32)
    boundaries = zero.copy()
    boundaries[0, [0, 127, 128, input_size // 2 - 1, input_size // 2, input_size - 1]] = [
        1, -0.5, 0.25, -1, 0.5, -0.25,
    ]
    indices = np.arange(input_size, dtype=np.int32).reshape(1, -1)
    cases = {
        "zeros": zero,
        "ones": np.ones_like(zero),
        "boundaries": boundaries,
        "halves": np.where(indices < input_size // 2, 0.5, -0.5),
        "ramp": (indices % 257 - 128) / 256,
        "random": np.random.default_rng(21).integers(-64, 65, size=zero.shape) / 128,
    }
    for name, data in cases.items():
        case = directory / "inputs" / name
        case.mkdir(parents=True)
        vector = np.ascontiguousarray(data, dtype=np.float32)
        expected = (torch.from_numpy(vector) @ torch.from_numpy(weight) + torch.from_numpy(bias)).numpy()
        np.save(case / "input.npy", vector, allow_pickle=False)
        np.save(case / "expected.npy", expected, allow_pickle=False)
    (directory / "cases.txt").write_text("\n".join(cases) + "\n")
    print(f"已生成 8192 特征分类层和 {len(cases)} 组 PyTorch 对拍数据 {directory.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="生成工位分类层和等价卷积对照")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--indexed-weights", action="store_true", help="使用按索引生成的测试权重")
    args = parser.parse_args()
    generate(args.directory, args.indexed_weights)


if __name__ == "__main__":
    main()
