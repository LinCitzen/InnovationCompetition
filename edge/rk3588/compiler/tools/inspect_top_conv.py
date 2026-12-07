"""Check the workstation TOP convolution and its weight tensor."""

import json
from pathlib import Path

import numpy as np
import tpu_mlir  # 设置发行包内 MLIR 和 pymlir 的模块路径
import pymlir
from mlir.ir import FloatAttr, ShapedType
from utils.mlir_parser import MlirParser, Operation


def main():
    mlir_file = "workstation.mlir"
    graph = MlirParser(mlir_file)
    convs = [op for op in graph.ops if op.type == "top.Conv"]
    if len(convs) != 1:
        raise ValueError("工位模型验证要求恰好一个 top.Conv")

    conv = convs[0]
    input_value, filter_value, bias_value = conv.op.operands
    attrs = conv.op.attributes
    weight_name = Operation.name(filter_value.owner)
    spec = {
        "op": conv.type,
        "result_name": conv.name,
        "input_shape": conv.in_shapes[0],
        "weight_name": weight_name,
        "weight_shape": conv.in_shapes[1],
        "output_shape": conv.shape,
        "element_type": str(ShapedType(input_value.type).element_type),
        "kernel_shape": Operation.int_array(attrs["kernel_shape"]),
        "strides": Operation.int_array(attrs["strides"]),
        "pads": Operation.int_array(attrs["pads"]),
        "dilations": Operation.int_array(attrs["dilations"]),
        "group": Operation.int(attrs["group"]),
        "has_bias": str(bias_value.type) != "none",
        "do_relu": Operation.bool(attrs["do_relu"]),
        "relu_limit": FloatAttr(attrs["relu_limit"]).value,
    }

    runtime = pymlir.module()
    runtime.load(mlir_file)
    with np.load("reference.npz") as reference:
        np.testing.assert_array_equal(runtime.get_tensor(weight_name), reference["conv_weight"])
    Path("conv_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"TOP 卷积权重与 PyTorch 逐元素一致 {tuple(spec['weight_shape'])}")


if __name__ == "__main__":
    main()
