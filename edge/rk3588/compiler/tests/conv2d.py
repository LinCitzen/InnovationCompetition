import argparse
import json
from pathlib import Path

import numpy as np


def generate(directory: Path) -> None:
    import torch

    from edge.rk3588.workstation.model import IMAGE_SIZE, WorkstationCNN

    directory.mkdir(parents=True, exist_ok=False)
    weight_seed = 0
    image_seed = 13
    torch.manual_seed(weight_seed)
    conv = WorkstationCNN().conv.eval()
    shape = (1, conv.in_channels, IMAGE_SIZE, IMAGE_SIZE)
    zeros = torch.zeros(shape, dtype=torch.float32)
    center = zeros.clone()
    center[0, 0, IMAGE_SIZE // 2, IMAGE_SIZE // 2] = 1
    corner = zeros.clone()
    corner[0, 0, 0, 0] = 1
    images = {
        "zeros": zeros,
        "ones": torch.ones_like(zeros),
        "center_impulse": center,
        "corner_impulse": corner,
        "ramp": torch.linspace(0, 1, steps=zeros.numel(), dtype=torch.float32).reshape(shape),
        "random": torch.rand(
            shape, dtype=torch.float32, generator=torch.Generator().manual_seed(image_seed)
        ),
    }

    weight = conv.weight.detach().numpy()
    np.save(directory / "weight_oihw.npy", weight, allow_pickle=False)
    with torch.inference_mode():
        for name, image in images.items():
            case = directory / name
            case.mkdir()
            result = conv(image)
            nhwc = np.ascontiguousarray(image.numpy().transpose(0, 2, 3, 1))
            np.save(case / "input_nchw.npy", image.numpy(), allow_pickle=False)
            np.save(case / "input_nhwc.npy", nhwc, allow_pickle=False)
            np.save(case / "expected_conv_nchw.npy", result.numpy(), allow_pickle=False)
            np.save(case / "expected_relu_nchw.npy", torch.relu(result).numpy(), allow_pickle=False)

    manifest = {
        "pytorch_version": str(torch.__version__),
        "dtype": "float32",
        "input_shape_nchw": list(shape),
        "weight_shape_oihw": list(weight.shape),
        "output_shape_nchw": list(result.shape),
        "stride_hw": list(conv.stride),
        "padding_hw": list(conv.padding),
        "dilation_hw": list(conv.dilation),
        "groups": conv.groups,
        "has_bias": conv.bias is not None,
        "weight_seed": weight_seed,
        "random_input_seed": image_seed,
        "cases": list(images),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"已生成 {len(images)} 组单卷积用例 {directory.resolve()}")


def check(
    directory: Path, outputs: Path, activation: str, layout: str, atol: float, *, output_variant: str = "",
) -> int:
    manifest = json.loads((directory / "manifest.json").read_text())
    cases = manifest["cases"]
    shape = tuple(manifest["output_shape_nchw"])
    if not cases:
        raise ValueError("测试清单应包含至少一个用例")

    expected_name = "expected_relu_nchw.npy" if activation == "relu" else "expected_conv_nchw.npy"
    passed = 0
    worst_error = None
    for name in cases:
        expected_path = directory / name / expected_name
        actual_path = outputs / name / output_variant / "rt_output0.npy"
        try:
            expected = np.load(expected_path, allow_pickle=False)
            actual = np.load(actual_path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as error:
            print(f"FAIL {name} 读取输出失败 {error}")
            continue

        if not isinstance(actual, np.ndarray) or not isinstance(expected, np.ndarray):
            print(f"FAIL {name} 需要 NPY 张量文件")
            continue
        if layout == "nhwc" and actual.ndim == 4:
            actual = actual.transpose(0, 3, 1, 2)
        if actual.shape != shape or expected.shape != shape:
            print(f"FAIL {name} 输出形状 {actual.shape}，参考 {expected.shape}，预期 {shape}")
            continue
        if any(array.dtype.kind != "f" or not np.isfinite(array).all() for array in (actual, expected)):
            print(f"FAIL {name} 输出和参考值应为有限的浮点值")
            continue

        errors = np.abs(actual.astype(np.float64) - expected)
        max_error = float(errors.max())
        worst_error = max_error if worst_error is None else max(worst_error, max_error)
        out_of_tolerance = np.count_nonzero(errors > atol)
        if out_of_tolerance:
            index = tuple(int(i) for i in np.unravel_index(errors.argmax(), errors.shape))
            print(f"FAIL {name} 超容差元素 {out_of_tolerance}/{errors.size}，最大绝对差 {max_error:.6g}，位置 {index}")
        else:
            passed += 1
            print(f"PASS {name} 最大绝对差 {max_error:.6g}")

    print(f"用例通过率 {passed}/{len(cases)} ({passed / len(cases):.1%})，绝对容差 {atol:g}")
    if worst_error is not None:
        print(f"所有已比较输出的最大绝对差 {worst_error:.6g}")
    return 0 if passed == len(cases) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="生成单层 Conv2d 用例，或对拍设备输出。")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="生成输入和 PyTorch 参考输出")
    generate_parser.add_argument("directory", type=Path, help="保存用例的新目录")
    check_parser = commands.add_parser("check", help="对比每组输入的输出张量")
    check_parser.add_argument("directory", type=Path, help="包含 manifest.json 的用例目录")
    check_parser.add_argument("--outputs", type=Path, required=True, help="存放各用例运行结果的目录")
    check_parser.add_argument("--output-variant", default="", help="每个用例目录内的模型变体子目录")
    check_parser.add_argument("--activation", choices=("relu", "none"), default="relu")
    check_parser.add_argument("--layout", choices=("nchw", "nhwc"), default="nchw")
    check_parser.add_argument("--atol", type=float, default=1e-3, help="逐元素绝对误差容差")
    args = parser.parse_args()

    if args.command == "generate":
        generate(args.directory)
        return 0
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol 应为有限的非负数")
    return check(
        args.directory, args.outputs, args.activation, args.layout, args.atol, output_variant=args.output_variant,
    )


if __name__ == "__main__":
    raise SystemExit(main())
