"""Export the workstation model and check its TOP lowering."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp

import numpy as np
import torch

from edge.rk3588.workstation.model import IMAGE_SIZE, WorkstationCNN


def export_fixture(output_dir: Path, checkpoint: Path | None = None):
    torch.manual_seed(0)
    model = WorkstationCNN()
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    image = torch.linspace(0, 1, steps=IMAGE_SIZE**2, dtype=torch.float32)
    image = image.reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)

    with torch.inference_mode():
        conv = model.conv(image)
        conv_relu = model.relu(conv)
        scores = model(image)

    torch.onnx.export(
        model,
        image,
        str(output_dir / "workstation.onnx"),
        input_names=["image"],
        output_names=["scores"],
        opset_version=13,
    )
    np.savez(output_dir / "input.npz", image=image.numpy())
    np.savez(
        output_dir / "reference.npz",
        conv_weight=model.conv.weight.detach().numpy(),
        conv=conv.numpy(),
        conv_relu=conv_relu.numpy(),
        scores=scores.numpy(),
    )
    print(f"已导出 ONNX、固定输入和 PyTorch 参考结果到 {output_dir}")


def run_toolchain(output_dir: Path, tpu_bin: Path):
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(tpu_bin), env.get("PATH", "")))
    transform = [
        str(tpu_bin / "model_transform"),
        "--model_name", "workstation",
        "--model_def", "workstation.onnx",
        "--input_shapes", f"[[1,1,{IMAGE_SIZE},{IMAGE_SIZE}]]",
        "--test_input", "input.npz",
        "--test_result", "top_results.npz",
        "--mlir", "workstation.mlir",
        "--debug",
    ]
    with (output_dir / "transform.log").open("w") as log:
        subprocess.run(
            transform, cwd=output_dir, env=env, stdout=log,
            stderr=subprocess.STDOUT, check=True,
        )

    inspector = Path(__file__).resolve().with_name("inspect_top_conv.py")
    with (output_dir / "inspect_conv.log").open("w") as log:
        subprocess.run(
            [str(tpu_bin / "python"), "-B", str(inspector)],
            cwd=output_dir, env=env, stdout=log,
            stderr=subprocess.STDOUT, check=True,
        )


def verify_outputs(output_dir: Path):
    spec = json.loads((output_dir / "conv_spec.json").read_text())
    conv_reference = "conv_relu" if spec["do_relu"] else "conv"
    with (
        np.load(output_dir / "reference.npz") as reference,
        np.load(output_dir / "workstation_ref_outputs.npz") as onnx,
        np.load(output_dir / "top_results.npz") as top,
    ):
        for label, expected, actual in (
            ("ONNX Conv", reference["conv"], onnx["/conv/Conv_output_0_Conv"]),
            ("TOP Conv", reference[conv_reference], top[spec["result_name"]]),
            ("TOP 分类分数", reference["scores"], top["scores_Gemm"]),
        ):
            np.testing.assert_allclose(
                actual, expected, rtol=1e-4, atol=1e-6, equal_nan=False, err_msg=label,
            )
            max_error = np.max(np.abs(actual - expected))
            print(f"{label} {actual.shape}，最大绝对差 {max_error:.8g}")


def lower_to_rk(output_dir: Path, rk_opt: Path):
    output = output_dir / "workstation_rk.mlir"
    # TOP uses weight op location names as keys in the companion NPZ file.
    with (output_dir / "rk_lower.log").open("w") as log:
        subprocess.run(
            [
                str(rk_opt), "--allow-unregistered-dialect", "--mlir-print-debuginfo",
                "--convert-top-to-rk", "workstation.mlir", "-o", output.name,
            ],
            cwd=output_dir, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    print(f"RK 局部下降结果 {output}")


def main():
    parser = argparse.ArgumentParser(description="核验工位 CNN 导入 TOP，并可执行 RK 局部下降。")
    parser.add_argument("tpu_bin", type=Path, help="TPU-MLIR 虚拟环境的 bin 目录")
    parser.add_argument("--output-root", type=Path, default=Path("local/tpu-mlir-top"))
    parser.add_argument("--rk-opt", type=Path, help="TOP 核验通过后用该工具执行 RK 下降")
    parser.add_argument("--checkpoint", type=Path, help="训练保存的 WorkstationCNN state_dict")
    args = parser.parse_args()
    tpu_bin = args.tpu_bin.resolve()
    if not (tpu_bin / "model_transform").is_file() or not (tpu_bin / "python").is_file():
        parser.error("tpu_bin 应包含 model_transform 和 python")
    rk_opt = args.rk_opt.resolve() if args.rk_opt else None
    if rk_opt and not rk_opt.is_file():
        parser.error("--rk-opt 应指向构建好的 rk-opt 可执行文件")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error("--checkpoint 应指向训练保存的 state_dict 文件")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix="workstation-", dir=output_root))
    print(f"实验目录 {output_dir}", flush=True)
    export_fixture(output_dir, args.checkpoint)
    run_toolchain(output_dir, tpu_bin)
    verify_outputs(output_dir)
    if rk_opt:
        lower_to_rk(output_dir, rk_opt)


if __name__ == "__main__":
    main()
