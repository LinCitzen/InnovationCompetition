"""Compile a supported RK3588 device graph to an RKNN file."""

import argparse
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from ..backend.codegen import compile_task_ir
from ..backend.device_ir import run_rk_opt
from ..backend.rknn.format import RknnModel
from ..backend.rknn.template import build_model


def main():
    parser = argparse.ArgumentParser(description="将受支持的 RK 逻辑 IR、设备 IR 或任务 IR 封装为 RKNN")
    parser.add_argument("ir", type=Path)
    parser.add_argument("--rk-opt", type=Path, required=True)
    parser.add_argument("--optimize-logical", action="store_true",
                        help="从逻辑 RK IR 开始时，先运行 canonicalize 与 CSE")
    parser.add_argument("--reuse-buffers", action="store_true",
                        help="为串行 RK 任务图进行工作区复用并校验任务计划")
    parser.add_argument("--compact-workspace", action="store_true",
                        help="在已验证的运行时约定下复用后半程辅助缓冲区")
    parser.add_argument("--conv-tile-height", type=int, default=0,
                        help="设置卷积输出高度分块，默认整块")
    parser.add_argument("--fuse-classifier-view", action="store_true",
                        help="将工位分类层的两次重排折入常量权重")
    parser.add_argument("--template", type=Path, help="使用匹配的官方卷积模型做模板对照")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.template and args.output.resolve() == args.template.resolve():
            raise ValueError("请为生成的 RKNN 指定单独的输出路径")
        options = []
        if args.optimize_logical:
            options.append("optimize-logical=true")
        if args.reuse_buffers:
            options.append("reuse-buffers=true")
        if args.compact_workspace:
            options.append("compact-workspace=true")
        if args.conv_tile_height:
            options.append(f"conv-tile-height={args.conv_tile_height}")
        if args.fuse_classifier_view:
            options.append("fuse-classifier-view=true")
        pipeline = "rk-lower-to-tasks"
        if options:
            pipeline += "{" + " ".join(options) + "}"
        task_ir = run_rk_opt(args.ir, args.rk_opt, f"--pass-pipeline=builtin.module({pipeline})")
        program, describe = compile_task_ir(task_ir, args.ir.parent)
        if args.template:
            model = build_model(program, RknnModel(args.template.read_bytes()))
        else:
            from ..backend.rknn.writer import write_model

            model = write_model(describe(program))
        with TemporaryDirectory(dir=args.output.parent) as temporary_directory:
            staged = Path(temporary_directory) / args.output.name
            staged.write_bytes(model)
            staged.replace(args.output)
    except (OSError, ValueError, KeyError, IndexError, struct.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    packaging = "官方模板" if args.template else "独立写入器"
    print(f"已生成 {args.output}，设备命令来自 RK 任务 IR，使用{packaging}封装")


if __name__ == "__main__":
    main()
