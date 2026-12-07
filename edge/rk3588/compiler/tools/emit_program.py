"""Export the device data and its manifest for inspection."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ..backend.codegen import compile_task_ir
from ..backend.device_ir import run_rk_opt


def main():
    parser = argparse.ArgumentParser(description="从 RK3588 设备 IR 或任务 IR 导出任务、寄存器命令及常量")
    parser.add_argument("ir", type=Path)
    parser.add_argument("--rk-opt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError("请指定新的设备数据输出目录")
        task_ir = run_rk_opt(args.ir, args.rk_opt, "--lower-device-to-tasks")
        program, _ = compile_task_ir(task_ir, args.ir.parent)
        with TemporaryDirectory(dir=args.output_dir.parent) as temporary_directory:
            staged = Path(temporary_directory) / args.output_dir.name
            staged.mkdir()
            for name, data in program.buffers.items():
                (staged / f"{name}.bin").write_bytes(data)
            (staged / "program.json").write_text(
                json.dumps(program.manifest(), ensure_ascii=False, indent=2) + "\n"
            )
            staged.rename(args.output_dir)
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"已生成设备数据及 program.json {args.output_dir}")


if __name__ == "__main__":
    main()
