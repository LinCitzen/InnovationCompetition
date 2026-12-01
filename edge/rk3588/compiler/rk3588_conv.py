"""Compile the supported RK3588 Conv2D device plan to an RKNN file."""

import argparse
from dataclasses import asdict
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from .rk3588_codegen import emit_program, read_device_ir, run_rk_opt
from .rknn_format import RknnModel


def build_model(program, template):
    if (template.target != "rk3588" or template.format != "RKNPU v2"
            or not template.compiler.startswith("2.5.0(")):
        raise ValueError("需要 Toolkit2 2.5.0 生成的 RK3588 单核模板")
    graph = program.graph
    node_fields = ("type", "inputs", "outputs")
    template_nodes = [{name: node[name] for name in node_fields} for node in template.nodes]
    if (template_nodes != [{name: getattr(node, name) for name in node_fields} for node in graph.nodes]
            or template.graph_inputs != graph.inputs or template.graph_outputs != graph.outputs):
        raise ValueError("模板的单卷积图与输入 IR 不匹配")

    for index, expected in graph.tensors.items():
        tensor = template.tensors[index]
        if any(tensor[key] != value for key, value in asdict(expected).items()):
            raise ValueError(f"模板张量 {tensor['name']} 与设备布局不匹配")

    if any(program.buffers[name] != template.buffer(name) for name in ("task", "regcmd")):
        raise ValueError("独立生成的任务或寄存器命令与模板不一致")

    generated = bytearray(template.data)
    for name, contents in program.buffers.items():
        offset, size = template.buffers[name]
        if len(contents) != size:
            raise ValueError(f"模板的 {name} 缓冲区大小不匹配")
        generated[offset:offset + size] = contents
    return bytes(generated)


def main():
    parser = argparse.ArgumentParser(description="将单层逻辑 RK IR 或设备 IR 封装为 RKNN")
    parser.add_argument("ir", type=Path)
    parser.add_argument("--rk-opt", type=Path, required=True)
    parser.add_argument("--template", type=Path, help="使用匹配的官方模型做模板对照")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.template and args.output.resolve() == args.template.resolve():
            raise ValueError("请为生成的 RKNN 指定单独的输出路径")
        device_ir = run_rk_opt(args.ir, args.rk_opt, "--lower-rk-to-device")
        plan, weight = read_device_ir(device_ir, args.ir.parent)
        program = emit_program(plan, weight)
        if args.template:
            model = build_model(program, RknnModel(args.template.read_bytes()))
        else:
            from .rknn_writer import write_model

            model = write_model(program)
        with TemporaryDirectory(dir=args.output.parent) as temporary_directory:
            staged = Path(temporary_directory) / args.output.name
            staged.write_bytes(model)
            staged.replace(args.output)
    except (OSError, ValueError, KeyError, IndexError, struct.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    packaging = "官方模板" if args.template else "独立写入器"
    print(f"已生成 {args.output}，设备数据来自最终 RK IR，使用{packaging}封装")


if __name__ == "__main__":
    main()
