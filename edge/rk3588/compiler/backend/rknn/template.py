"""Package a program with a matching official RKNN model for comparison."""

from dataclasses import asdict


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
