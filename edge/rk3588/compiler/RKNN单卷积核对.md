# RKNN 单卷积格式核对与 CodeGen

实验使用 Toolkit2 `2.5.0`，关闭量化。输入为 `1×1×64×64`，权重为 `8×1×3×3`，填充四边各 1，无偏置。各份对照模型和编译日志位于工作树的 `local/rknn-format/run-01/`。

## 芯片目标与缓冲区

把同一份 Conv＋ReLU 图和权重分别编译给 RK3588、RK3568。步长为 1 时读到以下字段。尺寸单位为字节，偏移按模型的特征缓冲区计。

| 字段 | RK3588 | RK3568 |
| --- | --- | --- |
| FlatBuffers 模型类型 | `RKNPU v2` | `RKNPU lite` |
| 输入大小和偏移 | `8192`，`0` | `8192`，`0` |
| 权重块形状 | `1×1×3×3×8×8` | `1×1×3×3×8×4` |
| 权重块大小 | `1152` | `576` |
| 卷积输出块形状 | `1×2×64×64×8` | `1×2×64×64×4` |
| 卷积输出大小和偏移 | `131072`，`8192` | `65536`，`8192` |

两份模型的逻辑卷积均可追溯至 `8×1×3×3` 的同一组权重。文件内是小端 FP16，按 `KH, KW, O_inner, I_inner` 排列。每个位置的 `I_inner=0` 存真实权重，其余输入通道补零。用原始、单点修改和带索引的权重检查了全部字节。RK3588 的编译日志把输入输出内部格式标为 `NC1HWC2`，运行时对外的输入声明为 `NHWC`，输出为 `NCHW`。这套布局来自当前卷积配置，增加输入通道后需要重新核对。

## 任务与寄存器命令

版本 6 容器从 64 字节头部进入 FlatBuffers 载荷，文件尾部还有带长度的 JSON 元数据。模型缓冲区表通过张量的 `buffer_index` 关联权重、`regcmd` 和 `task`。解析器使用表内偏移定位数据。[Netron RKNN 模型读取定义](https://github.com/lutzroeder/netron/blob/79f241345b114e792f78e65cd3b3010ab64c0c90/source/rknn-schema.js)

默认 RK3588 对照的命令块长 `6656` 字节，包含 11 条序列化任务记录。把 `single_core_mode` 设为 `True` 后，模型保留 1 条 `40` 字节任务。按 `rknpu_task` 字段读取，算子编号为 1，启用掩码为 `0x0d`，需要 108 条寄存器写入，命令从 `regcmd` 偏移 0 开始。每条写入占 8 字节，依次存寄存器地址、写入值和目标单元。单核 `regcmd` 另有 4 条 PC 尾部命令，合计 `896` 字节。[Rockchip 任务结构](https://github.com/rockchip-linux/kernel/blob/develop-5.10/drivers/rknpu/include/rknpu_ioctl.h) · [Mesa Rocket 寄存器定义](https://github.com/chaotic-cx/mesa-mirror/blob/main/src/gallium/drivers/rocket/registers.xml)

| 单核对照改动 | 实测变化 |
| --- | --- |
| 修改 `weight[3,0,1,2]` | 权重块改动 2 字节，`task`、`regcmd` 逐字节相同。 |
| 步长从 1 改为 2 | `CNA_CONV_CON3`（`0x1014`）从 `0x09` 到 `0x12`，输出边长从 64 到 32，另外 8 条输出尺寸或步幅相关的命令改变。 |
| 去掉 ReLU | `DPU_BN_CFG`（`0x4060`）从 `0x12` 到 `0x53`，其中第 6 位是 ReLU 旁路。 |

重复编译完全相同的图时，两个临时缓冲区及载荷内少量其他字节仍存在差异。跨次编译的验证以权重、任务、命令和已解析的图字段为准。

## 从 RK IR 生成单核模型

生成脚本用 `rk-opt` 校验 IR，读 `top.Weight` 的位置名和 NPZ，再打包权重并生成单核任务。当前几何、缓冲区布局和寄存器配置限于实验中的 FP16 卷积，步长为 1 或 2，可选融合无上限的 ReLU。命令和值由已核对的固定配置、卷积属性和输出尺寸计算。此处 `--template` 路径中的 FlatBuffers 图描述、地址绑定元数据和外层容器由同配置的官方模板提供。[模板封装](backend/rknn/template.py)

在实验工作树根目录执行下面的命令。`conv_relu_top.mlir` 及其 NPZ 由 TPU-MLIR 导入单卷积图生成，`tpu_bin` 指向该工具的 Python 环境。[环境配置](README.md#构建与运行)

```bash
reference_dir=local/rknn-format/run-01/rk3588-single-core
case_dir=local/rknn-format/top-to-single-core
rk_opt=local/rk-opt-build-gcc/rk-opt
python -B -m edge.rk3588.compiler.tools.inspect_rknn "$reference_dir/conv.rknn"
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --convert-top-to-rk "$case_dir/conv_relu_top.mlir" -o "$case_dir/conv_relu_rk.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_conv \
  "$case_dir/conv_relu_rk.mlir" --rk-opt "$rk_opt" \
  --template "$reference_dir/conv.rknn" --output "$case_dir/conv_relu.rknn"
cmp "$case_dir/conv_relu.rknn" "$reference_dir/conv.rknn"
```

TPU-MLIR `1.30.2` 写出的旧式 ZIP64 权重包可由 `bsdtar` 读取，生成脚本在 NumPy 报 `BadZipFile` 时自动用它提取指定权重项。

准备新的官方模板时，对对应的单卷积 ONNX 调用 `config(target_platform="rk3588", single_core_mode=True)`、`load_onnx`、`build(do_quantization=False)` 和 `export_rknn`。Toolkit2 对照编译期间可能在当前目录写中间文件，在本地实验目录执行即可。

原始用例从 TOP IR 生成的文件与官方单核模板逐字节一致。单点权重、带索引权重及步长 1、2 的有无 ReLU 组合也通过了对应的权重、任务和命令核对。当前测试日志位于 `local/rknn-format/generated/verification.log`。电脑端对三个生成文件调用 `load_rknn` 均返回 0。Toolkit2 的电脑模拟器要求通过导入和构建流程初始化，读取导出的 `.rknn` 后调用无目标的 `init_runtime` 会返回错误。上板结果待测。

## 验收顺序

先在课程板上使用已有的 `rknn_benchmark` 和 Runtime `2.5.0` 加载 `local/rknn-format/top-to-single-core/conv_relu.rknn`，用核心掩码 `1` 跑原来的六组输入并回传输出。按算例形状和输出布局进行 PyTorch 对拍。[板端基线程序](../README.md#4-在-rk3588-上构建例程并计时) · [六组输入与校验命令](tests/README.md)

下一段实现需要生成自身的张量描述、缓冲区偏移、地址绑定信息和容器。设备 lowering 负责满足 RK3588 的执行约束。正确性跑通后，再用 pass 探索减少布局转换、重用片上缓冲和分块调度，用同核数、同精度的官方模型测量变化。
