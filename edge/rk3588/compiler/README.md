# RK3588 编译器实验

复用 TPU-MLIR 的 ONNX 导入与 TOP 参考推理。自研的 `rk-opt` 用 LLVM/MLIR 构建，读取上游输出的文本 IR，并把 `top.Conv` 转成注册过的 `rk.conv2d`。两套工具通过 `.mlir` 和配套权重 `.npz` 衔接。实验沿用工位 CNN 的 `64×64` 灰度输入，使用随机种子 `0` 初始化的权重。[模型定义](../workstation/README.md) · [TPU-MLIR 项目](https://github.com/sophgo/tpu-mlir)

## 目录与职责

| 位置 | 职责 |
| --- | --- |
| [include/rk/IR/RKOps.td](include/rk/IR/RKOps.td) | 定义逻辑算子 `rk.conv2d` 和设备算子 `rk.device_conv2d`。构建时由 `mlir-tblgen` 生成 C++ 声明与定义。 |
| [lib/IR/RKOps.cpp](lib/IR/RKOps.cpp) | 注册算子，校验逻辑卷积参数与设备计划。 |
| [lib/Conversion/TopToRK.cpp](lib/Conversion/TopToRK.cpp) | 包含 `top.Conv` 转换规则与 `convert-top-to-rk` 模块 pass。 |
| [lib/Conversion/RKToDevice.cpp](lib/Conversion/RKToDevice.cpp) | `lower-rk-to-device` 选择物理精度、打包形状、输出块和缓冲区偏移。 |
| [tools/rk-opt.cpp](tools/rk-opt.cpp) | 注册 `func`、`rk` 方言与 pass，提供 MLIR 命令行入口。 |
| [run_workstation_top.py](run_workstation_top.py) 和 [inspect_top_conv.py](inspect_top_conv.py) | 调度模型导出、TOP 核验和 RK 局部下降，保留输入、权重与日志。 |
| [tests/conv2d.py](tests/conv2d.py) | 生成单层卷积的 PyTorch 参考样例，逐用例校验运行输出。 |
| [rknn_format.py](rknn_format.py) | 读取 RKNN v6 中的张量布局、数据缓冲区和任务记录。 |
| [rk3588_codegen.py](rk3588_codegen.py) | 从最终设备 IR 构造卷积任务，打包权重并逐任务发射寄存器写入。 |
| [rk3588_program.py](rk3588_program.py) | 组装图、张量、权重、任务、命令和地址引用，计算任务及引用的偏移。 |
| [rk3588_conv.py](rk3588_conv.py) | 调用设备 lowering、发射器和 RKNN 写入器。 |
| [rknn_writer.py](rknn_writer.py) | 将 `ModelProgram` 序列化成 RKNN v6 的文件头、FlatBuffers 模型和 JSON 元数据。 |
| [CMakeLists.txt](CMakeLists.txt) | 通过 `MLIR_DIR` 查找现有 MLIR 开发库，构建 `rk-opt`。 |

下次续做时查看当前实测结果、测试文件和自研 `.rknn` 的验收目标。[实验进度](实验进度.md)

## 编译流程

```mermaid
flowchart LR
    PyTorch["工位 CNN"] --> ONNX["ONNX 与固定输入"]
    ONNX --> TOP["TPU-MLIR 导入和 TOP 优化"]
    TOP --> Verify["TOP 推理与 PyTorch 对拍"]
    Verify --> Pass["rk-opt 局部转换"]
    Pass --> RK["含 rk.conv2d 的 MLIR 与配套权重"]
```

`rk-opt` 通过 `--allow-unregistered-dialect` 接收 TOP 的通用文本语法。转换规则按 `top.Conv` 和属性匹配，复用输入与权重的 SSA 值，保留步长、填充、分组和融合 ReLU 设置。模块 pass 要求每个 `top.Conv` 转换成功，`top.Input`、`top.Weight`、`top.MaxPool` 等后续还要用到的 TOP 算子可继续留在图中。[MLIR 方言转换](https://mlir.llvm.org/docs/DialectConversion/)

第一版支持 F32 的静态 NCHW 输入与 OIHW 常量权重，`group = 1`，膨胀率为 1，偏置操作数为 `none`。`rk.conv2d` 的 verifier 检查输入、权重和结果的维度及卷积属性。权重由 `module.weight_file` 指向，`top.Weight` 的 `loc` 对应 NPZ 键。输出 MLIR 保留这些位置，并与原权重包放在同一目录。

## 构建与运行

源码位于 `feat/rk3588-top-import` 的独立工作树。实测用 Python 3.11 与 PyTorch `2.2.0+cpu` 导出、Python 3.10 与 TPU-MLIR `1.30.2` 做 TOP 转换和推理，以及 GCC 和 LLVM/MLIR `17.0.6` 构建下降工具。本机默认的 Clang 17 与当前 libstdc++ 头文件有兼容问题，下面的命令显式选用系统 GCC。

在本机的 `InnovationCompetition` 主工作树根目录执行。其他机器可在包含本目录的仓库根执行相同的构建与运行命令，替换 Python、TPU-MLIR 和 MLIR 开发库路径。

```bash
repo_dir="$PWD"
tpu_bin='/home/sasara/workspace/MLC&Infra/experiments/tpu-mlir-conv-pool/.tpu-mlir-env/venv/bin'
cd "$repo_dir/local/worktrees/rk3588-top-import"
build_dir="$PWD/local/rk-opt-build-gcc"
cmake -S edge/rk3588/compiler -B "$build_dir" -G Ninja \
  -DMLIR_DIR="$(llvm-config --prefix)/lib/cmake/mlir" \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --parallel 3

"$repo_dir/local/venv-rknn-2.5.0/bin/python" -B \
  -m edge.rk3588.compiler.run_workstation_top "$tpu_bin" --rk-opt "$build_dir/rk-opt"
```

每次运行会打印工作树内的 `local/tpu-mlir-top/workstation-*/` 路径。该目录保存 ONNX、IR、权重和日志。

### Vim 与 clangd

上面的构建会生成 `local/rk-opt-build-gcc/compile_commands.json` 及 TableGen 头文件。本目录的 `.clangd` 指向这个构建目录，clangd 从编译数据库读取项目、LLVM/MLIR 和生成头文件的搜索路径。切换自定义构建目录时，相应设置 `.clangd` 中的数据库路径。已打开的 CoC 会话可用 `:CocRestart` 刷新诊断。

已有 TOP 图时，可以把下面的 `case_dir` 设为该图所在目录，单独调度模块 pass。`--mlir-print-debuginfo` 用于输出权重位置名。

```bash
case_dir="$PWD/local/tpu-mlir-top/workstation-oo4veac2"
"$build_dir/rk-opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --pass-pipeline='builtin.module(convert-top-to-rk)' \
  "$case_dir/workstation.mlir" -o "$case_dir/workstation_rk.mlir"
```

| 文件 | 用途 |
| --- | --- |
| `input.npz` 和 `reference.npz` | 固定输入、PyTorch 卷积权重、激活前后输出和三个分类分数 |
| `workstation_origin.mlir` 和 `workstation.mlir` | 导入器最初生成的 TOP IR 与优化后的 TOP IR |
| `conv_spec.json` | 从优化后的 `top.Conv` 读取的张量形状、权重名、步长、填充、分组和激活属性 |
| `top_results.npz` | TOP 解释器的中间张量和最终分数 |
| `workstation_rk.mlir` | 局部下降结果。`top.MaxPool` 读取新 `rk.conv2d` 的结果。 |
| `transform.log`、`inspect_conv.log`、`rk_lower.log` | 导入、权重核验和局部下降日志 |

## IR 变化和数值结果

优化后的 IR 带有 `module.state = "TOP_F32"` 和 `module.chip = "ALL"`。逐段运行转换命令后观察到，`--struct-optimize` 和 `--shape-infer` 之后仍有单独的 `top.Relu`。`--canonicalize` 后 ReLU 并入 `top.Conv`，由 `do_relu = true` 表示。逐段的 IR 快照保存在此前对照目录的 `local/tpu-mlir-top/workstation-oo4veac2/top-pass-stages/`。

该卷积的输入为 `1×1×64×64`，权重为 `8×1×3×3`，输出为 `1×8×64×64`。填充四边各 1，步长为 1，分组为 1，偏置操作数为 `none`。脚本用 `pymlir` 从优化后 IR 加载 `conv.weight`，与 PyTorch 权重逐元素比对，一致。

| 核验项 | 与 PyTorch 的最大绝对差 |
| --- | --- |
| ONNX 的卷积输出 | `1.49e-7` |
| TOP 的卷积加 ReLU 输出 | `0` |
| TOP 的三个分类分数 | `2.98e-8` |

用同一份 TOP IR 另测了全零和固定种子的随机输入。卷积加 ReLU 的差均为 `0`，分类分数最大绝对差分别为 `0` 和 `1.56e-7`。本机 NumPy 直接读取 TPU-MLIR 写出的优化权重包会报 ZIP64 错误。解释器和 `pymlir.get_tensor()` 可以读取该权重，Python 侧的对拍数据可从 `reference.npz` 读取。

## 设备 IR 与指令发射

```text
TOP IR
  → convert-top-to-rk
  → rk.conv2d（逻辑卷积）
  → lower-rk-to-device
  → rk.device_conv2d（物理精度、布局、输出块、缓冲区）
  → 卷积任务描述列表
  → 逐任务发射寄存器写入与地址引用
  → 组装图、张量、权重、task、regcmd
  → 根据 ModelProgram 写出 .rknn
```

`rk.device_conv2d` 的 SSA 张量类型描述逻辑接口，属性描述设备如何存储和执行。步长 1 的基线会得到 `storage_type = f16`、`weight_packed_shape = [1, 1, 3, 3, 8, 8]`、`output_tile = [0, 0, 64, 64]` 和 `output_offset = 8192 : i64`。输出块的四个值依次是起始行、起始列、高度和宽度。偏移相对于所属的特征或权重缓冲区。

设备优化 pass 可以放在 `lower-rk-to-device` 和发射器之间。一个 pass 如果改变分块，需要更新任务覆盖范围和设备缓冲区关系。发射器按最终 IR 计算尺寸、步长和激活的寄存器值。当前 verifier 接受固定几何、FP16、单核以及覆盖整个输出的一块。支持新的分块计划时，需要扩展可表达的设备任务和相应编码规则。[MLIR 方言转换](https://github.com/llvm/llvm-project/blob/llvmorg-17.0.6/mlir/docs/DialectConversion.md)

### 任务、地址引用和模型组装

- `encode_task()` 接收一份卷积任务描述，生成寄存器写入列表。`emit_program()` 遍历任务列表。当前从 IR 构造一条覆盖整张输出的任务，权重在遍历前打包一次。[Mesa 的逐任务命令生成](https://github.com/chaotic-cx/mesa-mirror/blob/main/src/gallium/drivers/rocket/rkt_ml.c#L92-L152)
- 地址寄存器使用 `BufferReference` 表达它引用的张量和张量内偏移。`assemble_program()` 在序列化命令时写入零占位，并记录值字段在 `regcmd` 中的位置。整块基线中，`0x4020` 的值字段位于 `regcmd` 第 490 字节，指向张量 3，该张量在特征缓冲区中的偏移是 8192。两个偏移分别用于定位命令字段和张量。[LLVM 地址引用与 fixup](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/MC/MCFixup.h)
- `assemble_program()` 计算各任务的命令起始偏移及张量引用，将图、任务、权重和命令收拢成 `ModelProgram`。写入器按该对象生成图和设备数据表，结合张量名称、张量内偏移、命令索引、图节点和核心生成运行时地址绑定。[TPU-MLIR 模型生成](https://github.com/sophgo/tpu-mlir/blob/master/docs/developer_manual/source_en/12_codegen.rst)

### 分步复现

在实验工作树根目录执行。先按构建章节配置 `tpu_bin` 并重新构建 `rk-opt`，保持 MLIR 与配套 NPZ 位于同一目录。`rk-opt` 串起两个 MLIR pass，Python 发射器独立生成三个二进制段。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
source_dir=local/rknn-format/top-to-single-core
device_dir="$(mktemp -d "$PWD/local/rknn-format/device-ir-XXXXXX")"
cp "$source_dir/conv_relu_top.mlir" \
  "$source_dir/conv_relu_top_f32_all_weight.npz" "$device_dir/"

"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --pass-pipeline='builtin.module(convert-top-to-rk,lower-rk-to-device)' \
  "$device_dir/conv_relu_top.mlir" -o "$device_dir/conv_relu_device.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.rk3588_codegen \
  "$device_dir/conv_relu_device.mlir" --rk-opt "$rk_opt" \
  --output-dir "$device_dir/payload"
```

生成目录中的 `conv.weight.bin`、`task.bin`、`regcmd.bin` 分别是 1152、40 和 896 字节。`program.json` 可以按图节点和任务查看张量描述、命令偏移和地址引用。单独运行发射器只需最终 IR、权重和 `rk-opt` verifier。

### 独立写入 RKNN

封装命令读取逻辑 RK IR 或设备 IR 及配套 NPZ。写入器使用 Python `flatbuffers`，本机用 `25.12.19` 验证。生成命令可直接在 TPU-MLIR 的 Python 环境中运行，官方模型用于下方回归对照。

```bash
"$tpu_bin/python" -B -m edge.rk3588.compiler.rk3588_conv \
  "$device_dir/conv_relu_device.mlir" --rk-opt "$rk_opt" \
  --output "$device_dir/conv_relu.rknn"
python -B -m edge.rk3588.compiler.rknn_format "$device_dir/conv_relu.rknn"
```

以输出地址为例，地址绑定表将 `(张量内偏移 0, 命令索引 61)` 和 `(节点 1, 核心 0)` 绑定到输出张量。运行时从张量表取特征缓冲区内的偏移 8192，再填入命令的地址字段。文件中的数据段按 64 字节对齐，模型数据索引表用 64 位相对偏移引用数据段。[FlatBuffers Builder](https://github.com/google/flatbuffers/blob/master/python/flatbuffers/builder.py)

步长 2 时，输出窗口只用到上、左填充。写入器按输出形状计算实际使用的下、右填充，并在普通 `Conv` 节点写入与 FlatBuffers 属性一致的 BSON 属性。[BSON 格式规范](https://bsonspec.org/spec.html)

当前支持固定 `1×1×64×64` 输入、`8×1×3×3` 权重、FP16 单核整块卷积，步长为 1 或 2，可融合 ReLU。后续扩展算子或分块时，要补齐相应的图字段、任务调度和布局描述。

### 用官方模型做回归

```bash
reference=local/rknn-format/run-01/rk3588-single-core/conv.rknn
python -B -m edge.rk3588.compiler.tests.compare_rknn \
  "$device_dir/conv_relu.rknn" "$reference"
"$tpu_bin/python" -B -m edge.rk3588.compiler.rk3588_conv \
  "$device_dir/conv_relu_device.mlir" --rk-opt "$rk_opt" \
  --template "$reference" --output "$device_dir/conv_relu_template.rknn"
cmp "$device_dir/conv_relu_template.rknn" "$reference"
```

比较程序核对字段值和二进制数据段，允许 FlatBuffers 对象在文件中重新排布。写入器记录自己的构建标识，并对官方重复构建中变化的保留字和临时缓冲区尾部补零。

独立写出的六个配置通过图字段、张量、地址绑定、权重、任务、寄存器命令和元数据对照。ARM 版 `librknnrt` 在 QEMU 中借助本地驱动测试替身完成图初始化，查询的逻辑张量、原生布局及模型内存与官方文件一致。[离线验证日志](../../../local/rknn-format/writer-WxCxOu/verification.log)

独立生成的步长 1 单核 Conv＋ReLU 已通过 RK3588 真机验证。六组输出与 PyTorch 对拍全部通过，最大绝对误差为 `0.000508547`。[真机对拍日志](../../../local/rknn-format/board-results/results-gHrmGO/check.log) · [上板步骤](../../../local/rknn-format/board-writer-8mxJRM/README.md)

`--template` 仍可生成模板对照，基线的模板产物与官方样本逐字节相同。[模板原型报告](RK3588单卷积后端实现报告.md) · [单卷积用例与校验命令](tests/README.md)
