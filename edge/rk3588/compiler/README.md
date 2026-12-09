# RK3588 编译器实验

复用 TPU-MLIR 的 ONNX 导入与 TOP 参考推理。自研的 `rk-opt` 用 LLVM/MLIR 构建，读取上游输出的文本 IR，将工位 CNN 中支持的卷积、最大池化、展平和分类层 MatMul 下降到 RK 方言。两套工具通过 `.mlir` 和算子所需的 `.npz` 权重衔接。实验源自工位 CNN 的 `64×64` 灰度输入和随机种子 `0` 初始化的权重。[模型定义](../workstation/README.md) · [TPU-MLIR 项目](https://github.com/sophgo/tpu-mlir)

## 目录与职责

| 位置 | 职责 |
| --- | --- |
| [include/rk/IR/RKOps.td](include/rk/IR/RKOps.td) | 定义逻辑和设备算子。构建时由 `mlir-tblgen` 生成 C++ 声明与定义。 |
| [include/rk/IR/RKTasks.td](include/rk/IR/RKTasks.td) | 定义物理缓冲区、三类硬件任务和模型节点绑定。 |
| [lib/IR/RKOps.cpp](lib/IR/RKOps.cpp) | 注册算子，校验逻辑参数与设备计划。 |
| [lib/Conversion/TopToRK.cpp](lib/Conversion/TopToRK.cpp) | 包含卷积、最大池化、展平和 MatMul 的转换规则与 `convert-top-to-rk` 模块 pass。 |
| [lib/Conversion/RKToDevice.cpp](lib/Conversion/RKToDevice.cpp) | `lower-rk-to-device` 选择物理精度、打包形状、输出块和缓冲区偏移。 |
| [lib/Conversion/DeviceToTasks.cpp](lib/Conversion/DeviceToTasks.cpp) | `lower-device-to-tasks` 展开硬件任务，声明读写缓冲区及执行顺序。 |
| [lib/Transforms/Pipelines.cpp](lib/Transforms/Pipelines.cpp) | 组合逻辑清理、设备下降和任务下降。 |
| [lib/Transforms/PlanBuffers.cpp](lib/Transforms/PlanBuffers.cpp) | 分析串行任务和 Runtime 节点的缓冲区生命周期，规划偏移并校验重叠。 |
| [tools/rk-opt.cpp](tools/rk-opt.cpp) | 注册 `func`、`rk` 方言与 pass，提供 MLIR 命令行入口。 |
| [tools/run_workstation_top.py](tools/run_workstation_top.py) 和 [tools/inspect_top_conv.py](tools/inspect_top_conv.py) | 调度模型导出、TOP 核验和 RK 局部下降，保留输入、权重与日志。 |
| [tests/conv2d.py](tests/conv2d.py) | 生成单层卷积的 PyTorch 参考样例，逐用例校验运行输出。 |
| [backend/task_ir.py](backend/task_ir.py) | 读取任务 IR、缓冲区和节点绑定，打包常量数据。 |
| [backend/codegen.py](backend/codegen.py) | 检查任务顺序和读写依赖，统一按任务类型分派发射。 |
| [backend/ops/](backend/ops/) | 卷积、池化和重排任务的寄存器编码规则。 |
| [backend/program.py](backend/program.py) | 定义设备任务和命令记录，计算字节偏移与地址引用，组装成 `ModelProgram`。 |
| [backend/rknn/](backend/rknn/) | 每个算子提供模型表描述，`static_fp16.py` 共用地址绑定和静态接口元数据，`writer.py` 序列化为 RKNN v6。`format.py` 读取模型，`template.py` 生成卷积模板对照。 |
| [tools/compile_rknn.py](tools/compile_rknn.py) | 调用设备 lowering、发射器和 RKNN 写入器。 |
| [tools/emit_program.py](tools/emit_program.py) 和 [tools/inspect_rknn.py](tools/inspect_rknn.py) | 导出设备二进制段和 `program.json`，检查已封装的 RKNN。 |
| [CMakeLists.txt](CMakeLists.txt) | 通过 `MLIR_DIR` 查找现有 MLIR 开发库，构建 `rk-opt`。 |

工具层调用 `rk-opt` 和 Python 后端。`ModelProgram` 保存组装好的设备数据，`ModelDescription` 描述写入 RKNN 的表和数据段。`backend/program.py` 的任务组装可用标准库单独测试。`rk3588_conv`、`rk3588_codegen`、`rknn_format` 和 `run_workstation_top` 原有模块命令仍可使用。

下次续做时查看当前实测结果、测试文件和自研 `.rknn` 的验收目标。[实验进度](实验进度.md)

整图的实验条件、真机对照和计时数据见 [整图编译与真机对比](../../../docs/RK3588整图编译与真机对比.md)。各层 pass 与缓冲区规划见 [优化框架设计](优化框架设计.md)。

## 编译流程

```mermaid
flowchart LR
    PyTorch["工位 CNN"] --> ONNX["ONNX 与固定输入"]
    ONNX --> TOP["TPU-MLIR 导入和 TOP 优化"]
    TOP --> Verify["TOP 推理与 PyTorch 对拍"]
    Verify --> Pass["rk-opt 局部转换"]
    Pass --> RK["含 rk.conv2d、rk.max_pool2d、rk.flatten 和 rk.matmul 的 MLIR 与配套权重"]
```

`rk-opt` 通过 `--allow-unregistered-dialect` 接收 TOP 的通用文本语法。卷积规则复用输入与权重的 SSA 值，保留步长、填充、分组和融合 ReLU 设置。模块 pass 还匹配符合条件的 `top.MaxPool`、带 `flatten_start_dim = 1` 的 `top.Reshape` 和带常量权重及偏置的 `top.MatMul`。[MLIR 方言转换](https://mlir.llvm.org/docs/DialectConversion/)

第一版支持 F32 的静态 NCHW 输入与 OIHW 常量权重，`group = 1`，膨胀率为 1，偏置操作数为 `none`。`rk.conv2d` 的 verifier 检查输入、权重和结果的维度及卷积属性。权重由 `module.weight_file` 指向，`top.Weight` 的 `loc` 对应 NPZ 键。输出 MLIR 保留这些位置，并与原权重包放在同一目录。

## 构建与运行

实测使用 LLVM/MLIR `17.0.6`、CMake、Ninja 和 GCC 构建。模型导出使用 Python 3.11、PyTorch `2.2.0+cpu` 和 ONNX。TOP 转换和参考推理使用 Python 3.10 与 TPU-MLIR `1.30.2`，同一环境用 NumPy 和 FlatBuffers `25.12.19` 写出 RKNN。

在仓库根目录执行。将下方路径换成本机安装位置，`tpu_bin` 应包含 `model_transform` 和 `python`。

```bash
tpu_bin='/path/to/tpu-mlir-venv/bin'
model_python='/path/to/pytorch-venv/bin/python'
mlir_dir='/path/to/llvm-17/lib/cmake/mlir'
build_dir="$PWD/local/rk-opt-build-gcc"
cmake -S edge/rk3588/compiler -B "$build_dir" -G Ninja \
  -DMLIR_DIR="$mlir_dir" \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --parallel 3

"$model_python" -B -m edge.rk3588.compiler.tools.run_workstation_top \
  "$tpu_bin" --rk-opt "$build_dir/rk-opt"
```

命令打印 `local/tpu-mlir-top/workstation-*/` 下的输出目录，其中包括 `workstation_rk.mlir`、ONNX、配套 NPZ 和对拍日志。将 `case_dir` 设为打印的目录，生成板测用的重排折叠版。

导出训练版时，在上面的 `run_workstation_top` 命令追加 `--checkpoint /实际路径/workstation-trained.pt`。
该文件由 `torch.save(model.state_dict(), path)` 保存。导出的 ONNX 和 PyTorch 对拍结果会使用同一组权重。

```bash
case_dir="$PWD/local/tpu-mlir-top/workstation-XXXXXX"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$case_dir/workstation_rk.mlir" --rk-opt "$build_dir/rk-opt" \
  --fuse-classifier-view --output "$case_dir/pool-view.rknn"
```

使用同一份 IR 和权重，省略 `--fuse-classifier-view` 可生成优化前版本。其他参数见 [工位整图优化候选](#工位整图优化候选)。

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
  → 逻辑 RK IR
  → lower-rk-to-device
  → 设备 IR
  → lower-device-to-tasks
  → 任务 IR（缓冲区、读写依赖、布局、输出块）
  → emit_task_plan
  → TaskProgram 列表
  → 组装 ModelProgram → 构造 RKNN 模型表 → .rknn
```

`rk.device_conv2d` 的 SSA 张量类型描述逻辑接口，属性描述设备如何存储和执行。步长 1 的基线会得到 `storage_type = f16`、`weight_packed_shape = [1, 1, 3, 3, 8, 8]`、`output_tile = [0, 0, 64, 64]` 和 `output_offset = 8192 : i64`。输出块的四个值依次是起始行、起始列、高度和宽度。偏移相对于所属的特征或权重缓冲区。

`rk.buffer` 描述物理存储、打包形状和字节偏移。每条任务通过 SSA 操作数引用所读写的缓冲区。MatMul 的 `rk.task_repack` 写入中间缓冲区，接着 `rk.task_conv2d` 读取同一 SSA 值。任务 IR 可单独保存，在寄存器发射前交给后续 pass 分析或改写。[MatMul 任务 IR](../../../local/rknn-format/task-ir-PSuC0b/matmul-example/classifier_tasks.mlir)

使用 `--lower-device-to-tasks='conv-tile-height=32'` 可以将步长 1 的单核 FP16 基线卷积等分为两个 `32×64` 输出块。计划记录每块的输入窗口、输出范围和局部填充。两块的发射、组装、RKNN 封装和 ARM Runtime 提交已离线核对。其他块高的验证目前覆盖计划校验和 CPU 对拍。[复现](tests/README.md#卷积高度分块的离线验证) · [任务校验](lib/IR/RKTasks.cpp)

### 任务、地址引用和模型组装

- `emit_task_plan()` 遍历任务列表，在 `TASK_ENCODERS` 中按任务类型查找规则。Flatten 和 MatMul 共用重排发射，Conv2D 和 MatMul 共用卷积发射。每条任务输出一个包含寄存器写入的 `TaskProgram`。[统一发射入口](backend/codegen.py)
- 地址寄存器使用 `BufferReference` 表达它引用的张量和张量内偏移。`assemble_program()` 在序列化命令时写入零占位，并记录值字段在 `regcmd` 中的位置。整块基线中，`0x4020` 的值字段位于 `regcmd` 第 490 字节，指向张量 3，该张量在特征缓冲区中的偏移是 8192。两个偏移分别用于定位命令字段和张量。[LLVM 地址引用与 fixup](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/MC/MCFixup.h)
- `assemble_program()` 计算各任务的命令起始偏移及张量引用，将图、任务、权重和命令收拢成 `ModelProgram`。卷积的 RKNN 适配规则结合张量名称、张量内偏移、命令索引、图节点和核心构造地址绑定表。写入器接收准备好的模型描述。[TPU-MLIR 模型生成](https://github.com/sophgo/tpu-mlir/blob/master/docs/developer_manual/source_en/12_codegen.rst)

### 接入新的单算子模型

1. 定义逻辑和设备算子，补齐 TOP 转换、设备下降及 verifier。
2. 在 `DeviceToTasks.cpp` 把设备算子下降为缓冲区与硬件任务。能用已有任务实现的算子可复用发射规则。
3. 新增硬件任务类型时，在 `RKTasks.td` 定义任务 OP 和 verifier，再在 `backend/ops/` 实现寄存器编码并注册到 `TASK_ENCODERS`。
4. 为 RKNN 图和地址绑定补充需要的模型表规则，注册到 `RKNN_DESCRIPTORS`。用官方模型核对字段、命令和板端输出。

任务下降与 RKNN 封装支持已有独立算子、Conv → MaxPool 小图和固定形状的工位 CNN 整图。[实验进度](实验进度.md)

### 逻辑 RK IR 的通用优化

`rk-optimize-logical` 在逻辑 RK IR 上运行 `canonicalize` 和 `cse`。用 `--dump-pass-pipeline` 查看顺序，输入若已包含设备计划或硬件任务，阶段检查会给出诊断。[优化框架设计](优化框架设计.md#已接入的通用优化)

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
baseline=local/rknn-format/workstation-preopt-baseline
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo --dump-pass-pipeline \
  --pass-pipeline='builtin.module(rk-optimize-logical)' \
  "$baseline/preopt-ir/workstation_rk.mlir"
```

编译成 RKNN 时，可从同目录存有 NPZ 权重的逻辑 RK IR 启用 `--optimize-logical`。命令通过 `rk-lower-to-tasks` 调度下降，只有带该选项才运行逻辑清理。默认配置也接受设备 IR 和任务 IR。

```bash
case_dir=$(mktemp -d "$PWD/local/rknn-format/workstation-cleanup-XXXXXX")
cp "$baseline/preopt-ir/workstation_rk.mlir" \
  "$baseline/source/workstation_top_f32_all_weight.npz" "$case_dir/"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$case_dir/workstation_rk.mlir" --rk-opt "$rk_opt" --optimize-logical \
  --output "$case_dir/workstation.rknn"
cmp "$case_dir/workstation.rknn" "$baseline/board-workstation/workstation_writer.rknn"
```

在工作树根目录运行 `RK_OPT="$rk_opt" python -B -m unittest -v edge.rk3588.compiler.tests.test_pipeline`，可验证无用卷积被删后，未被引用的 TOP 权重声明不会阻塞任务下降。

### 任务 IR 工作区复用

从已支持的逻辑 RK IR、设备 IR 或任务 IR 编译时，给 `compile_rknn` 加 `--reuse-buffers`。流水线在任务下降后运行 `rk-plan-buffers` 和 `rk-verify-task-plan`。分析读取静态串行任务图的读写关系和节点时序，支持共享输入的分支及同一节点的多条卷积分块任务。新任务图能否写出 RKNN 仍由对应的模型描述规则决定。[通用生命周期分析](优化框架设计.md#通用生命周期分析)

想在编辑器中对照前后的偏移，可以直接对冻结任务 IR 运行两个 pass。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
baseline=local/rknn-format/workstation-preopt-baseline
case_dir=$(mktemp -d)
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --pass-pipeline='builtin.module(rk-plan-buffers,rk-verify-task-plan)' \
  "$baseline/preopt-ir/workstation_tasks.mlir" -o "$case_dir/workstation_planned.mlir"
```

本机对测包包含冻结自研版、复用版和同一组输入，按包内说明先逐元素对拍，再交替测速。[上板包](../../../local/rknn-format/board-workstation-plan-buffers/README.md)

### 工位整图优化候选

用同一份逻辑 RK IR 和配套 NPZ 调用 `compile_rknn`，每次选一种优化，指定各自的输出路径。板测包逐项和冻结的自研版配对，便于判断单项收益。[整图板测包](../../../local/rknn-format/board-workstation-optimizations/README.md)

| 编译选项 | 验证目的 |
| --- | --- |
| `--compact-workspace` | 复用卷积区存放后半程的 Runtime 辅助区与结果区，将工作区降到 152 KiB。 |
| `--conv-tile-height 32` | 将首层卷积沿高度等分，池化等到两块完成，单独测分块开销和收益。 |
| `--fuse-classifier-view` | 把数据重排移到编译时的常量权重打包中，让分类层直接读取池化结果。 |

`--compact-workspace` 可以分别与 `--conv-tile-height 32`、`--fuse-classifier-view` 组合。工作区规划在任务变换之后运行，这两种组合的声明工作区均为 152 KiB。

```bash
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$case_dir/workstation_rk.mlir" --rk-opt "$rk_opt" --compact-workspace \
  --output "$case_dir/workstation_compact.rknn"
```

### 分步复现

在实验工作树根目录执行。先按构建章节配置 `tpu_bin` 并重新构建 `rk-opt`。MLIR 与配套 NPZ 放在同一目录。任务下降将 TOP 的权重名称保存为 `rk.buffer` 的 `weight_key`，后续重新打印任务 IR 时可以直接用它读取权重。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
source_dir=local/rknn-format/top-to-single-core
device_dir="$(mktemp -d "$PWD/local/rknn-format/device-ir-XXXXXX")"
cp "$source_dir/conv_relu_top.mlir" \
  "$source_dir/conv_relu_top_f32_all_weight.npz" "$device_dir/"

"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --pass-pipeline='builtin.module(convert-top-to-rk,lower-rk-to-device)' \
  "$device_dir/conv_relu_top.mlir" -o "$device_dir/conv_relu_device.mlir"
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --lower-device-to-tasks "$device_dir/conv_relu_device.mlir" \
  -o "$device_dir/conv_relu_tasks.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.emit_program \
  "$device_dir/conv_relu_tasks.mlir" --rk-opt "$rk_opt" \
  --output-dir "$device_dir/payload"
```

生成目录中的 `conv.weight.bin`、`task.bin`、`regcmd.bin` 分别是 1152、40 和 896 字节。`program.json` 可以按图节点和任务查看张量描述、命令偏移和地址引用。单独运行发射器只需最终 IR、权重和 `rk-opt` verifier。

### 独立写入 RKNN

封装命令读取逻辑 RK IR、设备 IR 或任务 IR 及配套 NPZ，自动完成所需的下降。写入器使用 Python `flatbuffers`，本机用 `25.12.19` 验证。

```bash
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$device_dir/conv_relu_tasks.mlir" --rk-opt "$rk_opt" \
  --output "$device_dir/conv_relu.rknn"
python -B -m edge.rk3588.compiler.tools.inspect_rknn "$device_dir/conv_relu.rknn"
```

以输出地址为例，地址绑定表将 `(张量内偏移 0, 命令索引 61)` 和 `(节点 1, 核心 0)` 绑定到输出张量。运行时从张量表取特征缓冲区内的偏移 8192，再填入命令的地址字段。文件中的数据段按 64 字节对齐，模型数据索引表用 64 位相对偏移引用数据段。[FlatBuffers Builder](https://github.com/google/flatbuffers/blob/master/python/flatbuffers/builder.py)

步长 2 时，输出窗口只用到上、左填充。写入器按输出形状计算实际使用的下、右填充，并在普通 `Conv` 节点写入与 FlatBuffers 属性一致的 BSON 属性。[BSON 格式规范](https://bsonspec.org/spec.html)

独立卷积支持固定 `1×1×64×64` 输入和 `8×1×3×3` 权重，步长为 1 或 2，可融合 ReLU。单核 FP16 整块和步长 1 的两块 `32×64` 版本均已通过真机数值验收。

### MaxPool 接入实例

`top.MaxPool` 经两条 pass 下降为 `rk.max_pool2d` 和 `rk.device_max_pool2d`。设备计划采用 FP16、NC1HWC2，窗口和步长均为 `2×2`，四边填充为 0。设备入口接受 batch 1、8 通道且高宽各为 32 或 64 的静态输入。对 `1×8×64×64`，输出为 `1×8×32×32`，连续分配 65536 和 16384 字节给输入和输出。

[池化编码规则](backend/ops/max_pool2d.py) 从设备计划计算窗口和张量尺寸，发射一条 PPU 任务。源地址寄存器 `0x701c` 指向输入，目的地址寄存器 `0x6070` 指向输出。组装后的两个数据段是 40 字节的 `task` 和 256 字节的 `regcmd`。[池化模型表规则](backend/rknn/max_pool2d.py) 描述 MaxPool 节点及其地址绑定，由共用写入器输出 RKNN。

池化上板包使用独立子图。[上板与对拍](tests/README.md#独立-maxpool-上板)

### Conv → MaxPool 小图

首版使用单核 FP16、步长 1 的整块卷积与 `2×2`、步长 2 的池化。形状依次为 `1×1×64×64 → 1×8×64×64 → 1×8×32×32`。卷积可融合 ReLU。[任务下降](lib/Conversion/DeviceToTasks.cpp) · [纯卷积版任务 IR](../../../local/rknn-format/conv-pool-chain-r5zy5mo7/plain/conv_pool_tasks.mlir)

两条任务在 IR 中引用同一个 `rk.buffer`。卷积在偏移 8192 的中间缓冲区预留 131072 字节，池化按 NC1HWC2 读取首个 65536 字节的通道面。卷积的 `0x4020` 写地址和池化的 `0x701c` 读地址指向该张量。池化输出从偏移 139264 开始。

`chain_to_next = true` 让组装器在卷积命令末尾写入指向池化命令的 PC 引用，池化命令从字节偏移 896 开始。两条任务共用一次单核提交。模型表为卷积和池化分别记录节点，并给共享张量记录两处命令地址绑定。[小图模型表](backend/rknn/conv_max_pool2d.py)

纯卷积和融合 ReLU 两个版本的权重、`task`、`regcmd` 均与 Toolkit2 对照逐字节一致。ARM Runtime 离线测试截获了双任务提交并确认两条任务采用相同的交接地址。纯卷积小图的六组真机输出也已通过 PyTorch 对拍，并与 Toolkit2 逐字节一致。[复现与上板](tests/README.md#conv--maxpool-小图) · [真机对拍](../../../local/rknn-format/board-results/results-convpool-2czlqq/check.log)

### Flatten 接入实例

`top.Reshape` 带有 `flatten_start_dim = 1` 时，可以下降为 `rk.flatten` 和 `rk.device_flatten`。逻辑形状从 `[N,C,H,W]` 变为 `[N,C*H*W]`。当前设备规则支持 batch 1、8 通道、高宽各为 16 或 32、单核 FP16。

输入在设备上以 NC1HWC2 存放，通道位于每个空间位置内部。展开到向量时，DPU 和 DPU_RDMA 按 NCHW 顺序写出连续数据。设备 IR 的 `dma_shape` 在任务层展开为读写缓冲区与 `dma_hwc`。以 `32×32` 为例，输入、辅助张量和输出偏移分别为 0、16384、32768 字节，输出为 `1×8192`。[重排发射规则](backend/ops/repack.py)

RKNN 图用 `Reshape` 节点携带两个 int64 形状值。源地址寄存器 `0x5018` 和目的地址寄存器 `0x4020` 由共用组装器记录，写入器序列化 16 字节形状常量、40 字节 `task` 和 640 字节 `regcmd`。[模型表规则](backend/rknn/flatten.py) · [上板与对拍](tests/README.md#独立-flatten-上板)

### 分类层 MatMul 接入实例

`top.MatMul → rk.matmul → rk.device_matmul` 支持工位分类层的 `[1,8192] × [8192,3] + [3] → [1,3]`。设备采用单核、FP16 特征与权重、FP32 偏置。设备 IR 为 8192 个输入元素选择 `[1,64,8,16]` 特征视图。任务下降描述三张 `64×8×16` 的卷积核，每张覆盖全部输入并产生一个分数，最后由运行时把 `[1,3,1,1]` 恢复成 `[1,3]`。[ONNX Gemm 语义](https://onnx.ai/onnx/operators/onnx__Gemm.html) · [分类层任务下降](lib/Conversion/DeviceToTasks.cpp)

第一条 NPU 任务把输入向量排布成 NC1HWC2，第二条任务执行带偏置的卷积。组装器设置第一条命令末尾的 PC 引用，使它指向字节偏移 640 的第二条命令。任务起点按 128 字节对齐，整个命令段末尾按 64 字节对齐。本配置有 80 字节 `task`、1728 字节 `regcmd`。分类层适配器把输入重排的目标地址和卷积读取的源地址绑定到同一张量。[命令组装](backend/program.py) · [分类层模型表](backend/rknn/matmul.py)

### 工位 CNN 整图

`workstation` 任务计划支持 `1×1×64×64` 输入。Conv＋ReLU 和 MaxPool 依次生成特征图，Flatten 把特征图写成 `1×8192` 线性向量。分类层重排该向量，再执行带偏置的卷积。五条任务通过 PC 引用完成一次单核提交，最后由 Runtime 的 Reshape 暴露 `1×3` 分数。

首版在特征区为各中间张量分配独立偏移，保留两次重排。任务 IR 的读写操作数共享四个交接缓冲区，组装与写入阶段为它们生成地址绑定。ARM Runtime 的离线测试已核对这四处地址和最终输出读回。[任务 IR](../../../local/rknn-format/workstation-full-SkYKQc/workstation_tasks.mlir) · [整图模型表](backend/rknn/workstation.py) · [复现与验收](tests/README.md#工位-cnn-整图)

### 用官方模型做回归

```bash
reference=local/rknn-format/run-01/rk3588-single-core/conv.rknn
python -B -m edge.rk3588.compiler.tests.compare_rknn \
  "$device_dir/conv_relu.rknn" "$reference"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_conv \
  "$device_dir/conv_relu_device.mlir" --rk-opt "$rk_opt" \
  --template "$reference" --output "$device_dir/conv_relu_template.rknn"
cmp "$device_dir/conv_relu_template.rknn" "$reference"
```

比较程序核对字段值和二进制数据段，允许 FlatBuffers 对象在文件中重新排布。写入器记录自己的构建标识，并对官方重复构建中变化的保留字和临时缓冲区尾部补零。

独立写出的六个配置通过图字段、张量、地址绑定、权重、任务、寄存器命令和元数据对照。ARM 版 `librknnrt` 在 QEMU 中借助本地驱动测试替身完成图初始化，查询的逻辑张量、原生布局及模型内存与官方文件一致。[离线验证日志](../../../local/rknn-format/writer-WxCxOu/verification.log)

独立生成的步长 1 单核 Conv＋ReLU 已通过 RK3588 真机验证。六组输出与 PyTorch 对拍全部通过，最大绝对误差为 `0.000508547`。[真机对拍日志](../../../local/rknn-format/board-results/results-gHrmGO/check.log) · [上板步骤](../../../local/rknn-format/board-writer-8mxJRM/README.md)

`--template` 仍可生成模板对照，基线的模板产物与官方样本逐字节相同。[模板原型报告](RK3588单卷积后端实现报告.md) · [单卷积用例与校验命令](tests/README.md)
