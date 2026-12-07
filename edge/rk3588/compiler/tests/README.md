# 单层 Conv2d 对拍

第一批用例沿用工位模型的卷积层。输入为 `1×1×64×64`，权重为 `8×1×3×3`，步长为 1，四边各补 1，偏置为 `none`。用种子 0 初始化同一份权重，再用单层 PyTorch `Conv2d` 计算每个样例的参考输出。

六组输入是全零、全一、中心单点、左上角单点、渐变和固定种子的随机图。每组保存 NCHW 和 NHWC 两种输入，以及原始卷积输出 `expected_conv_nchw.npy` 和经过 ReLU 的输出 `expected_relu_nchw.npy`。权重共用 `weight_oihw.npy`，配置和用例名记在 `manifest.json`。

## RK3588 总测试

把实验工作树的 `local/rknn-format/board-rk3588-suite/` 整个复制到 U 盘根目录。在课程板上运行以下命令，沿用已安装的 `/root/rk3588-baseline-sasara/rknn_benchmark`。

```bash
cd /root
bash /run/media/sda1/board-rk3588-suite/run.sh
```

总脚本依次运行 MaxPool、Flatten、MatMul、整块与分块 Conv 对照、步长 2 的纯 Conv 和 Conv＋ReLU。单项失败后会继续测试其余组。只需把生成的一个 `results-board-suite-*` 目录复制回电脑。回到实验工作树根目录，使用装有 NumPy 的 Python 核对全部输出。

```bash
python -B local/rknn-format/board-rk3588-suite/check.py /path/to/results-board-suite-XXXXXX
```

`run-summary.tsv` 记录板端执行状态。`check-summary.tsv` 记录逐组数值对拍状态和对应的日志路径。分块组保留六轮交替测速的 `summary.tsv`，以及每轮两版模型的数值对拍明细。总包使用 [板端总脚本](run_board_suite.sh) 和 [电脑端总对拍](check_board_suite.py)。

### 非方形输入补测

实验工作树中的 `local/rknn-format/board-rk3588-shape-variants/` 包含 MaxPool 的 `1×8×32×64 → 1×8×16×32` 和 Flatten 的 `1×8×16×32 → 1×4096`。每个算子的官方版和自研版使用相同的六组输入并与 PyTorch 逐元素对拍。包内 `suites.txt` 指定要运行的两组测试。

将整个补测包复制到 U 盘根目录，进入板上的 `/root` 后执行 `bash /run/media/sda1/board-rk3588-shape-variants/run.sh`。只需取回一个 `results-board-suite-*`。在电脑上用该补测包的 `check.py` 核对结果。

## 准备电脑端环境

本次用例已保存在实验工作树的 `local/conv2d-tests/run-01/`。从 `InnovationCompetition/` 根目录设置下面命令用到的 Python 路径，再进入实验工作树。

```bash
project_dir="$PWD"
test_python="$project_dir/local/venv-rknn-2.5.0/bin/python"
cd "$project_dir/local/worktrees/rk3588-top-import"
```

## 生成用例

下面的命令把输入和参考输出生成到另一个目录。

```bash
"$test_python" -B -m edge.rk3588.compiler.tests.conv2d \
  generate local/conv2d-tests/run-02
```

`run-01/ir/conv_relu_rk.mlir` 是从当前 RK IR 裁出的单卷积用例，请与同目录的 `conv_weights.npz` 一起使用。计算图只执行一条带 ReLU 的 `rk.conv2d`，已用 `rk-opt` 校验。

## 校验运行输出

对每组 `input_nhwc.npy` 运行板端测试程序，把输出按用例名存成 `<输出目录>/<用例名>/rt_output0.npy`。复制输出回电脑后，从实验工作树根目录运行以下命令。

```bash
"$test_python" -B -m edge.rk3588.compiler.tests.conv2d \
  check local/conv2d-tests/run-01 \
  --outputs local/conv2d-tests/board-output --activation relu --layout nchw
```

纯卷积输出使用 `--activation none`。按板端报告的输出布局选择 `--layout nchw` 或 `--layout nhwc`。脚本检查形状和有限值，逐元素对拍，报告每组最大绝对误差和用例通过率。可用 `--atol` 设置容差，默认值为 `1e-3`。

电脑上已用 ONNX Runtime CPU 输出对拍原始卷积和卷积加 ReLU，两种各通过 `6/6`。日志位于 `run-01/offline_check.log`。用例缺少输出或出现超容差元素时，脚本将该组记为失败并返回非零状态。

## 卷积高度分块的离线验证

从已校验的设备 IR 生成两条 `rk.task_conv2d`，每块输出为 `32×64`。在实验工作树根目录运行，按[编译器 README](../README.md#构建与运行)设置 `tpu_bin` 并构建 `rk-opt`。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
device_dir=local/rknn-format/device-ir-tXU48u
tile_dir=$(mktemp -d local/rknn-format/conv-tiles-XXXXXX)
cp "$device_dir/conv_relu_top_f32_all_weight.npz" "$tile_dir/"
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --lower-device-to-tasks='conv-tile-height=32' \
  "$device_dir/conv_relu_device.mlir" -o "$tile_dir/conv_relu_tiles.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tests.check_conv_tiles \
  "$tile_dir/conv_relu_tiles.mlir" local/conv2d-tests/run-01 --rk-opt "$rk_opt"
```

`tile` 和 `input_tile` 均按 `[起始行, 起始列, 高, 宽]` 记录，`pads` 按 `[上, 左, 下, 右]` 记录任务局部填充。单任务 verifier 检查窗口和填充，`lower-device-to-tasks` 也会重验已保存计划的共享绑定与输出覆盖。对拍脚本读实际生成的窗口、填充、步长、ReLU 和 NPZ 权重，在 CPU 上计算、拼接后比较六组 PyTorch 参考。

续用同一份两块任务 IR，分别导出组装产物和独立封装文件。

```bash
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.emit_program \
  "$tile_dir/conv_relu_tiles.mlir" --rk-opt "$rk_opt" --output-dir "$tile_dir/program"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$tile_dir/conv_relu_tiles.mlir" --rk-opt "$rk_opt" --output "$tile_dir/conv_relu_tiled.rknn"
python -B -m edge.rk3588.compiler.tools.inspect_rknn "$tile_dir/conv_relu_tiled.rknn"
```

两个任务都归属卷积节点 1。命令起点为 `0` 和 `896` 字节，第一条的 PC 尾部链接第二条。下半块相对输入张量偏移 `3968` 字节、相对输出张量偏移 `32768` 字节，两块共用权重与完整输出的表面步幅。输出文件已通过 Toolkit2 加载和 ARM Runtime 离线提交检查，真机使用原六组输入对拍。[本机模型](../../../../local/rknn-format/tile-emission-gV5fQE/conv_relu_tiled.rknn) · [提交检查](../../../../local/rknn-format/tile-emission-gV5fQE/runtime_submit_verification.log)

## 板端多轮基线对照

把 [benchmark_pair.sh](benchmark_pair.sh) 放在 U 盘根目录。下面使用已有的两个模型包，假设盘挂载在 `/run/media/sda1`。在板上执行命令。

```bash
cd /root
usb_dir=/run/media/sda1
bash "$usb_dir/benchmark_pair.sh" \
  "$usb_dir/board-check-d6zemow9" "$usb_dir/board-writer-8mxJRM" 6 100
```

前两个参数分别是官方和自研模型包，都含有 `conv_relu.rknn`。两版共用官方包里的 `cases.txt` 和输入。最后两个数字是轮数和每次预热后的计时次数，默认分别为 6 和 100。测速程序默认使用 `/root/rk3588-baseline-sasara/rknn_benchmark`，如需换目录，在最后追加该例程目录。核心掩码固定为 1。

对每组输入连续运行两版模型，奇数轮官方先跑，偶数轮自研先跑。输出目录为当前目录下的 `results-ab-*`，包含逐轮 `benchmark.log` 和张量输出、`measurements.tsv` 原始统计、`summary.tsv` 平均耗时对照及 `config.txt` 校验和。汇总表按微秒记录，`writer_vs_official_pct` 为自研耗时相对官方的百分比差，正值表示自研版耗时更长。

## 工位 CNN 整图

从新检出构建整图模型见 [构建与运行](../README.md#构建与运行)，性能数据和复测步骤见 [整图编译与真机对比](../../../../docs/RK3588整图编译与真机对比.md)。下方命令使用已有本地实验输入。

在实验工作树根目录，使用已构建的 `rk-opt` 和前文的 `tpu_bin`。整图的官方模型、TOP IR、相应权重以及六组 PyTorch 参考保存在 `local/rknn-format/workstation-full-baseline/`。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
source_dir=local/rknn-format/workstation-full-baseline
case_dir=$(mktemp -d local/rknn-format/workstation-build-XXXXXX)
cp "$source_dir/workstation_top_f32_all_weight.npz" "$case_dir/"
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --convert-top-to-rk "$source_dir/workstation.mlir" -o "$case_dir/workstation_rk.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$case_dir/workstation_rk.mlir" --rk-opt "$rk_opt" --output "$case_dir/writer.rknn"
```

整图包的 `run.sh` 收集两版各六份输出，用 `check.py --atol 1e-3` 与 PyTorch 对拍。数值通过后，用同包的 `bench.sh` 在同板交替测速，结果记录模型校验和和每次调用耗时。[整图板测包](../../../../local/rknn-format/workstation-full-SkYKQc/board-workstation/README.md)

## Conv → MaxPool 小图

在实验工作树根目录，沿用前文的 `test_python`、`tpu_bin` 与 `rk-opt`。复用单卷积的权重和六组输入，生成两层 ONNX 与 PyTorch 参考，复现从 TOP 到自研 RKNN 的过程。需要工位模型的融合 ReLU 时，在生成命令末尾增加 `--relu`。

```bash
rk_opt=local/rk-opt-build-gcc/rk-opt
case_dir=$(mktemp -d local/rknn-format/conv-pool-XXXXXX)
"$test_python" -B -m edge.rk3588.compiler.tests.conv_max_pool2d \
  local/conv2d-tests/run-01 "$case_dir/cases"
(
  cd "$case_dir/cases"
  "$tpu_bin/model_transform.py" --model_name conv_pool \
    --model_def conv_pool.onnx --mlir conv_pool_top.mlir
)
"$rk_opt" --allow-unregistered-dialect --mlir-print-debuginfo \
  --convert-top-to-rk "$case_dir/cases/conv_pool_top.mlir" -o "$case_dir/cases/conv_pool_rk.mlir"
"$tpu_bin/python" -B -m edge.rk3588.compiler.tools.compile_rknn \
  "$case_dir/cases/conv_pool_rk.mlir" --rk-opt "$rk_opt" --output "$case_dir/cases/writer.rknn"
```

纯卷积版的上板包位于 `local/rknn-format/conv-pool-chain-r5zy5mo7/board-conv-pool/`。复制到 U 盘根目录，在板上的 `/root` 执行 `bash /run/media/sda1/board-conv-pool/run.sh`。脚本用同一批输入跑官方和自研模型。取回打印的 `results-convpool-*` 后，用包里的 `check.py` 以绝对容差 `1e-3` 对拍。[上板包](../../../../local/rknn-format/conv-pool-chain-r5zy5mo7/board-conv-pool/README.md)

## 命令组装单元测试

在实验工作树根目录执行下面的命令。测试用两段示例命令核对对齐、任务记录和地址引用的位置，并检查越界引用会报错。这组测试验证组装逻辑，真机多任务执行需要单独验收。

```bash
python -B -m unittest -v edge.rk3588.compiler.tests.test_program
```

任务接入回归使用合成任务，检查统一发射分派、生产者与消费者的顺序校验，以及多条任务的 RKNN v6 写入。在已有 NumPy 和 FlatBuffers 的 TPU-MLIR 环境中运行。

```bash
"$tpu_bin/python" -B -m unittest -v edge.rk3588.compiler.tests.test_backend
```

## 独立 MaxPool 上板

将实验工作树中的 `local/rknn-format/maxpool-wBSBfA/board-maxpool/` 复制到 U 盘根目录。测试包提供自研和 Toolkit2 官方模型、六组 NHWC 输入、PyTorch 的 NCHW 参考输出和校验和。测试针对 FP16 单核、`1×8×64×64 → 1×8×32×32`、窗口及步长 `2×2`，四边填充为 0。

板端沿用 `/root/rk3588-baseline-sasara` 下的 `rknn_benchmark` 和 `lib/`。

```bash
cd /root
bash /run/media/sda1/board-maxpool/run.sh
```

脚本先核对测试包的校验和，再分别运行两个模型。将屏幕显示的 `results-maxpool-*` 目录复制回电脑。用装有 NumPy 的 Python 对拍，第二个位置参数换成实际结果目录。

```bash
pool_bundle="local/rknn-format/maxpool-wBSBfA/board-maxpool"
python "$pool_bundle/check.py" check "$pool_bundle" /path/to/results-maxpool-XXXXXX
```

每个输入值都能用 FP16 精确表示，检查要求每个输出元素与 PyTorch 一致。测试矩阵包括全零、全负数、四角、通道区分、渐变和固定种子的随机输入。重建输入与 ONNX 时，在含 PyTorch 和 ONNX 的环境中运行 `python -m edge.rk3588.compiler.tests.max_pool2d generate <新目录>`，随后用 TPU-MLIR 导入 ONNX，并按编译器 README 的分步命令下降和写入。

## 独立 Flatten 上板

将实验工作树中的 `local/rknn-format/flatten-pOi8dA/board-flatten/` 复制到 U 盘根目录。该包验证 `1×8×32×32 → 1×8192` 的单核 FP16 展平。输入文件以 NHWC 保存，参考输出按 NCHW 展平成向量。

```bash
cd /root
bash /run/media/sda1/board-flatten/run.sh
```

脚本沿用 `/root/rk3588-baseline-sasara` 的 Runtime 和测速程序，对两版模型各运行六组输入。把打印的 `results-flatten-*` 目录复制回电脑，然后用带 NumPy 的 Python 对拍。

```bash
flat_bundle="local/rknn-format/flatten-pOi8dA/board-flatten"
python "$flat_bundle/check.py" "$flat_bundle" /path/to/results-flatten-XXXXXX
```

`layout` 用例让每个输入元素都有不同的 FP16 值，可以发现展开顺序错误。重建 ONNX 和六组数据时，在含 PyTorch 和 ONNX 的环境中运行 `python -m edge.rk3588.compiler.tests.flatten <新目录>`。用 TPU-MLIR 导入后，沿用 `convert-top-to-rk`、`lower-rk-to-device` 和 `tools.compile_rknn`。

## 独立 MatMul 上板

把 `local/rknn-format/matmul-BiKDma/board-matmul/` 复制到 U 盘根目录。包内模型用工位 CNN 种子 0 的权重和偏置，将 `1×8192` 特征向量变成 `1×3` 分数。脚本沿用 `/root/rk3588-baseline-sasara` 的 Runtime 和测速程序。

```bash
cd /root
bash /run/media/sda1/board-matmul/run.sh
```

把脚本打印的 `results-matmul-*` 目录复制回电脑，用带 NumPy 的 Python 对拍两版输出。

```bash
matmul_bundle="local/rknn-format/matmul-BiKDma/board-matmul"
python "$matmul_bundle/check.py" "$matmul_bundle" /path/to/results-matmul-XXXXXX --atol 1e-3
```

六组用例包含全零、全一、边界元素、两段不同符号、渐变和固定随机。全零输入用于单独检验偏置。重建用例运行 `python -m edge.rk3588.compiler.tests.matmul <新目录>`，用 TPU-MLIR 导入 `matmul.onnx`，用 Toolkit2 编译 `folded.onnx` 生成同设备计划的对照。
