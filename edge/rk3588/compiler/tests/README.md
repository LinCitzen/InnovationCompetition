# 单层 Conv2d 对拍

第一批用例沿用工位模型的卷积层。输入为 `1×1×64×64`，权重为 `8×1×3×3`，步长为 1，四边各补 1，偏置为 `none`。用种子 0 初始化同一份权重，再用单层 PyTorch `Conv2d` 计算每个样例的参考输出。

六组输入是全零、全一、中心单点、左上角单点、渐变和固定种子的随机图。每组保存 NCHW 和 NHWC 两种输入，以及原始卷积输出 `expected_conv_nchw.npy` 和经过 ReLU 的输出 `expected_relu_nchw.npy`。权重共用 `weight_oihw.npy`，配置和用例名记在 `manifest.json`。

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

## 命令组装单元测试

在实验工作树根目录执行下面的命令。测试用两段示例命令核对对齐、任务记录和地址引用的位置，并检查越界引用会报错。这组测试验证组装逻辑，真机多任务执行需要单独验收。

```bash
python -B -m unittest -v edge.rk3588.compiler.tests.test_program
```
