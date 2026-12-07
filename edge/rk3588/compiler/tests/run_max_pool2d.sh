#!/usr/bin/env bash
# Run the official and independently written models from the same bundle.
set -euo pipefail
export LC_ALL=C

bundle_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
runtime_dir="$(cd -- "${1:-/root/rk3588-baseline-sasara}" && pwd -P)"
benchmark="$runtime_dir/rknn_benchmark"

if [[ ! -x "$benchmark" ]]; then
  printf '找不到可执行的测速程序 %s\n' "$benchmark" >&2
  exit 1
fi
(
  cd -- "$bundle_dir"
  sha256sum -c --quiet SHA256SUMS
)

model_stem=max_pool
if [[ -f "$bundle_dir/operator.txt" ]]; then
  IFS= read -r model_stem < "$bundle_dir/operator.txt"
fi
if [[ ! "$model_stem" =~ ^[a-z][a-z0-9_]*$ ]]; then
  printf '模型文件名前缀无效 %s\n' "$model_stem" >&2
  exit 1
fi

mapfile -t cases < "$bundle_dir/cases.txt"
if (( ${#cases[@]} == 0 )); then
  printf '用例列表为空\n' >&2
  exit 1
fi
for sample in "${cases[@]}"; do
  if [[ ! "$sample" =~ ^[A-Za-z0-9_]+$ ]]; then
    printf '用例名无效 %s\n' "$sample" >&2
    exit 1
  fi
done

export LD_LIBRARY_PATH="$runtime_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
results="$(mktemp -d "$PWD/results-${model_stem//_/}-XXXXXX")"
cp -- "$bundle_dir/SHA256SUMS" "$results/models-and-inputs.SHA256SUMS"
printf '输出目录 %s\n' "$results"

status=0
for variant in official writer; do
  for sample in "${cases[@]}"; do
    sample_dir="$results/$variant/$sample"
    input_path="$bundle_dir/inputs/$sample/input.npy"
    if [[ ! -f "$input_path" ]]; then
      input_path="$bundle_dir/inputs/$sample/input_nhwc.npy"
    fi
    mkdir -p -- "$sample_dir"
    if (
      cd -- "$sample_dir" &&
        "$benchmark" "$bundle_dir/${model_stem}_$variant.rknn" \
          "$input_path" 1 1 > benchmark.log 2>&1 &&
        test -s rt_output0.npy
    ); then
      printf '已保存 %s/%s\n' "$variant" "$sample"
    else
      printf '运行失败 %s/%s，查看 %s/benchmark.log\n' "$variant" "$sample" "$sample_dir" >&2
      status=1
    fi
  done
done
exit "$status"
