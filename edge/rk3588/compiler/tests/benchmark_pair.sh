#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
  printf '%s\n' '用法 bash benchmark_pair.sh 官方模型或目录 自研模型或目录 [轮数 [每次计时次数 [测速例程目录]]]'
  printf '%s\n' '传入目录时使用其中的 conv_relu.rknn。用例清单和输入位于官方模型所在目录。'
  printf '%s\n' '默认 6 轮，每次计时 100 次，测速例程位于 /root/rk3588-baseline-sasara。'
}

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if (( $# < 2 || $# > 5 )); then
  usage >&2
  exit 2
fi

rounds=${3:-6}
iterations=${4:-100}
if ! [[ "$rounds" =~ ^[1-9][0-9]{0,9}$ && "$iterations" =~ ^[1-9][0-9]{0,9}$ ]] ||
   (( iterations > 2147483647 )); then
  fail '请指定正整数轮数和每次计时次数。'
fi

model_path() {
  local path="$1" directory
  if [[ -d "$path" ]]; then
    path="$path/conv_relu.rknn"
  fi
  directory="$(cd -- "$(dirname -- "$path")" && pwd -P)" || return 1
  printf '%s/%s\n' "$directory" "$(basename -- "$path")"
}

official_model="$(model_path "$1")"
writer_model="$(model_path "$2")"
official_dir="${official_model%/*}"
runtime_dir="$(cd -- "${5:-/root/rk3588-baseline-sasara}" && pwd -P)"
benchmark="$runtime_dir/rknn_benchmark"
case_file="$official_dir/cases.txt"
declare -A models=(
  [official]="$official_model"
  [writer]="$writer_model"
)
[[ -x "$benchmark" ]] || fail "找不到可执行的测速程序 $benchmark"
for file in "$case_file" "${models[official]}" "${models[writer]}"; do
  [[ -f "$file" && -r "$file" && -s "$file" ]] || fail "缺少输入文件 $file"
done

cases=()
declare -A inputs=()
while IFS= read -r sample || [[ -n "$sample" ]]; do
  sample=${sample%$'\r'}
  [[ "$sample" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || fail "用例名无效 $sample"
  [[ -z "${inputs[$sample]:-}" ]] || fail "用例重复 $sample"
  inputs[$sample]="$official_dir/inputs/$sample/input_nhwc.npy"
  [[ -r "${inputs[$sample]}" && -s "${inputs[$sample]}" ]] || fail "缺少输入 ${inputs[$sample]}"
  cases+=("$sample")
done < "$case_file"
(( ${#cases[@]} > 0 )) || fail "用例列表为空 $case_file"

export LD_LIBRARY_PATH="$runtime_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
results="$(mktemp -d "$PWD/results-ab-XXXXXX")"
measurements="$results/measurements.tsv"
printf '结果目录 %s\n' "$results"
{
  printf 'rounds=%s\niterations=%s\ncore_mask=1\n' "$rounds" "$iterations"
  sha256sum -- "$benchmark" "${models[official]}" "${models[writer]}" "$case_file"
  for sample in "${cases[@]}"; do
    sha256sum -- "${inputs[$sample]}"
  done
} > "$results/config.txt"
printf 'round\tcase\tmodel\tposition\tcalls\tmean_us\n' > "$measurements"

mean_latency() {
  awk -v expected="$iterations" '
    /^Begin perf/ { timed = 1 }
    timed && /^[[:space:]]*[0-9]+: Elapse Time =/ { calls++ }
    $1 == "Avg" && $2 == "Time" && $4 == "Avg" && $5 == "FPS" && $6 == "=" &&
        $7 ~ /^[0-9]+([.][0-9]+)?$/ { fps = $7; summaries++ }
    END {
      if (calls != expected || summaries != 1 || fps <= 0) exit 1
      # Avg Time has two decimal places in ms. Avg FPS retains more precision.
      printf "%.6f\n", 1000000 / fps
    }
  ' "$1"
}

for ((round = 1; round <= rounds; round++)); do
  order=(official writer)
  if (( round % 2 == 0 )); then
    order=(writer official)
  fi
  printf -v round_dir 'round-%02d' "$round"
  printf '第 %d/%d 轮，先运行 %s\n' "$round" "$rounds" "${order[0]}"
  for sample in "${cases[@]}"; do
    for index in "${!order[@]}"; do
      variant=${order[$index]}
      trial_dir="$results/$round_dir/$sample/$variant"
      mkdir -p -- "$trial_dir"
      if ! (
        cd -- "$trial_dir" &&
          "$benchmark" "${models[$variant]}" "${inputs[$sample]}" "$iterations" 1 > benchmark.log 2>&1 &&
          test -s rt_output0.npy
      ); then
        fail "运行失败，请查看 $trial_dir/benchmark.log"
      fi
      latency="$(mean_latency "$trial_dir/benchmark.log")" ||
        fail "测速记录不完整，请查看 $trial_dir/benchmark.log"
      printf '%d\t%s\t%s\t%d\t%s\t%s\n' \
        "$round" "$sample" "$variant" "$((index + 1))" "$iterations" "$latency" >> "$measurements"
    done
  done
done

awk -F '\t' '
  function row(sample, calls, sdk_time, writer_time,   sdk_mean, writer_mean) {
    sdk_mean = sdk_time / calls
    writer_mean = writer_time / calls
    printf "%s\t%d\t%.3f\t%.3f\t%+.3f\t%+.2f\n", sample, calls, sdk_mean, writer_mean,
           writer_mean - sdk_mean, 100 * (writer_mean / sdk_mean - 1)
  }
  NR == 1 { next }
  {
    if (!($2 in seen)) {
      names[++count] = $2
      seen[$2] = 1
    }
    total_us = $5 * $6
    times[$2, $3] += total_us
    calls_per_model[$2, $3] += $5
    all_times[$3] += total_us
    all_calls[$3] += $5
  }
  END {
    print "case\tcalls_per_model\tofficial_mean_us\twriter_mean_us\twriter_minus_official_us\twriter_vs_official_pct"
    for (i = 1; i <= count; i++) {
      name = names[i]
      row(name, calls_per_model[name, "official"], times[name, "official"], times[name, "writer"])
    }
    row("overall", all_calls["official"], all_times["official"], all_times["writer"])
  }
' "$measurements" | tee "$results/summary.tsv"
printf '汇总已保存到 %s\n' "$results/summary.tsv"
