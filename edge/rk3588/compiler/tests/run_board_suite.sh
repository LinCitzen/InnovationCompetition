#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  printf '%s\n' '用法 bash run.sh [测速例程目录]'
  printf '%s\n' '结果保存在当前目录下的 results-board-suite-*。'
  exit 0
fi
if (( $# > 1 )); then
  printf '%s\n' '用法 bash run.sh [测速例程目录]' >&2
  exit 2
fi

bundle="$(cd -- "$(dirname -- "$0")" && pwd -P)"
runtime_path="${1:-/root/rk3588-baseline-sasara}"
if ! runtime="$(cd -- "$runtime_path" && pwd -P)" || [[ ! -x "$runtime/rknn_benchmark" ]]; then
  printf '找不到可执行的测速程序 %s/rknn_benchmark\n' "$runtime_path" >&2
  exit 1
fi

default_suites=(maxpool flatten matmul conv-tiling conv-stride2-relu conv-stride2-plain)
suites=("${default_suites[@]}")
if [[ -e "$bundle/suites.txt" ]]; then
  mapfile -t suites < "$bundle/suites.txt"
  if (( ${#suites[@]} == 0 )); then
    printf '测试组清单为空 %s/suites.txt\n' "$bundle" >&2
    exit 2
  fi
  declare -A available=()
  for suite in "${default_suites[@]}"; do
    available["$suite"]=1
  done
  for suite in "${suites[@]}"; do
    if [[ ! "$suite" =~ ^[a-z0-9-]+$ || ${available[$suite]:-0} != 1 ]]; then
      printf '未知或重复的测试组 %s\n' "$suite" >&2
      exit 2
    fi
    available["$suite"]=0
  done
fi

results="$(mktemp -d "$PWD/results-board-suite-XXXXXX")"
summary="$results/run-summary.tsv"
printf 'suite\tstatus\texit_code\toutputs\tlog\n' > "$summary"
printf '总结果目录 %s\n' "$results"
shopt -s nullglob
status=0

run_suite() {
  local suite="$1"
  shift
  local directory="$results/$suite"
  local code=0 outcome=OK outputs=
  mkdir -- "$directory"

  printf '\n[%s]\n' "$suite"
  (cd -- "$directory" && "$@") 2>&1 | tee "$directory/run.log" || code=$?

  local output_dirs=("$directory"/results-*/)
  if (( ${#output_dirs[@]} == 1 )); then
    outputs="${output_dirs[0]#"$results/"}"
    outputs="${outputs%/}"
  elif (( code == 0 )); then
    printf '预期生成一个结果目录，实际找到 %s 个\n' "${#output_dirs[@]}" |
      tee -a "$directory/run.log"
    code=1
  fi
  if (( code != 0 )); then
    outcome=FAIL
    status=1
  fi
  printf '%s\t%s\t%s\t%s\t%s/run.log\n' "$suite" "$outcome" "$code" "$outputs" "$suite" >> "$summary"
  printf '%s %s，日志 %s/run.log\n' "$outcome" "$suite" "$directory"
}

run_checked() {
  local directory="$1"
  shift
  (cd -- "$directory" && sha256sum --quiet -c SHA256SUMS) && "$@"
}

for suite in "${suites[@]}"; do
  case "$suite" in
    maxpool|flatten|matmul)
      run_suite "$suite" bash "$bundle/board-$suite/run.sh" "$runtime"
      ;;
    conv-tiling)
      tiling="$bundle/board-conv-tiling-ab"
      run_suite "$suite" run_checked "$tiling" \
        bash "$tiling/benchmark_pair.sh" "$tiling/untiled" "$tiling/tiled" 6 100 "$runtime"
      ;;
    conv-stride2-relu|conv-stride2-plain)
      stride2="$bundle/board-conv-stride2"
      variant="${suite#conv-stride2-}"
      run_suite "$suite" run_checked "$stride2" bash "$stride2/$variant/run.sh" "$runtime"
      ;;
  esac
done

printf '\n运行汇总 %s\n' "$summary"
cat -- "$summary"
printf '复制整个结果目录回电脑进行数值对拍 %s\n' "$results"
exit "$status"
