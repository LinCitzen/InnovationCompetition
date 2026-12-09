#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf '用法为 bash make-rk3588-kit.sh 输出目录 pyserial-3.5-py2.py3-none-any.whl\n' >&2
    exit 2
fi

tool_dir=$(cd -- "$(dirname -- "$0")" && pwd)
output=$1
wheel=$2
if [[ ! -s "$wheel" || "$(basename -- "$wheel")" != pyserial-3.5-py2.py3-none-any.whl ]]; then
    printf '请指定 pyserial 3.5 的通用 wheel 文件。\n' >&2
    exit 2
fi
if [[ -e "$output" || -L "$output" ]]; then
    printf '输出目录已存在 %s\n' "$output" >&2
    exit 2
fi

parent=$(dirname -- "$output")
mkdir -p -- "$parent"
staging=$(mktemp -d "$parent/.rk3588-stm32.XXXXXX")
trap 'rm -r -- "$staging"' EXIT

mkdir "$staging/ch341-pty" "$staging/lib"
cp -- "$wheel" "$tool_dir/peer_sim.py" "$tool_dir/rknn_infer.py" "$tool_dir/rk3588/run.sh" "$staging/"
cp -- "$tool_dir/rk3588/ch341-pty/"{ch341_pty.py,LICENSE,NOTICE.md} "$staging/ch341-pty/"
mv -nT -- "$staging" "$output"
if [[ -d "$staging" ]]; then
    printf '输出目录已存在 %s\n' "$output" >&2
    exit 2
fi
trap - EXIT
printf '已生成 %s\n' "$output"
