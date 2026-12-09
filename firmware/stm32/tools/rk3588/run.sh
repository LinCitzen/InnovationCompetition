#!/usr/bin/env bash
set -euo pipefail

kit=$(cd -- "$(dirname -- "$0")" && pwd)
if (( $# < 2 || $# > 4 )) || { (( $# > 2 )) && [[ "$3" != --npu ]]; }; then
    printf '用法为 bash run.sh USB端口 波特率 [--npu [模型路径]]\n' >&2
    exit 2
fi
usb_port=$1
baud=$2

serial_wheel=pyserial-3.5-py2.py3-none-any.whl
if [[ -r "$kit/$serial_wheel" ]]; then
    export PYTHONPATH="$kit/$serial_wheel${PYTHONPATH:+:$PYTHONPATH}"
fi
if ! python3 -B -c 'from serial import Serial' >/dev/null 2>&1; then
    printf '缺少 pyserial，请把 %s 放在脚本同目录。\n' "$serial_wheel" >&2
    exit 1
fi

preview_dir=${STM32_PREVIEW_DIR:-$HOME/rk-preview}
receiver=(python3 -B -u "$kit/peer_sim.py" --baud "$baud" --save "$preview_dir/last.pgm")
if [[ "${3:-}" == --npu ]]; then
    model=${4:-"$kit/pool-view.rknn"}
    library="$kit/lib/librknnrt.so"
    for file in "$model" "$library"; do
        if [[ ! -s "$file" ]]; then
            printf 'NPU 模式缺少 %s\n' "$file" >&2
            exit 1
        fi
    done
    receiver+=(--rknn-model "$model" --rknn-library "$library")
fi

mkdir -p -- "$preview_dir"
bridge_log="$preview_dir/bridge.log"
runtime=$(mktemp -d)
bridge_pid=

cleanup() {
    if [[ -n "$bridge_pid" ]]; then
        kill "$bridge_pid" 2>/dev/null || true
        wait "$bridge_pid" 2>/dev/null || true
    fi
    rm -f -- "$runtime/serial" "$runtime/ch341_pty.pid"
    rmdir -- "$runtime"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

virtual_port="$runtime/serial"
BAUD="$baud" LINK="$virtual_port" CH341_USB_PORT="$usb_port" STATS_SECS=60 \
    python3 -B -u "$kit/ch341-pty/ch341_pty.py" > "$bridge_log" 2>&1 &
bridge_pid=$!
for ((attempt = 0; attempt < 50; attempt++)); do
    [[ -e "$virtual_port" ]] && break
    kill -0 "$bridge_pid" 2>/dev/null || break
    sleep 0.1
done

cat -- "$bridge_log"
if [[ ! -e "$virtual_port" ]]; then
    printf 'CH340 未打开，请核对 RK3588 上的 USB 端口 %s 和设备权限。\n' "$usb_port" >&2
    exit 1
fi

python3 -B -u - "$virtual_port" "$baud" <<'PY'
import sys
import time

import serial

with serial.Serial(sys.argv[1], int(sys.argv[2]), timeout=0.2) as port:
    port.write(b"PING\n")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if port.readline().strip() == b"PONG":
            print("PING → PONG 通过")
            break
    else:
        print("两秒内未收到 PONG。可以继续按键测试。")
PY

if ! "${receiver[@]}" --port "$virtual_port"; then
    cat -- "$bridge_log" >&2
    exit 1
fi
