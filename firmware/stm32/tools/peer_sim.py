#!/usr/bin/env python3
"""PC 端 3588 模拟器：收 STM32 的 64x64 灰度帧并回一条结果。

用途：还没接 RK3588 时，先验证固件的采集、发送、超时和点灯。

    pip install pyserial
    python tools/peer_sim.py --port COM7 --baud 921600 --label cup --save last.pgm

收到每一帧会打印序号、均值/最值，并把最后一帧写成 PGM（任何看图软件都能开）。
"""

from __future__ import annotations

import argparse
import struct
import sys
import time

try:
    import serial
except ImportError:  # pragma: no cover
    print("缺少 pyserial：pip install pyserial", file=sys.stderr)
    raise SystemExit(1)

SOF = b"\xA5\x5A"
TYPE_IMG = 0x01
TYPE_RESULT = 0x10
TYPE_ERROR = 0x11
LABEL_NAME = {0: "empty", 1: "bottle", 2: "cup"}


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def save_pgm(path: str, payload: bytes, width: int, height: int) -> None:
    with open(path, "wb") as fh:
        fh.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        fh.write(payload)


def handle_frame(frame: bytes, args: argparse.Namespace) -> None:
    header, payload, crc_recv = frame
    ver, ftype, seq, length, m0, m1 = struct.unpack("<BBHHHH", header)
    if crc16(header + payload) != crc_recv:
        print(f"[!] CRC 不匹配 seq={seq}，丢弃")
        return
    if ftype != TYPE_IMG:
        print(f"[i] 收到 type=0x{ftype:02X} seq={seq}")
        return

    width, height = m0 or 64, m1 or 64
    if len(payload) != width * height:
        print(f"[!] 长度 {len(payload)} != {width}x{height}")
        return

    mean = sum(payload) / len(payload)
    lo, hi = min(payload), max(payload)
    print(f"[+] seq={seq} {width}x{height} mean={mean:.1f} min={lo} max={hi}")

    if args.save:
        save_pgm(args.save, payload, width, height)
        print(f"    已保存 {args.save}")

    if args.no_reply:
        print("    （--no-reply：故意不回包，用于验证超时）")
        return

    line = f"RESULT,{seq},{args.label},{args.score:.2f}\n".encode("ascii")
    args.ser.write(line)
    print(f"[<] {line.decode().strip()}")


def handle_text(args: argparse.Namespace, text: str) -> None:
    print(f"[i] {text}")
    if not text.startswith("TRIGGER,"):
        return
    seq = text.split(",", 1)[1].split(",")[0].strip()
    if args.no_reply:
        print("    （--no-reply：故意不回包，用于验证超时）")
        return
    line = f"RESULT,{seq},{args.label},{args.score:.2f}\n".encode("ascii")
    args.ser.write(line)
    print(f"[<] {line.decode().strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="STM32 串口链路 PC 模拟器")
    parser.add_argument("--port", required=True, help="串口，例如 COM7 或 /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--label", choices=sorted(LABEL_NAME.values()), default="cup")
    parser.add_argument("--score", type=float, default=0.92)
    parser.add_argument("--save", help="把最后一帧写成 PGM")
    parser.add_argument("--no-reply", action="store_true", help="只收不回，测试超时")
    args = parser.parse_args()

    args.ser = serial.Serial(args.port, args.baud, timeout=0.2)
    # 野火霸天虎的 CH340 带一键 ISP 电路：RTS 高会把 BOOT0 拉高，按复位就误进
    # bootloader。这里把 RTS 放低、DTR 保持释放，保证复位后正常跑用户程序。
    try:
        args.ser.dtr = True
        args.ser.rts = False
    except Exception:
        pass
    print(f"打开 {args.port} @ {args.baud}，等待 STM32 的帧…… Ctrl+C 退出")

    buf = bytearray()
    try:
        while True:
            chunk = args.ser.read(256)
            if not chunk:
                continue
            buf.extend(chunk)
            while True:
                if len(buf) < 2:
                    break
                idx = buf.find(SOF)
                if idx < 0:
                    # 没有帧头就把打印文本（HELLO/READY/PONG）挑出来
                    if b"\n" in buf:
                        line, _, rest = buf.partition(b"\n")
                        text = line.decode("ascii", "replace").strip()
                        if text:
                            handle_text(args, text)
                        buf = bytearray(rest)
                        continue
                    if len(buf) > 64:
                        buf.clear()
                    break
                if idx:
                    text = bytes(buf[:idx]).decode("ascii", "replace").strip()
                    if text:
                        handle_text(args, text)
                    del buf[:idx]

                if len(buf) < 12:
                    break
                header = bytes(buf[2:12])
                ver, ftype, seq, length, m0, m1 = struct.unpack("<BBHHHH", header)
                if ver != 1 or length > 8192:
                    del buf[:1]
                    continue
                total = 2 + 10 + length + 2
                if len(buf) < total:
                    break
                payload = bytes(buf[12 : 12 + length])
                crc_recv = struct.unpack("<H", bytes(buf[12 + length : total]))[0]
                del buf[:total]
                handle_frame((header, payload, crc_recv), args)
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        args.ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
