#!/usr/bin/env python3
"""PC 端 3588 模拟器：收 STM32 的 64x64 灰度帧并回一条结果。

用途：还没接 RK3588 时，先验证固件的采集、发送、超时和点灯。

    pip install pyserial
    python tools/peer_sim.py --port COM7 --baud 921600 --label cup --save last.pgm

收到每一帧会打印序号、均值/最值。启用 --save 后，每张图保存为时间戳命名的 PGM，
并更新 --save 指定的最新图像。
在 RK3588 上指定 --rknn-model 后，用板载 NPU 得到回包结果。
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import math
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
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
MAX_TEXT = 256


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def save_pgm(path: str, payload: bytes, width: int, height: int) -> Path:
    latest = Path(path)
    image = f"P5\n{width} {height}\n255\n".encode("ascii") + payload
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    archive = latest.with_name(f"{stamp}.pgm")
    duplicate = 0
    while True:
        try:
            archived_file = archive.open("xb")
            break
        except FileExistsError:
            duplicate += 1
            archive = latest.with_name(f"{stamp}-{duplicate}.pgm")

    try:
        with archived_file:
            archived_file.write(image)
    except OSError:
        archive.unlink(missing_ok=True)
        raise

    # Keep the previous latest image readable until its replacement is complete.
    temporary_file = NamedTemporaryFile(dir=latest.parent, prefix=f".{latest.name}.", delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            temporary_file.write(image)
        temporary_path.replace(latest)
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive


def send_reply(args: argparse.Namespace, line: str) -> None:
    args.ser.write((line + "\n").encode("ascii"))
    print(f"[<] {line}")


def handle_frame(frame: tuple[bytes, bytes, int], args: argparse.Namespace) -> bool:
    header, payload, crc_recv = frame
    ver, ftype, seq, length, m0, m1 = struct.unpack("<BBHHHH", header)
    if crc16(header + payload) != crc_recv:
        print(f"[!] CRC 不匹配 seq={seq}，丢弃")
        return False
    if ftype != TYPE_IMG:
        print(f"[i] 收到 type=0x{ftype:02X} seq={seq}")
        return True

    width, height = m0 or 64, m1 or 64
    if len(payload) != width * height:
        print(f"[!] 长度 {len(payload)} != {width}x{height}")
        return True

    mean = sum(payload) / len(payload)
    lo, hi = min(payload), max(payload)
    print(f"[+] seq={seq} {width}x{height} mean={mean:.1f} min={lo} max={hi}")

    if args.save:
        try:
            archive = save_pgm(args.save, payload, width, height)
        except OSError as exc:
            print(f"[!] 图像保存未完成 seq={seq}  {exc}")
        else:
            print(f"    已保存 {archive}")
            print(f"    已更新 {args.save}")

    label, score = args.label, args.score
    predictor = getattr(args, "predictor", None)
    if predictor is not None:
        started = time.perf_counter()
        try:
            logits = predictor.predict(payload, width, height)
        except (RuntimeError, ValueError) as exc:
            print(f"[!] NPU 推理失败 seq={seq}  {exc}")
            if not args.no_reply:
                send_reply(args, f"ERROR,{seq},INFER")
            return True
        elapsed = (time.perf_counter() - started) * 1000
        best = max(range(len(logits)), key=logits.__getitem__)
        label = LABEL_NAME[best]
        score = 1.0 / sum(math.exp(value - logits[best]) for value in logits)
        values = " ".join(f"{LABEL_NAME[i]}={value:+.6f}" for i, value in enumerate(logits))
        print(f"[NPU] seq={seq} {values} → {label} {score:.3f}，含预处理 {elapsed:.2f} ms")

    if args.no_reply:
        print("    （--no-reply：故意不回包，用于验证超时）")
        return True

    send_reply(args, f"RESULT,{seq},{label},{score:.2f}")
    return True


def handle_text(args: argparse.Namespace, text: str) -> None:
    print(f"[i] {text}")
    if not text.startswith("TRIGGER,"):
        return
    seq = text.split(",", 1)[1].split(",")[0].strip()
    if args.no_reply:
        print("    （--no-reply：故意不回包，用于验证超时）")
        return
    if getattr(args, "predictor", None) is not None:
        send_reply(args, f"ERROR,{seq},CAPTURE")
        return
    send_reply(args, f"RESULT,{seq},{args.label},{args.score:.2f}")


def handle_text_bytes(args: argparse.Namespace, data: bytes, recovering: bool) -> None:
    for line in data.split(b"\n"):
        line = line.strip()
        if not line or not all(0x20 <= byte < 0x7F for byte in line):
            continue
        if recovering and not (line.startswith((b"USBHOST,", b"HELLO,", b"TRIGGER,"))
                               or line in (b"PONG", b"READY")):
            continue
        handle_text(args, line.decode("ascii"))


def receive(args: argparse.Namespace) -> int:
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
    recovering = False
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
                    newline = buf.find(b"\n")
                    if newline >= 0:
                        handle_text_bytes(args, bytes(buf[:newline]), recovering)
                        del buf[:newline + 1]
                        continue
                    if len(buf) > MAX_TEXT:
                        # 帧头的 A5 可能单独落在这一批数据末尾。
                        buf[:] = SOF[:1] if buf.endswith(SOF[:1]) else b""
                    break
                if idx:
                    handle_text_bytes(args, bytes(buf[:idx]), recovering)
                    del buf[:idx]

                if len(buf) < 12:
                    break
                header = bytes(buf[2:12])
                ver, ftype, seq, length, m0, m1 = struct.unpack("<BBHHHH", header)
                wrong_image_size = ftype == TYPE_IMG and length != (m0 or 64) * (m1 or 64)
                unknown_frame = recovering and ftype != TYPE_IMG
                if ver != 1 or length > 8192 or wrong_image_size or unknown_frame:
                    if wrong_image_size and not recovering:
                        print(f"[!] 图像帧头的长度与尺寸不符 seq={seq}，重新同步")
                    del buf[:len(SOF)]
                    recovering = True
                    continue
                total = 2 + 10 + length + 2
                if len(buf) < total:
                    break
                payload = bytes(buf[12 : 12 + length])
                crc_recv = struct.unpack("<H", bytes(buf[12 + length : total]))[0]
                if handle_frame((header, payload, crc_recv), args):
                    del buf[:total]
                    recovering = False
                else:
                    # 有字节丢失时，预计帧尾可能已经包含下一帧的帧头。
                    del buf[:len(SOF)]
                    recovering = True
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        args.ser.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="STM32 串口收图与回包")
    parser.add_argument("--port", required=True, help="串口，例如 COM7 或 /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--label", choices=sorted(LABEL_NAME.values()), default="cup")
    parser.add_argument("--score", type=float, default=0.92)
    parser.add_argument("--save", help="最新 PGM 的路径，每帧也会在同目录按时间戳保存")
    parser.add_argument("--no-reply", action="store_true", help="只收不回，测试超时")
    parser.add_argument("--rknn-model", type=Path, help="在 RK3588 上运行的三分类 RKNN 模型")
    parser.add_argument("--rknn-library", type=Path,
                        default=Path(__file__).resolve().parent / "lib" / "librknnrt.so",
                        help="RKNN Runtime 共享库路径")
    args = parser.parse_args()

    with ExitStack() as resources:
        args.predictor = None
        if args.rknn_model is not None:
            from rknn_infer import RknnPredictor

            try:
                args.predictor = RknnPredictor(args.rknn_model, args.rknn_library)
            except (AttributeError, OSError, RuntimeError, ValueError) as exc:
                parser.error(f"NPU 模型初始化失败，{exc}")
            resources.callback(args.predictor.close)
            print(f"NPU 核 0 已加载模型 {args.rknn_model}")
        return receive(args)


if __name__ == "__main__":
    raise SystemExit(main())
