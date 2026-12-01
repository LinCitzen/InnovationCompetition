#!/usr/bin/env python3
"""RK3588 侧串口桥：收到触发后拍 USB 摄像头 -> 推理 -> 回结果。

默认配合 HZF-5M-93（OV5693，USB UVC）摄像头，摄像头插在 3588 的 USB 口上：

    pip install pyserial numpy opencv-python
    python edge/rk3588/serial_bridge.py --port /dev/ttyS3 --camera 0

也兼容 STM32 自己采集后发来的 64×64 灰度二进制帧（DVP 摄像头模式）。

模型默认用 `workstation/model.py` 里的 `WorkstationCNN`。没有训练权重时，
加 `--weights` 指向 .pt 文件；只想先跑通链路就加 `--fake cup`，固定回一类。
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

try:
    import serial
except ImportError:  # pragma: no cover
    print("缺少 pyserial：pip install pyserial", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "edge" / "rk3588"))

IMAGE_SIZE = 64
CLASS_NAMES = ("empty", "bottle", "cup")

SOF = b"\xA5\x5A"
TYPE_IMG = 0x01
TYPE_RESULT = 0x10
TYPE_ERROR = 0x11
ERROR_CODES = {"CAPTURE": 1, "INFER": 2, "TIMEOUT": 3}


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


class Camera:
    """USB UVC 摄像头：取一帧，裁中间正方形，缩成 64×64 灰度。"""

    def __init__(self, index: int) -> None:
        try:
            import cv2
        except ImportError:
            print("没有 opencv：pip install opencv-python", file=sys.stderr)
            raise SystemExit(1)
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            print(f"打不开摄像头 /dev/video{index}", file=sys.stderr)
            raise SystemExit(1)
        # MJPEG 才能到 30fps；YUY2 在 1280x720 只有 10fps
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(5):  # 丢掉自动曝光收敛前的几帧
            self.cap.read()

    def gray64(self) -> bytes:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("摄像头没有返回画面")
        height, width = frame.shape[:2]
        side = min(height, width)
        y0 = (height - side) // 2
        x0 = (width - side) // 2
        crop = frame[y0 : y0 + side, x0 : x0 + side]
        gray = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2GRAY)
        small = self.cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=self.cv2.INTER_AREA)
        return small.tobytes()


class Predictor:
    """把 4096 字节灰度图变成类别名和置信度。"""

    def __init__(self, weights: str | None, fake: str | None) -> None:
        self.fake = fake
        self.model = None
        if fake:
            return
        try:
            import torch
        except ImportError:
            print("没有 torch：用 --fake 先跑链路，或安装 torch", file=sys.stderr)
            raise SystemExit(1)
        self.torch = torch
        from workstation.model import WorkstationCNN

        self.model = WorkstationCNN().eval()
        if weights:
            state = torch.load(weights, map_location="cpu")
            self.model.load_state_dict(state)
            print(f"已加载权重 {weights}")
        else:
            print("[!] 未提供 --weights，模型是随机初始化的，结果仅供链路验证")

    def __call__(self, payload: bytes, width: int, height: int) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        if self.fake:
            label = CLASS_NAMES.index(self.fake)
            return label, 0.99, time.perf_counter() - t0
        if width != IMAGE_SIZE or height != IMAGE_SIZE:
            raise ValueError(f"模型要 {IMAGE_SIZE}x{IMAGE_SIZE}，收到 {width}x{height}")
        image = np.frombuffer(payload, dtype=np.uint8).astype(np.float32) / 255.0
        tensor = self.torch.from_numpy(image).reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)
        with self.torch.inference_mode():
            logits = self.model(tensor)[0]
            probs = self.torch.softmax(logits, dim=0)
            score, label = float(probs.max()), int(probs.argmax())
        return label, score, time.perf_counter() - t0


def reply_result(ser: "serial.Serial", seq: int, label: int, score: float) -> None:
    line = f"RESULT,{seq},{CLASS_NAMES[label]},{score:.2f}\n".encode("ascii")
    ser.write(line)
    print(f"[<] {line.decode().strip()}")


def reply_error(ser: "serial.Serial", seq: int, code: str) -> None:
    line = f"ERROR,{seq},{code}\n".encode("ascii")
    ser.write(line)
    print(f"[<] {line.decode().strip()}")


def on_image(predictor: Predictor, ser: "serial.Serial", seq: int, payload: bytes,
             width: int, height: int) -> None:
    try:
        label, score, cost = predictor(payload, width, height)
    except Exception as exc:  # noqa: BLE001
        print(f"[!] 推理失败 seq={seq}: {exc}")
        reply_error(ser, seq, "INFER")
        return
    mean = sum(payload) / len(payload)
    print(f"[+] seq={seq} mean={mean:.1f} -> {CLASS_NAMES[label]} {score:.2f} ({cost * 1000:.1f} ms)")
    reply_result(ser, seq, label, score)


def run(ser: "serial.Serial", predictor: Predictor, camera: Camera | None) -> None:
    buf = bytearray()
    while True:
        chunk = ser.read(512)
        if not chunk:
            continue
        buf.extend(chunk)

        while True:
            idx = buf.find(SOF)
            if idx < 0:
                if b"\n" in buf:
                    line, _, rest = buf.partition(b"\n")
                    text = line.decode("ascii", "replace").strip()
                    buf = bytearray(rest)
                    if text:
                        handle_text(predictor, ser, camera, text)
                    continue
                if len(buf) > 64:
                    buf.clear()
                break
            if idx:
                text = bytes(buf[:idx]).decode("ascii", "replace").strip()
                if text:
                    print(f"[i] {text}")
                del buf[:idx]

            if len(buf) < 12:
                break
            ver, ftype, seq, length, m0, m1 = struct.unpack("<BBHHHH", bytes(buf[2:12]))
            if ver != 1 or length > 8192:
                del buf[:1]
                continue
            total = 2 + 10 + length + 2
            if len(buf) < total:
                break
            header = bytes(buf[2:12])
            payload = bytes(buf[12 : 12 + length])
            crc_recv = struct.unpack("<H", bytes(buf[12 + length : total]))[0]
            del buf[:total]
            if crc16(header + payload) != crc_recv:
                print(f"[!] CRC 错 seq={seq}，丢弃")
                continue
            if ftype == TYPE_IMG:
                on_image(predictor, ser, seq, payload, m0 or 64, m1 or 64)
            else:
                print(f"[i] type=0x{ftype:02X} seq={seq} len={length}")


def handle_text(predictor: Predictor, ser: "serial.Serial",
                camera: Camera | None, text: str) -> None:
    parts = text.split(",")
    if parts[0] == "PING":
        ser.write(b"PONG\n")
        print("[<] PONG")
    elif parts[0] == "TRIGGER" and len(parts) >= 2:
        seq = int(parts[1])
        if camera is None:
            print("[i] 没有 --camera：只能回固定结果或错误")
            if predictor.fake:
                reply_result(ser, seq, CLASS_NAMES.index(predictor.fake), 0.5)
            else:
                reply_error(ser, seq, "CAPTURE")
            return
        try:
            payload = camera.gray64()
        except Exception as exc:  # noqa: BLE001
            print(f"[!] 拍照失败 seq={seq}: {exc}")
            reply_error(ser, seq, "CAPTURE")
            return
        on_image(predictor, ser, seq, payload, IMAGE_SIZE, IMAGE_SIZE)
    else:
        print(f"[i] {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description="RK3588 串口推理桥")
    parser.add_argument("--port", required=True, help="/dev/ttyS3、/dev/ttyUSB0 等")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--weights", help="WorkstationCNN 的 .pt 权重")
    parser.add_argument("--fake", choices=CLASS_NAMES, help="不推理，固定回这一类")
    parser.add_argument("--camera", type=int, help="USB 摄像头编号，例如 0 表示 /dev/video0")
    args = parser.parse_args()

    predictor = Predictor(args.weights, args.fake)
    camera = Camera(args.camera) if args.camera is not None else None
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    # 若 3588 通过霸天虎板载 CH340 连接，RTS 高会把 BOOT0 拉高，复位就进
    # bootloader；这里把 RTS 放低，保证 STM32 复位后跑用户程序。
    try:
        ser.dtr = True
        ser.rts = False
    except Exception:
        pass
    if camera is None:
        print(f"打开 {args.port} @ {args.baud}，等待 STM32 的图像帧…… Ctrl+C 退出")
    else:
        print(f"打开 {args.port} @ {args.baud}，摄像头 /dev/video{args.camera}，等待 TRIGGER……")
    try:
        run(ser, predictor, camera)
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
