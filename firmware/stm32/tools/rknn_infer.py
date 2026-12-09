"""Persistent RK3588 Runtime session for the 64×64 workstation classifier."""

from __future__ import annotations

import ctypes as C
import math
from pathlib import Path
import struct


# Types and constants match the arm64 rknn_api.h bundled with Runtime 2.5.0.
_Context = C.c_uint64
_RKNN_QUERY_IN_OUT_NUM = 0
_RKNN_QUERY_INPUT_ATTR = 1
_RKNN_QUERY_OUTPUT_ATTR = 2
_RKNN_TENSOR_FLOAT32 = 0
_RKNN_TENSOR_NCHW = 0
_RKNN_TENSOR_NHWC = 1
_RKNN_NPU_CORE_0 = 1


class _InputOutputCount(C.Structure):
    _fields_ = [("n_input", C.c_uint32), ("n_output", C.c_uint32)]


class _TensorAttributes(C.Structure):
    _fields_ = [
        ("index", C.c_uint32),
        ("n_dims", C.c_uint32),
        ("dims", C.c_uint32 * 16),
        ("name", C.c_char * 256),
        ("n_elems", C.c_uint32),
        ("size", C.c_uint32),
        ("fmt", C.c_int),
        ("type", C.c_int),
        ("qnt_type", C.c_int),
        ("fl", C.c_int8),
        ("zp", C.c_int32),
        ("scale", C.c_float),
        ("w_stride", C.c_uint32),
        ("size_with_stride", C.c_uint32),
        ("pass_through", C.c_uint8),
        ("h_stride", C.c_uint32),
    ]


class _Input(C.Structure):
    _fields_ = [
        ("index", C.c_uint32),
        ("buf", C.c_void_p),
        ("size", C.c_uint32),
        ("pass_through", C.c_uint8),
        ("type", C.c_int),
        ("fmt", C.c_int),
    ]


class _Output(C.Structure):
    _fields_ = [
        ("want_float", C.c_uint8),
        ("is_prealloc", C.c_uint8),
        ("index", C.c_uint32),
        ("buf", C.c_void_p),
        ("size", C.c_uint32),
    ]


def _check(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} 返回 {status}")


class RknnPredictor:
    def __init__(self, model: Path, library: Path) -> None:
        if C.sizeof(C.c_void_p) != 8:
            raise RuntimeError("RKNN Runtime 需要 64 位 Python")
        self._runtime = C.CDLL(str(library.resolve()))
        for name, arguments in (
            ("rknn_init", (C.POINTER(_Context), C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p)),
            ("rknn_destroy", (_Context,)),
            ("rknn_set_core_mask", (_Context, C.c_int)),
            ("rknn_query", (_Context, C.c_int, C.c_void_p, C.c_uint32)),
            ("rknn_inputs_set", (_Context, C.c_uint32, C.POINTER(_Input))),
            ("rknn_run", (_Context, C.c_void_p)),
            ("rknn_outputs_get", (_Context, C.c_uint32, C.POINTER(_Output), C.c_void_p)),
            ("rknn_outputs_release", (_Context, C.c_uint32, C.POINTER(_Output))),
        ):
            function = getattr(self._runtime, name)
            function.argtypes = arguments
            function.restype = C.c_int

        data = model.read_bytes()
        if not data:
            raise ValueError(f"模型文件为空 {model}")
        self._model = C.create_string_buffer(data, len(data))
        context = _Context()
        _check("rknn_init", self._runtime.rknn_init(C.byref(context), self._model, len(data), 0, None))
        self._context = context
        try:
            _check("rknn_set_core_mask", self._runtime.rknn_set_core_mask(context, _RKNN_NPU_CORE_0))
            self._validate_model()
        except BaseException:
            self.close()
            raise

    def _validate_model(self) -> None:
        counts = _InputOutputCount()
        _check("rknn_query(IN_OUT_NUM)", self._runtime.rknn_query(
            self._context, _RKNN_QUERY_IN_OUT_NUM, C.byref(counts), C.sizeof(counts),
        ))
        if (counts.n_input, counts.n_output) != (1, 1):
            raise ValueError("工位模型应包含一个输入张量和一个输出张量")

        input_attr = _TensorAttributes()
        output_attr = _TensorAttributes()
        for command, attr in ((_RKNN_QUERY_INPUT_ATTR, input_attr),
                              (_RKNN_QUERY_OUTPUT_ATTR, output_attr)):
            _check(f"rknn_query({command})", self._runtime.rknn_query(
                self._context, command, C.byref(attr), C.sizeof(attr),
            ))
        expected_shape = {
            _RKNN_TENSOR_NHWC: (1, 64, 64, 1),
            _RKNN_TENSOR_NCHW: (1, 1, 64, 64),
        }.get(input_attr.fmt)
        shape = tuple(input_attr.dims[:input_attr.n_dims])
        if shape != expected_shape or output_attr.n_elems != 3:
            raise ValueError(f"工位模型应接收一张 64×64 灰度图并输出三个分数，实际为 {shape} → {output_attr.n_elems}")

    def predict(self, payload: bytes, width: int, height: int) -> tuple[float, float, float]:
        if (width, height, len(payload)) != (64, 64, 4096):
            raise ValueError("工位模型需要 64×64 的单通道图像")
        if self._context is None:
            raise RuntimeError("RKNN Runtime 已关闭")

        # Same normalized float32 NHWC input as the single-PGM board check.
        data = struct.pack("=4096f", *(value / 255.0 for value in payload))
        buffer = C.create_string_buffer(data, len(data))
        tensor = _Input(buf=C.addressof(buffer), size=len(data),
                        type=_RKNN_TENSOR_FLOAT32, fmt=_RKNN_TENSOR_NHWC)
        _check("rknn_inputs_set", self._runtime.rknn_inputs_set(self._context, 1, C.byref(tensor)))
        _check("rknn_run", self._runtime.rknn_run(self._context, None))

        output = _Output(want_float=1)
        _check("rknn_outputs_get", self._runtime.rknn_outputs_get(
            self._context, 1, C.byref(output), None,
        ))
        try:
            if not output.buf or output.size < struct.calcsize("=3f"):
                raise RuntimeError("Runtime 输出缓冲区缺少三个 float32 分数")
            scores = struct.unpack("=3f", C.string_at(output.buf, struct.calcsize("=3f")))
        finally:
            _check("rknn_outputs_release", self._runtime.rknn_outputs_release(
                self._context, 1, C.byref(output),
            ))
        if not all(math.isfinite(score) for score in scores):
            raise RuntimeError("模型输出包含非有限值")
        return scores

    def close(self) -> None:
        if self._context is not None:
            context = self._context
            self._context = None
            _check("rknn_destroy", self._runtime.rknn_destroy(context))
