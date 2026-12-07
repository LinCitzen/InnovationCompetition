"""Read an entry function and its constant weights for device code generation."""

from contextlib import contextmanager
from io import BytesIO
import subprocess
from zipfile import BadZipFile

import numpy as np


def run_rk_opt(path, rk_opt, *passes):
    command = [str(rk_opt.resolve()), "--allow-unregistered-dialect",
               "--mlir-print-debuginfo", *passes, str(path)]
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout


@contextmanager
def device_function(text):
    import tpu_mlir  # 初始化发行包中的 MLIR Python 绑定
    from mlir import ir

    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(text)
        function, = module.body.operations
        if function.operation.name != "func.func" or ir.StringAttr(function.sym_name).value != "main":
            raise ValueError("需要单一的 @main 函数")
        block, = function.regions[0].blocks
        operations = []
        for op in block.operations:
            if (op.operation.name == "top.None" and not op.operands and len(op.results) == 1
                    and ir.NoneType.isinstance(op.results[0].type) and not list(op.results[0].uses)):
                continue
            operations.append(op)
        yield module, block, operations


def read_int_array(attribute):
    from mlir import ir

    return tuple(ir.IntegerAttr(value).value for value in attribute)


def load_weight(path, key):
    try:
        with np.load(path, allow_pickle=False) as weights:
            return weights[key]
    except BadZipFile:
        # TPU-MLIR 1.30.2 can emit a ZIP64 footer Python's zipfile rejects.
        # libarchive can stream the named NPY entry using the local headers.
        entry = subprocess.run(["bsdtar", "-xOf", str(path), "--", f"{key}.npy"],
                               check=True, stdout=subprocess.PIPE)
        return np.load(BytesIO(entry.stdout), allow_pickle=False)
