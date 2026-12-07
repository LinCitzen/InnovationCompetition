"""Compare output from the official and independently written models."""

import argparse
from pathlib import Path

import numpy as np


def check(directory: Path, results: Path, expected_name: str = "expected.npy", atol: float = 0) -> int:
    cases = (directory / "cases.txt").read_text().splitlines()
    if not cases:
        raise ValueError("测试清单应包含至少一个用例")
    passed = 0
    for variant in ("official", "writer"):
        for name in cases:
            tag = f"{variant}/{name}"
            try:
                expected = np.load(directory / "inputs" / name / expected_name, allow_pickle=False)
                actual = np.load(results / variant / name / "rt_output0.npy", allow_pickle=False)
            except (OSError, ValueError, EOFError) as error:
                print(f"FAIL {tag} 读取输出失败 {error}")
                continue
            if not isinstance(actual, np.ndarray) or not isinstance(expected, np.ndarray):
                print(f"FAIL {tag} 需要 NPY 张量文件")
                continue
            if actual.shape != expected.shape:
                print(f"FAIL {tag} 输出形状 {actual.shape}，参考 {expected.shape}")
                continue
            if not actual.size or any(
                array.dtype.kind != "f" or not np.isfinite(array).all() for array in (actual, expected)
            ):
                print(f"FAIL {tag} 输出和参考应为非空的有限浮点张量")
                continue
            differences = np.abs(actual.astype(np.float64) - expected)
            max_error = differences.max()
            count = np.count_nonzero(differences > atol)
            if count:
                print(f"FAIL {tag} 相异元素 {count}/{actual.size}，最大绝对差 {max_error:.6g}")
            else:
                print(f"PASS {tag} 最大绝对差 {max_error:.6g}")
                passed += 1
    total = 2 * len(cases)
    print(f"对拍通过 {passed}/{total}")
    return int(passed != total)


def main():
    parser = argparse.ArgumentParser(description="逐元素对拍两版模型的板端输出")
    parser.add_argument("directory", type=Path, help="包含 cases.txt 的测试包")
    parser.add_argument("results", type=Path, help="板端生成的结果目录")
    parser.add_argument("--expected", default="expected.npy", help="各用例的参考输出文件名")
    parser.add_argument("--atol", type=float, default=0, help="逐元素绝对误差容差")
    args = parser.parse_args()
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol 应为有限的非负数")
    return check(args.directory, args.results, args.expected, args.atol)


if __name__ == "__main__":
    raise SystemExit(main())
