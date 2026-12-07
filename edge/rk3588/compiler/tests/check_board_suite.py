"""Check all suites collected by run_board_suite.sh."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys


OPERATOR_ARGS = {
    "maxpool": (("check",), ()),
    "flatten": ((), ()),
    "matmul": ((), ("--atol", "1e-3")),
}
STRIDE2_ACTIVATIONS = {
    "conv-stride2-relu": "relu",
    "conv-stride2-plain": "none",
}
SUITES = (*OPERATOR_ARGS, "conv-tiling", *STRIDE2_ACTIVATIONS)


def run_checker(log, script, *args):
    log.flush()
    command = [sys.executable, "-B", str(script), *map(str, args)]
    return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode == 0


def check_tiling(bundle, outputs, log):
    reference = bundle / "board-conv-tiling-ab" / "reference"
    config = (outputs / "config.txt").read_text().splitlines()
    recorded_rounds = next((line.removeprefix("rounds=") for line in config if line.startswith("rounds=")), "")
    if not recorded_rounds.isdecimal():
        print("FAIL 测速配置缺少有效的轮数", file=log)
        return False
    planned_rounds = int(recorded_rounds)
    rounds = sorted(directory for directory in outputs.glob("round-*") if directory.is_dir())
    passed = planned_rounds > 0 and len(rounds) == planned_rounds
    if not passed:
        print(f"FAIL 分块测速只找到 {len(rounds)}/{planned_rounds} 轮结果", file=log)
    for directory in rounds:
        for variant in ("untiled", "tiled"):
            print(f"\n[{directory.name}/{variant}]", file=log)
            if not run_checker(
                log, bundle / "conv2d.py", "check", reference,
                "--outputs", directory, "--output-variant", variant,
            ):
                passed = False
    return passed


def check_suite(bundle, results, suite, log):
    candidates = [path for path in (results / suite).glob("results-*") if path.is_dir()]
    if len(candidates) != 1:
        print(f"FAIL 预期一个结果目录，找到 {len(candidates)} 个。请查看 {suite}/run.log", file=log)
        return False
    outputs, = candidates
    print(f"输出目录 {outputs.relative_to(results)}", file=log)

    if suite in OPERATOR_ARGS:
        prefix, suffix = OPERATOR_ARGS[suite]
        operator_bundle = bundle / f"board-{suite}"
        recorded = outputs / "models-and-inputs.SHA256SUMS"
        if recorded.is_file() and recorded.read_bytes() != (operator_bundle / "SHA256SUMS").read_bytes():
            print("FAIL 板端记录的模型或输入与当前上板包不匹配", file=log)
            return False
        return run_checker(log, operator_bundle / "check.py", *prefix, operator_bundle, outputs, *suffix)
    if suite == "conv-tiling":
        return check_tiling(bundle, outputs, log)
    reference = bundle / "board-conv-stride2" / "reference"
    return run_checker(
        log, bundle / "conv2d.py", "check", reference, "--outputs", outputs,
        "--activation", STRIDE2_ACTIVATIONS[suite],
    )


def main():
    parser = argparse.ArgumentParser(description="一次核对 RK3588 总测试的全部结果")
    parser.add_argument("results", type=Path, help="从板上复制回来的 results-board-suite-* 目录")
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent, help="对应的完整上板包")
    args = parser.parse_args()
    if not args.results.is_dir():
        parser.error(f"找不到结果目录 {args.results}")
    if not args.bundle.is_dir():
        parser.error(f"找不到上板包 {args.bundle}")

    selection = args.bundle / "suites.txt"
    suites = SUITES
    if selection.exists():
        try:
            suites = tuple(selection.read_text(encoding="utf-8").splitlines())
        except (OSError, ValueError) as error:
            parser.error(f"读取测试组清单失败 {error}")
        if not suites or len(set(suites)) != len(suites) or any(suite not in SUITES for suite in suites):
            parser.error(f"测试组清单为空、含未知组或有重复 {selection}")

    try:
        with (args.results / "run-summary.tsv").open(encoding="utf-8", newline="") as stream:
            runs = {row["suite"]: row["status"] for row in csv.DictReader(stream, delimiter="\t")}
    except (OSError, ValueError, KeyError) as error:
        print(f"读取板端汇总失败 {error}。继续核对已复制的输出。", file=sys.stderr)
        runs = {}

    check_dir = args.results / "checks"
    check_dir.mkdir(exist_ok=True)
    rows = []
    failed = False
    for suite in suites:
        path = check_dir / f"{suite}.log"
        board = runs.get(suite, "MISSING")
        with path.open("w", encoding="utf-8") as log:
            print(f"板端运行状态 {board}，日志 {suite}/run.log", file=log)
            try:
                passed = check_suite(args.bundle, args.results, suite, log)
            except (OSError, ValueError) as error:
                print(f"FAIL 读取测试数据失败 {error}", file=log)
                passed = False
        numeric = "PASS" if passed else "FAIL"
        failed |= board != "OK" or not passed
        relative_path = path.relative_to(args.results)
        rows.append((suite, board, numeric, str(relative_path)))
        print(f"{suite} 板端 {board}，数值 {numeric}，明细 {relative_path}")

    report = args.results / "check-summary.tsv"
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("suite", "board_run", "numeric", "log"))
        writer.writerows(rows)
    print(f"对拍汇总 {report}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
