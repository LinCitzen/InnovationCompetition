"""Dump the model graph, tensors and tasks of an RKNN file."""

import argparse
import json
from pathlib import Path
import struct

from ..backend.rknn.format import RknnModel


def main():
    parser = argparse.ArgumentParser(description="查看 RKNN v6 单图模型的张量与任务")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        model = RknnModel(args.model.read_bytes())
        print(json.dumps(model.summary(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, IndexError, KeyError, struct.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
