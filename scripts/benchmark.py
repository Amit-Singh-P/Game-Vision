#!/usr/bin/env python3
"""Thin convenience wrapper around `python -m gamevision benchmark`.

Usage:
    python scripts/benchmark.py --input data/sample/synthetic_demo.mp4 --mock
    python scripts/benchmark.py --input gameplay.mp4 --model models/yolov8n.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gamevision.main import build_parser  # noqa: E402


def main() -> int:
    parser = build_parser()
    argv = ["benchmark"] + sys.argv[1:]
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
