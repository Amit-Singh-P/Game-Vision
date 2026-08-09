#!/usr/bin/env python3
"""Convenience entrypoint: `python main.py process --input ...`.

Equivalent to `python -m gamevision` once the package is installed
(`pip install -e .`), but also works directly from a source checkout
without an install step by adding src/ to sys.path.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from gamevision.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
