#!/usr/bin/env python3
"""rx.py — the runner stack's one entry point. Everything lives in the `rx` package beside this file."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rx import cli  # noqa: E402 — after the path insert on purpose

if __name__ == "__main__":
    sys.exit(cli.main(sys.argv[1:]))
