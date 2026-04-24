#!/usr/bin/env python3
"""Run vendored ICCR scripts with deterministic local import precedence."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: launch_iccr.py /path/to/script.py [args...]")

    workspace = Path(__file__).resolve().parents[1]
    method_dir = workspace / "method"
    src_dir = method_dir / "iccr" / "src"
    vendor_dir = method_dir / "vendor"
    script_path = Path(sys.argv[1]).resolve()

    # Insert most-specific paths last so they end up FIRST in sys.path,
    # giving them priority over less-specific paths that shadow names.
    for path in [workspace, method_dir, vendor_dir, src_dir]:
        prepend_sys_path(path)

    sys.argv = [str(script_path)] + sys.argv[2:]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
