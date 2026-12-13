#!/usr/bin/env python3
"""SwiftBar / xbar menu-bar plugin (Dec 13 A8): a coloured dot for the age of the latest TSP share price.

Install SwiftBar (native Apple Silicon: brew install --cask swiftbar), then symlink this file into your SwiftBar
plugin folder. Set TSP_PREDICTOR_PYTHON to the venv python of this repo if it is not on PATH. Read-only: it only
reads the bundled or updated snapshot; it never fetches, logs in, or sends anything.
"""
import sys


def main() -> int:
    try:
        from tsppredictor.data.snapshot import load_snapshot
        from tsppredictor.dec13_pack import freshness_status, swiftbar_lines
    except ImportError:
        print("TSP ? | color=gray\n---\ntsppredictor is not importable from this python")
        return 0
    last = load_snapshot().daily.index.max().date()
    print(swiftbar_lines(freshness_status(last)), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
