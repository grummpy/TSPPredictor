"""Lookahead Leak Detector CLI: mutate future price rows and assert past features do not change."""
from __future__ import annotations

import json
import sys

from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.dec26_pack import lookahead_leak_detector
from tsppredictor.features.pipeline import build_features


def main() -> int:
    snap = load_snapshot()
    prices = snap.daily[["G", "F", "C", "S", "I"]]

    def features_fn(px):
        return build_features(px, snap.h15, snap.bls, snap.gpr_daily, snap.events)

    result = lookahead_leak_detector(features_fn, prices, loc=400)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
