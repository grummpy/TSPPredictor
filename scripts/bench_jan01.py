"""Benchmark hot paths in tsppredictor.jan01_pack for before/after optimization tracking."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from tsppredictor import jan01_pack as j


def main() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2010-01-04", periods=3000)
    prices = pd.DataFrame(
        {f: 10.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, len(dates))) for f in ("G", "F", "C", "S", "I")},
        index=dates,
    )
    rc = prices["C"].pct_change().dropna().to_numpy()
    rg = prices["G"].pct_change().dropna().to_numpy()

    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    j.compute_return_seasonality_null(prices, permutations=500, fund="C", seed=0)
    timings["seasonality_null_500p_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    j.bootstrap_paired_strategy_difference(rc, rg, block_size=21, n_boot=1000, seed=0)
    timings["paired_bootstrap_1000b_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    j.compute_weight_drift({"G": 0.3, "C": 0.5, "S": 0.2}, prices)
    timings["weight_drift_3000d_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    j.attribute_return_by_holding(
        [
            {"posting_date": str(dates[0].date()), "weights": {"G": 0.4, "C": 0.6}},
            {"posting_date": str(dates[1500].date()), "weights": {"F": 0.3, "S": 0.7}},
        ],
        prices,
    )
    timings["attribute_holding_3000d_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    j.fund_correlation_weather_map(prices, window=63)
    timings["corr_weather_map_3000d_ms"] = (time.perf_counter() - t0) * 1000.0

    for k, v in timings.items():
        print(f"{k}: {v:.2f} ms")


if __name__ == "__main__":
    main()
