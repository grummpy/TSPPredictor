"""Dec 24 TSP pack smoke timings on the real snapshot."""
import time

import numpy as np

from tsppredictor.backtest.metrics import underwater_series
from tsppredictor.data.snapshot import detect_snapshot_price_anomalies, load_snapshot
from tsppredictor.features.audit import feature_collinearity
from tsppredictor.features.pipeline import build_features

snap = load_snapshot()
prices = snap.daily[["G", "F", "C", "S", "I"]]
t0 = time.perf_counter()
detect_snapshot_price_anomalies(prices)
print("anomalies_ms", round((time.perf_counter() - t0) * 1000, 1))
t0 = time.perf_counter()
underwater_series(prices["C"].to_numpy())
print("underwater_ms", round((time.perf_counter() - t0) * 1000, 1))
features = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
t0 = time.perf_counter()
feature_collinearity(features, columns=["c_mom_21", "c_mom_63", "cpi_yoy", "spread_10y_3m"])
print("collinearity_ms", round((time.perf_counter() - t0) * 1000, 1))
print("ok", bool(np.isfinite(prices["C"].iloc[-1])))
