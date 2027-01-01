"""Dec 3 TSP pack benchmark on the real snapshot; exits 1 if any budget fails."""
import json
import sys
import time
from datetime import date, datetime

import numpy as np
import pandas as pd

from tsppredictor import dec03_pack as d
from tsppredictor.calendar import TSPCalendar
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.models.ensemble import FUNDS
from tsppredictor.rules.ift import TransferBook
from tsppredictor.studies import event_window_study

res, ok = {}, True


def timed(name, fn, budget_ms):
    global ok
    t = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t) * 1000
    res[name] = {"ms": round(ms, 1), "budget_ms": budget_ms, "pass": ms <= budget_ms}
    ok = ok and ms <= budget_ms
    return out


snap = load_snapshot()
prices = snap.daily[list(FUNDS)]
cal = TSPCalendar(pd.DatetimeIndex(snap.daily.index))
rng = np.random.default_rng(0)
w = rng.dirichlet(np.ones(5), size=200_000)
w[::7] = [0.5, 0.5, 0, 0, 0]
tie = timed("tie_report_200k", lambda: d.ensemble_tie_report(w), 800)
res["ties_found"] = tie["ties"]
study = event_window_study(prices, snap.events)
rows = timed("event_sample_sizes_real", lambda: d.event_sample_sizes(study), 50)
res["real_event_rows"], res["real_small_rows"] = len(rows), sum(r["small"] for r in rows)
frames = {f"S{i}": pd.Series(rng.normal(size=500), index=pd.bdate_range("2024-01-01", periods=500)) for i in range(200)}
timed("stale_series_200", lambda: d.stale_fred_series(frames, date(2026, 12, 3)), 500)
book = TransferBook(cal)
timed("budget_line_1000", lambda: [d.ift_budget_line(book, "civilian", datetime(2026, 11, 2, 9 + i % 6)) for i in range(1000)], 500)
timed("fold_leak_10000", lambda: d.fold_leak_check(list(range(500, 10500)), 21, 1), 300)
timed("seasonality_heatmap_real", lambda: d.seasonality_heatmap(prices), 3000)
timed("fan_chart_page_real", lambda: d.fan_chart_page(prices["C"].pct_change().to_numpy(), prices.index), 8000)
res["all_pass"] = ok
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
