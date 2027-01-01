"""Dec 2 TSP pack benchmark on the real snapshot; exits 1 if any budget fails."""
import json
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from tsppredictor import dec02_pack as d
from tsppredictor.backtest.honesty import reliability
from tsppredictor.calendar import TSPCalendar
from tsppredictor.data.snapshot import load_snapshot

res, ok = {}, True


def timed(name, fn, budget_ms):
    global ok
    t = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t) * 1000
    res[name] = {"ms": round(ms, 1), "budget_ms": budget_ms, "pass": ms <= budget_ms}
    ok = ok and ms <= budget_ms
    return out


snap = timed("load_real_snapshot", load_snapshot, 5000)
cal = timed("build_real_calendar", lambda: TSPCalendar(pd.to_datetime(snap.daily["date"] if "date" in snap.daily else snap.daily.index)), 3000)
res["calendar_span"] = [str(cal.first), str(cal.last)]
starts = [datetime(2025, 1, 1, 9) + timedelta(hours=7 * i) for i in range(5000)]
labels = timed("projection_labels_5000", lambda: [d.projection_label(cal, s.date()) for s in starts], 500)
res["label_counts"] = {k: labels.count(k) for k in set(labels)}
reasons = timed("month_end_reasons_5000", lambda: [d.month_end_reason(cal, s) for s in starts], 3000)
res["month_end_traps_found"] = sum("next month" in r for r in reasons)
rng = np.random.default_rng(1)
p = rng.uniform(size=200000)
rel = reliability(p, (rng.uniform(size=200000) < p).astype(float), n_bins=50)
timed("sparse_bins_50", lambda: d.sparse_bins(rel), 50)
timed("schedule_end_month_real", d.schedule_end_month, 1000)
res["schedule_end_month"] = d.schedule_end_month()
files = {f"page{i}.html": b"x" * 20000 for i in range(200)}
timed("notebook_bundle_200_files", lambda: d.notebook_bundle(files), 1500)
res["all_pass"] = ok
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
