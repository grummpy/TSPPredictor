"""Dec 4 TSP pack benchmark on the real snapshot and manifest; exits 1 if any budget fails."""
import json
import sys
import time
from datetime import date

import pandas as pd

from tsppredictor import dec04_pack as d
from tsppredictor.connectors import dec04 as c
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


snap = load_snapshot()
table = timed("staleness_real_manifest", lambda: d.macro_staleness_table(today=date(2026, 12, 4)), 200)
res["stale_series"] = sum(r["status"] == "stale" for r in table)
order = timed("refresh_order_real", lambda: d.refresh_order(table), 3000)
res["refresh_first"] = order[0]["series"] if order else None
local = timed("local_only_real", d.local_only_sources, 2000)
res["local_only_files"] = len(local)
un = timed("untested_functions_real", d.untested_functions, 5000)
res["untested_public_functions"] = len(un)
n = len(snap.daily)
timed("leak_gate_real_folds", lambda: d.leak_gate(range(504, n, 1), h=21, lag=1), 1000)
timed("validate_daily_prices_csv", lambda: c.validate_csv(d.SNAPSHOT / "tsp_daily_share_prices.csv"), 2000)
timed("reset_dates_5000", lambda: [d.next_ift_reset(date(2000 + i % 30, 1 + i % 12, 15)) for i in range(5000)], 5000)
agree = pd.Series({y: 0.5 + (y % 5) / 10 for y in range(1990, 2027)})
timed("unstable_regimes_37y", lambda: d.unstable_regimes(agree), 50)
res["all_pass"] = ok
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
