"""Dec 26 TSP pack benchmark on the real snapshot; exits 1 if any budget fails."""
import json
import sys
import time
from datetime import date

from tsppredictor import dec26_pack as d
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
timed("manifest_hash", d.verify_snapshot_hashes, 2000)
timed("staleness", lambda: d.detectSnapshotStalenessBySource(today=date(2026, 12, 26)), 2000)
timed("curve_table_tail", lambda: d.buildYieldCurveInversionRegimeTable(snap.h15)[-5:], 4000)
timed("stitch", lambda: d.retired_lfund_stitching_check(snap.retired, snap.monthly), 500)
timed("gpr_decay", lambda: d.gpr_decay_curve(snap.gpr_daily["GPRD"].iloc[:2000], half_life=10), 200)
res["all_pass"] = ok
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
