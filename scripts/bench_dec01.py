"""Dec 1 pack benchmark on the bundled real TSP share-price snapshot (offline).

Pass criteria:
* reflection_window_table + fund_spread_matrix + drawdowns for all funds + bootstrap bands: < 3 s total.
* build_reflection (the card) with the new quarter window, bands and countdown: < 5 s.
* guard_price_pull accepts the full real history (no false alarm) and rejects a planted 40% jump.
* The I Fund row in the benchmark table is labelled with the post-2024 index, never "EAFE".
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsppredictor import dec01_pack as d  # noqa: E402
from tsppredictor.data.snapshot import load_snapshot  # noqa: E402
from tsppredictor.reflection import build_reflection  # noqa: E402


def main():
    snap = load_snapshot()
    prices = d._clean(snap.daily[["G", "F", "C", "S", "I"]])
    t0 = time.perf_counter()
    tab = d.reflection_window_table(prices)
    mat = d.fund_spread_matrix(prices, 63)
    dds = {f: d.drawdown_recovery_sessions(prices, f, 0.10) for f in "FCSI"}
    bands = {f: d.bootstrap_band(prices, f) for f in "FCSI"}
    core = time.perf_counter() - t0
    t0 = time.perf_counter()
    now = datetime.combine(prices.index[-1].date(), datetime.min.time(), ZoneInfo("America/New_York")).replace(hour=20)
    card = build_reflection(prices, None, now=now, monthly=getattr(snap, "monthly", None))
    card_s = time.perf_counter() - t0
    guard_ok = d.guard_price_pull(prices)["validated_rows"] == len(prices)
    bad = prices.copy()
    bad.iloc[-5, 2] *= 1.4
    try:
        d.guard_price_pull(bad)
        planted_caught = False
    except ValueError:
        planted_caught = True
    i_rows = [r for r in (card.get("benchmarks") or {}).get("rows", []) if r["fund"] == "I"]
    i_label_ok = all("EAFE" not in r["label"] for r in i_rows)
    res = {"sessions": len(prices), "as_of": str(prices.index[-1].date()), "core_seconds": round(core, 3),
           "card_seconds": round(card_s, 3), "quarter_r63": {f: round(v, 4) for f, v in tab["r63"].dropna().items()},
           "widest_63_session_pair": mat["widest_pair"], "deepest_C_drawdown": min((x["depth"] for x in dds["C"]), default=None),
           "bands_built": sum(1 for b in bands.values() if b), "guard_accepts_real_history": guard_ok,
           "guard_rejects_planted_jump": planted_caught, "i_benchmark_rows": i_rows, "i_label_ok": i_label_ok,
           "quarter_close_sessions": card.get("quarter_close_sessions")}
    res["pass"] = core < 3 and card_s < 5 and guard_ok and planted_caught and i_label_ok and res["bands_built"] == 4
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
