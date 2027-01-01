"""Vintage Replay Lab: rerun the monthly rules on first-print macro data.

Revised CPI and unemployment series are what the bundled snapshot holds; the
values that were actually public at each decision date were the first prints.
When ALFRED first prints are cached (``tsp update --alfred`` with
``FRED_API_KEY``), this reruns every transparent monthly rule on both inputs and
shows what changes. Without the cache it says so and changes nothing.
"""

from __future__ import annotations

import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.backtest.compare import drift_vs_constant
from tsppredictor.connectors.alfred import apply_first_print, enabled, load_cached_first_print
from tsppredictor.evidence import vintage_gap_report
from tsppredictor.features.monthly import build_monthly_features, monthly_price_index
from tsppredictor.models.rules import RULES


def _setup_hint() -> str | None:
    from tsppredictor.dec03_pack import alfred_setup_hint

    return alfred_setup_hint({"available": False})


def replay(snap=None, first_print=None, decision_cutoff=None) -> dict:
    from tsppredictor.data.snapshot import load_snapshot

    snap = snap or load_snapshot()
    first_print = load_cached_first_print() if first_print is None else first_print
    gap = vintage_gap_report(first_print, as_of=str(pd.Timestamp(snap.daily.index.max()).date()))
    if not first_print:
        return {"available": False, "connector_enabled": enabled(), "gap_report": gap,
                "message": "No cached ALFRED first prints. Set FRED_API_KEY and run `tsp update --alfred --skip-tsp`.",
                "setup_hint": _setup_hint(), "not_advice": NOT_ADVICE}
    leakage_guard = None
    if decision_cutoff is not None:
        leakage_guard = assert_no_vintage_leakage(first_print, decision_cutoff)

    from tsppredictor.dec26_pack import gate_bls_as_of

    as_of = pd.Timestamp(snap.daily.index.max()).date()
    gated_revised = gate_bls_as_of(snap.bls, as_of)
    gated_first = gate_bls_as_of(apply_first_print(snap.bls, first_print), as_of)
    px = monthly_price_index(snap.monthly)
    revised = build_monthly_features(snap.monthly, snap.h15, gated_revised, snap.gpr_monthly)
    first = build_monthly_features(snap.monthly, snap.h15, gated_first, snap.gpr_monthly)
    rows = []
    for rule_id in RULES:
        a = drift_vs_constant(rule_id, revised, px)
        b = drift_vs_constant(rule_id, first, px)
        changed = int((a["_drift_sim"]["weights"] != b["_drift_sim"]["weights"]).any(axis=1).sum())
        rows.append({"strategy": rule_id, "name": a["name"],
                     "revised_cagr": a["price_drift"]["cagr"], "first_print_cagr": b["price_drift"]["cagr"],
                     "cagr_change": b["price_drift"]["cagr"] - a["price_drift"]["cagr"],
                     "months_with_different_holdings": changed})
    return {"available": True, "gap_report": gap, "leakage_guard": leakage_guard, "rows": rows, "not_advice": NOT_ADVICE}

class VintageLeakageError(ValueError):
    """Raised when an ALFRED vintage timestamp is on or after the decision cutoff date."""


def assert_no_vintage_leakage(
    first_print: dict[str, pd.DataFrame],
    decision_cutoff: str | pd.Timestamp,
) -> dict:
    """Assert every ALFRED macro series timestamp strictly precedes ``decision_cutoff``.

    Checks ``realtime_start`` / ``vintage_date`` / ``known_on`` columns when present,
    as well as the observation ``date`` / ``month`` column. Raises ``VintageLeakageError``
    on any row whose timestamp is >= ``decision_cutoff``.
    """
    cutoff = pd.Timestamp(decision_cutoff)
    checked_rows = 0
    series_checked = []
    for series_id, df in (first_print or {}).items():
        if df is None or len(df) == 0:
            continue
        series_checked.append(str(series_id))
        ts_cols = [c for c in ("first_published", "realtime_start", "vintage_date", "known_on", "release_date", "date", "month") if c in df.columns]
        if not ts_cols and isinstance(df.index, pd.DatetimeIndex):
            bad = df.index[df.index >= cutoff]
            checked_rows += len(df)
            if len(bad) > 0:
                raise VintageLeakageError(
                    f"Look-ahead leakage in {series_id}: timestamp {bad[0].date()} >= decision cutoff {cutoff.date()}"
                )
            continue
        for col in ts_cols:
            parsed = pd.to_datetime(df[col], errors="coerce").dropna()
            checked_rows += len(parsed)
            bad = parsed[parsed >= cutoff]
            if len(bad) > 0:
                raise VintageLeakageError(
                    f"Look-ahead leakage in {series_id}.{col}: {bad.iloc[0].date()} >= decision cutoff {cutoff.date()}"
                )
    return {
        "passed": True,
        "decision_cutoff": cutoff.date().isoformat(),
        "series_checked": series_checked,
        "checked_rows": checked_rows,
    }
