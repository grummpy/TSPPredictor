"""Vintage Replay Lab: rerun the monthly rules on first-print macro data.

Revised CPI and unemployment series are what the bundled snapshot holds; the
values that were actually public at each decision date were the first prints.
When ALFRED first prints are cached (``tsp update --alfred`` with
``FRED_API_KEY``), this reruns every transparent monthly rule on both inputs and
shows what changes. Without the cache it says so and changes nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.backtest.compare import drift_vs_constant
from tsppredictor.backtest.metrics import cagr
from tsppredictor.backtest.walkforward import one_hot, portfolio_returns, simulate_targets
from tsppredictor.connectors.alfred import apply_first_print, enabled, load_cached_first_print
from tsppredictor.evidence import vintage_gap_report
from tsppredictor.features.monthly import build_monthly_features, monthly_price_index
from tsppredictor.features.pipeline import build_features
from tsppredictor.models.rules import RULES


def _setup_hint() -> str | None:
    from tsppredictor.dec03_pack import alfred_setup_hint

    return alfred_setup_hint({"available": False})


def replay(snap=None, first_print=None, decision_cutoff=None, delay_sessions: int = 0) -> dict:
    """Replay monthly rules. ``delay_sessions`` of 1 is the missed-noon / lag-2 stress band.

    Monthly cadence cannot observe an intra-month noon miss, so a +1 trading-day
    delay is modeled as one extra monthly execution lag, matching the engine's
    after-noon lag-2 case. ``delay_sessions`` of -1 is rejected: the engine never
    earns a new mix on the signal day.
    """
    from tsppredictor.data.snapshot import load_snapshot

    if delay_sessions not in (0, 1):
        raise ValueError("delay_sessions must be 0 (on-time) or 1 (missed noon / +1 session)")
    lag = 1 + int(delay_sessions)
    snap = snap or load_snapshot()
    first_print = load_cached_first_print() if first_print is None else first_print
    gap = vintage_gap_report(first_print, as_of=str(pd.Timestamp(snap.daily.index.max()).date()))
    px = monthly_price_index(snap.monthly)
    revised = build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly)
    delay_rows = _daily_missed_cutoff_stress(snap)
    if not first_print:
        return {"available": False, "connector_enabled": enabled(), "gap_report": gap,
                "delay_sessions": delay_sessions, "lag": lag, "slippage_stress": delay_rows,
                "message": "No cached ALFRED first prints. Set FRED_API_KEY and run `tsp update --alfred --skip-tsp`.",
                "setup_hint": _setup_hint(), "not_advice": NOT_ADVICE}
    leakage_guard = None
    if decision_cutoff is not None:
        leakage_guard = assert_no_vintage_leakage(first_print, decision_cutoff)
    first = build_monthly_features(snap.monthly, snap.h15, apply_first_print(snap.bls, first_print), snap.gpr_monthly)
    rows = []
    for rule_id in RULES:
        a = drift_vs_constant(rule_id, revised, px, lag=lag)
        b = drift_vs_constant(rule_id, first, px, lag=lag)
        changed = int((a["_drift_sim"]["weights"] != b["_drift_sim"]["weights"]).any(axis=1).sum())
        rows.append({"strategy": rule_id, "name": a["name"],
                     "revised_cagr": a["price_drift"]["cagr"], "first_print_cagr": b["price_drift"]["cagr"],
                     "cagr_change": b["price_drift"]["cagr"] - a["price_drift"]["cagr"],
                     "months_with_different_holdings": changed})
    return {"available": True, "gap_report": gap, "leakage_guard": leakage_guard, "rows": rows, "delay_sessions": delay_sessions,
            "lag": lag, "slippage_stress": delay_rows, "not_advice": NOT_ADVICE}


def _daily_missed_cutoff_stress(snap) -> list[dict]:
    """One-session delay on daily prices: lag 1 versus lag 2, not a monthly lag."""
    prices = snap.daily[["G", "F", "C", "S", "I"]].dropna()
    features = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
    common = features.index.intersection(prices.index)
    features = features.loc[common]
    prices = prices.loc[common]
    dates = pd.DatetimeIndex(prices.index)
    rows = []
    for rule_id, (name, fn) in RULES.items():
        try:
            targets = fn(features)
        except KeyError:
            continue
        on_time = simulate_targets(dates, targets, lag=1, prices=prices, initial=one_hot("G"))
        delayed = simulate_targets(dates, targets, lag=2, prices=prices, initial=one_hot("G"))
        wealth_1 = np.cumprod(1.0 + portfolio_returns(prices, on_time["weights"]))
        wealth_2 = np.cumprod(1.0 + portfolio_returns(prices, delayed["weights"]))
        cagr_1 = float(cagr(wealth_1, dates))
        cagr_2 = float(cagr(wealth_2, dates))
        rows.append({
            "strategy": rule_id,
            "name": name,
            "lag1_cagr": cagr_1,
            "lag2_cagr": cagr_2,
            "cagr_delta_missed_cutoff": cagr_2 - cagr_1,
            "delay_unit": "trading_session",
        })
    return rows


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
