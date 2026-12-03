"""Dec 3, 2026 idea pack: tie counts, event sample sizes, a macro download scorecard, stale-series alarms,
the monthly transfer budget line, GMM seed stability, fold leak checks, the ALFRED setup hint, calibration at
both outcome horizons, release context in the IFT diary, and offline add-on pages.

Educational decision support, not financial advice. Offline and deterministic; the connectors in
tsppredictor/connectors/dec03.py stay off unless explicitly called with their settings.
"""
from __future__ import annotations

import html
import json
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor.calendar import ET
from tsppredictor.journal_insights import (
    OUTCOME_HORIZONS,
    confidence_calibration,
    ift_month_summary,
    read_ift_diary,
    release_context,
)
from tsppredictor.models.ensemble import chosen_index
from tsppredictor.studies import SMALL_SAMPLE

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."

# I3: the files fetch_optional() writes, keyed by source.
MACRO_SOURCES: dict[str, list[str]] = {
    "fred": ["macro/fred_*.csv"],
    "vix": ["macro/primary/vix_history_cboe.csv"],
    "fama_french": ["macro/ff3_factors_daily.csv", "macro/ff3_factors_monthly.csv"],
    "shiller": ["macro/shiller_ie_data.xls"],
    "nyfed": ["macro/nyfed_yield_curve_recession_probability.csv", "macro/nyfed_yield_curve_recession_probability.xls"],
    "gdelt": ["news/gdelt_timelinetone.csv"],
}

# I4: the normal gap between an observation date and today for each FRED series (release lag plus cadence).
NORMAL_LAG_DAYS: dict[str, int] = {
    **{s: 10 for s in ("VIXCLS", "DGS10", "DGS2", "DGS3MO", "DTB3", "T10Y2Y", "T10Y3M", "DFF", "BAA10Y",
                        "T10YIE", "DCOILWTICO", "DTWEXBGS", "USEPUINDXD")},
    **{s: 21 for s in ("NFCI", "STLFSI4", "ICSA")},
    **{s: 75 for s in ("UNRATE", "CPIAUCSL", "FEDFUNDS")},
    "USREC": 120,
}


# ---------------------------------------------------------------- functions (carry the 10 improvements)
def ensemble_tie_report(weights: np.ndarray) -> dict:
    """F1/I1: rows where chosen_index() had to break a tie or fell back to G because no fund reached 50%."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2:
        raise ValueError("weights must be a 2-D array (rows x funds)")
    finite = np.isfinite(w).all(axis=1)
    top = np.where(finite, np.nanmax(np.where(np.isfinite(w), w, -np.inf), axis=1), np.nan)
    ties = finite & (np.sum(np.isclose(w, top[:, None], atol=1e-9), axis=1) > 1) & (top + 1e-9 >= 0.5)
    fallback = finite & (top + 1e-9 < 0.5)
    picks = chosen_index(np.where(np.isfinite(w), w, np.nan))
    return {"rows": int(len(w)), "ties": int(ties.sum()), "no_majority_fell_back_to_g": int(fallback.sum()),
            "tie_rows": [int(i) for i in np.flatnonzero(ties)][:50],
            "picked_on_ties": [int(picks[i]) for i in np.flatnonzero(ties)][:50]}


def event_sample_sizes(study: Mapping) -> list[dict]:
    """F2: the n behind each event_window_study() / gpr_spike_study() row, beside the small-sample note."""
    rows = []
    for cat in study.get("categories", []):
        for fund, info in cat.get("funds", {}).items():
            n = int(info.get("n", 0))
            rows.append({"category": cat["category"], "fund": fund, "n": n, "small": n < 10,
                         "note": study.get("note", SMALL_SAMPLE)})
    if not rows and "funds" in study:
        for fund, info in study["funds"].items():
            n = int(info.get("n", study.get("n", 0)) if isinstance(info, Mapping) else study.get("n", 0))
            rows.append({"category": "gpr_spike", "fund": fund, "n": n, "small": n < 10, "note": study.get("note", SMALL_SAMPLE)})
    return rows


def _rows_in(path: Path) -> int | None:
    if path.suffix != ".csv":
        return None
    with path.open("rb") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def macro_fetch_status(cache_dir: Path) -> list[dict]:
    """F3/I3: one row per fetch_optional() source with its files, modified dates and row counts."""
    root = Path(cache_dir)
    out = []
    for source, patterns in MACRO_SOURCES.items():
        files = sorted({p for pat in patterns for p in root.glob(pat)})
        if not files:
            out.append({"source": source, "status": "missing", "files": []})
            continue
        out.append({"source": source, "status": "cached", "files": [
            {"file": str(p.relative_to(root)), "modified": datetime.fromtimestamp(p.stat().st_mtime, ET).strftime("%Y-%m-%d %H:%M %Z"),
             "rows": _rows_in(p)} for p in files]})
    return out


def stale_fred_series(frames: Mapping[str, pd.Series], today: date, max_age_days: int = 45,
                      lags: Mapping[str, int] | None = None) -> list[str]:
    """F4/I4: series whose last observation is older than its normal lag (``max_age_days`` for unknown IDs).
    Empty or all-missing series count as stale."""
    lags = NORMAL_LAG_DAYS if lags is None else lags
    stale = []
    for sid, s in frames.items():
        s = pd.Series(s).dropna()
        if s.empty:
            stale.append(sid)
            continue
        last = pd.Timestamp(s.index.max()).date()
        if (today - last).days > lags.get(sid, max_age_days):
            stale.append(sid)
    return sorted(stale)


def ift_budget_line(book, account: str, now: datetime) -> str:
    """F5/I5: '1 of 2 used; a request now posts Fri Dec 05' using TransferBook.used() and the noon ET rule."""
    posted = book.calendar.posting_date(now)
    month = f"{posted.year:04d}-{posted.month:02d}"
    used = book.used(account, month)
    if used >= 2:
        return f"2 of 2 used for {posted:%B}; only moves into the G Fund are allowed until next month."
    return f"{used} of 2 used for {posted:%B}; a request now posts {posted:%a %b %d}."


def _agreement(a: pd.Series, b: pd.Series) -> float | None:
    both = a.notna() & b.notna()
    return None if not both.any() else float((a[both] == b[both]).mean())


def gmm_seed_agreement(frame: pd.DataFrame, seeds: Iterable[int] = range(5)) -> float | None:
    """F6/I6: mean pairwise share of rows where walk_forward_gmm() labels agree across seeds (1.0 = stable)."""
    from tsppredictor.models.regimes import walk_forward_gmm

    runs = [walk_forward_gmm(frame, seed=int(s)) for s in seeds]
    scores = [_agreement(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
    scores = [s for s in scores if s is not None]
    return round(float(np.mean(scores)), 4) if scores else None


def fold_leak_check(test_starts: list[int], h: int, lag: int) -> list[int]:
    """F7/I7: test starts whose last training label reaches the test start (should always be empty)."""
    from tsppredictor.backtest.walkforward import label_price_end, last_train_index

    return [int(s) for s in test_starts if last_train_index(int(s), h, lag) >= 0
            and label_price_end(last_train_index(int(s), h, lag), h, lag) >= int(s)]


def alfred_setup_hint(result: Mapping) -> str | None:
    """F8/I8: the exact step, only when replay() ran without first prints."""
    if result.get("available", True):
        return None
    return ("First-print replay needs the ALFRED cache: set FRED_API_KEY in your environment, run "
            "`tsp update --alfred --skip-tsp`, then reopen this page. Nothing below changes until then.")


def calibration_by_horizon(entries, prices: pd.DataFrame, horizons: Iterable[int] = OUTCOME_HORIZONS) -> dict[int, dict]:
    """F9/I9: confidence_calibration() at each outcome horizon (21 and 63 sessions)."""
    entries = list(entries)
    return {int(h): confidence_calibration(entries, prices, days=int(h)) for h in horizons}


def diary_release_rows(user_dir: Path, window_days: int = 3) -> list[dict]:
    """F10/I10: read_ift_diary() rows with the releases near each transfer."""
    return [{**row, "releases": release_context(row, window_days=window_days)} for row in read_ift_diary(user_dir)]


# ---------------------------------------------------------------- add-on pages (offline HTML)
def _page(title: str, body: str, note: str = "") -> str:
    return (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><h1>{html.escape(title)}</h1>"
            f"{body}<p><small>{html.escape(note)} {ILLUSTRATION}</small></p>")


def _table(rows: list[Mapping]) -> str:
    if not rows:
        return "<p>No rows.</p>"
    cols = list(rows[0])
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def sit_out_page(c_returns: np.ndarray, weights: np.ndarray, ks=(10, 20, 50)) -> str:
    from tsppredictor.studies import missed_best_days

    res = missed_best_days(c_returns, weights, ks)
    return _page("Sit-Out Penalty Explorer", _table(res["rows"]), res["note"])


def wrong_call_page(chosen, labels, excess, fund: str, balance: float = 100_000.0) -> str:
    from tsppredictor.studies import cost_of_being_wrong

    res = cost_of_being_wrong(chosen, labels, excess, fund, balance)
    return _page(f"Wrong-Call Cost: {fund} Fund", _table([{k: v for k, v in res.items() if k != "note"}]), res["note"])


def l_fund_xray_page(prices: pd.DataFrame, l_cols: Iterable[str], window: int = 252) -> str:
    from tsppredictor.studies import l_fund_xray

    rows = []
    for col in l_cols:
        res = l_fund_xray(prices, prices[col], window)
        rows.append({"fund": col, **({k: v for k, v in res.items() if k in ("available", "start", "end", "weights")})})
    return _page("Lifecycle Fund X-Ray", _table(rows), "Implied mix from non-negative least squares on daily returns.")


def g_vs_f_page(prices: pd.DataFrame, monthly: pd.DataFrame) -> str:
    from tsppredictor.studies import g_versus_f

    res = g_versus_f(prices, monthly)
    return _page("G Against F", _table(res["windows"]), res["note"])


def stress_gallery(prices: pd.DataFrame, monthly: pd.DataFrame, l_prices: pd.DataFrame) -> str:
    from tsppredictor.studies import stress_report

    res = stress_report(prices, monthly, l_prices)
    cards = "".join(f"<section><h2>{html.escape(str(w.get('id')))}</h2>{_table([{k: v for k, v in w.items() if not isinstance(v, list | dict)}])}</section>"
                    for w in res.get("windows", []))
    return _page("Stress Window Gallery", cards, res.get("note", ""))


def seasonality_heatmap(prices: pd.DataFrame, thin_n: int = 15) -> dict:
    """A6: month x fund grid; cells with fewer than ``thin_n`` years are greyed."""
    from tsppredictor.studies import seasonality

    res = seasonality(prices)
    grid = {}
    for cell in res["cells"]:
        grid.setdefault(cell["month"], {})[cell["fund"]] = {"mean_excess": cell["mean_excess"], "n": cell["n"], "grey": cell["n"] < thin_n}
    return {"grid": grid, "note": res.get("warning", ""), "illustration": ILLUSTRATION}


def fan_chart_page(fund_returns: np.ndarray, dates, n_boot: int = 300, seed: int = 0) -> str:
    from tsppredictor.studies import fan_chart

    res = fan_chart(fund_returns, dates, n_boot=n_boot, seed=seed)
    if not res.get("available"):
        return _page("Fan Chart", "<p>Not enough history.</p>")
    rows = [{"horizon": k, **v} for k, v in res["paths"].items()]
    return _page("Fan Chart", _table(rows) + f"<p>Seed {seed}, {n_boot} repetitions, as of {res['as_of']}.</p>", res["note"])


def scarcity_explainer(raw_targets, limited_weights, fund_returns) -> str:
    from tsppredictor.studies import scarcity_upper_bound

    res = scarcity_upper_bound(raw_targets, limited_weights, fund_returns)
    if not res.get("available"):
        return "Not enough aligned history to bound the transfer limit."
    return (f"Out of {res['worst_decile_sessions']} of the worst C Fund sessions, the two-transfer limit kept the book "
            f"in more G than the unconstrained plan on {res['of_which_limit_kept_more_g']}. {res['note']}")


def gpr_spike_page(prices: pd.DataFrame, gpr_spike: pd.Series) -> str:
    from tsppredictor.studies import gpr_spike_study

    res = gpr_spike_study(prices, gpr_spike)
    return _page("Geopolitical Spike Study", _table(event_sample_sizes(res)), res.get("note", SMALL_SAMPLE))


def ift_month_sheet(user_dir: Path, month: str) -> str:
    s = ift_month_summary(user_dir, month)
    rows = [{k: r.get(k) for k in ("date", "from", "to", "status", "reason")} for r in s["transfers"]]
    body = _table(rows) + f"<p>Unrestricted used: {s['unrestricted_used']} of 2; left: {s['unrestricted_left']}.</p>"
    return _page(f"IFT sheet {month}", body, "Personal diary only; nothing is sent to TSP.")


ADDONS = {
    "sit_out": sit_out_page, "wrong_call": wrong_call_page, "l_fund_xray": l_fund_xray_page, "g_vs_f": g_vs_f_page,
    "stress_gallery": stress_gallery, "seasonality_heatmap": seasonality_heatmap, "fan_chart": fan_chart_page,
    "scarcity_explainer": scarcity_explainer, "gpr_spike": gpr_spike_page, "ift_month_sheet": ift_month_sheet,
}


def dump(obj) -> str:
    return json.dumps(obj, indent=1, default=str)
