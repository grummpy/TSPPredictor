"""Event studies, seasonality, stress windows, and the stretch panels.

These are descriptions of the historical sample. They are not forecasts, and
the event studies are small samples in which each event is different.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from tsppredictor.backtest.metrics import max_drawdown

FUNDS = ("G", "F", "C", "S", "I")
SMALL_SAMPLE = "Small samples; each event is different."


def _cumpath(returns: np.ndarray) -> np.ndarray:
    out = np.ones(len(returns))
    for i in range(1, len(returns)):
        prev = out[i - 1]
        step = returns[i]
        out[i] = prev * (1.0 + step) if np.isfinite(step) else prev
    return out


def event_window_study(prices: pd.DataFrame, events: pd.DataFrame, pre: int = 20, post: int = 120) -> dict:
    """Median cumulative path from -pre to +post sessions, by category and fund."""
    index = pd.DatetimeIndex(prices.index)
    reaction = pd.to_datetime(events["first_reaction_tsp_date"], errors="coerce")
    usable = events.loc[reaction.notna()].copy()
    usable["reaction"] = pd.to_datetime(usable.loc[reaction.notna(), "first_reaction_tsp_date"])
    categories = []
    for category, group in usable.groupby("category"):
        locs = []
        for stamp in group["reaction"]:
            loc = int(index.searchsorted(pd.Timestamp(stamp), side="left"))
            if loc < pre or loc + post >= len(index):
                continue
            locs.append(loc)
        funds = {}
        for fund in FUNDS:
            rets = prices[fund].pct_change().to_numpy(dtype=float)
            paths = []
            for loc in locs:
                window = rets[loc - pre : loc + post + 1]
                if np.isfinite(window).sum() < pre:
                    continue
                window = np.where(np.isfinite(window), window, 0.0)
                window[0] = 0.0
                paths.append(_cumpath(window) - 1.0)
            if not paths:
                funds[fund] = {"n": 0, "median": [], "q25": [], "q75": []}
                continue
            mat = np.vstack(paths)
            funds[fund] = {
                "n": int(mat.shape[0]),
                "median": [None if not np.isfinite(v) else round(float(v), 6) for v in np.nanmedian(mat, axis=0)],
                "q25": [None if not np.isfinite(v) else round(float(v), 6) for v in np.nanpercentile(mat, 25, axis=0)],
                "q75": [None if not np.isfinite(v) else round(float(v), 6) for v in np.nanpercentile(mat, 75, axis=0)],
            }
        categories.append(
            {
                "category": str(category),
                "n_events": int(len(locs)),
                "sample": sample_badge(len(locs)),
                "offsets": list(range(-pre, post + 1)),
                "funds": funds,
            }
        )
    return {"pre": pre, "post": post, "note": SMALL_SAMPLE, "categories": categories}


def spike_starts(flag, cooldown: int = 0) -> list[int]:
    """First-crossing indexes (0 -> 1) with at least ``cooldown`` sessions after each kept spike."""
    values = np.nan_to_num(np.asarray(flag, dtype=float), nan=0.0)
    if cooldown < 0:
        raise ValueError("cooldown must be >= 0")
    starts: list[int] = []
    for i in range(1, len(values)):
        if values[i] == 1 and values[i - 1] == 0:
            if starts and i - starts[-1] <= cooldown:
                continue
            starts.append(i)
    return starts


def filled_sessions(window) -> int:
    """Sessions in a window of returns (or prices) that are missing (NaN/inf) and get filled."""
    arr = np.asarray(window, dtype=float)
    return int((~np.isfinite(arr)).sum())


def gpr_spike_study(prices: pd.DataFrame, gpr_spike: pd.Series, pre: int = 20, post: int = 60,
                    cooldown: int | None = None) -> dict:
    """Paths around days the lagged GPR z-score first crosses 2.

    Spikes closer than ``cooldown`` sessions (default: the post window) to the
    previous kept spike are skipped, so windows don't reuse the same sessions.
    Missing returns are filled with 0 and counted in ``filled_sessions``.
    """
    cooldown = post if cooldown is None else cooldown
    starts = spike_starts(gpr_spike.to_numpy(dtype=float), cooldown=cooldown)
    index_ok = [i for i in starts if i >= pre and i + post < len(prices)]
    funds = {}
    # Missing prices are carried forward (a 0% day), which is a fill too, so the
    # count covers both a missing price and a non-finite return.
    rets = {fund: prices[fund].ffill().pct_change().to_numpy(dtype=float) for fund in ("G", "C", "F")}
    missing = {fund: ~np.isfinite(pd.to_numeric(prices[fund], errors="coerce").to_numpy(dtype=float)) for fund in rets}
    for fund, series in rets.items():
        paths = []
        filled = 0
        for loc in index_ok:
            raw = series[loc - pre : loc + post + 1].copy()
            raw[0] = 0.0  # the anchor session is the rebase point, not a missing value
            gap = missing[fund][loc - pre + 1 : loc + post + 1]
            filled += int((gap | ~np.isfinite(raw[1:])).sum())
            window = np.where(np.isfinite(raw), raw, 0.0)
            paths.append(_cumpath(window) - 1.0)
        if not paths:
            funds[fund] = {"n": 0, "median": [], "filled_sessions": 0}
            continue
        mat = np.vstack(paths)
        funds[fund] = {
            "n": int(mat.shape[0]),
            "median": [round(float(v), 6) for v in np.nanmedian(mat, axis=0)],
            "filled_sessions": int(filled),
        }
    dates = pd.DatetimeIndex(prices.index)
    return {
        "note": SMALL_SAMPLE + " GPR spikes use the lagged Caldara-Iacoviello index.",
        "n": int(len(index_ok)),
        "sample": sample_badge(len(index_ok)),
        "cooldown_sessions": int(cooldown),
        "skipped_overlapping": int(len(spike_starts(gpr_spike.to_numpy(dtype=float), 0)) - len(starts)),
        "spike_dates": [dates[i].strftime("%Y-%m-%d") for i in index_ok],
        "offsets": list(range(-pre, post + 1)),
        "funds": funds,
        "filled_note": "Missing daily returns inside a window are filled with 0; filled_sessions counts them.",
    }


def spike_paths(prices: pd.DataFrame, spike_date: str, pre: int = 20, post: int = 60) -> dict:
    """G, C and F cumulative paths around one spike date (for the GPR Spike Explorer)."""
    dates = pd.DatetimeIndex(prices.index)
    loc = int(dates.searchsorted(pd.Timestamp(spike_date)))
    if loc >= len(dates) or loc < pre or loc + post >= len(dates):
        raise ValueError(f"{spike_date} has no full window in the price history")
    out = {"date": dates[loc].strftime("%Y-%m-%d"), "offsets": list(range(-pre, post + 1)), "funds": {}}
    for fund in ("G", "C", "F"):
        raw = prices[fund].ffill().pct_change().to_numpy(dtype=float)[loc - pre : loc + post + 1].copy()
        raw[0] = 0.0
        gap = ~np.isfinite(pd.to_numeric(prices[fund], errors="coerce").to_numpy(dtype=float))[loc - pre + 1 : loc + post + 1]
        filled = int((gap | ~np.isfinite(raw[1:])).sum())
        path = _cumpath(np.where(np.isfinite(raw), raw, 0.0)) - 1.0
        out["funds"][fund] = {"path": [round(float(v), 6) for v in path], "filled_sessions": filled}
    return out


def _ttest_mean(values: np.ndarray) -> tuple[float | None, float | None, int]:
    sample = values[np.isfinite(values)]
    n = int(len(sample))
    if n < 3:
        return None, None, n
    mean = float(sample.mean())
    sd = float(sample.std(ddof=1))
    t_stat = float(mean / (sd / np.sqrt(n))) if sd > 0 else None
    return mean, t_stat, n


def seasonality(prices: pd.DataFrame) -> dict:
    """Month-of-year excess over G, turn-of-month, and the November–April split.

    More than 10 cells are tested, so a multiple-testing warning is attached.
    """
    rets = prices[list(FUNDS)].pct_change()
    months = pd.DatetimeIndex(prices.index).month
    cells = []
    period = pd.DatetimeIndex(prices.index).to_period("M")
    for month in range(1, 13):
        mask = months == month
        for fund in ("F", "C", "S", "I"):
            excess_series = (rets[fund] - rets["G"]).where(mask)
            monthly = excess_series.groupby(period).sum(min_count=1)
            monthly = monthly[monthly.index.month == month]
            mean, t_stat, n = _ttest_mean(monthly.to_numpy(dtype=float))
            cells.append(
                {
                    "month": month,
                    "fund": fund,
                    "mean_excess": None if mean is None else round(mean, 6),
                    "t_stat": None if t_stat is None else round(t_stat, 3),
                    "n": n,
                    "sample": sample_badge(n),
                }
            )
    # Turn of month: last session plus first three, versus the other sessions. Descriptive.
    index = pd.DatetimeIndex(prices.index)
    order = pd.Series(np.arange(len(index)), index=index).groupby(index.to_period("M")).cumcount()
    # The next session's month labels history. It is not used as a model feature.
    next_month = pd.Series(index.month, index=index).shift(-1)
    is_last = next_month.notna() & (next_month.to_numpy() != index.month)
    tom = (order.to_numpy() < 3) | is_last.to_numpy()
    tom_rows = []
    for fund in ("C", "S", "I", "F"):
        excess = (rets[fund] - rets["G"]).to_numpy(dtype=float)
        mean_in, t_in, n_in = _ttest_mean(excess[tom])
        mean_out, t_out, n_out = _ttest_mean(excess[~tom])
        tom_rows.append(
            {
                "fund": fund,
                "turn_mean": None if mean_in is None else round(mean_in, 6),
                "turn_n": n_in,
                "turn_t": None if t_in is None else round(t_in, 3),
                "other_mean": None if mean_out is None else round(mean_out, 6),
                "other_n": n_out,
                "other_t": None if t_out is None else round(t_out, 3),
            }
        )
    half = []
    nov_apr = np.isin(index.month, [11, 12, 1, 2, 3, 4])
    for fund in ("C", "S", "I", "F"):
        excess = (rets[fund] - rets["G"]).to_numpy(dtype=float)
        mean_w, t_w, n_w = _ttest_mean(excess[nov_apr])
        mean_s, t_s, n_s = _ttest_mean(excess[~nov_apr])
        half.append(
            {
                "fund": fund,
                "nov_apr_mean": None if mean_w is None else round(mean_w, 6),
                "nov_apr_t": None if t_w is None else round(t_w, 3),
                "nov_apr_n": n_w,
                "may_oct_mean": None if mean_s is None else round(mean_s, 6),
                "may_oct_t": None if t_s is None else round(t_s, 3),
                "may_oct_n": n_s,
            }
        )
    return {
        "cells": cells,
        "turn_of_month": tom_rows,
        "halves": half,
        "multiple_testing_warning": len(cells) > 10,
        "warning": (
            f"{len(cells)} month-by-fund cells are shown. Testing that many cells will "
            "produce large t-statistics by chance. These are descriptions, not a trading calendar."
        ),
    }


def _window_stats(wealth: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    wealth = np.asarray(wealth, dtype=float)
    if len(wealth) < 2 or not np.isfinite(wealth[0]) or wealth[0] == 0:
        return {"n": int(len(wealth)), "total_return": None, "max_drawdown": None}
    path = wealth / wealth[0]
    dd, peak_i, trough_i = max_drawdown(path)
    recovery = None
    if dd < 0:
        peak_value = path[peak_i]
        after = path[trough_i:]
        hits = np.where(after >= peak_value - 1e-12)[0]
        if len(hits):
            recovery = int(hits[0])
    return {
        "n": int(len(path)),
        "start": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
        "end": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
        "total_return": round(float(path[-1] - 1.0), 6),
        "max_drawdown": round(float(dd), 6),
        "recovery_sessions": recovery,
    }


def stress_report(prices: pd.DataFrame, monthly: pd.DataFrame, l_prices: pd.DataFrame) -> dict:
    """Replay named historical windows. Monthly data covers 2000–02."""
    daily_windows = [
        ("gfc_2007_2009", "2007-10-09", "2009-03-09"),
        ("covid_2020", "2020-02-19", "2020-08-31"),
        ("calendar_2022", "2021-12-31", "2022-12-30"),
        ("iran_2026", "2026-03-02", "2026-05-05"),
        ("taper_2013", "2013-05-22", "2013-12-31"),
        ("hiking_2022", "2022-01-03", "2022-12-30"),
    ]
    index = pd.DatetimeIndex(prices.index)
    panels = []
    series = {fund: prices[fund] for fund in FUNDS}
    for col in l_prices.columns:
        series[col] = l_prices[col]
    for name, start, end in daily_windows:
        mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        funds = {}
        for fund, values in series.items():
            wealth = values.to_numpy(dtype=float)[mask]
            dates = index[mask]
            finite = np.isfinite(wealth)
            if finite.sum() < 2:
                continue
            first = int(np.argmax(finite))
            funds[fund] = _window_stats(wealth[first:], dates[first:])
        panels.append({"id": name, "cadence": "daily", "funds": funds})
    # Monthly windows, compounded from percent returns.
    month = monthly["month"].astype(str).str.slice(0, 7)
    monthly_windows = [
        ("dotcom_2000_2002", "2000-03", "2002-10"),
        ("rate_shock_1994", "1994-01", "1994-12"),
    ]
    for name, start, end in monthly_windows:
        mask = (month >= start) & (month <= end)
        funds = {}
        for src, dest in (("G Fund", "G"), ("F Fund", "F"), ("C Fund", "C"), ("S Fund", "S"), ("I Fund", "I")):
            rets = pd.to_numeric(monthly.loc[mask, src], errors="coerce").to_numpy(dtype=float) / 100.0
            if np.isfinite(rets).sum() < 2:
                continue
            wealth = np.cumprod(1.0 + np.where(np.isfinite(rets), rets, 0.0))
            dates = pd.to_datetime(month[mask] + "-01")
            funds[dest] = _window_stats(wealth, pd.DatetimeIndex(dates))
        panels.append({"id": name, "cadence": "monthly", "funds": funds, "note": "Compounded official monthly returns."})
    return {
        "windows": panels,
        "note": (
            "These are historical sequences applied to a buy-and-hold of each fund, "
            "including the G Fund and the F Fund. The F Fund lost money in the 2022 rate rise. "
            "Recovery is the number of sessions after the trough until the window's own peak is regained, "
            "and it is empty when that did not happen inside the window."
        ),
    }


def missed_best_days(c_returns: np.ndarray, weights: np.ndarray, ks: tuple[int, ...] = (10, 20, 50)) -> dict:
    """How many of the best C Fund sessions were spent in the G Fund."""
    rets = np.asarray(c_returns, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(rets)
    order = np.argsort(np.where(valid, rets, -np.inf))
    ranked = [int(i) for i in order[::-1] if valid[i]]
    worst = [int(i) for i in order if valid[i]]
    rows = []
    weighted = weighted_missed_days(rets, weights, ks)
    for k, w in zip(ks, weighted["rows"]):
        chosen = ranked[:k]
        in_g = [i for i in chosen if weights[i, 0] >= 0.5]
        missed_sum = float(np.sum(rets[in_g])) if in_g else 0.0
        rows.append({"k": k, "missed": int(len(in_g)), "sum_of_missed_simple_returns": round(missed_sum, 6),
                     # Nov 29: partial G shares count too, weighted by the G share actually held.
                     "weighted_missed_return": w["weighted_missed_return"], "partial_g_sessions": w["partial_g_sessions"]})
    best50 = set(ranked[:50])
    worst50 = set(worst[:50])
    near = 0
    for b in best50:
        if any(abs(b - w) <= 10 for w in worst50):
            near += 1
    return {
        "rows": rows,
        "best50_within_10_sessions_of_a_worst50": near,
        "note": (
            "A session counts as missed when the allocation earning that session's return "
            "had at least half its weight in G. The sum is of simple returns, not a compounded gap. "
            f"{near} of the 50 best C Fund sessions fell within 10 sessions of one of the 50 worst."
        ),
    }


def weighted_missed_days(c_returns: np.ndarray, weights: np.ndarray, ks: tuple[int, ...] = (10, 20, 50)) -> dict:
    """Missed best-day return weighted by the actual G share (a 30% G day misses 30% of that day)."""
    rets = np.asarray(c_returns, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(rets)
    order = np.argsort(np.where(valid, rets, -np.inf))[::-1]
    ranked = [int(i) for i in order if valid[i]]
    g = np.clip(np.nan_to_num(weights[:, 0], nan=0.0), 0.0, 1.0)
    rows = []
    for k in ks:
        chosen = ranked[:k]
        rows.append({"k": k, "weighted_missed_return": round(float(sum(rets[i] * g[i] for i in chosen)), 6),
                     "partial_g_sessions": int(sum(1 for i in chosen if 0 < g[i] < 0.5)),
                     "mean_g_share": round(float(np.mean(g[chosen])), 4) if chosen else None})
    return {"rows": rows, "note": "Each best session's return times the G share held that session. Simple returns, not compounded."}


def best_days_table(c_returns: np.ndarray, weights: np.ndarray, dates, n: int = 20) -> dict:
    """Best and worst C Fund sessions with the G share held on each (Best Days Explorer)."""
    rets = np.asarray(c_returns, dtype=float)
    g = np.clip(np.nan_to_num(np.asarray(weights, dtype=float)[:, 0], nan=0.0), 0.0, 1.0)
    valid = np.where(np.isfinite(rets))[0]
    order = valid[np.argsort(rets[valid])]
    stamp = lambda i: pd.Timestamp(dates[i]).strftime("%Y-%m-%d")  # noqa: E731
    row = lambda i: {"date": stamp(i), "c_return": round(float(rets[i]), 6), "g_share": round(float(g[i]), 4)}  # noqa: E731
    return {"best": [row(int(i)) for i in order[::-1][:n]], "worst": [row(int(i)) for i in order[:n]]}


SAMPLE_MIN = 5
SAMPLE_MEDIUM = 20
SAMPLE_LARGE = 60


def sample_badge(n: int | None) -> dict:
    """Small / medium / large sample label; below SAMPLE_MIN the study should be greyed out."""
    n = int(n or 0)
    size = "large" if n >= SAMPLE_LARGE else "medium" if n >= SAMPLE_MEDIUM else "small"
    return {"n": n, "size": size, "below_minimum": n < SAMPLE_MIN, "minimum": SAMPLE_MIN}


_COUNT_KEYS = ("n_events", "n_spikes", "n", "turn_n", "other_n", "nov_apr_n", "may_oct_n", "count")


def study_sample_sizes(report, path: str = "") -> list[dict]:
    """Nov 29: the event or observation count behind every study found in a report (walks nested dicts)."""
    out: list[dict] = []
    if isinstance(report, dict):
        for key in _COUNT_KEYS:
            value = report.get(key)
            if isinstance(value, int | np.integer) and not isinstance(value, bool):
                label = report.get("category") or report.get("fund") or report.get("id") or ""
                out.append({"path": path or "/", "field": key, "label": str(label), **sample_badge(int(value))})
                break
        for k, v in report.items():
            if isinstance(v, dict | list):
                out += study_sample_sizes(v, f"{path}/{k}")
    elif isinstance(report, list):
        for i, v in enumerate(report):
            out += study_sample_sizes(v, f"{path}[{i}]")
    return out


def cost_of_being_wrong(
    chosen: np.ndarray,
    labels: np.ndarray,
    excess: np.ndarray,
    fund: str,
    balance: float = 100_000.0,
) -> dict:
    """Historical h-day excess versus G when this fund was chosen and was not the winner."""
    fund_i = FUNDS.index(fund)
    rows = []
    for i, (pick, label) in enumerate(zip(chosen, labels, strict=False)):
        if pick != fund or label is None or label == fund:
            continue
        value = excess[i, fund_i]
        if np.isfinite(value):
            rows.append(float(value))
    sample = np.asarray(rows, dtype=float)
    if len(sample) == 0:
        return {
            "fund": fund,
            "n_wrong": 0,
            "median_excess_vs_g": None,
            "worst_10pct_excess_vs_g": None,
            "mean_excess_vs_g": None,
            "hypothetical_balance": balance,
            "hypothetical_dollar_at_worst_10pct": None,
            "note": "No comparable out-of-sample misses were found for this fund.",
        }
    median = float(np.median(sample))
    worst = float(np.quantile(sample, 0.10))
    mean = float(np.mean(sample))
    return {
        "fund": fund,
        "n_wrong": int(len(sample)),
        "n_total_comparable": int(np.sum((chosen == fund) & np.array([lab is not None for lab in labels]))),
        "median_excess_vs_g": round(median, 6),
        "worst_10pct_excess_vs_g": round(worst, 6),
        "mean_excess_vs_g": round(mean, 6),
        "hypothetical_balance": balance,
        "hypothetical_dollar_at_median": round(balance * median, 2),
        "hypothetical_dollar_at_worst_10pct": round(balance * worst, 2),
        "note": (
            "These are h-day excess returns versus the G Fund on out-of-sample dates when the policy "
            "chose this fund and a different fund had the higher excess. The dollar figures apply that "
            "historical excess to a hypothetical balance. They are not a forecast."
        ),
    }


def rank_regime_hit_rates(predictions: pd.DataFrame, labels: pd.Series | None = None) -> dict:
    """Break out-of-sample accuracy across bull, bear, high-inflation, and rate-hike regimes.

    ``predictions`` needs a DatetimeIndex and columns ``pick`` and ``label`` (or pass
    ``labels``). Regime flags must already be point-in-time columns on the frame:
    ``bull``, ``high_inflation``, ``rate_hike``. Missing flags are treated as unknown.
    """
    frame = predictions.copy()
    if labels is not None:
        frame["label"] = labels.reindex(frame.index)
    if "pick" not in frame.columns or "label" not in frame.columns:
        raise ValueError("predictions need pick and label columns")
    regimes = {
        "bull": frame["bull"].fillna(0).astype(float) > 0.5 if "bull" in frame.columns else pd.Series(False, index=frame.index),
        "bear": ~(frame["bull"].fillna(0).astype(float) > 0.5) if "bull" in frame.columns else pd.Series(False, index=frame.index),
        "high_inflation": frame["high_inflation"].fillna(0).astype(float) > 0.5 if "high_inflation" in frame.columns else pd.Series(False, index=frame.index),
        "rate_hike": frame["rate_hike"].fillna(0).astype(float) > 0.5 if "rate_hike" in frame.columns else pd.Series(False, index=frame.index),
    }
    rows = []
    comparable = frame["pick"].isin(FUNDS) & frame["label"].isin(FUNDS)
    for name, mask in regimes.items():
        use = comparable & mask
        n = int(use.sum())
        hits = int((frame.loc[use, "pick"] == frame.loc[use, "label"]).sum()) if n else 0
        rows.append({"regime": name, "n": n, "hit_rate": None if n == 0 else round(hits / n, 4),
                     "small_sample": n < 30})
    return {"kind": "regime_hit_rates", "rows": rows,
            "note": "Hit rates are historical out-of-sample descriptions, not forecasts."}


def fold_size_sensitivity(features: pd.DataFrame, labels: np.ndarray, columns: list[str],
                          h: int = 1, lag: int = 1) -> dict:
    """Compare 3-year, 5-year, and expanding training windows on a common OOS period.

    Rolling presets keep only the trailing 3 or 5 years of labels in each fit.
    All three presets start scoring after five years so hit rates share one
    out-of-sample window. Daily cadence is used so a 3-year window still has
    enough rows for the one-year calibration tail.
    """
    from tsppredictor.models.ml import walk_forward_models

    presets = {
        "3y": {"min_span_days": 5 * 365, "max_train_days": 3 * 365},
        "5y": {"min_span_days": 5 * 365, "max_train_days": 5 * 365},
        "expanding": {"min_span_days": 5 * 365, "max_train_days": None},
    }
    rows = []
    y = np.asarray(labels, dtype=object)
    dates = pd.DatetimeIndex(features.index)
    common_start = dates[0] + pd.Timedelta(days=5 * 365) if len(dates) else None
    for name, spec in presets.items():
        fit = walk_forward_models(
            features, y, columns, h=h, lag=lag, cadence="daily", fit_hgb=False,
            min_span_days=spec["min_span_days"], min_rows=504, max_train_days=spec["max_train_days"],
        )
        proba = fit["logistic"]
        picks = []
        truth = []
        for i, row in enumerate(proba):
            if common_start is not None and dates[i] < common_start:
                continue
            if not np.isfinite(row).all() or y[i] not in FUNDS:
                continue
            picks.append(FUNDS[int(np.argmax(row))])
            truth.append(y[i])
        n = len(picks)
        hits = sum(p == t for p, t in zip(picks, truth, strict=False))
        rows.append({
            "window": name,
            "min_span_days": spec["min_span_days"],
            "max_train_days": spec["max_train_days"],
            "n_oos": n,
            "hit_rate": None if n == 0 else round(hits / n, 4),
            "n_retrains": len(fit["retrain_points"]),
            "oos_start": None if common_start is None else str(common_start.date()),
        })
    return {"kind": "fold_size_sensitivity", "rows": rows,
            "note": "Each fit uses only past labels. Rolling windows drop history older than 3 or 5 years. Scores share the post-five-year OOS window."}


def small_sample_sharpe_display(sharpe: float | None, regime_n: int, floor: int = 30) -> dict:
    """Mute a headline Sharpe when the active regime bucket has fewer than ``floor`` OOS days."""
    muted = int(regime_n) < int(floor)
    return {
        "sharpe": None if muted else sharpe,
        "raw_sharpe": sharpe,
        "regime_n": int(regime_n),
        "muted": muted,
        "label": "small sample" if muted else (None if sharpe is None else f"{sharpe:.2f}"),
    }


def compare_l2050_glidepath_drift(prices: pd.DataFrame, l2050: pd.Series, window: int = 252) -> dict:
    """How the L 2050 mix estimate shifts and how that relates to buy-and-hold C."""
    joined = pd.DataFrame({fund: prices[fund] for fund in FUNDS})
    joined["L"] = l2050
    joined = joined.dropna()
    if len(joined) < window + 30:
        return {"available": False, "note": "Not enough overlapping L 2050 prices."}
    rets = joined.pct_change().dropna()
    rows = []
    equity_share = []
    for end in range(window, len(rets), 21):
        tail = rets.iloc[end - window : end]
        coef, _ = nnls(tail[list(FUNDS)].to_numpy(dtype=float), tail["L"].to_numpy(dtype=float))
        total = float(coef.sum())
        weights = coef / total if total > 0 else coef
        equity = float(weights[2] + weights[3] + weights[4])
        equity_share.append(equity)
        rows.append({"date": str(tail.index[-1].date()),
                     "weights": {name: round(float(weights[i]), 4) for i, name in enumerate(FUNDS)},
                     "equity_share": round(equity, 4)})
    l_wealth = (1.0 + rets["L"]).cumprod()
    c_wealth = (1.0 + rets["C"]).cumprod()
    rel = float(l_wealth.iloc[-1] / c_wealth.iloc[-1] - 1.0)
    drift = None if len(equity_share) < 2 else float(equity_share[-1] - equity_share[0])
    return {
        "available": True,
        "window_sessions": window,
        "path": rows,
        "equity_share_change": None if drift is None else round(drift, 4),
        "l2050_vs_c_total": round(rel, 6),
        "note": "Weights are NNLS estimates from trailing returns, not published L 2050 holdings.",
    }


def rolling_alpha_vs_6040(strategy: pd.Series, prices: pd.DataFrame, window: int = 252) -> dict:
    """Rolling excess return and tracking error versus static 60% C / 40% G."""
    px = prices[["C", "G"]].dropna()
    mix = 0.6 * px["C"].pct_change() + 0.4 * px["G"].pct_change()
    aligned = pd.concat({"strategy": strategy, "mix": mix}, axis=1).dropna()
    excess = aligned["strategy"] - aligned["mix"]
    roll_ex = excess.rolling(window, min_periods=window).sum()
    te = excess.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252)
    rows = []
    for stamp in roll_ex.dropna().index[::21]:
        rows.append({"date": str(pd.Timestamp(stamp).date()),
                     "excess_return": round(float(roll_ex.loc[stamp]), 6),
                     "tracking_error": round(float(te.loc[stamp]), 6)})
    return {"kind": "rolling_alpha_vs_6040", "window": window, "rows": rows,
            "note": "Excess is the strategy minus the static 60/40 mix over the trailing window."}


def l_fund_xray(prices: pd.DataFrame, l_prices: pd.Series, window: int = 252) -> dict:
    """Nonnegative least squares of L Fund daily returns on G, F, C, S, and I.

    Weights are rescaled to sum to 1. This is an estimate of the mix, not the holdings.
    """
    joined = pd.DataFrame({fund: prices[fund] for fund in FUNDS})
    joined["L"] = l_prices
    joined = joined.dropna()
    if len(joined) < window + 5:
        return {"available": False, "note": "Not enough overlapping L Fund prices."}
    rets = joined.pct_change().dropna()
    tail = rets.iloc[-window:]
    x = tail[list(FUNDS)].to_numpy(dtype=float)
    y = tail["L"].to_numpy(dtype=float)
    coef, _residual = nnls(x, y)
    total = float(coef.sum())
    weights = coef / total if total > 0 else coef
    return {
        "available": True,
        "fund": str(l_prices.name),
        "window_sessions": window,
        "start": tail.index[0].strftime("%Y-%m-%d"),
        "end": tail.index[-1].strftime("%Y-%m-%d"),
        "weights": {name: round(float(weights[i]), 4) for i, name in enumerate(FUNDS)},
        "note": "Estimate from nonnegative least squares on daily returns. Weights are forced to sum to 1. Not the published L Fund holdings.",
    }


def g_versus_f(prices: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """G and F through rate-rise windows. F can lose money when yields rise."""
    windows = stress_report(prices, monthly, l_prices=pd.DataFrame(index=prices.index))
    wanted = {"calendar_2022", "hiking_2022", "taper_2013", "rate_shock_1994"}
    rows = [row for row in windows["windows"] if row["id"] in wanted]
    return {
        "windows": rows,
        "note": (
            "The G Fund's share price has not fallen in this sample. The F Fund has. "
            "In the 1994 and 2022 rate rises, F was the fund that lost money. "
            "Parking in F is a different risk from parking in G."
        ),
    }


def regime_confidence_bands(returns: pd.Series, labels: pd.Series, min_n: int = 30, n_boot: int = 400, seed: int = 0) -> list[dict]:
    """Bootstrap mean-return bands; regimes with fewer than ``min_n`` sessions are flagged small."""
    from tsppredictor.dec26_pack import regime_confidence_bands as _bands

    return _bands(returns, labels, min_n=min_n, n_boot=n_boot, seed=seed)


FAN_N_BOOT = 2000
FAN_BLOCK = 21
FAN_SEED = 0
FAN_HORIZONS = {"1y": 252, "3y": 252 * 3, "5y": 252 * 5}


def _fan_n_boot(n_boot: int | None) -> int:
    import os

    if n_boot is None:
        raw = os.environ.get("TSP_FAN_N_BOOT", "")
        n_boot = int(raw) if raw.strip().isdigit() else FAN_N_BOOT
    if n_boot < 50:
        raise ValueError("n_boot must be at least 50")
    return int(n_boot)


def _fan_bands(rets: np.ndarray, n_boot: int, block: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    logs = np.log1p(rets)
    for name, horizon in FAN_HORIZONS.items():
        n_blocks = int(np.ceil(horizon / block))
        starts = rng.integers(0, len(rets) - block + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :horizon]
        terminals = np.exp(logs[idx].sum(axis=1))
        qs = np.quantile(terminals, [0.1, 0.25, 0.5, 0.75, 0.9])
        out[name] = {
            "horizon_sessions": horizon,
            "p10": round(float(qs[0]), 4),
            "p25": round(float(qs[1]), 4),
            "p50": round(float(qs[2]), 4),
            "p75": round(float(qs[3]), 4),
            "p90": round(float(qs[4]), 4),
        }
    return out


def fan_chart(fund_returns: np.ndarray, dates: pd.DatetimeIndex, n_boot: int | None = None, seed: int = FAN_SEED,
              block: int = FAN_BLOCK) -> dict:
    """Block-bootstrap terminal wealth at 1, 3, and 5 years. Resampled history, not a forecast.

    Nov 29: ``n_boot`` defaults to 2000 (``TSP_FAN_N_BOOT`` overrides) so the p10/p90 tails stop moving
    from run to run; the block length is a parameter; the output records seed, draws, block length and
    how many non-finite returns were dropped, so any chart can be rebuilt exactly.
    """
    n_boot = _fan_n_boot(n_boot)
    if block < 1:
        raise ValueError("block must be >= 1")
    raw = np.asarray(fund_returns, dtype=float)
    finite = np.isfinite(raw)
    rets = raw[finite]
    dropped = int((~finite).sum())
    leading = int(np.argmax(finite)) if finite.any() else len(raw)
    settings = {"seed": int(seed), "n_boot": n_boot, "block": int(block),
                "dropped_non_finite": dropped, "dropped_inside_sample": max(0, dropped - leading),
                "sessions_used": int(len(rets))}
    if len(rets) < block + 5:
        return {"available": False, "settings": settings}
    note = "Resampled history of this fund's own daily returns. Not a forecast and not a probability of future returns."
    if settings["dropped_inside_sample"]:
        note += (f" {settings['dropped_inside_sample']} missing day(s) inside the sample were dropped, "
                 "which joins the days on either side of each gap.")
    return {
        "available": True,
        "as_of": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
        "paths": _fan_bands(rets, n_boot, block, seed),
        "settings": settings,
        "note": note,
    }


def block_sensitivity(fund_returns: np.ndarray, blocks: tuple[int, ...] = (5, 21, 63), *, n_boot: int | None = None,
                      seed: int = FAN_SEED) -> dict:
    """Fan-chart bands for several block lengths side by side (same seed and draws)."""
    rets = np.asarray(fund_returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    n_boot = _fan_n_boot(n_boot)
    rows = {}
    for b in blocks:
        if len(rets) < b + 5:
            rows[str(b)] = None
            continue
        rows[str(b)] = _fan_bands(rets, n_boot, int(b), seed)
    spread = {}
    for h in FAN_HORIZONS:
        p50 = [r[h]["p50"] for r in rows.values() if r]
        spread[h] = round(max(p50) - min(p50), 4) if p50 else None
    return {"blocks": list(blocks), "bands": rows, "p50_spread": spread, "n_boot": n_boot, "seed": seed,
            "note": "Short blocks break up volatility clusters; long blocks keep them. Wide gaps mean the bands depend on that choice."}


def fan_chart_stability(fund_returns: np.ndarray, seeds=(0, 1, 2, 3, 4), *, n_boot: int | None = None,
                        block: int = FAN_BLOCK) -> dict:
    """How much p10, p50 and p90 move across seeds. Small ranges mean enough draws."""
    rets = np.asarray(fund_returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    n_boot = _fan_n_boot(n_boot)
    runs = [_fan_bands(rets, n_boot, block, int(s)) for s in seeds]
    out = {}
    for h in FAN_HORIZONS:
        out[h] = {q: {"min": min(r[h][q] for r in runs), "max": max(r[h][q] for r in runs),
                      "range": round(max(r[h][q] for r in runs) - min(r[h][q] for r in runs), 4)}
                  for q in ("p10", "p50", "p90")}
    return {"seeds": list(seeds), "n_boot": n_boot, "block": block, "by_horizon": out}


def scarcity_upper_bound(raw_targets: np.ndarray, limited_weights: np.ndarray, fund_returns: np.ndarray,
                         q: float = 0.05) -> dict:
    """A labeled upper bound on the transfer limit. It ignores execution lag."""
    raw = np.asarray(raw_targets, dtype=float)
    held = np.asarray(limited_weights, dtype=float)
    rets = np.asarray(fund_returns, dtype=float)
    if len(raw) != len(held):
        return {"available": False}
    # Days the unconstrained target wanted less G than the limited book actually held.
    wanted_less_g = np.isfinite(raw).all(axis=1) & (raw[:, 0] + 1e-8 < held[:, 0])
    if not 0 < q < 1:
        raise ValueError("q must be between 0 and 1")
    finite = rets[np.isfinite(rets)]
    if not finite.size:
        return {"available": False}
    worst = np.isfinite(rets) & (rets <= np.quantile(finite, q))
    both = wanted_less_g & worst
    label = _quantile_label(q)
    return {
        "available": True,
        "quantile": q,
        "label": label,
        "worst_sessions": int(worst.sum()),
        # Kept for older readers; the old name said "decile" but the cut is the 5% quantile.
        "worst_5pct_sessions": int(worst.sum()) if abs(q - 0.05) < 1e-12 else None,
        # Alias kept for the dec03 scarcity explainer, which reads this key (same count at the default q=0.05).
        "worst_decile_sessions": int(worst.sum()) if abs(q - 0.05) < 1e-12 else None,
        "of_which_limit_kept_more_g": int(both.sum()),
        "note": (
            f"Upper bound that ignores execution lag. It counts the {label} of C Fund sessions on which "
            "the unconstrained target wanted less G than the transfer-limited book held. "
            "It is not an estimate of the value of saving a move."
        ),
    }


def _quantile_label(q: float) -> str:
    if abs(q - 0.10) < 1e-12:
        return "worst decile (10%)"
    if abs(q - 0.25) < 1e-12:
        return "worst quartile (25%)"
    pct = q * 100
    return f"worst {pct:g}%"


def scarcity_at(raw_targets, limited_weights, fund_returns, q: float) -> dict:
    """scarcity_upper_bound() at any chosen quantile, labeled for that quantile."""
    return scarcity_upper_bound(raw_targets, limited_weights, fund_returns, q=q)


def f_drawdown_by_window(harbor: dict) -> list[dict]:
    """Worst F Fund drawdown inside each g_versus_f() rate-rise window, next to G's."""
    rows = []
    for window in harbor.get("windows", []):
        funds = window.get("funds", {})
        f = funds.get("F") or {}
        g = funds.get("G") or {}
        rows.append({
            "id": window.get("id"),
            "cadence": window.get("cadence"),
            "start": f.get("start"),
            "end": f.get("end"),
            "f_max_drawdown": f.get("max_drawdown"),
            "f_total_return": f.get("total_return"),
            "g_max_drawdown": g.get("max_drawdown"),
            "g_total_return": g.get("total_return"),
        })
    return rows
