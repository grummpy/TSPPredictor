"""Block-bootstrap intervals, deflated Sharpe, calibration, and verdicts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from tsppredictor.backtest.metrics import cagr


def block_bootstrap_excess_cagr(
    strategy_returns: np.ndarray,
    baseline_returns: np.ndarray,
    dates: pd.DatetimeIndex,
    block: int = 21,
    n_boot: int = 400,
    seed: int = 0,
) -> dict:
    """90% interval for CAGR(strategy) minus CAGR(baseline) on block-resampled paths.

    Each path keeps the original calendar span, so the CAGR exponent matches the
    reported point estimate.
    """
    rs = np.asarray(strategy_returns, dtype=float)
    rb = np.asarray(baseline_returns, dtype=float)
    n = len(rs)
    point_s = cagr(np.cumprod(1.0 + _zero_first(rs)), dates)
    point_b = cagr(np.cumprod(1.0 + _zero_first(rb)), dates)
    point = point_s - point_b
    if n < block + 2:
        return {"excess_cagr": point, "ci90": [point, point], "n_boot": 0, "seed": seed, "block": block}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    excess = np.empty(n_boot)
    days = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days, 1)
    for i in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in starts[i]])[:n]
        growth_s = np.prod(1.0 + rs[idx])
        growth_b = np.prod(1.0 + rb[idx])
        excess[i] = growth_s ** (365.25 / days) - growth_b ** (365.25 / days)
    low, high = np.quantile(excess, [0.05, 0.95])
    # Seed and block length are part of the result so the interval can be reproduced.
    return {"excess_cagr": float(point), "ci90": [float(low), float(high)], "n_boot": n_boot, "seed": seed, "block": block}


def _zero_first(rets: np.ndarray) -> np.ndarray:
    out = np.asarray(rets, dtype=float).copy()
    out[0] = 0.0
    return out


def period_sharpe(excess: np.ndarray) -> float:
    x = np.asarray(excess, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0
    sd = np.std(x, ddof=1)
    if sd <= 0:
        return 0.0
    return float(np.mean(x) / sd)


def deflated_sharpe_ratio(excess: np.ndarray, n_trials: int) -> float:
    """Probability that the Sharpe exceeds the expected maximum under N trials.

    Bailey and Lopez de Prado (2014). The Sharpe is per observation, not annualized.
    """
    x = np.asarray(excess, dtype=float)
    x = x[np.isfinite(x)]
    t = len(x)
    if t < 10:
        return 0.0
    sr = period_sharpe(x)
    skew = float(pd.Series(x).skew())
    kurt = float(pd.Series(x).kurt() + 3.0)  # pandas kurtosis is excess kurtosis
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0
    n_trials = max(int(n_trials), 1)
    euler = 0.5772156649015329
    if n_trials == 1:
        sr0 = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        var_factor = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2
        var_sr = max(var_factor, 1e-12) / (t - 1)
        sr0 = np.sqrt(var_sr) * ((1 - euler) * z1 + euler * z2)
    denom = np.sqrt(max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2, 1e-12))
    stat = (sr - sr0) * np.sqrt(t - 1) / denom
    return float(norm.cdf(stat))


def verdict(excess_cagr: float, ci90: list[float], dsr: float | None) -> str:
    """Beat only when the point estimate and the 90% interval are positive and DSR >= 0.95.

    A negative point estimate whose interval lies entirely below zero is
    Underperformed. Everything else is Inconclusive, including a loss that
    is not distinguishable from noise.
    """
    low, high = ci90
    if excess_cagr > 0 and low > 0 and dsr is not None and dsr >= 0.95:
        return "Beat"
    if excess_cagr < 0 and high < 0:
        return "Underperformed"
    return "Inconclusive"


def reliability(probabilities: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability table for the probability of the chosen class, plus multiclass scores.

    ``probabilities`` is either a 1-d confidence or a 2-d probability matrix.
    ``outcomes`` is 1 when the decision was right, aligned to each row.
    When a matrix is passed, Brier and log loss use the matrix and ``y_class``.
    """
    conf = np.asarray(probabilities, dtype=float)
    right = np.asarray(outcomes, dtype=float)
    mask = np.isfinite(conf) & np.isfinite(right)
    conf = conf[mask]
    right = right[mask]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    counts = []
    for i in range(n_bins):
        if i == n_bins - 1:
            sel = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            sel = (conf >= edges[i]) & (conf < edges[i + 1])
        n = int(sel.sum())
        counts.append(n)
        bins.append(
            {
                "low": float(edges[i]),
                "high": float(edges[i + 1]),
                "n": n,
                "mean_predicted": float(conf[sel].mean()) if n else None,
                "empirical_rate": float(right[sel].mean()) if n else None,
            }
        )
    return {"bins": bins, "n": int(len(conf)), "count_sum": int(sum(counts))}


def brier_skill_binary(prob: np.ndarray, outcome: np.ndarray, base_rate: float | None = None) -> dict:
    p = np.asarray(prob, dtype=float)
    y = np.asarray(outcome, dtype=float)
    mask = np.isfinite(p) & np.isfinite(y)
    p = np.clip(p[mask], 0.0, 1.0)
    y = y[mask]
    if len(y) == 0:
        return {"brier": None, "log_loss": None, "brier_skill": None, "n": 0}
    brier = float(np.mean((p - y) ** 2))
    rate = float(y.mean()) if base_rate is None else float(base_rate)
    brier_ref = float(np.mean((rate - y) ** 2))
    skill = float(1.0 - brier / brier_ref) if brier_ref > 0 else 0.0
    pp = np.clip(p, 1e-6, 1 - 1e-6)
    logloss = float(-np.mean(y * np.log(pp) + (1 - y) * np.log(1 - pp)))
    return {"brier": brier, "log_loss": logloss, "brier_skill": skill, "n": int(len(y)), "base_rate": rate}


def multiclass_brier(proba: np.ndarray, y: np.ndarray, classes: list[str]) -> float:
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    one = np.zeros_like(proba)
    index = {name: i for i, name in enumerate(classes)}
    for row, label in enumerate(y):
        if label in index:
            one[row, index[label]] = 1.0
    return float(np.mean(np.sum((proba - one) ** 2, axis=1)))

def audit_backtest_t_plus_1_slippage(
    requests: list[dict],
    prices: pd.DataFrame,
    calendar=None,
    slippage_bps: float = 0.0,
) -> dict:
    """Enforce realistic T+1 noon-ET cutoff execution pricing on simulated IFT switches."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from tsppredictor.calendar import TSPCalendar

    et = ZoneInfo("America/New_York")
    cal = calendar or TSPCalendar(prices.index)
    idx = pd.DatetimeIndex(prices.index)
    rows = []
    violations = 0
    total_slip = 0.0
    for req in requests:
        raw_ts = str(req["requested_at"])
        if "T" in raw_ts or " " in raw_ts:
            dt = datetime.fromisoformat(raw_ts)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=et)
            else:
                dt = dt.astimezone(et)
        else:
            dt = datetime.fromisoformat(raw_ts).replace(hour=13, minute=0, tzinfo=et)
        post_d = cal.posting_date(dt)
        post_ts = pd.Timestamp(post_d)
        sim_raw = req.get("simulated_fill_date")
        sim_ts = pd.Timestamp(sim_raw) if sim_raw else post_ts
        violation = sim_ts < post_ts
        if violation:
            violations += 1
        to_fund = str(req["to_fund"]).upper()
        req_day = pd.Timestamp(dt.date())
        req_pos = int(idx.searchsorted(req_day, side="left"))
        # Delayed and early simulated fills are priced on the date the simulation
        # reports. Do not substitute a price from a different trading day.
        execution_day = pd.Timestamp(sim_ts.date())
        post_pos = int(idx.searchsorted(execution_day, side="left"))
        execution_day_present = post_pos < len(idx) and pd.Timestamp(idx[post_pos]).normalize() == execution_day
        req_px = float(prices[to_fund].iloc[req_pos]) if (to_fund in prices.columns and req_pos < len(idx)) else None
        if req_px is not None and not (np.isfinite(req_px) and req_px > 0):
            req_px = None
        price_unavailable = not (to_fund in prices.columns and execution_day_present)
        fill_px = float(prices[to_fund].iloc[post_pos]) if not price_unavailable else None
        # A posting row that exists but holds a missing/invalid fund price is still unavailable.
        if fill_px is not None and not (np.isfinite(fill_px) and fill_px > 0):
            price_unavailable = True
            fill_px = None
        if price_unavailable:
            violations += 1
        if fill_px is not None and slippage_bps:
            fill_px = fill_px * (1.0 + float(slippage_bps) / 10000.0)
        slip = ((fill_px - req_px) / req_px) if (req_px and fill_px is not None and req_px > 0) else None
        if slip is not None:
            total_slip += slip
        rows.append({
            "requested_at": dt.isoformat(),
            "from_fund": str(req.get("from_fund", "G")).upper(),
            "to_fund": to_fund,
            "required_posting_date": post_d.isoformat(),
            "simulated_fill_date": sim_ts.date().isoformat(),
            "lookahead_violation": violation,
            "price_unavailable": price_unavailable,
            "request_day_price": req_px,
            "execution_price": fill_px,
            "execution_slippage": round(slip, 6) if slip is not None else None,
        })
    return {
        "passed": violations == 0,
        "violation_count": violations,
        "slippage_bps": float(slippage_bps),
        "cumulative_slippage": round(total_slip, 6),
        "audited_switches": rows,
    }
