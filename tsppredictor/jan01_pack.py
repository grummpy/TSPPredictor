"""Jan 1, 2027 Daily Idea Pack — TSP Predictor (30 core items: 10 functions, 10 improvements, 10 add-ons).

Reuses TSPPredictor's core backtest, IFT, calendar, feature-spec, and release-calendar
modules, and delegates ML pre-train quality checks (as-of joins, split leakage, target
leakage, unit drift, freshness, small-sample honesty, calibration, and model cards) to
grummpy/ml-quality-workbench via tsppredictor.ml_quality_bridge.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tsppredictor.backtest.honesty import verdict as honesty_verdict
from tsppredictor.backtest.metrics import cagr, max_drawdown, sharpe_vs
from tsppredictor.backtest.walkforward import (
    FUNDS,
    label_price_end,
    last_train_index,
    simulate_targets,
)
from tsppredictor.calendar import TSPCalendar
from tsppredictor.data.ingest_macro import FRED_SERIES
from tsppredictor.data.release_calendar import SHUTDOWN_MONTHS, calendar_table
from tsppredictor.features.lags import asof_values
from tsppredictor.features.spec import FEATURES as FEATURE_SPECS
from tsppredictor.ml_quality_bridge import run_tsp_pretrain_gate
from tsppredictor.rules.ift import TransferBook, as_weights

ET = ZoneInfo("America/New_York")

# =============================================================================
# 10 TSP FUNCTIONS (exact names & signatures from the Jan 1 Idea Pack)
# =============================================================================


def compute_weight_drift(
    initial_weights: str | np.ndarray | Mapping[str, float],
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Return daily portfolio weights from holding an allocation without rebalancing."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    if px.empty:
        return pd.DataFrame(columns=list(FUNDS), index=px.index, dtype=float)
    w0 = as_weights(dict(initial_weights) if isinstance(initial_weights, Mapping) else initial_weights)
    arr = px.to_numpy(dtype=float)
    if not np.isfinite(arr[0]).all() or np.any(arr[0] <= 0):
        raise ValueError("initial session prices must be finite and positive")
    growth = arr / arr[0]
    values = growth * w0[None, :]
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0) or not np.isfinite(totals).all():
        raise ValueError("prices produced non-positive or non-finite portfolio value")
    drifted = values / totals
    return pd.DataFrame(drifted, index=px.index, columns=list(FUNDS))


def compare_starting_year_cohorts(
    strategy: Callable[[pd.DataFrame], np.ndarray | pd.DataFrame],
    prices: pd.DataFrame,
    *,
    lag: int = 1,
) -> dict[str, Any]:
    """Run the same strategy from each January since data began and compare outcomes."""
    px = prices.loc[:, list(FUNDS)].astype(float).sort_index()
    dates = pd.DatetimeIndex(px.index)
    years = sorted(set(dates.year))
    cohorts: list[dict[str, Any]] = []
    for yr in years:
        sub = px.loc[dates.year >= yr]
        if len(sub) < max(20, lag + 5):
            continue
        output = strategy(sub)
        if isinstance(output, pd.DataFrame):
            frame = output.copy()
            default_columns = pd.RangeIndex(5)
            if (
                not frame.columns.is_unique
                or not frame.index.is_unique
                or len(frame.index) != len(sub)
                or len(frame.columns) != len(FUNDS)
            ):
                raise ValueError("cohort target DataFrame must have unique sessions and five TSP funds")
            if not frame.columns.equals(default_columns):
                if set(frame.columns) != set(FUNDS):
                    raise ValueError("cohort target DataFrame columns must be G, F, C, S, I")
                frame = frame.loc[:, list(FUNDS)]
            if not frame.index.equals(sub.index):
                if frame.index.equals(pd.RangeIndex(len(sub))):
                    frame.index = sub.index
                else:
                    if not sub.index.is_unique or set(frame.index) != set(sub.index):
                        raise ValueError("cohort target DataFrame sessions must match price sessions")
                    frame = frame.loc[sub.index]
            output = frame
        elif isinstance(output, pd.Series):
            if not output.index.is_unique:
                raise ValueError("cohort target Series must have unique labels")
            if set(output.index) == set(FUNDS) and len(output) == len(FUNDS):
                output = output.loc[list(FUNDS)]
            elif not output.index.equals(pd.RangeIndex(len(FUNDS))):
                raise ValueError("cohort target Series must name G, F, C, S, I")
        targets = np.asarray(output, dtype=float)
        if targets.ndim == 1:
            targets = np.tile(as_weights(targets), (len(sub), 1))
        sim = simulate_targets(pd.DatetimeIndex(sub.index), targets, lag=lag, prices=sub)
        w = np.asarray(sim["weights"], dtype=float)
        rets = sub.pct_change().fillna(0.0).to_numpy(dtype=float)
        port_r = np.sum(w * rets, axis=1)
        port_r[0] = 0.0
        eq = np.cumprod(1.0 + port_r)
        cohorts.append(
            {
                "start_year": int(yr),
                "start_date": str(pd.Timestamp(sub.index[0]).date()),
                "end_date": str(pd.Timestamp(sub.index[-1]).date()),
                "sessions": int(len(sub)),
                "cagr": float(cagr(eq, pd.DatetimeIndex(sub.index))),
                "total_return": float(eq[-1] - 1.0),
                "max_drawdown": float(max_drawdown(eq)[0]),
                "sharpe": float(sharpe_vs(port_r, np.zeros_like(port_r))),
            }
        )
    cagrs = [c["cagr"] for c in cohorts]
    return {
        "cohorts": cohorts,
        "count": len(cohorts),
        "best_cohort": max(cohorts, key=lambda c: c["cagr"]) if cohorts else None,
        "worst_cohort": min(cohorts, key=lambda c: c["cagr"]) if cohorts else None,
        "cagr_spread": float(max(cagrs) - min(cagrs)) if cagrs else 0.0,
    }


def estimate_inflation_adjusted_balance(
    series: pd.Series,
    cpi: pd.DataFrame | pd.Series,
    *,
    available_date_col: str = "available_date",
    value_col: str = "cpi",
) -> pd.DataFrame:
    """Convert a balance/share-price path into real purchasing-power terms using only as-of CPI."""
    s = pd.Series(series, dtype=float).sort_index()
    dates = pd.DatetimeIndex(s.index)
    if s.empty:
        return pd.DataFrame(columns=["nominal", "cpi_asof", "deflator", "real_balance"])
    if isinstance(cpi, pd.Series):
        cpi_df = pd.DataFrame({available_date_col: pd.to_datetime(cpi.index), value_col: cpi.to_numpy(dtype=float)})
    else:
        cpi_df = cpi.copy()
        if available_date_col not in cpi_df.columns:
            raise ValueError(f"cpi DataFrame must include {available_date_col!r} for publication-lag safety")
        cpi_df[available_date_col] = pd.to_datetime(cpi_df[available_date_col])
    cpi_df = cpi_df[[available_date_col, value_col]].dropna().sort_values(available_date_col)
    if cpi_df.empty or (cpi_df[value_col] <= 0).any():
        raise ValueError("cpi values must be non-empty and strictly positive")

    left = pd.DataFrame({"date": dates, "nominal": s.to_numpy(dtype=float)})
    merged = pd.merge_asof(
        left.sort_values("date"),
        cpi_df.rename(columns={available_date_col: "date", value_col: "cpi_asof"}),
        on="date",
        direction="backward",
    )
    first_valid = merged["cpi_asof"].dropna()
    if first_valid.empty:
        raise ValueError("no CPI values were available on or before the series dates")
    base_cpi = float(first_valid.iloc[0])
    # Preserve NaN for dates preceding the earliest published CPI observation (no backfill lookahead)
    merged["deflator"] = base_cpi / merged["cpi_asof"]
    merged["real_balance"] = merged["nominal"] * merged["deflator"]
    return merged.set_index("date")


def _align_probability_inputs(
    probabilities: Mapping[str, np.ndarray | pd.DataFrame],
    dates: pd.DatetimeIndex | None = None,
) -> dict[str, np.ndarray]:
    """Align labeled probability frames by fund and session; arrays remain positional."""
    names = sorted(probabilities.keys())
    frames = [probabilities[n] for n in names if isinstance(probabilities[n], pd.DataFrame)]
    columns = None
    index = None
    if frames:
        ref = frames[0]
        columns = ref.columns
        index = ref.index
    if columns is not None and columns.is_unique:
        fund_set = set(FUNDS)
        if len(columns) == len(FUNDS) and set(columns) == fund_set:
            columns = pd.Index(FUNDS)
    for name in names:
        value = probabilities[name]
        if not isinstance(value, pd.DataFrame):
            continue
        if not value.columns.is_unique or not value.index.is_unique:
            raise ValueError(f"{name} probability DataFrame must have unique funds and sessions")
        if len(value.columns) != len(columns) or set(value.columns) != set(columns):
            raise ValueError("all model probability DataFrames must have the same fund columns")
        if len(value.index) != len(index) or set(value.index) != set(index):
            raise ValueError("all model probability DataFrames must have the same sessions")

    if dates is not None and index is not None:
        if (
            len(dates) != len(index)
            or not dates.is_unique
            or dates.hasnans
            or set(index) != set(dates)
        ):
            raise ValueError("atlas dates must match the labeled probability sessions exactly")
        index = dates

    aligned: dict[str, np.ndarray] = {}
    for name in names:
        value = probabilities[name]
        if isinstance(value, pd.DataFrame):
            arr = np.asarray(value.loc[index, columns], dtype=float)
        else:
            arr = np.asarray(value, dtype=float)
            if arr.ndim == 1:
                arr = arr[None, :]
        aligned[name] = arr
    return aligned


def measure_model_disagreement(
    probabilities: Mapping[str, np.ndarray | pd.DataFrame],
) -> dict[str, Any]:
    """Calculate disagreement among logistic regression, gradient boosting, and rule components."""
    names = sorted(probabilities.keys())
    if len(names) < 2:
        raise ValueError("probabilities must contain at least 2 model components")
    aligned = _align_probability_inputs(probabilities)
    raw = [aligned[name] for name in names]
    shape = raw[0].shape
    if any(m.shape != shape for m in raw):
        raise ValueError("all model probability matrices must have identical shape")

    # Native walk-forward outputs contain NaN rows during warm-up and skipped folds.
    valid = np.ones(shape[0], dtype=bool)
    for m in raw:
        valid &= np.all(np.isfinite(m) & (m >= 0), axis=1) & (np.sum(m, axis=1) > 0)

    def per_session(values: np.ndarray) -> list[float | None]:
        result: list[float | None] = [None] * shape[0]
        for i, value in zip(np.flatnonzero(valid), values):
            result[int(i)] = float(value)
        return result

    jsd: list[float | None] = [None] * shape[0]
    tv: list[float | None] = [None] * shape[0]
    unanimous_rate = mean_jsd = max_jsd = mean_tv = None
    high: list[int] = []
    if np.any(valid):
        mats = []
        for m in raw:
            arr = np.clip(m[valid], 1e-12, 1.0)
            mats.append(arr / arr.sum(axis=1, keepdims=True))
        stacked = np.stack(mats, axis=0)  # (M, N_valid, K)
        mean_p = stacked.mean(axis=0)
        # Jensen-Shannon divergence across M models per session: H(mean) - mean(H(m))
        h_mean = -np.sum(mean_p * np.log2(np.clip(mean_p, 1e-12, 1.0)), axis=1)
        h_each = -np.sum(stacked * np.log2(np.clip(stacked, 1e-12, 1.0)), axis=2)
        jsd_valid = np.maximum(h_mean - h_each.mean(axis=0), 0.0)

        # Mean pairwise total variation distance
        m_count = len(mats)
        tv_sum = np.zeros(int(valid.sum()), dtype=float)
        pairs = 0
        for i in range(m_count):
            for j in range(i + 1, m_count):
                tv_sum += 0.5 * np.sum(np.abs(mats[i] - mats[j]), axis=1)
                pairs += 1
        tv_valid = tv_sum / max(pairs, 1)
        top_choices = np.argmax(stacked, axis=2)
        unanimous = np.all(top_choices == top_choices[0:1, :], axis=0)
        jsd = per_session(jsd_valid)
        tv = per_session(tv_valid)
        unanimous_rate = float(np.mean(unanimous))
        mean_jsd = float(np.mean(jsd_valid))
        max_jsd = float(np.max(jsd_valid))
        mean_tv = float(np.mean(tv_valid))
        high = [int(i) for i in np.flatnonzero(valid)[~unanimous]]

    return {
        "models": names,
        "sessions": int(shape[0]),
        "evaluated_sessions": int(valid.sum()),
        "unavailable_indices": [int(i) for i in np.flatnonzero(~valid)],
        "jsd_per_session": jsd,
        "tv_per_session": tv,
        "unanimous_rate": unanimous_rate,
        "mean_jsd": mean_jsd,
        "max_jsd": max_jsd,
        "mean_tv": mean_tv,
        "high_disagreement_indices": high,
    }


def compute_return_seasonality_null(
    prices: pd.Series | pd.DataFrame,
    permutations: int = 200,
    *,
    fund: str = "C",
    seed: int = 0,
) -> dict[str, Any]:
    """Test whether monthly return patterns differ from randomly shuffled sessions."""
    if isinstance(prices, pd.DataFrame):
        s = prices[fund].astype(float)
    else:
        s = prices.astype(float)
    rets = s.pct_change().dropna()
    if len(rets) < 24:
        raise ValueError("need at least 24 return sessions for seasonality permutation test")
    months = pd.DatetimeIndex(rets.index).month.to_numpy(dtype=int)
    vals = rets.to_numpy(dtype=float)
    n = len(vals)
    rng = np.random.default_rng(seed)

    # Precompute one-hot month indicator matrix (12, N) for vectorized permutation means
    month_counts = np.bincount(months, minlength=13)[1:].astype(float)
    present_months = [m for m in range(1, 13) if month_counts[m - 1] > 0]
    indicator = np.zeros((12, n), dtype=float)
    indicator[months - 1, np.arange(n)] = 1.0
    safe_counts = np.where(month_counts > 0, month_counts, 1.0)
    obs_means = (indicator @ vals) / safe_counts

    # Vectorized batched permutations (avoiding inner Python loop over months)
    perm_matrix = np.empty((permutations, n), dtype=float)
    for i in range(permutations):
        perm_matrix[i] = rng.permutation(vals)
    null_means = (perm_matrix @ indicator.T) / safe_counts[None, :]  # (P, 12)

    pooled_mean = float(np.mean(vals))
    out_months: list[dict[str, Any]] = []
    for m in present_months:
        col = null_means[:, m - 1]
        obs = float(obs_means[m - 1])
        p05, p95 = np.quantile(col, [0.05, 0.95])
        p_val = float((np.sum(np.abs(col - pooled_mean) >= abs(obs - pooled_mean)) + 1) / (permutations + 1))
        out_months.append(
            {
                "month": int(m),
                "n_sessions": int(month_counts[m - 1]),
                "observed_mean": obs,
                "null_p05": float(p05),
                "null_p95": float(p95),
                "two_sided_p": p_val,
                "significant_05": bool(p_val < 0.05),
            }
        )
    return {"fund": fund, "permutations": int(permutations), "months": out_months}


def identify_drawdown_underwater_periods(equity: pd.Series | np.ndarray) -> list[dict[str, Any]]:
    """Return start, trough, recovery date, depth, and duration of every drawdown episode."""
    if isinstance(equity, pd.Series):
        idx = list(equity.index)
        vals = equity.to_numpy(dtype=float)
    else:
        vals = np.asarray(equity, dtype=float)
        idx = list(range(len(vals)))
    first = next((i for i, value in enumerate(vals) if np.isfinite(value)), None)
    if first is None:
        return []
    episodes: list[dict[str, Any]] = []
    peak_val = float(vals[first])
    peak_i = first
    in_dd = False
    trough_val = peak_val
    trough_i = first

    def _fmt(k: Any) -> Any:
        return str(pd.Timestamp(k).date()) if isinstance(k, pd.Timestamp | datetime) else k

    for i in range(first + 1, len(vals)):
        v = float(vals[i])
        if not np.isfinite(v):
            continue
        if v >= peak_val:
            if in_dd:
                episodes.append(
                    {
                        "start": _fmt(idx[peak_i]),
                        "trough": _fmt(idx[trough_i]),
                        "recovery": _fmt(idx[i]),
                        "depth": float(trough_val / peak_val - 1.0),
                        "duration_sessions": int(i - peak_i),
                        "to_trough_sessions": int(trough_i - peak_i),
                        "recovery_sessions": int(i - trough_i),
                    }
                )
                in_dd = False
            peak_val = v
            peak_i = i
        else:
            if not in_dd:
                in_dd = True
                trough_val = v
                trough_i = i
            elif v < trough_val:
                trough_val = v
                trough_i = i

    if in_dd:
        episodes.append(
            {
                "start": _fmt(idx[peak_i]),
                "trough": _fmt(idx[trough_i]),
                "recovery": None,
                "depth": float(trough_val / peak_val - 1.0),
                "duration_sessions": int(len(vals) - 1 - peak_i),
                "to_trough_sessions": int(trough_i - peak_i),
                "recovery_sessions": None,
            }
        )
    return episodes


def validate_share_price_monotonic_dates(
    snapshot: pd.DataFrame,
    *,
    max_gap_days: int = 5,
    as_of: str | None = None,
    freshness_sla_days: int = 5,
) -> dict[str, Any]:
    """Check daily share prices for duplicate dates, non-monotonic order, gaps, and nonpositive values."""
    issues: list[str] = []
    if snapshot.empty:
        return {"valid": False, "rows": 0, "issues": ["snapshot is empty"], "freshness_gate": None}
    dates = pd.DatetimeIndex(pd.to_datetime(snapshot.index))
    dup_mask = dates.duplicated()
    duplicates = [str(d.date()) for d in dates[dup_mask]]
    if duplicates:
        issues.append(f"duplicate dates: {duplicates[:5]}")
    is_monotonic = bool(dates.is_monotonic_increasing)
    if not is_monotonic:
        issues.append("dates are not strictly monotonic increasing")

    gaps: list[dict[str, Any]] = []
    if len(dates) >= 2:
        diffs = np.diff(dates.asi8) // (86400 * 10**9)
        for i, gap in enumerate(diffs):
            if int(gap) > max_gap_days:
                gaps.append({"from": str(dates[i].date()), "to": str(dates[i + 1].date()), "calendar_days": int(gap)})
    if gaps:
        issues.append(f"{len(gaps)} date gap(s) > {max_gap_days} calendar days")

    fund_cols = [c for c in FUNDS if c in snapshot.columns]
    nonpositive: dict[str, int] = {}
    nonfinite: dict[str, int] = {}
    for col in fund_cols:
        s = pd.to_numeric(snapshot[col], errors="coerce")
        bad = int((s.dropna() <= 0).sum())
        if bad > 0:
            nonpositive[col] = bad
            issues.append(f"{col} has {bad} non-positive price(s)")
        missing = int((~np.isfinite(s.to_numpy(dtype=float))).sum())
        if missing > 0:
            nonfinite[col] = missing
            issues.append(f"{col} has {missing} missing or non-finite price(s)")

    freshness_gate = None
    if as_of is not None and len(dates) >= 2:
        # Delegate freshness check to ml-quality-workbench pre-train gate
        half = max(1, len(snapshot) // 2)
        numeric_cols = [c for c in fund_cols if snapshot[c].notna().any()]
        tr = pd.DataFrame(
            {
                "decision_date": [str(d.date()) for d in dates[:half]],
                "feature_date": [str(d.date()) for d in dates[:half]],
                "label": np.zeros(half, dtype=int),
                **{c: pd.to_numeric(snapshot[c].iloc[:half], errors="coerce").fillna(1.0).to_numpy() for c in numeric_cols},
            }
        )
        te = pd.DataFrame(
            {
                "decision_date": [str(d.date()) for d in dates[half:]],
                "feature_date": [str(d.date()) for d in dates[half:]],
                "label": np.zeros(len(dates) - half, dtype=int),
                **{c: pd.to_numeric(snapshot[c].iloc[half:], errors="coerce").fillna(1.0).to_numpy() for c in numeric_cols},
            }
        )
        freshness_gate = run_tsp_pretrain_gate(
            tr,
            te,
            model_name="tsp-snapshot-freshness",
            feature_cols=numeric_cols,
            reference_date=as_of,
            last_obs_date=str(dates[-1].date()),
            freshness_sla_days=freshness_sla_days,
            min_sample_n=1,
        )
        for chk in freshness_gate.get("checks", []):
            if chk["module"] == "freshness" and chk["status"] == "FAIL":
                issues.append(f"freshness gate FAIL: {chk['detail']}")

    return {
        "valid": len(issues) == 0,
        "rows": int(len(snapshot)),
        "duplicates": duplicates,
        "monotonic": is_monotonic,
        "gaps": gaps,
        "nonpositive": nonpositive,
        "issues": issues,
        "freshness_gate": freshness_gate,
    }


def attribute_return_by_holding(
    history: Sequence[Mapping[str, Any]],
    prices: pd.DataFrame,
) -> dict[str, Any]:
    """Attribute historical portfolio return to each fund across accepted transfer intervals."""
    px = prices.loc[:, list(FUNDS)].astype(float).sort_index()
    dates = pd.DatetimeIndex(px.index)
    if px.empty:
        return {"total_return": 0.0, "by_fund": {f: 0.0 for f in FUNDS}, "intervals": []}

    events = sorted(
        [(pd.Timestamp(ev["posting_date"]), as_weights(ev["weights"])) for ev in history],
        key=lambda x: x[0],
    )
    if not events:
        raise ValueError("history must contain at least one initial/accepted allocation")

    rets = px.pct_change().fillna(0.0).to_numpy(dtype=float)
    n = len(px)
    weights = np.zeros((n, len(FUNDS)), dtype=float)
    intervals: list[dict[str, Any]] = []

    # Vectorized per-interval drift matching simulate_targets:
    # initial allocation starts at session 0; subsequent transfers post at close[pos]
    # so prior holdings earn session pos and new weights earn starting at session pos + 1
    # drifting from close[pos].
    arr_px = px.to_numpy(dtype=float)
    # Tuples of (earn_start_idx, drift_base_idx, weights)
    boundaries: list[tuple[int, int, np.ndarray]] = [(0, 0, events[0][1])]
    for ev_dt, ev_w in events[1:]:
        pos = int(dates.searchsorted(ev_dt, side="left"))
        if pos >= n - 1:
            continue
        earn_start = pos + 1
        if boundaries[-1][0] == earn_start:
            boundaries[-1] = (earn_start, pos, ev_w)
        else:
            boundaries.append((earn_start, pos, ev_w))

    for bi, (start_i, base_i, w_init) in enumerate(boundaries):
        end_i = boundaries[bi + 1][0] if bi + 1 < len(boundaries) else n
        if start_i >= end_i:
            continue
        # Session t earns return using weights drifted from close[base_i] to close[t - 1]
        prev_indices = np.maximum(np.arange(start_i, end_i) - 1, base_i)
        held = w_init != 0
        base_prices = arr_px[base_i : base_i + 1, held]
        held_prices = arr_px[start_i:end_i][:, held]
        previous_prices = arr_px[prev_indices][:, held]
        for values in (base_prices, held_prices, previous_prices):
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(
                    f"held fund prices must be finite and positive in attribution interval "
                    f"{dates[start_i].date()} through {dates[end_i - 1].date()}"
                )
        # Unheld funds, including those not yet launched, contribute no portfolio value.
        vals = np.zeros((end_i - start_i, len(FUNDS)), dtype=float)
        vals[:, held] = (previous_prices / base_prices) * w_init[held][None, :]
        tots = vals.sum(axis=1, keepdims=True)
        weights[start_i:end_i] = np.where(tots > 0, vals / tots, w_init[None, :])
        intervals.append(
            {
                "start": str(dates[start_i].date()),
                "end": str(dates[end_i - 1].date()),
                "sessions": int(end_i - start_i),
            }
        )

    # Exact wealth-scaled Brinson/holding contribution so contributions sum to exact total return
    port_r = np.sum(weights * rets, axis=1)
    port_r[0] = 0.0
    wealth_before = np.concatenate([[1.0], np.cumprod(1.0 + port_r)[:-1]])
    contrib_matrix = wealth_before[:, None] * (weights * rets)
    contrib_matrix[0] = 0.0
    by_fund = {f: float(contrib_matrix[:, i].sum()) for i, f in enumerate(FUNDS)}
    total_ret = float(np.prod(1.0 + port_r) - 1.0)
    return {"total_return": total_ret, "by_fund": by_fund, "intervals": intervals}


def bootstrap_paired_strategy_difference(
    a: np.ndarray | pd.Series,
    b: np.ndarray | pd.Series,
    block_size: int = 21,
    *,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute a vectorized paired block-bootstrap interval for strategy A minus strategy B.

    When both inputs are pandas Series they are paired by index label: only
    sessions present in both are kept, in chronological index order. Array
    inputs are paired positionally.
    """
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        sa = a.astype(float).sort_index()
        sb = b.astype(float).sort_index()
        if not sa.index.is_unique or not sb.index.is_unique:
            raise ValueError("strategy return series indexes must have unique session labels")
        common = sa.index.intersection(sb.index).sort_values()
        if len(common) < len(sa) or len(common) < len(sb):
            sa = sa.loc[common]
            sb = sb.loc[common]
        else:
            sb = sb.reindex(common)
            sa = sa.reindex(common)
        a, b = sa.to_numpy(dtype=float), sb.to_numpy(dtype=float)
    ra = np.asarray(a, dtype=float)
    rb = np.asarray(b, dtype=float)
    if ra.shape != rb.shape:
        raise ValueError("strategy return arrays a and b must have identical shape")
    mask = np.isfinite(ra) & np.isfinite(rb)
    ra = ra[mask]
    rb = rb[mask]
    n = len(ra)
    if n < 2:
        raise ValueError("need at least 2 paired sessions")
    diff = ra - rb
    point = float(np.mean(diff) * 252.0)
    bs = max(1, min(int(block_size), n))
    if n <= bs:
        return {
            "annualized_diff": point,
            "ci90": [None, None],
            "ci95": [None, None],
            "prob_a_gt_b": None,
            "insufficient_data": True,
            "n_boot": 0,
            "block_size": int(bs),
        }
    rng = np.random.default_rng(seed)
    # O(n_boot * n_blocks) prefix-sum block bootstrap instead of O(n_boot * n) element gathering
    n_full, rem = divmod(n, bs)
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(diff, out=cs[1:])
    block_sums = cs[bs:] - cs[:-bs]
    starts_full = rng.integers(0, n - bs + 1, size=(n_boot, n_full))
    total_sums = block_sums[starts_full].sum(axis=1)
    if rem > 0:
        rem_sums = cs[rem:] - cs[:-rem]
        starts_rem = rng.integers(0, n - bs + 1, size=n_boot)
        total_sums = total_sums + rem_sums[starts_rem]
    boot_diffs = (total_sums / n) * 252.0
    q025, q05, q95, q975 = np.quantile(boot_diffs, [0.025, 0.05, 0.95, 0.975])
    return {
        "annualized_diff": point,
        "ci90": [float(q05), float(q95)],
        "ci95": [float(q025), float(q975)],
        "prob_a_gt_b": float(np.mean(boot_diffs > 0.0)),
        "n_boot": int(n_boot),
        "block_size": int(bs),
    }


def export_hud_reconciliation_packet(
    run_id: str,
    *,
    model_summary: Mapping[str, Any] | None = None,
    assumptions: Mapping[str, Any] | None = None,
    gate_result: Mapping[str, Any] | None = None,
    as_of: str = "2027-01-01",
) -> dict[str, Any]:
    """Create a read-only reconciliation packet for comparison with Decker HUD retirement projections."""
    payload = {
        "schema_version": "tsp-hud-reconcile-v1",
        "read_only": True,
        "run_id": str(run_id),
        "as_of": str(as_of),
        "disclaimer": "Educational model output only; does not modify Decker HUD or provide financial advice.",
        "model_summary": dict(model_summary or {}),
        "assumptions": {
            "ift_monthly_unrestricted_limit": 2,
            "noon_et_cutoff": True,
            "rebalancing": "drift_without_silent_rebalance",
            **dict(assumptions or {}),
        },
        "pretrain_gate": {
            "verdict": gate_result.get("verdict") if gate_result else "NOT_RUN",
            "backend": gate_result.get("backend") if gate_result else None,
            "quality_score": (gate_result.get("summary") or {}).get("quality_score") if gate_result else None,
        },
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    payload["packet_sha256_16"] = digest
    return payload


# =============================================================================
# 10 TSP IMPROVEMENTS
# =============================================================================


def drift_path_allocation_ribbon(
    prices: pd.DataFrame,
    targets: np.ndarray,
    *,
    lag: int = 1,
) -> dict[str, Any]:
    """Improvement #1: Visualize how portfolio weights drift after accepted IFTs (no silent rebalance)."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    sim = simulate_targets(pd.DatetimeIndex(px.index), targets, lag=lag, prices=px)
    w = pd.DataFrame(sim["weights"], index=px.index, columns=list(FUNDS))
    n_transfers = int(sim.get("n_transfers", 0))
    max_drift = float((w.max(axis=0) - w.min(axis=0)).max()) if not w.empty else 0.0
    rows_html = "".join(
        f"<tr><td>{html.escape(str(pd.Timestamp(dt).date()))}</td>"
        + "".join(f"<td>{w.loc[dt, f] * 100:.1f}%</td>" for f in FUNDS)
        + "</tr>"
        for dt in w.index[:: max(1, len(w) // 20)]
    )
    snippet = (
        "<section class='drift-ribbon'><h3>Drift Path Allocation Ribbon (No Silent Rebalance)</h3>"
        f"<p>Accepted transfers: {n_transfers} | Max single-fund weight drift: {max_drift * 100:.2f} pp</p>"
        f"<table><thead><tr><th>Date</th>{''.join(f'<th>{f}</th>' for f in FUNDS)}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table></section>"
    )
    return {
        "weights": w,
        "accepted_transfers": n_transfers,
        "max_weight_drift": max_drift,
        "rebalances_silently": False,
        "html": snippet,
    }


def embargo_boundary_explorer(
    dates: pd.DatetimeIndex,
    test_starts: Sequence[int],
    *,
    h: int = 21,
    lag: int = 1,
    calibration_sessions: int = 42,
    test_sessions: int = 63,
    fold_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Improvement #2: Draw train, purge, embargo, calibration, and test intervals + mlqual gate."""
    idx = pd.DatetimeIndex(dates)
    n = len(idx)
    folds: list[dict[str, Any]] = []
    for k, ts in enumerate(test_starts):
        ts_i = int(ts)
        tr_end = last_train_index(ts_i, h=h, lag=lag)
        purge_start = max(0, tr_end + 1)
        purge_end = min(n - 1, ts_i - (h + lag) - 1)
        embargo_start = max(purge_end + 1, 0)
        embargo_end = min(n - 1, ts_i - 1)
        cal_end = min(n - 1, ts_i + calibration_sessions - 1)
        test_end = min(n - 1, ts_i + test_sessions - 1)
        valid_fold = tr_end >= 0 and ts_i < n and label_price_end(tr_end, h=h, lag=lag) < ts_i
        gate = None
        if fold_frame is not None and valid_fold and ts_i < len(fold_frame):
            tr_df = fold_frame.iloc[: tr_end + 1]
            te_df = fold_frame.iloc[ts_i : min(len(fold_frame), test_end + 1)]
            if len(tr_df) >= 5 and len(te_df) >= 5:
                gate = run_tsp_pretrain_gate(
                    tr_df,
                    te_df,
                    model_name=f"tsp-fold-{k + 1}",
                )
        folds.append(
            {
                "fold": k + 1,
                "train_range": [0, tr_end],
                "purge_range": [purge_start, purge_end],
                "embargo_range": [embargo_start, embargo_end],
                "calibration_range": [ts_i, cal_end],
                "test_range": [ts_i, test_end],
                "train_end_date": str(idx[tr_end].date()) if 0 <= tr_end < n else None,
                "test_start_date": str(idx[ts_i].date()) if 0 <= ts_i < n else None,
                "zero_label_overlap": bool(valid_fold),
                "pretrain_gate": gate,
            }
        )
    html_rows = "".join(
        f"<tr><td>Fold {f['fold']}</td><td>0..{f['train_range'][1]}</td>"
        f"<td>{f['purge_range'][0]}..{f['purge_range'][1]}</td>"
        f"<td>{f['embargo_range'][0]}..{f['embargo_range'][1]}</td>"
        f"<td>{f['test_range'][0]}..{f['test_range'][1]}</td></tr>"
        for f in folds
    )
    timeline_html = (
        "<section class='embargo-explorer'><h3>Embargo Boundary Explorer</h3>"
        "<table><thead><tr><th>Fold</th><th>Train</th><th>Purge</th><th>Embargo</th><th>Test</th></tr></thead>"
        f"<tbody>{html_rows}</tbody></table></section>"
    )
    return {"folds": folds, "html": timeline_html}


@lru_cache(maxsize=4)
def _cached_snapshot_calendar(path: str, mtime_ns: int, size: int, project_years: int) -> TSPCalendar:
    dates = pd.read_csv(path, usecols=["Date"])["Date"]
    return TSPCalendar(pd.DatetimeIndex(pd.to_datetime(dates)), project_years=project_years)


def noon_cutoff_two_account_view(
    request_day: str,
    target: str | Mapping[str, float],
    *,
    civilian_prior_used: int = 0,
    uniformed_prior_used: int = 0,
    civilian_current: str | Mapping[str, float] = "C",
    uniformed_current: str | Mapping[str, float] = "C",
    calendar: TSPCalendar | None = None,
) -> dict[str, Any]:
    """Improvement #3: Separate civilian & uniformed posting outcomes before vs after noon ET."""
    day = pd.Timestamp(request_day).date()
    anchor = (pd.Timestamp(day) - pd.Timedelta(days=7)).date()
    if calendar is not None:
        cal = calendar
    else:
        from tsppredictor.paths import snapshot_dir

        try:
            path = snapshot_dir() / "tsp_daily_share_prices.csv"
            stat = path.stat()
        except FileNotFoundError:
            cal = TSPCalendar([anchor])
        else:
            cal = _cached_snapshot_calendar(str(path), stat.st_mtime_ns, stat.st_size, 2)
            if day < cal.first:
                # No observed calendar exists before the bundled snapshot begins.
                cal = TSPCalendar([anchor])
            elif day >= cal.last and day.year + 1 > cal.last.year + 2:
                cal = _cached_snapshot_calendar(
                    str(path), stat.st_mtime_ns, stat.st_size, max(2, day.year - cal.last.year + 1)
                )
    before_dt = datetime(day.year, day.month, day.day, 11, 30, tzinfo=ET)
    after_dt = datetime(day.year, day.month, day.day, 12, 5, tzinfo=ET)
    results: dict[str, dict[str, Any]] = {}
    for acct, cur, used in (
        ("civilian", civilian_current, civilian_prior_used),
        ("uniformed", uniformed_current, uniformed_prior_used),
    ):
        acct_out: dict[str, Any] = {}
        for label, dt in (("before_noon_et", before_dt), ("after_noon_et", after_dt)):
            book = TransferBook(calendar=cal)
            book.set_initial(acct, cur)
            request_month_key = f"{day.year:04d}-{day.month:02d}"
            book.unrestricted[acct][request_month_key] = int(used)
            res = book.request(acct, dt, target)
            acct_out[label] = {
                "request_et": dt.isoformat(),
                "posting_date": str(res.posting_date),
                "accepted": bool(res.accepted),
                "reason": res.reason,
                "unrestricted_used_after": int(res.unrestricted_used),
                "g_only_after_limit": bool(res.g_only_after_limit),
            }
        results[acct] = acct_out
    return {"request_day": str(day), "target": target, "accounts": results}


def inception_aware_fund_comparison(prices: pd.DataFrame) -> dict[str, Any]:
    """Improvement #4: Shade pre-inception periods and exclude them from fund comparisons."""
    df = prices.sort_index()
    if df.empty:
        return {"inceptions": {}, "shaded_pre_inception": [], "common_start": None, "metrics": {}}
    inceptions: dict[str, str] = {}
    shaded: list[dict[str, str]] = []
    earliest = pd.Timestamp(df.index[0])
    for col in df.columns:
        valid = df[col].dropna()
        if valid.empty:
            continue
        first_dt = pd.Timestamp(valid.index[0])
        inceptions[str(col)] = str(first_dt.date())
        if first_dt > earliest:
            shaded.append({"fund": str(col), "shade_from": str(earliest.date()), "shade_to": str(first_dt.date())})
    if not inceptions:
        return {"inceptions": {}, "shaded_pre_inception": [], "common_start": None, "metrics": {}}
    active_cols = list(inceptions.keys())
    excluded_unlaunched = [str(c) for c in df.columns if str(c) not in inceptions]
    common_start = max(pd.Timestamp(v) for v in inceptions.values())
    overlap = df.loc[df.index >= common_start, active_cols].dropna(how="any")
    metrics: dict[str, dict[str, float]] = {}
    if len(overlap) >= 2:
        dts = pd.DatetimeIndex(overlap.index)
        for col in overlap.columns:
            s = overlap[col].to_numpy(dtype=float)
            rets = np.diff(s) / s[:-1]
            metrics[str(col)] = {
                "cagr": float(cagr(s / s[0], dts)),
                "max_drawdown": float(max_drawdown(s / s[0])[0]),
                "sharpe": float(sharpe_vs(np.concatenate(([0.0], rets)), np.zeros(len(rets) + 1))),
            }
    return {
        "inceptions": inceptions,
        "shaded_pre_inception": shaded,
        "excluded_unlaunched": excluded_unlaunched,
        "common_start": str(common_start.date()),
        "overlap_sessions": int(len(overlap)),
        "metrics": metrics,
    }


def verdict_distance_indicators(
    excess_cagr: float,
    ci90: Sequence[float],
    dsr: float | None,
    *,
    dsr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Improvement #5: Quantify exact distance from an Inconclusive verdict to Beat.

    The DSR threshold is fixed at 0.95, the authoritative threshold used by
    honesty_verdict; any other dsr_threshold is rejected so the gaps,
    readiness score, and verdict cannot disagree.
    """
    if float(dsr_threshold) != 0.95:
        raise ValueError(f"dsr_threshold is fixed at 0.95 by the honesty verdict, got {dsr_threshold}")
    low, high = float(ci90[0]), float(ci90[1])
    v = honesty_verdict(float(excess_cagr), [low, high], dsr)
    cagr_gap = max(0.0, 1e-9 - float(excess_cagr)) if excess_cagr <= 0 else 0.0
    ci_low_gap = max(0.0, 1e-9 - low) if low <= 0 else 0.0
    dsr_val = 0.0 if dsr is None else float(dsr)
    dsr_gap = max(0.0, dsr_threshold - dsr_val)

    gaps = {"excess_cagr": cagr_gap, "ci90_low": ci_low_gap, "dsr": dsr_gap}
    limiting = None if v == "Beat" else max(gaps, key=lambda k: gaps[k])
    # Readiness 0..1 combining whether each of the 3 Beat criteria is met
    cagr_prog = 1.0 if excess_cagr > 0 else max(0.0, 1.0 + excess_cagr / 0.05)
    ci_prog = 1.0 if low > 0 else max(0.0, 1.0 + low / 0.05)
    dsr_prog = min(1.0, max(0.0, dsr_val / dsr_threshold))
    return {
        "verdict": v,
        "excess_cagr_gap": float(cagr_gap),
        "ci90_low_gap": float(ci_low_gap),
        "dsr_gap": float(dsr_gap),
        "limiting_factor": limiting,
        "readiness_score": round(float((cagr_prog + ci_prog + dsr_prog) / 3.0), 4),
    }


def license_aware_feature_picker(
    requested_features: Sequence[str],
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Improvement #6: Mark Tier B FRED series as non-trainable and screen Tier A via mlqual."""
    tier_b = {s.upper() for s in FRED_SERIES}
    known_tier_a = {spec.name: spec for spec in FEATURE_SPECS}
    allowed: list[str] = []
    blocked: list[dict[str, str]] = []
    for feat in requested_features:
        up = feat.upper()
        if up in tier_b or feat.lower().startswith("fred_"):
            blocked.append(
                {
                    "feature": feat,
                    "tier": "Tier B",
                    "training_allowed": "false",
                    "reason": "Restricted FRED exploration series; cannot be used for model training.",
                }
            )
        else:
            allowed.append(feat)

    gate = None
    if train_df is not None and test_df is not None and allowed:
        present = [c for c in allowed if c in train_df.columns and c in test_df.columns]
        if present:
            gate = run_tsp_pretrain_gate(
                train_df,
                test_df,
                model_name="tsp-tier-a-features",
                feature_cols=present,
            )
    return {
        "allowed_training_features": allowed,
        "blocked_tier_b": blocked,
        "known_spec_count": sum(1 for f in allowed if f in known_tier_a),
        "pretrain_gate": gate,
    }


def missing_vix_fallback_banner(
    prices: pd.DataFrame,
    vix: pd.Series | None = None,
) -> dict[str, Any]:
    """Improvement #7: Flag when vol_level falls back to 20-session realized C Fund volatility."""
    c_px = prices["C"].astype(float)
    # Decimal annualized units, matching features/pipeline.py::_realized_vol and its vol_level fallback.
    c_rv20 = c_px.pct_change().rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)
    vix_present = vix is not None and not vix.dropna().empty
    if not vix_present:
        vol_level = c_rv20
        fallback_sessions = int(c_rv20.notna().sum())
        active = True
        message = (
            "Cached Cboe VIX data is absent; vol_level is using 20-session realized C Fund "
            "volatility (annualized, decimal units) as an offline fallback."
        )
    else:
        # Backward as-of alignment, matching features/pipeline.py::_apply_vix (carry the latest VIX forward).
        vix_clean = vix.dropna().astype(float)
        aligned = asof_values(
            pd.DatetimeIndex(prices.index),
            pd.Series(pd.DatetimeIndex(vix_clean.index)),
            pd.Series(vix_clean.to_numpy()),
        )
        aligned.index = prices.index
        missing_mask = aligned.isna() & c_rv20.notna()
        vol_level = aligned.fillna(c_rv20)
        fallback_sessions = int(missing_mask.sum())
        active = fallback_sessions > 0
        message = (
            f"Cboe VIX missing for {fallback_sessions} session(s); filled with 20-session C Fund realized vol."
            if active
            else "Cached Cboe VIX covers all sessions; no realized-vol fallback needed."
        )
    banner_html = (
        f"<div class='vix-fallback-banner' role='status'>{html.escape(message)}</div>"
        if active
        else ""
    )
    return {
        "fallback_active": active,
        "fallback_series": "c_rv20" if active else "vix",
        "fallback_sessions": fallback_sessions,
        "message": message,
        "vol_level": vol_level,
        "banner_html": banner_html,
    }


def shutdown_delayed_macro_timeline(
    series: str = "bls_cpi",
    *,
    entries: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Improvement #8: Pair reference month with actual publication date for delayed CPI/unemployment."""
    rows: list[dict[str, Any]] = []
    if entries is not None:
        raw_items = [(m, pd.Timestamp(pub).date(), url) for m, (pub, url) in entries.items()]
    else:
        table = calendar_table().get(series, {})
        raw_items = [(m, dt, url) for m, (dt, url) in table.items()]
    for ref_month, pub_date, url in sorted(raw_items):
        ref_end = (pd.Period(ref_month, freq="M").end_time).date()
        delay_days = int((pub_date - ref_end).days)
        rows.append(
            {
                "series": series,
                "reference_month": ref_month,
                "actual_publication_date": str(pub_date),
                "delay_days": delay_days,
                "shutdown_affected": ref_month in SHUTDOWN_MONTHS or delay_days > 25,
                "source_url": url,
            }
        )
    delayed_count = sum(1 for r in rows if r["shutdown_affected"])
    return {"series": series, "total_releases": len(rows), "delayed_count": delayed_count, "timeline": rows}


def unified_research_lab_workspace(
    study_name: str,
    *,
    signals: Sequence[Mapping[str, Any]],
    studies: Sequence[Mapping[str, Any]],
    paper_trades: Sequence[Mapping[str, Any]],
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    as_of: str = "2027-01-01",
) -> dict[str, Any]:
    """Improvement #9: Merge signal explanations, study comparison, model cards, and paper trades."""
    data_digest = ""
    if train_df is not None or test_df is not None:
        parts = []
        if train_df is not None:
            parts.append(train_df.to_csv(index=False))
        if test_df is not None:
            parts.append(test_df.to_csv(index=False))
        data_digest = hashlib.sha256("\n--\n".join(parts).encode("utf-8")).hexdigest()[:16]
    fingerprint = json.dumps(
        {
            "study": study_name,
            "as_of": as_of,
            "signals": list(signals),
            "studies": list(studies),
            "paper_trades": list(paper_trades),
            "data_digest": data_digest,
        },
        sort_keys=True,
        default=str,
    )
    experiment_id = f"exp-{hashlib.sha256(fingerprint.encode('utf-8')).hexdigest()[:12]}"
    gate = None
    model_card_md = f"# Model Card: {study_name}\n\n- Experiment ID: {experiment_id}\n- As of: {as_of}\n"
    if train_df is not None and test_df is not None:
        gate = run_tsp_pretrain_gate(
            train_df,
            test_df,
            model_name=study_name,
            reference_date=as_of,
        )
        model_card_md = gate.get("model_card_md", model_card_md)

    workspace_html = (
        f"<main data-experiment-id='{html.escape(experiment_id)}'>"
        f"<h1>Unified Research Lab: {html.escape(study_name)}</h1>"
        f"<p>Experiment ID: <code>{html.escape(experiment_id)}</code> | "
        f"Signals: {len(signals)} | Studies: {len(studies)} | Paper trades: {len(paper_trades)}</p>"
        f"<pre>{html.escape(model_card_md)}</pre></main>"
    )
    return {
        "experiment_id": experiment_id,
        "study_name": study_name,
        "as_of": as_of,
        "signals": list(signals),
        "studies": list(studies),
        "paper_trades": list(paper_trades),
        "pretrain_gate": gate,
        "model_card_md": model_card_md,
        "html": workspace_html,
    }


def contribution_vs_transfer_layers(
    contribution_elections: Sequence[Mapping[str, Any]],
    transfer_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Improvement #10: Separate new-contribution elections from existing-balance IFTs."""
    contrib_layer = [
        {
            "date": str(ev["date"]),
            "layer": "new_contributions",
            "consumes_ift_quota": False,
            "weights": {f: round(float(w), 6) for f, w in zip(FUNDS, as_weights(ev["weights"]))},
        }
        for ev in contribution_elections
    ]
    transfer_layer = []
    for ev in transfer_events:
        # TransferBook.TransferResult exposes these flags. Its log stores the same
        # information through accepted/reason, posting_date, and target.
        consumes = True
        for key in ("counted_as_unrestricted", "consumes_ift_quota", "accepted"):
            if key in ev and not ev[key]:
                consumes = False
        if ev.get("g_only_after_limit", False):
            consumes = False
        if ev.get("reason") == "posted as a G-only transfer after the monthly limit":
            consumes = False
        date_value = ev["date"] if "date" in ev else ev["posting_date"]
        weights = ev["weights"] if "weights" in ev else ev["target"]
        transfer_layer.append(
            {
                "date": str(date_value),
                "layer": "existing_balance_ift",
                "consumes_ift_quota": consumes,
                "weights": {f: round(float(w), 6) for f, w in zip(FUNDS, as_weights(weights))},
            }
        )
    return {
        "layers": {"new_contributions": contrib_layer, "existing_balance_ift": transfer_layer},
        "contribution_changes": len(contrib_layer),
        "transfer_events": len(transfer_layer),
        "visual_separation": True,
    }


# =============================================================================
# 10 TSP ADD-ONS
# =============================================================================


def fund_correlation_weather_map(
    prices: pd.DataFrame,
    *,
    window: int = 63,
    convergence_threshold: float = 0.50,
) -> dict[str, Any]:
    """Add-on #1: Rolling G/F/C/S/I correlation weather map with convergence markers."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    rets = px.pct_change().dropna()
    if len(rets) < window:
        raise ValueError(f"need at least {window} return sessions for rolling correlation")
    cf_corr = rets["C"].rolling(window).corr(rets["F"])
    ci_corr = rets["C"].rolling(window).corr(rets["I"])
    markers = [
        {"date": str(pd.Timestamp(dt).date()), "pair": "C-F", "corr": round(float(val), 4)}
        for dt, val in cf_corr.dropna().items()
        if float(val) >= convergence_threshold
    ]
    latest_matrix = rets.iloc[-window:].corr().fillna(0.0)
    matrix_dict = {r: {c: round(float(latest_matrix.loc[r, c]), 4) for c in FUNDS} for r in FUNDS}
    rows_html = "".join(
        f"<tr><th>{r}</th>" + "".join(f"<td>{matrix_dict[r][c]:.2f}</td>" for c in FUNDS) + "</tr>"
        for r in FUNDS
    )
    map_html = (
        f"<section class='corr-weather'><h3>Fund Correlation Weather Map ({window}d)</h3>"
        f"<table><thead><tr><th></th>{''.join(f'<th>{f}</th>' for f in FUNDS)}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        f"<p>C-F convergence markers (&ge; {convergence_threshold:.2f}): {len(markers)}</p></section>"
    )
    return {
        "window": int(window),
        "latest_matrix": matrix_dict,
        "convergence_markers": markers,
        "latest_ci_corr": float(ci_corr.dropna().iloc[-1]) if not ci_corr.dropna().empty else 0.0,
        "html": map_html,
    }


def strategy_disagreement_atlas(
    dates: pd.DatetimeIndex,
    probabilities: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Add-on #2: Map historical periods by which fund each model preferred."""
    idx = pd.DatetimeIndex(dates)
    aligned = _align_probability_inputs(probabilities, dates=idx)
    stats = measure_model_disagreement(aligned)
    if len(idx) != stats["sessions"]:
        raise ValueError("atlas dates must have one entry per probability session")
    names = stats["models"]
    fund_columns = tuple(FUNDS)
    frames = [probabilities[n] for n in names if isinstance(probabilities[n], pd.DataFrame)]
    if frames:
        columns = tuple(frames[0].columns)
        if any(c not in FUNDS for c in columns):
            raise ValueError("atlas probability columns must name TSP funds: G, F, C, S, I")
        fund_columns = tuple(FUNDS) if len(columns) == len(FUNDS) else columns
        if len(frames) != len(probabilities):
            # Unlabeled arrays are positional in canonical G/F/C/S/I order.
            positional = tuple(FUNDS[: len(columns)])
            if set(fund_columns) != set(positional):
                raise ValueError("unlabeled atlas probabilities must use the same funds as labeled frames")
            if fund_columns != positional:
                order = [positional.index(c) for c in fund_columns]
                for name in names:
                    if not isinstance(probabilities[name], pd.DataFrame):
                        aligned[name] = aligned[name][:, order]
                stats = measure_model_disagreement(aligned)

    entries: list[dict[str, Any]] = []
    unavailable = set(stats["unavailable_indices"])
    for i in range(stats["sessions"]):
        picks: dict[str, str | None] = {}
        for name in names:
            row = aligned[name][i]
            if np.all(np.isfinite(row) & (row >= 0)) and np.sum(row) > 0:
                picks[name] = fund_columns[int(np.argmax(row))]
            else:
                picks[name] = None
        available = i not in unavailable
        entries.append(
            {
                "date": str(idx[i].date()) if i < len(idx) else str(i),
                "picks": picks,
                "jsd": stats["jsd_per_session"][i],
                "split": (len(set(picks.values())) > 1) if available else None,
                "available": available,
            }
        )
    return {
        "models": names,
        "unanimous_rate": stats["unanimous_rate"],
        "evaluated_sessions": stats["evaluated_sessions"],
        "unavailable_sessions": len(unavailable),
        "split_sessions": sum(1 for e in entries if e["split"]),
        "atlas": entries,
    }


def retired_lifecycle_fund_museum() -> dict[str, Any]:
    """Add-on #3: Interactive lesson on retired TSP Lifecycle (L) funds and glidepath evolution."""
    exhibits = [
        {
            "fund": "L 2010",
            "launched": "2005-08-01",
            "retired": "2010-12-31",
            "rolled_into": "L Income",
            "launch_mix": {"G": 0.42, "F": 0.08, "C": 0.27, "S": 0.08, "I": 0.15},
            "final_mix": {"G": 0.74, "F": 0.06, "C": 0.12, "S": 0.03, "I": 0.05},
            "lesson": "First TSP L fund to complete its glidepath and merge seamlessly into L Income.",
        },
        {
            "fund": "L 2020",
            "launched": "2005-08-01",
            "retired": "2020-07-01",
            "rolled_into": "L Income",
            "launch_mix": {"G": 0.20, "F": 0.07, "C": 0.39, "S": 0.12, "I": 0.22},
            "final_mix": {"G": 0.74, "F": 0.06, "C": 0.12, "S": 0.03, "I": 0.05},
            "lesson": "Retired right as TSP expanded from 10-year to 5-year L fund increments in July 2020.",
        },
        {
            "fund": "L 2025",
            "launched": "2020-07-01",
            "retired": "2025-07-01",
            "rolled_into": "L Income",
            "launch_mix": {"G": 0.41, "F": 0.07, "C": 0.27, "S": 0.07, "I": 0.18},
            "final_mix": {"G": 0.70, "F": 0.06, "C": 0.12, "S": 0.03, "I": 0.09},
            "lesson": "Reflected TSP's higher post-2019 equity floor (30% equities at retirement vs 20% previously).",
        },
    ]
    cards = "".join(
        f"<article><h4>{html.escape(ex['fund'])} ({ex['launched']} &rarr; {ex['retired']})</h4>"
        f"<p>Rolled into {html.escape(ex['rolled_into'])}. {html.escape(ex['lesson'])}</p></article>"
        for ex in exhibits
    )
    return {
        "exhibits": exhibits,
        "count": len(exhibits),
        "html": f"<section class='l-fund-museum'><h3>Retired Lifecycle Fund Museum</h3>{cards}</section>",
    }


def transfer_timing_laboratory(
    prices: pd.DataFrame,
    targets: np.ndarray,
) -> dict[str, Any]:
    """Add-on #4: Replay historical decisions under before-noon (lag=0) vs after-noon (lag=1)."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    dates = pd.DatetimeIndex(px.index)
    rets = px.pct_change().fillna(0.0).to_numpy(dtype=float)
    out: dict[str, dict[str, float]] = {}
    for label, lag in (("before_noon_lag0", 0), ("after_noon_lag1", 1)):
        sim = simulate_targets(dates, targets, lag=lag, prices=px)
        w = np.asarray(sim["weights"], dtype=float)
        port_r = np.sum(w * rets, axis=1)
        port_r[0] = 0.0
        eq = np.cumprod(1.0 + port_r)
        out[label] = {
            "cagr": float(cagr(eq, dates)),
            "total_return": float(eq[-1] - 1.0),
            "max_drawdown": float(max_drawdown(eq)[0]),
            "sharpe": float(sharpe_vs(port_r, np.zeros_like(port_r))),
        }
    return {
        **out,
        "cagr_delta_before_minus_after": float(out["before_noon_lag0"]["cagr"] - out["after_noon_lag1"]["cagr"]),
        "total_return_delta": float(
            out["before_noon_lag0"]["total_return"] - out["after_noon_lag1"]["total_return"]
        ),
    }


def inflation_decade_explorer(
    prices: pd.DataFrame,
    cpi: pd.DataFrame | pd.Series,
) -> dict[str, Any]:
    """Add-on #5: Compare nominal vs inflation-adjusted fund growth by decade."""
    px = prices.loc[:, list(FUNDS)].astype(float).sort_index()
    decades = sorted({(pd.Timestamp(dt).year // 10) * 10 for dt in px.index})
    by_decade: dict[str, dict[str, dict[str, float]]] = {}
    for dec in decades:
        sub = px.loc[(px.index.year >= dec) & (px.index.year < dec + 10)]
        if len(sub) < 2:
            continue
        dec_out: dict[str, dict[str, float]] = {}
        for fund in FUNDS:
            adj = estimate_inflation_adjusted_balance(sub[fund], cpi).dropna(subset=["real_balance"])
            if len(adj) < 2:
                continue
            nom_ret = float(adj["nominal"].iloc[-1] / adj["nominal"].iloc[0] - 1.0)
            real_ret = float(adj["real_balance"].iloc[-1] / adj["real_balance"].iloc[0] - 1.0)
            dec_out[fund] = {
                "nominal_return": nom_ret,
                "real_return": real_ret,
                "inflation_drag": float(nom_ret - real_ret),
            }
        by_decade[f"{dec}s"] = dec_out
    return {"decades": by_decade}


def macro_release_classroom(
    release_events: Sequence[Mapping[str, Any]],
    *,
    pause_date: str,
) -> dict[str, Any]:
    """Add-on #6: Pause a historical backtest on a release day and show what was actually public."""
    cutoff = pd.Timestamp(pause_date).date()
    known: list[dict[str, Any]] = []
    unreleased: list[dict[str, Any]] = []
    for ev in release_events:
        pub = pd.Timestamp(ev["publication_date"]).date()
        item = {
            "series": str(ev["series"]),
            "reference_month": str(ev["reference_month"]),
            "publication_date": str(pub),
        }
        if pub <= cutoff:
            known.append(item)
        else:
            unreleased.append(item)
    return {
        "pause_date": str(cutoff),
        "known_at_pause": known,
        "unreleased_at_pause": unreleased,
        "prompt": (
            f"On {cutoff}, {len(known)} release(s) were public and {len(unreleased)} had not yet been "
            "published. Using any unreleased observation would introduce lookahead bias."
        ),
    }


def backtest_reproducibility_capsule(
    *,
    study_name: str,
    snapshot_bytes: bytes,
    config: Mapping[str, Any],
    seeds: Mapping[str, int],
    dependencies: Mapping[str, str],
    gate_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Add-on #7: Package hashes, dependency lock, seeds, config, and mlqual verdict into a bundle."""
    snapshot_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()
    body = {
        "schema_version": "tsp-repro-capsule-v1",
        "study_name": study_name,
        "snapshot_sha256": snapshot_sha256,
        "config": dict(config),
        "seeds": {str(k): int(v) for k, v in seeds.items()},
        "dependencies": {str(k): str(v) for k, v in dependencies.items()},
        "pretrain_gate_verdict": gate_result.get("verdict") if gate_result else None,
        "pretrain_gate_backend": gate_result.get("backend") if gate_result else None,
    }
    capsule_sha256 = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return {**body, "capsule_sha256": capsule_sha256}


def verify_reproducibility_capsule(capsule: Mapping[str, Any], snapshot_bytes: bytes) -> dict[str, Any]:
    """Verify snapshot hash and capsule integrity hash offline."""
    actual_snap = hashlib.sha256(snapshot_bytes).hexdigest()
    body = {k: v for k, v in capsule.items() if k != "capsule_sha256"}
    expected_capsule = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    snap_ok = actual_snap == capsule.get("snapshot_sha256")
    cap_ok = expected_capsule == capsule.get("capsule_sha256")
    return {"valid": bool(snap_ok and cap_ok), "snapshot_match": snap_ok, "capsule_match": cap_ok}


def portfolio_stress_storyboard(
    allocation: Mapping[str, float] | np.ndarray,
    scenarios: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Add-on #8: Apply equity, bond, and inflation shocks to a chosen TSP allocation."""
    w = as_weights(dict(allocation) if isinstance(allocation, Mapping) else allocation)
    rows: list[dict[str, Any]] = []
    for sc in scenarios:
        eq_shock = float(sc.get("equity_shock", 0.0))
        bond_shock = float(sc.get("bond_shock", 0.0))
        g_shock = float(sc.get("g_shock", 0.02))
        inflation = float(sc.get("inflation_shock", 0.0))
        fund_shocks = np.array([g_shock, bond_shock, eq_shock, eq_shock, eq_shock], dtype=float)
        nom_ret = float(w @ fund_shocks)
        real_ret = float((1.0 + nom_ret) / max(1.0 + inflation, 1e-6) - 1.0)
        rows.append(
            {
                "name": str(sc.get("name", "Scenario")),
                "nominal_return": round(nom_ret, 6),
                "real_return": round(real_ret, 6),
                "inflation_shock": inflation,
            }
        )
    worst_real = min((r["real_return"] for r in rows), default=0.0)
    best_real = max((r["real_return"] for r in rows), default=0.0)
    return {
        "weights": {f: round(float(val), 6) for f, val in zip(FUNDS, w)},
        "scenarios": rows,
        "real_return_range": [worst_real, best_real],
    }


def behavioral_coin_flip_arcade(
    prices: pd.DataFrame,
    *,
    window: int = 63,
    seed: int = 0,
) -> dict[str, Any]:
    """Add-on #9: Anonymized forward vs reversed chart challenge for behavioral bias education."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    if len(px) < window + 10:
        raise ValueError("prices too short for behavioral coin-flip arcade window")
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, len(px) - window))
    seg = px.iloc[start : start + window]
    perm = list(rng.permutation(list(FUNDS)))
    aliases = {f"Fund {chr(65 + i)}": fund for i, fund in enumerate(perm)}
    forward_norm = {
        alias: [round(float(v / seg[fund].iloc[0]), 4) for v in seg[fund].to_numpy()]
        for alias, fund in aliases.items()
    }
    reversed_norm = {
        alias: [round(float(v / seg[fund].iloc[-1]), 4) for v in seg[fund].to_numpy()[::-1]]
        for alias, fund in aliases.items()
    }
    return {
        "window_sessions": int(window),
        "aliases_hidden": list(aliases.keys()),
        "reveal_map": aliases,
        "forward_series": forward_norm,
        "reversed_series": reversed_norm,
    }


def household_tsp_comparison_panel(
    *,
    request_day: str,
    target: str | Mapping[str, float],
    hud_account_snapshot: Mapping[str, Any],
    run_id: str = "jan01-household-panel",
) -> dict[str, Any]:
    """Add-on #10: Side-by-side civilian & uniformed TSP scenarios beside read-only Decker HUD records."""
    two_acct = noon_cutoff_two_account_view(request_day, target)
    hud_copy = json.loads(json.dumps(hud_account_snapshot, default=str))
    packet = export_hud_reconciliation_packet(
        run_id,
        model_summary={"accounts_compared": ["civilian", "uniformed"]},
        as_of=request_day,
    )
    return {
        "read_only": True,
        "mutated_sources": False,
        "tsp_scenarios": two_acct,
        "hud_record_readonly": hud_copy,
        "reconciliation_packet": packet,
    }
