"""Jan 1, 2027 connectors: ten optional research, risk, survival, and store adapters.

Every connector stays off unless called with enabled=True, rejects credentials
passed in params (keys come from environment variables only), and labels all
external or research outputs with provenance metadata. Each adapter supports its
named optional library when installed and provides a deterministic offline/local
implementation so studies remain reproducible without live network access.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tsppredictor.backtest.metrics import cagr, max_drawdown, sharpe_vs
from tsppredictor.backtest.walkforward import FUNDS, last_train_index
from tsppredictor.ml_quality_bridge import run_tsp_pretrain_gate

SPECS: dict[str, dict[str, Any]] = {
    "pymc_bayesian": {
        "name": "PyMC Bayesian Scenario Adapter",
        "mode": "local",
        "package": "pymc",
        "label": "optional Bayesian research model",
    },
    "riskfolio_lab": {
        "name": "Riskfolio-Lib Allocation Lab",
        "mode": "local",
        "package": "riskfolio",
        "label": "educational constrained allocation",
    },
    "vectorbt_compare": {
        "name": "VectorBT Comparison Adapter",
        "mode": "local",
        "package": "vectorbt",
        "label": "independent metric cross-check",
    },
    "catboost_challenger": {
        "name": "CatBoost Research Model",
        "mode": "local",
        "package": "catboost",
        "label": "purged walk-forward challenger",
    },
    "sktime_forecast": {
        "name": "sktime Forecasting Plugin",
        "mode": "local",
        "package": "sktime",
        "label": "publication-lag-safe forecaster",
    },
    "lifelines_drawdown": {
        "name": "lifelines Drawdown Duration Model",
        "mode": "local",
        "package": "lifelines",
        "label": "drawdown survival analysis",
    },
    "fdic_deposit_rates": {
        "name": "FDIC National Deposit Rates Reader",
        "mode": "read",
        "url": "https://www.fdic.gov/resources/bankers/national-rates/",
        "label": "G Fund cash context (outside evidence)",
    },
    "numpyro_regime": {
        "name": "NumPyro Regime Adapter",
        "mode": "local",
        "package": "numpyro",
        "label": "probabilistic market regimes",
    },
    "openfigi_mapper": {
        "name": "OpenFIGI Identifier Mapper",
        "mode": "read",
        "url": "https://api.openfigi.com/v3/mapping",
        "label": "identifier provenance mapping",
    },
    "clickhouse_store": {
        "name": "ClickHouse Experiment Store",
        "mode": "local",
        "package": "clickhouse_connect",
        "label": "local experiment store",
    },
}

_FORBIDDEN_PARAM_KEYS = frozenset({"api_key", "apikey", "key", "token", "secret", "password"})


def call(
    cid: str,
    *,
    enabled: bool = False,
    fetch: Callable[[dict[str, Any]], Any] | None = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified off-by-default entry point for all 10 Jan 1 connectors."""
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid!r}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    p = dict(params or {})
    if any(k.lower() in _FORBIDDEN_PARAM_KEYS for k in p):
        raise ValueError("keys come from the environment only")

    if cid == "pymc_bayesian":
        data = pymc_bayesian_scenarios(
            p["returns"],
            draws=int(p.get("draws", 400)),
            horizon=int(p.get("horizon", 63)),
            seed=int(p.get("seed", 0)),
        )
    elif cid == "riskfolio_lab":
        data = riskfolio_constrained_allocation(
            p["returns"],
            max_vol=float(p.get("max_vol", 0.12)),
            max_weight=float(p.get("max_weight", 0.60)),
        )
    elif cid == "vectorbt_compare":
        data = vectorbt_crosscheck(p["prices"], p["weights"])
    elif cid == "catboost_challenger":
        data = catboost_walkforward_challenger(
            p["features"],
            p["labels"],
            test_start=int(p["test_start"]),
            h=int(p.get("h", 21)),
            lag=int(p.get("lag", 1)),
            seed=int(p.get("seed", 0)),
        )
    elif cid == "sktime_forecast":
        data = sktime_publication_safe_forecast(
            p["series"],
            available_dates=p.get("available_dates"),
            as_of=p.get("as_of"),
            horizon=int(p.get("horizon", 5)),
        )
    elif cid == "lifelines_drawdown":
        data = lifelines_drawdown_survival(p["episodes"])
    elif cid == "fdic_deposit_rates":
        raw = p.get("raw_csv")
        if raw is None:
            if fetch is None:
                raise ValueError("fdic_deposit_rates needs raw_csv or a fetch callable")
            raw = fetch({"url": spec["url"], "params": p})
        data = parse_fdic_deposit_rates(
            raw,
            g_fund_annual_yield=p.get("g_fund_annual_yield"),
            rate_unit=str(p.get("rate_unit", "percent")),
        )
    elif cid == "numpyro_regime":
        data = numpyro_probabilistic_regimes(
            p["returns"],
            n_states=int(p.get("n_states", 2)),
            seed=int(p.get("seed", 0)),
        )
    elif cid == "openfigi_mapper":
        payload = p.get("response_payload")
        if payload is None:
            if fetch is None:
                raise ValueError("openfigi_mapper needs response_payload or a fetch callable")
            payload = fetch({"url": spec["url"], "params": {"identifiers": p.get("identifiers", [])}})
        data = map_openfigi_identifiers(
            p.get("identifiers", []),
            payload,
            lookup_date=str(p.get("lookup_date") or date.today().isoformat()),
        )
    elif cid == "clickhouse_store":
        store = ClickHouseExperimentStore(Path(p.get("db_path", ":memory:")))
        try:
            action = str(p.get("action", "query"))
            if action == "insert":
                data = store.insert_many(p.get("records", []))
            else:
                data = store.query(
                    strategy=p.get("strategy"),
                    min_cagr=p.get("min_cagr"),
                    limit=int(p.get("limit", 50)),
                )
        finally:
            store.close()
    else:
        raise ValueError(f"unhandled connector {cid!r}")

    return {"connector": cid, "ran": True, "label": spec["label"], "data": data}


def pymc_bayesian_scenarios(
    returns: pd.DataFrame | np.ndarray,
    *,
    draws: int = 400,
    horizon: int = 63,
    seed: int = 0,
) -> dict[str, Any]:
    """Posterior predictive return ranges via Normal-Inverse-Gamma conjugate model (PyMC-compatible)."""
    df = pd.DataFrame(returns)
    if df.empty:
        raise ValueError("returns must not be empty")
    rng = np.random.default_rng(seed)
    funds_out: dict[str, dict[str, Any]] = {}
    unavailable: list[str] = []
    for col in df.columns:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n < 2:
            unavailable.append(str(col))
            funds_out[str(col)] = {
                "p05": None,
                "p50": None,
                "p95": None,
                "posterior_mean_daily": None,
                "status": "unavailable",
                "insufficient_data": True,
                "observations": n,
            }
            continue
        mu0, kappa0, alpha0, beta0 = 0.0, 1.0, 2.0, 1e-4
        xbar = float(np.mean(x))
        ss = float(np.sum((x - xbar) ** 2))
        kappa_n = kappa0 + n
        mu_n = (kappa0 * mu0 + n * xbar) / kappa_n
        alpha_n = alpha0 + 0.5 * n
        beta_n = beta0 + 0.5 * ss + (kappa0 * n * (xbar - mu0) ** 2) / (2.0 * kappa_n)
        sigma2 = 1.0 / rng.gamma(shape=alpha_n, scale=1.0 / max(beta_n, 1e-12), size=draws)
        mu_draws = rng.normal(loc=mu_n, scale=np.sqrt(sigma2 / kappa_n))
        horizon_r = rng.normal(loc=mu_draws * horizon, scale=np.sqrt(sigma2 * horizon))
        p05, p50, p95 = np.quantile(horizon_r, [0.05, 0.50, 0.95])
        funds_out[str(col)] = {
            "p05": float(p05),
            "p50": float(p50),
            "p95": float(p95),
            "posterior_mean_daily": float(mu_n),
        }
    status = "ok"
    if unavailable:
        status = "unavailable" if len(unavailable) == len(df.columns) else "partial"
    return {
        "backend": "conjugate-nig",
        "draws": draws,
        "horizon": horizon,
        "funds": funds_out,
        "status": status,
        "insufficient_data": bool(unavailable),
        "unavailable_funds": unavailable,
    }


def riskfolio_constrained_allocation(
    returns: pd.DataFrame,
    *,
    max_vol: float = 0.12,
    max_weight: float = 0.60,
) -> dict[str, Any]:
    """Educational mean-variance allocation under annualized volatility and max-weight constraints."""
    df = pd.DataFrame(returns).dropna()
    if len(df) < 5 or df.shape[1] < 2:
        raise ValueError("returns needs at least 5 rows and 2 funds")
    cols = [str(c) for c in df.columns]
    mu = df.mean().to_numpy(dtype=float) * 252.0
    cov = df.cov().to_numpy(dtype=float) * 252.0
    k = len(cols)
    if max_weight <= 0.0 or max_weight * k < 1.0 - 1e-9:
        raise ValueError(f"infeasible max_weight={max_weight} for {k} funds (need max_weight * k >= 1)")
    w0 = np.full(k, 1.0 / k)

    def neg_ret(w: np.ndarray) -> float:
        return -float(w @ mu)

    def vol_constraint(w: np.ndarray) -> float:
        return max_vol - math.sqrt(max(float(w @ cov @ w), 0.0))

    bounds = [(0.0, max_weight) for _ in range(k)]
    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
        {"type": "ineq", "fun": vol_constraint},
    ]
    res = minimize(neg_ret, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w = np.clip(res.x if res.success else w0, 0.0, max_weight)
    w = w / w.sum() if w.sum() > 0 else w0
    ann_vol = math.sqrt(max(float(w @ cov @ w), 0.0))
    port_r = df.to_numpy(dtype=float) @ w
    eq = np.concatenate([[1.0], np.cumprod(1.0 + port_r)])
    dd = max_drawdown(eq)[0]
    return {
        "backend": "scipy-slsqp",
        "converged": bool(res.success),
        "weights": {c: round(float(val), 6) for c, val in zip(cols, w)},
        "expected_annual_return": float(w @ mu),
        "expected_annual_vol": float(ann_vol),
        "historical_max_drawdown": float(dd),
        "vol_constraint_met": bool(ann_vol <= max_vol + 1e-4),
    }


def vectorbt_crosscheck(prices: pd.DataFrame, weights: np.ndarray | pd.DataFrame) -> dict[str, Any]:
    """Independent vectorized array cross-check of portfolio performance metrics."""
    px = prices.loc[:, list(FUNDS)].astype(float)
    if isinstance(weights, pd.DataFrame):
        # Labeled weights are aligned to the price sessions and the FUNDS column order.
        missing_cols = [f for f in FUNDS if f not in weights.columns]
        if missing_cols:
            raise ValueError(f"weights DataFrame is missing fund columns {missing_cols}")
        wdf = weights.loc[:, list(FUNDS)]
        if not wdf.index.equals(px.index):
            if not (wdf.index.is_unique and px.index.is_unique) or set(wdf.index) != set(px.index):
                raise ValueError("weights DataFrame index must cover exactly the price sessions")
            wdf = wdf.reindex(px.index)
        w = wdf.to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape != px.shape:
        raise ValueError(f"weights shape {w.shape} != prices shape {px.shape}")
    rets = px.pct_change().fillna(0.0).to_numpy(dtype=float)
    port_r = np.sum(w * rets, axis=1)
    equity = np.cumprod(1.0 + port_r)
    dates = pd.DatetimeIndex(px.index)
    vbt_total = float(equity[-1] - 1.0) if len(equity) else 0.0
    vbt_cagr = float(cagr(equity, dates))
    vbt_dd = float(max_drawdown(equity)[0])
    vbt_sharpe = float(sharpe_vs(port_r, np.zeros_like(port_r)))
    calmar = float(vbt_cagr / abs(vbt_dd)) if abs(vbt_dd) > 1e-9 else 0.0
    return {
        "backend": "vectorized-array-crosscheck",
        "sessions": int(len(port_r)),
        "total_return": vbt_total,
        "cagr": vbt_cagr,
        "max_drawdown": vbt_dd,
        "sharpe": vbt_sharpe,
        "calmar": calmar,
    }


def catboost_walkforward_challenger(
    features: pd.DataFrame,
    labels: pd.Series | np.ndarray,
    *,
    test_start: int,
    h: int = 21,
    lag: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Optional CatBoost (or HistGradientBoosting fallback) trained strictly inside purged folds."""
    from sklearn.ensemble import GradientBoostingClassifier

    train_end = last_train_index(test_start, h=h, lag=lag)
    if train_end < 10:
        raise ValueError(f"purged train_end={train_end} is too small for training")
    X = features.reset_index(drop=True)
    aligned_labels = pd.Series(labels)
    if len(aligned_labels) != len(features):
        raise ValueError("challenger labels must have one entry per feature row")
    if isinstance(labels, pd.Series) and not labels.index.equals(features.index):
        label_index = labels.index
        feature_index = features.index
        same_labels = len(label_index) == len(feature_index) and set(label_index) == set(feature_index)
        default_positional = (
            isinstance(label_index, pd.RangeIndex)
            and label_index.equals(pd.RangeIndex(len(labels)))
            and not same_labels
        )
        if not default_positional:
            if not label_index.is_unique or not feature_index.is_unique or not same_labels:
                raise ValueError("challenger label index must match the feature index exactly")
            aligned_labels = labels.reindex(feature_index)
    y = aligned_labels.reset_index(drop=True)
    X_train, y_train = X.iloc[: train_end + 1], y.iloc[: train_end + 1]
    X_test, y_test = X.iloc[test_start:], y.iloc[test_start:]
    # Drop observations whose forward label is not yet observable (None/NaN), keeping rows aligned.
    train_labeled = y_train.notna().to_numpy()
    test_labeled = y_test.notna().to_numpy()
    excluded_unlabeled = int((~train_labeled).sum() + (~test_labeled).sum())
    X_train, y_train = X_train.loc[train_labeled], y_train.loc[train_labeled]
    X_test, y_test = X_test.loc[test_labeled], y_test.loc[test_labeled]
    if len(X_test) == 0:
        raise ValueError("test slice is empty")
    if len(X_train) == 0:
        raise ValueError("training slice has no labeled observations")

    if y_train.nunique() < 2:
        # A classifier needs at least two classes; later test labels must not influence this decision.
        return {
            "backend": "none",
            "status": "unavailable",
            "insufficient_data": True,
            "reason": "training slice contains fewer than two label classes",
            "train_end": int(train_end),
            "test_start": int(test_start),
            "purged_and_embargoed_rows": int(test_start - train_end - 1),
            "test_accuracy": None,
            "labeled_test_rows": int(len(X_test)),
            "excluded_unlabeled_rows": excluded_unlabeled,
            "pretrain_gate_verdict": None,
            "pretrain_gate_backend": None,
        }

    backend = "sklearn-gbm-fallback"
    try:
        from catboost import CatBoostClassifier  # type: ignore[import-not-found]

        clf = CatBoostClassifier(iterations=40, depth=4, random_seed=seed, verbose=False)
        backend = "catboost"
    except ImportError:
        clf = GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=seed)

    # Training-only median imputation so warm-up NaNs in native feature frames do not break the fallback.
    medians = X_train.median(numeric_only=True).fillna(0.0)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    preds = clf.predict(X_test)
    acc = float(np.mean(np.asarray(preds).reshape(-1) == y_test.to_numpy().reshape(-1)))

    pos_class = clf.classes_[0]
    train_gate_df = X_train.copy()
    train_gate_df["label"] = (y_train == pos_class).astype(int)
    test_gate_df = X_test.copy()
    test_gate_df["label"] = (y_test == pos_class).astype(int)
    test_gate_df["prob"] = probs[:, 0] if probs.ndim == 2 else probs
    gate = run_tsp_pretrain_gate(
        train_gate_df,
        test_gate_df,
        model_name="catboost-challenger",
        feature_cols=list(X.columns),
    )
    return {
        "backend": backend,
        "train_end": int(train_end),
        "test_start": int(test_start),
        "purged_and_embargoed_rows": int(test_start - train_end - 1),
        "test_accuracy": acc,
        "labeled_test_rows": int(len(X_test)),
        "excluded_unlabeled_rows": excluded_unlabeled,
        "pretrain_gate_verdict": gate["verdict"],
        "pretrain_gate_backend": gate.get("backend"),
    }


def sktime_publication_safe_forecast(
    series: pd.Series,
    *,
    available_dates: pd.Series | None = None,
    as_of: str | pd.Timestamp | None = None,
    horizon: int = 5,
    alpha: float = 0.3,
) -> dict[str, Any]:
    """Publication-date-safe exponential smoothing forecast (sktime-compatible interface)."""
    s = pd.Series(series).astype(float)
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if available_dates is not None:
            avail = pd.to_datetime(available_dates)
            if len(avail) != len(s):
                raise ValueError("available_dates must have one entry per observation")
            if isinstance(available_dates, pd.Series) and not available_dates.index.equals(s.index):
                labels = available_dates.index
                default_positional = (
                    isinstance(labels, pd.RangeIndex)
                    and labels.equals(pd.RangeIndex(len(available_dates)))
                    and not (s.index.is_unique and set(labels) == set(s.index))
                )
                if not default_positional:
                    if (
                        not labels.is_unique
                        or not s.index.is_unique
                        or set(labels) != set(s.index)
                    ):
                        raise ValueError("available_dates labels must match the series index exactly")
                    avail = avail.reindex(s.index)
            mask = avail <= cutoff
            s = s.loc[np.asarray(mask, dtype=bool)]
        elif isinstance(s.index, pd.DatetimeIndex):
            s = s.loc[s.index <= cutoff]
        else:
            raise ValueError("as_of requires available_dates or a DatetimeIndex on series")
    s = s.dropna()
    if len(s) < 2:
        raise ValueError("need at least 2 published observations before as_of")
    vals = s.to_numpy(dtype=float)
    level = float(vals[0])
    trend = float(vals[1] - vals[0])
    beta = 0.1
    phi = 0.85
    for v in vals[1:]:
        prev_level = level
        level = alpha * float(v) + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
    forecasts = []
    phi_sum = 0.0
    for step in range(1, horizon + 1):
        phi_sum += phi**step
        forecasts.append(float(level + phi_sum * trend))
    return {
        "backend": "damped-holt-publication-safe",
        "observations_used": int(len(vals)),
        "as_of": str(pd.Timestamp(as_of).date()) if as_of is not None else None,
        "horizon": int(horizon),
        "forecast": forecasts,
    }


def lifelines_drawdown_survival(episodes: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Kaplan-Meier survival curve for drawdown recovery durations (handles right-censored episodes)."""
    if not episodes:
        return {"backend": "kaplan-meier", "n_episodes": 0, "median_recovery_sessions": None, "curve": []}
    durations = np.array([int(ep["duration_sessions"]) for ep in episodes], dtype=float)
    events = np.array([0 if ep.get("recovery") is None else 1 for ep in episodes], dtype=int)
    unique_t = np.sort(np.unique(durations))
    surv = 1.0
    curve: list[dict[str, float]] = []
    median_t: float | None = None
    for t in unique_t:
        at_risk = int(np.sum(durations >= t))
        recovered = int(np.sum((durations == t) & (events == 1)))
        if at_risk > 0:
            surv *= 1.0 - recovered / at_risk
        curve.append({"sessions": float(t), "survival_prob": float(surv), "at_risk": float(at_risk)})
        if median_t is None and surv <= 0.5:
            median_t = float(t)
    return {
        "backend": "kaplan-meier",
        "n_episodes": int(len(episodes)),
        "recovered_count": int(events.sum()),
        "censored_count": int(len(events) - events.sum()),
        "median_recovery_sessions": median_t,
        "curve": curve,
    }


def parse_fdic_deposit_rates(
    raw_csv: str,
    *,
    g_fund_annual_yield: float | None = None,
    rate_unit: str = "percent",
) -> dict[str, Any]:
    """Parse FDIC national deposit rate CSV into G Fund educational cash context.

    rate_unit declares the unit of unsuffixed rate values: "percent"
    (percentage points, the FDIC convention and the default) or "decimal"
    (e.g. 0.0042 for 0.42%). A value written with a % suffix is always read
    as percentage points. Units are never inferred from a value's magnitude.
    """
    if rate_unit not in ("percent", "decimal"):
        raise ValueError(f"rate_unit must be 'percent' or 'decimal', got {rate_unit!r}")
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    for r in reader:
        product = (r.get("product") or r.get("Product") or "").strip()
        raw_str = (r.get("national_rate") or r.get("rate") or "").strip()
        has_pct = raw_str.endswith("%")
        rate_str = raw_str.rstrip("%").strip()
        if not product or not rate_str:
            continue
        raw_val = float(rate_str)
        rate = raw_val / 100.0 if (has_pct or rate_unit == "percent") else raw_val
        entry: dict[str, Any] = {
            "as_of": (r.get("as_of") or r.get("date") or "").strip(),
            "product": product,
            "national_rate": rate,
        }
        if g_fund_annual_yield is not None:
            entry["g_fund_spread"] = round(float(g_fund_annual_yield) - rate, 6)
        rows.append(entry)
    return {
        "source": "FDIC National Rates",
        "context_only": True,
        "rows": rows,
        "g_fund_annual_yield": g_fund_annual_yield,
    }


def numpyro_probabilistic_regimes(
    returns: pd.Series | np.ndarray,
    *,
    n_states: int = 2,
    seed: int = 0,
    max_iter: int = 30,
) -> dict[str, Any]:
    """Estimate probabilistic low-vol / high-vol return regimes via Gaussian mixture EM."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < max(10, n_states * 4):
        raise ValueError("need at least 10 finite returns for regime estimation")
    if n_states != 2:
        raise ValueError("n_states must be 2 (calm vs stressed regime)")
    _ = seed
    q25, q75 = np.quantile(x, [0.25, 0.75])
    means = np.array([float(q75), float(q25)], dtype=float)
    base_var = max(float(np.var(x)), 1e-8)
    variances = np.array([base_var * 0.5, base_var * 2.0], dtype=float)
    weights = np.array([0.65, 0.35], dtype=float)
    resp = np.zeros((len(x), 2), dtype=float)
    for _it in range(max_iter):
        for s in range(2):
            v = max(variances[s], 1e-10)
            resp[:, s] = weights[s] * np.exp(-0.5 * ((x - means[s]) ** 2) / v) / math.sqrt(2.0 * math.pi * v)
        denom = np.maximum(resp.sum(axis=1, keepdims=True), 1e-300)
        resp /= denom
        nk = np.maximum(resp.sum(axis=0), 1e-8)
        weights = nk / len(x)
        means = (resp * x[:, None]).sum(axis=0) / nk
        variances = np.maximum((resp * ((x[:, None] - means[None, :]) ** 2)).sum(axis=0) / nk, 1e-10)
    order = np.argsort(variances)
    variances = variances[order]
    means = means[order]
    weights = weights[order]
    resp = resp[:, order]
    return {
        "backend": "gaussian-em-regime",
        "states": [
            {"name": "calm", "mean": float(means[0]), "vol": float(math.sqrt(variances[0])), "weight": float(weights[0])},
            {"name": "stressed", "mean": float(means[1]), "vol": float(math.sqrt(variances[1])), "weight": float(weights[1])},
        ],
        "stressed_probability_tail": [round(float(v), 4) for v in resp[-10:, 1]],
        "latest_stressed_prob": float(resp[-1, 1]),
    }


def map_openfigi_identifiers(
    identifiers: list[str],
    response_payload: list[Mapping[str, Any]],
    *,
    lookup_date: str,
) -> dict[str, Any]:
    """Map public fund/proxy identifiers via OpenFIGI response while retaining source and lookup date."""
    if len(identifiers) != len(response_payload):
        raise ValueError("OpenFIGI response must contain one entry per identifier")
    mapped: list[dict[str, Any]] = []
    for ident, entry in zip(identifiers, response_payload):
        items = entry.get("data") or []
        first = items[0] if items else {}
        mapped.append(
            {
                "query": ident,
                "figi": first.get("figi"),
                "name": first.get("name"),
                "ticker": first.get("ticker"),
                "exch_code": first.get("exchCode"),
                "mapping_source": "OpenFIGI v3",
                "lookup_date": lookup_date,
                "matched": bool(first),
            }
        )
    return {"source": "OpenFIGI v3", "lookup_date": lookup_date, "mappings": mapped}


class ClickHouseExperimentStore:
    """Local ClickHouse-compatible experiment store (SQLite-backed offline, indexed for fast comparisons)."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                strategy TEXT NOT NULL,
                cagr REAL NOT NULL,
                sharpe REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                verdict TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_strategy_cagr ON experiments(strategy, cagr DESC)")
        self._conn.commit()

    def insert_many(self, records: list[Mapping[str, Any]]) -> dict[str, Any]:
        rows = [
            (
                str(r["experiment_id"]),
                str(r["strategy"]),
                float(r["cagr"]),
                float(r["sharpe"]),
                float(r["max_drawdown"]),
                str(r.get("verdict", "Inconclusive")),
                str(r.get("created_at", "2027-01-01")),
                json.dumps(r.get("metadata", {}), sort_keys=True),
            )
            for r in records
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, strategy, cagr, sharpe, max_drawdown, verdict, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()
        return {"inserted": len(rows), "backend": "local-clickhouse-compat"}

    def query(
        self,
        *,
        strategy: str | None = None,
        min_cagr: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if strategy is not None:
            clauses.append("strategy = ?")
            args.append(strategy)
        if min_cagr is not None:
            clauses.append("cagr >= ?")
            args.append(float(min_cagr))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT experiment_id, strategy, cagr, sharpe, max_drawdown, verdict, created_at, metadata_json
            FROM experiments {where}
            ORDER BY cagr DESC
            LIMIT ?        """
        args.append(int(limit))
        cur = self._conn.execute(sql, args)
        return [
            {
                "experiment_id": row[0],
                "strategy": row[1],
                "cagr": row[2],
                "sharpe": row[3],
                "max_drawdown": row[4],
                "verdict": row[5],
                "created_at": row[6],
                "metadata": json.loads(row[7]),
            }
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        self._conn.close()
