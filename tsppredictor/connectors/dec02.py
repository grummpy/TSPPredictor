"""Dec 2 connectors: context-only data sources and exports. Every one is off unless called with enabled=True,
keys come from the environment only, and outside data is labelled as outside evidence."""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path

SPECS: dict[str, dict] = {
    "fomc_statements": {"name": "Federal Reserve FOMC Statements", "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", "mode": "read"},
    "bls_v2": {"name": "BLS Public Data API v2", "url": "https://api.bls.gov/publicAPI/v2/timeseries/data/", "mode": "read", "env_key": "BLS_API_KEY", "key_optional": True},
    "fiscaldata": {"name": "Treasury FiscalData API", "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/", "mode": "read"},
    "stlfed_news": {"name": "St. Louis Fed News Feed", "url": "https://www.stlouisfed.org/rss/page%20resources/publications/blog-entries", "mode": "rss"},
    "yahoo_crosscheck": {"name": "Yahoo Finance CSV Cross-Check", "mode": "read", "label": "outside evidence"},
    "alpha_vantage": {"name": "Alpha Vantage Series Reader", "url": "https://www.alphavantage.co/query", "mode": "read", "env_key": "ALPHAVANTAGE_API_KEY"},
    "pandas_datareader": {"name": "Pandas DataReader Wrapper", "mode": "read", "package": "pandas_datareader"},
    "google_sheets": {"name": "Google Sheets Export", "mode": "write", "approval": True},
    "zotero": {"name": "Zotero Source Library", "url": "https://api.zotero.org/", "mode": "read", "env_key": "ZOTERO_API_KEY"},
    "duckdb_parquet": {"name": "DuckDB Parquet Store", "mode": "local", "package": "duckdb"},
}


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None, approved: bool = False, env: Mapping | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token", "registrationkey") for k in params):
        raise ValueError("keys come from the environment only")
    env = os.environ if env is None else env
    key = env.get(spec["env_key"]) if spec.get("env_key") else None
    if spec.get("env_key") and not key and not spec.get("key_optional"):
        return {"connector": cid, "ran": False, "reason": f"set {spec['env_key']} in the environment"}
    if spec.get("approval") and not approved:
        return {"connector": cid, "ran": False, "reason": "needs approval"}
    if fetch is None:
        raise ValueError(f"{cid} needs a fetch function (none is built in)")
    data = fetch({"url": spec.get("url"), "params": params, "has_key": bool(key)})
    return {"connector": cid, "ran": True, "label": spec.get("label", "context only"), "data": data}


def crosscheck(tsp_returns: Mapping[str, float], proxy_returns: Mapping[str, float], tolerance: float = 0.01) -> list[dict]:
    """Compare TSP fund period returns with proxy ETF returns; differences are labelled outside evidence."""
    out = []
    for fund, r in tsp_returns.items():
        p = proxy_returns.get(fund)
        if p is None:
            continue
        out.append({"fund": fund, "tsp": r, "proxy": p, "diff": round(r - p, 6), "flag": abs(r - p) > tolerance, "label": "outside evidence"})
    return out


def parquet_path(root: Path) -> Path:
    return Path(root) / "cache" / "monthly_frame.parquet"
