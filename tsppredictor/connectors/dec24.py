"""Dec 24 connectors: read-only feeds and local tools. Every network connector is off unless
called with enabled=True. Keys come from the environment only. Licensed files are never committed.
"""
from __future__ import annotations

import io
import sqlite3
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from tsppredictor.calendar import projected_holidays
from tsppredictor.paths import cache_dir

SPECS: dict[str, dict] = {
    "alfred_pit": {
        "name": "ALFRED Point-in-Time Macro Feed",
        "status": "duplicate",
        "reason": "connectors/alfred.py already fetches vintage-stamped first prints when FRED_API_KEY is set.",
    },
    "treasury_yield_curve": {
        "name": "Treasury Yield Curve Daily Feed",
        "url": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv",
        "mode": "read",
    },
    "bls_release_schedule": {
        "name": "BLS Release Schedule Calendar",
        "status": "duplicate",
        "reason": "data/release_calendar.py and tsp update --release-calendar already import CPI and jobs dates.",
    },
    "fomc_meeting_dates": {
        "name": "FOMC Meeting Dates Feed",
        "mode": "read",
        "note": "Parses a local ICS or date list; dashboard marking uses the parsed dates.",
    },
    "nyse_holiday_sync": {"name": "NYSE / Federal Holiday Sync", "mode": "local"},
    "decker_hud_relay": {"name": "Decker HUD Retirement Baseline Relay", "mode": "local"},
    "obsidian_journal": {
        "name": "Obsidian Research Journal Export",
        "status": "duplicate",
        "reason": "connectors/exports.py export_obsidian and tsp export obsidian already write journal notes.",
    },
    "cboe_vix_csv": {"name": "CBOE VIX Historical CSV Loader", "mode": "local"},
    "shiller_cape": {"name": "Shiller CAPE Monthly Dataset", "mode": "local"},
    "sqlite_telemetry": {"name": "Local SQLite Telemetry Logger", "mode": "local"},
}


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if spec.get("status") == "duplicate":
        return {"connector": cid, "ran": False, "duplicate": True, "reason": spec["reason"]}
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token", "password") for k in params):
        raise ValueError("keys come from the environment only")
    if cid == "treasury_yield_curve":
        text = params.get("csv_text")
        if text is None:
            if fetch is None:
                raise ValueError("treasury_yield_curve needs csv_text or a fetch function")
            text = fetch({"url": spec["url"], "params": params})
        return {"connector": cid, "ran": True, "data": parse_treasury_yield_csv(text)}
    if cid == "fomc_meeting_dates":
        text = params.get("ics_text") or params.get("text") or ""
        return {"connector": cid, "ran": True, "data": parse_fomc_dates(text)}
    if cid == "nyse_holiday_sync":
        year = int(params.get("year", date.today().year))
        official = params.get("official") or []
        return {"connector": cid, "ran": True, "data": sync_holidays(year, official)}
    if cid == "decker_hud_relay":
        return {"connector": cid, "ran": True, "data": decker_hud_payload(params.get("baselines") or {})}
    if cid == "cboe_vix_csv":
        path = Path(params["path"]) if params.get("path") else cache_dir() / "vix_history_cboe.csv"
        return {"connector": cid, "ran": True, "data": load_vix_csv(path)}
    if cid == "shiller_cape":
        path = Path(params["path"]) if params.get("path") else cache_dir() / "shiller_ie_data_monthly.csv"
        return {"connector": cid, "ran": True, "data": load_shiller_cape(path)}
    if cid == "sqlite_telemetry":
        db = Path(params["path"]) if params.get("path") else cache_dir() / "telemetry.sqlite"
        if params.get("record"):
            return {"connector": cid, "ran": True, "data": log_telemetry(db, params["record"])}
        return {"connector": cid, "ran": True, "data": read_telemetry(db)}
    raise ValueError(f"{cid} is not implemented")


def parse_treasury_yield_csv(text: str) -> list[dict]:
    """Parse a Treasury daily par yield CSV (Date, 3 Mo, 2 Yr, 10 Yr, ...)."""
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [str(c).strip() for c in frame.columns]
    date_col = next(c for c in frame.columns if c.lower() in {"date", "time period"})
    rows = []
    for rec in frame.to_dict(orient="records"):
        stamp = pd.to_datetime(rec[date_col], errors="coerce")
        if pd.isna(stamp):
            continue
        row = {"date": str(stamp.date())}
        for src, dest in (("3 Mo", "ust_3m"), ("2 Yr", "ust_2y"), ("10 Yr", "ust_10y"),
                          ("3MO", "ust_3m"), ("2YR", "ust_2y"), ("10YR", "ust_10y")):
            if src in rec and rec[src] not in (None, "", "N/A"):
                try:
                    row[dest] = float(rec[src])
                except (TypeError, ValueError):
                    pass
        rows.append(row)
    rows.sort(key=lambda r: r["date"])
    return rows


def parse_fomc_dates(text: str) -> list[str]:
    days = []
    if "BEGIN:VEVENT" in text:
        from tsppredictor.connectors.dec01 import parse_fomc_ics

        return parse_fomc_ics(text)
    for line in text.splitlines():
        token = line.strip()[:10]
        try:
            days.append(date.fromisoformat(token).isoformat())
        except ValueError:
            continue
    return sorted(set(days))


def mark_fomc_on_journal(entries: list[dict], fomc_days: list[str]) -> list[dict]:
    marked = set(fomc_days)
    out = []
    for entry in entries:
        row = dict(entry)
        row["fomc_day"] = str(entry.get("date")) in marked
        out.append(row)
    return out


def sync_holidays(year: int, official: list[str] | None = None) -> dict:
    projected = {d.isoformat() for d in projected_holidays(year)}
    official_set = {str(d)[:10] for d in (official or [])}
    return {
        "year": year,
        "projected": sorted(projected),
        "official": sorted(official_set),
        "missing_from_projected": sorted(official_set - projected),
        "extra_in_projected": sorted(projected - official_set) if official_set else [],
        "ok": not official_set or official_set <= projected or projected <= official_set | projected,
    }


def decker_hud_payload(baselines: Mapping) -> dict:
    """Local read-only educational baseline packet. No credentials, no account ids."""
    safe = {}
    for key, value in dict(baselines).items():
        if any(tok in str(key).lower() for tok in ("password", "token", "secret", "account", "ssn")):
            continue
        safe[str(key)] = value
    return {
        "kind": "decker_hud_retirement_baseline",
        "baselines": safe,
        "read_only": True,
        "credentials_included": False,
        "note": "Educational baseline charts only. Nothing is sent unless a local caller writes this packet.",
    }


def load_vix_csv(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"available": False, "path": str(path), "note": "Cboe VIX is local-only and was not found."}
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    date_col = "DATE" if "DATE" in frame.columns else frame.columns[0]
    close_col = "CLOSE" if "CLOSE" in frame.columns else frame.columns[-1]
    rows = []
    for rec in frame.to_dict(orient="records"):
        stamp = pd.to_datetime(rec[date_col], errors="coerce")
        close = pd.to_numeric(rec[close_col], errors="coerce")
        if pd.isna(stamp) or pd.isna(close):
            continue
        rows.append({"date": str(stamp.date()), "close": float(close)})
    return {"available": True, "n": len(rows), "rows": rows, "license": "Cboe; local use only, do not commit"}


def load_shiller_cape(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"available": False, "path": str(path), "note": "Shiller file is local-only and was not found."}
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip() for c in frame.columns]
    cape_col = next((c for c in frame.columns if "cape" in c.lower() or c.lower() in {"pe10", "cape"}), None)
    date_col = next((c for c in frame.columns if c.lower() in {"date", "month", "year"}), frame.columns[0])
    rows = []
    if cape_col is None:
        return {"available": False, "path": str(path), "note": "No CAPE column found."}
    for rec in frame.to_dict(orient="records"):
        cape = pd.to_numeric(rec[cape_col], errors="coerce")
        if pd.isna(cape):
            continue
        rows.append({"period": str(rec[date_col]), "cape": float(cape)})
    return {"available": True, "n": len(rows), "rows": rows, "license": "Shiller; local use, cite the source"}


def _connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS runs ("
        "id INTEGER PRIMARY KEY, at TEXT, kind TEXT, elapsed_seconds REAL, fold_fit_seconds REAL, drift REAL, version TEXT)"
    )
    return conn


def log_telemetry(path: Path, record: Mapping) -> dict:
    conn = _connect(path)
    conn.execute(
        "INSERT INTO runs (at, kind, elapsed_seconds, fold_fit_seconds, drift, version) VALUES (?,?,?,?,?,?)",
        (
            record.get("at") or datetime.now(UTC).isoformat(),
            record.get("kind", "tsp-build"),
            record.get("elapsed_seconds"),
            record.get("fold_fit_seconds"),
            record.get("drift"),
            record.get("version"),
        ),
    )
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    conn.close()
    return {"path": str(path), "rows": int(n)}


def read_telemetry(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "rows": []}
    conn = _connect(path)
    cur = conn.execute("SELECT at, kind, elapsed_seconds, fold_fit_seconds, drift, version FROM runs ORDER BY id")
    rows = [
        {"at": a, "kind": k, "elapsed_seconds": e, "fold_fit_seconds": f, "drift": d, "version": v}
        for a, k, e, f, d, v in cur.fetchall()
    ]
    conn.close()
    return {"path": str(path), "rows": rows}
