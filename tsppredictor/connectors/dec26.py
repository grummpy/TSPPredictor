"""Dec 26 connectors: ten optional plugins. Every one is off unless called with enabled=True.
Keys come from the environment only. Network fetches never run during tsp build. Native Python, no
platform-specific binaries. Apple Silicon and other 64-bit hosts use the same code path.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SPECS: dict[str, dict] = {
    "alfred_pit": {
        "name": "FRED / ALFRED Point-in-Time Sync",
        "mode": "read",
        "env": "FRED_API_KEY",
        "url": "https://api.stlouisfed.org/fred/series/observations",
    },
    "tsp_share_prices": {
        "name": "Official TSP Daily Share Price Fetcher",
        "mode": "read",
        "url": "https://www.tsp.gov/data/fund-price-history.csv",
    },
    "bls_release_calendar": {
        "name": "BLS Public API Release Calendar",
        "mode": "read",
        "url": "https://www.bls.gov/schedule/news_release/bls.ics",
    },
    "fed_h15_daily": {
        "name": "Federal Reserve H.15 Daily Rates",
        "mode": "read",
        "url": "https://www.federalreserve.gov/datadownload/Output.aspx",
    },
    "gpr_feed": {
        "name": "Caldara-Iacoviello GPR Feed Updater",
        "mode": "read",
        "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    },
    "hud_retirement_bridge": {
        "name": "Decker Family HUD Retirement Bridge",
        "mode": "local",
        "env": "TSP_HUD_EXPORT_PATH",
    },
    "nber_cycle_watcher": {
        "name": "NBER Business Cycle Date Watcher",
        "mode": "read",
        "url": "https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions",
    },
    "gfund_rate_estimator": {
        "name": "TreasuryDirect G-Fund Rate Estimator",
        "mode": "local",
    },
    "parquet_duckdb_export": {
        "name": "Local Parquet / DuckDB Research Exporter",
        "mode": "local",
    },
    "ift_ics_reminders": {
        "name": "Calendar IFT Reminder Generator (.ics)",
        "mode": "local",
    },
}

GPR_DAILY_COLS = ("date", "GPRD", "GPRD_ACT", "GPRD_THREAT")
H15_COLS = ("date", "effr", "ust_3m", "ust_2y", "ust_10y", "spread_10y_2y", "spread_10y_3m")


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token", "password", "secret") for k in params):
        raise ValueError("keys come from the environment only")
    if spec.get("env") and spec["mode"] == "read" and cid == "alfred_pit" and not os.environ.get(spec["env"], "").strip():
        return {"connector": cid, "ran": False, "reason": f"{spec['env']} is not set"}
    handler = _HANDLERS[cid]
    return {"connector": cid, "ran": True, "label": spec["name"], "data": handler(params, fetch)}


def _alfred(params: Mapping, fetch: Callable | None) -> dict:
    from tsppredictor.connectors.alfred import SERIES, fetch_first_print

    series = str(params.get("series") or "CPIAUCSL")
    if series not in SERIES:
        raise ValueError(f"series must be one of {sorted(SERIES)}")
    if fetch is not None:
        frame = fetch({"series": series})
    else:
        frame = fetch_first_print(series)
    return {"series": series, "rows": int(len(frame)), "resumable": True}


def _tsp_prices(params: Mapping, fetch: Callable | None) -> dict:
    if fetch is None:
        from tsppredictor.data.ingest_tsp import update_tsp

        result = update_tsp(force=bool(params.get("force")))
        return {"source": "tsp.gov", "result": result, "holiday_aware": True}
    payload = fetch({"url": SPECS["tsp_share_prices"]["url"]})
    return {"source": "injected", "rows": payload}


def _bls_calendar(params: Mapping, fetch: Callable | None) -> dict:
    from tsppredictor.data import release_calendar as rc

    if params.get("ics_text"):
        text = str(params["ics_text"])
        source = "local-ics"
    elif fetch is not None:
        text = fetch({"url": SPECS["bls_release_calendar"]["url"]})
        source = SPECS["bls_release_calendar"]["url"]
    else:
        text = rc.fetch_ics()
        source = rc.ICS_URL
    cached = rc.cache_schedule(text, source=source)
    return {"schedule": cached, "display_only": True}


def _h15(params: Mapping, fetch: Callable | None) -> dict:
    if fetch is not None:
        frame = fetch({"url": SPECS["fed_h15_daily"]["url"]})
        return {"rows": frame, "gap_detection": True}
    from tsppredictor.connectors.h15 import fetch as h15_fetch

    result = h15_fetch()
    return {**result, "gap_detection": True}


def verify_gpr_schema(frame: pd.DataFrame) -> dict:
    missing = [c for c in GPR_DAILY_COLS if c not in frame.columns]
    return {"ok": not missing, "missing": missing, "columns": list(frame.columns)}


def _gpr(params: Mapping, fetch: Callable | None) -> dict:
    if fetch is None:
        raise ValueError("gpr_feed needs a fetch function or a local frame; the connector stays off otherwise")
    frame = fetch({"url": SPECS["gpr_feed"]["url"]})
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    schema = verify_gpr_schema(frame)
    if not schema["ok"]:
        raise ValueError(f"GPR schema mismatch: missing {schema['missing']}")
    return {"rows": int(len(frame)), "schema": schema}


def _hud(params: Mapping, fetch: Callable | None) -> dict:
    dest = params.get("path") or os.environ.get("TSP_HUD_EXPORT_PATH", "").strip()
    if not dest:
        raise ValueError("set TSP_HUD_EXPORT_PATH or pass path; nothing is pushed over the network")
    from tsppredictor.dec26_pack import exportDailyLabSummaryJson

    as_of = str(params.get("as_of") or date.today().isoformat())
    payload = exportDailyLabSummaryJson(as_of, dest=Path(dest))
    return {"wrote": str(dest), "kind": payload["kind"], "read_only": True}


def _nber(params: Mapping, fetch: Callable | None) -> dict:
    from tsppredictor.paths import snapshot_dir

    path = snapshot_dir() / "macro/nber_business_cycle_dates.csv"
    local = pd.read_csv(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    remote = None
    if fetch is not None:
        remote = fetch({"url": SPECS["nber_cycle_watcher"]["url"]})
    return {
        "local_rows": int(len(local)),
        "local_sha256": digest,
        "remote": remote,
        "provenance": "nber.org public dates; evaluation flag only",
    }


def estimate_gfund_rate(h15: pd.DataFrame | None = None) -> dict:
    """Preview the next G Fund monthly rate from the 10-year CMT as a 4+ year stand-in.

    The statutory formula is the weighted average yield of Treasury notes and bonds with
    4 or more years remaining. The bundled H.15 file has 10-year CMT, not the full curve,
    so this is a labeled approximation.
    """
    if h15 is None:
        from tsppredictor.data.snapshot import load_snapshot

        h15 = load_snapshot().h15
    frame = h15.dropna(subset=["ust_10y"]).copy()
    last = frame.iloc[-1]
    monthly = frame.set_index(pd.to_datetime(frame["date"]))["ust_10y"].resample("ME").mean().dropna()
    preview = float(monthly.iloc[-1]) if len(monthly) else float(last["ust_10y"])
    return {
        "as_of": str(pd.Timestamp(last["date"]).date()),
        "ust_10y": round(float(last["ust_10y"]), 4),
        "preview_monthly_avg_10y": round(preview, 4),
        "note": "Approximation using 10-year CMT. Official G Fund rate uses the 4+ year Treasury average.",
    }


def _gfund(params: Mapping, fetch: Callable | None) -> dict:
    return estimate_gfund_rate(params.get("h15"))


def export_research_matrix(features: pd.DataFrame, dest_dir: Path) -> dict:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / "features.csv"
    features.to_csv(csv_path)
    wrote = {"csv": str(csv_path)}
    parquet_path = dest_dir / "features.parquet"
    try:
        features.to_parquet(parquet_path)
        wrote["parquet"] = str(parquet_path)
    except (ImportError, ValueError, OSError) as exc:
        wrote["parquet"] = f"skipped ({exc.__class__.__name__})"
    duck = dest_dir / "features.duckdb"
    try:
        import duckdb

        con = duckdb.connect(str(duck))
        con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM read_csv_auto(?)", [str(csv_path)])
        con.close()
        wrote["duckdb"] = str(duck)
    except ImportError:
        wrote["duckdb"] = "skipped (duckdb not installed)"
    wrote["canonical_csv_untouched"] = True
    return wrote


def _parquet(params: Mapping, fetch: Callable | None) -> dict:
    features = params.get("features")
    dest = Path(params.get("dest") or "data/cache/research_export")
    if features is None:
        raise ValueError("pass a features DataFrame; canonical snapshots are not mutated")
    return export_research_matrix(features, dest)


def build_ift_ics(year: int, month: int | None = None) -> str:
    """Local read-only calendar: month-end IFT reset days and placeholder BLS/FOMC mornings."""
    from tsppredictor.data.release_calendar import calendar_table

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//TSP Predictor//IFT reminders//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]
    months = [month] if month else list(range(1, 13))
    for mon in months:
        reset = date(year, mon, 1)
        uid = f"ift-reset-{reset.isoformat()}@tsppredictor.local"
        lines += [
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTART;VALUE=DATE:{reset.strftime('%Y%m%d')}",
            f"SUMMARY:TSP unrestricted IFT count resets ({reset.isoformat()})",
            "DESCRIPTION:Educational reminder. Two unrestricted interfund transfers become available. Not advice.",
            "END:VEVENT",
        ]
    table = calendar_table()
    for series, months_map in table.items():
        for ref, (released, _url) in months_map.items():
            if released.year != year:
                continue
            if month and released.month != month:
                continue
            uid = f"{series}-{ref}@tsppredictor.local"
            lines += [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTART;VALUE=DATE:{released.strftime('%Y%m%d')}",
                f"SUMMARY:BLS {series} release for {ref}",
                "DESCRIPTION:Display-only reminder from the bundled BLS calendar.",
                "END:VEVENT",
            ]
    # FOMC meetings are not bundled; add first Wednesday placeholders labeled as such.
    for mon in months:
        cursor = date(year, mon, 1)
        while cursor.weekday() != 2:
            cursor += timedelta(days=1)
        uid = f"fomc-placeholder-{cursor.isoformat()}@tsppredictor.local"
        lines += [
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTART;VALUE=DATE:{cursor.strftime('%Y%m%d')}",
            "SUMMARY:FOMC morning placeholder (confirm the official calendar)",
            "DESCRIPTION:Placeholder only. Check federalreserve.gov for the actual meeting date.",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\n".join(lines) + "\n"


def _ics(params: Mapping, fetch: Callable | None) -> dict:
    year = int(params.get("year") or date.today().year)
    month = params.get("month")
    text = build_ift_ics(year, int(month) if month else None)
    dest = params.get("path")
    if dest:
        Path(dest).write_text(text, encoding="utf-8")
    return {"ics": text, "wrote": dest, "events": text.count("BEGIN:VEVENT")}


_HANDLERS = {
    "alfred_pit": _alfred,
    "tsp_share_prices": _tsp_prices,
    "bls_release_calendar": _bls_calendar,
    "fed_h15_daily": _h15,
    "gpr_feed": _gpr,
    "hud_retirement_bridge": _hud,
    "nber_cycle_watcher": _nber,
    "gfund_rate_estimator": _gfund,
    "parquet_duckdb_export": _parquet,
    "ift_ics_reminders": _ics,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_manifest_hash(snapshot_root: Path, rel_path: str) -> dict:
    """Recompute sha256_16 for one present snapshot file and rewrite that MANIFEST.csv row."""
    from tsppredictor.data.snapshot import sha256_16

    root = Path(snapshot_root)
    manifest_path = root / "MANIFEST.csv"
    target = root / rel_path
    if not target.exists():
        raise FileNotFoundError(rel_path)
    digest = sha256_16(target)
    rows = list(csv.DictReader(manifest_path.open(newline="", encoding="utf-8")))
    fieldnames = list(rows[0].keys()) if rows else ["path", "rows", "cols", "first_key", "last_key", "sha256_16"]
    found = False
    for row in rows:
        if row["path"] == rel_path:
            row["sha256_16"] = digest
            found = True
    if not found:
        raise KeyError(rel_path)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    manifest_path.write_text(buf.getvalue(), encoding="utf-8")
    return {"path": rel_path, "sha256_16": digest}
