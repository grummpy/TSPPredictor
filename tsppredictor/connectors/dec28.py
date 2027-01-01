"""Dec 28, 2026 idea pack connectors and plugins for TSP Predictor.

All 10 connectors/plugins:
1. BLS Public API Macro Adapter
2. Treasury Fiscal Data Yield Adapter
3. CBOE VIX Term-Structure Reader
4. Decker HUD Net-Worth Bridge
5. TSP Share Price CSV Verifier
6. ISM PMI & Regional Fed Scraper
7. Credit Spread HY-OAS Connector
8. Master Chief Morning Digest Hook
9. Parquet Archive Exporter
10. iCalendar IFT Cutoff Notifier

Every network or external-write connector stays OFF unless called with enabled=True.
API keys are read from environment variables only and never stored in files or logs.
Educational decision support only, not financial advice.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.calendar import ET, TSPCalendar
from tsppredictor.connectors.exports import export_parquet_archive
from tsppredictor.connectors.localsend import allowed_host

SPECS: dict[str, dict] = {
    "bls_public_api": {
        "name": "BLS Public API Macro Adapter",
        "url": "https://api.bls.gov/publicAPI/v2/timeseries/data/",
        "env_key": "BLS_API_KEY",
        "default_enabled": False,
        "mode": "read",
    },
    "treasury_fiscal_data": {
        "name": "Treasury Fiscal Data Yield Adapter",
        "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/avg_interest_rates",
        "env_key": None,
        "default_enabled": False,
        "mode": "read",
    },
    "cboe_vix_term_structure": {
        "name": "CBOE VIX Term-Structure Reader",
        "url": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
        "env_key": None,
        "default_enabled": False,
        "mode": "read",
    },
    "decker_hud_bridge": {
        "name": "Decker HUD Net-Worth Bridge",
        "url": "http://127.0.0.1:8000/api/tsp/net-worth",
        "env_key": None,
        "default_enabled": False,
        "mode": "push_local_only",
    },
    "tsp_csv_verifier": {
        "name": "TSP Share Price CSV Verifier",
        "url": "https://www.tsp.gov/share-price-history/",
        "env_key": None,
        "default_enabled": True,
        "mode": "offline_verify",
    },
    "ism_regional_fed": {
        "name": "ISM PMI & Regional Fed Scraper",
        "url": "https://www.dallasfed.org/research/surveys/tmos",
        "env_key": None,
        "default_enabled": False,
        "mode": "read",
    },
    "credit_spread_hy_oas": {
        "name": "Credit Spread HY-OAS Connector",
        "url": "https://api.stlouisfed.org/fred/series/observations",
        "env_key": "FRED_API_KEY",
        "default_enabled": False,
        "mode": "read",
    },
    "master_chief_digest_hook": {
        "name": "Master Chief Morning Digest Hook",
        "url": None,
        "env_key": None,
        "default_enabled": False,
        "mode": "local_file_write",
    },
    "parquet_archive_exporter": {
        "name": "Parquet Archive Exporter",
        "url": None,
        "env_key": None,
        "default_enabled": True,
        "mode": "local_export",
    },
    "icalendar_ift_notifier": {
        "name": "iCalendar IFT Cutoff Notifier",
        "url": None,
        "env_key": None,
        "default_enabled": True,
        "mode": "local_export",
    },
}

DEFAULT_BLS_SERIES = {
    "CUSR0000SA0": "cpi_u_sa",
    "LNS14000000": "unemployment_rate_sa",
}

HY_OAS_SERIES_ID = "BAMLH0A0HYM2"


# ---------------------------------------------------------------------------
# 1. BLS Public API Macro Adapter
# ---------------------------------------------------------------------------


def parse_bls_api_payload(payload: Mapping, vintage_stamp: str | None = None) -> pd.DataFrame:
    """Parse BLS Public API v2 JSON response into a vintage-stamped DataFrame."""
    stamp = vintage_stamp or datetime.now(UTC).date().isoformat()
    rows = []
    series_list = ((payload.get("Results") or {}).get("series")) or []
    for item in series_list:
        sid = str(item.get("seriesID", ""))
        canonical = DEFAULT_BLS_SERIES.get(sid, sid)
        for obs in item.get("data", []):
            period = str(obs.get("period", ""))
            if not period.startswith("M") or period == "M13":
                continue
            year = str(obs.get("year", ""))
            month = period[1:].zfill(2)
            val = pd.to_numeric(obs.get("value"), errors="coerce")
            if pd.isna(val):
                continue
            rows.append({
                "series_id": sid,
                "canonical_name": canonical,
                "month": f"{year}-{month}",
                "value": float(val),
                "vintage_date": stamp,
                "latest": str(obs.get("latest", "")).lower() == "true",
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["series_id", "month"]).reset_index(drop=True)
    return df


def bls_public_api_macro_adapter(
    series_ids: tuple[str, ...] = ("CUSR0000SA0", "LNS14000000"),
    start_year: int = 2020,
    end_year: int | None = None,
    enabled: bool = False,
    session=None,
    timeout: float = 30.0,
) -> dict:
    """Pull official CPI-U and Employment Situation values with vintage stamps (off by default)."""
    if not enabled:
        return {
            "enabled": False,
            "connector": "bls_public_api",
            "series_ids": list(series_ids),
            "rows": [],
            "message": "BLS Public API adapter is off. Pass enabled=True to fetch.",
            "not_advice": NOT_ADVICE,
        }
    import requests

    http = session or requests
    end_y = end_year or datetime.now(UTC).year
    body: dict = {
        "seriesid": list(series_ids),
        "startyear": str(start_year),
        "endyear": str(end_y),
    }
    key = os.environ.get("BLS_API_KEY", "").strip()
    if key:
        body["registrationkey"] = key
    resp = http.post(SPECS["bls_public_api"]["url"], json=body, timeout=timeout)
    resp.raise_for_status()
    df = parse_bls_api_payload(resp.json())
    return {
        "enabled": True,
        "connector": "bls_public_api",
        "authenticated": bool(key),
        "row_count": int(len(df)),
        "rows": df.to_dict(orient="records"),
        "not_advice": NOT_ADVICE,
    }


# ---------------------------------------------------------------------------
# 2. Treasury Fiscal Data Yield Adapter
# ---------------------------------------------------------------------------


def parse_treasury_fiscal_yields(payload: Mapping) -> pd.DataFrame:
    """Parse Treasury Fiscal Data JSON records into normalized yield rows."""
    rows = []
    for rec in payload.get("data", []) or []:
        dt = rec.get("record_date")
        rate = pd.to_numeric(rec.get("avg_interest_rate_amt") or rec.get("rate"), errors="coerce")
        if not dt or pd.isna(rate):
            continue
        rows.append({
            "date": str(dt),
            "security_desc": str(rec.get("security_desc", "Treasury")),
            "rate_pct": float(rate),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["date", "security_desc"]).reset_index(drop=True)
    return df


def treasury_fiscal_data_yield_adapter(
    start_date: str = "2024-01-01",
    enabled: bool = False,
    session=None,
    timeout: float = 30.0,
) -> dict:
    """Backup feed for Treasury yield-curve rates if Federal Reserve H.15 lags (off by default)."""
    if not enabled:
        return {
            "enabled": False,
            "connector": "treasury_fiscal_data",
            "start_date": start_date,
            "rows": [],
            "message": "Treasury Fiscal Data yield adapter is off. Pass enabled=True to fetch.",
            "not_advice": NOT_ADVICE,
        }
    import requests

    http = session or requests
    params = {
        "filter": f"record_date:gte:{start_date}",
        "page[size]": "500",
        "sort": "record_date",
    }
    resp = http.get(SPECS["treasury_fiscal_data"]["url"], params=params, timeout=timeout)
    resp.raise_for_status()
    df = parse_treasury_fiscal_yields(resp.json())
    return {
        "enabled": True,
        "connector": "treasury_fiscal_data",
        "row_count": int(len(df)),
        "rows": df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records") if not df.empty else [],
        "not_advice": NOT_ADVICE,
    }


# ---------------------------------------------------------------------------
# 3. CBOE VIX Term-Structure Reader
# ---------------------------------------------------------------------------


def compute_vix_term_structure(vix_df: pd.DataFrame, vix3m_df: pd.DataFrame) -> pd.DataFrame:
    """Compute VIX / VIX3M ratio and classify contango (<1.0) vs backwardation (>=1.0)."""
    def _norm(frame: pd.DataFrame, col_out: str) -> pd.DataFrame:
        f = frame.copy()
        cols = {c.lower().strip(): c for c in f.columns}
        dcol = cols.get("date")
        vcol = cols.get("close") or cols.get("vix") or cols.get("vix3m") or cols.get("value")
        if dcol is None or vcol is None:
            raise ValueError(f"Expected date and close/value columns; got {list(f.columns)}")
        out = pd.DataFrame({
            "date": pd.to_datetime(f[dcol], errors="coerce"),
            col_out: pd.to_numeric(f[vcol], errors="coerce"),
        }).dropna()
        return out.drop_duplicates(subset=["date"]).sort_values("date")

    a = _norm(vix_df, "vix")
    b = _norm(vix3m_df, "vix3m")
    merged = pd.merge(a, b, on="date", how="inner")
    merged = merged[merged["vix3m"] > 0].copy()
    merged["vix_ratio"] = merged["vix"] / merged["vix3m"]
    merged["term_structure"] = merged["vix_ratio"].map(
        lambda r: "backwardation" if r >= 1.0 else ("flat" if r >= 0.95 else "contango")
    )
    return merged.reset_index(drop=True)


def cboe_vix_term_structure_reader(
    vix_csv: str | None = None,
    vix3m_csv: str | None = None,
    enabled: bool = False,
    session=None,
    timeout: float = 30.0,
) -> dict:
    """Ingest VIX vs VIX3M contango/backwardation ratio for models/regimes.py."""
    if vix_csv is not None and vix3m_csv is not None:
        df = compute_vix_term_structure(pd.read_csv(io.StringIO(vix_csv)), pd.read_csv(io.StringIO(vix3m_csv)))
        latest = df.iloc[-1].to_dict() if not df.empty else None
        if latest and isinstance(latest.get("date"), pd.Timestamp):
            latest["date"] = latest["date"].date().isoformat()
        return {
            "enabled": True,
            "mode": "offline_csv",
            "row_count": int(len(df)),
            "latest": latest,
            "frame": df,
            "not_advice": NOT_ADVICE,
        }
    if not enabled:
        return {
            "enabled": False,
            "connector": "cboe_vix_term_structure",
            "message": "CBOE VIX reader is off. Pass vix_csv & vix3m_csv for offline parse or enabled=True to fetch.",
            "not_advice": NOT_ADVICE,
        }
    import requests

    http = session or requests
    r1 = http.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", timeout=timeout)
    r2 = http.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv", timeout=timeout)
    r1.raise_for_status()
    r2.raise_for_status()
    return cboe_vix_term_structure_reader(vix_csv=r1.text, vix3m_csv=r2.text, enabled=True)


# ---------------------------------------------------------------------------
# 4. Decker HUD Net-Worth Bridge
# ---------------------------------------------------------------------------


def build_decker_hud_payload(
    as_of: str,
    allocation_pct: Mapping[str, float],
    share_prices: Mapping[str, float],
    total_value: float | None = None,
) -> dict:
    """Build a read-only retirement summary payload for Decker Family HUD."""
    clean_alloc = {str(k).upper(): round(float(v), 4) for k, v in allocation_pct.items()}
    clean_prices = {str(k).upper(): round(float(v), 4) for k, v in share_prices.items()}
    return {
        "schema": "decker_hud_tsp_bridge_v1",
        "read_only": True,
        "as_of": str(as_of),
        "allocation_pct": clean_alloc,
        "share_prices": clean_prices,
        "total_value": round(float(total_value), 2) if total_value is not None else None,
        "not_advice": NOT_ADVICE,
    }


def decker_hud_net_worth_bridge(
    payload: Mapping,
    endpoint: str = "http://127.0.0.1:8000/api/tsp/net-worth",
    enabled: bool = False,
    session=None,
    timeout: float = 15.0,
) -> dict:
    """Push read-only monthly TSP totals & allocation % to Decker Family HUD (loopback/private LAN only, off by default)."""
    parsed = urlparse(endpoint)
    host = parsed.hostname or ""
    if host not in ("localhost",) and not allowed_host(host):
        raise ValueError(f"Refusing non-local Decker HUD endpoint host: {host!r}")
    if not enabled:
        return {
            "enabled": False,
            "connector": "decker_hud_bridge",
            "endpoint": endpoint,
            "payload": dict(payload),
            "sent": False,
            "message": "Decker HUD bridge is off. Pass enabled=True to push to local HUD.",
            "not_advice": NOT_ADVICE,
        }
    import requests

    http = session or requests
    resp = http.post(endpoint, json=dict(payload), timeout=timeout)
    resp.raise_for_status()
    return {
        "enabled": True,
        "connector": "decker_hud_bridge",
        "endpoint": endpoint,
        "sent": True,
        "status_code": int(resp.status_code),
        "not_advice": NOT_ADVICE,
    }


# ---------------------------------------------------------------------------
# 5. TSP Share Price CSV Verifier
# ---------------------------------------------------------------------------


def tsp_share_price_csv_verifier(
    csv_text_or_path: str | Path,
    cached_prices: pd.DataFrame | None = None,
    tolerance: float = 1e-4,
) -> dict:
    """Parse an official downloaded TSP historical share-price CSV and reconcile against cached prices."""
    if isinstance(csv_text_or_path, Path) or (
        isinstance(csv_text_or_path, str) and "\n" not in csv_text_or_path and Path(csv_text_or_path).exists()
    ):
        raw = Path(csv_text_or_path).read_text(encoding="utf-8")
    else:
        raw = str(csv_text_or_path)
    downloaded = pd.read_csv(io.StringIO(raw))
    if "Date" not in downloaded.columns:
        raise ValueError("Official TSP CSV must include a 'Date' column.")
    downloaded["Date"] = pd.to_datetime(downloaded["Date"], errors="coerce")
    downloaded = downloaded.dropna(subset=["Date"]).set_index("Date").sort_index()

    rename_map = {
        "G Fund": "G",
        "F Fund": "F",
        "C Fund": "C",
        "S Fund": "S",
        "I Fund": "I",
    }
    downloaded_norm = downloaded.rename(columns=rename_map)
    for col in downloaded_norm.columns:
        downloaded_norm[col] = pd.to_numeric(downloaded_norm[col], errors="coerce")

    if cached_prices is None:
        from tsppredictor.data.snapshot import load_snapshot

        cached_prices = load_snapshot().daily

    cached = cached_prices.copy()
    if "Date" in cached.columns:
        cached["Date"] = pd.to_datetime(cached["Date"])
        cached = cached.set_index("Date")
    cached.index = pd.DatetimeIndex(cached.index)
    cached = cached.rename(columns=rename_map)

    overlap_dates = downloaded_norm.index.intersection(cached.index)
    funds = [f for f in ("G", "F", "C", "S", "I") if f in downloaded_norm.columns and f in cached.columns]
    discrepancies = []
    compared_cells = 0
    max_abs_diff = 0.0
    for dt in overlap_dates:
        for f in funds:
            a = float(downloaded_norm.loc[dt, f])
            b = float(cached.loc[dt, f])
            if pd.isna(a) or pd.isna(b):
                continue
            compared_cells += 1
            diff = abs(a - b)
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > tolerance:
                discrepancies.append({
                    "date": dt.date().isoformat(),
                    "fund": f,
                    "downloaded": a,
                    "cached": b,
                    "abs_diff": round(diff, 6),
                })
    new_dates = [d.date().isoformat() for d in downloaded_norm.index.difference(cached.index)]
    return {
        "verified": compared_cells > 0 and len(discrepancies) == 0,
        "compared_cells": compared_cells,
        "downloaded_rows": int(len(downloaded_norm)),
        "overlap_rows": int(len(overlap_dates)),
        "new_dates_count": len(new_dates),
        "new_dates_sample": new_dates[:10],
        "funds_checked": funds,
        "max_abs_diff": round(max_abs_diff, 6),
        "tolerance": float(tolerance),
        "discrepancy_count": len(discrepancies),
        "discrepancies": discrepancies[:25],
        "not_advice": NOT_ADVICE,
    }


# ---------------------------------------------------------------------------
# 6. ISM PMI & Regional Fed Scraper
# ---------------------------------------------------------------------------


def parse_regional_fed_survey_csv(csv_text: str, source: str) -> pd.DataFrame:
    """Parse a Dallas, Philly, or NY Fed manufacturing survey CSV into canonical columns."""
    df = pd.read_csv(io.StringIO(csv_text))
    cols = {c.lower().strip(): c for c in df.columns}
    dcol = cols.get("date") or cols.get("month") or df.columns[0]
    vcol = (
        cols.get("headline")
        or cols.get("gac")
        or cols.get("general_business_conditions")
        or cols.get("value")
        or df.columns[1]
    )
    out = pd.DataFrame({
        "date": pd.to_datetime(df[dcol], errors="coerce"),
        "source": str(source),
        "headline_index": pd.to_numeric(df[vcol], errors="coerce"),
    }).dropna(subset=["date", "headline_index"])
    out["expansion"] = out["headline_index"] > 0.0
    return out.sort_values("date").reset_index(drop=True)


def ism_pmi_regional_fed_scraper(
    sources: tuple[str, ...] = ("dallas_fed", "philly_fed", "ny_fed"),
    offline_csvs: Mapping[str, str] | None = None,
    enabled: bool = False,
    session=None,
    timeout: float = 30.0,
) -> dict:
    """Collect public Dallas, Philly, and NY Fed manufacturing survey releases (off by default)."""
    if offline_csvs:
        frames = [parse_regional_fed_survey_csv(text, src) for src, text in offline_csvs.items()]
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return {
            "enabled": True,
            "mode": "offline_csv",
            "sources": list(offline_csvs.keys()),
            "row_count": int(len(combined)),
            "rows": combined.assign(date=combined["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")
            if not combined.empty
            else [],
            "not_advice": NOT_ADVICE,
        }
    if not enabled:
        return {
            "enabled": False,
            "connector": "ism_regional_fed",
            "sources": list(sources),
            "rows": [],
            "message": "ISM/Regional Fed scraper is off. Pass offline_csvs or enabled=True to fetch.",
            "not_advice": NOT_ADVICE,
        }
    endpoints = {
        "dallas_fed": "https://www.dallasfed.org/-/media/Documents/research/surveys/tmos/tmos_data.csv",
        "philly_fed": "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/mbos/historical-data/bos_history.csv",
        "ny_fed": "https://www.newyorkfed.org/medialibrary/media/survey/empire/data/Empire_State_Mfg_Survey_Historical.csv",
    }
    import requests

    http = session or requests
    fetched: dict[str, str] = {}
    errors: dict[str, str] = {}
    for src in sources:
        url = endpoints.get(src)
        if not url:
            continue
        try:
            resp = http.get(url, timeout=timeout)
            resp.raise_for_status()
            fetched[src] = resp.text
        except Exception as exc:
            errors[src] = str(exc)
    result = ism_pmi_regional_fed_scraper(offline_csvs=fetched, enabled=True) if fetched else {
        "enabled": True,
        "mode": "live",
        "sources": list(sources),
        "row_count": 0,
        "rows": [],
        "not_advice": NOT_ADVICE,
    }
    result["errors"] = errors
    return result


# ---------------------------------------------------------------------------
# 7. Credit Spread HY-OAS Connector
# ---------------------------------------------------------------------------


def classify_hy_oas_stress(oas_pct: float, stress_threshold: float = 5.0, elevated_threshold: float = 4.0) -> str:
    """Classify ICE BofA High-Yield OAS (%) into calm / elevated / credit_stress."""
    if oas_pct >= stress_threshold:
        return "credit_stress"
    if oas_pct >= elevated_threshold:
        return "elevated"
    return "calm"


def credit_spread_hy_oas_connector(
    observations: list[Mapping] | None = None,
    enabled: bool = False,
    session=None,
    timeout: float = 30.0,
) -> dict:
    """Fetch ICE BofA High-Yield OAS (BAMLH0A0HYM2) from FRED/ALFRED to detect credit stress early."""
    if observations is not None:
        rows = []
        for obs in observations:
            val = pd.to_numeric(obs.get("value"), errors="coerce")
            if pd.isna(val):
                continue
            rows.append({
                "date": str(obs.get("date")),
                "hy_oas_pct": float(val),
                "regime": classify_hy_oas_stress(float(val)),
            })
        latest = rows[-1] if rows else None
        return {
            "enabled": True,
            "series_id": HY_OAS_SERIES_ID,
            "row_count": len(rows),
            "latest": latest,
            "rows": rows,
            "not_advice": NOT_ADVICE,
        }
    if not enabled:
        return {
            "enabled": False,
            "connector": "credit_spread_hy_oas",
            "series_id": HY_OAS_SERIES_ID,
            "has_api_key": bool(os.environ.get("FRED_API_KEY", "").strip()),
            "message": "HY-OAS connector is off. Set FRED_API_KEY and pass enabled=True to fetch.",
            "not_advice": NOT_ADVICE,
        }
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise RuntimeError("FRED_API_KEY is not set in the environment.")
    import requests

    http = session or requests
    params = {
        "series_id": HY_OAS_SERIES_ID,
        "api_key": key,
        "file_type": "json",
    }
    resp = http.get(SPECS["credit_spread_hy_oas"]["url"], params=params, timeout=timeout)
    resp.raise_for_status()
    return credit_spread_hy_oas_connector(observations=resp.json().get("observations", []), enabled=True)


# ---------------------------------------------------------------------------
# 8. Master Chief Morning Digest Hook
# ---------------------------------------------------------------------------


def _first_present(payload: Mapping, *keys: str) -> object:
    for key in keys:
        value = payload.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return ""


def master_chief_morning_digest_hook(
    daily_payload: Mapping,
    out_path: Path | None = None,
    enabled: bool = False,
) -> dict:
    """Publish a compact JSON status card to Master Chief's addons/tsp-predictor panel."""
    card = {
        "schema": "master_chief_tsp_card_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        # The daily build writes data_as_of and fund; retain the original card aliases.
        "as_of": str(_first_present(daily_payload, "as_of", "data_as_of")),
        "signal_fund": str(_first_present(daily_payload, "signal_fund", "fund")).upper(),
        "stance": str(daily_payload.get("stance", "hold")),
        "remaining_ifts": daily_payload.get("remaining_ifts"),
        "cutoff_banner": daily_payload.get("cutoff_banner"),
        "disagreement": daily_payload.get("disagreement"),
        "dataset_sha256": daily_payload.get("dataset_sha256"),
        "not_advice": NOT_ADVICE,
    }
    if not enabled or out_path is None:
        return {
            "enabled": bool(enabled),
            "written": False,
            "path": str(out_path) if out_path else None,
            "card": card,
        }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return {
        "enabled": True,
        "written": True,
        "path": str(target),
        "card": card,
    }


# ---------------------------------------------------------------------------
# 9. Parquet Archive Exporter
# ---------------------------------------------------------------------------


def parquet_archive_exporter(
    frames: dict[str, object],
    out_dir: Path,
    version: str | None = None,
) -> dict:
    """Write versioned Parquet snapshots of features and backtest trades for DuckDB queries."""
    return export_parquet_archive(frames=frames, out_dir=Path(out_dir), version=version)


# ---------------------------------------------------------------------------
# 10. iCalendar IFT Cutoff Notifier (.ics)
# ---------------------------------------------------------------------------


def _default_calendar() -> TSPCalendar:
    from tsppredictor.data.snapshot import load_snapshot
    return TSPCalendar(load_snapshot().daily.index, project_years=5)

def icalendar_ift_cutoff_notifier(
    year: int,
    out_path: Path | None = None,
    calendar: TSPCalendar | None = None,
) -> dict:
    """Generate a local RFC 5545 .ics feed of TSP trading-month end dates and noon-ET cutoffs."""
    cal = calendar or _default_calendar()
    # is_business_day() is False beyond the calendar's finite projection, so make sure
    # coverage reaches the January after the requested year before scanning for reset days.
    cal.next_business_day(date(int(year) + 1, 1, 31))
    # is_business_day() is also False before the first observed share-price date, so a
    # backward month-end search for a year that starts before coverage would never stop.
    if date(int(year), 1, 1) < cal.first:
        raise ValueError(
            f"Year {int(year)} starts before the TSP calendar's first observed date "
            f"{cal.first.isoformat()}; choose {cal.first.year + 1} or later."
        )
    events = []
    dtstamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for month in range(1, 13):
        if month == 12:
            cursor = date(year, 12, 31)
        else:
            cursor = date(year, month + 1, 1) - timedelta(days=1)
        while not cal.is_business_day(cursor):
            if cursor <= cal.first:
                raise ValueError(
                    f"No TSP business day found for {year}-{month:02d} on or after "
                    f"{cal.first.isoformat()}."
                )
            cursor -= timedelta(days=1)
        reset = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        while not cal.is_business_day(reset):
            reset += timedelta(days=1)
        cutoff_dt = datetime(cursor.year, cursor.month, cursor.day, 12, 0, tzinfo=ET)
        start_utc = (cutoff_dt - timedelta(hours=1)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        end_utc = cutoff_dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        uid = f"tsp-ift-cutoff-{cursor.isoformat()}@tsppredictor.local"
        events.append({
            "month": f"{year}-{month:02d}",
            "last_business_day": cursor.isoformat(),
            "cutoff_et": cutoff_dt.isoformat(),
            "next_reset_day": reset.isoformat(),
            "uid": uid,
            "dtstart": start_utc,
            "dtend": end_utc,
        })

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//TSP Predictor//IFT Cutoff Notifier//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:TSP IFT Cutoffs {year}",
    ]
    for ev in events:
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:{ev['uid']}",
            f"DTSTAMP:{dtstamp}",
            f"DTSTART:{ev['dtstart']}",
            f"DTEND:{ev['dtend']}",
            f"SUMMARY:TSP Month-End IFT Noon ET Cutoff ({ev['month']})",
            f"DESCRIPTION:Final TSP business day of {ev['month']} ({ev['last_business_day']}). "
            f"Requests before 12:00 ET post today; IFT counter resets {ev['next_reset_day']}. Educational only.",
            "END:VEVENT",
        ])
    lines.append("END:VCALENDAR")
    ics_text = "\r\n".join(lines) + "\r\n"
    written_path = None
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(ics_text, encoding="utf-8")
        written_path = str(target)
    return {
        "year": int(year),
        "event_count": len(events),
        "events": events,
        "ics_content": ics_text,
        "path": written_path,
        "not_advice": NOT_ADVICE,
    }
