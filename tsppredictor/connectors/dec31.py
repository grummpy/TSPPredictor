"""Dec 31, 2026 Daily Idea Pack — TSP Predictor Connectors (Items 31-40).

Every connector supports offline mode (local file/text/payload/snapshot) and requires
no paid API keys to pass tests. Network fetches stay OFF unless enabled=True.
API keys are read strictly from environment variables and never persisted.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.calendar import TSPCalendar
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.dec31_pack import (
    FUNDS,
    _clean_prices,
    _operational_ift_reference,
    _parse_date,
    count_trials,
    explain_signal_change,
    list_stale_series,
    next_ift_window,
)

CONNECTOR_SPECS: dict[str, dict[str, Any]] = {
    "alfred_vintage": {"item": 31, "name": "ALFRED Vintage Data Reader", "env_key": "FRED_API_KEY", "offline": True},
    "stooq_csv": {"item": 32, "name": "Stooq Index CSV Reader", "env_key": None, "offline": True},
    "nasdaq_data_link": {"item": 33, "name": "Nasdaq Data Link Adapter", "env_key": "NASDAQ_DATA_LINK_API_KEY", "offline": True},
    "fomc_statements": {"item": 34, "name": "FOMC Statement Fetcher", "env_key": None, "offline": True},
    "treasury_yield_xml": {"item": 35, "name": "Treasury Yield Curve Daily XML Reader", "env_key": None, "offline": True},
    "ice_bofa_fred": {"item": 36, "name": "ICE BofA Index Series via FRED", "env_key": "FRED_API_KEY", "offline": True},
    "msci_eafe_proxy": {"item": 37, "name": "MSCI EAFE ETF Proxy Reader", "env_key": None, "offline": True},
    "sec_edgar_earnings": {"item": 38, "name": "SEC EDGAR Earnings Calendar", "env_key": "SEC_EDGAR_USER_AGENT", "offline": True},
    "google_sheets_bridge": {"item": 39, "name": "Google Sheets Export Bridge", "env_key": "GOOGLE_SHEETS_ACCESS_TOKEN", "offline": True},
    "decker_hud_feed": {"item": 40, "name": "Decker HUD Signal Card Feed", "env_key": None, "offline": True},
}


def _http_get_text(url: str, *, headers: Mapping[str, str] | None = None, timeout: int = 15) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Only HTTPS URLs are permitted for live connectors: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "TSPPredictor/0.1 (educational)", **dict(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read().decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Item 31: ALFRED Vintage Data Reader
# ---------------------------------------------------------------------------
def read_alfred_vintage(
    series_id: str,
    as_of: str | date,
    *,
    cache_path: Path | None = None,
    observations: Sequence[Mapping[str, object]] | None = None,
    enabled: bool = False,
) -> pd.DataFrame:
    """Read point-in-time ALFRED vintage macro observations known on or before as_of (zero lookahead)."""
    as_of_d = _parse_date(as_of)
    rows: list[Mapping[str, object]] = []

    if observations is not None:
        rows = list(observations)
    elif cache_path is not None and cache_path.exists():
        if cache_path.suffix.lower() == ".json":
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            rows = list(raw.get("observations", raw) if isinstance(raw, dict) else raw)
        else:
            with cache_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
    elif enabled:
        key = os.environ.get("FRED_API_KEY", "").strip()
        if key:
            params = urllib.parse.urlencode(
                {
                    "series_id": series_id,
                    "api_key": key,
                    "file_type": "json",
                    "realtime_start": "1776-07-04",
                    "realtime_end": as_of_d.isoformat(),
                }
            )
            payload = json.loads(_http_get_text(f"https://api.stlouisfed.org/fred/series/observations?{params}"))
            rows = list(payload.get("observations", []))

    # Strictly filter to revisions known on or before as_of_d, taking the latest known revision per date.
    best_by_date: dict[str, tuple[date, float, str]] = {}
    for item in rows:
        val_raw = item.get("value")
        if val_raw in (None, "", "."):
            continue
        try:
            val = float(val_raw)  # type: ignore[arg-type]
            obs_d = _parse_date(str(item["date"]))
            vintage_raw = item.get("realtime_start", item.get("first_published"))
            if vintage_raw in (None, "", "."):
                # No publication/vintage timestamp: availability is unknown, so never treat it as point-in-time.
                continue
            rt_start = _parse_date(str(vintage_raw))
        except (KeyError, ValueError, TypeError):
            continue
        if rt_start > as_of_d or obs_d > as_of_d:
            continue
        key_d = obs_d.isoformat()
        prev = best_by_date.get(key_d)
        if prev is None or rt_start >= prev[0]:
            best_by_date[key_d] = (rt_start, val, rt_start.isoformat())

    out = [
        {"date": d, "value": v, "realtime_start": rt, "series_id": series_id, "as_of": as_of_d.isoformat()}
        for d, (_, v, rt) in sorted(best_by_date.items())
    ]
    return pd.DataFrame(out, columns=["date", "value", "realtime_start", "series_id", "as_of"])


# ---------------------------------------------------------------------------
# Item 32: Stooq Index CSV Reader
# ---------------------------------------------------------------------------
def read_stooq_csv(
    symbol: str,
    *,
    local_path: Path | None = None,
    csv_text: str | None = None,
    enabled: bool = False,
) -> pd.DataFrame:
    """Read Stooq daily index CSV (offline file/text by default; live fetch only when enabled=True)."""
    sym = symbol.strip().lower()
    if not sym:
        raise ValueError("Stooq symbol must be non-empty.")
    text: str | None = csv_text
    if text is None and local_path is not None and local_path.exists():
        text = local_path.read_text(encoding="utf-8")
    elif text is None and enabled:
        text = _http_get_text(f"https://stooq.com/q/d/l/?s={urllib.parse.quote(sym)}&i=d")
    if not text:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "symbol"])

    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    for r in reader:
        norm = {k.strip().lower(): (v.strip() if v is not None else '') for k, v in r.items() if k}
        d_raw = norm.get("date", "")
        if not d_raw:
            continue
        try:
            d_iso = _parse_date(d_raw).isoformat()
            close_v = float(norm["close"])
        except (KeyError, ValueError):
            continue
        rows.append(
            {
                "date": d_iso,
                "open": float(norm["open"]) if norm.get("open") else None,
                "high": float(norm["high"]) if norm.get("high") else None,
                "low": float(norm["low"]) if norm.get("low") else None,
                "close": close_v,
                "volume": float(norm["volume"]) if norm.get("volume") else None,
                "symbol": sym,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "symbol"])
    return df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Item 33: Nasdaq Data Link Adapter
# ---------------------------------------------------------------------------
def read_nasdaq_data_link(
    dataset: str,
    *,
    local_path: Path | None = None,
    payload: Mapping[str, object] | None = None,
    enabled: bool = False,
) -> dict[str, Any]:
    """Optional keyed Nasdaq Data Link v3 adapter. Offline-safe and requires no key for local payloads."""
    ds = dataset.strip()
    if not ds or "/" not in ds:
        raise ValueError("dataset must be in DATABASE/CODE format (e.g. 'FRED/GDP').")

    raw: Mapping[str, object] | None = payload
    source = "offline_disabled"
    if raw is not None:
        source = "offline_payload"
    elif local_path is not None and local_path.exists():
        raw = json.loads(local_path.read_text(encoding="utf-8"))
        source = "offline_file"
    elif enabled:
        key = os.environ.get("NASDAQ_DATA_LINK_API_KEY", "").strip()
        if not key:
            return {
                "dataset": ds,
                "status": "disabled_missing_key",
                "source": "offline_missing_key",
                "rows": [],
                "note": "Set NASDAQ_DATA_LINK_API_KEY in the environment to enable live fetches.",
            }
        url = f"https://data.nasdaq.com/api/v3/datasets/{urllib.parse.quote(ds)}.json?api_key={urllib.parse.quote(key)}"
        raw = json.loads(_http_get_text(url))
        source = "live_api"

    if raw is None:
        return {"dataset": ds, "status": "offline", "source": source, "rows": []}

    ds_obj = raw.get("dataset", raw)
    if not isinstance(ds_obj, Mapping):
        raise ValueError("Invalid Nasdaq Data Link payload structure.")
    cols = [str(c) for c in ds_obj.get("column_names", [])]
    data_rows = list(ds_obj.get("data", []))
    records = [dict(zip(cols, row)) for row in data_rows]
    records.sort(key=lambda r: str(r.get("Date", r.get("date", ""))))
    return {
        "dataset": ds,
        "status": "ok",
        "source": source,
        "columns": cols,
        "row_count": len(records),
        "rows": records,
    }


# ---------------------------------------------------------------------------
# Item 34: FOMC Statement Fetcher
# ---------------------------------------------------------------------------
_HAWKISH_WORDS = frozenset({"inflation", "tightening", "hike", "elevated", "restrictive", "increase", "higher"})
_DOVISH_WORDS = frozenset({"cut", "easing", "accommodative", "slowing", "support", "lower", "recession"})


class _FomcHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_a = False
        self._href = ''
        self._text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._in_a = True
            self._href = dict(attrs).get('href') or ''
            self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._in_a:
            self.links.append((self._href, "".join(self._text_parts).strip()))
            self._in_a = False


def _score_statement_tone(text: str) -> tuple[int, int]:
    tokens = re.findall(r"[a-z]+", text.lower())
    hawk = sum(1 for t in tokens if t in _HAWKISH_WORDS)
    dove = sum(1 for t in tokens if t in _DOVISH_WORDS)
    return hawk, dove


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def text(self) -> str:
        return " ".join(self._parts)


def _extract_html_body_text(raw_html: str) -> str:
    ext = _HtmlTextExtractor()
    ext.feed(raw_html)
    return ext.text()


def fetch_fomc_statements(
    *,
    local_path: Path | None = None,
    html_text: str | None = None,
    statement_bodies: Mapping[str, str] | None = None,
    enabled: bool = False,
) -> list[dict[str, Any]]:
    """Parse FOMC statement dates and score actual statement bodies (offline HTML/JSON by default)."""
    if local_path is not None and local_path.exists():
        if local_path.suffix.lower() == ".json":
            raw = json.loads(local_path.read_text(encoding="utf-8"))
            out: list[dict[str, Any]] = []
            for item in raw:
                txt = str(item.get("text", "")).strip()
                has_body = bool(txt)
                hawk, dove = _score_statement_tone(txt) if has_body else (None, None)
                out.append(
                    {
                        "date": _parse_date(str(item["date"])).isoformat(),
                        "title": str(item.get("title", "FOMC Statement")),
                        "url": str(item.get("url", "")),
                        "text": txt or None,
                        "body_fetched": has_body,
                        "word_count": len(txt.split()) if has_body else 0,
                        "hawkish_score": hawk,
                        "dovish_score": dove,
                    }
                )
            return sorted(out, key=lambda r: r["date"])
        html_text = local_path.read_text(encoding="utf-8")
    elif html_text is None and enabled:
        html_text = _http_get_text("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")

    if not html_text:
        return []

    parser = _FomcHtmlParser()
    parser.feed(html_text)
    date_re = re.compile(r"(20\d{2})(\d{2})(\d{2})")
    seen: set[str] = set()
    bodies_map = dict(statement_bodies or {})
    statements: list[dict[str, Any]] = []
    for href, label in parser.links:
        if "monetary" not in href.lower() and "statement" not in label.lower():
            continue
        m = date_re.search(href)
        if not m:
            continue
        iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if iso in seen:
            continue
        seen.add(iso)
        full_url = urllib.parse.urljoin("https://www.federalreserve.gov", href)
        body_text: str | None = None
        if iso in bodies_map:
            body_text = _extract_html_body_text(bodies_map[iso]) if "<" in bodies_map[iso] else bodies_map[iso].strip()
        elif full_url in bodies_map:
            body_text = _extract_html_body_text(bodies_map[full_url]) if "<" in bodies_map[full_url] else bodies_map[full_url].strip()
        elif enabled:
            body_text = _extract_html_body_text(_http_get_text(full_url))

        has_body = bool(body_text)
        hawk, dove = _score_statement_tone(body_text) if body_text else (None, None)
        statements.append(
            {
                "date": iso,
                "title": label or "FOMC Statement",
                "url": full_url,
                "text": body_text,
                "body_fetched": has_body,
                "word_count": len(body_text.split()) if body_text else 0,
                "hawkish_score": hawk,
                "dovish_score": dove,
            }
        )
    return sorted(statements, key=lambda r: r["date"])


# ---------------------------------------------------------------------------
# Item 35: Treasury Yield Curve Daily XML Reader
# ---------------------------------------------------------------------------
def read_treasury_yield_curve_xml(
    *,
    local_path: Path | None = None,
    xml_text: str | None = None,
    year: int | None = None,
    fallback_snapshot: bool = False,
    enabled: bool = False,
) -> pd.DataFrame:
    """Parse official U.S. Treasury daily par yield curve XML for F/G Fund context."""
    text = xml_text
    if text is None and local_path is not None and local_path.exists():
        text = local_path.read_text(encoding="utf-8")
    elif text is None and enabled:
        yr = year or date.today().year
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value={yr}"
        )
        text = _http_get_text(url)

    if not text:
        if fallback_snapshot:
            h15 = load_snapshot().h15.copy()
            fb = pd.DataFrame({"date": h15["date"]})
            for src, dst in (
                ("ust_3m", "bc_3month"),
                ("ust_2y", "bc_2year"),
                ("ust_10y", "bc_10year"),
                ("spread_10y_2y", "slope_10y_2y"),
                ("spread_10y_3m", "slope_10y_3m"),
            ):
                fb[dst] = pd.to_numeric(h15[src], errors="coerce") if src in h15.columns else float('nan')
            fb["bc_30year"] = float('nan')  # H.15 snapshot has no 30-year yield
            fb = fb[["date", "bc_3month", "bc_2year", "bc_10year", "bc_30year", "slope_10y_2y", "slope_10y_3m"]]
            return fb.dropna(subset=["date"]).reset_index(drop=True)
        return pd.DataFrame(columns=["date", "bc_3month", "bc_2year", "bc_10year", "bc_30year", "slope_10y_2y", "slope_10y_3m"])

    root = ET.fromstring(text)
    rows: list[dict[str, Any]] = []
    for props in root.iter():
        if not props.tag.endswith("properties"):
            continue
        rec: dict[str, Any] = {}
        for child in props:
            local = child.tag.split("}")[-1].lower()
            val = (child.text or '').strip()
            if not val:
                continue
            if local == "new_date":
                rec["date"] = _parse_date(val).isoformat()
            elif local.startswith("bc_"):
                try:
                    rec[local] = float(val)
                except ValueError:
                    continue
        if "date" in rec:
            y10 = rec.get("bc_10year")
            y2 = rec.get("bc_2year")
            y3m = rec.get("bc_3month")
            rec["slope_10y_2y"] = round(y10 - y2, 4) if (y10 is not None and y2 is not None) else None
            rec["slope_10y_3m"] = round(y10 - y3m, 4) if (y10 is not None and y3m is not None) else None
            rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "bc_3month", "bc_2year", "bc_10year", "bc_30year", "slope_10y_2y", "slope_10y_3m"])
    return df.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Item 36: ICE BofA Index Series via FRED
# ---------------------------------------------------------------------------
ICE_BOFA_FRED_SERIES: dict[str, str] = {
    "BAMLH0A0HYM2": "ICE BofA US High Yield Index Option-Adjusted Spread",
    "BAMLC0A0CM": "ICE BofA US Corporate Index Option-Adjusted Spread",
    "BAMLCC0A1AAATRIV": "ICE BofA AAA US Corporate Index Total Return",
}


def read_ice_bofa_fred_series(
    series_id: str = "BAMLH0A0HYM2",
    *,
    local_path: Path | None = None,
    csv_text: str | None = None,
    enabled: bool = False,
) -> pd.DataFrame:
    """Read ICE BofA bond index proxy series via FRED CSV (offline-first, F Fund modelling context)."""
    sid = series_id.strip().upper()
    if not sid:
        raise ValueError("series_id must be non-empty.")
    text = csv_text
    if text is None and local_path is not None and local_path.exists():
        text = local_path.read_text(encoding="utf-8")
    elif text is None and enabled:
        text = _http_get_text(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(sid)}")
    if not text:
        return pd.DataFrame(columns=["date", "value", "series_id", "description", "label"])

    rows: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(text.strip()))
    _ = next(reader, None)
    desc = ICE_BOFA_FRED_SERIES.get(sid, f'FRED series {sid}')
    for r in reader:
        if len(r) < 2 or r[1].strip() in ("", "."):
            continue
        try:
            d_iso = _parse_date(r[0].strip()).isoformat()
            val = float(r[1].strip())
        except ValueError:
            continue
        rows.append(
            {
                "date": d_iso,
                "value": val,
                "series_id": sid,
                "description": desc,
                "label": "outside proxy (F Fund context)",
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "value", "series_id", "description", "label"])
    return df.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Item 37: MSCI EAFE ETF Proxy Reader
# ---------------------------------------------------------------------------
def read_msci_eafe_proxy(
    symbol: str = "EFA",
    *,
    local_path: Path | None = None,
    csv_text: str | None = None,
    enabled: bool = False,
) -> pd.DataFrame:
    """Read daily ETF proxy prices (e.g. EFA/IEFA) for MSCI EAFE / I Fund context."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("ETF proxy symbol must be non-empty.")
    text = csv_text
    if text is None and local_path is not None and local_path.exists():
        text = local_path.read_text(encoding="utf-8")
    elif text is None and enabled:
        text = _http_get_text(f"https://stooq.com/q/d/l/?s={urllib.parse.quote(sym.lower())}.us&i=d")
    if not text:
        return pd.DataFrame(columns=["date", "close", "daily_return", "symbol", "label"])

    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    for r in reader:
        norm = {k.strip().lower(): (v.strip() if v is not None else '') for k, v in r.items() if k}
        d_raw = norm.get("date", "")
        price_raw = norm.get("adj close") or norm.get("close") or ""
        if not d_raw or not price_raw:
            continue
        try:
            d_iso = _parse_date(d_raw).isoformat()
            px = float(price_raw)
        except ValueError:
            continue
        rows.append({"date": d_iso, "close": px, "symbol": sym, "label": "outside proxy (I Fund context)"})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "close", "daily_return", "symbol", "label"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df["daily_return"] = df["close"].pct_change().round(6)
    return df[["date", "close", "daily_return", "symbol", "label"]]


# ---------------------------------------------------------------------------
# Item 38: SEC EDGAR Earnings Calendar
# ---------------------------------------------------------------------------
def read_sec_edgar_earnings_calendar(
    *,
    local_path: Path | None = None,
    payload: Mapping[str, object] | None = None,
    cik: str | None = None,
    window_days: int = 5,
    enabled: bool = False,
) -> dict[str, Any]:
    """Compute earnings-season filing density (10-Q/10-K/8-K) from SEC EDGAR JSON as a C/S volatility input."""
    if window_days < 1:
        raise ValueError("window_days must be at least 1.")

    raw: Mapping[str, object] | None = payload
    source = "offline_disabled"
    if raw is not None:
        source = "offline_payload"
    elif local_path is not None and local_path.exists():
        raw = json.loads(local_path.read_text(encoding="utf-8"))
        source = "offline_file"
    elif enabled and cik:
        ua = os.environ.get("SEC_EDGAR_USER_AGENT", "TSPPredictor educational@local.invalid").strip()
        cik_pad = re.sub(r"\D", "", cik).zfill(10)
        url = f"https://data.sec.gov/submissions/CIK{cik_pad}.json"
        raw = json.loads(_http_get_text(url, headers={"User-Agent": ua}))
        source = "live_sec_edgar"

    if raw is None:
        return {"status": "offline", "source": source, "total_filings": 0, "daily_density": [], "peak_density": 0}

    filings = raw.get("filings", raw)
    recent = filings.get("recent", filings) if isinstance(filings, Mapping) else {}
    forms = list(recent.get("form", [])) if isinstance(recent, Mapping) else []
    dates = list(recent.get("filingDate", [])) if isinstance(recent, Mapping) else []

    target_forms = {"10-Q", "10-K", "8-K"}
    counts: dict[str, int] = {}
    for form, fdate in zip(forms, dates):
        if str(form).strip().upper() in target_forms and str(fdate).strip():
            try:
                iso = _parse_date(str(fdate)).isoformat()
            except ValueError:
                continue
            counts[iso] = counts.get(iso, 0) + 1

    if not counts:
        return {"status": "ok", "source": source, "total_filings": 0, "daily_density": [], "peak_density": 0}

    s = pd.Series(counts, dtype=int).sort_index()
    s.index = pd.to_datetime(s.index)
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s_full = s.reindex(full_idx, fill_value=0)
    rolling = s_full.rolling(window_days, min_periods=1).sum().astype(int)
    daily_rows = [
        {"date": d.date().isoformat(), "filings": int(s_full.loc[d]), "rolling_density": int(rolling.loc[d])}
        for d in full_idx
        if int(s_full.loc[d]) > 0 or int(rolling.loc[d]) > 0
    ]
    return {
        "status": "ok",
        "source": source,
        "window_days": window_days,
        "total_filings": int(s_full.sum()),
        "peak_density": int(rolling.max()),
        "daily_density": daily_rows,
    }


# ---------------------------------------------------------------------------
# Item 39: Google Sheets Export Bridge
# ---------------------------------------------------------------------------
def build_google_sheets_payload(
    signals: Sequence[Mapping[str, object]],
    *,
    sheet_name: str = "TSP Daily Signals",
) -> dict[str, Any]:
    """Format daily TSP signals into a Google Sheets API v4 ValueRange payload."""
    headers = ["date", "fund", "signal", "delta", "top_driver", "not_advice"]
    values: list[list[Any]] = [headers]
    for row in signals:
        values.append(
            [
                str(row.get("date", "")),
                str(row.get("fund", "")),
                row.get("signal", ""),
                row.get("delta", ""),
                str(row.get("top_driver", "")),
                NOT_ADVICE,
            ]
        )
    return {
        "range": f"'{sheet_name}'!A1",
        "majorDimension": "ROWS",
        "values": values,
    }


def export_google_sheets_bridge(
    signals: Sequence[Mapping[str, object]],
    *,
    spreadsheet_id: str | None = None,
    sheet_name: str = "TSP Daily Signals",
    output_path: Path | None = None,
    enabled: bool = False,
) -> dict[str, Any]:
    """Stage or push daily TSP signals to a private Google Sheet (offline-staged by default)."""
    payload = build_google_sheets_payload(signals, sheet_name=sheet_name)
    staged_file: str | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        staged_file = str(output_path)

    if not enabled:
        return {
            "status": "offline_staged",
            "sent": False,
            "rows_count": len(payload["values"]) - 1,
            "staged_path": staged_file,
            "payload": payload,
        }

    token = os.environ.get("GOOGLE_SHEETS_ACCESS_TOKEN", "").strip()
    if not token or not spreadsheet_id:
        return {
            "status": "disabled_missing_credentials",
            "sent": False,
            "rows_count": len(payload["values"]) - 1,
            "staged_path": staged_file,
            "note": "Provide spreadsheet_id and GOOGLE_SHEETS_ACCESS_TOKEN in env to push live.",
        }

    range_q = urllib.parse.quote(payload['range'], safe='')
    url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{urllib.parse.quote(spreadsheet_id)}/"
        f"values/{range_q}?valueInputOption=USER_ENTERED"
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="PUT",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
        api_resp = json.loads(resp.read().decode("utf-8", errors="replace"))
    return {
        "status": "pushed",
        "sent": True,
        "rows_count": len(payload["values"]) - 1,
        "staged_path": staged_file,
        "api_response": api_resp,
    }


# ---------------------------------------------------------------------------
# Item 40: Decker HUD Signal Card Feed
# ---------------------------------------------------------------------------
def build_decker_hud_signal_card(
    *,
    prices: pd.DataFrame | None = None,
    as_of: date | None = None,
    study_id: str = "daily-signal",
    registry_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build a local JSON signal card feed for Decker HUD (offline, zero lookahead beyond as_of)."""
    df = _clean_prices(prices)
    if as_of is not None:
        df = df.loc[: pd.Timestamp(_parse_date(as_of))]
    if len(df) < 25:
        raise ValueError("Need at least 25 trading days to build Decker HUD signal card.")

    end_d = df.index[-1].date()
    prev_d = df.index[-6].date()
    expl = explain_signal_change(prev_d, end_d, prices=df)
    scores = {f: expl['funds'][f]['signal_b'] for f in FUNDS}
    top_fund = max(scores.items(), key=lambda kv: kv[1])[0]
    ref_date = _parse_date(as_of) if as_of is not None else date.today()
    stale = list_stale_series(30, as_of=ref_date)
    ift = next_ift_window(_operational_ift_reference(as_of), cal=TSPCalendar(df.index))
    trials = count_trials(study_id, registry_path=registry_path)

    card = {
        "schema": "decker-hud.tsp-signal-card.v1",
        "as_of": end_d.isoformat(),
        "reference_date": ref_date.isoformat(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "top_fund": top_fund,
        "fund_scores": scores,
        "signal_change": {
            "from_date": prev_d.isoformat(),
            "to_date": end_d.isoformat(),
            "top_fund_delta": expl["funds"][top_fund]["signal_delta"],
            "top_driver": expl["funds"][top_fund]["top_driver"],
        },
        "stale_series_count": len(stale),
        "next_ift_window": {
            "date": ift["next_unrestricted_date"],
            "cutoff_et": ift["cutoff_et"],
            "projected": ift["projected"],
        },
        "trial_count": trials,
        "local_only": True,
        "not_advice": NOT_ADVICE,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(json.dumps(card, indent=2), encoding="utf-8")
        tmp.replace(output_path)
    return card
