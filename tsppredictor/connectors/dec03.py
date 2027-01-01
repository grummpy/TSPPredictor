"""Dec 3 connectors: context-only data sources and one local render plugin. Every one is off unless called with
enabled=True, keys come from the environment only, and outside data is labelled as outside evidence."""
from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Mapping
from datetime import date

SPECS: dict[str, dict] = {
    "gpr_index": {"name": "Geopolitical Risk Index (Caldara-Iacoviello)", "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls", "mode": "read"},
    "cboe_vix_term": {"name": "CBOE VIX Term Structure", "urls": {"VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
                                                                   "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv"}, "mode": "read"},
    "french_international": {"name": "Ken French Developed ex US Factors", "url": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Developed_ex_US_3_Factors_CSV.zip", "mode": "read"},
    "stooq": {"name": "Stooq Price CSV", "url": "https://stooq.com/q/d/l/", "mode": "read", "label": "outside evidence"},
    "gdpnow": {"name": "Atlanta Fed GDPNow", "url": "https://www.atlantafed.org/cqer/research/gdpnow", "mode": "read"},
    "cleveland_nowcast": {"name": "Cleveland Fed Inflation Nowcast", "url": "https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting", "mode": "read"},
    "philly_spf": {"name": "Philadelphia Fed SPF", "url": "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters", "mode": "read", "label": "outside view"},
    "oecd_cli": {"name": "OECD Composite Leading Indicators", "url": "https://sdmx.oecd.org/public/rest/data/", "mode": "read"},
    "quarto_render": {"name": "Quarto Render", "mode": "local", "binary": "quarto"},
    "opm_pay_calendar": {"name": "OPM Pay Calendar", "url": "https://www.opm.gov/policy-data-oversight/pay-leave/pay-administration/fact-sheets/", "mode": "read"},
}

STOOQ_SYMBOL = re.compile(r"^[a-z0-9^.\-]{1,15}$")


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token") for k in params):
        raise ValueError("keys come from the environment only")
    if cid == "stooq" and not STOOQ_SYMBOL.match(str(params.get("s", ""))):
        raise ValueError("stooq needs a symbol like ^spx or agg.us")
    if cid == "quarto_render" and params.get("format") not in ("pdf", "html"):
        raise ValueError("quarto_render format must be pdf or html")
    if fetch is None:
        raise ValueError(f"{cid} needs a fetch function (none is built in)")
    data = fetch({"url": spec.get("url"), "urls": spec.get("urls"), "params": params})
    return {"connector": cid, "ran": True, "label": spec.get("label", "context only"), "data": data}


def parse_cboe_csv(text: str) -> dict[str, float]:
    """CBOE history CSV (DATE,OPEN,HIGH,LOW,CLOSE) to {iso date: close}."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        d = row.get("DATE") or row.get("Date")
        close = row.get("CLOSE") or row.get("Close")
        if not d or not close:
            continue
        m, dd, y = d.split("/") if "/" in d else (None, None, None)
        iso = f"{y}-{int(m):02d}-{int(dd):02d}" if y else d
        out[iso] = float(close)
    return out


def term_structure_flag(vix9d: float, vix: float, vix3m: float) -> str:
    """Contango when the curve slopes up (VIX9D <= VIX <= VIX3M), backwardation when VIX > VIX3M."""
    if vix > vix3m:
        return "backwardation"
    if vix9d <= vix <= vix3m:
        return "contango"
    return "mixed"


def parse_stooq_csv(text: str) -> dict[str, float]:
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row.get("Date") and row.get("Close") not in (None, "", "N/D"):
            out[row["Date"]] = float(row["Close"])
    return out


def pay_dates_biweekly(anchor: date, through: date) -> list[date]:
    """Federal biweekly paydays from one known payday (OPM publishes the anchor each year)."""
    from datetime import timedelta

    out, d = [], anchor
    while d <= through:
        out.append(d)
        d += timedelta(days=14)
    return out


def dated_feature(value: float, released: date, as_of: date) -> dict | None:
    """GDPNow / nowcast values only count once released (no look-ahead)."""
    return {"value": value, "released": released.isoformat()} if released <= as_of else None
