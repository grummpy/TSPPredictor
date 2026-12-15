"""Dec 15, 2026 connectors (TSP Predictor section of the daily idea pack).

Context data only, never a model input or a trading signal. Every network connector is off unless called with
enabled=True, none needs a key, each good pull is cached under data/cache/connectors/, and a failed pull falls
back to the last good copy marked stale.

* nyfed_wei: New York Fed Weekly Economic Index (weekly), read from the FRED mirror of the NY Fed series WEI.
* kc_lmci: Kansas City Fed Labor Market Conditions Indicators (monthly momentum and level of activity), FRED mirror.
* richmond_mfg: Richmond Fed Manufacturing Survey historical workbook (.xlsx, monthly).
* ofr_fsi: Office of Financial Research Financial Stress Index (daily CSV).
* philly_ads: Philadelphia Fed Aruoba-Diebold-Scotti Business Conditions Index (.xlsx, daily).
* ecb_rates: European Central Bank key policy rates (main refinancing, deposit facility, marginal lending), Data Portal CSV.
* dts_cash: Daily Treasury Statement, Treasury General Account closing cash balance (Fiscal Data API).
* aaii_import: offline. Reads the AAII sentiment table that YOU downloaded (AAII's file is member-only, so nothing is
  fetched); every row is validated and bad rows are listed, never repaired.

Parsers are pure functions tested on real samples saved under tests/fixtures/.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

from tsppredictor.connectors.dec07_09 import _cache_file, _http_get

CONTEXT = "context only, never a model input or a signal"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SPECS: dict[str, dict] = {
    "nyfed_wei": {"name": "NY Fed Weekly Economic Index (via FRED)", "mode": "fredcsv", "series": ["WEI"], "url": FRED_CSV,
                  "label": "weekly activity gauge, " + CONTEXT},
    "kc_lmci": {"name": "Kansas City Fed Labor Market Conditions (via FRED)", "mode": "fredcsv", "series": ["FRBKCLMCIM", "FRBKCLMCILA"],
                "url": FRED_CSV, "label": "labor momentum and activity level, " + CONTEXT},
    "richmond_mfg": {"name": "Richmond Fed Manufacturing Survey", "mode": "xlsx",
                     "url": "https://www.richmondfed.org/-/media/RichmondFedOrg/region_communities/regional_data_analysis/regional_economy/surveys_of_business_conditions/manufacturing/data/mfg_historicaldata.xlsx",
                     "label": "regional factory activity, " + CONTEXT},
    "ofr_fsi": {"name": "OFR Financial Stress Index", "mode": "csv", "url": "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv",
                "label": "financial stress gauge, " + CONTEXT},
    "philly_ads": {"name": "Philadelphia Fed ADS Business Conditions Index", "mode": "xlsx",
                   "url": "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/ads/ads_index_most_current_vintage.xlsx",
                   "label": "business conditions, " + CONTEXT},
    "ecb_rates": {"name": "ECB key policy rates", "mode": "ecb", "url": "https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.MRR_FR+DFR+MLFR.LEV",
                  "label": "I Fund context (euro-area rates), " + CONTEXT},
    "dts_cash": {"name": "Daily Treasury Statement cash balance", "mode": "fiscaldata",
                 "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance",
                 "label": "Treasury cash and liquidity, " + CONTEXT},
}
TGA_CLOSING = "Treasury General Account (TGA) Closing Balance"
ECB_NAMES = {"MRR_FR": "main_refinancing", "DFR": "deposit_facility", "MLFR": "marginal_lending"}


def _num(v):
    if v is None:
        return None
    s = str(v).strip().replace(",", "")
    if s in ("", ".", "null", "NA", "N/A", "#N/A", "nan"):
        return None
    return float(s)


# ---------------------------------------------------------------- tiny .xlsx reader (stdlib only)
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_index(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_rows(raw: bytes) -> list[list]:
    """First worksheet of an .xlsx as a list of rows (strings and floats, None for blanks). Formulas are not evaluated."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("not an .xlsx file") from exc
    names = z.namelist()
    if "xl/worksheets/sheet1.xml" not in names:
        raise ValueError("no first worksheet in the workbook")
    tag_t = "{{{}}}t".format(_NS["m"])
    shared = []
    if "xl/sharedStrings.xml" in names:
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(tag_t)))
    sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    out = []
    for row in sheet.find("m:sheetData", _NS).findall("m:row", _NS):
        cells: dict[int, object] = {}
        for c in row.findall("m:c", _NS):
            kind, v = c.get("t"), c.find("m:v", _NS)
            if kind == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(tag_t))
            elif v is None or v.text is None:
                continue
            elif kind == "s":
                val = shared[int(v.text)]
            elif kind in ("str", "e"):
                val = v.text
            else:
                val = float(v.text)
            cells[_col_index(c.get("r"))] = val
        if cells:
            out.append([cells.get(i) for i in range(max(cells) + 1)])
    return out


def excel_date(serial: float) -> str:
    """Excel 1900 date system serial number to an ISO date."""
    return (date(1899, 12, 30) + timedelta(days=int(serial))).isoformat()


# ---------------------------------------------------------------- parsers
def parse_fred_csv(text: str) -> list[dict]:
    """FRED graph CSV (observation_date plus one or more series columns) as long rows, blanks ('.') kept as None."""
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2 or rows[0][0].strip().lower() not in ("observation_date", "date") or len(rows[0]) < 2:
        raise ValueError("not a FRED graph CSV (expected an observation_date header and a series column)")
    head = [h.strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        for i in range(1, len(head)):
            out.append({"series": head[i], "date": r[0].strip(), "value": _num(r[i]) if i < len(r) else None})
    return out


def parse_ofr_fsi(text: str) -> list[dict]:
    """OFR FSI CSV: Date, OFR FSI, five category contributions, three regional contributions."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    if not rows or "OFR FSI" not in rows[0] or "Date" not in rows[0]:
        raise ValueError("not an OFR FSI file (expected Date and OFR FSI columns)")
    out = []
    for r in rows:
        if not (r.get("Date") or "").strip():
            continue
        out.append({"date": r["Date"], "fsi": _num(r["OFR FSI"]),
                    "contributions": {k: _num(v) for k, v in r.items() if k not in ("Date", "OFR FSI")}})
    return out


def parse_ads(raw: bytes) -> list[dict]:
    """Philadelphia Fed ADS workbook: Date (text YYYY:MM:DD), ADS_Index, RECBARS (1 inside an NBER recession)."""
    rows = read_xlsx_rows(raw)
    if not rows or [str(x).strip() for x in rows[0][:2]] != ["Date", "ADS_Index"]:
        raise ValueError("not an ADS workbook (expected Date and ADS_Index columns)")
    out = []
    for r in rows[1:]:
        if not r or r[0] is None or r[1] is None:
            continue
        d = str(r[0]).replace(":", "-")
        out.append({"date": d, "ads": _num(r[1]), "recession_bar": bool(_num(r[2]) == 1.0) if len(r) > 2 and r[2] is not None else None})
    return out


def parse_richmond_mfg(raw: bytes, columns: tuple[str, ...] = ("sa_mfg_composite", "sa_mfg_new_orders_c", "sa_mfg_emp_c", "sa_mfg_ship_c")) -> list[dict]:
    """Richmond Fed manufacturing workbook: 'date' is an Excel serial, '#N/A' marks a missing value."""
    rows = read_xlsx_rows(raw)
    if not rows or str(rows[0][0]).strip().lower() != "date" or "sa_mfg_composite" not in rows[0]:
        raise ValueError("not the Richmond Fed manufacturing workbook (expected date and sa_mfg_composite columns)")
    head = rows[0]
    idx = {c: head.index(c) for c in columns if c in head}
    out = []
    for r in rows[1:]:
        if not r or not isinstance(r[0], float):
            continue
        out.append({"month": excel_date(r[0])[:7], **{c: _num(r[i]) if i < len(r) else None for c, i in idx.items()}})
    return out


def parse_ecb_rates(text: str) -> list[dict]:
    """ECB Data Portal CSV (format=csvdata) for the FM key-rate series: one row per change date and rate."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or not {"KEY", "TIME_PERIOD", "OBS_VALUE"} <= set(rows[0]):
        raise ValueError("not an ECB csvdata response (expected KEY, TIME_PERIOD and OBS_VALUE)")
    out = []
    for r in rows:
        code = r["KEY"].split(".")[-2] if r["KEY"].count(".") >= 2 else r["KEY"]
        out.append({"rate": ECB_NAMES.get(code, code), "effective": r["TIME_PERIOD"], "pct": _num(r["OBS_VALUE"])})
    return sorted(out, key=lambda x: (x["rate"], x["effective"]))


def parse_dts_cash(payload: bytes | str | Mapping) -> list[dict]:
    """Fiscal Data operating cash balance: the TGA closing balance per day, in millions of dollars. The API reports it in
    close_today_bal or, on current tables, open_today_bal; whichever holds a number is used and the field is named."""
    d = json.loads(payload) if isinstance(payload, bytes | str) else payload
    out = []
    for r in d["data"]:
        if r.get("account_type") != TGA_CLOSING:
            continue
        for field in ("close_today_bal", "open_today_bal"):
            v = _num(r.get(field))
            if v is not None:
                out.append({"date": r["record_date"], "tga_close_musd": v, "field": field})
                break
    return sorted(out, key=lambda x: x["date"])


def latest_change(rows: list[dict], key: str, date_key: str = "date", lookback: int = 1) -> dict | None:
    """Latest reading, the one `lookback` rows earlier and the difference (blank readings skipped)."""
    vals = [r for r in sorted(rows, key=lambda r: r[date_key]) if r.get(key) is not None]
    if len(vals) <= lookback:
        return None
    last, prev = vals[-1], vals[-1 - lookback]
    return {"as_of": last[date_key], "value": last[key], "prior_as_of": prev[date_key], "prior": prev[key],
            "change": round(last[key] - prev[key], 6)}


# ---------------------------------------------------------------- AAII (manual import, offline)
AAII_ALIASES = {"date": ("date", "reported date", "week ending"), "bullish": ("bullish",), "neutral": ("neutral",), "bearish": ("bearish",)}


def _pct_fraction(v) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    pct = s.endswith("%")
    x = _num(s.rstrip("%"))
    if x is None:
        return None
    return x / 100.0 if pct or x > 1.0 else x


def _aaii_date(v) -> str | None:
    if isinstance(v, float):
        return excel_date(v)
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def import_aaii(path: Path, tolerance: float = 0.02) -> dict:
    """Read the AAII Investor Sentiment table you saved (.csv or .xlsx). Needs a date plus bullish, neutral and bearish
    columns. A row is accepted only when the three shares sum to 100% (within `tolerance`); anything else is listed as
    rejected with the reason and nothing is guessed or filled in. Nothing is fetched and nothing is written."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AAII file not found: {path}")
    if path.suffix.lower() == ".xlsx":
        table = read_xlsx_rows(path.read_bytes())
    elif path.suffix.lower() in (".csv", ".txt"):
        table = [list(r) for r in csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig")))]
    else:
        raise ValueError("use a .csv or .xlsx export (the old .xls needs converting first)")
    head_at = next((i for i, r in enumerate(table[:15]) if r and {"bullish", "neutral", "bearish"} <= {str(c).strip().lower() for c in r if c is not None}), None)
    if head_at is None:
        raise ValueError("no header row with Bullish, Neutral and Bearish columns in the first 15 rows")
    head = [str(c).strip().lower() if c is not None else "" for c in table[head_at]]
    col = {}
    for want, names in AAII_ALIASES.items():
        hit = next((head.index(n) for n in names if n in head), None)
        if hit is None:
            raise ValueError(f"missing column: {want}")
        col[want] = hit
    rows, rejected, seen = [], [], set()
    for n, r in enumerate(table[head_at + 1:], start=head_at + 2):
        if not r or all(c in (None, "") for c in r):
            continue
        get = lambda k: r[col[k]] if col[k] < len(r) else None  # noqa: E731
        d, b, nu, be = _aaii_date(get("date")), _pct_fraction(get("bullish")), _pct_fraction(get("neutral")), _pct_fraction(get("bearish"))
        if d is None or None in (b, nu, be):
            rejected.append({"line": n, "reason": "unreadable date or share"})
        elif abs(b + nu + be - 1.0) > tolerance:
            rejected.append({"line": n, "reason": f"shares sum to {b + nu + be:.3f}, not 1.0"})
        elif d in seen:
            rejected.append({"line": n, "reason": f"duplicate date {d}"})
        else:
            seen.add(d)
            rows.append({"date": d, "bullish": round(b, 4), "neutral": round(nu, 4), "bearish": round(be, 4),
                         "bull_bear_spread": round(b - be, 4)})
    rows.sort(key=lambda x: x["date"])
    return {"rows": rows, "rejected": rejected, "source": path.name, "label": "outside evidence you supplied, " + CONTEXT}


# ---------------------------------------------------------------- calls
def request_for(cid: str, params: Mapping) -> tuple[str, dict, dict]:
    s = SPECS[cid]
    if s["mode"] == "fredcsv":
        q = {"id": ",".join(s["series"])}
        if params.get("start"):
            q["cosd"] = str(params["start"])
        return s["url"], q, {}
    if cid == "ecb_rates":
        return s["url"], {"format": "csvdata", "startPeriod": str(params.get("start", "2020-01-01"))}, {"Accept": "text/csv"}
    if cid == "dts_cash":
        rows = int(params.get("rows", 40))
        if not 1 <= rows <= 1000:
            raise ValueError("rows must be 1 to 1000")
        return s["url"], {"sort": "-record_date", "page[size]": str(rows),
                          "fields": "record_date,account_type,open_today_bal,close_today_bal",
                          "filter": f"account_type:eq:{TGA_CLOSING}"}, {}
    return s["url"], {}, {"User-Agent": "tsppredictor-research (local, read only)"}


PARSERS: dict[str, Callable] = {
    "nyfed_wei": lambda b: parse_fred_csv(b.decode("utf-8")),
    "kc_lmci": lambda b: parse_fred_csv(b.decode("utf-8")),
    "richmond_mfg": parse_richmond_mfg,
    "ofr_fsi": lambda b: parse_ofr_fsi(b.decode("utf-8")),
    "philly_ads": parse_ads,
    "ecb_rates": lambda b: parse_ecb_rates(b.decode("utf-8")),
    "dts_cash": parse_dts_cash,
}


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None,
         cache: Path | None = None, now: datetime | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token", "password") for k in params):
        raise ValueError("these sources need no key; none is accepted")
    get = fetch or _http_get
    now = now or datetime.now(UTC)
    path = _cache_file(cid, cache)
    try:
        url, q, headers = request_for(cid, params)
        rows = PARSERS[cid](get(url, headers=headers, params=q))
        if not rows:
            raise ValueError("the source returned no rows")
    except Exception as exc:  # network or parse failure: keep the last good copy
        msg = str(exc)[:200]
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            return {"connector": cid, "ran": True, "stale": True, "error": msg, "label": spec["label"], **old}
        return {"connector": cid, "ran": True, "stale": True, "error": msg, "label": spec["label"], "rows": [], "retrieved_at": None}
    record = {"retrieved_at": now.isoformat(), "source": spec["url"], "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)
    return {"connector": cid, "ran": True, "stale": False, "label": spec["label"], **record}
