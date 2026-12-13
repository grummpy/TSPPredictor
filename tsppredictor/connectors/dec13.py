"""Dec 13, 2026 connectors (TSP Predictor section of the daily idea pack).

Real public sources only, and every network connector is off unless called with enabled=True:

* fred_md: FRED-MD monthly macro database CSV (St. Louis Fed research; no key).
* bls_jolts: BLS Public Data API v2, JOLTS job openings and other JOLTS series (key optional: BLS_API_KEY raises limits).
* treasury_auctions: Treasury Fiscal Data API, Treasury securities auction results (no key).
* census_marts: Census Bureau EITS Advance Monthly Retail Trade (MARTS) API (key required: CENSUS_API_KEY).
* nyfed_rates: New York Fed Markets Data API, reference rates SOFR/EFFR/OBFR/TGCR/BGCR (no key).
* localsend_inbox: offline. Scans the folder LocalSend saves phone files into, validates CSVs and copies good
  ones into a quarantine folder. It never moves or deletes the originals.

Keys come from the environment only, a missing required key returns "not configured", each good pull is cached
under data/cache/connectors/, and a failed pull falls back to the last good copy marked stale. All of this is
context for exploration, never a trading signal.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from tsppredictor.connectors.dec07_09 import _cache_file, _env, _http_get

CONTEXT = "context only, never a model input or a signal"
SPECS: dict[str, dict] = {
    "fred_md": {"name": "FRED-MD monthly database", "mode": "csv",
                "url": "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv",
                "label": "macro research data, " + CONTEXT},
    "bls_jolts": {"name": "BLS JOLTS series (API v2)", "mode": "bls", "key_env": "BLS_API_KEY", "key_optional": True,
                  "url": "https://api.bls.gov/publicAPI/v2/timeseries/data/{series}",
                  "default_series": "JTS000000000000000JOL", "label": "labor-market data, " + CONTEXT},
    "treasury_auctions": {"name": "Treasury auction results (Fiscal Data)", "mode": "fiscaldata",
                          "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query",
                          "label": "G and F Fund context, " + CONTEXT},
    "census_marts": {"name": "Census Advance Monthly Retail Trade (MARTS)", "mode": "census", "key_env": "CENSUS_API_KEY",
                     "url": "https://api.census.gov/data/timeseries/eits/marts", "label": "retail sales data, " + CONTEXT},
    "nyfed_rates": {"name": "New York Fed reference rates", "mode": "nyfed",
                    "url": "https://markets.newyorkfed.org/api/rates/all/latest.json", "label": "short-rate context, " + CONTEXT},
}
AUCTION_FIELDS = "cusip,security_type,security_term,auction_date,issue_date,high_yield,bid_to_cover_ratio,offering_amt"
CENSUS_FIELDS = "cell_value,data_type_code,time_slot_id,error_data,category_code,seasonally_adj"


def configured(cid: str) -> tuple[bool, str | None]:
    s = SPECS[cid]
    if s.get("key_env") and not s.get("key_optional") and not _env(s["key_env"]):
        return False, f"not configured: set {s['key_env']}"
    return True, None


# ---------------------------------------------------------------- parsers (pure, tested on real samples)
def _num(v):
    if v in (None, "", "null", "."):
        return None
    return float(v)


def parse_fred_md(text: str, columns: list[str] | None = None) -> dict:
    """FRED-MD CSV: header, a 'Transform:' row of transformation codes, then monthly rows (M/D/YYYY)."""
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2 or rows[0][0].strip().lower() != "sasdate" or not rows[1][0].lower().startswith("transform"):
        raise ValueError("not a FRED-MD file (expected sasdate header and Transform row)")
    head = rows[0]
    keep = [i for i, c in enumerate(head) if i and (columns is None or c in columns)]
    tcodes = {head[i]: int(float(rows[1][i])) for i in keep if rows[1][i].strip()}
    data = []
    for r in rows[2:]:
        if not r or not r[0].strip():
            continue
        m, _d, y = r[0].split("/")
        data.append({"month": f"{int(y):04d}-{int(m):02d}", **{head[i]: _num(r[i]) if i < len(r) else None for i in keep}})
    return {"transform_codes": tcodes, "rows": data}


def parse_bls(payload: bytes | str | Mapping) -> list[dict]:
    d = json.loads(payload) if isinstance(payload, bytes | str) else payload
    if d.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError("BLS request failed: " + "; ".join(d.get("message") or []))
    out = []
    for s in d["Results"]["series"]:
        for o in s["data"]:
            if not str(o["period"]).startswith("M") or o["period"] == "M13":
                continue
            notes = [f.get("text") for f in o.get("footnotes") or [] if f.get("text")]
            out.append({"series": s["seriesID"], "month": f"{o['year']}-{o['period'][1:]}", "value": _num(o["value"]),
                        "preliminary": any("preliminary" in n.lower() for n in notes)})
    return sorted(out, key=lambda r: (r["series"], r["month"]))


def parse_fiscaldata(payload: bytes | str | Mapping) -> list[dict]:
    d = json.loads(payload) if isinstance(payload, bytes | str) else payload
    out = []
    for r in d["data"]:
        out.append({"cusip": r["cusip"], "type": r["security_type"], "term": r["security_term"], "auction_date": r["auction_date"],
                    "issue_date": r["issue_date"], "high_yield": _num(r.get("high_yield")),
                    "bid_to_cover": _num(r.get("bid_to_cover_ratio")), "offering_amt": _num(r.get("offering_amt"))})
    return out


def parse_census(payload: bytes | str | list) -> list[dict]:
    """Census API arrays: first row is the header, the rest are rows (all strings)."""
    d = json.loads(payload) if isinstance(payload, bytes | str) else payload
    if not d or not isinstance(d, list):
        raise ValueError("unexpected Census response")
    head = d[0]
    return [dict(zip(head, r)) for r in d[1:]]


def parse_nyfed(payload: bytes | str | Mapping) -> list[dict]:
    d = json.loads(payload) if isinstance(payload, bytes | str) else payload
    out = []
    for r in d.get("refRates", []):
        if "percentRate" not in r:
            continue  # SOFR averages/index rows carry no single rate
        out.append({"type": r["type"], "date": r["effectiveDate"], "rate_pct": float(r["percentRate"]),
                    "volume_bn": r.get("volumeInBillions"), "revised": bool(r.get("revisionIndicator"))})
    return out


# ---------------------------------------------------------------- calls
def request_for(cid: str, params: Mapping) -> tuple[str, dict, dict]:
    """URL, query params and headers for a pull (keys from the environment only)."""
    s = SPECS[cid]
    if cid == "bls_jolts":
        q = {"registrationkey": _env("BLS_API_KEY")} if _env("BLS_API_KEY") else {}
        for k in ("startyear", "endyear"):
            if params.get(k):
                q[k] = str(int(params[k]))
        return s["url"].format(series=str(params.get("series") or s["default_series"])), q, {}
    if cid == "treasury_auctions":
        return s["url"], {"fields": AUCTION_FIELDS, "sort": "-auction_date", "page[size]": str(int(params.get("rows", 50))),
                          "filter": f"auction_date:lte:{params.get('through') or datetime.now(UTC).date().isoformat()}"}, {}
    if cid == "census_marts":
        q = {"get": CENSUS_FIELDS, "for": "us:*", "time": f"from {params.get('from', '2024-01')}", "key": _env("CENSUS_API_KEY")}
        return s["url"], q, {}
    return s["url"], {}, {}


PARSERS: dict[str, Callable] = {
    "fred_md": lambda b, p: parse_fred_md(b.decode("utf-8"), p.get("columns"))["rows"],
    "bls_jolts": lambda b, p: parse_bls(b),
    "treasury_auctions": lambda b, p: parse_fiscaldata(b),
    "census_marts": lambda b, p: parse_census(b),
    "nyfed_rates": lambda b, p: parse_nyfed(b),
}


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None,
         cache: Path | None = None, now: datetime | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "registrationkey", "token", "password") for k in params):
        raise ValueError("keys come from the environment only")
    ok, why = configured(cid)
    if not ok:
        return {"connector": cid, "ran": False, "reason": why}
    get = fetch or _http_get
    now = now or datetime.now(UTC)
    path = _cache_file(cid, cache)
    try:
        url, q, headers = request_for(cid, params)
        rows = PARSERS[cid](get(url, headers=headers, params=q), params)
    except Exception as exc:  # network or parse failure: keep the last good copy
        msg = str(exc)[:200]
        for v in (_env("CENSUS_API_KEY"), _env("BLS_API_KEY")):
            if v:
                msg = msg.replace(v, "***")
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            return {"connector": cid, "ran": True, "stale": True, "error": msg, "label": spec["label"], **old}
        return {"connector": cid, "ran": True, "stale": True, "error": msg, "label": spec["label"], "rows": [], "retrieved_at": None}
    record = {"retrieved_at": now.isoformat(), "source": spec["url"].split("{")[0], "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)
    return {"connector": cid, "ran": True, "stale": False, "label": spec["label"], **record}


# ---------------------------------------------------------------- LocalSend receiver (offline)
def localsend_inbox(inbox: Path, quarantine: Path, required: tuple[str, ...] = ()) -> list[dict]:
    """Scan LocalSend's receive folder for CSV exports dropped from a phone.

    Each .csv is checked (UTF-8, a header row, at least one data row, required columns present). Good files are
    copied (never moved) into the quarantine folder under a content-hash name so a re-send is not duplicated.
    Nothing is imported into the model data; the originals are never touched."""
    inbox, quarantine = Path(inbox), Path(quarantine)
    if not inbox.is_dir():
        raise FileNotFoundError(f"LocalSend folder not found: {inbox}")
    if quarantine.resolve() == inbox.resolve():
        raise ValueError("quarantine must be a different folder from the LocalSend inbox")
    quarantine.mkdir(parents=True, exist_ok=True)
    out = []
    for f in sorted(inbox.iterdir()):
        if not f.is_file() or f.suffix.lower() != ".csv":
            continue
        raw = f.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        row = {"file": f.name, "sha256_16": digest, "status": "ok", "copied_to": None, "problem": None}
        try:
            rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        except UnicodeDecodeError:
            row.update(status="rejected", problem="not UTF-8 text")
            out.append(row)
            continue
        if len(rows) < 2:
            row.update(status="rejected", problem="needs a header and at least one data row")
        elif missing := [c for c in required if c not in rows[0]]:
            row.update(status="rejected", problem="missing columns: " + ", ".join(missing))
        else:
            dest = quarantine / f"{f.stem}-{digest}.csv"
            if dest.exists():
                row.update(status="duplicate", copied_to=str(dest))
            else:
                shutil.copy2(f, dest)
                row["copied_to"] = str(dest)
        out.append(row)
    return out
