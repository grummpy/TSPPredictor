"""Dec 1 connectors. Each one is read-only, off by default, and parses a fixture offline.

Network calls happen only through an explicit fetch_* function. Keyed services (FRASER, BEA) need the user's
own key in the environment; nothing is stored in the repo.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import subprocess
import urllib.parse
import urllib.request
import zipfile
from datetime import date, datetime
from pathlib import Path
from xml.sax.saxutils import escape

UA = {"User-Agent": "TSPPredictor/0.1 (read-only research connector)"}


def _get(url: str, timeout: float = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read(5_000_000)


# 1. FRASER archive (St. Louis Fed). Key: FRASER_API_KEY (free, user-owned).
def parse_fraser(payload: dict | str) -> list[dict]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    out = []
    for rec in data.get("records", []):
        title = (rec.get("titleInfo") or [{}])[0].get("title") if isinstance(rec.get("titleInfo"), list) else rec.get("title")
        when = (rec.get("originInfo") or [{}])[0].get("sortDate") if isinstance(rec.get("originInfo"), list) else rec.get("date")
        url = (rec.get("location") or {}).get("url") if isinstance(rec.get("location"), dict) else rec.get("url")
        if title and when and str(url or "").startswith("https://fraser.stlouisfed.org/"):
            out.append({"title": title, "date": str(when)[:10], "url": url, "source": "FRASER"})
    return sorted(out, key=lambda r: r["date"])


def fetch_fraser(query: str, key: str | None = None) -> list[dict]:
    key = key or os.environ.get("FRASER_API_KEY")
    if not key:
        raise RuntimeError("FRASER connector is off: set FRASER_API_KEY to your own free key to use it")
    url = "https://fraser.stlouisfed.org/api/search?" + urllib.parse.urlencode({"q": query, "limit": 50})
    req = urllib.request.Request(url, headers={**UA, "X-API-Key": key})
    with urllib.request.urlopen(req, timeout=30) as r:
        return parse_fraser(json.loads(r.read()))


# 2. BEA NIPA tables. Key: BEA_API_KEY.
def parse_bea_nipa(payload: dict | str, line: str = "1") -> dict[str, float]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    rows = data["BEAAPI"]["Results"]["Data"]
    out = {}
    for r in rows:
        if str(r.get("LineNumber")) == str(line):
            per = r["TimePeriod"]  # e.g. 2026M09
            key = f"{per[:4]}-{per[5:]}" if "M" in per else per
            out[key] = float(str(r["DataValue"]).replace(",", ""))
    return dict(sorted(out.items()))


def fetch_bea_pce_price(year_from: int, key: str | None = None) -> dict[str, float]:
    key = key or os.environ.get("BEA_API_KEY")
    if not key:
        raise RuntimeError("BEA connector is off: set BEA_API_KEY to your own free key to use it")
    years = ",".join(str(y) for y in range(year_from, date.today().year + 1))
    q = {"UserID": key, "method": "GetData", "datasetname": "NIPA", "TableName": "T20804", "Frequency": "M",
         "Year": years, "ResultFormat": "JSON"}
    return parse_bea_nipa(json.loads(_get("https://apps.bea.gov/api/data?" + urllib.parse.urlencode(q))), line="1")


# 3. Federal Reserve H.15: builds on connectors/h15.py (parse_ddp_csv); summarise G-fund context.
def h15_context(frame) -> dict:
    """Latest value and 1-month change for each H.15 column (percent)."""
    last = frame.dropna(how="all").iloc[-1]
    month_ago = frame.loc[: frame.index[-1] - __import__("pandas").Timedelta(days=30)].dropna(how="all")
    prev = month_ago.iloc[-1] if len(month_ago) else last
    return {c: {"latest": float(last[c]), "change_1m": float(last[c] - prev[c])} for c in frame.columns if last[c] == last[c]}


# 4. FOMC calendar ICS
def parse_fomc_ics(text: str) -> list[str]:
    days, cur = [], {}
    for raw in text.replace("\r\n ", "").splitlines():
        line = raw.strip()
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line.startswith("DTSTART"):
            cur["d"] = line.split(":", 1)[1][:8]
        elif line.startswith("SUMMARY"):
            cur["s"] = line.split(":", 1)[1]
        elif line == "END:VEVENT" and "d" in cur and "fomc" in cur.get("s", "").lower():
            d = cur["d"]
            days.append(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
    return sorted(set(days))


# 5. DuckDB file plugin (falls back to SQLite when duckdb isn't installed)
def query_rows(rows: list[dict], sql: str, table: str = "t") -> list[dict]:
    if not rows:
        return []
    if not sql.lstrip().lower().startswith(("select", "with")):
        raise ValueError("read-only: only SELECT queries are allowed")
    try:
        import duckdb  # type: ignore
        con = duckdb.connect()
        import pandas as pd
        con.register(table, pd.DataFrame(rows))
        res = con.execute(sql).fetchdf()
        return res.to_dict("records")
    except ImportError:
        con = sqlite3.connect(":memory:")
        cols = list(rows[0])
        con.execute(f"CREATE TABLE {table} ({', '.join(json.dumps(c) for c in cols)})")
        con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})", [[r.get(c) for c in cols] for r in rows])
        cur = con.execute(sql)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]


# 6. Pandoc CLI
def pandoc_render(markdown: str, out: Path, fmt: str = "html") -> Path:
    exe = shutil.which("pandoc")
    if not exe:
        raise RuntimeError("Pandoc is not installed (brew install pandoc); the markdown note is still saved")
    out = Path(out)
    subprocess.run([exe, "-f", "markdown", "-t", fmt, "-s", "-o", str(out)], input=markdown.encode(), check=True, timeout=60)
    return out


# 7. Plotly static export (Kaleido); falls back to a plain SVG line chart
def chartspec_image(spec: dict, out: Path) -> Path:
    out = Path(out)
    try:
        import plotly.graph_objects as go  # type: ignore
        xs = [p["x"] for p in spec["points"]]
        ys = [p["y"] for p in spec["points"]]
        go.Figure(go.Scatter(x=xs, y=ys)).write_image(str(out.with_suffix(".png")))
        return out.with_suffix(".png")
    except Exception:
        pts = spec["points"]
        lo, hi = min(p["y"] for p in pts), max(p["y"] for p in pts)
        path = " ".join(f"{'M' if i == 0 else 'L'}{20 + i * 560 / max(1, len(pts) - 1):.1f},{200 - (p['y'] - lo) / ((hi - lo) or 1) * 180:.1f}" for i, p in enumerate(pts))
        out.with_suffix(".svg").write_text(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 210'><path d='{path}' fill='none' stroke='#1f4e79' stroke-width='2'/></svg>")
        return out.with_suffix(".svg")


# 8. Apple Numbers export: a minimal .xlsx Numbers opens directly (stdlib zip + XML)
def write_xlsx(rows: list[list], out: Path, sheet: str = "Reflection") -> Path:
    def cell(v, r, c):
        ref = f"{chr(65 + c)}{r + 1}"
        if isinstance(v, int | float) and not isinstance(v, bool):
            return f'<c r="{ref}"><v>{v}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>'
    body = "".join(f'<row r="{r + 1}">' + "".join(cell(v, r, c) for c, v in enumerate(row)) + "</row>" for r, row in enumerate(rows))
    out = Path(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="{escape(sheet)}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
    return out


# 9. Finance connector (read-only): the app reads a Finance CSV export; it never logs in to a bank
def outside_balances(csv_text: str) -> dict:
    rdr = csv.DictReader(io.StringIO(csv_text))
    total, accounts = 0.0, []
    for r in rdr:
        bal = r.get("current_balance") or r.get("balance")
        if bal in (None, ""):
            continue
        v = float(str(bal).replace(",", "").replace("$", ""))
        kind = (r.get("type") or r.get("account_type") or "").lower()
        sign = -1 if kind in ("credit", "loan", "liability") else 1
        total += sign * v
        accounts.append({"name": r.get("name") or r.get("account_name") or "account", "type": kind, "balance": v})
    return {"accounts": len(accounts), "net_outside_tsp": round(total, 2), "rows": accounts,
            "note": "Read from a local Finance export; nothing is sent anywhere."}


# 10. World Bank Indicators API (public, no key)
def parse_world_bank(payload: list | str) -> dict[str, float]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, list) or len(data) < 2 or data[1] is None:
        raise ValueError("unexpected World Bank response")
    return dict(sorted((r["date"], float(r["value"])) for r in data[1] if r.get("value") is not None))


def fetch_world_bank(indicator: str = "FP.CPI.TOTL.ZG", country: str = "WLD") -> dict[str, float]:
    url = f"https://api.worldbank.org/v2/country/{urllib.parse.quote(country)}/indicator/{urllib.parse.quote(indicator)}?format=json&per_page=80"
    return parse_world_bank(json.loads(_get(url)))


def stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
