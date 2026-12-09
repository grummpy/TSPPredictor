"""Dec 7-9, 2026 connectors and plugins. Every network connector is off unless called with enabled=True, keys and
passwords come from the environment only (never from params), a missing key returns a plain "not configured"
result instead of failing, and each successful pull is cached under data/cache/connectors/ so a later failure
falls back to the last good copy (marked stale). Outside text is labelled context only and never feeds a model.

Offline writers (Logseq, GnuCash CSV, calendar files, Apple Reminders script) only write files you name.
Two items are stubs on purpose (Google Sheets export, HUD push); see STUBS.
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

MAX_BYTES = 2_000_000
CONTEXT = "context only, never a model input or a signal"
FR = "https://www.federalregister.gov/api/v1/documents.rss?conditions%5Bagencies%5D%5B%5D="

SPECS: dict[str, dict] = {
    # Dec 7
    "bogleheads_rss": {"day": "dec07", "name": "Bogleheads forum feed", "mode": "rss", "url_env": "BOGLEHEADS_FEED_URL",
                       "url": "https://www.bogleheads.org/forum/feed/forum/1", "label": "community opinion, " + CONTEXT},
    "fedsmith_rss": {"day": "dec07", "name": "FedSmith RSS", "mode": "rss", "url": "https://www.fedsmith.com/feed/", "label": "news, " + CONTEXT},
    "regulations_gov": {"day": "dec07", "name": "Regulations.gov API v4", "mode": "regs", "key_env": "REGULATIONS_GOV_API_KEY",
                        "url": "https://api.regulations.gov/v4/documents", "label": "rulemaking notices, " + CONTEXT},
    "frtib_meetings": {"day": "dec07", "name": "FRTIB board meeting notices (Federal Register)", "mode": "rss", "filter": r"meeting|sunshine|minutes",
                       "url": FR + "federal-retirement-thrift-investment-board", "minutes_page": "https://www.frtib.gov/meeting-minutes/",
                       "label": "official notices, " + CONTEXT},
    "federal_news_network_rss": {"day": "dec07", "name": "Federal News Network RSS", "mode": "rss", "url": "https://federalnewsnetwork.com/feed/",
                                 "label": "news, " + CONTEXT},
    "koofr_webdav": {"day": "dec07", "name": "Koofr WebDAV", "mode": "webdav", "url": "https://app.koofr.net/dav/Koofr", "url_env": "KOOFR_WEBDAV_URL",
                     "user_env": "KOOFR_USER", "key_env": "KOOFR_APP_PASSWORD", "label": "your own storage"},
    "logseq_export": {"day": "dec07", "name": "Logseq export", "mode": "local", "label": "local file"},
    "gnucash_csv": {"day": "dec07", "name": "GnuCash CSV export", "mode": "local", "label": "local file"},
    "google_sheets_export": {"day": "dec07", "name": "Google Sheets read-only export", "mode": "stub", "label": "stub"},
    "nextcloud_webdav": {"day": "dec07", "name": "Nextcloud WebDAV", "mode": "webdav", "url_env": "NEXTCLOUD_WEBDAV_URL", "user_env": "NEXTCLOUD_USER",
                         "key_env": "NEXTCLOUD_APP_PASSWORD", "label": "your own storage"},
    # Dec 8
    "bea_gdp_releases": {"day": "dec08", "name": "BEA release calendar (GDP)", "mode": "ics", "filter": r"gross domestic product|\bGDP\b",
                         "url": "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics", "label": "release dates, display only"},
    "frtib_news_rss": {"day": "dec08", "name": "FRTIB notices (Federal Register RSS)", "mode": "rss", "url": FR + "federal-retirement-thrift-investment-board",
                       "label": "official notices, " + CONTEXT},
    "opm_retirement_news": {"day": "dec08", "name": "OPM retirement notices (Federal Register RSS)", "mode": "rss",
                            "url": FR + "personnel-management-office&conditions%5Bterm%5D=retirement", "label": "official notices, " + CONTEXT},
    "ics_export": {"day": "dec08", "name": "Calendar file (.ics) for iCloud and others", "mode": "local", "label": "local file"},
    "apple_reminders": {"day": "dec08", "name": "Apple Reminders (manual AppleScript)", "mode": "local", "label": "local file you run yourself"},
    "github_actions_status": {"day": "dec08", "name": "GitHub Actions status", "mode": "github", "key_env": "GITHUB_TOKEN", "key_optional": True,
                              "repo_env": "TSP_GITHUB_REPO", "repo": "grummpy/TSPPredictor", "label": "your CI status"},
    # Dec 9
    "fred_bulk": {"day": "dec09", "name": "FRED bulk series puller", "mode": "fred", "key_env": "FRED_API_KEY",
                  "url": "https://api.stlouisfed.org/fred/series/observations",
                  "label": "exploration " + CONTEXT + "; FRED terms bar using it to train models"},
    "treasury_yield_curve": {"day": "dec09", "name": "Treasury daily par yield curve CSV", "mode": "treasury",
                             "url": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
                                    "?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv",
                             "label": "G and F Fund context, " + CONTEXT},
    "hud_push": {"day": "dec09", "name": "Decker Family HUD retirement push", "mode": "stub", "label": "stub"},
}
STUBS = {
    "google_sheets_export": "Writing to a Google Sheet needs a Google OAuth client and a token for your account. "
                            "sheets_payload() prepares the rows; nothing is sent until you decide how to authorize it.",
    "hud_push": "The HUD's api/tsp.py has account, allocation and snapshot endpoints but no read-only research endpoint, "
                "and pushing research into account records would mix model output with your real balances. "
                "hud_payload() builds the summary; no network call is made.",
}


def _env(name: str | None) -> str | None:
    v = os.environ.get(name or "", "").strip()
    return v or None


def configured(cid: str) -> tuple[bool, str | None]:
    """Whether a connector has what it needs from the environment; the reason when not."""
    s = SPECS[cid]
    if s["mode"] == "stub":
        return False, "stub: " + STUBS[cid]
    need = [s.get("key_env")] if s.get("key_env") and not s.get("key_optional") else []
    need += [s["user_env"]] if s.get("user_env") else []
    if s["mode"] == "webdav" and not s.get("url"):
        need.append(s["url_env"])
    missing = [n for n in need if not _env(n)]
    return (not missing, None if not missing else "not configured: set " + ", ".join(missing))


def _url(cid: str, **fmt) -> str:
    s = SPECS[cid]
    url = _env(s.get("url_env")) or s.get("url")
    return url.format(**fmt) if fmt else url


def _https_only(url: str) -> str:
    p = urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        raise ValueError(f"connector URLs must be plain https: {url!r}")
    return url


def _http_get(url: str, headers: Mapping | None = None, params: Mapping | None = None, timeout: float = 30.0) -> bytes:
    import requests

    r = requests.get(_https_only(url), headers=dict(headers or {}), params=dict(params or {}), timeout=timeout, stream=True)
    r.raise_for_status()
    data = r.raw.read(MAX_BYTES + 1, decode_content=True)
    if len(data) > MAX_BYTES:
        raise ValueError("response too large")
    return data


def _cache_file(cid: str, cache: Path | None) -> Path:
    from tsppredictor.paths import cache_dir

    root = Path(cache) if cache else cache_dir() / "connectors"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{cid}.json"


# ---------------------------------------------------------------- parsers
def _text(el, *names) -> str:
    for n in names:
        found = el.find(n)
        if found is not None:
            if found.text and found.text.strip():
                return found.text.strip()
            if found.get("href"):
                return found.get("href")
    return ""


def parse_feed(payload: bytes, max_items: int = 50, pattern: str | None = None) -> list[dict]:
    """RSS 2.0 or Atom items: title, https link, published. Tags are stripped; non-https links dropped."""
    if b"<!DOCTYPE" in payload[:2000].upper() or b"<!ENTITY" in payload.upper():
        raise ValueError("feed declares a DTD or entities; refused")
    root = ET.fromstring(payload)
    ns = "{http://www.w3.org/2005/Atom}"
    items = root.findall(".//item") or root.findall(f".//{ns}entry")
    out = []
    rx = re.compile(pattern, re.I) if pattern else None
    for it in items:
        title = re.sub(r"<[^>]+>", "", html.unescape(_text(it, "title", f"{ns}title")))[:220]
        link = _text(it, "link", f"{ns}link")
        when = _text(it, "pubDate", f"{ns}updated", f"{ns}published", "{http://purl.org/dc/elements/1.1/}date")
        if not title or not link.startswith("https://") or (rx and not rx.search(title)):
            continue
        out.append({"title": title, "url": link.replace("https://www.bogleheads.org:80/", "https://www.bogleheads.org/"), "published": when})
        if len(out) >= max_items:
            break
    return out


def parse_regulations(payload: bytes) -> list[dict]:
    data = json.loads(payload)
    return [{"title": d["attributes"].get("title", ""), "type": d["attributes"].get("documentType"),
             "posted": d["attributes"].get("postedDate"), "url": f"https://www.regulations.gov/document/{d['id']}"}
            for d in data.get("data", []) if isinstance(d, dict) and "id" in d]


def _unfold(text: str) -> list[str]:
    return re.sub(r"\r?\n[ \t]", "", text).splitlines()


def parse_ics_events(text: str, pattern: str | None = None) -> list[dict]:
    """VEVENT SUMMARY and date from an ICS file (folded lines handled), optionally filtered by a regex."""
    rx = re.compile(pattern, re.I) if pattern else None
    out, cur = [], None
    for line in _unfold(text):
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line == "END:VEVENT" and cur is not None:
            if cur.get("title") and cur.get("date") and (not rx or rx.search(cur["title"])):
                out.append(cur)
            cur = None
        elif cur is not None and ":" in line:
            key, val = line.split(":", 1)
            if key == "SUMMARY":
                cur["title"] = val.replace("\\,", ",").replace("\\;", ";")
            elif key.startswith("DTSTART"):
                m = re.match(r"(\d{4})(\d{2})(\d{2})(?:T(\d{2})(\d{2})\d{2}(Z?))?", val)
                if m:
                    cur["date"] = f"{m[1]}-{m[2]}-{m[3]}"
                    if m[4]:
                        cur["time"] = f"{m[4]}:{m[5]}{' UTC' if m[6] else ''}"
    return sorted(out, key=lambda r: r["date"])


def parse_github_runs(payload: bytes) -> list[dict]:
    data = json.loads(payload)
    return [{"workflow": r.get("name"), "branch": r.get("head_branch"), "status": r.get("status"), "conclusion": r.get("conclusion"),
             "created_at": r.get("created_at"), "url": r.get("html_url")} for r in data.get("workflow_runs", [])]


def ci_summary(runs: list[Mapping]) -> str:
    if not runs:
        return "No workflow runs found."
    r = runs[0]
    state = r["conclusion"] or r["status"]
    return f"Latest CI run ({r['workflow']} on {r['branch']}): {state}."


def parse_fred(payload: bytes) -> list[dict]:
    data = json.loads(payload)
    return [{"date": o["date"], "value": float(o["value"])} for o in data.get("observations", []) if o.get("value") not in (None, ".", "")]


def parse_treasury_csv(text: str) -> list[dict]:
    """Treasury daily par yield curve CSV -> rows with ISO date and tenor columns (percent), oldest first."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        m = re.match(r"(\d{2})/(\d{2})/(\d{4})", r.get("Date", ""))
        if not m:
            continue
        row = {"date": f"{m[3]}-{m[1]}-{m[2]}"}
        for k, v in r.items():
            if k != "Date" and v not in (None, ""):
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
        rows.append(row)
    return sorted(rows, key=lambda r: r["date"])


# ---------------------------------------------------------------- the one entry point for pull connectors
def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None,
         cache: Path | None = None, now: datetime | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token", "password") for k in params):
        raise ValueError("keys come from the environment only")
    ok, why = configured(cid)
    if not ok:
        return {"connector": cid, "ran": False, "reason": why}
    if spec["mode"] in ("local", "webdav"):
        raise ValueError(f"{cid} is not a pull connector; use its writer or webdav_put/webdav_get")
    get = fetch or _http_get
    now = now or datetime.now(UTC)
    path = _cache_file(cid, cache)
    try:
        rows = _pull(cid, spec, get, params, now)
    except Exception as exc:  # network or parse failure: keep the last good copy
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            return {"connector": cid, "ran": True, "stale": True, "error": str(exc)[:200], "label": spec["label"], **old}
        return {"connector": cid, "ran": True, "stale": True, "error": str(exc)[:200], "label": spec["label"], "rows": [], "retrieved_at": None}
    record = {"retrieved_at": now.isoformat(), "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)
    return {"connector": cid, "ran": True, "stale": False, "label": spec["label"], **record}


def _pull(cid: str, spec: Mapping, get: Callable, params: Mapping, now: datetime) -> list[dict]:
    mode = spec["mode"]
    if mode == "rss":
        return parse_feed(get(_url(cid), {"User-Agent": "TSPPredictor/0.1 (local)"}, None), pattern=spec.get("filter"))
    if mode == "ics":
        return parse_ics_events(get(_url(cid), None, None).decode("utf-8", "replace"), spec.get("filter"))
    if mode == "regs":
        q = {"filter[searchTerm]": params.get("search", "Thrift Savings Plan"), "sort": "-postedDate", "page[size]": 25}
        return parse_regulations(get(_url(cid), {"X-Api-Key": _env(spec["key_env"])}, q))
    if mode == "github":
        repo = params.get("repo") or _env(spec["repo_env"]) or spec["repo"]
        if not re.fullmatch(r"[A-Za-z0-9][\w-]{0,38}/[A-Za-z0-9][\w.-]{0,99}", repo) or ".." in repo:
            raise ValueError("repo must be owner/name")
        headers = {"Accept": "application/vnd.github+json"}
        if _env(spec["key_env"]):
            headers["Authorization"] = f"Bearer {_env(spec['key_env'])}"
        return parse_github_runs(get(f"https://api.github.com/repos/{repo}/actions/runs", headers, {"per_page": 5}))
    if mode == "fred":
        out = []
        for sid in params.get("series", ["DGS10", "DGS2", "T10Y2Y"]):
            if not re.fullmatch(r"[A-Z0-9_]{1,30}", sid):
                raise ValueError(f"bad FRED series id {sid!r}")
            obs = parse_fred(get(_url(cid), None, {"series_id": sid, "api_key": _env(spec["key_env"]), "file_type": "json",
                                                   **({"observation_start": params["start"]} if params.get("start") else {})}))
            out.append({"series": sid, "observations": len(obs), "last": obs[-1] if obs else None, "data": obs})
        return out
    if mode == "treasury":
        year = int(params.get("year", now.year))
        return parse_treasury_csv(get(_url(cid, year=year), None, None).decode("utf-8", "replace"))
    raise ValueError(f"no puller for {mode}")


def yield_curve_snapshot(rows: list[Mapping]) -> dict | None:
    """Latest curve and the 10-year minus 3-month spread (an inversion flag), for display."""
    if not rows:
        return None
    last = rows[-1]
    spread = (last.get("10 Yr", float("nan")) - last.get("3 Mo", float("nan")))
    return {"date": last["date"], "curve": {k: v for k, v in last.items() if k != "date"},
            "spread_10y_3m": round(spread, 2) if spread == spread else None, "inverted": bool(spread < 0) if spread == spread else None}


# ---------------------------------------------------------------- WebDAV (Koofr, Nextcloud)
def _webdav_base(cid: str) -> str:
    return _https_only(_url(cid).rstrip("/"))


def webdav_put(cid: str, local: Path, remote_name: str, *, enabled: bool = False, session=None) -> dict:
    """Upload a file you choose (e.g. the journal interchange or a report archive zip) to your own WebDAV."""
    if SPECS[cid]["mode"] != "webdav":
        raise ValueError(f"{cid} is not a WebDAV connector")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    ok, why = configured(cid)
    if not ok:
        return {"connector": cid, "ran": False, "reason": why}
    if not re.fullmatch(r"[\w.\- /]{1,200}", remote_name) or ".." in remote_name:
        raise ValueError("remote name: letters, digits, . _ - / only")
    import requests

    http = session or requests
    data = Path(local).read_bytes()
    url = f"{_webdav_base(cid)}/{remote_name.lstrip('/')}"
    r = http.put(url, data=data, auth=(_env(SPECS[cid]["user_env"]), _env(SPECS[cid]["key_env"])), timeout=60)
    r.raise_for_status()
    return {"connector": cid, "ran": True, "uploaded": remote_name, "bytes": len(data), "status": r.status_code}


def webdav_get(cid: str, remote_name: str, local: Path, *, enabled: bool = False, session=None) -> dict:
    """Download a file from your WebDAV to a local path (for example before tsp journal-preview)."""
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    ok, why = configured(cid)
    if not ok:
        return {"connector": cid, "ran": False, "reason": why}
    if ".." in remote_name:
        raise ValueError("remote name may not contain ..")
    import requests

    http = session or requests
    r = http.get(f"{_webdav_base(cid)}/{remote_name.lstrip('/')}", auth=(_env(SPECS[cid]["user_env"]), _env(SPECS[cid]["key_env"])), timeout=60)
    r.raise_for_status()
    if len(r.content) > MAX_BYTES:
        raise ValueError("file too large")
    Path(local).write_bytes(r.content)
    return {"connector": cid, "ran": True, "downloaded": remote_name, "bytes": len(r.content)}


# ---------------------------------------------------------------- offline writers
def logseq_export(entries: Iterable[Mapping], graph: Path) -> dict:
    """Logseq: one page per journal entry under <graph>/pages, with properties Logseq reads."""
    from tsppredictor import NOT_ADVICE

    pages = Path(graph) / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    n = 0
    for e in entries:
        name = f"TSP {e['date']} {e['fund']} {str(e['id'])[-8:]}"
        safe = re.sub(r"[^\w .-]", "_", name)
        tags = ", ".join(["tsp-journal", *e.get("tags", [])])
        body = [f"id:: {e['id']}", f"date:: {e['date']}", f"fund:: {e['fund']}", f"confidence:: {e['confidence']}", f"tags:: {tags}", "",
                f"- {e.get('reason') or 'No reason recorded.'}", f"- {NOT_ADVICE}"]
        (pages / f"{safe}.md").write_text("\n".join(body) + "\n", encoding="utf-8")
        n += 1
    return {"graph": str(graph), "pages": n}


def gnucash_csv(rows: Iterable[Mapping], path: Path, columns: list[str] | None = None) -> dict:
    """GnuCash-friendly CSV (ISO dates first, plain numbers, UTF-8) from report or journal rows."""
    rows = [dict(r) for r in rows]
    cols = columns or (list(rows[0]) if rows else ["date"])
    if "date" in cols:
        cols = ["date"] + [c for c in cols if c != "date"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()})
    return {"path": str(path), "rows": len(rows), "columns": cols}


def release_dates_ics(releases: Iterable, path: Path | None = None) -> str:
    """Release dates (data.release_calendar Release rows or dicts) as an .ics to import into iCloud Calendar."""
    from tsppredictor.dec08_pack import ics_calendar

    events = []
    for r in releases:
        series = getattr(r, "series", None) or r.get("series") or r.get("title")
        when = getattr(r, "release_date", None) or r.get("release_date") or r.get("date")
        month = getattr(r, "reference_month", None) or (r.get("reference_month") if isinstance(r, Mapping) else None)
        label = {"bls_cpi": "CPI release", "bls_employment_situation": "Jobs report"}.get(series, series)
        events.append({"date": str(when)[:10], "title": f"{label}{f' ({month})' if month else ''}", "description": "Display only; TSP Predictor"})
    text = ics_calendar(events, "Economic releases (TSP Predictor)")
    if path:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _as(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def reminders_applescript(items: Iterable[Mapping], list_name: str = "TSP") -> str:
    """Apple Reminders, manual: an AppleScript you open in Script Editor and run yourself. Each item needs
    'title' and 'date' (YYYY-MM-DD). Nothing runs automatically."""
    lines = [f'-- Review, then run in Script Editor. Creates reminders in the "{_as(list_name)}" list.',
             'tell application "Reminders"',
             f'  if not (exists list "{_as(list_name)}") then make new list with properties {{name:"{_as(list_name)}"}}',
             f'  tell list "{_as(list_name)}"']
    for it in items:
        d = date.fromisoformat(str(it["date"]))
        lines.append(f'    set d to current date\n    set year of d to {d.year}\n    set month of d to {d.month}\n    set day of d to {d.day}\n'
                     f'    set hours of d to 9\n    set minutes of d to 0\n    set seconds of d to 0\n'
                     f'    make new reminder with properties {{name:"{_as(str(it["title"]))}", remind me date:d}}')
    lines += ["  end tell", "end tell"]
    return "\n".join(lines) + "\n"


def transfer_window_items(months: Iterable[str]) -> list[dict]:
    """Reminder items for the day each month's two unrestricted transfers reset (first TSP business day)."""
    from tsppredictor.dec04_pack import next_ift_reset

    out = []
    for m in months:
        y, mo = map(int, m.split("-"))
        reset = next_ift_reset(date(y - 1, 12, 15) if mo == 1 else date(y, mo - 1, 15))
        out.append({"date": reset["first_business_day"], "title": f"TSP transfers reset for {m} (two unrestricted transfers)"})
    return out


# ---------------------------------------------------------------- stubs
def sheets_payload(rows: Iterable[Mapping]) -> dict:
    """Google Sheets (stub): the values a read-only export would write. No network call."""
    rows = [dict(r) for r in rows]
    cols = list(rows[0]) if rows else []
    return {"stub": True, "reason": STUBS["google_sheets_export"], "values": [cols] + [[r.get(c) for c in cols] for r in rows]}


def hud_payload(reflection: Mapping) -> dict:
    """HUD push (stub): a read-only research summary the HUD could show. No network call."""
    from tsppredictor import NOT_ADVICE

    return {"stub": True, "reason": STUBS["hud_push"], "kind": "tsp_predictor_research_summary", "as_of": reflection.get("as_of"),
            "funds": [{"fund": f["fund"], "twenty_one": f.get("twenty_one")} for f in reflection.get("funds", [])], "not_advice": NOT_ADVICE}
