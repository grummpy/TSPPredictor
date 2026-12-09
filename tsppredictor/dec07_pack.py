"""Dec 7, 2026 idea pack: journal conflict resolution side by side, a tag cloud, first-print labels, the
Pointblank report link, a news source health panel, the quarter-close benchmark note, named LocalSend devices,
journal backup retention, and offline add-on pages (monthly ritual, report archive, first-print vs revised CPI,
data quality dashboard, rule text diff watcher, paycheck contribution change, retirement countdown, fund
correlation explorer).

Educational decision support, not financial advice. Offline and deterministic. Nothing here contacts a TSP
account. Writes only touch files you name (the journal, data/user, or an output folder), and every journal
rewrite is preceded by a timestamped backup.
"""
from __future__ import annotations

import difflib
import html
import json
import re
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, I_FUND_BREAK
from tsppredictor.dec03_pack import _page, _table

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
DEVICES_FILE = "localsend-devices.json"
LESSONS_FILE = "monthly-lessons.jsonl"
DEVICE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._'-]{0,39}$")
QUARTER_END = {"03": "Q1 (Mar 31)", "06": "Q2 (Jun 30)", "09": "Q3 (Sep 30)", "12": "Q4 (Dec 31)"}


# ---------------------------------------------------------------- journal conflicts (I1, F1)
def _diff_fields(local: Mapping, incoming: Mapping) -> list[str]:
    return sorted(k for k in set(local) | set(incoming) if local.get(k) != incoming.get(k))


def journal_conflicts(journal_path: Path, interchange_path: Path) -> list[dict]:
    """F1: the current import conflicts and which fields differ. Reads only; writes nothing."""
    from tsppredictor.journal import preview_import

    preview = preview_import(Path(journal_path), Path(interchange_path))
    return [{**c, "fields": _diff_fields(c["local"], c["incoming"])} for c in preview["conflicts"]]


def conflict_side_by_side(conflicts: list[Mapping]) -> str:
    """I1: one row per conflict, local and incoming side by side, differing fields marked, with the
    Keep local / Take incoming choice spelled out as the CLI command that applies it."""
    if not conflicts:
        return _page("Journal Conflicts", "<p>No conflicts. Nothing to resolve.</p>")
    parts = []
    for c in conflicts:
        fields = c.get("fields") or _diff_fields(c["local"], c["incoming"])
        rows = "".join(
            f"<tr{' class=diff' if k in fields else ''}><th>{html.escape(k)}</th>"
            f"<td>{html.escape(str(c['local'].get(k, '')))}</td><td>{html.escape(str(c['incoming'].get(k, '')))}</td></tr>"
            for k in sorted(set(c["local"]) | set(c["incoming"])))
        cid = html.escape(str(c["id"]))
        parts.append(f"<section><h2>{cid}</h2><table><tr><th></th><th>Keep local</th><th>Take incoming</th></tr>{rows}</table>"
                     f"<p><code>tsp journal-resolve FILE --take {cid}</code> takes incoming; leaving it out keeps local.</p></section>")
    style = "<style>tr.diff td{background:#fff3cd;font-weight:600}</style>"
    return _page("Journal Conflicts", style + "".join(parts), "Unlisted conflicts keep the local entry. A backup is written first.")


def resolve_conflicts(journal_path: Path, interchange_path: Path, take_incoming: Iterable[str]) -> dict:
    """Apply per-entry choices: ids in ``take_incoming`` take the incoming version, every other conflict keeps
    local. Unknown ids are refused (nothing written). A timestamped backup precedes any rewrite."""
    from tsppredictor.journal import (
        JournalError,
        _backup,
        _write_jsonl_atomically,
        read_interchange,
        read_journal,
    )

    journal_path, interchange_path = Path(journal_path), Path(interchange_path)
    conflicts = {c["id"] for c in journal_conflicts(journal_path, interchange_path)}
    wanted = {str(x) for x in take_incoming}
    unknown = sorted(wanted - conflicts)
    if unknown:
        raise JournalError(f"not a current conflict: {', '.join(unknown)}; nothing was changed")
    if not wanted:
        return {"taken": 0, "kept": len(conflicts), "backup": None}
    incoming = {r["id"]: r for r in read_interchange(interchange_path)}
    backup = _backup(journal_path)
    rows = [incoming[r["id"]] if r["id"] in wanted else r for r in read_journal(journal_path)]
    _write_jsonl_atomically(journal_path, rows)
    return {"taken": len(wanted), "kept": len(conflicts - wanted), "backup": str(backup)}


# ---------------------------------------------------------------- tag cloud (I2)
def tag_cloud_html(entries: Iterable[Mapping], min_px: int = 12, max_px: int = 32) -> str:
    """I2: clickable tag cloud. Each tag links to #tag-<name>; size scales with use."""
    from tsppredictor.journal import journal_tags

    counts = Counter(t for e in entries for t in journal_tags(e))
    if not counts:
        return "<p class='tag-cloud'>No tags yet.</p>"
    hi, lo = max(counts.values()), min(counts.values())
    out = []
    for tag, n in sorted(counts.items()):
        px = min_px if hi == lo else round(min_px + (max_px - min_px) * (n - lo) / (hi - lo))
        t = html.escape(tag)
        out.append(f"<a href='#tag-{t}' data-tag='{t}' style='font-size:{px}px' title='{n} entr{'y' if n == 1 else 'ies'}'>{t}</a>")
    return "<p class='tag-cloud'>" + " ".join(out) + "</p>"


# ---------------------------------------------------------------- first-print status (I5, F5)
def first_print_status(cache_root: Path | None = None) -> list[dict]:
    """F5: which macro series use ALFRED first prints, how many months, and when the cache was written."""
    from tsppredictor.connectors.alfred import SERIES
    from tsppredictor.paths import cache_dir

    root = Path(cache_root) if cache_root else cache_dir() / "alfred"
    rows = []
    for series, column in SERIES.items():
        path = root / f"{series}_first_print.csv"
        if path.exists():
            frame = pd.read_csv(path, dtype={"month": str})
            rows.append({"series": series, "column": column, "vintage": "first-print" if len(frame) else "revised",
                         "months": int(len(frame)), "last_month": str(frame["month"].iloc[-1]) if len(frame) else None,
                         "cached_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")})
        else:
            rows.append({"series": series, "column": column, "vintage": "revised", "months": 0, "last_month": None, "cached_at": None})
    return rows


def vintage_labels(status: list[Mapping]) -> dict[str, str]:
    """I5: chart label per macro column, 'first-print' or 'revised'."""
    return {r["column"]: r["vintage"] for r in status}


# ---------------------------------------------------------------- Pointblank link (I6)
def pointblank_report_html(prices: pd.DataFrame, out_dir: Path) -> dict:
    """I6: write data-validation.html (native checks always; the Pointblank table too when installed) and
    return the relative link for the report footer."""
    from tsppredictor.connectors.validation import validate_prices

    result = validate_prices(prices)
    body = _table([{"check": c["check"], "passed": "yes" if c["passed"] else "NO", "detail": c["detail"]} for c in result["checks"]])
    pb_note = "Pointblank is not installed (pip install pointblank); native checks only."
    if result["pointblank"].get("available"):
        pb_note = f"Pointblank also ran: all passed = {result['pointblank']['all_passed']}."
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data-validation.html").write_text(_page("Data Validation", body, pb_note), encoding="utf-8")
    return {"link": "data-validation.html", "passed": result["passed"], "pointblank": result["pointblank"].get("available", False),
            "footer": f"<a href='data-validation.html'>Data validation report</a> ({'all checks pass' if result['passed'] else 'checks failing'})"}


# ---------------------------------------------------------------- news source health panel (I7)
def news_health_panel(cache: dict | None, now: datetime) -> dict:
    """I7: each official RSS feed as fresh / stale / failing, from news_context() revalidation."""
    from tsppredictor.reflection import news_context

    ctx = news_context(cache, now=now)
    rows = []
    for f in ctx["feeds"]:
        status = {"loaded": "fresh", "stale or future-dated": "stale"}.get(f["state"], "failing")
        rows.append({"feed": f["name"], "status": status, "last_good_at": f.get("last_good_at") or "never",
                     "failures": f.get("failures", 0)})
    return {"rows": rows, "html": _page("News Source Health", _table(rows), "Headlines are display context only and never model inputs.")}


# ---------------------------------------------------------------- quarter-close benchmark note (I8)
def benchmark_quarter_note(bench: Mapping | None, quarter_close_sessions: int | None = None) -> str:
    """I8: say which month, and whether it is a quarter close, each benchmark comparison uses."""
    if not bench:
        return "No complete TSP-published benchmark month is available yet."
    month = str(bench["month"])
    q = QUARTER_END.get(month[5:7])
    text = (f"Benchmark comparisons use {month}, the {q} {month[:4]} quarter close." if q else
            f"Benchmark comparisons use {month}, the latest full month; it is not a quarter close.")
    if quarter_close_sessions is not None:
        text += f" The next quarter close is {quarter_close_sessions} TSP business days away."
    return text


# ---------------------------------------------------------------- LocalSend named devices (I9, F9)
def _devices_path(user_dir: Path) -> Path:
    return Path(user_dir) / DEVICES_FILE


def localsend_targets(user_dir: Path) -> list[dict]:
    """F9: your saved LocalSend devices (name, host, port)."""
    path = _devices_path(user_dir)
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8")).get("devices", [])
    return sorted(rows, key=lambda r: r["name"].lower())


def save_localsend_device(user_dir: Path, name: str, host: str, port: int = 53317) -> dict:
    """I9: save a named device. Only loopback or private LAN addresses are accepted, same as send_file()."""
    from tsppredictor.connectors.localsend import allowed_host

    if not DEVICE_NAME.match(name or ""):
        raise ValueError("device name: 1-40 letters, digits, spaces, . _ ' -")
    if not allowed_host(host):
        raise ValueError(f"LocalSend target must be a loopback or private LAN address, not {host!r}")
    if not 1 <= int(port) <= 65535:
        raise ValueError("port must be 1-65535")
    rows = [r for r in localsend_targets(user_dir) if r["name"].lower() != name.lower()]
    row = {"name": name, "host": host.strip(), "port": int(port)}
    rows.append(row)
    path = _devices_path(user_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"devices": sorted(rows, key=lambda r: r["name"].lower())}, indent=2), encoding="utf-8")
    tmp.replace(path)
    return row


def resolve_localsend_device(user_dir: Path, name_or_host: str) -> dict:
    for r in localsend_targets(user_dir):
        if r["name"].lower() == name_or_host.lower():
            return r
    return {"name": None, "host": name_or_host, "port": 53317}


# ---------------------------------------------------------------- journal backup retention (I10)
def journal_backups(journal_path: Path) -> list[Path]:
    p = Path(journal_path)
    return sorted(p.parent.glob(f"{p.name}.*.bak"), key=lambda x: x.name, reverse=True)


def prune_journal_backups(journal_path: Path, keep: int = 20, apply: bool = False) -> dict:
    """I10: keep the newest ``keep`` journal backups. A dry run by default: it only lists what would go.
    With apply=True it deletes the older backups (never the journal itself) and reports how many."""
    if keep < 1:
        raise ValueError("keep at least one backup")
    backups = journal_backups(journal_path)
    old = backups[keep:]
    if apply:
        for b in old:
            if b.resolve() != Path(journal_path).resolve() and b.name.endswith(".bak"):
                b.unlink()
    return {"kept": len(backups) - len(old), "pruned" if apply else "would_prune": len(old),
            "files": [b.name for b in old], "applied": apply}


# ---------------------------------------------------------------- add-ons
def monthly_ritual_page(entries: Iterable[Mapping], prices: pd.DataFrame, month: str, lessons: list[Mapping] | None = None) -> str:
    """A1: once-a-month prompt to reread last month's entries and write one lesson."""
    from tsppredictor.journal_insights import monthly_review

    review = monthly_review(list(entries), prices, month)
    body = "<pre>" + html.escape(review["markdown"]) + "</pre>"
    body += (f"<h2>Your lesson for {html.escape(month)}</h2><p>Write one sentence: what would you do the same, or differently?</p>"
             f"<p><code>tsp lesson {html.escape(month)} \"...\"</code></p>")
    if lessons:
        body += "<h2>Earlier lessons</h2>" + _table([{"month": r["month"], "lesson": r["lesson"]} for r in lessons])
    return _page(f"Monthly Decision Review: {month}", body, "For learning only.")


def record_lesson(user_dir: Path, month: str, lesson: str) -> dict:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("month must be YYYY-MM")
    lesson = lesson.strip()
    if not lesson:
        raise ValueError("write one lesson")
    row = {"month": month, "lesson": lesson[:500], "written_at": datetime.now(UTC).isoformat(timespec="seconds")}
    path = Path(user_dir) / LESSONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def read_lessons(user_dir: Path) -> list[dict]:
    path = Path(user_dir) / LESSONS_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def archive_build(dist: Path, archive_root: Path) -> dict:
    """A3: copy a finished dist/ into archive_root/<data_as_of>_<revision or time>, keeping its provenance."""
    dist = Path(dist)
    manifest = json.loads((dist / "data" / "build-manifest.json").read_text(encoding="utf-8"))
    as_of = manifest.get("data_as_of") or "unknown"
    rev = ((manifest.get("source") or {}).get("revision") or "")[:8] or datetime.now(UTC).strftime("%H%M%S")
    target = Path(archive_root) / f"{as_of}_{rev}"
    n = 1
    while target.exists():
        n += 1
        target = Path(archive_root) / f"{as_of}_{rev}-{n}"
    shutil.copytree(dist, target)
    return {"archived": str(target), "data_as_of": as_of}


def archive_index(archive_root: Path) -> list[dict]:
    """A3: every archived build with its provenance badge (verified or which hash failed)."""
    rows = []
    for d in sorted(Path(archive_root).glob("*/data/build-manifest.json")):
        build = d.parent.parent
        badge_path = d.parent / "provenance.json"
        badge = json.loads(badge_path.read_text(encoding="utf-8")) if badge_path.exists() else {}
        rows.append({"build": build.name, "data_as_of": json.loads(d.read_text(encoding="utf-8")).get("data_as_of"),
                     "verified": badge.get("verified"), "problems": "; ".join(badge.get("problems", [])[:3])})
    return rows


def archive_browser_page(archive_root: Path) -> str:
    rows = archive_index(archive_root)
    for r in rows:
        r["badge"] = "verified" if r["verified"] else ("not checked" if r["verified"] is None else "FAILED")
    return _page("Report Archive", _table(rows), "Open a build's index.html to view it. Run tsp verify on it to recheck.")


def first_print_vs_revised(bls: pd.DataFrame, first_print: Mapping[str, pd.DataFrame], series: str = "CPIAUCSL") -> dict:
    """A4: first-print against revised values (CPI by default), month by month, with the revision size."""
    from tsppredictor.connectors.alfred import SERIES

    column = SERIES[series]
    table = first_print.get(series)
    if table is None or not len(table):
        return {"available": False, "rows": [], "message": "No cached ALFRED first prints. Set FRED_API_KEY and run `tsp update --alfred --skip-tsp`."}
    revised = bls.assign(month=bls["month"].astype(str).str.slice(0, 7)).set_index("month")[column]
    fp = table.assign(month=table["month"].astype(str).str.slice(0, 7)).set_index("month")["value"]
    both = pd.concat({"revised": pd.to_numeric(revised, errors="coerce"), "first_print": fp}, axis=1).dropna()
    rows = [{"month": m, "first_print": float(r.first_print), "revised": float(r.revised),
             "revision": round(float(r.revised - r.first_print), 4)} for m, r in both.iterrows()]
    big = [r for r in rows if abs(r["revision"]) > 0.0]
    return {"available": True, "series": series, "rows": rows, "months_revised": len(big),
            "max_abs_revision": max((abs(r["revision"]) for r in rows), default=0.0)}


def first_print_vs_revised_page(result: Mapping) -> str:
    if not result.get("available"):
        return _page("First-Print vs Revised", f"<p>{html.escape(result['message'])}</p>")
    return _page(f"First-Print vs Revised {result['series']}", _table(result["rows"][-36:]),
                 f"{result['months_revised']} of {len(result['rows'])} months were revised after first print.")


def data_quality_dashboard(prices: pd.DataFrame, dist: Path | None, news_cache: dict | None, now: datetime,
                           snapshot: Path | None = None) -> dict:
    """A5: price validation, build manifest check and news-feed health on one page."""
    from tsppredictor.connectors.validation import validate_prices
    from tsppredictor.provenance import verify_build_manifest

    v = validate_prices(prices)
    m = verify_build_manifest(Path(dist), snapshot) if dist else {"ok": None, "problems": ["no build yet"], "checked": 0}
    n = news_health_panel(news_cache, now)
    rows = [{"area": "Price validation", "status": "ok" if v["passed"] else "FAIL",
             "detail": f"{sum(c['passed'] for c in v['checks'])} of {len(v['checks'])} checks pass"},
            {"area": "Build manifest", "status": {True: "ok", False: "FAIL", None: "not built"}[m["ok"]],
             "detail": f"{m['checked']} hashes checked; " + ("; ".join(m["problems"][:3]) or "no problems")},
            {"area": "News feeds", "status": "ok" if all(r["status"] == "fresh" for r in n["rows"]) else "check",
             "detail": ", ".join(f"{r['feed']}: {r['status']}" for r in n["rows"])}]
    return {"rows": rows, "html": _page("Data Quality", _table(rows))}


def _rule_key(name: str) -> str:
    return re.sub(r"_\d{4}-\d{2}-\d{2}(?=\.txt$)", "", name)


def rule_text_diff(old: str, new: str, name: str = "rule") -> dict:
    """A6: unified diff between a saved rule snapshot and a new copy."""
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"saved/{name}", f"new/{name}", lineterm="", n=1))
    added = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
    removed = sum(1 for d in diff if d.startswith("-") and not d.startswith("---"))
    return {"name": name, "changed": bool(diff), "added": added, "removed": removed, "diff": "\n".join(diff)}


def watch_rule_snapshots(new_dir: Path, saved_dir: Path | None = None) -> list[dict]:
    """A6: compare every new rule text (e.g. fetched by the off-by-default ecfr connector) with the saved
    snapshot of the same rule in data/snapshot/rules, ignoring the date suffix in the file name."""
    from tsppredictor.paths import snapshot_dir

    saved_dir = Path(saved_dir) if saved_dir else snapshot_dir() / "rules"
    saved = {}
    for p in sorted(saved_dir.glob("*.txt")):
        saved[_rule_key(p.name)] = p  # newest date wins (sorted)
    out = []
    for p in sorted(Path(new_dir).glob("*.txt")):
        old = saved.get(_rule_key(p.name))
        if old is None:
            out.append({"name": p.name, "changed": None, "note": "no saved snapshot to compare"})
            continue
        out.append(rule_text_diff(old.read_text(encoding="utf-8"), p.read_text(encoding="utf-8"), _rule_key(p.name)))
    return out


def contribution_change_per_paycheck(gross_pay_cents: int, old_pct: float, new_pct: float, paychecks_per_year: int = 26,
                                     paychecks_left: int | None = None, ytd_cents: int = 0,
                                     annual_limit_cents: int | None = None) -> dict:
    """A8: how a contribution percentage change moves each paycheck's TSP amount. You enter every number;
    nothing is read from payroll. Integer cents; flags when the new rate would pass the annual limit."""
    from tsppredictor.dec01_pack import ANNUAL_LIMIT_2026_CENTS

    for p in (old_pct, new_pct):
        if not 0 <= p <= 100:
            raise ValueError("percent must be 0-100")
    if gross_pay_cents < 0:
        raise ValueError("gross pay must be positive")
    limit = annual_limit_cents or ANNUAL_LIMIT_2026_CENTS
    left = paychecks_per_year if paychecks_left is None else paychecks_left
    old_c = round(gross_pay_cents * old_pct / 100)
    new_c = round(gross_pay_cents * new_pct / 100)
    projected = ytd_cents + new_c * left
    return {"old_per_paycheck_cents": old_c, "new_per_paycheck_cents": new_c, "change_per_paycheck_cents": new_c - old_c,
            "projected_year_cents": projected, "annual_limit_cents": limit, "over_limit": projected > limit,
            "note": "Your numbers only. Agency matching and catch-up rules are not modeled. " + ILLUSTRATION}


def retirement_countdown(target: date, today: date | None = None, milestones: Mapping[str, int] | None = None) -> dict:
    """A9: days to your chosen retirement date, with milestone dates (days before target)."""
    today = today or date.today()
    milestones = milestones or {"1 year out": 365, "6 months out": 182, "90 days out": 90, "30 days out": 30}
    rows = [{"milestone": k, "date": (target - timedelta(days=v)).isoformat(),
             "status": "passed" if target - timedelta(days=v) < today else f"in {(target - timedelta(days=v) - today).days} days"}
            for k, v in sorted(milestones.items(), key=lambda kv: -kv[1])]
    return {"target": target.isoformat(), "days_left": (target - today).days, "milestones": rows}


def fund_correlation_matrix(prices: pd.DataFrame, window: int | None = None, funds: Iterable[str] = FUNDS) -> dict:
    """A10 (and the Dec 9 function of the same name): correlation of daily share-price returns.
    I uses only post-benchmark-change sessions when the window reaches back before 2024-10-30."""
    cols = [f for f in funds if f in prices]
    rets = prices[cols].sort_index().pct_change().iloc[1:]
    if window:
        rets = rets.iloc[-window:]
    matrix = rets.corr(min_periods=20)
    if "I" in cols and len(rets) and rets.index[0] < pd.Timestamp(I_FUND_BREAK):
        post = rets.loc[pd.Timestamp(I_FUND_BREAK) + pd.Timedelta(days=1):]
        for f in cols:
            v = post["I"].corr(post[f], min_periods=20)
            matrix.loc["I", f] = matrix.loc[f, "I"] = v
    return {"funds": cols, "sessions": int(len(rets)), "start": rets.index[0].date().isoformat() if len(rets) else None,
            "end": rets.index[-1].date().isoformat() if len(rets) else None,
            "matrix": {a: {b: (None if not np.isfinite(matrix.loc[a, b]) else round(float(matrix.loc[a, b]), 3)) for b in cols} for a in cols}}


def correlation_explorer_page(prices: pd.DataFrame, periods: Mapping[str, int | None] | None = None) -> str:
    periods = periods or {"1 year": 252, "5 years": 1260, "all history": None}
    parts = []
    for label, w in periods.items():
        m = fund_correlation_matrix(prices, w)
        cells = []
        for a in m["funds"]:
            tds = []
            for b in m["funds"]:
                v = m["matrix"][a][b]
                shade = "#eee" if v is None else f"rgba(200,60,40,{abs(v):.2f})" if v >= 0 else f"rgba(40,90,200,{abs(v):.2f})"
                tds.append(f"<td style='background:{shade}'>{'' if v is None else f'{v:.2f}'}</td>")
            cells.append(f"<tr><th>{a}</th>{''.join(tds)}</tr>")
        head = "".join(f"<th>{f}</th>" for f in m["funds"])
        parts.append(f"<h2>{html.escape(label)} ({m['sessions']} sessions, {m['start']} to {m['end']})</h2><table><tr><th></th>{head}</tr>{''.join(cells)}</table>")
    return _page("Fund Correlation Explorer", "".join(parts), "Correlation of daily returns. I uses post-2024 benchmark sessions only.")


def write_addon_pages(out: Path, *, prices: pd.DataFrame, entries: list[Mapping], user_dir: Path, month: str,
                      bls: pd.DataFrame, first_print: Mapping, now: datetime, news_cache: dict | None, dist: Path | None) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {
        "monthly-ritual.html": monthly_ritual_page(entries, prices, month, read_lessons(user_dir)),
        "first-print-vs-revised.html": first_print_vs_revised_page(first_print_vs_revised(bls, first_print)),
        "data-quality.html": data_quality_dashboard(prices, dist, news_cache, now)["html"],
        "fund-correlation.html": correlation_explorer_page(prices),
        "journal-tags.html": _page("Journal Tags", tag_cloud_html(entries)),
    }
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    return sorted(pages)

