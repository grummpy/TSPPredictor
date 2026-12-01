"""Dec 1, 2026 idea pack: reflection windows, pace, glide paths, drawdowns, audits and offline add-on pages.

Educational decision support, not financial advice. Every function is offline and deterministic; network
connectors live in tsppredictor/connectors/dec01.py and stay off unless explicitly called.
"""
from __future__ import annotations

import html
import json
import math
from datetime import date, datetime
from itertools import combinations
from pathlib import Path

import pandas as pd

from tsppredictor import FUNDS, I_FUND_BREAK
from tsppredictor.daily_lab import bootstrap, lint_label, quarter_edge

QUARTER_WINDOW = 63
# IRS elective-deferral limit (402(g)) for 2026, announced in IRS Notice 2025-67: $24,500. Catch-up is separate.
ANNUAL_LIMIT_2026_CENTS = 2_450_000
I_BENCHMARK_BEFORE = "MSCI EAFE Index"
I_BENCHMARK_AFTER = "MSCI ACWI IMI ex USA ex China ex Hong Kong Index"
I_BENCHMARK_COLUMNS = ("I Index", "International Index", "EAFE")
ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."


def _clean(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a DataFrame indexed by session date")
    out = prices.sort_index()
    return out.loc[~out.index.duplicated(keep=False)]


def _ret(col: pd.Series, n: int) -> float | None:
    col = col.dropna()
    if len(col) <= n:
        return None
    a, b = float(col.iloc[-n - 1]), float(col.iloc[-1])
    return None if a <= 0 else b / a - 1


# ---------------------------------------------------------------- 10 functions
def reflection_window_table(prices: pd.DataFrame, windows=(5, 21, 63)) -> pd.DataFrame:
    """Share-price return per fund over the last N completed sessions, plus the gap to G for the same window."""
    p = _clean(prices)
    if not windows or any(type(w) is not int or w < 1 for w in windows):
        raise ValueError("windows must be positive session counts")
    rows = []
    g = {w: _ret(p["G"], w) if "G" in p else None for w in windows}
    for fund in [f for f in FUNDS if f in p]:
        col = p[fund]
        if fund == "I":
            col = col.loc[col.index > pd.Timestamp(I_FUND_BREAK)]
        row = {"fund": fund}
        for w in windows:
            r = _ret(col, w)
            row[f"r{w}"] = r
            row[f"vs_g{w}"] = None if r is None or g[w] is None or fund == "G" else r - g[w]
        rows.append(row)
    return pd.DataFrame(rows).set_index("fund")


def g_fund_gap(prices: pd.DataFrame, fund: str, months: int = 12) -> float:
    """Trailing return of `fund` minus G over about `months` x 21 sessions (G is the stability reference)."""
    p = _clean(prices)
    if fund not in p or "G" not in p:
        raise ValueError(f"need {fund} and G columns")
    n = int(months) * 21
    a, g = _ret(p[fund], n), _ret(p["G"], n)
    if a is None or g is None:
        raise ValueError("not enough history for that window")
    return a - g


def headline_overlap(news: list[dict], sessions) -> list[dict]:
    """Which headlines landed on (or after the close of) which session. Headlines are context, never features."""
    days = sorted({pd.Timestamp(s).date() for s in sessions})
    out = []
    for item in news or []:
        try:
            d = date.fromisoformat(str(item["date"])[:10])
        except (KeyError, ValueError):
            continue
        same = d in days
        nxt = next((s for s in days if s > d), None) if not same else d
        out.append({"title": item.get("title", ""), "date": d.isoformat(), "topic": item.get("topic"),
                    "on_session": same, "first_session_after": nxt.isoformat() if nxt else None})
    return out


def quarter_close_countdown(today, calendar) -> int:
    """Number of trading sessions after `today` up to and including the last session of the quarter."""
    t = pd.Timestamp(today).date()
    q = (t.month - 1) // 3 + 1
    edge = quarter_edge([pd.Timestamp(s).date().isoformat() for s in calendar], t.year, q)
    last = date.fromisoformat(edge["last_session"])
    return sum(1 for s in {pd.Timestamp(x).date() for x in calendar} if t < s <= last)


def vintage_alert(rows: list[dict], earlier: str, later: str, tol: float = 0.001) -> list[dict]:
    """Values that a later data vintage revised by more than `tol` (relative). rows: series, period, value, vintage."""
    if earlier >= later:
        raise ValueError("earlier vintage must come before later")

    def snap(cut):
        best = {}
        for r in rows:
            if str(r["vintage"]) <= cut:
                k = (r["series"], r["period"])
                if k not in best or str(r["vintage"]) > str(best[k]["vintage"]):
                    best[k] = r
        return best
    a, b = snap(earlier), snap(later)
    out = []
    for k in sorted(b):
        if k in a:
            va, vb = float(a[k]["value"]), float(b[k]["value"])
            rel = abs(vb - va) / max(abs(va), 1e-12)
            if rel > tol:
                out.append({"series": k[0], "period": k[1], "before": va, "after": vb, "relative_change": round(rel, 6),
                            "earlier_vintage": a[k]["vintage"], "later_vintage": b[k]["vintage"]})
    return out


def contribution_pace(ytd_cents: int, annual_limit_cents: int = ANNUAL_LIMIT_2026_CENTS, paydays_left: int = 26) -> dict:
    """Even per-payday contribution (whole cents) that reaches the annual limit without going over."""
    for v in (ytd_cents, annual_limit_cents, paydays_left):
        if type(v) is not int or v < 0:
            raise ValueError("amounts are whole cents and paydays a non-negative integer")
    remaining = max(0, annual_limit_cents - ytd_cents)
    if paydays_left == 0:
        return {"remaining_cents": remaining, "per_payday_cents": 0, "last_payday_cents": 0, "reached": remaining == 0,
                "note": "no paydays left this year"}
    per = remaining // paydays_left
    last = remaining - per * (paydays_left - 1)
    return {"remaining_cents": remaining, "per_payday_cents": per, "last_payday_cents": last, "paydays_left": paydays_left,
            "reached": remaining == 0, "over_limit_cents": max(0, ytd_cents - annual_limit_cents),
            "note": "Even split rounded down; the last payday carries the leftover cents. " + ILLUSTRATION}


def lifecycle_glide_compare(l_funds: pd.DataFrame, horizon_years: int) -> pd.DataFrame:
    """Trailing 1y/3y return and years-to-target for each L fund; marks the L fund nearest the horizon."""
    p = _clean(l_funds)
    cols = [c for c in p if str(c).startswith("L ")]
    if not cols:
        raise ValueError("no L fund columns (expected names like 'L 2040')")
    year = p.index[-1].year
    rows = []
    for c in cols:
        target = 0 if c.strip() == "L Income" else int(str(c).split()[1])
        rows.append({"fund": c, "target_year": target or None, "years_to_target": (target - year) if target else 0,
                     "r1y": _ret(p[c], 252), "r3y": _ret(p[c], 756)})
    df = pd.DataFrame(rows).set_index("fund")
    goal = year + int(horizon_years)
    dist = (df["target_year"].fillna(year) - goal).abs()
    df["nearest_horizon"] = dist == dist.min()
    return df


def claim_source_audit(claims: list[dict], manifest: dict) -> list:
    """Every claim must cite a manifest entry with an https source and a vintage date."""
    out = []
    for c in claims:
        mid = c.get("manifest_id")
        row = manifest.get(mid) if mid else None
        problems = []
        if row is None:
            problems.append("no manifest entry")
        else:
            if not str(row.get("source", "")).startswith("https://"):
                problems.append("source is not an https link")
            try:
                date.fromisoformat(str(row.get("vintage", ""))[:10])
            except ValueError:
                problems.append("missing or bad vintage date")
            if c.get("field") and c["field"] not in row.get("values", {}):
                problems.append(f"field {c['field']!r} not in the source values")
        hits = lint_label(str(c.get("text", "")))
        if hits:
            problems.append("overclaiming wording: " + ", ".join(h["term"] for h in hits))
        out.append({"claim": c.get("text", "")[:120], "manifest_id": mid, "ok": not problems, "problems": problems})
    return out


def fund_spread_matrix(prices: pd.DataFrame, window: int) -> dict:
    """Pairwise difference in trailing return (row fund minus column fund) over `window` sessions."""
    p = _clean(prices)
    r = {f: _ret(p[f], window) for f in FUNDS if f in p}
    funds = [f for f, v in r.items() if v is not None]
    m = {a: {b: (r[a] - r[b]) for b in funds} for a in funds}
    widest = max(combinations(funds, 2), key=lambda ab: abs(r[ab[0]] - r[ab[1]])) if len(funds) > 1 else None
    return {"window": window, "returns": {f: r[f] for f in funds}, "matrix": m,
            "widest_pair": list(widest) if widest else None}


def drawdown_recovery_sessions(prices: pd.DataFrame, fund: str, min_depth: float = 0.05) -> list[dict]:
    """Peak-to-trough drawdowns of at least `min_depth` and how many sessions the share price took to recover."""
    s = _clean(prices)[fund].dropna()
    out, peak_i, peak_v, trough_i, trough_v = [], 0, None, None, None
    vals, idx = s.to_numpy(), s.index
    for i, v in enumerate(vals):
        if peak_v is None or v >= peak_v:
            if trough_v is not None and (peak_v - trough_v) / peak_v >= min_depth:
                out.append({"peak": idx[peak_i].date().isoformat(), "trough": idx[trough_i].date().isoformat(),
                            "recovered": idx[i].date().isoformat(), "depth": round((trough_v - peak_v) / peak_v, 4),
                            "sessions_down": trough_i - peak_i, "sessions_to_recover": i - trough_i})
            peak_i, peak_v, trough_i, trough_v = i, v, None, None
        elif trough_v is None or v < trough_v:
            trough_i, trough_v = i, v
    if trough_v is not None and (peak_v - trough_v) / peak_v >= min_depth:
        out.append({"peak": idx[peak_i].date().isoformat(), "trough": idx[trough_i].date().isoformat(), "recovered": None,
                    "depth": round((trough_v - peak_v) / peak_v, 4), "sessions_down": trough_i - peak_i,
                    "sessions_to_recover": None})
    return out


# ---------------------------------------------------------------- improvements (helpers wired into the app)
def i_benchmark_column(monthly: pd.DataFrame) -> str | None:
    """The I Fund benchmark column, whatever the vendor calls it this year."""
    return next((c for c in I_BENCHMARK_COLUMNS if c in monthly), None)


def i_benchmark_label(month: str) -> str:
    """Period-correct I Fund benchmark name: EAFE through Oct 2024, then the new ACWI IMI ex US ex China/HK index."""
    return I_BENCHMARK_BEFORE if str(month)[:7] <= I_FUND_BREAK[:7] else I_BENCHMARK_AFTER


def bootstrap_band(prices: pd.DataFrame, fund: str, window: int = 21, seed: int = 0, block: int = 3, reps: int = 400) -> dict | None:
    """Circular-block bootstrap interval of the mean 21-session return (last 60 windows) for the reflection card."""
    s = _clean(prices)[fund].dropna()
    if fund == "I":
        s = s.loc[s.index > pd.Timestamp(I_FUND_BREAK)]
    chunks = [float(s.iloc[i + window] / s.iloc[i] - 1) for i in range(0, len(s) - window, window)][-60:]
    if len(chunks) < 12:
        return None
    b = bootstrap(chunks, seed, min(block, len(chunks)), reps)
    return {"fund": fund, "low": b["interval"][0], "high": b["interval"][1], "windows": len(chunks), "seed": seed,
            "block": b["block"], "method": b["method"].replace("fictional ", "")}


def lint_rendered(text: str) -> list[dict]:
    """Run lint_label over rendered page text (tags stripped)."""
    import re
    plain = re.sub(r"<[^>]+>", " ", text)
    return lint_label(plain)


def benchmark_gaps(monthly: pd.DataFrame, columns=("U.S. Aggregate Index", "S&P 500", "DJ TSM")) -> list[str]:
    """Months missing from a monthly frame (or with a blank benchmark), so a gap is shown instead of dropped."""
    if monthly is None or "month" not in monthly or monthly.empty:
        return []
    months = pd.PeriodIndex(monthly["month"].astype(str), freq="M")
    full = pd.period_range(months.min(), months.max(), freq="M")
    missing = sorted(set(map(str, full)) - set(map(str, months)))
    cols = [c for c in (*columns, i_benchmark_column(monthly)) if c and c in monthly]
    blank = monthly.loc[monthly[cols].isna().any(axis=1), "month"].astype(str).tolist() if cols else []
    return sorted(set(missing) | set(blank))


def guard_price_pull(frame: pd.DataFrame) -> dict:
    """Live-ingest guard: positive finite prices, unique increasing dates, no >25% one-session jumps outside G."""
    if frame.empty:
        raise ValueError("empty price pull")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique and increasing")
    num = frame.select_dtypes("number")
    if (num <= 0).any().any() or not num.apply(lambda c: c.dropna().map(math.isfinite).all()).all():
        raise ValueError("prices must be positive and finite")
    jumps = num.pct_change(fill_method=None).abs()
    bad = [(c, str(jumps[c].idxmax().date())) for c in num if jumps[c].max() > 0.25]
    if bad:
        raise ValueError(f"implausible one-session jump: {bad[:3]}")
    return {"validated_rows": len(frame), "columns": list(num.columns)}


SYNCED_MARKERS = ("Mobile Documents", "iCloud Drive", "iCloudDrive", "Dropbox", "OneDrive", "Google Drive", "GoogleDrive", "Box Sync", "CloudStorage")


def synced_folder_warning(folder) -> str | None:
    """`tsp build` warning when the report folder sits inside a cloud-synced folder (reports stay local)."""
    p = str(Path(folder).expanduser().resolve())
    hit = next((m for m in SYNCED_MARKERS if m.lower() in p.lower()), None)
    return (f"Warning: the build output folder {p} is inside a synced folder ({hit}). Reports may be uploaded; "
            "set TSP_DIST_DIR to a local folder.") if hit else None


def load_topics(path: Path | None = None):
    """Configurable news topics (data/news_topics.json); falls back to the built-in topic map."""
    import re

    from tsppredictor.reflection import TOPICS
    path = path or Path(__file__).with_name("data") / "news_topics.json"
    try:
        raw = json.loads(Path(path).read_text())
        topics = tuple((t["label"], re.compile(t["pattern"], re.I), tuple(t["funds"]), t["mechanism"]) for t in raw)
        return topics or TOPICS
    except (OSError, ValueError, KeyError, TypeError, re.error):
        return TOPICS


def feed_health(cache: dict | None) -> list[dict]:
    """Per-feed last good fetch and consecutive failures, recorded by refresh_news."""
    from tsppredictor.reflection import FEEDS
    feeds = (cache or {}).get("feeds", {}) if isinstance(cache, dict) else {}
    health = (cache or {}).get("health", {}) if isinstance(cache, dict) else {}
    out = []
    for key, (name, url, _) in FEEDS.items():
        r, h = feeds.get(key) or {}, health.get(key) or {}
        out.append({"feed": name, "url": url, "last_good_at": h.get("last_good_at") or r.get("retrieved_at"),
                    "failures": int(h.get("failures", 0)), "last_error": h.get("last_error")})
    return out


def about_inventory(manifest: dict) -> list[dict]:
    """Data vintages for an About page: each source with its retrieved date and row count."""
    rows = []
    for key, v in sorted((manifest or {}).items()):
        if isinstance(v, dict):
            rows.append({"source": key, "retrieved": v.get("retrieved") or v.get("vintage") or v.get("as_of"),
                         "rows": v.get("rows"), "sha256": (v.get("sha256") or "")[:12]})
    return rows


# ---------------------------------------------------------------- add-on pages (offline HTML, written locally)
CSS = ("body{font-family:-apple-system,system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1b2430}"
       "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #e3e8ef;padding:6px;text-align:right}"
       "td:first-child,th:first-child{text-align:left}.muted{color:#5b6777;font-size:13px}h1{font-size:22px}")


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head>"
            f"<body><h1>{html.escape(title)}</h1>{body}<p class='muted'>{ILLUSTRATION} Generated offline from local TSP share prices.</p></body></html>")


def _pct(v):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.2f}%"


def _table(df: pd.DataFrame, fmt=_pct) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or "", *df.columns])
    body = "".join("<tr><td>" + html.escape(str(i)) + "</td>" + "".join(
        f"<td>{fmt(v) if isinstance(v, float | int) and not isinstance(v, bool) else html.escape(str(v))}</td>" for v in r) + "</tr>"
        for i, r in zip(df.index, df.itertuples(index=False)))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def quarter_close_notebook(prices: pd.DataFrame, today=None) -> str:
    p = _clean(prices)
    t = pd.Timestamp(today or p.index[-1])
    tab = reflection_window_table(p, (5, 21, 63))[["r5", "r21", "r63"]]
    tab.columns = ["5 sessions", "21 sessions", "63 sessions (quarter)"]
    dd = {f: (drawdown_recovery_sessions(p, f) or [None])[-1] for f in ("C", "S", "I") if f in p}
    lines = "".join(f"<li>{f}: latest drawdown {_pct(d['depth'])} from {d['peak']}" + (f", recovered in {d['sessions_to_recover']} sessions" if d and d['recovered'] else ", not yet recovered") + "</li>"
                    for f, d in dd.items() if d)
    return _page(f"Quarter close notebook · {t.year} Q{(t.month - 1) // 3 + 1}",
                 f"<h2>Fund returns</h2>{_table(tab)}<h2>Drawdowns</h2><ul>{lines or '<li>No drawdown of 5% or more.</li>'}</ul>")


def reflection_digest_draft(prices: pd.DataFrame, news_rows: list[dict] | None = None) -> str:
    """A weekly summary saved as a local draft file for Chris. Never sent anywhere."""
    tab = reflection_window_table(prices, (5, 21))
    lines = [f"Weekly TSP reflection draft (week ending {_clean(prices).index[-1].date()}). DRAFT: not sent.", ""]
    for f, r in tab.iterrows():
        lines.append(f"- {f}: {_pct(r['r5'])} this week, {_pct(r['r21'])} over 21 sessions" + (f" ({_pct(r['vs_g21'])} vs G)" if r["vs_g21"] is not None and not pd.isna(r["vs_g21"]) else ""))
    if news_rows:
        lines += ["", "Context headlines (not signals):"] + [f"- {n.get('date')}: {n.get('title')}" for n in news_rows[:5]]
    lines += ["", ILLUSTRATION]
    return "\n".join(lines)


def stability_vs_growth(prices: pd.DataFrame, windows=(21, 63, 252)) -> str:
    tab = reflection_window_table(prices, windows)
    cols = [f"vs_g{w}" for w in windows]
    t = tab.loc[[f for f in ("C", "S", "I", "F") if f in tab.index], cols]
    t.columns = [f"vs G, {w} sessions" for w in windows]
    return _page("Stability vs growth: each fund against G", _table(t))


def payday_planner(ytd_cents: int, paydays_left: int, limit_cents: int = ANNUAL_LIMIT_2026_CENTS) -> str:
    p = contribution_pace(ytd_cents, limit_cents, paydays_left)
    rows = "".join(f"<tr><td>Payday {i + 1}</td><td>${(p['last_payday_cents'] if i == paydays_left - 1 else p['per_payday_cents']) / 100:,.2f}</td></tr>" for i in range(paydays_left))
    return _page("Payday contribution planner", f"<p>Remaining to the ${limit_cents / 100:,.0f} limit: <b>${p['remaining_cents'] / 100:,.2f}</b></p><table><tr><th>Payday</th><th>Contribution</th></tr>{rows}</table>")


def fomc_overlay_svg(prices: pd.DataFrame, fund: str, fomc_days: list[str], width: int = 900, height: int = 260) -> str:
    s = _clean(prices)[fund].dropna().iloc[-252:]
    if len(s) < 2:
        raise ValueError("not enough prices")
    lo, hi = float(s.min()), float(s.max())
    x = lambda i: 30 + i * (width - 40) / (len(s) - 1)  # noqa: E731
    y = lambda v: height - 20 - (v - lo) / ((hi - lo) or 1) * (height - 40)  # noqa: E731
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for i, v in enumerate(s))
    pos = {d.date().isoformat(): i for i, d in enumerate(s.index)}
    marks = "".join(f"<line x1='{x(pos[d]):.1f}' x2='{x(pos[d]):.1f}' y1='10' y2='{height - 20}' stroke='#c0392b' stroke-dasharray='4 3'><title>FOMC {d}</title></line>"
                    for d in fomc_days if d in pos)
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}'><path d='{path}' fill='none' stroke='#1f4e79' stroke-width='2'/>{marks}</svg>"


def real_return_lens(prices: pd.DataFrame, cpi: dict[str, float], months: int = 12) -> dict:
    """Inflation-adjusted trailing return per fund using a CPI level series {YYYY-MM: index}."""
    keys = sorted(cpi)
    if len(keys) <= months:
        raise ValueError("CPI series too short")
    infl = cpi[keys[-1]] / cpi[keys[-1 - months]] - 1
    out = {}
    for f in FUNDS:
        if f in prices:
            r = _ret(_clean(prices)[f], months * 21)
            out[f] = None if r is None else (1 + r) / (1 + infl) - 1
    return {"inflation": infl, "real": out, "cpi_from": keys[-1 - months], "cpi_to": keys[-1]}


def revision_heat_strip(revisions: list[dict]) -> str:
    """SVG strip, one cell per revised period, colour by size of revision."""
    cells = []
    for i, r in enumerate(revisions):
        a = min(1.0, abs(r["relative_change"]) * 50)
        cells.append(f"<rect x='{i * 22}' y='0' width='20' height='30' fill='rgba(192,57,43,{a:.2f})'><title>{html.escape(str(r['period']))}: {r['relative_change']:.4%}</title></rect>")
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {max(1, len(cells)) * 22} 30'>{''.join(cells)}</svg>"


def fund_lineage_poster(lineage_rows: list[dict]) -> str:
    items = "".join(f"<li><b>{html.escape(str(r['point']))}</b>: {html.escape(str(r['provenance'] or 'unknown source'))} <span class='muted'>({r['status']})</span></li>" for r in lineage_rows)
    return _page("Fund data lineage", f"<ol>{items}</ol>")


def lab_fixture(name: str, rows: list[dict], source_url: str, captured: str) -> dict:
    """A new tests/fixtures/daily_lab case built from a public capture, with provenance."""
    if not source_url.startswith("https://"):
        raise ValueError("fixtures must cite an https public source")
    date.fromisoformat(captured)
    payload = {"name": name, "source": source_url, "captured": captured, "rows": rows}
    import hashlib
    payload["sha256"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return payload


def retirement_year_simulator(l_funds: pd.DataFrame, horizon_years: int, monthly_cents: int, start_cents: int = 0) -> dict:
    """Illustrative future balance per L fund, compounding each fund's own trailing 3y annualised return."""
    g = lifecycle_glide_compare(l_funds, horizon_years)
    out = {}
    for f, r in g.iterrows():
        if r["r3y"] is None or pd.isna(r["r3y"]):
            continue
        annual = (1 + r["r3y"]) ** (1 / 3) - 1
        m = (1 + annual) ** (1 / 12) - 1
        bal = start_cents / 100
        for _ in range(int(horizon_years) * 12):
            bal = bal * (1 + m) + monthly_cents / 100
        out[f] = {"assumed_annual": annual, "balance": round(bal, 2)}
    return {"horizon_years": horizon_years, "results": out, "label": ILLUSTRATION}


def now_et() -> datetime:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))
