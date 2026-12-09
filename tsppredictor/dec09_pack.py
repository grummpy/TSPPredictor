"""Dec 9, 2026 idea pack: a scoreboard footnote for every chart, fold-length disclosure, regime label
confidence, ensemble weight history, a cached vintage replay, journal search, source-tier tooltips, the
README honesty checklist (tests/test_dec09_pack.py), fold stability, rolling rule hit rates, a stale-data
gate for signals, the retired L fund overlay, and offline add-ons (quarterly review PDF, do-nothing explorer,
retirement-year L fund picker, event study browser, journal timeline, Obsidian export checker).

Educational decision support, not financial advice. Offline and deterministic.
"""
from __future__ import annotations

import hashlib
import html
import json
import textwrap
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, NOT_ADVICE
from tsppredictor.dec03_pack import _page, _table
from tsppredictor.dec08_pack import BASELINE_NAMES, simple_pdf, what_if_hold

ET = ZoneInfo("America/New_York")
SNAPSHOT_MAX_AGE_DAYS = 7
ACTIVE_L = ("L Income", "L 2030", "L 2035", "L 2040", "L 2045", "L 2050", "L 2055", "L 2060", "L 2065", "L 2070", "L 2075")


class StaleSnapshotError(RuntimeError):
    """Raised when share prices are too old to show a signal."""


# ---------------------------------------------------------------- improvements
def scoreboard_footnote(rows: Iterable[Mapping]) -> str:
    """I1: the baselines a chart is compared against, as one footnote line."""
    keys = []
    for r in rows:
        for k in (r.get("versus") or {}):
            if k not in keys:
                keys.append(k)
    if not keys:
        return "No baseline comparison is available for this chart."
    return "Compared out of sample against: " + ", ".join(BASELINE_NAMES.get(k, k) for k in keys) + ". Historical backtest, not a forecast."


def fold_lengths(dates: Iterable, retrain_points: list[int]) -> list[dict]:
    """I2: how long each walk-forward test fold is (from walk_forward_models()['retrain_points'])."""
    idx = pd.DatetimeIndex(list(dates))
    bounds = list(retrain_points) + [len(idx)]
    rows = []
    for i, start in enumerate(retrain_points):
        end = bounds[i + 1] - 1
        if end < start:
            continue
        a, b = idx[start], idx[end]
        months = (b.year - a.year) * 12 + (b.month - a.month) + 1
        rows.append({"fold": i + 1, "start": a.date().isoformat(), "end": b.date().isoformat(), "sessions": end - start + 1, "months": months})
    return rows


def fold_disclosure(rows: list[Mapping]) -> str:
    if not rows:
        return "No walk-forward folds."
    m = [r["months"] for r in rows]
    return f"{len(rows)} folds, {min(m)} to {max(m)} months each (median {int(np.median(m))})."


def regime_label_confidence(frame: pd.DataFrame, seed: int = 0) -> pd.Series:
    """I4: the posterior probability behind each walk-forward GMM regime label (same refits as walk_forward_gmm)."""
    from sklearn.mixture import GaussianMixture

    cols = ["c_rv63", "c_dd", "spread_10y_3m", "vol_level"]
    work = frame[cols].replace([np.inf, -np.inf], np.nan).dropna()
    conf = pd.Series(np.nan, index=frame.index, dtype=float)
    if len(work) < 400:
        return conf
    for year in sorted(set(work.index.year)):
        train, test = work[work.index.year < year], work[work.index.year == year]
        if len(train) < 400 or test.empty:
            continue
        model = GaussianMixture(n_components=3, covariance_type="full", random_state=seed, n_init=1, reg_covar=1e-5, max_iter=200)
        model.fit(train.to_numpy(dtype=float))
        conf.loc[test.index] = model.predict_proba(test.to_numpy(dtype=float)).max(axis=1)
    return conf


def regime_confidence_label(conf: pd.Series) -> str:
    c = conf.dropna()
    if c.empty:
        return "Regime label confidence: not available."
    v = float(c.iloc[-1])
    return f"Regime label confidence on {c.index[-1].date()}: {v:.0%}" + (" (low; treat the label as uncertain)" if v < 0.6 else "")


def ensemble_weight_history(weights: np.ndarray, dates: Iterable, funds: Iterable[str] = FUNDS) -> list[dict]:
    """I5: month-end average ensemble weight per fund, for a chart of how weights shifted."""
    frame = pd.DataFrame(np.asarray(weights, dtype=float), index=pd.DatetimeIndex(list(dates)), columns=list(funds))
    monthly = frame.groupby(frame.index.to_period("M")).mean().dropna(how="all")
    return [{"month": str(p), **{f: round(float(v), 4) for f, v in row.items()}} for p, row in monthly.iterrows()]


def _replay_key(snapshot: Path, first_print: Mapping) -> str:
    h = hashlib.sha256((Path(snapshot) / "MANIFEST.csv").read_bytes())
    for k in sorted(first_print or {}):
        h.update(k.encode() + pd.util.hash_pandas_object(first_print[k], index=False).values.tobytes())
    return h.hexdigest()[:24]


def cached_replay(cache: Path, snapshot: Path | None = None, first_print: Mapping | None = None, run=None) -> dict:
    """I6: vintage replay with a cache keyed by the snapshot manifest and the first-print data, so a repeat
    run is instant and a data change always reruns."""
    from tsppredictor.connectors.alfred import load_cached_first_print
    from tsppredictor.paths import snapshot_dir

    snapshot = Path(snapshot) if snapshot else snapshot_dir()
    first_print = load_cached_first_print() if first_print is None else first_print
    key = _replay_key(snapshot, first_print)
    path = Path(cache) / f"vintage-replay-{key}.json"
    if path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "cache": "hit", "key": key}
    if run is None:
        from tsppredictor.vintage_replay import replay as run
    result = run(first_print=first_print)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, default=float), encoding="utf-8")
    return {**result, "cache": "miss", "key": key}


def search_journal(entries: Iterable[Mapping], query: str) -> list[dict]:
    """I7: keyword filter. Every word must appear in the reason, tags, fund or date (case-insensitive)."""
    words = [w for w in query.lower().split() if w]
    out = []
    for e in entries:
        hay = " ".join([str(e.get("reason", "")), " ".join(e.get("tags", []) or []), str(e.get("fund", "")), str(e.get("date", ""))]).lower()
        if all(w in hay for w in words):
            out.append(dict(e))
    return out


def source_tier_tooltip(path: str) -> str:
    """I8: hover text with the license tier (A/B/C) and source of a snapshot file."""
    from tsppredictor.dec04_pack import license_tier

    tier, who = license_tier(path)
    meaning = {"A": "bundled in the repo", "B": "local copy with attribution, not committed", "C": "fetch locally, never bundle"}.get(tier, "check SOURCES.md")
    return f"Tier {tier}: {who} ({meaning})."


# ---------------------------------------------------------------- functions
def fold_stability_score(excess: np.ndarray, retrain_points: list[int], cv_limit: float = 1.0) -> dict:
    """F1: how much the average excess return varies from fold to fold."""
    x = np.asarray(excess, dtype=float)
    bounds = list(retrain_points) + [len(x)]
    means = [float(np.nanmean(x[a:b])) for a, b in zip(bounds[:-1], bounds[1:], strict=False) if b > a and np.isfinite(x[a:b]).any()]
    if len(means) < 2:
        return {"folds": len(means), "mean": None, "std": None, "cv": None, "label": "too few folds"}
    mu, sd = float(np.mean(means)), float(np.std(means, ddof=1))
    cv = abs(sd / mu) if mu else float("inf")
    return {"folds": len(means), "fold_means": [round(m, 6) for m in means], "mean": round(mu, 6), "std": round(sd, 6),
            "cv": None if not np.isfinite(cv) else round(cv, 3), "label": "stable" if np.isfinite(cv) and cv <= cv_limit else "unstable"}


def rolling_hit_rate(chosen: Iterable, labels: Iterable, window: int = 12) -> pd.Series:
    """F4: rolling share of decisions where a rule's pick was the realized best fund (labels None are skipped)."""
    hits = [np.nan if lab is None else float(c == lab) for c, lab in zip(chosen, labels, strict=False)]
    return pd.Series(hits, dtype=float).rolling(window, min_periods=max(3, window // 2)).mean()


def snapshot_age_gate(as_of: str | date, now: datetime | None = None, max_days: int = SNAPSHOT_MAX_AGE_DAYS) -> int:
    """F7: refuse to show a signal when the latest share price is more than ``max_days`` Eastern calendar days
    old. Returns the age when fresh enough; raises StaleSnapshotError otherwise."""
    now = now or datetime.now(ET)
    d = date.fromisoformat(str(as_of)[:10]) if not isinstance(as_of, date) else as_of
    age = (now.astimezone(ET).date() - d).days
    if age < 0:
        raise StaleSnapshotError(f"Share prices are dated {d}, after today; no signal is shown.")
    if age > max_days:
        raise StaleSnapshotError(f"Share prices are {age} days old (limit {max_days}); no signal is shown. Run tsp update, then tsp build.")
    return age


def l_fund_glide_overlay(retired: pd.DataFrame, monthly: pd.DataFrame, compare: str = "L Income") -> list[dict]:
    """F10: each retired L fund against ``compare`` (L Income by default) over the months both report:
    compounded return and the final-year difference, from TSP-published monthly returns."""
    rows = []
    act = monthly.set_index(monthly["month"].astype(str))[compare] if compare in monthly else None
    if act is None:
        return rows
    for col in [c for c in retired.columns if c != "month"]:
        r = retired.set_index(retired["month"].astype(str))[col]
        both = pd.concat({"retired": pd.to_numeric(r, errors="coerce"), "active": pd.to_numeric(act, errors="coerce")}, axis=1).dropna()
        if both.empty:
            continue
        growth = (1 + both / 100).prod() - 1
        last12 = (1 + both.iloc[-12:] / 100).prod() - 1
        rows.append({"retired_fund": col, "compare": compare, "first": both.index[0], "last": both.index[-1], "months": int(len(both)),
                     "retired_total": round(float(growth["retired"]), 4), "compare_total": round(float(growth["active"]), 4),
                     "last_12m_gap": round(float(last12["retired"] - last12["active"]), 4)})
    return rows


# ---------------------------------------------------------------- add-ons
def quarterly_review_pdf(prices: pd.DataFrame, quarter: str, entries: Iterable[Mapping] = (), path: Path | None = None) -> bytes:
    """A1: one-page quarterly review PDF: each fund's quarter return from share prices plus your journal count."""
    q = pd.Period(quarter, "Q")
    px = prices.sort_index()
    inq = px.loc[q.start_time:q.end_time]
    before = px.loc[:q.start_time - pd.Timedelta(days=1)]
    lines = [f"Quarter {q} (sessions {len(inq)})", ""]
    for f in [f for f in FUNDS if f in px]:
        if len(inq) and len(before) and np.isfinite(before[f].iloc[-1]) and np.isfinite(inq[f].iloc[-1]):
            lines.append(f"{f} Fund: {(inq[f].iloc[-1] / before[f].iloc[-1] - 1) * 100:+.2f}%")
        else:
            lines.append(f"{f} Fund: not available")
    n = sum(1 for e in entries if q.start_time.date().isoformat() <= str(e.get("date")) <= q.end_time.date().isoformat())
    lines += ["", f"Journal entries this quarter: {n}", "", *textwrap.wrap(NOT_ADVICE, 100)]
    data = simple_pdf(lines, f"TSP quarterly review {q}")
    if path:
        Path(path).write_bytes(data)
    return data


def do_nothing_explorer(prices: pd.DataFrame, start: str) -> str:
    """A3: holding each fund from ``start`` (Dec 8 what_if_hold for every fund)."""
    rows = []
    for f in [f for f in FUNDS if f in prices]:
        r = what_if_hold(prices, f, start)
        if r["available"]:
            rows.append({"fund": f, "from": r["from"], "to": r["to"], "total": f"{r['total_return'] * 100:+.1f}%",
                         "yearly": "" if r["cagr"] is None else f"{r['cagr'] * 100:+.2f}%", "worst drop": f"{r['max_drawdown'] * 100:.1f}%"})
    return _page(f"Do Nothing Since {start}", _table(rows), "Holding one fund with no transfers.")


def l_fund_for_year(year: int, today: date | None = None) -> dict:
    """A4: the L fund whose target date is closest to the year you expect to need the money (TSP's rule of thumb).
    Years already reached or within the L Income range map to L Income."""
    today = today or date.today()
    targets = [int(c.split()[1]) for c in ACTIVE_L if c != "L Income"]
    if year < min(targets) - 2 or year <= today.year:
        pick = "L Income"
    elif year > max(targets):
        pick = f"L {max(targets)}"
    else:
        pick = f"L {min(targets, key=lambda t: (abs(t - year), t))}"
    return {"year": year, "fund": pick, "note": "Closest target date; L funds are in 5-year steps. Educational only, not advice.",
            "source": "https://www.tsp.gov/funds-lifecycle/"}


def event_study_browser(events: pd.DataFrame, category: str | None = None) -> str:
    """A6: browse events.csv by category with dates, titles and sources."""
    ev = events if category is None else events[events["category"] == category]
    cats = sorted(events["category"].dropna().unique())
    rows = [{"date": r.event_date, "category": r.category, "title": r.title,
             "source": f"{r.source_name}"} for r in ev.sort_values("event_date").itertuples()]
    nav = "<p>Categories: " + " | ".join(html.escape(c) for c in cats) + "</p>"
    return _page("Event Study Browser" + (f": {category}" if category else ""), nav + _table(rows), "Small samples; each event is different.")


def journal_timeline(entries: Iterable[Mapping]) -> str:
    """A7: journal entries on a month-by-month timeline."""
    by = {}
    for e in sorted(entries, key=lambda e: str(e["date"])):
        by.setdefault(str(e["date"])[:7], []).append(e)
    if not by:
        return _page("Journal Timeline", "<p>No entries yet.</p>")
    parts = []
    for month, items in by.items():
        lis = "".join(f"<li><b>{html.escape(str(e['date']))}</b> {html.escape(e['fund'])} (confidence {float(e.get('confidence', 0)):.2f}) "
                      f"{html.escape(str(e.get('reason', '')))}</li>" for e in items)
        parts.append(f"<h2>{month}</h2><ul>{lis}</ul>")
    return _page("Journal Timeline", "".join(parts))


def obsidian_export_check(vault: Path, entries: Iterable[Mapping], folder: str = "TSP Journal") -> dict:
    """A10: check an Obsidian export: every journal entry has its note, ids in front matter match, no strays."""
    target = Path(vault) / folder
    expected = {}
    for e in entries:
        expected[f"TSP entry {hashlib.sha256(str(e['id']).encode('utf-8')).hexdigest()}.md"] = str(e["id"])
    present = {p.name: p for p in target.glob("*.md")} if target.exists() else {}
    missing = sorted(n for n in expected if n not in present)
    strays = sorted(n for n in present if n not in expected)
    wrong = []
    for name, eid in expected.items():
        if name in present:
            head = present[name].read_text(encoding="utf-8").split("---")[1] if present[name].read_text(encoding="utf-8").startswith("---") else ""
            if f"id: {eid}" not in head:
                wrong.append(name)
    return {"ok": not (missing or strays or wrong), "notes": len(present), "entries": len(expected),
            "missing": missing, "strays": strays, "id_mismatch": wrong}


def write_addon_pages(out: Path, *, prices: pd.DataFrame, events: pd.DataFrame, entries: list[Mapping], quarter: str, start: str) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {"do-nothing.html": do_nothing_explorer(prices, start), "event-browser.html": event_study_browser(events),
             "journal-timeline.html": journal_timeline(entries)}
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    quarterly_review_pdf(prices, quarter, entries, out / f"quarterly-review-{quarter}.pdf")
    return sorted([*pages, f"quarterly-review-{quarter}.pdf"])
