"""Dec 14, 2026 idea pack: TSP Predictor section (improvements, functions, add-ons, connectors).

Educational decision support, not financial advice. Offline and deterministic: nothing in this module makes a
network call, reads a TSP account, sends anything, or invents a number. Every figure comes from the bundled
TSP.gov snapshot, a file you point at, or a rule quoted from the regulation named beside it. Example inputs
(a salary, a withdrawal size) are labelled as examples and are yours to replace.
"""
from __future__ import annotations

import html
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import FUNDS
from tsppredictor.dec03_pack import _page, _table
from tsppredictor.dec13_pack import (
    EDU,
    TRADING_DAYS,
    manifest_hashes,
    verify_manifest_hash,
)

PACKAGE_DIR = Path(__file__).resolve().parent
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _esc(v) -> str:
    return html.escape(str(v))


# ================================================================ improvements
# ---- I2 reflection card: "Why this is not a forecast"
WHY_NOT_FORECAST = (
    "These figures describe what already happened to real TSP share prices. They do not say what a fund will do next, "
    "and a pattern that held in the past is not evidence that it will hold again. Nothing on this card is advice, "
    "or the odds that a transfer will help."
)


def why_not_forecast_html() -> str:
    """I2: the disclosure shown under the Fund reflection title (keyboard friendly: a <details>, not a hover tip)."""
    return f"<details class='why-not-forecast'><summary>Why this is not a forecast</summary><p>{_esc(WHY_NOT_FORECAST)}</p></details>"


# ---- I3 journal insight streaks
def _month_no(s: str) -> int:
    y, m = s[:7].split("-")
    return int(y) * 12 + int(m) - 1


def journal_streaks(entries: Iterable[Mapping], scores: Mapping[str, Mapping] | None = None, today: date | None = None,
                    small_sample: int = 10) -> dict:
    """I3: habit streaks from the journal. 'Month streak' = consecutive calendar months with at least one entry.
    'Right run' = consecutive self-scored 'right' calls, newest first; 'wrong' breaks it, 'unclear' and 'too_early'
    are skipped (neither a win nor a loss). A streak measures a habit, never skill."""
    today = today or date.today()
    rows = sorted(({"id": str(e.get("id", "")), "date": str(e["date"])} for e in entries), key=lambda r: (r["date"], r["id"]))
    months = sorted({_month_no(r["date"]) for r in rows})
    longest = cur = 0
    prev = None
    for m in months:
        cur = cur + 1 if prev is not None and m == prev + 1 else 1
        longest = max(longest, cur)
        prev = m
    now_no = today.year * 12 + today.month - 1
    active = bool(months) and months[-1] >= now_no - 1
    current = cur if months else 0
    if months and not active:
        current = 0
    scores = scores or {}
    verdicts = [scores[r["id"]]["result"] for r in rows if r["id"] in scores and scores[r["id"]].get("result") in ("right", "wrong")]
    best = run = 0
    for v in verdicts:
        run = run + 1 if v == "right" else 0
        best = max(best, run)
    now_run = 0
    for v in reversed(verdicts):
        if v != "right":
            break
        now_run += 1
    return {"entries": len(rows), "months_logged": len(months), "current_month_streak": current, "longest_month_streak": longest,
            "streak_active": active, "scored_calls": len(verdicts), "current_right_run": now_run, "longest_right_run": best,
            "small_sample": len(verdicts) < small_sample,
            "note": "A streak shows a habit, not skill. A short run of right calls is luck as often as judgment."}


# ---- I4 calendar effects table, sortable
CAL_SORT_KEYS = ("month", "fund", "mean_excess", "t_stat", "n")
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def calendar_effects_rows(prices: pd.DataFrame, sort_by: str = "mean_excess", descending: bool = True, min_n: int = 15) -> list[dict]:
    """I4: the month-of-year excess-over-G cells from studies.seasonality(), sorted by any column. Missing values sort
    last whichever way you sort, ties fall back to (month, fund), and thin cells (n below min_n) are flagged."""
    from tsppredictor.studies import seasonality

    if sort_by not in CAL_SORT_KEYS:
        raise ValueError(f"sort_by must be one of {', '.join(CAL_SORT_KEYS)}")
    cells = seasonality(prices)["cells"]
    have = [c for c in cells if c.get(sort_by) is not None]
    miss = [c for c in cells if c.get(sort_by) is None]
    have.sort(key=lambda c: (c["month"], c["fund"]))
    have.sort(key=lambda c: c[sort_by], reverse=descending)
    miss.sort(key=lambda c: (c["month"], c["fund"]))
    return [{"month": MONTH_NAMES[c["month"] - 1], "fund": c["fund"],
             "mean_excess_pct": None if c["mean_excess"] is None else round(c["mean_excess"] * 100, 3),
             "t_stat": c["t_stat"], "years": c["n"], "flag": "thin sample" if c["n"] < min_n else ""} for c in have + miss]


def calendar_effects_page(prices: pd.DataFrame, sort_by: str = "mean_excess", descending: bool = True) -> str:
    from tsppredictor.studies import seasonality

    warn = seasonality(prices).get("warning", "")
    note = f"Sorted by {sort_by} ({'high to low' if descending else 'low to high'}). {warn} A sorted list always puts the luckiest cells first."
    return _page("Calendar effects, sortable", _table(calendar_effects_rows(prices, sort_by, descending)), note)


# ---- I5 walk-forward fold visualizer
def fold_visualizer_svg(dates: Iterable, retrain_points: list[int], h: int, lag: int, width: int = 900, height: int = 110) -> str:
    """I5: one strip across the history: the initial training-only span, then each walk-forward test fold in
    alternating shades. The purge-and-embargo gap that keeps labels from leaking is stated in sessions."""
    from tsppredictor.dec09_pack import fold_disclosure, fold_lengths

    idx = pd.DatetimeIndex(list(dates))
    rows = fold_lengths(idx, retrain_points)
    if len(idx) < 2 or not rows:
        return "<p>No walk-forward folds to draw.</p>"
    t0, t1 = idx[0].value, idx[-1].value
    x = lambda ts: 10 + (pd.Timestamp(ts).value - t0) / max(1, t1 - t0) * (width - 20)  # noqa: E731
    first_x = x(rows[0]["start"])
    parts = [f"<rect x='10' y='30' width='{first_x - 10:.1f}' height='34' fill='#d6dde8'><title>Initial training only, no predictions</title></rect>"]
    for i, r in enumerate(rows):
        a, b = x(r["start"]), x(r["end"])
        parts.append(f"<rect x='{a:.1f}' y='30' width='{max(1.0, b - a):.1f}' height='34' fill='{'#2f6db5' if i % 2 else '#7fb0e6'}'>"
                     f"<title>Fold {r['fold']}: {r['start']} to {r['end']} ({r['sessions']} sessions)</title></rect>")
    for year in range(idx[0].year + 1, idx[-1].year + 1):
        xv = x(pd.Timestamp(year, 1, 1))
        parts.append(f"<line x1='{xv:.1f}' x2='{xv:.1f}' y1='64' y2='72' stroke='#555'/><text x='{xv:.1f}' y='84' font-size='10' text-anchor='middle'>{year}</text>")
    gap = 2 * (h + lag) + 1
    label = f"{fold_disclosure(rows)} Each fold is trained only on data {gap} sessions before it starts (purge plus embargo, h={h}, lag={lag})."
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(label)}'>" + "".join(parts)
            + f"<text x='10' y='18' font-size='12'>{_esc(label)}</text></svg>")


# ---- I6 data-freshness color scale
FRESHNESS = {
    "fresh": {"color": "#1b7f3b", "symbol": "OK", "label": "Fresh"},
    "aging": {"color": "#9a5b00", "symbol": "~", "label": "Aging"},
    "stale": {"color": "#b3261e", "symbol": "X", "label": "Stale"},
    "unknown": {"color": "#555555", "symbol": "?", "label": "Undated"},
}


def freshness_level(age_days: int | None, limit_days: int) -> dict:
    """I6: fresh up to half the limit, aging up to the limit, stale beyond it. Colour is never the only signal:
    every level also carries a text label and a symbol. Missing or future-dated ages are 'unknown', never 'fresh'."""
    if limit_days <= 0:
        raise ValueError("limit_days must be positive")
    if age_days is None or age_days < 0:
        key = "unknown"
    elif age_days <= limit_days / 2:
        key = "fresh"
    elif age_days <= limit_days:
        key = "aging"
    else:
        key = "stale"
    return {"level": key, "age_days": age_days, "limit_days": limit_days, **FRESHNESS[key]}


def freshness_chip(age_days: int | None, limit_days: int) -> str:
    f = freshness_level(age_days, limit_days)
    age = "no usable date" if f["level"] == "unknown" else f"{age_days} d old, limit {limit_days} d"
    return (f"<span class='fresh-chip fresh-{f['level']}' style='color:#fff;background:{f['color']};padding:1px 6px;border-radius:4px'>"
            f"{_esc(f['symbol'])} {_esc(f['label'])} ({_esc(age)})</span>")


def price_freshness(last_price_date: date | str, now: datetime | None = None, limit: int = 4) -> dict:
    """I6: the same scale for the share-price snapshot (Eastern calendar days, limit 4 as in the reflection card)."""
    from tsppredictor.dec08_pack import price_age_days

    stamp = pd.Timestamp(last_price_date).date().isoformat() if not isinstance(last_price_date, str) else last_price_date
    return freshness_level(price_age_days(stamp, now), limit)


def freshness_board_html(rows: Iterable[Mapping]) -> str:
    """I6: macro staleness rows (dec04.macro_staleness_table) with the colour scale."""
    body = "".join(f"<tr><td>{_esc(r['series'])}</td><td>{_esc(r['last'])}</td><td>{freshness_chip(r['age_days'], r['limit_days'])}</td></tr>"
                   for r in rows)
    return f"<table><tr><th>Series</th><th>Last observation</th><th>Freshness</th></tr>{body}</table>"


# ---- I7 provenance hash footer
def chart_footer(sources: Iterable[str], hashes: Mapping[str, str] | None = None, root: Path | None = None) -> str:
    """I7: a footer naming each source file with its manifest hash and whether the file on disk still matches.
    A file that is not in the manifest, or not on disk, is never reported as verified."""
    hashes = manifest_hashes() if hashes is None else hashes
    items = []
    for src in sources:
        h = hashes.get(src)
        if h is None:
            status = "not in MANIFEST, unverified"
        else:
            ok = verify_manifest_hash(src, hashes, root)
            status = "file not present, not verified" if ok is None else ("verified" if ok else "HASH MISMATCH")
        items.append(f"{_esc(src)} sha256:{_esc(h or '?')} ({status})")
    return "<footer class='provenance-footer'><small>Data: " + "; ".join(items) + ".</small></footer>"


def with_provenance_footer(page_html: str, sources: Iterable[str], hashes: Mapping[str, str] | None = None, root: Path | None = None) -> str:
    foot = chart_footer(sources, hashes, root)
    return page_html.replace("</body>", foot + "</body>", 1) if "</body>" in page_html else page_html + foot


# ---- I9 baseline selector (and the shared portfolio engine)
BASELINE_PRESETS = {"C": {"C": 1.0}, "G": {"G": 1.0}, "L2050": {"L2050": 1.0}, "60/40": {"C": 0.6, "G": 0.4}}
BASELINE_CHOICES = ("C", "L2050", "G", "60/40", "custom")
REBALANCE_RULES = ("never", "monthly", "quarterly", "annual")


def _weights(choice, custom: Mapping[str, float] | None, columns) -> dict[str, float]:
    if choice == "custom":
        w = dict(custom or {})
    elif choice in BASELINE_PRESETS:
        w = dict(BASELINE_PRESETS[choice])
    elif isinstance(choice, Mapping):
        w = dict(choice)
    else:
        raise ValueError(f"baseline must be one of {', '.join(BASELINE_CHOICES)}")
    if not w:
        raise ValueError("custom baseline needs weights, e.g. {'C': 0.5, 'S': 0.25, 'G': 0.25}")
    for k, v in w.items():
        if k not in columns:
            raise ValueError(f"unknown fund {k!r}; available: {', '.join(map(str, columns))}")
        if not np.isfinite(v) or v < 0:
            raise ValueError("weights must be finite and not negative")
    if abs(sum(w.values()) - 1.0) > 1e-6:
        raise ValueError(f"weights must add up to 1 (they add up to {sum(w.values()):.4f})")
    return {k: float(v) for k, v in w.items() if v > 0}


def _rebalance_flags(index: pd.DatetimeIndex, rule: str) -> np.ndarray:
    if rule not in REBALANCE_RULES:
        raise ValueError(f"rebalance must be one of {', '.join(REBALANCE_RULES)}")
    flags = np.zeros(len(index), dtype=bool)
    if rule == "never":
        return flags
    key = {"monthly": index.to_period("M"), "quarterly": index.to_period("Q"), "annual": index.to_period("Y")}[rule].asi8
    flags[1:] = key[1:] != key[:-1]
    return flags


def _clean_window(prices: pd.DataFrame, cols: list[str], start=None, end=None) -> pd.DataFrame:
    sub = prices[cols].astype(float)
    valid = sub.notna().all(axis=1) & sub.gt(0).all(axis=1)
    if not valid.any():
        raise ValueError("no date has a price for every fund asked for")
    sub = sub.loc[valid.idxmax():]
    if start is not None:
        sub = sub.loc[pd.Timestamp(start):]
    if end is not None:
        sub = sub.loc[:pd.Timestamp(end)]
    if len(sub) < 2:
        raise ValueError("not enough sessions in that window")
    if sub.isna().any().any() or (sub <= 0).any().any():
        raise ValueError("a gap in the prices inside the window; refusing to bridge it")
    return sub


def _simulate(sub: pd.DataFrame, target: Mapping[str, float], rule: str) -> dict:
    cols = list(target)
    tgt = np.array([target[c] for c in cols])
    rets = sub[cols].pct_change().to_numpy()
    flags = _rebalance_flags(sub.index, rule)
    val = tgt.copy()
    wealth = np.ones(len(sub))
    n_reb = 0
    max_drift = 0.0
    per_month: dict[str, int] = {}
    for i in range(1, len(sub)):
        if flags[i]:
            val = val.sum() * tgt
            n_reb += 1
            key = sub.index[i - 1].strftime("%Y-%m")
            per_month[key] = per_month.get(key, 0) + 1
        val = val * (1.0 + rets[i])
        total = val.sum()
        wealth[i] = total
        max_drift = max(max_drift, float(np.abs(val / total - tgt).max()))
    return {"wealth": pd.Series(wealth, index=sub.index), "rebalances": n_reb, "max_per_month": max(per_month.values(), default=0),
            "final_weights": {c: round(float(v / val.sum()), 4) for c, v in zip(cols, val)}, "max_drift": round(max_drift, 4)}


def baseline_wealth(prices: pd.DataFrame, choice="C", custom: Mapping[str, float] | None = None, rebalance: str = "monthly",
                    start=None) -> pd.Series:
    """I9: growth of 1 for a baseline on real share prices: C, L2050, G, 60/40 (C and G) or custom weights.
    Mixes reset on the rule you pick. History starts when every fund in the mix has a price."""
    w = _weights(choice, custom, prices.columns)
    rule = rebalance if len(w) > 1 else "never"
    return _simulate(_clean_window(prices, list(w), start), w, rule)["wealth"]


def _summary(wealth: pd.Series) -> dict:
    years = (wealth.index[-1] - wealth.index[0]).days / 365.25
    peak = wealth.cummax()
    return {"start": str(wealth.index[0].date()), "end": str(wealth.index[-1].date()), "years": round(years, 2),
            "growth_of_1": round(float(wealth.iloc[-1]), 4),
            "cagr_pct": round(((float(wealth.iloc[-1])) ** (1 / years) - 1) * 100, 3) if years > 0 else None,
            "max_drawdown_pct": round(float((wealth / peak - 1).min()) * 100, 2)}


def baseline_selector(prices: pd.DataFrame, choices: Iterable[str] = ("C", "L2050", "G", "60/40"), custom: Mapping[str, float] | None = None,
                      rebalance: str = "monthly") -> dict:
    """I9: every chosen baseline on the same dates (the latest start among them), so the numbers compare fairly."""
    series = {c: baseline_wealth(prices, c, custom, rebalance) for c in choices}
    start = max(s.index[0] for s in series.values())
    out = {}
    for c, s in series.items():
        s = s.loc[start:]
        out[c] = _summary(s / s.iloc[0])
    return {"common_start": str(start.date()), "rebalance": rebalance, "baselines": out, "note": EDU}


# ---- I10 cached-news expiry countdown
def _human(hours: float) -> str:
    if hours >= 48:
        return f"{hours / 24:.1f} days"
    return f"{hours:.1f} hours"


def news_expiry_countdown(cache: Mapping | None, now: datetime) -> list[dict]:
    """I10: for each feed, how long the cached retrieval stays usable (48 hours) and when its oldest still-shown
    headline ages out (21 days). Uses the limits in reflection.py, so it cannot drift from the page."""
    from tsppredictor.reflection import FEEDS, NEWS_AGE_DAYS, NEWS_CACHE_MAX_AGE_HOURS

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    feeds = (cache or {}).get("feeds") if isinstance(cache, Mapping) else None
    out = []
    for source, (name, _url, _x) in FEEDS.items():
        rec = feeds.get(source) if isinstance(feeds, Mapping) else None
        row = {"feed": name, "state": "not loaded", "retrieved_at": None, "cache_hours_left": None, "next_headline_days_left": None,
               "text": f"{name}: not loaded. Run tsp reflection-news to fetch."}
        try:
            got = datetime.fromisoformat(rec["retrieved_at"]) if isinstance(rec, Mapping) else None
        except (KeyError, TypeError, ValueError):
            got = None
        if got is not None:
            age_h = (now - got).total_seconds() / 3600
            row["retrieved_at"] = got.isoformat()
            if age_h < 0:
                row.update(state="future-dated", text=f"{name}: retrieval time is in the future, so it is not trusted.")
            elif age_h > NEWS_CACHE_MAX_AGE_HOURS:
                row.update(state="expired", cache_hours_left=0.0,
                           text=f"{name}: cache expired {_human(age_h - NEWS_CACHE_MAX_AGE_HOURS)} ago. Refresh to see headlines.")
            else:
                left = NEWS_CACHE_MAX_AGE_HOURS - age_h
                days = []
                for item in rec.get("rows", []):
                    try:
                        pub = datetime.fromisoformat(item["published_at"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    d = NEWS_AGE_DAYS - (now - pub).total_seconds() / 86400
                    if 0 <= (now - pub).total_seconds() and d > 0:
                        days.append(d)
                nxt = min(days) if days else None
                row.update(state="loaded", cache_hours_left=round(left, 2), next_headline_days_left=None if nxt is None else round(nxt, 2),
                           text=f"{name}: cache usable for {_human(left)} more"
                                + (f"; oldest shown headline ages out in {_human(nxt * 24)}." if nxt is not None else "; no headlines in window."))
        out.append(row)
    return out


# ================================================================ functions
# ---- F5 rebalance what-if (static, no advice)
def rebalance_what_if(prices: pd.DataFrame, weights: Mapping[str, float], start: str, end: str | None = None) -> dict:
    """F5: what a hypothetical mix would have done on real share prices if it drifted (never rebalanced) versus was reset
    monthly, quarterly or annually. Counts the rebalance events each rule implies and the most in any one month.
    It does not say what to hold; whether a rebalance uses one of your two unrestricted monthly transfers is for you to
    check against the TSP rules."""
    w = _weights("custom", weights, prices.columns)
    sub = _clean_window(prices, list(w), start, end)
    results = {}
    for rule in REBALANCE_RULES:
        r = _simulate(sub, w, rule)
        results[rule] = {"growth_of_1": round(float(r["wealth"].iloc[-1]), 4), "rebalance_events": r["rebalances"],
                         "most_events_in_one_month": r["max_per_month"], "max_drift_from_target": r["max_drift"],
                         "final_weights": r["final_weights"]}
    return {"target": w, "start": str(sub.index[0].date()), "end": str(sub.index[-1].date()), "results": results,
            "note": "Static what-if on past prices, no fees or taxes modelled. " + EDU}


# ---- F6 rolling Sharpe against baselines
def rolling_sharpe_vs_baselines(prices: pd.DataFrame, subject, window: int = 252, baselines: Iterable[str] = ("C", "L2050", "60/40")) -> pd.DataFrame:
    """F6: rolling annualised Sharpe (excess return over G) of a fund, or of any wealth series you pass in, next to the
    same measure for each baseline, on the same dates. Extends the Dec 13 view, which compared funds with G only."""
    if window < 20:
        raise ValueError("window must be at least 20 sessions")
    if "G" not in prices:
        raise ValueError("prices need a G column as the risk-free proxy")
    names = list(baselines)
    if "G" in names or "custom" in names:
        raise ValueError("G is the risk-free proxy and custom needs weights; pick C, L2050 or 60/40")
    cols: dict[str, pd.Series] = {}
    cols[str(subject) if isinstance(subject, str) else (subject.name or "strategy")] = (
        prices[subject].astype(float) if isinstance(subject, str) else pd.Series(subject, dtype=float))
    for b in names:
        cols[f"baseline {b}"] = baseline_wealth(prices, b)
    frame = pd.DataFrame(cols).dropna()
    rg = prices["G"].astype(float).reindex(frame.index).pct_change()
    ex = frame.pct_change().sub(rg, axis=0)
    out = ex.rolling(window).mean() / ex.rolling(window).std(ddof=1).replace(0, np.nan) * np.sqrt(TRADING_DAYS)
    out = out.dropna(how="all")
    out.attrs["note"] = f"Rolling {window}-session Sharpe versus G on the dates all series share. {EDU}"
    return out


def line_chart_svg(frame: pd.DataFrame, title: str, width: int = 900, height: int = 260) -> str:
    """Small dependency-free line chart; every series is named in the legend and the y range is printed."""
    if frame.empty:
        return "<p>No data to draw.</p>"
    lo, hi = float(np.nanmin(frame.to_numpy())), float(np.nanmax(frame.to_numpy()))
    span = (hi - lo) or 1.0
    palette = ("#1f4e9c", "#c0392b", "#1b7f3b", "#9a5b00", "#6c3483")
    n = len(frame)
    parts, legend = [], []
    for k, col in enumerate(frame.columns):
        pts = " ".join(f"{40 + i / max(1, n - 1) * (width - 60):.1f},{height - 40 - (v - lo) / span * (height - 80):.1f}"
                       for i, v in enumerate(frame[col].to_numpy()) if np.isfinite(v) and i % max(1, n // 600) == 0)
        parts.append(f"<polyline fill='none' stroke='{palette[k % len(palette)]}' stroke-width='1.4' points='{pts}'/>")
        legend.append(f"<text x='{50 + k * 190}' y='{height - 8}' font-size='11' fill='{palette[k % len(palette)]}'>{_esc(col)}</text>")
    axis = (f"<text x='4' y='{height - 40}' font-size='10'>{lo:.2f}</text><text x='4' y='44' font-size='10'>{hi:.2f}</text>"
            f"<text x='40' y='{height - 24}' font-size='10'>{frame.index[0].date()}</text>"
            f"<text x='{width - 100}' y='{height - 24}' font-size='10'>{frame.index[-1].date()}</text>")
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(title)}'><text x='40' y='20' font-size='13'>{_esc(title)}</text>"
            + "".join(parts) + axis + "".join(legend) + "</svg>")


# ================================================================ add-ons
# ---- A4 historical withdrawal sandbox
def _cents(x) -> int:
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def withdrawal_sandbox(monthly: pd.DataFrame, fund: str, start_month: str, balance_cents: int, monthly_withdrawal_cents: int,
                       months: int | None = None) -> dict:
    """A4: replay one real stretch of history. Each month the fund's published TSP return is applied, then the withdrawal
    comes out (whole cents). It stops at depletion, at the end of history, or at a missing month (never bridged).
    No taxes, RMDs, fees or TSP withdrawal rules are modelled; this is one past path, not a forecast."""
    if balance_cents <= 0 or monthly_withdrawal_cents < 0:
        raise ValueError("balance must be positive and the withdrawal not negative")
    col = f"{fund} Fund" if len(fund) == 1 else fund
    if col not in monthly:
        raise ValueError(f"unknown fund {fund!r}")
    ser = monthly.set_index("month")[col]
    if start_month not in ser.index:
        raise ValueError(f"{start_month} is not in the monthly history")
    pos = list(ser.index).index(start_month)
    bal, path, status, lasted = balance_cents, [], "survived", 0
    for k, (m, r) in enumerate(ser.iloc[pos:].items()):
        if months is not None and k >= months:
            break
        if pd.isna(r):
            status = "stopped at a missing month"
            break
        bal = _cents(bal * (1 + Decimal(str(r)) / 100)) - monthly_withdrawal_cents
        lasted += 1
        path.append({"month": m, "balance_cents": max(bal, 0)})
        if bal <= 0:
            status, bal = "depleted", 0
            break
    else:
        if months is None or lasted < months:
            status = "ran out of history"
    return {"fund": fund, "start_month": start_month, "months": lasted, "status": status, "ending_cents": bal, "path": path,
            "note": "One historical path with no taxes or TSP rules. " + EDU}


def withdrawal_sweep(monthly: pd.DataFrame, fund: str, balance_cents: int, monthly_withdrawal_cents: int, years: int, small_sample: int = 10) -> dict:
    """A4: run the sandbox from every start month that has a full run of history, and report how many paths lasted.
    Overlapping windows share most of their months, so the count of independent paths is about history / horizon."""
    horizon = years * 12
    col = f"{fund} Fund" if len(fund) == 1 else fund
    ser = monthly.set_index("month")[col]
    ok_starts = []
    vals = ser.to_numpy(dtype=float)
    for i in range(len(vals) - horizon + 1):
        if np.isfinite(vals[i:i + horizon]).all():
            ok_starts.append(ser.index[i])
    results = [withdrawal_sandbox(monthly, fund, s, balance_cents, monthly_withdrawal_cents, horizon) for s in ok_starts]
    lasted = [r for r in results if r["status"] != "depleted"]
    worst = min(results, key=lambda r: (r["months"], r["ending_cents"])) if results else None
    indep = int(len(vals) // horizon)
    return {"fund": fund, "years": years, "start_months_tested": len(results), "paths_lasting": len(lasted),
            "paths_depleted": len(results) - len(lasted), "approx_independent_paths": indep, "small_sample": indep < small_sample,
            "worst_start": None if worst is None else {"start": worst["start_month"], "months": worst["months"], "status": worst["status"]},
            "note": "Counts of what happened in overlapping slices of real history. They are not probabilities of future success. " + EDU}


# ---- A5 agency match checker
CFR_SOURCE = "https://www.ecfr.gov/current/title-5/chapter-VI/part-1600/subpart-C/section-1600.19"
CFR_VERIFIED = "2026-12-14"
MATCH_SYSTEMS = ("FERS", "BRS", "CSRS")


def _pct_cents(base_cents: int, pct) -> int:
    return _cents(Decimal(base_cents) * Decimal(str(pct)) / 100)


def match_check(basic_pay_cents: int, employee_pct: float, system: str = "FERS", days_of_service: int | None = None) -> dict:
    """A5: what the agency adds for a given employee contribution, per 5 CFR 1600.19: 1% automatic, plus the contribution up
    to 3% of basic pay, plus half of the part between 3% and 5%. FERS is eligible at once. BRS gets the 1% after 60 days and
    the match after 2 years and a day (pass days_of_service to apply this). CSRS gets no agency contributions.
    Special and incentive pay is outside this checker; the match is only on basic pay. Whole cents, annual figures."""
    from tsppredictor.dec01_pack import ANNUAL_LIMIT_2026_CENTS

    sys_ = system.upper()
    if sys_ not in MATCH_SYSTEMS:
        raise ValueError(f"system must be one of {', '.join(MATCH_SYSTEMS)}")
    if basic_pay_cents <= 0 or not 0 <= employee_pct <= 100:
        raise ValueError("basic pay must be positive and the percentage between 0 and 100")
    pct = Decimal(str(employee_pct))
    mine = _pct_cents(basic_pay_cents, pct)

    def match_pct(p: Decimal) -> Decimal:
        return min(p, Decimal(3)) + (min(max(p, Decimal(3)), Decimal(5)) - Decimal(3)) / 2

    auto_ok = match_ok = sys_ != "CSRS"
    reasons = [] if sys_ != "CSRS" else ["CSRS participants do not receive agency automatic or matching contributions."]
    if sys_ == "BRS" and days_of_service is not None:
        auto_ok = days_of_service >= 60
        match_ok = days_of_service > 2 * 365
        if not auto_ok:
            reasons.append("BRS automatic 1% starts after 60 days of service.")
        if not match_ok:
            reasons.append("BRS matching starts after 2 years and one day of service.")
    auto = _pct_cents(basic_pay_cents, 1) if auto_ok else 0
    match = _pct_cents(basic_pay_cents, match_pct(pct)) if match_ok else 0
    full = _pct_cents(basic_pay_cents, match_pct(Decimal(5))) if match_ok else 0
    return {"system": sys_, "basic_pay_cents": basic_pay_cents, "employee_pct": float(pct), "employee_cents": mine,
            "agency_automatic_cents": auto, "agency_match_cents": match, "agency_total_cents": auto + match,
            "match_missed_cents": full - match, "pct_for_full_match": 5 if match_ok else None,
            "over_annual_limit": mine > ANNUAL_LIMIT_2026_CENTS, "annual_limit_cents": ANNUAL_LIMIT_2026_CENTS,
            "reasons": reasons, "source": CFR_SOURCE, "source_checked": CFR_VERIFIED,
            "note": "Illustrates the published rule on the pay you enter. Not advice; confirm with your payroll office. " + EDU}


# ---- A10 glossary pop-ups
_SKIP_TAGS = ("a", "abbr", "script", "style", "code", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "title")


def _aliases(term: str) -> list[str]:
    m = re.match(r"^(.*?)\s*\((.+)\)\s*$", term)
    return [m.group(1), m.group(2)] if m else [term]


def glossary_tooltips(page_html: str, glossary: Mapping[str, str] | None = None) -> str:
    """A10: wrap the first use of each glossary term in a keyboard-focusable <abbr title="definition">. Text inside links,
    headings, code and existing abbreviations is left alone, and markup is never altered."""
    from tsppredictor.dec08_pack import GLOSSARY

    gl = dict(GLOSSARY if glossary is None else glossary)
    alias_to_key = {}
    for key in gl:
        for a in _aliases(key):
            alias_to_key[a.lower()] = key
    if not alias_to_key:
        return page_html
    pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in sorted(alias_to_key, key=len, reverse=True)) + r")(?![\w-])", re.I)
    done: set[str] = set()
    stack: list[str] = []
    out = []
    for part in re.split(r"(<[^>]*>)", page_html):
        if part.startswith("<") and part.endswith(">"):
            tag = re.match(r"</?\s*([a-zA-Z0-9]+)", part)
            if tag and tag.group(1).lower() in _SKIP_TAGS and not part.endswith("/>"):
                name = tag.group(1).lower()
                if part.startswith("</"):
                    if name in stack:
                        stack.remove(name)
                else:
                    stack.append(name)
            out.append(part)
            continue
        if stack or not part.strip():
            out.append(part)
            continue

        def repl(m):
            key = alias_to_key[m.group(1).lower()]
            if key in done:
                return m.group(0)
            done.add(key)
            return f"<abbr tabindex='0' title='{_esc(gl[key])}'>{m.group(0)}</abbr>"

        out.append(pattern.sub(repl, part))
    return "".join(out)


# ================================================================ connectors (local files only, no network)
def deep_links(port: int = 8765, host: str = "127.0.0.1", template: Path | None = None) -> list[dict]:
    """C6: a link straight to each section of the local dashboard (for Master Chief, a launcher or a bookmark). The ids are
    read from the page template's own navigation so they cannot drift. Loopback hosts only: this never builds a LAN or
    public URL."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError("deep links are for the local dashboard only; host must be loopback")
    if not 1 <= int(port) <= 65535:
        raise ValueError("port out of range")
    text = (template or PACKAGE_DIR / "report" / "templates" / "index.html.j2").read_text(encoding="utf-8")
    base = f"http://{'[::1]' if host == '::1' else host}:{int(port)}/"
    return [{"id": pid, "label": label.strip(), "url": f"{base}#{pid}"}
            for pid, label in re.findall(r'<button[^>]*data-page="([a-z0-9-]+)"[^>]*>([^<]+)</button>', text)]


def ha_tile(user_dir: Path, last_price_date: date | str, now: datetime | None = None) -> dict:
    """C10: the facts a Home Assistant tile can show, from local files only: how fresh the share prices are, how many of the
    two unrestricted monthly transfers your own diary says were used, and when the count resets. No balances, no holdings,
    nothing sent. Write it where Home Assistant can read it with write_ha_tile()."""
    from zoneinfo import ZoneInfo

    from tsppredictor.dec04_pack import next_ift_reset
    from tsppredictor.journal_insights import ift_month_summary

    now = now or datetime.now(ZoneInfo("America/New_York"))
    fresh = price_freshness(last_price_date, now)
    month = now.strftime("%Y-%m")
    ift = ift_month_summary(Path(user_dir), month)
    reset = next_ift_reset(now.date())
    return {"state": fresh["label"], "attributes": {
        "prices_through": str(last_price_date)[:10], "price_age_days": fresh["age_days"], "freshness": fresh["level"],
        "unrestricted_transfers_used": ift["unrestricted_used"], "unrestricted_transfers_left": ift["unrestricted_left"],
        "transfers_reset_on": reset["first_business_day"], "generated_at": now.isoformat(timespec="seconds"),
        "disclaimer": "Educational only, not advice. Historical share prices, not live."}}


def ha_sensor_yaml(json_path: str) -> str:
    """C10: a Home Assistant command_line sensor that reads the tile file. Paste it into your configuration by hand."""
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", json_path):
        raise ValueError("json_path may only contain letters, digits, _ . / -")
    keys = ["prices_through", "price_age_days", "freshness", "unrestricted_transfers_used", "unrestricted_transfers_left",
            "transfers_reset_on", "generated_at", "disclaimer"]
    return ("# Review, then paste into configuration.yaml. Not tested against a live Home Assistant here.\n"
            "command_line:\n  - sensor:\n      name: TSP Predictor\n"
            f"      command: \"cat {json_path}\"\n      scan_interval: 3600\n"
            "      value_template: \"{{ value_json.state }}\"\n"
            "      json_attributes:\n" + "".join(f"        - {k}\n" for k in keys))


def write_ha_tile(out: Path, user_dir: Path, last_price_date, ha_path: str = "/config/www/tsp-tile.json", now: datetime | None = None) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tsp-tile.json").write_text(json.dumps(ha_tile(user_dir, last_price_date, now), indent=1), encoding="utf-8")
    (out / "ha-tsp-sensor.yaml").write_text(ha_sensor_yaml(ha_path), encoding="utf-8")
    return ["ha-tsp-sensor.yaml", "tsp-tile.json"]


# ================================================================ page writer
def write_addon_pages(out: Path, *, snap, user_dir: Path, now: datetime | None = None) -> list[str]:
    """Write the Dec 14 pages offline into a folder you name. Each chart page carries the provenance footer.
    Inputs marked 'example' are placeholders for you to replace, not data."""
    from tsppredictor import dec13_pack as d13
    from tsppredictor.dec04_pack import macro_staleness_table
    from tsppredictor.models.ml import retrain_start_points

    now = now or datetime.now(UTC)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    daily = snap.daily
    prices = daily[list(FUNDS)]
    px = daily
    src_d, src_m = "tsp_daily_share_prices.csv", "tsp_monthly_returns_pct.csv"
    pages: dict[str, str] = {}
    pages["calendar-effects.html"] = with_provenance_footer(calendar_effects_page(prices), [src_d])
    pages["freshness-board.html"] = with_provenance_footer(_page("Data freshness", f"<p>Share prices: {freshness_chip(price_freshness(str(daily.index[-1].date()), now).get('age_days'), 4)}</p>"
                                                                   + freshness_board_html(macro_staleness_table()), "Fresh up to half the limit, aging to the limit, stale beyond it."), [src_d])
    spec = {"h": 21, "lag": 1}
    pages["fold-visualizer.html"] = with_provenance_footer(_page("Walk-forward folds (daily, h=21, lag=1)", fold_visualizer_svg(
        daily.index, retrain_start_points(daily.index, spec["h"], spec["lag"], "daily"), **spec),
        "Fold layout from the same function the build uses; price dates stand in for the feature dates."), [src_d])
    sel = baseline_selector(px)
    pages["baseline-selector.html"] = with_provenance_footer(_page("Baseline selector", _table([{"baseline": k, **v} for k, v in sel["baselines"].items()]),
                                                                    f"All baselines start {sel['common_start']} (the latest start among them)."), [src_d])
    wi = rebalance_what_if(prices, {"C": 0.6, "G": 0.4}, "2005-01-03")
    pages["rebalance-what-if.html"] = with_provenance_footer(_page("Rebalance what-if (example mix 60% C / 40% G)", _table(
        [{"rule": k, **{a: b for a, b in v.items() if a != "final_weights"}, "final_weights": json.dumps(v["final_weights"])} for k, v in wi["results"].items()]),
        wi["note"]), [src_d])
    rs = rolling_sharpe_vs_baselines(px, "S")
    pages["rolling-sharpe-baselines.html"] = with_provenance_footer(_page("Rolling Sharpe, S Fund vs baselines", line_chart_svg(rs, "Rolling 252-session Sharpe over G"), rs.attrs["note"]), [src_d])
    sw = withdrawal_sweep(snap.monthly, "C", 10_000_000, 50_000, 20)
    pages["withdrawal-sandbox.html"] = with_provenance_footer(_page("Withdrawal sandbox (example: $100,000, $500 a month, 20 years, C Fund)",
                                                                      _table([{k: json.dumps(v) if isinstance(v, dict) else v for k, v in sw.items() if k != "note"}]), sw["note"]), [src_m])
    mc = match_check(8_000_000, 3, "FERS")
    pages["match-check.html"] = _page("Agency match checker (example: $80,000 basic pay, 3%, FERS)", _table([{k: v for k, v in mc.items() if k != "note"}]),
                                      f"{mc['note']} Source: {mc['source']} checked {mc['source_checked']}.")
    pages["deep-links.html"] = _page("Dashboard deep links (local only)", _table(deep_links()), "Start the dashboard with tsp serve first.")
    from tsppredictor.data.reflection_news import load_cached_news

    pages["news-countdown.html"] = _page("Cached news expiry", "<ul>" + "".join(f"<li>{_esc(r['text'])}</li>" for r in news_expiry_countdown(load_cached_news(), now)) + "</ul>")
    pages["drawdown-overlay-footer.html"] = with_provenance_footer(_page("C Fund drawdown overlay", d13.drawdown_overlay_svg(prices, "C"), EDU), [src_d])
    for name, text in pages.items():
        (out / name).write_text(glossary_tooltips(text), encoding="utf-8")
    written = sorted(pages) + write_ha_tile(out, user_dir, str(daily.index[-1].date()), now=now.astimezone())
    return sorted(written)
