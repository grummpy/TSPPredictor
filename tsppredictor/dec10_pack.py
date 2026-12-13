"""Dec 10, 2026 idea pack: journal outcome reminders, a plain-words deflated Sharpe tooltip, oldest-first
stale macro alarm, neutral styling for small-sample verdicts, a Fed/BLS news filter, the noon ET cutoff
countdown, a bootstrap interval report, regime history, journal hit rate by tag, rule text lookup, the retired
L fund note, and offline add-ons (sibling tool links and chips, journal calibration chart with Brier score,
rule backtest gallery, Nova voice briefing script).

Educational decision support, not financial advice. Offline and deterministic: nothing here makes a network
call, reads a TSP account, or sends anything. Sibling-tool links only point at the other repos; no balances.
"""
from __future__ import annotations

import html
import inspect
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.dec03_pack import _page
from tsppredictor.dec08_pack import BASELINE_NAMES
from tsppredictor.journal_insights import entry_outcome

ET = ZoneInfo("America/New_York")
SCORES_FILE = "journal_scores.jsonl"
SCORE_RESULTS = ("right", "wrong", "unclear", "too_early")  # too_early: Dec 13 I3 outcome tag
SMALL_SAMPLE = 10
SNAPSHOT_RULES = Path(__file__).resolve().parent.parent / "data" / "snapshot" / "rules"


# ---------------------------------------------------------------- improvements
def read_scores(user_dir: Path) -> dict[str, dict]:
    """Latest self-score per journal entry id (append-only file; last line for an id wins)."""
    path = Path(user_dir) / SCORES_FILE
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["id"])] = row
    return out


def mark_scored(user_dir: Path, entry_id: str, result: str, note: str = "") -> dict:
    """I1: record your own score for a journal call (append only; never edits the journal)."""
    if result not in SCORE_RESULTS:
        raise ValueError(f"result must be one of {', '.join(SCORE_RESULTS)}")
    if not str(entry_id).strip():
        raise ValueError("entry id is required")
    row = {"id": str(entry_id), "result": result, "note": note.strip()[:500],
           "scored_at": datetime.now(UTC).isoformat(timespec="seconds")}
    path = Path(user_dir) / SCORES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def outcome_reminders(entries: Iterable[Mapping], today: date, scored: Mapping[str, object] | Iterable[str] = (),
                      prices: pd.DataFrame | None = None, days: int = 30) -> list[dict]:
    """I1: journal calls at least ``days`` calendar days old that you have not scored yet, oldest first.

    When prices are given, each reminder carries the computed 21-session outcome to look at while scoring.
    """
    done = set(scored)
    out = []
    for e in entries:
        d = date.fromisoformat(str(e["date"])[:10])
        age = (today - d).days
        if age < days or e.get("id") in done:
            continue
        row = {"id": e.get("id"), "date": d.isoformat(), "fund": e.get("fund"), "age_days": age,
               "prompt": f"Score your {e.get('fund')} call from {d:%b %d, %Y}: right, wrong, or unclear?"}
        if prices is not None:
            o = entry_outcome(e, 21, prices)
            row["outcome_21d"] = o["status"] if o["return"] is None else f"{o['return']:+.2%} vs G {o['g_return']:+.2%}"
        out.append(row)
    return sorted(out, key=lambda r: r["date"])


def deflated_sharpe_explainer(dsr: float | None, n_trials: int | None = None) -> str:
    """I2: plain words beside the 0.95 deflated Sharpe bar used by ``verdict()``."""
    trials = f" after {n_trials} strategy trials were tried" if n_trials else ""
    if dsr is None or not np.isfinite(dsr):
        return "Deflated Sharpe: not available (too few observations)."
    pct = dsr * 100
    head = (f"Deflated Sharpe {dsr:.2f}: about a {pct:.0f}% chance that this edge is more than luck{trials}. "
            "A Beat verdict needs at least 0.95, meaning at least a 95% chance.")
    tail = " This one clears that bar." if dsr >= 0.95 else " This one does not, so it cannot be called a Beat."
    return head + tail


def deflated_sharpe_tooltip(dsr: float | None, n_trials: int | None = None) -> str:
    """I2: the explainer as an accessible tooltip span."""
    text = html.escape(deflated_sharpe_explainer(dsr, n_trials))
    shown = "n/a" if dsr is None or not np.isfinite(dsr) else f"{dsr:.2f}"
    return f'<span class="dsr" title="{text}" aria-label="{text}">DSR {shown} <sup>?</sup></span>'


def stale_alarm_oldest_first(table: Iterable[Mapping]) -> list[dict]:
    """I5: stale rows from ``macro_staleness_table()``, the oldest series (most days old) first."""
    stale = [dict(r) for r in table if r.get("status") == "stale"]
    return sorted(stale, key=lambda r: (-(r.get("age_days") or 0), str(r.get("series"))))


def verdict_css_class(verdict: str, n: int | None, small: int = SMALL_SAMPLE) -> str:
    """I9: never color a small-sample verdict. Unknown or small n gets the neutral class."""
    if n is None or n < small:
        return "verdict small-sample"
    return f"verdict {re.sub(r'[^A-Za-z]', '', str(verdict))}"


def small_sample_headline_html(summary: Mapping) -> str:
    """I9: the ``small_sample_summary()`` headline, always in neutral text (no good/bad color)."""
    text = summary.get("headline") or ""
    return f'<p class="small-sample-headline" style="color:inherit">{html.escape(text)}</p>' if text else ""


NEWS_SOURCES = {"fed": "Federal Reserve", "bls": "Bureau of Labor Statistics"}


def filter_news_rows(context: Mapping, sources: Iterable[str]) -> list[dict]:
    """I10: keep only news rows from the chosen publishers ('fed', 'bls'). Context stays context."""
    want = set()
    for s in sources:
        key = str(s).lower()
        if key not in NEWS_SOURCES:
            raise ValueError(f"unknown news source {s!r}; use {', '.join(NEWS_SOURCES)}")
        want.add(NEWS_SOURCES[key])
    return [dict(r) for r in context.get("rows", []) if r.get("publisher") in want]


# ---------------------------------------------------------------- functions
def noon_cutoff_countdown(cal, now: datetime) -> dict:
    """F2: time left to the noon ET transfer cutoff, and which day a request made now would post."""
    aware = now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)
    posted = cal.posting_date(aware)
    if posted == aware.date():
        cutoff = datetime.combine(aware.date(), datetime.min.time(), tzinfo=ET).replace(hour=12)
        left = cutoff - aware
        mins = int(left.total_seconds() // 60)
        text = f"{mins // 60}h {mins % 60:02d}m to the noon ET cutoff; a request now posts today ({posted:%a %b %d})."
        return {"before_cutoff": True, "minutes_left": mins, "posts": posted.isoformat(), "text": text}
    nxt = datetime.combine(posted, datetime.min.time(), tzinfo=ET).replace(hour=12)
    return {"before_cutoff": False, "minutes_left": 0, "posts": posted.isoformat(), "next_cutoff": nxt.isoformat(),
            "text": f"Past today's cutoff or not a TSP business day; a request now posts {posted:%a %b %d}."}


def bootstrap_ci_report(today: Mapping) -> list[str]:
    """F3: the 90% block-bootstrap interval behind the latest signal's verdict, one line per baseline."""
    versus = today.get("versus") or {}
    if not versus:
        return ["No verdict in this build yet. Run tsp build."]
    lines = [f"Data as of {today.get('data_as_of', '?')}. Historical out-of-sample backtest, not a forecast."]
    for key, v in versus.items():
        if not v:
            continue
        lo, hi = v["ci90"]
        lines.append(f"vs {BASELINE_NAMES.get(key, key)}: {v['excess_cagr'] * 100:+.2f} pp/yr, 90% interval "
                     f"[{lo * 100:+.2f}, {hi * 100:+.2f}], DSR {v.get('dsr', 0):.2f} -> {v['verdict']}")
    lines.append(NOT_ADVICE)
    return lines


def regime_history(states: pd.Series, n: int = 5) -> list[dict]:
    """F4: the last ``n`` regime runs (label, start, end, sessions), newest last."""
    if n < 1:
        raise ValueError("n must be at least 1")
    s = states.dropna()
    runs: list[dict] = []
    for idx, v in s.items():
        if runs and runs[-1]["regime"] == v:
            runs[-1]["end"] = str(idx)[:10]
            runs[-1]["sessions"] += 1
        else:
            runs.append({"regime": v.item() if hasattr(v, "item") else v, "start": str(idx)[:10], "end": str(idx)[:10], "sessions": 1})
    return runs[-n:]


def journal_score_summary(entries: Iterable[Mapping], prices: pd.DataFrame, days: int = 21) -> list[dict]:
    """F5: hit rate (chosen fund beat G over ``days`` sessions) per journal tag. Untagged entries are '(none)'."""
    by: dict[str, list] = {}
    for e in entries:
        o = entry_outcome(e, days, prices)
        for tag in (e.get("tags") or ["(none)"]):
            by.setdefault(tag, []).append(o)
    out = []
    for tag, os_ in sorted(by.items()):
        done = [o for o in os_ if o["status"] == "complete"]
        hits = sum(1 for o in done if o["beat_g"])
        out.append({"tag": tag, "decisions": len(os_), "complete": len(done), "beat_g": hits,
                    "hit_rate": round(hits / len(done), 3) if done else None, "small_sample": len(done) < SMALL_SAMPLE})
    return out


def rule_text_lookup(rule_id: str, rules_dir: Path = SNAPSHOT_RULES, max_chars: int = 1200) -> dict:
    """F7: a model rule's definition (from its code docstring) or a saved official TSP rule text excerpt."""
    from tsppredictor.models.rules import RULES

    if rule_id in RULES:
        name, fn = RULES[rule_id]
        return {"id": rule_id, "kind": "model rule", "name": name, "text": inspect.getdoc(fn) or "", "source": f"tsppredictor/models/rules.py:{fn.__name__}"}
    files = sorted(Path(rules_dir).glob("*.txt"))
    for p in files:
        if p.stem == rule_id or p.stem.startswith(rule_id):
            text = p.read_text(encoding="utf-8")
            return {"id": p.stem, "kind": "official text (saved copy)", "name": p.stem, "text": text[:max_chars],
                    "truncated": len(text) > max_chars, "source": f"data/snapshot/rules/{p.name}"}
    known = sorted(RULES) + [p.stem for p in files]
    raise KeyError(f"unknown rule {rule_id!r}; known: {', '.join(known)}")


def lfund_retired_note(retired: pd.DataFrame) -> list[dict]:
    """F8: each retired L fund with the first and last month the bundled TSP file reports for it (no hard-coded dates)."""
    out = []
    for col in [c for c in retired.columns if c != "month"]:
        vals = pd.to_numeric(retired[col], errors="coerce")
        months = retired.loc[vals.notna(), "month"].astype(str)
        if months.empty:
            continue
        out.append({"fund": col, "first_month": months.iloc[0], "last_month": months.iloc[-1], "months": int(len(months)),
                    "note": f"{col} reported returns through {months.iloc[-1]}; it is retired and its money moved to L Income."})
    return out


# ---------------------------------------------------------------- add-ons
SIBLING_TOOLS = (
    {"id": "pace", "name": "Contribution Pace Glance", "repo": "grummpy/TSPContributionPaceGlance", "place": "dashboard link"},
    {"id": "review", "name": "Annual Review Packet", "repo": "grummpy/TSPAnnualReviewPacket", "place": "one-click link"},
    {"id": "reset", "name": "Election Reset Reminder", "repo": "grummpy/TSPElectionResetReminder", "place": "sidebar"},
    {"id": "yearend", "name": "Year-End Check", "repo": "grummpy/TSPYearEndContributionCheck", "place": "status chip"},
)


def sibling_tool_chips(today: date) -> list[dict]:
    """A1-A4: links to the four sibling repos, plus a date-only status chip for each (no balances read)."""
    out = []
    for t in SIBLING_TOOLS:
        chip = "open"
        if t["id"] == "reset":
            chip = "due now: re-check your election for the new year" if today.month == 1 else f"next: January {today.year + (today.month > 1)}"
        elif t["id"] == "yearend":
            chip = "in season: run the year-end check" if today.month >= 10 else "off season (runs Oct-Dec)"
        elif t["id"] == "review":
            chip = "yearly"
        out.append({**t, "url": f"https://github.com/{t['repo']}", "chip": chip})
    return out


def sibling_tools_page(today: date) -> str:
    items = "".join(
        f"<li><a href='{html.escape(c['url'])}'>{html.escape(c['name'])}</a> <span class='chip'>{html.escape(c['chip'])}</span>"
        f" <small>({html.escape(c['place'])})</small></li>" for c in sibling_tool_chips(today))
    return _page("Sibling TSP tools", f"<ul>{items}</ul>",
                 "Links only. These tools run on their own and nothing here reads or shares balances.")


def journal_brier(entries: Iterable[Mapping], prices: pd.DataFrame, days: int = 21) -> dict:
    """A5: Brier score of your stated confidence vs whether the fund beat G (0 is perfect; 0.25 is a coin flip at 50%)."""
    pairs = []
    for e in entries:
        o = entry_outcome(e, days, prices)
        if o["status"] == "complete":
            pairs.append((float(e.get("confidence", 0.0)), 1.0 if o["beat_g"] else 0.0))
    if not pairs:
        return {"n": 0, "brier": None, "pairs": []}
    c, y = np.array(pairs).T
    return {"n": len(pairs), "brier": round(float(np.mean((c - y) ** 2)), 4), "pairs": pairs}


def journal_calibration_chart(calibration: Mapping, brier: Mapping) -> str:
    """A5: SVG reliability chart (stated confidence vs how often the call beat G) with the Brier score."""
    w = h = 260
    pad = 30

    def xy(px, py):
        return pad + px * (w - 2 * pad), h - pad - py * (h - 2 * pad)

    pts = []
    for b in calibration.get("bins", []):
        if b.get("hit_rate") is None or b.get("mean_stated_confidence") is None:
            continue
        x, y = xy(b["mean_stated_confidence"], b["hit_rate"])
        r = 3 + min(int(b["n"]), 20) / 2
        pts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.1f}' fill='#2a6' opacity='.7'><title>n={b['n']}</title></circle>")
    x0, y0 = xy(0, 0)
    x1, y1 = xy(1, 1)
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' role='img' aria-label='Calibration chart'>"
           f"<rect x='{pad}' y='{pad}' width='{w - 2 * pad}' height='{h - 2 * pad}' fill='none' stroke='#999'/>"
           f"<line x1='{x0}' y1='{y0}' x2='{x1}' y2='{y1}' stroke='#999' stroke-dasharray='4'/>{''.join(pts)}"
           f"<text x='{w / 2}' y='{h - 6}' font-size='10' text-anchor='middle'>stated confidence</text>"
           f"<text x='10' y='{h / 2}' font-size='10' transform='rotate(-90 10 {h / 2})' text-anchor='middle'>beat G</text></svg>")
    score = "no completed calls yet" if brier.get("brier") is None else f"Brier score {brier['brier']:.3f} over {brier['n']} completed calls"
    small = " Fewer than 10 calls: treat this as anecdotal." if (brier.get("n") or 0) < SMALL_SAMPLE else ""
    return _page("Journal calibration chart", svg + f"<p>{html.escape(score)} (0 is perfect; always saying 50% scores 0.25).{small}</p>",
                 "Dots on the dashed line mean your confidence matched how often calls beat G.")


def rule_backtest_gallery(scoreboard: Iterable[Mapping]) -> str:
    """A6: one card per rule from scoreboard.json: out-of-sample window, CAGR, and every baseline verdict."""
    cards = []
    for r in scoreboard:
        if r.get("kind") not in ("rule", "rules"):
            continue
        m = r.get("metrics") or {}
        vs = "".join(
            f"<li>{html.escape(BASELINE_NAMES.get(k, k))}: <span class='verdict {html.escape(v['verdict'])}'>"
            f"{html.escape(v['verdict'])}</span> {v['excess_cagr'] * 100:+.2f} pp [{v['ci90'][0] * 100:+.2f}, {v['ci90'][1] * 100:+.2f}] "
            f"{deflated_sharpe_tooltip(v.get('dsr'))}</li>"
            for k, v in (r.get("versus") or {}).items() if v)
        cards.append(f"<section class='card'><h2>{html.escape(str(r.get('name')))}</h2>"
                     f"<p>{html.escape(str(r.get('oos_start')))} to {html.escape(str(r.get('oos_end')))} | {html.escape(str(r.get('cadence', '')))} lag {html.escape(str(r.get('lag', '')))}"
                     f" | CAGR {html.escape(str(m.get('cagr', '')))} | max drawdown {html.escape(str(m.get('max_drawdown', '')))}</p><ul>{vs}</ul></section>")
    body = "".join(cards) or "<p>No rule rows yet. Run tsp build first.</p>"
    return _page("Rule backtest gallery", body, "Historical walk-forward backtests with the two-transfer limit and execution lag.")


def nova_briefing(today: Mapping) -> dict:
    """A9: a short script Commander Nova could read aloud. File only: no network, no audio sent, no balances."""
    fund = today.get("fund")
    prob = today.get("probability")
    as_of = today.get("data_as_of", "unknown")
    parts = [f"TSP Predictor briefing, data as of {as_of}."]
    if fund:
        stance = today.get("stance")
        parts.append(f"The ensemble policy selects the {fund} Fund" + (f", {stance}." if stance else "."))
        if isinstance(prob, int | float):
            parts.append(f"Its experimental model score for {fund} is {prob * 100:.0f} percent. "
                         "That is not the chance a transfer will help.")
    else:
        parts.append("There is no signal today.")
    v = (today.get("versus") or {}).get("bh_c")
    if v:
        parts.append(f"Against buy and hold C, its out-of-sample record is {v['verdict']}.")
    parts.append("This is educational, not financial advice, and it does not place trades.")
    return {"speak": " ".join(parts), "send": False, "target": "commander-nova", "created_from": "dist/data/today.json"}


def write_addon_pages(out: Path, *, today_date: date, entries: list[Mapping], prices: pd.DataFrame,
                      scoreboard: list[Mapping], today: Mapping | None) -> list[str]:
    """Write the Dec 10 add-ons to a local folder. Nothing is sent anywhere."""
    from tsppredictor.journal_insights import confidence_calibration

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {
        "sibling-tools.html": sibling_tools_page(today_date),
        "journal-calibration-chart.html": journal_calibration_chart(confidence_calibration(entries, prices), journal_brier(entries, prices)),
        "rule-gallery.html": rule_backtest_gallery(scoreboard),
    }
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    names = sorted(pages)
    if today:
        (out / "nova-briefing.json").write_text(json.dumps(nova_briefing(today), indent=2), encoding="utf-8")
        names.append("nova-briefing.json")
    return names

