"""Dec 8, 2026 idea pack: window counts per fund pair, the I Fund benchmark-change marker, Eastern price age
hover text, the last build time, a headline topic legend, an unmissable below-baseline notice, monthly table
source links, a printable reflection card (HTML and PDF), the snapshot folder hash, `tsp update --dry-run`,
and offline add-on pages (glossary, reminders as calendar files, rule explainers with official links, a local
fund fact sheet shelf, a read-only spouse view, a decision log that asks why).

Educational decision support, not financial advice. Offline and deterministic; nothing here fetches data.
"""
from __future__ import annotations

import hashlib
import html
import re
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, I_FUND_BREAK, NOT_ADVICE
from tsppredictor.dec03_pack import _page, _table

ET = ZoneInfo("America/New_York")
ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
BASELINE_NAMES = {"bh_c": "buy-and-hold C", "always_g": "always G", "static_60_40": "static 60% C / 40% G",
                  "l2050": "L 2050", "rebalanced_60_40": "rebalanced 60/40"}
MONTHLY_CSV = "https://www.tsp.gov/data/getMonthlyReturnsSummary.csv"
FUND_PAGES = {f: f"https://www.tsp.gov/funds-individual/{f.lower()}-fund/" for f in FUNDS}
FUND_PAGES["L"] = "https://www.tsp.gov/funds-lifecycle/"
OFFICIAL = {
    "limits": "https://www.tsp.gov/making-contributions/contribution-limits/",
    "limits_bulletin": "https://www.tsp.gov/bulletins/25-3/",
    "loans": "https://www.tsp.gov/loans/",
    "withdrawals": "https://www.tsp.gov/living-in-retirement/",
    "in_service": "https://www.tsp.gov/withdrawals-in-service/",
    "beneficiaries": "https://www.tsp.gov/life-events/planning-for-your-beneficiaries/",
    "mra": "https://www.opm.gov/retirement-center/fers-information/eligibility/",
}


# ---------------------------------------------------------------- functions
def _window_count(a: pd.Series, b: pd.Series, window: int = 21) -> int:
    from tsppredictor.reflection import _return

    n = 0
    for start in range(0, len(a) - window, window):
        if _return(a.iloc[start:start + window + 1], window) is not None and _return(b.iloc[start:start + window + 1], window) is not None:
            n += 1
    return n


def window_counts(prices: pd.DataFrame, window: int = 21, minimum: int = 40) -> list[dict]:
    """F1: complete non-overlapping ``window``-session comparisons for every fund pair, using the same anchors
    as the Fund reflection (pairs with I start after the 2024-10-30 benchmark change)."""
    px = prices.sort_index()
    px = px.loc[~px.index.duplicated(keep=False)]
    cols = [f for f in FUNDS if f in px]
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            frame = px[[a, b]]
            if "I" in (a, b):
                frame = frame.loc[I_FUND_BREAK:].iloc[1:]
            n = _window_count(frame[a], frame[b], window)
            rows.append({"pair": f"{a}-{b}", "windows": n, "minimum": minimum, "enough": n >= minimum})
    return rows


def benchmark_change_marker(dates: Iterable) -> dict | None:
    """I2: where to draw the I Fund benchmark change on a chart's date axis (None if outside the axis)."""
    idx = pd.DatetimeIndex(list(dates))
    brk = pd.Timestamp(I_FUND_BREAK)
    if not len(idx) or brk < idx.min() or brk > idx.max():
        return None
    return {"date": I_FUND_BREAK, "index": int(idx.searchsorted(brk)), "fraction": round((brk - idx.min()) / (idx.max() - idx.min()), 4),
            "label": "I Fund benchmark change (2024-10-30): earlier I history is not directly comparable"}


def price_age_days(last_price_date: date | str, now: datetime | None = None) -> int:
    """F2: Eastern-calendar days between the latest share price and now."""
    now = now or datetime.now(ET)
    if now.tzinfo is None:
        raise ValueError("now needs a timezone")
    d = date.fromisoformat(last_price_date) if isinstance(last_price_date, str) else last_price_date
    return (now.astimezone(ET).date() - d).days


def price_age_title(last_price_date: date | str, now: datetime | None = None, limit: int = 4) -> str:
    """I3: hover text behind each 'historical' tag."""
    age = price_age_days(last_price_date, now)
    tag = "historical" if age > limit else "recent"
    return f"Share prices from {last_price_date}: {age} Eastern calendar day{'s' if age != 1 else ''} old ({tag}; historical after {limit})."


def build_time_note(meta: Mapping) -> str | None:
    """I4: how long the last `tsp build` took (meta.json elapsed_seconds)."""
    s = meta.get("elapsed_seconds")
    if not isinstance(s, int | float) or s < 0:
        return None
    m, sec = divmod(int(round(s)), 60)
    return f"The last tsp build took {m} min {sec} s." if m else f"The last tsp build took {sec} s."


def topic_legend() -> list[dict]:
    """I5: each headline topic, the funds it maps to and why, ready for a tooltip."""
    from tsppredictor.dec01_pack import load_topics

    return [{"topic": label, "funds": "/".join(funds), "tooltip": f"{label} -> {', '.join(funds)}: {mechanism}"}
            for label, _pattern, funds, mechanism in load_topics()]


def below_baseline_notice(row: Mapping) -> str:
    """I6: an unmissable notice (role=alert, bold, bordered) when the point estimate is below any baseline."""
    below = [BASELINE_NAMES.get(k, k) for k, v in (row.get("versus") or {}).items() if v and v.get("point_estimate_below")]
    if not below:
        return ""
    return ("<div role='alert' class='below-baseline' style='border:3px solid #b00020;background:#fdecea;padding:12px;"
            "font-weight:700;font-size:1.1em'>&#9888; " + html.escape(row.get("name", "This model")) +
            " is below " + html.escape(", ".join(below)) + " on its out-of-sample point estimate.</div>")


def monthly_source_links(rows: Iterable[Mapping]) -> list[dict]:
    """I7: each monthly return row with the TSP page and CSV it was published in."""
    from tsppredictor.reflection import MONTHLY_SOURCE

    return [{**r, "source_page": MONTHLY_SOURCE, "source_csv": MONTHLY_CSV} for r in rows]


def snapshot_hash(snapshot: Path | None = None) -> str:
    """F3: one SHA-256 over every file in data/snapshot/ (relative path + content), skipping .staging."""
    from tsppredictor.paths import snapshot_dir

    root = Path(snapshot) if snapshot else snapshot_dir()
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or rel.startswith(".staging") or "/." in "/" + rel:
            continue
        digest.update(rel.encode() + b"\0")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def snapshot_footer(snapshot: Path | None = None) -> str:
    """I9: footer line with the snapshot folder hash."""
    return f"Snapshot folder SHA-256: {snapshot_hash(snapshot)[:16]}"


def update_plan(*, extras: bool = False, news: bool = False, h15: bool = False, alfred: bool = False,
                release_calendar: bool = False, skip_tsp: bool = False, force: bool = False, root: Path | None = None) -> list[dict]:
    """I10: what `tsp update` would fetch with these options, without fetching anything."""
    from tsppredictor.data import ingest_macro as im
    from tsppredictor.data import ingest_tsp as it
    from tsppredictor.paths import snapshot_dir

    plan = []
    if not skip_tsp:
        done = not force and it._already_refreshed_today(root or snapshot_dir())
        for url in (it.DAILY_URL, it.MONTHLY_URL, it.RETIRED_URL):
            plan.append({"source": "TSP.gov", "url": url, "action": "skip (already refreshed today; --force overrides)" if done else "fetch"})
    if extras:
        for s in im.FRED_SERIES:
            plan.append({"source": "FRED (exploration only)", "url": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", "action": "fetch to data/cache"})
        for name in ("vix", "fama_french", "shiller", "nyfed") + (("gdelt",) if news else ()):
            plan.append({"source": name, "url": None, "action": "fetch to data/cache"})
    if release_calendar:
        from tsppredictor.data.release_calendar import ICS_URL
        plan.append({"source": "BLS schedule", "url": ICS_URL, "action": "fetch"})
    if h15:
        plan.append({"source": "Fed H.15", "url": "https://www.federalreserve.gov/datadownload/", "action": "fetch"})
    if alfred:
        from tsppredictor.connectors.alfred import API, SERIES, enabled
        for s in SERIES:
            plan.append({"source": f"ALFRED {s}", "url": API, "action": "fetch" if enabled() else "skip (FRED_API_KEY not set)"})
    return plan


def baseline_gap(row: Mapping) -> list[dict]:
    """F4: a model's out-of-sample excess growth over each baseline, with its interval and sample size."""
    out = []
    n_sessions = None
    if row.get("oos_start") and row.get("oos_end"):
        n_sessions = int(np.busday_count(row["oos_start"], row["oos_end"]))
    for key, v in (row.get("versus") or {}).items():
        if not v:
            continue
        n = len(v["_excess"]) if "_excess" in v else n_sessions
        out.append({"baseline": BASELINE_NAMES.get(key, key), "excess_cagr": v.get("excess_cagr"), "ci90": v.get("ci90"),
                    "below": bool(v.get("point_estimate_below")), "sample_sessions": n,
                    "sample_note": "exact" if "_excess" in v else "approximate weekday count"})
    return out


def headline_topic_counts(news: Mapping) -> dict[str, int]:
    """F5: cached headlines per topic (from news_context())."""
    return dict(sorted(Counter(r["topic"] for r in news.get("rows", [])).items()))


def what_if_hold(prices: pd.DataFrame, fund: str, start: str | date) -> dict:
    """F7: replay doing nothing (holding ``fund``) from ``start`` to the last price, from real share prices."""
    from tsppredictor.backtest.metrics import max_drawdown

    s = prices[fund].sort_index().dropna()
    s = s.loc[pd.Timestamp(start):]
    if fund == "I" and pd.Timestamp(start) <= pd.Timestamp(I_FUND_BREAK):
        note = "Includes I history before the 2024-10-30 benchmark change."
    else:
        note = ""
    if len(s) < 2:
        return {"fund": fund, "available": False}
    w = (s / s.iloc[0]).to_numpy(dtype=float)
    years = (s.index[-1] - s.index[0]).days / 365.25
    return {"fund": fund, "available": True, "from": s.index[0].date().isoformat(), "to": s.index[-1].date().isoformat(),
            "total_return": round(float(w[-1] - 1), 6), "cagr": round(float(w[-1] ** (1 / years) - 1), 6) if years > 0 else None,
            "max_drawdown": round(float(max_drawdown(w)[0]), 6), "sessions": int(len(s)), "note": (note + " " + ILLUSTRATION).strip()}


def drawdown_table(prices: pd.DataFrame, top: int = 3, min_depth: float = 0.05) -> list[dict]:
    """F8: the worst drops by fund from real share prices, with recovery sessions."""
    from tsppredictor.dec01_pack import drawdown_recovery_sessions

    rows = []
    for f in [f for f in FUNDS if f in prices]:
        eps = sorted(drawdown_recovery_sessions(prices, f, min_depth), key=lambda r: r["depth"])[:top]
        rows += [{"fund": f, **e} for e in eps]
    return rows


def fee_drag_note(expense_ratio_pct: float, years: int = 30, gross_return: float = 0.06, balance: float = 100_000.0) -> dict:
    """F9: educational: what a given expense ratio costs over time versus zero, on a hypothetical balance.
    Check current TSP expense ratios on tsp.gov; none are hard-coded here."""
    if not 0 <= expense_ratio_pct < 5:
        raise ValueError("expense ratio in percent, e.g. 0.05")
    gross = balance * (1 + gross_return) ** years
    net = balance * (1 + gross_return - expense_ratio_pct / 100) ** years
    return {"expense_ratio_pct": expense_ratio_pct, "years": years, "gross_end": round(gross, 2), "net_end": round(net, 2),
            "drag": round(gross - net, 2), "drag_pct_of_gross": round((gross - net) / gross, 6),
            "note": f"Hypothetical {gross_return:.0%} yearly return on {balance:,.0f}. Educational only. " + ILLUSTRATION}


# ---------------------------------------------------------------- printable card (I8, F10)
def print_view(reflection: Mapping) -> str:
    """I8: a clean printable version of the first Today card."""
    rows = [{"fund": f["fund"], "exposure": f["exposure"],
             "5 sessions": "" if f["five"] is None else f"{f['five'] * 100:+.2f}%",
             "21 sessions": "" if f["twenty_one"] is None else f"{f['twenty_one'] * 100:+.2f}%",
             "windows beating G": "" if not f.get("history") or f["history"]["rate"] is None else f"{f['history']['wins']} of {f['history']['windows']}"}
            for f in reflection.get("funds", [])]
    css = "<style>@media print{a{color:#000;text-decoration:none}}body{font:12pt Georgia,serif;max-width:7in}table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px}</style>"
    return _page(f"Fund reflection as of {reflection.get('as_of')}", css + _table(rows), NOT_ADVICE)


def _pdf_text(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def simple_pdf(lines: list[str], title: str = "TSP Predictor") -> bytes:
    """A dependency-free one-page text PDF (Helvetica 10pt)."""
    lines = [title, ""] + list(lines)
    ops = ["BT", "/F1 10 Tf", "50 760 Td", "13 TL"] + [f"({_pdf_text(line[:110])}) '" for line in lines[:56]] + ["ET"]
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def export_today_card(reflection: Mapping, path: Path) -> dict:
    """F10: save the reflection card as a PDF."""
    lines = [f"Data as of {reflection.get('as_of')} ({reflection.get('state')})", ""]
    for f in reflection.get("funds", []):
        five = "n/a" if f["five"] is None else f"{f['five'] * 100:+.2f}%"
        tw = "n/a" if f["twenty_one"] is None else f"{f['twenty_one'] * 100:+.2f}%"
        lines.append(f"{f['fund']} Fund ({f['exposure']}): 5 sessions {five}, 21 sessions {tw}")
    lines += ["", *textwrap.wrap(NOT_ADVICE, 100)]
    data = simple_pdf(lines, "Fund reflection")
    Path(path).write_bytes(data)
    return {"path": str(path), "bytes": len(data)}


# ---------------------------------------------------------------- add-ons
GLOSSARY = {
    "G Fund": "Government securities fund. Principal and interest are backed by the U.S. government; it does not lose value day to day.",
    "F Fund": "U.S. bond index fund (Bloomberg U.S. Aggregate). Bond prices can fall when yields rise.",
    "C Fund": "Large U.S. company stock index fund (S&P 500).",
    "S Fund": "Small and mid-size U.S. company stock index fund (U.S. stocks outside the S&P 500).",
    "I Fund": "International stock index fund. Its benchmark changed in 2024, so older results are not directly comparable.",
    "L Funds": "Lifecycle funds that mix G, F, C, S and I and become more conservative as their target year nears.",
    "Interfund transfer (IFT)": "Moving existing money between funds. Two unrestricted transfers post per month; after that, only moves into G.",
    "Walk-forward": "Train on past data only, test on the next period, then roll forward, so the model never sees the future it is scored on.",
    "Out-of-sample": "Results on data the model was not trained on. Only these count on the Scoreboard.",
    "Baseline": "A simple comparison strategy (buy-and-hold C, always G, 60/40, L 2050). A model below a baseline is reported as below.",
    "Drawdown": "The fall from a previous high to a low, as a percentage.",
    "Bootstrap interval": "A range from resampling history in blocks; it shows how uncertain an estimate is, not a forecast.",
    "Publication lag": "Days between the period a statistic covers and the day it was released. Models only use data after release.",
}


def glossary_page() -> str:
    """A1: plain-English glossary (also covers the Dec 9 glossary idea)."""
    body = "<dl>" + "".join(f"<dt><b>{html.escape(k)}</b></dt><dd>{html.escape(v)}</dd>" for k, v in GLOSSARY.items()) + "</dl>"
    return _page("Plain-English Glossary", body)


def _ics_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def ics_calendar(events: Iterable[Mapping], name: str = "TSP Predictor") -> str:
    """All-day VEVENTs (date, title, optional description, optional yearly) as an .ics file you import yourself."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//TSP Predictor//local//EN", f"X-WR-CALNAME:{_ics_escape(name)}"]
    for e in events:
        d = date.fromisoformat(str(e["date"]))
        uid = hashlib.sha256(f"{e['title']}|{d}".encode()).hexdigest()[:24]
        lines += ["BEGIN:VEVENT", f"UID:{uid}@tsppredictor.local", f"DTSTAMP:{d:%Y%m%d}T000000Z", f"DTSTART;VALUE=DATE:{d:%Y%m%d}",
                  f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}", f"SUMMARY:{_ics_escape(e['title'])}"]
        if e.get("description"):
            lines.append(f"DESCRIPTION:{_ics_escape(e['description'])}")
        if e.get("yearly"):
            lines.append("RRULE:FREQ=YEARLY")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def rebalance_reminders(dates: Iterable[str | date]) -> str:
    """A2: local reminders to review your allocation on dates you choose (an .ics file; nothing is sent)."""
    return ics_calendar([{"date": str(d), "title": "Review TSP allocation (TSP Predictor)",
                          "description": "Look over your mix. A review is not a reason to trade."} for d in dates], "TSP allocation reviews")


def catch_up_note_page() -> str:
    """A4: static explainer of 2026 catch-up eligibility, from tsp.gov (verify there before acting)."""
    rows = [{"rule": "Elective deferral limit (all ages)", "2026": "$24,500"},
            {"rule": "Catch-up, ages 50-59 and 64+", "2026": "$8,000 (born 1962 or earlier, or 1967-1976)"},
            {"rule": "Higher catch-up, turning 60-63", "2026": "$11,250 (born 1963-1966)"},
            {"rule": "Roth-only catch-up", "2026": "If 2025 FICA wages were over $150,000"}]
    body = _table(rows) + ("<p>Eligibility starts in the calendar year you turn 50. Amounts above the deferral limit spill over "
                           f"toward catch-up. Sources: <a href='{OFFICIAL['limits']}'>TSP contribution limits</a>, "
                           f"<a href='{OFFICIAL['limits_bulletin']}'>TSP Bulletin 25-3</a>.</p>")
    return _page("Catch-Up Eligibility (2026)", body, "Static summary; limits change every year.")


def loan_withdrawal_page() -> str:
    """A5: plain summary of TSP loans and withdrawals with official links."""
    items = [("Loans", "General purpose and residential loans from your own contributions and earnings, repaid by payroll deduction.", OFFICIAL["loans"]),
             ("In-service withdrawals", "Age-based (59 1/2 and older) and financial hardship withdrawals while still employed.", OFFICIAL["in_service"]),
             ("After separation", "Installments, single withdrawals, annuities or a mix. Taxes and early-withdrawal penalties may apply.", OFFICIAL["withdrawals"])]
    body = "<ul>" + "".join(f"<li><b>{html.escape(t)}</b>: {html.escape(d)} <a href='{u}'>Official page</a></li>" for t, d, u in items) + "</ul>"
    return _page("Loan and Withdrawal Rules", body, "Plain summary only; the official pages govern.")


def beneficiary_reminder(month_day: str = "01-15", start_year: int | None = None) -> str:
    """A6: a yearly reminder to check your TSP-3 beneficiary designation on the official site."""
    year = start_year or date.today().year + 1
    return ics_calendar([{"date": f"{year}-{month_day}", "yearly": True, "title": "Check TSP beneficiary designation (TSP-3)",
                          "description": f"Review on tsp.gov: {OFFICIAL['beneficiaries']}"}], "TSP yearly checks")


def fact_sheet_shelf(folder: Path) -> list[dict]:
    """A7: index the official fund fact sheet PDFs you saved locally (nothing is downloaded)."""
    rows = []
    for p in sorted(Path(folder).glob("*.pdf")):
        m = re.search(r"\b([GFCSI]|L)[ _-]?fund", p.stem, re.I) or re.match(r"([GFCSIL])\b", p.stem, re.I)
        fund = m.group(1).upper() if m else "?"
        rows.append({"file": p.name, "fund": fund, "sha256_16": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
                     "official_page": FUND_PAGES.get(fund, "https://www.tsp.gov/investment-funds/")})
    return rows


def spouse_view_page(reflection: Mapping, scoreboard: Iterable[Mapping] = ()) -> str:
    """A8: a simple read-only summary for a spouse: what the tool is, the data date, recent fund moves,
    and which models trail a baseline. No balances or account data."""
    funds = [{"fund": f["fund"], "what it holds": f["exposure"],
              "last month (21 sessions)": "n/a" if f["twenty_one"] is None else f"{f['twenty_one'] * 100:+.1f}%"} for f in reflection.get("funds", [])]
    trailing = sorted({r.get("name", "") for r in scoreboard if any(v and v.get("point_estimate_below") for v in (r.get("versus") or {}).values())})
    body = (f"<p>This is a learning tool. It does not log into the TSP or move money. Prices are as of {html.escape(str(reflection.get('as_of')))}.</p>"
            + _table(funds) + (f"<p>Models that trail a simple baseline: {html.escape(', '.join(trailing))}.</p>" if trailing else ""))
    return _page("Spouse View (read only)", body, NOT_ADVICE)


MIN_REASON = 10
DECISION_PROMPT = "Why are you making this change? Write the reason before it is recorded (at least 10 characters)."


def prompted_entry(*, decision_date: str, fund: str, reason: str, confidence: float, tags: Iterable[str] | None = None) -> dict:
    """A10: a journal entry that refuses to record without a reason (asks why first)."""
    from tsppredictor.journal import JournalError, new_entry

    if len((reason or "").strip()) < MIN_REASON:
        raise JournalError(DECISION_PROMPT)
    return new_entry(decision_date=decision_date, fund=fund, reason=reason.strip(), confidence=confidence, tags=tags)


FERS_MRA = [(1947, 55, 0), (1948, 55, 2), (1949, 55, 4), (1950, 55, 6), (1951, 55, 8), (1952, 55, 10), (1964, 56, 0),
            (1965, 56, 2), (1966, 56, 4), (1967, 56, 6), (1968, 56, 8), (1969, 56, 10)]


def minimum_retirement_age(birth_year: int) -> tuple[int, int]:
    """FERS minimum retirement age (years, months) by birth year (OPM table)."""
    for last_year, y, m in FERS_MRA:
        if birth_year <= last_year:
            return y, m
    return 57, 0


def retirement_age_page(birth_year: int | None = None) -> str:
    """A9: static explainer of the age rules, with the FERS MRA table and official links."""
    rows = [{"born": "1947 or earlier" if a == 1947 else ("1953-1964" if a == 1964 else str(a)), "MRA": f"{y} and {m} months" if m else str(y)}
            for a, y, m in FERS_MRA] + [{"born": "1970 or later", "MRA": "57"}]
    extra = ""
    if birth_year:
        y, m = minimum_retirement_age(birth_year)
        extra = f"<p>Born {birth_year}: MRA {y}{f' and {m} months' if m else ''}.</p>"
    body = (extra + _table(rows) + "<ul><li>Age 59 1/2: age-based in-service withdrawals without the early-withdrawal penalty.</li>"
            "<li>Separating in or after the year you turn 55 (50 for some public safety jobs): TSP withdrawals avoid the 10% early penalty.</li></ul>"
            f"<p>Sources: <a href='{OFFICIAL['mra']}'>OPM FERS eligibility</a>, <a href='{OFFICIAL['withdrawals']}'>TSP living in retirement</a>.</p>")
    return _page("Retirement Age Rules", body, "Static summary; the official pages govern.")


def write_addon_pages(out: Path, *, reflection: Mapping, scoreboard: list[Mapping]) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {"glossary.html": glossary_page(), "catch-up.html": catch_up_note_page(), "loans-withdrawals.html": loan_withdrawal_page(),
             "retirement-age.html": retirement_age_page(), "spouse-view.html": spouse_view_page(reflection, scoreboard),
             "today-card-print.html": print_view(reflection), "beneficiary-reminder.ics": beneficiary_reminder()}
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    export_today_card(reflection, out / "today-card.pdf")
    return sorted([*pages, "today-card.pdf"])
