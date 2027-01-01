"""Dec 2, 2026 idea pack: date-source labels, month-end explanations, evidence sentences, seed disclosure,
honest trial counts, thin-bin warnings, import previews, schedule coverage, manifest mismatch names, and
offline add-on pages.

Educational decision support, not financial advice. Offline and deterministic; the connectors in
tsppredictor/connectors/dec02.py stay off unless explicitly called with their settings.
"""
from __future__ import annotations

import html
import io
import json
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor.calendar import ET, TSPCalendar
from tsppredictor.journal import filter_by_tag, journal_tags

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."


# ---------------------------------------------------------------- functions (carry the 10 improvements)
def projection_label(cal: TSPCalendar, d: date) -> str:
    """I1/F1: 'projected' when the day comes from projected holidays, else 'observed' (or 'before data')."""
    if isinstance(d, datetime):
        d = d.date()
    if d < cal.first:
        return "before data"
    return "projected" if cal.is_projected(d) else "observed"


def month_end_reason(cal: TSPCalendar, request_dt: datetime) -> str:
    """I2/F2: explain is_month_end_trap() with posting_date()."""
    aware = request_dt.replace(tzinfo=ET) if request_dt.tzinfo is None else request_dt.astimezone(ET)
    posted = cal.posting_date(request_dt)
    when = aware.strftime("%a %b %d %I:%M %p ET")
    if cal.is_month_end_trap(request_dt):
        return (f"A request at {when} is after the noon ET cutoff on the last business day of "
                f"{aware.strftime('%B')}, so it posts {posted:%a %b %d} — in the next month.")
    if not cal.is_business_day(aware.date()):
        return f"{aware:%a %b %d} is not a TSP business day, so a request then posts {posted:%a %b %d}."
    if posted == aware.date():
        return f"A request at {when} is before noon ET on a business day, so it posts the same day ({posted:%b %d})."
    return f"A request at {when} is at or after noon ET, so it posts the next business day ({posted:%a %b %d}), still in {posted:%B}."


def vintage_gap_sentence(report: Mapping) -> str:
    """I3/F3: a plain sentence from vintage_gap_report()."""
    rows = report.get("rows") or report.get("series") or []
    gaps = [r for r in rows if not r.get("first_print", True) or r.get("gap_months")]
    if not gaps:
        return "Every macro series used here has first-print (as-released) data for the whole window."
    parts = [f"{r['series']} has no first-print data for {r.get('gap_months', '?')} months ({r.get('gap_start')} to {r.get('gap_end')})" for r in gaps]
    return "; ".join(parts) + ". Results in those months use revised data, which can make a model look better than it would have in real time."


def lag_cost_knee(table: Iterable[Mapping], noise_floor: float = 0.001) -> dict | None:
    """I4/F4: rows sorted by cost; the first (by compared lag) whose cost per extra lag beats the noise floor."""
    rows = [dict(r) for r in table if r.get("cagr_lost_per_extra_lag") is not None]
    for r in sorted(rows, key=lambda r: (r.get("compared_lag", 0), -(r["cagr_lost_per_extra_lag"]))):
        if r["cagr_lost_per_extra_lag"] > noise_floor:
            return {**r, "noise_floor": noise_floor}
    return None


def sort_lag_costs(table: Iterable[Mapping]) -> list[dict]:
    return sorted((dict(r) for r in table), key=lambda r: -(r.get("cagr_lost_per_extra_lag") or float("-inf")))


def band_disclosure(band: Mapping | None, seed: int, reps: int) -> str:
    """I5/F5: footer for every bootstrap band so it can be reproduced."""
    span = ""
    if band:
        lo, hi = band.get("low", band.get("p5")), band.get("high", band.get("p95"))
        if lo is not None and hi is not None:
            span = f" Band {float(lo):.4f} to {float(hi):.4f}."
    return f"Block bootstrap, seed {int(seed)}, {int(reps)} resamples.{span} Re-run with the same seed to reproduce. {ILLUSTRATION}"


def trial_count_from_log(log_path: Path) -> int:
    """I6/F6: count research runs (one JSON object per line) for deflated_sharpe_ratio(n_trials)."""
    p = Path(log_path)
    if not p.is_file():
        return 0
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("kind", "run") in ("run", "research", "backtest"):
            n += 1
    return n


def honest_verdict(excess: np.ndarray, excess_cagr: float, ci90: list[float], log_path: Path) -> dict:
    from tsppredictor.backtest.honesty import deflated_sharpe_ratio, verdict

    trials = max(1, trial_count_from_log(log_path))
    dsr = deflated_sharpe_ratio(np.asarray(excess, dtype=float), trials)
    return {"n_trials": trials, "dsr": dsr, "verdict": verdict(excess_cagr, ci90, dsr)}


def sparse_bins(rel: Mapping, min_n: int = 20) -> list[int]:
    """I7/F7: indexes of reliability() bins with fewer than min_n samples (but not empty ones)."""
    return [i for i, b in enumerate(rel.get("bins", [])) if 0 < b.get("n", 0) < min_n]


def import_preview_counts(preview: Mapping) -> dict[str, int]:
    """I8/F8: new / same / changed totals from preview_import()."""
    return {"new": len(preview.get("new_entries") or []), "same": len(preview.get("duplicate_ids") or []), "changed": len(preview.get("conflicts") or [])}


def schedule_end_month(path: Path | None = None) -> str:
    """I9/F9: latest month in the release table (across series)."""
    from tsppredictor.data.release_calendar import coverage

    cov = coverage(path)
    return max((v["last_month"] for v in cov.values()), default="")


def mismatch_names(verification: Mapping) -> list[str]:
    """I10/F10: file names behind a failing verify_build_manifest()."""
    out = []
    for p in verification.get("problems") or []:
        head, _, name = str(p).partition(": ")
        if head in ("missing", "changed", "unlisted") and name:
            out.append(name)
        elif "MANIFEST.csv" in str(p):
            out.append("snapshot/MANIFEST.csv")
    return out


# ---------------------------------------------------------------- add-on programs
def posting_day_steps(cal: TSPCalendar, request_dt: datetime) -> list[str]:
    """A1: posting_date() walked through step by step."""
    aware = request_dt.replace(tzinfo=ET) if request_dt.tzinfo is None else request_dt.astimezone(ET)
    d = aware.date()
    biz = cal.is_business_day(d)
    noon = (aware.hour, aware.minute) >= (12, 0)
    steps = [f"1. Request time in Eastern: {aware:%Y-%m-%d %H:%M} ET.",
             f"2. Is {d} a TSP business day? {'Yes' if biz else 'No'} ({projection_label(cal, d)} calendar).",
             f"3. Before the noon ET cutoff? {'No' if noon else 'Yes'}."]
    posted = cal.posting_date(request_dt)
    steps.append(f"4. Posts {posted} ({projection_label(cal, posted)})." + (" Month-end trap: lands in the next month." if cal.is_month_end_trap(request_dt) else ""))
    return steps


def replay_pages(replay_rows: Iterable[Mapping]) -> list[dict]:
    """A2: group vintage_replay output by release for a one-at-a-time browser."""
    by = defaultdict(list)
    for r in replay_rows:
        by[str(r.get("release") or r.get("as_of") or "unknown")].append(dict(r))
    return [{"release": k, "rows": v} for k, v in sorted(by.items())]


def honesty_scoreboard(models: Iterable[Mapping]) -> str:
    """A3: one HTML table of excess CAGR interval, DSR, Brier skill and verdict per model."""
    def num(v, fmt):
        return "" if v is None else format(v, fmt)
    rows = "".join(
        "<tr><td>{}</td><td>{:+.2%}</td><td>{:+.2%} to {:+.2%}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(m["name"])), m["excess_cagr"], m["ci90"][0], m["ci90"][1], num(m.get("dsr"), ".2f"),
            num(m.get("brier_skill"), ".3f"), html.escape(m["verdict"]))
        for m in models)
    return ("<table><tr><th>Model</th><th>Excess CAGR</th><th>90% interval</th><th>DSR</th><th>Brier skill</th><th>Verdict</th></tr>"
            f"{rows}</table><p>{ILLUSTRATION}</p>")


def journal_tag_report(entries: list[Mapping]) -> dict:
    """A4: decisions per tag per month using journal_tags() and filter_by_tag()."""
    tags = sorted({t for e in entries for t in journal_tags(e)})
    out = {}
    for t in tags:
        c = Counter(str(e.get("decision_date", ""))[:7] for e in filter_by_tag(entries, t))
        out[t] = dict(sorted(c.items()))
    return out


def reproduction_receipt(result: Mapping, when: str) -> str:
    """A5: compare_builds() as a plain receipt."""
    lines = ["TSP PREDICTOR BUILD REPRODUCTION", f"Date: {when}", f"Reproduced: {'YES' if result.get('reproduced') else 'NO'}",
             f"Matched files: {result.get('matched', 0)}"]
    lines += [f"DIFFERED: {x}" for x in result.get("differed") or []] + [f"MISSING: {x}" for x in result.get("missing") or []]
    return "\n".join(lines) + "\n"


def releases_card(today: date, path: Path | None = None) -> list[dict]:
    """A6: releases_between() for the next 30 days."""
    import dataclasses

    from tsppredictor.data.release_calendar import releases_between

    def row(r):
        if dataclasses.is_dataclass(r):
            return {k: str(v) for k, v in dataclasses.asdict(r).items()}
        if hasattr(r, "_asdict"):
            return {k: str(v) for k, v in r._asdict().items()}
        return dict(r) if isinstance(r, Mapping) else {"release": str(r)}
    return [row(r) for r in releases_between(today, today + timedelta(days=30), path=path)]


def regime_strip(states: pd.Series) -> list[dict]:
    """A7: runs of walk_forward_gmm() states for a strip chart."""
    s = states.dropna()
    runs, start, prev, last = [], None, None, None
    for idx, v in s.items():
        if v != prev:
            if prev is not None:
                runs.append({"state": int(prev), "start": str(start)[:10], "end": str(last)[:10]})
            start, prev = idx, v
        last = idx
    if prev is not None:
        runs.append({"state": int(prev), "start": str(start)[:10], "end": str(last)[:10]})
    return runs


def price_guard_summary(guard: Mapping, validation: Mapping) -> dict:
    """A8: guard_price_pull() + validate_prices() in one status."""
    ok = bool(guard.get("ok", True)) and bool(validation.get("ok", True))
    return {"ok": ok, "guard": guard, "validation": validation, "headline": "Price update looks clean." if ok else "Price update needs a look before use."}


def spread_heat(matrix: Mapping) -> list[dict]:
    """A9: fund_spread_matrix() cells with a colour class."""
    out = []
    for row, cols in (matrix.get("matrix") or {}).items():
        for col, v in cols.items():
            if row == col or v is None:
                continue
            out.append({"row": row, "col": col, "spread": v, "tone": "pos" if v > 0.005 else "neg" if v < -0.005 else "flat"})
    return out


def notebook_bundle(files: Mapping[str, bytes]) -> bytes:
    """A10: one zip of reflection page, manifest and journal export (stable order, fixed timestamps)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            z.writestr(info, files[name])
    return buf.getvalue()
