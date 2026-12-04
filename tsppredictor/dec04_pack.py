"""Dec 4, 2026 idea pack: macro staleness from the snapshot manifest, refresh order, a small-sample headline,
local-only data notes, the next transfer reset, unstable GMM regimes, a raising leak gate, release links in the
IFT diary, the untested-function census as code, the 21/63 calibration toggle, and ten offline add-on pages.

Educational decision support, not financial advice. Offline and deterministic. The connectors in
tsppredictor/connectors/dec04.py stay off unless called with enabled=True.
"""
from __future__ import annotations

import ast
import csv
import html
import io
import re
import subprocess
from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

from tsppredictor.dec03_pack import NORMAL_LAG_DAYS, _page, _table, fold_leak_check

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
SNAPSHOT = ROOT / "data" / "snapshot"

# Limits for non-FRED manifest files (days between the last observation and today before the file counts as stale).
FILE_LIMITS = {"macro/ff3_factors_daily.csv": 60, "macro/ff3_factors_monthly.csv": 90, "events.csv": 365,
               "tsp_daily_share_prices.csv": 10, "tsp_monthly_returns_pct.csv": 45, "tsp_annual_returns_pct.csv": 400}
# License tier per path prefix, from data/snapshot/SOURCES.md (A bundle, B local with attribution, C never bundle).
LICENSE_TIERS = [("tsp_", "A", "TSP.gov (FRTIB), U.S. government work"), ("events.csv", "A", "Project-authored event list"),
                 ("macro/primary/vix_history_cboe", "C", "Cboe; redistribution needs a license, fetch locally"),
                 ("macro/primary/", "A", "BLS / Federal Reserve, U.S. government work"),
                 ("macro/nyfed_", "B", "Federal Reserve Bank of New York; cite the NY Fed"),
                 ("macro/shiller_", "B", "Robert Shiller data; no license stated, derived from S&P data"),
                 ("macro/nber_", "A", "NBER business cycle dates (public)"),
                 ("macro/fred_", "B", "FRED (St. Louis Fed); some series carry third-party copyright"),
                 ("macro/ff3_", "B", "Kenneth R. French Data Library; local use with citation"),
                 ("macro/gpr_", "A", "Caldara-Iacoviello GPR index, CC BY; cite the paper")]
FALLBACK_RELEASE_URL = {"bls_cpi": "https://www.bls.gov/cpi/", "bls_employment_situation": "https://www.bls.gov/ces/"}


def _manifest(snapshot_dir: Path = SNAPSHOT) -> list[dict]:
    with open(Path(snapshot_dir) / "MANIFEST.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _last_date(key: str) -> date | None:
    try:
        return date.fromisoformat(key) if len(key) == 10 else (pd.Period(key, "M").end_time.date() if re.fullmatch(r"\d{4}-\d{2}", key) else None)
    except ValueError:
        return None


def _series_id(path: str) -> str:
    m = re.match(r"macro/fred_([A-Z0-9]+)\.csv$", path)
    return m.group(1) if m else path


# ---------------------------------------------------------------- 10 functions
def macro_staleness_table(snapshot_dir: Path = SNAPSHOT, today: date | None = None) -> list[dict]:
    """F1/I1: one row per manifest series: last observation, age in days, limit, and status ok/stale/undated."""
    today = today or date.today()
    rows = []
    for r in _manifest(snapshot_dir):
        last = _last_date(r["last_key"])
        sid = _series_id(r["path"])
        limit = NORMAL_LAG_DAYS.get(sid, FILE_LIMITS.get(r["path"], 45))
        age = (today - last).days if last else None
        rows.append({"series": sid, "path": r["path"], "last": last.isoformat() if last else r["last_key"], "age_days": age,
                     "limit_days": limit, "status": "undated" if age is None else ("stale" if age > limit else "ok")})
    return rows


def series_usage(pkg_dir: Path = PKG) -> dict[str, int]:
    """How many package modules mention each FRED series id (the 'pages that use it' count)."""
    texts = [p.read_text(encoding="utf-8") for p in Path(pkg_dir).rglob("*.py")]
    ids = {s for s in NORMAL_LAG_DAYS} | {_series_id(r["path"]) for r in _manifest() if r["path"].startswith("macro/fred_")}
    return {s: sum(1 for t in texts if re.search(rf"\b{s}\b", t)) for s in ids}


def refresh_order(stale_rows: Iterable[Mapping], usage: Mapping[str, int] | None = None) -> list[dict]:
    """F2: stale series ordered by use count (most used first), then by how far past the limit they are."""
    usage = series_usage() if usage is None else usage
    stale = [dict(r) for r in stale_rows if r.get("status") == "stale"]
    for r in stale:
        r["used_by"] = int(usage.get(r["series"], 0))
        r["over_by_days"] = int(r["age_days"] - r["limit_days"])
    return sorted(stale, key=lambda r: (-r["used_by"], -r["over_by_days"], r["series"]))


def small_sample_summary(rows: Iterable[Mapping], small: int = 10, large: int = 30) -> dict:
    """F3/I3: counts of small (<10), medium and large (>=30) event rows, plus a one-line headline."""
    ns = [int(r.get("n", r.get("events", 0))) for r in rows]
    s = sum(n < small for n in ns)
    lg = sum(n >= large for n in ns)
    out = {"rows": len(ns), "small": s, "medium": len(ns) - s - lg, "large": lg}
    if ns and s == len(ns):
        out["headline"] = f"All {len(ns)} rows have fewer than {small} events. Treat every number on this page as anecdotal."
    elif s:
        out["headline"] = f"{s} of {len(ns)} rows have fewer than {small} events and are flagged small."
    else:
        out["headline"] = ""
    return out


def local_only_sources(snapshot_dir: Path = SNAPSHOT, repo_root: Path = ROOT) -> list[dict]:
    """F4/I4: manifest files that are not committed (local-only by license), with their tier."""
    try:
        tracked = set(subprocess.run(["git", "-C", str(repo_root), "ls-files", "data/snapshot"], capture_output=True, text=True,
                                     check=True).stdout.split())
    except (OSError, subprocess.CalledProcessError):
        tracked = None
    rel = Path(snapshot_dir).resolve().relative_to(Path(repo_root).resolve()) if tracked is not None else None
    out = []
    for r in _manifest(snapshot_dir):
        committed = (f"{rel.as_posix()}/{r['path']}" in tracked) if tracked is not None else (Path(snapshot_dir) / r["path"]).exists()
        if not committed:
            tier, _ = license_tier(r["path"])
            out.append({"path": r["path"], "series": _series_id(r["path"]), "tier": tier,
                        "present_here": (Path(snapshot_dir) / r["path"]).exists()})
    return out


@lru_cache(maxsize=64)
def _federal_holidays(year: int) -> frozenset:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    return frozenset(h.date() for h in USFederalHolidayCalendar().holidays(f"{year}-01-01", f"{year}-12-31"))


def next_ift_reset(today: date, calendar=None) -> dict:
    """F5/I7: the first day of next month, when the two-transfer count resets, as a business-day label."""
    first = date(today.year + (today.month == 12), today.month % 12 + 1, 1)
    if calendar is not None:
        is_biz = lambda d: bool(calendar.is_business_day(pd.Timestamp(d)))  # noqa: E731
    else:
        hol = _federal_holidays(first.year)
        is_biz = lambda d: d.weekday() < 5 and d not in hol  # noqa: E731
    biz = first
    while not is_biz(biz):
        biz += timedelta(days=1)
    return {"resets_on": first.isoformat(), "first_business_day": biz.isoformat(),
            "label": f"Your two transfers reset on {first:%a %b} {first.day}; the first business day is {biz:%a %b} {biz.day}."}


def unstable_regimes(agreement: Mapping | pd.Series, floor: float = 0.8) -> list[dict]:
    """F6/I6: periods whose GMM seed agreement falls below ``floor`` (default 80%)."""
    s = pd.Series(agreement, dtype=float).dropna()
    return [{"period": str(k), "agreement": round(float(v), 4)} for k, v in s.items() if v < floor]


def seed_agreement_by_year(frame: pd.DataFrame, seeds: Iterable[int] = range(3)) -> pd.Series:
    """Mean pairwise label agreement between seeds, per calendar year (for the Regime Stability Chart)."""
    from tsppredictor.models.regimes import walk_forward_gmm

    runs = [walk_forward_gmm(frame, seed=int(s)) for s in seeds]
    df = pd.concat(runs, axis=1).dropna()
    if df.empty or df.shape[1] < 2:
        return pd.Series(dtype=float)
    pairs = [(df.iloc[:, i] == df.iloc[:, j]).astype(float) for i in range(df.shape[1]) for j in range(i + 1, df.shape[1])]
    agree = pd.concat(pairs, axis=1).mean(axis=1)
    return agree.groupby(pd.DatetimeIndex(agree.index).year).mean().round(4)


class FoldLeakError(AssertionError):
    pass


def leak_gate(test_starts: Iterable[int], h: int, lag: int) -> None:
    """F7/I9: raise if any fold's training labels reach its test window (runs in the test suite, so CI fails)."""
    bad = fold_leak_check([int(s) for s in test_starts], h, lag)
    if bad:
        raise FoldLeakError(f"{len(bad)} fold(s) leak into their test window: {bad[:10]}")


def release_link(row: Mapping) -> str | None:
    """F8/I8: the official release page for a diary release row (the calendar's source_url, else the series page)."""
    from tsppredictor.data.release_calendar import release

    try:
        r = release(row["series"], row["reference_month"])
    except (KeyError, ValueError):
        return FALLBACK_RELEASE_URL.get(str(row.get("series")))
    return r.url or FALLBACK_RELEASE_URL.get(r.series)


def untested_functions(pkg_dir: Path = PKG, tests_dir: Path = ROOT / "tests") -> list[dict]:
    """F9/I2: public top-level functions never named in any test file, with how many modules call them."""
    tests = "\n".join(p.read_text(encoding="utf-8") for p in Path(tests_dir).rglob("*.py"))
    src = {p: p.read_text(encoding="utf-8") for p in Path(pkg_dir).rglob("*.py")}
    out = []
    for p, text in src.items():
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and not re.search(rf"\b{node.name}\b", tests):
                uses = sum(1 for q, t in src.items() if q != p and re.search(rf"\b{node.name}\b", t))
                out.append({"function": node.name, "module": p.relative_to(Path(pkg_dir).parent).as_posix(), "used_by_modules": uses})
    return sorted(out, key=lambda r: (-r["used_by_modules"], r["module"], r["function"]))


def calibration_toggle_payload(by_horizon: Mapping[int, Mapping], horizon: int) -> dict:
    """F10/I5: chart data for one horizon (21 or 63 sessions), plus the other horizons for the toggle."""
    if horizon not in by_horizon:
        raise ValueError(f"horizon {horizon} not in {sorted(by_horizon)}")
    cal = by_horizon[horizon]
    return {"horizon": int(horizon), "options": sorted(int(h) for h in by_horizon), "calibration": cal,
            "label": f"Outcome after {horizon} trading sessions"}


# ---------------------------------------------------------------- improvements that wrap the functions
def stale_banner(page_series: Iterable[str], table: Iterable[Mapping]) -> str:
    """I1: an HTML banner naming the stale series a page uses (empty when none)."""
    stale = {r["series"]: r for r in table if r["status"] == "stale"}
    hit = [stale[s] for s in page_series if s in stale]
    if not hit:
        return ""
    items = ", ".join(f"{html.escape(r['series'])} ({r['age_days']} days old, limit {r['limit_days']})" for r in hit)
    return f"<div class='stale-banner' role='alert'>Stale data on this page: {items}.</div>"


def local_data_note(page_series: Iterable[str], local: Iterable[Mapping]) -> str:
    """I4: a note when a chart used data that is local-only by license."""
    names = sorted({r["series"] for r in local} & set(page_series))
    return f"This chart used local-only data ({', '.join(names)}); it is not in the repository because of its license." if names else ""


# ---------------------------------------------------------------- 10 add-on pages
def macro_freshness_board(table: list[Mapping], usage: Mapping[str, int] | None = None) -> str:
    usage = series_usage() if usage is None else usage
    rows = [{"series": r["series"], "last": r["last"], "age": r["age_days"], "limit": r["limit_days"], "status": r["status"],
             "bar": "█" * min(30, int((r["age_days"] or 0) / max(1, r["limit_days"]) * 10)), "used_by": usage.get(r["series"], 0)} for r in table]
    return _page("Macro Freshness Board", _table(rows), "Age bars: 10 blocks = at the limit.")


def sample_meter_page(rows: Iterable[Mapping], target: int = 10) -> str:
    out = [{"row": r.get("category", r.get("fund", r.get("row", "?"))), "events": int(r.get("n", 0)), "needs": max(0, target - int(r.get("n", 0)))} for r in rows]
    return _page("Event Study Sample Meter", _table(out), f"Events still needed before a row stops being small (target {target}).")


def paycheck_planner(anchor: date, year: int) -> list[dict]:
    from tsppredictor.connectors.dec03 import pay_dates_biweekly

    pays = pay_dates_biweekly(anchor, date(year, 12, 31))
    out = []
    for m in range(1, 13):
        end = (pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd(0)).date()
        inside = [p for p in pays if p.year == year and p.month == m]
        out.append({"month": f"{year}-{m:02d}", "pay_dates": ", ".join(p.isoformat() for p in inside), "count": len(inside), "month_end": end.isoformat()})
    return out


def roth_split_explorer(per_paycheck: float, roth_pct: float, marginal_now: float, marginal_later: float, paychecks: int = 26) -> dict:
    """Educational what-if: the same pre-tax dollars as Roth or traditional, ignoring growth (which applies to both)."""
    if not 0 <= roth_pct <= 100:
        raise ValueError("roth_pct must be 0-100")
    yearly = per_paycheck * paychecks
    roth, trad = yearly * roth_pct / 100, yearly * (1 - roth_pct / 100)
    return {"yearly": round(yearly, 2), "roth": round(roth, 2), "traditional": round(trad, 2),
            "tax_now_on_roth": round(roth * marginal_now, 2), "tax_later_on_traditional": round(trad * marginal_later, 2),
            "note": "Educational only, not advice. Real outcomes depend on future tax law and your situation."}


def year_end_recap(user_dir: Path, year: int) -> str:
    from tsppredictor.journal_insights import read_ift_diary

    rows = [r for r in read_ift_diary(user_dir) if str(r.get("date", "")).startswith(str(year))]
    by_month: dict[str, int] = {}
    for r in rows:
        by_month[r["month"]] = by_month.get(r["month"], 0) + 1
    body = _table([{"month": k, "transfers": v} for k, v in sorted(by_month.items())]) if rows else "<p>No transfers recorded.</p>"
    return _page(f"{year} TSP Recap", body + f"<p>{len(rows)} transfers recorded.</p>", ILLUSTRATION)


def ift_history_csv(user_dir: Path) -> str:
    from tsppredictor.journal_insights import read_ift_diary

    rows = read_ift_diary(user_dir)
    keys = sorted({k for r in rows for k in r if not isinstance(r[k], dict | list)})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def two_transfer_calendar(user_dir: Path, month: str) -> dict:
    from tsppredictor.journal_insights import ift_month_summary

    s = ift_month_summary(user_dir, month)
    return {"month": month, "used": s["unrestricted_used"], "left": s["unrestricted_left"],
            "rule": "After two transfers this month, only moves into the G Fund are allowed." if s["unrestricted_left"] == 0 else "",
            "reset": next_ift_reset(date.fromisoformat(month + "-01"))["label"]}


def regime_stability_chart(agreement: pd.Series, floor: float = 0.8) -> str:
    rows = [{"year": k, "agreement": f"{v:.0%}", "bar": "█" * int(v * 20), "flag": "unstable" if v < floor else ""} for k, v in agreement.items()]
    return _page("Regime Stability", _table(rows), f"Seed agreement below {floor:.0%} is flagged unstable.")


def leak_check_report(test_starts: Iterable[int], h: int, lag: int, dates: pd.DatetimeIndex | None = None) -> str:
    from tsppredictor.backtest.walkforward import last_train_index

    bad = set(fold_leak_check(list(test_starts), h, lag))
    rows = [{"test_start": (dates[s].date().isoformat() if dates is not None and s < len(dates) else s),
             "last_train": (dates[last_train_index(s, h, lag)].date().isoformat() if dates is not None and last_train_index(s, h, lag) >= 0 else last_train_index(s, h, lag)),
             "result": "LEAK" if s in bad else "pass"} for s in test_starts]
    return _page("Leak Check Report", _table(rows), f"{len(bad)} leaking fold(s) of {len(rows)}.")


def license_tier(path: str) -> tuple[str, str]:
    for prefix, tier, who in LICENSE_TIERS:
        if path.startswith(prefix):
            return tier, who
    return "?", "unknown, check SOURCES.md"


def data_license_sheet(snapshot_dir: Path = SNAPSHOT) -> list[dict]:
    local = {r["path"] for r in local_only_sources(snapshot_dir)}
    out = []
    for r in _manifest(snapshot_dir):
        tier, who = license_tier(r["path"])
        out.append({"path": r["path"], "tier": tier, "source": who, "committed": r["path"] not in local,
                    "may_commit": tier == "A"})
    return out
