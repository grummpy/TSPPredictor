"""Dec 24, 2026 idea pack: noon-cutoff countdown, underwater duration, G-only IFT reminder,
vintage-replay delay stress, journal emotion tags, feature collinearity, fold-size sensitivity,
snapshot provenance footer, small-sample Sharpe mute, contribution-aware simulation, ten named
functions, ten offline add-on pages, and ten connectors.

Educational decision support, not financial advice. Offline and deterministic. Connectors in
tsppredictor/connectors/dec24.py stay off unless called with enabled=True.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import stat
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.backtest.delay import simulate_missed_cutoff_delay
from tsppredictor.backtest.metrics import underwater_series
from tsppredictor.backtest.walkforward import one_hot, simulate_targets
from tsppredictor.calendar import TSPCalendar, noon_cutoff_countdown, projected_holidays
from tsppredictor.data.snapshot import detect_snapshot_price_anomalies, load_snapshot
from tsppredictor.evidence import export_evidence_markdown
from tsppredictor.features.audit import (
    audit_feature_leakage_window,
)
from tsppredictor.journal_insights import summarize_journal_lessons
from tsppredictor.provenance import report_footer_html, snapshot_provenance
from tsppredictor.rules.ift import g_only_third_ift_reminder
from tsppredictor.studies import (
    compare_l2050_glidepath_drift,
    rank_regime_hit_rates,
    rolling_alpha_vs_6040,
)

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
SNAPSHOT = ROOT / "data" / "snapshot"
FUNDS = ("G", "F", "C", "S", "I")
DAILY_COLUMNS = [
    "Date", "L Income", "L 2030", "L 2035", "L 2040", "L 2045", "L 2050", "L 2055", "L 2060",
    "L 2065", "L 2070", "L 2075", "G Fund", "F Fund", "C Fund", "S Fund", "I Fund",
]


def _page(title: str, body: str, note: str = ILLUSTRATION, snapshot: Path = SNAPSHOT) -> str:
    footer = report_footer_html(snapshot)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui;margin:2rem;max-width:60rem;background:#0f1724;color:#e8eef7}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #334;padding:.35rem;text-align:left}"
        ".muted{color:#9aa} .chip{display:inline-block;border:1px solid #d4af37;padding:.2rem .5rem;border-radius:999px}"
        ".gonly{color:#7dcea0} .anon{letter-spacing:.04em}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>{body}<p class='muted'>{html.escape(note)}</p>"
        f"<p class='muted'>{html.escape(NOT_ADVICE)}</p>{footer}</body></html>"
    )


def _table(rows: Iterable[Mapping]) -> str:
    rows = list(rows)
    if not rows:
        return "<p>No rows.</p>"
    keys = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(str(k))}</th>" for k in keys)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(k, '')))}</td>" for k in keys) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- named functions (spec camelCase aliases below)
def compute_underwater_series(nav) -> dict:
    """Daily drawdown percentage and consecutive trading days below peak."""
    series = underwater_series(np.asarray(nav, dtype=float))
    return {
        "drawdown": [None if not np.isfinite(v) else float(v) for v in series["drawdown"]],
        "days_below_peak": [int(v) for v in series["days_below_peak"]],
        "max_days_below_peak": series["max_days_below_peak"],
        "max_drawdown": series["max_drawdown"],
    }


def generate_monthly_ift_ledger(year: int, prices: pd.DataFrame | None = None, targets: np.ndarray | None = None) -> list[dict]:
    """Twelve-month table of simulated transfers, remaining IFT quota, and G-fund retreat dates."""
    if prices is None:
        snap = load_snapshot()
        prices = snap.daily.loc[f"{year}-01-01":f"{year}-12-31", list(FUNDS)].dropna()
    prices = prices.loc[prices.index.year == int(year), list(FUNDS)].dropna()
    if prices.empty:
        return [{"month": f"{year}-{m:02d}", "transfers": 0, "remaining_unrestricted": 2, "g_retreat_dates": ""} for m in range(1, 13)]
    dates = pd.DatetimeIndex(prices.index)
    if targets is None:
        # Educational illustration: month-end switch toward C when C rose that month, else G.
        targets = np.full((len(dates), 5), np.nan)
        month = dates.to_period("M")
        c = prices["C"]
        for i in range(1, len(dates)):
            if month[i] != month[i - 1]:
                up = c.iloc[i - 1] > c.iloc[max(0, i - 21)]
                targets[i - 1] = one_hot("C" if up else "G")
    sim = simulate_targets(dates, targets, lag=1, prices=prices, initial=one_hot("G"))
    posts = [pd.Timestamp(d) for d in sim["post_dates"]]
    weights = sim["weights"]
    ledger = []
    for m in range(1, 13):
        month_posts = [p for p in posts if p.year == year and p.month == m]
        g_dates = []
        for p in month_posts:
            loc = int(dates.get_loc(p))
            # weights[loc] earn the posting-day return before the close transfer.
            if loc + 1 < len(weights):
                post_close = weights[loc + 1]
            elif loc >= 1 and np.isfinite(targets[loc - 1]).all():
                post_close = targets[loc - 1]
            else:
                post_close = weights[loc]
            if post_close[0] >= 0.999:
                g_dates.append(str(p.date()))
        used = min(2, len(month_posts))
        ledger.append({
            "month": f"{year}-{m:02d}",
            "transfers": len(month_posts),
            "remaining_unrestricted": 2 - used,
            "g_retreat_dates": ", ".join(g_dates),
            "g_only_open": len(month_posts) >= 2,
        })
    return ledger


def computeUnderwaterSeries(nav):
    return compute_underwater_series(nav)


def simulateMissedCutoffDelay(trades, calendar=None, prices=None, lag=1):
    return simulate_missed_cutoff_delay(trades, calendar=calendar, prices=prices, lag=lag)


def auditFeatureLeakageWindow(df, bls=None, h15=None):
    return audit_feature_leakage_window(df, bls=bls, h15=h15)


def rankRegimeHitRates(predictions, labels=None):
    return rank_regime_hit_rates(predictions, labels=labels)


def generateMonthlyIftLedger(year, prices=None, targets=None):
    return generate_monthly_ift_ledger(year, prices=prices, targets=targets)


def compareL2050GlidepathDrift(prices=None, l2050=None, window=252):
    if prices is None or l2050 is None:
        snap = load_snapshot()
        prices = snap.daily[list(FUNDS)]
        l2050 = snap.daily["L2050"] if "L2050" in snap.daily.columns else snap.daily.get("L 2050")
    return compare_l2050_glidepath_drift(prices, l2050, window=window)


def exportEvidenceMarkdown(studyId, metrics=None, baseline_deltas=None, provenance=None):
    return export_evidence_markdown(studyId, metrics=metrics, baseline_deltas=baseline_deltas, provenance=provenance)


def detectSnapshotPriceAnomalies(daily=None, jump=0.08):
    return detect_snapshot_price_anomalies(daily=daily, jump=jump)


def summarizeJournalLessons(quarter, entries, prices):
    return summarize_journal_lessons(entries, prices, quarter)


def computeRollingAlphaVs6040(win, strategy, prices):
    return rolling_alpha_vs_6040(strategy, prices, window=win)


# ---------------------------------------------------------------- add-on pages
def regime_flashcards(prices: pd.DataFrame, features: pd.DataFrame, n: int = 8, seed: int = 24) -> str:
    """Anonymized historical snapshots so a reader can practice naming the regime without dates."""
    rng = np.random.default_rng(seed)
    idx = features.dropna(subset=["c_above_sma200", "cpi_yoy"] if "cpi_yoy" in features.columns else ["c_above_sma200"]).index
    idx = idx.intersection(prices.index)
    if len(idx) < n + 30:
        pick = list(idx[20:])
    else:
        locs = rng.choice(np.arange(20, len(idx) - 22), size=min(n, len(idx) - 42), replace=False)
        pick = [idx[int(i)] for i in sorted(locs)]
    cards = []
    answers = []
    for i, stamp in enumerate(pick, 1):
        row = features.loc[stamp]
        trail = prices.loc[:stamp, "C"].pct_change().dropna().iloc[-21:]
        trail_ret = float((1.0 + trail).prod() - 1.0) if len(trail) else None
        trend = "uptrend" if float(row.get("c_above_sma200", 0) or 0) > 0.5 else "downtrend"
        infl = row.get("cpi_yoy")
        infl_txt = "unknown" if pd.isna(infl) else ("high inflation" if float(infl) >= 0.03 else "moderate inflation")
        cards.append(
            f"<article class='card'><h2>Card {i}</h2>"
            f"<p class='anon'>Window W{i:02d}</p>"
            f"<p>Trailing 21-session C Fund return: {'' if trail_ret is None else f'{trail_ret * 100:.2f}%'}</p>"
            f"<p>CPI year-over-year (released): {'' if pd.isna(infl) else f'{float(infl) * 100:.2f}%'}</p>"
            f"<details><summary>Reveal regime label</summary><p>{trend}; {infl_txt}</p></details></article>"
        )
        answers.append({"card": i, "trend": trend, "inflation": infl_txt})
    body = "".join(cards) + "<p>Dates and later returns are hidden until you open the reveal.</p>"
    return _page("TSP Regime Flashcard Trainer", body)


def ift_budget_calendar_wall(year: int, calendar: TSPCalendar | None = None) -> str:
    holidays = sorted(projected_holidays(year))
    rows = [{"date": d.isoformat(), "kind": "TSP/federal closure"} for d in holidays]
    months = []
    for m in range(1, 13):
        months.append({"month": f"{year}-{m:02d}", "unrestricted_ifts": 2, "g_only_after": "unlimited G-only safety moves",
                       "cutoff": "12:00 PM ET on each TSP business day"})
    body = "<h2>Closures</h2>" + _table(rows) + "<h2>Monthly IFT budget</h2>" + _table(months)
    if calendar is not None:
        body += f"<p>Calendar observed through {calendar.last.isoformat()}.</p>"
    return _page(f"IFT Budget Calendar Wall {year}", body)


def fund_correlation_explorer(prices: pd.DataFrame) -> str:
    px = prices[list(FUNDS)].dropna()
    rets = px.pct_change().dropna()
    blocks = []
    for window in (60, 252):
        corr = rets.iloc[-window:].corr()
        rows = [{"fund": a, **{b: round(float(corr.loc[a, b]), 3) for b in FUNDS}} for a in FUNDS]
        blocks.append(f"<h2>Rolling {window}-session correlation</h2>" + _table(rows))
    return _page("Fund Correlation Matrix Explorer", "".join(blocks))


def payday_allocation_lab(balance: float, paycheck: float, current: Mapping[str, float], future: Mapping[str, float]) -> dict:
    """Compare changing future paycheck splits with rebalancing existing balances under IFT rules."""
    def _norm(mix):
        vals = np.array([float(mix.get(f, 0.0)) for f in FUNDS], dtype=float)
        if vals.sum() <= 0:
            raise ValueError("allocation must be positive")
        return vals / vals.sum()

    cur, fut = _norm(current), _norm(future)
    after_contrib = (cur * balance + fut * paycheck)
    after_contrib = after_contrib / after_contrib.sum()
    rebalance_distance = float(np.abs(fut - cur).sum() / 2.0)
    return {
        "kind": "payday_allocation_lab",
        "current": {f: round(float(cur[i]), 4) for i, f in enumerate(FUNDS)},
        "future_paycheck_split": {f: round(float(fut[i]), 4) for i, f in enumerate(FUNDS)},
        "mix_after_one_paycheck": {f: round(float(after_contrib[i]), 4) for i, f in enumerate(FUNDS)},
        "rebalance_one_way_turnover": round(rebalance_distance, 4),
        "ift_note": "Changing a future paycheck split is an investment election. Moving existing balances is an IFT and counts toward the monthly limit.",
        "note": ILLUSTRATION,
    }


def vintage_diff_viewer(revised: pd.DataFrame, first_print: pd.DataFrame, month_col: str = "month",
                        value_col: str = "value") -> str:
    a = revised.copy()
    b = first_print.copy()
    a[month_col] = a[month_col].astype(str).str.slice(0, 7)
    b[month_col] = b[month_col].astype(str).str.slice(0, 7)
    joined = a.merge(b, on=month_col, suffixes=("_revised", "_first"))
    left = value_col + "_revised" if value_col + "_revised" in joined.columns else value_col
    right = value_col + "_first" if value_col + "_first" in joined.columns else "value"
    if left not in joined.columns:
        left = [c for c in joined.columns if c != month_col][0]
    if right not in joined.columns:
        right = [c for c in joined.columns if c not in (month_col, left)][0]
    rows = []
    for rec in joined.itertuples(index=False):
        rv = float(getattr(rec, left))
        fv = float(getattr(rec, right))
        rows.append({"month": getattr(rec, month_col), "first_print": fv, "revised": rv, "revision": round(rv - fv, 4)})
    return _page("Macro Release Vintage Diff Viewer", _table(rows),
                 "First prints are what a decision could have seen. Revisions arrive later.")


def overfitting_stress_bench(returns: np.ndarray, n_trials: int = 20, seed: int = 24) -> dict:
    """Randomized perturbations of a return stream plus a deflated Sharpe."""
    from tsppredictor.backtest.honesty import deflated_sharpe_ratio, period_sharpe

    rng = np.random.default_rng(seed)
    base = np.asarray(returns, dtype=float)
    base = base[np.isfinite(base)]
    trials = []
    for i in range(n_trials):
        noise = rng.normal(0.0, 0.0005, size=len(base))
        shocked = base + noise
        trials.append({"trial": i, "sharpe": float(period_sharpe(shocked))})
    dsr = float(deflated_sharpe_ratio(base, n_trials=max(n_trials, 1)))
    sharpes = [t["sharpe"] for t in trials]
    return {
        "kind": "overfitting_stress_bench",
        "n_trials": n_trials,
        "base_sharpe": float(period_sharpe(base)),
        "deflated_sharpe": dsr,
        "perturbed_sharpe_min": float(min(sharpes)) if sharpes else None,
        "perturbed_sharpe_max": float(max(sharpes)) if sharpes else None,
        "fragile": dsr < 0.95,
        "trials": trials,
        "note": "A high raw Sharpe that collapses after perturbations or deflation is a fragile threshold.",
    }


def withdrawal_sequence_tester(monthly_returns: pd.DataFrame, start: str, years: int = 10,
                               rate: float = 0.04, balance: float = 100_000.0) -> dict:
    """Fixed-percentage vs G-fund-bucket withdrawals across a historical window."""
    frame = monthly_returns.copy()
    if "month" in frame.columns:
        frame = frame.set_index(frame["month"].astype(str).str.slice(0, 7))
    c = pd.to_numeric(frame.get("C Fund", frame.get("C")), errors="coerce") / 100.0
    g = pd.to_numeric(frame.get("G Fund", frame.get("G")), errors="coerce") / 100.0
    months = [m for m in c.dropna().index if str(m) >= start][: years * 12]
    def run(mode: str) -> dict:
        wealth_c, wealth_g = balance * 0.6, balance * 0.4
        path = []
        failed = None
        for i, month in enumerate(months):
            wealth_c *= 1.0 + float(c.loc[month])
            wealth_g *= 1.0 + float(g.loc[month])
            total = wealth_c + wealth_g
            draw = (balance * rate) / 12.0
            if total + 1e-9 < draw:
                failed = month
                path.append(max(total, 0.0))
                break
            if mode == "g_bucket":
                take_g = min(max(wealth_g, 0.0), draw)
                wealth_g -= take_g
                rest = draw - take_g
                if rest > 0:
                    take_c = min(max(wealth_c, 0.0), rest)
                    wealth_c -= take_c
                    if take_c + 1e-9 < rest:
                        failed = month
                        path.append(max(wealth_c + wealth_g, 0.0))
                        break
            else:
                wealth_c -= draw * (wealth_c / total)
                wealth_g -= draw * (wealth_g / total)
            path.append(wealth_c + wealth_g)
            if wealth_c + wealth_g <= 0:
                failed = month
                break
        return {"mode": mode, "final": round(float(path[-1]) if path else 0.0, 2),
                "failed_month": failed, "n_months": len(path)}

    return {"kind": "withdrawal_sequence", "start": start, "years": years, "rate": rate,
            "fixed_percent": run("fixed_percent"), "g_bucket": run("g_bucket"), "note": ILLUSTRATION}


class HypothesisTracker:
    """Pre-register success criteria before peeking at daily-lab results."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"entries": []}, indent=2), encoding="utf-8")

    def _load(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, payload: dict) -> None:
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register(self, hypothesis_id: str, claim: str, success_metric: str, threshold: float) -> dict:
        payload = self._load()
        if any(e["id"] == hypothesis_id for e in payload["entries"]):
            raise ValueError("hypothesis already registered")
        row = {"id": hypothesis_id, "claim": claim, "success_metric": success_metric,
               "threshold": float(threshold), "registered_at": datetime.now(UTC).isoformat(),
               "result": None, "peeked": False}
        payload["entries"].append(row)
        self._save(payload)
        return row

    def record_result(self, hypothesis_id: str, value: float) -> dict:
        payload = self._load()
        for row in payload["entries"]:
            if row["id"] == hypothesis_id:
                if row["result"] is not None:
                    raise ValueError("result already recorded; pre-registration cannot be rewritten")
                row["result"] = float(value)
                row["passed"] = float(value) >= float(row["threshold"])
                row["peeked"] = True
                self._save(payload)
                return row
        raise KeyError(hypothesis_id)

    def peek(self, hypothesis_id: str) -> dict:
        payload = self._load()
        for row in payload["entries"]:
            if row["id"] == hypothesis_id:
                if row["result"] is None:
                    raise ValueError("pre-register and record the result before peeking")
                return row
        raise KeyError(hypothesis_id)


def normalize_tsp_share_csv(text: str) -> str:
    """Clean a manually downloaded TSP CSV into the snapshot daily schema."""
    sample = text.lstrip()
    frame = pd.read_csv(io.StringIO(sample))
    frame.columns = [str(c).strip() for c in frame.columns]
    rename = {}
    for col in frame.columns:
        low = col.lower().replace("_", " ")
        if low in {"date", "pricedate", "price date"}:
            rename[col] = "Date"
        for fund in ("G", "F", "C", "S", "I"):
            if low in {fund.lower(), f"{fund.lower()} fund", f"{fund.lower()}fund"}:
                rename[col] = f"{fund} Fund"
        if low.startswith("l ") or low.startswith("l20") or low == "l income":
            rename[col] = col if col in DAILY_COLUMNS else col
    frame = frame.rename(columns=rename)
    if "Date" not in frame.columns:
        raise ValueError("CSV needs a Date column")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date")
    for col in DAILY_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan
        elif col != "Date":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    out = frame[DAILY_COLUMNS].copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return buf.getvalue()


def archive_study_pack(dist: Path, dest_root: Path, stamp: str | None = None) -> dict:
    """Bundle dist HTML, provenance hashes, and configs into a dated read-only folder."""
    dist = Path(dist)
    stamp = stamp or date.today().isoformat()
    dest = Path(dest_root) / f"study-pack-{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    hashes = {}
    for path in sorted(dist.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(dist)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        hashes[rel.as_posix()] = hashlib.sha256(data).hexdigest()
        copied.append(rel.as_posix())
    manifest = {"stamp": stamp, "files": hashes, "snapshot": snapshot_provenance(), "not_advice": NOT_ADVICE}
    man_path = dest / "STUDY_PACK.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in dest.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return {"dest": str(dest), "n_files": len(copied), "manifest": str(man_path)}


def improvement_payload(now: datetime, calendar: TSPCalendar, unrestricted_used: int = 0) -> dict:
    """Dashboard chips and reminders for the Dec 24 improvements."""
    return {
        "noon_cutoff": noon_cutoff_countdown(now, calendar),
        "g_only_reminder": g_only_third_ift_reminder(unrestricted_used),
        "provenance": snapshot_provenance(),
    }
