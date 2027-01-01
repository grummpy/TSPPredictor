"""Dec 26, 2026 idea pack: IFT quota audit, noon-cutoff lag, vintage gates, small-sample regime bands,
snapshot hash checks, retired L-Fund stitching, journal bias tags, ensemble disagreement, GPR decay,
lockfile headers, ten named functions, ten offline add-on pages, and a lookahead leak harness.

Educational decision support, not financial advice. Offline and deterministic. Connectors in
tsppredictor/connectors/dec26.py stay off unless called with enabled=True. No secrets live here.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, NOT_ADVICE, __version__
from tsppredictor.calendar import ET, TSPCalendar, projected_holidays
from tsppredictor.rules.ift import is_g_only_move

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
SNAPSHOT = ROOT / "data" / "snapshot"
LOCKFILE = ROOT / "requirements.lock"
RISKY = ("C", "S", "I")
SAFE = ("G", "F")
BIAS_PATTERNS = (
    ("panic_g_move", re.compile(r"\b(panic|scared|crash|sell everything|all[- ]?g|flee|fear)\b", re.I)),
    ("fomo_chase", re.compile(r"\b(fomo|chase|can't miss|cannot miss|melt[- ]?up)\b", re.I)),
    ("news_override", re.compile(r"\b(headline|breaking news|twitter|because the news)\b", re.I)),
)
# October 2026 published L Fund targets from TSP.gov (educational snapshot of the glidepath).
L_FUND_TARGETS_OCT_2026 = {
    "L Income": {"G": 66.37, "F": 5.38, "C": 14.69, "S": 3.67, "I": 9.89},
    "L 2030": {"G": 41.73, "F": 5.77, "C": 27.30, "S": 6.82, "I": 18.38},
    "L 2040": {"G": 21.60, "F": 6.65, "C": 37.31, "S": 9.33, "I": 25.11},
    "L 2050": {"G": 11.50, "F": 6.75, "C": 42.51, "S": 10.63, "I": 28.61},
}
L_FUND_TERMINAL = {"G": 64.75, "F": 5.25, "C": 15.60, "S": 3.90, "I": 10.50}
IRS_LIMITS = {
    2025: {"deferral": 23500, "catchup": 7500, "catchup_60_63": 11250, "annual_additions": 70000},
    2026: {"deferral": 24500, "catchup": 8000, "catchup_60_63": 11250, "annual_additions": 72000},
}
RETIRED_HANDOFFS = (
    ("L 2010", "2010-12", "L Income"),
    ("L 2020", "2020-06", "L Income"),
    ("L 2025", "2025-05", "L Income"),
)
CADENCE_DAYS = {
    "tsp_daily_share_prices.csv": 10,
    "tsp_monthly_returns_pct.csv": 45,
    "tsp_annual_returns_pct.csv": 400,
    "tsp_retired_lfunds_monthly_returns_pct.csv": 45,
    "events.csv": 365,
    "macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv": 10,
    "macro/primary/bls_cpi_unemployment_monthly.csv": 75,
    "macro/primary/bls_release_calendar.csv": 90,
    "macro/gpr_daily_caldara_iacoviello.csv": 21,
    "macro/gpr_monthly_caldara_iacoviello.csv": 60,
    "macro/nber_business_cycle_dates.csv": 400,
}


def _page(title: str, body: str, note: str = "") -> str:
    return (
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<h1>{html.escape(title)}</h1>{body}"
        f"<p><small>{html.escape(note)} {ILLUSTRATION}</small></p>"
    )


def _table(rows: list[Mapping]) -> str:
    if not rows:
        return "<p>No rows.</p>"
    cols = list(rows[0])
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def _as_month(value) -> str:
    if isinstance(value, date) and not isinstance(value, datetime):
        return f"{value.year:04d}-{value.month:02d}"
    text = str(value)
    return text[:7]


def _weights(mix) -> np.ndarray:
    from tsppredictor.rules.ift import as_weights

    return as_weights(mix)


# ---------------------------------------------------------------- improvements
def ift_quota_audit(sim: Mapping) -> dict:
    """I1: confirm a simulator result never used more than two unrestricted IFTs in a month."""
    used = dict(sim.get("month_used") or {})
    over = {m: n for m, n in used.items() if int(n) > 2}
    return {
        "ok": not over,
        "months": len(used),
        "max_unrestricted": max((int(n) for n in used.values()), default=0),
        "over_limit": over,
        "rule": "5 CFR 1601.32: two unrestricted IFTs per calendar month, then G-Fund-only.",
    }


def assert_ift_quota(sim: Mapping) -> dict:
    audit = ift_quota_audit(sim)
    if not audit["ok"]:
        raise AssertionError(f"IFT quota exceeded: {audit['over_limit']}")
    return audit


@lru_cache(maxsize=1)
def _default_tsp_calendar() -> TSPCalendar:
    from tsppredictor.data.snapshot import load_snapshot

    return TSPCalendar(load_snapshot().daily.index)


def noon_cutoff_lag(when: datetime, calendar: TSPCalendar | None = None) -> dict:
    """I2: lag 1 before noon ET on a TSP business day; lag 2 at/after noon or on a closed day."""
    if when.tzinfo is None:
        aware = when.replace(tzinfo=ET)
    else:
        aware = when.astimezone(ET)
    after_noon = (aware.hour, aware.minute, aware.second, aware.microsecond) >= (12, 0, 0, 0)
    day = aware.date()
    if calendar is not None:
        business = calendar.is_business_day(day)
        posted = calendar.posting_date(aware).isoformat()
    else:
        default = _default_tsp_calendar()

        def is_open(d: date) -> bool:
            if default.first <= d <= default.all_dates[-1]:
                return default.is_business_day(d)
            return d.weekday() < 5 and d not in projected_holidays(d.year)

        business = is_open(day)
        posting = day
        if not business or after_noon:
            posting = day + timedelta(days=1)
            while not is_open(posting):
                posting += timedelta(days=1)
        posted = posting.isoformat()
    lag = 1 if business and not after_noon else 2
    return {
        "requested_at": aware.isoformat(),
        "after_noon_et": after_noon,
        "business_day": business,
        "lag": lag,
        "posting_date": posted,
        "rule": "A request at or after 12:00 PM ET posts the next TSP business day.",
    }


def gate_bls_as_of(bls: pd.DataFrame, as_of: date | str) -> pd.DataFrame:
    """I3: keep only CPI/unemployment months whose BLS release date is strictly before as_of."""
    from tsppredictor.features.lags import cpi_available_date, unemployment_available_date

    cutoff = date.fromisoformat(str(as_of)[:10]) if not isinstance(as_of, date) else as_of
    out = bls.copy()
    out["month"] = out["month"].astype(str).str.slice(0, 7)
    keep_cpi, keep_jobs = [], []
    for month in out["month"]:
        keep_cpi.append(cpi_available_date(month) < cutoff)
        keep_jobs.append(unemployment_available_date(month) < cutoff)
    out.loc[~pd.Series(keep_cpi, index=out.index), "cpi_u_sa"] = np.nan
    out.loc[~pd.Series(keep_jobs, index=out.index), "unemployment_rate_sa"] = np.nan
    return out


def regime_confidence_bands(
    returns: pd.Series | np.ndarray,
    labels: pd.Series | Sequence,
    *,
    min_n: int = 30,
    n_boot: int = 400,
    seed: int = 0,
) -> list[dict]:
    """I4: bootstrap mean-return bands for every regime; flag regimes with fewer than min_n observations."""
    values = pd.Series(np.asarray(returns, dtype=float))
    labs = pd.Series(list(labels))
    rng = np.random.default_rng(seed)
    rows = []
    for name, idx in labs.groupby(labs).groups.items():
        sample = values.iloc[list(idx)].to_numpy(dtype=float)
        sample = sample[np.isfinite(sample)]
        n = int(len(sample))
        mean = float(sample.mean()) if n else None
        lo = hi = None
        if n >= 2:
            draws = rng.choice(sample, size=(n_boot, n), replace=True).mean(axis=1)
            lo, hi = (float(x) for x in np.quantile(draws, [0.05, 0.95]))
        rows.append(
            {
                "regime": str(name),
                "n": n,
                "mean": None if mean is None else round(mean, 6),
                "ci90_low": None if lo is None else round(lo, 6),
                "ci90_high": None if hi is None else round(hi, 6),
                "small_sample": n < min_n,
                "seed": seed,
                "n_boot": n_boot,
            }
        )
    return rows


def verify_snapshot_hashes(snapshot_dir: Path | None = None) -> dict:
    """I5: SHA-256 check of every present MANIFEST.csv row. Missing Tier B/C files are allowed."""
    from tsppredictor.data.snapshot import verify_manifest
    from tsppredictor.paths import snapshot_dir as default_snapshot

    root = Path(snapshot_dir) if snapshot_dir is not None else default_snapshot()
    report = verify_manifest(root)
    report["manifest_sha256"] = hashlib.sha256((root / "MANIFEST.csv").read_bytes()).hexdigest() if (root / "MANIFEST.csv").exists() else None
    return report


def require_snapshot_hashes(snapshot_dir: Path | None = None) -> dict:
    report = verify_snapshot_hashes(snapshot_dir)
    if not report.get("ok"):
        raise ValueError(
            "Snapshot MANIFEST.csv hash check failed: "
            f"mismatched={report.get('mismatched')}, required_missing={report.get('required_missing')}"
        )
    return report


def retired_lfund_stitching_check(
    retired: pd.DataFrame,
    monthly: pd.DataFrame,
    *,
    tol_pp: float = 0.15,
) -> dict:
    """I6: last published month of each retired L Fund should match L Income that month (roll-in)."""
    ret = retired.copy()
    ret["month"] = ret["month"].astype(str).str.slice(0, 7)
    mon = monthly.copy()
    mon["month"] = mon["month"].astype(str).str.slice(0, 7)
    income = mon.set_index("month")["L Income"] if "L Income" in mon.columns else pd.Series(dtype=float)
    rows = []
    ok = True
    for fund, last_month, successor in RETIRED_HANDOFFS:
        if fund not in ret.columns:
            rows.append({"fund": fund, "ok": False, "reason": "retired column missing"})
            ok = False
            continue
        series = pd.to_numeric(ret.set_index("month")[fund], errors="coerce")
        last_val = series.get(last_month)
        succ = pd.to_numeric(income.get(last_month), errors="coerce") if last_month in income.index else np.nan
        if not np.isfinite(last_val) or not np.isfinite(succ):
            rows.append({"fund": fund, "month": last_month, "ok": False, "reason": "missing handoff return"})
            ok = False
            continue
        gap = abs(float(last_val) - float(succ))
        row_ok = gap <= tol_pp
        ok = ok and row_ok
        rows.append(
            {
                "fund": fund,
                "successor": successor,
                "month": last_month,
                "retired_return_pct": round(float(last_val), 4),
                "successor_return_pct": round(float(succ), 4),
                "gap_pp": round(gap, 4),
                "ok": row_ok,
            }
        )
    return {"ok": ok, "tol_pp": tol_pp, "handoffs": rows}


def tag_journal_bias(entry: Mapping) -> dict:
    """I7: tag emotional overrides from the reason text and an optional G-Fund panic move."""
    reason = str(entry.get("reason") or "")
    tags = [name for name, pat in BIAS_PATTERNS if pat.search(reason)]
    fund = str(entry.get("fund") or "").upper()
    if fund == "G" and "panic_g_move" not in tags and re.search(r"\b(g fund|to g|into g)\b", reason, re.I):
        tags.append("panic_g_move")
    return {"date": entry.get("date"), "fund": fund, "tags": tags, "reason": reason}


def journal_bias_cost(entries: Iterable[Mapping], prices: pd.DataFrame, model_fund: str = "C", days: int = 21) -> dict:
    """Realized cost of tagged overrides versus a model baseline fund over ``days`` sessions."""
    from tsppredictor.journal_insights import entry_outcome

    tagged = []
    cost = 0.0
    n = 0
    for entry in entries:
        tagged_row = {**dict(entry), **tag_journal_bias(entry)}
        if not tagged_row["tags"]:
            tagged.append(tagged_row)
            continue
        chosen = entry_outcome(entry, days, prices)
        baseline = entry_outcome({**dict(entry), "fund": model_fund}, days, prices)
        delta = None
        if chosen["status"] == "complete" and baseline["status"] == "complete":
            delta = float(chosen["return"] - baseline["return"])
            cost += delta
            n += 1
        tagged_row["override_minus_baseline"] = delta
        tagged.append(tagged_row)
    return {
        "n_tagged_complete": n,
        "sum_override_minus_baseline": round(cost, 6),
        "mean_override_minus_baseline": None if n == 0 else round(cost / n, 6),
        "model_fund": model_fund,
        "days": days,
        "entries": tagged,
        "note": "Negative means the tagged override trailed the baseline fund. Not advice.",
    }


def ensemble_disagreement(momentum_fund: str, macro_fund: str, vol_fund: str) -> dict:
    """I8: flag when momentum, macro, and volatility sleeves split C/S/I versus G/F."""
    picks = {"momentum": momentum_fund, "macro": macro_fund, "volatility": vol_fund}
    buckets = {k: ("risky" if v in RISKY else "defensive") for k, v in picks.items()}
    unique = set(buckets.values())
    disagree = len(unique) > 1
    score = 0.0 if not disagree else (2.0 / 3.0 if list(buckets.values()).count("risky") in (1, 2) else 1.0)
    banner = ""
    if disagree:
        banner = (
            "Ensemble disagreement: momentum/macro/volatility sleeves split "
            f"{picks['momentum']}/{picks['macro']}/{picks['volatility']} across C/S/I vs G/F."
        )
    return {"picks": picks, "buckets": buckets, "disagree": disagree, "score": round(score, 4), "banner": banner}


def gpr_decay_curve(gpr_z: pd.Series, half_life: float = 10.0) -> pd.Series:
    """I9: exponential decay of GPR z-score spikes with the given half-life in rows."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    decay = 0.5 ** (1.0 / float(half_life))
    values = pd.to_numeric(gpr_z, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    prev = 0.0
    started = False
    for i, value in enumerate(values):
        if not np.isfinite(value):
            out[i] = prev if started else np.nan
            if started:
                prev *= decay
            continue
        prev = max(float(value), prev * decay) if started else float(value)
        started = True
        out[i] = prev
    return pd.Series(out, index=gpr_z.index, name="gpr_decay")


def lockfile_header(seed: int = 0) -> dict:
    """I10: deterministic seed and package-version header for report outputs."""
    packages = {}
    if LOCKFILE.exists():
        for line in LOCKFILE.read_text(encoding="utf-8").splitlines():
            if "==" in line:
                name, ver = line.split("==", 1)
                packages[name.strip()] = ver.strip()
    digest = hashlib.sha256(LOCKFILE.read_bytes()).hexdigest() if LOCKFILE.exists() else None
    return {
        "seed": int(seed),
        "package_version": __version__,
        "lockfile_sha256": digest,
        "packages": packages,
        "reproducible": True,
    }


def stamp_report_payload(payload: dict, seed: int = 0) -> dict:
    out = dict(payload)
    out["reproducibility"] = lockfile_header(seed)
    return out


# ---------------------------------------------------------------- 10 functions (camelCase as specified)
IFT_ACCOUNTS = ("civilian", "uniformed")


def _ift_account(value) -> str | None:
    """Normalize an account label; None when the row or caller names no account."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("_", "-").replace(" ", "-")
    if not text:
        return None
    if text in {"uniformed-services", "uniformed-service", "military"}:
        return "uniformed"
    return text


def _ift_budget_for_rows(key: str, rows: list[Mapping], account: str | None) -> dict:
    unrestricted = 0
    g_only_after = 0
    current = None
    for row in rows:
        target = row.get("target") or row.get("to")
        counted = row.get("counted_as_unrestricted")
        if counted is None:
            counted = unrestricted < 2
        if counted:
            unrestricted += 1
        else:
            g_only_after += 1
        current = target
    left = max(0, 2 - unrestricted)
    return {
        "month": key,
        "account": account,
        "unrestricted_used": unrestricted,
        "unrestricted_remaining": left,
        "g_only_after_limit": g_only_after,
        "g_only_still_allowed": True,
        "current": current,
        "rule": "After two unrestricted IFTs, only moves that do not decrease G or increase F/C/S/I remain.",
    }


def checkIftBudgetRemaining(month, tradeLog, account=None) -> dict:
    """Remaining unrestricted IFTs and G-Fund-only moves for one account in a calendar month.

    Civilian and uniformed-services accounts keep separate monthly quotas, and every
    ``TransferBook.log`` row names its ``account``. Pass ``account`` to count only that
    account. When no account is given and the log mixes several accounts, the quotas are
    not pooled: the result carries one budget per account under ``"accounts"``, and the
    top-level counters describe the account with the most unrestricted IFTs left (the
    least restrictive reading), with ``"account_required": True``.
    """
    key = _as_month(month)
    wanted = _ift_account(account)
    rows = []
    for raw in tradeLog or []:
        row_month = raw.get("month") or _as_month(raw.get("date") or raw.get("posting_date") or "")
        if row_month == key and raw.get("accepted", True):
            rows.append(raw)
    if wanted is not None:
        # Rows without an account label belong to a single-account log and stay counted.
        mine = [row for row in rows if _ift_account(row.get("account")) in (None, wanted)]
        return _ift_budget_for_rows(key, mine, wanted)
    labeled = sorted({a for a in (_ift_account(row.get("account")) for row in rows) if a is not None})
    if len(labeled) <= 1:
        return _ift_budget_for_rows(key, rows, labeled[0] if labeled else None)
    per_account = {}
    for name in labeled:
        mine = [row for row in rows if _ift_account(row.get("account")) in (None, name)]
        per_account[name] = _ift_budget_for_rows(key, mine, name)
    best = max(labeled, key=lambda name: (per_account[name]["unrestricted_remaining"], name == "civilian"))
    out = dict(per_account[best])
    out["account"] = None
    out["account_required"] = True
    out["accounts"] = per_account
    return out


def simulateCutoffDelayImpact(signals, prices) -> dict:
    """Basis-point drag of T+1 (after-noon / next session) execution versus same-day close.

    Both paths are valued through the close two sessions after the signal. During the
    waiting session, the delayed path holds the optional from_fund, or cash if omitted.
    Each signal is an independent scenario, and the scenarios are compounded.
    """
    px = prices.copy()
    if not isinstance(px.index, pd.DatetimeIndex):
        px.index = pd.to_datetime(px.index)
    px = px.sort_index()
    same, delayed = 1.0, 1.0
    n = 0
    for sig in signals:
        stamp = pd.Timestamp(sig["date"] if isinstance(sig, Mapping) else sig)
        fund = (sig.get("fund") if isinstance(sig, Mapping) else "C") or "C"
        if fund not in px.columns:
            continue
        loc = int(px.index.searchsorted(stamp, side="left"))
        if loc + 2 >= len(px):
            continue
        p0 = float(px[fund].iloc[loc])
        p1 = float(px[fund].iloc[loc + 1])
        p2 = float(px[fund].iloc[loc + 2])
        if not all(np.isfinite(v) and v > 0 for v in (p0, p1, p2)):
            continue
        waiting = 1.0
        from_fund = sig.get("from_fund") if isinstance(sig, Mapping) else None
        if from_fund is not None:
            if from_fund not in px.columns:
                continue
            h0 = float(px[from_fund].iloc[loc])
            h1 = float(px[from_fund].iloc[loc + 1])
            if not all(np.isfinite(v) and v > 0 for v in (h0, h1)):
                continue
            waiting = h1 / h0
        same *= p2 / p0
        delayed *= waiting * (p2 / p1)
        n += 1
    drag = (same - delayed) * 10000.0
    return {
        "n_signals": n,
        "same_day_wealth": round(same, 6),
        "next_session_wealth": round(delayed, 6),
        "drag_bps": round(float(drag), 2),
        "note": (
            "Independent two-session scenarios: both paths end at the close two sessions after the signal. "
            "Same-day buys at the signal-date close; T+1 buys at the next close and meanwhile holds "
            "from_fund, or cash when from_fund is omitted. Not advice."
        ),
    }


def auditMacroFeatureVintage(asOfDate) -> dict:
    """Verify CPI/unemployment features on asOfDate use only releases strictly before that date."""
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.features.lags import cpi_available_date, unemployment_available_date
    from tsppredictor.features.pipeline import build_features

    as_of = date.fromisoformat(str(asOfDate)[:10])
    snap = load_snapshot()
    prices = snap.daily[["G", "F", "C", "S", "I"]]
    gated = gate_bls_as_of(snap.bls, as_of)
    features = build_features(prices.loc[: pd.Timestamp(as_of)], snap.h15, gated, snap.gpr_daily, snap.events)
    leaks = []
    for month in snap.bls["month"].astype(str).str.slice(0, 7):
        cpi_on = cpi_available_date(month)
        jobs_on = unemployment_available_date(month)
        if cpi_on >= as_of and pd.notna(gated.loc[gated["month"].astype(str).str.slice(0, 7) == month, "cpi_u_sa"]).any():
            leaks.append({"series": "cpi", "month": month, "release": cpi_on.isoformat()})
        if jobs_on >= as_of and pd.notna(
            gated.loc[gated["month"].astype(str).str.slice(0, 7) == month, "unemployment_rate_sa"]
        ).any():
            leaks.append({"series": "unemployment", "month": month, "release": jobs_on.isoformat()})
    last = features.iloc[-1] if len(features) else None
    return {
        "as_of": as_of.isoformat(),
        "ok": not leaks,
        "leaks": leaks,
        "cpi_yoy": None if last is None or pd.isna(last.get("cpi_yoy")) else float(last["cpi_yoy"]),
        "unemp_gap": None if last is None or pd.isna(last.get("unemp_gap")) else float(last["unemp_gap"]),
        "rows": int(len(features)),
    }


def rankDrawdownRecoveryWindows(fundSeries) -> list[dict]:
    """Peak-to-trough depth inside each NBER recession and months from that trough until the fund
    regains its pre-drawdown peak, searching the fund history after the recession ends too.
    ``months_to_recovery`` is None only when the fund has not recovered by the end of the data."""
    from tsppredictor.data.snapshot import load_snapshot

    snap = load_snapshot()
    nber = snap.nber
    monthly = fundSeries if isinstance(fundSeries, pd.DataFrame) else snap.monthly
    month = monthly["month"].astype(str).str.slice(0, 7) if "month" in monthly.columns else None
    name_map = {"G": "G Fund", "F": "F Fund", "C": "C Fund", "S": "S Fund", "I": "I Fund"}
    rows = []
    for peak, trough in zip(nber["peak"], nber["trough"], strict=False):
        if pd.isna(peak) or pd.isna(trough):
            continue
        start = str(peak)[:7]
        end = str(trough)[:7]
        if start < "1987-04":
            continue
        for fund, col in name_map.items():
            if month is None or col not in monthly.columns:
                continue
            mask = (month >= start) & (month <= end)
            rets = pd.to_numeric(monthly.loc[mask, col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(rets).sum() < 2:
                continue
            # The drawdown itself is measured inside the recession window, but recovery often
            # comes after the NBER trough, so the wealth path continues to the end of the history.
            later = month >= start
            path_months = month.loc[later].tolist()
            path_rets = pd.to_numeric(monthly.loc[later, col], errors="coerce").to_numpy(dtype=float)
            wealth_path = np.cumprod(1.0 + np.where(np.isfinite(path_rets), path_rets / 100.0, 0.0))
            in_window = np.array([m <= end for m in path_months], dtype=bool)
            wealth = wealth_path[in_window]
            # Start at wealth 1.0 before the first month's return, without changing month offsets.
            peak_w = np.maximum.accumulate(np.maximum(wealth, 1.0))
            dd = wealth / peak_w - 1.0
            depth = float(dd.min())
            trough_pos = int(np.argmin(dd))
            trough_i = int(np.flatnonzero(in_window)[trough_pos])
            recover = None
            recovery_month = None
            after = wealth_path[trough_i:]
            target = peak_w[trough_pos]
            hits = np.where(after >= target - 1e-12)[0]
            if len(hits):
                recover = int(hits[0])
                recovery_month = path_months[trough_i + recover]
            rows.append(
                {
                    "fund": fund,
                    "peak": start,
                    "trough": end,
                    "depth": round(depth, 6),
                    "months_to_recovery": recover,
                    "recovery_month": recovery_month,
                }
            )
    rows.sort(key=lambda r: (r["depth"], r["fund"], r["peak"]))
    return rows


def scoreJournalAdherenceAlpha(journalPath) -> dict:
    """Compare journal decisions with a C Fund baseline over rolling 12-month windows."""
    from tsppredictor.data.snapshot import core_prices, load_snapshot
    from tsppredictor.journal import read_journal

    path = Path(journalPath)
    entries = read_journal(path) if path.exists() else []
    prices = core_prices(load_snapshot())
    windows = []
    if not entries:
        return {"n": 0, "windows": [], "note": "No journal entries."}
    dates = sorted({e["date"] for e in entries})
    start = pd.Timestamp(dates[0])
    end = pd.Timestamp(dates[-1])
    cursor = start
    while cursor <= end:
        stop = cursor + pd.DateOffset(months=12)
        chunk = [e for e in entries if cursor <= pd.Timestamp(e["date"]) < stop]
        if chunk:
            alpha = []
            for e in chunk:
                from tsppredictor.journal_insights import entry_outcome

                chosen = entry_outcome(e, 21, prices)
                base = entry_outcome({**e, "fund": "C"}, 21, prices)
                if chosen["status"] == "complete" and base["status"] == "complete":
                    alpha.append(chosen["return"] - base["return"])
            windows.append(
                {
                    "from": cursor.date().isoformat(),
                    "to": min(stop, end).date().isoformat(),
                    "n": len(chunk),
                    "mean_alpha_vs_c": None if not alpha else round(float(np.mean(alpha)), 6),
                }
            )
        cursor = stop
    finite = [w["mean_alpha_vs_c"] for w in windows if w["mean_alpha_vs_c"] is not None]
    return {
        "n": len(entries),
        "windows": windows,
        "mean_alpha_vs_c": None if not finite else round(float(np.mean(finite)), 6),
        "note": "Alpha is the 21-session return of the journal fund minus the C Fund. Not advice.",
    }


def buildYieldCurveInversionRegimeTable(h15: pd.DataFrame | None = None) -> list[dict]:
    """10Y-2Y and 10Y-3M spreads labeled inverted / flat / normal."""
    if h15 is None:
        from tsppredictor.data.snapshot import load_snapshot

        h15 = load_snapshot().h15
    frame = h15.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    rows = []
    for rec in frame.itertuples(index=False):
        s2 = getattr(rec, "spread_10y_2y", np.nan)
        s3 = getattr(rec, "spread_10y_3m", np.nan)
        if not (np.isfinite(s2) or np.isfinite(s3)):
            continue

        def label(spread):
            if not np.isfinite(spread):
                return "unavailable"
            if spread < 0:
                return "inverted"
            if spread < 0.25:
                return "flat"
            return "normal"

        rows.append(
            {
                "date": pd.Timestamp(rec.date).date().isoformat(),
                "spread_10y_2y": None if not np.isfinite(s2) else round(float(s2), 4),
                "spread_10y_3m": None if not np.isfinite(s3) else round(float(s3), 4),
                "regime_10y_2y": label(s2),
                "regime_10y_3m": label(s3),
            }
        )
    return rows


def exportDailyLabSummaryJson(asOfDate, dest: Path | None = None) -> dict:
    """Schema-versioned JSON brief that a HUD tsp.py reader can ingest."""
    from tsppredictor.data.snapshot import load_snapshot

    as_of = str(asOfDate)[:10]
    snap = load_snapshot()
    daily = snap.daily.loc[: pd.Timestamp(as_of)]
    last = daily.iloc[-1]
    payload = {
        "schema_version": 1,
        "kind": "tsp_daily_lab_summary",
        "as_of": as_of,
        "data_as_of": str(daily.index.max().date()),
        "prices": {fund: None if not np.isfinite(last[fund]) else round(float(last[fund]), 4) for fund in FUNDS},
        "not_advice": NOT_ADVICE,
        "reproducibility": lockfile_header(0),
    }
    if dest is not None:
        Path(dest).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def stressTestInflationShock(allocation, shockBps) -> dict:
    """Portfolio sensitivity using historical CPI surprise episodes."""
    from tsppredictor.data.snapshot import load_snapshot

    weights = _weights(allocation)
    shock = float(shockBps) / 10000.0
    snap = load_snapshot()
    bls = snap.bls.copy()
    bls["cpi_u_sa"] = pd.to_numeric(bls["cpi_u_sa"], errors="coerce")
    yoy = bls["cpi_u_sa"] / bls["cpi_u_sa"].shift(12) - 1.0
    surprise = yoy.diff()
    hits = bls.loc[surprise.abs() >= max(abs(shock), 0.003), "month"].astype(str).str.slice(0, 7).tolist()
    monthly = snap.monthly.copy()
    monthly["month"] = monthly["month"].astype(str).str.slice(0, 7)
    name_map = {"G": "G Fund", "F": "F Fund", "C": "C Fund", "S": "S Fund", "I": "I Fund"}
    episode_rets = []
    for month in hits:
        row = monthly.loc[monthly["month"] == month]
        if row.empty:
            continue
        vec = []
        ok = True
        for fund in FUNDS:
            val = pd.to_numeric(row[name_map[fund]], errors="coerce").iloc[0]
            if not np.isfinite(val):
                ok = False
                break
            vec.append(float(val) / 100.0)
        if ok:
            episode_rets.append(float(np.dot(weights, vec)))
    mean = float(np.mean(episode_rets)) if episode_rets else None
    return {
        "shock_bps": float(shockBps),
        "n_episodes": len(episode_rets),
        "mean_portfolio_return": None if mean is None else round(mean, 6),
        "allocation": {fund: round(float(weights[i]), 4) for i, fund in enumerate(FUNDS)},
        "note": "Historical months whose CPI YoY change was at least the shock size. Not a forecast.",
    }


def detectSnapshotStalenessBySource(snapshot_dir: Path | None = None, today: date | None = None) -> list[dict]:
    """Flag each snapshot CSV whose last observation is older than its expected cadence."""
    root = Path(snapshot_dir) if snapshot_dir is not None else SNAPSHOT
    today = today or date.today()
    manifest = pd.read_csv(root / "MANIFEST.csv")
    rows = []
    for rec in manifest.itertuples(index=False):
        path = str(rec.path)
        last = str(rec.last_key)
        limit = CADENCE_DAYS.get(path, 45)
        last_date = None
        try:
            last_date = date.fromisoformat(last) if len(last) == 10 else pd.Period(last, "M").end_time.date()
        except (ValueError, TypeError):
            last_date = None
        age = None if last_date is None else (today - last_date).days
        status = "undated" if age is None else ("stale" if age > limit else "ok")
        rows.append(
            {
                "path": path,
                "last": last,
                "age_days": age,
                "limit_days": limit,
                "status": status,
                "present": (root / path).exists(),
            }
        )
    return rows


def generateMonthlyRebalanceChecklist(
    targetMix, currentMix=None, month: str | None = None, trade_log=None, account=None
) -> dict:
    """Plain-English IFT steps: current vs target, and whether the move consumes an unrestricted IFT.

    ``account`` ("civilian" or "uniformed") selects which account's monthly IFT quota applies.
    """
    target = _weights(targetMix)
    current = _weights(currentMix if currentMix is not None else "G")
    month = month or date.today().strftime("%Y-%m")
    budget = checkIftBudgetRemaining(month, trade_log or [], account=account)
    g_only = is_g_only_move(current, target)
    same = bool(np.allclose(current, target, atol=1e-8))
    consumes = (not same) and (budget["unrestricted_remaining"] > 0 or not g_only)
    allowed = (not same) and (budget["unrestricted_remaining"] > 0 or g_only)
    steps = []
    if same:
        steps.append("No allocation change. This request would be rejected and would not count.")
    else:
        for i, fund in enumerate(FUNDS):
            delta = (target[i] - current[i]) * 100.0
            if abs(delta) >= 0.05:
                direction = "increase" if delta > 0 else "decrease"
                steps.append(f"{direction} {fund} from {current[i]*100:.1f}% to {target[i]*100:.1f}%.")
        if budget["unrestricted_remaining"] == 0 and not g_only:
            steps.append("Blocked: two unrestricted IFTs are already used this month and this is not a G-only move.")
        elif budget["unrestricted_remaining"] == 0 and g_only:
            steps.append("This is a G-Fund-only move after the monthly limit; it does not consume an unrestricted IFT.")
        elif consumes:
            steps.append(
                f"This posts as unrestricted IFT #{budget['unrestricted_used'] + 1} of 2 for {month}."
            )
    if budget.get("account_required"):
        parts = ", ".join(
            f"{name}: {info['unrestricted_remaining']} left" for name, info in sorted(budget["accounts"].items())
        )
        steps.append(
            "The trade log mixes accounts with separate monthly quotas; pass account to check one of them "
            f"({parts})."
        )
    return {
        "month": month,
        "account": budget.get("account"),
        "current": {fund: round(float(current[i]) * 100.0, 2) for i, fund in enumerate(FUNDS)},
        "target": {fund: round(float(target[i]) * 100.0, 2) for i, fund in enumerate(FUNDS)},
        "g_only": g_only,
        "allowed": allowed or same,
        "consumes_unrestricted_ift": bool(consumes and allowed),
        "budget": budget,
        "steps": steps,
        "not_advice": NOT_ADVICE,
    }


# snake_case aliases
check_ift_budget_remaining = checkIftBudgetRemaining
simulate_cutoff_delay_impact = simulateCutoffDelayImpact
audit_macro_feature_vintage = auditMacroFeatureVintage
rank_drawdown_recovery_windows = rankDrawdownRecoveryWindows
score_journal_adherence_alpha = scoreJournalAdherenceAlpha
build_yield_curve_inversion_regime_table = buildYieldCurveInversionRegimeTable
export_daily_lab_summary_json = exportDailyLabSummaryJson
stress_test_inflation_shock = stressTestInflationShock
detect_snapshot_staleness_by_source = detectSnapshotStalenessBySource
generate_monthly_rebalance_checklist = generateMonthlyRebalanceChecklist


# ---------------------------------------------------------------- 10 add-on programs
def ift_calendar_cutoff_desk(
    month: str, trade_log=None, calendar: TSPCalendar | None = None, account=None
) -> str:
    year, mon = (int(x) for x in month.split("-"))
    budget = checkIftBudgetRemaining(month, trade_log or [], account=account)
    start = date(year, mon, 1)
    end = (date(year + (mon == 12), mon % 12 + 1, 1) - timedelta(days=1))
    holidays = projected_holidays(year)
    rows = []
    cursor = start
    while cursor <= end:
        closed = cursor.weekday() >= 5 or cursor in holidays
        if calendar is not None:
            closed = not calendar.is_business_day(cursor)
        rows.append(
            {
                "date": cursor.isoformat(),
                "weekday": cursor.strftime("%a"),
                "status": "closed" if closed else "open",
                "cutoff": "" if closed else "12:00 PM ET",
            }
        )
        cursor += timedelta(days=1)
    if budget.get("account_required"):
        summary = "; ".join(
            f"{html.escape(name)}: {info['unrestricted_remaining']} of 2"
            for name, info in sorted(budget["accounts"].items())
        )
        lead = f"<p>Unrestricted IFTs remaining in {html.escape(month)} by account: {summary}. "
    else:
        lead = (
            f"<p>Unrestricted IFTs remaining in {html.escape(month)}: "
            f"{budget['unrestricted_remaining']} of 2. "
        )
    body = lead + "G-only moves remain allowed after the limit.</p>" + _table(rows)
    return _page(f"TSP IFT Calendar & Cutoff Desk {month}", body, "Federal holidays and noon ET cutoffs.")


def vintage_replay_timemachine(as_of: str, snap=None) -> str:
    from tsppredictor.data.snapshot import load_snapshot

    snap = snap or load_snapshot()
    gated = gate_bls_as_of(snap.bls, as_of)
    visible = gated.dropna(subset=["cpi_u_sa"])
    last = None if visible.empty else visible.iloc[-1]
    body = (
        f"<p>As of {html.escape(as_of)}, only BLS prints released strictly earlier are visible.</p>"
        f"<p>Last visible CPI month: {'' if last is None else html.escape(str(last['month']))} "
        f"value {'' if last is None else last['cpi_u_sa']}.</p>"
        f"<p>Rows still dated on or after the as-of release gate are blank, so a crash replay cannot see later revisions.</p>"
    )
    return _page("Vintage Replay Time-Machine", body, "Uses bls_release_calendar.csv.")


def macro_regime_weather_map(snap=None) -> str:
    from tsppredictor.data.snapshot import load_snapshot

    snap = snap or load_snapshot()
    h15 = snap.h15.dropna(subset=["spread_10y_2y", "spread_10y_3m"]).iloc[-1]
    bls = snap.bls.dropna(subset=["cpi_u_sa", "unemployment_rate_sa"]).iloc[-1]
    gpr = snap.gpr_daily.dropna(subset=["GPRD"]).iloc[-1]
    monthly = snap.monthly.copy()
    monthly["month"] = monthly["month"].astype(str).str.slice(0, 7)
    last_m = monthly.iloc[-1]
    leaders = []
    for fund, col in (("G", "G Fund"), ("F", "F Fund"), ("C", "C Fund"), ("S", "S Fund"), ("I", "I Fund")):
        val = pd.to_numeric(pd.Series([last_m[col]]), errors="coerce").iloc[0]
        if np.isfinite(val):
            leaders.append((fund, float(val)))
    leaders.sort(key=lambda x: -x[1])
    rows = [
        {"gauge": "CPI (level)", "value": bls["cpi_u_sa"], "month": bls["month"]},
        {"gauge": "Unemployment", "value": bls["unemployment_rate_sa"], "month": bls["month"]},
        {"gauge": "10Y-2Y", "value": round(float(h15["spread_10y_2y"]), 3), "month": str(h15["date"])[:10]},
        {"gauge": "10Y-3M", "value": round(float(h15["spread_10y_3m"]), 3), "month": str(h15["date"])[:10]},
        {"gauge": "GPRD", "value": round(float(gpr["GPRD"]), 2), "month": str(gpr["date"])[:10]},
        {"gauge": "Last month leader", "value": leaders[0][0] if leaders else "", "month": last_m["month"]},
    ]
    return _page("Macro Regime Weather Map", _table(rows), "Descriptive gauges, not a forecast.")


def decision_journal_notebook(entries: Iterable[Mapping], prices: pd.DataFrame) -> str:
    scored = journal_bias_cost(entries, prices)
    rows = []
    for e in scored["entries"]:
        rows.append(
            {
                "date": e.get("date"),
                "fund": e.get("fund"),
                "tags": ",".join(e.get("tags") or []),
                "override_minus_baseline": e.get("override_minus_baseline"),
            }
        )
    body = _table(rows) + (
        f"<p>Tagged complete overrides: {scored['n_tagged_complete']}. "
        f"Mean vs baseline: {scored['mean_override_minus_baseline']}.</p>"
        "<p>Log rationale before an IFT; this page grades tagged overrides 21 sessions later.</p>"
    )
    return _page("Decision Journal & Post-Mortem Notebook", body, scored["note"])


def lfund_glidepath_studio(custom_mix: Mapping | None = None) -> str:
    custom = custom_mix or {"G": 20, "F": 10, "C": 40, "S": 15, "I": 15}
    rows = []
    for name, mix in L_FUND_TARGETS_OCT_2026.items():
        stock = mix["C"] + mix["S"] + mix["I"]
        rows.append({"fund": name, **mix, "stock_pct": round(stock, 2)})
    custom_stock = float(custom.get("C", 0) + custom.get("S", 0) + custom.get("I", 0))
    rows.append({"fund": "Custom mix", **{k: custom.get(k, 0) for k in FUNDS}, "stock_pct": round(custom_stock, 2)})
    body = _table(rows) + (
        f"<p>Dated L Funds glide toward G {L_FUND_TERMINAL['G']}% / F {L_FUND_TERMINAL['F']}% / "
        f"C {L_FUND_TERMINAL['C']}% / S {L_FUND_TERMINAL['S']}% / I {L_FUND_TERMINAL['I']}% at the target date, "
        "then roll into L Income. Targets cited from TSP.gov October 2026 pages.</p>"
    )
    return _page("L-Fund vs Custom Mix Glidepath Studio", body, "Allocations are published targets, not a recommendation.")


def lookahead_leak_detector(features_fn, prices: pd.DataFrame, loc: int = 400) -> dict:
    """Mutate future price rows and assert past feature rows do not change."""
    full = features_fn(prices)
    stamp = prices.index[loc]
    left = full.loc[stamp]

    # Keep the uniform probe, and add independent row and fund changes so that
    # leaked future returns and cross-fund ratios cannot cancel the perturbation.
    source = prices
    if any(pd.api.types.is_integer_dtype(dtype) for dtype in prices.dtypes):
        source = prices.astype(float)
    uniform = source.copy()
    uniform.iloc[loc + 1 :] = uniform.iloc[loc + 1 :] * 1.5
    probes = [uniform]
    future_count = max(0, len(prices) - (loc + 1))
    if future_count:
        varied = source.copy()
        rng = np.random.default_rng(20261226)
        factors = rng.uniform(0.65, 1.85, size=(future_count, prices.shape[1]))
        future = prices.iloc[loc + 1 :].to_numpy(dtype=float) * factors
        if any(pd.api.types.is_integer_dtype(dtype) for dtype in varied.dtypes):
            varied = varied.astype(float)
        varied.iloc[loc + 1 :] = future
        probes.append(varied)

    changed = []
    for poisoned in probes:
        after = features_fn(poisoned)
        right = after.loc[stamp]
        for col in left.index.intersection(right.index):
            a, b = left[col], right[col]
            if pd.isna(a) and pd.isna(b):
                continue
            try:
                differs = not np.isclose(float(a), float(b), rtol=1e-8, atol=1e-8, equal_nan=True)
            except (TypeError, ValueError):
                differs = a != b
            if differs and col not in changed:
                changed.append(col)
    return {"ok": not changed, "as_of": str(pd.Timestamp(stamp).date()), "changed": changed, "loc": loc}


def provenance_citation_exporter(snapshot_dir: Path | None = None) -> str:
    root = Path(snapshot_dir) if snapshot_dir is not None else SNAPSHOT
    sources = (root / "SOURCES.md").read_text(encoding="utf-8")
    manifest = pd.read_csv(root / "MANIFEST.csv")
    rows = [
        {"path": r.path, "rows": r.rows, "first": r.first_key, "last": r.last_key, "sha256_16": r.sha256_16}
        for r in manifest.itertuples(index=False)
    ]
    excerpt = html.escape("\n".join(sources.splitlines()[:40]))
    body = f"<pre>{excerpt}</pre>" + _table(rows)
    return _page("Snapshot Provenance & Citation Exporter", body, "From SOURCES.md and MANIFEST.csv.")


def contribution_planner(age: int, year: int = 2026, ytd: float = 0.0, agency_match_pct: float = 5.0, salary: float = 100000.0) -> dict:
    limits = IRS_LIMITS.get(year) or IRS_LIMITS[2026]
    catchup = 0
    if 60 <= age <= 63:
        catchup = limits["catchup_60_63"]
    elif age >= 50:
        catchup = limits["catchup"]
    employee_cap = limits["deferral"] + catchup
    remaining = max(0.0, employee_cap - float(ytd))
    match = salary * (agency_match_pct / 100.0)
    return {
        "year": year,
        "age": age,
        "elective_deferral_limit": limits["deferral"],
        "catchup": catchup,
        "employee_cap": employee_cap,
        "ytd": ytd,
        "remaining_employee": remaining,
        "illustrative_agency_match": round(match, 2),
        "annual_additions_limit": limits["annual_additions"],
        "note": "Educational IRS/TSP limits from tsp.gov bulletin 25-3. Verify before contributing. Not advice.",
    }


def contribution_planner_page(**kwargs) -> str:
    plan = contribution_planner(**kwargs)
    rows = [{"field": k, "value": v} for k, v in plan.items() if k != "note"]
    return _page("Tax-Deferred vs Roth TSP Contribution Planner", _table(rows), plan["note"])


SLEEP_TEST_WINDOWS = {
    "gfc_2007_2009": ("2008", "2007-10-09", "2009-03-09"),
    "covid_2020": ("2020", "2020-02-19", "2020-08-31"),
    "calendar_2022": ("2022", "2021-12-31", "2022-12-30"),
}


def portfolio_window_path(prices: pd.DataFrame, weights: np.ndarray, start: str, end: str) -> pd.Series:
    """Buy-and-hold wealth path (starting at 1.0) of a static mix over a daily window.

    Each fund grows with its own share price from the first session, so the mix drifts
    with performance instead of being rebalanced. Funds with zero weight are ignored.
    """
    index = pd.DatetimeIndex(prices.index)
    mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
    used = [fund for i, fund in enumerate(FUNDS) if weights[i] > 0]
    if not used:
        return pd.Series(dtype=float)
    frame = prices.loc[mask, used].apply(pd.to_numeric, errors="coerce")
    frame = frame.where(frame > 0).dropna()
    if len(frame) < 2:
        return pd.Series(dtype=float)
    relative = frame.to_numpy(dtype=float) / frame.to_numpy(dtype=float)[0]
    path = relative @ np.array([weights[FUNDS.index(fund)] for fund in used], dtype=float)
    return pd.Series(path, index=frame.index)


def drawdown_sleep_test(allocation, balance: float = 100000.0, snap=None) -> str:
    """Worst peak-to-trough loss a static mix endured inside each historical stress window."""
    from tsppredictor.backtest.metrics import max_drawdown
    from tsppredictor.data.snapshot import load_snapshot

    snap = snap or load_snapshot()
    weights = _weights(allocation)
    prices = snap.daily[["G", "F", "C", "S", "I"]]
    rows = []
    for window_id, (label, start, end) in SLEEP_TEST_WINDOWS.items():
        path = portfolio_window_path(prices, weights, start, end)
        if len(path) < 2:
            continue
        values = path.to_numpy(dtype=float)
        dd, peak_i, trough_i = max_drawdown(values)
        peak_balance = balance * float(values[peak_i])
        trough_balance = balance * float(values[trough_i])
        rows.append(
            {
                "episode": label,
                "window": f"{start} to {end}",
                "mix_drawdown": round(float(dd), 4),
                "drawdown_dollars": round(trough_balance - peak_balance, 2),
                "peak_balance": round(peak_balance, 2),
                "trough_balance": round(trough_balance, 2),
                "mix_total_return": round(float(values[-1] - 1.0), 4),
                "ending_balance": round(balance * float(values[-1]), 2),
            }
        )
    return _page(
        "Drawdown Sleep-Test Simulator",
        _table(rows)
        + f"<p>Hypothetical starting balance ${balance:,.0f}. mix_drawdown is the worst peak-to-trough "
        "loss of the mix inside the window; mix_total_return is the change from the first to the last session.</p>",
        "Historical windows applied to a static buy-and-hold mix. Not a forecast.",
    )


def walk_forward_arena(snap=None) -> str:
    from tsppredictor.backtest.compare import drift_vs_constant
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.features.monthly import build_monthly_features, monthly_price_index

    snap = snap or load_snapshot()
    px = monthly_price_index(snap.monthly)
    feats = build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly)
    rows = []
    for strategy in ("sma_10m", "dual_momentum", "curve_trend", "vol_target"):
        result = drift_vs_constant(strategy, feats, px, lag=1, periods=12)
        rows.append(
            {
                "strategy": result["name"],
                "cagr": round(result["price_drift"]["cagr"], 4),
                "max_drawdown": round(result["price_drift"]["max_drawdown"], 4),
                "transfers": result["price_drift"]["transfers"],
            }
        )
    # Buy-and-hold C
    c = px["C"].dropna()
    if len(c) > 12:
        years = (c.index[-1] - c.index[0]).days / 365.25
        cagr = float(c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1 if years > 0 else None
        rows.append({"strategy": "Buy-and-hold C", "cagr": None if cagr is None else round(cagr, 4), "max_drawdown": "", "transfers": 0})
    return _page("Multi-Strategy Walk-Forward Arena", _table(rows), "Net of the two-IFT monthly limit. Historical only.")


def write_addon_pages(out: Path, snap=None) -> list[str]:
    from tsppredictor.data.snapshot import load_snapshot

    snap = snap or load_snapshot()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {
        "ift-calendar.html": ift_calendar_cutoff_desk("2026-12"),
        "vintage-timemachine.html": vintage_replay_timemachine("2020-03-16", snap),
        "macro-weather.html": macro_regime_weather_map(snap),
        "journal-notebook.html": decision_journal_notebook([], snap.daily[["G", "F", "C", "S", "I"]]),
        "glidepath-studio.html": lfund_glidepath_studio(),
        "provenance-appendix.html": provenance_citation_exporter(),
        "contribution-planner.html": contribution_planner_page(age=52, year=2026),
        "sleep-test.html": drawdown_sleep_test({"G": 0.4, "F": 0.0, "C": 0.6, "S": 0.0, "I": 0.0}, snap=snap),
        "walk-forward-arena.html": walk_forward_arena(snap),
    }
    written = []
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
        written.append(name)
    leak = lookahead_leak_detector(
        lambda px: px[["C"]].pct_change(),
        snap.daily[["G", "F", "C", "S", "I"]],
        loc=400,
    )
    (out / "lookahead-leak.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")
    written.append("lookahead-leak.json")
    return written
