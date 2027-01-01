"""Dec 28, 2026 Daily Idea Pack (Section 4 — TSP Predictor).

Implements and wires all 40 ideas:
- 10 Improvement Recommendations (re-exported from core modules + cutoff banner & dry-run diff)
- 10 Functions to Add (exact signatures, validated against the bundled snapshot)
- 10 Add-On Programs (structured results + offline HTML renderer)
- 10 Connectors / Plugins (in tsppredictor/connectors/dec28.py)

Educational decision support only, not financial advice. Offline and deterministic by default.
"""

from __future__ import annotations

import csv
import html
import io
import json
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.backtest.honesty import audit_backtest_t_plus_1_slippage
from tsppredictor.calendar import ET, TSPCalendar, projected_holidays
from tsppredictor.connectors.h15 import check_yield_curve_interpolation
from tsppredictor.connectors.localsend import allowed_host, send_file
from tsppredictor.connectors.validation import check_data_frame_continuity
from tsppredictor.journal_insights import attribute_journal_outcomes
from tsppredictor.models.diagnostics import regime_win_rate_with_sample_warning
from tsppredictor.models.ensemble import ensemble_disagreement_meter
from tsppredictor.models.regimes import apply_regime_persistence_filter
from tsppredictor.paths import snapshot_dir
from tsppredictor.provenance import compute_dataset_sha256, stamp_report_provenance
from tsppredictor.rules.ift import FUNDS, TransferBook
from tsppredictor.vintage_replay import VintageLeakageError, assert_no_vintage_leakage

UNRESTRICTED_PER_MONTH = 2

__all__ = [
    # 10 Improvements
    "VintageLeakageError",
    "assert_no_vintage_leakage",
    "ift_cutoff_countdown_banner",
    "apply_regime_persistence_filter",
    "ensemble_disagreement_meter",
    "attribute_journal_outcomes",
    "check_yield_curve_interpolation",
    "audit_backtest_t_plus_1_slippage",
    "compute_dataset_sha256",
    "stamp_report_provenance",
    "regime_win_rate_with_sample_warning",
    "dry_run_allocation_diff",
    # 10 Functions to Add
    "remaining_ifts_this_month",
    "audit_alfred_revision_drift",
    "compute_fund_correlation_shift",
    "grade_reflection_bias",
    "simulate_g_fund_safe_harbor",
    "verify_calendar_tsp_holidays",
    "rank_feature_stability_by_decade",
    "export_monthly_scorecard_csv",
    "check_data_frame_continuity",
    "summarize_ensemble_drivers",
    # 10 Add-On Programs
    "addon_ift_preflight_checklist",
    "addon_lifecycle_fund_comparator",
    "addon_macro_release_calendar_board",
    "addon_drawdown_stress_test_lab",
    "addon_tax_bracket_contribution_pacer",
    "addon_monthly_allocation_journal_reader",
    "addon_bond_vs_equity_regime_atlas",
    "addon_localsend_morning_brief_pusher",
    "addon_model_drift_watchtower",
    "addon_withdrawal_sequence_simulator",
    "render_dec28_addons",
]


def _default_calendar() -> TSPCalendar:
    from tsppredictor.data.snapshot import load_snapshot
    return TSPCalendar(load_snapshot().daily.index, project_years=5)

def _load_daily_prices(prices: pd.DataFrame | None = None) -> pd.DataFrame:
    if prices is not None:
        df = prices.copy()
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()
    from tsppredictor.data.snapshot import load_snapshot

    return load_snapshot().daily.copy()


def _load_raw_daily_csv() -> pd.DataFrame:
    path = snapshot_dir() / "tsp_daily_share_prices.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _load_monthly_returns(monthly_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if monthly_df is not None:
        return monthly_df.copy()
    path = snapshot_dir() / "tsp_monthly_returns_pct.csv"
    return pd.read_csv(path)


def _load_h15_daily() -> pd.DataFrame:
    path = snapshot_dir() / "macro" / "primary" / "fed_h15_treasury_cmt_and_effr_daily.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ===========================================================================
# IMPROVEMENT 2: IFT Cutoff Countdown Banner
# ===========================================================================


def ift_cutoff_countdown_banner(
    now: datetime | None = None,
    calendar: TSPCalendar | None = None,
) -> dict:
    """Exact ET business-hour countdown to the noon TSP Interfund Transfer cutoff."""
    cal = calendar or _default_calendar()
    current = now.astimezone(ET) if (now and now.tzinfo) else (
        now.replace(tzinfo=ET) if now else datetime.now(ET)
    )
    today = current.date()
    is_bday = cal.is_business_day(today)
    today_cutoff = datetime(today.year, today.month, today.day, 12, 0, tzinfo=ET)

    if is_bday and current < today_cutoff:
        target_cutoff = today_cutoff
        posts_today = True
        status = "open_same_day"
    else:
        nxt = cal.next_business_day(today)
        target_cutoff = datetime(nxt.year, nxt.month, nxt.day, 12, 0, tzinfo=ET)
        posts_today = False
        status = "after_cutoff_next_day" if is_bday else "market_closed_next_day"

    delta = target_cutoff - current
    total_seconds = max(0, int(delta.total_seconds()))
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)

    if posts_today:
        banner = (
            f"TSP IFT Same-Day Cutoff in {hours}h {minutes:02d}m "
            f"(12:00 PM ET today, {target_cutoff.date().isoformat()})"
        )
    else:
        banner = (
            f"Next TSP IFT Cutoff in {hours}h {minutes:02d}m "
            f"(12:00 PM ET on {target_cutoff.date().isoformat()}; posts T+1)"
        )

    return {
        "as_of_et": current.isoformat(),
        "is_tsp_business_day": is_bday,
        "posts_same_day": posts_today,
        "status": status,
        "next_cutoff_et": target_cutoff.isoformat(),
        "next_posting_date": target_cutoff.date().isoformat(),
        "countdown_hours": hours,
        "countdown_minutes": minutes,
        "countdown_seconds": seconds,
        "total_seconds": total_seconds,
        "banner": banner,
        "not_advice": NOT_ADVICE,
    }


# ===========================================================================
# IMPROVEMENT 10: CLI Dry-Run Diff Preview
# ===========================================================================


def dry_run_allocation_diff(
    proposed: Mapping,
    previous: Mapping | None = None,
) -> dict:
    """Compare today's proposed allocation against yesterday's saved report before exporting."""
    prev = previous or {}
    prop_fund = str(proposed.get("fund", "G")).upper()
    prev_fund = str(prev.get("fund")).upper() if prev.get("fund") else None
    prop_stance = str(proposed.get("stance", ""))
    prev_stance = str(prev.get("stance", "")) if prev else None

    prop_w = {f: float((proposed.get("weights") or {}).get(f, 1.0 if f == prop_fund else 0.0)) for f in FUNDS}
    prev_w = {
        f: float((prev.get("weights") or {}).get(f, 1.0 if f == prev_fund else 0.0)) if prev else 0.0
        for f in FUNDS
    }
    deltas = {f: round(prop_w[f] - prev_w[f], 6) for f in FUNDS}
    changed = (prev_fund != prop_fund) or any(abs(v) > 1e-6 for v in deltas.values())
    lines = [
        f"Proposed allocation: {prop_fund} ({prop_stance or 'n/a'})",
        f"Previous allocation: {prev_fund or 'none'} ({prev_stance or 'n/a'})",
        f"Changed: {'YES' if changed else 'NO'}",
    ]
    for f in FUNDS:
        if abs(deltas[f]) > 1e-6 or prop_w[f] > 0 or prev_w[f] > 0:
            lines.append(f"  {f}: {prev_w[f]:.1%} -> {prop_w[f]:.1%} ({deltas[f]:+.1%})")
    return {
        "changed": changed,
        "proposed_fund": prop_fund,
        "previous_fund": prev_fund,
        "proposed_stance": prop_stance,
        "previous_stance": prev_stance,
        "weight_deltas": deltas,
        "preview_text": "\n".join(lines),
        "dry_run": True,
        "not_advice": NOT_ADVICE,
    }


# ===========================================================================
# 10 FUNCTIONS TO ADD
# ===========================================================================


# 1. remaining_ifts_this_month(as_of)
def remaining_ifts_this_month(
    as_of: str | date | datetime,
    entries: Iterable[Mapping] | None = None,
    calendar: TSPCalendar | None = None,
    account: str = "civilian",
) -> dict:
    """Query rules/ift.py and journal entries for remaining unrestricted IFTs + G-fund safety moves."""
    if isinstance(as_of, datetime):
        ref_date = as_of.astimezone(ET).date() if as_of.tzinfo else as_of.date()
    elif isinstance(as_of, date):
        ref_date = as_of
    else:
        ref_date = date.fromisoformat(str(as_of)[:10])

    cal = calendar or _default_calendar()
    ym = (ref_date.year, ref_date.month)
    used_unrestricted = 0
    g_only_moves = 0
    monthly_events = []

    if entries is None:
        from tsppredictor.journal_insights import read_ift_diary
        from tsppredictor.paths import user_dir

        ym_str = f"{ref_date.year:04d}-{ref_date.month:02d}"
        ref_iso = ref_date.isoformat()
        rows = [
            row for row in read_ift_diary(user_dir())
            if row.get("month") == ym_str and str(row.get("date", ""))[:10] <= ref_iso
        ]
        used_unrestricted = min(UNRESTRICTED_PER_MONTH, len(rows))
        g_only_moves = max(0, len(rows) - UNRESTRICTED_PER_MONTH)
        monthly_events = rows
    else:
        acct = TransferBook(calendar=cal)
        sorted_entries = sorted(entries, key=lambda r: str(r.get("date", "")))
        for idx, row in enumerate(sorted_entries):
            raw_d = str(row.get("date", ""))[:10]
            if not raw_d:
                continue
            d = date.fromisoformat(raw_d)
            if d > ref_date:
                continue
            fund = str(row.get("fund", "G")).upper()
            if fund not in FUNDS:
                continue
            target = {f: (1.0 if f == fund else 0.0) for f in FUNDS}
            if idx == 0 and row.get("initial"):
                acct.set_initial(account, target)
                continue
            req_dt = datetime(d.year, d.month, d.day, 10, 0, tzinfo=ET)
            res = acct.request(account, req_dt, target)
            if res.accepted and res.posting_date and (res.posting_date.year, res.posting_date.month) == ym:
                if res.counted_as_unrestricted:
                    used_unrestricted += 1
                elif res.g_only_after_limit:
                    g_only_moves += 1
                monthly_events.append({
                    "posting_date": res.posting_date.isoformat(),
                    "fund": fund,
                    "unrestricted": res.counted_as_unrestricted,
                    "g_only": res.g_only_after_limit,
                })

    remaining = max(0, UNRESTRICTED_PER_MONTH - used_unrestricted)
    return {
        "as_of": ref_date.isoformat(),
        "month": f"{ref_date.year:04d}-{ref_date.month:02d}",
        "account": account,
        "unrestricted_limit": UNRESTRICTED_PER_MONTH,
        "unrestricted_used": used_unrestricted,
        "unrestricted_remaining": remaining,
        "g_fund_safety_moves_used": g_only_moves,
        "g_fund_safety_moves_remaining": "unlimited",
        "can_move_to_equities": remaining > 0,
        "events_this_month": monthly_events,
        "not_advice": NOT_ADVICE,
    }


# 2. audit_alfred_revision_drift(series_id)
def audit_alfred_revision_drift(
    series_id: str,
    initial_df: pd.DataFrame | None = None,
    revised_df: pd.DataFrame | None = None,
) -> dict:
    """Compare initial ALFRED vintage values against final revised prints to quantify revision noise."""
    from tsppredictor.connectors.alfred import SERIES, load_cached_first_print

    sid = str(series_id).upper()
    if initial_df is None:
        cached = load_cached_first_print()
        initial_df = cached.get(sid)
    if revised_df is None:
        from tsppredictor.data.snapshot import load_snapshot

        bls = load_snapshot().bls
        col = SERIES.get(sid)
        if col and col in bls.columns:
            months = bls["month"].astype(str) if "month" in bls.columns else bls.index.astype(str)
            revised_df = pd.DataFrame({"month": months, "value": bls[col].to_numpy(dtype=float)})

    if initial_df is None or len(initial_df) == 0 or revised_df is None or len(revised_df) == 0:
        return {
            "series_id": sid,
            "available": False,
            "overlap_count": 0,
            "mean_revision": None,
            "mae": None,
            "rmse": None,
            "max_abs_revision": None,
            "pct_revised": None,
            "message": f"No overlapping initial/revised vintage rows available for {sid}.",
            "not_advice": NOT_ADVICE,
        }

    def _norm_series(df: pd.DataFrame, val_name: str) -> pd.DataFrame:
        f = df.copy()
        dcol = "month" if "month" in f.columns else ("date" if "date" in f.columns else f.columns[0])
        vcol = "value" if "value" in f.columns else [c for c in f.columns if c != dcol][0]
        out = pd.DataFrame({
            "period": pd.to_datetime(f[dcol], errors="coerce").dt.strftime("%Y-%m"),
            val_name: pd.to_numeric(f[vcol], errors="coerce"),
        }).dropna()
        return out.drop_duplicates(subset=["period"], keep="last")

    a = _norm_series(initial_df, "initial")
    b = _norm_series(revised_df, "revised")
    merged = pd.merge(a, b, on="period", how="inner").sort_values("period")
    if merged.empty:
        return {
            "series_id": sid,
            "available": False,
            "overlap_count": 0,
            "mean_revision": None,
            "mae": None,
            "rmse": None,
            "max_abs_revision": None,
            "pct_revised": None,
            "not_advice": NOT_ADVICE,
        }
    diff = merged["revised"] - merged["initial"]
    abs_diff = diff.abs()
    return {
        "series_id": sid,
        "available": True,
        "overlap_count": int(len(merged)),
        "mean_revision": round(float(diff.mean()), 6),
        "mae": round(float(abs_diff.mean()), 6),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 6),
        "max_abs_revision": round(float(abs_diff.max()), 6),
        "pct_revised": round(float((abs_diff > 1e-9).mean()), 6),
        "largest_revisions": merged.assign(revision=diff, abs_rev=abs_diff)
        .nlargest(5, "abs_rev")[["period", "initial", "revised", "revision"]]
        .to_dict(orient="records"),
        "not_advice": NOT_ADVICE,
    }


# 3. compute_fund_correlation_shift(window)
def compute_fund_correlation_shift(
    window: int = 60,
    long_window: int = 252,
    prices: pd.DataFrame | None = None,
    regime_break_threshold: float = 0.25,
) -> dict:
    """Measure rolling short-window (60d) vs long-window (252d) C/S/I/F/G correlations to spot regime breaks."""
    df = _load_daily_prices(prices)
    cols = [f for f in ("C", "S", "I", "F", "G") if f in df.columns]
    rets = df[cols].pct_change().dropna(how="all")
    if len(rets) < max(window, long_window):
        raise ValueError(f"Need at least {max(window, long_window)} return rows; got {len(rets)}")

    short_corr = rets.iloc[-window:].corr()
    long_corr = rets.iloc[-long_window:].corr()
    shift = short_corr - long_corr

    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            s_val = float(short_corr.loc[a, b])
            l_val = float(long_corr.loc[a, b])
            delta = float(shift.loc[a, b])
            if not (np.isfinite(s_val) and np.isfinite(l_val)):
                continue
            pairs.append({
                "pair": f"{a}-{b}",
                "short_corr": round(s_val, 4),
                "long_corr": round(l_val, 4),
                "shift": round(delta, 4),
                "regime_break": abs(delta) >= regime_break_threshold,
            })

    cf_pair = next((p for p in pairs if p["pair"] in ("C-F", "F-C")), None)
    return {
        "as_of": pd.Timestamp(rets.index[-1]).date().isoformat(),
        "short_window": int(window),
        "long_window": int(long_window),
        "bond_equity_cf": cf_pair,
        "bond_equity_regime_break": bool(cf_pair and cf_pair["regime_break"]),
        "pairs": pairs,
        "not_advice": NOT_ADVICE,
    }


# 4. grade_reflection_bias(entries)
def grade_reflection_bias(entries: Iterable[Mapping]) -> dict:
    """Analyze reflection/journal notes to detect recurring behavioral patterns like overriding during drawdowns."""
    rows = list(entries)
    override_keywords = ("override", "overrode", "ignored model", "gut", "panic", "scared", "nervous", "fear", "went against")
    drawdown_keywords = ("drawdown", "crash", "drop", "selloff", "sell-off", "red", "down", "plunge", "correction")
    fomo_keywords = ("fomo", "chasing", "missed", "rally", "all-time high", "too late", "greedy")

    override_count = 0
    drawdown_override_count = 0
    fomo_count = 0
    flagged = []

    for row in rows:
        text = " ".join(
            str(row.get(k, "") or "")
            for k in ("reason", "note", "reflection", "outcome_note", "lesson")
        ).lower()
        tags = [str(t).lower() for t in (row.get("tags") or [])]
        is_override = any(k in text for k in override_keywords) or "override" in tags or bool(row.get("overrode_model"))
        is_drawdown = any(k in text for k in drawdown_keywords) or "drawdown" in tags or bool(row.get("during_drawdown"))
        is_fomo = any(k in text for k in fomo_keywords) or "fomo" in tags

        if is_override:
            override_count += 1
        if is_override and is_drawdown:
            drawdown_override_count += 1
        if is_fomo:
            fomo_count += 1
        if is_override or is_fomo:
            flagged.append({
                "date": row.get("date"),
                "fund": row.get("fund"),
                "override": is_override,
                "during_drawdown": is_drawdown,
                "fomo": is_fomo,
                "excerpt": text[:140],
            })

    total = len(rows)
    bias_score = min(100, int(round(((override_count * 1.5 + drawdown_override_count * 2.0 + fomo_count) / max(1, total)) * 35)))
    grade = "A" if bias_score <= 15 else ("B" if bias_score <= 35 else ("C" if bias_score <= 60 else "D"))
    patterns = []
    if drawdown_override_count > 0:
        patterns.append(f"Overrode model during drawdowns {drawdown_override_count} time(s).")
    if fomo_count > 0:
        patterns.append(f"Chasing / FOMO language detected in {fomo_count} note(s).")
    if not patterns:
        patterns.append("No recurring override or FOMO behavioral bias detected.")

    return {
        "entry_count": total,
        "override_count": override_count,
        "drawdown_override_count": drawdown_override_count,
        "fomo_count": fomo_count,
        "bias_score": bias_score,
        "grade": grade,
        "patterns": patterns,
        "flagged_entries": flagged,
        "not_advice": NOT_ADVICE,
    }


# 5. simulate_g_fund_safe_harbor(drawdown)
def simulate_g_fund_safe_harbor(
    drawdown: float = 0.10,
    prices: pd.DataFrame | None = None,
    reentry_sma_days: int = 50,
) -> dict:
    """Backtest using the unlimited G-fund third move during 10%+ C-fund corrections."""
    if not (0.01 <= drawdown < 0.90):
        raise ValueError("drawdown must be between 0.01 and 0.90")
    df = _load_daily_prices(prices)
    sub = df[["C", "G"]].dropna()
    c = sub["C"].to_numpy(dtype=float)
    g = sub["G"].to_numpy(dtype=float)
    dates = sub.index

    c_ret = np.zeros_like(c)
    g_ret = np.zeros_like(g)
    c_ret[1:] = c[1:] / c[:-1] - 1.0
    g_ret[1:] = g[1:] / g[:-1] - 1.0

    rolling_peak = np.maximum.accumulate(c)
    dd = 1.0 - (c / rolling_peak)
    sma = pd.Series(c).rolling(reentry_sma_days, min_periods=reentry_sma_days).mean().to_numpy()

    cal = TSPCalendar(dates, project_years=1)
    book = TransferBook(calendar=cal)
    book.set_initial("civilian", "C")
    in_g = False
    pending_in_g: bool | None = None
    pending_post_date: date | None = None
    strat_eq = np.ones_like(c)
    bh_eq = np.ones_like(c)
    triggers = []
    rejected_reentries = 0

    for i in range(1, len(c)):
        bh_eq[i] = bh_eq[i - 1] * (1.0 + c_ret[i])
        # Earn return from close i-1 to close i under allocation active BEFORE close i
        strat_eq[i] = strat_eq[i - 1] * (1.0 + (g_ret[i] if in_g else c_ret[i]))
        today_d = dates[i].date()
        # Apply any transfer that posts at close of day i (first earns return on i+1)
        if pending_in_g is not None and pending_post_date is not None and today_d >= pending_post_date:
            in_g = pending_in_g
            pending_in_g = None
            pending_post_date = None
        # Signal evaluated after close of day i (16:00 ET) -> posts at next TSP business day close (i+1)
        if pending_in_g is None:
            if not in_g and dd[i] >= drawdown:
                req_dt = datetime(today_d.year, today_d.month, today_d.day, 16, 0, tzinfo=ET)
                res = book.request("civilian", req_dt, "G")
                if res.accepted:
                    pending_in_g = True
                    pending_post_date = res.posting_date
                    triggers.append({"date": today_d.isoformat(), "posting_date": res.posting_date.isoformat(), "action": "move_to_G_safe_harbor", "c_drawdown": round(float(dd[i]), 4)})
            elif in_g and np.isfinite(sma[i]) and c[i] > sma[i]:
                req_dt = datetime(today_d.year, today_d.month, today_d.day, 16, 0, tzinfo=ET)
                res = book.request("civilian", req_dt, "C")
                if res.accepted:
                    pending_in_g = False
                    pending_post_date = res.posting_date
                    triggers.append({"date": today_d.isoformat(), "posting_date": res.posting_date.isoformat(), "action": "reenter_C", "c_drawdown": round(float(dd[i]), 4)})
                else:
                    rejected_reentries += 1

    def _max_dd(eq: np.ndarray) -> float:
        pk = np.maximum.accumulate(eq)
        return float(np.max(1.0 - eq / pk))

    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    bh_cagr = float(bh_eq[-1] ** (1.0 / years) - 1.0)
    st_cagr = float(strat_eq[-1] ** (1.0 / years) - 1.0)
    bh_mdd = _max_dd(bh_eq)
    st_mdd = _max_dd(strat_eq)

    return {
        "drawdown_trigger": float(drawdown),
        "reentry_sma_days": int(reentry_sma_days),
        "start_date": dates[0].date().isoformat(),
        "end_date": dates[-1].date().isoformat(),
        "safe_harbor_moves": sum(1 for t in triggers if t["action"] == "move_to_G_safe_harbor"),
        "rejected_reentries_ift_limit": rejected_reentries,
        "buy_and_hold_c": {"final_multiple": round(float(bh_eq[-1]), 4), "cagr": round(bh_cagr, 6), "max_drawdown": round(bh_mdd, 6)},
        "safe_harbor_strategy": {"final_multiple": round(float(strat_eq[-1]), 4), "cagr": round(st_cagr, 6), "max_drawdown": round(st_mdd, 6)},
        "drawdown_reduction": round(bh_mdd - st_mdd, 6),
        "cagr_delta": round(st_cagr - bh_cagr, 6),
        "triggers_sample": triggers[:20],
        "not_advice": NOT_ADVICE,
    }


# 6. verify_calendar_tsp_holidays(year)
def verify_calendar_tsp_holidays(
    year: int,
    calendar: TSPCalendar | None = None,
) -> dict:
    """Cross-check calendar.py against federal market holidays so cutoff reminders never fire on closed days."""
    cal = calendar or _default_calendar()
    holidays = sorted(projected_holidays(year))
    mismatches = []
    verified = []
    for h in holidays:
        is_open = cal.is_business_day(h)
        row = {"date": h.isoformat(), "weekday": h.strftime("%A"), "marked_closed": not is_open}
        verified.append(row)
        if is_open:
            mismatches.append(row)
    return {
        "year": int(year),
        "passed": len(mismatches) == 0,
        "holiday_count": len(holidays),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "holidays": verified,
        "not_advice": NOT_ADVICE,
    }


# 7. rank_feature_stability_by_decade()
def rank_feature_stability_by_decade(
    features: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
) -> dict:
    """Evaluate which indicators stayed predictive across 2000s, 2010s, and 2020s."""
    px = _load_daily_prices(prices)
    if features is None:
        from tsppredictor.data.snapshot import load_snapshot
        from tsppredictor.features.pipeline import build_features

        snap = load_snapshot()
        features = build_features(snap.daily, snap.h15, snap.bls, snap.gpr_daily, snap.events)

    fwd_c_minus_g = (px["C"].shift(-21) / px["C"] - 1.0) - (px["G"].shift(-21) / px["G"] - 1.0)
    aligned = features.join(fwd_c_minus_g.rename("target_21d_excess"), how="inner")
    numeric_cols = [
        c for c in features.columns
        if pd.api.types.is_numeric_dtype(aligned[c]) and c != "target_21d_excess"
    ]
    decades = {
        "2000s": (2000, 2009),
        "2010s": (2010, 2019),
        "2020s": (2020, 2029),
    }
    rankings = []
    for col in numeric_cols:
        dec_ic: dict[str, float | None] = {}
        signs = []
        abs_ics = []
        for label, (y0, y1) in decades.items():
            sub = aligned[(aligned.index.year >= y0) & (aligned.index.year <= y1)][[col, "target_21d_excess"]].dropna()
            if len(sub) < 60 or sub[col].nunique() < 2:
                dec_ic[label] = None
                continue
            ic = float(sub[col].corr(sub["target_21d_excess"], method="spearman"))
            if np.isfinite(ic):
                dec_ic[label] = round(ic, 4)
                signs.append(1 if ic >= 0 else -1)
                abs_ics.append(abs(ic))
            else:
                dec_ic[label] = None
        if not abs_ics:
            continue
        sign_consistent = len(signs) >= 2 and len(set(signs)) == 1
        stability_score = float(np.mean(abs_ics)) * (1.25 if sign_consistent else 0.75)
        rankings.append({
            "feature": col,
            "decade_ic": dec_ic,
            "decades_covered": len(abs_ics),
            "sign_consistent": sign_consistent,
            "mean_abs_ic": round(float(np.mean(abs_ics)), 4),
            "stability_score": round(stability_score, 4),
        })

    rankings.sort(key=lambda r: r["stability_score"], reverse=True)
    return {
        "decades": list(decades.keys()),
        "feature_count": len(rankings),
        "top_features": rankings[:15],
        "rankings": rankings,
        "not_advice": NOT_ADVICE,
    }


# 8. export_monthly_scorecard_csv(ym)
def export_monthly_scorecard_csv(
    ym: str,
    out_path: Path | None = None,
    monthly_df: pd.DataFrame | None = None,
    actual_weights: Mapping[str, float] | None = None,
) -> dict:
    """Write monthly actual vs benchmark (60/40, 100% C, L-2040) return, drawdown, and turnover."""
    df = _load_monthly_returns(monthly_df)
    df["month"] = df["month"].astype(str).str.slice(0, 7)
    row_df = df[df["month"] == str(ym)[:7]]
    if row_df.empty:
        raise ValueError(f"Month {ym!r} not found in monthly returns dataset.")
    r = row_df.iloc[0]

    def _pct(col: str) -> float | None:
        # Missing fund history stays missing: never report an unavailable fund as a 0% return.
        if col not in r.index:
            return None
        val = pd.to_numeric(r.get(col), errors="coerce")
        return float(val) / 100.0 if pd.notna(val) else None

    def _blend(parts: list[tuple[float, float | None]]) -> float | None:
        total = 0.0
        for weight, ret in parts:
            if weight == 0.0:
                continue
            if ret is None:
                return None
            total += weight * ret
        return total

    def _round_pct(val: float | None) -> float | None:
        return None if val is None else round(val * 100, 4)

    c_ret = _pct("C Fund")
    f_ret = _pct("F Fund")
    g_ret = _pct("G Fund")
    s_ret = _pct("S Fund")
    i_ret = _pct("I Fund")
    l2040_ret = _pct("L 2040")

    weights = dict(actual_weights or {"C": 0.5, "S": 0.2, "I": 0.1, "F": 0.1, "G": 0.1})
    fund_rets = {"C": c_ret, "S": s_ret, "I": i_ret, "F": f_ret, "G": g_ret}
    actual_ret = _blend([(float(weights.get(k, 0.0)), fund_rets[k]) for k in fund_rets])
    bench_60_40 = _blend([(0.60, c_ret), (0.40, f_ret)])

    # Compute trailing 12-month drawdown for context up to ym
    hist = df[df["month"] <= str(ym)[:7]].tail(12)

    def _hist_col(col: str) -> pd.Series | None:
        if col not in hist.columns:
            return None
        return pd.to_numeric(hist[col], errors="coerce")

    def _trail_dd(series_vals: pd.Series | None) -> float | None:
        # Any missing month in the window makes the drawdown unavailable rather than flat.
        if series_vals is None or len(series_vals) == 0 or bool(series_vals.isna().any()):
            return None
        vals = series_vals.to_numpy(dtype=float) / 100.0
        eq = np.concatenate(([1.0], np.cumprod(1.0 + vals)))
        pk = np.maximum.accumulate(eq)
        return float(np.max(1.0 - eq / pk)) if len(eq) else 0.0

    col_map = {"C": "C Fund", "S": "S Fund", "I": "I Fund", "F": "F Fund", "G": "G Fund"}
    actual_parts: list[tuple[float, pd.Series | None]] = []
    for k, col in col_map.items():
        wk = float(weights.get(k, 0.0))
        if wk != 0.0:
            actual_parts.append((wk, _hist_col(col)))
    if any(series is None or bool(series.isna().any()) for _, series in actual_parts):
        actual_hist = None
    else:
        actual_hist = sum((wk * series for wk, series in actual_parts), pd.Series(0.0, index=hist.index))

    c_hist = _hist_col("C Fund")
    f_hist = _hist_col("F Fund")
    hist_60_40 = None if c_hist is None or f_hist is None else 0.6 * c_hist + 0.4 * f_hist

    if c_ret is None or bench_60_40 is None:
        turnover_60_40 = None
    else:
        turnover_60_40 = round(abs((0.60 * (1.0 + c_ret)) / max(1e-9, 1.0 + bench_60_40) - 0.60) * 100, 4)

    rows = [
        {"month": str(ym)[:7], "portfolio": "Actual Mix", "return_pct": _round_pct(actual_ret), "trailing_12m_dd_pct": _round_pct(_trail_dd(actual_hist)), "turnover_pct": None},
        {"month": str(ym)[:7], "portfolio": "60/40 C-F", "return_pct": _round_pct(bench_60_40), "trailing_12m_dd_pct": _round_pct(_trail_dd(hist_60_40)), "turnover_pct": turnover_60_40},
        {"month": str(ym)[:7], "portfolio": "100% C Fund", "return_pct": _round_pct(c_ret), "trailing_12m_dd_pct": _round_pct(_trail_dd(c_hist)), "turnover_pct": 0.0 if c_ret is not None else None},
        {"month": str(ym)[:7], "portfolio": "L-2040", "return_pct": _round_pct(l2040_ret), "trailing_12m_dd_pct": _round_pct(_trail_dd(_hist_col("L 2040"))), "turnover_pct": None},
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["month", "portfolio", "return_pct", "trailing_12m_dd_pct", "turnover_pct"])
    writer.writeheader()
    writer.writerows(rows)
    csv_text = buf.getvalue()

    written = None
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(csv_text, encoding="utf-8")
        written = str(target)

    return {
        "month": str(ym)[:7],
        "rows": rows,
        "csv_text": csv_text,
        "path": written,
        "not_advice": NOT_ADVICE,
    }


# 10. summarize_ensemble_drivers(as_of_date)
def summarize_ensemble_drivers(
    as_of_date: str | date,
    features: pd.DataFrame | None = None,
    top_k: int = 3,
) -> dict:
    """Return the top 3 macro and momentum features driving today's ensemble score in plain English."""
    if features is None:
        from tsppredictor.data.snapshot import load_snapshot
        from tsppredictor.features.pipeline import build_features

        snap = load_snapshot()
        features = build_features(snap.daily, snap.h15, snap.bls, snap.gpr_daily, snap.events)

    target = pd.Timestamp(str(as_of_date)[:10])
    idx = pd.DatetimeIndex(features.index)
    pos = int(idx.searchsorted(target, side="right")) - 1
    if pos < 0:
        raise ValueError(f"No feature rows on or before {target.date().isoformat()}")
    used_date = idx[pos]
    hist = features.iloc[: pos + 1]
    row = features.iloc[pos]

    descriptions = {
        "c_above_sma200": "C-Fund trend vs 200-day moving average",
        "c_vol_pct": "C-Fund realized volatility percentile",
        "spread_10y_3m": "10Y-3M Treasury yield-curve spread",
        "spread_10y_2y": "10Y-2Y Treasury yield-curve spread",
        "curve_inverted": "Treasury yield-curve inversion indicator",
        "c_mom_21": "C-Fund 1-month momentum",
        "c_mom_63": "C-Fund 3-month momentum",
        "c_mom_126": "C-Fund 6-month momentum",
        "c_mom_252": "C-Fund 12-month momentum",
        "cpi_yoy": "CPI-U year-over-year inflation",
        "unemployment_rate_sa": "U.S. unemployment rate",
    }

    scored = []
    for col in features.columns:
        val = row[col]
        if not pd.api.types.is_numeric_dtype(features[col]) or pd.isna(val):
            continue
        series = pd.to_numeric(hist[col], errors="coerce").dropna()
        if len(series) < 20:
            continue
        std = float(series.std())
        if std <= 1e-12:
            continue
        z = (float(val) - float(series.mean())) / std
        label = descriptions.get(col, col.replace("_", " "))
        direction = "above" if z >= 0 else "below"
        scored.append({
            "feature": col,
            "value": round(float(val), 6),
            "z_score": round(float(z), 4),
            "abs_z": abs(float(z)),
            "plain_english": f"{label} is {abs(z):.2f} std {direction} its historical norm (value={float(val):.3f}).",
        })

    scored.sort(key=lambda r: r["abs_z"], reverse=True)
    top = scored[:top_k]
    summary = " ".join(d["plain_english"] for d in top) if top else "Insufficient numeric features for driver summary."
    return {
        "requested_date": target.date().isoformat(),
        "effective_date": used_date.date().isoformat(),
        "top_drivers": top,
        "summary": summary,
        "not_advice": NOT_ADVICE,
    }


# ===========================================================================
# 10 ADD-ON PROGRAMS
# ===========================================================================


# 1. IFT Decision Pre-Flight Checklist
def addon_ift_preflight_checklist(
    as_of: datetime | str,
    proposed_fund: str,
    votes: Mapping[str, str | dict[str, float]],
    journal_note: str = "",
    entries: Iterable[Mapping] | None = None,
    calendar: TSPCalendar | None = None,
) -> dict:
    """Interactive 5-step local checklist verifying IFTs, cutoff, regime consensus, and journal note."""
    dt = datetime.fromisoformat(as_of) if isinstance(as_of, str) else as_of
    # TSP counts transfers against the month they post in, not the month they are
    # requested (rules/ift.py::TransferBook.request). An after-noon request on the
    # last business day of a month posts in the next month's fresh budget.
    cal = calendar or _default_calendar()
    posting = cal.posting_date(dt)
    rem = remaining_ifts_this_month(posting, entries=entries, calendar=cal)
    cutoff = ift_cutoff_countdown_banner(dt, calendar=calendar)
    meter = ensemble_disagreement_meter(dict(votes))
    fund = proposed_fund.strip().upper()
    ift_ok = rem["can_move_to_equities"] or fund == "G"
    note_ok = len(journal_note.strip()) >= 12
    consensus_ok = not meter["defaulted_to_hold"]

    steps = [
        {"step": 1, "name": "Remaining Monthly IFTs", "passed": ift_ok, "detail": f"{rem['unrestricted_remaining']} unrestricted left; G-only unlimited."},
        {"step": 2, "name": "Noon ET Cutoff Window", "passed": cutoff["is_tsp_business_day"], "detail": cutoff["banner"]},
        {"step": 3, "name": "Ensemble Regime Consensus", "passed": consensus_ok, "detail": f"Disagreement={meter['disagreement']:.2f} (threshold {meter['hold_threshold']:.2f}) -> {meter['action']}."},
        {"step": 4, "name": "Written Journal Rationale", "passed": note_ok, "detail": "Rationale recorded." if note_ok else "Add at least 12 characters of decision rationale."},
        {"step": 5, "name": "Educational Self-Review Confirmation", "passed": ift_ok and note_ok, "detail": "TSP Predictor never submits transfers; manual entry on tsp.gov required."},
    ]
    return {
        "addon": "ift_preflight_checklist",
        "proposed_fund": fund,
        "posting_date": posting.isoformat(),
        "budget_month": rem["month"],
        "ready": all(s["passed"] for s in steps),
        "steps": steps,
        "not_advice": NOT_ADVICE,
    }


# 2. TSP Lifecycle Fund Comparator
def addon_lifecycle_fund_comparator(
    custom_weights: Mapping[str, float] | None = None,
    raw_daily: pd.DataFrame | None = None,
    windows_years: tuple[int, ...] = (1, 3, 5),
) -> dict:
    """Benchmark custom C/S/I/F/G mix against L-2035, L-2040, and L-2045 on rolling 1-, 3-, 5-yr windows."""
    df = raw_daily.copy() if raw_daily is not None else _load_raw_daily_csv()
    weights = dict(custom_weights or {"C Fund": 0.50, "S Fund": 0.25, "I Fund": 0.15, "F Fund": 0.05, "G Fund": 0.05})
    # Normalize short keys ("C" -> "C Fund")
    norm_w: dict[str, float] = {}
    for k, v in weights.items():
        col = k if k in df.columns else f"{k} Fund"
        if col in df.columns:
            norm_w[col] = float(v)
    total_w = sum(norm_w.values()) or 1.0
    norm_w = {k: v / total_w for k, v in norm_w.items()}

    rets = df[list(norm_w.keys())].pct_change().fillna(0.0)
    custom_ret = sum(rets[col] * w for col, w in norm_w.items())
    custom_idx = (1.0 + custom_ret).cumprod()

    benchmarks = [c for c in ("L 2035", "L 2040", "L 2045") if c in df.columns]
    results = []
    for yrs in windows_years:
        days = yrs * 252
        row: dict = {"window_years": yrs, "trading_days": days}
        held = [col for col, weight in norm_w.items() if weight != 0.0]
        window_prices = df[held].iloc[-1 - days:] if len(df) > days else None
        custom_available = len(custom_idx) > days and bool(held) and bool(
            np.isfinite(window_prices.to_numpy(dtype=float)).all()
            and (window_prices.to_numpy(dtype=float) > 0).all()
        )
        if custom_available:
            c_tot = float(custom_idx.iloc[-1] / custom_idx.iloc[-1 - days] - 1.0)
            row["custom_cagr"] = round((1.0 + c_tot) ** (1.0 / yrs) - 1.0, 6)
        else:
            row["custom_cagr"] = None
        if len(df) > days:
            start_at, end_at = df.index[-1 - days], df.index[-1]
            row["window_start"] = pd.Timestamp(start_at).date().isoformat()
            row["window_end"] = pd.Timestamp(end_at).date().isoformat()
        for b in benchmarks:
            row[b] = None
            if len(df) <= days:
                continue
            # Compare against exactly the same dated endpoints as the custom portfolio.
            start_px = pd.to_numeric(df[b].iloc[-1 - days], errors="coerce")
            end_px = pd.to_numeric(df[b].iloc[-1], errors="coerce")
            if pd.isna(start_px) or pd.isna(end_px):
                continue
            start_px, end_px = float(start_px), float(end_px)
            if not (np.isfinite(start_px) and np.isfinite(end_px) and start_px > 0 and end_px > 0):
                continue
            b_tot = end_px / start_px - 1.0
            b_cagr = (1.0 + b_tot) ** (1.0 / yrs) - 1.0
            row[b] = round(b_cagr, 6)
            if row["custom_cagr"] is not None:
                row[f"vs_{b}"] = round(row["custom_cagr"] - b_cagr, 6)
        results.append(row)

    return {
        "addon": "lifecycle_fund_comparator",
        "as_of": df.index[-1].date().isoformat(),
        "custom_weights": {k: round(v, 4) for k, v in norm_w.items()},
        "benchmarks": benchmarks,
        "windows": results,
        "not_advice": NOT_ADVICE,
    }


# 3. Macro Release Calendar Board
def addon_macro_release_calendar_board(
    as_of: str | date = "2026-12-28",
    horizon_days: int = 30,
) -> dict:
    """Weekly calendar of CPI, PCE, FOMC, and Payrolls dates synced with ALFRED series IDs."""
    start = date.fromisoformat(str(as_of)[:10])
    end = start + timedelta(days=horizon_days)
    cal_path = snapshot_dir() / "macro" / "primary" / "bls_release_calendar.csv"
    alfred_map = {
        "bls_cpi": "CPIAUCSL",
        "bls_jobs": "UNRATE",
        "pce": "PCEPI",
        "fomc": "DFF",
    }
    events = []
    if cal_path.exists():
        cdf = pd.read_csv(cal_path)
        cdf["release_date"] = pd.to_datetime(cdf["release_date"], errors="coerce").dt.date
        sub = cdf[(cdf["release_date"] >= start) & (cdf["release_date"] <= end)]
        for _, r in sub.iterrows():
            s = str(r["series"])
            events.append({
                "date": r["release_date"].isoformat(),
                "event": s,
                "alfred_series": alfred_map.get(s, s.upper()),
                "reference_month": str(r.get("reference_month", "")),
                "source_url": str(r.get("source_url", "")),
            })
    # Include deterministic recurring schedule markers for upcoming window if snapshot calendar predates as_of
    if not events:
        # First Friday = Payrolls, mid-month Tue/Wed = CPI, last Friday = PCE
        cur = start
        while cur <= end:
            if cur.weekday() == 4 and 1 <= cur.day <= 7:
                events.append({"date": cur.isoformat(), "event": "Employment Situation (Payrolls)", "alfred_series": "UNRATE", "projected": True})
            elif cur.day == 13 and cur.weekday() < 5:
                events.append({"date": cur.isoformat(), "event": "CPI-U Release (Projected)", "alfred_series": "CPIAUCSL", "projected": True})
            elif cur.weekday() == 4 and cur.day >= 24:
                events.append({"date": cur.isoformat(), "event": "PCE Inflation (Projected)", "alfred_series": "PCEPI", "projected": True})
            cur += timedelta(days=1)
    return {
        "addon": "macro_release_calendar_board",
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "event_count": len(events),
        "events": sorted(events, key=lambda e: e["date"]),
        "not_advice": NOT_ADVICE,
    }


# 4. Drawdown Stress-Test Lab
def addon_drawdown_stress_test_lab(
    weights: Mapping[str, float] | None = None,
    prices: pd.DataFrame | None = None,
    portfolio_value: float = 100_000.0,
) -> dict:
    """Replay 2008, 2020, and 2022 real TSP fund trajectories to show worst-case peak-to-trough pain."""
    df = _load_daily_prices(prices)
    w = dict(weights or {"C": 0.60, "S": 0.20, "I": 0.10, "F": 0.05, "G": 0.05})
    total = sum(w.values()) or 1.0
    w = {k.upper(): float(v) / total for k, v in w.items() if k.upper() in df.columns}
    episodes = {
        "2008_GFC": ("2007-10-01", "2009-06-30"),
        "2020_COVID": ("2020-02-01", "2020-05-31"),
        "2022_Rate_Shock": ("2022-01-01", "2022-12-31"),
    }
    scenarios = []
    for name, (s, e) in episodes.items():
        sub = df.loc[s:e, list(w.keys())].dropna()
        if len(sub) < 5:
            continue
        rets = sub.pct_change().fillna(0.0)
        port_ret = sum(rets[f] * wt for f, wt in w.items())
        eq = (1.0 + port_ret).cumprod()
        pk = eq.cummax()
        dd = 1.0 - eq / pk
        mdd = float(dd.max())
        trough_idx = dd.idxmax()
        trough_date = trough_idx.date().isoformat()
        # Dollar loss is measured from the running peak balance at the trough, not
        # from starting capital: gains before the peak raise the dollars at risk.
        dollar_loss = float(portfolio_value) * float(pk.loc[trough_idx] - eq.loc[trough_idx])
        scenarios.append({
            "episode": name,
            "start": sub.index[0].date().isoformat(),
            "end": sub.index[-1].date().isoformat(),
            "max_drawdown_pct": round(mdd * 100, 2),
            "dollar_peak_to_trough": round(dollar_loss, 2),
            "trough_date": trough_date,
            "period_return_pct": round((float(eq.iloc[-1]) - 1.0) * 100, 2),
        })
    return {
        "addon": "drawdown_stress_test_lab",
        "portfolio_value": float(portfolio_value),
        "weights": {k: round(v, 4) for k, v in w.items()},
        "scenarios": scenarios,
        "not_advice": NOT_ADVICE,
    }


# 5. Tax-Bracket Contribution Pacer
def addon_tax_bracket_contribution_pacer(
    annual_salary: float,
    ytd_contributed: float,
    pay_periods_remaining: int,
    elective_limit: float = 23_500.0,
    catchup_limit: float = 0.0,
    agency_match_min_pct: float = 0.05,
    total_pay_periods: int = 26,
) -> dict:
    """Track biweekly TSP payroll contributions vs IRS elective-deferral limits so agency matching never clips."""
    if pay_periods_remaining < 1:
        raise ValueError("pay_periods_remaining must be >= 1")
    cap = float(elective_limit) + float(catchup_limit)
    remaining_room = max(0.0, cap - float(ytd_contributed))
    exact_per_pp = remaining_room / pay_periods_remaining
    biweekly_salary = float(annual_salary) / float(total_pay_periods)
    min_match_per_pp = biweekly_salary * float(agency_match_min_pct)
    match_clip_risk = exact_per_pp < min_match_per_pp and min_match_per_pp > 0
    return {
        "addon": "tax_bracket_contribution_pacer",
        "annual_limit": round(cap, 2),
        "ytd_contributed": round(float(ytd_contributed), 2),
        "remaining_room": round(remaining_room, 2),
        "pay_periods_remaining": int(pay_periods_remaining),
        "recommended_per_pay_period": round(exact_per_pp, 2),
        "recommended_pct_of_pay": round((exact_per_pp / biweekly_salary) * 100, 2) if biweekly_salary > 0 else 0.0,
        "min_for_full_agency_match": round(min_match_per_pp, 2),
        "match_clip_risk": match_clip_risk,
        "warning": "Warning: remaining room is below 5% per pay period; agency match may clip in final pay periods." if match_clip_risk else None,
        "not_advice": NOT_ADVICE,
    }


# 6. Monthly Allocation Journal Reader
def addon_monthly_allocation_journal_reader(
    entries: Iterable[Mapping],
    prices: pd.DataFrame | None = None,
    window_days: int = 5,
) -> dict:
    """Pair journal & reflection entries with actual fund equity curves from the exact weeks written."""
    df = _load_daily_prices(prices)
    idx = pd.DatetimeIndex(df.index)
    cards = []
    for entry in entries:
        dt = pd.Timestamp(str(entry["date"])[:10])
        fund = str(entry.get("fund", "C")).upper()
        pos = int(idx.searchsorted(dt, side="left"))
        lo = max(0, pos - window_days)
        hi = min(len(idx), pos + window_days + 1)
        curve = []
        if fund in df.columns and lo < hi:
            sub = df[fund].iloc[lo:hi].dropna()
            if not sub.empty:
                base = float(sub.iloc[0])
                curve = [
                    {"date": d.date().isoformat(), "price": round(float(v), 4), "rel_pct": round((float(v) / base - 1.0) * 100, 3)}
                    for d, v in sub.items()
                ]
        cards.append({
            "date": dt.date().isoformat(),
            "fund": fund,
            "reason": str(entry.get("reason", "")),
            "reflection": str(entry.get("reflection", "")),
            "week_curve": curve,
        })
    return {
        "addon": "monthly_allocation_journal_reader",
        "entry_count": len(cards),
        "cards": cards,
        "not_advice": NOT_ADVICE,
    }


# 7. Bond vs Equity Regime Atlas
def addon_bond_vs_equity_regime_atlas(
    prices: pd.DataFrame | None = None,
    h15: pd.DataFrame | None = None,
) -> dict:
    """Compare F-fund vs C-fund behavior across rising-rate, falling-rate, and flat-curve H.15 regimes."""
    px = _load_daily_prices(prices)
    rates = h15.copy() if h15 is not None else _load_h15_daily()
    joined = px[["C", "F"]].join(rates[["ust_10y", "spread_10y_3m"]], how="inner").dropna()
    joined["c_ret"] = joined["C"].pct_change()
    joined["f_ret"] = joined["F"].pct_change()
    joined["rate_chg_63d"] = joined["ust_10y"] - joined["ust_10y"].shift(63)
    joined = joined.dropna()

    def _classify(r: pd.Series) -> str:
        if float(r["spread_10y_3m"]) <= 0.25:
            return "flat_or_inverted_curve"
        if float(r["rate_chg_63d"]) >= 0.25:
            return "rising_rates"
        if float(r["rate_chg_63d"]) <= -0.25:
            return "falling_rates"
        return "stable_rates"

    joined["regime"] = joined.apply(_classify, axis=1)
    atlas = []
    for regime, grp in joined.groupby("regime"):
        atlas.append({
            "regime": str(regime),
            "days": int(len(grp)),
            "c_ann_return_pct": round(float(grp["c_ret"].mean() * 252 * 100), 2),
            "f_ann_return_pct": round(float(grp["f_ret"].mean() * 252 * 100), 2),
            "cf_corr": round(float(grp["c_ret"].corr(grp["f_ret"])), 4),
        })
    return {
        "addon": "bond_vs_equity_regime_atlas",
        "observations": int(len(joined)),
        "regimes": sorted(atlas, key=lambda r: r["regime"]),
        "not_advice": NOT_ADVICE,
    }


# 8. LocalSend Morning Brief Pusher
def addon_localsend_morning_brief_pusher(
    brief_markdown: str,
    out_dir: Path,
    target_host: str | None = None,
    port: int = 53317,
    enabled: bool = False,
) -> dict:
    """Package the 1-page daily TSP digest and optionally push via connectors/localsend.py (private LAN only)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    digest_path = target / "tsp-morning-brief.md"
    stamped = stamp_report_provenance(brief_markdown, snapshot_dir(), fmt="markdown")
    digest_path.write_text(stamped["stamped_content"], encoding="utf-8")

    if not enabled or not target_host:
        return {
            "addon": "localsend_morning_brief_pusher",
            "packaged_path": str(digest_path),
            "dataset_sha256": stamped["dataset_sha256"],
            "sent": False,
            "message": "Packaged locally. Pass enabled=True and a private-LAN target_host to push via LocalSend.",
            "not_advice": NOT_ADVICE,
        }
    if not allowed_host(target_host):
        raise ValueError(f"Refusing non-private LocalSend host: {target_host!r}")
    receipt = send_file(digest_path, host=target_host, port=port)
    return {
        "addon": "localsend_morning_brief_pusher",
        "packaged_path": str(digest_path),
        "dataset_sha256": stamped["dataset_sha256"],
        "sent": True,
        "receipt": receipt,
        "not_advice": NOT_ADVICE,
    }


# 9. Model Drift Watchtower
def addon_model_drift_watchtower(
    probabilities: Iterable[float],
    outcomes: Iterable[int],
    window: int = 90,
    brier_threshold: float = 0.25,
    ece_threshold: float = 0.10,
) -> dict:
    """Track rolling 90-day OOS Brier score & calibration error and flag when retraining is warranted."""
    probs = np.asarray(list(probabilities), dtype=float)
    y = np.asarray(list(outcomes), dtype=float)
    if len(probs) != len(y) or len(probs) == 0:
        raise ValueError("probabilities and outcomes must have equal non-zero length")
    tail_p = probs[-window:]
    tail_y = y[-window:]
    window_rows = len(tail_p)
    # Unscored rows (NaN probabilities from walk-forward models) and unsettled outcomes
    # are excluded pairwise so they neither poison Brier nor dilute ECE.
    settled = np.isfinite(tail_p) & np.isfinite(tail_y)
    tail_p = tail_p[settled]
    tail_y = tail_y[settled]
    if len(tail_p) == 0:
        return {
            "addon": "model_drift_watchtower",
            "window": min(int(window), len(probs)),
            "settled_count": 0,
            "unsettled_excluded": int(window_rows),
            "brier_score": None,
            "ece": None,
            "brier_threshold": float(brier_threshold),
            "ece_threshold": float(ece_threshold),
            "retrain_recommended": False,
            "status": "insufficient_data",
            "not_advice": NOT_ADVICE,
        }
    brier = float(np.mean((tail_p - tail_y) ** 2))
    # 5-bin Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, 6)
    ece = 0.0
    for i in range(len(bins) - 1):
        mask = (tail_p >= bins[i]) & (tail_p <= bins[i + 1] if i == len(bins) - 2 else tail_p < bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(tail_p[mask])) - float(np.mean(tail_y[mask])))
    retrain = brier >= brier_threshold or ece >= ece_threshold
    return {
        "addon": "model_drift_watchtower",
        "window": min(int(window), len(probs)),
        "settled_count": int(len(tail_p)),
        "unsettled_excluded": int(window_rows - len(tail_p)),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "brier_threshold": float(brier_threshold),
        "ece_threshold": float(ece_threshold),
        "retrain_recommended": retrain,
        "status": "retrain_warranted" if retrain else "calibrated",
        "not_advice": NOT_ADVICE,
    }


# 10. Withdrawal Sequence Simulator
def addon_withdrawal_sequence_simulator(
    traditional_balance: float = 400_000.0,
    roth_balance: float = 200_000.0,
    annual_spending: float = 90_000.0,
    pension_income: float = 45_000.0,
    va_tax_free_income: float = 24_000.0,
    years: int = 25,
    nominal_return: float = 0.055,
    tax_rate_trad: float = 0.18,
    order: str = "traditional_first",
) -> dict:
    """Model post-retirement TSP Roth vs Traditional drawdown alongside military pension & VA income."""
    if order not in ("traditional_first", "roth_first", "pro_rata"):
        raise ValueError("order must be traditional_first, roth_first, or pro_rata")
    trad = float(traditional_balance)
    roth = float(roth_balance)
    total_taxes = 0.0
    schedule = []
    shortfall_year = None

    for yr in range(1, years + 1):
        trad *= 1.0 + nominal_return
        roth *= 1.0 + nominal_return
        gap = max(0.0, annual_spending - pension_income - va_tax_free_income)
        trad_draw = 0.0
        roth_draw = 0.0
        tax_paid = 0.0

        if gap > 0:
            if order == "traditional_first":
                gross_needed = gap / (1.0 - tax_rate_trad)
                trad_draw = min(trad, gross_needed)
                trad -= trad_draw
                net_from_trad = trad_draw * (1.0 - tax_rate_trad)
                tax_paid = trad_draw - net_from_trad
                rem = max(0.0, gap - net_from_trad)
                roth_draw = min(roth, rem)
                roth -= roth_draw
            elif order == "roth_first":
                roth_draw = min(roth, gap)
                roth -= roth_draw
                rem = max(0.0, gap - roth_draw)
                if rem > 0:
                    gross_needed = rem / (1.0 - tax_rate_trad)
                    trad_draw = min(trad, gross_needed)
                    trad -= trad_draw
                    tax_paid = trad_draw * tax_rate_trad
            else:
                tot = trad + roth
                if tot > 0:
                    roth_share = roth / tot
                    roth_draw = min(roth, gap * roth_share)
                    roth -= roth_draw
                    rem_trad_net = max(0.0, gap - roth_draw)
                    trad_draw = min(trad, rem_trad_net / (1.0 - tax_rate_trad))
                    trad -= trad_draw
                    tax_paid = trad_draw * tax_rate_trad
                    net_from_trad = trad_draw - tax_paid
                    unmet = max(0.0, gap - roth_draw - net_from_trad)
                    if unmet > 0 and roth > 0:
                        extra_roth = min(roth, unmet)
                        roth -= extra_roth
                        roth_draw += extra_roth

        total_taxes += tax_paid
        covered = pension_income + va_tax_free_income + roth_draw + (trad_draw - tax_paid)
        if covered + 1.0 < annual_spending and shortfall_year is None:
            shortfall_year = yr
        schedule.append({
            "year": yr,
            "trad_draw": round(trad_draw, 2),
            "roth_draw": round(roth_draw, 2),
            "tax_paid": round(tax_paid, 2),
            "ending_trad": round(trad, 2),
            "ending_roth": round(roth, 2),
        })

    return {
        "addon": "withdrawal_sequence_simulator",
        "order": order,
        "years": int(years),
        "ending_total_balance": round(trad + roth, 2),
        "ending_traditional": round(trad, 2),
        "ending_roth": round(roth, 2),
        "cumulative_taxes": round(total_taxes, 2),
        "shortfall_year": shortfall_year,
        "schedule": schedule,
        "not_advice": NOT_ADVICE,
    }


def render_dec28_addons(out_dir: Path) -> dict:
    """Render an offline HTML index + JSON bundle for all 10 Dec 28 add-on programs."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    bundle = {
        "ift_preflight_checklist": addon_ift_preflight_checklist(
            datetime(2026, 12, 29, 10, 30, tzinfo=ET), "C", {"rules": "C", "ml": "C", "regimes": "C"}, "Trend + low vol confirmed."
        ),
        "lifecycle_fund_comparator": addon_lifecycle_fund_comparator(),
        "macro_release_calendar_board": addon_macro_release_calendar_board(),
        "drawdown_stress_test_lab": addon_drawdown_stress_test_lab(),
        "tax_bracket_contribution_pacer": addon_tax_bracket_contribution_pacer(120_000, 12_000, 12),
        "monthly_allocation_journal_reader": addon_monthly_allocation_journal_reader([]),
        "bond_vs_equity_regime_atlas": addon_bond_vs_equity_regime_atlas(),
        "localsend_morning_brief_pusher": addon_localsend_morning_brief_pusher("# TSP Morning Brief\nEducational summary.", target),
        "model_drift_watchtower": addon_model_drift_watchtower([0.65, 0.70, 0.60, 0.55], [1, 1, 1, 0]),
        "withdrawal_sequence_simulator": addon_withdrawal_sequence_simulator(),
    }
    json_path = target / "dec28-addons.json"
    json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    sections = []
    for name, payload in bundle.items():
        sections.append(
            f"<section><h2>{html.escape(name)}</h2><pre>{html.escape(json.dumps(payload, indent=2)[:1800])}</pre></section>"
        )
    raw_html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>TSP Predictor — Dec 28 Add-Ons</title></head>"
        "<body><h1>TSP Predictor — Dec 28 Add-On Programs</h1>"
        f"<p>{html.escape(NOT_ADVICE)}</p>"
        + "\n".join(sections)
        + "</body></html>"
    )
    stamped = stamp_report_provenance(raw_html, snapshot_dir(), fmt="html")
    html_path = target / "dec28-addons.html"
    html_path.write_text(stamped["stamped_content"], encoding="utf-8")
    return {
        "addon_count": len(bundle),
        "html_path": str(html_path),
        "json_path": str(json_path),
        "dataset_sha256": stamped["dataset_sha256"],
    }
