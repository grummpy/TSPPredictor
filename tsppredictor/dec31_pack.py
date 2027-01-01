"""Dec 31, 2026 Daily Idea Pack — TSP Predictor (Improvements 1-10, Functions 11-20, Add-ons 21-30).

All analytics are strictly causal (no lookahead leakage), deterministic, and offline-first.
Educational TSP decision support — not financial advice.
"""

from __future__ import annotations

import csv
import html
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE
from tsppredictor.backtest.metrics import sharpe_vs
from tsppredictor.backtest.walkforward import one_hot, portfolio_returns, simulate_targets
from tsppredictor.calendar import ET, TSPCalendar
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.paths import cache_dir, snapshot_dir
from tsppredictor.studies import SMALL_SAMPLE

FUNDS: tuple[str, ...] = ("G", "F", "C", "S", "I")
RISK_FUNDS: tuple[str, ...] = ("F", "C", "S", "I")

# Series-to-snapshot-file mapping for evidence source linking and staleness checks.
SERIES_SOURCES: dict[str, tuple[str, str]] = {
    "G": ("tsp_daily_share_prices.csv", "G Fund"),
    "F": ("tsp_daily_share_prices.csv", "F Fund"),
    "C": ("tsp_daily_share_prices.csv", "C Fund"),
    "S": ("tsp_daily_share_prices.csv", "S Fund"),
    "I": ("tsp_daily_share_prices.csv", "I Fund"),
    "EFFR": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "effr"),
    "UST_3M": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "ust_3m"),
    "UST_2Y": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "ust_2y"),
    "UST_10Y": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "ust_10y"),
    "DGS10": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "ust_10y"),
    "SPREAD_10Y_2Y": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "spread_10y_2y"),
    "SPREAD_10Y_3M": ("macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv", "spread_10y_3m"),
    "CPI": ("macro/primary/bls_cpi_unemployment_monthly.csv", "cpi_u_sa"),
    "CPIAUCSL": ("macro/primary/bls_cpi_unemployment_monthly.csv", "cpi_u_sa"),
    "UNRATE": ("macro/primary/bls_cpi_unemployment_monthly.csv", "unemployment_rate_sa"),
    "GPR": ("macro/gpr_daily_caldara_iacoviello.csv", "GPRD"),
    "GPRD": ("macro/gpr_daily_caldara_iacoviello.csv", "GPRD"),
    "GPR_MONTHLY": ("macro/gpr_monthly_caldara_iacoviello.csv", "GPR"),
}

# Canonical macro scorecard inputs and weights (Item 7 & Item 15).
DEFAULT_MACRO_WEIGHTS: tuple[dict[str, Any], ...] = (
    {
        "input": "yield_curve_10y_2y",
        "series": "SPREAD_10Y_2Y",
        "category": "rates",
        "weight": 0.30,
        "lag_rule": "next weekday after observation date (Fed H.15)",
    },
    {
        "input": "effr_level",
        "series": "EFFR",
        "category": "rates",
        "weight": 0.15,
        "lag_rule": "next weekday after observation date (Fed H.15)",
    },
    {
        "input": "cpi_yoy_inflation",
        "series": "CPIAUCSL",
        "category": "inflation",
        "weight": 0.25,
        "lag_rule": "actual BLS CPI release date from release calendar",
    },
    {
        "input": "unemployment_rate",
        "series": "UNRATE",
        "category": "labor",
        "weight": 0.20,
        "lag_rule": "actual BLS Employment Situation release date",
    },
    {
        "input": "geopolitical_risk_gpr",
        "series": "GPRD",
        "category": "geopolitical",
        "weight": 0.10,
        "lag_rule": "1 calendar day after observation date (Caldara-Iacoviello)",
    },
)

# Approximate published TSP Lifecycle (L Fund) target allocations (% of 100) for glide-path comparison (Item 25).
L_FUND_GLIDE_TARGETS: dict[str, dict[str, float]] = {
    "L Income": {"G": 70.0, "F": 6.0, "C": 12.0, "S": 4.0, "I": 8.0},
    "L 2030": {"G": 34.0, "F": 7.0, "C": 31.0, "S": 9.0, "I": 19.0},
    "L 2035": {"G": 27.0, "F": 7.0, "C": 34.0, "S": 10.0, "I": 22.0},
    "L 2040": {"G": 21.0, "F": 7.0, "C": 37.0, "S": 11.0, "I": 24.0},
    "L 2045": {"G": 16.0, "F": 7.0, "C": 39.0, "S": 12.0, "I": 26.0},
    "L 2050": {"G": 11.0, "F": 7.0, "C": 42.0, "S": 13.0, "I": 27.0},
    "L 2055": {"G": 1.0, "F": 1.0, "C": 51.0, "S": 14.0, "I": 33.0},
    "L 2060": {"G": 1.0, "F": 1.0, "C": 51.0, "S": 14.0, "I": 33.0},
    "L 2065": {"G": 1.0, "F": 1.0, "C": 51.0, "S": 14.0, "I": 33.0},
    "L 2070": {"G": 1.0, "F": 1.0, "C": 51.0, "S": 14.0, "I": 33.0},
    "L 2075": {"G": 1.0, "F": 1.0, "C": 51.0, "S": 14.0, "I": 33.0},
}

# Curated historical FOMC decision dates for offline event-volatility lens when none are supplied (Item 24).
DEFAULT_FOMC_DATES: tuple[str, ...] = (
    "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
)


def _parse_date(val: str | date | datetime | pd.Timestamp) -> date:
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    text = str(val).strip()
    if len(text) == 7 and text[4] == "-":
        return date.fromisoformat(f"{text}-01")
    return date.fromisoformat(text[:10])


def _sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text).strip()).strip("-.")
    if not slug:
        raise ValueError("Identifier must contain at least one alphanumeric character.")
    return slug


def _clean_prices(prices: pd.DataFrame | None = None) -> pd.DataFrame:
    if prices is None:
        snap = load_snapshot()
        df = snap.daily[list(FUNDS)].copy()
    else:
        df = prices.copy()
        missing = [f for f in FUNDS if f not in df.columns]
        if missing:
            raise ValueError(f"Prices DataFrame missing required fund columns: {missing}")
        df = df[list(FUNDS)].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    for col in FUNDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(how="all")


def _default_calendar(prices: pd.DataFrame | None = None) -> TSPCalendar:
    return TSPCalendar(_clean_prices(prices).index)


def _causal_signal_frame(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Strictly causal composite fund signal using only data <= t (zero lookahead)."""
    rets = prices.pct_change(fill_method=None)
    mom_short = prices.pct_change(window, fill_method=None)
    mom_long = prices.pct_change(window * 3, fill_method=None)
    vol = rets.rolling(window, min_periods=max(5, window // 2)).std()
    g_mom = mom_short["G"]
    raw = pd.DataFrame(index=prices.index, columns=FUNDS, dtype=float)
    for f in FUNDS:
        excess = mom_short[f] - g_mom
        long_comp = mom_long[f].fillna(0.0)
        denom = vol[f].replace(0.0, np.nan).fillna(0.005)
        raw[f] = 0.6 * (excess / (denom * math.sqrt(window))) + 0.4 * (long_comp / (denom * math.sqrt(window * 3)))
    return raw


def _wrap_html(title: str, body_html: str, *, study_id: str | None = None, trials: int | None = None) -> str:
    doc = (
        "<!doctype html>\n"
        "<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        f"<title>{html.escape(title)}</title>\n"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111;line-height:1.5;}"
        "table{border-collapse:collapse;width:100%;margin:12px 0;}th,td{border:1px solid #d1d5db;padding:6px 10px;text-align:left;font-size:14px;}"
        "th{background:#f3f4f6;}.muted{color:#4b5563;font-size:13px;}.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;}"
        ".badge-obs{background:#dcfce7;color:#166534;}.badge-proj{background:#fef3c7;color:#92400e;}"
        ".strip{display:flex;flex-wrap:wrap;gap:4px;margin:10px 0;}.day{width:34px;padding:4px;border:1px solid #d1d5db;border-radius:4px;text-align:center;font-size:11px;}"
        ".day-closed{background:#f3f4f6;color:#6b7280;}.day-ift{background:#dbeafe;border-color:#2563eb;font-weight:700;}.day-gonly{background:#fef3c7;border-color:#d97706;}"
        "footer.trial-footer{margin-top:28px;padding-top:10px;border-top:1px solid #d1d5db;font-size:12px;color:#4b5563;}"
        "</style>\n</head>\n<body>\n"
        f"<h1>{html.escape(title)}</h1>\n"
        f"{body_html}\n"
        "</body>\n</html>\n"
    )
    if study_id is not None:
        return inject_trial_count_footer(doc, study_id, trials=trials)
    return doc


# ===========================================================================
# BUCKET 1: IMPROVEMENTS (Items 1-10)
# ===========================================================================


# Item 1: Evidence Sentence Source Links
def link_evidence_sentences(
    sentences: Iterable[Mapping[str, object] | str],
    *,
    snap_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Link each evidence sentence to the exact snapshot series file and date it came from."""
    root = snap_dir or snapshot_dir()
    date_pattern = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{4}-\d{2})\b")
    series_pattern = re.compile(
        r"\b(" + "|".join(sorted(SERIES_SOURCES.keys(), key=len, reverse=True)) + r")\b"
    )
    file_cache: dict[tuple[str, str], tuple[set[str], set[str]]] = {}

    def _dates_in_file(rel_path: str, column: str) -> tuple[set[str], set[str]]:
        cache_key = (rel_path, column)
        if cache_key in file_cache:
            return file_cache[cache_key]
        p = root / rel_path
        daily_dates: set[str] = set()
        month_dates: set[str] = set()
        if p.exists():
            with p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None) or []
                col_idx = next((i for i, name in enumerate(header) if name.strip() == column), None)
                for row in reader:
                    if not row or not row[0].strip() or col_idx is None or col_idx >= len(row):
                        continue
                    raw_val = row[col_idx].strip()
                    if not raw_val:
                        continue
                    try:
                        if not math.isfinite(float(raw_val)):
                            continue
                    except ValueError:
                        continue
                    raw_d = row[0].strip()
                    if len(raw_d) >= 10:
                        daily_dates.add(raw_d[:10])
                    if len(raw_d) >= 7:
                        month_dates.add(raw_d[:7])
        file_cache[cache_key] = (daily_dates, month_dates)
        return daily_dates, month_dates

    results: list[dict[str, Any]] = []
    for item in sentences:
        if isinstance(item, str):
            text = item.strip()
            m_series = series_pattern.search(text)
            m_date = date_pattern.search(text)
            series = m_series.group(1) if m_series else ""
            obs_date = m_date.group(1) if m_date else ""
        else:
            text = str(item.get("text", "")).strip()
            series = str(item.get("series", "")).strip().upper()
            obs_date = str(item.get("date", item.get("as_of", ""))).strip()
            if not series:
                m_series = series_pattern.search(text)
                series = m_series.group(1) if m_series else ""
            if not obs_date:
                m_date = date_pattern.search(text)
                obs_date = m_date.group(1) if m_date else ""

        rel_file, col_name = SERIES_SOURCES.get(series, ("", ""))
        verified = False
        source_link = ""
        if rel_file and obs_date:
            daily_set, month_set = _dates_in_file(rel_file, col_name)
            if len(obs_date) == 7:
                verified = obs_date in month_set
            else:
                verified = obs_date in daily_set
            source_link = f"data/snapshot/{rel_file}#date={obs_date}&series={series}"
        results.append(
            {
                "text": text,
                "series": series or None,
                "column": col_name or None,
                "date": obs_date or None,
                "source_file": rel_file or None,
                "source_link": source_link or None,
                "verified": verified,
            }
        )
    return results


def render_linked_evidence_html(linked: Sequence[Mapping[str, object]]) -> str:
    """Render evidence sentences as an HTML list with clickable source links."""
    items_html = []
    for row in linked:
        text = html.escape(str(row.get("text", "")))
        link = row.get("source_link")
        series = html.escape(str(row.get("series") or "unknown"))
        obs_date = html.escape(str(row.get("date") or "n/a"))
        verified = bool(row.get("verified"))
        badge = "verified" if verified else "unverified"
        if link:
            href = html.escape(str(link), quote=True)
            items_html.append(f"<li>{text} <a href='{href}'>[{series} @ {obs_date} ({badge})]</a></li>")
        else:
            items_html.append(f"<li>{text} <span class='muted'>[no source link]</span></li>")
    return "<ul>\n" + "\n".join(items_html) + "\n</ul>"


# Item 2: Stale-Series Snooze With Reason
def snooze_stale_alarm(
    store_path: Path,
    series: str,
    reason: str,
    until: str | date,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Snooze a stale-series alarm only with a non-empty written reason and future end date."""
    series_clean = str(series).strip()
    if not series_clean:
        raise ValueError("Series name is required to snooze a stale alarm.")
    reason_clean = str(reason).strip()
    if len(reason_clean) < 5:
        raise ValueError("A written reason (at least 5 characters) is required to snooze an alarm.")
    ref_today = today or date.today()
    until_date = _parse_date(until)
    if until_date <= ref_today:
        raise ValueError(f"Snooze end date ({until_date.isoformat()}) must be after {ref_today.isoformat()}.")

    existing = _read_snooze_file(store_path)
    record = {
        "series": series_clean,
        "reason": reason_clean,
        "until": until_date.isoformat(),
        "created_on": ref_today.isoformat(),
    }
    existing[series_clean] = record
    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = store_path.with_suffix(store_path.suffix + ".tmp")
    tmp.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(store_path)
    return record


def _read_snooze_file(store_path: Path) -> dict[str, dict[str, Any]]:
    if not store_path.exists():
        return {}
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


def load_active_snoozes(store_path: Path, *, today: date | None = None) -> dict[str, dict[str, Any]]:
    """Return currently active (unexpired) stale-series snoozes."""
    ref_today = today or date.today()
    active: dict[str, dict[str, Any]] = {}
    for series, rec in _read_snooze_file(store_path).items():
        try:
            until_date = _parse_date(rec["until"])
        except (KeyError, ValueError):
            continue
        if until_date >= ref_today and str(rec.get("reason", "")).strip():
            active[series] = rec
    return active


def filter_stale_alarms_with_snooze(
    alarms: Sequence[Mapping[str, object]],
    store_path: Path,
    *,
    today: date | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Partition stale-series alarms into active vs snoozed (with written reason & end date)."""
    active_snoozes = load_active_snoozes(store_path, today=today)
    active: list[dict[str, Any]] = []
    snoozed: list[dict[str, Any]] = []
    for alarm in alarms:
        series = str(alarm.get("series", ""))
        item = dict(alarm)
        if series in active_snoozes:
            item["snooze"] = active_snoozes[series]
            snoozed.append(item)
        else:
            active.append(item)
    return {"active": active, "snoozed": snoozed}


# Item 3: Seed Stability Band on Charts
def seed_stability_band_svg(
    band_df: pd.DataFrame,
    *,
    title: str = "Seed Stability Band",
    width: int = 720,
    height: int = 240,
) -> str:
    """Render an inline SVG shading the min-to-max seed spread behind the median signal line."""
    required = {"date", "min", "median", "max"}
    missing = required - set(band_df.columns)
    if missing:
        raise ValueError(f"band_df missing required columns: {sorted(missing)}")
    df = band_df.dropna(subset=["min", "median", "max"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("band_df has no finite rows to chart.")

    pad_l, pad_r, pad_t, pad_b = 52, 20, 32, 34
    plot_w = max(width - pad_l - pad_r, 10)
    plot_h = max(height - pad_t - pad_b, 10)

    ymin = float(df["min"].min())
    ymax = float(df["max"].max())
    if math.isclose(ymin, ymax):
        ymin -= 0.5
        ymax += 0.5
    span = ymax - ymin
    n = len(df)

    def _x(i: int) -> float:
        return pad_l + (plot_w * i / max(n - 1, 1))

    def _y(v: float) -> float:
        return pad_t + plot_h * (1.0 - (v - ymin) / span)

    upper_pts = [f"{_x(i):.1f},{_y(float(v)):.1f}" for i, v in enumerate(df["max"])]
    lower_pts = [f"{_x(i):.1f},{_y(float(v)):.1f}" for i, v in reversed(list(enumerate(df["min"])))]
    poly_pts = " ".join(upper_pts + lower_pts)
    line_pts = " ".join(f"{_x(i):.1f},{_y(float(v)):.1f}" for i, v in enumerate(df["median"]))
    d_start = html.escape(str(df["date"].iloc[0])[:10])
    d_end = html.escape(str(df["date"].iloc[-1])[:10])
    avg_spread = float((df["max"] - df["min"]).mean())

    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)}'>\n"
        f"  <rect width='{width}' height='{height}' fill='#ffffff' stroke='#e5e7eb'/>\n"
        f"  <text x='{pad_l}' y='20' font-size='13' font-weight='600' fill='#111827'>"
        f"{html.escape(title)} (avg spread: {avg_spread:.3f})</text>\n"
        f"  <polygon class='seed-band' points='{poly_pts}' fill='#93c5fd' fill-opacity='0.38' stroke='none'/>\n"
        f"  <polyline class='signal-line' points='{line_pts}' fill='none' stroke='#1d4ed8' stroke-width='2'/>\n"
        f"  <text x='6' y='{pad_t + 10}' font-size='10' fill='#4b5563'>{ymax:.2f}</text>\n"
        f"  <text x='6' y='{pad_t + plot_h}' font-size='10' fill='#4b5563'>{ymin:.2f}</text>\n"
        f"  <text x='{pad_l}' y='{height - 10}' font-size='10' fill='#4b5563'>{d_start}</text>\n"
        f"  <text x='{width - pad_r - 64}' y='{height - 10}' font-size='10' fill='#4b5563'>{d_end}</text>\n"
        "</svg>"
    )


def seed_stability_band_chart_html(
    band_df: pd.DataFrame,
    *,
    title: str = "Seed Stability Band",
    study_id: str = "seed-stability",
) -> str:
    svg = seed_stability_band_svg(band_df, title=title)
    return _wrap_html(title, f"<div>{svg}</div><p class='muted'>{html.escape(NOT_ADVICE)}</p>", study_id=study_id)


# Item 4: Transfer Budget Calendar Strip
def transfer_budget_calendar_strip(
    ym: str,
    transfers: Sequence[Mapping[str, object]],
    *,
    cal: TSPCalendar | None = None,
) -> dict[str, Any]:
    """Build a day-by-day month strip showing used and remaining unrestricted IFTs (5 CFR 1601.32)."""
    if not re.fullmatch(r"\d{4}-\d{2}", ym):
        raise ValueError(f"Expected month in YYYY-MM format, got {ym!r}")
    year, month = int(ym[:4]), int(ym[5:7])
    first = date(year, month, 1)
    next_month = date(year + (1 if month == 12 else 0), 1 if month == 12 else month + 1, 1)
    tsp_cal = cal or _default_calendar()

    by_day: dict[date, list[Mapping[str, object]]] = {}
    for t in transfers:
        d = _parse_date(t.get("posting_date", t.get("date", "")))
        if d.year == year and d.month == month:
            by_day.setdefault(d, []).append(t)

    used_unrestricted = 0
    g_only_count = 0
    days: list[dict[str, Any]] = []
    cur = first
    while cur < next_month:
        is_bday = tsp_cal.is_business_day(cur)
        day_events = by_day.get(cur, [])
        status = "open" if is_bday else "closed"
        for ev in day_events:
            g_only = bool(ev.get("g_only", False))
            if used_unrestricted < 2:
                used_unrestricted += 1
                status = f"ift_{used_unrestricted}"
            elif g_only:
                g_only_count += 1
                status = "g_only"
            else:
                status = "rejected_over_limit"
        days.append(
            {
                "date": cur.isoformat(),
                "day": cur.day,
                "business_day": is_bday,
                "status": status,
                "used_unrestricted": used_unrestricted,
                "remaining_unrestricted": max(0, 2 - used_unrestricted),
            }
        )
        cur += timedelta(days=1)

    return {
        "month": ym,
        "monthly_limit": 2,
        "used_unrestricted": used_unrestricted,
        "remaining_unrestricted": max(0, 2 - used_unrestricted),
        "g_only_after_limit": g_only_count,
        "days": days,
    }


def render_transfer_budget_strip_html(strip: Mapping[str, object]) -> str:
    """Render the monthly transfer budget strip as compact HTML."""
    cells = []
    for d in strip.get("days", []):  # type: ignore[union-attr]
        st = str(d["status"])
        cls = "day"
        if st == "closed":
            cls += " day-closed"
        elif st.startswith("ift_"):
            cls += " day-ift"
        elif st == "g_only":
            cls += " day-gonly"
        cells.append(
            f"<div class='{cls}' title='{html.escape(d['date'])}: {html.escape(st)} "
            f"(rem {d['remaining_unrestricted']}/2)'>{d['day']}<br><span>{d['remaining_unrestricted']}</span></div>"
        )
    summary = (
        f"<p><strong>{html.escape(str(strip['month']))}</strong>: "
        f"Used {strip['used_unrestricted']}/2 unrestricted IFTs, "
        f"Remaining: {strip['remaining_unrestricted']}, "
        f"G-only after limit: {strip['g_only_after_limit']}.</p>"
    )
    return summary + "<div class='strip'>" + "".join(cells) + "</div>"


# Item 5: Month-End Reasons Grouped
_DRIVER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "rates": ("rate", "yield", "treasury", "fed", "fomc", "h.15", "dgs", "effr", "curve", "bond", "duration", "spread"),
    "momentum": ("momentum", "trend", "breakout", "rally", "pullback", "drawdown", "rsi", "sma", "moving average", "relative strength", "volatility"),
    "macro": ("cpi", "inflation", "unemployment", "payroll", "jobs", "gdp", "recession", "nber", "gpr", "geopolitical", "macro", "earnings"),
}


def classify_reason_driver(reason: str) -> str:
    """Classify a free-text IFT/journal reason into rates, momentum, macro, or other."""
    low = str(reason).lower()
    scores = {driver: sum(1 for kw in kws if kw in low) for driver, kws in _DRIVER_KEYWORDS.items()}
    best_driver, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_driver if best_score > 0 else "other"


def group_month_end_reasons(entries: Sequence[Mapping[str, object]]) -> dict[str, list[dict[str, Any]]]:
    """Group month-end transfer or journal reasons by driver (rates, momentum, macro, other)."""
    grouped: dict[str, list[dict[str, Any]]] = {"rates": [], "momentum": [], "macro": [], "other": []}
    for entry in entries:
        reason = str(entry.get("reason", entry.get("rationale", entry.get("notes", "")))).strip()
        driver = str(entry.get("driver", "")).strip().lower()
        if driver not in grouped:
            driver = classify_reason_driver(reason)
        item = dict(entry)
        item["driver"] = driver
        item["reason"] = reason
        grouped[driver].append(item)
    return grouped


def render_grouped_reasons_html(grouped: Mapping[str, Sequence[Mapping[str, object]]], ym: str) -> str:
    parts = [f"<h2>Month-End Reasons Grouped ({html.escape(ym)})</h2>"]
    for driver in ("rates", "momentum", "macro", "other"):
        rows = grouped.get(driver, [])
        parts.append(f"<h3>{html.escape(driver.title())} ({len(rows)})</h3>")
        if not rows:
            parts.append("<p class='muted'>None logged.</p>")
        else:
            lis = "".join(
                f"<li><strong>{html.escape(str(r.get('date', '')))}</strong>: {html.escape(str(r.get('reason', '')))}</li>"
                for r in rows
            )
            parts.append(f"<ul>{lis}</ul>")
    return "\n".join(parts)


# Item 6: Projected-Date Tooltips
def projected_date_tooltip(target_date: str | date, *, cal: TSPCalendar | None = None) -> dict[str, Any]:
    """Explain why a date is projected rather than observed from share-price history."""
    d = _parse_date(target_date)
    tsp_cal = cal or _default_calendar()
    last_obs = tsp_cal.last
    is_proj = d > last_obs or tsp_cal.is_projected(d)
    is_bday = tsp_cal.is_business_day(d)

    if not is_proj:
        label = "Observed"
        if is_bday:
            tooltip = (
                f"{d.isoformat()} is an observed TSP trading day present in the bundled share-price "
                f"history (observed through {last_obs.isoformat()})."
            )
        else:
            tooltip = (
                f"{d.isoformat()} is within observed history (through {last_obs.isoformat()}) "
                f"and was closed (no TSP share price published on that date)."
            )
    else:
        label = "Projected"
        status_note = "projected TSP business day" if is_bday else "projected TSP closure (weekend or federal/NYSE holiday)"
        tooltip = (
            f"{d.isoformat()} is a {status_note}. It is projected because it falls after the last "
            f"observed share price ({last_obs.isoformat()}), using the weekend + NYSE + Columbus Day + "
            f"Veterans Day calendar rule."
        )
    return {
        "date": d.isoformat(),
        "label": label,
        "is_projected": is_proj,
        "is_business_day": is_bday,
        "last_observed": last_obs.isoformat(),
        "tooltip": tooltip,
    }


def render_date_badge_html(target_date: str | date, *, cal: TSPCalendar | None = None) -> str:
    info = projected_date_tooltip(target_date, cal=cal)
    cls = "badge badge-proj" if info["is_projected"] else "badge badge-obs"
    return (
        f"<span class='{cls}' title='{html.escape(info['tooltip'], quote=True)}'>"
        f"{html.escape(info['date'])} ({html.escape(info['label'])})</span>"
    )


# Item 7: Macro Scorecard Weight Disclosure
def macro_scorecard_with_weights(
    scores: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Combine macro input scores with explicitly disclosed weights beside each score."""
    table = macro_weight_table(weights)
    if scores is None:
        scores = _derive_offline_macro_scores()

    rows: list[dict[str, Any]] = []
    composite = 0.0
    total_active_weight = 0.0
    for entry in table:
        key = entry["input"]
        w = float(entry["weight"])
        raw_val = scores.get(key)
        score = float(raw_val) if raw_val is not None and math.isfinite(float(raw_val)) else None
        contrib = (score * w) if score is not None else None
        if contrib is not None:
            composite += contrib
            total_active_weight += w
        rows.append(
            {
                "input": key,
                "series": entry["series"],
                "category": entry["category"],
                "score": round(score, 4) if score is not None else None,
                "weight": round(w, 4),
                "weight_pct": f"{w * 100:.1f}%",
                "weighted_contribution": round(contrib, 4) if contrib is not None else None,
                "lag_rule": entry["lag_rule"],
            }
        )
    return {
        "rows": rows,
        "composite_score": round(composite, 4),
        "weight_sum": round(sum(float(r["weight"]) for r in rows), 4),
        "active_weight_sum": round(total_active_weight, 4),
        "not_advice": NOT_ADVICE,
    }


def _derive_offline_macro_scores() -> dict[str, float]:
    """Derive bounded [-1, +1] macro context scores from the latest bundled snapshot values."""
    snap = load_snapshot()
    scores: dict[str, float] = {}
    h15 = snap.h15.dropna(subset=["spread_10y_2y"])
    if not h15.empty:
        spread = float(h15["spread_10y_2y"].iloc[-1])
        scores["yield_curve_10y_2y"] = max(-1.0, min(1.0, spread / 1.5))
    h15_effr = snap.h15.dropna(subset=["effr"])
    if not h15_effr.empty:
        effr = float(h15_effr["effr"].iloc[-1])
        scores["effr_level"] = max(-1.0, min(1.0, (3.0 - effr) / 3.0))
    bls = snap.bls.dropna(subset=["cpi_u_sa"])
    if not bls.empty:
        by_month = {str(m).strip()[:7]: float(v) for m, v in zip(bls["month"], bls["cpi_u_sa"])}
        latest_month = max(by_month)
        ly, lm = int(latest_month[:4]), int(latest_month[5:7])
        prior_month = f"{ly - 1:04d}-{lm:02d}"
        prior_val = by_month.get(prior_month)
        # Compare with the same calendar month one year earlier; unavailable if that month is missing.
        if prior_val is not None and prior_val > 0:
            cpi_yoy = (by_month[latest_month] / prior_val - 1.0) * 100.0
            scores["cpi_yoy_inflation"] = max(-1.0, min(1.0, (2.5 - cpi_yoy) / 3.0))
    bls_u = snap.bls.dropna(subset=["unemployment_rate_sa"])
    if not bls_u.empty:
        unrate = float(bls_u["unemployment_rate_sa"].iloc[-1])
        scores["unemployment_rate"] = max(-1.0, min(1.0, (5.0 - unrate) / 3.0))
    gpr = snap.gpr_daily.dropna(subset=["GPRD"])
    if not gpr.empty:
        g_val = float(gpr["GPRD"].iloc[-1])
        scores["geopolitical_risk_gpr"] = max(-1.0, min(1.0, (120.0 - g_val) / 100.0))
    return scores


def render_macro_scorecard_html(card: Mapping[str, object]) -> str:
    tr_list = []
    for r in card.get("rows", []):  # type: ignore[union-attr]
        sc = 'n/a' if r['score'] is None else f"{r['score']:+.3f}"
        wc = 'n/a' if r['weighted_contribution'] is None else f"{r['weighted_contribution']:+.3f}"
        tr_list.append(
            f"<tr><td>{html.escape(str(r['input']))}</td><td>{html.escape(str(r['series']))}</td>"
            f"<td>{sc}</td><td><strong>{html.escape(str(r['weight_pct']))}</strong></td>"
            f"<td>{wc}</td><td>{html.escape(str(r['lag_rule']))}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Input</th><th>Series</th><th>Score</th><th>Weight</th>"
        "<th>Contribution</th><th>Lag Rule</th></tr></thead><tbody>"
        + "".join(tr_list)
        + f"</tbody><tfoot><tr><th colspan='3'>Composite</th><th>{card['weight_sum'] * 100:.1f}%</th>"
        + f"<th colspan='2'>{card['composite_score']:+.4f}</th></tr></tfoot></table>"
    )


# Item 8: Trial Count in Every Report Footer
def report_footer(
    study_id: str,
    *,
    trials: int | None = None,
    registry_path: Path | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Build a mandatory honest trial-count footer for every generated report."""
    n_trials = int(trials) if trials is not None else count_trials(study_id, registry_path=registry_path)
    if n_trials < 0:
        raise ValueError("Trial count cannot be negative.")
    ref = (as_of or date.today()).isoformat()
    note = (
        f"Variants tried before this result: {n_trials}"
        if n_trials > 0
        else "Variants tried before this result: 0 (unrecorded — treat with extra caution)"
    )
    text = f"Study: {study_id} | {note} | As of: {ref} | {NOT_ADVICE}"
    return {"study_id": study_id, "trials": n_trials, "as_of": ref, "text": text}


def inject_trial_count_footer(
    html_doc: str,
    study_id: str,
    *,
    trials: int | None = None,
    registry_path: Path | None = None,
    as_of: date | None = None,
) -> str:
    """Inject the honest trial-count footer into an HTML document."""
    foot = report_footer(study_id, trials=trials, registry_path=registry_path, as_of=as_of)
    footer_html = f"<footer class='trial-footer'>{html.escape(foot['text'])}</footer>"
    if "</body>" in html_doc:
        return html_doc.replace("</body>", f"{footer_html}\n</body>", 1)
    return html_doc + "\n" + footer_html


# Item 9: Fold Leakage Report Export
def export_fold_leak_report(
    study_id: str,
    output_dir: Path,
    *,
    as_of: date | None = None,
    folds: Sequence[Mapping[str, object]] | None = None,
    purge: int = 21,
    embargo: int = 5,
    registry_path: Path | None = None,
    fmt: str = "both",
) -> dict[str, Any]:
    """Run fold leakage checks and export results as dated JSON and/or Markdown files."""
    if fmt not in {"json", "md", "both"}:
        raise ValueError(f"Unsupported format {fmt!r}; expected 'json', 'md', or 'both'.")
    report = fold_leak_report(study_id, folds=folds, purge=purge, embargo=embargo, registry_path=registry_path)
    slug = _sanitize_slug(study_id)
    stamp = (as_of or date.today()).isoformat()
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    if fmt in {"json", "both"}:
        jp = output_dir / f"fold-leakage-{slug}-{stamp}.json"
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        written["json"] = str(jp)
    if fmt in {"md", "both"}:
        mp = output_dir / f"fold-leakage-{slug}-{stamp}.md"
        lines = [
            f"# Fold Leakage Report: {study_id} ({stamp})",
            "",
            f"- **Overall status**: {str(report.get('status', 'FAIL')).upper()}",
            f"- **Folds checked**: {report['fold_count']} (failed: {report['failed_folds']})",
            f"- **Required purge**: {report['purge']} | **Embargo**: {report['embargo']}",
            "",
            "| Fold | Train End | Test Start | Gap | Status | Issues |",
            "|---|---|---|---|---|---|",
        ]
        for f in report["folds"]:
            issues = "; ".join(f["issues"]) if f["issues"] else "none"
            lines.append(
                f"| {f['fold']} | {f['train_end']} | {f['test_start']} | {f['gap']} | "
                f"{'PASS' if f['passed'] else 'FAIL'} | {issues} |"
            )
        lines.append("")
        lines.append(f"_{NOT_ADVICE}_")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["md"] = str(mp)
    return {"report": report, "files": written}


# Item 10: Release List Freshness Diff
def _load_release_rows(src: Sequence[Mapping[str, object]] | Path) -> dict[tuple[str, str], dict[str, str]]:
    rows: list[Mapping[str, object]]
    if isinstance(src, Path):
        with src.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = list(src)
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        series = str(r.get("series", "")).strip()
        ref = str(r.get("reference_month", r.get("period", ""))).strip()
        rel_date = str(r.get("release_date", "")).strip()
        if not series or not ref:
            continue
        indexed[(series, ref)] = {
            "series": series,
            "reference_month": ref,
            "release_date": rel_date,
            "source_url": str(r.get("source_url", "")).strip(),
        }
    return indexed


def release_list_freshness_diff(
    previous: Sequence[Mapping[str, object]] | Path,
    current: Sequence[Mapping[str, object]] | Path,
) -> dict[str, Any]:
    """Compare two release-calendar snapshots and report added, removed, and rescheduled entries."""
    prev_map = _load_release_rows(previous)
    curr_map = _load_release_rows(current)

    added = [curr_map[k] for k in sorted(curr_map.keys() - prev_map.keys())]
    removed = [prev_map[k] for k in sorted(prev_map.keys() - curr_map.keys())]
    rescheduled: list[dict[str, Any]] = []
    unchanged = 0
    for k in sorted(curr_map.keys() & prev_map.keys()):
        old_d = prev_map[k]["release_date"]
        new_d = curr_map[k]["release_date"]
        if old_d != new_d:
            rescheduled.append(
                {
                    "series": k[0],
                    "reference_month": k[1],
                    "previous_release_date": old_d,
                    "current_release_date": new_d,
                }
            )
        else:
            unchanged += 1

    summary = (
        f"Added: {len(added)}, Removed: {len(removed)}, "
        f"Rescheduled: {len(rescheduled)}, Unchanged: {unchanged}."
    )
    return {
        "added": added,
        "removed": removed,
        "rescheduled": rescheduled,
        "unchanged_count": unchanged,
        "has_changes": bool(added or removed or rescheduled),
        "summary": summary,
    }


# ===========================================================================
# BUCKET 2: FUNCTIONS (Items 11-20 — exact signatures)
# ===========================================================================


# Item 11: explain_signal_change(date_a, date_b)
def explain_signal_change(
    date_a: str | date,
    date_b: str | date,
    *,
    fund: str | None = None,
    prices: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """List the causal drivers that moved fund signal(s) between date_a and date_b (no lookahead)."""
    df = _clean_prices(prices)
    da = pd.Timestamp(_parse_date(date_a))
    db = pd.Timestamp(_parse_date(date_b))
    if db < da:
        raise ValueError(f"date_b ({db.date()}) must be on or after date_a ({da.date()}).")

    idx_a = df.index[df.index <= da]
    idx_b = df.index[df.index <= db]
    if idx_a.empty or idx_b.empty:
        raise ValueError("Requested dates precede available TSP price history.")
    eff_a = idx_a[-1]
    eff_b = idx_b[-1]

    target_funds = (fund.upper(),) if fund else FUNDS
    for f in target_funds:
        if f not in FUNDS:
            raise ValueError(f"Unknown fund {f!r}; expected one of {FUNDS}.")

    # Slice strictly up to eff_b so no post-date_b data is ever read.
    df_sub = df.loc[:eff_b]
    rets = df_sub.pct_change(fill_method=None)
    mom21 = df_sub.pct_change(21, fill_method=None)
    mom63 = df_sub.pct_change(63, fill_method=None)
    vol21 = rets.rolling(21, min_periods=10).std() * math.sqrt(252)
    sig = _causal_signal_frame(df_sub, window=21)

    macro_delta: dict[str, float] = {}
    if macro is not None and not macro.empty:
        m = macro.copy()
        if "date" in m.columns:
            m["date"] = pd.to_datetime(m["date"])
            m = m.set_index("date").sort_index()
        m_a = m.loc[:eff_a]
        m_b = m.loc[:eff_b]
        for col in ("spread_10y_2y", "effr", "ust_10y"):
            if col in m.columns and not m_a[col].dropna().empty and not m_b[col].dropna().empty:
                macro_delta[col] = round(float(m_b[col].dropna().iloc[-1] - m_a[col].dropna().iloc[-1]), 4)

    fund_explanations: dict[str, dict[str, Any]] = {}
    for f in target_funds:
        sa = float(sig.loc[eff_a, f]) if pd.notna(sig.loc[eff_a, f]) else 0.0
        sb = float(sig.loc[eff_b, f]) if pd.notna(sig.loc[eff_b, f]) else 0.0
        d_m21 = float(mom21.loc[eff_b, f] - mom21.loc[eff_a, f]) if pd.notna(mom21.loc[eff_a, f]) and pd.notna(mom21.loc[eff_b, f]) else 0.0
        d_m63 = float(mom63.loc[eff_b, f] - mom63.loc[eff_a, f]) if pd.notna(mom63.loc[eff_a, f]) and pd.notna(mom63.loc[eff_b, f]) else 0.0
        d_vol = float(vol21.loc[eff_b, f] - vol21.loc[eff_a, f]) if pd.notna(vol21.loc[eff_a, f]) and pd.notna(vol21.loc[eff_b, f]) else 0.0
        d_vs_g = float((mom21.loc[eff_b, f] - mom21.loc[eff_b, "G"]) - (mom21.loc[eff_a, f] - mom21.loc[eff_a, "G"])) if pd.notna(mom21.loc[eff_a, f]) and pd.notna(mom21.loc[eff_b, f]) else 0.0

        drivers = [
            {
                "driver": "21d_momentum",
                "category": "momentum",
                "delta": round(d_m21, 5),
                "direction": "up" if d_m21 >= 0 else "down",
                "explanation": f"{f} Fund 21-day return moved {d_m21 * 100:+.2f} percentage points.",
            },
            {
                "driver": "63d_momentum",
                "category": "momentum",
                "delta": round(d_m63, 5),
                "direction": "up" if d_m63 >= 0 else "down",
                "explanation": f"{f} Fund 63-day trend moved {d_m63 * 100:+.2f} percentage points.",
            },
            {
                "driver": "21d_volatility",
                "category": "momentum",
                "delta": round(d_vol, 5),
                "direction": "up" if d_vol >= 0 else "down",
                "explanation": f"{f} Fund annualized 21-day volatility changed by {d_vol * 100:+.2f} pp.",
            },
            {
                "driver": "excess_vs_G",
                "category": "rates",
                "delta": round(d_vs_g, 5),
                "direction": "up" if d_vs_g >= 0 else "down",
                "explanation": f"{f} Fund 21-day excess return over G Fund shifted {d_vs_g * 100:+.2f} pp.",
            },
        ]
        drivers.sort(key=lambda d: abs(float(d["delta"])), reverse=True)
        fund_explanations[f] = {
            "signal_a": round(sa, 4),
            "signal_b": round(sb, 4),
            "signal_delta": round(sb - sa, 4),
            "top_driver": drivers[0]["driver"],
            "drivers": drivers,
        }

    return {
        "requested_date_a": _parse_date(date_a).isoformat(),
        "requested_date_b": _parse_date(date_b).isoformat(),
        "effective_date_a": eff_a.date().isoformat(),
        "effective_date_b": eff_b.date().isoformat(),
        "funds": fund_explanations,
        "macro_context": [
            {
                "series": k,
                "delta": v,
                "direction": "up" if v >= 0 else "down",
                "used_by_signal": False,
                "note": f"Macro {k} changed by {v:+.4f}; context only, not an input to this price-based signal.",
            }
            for k, v in macro_delta.items()
        ],
        "not_advice": NOT_ADVICE,
    }


# Item 12: list_stale_series(max_age_days)
def list_stale_series(
    max_age_days: int = 30,
    *,
    as_of: date | None = None,
    snap_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return all bundled snapshot series whose latest observation exceeds max_age_days."""
    if max_age_days < 0:
        raise ValueError("max_age_days must be non-negative.")
    ref = as_of or date.today()
    root = snap_dir or snapshot_dir()

    series_files: list[tuple[str, str]] = [
        ("TSP_DAILY_PRICES", "tsp_daily_share_prices.csv"),
        ("TSP_MONTHLY_RETURNS", "tsp_monthly_returns_pct.csv"),
        ("TSP_ANNUAL_RETURNS", "tsp_annual_returns_pct.csv"),
        ("FED_H15_TREASURY_EFFR", "macro/primary/fed_h15_treasury_cmt_and_effr_daily.csv"),
        ("BLS_CPI_UNEMPLOYMENT", "macro/primary/bls_cpi_unemployment_monthly.csv"),
        ("GPR_DAILY", "macro/gpr_daily_caldara_iacoviello.csv"),
        ("GPR_MONTHLY", "macro/gpr_monthly_caldara_iacoviello.csv"),
        ("EVENTS_CATALOG", "events.csv"),
    ]

    stale: list[dict[str, Any]] = []
    for name, rel in series_files:
        p = root / rel
        if not p.exists():
            stale.append(
                {
                    "series": name,
                    "path": rel,
                    "last_date": None,
                    "age_days": None,
                    "max_age_days": max_age_days,
                    "overdue_days": None,
                    "status": "missing",
                }
            )
            continue
        last_d = _last_date_in_csv(p)
        if last_d is None:
            continue
        age = (ref - last_d).days
        if age > max_age_days:
            stale.append(
                {
                    "series": name,
                    "path": rel,
                    "last_date": last_d.isoformat(),
                    "age_days": age,
                    "max_age_days": max_age_days,
                    "overdue_days": age - max_age_days,
                    "status": "stale",
                }
            )

    stale.sort(key=lambda r: (r["age_days"] is None, r["age_days"] or -1), reverse=True)
    return stale


def _last_date_in_csv(path: Path) -> date | None:
    best: date | None = None
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return None
        date_col = next(
            (c for c in reader.fieldnames if c.lower() in {"date", "month", "event_date", "year"}),
            reader.fieldnames[0],
        )
        for row in reader:
            raw = str(row.get(date_col, "")).strip()
            if not raw:
                continue
            try:
                period_end = str(row.get("period_end_yyyymm", "") or "").strip()
                if re.fullmatch(r"\d{4}", raw) and re.fullmatch(r"\d{6}", period_end):
                    # Annual rows can be partial years; use the stated coverage end month.
                    py, pm = int(period_end[:4]), int(period_end[4:6])
                    nxt = date(py + (1 if pm == 12 else 0), 1 if pm == 12 else pm + 1, 1)
                    d = nxt - timedelta(days=1)
                elif re.fullmatch(r"\d{4}", raw):
                    d = date(int(raw), 12, 31)
                elif re.fullmatch(r"\d{4}-\d{2}", raw):
                    y, m = int(raw[:4]), int(raw[5:7])
                    nxt = date(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1)
                    d = nxt - timedelta(days=1)
                else:
                    d = date.fromisoformat(raw[:10])
            except ValueError:
                continue
            if best is None or d > best:
                best = d
    return best


# Item 13: seed_band_series(fund, n)
def seed_band_series(
    fund: str,
    n: int = 10,
    *,
    prices: pd.DataFrame | None = None,
    window: int = 21,
    lookback_days: int = 120,
) -> pd.DataFrame:
    """Return a daily min/median/max signal band across n deterministic seeds (strictly causal)."""
    f = fund.upper().strip()
    if f not in FUNDS:
        raise ValueError(f"Unknown fund {fund!r}; expected one of {FUNDS}.")
    if n < 2:
        raise ValueError("n (number of seeds) must be at least 2.")

    df = _clean_prices(prices)
    rets = df.pct_change(fill_method=None)
    f_m10 = df[f].pct_change(max(5, window // 2), fill_method=None)
    f_m21 = df[f].pct_change(window, fill_method=None)
    f_m63 = df[f].pct_change(window * 3, fill_method=None)
    f_exg = f_m21 - df["G"].pct_change(window, fill_method=None)
    f_vol = rets[f].rolling(window, min_periods=max(5, window // 2)).std().replace(0.0, np.nan).fillna(0.005)

    feats = pd.concat(
        [
            (f_m10 / (f_vol * math.sqrt(max(5, window // 2)))).rename("m10"),
            (f_m21 / (f_vol * math.sqrt(window))).rename("m21"),
            (f_m63 / (f_vol * math.sqrt(window * 3))).rename("m63"),
            (f_exg / (f_vol * math.sqrt(window))).rename("exg"),
        ],
        axis=1,
    ).dropna()

    if feats.empty:
        raise ValueError("Not enough price history to compute seed_band_series.")

    tail = feats.tail(lookback_days)
    x_mat = tail.to_numpy(dtype=float)
    base_weights = np.array([0.20, 0.35, 0.25, 0.20], dtype=float)

    seed_signals = np.empty((n, len(tail)), dtype=float)
    for seed in range(n):
        rng = np.random.default_rng(1000 + seed)
        noise = rng.normal(0.0, 0.08, size=base_weights.shape)
        w = np.clip(base_weights + noise, 0.02, None)
        w = w / w.sum()
        seed_signals[seed] = x_mat @ w

    mins = np.min(seed_signals, axis=0)
    meds = np.median(seed_signals, axis=0)
    means = np.mean(seed_signals, axis=0)
    maxs = np.max(seed_signals, axis=0)

    return pd.DataFrame(
        {
            "date": [d.date().isoformat() for d in tail.index],
            "min": np.round(mins, 6),
            "median": np.round(meds, 6),
            "mean": np.round(means, 6),
            "max": np.round(maxs, 6),
            "spread": np.round(maxs - mins, 6),
            "seeds": n,
        }
    )



def _operational_ift_reference(as_of: date | datetime | None) -> datetime:
    """Reference instant for operational IFT windows.

    Live generation (no as_of) uses the current ET time so a passed noon cutoff is respected.
    A date-only as_of is a closing-price signal date, known only after that day's close, so the
    same day's noon cutoff has already passed.
    """
    if as_of is None:
        return datetime.now(ET)
    if isinstance(as_of, datetime):
        return as_of
    return datetime(as_of.year, as_of.month, as_of.day, 16, 0, tzinfo=ET)


# Item 14: next_ift_window(as_of)
def next_ift_window(
    as_of: str | date | datetime,
    *,
    monthly_unrestricted_used: int = 0,
    cal: TSPCalendar | None = None,
) -> dict[str, Any]:
    """Return the next date an unrestricted IFT is allowed and its 12:00 ET cutoff."""
    if monthly_unrestricted_used < 0:
        raise ValueError("monthly_unrestricted_used cannot be negative.")
    tsp_cal = cal or _default_calendar()

    if isinstance(as_of, datetime):
        dt_et = as_of.astimezone(ET) if as_of.tzinfo is not None else as_of.replace(tzinfo=ET)
        cur_date = dt_et.date()
        before_noon = dt_et.hour < 12
    else:
        cur_date = _parse_date(as_of)
        before_noon = True

    if monthly_unrestricted_used >= 2:
        ny = cur_date.year + (1 if cur_date.month == 12 else 0)
        nm = 1 if cur_date.month == 12 else cur_date.month + 1
        first_of_next = date(ny, nm, 1)
        candidate = tsp_cal.next_business_day(first_of_next - timedelta(days=1))
        reason = (
            f"Monthly unrestricted limit (2/2) reached for {cur_date.strftime('%Y-%m')}; "
            f"unrestricted IFTs reset on {candidate.isoformat()} (G-only moves remain allowed now)."
        )
    else:
        same_day_ok = (tsp_cal.next_business_day(cur_date - timedelta(days=1)) == cur_date) and before_noon
        if not same_day_ok:
            candidate = tsp_cal.next_business_day(cur_date)
            reason = (
                "Past 12:00 ET cutoff or non-business day; next unrestricted posting window is "
                f"{candidate.isoformat()} before 12:00 ET."
            )
        else:
            candidate = cur_date
            reason = f"Before 12:00 ET on a TSP business day with {2 - monthly_unrestricted_used} unrestricted IFT(s) left."

    return {
        "as_of": as_of.isoformat() if isinstance(as_of, date | datetime) else str(as_of),
        "next_unrestricted_date": candidate.isoformat(),
        "cutoff_et": "12:00 America/New_York",
        "monthly_unrestricted_used": monthly_unrestricted_used,
        "monthly_unrestricted_remaining": max(0, 2 - monthly_unrestricted_used),
        "g_only_allowed": True,
        "projected": candidate > tsp_cal.last or tsp_cal.is_projected(candidate),
        "reason": reason,
    }


# Item 15: macro_weight_table()
def macro_weight_table(weights: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Return the macro scorecard inputs and their normalized weights (summing to 1.0)."""
    rows = [dict(row) for row in DEFAULT_MACRO_WEIGHTS]
    if weights is not None:
        for row in rows:
            if row["input"] in weights:
                val = float(weights[row["input"]])
                if val < 0:
                    raise ValueError(f"Weight for {row['input']} must be non-negative.")
                row["weight"] = val
        total = sum(float(r["weight"]) for r in rows)
        if total <= 0:
            raise ValueError("Macro weights must sum to a positive number.")
        for row in rows:
            row["weight"] = round(float(row["weight"]) / total, 6)
    return rows


# Item 16: count_trials(study_id)
def record_trial(
    study_id: str,
    *,
    variant: str = "default",
    metrics: Mapping[str, object] | None = None,
    folds: Sequence[Mapping[str, object]] | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Append one trial record for study_id to the local JSONL trial registry."""
    path = registry_path or (cache_dir() / "runs.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "study_id": str(study_id).strip(),
        "variant": str(variant).strip(),
        "recorded_at": datetime.now(ET).isoformat(),
        "metrics": dict(metrics or {}),
    }
    if folds is not None:
        rec["folds"] = [dict(f) for f in folds]
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def count_trials(study_id: str, *, registry_path: Path | None = None) -> int:
    """Count the honest number of trials logged for study_id."""
    target = str(study_id).strip()
    if not target:
        raise ValueError("study_id must be non-empty.")
    path = registry_path or (cache_dir() / "runs.jsonl")
    if not path.exists():
        return 0
    total = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(obj.get("study_id", obj.get("study", ""))).strip() == target:
                total += 1
    return total


# Item 17: fold_leak_report(study_id)
def _load_recorded_study_folds(study_id: str, *, registry_path: Path | None = None) -> list[dict[str, Any]] | None:
    target = str(study_id).strip()
    path = registry_path or (cache_dir() / "runs.jsonl")
    if not path.exists():
        return None
    latest: list[dict[str, Any]] | None = None
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(obj.get("study_id", obj.get("study", ""))).strip() == target and isinstance(obj.get("folds"), list):
                latest = list(obj["folds"])
    return latest


def fold_leak_report(
    study_id: str,
    *,
    folds: Sequence[Mapping[str, object]] | None = None,
    purge: int = 21,
    embargo: int = 5,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Verify per-fold walk-forward separation, purge gap, and absence of future feature leakage.

    Never synthesizes passing folds: if folds are omitted and no fold metadata is recorded for
    study_id in the trial registry, reports status='unverified' and passed=False.
    """
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative.")

    if folds is None:
        recorded = _load_recorded_study_folds(study_id, registry_path=registry_path)
        if not recorded:
            return {
                "study_id": study_id,
                "status": "unverified",
                "purge": purge,
                "embargo": embargo,
                "fold_count": 0,
                "failed_folds": 0,
                "passed": False,
                "reason": (
                    f"No fold metadata recorded for study {study_id!r}; pass folds=... or "
                    "record study folds in the trial registry to verify leakage."
                ),
                "folds": [],
            }
        folds = recorded

    checked: list[dict[str, Any]] = []
    failed = 0
    for idx, f in enumerate(folds, start=1):
        issues: list[str] = []
        fold_label = f.get("fold", idx)
        if "train_end_idx" in f and "test_start_idx" in f:
            tr_end = int(f["train_end_idx"])  # type: ignore[arg-type]
            te_start = int(f["test_start_idx"])  # type: ignore[arg-type]
            gap = te_start - tr_end
            if tr_end >= te_start:
                issues.append(f"train_end_idx ({tr_end}) >= test_start_idx ({te_start})")
            elif gap <= purge + embargo:
                issues.append(
                    f"purge+embargo gap {gap} <= required {purge + embargo} "
                    f"(purge {purge} + embargo {embargo}; label ending on the test start overlaps it)"
                )
            train_end_str = str(f.get("train_end", tr_end))
            test_start_str = str(f.get("test_start", te_start))
        else:
            tr_d = _parse_date(f["train_end"])  # type: ignore[arg-type]
            te_d = _parse_date(f["test_start"])  # type: ignore[arg-type]
            if tr_d >= te_d:
                gap = 0
                issues.append(f"train_end ({tr_d}) >= test_start ({te_d})")
            else:
                # Count exact TSP trading sessions strictly after tr_d up to and including te_d
                tsp_cal = _default_calendar()
                sessions = 0
                cursor = tsp_cal.next_business_day(tr_d)
                while cursor <= te_d:
                    sessions += 1
                    cursor = tsp_cal.next_business_day(cursor)
                gap = sessions
                if gap <= purge + embargo:
                    issues.append(
                        f"session purge+embargo gap {gap} <= required {purge + embargo} "
                        f"(purge {purge} + embargo {embargo}; label ending on the test start overlaps it)"
                    )
            train_end_str = tr_d.isoformat()
            test_start_str = te_d.isoformat()

        if "max_feature_date" in f and "train_end" in f:
            mf = _parse_date(f["max_feature_date"])  # type: ignore[arg-type]
            tr_d = _parse_date(f["train_end"])  # type: ignore[arg-type]
            if mf > tr_d:
                issues.append(f"max_feature_date ({mf}) exceeds train_end ({tr_d})")

        ok = len(issues) == 0
        if not ok:
            failed += 1
        checked.append(
            {
                "fold": fold_label,
                "train_end": train_end_str,
                "test_start": test_start_str,
                "gap": gap,
                "passed": ok,
                "issues": issues,
            }
        )

    passed = failed == 0 and len(checked) > 0
    return {
        "study_id": study_id,
        "status": "pass" if passed else "fail",
        "purge": purge,
        "embargo": embargo,
        "fold_count": len(checked),
        "failed_folds": failed,
        "passed": passed,
        "folds": checked,
    }


# Item 18: month_end_reason_summary(ym)
def month_end_reason_summary(
    ym: str,
    *,
    entries: Sequence[Mapping[str, object]] | None = None,
    user_dir_path: Path | None = None,
) -> dict[str, Any]:
    """Return grouped month-end reasons and counts for a given YYYY-MM month."""
    if not re.fullmatch(r"\d{4}-\d{2}", ym):
        raise ValueError(f"Expected month in YYYY-MM format, got {ym!r}")

    source_entries: list[Mapping[str, object]] = []
    if entries is not None:
        source_entries = list(entries)
    elif user_dir_path is not None:
        for fname in ("ift_diary.jsonl", "journal.jsonl"):
            p = user_dir_path / fname
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            source_entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

    filtered = [
        e
        for e in source_entries
        if str(e.get("date", e.get("posting_date", e.get("request_date", "")))).startswith(ym)
    ]
    grouped = group_month_end_reasons(filtered)
    counts = {k: len(v) for k, v in grouped.items()}
    return {
        "month": ym,
        "total_entries": len(filtered),
        "counts": counts,
        "grouped": grouped,
        "summary": ", ".join(f"{k}: {counts[k]}" for k in ("rates", "momentum", "macro", "other")),
    }


# Item 19: compare_fund_signals(a, b, window)
def compare_fund_signals(
    a: str,
    b: str,
    window: int = 63,
    *,
    prices: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Return signal correlation and disagreement days between two TSP funds over a rolling window."""
    fa = a.upper().strip()
    fb = b.upper().strip()
    if fa not in FUNDS or fb not in FUNDS:
        raise ValueError(f"Funds must be in {FUNDS}; got {a!r}, {b!r}.")
    if window < 5:
        raise ValueError("window must be at least 5 trading days.")

    df = _clean_prices(prices)
    cols = [fa] if fa == fb else [fa, fb]
    sig = _causal_signal_frame(df, window=window)[cols].dropna().tail(window)
    rets = df[cols].pct_change(fill_method=None).reindex(sig.index).dropna()
    sig = sig.reindex(rets.index)
    if sig.empty:
        raise ValueError("Not enough overlapping observations to compare fund signals.")

    sig_corr = float(sig[fa].corr(sig[fb])) if sig[fa].std() > 0 and sig[fb].std() > 0 else 0.0
    ret_corr = float(rets[fa].corr(rets[fb])) if rets[fa].std() > 0 and rets[fb].std() > 0 else 0.0
    sign_a = np.sign(sig[fa].to_numpy())
    sign_b = np.sign(sig[fb].to_numpy())
    disagree = int(np.sum(sign_a != sign_b))
    total = int(len(sig))

    return {
        "fund_a": fa,
        "fund_b": fb,
        "window": window,
        "overlap_days": total,
        "start_date": sig.index[0].date().isoformat(),
        "end_date": sig.index[-1].date().isoformat(),
        "signal_correlation": round(sig_corr, 4),
        "return_correlation": round(ret_corr, 4),
        "disagreement_days": disagree,
        "agreement_rate": round(1.0 - disagree / total, 4),
    }


# Item 20: calibration_curve(fund)
def calibration_curve(
    fund: str,
    *,
    bins: int = 5,
    prices: pd.DataFrame | None = None,
    horizon: int = 21,
) -> dict[str, Any]:
    """Return predicted vs realized hit rates by confidence bucket using strictly purged walk-forward scores."""
    f = fund.upper().strip()
    if f not in FUNDS:
        raise ValueError(f"Unknown fund {fund!r}; expected one of {FUNDS}.")
    if bins < 2:
        raise ValueError("bins must be at least 2.")

    df = _clean_prices(prices)
    sig = _causal_signal_frame(df, window=horizon)[f]
    fwd_fund = df[f].shift(-horizon) / df[f] - 1.0
    fwd_g = df["G"].shift(-horizon) / df["G"] - 1.0
    both_valid = fwd_fund.notna() & fwd_g.notna()
    realized = pd.Series(np.where(both_valid, (fwd_fund > fwd_g).astype(float), np.nan), index=df.index)

    aligned = pd.DataFrame({"signal": sig, "hit": realized}).dropna()
    min_train = max(60, horizon * 2)
    if len(aligned) < min_train + horizon + 1:
        raise ValueError("Not enough history to compute a purged calibration curve.")

    s_vals = aligned["signal"].to_numpy(dtype=float)
    y_vals = aligned["hit"].to_numpy(dtype=float)
    preds = np.full(len(aligned), np.nan, dtype=float)

    for i in range(min_train + horizon, len(aligned)):
        tr_end = i - horizon
        tr_s = s_vals[:tr_end]
        tr_y = y_vals[:tr_end]
        mu = float(np.mean(tr_s))
        sd = float(np.std(tr_s)) or 1.0
        z = (s_vals[i] - mu) / sd
        base_rate = float(np.mean(tr_y))
        clamped = max(0.05, min(0.95, base_rate))
        logit_base = math.log(clamped / (1.0 - clamped))
        logit = logit_base + 0.5 * z
        if logit >= 0:
            preds[i] = 1.0 / (1.0 + math.exp(-logit))
        else:
            e = math.exp(logit)
            preds[i] = e / (1.0 + e)

    valid = np.isfinite(preds)
    if not valid.any():
        raise ValueError("Not enough history to produce any purged calibration prediction.")
    p = preds[valid]
    y = y_vals[valid]

    edges = np.linspace(0.0, 1.0, bins + 1)
    buckets: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(p)
    for b_idx in range(bins):
        lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
        mask = (p >= lo) & (p <= hi if b_idx == bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            rh = float(np.mean(y[mask]))
            err = abs(mp - rh)
            ece += (cnt / n_total) * err
        else:
            mp = rh = err = None
        buckets.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "count": cnt,
                "mean_predicted": round(mp, 4) if mp is not None else None,
                "realized_hit_rate": round(rh, 4) if rh is not None else None,
                "abs_error": round(err, 4) if err is not None else None,
            }
        )

    brier = float(np.mean((p - y) ** 2))
    return {
        "fund": f,
        "horizon_sessions": horizon,
        "evaluated_days": n_total,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "buckets": buckets,
        "not_advice": NOT_ADVICE,
    }


# ===========================================================================
# BUCKET 3: ADD-ONS (Items 21-30)
# ===========================================================================


# Item 21: Signal Explainer Notebook
def generate_signal_explainer_notebook(
    dates: Sequence[str | date],
    output_dir: Path,
    *,
    prices: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    study_id: str = "signal-explainer",
) -> dict[str, Any]:
    """Write one standalone HTML explainer page per date saying in plain words why signals moved."""
    if len(dates) < 2:
        raise ValueError("Provide at least 2 dates so signal changes can be explained day-to-day.")
    df = _clean_prices(prices)
    output_dir.mkdir(parents=True, exist_ok=True)
    sorted_dates = sorted(_parse_date(d) for d in dates)

    pages: list[dict[str, str]] = []
    for prev_d, cur_d in zip(sorted_dates[:-1], sorted_dates[1:]):
        expl = explain_signal_change(prev_d, cur_d, prices=df, macro=macro)
        blocks = [
            f"<p class='muted'>Comparing effective trading dates {expl['effective_date_a']} -> {expl['effective_date_b']}.</p>"
        ]
        for f, info in expl["funds"].items():
            lis = "".join(f"<li>{html.escape(d['explanation'])}</li>" for d in info["drivers"][:4])
            blocks.append(
                f"<h2>{f} Fund (signal {info['signal_a']:+.3f} -> {info['signal_b']:+.3f}, "
                f"delta {info['signal_delta']:+.3f})</h2><ul>{lis}</ul>"
            )
        fname = f"signal-explainer-{cur_d.isoformat()}.html"
        page_html = _wrap_html(f"Signal Explainer - {cur_d.isoformat()}", "\n".join(blocks), study_id=study_id)
        (output_dir / fname).write_text(page_html, encoding="utf-8")
        pages.append({"date": cur_d.isoformat(), "file": fname})

    index_lis = "".join(f"<li><a href='{html.escape(p['file'])}'>{html.escape(p['date'])}</a></li>" for p in pages)
    index_html = _wrap_html(
        "Signal Explainer Notebook",
        f"<p>One page per day explaining why TSP signals moved.</p><ul>{index_lis}</ul>",
        study_id=study_id,
    )
    index_path = output_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return {"output_dir": str(output_dir), "index": str(index_path), "pages": pages}


# Item 22: IFT Paper-Trade Diary
def log_paper_ift(
    store_path: Path,
    *,
    request_date: str | date,
    from_fund: str,
    to_fund: str,
    rationale: str,
    horizon_days: int = 21,
) -> dict[str, Any]:
    """Log a hypothetical paper-trade IFT locally (never submits anything, no real money)."""
    ff = from_fund.upper().strip()
    tf = to_fund.upper().strip()
    if ff not in FUNDS or tf not in FUNDS:
        raise ValueError(f"from_fund and to_fund must be in {FUNDS}.")
    if ff == tf:
        raise ValueError("Paper-trade IFT must change funds (from_fund != to_fund).")
    if not str(rationale).strip():
        raise ValueError("A rationale is required for paper-trade logging.")
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")

    d = _parse_date(request_date)
    entry = {
        "paper_trade": True,
        "request_date": d.isoformat(),
        "from_fund": ff,
        "to_fund": tf,
        "rationale": str(rationale).strip(),
        "driver": classify_reason_driver(rationale),
        "horizon_days": int(horizon_days),
    }
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with store_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def grade_paper_ifts(
    store_path: Path,
    *,
    prices: pd.DataFrame | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Grade matured hypothetical paper-trade IFTs without lookahead beyond as_of."""
    if not store_path.exists():
        return {"graded": [], "matured_count": 0, "pending_count": 0, "hit_rate": None}

    df = _clean_prices(prices)
    if as_of is not None:
        df = df.loc[: pd.Timestamp(as_of)]

    entries = [json.loads(line) for line in store_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    graded: list[dict[str, Any]] = []
    hits = 0
    matured = 0
    pending = 0

    for e in entries:
        req = pd.Timestamp(_parse_date(e["request_date"]))
        horizon = int(e.get("horizon_days", 21))
        pos = df.index.searchsorted(req, side="left")
        out = dict(e)
        if len(df.index) == 0 or req < df.index[0]:
            out["status"] = "ungraded_before_history"
            out["excess_return"] = None
            out["won"] = None
            pending += 1
        elif pos >= len(df) or pos + horizon >= len(df):
            out["status"] = "pending"
            out["excess_return"] = None
            out["won"] = None
            pending += 1
        elif not all(
            math.isfinite(float(v)) and float(v) > 0
            for v in (
                df[e["from_fund"]].iloc[pos],
                df[e["from_fund"]].iloc[pos + horizon],
                df[e["to_fund"]].iloc[pos],
                df[e["to_fund"]].iloc[pos + horizon],
            )
        ):
            out["status"] = "ungraded_missing_price"
            out["excess_return"] = None
            out["won"] = None
            pending += 1
        else:
            p0_from = float(df[e["from_fund"]].iloc[pos])
            p1_from = float(df[e["from_fund"]].iloc[pos + horizon])
            p0_to = float(df[e["to_fund"]].iloc[pos])
            p1_to = float(df[e["to_fund"]].iloc[pos + horizon])
            r_from = p1_from / p0_from - 1.0
            r_to = p1_to / p0_to - 1.0
            excess = r_to - r_from
            won = excess > 0
            out["status"] = "graded"
            out["entry_date"] = df.index[pos].date().isoformat()
            out["exit_date"] = df.index[pos + horizon].date().isoformat()
            out["from_return"] = round(r_from, 5)
            out["to_return"] = round(r_to, 5)
            out["excess_return"] = round(excess, 5)
            out["won"] = won
            matured += 1
            if won:
                hits += 1
        graded.append(out)

    return {
        "graded": graded,
        "matured_count": matured,
        "pending_count": pending,
        "hit_rate": round(hits / matured, 4) if matured > 0 else None,
        "not_advice": NOT_ADVICE,
    }


# Item 23: Rolling Beta Dashboard
def compute_rolling_beta(
    prices: pd.DataFrame | None = None,
    windows: Sequence[int] = (63, 126, 252),
) -> dict[str, Any]:
    """Compute rolling OLS beta and R^2 of S Fund and I Fund relative to C Fund."""
    df = _clean_prices(prices)
    rets = df[["C", "S", "I"]].pct_change(fill_method=None).dropna()
    out_windows: dict[str, Any] = {}
    for w in windows:
        if w < 10:
            raise ValueError("Rolling beta window must be at least 10 sessions.")
        var_c = rets["C"].rolling(w).var()
        series_out: dict[str, Any] = {}
        for fund in ("S", "I"):
            cov = rets[fund].rolling(w).cov(rets["C"])
            beta = (cov / var_c.replace(0.0, np.nan)).dropna()
            corr = rets[fund].rolling(w).corr(rets["C"]).dropna()
            r2 = (corr**2).reindex(beta.index)
            series_out[fund] = {
                "latest_date": beta.index[-1].date().isoformat() if not beta.empty else None,
                "latest_beta": round(float(beta.iloc[-1]), 4) if not beta.empty else None,
                "latest_r2": round(float(r2.iloc[-1]), 4) if not r2.empty and pd.notna(r2.iloc[-1]) else None,
                "mean_beta": round(float(beta.mean()), 4) if not beta.empty else None,
                "min_beta": round(float(beta.min()), 4) if not beta.empty else None,
                "max_beta": round(float(beta.max()), 4) if not beta.empty else None,
                "tail": [{"date": d.date().isoformat(), "beta": round(float(v), 4)} for d, v in beta.tail(60).items()],
            }
        out_windows[str(w)] = series_out
    return {"benchmark": "C", "windows": out_windows, "not_advice": NOT_ADVICE}


def render_rolling_beta_dashboard_html(data: Mapping[str, object], *, study_id: str = "rolling-beta") -> str:
    rows = []
    windows_map = data.get("windows", {})
    for w, fdict in windows_map.items():  # type: ignore[union-attr]
        for fund in ("S", "I"):
            s = fdict[fund]
            rows.append(
                f"<tr><td>{html.escape(str(w))}d</td><td>{fund} vs C</td>"
                f"<td>{s['latest_beta']}</td><td>{s['latest_r2']}</td>"
                f"<td>{s['mean_beta']}</td><td>{s['min_beta']} - {s['max_beta']}</td></tr>"
            )
    table = (
        "<table><thead><tr><th>Window</th><th>Pair</th><th>Latest Beta</th>"
        "<th>Latest R^2</th><th>Mean Beta</th><th>Range</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    return _wrap_html("Rolling Beta Dashboard (S & I vs C Fund)", table, study_id=study_id)


# Item 24: FOMC Day Volatility Lens
def fomc_day_volatility_lens(
    prices: pd.DataFrame | None = None,
    fomc_dates: Sequence[str | date] | None = None,
    *,
    pre: int = 5,
    post: int = 5,
) -> dict[str, Any]:
    """Measure how each TSP fund behaved around past FOMC decision days."""
    df = _clean_prices(prices)
    rets = df.pct_change(fill_method=None).dropna()
    dates_list = [_parse_date(d) for d in (fomc_dates or DEFAULT_FOMC_DATES)]

    matched_positions: list[tuple[date, int]] = []
    for d in dates_list:
        ts = pd.Timestamp(d)
        pos = rets.index.searchsorted(ts, side="left")
        if pos < len(rets) and abs((rets.index[pos].date() - d).days) <= 3:
            if pos >= pre and pos + post < len(rets):
                matched_positions.append((rets.index[pos].date(), int(pos)))

    fund_stats: dict[str, dict[str, Any]] = {}
    for f in FUNDS:
        day_abs: list[float] = []
        day_ret: list[float] = []
        pre_vols: list[float] = []
        post_vols: list[float] = []
        post_cums: list[float] = []
        for _, pos in matched_positions:
            r_day = float(rets[f].iloc[pos])
            pre_slice = rets[f].iloc[pos - pre : pos]
            post_slice = rets[f].iloc[pos + 1 : pos + 1 + post]
            day_ret.append(r_day)
            day_abs.append(abs(r_day))
            pre_vols.append(float(pre_slice.std()))
            post_vols.append(float(post_slice.std()))
            post_cums.append(float(np.prod(1.0 + post_slice.to_numpy()) - 1.0))
        fund_stats[f] = {
            "sample_count": len(matched_positions),
            "median_fomc_day_return": round(float(np.median(day_ret)), 5) if day_ret else None,
            "mean_fomc_day_abs_return": round(float(np.mean(day_abs)), 5) if day_abs else None,
            "mean_pre_window_vol": round(float(np.mean(pre_vols)), 5) if pre_vols else None,
            "mean_post_window_vol": round(float(np.mean(post_vols)), 5) if post_vols else None,
            "median_post_cum_return": round(float(np.median(post_cums)), 5) if post_cums else None,
        }

    return {
        "matched_fomc_days": [d.isoformat() for d, _ in matched_positions],
        "sample_size": len(matched_positions),
        "pre_sessions": pre,
        "post_sessions": post,
        "funds": fund_stats,
        "caveat": SMALL_SAMPLE,
        "not_advice": NOT_ADVICE,
    }


def render_fomc_lens_html(result: Mapping[str, object], *, study_id: str = "fomc-lens") -> str:
    rows = []
    for f, s in result.get("funds", {}).items():  # type: ignore[union-attr]
        rows.append(
            f"<tr><td>{f}</td><td>{s['sample_count']}</td><td>{s['median_fomc_day_return']}</td>"
            f"<td>{s['mean_fomc_day_abs_return']}</td><td>{s['mean_pre_window_vol']}</td>"
            f"<td>{s['mean_post_window_vol']}</td><td>{s['median_post_cum_return']}</td></tr>"
        )
    body = (
        f"<p class='muted'>{html.escape(str(result.get('caveat', SMALL_SAMPLE)))}</p>"
        "<table><thead><tr><th>Fund</th><th>N</th><th>Median Day Ret</th><th>Mean |Ret|</th>"
        "<th>Pre Vol</th><th>Post Vol</th><th>Median Post Cum Ret</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    return _wrap_html("FOMC Day Volatility Lens", body, study_id=study_id)


# Item 25: Retirement Glide Path Viewer
def retirement_glide_path_comparison(
    user_mix: Mapping[str, float],
    retirement_year: int,
    *,
    as_of_year: int = 2026,
) -> dict[str, Any]:
    """Compare a user's G/F/C/S/I allocation against the nearest TSP L Fund for retirement_year."""
    cleaned: dict[str, float] = {f: float(user_mix.get(f, 0.0)) for f in FUNDS}
    if any(v < 0 for v in cleaned.values()):
        raise ValueError("Allocation percentages must be non-negative.")
    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("user_mix must sum to a positive number.")
    norm_user = {f: round(cleaned[f] / total * 100.0, 2) for f in FUNDS}

    if retirement_year <= as_of_year + 2:
        target_name = "L Income"
    else:
        rounded = int(round(retirement_year / 5.0) * 5)
        clamped = max(2030, min(2075, rounded))
        target_name = f"L {clamped}"
    target_mix = L_FUND_GLIDE_TARGETS[target_name]

    diffs = {f: round(norm_user[f] - target_mix[f], 2) for f in FUNDS}
    user_equity = round(norm_user["C"] + norm_user["S"] + norm_user["I"], 2)
    target_equity = round(target_mix["C"] + target_mix["S"] + target_mix["I"], 2)

    return {
        "retirement_year": retirement_year,
        "target_l_fund": target_name,
        "user_mix_pct": norm_user,
        "target_mix_pct": dict(target_mix),
        "diff_pct": diffs,
        "user_equity_pct": user_equity,
        "target_equity_pct": target_equity,
        "equity_tilt_pct": round(user_equity - target_equity, 2),
        "not_advice": NOT_ADVICE,
    }


def render_glide_path_html(comparison: Mapping[str, object], *, study_id: str = "glide-path") -> str:
    rows = []
    u = comparison["user_mix_pct"]  # type: ignore[index]
    t = comparison["target_mix_pct"]  # type: ignore[index]
    d = comparison["diff_pct"]  # type: ignore[index]
    for f in FUNDS:
        rows.append(f"<tr><td>{f}</td><td>{u[f]:.1f}%</td><td>{t[f]:.1f}%</td><td>{d[f]:+.1f}%</td></tr>")
    body = (
        f"<p>Target benchmark: <strong>{html.escape(str(comparison['target_l_fund']))}</strong> "
        f"(retirement year {comparison['retirement_year']}). "
        f"Equity tilt vs target: <strong>{comparison['equity_tilt_pct']:+.1f}%</strong>.</p>"
        "<table><thead><tr><th>Fund</th><th>Your Mix</th><th>L Fund Target</th><th>Diff</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return _wrap_html("Retirement Glide Path Viewer", body, study_id=study_id)


# Item 26: Agency Match Checker
def check_agency_match(
    pay_periods: Sequence[Mapping[str, object]],
    *,
    annual_elective_limit: float = 23_500.0,
) -> dict[str, Any]:
    """Verify FERS TSP agency matching (1% auto + 100% first 3% + 50% next 2%) each pay period."""
    if annual_elective_limit <= 0:
        raise ValueError("annual_elective_limit must be positive.")

    ytd_elective = 0.0
    total_match_captured = 0.0
    total_match_possible = 0.0
    missed_periods: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    front_loaded_missed = False

    for idx, pp in enumerate(pay_periods, start=1):
        basic_pay = float(pp.get("basic_pay", 0.0))
        if basic_pay <= 0:
            raise ValueError(f"Pay period {idx} basic_pay must be positive.")
        if "employee_dollars" in pp:
            planned_emp = float(pp["employee_dollars"])  # type: ignore[arg-type]
        else:
            planned_emp = basic_pay * (float(pp.get("employee_pct", 0.0)) / 100.0)
        if planned_emp < 0:
            raise ValueError(f"Pay period {idx} employee contribution cannot be negative.")

        exhausted_before = ytd_elective + 1e-9 >= annual_elective_limit
        headroom = max(0.0, annual_elective_limit - ytd_elective)
        actual_emp = min(planned_emp, headroom)
        capped = actual_emp + 1e-9 < planned_emp
        ytd_elective += actual_emp

        eff_pct = (actual_emp / basic_pay) * 100.0
        auto_1pct = basic_pay * 0.01
        tier1 = min(eff_pct, 3.0) * 0.01 * basic_pay
        tier2 = max(0.0, min(eff_pct - 3.0, 2.0)) * 0.005 * basic_pay
        match_earned = tier1 + tier2
        max_match = basic_pay * 0.04
        missed = max(0.0, max_match - match_earned)

        total_match_captured += match_earned
        total_match_possible += max_match

        row = {
            "pay_period": pp.get("period", idx),
            "basic_pay": round(basic_pay, 2),
            "employee_contribution": round(actual_emp, 2),
            "effective_employee_pct": round(eff_pct, 2),
            "agency_auto_1pct": round(auto_1pct, 2),
            "agency_match": round(match_earned, 2),
            "max_agency_match": round(max_match, 2),
            "missed_match": round(missed, 2),
            "capped_by_annual_limit": capped,
            "full_match_captured": missed < 0.01,
        }
        rows.append(row)
        if missed >= 0.01:
            missed_periods.append(row)
            if capped or exhausted_before:
                front_loaded_missed = True

    return {
        "pay_periods_checked": len(rows),
        "ytd_elective_deferral": round(ytd_elective, 2),
        "annual_elective_limit": round(annual_elective_limit, 2),
        "total_match_captured": round(total_match_captured, 2),
        "total_match_possible": round(total_match_possible, 2),
        "total_match_missed": round(max(0.0, total_match_possible - total_match_captured), 2),
        "full_match_all_periods": len(missed_periods) == 0,
        "front_loading_penalty_detected": front_loaded_missed,
        "missed_periods": missed_periods,
        "periods": rows,
    }


# Item 27: Weekly Signal Digest (Local File)
def write_weekly_signal_digest(
    output_path: Path,
    *,
    as_of: date | None = None,
    prices: pd.DataFrame | None = None,
    study_id: str = "weekly-digest",
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Write a local-only Friday/weekly Markdown signal digest file (never sent anywhere)."""
    df = _clean_prices(prices)
    if as_of is not None:
        df = df.loc[: pd.Timestamp(_parse_date(as_of))]
    if len(df) < 6:
        raise ValueError("Need at least 6 trading days to build a weekly signal digest.")

    end_ts = df.index[-1]
    start_ts = df.index[-6]
    wk_rets = {f: round(float(df[f].iloc[-1] / df[f].iloc[-6] - 1.0) * 100.0, 2) for f in FUNDS}
    expl = explain_signal_change(start_ts.date(), end_ts.date(), prices=df)
    ref_date = _parse_date(as_of) if as_of is not None else date.today()
    stale = list_stale_series(30, as_of=ref_date)
    ift_win = next_ift_window(_operational_ift_reference(as_of), cal=TSPCalendar(df.index))
    foot = report_footer(study_id, registry_path=registry_path, as_of=ref_date)

    lines = [
        f"# TSP Weekly Signal Digest - {end_ts.date().isoformat()}",
        "",
        f"Local-only summary covering {start_ts.date().isoformat()} -> {end_ts.date().isoformat()} (never sent anywhere).",
        "",
        "## 5-Session Fund Returns",
        "| Fund | 5-Session Return | Signal Delta | Top Driver |",
        "|---|---|---|---|",
    ]
    for f in FUNDS:
        fi = expl["funds"][f]
        lines.append(f"| {f} | {wk_rets[f]:+.2f}% | {fi['signal_delta']:+.4f} | {fi['top_driver']} |")
    lines.extend(
        [
            "",
            "## Next IFT Window",
            f"- Date: {ift_win['next_unrestricted_date']} (cutoff {ift_win['cutoff_et']})",
            f"- Note: {ift_win['reason']}",
            "",
            f"## Data Freshness ({len(stale)} stale series > 30d)",
        ]
    )
    if stale:
        for s in stale[:5]:
            lines.append(f"- {s['series']}: last {s['last_date']} ({s['age_days']}d old)")
    else:
        lines.append("- All checked snapshot series are within 30 days.")
    lines.extend(["", "---", foot["text"], ""])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "path": str(output_path),
        "local_only": True,
        "start_date": start_ts.date().isoformat(),
        "end_date": end_ts.date().isoformat(),
        "weekly_returns_pct": wk_rets,
        "reference_date": ref_date.isoformat(),
        "next_ift_date": ift_win["next_unrestricted_date"],
        "stale_count": len(stale),
        "trials": foot["trials"],
    }


# Item 28: Study Comparison Board
def compare_studies_board(
    study_a: Mapping[str, object],
    study_b: Mapping[str, object],
    *,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Compare two studies side-by-side with metrics and honest trial counts."""
    id_a = str(study_a.get("study_id", "study_a"))
    id_b = str(study_b.get("study_id", "study_b"))
    trials_a = int(study_a["trials"]) if "trials" in study_a else count_trials(id_a, registry_path=registry_path)
    trials_b = int(study_b["trials"]) if "trials" in study_b else count_trials(id_b, registry_path=registry_path)

    metric_keys = ("cagr", "sharpe", "max_drawdown", "turnover", "hit_rate")
    metrics_rows: list[dict[str, Any]] = []
    for k in metric_keys:
        va = study_a.get(k)
        vb = study_b.get(k)
        delta = round(float(vb) - float(va), 5) if va is not None and vb is not None else None
        metrics_rows.append({"metric": k, "study_a": va, "study_b": vb, "delta_b_minus_a": delta})

    warning = None
    if max(trials_a, trials_b) >= 3 * max(1, min(trials_a, trials_b)) and max(trials_a, trials_b) >= 10:
        warning = f"Multiple-testing caution: {id_a} ran {trials_a} trials vs {id_b} with {trials_b} trials."

    return {
        "study_a": {"study_id": id_a, "trials": trials_a},
        "study_b": {"study_id": id_b, "trials": trials_b},
        "metrics": metrics_rows,
        "multiple_testing_warning": warning,
        "not_advice": NOT_ADVICE,
    }


def render_study_comparison_html(board: Mapping[str, object]) -> str:
    sa = board["study_a"]  # type: ignore[index]
    sb = board["study_b"]  # type: ignore[index]
    trs = []
    for row in board["metrics"]:  # type: ignore[index]
        trs.append(
            f"<tr><td>{html.escape(str(row['metric']))}</td><td>{row['study_a']}</td>"
            f"<td>{row['study_b']}</td><td>{row['delta_b_minus_a']}</td></tr>"
        )
    warn_html = (
        f"<p><strong>Warning:</strong> {html.escape(str(board['multiple_testing_warning']))}</p>"
        if board.get("multiple_testing_warning")
        else ""
    )
    body = (
        warn_html
        + "<table><thead><tr><th>Metric</th>"
        + f"<th>{html.escape(str(sa['study_id']))} (trials: {sa['trials']})</th>"
        + f"<th>{html.escape(str(sb['study_id']))} (trials: {sb['trials']})</th>"
        + "<th>Delta (B - A)</th></tr></thead><tbody>"
        + "".join(trs)
        + "</tbody></table>"
    )
    return _wrap_html(
        f"Study Comparison: {sa['study_id']} vs {sb['study_id']}",
        body,
        study_id=f"{sa['study_id']}-vs-{sb['study_id']}",
        trials=int(sa["trials"]) + int(sb["trials"]),
    )


# Item 29: Seed Sweep Runner (CPU-only)
def run_seed_sweep(
    fund: str,
    seeds: Sequence[int] | int = 20,
    *,
    prices: pd.DataFrame | None = None,
    output_path: Path | None = None,
    study_id: str = "seed-sweep",
    window: int = 21,
    registry_path: Path | None = None,
    record_trials: bool = True,
) -> dict[str, Any]:
    """Run a deterministic CPU-only multi-seed stability sweep for a fund."""
    f = fund.upper().strip()
    if f not in FUNDS:
        raise ValueError(f"Unknown fund {fund!r}; expected one of {FUNDS}.")
    seed_list = list(range(seeds)) if isinstance(seeds, int) else [int(s) for s in seeds]
    if len(seed_list) < 2:
        raise ValueError("Seed sweep requires at least 2 seeds.")

    df = _clean_prices(prices)
    rets = df[f].pct_change(fill_method=None)
    f_m10 = df[f].pct_change(max(5, window // 2), fill_method=None)
    f_m21 = df[f].pct_change(window, fill_method=None)
    f_m63 = df[f].pct_change(window * 3, fill_method=None)
    f_vol = rets.rolling(window, min_periods=10).std().replace(0.0, np.nan).fillna(0.005)

    feats = pd.concat(
        [
            (f_m10 / (f_vol * math.sqrt(max(5, window // 2)))).rename("m10"),
            (f_m21 / (f_vol * math.sqrt(window))).rename("m21"),
            (f_m63 / (f_vol * math.sqrt(window * 3))).rename("m63"),
        ],
        axis=1,
    ).dropna()
    # Route every seed's after-close targets through the executable TSP simulator
    # (posting lag=1 session and 5 CFR 1601.32 2-unrestricted-IFT monthly limit).
    if len(feats) < 2:
        raise ValueError("Seed sweep needs at least two post-warmup feature rows to evaluate returns.")
    sub_prices = df.loc[feats.index, list(FUNDS)].copy()
    x_mat = feats.to_numpy(dtype=float)
    fund_idx = FUNDS.index(f)
    w_fund = one_hot(f)
    w_g = one_hot("G")
    sub_rets_f = sub_prices[f].pct_change(fill_method=None).to_numpy(dtype=float)[1:]
    sub_rets_g = sub_prices["G"].pct_change(fill_method=None).to_numpy(dtype=float)[1:]

    base_w = np.array([0.25, 0.45, 0.30], dtype=float)
    per_seed: list[dict[str, Any]] = []
    for s in seed_list:
        rng = np.random.default_rng(s)
        w = np.clip(base_w + rng.normal(0.0, 0.08, size=base_w.shape), 0.02, None)
        w = w / w.sum()
        sig = x_mat @ w
        targets = np.where((sig > 0)[:, None], w_fund, w_g)
        sim = simulate_targets(
            sub_prices.index,
            targets,
            lag=1,
            min_hold=0,
            enforce_ift=True,
            initial=w_g,
            prices=sub_prices,
        )
        strat = portfolio_returns(sub_prices, sim["weights"])
        g_base = portfolio_returns(sub_prices, np.tile(w_g, (len(sub_prices), 1)))
        # Sharpe versus the G baseline, matching backtest/metrics.py::sharpe_vs.
        sharpe = sharpe_vs(strat, g_base)
        held_fund = sim["weights"][1:, fund_idx] > 0.5
        hit = float(np.mean((sub_rets_f > sub_rets_g) == held_fund))
        seed_rec = {
            "seed": s,
            "sharpe": round(sharpe, 4),
            "hit_rate": round(hit, 4),
            "active_fraction": round(float(np.mean(held_fund)), 4),
            "n_transfers": int(sim["n_transfers"]),
            "max_monthly_unrestricted_used": max(sim["month_used"].values(), default=0),
        }
        per_seed.append(seed_rec)
        if record_trials:
            record_trial(
                study_id,
                variant=f"{f}-seed-{s}",
                metrics=seed_rec,
                registry_path=registry_path,
            )

    sharpes = np.array([r["sharpe"] for r in per_seed], dtype=float)
    result = {
        "study_id": study_id,
        "fund": f,
        "device": "cpu",
        "seed_count": len(seed_list),
        "sharpe_summary": {
            "min": round(float(np.min(sharpes)), 4),
            "median": round(float(np.median(sharpes)), 4),
            "max": round(float(np.max(sharpes)), 4),
            "std": round(float(np.std(sharpes)), 4),
            "iqr": round(float(np.percentile(sharpes, 75) - np.percentile(sharpes, 25)), 4),
        },
        "per_seed": per_seed,
        "not_advice": NOT_ADVICE,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# Item 30: Model Card Generator
def generate_model_card(
    study_id: str,
    output_path: Path | None = None,
    *,
    prices: pd.DataFrame | None = None,
    registry_path: Path | None = None,
    folds: Sequence[Mapping[str, object]] | None = None,
    limits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate a Markdown model card documenting data, date period, trials, leak checks, and limits."""
    df = _clean_prices(prices)
    trials = count_trials(study_id, registry_path=registry_path)
    leak = fold_leak_report(study_id, folds=folds, registry_path=registry_path)
    start_d = df.index[0].date().isoformat()
    end_d = df.index[-1].date().isoformat()

    default_limits = [
        "Bundled macro series are latest revisions, not first-print vintages unless ALFRED cache is supplied.",
        "Event studies have small sample sizes; each historical regime is unique.",
        "Interfund transfers follow 5 CFR 1601.32 posting-date rules (2 unrestricted/month, noon ET cutoff).",
        NOT_ADVICE,
    ]
    all_limits = list(limits) if limits is not None else default_limits

    md_lines = [
        f"# Model Card: {study_id}",
        "",
        "## Data & Coverage",
        f"- **Funds**: {', '.join(FUNDS)}",
        f"- **Period**: {start_d} to {end_d} ({len(df)} trading sessions)",
        "- **Snapshot mode**: Offline Tier-A bundled CSV snapshot",
        "",
        "## Honest Trial Count & Leakage Verification",
        f"- **Variants tried**: {trials}",
        f"- **Fold leakage gate**: {str(leak.get('status', 'unverified')).upper()} ({leak['fold_count']} folds, purge={leak['purge']}, embargo={leak['embargo']})",
        "",
        "## Limitations & Disclosures",
    ]
    for lim in all_limits:
        md_lines.append(f"- {lim}")
    md_text = "\n".join(md_lines) + "\n"

    written_path: str | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(md_text, encoding="utf-8")
        written_path = str(output_path)

    return {
        "study_id": study_id,
        "period_start": start_d,
        "period_end": end_d,
        "sessions": len(df),
        "trials": trials,
        "leak_passed": leak["passed"],
        "leak_status": leak.get("status", "unverified"),
        "limits": all_limits,
        "path": written_path,
        "markdown": md_text,
    }
