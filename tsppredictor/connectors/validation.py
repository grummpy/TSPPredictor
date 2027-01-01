"""Validation reports for the bundled price CSVs (Pointblank when installed).

The native checks always run; when the optional ``pointblank`` package is
installed the same rules are also expressed as a Pointblank validation so its
HTML report can be produced.
"""

from __future__ import annotations

import pandas as pd

FUNDS = ("G", "F", "C", "S", "I")


def validate_prices(prices: pd.DataFrame) -> dict:
    """Native checks: sorted unique dates, positive finite prices, no >50% one-day jumps."""
    frame = prices.copy()
    if "Date" in frame.columns:
        frame = frame.set_index(pd.to_datetime(frame["Date"])).drop(columns=["Date"])
    checks = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    index = pd.DatetimeIndex(frame.index)
    add("dates_sorted", index.is_monotonic_increasing)
    add("dates_unique", not index.has_duplicates, f"{int(index.duplicated().sum())} duplicate dates")
    for fund in FUNDS:
        if fund not in frame.columns:
            add(f"{fund}_present", False, "column missing")
            continue
        column = pd.to_numeric(frame[fund], errors="coerce")
        present = column.dropna()
        add(f"{fund}_positive", bool((present > 0).all()), f"{int((present <= 0).sum())} non-positive")
        jumps = present.pct_change().abs()
        big = jumps[jumps > 0.5]
        add(f"{fund}_no_extreme_jumps", big.empty, ", ".join(str(d.date()) for d in big.index[:5]))
    return {"kind": "price_validation", "rows": int(len(frame)), "passed": all(c["passed"] for c in checks),
            "checks": checks, "pointblank": pointblank_report(frame)}


def pointblank_report(frame: pd.DataFrame) -> dict:
    try:
        import pointblank as pb
    except ImportError:
        return {"available": False}
    data = frame.reset_index().rename(columns={frame.index.name or "index": "Date"})
    validation = pb.Validate(data=data, label="TSP daily share prices")
    for fund in FUNDS:
        if fund in data.columns:
            validation = validation.col_vals_gt(columns=fund, value=0, na_pass=True)
    validation = validation.interrogate()
    return {"available": True, "all_passed": bool(validation.all_passed())}

def check_data_frame_continuity(
    df: pd.DataFrame,
    price_columns: tuple[str, ...] | None = None,
    max_business_day_gap: int = 4,
) -> dict:
    """Catch duplicate dates, zero/non-positive prices, or missing business days before model fit."""
    frame = df.copy()
    if "Date" in frame.columns:
        dates = pd.to_datetime(frame["Date"], errors="coerce")
        frame = frame.drop(columns=["Date"])
    elif "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.drop(columns=["date"])
    else:
        dates = pd.to_datetime(frame.index, errors="coerce")
    invalid_dates = int(dates.isna().sum())
    valid_dates = pd.DatetimeIndex(dates.dropna())
    duplicate_dates = [d.date().isoformat() for d in valid_dates[valid_dates.duplicated()].unique()]
    sorted_dates = valid_dates.unique().sort_values()
    missing_business_days = []
    if len(sorted_dates) >= 2:
        for i in range(1, len(sorted_dates)):
            prev_d = sorted_dates[i - 1]
            curr_d = sorted_dates[i]
            bdays = len(pd.bdate_range(prev_d, curr_d)) - 2
            if bdays > max_business_day_gap:
                missing_business_days.append({
                    "after": prev_d.date().isoformat(),
                    "before": curr_d.date().isoformat(),
                    "missing_business_days": int(bdays),
                })
    cols = list(price_columns) if price_columns else [
        c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) or c in FUNDS
    ]
    zero_or_neg: dict[str, int] = {}
    for col in cols:
        if col not in frame.columns:
            continue
        vals = pd.to_numeric(frame[col], errors="coerce")
        bad = int((vals <= 0).sum())
        if bad > 0:
            zero_or_neg[col] = bad
    passed = (
        invalid_dates == 0
        and len(duplicate_dates) == 0
        and len(zero_or_neg) == 0
        and len(missing_business_days) == 0
    )
    return {
        "passed": passed,
        "rows": int(len(df)),
        "invalid_date_count": invalid_dates,
        "duplicate_dates": duplicate_dates,
        "zero_or_negative_prices": zero_or_neg,
        "missing_business_day_gaps": missing_business_days,
        "max_business_day_gap": max_business_day_gap,
    }
