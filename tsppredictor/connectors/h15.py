"""Federal Reserve H.15 via the Board's Data Download Program (DDP).

``tsp update --h15`` downloads the official CSV package for the series the
macro rules cite and writes a normalized copy to ``data/cache/h15_ddp.csv``.
The bundled snapshot stays the default input; the DDP pull is opt-in.
"""

from __future__ import annotations

import io

import pandas as pd

from tsppredictor.paths import cache_dir

DDP_URL = "https://www.federalreserve.gov/datadownload/Output.aspx"
# Treasury constant-maturity package (verified 2026-11-22: returns RIFLGFCM01..RIFLGFCY30).
PACKAGE = "bf17364827e38702b42a58cf8eaa3f78"
SERIES = {
    "RIFLGFCM03_N.B": "ust_3m",
    "RIFLGFCY02_N.B": "ust_2y",
    "RIFLGFCY10_N.B": "ust_10y",
}


def ddp_params(start: str = "", end: str = "", lastobs: str = "") -> dict:
    return {"rel": "H15", "series": PACKAGE, "lastobs": lastobs, "from": start, "to": end,
            "filetype": "csv", "label": "include", "layout": "seriescolumn"}


def parse_ddp_csv(text: str) -> pd.DataFrame:
    """Parse a DDP 'seriescolumn' CSV: descriptor rows, then a 'Time Period' header of series codes."""
    lines = text.splitlines()
    header_row = next(i for i, line in enumerate(lines) if line.lstrip('"').startswith("Time Period"))
    frame = pd.read_csv(io.StringIO("\n".join(lines[header_row:])), na_values=["ND", "NC", "NA"])
    frame = frame.rename(columns={frame.columns[0]: "date", **SERIES})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in frame.columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["date"]).reset_index(drop=True)


def fetch(session=None, timeout: float = 60.0) -> dict:
    import requests

    http = session or requests
    response = http.get(DDP_URL, params=ddp_params(), timeout=timeout,
                        headers={"User-Agent": "Mozilla/5.0 (TSP Predictor; educational)"})
    response.raise_for_status()
    frame = parse_ddp_csv(response.text)
    path = cache_dir() / "h15_ddp.csv"
    frame.to_csv(path, index=False)
    return {"rows": len(frame), "path": str(path), "columns": list(frame.columns)}

def check_yield_curve_interpolation(
    frame: pd.DataFrame,
    tenors: tuple[str, ...] = ("ust_3m", "ust_2y", "ust_10y"),
) -> dict:
    """Explicitly flag missing Treasury tenors instead of silently forward-filling across holidays."""
    df = frame.copy()
    if "date" in df.columns:
        dates = pd.Series(pd.to_datetime(df["date"], errors="coerce")).reset_index(drop=True)
    else:
        dates = pd.Series(pd.to_datetime(df.index, errors="coerce")).reset_index(drop=True)
    present_tenors = [t for t in tenors if t in df.columns]
    missing_columns = [t for t in tenors if t not in df.columns]
    flagged_rows = []
    missing_counts: dict[str, int] = {}
    for tenor in present_tenors:
        vals = pd.to_numeric(df[tenor], errors="coerce")
        missing_counts[tenor] = int(vals.isna().sum())
    if present_tenors:
        numeric = df[present_tenors].apply(pd.to_numeric, errors="coerce")
        for pos, (_, row) in enumerate(numeric.iterrows()):
            missing = [t for t in present_tenors if pd.isna(row[t])]
            if missing:
                dt = dates.iloc[pos]
                flagged_rows.append({
                    "date": dt.date().isoformat() if pd.notna(dt) else str(pos),
                    "missing_tenors": missing,
                    "partial_curve": len(missing) < len(present_tenors),
                })
    return {
        "clean": len(missing_columns) == 0 and len(flagged_rows) == 0,
        "checked_tenors": present_tenors,
        "missing_columns": missing_columns,
        "missing_counts": missing_counts,
        "flagged_row_count": len(flagged_rows),
        "partial_curve_count": sum(1 for r in flagged_rows if r["partial_curve"]),
        "flagged_rows": flagged_rows[:50],
        "policy": "explicit_flag_no_silent_ffill",
    }
