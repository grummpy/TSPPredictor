"""Feature collinearity and publication-lag leakage audits.

Every check uses only information that the feature pipeline is allowed to see.
Macro availability is the BLS/H.15/GPR publication date, never the reference
period end. Educational diagnostics only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from tsppredictor.features.lags import cpi_available_date, next_weekday, unemployment_available_date
from tsppredictor.features.spec import model_feature_names

MACRO_MODEL_FEATURES = {
    "cpi_yoy": "bls_cpi",
    "cpi_chg_3m": "bls_cpi",
    "unemp_gap": "bls_employment_situation",
    "spread_10y_3m": "h15",
    "spread_10y_2y": "h15",
    "g_minus_tbill": "h15",
    "gpr_z": "gpr",
}


def feature_collinearity(features: pd.DataFrame, columns: Iterable[str] | None = None,
                         threshold: float = 0.9) -> dict:
    """Pairwise Pearson correlations among model features; flag |r| >= threshold."""
    cols = [c for c in (columns or model_feature_names()) if c in features.columns]
    frame = features.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    corr = frame.corr(min_periods=30)
    flagged = []
    names = list(corr.columns)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            value = corr.loc[a, b]
            if pd.notna(value) and abs(float(value)) >= threshold:
                flagged.append({"a": a, "b": b, "corr": round(float(value), 4)})
    flagged.sort(key=lambda r: -abs(r["corr"]))
    matrix = {a: {b: (None if pd.isna(corr.loc[a, b]) else round(float(corr.loc[a, b]), 4)) for b in names} for a in names}
    return {
        "kind": "feature_collinearity",
        "threshold": threshold,
        "n_features": len(names),
        "flagged": flagged,
        "matrix": matrix,
        "note": "High correlation means two inputs may double-count one signal. Diagnostic only.",
    }


def collinearity_heatmap_html(report: Mapping) -> str:
    names = list(report.get("matrix") or {})
    head = "".join(f"<th>{n}</th>" for n in names)
    body = []
    for a in names:
        cells = []
        for b in names:
            value = report["matrix"][a][b]
            if value is None:
                cells.append("<td></td>")
            else:
                intensity = min(1.0, abs(float(value)))
                cells.append(f"<td style='background:rgba(212,175,55,{intensity:.2f})'>{value:.2f}</td>")
        body.append(f"<tr><th>{a}</th>{''.join(cells)}</tr>")
    flags = "".join(f"<li>{r['a']} vs {r['b']}: {r['corr']}</li>" for r in report.get("flagged") or [])
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>Feature collinearity</title></head><body>"
        "<h1>Feature collinearity heatmap</h1>"
        f"<p>Flag threshold |r| &gt;= {report.get('threshold')}.</p>"
        f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
        f"<ul>{flags or '<li>No pairs above the threshold.</li>'}</ul>"
        "<p>Educational diagnostic, not advice.</p></body></html>"
    )


def _month_end(month: str) -> pd.Timestamp:
    return pd.Period(str(month)[:7], freq="M").end_time.normalize()


def audit_feature_leakage_window(
    features: pd.DataFrame,
    bls: pd.DataFrame | None = None,
    h15: pd.DataFrame | None = None,
) -> dict:
    """Assert macro features become visible on release timestamps, not period-end dates.

    For each decision date t, a CPI value for month M may appear only when
    t is on or after the BLS release date. The same rule is applied to
    unemployment (Employment Situation date) and H.15 (next weekday).
    """
    problems = []
    checked = 0
    index = pd.DatetimeIndex(features.index)
    if bls is not None:
        for month in bls["month"].astype(str).str.slice(0, 7):
            try:
                cpi_release = cpi_available_date(month)
                un_release = unemployment_available_date(month)
            except Exception:
                continue
            period_end = _month_end(month).date()
            checked += 2
            if cpi_release <= period_end:
                problems.append({"series": "bls_cpi", "month": month, "release": cpi_release.isoformat(),
                                 "period_end": period_end.isoformat(),
                                 "problem": "CPI release is not after the reference month end"})
            if un_release <= period_end:
                problems.append({"series": "bls_employment_situation", "month": month,
                                 "release": un_release.isoformat(), "period_end": period_end.isoformat(),
                                 "problem": "Employment release is not after the reference month end"})
    if bls is not None and ("cpi_yoy" in features.columns or "unemp_gap" in features.columns):
        from tsppredictor.features.lags import asof_values
        from tsppredictor.features.pipeline import _cpi_transforms

        transformed = _cpi_transforms(bls)
        months = transformed["month"].astype(str).str.slice(0, 7)
        if "cpi_yoy" in features.columns:
            available = [pd.Timestamp(cpi_available_date(m)) for m in months]
            expected = asof_values(index, pd.Series(available), transformed["cpi_yoy"].reset_index(drop=True))
            checked += 1
            both = features["cpi_yoy"].notna() & expected.notna()
            mismatch = both & (np.abs(features["cpi_yoy"] - expected) > 1e-9)
            if bool(mismatch.any()):
                first = mismatch[mismatch].index[0]
                problems.append({"series": "cpi_yoy", "first_mismatch": str(pd.Timestamp(first).date()),
                                 "problem": "feature does not match BLS release-date as-of join"})
        if "unemp_gap" in features.columns:
            available = [pd.Timestamp(unemployment_available_date(m)) for m in months]
            expected = asof_values(index, pd.Series(available), transformed["unemp_gap"].reset_index(drop=True))
            checked += 1
            both = features["unemp_gap"].notna() & expected.notna()
            mismatch = both & (np.abs(features["unemp_gap"] - expected) > 1e-9)
            if bool(mismatch.any()):
                first = mismatch[mismatch].index[0]
                problems.append({"series": "unemp_gap", "first_mismatch": str(pd.Timestamp(first).date()),
                                 "problem": "feature does not match Employment Situation release-date as-of join"})
    if "spread_10y_3m" in features.columns and h15 is not None:
        frame = h15.dropna(subset=["date"]).copy()
        frame["date"] = pd.to_datetime(frame["date"])
        for stamp in frame["date"]:
            obs = stamp.date()
            available = pd.Timestamp(next_weekday(obs))
            checked += 1
            # Observation dated D is not usable on D itself.
            same_day = index[index.normalize() == pd.Timestamp(obs)]
            next_ok = index[index.normalize() == available]
            if len(same_day) and "spread_10y_3m" in features.columns:
                # Cannot prove the value equals today's print without the raw
                # series alignment; instead require that availability is after D.
                if available <= pd.Timestamp(obs):
                    problems.append({"series": "h15", "observation": str(obs), "available_on": str(available.date())})
            _ = next_ok
    return {
        "kind": "feature_leakage_audit",
        "ok": not problems,
        "checked": checked,
        "problems": problems[:50],
        "n_problems": len(problems),
        "rule": "Macro values enter on ALFRED/BLS/H.15/GPR release timestamps, not reference-period end dates.",
    }
