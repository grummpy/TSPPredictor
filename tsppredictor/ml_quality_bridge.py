"""Parent-child bridge reusing grummpy/ml-quality-workbench's pre-train gate.

When mlqual (from grummpy/ml-quality-workbench) is installed or discoverable via
ML_QUALITY_WORKBENCH_SRC or a sibling checkout, all leak, split, as-of join,
unit-drift, freshness, small-sample, calibration, and model-card checks delegate
directly to mlqual.pipeline.run_pretrain_gate. When mlqual is not present in an
isolated environment, a minimal local compatibility layer preserves the same
contract and explicitly marks backend="fallback".
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _discover_mlqual() -> tuple[Any, Any] | None:
    """Import run_pretrain_gate and GateConfig from ml-quality-workbench."""
    try:
        from mlqual.core.config import GateConfig
        from mlqual.pipeline import run_pretrain_gate

        return run_pretrain_gate, GateConfig
    except ImportError:
        pass

    candidates: list[Path] = []
    env_src = os.environ.get("ML_QUALITY_WORKBENCH_SRC")
    if env_src:
        candidates.append(Path(env_src))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            repo_root.parent / "ml-quality-workbench" / "src",
            Path("/workspace/ml-quality-workbench/src"),
        ]
    )
    for src in candidates:
        if (src / "mlqual" / "pipeline.py").is_file():
            src_str = str(src)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
            try:
                from mlqual.core.config import GateConfig
                from mlqual.pipeline import run_pretrain_gate

                return run_pretrain_gate, GateConfig
            except ImportError:
                continue
    return None


def mlqual_available() -> bool:
    """Return True when grummpy/ml-quality-workbench is importable."""
    return _discover_mlqual() is not None


def run_tsp_pretrain_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    model_name: str = "tsp-predictor",
    feature_cols: list[str] | None = None,
    decision_time_col: str = "decision_date",
    feature_time_col: str = "feature_date",
    label_col: str = "label",
    prob_col: str = "prob",
    group_col: str | None = None,
    reference_date: str = "2027-01-01",
    last_obs_date: str | None = None,
    freshness_sla_days: int = 5,
    min_sample_n: int = 30,
    max_ece: float = 0.10,
    leak_threshold: float = 0.95,
) -> dict[str, Any]:
    """Run the unified pre-train gate, delegating to ml-quality-workbench when available."""
    found = _discover_mlqual()
    if found is not None:
        run_pretrain_gate, GateConfig = found
        cfg = GateConfig(
            model_name=model_name,
            decision_time_col=decision_time_col,
            feature_time_col=feature_time_col,
            label_col=label_col,
            prob_col=prob_col,
            group_col=group_col,
            feature_cols=feature_cols,
            reference_date=reference_date,
            freshness_sla_days=freshness_sla_days,
            min_sample_n=min_sample_n,
            max_ece=max_ece,
            leak_threshold=leak_threshold,
        )
        result = run_pretrain_gate(train_df, test_df, cfg, last_obs_date=last_obs_date)
        result["backend"] = "ml-quality-workbench"
        return result

    return _fallback_pretrain_gate(
        train_df,
        test_df,
        model_name=model_name,
        feature_cols=feature_cols,
        decision_time_col=decision_time_col,
        feature_time_col=feature_time_col,
        label_col=label_col,
        prob_col=prob_col,
        group_col=group_col,
        reference_date=reference_date,
        last_obs_date=last_obs_date,
        freshness_sla_days=freshness_sla_days,
        min_sample_n=min_sample_n,
        max_ece=max_ece,
        leak_threshold=leak_threshold,
    )


def _fallback_pretrain_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    model_name: str,
    feature_cols: list[str] | None,
    decision_time_col: str,
    feature_time_col: str,
    label_col: str,
    prob_col: str,
    group_col: str | None,
    reference_date: str,
    last_obs_date: str | None,
    freshness_sla_days: int,
    min_sample_n: int,
    max_ece: float,
    leak_threshold: float,
) -> dict[str, Any]:
    """Offline compatibility fallback when ml-quality-workbench is not installed."""
    cols = feature_cols or [
        c
        for c in train_df.columns
        if c not in (decision_time_col, feature_time_col, label_col, prob_col)
        and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    checks: list[dict[str, Any]] = []
    blockers = 0
    warnings = 0

    def record(module: str, status: str, metric: str, detail: str, raw: Any = None) -> None:
        nonlocal blockers, warnings
        if status == "FAIL":
            blockers += 1
        elif status == "WARN":
            warnings += 1
        checks.append({"module": module, "status": status, "metric": metric, "detail": detail, "raw": raw})

    if decision_time_col in train_df.columns and feature_time_col in train_df.columns:
        combined = pd.concat(
            [train_df[[decision_time_col, feature_time_col]], test_df[[decision_time_col, feature_time_col]]],
            ignore_index=True,
        )
        d_ts = pd.to_datetime(combined[decision_time_col])
        f_ts = pd.to_datetime(combined[feature_time_col])
        bad = int((f_ts > d_ts).sum())
        missing_ts = int((d_ts.isna() | f_ts.isna()).sum())
        bad += missing_ts
        record(
            "asofjoinguard",
            "PASS" if bad == 0 else "FAIL",
            f"violations={bad}, missing_timestamps={missing_ts}",
            "All feature timestamps precede decision timestamps" if bad == 0 else f"Found {bad} future join(s)",
            {"ok": bad == 0, "violations": bad},
        )

    if cols or group_col:
        exact_dup = 0
        if decision_time_col in train_df.columns and decision_time_col in test_df.columns:
            # Observation identity: the same decision session appearing in both splits.
            # Equal feature values on different sessions (e.g. discrete indicators) are not leakage.
            train_ids = set(pd.to_datetime(train_df[decision_time_col]).dropna())
            test_ids = set(pd.to_datetime(test_df[decision_time_col]).dropna())
            exact_dup = len(train_ids & test_ids)
        elif cols:
            train_keys = set(map(tuple, train_df[cols].round(8).to_numpy()))
            test_keys = set(map(tuple, test_df[cols].round(8).to_numpy()))
            exact_dup = len(train_keys & test_keys)
        group_overlap = 0
        if group_col and group_col in train_df.columns and group_col in test_df.columns:
            group_overlap = len(set(train_df[group_col].dropna()) & set(test_df[group_col].dropna()))
        split_bad = exact_dup > 0 or group_overlap > 0
        record(
            "splitcheck",
            "FAIL" if split_bad else "PASS",
            f"exact_dup={exact_dup}, group_overlap={group_overlap}",
            "Clean train/test split"
            if not split_bad
            else f"Train/test leakage detected (exact={exact_dup}, group_overlap={group_overlap})",
            {"exact_duplicates": exact_dup, "group_overlap": group_overlap},
        )

    if label_col in train_df.columns and cols:
        y_num = pd.to_numeric(train_df[label_col], errors="coerce")
        flagged = []
        for col in cols:
            x_num = pd.to_numeric(train_df[col], errors="coerce")
            valid = x_num.notna() & y_num.notna()
            if valid.sum() >= 3 and x_num[valid].std() > 0 and y_num[valid].std() > 0:
                corr = abs(float(np.corrcoef(x_num[valid], y_num[valid])[0, 1]))
                if corr >= leak_threshold:
                    flagged.append({"feature": col, "corr": corr})
        record(
            "leaksniff",
            "FAIL" if flagged else "PASS",
            f"flagged={len(flagged)}",
            "No single-feature target leakage detected" if not flagged else f"Flagged {[f['feature'] for f in flagged]}",
            {"flagged_count": len(flagged), "flagged": flagged},
        )

    if last_obs_date:
        age = (pd.Timestamp(reference_date) - pd.Timestamp(last_obs_date)).days
        stale = age > freshness_sla_days
        record(
            "freshness",
            "FAIL" if stale else "PASS",
            f"age_days={age}",
            f"Dataset fresh (age={age}d)" if not stale else f"Dataset stale (age={age}d > {freshness_sla_days}d)",
            {"days_behind": age, "status": "stale" if stale else "fresh"},
        )

    n_test = len(test_df)
    h_status = "PASS" if n_test >= min_sample_n else ("WARN" if n_test >= 10 else "FAIL")
    record("samplelabels", h_status, f"n={n_test}", f"Test sample size n={n_test}", {"n": n_test})

    if prob_col in test_df.columns and label_col in test_df.columns and n_test > 0:
        p_raw = pd.to_numeric(test_df[prob_col], errors="coerce").to_numpy(dtype=float)
        y_raw = pd.to_numeric(test_df[label_col], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(p_raw) & np.isfinite(y_raw)
        missing_count = int((~valid_mask).sum())
        if missing_count > 0 or int(valid_mask.sum()) == 0:
            record(
                "calibrationcard",
                "FAIL",
                f"missing={missing_count}",
                f"Calibration failed: {missing_count} non-finite probability/label observation(s)",
                {"missing_count": missing_count, "ece": None, "brier": None},
            )
        elif np.any((p_raw < 0.0) | (p_raw > 1.0)):
            out_of_range = int(np.sum((p_raw < 0.0) | (p_raw > 1.0)))
            record(
                "calibrationcard",
                "FAIL",
                f"out_of_range={out_of_range}",
                f"Calibration failed: {out_of_range} probability value(s) outside [0, 1]",
                {"out_of_range_count": out_of_range, "ece": None, "brier": None},
            )
        else:
            p = np.clip(p_raw[valid_mask], 1e-6, 1 - 1e-6)
            y = y_raw[valid_mask]
            n_valid = len(y)
            brier_val = float(np.mean((p - y) ** 2))
            bins = np.linspace(0.0, 1.0, 11)
            ece = 0.0
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
                if mask.any():
                    ece += (mask.sum() / n_valid) * abs(float(p[mask].mean()) - float(y[mask].mean()))
            record(
                "calibrationcard",
                "PASS" if ece <= max_ece else "FAIL",
                f"ECE={ece:.4f}, Brier={brier_val:.4f}",
                f"Calibration ECE={ece:.4f}",
                {"ece": ece, "brier": brier_val},
            )

    verdict = "BLOCK" if blockers > 0 else ("WARN" if warnings > 0 else "PASS")
    score = max(0, 100 - blockers * 25 - warnings * 10)
    card = f"# Model Card: {model_name}\n\n- Date: {reference_date}\n- Verdict: {verdict}\n- Score: {score}/100\n"
    return {
        "tool": "MLQualityWorkbench",
        "backend": "fallback",
        "model_name": model_name,
        "verdict": verdict,
        "summary": {
            "quality_score": score,
            "checks_total": len(checks),
            "checks_passed": sum(1 for c in checks if c["status"] == "PASS"),
            "blockers": blockers,
            "warnings": warnings,
        },
        "checks": checks,
        "model_card_md": card,
    }
