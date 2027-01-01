"""Tests for the Jan 1, 2027 TSP Predictor Idea Pack (40 items) and ml-quality-workbench integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsppredictor import jan01_pack as j
from tsppredictor.connectors import jan01 as conn
from tsppredictor.ml_quality_bridge import mlqual_available, run_tsp_pretrain_gate


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=600)
    data = {}
    drifts = {"G": 0.00012, "F": 0.00015, "C": 0.00045, "S": 0.00050, "I": 0.00035}
    vols = {"G": 0.0001, "F": 0.0035, "C": 0.0110, "S": 0.0135, "I": 0.0105}
    for fund in ("G", "F", "C", "S", "I"):
        rets = rng.normal(drifts[fund], vols[fund], size=len(dates))
        data[fund] = 10.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_cpi(sample_prices: pd.DataFrame) -> pd.DataFrame:
    months = pd.date_range("2019-12-15", "2023-06-15", freq="MS") + pd.Timedelta(days=12)
    vals = 250.0 * (1.0 + 0.0025) ** np.arange(len(months))
    return pd.DataFrame({"available_date": months, "cpi": vals})


@pytest.fixture
def sample_ml_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    n_tr, n_te = 80, 40
    tr_dates = pd.bdate_range("2026-01-02", periods=n_tr)
    te_dates = pd.bdate_range("2026-06-01", periods=n_te)
    tr = pd.DataFrame(
        {
            "decision_date": [str(d.date()) for d in tr_dates],
            "feature_date": [str((d - pd.Timedelta(days=1)).date()) for d in tr_dates],
            "c_mom_21": rng.normal(0.01, 0.03, size=n_tr),
            "c_rv20": rng.uniform(0.08, 0.25, size=n_tr),
            "label": rng.integers(0, 2, size=n_tr),
        }
    )
    p_te = np.full(n_te, 0.5, dtype=float)
    y_te = np.array([i % 2 for i in range(n_te)], dtype=int)
    te = pd.DataFrame(
        {
            "decision_date": [str(d.date()) for d in te_dates],
            "feature_date": [str((d - pd.Timedelta(days=1)).date()) for d in te_dates],
            "c_mom_21": rng.normal(0.01, 0.03, size=n_te),
            "c_rv20": rng.uniform(0.08, 0.25, size=n_te),
            "label": y_te,
            "prob": p_te,
        }
    )
    return tr, te


# --- Parent-Child ml-quality-workbench integration ---


def test_ml_quality_workbench_bridge_passes_clean_split(sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, te = sample_ml_split
    res = run_tsp_pretrain_gate(
        tr,
        te,
        model_name="tsp-jan01-test",
        feature_cols=["c_mom_21", "c_rv20"],
        reference_date="2026-07-28",
        last_obs_date="2026-07-27",
    )
    assert res["tool"] == "MLQualityWorkbench"
    assert res["verdict"] in ("PASS", "WARN")
    assert "model_card_md" in res
    if mlqual_available():
        assert res["backend"] == "ml-quality-workbench"


def test_ml_quality_workbench_bridge_blocks_future_join(sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, te = sample_ml_split
    bad_te = te.copy()
    bad_te.loc[0, "feature_date"] = "2026-12-31"
    res = run_tsp_pretrain_gate(tr, bad_te, feature_cols=["c_mom_21", "c_rv20"])
    assert res["verdict"] == "BLOCK"
    asof = [c for c in res["checks"] if c["module"] == "asofjoinguard"][0]
    assert asof["status"] == "FAIL"


# --- 10 TSP Functions ---


def test_fn1_compute_weight_drift(sample_prices: pd.DataFrame) -> None:
    drifted = j.compute_weight_drift({"G": 0.5, "C": 0.5}, sample_prices.iloc[:50])
    assert list(drifted.columns) == ["G", "F", "C", "S", "I"]
    assert np.allclose(drifted.sum(axis=1), 1.0)
    assert not np.allclose(drifted["C"].iloc[-1], 0.5)


def test_fn2_compare_starting_year_cohorts(sample_prices: pd.DataFrame) -> None:
    res = j.compare_starting_year_cohorts(lambda df: np.tile([0.2, 0.0, 0.8, 0.0, 0.0], (len(df), 1)), sample_prices)
    assert res["count"] >= 2
    assert res["best_cohort"]["cagr"] >= res["worst_cohort"]["cagr"]


def test_fn3_estimate_inflation_adjusted_balance_no_lookahead(
    sample_prices: pd.DataFrame, sample_cpi: pd.DataFrame
) -> None:
    adj = j.estimate_inflation_adjusted_balance(sample_prices["C"].iloc[:120], sample_cpi)
    assert "real_balance" in adj.columns
    assert adj["real_balance"].iloc[-1] < adj["nominal"].iloc[-1]
    # Mutating future CPI after series end must not change earlier real balances
    future_cpi = sample_cpi.copy()
    future_cpi.loc[future_cpi["available_date"] > sample_prices.index[119], "cpi"] *= 10.0
    adj2 = j.estimate_inflation_adjusted_balance(sample_prices["C"].iloc[:120], future_cpi)
    assert np.allclose(adj["real_balance"], adj2["real_balance"], equal_nan=True)


def test_fn4_measure_model_disagreement() -> None:
    agree = {
        "logreg": np.array([[0.1, 0.1, 0.6, 0.1, 0.1], [0.7, 0.1, 0.1, 0.05, 0.05]]),
        "gbm": np.array([[0.1, 0.1, 0.6, 0.1, 0.1], [0.1, 0.1, 0.6, 0.1, 0.1]]),
        "rules": np.array([[0.1, 0.1, 0.6, 0.1, 0.1], [0.1, 0.1, 0.6, 0.1, 0.1]]),
    }
    res = j.measure_model_disagreement(agree)
    assert res["unanimous_rate"] == pytest.approx(0.5)
    assert res["high_disagreement_indices"] == [1]
    assert res["jsd_per_session"][1] > res["jsd_per_session"][0]


def test_fn5_compute_return_seasonality_null(sample_prices: pd.DataFrame) -> None:
    res = j.compute_return_seasonality_null(sample_prices, permutations=80, fund="C", seed=1)
    assert len(res["months"]) == 12
    for m in res["months"]:
        assert 0.0 < m["two_sided_p"] <= 1.0
        assert m["null_p05"] <= m["null_p95"]


def test_fn6_identify_drawdown_underwater_periods() -> None:
    dates = pd.bdate_range("2025-01-02", periods=9)
    eq = pd.Series([1.0, 1.1, 1.0, 0.9, 1.15, 1.10, 1.05, 1.08, 1.09], index=dates)
    eps = j.identify_drawdown_underwater_periods(eq)
    assert len(eps) == 2
    assert eps[0]["recovery"] == str(dates[4].date())
    assert eps[0]["depth"] == pytest.approx(0.9 / 1.1 - 1.0)
    assert eps[1]["recovery"] is None


def test_fn7_validate_share_price_monotonic_dates(sample_prices: pd.DataFrame) -> None:
    ok = j.validate_share_price_monotonic_dates(
        sample_prices.iloc[:60], as_of=str(sample_prices.index[59].date())
    )
    assert ok["valid"] is True
    bad = sample_prices.iloc[:20].copy()
    bad.iloc[5, 0] = -1.0
    bad = pd.concat([bad, bad.iloc[[0]]])
    res_bad = j.validate_share_price_monotonic_dates(bad)
    assert res_bad["valid"] is False
    assert len(res_bad["duplicates"]) == 1
    assert res_bad["nonpositive"]["G"] == 1


def test_fn8_attribute_return_by_holding(sample_prices: pd.DataFrame) -> None:
    sub = sample_prices.iloc[:80]
    hist = [
        {"posting_date": str(sub.index[0].date()), "weights": {"G": 0.4, "C": 0.6}},
        {"posting_date": str(sub.index[40].date()), "weights": {"F": 0.5, "S": 0.5}},
    ]
    res = j.attribute_return_by_holding(hist, sub)
    assert sum(res["by_fund"].values()) == pytest.approx(res["total_return"], abs=1e-9)
    assert len(res["intervals"]) == 2


def test_fn9_bootstrap_paired_strategy_difference(sample_prices: pd.DataFrame) -> None:
    rc = sample_prices["C"].pct_change().dropna().to_numpy()
    rg = sample_prices["G"].pct_change().dropna().to_numpy()
    res = j.bootstrap_paired_strategy_difference(rc, rg, block_size=21, n_boot=200, seed=3)
    assert res["ci95"][0] <= res["ci90"][0] <= res["ci90"][1] <= res["ci95"][1]
    assert 0.0 <= res["prob_a_gt_b"] <= 1.0


def test_fn10_export_hud_reconciliation_packet() -> None:
    pkt = j.export_hud_reconciliation_packet("run-jan01", model_summary={"cagr": 0.09})
    assert pkt["read_only"] is True
    assert pkt["schema_version"] == "tsp-hud-reconcile-v1"
    assert len(pkt["packet_sha256_16"]) == 16


# --- 10 TSP Improvements ---


def test_imp1_drift_path_allocation_ribbon(sample_prices: pd.DataFrame) -> None:
    sub = sample_prices.iloc[:60]
    targets = np.full((len(sub), 5), np.nan)
    targets[0] = [0.5, 0.0, 0.5, 0.0, 0.0]
    targets[30] = [0.2, 0.0, 0.8, 0.0, 0.0]
    res = j.drift_path_allocation_ribbon(sub, targets)
    assert res["rebalances_silently"] is False
    assert res["accepted_transfers"] == 1
    assert "Accepted transfers: 1" in res["html"]


def test_imp2_embargo_boundary_explorer(sample_prices: pd.DataFrame, sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, te = sample_ml_split
    combined = pd.concat([tr, te], ignore_index=True)
    res = j.embargo_boundary_explorer(sample_prices.index[:120], [80], h=10, lag=1, fold_frame=combined)
    assert len(res["folds"]) == 1
    assert res["folds"][0]["zero_label_overlap"] is True
    assert res["folds"][0]["pretrain_gate"] is not None


def test_imp3_noon_cutoff_two_account_view() -> None:
    res = j.noon_cutoff_two_account_view(
        "2026-07-06", "S", civilian_prior_used=2, uniformed_prior_used=0
    )
    assert res["accounts"]["civilian"]["before_noon_et"]["accepted"] is False
    assert res["accounts"]["uniformed"]["before_noon_et"]["accepted"] is True
    assert (
        res["accounts"]["uniformed"]["before_noon_et"]["posting_date"]
        < res["accounts"]["uniformed"]["after_noon_et"]["posting_date"]
    )


def test_imp4_inception_aware_fund_comparison(sample_prices: pd.DataFrame) -> None:
    df = sample_prices.iloc[:100].copy()
    df["L 2050"] = df["C"] * 0.8 + df["G"] * 0.2
    df.loc[df.index[:30], "L 2050"] = np.nan
    res = j.inception_aware_fund_comparison(df)
    assert len(res["shaded_pre_inception"]) == 1
    assert res["common_start"] == str(df.index[30].date())
    assert res["overlap_sessions"] == 70


def test_imp5_verdict_distance_indicators() -> None:
    inc = j.verdict_distance_indicators(0.02, [-0.01, 0.05], 0.80)
    assert inc["verdict"] == "Inconclusive"
    assert inc["dsr_gap"] == pytest.approx(0.15)
    assert inc["ci90_low_gap"] > 0
    beat = j.verdict_distance_indicators(0.04, [0.01, 0.07], 0.97)
    assert beat["verdict"] == "Beat"
    assert beat["limiting_factor"] is None


def test_imp6_license_aware_feature_picker(sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, te = sample_ml_split
    res = j.license_aware_feature_picker(["c_mom_21", "c_rv20", "VIXCLS", "fred_dgs10"], train_df=tr, test_df=te)
    assert res["allowed_training_features"] == ["c_mom_21", "c_rv20"]
    assert len(res["blocked_tier_b"]) == 2
    assert res["pretrain_gate"] is not None


def test_imp7_missing_vix_fallback_banner(sample_prices: pd.DataFrame) -> None:
    res = j.missing_vix_fallback_banner(sample_prices.iloc[:60], vix=None)
    assert res["fallback_active"] is True
    assert res["fallback_series"] == "c_rv20"
    assert "vix-fallback-banner" in res["banner_html"]


def test_imp8_shutdown_delayed_macro_timeline() -> None:
    entries = {
        "2025-08": ("2025-09-11", "https://bls.gov/cpi"),
        "2025-10": ("2025-12-02", "https://bls.gov/cpi"),
    }
    res = j.shutdown_delayed_macro_timeline("bls_cpi", entries=entries)
    assert res["total_releases"] == 2
    assert res["delayed_count"] == 1


def test_imp9_unified_research_lab_workspace(sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, te = sample_ml_split
    res = j.unified_research_lab_workspace(
        "jan01-study",
        signals=[{"date": "2027-01-01", "fund": "C"}],
        studies=[{"name": "baseline", "cagr": 0.08}],
        paper_trades=[{"date": "2027-01-01", "action": "hold"}],
        train_df=tr,
        test_df=te,
    )
    assert res["experiment_id"].startswith("exp-")
    assert res["pretrain_gate"] is not None
    assert res["experiment_id"] in res["html"]


def test_imp10_contribution_vs_transfer_layers() -> None:
    res = j.contribution_vs_transfer_layers(
        [{"date": "2026-01-05", "weights": {"C": 0.8, "S": 0.2}}],
        [{"date": "2026-01-10", "weights": {"G": 1.0}}],
    )
    assert res["layers"]["new_contributions"][0]["consumes_ift_quota"] is False
    assert res["layers"]["existing_balance_ift"][0]["consumes_ift_quota"] is True


# --- 10 TSP Add-ons ---


def test_addons_1_through_10(sample_prices: pd.DataFrame, sample_cpi: pd.DataFrame) -> None:
    sub = sample_prices.iloc[:120]
    wmap = j.fund_correlation_weather_map(sub, window=30)
    assert "C" in wmap["latest_matrix"] and "Fund Correlation Weather Map" in wmap["html"]

    atlas = j.strategy_disagreement_atlas(
        sub.index[:3],
        {
            "logreg": np.array([[0.7, 0.1, 0.1, 0.05, 0.05]] * 3),
            "gbm": np.array([[0.1, 0.1, 0.7, 0.05, 0.05]] * 3),
        },
    )
    assert atlas["split_sessions"] == 3

    museum = j.retired_lifecycle_fund_museum()
    assert museum["count"] == 3 and "L 2020" in museum["html"]

    targets = np.full((len(sub), 5), np.nan)
    targets[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    targets[40] = [1.0, 0.0, 0.0, 0.0, 0.0]
    lab = j.transfer_timing_laboratory(sub, targets)
    assert "cagr_delta_before_minus_after" in lab

    dec = j.inflation_decade_explorer(sample_prices, sample_cpi)
    assert "2020s" in dec["decades"]

    classroom = j.macro_release_classroom(
        [
            {"series": "bls_cpi", "reference_month": "2026-01", "publication_date": "2026-02-12"},
            {"series": "bls_cpi", "reference_month": "2026-02", "publication_date": "2026-03-11"},
        ],
        pause_date="2026-02-20",
    )
    assert len(classroom["known_at_pause"]) == 1
    assert len(classroom["unreleased_at_pause"]) == 1

    cap = j.backtest_reproducibility_capsule(
        study_name="jan01-cap",
        snapshot_bytes=b"sample-snapshot",
        config={"h": 21, "lag": 1},
        seeds={"bootstrap": 0},
        dependencies={"numpy": "2.1.3"},
    )
    assert j.verify_reproducibility_capsule(cap, b"sample-snapshot")["valid"] is True
    assert j.verify_reproducibility_capsule(cap, b"tampered")["valid"] is False

    stress = j.portfolio_stress_storyboard(
        {"G": 0.2, "F": 0.2, "C": 0.6},
        [{"name": "Stagflation", "equity_shock": -0.25, "bond_shock": -0.10, "inflation_shock": 0.07}],
    )
    assert stress["scenarios"][0]["real_return"] < stress["scenarios"][0]["nominal_return"]

    arcade = j.behavioral_coin_flip_arcade(sub, window=40, seed=5)
    assert len(arcade["aliases_hidden"]) == 5

    panel = j.household_tsp_comparison_panel(
        request_day="2026-07-06",
        target="C",
        hud_account_snapshot={"sample_balance": 100000},
    )
    assert panel["read_only"] is True and panel["mutated_sources"] is False


# --- 10 TSP Connectors (off-by-default + env-only keys + working offline adapters) ---


def test_connectors_off_by_default_and_reject_param_keys() -> None:
    assert len(conn.SPECS) == 10
    for cid in conn.SPECS:
        off = conn.call(cid)
        assert off["ran"] is False
        with pytest.raises(ValueError, match="environment"):
            conn.call(cid, enabled=True, params={"api_key": "secret"})


def test_all_ten_connectors_run_offline(sample_prices: pd.DataFrame, tmp_path: Path) -> None:
    rets = sample_prices.iloc[:150].pct_change().dropna()
    assert conn.call("pymc_bayesian", enabled=True, params={"returns": rets, "draws": 100})["ran"] is True

    rf = conn.call("riskfolio_lab", enabled=True, params={"returns": rets, "max_vol": 0.15})
    assert sum(rf["data"]["weights"].values()) == pytest.approx(1.0, abs=1e-4)

    w = np.tile([0.2, 0.2, 0.2, 0.2, 0.2], (100, 1))
    vbt = conn.call("vectorbt_compare", enabled=True, params={"prices": sample_prices.iloc[:100], "weights": w})
    assert vbt["data"]["sessions"] == 100

    rng = np.random.default_rng(11)
    X = pd.DataFrame({"f1": rng.normal(size=120), "f2": rng.normal(size=120)})
    y = pd.Series(rng.integers(0, 2, size=120))
    cb = conn.call("catboost_challenger", enabled=True, params={"features": X, "labels": y, "test_start": 80, "h": 10, "lag": 1})
    assert cb["data"]["purged_and_embargoed_rows"] == 22

    s = pd.Series([1.0, 1.1, 1.2, 1.3, 9.9])
    avail = pd.Series(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-06-01"])
    sk = conn.call("sktime_forecast", enabled=True, params={"series": s, "available_dates": avail, "as_of": "2026-04-15", "horizon": 3})
    assert sk["data"]["observations_used"] == 4

    eps = j.identify_drawdown_underwater_periods(sample_prices["C"].iloc[:150])
    ll = conn.call("lifelines_drawdown", enabled=True, params={"episodes": eps})
    assert ll["data"]["n_episodes"] == len(eps)

    fdic_csv = "as_of,product,national_rate\n2026-12-15,Savings,0.42%\n2026-12-15,12-Month CD,1.80%\n"
    fdic = conn.call("fdic_deposit_rates", enabled=True, params={"raw_csv": fdic_csv, "g_fund_annual_yield": 0.042})
    assert len(fdic["data"]["rows"]) == 2
    assert fdic["data"]["rows"][0]["g_fund_spread"] > 0

    np_reg = conn.call("numpyro_regime", enabled=True, params={"returns": rets["C"].to_numpy()})
    assert np_reg["data"]["states"][0]["vol"] <= np_reg["data"]["states"][1]["vol"]

    figi = conn.call(
        "openfigi_mapper",
        enabled=True,
        params={
            "identifiers": ["SPY"],
            "response_payload": [{"data": [{"figi": "BBG000BDTBL9", "name": "SPDR S&P 500 ETF", "ticker": "SPY", "exchCode": "US"}]}],
            "lookup_date": "2027-01-01",
        },
    )
    assert figi["data"]["mappings"][0]["lookup_date"] == "2027-01-01"

    db_file = tmp_path / "exp.db"
    conn.call(
        "clickhouse_store",
        enabled=True,
        params={
            "db_path": str(db_file),
            "action": "insert",
            "records": [
                {"experiment_id": "e1", "strategy": "mom", "cagr": 0.09, "sharpe": 1.1, "max_drawdown": -0.12},
                {"experiment_id": "e2", "strategy": "mom", "cagr": 0.06, "sharpe": 0.8, "max_drawdown": -0.15},
            ],
        },
    )
    q = conn.call("clickhouse_store", enabled=True, params={"db_path": str(db_file), "action": "query", "strategy": "mom", "min_cagr": 0.07})
    assert len(q["data"]) == 1 and q["data"][0]["experiment_id"] == "e1"


def test_cli_jan01_addons_smoke(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tsppredictor.cli import app

    out_dir = tmp_path / "jan01-out"
    res = CliRunner().invoke(app, ["jan01-addons", "--out", str(out_dir), "--as-of", "2027-01-01"])
    assert res.exit_code == 0, res.output
    assert (out_dir / "correlation-weather-map.html").exists()
    assert (out_dir / "retired-l-fund-museum.html").exists()
    assert (out_dir / "hud-reconciliation-packet.json").exists()


def test_fn8_attribute_transfer_applies_after_posting_close() -> None:
    dates = pd.bdate_range("2026-01-02", periods=5)
    # C doubles on day 2 (posting date of G -> C transfer); portfolio must NOT earn day 2's jump
    px = pd.DataFrame(
        {
            "G": [10.0, 10.0, 10.0, 10.0, 10.0],
            "F": [10.0, 10.0, 10.0, 10.0, 10.0],
            "C": [10.0, 10.0, 20.0, 22.0, 22.0],
            "S": [10.0, 10.0, 10.0, 10.0, 10.0],
            "I": [10.0, 10.0, 10.0, 10.0, 10.0],
        },
        index=dates,
    )
    hist = [
        {"posting_date": str(dates[0].date()), "weights": {"G": 1.0}},
        {"posting_date": str(dates[2].date()), "weights": {"C": 1.0}},
    ]
    res = j.attribute_return_by_holding(hist, px)
    # Only day 3's +10% (20 -> 22) should be earned, not day 2's +100% (10 -> 20)
    assert res["total_return"] == pytest.approx(0.10, abs=1e-9)
    assert res["by_fund"]["C"] == pytest.approx(0.10, abs=1e-9)
    assert res["by_fund"]["G"] == pytest.approx(0.0, abs=1e-9)


def test_imp3_noon_cutoff_month_end_rollover() -> None:
    # Friday 2026-07-31: before-noon posts in July (quota full -> rejected), after-noon posts in August (fresh quota -> accepted)
    res = j.noon_cutoff_two_account_view("2026-07-31", "S", civilian_prior_used=2, uniformed_prior_used=0)
    assert res["accounts"]["civilian"]["before_noon_et"]["accepted"] is False
    assert res["accounts"]["civilian"]["after_noon_et"]["accepted"] is True
    assert res["accounts"]["civilian"]["after_noon_et"]["posting_date"].startswith("2026-08-")


def test_sktime_forecast_enforces_as_of_without_available_dates() -> None:
    idx = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-06-01"])
    s = pd.Series([1.0, 1.1, 1.2, 99.0], index=idx)
    res = conn.sktime_publication_safe_forecast(s, as_of="2026-04-01", horizon=2)
    assert res["observations_used"] == 3
    with pytest.raises(ValueError, match="available_dates"):
        conn.sktime_publication_safe_forecast(pd.Series([1.0, 1.1, 1.2]), as_of="2026-04-01")


def test_fn5_seasonality_null_centers_on_pooled_mean() -> None:
    dates = pd.bdate_range("2020-01-02", periods=500)
    rets = np.where(dates.month == 1, 0.001, 0.010)
    px = pd.Series(10.0 * np.cumprod(1.0 + rets), index=dates)
    res = j.compute_return_seasonality_null(px, permutations=200, seed=4)
    jan = [m for m in res["months"] if m["month"] == 1][0]
    assert jan["two_sided_p"] < 0.05
    assert jan["significant_05"] is True


def test_riskfolio_drawdown_includes_initial_capital() -> None:
    rets = pd.DataFrame({"A": [-0.10] * 5, "B": [-0.10] * 5})
    res = conn.riskfolio_constrained_allocation(rets, max_vol=0.50, max_weight=1.0)
    assert res["historical_max_drawdown"] == pytest.approx(0.9**5 - 1.0, abs=1e-6)


def test_fn3_cpi_preserves_nan_before_first_publication(sample_prices: pd.DataFrame) -> None:
    late_cpi = pd.DataFrame(
        {"available_date": pd.to_datetime(["2020-02-01", "2020-03-01"]), "cpi": [250.0, 255.0]}
    )
    adj = j.estimate_inflation_adjusted_balance(sample_prices["C"].iloc[:40], late_cpi)
    before = adj.loc[adj.index < pd.Timestamp("2020-02-01")]
    assert before["cpi_asof"].isna().all()
    assert before["real_balance"].isna().all()


def test_imp9_workspace_experiment_id_changes_with_contents() -> None:
    r1 = j.unified_research_lab_workspace(
        "s", signals=[{"fund": "C"}], studies=[{"cagr": 0.08}], paper_trades=[]
    )
    r2 = j.unified_research_lab_workspace(
        "s", signals=[{"fund": "G"}], studies=[{"cagr": 0.08}], paper_trades=[]
    )
    assert r1["experiment_id"] != r2["experiment_id"]


def test_fn9_bootstrap_reports_insufficient_data_for_short_series() -> None:
    res = j.bootstrap_paired_strategy_difference(np.array([0.01, 0.02, -0.01]), np.zeros(3), block_size=21)
    assert res["insufficient_data"] is True
    assert res["ci90"] == [None, None]
    assert res["ci95"] == [None, None]
    assert res["prob_a_gt_b"] is None


def test_imp4_inception_excludes_completely_unlaunched_fund(sample_prices: pd.DataFrame) -> None:
    df = sample_prices.iloc[:60].copy()
    df["L 2070"] = np.nan
    res = j.inception_aware_fund_comparison(df)
    assert res["excluded_unlaunched"] == ["L 2070"]
    assert res["overlap_sessions"] == 60
    assert "C" in res["metrics"]


def test_fallback_gate_rejects_nan_probabilities(sample_ml_split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    from tsppredictor.ml_quality_bridge import _fallback_pretrain_gate

    tr, te = sample_ml_split
    bad_te = te.copy()
    bad_te["prob"] = np.nan
    res = _fallback_pretrain_gate(
        tr,
        bad_te,
        model_name="nan-prob-test",
        feature_cols=["c_mom_21", "c_rv20"],
        decision_time_col="decision_date",
        feature_time_col="feature_date",
        label_col="label",
        prob_col="prob",
        group_col=None,
        reference_date="2026-07-28",
        last_obs_date=None,
        freshness_sla_days=5,
        min_sample_n=30,
        max_ece=0.10,
        leak_threshold=0.95,
    )
    assert res["verdict"] == "BLOCK"
    cal = [c for c in res["checks"] if c["module"] == "calibrationcard"][0]
    assert cal["status"] == "FAIL"


def test_riskfolio_rejects_infeasible_max_weight() -> None:
    rets = pd.DataFrame({"A": [0.01, -0.01, 0.02, 0.0, 0.01], "B": [0.0, 0.01, -0.01, 0.01, 0.0]})
    with pytest.raises(ValueError, match="infeasible max_weight"):
        conn.riskfolio_constrained_allocation(rets, max_vol=0.20, max_weight=0.4)



def test_codex_fdic_rate_units_are_explicit() -> None:
    csv_plain = "as_of,product,national_rate\n2026-12-15,Savings,0.42\n2026-12-15,12-Month CD,0.51\n"
    pct = conn.parse_fdic_deposit_rates(csv_plain, g_fund_annual_yield=0.042)
    assert pct["rows"][0]["national_rate"] == pytest.approx(0.0042)
    assert pct["rows"][1]["national_rate"] == pytest.approx(0.0051)
    assert pct["rows"][0]["g_fund_spread"] == pytest.approx(0.0378)
    dec = conn.parse_fdic_deposit_rates(csv_plain, rate_unit="decimal")
    assert dec["rows"][0]["national_rate"] == pytest.approx(0.42)
    suffixed = conn.parse_fdic_deposit_rates(
        "as_of,product,national_rate\n2026-12-15,Savings,0.42%\n", rate_unit="decimal"
    )
    assert suffixed["rows"][0]["national_rate"] == pytest.approx(0.0042)
    with pytest.raises(ValueError, match="rate_unit"):
        conn.parse_fdic_deposit_rates(csv_plain, rate_unit="bps")
    via_conn = conn.call(
        "fdic_deposit_rates", enabled=True, params={"raw_csv": csv_plain, "g_fund_annual_yield": 0.042}
    )
    assert via_conn["data"]["rows"][0]["national_rate"] == pytest.approx(0.0042)


def test_codex_vix_fallback_matches_feature_pipeline_units(sample_prices: pd.DataFrame) -> None:
    from tsppredictor.features.pipeline import _realized_vol

    px = sample_prices.iloc[:60]
    res = j.missing_vix_fallback_banner(px, vix=None)
    expected = _realized_vol(px["C"].astype(float).pct_change(), 20)
    pd.testing.assert_series_equal(
        res["vol_level"].astype(float), expected.astype(float), check_names=False
    )
    assert float(res["vol_level"].dropna().max()) < 1.0



def test_codex_bootstrap_pairs_series_by_session(sample_prices: pd.DataFrame) -> None:
    rc = sample_prices["C"].pct_change().dropna()
    rg = sample_prices["G"].pct_change().dropna()
    base = j.bootstrap_paired_strategy_difference(rc, rg, block_size=21, n_boot=200, seed=3)
    shuffled = j.bootstrap_paired_strategy_difference(
        rc, rg.iloc[::-1], block_size=21, n_boot=200, seed=3
    )
    assert shuffled["annualized_diff"] == pytest.approx(base["annualized_diff"])
    assert shuffled["ci95"] == pytest.approx(base["ci95"])
    partial = j.bootstrap_paired_strategy_difference(
        rc.iloc[10:], rg.iloc[:-5], block_size=21, n_boot=200, seed=3
    )
    expected = j.bootstrap_paired_strategy_difference(
        rc.iloc[10:-5].to_numpy(), rg.iloc[10:-5].to_numpy(), block_size=21, n_boot=200, seed=3
    )
    assert partial["annualized_diff"] == pytest.approx(expected["annualized_diff"])
    assert partial["ci95"] == pytest.approx(expected["ci95"])


def test_codex_fallback_gate_rejects_missing_timestamps(
    sample_ml_split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    from tsppredictor import ml_quality_bridge as bridge

    tr, te = sample_ml_split
    bad_te = te.copy()
    bad_te["feature_date"] = None
    res = bridge._fallback_pretrain_gate(
        tr,
        bad_te,
        model_name="t",
        feature_cols=["c_mom_21", "c_rv20"],
        decision_time_col="decision_date",
        feature_time_col="feature_date",
        label_col="label",
        prob_col="prob",
        group_col=None,
        reference_date="2027-01-01",
        last_obs_date=None,
        freshness_sla_days=5,
        min_sample_n=30,
        max_ece=0.10,
        leak_threshold=0.95,
    )
    asof = [c for c in res["checks"] if c["module"] == "asofjoinguard"][0]
    assert asof["status"] == "FAIL"


def test_codex_vix_banner_uses_backward_asof_alignment(sample_prices: pd.DataFrame) -> None:
    px = sample_prices.iloc[:60]
    idx = px.index
    # VIX observed on every other session only; the pipeline carries the prior close forward.
    vix = pd.Series(np.linspace(15.0, 25.0, len(idx))[::2], index=idx[::2])
    res = j.missing_vix_fallback_banner(px, vix=vix)
    assert res["fallback_active"] is False
    assert res["fallback_sessions"] == 0
    expected = vix.reindex(idx).ffill()
    np.testing.assert_allclose(res["vol_level"].to_numpy(dtype=float), expected.to_numpy(dtype=float))
    # Sessions before the first VIX observation do fall back to realized vol.
    late = vix.iloc[15:]
    res2 = j.missing_vix_fallback_banner(px, vix=late)
    before_first = idx < late.index[0]
    rv_ready = px["C"].astype(float).pct_change().rolling(20, min_periods=20).std(ddof=1).notna().to_numpy()
    assert res2["fallback_sessions"] == int((before_first & rv_ready).sum())
    assert res2["fallback_sessions"] > 0
    assert res2["fallback_active"] is True


def test_codex_atlas_handles_single_session_probability_vectors() -> None:
    dates = pd.DatetimeIndex(["2026-12-31"])
    probs = {"m1": np.array([0.1, 0.1, 0.6, 0.1, 0.1]), "m2": np.array([0.1, 0.1, 0.1, 0.6, 0.1])}
    atlas = j.strategy_disagreement_atlas(dates, probs)
    assert atlas["atlas"][0]["picks"] == {"m1": "C", "m2": "S"}
    assert atlas["split_sessions"] == 1


def test_codex_verdict_distance_rejects_other_dsr_thresholds() -> None:
    ok = j.verdict_distance_indicators(0.04, [0.01, 0.07], 0.96, dsr_threshold=0.95)
    assert ok["verdict"] == "Beat"
    with pytest.raises(ValueError, match="dsr_threshold"):
        j.verdict_distance_indicators(0.04, [0.01, 0.07], 0.96, dsr_threshold=0.99)


def test_codex_snapshot_validation_rejects_nonfinite_prices(sample_prices: pd.DataFrame) -> None:
    base = sample_prices.iloc[:40].copy()
    assert j.validate_share_price_monotonic_dates(base)["valid"] is True
    for bad_value in (np.nan, np.inf, "n/a"):
        snap = base.copy()
        snap["C"] = snap["C"].astype(object)
        snap.iloc[5, snap.columns.get_loc("C")] = bad_value
        res = j.validate_share_price_monotonic_dates(snap)
        assert res["valid"] is False
        assert any("non-finite" in i for i in res["issues"])


def test_codex_vectorbt_aligns_labeled_weights(sample_prices: pd.DataFrame) -> None:
    px = sample_prices.iloc[:60]
    funds = ["G", "F", "C", "S", "I"]
    w = pd.DataFrame(0.0, index=px.index, columns=funds)
    w["C"] = 1.0
    base = conn.vectorbt_crosscheck(px, w)
    shuffled_cols = conn.vectorbt_crosscheck(px, w.loc[:, ["C", "F", "G", "S", "I"]])
    shuffled_rows = conn.vectorbt_crosscheck(px, w.iloc[::-1])
    assert shuffled_cols["total_return"] == pytest.approx(base["total_return"])
    assert shuffled_rows["total_return"] == pytest.approx(base["total_return"])
    assert base["total_return"] == pytest.approx(float(px["C"].iloc[-1] / px["C"].iloc[0] - 1.0))
    with pytest.raises(ValueError, match="index"):
        conn.vectorbt_crosscheck(px, w.iloc[:-1])


def test_codex_fallback_splitcheck_uses_observation_identity(
    sample_ml_split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    from tsppredictor import ml_quality_bridge as bridge

    tr, te = sample_ml_split
    tr = tr.copy()
    te = te.copy()
    tr["c_mom_21"] = (np.arange(len(tr)) % 2).astype(float)
    te["c_mom_21"] = (np.arange(len(te)) % 2).astype(float)
    tr["c_rv20"] = 0.1
    te["c_rv20"] = 0.1

    def gate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
        res = bridge._fallback_pretrain_gate(
            train,
            test,
            model_name="t",
            feature_cols=["c_mom_21", "c_rv20"],
            decision_time_col="decision_date",
            feature_time_col="feature_date",
            label_col="label",
            prob_col="prob",
            group_col=None,
            reference_date="2027-01-01",
            last_obs_date=None,
            freshness_sla_days=5,
            min_sample_n=30,
            max_ece=0.10,
            leak_threshold=0.95,
        )
        return [c for c in res["checks"] if c["module"] == "splitcheck"][0]

    assert gate(tr, te)["status"] == "PASS"
    leaky = te.copy()
    leaky.loc[0, "decision_date"] = tr.loc[0, "decision_date"]
    assert gate(tr, leaky)["status"] == "FAIL"


def test_codex_challenger_drops_unavailable_labels_and_imputes_warmup_nans() -> None:
    rng = np.random.default_rng(11)
    n = 160
    X = pd.DataFrame(
        {
            "c_mom_252": rng.normal(0.0, 0.05, size=n),
            "c_rv20": rng.uniform(0.05, 0.25, size=n),
        }
    )
    X.loc[:20, "c_mom_252"] = np.nan
    y = pd.Series(np.where(rng.random(n) > 0.5, "C", "G"), dtype=object)
    y.iloc[-5:] = None
    res = conn.catboost_walkforward_challenger(X, y, test_start=110)
    assert res["excluded_unlabeled_rows"] == 5
    assert res["labeled_test_rows"] == n - 110 - 5
    assert 0.0 <= res["test_accuracy"] <= 1.0


def test_codex_challenger_reports_unavailable_for_single_class_training() -> None:
    rng = np.random.default_rng(12)
    n = 160
    X = pd.DataFrame({"c_mom_252": rng.normal(size=n), "c_rv20": rng.uniform(size=n)})
    X.loc[:20, "c_mom_252"] = np.nan
    y = pd.Series(["G"] * n, dtype=object)
    y.iloc[5] = None
    # Different labels in the test period must not make the training fold appear trainable.
    y.iloc[110:130] = "C"
    y.iloc[-5:] = None
    res = conn.call(
        "catboost_challenger",
        enabled=True,
        params={"features": X, "labels": y, "test_start": 110},
    )["data"]
    assert res["status"] == "unavailable"
    assert res["insufficient_data"] is True
    assert res["test_accuracy"] is None
    assert res["pretrain_gate_verdict"] is None
    assert res["labeled_test_rows"] == 45
    assert res["excluded_unlabeled_rows"] == 6


def test_codex_transfer_layers_preserve_quota_exemptions() -> None:
    from dataclasses import asdict
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from tsppredictor.calendar import TSPCalendar
    from tsppredictor.rules.ift import TransferBook

    book = TransferBook(calendar=TSPCalendar(pd.bdate_range("2026-12-01", "2027-01-29")))
    events = []
    for day, target in [(4, "C"), (5, "S"), (6, "G"), (7, "G"), (8, "C")]:
        result = book.request("civilian", datetime(2027, 1, day, 10, tzinfo=ZoneInfo("America/New_York")), target)
        events.append({"date": str(result.posting_date), "weights": target, **asdict(result)})

    explicit = j.contribution_vs_transfer_layers([], events)["layers"]["existing_balance_ift"]
    logged = j.contribution_vs_transfer_layers([], book.log)
    assert [e["consumes_ift_quota"] for e in explicit] == [True, True, False, False, False]
    assert logged["layers"]["existing_balance_ift"] == explicit

    manual = j.contribution_vs_transfer_layers(
        [],
        [
            {"date": "2027-01-04", "weights": "G"},
            {"date": "2027-01-05", "weights": "G", "g_only_after_limit": True},
            {"date": "2027-01-06", "weights": "C", "consumes_ift_quota": False},
        ],
    )
    assert [e["consumes_ift_quota"] for e in manual["layers"]["existing_balance_ift"]] == [True, False, False]


def test_codex_disagreement_aligns_labeled_probability_frames() -> None:
    dates = pd.bdate_range("2027-01-04", periods=2)
    funds = ["G", "F", "C", "S", "I"]
    values = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]])
    a = pd.DataFrame(values, index=dates, columns=funds)
    b = a.loc[dates[::-1], funds[::-1]]
    labeled = j.measure_model_disagreement({"a": b, "b": a})
    assert labeled["unanimous_rate"] == 1.0
    # An unlabeled array is positional relative to the first labeled frame.
    res = j.measure_model_disagreement({"a": a, "b": b, "c": values})
    assert res["unanimous_rate"] == 1.0
    assert res["mean_tv"] == pytest.approx(0.0)
    assert res["mean_jsd"] == pytest.approx(0.0)

    atlas = j.strategy_disagreement_atlas(dates, {"a": b, "b": a})
    assert atlas["split_sessions"] == 0
    assert [entry["picks"] for entry in atlas["atlas"]] == [
        {"a": "G", "b": "G"},
        {"a": "C", "b": "C"},
    ]

    wrong_dates = b.copy()
    wrong_dates.index = pd.bdate_range("2027-02-01", periods=2)
    with pytest.raises(ValueError, match="same sessions"):
        j.measure_model_disagreement({"a": a, "b": wrong_dates})
    wrong_funds = b.rename(columns={"I": "X"})
    with pytest.raises(ValueError, match="same fund columns"):
        j.measure_model_disagreement({"a": a, "b": wrong_funds})


def test_codex_fund_sharpe_includes_first_overlap_return() -> None:
    dates = pd.bdate_range("2027-01-04", periods=4)
    prices = pd.DataFrame({"C": [10.0, 12.0, 12.12, 11.8776]}, index=dates)
    returns = np.array([0.2, 0.01, -0.02])
    expected = float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252))
    res = j.inception_aware_fund_comparison(prices)
    assert res["metrics"]["C"]["sharpe"] == pytest.approx(expected)


def test_codex_atlas_rejects_mismatched_dates() -> None:
    dates = pd.bdate_range("2027-01-04", periods=2)
    frame = pd.DataFrame(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]],
        index=dates,
        columns=["G", "F", "C", "S", "I"],
    )
    for supplied in (
        pd.bdate_range("2027-02-01", periods=2),
        dates[:1],
        pd.DatetimeIndex([dates[0], dates[0]]),
    ):
        with pytest.raises(ValueError, match="atlas dates"):
            j.strategy_disagreement_atlas(supplied, {"a": frame, "b": frame})
    with pytest.raises(ValueError, match="atlas dates"):
        j.strategy_disagreement_atlas(dates[:1], {"a": frame.to_numpy(), "b": frame.to_numpy()})


def test_codex_bayesian_scenarios_mark_undersampled_funds_unavailable() -> None:
    returns = pd.DataFrame(
        {
            "C": [0.01, -0.02, 0.005, 0.003],
            "I": [np.nan, np.nan, np.nan, 0.004],
            "S": [np.nan, np.inf, np.nan, -np.inf],
        }
    )
    res = conn.pymc_bayesian_scenarios(returns, draws=100)
    assert res["status"] == "partial"
    assert res["insufficient_data"] is True
    assert res["unavailable_funds"] == ["I", "S"]
    assert res["funds"]["I"]["observations"] == 1
    assert res["funds"]["S"]["observations"] == 0
    for fund in ("I", "S"):
        assert res["funds"][fund]["status"] == "unavailable"
        assert res["funds"][fund]["insufficient_data"] is True
        for key in ("p05", "p50", "p95", "posterior_mean_daily"):
            assert res["funds"][fund][key] is None
    assert res["funds"]["C"] == conn.pymc_bayesian_scenarios(returns[["C"]], draws=100)["funds"]["C"]
    assert conn.pymc_bayesian_scenarios(returns[["C"]], draws=100)["status"] == "ok"
    assert conn.pymc_bayesian_scenarios(returns[["I", "S"]], draws=100)["status"] == "unavailable"


def test_openfigi_rejects_mismatched_response_length() -> None:
    response = [{"data": [{"figi": "BBG000000001", "ticker": "ABC"}]}]
    res = conn.map_openfigi_identifiers(["ABC"], response, lookup_date="2027-01-01")
    assert res["mappings"][0]["matched"] is True
    for identifiers in (["ABC", "DEF"], []):
        with pytest.raises(ValueError, match="one entry per identifier"):
            conn.map_openfigi_identifiers(identifiers, response, lookup_date="2027-01-01")


def test_codex_disagreement_excludes_unavailable_predictions() -> None:
    dates = pd.bdate_range("2027-01-04", periods=5)
    g = [1.0, 0.0, 0.0, 0.0, 0.0]
    c = [0.0, 0.0, 1.0, 0.0, 0.0]
    missing = [np.nan] * 5
    a = np.array([missing, g, c, g, [np.inf, 0, 0, 0, 0]], dtype=float)
    b = np.array([missing, g, g, missing, c], dtype=float)
    probs = {"a": a, "b": b}
    res = j.measure_model_disagreement(probs)
    expected = j.measure_model_disagreement({"a": a[1:3], "b": b[1:3]})
    assert res["sessions"] == 5
    assert res["evaluated_sessions"] == 2
    assert res["unavailable_indices"] == [0, 3, 4]
    assert res["unanimous_rate"] == 0.5
    assert res["high_disagreement_indices"] == [2]
    for key in ("mean_jsd", "max_jsd", "mean_tv"):
        assert res[key] == pytest.approx(expected[key])
    for key in ("jsd_per_session", "tv_per_session"):
        assert [res[key][i] for i in (0, 3, 4)] == [None, None, None]
        assert [res[key][1], res[key][2]] == pytest.approx(expected[key])

    atlas = j.strategy_disagreement_atlas(dates, probs)
    assert atlas["unavailable_sessions"] == 3
    assert atlas["split_sessions"] == 1
    assert atlas["atlas"][0]["picks"] == {"a": None, "b": None}
    assert atlas["atlas"][3]["picks"] == {"a": "G", "b": None}
    assert atlas["atlas"][3]["split"] is None
    assert atlas["atlas"][3]["available"] is False

    empty = j.measure_model_disagreement({"a": a[:1], "b": b[:1]})
    assert empty["evaluated_sessions"] == 0
    assert empty["unanimous_rate"] is None
    assert empty["mean_jsd"] is None


@pytest.mark.parametrize("invalid", [-100.0, -0.001, 1.001, 100.0])
def test_codex_fallback_gate_rejects_out_of_range_probabilities(
    sample_ml_split: tuple[pd.DataFrame, pd.DataFrame], invalid: float
) -> None:
    from tsppredictor.ml_quality_bridge import _fallback_pretrain_gate

    tr, te = sample_ml_split

    def gate(frame: pd.DataFrame):
        return _fallback_pretrain_gate(
            tr,
            frame,
            model_name="range-prob-test",
            feature_cols=["c_mom_21", "c_rv20"],
            decision_time_col="decision_date",
            feature_time_col="feature_date",
            label_col="label",
            prob_col="prob",
            group_col=None,
            reference_date="2026-07-28",
            last_obs_date=None,
            freshness_sla_days=5,
            min_sample_n=30,
            max_ece=0.10,
            leak_threshold=0.95,
        )

    boundaries = te.copy()
    boundaries["label"] = np.arange(len(boundaries)) % 2
    boundaries["prob"] = boundaries["label"].astype(float)
    valid = gate(boundaries)
    cal = next(c for c in valid["checks"] if c["module"] == "calibrationcard")
    assert cal["status"] == "PASS"

    bad = boundaries.copy()
    bad.loc[bad.index[0], "prob"] = invalid
    rejected = gate(bad)
    assert rejected["verdict"] == "BLOCK"
    cal = next(c for c in rejected["checks"] if c["module"] == "calibrationcard")
    assert cal["status"] == "FAIL"
    assert cal["raw"]["out_of_range_count"] == 1
    assert cal["raw"]["ece"] is None


def test_drawdown_starts_at_first_finite_observation() -> None:
    for prefix in ([np.nan], [np.nan, np.inf, -np.inf]):
        values = prefix + [1.0, 0.8, 1.1]
        eps = j.identify_drawdown_underwater_periods(np.array(values))
        assert len(eps) == 1
        k = len(prefix)
        assert eps[0]["start"] == k
        assert eps[0]["trough"] == k + 1
        assert eps[0]["recovery"] == k + 2
        assert eps[0]["depth"] == pytest.approx(-0.2)
    assert j.identify_drawdown_underwater_periods(pd.Series([np.nan, np.inf, -np.inf])) == []
    assert j.identify_drawdown_underwater_periods(np.array([])) == []


def test_noon_cutoff_uses_observed_and_explicit_calendars() -> None:
    from tsppredictor.calendar import TSPCalendar

    closed = j.noon_cutoff_two_account_view("2025-01-09", "S")
    for account in closed["accounts"].values():
        assert {v["posting_date"] for v in account.values()} == {"2025-01-10"}

    custom = TSPCalendar(pd.DatetimeIndex(["2025-01-08", "2025-01-13"]))
    explicit = j.noon_cutoff_two_account_view("2025-01-10", "S", calendar=custom)
    for account in explicit["accounts"].values():
        assert {v["posting_date"] for v in account.values()} == {"2025-01-13"}

    future = j.noon_cutoff_two_account_view("2035-01-09", "S")
    assert future["accounts"]["civilian"]["before_noon_et"]["posting_date"] == "2035-01-09"
    assert future["accounts"]["civilian"]["after_noon_et"]["posting_date"] == "2035-01-10"

    before_snapshot = j.noon_cutoff_two_account_view("2001-01-09", "S")
    assert before_snapshot["accounts"]["civilian"]["before_noon_et"]["posting_date"] == "2001-01-09"

def test_codex_atlas_preserves_subset_fund_labels() -> None:
    dates = pd.bdate_range("2027-01-04", periods=2)
    a = pd.DataFrame([[0.9, 0.1], [0.2, 0.8]], index=dates, columns=["S", "C"])
    b = a.loc[:, ["C", "S"]]
    result = j.strategy_disagreement_atlas(dates, {"a": a, "b": b})
    assert result["atlas"][0]["picks"] == {"a": "S", "b": "S"}
    assert result["atlas"][1]["picks"] == {"a": "C", "b": "C"}
    assert result["split_sessions"] == 0

    unknown = a.rename(columns={"S": "unknown"})
    with pytest.raises(ValueError, match="atlas probability columns"):
        j.strategy_disagreement_atlas(dates, {"a": unknown, "b": unknown})


def test_codex_atlas_aligns_mixed_labeled_and_positional_inputs() -> None:
    dates = pd.bdate_range("2027-01-04", periods=1)
    labeled = pd.DataFrame([[0.9, 0.1]], index=dates, columns=["F", "G"])
    result = j.strategy_disagreement_atlas(dates, {"a": labeled, "b": np.array([[0.1, 0.9]])})
    assert result["atlas"][0]["picks"] == {"a": "F", "b": "F"}
    assert result["unanimous_rate"] == 1.0
    assert result["atlas"][0]["jsd"] == pytest.approx(0.0)

def test_codex_sktime_aligns_labeled_publication_dates() -> None:
    idx = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"])
    s = pd.Series([1.0, 1.1, 99.0], index=idx)
    published = pd.Series(pd.to_datetime(["2026-01-01", "2026-02-01", "2026-07-01"]), index=idx)
    expected = conn.sktime_publication_safe_forecast(s.iloc[:2], as_of="2026-04-01")
    for available in (published, published.iloc[::-1], list(published), pd.Series(list(published))):
        result = conn.sktime_publication_safe_forecast(s, available_dates=available, as_of="2026-04-01")
        assert result["observations_used"] == 2
        assert result["forecast"] == pytest.approx(expected["forecast"])

    mismatched = published.copy()
    mismatched.index = pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"])
    with pytest.raises(ValueError, match="available_dates labels"):
        conn.sktime_publication_safe_forecast(s, available_dates=mismatched, as_of="2026-04-01")
    with pytest.raises(ValueError, match="one entry"):
        conn.sktime_publication_safe_forecast(s, available_dates=published.iloc[:2], as_of="2026-04-01")

def test_codex_challenger_aligns_labeled_outcomes() -> None:
    rng = np.random.default_rng(23)
    n = 150
    dates = pd.bdate_range("2025-01-01", periods=n)
    values = rng.normal(size=n)
    X = pd.DataFrame({"signal": values}, index=dates)
    y = pd.Series(np.where(values + rng.normal(size=n) > 0, "C", "G"), index=dates, dtype=object)
    y.iloc[-3:] = None
    expected = conn.catboost_walkforward_challenger(X, y, test_start=100)
    for supplied in (y.iloc[::-1], y.to_numpy(), pd.Series(y.to_numpy(), dtype=object)):
        actual = conn.catboost_walkforward_challenger(X, supplied, test_start=100)
        assert actual == expected

    mismatched = y.copy()
    mismatched.index = pd.bdate_range("2020-01-01", periods=n)
    with pytest.raises(ValueError, match="challenger label index"):
        conn.catboost_walkforward_challenger(X, mismatched, test_start=100)

    duplicate = y.copy()
    duplicate.index = pd.DatetimeIndex([dates[0]] * n)
    with pytest.raises(ValueError, match="challenger label index"):
        conn.catboost_walkforward_challenger(X, duplicate, test_start=100)

def test_codex_cohorts_align_labeled_strategy_targets(sample_prices: pd.DataFrame) -> None:
    prices = sample_prices.iloc[:300, :]

    def labeled(df: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(0.0, index=df.index, columns=list(j.FUNDS))
        frame["C"] = 1.0
        frame.loc[df.index[len(df) // 2]:, ["C", "S"]] = [0.0, 1.0]
        return frame

    expected = j.compare_starting_year_cohorts(lambda df: labeled(df).to_numpy(), prices)
    actual = j.compare_starting_year_cohorts(
        lambda df: labeled(df).iloc[::-1, ::-1], prices
    )
    assert actual == expected
    assert j.compare_starting_year_cohorts(
        lambda df: pd.DataFrame(labeled(df).to_numpy()), prices
    ) == expected
    assert j.compare_starting_year_cohorts(
        lambda df: pd.Series({"S": 1.0, "C": 0.0, "G": 0.0, "F": 0.0, "I": 0.0}), prices
    ) == j.compare_starting_year_cohorts(lambda df: np.array([0.0, 0.0, 0.0, 1.0, 0.0]), prices)

    with pytest.raises(ValueError, match="columns"):
        j.compare_starting_year_cohorts(lambda df: labeled(df).rename(columns={"C": "unknown"}), prices)
    with pytest.raises(ValueError, match="sessions"):
        j.compare_starting_year_cohorts(
            lambda df: labeled(df).set_axis(df.index + pd.Timedelta(days=1000)), prices
        )

def test_codex_attribution_ignores_missing_unheld_funds() -> None:
    dates = pd.bdate_range("2026-01-05", periods=3)
    prices = pd.DataFrame(
        {
            "G": [10.0, 10.0, 10.0],
            "F": [np.nan, np.nan, np.nan],
            "C": [10.0, 20.0, 10.0],
            "S": [np.nan, np.nan, np.nan],
            "I": [10.0, 10.0, 10.0],
        },
        index=dates,
    )
    history = [{"posting_date": str(dates[0].date()), "weights": {"G": 0.5, "C": 0.5}}]
    result = j.attribute_return_by_holding(history, prices)
    assert result["total_return"] == pytest.approx(0.0)
    assert sum(result["by_fund"].values()) == pytest.approx(0.0)
    assert result["by_fund"]["S"] == 0.0
    expected = j.attribute_return_by_holding(history, prices.fillna(10.0))
    assert result == expected

    for row in (0, 1, 2):
        missing = prices.copy()
        missing.iloc[row, missing.columns.get_loc("C")] = np.nan
        with pytest.raises(ValueError, match="held fund prices"):
            j.attribute_return_by_holding(history, missing)

    transferred = history + [{"posting_date": str(dates[1].date()), "weights": {"S": 1.0}}]
    with pytest.raises(ValueError, match="held fund prices"):
        j.attribute_return_by_holding(transferred, prices)
