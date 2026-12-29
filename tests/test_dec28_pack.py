"""Tests for the Dec 28, 2026 Idea Pack (Section 4 — TSP Predictor).

Covers all 40 items:
- 10 Improvement Recommendations
- 10 Functions to Add
- 10 Add-On Programs
- 10 Connectors / Plugins
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor.calendar import ET
from tsppredictor.cli import app
from tsppredictor.connectors.dec28 import (
    SPECS,
    bls_public_api_macro_adapter,
    build_decker_hud_payload,
    cboe_vix_term_structure_reader,
    classify_hy_oas_stress,
    credit_spread_hy_oas_connector,
    decker_hud_net_worth_bridge,
    icalendar_ift_cutoff_notifier,
    ism_pmi_regional_fed_scraper,
    master_chief_morning_digest_hook,
    parquet_archive_exporter,
    parse_bls_api_payload,
    parse_treasury_fiscal_yields,
    treasury_fiscal_data_yield_adapter,
    tsp_share_price_csv_verifier,
)
from tsppredictor.daily_lab import cutoff_countdown_banner
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.dec28_pack import (
    VintageLeakageError,
    addon_bond_vs_equity_regime_atlas,
    addon_drawdown_stress_test_lab,
    addon_ift_preflight_checklist,
    addon_lifecycle_fund_comparator,
    addon_localsend_morning_brief_pusher,
    addon_macro_release_calendar_board,
    addon_model_drift_watchtower,
    addon_monthly_allocation_journal_reader,
    addon_tax_bracket_contribution_pacer,
    addon_withdrawal_sequence_simulator,
    apply_regime_persistence_filter,
    assert_no_vintage_leakage,
    attribute_journal_outcomes,
    audit_alfred_revision_drift,
    audit_backtest_t_plus_1_slippage,
    check_data_frame_continuity,
    check_yield_curve_interpolation,
    compute_dataset_sha256,
    compute_fund_correlation_shift,
    dry_run_allocation_diff,
    ensemble_disagreement_meter,
    export_monthly_scorecard_csv,
    grade_reflection_bias,
    ift_cutoff_countdown_banner,
    rank_feature_stability_by_decade,
    regime_win_rate_with_sample_warning,
    remaining_ifts_this_month,
    render_dec28_addons,
    simulate_g_fund_safe_harbor,
    stamp_report_provenance,
    summarize_ensemble_drivers,
    verify_calendar_tsp_holidays,
)
from tsppredictor.paths import snapshot_dir


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


# ===========================================================================
# 10 IMPROVEMENT RECOMMENDATIONS
# ===========================================================================


def test_imp01_vintage_replay_leakage_guard_passes_and_blocks():
    clean = {
        "CPIAUCSL": pd.DataFrame({
            "month": ["2025-01-01", "2025-02-01"],
            "realtime_start": ["2025-02-12", "2025-03-12"],
            "value": [319.0, 319.8],
        })
    }
    res = assert_no_vintage_leakage(clean, "2025-03-15")
    assert res["passed"] is True
    assert res["checked_rows"] == 4

    leaky = {
        "CPIAUCSL": pd.DataFrame({
            "month": ["2025-02-01"],
            "realtime_start": ["2025-03-20"],
            "value": [319.8],
        })
    }
    with pytest.raises(VintageLeakageError):
        assert_no_vintage_leakage(leaky, "2025-03-15")


def test_imp02_ift_cutoff_countdown_banner_before_and_after_noon():
    morning = datetime(2026, 12, 29, 9, 30, tzinfo=ET)  # Tuesday
    b1 = ift_cutoff_countdown_banner(now=morning)
    assert b1["posts_same_day"] is True
    assert b1["countdown_hours"] == 2
    assert b1["countdown_minutes"] == 30
    assert "Same-Day Cutoff" in b1["banner"]

    afternoon = datetime(2026, 12, 29, 13, 15, tzinfo=ET)
    b2 = ift_cutoff_countdown_banner(now=afternoon)
    assert b2["posts_same_day"] is False
    assert b2["next_posting_date"] == "2026-12-30"

    dl_banner = cutoff_countdown_banner(now=morning)
    assert dl_banner["posts_same_day"] is True


def test_imp03_volatility_regime_persistence_filter():
    raw = pd.Series(["C", "C", "G", "C", "G", "G", "G", "G", "C"])
    filt = apply_regime_persistence_filter(raw, confirm_days=3)
    # Single-day G blip at index 2 is filtered out; 3 consecutive Gs confirm flip at index 6
    assert filt.iloc[2] == "C"
    assert filt.iloc[5] == "C"
    assert filt.iloc[6] == "G"
    assert filt.iloc[8] == "G"


def test_imp04_ensemble_disagreement_meter():
    unanimous = ensemble_disagreement_meter({"rules": "C", "ml": "C", "regimes": "C"})
    assert unanimous["disagreement"] == 0.0
    assert unanimous["defaulted_to_hold"] is False
    assert unanimous["action"] == "allocate_C"

    split = ensemble_disagreement_meter({"rules": "C", "ml": "G", "regimes": "F"})
    assert split["disagreement"] == 1.0
    assert split["defaulted_to_hold"] is True
    assert split["action"] == "hold"


def test_imp05_journal_outcome_attribution_real_snapshot(snap):
    entries = [
        {"id": "e1", "date": "2024-06-03", "fund": "C", "confidence": 0.7, "reason": "Uptrend"},
        {"id": "e2", "date": "2024-08-01", "fund": "G", "confidence": 0.6, "reason": "High vol"},
    ]
    res = attribute_journal_outcomes(entries, snap.daily, horizons=(5, 20))
    assert len(res["entries"]) == 2
    assert res["summary"]["5d"]["settled_count"] == 2
    assert res["summary"]["20d"]["settled_count"] == 2
    assert res["entries"][0]["outcomes"]["5d"]["return"] is not None


def test_imp06_h15_yield_curve_interpolation_check():
    df = pd.DataFrame({
        "date": ["2026-11-25", "2026-11-26", "2026-11-27"],
        "ust_3m": [4.5, np.nan, 4.48],
        "ust_2y": [4.2, np.nan, np.nan],
        "ust_10y": [4.3, np.nan, 4.29],
    })
    res = check_yield_curve_interpolation(df)
    assert res["clean"] is False
    assert res["flagged_row_count"] == 2
    assert res["partial_curve_count"] == 1
    assert res["policy"] == "explicit_flag_no_silent_ffill"


def test_imp07_backtest_slippage_and_t_plus_1_audit(snap):
    reqs = [
        {"requested_at": "2024-06-03T10:30:00-04:00", "from_fund": "G", "to_fund": "C", "simulated_fill_date": "2024-06-03"},
        {"requested_at": "2024-06-03T14:00:00-04:00", "from_fund": "G", "to_fund": "C", "simulated_fill_date": "2024-06-03"},
    ]
    res = audit_backtest_t_plus_1_slippage(reqs, snap.daily, slippage_bps=2.0)
    assert res["passed"] is False
    assert res["violation_count"] == 1
    assert res["audited_switches"][0]["lookahead_violation"] is False
    assert res["audited_switches"][1]["lookahead_violation"] is True
    assert res["audited_switches"][1]["required_posting_date"] == "2024-06-04"


def test_imp08_provenance_hash_on_daily_reports():
    sha = compute_dataset_sha256(snapshot_dir())
    assert len(sha) == 64
    md = stamp_report_provenance("# Daily TSP Report", snapshot_dir(), fmt="markdown")
    assert sha in md["stamped_content"]
    html_res = stamp_report_provenance("<html><body><h1>Report</h1></body></html>", snapshot_dir(), fmt="html")
    assert sha in html_res["stamped_content"]
    assert "tsp-provenance" in html_res["stamped_content"]


def test_imp09_small_sample_regime_warning():
    rows = regime_win_rate_with_sample_warning({
        "Crisis": [0.02, -0.01, 0.03],
        "Bull": [0.01] * 20,
    }, min_n=15)
    by_reg = {r["regime"]: r for r in rows}
    assert by_reg["Crisis"]["small_sample"] is True
    assert "SMALL SAMPLE" in by_reg["Crisis"]["display"]
    assert by_reg["Bull"]["small_sample"] is False
    assert by_reg["Bull"]["warning"] is None


def test_imp10_cli_dry_run_diff_preview():
    diff = dry_run_allocation_diff(
        proposed={"fund": "C", "stance": "risk-on"},
        previous={"fund": "G", "stance": "defensive"},
    )
    assert diff["changed"] is True
    assert diff["weight_deltas"]["C"] == 1.0
    assert diff["weight_deltas"]["G"] == -1.0
    assert "Changed: YES" in diff["preview_text"]

    runner = CliRunner()
    help_res = runner.invoke(app, ["build", "--help"])
    assert help_res.exit_code == 0
    assert "--diff" in help_res.output


# ===========================================================================
# 10 FUNCTIONS TO ADD
# ===========================================================================


def test_fn01_remaining_ifts_this_month():
    entries = [
        {"date": "2026-12-01", "fund": "C", "initial": True},
        {"date": "2026-12-03", "fund": "S"},
        {"date": "2026-12-10", "fund": "C"},
        {"date": "2026-12-18", "fund": "G"},  # 3rd move: G-fund safety harbor
    ]
    res = remaining_ifts_this_month("2026-12-29", entries=entries)
    assert res["unrestricted_used"] == 2
    assert res["unrestricted_remaining"] == 0
    assert res["g_fund_safety_moves_used"] == 1
    assert res["g_fund_safety_moves_remaining"] == "unlimited"
    assert res["can_move_to_equities"] is False


def test_fn02_audit_alfred_revision_drift():
    initial = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "value": [310.0, 311.0, 312.0]})
    revised = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03"], "value": [310.2, 311.0, 312.4]})
    res = audit_alfred_revision_drift("CPIAUCSL", initial_df=initial, revised_df=revised)
    assert res["available"] is True
    assert res["overlap_count"] == 3
    assert res["max_abs_revision"] == pytest.approx(0.4, abs=1e-4)
    assert res["pct_revised"] == pytest.approx(2 / 3, abs=1e-4)


def test_fn03_compute_fund_correlation_shift(snap):
    res = compute_fund_correlation_shift(window=60, long_window=252, prices=snap.daily)
    assert res["bond_equity_cf"] is not None
    assert len(res["pairs"]) == 10  # 5 choose 2


def test_fn04_grade_reflection_bias():
    entries = [
        {"date": "2026-03-10", "fund": "G", "reason": "Panic overrode model during drawdown selloff"},
        {"date": "2026-05-01", "fund": "C", "reason": "FOMO chasing rally after missing bounce"},
        {"date": "2026-06-01", "fund": "C", "reason": "Followed ensemble consensus cleanly"},
    ]
    res = grade_reflection_bias(entries)
    assert res["override_count"] == 1
    assert res["drawdown_override_count"] == 1
    assert res["fomo_count"] == 1
    assert res["grade"] in ("B", "C", "D")


def test_fn05_simulate_g_fund_safe_harbor(snap):
    res = simulate_g_fund_safe_harbor(drawdown=0.10, prices=snap.daily)
    assert res["safe_harbor_moves"] > 0
    assert res["safe_harbor_strategy"]["max_drawdown"] <= res["buy_and_hold_c"]["max_drawdown"]


def test_fn06_verify_calendar_tsp_holidays():
    res = verify_calendar_tsp_holidays(2026)
    assert res["passed"] is True
    assert res["holiday_count"] >= 10
    assert res["mismatch_count"] == 0


def test_fn07_rank_feature_stability_by_decade(snap):
    # Fast subset of features on real snapshot
    feats = pd.DataFrame({
        "c_mom_21": snap.daily["C"].pct_change(21),
        "c_mom_63": snap.daily["C"].pct_change(63),
        "c_vol_21": snap.daily["C"].pct_change().rolling(21).std(),
    }, index=snap.daily.index)
    res = rank_feature_stability_by_decade(features=feats, prices=snap.daily)
    assert res["feature_count"] == 3
    assert len(res["top_features"]) == 3


def test_fn08_export_monthly_scorecard_csv(tmp_path):
    out = tmp_path / "scorecard.csv"
    res = export_monthly_scorecard_csv("2025-06", out_path=out)
    assert out.exists()
    assert len(res["rows"]) == 4
    assert "L-2040" in res["csv_text"]


def test_fn09_check_data_frame_continuity():
    bad_df = pd.DataFrame({
        "Date": ["2026-01-05", "2026-01-05", "2026-01-20"],
        "C": [50.0, 0.0, 52.0],
        "G": [18.0, 18.0, 18.1],
    })
    res = check_data_frame_continuity(bad_df)
    assert res["passed"] is False
    assert "2026-01-05" in res["duplicate_dates"]
    assert res["zero_or_negative_prices"]["C"] == 1
    assert len(res["missing_business_day_gaps"]) == 1


def test_fn10_summarize_ensemble_drivers(snap):
    feats = pd.DataFrame({
        "c_mom_21": snap.daily["C"].pct_change(21),
        "c_mom_63": snap.daily["C"].pct_change(63),
        "c_vol_pct": snap.daily["C"].pct_change().rolling(21).std(),
        "c_above_sma200": (snap.daily["C"] > snap.daily["C"].rolling(200).mean()).astype(float),
    }, index=snap.daily.index)
    res = summarize_ensemble_drivers("2025-06-30", features=feats, top_k=3)
    assert len(res["top_drivers"]) == 3
    assert "std" in res["summary"]


# ===========================================================================
# 10 ADD-ON PROGRAMS
# ===========================================================================


def test_addons_all_10_and_render(tmp_path, snap):
    a1 = addon_ift_preflight_checklist(
        datetime(2026, 12, 29, 10, 0, tzinfo=ET), "C", {"rules": "C", "ml": "C", "regimes": "C"}, "Trend confirmed."
    )
    assert a1["ready"] is True and len(a1["steps"]) == 5

    a2 = addon_lifecycle_fund_comparator()
    assert len(a2["windows"]) == 3
    assert "L 2040" in a2["benchmarks"]

    a3 = addon_macro_release_calendar_board("2026-12-28", horizon_days=31)
    assert a3["event_count"] >= 1

    a4 = addon_drawdown_stress_test_lab(prices=snap.daily)
    assert len(a4["scenarios"]) == 3
    assert a4["scenarios"][0]["max_drawdown_pct"] > 0

    a5 = addon_tax_bracket_contribution_pacer(130_000, 22_000, 6, elective_limit=23_500)
    assert a5["recommended_per_pay_period"] == 250.0
    assert a5["match_clip_risk"] is False

    a6 = addon_monthly_allocation_journal_reader([{"date": "2024-06-03", "fund": "C", "reason": "Test"}], prices=snap.daily)
    assert len(a6["cards"][0]["week_curve"]) >= 5

    a7 = addon_bond_vs_equity_regime_atlas(prices=snap.daily)
    assert len(a7["regimes"]) >= 3

    a8 = addon_localsend_morning_brief_pusher("# Brief", tmp_path)
    assert a8["sent"] is False and Path(a8["packaged_path"]).exists()

    a9 = addon_model_drift_watchtower([0.9, 0.9, 0.9, 0.9], [0, 0, 0, 0])
    assert a9["retrain_recommended"] is True

    a10 = addon_withdrawal_sequence_simulator(order="traditional_first")
    assert len(a10["schedule"]) == 25
    assert a10["ending_total_balance"] > 0

    rendered = render_dec28_addons(tmp_path / "rendered")
    assert rendered["addon_count"] == 10
    assert Path(rendered["html_path"]).exists()
    assert Path(rendered["json_path"]).exists()


# ===========================================================================
# 10 CONNECTORS / PLUGINS
# ===========================================================================


def test_connectors_all_10(tmp_path, snap):
    assert len(SPECS) == 10

    # 1. BLS Public API (off by default + offline parser)
    c1_off = bls_public_api_macro_adapter()
    assert c1_off["enabled"] is False
    parsed_bls = parse_bls_api_payload({
        "Results": {"series": [{"seriesID": "CUSR0000SA0", "data": [{"year": "2026", "period": "M11", "value": "320.5", "latest": "true"}]}]}
    }, vintage_stamp="2026-12-12")
    assert len(parsed_bls) == 1 and parsed_bls.iloc[0]["vintage_date"] == "2026-12-12"

    # 2. Treasury Fiscal Data (off by default + offline parser)
    c2_off = treasury_fiscal_data_yield_adapter()
    assert c2_off["enabled"] is False
    parsed_tfd = parse_treasury_fiscal_yields({"data": [{"record_date": "2026-11-30", "security_desc": "Treasury Notes", "avg_interest_rate_amt": "4.15"}]})
    assert len(parsed_tfd) == 1

    # 3. CBOE VIX Term-Structure Reader
    c3_off = cboe_vix_term_structure_reader()
    assert c3_off["enabled"] is False
    c3 = cboe_vix_term_structure_reader(
        vix_csv="Date,Close\n2026-12-01,14.0\n2026-12-02,28.0\n",
        vix3m_csv="Date,Close\n2026-12-01,18.0\n2026-12-02,25.0\n",
    )
    assert c3["latest"]["term_structure"] == "backwardation"

    # 4. Decker HUD Net-Worth Bridge (off by default + rejects public hosts)
    payload = build_decker_hud_payload("2026-12-28", {"C": 60, "G": 40}, {"C": 95.2, "G": 18.5}, total_value=250_000)
    c4_off = decker_hud_net_worth_bridge(payload)
    assert c4_off["enabled"] is False and c4_off["sent"] is False
    with pytest.raises(ValueError):
        decker_hud_net_worth_bridge(payload, endpoint="https://example.com/api", enabled=False)

    # 5. TSP Share Price CSV Verifier against real snapshot
    sample_dt = snap.daily.index[-5].date().isoformat()
    sample_c = float(snap.daily["C"].iloc[-5])
    sample_g = float(snap.daily["G"].iloc[-5])
    csv_ok = f"Date,G Fund,C Fund\n{sample_dt},{sample_g},{sample_c}\n"
    c5 = tsp_share_price_csv_verifier(csv_ok, cached_prices=snap.daily)
    assert c5["verified"] is True and c5["discrepancy_count"] == 0

    # 6. ISM PMI & Regional Fed Scraper
    c6_off = ism_pmi_regional_fed_scraper()
    assert c6_off["enabled"] is False
    c6 = ism_pmi_regional_fed_scraper(offline_csvs={"dallas_fed": "date,headline\n2026-11-01,4.2\n2026-12-01,-2.1\n"})
    assert c6["row_count"] == 2

    # 7. Credit Spread HY-OAS Connector
    c7_off = credit_spread_hy_oas_connector()
    assert c7_off["enabled"] is False
    assert classify_hy_oas_stress(5.4) == "credit_stress"
    c7 = credit_spread_hy_oas_connector(observations=[{"date": "2026-12-01", "value": "3.1"}, {"date": "2026-12-02", "value": "5.2"}])
    assert c7["latest"]["regime"] == "credit_stress"

    # 8. Master Chief Morning Digest Hook
    hook_path = tmp_path / "mc-card.json"
    c8_off = master_chief_morning_digest_hook({"as_of": "2026-12-28", "signal_fund": "C"}, out_path=hook_path, enabled=False)
    assert c8_off["written"] is False and not hook_path.exists()
    c8_on = master_chief_morning_digest_hook({"as_of": "2026-12-28", "signal_fund": "C"}, out_path=hook_path, enabled=True)
    assert c8_on["written"] is True and hook_path.exists()

    # 9. Parquet Archive Exporter
    c9 = parquet_archive_exporter({"prices": snap.daily.tail(10)}, out_dir=tmp_path / "archive", version="vtest")
    assert len(c9["artifacts"]) == 1 and Path(c9["manifest_path"]).exists()

    # 10. iCalendar IFT Cutoff Notifier (.ics)
    ics_path = tmp_path / "tsp-2026.ics"
    c10 = icalendar_ift_cutoff_notifier(2026, out_path=ics_path)
    assert c10["event_count"] == 12
    assert ics_path.exists()
    assert "BEGIN:VCALENDAR" in c10["ics_content"]
    assert "BEGIN:VEVENT" in c10["ics_content"]

def test_codex_r1_fixes():
    # 1. DatetimeIndex support in check_yield_curve_interpolation
    idx_df = pd.DataFrame(
        {"ust_3m": [4.5, np.nan], "ust_2y": [4.2, 4.1], "ust_10y": [4.3, 4.2]},
        index=pd.to_datetime(["2026-11-25", "2026-11-26"]),
    )
    h15_res = check_yield_curve_interpolation(idx_df)
    assert h15_res["flagged_row_count"] == 1
    assert h15_res["flagged_rows"][0]["date"] == "2026-11-26"

    # 2. Actual Mix drawdown reflects supplied weights (100% G should have 0% drawdown)
    sc = export_monthly_scorecard_csv("2025-06", actual_weights={"G": 1.0, "C": 0.0, "S": 0.0, "I": 0.0, "F": 0.0})
    actual_row = next(r for r in sc["rows"] if r["portfolio"] == "Actual Mix")
    assert actual_row["trailing_12m_dd_pct"] == 0.0

    # 3. pro_rata withdrawal covers remaining gap from Roth when Traditional caps out
    sim = addon_withdrawal_sequence_simulator(
        traditional_balance=10_000.0,
        roth_balance=100_000.0,
        annual_spending=108_000.0,
        pension_income=0.0,
        va_tax_free_income=0.0,
        years=1,
        nominal_return=0.0,
        tax_rate_trad=0.18,
        order="pro_rata",
    )
    assert sim["shortfall_year"] is None

    # 4. Safe-harbor backtest delays switch to posting close (i+2 return) & enforces IFT budget
    dates = pd.bdate_range("2024-01-02", periods=10)
    # Day 1 drops 12% (signal at close day 1 -> posts close day 2 -> avoids day 3 drop, NOT day 2 drop)
    c_vals = [100.0, 88.0, 80.0, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0]
    g_vals = [10.0] * 10
    toy = pd.DataFrame({"C": c_vals, "G": g_vals}, index=dates)
    sh = simulate_g_fund_safe_harbor(drawdown=0.10, prices=toy, reentry_sma_days=5)
    # Must still absorb day 2 drop (88 -> 80), then be in G by day 3 (so final multiple == 0.80, not 0.88)
    assert sh["safe_harbor_strategy"]["final_multiple"] == pytest.approx(0.80, abs=1e-4)

def test_codex_r2_fixes(snap):
    # 1. assert_no_vintage_leakage checks first_published emitted by connectors/alfred.py
    leaky_fp = {
        "CPIAUCSL": pd.DataFrame({"month": ["2025-02-01"], "first_published": ["2025-03-20"], "value": [319.8]})
    }
    with pytest.raises(VintageLeakageError):
        assert_no_vintage_leakage(leaky_fp, "2025-03-15")

    # 2. audit_alfred_revision_drift aligns against default snap.bls['month']
    valid_bls = snap.bls.dropna(subset=["cpi_u_sa"])
    sample_month = str(valid_bls["month"].iloc[-1])[:7]
    sample_val = float(valid_bls["cpi_u_sa"].iloc[-1])
    init_df = pd.DataFrame({"month": [sample_month], "value": [sample_val - 0.5]})
    drift = audit_alfred_revision_drift("CPIAUCSL", initial_df=init_df)
    assert drift["available"] is True and drift["overlap_count"] == 1
    assert drift["max_abs_revision"] == pytest.approx(0.5, abs=1e-4)

    # 3. _trail_dd includes starting capital so first-month loss is counted
    synth = pd.DataFrame({
        "month": ["2025-01", "2025-02"],
        "C Fund": [-10.0, 0.0],
        "F Fund": [0.0, 0.0],
        "G Fund": [0.0, 0.0],
        "S Fund": [0.0, 0.0],
        "I Fund": [0.0, 0.0],
        "L 2040": [-5.0, 0.0],
    })
    sc = export_monthly_scorecard_csv("2025-02", monthly_df=synth, actual_weights={"C": 1.0})
    c_row = next(r for r in sc["rows"] if r["portfolio"] == "100% C Fund")
    assert c_row["trailing_12m_dd_pct"] == pytest.approx(10.0, abs=1e-3)

def test_codex_r3_fixes(tmp_path, monkeypatch, snap):
    # 1. remaining_ifts_this_month reads recorded IFT diary when entries omitted
    from datetime import date as _date

    from tsppredictor.journal_insights import record_ift

    monkeypatch.setattr("tsppredictor.paths.user_dir", lambda: tmp_path)
    record_ift(tmp_path, when=_date(2026, 12, 3), from_mix="G", to_mix="C", reason="Move 1")
    record_ift(tmp_path, when=_date(2026, 12, 10), from_mix="C", to_mix="S", reason="Move 2")
    rem = remaining_ifts_this_month("2026-12-29")
    assert rem["unrestricted_used"] == 2 and rem["unrestricted_remaining"] == 0
    assert rem["can_move_to_equities"] is False

    # 2. audit_backtest_t_plus_1_slippage rejects unavailable future posting price
    last_day = snap.daily.index[-1].date().isoformat()
    after_close_last = [{"requested_at": f"{last_day}T16:00:00-05:00", "from_fund": "G", "to_fund": "C"}]
    aud = audit_backtest_t_plus_1_slippage(after_close_last, snap.daily)
    assert aud["passed"] is False
    assert aud["audited_switches"][0]["price_unavailable"] is True
    assert aud["audited_switches"][0]["execution_price"] is None

    # 3. addon_tax_bracket_contribution_pacer warns when contribution cap is already exhausted
    pacer = addon_tax_bracket_contribution_pacer(130_000, 23_500, 4, elective_limit=23_500)
    assert pacer["match_clip_risk"] is True
    assert pacer["warning"] is not None

def test_codex_r4_fixes(tmp_path, monkeypatch, snap):
    # 1. tsp_share_price_csv_verifier returns verified=False when no cells overlap
    no_overlap = tsp_share_price_csv_verifier("Date,G Fund,C Fund\n2099-01-02,20.0,150.0\n", cached_prices=snap.daily)
    assert no_overlap["compared_cells"] == 0 and no_overlap["verified"] is False

    # 2. remaining_ifts_this_month ignores diary transfers after ref_date
    from datetime import date as _date

    from tsppredictor.journal_insights import record_ift

    monkeypatch.setattr("tsppredictor.paths.user_dir", lambda: tmp_path)
    record_ift(tmp_path, when=_date(2026, 12, 10), from_mix="G", to_mix="C", reason="Later 1")
    record_ift(tmp_path, when=_date(2026, 12, 20), from_mix="C", to_mix="S", reason="Later 2")
    rem_early = remaining_ifts_this_month("2026-12-05")
    assert rem_early["unrestricted_used"] == 0 and rem_early["unrestricted_remaining"] == 2

    # 3. 60/40 turnover is 0 when returns are 0 (not fabricated 2.0)
    flat = pd.DataFrame({
        "month": ["2025-01"], "C Fund": [0.0], "F Fund": [0.0], "G Fund": [0.0],
        "S Fund": [0.0], "I Fund": [0.0], "L 2040": [0.0],
    })
    sc = export_monthly_scorecard_csv("2025-01", monthly_df=flat)
    row_60_40 = next(r for r in sc["rows"] if r["portfolio"] == "60/40 C-F")
    assert row_60_40["turnover_pct"] == 0.0

    # 4. Deeply inverted yield curve (spread <= -0.25) is classified as flat_or_inverted_curve
    idx = pd.bdate_range("2024-01-02", periods=70)
    px = pd.DataFrame({"C": np.linspace(50, 55, 70), "F": np.linspace(20, 21, 70)}, index=idx)
    h15_inv = pd.DataFrame({"ust_10y": np.linspace(4.0, 5.0, 70), "spread_10y_3m": [-0.80] * 70}, index=idx)
    atlas = addon_bond_vs_equity_regime_atlas(prices=px, h15=h15_inv)
    regimes = {r["regime"] for r in atlas["regimes"]}
    assert regimes == {"flat_or_inverted_curve"}


def test_codex_r5_fixes(tmp_path, monkeypatch, snap):
    # 1. Pre-flight checklist budgets the proposed transfer by its posting month
    from datetime import date as _date

    from tsppredictor.dec28_pack import _default_calendar
    from tsppredictor.journal_insights import record_ift

    cal = _default_calendar()
    afternoon = datetime(2026, 12, 31, 14, 0, tzinfo=ET)
    morning = datetime(2026, 12, 31, 10, 0, tzinfo=ET)
    assert cal.posting_date(afternoon).month == 1 and cal.posting_date(afternoon).year == 2027
    assert cal.posting_date(morning) == _date(2026, 12, 31)

    votes = {"rules": "C", "ml": "C", "regimes": "C"}
    entries = [
        {"date": "2026-12-03", "fund": "C", "initial": True},
        {"date": "2026-12-10", "fund": "S"},
        {"date": "2026-12-18", "fund": "C"},
    ]
    late = addon_ift_preflight_checklist(afternoon, "C", votes, "Trend confirmed.", entries=entries, calendar=cal)
    assert late["steps"][0]["passed"] is True
    assert late["budget_month"] == "2027-01"
    assert late["posting_date"] == cal.posting_date(afternoon).isoformat()
    early = addon_ift_preflight_checklist(morning, "C", votes, "Trend confirmed.", entries=entries, calendar=cal)
    assert early["steps"][0]["passed"] is False
    assert early["budget_month"] == "2026-12"

    # Same rule when the budget comes from the recorded IFT diary
    monkeypatch.setattr("tsppredictor.paths.user_dir", lambda: tmp_path)
    record_ift(tmp_path, when=_date(2026, 12, 10), from_mix="G", to_mix="C", reason="Move 1")
    record_ift(tmp_path, when=_date(2026, 12, 18), from_mix="C", to_mix="S", reason="Move 2")
    late_diary = addon_ift_preflight_checklist(afternoon, "C", votes, "Trend confirmed.", calendar=cal)
    assert late_diary["steps"][0]["passed"] is True and late_diary["budget_month"] == "2027-01"
    early_diary = addon_ift_preflight_checklist(morning, "C", votes, "Trend confirmed.", calendar=cal)
    assert early_diary["steps"][0]["passed"] is False and early_diary["budget_month"] == "2026-12"

    # 2. Dollar drawdown is measured from the running peak balance at the trough
    lab = addon_drawdown_stress_test_lab(weights={"C": 1.0}, prices=snap.daily, portfolio_value=100_000.0)
    covid = next(s for s in lab["scenarios"] if s["episode"] == "2020_COVID")
    c = snap.daily["C Fund"] if "C Fund" in snap.daily.columns else snap.daily["C"]
    window = c.loc["2020-02-01":"2020-05-31"].dropna()
    eq = window / window.iloc[0]
    trough = pd.Timestamp(covid["trough_date"])
    peak_before = float(eq.loc[:trough].max())
    expected = 100_000.0 * (peak_before - float(eq.loc[trough]))
    assert covid["dollar_peak_to_trough"] == pytest.approx(expected, abs=0.05)
    assert covid["dollar_peak_to_trough"] > 100_000.0 * covid["max_drawdown_pct"] / 100.0


def test_codex_r6_fixes(tmp_path):
    # 1. Scorecard keeps unavailable fund history unavailable instead of reporting 0%
    sc = export_monthly_scorecard_csv("2004-12")
    l_row = next(r for r in sc["rows"] if r["portfolio"] == "L-2040")
    assert l_row["return_pct"] is None and l_row["trailing_12m_dd_pct"] is None
    assert "2004-12,L-2040,,," in sc["csv_text"]
    c_row = next(r for r in sc["rows"] if r["portfolio"] == "100% C Fund")
    assert c_row["return_pct"] is not None and c_row["trailing_12m_dd_pct"] is not None

    # A month where only G has history leaves every equity-dependent row unavailable
    early = export_monthly_scorecard_csv("1987-06")
    for row in early["rows"]:
        assert row["return_pct"] is None and row["trailing_12m_dd_pct"] is None
    assert next(r for r in early["rows"] if r["portfolio"] == "60/40 C-F")["turnover_pct"] is None

    # A missing month inside the trailing window makes the drawdown unavailable, not flat
    gap = pd.DataFrame({
        "month": ["2025-01", "2025-02", "2025-03"],
        "C Fund": [-5.0, np.nan, 1.0], "F Fund": [0.0, 0.0, 0.0], "G Fund": [0.3, 0.3, 0.3],
        "S Fund": [0.0, 0.0, 0.0], "I Fund": [0.0, 0.0, 0.0], "L 2040": [1.0, 1.0, 1.0],
    })
    gap_sc = export_monthly_scorecard_csv("2025-03", monthly_df=gap, actual_weights={"C": 1.0})
    gap_c = next(r for r in gap_sc["rows"] if r["portfolio"] == "100% C Fund")
    assert gap_c["return_pct"] == pytest.approx(1.0) and gap_c["trailing_12m_dd_pct"] is None
    gap_actual = next(r for r in gap_sc["rows"] if r["portfolio"] == "Actual Mix")
    assert gap_actual["trailing_12m_dd_pct"] is None

    # Months with full history are unchanged
    full = export_monthly_scorecard_csv("2025-06")
    assert all(r["return_pct"] is not None and r["trailing_12m_dd_pct"] is not None for r in full["rows"])

    # 2. iCalendar notifier covers the January after the calendar's projection boundary
    ics = icalendar_ift_cutoff_notifier(2031, out_path=tmp_path / "cutoffs_2031.ics")
    assert ics["event_count"] == 12
    dec = ics["events"][-1]
    assert dec["month"] == "2031-12"
    assert dec["next_reset_day"] == "2032-01-02"
    assert (tmp_path / "cutoffs_2031.ics").exists()


def test_codex_r7_fixes(snap):
    # 1. Slippage audit rejects a posting row whose destination fund price is missing
    from tsppredictor.backtest.honesty import audit_backtest_t_plus_1_slippage

    prices = snap.daily.copy()
    c_col = "C Fund" if "C Fund" in prices.columns else "C"
    post_day = prices.index[-3]
    req_day = prices.index[-4]
    prices.loc[post_day, c_col] = np.nan
    reqs = [{"requested_at": f"{req_day.date().isoformat()}T16:00:00-05:00", "from_fund": "G", "to_fund": "C"}]
    aud = audit_backtest_t_plus_1_slippage(reqs, prices.rename(columns={c_col: "C"}) if c_col != "C" else prices)
    row = aud["audited_switches"][0]
    assert row["required_posting_date"] == post_day.date().isoformat()
    assert row["price_unavailable"] is True
    assert row["execution_price"] is None and row["execution_slippage"] is None
    assert aud["passed"] is False

    # Intact prices still pass
    ok = audit_backtest_t_plus_1_slippage(reqs, snap.daily.rename(columns={c_col: "C"}) if c_col != "C" else snap.daily)
    assert ok["passed"] is True and ok["audited_switches"][0]["execution_price"] is not None

    # 2. Drift watchtower ignores unsettled (NaN) predictions
    probs = [np.nan] * 89 + [1.0]
    drift = addon_model_drift_watchtower(probs, [0] * 90)
    assert drift["settled_count"] == 1 and drift["unsettled_excluded"] == 89
    assert drift["brier_score"] == pytest.approx(1.0)
    assert drift["ece"] == pytest.approx(1.0)
    assert drift["status"] == "retrain_warranted" and drift["retrain_recommended"] is True

    none_settled = addon_model_drift_watchtower([np.nan, np.nan], [1, 0])
    assert none_settled["status"] == "insufficient_data"
    assert none_settled["brier_score"] is None and none_settled["ece"] is None

    clean = addon_model_drift_watchtower([0.65, 0.70, 0.60, 0.55], [1, 1, 1, 0])
    assert clean["settled_count"] == 4 and clean["unsettled_excluded"] == 0
    assert np.isfinite(clean["brier_score"]) and np.isfinite(clean["ece"])


def test_codex_r8_fixes():
    # iCalendar notifier rejects years that start before the calendar's observed coverage
    from datetime import date as _date

    from tsppredictor.connectors.dec28 import _default_calendar

    cal = _default_calendar()
    assert cal.first == _date(2003, 5, 31)
    with pytest.raises(ValueError, match="before the TSP calendar's first observed date"):
        icalendar_ift_cutoff_notifier(2003, calendar=cal)
    with pytest.raises(ValueError):
        icalendar_ift_cutoff_notifier(1999, calendar=cal)
    # First fully covered year and the projection boundary still produce 12 events
    assert icalendar_ift_cutoff_notifier(2004, calendar=cal)["event_count"] == 12
    assert icalendar_ift_cutoff_notifier(2031, calendar=cal)["events"][-1]["next_reset_day"] == "2032-01-02"


def test_codex_r9_feature_functions_use_default_snapshot(snap):
    as_of = snap.daily.index[-1].date().isoformat()
    ranked = rank_feature_stability_by_decade()
    assert ranked["feature_count"] > 0
    assert ranked["rankings"]

    drivers = summarize_ensemble_drivers(as_of)
    assert drivers["effective_date"] == as_of
    assert 1 <= len(drivers["top_drivers"]) <= 3
    assert drivers["summary"]


def test_codex_r9_other_default_data_paths(tmp_path, monkeypatch, snap):
    from tsppredictor.connectors.alfred import parse_observations
    from tsppredictor.vintage_replay import replay

    monkeypatch.setattr("tsppredictor.paths.user_dir", lambda: tmp_path)

    valid = snap.bls.dropna(subset=["cpi_u_sa"])
    month = str(valid["month"].iloc[-2])[:7]
    value = float(valid["cpi_u_sa"].iloc[-2])
    cached = {
        "CPIAUCSL": parse_observations({
            "observations": [{"date": f"{month}-01", "value": str(value - 0.5), "realtime_start": f"{month}-28"}]
        })
    }
    monkeypatch.setattr("tsppredictor.connectors.alfred.cache_dir", lambda: tmp_path / "cache")
    cache = tmp_path / "cache" / "alfred"
    cache.mkdir(parents=True)
    cached["CPIAUCSL"].to_csv(cache / "CPIAUCSL_first_print.csv", index=False)

    drift = audit_alfred_revision_drift("CPIAUCSL")
    assert drift["available"] is True and drift["overlap_count"] == 1
    assert drift["mean_revision"] == pytest.approx(0.5, abs=1e-4)

    replayed = replay()
    assert replayed["available"] is True and replayed["rows"]

    day = snap.daily.index[-5]
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text(
        f"Date,G Fund,C Fund\n{day.date().isoformat()},{float(snap.daily.loc[day, 'G'])},{float(snap.daily.loc[day, 'C'])}\n",
        encoding="utf-8",
    )
    verified = tsp_share_price_csv_verifier(csv_path)
    assert verified["verified"] is True and verified["compared_cells"] == 2

    atlas = addon_bond_vs_equity_regime_atlas()
    assert atlas["observations"] > 0 and atlas["regimes"]


def test_codex_r9_default_cli(tmp_path, monkeypatch):
    import json as _json

    monkeypatch.setattr("tsppredictor.paths.user_dir", lambda: tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["dec28", "--out-dir", str(tmp_path / "dec28")])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "dec28").is_dir()

    dist = tmp_path / "dist"
    (dist / "data").mkdir(parents=True)
    previous = {"fund": "G", "stance": "defensive"}
    (dist / "data" / "today.json").write_text(_json.dumps(previous), encoding="utf-8")
    monkeypatch.setenv("TSP_DIST_DIR", str(dist))

    import os as _os

    seen = []

    def fake_build():
        seen.append(_os.environ.get("TSP_DIST_DIR"))
        return {
            "today": {"fund": "C", "stance": "risk-on"},
            "meta": {"data_as_of": "2026-10-02"},
            "dist": seen[-1],
        }

    monkeypatch.setattr("tsppredictor.build.run_build", fake_build)
    diff = runner.invoke(app, ["build", "--diff"])
    assert diff.exit_code == 0, diff.output
    assert "Changed: YES" in diff.output
    assert seen[-1] != str(dist)
    assert _os.environ["TSP_DIST_DIR"] == str(dist)
    assert _json.loads((dist / "data" / "today.json").read_text(encoding="utf-8")) == previous

    normal = runner.invoke(app, ["build"])
    assert normal.exit_code == 0, normal.output
    assert "signal C" in normal.output


def test_codex_r9_enabled_connectors_with_fake_sessions(monkeypatch):
    from tsppredictor.connectors import dec28 as connectors

    class Response:
        def __init__(self, payload=None, text="", status_code=200):
            self.payload = payload
            self.text = text
            self.status_code = status_code

        def json(self):
            return self.payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class Session:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append(url)
            return self.response(url) if callable(self.response) else self.response

        def post(self, url, **kwargs):
            self.calls.append(url)
            return self.response(url) if callable(self.response) else self.response

    monkeypatch.delenv("BLS_API_KEY", raising=False)
    bls = connectors.bls_public_api_macro_adapter(
        enabled=True,
        session=Session(Response({"Results": {"series": [{"seriesID": "CUSR0000SA0", "data": [
            {"year": "2026", "period": "M11", "value": "320.5"},
            {"year": "2026", "period": "M13", "value": "319.0"},
            {"year": "2026", "period": "M10", "value": "-"},
        ]}]}})),
    )
    assert bls["enabled"] is True and bls["row_count"] == 1

    treasury = connectors.treasury_fiscal_data_yield_adapter(
        enabled=True,
        session=Session(Response({"data": [
            {"record_date": "2026-11-30", "security_desc": "Treasury Notes", "avg_interest_rate_amt": "4.15"},
            {"record_date": "2026-11-30", "avg_interest_rate_amt": "null"},
        ]})),
    )
    assert treasury["enabled"] is True and treasury["row_count"] == 1

    vix = connectors.cboe_vix_term_structure_reader(
        enabled=True,
        session=Session(lambda url: Response(text=(
            "Date,Close\n2026-12-01,18.0\n2026-12-02,25.0\n" if "VIX3M" in url
            else "Date,Close\n2026-12-01,14.0\n2026-12-02,28.0\n"
        ))),
    )
    assert vix["latest"]["term_structure"] == "backwardation"

    payload = build_decker_hud_payload("2026-12-28", {"C": 60, "G": 40}, {"C": 95.2, "G": 18.5}, total_value=250_000)
    hud = connectors.decker_hud_net_worth_bridge(payload, enabled=True, session=Session(Response({"ok": True})))
    assert hud["enabled"] is True and hud["sent"] is True

    regional = connectors.ism_pmi_regional_fed_scraper(
        enabled=True,
        session=Session(Response(text="date,headline\n2026-11-01,4.2\n2026-12-01,-2.1\n")),
    )
    assert regional["row_count"] == 6

    monkeypatch.setenv("FRED_API_KEY", "test-placeholder")
    credit = connectors.credit_spread_hy_oas_connector(
        enabled=True,
        session=Session(Response({"observations": [
            {"date": "2026-12-01", "value": "3.1"},
            {"date": "2026-12-02", "value": "."},
            {"date": "2026-12-03", "value": "5.2"},
        ]})),
    )
    assert credit["latest"]["regime"] == "credit_stress"


def test_codex_r9_internal_imports_resolve():
    import ast as _ast
    import importlib as _importlib

    import tsppredictor

    root = Path(tsppredictor.__file__).resolve().parent.parent
    files = [root / "tsppredictor" / "dec28_pack.py", *sorted((root / "tsppredictor" / "connectors").glob("*.py"))]
    missing = []
    for path in files:
        package = ".".join(path.relative_to(root).with_suffix("").parts[:-1])
        tree = _ast.parse(path.read_text(encoding="utf-8"))
        for node in _ast.walk(tree):
            if not isinstance(node, _ast.ImportFrom):
                continue
            name = node.module or ""
            if node.level:
                parts = package.split(".")
                if node.level > 1:
                    parts = parts[: -(node.level - 1)]
                name = ".".join(parts + ([name] if name else []))
            if name != "tsppredictor" and not name.startswith("tsppredictor."):
                continue
            module = _importlib.import_module(name)
            for alias in node.names:
                if alias.name == "*" or hasattr(module, alias.name):
                    continue
                try:
                    _importlib.import_module(f"{name}.{alias.name}")
                except ImportError:
                    missing.append(f"{path.relative_to(root)}:{node.lineno} {name}.{alias.name}")
    assert missing == []


@pytest.mark.parametrize("use_csv", [False, True])
def test_codex_r10_archive_rejects_filename_collisions(tmp_path, monkeypatch, use_csv):
    import builtins

    if use_csv:
        real_import = builtins.__import__

        def no_parquet(name, *args, **kwargs):
            if name in ("pyarrow", "fastparquet"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_parquet)

    frame = pd.DataFrame({"value": [1.0, 2.0]})
    for second in ("features_daily", "FEATURES-DAILY".replace("-", " "), "Features_Daily"):
        out = tmp_path / "collision"
        with pytest.raises(ValueError, match="same archive filename"):
            parquet_archive_exporter(
                {"features/daily": frame, second: frame * 2, "other": frame},
                out_dir=out,
                version="v1",
            )
        assert not out.exists()

    ok = parquet_archive_exporter(
        {"features/daily": frame, "features/monthly": frame * 2},
        out_dir=tmp_path / "distinct",
        version="v1",
    )
    paths = [Path(a["path"]) for a in ok["artifacts"]]
    assert len(set(paths)) == 2 and all(p.exists() for p in paths)
    if use_csv:
        assert all(a["format"] == "csv_fallback" for a in ok["artifacts"])


def test_codex_r11_slippage_uses_simulated_fill_date():
    from tsppredictor.backtest.honesty import audit_backtest_t_plus_1_slippage

    idx = pd.to_datetime(["2024-06-03", "2024-06-04", "2024-06-05", "2024-06-06"])
    px = pd.DataFrame({"C": [100.0, 102.0, 110.0, np.nan]}, index=idx)
    base = {"requested_at": "2024-06-03T14:00:00-04:00", "from_fund": "G", "to_fund": "C"}

    default = audit_backtest_t_plus_1_slippage([base], px)
    assert default["passed"] is True
    assert default["audited_switches"][0]["execution_price"] == pytest.approx(102.0)

    later = audit_backtest_t_plus_1_slippage(
        [{**base, "simulated_fill_date": "2024-06-05"}], px, slippage_bps=10
    )
    row = later["audited_switches"][0]
    assert later["passed"] is True
    assert row["required_posting_date"] == "2024-06-04"
    assert row["simulated_fill_date"] == "2024-06-05"
    assert row["execution_price"] == pytest.approx(110.0 * 1.001)
    assert row["execution_slippage"] == pytest.approx(0.1011)

    for fill_day in ("2024-06-06", "2024-06-07"):
        missing = audit_backtest_t_plus_1_slippage(
            [{**base, "simulated_fill_date": fill_day}], px
        )
        assert missing["passed"] is False
        assert missing["audited_switches"][0]["price_unavailable"] is True
        assert missing["audited_switches"][0]["execution_price"] is None

    # A fill date absent from the price history must not borrow a later day's price.
    from tsppredictor.calendar import TSPCalendar

    weekend = pd.DataFrame(
        {"C": [100.0, 102.0, 110.0, 112.0]},
        index=pd.to_datetime(["2024-06-06", "2024-06-07", "2024-06-10", "2024-06-11"]),
    )
    friday = {"requested_at": "2024-06-06T14:00:00-04:00", "from_fund": "G", "to_fund": "C"}
    gap = audit_backtest_t_plus_1_slippage(
        [{**friday, "simulated_fill_date": "2024-06-08"}], weekend
    )
    assert gap["passed"] is False
    assert gap["audited_switches"][0]["price_unavailable"] is True

    cal = TSPCalendar(idx)
    sparse = px.drop(pd.Timestamp("2024-06-04"))
    gap_required = audit_backtest_t_plus_1_slippage([base], sparse, calendar=cal)
    assert gap_required["passed"] is False
    assert gap_required["audited_switches"][0]["price_unavailable"] is True

    # An available later fill can still be priced when the original posting price is absent.
    later_with_gap = audit_backtest_t_plus_1_slippage(
        [{**base, "simulated_fill_date": "2024-06-05"}], sparse, calendar=cal
    )
    assert later_with_gap["passed"] is True
    assert later_with_gap["audited_switches"][0]["execution_price"] == pytest.approx(110.0)


def test_codex_r12_digest_reads_daily_build_fields(tmp_path):
    import json as _json

    out = tmp_path / "card.json"
    daily = {"schema_version": 1, "data_as_of": "2026-10-02", "fund": "C", "stance": "risk-on"}
    result = master_chief_morning_digest_hook(daily, out_path=out, enabled=True)
    card = _json.loads(out.read_text(encoding="utf-8"))
    assert result["written"] is True
    assert card["as_of"] == "2026-10-02"
    assert card["signal_fund"] == "C"
    assert card["stance"] == "risk-on"

    legacy = master_chief_morning_digest_hook({"as_of": "2026-09-30", "signal_fund": "s"})["card"]
    assert legacy["as_of"] == "2026-09-30" and legacy["signal_fund"] == "S"

    missing = master_chief_morning_digest_hook({})["card"]
    assert missing["as_of"] == "" and missing["signal_fund"] == ""


def test_codex_r12_lifecycle_benchmarks_share_custom_dates():
    idx = pd.bdate_range(end="2026-10-02", periods=600)
    values = np.linspace(10.0, 20.0, len(idx))
    df = pd.DataFrame({
        "C Fund": values,
        "L 2035": values * 2,
        "L 2040": values * 3,
        "L 2045": values * 4,
    }, index=idx)
    df.iloc[-252:, df.columns.get_loc("L 2040")] = np.nan
    df.iloc[-1 - 252, df.columns.get_loc("L 2045")] = np.nan
    # An interior missing quote does not change the return between shared endpoints.
    df.iloc[-100, df.columns.get_loc("L 2035")] = np.nan

    res = addon_lifecycle_fund_comparator(custom_weights={"C": 1.0}, raw_daily=df, windows_years=(1, 3))
    year, longer = res["windows"]
    assert year["window_start"] == idx[-253].date().isoformat()
    assert year["window_end"] == idx[-1].date().isoformat()
    expected = round(values[-1] / values[-253] - 1.0, 6)
    assert year["L 2035"] == pytest.approx(expected)
    assert year["vs_L 2035"] == pytest.approx(0.0, abs=2e-6)
    for b in ("L 2040", "L 2045"):
        assert year[b] is None
        assert f"vs_{b}" not in year
    assert longer["custom_cagr"] is None
    assert all(longer[b] is None for b in ("L 2035", "L 2040", "L 2045"))

    # Missing prices in a held fund must not be counted as flat daily returns.
    df["F Fund"] = np.nan
    zero_weight = addon_lifecycle_fund_comparator(
        custom_weights={"C": 1.0, "F": 0.0}, raw_daily=df, windows_years=(1,)
    )["windows"][0]
    assert zero_weight["custom_cagr"] == pytest.approx(year["custom_cagr"])
    df.iloc[-50, df.columns.get_loc("C Fund")] = np.nan
    missing_custom = addon_lifecycle_fund_comparator(
        custom_weights={"C": 1.0}, raw_daily=df, windows_years=(1,)
    )["windows"][0]
    assert missing_custom["custom_cagr"] is None
    assert missing_custom["L 2035"] == pytest.approx(expected)
    assert "vs_L 2035" not in missing_custom
