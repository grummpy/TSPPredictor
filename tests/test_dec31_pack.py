"""Comprehensive tests for all 40 Dec 31, 2026 TSP Predictor items (offline, zero lookahead)."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor.calendar import ET, TSPCalendar
from tsppredictor.cli import app
from tsppredictor.connectors.dec31 import (
    CONNECTOR_SPECS,
    build_decker_hud_signal_card,
    build_google_sheets_payload,
    export_google_sheets_bridge,
    fetch_fomc_statements,
    read_alfred_vintage,
    read_ice_bofa_fred_series,
    read_msci_eafe_proxy,
    read_nasdaq_data_link,
    read_sec_edgar_earnings_calendar,
    read_stooq_csv,
    read_treasury_yield_curve_xml,
)
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.dec31_pack import (
    calibration_curve,
    check_agency_match,
    classify_reason_driver,
    compare_fund_signals,
    compare_studies_board,
    compute_rolling_beta,
    count_trials,
    explain_signal_change,
    export_fold_leak_report,
    filter_stale_alarms_with_snooze,
    fold_leak_report,
    fomc_day_volatility_lens,
    generate_model_card,
    generate_signal_explainer_notebook,
    grade_paper_ifts,
    group_month_end_reasons,
    inject_trial_count_footer,
    link_evidence_sentences,
    list_stale_series,
    load_active_snoozes,
    log_paper_ift,
    macro_scorecard_with_weights,
    macro_weight_table,
    month_end_reason_summary,
    next_ift_window,
    projected_date_tooltip,
    record_trial,
    release_list_freshness_diff,
    render_date_badge_html,
    render_fomc_lens_html,
    render_glide_path_html,
    render_grouped_reasons_html,
    render_linked_evidence_html,
    render_macro_scorecard_html,
    render_rolling_beta_dashboard_html,
    render_study_comparison_html,
    render_transfer_budget_strip_html,
    report_footer,
    retirement_glide_path_comparison,
    run_seed_sweep,
    seed_band_series,
    seed_stability_band_chart_html,
    seed_stability_band_svg,
    snooze_stale_alarm,
    transfer_budget_calendar_strip,
    write_weekly_signal_digest,
)


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def real_prices(snap):
    return snap.daily[["G", "F", "C", "S", "I"]].copy()


# ===========================================================================
# Improvements 1-10
# ===========================================================================


def test_item01_evidence_sentence_source_links():
    linked = link_evidence_sentences(
        [
            "C Fund rallied on 2026-10-02 after strong tech earnings.",
            {"text": "CPI remained sticky", "series": "CPIAUCSL", "date": "2026-08"},
            {"text": "Missing future date", "series": "C", "date": "2099-01-01"},
        ]
    )
    assert len(linked) == 3
    assert linked[0]["series"] == "C"
    assert linked[0]["verified"] is True
    assert "tsp_daily_share_prices.csv#date=2026-10-02&series=C" in linked[0]["source_link"]
    assert linked[1]["series"] == "CPIAUCSL"
    assert linked[1]["source_file"] == "macro/primary/bls_cpi_unemployment_monthly.csv"
    assert linked[2]["verified"] is False

    # Regression: daily date on a weekend/missing session in an existing month must NOT verify via month fallback
    miss_day = link_evidence_sentences([{"text": "Saturday check", "series": "C", "date": "2026-10-03"}])
    assert miss_day[0]["verified"] is False

    # Regression: a row whose selected series value is blank is not a verified observation
    blank_cpi = link_evidence_sentences([{"text": "CPI gap", "series": "CPIAUCSL", "date": "2025-10"}])
    assert blank_cpi[0]["verified"] is False
    ok_cpi = link_evidence_sentences([{"text": "CPI ok", "series": "CPIAUCSL", "date": "2025-08"}])
    assert ok_cpi[0]["verified"] is True
    html_out = render_linked_evidence_html(linked)
    assert "<a href=" in html_out and "verified" in html_out


def test_item02_stale_series_snooze_with_reason(tmp_path: Path):
    store = tmp_path / "snoozes.json"
    with pytest.raises(ValueError, match="written reason"):
        snooze_stale_alarm(store, "BLS_CPI", "ok", "2027-01-15", today=date(2026, 12, 31))
    with pytest.raises(ValueError, match="must be after"):
        snooze_stale_alarm(store, "BLS_CPI", "Holiday publication delay", "2026-12-31", today=date(2026, 12, 31))

    rec = snooze_stale_alarm(
        store, "BLS_CPI", "Waiting for Jan BLS release window", "2027-01-15", today=date(2026, 12, 31)
    )
    assert rec["until"] == "2027-01-15"
    active = load_active_snoozes(store, today=date(2027, 1, 10))
    assert "BLS_CPI" in active
    # Expired after until date
    assert load_active_snoozes(store, today=date(2027, 1, 16)) == {}

    partitioned = filter_stale_alarms_with_snooze(
        [{"series": "BLS_CPI", "age_days": 45}, {"series": "FED_H15", "age_days": 35}],
        store,
        today=date(2027, 1, 10),
    )
    assert len(partitioned["snoozed"]) == 1
    assert len(partitioned["active"]) == 1
    assert partitioned["snoozed"][0]["snooze"]["reason"] == "Waiting for Jan BLS release window"


def test_item03_seed_stability_band_chart(real_prices):
    band = seed_band_series("C", 8, prices=real_prices, lookback_days=60)
    svg = seed_stability_band_svg(band, title="C Fund Seed Band")
    assert "<svg" in svg
    assert "class='seed-band'" in svg
    assert "class='signal-line'" in svg
    page = seed_stability_band_chart_html(band, title="C Fund Seed Band")
    assert "trial-footer" in page


def test_item04_transfer_budget_calendar_strip(real_prices):
    cal = TSPCalendar(real_prices.index)
    strip = transfer_budget_calendar_strip(
        "2026-09",
        [
            {"posting_date": "2026-09-03", "g_only": False},
            {"posting_date": "2026-09-15", "g_only": True},  # 2nd IFT still counts as unrestricted!
            {"posting_date": "2026-09-22", "g_only": True},  # 3rd IFT G-only allowed
        ],
        cal=cal,
    )
    assert strip["used_unrestricted"] == 2
    assert strip["remaining_unrestricted"] == 0
    assert strip["g_only_after_limit"] == 1
    assert len(strip["days"]) == 30
    html_strip = render_transfer_budget_strip_html(strip)
    assert "day-ift" in html_strip and "day-gonly" in html_strip


def test_item05_month_end_reasons_grouped():
    assert classify_reason_driver("Fed FOMC rate hike and 10y yield spike") == "rates"
    assert classify_reason_driver("Strong C Fund momentum breakout above 63d trend") == "momentum"
    assert classify_reason_driver("Hot CPI inflation print and payroll surprise") == "macro"
    assert classify_reason_driver("Rebalance before vacation") == "other"

    grouped = group_month_end_reasons(
        [
            {"date": "2026-09-04", "reason": "Yield curve steepening"},
            {"date": "2026-09-18", "reason": "Momentum rally in S Fund"},
            {"date": "2026-09-25", "reason": "CPI inflation cooled"},
        ]
    )
    assert len(grouped["rates"]) == 1
    assert len(grouped["momentum"]) == 1
    assert len(grouped["macro"]) == 1
    html_out = render_grouped_reasons_html(grouped, "2026-09")
    assert "Rates (1)" in html_out and "Momentum (1)" in html_out and "Macro (1)" in html_out


def test_item06_projected_date_tooltips(real_prices):
    cal = TSPCalendar(real_prices.index)
    obs = projected_date_tooltip("2026-10-02", cal=cal)
    assert obs["is_projected"] is False
    assert obs["label"] == "Observed"
    assert "observed" in obs["tooltip"].lower()

    proj = projected_date_tooltip("2026-11-11", cal=cal)  # Veterans Day (projected closure)
    assert proj["is_projected"] is True
    assert proj["is_business_day"] is False
    assert "projected" in proj["tooltip"].lower()
    badge = render_date_badge_html("2026-11-11", cal=cal)
    assert "badge-proj" in badge and "title=" in badge


def test_item07_macro_scorecard_weight_disclosure():
    card = macro_scorecard_with_weights()
    assert abs(card["weight_sum"] - 1.0) < 1e-4
    assert len(card["rows"]) == 5
    for row in card["rows"]:
        assert row["weight"] > 0
        assert row["weight_pct"].endswith("%")
    html_out = render_macro_scorecard_html(card)
    assert "Weight" in html_out and "%" in html_out


def test_item08_trial_count_in_every_report_footer(tmp_path: Path):
    reg = tmp_path / "runs.jsonl"
    record_trial("study-alpha", variant="v1", registry_path=reg)
    record_trial("study-alpha", variant="v2", registry_path=reg)
    foot = report_footer("study-alpha", registry_path=reg, as_of=date(2026, 12, 31))
    assert foot["trials"] == 2
    assert "Variants tried before this result: 2" in foot["text"]

    doc = inject_trial_count_footer("<html><body><p>Hi</p></body></html>", "study-alpha", registry_path=reg)
    assert "<footer class='trial-footer'>" in doc
    assert "Variants tried before this result: 2" in doc


def test_item09_fold_leakage_report_export(tmp_path: Path):
    real_folds = [
        {"fold": 1, "train_end_idx": 500, "test_start_idx": 530, "train_end": "2020-01-01", "test_start": "2020-02-15"},
        {"fold": 2, "train_end_idx": 750, "test_start_idx": 780, "train_end": "2021-01-01", "test_start": "2021-02-15"},
    ]
    res = export_fold_leak_report("walkforward-v1", tmp_path, as_of=date(2026, 12, 31), folds=real_folds, fmt="both")
    assert res["report"]["passed"] is True
    jp = Path(res["files"]["json"])
    mp = Path(res["files"]["md"])
    assert jp.exists() and jp.name == "fold-leakage-walkforward-v1-2026-12-31.json"
    assert mp.exists() and mp.name == "fold-leakage-walkforward-v1-2026-12-31.md"
    assert "PASS" in mp.read_text(encoding="utf-8")

    # Without recorded or supplied folds, must report UNVERIFIED instead of inventing passing folds
    unv = export_fold_leak_report("unknown-study", tmp_path, as_of=date(2026, 12, 31), registry_path=tmp_path / "empty.jsonl", fmt="md")
    assert unv["report"]["passed"] is False
    assert unv["report"]["status"] == "unverified"
    assert "UNVERIFIED" in Path(unv["files"]["md"]).read_text(encoding="utf-8")


def test_item10_release_list_freshness_diff():
    prev = [
        {"series": "bls_cpi", "reference_month": "2026-08", "release_date": "2026-09-11"},
        {"series": "bls_cpi", "reference_month": "2026-09", "release_date": "2026-10-14"},
        {"series": "bls_unrate", "reference_month": "2026-08", "release_date": "2026-09-04"},
    ]
    curr = [
        {"series": "bls_cpi", "reference_month": "2026-08", "release_date": "2026-09-11"},
        {"series": "bls_cpi", "reference_month": "2026-09", "release_date": "2026-10-15"},  # rescheduled
        {"series": "bls_cpi", "reference_month": "2026-10", "release_date": "2026-11-12"},  # added
    ]
    diff = release_list_freshness_diff(prev, curr)
    assert diff["has_changes"] is True
    assert len(diff["added"]) == 1
    assert len(diff["removed"]) == 1
    assert len(diff["rescheduled"]) == 1
    assert diff["unchanged_count"] == 1


# ===========================================================================
# Functions 11-20 (exact signatures + no-lookahead checks)
# ===========================================================================


def test_item11_explain_signal_change_and_no_lookahead(real_prices, snap):
    res1 = explain_signal_change("2026-08-03", "2026-09-15", prices=real_prices, macro=snap.h15)
    assert set(res1["funds"].keys()) == {"G", "F", "C", "S", "I"}
    assert len(res1["funds"]["C"]["drivers"]) >= 4

    # No-lookahead test: radically alter prices strictly after 2026-09-15
    tampered = real_prices.copy()
    tampered.loc[tampered.index > pd.Timestamp("2026-09-15"), "C"] *= 10.0
    res2 = explain_signal_change("2026-08-03", "2026-09-15", prices=tampered, macro=snap.h15)
    assert res1["funds"]["C"] == res2["funds"]["C"]


def test_item12_list_stale_series():
    stale = list_stale_series(30, as_of=date(2026, 12, 31))
    assert len(stale) > 0
    assert all(s["age_days"] > 30 for s in stale if s["age_days"] is not None)
    # With a very large threshold, none should be stale
    assert list_stale_series(10_000, as_of=date(2026, 12, 31)) == []


def test_item13_seed_band_series(real_prices):
    band = seed_band_series("S", 12, prices=real_prices, lookback_days=50)
    assert len(band) == 50
    assert list(band.columns) == ["date", "min", "median", "mean", "max", "spread", "seeds"]
    assert (band["min"] <= band["median"] + 1e-9).all()
    assert (band["median"] <= band["max"] + 1e-9).all()
    assert (band["spread"] >= 0).all()


def test_item14_next_ift_window(real_prices):
    cal = TSPCalendar(real_prices.index)
    # Before noon ET on a business day with 0 used -> same day
    w1 = next_ift_window(datetime(2026, 10, 2, 10, 30, tzinfo=ET), monthly_unrestricted_used=0, cal=cal)
    assert w1["next_unrestricted_date"] == "2026-10-02"
    assert w1["cutoff_et"] == "12:00 America/New_York"

    # After noon ET on Friday 2026-10-02 -> Monday 2026-10-05
    w2 = next_ift_window(datetime(2026, 10, 2, 13, 0, tzinfo=ET), monthly_unrestricted_used=1, cal=cal)
    assert w2["next_unrestricted_date"] == "2026-10-05"

    # 2 unrestricted IFTs already used in Oct 2026 -> resets first TSP business day of Nov 2026 (Nov 2, Monday)
    w3 = next_ift_window("2026-10-15", monthly_unrestricted_used=2, cal=cal)
    assert w3["next_unrestricted_date"] == "2026-11-02"
    assert w3["g_only_allowed"] is True

    # Far-future date beyond default 2-year calendar projection must not hang
    w4 = next_ift_window("2032-01-15", monthly_unrestricted_used=2, cal=cal)
    assert w4["next_unrestricted_date"] == "2032-02-02"
    assert w4["projected"] is True


def test_item15_macro_weight_table():
    tbl = macro_weight_table()
    assert len(tbl) == 5
    assert abs(sum(r["weight"] for r in tbl) - 1.0) < 1e-6

    custom = macro_weight_table({"yield_curve_10y_2y": 0.5, "effr_level": 0.5})
    assert abs(sum(r["weight"] for r in custom) - 1.0) < 1e-6


def test_item16_count_trials(tmp_path: Path):
    reg = tmp_path / "runs.jsonl"
    assert count_trials("my-study", registry_path=reg) == 0
    record_trial("my-study", variant="a", registry_path=reg)
    record_trial("my-study", variant="b", registry_path=reg)
    record_trial("other-study", variant="x", registry_path=reg)
    assert count_trials("my-study", registry_path=reg) == 2
    assert count_trials("other-study", registry_path=reg) == 1


def test_item17_fold_leak_report_passes_and_catches_leaks(tmp_path: Path):
    reg = tmp_path / "runs.jsonl"
    # Nonexistent study must NOT receive a synthetic PASS
    missing = fold_leak_report("nonexistent-study", registry_path=reg)
    assert missing["passed"] is False
    assert missing["status"] == "unverified"
    assert missing["fold_count"] == 0

    # Recorded clean folds in registry are loaded and verified
    record_trial(
        "wf-clean",
        variant="v1",
        folds=[
            {"fold": 1, "train_end_idx": 500, "test_start_idx": 530, "train_end": "2020-01-01", "test_start": "2020-02-15"},
            {"fold": 2, "train_end_idx": 800, "test_start_idx": 830, "train_end": "2021-03-01", "test_start": "2021-04-15"},
        ],
        registry_path=reg,
    )
    clean = fold_leak_report("wf-clean", registry_path=reg)
    assert clean["passed"] is True
    assert clean["status"] == "pass"
    assert clean["fold_count"] == 2

    leaky = fold_leak_report(
        "wf-leaky",
        folds=[
            {"fold": 1, "train_end_idx": 500, "test_start_idx": 505, "train_end": "2020-01-01", "test_start": "2020-01-08"},
            {"fold": 2, "train_end": "2021-06-01", "test_start": "2021-07-15", "max_feature_date": "2021-06-10"},
        ],
        purge=21,
    )
    assert leaky["passed"] is False
    assert leaky["failed_folds"] == 2

    # Regression: 21 calendar days (2026-09-01 -> 2026-09-22) has fewer than 21 trading sessions -> MUST FAIL
    short_sessions = fold_leak_report(
        "wf-short-sessions",
        folds=[{"fold": 1, "train_end": "2026-09-01", "test_start": "2026-09-22"}],
        purge=21,
    )
    assert short_sessions["passed"] is False
    assert "session purge+embargo gap" in short_sessions["folds"][0]["issues"][0]

    # Regression: a nonzero embargo is enforced on top of the purge (index and date folds)
    emb_idx = fold_leak_report(
        "wf-embargo-idx",
        folds=[{"fold": 1, "train_end_idx": 100, "test_start_idx": 121}],
        purge=21,
        embargo=1000,
    )
    assert emb_idx["passed"] is False
    assert "purge+embargo gap" in emb_idx["folds"][0]["issues"][0]
    emb_date = fold_leak_report(
        "wf-embargo-date",
        folds=[{"fold": 1, "train_end": "2026-08-03", "test_start": "2026-09-10"}],
        purge=21,
        embargo=10,
    )
    assert emb_date["passed"] is False
    ok_emb = fold_leak_report(
        "wf-embargo-ok",
        folds=[{"fold": 1, "train_end_idx": 100, "test_start_idx": 127}],
        purge=21,
        embargo=5,
    )
    assert ok_emb["passed"] is True

    # Sufficient trading sessions (>= 21 TSP sessions) -> PASS
    ok_sessions = fold_leak_report(
        "wf-ok-sessions",
        folds=[{"fold": 1, "train_end": "2026-08-03", "test_start": "2026-09-10"}],
        purge=21,
    )
    assert ok_sessions["passed"] is True


def test_item18_month_end_reason_summary():
    entries = [
        {"date": "2026-09-02", "reason": "Treasury yield curve inversion"},
        {"date": "2026-09-14", "reason": "C Fund momentum breakout"},
        {"date": "2026-10-01", "reason": "October entry should be excluded"},
    ]
    summary = month_end_reason_summary("2026-09", entries=entries)
    assert summary["total_entries"] == 2
    assert summary["counts"]["rates"] == 1
    assert summary["counts"]["momentum"] == 1

    # Regression: paper-trade diary entries using request_date must be included
    paper_entries = [{"request_date": "2026-09-21", "rationale": "Hot CPI inflation print"}]
    paper_sum = month_end_reason_summary("2026-09", entries=paper_entries)
    assert paper_sum["total_entries"] == 1
    assert paper_sum["counts"]["macro"] == 1


def test_item19_compare_fund_signals(real_prices):
    comp = compare_fund_signals("C", "S", 63, prices=real_prices)
    assert comp["fund_a"] == "C" and comp["fund_b"] == "S"
    assert comp["overlap_days"] == 63  # trimmed to the requested trailing window
    assert -1.0 <= comp["signal_correlation"] <= 1.0
    assert 0 <= comp["disagreement_days"] <= comp["overlap_days"]
    assert 0.0 <= comp["agreement_rate"] <= 1.0


def test_item20_calibration_curve(real_prices):
    sub = real_prices.tail(300).copy()
    cal = calibration_curve("C", bins=5, prices=sub, horizon=21)
    assert cal["fund"] == "C"
    assert cal["evaluated_days"] > 100
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert 0.0 <= cal["ece"] <= 1.0
    assert len(cal["buckets"]) == 5
    assert sum(b["count"] for b in cal["buckets"]) == cal["evaluated_days"]

    # Regression: final horizon rows have unresolved forward returns and MUST NOT be counted as 0.0 losses
    # Compare against slicing off the last 10 days vs full: evaluated_days must drop by exactly 10
    cal_shorter = calibration_curve("C", bins=5, prices=sub.iloc[:-10], horizon=21)
    assert cal["evaluated_days"] - cal_shorter["evaluated_days"] == 10
    # And total evaluated days must never exceed (valid signal rows - min_train - horizon - horizon_tail)
    assert cal["evaluated_days"] <= len(sub) - 21 - 60 - 21

    # Regression: short histories that cannot yield any purged prediction must raise, not return NaN metrics
    with pytest.raises(ValueError, match="Not enough history"):
        calibration_curve("C", bins=5, prices=real_prices.tail(110), horizon=21)


# ===========================================================================
# Add-ons 21-30
# ===========================================================================


def test_item21_signal_explainer_notebook(tmp_path: Path, real_prices):
    nb = generate_signal_explainer_notebook(
        ["2026-09-21", "2026-09-28", "2026-10-02"],
        tmp_path / "notebook",
        prices=real_prices,
    )
    assert Path(nb["index"]).exists()
    assert len(nb["pages"]) == 2
    first_page = Path(nb["output_dir"]) / nb["pages"][0]["file"]
    assert "Signal Explainer" in first_page.read_text(encoding="utf-8")


def test_item22_ift_paper_trade_diary(tmp_path: Path, real_prices):
    diary = tmp_path / "paper_ift.jsonl"
    log_paper_ift(diary, request_date="2026-07-01", from_fund="G", to_fund="C", rationale="Momentum uptrend", horizon_days=21)
    log_paper_ift(diary, request_date="2026-10-01", from_fund="C", to_fund="G", rationale="Rate volatility", horizon_days=21)

    res = grade_paper_ifts(diary, prices=real_prices, as_of=date(2026, 10, 5))
    assert res["matured_count"] == 1
    assert res["pending_count"] == 1
    assert res["graded"][0]["status"] == "graded"
    assert res["graded"][1]["status"] == "pending"


def test_item23_rolling_beta_dashboard(real_prices):
    beta = compute_rolling_beta(real_prices, windows=(63, 252))
    assert beta["benchmark"] == "C"
    assert beta["windows"]["63"]["S"]["latest_beta"] is not None
    assert beta["windows"]["252"]["I"]["latest_r2"] is not None
    html_out = render_rolling_beta_dashboard_html(beta)
    assert "Rolling Beta Dashboard" in html_out and "S vs C" in html_out


def test_item24_fomc_day_volatility_lens(real_prices):
    lens = fomc_day_volatility_lens(real_prices)
    assert lens["sample_size"] >= 10
    assert lens["funds"]["C"]["mean_fomc_day_abs_return"] is not None
    assert "Small samples" in lens["caveat"]
    html_out = render_fomc_lens_html(lens)
    assert "FOMC Day Volatility Lens" in html_out


def test_item25_retirement_glide_path_viewer():
    comp = retirement_glide_path_comparison({"C": 60, "S": 20, "I": 10, "G": 10, "F": 0}, retirement_year=2040)
    assert comp["target_l_fund"] == "L 2040"
    assert abs(sum(comp["user_mix_pct"].values()) - 100.0) < 0.1
    assert comp["user_equity_pct"] == 90.0
    html_out = render_glide_path_html(comp)
    assert "L 2040" in html_out


def test_item26_agency_match_checker():
    # Steady 5% across 26 pay periods -> captures 100% of agency match
    steady = [{"period": i, "basic_pay": 4000.0, "employee_pct": 5.0} for i in range(1, 27)]
    ok = check_agency_match(steady, annual_elective_limit=23_500.0)
    assert ok["full_match_all_periods"] is True
    assert ok["total_match_missed"] == 0.0
    assert ok["front_loading_penalty_detected"] is False

    # Front-loaded: $2,000/period hits $23,500 limit by period 12 -> loses match for periods 13-26!
    front = [{"period": i, "basic_pay": 4000.0, "employee_dollars": 2000.0} for i in range(1, 27)]
    trap = check_agency_match(front, annual_elective_limit=23_500.0)
    assert trap["full_match_all_periods"] is False
    assert trap["front_loading_penalty_detected"] is True
    assert trap["total_match_missed"] > 0


def test_item27_weekly_signal_digest_local_file(tmp_path: Path, real_prices):
    out = tmp_path / "weekly-digest.md"
    res = write_weekly_signal_digest(out, as_of=date(2026, 12, 31), prices=real_prices)
    assert res["local_only"] is True
    assert out.exists()
    # Regression: operational freshness and next IFT window must anchor to reference date (2026-12-31)
    assert res["stale_count"] > 0
    assert res["next_ift_date"] >= "2026-12-31"
    text = out.read_text(encoding="utf-8")
    assert "TSP Weekly Signal Digest" in text
    assert "Variants tried before this result" in text


def test_item28_study_comparison_board():
    board = compare_studies_board(
        {"study_id": "baseline", "trials": 3, "cagr": 0.095, "sharpe": 0.85, "max_drawdown": -0.22},
        {"study_id": "tuned-grid", "trials": 45, "cagr": 0.112, "sharpe": 0.98, "max_drawdown": -0.18},
    )
    assert board["multiple_testing_warning"] is not None
    html_out = render_study_comparison_html(board)
    assert "trials: 45" in html_out


def test_item29_seed_sweep_runner(tmp_path: Path, real_prices):
    out = tmp_path / "sweep.json"
    reg = tmp_path / "sweep_runs.jsonl"
    res = run_seed_sweep("C", seeds=8, prices=real_prices.tail(400), output_path=out, study_id="sweep-reg-test", registry_path=reg)
    assert res["device"] == "cpu"
    assert res["seed_count"] == 8
    assert out.exists()
    assert res["sharpe_summary"]["min"] <= res["sharpe_summary"]["median"] <= res["sharpe_summary"]["max"]
    # Regression: executable TSP simulator enforces <= 2 unrestricted IFTs per calendar month
    for seed_row in res["per_seed"]:
        assert seed_row["max_monthly_unrestricted_used"] <= 2
        assert "n_transfers" in seed_row
    # Regression: every evaluated seed variant is recorded in the trial registry
    assert count_trials("sweep-reg-test", registry_path=reg) == 8

    # Regression: too little history raises before running or recording any seed
    short_reg = tmp_path / "short_runs.jsonl"
    for n_rows in (50, 63, 64):
        with pytest.raises(ValueError, match="post-warmup"):
            run_seed_sweep("C", seeds=3, prices=real_prices.head(n_rows), study_id="short-sweep", registry_path=short_reg)
    assert count_trials("short-sweep", registry_path=short_reg) == 0


def test_item30_model_card_generator(tmp_path: Path, real_prices):
    reg = tmp_path / "runs.jsonl"
    record_trial(
        "tsp-core",
        variant="v1",
        folds=[{"fold": 1, "train_end_idx": 500, "test_start_idx": 530, "train_end": "2020-01-01", "test_start": "2020-02-15"}],
        registry_path=reg,
    )
    out = tmp_path / "MODEL_CARD_tsp-core.md"
    card = generate_model_card("tsp-core", output_path=out, prices=real_prices, registry_path=reg)
    assert out.exists()
    assert card["trials"] == 1
    assert card["leak_passed"] is True
    assert card["leak_status"] == "pass"
    assert "## Honest Trial Count" in out.read_text(encoding="utf-8")

    # Unrecorded study reports unverified rather than PASS
    unv = generate_model_card("unrecorded-study", prices=real_prices, registry_path=reg)
    assert unv["leak_passed"] is False
    assert unv["leak_status"] == "unverified"


# ===========================================================================
# Connectors 31-40 (all offline, zero paid keys required)
# ===========================================================================


def test_connector_specs_complete():
    assert len(CONNECTOR_SPECS) == 10


def test_item31_alfred_vintage_reader_point_in_time():
    # Two vintages for 2026-06 CPI: first print released 2026-07-15 (310.1), revised 2026-09-15 (310.8)
    # Plus a future observation 2026-08 released 2026-09-15 (311.5)
    obs = [
        {"date": "2026-06-01", "value": "310.1", "realtime_start": "2026-07-15", "realtime_end": "2026-09-14"},
        {"date": "2026-06-01", "value": "310.8", "realtime_start": "2026-09-15", "realtime_end": "9999-12-31"},
        {"date": "2026-08-01", "value": "311.5", "realtime_start": "2026-09-15", "realtime_end": "9999-12-31"},
    ]
    # As of 2026-08-01, we MUST see only the first print 310.1 and NOT the Sep revision or Aug observation!
    df_aug = read_alfred_vintage("CPIAUCSL", "2026-08-01", observations=obs)
    assert len(df_aug) == 1
    assert df_aug["value"].iloc[0] == pytest.approx(310.1)

    # As of 2026-10-01, we see the revised 310.8 and the 2026-08 observation 311.5
    df_oct = read_alfred_vintage("CPIAUCSL", "2026-10-01", observations=obs)
    assert len(df_oct) == 2
    assert df_oct.loc[df_oct["date"] == "2026-06-01", "value"].iloc[0] == pytest.approx(310.8)

    # Regression: rows without realtime_start/first_published are not treated as known on their observation date
    no_vintage = read_alfred_vintage("CPIAUCSL", "2026-06-02", observations=[{"date": "2026-06-01", "value": "310.1"}])
    assert no_vintage.empty
    mixed = read_alfred_vintage(
        "CPIAUCSL",
        "2026-08-01",
        observations=[{"date": "2026-05-01", "value": "309.0"}, *obs],
    )
    assert "2026-05-01" not in set(mixed["date"])
    assert len(mixed) == 1


def test_item32_stooq_csv_reader():
    sample = "Date,Open,High,Low,Close,Volume\n2026-10-01,5700,5720,5690,5710,1000\n2026-10-02,5710,5750,5705,5740,1200\n"
    df = read_stooq_csv("^spx", csv_text=sample)
    assert len(df) == 2
    assert df["close"].iloc[-1] == pytest.approx(5740.0)
    # Offline with no input returns empty frame cleanly
    assert read_stooq_csv("^spx", enabled=False).empty


def test_item33_nasdaq_data_link_adapter(monkeypatch):
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    missing = read_nasdaq_data_link("FRED/GDP", enabled=True)
    assert missing["status"] == "disabled_missing_key"

    payload = {
        "dataset": {
            "column_names": ["Date", "Value"],
            "data": [["2026-06-30", 28500.0], ["2026-03-31", 28100.0]],
        }
    }
    res = read_nasdaq_data_link("FRED/GDP", payload=payload)
    assert res["status"] == "ok"
    assert res["row_count"] == 2
    assert res["rows"][0]["Date"] == "2026-03-31"


def test_item34_fomc_statement_fetcher():
    sample_html = (
        "<html><body>"
        "<a href='/newsevents/pressreleases/monetary20260729a.htm'>Statement</a>"
        "<a href='/newsevents/pressreleases/monetary20260916a.htm'>Statement</a>"
        "</body></html>"
    )
    # Regression: without fetched statement bodies, calendar links expose metadata with unavailable text/scores
    meta_only = fetch_fomc_statements(html_text=sample_html, enabled=False)
    assert len(meta_only) == 2
    assert meta_only[0]["body_fetched"] is False
    assert meta_only[0]["text"] is None
    assert meta_only[0]["hawkish_score"] is None

    # With statement bodies supplied offline, scores reflect the actual statement body text
    stmts = fetch_fomc_statements(
        html_text=sample_html,
        statement_bodies={
            "2026-07-29": "<p>Inflation remains elevated and policy stays restrictive after tightening.</p>",
            "2026-09-16": "<p>The Committee decided to cut rates to support slowing labor markets.</p>",
        },
    )
    assert stmts[0]["body_fetched"] is True
    assert stmts[0]["hawkish_score"] > stmts[0]["dovish_score"]
    assert stmts[1]["dovish_score"] > stmts[1]["hawkish_score"]


def test_item35_treasury_yield_curve_xml_reader():
    sample_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata"
          xmlns:d="http://schemas.microsoft.com/ado/2007/08/dataservices">
      <entry><content><m:properties>
        <d:NEW_DATE>2026-10-02T00:00:00</d:NEW_DATE>
        <d:BC_3MONTH>4.10</d:BC_3MONTH>
        <d:BC_2YEAR>3.80</d:BC_2YEAR>
        <d:BC_10YEAR>4.25</d:BC_10YEAR>
        <d:BC_30YEAR>4.50</d:BC_30YEAR>
      </m:properties></content></entry>
    </feed>"""
    df = read_treasury_yield_curve_xml(xml_text=sample_xml)
    assert len(df) == 1
    assert df["slope_10y_2y"].iloc[0] == pytest.approx(0.45)
    assert df["slope_10y_3m"].iloc[0] == pytest.approx(0.15)
    # Offline fallback to bundled H.15 works too
    fb = read_treasury_yield_curve_xml(fallback_snapshot=True)
    assert len(fb) > 100


def test_item36_ice_bofa_fred_series():
    sample = "DATE,BAMLH0A0HYM2\n2026-10-01,3.25\n2026-10-02,.\n2026-10-05,3.31\n"
    df = read_ice_bofa_fred_series("BAMLH0A0HYM2", csv_text=sample)
    assert len(df) == 2
    assert df["value"].iloc[-1] == pytest.approx(3.31)
    assert "F Fund" in df["label"].iloc[0]


def test_item37_msci_eafe_proxy_reader():
    sample = "Date,Close\n2026-10-01,80.0\n2026-10-02,80.8\n"
    df = read_msci_eafe_proxy("EFA", csv_text=sample)
    assert len(df) == 2
    assert df["daily_return"].iloc[-1] == pytest.approx(0.01)
    assert "I Fund" in df["label"].iloc[0]


def test_item38_sec_edgar_earnings_calendar():
    payload = {
        "filings": {
            "recent": {
                "form": ["10-Q", "8-K", "4", "10-K", "10-Q"],
                "filingDate": ["2026-10-20", "2026-10-21", "2026-10-21", "2026-10-22", "2026-10-22"],
            }
        }
    }
    res = read_sec_edgar_earnings_calendar(payload=payload, window_days=5)
    assert res["status"] == "ok"
    assert res["total_filings"] == 4  # Form 4 excluded
    assert res["peak_density"] == 4


def test_item39_google_sheets_export_bridge(tmp_path: Path):
    signals = [{"date": "2026-10-02", "fund": "C", "signal": 0.42, "delta": 0.05, "top_driver": "21d_momentum"}]
    payload = build_google_sheets_payload(signals)
    assert payload["majorDimension"] == "ROWS"
    assert len(payload["values"]) == 2

    staged = tmp_path / "sheets_payload.json"
    res = export_google_sheets_bridge(signals, output_path=staged, enabled=False)
    assert res["status"] == "offline_staged"
    assert res["sent"] is False
    assert staged.exists()


def test_item40_decker_hud_signal_card_feed(tmp_path: Path, real_prices):
    out = tmp_path / "hud_card.json"
    card = build_decker_hud_signal_card(prices=real_prices, as_of=date(2026, 9, 15), output_path=out)
    assert card["schema"] == "decker-hud.tsp-signal-card.v1"
    assert card["as_of"] <= "2026-09-15"
    assert card["top_fund"] in {"G", "F", "C", "S", "I"}
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["top_fund"] == card["top_fund"]

    # Regression: HUD freshness and next_ift_window anchor to reference date when snapshot is older
    later = build_decker_hud_signal_card(prices=real_prices, as_of=date(2026, 12, 31))
    assert later["reference_date"] == "2026-12-31"
    assert later["stale_series_count"] > 0
    assert later["next_ift_window"]["date"] >= "2026-12-31"


# ===========================================================================
# CLI Integration Smoke Tests
# ===========================================================================


def test_dec31_cli_commands(tmp_path: Path):
    runner = CliRunner()
    r1 = runner.invoke(app, ["dec31", "macro-weights"])
    assert r1.exit_code == 0, r1.stdout
    assert "yield_curve_10y_2y" in r1.stdout

    r2 = runner.invoke(app, ["dec31", "next-ift", "2026-10-15", "--used", "2"])
    assert r2.exit_code == 0, r2.stdout
    assert "2026-11-02" in r2.stdout

    hud_out = tmp_path / "cli_hud.json"
    r3 = runner.invoke(app, ["dec31", "hud-card", "--out", str(hud_out)])
    assert r3.exit_code == 0, r3.stdout
    assert hud_out.exists()


def test_item07_cpi_yoy_uses_calendar_month_and_skips_missing_prior():
    from tsppredictor import dec31_pack as d31

    scores = d31._derive_offline_macro_scores()
    expected = (334.131 / 323.291 - 1.0) * 100.0
    assert scores["cpi_yoy_inflation"] == pytest.approx(max(-1.0, min(1.0, (2.5 - expected) / 3.0)), abs=1e-9)

    snap = load_snapshot()
    bls = snap.bls.copy()
    bls.loc[bls["month"].astype(str).str[:7] == "2025-08", "cpi_u_sa"] = float("nan")

    class _Snap:
        pass

    fake = _Snap()
    fake.h15 = snap.h15
    fake.bls = bls
    fake.gpr_daily = snap.gpr_daily
    orig = d31.load_snapshot
    d31.load_snapshot = lambda: fake
    try:
        missing = d31._derive_offline_macro_scores()
    finally:
        d31.load_snapshot = orig
    assert "cpi_yoy_inflation" not in missing


def test_fold_leak_boundary_label_overlap_fails():
    boundary = fold_leak_report(
        "wf-boundary",
        folds=[{"fold": 1, "train_end_idx": 100, "test_start_idx": 121}],
        purge=21,
        embargo=0,
    )
    assert boundary["passed"] is False
    strict = fold_leak_report(
        "wf-boundary-ok",
        folds=[{"fold": 1, "train_end_idx": 100, "test_start_idx": 122}],
        purge=21,
        embargo=0,
    )
    assert strict["passed"] is True


def test_paper_trade_missing_endpoint_price_is_ungraded(tmp_path: Path, real_prices):
    diary = tmp_path / "paper_ift.jsonl"
    log_paper_ift(diary, request_date="2026-07-01", from_fund="G", to_fund="C", rationale="Momentum uptrend", horizon_days=21)
    prices = real_prices.copy()
    entry_pos = prices.index.searchsorted(pd.Timestamp("2026-07-01"), side="left")
    prices.iloc[entry_pos + 21, prices.columns.get_loc("C")] = float("nan")
    res = grade_paper_ifts(diary, prices=prices, as_of=date(2026, 10, 5))
    assert res["graded"][0]["status"] == "ungraded_missing_price"
    assert res["graded"][0]["won"] is None
    assert res["matured_count"] == 0
    assert res["hit_rate"] is None


def test_compare_fund_signals_limited_to_requested_window(real_prices):
    comp = compare_fund_signals("C", "S", 63, prices=real_prices)
    assert comp["overlap_days"] <= 63
    assert comp["overlap_days"] >= 60
    short = compare_fund_signals("C", "S", 21, prices=real_prices)
    assert short["overlap_days"] <= 21
    assert short["start_date"] > comp["start_date"]


def test_treasury_fallback_matches_xml_schema():
    fb = read_treasury_yield_curve_xml(fallback_snapshot=True)
    assert list(fb.columns) == ["date", "bc_3month", "bc_2year", "bc_10year", "bc_30year", "slope_10y_2y", "slope_10y_3m"]
    assert len(fb) > 100
    assert fb["bc_10year"].notna().any()
    empty = read_treasury_yield_curve_xml()
    assert list(empty.columns) == list(fb.columns)


def test_annual_freshness_uses_period_end_month():
    stale = list_stale_series(30, as_of=date(2026, 12, 31))
    annual = [s for s in stale if s["series"] == "TSP_ANNUAL_RETURNS"]
    assert annual, "partial-year 2026 annual row ends 2026-09, which is more than 30 days before 2026-12-31"
    assert annual[0]["last_date"] == "2026-09-30"


def test_operational_ift_window_respects_close_and_noon(real_prices, tmp_path: Path):
    from tsppredictor.connectors.dec31 import build_decker_hud_signal_card as hud

    # Date-only as_of is a closing-price date: same-day noon cutoff already passed.
    card = hud(prices=real_prices, as_of=date(2026, 10, 2))
    assert card["next_ift_window"]["date"] == "2026-10-05"
    digest = write_weekly_signal_digest(tmp_path / "d.md", as_of=date(2026, 10, 2), prices=real_prices)
    assert digest["next_ift_date"] == "2026-10-05"

    # Explicit ET datetime keeps its time of day.
    morning = hud(prices=real_prices, as_of=datetime(2026, 10, 2, 10, 0, tzinfo=ET))
    assert morning["next_ift_window"]["date"] == "2026-10-02"
    afternoon = hud(prices=real_prices, as_of=datetime(2026, 10, 2, 13, 0, tzinfo=ET))
    assert afternoon["next_ift_window"]["date"] == "2026-10-05"


def test_explain_signal_change_keeps_macro_as_context_only(real_prices):
    flat = real_prices.copy()
    macro = pd.DataFrame(
        {
            "date": flat.index,
            "effr": [1.0 + (i / max(len(flat) - 1, 1)) for i in range(len(flat))],
        }
    )
    res = explain_signal_change(flat.index[-30].date(), flat.index[-1].date(), prices=flat, macro=macro)
    for info in res["funds"].values():
        assert all(not str(d["driver"]).startswith("macro_") for d in info["drivers"])
        assert not str(info["top_driver"]).startswith("macro_")
    assert any(c["series"] == "effr" for c in res["macro_context"])
    assert all(c["used_by_signal"] is False for c in res["macro_context"])


def test_calibration_sigmoid_is_stable_for_extreme_z():
    idx = pd.bdate_range("2024-01-02", periods=260)
    base = pd.Series(100.0, index=idx)
    prices = pd.DataFrame({f: base.copy() for f in ("G", "F", "C", "S", "I")})
    # Nearly constant history, then a sharp drop so later z-scores are largely negative.
    prices["C"] = [100.0 + 1e-6 * (i % 3) for i in range(200)] + [100.0 * (0.97 ** (i + 1)) for i in range(60)]
    prices["G"] = [100.0 * (1.0001 ** i) for i in range(260)]
    cal = calibration_curve("C", bins=5, prices=prices, horizon=21)
    assert cal["evaluated_days"] > 0
    assert 0.0 <= cal["brier_score"] <= 1.0


def test_front_loading_detected_when_later_contributions_are_zero():
    periods = [{"period": i, "basic_pay": 4000.0, "employee_dollars": 2350.0} for i in range(1, 11)]
    periods += [{"period": i, "basic_pay": 4000.0, "employee_dollars": 0.0} for i in range(11, 27)]
    res = check_agency_match(periods, annual_elective_limit=23_500.0)
    assert res["front_loading_penalty_detected"] is True
    assert res["total_match_missed"] > 0


def test_paper_trade_before_price_history_is_ungraded(tmp_path: Path, real_prices):
    diary = tmp_path / "paper_ift.jsonl"
    log_paper_ift(diary, request_date="2020-03-02", from_fund="G", to_fund="C", rationale="Older diary entry", horizon_days=21)
    prices = real_prices.loc["2026-01-01":]
    assert len(prices) > 30
    res = grade_paper_ifts(diary, prices=prices, as_of=date(2026, 10, 5))
    assert res["graded"][0]["status"] == "ungraded_before_history"
    assert res["matured_count"] == 0
    assert res["hit_rate"] is None


def test_compare_identical_funds_does_not_crash(real_prices):
    comp = compare_fund_signals("C", "C", 63, prices=real_prices)
    assert comp["fund_a"] == "C" and comp["fund_b"] == "C"
    assert comp["overlap_days"] == 63
    assert comp["signal_correlation"] == 1.0
    assert comp["return_correlation"] == 1.0
    assert comp["disagreement_days"] == 0
    assert comp["agreement_rate"] == 1.0


def test_seed_sweep_sharpe_is_excess_over_g(tmp_path: Path, real_prices):
    reg = tmp_path / "g_sweep.jsonl"
    res = run_seed_sweep("G", seeds=4, prices=real_prices.tail(400), study_id="g-sweep", registry_path=reg)
    assert res["seed_count"] == 4
    for row in res["per_seed"]:
        assert row["sharpe"] == 0.0
    assert res["sharpe_summary"]["max"] == 0.0
