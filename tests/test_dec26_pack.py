"""Dec 26 idea pack on the bundled real snapshot. Educational only, not advice."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import dec26_pack as d
from tsppredictor.backtest.walkforward import one_hot, simulate_targets
from tsppredictor.calendar import TSPCalendar
from tsppredictor.cli import app
from tsppredictor.connectors import dec26 as c
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.features.pipeline import build_features
from tsppredictor.monthly_history import retired_lfund_stitching_check
from tsppredictor.provenance import require_snapshot_manifest, verify_snapshot_manifest
from tsppredictor.studies import regime_confidence_bands

ET = ZoneInfo("America/New_York")
TODAY = date(2026, 12, 26)


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[["G", "F", "C", "S", "I"]]


def test_ift_quota_guardrail_blocks_third_unrestricted(prices):
    n = 80
    dates = prices.index[:n]
    targets = np.full((n, 5), np.nan)
    targets[0] = one_hot("C")
    # Three switches inside one month: only two unrestricted posts may land.
    targets[5] = one_hot("S")
    targets[10] = one_hot("I")
    targets[15] = one_hot("C")
    sim = simulate_targets(dates, targets, lag=1, enforce_ift=True, initial=one_hot("G"), prices=prices.iloc[:n])
    audit = d.ift_quota_audit(sim)
    assert audit["ok"] and audit["max_unrestricted"] <= 2
    d.assert_ift_quota(sim)


def test_noon_cutoff_lag_and_delay_impact(prices, snap):
    cal = TSPCalendar(snap.daily.index)
    before = d.noon_cutoff_lag(datetime(2026, 10, 5, 11, 59, tzinfo=ET), cal)
    after = d.noon_cutoff_lag(datetime(2026, 10, 5, 12, 0, tzinfo=ET), cal)
    assert before["lag"] == 1 and after["lag"] == 2
    impact = d.simulateCutoffDelayImpact([{"date": "2020-03-16", "fund": "C"}], prices)
    assert impact["n_signals"] == 1
    assert "drag_bps" in impact


def test_vintage_gate_hides_unreleased_cpi(snap):
    gated = d.gate_bls_as_of(snap.bls, date(2020, 3, 16))
    month = gated["month"].astype(str).str.slice(0, 7)
    # March 2020 CPI was released in April, so it must be blank on March 16.
    row = gated.loc[month == "2020-03"]
    assert row.empty or pd.isna(row["cpi_u_sa"]).all()
    audit = d.auditMacroFeatureVintage("2020-03-16")
    assert audit["ok"] and audit["as_of"] == "2020-03-16"


def test_small_sample_regime_bands():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0, 0.01, size=50))
    labels = pd.Series(["tiny"] * 12 + ["wide"] * 38)
    rows = {r["regime"]: r for r in regime_confidence_bands(rets, labels, min_n=30, n_boot=200, seed=0)}
    assert rows["tiny"]["small_sample"] is True
    assert rows["wide"]["small_sample"] is False
    assert rows["tiny"]["ci90_low"] <= rows["tiny"]["mean"] <= rows["tiny"]["ci90_high"]
    again = regime_confidence_bands(rets, labels, min_n=30, n_boot=200, seed=0)
    assert again[0]["ci90_low"] == rows[again[0]["regime"]]["ci90_low"]


def test_manifest_hash_startup():
    report = verify_snapshot_manifest()
    assert report["ok"] is True
    assert require_snapshot_manifest()["ok"] is True
    packed = d.verify_snapshot_hashes()
    assert packed["ok"] is True


def test_retired_lfund_stitching_real(snap):
    result = retired_lfund_stitching_check(snap.retired, snap.monthly)
    assert result["ok"] is True
    assert len(result["handoffs"]) == 3
    assert all(h["ok"] for h in result["handoffs"])


def test_journal_bias_tagging(prices):
    tagged = d.tag_journal_bias({"date": "2020-03-16", "fund": "G", "reason": "panic, moving all G"})
    assert "panic_g_move" in tagged["tags"]
    scored = d.journal_bias_cost(
        [{"date": "2020-03-16", "fund": "G", "reason": "panic sell", "confidence": 0.2}],
        prices,
    )
    assert scored["n_tagged_complete"] == 1
    from tsppredictor.journal_insights import tag_reflection_bias
    from tsppredictor.reflection import tag_decision_bias

    assert tag_reflection_bias({"reason": "FOMO chase", "fund": "C"})["tags"]
    assert tag_decision_bias({"reason": "headline said sell", "fund": "G"})["tags"]


def test_ensemble_disagreement_banner():
    quiet = d.ensemble_disagreement("C", "C", "C")
    loud = d.ensemble_disagreement("C", "G", "S")
    assert quiet["disagree"] is False and quiet["banner"] == ""
    assert loud["disagree"] is True and "disagreement" in loud["banner"].lower()
    from tsppredictor.daily_lab import ensemble_disagreement_banner

    assert ensemble_disagreement_banner("C", "G", "F")["disagree"] is True


def test_gpr_decay_half_life_and_feature(prices, snap):
    z = pd.Series([0.0, 3.0, 0.0, 0.0, 0.0])
    decay = d.gpr_decay_curve(z, half_life=2.0)
    assert decay.iloc[1] == 3.0
    assert decay.iloc[3] == pytest.approx(1.5, rel=1e-6)
    feats = build_features(prices.iloc[:500], snap.h15, snap.bls, snap.gpr_daily, snap.events)
    assert "gpr_decay" in feats.columns
    assert feats["gpr_decay"].notna().sum() > 100


def test_lockfile_header_and_report_stamp():
    header = d.lockfile_header(0)
    assert header["seed"] == 0 and header["package_version"]
    assert header["lockfile_sha256"] and "numpy" in header["packages"]
    stamped = d.stamp_report_payload({"schema_version": 1}, seed=0)
    assert stamped["reproducibility"]["seed"] == 0


def test_named_functions_on_snapshot(snap, prices, tmp_path):
    budget = d.checkIftBudgetRemaining(
        "2026-03",
        [
            {"month": "2026-03", "accepted": True, "counted_as_unrestricted": True, "target": "C"},
            {"month": "2026-03", "accepted": True, "counted_as_unrestricted": True, "target": "S"},
            {"month": "2026-03", "accepted": True, "counted_as_unrestricted": False, "target": "G"},
        ],
    )
    assert budget["unrestricted_remaining"] == 0 and budget["g_only_after_limit"] == 1
    ranks = d.rankDrawdownRecoveryWindows(snap.monthly)
    assert ranks and ranks[0]["depth"] <= 0
    curve = d.buildYieldCurveInversionRegimeTable(snap.h15)
    assert curve and curve[-1]["regime_10y_2y"] in {"inverted", "flat", "normal"}
    brief = d.exportDailyLabSummaryJson("2026-10-05", dest=tmp_path / "hud.json")
    assert brief["schema_version"] == 1 and brief["kind"] == "tsp_daily_lab_summary"
    shock = d.stressTestInflationShock({"G": 0.4, "C": 0.6}, 30)
    assert shock["n_episodes"] >= 1
    stale = d.detectSnapshotStalenessBySource(today=TODAY)
    assert any(r["path"] == "tsp_daily_share_prices.csv" for r in stale)
    check = d.generateMonthlyRebalanceChecklist({"G": 1.0}, currentMix={"C": 1.0}, month="2026-03", trade_log=[])
    assert check["consumes_unrestricted_ift"] is True
    blocked = d.generateMonthlyRebalanceChecklist(
        {"C": 1.0},
        currentMix={"G": 1.0},
        month="2026-03",
        trade_log=[
            {"month": "2026-03", "accepted": True, "counted_as_unrestricted": True},
            {"month": "2026-03", "accepted": True, "counted_as_unrestricted": True},
        ],
    )
    assert blocked["allowed"] is False


def test_journal_adherence_alpha(tmp_path, prices):
    from tsppredictor.journal import append_entry, new_entry

    path = tmp_path / "journal.jsonl"
    append_entry(path, new_entry(decision_date="2020-03-16", fund="G", reason="hold", confidence=0.4))
    scored = d.scoreJournalAdherenceAlpha(path)
    assert scored["n"] == 1


def test_addon_pages(snap, tmp_path, prices):
    assert "12:00 PM ET" in d.ift_calendar_cutoff_desk("2026-12")
    assert "2020-03-16" in d.vintage_replay_timemachine("2020-03-16", snap)
    assert "Macro Regime Weather Map" in d.macro_regime_weather_map(snap)
    assert "Decision Journal" in d.decision_journal_notebook([], prices)
    assert "L 2050" in d.lfund_glidepath_studio()
    leak = d.lookahead_leak_detector(lambda px: px[["C"]].pct_change(), prices, loc=400)
    assert leak["ok"] is True
    poisoned_fail = d.lookahead_leak_detector(lambda px: px[["C"]].cumsum(), prices, loc=400)
    # cumsum of future poison changes the future, not the past row
    assert poisoned_fail["ok"] is True
    assert "MANIFEST" in d.provenance_citation_exporter() or "sha256" in d.provenance_citation_exporter().lower()
    plan = d.contribution_planner(age=61, year=2026)
    assert plan["employee_cap"] == 24500 + 11250
    assert "2008" in d.drawdown_sleep_test({"C": 1.0}, snap=snap)
    written = d.write_addon_pages(tmp_path, snap)
    assert "ift-calendar.html" in written and (tmp_path / "lookahead-leak.json").exists()


def test_connectors_off_by_default_and_local(tmp_path, snap):
    assert c.call("alfred_pit")["ran"] is False
    with pytest.raises(ValueError):
        c.call("alfred_pit", enabled=True, params={"api_key": "nope"})
    g = c.call("gfund_rate_estimator", enabled=True, params={"h15": snap.h15})
    assert g["ran"] and g["data"]["preview_monthly_avg_10y"] > 0
    ics = c.call("ift_ics_reminders", enabled=True, params={"year": 2026, "month": 12, "path": str(tmp_path / "ift.ics")})
    assert ics["data"]["events"] >= 1 and (tmp_path / "ift.ics").read_text().startswith("BEGIN:VCALENDAR")
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    exported = c.call("parquet_duckdb_export", enabled=True, params={"features": frame, "dest": str(tmp_path / "exp")})
    assert Path(exported["data"]["csv"]).exists()
    hud = c.call(
        "hud_retirement_bridge",
        enabled=True,
        params={"path": str(tmp_path / "hud.json"), "as_of": "2026-10-05"},
    )
    assert hud["data"]["read_only"] is True
    nber = c.call("nber_cycle_watcher", enabled=True)
    assert nber["data"]["local_rows"] >= 30
    bad = pd.DataFrame({"date": ["2026-01-01"], "GPRD": [1.0]})
    with pytest.raises(ValueError):
        c.call("gpr_feed", enabled=True, fetch=lambda _p: bad)


def test_cli_hash_gate_and_dec26_commands(tmp_path):
    runner = CliRunner()
    version = runner.invoke(app, ["version"])
    assert version.exit_code == 0
    leak = runner.invoke(app, ["lookahead-leak", "--loc", "400"])
    assert leak.exit_code == 0, leak.output
    out = runner.invoke(app, ["dec26-addons", "--out", str(tmp_path / "addons")])
    assert out.exit_code == 0, out.output
    assert (tmp_path / "addons" / "ift-calendar.html").exists()


def test_lookahead_detector_on_real_features(snap, prices):
    def features_fn(px):
        return build_features(px, snap.h15, snap.bls, snap.gpr_daily, snap.events)

    result = d.lookahead_leak_detector(features_fn, prices, loc=400)
    assert result["ok"] is True, result


# ---------------------------------------------------------------- review fixes (Codex on 6de47ea)
def test_recovery_uses_months_after_the_recession(snap):
    ranks = {(r["fund"], r["peak"]): r for r in d.rankDrawdownRecoveryWindows(snap.monthly)}
    # Both bundled recessions recover well after the NBER trough.
    c_gfc = ranks[("C", "2007-12")]
    assert c_gfc["trough"] == "2009-06"
    assert c_gfc["months_to_recovery"] == 36 and c_gfc["recovery_month"] == "2012-02"
    c_covid = ranks[("C", "2020-02")]
    assert c_covid["months_to_recovery"] == 4 and c_covid["recovery_month"] == "2020-07"
    c_dotcom = ranks[("C", "2001-03")]
    assert c_dotcom["months_to_recovery"] == 39 and c_dotcom["recovery_month"] == "2004-12"
    # Depth is still measured inside the recession window only.
    assert c_gfc["depth"] == pytest.approx(-0.487747, abs=1e-6)


def test_recovery_stays_none_when_history_never_regains_peak():
    monthly = pd.DataFrame(
        {
            "month": ["2007-12", "2008-01", "2008-02", "2008-03", "2008-04"],
            "C Fund": [0.0, -10.0, -10.0, 5.0, 5.0],
        }
    )
    rows = [r for r in d.rankDrawdownRecoveryWindows(monthly) if r["fund"] == "C" and r["peak"] == "2007-12"]
    assert rows and rows[0]["months_to_recovery"] is None and rows[0]["recovery_month"] is None


def test_recovery_found_after_recession_in_synthetic_history():
    monthly = pd.DataFrame(
        {
            "month": ["2020-02", "2020-03", "2020-04", "2020-05", "2020-06"],
            "C Fund": [0.0, -20.0, 0.0, 10.0, 20.0],
        }
    )
    rows = [r for r in d.rankDrawdownRecoveryWindows(monthly) if r["fund"] == "C" and r["peak"] == "2020-02"]
    assert rows
    # Wealth: Feb 1.0, Mar 0.8, Apr 0.8, May 0.88, Jun 1.056. March trough back to 1.0 in June.
    assert rows[0]["months_to_recovery"] == 3 and rows[0]["recovery_month"] == "2020-06"


def _sleep_rows(html_text):
    import re as _re

    rows = []
    for tr in _re.findall(r"<tr>(.*?)</tr>", html_text)[1:]:
        rows.append(_re.findall(r"<td>(.*?)</td>", tr))
    return rows


def test_sleep_test_reports_portfolio_drawdown_not_terminal_return(snap):
    html_text = d.drawdown_sleep_test({"C": 1.0}, snap=snap)
    rows = {r[0]: r for r in _sleep_rows(html_text)}
    header = __import__("re").findall(r"<th>(.*?)</th>", html_text)
    dd_col = header.index("mix_drawdown")
    total_col = header.index("mix_total_return")
    covid = rows["2020"]
    # 100% C fell about 33.83% peak to trough in 2020 even though the window ended up +4.37%.
    assert float(covid[dd_col]) == pytest.approx(-0.3383, abs=5e-4)
    assert float(covid[total_col]) == pytest.approx(0.0437, abs=5e-4)
    assert float(rows["2008"][dd_col]) == pytest.approx(-0.5522, abs=5e-4)
    for row in rows.values():
        assert float(row[dd_col]) <= 0.0


def test_sleep_test_mixed_allocation_path(snap):
    html_text = d.drawdown_sleep_test({"G": 0.4, "C": 0.6}, snap=snap)
    header = __import__("re").findall(r"<th>(.*?)</th>", html_text)
    rows = {r[0]: r for r in _sleep_rows(html_text)}
    dd_col = header.index("mix_drawdown")
    dollars_col = header.index("drawdown_dollars")
    assert float(rows["2020"][dd_col]) == pytest.approx(-0.2025, abs=5e-4)
    assert float(rows["2020"][dollars_col]) < 0


def _two_account_log():
    from datetime import datetime

    from tsppredictor.rules.ift import TransferBook

    cal = TSPCalendar(load_snapshot().daily.index)
    book = TransferBook(cal)
    book.request("civilian", datetime(2026, 3, 3, 10, tzinfo=ET), "C")
    book.request("uniformed", datetime(2026, 3, 3, 10, tzinfo=ET), "S")
    return book.log


def test_ift_budget_is_scoped_to_one_account():
    log = _two_account_log()
    civ = d.checkIftBudgetRemaining("2026-03", log, account="civilian")
    uni = d.checkIftBudgetRemaining("2026-03", log, account="uniformed")
    assert civ["unrestricted_used"] == 1 and civ["unrestricted_remaining"] == 1
    assert uni["unrestricted_used"] == 1 and uni["unrestricted_remaining"] == 1
    mixed = d.checkIftBudgetRemaining("2026-03", log)
    assert mixed["account_required"] is True
    assert mixed["accounts"]["civilian"]["unrestricted_remaining"] == 1
    assert mixed["accounts"]["uniformed"]["unrestricted_remaining"] == 1
    assert mixed["unrestricted_remaining"] == 1


def test_rebalance_checklist_does_not_pool_account_quotas():
    log = _two_account_log()
    for account in ("civilian", "uniformed"):
        check = d.generateMonthlyRebalanceChecklist(
            {"S": 1.0} if account == "civilian" else {"C": 1.0},
            currentMix={"C": 1.0} if account == "civilian" else {"S": 1.0},
            month="2026-03",
            trade_log=log,
            account=account,
        )
        assert check["allowed"] is True
        assert check["budget"]["unrestricted_remaining"] == 1
    mixed = d.generateMonthlyRebalanceChecklist(
        {"S": 1.0}, currentMix={"C": 1.0}, month="2026-03", trade_log=log
    )
    assert mixed["allowed"] is True
    assert any("separate monthly quotas" in step for step in mixed["steps"])


def test_ift_budget_blocks_only_when_that_account_is_exhausted():
    from datetime import datetime

    from tsppredictor.rules.ift import TransferBook

    cal = TSPCalendar(load_snapshot().daily.index)
    book = TransferBook(cal)
    book.request("civilian", datetime(2026, 3, 3, 10, tzinfo=ET), "C")
    book.request("civilian", datetime(2026, 3, 4, 10, tzinfo=ET), "S")
    book.request("uniformed", datetime(2026, 3, 3, 10, tzinfo=ET), "I")
    civ = d.generateMonthlyRebalanceChecklist(
        {"I": 1.0}, currentMix={"S": 1.0}, month="2026-03", trade_log=book.log, account="civilian"
    )
    uni = d.generateMonthlyRebalanceChecklist(
        {"C": 1.0}, currentMix={"I": 1.0}, month="2026-03", trade_log=book.log, account="uniformed"
    )
    assert civ["allowed"] is False
    assert uni["allowed"] is True and uni["budget"]["unrestricted_remaining"] == 1


def test_recovery_includes_initial_wealth_when_first_month_falls(snap):
    monthly = pd.DataFrame(
        {
            "month": ["2020-02", "2020-03", "2020-04", "2020-05", "2020-06"],
            "C Fund": [-10.0, -20.0, 10.0, 20.0, 10.0],
        }
    )
    rows = [r for r in d.rankDrawdownRecoveryWindows(monthly) if r["fund"] == "C" and r["peak"] == "2020-02"]
    assert len(rows) == 1
    # Initial 1.0 -> Feb 0.9 -> Mar 0.72 -> Apr 0.792 -> May 0.9504 -> Jun 1.04544.
    assert rows[0]["depth"] == pytest.approx(-0.28)
    assert rows[0]["months_to_recovery"] == 3
    assert rows[0]["recovery_month"] == "2020-06"

    ranks = {(r["fund"], r["peak"]): r for r in d.rankDrawdownRecoveryWindows(snap.monthly)}
    covid = ranks[("C", "2020-02")]
    assert covid["depth"] == pytest.approx((1 - 0.0824) * (1 - 0.124) - 1, abs=1e-6)


@pytest.mark.parametrize(
    "features_fn",
    [
        lambda px: px[["C"]].pct_change().shift(-1),
        lambda px: px[["C"]].pct_change().shift(-2),
        lambda px: pd.DataFrame({"C": px["C"].shift(-2) / px["C"].shift(-1) - 1}),
        lambda px: pd.DataFrame({"C": px["C"].shift(-2) / px["S"].shift(-2)}),
        lambda px: pd.DataFrame({"C": px["C"].shift(-1)}),
    ],
)
def test_lookahead_detector_finds_future_returns_and_ratios(features_fn):
    index = pd.bdate_range("2026-01-01", periods=40)
    steps = np.arange(len(index), dtype=float)
    prices = pd.DataFrame({"C": 100 + steps * 0.7 + np.sin(steps), "S": 50 + steps * 0.3}, index=index)
    original = prices.copy(deep=True)
    result = d.lookahead_leak_detector(features_fn, prices, loc=20)
    assert result["ok"] is False, result
    assert result["changed"] == ["C"]
    assert d.lookahead_leak_detector(features_fn, prices, loc=20) == result
    pd.testing.assert_frame_equal(prices, original)


def test_lookahead_detector_preserves_causal_features_and_last_row():
    index = pd.bdate_range("2026-01-01", periods=40)
    prices = pd.DataFrame({"C": np.arange(100, 140), "S": np.arange(50, 90)}, index=index)

    def causal(px):
        return pd.DataFrame({"C": px["C"].pct_change(), "S": px["S"].rolling(5).mean()})

    assert d.lookahead_leak_detector(causal, prices, loc=20)["ok"] is True
    seen = []

    def record(px):
        seen.append(px.copy())
        return causal(px)

    d.lookahead_leak_detector(record, prices, loc=20)
    for frame in seen[1:]:
        pd.testing.assert_frame_equal(frame.iloc[:21].astype(float), prices.iloc[:21].astype(float))

    result = d.lookahead_leak_detector(lambda px: px[["C"]].pct_change().shift(-2), prices, loc=39)
    assert result["ok"] is True

@pytest.mark.parametrize(
    ("values", "same", "delayed"),
    [
        ([100.0, 110.0, 121.0], 1.21, 1.10),
        ([100.0, 90.0, 81.0], 0.81, 0.90),
        ([100.0, 100.0, 105.0], 1.05, 1.05),
    ],
)
def test_cutoff_delay_compares_paths_through_common_final_close(values, same, delayed):
    prices = pd.DataFrame({"C": values}, index=pd.bdate_range("2026-03-02", periods=3))
    result = d.simulateCutoffDelayImpact([{"date": "2026-03-02", "fund": "C"}], prices)
    assert result["n_signals"] == 1
    assert result["same_day_wealth"] == pytest.approx(same)
    assert result["next_session_wealth"] == pytest.approx(delayed)
    assert result["drag_bps"] == pytest.approx((same - delayed) * 10000)


def test_cutoff_delay_keeps_previous_fund_during_waiting_session():
    prices = pd.DataFrame(
        {"C": [100.0, 110.0, 121.0], "F": [50.0, 51.0, 40.0]},
        index=pd.bdate_range("2026-03-02", periods=3),
    )
    result = d.simulateCutoffDelayImpact(
        [{"date": "2026-03-02", "fund": "C", "from_fund": "F"}], prices
    )
    assert result["n_signals"] == 1
    assert result["same_day_wealth"] == pytest.approx(1.21)
    assert result["next_session_wealth"] == pytest.approx(1.02 * 1.10)
    assert result["drag_bps"] == pytest.approx(880.0)

    unchanged = d.simulateCutoffDelayImpact(
        [{"date": "2026-03-02", "fund": "C", "from_fund": "C"}], prices
    )
    assert unchanged["same_day_wealth"] == unchanged["next_session_wealth"]
    assert unchanged["drag_bps"] == 0

    prices.iloc[0, 1] = np.nan
    missing = d.simulateCutoffDelayImpact(
        [
            {"date": "2026-03-02", "fund": "C", "from_fund": "F"},
            {"date": "2026-03-02", "fund": "C", "from_fund": "unknown"},
            {"date": "2026-03-03", "fund": "C"},
        ],
        prices,
    )
    assert missing["n_signals"] == 0
    assert missing["same_day_wealth"] == missing["next_session_wealth"] == 1.0

@pytest.mark.parametrize(
    ("when", "business", "lag", "posted"),
    [
        (datetime(2026, 10, 5, 10), True, 1, "2026-10-05"),
        (datetime(2026, 10, 5, 12), True, 2, "2026-10-06"),
        (datetime(2026, 7, 3, 10), False, 2, "2026-07-06"),
        (datetime(2026, 12, 25, 10), False, 2, "2026-12-28"),
        (datetime(2026, 12, 26, 10), False, 2, "2026-12-28"),
        (datetime(2026, 12, 27, 10), False, 2, "2026-12-28"),
        (datetime(2026, 12, 28, 10), True, 1, "2026-12-28"),
        (datetime(2027, 1, 18, 10), False, 2, "2027-01-19"),
        (datetime(2032, 12, 25, 10), False, 2, "2032-12-27"),
        (datetime(2032, 12, 28, 10), True, 1, "2032-12-28"),
        (datetime(1999, 7, 5, 10), False, 2, "1999-07-06"),
    ],
)
def test_noon_cutoff_default_calendar_checks_closed_days(when, business, lag, posted):
    result = d.noon_cutoff_lag(when)
    assert result["business_day"] is business
    assert result["lag"] == lag
    assert result["posting_date"] == posted


def test_noon_cutoff_default_calendar_converts_to_eastern_and_respects_override():
    # Monday 02:00 UTC is still Sunday evening in New York.
    utc = datetime(2026, 12, 28, 2, 0, tzinfo=ZoneInfo("UTC"))
    result = d.noon_cutoff_lag(utc)
    assert result["business_day"] is False
    assert result["lag"] == 2
    assert result["posting_date"] == "2026-12-28"

    custom = TSPCalendar([date(2026, 12, 24), date(2026, 12, 28)])
    result = d.noon_cutoff_lag(datetime(2026, 12, 24, 10), custom)
    assert result["business_day"] is True
    custom = TSPCalendar([date(2026, 12, 23), date(2026, 12, 28)])
    result = d.noon_cutoff_lag(datetime(2026, 12, 24, 10), custom)
    assert result["business_day"] is False
    assert result["lag"] == 2
    assert result["posting_date"] == "2026-12-28"
