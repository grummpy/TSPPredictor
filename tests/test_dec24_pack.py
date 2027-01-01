"""Dec 24 idea pack: every implemented item, on fixtures and the bundled snapshot."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsppredictor import dec24_pack as d
from tsppredictor.backtest.contributions import contribution_aware_sim
from tsppredictor.backtest.metrics import max_months_underwater, summarize, underwater_series
from tsppredictor.backtest.walkforward import one_hot
from tsppredictor.calendar import TSPCalendar, noon_cutoff_countdown
from tsppredictor.connectors import dec24 as c
from tsppredictor.data.snapshot import detect_snapshot_price_anomalies, load_snapshot
from tsppredictor.features.audit import feature_collinearity
from tsppredictor.features.pipeline import build_features
from tsppredictor.journal_insights import emotion_tag_correlation
from tsppredictor.provenance import report_footer_html, snapshot_provenance
from tsppredictor.rules.ift import g_only_third_ift_reminder
from tsppredictor.studies import (
    fold_size_sensitivity,
    small_sample_sharpe_display,
)
from tsppredictor.vintage_replay import replay

FIXTURES = Path(__file__).parent / "fixtures" / "dec24"
ET = "America/New_York"


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[["G", "F", "C", "S", "I"]].copy()


@pytest.fixture(scope="module")
def calendar(snap):
    return TSPCalendar(snap.daily.index)


@pytest.fixture(scope="module")
def features(snap, prices):
    return build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)


def test_noon_cutoff_countdown_before_and_after_noon(calendar):
    morning = datetime(2026, 10, 6, 9, 15, 0)
    chip = noon_cutoff_countdown(morning, calendar)
    assert chip["seconds_remaining"] == 2 * 3600 + 45 * 60
    assert chip["posting_date"] == "2026-10-06"
    afternoon = datetime(2026, 10, 6, 12, 0, 0)
    later = noon_cutoff_countdown(afternoon, calendar)
    assert later["posting_date"] > "2026-10-06"
    assert later["seconds_remaining"] > 0
    weekend = noon_cutoff_countdown(datetime(2026, 10, 10, 10, 0, 0), calendar)
    assert weekend["business_day"] is False
    assert weekend["posting_date"] >= "2026-10-12"


def test_underwater_series_and_months():
    nav = np.array([1.0, 1.1, 1.0, 0.9, 1.1, 1.2])
    series = underwater_series(nav)
    assert series["days_below_peak"].tolist() == [0, 0, 1, 2, 0, 0]
    assert series["max_drawdown"] == pytest.approx(0.9 / 1.1 - 1.0)
    dates = pd.bdate_range("2020-01-01", periods=6)
    months = max_months_underwater(nav, dates)
    assert months > 0
    wrapped = d.computeUnderwaterSeries(nav)
    assert wrapped["max_days_below_peak"] == 2
    stats = summarize(nav, dates, np.vstack([one_hot("C")] * 6), np.zeros(6))
    assert "max_months_underwater" in stats


def test_g_only_third_ift_reminder():
    early = g_only_third_ift_reminder(1)
    assert early["unrestricted_remaining"] == 1
    assert early["g_only_safety_open"] is False
    late = g_only_third_ift_reminder(2)
    assert late["g_only_safety_open"] is True
    assert "G-only" in late["label"] or "G Fund" in late["label"]


def test_vintage_replay_delay_toggle_without_alfred(snap):
    out = replay(snap=snap, first_print={}, delay_sessions=1)
    assert out["available"] is False
    assert out["delay_sessions"] == 1
    assert out["lag"] == 2
    assert out["slippage_stress"]
    assert "cagr_delta_missed_cutoff" in out["slippage_stress"][0]
    assert out["slippage_stress"][0]["delay_unit"] == "trading_session"
    with pytest.raises(ValueError):
        replay(snap=snap, first_print={}, delay_sessions=-1)


def test_emotion_tag_correlation_uses_only_later_vol(prices):
    entries = [
        {"date": "2020-03-02", "fund": "C", "reason": "stress hold", "confidence": 0.2, "tags": ["stress"]},
        {"date": "2021-06-01", "fund": "C", "reason": "calm hold", "confidence": 0.9, "tags": ["calm"]},
        {"date": "2022-01-03", "fund": "G", "reason": "anxious", "confidence": 0.3, "tags": ["anxious"]},
    ]
    report = emotion_tag_correlation(entries, prices)
    assert report["kind"] == "emotion_tag_correlation"
    assert {row["tag"] for row in report["by_tag"]} >= {"stress", "calm", "anxious"}
    assert all(row["vol_21d"] is None or row["vol_21d"] > 0 for row in report["rows"])


def test_feature_collinearity_flags_duplicate_columns(features):
    report = feature_collinearity(features, columns=["c_mom_21", "c_mom_63", "spread_10y_3m"], threshold=0.99)
    assert report["n_features"] == 3
    twin = features[["c_mom_21"]].copy()
    twin["copy"] = twin["c_mom_21"]
    flagged = feature_collinearity(twin, columns=["c_mom_21", "copy"], threshold=0.9)
    assert flagged["flagged"]


def test_small_sample_sharpe_mute():
    muted = small_sample_sharpe_display(1.2, 12)
    assert muted["muted"] is True and muted["sharpe"] is None
    shown = small_sample_sharpe_display(1.2, 40)
    assert shown["muted"] is False and shown["sharpe"] == 1.2


def test_contribution_aware_sim(prices):
    px = prices.iloc[-80:]
    weights = np.vstack([one_hot("C")] * len(px))
    out = contribution_aware_sim(px, weights, contribution=50.0, starting_balance=1000.0)
    assert out["n_contributions"] >= 4
    assert out["final_with_contributions"] > out["final_lump_sum"]
    assert out["total_contributed"] > 1000.0


def test_named_functions_on_snapshot(snap, prices, calendar, features):
    delayed = d.simulateMissedCutoffDelay(
        [{"date": "2020-03-02", "fund": "C"}, {"date": "2020-03-16", "fund": "G"}],
        calendar=calendar,
        prices=prices,
    )
    assert delayed["n_trades"] == 2
    assert delayed["trades"][0]["delayed_signal"] > delayed["trades"][0]["signal"]
    assert "cagr_delta" in delayed

    leak = d.auditFeatureLeakageWindow(features, bls=snap.bls, h15=snap.h15)
    assert leak["ok"] is True
    assert leak["checked"] > 0

    preds = pd.DataFrame(
        {
            "pick": ["C", "G", "C", "C"],
            "label": ["C", "G", "G", "C"],
            "bull": [1, 0, 1, 1],
            "high_inflation": [0, 1, 1, 0],
            "rate_hike": [0, 1, 0, 1],
        },
        index=pd.bdate_range("2020-01-01", periods=4),
    )
    ranks = d.rankRegimeHitRates(preds)
    by = {r["regime"]: r for r in ranks["rows"]}
    assert by["bull"]["n"] == 3
    assert by["bear"]["hit_rate"] == 1.0

    ledger = d.generateMonthlyIftLedger(2020, prices=prices)
    assert len(ledger) == 12
    assert ledger[0]["month"] == "2020-01"
    assert all(0 <= row["remaining_unrestricted"] <= 2 for row in ledger)
    year_px = prices.loc["2020-01-01":"2020-12-31", ["G", "F", "C", "S", "I"]].dropna()
    targets = np.full((len(year_px), 5), np.nan)
    # Request C, then retreat to G on the next signal so the posted mix is G.
    targets[5] = one_hot("C")
    targets[25] = one_hot("G")
    retreat = d.generateMonthlyIftLedger(2020, prices=year_px, targets=targets)
    g_dates = ",".join(row["g_retreat_dates"] for row in retreat)
    assert g_dates
    assert str(year_px.index[6].date()) not in g_dates

    glide = d.compareL2050GlidepathDrift(prices, snap.daily["L2050"])
    assert glide["available"] is True
    assert glide["path"]

    memo = d.exportEvidenceMarkdown("demo", metrics={"cagr": 0.1}, baseline_deltas={"bh_c": -0.02})
    assert "Study memo: demo" in memo
    assert "sha256" in memo.lower() or "MANIFEST" in memo

    anomalies = d.detectSnapshotPriceAnomalies(prices)
    assert "jumps" in anomalies
    toy = prices.iloc[:10].copy()
    toy.iloc[5, toy.columns.get_loc("C")] = toy.iloc[4]["C"] * 1.2
    flagged = detect_snapshot_price_anomalies(toy, jump=0.08)
    assert any(j["fund"] == "C" for j in flagged["jumps"])

    entries = [
        {"id": "a", "date": "2020-02-03", "fund": "C", "reason": "trend follow", "confidence": 0.6},
        {"id": "b", "date": "2020-03-02", "fund": "G", "reason": "trend follow", "confidence": 0.4},
    ]
    lessons = d.summarizeJournalLessons("2020Q1", entries, prices)
    assert lessons["n_entries"] == 2
    assert lessons["hypotheses"][0]["hypothesis"] == "trend follow"

    strat = prices["C"].pct_change()
    alpha = d.computeRollingAlphaVs6040(252, strat, prices)
    assert alpha["window"] == 252
    assert alpha["rows"]


def test_fold_size_sensitivity_monthly_slice(snap, prices, features):
    from tsppredictor.backtest.walkforward import forward_excess
    from tsppredictor.features.spec import model_feature_names

    labels, _ = forward_excess(prices, h=21, lag=1)
    cols = [c for c in model_feature_names() if c in features.columns][:6]
    report = fold_size_sensitivity(features, labels, cols, h=21, lag=1)
    assert [r["window"] for r in report["rows"]] == ["3y", "5y", "expanding"]
    assert all("hit_rate" in r for r in report["rows"])
    by = {r["window"]: r for r in report["rows"]}
    assert by["3y"]["max_train_days"] == 3 * 365
    assert by["5y"]["max_train_days"] == 5 * 365
    assert by["expanding"]["max_train_days"] is None
    assert by["3y"]["oos_start"] == by["expanding"]["oos_start"]
    assert by["3y"]["n_oos"] > 0 and by["expanding"]["n_oos"] > 0


def test_addons_render_offline(tmp_path, snap, prices, features):
    html = d.regime_flashcards(prices, features, n=4)
    assert "Card 1" in html and "Reveal regime" in html
    assert "2020-" not in html  # dates stay hidden on the card face
    wall = d.ift_budget_calendar_wall(2026)
    assert "noon ET" in wall.lower() or "12:00 PM ET" in wall
    corr = d.fund_correlation_explorer(prices)
    assert "60-session" in corr and "252-session" in corr
    lab = d.payday_allocation_lab(10000, 500, {"C": 1}, {"G": 0.4, "C": 0.6})
    assert lab["ift_note"]
    revised = pd.DataFrame({"month": ["2020-01", "2020-02"], "value": [2.5, 2.6]})
    first = pd.DataFrame({"month": ["2020-01", "2020-02"], "value": [2.4, 2.5]})
    diff = d.vintage_diff_viewer(revised, first)
    assert "first_print" in diff
    bench = d.overfitting_stress_bench(np.array([0.001, -0.002, 0.0015, 0.0, 0.0004] * 20), n_trials=8)
    assert "deflated_sharpe" in bench
    monthly = snap.monthly
    wd = d.withdrawal_sequence_tester(monthly, "2008-01", years=3)
    assert wd["fixed_percent"]["n_months"] > 0
    toy = pd.DataFrame({
        "month": [f"2020-{m:02d}" for m in range(1, 7)],
        "C Fund": [0.0] * 6,
        "G Fund": [0.0] * 6,
    })
    drained = d.withdrawal_sequence_tester(toy, "2020-01", years=1, rate=0.50, balance=1000.0)
    # G starts at 400 and the monthly draw is about 41.67, so later months must come from C.
    assert drained["g_bucket"]["n_months"] >= 6
    assert drained["g_bucket"]["final"] < 1000.0 - 6 * (1000.0 * 0.50 / 12.0) + 1.0
    tracker = d.HypothesisTracker(tmp_path / "hyp.json")
    tracker.register("h1", "C beats G", "hit_rate", 0.5)
    with pytest.raises(ValueError):
        tracker.peek("h1")
    tracker.record_result("h1", 0.55)
    assert tracker.peek("h1")["passed"] is True
    raw = (FIXTURES / "tsp_manual_download.csv").read_text()
    normalized = d.normalize_tsp_share_csv(raw)
    assert normalized.splitlines()[0].startswith("Date,L Income")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    packed = d.archive_study_pack(dist, tmp_path / "packs", stamp="2026-12-24")
    assert Path(packed["manifest"]).exists()
    footer = report_footer_html()
    assert "MANIFEST" in footer
    prov = snapshot_provenance()
    assert prov["last_trading_date"]
    assert prov["snapshot_manifest_sha256_16"]


def test_connectors_off_duplicates_and_fixtures(tmp_path):
    assert c.call("alfred_pit")["duplicate"] is True
    assert c.call("bls_release_schedule")["duplicate"] is True
    assert c.call("obsidian_journal")["duplicate"] is True
    assert c.call("treasury_yield_curve")["ran"] is False
    yields = c.call("treasury_yield_curve", enabled=True, params={"csv_text": (FIXTURES / "treasury_yields.csv").read_text()})
    assert yields["data"][0]["ust_10y"] == 4.05
    fomc = c.call("fomc_meeting_dates", enabled=True, params={"text": "2026-01-28\n2026-03-18\n"})
    assert fomc["data"] == ["2026-01-28", "2026-03-18"]
    marked = c.mark_fomc_on_journal([{"date": "2026-01-28", "fund": "G"}], fomc["data"])
    assert marked[0]["fomc_day"] is True
    holidays = c.call("nyse_holiday_sync", enabled=True, params={"year": 2026, "official": ["2026-01-01", "2026-07-03"]})
    assert holidays["data"]["year"] == 2026
    assert holidays["data"]["ok"] is True
    missing = c.call("nyse_holiday_sync", enabled=True, params={"year": 2026, "official": ["2026-03-17"]})
    assert missing["data"]["ok"] is False
    assert "2026-03-17" in missing["data"]["missing_from_projected"]
    hud = c.call("decker_hud_relay", enabled=True, params={"baselines": {"bh_c": 1.2, "api_token": "nope"}})
    assert "api_token" not in hud["data"]["baselines"]
    assert hud["data"]["credentials_included"] is False
    vix = c.call("cboe_vix_csv", enabled=True, params={"path": str(FIXTURES / "vix_sample.csv")})
    assert vix["data"]["available"] is True and vix["data"]["n"] == 2
    cape = c.call("shiller_cape", enabled=True, params={"path": str(FIXTURES / "shiller_sample.csv")})
    assert cape["data"]["rows"][0]["cape"] == 34.2
    db = tmp_path / "telemetry.sqlite"
    logged = c.call("sqlite_telemetry", enabled=True, params={"path": str(db), "record": {"elapsed_seconds": 1.5, "version": "0.1.0"}})
    assert logged["data"]["rows"] == 1
    read = c.call("sqlite_telemetry", enabled=True, params={"path": str(db)})
    assert read["data"]["rows"][0]["elapsed_seconds"] == 1.5
    with pytest.raises(ValueError):
        c.call("treasury_yield_curve", enabled=True, params={"api_key": "x", "csv_text": "Date\n"})


def test_vintage_diff_cli_requires_first_prints(snap):
    from tsppredictor.cli import _vintage_diff_page

    page = _vintage_diff_page(snap)
    assert "No cached ALFRED first prints" in page
    assert "zero revision" in page.lower() or "Unavailable" in page


def test_real_snapshot_anomalies_run(prices):
    report = detect_snapshot_price_anomalies(prices)
    assert report["kind"] == "snapshot_price_anomalies"
    # The bundled file is the trading calendar; missing projected sessions may exist
    # around unscheduled closures, so the function must still return lists.
    assert isinstance(report["missing_trading_dates"], list)
    assert isinstance(report["jumps"], list)
