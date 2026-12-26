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
