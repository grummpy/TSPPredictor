"""Dec 10 idea pack, on the bundled real snapshot where it can. Journal entries here are fictional."""
from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS, NOT_ADVICE
from tsppredictor import dec10_pack as d
from tsppredictor.calendar import TSPCalendar
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.dec04_pack import macro_staleness_table, small_sample_summary
from tsppredictor.journal_insights import confidence_calibration
from tsppredictor.reflection import news_context

ENTRIES = [
    {"id": "journal-a", "date": "2026-03-02", "fund": "C", "confidence": 0.8, "tags": ["momentum"], "reason": "fictional"},
    {"id": "journal-b", "date": "2026-04-01", "fund": "G", "confidence": 0.3, "tags": ["defense", "momentum"], "reason": "fictional"},
    {"id": "journal-c", "date": "2026-06-01", "fund": "I", "confidence": 0.6, "tags": [], "reason": "fictional"},
    {"id": "journal-d", "date": "2026-10-01", "fund": "S", "confidence": 0.5, "tags": ["momentum"], "reason": "fictional"},
]
TODAY = {  # fictional values in the shape of dist/data/today.json
    "data_as_of": "2026-10-05", "fund": "C", "probability": 0.41, "hypothetical_balance": 12345,
    "versus": {"bh_c": {"excess_cagr": 0.001, "ci90": [-0.02, 0.03], "dsr": 0.12, "verdict": "Inconclusive"},
               "always_g": {"excess_cagr": 0.05, "ci90": [0.01, 0.09], "dsr": 0.97, "verdict": "Beat"}},
}
SCOREBOARD = [
    {"name": "10-month SMA", "kind": "rule", "cadence": "monthly", "lag": 1, "oos_start": "1993-01-31", "oos_end": "2026-09-30",
     "metrics": {"cagr": "7.1%", "max_drawdown": "-20%"}, "versus": TODAY["versus"]},
    {"name": "Buy and hold C", "kind": "baseline", "versus": {}},
]


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[list(FUNDS)]


# I1
def test_outcome_reminders_skip_recent_and_scored(tmp_path, prices):
    rows = d.outcome_reminders(ENTRIES, date(2026, 10, 15), {}, prices)
    assert [r["id"] for r in rows] == ["journal-a", "journal-b", "journal-c"]  # journal-d is 14 days old
    assert "%" in rows[0]["outcome_21d"] and "right, wrong, or unclear" in rows[0]["prompt"]
    d.mark_scored(tmp_path, "journal-a", "right", "fine")
    d.mark_scored(tmp_path, "journal-a", "wrong")  # last one wins
    scores = d.read_scores(tmp_path)
    assert scores["journal-a"]["result"] == "wrong"
    assert [r["id"] for r in d.outcome_reminders(ENTRIES, date(2026, 10, 15), scores)] == ["journal-b", "journal-c"]
    with pytest.raises(ValueError):
        d.mark_scored(tmp_path, "journal-b", "maybe")


# I2
def test_deflated_sharpe_explainer():
    assert "does not" in d.deflated_sharpe_explainer(0.12, 464) and "464" in d.deflated_sharpe_explainer(0.12, 464)
    assert "clears that bar" in d.deflated_sharpe_explainer(0.97)
    assert "not available" in d.deflated_sharpe_explainer(None)
    tip = d.deflated_sharpe_tooltip(0.5)
    assert 'title="' in tip and "<script" not in tip and "DSR 0.50" in tip


# I5
def test_stale_alarm_oldest_first():
    table = macro_staleness_table(today=date(2026, 12, 10))
    rows = d.stale_alarm_oldest_first(table)
    assert rows and all(r["status"] == "stale" for r in rows)
    ages = [r["age_days"] for r in rows]
    assert ages == sorted(ages, reverse=True)


# I9
def test_small_sample_verdict_is_never_colored():
    assert d.verdict_css_class("Beat", 3) == "verdict small-sample"
    assert d.verdict_css_class("Beat", None) == "verdict small-sample"
    assert d.verdict_css_class("Underperformed", 40) == "verdict Underperformed"
    out = d.small_sample_headline_html(small_sample_summary([{"n": 2}, {"n": 4}]))
    assert "color:inherit" in out and "anecdotal" in out
    assert d.small_sample_headline_html(small_sample_summary([{"n": 40}])) == ""


# I10
def test_news_filter_by_publisher():
    ctx = {"rows": [{"publisher": "Federal Reserve", "title": "a"}, {"publisher": "Bureau of Labor Statistics", "title": "b"}]}
    assert [r["title"] for r in d.filter_news_rows(ctx, ["fed"])] == ["a"]
    assert len(d.filter_news_rows(ctx, ["FED", "bls"])) == 2
    assert d.filter_news_rows(news_context(None, now=datetime(2026, 12, 10)), ["bls"]) == []
    with pytest.raises(ValueError):
        d.filter_news_rows(ctx, ["cnbc"])


# F2
def test_noon_cutoff_countdown(snap):
    cal = TSPCalendar(snap.daily.index)
    before = d.noon_cutoff_countdown(cal, datetime(2026, 12, 10, 10, 30, tzinfo=d.ET))  # projected Thursday
    assert before["before_cutoff"] and before["minutes_left"] == 90 and before["posts"] == "2026-12-10"
    after = d.noon_cutoff_countdown(cal, datetime(2026, 12, 10, 12, 0, tzinfo=d.ET))
    assert not after["before_cutoff"] and after["posts"] == "2026-12-11"
    weekend = d.noon_cutoff_countdown(cal, datetime(2026, 12, 12, 9, 0, tzinfo=d.ET))
    assert weekend["posts"] == "2026-12-14"


# F3
def test_bootstrap_ci_report():
    lines = d.bootstrap_ci_report(TODAY)
    assert any("buy-and-hold C" in x and "[-2.00, +3.00]" in x and "Inconclusive" in x for x in lines)
    assert lines[-1] == NOT_ADVICE
    assert "Run tsp build" in d.bootstrap_ci_report({})[0]


# F4
def test_regime_history():
    idx = pd.date_range("2026-01-01", periods=7)
    s = pd.Series(["calm", "calm", "stress", None, "stress", "calm", "calm"], index=idx)
    h = d.regime_history(s, 2)
    assert [r["regime"] for r in h] == ["stress", "calm"] and h[0]["sessions"] == 2 and h[1]["end"] == "2026-01-07"
    with pytest.raises(ValueError):
        d.regime_history(s, 0)


# F5
def test_journal_score_summary_by_tag(prices):
    rows = {r["tag"]: r for r in d.journal_score_summary(ENTRIES, prices)}
    assert rows["momentum"]["decisions"] == 3 and rows["(none)"]["decisions"] == 1
    assert rows["momentum"]["complete"] == 2  # journal-d is too recent for 21 sessions in the Oct 5 snapshot
    assert all(r["small_sample"] for r in rows.values())


# F7
def test_rule_text_lookup():
    r = d.rule_text_lookup("sma_10m")
    assert r["kind"] == "model rule" and "10-month average" in r["text"]
    official = d.rule_text_lookup("ecfr_5cfr1601.32")
    assert official["kind"].startswith("official") and official["text"]
    with pytest.raises(KeyError):
        d.rule_text_lookup("nope")


# F8
def test_lfund_retired_note(snap):
    rows = {r["fund"]: r for r in d.lfund_retired_note(snap.retired)}
    assert set(rows) == {"L 2010", "L 2020", "L 2025"}
    assert rows["L 2025"]["last_month"] == "2025-05" and rows["L 2010"]["first_month"] == "2005-08"


# A1-A4
def test_sibling_tools_chips_and_page():
    chips = {c["id"]: c for c in d.sibling_tool_chips(date(2026, 12, 10))}
    assert chips["reset"]["chip"] == "next: January 2027" and chips["yearend"]["chip"].startswith("in season")
    assert d.sibling_tool_chips(date(2027, 1, 5))[2]["chip"].startswith("due now")
    assert all(c["url"].startswith("https://github.com/grummpy/TSP") for c in chips.values())
    page = d.sibling_tools_page(date(2026, 12, 10))
    assert "balance" in page and "$" not in page


# A5
def test_journal_calibration_chart(prices):
    br = d.journal_brier(ENTRIES, prices)
    assert br["n"] == 3 and 0 <= br["brier"] <= 1
    page = d.journal_calibration_chart(confidence_calibration(ENTRIES, prices), br)
    assert "<svg" in page and "Brier score" in page and "anecdotal" in page
    assert "no completed calls" in d.journal_calibration_chart({"bins": []}, d.journal_brier([], prices))


# A6
def test_rule_backtest_gallery():
    page = d.rule_backtest_gallery(SCOREBOARD)
    assert page.count("class='card'") == 1 and "10-month SMA" in page and "DSR 0.97" in page
    assert "Run tsp build" in d.rule_backtest_gallery([])


# A9
def test_nova_briefing_is_file_only_and_has_no_balance():
    b = d.nova_briefing(TODAY)
    assert b["send"] is False and "not financial advice" in b["speak"] and "score for C is 41 percent" in b["speak"] and "not the chance" in b["speak"]
    assert "12345" not in json.dumps(b)
    assert "no signal" in d.nova_briefing({"data_as_of": "x"})["speak"]


def test_cli_dec10(tmp_path, monkeypatch):
    from tsppredictor import cli

    user, dist = tmp_path / "user", tmp_path / "dist"
    (dist / "data").mkdir(parents=True)
    user.mkdir()
    (user / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ENTRIES))
    (dist / "data" / "today.json").write_text(json.dumps(TODAY))
    (dist / "data" / "scoreboard.json").write_text(json.dumps({"rows": SCOREBOARD}))
    monkeypatch.setattr(cli, "dist_dir", lambda: dist)
    monkeypatch.setattr(cli, "user_dir", lambda: user)
    r = CliRunner()
    res = r.invoke(cli.app, ["dec10-addons", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0 and "Wrote 4 files" in res.output
    assert (tmp_path / "out" / "nova-briefing.json").exists()
    assert r.invoke(cli.app, ["ci-report"]).exit_code == 0
    assert "Volatility target" in r.invoke(cli.app, ["rule-text", "vol_target"]).output
    assert r.invoke(cli.app, ["rule-text", "nope"]).exit_code == 1
    assert "cutoff" in r.invoke(cli.app, ["cutoff"]).output or "posts" in r.invoke(cli.app, ["cutoff"]).output
    listed = r.invoke(cli.app, ["journal-score"])
    assert listed.exit_code == 0 and "journal-a" in listed.output
    assert r.invoke(cli.app, ["journal-score", "journal-zzz", "--result", "right"]).exit_code == 1
    assert r.invoke(cli.app, ["journal-score", "journal-a", "--result", "right"]).exit_code == 0
    assert "journal-a" not in r.invoke(cli.app, ["journal-score"]).output
