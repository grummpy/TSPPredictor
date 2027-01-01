"""Dec 9 idea pack, on the bundled real snapshot where it can. I10 is the README honesty checklist test."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS
from tsppredictor import dec09_pack as d
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.paths import repo_root

NOW = datetime(2026, 12, 9, 17, tzinfo=UTC)


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


# I10: README Honesty Checklist. The README must keep every required disclaimer.
REQUIRED_README = [
    "It is not financial advice.",
    "It does not log into a TSP account, place trades, or promise an outcome.",
    "When the point estimate is below a baseline, the page says so.",
    "These frequencies are not forecasts",
    "never feeds them to the model",
    "Those curves are not forecasts or recommendations.",
]


@pytest.mark.parametrize("phrase", REQUIRED_README)
def test_readme_honesty_checklist(phrase):
    text = " ".join((repo_root() / "README.md").read_text(encoding="utf-8").split())
    assert phrase in text, f"README lost a required disclaimer: {phrase!r}"


def test_scoreboard_footnote():
    rows = [{"versus": {"bh_c": {}, "always_g": {}}}, {"versus": {"static_60_40": {}, "l2050": {}}}]
    assert d.scoreboard_footnote(rows) == ("Compared out of sample against: buy-and-hold C, always G, static 60% C / 40% G, L 2050. "
                                           "Historical backtest, not a forecast.")
    assert "No baseline" in d.scoreboard_footnote([{}])


def test_fold_lengths_and_stability():
    dates = pd.bdate_range("2020-01-01", "2022-12-31")
    starts = [int(dates.searchsorted(pd.Timestamp(f"{y}-01-01"))) for y in (2020, 2021, 2022)]
    rows = d.fold_lengths(dates, starts)
    assert [r["months"] for r in rows] == [12, 12, 12] and rows[0]["start"] == "2020-01-01"
    assert d.fold_disclosure(rows) == "3 folds, 12 to 12 months each (median 12)."
    x = np.r_[np.full(starts[1], 0.001), np.full(starts[2] - starts[1], 0.0011), np.full(len(dates) - starts[2], 0.0009)]
    s = d.fold_stability_score(x, starts)
    assert s["folds"] == 3 and s["label"] == "stable"
    y = np.r_[np.full(starts[1], 0.01), np.full(starts[2] - starts[1], -0.01), np.full(len(dates) - starts[2], 0.0005)]
    assert d.fold_stability_score(y, starts)["label"] == "unstable"
    assert d.fold_stability_score(x, [0])["label"] == "too few folds"


def test_regime_confidence_no_future_rows():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2012-01-02", "2020-12-31")
    regime = (np.arange(len(idx)) // 300) % 3
    frame = pd.DataFrame({"c_rv63": 0.1 + 0.3 * regime + rng.normal(0, 0.01, len(idx)), "c_dd": -0.05 - 0.2 * regime + rng.normal(0, 0.01, len(idx)),
                          "spread_10y_3m": rng.normal(1, 0.1, len(idx)), "vol_level": 15 + 10 * regime + rng.normal(0, 1, len(idx))}, index=idx)
    a = d.regime_label_confidence(frame)
    b = d.regime_label_confidence(frame.loc[:"2017-12-31"])
    common = b.dropna().index
    assert len(common) and np.allclose(a.loc[common], b.loc[common])
    assert a.dropna().between(1 / 3, 1).all() and a.dropna().mean() > 0.9
    assert d.regime_confidence_label(a).startswith("Regime label confidence on 2020-12-31")
    assert "not available" in d.regime_confidence_label(pd.Series(dtype=float))


def test_ensemble_weight_history():
    dates = pd.bdate_range("2026-01-01", "2026-02-27")
    w = np.zeros((len(dates), 5))
    w[:, 0] = 1
    w[dates.month == 2] = [0, 0, 1, 0, 0]
    rows = d.ensemble_weight_history(w, dates)
    assert rows == [{"month": "2026-01", "G": 1.0, "F": 0.0, "C": 0.0, "S": 0.0, "I": 0.0}, {"month": "2026-02", "G": 0.0, "F": 0.0, "C": 1.0, "S": 0.0, "I": 0.0}]


def test_cached_replay(tmp_path):
    calls = []

    def run(first_print):
        calls.append(1)
        return {"available": False, "rows": [], "value": np.float64(1.5)}
    a = d.cached_replay(tmp_path, first_print={}, run=run)
    b = d.cached_replay(tmp_path, first_print={}, run=run)
    assert a["cache"] == "miss" and b["cache"] == "hit" and b["value"] == 1.5 and len(calls) == 1
    c = d.cached_replay(tmp_path, first_print={"CPIAUCSL": pd.DataFrame({"month": ["2026-01"], "value": [1.0]})}, run=run)
    assert c["cache"] == "miss" and c["key"] != a["key"] and len(calls) == 2


def test_search_and_tooltip():
    entries = [{"id": "1", "date": "2026-03-01", "fund": "C", "reason": "CPI hot, staying put", "tags": ["news"]},
               {"id": "2", "date": "2026-04-01", "fund": "G", "reason": "IFT limit reached", "tags": ["ift-limit"]}]
    assert [e["id"] for e in d.search_journal(entries, "cpi")] == ["1"]
    assert [e["id"] for e in d.search_journal(entries, "ift 2026-04")] == ["2"]
    assert d.search_journal(entries, "cpi ift") == [] and len(d.search_journal(entries, "")) == 2
    assert d.source_tier_tooltip("tsp_daily_share_prices.csv").startswith("Tier A: TSP.gov")
    assert "never bundle" in d.source_tier_tooltip("macro/primary/vix_history_cboe.csv")


def test_rolling_hit_rate():
    chosen = ["C"] * 12
    labels = ["C", "G", None, "C", "C", "S", "C", "C", "G", "C", "C", "C"]
    r = d.rolling_hit_rate(chosen, labels, window=6)
    assert np.isnan(r.iloc[1]) and r.iloc[5] == pytest.approx(3 / 5) and r.iloc[-1] == pytest.approx(5 / 6)


def test_snapshot_age_gate_and_check_cli(tmp_path, monkeypatch):
    assert d.snapshot_age_gate("2026-12-04", NOW) == 5
    with pytest.raises(d.StaleSnapshotError, match="65 days old"):
        d.snapshot_age_gate("2026-10-05", NOW)
    with pytest.raises(d.StaleSnapshotError, match="after today"):
        d.snapshot_age_gate("2026-12-10", NOW)

    from tsppredictor import cli

    dist, user = tmp_path / "dist", tmp_path / "user"
    (dist / "data").mkdir(parents=True)
    user.mkdir()
    (dist / "data" / "today.json").write_text(json.dumps({"data_as_of": "2026-10-05", "fund": "C", "stance": "x", "signal_date": "2026-10-05"}))
    monkeypatch.setattr(cli, "dist_dir", lambda: dist)
    monkeypatch.setattr(cli, "user_dir", lambda: user)
    res = CliRunner().invoke(cli.app, ["check"])
    assert res.exit_code == 0 and "no signal is shown" in res.output
    alert = json.loads((dist / "data" / "alert.json").read_text())
    assert alert["stale"] is True and alert["fund"] is None and not (user / "last_signal.json").exists()


def test_l_fund_glide_overlay_real(snap):
    rows = {r["retired_fund"]: r for r in d.l_fund_glide_overlay(snap.retired, snap.monthly)}
    assert {"L 2010", "L 2020", "L 2025"} <= set(rows)
    assert rows["L 2025"]["last"] == "2025-05" and rows["L 2025"]["months"] > 12
    assert all(abs(r["retired_total"]) < 5 for r in rows.values())
    assert d.l_fund_glide_overlay(snap.retired, snap.monthly, compare="nope") == []


def test_quarterly_pdf_and_do_nothing(snap, tmp_path):
    px = snap.daily[list(FUNDS)]
    data = d.quarterly_review_pdf(px, "2026Q3", [{"date": "2026-08-01"}, {"date": "2026-10-01"}], tmp_path / "q.pdf")
    assert data.startswith(b"%PDF") and b"Journal entries this quarter: 1" in data and (tmp_path / "q.pdf").exists()
    c_q3 = px["C"].loc["2026-09-30"] / px["C"].loc[:"2026-06-30"].iloc[-1] - 1
    assert f"C Fund: {c_q3 * 100:+.2f}%".encode() in data
    page = d.do_nothing_explorer(px, "2020-01-02")
    assert page.count("<tr>") == 6 and "2020-01-02" in page


def test_l_fund_picker():
    t = date(2026, 12, 9)
    assert d.l_fund_for_year(2032, t)["fund"] == "L 2030"
    assert d.l_fund_for_year(2033, t)["fund"] == "L 2035"
    assert d.l_fund_for_year(2027, t)["fund"] == "L Income"
    assert d.l_fund_for_year(2026, t)["fund"] == "L Income"
    assert d.l_fund_for_year(2090, t)["fund"] == "L 2075"


def test_event_browser_and_timeline(snap):
    page = d.event_study_browser(snap.events)
    assert "Black Monday" in page and "market_crash" in page
    sub = d.event_study_browser(snap.events, "recession")
    assert "Black Monday" not in sub and "NBER recession" in sub
    t = d.journal_timeline([{"date": "2026-02-01", "fund": "G", "reason": "<b>x</b>", "confidence": 0.5}, {"date": "2026-01-03", "fund": "C", "reason": "y"}])
    assert t.index("2026-01") < t.index("2026-02") and "&lt;b&gt;" in t
    assert "No entries" in d.journal_timeline([])


def test_obsidian_export_check(tmp_path):
    from tsppredictor.connectors.exports import export_obsidian

    entries = [{"id": "a1", "date": "2026-01-02", "fund": "C", "confidence": 0.5, "reason": "r"},
               {"id": "b2", "date": "2026-01-03", "fund": "G", "confidence": 0.4, "reason": "r"}]
    export_obsidian(entries, tmp_path)
    assert d.obsidian_export_check(tmp_path, entries)["ok"]
    (tmp_path / "TSP Journal" / "stray.md").write_text("x")
    r = d.obsidian_export_check(tmp_path, entries + [{"id": "c3"}])
    assert not r["ok"] and r["strays"] == ["stray.md"] and len(r["missing"]) == 1


def test_write_addon_pages(snap, tmp_path):
    names = d.write_addon_pages(tmp_path, prices=snap.daily[list(FUNDS)], events=snap.events, entries=[], quarter="2026Q3", start="2024-01-02")
    assert "quarterly-review-2026Q3.pdf" in names and all((tmp_path / n).exists() for n in names)
