"""Dec 3 idea pack, mostly on the bundled real snapshot. Also adds the missing ensemble.py and studies.py tests."""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tsppredictor import dec03_pack as d
from tsppredictor.calendar import TSPCalendar
from tsppredictor.connectors import dec03 as c
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.models.ensemble import FUNDS, average_probabilities, chosen_index, policy_over_folds
from tsppredictor.rules.ift import TransferBook
from tsppredictor.studies import event_window_study, fan_chart, missed_best_days


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[list(FUNDS)]


@pytest.fixture(scope="module")
def cal(snap):
    return TSPCalendar(pd.DatetimeIndex(snap.daily.index))


# ---- I1: ensemble.py tests (census stack 7 gap)
def test_chosen_index_ties_and_no_majority():
    w = np.array([[0.5, 0.5, 0, 0, 0], [0, 0, 0.5, 0.5, 0], [0.2, 0.2, 0.2, 0.2, 0.2], [0, 0, 1, 0, 0]])
    assert chosen_index(w).tolist() == [0, 2, 0, 2]  # argmax keeps the first; no 50% fund falls back to G
    rep = d.ensemble_tie_report(w)
    assert rep["ties"] == 2 and rep["no_majority_fell_back_to_g"] == 1 and rep["picked_on_ties"] == [0, 2]
    with pytest.raises(ValueError):
        d.ensemble_tie_report(np.zeros(5))


def test_average_probabilities_shape_mismatch_and_missing_model():
    a = np.full((3, 5), 0.2)
    b = np.full((3, 5), np.nan)
    assert np.allclose(average_probabilities(a, b), a)  # a missing model does not dilute
    with pytest.raises(ValueError):
        average_probabilities(a, np.full((4, 5), 0.2))


def test_policy_over_folds_skips_unlisted_fund():
    n = 300
    idx = pd.bdate_range("2020-01-01", periods=n)
    px = pd.DataFrame({f: np.linspace(10, 12, n) for f in FUNDS}, index=idx)
    px["I"] = np.nan  # unlisted
    proba = np.tile([0.0, 0.0, 0.1, 0.1, 0.8], (n, 1))
    excess = np.tile([0.0, 0.0, 0.01, 0.01, 0.5], (n, 1))
    out, folds = policy_over_folds(proba, excess, [200], h=5, lag=1, prices=px)
    picked = out[np.isfinite(out).all(axis=1)]
    assert len(picked) and (picked[:, FUNDS.index("I")] == 0).all()
    assert policy_over_folds(proba, excess, [], 5, 1, px)[1] == []


# ---- I2: studies.py tests
def test_fan_chart_is_seeded(prices):
    r = prices["C"].pct_change().to_numpy()[-2000:]
    a = fan_chart(r, prices.index[-2000:], n_boot=300, seed=0)
    b = fan_chart(r, prices.index[-2000:], n_boot=300, seed=0)
    assert a == b and a["paths"]["1y"]["p10"] <= a["paths"]["1y"]["p50"] <= a["paths"]["1y"]["p90"]
    assert fan_chart(np.array([0.01] * 10), prices.index[:10])["available"] is False


def test_missed_best_days_toy_fixture():
    rets = np.array([0.05, -0.04, 0.03, 0.0, 0.02, -0.01])
    w = np.zeros((6, 5))
    w[:, 2] = 1
    w[0, :] = [1, 0, 0, 0, 0]  # in G on the best day
    res = missed_best_days(rets, w, ks=(1, 3))
    assert res["rows"] == [{"k": 1, "missed": 1, "sum_of_missed_simple_returns": 0.05, "weighted_missed_return": 0.05, "partial_g_sessions": 0}, {"k": 3, "missed": 1, "sum_of_missed_simple_returns": 0.05, "weighted_missed_return": 0.05, "partial_g_sessions": 0}]


def test_event_sample_sizes_real_events(snap, prices):
    study = event_window_study(prices, snap.events)
    rows = d.event_sample_sizes(study)
    assert rows and all(r["n"] >= 0 for r in rows) and rows[0]["note"].startswith("Small samples")
    assert any(r["small"] for r in rows)


# ---- I3/I4
def test_macro_fetch_status(tmp_path):
    (tmp_path / "macro" / "primary").mkdir(parents=True)
    (tmp_path / "macro" / "fred_DGS10.csv").write_text("observation_date,DGS10\n2026-12-01,4.1\n2026-12-02,4.2\n")
    (tmp_path / "macro" / "primary" / "vix_history_cboe.csv").write_text("DATE,CLOSE\n")
    rows = {r["source"]: r for r in d.macro_fetch_status(tmp_path)}
    assert rows["fred"]["files"][0]["rows"] == 2 and rows["vix"]["status"] == "cached" and rows["shiller"]["status"] == "missing"
    assert rows["fred"]["files"][0]["modified"].endswith(("EST", "EDT"))


def test_stale_fred_series():
    today = date(2026, 12, 3)
    frames = {"DGS10": pd.Series([4.0], index=[pd.Timestamp("2026-12-01")]),
              "UNRATE": pd.Series([4.2], index=[pd.Timestamp("2026-10-01")]),
              "VIXCLS": pd.Series([20.0], index=[pd.Timestamp("2026-09-01")]),  # discontinued-looking
              "ICSA": pd.Series([np.nan]), "MYSTERY": pd.Series([1.0], index=[pd.Timestamp("2026-11-01")])}
    assert d.stale_fred_series(frames, today) == ["ICSA", "VIXCLS"]
    assert d.stale_fred_series(frames, today, max_age_days=20) == ["ICSA", "MYSTERY", "VIXCLS"]


# ---- I5: budget line on the real calendar
def test_ift_budget_line_real_calendar(cal):
    book = TransferBook(cal)
    day = cal.last
    morning = datetime(day.year, day.month, day.day, 9, 0)
    first = d.ift_budget_line(book, "civilian", morning)
    assert first.startswith("0 of 2 used") and f"{day:%a %b %d}" in first
    book.request("civilian", morning, "C")
    book.request("civilian", morning + timedelta(minutes=5), "S")
    assert "only moves into the G Fund" in d.ift_budget_line(book, "civilian", morning + timedelta(minutes=10))
    afternoon = datetime(day.year, day.month, day.day, 13, 0)
    assert f"{cal.posting_date(afternoon):%a %b %d}" in d.ift_budget_line(TransferBook(cal), "civilian", afternoon)


# ---- I6/I7/I8/I9/I10
def test_gmm_seed_agreement_synthetic():
    rng = np.random.default_rng(1)
    n = 1500
    idx = pd.bdate_range("2015-01-01", periods=n)
    regime = (np.arange(n) // 250) % 2
    frame = pd.DataFrame({"c_rv63": 0.1 + 0.3 * regime + rng.normal(0, 0.01, n), "c_dd": -0.05 - 0.2 * regime + rng.normal(0, 0.01, n),
                          "spread_10y_3m": rng.normal(1, 0.1, n), "vol_level": 15 + 15 * regime + rng.normal(0, 0.5, n)}, index=idx)
    score = d.gmm_seed_agreement(frame, seeds=range(3))
    assert score is not None and 0.0 <= score <= 1.0
    assert d.gmm_seed_agreement(frame.iloc[:100], seeds=range(2)) is None


def test_fold_leak_check():
    assert d.fold_leak_check([500, 800, 1200], h=21, lag=1) == []
    from tsppredictor.backtest import walkforward as wf

    orig = wf.last_train_index
    try:
        wf.last_train_index = lambda s, h, lag: s - 1  # a leaky rule
        assert d.fold_leak_check([500], h=21, lag=1) == [500]
    finally:
        wf.last_train_index = orig


def test_alfred_hint_and_replay(snap, monkeypatch):
    assert d.alfred_setup_hint({"available": True}) is None
    from tsppredictor import vintage_replay

    res = vintage_replay.replay(snap, first_print={})
    assert res["available"] is False and "tsp update --alfred --skip-tsp" in res["setup_hint"]


def test_calibration_by_horizon_real_prices(prices):
    entries = [{"date": "2024-03-01", "fund": "C", "confidence": 0.8}, {"date": "2024-06-03", "fund": "F", "confidence": 0.3}]
    out = d.calibration_by_horizon(entries, prices)
    assert set(out) == {21, 63} and out[21]["days"] == 21 and out[63]["n_complete"] == 2


def test_diary_release_rows(tmp_path):
    from tsppredictor.journal_insights import record_ift

    record_ift(tmp_path, when=date(2026, 11, 10), from_mix="G", to_mix="C", reason="test")
    rows = d.diary_release_rows(tmp_path, window_days=7)
    assert rows[0]["date"] == "2026-11-10" and isinstance(rows[0]["releases"], list)
    html = d.ift_month_sheet(tmp_path, "2026-11")
    assert "Unrestricted used: 1 of 2" in html and "nothing is sent to TSP" in html


# ---- add-ons on real data
def test_addon_pages_real_snapshot(snap, prices):
    c_r = prices["C"].pct_change().to_numpy()
    w = np.tile([0, 0, 1, 0, 0], (len(prices), 1)).astype(float)
    assert "Sit-Out Penalty Explorer" in d.sit_out_page(c_r, w)
    assert "Illustration only" in d.g_vs_f_page(prices, snap.monthly)
    xr = d.l_fund_xray_page(snap.daily, ["L2050"])
    assert "L2050" in xr
    heat = d.seasonality_heatmap(prices)
    assert len(heat["grid"]) == 12 and "chance" in heat["note"]
    assert "Seed 0, 300 repetitions" in d.fan_chart_page(c_r[-1500:], prices.index[-1500:])
    gpr = snap.gpr_daily
    col = next((x for x in gpr.columns if "spike" in x.lower()), None)
    if col is not None:
        assert "Small samples" in d.gpr_spike_page(prices, gpr[col].reindex(prices.index))
    assert d.scarcity_explainer(w[:10], w[:9], c_r[:10]).startswith("Not enough")
    assert set(d.ADDONS) >= {"sit_out", "ift_month_sheet"} and len(d.ADDONS) == 10


# ---- connectors
def test_connectors_off_by_default_and_validated():
    assert len(c.SPECS) == 10
    assert all(c.call(k)["ran"] is False for k in c.SPECS)
    with pytest.raises(ValueError, match="environment"):
        c.call("gdpnow", enabled=True, fetch=lambda x: x, params={"api_key": "x"})
    with pytest.raises(ValueError, match="symbol"):
        c.call("stooq", enabled=True, fetch=lambda x: x, params={"s": "rm -rf"})
    assert c.call("stooq", enabled=True, fetch=lambda x: x["params"], params={"s": "^spx"})["label"] == "outside evidence"
    with pytest.raises(ValueError, match="pdf or html"):
        c.call("quarto_render", enabled=True, fetch=lambda x: x, params={"format": "docx"})
    assert c.parse_cboe_csv("DATE,OPEN,HIGH,LOW,CLOSE\n12/02/2026,1,1,1,17.5\n") == {"2026-12-02": 17.5}
    assert c.term_structure_flag(14, 16, 18) == "contango" and c.term_structure_flag(30, 28, 25) == "backwardation"
    assert c.parse_stooq_csv("Date,Open,High,Low,Close,Volume\n2026-12-01,1,1,1,6000.5,0\n") == {"2026-12-01": 6000.5}
    pays = c.pay_dates_biweekly(date(2026, 1, 2), date(2026, 12, 31))
    assert len(pays) == 26 and pays[-1] == date(2026, 12, 18)
    assert c.dated_feature(2.1, date(2026, 12, 5), date(2026, 12, 3)) is None


def test_no_keys_in_new_files():
    for f in ("tsppredictor/dec03_pack.py", "tsppredictor/connectors/dec03.py"):
        text = open(os.path.join(os.path.dirname(__file__), "..", f)).read()
        assert "FRED_API_KEY=" not in text and "sk-" not in text
