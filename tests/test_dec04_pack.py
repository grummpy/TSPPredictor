"""Dec 4 idea pack, on the bundled real snapshot and manifest where it can. Also adds tests for the most-used
previously untested functions (I2: cache_dir, number, bootstrap, gaps, walk_forward_gmm)."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tsppredictor import daily_lab, paths
from tsppredictor import dec04_pack as d
from tsppredictor.connectors import dec04 as c
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.models.ensemble import FUNDS
from tsppredictor.studies import event_window_study

TODAY = date(2026, 12, 4)


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def table():
    return d.macro_staleness_table(today=TODAY)


def test_staleness_real_manifest(table):
    assert len(table) == 40
    by = {r["series"]: r for r in table}
    assert by["BAA10Y"]["last"] == "2026-10-02" and by["BAA10Y"]["status"] == "stale" and by["BAA10Y"]["age_days"] == 63
    assert by["USREC"]["limit_days"] == 120
    assert all(r["status"] in ("ok", "stale", "undated") for r in table)


def test_refresh_order_most_used_first(table):
    order = d.refresh_order(table)
    assert order and order[0]["used_by"] == max(r["used_by"] for r in order)
    assert all(r["status"] == "stale" for r in order)
    assert d.refresh_order(table, usage={"DGS10": 99})[0]["series"] == "DGS10"


def test_small_sample_headline_real(snap):
    from tsppredictor.dec03_pack import event_sample_sizes

    rows = event_sample_sizes(event_window_study(snap.daily[list(FUNDS)], snap.events))
    s = d.small_sample_summary(rows)
    assert s["small"] == s["rows"] == 65 and s["headline"].startswith("All 65 rows")
    assert d.small_sample_summary([{"n": 40}, {"n": 3}])["headline"] == "1 of 2 rows have fewer than 10 events and are flagged small."


def test_local_only_sources_real():
    local = d.local_only_sources()
    paths_ = {r["path"] for r in local}
    assert "macro/ff3_factors_daily.csv" in paths_ and "macro/fred_BAA10Y.csv" in paths_
    assert "tsp_daily_share_prices.csv" not in paths_
    assert all(r["tier"] in ("B", "C") for r in local)
    assert {r["path"]: r["tier"] for r in local}["macro/primary/vix_history_cboe.csv"] == "C"
    note = d.local_data_note(["BAA10Y", "C"], local)
    assert "BAA10Y" in note and d.local_data_note(["C"], local) == ""


def test_next_ift_reset_skips_new_year():
    r = d.next_ift_reset(TODAY)
    assert r["resets_on"] == "2027-01-01" and r["first_business_day"] == "2027-01-04"
    assert d.next_ift_reset(date(2026, 5, 20))["first_business_day"] == "2026-06-01"


def test_unstable_regimes():
    s = pd.Series({2019: 0.95, 2020: 0.62, 2021: 0.81})
    assert d.unstable_regimes(s) == [{"period": "2020", "agreement": 0.62}]
    assert len(d.unstable_regimes(s, floor=0.9)) == 2
    assert "unstable" in d.regime_stability_chart(s)


def test_leak_gate_real_folds(snap):
    n = len(snap.daily)
    d.leak_gate(range(504, n, 21), h=21, lag=1)
    from tsppredictor.backtest import walkforward as wf

    orig = wf.last_train_index
    try:
        wf.last_train_index = lambda s, h, lag: s - 1
        with pytest.raises(d.FoldLeakError):
            d.leak_gate([600], h=21, lag=1)
    finally:
        wf.last_train_index = orig


def test_release_link_real_calendar():
    assert d.release_link({"series": "bls_cpi", "reference_month": "2026-10"}).startswith("https://www.bls.gov/")
    assert d.release_link({"series": "nope", "reference_month": "2026-10"}) is None


def test_untested_functions_covers_dec04():
    names = {r["function"] for r in d.untested_functions()}
    for f in ("macro_staleness_table", "refresh_order", "leak_gate", "calibration_toggle_payload", "untested_functions"):
        assert f not in names


def test_calibration_toggle():
    by = {21: {"bins": [1]}, 63: {"bins": [2]}}
    p = d.calibration_toggle_payload(by, 63)
    assert p["options"] == [21, 63] and p["calibration"] == {"bins": [2]}
    with pytest.raises(ValueError):
        d.calibration_toggle_payload(by, 5)


def test_stale_banner(table):
    assert "BAA10Y" in d.stale_banner(["BAA10Y"], table)
    assert d.stale_banner(["NOT_A_SERIES"], table) == ""


def test_addon_pages(table, tmp_path):
    assert "Macro Freshness Board" in d.macro_freshness_board(table)
    assert "needs" in d.sample_meter_page([{"category": "war", "n": 4}])
    plan = d.paycheck_planner(date(2026, 1, 2), 2026)
    assert sum(r["count"] for r in plan) == 26
    r = d.roth_split_explorer(500, 40, 0.22, 0.12)
    assert r["roth"] + r["traditional"] == r["yearly"]
    diary = tmp_path / "ift_diary.jsonl"
    from tsppredictor.journal_insights import _diary_path

    p = _diary_path(tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(x) for x in [{"date": "2026-03-02", "month": "2026-03", "to": "G"},
                                                  {"date": "2026-03-20", "month": "2026-03", "to": "C"}]) + "\n")
    assert "2 transfers recorded" in d.year_end_recap(tmp_path, 2026)
    assert d.ift_history_csv(tmp_path).count("\n") == 3
    cal = d.two_transfer_calendar(tmp_path, "2026-03")
    assert cal["left"] == 0 and "G Fund" in cal["rule"]
    assert "LEAK" not in d.leak_check_report([600, 900], 21, 1)
    sheet = d.data_license_sheet()
    assert not [x for x in sheet if x["committed"] and not x["may_commit"]]
    del diary


def test_connectors_off_and_local(tmp_path):
    assert c.call("fed_h15") == {"connector": "fed_h15", "ran": False, "reason": "off unless enabled"}
    with pytest.raises(ValueError):
        c.call("imf_sdmx", enabled=True, params={"api_key": "x"})
    snapfile = d.SNAPSHOT / "tsp_daily_share_prices.csv"
    v = c.call("frictionless", enabled=True, params={"path": str(snapfile)})
    assert v["data"]["valid"] and v["data"]["rows"] > 5000
    bad = tmp_path / "b.csv"
    bad.write_text("date,x\n2026-01-02,1\n2026-01-01,abc\n")
    assert not c.validate_csv(bad, {"fields": [{"name": "date", "type": "date"}, {"name": "x", "type": "number"}]})["valid"]
    g = c.changed_lines_untested({"a.py": [1, 2, 3]}, {"a.py": [1, 3]})
    assert g["untested"] == 1 and not g["pass"]


# ---- I2: the most-used functions the census found untested
def test_cache_dir_is_inside_repo():
    p = paths.cache_dir()
    assert p.exists() and p.name == "cache" and p.parent.name == "data"


def test_number_rejects_non_finite():
    assert daily_lab.number(3) == 3.0
    for bad in (float("nan"), float("inf"), "3", True):
        with pytest.raises(ValueError):
            daily_lab.number(bad)


def test_bootstrap_repeatable_and_bounded():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    a = daily_lab.bootstrap(vals, seed=1, block=2, reps=200)
    assert a == daily_lab.bootstrap(vals, seed=1, block=2, reps=200)
    lo, hi = a["interval"]
    assert 1.0 <= lo <= hi <= 6.0
    with pytest.raises(ValueError):
        daily_lab.bootstrap(vals, seed=1, block=9, reps=200)


def test_gaps_reports_missing_sessions():
    sessions = ["2026-12-01", "2026-12-02", "2026-12-03"]
    g = daily_lab.gaps(sessions, ["2026-12-01", "2026-12-03"], {"2026-12-02": ["chart"]})
    assert g == [{"date": "2026-12-02", "value": None, "affected": ["chart"]}]


def test_walk_forward_gmm_no_future_rows():
    from tsppredictor.models.regimes import walk_forward_gmm

    idx = pd.bdate_range("2015-01-01", "2019-12-31")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=["c_rv63", "c_dd", "spread_10y_3m", "vol_level"])
    a = walk_forward_gmm(frame, seed=0)
    b = walk_forward_gmm(frame.loc[:"2018-12-31"], seed=0)
    common = b.dropna().index
    assert (a.loc[common] == b.loc[common]).all()  # labels for 2016-2018 don't change when 2019 is added
