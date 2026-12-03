from __future__ import annotations

import io
import json
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from tsppredictor import dec02_pack as d
from tsppredictor.calendar import TSPCalendar
from tsppredictor.connectors import dec02 as c
from tsppredictor.data.snapshot import load_snapshot


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def cal(snap):
    return TSPCalendar(pd.to_datetime(snap.daily["date"] if "date" in snap.daily else snap.daily.index))


def test_projection_label_on_real_calendar(cal):
    assert d.projection_label(cal, cal.last) == "observed"
    future = cal.next_business_day(cal.last + pd.Timedelta(days=200))
    assert d.projection_label(cal, future) == "projected"
    assert d.projection_label(cal, date(1990, 1, 1)) == "before data"


def test_month_end_reason_real_calendar(cal):
    last = cal.last_business_day_of_month(cal.last.year, cal.last.month) if cal.last.day > 20 else cal.last_business_day_of_month(2025, 10)
    trap = datetime(last.year, last.month, last.day, 13, 0)
    assert cal.is_month_end_trap(trap)
    assert "next month" in d.month_end_reason(cal, trap)
    morning = datetime(last.year, last.month, last.day, 9, 0)
    assert "same day" in d.month_end_reason(cal, morning)
    steps = d.posting_day_steps(cal, trap)
    assert len(steps) == 4 and "Month-end trap" in steps[-1]


def test_vintage_gap_sentence():
    assert "first-print" in d.vintage_gap_sentence({"rows": [{"series": "UNRATE", "first_print": True}]})
    s = d.vintage_gap_sentence({"rows": [{"series": "H15", "first_print": False, "gap_start": "2003-05", "gap_end": "2026-11", "gap_months": 283}]})
    assert "H15 has no first-print data for 283 months" in s and "revised" in s


def test_lag_cost_knee_and_sort():
    t = [{"compared_lag": 1, "cagr_lost_per_extra_lag": 0.0004}, {"compared_lag": 2, "cagr_lost_per_extra_lag": 0.003}, {"compared_lag": 3, "cagr_lost_per_extra_lag": 0.01}, {"compared_lag": 4, "cagr_lost_per_extra_lag": None}]
    assert d.lag_cost_knee(t)["compared_lag"] == 2
    assert d.lag_cost_knee(t, noise_floor=0.5) is None
    assert [r["compared_lag"] for r in d.sort_lag_costs(t)] == [3, 2, 1, 4]


def test_band_disclosure_and_trial_count(tmp_path):
    s = d.band_disclosure({"low": 0.01, "high": 0.03}, 7, 400)
    assert "seed 7, 400 resamples" in s and "0.0100 to 0.0300" in s and "not advice" in s
    log = tmp_path / "runs.jsonl"
    log.write_text("\n".join([json.dumps({"kind": "run"})] * 12 + ["not json", json.dumps({"kind": "note"})]))
    assert d.trial_count_from_log(log) == 12 and d.trial_count_from_log(tmp_path / "none") == 0
    rng = np.random.default_rng(0)
    v = d.honest_verdict(rng.normal(0.0002, 0.01, 500), 0.01, [-0.01, 0.03], log)
    assert v["n_trials"] == 12 and v["verdict"] == "Inconclusive"


def test_sparse_bins_with_real_reliability():
    from tsppredictor.backtest.honesty import reliability

    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(0.5, 0.6, 200), rng.uniform(0.9, 1.0, 5)])
    rel = reliability(p, (rng.uniform(size=205) < p).astype(float))
    assert d.sparse_bins(rel) == [9]


def test_import_counts_schedule_mismatch(tmp_path):
    assert d.import_preview_counts({"new_entries": [1, 2], "duplicate_ids": ["a"], "conflicts": []}) == {"new": 2, "same": 1, "changed": 0}
    end = d.schedule_end_month()
    assert len(end) == 7 and end >= "2026-01"
    assert d.mismatch_names({"problems": ["changed: data/a.json", "missing: index.html", "unlisted: x.csv", "snapshot MANIFEST.csv differs from the one this build used"]}) == ["data/a.json", "index.html", "x.csv", "snapshot/MANIFEST.csv"]


def test_addons(snap):
    assert d.replay_pages([{"release": "2026-10", "x": 1}, {"release": "2026-09"}, {"release": "2026-10"}])[1]["release"] == "2026-10"
    html_ = d.honesty_scoreboard([{"name": "Momentum", "excess_cagr": 0.012, "ci90": [-0.004, 0.03], "dsr": 0.71, "brier_skill": None, "verdict": "Inconclusive"}])
    assert "+1.20%" in html_ and "Inconclusive" in html_
    rep = d.journal_tag_report([{"decision_date": "2026-11-03", "tags": ["rebalance"]}, {"decision_date": "2026-11-20", "tags": ["Rebalance", "cpi"]}])
    assert rep["rebalance"] == {"2026-11": 2}
    assert "Reproduced: NO" in d.reproduction_receipt({"reproduced": False, "matched": 3, "differed": ["a.json"]}, "2026-12-02")
    assert isinstance(d.releases_card(date(2026, 12, 2)), list)
    strip = d.regime_strip(pd.Series([0, 0, 1, 1, 0], index=pd.date_range("2026-01-01", periods=5)))
    assert [r["state"] for r in strip] == [0, 1, 0]
    assert d.price_guard_summary({"ok": True}, {"ok": False})["ok"] is False
    heat = d.spread_heat({"matrix": {"C": {"C": 0, "G": 0.02}, "G": {"C": -0.02, "G": 0}}})
    assert {(h["row"], h["tone"]) for h in heat} == {("C", "pos"), ("G", "neg")}
    z = d.notebook_bundle({"b.txt": b"2", "a.txt": b"1"})
    assert zipfile.ZipFile(io.BytesIO(z)).namelist() == ["a.txt", "b.txt"] and z == d.notebook_bundle({"a.txt": b"1", "b.txt": b"2"})


def test_connectors_off_and_key_rules():
    assert len(c.SPECS) == 10
    for cid in c.SPECS:
        assert c.call(cid)["ran"] is False
    assert "ALPHAVANTAGE_API_KEY" in c.call("alpha_vantage", enabled=True, fetch=lambda r: r, env={})["reason"]
    with pytest.raises(ValueError):
        c.call("bls_v2", enabled=True, fetch=lambda r: r, params={"registrationkey": "x"})
    ok = c.call("bls_v2", enabled=True, fetch=lambda r: {"series": "CUUR0000SA0", "has_key": r["has_key"]}, env={})
    assert ok["ran"] and ok["data"]["has_key"] is False and ok["label"] == "context only"
    assert c.call("google_sheets", enabled=True, fetch=lambda r: r)["reason"] == "needs approval"
    with pytest.raises(ValueError):
        c.call("fiscaldata", enabled=True)
    x = c.crosscheck({"C": 0.021, "S": 0.03}, {"C": 0.02, "S": 0.05})
    assert [r["flag"] for r in x] == [False, True] and x[0]["label"] == "outside evidence"
