"""Nov 29 2026 idea pack: baseline age, per-flag accept, fan-chart settings, gap flags and the new pages."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from tsppredictor import studies
from tsppredictor.connectors import nov29 as conns
from tsppredictor.connectors import profiling as prof


def _prices(n=600, seed=0, vol=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    data = {f: 10 * np.cumprod(1 + rng.normal(0.0002, vol * (1 + i * 0.3), n)) for i, f in enumerate("GFCSI")}
    return pd.DataFrame(data, index=idx)


def _two_builds(tmp_path, change):
    store = tmp_path / "price_profile.json"
    p = _prices()
    prof.profile_snapshot(p, store, data_as_of="2021-01-01")
    p2 = change(p.copy())
    snap = prof.profile_snapshot(p2, store, data_as_of="2021-02-01")
    return store, snap


# --- improve ---------------------------------------------------------------

def test_imp01_func01_baseline_age_and_stale_hint(tmp_path):
    store = tmp_path / "price_profile.json"
    assert prof.baseline_age(store) == {"exists": False}
    snap = prof.profile_snapshot(_prices(), store, data_as_of="2021-04-30")
    assert snap["baseline_age"]["days"] == 0 and snap["baseline_age"]["set_at_source"] == "recorded"
    old = prof.baseline_age(store, data_as_of="2021-12-31")
    assert old["data_days"] == 245 and old["stale"] and "tsp profile acknowledge" in old["hint"]
    # A pre-Nov 29 baseline has no _set_at: fall back to the file time.
    data = json.loads(store.read_text())
    data.pop("_set_at")
    store.write_text(json.dumps(data))
    past = time.time() - 200 * 86400
    os.utime(store, (past, past))
    legacy = prof.baseline_age(store)
    assert legacy["set_at_source"] == "file time" and legacy["days"] >= 199 and legacy["stale"]


def test_imp02_imp04_imp09_fan_chart_settings_and_dropped_days(monkeypatch):
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0003, 0.01, 3000)
    rets[0] = np.nan
    rets[100:103] = np.nan
    fan = studies.fan_chart(rets, pd.bdate_range("2010-01-01", periods=3000))
    assert fan["settings"] == {"seed": 0, "n_boot": 2000, "block": 21, "dropped_non_finite": 4,
                               "dropped_inside_sample": 3, "sessions_used": 2996}
    assert "3 missing day(s)" in fan["note"]
    again = studies.fan_chart(rets, pd.bdate_range("2010-01-01", periods=3000), n_boot=2000, seed=0, block=21)
    assert again["paths"] == fan["paths"]
    monkeypatch.setenv("TSP_FAN_N_BOOT", "400")
    assert studies.fan_chart(rets, pd.bdate_range("2010-01-01", periods=3000))["settings"]["n_boot"] == 400
    with pytest.raises(ValueError):
        studies.fan_chart(rets, pd.bdate_range("2010-01-01", periods=3000), n_boot=10)
    p = fan["paths"]["5y"]
    assert p["p10"] < p["p25"] < p["p50"] < p["p75"] < p["p90"]


def test_imp04_func04_more_draws_steady_the_tails():
    rets = np.random.default_rng(5).normal(0.0003, 0.01, 2500)
    few = studies.fan_chart_stability(rets, n_boot=100)
    many = studies.fan_chart_stability(rets, n_boot=2000)
    assert many["by_horizon"]["5y"]["p90"]["range"] < few["by_horizon"]["5y"]["p90"]["range"]


def test_imp05_func05_block_sensitivity():
    rets = np.random.default_rng(6).normal(0.0003, 0.01, 2500)
    out = studies.block_sensitivity(rets, n_boot=200)
    assert set(out["bands"]) == {"5", "21", "63"} and all(out["bands"].values())
    assert out["p50_spread"]["1y"] >= 0
    tiny = studies.block_sensitivity(rets[:40], blocks=(5, 63), n_boot=60)
    assert tiny["bands"]["63"] is None and tiny["bands"]["5"]


def test_imp06_func06_partial_g_days_weighted():
    rets = np.array([0.05, 0.04, 0.03, -0.01, 0.0])
    weights = np.zeros((5, 5))
    weights[:, 0] = [1.0, 0.3, 0.0, 1.0, 0.0]
    weights[:, 2] = 1 - weights[:, 0]
    w = studies.weighted_missed_days(rets, weights, ks=(3,))
    assert w["rows"][0]["weighted_missed_return"] == pytest.approx(0.05 + 0.3 * 0.04)
    assert w["rows"][0]["partial_g_sessions"] == 1
    old = studies.missed_best_days(rets, weights, ks=(3,))["rows"][0]
    assert old["missed"] == 1 and old["partial_g_sessions"] == 1
    assert old["weighted_missed_return"] == pytest.approx(0.062)


def test_imp07_func07_new_gaps_and_nonpositive_prices(tmp_path):
    def damage(p):
        p.iloc[200:203, p.columns.get_loc("C")] = np.nan
        p.iloc[300, p.columns.get_loc("S")] = -1.0
        return p
    _, snap = _two_builds(tmp_path, damage)
    kinds = {(f["fund"], f["flag"]) for f in snap["flags"]}
    assert ("C", "new_nan_gaps") in kinds and ("S", "nonpositive_prices") in kinds
    assert any("missing day" in e for e in snap["explanations"])
    base = prof.profile(_prices())
    assert prof.gap_flags(base, damage(_prices()))[0]["flag"] == "new_nan_gaps"
    legacy = {k: {kk: vv for kk, vv in v.items() if kk not in ("nan_gaps", "nonpositive")} for k, v in base.items()}
    assert prof.gap_flags(legacy, damage(_prices())) == []  # old baselines don't flag old gaps


def test_imp08_func08_per_fund_thresholds(tmp_path):
    base = {"G": {"count": 10, "ret_std": 0.0001}, "C": {"count": 10, "ret_std": 0.01}}
    now = {"G": {"count": 10, "ret_std": 0.0002}, "C": {"count": 10, "ret_std": 0.02}}
    assert {f["fund"] for f in prof.compare(base, now)} == {"G", "C"}
    assert {f["fund"] for f in prof.compare(base, now, volatility_ratio={"G": 2.5})} == {"C"}
    with pytest.raises(ValueError):
        prof.compare(base, now, volatility_ratio={"G": 0.9})
    suggested = prof.fund_thresholds(_prices(n=1200))
    assert all(prof.VOLATILITY_RATIO <= v["threshold"] <= 4.0 for v in suggested.values())
    assert prof.fund_thresholds(_prices(n=100))["C"]["basis"].startswith("too little")
    store = tmp_path / "price_profile.json"
    prof.save_thresholds(store, {"G": 3.0, "C": 0.5})
    assert prof.load_thresholds(store) == {"G": 3.0}


def test_imp10_func09_sample_sizes_on_every_study():
    assert studies.sample_badge(3) == {"n": 3, "size": "small", "below_minimum": True, "minimum": 5}
    assert studies.sample_badge(25)["size"] == "medium" and studies.sample_badge(80)["size"] == "large"
    report = {"events": {"categories": [{"category": "war", "n_events": 4}, {"category": "fed", "n_events": 70}]},
              "gpr": {"n": 12, "funds": {"C": {"n": 12}}}}
    rows = studies.study_sample_sizes(report)
    assert {(r["label"], r["size"]) for r in rows if r["path"].startswith("/events")} == {("war", "small"), ("fed", "large")}
    assert any(r["below_minimum"] for r in rows)
    seasons = studies.seasonality(_prices(n=900))
    assert all("sample" in c for c in seasons["cells"])


# --- funcs -----------------------------------------------------------------

def test_func02_func03_accept_one_flag_keeps_the_rest(tmp_path):
    def shift(p):
        rng = np.random.default_rng(9)
        for f in ("C", "S"):
            p[f] = 10 * np.cumprod(1 + rng.normal(0, 0.06, len(p)))
        return p
    store, snap = _two_builds(tmp_path, shift)
    assert {f["fund"] for f in snap["flags"] if f["flag"] == "volatility_shift"} >= {"C", "S"}
    assert prof.accept_one_flag(store, "C", "rows_decreased", "x")["accepted"] is False
    res = prof.accept_one_flag(store, "C", "volatility_shift", "checked the source")
    assert res["accepted"] and res["remaining"] >= 1
    after = prof.profile_snapshot(shift(_prices()), store, data_as_of="2021-03-01")
    funds = {f["fund"] for f in after["flags"] if f["flag"] == "volatility_shift"}
    assert "C" not in funds and "S" in funds
    prof.keep_flag(store, "S", "volatility_shift", "watching")
    log = prof.acknowledge_log(store)
    assert [e["scope"] for e in log] == ["one", "keep"]
    assert log[0]["cleared"] == ["C:volatility_shift"] and log[0]["reason"] == "checked the source"
    prof.acknowledge_flags(store, reason="all understood")
    assert prof.acknowledge_log(store)[-1]["scope"] == "all"


def test_func10_profile_diff():
    a = {"funds": {"C": {"count": 10, "ret_std": 0.01, "last": 1.0}}, "l_funds": {}}
    b = {"funds": {"C": {"count": 12, "ret_std": 0.02, "last": 1.1}, "S": {"count": 1}}, "l_funds": {}}
    rows = {r["fund"]: r for r in prof.profile_diff(a, b)}
    assert rows["C"]["count"]["delta"] == 2 and rows["C"]["std_ratio"] == 2.0 and rows["S"]["change"] == "added"


# --- addons -----------------------------------------------------------------

def test_addons_pages_render(tmp_path):
    from tsppredictor import addons_nov29 as a

    store = tmp_path / "price_profile.json"
    p = _prices(n=800)
    prof.profile_snapshot(p, store, data_as_of="2021-01-01")
    dist = tmp_path / "dist"
    fan = studies.fan_chart(p["C"].pct_change().to_numpy(), p.index, n_boot=100)
    weights = np.tile([0.4, 0, 0.6, 0, 0], (len(p), 1)).astype(float)
    today = {"fund": "C", "fan": fan, "data_as_of": "2021-01-01",
             "best_days": studies.best_days_table(p["C"].pct_change().to_numpy(), weights, p.index, n=5)}
    harbor = {"f_drawdown_by_window": [{"id": "hiking_2022", "start": "2022-03-01", "end": "2023-07-31",
                                        "f_max_drawdown": -0.17, "g_max_drawdown": 0.0, "f_total_return": -0.1,
                                        "g_total_return": 0.05}], "note": "G has not fallen."}
    pages = a.write_nov29_pages(dist, prices=p, today=today, report={"events": {"categories": [{"category": "x", "n_events": 3}]}},
                                seasons=studies.seasonality(p), harbor=harbor, history=prof.profile_history(store=store), store=store)
    assert len(pages) == 10
    for name in pages:
        body = (dist / "addons" / name).read_text()
        assert "Not financial advice" in body or "not financial advice" in body.lower()
    assert json.loads((dist / "data" / "nov29-reproduce.json").read_text())["matches"] is True
    assert "F fell as much as 17.0%" in (dist / "addons" / "g-vs-f.html").read_text()
    lab = json.loads((dist / "data" / "nov29-fan-lab.json").read_text())
    assert len(lab["grid"]) == 27
    gaps = a.data_gap_calendar(p.assign(C=p["C"].where(p.index != p.index[50])))
    assert gaps["funds"]["C"]["missing"] == 1
    assert "below minimum" in (dist / "addons" / "confidence-badges.html").read_text()
    assert len(today["best_days"]["best"]) == 5 and today["best_days"]["best"][0]["g_share"] == 0.4


def test_server_accept_one_and_keep_need_header_and_reason(monkeypatch):
    from tsppredictor import cli

    calls = []
    monkeypatch.setattr(prof, "accept_one_flag", lambda s, f, fl, r: calls.append(("accept", f, fl, r)) or {"accepted": True})
    monkeypatch.setattr(prof, "keep_flag", lambda s, f, fl, r: calls.append(("keep", f, fl, r)) or {"kept": True})
    monkeypatch.setattr(prof, "acknowledge_flags", lambda reason="": calls.append(("all", reason)) or {"acknowledged": True})
    server = cli.make_server(0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, payload, header=True):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(), method="POST",
                                     headers={"X-TSP-Local": "1", "Content-Type": "application/json"} if header else {})
        return json.loads(urllib.request.urlopen(req).read())
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/profile/accept-one", {"fund": "C", "flag": "x", "reason": "r"}, header=False)
        assert e.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/profile/accept-one", {"fund": "C", "flag": "x"})
        assert e.value.code == 400
        assert post("/api/profile/accept-one", {"fund": "C", "flag": "x", "reason": "r"}) == {"accepted": True}
        assert post("/api/profile/keep", {"fund": "S", "flag": "y", "reason": "n"}) == {"kept": True}
        assert post("/api/profile/acknowledge", {"reason": "ok"}) == {"acknowledged": True}
    finally:
        server.shutdown()
    assert calls == [("accept", "C", "x", "r"), ("keep", "S", "y", "n"), ("all", "ok")]


# --- connectors ---------------------------------------------------------------

def test_conn01_bootstrap_check_native():
    rets = np.random.default_rng(1).normal(0.0003, 0.01, 2000)
    out = conns.arch_check(rets, n_boot=400)
    assert out["stationary"]["p10"] < out["stationary"]["p50"] < out["stationary"]["p90"]
    assert abs(out["difference"]["p50"]) < 0.1


def test_conn02_event_regression_finds_planted_effect():
    p = _prices(n=800)
    p["C"] = p["C"].copy()
    rets = p["C"].pct_change().fillna(0).to_numpy()
    rets[100:120] += 0.01
    p["C"] = 10 * np.cumprod(1 + rets)
    out = conns.event_regression(p, [str(p.index[100].date())], funds=("C", "F"))
    c = next(r for r in out["rows"] if r["fund"] == "C")
    assert c["event_effect"] > 0.005 and c["t"] > 2 and c["event_sessions"] == 20


def test_conn03_conn04_season_tests_and_tables():
    out = conns.seasonality_tests(_prices(n=1500))
    assert out["rows"] and all("p=" in r["plain"] for r in out["rows"])
    table = conns.report_table(pd.DataFrame({"a": [1]}), "T")
    assert "<table" in table["html"]


def test_conn05_to_conn10_generators_and_strip(tmp_path):
    assert conns.bokeh_fan({"available": False}, tmp_path / "x.html")["available"] is False
    book = conns.jupyter_book(tmp_path / "nodist", tmp_path / "book")
    assert (tmp_path / "book" / "_toc.yml").exists() and book["chapters"] == []
    assert "nbqa ruff notebooks" in conns.nbqa_commands()["commands"]
    assert "STUB" in conns.snakefile() and "rule all" in conns.snakefile()
    assert "dvc add data/snapshot" in conns.dvc_plan()["commands"]
    nb = {"cells": [{"cell_type": "code", "execution_count": 3, "outputs": [{"x": 1}], "metadata": {"ExecuteTime": 1}, "source": []}],
          "metadata": {"widgets": {}}}
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps(nb))
    assert conns.strip_folder(tmp_path) == [str(path)]
    clean = json.loads(path.read_text())
    assert clean["cells"][0]["outputs"] == [] and clean["cells"][0]["execution_count"] is None
    assert conns.strip_folder(tmp_path) == []
    assert set(conns.status()) == set(conns.OPTIONAL)


# --- build integration (shares the session build) -----------------------------

def test_build_writes_nov29_pages(built):
    from pathlib import Path

    dist = Path(built["dist"])
    for name in ("baseline-manager", "flag-queue", "fan-lab", "best-days", "data-gaps", "confidence-badges",
                 "profile-history", "seasonality-card", "g-vs-f", "reproduce"):
        assert (dist / "addons" / f"{name}.html").exists(), name
    today = json.loads((dist / "data" / "today.json").read_text())
    assert today["fan"]["settings"]["n_boot"] >= 2000 and "dropped_non_finite" in today["fan"]["settings"]
    assert "weighted_missed_return" in today["missed"]["rows"][0]
    meta = json.loads((dist / "data" / "meta.json").read_text())
    assert meta["price_profile"]["baseline_age"]["exists"] is True
    assert json.loads((dist / "data" / "nov29-reproduce.json").read_text())["matches"] is True
    assert 'href="addons/fan-lab.html"' in (dist / "index.html").read_text()


@pytest.mark.parametrize(
    "accepted",
    ["rows_decreased", "volatility_shift", "new_nan_gaps", "nonpositive_prices"],
)
def test_accept_one_flag_preserves_other_flags_for_same_fund(tmp_path, accepted):
    before = {"count": 100, "ret_std": 0.01, "nan_gaps": 0, "nonpositive": 0}
    now = {"count": 90, "ret_std": 0.03, "nan_gaps": 2, "nonpositive": 1}
    store = tmp_path / "price_profile.json"
    store.write_text(json.dumps({"C": before}))
    flags = prof.compare({"C": before}, {"C": now})
    assert len(flags) == 4
    prof._save_history(store, {"funds": {"C": now}, "flags": flags, "data_as_of": "2021-02-01"})
    result = prof.accept_one_flag(store, "C", accepted, "checked")
    assert result["accepted"] and result["remaining"] == 3
    baseline = json.loads(store.read_text())
    remaining = prof.compare(baseline, {"C": now})
    assert {f["flag"] for f in remaining} == {f["flag"] for f in flags} - {accepted}
