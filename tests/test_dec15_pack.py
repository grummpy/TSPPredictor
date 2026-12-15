"""Dec 15 idea pack, on the bundled real snapshot and on the real source samples saved in tests/fixtures (the dec15_* files
were downloaded 2026-12-15 from the publishers; only their tails or first rows are kept). Toy inputs appear only where a
hand calculation is the point and are labelled. The AAII table is member-only, so its test file is a FORMAT fixture built
here with made-up numbers, never AAII data. Pay figures, salaries and loans are fictional. No network."""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS
from tsppredictor import dec13_pack as d13
from tsppredictor import dec15_pack as d
from tsppredictor.cli import app
from tsppredictor.connectors import dec15 as conn

ROOT = Path(__file__).parents[1] / "tsppredictor"
FIX = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 12, 15, 14, 0, tzinfo=UTC)
runner = CliRunner()


@pytest.fixture(scope="module")
def px(snap):
    return snap.daily[list(FUNDS)]


def _ts(*days):
    return pd.DatetimeIndex(pd.to_datetime(list(days)))


# ---------------------------------------------------------------- I2 ensemble ablation (real monthly data)
@pytest.fixture(scope="module")
def monthly_inputs(snap):
    from tsppredictor.features.monthly import build_monthly_features, monthly_price_index

    return (build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly), monthly_price_index(snap.monthly))


@pytest.fixture(scope="module")
def ablation(monthly_inputs):
    feats, mpx = monthly_inputs
    return d.ensemble_ablation(feats, mpx, h=1, lag=1, cadence="monthly")


def test_ablation_has_the_full_ensemble_and_each_member_removed(ablation):
    assert [r["variant"] for r in ablation["rows"]] == ["full ensemble", "without logistic", "without rule", "without hgb"]
    assert ablation["members"] == ["logistic", "rule", "hgb"]
    assert ablation["window"]["periods"] > 300 and ablation["window"]["end"] == "2026-09-30"
    assert ablation["rows"][0]["cagr_vs_full_pp"] == 0.0
    for r in ablation["rows"]:
        assert np.isfinite([r["cagr"], r["max_drawdown"], r["ann_vol"], r["final_wealth"]]).all()
        assert -1 < r["max_drawdown"] < 0 and r["final_wealth"] > 0
    assert "no interval" in ablation["note"]  # one path per variant; the page must not claim significance


def test_ablation_full_row_equals_the_builds_monthly_ensemble(ablation, monthly_inputs):
    """The full-ensemble row must be the build's own number, not a re-implementation that drifts."""
    from tsppredictor.build import _run_block

    feats, mpx = monthly_inputs
    block = _run_block({"cadence": "monthly", "h": 1, "lag": 1, "fit_hgb": True, "primary": False}, feats, mpx,
                       pd.Series(dtype=float), [0])
    ens = next(r for r in block["rows"] if r["id"] == "ensemble")
    assert ens["oos_start"] == ablation["window"]["start"]
    assert ens["metrics"]["cagr"] == pytest.approx(ablation["rows"][0]["cagr"], abs=6e-5)


def test_ablation_without_the_boosted_trees_has_two_members_and_three_variants(monthly_inputs):
    feats, mpx = monthly_inputs
    res = d.ensemble_ablation(feats, mpx, fit_hgb=False, cadence="monthly")
    assert res["members"] == ["logistic", "rule"]
    assert [r["variant"] for r in res["rows"]] == ["full ensemble", "without logistic", "without rule"]


def test_ablation_page_renders_every_row(ablation):
    html = d.ensemble_ablation_page(ablation)
    for r in ablation["rows"]:
        assert r["variant"] in html
    assert "<table" in html and "Illustration only" in html


# ---------------------------------------------------------------- I1 regime transitions
def test_regime_matrix_hand_checked_toy():
    """TOY labels A A B B B A: session pairs AA AB BB BB BA; runs A, B, A."""
    lab = pd.Series(list("AABBBA"), index=pd.bdate_range("2024-01-01", periods=6))
    res = d.regime_transition_matrix(lab, min_runs=1)
    assert res["session_counts"]["A"] == {"A": 1, "B": 1}
    assert res["session_counts"]["B"] == {"A": 1, "B": 2}
    assert res["run_counts"]["A"]["B"] == 1 and res["run_counts"]["B"]["A"] == 1
    assert res["stay_prob"]["A"] == 0.5 and res["stay_prob"]["B"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["n_sessions"] == 6 and res["n_runs"] == 3  # 6 labelled sessions make 5 session-to-session steps


def test_regime_matrix_ignores_unavailable_without_inventing_transitions():
    lab = pd.Series(["A", "Unavailable", "A", "B"], index=pd.bdate_range("2024-01-01", periods=4))
    res = d.regime_transition_matrix(lab, min_runs=1)
    assert "Unavailable" not in res["states"]
    assert res["n_sessions"] == 3
    # the dropped day is closed up: A, A, B. It never becomes a state, and no step involves it
    assert res["session_counts"] == {"A": {"A": 1, "B": 1}, "B": {"A": 0, "B": 0}}


def test_regime_matrix_real_snapshot(snap):
    res = d.regime_transition_matrix(d.regime_labels_from_snapshot(snap))
    assert len(res["states"]) == 8 and res["first"] == "2004-03-17" and res["last"] == "2026-10-05"
    for s in res["states"]:
        probs = res["session_probs"][s]
        total = sum(probs.values())
        assert total == pytest.approx(1.0, abs=2e-3) or total == 0.0
    assert sum(sum(v.values()) for v in res["session_counts"].values()) == res["n_sessions"] - 1
    assert res["thin"], "some states have fewer than 20 exits and must be flagged thin"
    # a run never "moves" to itself
    assert all(res["run_counts"][s][s] == 0 for s in res["states"])
    assert "Educational" in res["note"]


def test_regime_page_marks_thin_rows(snap):
    res = d.regime_transition_matrix(d.regime_labels_from_snapshot(snap))
    html = d.regime_transition_page(res)
    assert "thin" in html.lower() and "<table" in html


# ---------------------------------------------------------------- I4 H.15 gaps
def test_h15_gap_note_toy():
    """TOY: Mon-Fri week, Wed blank (NaN), Fri absent from the file; sessions Mon-Fri."""
    h15 = pd.DataFrame({"date": _ts("2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07"),
                        "ust_10y": [4.0, 4.1, np.nan, 4.2]})
    days = _ts("2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08")
    res = d.h15_gap_note(h15, days, columns=["ust_10y"])
    s = res["series"]["ust_10y"]
    assert s["blank_rows"] == 1 and s["absent_weekdays"] == 0 and s["published_days"] == 3
    assert s["sessions_using_older_value"] >= 1 and s["weekdays_behind_latest_session"] == 1


def test_h15_gap_note_real_file_counts_the_blanks(snap, px):
    res = d.h15_gap_note(snap.h15, px.index)
    ust10 = res["series"]["ust_10y"]
    col = snap.h15.set_index("date")["ust_10y"]
    inside = col.loc[col.first_valid_index():col.last_valid_index()]  # before the series began is not a "gap"
    assert ust10["blank_rows"] == int(inside.isna().sum()) == 720
    assert ust10["first"] == "1962-01-02" and ust10["last"] == "2026-10-02"
    assert ust10["published_days"] == int(inside.notna().sum())
    assert all("blank" in n for n in res["notes"][:1])
    assert "never filled" in res["note"]


# ---------------------------------------------------------------- I3 LocalSend receipts
def test_receipt_records_hash_device_and_outcome(tmp_path):
    f = tmp_path / "journal.json"
    f.write_text('{"a": 1}', encoding="utf-8")
    ok = d.localsend_receipt(f, "192.168.4.20", device="MacBook", result={"sent": True}, now=NOW)
    import hashlib

    assert ok["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and ok["bytes"] == 8
    assert ok["status"] == "sent" and ok["error"] is None and ok["device"] == "MacBook" and ok["host"] == "192.168.4.20"
    bad = d.localsend_receipt(f, "192.168.4.20", error="refused", now=NOW)
    assert bad["status"] == "failed" and bad["error"] == "refused"
    # a sender that returns without confirming the upload is not recorded as sent
    unsure = d.localsend_receipt(f, "192.168.4.20", result={"sent": False}, now=NOW)
    assert unsure["status"] == "failed" and "did not confirm" in unsure["error"]


def test_send_with_receipt_logs_success_and_failure_and_survives_torn_lines(tmp_path):
    f = tmp_path / "out.json"
    f.write_text("{}", encoding="utf-8")
    calls = []

    def fake_send(path, host, **kw):
        calls.append((Path(path).name, host, kw))
        return {"sent": True}

    assert d.send_with_receipt(fake_send, f, "192.168.4.20", tmp_path, device="Mac", port=53317) ["sent"] is True
    assert calls[0][2]["port"] == 53317  # extra keywords reach the sender untouched

    def boom(path, host, **kw):
        raise OSError("connection refused")

    with pytest.raises(OSError):
        d.send_with_receipt(boom, f, "192.168.4.20", tmp_path, device="Mac")
    log = tmp_path / "localsend_receipts.jsonl"
    log.write_text(log.read_text(encoding="utf-8") + '{"torn": ', encoding="utf-8")
    rows = d.read_receipts(tmp_path)
    assert [r["status"] for r in rows] == ["sent", "failed"]  # the half-written last line is skipped, not fatal


def test_cli_export_localsend_writes_a_receipt(tmp_path, monkeypatch):
    import tsppredictor.cli as cli
    import tsppredictor.connectors.localsend as ls
    from tsppredictor.journal import append_entry, new_entry

    monkeypatch.setattr(cli, "user_dir", lambda: tmp_path)
    append_entry(tmp_path / "journal.jsonl", new_entry(decision_date="2026-12-15", fund="C", reason="test entry"))
    sent = []
    monkeypatch.setattr(ls, "send_file", lambda path, host, **kw: sent.append((host, kw["port"])) or {"sent": True})
    r = runner.invoke(app, ["export", "localsend", "--host", "192.168.4.20"])
    assert r.exit_code == 0, r.output
    assert sent == [("192.168.4.20", 53317)]
    rows = d.read_receipts(tmp_path)
    assert rows[-1]["status"] == "sent" and rows[-1]["host"] == "192.168.4.20" and len(rows[-1]["sha256"]) == 64
    listed = runner.invoke(app, ["localsend-receipts"])
    assert listed.exit_code == 0 and "192.168.4.20" in listed.output


def test_cli_export_localsend_refused_host_leaves_no_sent_receipt(tmp_path, monkeypatch):
    import tsppredictor.cli as cli
    from tsppredictor.journal import append_entry, new_entry

    monkeypatch.setattr(cli, "user_dir", lambda: tmp_path)
    append_entry(tmp_path / "journal.jsonl", new_entry(decision_date="2026-12-15", fund="C", reason="test entry"))
    r = runner.invoke(app, ["export", "localsend", "--host", "8.8.8.8"])
    assert r.exit_code != 0
    assert not any(x["status"] == "sent" for x in d.read_receipts(tmp_path))


# ---------------------------------------------------------------- I8 model fact sheets
@pytest.fixture(scope="module")
def sheets(snap):
    picks, _ = d13.rule_picks(snap)
    return d.model_fact_sheets(None, picks), picks


def test_fact_sheets_cover_every_rule_and_model(sheets):
    from tsppredictor.models.rules import RULES

    cards, _ = sheets
    assert [c["id"] for c in cards if c["kind"] == "rule"] == list(RULES)
    assert [c["id"] for c in cards if c["kind"] == "model"] == ["logistic", "hgb", "ensemble"]
    for c in cards:
        assert c["weaknesses"] and all(isinstance(w, str) and w for w in c["weaknesses"])


def test_fact_sheet_features_are_read_from_the_rule_code_not_typed(sheets):
    from tsppredictor.features.spec import FEATURES

    cards, _ = sheets
    known = {f.name for f in FEATURES}
    for c in cards:
        assert c["unknown_features"] == []  # every feature a rule touches exists in the feature dictionary
        if c["kind"] == "rule":
            assert c["data"], f"{c['id']} read no features"
            if c["id"] == "dual_momentum":  # a templated name, features[f"{fund}_dual_mom"], must expand to all three funds
                assert [r["feature"] for r in c["data"]] == ["c_dual_mom", "i_dual_mom", "s_dual_mom"]
            assert {row["feature"] for row in c["data"]} <= known
            assert all(row["source"] and row["publication_lag"] is not None for row in c["data"])


def test_fact_sheet_periods_match_the_real_picks(sheets):
    cards, picks = sheets
    for c in cards:
        if c["kind"] == "rule":
            pk = picks[c["name"]]
            live = pk[pk != "Unavailable"]
            assert c["period"] == {"first": str(live.index[0])[:10], "last": str(live.index[-1])[:10], "rows": len(live)}


def test_fact_sheet_page_lists_every_card_and_escapes_text(sheets):
    cards, _ = sheets
    html = d.model_fact_sheets_page(cards)
    assert html.count("Known weaknesses") == len(cards)
    bad = "<scr" + "ipt>x</scr" + "ipt>"
    tricky = [{**cards[0], "name": bad, "weaknesses": ["a & b"]}]
    out = d.model_fact_sheets_page(tricky)
    assert bad not in out and "&lt;script&gt;" in out and "a &amp; b" in out


# ---------------------------------------------------------------- I10 report search
def test_report_cards_parse_the_real_template():
    text = "".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "report" / "templates").glob("*.j2")))
    cards = d.report_cards(text)
    assert len(cards) >= 20
    titles = {c["title"] for c in cards}
    assert {"Transfer budget", "Calibration", "Regime ribbon"} <= titles
    hits = d.search_cards(cards, "monthly fund returns")
    assert hits and hits[0]["title"] == "Official monthly fund returns" and hits[0]["page"] == "history"
    assert d.search_cards(cards, "zzzznotthere") == []
    with pytest.raises(ValueError):
        d.search_cards(cards, "   ")


def test_search_cards_hand_checked_ranking():
    """TOY cards: a heading hit outranks body-only hits; every word must match; case is ignored."""
    cards = [{"page": "p", "id": None, "title": "Other", "text": "seasonality seasonality seasonality"},
             {"page": "q", "id": None, "title": "Seasonality", "text": "calendar months"},
             {"page": "r", "id": None, "title": "Lags", "text": "calendar only"}]
    assert [h["title"] for h in d.search_cards(cards, "SEASONALITY")] == ["Seasonality", "Other"]
    assert [h["title"] for h in d.search_cards(cards, "seasonality calendar")] == ["Seasonality"]
    assert d.search_cards(cards, "calendar", limit=1)[0]["title"] in ("Seasonality", "Lags")


def test_browser_search_helper_in_the_report_script():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    smoke = FIX / "dec15_search_smoke.js"
    out = subprocess.run([node, str(smoke), str(ROOT / "report" / "static" / "app.js")], capture_output=True, text=True, check=True)
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"defined": "function", "one": ["c1", "c2"], "heading_first": "c1", "both_words": ["c2"], "case": ["c3"],
                   "none": 0, "blank": 0, "html_is_text": 1}


def test_template_has_the_search_box_and_the_script_never_uses_innerhtml_for_it():
    tpl = (ROOT / "report" / "templates" / "index.html.j2").read_text(encoding="utf-8")
    assert 'id="card-search-input"' in tpl and 'id="card-search-results"' in tpl and '<label for="card-search-input">' in tpl
    js = (ROOT / "report" / "static" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js[js.index("function matchCards"):]


# ---------------------------------------------------------------- F11 C vs S
def test_cs_spread_matches_the_prices_it_came_from(px):
    res = d.cs_spread_tracker(px)
    s = res["summary"]
    c, sm = px["C"], px["S"]
    ok = c.notna() & sm.notna()
    c, sm = c[ok], sm[ok]
    assert s["first"] == str(c.index[0])[:10] and s["last"] == str(c.index[-1])[:10] and s["sessions"] == len(c)
    assert s["relative_end"] == pytest.approx(100 * (c.iloc[-1] / c.iloc[0]) / (sm.iloc[-1] / sm.iloc[0]), abs=0.006)
    want = (c.iloc[-1] / c.iloc[-64] - 1) - (sm.iloc[-1] / sm.iloc[-64] - 1)  # trailing 63-session return gap, C minus S
    assert res["rolling"].iloc[-1] == pytest.approx(want, abs=1e-9) and s["latest_rolling_pp"] == pytest.approx(want * 100, abs=0.006)
    assert 0.0 <= s["c_ahead_share"] <= 1.0 and s["lead_changes"] > 0


def test_cs_spread_toy_two_sessions():
    """TOY: C doubles, S flat, so C leads by 100 percentage points over any window covering both."""
    px = pd.DataFrame({"C": [10.0, 15.0, 20.0], "S": [10.0, 10.0, 10.0]}, index=pd.bdate_range("2024-01-01", periods=3))
    res = d.cs_spread_tracker(px, window=2)
    assert res["relative"].iloc[-1] == pytest.approx(200.0) and res["summary"]["c_ahead_share"] == 1.0
    assert res["summary"]["lead_changes"] == 0


# ---------------------------------------------------------------- F12 return calendar
def test_return_calendar_matches_the_monthly_file_and_annual_totals(snap):
    cal = d.return_calendar(snap.monthly, "C")
    m = snap.monthly.set_index(snap.monthly["month"].astype(str).str.slice(0, 7))["C Fund"]
    assert cal["months"] == int(m.notna().sum())
    assert cal["grid"][2020][4] == float(m["2020-04"]) and cal["best_pct"] == float(m.max()) and cal["worst_pct"] == float(m.min())
    annual = snap.annual.set_index("year")["C Fund"]
    checked = 0
    for year, total in cal["year_totals_pct"].items():
        if total is None or year not in annual.index or bool(snap.annual.set_index("year").loc[year, "is_partial_year"]):
            continue
        assert total == pytest.approx(float(annual[year]), abs=0.15), year  # monthly figures compound to the official annual return
        checked += 1
    assert checked >= 30


def test_return_calendar_leaves_incomplete_years_blank_and_rejects_unknown_funds():
    """TOY: 11 months in 2001 so no total; 12 months of +1% in 2002 compounds to 12.68%."""
    rows = [{"month": f"2001-{m:02d}", "C Fund": 1.0} for m in range(1, 12)] + [{"month": f"2002-{m:02d}", "C Fund": 1.0} for m in range(1, 13)]
    cal = d.return_calendar(pd.DataFrame(rows), "C")
    assert cal["year_totals_pct"] == {2001: None, 2002: 12.68}
    assert cal["grid"][2001][12] is None
    with pytest.raises(ValueError):
        d.return_calendar(pd.DataFrame(rows), "Z")
    assert "<table" in d.return_calendar_html(cal)


# ---------------------------------------------------------------- F13 adverse moves
def test_adverse_moves_real_covid_entry(px):
    res = d.post_ift_adverse_moves([{"date": "2020-02-19", "fund": "C"}], px, 21)
    row = res["rows"][0]
    c = px["C"].loc["2020-02-19":].iloc[:22]  # the entry close plus the next 21 sessions
    assert row["status"] == "complete" and row["sessions_seen"] == 21
    assert row["worst_move"] == pytest.approx(float((c.iloc[1:] / c.iloc[0] - 1).min()), abs=1e-4)
    assert row["worst_on"] == str((c.iloc[1:] / c.iloc[0]).idxmin().date()) == "2020-03-16"
    assert row["end_move"] == pytest.approx(float(c.iloc[-1] / c.iloc[0] - 1), abs=1e-4)
    assert res["small_sample"] is True


def test_adverse_moves_toy_and_incomplete_entries():
    """TOY path 100, 98, 103, 95, 110: worst move is -5% on day 3; an entry near the end is reported so far and marked partial."""
    idx = pd.bdate_range("2024-01-01", periods=5)
    toy = pd.DataFrame({"C": [100.0, 98.0, 103.0, 95.0, 110.0]}, index=idx)
    res = d.post_ift_adverse_moves([{"date": "2024-01-01", "fund": "C"}, {"date": "2024-01-04", "fund": "C"}], toy, days=3)
    first, late = res["rows"]
    assert first["worst_move"] == -0.05 and first["worst_on"] == "2024-01-04" and first["end_move"] == -0.05
    assert late["status"] == "partial" and late["sessions_seen"] == 1 and late["worst_move"] == 0.0  # only the last day is in so far
    assert res["scored"] == 2 and res["worst"] is first



# ---------------------------------------------------------------- F14 ribbons
def test_ribbons_collapse_when_every_block_is_identical():
    """TOY: a constant +0.1% a session. Any resample is the same path, so every band equals the actual curve."""
    r = pd.Series(0.001, index=pd.bdate_range("2020-01-01", periods=200))
    res = d.equity_ribbons(r, n_boot=40, block=21, seed=3)
    assert res["actual_end"] == pytest.approx(1.001 ** 200, abs=1e-4)
    for q in ("5", "25", "75", "95"):
        assert res["bands"][q][-1] == pytest.approx(res["actual"][-1], abs=1e-5)


def test_ribbons_real_returns_are_ordered_repeatable_and_end_at_the_real_curve(px):
    r = px["C"].pct_change().dropna().tail(1000)
    a = d.equity_ribbons(r, n_boot=60, seed=7)
    b = d.equity_ribbons(r, n_boot=60, seed=7)
    assert a == b and a != d.equity_ribbons(r, n_boot=60, seed=8)
    lo, q1, q3, hi = (np.array(a["bands"][k]) for k in ("5", "25", "75", "95"))
    assert (lo <= q1 + 1e-9).all() and (q1 <= q3 + 1e-9).all() and (q3 <= hi + 1e-9).all()
    assert a["actual_end"] == pytest.approx(float(np.prod(1 + r.to_numpy())), abs=1e-4)
    assert 0.0 <= a["share_resamples_below_actual_end"] <= 1.0 and "not a forecast" in a["note"]
    assert "<svg" in d.equity_ribbons_svg(a)


def test_ribbons_reject_bad_settings(px):
    r = px["C"].pct_change().dropna().tail(300)
    with pytest.raises(ValueError):
        d.equity_ribbons(r.head(50), block=21)
    with pytest.raises(ValueError):
        d.equity_ribbons(r, n_boot=0)
    with pytest.raises(ValueError):
        d.equity_ribbons(r, quantiles=(95, 5))


# ---------------------------------------------------------------- F16 IFT timing slippage
def test_slippage_uses_the_noon_cutoff_and_the_real_prices(px, tsp_calendar):
    reqs = [{"requested_at": "2026-09-22T10:00", "fund": "C"}, {"requested_at": "2026-09-22T13:00", "fund": "C"},
            {"requested_at": "2026-09-22T17:00", "fund": "C"}]
    res = d.ift_timing_slippage(reqs, px, tsp_calendar)
    before_noon, after_noon, after_close = res["rows"]
    assert (before_noon["last_known_close"], before_noon["posts_at_close"]) == ("2026-09-21", "2026-09-22")
    assert (after_noon["last_known_close"], after_noon["posts_at_close"]) == ("2026-09-21", "2026-09-23")
    assert (after_close["last_known_close"], after_close["posts_at_close"]) == ("2026-09-22", "2026-09-23")
    c = px["C"]
    assert before_noon["fund_move"] == pytest.approx(float(c["2026-09-22"] / c["2026-09-21"] - 1), abs=6e-5)
    assert after_noon["fund_move"] == pytest.approx(float(c["2026-09-23"] / c["2026-09-21"] - 1), abs=6e-5)
    assert after_close["fund_move"] == pytest.approx(float(c["2026-09-23"] / c["2026-09-22"] - 1), abs=6e-5)
    assert after_noon["sessions_between"] == 2 and res["scored"] == 3 and res["small_sample"] is True


def test_slippage_weekend_and_unscorable_requests(px, tsp_calendar):
    res = d.ift_timing_slippage([{"requested_at": "2026-09-19T09:00", "fund": "C"},  # a Saturday
                                 {"requested_at": "2026-10-09T10:00", "fund": "C"}], px, tsp_calendar)
    sat, later = res["rows"]
    assert sat["last_known_close"] == "2026-09-18" and sat["posts_at_close"] == "2026-09-21"
    assert later["status"] == "no_price" and "fund_move" not in later  # past the share-price file: never guessed
    assert res["scored"] == 1


# ---------------------------------------------------------------- F17 inversions
def test_inversion_runs_toy_with_blank_day_in_the_middle():
    """TOY: -0.2, -0.1, (blank), -0.3, +0.1: the blank neither ends nor starts a stretch, so it is one run of 3 readings."""
    h15 = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=5), "effr": 5.0, "ust_3m": 5.0, "ust_2y": 5.0, "ust_10y": 5.0,
                        "spread_10y_2y": [-0.2, -0.1, np.nan, -0.3, 0.1], "spread_10y_3m": [-0.2, -0.1, np.nan, -0.3, 0.1]})
    runs = d.inversion_runs(h15, "spread_10y_2y")
    assert len(runs) == 1
    assert runs[0] == {"start": "2024-01-01", "end": "2024-01-04", "readings": 3, "deepest": -0.3,
                       "deepest_on": "2024-01-04", "still_inverted_at_last_reading": False}


def test_inversion_runs_real_file_boundaries_are_consistent(snap):
    from tsppredictor.data.snapshot import clean_h15

    runs = d.inversion_runs(snap.h15, "spread_10y_3m")
    s = clean_h15(snap.h15).assign(date=lambda f: pd.to_datetime(f["date"])).set_index("date")["spread_10y_3m"].dropna()
    assert any(r["start"] <= "2023-03-01" <= r["end"] for r in runs)  # the 2022-2023 inversion
    for r in runs:
        stretch = s[r["start"]:r["end"]]
        assert (stretch < 0).all() and len(stretch) == r["readings"] and abs(stretch.min() - r["deepest"]) < 0.006
    ends = [pd.Timestamp(r["end"]) for r in runs if not r["still_inverted_at_last_reading"]]
    assert all((s[s.index > e].iloc[0] >= 0) for e in ends)  # the next published reading after a run is not inverted
    svg = d.inversion_chart_svg(snap.h15)
    assert "<svg" in svg


# ---------------------------------------------------------------- F18 yearly overlay
def test_yearly_overlay_each_year_matches_its_own_prices(px):
    res = d.yearly_overlay(px, "C")
    c = px["C"].dropna()
    y = res["years"][2024]
    prior = c[c.index.year < 2024].iloc[-1]
    cur = c[c.index.year == 2024]
    assert y["sessions"] == len(cur) and y["path"][-1] == pytest.approx(cur.iloc[-1] / prior * 100, abs=1e-3)
    assert y["return_pct"] == pytest.approx((cur.iloc[-1] / prior - 1) * 100, abs=6e-3) and y["partial_start"] is False
    first = res["years"][min(res["years"])]
    assert first["partial_start"] is True
    assert res["years"][2026]["ends"] == "2026-10-05" and res["years"][2026]["partial_end"] is True
    with pytest.raises(ValueError):
        d.yearly_overlay(px, "Z")
    assert "<svg" in d.yearly_overlay_svg(d.yearly_overlay(px, "C", first_year=2020))


# ---------------------------------------------------------------- F19 G Fund opportunity
def _monthly_toy():
    return pd.DataFrame({"month": ["2020-02", "2020-03", "2020-04"], "G Fund": [0.2, 0.2, 0.2], "C Fund": [-8.0, -12.5, 12.0]})


def test_g_opportunity_toy_hand_checked():
    """TOY: held G at the 2020-01 and 2020-03 month ends, so months 2020-02 (C -8%) and 2020-04 (C +12%) apply."""
    held = pd.Series(["G", "C", "G"], index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))
    res = d.g_fund_opportunity(held, _monthly_toy(), "C")
    assert res["months_in_g"] == 2
    assert [r["month"] for r in res["rows"]] == ["2020-02", "2020-04"]
    assert res["rows"][0]["cost_pp"] == -8.2 and res["rows"][1]["cost_pp"] == 11.8  # baseline minus G, in points
    assert res["months_baseline_ahead"] == 1 and res["months_g_ahead"] == 1 and res["net_pp"] == pytest.approx(3.6, abs=1e-6)
    assert res["sum_cost_pp"] == 11.8 and res["sum_saved_pp"] == 8.2
    assert res["small_sample"] is True


def test_g_opportunity_real_rule_matches_the_monthly_file(snap):
    picks, _ = d13.rule_picks(snap)
    held = next(iter(picks.values()))
    res = d.g_fund_opportunity(held, snap.monthly, "C")
    m = snap.monthly.set_index(snap.monthly["month"].astype(str).str.slice(0, 7))
    for r in res["rows"][:25]:
        assert r["g_pct"] == pytest.approx(float(m.loc[r["month"], "G Fund"]), abs=0.006)
        assert r["baseline_pct"] == pytest.approx(float(m.loc[r["month"], "C Fund"]), abs=0.006)
    assert res["months_in_g"] == len(res["rows"]) == res["months_baseline_ahead"] + res["months_g_ahead"] + sum(r["cost_pp"] == 0 for r in res["rows"])
    with pytest.raises(ValueError):
        d.g_fund_opportunity(held, snap.monthly.drop(columns=["G Fund"]), "C")


# ---------------------------------------------------------------- F30 disagreement diary
def test_diary_toy_hand_checked_and_idempotent(tmp_path):
    """TOY: the models split in 2020-02 only; the next month (2020-03) C was -12.5% and G +0.2%, so G's model was right."""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    a = pd.Series(["C", "C", "G", "Unavailable"], index=idx)
    b = pd.Series(["C", "G", "G", "G"], index=idx)
    res = d.disagreement_diary(a, b, _monthly_toy(), "rule", "model")
    assert res["months_compared"] == 3 and res["disagreements"] == 1 and res["scored"] == 1  # the Unavailable month is left out
    assert res["rows"][0]["decided"] == "2020-02-29" and res["rows"][0]["better"] == "model"
    assert res["wins"] == {"rule": 0, "model": 1, "tie": 0}
    path = tmp_path / "diary.jsonl"
    assert d.append_diary(path, res) == 1 and d.append_diary(path, res) == 0
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_diary_real_rules_counts_add_up(snap):
    picks, _ = d13.rule_picks(snap)
    names = list(picks)
    res = d.disagreement_diary(picks[names[0]], picks[names[1]], snap.monthly, "a", "b")
    assert res["scored"] + res["pending_or_missing"] == res["disagreements"] > 0
    assert sum(res["wins"].values()) == res["scored"]
    for r in res["rows"][:20]:
        assert r["a"] != r["b"]
        better = "a" if r["a return %"] > r["b return %"] else "b" if r["b return %"] > r["a return %"] else "tie"
        assert r["better"] == better



# ---------------------------------------------------------------- A21 FERS pension sketch (hand calculations)
def test_high3_picks_the_best_three_consecutive_years():
    r = d.high3_from_salaries([7_000_000, 7_500_000, 8_000_000, 9_000_000])
    assert r["high3_cents"] == 8_166_667  # (75,000 + 80,000 + 90,000) / 3, half-up to the cent
    assert r["of"] == 4
    with pytest.raises(ValueError):
        d.high3_from_salaries([7_000_000, 7_500_000])


def test_pension_sketch_hand_calculation():
    """$80,000 high-3, 25 years 6 months, retiring at 62: 1.1% x 8,000,000 cents x 25.5 = 2,244,000 cents a year."""
    r = d.fers_pension_sketch(8_000_000, 25, 6, 62, "none")
    assert r["rate_bump_applied"] and r["unreduced_annual_cents"] == 2_244_000 and r["annual_cents"] == 2_244_000
    p = d.fers_pension_sketch(8_000_000, 25, 6, 62, "partial")  # 5% survivor reduction, survivor gets 25%
    assert p["annual_cents"] == 2_131_800 and p["monthly_cents"] == 177_650 and p["survivor_annual_cents"] == 561_000
    f = d.fers_pension_sketch(8_000_000, 25, 6, 62, "full")  # 10% reduction, survivor gets 50%
    assert f["annual_cents"] == 2_019_600 and f["survivor_annual_cents"] == 1_122_000
    assert "opm.gov" in p["source"] and p["source_checked"] == "2026-12-15"


def test_pension_sketch_rate_bump_needs_age_62_and_20_years():
    assert d.fers_pension_sketch(8_000_000, 25, 6, 60)["unreduced_annual_cents"] == 2_040_000  # 1.0%
    assert d.fers_pension_sketch(8_000_000, 19, 11, 62)["rate_percent"] == 1.0  # 19y11m is under 20 years
    assert d.fers_pension_sketch(8_000_000, 20, 0, 62)["rate_percent"] == 1.1


@pytest.mark.parametrize("args", [(8_000_000, 25, 12, 62), (8_000_000, 0, 0, 62), (8_000_000, 25, 0, 62, "half"), (-1, 25, 0, 62)])
def test_pension_sketch_rejects_bad_inputs(args):
    with pytest.raises((ValueError, TypeError)):
        d.fers_pension_sketch(*args)


# ---------------------------------------------------------------- A22 loan impact
def test_loan_impact_hand_checked_without_interest():
    """TOY returns +10%, -10%, 0% on a $1,000 balance with a $300 interest-free 3-month loan.
    Keep: 100,000 -> 110,000 -> 99,000 -> 99,000. Loan: 70,000 -> 77,000 +10,000 -> 87,000 -> 78,300 +10,000 -> 88,300 -> +10,000 = 98,300."""
    m = pd.DataFrame({"month": ["2001-01", "2001-02", "2001-03"], "C Fund": [10.0, -10.0, 0.0]})
    r = d.loan_impact(m, "C", "2001-01", 100_000, 30_000, 3, 0.0)
    assert (r["end_without_loan_cents"], r["end_with_loan_cents"], r["gap_cents"]) == (99_000, 98_300, 700)
    assert r["monthly_payment_cents"] == 10_000 and r["total_paid_cents"] == 30_000 and r["interest_paid_cents"] == 0
    assert r["growth_on_loan_money_cents"] == -300 and r["owed_at_end_cents"] == 0


def test_loan_payment_matches_the_standard_amortisation_figure():
    """$100,000 over 12 months at 12% a year is the textbook $8,884.88 a month."""
    m = pd.DataFrame({"month": [f"2001-{k:02d}" for k in range(1, 13)], "C Fund": 0.0})
    r = d.loan_impact(m, "C", "2001-01", 20_000_000, 10_000_000, 12, 12.0)
    assert r["monthly_payment_cents"] == 888_488 and r["owed_at_end_cents"] == 0
    assert r["total_paid_cents"] == pytest.approx(12 * 888_488, abs=12) and r["interest_paid_cents"] == pytest.approx(661_856, abs=15)
    assert r["total_paid_cents"] - r["interest_paid_cents"] == 10_000_000  # principal is repaid exactly
    assert r["gap_cents"] == 0 + (r["end_without_loan_cents"] - r["end_with_loan_cents"])


def test_loan_impact_real_stretch_and_refusals(snap):
    r = d.loan_impact(snap.monthly, "C", "2019-01", 10_000_000, 3_000_000, 24, 5.0)
    assert r["from"] == "2019-01" and r["to"] == "2020-12" and r["end_without_loan_cents"] > 10_000_000
    cs = snap.monthly.set_index(snap.monthly["month"].astype(str).str.slice(0, 7))["C Fund"].loc["2019-01":"2020-12"] / 100
    assert r["end_without_loan_cents"] == pytest.approx(10_000_000 * float(np.prod(1 + cs)), rel=1e-6)
    with pytest.raises(ValueError, match="2026-10"):
        d.loan_impact(snap.monthly, "C", "2026-08", 10_000_000, 1_000_000, 6, 5.0)  # the file ends 2026-09: never bridged
    with pytest.raises(ValueError):
        d.loan_impact(snap.monthly, "C", "2019-01", 1_000_000, 2_000_000, 12, 5.0)  # loan larger than the balance


# ---------------------------------------------------------------- A23 RMD
@pytest.mark.parametrize("birth,age,reach,first_due", [(1955, 73, 2028, "2029-04-01"), (1960, 75, 2035, "2036-04-01"), (1965, 75, 2040, "2041-04-01")])
def test_rmd_timeline_dates(birth, age, reach, first_due):
    r = d.rmd_timeline(birth)
    assert (r["rmd_age"], r["reach_age_in"], r["first_due"]) == (age, reach, first_due)
    assert "irs.gov" in r["source"] and r["source_checked"] == "2026-12-15"


def test_rmd_timeline_working_past_the_age_waits_for_separation_and_flags_1959():
    r = d.rmd_timeline(1955, separation_year=2032)
    assert r["first_rmd_year"] == 2032 and r["first_due"] == "2033-04-01"
    assert d.rmd_timeline(1959)["ambiguous_birth_year"] is True and d.rmd_timeline(1960)["ambiguous_birth_year"] is False
    with pytest.raises(ValueError):
        d.rmd_timeline(1950)


def test_rmd_estimate_is_balance_over_divisor():
    assert d.rmd_estimate(50_000_000, 26.5)["rmd_cents"] == 1_886_792  # $500,000 / 26.5
    for bad in (0, -1):
        with pytest.raises(ValueError):
            d.rmd_estimate(50_000_000, bad)


# ---------------------------------------------------------------- A24 survivor income
A = {"name": "A", "pension": 400_000, "pension_survivor": 100_000, "social_security": 250_000, "tsp_withdrawal": 150_000}
B = {"name": "B", "social_security": 180_000, "tsp_withdrawal": 100_000}


def test_survivor_income_hand_checked_both_directions():
    r = d.survivor_income(A, B, "a")
    assert r["before_cents"] == 1_080_000  # 400 + 250 + 150 + 180 + 100 (the survivor benefit is not income until a death)
    assert r["after_cents"] == 600_000  # 100 survivor pension + 250 larger SS + 100 own TSP + 150 A's TSP stream
    assert r["drop_cents"] == 480_000 and r["after_share_of_before"] == 0.5556
    assert d.survivor_income({**A, "tsp_continues": False}, B, "a")["after_cents"] == 450_000
    assert d.survivor_income(A, B, "b")["after_cents"] == 900_000  # own pension 400 + SS 250 + own TSP 150 + B's TSP 100
    assert sum(x["cents"] for x in r["lines"]) == r["after_cents"]
    with pytest.raises(ValueError):
        d.survivor_income(A, B, "c")


# ---------------------------------------------------------------- A26 military deposit
def test_military_deposit_payback_hand_checked():
    """3% of $30,000 = $900 plus $150 interest = $1,050. At 62 with 25y6m the rate is 1.1%, so 4 extra years add
    0.011 x $80,000 x 4 = $3,520 a year; payback = 1,050 / 3,520 = 0.30 years."""
    r = d.military_deposit_payback(3_000_000, 15_000, 48, 8_000_000, 25, 6, 62)
    assert r["deposit_base_cents"] == 90_000 and r["deposit_cents"] == 105_000
    assert r["annual_gain_cents"] == 352_000 and r["payback_years"] == 0.3
    assert r["gain_over_retirement_cents"] == 10_560_000 and r["net_over_retirement_cents"] == 10_455_000
    assert d.military_deposit_payback(3_000_000, 15_000, 48, 8_000_000, 25, 6, 60)["annual_gain_cents"] == 320_000  # 1.0% below 62


# ---------------------------------------------------------------- A27 withdrawal order
def test_withdrawal_sequencer_hand_checked_first_year():
    r = d.withdrawal_sequencer(40_000_000, 10_000_000, 6_000_000, 1_000_000, 5_000_000, years=2)["orders"]
    fb, tf, rf = (r[k]["rows"][0] for k in ("fill bracket", "traditional first", "roth first"))
    assert (fb["from_traditional"], fb["from_roth"], fb["taxable_income"], fb["over_ceiling"]) == (4_000_000, 2_000_000, 5_000_000, False)
    assert (tf["from_traditional"], tf["from_roth"], tf["taxable_income"], tf["over_ceiling"]) == (6_000_000, 0, 7_000_000, True)
    assert (rf["from_roth"], rf["from_traditional"], rf["taxable_income"]) == (6_000_000, 0, 1_000_000)


@pytest.mark.parametrize("growth", [0.0, 4.0])
def test_withdrawal_sequencer_conserves_money_and_reports_shortfalls(growth):
    res = d.withdrawal_sequencer(10_000_000, 5_000_000, 8_000_000, 0, 3_000_000, years=3, growth_pct=growth)["orders"]
    for name, o in res.items():
        for row in o["rows"]:
            assert row["from_traditional"] + row["from_roth"] + row["shortfall"] == 8_000_000, name
            assert min(row["traditional_left"], row["roth_left"]) >= 0
    if growth == 0.0:  # 150,000 in total: year 1 takes 80,000, year 2 finds only 70,000 left, whatever the order
        assert all(o["ran_short_in_year"] == 2 for o in res.values())
        assert all(sum(r["from_traditional"] + r["from_roth"] for r in o["rows"]) == 15_000_000 for o in res.values())
    with pytest.raises(ValueError):
        d.withdrawal_sequencer(1, 1, 1, 0, 1, years=0)


# ---------------------------------------------------------------- A28 statement checker
def test_statement_checker_rounds_half_up_and_flags_the_difference():
    rows = [{"pay_date": "2026-01-23", "basic_pay_cents": 333_333, "tsp_cents": 16_000},   # expected 16,666.65 -> 16,667; under by 667
            {"pay_date": "2026-01-09", "basic_pay_cents": 400_000, "tsp_cents": 20_001}]   # exact 20,000; one cent over is inside tolerance
    r = d.check_statements(rows, 5.0)
    assert [x["pay_date"] for x in r["rows"]] == ["2026-01-09", "2026-01-23"]  # sorted by date
    assert r["rows"][0]["status"] == "matches" and r["rows"][0]["difference_cents"] == 1
    assert r["rows"][1]["expected_cents"] == 16_667 and r["rows"][1]["difference_cents"] == -667 and r["rows"][1]["status"] == "under"
    assert r["flagged"] == 1 and r["rows"][1]["year_to_date_cents"] == 36_001
    over = d.check_statements([{"pay_date": "2026-01-09", "basic_pay_cents": 400_000, "tsp_cents": 25_000}], 5.0, annual_limit_cents=24_000)
    assert over["rows"][0]["status"] == "over" and over["rows"][0]["over_annual_limit"] is True
    with pytest.raises(ValueError):
        d.check_statements([], 101)


# ---------------------------------------------------------------- A29 story mode
def test_story_steps_match_the_price_file(snap, px):
    steps = d.fund_story(snap.events, px)
    assert len(steps) >= 20
    first = steps[0]
    i = px.index.get_loc(pd.Timestamp(first["reaction_session"]))
    for fund, move in first["moves"][1].items():
        assert move == pytest.approx(float(px[fund].iloc[i] / px[fund].iloc[i - 1] - 1), abs=6e-5)
    assert [s["reaction_session"] for s in steps] == sorted(s["reaction_session"] for s in steps)
    last = first["window_for_ranking"]
    ranked = sorted(first["moves"][last].items(), key=lambda kv: kv[1], reverse=True)
    assert first["led"] == ranked[0][0] and first["lagged"] == ranked[-1][0]
    cats = {s["category"] for s in steps}
    one = d.fund_story(snap.events, px, categories=[sorted(cats)[0]])
    assert one and {s["category"] for s in one} == {sorted(cats)[0]} and len(d.fund_story(snap.events, px, limit=3)) == 3
    assert "<h" in d.fund_story_page(steps[:3])



# ---------------------------------------------------------------- connectors: parsers on real saved samples
def _xlsx(rows, sheet="sheet1"):
    """A minimal .xlsx in the layout Excel writes (shared strings for text, plain numbers), for the reader tests."""
    shared, sst, body = {}, [], []
    cols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for n, row in enumerate(rows, start=1):
        cells = []
        for i, v in enumerate(row):
            ref = f"{cols[i]}{n}"
            if v is None:
                continue
            if isinstance(v, str):
                k = shared.setdefault(v, len(shared))
                if k == len(sst):
                    sst.append(v)
                cells.append(f'<c r="{ref}" t="s"><v>{k}</v></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{v!r}</v></c>')
        body.append(f'<row r="{n}">{"".join(cells)}</row>')
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{"".join(body)}</sheetData></worksheet>')
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in sst) + "</sst>")
    return buf.getvalue()


def test_xlsx_reader_roundtrip_blanks_and_bad_files():
    rows = [["Date", "x", "y"], ["1960:03:01", 1.5, None], ["a & b", None, 3.0]]
    got = conn.read_xlsx_rows(_xlsx(rows))
    assert got == [["Date", "x", "y"], ["1960:03:01", 1.5], ["a & b", None, 3.0]]  # a trailing blank is trimmed, a middle one kept
    with pytest.raises(ValueError, match="not an .xlsx"):
        conn.read_xlsx_rows(b"this is not a zip")
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("docProps/app.xml", "<x/>")
    with pytest.raises(ValueError, match="first worksheet"):
        conn.read_xlsx_rows(empty.getvalue())


def test_excel_serial_dates():
    assert conn.excel_date(34274.0) == "1993-11-01" and conn.excel_date(45658.0) == "2025-01-01"


def test_fred_samples_parse_with_blanks_kept_as_none():
    wei = conn.parse_fred_csv((FIX / "dec15_fred_wei_tail.csv").read_text(encoding="utf-8"))
    assert wei[-1] == {"series": "WEI", "date": "2026-12-05", "value": 3.13} and len(wei) == 8
    kc = conn.parse_fred_csv((FIX / "dec15_fred_kclmci_tail.csv").read_text(encoding="utf-8"))
    assert {r["series"] for r in kc} == {"FRBKCLMCIM", "FRBKCLMCILA"}
    gap = conn.parse_fred_csv("observation_date,WEI\n2026-12-05,3.13\n2026-12-12,.\n")
    assert gap[-1]["value"] is None
    with pytest.raises(ValueError):
        conn.parse_fred_csv("<html>blocked</html>")


def test_ofr_ecb_and_dts_samples():
    ofr = conn.parse_ofr_fsi((FIX / "dec15_ofr_fsi_excerpt.csv").read_text(encoding="utf-8"))
    last = ofr[-1]
    assert last["date"] >= "2026-12-04" and set(last["contributions"]) >= {"Credit", "Equity valuation", "Volatility", "United States"}
    assert abs(sum(v for k, v in last["contributions"].items() if k in ("Credit", "Equity valuation", "Safe assets", "Funding", "Volatility"))
               - last["fsi"]) < 0.01  # the five category contributions add up to the index
    ecb = conn.parse_ecb_rates((FIX / "dec15_ecb_policy_rates.csv").read_text(encoding="utf-8"))
    assert {r["rate"] for r in ecb} == {"main_refinancing", "deposit_facility", "marginal_lending"}
    assert [r["effective"] for r in ecb if r["rate"] == "deposit_facility"] == sorted(r["effective"] for r in ecb if r["rate"] == "deposit_facility")
    dts = conn.parse_dts_cash((FIX / "dec15_dts_cash.json").read_bytes())
    assert dts and dts == sorted(dts, key=lambda r: r["date"]) and all(r["tga_close_musd"] > 0 for r in dts)
    with pytest.raises(ValueError):
        conn.parse_ofr_fsi("a,b\n1,2\n")
    with pytest.raises(ValueError):
        conn.parse_ecb_rates("a,b\n1,2\n")


def test_workbook_samples_through_the_xlsx_reader():
    ads_fix = json.loads((FIX / "dec15_ads_rows.json").read_text(encoding="utf-8"))
    ads = conn.parse_ads(_xlsx(ads_fix["rows"]))
    assert len(ads) == len(ads_fix["rows"]) - 1 and ads[0]["date"] == "1960-03-01" and ads[0]["recession_bar"] is False
    assert ads[0]["ads"] == pytest.approx(ads_fix["rows"][1][1])
    ric_fix = json.loads((FIX / "dec15_richmond_rows.json").read_text(encoding="utf-8"))
    ric = conn.parse_richmond_mfg(_xlsx(ric_fix["rows"]))
    assert ric[0] == {"month": "1993-11", "sa_mfg_composite": 8.0, "sa_mfg_new_orders_c": 11.0, "sa_mfg_emp_c": 4.0, "sa_mfg_ship_c": 7.0}
    with pytest.raises(ValueError):
        conn.parse_ads(_xlsx([["x", "y"], [1.0, 2.0]]))
    with pytest.raises(ValueError):
        conn.parse_richmond_mfg(_xlsx([["x", "y"], [1.0, 2.0]]))


def test_latest_change_skips_blanks():
    rows = [{"date": "2026-01-01", "v": 1.0}, {"date": "2026-01-08", "v": None}, {"date": "2026-01-15", "v": 1.5}]
    assert conn.latest_change(rows, "v") == {"as_of": "2026-01-15", "value": 1.5, "prior_as_of": "2026-01-01", "prior": 1.0, "change": 0.5}
    assert conn.latest_change(rows[:1], "v") is None


# ---------------------------------------------------------------- connectors: calls, cache, refusals
WEI_TEXT = (FIX / "dec15_fred_wei_tail.csv").read_text(encoding="utf-8")


def test_connector_is_off_unless_enabled_and_never_fetches(tmp_path):
    def must_not_run(*a, **k):
        raise AssertionError("fetched while disabled")

    r = conn.call("nyfed_wei", fetch=must_not_run, cache=tmp_path)
    assert r == {"connector": "nyfed_wei", "ran": False, "reason": "off unless enabled"}
    with pytest.raises(ValueError):
        conn.call("nope", enabled=True)


def test_connector_refuses_any_key_parameter(tmp_path):
    for k in ("api_key", "token", "password", "KEY"):
        with pytest.raises(ValueError, match="need no key"):
            conn.call("nyfed_wei", enabled=True, params={k: "x"}, fetch=lambda *a, **kw: WEI_TEXT.encode(), cache=tmp_path)


def test_connector_caches_then_falls_back_to_the_stale_copy(tmp_path):
    seen = {}

    def good(url, headers=None, params=None):
        seen["url"], seen["params"] = url, params
        return WEI_TEXT.encode()

    first = conn.call("nyfed_wei", enabled=True, fetch=good, cache=tmp_path, now=NOW, params={"start": "2026-01-01"})
    assert first["stale"] is False and first["retrieved_at"] == NOW.isoformat() and len(first["rows"]) == 8
    assert seen["url"].startswith("https://fred.stlouisfed.org/") and seen["params"] == {"id": "WEI", "cosd": "2026-01-01"}

    def down(url, headers=None, params=None):
        raise OSError("network down")

    again = conn.call("nyfed_wei", enabled=True, fetch=down, cache=tmp_path)
    assert again["stale"] is True and "network down" in again["error"] and again["rows"] == first["rows"]
    assert again["retrieved_at"] == NOW.isoformat()  # the old copy keeps its own date, it is not relabelled as fresh
    bare = conn.call("kc_lmci", enabled=True, fetch=down, cache=tmp_path)
    assert bare["stale"] is True and bare["rows"] == [] and bare["retrieved_at"] is None  # nothing cached: empty, never invented
    junk = conn.call("ofr_fsi", enabled=True, fetch=lambda *a, **k: b"<html>not csv</html>", cache=tmp_path)
    assert junk["stale"] is True and junk["rows"] == []  # a block page is a failure, not data


def test_dts_request_uses_the_documented_parameters_and_a_row_cap():
    url, q, _h = conn.request_for("dts_cash", {"rows": 5})
    assert url.startswith("https://api.fiscaldata.treasury.gov/") and q["page[size]"] == "5" and q["sort"] == "-record_date"
    assert "Closing Balance" in q["filter"]
    for bad in (0, 1001):
        with pytest.raises(ValueError):
            conn.request_for("dts_cash", {"rows": bad})
    _u, q2, h2 = conn.request_for("ecb_rates", {"start": "2024-01-01"})
    assert q2["startPeriod"] == "2024-01-01" and q2["format"] == "csvdata" and h2["Accept"] == "text/csv"


def test_connector_board_reads_only_the_cache(tmp_path):
    empty = d.connector_board(tmp_path)
    assert {r["status"] for r in empty} == {"not pulled yet"} and len(empty) == len(conn.SPECS)
    conn.call("nyfed_wei", enabled=True, fetch=lambda *a, **k: WEI_TEXT.encode(), cache=tmp_path, now=NOW)
    board = d.connector_board(tmp_path)
    wei = next(r for r in board if r["connector"] == "nyfed_wei")
    assert (wei["as_of"], wei["value"], wei["prior"], wei["change"]) == ("2026-12-05", 3.13, 3.76, -0.63) and wei["status"] == "ok"
    assert sum(r["status"] == "not pulled yet" for r in board) == len(conn.SPECS) - 1
    assert "never a model input" in d.connector_board_page(board)


# ---------------------------------------------------------------- AAII import (FORMAT fixtures with made-up numbers)
AAII_CSV = (
    "AAII Investor Sentiment Survey (FORMAT TEST FILE, made-up numbers)\n"
    "Date,Bullish,Neutral,Bearish\n"
    "2026-10-01,40.0%,30.0%,30.0%\n"
    "2026-10-08,0.25,0.35,0.40\n"
    "10/15/2026,41,29,30\n"
    "2026-10-22,50%,30%,30%\n"      # sums to 110%: rejected, not repaired
    "2026-10-01,40%,30%,30%\n"      # duplicate date: rejected
    "not a date,40%,30%,30%\n"
    "\n"
)


def test_aaii_import_accepts_only_rows_that_sum_to_100_percent(tmp_path):
    f = tmp_path / "sentiment.csv"
    f.write_text(AAII_CSV, encoding="utf-8")
    r = conn.import_aaii(f)
    assert [x["date"] for x in r["rows"]] == ["2026-10-01", "2026-10-08", "2026-10-15"]
    assert r["rows"][0]["bull_bear_spread"] == 0.10 and r["rows"][1]["bullish"] == 0.25 and r["rows"][2]["bullish"] == 0.41
    reasons = {x["line"]: x["reason"] for x in r["rejected"]}
    assert "sum to 1.100" in reasons[6] and "duplicate date 2026-10-01" in reasons[7] and "unreadable" in reasons[8]
    assert "never a model input" in r["label"] and not (tmp_path / "sentiment.json").exists()  # nothing is written


def test_aaii_import_xlsx_with_excel_dates_and_errors(tmp_path):
    x = tmp_path / "s.xlsx"
    x.write_bytes(_xlsx([["Reported Date", "Bullish", "Neutral", "Bearish"], [46296.0, 0.4, 0.3, 0.3]]))
    r = conn.import_aaii(x)
    assert r["rows"] == [{"date": "2026-10-01", "bullish": 0.4, "neutral": 0.3, "bearish": 0.3, "bull_bear_spread": 0.1}] and r["rejected"] == []
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Bullish\n2026-10-01,40%\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no header row"):
        conn.import_aaii(bad)
    with pytest.raises(FileNotFoundError):
        conn.import_aaii(tmp_path / "missing.csv")
    old = tmp_path / "s.xls"
    old.write_bytes(b"x")
    with pytest.raises(ValueError, match=".xlsx"):
        conn.import_aaii(old)


# ---------------------------------------------------------------- F39 database export
def test_sqlite_export_roundtrips_the_real_snapshot(snap, tmp_path):
    import sqlite3

    tables = d.run_tables(snap)
    out = d.export_run_db(tmp_path / "run.sqlite", tables, meta={"note": "unit test"})
    assert out["format"] == "sqlite" and out["tables"]["share_prices"] == len(snap.daily)
    con = sqlite3.connect(tmp_path / "run.sqlite")
    try:
        n = con.execute("select count(*) from share_prices").fetchone()[0]
        last = con.execute("select date, C, G from share_prices order by date desc limit 1").fetchone()
        meta = dict(con.execute("select key, value from _meta").fetchall())
        monthly = con.execute("select count(*) from monthly_returns_pct").fetchone()[0]
    finally:
        con.close()
    assert n == len(snap.daily) and monthly == len(snap.monthly)
    assert last[0] == "2026-10-05" and last[1] == pytest.approx(float(snap.daily["C"].iloc[-1])) and last[2] == pytest.approx(float(snap.daily["G"].iloc[-1]))
    assert meta["rows_share_prices"] == str(n) and meta["note"] == "unit test" and "created_at" in meta


def test_export_refuses_overwrite_bad_names_and_leaves_no_half_file(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    p = tmp_path / "x.db"
    d.export_run_db(p, {"t": df})
    with pytest.raises(FileExistsError):
        d.export_run_db(p, {"t": df})
    assert d.export_run_db(p, {"t": df}, overwrite=True)["tables"] == {"t": 2}
    for bad in ("T", "drop table;", "_meta", "1x"):
        with pytest.raises(ValueError, match="bad table name"):
            d.export_run_db(tmp_path / "y.sqlite", {bad: df})
    with pytest.raises(ValueError, match="use a"):
        d.export_run_db(tmp_path / "z.csv", {"t": df})
    assert not list(tmp_path.glob("*.part")) and not (tmp_path / "y.sqlite").exists()


def test_duckdb_export_when_the_package_is_present(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    out = d.export_run_db(tmp_path / "run.duckdb", {"t": pd.DataFrame({"a": [1, 2, 3]})})
    con = duckdb.connect(str(tmp_path / "run.duckdb"), read_only=True)
    try:
        assert con.execute("select sum(a) from t").fetchone()[0] == 6
        assert con.execute("select count(*) from _meta").fetchone()[0] >= 2
    finally:
        con.close()
    assert out["format"] == "duckdb"


def test_duckdb_missing_gives_a_clear_error_not_a_traceback(tmp_path, monkeypatch):
    import builtins

    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError("no duckdb")) if n == "duckdb" else real(n, *a, **k))
    with pytest.raises(RuntimeError, match="DuckDB is not installed"):
        d.export_run_db(tmp_path / "run.duckdb", {"t": pd.DataFrame({"a": [1]})})
    assert not (tmp_path / "run.duckdb").exists() and not list(tmp_path.glob("*.part"))



# ---------------------------------------------------------------- pages and CLI
@pytest.fixture(scope="module")
def addons(snap, tmp_path_factory):
    out = tmp_path_factory.mktemp("dec15")
    names = d.write_addon_pages(out, snap=snap, user_dir=out / "user", now=NOW, cache=out / "cache")
    return out, names


def test_addon_pages_are_written_nonempty_and_carry_the_disclosure(addons):
    out, names = addons
    assert len(names) == 17 and names == sorted(names)
    for n in names:
        text = (out / n).read_text(encoding="utf-8")
        assert len(text) > 400 and text.lower().startswith("<!doctype html>"), n
        assert re.search(r"Illustration only|Educational|Context only|Read from the code|Official monthly|not a forecast|never filled", text, re.I), n
        assert not re.search(r"https?://[^\"' <>]+\.(js|css)\b", text), f"{n} loads a remote asset"
    assert {"cs-spread.html", "return-calendar-c.html", "equity-ribbons.html", "model-fact-sheets.html", "high3-pension.html",
            "macro-context-board.html", "rmd-timeline.html", "withdrawal-sequencer.html"} <= set(names)


def test_calculator_pages_say_the_figures_are_examples(addons):
    out, _ = addons
    for n in ("high3-pension.html", "military-deposit.html", "withdrawal-sequencer.html", "survivor-income.html", "rmd-timeline.html"):
        assert re.search(r"example", (out / n).read_text(encoding="utf-8"), re.I), n


def test_cli_dec15_addons_command(tmp_path, monkeypatch):
    import tsppredictor.cli as cli

    monkeypatch.setattr(cli, "user_dir", lambda: tmp_path / "user")
    r = runner.invoke(app, ["dec15-addons", "--out", str(tmp_path / "pages")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "pages" / "cs-spread.html").exists()


def _cli(args, **kw):
    r = runner.invoke(app, args, **kw)
    assert r.exit_code == 0, f"{args}: {r.output}"
    return r.output


def test_cli_calculators_print_the_hand_checked_numbers(tmp_path):
    pension = json.loads(_cli(["high3", "--high3", "80000", "--years", "25", "--months", "6", "--retire-age", "62", "--survivor", "partial"]))
    assert pension["annual_cents"] == 2_131_800 and pension["survivor_annual_cents"] == 561_000
    loan = json.loads(_cli(["loan-impact", "--start", "2019-01", "--balance", "100000", "--loan", "30000", "--months", "24", "--rate", "5"]))
    assert loan["from"] == "2019-01" and loan["months"] == 24 and loan["end_without_loan_cents"] > 10_000_000
    assert json.loads(_cli(["rmd", "--birth-year", "1960"]))["first_due"] == "2036-04-01"
    rmd = json.loads(_cli(["rmd", "--birth-year", "1960", "--balance", "500000", "--divisor", "26.5"]))
    assert rmd["estimate"]["rmd_cents"] == 1_886_792
    people = tmp_path / "p.json"
    people.write_text(json.dumps({"a": A, "b": B}), encoding="utf-8")
    assert json.loads(_cli(["survivor-income", str(people), "--deceased", "a"]))["after_cents"] == 600_000
    mil = json.loads(_cli(["military-deposit", "--basic-pay", "30000", "--interest", "150", "--credit-months", "48", "--high3", "80000",
                           "--total-years", "25", "--total-months", "6", "--retire-age", "62"]))
    assert mil["annual_gain_cents"] == 352_000 and mil["deposit_cents"] == 105_000
    seq = json.loads(_cli(["withdrawal-sequencer", "--traditional", "400000", "--roth", "100000", "--need", "60000", "--other-income", "10000",
                           "--ceiling", "50000", "--years", "2"]))
    assert set(seq["orders"]) == {"fill bracket", "traditional first", "roth first"}
    assert seq["orders"]["traditional first"]["years_over_ceiling"] == 2 and seq["orders"]["fill bracket"]["years_over_ceiling"] == 0
    stm = tmp_path / "pay.csv"
    stm.write_text("pay_date,basic_pay,tsp\n2026-01-09,4000.00,200.00\n2026-01-23,3333.33,160.00\n", encoding="utf-8")
    checked = json.loads(_cli(["check-statements", str(stm), "--percent", "5"]))
    assert [x["status"] for x in checked["rows"]] == ["matches", "under"] and checked["rows"][1]["difference_cents"] == -667


def test_cli_calculators_reject_nonsense_cleanly():
    for args in (["rmd", "--birth-year", "1940"], ["high3", "--high3", "80000", "--years", "25", "--months", "12", "--retire-age", "62"],
                 ["loan-impact", "--start", "2026-08", "--balance", "1000", "--loan", "100", "--months", "12", "--rate", "5"]):
        r = runner.invoke(app, args)
        assert r.exit_code != 0 and "Traceback" not in r.output, args


def test_cli_real_data_commands(tmp_path):
    assert "relative_end" in _cli(["cs-spread"])
    assert "2020" in _cli(["return-calendar", "C"])
    assert "Octob" not in _cli(["curve-inversions"]) and "start" in _cli(["curve-inversions"])
    assert "blank" in _cli(["h15-gaps"])
    assert "fill" not in _cli(["h15-gaps"]).lower().replace("never filled", "")  # a gap is labelled, never filled
    story = _cli(["story-mode", "--limit", "3"])
    assert "led" in story
    reqs = tmp_path / "r.json"
    reqs.write_text(json.dumps([{"requested_at": "2026-09-22T10:00", "fund": "C"}]), encoding="utf-8")
    assert "2026-09-22" in _cli(["ift-slippage", str(reqs)])
    html = tmp_path / "f.html"
    _cli(["fact-sheets", "--out", str(html)])
    assert "Known weaknesses" in html.read_text(encoding="utf-8")


def test_cli_adverse_moves_and_diary_use_the_journal(tmp_path, monkeypatch):
    import tsppredictor.cli as cli
    from tsppredictor.journal import append_entry, new_entry

    monkeypatch.setattr(cli, "user_dir", lambda: tmp_path)
    append_entry(tmp_path / "journal.jsonl", new_entry(decision_date="2020-02-19", fund="C", reason="fixture entry"))
    out = _cli(["adverse-moves"])
    assert "2020-03-16" in out
    assert "disagreements" in _cli(["disagreement-diary", "--log"])
    logged = (tmp_path / "disagreement_diary.jsonl").read_text(encoding="utf-8").splitlines()
    assert logged and all(json.loads(x)["pair"] for x in logged)
    n = len(logged)
    _cli(["disagreement-diary", "--log"])
    assert len((tmp_path / "disagreement_diary.jsonl").read_text(encoding="utf-8").splitlines()) == n  # logging twice adds nothing


def test_cli_search_reads_the_built_page_and_fails_clearly_without_one(tmp_path, monkeypatch):
    import tsppredictor.cli as cli

    monkeypatch.setattr(cli, "dist_dir", lambda: tmp_path)
    miss = runner.invoke(app, ["studies-search", "lag"])
    assert miss.exit_code == 1 and "tsp build" in miss.output
    (tmp_path / "index.html").write_text(
        '<section id="history" class="page"><article class="card"><h2>Publication lags</h2><p>Each feature waits for its release.</p></article></section>',
        encoding="utf-8")
    assert "Publication lags" in _cli(["studies-search", "release"])
    assert "No card matches" in _cli(["studies-search", "zzzz"])


def test_cli_connectors_aaii_and_export(tmp_path, monkeypatch):
    import tsppredictor.cli as cli

    monkeypatch.setattr(cli, "user_dir", lambda: tmp_path)
    off = json.loads(_cli(["dec15-connect", "ofr_fsi"]))
    assert off["ran"] is False and off["reason"] == "off unless enabled"
    f = tmp_path / "s.csv"
    f.write_text(AAII_CSV, encoding="utf-8")
    imported = json.loads(_cli(["aaii-import", str(f)]))
    assert imported["rows"] == 3 and len(imported["rejected"]) == 3 and "shares sum to 1.100" in imported["rejected"][0]["reason"]
    db = tmp_path / "run.sqlite"
    assert "share_prices" in _cli(["export-db", str(db)])
    assert db.exists()
    again = runner.invoke(app, ["export-db", str(db)])
    assert again.exit_code != 0 and "Traceback" not in again.output  # refuses to overwrite
    assert runner.invoke(app, ["export-db", str(db), "--overwrite"]).exit_code == 0

