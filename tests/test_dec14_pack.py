"""Dec 14 idea pack, on the bundled real snapshot. Toy prices appear only where a hand calculation is the point and are
labelled. Journal entries, transfer diary rows, news caches and the salary in the match checker are fictional test
inputs. No network."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS
from tsppredictor import dec14_pack as d
from tsppredictor.cli import app
from tsppredictor.dec13_pack import manifest_hashes
from tsppredictor.models.ml import retrain_start_points, walk_forward_models

ROOT = Path(__file__).parents[1] / "tsppredictor"
NOW = datetime(2026, 12, 14, 14, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[list(FUNDS)]


# ---------------------------------------------------------------- I2 why not a forecast
def test_reflection_template_carries_the_exact_disclosure():
    tpl = (ROOT / "report" / "templates" / "reflection.html.j2").read_text(encoding="utf-8")
    assert d.why_not_forecast_html() in tpl
    assert "Why this is not a forecast" in tpl
    assert "<details" in d.why_not_forecast_html()  # keyboard reachable, not a hover-only title
    assert not re.search(r"\b(will rise|will fall|guarantee)\b", d.WHY_NOT_FORECAST, re.I)


# ---------------------------------------------------------------- I3 streaks
def test_month_streaks_and_right_runs():
    entries = [{"id": "a", "date": "2026-06-03"}, {"id": "b", "date": "2026-08-10"}, {"id": "c", "date": "2026-09-01"},
               {"id": "d", "date": "2026-10-20"}, {"id": "e", "date": "2026-10-25"}]
    scores = {"b": {"result": "right"}, "c": {"result": "right"}, "d": {"result": "unclear"}, "e": {"result": "right"}}
    r = d.journal_streaks(entries, scores, today=date(2026, 11, 5))
    assert (r["months_logged"], r["longest_month_streak"], r["current_month_streak"], r["streak_active"]) == (4, 3, 3, True)
    assert r["current_right_run"] == 3 and r["longest_right_run"] == 3  # 'unclear' is skipped, not a break
    assert r["scored_calls"] == 3 and r["small_sample"] is True
    assert "not skill" in r["note"]


def test_wrong_call_breaks_a_right_run_and_a_lapsed_habit_is_not_active():
    entries = [{"id": str(i), "date": f"2026-0{i}-05"} for i in range(1, 5)]
    scores = {"1": {"result": "right"}, "2": {"result": "right"}, "3": {"result": "wrong"}, "4": {"result": "right"}}
    r = d.journal_streaks(entries, scores, today=date(2026, 12, 14))
    assert r["current_right_run"] == 1 and r["longest_right_run"] == 2
    assert r["streak_active"] is False and r["current_month_streak"] == 0 and r["longest_month_streak"] == 4


def test_streaks_on_an_empty_journal():
    r = d.journal_streaks([], None, today=date(2026, 12, 14))
    assert r["entries"] == 0 and r["current_month_streak"] == 0 and r["current_right_run"] == 0


# ---------------------------------------------------------------- I4 calendar effects
def test_calendar_effects_sorting_on_real_prices(prices):
    desc = d.calendar_effects_rows(prices, "mean_excess", True)
    asc = d.calendar_effects_rows(prices, "mean_excess", False)
    assert len(desc) == len(asc) == 48
    vals = [r["mean_excess_pct"] for r in desc if r["mean_excess_pct"] is not None]
    assert vals == sorted(vals, reverse=True)
    assert [r["mean_excess_pct"] for r in asc if r["mean_excess_pct"] is not None] == sorted(vals)
    assert {(r["month"], r["fund"]) for r in desc} == {(r["month"], r["fund"]) for r in asc}


def test_calendar_effects_ties_are_stable_and_bad_key_refused(prices):
    by_n = d.calendar_effects_rows(prices, "n", True)
    key = [(r["years"], ) for r in by_n]
    assert key == sorted(key, reverse=True)
    tied = [r for r in by_n if r["years"] == by_n[0]["years"]]
    order = [(d.MONTH_NAMES.index(r["month"]), r["fund"]) for r in tied]
    assert order == sorted(order)
    with pytest.raises(ValueError):
        d.calendar_effects_rows(prices, "sharpe")


def test_calendar_effects_flags_thin_cells_and_warns_about_many_tests(prices):
    rows = d.calendar_effects_rows(prices, "month", False, min_n=1000)
    assert all(r["flag"] == "thin sample" for r in rows)
    page = d.calendar_effects_page(prices)
    assert "<table>" in page and "luckiest" in page


# ---------------------------------------------------------------- I5 fold visualizer
def test_retrain_start_points_matches_the_real_walk_forward():
    rng = np.random.default_rng(0)
    n = 1600
    dates = pd.bdate_range("2008-01-02", periods=n)
    frame = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)}, index=dates)
    labels = np.where(frame["signal"] > 0, "C", "G").astype(object)
    ml = walk_forward_models(frame, labels, ["signal", "noise"], h=5, lag=1, cadence="daily", fit_hgb=False, min_rows=80, min_span_days=400)
    assert retrain_start_points(dates, 5, 1, "daily", 80, 400) == ml["retrain_points"]
    assert len(ml["retrain_points"]) > 10


def test_fold_visualizer_draws_every_fold_with_the_purge_gap(snap):
    idx = snap.daily.index
    pts = retrain_start_points(idx, 21, 1, "daily")
    svg = d.fold_visualizer_svg(idx, pts, 21, 1)
    assert svg.count("<title>Fold ") == len(pts) > 100
    assert "45 sessions" in svg  # 2 * (21 + 1) + 1
    assert svg.count("<rect") == len(pts) + 1  # folds plus the training-only span
    assert d.fold_visualizer_svg(idx, [], 21, 1).startswith("<p>")


# ---------------------------------------------------------------- I6 freshness scale
@pytest.mark.parametrize("age,limit,level", [(0, 10, "fresh"), (5, 10, "fresh"), (6, 10, "aging"), (10, 10, "aging"), (11, 10, "stale"),
                                              (None, 10, "unknown"), (-1, 10, "unknown")])
def test_freshness_levels(age, limit, level):
    f = d.freshness_level(age, limit)
    assert f["level"] == level and f["label"] and f["symbol"]


def test_freshness_never_calls_missing_data_fresh_and_uses_more_than_colour():
    chip = d.freshness_chip(None, 7)
    assert "Undated" in chip and "fresh-fresh" not in chip and "Fresh" not in chip
    assert "Stale" in d.freshness_chip(30, 7) and "X" in d.freshness_chip(30, 7)
    with pytest.raises(ValueError):
        d.freshness_level(1, 0)


def test_price_freshness_on_the_bundled_snapshot(snap):
    last = snap.daily.index[-1]
    assert d.price_freshness(last, datetime.combine(last.date(), datetime.min.time(), tzinfo=UTC) + timedelta(hours=18))["level"] == "fresh"
    assert d.price_freshness(last, NOW)["level"] == "stale"  # the bundled prices end in October


def test_freshness_board_rows():
    rows = [{"series": "CPIAUCSL", "last": "2026-09-01", "age_days": 30, "limit_days": 75},
            {"series": "OLD", "last": "2020-01-01", "age_days": 2000, "limit_days": 10}]
    html = d.freshness_board_html(rows)
    assert "CPIAUCSL" in html and "Fresh" in html and "Stale" in html


# ---------------------------------------------------------------- I7 provenance footer
def test_footer_verifies_real_snapshot_files():
    foot = d.chart_footer(["tsp_daily_share_prices.csv", "tsp_monthly_returns_pct.csv"])
    assert foot.count("(verified)") == 2
    h = manifest_hashes()["tsp_daily_share_prices.csv"]
    assert f"sha256:{h}" in foot


def test_footer_detects_a_changed_file_and_never_verifies_the_unknown(tmp_path):
    hashes = manifest_hashes()
    (tmp_path / "tsp_daily_share_prices.csv").write_text("tampered", encoding="utf-8")
    foot = d.chart_footer(["tsp_daily_share_prices.csv", "not-in-manifest.csv", "tsp_monthly_returns_pct.csv"], hashes, tmp_path)
    assert "HASH MISMATCH" in foot
    assert "not in MANIFEST, unverified" in foot
    assert "file not present, not verified" in foot
    assert "(verified)" not in foot


def test_with_provenance_footer_inserts_before_body_close():
    page = d.with_provenance_footer("<html><body><svg/></body></html>", ["tsp_daily_share_prices.csv"])
    assert page.index("provenance-footer") < page.index("</body>")
    assert d.with_provenance_footer("<p>x</p>", ["tsp_daily_share_prices.csv"]).endswith("</footer>")


# ---------------------------------------------------------------- I9 baselines
def test_single_fund_baseline_is_exactly_the_price_ratio(snap):
    w = d.baseline_wealth(snap.daily, "C")
    assert w.iloc[0] == 1.0
    assert w.iloc[-1] == pytest.approx(snap.daily["C"].iloc[-1] / snap.daily["C"].iloc[0], rel=1e-12)


def test_sixty_forty_monthly_matches_a_hand_calculation():
    # Toy prices for the arithmetic only (not market data): C +10% in Jan, flat in Feb; G flat.
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
    toy = pd.DataFrame({"C": [100, 110, 110, 121], "G": [100, 100, 100, 100]}, index=idx, dtype=float)
    w = d.baseline_wealth(toy, "60/40", rebalance="monthly")
    # 60/40 -> after +10% on C: 66 + 40 = 106; reset to 63.6/42.4 before Feb; C +10% on the last day: 69.96 + 42.4 = 112.36
    assert w.iloc[1] == pytest.approx(1.06)
    assert w.iloc[-1] == pytest.approx(1.1236)
    drifting = d.baseline_wealth(toy, "60/40", rebalance="never")
    assert drifting.iloc[-1] == pytest.approx(0.6 * 1.21 + 0.4)


def test_custom_baseline_validation(snap):
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "custom", {"C": 0.5, "G": 0.4})
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "custom", {"C": 1.5, "G": -0.5})
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "custom", {"X": 1.0})
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "custom")
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "everything")
    ok = d.baseline_wealth(snap.daily, "custom", {"C": 0.5, "S": 0.25, "G": 0.25})
    assert ok.iloc[0] == 1.0 and ok.index[0] <= snap.daily["S"].dropna().index[0] + timedelta(days=5)


def test_selector_uses_one_common_start_and_l2050_starts_late(snap):
    sel = d.baseline_selector(snap.daily)
    starts = {v["start"] for v in sel["baselines"].values()}
    assert starts == {sel["common_start"]}
    assert sel["common_start"] == str(snap.daily["L2050"].dropna().index[0].date()) or sel["common_start"] > str(snap.daily["L2050"].dropna().index[0].date())
    assert sel["baselines"]["G"]["max_drawdown_pct"] == 0.0
    assert sel["baselines"]["C"]["max_drawdown_pct"] < sel["baselines"]["60/40"]["max_drawdown_pct"] < 0


def test_rebalance_choice_is_validated(snap):
    with pytest.raises(ValueError):
        d.baseline_wealth(snap.daily, "60/40", rebalance="daily")


# ---------------------------------------------------------------- I10 news expiry
def _cache(retrieved: datetime, published: list[datetime]):
    rows = [{"title": "t", "url": "https://x", "published_at": p.isoformat()} for p in published]
    return {"schema_version": 1, "feeds": {"fed": {"retrieved_at": retrieved.isoformat(), "rows": rows}}}


def test_news_countdown_states():
    got = d.news_expiry_countdown(_cache(NOW - timedelta(hours=12), [NOW - timedelta(days=20), NOW - timedelta(days=2)]), NOW)
    fed = next(r for r in got if r["feed"].lower().startswith("federal"))
    assert fed["state"] == "loaded" and fed["cache_hours_left"] == 36.0
    assert fed["next_headline_days_left"] == pytest.approx(1.0)
    assert "36.0 hours" in fed["text"]
    other = [r for r in got if r is not fed]
    assert other and all(r["state"] == "not loaded" for r in other)


def test_news_countdown_expired_future_and_missing():
    expired = d.news_expiry_countdown(_cache(NOW - timedelta(hours=50), []), NOW)[0]
    assert expired["state"] == "expired" and expired["cache_hours_left"] == 0.0 and "expired 2.0 hours ago" in expired["text"]
    assert d.news_expiry_countdown(_cache(NOW + timedelta(hours=1), []), NOW)[0]["state"] == "future-dated"
    assert all(r["state"] == "not loaded" for r in d.news_expiry_countdown(None, NOW))
    assert all(r["state"] == "not loaded" for r in d.news_expiry_countdown({"feeds": {"fed": {"retrieved_at": "garbage"}}}, NOW))
    with pytest.raises(ValueError):
        d.news_expiry_countdown(None, datetime(2026, 12, 14))


def test_news_countdown_uses_the_page_limits():
    from tsppredictor import reflection

    cache = _cache(NOW - timedelta(hours=reflection.NEWS_CACHE_MAX_AGE_HOURS - 1), [NOW - timedelta(days=reflection.NEWS_AGE_DAYS - 3)])
    row = d.news_expiry_countdown(cache, NOW)[0]
    assert row["cache_hours_left"] == 1.0 and row["next_headline_days_left"] == pytest.approx(3.0)


# ---------------------------------------------------------------- F5 rebalance what-if
def test_what_if_never_rebalancing_is_the_drifted_mix_on_toy_prices():
    idx = pd.bdate_range("2020-01-02", periods=70)  # toy prices: arithmetic check only
    toy = pd.DataFrame({"C": 100 * 1.01 ** np.arange(70), "G": 100 + 0.0 * np.arange(70)}, index=idx)
    res = d.rebalance_what_if(toy, {"C": 0.5, "G": 0.5}, "2020-01-02")
    never = res["results"]["never"]
    assert never["growth_of_1"] == pytest.approx(0.5 * 1.01 ** 69 + 0.5, abs=1e-4)
    assert never["rebalance_events"] == 0
    assert res["results"]["monthly"]["rebalance_events"] == 3  # Jan->Feb, Feb->Mar and Mar->Apr
    assert res["results"]["monthly"]["growth_of_1"] < never["growth_of_1"]  # resetting trims a steadily rising leg


def test_what_if_on_real_prices_obeys_basic_invariants(prices):
    res = d.rebalance_what_if(prices, {"C": 0.6, "G": 0.4}, "2005-01-03")
    r = res["results"]
    assert r["never"]["rebalance_events"] == 0
    assert r["monthly"]["rebalance_events"] > r["quarterly"]["rebalance_events"] > r["annual"]["rebalance_events"] > 0
    assert all(v["most_events_in_one_month"] <= 1 for v in r.values())
    assert all(sum(v["final_weights"].values()) == pytest.approx(1.0, abs=1e-3) for v in r.values())
    assert r["never"]["max_drift_from_target"] > r["monthly"]["max_drift_from_target"]
    assert "advice" in res["note"].lower()


def test_what_if_refuses_bad_weights_gaps_and_tiny_windows(prices):
    with pytest.raises(ValueError):
        d.rebalance_what_if(prices, {"C": 0.7, "G": 0.7}, "2005-01-03")
    with pytest.raises(ValueError):
        d.rebalance_what_if(prices, {"C": 1.0}, "2026-10-05")
    gap = prices[["C", "G"]].copy()
    gap.iloc[100, 0] = np.nan
    with pytest.raises(ValueError):
        d.rebalance_what_if(gap, {"C": 0.5, "G": 0.5}, "2003-06-02")


# ---------------------------------------------------------------- F6 rolling Sharpe vs baselines
def test_rolling_sharpe_vs_baselines_matches_a_manual_value(snap):
    px = snap.daily
    rs = d.rolling_sharpe_vs_baselines(px, "S", window=252)
    assert list(rs.columns) == ["S", "baseline C", "baseline L2050", "baseline 60/40"]
    day = rs.index[-1]
    sub = px[["S", "G"]].loc[:day].iloc[-253:]
    ex = sub["S"].pct_change() - sub["G"].pct_change()
    assert rs.loc[day, "S"] == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(252), rel=1e-9)
    assert rs.index[0] >= px["L2050"].dropna().index[0]  # no values before every series exists


def test_rolling_sharpe_accepts_a_strategy_wealth_series_and_refuses_g(snap):
    wealth = d.baseline_wealth(snap.daily, "C").rename("my strategy")
    rs = d.rolling_sharpe_vs_baselines(snap.daily, wealth, baselines=("60/40",))
    assert list(rs.columns) == ["my strategy", "baseline 60/40"]
    with pytest.raises(ValueError):
        d.rolling_sharpe_vs_baselines(snap.daily, "C", baselines=("G",))
    with pytest.raises(ValueError):
        d.rolling_sharpe_vs_baselines(snap.daily, "C", window=5)


def test_line_chart_names_every_series(snap):
    rs = d.rolling_sharpe_vs_baselines(snap.daily, "S")
    svg = d.line_chart_svg(rs, "t")
    assert svg.count("<polyline") == 4 and "baseline L2050" in svg and d.line_chart_svg(rs.iloc[0:0], "t").startswith("<p>")


# ---------------------------------------------------------------- A4 withdrawal sandbox
def _monthly(returns):
    return pd.DataFrame({"month": [f"2020-{i + 1:02d}" for i in range(len(returns))], "C Fund": returns, "G Fund": [0.5] * len(returns)})


def test_withdrawal_is_exact_in_cents_and_depletes():
    flat = d.withdrawal_sandbox(_monthly([0.0] * 12), "C", "2020-01", 100_000, 30_000)
    assert [p["balance_cents"] for p in flat["path"]] == [70_000, 40_000, 10_000, 0]
    assert flat["status"] == "depleted" and flat["months"] == 4 and flat["ending_cents"] == 0
    up = d.withdrawal_sandbox(_monthly([10.0, 10.0]), "C", "2020-01", 100_000, 10_000)
    assert [p["balance_cents"] for p in up["path"]] == [100_000, 100_000]  # 110000 - 10000, twice


def test_withdrawal_never_bridges_a_missing_month_and_reports_history_end():
    gap = d.withdrawal_sandbox(_monthly([1.0, float("nan"), 1.0]), "C", "2020-01", 100_000, 0)
    assert gap["status"] == "stopped at a missing month" and gap["months"] == 1
    short = d.withdrawal_sandbox(_monthly([0.0, 0.0]), "C", "2020-01", 100_000, 1_000, months=6)
    assert short["status"] == "ran out of history" and short["months"] == 2
    assert d.withdrawal_sandbox(_monthly([0.0] * 3), "C", "2020-01", 100_000, 1_000, months=2)["status"] == "survived"


def test_withdrawal_input_checks():
    m = _monthly([0.0] * 3)
    for bad in (lambda: d.withdrawal_sandbox(m, "C", "1999-01", 1, 1), lambda: d.withdrawal_sandbox(m, "X", "2020-01", 1, 1),
                lambda: d.withdrawal_sandbox(m, "C", "2020-01", 0, 1), lambda: d.withdrawal_sandbox(m, "C", "2020-01", 1, -1)):
        with pytest.raises(ValueError):
            bad()


def test_withdrawal_sweep_on_real_history_is_consistent_and_honest(snap):
    sw = d.withdrawal_sweep(snap.monthly, "C", 10_000_000, 50_000, 20)
    assert sw["paths_lasting"] + sw["paths_depleted"] == sw["start_months_tested"] > 100
    assert sw["small_sample"] is True and sw["approx_independent_paths"] < 10
    assert "not probabilities" in sw["note"]
    easy = d.withdrawal_sweep(snap.monthly, "C", 10_000_000, 0, 10)
    assert easy["paths_depleted"] == 0
    harsh = d.withdrawal_sweep(snap.monthly, "G", 10_000_000, 200_000, 20)
    assert harsh["paths_depleted"] == harsh["start_months_tested"] and harsh["worst_start"]["status"] == "depleted"


# ---------------------------------------------------------------- A5 match checker (hand-verified against 5 CFR 1600.19)
@pytest.mark.parametrize("pct,match_cents", [(0, 0), (1, 80_000), (3, 240_000), (4, 280_000), (5, 320_000), (6, 320_000), (10, 320_000)])
def test_fers_match_on_80000_matches_the_regulation(pct, match_cents):
    # 1% automatic = 800.00. Match = 100% of the first 3% + 50% of the next 2%, so the cap is 4% of pay = 3,200.00.
    r = d.match_check(8_000_000, pct, "FERS")
    assert r["agency_automatic_cents"] == 80_000 and r["agency_match_cents"] == match_cents
    assert r["agency_total_cents"] == 80_000 + match_cents
    assert r["match_missed_cents"] == 320_000 - match_cents
    assert r["employee_cents"] == int(8_000_000 * pct / 100)


def test_match_check_csrs_brs_timing_and_limits():
    assert d.match_check(8_000_000, 5, "CSRS")["agency_total_cents"] == 0
    assert d.match_check(8_000_000, 5, "csrs")["pct_for_full_match"] is None
    young = d.match_check(8_000_000, 5, "BRS", days_of_service=100)
    assert young["agency_automatic_cents"] == 80_000 and young["agency_match_cents"] == 0 and len(young["reasons"]) == 1
    assert d.match_check(8_000_000, 5, "BRS", days_of_service=30)["agency_automatic_cents"] == 0
    assert d.match_check(8_000_000, 5, "BRS", days_of_service=730)["agency_match_cents"] == 0  # needs 2 years AND a day
    assert d.match_check(8_000_000, 5, "BRS", days_of_service=731)["agency_match_cents"] == 320_000
    assert d.match_check(8_000_000, 5, "BRS")["agency_match_cents"] == 320_000
    big = d.match_check(30_000_000, 10, "FERS")
    assert big["over_annual_limit"] is True and big["employee_cents"] == 3_000_000
    assert d.match_check(8_000_000, 5)["over_annual_limit"] is False


def test_match_check_rounding_and_validation():
    r = d.match_check(33_333, 3.3, "FERS")
    assert r["agency_match_cents"] == int(round(33_333 * 0.0315 + 1e-9))  # 3% + half of 0.3% = 3.15%
    for args in ((0, 3, "FERS"), (1000, -1, "FERS"), (1000, 101, "FERS"), (1000, 3, "TSP")):
        with pytest.raises(ValueError):
            d.match_check(*args)
    assert "1600.19" in d.match_check(8_000_000, 3)["source"] and d.CFR_VERIFIED == "2026-12-14"


# ---------------------------------------------------------------- A10 glossary pop-ups
def test_glossary_wraps_only_the_first_use_and_leaves_markup_alone():
    src = "<p>The G Fund holds government securities. Compare the G Fund with drawdown risk.</p>"
    out = d.glossary_tooltips(src)
    assert out.count("<abbr") == 2 and out.count("G Fund</abbr>") == 1
    assert re.sub(r"<abbr[^>]*>|</abbr>", "", out) == src
    assert "tabindex='0'" in out


def test_glossary_skips_links_headings_code_and_attributes():
    src = "<h2>G Fund</h2><a href='/G Fund'>G Fund</a><code>IFT</code><p title='C Fund'>text</p>"
    assert d.glossary_tooltips(src) == src


def test_glossary_aliases_case_and_escaping():
    out = d.glossary_tooltips("<p>An IFT moves money. Each interfund transfer (IFT) counts.</p>")
    assert out.count("<abbr") == 1  # alias and long form share one definition, shown once
    assert "S&amp;P 500" in d.glossary_tooltips("<p>C Fund</p>")
    custom = d.glossary_tooltips("<p>a b</p>", {"b": "say \"hi\" & <bye>"})
    assert "&quot;hi&quot;" in custom and "&lt;bye&gt;" in custom
    assert d.glossary_tooltips("<p>none</p>", {}) == "<p>none</p>"


# ---------------------------------------------------------------- C6 deep links
def test_deep_links_match_the_real_navigation_and_stay_on_loopback():
    tpl = (ROOT / "report" / "templates" / "index.html.j2").read_text(encoding="utf-8")
    nav_ids = re.findall(r'data-page="([a-z]+)"', tpl)
    links = d.deep_links(9000)
    assert [x["id"] for x in links] == nav_ids and len(nav_ids) == 6
    assert all(x["url"] == f"http://127.0.0.1:9000/#{x['id']}" for x in links)
    sections = re.findall(r'<section id="([a-z]+)" class="page', tpl)
    assert set(nav_ids) <= set(sections)
    for host in ("192.168.1.5", "example.com", "0.0.0.0"):
        with pytest.raises(ValueError):
            d.deep_links(8765, host)
    with pytest.raises(ValueError):
        d.deep_links(0)
    assert d.deep_links(8765, "::1")[0]["url"].startswith("http://[::1]:8765/")


def test_dashboard_script_opens_the_section_named_in_the_link():
    js = (ROOT / "report" / "static" / "app.js").read_text(encoding="utf-8")
    assert "hashchange" in js and "showFromHash();" in js
    assert 'getAttribute("data-page") === id' in js  # only ids that are real pages are accepted


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_script_routes_hashes_in_a_stub_dom():
    smoke = Path(__file__).parent / "fixtures" / "dec14_hash_smoke.js"
    run = subprocess.run(["node", str(smoke), str(ROOT / "report" / "static" / "app.js")], capture_output=True, text=True, timeout=60, check=True)
    got = json.loads(run.stdout)
    assert got["none"]["active"] == ["today"]
    assert got["scoreboard"]["active"] == ["scoreboard"] and got["methods"]["active"] == ["methods"]
    assert got["bogus"]["active"] == ["today"] and got["inject"]["active"] == ["today"]  # unknown hashes are ignored
    assert "hashchange" in got["scoreboard"]["listeners"]


# ---------------------------------------------------------------- C10 Home Assistant tile
def test_ha_tile_reports_freshness_and_the_transfer_diary_without_balances(tmp_path, snap):
    from tsppredictor.journal_insights import record_ift

    record_ift(tmp_path, when=date(2026, 12, 2), from_mix="C", to_mix="G", reason="fictional test row")
    record_ift(tmp_path, when=date(2026, 12, 9), from_mix="G", to_mix="C", reason="fictional test row")
    tile = d.ha_tile(tmp_path, snap.daily.index[-1], NOW)
    a = tile["attributes"]
    assert tile["state"] == "Stale" and a["freshness"] == "stale" and a["price_age_days"] > 60
    assert (a["unrestricted_transfers_used"], a["unrestricted_transfers_left"]) == (2, 0)
    assert a["transfers_reset_on"] == "2027-01-04"
    assert not any(k for k in a if "balance" in k or "holding" in k)
    fresh = d.ha_tile(tmp_path / "empty", "2026-12-14", NOW)
    assert fresh["state"] == "Fresh" and fresh["attributes"]["unrestricted_transfers_left"] == 2


def test_ha_sensor_yaml_is_safe_and_lists_every_attribute(tmp_path, snap):
    y = d.ha_sensor_yaml("/config/www/tsp-tile.json")
    assert "command_line:" in y and 'cat /config/www/tsp-tile.json' in y and "Not tested against a live Home Assistant" in y
    for bad in ("/x; rm -rf /", "/x$(id)", "a b", "/x'y", "/x\ny"):
        with pytest.raises(ValueError):
            d.ha_sensor_yaml(bad)
    files = d.write_ha_tile(tmp_path / "out", tmp_path, str(snap.daily.index[-1].date()), now=NOW)
    assert files == ["ha-tsp-sensor.yaml", "tsp-tile.json"]
    tile = json.loads((tmp_path / "out" / "tsp-tile.json").read_text(encoding="utf-8"))
    attrs = tile["attributes"]
    assert all(f"- {k}" in (tmp_path / "out" / "ha-tsp-sensor.yaml").read_text(encoding="utf-8") for k in attrs)


# ---------------------------------------------------------------- page writer and CLI
def test_addon_pages_are_written_with_footers_and_tooltips(tmp_path, snap):
    written = d.write_addon_pages(tmp_path, snap=snap, user_dir=tmp_path / "u", now=NOW)
    assert "tsp-tile.json" in written and "calendar-effects.html" in written and len(written) == 13
    for name in ("calendar-effects.html", "fold-visualizer.html", "baseline-selector.html", "rebalance-what-if.html",
                 "rolling-sharpe-baselines.html", "withdrawal-sandbox.html", "drawdown-overlay-footer.html", "freshness-board.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "provenance-footer" in text and "(verified)" in text, name
    assert "<abbr" in (tmp_path / "baseline-selector.html").read_text(encoding="utf-8")
    match = (tmp_path / "match-check.html").read_text(encoding="utf-8")
    assert "example" in match.lower() and "1600.19" in match
    assert "Stale" in (tmp_path / "freshness-board.html").read_text(encoding="utf-8")


def test_cli_commands(tmp_path):
    r = CliRunner()
    out = r.invoke(app, ["match-check", "--pay", "80000", "--pct", "4"])
    assert out.exit_code == 0 and json.loads(out.stdout)["agency_match_cents"] == 280_000
    assert r.invoke(app, ["match-check", "--pay", "80000", "--pct", "4", "--system", "nope"]).exit_code == 1
    assert r.invoke(app, ["calendar-effects", "--sort", "bogus"]).exit_code == 1
    rows = json.loads(r.invoke(app, ["calendar-effects", "--sort", "n"]).stdout)
    assert len(rows) == 48
    links = json.loads(r.invoke(app, ["deep-links", "--port", "9100"]).stdout)
    assert links[0]["url"] == "http://127.0.0.1:9100/#today"
    base = json.loads(r.invoke(app, ["baseline", "C", "custom", "--weights", "C=50,G=50"]).stdout)
    assert set(base["baselines"]) == {"C", "custom"}
    assert r.invoke(app, ["baseline", "custom", "--weights", "C=50,G=20"]).exit_code == 1
    wi = json.loads(r.invoke(app, ["rebalance-what-if", "--weights", "C=60,G=40", "--start", "2010-01-04"]).stdout)
    assert wi["results"]["never"]["rebalance_events"] == 0
    assert r.invoke(app, ["rebalance-what-if", "--weights", "C=60,G=40", "--start", "2030-01-01"]).exit_code == 1
    ws = json.loads(r.invoke(app, ["withdrawal-sandbox", "C", "--balance", "100,000", "--monthly", "500", "--start", "2007-10", "--years", "2"]).stdout)
    assert ws["months"] == 24 and ws["start_month"] == "2007-10"
    sweep = json.loads(r.invoke(app, ["withdrawal-sandbox", "C", "--balance", "100000", "--monthly", "500", "--years", "10"]).stdout)
    assert sweep["years"] == 10
    svg = tmp_path / "f.svg"
    assert r.invoke(app, ["fold-visualizer", "--out", str(svg)]).exit_code == 0 and "<svg" in svg.read_text(encoding="utf-8")
    assert r.invoke(app, ["news-countdown"]).exit_code == 0
    assert r.invoke(app, ["journal-streaks"]).exit_code == 0
