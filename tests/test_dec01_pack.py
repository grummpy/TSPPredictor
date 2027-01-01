"""Dec 1 idea pack: functions, improvements, add-ons and connectors (offline)."""
from __future__ import annotations

import json
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tsppredictor import dec01_pack as d
from tsppredictor.connectors import dec01 as c


@pytest.fixture
def prices():
    idx = pd.bdate_range("2023-01-02", periods=800)
    rng = np.random.default_rng(1)
    data = {"G": 17 * np.cumprod(np.full(800, 1.00017))}
    for f, mu, sd in (("F", 0.0001, 0.003), ("C", 0.0004, 0.011), ("S", 0.0003, 0.014), ("I", 0.0003, 0.010)):
        data[f] = 20 * np.cumprod(1 + rng.normal(mu, sd, 800))
    data["C"][300:340] *= np.linspace(1, 0.85, 40)
    data["C"][340:] *= 0.85
    return pd.DataFrame(data, index=idx)


def test_reflection_window_table_includes_quarter_and_vs_g(prices):
    t = d.reflection_window_table(prices)
    assert list(t.index) == ["G", "F", "C", "S", "I"]
    assert {"r5", "r21", "r63", "vs_g63"} <= set(t.columns)
    g63 = prices["G"].iloc[-1] / prices["G"].iloc[-64] - 1
    assert t.loc["C", "vs_g63"] == pytest.approx(t.loc["C", "r63"] - g63)
    assert pd.isna(t.loc["G", "vs_g21"])
    with pytest.raises(ValueError):
        d.reflection_window_table(prices, (0,))


def test_g_fund_gap_and_spread_matrix(prices):
    gap = d.g_fund_gap(prices, "C", 12)
    assert gap == pytest.approx((prices["C"].iloc[-1] / prices["C"].iloc[-253] - 1) - (prices["G"].iloc[-1] / prices["G"].iloc[-253] - 1))
    m = d.fund_spread_matrix(prices, 21)
    assert m["matrix"]["C"]["G"] == pytest.approx(-m["matrix"]["G"]["C"])
    assert m["matrix"]["S"]["S"] == 0 and len(m["widest_pair"]) == 2


def test_headline_overlap_maps_weekend_news_to_next_session():
    sess = pd.bdate_range("2026-11-02", periods=10)
    rows = d.headline_overlap([{"title": "CPI", "date": "2026-11-07"}, {"title": "FOMC", "date": "2026-11-04"}, {"bad": 1}], sess)
    assert rows[0]["on_session"] is False and rows[0]["first_session_after"] == "2026-11-09"
    assert rows[1]["on_session"] is True and len(rows) == 2


def test_quarter_close_countdown():
    cal = [x.date() for x in pd.bdate_range("2026-12-01", "2027-01-08")]
    assert d.quarter_close_countdown(date(2026, 12, 28), cal) == 3  # 29, 30, 31


def test_vintage_alert():
    rows = [{"series": "CPI", "period": "2026-09", "value": 100.0, "vintage": "2026-10-15"},
            {"series": "CPI", "period": "2026-09", "value": 100.3, "vintage": "2026-11-13"},
            {"series": "CPI", "period": "2026-08", "value": 99.0, "vintage": "2026-10-15"},
            {"series": "CPI", "period": "2026-08", "value": 99.0001, "vintage": "2026-11-13"}]
    out = d.vintage_alert(rows, "2026-10-31", "2026-11-30")
    assert [(r["period"], r["after"]) for r in out] == [("2026-09", 100.3)]
    with pytest.raises(ValueError):
        d.vintage_alert(rows, "2026-12-01", "2026-11-01")


def test_contribution_pace_whole_cents():
    p = d.contribution_pace(2_000_000, 2_450_000, 7)
    assert p["per_payday_cents"] * 6 + p["last_payday_cents"] == 450_000
    assert d.contribution_pace(2_500_000, 2_450_000, 3)["over_limit_cents"] == 50_000
    assert d.contribution_pace(0, 100, 0)["per_payday_cents"] == 0
    with pytest.raises(ValueError):
        d.contribution_pace(1.5, 100, 2)


def test_lifecycle_glide_and_simulator():
    idx = pd.bdate_range("2022-01-03", periods=900)
    lf = pd.DataFrame({"L 2030": np.linspace(30, 36, 900), "L 2040": np.linspace(40, 52, 900), "L 2050": np.linspace(25, 34, 900)}, index=idx)
    g = d.lifecycle_glide_compare(lf, 15)
    assert g.loc["L 2040", "nearest_horizon"] and not g.loc["L 2030", "nearest_horizon"]
    sim = d.retirement_year_simulator(lf, 10, 50_000)
    assert set(sim["results"]) == {"L 2030", "L 2040", "L 2050"} and "not advice" in sim["label"]


def test_claim_source_audit():
    man = {"m1": {"source": "https://www.tsp.gov/x", "vintage": "2026-11-30", "values": {"r": 1}},
           "m2": {"source": "http://x", "vintage": "", "values": {}}}
    out = d.claim_source_audit([{"text": "C rose", "manifest_id": "m1", "field": "r"},
                                {"text": "G is guaranteed to win", "manifest_id": "m2", "field": "r"},
                                {"text": "orphan", "manifest_id": "zz"}], man)
    assert out[0]["ok"] and not out[1]["ok"] and len(out[1]["problems"]) == 4 and out[2]["problems"] == ["no manifest entry"]


def test_drawdown_recovery(prices):
    dd = d.drawdown_recovery_sessions(prices, "C", 0.10)
    assert dd and dd[0]["depth"] <= -0.10
    s = pd.DataFrame({"X": [10, 9, 8, 9, 10.5, 9.4, 11]}, index=pd.bdate_range("2026-01-01", periods=7))
    r = d.drawdown_recovery_sessions(s, "X", 0.05)
    assert r[0] == {"peak": "2026-01-01", "trough": "2026-01-05", "recovered": "2026-01-07", "depth": -0.2, "sessions_down": 2, "sessions_to_recover": 2}
    assert r[1]["peak"] == "2026-01-07" and r[1]["sessions_to_recover"] == 1


def test_i_benchmark_pairing_is_period_correct():
    assert d.i_benchmark_label("2024-10") == d.I_BENCHMARK_BEFORE
    assert d.i_benchmark_label("2024-11") == d.I_BENCHMARK_AFTER
    from tsppredictor.reflection import benchmark_snapshot
    monthly = pd.DataFrame({"month": ["2026-09", "2026-10"], "U.S. Aggregate Index": [1, 2], "F Fund": [1, 2], "S&P 500": [3, 4],
                            "C Fund": [3, 4], "DJ TSM": [5, 6], "S Fund": [5, 6], "EAFE": [7, 8], "I Fund": [7.1, 8.1]})
    snap = benchmark_snapshot(monthly, "2026-11-15")
    i_row = next(r for r in snap["rows"] if r["fund"] == "I")
    assert i_row["label"] == d.I_BENCHMARK_AFTER and "EAFE" not in i_row["label"] and i_row["index_pct"] == 8
    assert snap["gap_months"] == []


def test_benchmark_gaps_marked_not_dropped():
    m = pd.DataFrame({"month": ["2026-07", "2026-09"], "S&P 500": [1.0, None]})
    assert d.benchmark_gaps(m) == ["2026-08", "2026-09"]


def test_bootstrap_band_and_lint(prices):
    b = d.bootstrap_band(prices, "C")
    assert b["low"] < b["high"] and b["windows"] >= 12
    assert d.lint_rendered("<p>G is <b>risk-free</b></p>")[0]["term"] == "risk-free"


def test_guard_price_pull(prices):
    assert d.guard_price_pull(prices)["validated_rows"] == 800
    bad = prices.copy()
    bad.iloc[100, 2] = bad.iloc[99, 2] * 1.5
    with pytest.raises(ValueError, match="jump"):
        d.guard_price_pull(bad)
    with pytest.raises(ValueError):
        d.guard_price_pull(prices.iloc[::-1])


def test_topics_config_and_feed_health(tmp_path):
    t = d.load_topics()
    assert [x[0] for x in t] == ["Monetary policy", "Inflation", "Labor market"]
    p = tmp_path / "topics.json"
    p.write_text(json.dumps([{"label": "Trade", "pattern": r"\btariffs?\b", "funds": ["I"], "mechanism": "m"}]))
    assert d.load_topics(p)[0][0] == "Trade"
    p.write_text("not json")
    assert d.load_topics(p)[0][0] == "Monetary policy"
    h = d.feed_health({"feeds": {}})
    assert h and all(r["failures"] == 0 for r in h)


def test_refresh_news_records_failures(tmp_path):
    from datetime import UTC, datetime

    from tsppredictor.data.reflection_news import load_cached_news, refresh_news
    from tsppredictor.reflection import FEEDS
    path = tmp_path / "news.json"
    key = next(iter(FEEDS))
    path.write_text(json.dumps({"schema_version": 1, "feeds": {key: {"retrieved_at": "2026-11-30T12:00:00+00:00", "rows": []}}}))

    def boom(url):
        raise OSError("down")
    refresh_news(fetch=boom, now=lambda: datetime(2026, 12, 1, tzinfo=UTC), path=path)
    cache = load_cached_news(path)
    assert cache["feeds"][key] == {"retrieved_at": "2026-11-30T12:00:00+00:00", "rows": []}  # data untouched
    h = d.feed_health(cache)[0]
    assert h["failures"] == 1 and h["last_good_at"] == "2026-11-30T12:00:00+00:00" and h["last_error"] == "OSError"


def test_synced_folder_warning(tmp_path):
    assert d.synced_folder_warning(tmp_path) is None
    assert "synced" in d.synced_folder_warning("~/Library/Mobile Documents/com~apple~CloudDocs/tsp")


def test_addon_pages(prices):
    assert "63 sessions" in d.quarter_close_notebook(prices)
    draft = d.reflection_digest_draft(prices, [{"date": "2026-11-30", "title": "CPI release"}])
    assert draft.startswith("Weekly TSP reflection draft") and "not sent" in draft
    assert "vs G" in d.stability_vs_growth(prices)
    assert d.payday_planner(2_000_000, 3).count("<td>Payday ") == 3
    svg = d.fomc_overlay_svg(prices, "C", [prices.index[-10].date().isoformat()])
    assert svg.count("FOMC") == 1
    cpi = {f"2025-{m:02d}": 300 + m for m in range(1, 13)} | {"2026-01": 314.0}
    rr = d.real_return_lens(prices, cpi, 12)
    assert rr["inflation"] == pytest.approx(314 / 301 - 1)
    assert d.revision_heat_strip([{"period": "2026-09", "relative_change": 0.003}]).count("<rect") == 1
    assert "unknown source" in d.fund_lineage_poster([{"point": "a", "provenance": None, "status": "unknown"}])
    fx = d.lab_fixture("cpi", [{"a": 1}], "https://www.bls.gov/cpi/", "2026-11-13")
    assert len(fx["sha256"]) == 64
    with pytest.raises(ValueError):
        d.lab_fixture("x", [], "http://x", "2026-01-01")
    for text in (d.quarter_close_notebook(prices), d.stability_vs_growth(prices)):
        assert d.lint_rendered(text) == []


def test_connectors_offline(tmp_path):
    fr = c.parse_fraser({"records": [{"titleInfo": [{"title": "FOMC statement"}], "originInfo": [{"sortDate": "2008-12-16"}],
                                      "location": {"url": "https://fraser.stlouisfed.org/title/1"}},
                                     {"title": "bad", "date": "2001-01-01", "url": "http://evil"}]})
    assert fr == [{"title": "FOMC statement", "date": "2008-12-16", "url": "https://fraser.stlouisfed.org/title/1", "source": "FRASER"}]
    bea = c.parse_bea_nipa({"BEAAPI": {"Results": {"Data": [{"LineNumber": "1", "TimePeriod": "2026M09", "DataValue": "127,1"},
                                                            {"LineNumber": "2", "TimePeriod": "2026M09", "DataValue": "5"}]}}})
    assert bea == {"2026-09": 1271.0}
    ics = "BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART;VALUE=DATE:20261209\nSUMMARY:FOMC Meeting\nEND:VEVENT\nBEGIN:VEVENT\nDTSTART:20261210\nSUMMARY:Other\nEND:VEVENT\nEND:VCALENDAR"
    assert c.parse_fomc_ics(ics) == ["2026-12-09"]
    rows = [{"fund": "C", "r": 0.02}, {"fund": "G", "r": 0.003}]
    assert c.query_rows(rows, "select fund from t where r > 0.01") == [{"fund": "C"}]
    with pytest.raises(ValueError):
        c.query_rows(rows, "drop table t")
    out = c.chartspec_image({"points": [{"x": 1, "y": 2}, {"x": 2, "y": 3}]}, tmp_path / "chart")
    assert out.exists()
    x = c.write_xlsx([["fund", "r"], ["C", 0.02]], tmp_path / "r.xlsx")
    assert "sheetData" in zipfile.ZipFile(x).read("xl/worksheets/sheet1.xml").decode()
    ob = c.outside_balances("name,type,current_balance\nChecking,depository,1000\nCard,credit,250\n")
    assert ob["net_outside_tsp"] == 750
    wb = c.parse_world_bank([{"page": 1}, [{"date": "2025", "value": 3.1}, {"date": "2024", "value": None}]])
    assert wb == {"2025": 3.1}
    with pytest.raises(RuntimeError):
        c.fetch_fraser("x", key="")
    import shutil
    if not shutil.which("pandoc"):
        with pytest.raises(RuntimeError):
            c.pandoc_render("# x", tmp_path / "x.html")
    h = c.h15_context(pd.DataFrame({"10y": [4.0, 4.2]}, index=pd.to_datetime(["2026-10-01", "2026-11-30"])))
    assert h["10y"]["change_1m"] == pytest.approx(0.2)
