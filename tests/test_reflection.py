"""Fund reflection: aligned source dates, historical evidence, and bounded official news."""
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader
from typer.testing import CliRunner

from tsppredictor.cli import app
from tsppredictor.data.reflection_news import load_cached_news, refresh_news
from tsppredictor.reflection import FEEDS, build_reflection, news_context, parse_feed

NOW = datetime(2026, 11, 30, 15, tzinfo=UTC)
FED_URL = "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261129a.htm"
BLS_URL = "https://www.bls.gov/news.release/empsit.nr0.htm"


def _item(title, url=FED_URL, published="Sun, 29 Nov 2026 14:00:00 GMT"):
    return f"<item><title>{title}</title><link>{url}</link><pubDate>{published}</pubDate></item>"


def _feed(*items):
    return ("<?xml version='1.0' encoding='utf-8'?><rss version='2.0'><channel>"
            + "".join(items) + "</channel></rss>").encode()


def _prices(n=1030, end="2026-11-27"):
    idx = pd.bdate_range(end=end, periods=n)
    increments = np.arange(n)
    return pd.DataFrame({
        "G": 10 * np.exp(.0001 * increments),
        "F": 10 * np.exp(.0002 * increments),
        "C": 10 * np.exp(.0003 * increments),
        "S": 10 * np.exp(-.0001 * increments),
        "I": 10 * np.exp(.0004 * increments),
    }, index=idx)


def test_compares_exact_sessions_with_actual_share_prices_and_restricts_i_history():
    result = build_reflection(_prices(), None, now=NOW)
    assert result["as_of"] == "2026-11-27" and result["state"] == "recent"
    rows = {r["fund"]: r for r in result["funds"]}
    assert rows["C"]["five"] == pytest.approx(np.exp(.0003 * 5) - 1)
    assert rows["C"]["relative"] == pytest.approx(np.exp(.0003 * 21) - np.exp(.0001 * 21))
    assert rows["C"]["history"]["windows"] == (1030 - 1) // 21
    assert rows["C"]["history"]["rate"] == 1.0 and rows["S"]["history"]["rate"] == 0
    assert rows["I"]["first_window_anchor"] > "2024-10-30"
    assert rows["I"]["history"]["rate"] is None
    assert rows["G"]["history"] is None


def test_missing_day_in_window_is_not_forward_filled_and_future_snapshot_fails_closed():
    prices = _prices(70)
    prices.loc[prices.index[-4], "F"] = np.nan
    rows = {r["fund"]: r for r in build_reflection(prices, None, now=NOW)["funds"]}
    assert rows["F"]["five"] is None and rows["F"]["twenty_one"] is None
    assert rows["F"]["history"]["rate"] is None and rows["F"]["relative"] is None
    report = build_reflection(_prices(end="2026-12-03"), None, now=NOW)
    assert report["state"] == "future-dated data"
    assert report["as_of"] is None and all(r["five"] is None for r in report["funds"])


def test_stale_snapshot_retains_descriptive_evidence():
    result = build_reflection(_prices(end="2026-10-05"), None, now=NOW)
    assert result["state"] == "stale"
    assert result["as_of"] == "2026-10-05" and result["funds"][2]["twenty_one"] > 0


def test_official_feed_rejects_nonofficial_links_future_dates_and_markup():
    fake = "https://www.federalreserve.gov.evil.invalid/story"
    inputs = _feed(_item("FOMC statement"), _item("FOMC fake", fake),
                   _item("FOMC future", published="Tue, 01 Dec 2026 17:00:00 GMT"),
                   _item("FOMC &lt;img src=x&gt;"))
    assert [x["title"] for x in parse_feed(inputs, "fed", retrieved_at=NOW)] == ["FOMC statement"]
    assert parse_feed(_feed(_item("FOMC old", published="Sat, 03 Oct 2026 10:00:00 GMT")), "fed", retrieved_at=NOW) == []
    with pytest.raises(ValueError, match="DTD"):
        parse_feed(b'<!DOCTYPE rss [<!ENTITY a "test">]><rss><channel/></rss>', "fed", retrieved_at=NOW)


def test_news_maps_possible_exposure_not_direction_and_filters_unsupported_items():
    rows_fed = parse_feed(_feed(_item("Federal Reserve issues FOMC statement")), "fed", retrieved_at=NOW)
    rows_bls = parse_feed(_feed(_item("The Employment Situation", BLS_URL), _item(
        "New out-of-scope statistics", "https://www.bls.gov/news.release/other.htm")), "bls", retrieved_at=NOW)
    cache = {"schema_version": 1, "feeds": {
        "fed": {"retrieved_at": NOW.isoformat(), "rows": rows_fed},
        "bls": {"retrieved_at": NOW.isoformat(), "rows": rows_bls},
    }}
    out = news_context(cache, now=NOW)
    by_topic = {row["topic"]: row for row in out["rows"]}
    assert out["state"] == "loaded"
    assert by_topic["Labor market"]["funds"] == ["F", "C", "S"]
    assert by_topic["Monetary policy"]["funds"] == ["G", "F", "C", "S", "I"]
    assert all("direction" not in row and "score" not in row for row in out["rows"])
    assert news_context(cache, now=NOW + timedelta(hours=49))["rows"] == []
    assert news_context(cache, now=NOW - timedelta(hours=1))["rows"] == []


def test_refresh_preserves_last_valid_data_for_failed_sources(tmp_path):
    target = tmp_path / "reflection-news.json"
    first = refresh_news(fetch=lambda url: _feed(_item("FOMC statement")) if url == FEEDS["fed"][1] else
                         _feed(_item("The Employment Situation", BLS_URL)), now=lambda: NOW, path=target)
    assert all(row["status"] == "updated" for row in first.values())
    old_bls = load_cached_news(target)["feeds"]["bls"]

    def second(url):
        if url == FEEDS["bls"][1]:
            raise TimeoutError("synthetic timeout, with no credential")
        return _feed(_item("FOMC policy statement"))

    result = refresh_news(fetch=second, now=lambda: NOW + timedelta(hours=1), path=target)
    assert "previous cache retained" in result["bls"]["status"]
    assert load_cached_news(target)["feeds"]["bls"] == old_bls
    assert list(tmp_path.iterdir()) == [target]


def test_reflection_renders_stale_notice_and_non_actionable_historical_comparison():
    templates = Path(__file__).parents[1] / "tsppredictor" / "report" / "templates"
    env = Environment(loader=FileSystemLoader(templates), autoescape=True)
    reflection = build_reflection(_prices(end="2026-10-05"), None, now=NOW)
    html = env.get_template("reflection.html.j2").render(reflection=reflection)
    assert "Historical only: share prices are stale." in html
    assert "Too few windows" in html and "No validated odds for a transfer today" in html
    assert all(text in html for text in ["S&amp;P 500", "Compare G for stability", "Official share prices"])


def test_cli_refresh_is_explicit_and_fails_cleanly_if_all_unavailable(monkeypatch):
    from tsppredictor.data import reflection_news

    monkeypatch.setattr(reflection_news, "refresh_news", lambda: {"fed": {"status": "refresh failed"}})
    result = CliRunner().invoke(app, ["reflection-news"])
    assert result.exit_code == 1 and "refresh failed" in result.output and "No forecasts" in result.output


def test_tsp_published_benchmarks_are_separate_asof_and_not_live():
    from tsppredictor.reflection import benchmark_snapshot

    monthly = pd.DataFrame({"month": ["2024-09", "2026-10", "2026-11"], "C Fund": [3, 4, 8],
                            "S&P 500": [3.2, 4.2, 8.3], "I Fund": [5, 6, 9], "EAFE": [4.9, 5.9, 8.8]})
    before = benchmark_snapshot(monthly, "2024-10-02")
    assert [row["fund"] for row in before["rows"]] == ["C"]
    result = benchmark_snapshot(monthly, "2026-11-29")
    assert result["month"] == "2026-10"
    assert result["rows"][0]["index_pct"] == 4.2
    assert result["rows"][0]["fund_pct"] == 4
    assert result["rows"][1]["fund"] == "I" and "EAFE" not in result["rows"][1]["label"]
