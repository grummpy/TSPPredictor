"""Dec 13 idea pack, on the bundled real snapshot. Connector fixtures are trimmed real API responses saved
2026-12-13 (FRED-MD, BLS JOLTS, Treasury Fiscal Data auctions, NY Fed reference rates). Paper trades and
journal scores here are fictional test inputs. No network."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS
from tsppredictor import dec10_pack as d10
from tsppredictor import dec13_pack as d
from tsppredictor.calendar import ET, TSPCalendar
from tsppredictor.connectors import alfred
from tsppredictor.connectors import dec13 as c
from tsppredictor.data.snapshot import load_snapshot

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def prices(snap):
    return snap.daily[list(FUNDS)]


@pytest.fixture(scope="module")
def picks(snap):
    return d.rule_picks(snap)


# ------------------------------------------------------------ improvements
def test_rule_hit_rates_and_footnote():
    rows = d.rule_hit_rates({"r": ["C", "G", "C", None]}, ["C", "C", None, "G"], min_n=10)
    assert rows[0] == {"rule": "r", "n": 2, "hits": 1, "hit_rate": 0.5, "small_sample": True}
    assert "50% over 2 labelled periods (small sample" in d.rule_hit_rate_footnote(rows[0])
    assert "no labelled" in d.rule_hit_rate_footnote({"rule": "x", "n": 0})
    with pytest.raises(ValueError):
        d.rule_hit_rates({"r": ["C"]}, ["C", "G"])


def test_vintage_as_of_filters_by_publication_date():
    fp = {"CPIAUCSL": pd.DataFrame({"month": ["2020-01", "2020-02"], "value": [1.0, 2.0],
                                    "first_published": ["2020-02-13", "2020-03-11"]})}
    r = d.vintage_as_of(fp, "2020-03-01")
    assert r["known_rows"] == {"CPIAUCSL": 1}
    with pytest.raises(ValueError):
        d.vintage_as_of(fp, "2999-01-01")
    with pytest.raises(ValueError):
        d.vintage_as_of({"X": pd.DataFrame({"month": ["2020-01"]})}, "2020-03-01")


def test_too_early_outcome_tag(tmp_path):
    d10.mark_scored(tmp_path, "a", "too_early")
    d10.mark_scored(tmp_path, "b", "right")
    assert d.outcome_tag_counts(d10.read_scores(tmp_path)) == {"right": 1, "wrong": 0, "too_early": 1, "unclear": 0}
    with pytest.raises(ValueError):
        d10.mark_scored(tmp_path, "c", "lucky")


def test_reliability_strip_skips_empty_bins():
    svg = d.reliability_strip_svg([{"mean_confidence": 0.3, "hit_rate": 0.25, "count": 4}, {"mean_confidence": 0.9, "hit_rate": 0, "count": 0}], label="m")
    assert svg.count("<rect") == 1 and "n 4" in svg
    assert "no data" in d.reliability_strip_svg([])


def test_provenance_tooltip_matches_manifest():
    h = d.manifest_hashes()
    res = {k: d.verify_manifest_hash(k, h) for k in h}
    assert res["tsp_daily_share_prices.csv"] is True and False not in res.values()
    assert h["tsp_daily_share_prices.csv"] in d.provenance_span("1.23", "tsp_daily_share_prices.csv", h)
    assert "unverified" in d.provenance_span("1", "nope.csv", h)
    assert d.verify_manifest_hash("absent.csv", {"absent.csv": "00"}) is None


def test_window_disclosure():
    s = d.window_disclosure({"oos_start": "1993-01-31", "oos_end": "2026-09-30", "cadence": "monthly", "lag": 1}, "1987-01-31")
    assert "1993-01-31 to 2026-09-30" in s and "1-period lag" in s
    assert "unverified" in d.window_disclosure({}, "x")


def test_alfred_backoff_waits_and_notes():
    class Resp:
        def __init__(self, code, headers=None):
            self.status_code, self.headers = code, headers or {}

    seq = [Resp(429, {"Retry-After": "3"}), Resp(503), Resp(200)]

    class Http:
        def get(self, url, params, timeout):
            return seq.pop(0)

    notes, waits = [], []
    r = alfred.get_with_backoff(Http(), "https://x", {"api_key": "SECRET"}, notify=notes.append, sleep=waits.append)
    assert r.status_code == 200 and waits == [3.0, 4.0]
    assert "rate limit" in notes[0] and not any("SECRET" in n for n in notes)
    assert alfred.backoff_seconds(10) == 60.0


def test_drawdown_overlay_real_c_fund(prices):
    dd = d.drawdown_series(prices["C"])
    assert dd.max() <= 1e-12 and dd.min() < -0.4  # 2008-09 C Fund drawdown in the real snapshot
    assert str(dd.idxmin())[:4] == "2009"
    assert "<polygon" in d.drawdown_overlay_svg(prices, "C")


def test_event_shading_from_real_calendar(prices):
    ev = pd.read_csv(Path(d.SNAPSHOT) / "events.csv")
    shapes = d.event_shading(ev, prices.index.min(), prices.index.max())
    assert shapes and all(s["x0"] <= s["x1"] for s in shapes)
    assert all(pd.Timestamp(s["x0"]) >= prices.index.min() for s in shapes)
    assert len(d.event_shading(ev, "2003-06-01", "2026-12-01", ["recession"])) < len(shapes)


# ------------------------------------------------------------ functions
def test_rolling_sharpe(prices):
    rs = d.rolling_sharpe_view(prices, 252)
    assert list(rs.columns) == ["F", "C", "S", "I"] and np.isfinite(rs.iloc[-1]).all()
    assert "Educational" in rs.attrs["note"]
    with pytest.raises(ValueError):
        d.rolling_sharpe_view(prices, 5)


def test_paper_trades_obey_transfer_rule(tmp_path, snap, prices):
    cal = TSPCalendar(snap.daily.index)
    t = lambda day: datetime(2026, 3, day, 10, 0, tzinfo=ET)  # noqa: E731
    assert d.paper_trade(tmp_path, cal, t(2), "C")["accepted"]
    assert d.paper_trade(tmp_path, cal, t(3), "S")["accepted"]
    third = d.paper_trade(tmp_path, cal, t(4), "I")
    assert not third["accepted"]  # third unrestricted move in a month is rejected
    assert d.paper_trade(tmp_path, cal, t(5), "G")["accepted"]  # moving to G is always allowed
    trades = d.read_paper_trades(tmp_path)
    assert len(trades) == 4 and all(x["hypothetical"] for x in trades)
    ledger = d.paper_trade_ledger(trades, prices)
    assert [r["target"] for r in ledger] == ["C", "S", "G"]
    assert ledger[0]["hypothetical_return"] is not None
    page = d.paper_trade_notebook(trades, prices)
    assert "Rejected by the transfer rule" in page and "no money" in page


def test_signal_flip_counter_real_rules(picks):
    p, reasons = picks
    sma = p["10-month SMA"]
    counts = d.signal_flip_counter(sma)
    assert sum(counts.values()) == len(d.signal_flips(sma)) > 0
    assert set(sma.dropna().unique()) <= {"C", "G"}
    assert "10-month average" in reasons["10-month SMA"]


def test_assumption_cards_come_from_code(tmp_path):
    cards = d.assumption_cards()
    assert any("two unrestricted" in x["text"] for x in cards)
    assert any(x["id"] == "static-mix" and "C 60%" in x["text"] for x in cards)
    assert all(x["source"] for x in cards)
    assert json.loads(d.assumption_cards_export(tmp_path / "a.json").read_text()) == cards
    assert d.assumption_cards_export(tmp_path / "a.md", "md").read_text().startswith("# Model assumptions")
    with pytest.raises(ValueError):
        d.assumption_cards_export(tmp_path / "a.txt", "txt")


# ------------------------------------------------------------ add-ons
def test_changelog_heatmap_reel_pages(tmp_path, picks, prices):
    p, reasons = picks
    log = d.signal_changelog(p, reasons)
    assert log == sorted(log, key=lambda r: (r["date"], r["rule"]), reverse=True)
    m = d.disagreement_matrix(p["10-month SMA"], p["Dual momentum"])
    assert ((m >= 0) & (m <= 1) | m.isna()).all().all()
    reel = d.replay_reel(prices, p["10-month SMA"], "C")
    assert "type='range'" in reel and "pick: " in reel
    written = d.write_addon_pages(tmp_path, prices=prices, picks=p, reasons=reasons, trades=[], events=pd.read_csv(Path(d.SNAPSHOT) / "events.csv"))
    assert "disagreement-heatmap.html" in written and (tmp_path / "assumption-cards.html").exists()


def test_freshness_menubar():
    s = d.freshness_status("2026-10-05", datetime(2026, 10, 6, 12, tzinfo=ET))
    assert s["color"] == "green"
    assert d.freshness_status("2026-10-05", datetime(2026, 12, 13, 12, tzinfo=ET))["color"] == "red"
    assert d.swiftbar_lines(s).startswith("TSP ")


# ------------------------------------------------------------ connectors
def test_connectors_off_by_default_and_keys_from_env(monkeypatch):
    for cid in c.SPECS:
        assert c.call(cid)["ran"] is False
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    assert "CENSUS_API_KEY" in c.call("census_marts", enabled=True)["reason"]
    with pytest.raises(ValueError):
        c.call("bls_jolts", enabled=True, params={"registrationkey": "x"})
    assert all(s["url"].startswith("https://") for s in c.SPECS.values())


def test_fred_md_real_sample():
    r = c.parse_fred_md((FIX / "dec13_fredmd_head.csv").read_text(), ["RPI", "INDPRO"])
    assert r["transform_codes"] == {"RPI": 5, "INDPRO": 5}
    assert r["rows"][0] == {"month": "1959-01", "RPI": 2583.56, "INDPRO": 21.9616}
    with pytest.raises(ValueError):
        c.parse_fred_md("a,b\n1,2\n")


def test_bls_jolts_real_sample(tmp_path):
    raw = (FIX / "dec13_bls_jolts.json").read_bytes()
    rows = c.parse_bls(raw)
    assert rows[-1] == {"series": "JTS000000000000000JOL", "month": "2026-10", "value": 7739.0, "preliminary": True}
    seen = {}

    def fake(url, headers=None, params=None):
        seen.update(url=url, params=params)
        return raw

    r = c.call("bls_jolts", enabled=True, fetch=fake, cache=tmp_path)
    assert r["stale"] is False and len(r["rows"]) == 3 and seen["url"].endswith("JTS000000000000000JOL")

    def boom(*a, **k):
        raise OSError("offline")

    old = c.call("bls_jolts", enabled=True, fetch=boom, cache=tmp_path)
    assert old["stale"] is True and len(old["rows"]) == 3  # last good copy, marked stale


def test_bls_key_masked_in_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("BLS_API_KEY", "sekrit123")

    def boom(url, headers=None, params=None):
        raise OSError(f"failed {params}")

    r = c.call("bls_jolts", enabled=True, fetch=boom, cache=tmp_path)
    assert "sekrit123" not in r["error"]


def test_treasury_auctions_real_sample():
    rows = c.parse_fiscaldata((FIX / "dec13_treasury_auctions.json").read_bytes())
    assert rows[0]["cusip"] == "91282CRF0" and rows[0]["high_yield"] == 5.3 and rows[0]["offering_amt"] == 39e9
    url, q, _ = c.request_for("treasury_auctions", {"rows": 2, "through": "2026-10-15"})
    assert q["filter"] == "auction_date:lte:2026-10-15" and q["page[size]"] == "2"


def test_nyfed_real_sample():
    rows = c.parse_nyfed((FIX / "dec13_nyfed_rates_latest.json").read_bytes())
    types = {r["type"]: r["rate_pct"] for r in rows}
    assert types["EFFR"] == 4.14 and "SOFRAI" not in types


def test_census_parser_header_only():
    assert c.parse_census([["cell_value", "time_slot_id"]]) == []
    with pytest.raises(ValueError):
        c.parse_census({})


def test_localsend_inbox_copies_never_moves(tmp_path):
    inbox, q = tmp_path / "in", tmp_path / "q"
    inbox.mkdir()
    (inbox / "good.csv").write_text("date,fund\n2026-03-02,C\n")
    (inbox / "empty.csv").write_text("date,fund\n")
    (inbox / "bin.csv").write_bytes(b"\xff\xfe\x00")
    (inbox / "note.txt").write_text("skip")
    rows = {r["file"]: r for r in c.localsend_inbox(inbox, q, ("date",))}
    assert rows["good.csv"]["status"] == "ok" and rows["empty.csv"]["status"] == "rejected" and rows["bin.csv"]["status"] == "rejected"
    assert "note.txt" not in rows and (inbox / "good.csv").exists()
    again = {r["file"]: r for r in c.localsend_inbox(inbox, q)}
    assert again["good.csv"]["status"] == "duplicate" and len(list(q.iterdir())) == 1
    with pytest.raises(ValueError):
        c.localsend_inbox(inbox, inbox)


def test_cli_dec13(tmp_path, monkeypatch):
    from tsppredictor.cli import app

    runner = CliRunner()
    assert runner.invoke(app, ["assumptions"]).exit_code == 0
    assert runner.invoke(app, ["signal-flips"]).exit_code == 0
    res = runner.invoke(app, ["dec13-addons", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0 and "nothing sent" in res.output
