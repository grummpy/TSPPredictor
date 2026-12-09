"""Dec 8 idea pack, on the bundled real snapshot where it can."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tsppredictor import FUNDS
from tsppredictor import dec08_pack as d
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.journal import JournalError
from tsppredictor.reflection import build_reflection

NOW = datetime(2026, 12, 8, 17, tzinfo=UTC)


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


@pytest.fixture(scope="module")
def reflection(snap):
    return build_reflection(snap.daily[list(FUNDS)], None, now=NOW, monthly=snap.monthly)


def test_window_counts_match_reflection(snap, reflection):
    rows = {r["pair"]: r for r in d.window_counts(snap.daily[list(FUNDS)])}
    assert len(rows) == 10
    for f in reflection["funds"]:
        if f["fund"] != "G":
            pair = f"G-{f['fund']}" if f"G-{f['fund']}" in rows else f"{f['fund']}-G"
            assert rows[pair]["windows"] == f["history"]["windows"]
    assert rows["G-C"]["enough"] and not rows["C-I"]["enough"]  # I has only post-2024 history


def test_benchmark_marker(snap):
    m = d.benchmark_change_marker(snap.daily.index)
    assert m["date"] == "2024-10-30" and snap.daily.index[m["index"]] >= pd.Timestamp("2024-10-30") and 0.9 < m["fraction"] < 1
    assert d.benchmark_change_marker(pd.date_range("2010-01-01", periods=10)) is None


def test_price_age(snap):
    last = snap.daily.index[-1].date()
    assert d.price_age_days(last, NOW) == (date(2026, 12, 8) - last).days == 64
    assert d.price_age_title("2026-10-05", NOW).endswith("64 Eastern calendar days old (historical; historical after 4).")
    late = datetime(2026, 12, 9, 3, tzinfo=UTC)  # still Dec 8 in Eastern time
    assert d.price_age_days("2026-12-08", late) == 0
    with pytest.raises(ValueError):
        d.price_age_days("2026-12-08", datetime(2026, 12, 8))


def test_build_time_and_topics():
    assert d.build_time_note({"elapsed_seconds": 192.4}) == "The last tsp build took 3 min 12 s."
    assert d.build_time_note({"elapsed_seconds": 9}) == "The last tsp build took 9 s."
    assert d.build_time_note({}) is None
    legend = d.topic_legend()
    assert {r["topic"] for r in legend} >= {"Monetary policy", "Inflation", "Labor market"}
    assert all("->" in r["tooltip"] for r in legend)


def test_below_baseline_notice_and_gap():
    row = {"name": "Ensemble", "oos_start": "2015-01-02", "oos_end": "2015-12-31",
           "versus": {"bh_c": {"excess_cagr": -0.02, "ci90": [-0.05, 0.01], "point_estimate_below": True},
                      "always_g": {"excess_cagr": 0.03, "ci90": [0.0, 0.06], "point_estimate_below": False, "_excess": np.zeros(250)}}}
    notice = d.below_baseline_notice(row)
    assert "role='alert'" in notice and "buy-and-hold C" in notice and "always G" not in notice
    assert d.below_baseline_notice({"versus": {}}) == ""
    gap = {g["baseline"]: g for g in d.baseline_gap(row)}
    assert gap["always G"]["sample_sessions"] == 250 and gap["always G"]["sample_note"] == "exact"
    assert gap["buy-and-hold C"]["below"] and gap["buy-and-hold C"]["sample_sessions"] > 250


def test_monthly_links_and_snapshot_hash(tmp_path):
    rows = d.monthly_source_links([{"month": "2026-09"}])
    assert rows[0]["source_page"].startswith("https://www.tsp.gov/") and rows[0]["source_csv"].endswith(".csv")
    a = d.snapshot_hash()
    assert len(a) == 64 and a == d.snapshot_hash() and d.snapshot_footer().endswith(a[:16])
    (tmp_path / "x.csv").write_text("1")
    h1 = d.snapshot_hash(tmp_path)
    (tmp_path / ".staging").mkdir()
    (tmp_path / ".staging" / "y.csv").write_text("2")
    assert d.snapshot_hash(tmp_path) == h1
    (tmp_path / "x.csv").write_text("2")
    assert d.snapshot_hash(tmp_path) != h1


def test_update_plan_and_cli_dry_run(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    plan = d.update_plan(alfred=True, extras=True, force=True)
    assert [p["url"] for p in plan[:3]][0].startswith("https://www.tsp.gov/") and all(p["action"] == "fetch" for p in plan[:3])
    assert any("FRED_API_KEY not set" in p["action"] for p in plan)

    import tsppredictor.data.ingest_tsp as it
    from tsppredictor.cli import app

    def boom(*a, **k):
        raise AssertionError("dry run must not fetch")
    monkeypatch.setattr(it, "update_tsp", boom)
    monkeypatch.setattr(it, "fetch_bytes", boom)
    res = CliRunner().invoke(app, ["update", "--dry-run", "--force"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["dry_run"] and out["fetched"] == 0 and len(out["plan"]) == 3


def test_topic_counts_hold_drawdowns_fees(snap):
    assert d.headline_topic_counts({"rows": [{"topic": "Inflation"}, {"topic": "Inflation"}, {"topic": "Labor market"}]}) == {"Inflation": 2, "Labor market": 1}
    px = snap.daily[list(FUNDS)]
    h = d.what_if_hold(px, "C", "2020-01-02")
    assert h["from"] == "2020-01-02" and h["to"] == "2026-10-05" and h["total_return"] > 0.5 and h["max_drawdown"] < -0.3
    g = d.what_if_hold(px, "G", "2020-01-02")
    assert g["max_drawdown"] > -0.001
    assert not d.what_if_hold(px, "C", "2030-01-01")["available"]
    dd = d.drawdown_table(px, top=1)
    worst_c = next(r for r in dd if r["fund"] == "C")
    assert worst_c["depth"] < -0.5 and worst_c["peak"].startswith("2007")  # 2007-2009 bear market
    f = d.fee_drag_note(0.05, years=30)
    assert 0 < f["drag"] < f["gross_end"] * 0.02 and f["net_end"] < f["gross_end"]
    with pytest.raises(ValueError):
        d.fee_drag_note(10)


def test_print_view_and_pdf(reflection, tmp_path):
    page = d.print_view(reflection)
    assert "@media print" in page and "Fund reflection as of 2026-10-05" in page and "not financial advice" in page
    r = d.export_today_card(reflection, tmp_path / "card.pdf")
    data = (tmp_path / "card.pdf").read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF") and r["bytes"] == len(data)
    assert b"C Fund" in data and b"startxref" in data


def test_static_pages_and_calendar_files(tmp_path):
    assert "Walk-forward" in d.glossary_page() and "Interfund transfer" in d.glossary_page()
    ics = d.rebalance_reminders(["2027-01-15", date(2027, 7, 15)])
    assert ics.count("BEGIN:VEVENT") == 2 and "DTSTART;VALUE=DATE:20270115" in ics and ics.endswith("\r\n")
    assert "RRULE:FREQ=YEARLY" in d.beneficiary_reminder("01-15", 2027) and "TSP-3" in d.beneficiary_reminder()
    cu = d.catch_up_note_page()
    assert "$8,000" in cu and "$11,250" in cu and "$150,000" in cu and "tsp.gov" in cu
    assert "tsp.gov/loans" in d.loan_withdrawal_page()
    assert d.minimum_retirement_age(1975) == (57, 0) and d.minimum_retirement_age(1960) == (56, 0) and d.minimum_retirement_age(1966) == (56, 4)
    assert "Born 1966: MRA 56 and 4 months" in d.retirement_age_page(1966)


def test_fact_sheet_shelf(tmp_path):
    (tmp_path / "C_Fund_factsheet.pdf").write_bytes(b"%PDF-1.4 x")
    (tmp_path / "notes.txt").write_text("skip")
    rows = d.fact_sheet_shelf(tmp_path)
    assert rows == [{"file": "C_Fund_factsheet.pdf", "fund": "C", "sha256_16": rows[0]["sha256_16"], "official_page": "https://www.tsp.gov/funds-individual/c-fund/"}]


def test_spouse_view_and_decision_prompt(reflection):
    sb = [{"name": "Ensemble", "versus": {"bh_c": {"point_estimate_below": True}}}, {"name": "SMA", "versus": {"bh_c": {"point_estimate_below": False}}}]
    page = d.spouse_view_page(reflection, sb)
    assert "does not log into the TSP" in page and "Ensemble" in page and "SMA" not in page and "balance" not in page.lower().replace("balances or account", "")
    with pytest.raises(JournalError, match="Why are you making this change"):
        d.prompted_entry(decision_date="2026-12-08", fund="G", reason="  short ", confidence=0.5)
    e = d.prompted_entry(decision_date="2026-12-08", fund="G", reason="Rebalancing to my written plan.", confidence=0.5)
    assert e["id"].startswith("journal-") and e["reason"] == "Rebalancing to my written plan."


def test_write_addon_pages(reflection, tmp_path):
    names = d.write_addon_pages(tmp_path, reflection=reflection, scoreboard=[])
    assert "today-card.pdf" in names and all((tmp_path / n).exists() for n in names)
