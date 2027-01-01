"""Dec 7 idea pack, on the bundled real snapshot where it can; journal files live in tmp_path."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from tsppredictor import FUNDS
from tsppredictor import dec07_pack as d
from tsppredictor.data.snapshot import load_snapshot
from tsppredictor.journal import JournalError, append_entry, make_interchange, read_journal


@pytest.fixture(scope="module")
def snap():
    return load_snapshot()


def _journal(tmp_path):
    j = tmp_path / "journal.jsonl"
    for i, fund in enumerate("GCS"):
        append_entry(j, {"id": f"e{i}", "date": f"2026-0{i + 1}-05", "fund": fund, "reason": f"reason {i}", "confidence": 0.5, "tags": ["news"] if i else ["ift-limit", "news"]})
    other = [dict(r) for r in read_journal(j)]
    other[0]["reason"] = "changed elsewhere"
    other[1]["confidence"] = 0.9
    other.append({"id": "e9", "date": "2026-04-01", "fund": "F", "reason": "new", "confidence": 0.2})
    x = tmp_path / "in.json"
    x.write_text(json.dumps(make_interchange(other)))
    return j, x


def test_conflicts_side_by_side_and_resolve(tmp_path):
    j, x = _journal(tmp_path)
    before = j.read_text()
    cs = d.journal_conflicts(j, x)
    assert [c["id"] for c in cs] == ["e0", "e1"] and cs[0]["fields"] == ["reason"] and cs[1]["fields"] == ["confidence"]
    assert j.read_text() == before  # F1 writes nothing
    page = d.conflict_side_by_side(cs)
    assert "Keep local" in page and "Take incoming" in page and "class=diff" in page and "--take e0" in page
    with pytest.raises(JournalError):
        d.resolve_conflicts(j, x, ["nope"])
    assert j.read_text() == before
    r = d.resolve_conflicts(j, x, ["e1"])
    assert r["taken"] == 1 and r["kept"] == 1 and r["backup"]
    rows = {e["id"]: e for e in read_journal(j)}
    assert rows["e1"]["confidence"] == 0.9 and rows["e0"]["reason"] == "reason 0" and "e9" not in rows
    assert d.resolve_conflicts(j, x, []) == {"taken": 0, "kept": 1, "backup": None}


def test_tag_cloud(tmp_path):
    j, _ = _journal(tmp_path)
    cloud = d.tag_cloud_html(read_journal(j))
    assert "href='#tag-news'" in cloud and "font-size:32px" in cloud and "font-size:12px" in cloud
    assert "No tags" in d.tag_cloud_html([])


def test_first_print_status_and_labels(tmp_path):
    rows = d.first_print_status(tmp_path)
    assert {r["vintage"] for r in rows} == {"revised"}
    pd.DataFrame({"month": ["2026-08", "2026-09"], "value": [1.0, 2.0], "first_published": ["x", "y"]}).to_csv(tmp_path / "CPIAUCSL_first_print.csv", index=False)
    labels = d.vintage_labels(d.first_print_status(tmp_path))
    assert labels == {"cpi_u_sa": "first-print", "unemployment_rate_sa": "revised"}


def test_pointblank_link_real_prices(snap, tmp_path):
    r = d.pointblank_report_html(snap.daily[list(FUNDS)], tmp_path)
    assert r["link"] == "data-validation.html" and (tmp_path / "data-validation.html").exists()
    assert "Data validation report" in r["footer"]


def test_news_health_panel():
    now = datetime(2026, 12, 7, 15, tzinfo=UTC)
    cache = {"schema_version": 1, "feeds": {"fed": {"retrieved_at": (now - timedelta(hours=1)).isoformat(), "rows": []},
                                             "bls": {"retrieved_at": (now - timedelta(days=5)).isoformat(), "rows": []}}}
    rows = {r["feed"]: r["status"] for r in d.news_health_panel(cache, now)["rows"]}
    assert rows == {"Federal Reserve": "fresh", "Bureau of Labor Statistics": "stale"}
    assert {r["status"] for r in d.news_health_panel(None, now)["rows"]} == {"failing"}


def test_quarter_note_real(snap):
    from tsppredictor.reflection import benchmark_snapshot

    bench = benchmark_snapshot(snap.monthly, "2026-10-05")
    assert bench["month"] == "2026-09"
    assert d.benchmark_quarter_note(bench, 60) == "Benchmark comparisons use 2026-09, the Q3 (Sep 30) 2026 quarter close. The next quarter close is 60 TSP business days away."
    assert "not a quarter close" in d.benchmark_quarter_note({"month": "2026-08"})
    assert "No complete" in d.benchmark_quarter_note(None)


def test_localsend_named_devices(tmp_path):
    assert d.localsend_targets(tmp_path) == []
    d.save_localsend_device(tmp_path, "MacBook", "192.168.4.20")
    d.save_localsend_device(tmp_path, "iPhone", "192.168.4.21", 53318)
    d.save_localsend_device(tmp_path, "macbook", "192.168.4.22")  # same name, case-insensitive: replaced
    assert [(r["name"], r["host"]) for r in d.localsend_targets(tmp_path)] == [("iPhone", "192.168.4.21"), ("macbook", "192.168.4.22")]
    with pytest.raises(ValueError):
        d.save_localsend_device(tmp_path, "Cloud", "8.8.8.8")
    with pytest.raises(ValueError):
        d.save_localsend_device(tmp_path, "../x", "192.168.4.2")
    assert d.resolve_localsend_device(tmp_path, "IPHONE")["port"] == 53318
    assert d.resolve_localsend_device(tmp_path, "10.0.0.5")["host"] == "10.0.0.5"


def test_backup_retention_dry_run_then_apply(tmp_path):
    j = tmp_path / "journal.jsonl"
    j.write_text("{}\n")
    for i in range(25):
        (tmp_path / f"journal.jsonl.20261201T0000{i:02d}Z.bak").write_text("x")
    dry = d.prune_journal_backups(j, keep=20)
    assert dry["would_prune"] == 5 and not dry["applied"] and len(d.journal_backups(j)) == 25
    assert dry["files"][0] == "journal.jsonl.20261201T000004Z.bak"
    done = d.prune_journal_backups(j, keep=20, apply=True)
    assert done["pruned"] == 5 and len(d.journal_backups(j)) == 20 and j.exists()
    with pytest.raises(ValueError):
        d.prune_journal_backups(j, keep=0)


def test_monthly_ritual_and_lessons(snap, tmp_path):
    entries = [{"id": "a", "date": "2026-08-03", "fund": "C", "reason": "test", "confidence": 0.6}]
    page = d.monthly_ritual_page(entries, snap.daily[list(FUNDS)], "2026-08")
    assert "2026-08-03 C" in page and "tsp lesson 2026-08" in page
    d.record_lesson(tmp_path, "2026-08", "Wait for the data.")
    assert d.read_lessons(tmp_path)[0]["lesson"] == "Wait for the data."
    with pytest.raises(ValueError):
        d.record_lesson(tmp_path, "Aug", "x")
    assert "Earlier lessons" in d.monthly_ritual_page(entries, snap.daily[list(FUNDS)], "2026-09", d.read_lessons(tmp_path))


def test_report_archive(tmp_path):
    dist = tmp_path / "dist"
    (dist / "data").mkdir(parents=True)
    (dist / "data" / "build-manifest.json").write_text(json.dumps({"data_as_of": "2026-10-05", "source": {"revision": "abcdef1234"}}))
    (dist / "data" / "provenance.json").write_text(json.dumps({"verified": False, "problems": ["changed: index.html"]}))
    a = d.archive_build(dist, tmp_path / "arch")
    b = d.archive_build(dist, tmp_path / "arch")
    assert a["archived"].endswith("2026-10-05_abcdef12") and b["archived"].endswith("-2")
    rows = d.archive_index(tmp_path / "arch")
    assert len(rows) == 2 and rows[0]["verified"] is False and "changed: index.html" in rows[0]["problems"]
    assert "FAILED" in d.archive_browser_page(tmp_path / "arch")


def test_first_print_vs_revised(snap):
    assert not d.first_print_vs_revised(snap.bls, {})["available"]
    fp = {"CPIAUCSL": pd.DataFrame({"month": ["2026-07", "2026-08"], "value": [320.0, 321.0]})}
    bls = pd.DataFrame({"month": ["2026-07", "2026-08"], "cpi_u_sa": [320.5, 321.0], "unemployment_rate_sa": [4.1, 4.2]})
    r = d.first_print_vs_revised(bls, fp)
    assert r["rows"][0]["revision"] == 0.5 and r["months_revised"] == 1
    assert "1 of 2 months" in d.first_print_vs_revised_page(r)


def test_data_quality_dashboard(snap):
    r = d.data_quality_dashboard(snap.daily[list(FUNDS)], None, None, datetime(2026, 12, 7, tzinfo=UTC))
    areas = {x["area"]: x["status"] for x in r["rows"]}
    assert areas["Build manifest"] == "not built" and areas["News feeds"] == "check" and areas["Price validation"] in ("ok", "FAIL")


def test_rule_diff_watcher_real_snapshot(tmp_path):
    from tsppredictor.paths import snapshot_dir

    saved = snapshot_dir() / "rules" / "ecfr_5cfr1601.32_2026-10-06.txt"
    text = saved.read_text()
    (tmp_path / "ecfr_5cfr1601.32_2026-12-07.txt").write_text(text)
    (tmp_path / "tsp_how-to-change-your-tsp-investments_2026-12-07.txt").write_text(text[:200] + "\nNEW SENTENCE\n")
    (tmp_path / "brand_new_rule_2026-12-07.txt").write_text("x")
    rows = {r["name"]: r for r in d.watch_rule_snapshots(tmp_path)}
    assert rows["ecfr_5cfr1601.32.txt"]["changed"] is False
    changed = rows["tsp_how-to-change-your-tsp-investments.txt"]
    assert changed["changed"] and changed["added"] >= 1 and "+NEW SENTENCE" in changed["diff"]
    assert rows["brand_new_rule_2026-12-07.txt"]["changed"] is None


def test_contribution_change():
    r = d.contribution_change_per_paycheck(400_000, 5, 10, paychecks_left=10, ytd_cents=2_100_000)
    assert r["change_per_paycheck_cents"] == 20_000 and r["projected_year_cents"] == 2_500_000 and r["over_limit"]
    assert not d.contribution_change_per_paycheck(400_000, 5, 6)["over_limit"]
    with pytest.raises(ValueError):
        d.contribution_change_per_paycheck(1, 5, 120)


def test_retirement_countdown():
    r = d.retirement_countdown(date(2030, 6, 30), today=date(2026, 12, 7))
    assert r["days_left"] == (date(2030, 6, 30) - date(2026, 12, 7)).days
    assert r["milestones"][0]["milestone"] == "1 year out" and r["milestones"][0]["date"] == "2029-06-30"


def test_correlation_real(snap):
    m = d.fund_correlation_matrix(snap.daily[list(FUNDS)], 252)
    assert m["sessions"] == 252 and m["matrix"]["C"]["C"] == 1.0
    assert m["matrix"]["C"]["S"] > 0.7 and abs(m["matrix"]["G"]["C"]) < 0.3
    full = d.fund_correlation_matrix(snap.daily[list(FUNDS)])
    assert full["start"] < "2024-10-30" and full["matrix"]["I"]["C"] is not None
    page = d.correlation_explorer_page(snap.daily[list(FUNDS)])
    assert page.count("<table>") == 3 and "post-2024" in page


def test_write_addon_pages(snap, tmp_path):
    names = d.write_addon_pages(tmp_path, prices=snap.daily[list(FUNDS)], entries=[], user_dir=tmp_path, month="2026-09", bls=snap.bls,
                                first_print={}, now=datetime(2026, 12, 7, tzinfo=UTC), news_cache=None, dist=None)
    assert len(names) == 5 and all((tmp_path / n).exists() for n in names)
