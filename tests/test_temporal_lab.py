from __future__ import annotations

import hashlib
import json

import pytest
from typer.testing import CliRunner

from tsppredictor.cli import app
from tsppredictor.temporal_lab import (
    compare_replays,
    evidence_status,
    gap_timeline,
    lint_import,
    revision_docket,
    revisions,
    temporal_snapshot,
)


def obs(value, available="2020-01-09T12:30:00Z", published="2020-01-09T12:30:00Z"):
    return {"series": "toy-index", "period": "2019-12-31", "value": value,
            "published_at": published, "available_at": available}


def test_165_archive_revisions_cannot_replace_first_print_early():
    initial = obs(82)
    revised = obs(99, "2020-02-03T13:30:00Z")
    late = obs(51, "2020-05-01T13:00:00Z")
    got = revisions([revised, late, initial], "2020-02-03T13:29:59Z", "2020-02-03T13:30:00Z")
    assert got["changes"] == [{"series": "toy-index", "period": "2019-12-31",
                               "before": 82, "after": 99, "available_at": "2020-02-03T13:30:00Z",
                               "published_at": "2020-01-09T12:30:00Z"}]


def test_170_disconnected_corrupt_and_verified_evidence(tmp_path):
    source = tmp_path / "copy.csv"
    wanted = hashlib.sha256(b"original").hexdigest()
    assert evidence_status(None, wanted) == {"status": "link-only", "verified": False}
    assert evidence_status(source, wanted) == {"status": "missing", "verified": False}
    source.write_bytes(b"revised")
    assert evidence_status(source, wanted)["status"] == "digest-mismatch"
    source.write_bytes(b"original")
    assert evidence_status(source, wanted) == {"status": "verified", "verified": True, "sha256": wanted}


def test_171_cli_cutoff_diff_changes_only_available_values(tmp_path):
    fixture = tmp_path / "input.json"
    initial = obs(3)
    fixture.write_text(json.dumps({"observations": [initial, obs(4, "2020-01-10T05:01:00-07:00"),
                                                    dict(initial, series="stable", value=30)],
                                   "before": "2020-01-10T12:00:59Z", "after": "2020-01-10T12:01:00Z"}))
    original = fixture.read_bytes()
    proc = CliRunner().invoke(app, ["temporal-lab", "171", str(fixture)])
    assert proc.exit_code == 0, proc.output
    got = json.loads(proc.stdout)
    assert [(x["series"], x["before"], x["after"]) for x in got["changes"]] == [("toy-index", 3, 4)]
    assert got["cutoff_before"] == "2020-01-10T12:00:59Z" and got["cutoff_after"] == "2020-01-10T12:01:00Z"
    assert fixture.read_bytes() == original


def test_177_session_coverage_uses_supplied_calendar_and_reports_conflicts():
    got = gap_timeline("2023-12-22", "2023-12-27", ["2023-12-22", "2023-12-26", "2023-12-27"],
                       ["2023-12-22", "2023-12-24", "2023-12-27"])
    assert [(r["session"], r["status"]) for r in got] == list(zip(
        ["2023-12-22", "2023-12-23", "2023-12-24", "2023-12-25", "2023-12-26", "2023-12-27"],
        ["observed", "weekend", "unexpected-observation", "calendar-closed", "missing-source", "observed"],
    ))


def test_181_citation_vintage_cutoff_handles_cross_zone_boundary_and_rejects_lies():
    initial = obs(10)
    later = obs(11, "2020-02-02T10:00:00+01:00")
    assert temporal_snapshot([later, initial], "2020-01-09T07:29:59-05:00") == []
    assert temporal_snapshot([later, initial], "2020-01-09T07:30:00-05:00") == [initial]
    assert temporal_snapshot([later, initial], "2020-02-02T09:00:00Z") == [later]
    with pytest.raises(ValueError, match="original publication"):
        temporal_snapshot([initial, dict(later, published_at="2020-01-08T01:30:00Z")], "2020-03-01T13:30:00Z")
    with pytest.raises(ValueError, match="timezone"):
        temporal_snapshot([initial], "2020-03-01T13:30:00")
    with pytest.raises(ValueError, match="ambiguous"):
        temporal_snapshot([initial, dict(initial, value=20)], "2020-03-01T13:30:00Z")


def test_182_lint_reports_cells_for_malformed_rows():
    rows = [{"series": "x", "period": "2024-01-02", "unit": "price", "value": "1"},
            {"series": "x", "period": "2024-01-02", "unit": "bps maybe", "value": None},
            {"series": "x", "period": "20240103", "unit": "percent", "value": "NaN"},
            {"series": "y", "period": "2024-01-01", "unit": "basis-points", "value": "4"}]
    assert [(x["line"], x["column"], x["rule"]) for x in lint_import(rows)] == [
        (3, "period", "strictly-increasing-within-series"), (3, "unit", "explicit-supported-unit-required"),
        (3, "value", "finite-explicit-value-required"), (4, "period", "canonical-date-required"),
        (4, "value", "finite-explicit-value-required"),
    ]


def test_185_csv_docket_keeps_source_lines_on_reordering_and_quotes():
    before = 'series,period,value\na,2024-01-01,"1, left"\nb,2024-01-02,3\n'
    after = 'series,period,value\nb,2024-01-02,3\na,2024-01-01,"2, right"\n'
    assert revision_docket(before, after) == [{"series": "a", "period": "2024-01-01", "column": "value",
                                              "before": "1, left", "after": "2, right",
                                              "before_line": 2, "after_line": 3}]
    with pytest.raises(ValueError, match="duplicate"):
        revision_docket(before, after + "b,2024-01-02,4\n")


def test_190_replay_comparison_blocks_mismatched_denominator_or_recipe():
    a = {"score": 0.25, "metric": "return", "unit": "fraction", "sample_sha256": "a" * 64,
         "comparator_recipe": {"label": "equal toy weights", "rebalance": "monthly"}}
    b = dict(a, score=0.5)
    assert compare_replays(a, b) == {"compatible": True, "different": [], "missing": [], "delta": 0.25}
    assert compare_replays(a, dict(b, sample_sha256="b" * 64, comparator_recipe={"label": "toy"})) == {
        "compatible": False, "different": ["sample_sha256", "comparator_recipe"], "missing": [], "delta": None}
    assert compare_replays(a, {"score": 0.7})["missing"] == ["metric", "unit", "sample_sha256", "comparator_recipe"]


@pytest.mark.parametrize("cutoff", ["2020-03-01T13:30:00Z", "bad"])
def test_cli_fail_closed_on_invalid_cutoff_or_invalid_payload(tmp_path, cutoff):
    fixture = tmp_path / "input.json"
    fixture.write_text(json.dumps({"observations": [obs(float("nan"))], "cutoff": cutoff}))
    proc = CliRunner().invoke(app, ["temporal-lab", "181", str(fixture)])
    assert proc.exit_code == 2
    assert "Fixture rejected" in proc.output


def cli_item(item, payload, tmp_path):
    fixture = tmp_path / "case.json"
    fixture.write_text(json.dumps(payload))
    result = CliRunner().invoke(app, ["temporal-lab", str(item), str(fixture)])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_162_posting_and_rejected_requests_have_separate_reason_codes(tmp_path):
    sessions = [f"2023-08-{d:02}" for d in (1, 2, 3, 4, 7, 8)]
    attempts = [{"requested_at": f"2023-08-0{d}T{h}:00:00-04:00", "target": target}
                for (d, h, target) in [(1, "10", "C"), (1, "13", "S"), (3, "09", "I"), (4, "10", "G"), (7, "10", "G")]]
    got = cli_item(162, {"sessions": sessions, "attempts": attempts}, tmp_path)
    assert got["mode"] == "educational-hypothetical"
    assert [(x["posting_date"], x["reason_code"], x["unrestricted_used"]) for x in got["attempts"]] == [
        ("2023-08-01", "posted-unrestricted", 1), ("2023-08-02", "posted-unrestricted", 2),
        ("2023-08-03", "monthly-limit", 2), ("2023-08-04", "posted-g-only", 2),
        ("2023-08-07", "unchanged", 2)]


def test_163_exports_observation_decision_and_trade_assumption_across_holiday(tmp_path):
    got = cli_item(163, {"sessions": ["2023-12-22", "2023-12-26", "2023-12-27", "2023-12-28"],
                         "assumed_signals": [{"observed": "2023-12-22", "processing_sessions": 2}]}, tmp_path)
    assert got == [{"observed": "2023-12-22", "processing_sessions": 2,
                    "decision": "2023-12-27", "assumed_trade": "2023-12-28"}]


def test_164_proxy_control_keeps_labels_even_when_excluded(tmp_path):
    points = [{"date": "2024-01-02", "series": "x", "source": "sample A", "kind": "proxy", "value": 11},
              {"date": "2024-01-03", "series": "x", "source": "sample B", "kind": "fund", "value": 12},
              {"date": "2024-01-04", "series": "x", "source": "sample A", "kind": "proxy", "value": 13}]
    got = cli_item(164, {"points": points}, tmp_path)
    assert [(r["source"], r["kind"], r["included"]) for r in got] == [
        ("sample A", "proxy", False), ("sample B", "fund", True), ("sample A", "proxy", False)]
    assert all(r["included"] for r in cli_item(164, {"points": points, "include_proxies": True}, tmp_path))


def test_169_validation_window_no_date_overlap(tmp_path):
    fit = ["2021-01-01", "2021-03-31"]
    test = ["2021-04-01", "2021-06-30"]
    data = {"training": fit, "evaluation": test, "snapshot": "2021-07-01"}
    assert cli_item(169, data, tmp_path)["evaluation"] == test
    data["training"] = [fit[0], test[0]]
    fixture = tmp_path / "overlap.json"
    fixture.write_text(json.dumps(data))
    out = CliRunner().invoke(app, ["temporal-lab", "169", str(fixture)])
    assert out.exit_code == 2 and "overlapping" in out.output


def test_172_three_drawdowns_include_end_censored_episode(tmp_path):
    dates = [f"2024-01-{n:02}" for n in (2, 3, 4, 5, 8, 9, 10, 11, 12)]
    got = cli_item(172, {"sessions": dates, "values": [100, 85, 70, 100, 75, 100, 80, 70, 95],
                         "threshold": 0.12}, tmp_path)
    assert [(d["trough"], d["recovered"], d["sessions_to_recover"], d["depth"]) for d in got] == [
        ("2024-01-04", "2024-01-05", 1, -0.3), ("2024-01-08", "2024-01-09", 1, -0.25),
        ("2024-01-11", None, None, -0.3)]


def test_184_compound_reference_reports_explicit_original_denominator(tmp_path):
    out = cli_item(184, {"intervals": [
        {"return_ratio": 0.25, "elapsed_periods": 4, "periods_in_year": 12, "label": "toy quarterly"},
        {"return_ratio": -0.19, "elapsed_periods": 24, "periods_in_year": 12, "label": "toy two years"},
    ]}, tmp_path)
    assert [(r["label"], r["from_periods"], r["to_periods"]) for r in out] == [
        ("toy quarterly", 4, 12), ("toy two years", 24, 12)]
    assert [r["value"] for r in out] == pytest.approx([1.25 ** 3 - 1, 0.81 ** 0.5 - 1])


def test_187_leave_one_out_matches_literal_toy_scenarios(tmp_path):
    result = cli_item(187, {"series": {"a": 2, "b": 3, "c": 10}}, tmp_path)
    assert result["reference"] == 5
    assert [(r["excluded"], r["estimate"]) for r in result["scenarios"]] == [("a", 6.5), ("b", 6), ("c", 2.5)]


def test_188_hash_descriptors_verified_externally_and_no_secret_contents(tmp_path):
    import subprocess

    specimen = tmp_path / "illustrative.json"
    descriptor = b'{"placeholder":"data intentionally not exported"}'
    specimen.write_bytes(descriptor)
    got = cli_item(188, {"files": ["illustrative.json"]}, tmp_path)
    oracle = subprocess.run(["shasum", "-a", "256", str(specimen)], check=True, capture_output=True, text=True)
    assert got["files"] == [{"path": "illustrative.json", "size_bytes": len(descriptor),
                              "sha256": oracle.stdout.split()[0]}]
    assert "placeholder" not in json.dumps(got)


def test_189_tax_story_uses_exact_cent_arithmetic_and_fictional_label(tmp_path):
    result = cli_item(189, {"gross_cents": 937, "rates_bp": [1250, 2250]}, tmp_path)
    assert [(r["tax_cents"], r["arithmetic_remainder_cents"]) for r in result["examples"]] == [(117, 820), (211, 726)]
    assert "Fictional" in result["label"] and "not tax advice" in result["label"]


@pytest.mark.parametrize("path", ["../outside.csv", "/etc/passwd", "outside-link.csv"])
def test_170_cli_scope_rejects_relative_escape_absolute_and_symlink(tmp_path, path):
    folder = tmp_path / "lab"
    folder.mkdir()
    (tmp_path / "outside.csv").write_bytes(b"not permitted")
    (folder / "outside-link.csv").symlink_to(tmp_path / "outside.csv")
    fixture = folder / "case.json"
    fixture.write_text(json.dumps({"path": path, "expected": "a" * 64}))
    out = CliRunner().invoke(app, ["temporal-lab", "170", str(fixture)])
    assert out.exit_code == 2 and "Fixture rejected" in out.output


def test_166_units_match_axis_table_and_tooltip(tmp_path):
    got = cli_item(166, {"value": 1.25, "source_unit": "percent", "display_unit": "basis-points"}, tmp_path)
    assert got["value"] == 125 and got["axis_unit"] == got["table_unit"] == "basis-points"
    assert got["tooltip"] == "125 basis-points (input: 1.25 percent)"


def test_167_no_interpolation_or_gap_spanning_returns(tmp_path):
    dates = [f"2024-01-{n:02}" for n in (2, 3, 4, 5, 8)]
    got = cli_item(167, {"sessions": dates, "values": {dates[0]: 10, dates[3]: 20, dates[4]: 25}}, tmp_path)
    assert [r["price"] for r in got] == [10, None, None, 20, 25]
    assert [r["return_ratio"] for r in got] == [None, None, None, None, 0.25]


@pytest.mark.parametrize("name,rule", [("Frozen daily", "daily"), ("Frozen monthly", "monthly"), ("No rebalance", "none")])
def test_168_comparator_recipe_is_in_export(tmp_path, name, rule):
    got = cli_item(168, {"comparator_id": "toy", "label": name, "weights": {"A": 0.2, "B": 0.8},
                         "rebalance": rule, "evaluated": ["2000-01-03", "2000-01-04"]}, tmp_path)
    assert got["comparator_recipe"] == {"id": "toy", "name": name, "rebalance": rule, "weights": {"A": 0.2, "B": 0.8}}
    assert got["sessions"] == 2


def test_173_definitions_are_unmodified_and_diverge_at_boundary(tmp_path):
    defs = [{"name": "A", "threshold": 3}, {"name": "B", "threshold": 4}]
    result = cli_item(173, {"points": {"2024-01-02": 3}, "definitions": defs}, tmp_path)
    assert result["definitions"] == defs
    assert result["observations"] == [{"session": "2024-01-02", "statuses": {"A": "at-or-above", "B": "below"}}]


def test_180_lags_match_hand_calculated_inclusive_quantiles(tmp_path):
    got = cli_item(180, {"windows": {"A": [10, 0, 2, 6, 4], "B": [1, 1, 1, 1]}}, tmp_path)
    assert [(r["reference_window"], r["sample_count"], r["median"], r["q25"], r["q75"]) for r in got["windows"]] == [
        ("A", 5, 4, 2, 6), ("B", 4, 1, 1, 1)]


def test_183_archive_dated_rules_but_no_current_claim(tmp_path):
    rows = [{"rule": "demo-transfer-cutoff", "assumption": "fictional 10:00 a.m.",
             "source_date": "2020-02-05", "effective_date": "2020-02-07", "citation": "https://www.tsp.gov/"}]
    got = cli_item(183, {"as_of": "2020-02-07", "rules": rows}, tmp_path)
    assert got["rules"] == rows and "not verified" in got["label"]
    fixture = tmp_path / "bad.json"
    fixture.write_text(json.dumps({"as_of": "2020-02-06", "rules": rows}))
    result = CliRunner().invoke(app, ["temporal-lab", "183", str(fixture)])
    assert result.exit_code == 2 and "future citation or effective date" in result.output


def test_198_same_bounded_snapshot_under_two_aliases(tmp_path):
    pytest.importorskip("duckdb")
    (tmp_path / "f.csv").write_text("series,period,value\nB,2024-01-05,2\nA,2024-01-04,1.125\n")
    a = cli_item(198, {"path": "f.csv", "alias": "one"}, tmp_path)
    b = cli_item(198, {"path": "f.csv", "alias": "two"}, tmp_path)
    assert (a["alias"], b["alias"]) == ("one", "two")
    assert a["rows"] == b["rows"] == [{"series": "A", "period": "2024-01-04", "value": 1.125},
                                      {"series": "B", "period": "2024-01-05", "value": 2.0}]
    fixture = tmp_path / "unsafe.json"
    fixture.write_text(json.dumps({"path": "f.csv", "alias": "DROP TABLE x"}))
    assert CliRunner().invoke(app, ["temporal-lab", "198", str(fixture)]).exit_code == 2


def artifact(item, suffix, fixture, tmp_path):
    source = tmp_path / "case.json"
    source.write_text(json.dumps(fixture))
    dest = tmp_path / f"out.{suffix}"
    args = ["temporal-lab", str(item), str(source), "--output", str(dest)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    captured = dest.read_bytes()
    assert hashlib.sha256(captured).hexdigest() == json.loads(result.stdout)["sha256"]
    again = CliRunner().invoke(app, args)
    assert again.exit_code == 2 and captured == dest.read_bytes()
    return dest, json.loads(result.stdout)


def test_199_independently_reopens_svg_and_verifies_denominator(tmp_path):
    from xml.etree import ElementTree

    pytest.importorskip("matplotlib")
    labels = ["2024-01-02", "2024-01-04", "2024-01-05"]
    p, result = artifact(199, "svg", {"sessions": labels, "prices": [10, 15, 5]}, tmp_path)
    tree = ElementTree.parse(p)
    visible = [n.text for n in tree.iter("{http://www.w3.org/2000/svg}text")]
    assert set(labels + ["Change from first sample (%)"]) <= set(visible)
    assert result["denominator"] == 10 and result["values"] == pytest.approx([0, 50, -50])


def test_200_independent_arrow_open_checks_exact_high_precision(tmp_path):
    from datetime import date
    from decimal import Decimal

    ipc = pytest.importorskip("pyarrow.ipc")
    p, receipt = artifact(200, "arrow", {"rows": [
        {"date": "2000-01-01", "value": "1234567890.12345678", "unit": "index"},
        {"date": "2000-02-29", "value": "-0.00000001", "unit": "percent"}]}, tmp_path)
    reopened = ipc.open_file(str(p)).read_all()
    assert receipt["types"] == {"date": "date32[day]", "value": "decimal128(18, 8)", "unit": "string"}
    assert reopened.to_pylist() == [
        {"date": date(2000, 1, 1), "value": Decimal("1234567890.12345678"), "unit": "index"},
        {"date": date(2000, 2, 29), "value": Decimal("-0.00000001"), "unit": "percent"}]


@pytest.mark.parametrize("seed", [321, 891, 46, 27, 82])
def test_advanced_vintage_replay_against_independent_event_log_oracle(seed):
    import random
    from datetime import UTC, datetime, timedelta

    start = datetime(2020, 1, 1, 12, 0, tzinfo=UTC)
    rng = random.Random(seed)
    records, event_log = [], {}
    for k in range(26):
        series = f"series-{k:02}"
        delays = sorted(rng.sample(range(1, 100), 4))
        vintages = []
        for n, delay in enumerate(delays):
            t = start + timedelta(hours=delay)
            vintages.append((t, n * 10 + k))
        event_log[series] = vintages
        for t, value in vintages:
            records.append(dict(obs(value, t.isoformat(), vintages[0][0].isoformat()), series=series))
    rng.shuffle(records)
    for hour in range(102):
        cutoff = start + timedelta(hours=hour)
        actual = temporal_snapshot(records, cutoff.isoformat())
        expected = {}
        for series, events in event_log.items():
            for when, value in events:
                if when <= cutoff:
                    expected[series] = value
        assert {r["series"]: r["value"] for r in actual} == expected


def test_185_physical_start_line_is_preserved_across_blank_and_multiline_rows():
    before = 'series,period,value\n\na,2024-01-01,"a\nb"\nq,2024-01-03,6\n'
    after = 'series,period,value\na,2024-01-01,"a\nc"\n\nq,2024-01-03,7\n'
    got = revision_docket(before, after)
    assert [(r["series"], r["before_line"], r["after_line"]) for r in got] == [("a", 3, 2), ("q", 5, 5)]
