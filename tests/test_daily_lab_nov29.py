import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
from zipfile import ZipFile

from tsppredictor import daily_lab as lab

FIXTURE = Path(__file__).parent / "fixtures/daily_lab/workbench.json"
JOBS = lab.load(FIXTURE)[0]


def run(n):
    return lab.run(n, JOBS[str(n)])


class DailyLabTests(TestCase):
    def test_161_archive_verified_and_tampering_detected(self):
        self.assertTrue(run(161)["ok"])
        with TemporaryDirectory() as out:
            archive = Path(out) / "fixture.zip"
            digest = lab.digest(b"example")
            for payload, expected in ((b"example", True), (b"tampered", False)):
                with ZipFile(archive, "w") as z:
                    z.writestr("MANIFEST.csv", f"path,sha256_16\nprices.csv,{digest[:16]}\n")
                    z.writestr("prices.csv", payload)
                result = lab.zip_input_audit(
                    archive, {"prices.csv": digest, "optional.csv": {"omission": "not installed"}}
                )
                self.assertEqual(result["ok"], expected)
            with ZipFile(archive, "w") as z:
                z.writestr("../prices.csv", b"unsafe")
            with self.assertRaises(ValueError):
                lab.zip_input_audit(archive, {})

    def test_162_no_retroactive_change(self):
        params = JOBS["162"]
        result = run(162)
        self.assertEqual(result[0]["observations"], [])
        self.assertEqual(result[1]["observations"][0]["value"], 1.0)
        self.assertEqual(result[1], lab.historical_join(params["rows"][:1], [params["dates"][1]])[0])
        self.assertEqual(result[2]["observations"][0]["value"], 1.5)

    def test_163_small_sample_counts(self):
        self.assertEqual(run(163)["observations"], 8)
        self.assertIsNone(run(163)["shown_score"])
        self.assertIsNotNone(lab.cohort(0.345555, 30)["shown_score"])

    def test_164_benchmark_cannot_silently_change_in_a_view(self):
        a = run(164)
        b = dict(id="other", label="Other benchmark", revision="v1")
        with self.assertRaises(ValueError):
            lab.benchmark(a["view"], b, previous=a)
        self.assertEqual(lab.benchmark("other-view", b, previous=a)["benchmark_id"], "other")

    def test_165_open_closed_missing_unknown_are_distinct(self):
        self.assertEqual(
            [r["status"] for r in run(165)],
            [
                "present",
                "scheduled_non_session",
                "missing_expected_observation",
                "present",
                "unknown_outside_calendar_coverage",
            ],
        )

    def test_166_atomic_publish_pins_a_complete_generation(self):
        with TemporaryDirectory() as out:
            one = {"snapshot_date": "2000-01-01", "plots": [{"label": "A"}]}
            two = {"snapshot_date": "2000-02-01", "plots": [{"label": "B"}]}
            a = lab.pin_snapshot(out, one)
            (Path(out) / "incomplete.tmp").write_text("{")
            self.assertEqual(lab.pin_snapshot(out), {"generation": a, "bundle": one})
            b = lab.pin_snapshot(out, two)
            self.assertNotEqual(a, b)
            self.assertEqual(lab.pin_snapshot(out), {"generation": b, "bundle": two})
            self.assertEqual(lab.load(Path(out) / (a + ".json"))[0], one)

    def test_167_bounds_and_exclusions(self):
        for pre, post in ((1, 1), (2, 4), (3, 2), (4, 5), (5, 3)):
            item = lab.phases("2000-02-01", pre, post, [{"date": "2000-01-31", "reason": "supply gap"}])
            self.assertEqual(item["pre"][1], "2000-01-31")
            self.assertEqual(item["post"][0], "2000-02-02")
            self.assertEqual(item["excluded"][0]["reason"], "supply gap")
        self.assertEqual(run(167)["offset_unit"], "calendar_days")

    def test_168_training_labels_are_in_chart_spec(self):
        self.assertEqual(
            run(168)["title"]["subtitle"],
            [
                "Training 2000-01-01 to 2000-01-02",
                "Evaluation 2000-02-01 to 2000-02-15",
                "Snapshot 2000-02-20",
            ],
        )
        with self.assertRaises(ValueError):
            lab.temporal_label(["2000-01-01", "2000-02-02"], ["2000-02-01", "2000-02-15"], "2000-02-20")

    def test_169_iso_machine_date_ignores_display_locale(self):
        uk, us = run(169), lab.machine_dates(JOBS["169"]["values"], "US")
        self.assertEqual(uk["comparison"], us["comparison"])
        self.assertNotEqual(uk["display"], us["display"])
        with self.assertRaises(ValueError):
            lab.isoday("02/01/2000")

    def test_170_label_only_change(self):
        a = JOBS["170"]["scenario"]
        b = run(170)
        self.assertEqual({k for k in a if a[k] != b[k]}, {"label"})

    def test_171_settings_hash_and_three_differences(self):
        self.assertEqual(len(run(171)["change_set"]), 3)
        packed = JOBS["171"]
        with self.assertRaises(ValueError):
            lab.method_diff({**packed["left"], "settings": {"take": 1}}, packed["right"])

    def test_172_probability_is_not_a_return(self):
        self.assertIn("not a 60% return", run(172)["probability"])

    def test_173_lineage_is_linked_or_unknown(self):
        self.assertEqual([r["status"] for r in run(173)], ["linked", "unknown"])
        self.assertEqual(run(173)[0]["provenance"]["vintage_id"], "first")

    def test_174_missing_is_null_with_dependencies(self):
        self.assertEqual(
            run(174), [{"date": "2000-02-01", "value": None, "affected": ["plot-1", "cohort-a"]}]
        )

    def test_175_as_of_releases_are_visible_only_after_publication(self):
        self.assertEqual([r["revision"] for r in run(175)], ["first"])

    def test_176_rejects_mixed_units_before_compare(self):
        self.assertEqual(run(176), "ratio")
        with self.assertRaises(ValueError):
            lab.guard_units([{**JOBS["176"]["rows"][0], "unit": "bps"}], "ratio")

    def test_177_provenance_distinguishes_restatement_from_first_release(self):
        result = run(177)
        self.assertEqual([r["change"] for r in result], ["source_revision", "first_publication"])
        self.assertEqual(result[0]["after"]["reason"], "retrospective correction")

    def test_178_bootstrap_reproducible_with_disclosure(self):
        result = run(178)
        self.assertEqual(result, run(178))
        self.assertIn("fictional", result["method"])
        self.assertLess(result["interval"][0], result["interval"][1])

    def test_179_never_copies_paths_or_contents(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "private.txt"
            p.write_text("private-secret-value")
            r = lab.private_folder(root)
            self.assertFalse(r["included_in_export"])
            self.assertNotIn(root, json.dumps(r))
            self.assertNotIn("private-secret-value", json.dumps(r))

    def test_180_quarter_edge_uses_only_calendar_dates(self):
        self.assertEqual(
            run(180), {"last_session": "2000-03-31", "next_session": "2000-04-03", "calendar_only": True}
        )

    def test_181_changed_rows_match_series_and_period(self):
        self.assertEqual(run(181)[0]["before"]["period"], run(181)[0]["after"]["period"])

    def test_182_fact_card_value_comes_from_manifest_record(self):
        card = run(182)[0]
        input_row = JOBS["182"]["manifest"][card["manifest_id"]]
        self.assertEqual(
            (card["value"], card["sha256"]), (input_row["values"]["drawdown"], input_row["sha256"])
        )

    def test_183_market_date_can_differ_from_utc_date(self):
        self.assertEqual(run(183)["market_date"], "2000-02-01")
        with self.assertRaises(ValueError):
            lab.local_close("2000-02-02T01:00:00", "America/New_York")

    def test_184_three_bootstrap_scenarios_repeat(self):
        item = JOBS["184"]
        for seed in (14, 15, 16):
            args = {**item, "seed": seed}
            self.assertEqual(lab.run(184, args), lab.run(184, args))

    def test_185_only_synthetic_weight_arithmetic(self):
        self.assertEqual(run(185)["total"], 1)
        with self.assertRaises(ValueError):
            lab.toy_weights({"toy": 1.05})

    def test_186_compounding_rejects_invalid_bases(self):
        self.assertAlmostEqual(run(186)["value"], 1.02**4 - 1)
        with self.assertRaises(ValueError):
            lab.return_basis(-1.01, 1, 4)

    def test_187_inventory_is_not_a_socket_probe(self):
        self.assertFalse(run(187)["checked_live"])
        with self.assertRaises(ValueError):
            lab.launch_inventory({**JOBS["187"]["manifest"], "configured_host": "0.0.0.0"})

    def test_188_flags_claim_without_rewriting(self):
        self.assertEqual([r["term"] for r in run(188)], ["always outperforms", "guaranteed"])

    def test_189_table_escapes_labels_and_wraps_long_values(self):
        self.assertIn("&lt;example data&gt;", run(189))
        self.assertNotIn("<example data>", run(189))
        self.assertIn("overflow-wrap:anywhere", lab.preview({"189": JOBS["189"]}))

    def test_190_absence_differs_from_zero_row_source(self):
        result = {r["source"]: r for r in run(190)}
        self.assertIsNone(result["prices"]["new"])
        self.assertEqual(result["calendar"]["new"]["rows"], 0)

    def test_191_bls_requires_matching_series_and_period(self):
        result = run(191)
        self.assertEqual(result["series_id"], "FIXTURE01")
        self.assertEqual([r["year"] for r in result["rows"]], [2000])
        with self.assertRaises(ValueError):
            lab.bls_preview(**{**JOBS["191"], "source": "https://bls.gov.example.invalid"})

    def test_192_alfred_fixture_does_not_leak_newer_revision(self):
        self.assertEqual(run(192)["rows"][0]["revision"], "first")

    def test_193_census_unknown_does_not_invent_schedule(self):
        self.assertEqual((run(193)["state"], run(193)["release_dates"]), ("unknown", None))

    def test_194_sdmx_units_and_dates_preserve_provenance(self):
        self.assertEqual((run(194)["rows"][0]["unit_code"], run(194)["rows"][0]["unit"]), ("PC", "percent"))
        self.assertEqual(lab.run(194, {**JOBS["194"], "asof": "2000-02-29"})["rows"], [])

    def test_195_bea_vintage_is_only_as_known(self):
        self.assertEqual(run(195)["rows"][0]["revision"], "advance")

    @skipUnless(find_spec("pyarrow"), "optional PyArrow unavailable")
    def test_196_arrow_numeric_type_roundtrip(self):
        self.assertEqual(set(run(196)["types"]), {"date", "unit", "value"})

    def test_197_chart_has_inline_data_and_no_network_dependencies(self):
        self.assertEqual(run(197)["data"]["values"], JOBS["197"]["rows"])
        self.assertNotIn("script", json.dumps(run(197)))

    def test_198_ecb_stated_unit_and_age(self):
        self.assertEqual((run(198)["rows"][0]["unit"], run(198)["rows"][0]["age_days"]), ("USD_per_EUR", 31))

    def test_199_quarto_handoff_static_and_reproducible(self):
        self.assertEqual(run(199), run(199))
        self.assertIn("execute: false", run(199))
        self.assertNotIn("```", run(199))

    @skipUnless(find_spec("pandera"), "optional Pandera unavailable")
    def test_200_pandera_passes_valid_units(self):
        self.assertEqual(run(200)["validated_rows"], 2)

    def test_200_seeded_mixed_units_rejected_before_optional_import(self):
        with self.assertRaises(ValueError):
            lab.pandera_guard([{**JOBS["200"]["rows"][0], "unit": "percent"}], "ratio")

    def test_cli_parses_fixture_and_separates_execution_from_notes(self):
        run_cmd = subprocess.run(
            [sys.executable, "-m", "tsppredictor", "research-lab", str(FIXTURE), "--item", "175"],
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertEqual(json.loads(run_cmd.stdout)["item"], 175)
        page = lab.preview(JOBS)
        self.assertIn("Item 199", page)
        self.assertNotIn("Item 179", page)
        self.assertNotIn("<script", page)

    def test_duplicate_json_or_nonfinite_values_fail_closed(self):
        with self.assertRaises(ValueError):
            lab.strict_json('{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            lab.strict_json('{"a":NaN}')


if __name__ == "__main__":
    main()
