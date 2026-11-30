"""Tests 25–28: build outputs, loopback bind, privacy, optional browser smoke."""

import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsppredictor.cli import BIND_HOST, make_server
from tsppredictor.data.snapshot import check_integrity


@pytest.fixture(scope="session")
def built():
    from tsppredictor.build import run_build

    return run_build()


def test_25_build_outputs_and_no_remote_assets(built):
    dist = Path(built["dist"])
    html = (dist / "index.html").read_text()
    assert "TSP Predictor" in html
    assert "not financial advice" in html.lower() or "Not financial advice" in html or "not financial advice" in html
    for name in (
        "meta.json",
        "build-manifest.json",
        "today.json",
        "scoreboard.json",
        "calibration.json",
        "history.json",
        "monthly-history.json",
        "trials.json",
        "features.json",
    ):
        payload = json.loads((dist / "data" / name).read_text())
        assert payload["schema_version"] == 1
        assert payload["data_as_of"]
    meta = json.loads((dist / "data" / "meta.json").read_text())
    assert meta["macro_vintage"]["first_print_vintages_available"] is False
    assert meta["execution_lag_sensitivity"]["comparisons"]
    script = (dist / "app.js").read_text()
    style = (dist / "app.css").read_text()
    html_wo = re.sub(r'<a class="citation"[^>]*>.*?</a>', "", html, flags=re.S)
    assert "http://" not in html_wo and "https://" not in html_wo
    assert "http" not in script
    assert "http" not in style
    assert 'src="http' not in html
    vendor = (dist / "vendor" / "plotly.min.js").read_text()
    urls = set(re.findall(r"https?://[^\"'\s)\\]+", vendor))
    assert urls
    for url in urls:
        assert "w3.org" in url
    rows = json.loads((dist / "data" / "scoreboard.json").read_text())["rows"]
    kinds = {row["kind"] for row in rows}
    assert "baseline" in kinds and "rule" in kinds and "model" in kinds
    ids = {row["id"] for row in rows}
    for required in ("bh_c", "always_g", "static_60_40", "l2050", "logistic", "hgb", "ensemble"):
        assert required in ids
    rule_ids = {row["id"] for row in rows if row["kind"] == "rule"}
    assert len(rule_ids) >= 3
    daily_lags = {row["lag"] for row in rows if row["cadence"] == "daily" and row["kind"] == "model"}
    monthly_lags = {row["lag"] for row in rows if row["cadence"] == "monthly" and row["kind"] == "model"}
    assert {1, 2} <= daily_lags
    assert {1, 2} <= monthly_lags
    for row in rows:
        for comparison in row["versus"].values():
            assert comparison["verdict"] in {"Beat", "Inconclusive", "Underperformed"}
            assert len(comparison["ci90"]) == 2

    curves = json.loads((dist / "data" / "curves.json").read_text())
    for key in ("daily-lag-1", "daily-lag-2", "monthly-lag-1", "monthly-lag-2"):
        assert curves["views"][key]["series"]
    monthly_history = json.loads((dist / "data" / "monthly-history.json").read_text())
    assert monthly_history["kind"] == "official_monthly_returns"
    assert monthly_history["completed_month_count"] == 120
    assert monthly_history["months"] == sorted(monthly_history["months"])
    assert monthly_history["window_end"] < monthly_history["data_as_of"][:7]
    for fund in monthly_history["funds"].values():
        assert len(fund["return_pct"]) == 120
        assert len(fund["cumulative_wealth"]) == 120
    c_history = monthly_history["funds"]["C"]
    assert c_history["cumulative_wealth"][0] == pytest.approx(1 + c_history["return_pct"][0] / 100)
    assert "monthly-history.json" in script
    assert "payload.views" in script
    assert "drawCurves(curvesPayload, cadence, lag)" in script
    assert "one monthly row" in script
    assert "one daily session" in script
    assert 'id="monthly-history-start"' in html
    assert "Monthly lag 1 row" in html
    assert "Monthly lag 2 rows" in html
    assert "tsp_decision_journal" in script
    assert "Preview:" in script
    assert "tsp-journal-last-import-backup" in script


def test_build_manifest_records_local_provenance(built):
    dist = Path(built["dist"])
    manifest = json.loads((dist / "data" / "build-manifest.json").read_text())
    snapshot_manifest = Path("data/snapshot/MANIFEST.csv")
    assert manifest["schema_version"] == 1
    assert manifest["kind"] == "local_build_provenance"
    assert manifest["source"]["package_version"]
    assert manifest["snapshot"]["data_as_of"] == built["meta"]["data_as_of"]
    assert manifest["snapshot"]["integrity_ok"] is True
    assert manifest["snapshot"]["manifest_sha256"] == hashlib.sha256(snapshot_manifest.read_bytes()).hexdigest()
    assert manifest["configuration"]["blocks"]
    assert {"daily", "monthly"} <= {block["cadence"] for block in manifest["configuration"]["blocks"]}
    assert set(manifest["runtime"]["dependencies"]) == {
        "jinja2",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
    }
    assert "does not validate future returns" in manifest["limits"]


def test_provenance_manifest_is_self_describing(snap):
    from tsppredictor.build import _build_manifest

    integrity = check_integrity(snap, as_of_today=snap.daily.index.max())
    manifest = _build_manifest(
        as_of=snap.daily.index.max().strftime("%Y-%m-%d"),
        integrity=integrity,
        optional_sources={"vix": False, "nyfed": False},
    )
    assert manifest["kind"] == "local_build_provenance"
    assert manifest["snapshot"]["integrity_ok"] is True
    assert len(manifest["snapshot"]["manifest_sha256"]) == 64
    assert manifest["optional_sources"] == {"vix": False, "nyfed": False}


def test_monthly_scoreboard_uses_monthly_annualization(built, snap):
    from tsppredictor.build import _compound_monthly_column
    from tsppredictor.features.monthly import monthly_price_index

    prices = monthly_price_index(snap.monthly)
    l2050 = _compound_monthly_column(snap.monthly, "L 2050", prices.index)
    rows = json.loads((Path(built["dist"]) / "data" / "scoreboard.json").read_text())["rows"]
    checked = 0
    for row in rows:
        if row["cadence"] != "monthly" or row["id"] not in ("bh_c", "l2050"):
            continue
        series = prices["C"] if row["id"] == "bh_c" else l2050
        values = series.loc[pd.Timestamp(row["oos_start"]) : pd.Timestamp(row["oos_end"])].to_numpy()
        returns = values[1:] / values[:-1] - 1.0
        expected_vol = np.std(returns, ddof=1) * np.sqrt(12)
        expected_worst = np.min(values[12:] / values[:-12] - 1.0)
        assert row["metrics"]["vol"] == round(float(expected_vol), 6)
        assert row["metrics"]["worst_12m"] == round(float(expected_worst), 6)
        checked += 1
    assert checked == 4


def test_26_serve_binds_loopback_only(built):
    assert BIND_HOST == "127.0.0.1"
    httpd = make_server(8766)
    assert httpd.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:8766/index.html", timeout=5) as response:
            body = response.read().decode()
        assert 'id="reflection-title">Fund reflection</h2>' in body
        assert "No validated odds for a transfer today" in body
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


def test_27_personal_data_stays_local():
    ignore = Path(".gitignore").read_text()
    for line in ("data/user/", "data/cache/", ".env"):
        assert line in ignore
    root = Path("tsppredictor")
    banned_snippets = []
    for path in root.rglob("*.py"):
        text = path.read_text()
        if "tsp-balance" in text or "localStorage" in text:
            banned_snippets.append(str(path))
    assert banned_snippets == []
    # The journal command writes only under data/user.
    journal = (root / "cli.py").read_text()
    assert "journal.jsonl" in journal
    assert "user_dir" in journal


def test_28_browser_smoke_optional():
    pytest.skip(
        "The pinned runtime does not include Playwright. "
        "A browser check is recorded in the handoff only if it was actually run."
    )
