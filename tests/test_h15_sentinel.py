"""The Federal Reserve H.15 file marks days with no rate (holidays) as -9999.0 with a 0.0 spread beside it. These tests pin the
fix: the marker is read as missing, a holiday no longer looks like a flat curve, and the model features carry the last
published rate forward. All checks run on the real bundled file."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tsppredictor.data.snapshot import clean_h15
from tsppredictor.features.monthly import build_monthly_features
from tsppredictor.features.pipeline import build_features
from tsppredictor.paths import snapshot_dir

RAW = snapshot_dir() / "macro" / "primary" / "fed_h15_treasury_cmt_and_effr_daily.csv"


@pytest.fixture(scope="module")
def raw():
    f = pd.read_csv(RAW)
    f["date"] = pd.to_datetime(f["date"])
    return f


def test_the_raw_file_really_has_the_marker(raw):
    assert (raw["ust_10y"] == -9999.0).sum() == 720  # the reason this fix exists
    holiday = raw[raw["date"] == "2025-12-25"].iloc[0]
    assert holiday["ust_3m"] == -9999.0 and holiday["spread_10y_3m"] == 0.0


def test_loader_reads_the_marker_as_missing(snap, raw):
    h = snap.h15
    for col in ("effr", "ust_3m", "ust_2y", "ust_10y"):
        assert (h[col] < -9000).sum() == 0
        assert h[col].isna().sum() >= (raw[col] == -9999.0).sum()
    row = h[h["date"] == "2025-12-25"].iloc[0]
    assert row[["effr", "ust_3m", "ust_2y", "ust_10y", "spread_10y_2y", "spread_10y_3m"]].isna().all()


def test_real_rows_and_real_spreads_are_untouched(snap, raw):
    ok = (raw["ust_10y"] > -9000) & (raw["ust_3m"] > -9000)
    cleaned = snap.h15.set_index("date")
    before = raw[ok].set_index("date")
    assert np.allclose(cleaned.loc[before.index, "ust_10y"], before["ust_10y"])
    assert np.allclose(cleaned.loc[before.index, "spread_10y_3m"], before["spread_10y_3m"])


def test_a_spread_is_blank_when_either_rate_is(snap):
    h = snap.h15
    assert h.loc[h["ust_10y"].isna() | h["ust_3m"].isna(), "spread_10y_3m"].isna().all()
    assert h.loc[h["ust_10y"].isna() | h["ust_2y"].isna(), "spread_10y_2y"].isna().all()


def test_cleaning_twice_changes_nothing(snap):
    once = clean_h15(snap.h15)
    pd.testing.assert_frame_equal(once, snap.h15)


def test_daily_features_carry_the_last_published_rate_over_a_holiday(snap, raw, prices):
    f = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
    assert (f["tbill_minus_effr"].dropna().abs() < 100).all() and (f["g_minus_tbill"].dropna().abs() < 100).all()
    # 2026-01-01 is a holiday; the 2026-01-02 decision must use the 2025-12-31 reading, not the holiday marker.
    last_real = raw[raw["date"] == "2025-12-31"].iloc[0]
    assert f.loc["2026-01-02", "spread_10y_3m"] == pytest.approx(last_real["spread_10y_3m"])


def test_a_holiday_inside_an_inversion_no_longer_flips_the_flag(snap, raw, prices):
    f = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
    sp = f["spread_10y_3m"]
    flicker = (sp == 0) & (sp.shift(1) < 0) & (sp.shift(-1) < 0)
    assert int(flicker.sum()) <= 2  # was 38 with the marker
    # Whatever zeros remain are readings the Fed really published as 3m == 10y, the day before the decision.
    for day in sp.index[flicker]:
        src = raw[raw["date"] == day - pd.offsets.BDay(1)].iloc[0]
        assert src["ust_3m"] > -9000 and src["ust_3m"] == src["ust_10y"]


def test_monthly_features_have_no_marker_values(snap):
    m = build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly)
    assert int((m.select_dtypes("number").abs() > 1000).any(axis=1).sum()) == 0
