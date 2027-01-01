"""Census fixes, Nov 28 2026: 12.8 (Direct Overwrite) and 12.10 (Label Truth) in connectors/profiling.py.

Updated for the Nov 27 pack design (#10): `price_profile.json` is the acknowledged
baseline. The first build writes it; later builds compare against it and save their
profile under `profiles/` without overwriting it. Every write still goes through a
temp file and `os.replace`.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from tsppredictor.connectors import profiling


def _profile(std: float) -> dict:
    return {"C": {"count": 100, "last": 1.0, "ret_mean": 0.0, "ret_std": std}}


def _spy(monkeypatch):
    replaced = []
    real_replace = os.replace

    def spy(src, dst):
        replaced.append((os.path.basename(src), os.path.basename(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(profiling.os, "replace", spy)
    return replaced


def test_volatility_flag_threshold_is_fourth_root_of_z():
    """Threshold is still the old z**(1/4)-fold one (z=4 -> ~1.41x); the docstring says so."""
    flagged = profiling.compare(_profile(0.01), _profile(0.015))
    assert [f["flag"] for f in flagged] == ["volatility_shift"]
    assert profiling.compare(_profile(0.01), _profile(0.013)) == []
    assert profiling.compare(_profile(0.015), _profile(0.01))  # downward moves count too
    assert profiling.VOLATILITY_RATIO == 1.414
    assert "z**(1/4)" in profiling.compare.__doc__


def test_first_profile_snapshot_writes_baseline_atomically(tmp_path, monkeypatch):
    store = tmp_path / "price_profile.json"
    prices = pd.DataFrame({"C": np.linspace(10.0, 12.0, 50)})
    replaced = _spy(monkeypatch)
    profiling.profile_snapshot(prices, store=store)
    baseline_writes = [r for r in replaced if r[1] == "price_profile.json"]
    assert baseline_writes and baseline_writes[0][0].endswith(".tmp")
    assert all(src.endswith(".tmp") for src, _ in replaced)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["price_profile.json", "profiles"]
    assert json.loads(store.read_text(encoding="utf-8"))["C"]["count"] == 50


def test_later_profile_snapshot_keeps_baseline_and_writes_history_atomically(tmp_path, monkeypatch):
    store = tmp_path / "price_profile.json"
    store.write_text(json.dumps(_profile(0.01)), encoding="utf-8")
    prices = pd.DataFrame({"C": np.linspace(10.0, 12.0, 50)})
    replaced = _spy(monkeypatch)
    profiling.profile_snapshot(prices, store=store)
    assert replaced and all(src.endswith(".tmp") for src, _ in replaced)
    assert not [r for r in replaced if r[1] == "price_profile.json"]  # baseline is not overwritten
    assert json.loads(store.read_text(encoding="utf-8")) == _profile(0.01)
    history = list((tmp_path / "profiles").glob("profile-*.json"))
    assert len(history) == 1 and json.loads(history[0].read_text(encoding="utf-8"))["funds"]["C"]["count"] == 50
    assert sorted(p.name for p in tmp_path.iterdir()) == ["price_profile.json", "profiles"]
    assert not list((tmp_path / "profiles").glob(".*.tmp"))


def test_failed_profile_write_keeps_previous_profile(tmp_path, monkeypatch):
    store = tmp_path / "price_profile.json"
    store.write_text(json.dumps(_profile(0.01)), encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(profiling.os, "replace", boom)
    try:
        profiling.profile_snapshot(pd.DataFrame({"C": np.linspace(10.0, 12.0, 50)}), store=store)
    except OSError:
        pass
    assert json.loads(store.read_text(encoding="utf-8")) == _profile(0.01)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["price_profile.json", "profiles"]
    assert list((tmp_path / "profiles").iterdir()) == []  # no stray temp file after the failure


def test_failed_first_profile_write_leaves_no_baseline_or_temp(tmp_path, monkeypatch):
    store = tmp_path / "price_profile.json"

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(profiling.os, "replace", boom)
    try:
        profiling.profile_snapshot(pd.DataFrame({"C": np.linspace(10.0, 12.0, 50)}), store=store)
    except OSError:
        pass
    assert not store.exists()
    assert not list(tmp_path.rglob(".*.tmp"))
