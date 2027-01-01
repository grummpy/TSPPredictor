"""Census 12.8 (Nov 29): the bootstrap interval records the seed, draw count and block it used."""
import numpy as np
import pandas as pd

from tsppredictor.backtest.honesty import block_bootstrap_excess_cagr


def test_bootstrap_result_records_seed_draws_and_block():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    rs = rng.normal(0.0004, 0.01, len(dates))
    rb = rng.normal(0.0002, 0.01, len(dates))
    out = block_bootstrap_excess_cagr(rs, rb, dates, block=21, n_boot=60, seed=7)
    assert (out["seed"], out["n_boot"], out["block"]) == (7, 60, 21)
    again = block_bootstrap_excess_cagr(rs, rb, dates, block=out["block"], n_boot=out["n_boot"], seed=out["seed"])
    assert again["ci90"] == out["ci90"]


def test_short_series_still_records_seed_and_block():
    dates = pd.bdate_range("2020-01-01", periods=10)
    out = block_bootstrap_excess_cagr(np.zeros(10), np.zeros(10), dates, block=21, n_boot=60, seed=3)
    assert (out["seed"], out["n_boot"], out["block"]) == (3, 0, 21)
