"""Educational contribution-aware simulation.

Paycheck deposits are investment elections, not interfund transfers. The path
is a teaching comparison of lump-sum versus biweekly contributions. Not advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsppredictor.backtest.walkforward import portfolio_returns


def biweekly_payday_mask(dates: pd.DatetimeIndex, anchor: str | pd.Timestamp | None = None) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    start = pd.Timestamp(anchor) if anchor is not None else dates[0]
    mask = np.zeros(len(dates), dtype=bool)
    payday = start
    i = 0
    while payday <= dates[-1] and i < len(dates):
        loc = int(dates.searchsorted(payday, side="left"))
        if loc < len(dates):
            mask[loc] = True
        payday += pd.Timedelta(days=14)
        i += 1
    return mask


def contribution_aware_sim(
    prices: pd.DataFrame,
    weights: np.ndarray,
    *,
    contribution: float = 100.0,
    starting_balance: float = 10_000.0,
    anchor: str | None = None,
) -> dict:
    """Compare lump-sum growth with the same allocation plus biweekly deposits."""
    dates = pd.DatetimeIndex(prices.index)
    weights = np.asarray(weights, dtype=float)
    rets = portfolio_returns(prices, weights)
    lump = starting_balance * np.cumprod(1.0 + rets)
    paydays = biweekly_payday_mask(dates, anchor)
    dca = np.zeros(len(dates), dtype=float)
    balance = starting_balance
    contributed = starting_balance
    for i in range(len(dates)):
        if i > 0:
            balance *= 1.0 + rets[i]
        if paydays[i]:
            balance += contribution
            contributed += contribution
        dca[i] = balance
    return {
        "kind": "contribution_aware_sim",
        "dates": [str(d.date()) for d in dates],
        "lump_sum": [round(float(v), 4) for v in lump],
        "with_contributions": [round(float(v), 4) for v in dca],
        "n_contributions": int(paydays.sum()),
        "total_contributed": round(float(contributed), 2),
        "final_lump_sum": round(float(lump[-1]), 2),
        "final_with_contributions": round(float(dca[-1]), 2),
        "note": "Hypothetical dollars. Contributions follow the current allocation. Not a TSP payroll feed.",
    }
