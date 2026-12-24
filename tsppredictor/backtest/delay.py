"""Missed-cutoff delay: shift IFT signals by one TSP business day."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime

import numpy as np
import pandas as pd

from tsppredictor.backtest.metrics import cagr
from tsppredictor.backtest.walkforward import one_hot, portfolio_returns, simulate_targets
from tsppredictor.calendar import TSPCalendar


def simulate_missed_cutoff_delay(
    trades: Iterable[Mapping] | pd.DatetimeIndex,
    calendar: TSPCalendar | None = None,
    prices: pd.DataFrame | None = None,
    lag: int = 1,
) -> dict:
    """Shift every historical IFT signal by +1 business day and report the return delta.

    When ``prices`` are supplied, ``trades`` must be mappings with ``date`` and
    ``fund``. The delayed book posts one extra session later. Without prices,
    only the shifted posting calendar is returned.
    """
    rows = []
    if isinstance(trades, pd.DatetimeIndex):
        signal_dates = [pd.Timestamp(d).date() for d in trades]
        funds = ["C"] * len(signal_dates)
    else:
        signal_dates = []
        funds = []
        for trade in trades:
            signal_dates.append(pd.Timestamp(trade["date"]).date())
            funds.append(str(trade.get("fund", "C")).upper())
    if calendar is None and prices is not None:
        calendar = TSPCalendar(prices.index)
    shifted = []
    for day, fund in zip(signal_dates, funds, strict=False):
        delayed = calendar.shift_business_days(day, 1) if calendar is not None else day
        shifted.append({"signal": day.isoformat(), "delayed_signal": delayed.isoformat(), "fund": fund})
        rows.append(delayed)
    result = {"kind": "missed_cutoff_delay", "n_trades": len(shifted), "trades": shifted, "lag": lag}
    if prices is None:
        return result
    dates = pd.DatetimeIndex(prices.index)
    on_time = np.full((len(dates), 5), np.nan)
    delayed_t = np.full((len(dates), 5), np.nan)
    for day, fund in zip(signal_dates, funds, strict=False):
        stamp = pd.Timestamp(day)
        if stamp in dates:
            on_time[dates.get_loc(stamp)] = one_hot(fund if fund in ("G", "F", "C", "S", "I") else "C")
    for day, fund in zip(rows, funds, strict=False):
        stamp = pd.Timestamp(day)
        if stamp in dates:
            delayed_t[dates.get_loc(stamp)] = one_hot(fund if fund in ("G", "F", "C", "S", "I") else "C")
    sim_a = simulate_targets(dates, on_time, lag=lag, prices=prices, initial=one_hot("G"))
    sim_b = simulate_targets(dates, delayed_t, lag=lag, prices=prices, initial=one_hot("G"))
    wealth_a = np.cumprod(1.0 + portfolio_returns(prices, sim_a["weights"]))
    wealth_b = np.cumprod(1.0 + portfolio_returns(prices, sim_b["weights"]))
    result.update({
        "cagr_on_time": float(cagr(wealth_a, dates)),
        "cagr_delayed": float(cagr(wealth_b, dates)),
        "cagr_delta": float(cagr(wealth_b, dates) - cagr(wealth_a, dates)),
        "transfers_on_time": int(sim_a["n_transfers"]),
        "transfers_delayed": int(sim_b["n_transfers"]),
    })
    return result


def shift_signal_dates(dates: Iterable[date | datetime | str], calendar: TSPCalendar) -> list[str]:
    return [calendar.shift_business_days(pd.Timestamp(d).date(), 1).isoformat() for d in dates]
