"""Moonshot studies: accounting, no look-ahead gates, costs."""

import numpy as np
import pandas as pd

from dipbuyer.moonshot import prepare, simulate, w_fixed_mix, w_lev_trend


def _prices(n=300):
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for ticker, drift in [("SPY", 0.001), ("QQQ", 0.0012),
                          ("TQQQ", 0.003), ("BIL", 0.00005)]:
        px = 100 * np.cumprod(1 + np.full(n, drift))
        for d, p in zip(dates, px, strict=True):
            rows.append({"date": d, "ticker": ticker, "adj_close": p})
    return pd.DataFrame(rows)


def test_do_nothing_spy_matches_benchmark():
    data = prepare(_prices())
    w = pd.DataFrame({"SPY": 1.0}, index=data.dates)
    sim = simulate(data, w)
    spy = (1 + data.ret["SPY"]).cumprod()
    # Only difference: initial turnover cost.
    assert sim["equity"].iloc[-1] < spy.iloc[-1]
    assert sim["equity"].iloc[-1] > spy.iloc[-1] * 0.999


def test_gate_no_lookahead():
    data = prepare(_prices())
    w = w_lev_trend(data, "TQQQ", "QQQ", 200)
    # First 199 days SMA undefined -> defensive.
    assert (w["TQQQ"].iloc[:199] == 0).all()
    assert (w["TQQQ"].iloc[250:] == 1).all()  # steady uptrend


def test_turnover_costs_charged():
    data = prepare(_prices())
    flip = pd.DataFrame({"SPY": [1.0, 0.0] * 150,
                         "BIL": [0.0, 1.0] * 150}, index=data.dates)
    sim = simulate(data, flip)
    assert sim["cost_drag"] > 0.05  # daily flipping is expensive
    hold = simulate(data, pd.DataFrame({"SPY": 1.0}, index=data.dates))
    assert sim["equity"].iloc[-1] < hold["equity"].iloc[-1]


def test_fixed_mix_weights_sum_to_one():
    data = prepare(_prices())
    w = w_fixed_mix(data, {"SPY": 0.55, "BIL": 0.45})
    assert np.allclose(w.sum(axis=1), 1.0)
