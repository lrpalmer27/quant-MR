"""Momentum sleeve search: determinism, isolation, no look-ahead, costs."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from dipbuyer.config import default_config_dir
from dipbuyer.momentum import (
    MomentumConfig,
    fold_metrics_mom,
    prepare_momentum_data,
    run_momentum_search,
    simulate_momentum,
    trials_frame_mom,
)


def _synthetic_prices(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-01", "2026-12-18")
    rows = []
    drifts = {"SPY": 0.0004, "QQQ": 0.0006, "BIL": 0.00005,
              "KO": 0.0005, "PEP": 0.0002, "PG": 0.00045, "CL": 0.0001,
              "XLK": 0.0007, "XLF": 0.0002, "XLE": 0.0001, "XLV": 0.0003,
              "XLP": 0.00025, "XLY": 0.0005, "XLI": 0.00035,
              "XLU": 0.00015, "XLB": 0.0002, "XLRE": 0.0001,
              "XLC": 0.0004}
    for ticker, drift in drifts.items():
        px = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, len(dates))))
        rows.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "open": px, "high": px,
            "low": px, "close": px, "adj_close": px,
            "volume": 5_000_000.0}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    cfg_dir = tmp_path_factory.mktemp("cfg")
    src = default_config_dir()
    for name in ("costs.yaml", "watchlist.csv", "candidate-pairs.csv",
                 "quality-producers.csv", "hurdle.yaml"):
        if (src / name).exists():
            shutil.copy(src / name, cfg_dir / name)
    (cfg_dir / "universes").mkdir()
    for name in ("sp500.csv", "nasdaq100.csv"):
        if (src / "universes" / name).exists():
            shutil.copy(src / "universes" / name, cfg_dir / "universes" / name)
    return prepare_momentum_data(_synthetic_prices(), cfg_dir)


def test_do_nothing_overlay_is_exactly_spy(data):
    sim = simulate_momentum(data, MomentumConfig(overlay_frac=0.0))
    m = fold_metrics_mom(data, sim, ("train", "validate", "test"))
    for fold in m.values():
        assert fold["excess_pp"] == pytest.approx(0.0, abs=1e-6)


def test_momentum_rank_no_look_ahead(data):
    mom = data.momentum(12, 1)
    t = 1500
    lb, sk = 12 * 21, 21
    expected = data.adj[t - sk] / data.adj[t - sk - lb] - 1.0
    assert np.allclose(mom[t], expected, equal_nan=True)
    # Perturbing future prices must not change past ranks.
    adj2 = data.adj.copy()
    adj2[t + 1:] *= 3.0
    from dataclasses import replace as dc_replace
    data2 = dc_replace(data, adj=adj2)
    data2.__post_init__()
    assert np.allclose(data2.momentum(12, 1)[:t + 1], mom[:t + 1],
                       equal_nan=True)


def test_turnover_costs_hurt(data):
    cfg = MomentumConfig(universe="sector_etf", top_n=3,
                         rebalance="weekly")
    free = simulate_momentum(data, cfg, cost_mult=0.0)
    paid = simulate_momentum(data, cfg, cost_mult=1.0)
    assert paid.total_cost_frac > 0
    assert paid.equity[-2] < free.equity[-2]
    assert paid.trades > 0


def test_search_deterministic_and_fold_isolation(data):
    starts = [MomentumConfig(universe="sector_etf", top_n=3),
              MomentumConfig(design="dual", universe="sector_etf")]
    r1 = run_momentum_search(data, rounds=1, starts=starts)
    r2 = run_momentum_search(data, rounds=1, starts=starts)
    assert r1["trials_evaluated"] == r2["trials_evaluated"] > 10
    assert [f["describe"] for f in r1["finalists"]] == \
        [f["describe"] for f in r2["finalists"]]
    frame = trials_frame_mom(r1["trials"])
    assert not any(c.startswith("test_") for c in frame.columns)
    assert r1["test_fold_previously_seen"] is True
