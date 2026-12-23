import numpy as np
import pandas as pd
import pytest

from dipbuyer.backtest import run_backtest
from dipbuyer.config import StrategyConfig
from dipbuyer.metrics import compute_metrics, max_drawdown, rank_ic
from dipbuyer.storage import Storage

MIN_DV = 20_000_000.0


def _run(dip_prices, benchmark_prices, constituents, **cfg_kwargs):
    cfg = StrategyConfig(**cfg_kwargs)
    dates = sorted(dip_prices["date"].unique())
    return run_backtest(
        dip_prices, constituents, cfg,
        universe_name="test", benchmark_ticker="SPY",
        benchmark_prices=benchmark_prices, min_dollar_volume=MIN_DV,
        start=dates[210].date(), end=dates[-1].date(),
    )


def test_backtest_trades_the_dip_and_bounces(dip_prices, benchmark_prices, constituents):
    result = _run(dip_prices, benchmark_prices, constituents)
    assert len(result.trades) >= 1
    trade = result.trades.iloc[0]
    assert trade["ticker"] == "AAA"
    assert trade["return_pct"] > 0  # bought the dip, sold the bounce
    assert trade["hold_days"] <= 10
    assert result.metrics["num_trades"] >= 1
    assert "benchmark_total_return" in result.metrics
    assert any("survivorship" in w for w in result.warnings)


def test_no_look_ahead_fill_is_next_open(dip_prices, benchmark_prices, constituents):
    result = _run(dip_prices, benchmark_prices, constituents, slippage_bps=0.0)
    trade = result.trades.iloc[0]
    # Fill date is strictly after the signal date...
    assert trade["entry_date"] > trade["entry_signal_date"]
    assert trade["exit_date"] > trade["exit_signal_date"] or \
        trade["exit_reason"] == "end_of_backtest"
    # ...and with zero slippage the fill price is that day's open, not the
    # signal day's close.
    aaa = dip_prices[dip_prices["ticker"] == "AAA"].set_index("date")
    assert trade["entry_price"] == pytest.approx(aaa.at[trade["entry_date"], "open"])
    signal_close = aaa.at[trade["entry_signal_date"], "close"]
    assert trade["entry_price"] != pytest.approx(signal_close)


def test_costs_reduce_returns(dip_prices, benchmark_prices, constituents):
    free = _run(dip_prices, benchmark_prices, constituents,
                slippage_bps=0.0, commission_bps=0.0)
    costly = _run(dip_prices, benchmark_prices, constituents,
                  slippage_bps=50.0, commission_bps=10.0)
    assert costly.trades.iloc[0]["return_pct"] < free.trades.iloc[0]["return_pct"]
    assert costly.metrics["end_equity"] < free.metrics["end_equity"]


def test_equity_curve_and_exposure_bounds(dip_prices, benchmark_prices, constituents):
    result = _run(dip_prices, benchmark_prices, constituents)
    equity = result.equity
    assert equity["equity"].notna().all()
    assert equity["exposure"].between(0, 1.0001).all()
    assert equity["benchmark_equity"].notna().all()


def test_split_metrics(dip_prices, benchmark_prices, constituents):
    cfg = StrategyConfig()
    dates = sorted(dip_prices["date"].unique())
    result = run_backtest(
        dip_prices, constituents, cfg, universe_name="test",
        benchmark_prices=benchmark_prices, min_dollar_volume=MIN_DV,
        start=dates[210].date(), end=dates[-1].date(),
        split_date=dates[260].date(),
    )
    assert result.split_metrics is not None
    assert set(result.split_metrics) == {"in_sample", "out_of_sample"}


def test_metrics_hand_check():
    # Equity: 100 -> 110 -> 99 -> 118.8. Max DD = 99/110 - 1 = -10%.
    idx = pd.bdate_range("2024-01-02", periods=4)
    equity = pd.Series([100.0, 110.0, 99.0, 118.8], index=idx)
    assert max_drawdown(equity) == pytest.approx(-0.10)
    trades = pd.DataFrame(
        {"return_pct": [0.10, -0.05, 0.02], "hold_days": [3, 5, 2],
         "pnl": [100.0, -50.0, 20.0]}
    )
    metrics = compute_metrics(equity, trades, equity * 1.0)
    assert metrics["total_return"] == pytest.approx(0.188)
    assert metrics["win_rate"] == pytest.approx(2 / 3)
    assert metrics["expectancy_per_trade"] == pytest.approx(0.07 / 3)
    assert metrics["avg_hold_days"] == pytest.approx(10 / 3)
    # Beta needs a longer series: benchmark == strategy -> beta 1, alpha 0.
    rng = np.random.default_rng(11)
    long_equity = pd.Series(
        100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 120)),
        index=pd.bdate_range("2024-01-02", periods=120),
    )
    long_metrics = compute_metrics(long_equity, trades, long_equity.copy())
    assert long_metrics["beta"] == pytest.approx(1.0, abs=0.05)
    assert long_metrics["alpha_annualized"] == pytest.approx(0.0, abs=0.01)


def test_rank_ic_perfect_and_useless():
    scores = pd.Series(np.arange(20, dtype=float))
    assert rank_ic(scores, scores * 0.01) == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    noise = pd.Series(rng.normal(0, 1, 200))
    assert abs(rank_ic(pd.Series(np.arange(200, dtype=float)), noise)) < 0.3


def test_storage_round_trip(tmp_path, dip_prices, benchmark_prices, constituents):
    result = _run(dip_prices, benchmark_prices, constituents)
    storage = Storage(tmp_path / "test.db")
    run_id = storage.save_run(result, reports_dir=tmp_path / "reports")
    runs = storage.list_runs()
    assert run_id in runs["run_id"].tolist()
    assert (tmp_path / "reports" / run_id / "trades.csv").exists()
    assert (tmp_path / "reports" / run_id / "metrics.json").exists()

    snapshot = pd.DataFrame([{"ticker": "AAA", "score": 91.0}])
    snap_id = storage.save_snapshot(
        snapshot, universe="test", as_of="2026-12-23", config=StrategyConfig()
    )
    assert snap_id

    storage.add_paper_trade(owner="logan", ticker="AAA", side="buy",
                            quantity=10, price=100.0, strategy="C")
    assert len(storage.list_paper_trades()) == 1
