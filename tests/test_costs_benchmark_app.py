"""Benchmark = S&P 500, versioned costs, clarity-redesign smoke tests."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from dipbuyer.backtest import run_backtest
from dipbuyer.cli import main
from dipbuyer.config import StrategyConfig
from dipbuyer.costs import (
    CostModel,
    CostScheduleEntry,
    cost_drag_summary,
    load_cost_model,
)
from dipbuyer.metrics import BENCHMARK_LABEL, relative_metrics, relative_performance
from dipbuyer.pairs import PairsConfig, make_demo_pair_data, run_pairs_compare

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_shipped_cost_defaults_reproduce_preregistered_primary():
    model = load_cost_model(CONFIG_DIR / "costs.yaml")
    entry = model.current(date(2026, 12, 23))
    assert entry.spread_slippage_bps_per_leg_side == 5.0
    assert entry.borrow_bps_per_year == 50.0
    assert entry.commission_per_trade == 0.0
    assert entry.commission_per_share == 0.0
    assert entry.commission_bps == 0.0
    assert entry.fx_bps == 0.0
    assert model.version and len(model.config_hash()) == 16


def test_cost_schedule_effective_date_selection_and_fallback():
    model = CostModel(schedule=(
        CostScheduleEntry(effective_from=date(2020, 1, 1),
                          spread_slippage_bps_per_leg_side=5.0),
        CostScheduleEntry(effective_from=date(2022, 6, 1),
                          spread_slippage_bps_per_leg_side=10.0),
    ))
    before = model.for_date(date(2019, 1, 1))
    assert before.fallback == "before_first"
    assert before.entry.spread_slippage_bps_per_leg_side == 5.0
    assert model.for_date(date(2022, 5, 31)).entry \
        .spread_slippage_bps_per_leg_side == 5.0
    assert model.for_date(date(2022, 6, 1)).entry \
        .spread_slippage_bps_per_leg_side == 10.0
    assert model.for_date(date(2030, 1, 1)).entry \
        .spread_slippage_bps_per_leg_side == 10.0


def test_cost_drag_math_hand_checked():
    trades = pd.DataFrame({
        "pnl": [90.0, -20.0],
        "costs_paid": [10.0, 5.0],
        "borrow_paid": [0.0, 5.0],
        "long_notional": [1000.0, 1000.0],
        "return_pct": [0.09, -0.02],
    })
    equity = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=2),
        "equity": [1000.0, 1070.0],
        "cumulative_costs": [0.0, 20.0],
        "equity_no_cost_approx": [1000.0, 1090.0],
    })
    drag = cost_drag_summary(trades, equity, initial_cash=10_000.0)
    assert drag["total_costs"] == pytest.approx(20.0)
    assert drag["trading_costs"] == pytest.approx(15.0)
    assert drag["borrow_costs"] == pytest.approx(5.0)
    assert drag["costs_bps_of_initial_capital"] == pytest.approx(20.0)
    assert drag["costs_bps_of_avg_capital"] == pytest.approx(20 / 1035 * 10_000)
    assert drag["avg_cost_per_trade"] == pytest.approx(10.0)
    assert drag["gross_pnl_before_costs"] == pytest.approx(90.0)
    assert drag["pct_gross_profit_consumed"] == pytest.approx(20 / 90)
    assert drag["gross_expectancy_per_trade"] == pytest.approx(0.045)
    assert drag["net_expectancy_per_trade"] == pytest.approx(0.035)


def test_cli_costs_update_writes_effective_dated_config(tmp_path, capsys):
    path = tmp_path / "costs.yaml"
    path.write_text((CONFIG_DIR / "costs.yaml").read_text())
    rc = main([
        "--config-dir", str(CONFIG_DIR), "--costs-file", str(path),
        "costs", "--set", "spread_slippage_bps_per_leg_side=7.5",
        "--effective-from", "2027-01-01", "--version", "1.1.0",
    ])
    assert rc == 0
    assert "Mean Reversion Buyer costs" not in capsys.readouterr().out
    model = load_cost_model(path)
    assert model.version == "1.1.0"
    assert model.for_date(date(2026, 1, 1)).entry \
        .spread_slippage_bps_per_leg_side == 5.0
    assert model.for_date(date(2027, 1, 1)).entry \
        .spread_slippage_bps_per_leg_side == 7.5


def test_relative_performance_vs_sp500_hand_checked():
    dates = pd.bdate_range("2024-01-01", periods=4)
    strategy = pd.Series([100.0, 120.0, 90.0, 150.0], index=dates)
    benchmark = pd.Series([100.0, 110.0, 100.0, 125.0], index=dates)
    frame = relative_performance(strategy, benchmark)
    assert frame["relative"].iloc[-1] == pytest.approx(1.5 / 1.25)
    assert frame["excess_cumulative"].iloc[-1] == pytest.approx(0.25)
    metrics = relative_metrics(strategy, benchmark)
    assert metrics["benchmark_total_return"] == pytest.approx(0.25)
    assert metrics["relative_total_return"] == pytest.approx(0.20)
    assert metrics["relative_max_drawdown"] < 0
    assert "S&P 500" in BENCHMARK_LABEL


def test_backtest_records_sp500_benchmark_and_cost_model(
        dip_prices, benchmark_prices, constituents):
    model = load_cost_model(CONFIG_DIR / "costs.yaml")
    result = run_backtest(
        dip_prices, constituents, StrategyConfig(),
        benchmark_ticker="SPY", benchmark_prices=benchmark_prices,
        cost_model=model,
        secondary_benchmark_ticker="QQQ",
        secondary_benchmark_prices=benchmark_prices,
    )
    assert result.benchmark_label == BENCHMARK_LABEL
    assert result.cost_model_version == model.version
    assert result.cost_model_hash == model.config_hash()
    assert result.cost_drag["total_costs"] >= 0
    assert "excess_cagr" in result.metrics
    assert "relative_max_drawdown" in result.metrics
    assert "relative_vs_sp500" in result.equity
    assert any("secondary_" in key for key in result.metrics)
    if len(result.trades):
        assert set(result.trades["cost_model_hash"]) == {model.config_hash()}


def test_config_change_changes_pairs_results_without_code_change():
    prices, pairs, fundamentals = make_demo_pair_data(days=700)
    config = PairsConfig(bootstrap_reps=50)
    base = load_cost_model(CONFIG_DIR / "costs.yaml")
    expensive = base.with_session_override(
        spread_slippage_bps_per_leg_side=50.0, borrow_bps_per_year=200.0)
    cheap = run_pairs_compare(
        prices, pairs, config, arms=("P-LO2", "P-MN1"),
        fundamentals_provider=fundamentals, cost_model=base)
    costly = run_pairs_compare(
        prices, pairs, config, arms=("P-LO2", "P-MN1"),
        fundamentals_provider=fundamentals, cost_model=expensive)
    assert cheap.benchmark_label == BENCHMARK_LABEL
    assert "S&P 500" in cheap.benchmark_metrics
    assert len(cheap.cost_drag) == 2
    assert len(cheap.cost_sensitivity) >= 2
    assert costly.arms["P-LO2"].metrics["total_costs"] > \
        cheap.arms["P-LO2"].metrics["total_costs"]
    assert costly.arms["P-LO2"].metrics["end_equity"] < \
        cheap.arms["P-LO2"].metrics["end_equity"]
    assert cheap.cost_model_hash != costly.cost_model_hash


def test_app_pages_answer_first_demo():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    pages = [
        "Watchlist", "Find new pairs", "Buy candidates today",
        "Check one stock", "Would this have worked?",
        "Is the ranking real?", "Did past signals work?",
        "Which version is best?", "How it works",
    ]
    for page in pages:
        at = streamlit_testing.AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "src/dipbuyer/app.py"), default_timeout=300)
        at.session_state["demo"] = True
        at.session_state["page"] = page
        at.run()
        assert not at.exception, page
        assert any("answer-banner" in item.value for item in at.markdown), page
        assert any(item.value == page for item in at.header), page
