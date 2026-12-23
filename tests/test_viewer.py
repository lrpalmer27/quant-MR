"""Viewer tests: analytics math, chart builders, demo data, HTML export.

Synthetic data only, no network, no Streamlit import in core modules.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from dipbuyer import analytics, charts
from dipbuyer.backtest import run_backtest
from dipbuyer.config import StrategyConfig
from dipbuyer.demo import DEMO_LABEL, demo_snapshot_history, make_demo_data, synthetic_path
from dipbuyer.portfolio import allocate_weights
from dipbuyer.report import tearsheet_html
from dipbuyer.scoring import mark_eligibility, percentile_rank, score_snapshot
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.storage import Storage

# --------------------------------------------------------------------------
# Regressions / equivalence of optimized paths
# --------------------------------------------------------------------------

def test_allocate_weights_zero_total_returns_zeros_not_nan():
    candidates = pd.DataFrame({"atr_pct": [0.02, 0.03]})
    weights = allocate_weights(candidates, 0.0, 0.15)
    assert weights.tolist() == [0.0, 0.0]
    assert not weights.isna().any()


def test_percentile_rank_matches_pandas():
    rng = np.random.default_rng(0)
    for _ in range(100):
        series = pd.Series(rng.choice([1.0, 2.0, 2.0, 3.0, np.nan, 5.0], size=31))
        for invert in (False, True):
            expected = (-series if invert else series).rank(
                pct=True, method="average").fillna(0.5)
            pd.testing.assert_series_equal(
                percentile_rank(series, invert=invert), expected)


def test_mark_eligibility_fast_path_matches_readable_rules():
    demo = make_demo_data()
    indicators = compute_indicator_frame(demo.prices, demo.benchmark_prices)
    for config in [
        StrategyConfig(),
        StrategyConfig(require_quality=True),
        StrategyConfig(earnings_veto=True),
        StrategyConfig(require_quality=True, earnings_veto=True,
                       require_momentum=False, require_zscore=False),
    ]:
        snapshot = snapshot_for_date(
            indicators, demo.constituents, config, demo.min_dollar_volume,
            fundamentals_provider=demo.fundamentals_provider,
            earnings_provider=demo.earnings_provider, light=True,
        )
        scored = score_snapshot(snapshot, config)
        slow = mark_eligibility(scored, config, demo.min_dollar_volume)
        fast = mark_eligibility(scored, config, demo.min_dollar_volume,
                                reasons=False)
        assert slow["passes_filters"].tolist() == fast["passes_filters"].tolist()
        assert slow["entry_trigger"].tolist() == fast["entry_trigger"].tolist()
        assert slow["eligible"].tolist() == fast["eligible"].tolist()


def test_core_engine_imports_without_streamlit():
    code = (
        "import sys; import dipbuyer.backtest, dipbuyer.analytics, "
        "dipbuyer.charts, dipbuyer.demo, dipbuyer.report; "
        "assert 'streamlit' not in sys.modules, 'core imported streamlit'"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------
# Analytics math (hand-checked)
# --------------------------------------------------------------------------

def _equity(values, bench=None, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(values))
    frame = pd.DataFrame({"date": dates, "equity": values,
                          "cash": 0.0, "exposure": 1.0})
    if bench is not None:
        frame["benchmark_equity"] = bench
    return frame


def test_drawdown_periods_hand_checked():
    # Peak 120 -> trough 90 (-25%) -> recovery at 125; then 125 -> 112.5.
    equity = _equity([100, 120, 90, 100, 125, 112.5, 130])
    periods = analytics.drawdown_periods(equity, top_n=5)
    assert len(periods) == 2
    worst = periods.iloc[0]
    assert worst["depth"] == pytest.approx(-0.25)
    assert worst["peak_equity"] == 120
    assert worst["trough_equity"] == pytest.approx(90)
    assert pd.notna(worst["recovery_date"])
    assert periods.iloc[1]["depth"] == pytest.approx(-0.10)


def test_drawdown_periods_unrecovered_and_empty():
    periods = analytics.drawdown_periods(_equity([100, 80, 90]))
    assert len(periods) == 1
    assert pd.isna(periods.iloc[0]["recovery_date"])
    assert len(analytics.drawdown_periods(pd.DataFrame())) == 0
    assert len(analytics.drawdown_periods(_equity([100, 101, 102]))) == 0


def test_monthly_and_yearly_returns():
    dates = pd.bdate_range("2023-01-02", "2024-03-28")
    equity = pd.DataFrame({"date": dates,
                           "equity": 100 * 1.001 ** np.arange(len(dates)),
                           "benchmark_equity": 100 * 1.0005 ** np.arange(len(dates))})
    monthly = analytics.monthly_returns(equity)
    assert monthly.shape[0] >= 2 and monthly.notna().sum().sum() >= 12
    yearly = analytics.yearly_returns(equity)
    assert set(yearly["year"]) <= {2023, 2024}
    assert (yearly["strategy"] > yearly["benchmark"]).all()


def test_rolling_stats_columns_and_beta_unknown_without_benchmark():
    equity = _equity(list(100 * 1.001 ** np.arange(200)))
    rolling = analytics.rolling_stats(equity, window=60)
    assert list(rolling.columns) == ["date", "rolling_sharpe", "rolling_beta",
                                     "rolling_volatility", "drawdown"]
    assert rolling["rolling_beta"].isna().all()  # unknown, not zero
    assert rolling["rolling_sharpe"].notna().any()


def _follow_fixture():
    dates = pd.bdate_range("2024-01-02", periods=15)
    prices = pd.concat([
        pd.DataFrame({"date": dates, "ticker": "AAA",
                      "adj_close": [100.0] * 5 + [110.0] * 10,
                      "close": [100.0] * 5 + [110.0] * 10}),
        pd.DataFrame({"date": dates, "ticker": "BBB",
                      "adj_close": [50.0] * 15, "close": [50.0] * 15}),
    ], ignore_index=True)
    snapshots = pd.DataFrame([
        {"snapshot_as_of": str(dates[0].date()), "ticker": "AAA", "score": 90.0,
         "eligible": True, "sector": "Tech", "stretch_score": 0.9},
        {"snapshot_as_of": str(dates[0].date()), "ticker": "BBB", "score": 10.0,
         "eligible": False, "sector": "Tech", "stretch_score": 0.1},
        # Too recent: 10d window has not matured by the last price date.
        {"snapshot_as_of": str(dates[12].date()), "ticker": "AAA", "score": 80.0,
         "eligible": True, "sector": "Tech", "stretch_score": 0.8},
    ])
    return snapshots, prices


def test_follow_through_hand_checked_and_immature_excluded():
    snapshots, prices = _follow_fixture()
    follow = analytics.follow_through(snapshots, prices)
    first = follow[(follow["ticker"] == "AAA")
                   & (follow["snapshot_date"] == follow["snapshot_date"].min())]
    assert first.iloc[0]["fwd_5d"] == pytest.approx(0.10)  # 100 -> 110
    assert first.iloc[0]["fwd_1d"] == pytest.approx(0.0)
    recent = follow[follow["snapshot_date"] == follow["snapshot_date"].max()]
    assert pd.isna(recent.iloc[0]["fwd_10d"])  # immature: excluded, not guessed
    assert pd.isna(recent.iloc[0]["fwd_5d"])


def test_deciles_ic_event_study_ablation_on_demo_history():
    demo = make_demo_data()
    history = demo_snapshot_history(demo, StrategyConfig(), lookback_days=160)
    follow = analytics.follow_through(history, demo.prices)
    deciles = analytics.decile_forward_returns(follow, 5)
    assert len(deciles) == 10
    assert deciles["n"].sum() == follow["fwd_5d"].notna().sum()
    ic = analytics.rank_ic_series(follow, 5)
    assert len(ic) > 10 and ic["rank_ic"].between(-1, 1).all()
    assert len(analytics.monthly_ic_heatmap(ic)) >= 1
    eligible = history[history["eligible"].astype(bool)]
    event = analytics.event_study(eligible, demo.prices,
                                  group_column="snapshot_variant")
    assert set(event["offset"]) <= set(range(-5, 11))
    assert (event[event["offset"] == 0]["mean_cumulative_return"] == 0).all()
    ablation = analytics.component_ablation(follow, 5)
    assert "composite score" in set(ablation["signal"])
    # Capitulation is neutral under variant C and must say so.
    assert any("neutral" in s for s in ablation["signal"])
    turnover = analytics.candidate_turnover(history)
    assert turnover["turnover"].dropna().between(0, 1).all()


def test_near_misses_and_regime_and_components():
    demo = make_demo_data()
    indicators = compute_indicator_frame(demo.prices, demo.benchmark_prices)
    snapshot = snapshot_for_date(
        indicators, demo.constituents, StrategyConfig(),
        demo.min_dollar_volume,
        fundamentals_provider=demo.fundamentals_provider,
        earnings_provider=demo.earnings_provider)
    misses = analytics.near_misses(snapshot)
    assert set(misses.columns) >= {"ticker", "missing"}
    assert all(isinstance(m, str) and m for m in misses["missing"])
    bench = demo.benchmark_prices.set_index("date")["adj_close"]
    regime = analytics.regime_summary(snapshot, bench, 1.0)
    assert regime["candidates"] == int(snapshot["eligible"].sum())
    assert 0.0 <= regime["breadth_above_sma200"] <= 1.0
    top = snapshot.sort_values("score", ascending=False).iloc[0]
    components = analytics.score_components(top.to_dict())
    assert components["points"].sum() == pytest.approx(top["score"], abs=1e-6)
    assert analytics.percentile_context(pd.Series([1, 2, 3, 4]), 3) == 0.75
    assert analytics.percentile_context(pd.Series(dtype=float), 3) is None


def test_metrics_percentiles_direction_and_sweep_landscape():
    metrics = {
        "C": {"cagr": 0.10, "max_drawdown": -0.20, "sharpe": 1.0,
              "annualized_volatility": 0.15},
        "G": {"cagr": 0.12, "max_drawdown": -0.10, "sharpe": 0.8,
              "annualized_volatility": 0.10},
    }
    pct = analytics.metrics_percentiles(metrics)
    assert pct.loc["G", "cagr"] > pct.loc["C", "cagr"]
    assert pct.loc["G", "max_drawdown"] > pct.loc["C", "max_drawdown"]
    assert pct.loc["G", "annualized_volatility"] > pct.loc["C", "annualized_volatility"]
    sweep = pd.DataFrame({"rsi_entry": [5, 5, 10, 10],
                          "zscore_entry": [-1.0, -1.5, -1.0, -1.5],
                          "sharpe": [0.5, 0.9, 0.7, 1.1]})
    matrix = analytics.sweep_landscape(sweep, "rsi_entry", "zscore_entry", "sharpe")
    assert matrix.loc[-1.5, 10] == pytest.approx(1.1)
    assert len(analytics.sweep_landscape(pd.DataFrame(), "a", "b", "c")) == 0


def test_path_trades_learn_playground():
    prices = synthetic_path(drop_pct=0.12, trend_pct_per_day=0.002, seed=3)
    indicators = compute_indicator_frame(prices, None)
    trades = analytics.path_trades(indicators, StrategyConfig())
    assert list(trades.columns)[:3] == ["ticker", "entry_signal_date", "entry_date"]
    if len(trades):
        # Fill is the open after the signal close, never the same bar.
        assert (trades["entry_date"] > trades["entry_signal_date"]).all()


# --------------------------------------------------------------------------
# Demo data
# --------------------------------------------------------------------------

def test_demo_is_deterministic_labelled_and_has_candidates():
    first, second = make_demo_data(), make_demo_data()
    pd.testing.assert_frame_equal(first.prices, second.prices)
    assert "DEMO" in first.label and "SYNTHETIC" in DEMO_LABEL
    assert all("(DEMO)" in name for name in first.constituents["name"])
    indicators = compute_indicator_frame(first.prices, first.benchmark_prices)
    snapshot = snapshot_for_date(
        indicators, first.constituents, StrategyConfig(),
        first.min_dollar_volume,
        fundamentals_provider=first.fundamentals_provider,
        earnings_provider=first.earnings_provider)
    assert snapshot["eligible"].sum() >= 1  # Today page works on first open
    # Point-in-time: no fundamentals visible before the first snapshot.
    early = first.prices["date"].min().date()
    ticker = first.constituents["ticker"].iloc[5]
    assert first.fundamentals_provider.get_fundamentals(ticker, early) is None


# --------------------------------------------------------------------------
# Backtest daily series extension
# --------------------------------------------------------------------------

def test_backtest_daily_series_and_sector_weights(dip_prices, benchmark_prices,
                                                  constituents):
    result = run_backtest(dip_prices, constituents, StrategyConfig(),
                          benchmark_prices=benchmark_prices)
    for column in ["holdings", "turnover", "costs", "cumulative_costs",
                   "equity_no_cost_approx"]:
        assert column in result.equity
    assert result.equity["equity"].notna().all()
    assert (result.equity["equity_no_cost_approx"]
            >= result.equity["equity"] - 1e-9).all()
    weights = result.sector_exposure.groupby("date")["weight"].sum()
    assert np.allclose(weights, 1.0, atol=1e-6)


def test_storage_snapshot_roundtrip_and_sector_file(tmp_path, dip_prices,
                                                    benchmark_prices, constituents):
    storage = Storage(tmp_path / "db.sqlite")
    config = StrategyConfig()
    indicators = compute_indicator_frame(dip_prices, benchmark_prices)
    snapshot = snapshot_for_date(indicators, constituents, config, 1.0)
    storage.save_snapshot(snapshot, universe="custom",
                          as_of=str(snapshot["date"].max().date()), config=config)
    loaded = storage.load_all_snapshots(universe="custom")
    assert len(loaded) == len(snapshot)
    assert set(loaded["snapshot_variant"]) == {"C"}
    result = run_backtest(dip_prices, constituents, config,
                          benchmark_prices=benchmark_prices)
    run_id = storage.save_run(result, reports_dir=tmp_path / "reports")
    assert (tmp_path / "reports" / run_id / "sector_exposure.csv").exists()
    assert (tmp_path / "reports" / run_id / "equity.csv").exists()


# --------------------------------------------------------------------------
# Chart builders: representative + empty inputs
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def demo_snapshot():
    demo = make_demo_data()
    indicators = compute_indicator_frame(demo.prices, demo.benchmark_prices)
    snapshot = snapshot_for_date(
        indicators, demo.constituents, StrategyConfig(),
        demo.min_dollar_volume,
        fundamentals_provider=demo.fundamentals_provider,
        earnings_provider=demo.earnings_provider)
    return demo, indicators, snapshot


def test_treemap_gauge_components_sparkline(demo_snapshot):
    _demo, _indicators, snapshot = demo_snapshot
    for metric in charts.TREEMAP_METRICS:
        fig = charts.universe_treemap(snapshot, metric)
        assert len(fig.data) == 1
        assert any("★" in label for label in fig.data[0].labels)
    assert len(charts.universe_treemap(pd.DataFrame()).data) == 0
    assert charts.score_gauge(72, "AAA").data[0].value == 72
    top = snapshot.sort_values("score", ascending=False).iloc[0]
    bars = charts.component_bars(analytics.score_components(top.to_dict()), "t")
    assert len(bars.data[0].x) == 4
    assert len(charts.sparkline(pd.Series([1.0, 2.0, 3.0])).data) == 1
    assert len(charts.sparkline(pd.Series(dtype=float)).data) == 0


def test_stock_chart_panes_and_markers(demo_snapshot):
    _demo, indicators, snapshot = demo_snapshot
    ticker = str(snapshot.sort_values("score", ascending=False).iloc[0]["ticker"])
    history = indicators[indicators["ticker"] == ticker]
    trades = pd.DataFrame([{
        "ticker": ticker, "entry_date": history["date"].iloc[-30],
        "entry_price": float(history["close"].iloc[-30]),
        "exit_date": history["date"].iloc[-25],
        "exit_price": float(history["close"].iloc[-25]),
        "exit_reason": "close_above_sma5",
    }])
    fig = charts.stock_chart(history, ticker, trades)
    names = [trace.name for trace in fig.data]
    assert "SMA 200 (trend filter)" in names
    assert "Entry (next open)" in names and "Exit" in names
    assert len(charts.stock_chart(pd.DataFrame(), "ZZZ").data) == 0


def test_tearsheet_charts_and_empty_states(dip_prices, benchmark_prices,
                                           constituents):
    result = run_backtest(dip_prices, constituents, StrategyConfig(),
                          benchmark_prices=benchmark_prices)
    periods = analytics.drawdown_periods(result.equity)
    equity_fig = charts.equity_chart(result.equity, drawdown_periods=periods)
    assert len(equity_fig.data) >= 2  # strategy + benchmark (+ no-cost)
    assert len(charts.underwater_chart(result.equity).data) == 1
    assert len(charts.rolling_chart(analytics.rolling_stats(result.equity)).data) == 3
    assert len(charts.sector_area_chart(result.sector_exposure).data) >= 1
    assert len(charts.holdings_turnover_chart(result.equity).data) >= 2
    for builder in [charts.trade_pnl_histogram, charts.trade_log_chart,
                    charts.exit_reason_chart, charts.hold_return_scatter]:
        assert builder(result.trades).data or len(result.trades) == 0
        assert len(builder(pd.DataFrame()).data) == 0
    assert len(charts.monthly_heatmap(pd.DataFrame(), "t").data) == 0
    assert len(charts.parameter_heatmap(pd.DataFrame(), "x", "y", "v").data) == 0


def test_compare_and_signal_lab_charts(demo_snapshot):
    demo, _indicators, _snapshot = demo_snapshot
    history = demo_snapshot_history(demo, StrategyConfig(), lookback_days=160)
    follow = analytics.follow_through(history, demo.prices)
    assert len(charts.decile_bars(analytics.decile_forward_returns(follow, 5), 5).data) == 1
    assert len(charts.decile_violin(follow, 5).data) >= 2
    ic = analytics.rank_ic_series(follow, 5)
    assert len(charts.ic_chart(ic, 5).data) == 2
    assert len(charts.ic_histogram(ic).data) == 1
    event = analytics.event_study(
        history[history["eligible"].astype(bool)], demo.prices,
        group_column="snapshot_variant")
    assert len(charts.event_study_chart(event).data) >= 1
    assert len(charts.ablation_chart(analytics.component_ablation(follow, 5), 5).data) == 1
    assert len(charts.turnover_chart(analytics.candidate_turnover(history)).data) == 2

    metrics = {"C": {"cagr": 0.1, "max_drawdown": -0.2, "sharpe": 1.0,
                     "num_trades": 50},
               "G": {"cagr": 0.12, "max_drawdown": -0.1, "sharpe": 0.8,
                     "num_trades": 40}}
    equity = _equity(list(100 * 1.001 ** np.arange(120)),
                     bench=list(100 * 1.0005 ** np.arange(120)))
    multiples = charts.small_multiples_equity({"C": equity, "G": equity})
    assert len(multiples.data) == 4  # strategy + benchmark per variant
    assert len(charts.risk_return_scatter(metrics).data) == 1
    heatmap = charts.metrics_heatmap(analytics.metrics_percentiles(metrics), metrics)
    assert heatmap.data[0].text[0][0].startswith("+")  # signed raw labels


def test_html_tearsheet_export(dip_prices, benchmark_prices, constituents):
    result = run_backtest(dip_prices, constituents, StrategyConfig(),
                          benchmark_prices=benchmark_prices)
    page = tearsheet_html(result, demo=True)
    assert page.startswith("<!DOCTYPE html>")
    assert "DEMO / SYNTHETIC" in page
    assert "Mean Reversion Buyer" in page
    assert "Headline metrics vs S&P 500" in page
    assert "What costs ate" in page
    assert "Worst drawdown periods" in page
    assert result.config.config_hash() in page
    assert "plotly" in page.lower()
    # Warnings (survivorship etc.) are carried into the export.
    assert "survivorship" in page.lower()
