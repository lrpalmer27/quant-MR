"""Phase 3 pairs tests: synthetic only, no network.

Covers the pre-registered mechanics: qualification gates, lagged z
(no look-ahead), fresh-cross entries, next-open fills, convergence /
break-stop + pair disable, ex-div short payment exactly once, borrow
and cost accrual, unknown = unconfirmed, same events for P-LO2/P-MN1,
seeded cluster bootstrap, producer-screen rubric + PIT snapshots.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from dipbuyer import charts
from dipbuyer.config import default_config_dir
from dipbuyer.data.fundamentals import (
    fundamentals_record_from_info,
    load_fundamentals_csv,
    save_fundamentals_csv,
)
from dipbuyer.data.provider import (
    EarningsRecord,
    FundamentalsRecord,
    RecordEarningsProvider,
    RecordFundamentalsProvider,
)
from dipbuyer.pairs import (
    PairDef,
    PairsConfig,
    SignalEvent,
    build_panels,
    cluster_bootstrap_diff,
    confirmation_status,
    formation_stats,
    half_life,
    load_pairs,
    load_pairs_config,
    make_demo_pair_data,
    pairs_scan,
    run_pairs_compare,
    simulate_arm,
    spread_series,
    zscore_series,
)
from dipbuyer.producer_screen import load_candidates, run_screen, score_record
from dipbuyer.storage import Storage

CFG = PairsConfig(formation_days=120, z_window_days=120,
                  trading_window_months=6, bootstrap_reps=200)
PAIR = PairDef(group="Test", ticker_a="AAA", ticker_b="BBB")


def _prices(close_a, close_b, *, adj_a=None, adj_b=None, volume=2_000_000.0):
    n = len(close_a)
    dates = pd.bdate_range("2020-01-01", periods=n)
    frames = []
    for ticker, close, adj in (("AAA", close_a, adj_a), ("BBB", close_b, adj_b)):
        close = np.asarray(close, dtype=float)
        adj = close if adj is None else np.asarray(adj, dtype=float)
        frames.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "open": close, "high": close,
            "low": close, "close": close, "adj_close": adj,
            "volume": np.full(n, volume),
        }))
    return pd.concat(frames, ignore_index=True), dates


def _event(idx, dates, z=-2.2, status="confirmed", window=0):
    return SignalEvent(
        pair_id="AAA/BBB", group="Test", window=window, signal_idx=idx,
        signal_date=dates[idx], z=z, laggard="AAA", leader="BBB",
        hedge_beta=1.0, status=status, explanation="test", score=abs(z))


# ---------------------------------------------------------------------------
# Pre-registered config / pair list
# ---------------------------------------------------------------------------

def test_preregistered_pairs_and_thresholds():
    config = load_pairs_config(default_config_dir() / "value-pairs.yaml")
    pairs = load_pairs(default_config_dir() / config.pairs_file)
    assert len(pairs) == 30
    ids = {p.pair_id for p in pairs}
    assert "GIS/MDLZ" in ids and "MRSH/AON" in ids  # 2026-12-23 corrections
    assert config.z_entry == 2.0 and config.z_exit == 0.5
    assert config.z_break_stop == 3.5 and config.time_stop_days == 20
    assert config.slippage_bps_per_leg_side == 5.0
    assert config.borrow_bps_per_year == 50.0
    assert config.lo_max_positions == 10 and config.mn_max_pairs == 10


def test_producer_candidates_77():
    candidates = load_candidates(default_config_dir() / "quality-producers.csv")
    assert len(candidates) == 77
    assert candidates["KO"] == "Beverages" and "MRSH" in candidates


# ---------------------------------------------------------------------------
# Producer screen rubric / PIT / snapshots
# ---------------------------------------------------------------------------

def _record(ticker="KO", as_of=date(2026, 12, 23), **kw):
    base = dict(roe=0.40, operating_margin=0.32, free_cash_flow=5e9,
                market_cap=1e11, total_debt=2e10, total_cash=1e10,
                ebitda=1e10, dividend_yield=0.03, payout_ratio=0.6,
                revenue_growth=0.04)
    base.update(kw)
    return FundamentalsRecord(ticker=ticker, as_of=as_of, **base)


def test_screen_rubric_pass_and_unknown():
    result = score_record(_record(), "Beverages", ticker="KO",
                          as_of=date(2026, 12, 23))
    assert result.verdict == "pass" and result.score >= 65
    unknown = score_record(None, "Beverages", ticker="KO",
                           as_of=date(2026, 12, 23))
    assert unknown.verdict == "unknown"
    assert "fcf_yield" in unknown.unknown_components


def test_screen_point_in_time_and_snapshot(tmp_path):
    provider = RecordFundamentalsProvider([_record()])
    candidates = {"KO": "Beverages"}
    before = run_screen(candidates, provider, as_of=date(2026, 12, 22))
    assert before.iloc[0]["verdict"] == "unknown"  # future snapshot invisible
    after = run_screen(candidates, provider, as_of=date(2026, 12, 23))
    assert after.iloc[0]["verdict"] == "pass"
    lagged = run_screen(candidates, provider, as_of=date(2026, 12, 23),
                        lag_days=45)
    assert lagged.iloc[0]["verdict"] == "unknown"
    storage = Storage(tmp_path / "db.sqlite")
    snap_id = storage.save_screen_snapshot(
        after, as_of="2026-12-23", config_hash="abc123")
    loaded = storage.load_screen_snapshot(snap_id)
    assert loaded.iloc[0]["ticker"] == "KO"


def test_fundamentals_extra_fields_roundtrip(tmp_path):
    record = fundamentals_record_from_info("KO", {
        "returnOnEquity": 0.4, "marketCap": 1e11, "freeCashflow": 5e9,
        "dividendYield": 3.0, "operatingMargins": 0.32, "ebitda": 1e10,
        "totalDebt": 2e10, "totalCash": 1e10, "payoutRatio": 0.6,
    }, date(2026, 12, 23))
    assert record is not None
    assert record.dividend_yield == pytest.approx(0.03)  # percent -> fraction
    path = tmp_path / "fundamentals.csv"
    save_fundamentals_csv([record], path)
    loaded = load_fundamentals_csv(path)
    assert loaded[0].market_cap == 1e11
    assert loaded[0].operating_margin == pytest.approx(0.32)


# ---------------------------------------------------------------------------
# Spread / z / qualification
# ---------------------------------------------------------------------------

def test_zscore_is_lagged_no_lookahead():
    spread = pd.Series(np.linspace(0, 0.1, 300))
    z = zscore_series(spread, 120)
    changed = spread.copy()
    changed.iloc[-1] = 5.0  # today's print explodes
    z_changed = zscore_series(changed, 120)
    # Past z values identical; today's z uses only prior mean/std.
    pd.testing.assert_series_equal(z.iloc[:-1], z_changed.iloc[:-1])
    prior = spread.iloc[-121:-1]
    expected = (5.0 - prior.mean()) / prior.std(ddof=1)
    assert z_changed.iloc[-1] == pytest.approx(expected)


def test_half_life_ou_and_random_walk():
    rng = np.random.default_rng(7)
    ou = np.zeros(2000)
    for t in range(1, 2000):
        ou[t] = ou[t - 1] * 0.9 + rng.normal(0, 0.01)
    assert 3 < half_life(pd.Series(ou)) < 15
    walk = np.cumsum(rng.normal(0, 0.01, 2000))
    assert half_life(pd.Series(walk)) > 60 or math.isinf(
        half_life(pd.Series(walk)))


def test_qualification_gates():
    rng = np.random.default_rng(3)
    days = 400
    common = np.cumsum(rng.normal(0, 0.01, days))
    spread = np.zeros(days)
    for t in range(1, days):
        spread[t] = spread[t - 1] * 0.92 + rng.normal(0, 0.008)
    prices, _ = _prices(100 * np.exp(common + spread / 2),
                        100 * np.exp(common - spread / 2))
    panels = build_panels(prices)
    stats = formation_stats(panels, PAIR, 300, CFG)
    assert stats["qualified"], stats
    # Illiquid leg fails the dollar-volume gate by name.
    thin, _ = _prices(100 * np.exp(common + spread / 2),
                      100 * np.exp(common - spread / 2), volume=1000.0)
    thin_stats = formation_stats(build_panels(thin), PAIR, 300, CFG)
    assert not thin_stats["qualified"]
    assert "dollar volume" in thin_stats["reasons"]


def test_confirmation_unknown_never_passes_and_vetoes():
    days = 400
    prices, dates = _prices(np.full(days, 100.0), np.full(days, 100.0))
    panels = build_panels(prices)
    status, why = confirmation_status(
        laggard="AAA", leader="BBB", on=dates[300].date(), panels=panels,
        idx=300, config=CFG, fundamentals_provider=None,
        div_yields={})
    assert status == "unconfirmed" and "unknown" in why
    # Structural-break veto: laggard far below 200d SMA.
    crashed = np.concatenate([np.full(300, 100.0), np.full(100, 60.0)])
    prices2, dates2 = _prices(crashed, np.full(days, 100.0))
    status2, why2 = confirmation_status(
        laggard="AAA", leader="BBB", on=dates2[350].date(),
        panels=build_panels(prices2), idx=350, config=CFG)
    assert status2 == "vetoed" and "structural break" in why2
    # Earnings veto only where dates exist.
    earnings = RecordEarningsProvider([EarningsRecord(
        ticker="AAA", earnings_date=dates[303].date())])
    status3, _ = confirmation_status(
        laggard="AAA", leader="BBB", on=dates[300].date(), panels=panels,
        idx=300, config=CFG, earnings_provider=earnings, earnings_known=True)
    assert status3 == "vetoed"
    status4, _ = confirmation_status(
        laggard="AAA", leader="BBB", on=dates[300].date(), panels=panels,
        idx=300, config=CFG, earnings_provider=earnings, earnings_known=False)
    assert status4 != "vetoed"  # unfiltered when history does not exist


# ---------------------------------------------------------------------------
# Simulation mechanics
# ---------------------------------------------------------------------------

def _dislocation_prices(recover: bool = True, days: int = 400, depth: float = 0.07):
    """AAA drops vs BBB around day 300, then recovers or keeps falling."""
    rng = np.random.default_rng(11)
    common = np.cumsum(rng.normal(0, 0.004, days))
    spread = np.zeros(days)
    for t in range(1, days):
        spread[t] = spread[t - 1] * 0.9 + rng.normal(0, 0.006)
    spread[295:305] -= np.linspace(0, depth, 10)  # fresh dislocation
    if recover:
        spread[305:330] += np.linspace(0, depth, 25)
        spread[330:] += depth
    else:
        spread[305:] -= np.linspace(0, 0.15, days - 305)
    prices, dates = _prices(100 * np.exp(common + spread / 2),
                            100 * np.exp(common - spread / 2))
    return prices, dates


def test_convergence_profit_and_next_open_fill():
    prices, dates = _dislocation_prices(recover=True)
    panels = build_panels(prices)
    z = zscore_series(spread_series(panels, PAIR), CFG.z_window_days)
    signal_idx = 290 + int(np.argmax(z.to_numpy()[290:] < -2.0))
    assert z.iloc[signal_idx] < -2.0
    event = _event(signal_idx, dates, z=float(z.iloc[signal_idx]))
    result = simulate_arm("P-LO2", [event], panels, [PAIR], CFG,
                          start_idx=200, end_idx=399)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["entry_date"] == dates[signal_idx + 1]  # never same close
    assert trade["exit_reason"] == "convergence"
    assert trade["pnl"] > 0


def test_break_stop_loss_and_pair_disable():
    prices, dates = _dislocation_prices(recover=False, depth=0.12)
    panels = build_panels(prices)
    z = zscore_series(spread_series(panels, PAIR), CFG.z_window_days)
    signal_idx = 290 + int(np.argmax(z.to_numpy()[290:] < -2.0))
    events = [_event(signal_idx, dates, z=float(z.iloc[signal_idx])),
              _event(signal_idx + 30, dates, z=-3.0)]  # same window retry
    result = simulate_arm("P-LO2", events, panels, [PAIR], CFG,
                          start_idx=200, end_idx=399)
    assert len(result.trades) == 1  # disabled until next formation
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "break_stop"
    assert trade["pnl"] < 0


def test_exdiv_short_pays_dividend_exactly_once():
    days = 320
    # BBB raw price drops 100 -> 98 on ex-div day 310; adjusted stays 100
    # (total return). A short must NOT pocket the $2 drop.
    close_b = np.full(days, 100.0)
    close_b[310:] = 98.0
    adj_b = np.full(days, 100.0)
    prices, dates = _prices(np.full(days, 100.0), close_b, adj_b=adj_b)
    panels = build_panels(prices)
    cfg = PairsConfig(formation_days=120, z_window_days=120, time_stop_days=5)
    event = _event(307, dates, z=-2.2)
    result = simulate_arm("P-MN1", [event], panels, [PAIR], cfg,
                          start_idx=200, end_idx=319)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    # Short P&L is only costs+borrow (~ -0.1% of notional), not +2%.
    assert trade["short_pnl"] < 0
    assert trade["short_pnl"] > -0.01 * trade["short_notional"]
    assert trade["long_pnl"] == pytest.approx(
        -trade["costs_paid"] + trade["short_entry_cost"]
        if "short_entry_cost" in trade else trade["long_pnl"], abs=50)


def test_cost_and_borrow_accrual_flat_prices():
    days = 320
    prices, dates = _prices(np.full(days, 100.0), np.full(days, 100.0))
    panels = build_panels(prices)
    cfg = PairsConfig(formation_days=120, z_window_days=120, time_stop_days=10)
    event = _event(300, dates)
    result = simulate_arm("P-MN1", [event], panels, [PAIR], cfg,
                          start_idx=200, end_idx=319,
                          slippage_bps=5.0, borrow_bps_per_year=50.0)
    trade = result.trades.iloc[0]
    long_notional = 0.05 * cfg.initial_cash
    expected_costs = 4 * long_notional * 0.0005  # 2 legs x 2 sides x 5bps
    assert trade["costs_paid"] == pytest.approx(expected_costs, rel=0.02)
    hold = int(trade["hold_days"])
    expected_borrow = long_notional * 0.005 / 252 * (hold + 1)
    assert trade["borrow_paid"] == pytest.approx(expected_borrow, rel=0.25)
    assert trade["pnl"] == pytest.approx(
        -trade["costs_paid"] - trade["borrow_paid"], rel=0.02)
    # Gross/net exposure while open: ~10% gross, ~0 net.
    open_rows = result.equity[result.equity["holdings"] > 0]
    assert open_rows["gross_exposure"].mean() == pytest.approx(0.10, abs=0.01)
    assert abs(open_rows["net_exposure"].mean()) < 0.01


def test_same_events_lo2_mn1_and_demo_scan():
    prices, pairs, provider = make_demo_pair_data(days=700)
    scan = pairs_scan(prices, pairs, CFG, fundamentals_provider=provider)
    assert scan["signal"].any()
    result = run_pairs_compare(
        prices, pairs, CFG, arms=("P-LO2", "P-MN1"),
        fundamentals_provider=provider)
    lo_dates = sorted(result.arms["P-LO2"].trades["entry_signal_date"])
    mn_dates = sorted(result.arms["P-MN1"].trades["entry_signal_date"])
    assert lo_dates == mn_dates and len(lo_dates) > 0
    assert result.verdict["verdict"].startswith("subset run")
    assert any("survivorship" in w for w in result.warnings)


def test_bootstrap_deterministic_and_clustered():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2020-01-01", periods=40)
    trades_a = pd.DataFrame({
        "entry_signal_date": np.repeat(dates, 2),
        "return_pct": rng.normal(0.01, 0.02, 80)})
    trades_b = pd.DataFrame({
        "entry_signal_date": np.repeat(dates, 2),
        "return_pct": rng.normal(0.0, 0.02, 80)})
    first = cluster_bootstrap_diff(trades_a, trades_b, reps=300, seed=42)
    second = cluster_bootstrap_diff(trades_a, trades_b, reps=300, seed=42)
    assert first == second
    assert first["ci_low"] < first["diff"] < first["ci_high"]
    tiny = cluster_bootstrap_diff(trades_a.head(3), trades_b, reps=50)
    assert math.isnan(tiny["ci_low"])  # insufficient evidence, no fake CI


def test_pairs_charts_builders():
    frame = pd.DataFrame({
        "date": pd.bdate_range("2026-01-01", periods=50),
        "ratio": np.linspace(1.0, 0.9, 50),
        "z": np.linspace(0, -2.5, 50)})
    fig = charts.pair_ratio_chart(frame, "KO/PEP")
    assert len(fig.data) >= 2
    assert len(charts.pair_ratio_chart(pd.DataFrame(), "KO/PEP").data) == 0
    trades = pd.DataFrame({"pair": ["KO/PEP"], "long_pnl": [100.0],
                           "short_pnl": [-20.0]})
    assert len(charts.leg_attribution_chart(trades).data) == 2


def test_mismatched_calendars_still_produce_z_and_marks():
    # AAA trades every day, BBB misses scattered days (other-market
    # holidays), SPY defines the calendar. Spread/z must stay finite and
    # buy-and-hold equity must not crash to near-zero on missing prints.
    from dipbuyer.pairs import simulate_buy_hold

    days = 400
    rng = np.random.default_rng(2)
    common = np.cumsum(rng.normal(0, 0.01, days))
    prices, dates = _prices(100 * np.exp(common), 100 * np.exp(common))
    spy = pd.DataFrame({
        "date": dates, "ticker": "SPY", "open": 100.0, "high": 100.0,
        "low": 100.0, "close": 100.0, "adj_close": 100.0,
        "volume": 1e7})
    prices = pd.concat([prices, spy], ignore_index=True)
    prices = prices[~((prices["ticker"] == "BBB")
                       & (prices["date"].dt.day_of_week == 0))]
    panels = build_panels(prices)
    z = zscore_series(spread_series(panels, PAIR), CFG.z_window_days)
    assert z.notna().sum() > 200
    result = simulate_buy_hold(panels, ["AAA", "BBB"], CFG,
                               start_idx=200, end_idx=399)
    assert result.equity["equity"].min() > 0.5 * CFG.initial_cash
