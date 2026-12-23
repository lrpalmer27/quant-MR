"""Signal journal / forward-tracking tests. Synthetic data, no network."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices, uptrend_then_dip

from dipbuyer.cli import main
from dipbuyer.config import StrategyConfig
from dipbuyer.data.cache import PriceCache
from dipbuyer.signal_tracking import (
    SignalJournal,
    check_live_forward,
    evaluate_signals,
    make_record,
    price_path,
    records_from_backtest_trades,
    records_from_scan,
    scorecard,
    strategy_id_for,
)
from dipbuyer.universe import load_universe

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DATES = pd.bdate_range("2024-01-02", periods=8)


def _bars(ticker, opens, highs, lows, closes, dates=DATES):
    return pd.DataFrame({
        "date": dates[: len(closes)], "ticker": ticker, "open": opens,
        "high": highs, "low": lows, "close": closes, "adj_close": closes,
        "volume": 1_000_000.0,
    })


def aaa_prices(n=8):
    """Signal close 100 on day 0, gap-down open 90 on day 1, bounce after."""
    opens = [100, 90, 94, 99, 101, 102, 103, 104][:n]
    highs = [101, 95, 100, 102, 103, 104, 105, 106][:n]
    lows = [99, 88, 93, 98, 100, 101, 102, 103][:n]
    closes = [100, 94, 99, 101, 102, 103, 104, 105][:n]
    return _bars("AAA", opens, highs, lows, closes)


def spy_prices(n=8):
    """Benchmark: entry open 200 on day 1, close 210 by day 5 (+5%)."""
    opens = [200, 200, 202, 204, 206, 208, 210, 212][:n]
    closes = [200, 202, 204, 206, 208, 210, 212, 214][:n]
    highs = [c + 1 for c in closes]
    lows = [c - 1 for c in closes]
    return _bars("SPY", opens, highs, lows, closes)


def record(side="buy", source="live_forward", entry_rule="next_open",
           ticker="AAA", strategy_id="C@test", signal_date=None, **kwargs):
    return make_record(
        strategy_id=strategy_id, ticker=ticker, side=side,
        signal_date=signal_date or DATES[0].date(), source=source,
        entry_rule=entry_rule, benchmark="SPY",
        recorded_at="2024-01-02T21:00:00+00:00", **kwargs,
    )


def horizon_row(evaluation, horizon, side="buy", source="live_forward"):
    rows = evaluation.horizons[
        (evaluation.horizons["horizon"] == horizon)
        & (evaluation.horizons["side"] == side)
        & (evaluation.horizons["source"] == source)
    ]
    assert len(rows) == 1
    return rows.iloc[0]


# --------------------------------------------------------------------------
# Evaluation math (hand-checked)
# --------------------------------------------------------------------------

def test_next_open_entry_avoids_signal_close_lookahead():
    prices = pd.concat([aaa_prices(), spy_prices()], ignore_index=True)
    evaluation = evaluate_signals([record()], prices)
    signal = evaluation.signals.iloc[0]
    # Entry is day-1 open (90), not the signal-day close (100).
    assert signal["entry_date"] == str(DATES[1].date())
    assert signal["entry_price"] == pytest.approx(90.0)
    assert signal["status"] == "open"  # 60d horizon not matured yet
    assert signal["elapsed_trading_days"] == 7
    assert signal["current_return"] == pytest.approx(105 / 90 - 1)

    h1 = horizon_row(evaluation, 1)
    assert h1["status"] == "matured"
    assert h1["maturity_date"] == str(DATES[1].date())
    assert h1["directed_return"] == pytest.approx(94 / 90 - 1)
    assert bool(h1["hit"]) is True

    h5 = horizon_row(evaluation, 5)
    assert h5["maturity_date"] == str(DATES[5].date())
    assert h5["directed_return"] == pytest.approx(103 / 90 - 1)
    # Benchmark +5% over the same window; excess strips the market out.
    assert h5["benchmark_return"] == pytest.approx(210 / 200 - 1)
    assert h5["excess_return"] == pytest.approx(103 / 90 - 1 - 0.05)
    # Excursions over days 1..5: high 104, low 88 vs entry 90.
    assert h5["mfe"] == pytest.approx(104 / 90 - 1)
    assert h5["mae"] == pytest.approx(88 / 90 - 1)


def test_signal_close_entry_matures_on_same_dates():
    prices = pd.concat([aaa_prices(), spy_prices()], ignore_index=True)
    evaluation = evaluate_signals([record(entry_rule="signal_close")], prices)
    signal = evaluation.signals.iloc[0]
    assert signal["entry_date"] == str(DATES[0].date())
    assert signal["entry_price"] == pytest.approx(100.0)
    h1 = horizon_row(evaluation, 1)
    assert h1["maturity_date"] == str(DATES[1].date())  # same as next_open
    assert h1["directed_return"] == pytest.approx(94 / 100 - 1)
    assert bool(h1["hit"]) is False
    h5 = horizon_row(evaluation, 5)
    assert h5["directed_return"] == pytest.approx(103 / 100 - 1)
    assert h5["benchmark_return"] == pytest.approx(210 / 200 - 1)


def test_sell_signal_scores_avoided_loss_and_never_pools_with_buys():
    prices = pd.concat([aaa_prices(), spy_prices()], ignore_index=True)
    evaluation = evaluate_signals([record(), record(side="sell")], prices)
    sell_h5 = horizon_row(evaluation, 5, side="sell")
    # Price rose after the sell: directed return is negative (bad sell).
    assert sell_h5["directed_return"] == pytest.approx(-(103 / 90 - 1))
    assert bool(sell_h5["hit"]) is False
    # Direction-adjusted excursions: best was the dip to 88, worst 104.
    assert sell_h5["mfe"] == pytest.approx(1 - 88 / 90)
    assert sell_h5["mae"] == pytest.approx(1 - 104 / 90)
    assert sell_h5["excess_return"] == pytest.approx(
        -(103 / 90 - 1) - (-0.05)
    )
    card = scorecard(evaluation.horizons)
    sides = set(card[card["horizon"] == 5]["side"])
    assert sides == {"buy", "sell"}  # separate rows, never averaged


def test_pending_horizons_have_no_return_and_are_not_extrapolated():
    prices = pd.concat([aaa_prices(3), spy_prices(3)], ignore_index=True)
    evaluation = evaluate_signals([record()], prices)
    signal = evaluation.signals.iloc[0]
    assert signal["status"] == "open"
    assert signal["elapsed_trading_days"] == 2
    assert signal["current_return"] == pytest.approx(99 / 90 - 1)
    assert horizon_row(evaluation, 1)["status"] == "matured"
    h3 = horizon_row(evaluation, 3)
    assert h3["status"] == "pending"
    assert pd.isna(h3["directed_return"])
    assert h3["window_days_observed"] == 2
    card = scorecard(evaluation.horizons)
    row = card[card["horizon"] == 3].iloc[0]
    assert row["n_matured"] == 0
    assert row["n_pending"] == 1
    assert pd.isna(row["expectancy"])


def test_awaiting_entry_and_no_price_data_states():
    prices = pd.concat([aaa_prices(1), spy_prices(1)], ignore_index=True)
    evaluation = evaluate_signals(
        [record(), record(ticker="ZZZ")], prices
    )
    by_ticker = evaluation.signals.set_index("ticker")
    assert by_ticker.loc["AAA", "status"] == "awaiting_entry"
    assert pd.isna(by_ticker.loc["AAA", "current_return"])
    assert by_ticker.loc["ZZZ", "status"] == "no_price_data"
    assert set(evaluation.horizons["status"]) == {
        "awaiting_entry", "no_price_data",
    }


def test_adjusted_prices_used_for_entry_and_returns():
    # 2:1 split after day 0: raw prices halve, adj_close stays continuous.
    raw = aaa_prices().astype(
        {"open": float, "high": float, "low": float, "close": float}
    )
    raw.loc[1:, ["open", "high", "low", "close"]] /= 2.0
    prices = pd.concat([raw, spy_prices()], ignore_index=True)
    evaluation = evaluate_signals([record()], prices)
    assert evaluation.signals.iloc[0]["entry_price"] == pytest.approx(90.0)
    assert horizon_row(evaluation, 5)["directed_return"] == pytest.approx(
        103 / 90 - 1
    )


def test_price_path_indexes_to_entry():
    prices = pd.concat([aaa_prices(), spy_prices()], ignore_index=True)
    path = price_path(record(), prices)
    assert path.iloc[0]["trading_days_since_signal"] == 0
    assert path.iloc[0]["ticker_index"] == pytest.approx(100 / 90 * 100)
    assert path.iloc[5]["ticker_index"] == pytest.approx(103 / 90 * 100)
    assert path.iloc[5]["benchmark_index"] == pytest.approx(210 / 200 * 100)
    assert price_path(record(ticker="ZZZ"), prices).empty


# --------------------------------------------------------------------------
# Journal: append-only, dedupe, source separation
# --------------------------------------------------------------------------

def test_journal_dedupe_immutability_and_roundtrip(tmp_path):
    journal = SignalJournal(tmp_path / "journal.jsonl")
    original = record(score=88.0, notes="first", features={"rsi": 4.2,
                                                           "beta": np.nan})
    added, skipped = journal.append_many([original])
    assert len(added) == 1 and not skipped

    # Same dedupe key, different payload: skipped, original untouched.
    rewrite = record(score=1.0, notes="rewritten history")
    added, skipped = journal.append_many([rewrite])
    assert not added and len(skipped) == 1

    # Same signal from a backtest is a different record (source differs),
    # so a backfill can neither block nor impersonate the live record.
    backfilled = record(source="backtest")
    added, _ = journal.append_many([backfilled])
    assert len(added) == 1

    loaded = journal.load()
    assert len(loaded) == 2
    live = next(r for r in loaded if r.source == "live_forward")
    assert live.notes == "first"
    assert live.score == 88.0
    assert live.features == {"rsi": 4.2, "beta": None}  # NaN -> null
    assert live.signal_id == original.signal_id  # deterministic id
    assert len((tmp_path / "journal.jsonl").read_text().splitlines()) == 2


def test_journal_corrupt_line_is_loud(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text('{"not": "a signal"}\n')
    with pytest.raises(ValueError, match="Corrupt signal journal"):
        SignalJournal(path).load()


def test_records_from_scan_freezes_features():
    config = StrategyConfig(name="C")
    candidates = pd.DataFrame([{
        "ticker": "AAA", "close": 100.0, "score": 91.0, "rank": 1,
        "rsi": 3.0, "zscore20": -2.1, "sector": "Tech",
        "explanations": "RSI(2)=3.0 (extreme oversold)",
    }])
    records = records_from_scan(
        candidates, config, universe="sp500", benchmark="SPY",
        signal_date=DATES[0].date(),
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.side == "buy" and rec.source == "live_forward"
    assert rec.strategy_id == strategy_id_for(config)
    assert rec.config_hash == config.config_hash()
    assert rec.signal_price == 100.0
    assert rec.features["rsi"] == 3.0
    # Editing the rules changes the strategy identity.
    other = StrategyConfig(name="C", rsi_entry=5.0)
    assert strategy_id_for(other) != rec.strategy_id


def test_records_from_backtest_trades_labels_and_skips_liquidations():
    config = StrategyConfig(name="C")
    trades = pd.DataFrame([
        {"ticker": "AAA", "sector": "Tech",
         "entry_signal_date": DATES[0], "entry_date": DATES[1],
         "entry_price": 90.0, "exit_signal_date": DATES[4],
         "exit_date": DATES[5], "exit_price": 102.0, "weight": 0.1,
         "return_pct": 0.13, "hold_days": 4, "exit_reason": "sma5",
         "score": 91.0, "rank": 1},
        {"ticker": "BBB", "sector": "Energy",
         "entry_signal_date": DATES[2], "entry_date": DATES[3],
         "entry_price": 50.0, "exit_signal_date": DATES[7],
         "exit_date": DATES[7], "exit_price": 51.0, "weight": 0.1,
         "return_pct": 0.02, "hold_days": 4,
         "exit_reason": "end_of_backtest", "score": 80.0, "rank": 2},
    ])
    records, skipped = records_from_backtest_trades(
        trades, config, universe="sp500", benchmark="SPY",
    )
    assert skipped == 1
    assert [(r.ticker, r.side) for r in records] == [
        ("AAA", "buy"), ("AAA", "sell"), ("BBB", "buy"),
    ]
    assert all(r.source == "backtest" for r in records)
    sell = records[1]
    assert sell.signal_date == str(DATES[4].date())
    assert sell.features["exit_reason"] == "sma5"


# --------------------------------------------------------------------------
# Anti-backfill guard + scorecard
# --------------------------------------------------------------------------

def test_check_live_forward_guard():
    today = date(2024, 1, 10)
    prices = aaa_prices()  # bars through 2024-01-11
    # Recent signal, no bars after it locally: fine.
    check_live_forward(date(2024, 1, 11), prices, today=date(2024, 1, 12),
                       tickers=["AAA"])
    # Bars after the signal date exist: outcome knowable, refuse.
    with pytest.raises(ValueError, match="outcome is knowable"):
        check_live_forward(date(2024, 1, 9), prices, today=today,
                           tickers=["AAA"])
    # Too old even with no local bars: refuse.
    with pytest.raises(ValueError, match="backfill"):
        check_live_forward(date(2023, 12, 1), None, today=today)
    # Future signal date: refuse.
    with pytest.raises(ValueError, match="future"):
        check_live_forward(date(2024, 1, 12), None, today=today)


def test_scorecard_math_and_small_n_warning():
    horizons = pd.DataFrame([
        {"strategy_id": "C@test", "source": "live_forward", "side": "buy",
         "horizon": 5, "status": "matured", "directed_return": 0.10,
         "excess_return": 0.08, "hit": True, "mae": -0.02, "mfe": 0.12},
        {"strategy_id": "C@test", "source": "live_forward", "side": "buy",
         "horizon": 5, "status": "matured", "directed_return": -0.04,
         "excess_return": -0.05, "hit": False, "mae": -0.06, "mfe": 0.01},
        {"strategy_id": "C@test", "source": "live_forward", "side": "buy",
         "horizon": 5, "status": "pending", "directed_return": np.nan,
         "excess_return": np.nan, "hit": pd.NA, "mae": -0.01, "mfe": 0.03},
        {"strategy_id": "C@test", "source": "backtest", "side": "buy",
         "horizon": 5, "status": "matured", "directed_return": 0.50,
         "excess_return": 0.48, "hit": True, "mae": -0.01, "mfe": 0.55},
    ])
    card = scorecard(horizons)
    live = card[card["source"] == "live_forward"].iloc[0]
    assert live["n_signals"] == 3
    assert live["n_matured"] == 2
    assert live["n_pending"] == 1
    assert live["hit_rate"] == pytest.approx(0.5)
    assert live["expectancy"] == pytest.approx(0.03)
    assert live["median_return"] == pytest.approx(0.03)
    assert live["mean_excess_return"] == pytest.approx(0.015)
    assert live["best_return"] == pytest.approx(0.10)
    assert live["worst_return"] == pytest.approx(-0.04)
    assert live["avg_mae"] == pytest.approx(-0.04)
    assert bool(live["small_n"]) is True
    assert "small sample" in live["warning"]
    # The fat backtest row never inflates the live-forward row.
    backtest = card[card["source"] == "backtest"].iloc[0]
    assert backtest["expectancy"] == pytest.approx(0.50)


# --------------------------------------------------------------------------
# CLI end-to-end (offline, synthetic cache)
# --------------------------------------------------------------------------

def _seed_sp500_cache(tmp_path, *, end_today=False, dip_at_end=False):
    universe = load_universe("sp500", CONFIG_DIR)
    cache = PriceCache(tmp_path / "cache")
    frames = []
    for i, ticker in enumerate(universe.tickers):
        if dip_at_end:
            closes = uptrend_then_dip(
                days=294, daily_growth=0.001 + 0.00005 * i,
                dip_days=2, bounce_days=0,
            )
        else:
            closes = uptrend_then_dip(daily_growth=0.001 + 0.00005 * i)
        frame = make_prices(ticker, closes, start="2025-01-06")
        if end_today:
            frame["date"] = pd.bdate_range(end=pd.Timestamp.today(),
                                           periods=len(frame))
        frames.append(frame)
    bench = make_prices(
        "SPY", uptrend_then_dip(days=len(frames[0]), dip_days=0,
                                bounce_days=0),
        start="2025-01-06",
    )
    if end_today:
        bench["date"] = pd.bdate_range(end=pd.Timestamp.today(),
                                       periods=len(bench))
    frames.append(bench)
    cache.save(pd.concat(frames, ignore_index=True))
    return frames[0]["date"].max().date()


def _cli(tmp_path, *argv):
    return main([
        "--config-dir", str(CONFIG_DIR), "--data-dir", str(tmp_path), *argv,
    ])


def test_cli_record_scan_live_forward_idempotent(tmp_path, capsys):
    last = _seed_sp500_cache(tmp_path, end_today=True, dip_at_end=True)
    argv = ["signals", "record-scan", "--universe", "sp500",
            "--variant", "C", "--date", last.isoformat(), "--offline"]
    assert _cli(tmp_path, *argv) == 0
    out = capsys.readouterr().out
    assert "live_forward" in out
    journal_path = tmp_path / "signal_journal.jsonl"
    records = SignalJournal(journal_path).load()
    assert len(records) >= 1
    assert all(r.source == "live_forward" and r.side == "buy"
               for r in records)
    assert all(r.signal_date == last.isoformat() for r in records)

    # Re-running the same scan records nothing new.
    assert _cli(tmp_path, *argv) == 0
    assert "0 signal(s) recorded" in capsys.readouterr().out
    assert len(SignalJournal(journal_path).load()) == len(records)


def test_cli_record_scan_refuses_backfill(tmp_path, capsys):
    last = _seed_sp500_cache(tmp_path, end_today=True, dip_at_end=True)
    stale = (pd.Timestamp(last) - pd.offsets.BDay(1)).date()
    rc = _cli(
        tmp_path, "signals", "record-scan", "--universe", "sp500",
        "--variant", "C", "--date", stale.isoformat(), "--offline",
    )
    assert rc == 1
    assert "live_forward" in capsys.readouterr().err
    assert not (tmp_path / "signal_journal.jsonl").exists()


def test_cli_record_backtest_add_list_report(tmp_path, capsys):
    last = _seed_sp500_cache(tmp_path)
    rc = _cli(
        tmp_path, "signals", "record-backtest", "--universe", "sp500",
        "--variant", "C", "--start", "2025-11-03",
        "--end", last.isoformat(), "--offline",
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "source=backtest" in out
    records = SignalJournal(tmp_path / "signal_journal.jsonl").load()
    assert records and all(r.source == "backtest" for r in records)

    rc = _cli(
        tmp_path, "signals", "add", "--ticker", "AAPL", "--side", "sell",
        "--date", (last - timedelta(days=30)).isoformat(),
        "--strategy", "friend-idea", "--notes", "gut call",
    )
    assert rc == 0
    capsys.readouterr()

    rc = _cli(tmp_path, "signals", "list", "--source", "manual")
    assert rc == 0
    out = capsys.readouterr().out
    assert "AAPL" in out and "friend-idea" in out

    csv_path = tmp_path / "outcomes.csv"
    rc = _cli(
        tmp_path, "signals", "report", "--offline",
        "--csv", str(csv_path),
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Signal report" in out
    assert "backtest" in out and "manual" in out
    outcomes = pd.read_csv(csv_path)
    assert {"horizon", "directed_return", "excess_return", "status"} <= set(
        outcomes.columns
    )
    assert set(outcomes["horizon"]) == {1, 3, 5, 10, 20, 60}


def test_cli_report_empty_journal_is_friendly(tmp_path, capsys):
    assert _cli(tmp_path, "signals", "report", "--offline") == 0
    out = capsys.readouterr().out
    assert "record-scan" in out


# --------------------------------------------------------------------------
# Viewer page smoke (demo signals + real page render via AppTest)
# --------------------------------------------------------------------------

def test_demo_signal_records_are_labelled_synthetic():
    from dipbuyer.demo import DEMO_BENCHMARK, make_demo_data
    from dipbuyer.signal_tracking_page import demo_signal_records

    demo = make_demo_data(days=300)
    records = demo_signal_records(demo.prices, DEMO_BENCHMARK)
    assert records
    assert all(r.strategy_id == "DEMO@synthetic" for r in records)
    assert all("Synthetic DEMO" in r.notes for r in records)
    prices = pd.concat([demo.prices, demo.benchmark_prices],
                       ignore_index=True)
    evaluation = evaluate_signals(records, prices)
    assert len(evaluation.signals) == len(records)
    assert set(evaluation.signals["status"]) <= {
        "open", "awaiting_entry", "matured_all",
    }


def test_viewer_signal_tracking_page_renders_in_demo_mode():
    from streamlit.testing.v1 import AppTest

    app_path = (
        Path(__file__).resolve().parents[1] / "src" / "dipbuyer" / "app.py"
    )
    app = AppTest.from_file(str(app_path), default_timeout=180)
    app.session_state["demo"] = True
    app.session_state["page"] = "Signal Tracking"
    app.run()
    assert not app.exception, app.exception
    headers = [h.value for h in app.header]
    assert any("Did past signals work?" in h for h in headers)
