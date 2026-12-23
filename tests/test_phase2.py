"""Phase 2 tests: quality filter, earnings veto, PIT constituents, TSX refresh.

Synthetic data only; no network. Providers are in-memory records or
tmp-path CSV caches.
"""

from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_prices, uptrend_then_dip

from dipbuyer.backtest import run_backtest
from dipbuyer.cli import main
from dipbuyer.config import StrategyConfig, load_variants
from dipbuyer.data.cache import PriceCache
from dipbuyer.data.fundamentals import (
    CachedEarningsProvider,
    CachedFundamentalsProvider,
    earnings_records_from_dates,
    fundamentals_record_from_info,
    save_earnings_csv,
    save_fundamentals_csv,
)
from dipbuyer.data.provider import (
    EarningsRecord,
    FundamentalsRecord,
    RecordEarningsProvider,
    RecordFundamentalsProvider,
)
from dipbuyer.quality import assess_quality, quality_score_from_record
from dipbuyer.scoring import ranked_candidates
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.strategy import exit_reason, passes_filters
from dipbuyer.universe import constituents_on, load_universe, pit_coverage

MIN_DV = 20_000_000.0
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
START = date(2023, 1, 2)


def good_record(ticker="AAA", as_of=START) -> FundamentalsRecord:
    return FundamentalsRecord(
        ticker=ticker, as_of=as_of, fetched_at=as_of, roe=0.18, roa=0.08,
        profit_margin=0.15, debt_to_equity=0.8, free_cash_flow=1e9,
        revenue_growth=0.10, source="test",
    )


def bad_record(ticker="AAA", as_of=START) -> FundamentalsRecord:
    return FundamentalsRecord(
        ticker=ticker, as_of=as_of, fetched_at=as_of, roe=-0.05, roa=-0.02,
        profit_margin=-0.03, debt_to_equity=5.0, free_cash_flow=-2e8,
        revenue_growth=-0.10, source="test",
    )


def _row(**overrides) -> pd.Series:
    base = {
        "ticker": "AAA", "sector": "Tech", "close": 100.0, "adj_close": 100.0,
        "sma5": 101.0, "sma200": 90.0, "above_sma200": True, "rsi": 4.0,
        "zscore20": -2.0, "momentum_6_1": 0.15, "avg_dollar_volume": 50_000_000.0,
        "ibs": 0.1, "volume_ratio": 2.0, "down_streak": 3, "atr14": 2.0,
        "atr_pct": 0.02, "ret5": -0.08, "realized_vol": 0.25, "dist_sma200": 0.11,
        "beta": 1.0, "in_universe": True,
        "quality_status": "pass", "quality_score": 0.8, "quality_reasons": "ok",
        "next_earnings_date": "", "earnings_days": float("nan"),
    }
    base.update(overrides)
    return pd.Series(base)


# --- Quality assessment ----------------------------------------------------

def test_quality_pass_fail_unknown():
    cfg = StrategyConfig()
    assert assess_quality(good_record(), cfg).status == "pass"
    failed = assess_quality(bad_record(), cfg)
    assert failed.status == "fail"
    assert any("debt/equity" in r for r in failed.reasons)
    assert assess_quality(None, cfg).status == "unknown"
    sparse = FundamentalsRecord(ticker="AAA", as_of=START, roe=0.2)
    assert assess_quality(sparse, cfg).status == "unknown"  # 1 check < 2 needed
    assert quality_score_from_record(good_record()) > quality_score_from_record(bad_record())
    assert quality_score_from_record(None) is None


def test_quality_thresholds_are_configurable():
    levered = FundamentalsRecord(
        ticker="AAA", as_of=START, roe=0.2, profit_margin=0.1,
        debt_to_equity=4.0, free_cash_flow=1e8,
    )
    assert assess_quality(levered, StrategyConfig()).status == "fail"
    relaxed = StrategyConfig(quality_max_debt_to_equity=5.0)
    assert assess_quality(levered, relaxed).status == "pass"


def test_fundamentals_provider_is_point_in_time():
    provider = RecordFundamentalsProvider([
        good_record(as_of=date(2024, 1, 1)),
        bad_record(as_of=date(2025, 6, 1)),
    ])
    # Future-dated record must not leak into earlier decisions.
    assert provider.get_fundamentals("AAA", date(2024, 6, 1)).roe == pytest.approx(0.18)
    assert provider.get_fundamentals("AAA", date(2023, 6, 1)) is None
    assert provider.get_fundamentals("AAA", date(2025, 6, 1)).roe == pytest.approx(-0.05)
    assert provider.quality_score("AAA", date(2023, 6, 1)) is None


def test_fundamentals_csv_cache_round_trip(tmp_path):
    path = tmp_path / "fundamentals.csv"
    save_fundamentals_csv([good_record()], path)
    provider = CachedFundamentalsProvider(path)
    assert provider.get_fundamentals("AAA", date(2024, 1, 1)).profit_margin == pytest.approx(0.15)
    assert provider.get_fundamentals("AAA", date(2022, 1, 1)) is None
    assert CachedFundamentalsProvider(tmp_path / "missing.csv").get_fundamentals(
        "AAA", date(2024, 1, 1)) is None


def test_yfinance_info_parsing_converts_debt_to_equity_percent():
    info = {
        "returnOnEquity": 0.25, "returnOnAssets": 0.10, "profitMargins": 0.20,
        "debtToEquity": 150.0, "freeCashflow": 5e9, "revenueGrowth": 0.12,
    }
    record = fundamentals_record_from_info("AAA", info, date(2026, 12, 23))
    assert record.debt_to_equity == pytest.approx(1.5)  # percent -> ratio
    assert record.as_of == date(2026, 12, 23)  # snapshot usable from fetch date
    assert fundamentals_record_from_info("AAA", {}, date(2026, 12, 23)) is None
    assert fundamentals_record_from_info("AAA", None, date(2026, 12, 23)) is None


# --- Earnings ---------------------------------------------------------------

def test_earnings_provider_next_date_and_known_from():
    provider = RecordEarningsProvider([
        EarningsRecord("AAA", date(2024, 2, 1)),
        EarningsRecord("AAA", date(2024, 5, 1), known_from=date(2024, 4, 15)),
    ])
    assert provider.next_earnings_date("AAA", date(2024, 1, 15)) == date(2024, 2, 1)
    # The May date is not known yet in March: no look-ahead, returns None
    # rather than leaking the scheduled date early.
    assert provider.next_earnings_date("AAA", date(2024, 3, 1)) is None
    assert provider.next_earnings_date("AAA", date(2024, 4, 20)) == date(2024, 5, 1)
    assert provider.next_earnings_date("ZZZ", date(2024, 1, 1)) is None


def test_earnings_csv_cache_and_date_parsing(tmp_path):
    records = earnings_records_from_dates(
        "AAA", pd.DatetimeIndex(["2026-02-01", "2026-05-01", "2026-02-01"]),
        date(2026, 1, 1),
    )
    assert [r.earnings_date for r in records] == [date(2026, 2, 1), date(2026, 5, 1)]
    path = tmp_path / "earnings.csv"
    save_earnings_csv(records, path)
    provider = CachedEarningsProvider(path)
    assert provider.next_earnings_date("AAA", date(2026, 1, 15)) == date(2026, 2, 1)
    assert earnings_records_from_dates("AAA", None, date(2026, 1, 1)) == []


def test_earnings_veto_filter_boundaries():
    cfg = StrategyConfig(earnings_veto=True, earnings_veto_days=5)
    inside = _row(earnings_days=5.0, next_earnings_date="2026-01-10")
    ok, failures = passes_filters(inside, cfg, MIN_DV)
    assert not ok and any("earnings in 5d" in f for f in failures)
    outside = _row(earnings_days=6.0, next_earnings_date="2026-01-11")
    assert passes_filters(outside, cfg, MIN_DV)[0]
    unknown = _row()  # earnings_days NaN: never vetoes
    assert passes_filters(unknown, cfg, MIN_DV)[0]
    off = StrategyConfig(earnings_veto=False)
    assert passes_filters(inside, off, MIN_DV)[0]


def test_quality_filter_in_passes_filters():
    cfg = StrategyConfig(require_quality=True)
    assert passes_filters(_row(quality_status="pass"), cfg, MIN_DV)[0]
    ok, failures = passes_filters(
        _row(quality_status="fail", quality_reasons="ROE -5.0% below 0% floor"),
        cfg, MIN_DV)
    assert not ok and any("quality filter failed" in f for f in failures)
    ok, failures = passes_filters(_row(quality_status="unknown"), cfg, MIN_DV)
    assert not ok and any("quality unknown" in f for f in failures)
    # Variant C does not care.
    assert passes_filters(_row(quality_status="fail"), StrategyConfig(), MIN_DV)[0]


def test_exit_before_earnings():
    cfg = StrategyConfig(earnings_veto=True, earnings_exit_within_days=1)
    row = _row(adj_close=99.0, sma5=101.0, earnings_days=1.0,
               next_earnings_date="2026-01-10")
    assert exit_reason(row, cfg, entry_price=100.0, entry_atr=2.0,
                       hold_days=2) == "earnings_exit"
    row_far = _row(adj_close=99.0, sma5=101.0, earnings_days=3.0)
    assert exit_reason(row_far, cfg, entry_price=100.0, entry_atr=2.0,
                       hold_days=2) is None
    row_unknown = _row(adj_close=99.0, sma5=101.0)  # NaN: no forced exit
    assert exit_reason(row_unknown, cfg, entry_price=100.0, entry_atr=2.0,
                       hold_days=2) is None


# --- Snapshot / backtest integration ---------------------------------------

def _run(dip_prices, benchmark_prices, constituents, cfg, **providers):
    dates = sorted(dip_prices["date"].unique())
    return run_backtest(
        dip_prices, constituents, cfg,
        universe_name="test", benchmark_ticker="SPY",
        benchmark_prices=benchmark_prices, min_dollar_volume=MIN_DV,
        start=dates[210].date(), end=dates[-1].date(), **providers,
    )


def test_variant_g_trades_only_with_known_good_quality(
        dip_prices, benchmark_prices, constituents):
    cfg = StrategyConfig(require_quality=True)
    good = RecordFundamentalsProvider([good_record()])
    result = _run(dip_prices, benchmark_prices, constituents, cfg,
                  fundamentals_provider=good)
    assert len(result.trades) >= 1

    bad = RecordFundamentalsProvider([bad_record()])
    assert len(_run(dip_prices, benchmark_prices, constituents, cfg,
                    fundamentals_provider=bad).trades) == 0

    # Snapshot fetched after the dip: invisible to past decisions.
    future = RecordFundamentalsProvider([good_record(as_of=date(2030, 1, 1))])
    assert len(_run(dip_prices, benchmark_prices, constituents, cfg,
                    fundamentals_provider=future).trades) == 0

    # No provider at all: unknown everywhere, no entries, loud warning.
    result = _run(dip_prices, benchmark_prices, constituents, cfg)
    assert len(result.trades) == 0
    assert any("no fundamentals provider" in w for w in result.warnings)


def test_variant_h_veto_blocks_entry_and_exits_before_earnings(
        dip_prices, benchmark_prices, constituents):
    dates = sorted(dip_prices["date"].unique())
    dip_day = dates[-7].date()
    cfg = StrategyConfig(earnings_veto=True, earnings_veto_days=5)

    soon = RecordEarningsProvider(
        [EarningsRecord("AAA", dip_day + timedelta(days=3))])
    assert len(_run(dip_prices, benchmark_prices, constituents, cfg,
                    earnings_provider=soon).trades) == 0

    unknown = RecordEarningsProvider([])
    assert len(_run(dip_prices, benchmark_prices, constituents, cfg,
                    earnings_provider=unknown).trades) >= 1

    # Earnings 7 calendar days after the dip: entry allowed (>5d), then
    # the position must exit before the report. Fixed-hold exit mode so
    # the bounce exit cannot fire first and mask the earnings exit.
    cfg_exit = StrategyConfig(
        earnings_veto=True, earnings_veto_days=5, exit_mode="fixed",
        time_stop_days=10, disaster_stop_mode="none",
    )
    later = RecordEarningsProvider(
        [EarningsRecord("AAA", dip_day + timedelta(days=7))])
    result = _run(dip_prices, benchmark_prices, constituents, cfg_exit,
                  earnings_provider=later)
    assert len(result.trades) >= 1
    assert result.trades.iloc[0]["exit_reason"] == "earnings_exit"


def test_snapshot_shows_quality_and_earnings(dip_prices, benchmark_prices, constituents):
    dates = sorted(dip_prices["date"].unique())
    dip_day = dates[-7]
    cfg = StrategyConfig(require_quality=True, earnings_veto=True)
    indicators = compute_indicator_frame(dip_prices, benchmark_prices, cfg.rsi_period)
    snapshot = snapshot_for_date(
        indicators, constituents, cfg, MIN_DV, as_of=dip_day,
        fundamentals_provider=RecordFundamentalsProvider([good_record()]),
        earnings_provider=RecordEarningsProvider(
            [EarningsRecord("AAA", dip_day.date() + timedelta(days=20))]),
    )
    aaa = snapshot[snapshot["ticker"] == "AAA"].iloc[0]
    assert aaa["quality_status"] == "pass"
    assert aaa["earnings_days"] == 20
    assert "AAA" in ranked_candidates(snapshot)["ticker"].tolist()
    bbb = snapshot[snapshot["ticker"] == "BBB"].iloc[0]
    assert bbb["quality_status"] == "unknown"
    assert "earnings date unknown" in bbb["risk_flags"]


# --- Point-in-time constituents ---------------------------------------------

def _pit_constituents(aaa_from: str, aaa_to: str) -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAA", "name": "Alpha", "sector": "Tech", "exchange": "NASDAQ",
         "currency": "USD", "as_of": "2026-12-23",
         "effective_from": aaa_from, "effective_to": aaa_to},
        {"ticker": "BBB", "name": "Beta", "sector": "Energy", "exchange": "NYSE",
         "currency": "USD", "as_of": "2026-12-23",
         "effective_from": "2023-01-01", "effective_to": ""},
        {"ticker": "CCC", "name": "Gamma", "sector": "Tech", "exchange": "NASDAQ",
         "currency": "USD", "as_of": "2026-12-23",
         "effective_from": "2023-01-01", "effective_to": ""},
    ])


def test_constituents_on_and_pit_coverage(constituents):
    pit = _pit_constituents("2023-01-01", "2024-06-30")
    assert "AAA" in constituents_on(pit, date(2024, 6, 30))["ticker"].tolist()
    assert "AAA" not in constituents_on(pit, date(2024, 7, 1))["ticker"].tolist()
    assert pit_coverage(pit, date(2023, 6, 1), date(2025, 1, 1))
    assert not pit_coverage(pit, date(2022, 6, 1), date(2025, 1, 1))
    # Legacy seed-style rows (no effective dates) never claim coverage.
    assert not pit_coverage(constituents, date(2023, 6, 1), date(2025, 1, 1))
    # ...but membership is open-ended for backward compatibility.
    assert "AAA" in constituents_on(constituents, date(2020, 1, 1))["ticker"].tolist()


def test_delisted_ticker_tradable_before_removal_not_after(
        dip_prices, benchmark_prices):
    dates = sorted(dip_prices["date"].unique())
    dip_day = dates[-7].date()
    cfg = StrategyConfig()

    # AAA still a member on the dip day, removed shortly after: tradable,
    # and the survivorship warning is replaced by the PIT note.
    pit = _pit_constituents("2023-01-01", (dip_day + timedelta(days=30)).isoformat())
    result = _run(dip_prices, benchmark_prices, pit, cfg)
    assert len(result.trades) >= 1
    assert any("Point-in-time constituents" in w for w in result.warnings)
    assert not any("survivorship bias" in w for w in result.warnings)

    # AAA removed before the dip: never entered, even though prices exist.
    removed = _pit_constituents(
        "2023-01-01", (dip_day - timedelta(days=30)).isoformat())
    result = _run(dip_prices, benchmark_prices, removed, cfg)
    assert "AAA" not in result.trades["ticker"].tolist() if len(result.trades) else True
    assert len(result.trades) == 0


def test_universe_csv_backward_compatible_and_pit(tmp_path):
    universes = tmp_path / "universes"
    universes.mkdir()
    (universes / "sp500.csv").write_text(
        "ticker,name,sector,exchange,currency,as_of\n"
        "AAA,Alpha,Tech,NASDAQ,USD,2026-12-23\n"
    )
    (universes / "nasdaq100.csv").write_text(
        "ticker,name,sector,exchange,currency,as_of,effective_from,effective_to\n"
        "AAA,Alpha,Tech,NASDAQ,USD,2026-12-23,2020-01-01,\n"
        "OLD,Old Corp,Energy,NASDAQ,USD,2026-12-23,2020-01-01,2022-12-31\n"
    )
    (universes / "tsx.csv").write_text(
        "ticker,name,sector,exchange,currency,as_of,effective_from,effective_to\n"
        "RY.TO,Royal Bank,Financials,TSX,CAD,2026-12-23,,\n"
    )
    sp500 = load_universe("sp500", tmp_path)
    assert sp500.tickers == ["AAA"]
    nasdaq = load_universe("nasdaq100", tmp_path)
    assert nasdaq.tickers == ["AAA", "OLD"]  # removed ticker still downloadable
    assert nasdaq.tickers_on(date(2023, 6, 1)) == ["AAA"]
    assert nasdaq.tickers_on(date(2021, 6, 1)) == ["AAA", "OLD"]
    assert nasdaq.has_pit_coverage(date(2021, 1, 1), date(2023, 1, 1))


# --- TSX refresh -------------------------------------------------------------

def _refresh_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "refresh_universes.py"
    spec = importlib.util.spec_from_file_location("refresh_universes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tsx_ticker_normalization_and_pit_merge():
    refresh = _refresh_module()
    assert refresh.normalize_tsx_ticker("RY") == "RY.TO"
    assert refresh.normalize_tsx_ticker("CTC.A") == "CTC-A.TO"
    assert refresh.normalize_tsx_ticker("SHOP.TO") == "SHOP.TO"

    existing = pd.DataFrame([
        {"ticker": "RY.TO", "name": "Royal Bank", "sector": "Financials",
         "exchange": "TSX", "currency": "CAD", "as_of": "2026-12-23",
         "effective_from": "", "effective_to": ""},
        {"ticker": "OLD.TO", "name": "Old Co", "sector": "Energy",
         "exchange": "TSX", "currency": "CAD", "as_of": "2026-12-23",
         "effective_from": "", "effective_to": ""},
    ])
    fresh = pd.DataFrame([
        {"ticker": "RY.TO", "name": "Royal Bank of Canada", "sector": "Financials",
         "exchange": "TSX", "currency": "CAD", "as_of": "2027-01-15",
         "effective_from": "", "effective_to": ""},
        {"ticker": "NEW.TO", "name": "New Co", "sector": "Tech",
         "exchange": "TSX", "currency": "CAD", "as_of": "2027-01-15",
         "effective_from": "", "effective_to": ""},
    ])
    merged = refresh.merge_constituents(existing, fresh, date(2027, 1, 15))
    by_ticker = {r["ticker"]: r for _, r in merged.iterrows()}
    assert by_ticker["OLD.TO"]["effective_to"] == "2027-01-14"  # removed, kept as history
    assert by_ticker["NEW.TO"]["effective_from"] == "2027-01-15"
    assert by_ticker["RY.TO"]["effective_to"] == ""
    assert by_ticker["RY.TO"]["name"] == "Royal Bank of Canada"


def test_refresh_failure_leaves_file_untouched(tmp_path, monkeypatch):
    refresh = _refresh_module()
    out = tmp_path / "tsx.csv"
    original = (
        "ticker,name,sector,exchange,currency,as_of,effective_from,effective_to\n"
        "RY.TO,Royal Bank,Financials,TSX,CAD,2026-12-23,,\n"
    )
    out.write_text(original)

    def boom(url):
        raise RuntimeError("no network")

    monkeypatch.setattr(refresh.pd, "read_html", boom)
    assert refresh.refresh("tsx", tmp_path, today=date(2027, 1, 15)) is False
    assert out.read_text() == original


# --- Variants + CLI ----------------------------------------------------------

def test_variants_yaml_includes_g_h_gh():
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    assert {"G", "H", "GH"} <= set(variants)
    assert variants["G"].require_quality is True
    assert variants["G"].earnings_veto is False
    assert variants["H"].earnings_veto is True
    assert variants["H"].earnings_veto_days == 5
    assert variants["GH"].require_quality and variants["GH"].earnings_veto


def test_cli_compare_g_h_offline_from_cache(tmp_path, capsys):
    universe = load_universe("sp500", CONFIG_DIR)
    cache = PriceCache(tmp_path / "cache")
    frames = []
    for i, ticker in enumerate(universe.tickers):
        closes = uptrend_then_dip(daily_growth=0.001 + 0.00005 * i)
        frames.append(make_prices(ticker, closes, start="2025-01-06"))
    frames.append(make_prices("SPY", uptrend_then_dip(dip_days=0, bounce_days=0),
                              start="2025-01-06"))
    cache.save(pd.concat(frames, ignore_index=True))
    last_date = frames[0]["date"].max().date()

    # Seed Phase 2 caches: good quality for everyone (as of before the
    # window), earnings far in the future so H matches C here.
    save_fundamentals_csv(
        [good_record(ticker=t, as_of=date(2025, 1, 6)) for t in universe.tickers],
        tmp_path / "fundamentals.csv",
    )
    save_earnings_csv(
        [EarningsRecord(t, last_date + timedelta(days=90)) for t in universe.tickers],
        tmp_path / "earnings.csv",
    )

    rc = main([
        "--config-dir", str(CONFIG_DIR), "--data-dir", str(tmp_path),
        "compare", "--universe", "sp500", "--variants", "C", "G", "H", "GH",
        "--start", "2025-11-03", "--end", last_date.isoformat(),
        "--offline", "--no-save",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    for variant in ("C", "G", "H", "GH"):
        assert variant in out
    assert "survivorship" in out.lower()  # seed list has no PIT coverage

    rc = main([
        "--config-dir", str(CONFIG_DIR), "--data-dir", str(tmp_path),
        "scan", "--universe", "sp500", "--variant", "G",
        "--date", last_date.isoformat(), "--offline", "--no-save",
    ])
    assert rc == 0
    assert "eligible candidates" in capsys.readouterr().out
