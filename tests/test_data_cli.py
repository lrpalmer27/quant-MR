from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_prices, uptrend_then_dip

from dipbuyer.cli import main
from dipbuyer.data.cache import CachedProvider, PriceCache
from dipbuyer.data.provider import (
    UnknownEarningsProvider,
    UnknownFundamentalsProvider,
    normalize_prices,
)
from dipbuyer.universe import load_universe

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_normalize_prices_contract():
    raw = pd.DataFrame(
        {"date": ["2024-01-03", "2024-01-02"], "ticker": ["AAA", "AAA"],
         "open": [1, 1], "high": [2, 2], "low": [1, 1], "close": [2, 1],
         "adj_close": [None, 1], "volume": [100, 100]}
    )
    out = normalize_prices(raw)
    assert out["date"].is_monotonic_increasing
    assert out["adj_close"].notna().all()  # filled from close


def test_cache_round_trip_and_cached_provider(tmp_path):
    cache = PriceCache(tmp_path / "cache")
    prices = make_prices("AAA", uptrend_then_dip(days=60, dip_days=0, bounce_days=0))
    cache.save(prices)
    loaded = cache.load(["AAA"])
    assert len(loaded) == 60

    class ExplodingProvider:
        def get_prices(self, tickers, start, end):
            raise AssertionError("should have served from cache")

    provider = CachedProvider(ExplodingProvider(), cache)
    start = prices["date"].min().date()
    end = prices["date"].max().date()
    served = provider.get_prices(["AAA"], start, end)
    assert len(served) == 60
    assert cache.covers(["AAA"], start, end)
    assert not cache.covers(["AAA"], date(2000, 1, 1), end)


def test_unknown_providers_never_fabricate():
    assert UnknownFundamentalsProvider().quality_score("AAA", date.today()) is None
    assert UnknownEarningsProvider().next_earnings_date("AAA", date.today()) is None


def test_load_universes_and_us_dedupe():
    sp500 = load_universe("sp500", CONFIG_DIR)
    tsx = load_universe("tsx", CONFIG_DIR)
    us = load_universe("us", CONFIG_DIR)
    assert sp500.benchmark == "SPY"
    # Headline benchmark is always S&P 500; XIC is secondary context.
    assert tsx.benchmark == "SPY"
    assert tsx.secondary_benchmark == "XIC.TO"
    assert all(t.endswith(".TO") for t in tsx.tickers)
    assert len(us.tickers) == len(set(us.tickers))  # overlaps deduplicated
    assert "AAPL" in us.tickers
    with pytest.raises(KeyError):
        load_universe("nope", CONFIG_DIR)


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "Mean Reversion Buyer" in out and "dipbuyer" in out


def test_cli_scan_and_backtest_offline_from_cache(tmp_path, capsys):
    # Seed the cache with synthetic data for the sp500 seed tickers so the
    # CLI runs end-to-end offline.
    universe = load_universe("sp500", CONFIG_DIR)
    cache = PriceCache(tmp_path / "cache")
    frames = []
    for i, ticker in enumerate(universe.tickers):
        closes = uptrend_then_dip(daily_growth=0.001 + 0.00005 * i)
        frames.append(make_prices(ticker, closes, start="2025-01-06"))
    frames.append(make_prices("SPY", uptrend_then_dip(dip_days=0, bounce_days=0),
                              start="2025-01-06"))
    cache.save(pd.concat(frames, ignore_index=True))
    last_date = frames[0]["date"].max().date().isoformat()

    rc = main([
        "--config-dir", str(CONFIG_DIR), "--data-dir", str(tmp_path),
        "scan", "--universe", "sp500", "--variant", "C",
        "--date", last_date, "--offline",
    ])
    assert rc == 0
    assert "eligible candidates" in capsys.readouterr().out

    rc = main([
        "--config-dir", str(CONFIG_DIR), "--data-dir", str(tmp_path),
        "backtest", "--universe", "sp500", "--variant", "C",
        "--start", "2025-11-03", "--end", last_date, "--offline",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "survivorship" in out.lower()
    assert "Saved run" in out
