"""Synthetic data builders. Tests never touch the network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_prices(
    ticker: str,
    closes: list[float] | np.ndarray,
    *,
    start: str = "2023-01-02",
    volume: float = 2_000_000.0,
    spread: float = 0.01,
) -> pd.DataFrame:
    """Long-format OHLCV from a close series (open = previous close)."""
    closes = np.asarray(closes, dtype=float)
    dates = pd.bdate_range(start, periods=len(closes))
    # Small overnight gap so next-open fills differ from signal-day closes.
    opens = np.concatenate([[closes[0]], closes[:-1] * 0.999])
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": opens,
            "high": np.maximum(opens, closes) * (1 + spread),
            "low": np.minimum(opens, closes) * (1 - spread),
            "close": closes,
            "adj_close": closes,
            "volume": volume,
        }
    )


def uptrend_then_dip(
    days: int = 300, start_price: float = 100.0, daily_growth: float = 0.0015,
    dip_days: int = 2, dip_pct: float = 0.04, bounce_days: int = 6,
    bounce_pct: float = 0.03,
) -> np.ndarray:
    """Long uptrend, sharp multi-day dip, then a bounce. The Dip Buyer setup."""
    trend_days = days - dip_days - bounce_days
    closes = [start_price * (1 + daily_growth) ** i for i in range(trend_days)]
    price = closes[-1]
    for _ in range(dip_days):
        price *= 1 - dip_pct
        closes.append(price)
    for _ in range(bounce_days):
        price *= 1 + bounce_pct
        closes.append(price)
    return np.array(closes)


@pytest.fixture
def constituents() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": "AAA", "name": "Alpha Corp", "sector": "Tech",
             "exchange": "NASDAQ", "currency": "USD", "as_of": "2026-12-23"},
            {"ticker": "BBB", "name": "Beta Corp", "sector": "Energy",
             "exchange": "NYSE", "currency": "USD", "as_of": "2026-12-23"},
            {"ticker": "CCC", "name": "Gamma Corp", "sector": "Tech",
             "exchange": "NASDAQ", "currency": "USD", "as_of": "2026-12-23"},
        ]
    )


@pytest.fixture
def dip_prices() -> pd.DataFrame:
    """AAA dips then bounces; BBB/CCC just trend up. Benchmark trends up."""
    frames = [
        make_prices("AAA", uptrend_then_dip()),
        make_prices("BBB", uptrend_then_dip(dip_days=0, bounce_days=0)),
        make_prices("CCC", uptrend_then_dip(dip_days=0, bounce_days=0, daily_growth=0.001)),
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def benchmark_prices() -> pd.DataFrame:
    return make_prices("SPY", uptrend_then_dip(dip_days=0, bounce_days=0, daily_growth=0.0008))
