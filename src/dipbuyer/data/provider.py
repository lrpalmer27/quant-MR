"""Provider interfaces.

Price data contract (long format, one row per ticker per day)::

    date, ticker, open, high, low, close, adj_close, volume

Adjusted prices are used for return/momentum/indicator calculations;
raw open/close are used for fill simulation. Fundamentals and earnings
providers are Phase 2: the Phase 1 implementations honestly return
"unknown" (None) and never fabricate data.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

import pandas as pd

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]


def empty_prices() -> pd.DataFrame:
    df = pd.DataFrame(columns=PRICE_COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df


def normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a frame to the price contract: types, sorting, dedupe."""
    if df is None or len(df) == 0:
        return empty_prices()
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["ticker"] = out["ticker"].astype(str)
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["adj_close"] = out["adj_close"].fillna(out["close"])
    out = out.dropna(subset=["close"])
    out = out.drop_duplicates(subset=["date", "ticker"], keep="last")
    return out[PRICE_COLUMNS].sort_values(["ticker", "date"]).reset_index(drop=True)


@runtime_checkable
class PriceProvider(Protocol):
    """Anything that can return daily OHLCV in the contract format."""

    def get_prices(
        self, tickers: list[str], start: date, end: date
    ) -> pd.DataFrame:  # pragma: no cover - protocol
        ...


@runtime_checkable
class FundamentalsProvider(Protocol):
    """Quality data (profitability, leverage). Phase 2."""

    def quality_score(self, ticker: str, as_of: date) -> float | None: ...


@runtime_checkable
class EarningsProvider(Protocol):
    """Earnings calendar. Phase 2."""

    def next_earnings_date(self, ticker: str, as_of: date) -> date | None: ...


class UnknownFundamentalsProvider:
    """Phase 1 stub: quality is unknown, so the quality filter stays off."""

    def quality_score(self, ticker: str, as_of: date) -> float | None:
        return None


class UnknownEarningsProvider:
    """Phase 1 stub: earnings dates unknown, so the veto stays off."""

    def next_earnings_date(self, ticker: str, as_of: date) -> date | None:
        return None
