"""Provider interfaces and point-in-time record types.

Price data contract (long format, one row per ticker per day)::

    date, ticker, open, high, low, close, adj_close, volume

Adjusted prices are used for return/momentum/indicator calculations;
raw open/close are used for fill simulation.

Phase 2 adds fundamentals and earnings. Point-in-time discipline:

- A ``FundamentalsRecord`` carries ``as_of`` (the first date the numbers
  may be used) and ``fetched_at`` (when we downloaded them). Providers
  must only return records with ``as_of <= decision date`` — a snapshot
  fetched today must never leak into a backtest decision last year.
- An ``EarningsRecord`` carries the earnings date plus ``fetched_at`` and
  an optional ``known_from`` (when the date became known, if the source
  tells us). Earnings dates are normally scheduled and announced weeks
  ahead, so a cached calendar is treated as known in advance unless
  ``known_from`` says otherwise; see README limitations.
- Unknown stays unknown: missing data returns ``None``, never a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class FundamentalsRecord:
    """One point-in-time fundamentals snapshot for one ticker.

    Ratios are fractions (0.15 = 15%), except ``debt_to_equity`` which is a
    plain ratio (1.5 = $1.50 of debt per $1 of equity) and
    ``free_cash_flow`` which is in listing currency. ``None`` = unknown.
    """

    ticker: str
    as_of: date  # first decision date this record may be used for
    fetched_at: date | None = None
    roe: float | None = None  # return on equity, fraction
    roa: float | None = None  # return on assets, fraction
    profit_margin: float | None = None  # net margin, fraction
    debt_to_equity: float | None = None  # ratio, not percent
    free_cash_flow: float | None = None  # listing currency
    revenue_growth: float | None = None  # fraction, year over year
    # Phase 3 (quality-producer screen + pairs valuation confirmation).
    # All optional: older cache rows simply leave them unknown.
    market_cap: float | None = None  # listing currency, at snapshot date
    ebitda: float | None = None
    total_debt: float | None = None
    total_cash: float | None = None
    operating_margin: float | None = None  # fraction
    gross_margin: float | None = None  # fraction
    dividend_yield: float | None = None  # fraction (0.03 = 3%)
    payout_ratio: float | None = None  # fraction
    ev_ebitda: float | None = None  # multiple
    ev_ebit: float | None = None  # multiple; not supplied by yfinance info
    source: str = "unknown"


@dataclass(frozen=True)
class EarningsRecord:
    """One scheduled/reported earnings date for one ticker."""

    ticker: str
    earnings_date: date
    fetched_at: date | None = None
    known_from: date | None = None  # if set, unusable before this date
    source: str = "unknown"


@runtime_checkable
class PriceProvider(Protocol):
    """Anything that can return daily OHLCV in the contract format."""

    def get_prices(
        self, tickers: list[str], start: date, end: date
    ) -> pd.DataFrame:  # pragma: no cover - protocol
        ...


@runtime_checkable
class FundamentalsProvider(Protocol):
    """Point-in-time quality data (profitability, leverage, FCF)."""

    def get_fundamentals(
        self, ticker: str, as_of: date
    ) -> FundamentalsRecord | None:  # pragma: no cover - protocol
        """Latest record with ``as_of <= as_of`` (the decision date), or None."""
        ...

    def quality_score(self, ticker: str, as_of: date) -> float | None:
        # pragma: no cover - protocol
        ...


@runtime_checkable
class EarningsProvider(Protocol):
    """Earnings calendar."""

    def next_earnings_date(
        self, ticker: str, as_of: date
    ) -> date | None:  # pragma: no cover - protocol
        """First earnings date on/after ``as_of``, or None if unknown."""
        ...


class UnknownFundamentalsProvider:
    """No fundamentals data: quality is unknown, never fabricated."""

    def get_fundamentals(self, ticker: str, as_of: date) -> FundamentalsRecord | None:
        return None

    def quality_score(self, ticker: str, as_of: date) -> float | None:
        return None


class UnknownEarningsProvider:
    """No earnings data: dates unknown, so the veto cannot fire."""

    def next_earnings_date(self, ticker: str, as_of: date) -> date | None:
        return None


class RecordFundamentalsProvider:
    """Fundamentals from an in-memory record list (tests, notebooks).

    Enforces point-in-time discipline: only records with
    ``as_of <= decision date`` are visible, latest one wins.
    """

    def __init__(self, records: list[FundamentalsRecord]) -> None:
        self._by_ticker: dict[str, list[FundamentalsRecord]] = {}
        for record in records:
            self._by_ticker.setdefault(record.ticker, []).append(record)
        for rows in self._by_ticker.values():
            rows.sort(key=lambda r: r.as_of)

    def get_fundamentals(self, ticker: str, as_of: date) -> FundamentalsRecord | None:
        visible = [r for r in self._by_ticker.get(ticker, []) if r.as_of <= as_of]
        return visible[-1] if visible else None

    def quality_score(self, ticker: str, as_of: date) -> float | None:
        from dipbuyer.quality import quality_score_from_record

        return quality_score_from_record(self.get_fundamentals(ticker, as_of))


class RecordEarningsProvider:
    """Earnings from an in-memory record list (tests, notebooks)."""

    def __init__(self, records: list[EarningsRecord]) -> None:
        self._by_ticker: dict[str, list[EarningsRecord]] = {}
        for record in records:
            self._by_ticker.setdefault(record.ticker, []).append(record)
        for rows in self._by_ticker.values():
            rows.sort(key=lambda r: r.earnings_date)

    def next_earnings_date(self, ticker: str, as_of: date) -> date | None:
        for record in self._by_ticker.get(ticker, []):
            if record.earnings_date < as_of:
                continue
            if record.known_from is not None and record.known_from > as_of:
                continue  # not known yet on the decision date: no look-ahead
            return record.earnings_date
        return None
