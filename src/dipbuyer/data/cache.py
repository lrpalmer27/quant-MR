"""CSV price cache under ``data/cache/`` (gitignored).

yfinance is unofficial and rate-limited, so downloads are cached per ticker
and merged. Cached data also makes scans/backtests reproducible offline.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from dipbuyer.data.provider import PriceProvider, empty_prices, normalize_prices


def _safe_name(ticker: str) -> str:
    return ticker.replace("/", "_").replace("\\", "_")


class PriceCache:
    def __init__(self, root: str | Path = "data/cache") -> None:
        self.root = Path(root)

    def _path(self, ticker: str) -> Path:
        return self.root / f"{_safe_name(ticker)}.csv"

    def load(self, tickers: list[str]) -> pd.DataFrame:
        frames = []
        for ticker in tickers:
            path = self._path(ticker)
            if path.exists():
                frames.append(pd.read_csv(path, parse_dates=["date"]))
        if not frames:
            return empty_prices()
        return normalize_prices(pd.concat(frames, ignore_index=True))

    def save(self, prices: pd.DataFrame) -> None:
        if prices is None or len(prices) == 0:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        prices = normalize_prices(prices)
        for ticker, group in prices.groupby("ticker"):
            existing = self.load([str(ticker)])
            merged = normalize_prices(pd.concat([existing, group], ignore_index=True))
            merged.to_csv(self._path(str(ticker)), index=False)

    def covers(self, tickers: list[str], start: date, end: date) -> bool:
        """True if every ticker has cached rows spanning [start, end] roughly.

        A small tolerance is allowed because markets close on weekends and
        holidays: the first cached row may be a few days after ``start``.
        """
        cached = self.load(tickers)
        if len(cached) == 0:
            return False
        for ticker in tickers:
            rows = cached[cached["ticker"] == ticker]
            if len(rows) == 0:
                return False
            first, last = rows["date"].min().date(), rows["date"].max().date()
            if (first - start).days > 10 or (end - last).days > 10:
                return False
        return True


class CachedProvider:
    """PriceProvider that serves from cache and only downloads on a miss."""

    def __init__(self, provider: PriceProvider, cache: PriceCache) -> None:
        self.provider = provider
        self.cache = cache

    def get_prices(
        self, tickers: list[str], start: date, end: date, force_refresh: bool = False
    ) -> pd.DataFrame:
        if not force_refresh and self.cache.covers(tickers, start, end):
            cached = self.cache.load(tickers)
            mask = (cached["date"].dt.date >= start) & (cached["date"].dt.date <= end)
            return cached[mask].reset_index(drop=True)
        fresh = self.provider.get_prices(tickers, start, end)
        self.cache.save(fresh)
        merged = self.cache.load(tickers)
        mask = (merged["date"].dt.date >= start) & (merged["date"].dt.date <= end)
        return merged[mask].reset_index(drop=True)
