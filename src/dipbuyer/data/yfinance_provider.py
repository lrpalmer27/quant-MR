"""yfinance price provider (Phase 1 data source).

yfinance is imported lazily so the core engine and tests never require it.
It is an unofficial Yahoo Finance client: expect occasional failures, empty
frames, and rate limits. Everything downloaded goes through the CSV cache.
TSX tickers use the ``.TO`` suffix (e.g. ``RY.TO``).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from dipbuyer.data.provider import empty_prices, normalize_prices


class YFinanceProvider:
    def get_prices(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "yfinance is not installed. Run: pip install -e . "
                "(or pip install -r requirements.txt)"
            ) from exc

        if not tickers:
            return empty_prices()

        # yfinance treats `end` as exclusive; add a day so `end` is included.
        raw = yf.download(
            tickers=tickers,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
            group_by="ticker",
        )
        if raw is None or len(raw) == 0:
            raise RuntimeError(
                f"yfinance returned no data for {tickers} ({start}..{end}). "
                "Check ticker symbols / network, or retry later (rate limits happen)."
            )
        return normalize_prices(_to_long(raw, tickers))


def _to_long(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Convert yfinance's wide/MultiIndex frame to the long price contract."""
    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        available = set(raw.columns.get_level_values(0))
        for ticker in tickers:
            if ticker not in available:
                continue
            sub = raw[ticker].reset_index().rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Adj Close": "adj_close",
                    "Volume": "volume",
                }
            )
            sub["ticker"] = ticker
            frames.append(sub)
    else:
        sub = raw.reset_index().rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        sub["ticker"] = tickers[0]
        frames.append(sub)

    if not frames:
        return empty_prices()
    out = pd.concat(frames, ignore_index=True)
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    return out
