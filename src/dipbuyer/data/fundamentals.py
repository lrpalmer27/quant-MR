"""Cached fundamentals + earnings providers, and yfinance fetchers.

Cache files (under ``data/``, gitignored):

- ``fundamentals.csv``: one row per snapshot —
  ``ticker, as_of, fetched_at, roe, roa, profit_margin, debt_to_equity,
  free_cash_flow, revenue_growth, source``
- ``earnings.csv``: one row per earnings date —
  ``ticker, earnings_date, known_from, fetched_at, source``

``dipbuyer download-data`` refreshes both. Scans/backtests read only the
cache, so results are reproducible offline and a backtest can never
silently pick up numbers fetched after the fact: fundamentals are only
visible to decisions on/after their ``as_of`` date.

yfinance fundamentals are a *current snapshot* (``Ticker.info``), so a
fresh fetch gets ``as_of = fetched_at = today``. That means variant G
backtests over past years will mostly see "quality unknown" until
snapshots accumulate — that is the honest answer, not a bug. See the
README limitations section for exactly what is/isn't point-in-time.

yfinance is imported lazily; the core engine and tests never require it.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from dipbuyer.data.provider import (
    EarningsRecord,
    FundamentalsRecord,
    RecordEarningsProvider,
    RecordFundamentalsProvider,
)

FUNDAMENTALS_COLUMNS = [
    "ticker", "as_of", "fetched_at", "roe", "roa", "profit_margin",
    "debt_to_equity", "free_cash_flow", "revenue_growth",
    # Phase 3 screen/valuation fields; blank in older cache rows = unknown.
    "market_cap", "ebitda", "total_debt", "total_cash", "operating_margin",
    "gross_margin", "dividend_yield", "payout_ratio", "ev_ebitda", "ev_ebit",
    "source",
]
_EXTRA_FIELDS = [
    "market_cap", "ebitda", "total_debt", "total_cash", "operating_margin",
    "gross_margin", "dividend_yield", "payout_ratio", "ev_ebitda", "ev_ebit",
]
EARNINGS_COLUMNS = ["ticker", "earnings_date", "known_from", "fetched_at", "source"]


def _to_date(value: Any) -> date | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) or math.isinf(out) else out


# ---------------------------------------------------------------------------
# Cache-backed providers (read-only; safe offline)
# ---------------------------------------------------------------------------

class CachedFundamentalsProvider(RecordFundamentalsProvider):
    """Fundamentals from ``data/fundamentals.csv`` (empty if file missing)."""

    def __init__(self, path: str | Path = "data/fundamentals.csv") -> None:
        self.path = Path(path)
        super().__init__(load_fundamentals_csv(self.path))


class CachedEarningsProvider(RecordEarningsProvider):
    """Earnings from ``data/earnings.csv`` (empty if file missing)."""

    def __init__(self, path: str | Path = "data/earnings.csv") -> None:
        self.path = Path(path)
        super().__init__(load_earnings_csv(self.path))


def load_fundamentals_csv(path: str | Path) -> list[FundamentalsRecord]:
    path = Path(path)
    if not path.exists():
        return []
    df = pd.read_csv(path, dtype=str)
    records: list[FundamentalsRecord] = []
    for row in df.to_dict("records"):
        as_of = _to_date(row.get("as_of"))
        ticker = str(row.get("ticker") or "").strip()
        if not ticker or as_of is None:
            continue
        records.append(
            FundamentalsRecord(
                ticker=ticker,
                as_of=as_of,
                fetched_at=_to_date(row.get("fetched_at")),
                roe=_to_float(row.get("roe")),
                roa=_to_float(row.get("roa")),
                profit_margin=_to_float(row.get("profit_margin")),
                debt_to_equity=_to_float(row.get("debt_to_equity")),
                free_cash_flow=_to_float(row.get("free_cash_flow")),
                revenue_growth=_to_float(row.get("revenue_growth")),
                **{f: _to_float(row.get(f)) for f in _EXTRA_FIELDS},
                source=str(row.get("source") or "csv"),
            )
        )
    return records


def load_earnings_csv(path: str | Path) -> list[EarningsRecord]:
    path = Path(path)
    if not path.exists():
        return []
    df = pd.read_csv(path, dtype=str)
    records: list[EarningsRecord] = []
    for row in df.to_dict("records"):
        earnings_date = _to_date(row.get("earnings_date"))
        ticker = str(row.get("ticker") or "").strip()
        if not ticker or earnings_date is None:
            continue
        records.append(
            EarningsRecord(
                ticker=ticker,
                earnings_date=earnings_date,
                fetched_at=_to_date(row.get("fetched_at")),
                known_from=_to_date(row.get("known_from")),
                source=str(row.get("source") or "csv"),
            )
        )
    return records


def save_fundamentals_csv(records: list[FundamentalsRecord], path: str | Path) -> None:
    """Merge records into the cache CSV (dedupe ticker+as_of, newest wins)."""
    path = Path(path)
    merged = {(r.ticker, r.as_of): r for r in load_fundamentals_csv(path)}
    for record in records:
        merged[(record.ticker, record.as_of)] = record
    rows = [
        {
            "ticker": r.ticker, "as_of": r.as_of.isoformat(),
            "fetched_at": r.fetched_at.isoformat() if r.fetched_at else "",
            "roe": r.roe, "roa": r.roa, "profit_margin": r.profit_margin,
            "debt_to_equity": r.debt_to_equity,
            "free_cash_flow": r.free_cash_flow,
            "revenue_growth": r.revenue_growth,
            **{f: getattr(r, f) for f in _EXTRA_FIELDS},
            "source": r.source,
        }
        for r in sorted(merged.values(), key=lambda r: (r.ticker, r.as_of))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FUNDAMENTALS_COLUMNS).to_csv(path, index=False)


def save_earnings_csv(records: list[EarningsRecord], path: str | Path) -> None:
    """Merge records into the cache CSV (dedupe ticker+earnings_date)."""
    path = Path(path)
    merged = {(r.ticker, r.earnings_date): r for r in load_earnings_csv(path)}
    for record in records:
        merged[(record.ticker, record.earnings_date)] = record
    rows = [
        {
            "ticker": r.ticker, "earnings_date": r.earnings_date.isoformat(),
            "known_from": r.known_from.isoformat() if r.known_from else "",
            "fetched_at": r.fetched_at.isoformat() if r.fetched_at else "",
            "source": r.source,
        }
        for r in sorted(merged.values(), key=lambda r: (r.ticker, r.earnings_date))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=EARNINGS_COLUMNS).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# yfinance parsing (pure functions, unit-tested with synthetic payloads)
# ---------------------------------------------------------------------------

def fundamentals_record_from_info(
    ticker: str, info: dict[str, Any] | None, fetched_at: date
) -> FundamentalsRecord | None:
    """Build a record from a yfinance ``Ticker.info`` dict.

    Field notes (Yahoo conventions): ``returnOnEquity``/``returnOnAssets``/
    ``profitMargins``/``revenueGrowth`` are fractions; ``debtToEquity``
    is a *percent* (150 means 1.5x) and is converted to a ratio here;
    ``freeCashflow`` is listing currency. Missing fields stay ``None``.
    Returns ``None`` only when the payload has no usable fields at all.
    """
    if not info:
        return None
    debt_to_equity = _to_float(info.get("debtToEquity"))
    if debt_to_equity is not None:
        debt_to_equity = debt_to_equity / 100.0
    dividend_yield = _to_float(info.get("dividendYield"))
    if dividend_yield is not None:
        dividend_yield = dividend_yield / 100.0  # Yahoo percent -> fraction
    record = FundamentalsRecord(
        ticker=ticker,
        as_of=fetched_at,  # current snapshot: usable from fetch date only
        fetched_at=fetched_at,
        roe=_to_float(info.get("returnOnEquity")),
        roa=_to_float(info.get("returnOnAssets")),
        profit_margin=_to_float(info.get("profitMargins")),
        debt_to_equity=debt_to_equity,
        free_cash_flow=_to_float(info.get("freeCashflow")),
        revenue_growth=_to_float(info.get("revenueGrowth")),
        market_cap=_to_float(info.get("marketCap")),
        ebitda=_to_float(info.get("ebitda")),
        total_debt=_to_float(info.get("totalDebt")),
        total_cash=_to_float(info.get("totalCash")),
        operating_margin=_to_float(info.get("operatingMargins")),
        gross_margin=_to_float(info.get("grossMargins")),
        dividend_yield=dividend_yield,
        payout_ratio=_to_float(info.get("payoutRatio")),
        ev_ebitda=_to_float(info.get("enterpriseToEbitda")),
        # ev_ebit: yfinance info does not supply EBIT; stays unknown.
        source="yfinance",
    )
    fields = [record.roe, record.roa, record.profit_margin,
              record.debt_to_equity, record.free_cash_flow, record.revenue_growth,
              record.market_cap, record.operating_margin]
    return record if any(f is not None for f in fields) else None


def earnings_records_from_dates(
    ticker: str, raw_dates: Any, fetched_at: date
) -> list[EarningsRecord]:
    """Build records from yfinance earnings dates (index, list, or scalar).

    ``known_from`` is left unset: Yahoo does not tell us when each date
    was announced, and earnings are normally scheduled weeks ahead.
    """
    if raw_dates is None:
        return []
    values: list[Any]
    if isinstance(raw_dates, (list, tuple, pd.Index, pd.Series)):
        values = list(raw_dates)
    else:
        values = [raw_dates]
    records: list[EarningsRecord] = []
    seen: set[date] = set()
    for value in values:
        parsed = _to_date(value.isoformat() if hasattr(value, "isoformat") else value)
        if parsed is None or parsed in seen:
            continue
        seen.add(parsed)
        records.append(
            EarningsRecord(
                ticker=ticker, earnings_date=parsed,
                fetched_at=fetched_at, known_from=None, source="yfinance",
            )
        )
    return sorted(records, key=lambda r: r.earnings_date)


# ---------------------------------------------------------------------------
# yfinance fetchers (network; called by `dipbuyer download-data`)
# ---------------------------------------------------------------------------

def _import_yfinance():  # noqa: ANN202 - lazy optional dependency
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "yfinance is not installed. Run: pip install -e . "
            "(or pip install -r requirements.txt)"
        ) from exc
    return yf


def fetch_fundamentals_yfinance(
    tickers: list[str], fetched_at: date | None = None
) -> tuple[list[FundamentalsRecord], list[str]]:
    """Fetch current-snapshot fundamentals. Returns (records, failures).

    Per-ticker failures are collected, not raised: one bad ticker must
    not sink a 500-ticker download. Nothing is fabricated for failures.
    """
    yf = _import_yfinance()
    fetched = fetched_at or date.today()
    records: list[FundamentalsRecord] = []
    failures: list[str] = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
        except Exception:  # unofficial API: any failure means "unknown"
            failures.append(ticker)
            continue
        record = fundamentals_record_from_info(ticker, info, fetched)
        if record is None:
            failures.append(ticker)
        else:
            records.append(record)
    return records, failures


def fetch_earnings_yfinance(
    tickers: list[str], fetched_at: date | None = None
) -> tuple[list[EarningsRecord], list[str]]:
    """Fetch earnings dates (past + scheduled). Returns (records, failures)."""
    yf = _import_yfinance()
    fetched = fetched_at or date.today()
    records: list[EarningsRecord] = []
    failures: list[str] = []
    for ticker in tickers:
        dates: list[EarningsRecord] = []
        try:
            handle = yf.Ticker(ticker)
            frame = handle.get_earnings_dates(limit=16)
            if frame is not None and len(frame):
                dates = earnings_records_from_dates(ticker, frame.index, fetched)
            if not dates:
                calendar = handle.calendar or {}
                raw = calendar.get("Earnings Date") if isinstance(calendar, dict) else None
                dates = earnings_records_from_dates(ticker, raw, fetched)
        except Exception:  # unofficial API: any failure means "unknown"
            dates = []
        if dates:
            records.extend(dates)
        else:
            failures.append(ticker)
    return records, failures
