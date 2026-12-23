"""Refresh universe constituent CSVs from Wikipedia (best effort).

Usage:
    python scripts/refresh_universes.py            # sp500, nasdaq100, tsx
    python scripts/refresh_universes.py tsx        # just one

The shipped CSVs are small seed lists. This script tries to replace them
with fuller constituent tables from Wikipedia (S&P 500, Nasdaq-100, and
S&P/TSX Composite / S&P/TSX 60 for TSX). It fails gracefully (exit code
2, files untouched) if the network, the page layout, or an HTML parser
is unavailable — in that case, edit the CSVs in config/universes/ by
hand. Note ``pandas.read_html`` needs an HTML parser (lxml or
html5lib+beautifulsoup4); without one every refresh fails gracefully.

Point-in-time behaviour: a refresh does not erase history. Tickers that
disappear get ``effective_to`` = yesterday, new tickers get
``effective_from`` = today, continuing tickers keep their original
``effective_from``. Over repeated refreshes this builds a genuine
membership history. But a single fresh list is still *today's*
constituents for all of past history — backtesting with it creates
survivorship bias until dated membership accumulates; see README.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dipbuyer.universe import ALL_COLUMNS, normalize_constituents  # noqa: E402

# name -> (candidate urls, {source column: our column}, exchange, currency)
SOURCES: dict[str, tuple[list[str], dict[str, str], str, str]] = {
    "sp500": (
        ["https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"],
        {"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"},
        "NYSE/NASDAQ",
        "USD",
    ),
    "nasdaq100": (
        ["https://en.wikipedia.org/wiki/Nasdaq-100"],
        {"Ticker": "ticker", "Company": "name", "GICS Sector": "sector"},
        "NASDAQ",
        "USD",
    ),
    "tsx": (
        [
            "https://en.wikipedia.org/wiki/S%26P/TSX_Composite_Index",
            "https://en.wikipedia.org/wiki/S%26P/TSX_60",
        ],
        {"Symbol": "ticker", "Company": "name", "Sector": "sector"},
        "TSX",
        "CAD",
    ),
}

# Alternative source-column spellings seen in Wikipedia tables.
COLUMN_ALIASES = {
    "ticker": ["Symbol", "Ticker"],
    "name": ["Company", "Security", "Name"],
    "sector": ["Sector", "GICS Sector", "Industry"],
}


def normalize_tsx_ticker(raw: str) -> str:
    """Wikipedia TSX symbol -> Yahoo symbol: RY -> RY.TO, CTC.A -> CTC-A.TO."""
    ticker = str(raw).strip().upper()
    if ticker.endswith(".TO"):
        ticker = ticker[:-3]
    ticker = ticker.replace(".", "-")
    return f"{ticker}.TO" if ticker else ticker


def _extract_table(tables: list[pd.DataFrame], columns: dict[str, str]) -> pd.DataFrame | None:
    """Find a table that can supply ticker/name (sector optional)."""
    wanted = {v: k for k, v in columns.items()}  # our name -> source name
    for table in tables:
        cols = {str(c).strip(): c for c in table.columns}
        picked: dict[str, str] = {}
        for ours in ("ticker", "name", "sector"):
            for alias in [wanted.get(ours, ""), *COLUMN_ALIASES[ours]]:
                if alias in cols:
                    picked[ours] = cols[alias]
                    break
        if "ticker" in picked and "name" in picked:
            df = pd.DataFrame(
                {ours: table[src].astype(str) for ours, src in picked.items()}
            )
            if "sector" not in df.columns:
                df["sector"] = "Unknown"
            return df
    return None


def merge_constituents(
    existing: pd.DataFrame, fresh: pd.DataFrame, today: date
) -> pd.DataFrame:
    """Merge a fresh constituent list into the existing file, PIT-style.

    - Continuing tickers keep their row (and original effective_from);
      name/sector/as_of are updated.
    - New tickers are added with effective_from = today.
    - Disappearing tickers that were current members get
      effective_to = yesterday (they stay in the file as history).
    """
    existing = normalize_constituents(existing)
    fresh = normalize_constituents(fresh)
    yesterday = (today - timedelta(days=1)).isoformat()
    fresh_by_ticker = {row["ticker"]: row for _, row in fresh.iterrows()}
    current = {
        row["ticker"]
        for _, row in existing.iterrows()
        if not row["effective_to"] or row["effective_to"] >= today.isoformat()
    }

    rows: list[dict[str, str]] = []
    seen_current: set[str] = set()
    for _, row in existing.iterrows():
        out = {col: str(row[col]) for col in ALL_COLUMNS}
        ticker = out["ticker"]
        is_current = ticker in current and ticker not in seen_current
        if is_current:
            seen_current.add(ticker)
            if ticker in fresh_by_ticker:
                out["name"] = str(fresh_by_ticker[ticker]["name"]) or out["name"]
                out["sector"] = str(fresh_by_ticker[ticker]["sector"]) or out["sector"]
                out["as_of"] = today.isoformat()
            elif not out["effective_to"]:
                out["effective_to"] = yesterday  # removed from the index
        rows.append(out)

    for ticker, row in fresh_by_ticker.items():
        if ticker not in current:
            out = {col: str(row[col]) for col in ALL_COLUMNS}
            out["as_of"] = today.isoformat()
            out["effective_from"] = today.isoformat()
            out["effective_to"] = ""
            rows.append(out)

    return normalize_constituents(pd.DataFrame(rows, columns=ALL_COLUMNS))


def refresh(name: str, out_dir: Path, today: date | None = None) -> bool:
    urls, columns, exchange, currency = SOURCES[name]
    today = today or date.today()
    fresh = None
    for url in urls:
        try:
            tables = pd.read_html(url)
        except Exception as exc:  # network, parser, layout — all non-fatal
            print(f"[{name}] could not fetch {url}: {exc}", file=sys.stderr)
            continue
        fresh = _extract_table(tables, columns)
        if fresh is not None:
            break
        print(f"[{name}] no usable table at {url}", file=sys.stderr)
    if fresh is None or len(fresh) == 0:
        print(f"[{name}] refresh failed; existing CSV left untouched", file=sys.stderr)
        return False

    if name == "tsx":
        fresh["ticker"] = fresh["ticker"].map(normalize_tsx_ticker)
    else:
        fresh["ticker"] = (
            fresh["ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
        )
    fresh = fresh[fresh["ticker"] != ""].drop_duplicates(subset=["ticker"])
    fresh["exchange"] = exchange
    fresh["currency"] = currency
    fresh["as_of"] = today.isoformat()
    fresh["effective_from"] = ""
    fresh["effective_to"] = ""

    out_path = out_dir / f"{name}.csv"
    existing = (
        pd.read_csv(out_path, dtype=str).fillna("")
        if out_path.exists()
        else pd.DataFrame(columns=ALL_COLUMNS)
    )
    merged = merge_constituents(existing, fresh, today)
    merged.to_csv(out_path, index=False)
    current = merged[merged["effective_to"] == ""]
    print(
        f"[{name}] wrote {len(merged)} rows ({len(current)} current members) "
        f"to {out_path}"
    )
    return True


def main(argv: list[str] | None = None) -> int:
    names = argv if argv else list(SOURCES)
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        print(f"Unknown universe(s): {unknown}. Available: {sorted(SOURCES)}",
              file=sys.stderr)
        return 2
    out_dir = Path(__file__).resolve().parents[1] / "config" / "universes"
    ok = [refresh(name, out_dir) for name in names]
    if not all(ok):
        print(
            "Some lists were not refreshed; existing CSVs left untouched. "
            "You can edit them by hand — columns: "
            "ticker,name,sector,exchange,currency,as_of,effective_from,effective_to",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
