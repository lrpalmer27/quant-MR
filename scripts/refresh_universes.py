"""Refresh universe constituent CSVs from Wikipedia (best effort).

The shipped CSVs are small seed lists. This script tries to replace the
S&P 500 and Nasdaq-100 lists with fuller ones from Wikipedia tables.
It fails gracefully (exit code 2, files untouched) if the network, the
page layout, or an HTML parser is unavailable — in that case, edit the
CSVs in config/universes/ by hand. TSX constituents have no stable free
table, so refresh tsx.csv manually.

Note: even a fresh list is *today's* constituents. Backtesting history
with it creates survivorship bias; see README.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

SOURCES = {
    "sp500": (
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        {"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"},
        "NYSE/NASDAQ",
        "USD",
    ),
    "nasdaq100": (
        "https://en.wikipedia.org/wiki/Nasdaq-100",
        {"Ticker": "ticker", "Company": "name", "GICS Sector": "sector"},
        "NASDAQ",
        "USD",
    ),
}


def refresh(name: str, out_dir: Path) -> bool:
    url, columns, exchange, currency = SOURCES[name]
    try:
        tables = pd.read_html(url)
    except Exception as exc:  # network, parser, layout — all non-fatal here
        print(f"[{name}] could not fetch {url}: {exc}", file=sys.stderr)
        return False
    for table in tables:
        if set(columns).issubset(set(table.columns)):
            df = table[list(columns)].rename(columns=columns)
            df["ticker"] = df["ticker"].astype(str).str.replace(".", "-", regex=False)
            df["exchange"] = exchange
            df["currency"] = currency
            df["as_of"] = date.today().isoformat()
            df = df.drop_duplicates(subset=["ticker"])
            out_path = out_dir / f"{name}.csv"
            df.to_csv(out_path, index=False)
            print(f"[{name}] wrote {len(df)} constituents to {out_path}")
            return True
    print(f"[{name}] no table with columns {list(columns)} found at {url}", file=sys.stderr)
    return False


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "config" / "universes"
    ok = [refresh(name, out_dir) for name in SOURCES]
    print("TSX: refresh config/universes/tsx.csv manually (no stable free table).")
    if not all(ok):
        print(
            "Some lists were not refreshed; existing CSVs left untouched. "
            "You can edit them by hand — columns: ticker,name,sector,exchange,currency,as_of",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
