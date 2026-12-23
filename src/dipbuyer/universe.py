"""Universe (index constituent) loading.

Constituent CSVs live in ``config/universes/`` with columns:
``ticker, name, sector, exchange, currency, as_of``.

The shipped lists are small *seeds*, not full index constituents — refresh
them before real use (see README). The ``as_of`` column exists so
point-in-time constituent lists can be added later; backtesting with
today's constituents creates survivorship bias and the CLI warns about it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

UNIVERSE_FILES = {
    "sp500": "sp500.csv",
    "nasdaq100": "nasdaq100.csv",
    "tsx": "tsx.csv",
}

BENCHMARKS = {
    "sp500": "SPY",
    "nasdaq100": "QQQ",
    "tsx": "XIC.TO",
    "us": "SPY",
}

# Default liquidity floor: 20-day average dollar volume.
DEFAULT_MIN_DOLLAR_VOLUME = {
    "sp500": 20_000_000.0,
    "nasdaq100": 20_000_000.0,
    "us": 20_000_000.0,
    "tsx": 5_000_000.0,
}

REQUIRED_COLUMNS = ["ticker", "name", "sector", "exchange", "currency", "as_of"]


@dataclass(frozen=True)
class Universe:
    name: str
    constituents: pd.DataFrame
    benchmark: str
    min_dollar_volume: float

    @property
    def tickers(self) -> list[str]:
        return sorted(self.constituents["ticker"].astype(str).tolist())

    @property
    def as_of(self) -> str:
        if "as_of" in self.constituents and len(self.constituents):
            return str(self.constituents["as_of"].max())
        return "unknown"


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Universe file not found: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df["ticker"] = df["ticker"].str.strip()
    return df[df["ticker"] != ""].drop_duplicates(subset=["ticker"], keep="first")


def load_universe(name: str, config_dir: str | Path) -> Universe:
    """Load one universe by name: sp500, nasdaq100, tsx, or us (sp500+nasdaq100)."""
    key = name.lower()
    universes_dir = Path(config_dir) / "universes"
    if key == "us":
        combined = pd.concat(
            [_load_csv(universes_dir / UNIVERSE_FILES["sp500"]),
             _load_csv(universes_dir / UNIVERSE_FILES["nasdaq100"])],
            ignore_index=True,
        ).drop_duplicates(subset=["ticker"], keep="first")
        constituents = combined
    elif key in UNIVERSE_FILES:
        constituents = _load_csv(universes_dir / UNIVERSE_FILES[key])
    else:
        raise KeyError(
            f"Unknown universe {name!r}. Available: {sorted([*UNIVERSE_FILES, 'us'])}"
        )
    return Universe(
        name=key,
        constituents=constituents.reset_index(drop=True),
        benchmark=BENCHMARKS[key],
        min_dollar_volume=DEFAULT_MIN_DOLLAR_VOLUME[key],
    )
