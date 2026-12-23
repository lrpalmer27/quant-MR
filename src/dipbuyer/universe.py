"""Universe (index constituent) loading, point-in-time aware.

Constituent CSVs live in ``config/universes/`` with columns::

    ticker, name, sector, exchange, currency, as_of,
    effective_from, effective_to

``effective_from`` / ``effective_to`` (Phase 2) say when a ticker was a
member of the index: both dates inclusive, blank = open-ended. The same
ticker may appear on several rows for separate membership periods.
Old CSVs without the effective columns still load (blank = always a
member), but they carry no point-in-time information.

Why this matters: backtesting history with *today's* constituent list
creates survivorship bias — companies that failed or were removed are
missing, flattering results. With effective-date ranges, the backtester
only enters tickers that were members on that date, including ones
later removed. ``pit_coverage`` decides whether the survivorship
warning can honestly be dropped for a given backtest window.

The shipped lists are small *seeds*, not full index constituents —
refresh them before real use (see README).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

UNIVERSE_FILES = {
    "sp500": "sp500.csv",
    "nasdaq100": "nasdaq100.csv",
    "tsx": "tsx.csv",
}

# Headline performance benchmark for every universe.  Universe-specific
# series below are secondary context / regime inputs only.
PRIMARY_BENCHMARK = "SPY"  # S&P 500 total-return proxy (adjusted close)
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
EFFECTIVE_COLUMNS = ["effective_from", "effective_to"]
ALL_COLUMNS = REQUIRED_COLUMNS + EFFECTIVE_COLUMNS


def _parse_day(value: object) -> date | None:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def normalize_constituents(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a constituent frame to the full column set (PIT columns blank
    when absent) and drop empty tickers / exact duplicate membership rows."""
    # Fast path: frames produced by this function carry a marker and are
    # treated as immutable; the backtester passes the same constituents
    # every day, so re-normalizing would dominate the daily loop.
    if df.attrs.get("dipbuyer_normalized") and list(df.columns) == ALL_COLUMNS:
        return df
    out = df.copy()
    for col in ALL_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out = out[ALL_COLUMNS].fillna("")
    for col in ALL_COLUMNS:
        series = out[col].astype(str).str.strip()
        # Vectorized blanking of stringified nulls (hot path: this runs
        # once per backtest day via snapshot_for_date).
        out[col] = series.mask(series.isin(["nan", "NaT", "None"]), "")
    out = out[out["ticker"] != ""]
    out = out.drop_duplicates(
        subset=["ticker", "effective_from", "effective_to"], keep="first"
    )
    out = out.reset_index(drop=True)
    out.attrs["dipbuyer_normalized"] = True
    return out


def constituents_on(constituents: pd.DataFrame, on: date) -> pd.DataFrame:
    """Rows whose membership covers ``on`` (both bounds inclusive, blank=open)."""
    df = normalize_constituents(constituents)
    if len(df) == 0:
        return df
    on_ts = pd.Timestamp(on)
    starts = pd.to_datetime(df["effective_from"], errors="coerce")
    ends = pd.to_datetime(df["effective_to"], errors="coerce")
    keep = (starts.isna() | (starts <= on_ts)) & (ends.isna() | (on_ts <= ends))
    return df[keep].reset_index(drop=True)


def member_tickers_on(constituents: pd.DataFrame, on: date) -> set[str]:
    return set(constituents_on(constituents, on)["ticker"].tolist())


def pit_coverage(constituents: pd.DataFrame, start: date, end: date) -> bool:
    """True when membership is genuinely point-in-time for [start, end].

    Conservative rule: every row must carry an ``effective_from`` date
    (blank means "we don't know when membership started" — exactly the
    survivorship-bias situation) and the earliest membership must begin
    on/before the backtest start, so the member list at the start is
    known rather than assumed. This cannot prove removed tickers weren't
    omitted from the file entirely; it only certifies the file *claims*
    dated membership covering the window. See README.
    """
    df = normalize_constituents(constituents)
    if len(df) == 0:
        return False
    starts = [_parse_day(v) for v in df["effective_from"]]
    if any(s is None for s in starts):
        return False
    return min(s for s in starts if s is not None) <= start <= end


@dataclass(frozen=True)
class Universe:
    name: str
    constituents: pd.DataFrame
    benchmark: str  # always SPY: S&P 500 headline benchmark
    min_dollar_volume: float
    secondary_benchmark: str = ""  # QQQ/XIC.TO context only

    @property
    def tickers(self) -> list[str]:
        """Every ticker ever in the list (incl. removed) — for downloading."""
        return sorted(set(self.constituents["ticker"].astype(str).tolist()))

    def tickers_on(self, on: date) -> list[str]:
        """Tickers that were index members on ``on``."""
        return sorted(member_tickers_on(self.constituents, on))

    def constituents_on(self, on: date) -> pd.DataFrame:
        return constituents_on(self.constituents, on)

    def has_pit_coverage(self, start: date, end: date) -> bool:
        return pit_coverage(self.constituents, start, end)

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
    return normalize_constituents(df)


def load_universe(name: str, config_dir: str | Path) -> Universe:
    """Load one universe by name: sp500, nasdaq100, tsx, or us (sp500+nasdaq100)."""
    key = name.lower()
    universes_dir = Path(config_dir) / "universes"
    if key == "us":
        constituents = normalize_constituents(
            pd.concat(
                [_load_csv(universes_dir / UNIVERSE_FILES["sp500"]),
                 _load_csv(universes_dir / UNIVERSE_FILES["nasdaq100"])],
                ignore_index=True,
            )
        )
    elif key in UNIVERSE_FILES:
        constituents = _load_csv(universes_dir / UNIVERSE_FILES[key])
    else:
        raise KeyError(
            f"Unknown universe {name!r}. Available: {sorted([*UNIVERSE_FILES, 'us'])}"
        )
    return Universe(
        name=key,
        constituents=constituents.reset_index(drop=True),
        benchmark=PRIMARY_BENCHMARK,
        min_dollar_volume=DEFAULT_MIN_DOLLAR_VOLUME[key],
        secondary_benchmark=(
            BENCHMARKS[key] if BENCHMARKS[key] != PRIMARY_BENCHMARK else ""
        ),
    )
