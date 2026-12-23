"""Signal journal + forward/backtest outcome tracking.

The question this module answers: *when a strategy said buy or sell, what
did the price actually do afterwards?* It is the event-study companion to
the backtester. A backtest replays a whole portfolio; this tracks each
individual signal at fixed horizons (1/3/5/10/20/60 trading days) so a
strategy can be judged signal-by-signal, live as well as historically.

Three sources, never pooled:

- ``live_forward`` — recorded from a scan *before* the outcome was known.
  This is the only true forward-test evidence. ``record-scan`` refuses to
  create these retroactively (see :func:`check_live_forward`).
- ``backtest`` — journaled after the fact from a historical backtest run.
  Useful for comparing variants on identical footing, but it is *not*
  forward evidence and is always reported separately.
- ``manual`` — a one-off signal typed in by a human (a friend's idea, a
  gut call). ``recorded_at`` shows whether it was really called in advance.

Honesty rules, enforced by construction:

- The journal is append-only JSONL. Records are immutable; re-recording
  the same strategy/ticker/date/side/source is a no-op (dedupe), never an
  overwrite. A correction is a new record, not an edit.
- Entry defaults to the *next trading day's open* after the signal date —
  the same fill convention as the backtester — so a signal computed from
  day T's close cannot "buy" at day T's close. ``signal_close`` entry is
  available for comparison and is labelled as such on every record.
- A horizon only counts once it has fully matured in the price data.
  Immature horizons are ``pending`` with no return — never extrapolated.
- Returns are *directed*: for a sell signal, a falling price is a good
  outcome (avoided loss) and scores positive. Buys and sells are grouped
  separately in the scorecard, never averaged together.
- Excess return is directed return minus the benchmark's directed return
  over the identical window, so "the market went up" does not count as
  signal skill.

Pure pandas, no Streamlit, no network. Prices use the long-format contract
from :mod:`dipbuyer.data.provider`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.data.provider import normalize_prices

HORIZONS: tuple[int, ...] = (1, 3, 5, 10, 20, 60)
SIDES = ("buy", "sell")
SOURCES = ("live_forward", "backtest", "manual")
ENTRY_RULES = ("next_open", "signal_close")
# Below this many matured signals, a hit rate / expectancy is mostly noise.
SMALL_N_THRESHOLD = 20
# A live_forward signal must be recorded within this many calendar days of
# its signal date (covers long weekends/holidays, blocks quiet backfills).
LIVE_FORWARD_MAX_AGE_DAYS = 7

# Snapshot columns worth freezing into a journal record's feature snapshot.
_SCAN_FEATURE_COLUMNS = (
    "sector", "rank", "score", "rsi", "zscore20", "ibs", "atr_pct",
    "momentum_6_1", "ret5", "volume_ratio", "down_streak", "above_sma200",
    "dist_sma200", "realized_vol", "avg_dollar_volume", "beta",
    "quality_status", "quality_score", "next_earnings_date",
    "earnings_days", "explanations", "risk_flags",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json_scalar(value: Any) -> Any:
    """Coerce a value to a JSON-safe scalar; NaN/NaT/unknown -> None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _clean_features(features: dict[str, Any] | None) -> dict[str, Any]:
    return {str(k): _json_scalar(v) for k, v in (features or {}).items()}


def strategy_id_for(config: StrategyConfig) -> str:
    """Stable strategy identity: variant name + hash of the exact rules.

    Editing a variant's rules changes the hash, so signals recorded under
    the old rules are never silently pooled with the new ones.
    """
    return f"{config.name}@{config.config_hash()[:12]}"


def _dedupe_key(
    strategy_id: str, ticker: str, signal_date: str, side: str, source: str
) -> str:
    return "|".join([strategy_id, ticker.upper(), signal_date, side, source])


@dataclass(frozen=True)
class SignalRecord:
    """One immutable journaled buy/sell signal."""

    signal_id: str
    recorded_at: str  # ISO-8601 UTC: when this record entered the journal
    signal_date: str  # YYYY-MM-DD: the close the signal was computed from
    strategy_id: str  # e.g. "C@a1b2c3d4e5f6" or a manual name
    variant: str  # variant letter, or "" for manual strategies
    config_hash: str  # full StrategyConfig hash, or "" for manual
    universe: str
    ticker: str
    side: str  # buy | sell
    source: str  # live_forward | backtest | manual
    entry_rule: str  # next_open | signal_close
    signal_price: float | None  # close on signal_date, when known
    benchmark: str
    score: float | None = None
    rank: int | None = None
    features: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {self.side!r}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        if self.entry_rule not in ENTRY_RULES:
            raise ValueError(
                f"entry_rule must be one of {ENTRY_RULES}, got {self.entry_rule!r}"
            )
        date.fromisoformat(self.signal_date)  # raises on a malformed date

    @property
    def dedupe_key(self) -> str:
        return _dedupe_key(
            self.strategy_id, self.ticker, self.signal_date, self.side, self.source
        )

    @property
    def direction(self) -> float:
        """+1 for buys, -1 for sells (directed-return sign)."""
        return 1.0 if self.side == "buy" else -1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SignalRecord:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in raw.items() if k in known}
        kwargs["features"] = _clean_features(kwargs.get("features") or {})
        return cls(**kwargs)


def make_record(
    *,
    strategy_id: str,
    ticker: str,
    side: str,
    signal_date: date | str,
    source: str,
    entry_rule: str = "next_open",
    variant: str = "",
    config_hash: str = "",
    universe: str = "",
    signal_price: float | None = None,
    benchmark: str = "SPY",
    score: float | None = None,
    rank: int | None = None,
    features: dict[str, Any] | None = None,
    notes: str = "",
    recorded_at: str | None = None,
) -> SignalRecord:
    """Build a record with a deterministic id derived from its dedupe key."""
    signal_day = (
        signal_date.isoformat() if isinstance(signal_date, date) else str(signal_date)[:10]
    )
    key = _dedupe_key(strategy_id, ticker, signal_day, side, source)
    signal_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return SignalRecord(
        signal_id=signal_id,
        recorded_at=recorded_at or _utc_now_iso(),
        signal_date=signal_day,
        strategy_id=strategy_id,
        variant=variant,
        config_hash=config_hash,
        universe=universe,
        ticker=ticker.upper(),
        side=side,
        source=source,
        entry_rule=entry_rule,
        signal_price=_json_scalar(signal_price),
        benchmark=benchmark.upper(),
        score=_json_scalar(score),
        rank=int(rank) if rank is not None and not pd.isna(rank) else None,
        features=_clean_features(features),
        notes=notes,
    )


class SignalJournal:
    """Append-only JSONL journal. Existing lines are never rewritten."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[SignalRecord]:
        if not self.path.exists():
            return []
        records: list[SignalRecord] = []
        for lineno, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(SignalRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Corrupt signal journal {self.path} line {lineno}: {exc}"
                ) from exc
        return records

    def append_many(
        self, records: list[SignalRecord]
    ) -> tuple[list[SignalRecord], list[SignalRecord]]:
        """Append new records; return (added, skipped-as-duplicates).

        Dedupe is on strategy + ticker + signal date + side + source, so
        re-running a daily scan is idempotent, and a backtest backfill can
        never block or impersonate a live-forward record of the same signal.
        """
        existing = {r.dedupe_key for r in self.load()}
        added: list[SignalRecord] = []
        skipped: list[SignalRecord] = []
        for record in records:
            if record.dedupe_key in existing:
                skipped.append(record)
            else:
                existing.add(record.dedupe_key)
                added.append(record)
        if added:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                for record in added:
                    fh.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return added, skipped

    def append(self, record: SignalRecord) -> bool:
        """Append one record; True if added, False if it was a duplicate."""
        added, _ = self.append_many([record])
        return bool(added)


def default_journal_path(data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "signal_journal.jsonl"


# --------------------------------------------------------------------------
# Building records from scans and backtests
# --------------------------------------------------------------------------

def records_from_scan(
    candidates: pd.DataFrame,
    config: StrategyConfig,
    *,
    universe: str,
    benchmark: str,
    signal_date: date,
    entry_rule: str = "next_open",
    notes: str = "",
    recorded_at: str | None = None,
) -> list[SignalRecord]:
    """Journal rows for buy candidates from one day's ranked scan.

    Sells are deliberately absent: dipbuyer exits depend on open positions
    (entry price, hold time, ATR stop), and a scan has no holdings to exit.
    Sell signals enter the journal from backtest trades or manual adds.
    """
    records: list[SignalRecord] = []
    if candidates is None or len(candidates) == 0:
        return records
    stamp = recorded_at or _utc_now_iso()
    for row in candidates.to_dict("records"):
        features = {
            col: row[col] for col in _SCAN_FEATURE_COLUMNS if col in row
        }
        records.append(
            make_record(
                strategy_id=strategy_id_for(config),
                variant=config.name,
                config_hash=config.config_hash(),
                universe=universe,
                ticker=str(row["ticker"]),
                side="buy",
                signal_date=signal_date,
                source="live_forward",
                entry_rule=entry_rule,
                signal_price=row.get("close"),
                benchmark=benchmark,
                score=row.get("score"),
                rank=row.get("rank"),
                features=features,
                notes=notes,
                recorded_at=stamp,
            )
        )
    return records


def records_from_backtest_trades(
    trades: pd.DataFrame,
    config: StrategyConfig,
    *,
    universe: str,
    benchmark: str,
    entry_rule: str = "next_open",
    notes: str = "",
    recorded_at: str | None = None,
) -> tuple[list[SignalRecord], int]:
    """Journal rows for a backtest's filled trades; returns (records, skipped).

    Each filled trade contributes its buy signal (entry_signal_date) and,
    unless the position was force-liquidated at the end of the backtest
    (``end_of_backtest`` — not a strategy sell signal), its sell signal
    (exit_signal_date). ``recorded_at`` is now: these are backfilled, and
    the journal says so via ``source="backtest"``.
    """
    records: list[SignalRecord] = []
    skipped_liquidations = 0
    if trades is None or len(trades) == 0:
        return records, skipped_liquidations
    stamp = recorded_at or _utc_now_iso()
    common = dict(
        strategy_id=strategy_id_for(config),
        variant=config.name,
        config_hash=config.config_hash(),
        universe=universe,
        source="backtest",
        entry_rule=entry_rule,
        benchmark=benchmark,
        notes=notes,
        recorded_at=stamp,
    )
    for row in trades.to_dict("records"):
        records.append(
            make_record(
                ticker=str(row["ticker"]),
                side="buy",
                signal_date=pd.Timestamp(row["entry_signal_date"]).date(),
                score=row.get("score"),
                rank=row.get("rank"),
                features={
                    "sector": row.get("sector"),
                    "entry_fill_date": _json_scalar(row.get("entry_date")),
                    "entry_fill_price": row.get("entry_price"),
                    "weight": row.get("weight"),
                },
                **common,
            )
        )
        if str(row.get("exit_reason")) == "end_of_backtest":
            skipped_liquidations += 1
            continue
        records.append(
            make_record(
                ticker=str(row["ticker"]),
                side="sell",
                signal_date=pd.Timestamp(row["exit_signal_date"]).date(),
                score=row.get("score"),
                rank=row.get("rank"),
                features={
                    "sector": row.get("sector"),
                    "exit_reason": row.get("exit_reason"),
                    "exit_fill_date": _json_scalar(row.get("exit_date")),
                    "exit_fill_price": row.get("exit_price"),
                    "hold_days": row.get("hold_days"),
                    "trade_return_pct": row.get("return_pct"),
                },
                **common,
            )
        )
    return records, skipped_liquidations


def check_live_forward(
    signal_date: date,
    prices: pd.DataFrame | None,
    *,
    today: date | None = None,
    tickers: list[str] | None = None,
) -> None:
    """Refuse to label a signal live_forward if the outcome may be known.

    Raises ValueError when the signal date is in the future, older than
    ``LIVE_FORWARD_MAX_AGE_DAYS``, or price bars after the signal date
    already exist locally for the tickers involved. This cannot stop a
    determined cheat (the outcome could be known from elsewhere), but it
    stops the accidental kind — and ``recorded_at`` exposes the rest.
    """
    today = today or date.today()
    if signal_date > today:
        raise ValueError(
            f"Signal date {signal_date} is in the future; a live_forward "
            "signal must come from a completed close."
        )
    age = (today - signal_date).days
    if age > LIVE_FORWARD_MAX_AGE_DAYS:
        raise ValueError(
            f"Signal date {signal_date} is {age} days old (limit "
            f"{LIVE_FORWARD_MAX_AGE_DAYS}). Recording it now would be a "
            "backfill, not forward testing — use record-backtest or add "
            "--source manual so the journal stays honest."
        )
    if prices is not None and len(prices):
        frame = prices
        if tickers:
            frame = frame[frame["ticker"].isin([t.upper() for t in tickers])]
        if len(frame):
            latest = pd.to_datetime(frame["date"]).max().date()
            if latest > signal_date:
                raise ValueError(
                    f"Price bars after {signal_date} already exist locally "
                    f"(latest {latest}), so the outcome is knowable. Refusing "
                    "to label this live_forward — use record-backtest or add "
                    "--source manual instead."
                )


# --------------------------------------------------------------------------
# Evaluation: what did price do after each signal?
# --------------------------------------------------------------------------

@dataclass
class _Bars:
    """One ticker's adjusted OHLC series, date-sorted."""

    dates: np.ndarray  # datetime64[ns]
    adj_open: np.ndarray
    adj_high: np.ndarray
    adj_low: np.ndarray
    adj_close: np.ndarray

    def index_on_or_before(self, day: date) -> int:
        return int(np.searchsorted(self.dates, np.datetime64(day), side="right")) - 1


def _bars_by_ticker(prices: pd.DataFrame | None) -> dict[str, _Bars]:
    if prices is None or len(prices) == 0:
        return {}
    frame = normalize_prices(prices)
    out: dict[str, _Bars] = {}
    for ticker, group in frame.groupby("ticker", sort=True):
        g = group.sort_values("date")
        close = g["close"].to_numpy(dtype=float)
        adj_close = g["adj_close"].to_numpy(dtype=float)
        # Adjustment factor (splits/dividends) so open/high/low are on the
        # same footing as adj_close; fall back to 1 where close is unusable.
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(close > 0, adj_close / close, 1.0)
        factor = np.where(np.isfinite(factor) & (factor > 0), factor, 1.0)
        out[str(ticker).upper()] = _Bars(
            dates=g["date"].to_numpy(dtype="datetime64[ns]"),
            adj_open=g["open"].to_numpy(dtype=float) * factor,
            adj_high=g["high"].to_numpy(dtype=float) * factor,
            adj_low=g["low"].to_numpy(dtype=float) * factor,
            adj_close=adj_close,
        )
    return out


def _entry(
    bars: _Bars, signal_idx: int, entry_rule: str
) -> tuple[int, float] | tuple[None, None]:
    """(entry bar index, adjusted entry price), or (None, None) if pending."""
    if entry_rule == "signal_close":
        price = float(bars.adj_close[signal_idx])
        return (signal_idx, price) if price > 0 else (None, None)
    entry_idx = signal_idx + 1
    if entry_idx >= len(bars.dates):
        return None, None
    price = float(bars.adj_open[entry_idx])
    if not (price > 0):
        price = float(bars.adj_close[entry_idx])
    return (entry_idx, price) if price > 0 else (None, None)


def _directed(direction: float, entry_price: float, exit_price: float) -> float:
    return direction * (exit_price / entry_price - 1.0)


@dataclass
class SignalEvaluation:
    """Per-signal summary + long per-horizon outcomes."""

    signals: pd.DataFrame  # one row per signal
    horizons: pd.DataFrame  # one row per signal x horizon


SIGNAL_COLUMNS = [
    "signal_id", "recorded_at", "signal_date", "strategy_id", "variant",
    "universe", "ticker", "side", "source", "entry_rule", "benchmark",
    "score", "rank", "signal_price", "entry_date", "entry_price",
    "last_date", "last_price", "elapsed_trading_days", "current_return",
    "status", "notes",
]
HORIZON_COLUMNS = [
    "signal_id", "strategy_id", "variant", "universe", "ticker", "side",
    "source", "signal_date", "entry_date", "entry_price", "horizon",
    "status", "maturity_date", "directed_return", "benchmark_return",
    "excess_return", "hit", "mae", "mfe", "window_days_observed",
]


def evaluate_signals(
    records: list[SignalRecord],
    prices: pd.DataFrame | None,
    benchmark_prices: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> SignalEvaluation:
    """Score every signal at every horizon against subsequent prices.

    ``prices`` is long-format OHLCV for the signal tickers; benchmark bars
    may ride along in the same frame or come via ``benchmark_prices``.
    Horizon h matures at the close h trading days after the signal date
    under both entry rules, so next_open and signal_close signals are
    compared at the same maturity date. MAE/MFE are direction-adjusted
    worst/best excursions over the holding window (signal+1 .. maturity),
    computed over the bars observed so far for pending horizons; only
    matured horizons feed the scorecard.
    """
    bars = _bars_by_ticker(prices)
    if benchmark_prices is not None and len(benchmark_prices):
        for ticker, series in _bars_by_ticker(benchmark_prices).items():
            bars.setdefault(ticker, series)

    signal_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    for record in records:
        signal_day = date.fromisoformat(record.signal_date)
        series = bars.get(record.ticker)
        bench = bars.get(record.benchmark)
        base = {
            "signal_id": record.signal_id,
            "recorded_at": record.recorded_at,
            "signal_date": record.signal_date,
            "strategy_id": record.strategy_id,
            "variant": record.variant,
            "universe": record.universe,
            "ticker": record.ticker,
            "side": record.side,
            "source": record.source,
            "entry_rule": record.entry_rule,
            "benchmark": record.benchmark,
            "score": record.score,
            "rank": record.rank,
            "signal_price": record.signal_price,
            "entry_date": None,
            "entry_price": np.nan,
            "last_date": None,
            "last_price": np.nan,
            "elapsed_trading_days": 0,
            "current_return": np.nan,
            "status": "no_price_data",
            "notes": record.notes,
        }
        signal_idx = series.index_on_or_before(signal_day) if series else -1
        if series is None or signal_idx < 0:
            signal_rows.append(base)
            for horizon in horizons:
                horizon_rows.append(_horizon_row(record, horizon, "no_price_data"))
            continue

        last_idx = len(series.dates) - 1
        entry_idx, entry_price = _entry(series, signal_idx, record.entry_rule)
        base["last_date"] = str(pd.Timestamp(series.dates[last_idx]).date())
        base["last_price"] = float(series.adj_close[last_idx])
        base["elapsed_trading_days"] = max(0, last_idx - signal_idx)
        if entry_idx is None or entry_price is None:
            base["status"] = "awaiting_entry"
            signal_rows.append(base)
            for horizon in horizons:
                horizon_rows.append(_horizon_row(record, horizon, "awaiting_entry"))
            continue

        entry_date = str(pd.Timestamp(series.dates[entry_idx]).date())
        base["entry_date"] = entry_date
        base["entry_price"] = entry_price
        base["current_return"] = _directed(
            record.direction, entry_price, float(series.adj_close[last_idx])
        )
        base["status"] = (
            "matured_all"
            if signal_idx + max(horizons) <= last_idx
            else "open"
        )
        signal_rows.append(base)

        bench_entry_price = _benchmark_entry(bench, signal_day, record.entry_rule)
        for horizon in horizons:
            maturity_idx = signal_idx + horizon
            matured = maturity_idx <= last_idx
            window_end = min(maturity_idx, last_idx)
            window = slice(signal_idx + 1, window_end + 1)
            highs = series.adj_high[window]
            lows = series.adj_low[window]
            if record.direction > 0:
                mfe = float(np.max(highs) / entry_price - 1.0) if len(highs) else np.nan
                mae = float(np.min(lows) / entry_price - 1.0) if len(lows) else np.nan
            else:
                mfe = float(1.0 - np.min(lows) / entry_price) if len(lows) else np.nan
                mae = float(1.0 - np.max(highs) / entry_price) if len(highs) else np.nan
            row = _horizon_row(
                record, horizon, "matured" if matured else "pending",
                entry_date=entry_date, entry_price=entry_price,
                mae=mae, mfe=mfe,
                window_days_observed=max(0, window_end - signal_idx),
            )
            if matured:
                maturity_date = pd.Timestamp(series.dates[maturity_idx]).date()
                directed = _directed(
                    record.direction, entry_price,
                    float(series.adj_close[maturity_idx]),
                )
                row["maturity_date"] = str(maturity_date)
                row["directed_return"] = directed
                row["hit"] = bool(directed > 0)
                bench_return = _benchmark_return(
                    bench, bench_entry_price, maturity_date, record.direction
                )
                row["benchmark_return"] = bench_return
                row["excess_return"] = (
                    directed - bench_return
                    if bench_return is not None and np.isfinite(bench_return)
                    else np.nan
                )
            horizon_rows.append(row)

    signals = pd.DataFrame(signal_rows, columns=SIGNAL_COLUMNS)
    horizons_df = pd.DataFrame(horizon_rows, columns=HORIZON_COLUMNS)
    if len(signals):
        signals = signals.sort_values(
            ["signal_date", "strategy_id", "ticker", "side"]
        ).reset_index(drop=True)
    if len(horizons_df):
        horizons_df = horizons_df.sort_values(
            ["signal_date", "strategy_id", "ticker", "side", "horizon"]
        ).reset_index(drop=True)
    return SignalEvaluation(signals=signals, horizons=horizons_df)


def _horizon_row(
    record: SignalRecord,
    horizon: int,
    status: str,
    *,
    entry_date: str | None = None,
    entry_price: float = np.nan,
    mae: float = np.nan,
    mfe: float = np.nan,
    window_days_observed: int = 0,
) -> dict[str, Any]:
    return {
        "signal_id": record.signal_id,
        "strategy_id": record.strategy_id,
        "variant": record.variant,
        "universe": record.universe,
        "ticker": record.ticker,
        "side": record.side,
        "source": record.source,
        "signal_date": record.signal_date,
        "entry_date": entry_date,
        "entry_price": entry_price,
        "horizon": horizon,
        "status": status,
        "maturity_date": None,
        "directed_return": np.nan,
        "benchmark_return": np.nan,
        "excess_return": np.nan,
        "hit": pd.NA,
        "mae": mae,
        "mfe": mfe,
        "window_days_observed": window_days_observed,
    }


def _benchmark_entry(
    bench: _Bars | None, signal_day: date, entry_rule: str
) -> float | None:
    if bench is None:
        return None
    idx = bench.index_on_or_before(signal_day)
    if entry_rule == "signal_close":
        if idx < 0:
            return None
        price = float(bench.adj_close[idx])
    else:
        if idx + 1 >= len(bench.dates):
            return None
        price = float(bench.adj_open[idx + 1])
        if not price > 0:
            price = float(bench.adj_close[idx + 1])
    return price if price > 0 else None


def _benchmark_return(
    bench: _Bars | None,
    entry_price: float | None,
    maturity_date: date,
    direction: float,
) -> float:
    if bench is None or entry_price is None:
        return np.nan
    idx = bench.index_on_or_before(maturity_date)
    if idx < 0:
        return np.nan
    return _directed(direction, entry_price, float(bench.adj_close[idx]))


SCORECARD_COLUMNS = [
    "strategy_id", "source", "side", "horizon", "n_signals", "n_matured",
    "n_pending", "hit_rate", "mean_return", "median_return", "expectancy",
    "mean_excess_return", "best_return", "worst_return", "avg_mae",
    "avg_mfe", "small_n", "warning",
]


def scorecard(
    horizons_df: pd.DataFrame,
    *,
    small_n_threshold: int = SMALL_N_THRESHOLD,
) -> pd.DataFrame:
    """Aggregate matured outcomes by strategy x source x side x horizon.

    Live-forward, backtest, and manual signals are separate rows; buys and
    sells are separate rows. ``expectancy`` is the mean directed return per
    signal (the number that matters more than hit rate). Rows with fewer
    than ``small_n_threshold`` matured signals carry a small-n warning —
    at that size the averages are mostly luck.
    """
    if horizons_df is None or len(horizons_df) == 0:
        return pd.DataFrame(columns=SCORECARD_COLUMNS)
    rows: list[dict[str, Any]] = []
    grouped = horizons_df.groupby(
        ["strategy_id", "source", "side", "horizon"], sort=True
    )
    for (strategy_id, source, side, horizon), group in grouped:
        matured = group[group["status"] == "matured"]
        returns = matured["directed_return"].astype(float)
        n_matured = int(returns.notna().sum())
        hits = matured["hit"].dropna()
        mean_return = float(returns.mean()) if n_matured else np.nan
        small_n = n_matured < small_n_threshold
        rows.append(
            {
                "strategy_id": strategy_id,
                "source": source,
                "side": side,
                "horizon": int(horizon),
                "n_signals": int(len(group)),
                "n_matured": n_matured,
                "n_pending": int(len(group) - len(matured)),
                "hit_rate": float(hits.astype(bool).mean()) if len(hits) else np.nan,
                "mean_return": mean_return,
                "median_return": float(returns.median()) if n_matured else np.nan,
                "expectancy": mean_return,
                "mean_excess_return": (
                    float(matured["excess_return"].astype(float).mean())
                    if matured["excess_return"].notna().any() else np.nan
                ),
                "best_return": float(returns.max()) if n_matured else np.nan,
                "worst_return": float(returns.min()) if n_matured else np.nan,
                "avg_mae": (
                    float(matured["mae"].astype(float).mean())
                    if matured["mae"].notna().any() else np.nan
                ),
                "avg_mfe": (
                    float(matured["mfe"].astype(float).mean())
                    if matured["mfe"].notna().any() else np.nan
                ),
                "small_n": small_n,
                "warning": (
                    f"small sample: {n_matured} matured (< {small_n_threshold}) "
                    "— treat as noise until more signals mature"
                    if small_n else ""
                ),
            }
        )
    out = pd.DataFrame(rows, columns=SCORECARD_COLUMNS)
    return out.sort_values(
        ["source", "strategy_id", "side", "horizon"]
    ).reset_index(drop=True)


def price_path(
    record: SignalRecord,
    prices: pd.DataFrame | None,
    benchmark_prices: pd.DataFrame | None = None,
    *,
    max_days: int = 70,
) -> pd.DataFrame:
    """Normalized price path since the signal, for charting one signal.

    Columns: date, trading_days_since_signal, ticker_index and
    benchmark_index (entry price = 100), directed_return. The signal-date
    row is included (index vs the entry price) so the entry gap is visible.
    Empty when the ticker has no bars on/before the signal date.
    """
    bars = _bars_by_ticker(prices)
    if benchmark_prices is not None and len(benchmark_prices):
        for ticker, series in _bars_by_ticker(benchmark_prices).items():
            bars.setdefault(ticker, series)
    series = bars.get(record.ticker)
    if series is None:
        return pd.DataFrame(
            columns=["date", "trading_days_since_signal", "ticker_index",
                     "benchmark_index", "directed_return"]
        )
    signal_day = date.fromisoformat(record.signal_date)
    signal_idx = series.index_on_or_before(signal_day)
    if signal_idx < 0:
        return pd.DataFrame(
            columns=["date", "trading_days_since_signal", "ticker_index",
                     "benchmark_index", "directed_return"]
        )
    _entry_idx, entry_price = _entry(series, signal_idx, record.entry_rule)
    if entry_price is None:
        # Awaiting entry: index to the signal close so the path still draws.
        entry_price = float(series.adj_close[signal_idx])
    bench = bars.get(record.benchmark)
    bench_entry = _benchmark_entry(bench, signal_day, record.entry_rule)
    end_idx = min(len(series.dates) - 1, signal_idx + max_days)
    rows: list[dict[str, Any]] = []
    for idx in range(signal_idx, end_idx + 1):
        day = pd.Timestamp(series.dates[idx]).date()
        close = float(series.adj_close[idx])
        bench_index = np.nan
        if bench is not None and bench_entry:
            bench_idx = bench.index_on_or_before(day)
            if bench_idx >= 0:
                bench_index = float(bench.adj_close[bench_idx]) / bench_entry * 100.0
        rows.append(
            {
                "date": pd.Timestamp(day),
                "trading_days_since_signal": idx - signal_idx,
                "ticker_index": close / entry_price * 100.0,
                "benchmark_index": bench_index,
                "directed_return": _directed(record.direction, entry_price, close),
            }
        )
    return pd.DataFrame(rows)


def filter_records(
    records: list[SignalRecord],
    *,
    sources: list[str] | None = None,
    sides: list[str] | None = None,
    strategies: list[str] | None = None,
) -> list[SignalRecord]:
    out = records
    if sources:
        out = [r for r in out if r.source in sources]
    if sides:
        out = [r for r in out if r.side in sides]
    if strategies:
        out = [r for r in out if r.strategy_id in strategies]
    return out


__all__ = [
    "ENTRY_RULES", "HORIZONS", "LIVE_FORWARD_MAX_AGE_DAYS", "SIDES",
    "SMALL_N_THRESHOLD", "SOURCES", "SignalEvaluation", "SignalJournal",
    "SignalRecord", "check_live_forward", "default_journal_path",
    "evaluate_signals", "filter_records", "make_record", "price_path",
    "records_from_backtest_trades", "records_from_scan", "scorecard",
    "strategy_id_for",
]
