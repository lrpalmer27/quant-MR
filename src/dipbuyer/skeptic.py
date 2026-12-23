"""The Skeptic ("shoulder demon"): a deterministic noise/luck auditor.

Every backtest result that anyone gets excited about must walk past this
module first. It asks, in plain English: could luck, market drift, search
over many variants, a few lucky trades, or fragile parameters explain this
result just as well as skill?

Design rules (see docs/SKEPTIC.md):
- Gates with hard vetoes, never one averaged score. A great Sharpe cannot
  out-vote a failed placebo test.
- Verdict is RED (likely noise / do not promote), AMBER (inconclusive), or
  GREEN (survives the V1 checks so far; paper-trade eligible, never
  "proven"). Thresholds are frozen in ``config/skeptic.yaml``.
- The counter-case prints first: the 3 strongest reasons the result might
  be luck, then what survives, then what would flip the verdict.
- Deterministic code only. The verdict is computed from the trial ledger
  and the return/trade series — never written by whichever human or agent
  proposed the strategy. Proposer and judge stay separate.
- One results workflow, two speeds: this module lives in the shared
  engine. CLI, viewer, and any future static snapshot all render the same
  ``SkepticReport.to_dict()``; there is no web-only reimplementation.

V1 checks: trial ledger + holdout peek counter, HAC (Newey-West) t-stat,
slot-matched placebo + inverted-signal run, concentration/leave-one-out,
year/regime/market splits, cost x2/x3 + 1-day-delay stress, parameter
plateau. V2 (not built yet, gates reserved): deflated Sharpe / minimum
track record, BH/Holm false-discovery control, PBO via CSCV, Hansen SPA,
purged walk-forward, factor-residual alpha, matched-dip control group.
The ledger schema already stores full params + config hash + a daily
return series reference per run so V2 can consume it without migration.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dipbuyer.config import StrategyConfig
from dipbuyer.metrics import sharpe_ratio

# --------------------------------------------------------------------------
# Frozen thresholds (mirror config/skeptic.yaml; a test asserts they match)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SkepticThresholds:
    placebo_red_below: float = 90.0  # percentile
    placebo_green_at_least: float = 97.5
    hac_t_red_below: float = 2.0
    hac_t_green_at_least: float = 3.0
    plateau_red_below: float = 0.4
    plateau_green_at_least: float = 0.6
    top5_share_red_above: float = 1.0  # >100% of profit: rest net negative
    top5_share_amber_above: float = 0.7
    effective_bets_amber_below: float = 100.0
    oos_retention_red_below: float = 0.0
    oos_retention_amber_below: float = 0.3
    planning_haircut: float = 0.5  # planning figure = OOS x this, never 1.0
    placebo_runs_default: int = 1000


def load_thresholds(path: str | Path | None) -> SkepticThresholds:
    """Load frozen thresholds from YAML; missing file -> spec defaults."""
    if path is None or not Path(path).exists():
        return SkepticThresholds()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    section = raw.get("skeptic", raw)
    known = set(SkepticThresholds.__dataclass_fields__)
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"Unknown skeptic threshold keys: {sorted(unknown)}")
    return SkepticThresholds(**section)


# --------------------------------------------------------------------------
# Trial ledger: append-only, backfilled honestly, peek counter
# --------------------------------------------------------------------------

TRIAL_KINDS = ("backtest", "skeptic_rerun", "backfill", "exploration")
_COUNTED_KINDS = frozenset(TRIAL_KINDS)


def _cluster_key(entry: dict[str, Any]) -> str:
    """Near-duplicate clustering for the effective trial count.

    Exact-duplicate configs collapse; numeric parameters are bucketed on a
    ~1.5x log grid so RSI 9 vs 10 counts as one idea while RSI 10 vs 25
    does not. Booleans/strings (filters, exit mode) always distinguish.
    This is a heuristic floor on search, not a proof of independence.
    """
    params = entry.get("params") or {}
    if not params:
        return f"{entry.get('variant')}|{entry.get('universe')}|{entry.get('config_hash')}"
    parts: list[str] = [str(entry.get("universe"))]
    for key in sorted(params):
        value = params[key]
        if key in ("name", "description"):
            continue
        if isinstance(value, bool) or value is None or isinstance(value, str):
            parts.append(f"{key}={value}")
        elif isinstance(value, (int, float)):
            if value == 0:
                bucket = "0"
            else:
                bucket = str(math.floor(math.log(abs(float(value))) / math.log(1.5)))
                if value < 0:
                    bucket = "-" + bucket
            parts.append(f"{key}~{bucket}")
    return "|".join(parts)


class TrialLedger:
    """Append-only JSONL ledger of every trial ever run.

    ``backfill_path`` is the committed, honestly-labelled seed history
    (variants A-H/GH, metrics unknown where they were never recorded).
    ``local_path`` is where new runs append (gitignored ``data/`` by
    default). There is deliberately no update/delete API: abandoned and
    embarrassing runs count, forever. Holdout looks are entries too
    (``kind="holdout_peek"``) with their own counter.
    """

    def __init__(
        self,
        local_path: str | Path,
        backfill_path: str | Path | None = None,
    ) -> None:
        self.local_path = Path(local_path)
        self.backfill_path = Path(backfill_path) if backfill_path else None

    @staticmethod
    def _read(path: Path | None) -> list[dict[str, Any]]:
        if path is None or not path.exists():
            return []
        entries = []
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt trial ledger {path}:{line_no}: {exc}") from exc
        return entries

    def entries(self) -> list[dict[str, Any]]:
        return self._read(self.backfill_path) + self._read(self.local_path)

    def append(self, entry: dict[str, Any]) -> dict[str, Any]:
        entry = dict(entry)
        entry.setdefault("timestamp", datetime.now(UTC).isoformat())
        kind = entry.get("kind", "backtest")
        if kind not in (*TRIAL_KINDS, "holdout_peek"):
            raise ValueError(f"Unknown ledger entry kind {kind!r}")
        entry["kind"] = kind
        # Validate JSON-serializability before touching the file.
        line = json.dumps(entry, sort_keys=True, default=str)
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        with self.local_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return entry

    def record_backtest(
        self,
        result: Any,
        *,
        runner: str,
        purpose: str = "backtest",
        start: str | None = None,
        end: str | None = None,
        daily_returns_ref: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Log one executed backtest (base run or skeptic rerun).

        Full params + config hash are stored so the daily return series is
        reproducible; ``daily_returns_ref`` optionally points at a saved
        equity CSV. V2 corrections (DSR/PBO/SPA) read exactly this schema.
        """
        config: StrategyConfig = result.config
        metrics = {
            key: (None if value is None or (isinstance(value, float) and math.isnan(value))
                  else float(value))
            for key, value in result.metrics.items()
        }
        return self.append(
            {
                "kind": "backtest" if purpose == "backtest" else "skeptic_rerun",
                "purpose": purpose,
                "variant": config.name,
                "universe": result.universe_name,
                "start": start,
                "end": end,
                "config_hash": config.config_hash(),
                "params": config.to_dict(),
                "metrics": metrics,
                "runner": runner,
                "daily_returns_ref": daily_returns_ref,
                "reproducible_from": "config_hash+params+universe+dates",
                "backfilled": False,
                "notes": notes,
            }
        )

    def record_peek(self, holdout_label: str, *, runner: str, notes: str = "") -> dict:
        """Log one look at the lockbox holdout. Each peek is a trial."""
        return self.append(
            {
                "kind": "holdout_peek",
                "holdout": holdout_label,
                "runner": runner,
                "notes": notes,
            }
        )

    def peek_count(self) -> int:
        return sum(1 for e in self.entries() if e.get("kind") == "holdout_peek")

    def trial_count(self) -> int:
        return sum(1 for e in self.entries() if e.get("kind") in _COUNTED_KINDS)

    def effective_trials(self) -> int:
        keys = {
            _cluster_key(e) for e in self.entries() if e.get("kind") in _COUNTED_KINDS
        }
        return len(keys)


# --------------------------------------------------------------------------
# Honest t-stats: naive vs HAC (Newey-West)
# --------------------------------------------------------------------------


def naive_tstat(series: pd.Series | np.ndarray) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def hac_tstat(series: pd.Series | np.ndarray, lag: int) -> float:
    """Newey-West t-stat for the mean, Bartlett kernel, given lag.

    Overlapping multi-day holds make neighbouring daily excess returns
    correlated; the naive t pretends they are independent and inflates
    itself by roughly sqrt(horizon). Lag must be >= hold horizon - 1.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    lag = max(0, min(int(lag), n - 1))
    centered = x - x.mean()
    long_run_var = float(centered @ centered) / n
    for ell in range(1, lag + 1):
        weight = 1.0 - ell / (lag + 1.0)
        cov = float(centered[ell:] @ centered[:-ell]) / n
        long_run_var += 2.0 * weight * cov
    if long_run_var <= 0:
        return float("nan")
    se = math.sqrt(long_run_var / n)
    return float(x.mean() / se) if se > 0 else float("nan")


def excess_returns(equity: pd.DataFrame) -> pd.Series:
    """Daily strategy-minus-benchmark returns, indexed by date.

    Falls back to raw strategy returns (labelled by the caller) when no
    benchmark equity is present.
    """
    frame = equity.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").set_index("date")
    strat = frame["equity"].pct_change()
    if "benchmark_equity" in frame and frame["benchmark_equity"].notna().sum() > 1:
        bench = frame["benchmark_equity"].pct_change()
        return (strat - bench).dropna()
    return strat.dropna()


def effective_bets(trades: pd.DataFrame) -> float:
    """Independent-bet estimate after same-day clustering (Kish).

    40 dip signals on one crash day are ~1 bet, not 40. Clusters trades by
    entry signal date: (sum n)^2 / sum(n^2) over cluster sizes.
    """
    if trades is None or len(trades) == 0 or "entry_signal_date" not in trades:
        return 0.0
    sizes = trades.groupby(pd.to_datetime(trades["entry_signal_date"])).size()
    return float(sizes.sum() ** 2 / (sizes.astype(float) ** 2).sum())


# --------------------------------------------------------------------------
# Concentration, leave-one-out, splits
# --------------------------------------------------------------------------


def concentration(trades: pd.DataFrame) -> dict[str, Any]:
    """How much of the profit is a handful of trades/days/tickers?"""
    out: dict[str, Any] = {
        "total_pnl": 0.0, "top1_share": float("nan"), "top5_share": float("nan"),
        "top10_share": float("nan"), "top_day_share": float("nan"),
        "top_ticker_share": float("nan"), "loo": {},
    }
    if trades is None or len(trades) == 0:
        return out
    pnl = trades["pnl"].astype(float)
    total = float(pnl.sum())
    out["total_pnl"] = total
    if total <= 0:
        # Shares of a non-positive total are meaningless; gate reads total.
        return out
    ranked = pnl.sort_values(ascending=False)
    for k in (1, 5, 10):
        out[f"top{k}_share"] = float(ranked.head(k).sum() / total)
    by_day = trades.groupby(pd.to_datetime(trades["exit_date"]))["pnl"].sum()
    by_ticker = trades.groupby("ticker")["pnl"].sum()
    out["top_day_share"] = float(by_day.max() / total)
    out["top_ticker_share"] = float(by_ticker.max() / total)

    def remaining(mask: pd.Series) -> float:
        return float(pnl[mask].sum())

    exit_dates = pd.to_datetime(trades["exit_date"])
    best_year = exit_dates.dt.year[pnl.idxmax()] if len(pnl) else None
    # Best year/ticker/day by summed pnl, then drop the whole group.
    year_pnl = trades.groupby(exit_dates.dt.year)["pnl"].sum()
    best_year = int(year_pnl.idxmax())
    best_ticker = str(by_ticker.idxmax())
    best_day = by_day.idxmax()
    out["loo"] = {
        "drop_best_year": {
            "dropped": best_year,
            "remaining_pnl": remaining(exit_dates.dt.year != best_year),
        },
        "drop_best_ticker": {
            "dropped": best_ticker,
            "remaining_pnl": remaining(trades["ticker"] != best_ticker),
        },
        "drop_best_day": {
            "dropped": str(pd.Timestamp(best_day).date()),
            "remaining_pnl": remaining(exit_dates != best_day),
        },
    }
    out["loo_flip"] = any(
        item["remaining_pnl"] <= 0 for item in out["loo"].values()
    )
    return out


def splits(
    result: Any,
    excess: pd.Series,
    constituents: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Year / regime / market splits. Unsupported splits say so honestly."""
    out: dict[str, Any] = {}
    if len(excess):
        yearly = excess.groupby(excess.index.year).sum()
        out["by_year"] = {int(y): float(v) for y, v in yearly.items()}
        out["years_positive"] = int((yearly > 0).sum())
        out["years_total"] = int(len(yearly))
    else:
        out["by_year"], out["years_positive"], out["years_total"] = {}, 0, 0

    equity = result.equity.copy()
    equity["date"] = pd.to_datetime(equity["date"])
    equity = equity.sort_values("date").set_index("date")
    out["regimes_positive"] = out["regimes_total"] = 0
    out["by_regime"] = {}
    if "benchmark_equity" in equity and equity["benchmark_equity"].notna().sum() > 260:
        bench = equity["benchmark_equity"]
        bull = bench > bench.rolling(200).mean()
        aligned = pd.concat(
            [excess.rename("excess"), bull.rename("bull")], axis=1, sort=True
        )
        aligned = aligned.dropna()
        for label, mask in (("bull", aligned["bull"]), ("bear", ~aligned["bull"])):
            part = aligned.loc[mask, "excess"]
            if len(part) >= 60:
                out["by_regime"][label] = {
                    "days": int(len(part)),
                    "mean_daily_excess": float(part.mean()),
                }
                out["regimes_total"] += 1
                out["regimes_positive"] += int(part.mean() > 0)

    out["by_market"] = {}
    out["markets_positive"] = out["markets_total"] = 0
    trades = result.trades
    if constituents is not None and len(trades) and "exchange" in constituents:
        market_of = (
            constituents.drop_duplicates("ticker").set_index("ticker")["exchange"]
        )
        grouped = trades.assign(market=trades["ticker"].map(market_of)).groupby("market")
        pnl_by_market = grouped["pnl"].sum()
        if len(pnl_by_market) > 1:
            out["by_market"] = {str(k): float(v) for k, v in pnl_by_market.items()}
            out["markets_total"] = int(len(pnl_by_market))
            out["markets_positive"] = int((pnl_by_market > 0).sum())
    return out


# --------------------------------------------------------------------------
# Slot-matched placebo + inverted signal
# --------------------------------------------------------------------------


def _slot_return_matrix(
    indicators: pd.DataFrame,
    config: StrategyConfig,
    signal_dates: list[pd.Timestamp],
) -> tuple[pd.DatetimeIndex, list[str], dict[pd.Timestamp, np.ndarray]]:
    """Trade return if entered on each signal date, for every ticker.

    Replicates the backtester's fill/exit arithmetic exactly (signal at
    close, fill next open with slippage/commission, exit rules evaluated
    at each close, fill next open) but vectorized across tickers, so
    1,000 placebo draws are matrix gathers instead of 1,000 backtests.
    Earnings exits are not simulated (eligibility at entry still applies
    the veto); portfolio interactions are held fixed via slot weights.
    """
    dates = pd.DatetimeIndex(sorted(indicators["date"].unique()))
    tickers = sorted(indicators["ticker"].unique())
    pivots = {
        col: indicators.pivot(index="date", columns="ticker", values=col)
        .reindex(index=dates, columns=tickers)
        .to_numpy(dtype=float)
        for col in ("open", "close", "adj_close", "sma5", "rsi", "atr14")
    }
    date_pos = {d: i for i, d in enumerate(dates)}
    slip = config.slippage_bps / 10_000.0
    commission = config.commission_bps / 10_000.0
    out: dict[pd.Timestamp, np.ndarray] = {}
    for signal_date in signal_dates:
        s = date_pos[pd.Timestamp(signal_date)]
        e = s + 1 + config.entry_delay_days
        returns = np.full(len(tickers), np.nan)
        if e >= len(dates):
            out[pd.Timestamp(signal_date)] = returns
            continue
        entry_price = pivots["open"][e] * (1.0 + slip)
        entry_atr = pivots["atr14"][s]
        exited = np.zeros(len(tickers), dtype=bool)
        exit_fill = np.full(len(tickers), np.nan)
        last_decision = min(e + config.time_stop_days, len(dates) - 1)
        for d in range(e, last_decision + 1):
            hold = d - e
            close, adj = pivots["close"][d], pivots["adj_close"][d]
            reason = np.zeros(len(tickers), dtype=bool)
            if config.disaster_stop_mode == "pct":
                reason |= close <= entry_price * (1.0 - config.disaster_stop_pct)
            elif config.disaster_stop_mode == "atr":
                reason |= close <= entry_price - config.disaster_atr_mult * entry_atr
            if config.exit_mode == "sma5":
                reason |= adj > pivots["sma5"][d]
            elif config.exit_mode == "rsi":
                reason |= pivots["rsi"][d] > config.rsi_exit
            if hold >= config.time_stop_days:
                reason |= np.isfinite(close)
            newly = reason & ~exited & np.isfinite(entry_price) & (entry_price > 0)
            if newly.any():
                if d + 1 < len(dates):
                    fill = pivots["open"][d + 1] * (1.0 - slip)
                else:
                    fill = close * (1.0 - slip)
                exit_fill[newly] = fill[newly]
                exited |= newly
            if exited.all():
                break
        # Anything never exited (missing data) exits at last decision close.
        rest = ~exited & np.isfinite(entry_price) & (entry_price > 0)
        exit_fill[rest] = pivots["close"][last_decision][rest] * (1.0 - slip)
        valid = np.isfinite(exit_fill) & np.isfinite(entry_price) & (entry_price > 0)
        returns[valid] = (
            exit_fill[valid] * (1.0 - commission)
            / (entry_price[valid] * (1.0 + commission))
            - 1.0
        )
        out[pd.Timestamp(signal_date)] = returns
    return dates, tickers, out


def _eligible_pool(
    indicators: pd.DataFrame,
    constituents: pd.DataFrame,
    config: StrategyConfig,
    min_dollar_volume: float,
    signal_date: pd.Timestamp,
    *,
    fundamentals_provider=None,
    earnings_provider=None,
) -> pd.DataFrame:
    """Eligible candidates on one date (shared scoring/eligibility code)."""
    from dipbuyer.quality import assess_quality
    from dipbuyer.scoring import mark_eligibility, score_snapshot
    from dipbuyer.universe import member_tickers_on, normalize_constituents

    rows = indicators[indicators["date"] == signal_date].copy()
    if len(rows) == 0:
        return rows
    constituents = normalize_constituents(constituents)
    members = member_tickers_on(constituents, signal_date.date())
    rows["in_universe"] = rows["ticker"].isin(members)
    meta = constituents.drop_duplicates("ticker").set_index("ticker")
    rows["sector"] = rows["ticker"].map(meta["sector"]).fillna("Unknown")
    rows["name"] = rows["ticker"].map(meta["name"]).fillna(rows["ticker"])
    if fundamentals_provider is None and earnings_provider is None:
        rows["quality_status"] = "unknown"
        rows["quality_score"] = np.nan
        rows["quality_reasons"] = "no point-in-time fundamentals on/before decision date"
        rows["earnings_days"] = np.nan
        rows["next_earnings_date"] = ""
    else:
        status, score, reasons, earn_days, earn_date = [], [], [], [], []
        for ticker in rows["ticker"]:
            record = (
                fundamentals_provider.get_fundamentals(str(ticker), signal_date.date())
                if fundamentals_provider is not None else None
            )
            assessment = assess_quality(record, config)
            status.append(assessment.status)
            score.append(assessment.score if assessment.score is not None else np.nan)
            reasons.append("; ".join(assessment.reasons))
            when = (
                earnings_provider.next_earnings_date(str(ticker), signal_date.date())
                if earnings_provider is not None else None
            )
            earn_days.append(float((when - signal_date.date()).days) if when else np.nan)
            earn_date.append(when.isoformat() if when else "")
        rows["quality_status"] = status
        rows["quality_score"] = score
        rows["quality_reasons"] = reasons
        rows["earnings_days"] = earn_days
        rows["next_earnings_date"] = earn_date
    scored = mark_eligibility(
        score_snapshot(rows, config), config, min_dollar_volume, reasons=False
    )
    return scored[scored["eligible"]].sort_values(
        ["score", "ticker"], ascending=[False, True]
    ).reset_index(drop=True)


def placebo_test(
    prices: pd.DataFrame,
    constituents: pd.DataFrame,
    config: StrategyConfig,
    trades: pd.DataFrame,
    *,
    benchmark_prices: pd.DataFrame | None = None,
    min_dollar_volume: float = 20_000_000.0,
    runs: int = 1000,
    seed: int = 20261223,
    fundamentals_provider=None,
    earnings_provider=None,
) -> dict[str, Any]:
    """Could random eligible picks, traded identically, match the result?

    Each real trade is a slot (same signal date, weight, hold/exit rules,
    costs). A placebo draw fills every slot with a random name from that
    date's eligible pool — shuffling who got picked while holding market
    drift, exit rules, and universe bias fixed. The inverted run fills
    slots with the *lowest*-scored eligible names: a real ranking effect
    should degrade, noise won't care.
    """
    from dipbuyer.signals import compute_indicator_frame

    result: dict[str, Any] = {"runs": runs, "seed": seed, "status": "unknown"}
    if trades is None or len(trades) == 0:
        result["detail"] = "no trades to placebo-test"
        return result
    indicators = compute_indicator_frame(prices, benchmark_prices, config.rsi_period)
    signal_dates = sorted(pd.to_datetime(trades["entry_signal_date"]).unique())
    _, tickers, slot_returns = _slot_return_matrix(indicators, config, signal_dates)
    ticker_pos = {t: i for i, t in enumerate(tickers)}
    weights = trades["weight"].astype(float).to_numpy()
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.ones(len(trades))
    weights = weights / weights.sum()

    rng = np.random.default_rng(seed)
    placebo_means = np.zeros(runs)
    real_mean = 0.0
    inverted_mean = 0.0
    usable_weight = 0.0
    pools: dict[pd.Timestamp, pd.DataFrame] = {}
    trades = trades.assign(
        _signal=pd.to_datetime(trades["entry_signal_date"]), _w=weights
    )
    for signal_date, group in trades.groupby("_signal"):
        signal_date = pd.Timestamp(signal_date)
        pool = _eligible_pool(
            indicators, constituents, config, min_dollar_volume, signal_date,
            fundamentals_provider=fundamentals_provider,
            earnings_provider=earnings_provider,
        )
        pools[signal_date] = pool
        returns_row = slot_returns[signal_date]
        pool_idx = np.array(
            [ticker_pos[t] for t in pool["ticker"] if t in ticker_pos], dtype=int
        )
        pool_returns = returns_row[pool_idx] if len(pool_idx) else np.array([])
        finite = np.isfinite(pool_returns)
        pool_idx, pool_returns = pool_idx[finite], pool_returns[finite]
        pool_scores = (
            pool["score"].astype(float).to_numpy()[finite]
            if len(pool) else np.array([])
        )
        group_weights = group["_w"].to_numpy()
        real_returns = np.array(
            [returns_row[ticker_pos[t]] if t in ticker_pos else np.nan
             for t in group["ticker"]]
        )
        if len(pool_returns) == 0 or not np.isfinite(real_returns).all():
            continue
        usable_weight += float(group_weights.sum())
        real_mean += float(group_weights @ real_returns)
        k = len(group)
        if len(pool_returns) >= k:
            keys = rng.random((runs, len(pool_returns)))
            picks = np.argpartition(keys, k - 1, axis=1)[:, :k] if k > 1 else \
                np.argmin(keys, axis=1, keepdims=True)
        else:
            picks = rng.integers(0, len(pool_returns), size=(runs, k))
        placebo_means += pool_returns[picks] @ group_weights
        # Inverted: lowest-scored eligible names fill the slots.
        order = np.argsort(pool_scores, kind="stable")
        inverted_idx = order[np.arange(k) % len(order)]
        inverted_mean += float(group_weights @ pool_returns[inverted_idx])

    if usable_weight < 0.5:
        result["detail"] = (
            f"eligible pool reconstructable for only {usable_weight:.0%} of "
            "trade weight; placebo not trustworthy"
        )
        return result
    # Renormalize to usable slots so real/placebo/inverted compare alike.
    real_mean /= usable_weight
    inverted_mean /= usable_weight
    placebo_means /= usable_weight
    percentile = float(
        100.0
        * ((placebo_means < real_mean).sum()
           + 0.5 * (placebo_means == real_mean).sum())
        / runs
    )
    result.update(
        {
            "status": "ok",
            "real_slot_mean_return": float(real_mean),
            "inverted_slot_mean_return": float(inverted_mean),
            "placebo_mean_return": float(placebo_means.mean()),
            "placebo_p95_return": float(np.quantile(placebo_means, 0.95)),
            "percentile": percentile,
            "p_value_ge": float((placebo_means >= real_mean).mean()),
            "usable_weight": float(usable_weight),
            "detail": (
                "slot-matched: same dates/count/weights/hold+exit rules/costs; "
                "earnings exits and portfolio interactions held fixed"
            ),
        }
    )
    return result


# --------------------------------------------------------------------------
# Parameter plateau + stress configs
# --------------------------------------------------------------------------


def plateau_configs(config: StrategyConfig) -> list[tuple[str, StrategyConfig]]:
    """Neighbouring parameter sets (+/-10-25%). Real effects form a plateau."""
    neighbours: list[tuple[str, StrategyConfig]] = []

    def add(label: str, **changes: Any) -> None:
        candidate = replace(config, **changes)
        if candidate.config_hash() != config.config_hash():
            neighbours.append((label, candidate))

    add("rsi_entry x0.8", rsi_entry=round(config.rsi_entry * 0.8, 3))
    add("rsi_entry x1.25", rsi_entry=round(min(config.rsi_entry * 1.25, 50.0), 3))
    if config.require_zscore:
        add("zscore_entry x0.85", zscore_entry=round(config.zscore_entry * 0.85, 3))
        add("zscore_entry x1.15", zscore_entry=round(config.zscore_entry * 1.15, 3))
    add("rsi_period +1", rsi_period=config.rsi_period + 1)
    for delta in (-2, 2):
        days = min(10, max(1, config.time_stop_days + delta))
        add(f"time_stop {days}d", time_stop_days=days)
    if config.disaster_stop_mode == "pct":
        add("stop x0.75", disaster_stop_pct=round(config.disaster_stop_pct * 0.75, 4))
        add("stop x1.25", disaster_stop_pct=round(config.disaster_stop_pct * 1.25, 4))
    return neighbours


def stress_configs(config: StrategyConfig) -> list[tuple[str, StrategyConfig]]:
    """Costs x2/x3 and entry delayed one extra trading day."""
    return [
        ("costs_x2", replace(
            config,
            slippage_bps=config.slippage_bps * 2,
            commission_bps=config.commission_bps * 2,
        )),
        ("costs_x3", replace(
            config,
            slippage_bps=config.slippage_bps * 3,
            commission_bps=config.commission_bps * 3,
        )),
        ("delay_1d", replace(config, entry_delay_days=config.entry_delay_days + 1)),
    ]


def plateau_ratio(base_sharpe: float, neighbour_sharpes: list[float]) -> float:
    """Mean neighbour Sharpe / peak Sharpe. <~0.6 is a spike, not a plateau."""
    values = [v for v in neighbour_sharpes if v is not None and math.isfinite(v)]
    if not values or not math.isfinite(base_sharpe):
        return float("nan")
    peak = max([base_sharpe, *values])
    if peak <= 0:
        return float("nan")
    return float(np.mean(values) / peak)


# --------------------------------------------------------------------------
# Evidence -> gates -> verdict (pure, deterministic, unit-testable)
# --------------------------------------------------------------------------


@dataclass
class SkepticEvidence:
    """Everything the gates read. Unknown = None, never fabricated."""

    hac_t: float | None = None
    naive_t: float | None = None
    placebo_percentile: float | None = None
    inverted_mean: float | None = None
    real_slot_mean: float | None = None
    plateau_ratio: float | None = None
    top5_share: float | None = None
    total_pnl: float | None = None
    loo_flip: bool | None = None
    base_sharpe: float | None = None
    cost2_sharpe: float | None = None
    cost3_sharpe: float | None = None
    delay_sharpe: float | None = None
    is_sharpe: float | None = None
    oos_sharpe: float | None = None
    effective_bets: float | None = None
    num_trades: int | None = None
    years_positive: int | None = None
    years_total: int | None = None
    regimes_positive: int | None = None
    regimes_total: int | None = None
    mechanism: str | None = None
    data_veto: str | None = None
    survivorship_warning: bool = False
    gross_only: bool = False
    trial_count: int | None = None
    effective_trials: int | None = None
    holdout_peeks: int | None = None


@dataclass
class GateResult:
    name: str
    status: str  # pass | amber | red | unknown | info
    headline: str
    detail: str = ""
    value: float | None = None
    flip_hint: str = ""
    blocks_green: bool = True  # unknown/info gates may opt out (V2, market)


def _fmt(value: float | None, digits: int = 2) -> str:
    return "unknown" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def evaluate_gates(
    ev: SkepticEvidence, thresholds: SkepticThresholds | None = None
) -> list[GateResult]:
    """Apply the frozen V1 gates. Order = severity of the question asked."""
    th = thresholds or SkepticThresholds()
    gates: list[GateResult] = []

    if ev.data_veto:
        gates.append(GateResult(
            "data_integrity", "red", f"Data-integrity veto: {ev.data_veto}",
            flip_hint="fix the data problem and rerun; no statistic overrides this",
        ))
    elif ev.survivorship_warning:
        gates.append(GateResult(
            "data_integrity", "amber",
            "Survivorship bias disclosed but unquantified "
            "(current constituents, not point-in-time)",
            flip_hint="rerun on point-in-time constituents covering the window",
        ))
    elif ev.gross_only:
        gates.append(GateResult(
            "data_integrity", "amber", "Gross-only result: no trading costs modelled",
            flip_hint="add commission + slippage and rerun",
        ))
    else:
        gates.append(GateResult(
            "data_integrity", "pass",
            "No data veto; costs modelled; no survivorship warning",
        ))

    if ev.placebo_percentile is None:
        gates.append(GateResult(
            "placebo", "unknown", "Placebo test not run / not trustworthy",
            flip_hint="run the slot-matched placebo (>=1,000 draws)",
        ))
    elif ev.placebo_percentile < th.placebo_red_below:
        gates.append(GateResult(
            "placebo", "red",
            f"Placebo percentile {_fmt(ev.placebo_percentile, 1)}: random eligible "
            "picks traded the same way match this result",
            value=ev.placebo_percentile,
            flip_hint=f"placebo percentile >= {th.placebo_green_at_least:g} on fresh data",
        ))
    elif ev.placebo_percentile < th.placebo_green_at_least:
        gates.append(GateResult(
            "placebo", "amber",
            f"Placebo percentile {_fmt(ev.placebo_percentile, 1)}: better than most "
            "random picks, not decisively",
            value=ev.placebo_percentile,
            flip_hint=f"placebo percentile >= {th.placebo_green_at_least:g}",
        ))
    else:
        gates.append(GateResult(
            "placebo", "pass",
            f"Placebo percentile {_fmt(ev.placebo_percentile, 1)}: random picks "
            "rarely match this",
            value=ev.placebo_percentile,
        ))

    if (
        ev.inverted_mean is not None and ev.real_slot_mean is not None
        and math.isfinite(ev.inverted_mean) and math.isfinite(ev.real_slot_mean)
    ):
        if ev.inverted_mean >= ev.real_slot_mean:
            gates.append(GateResult(
                "inverted_signal", "red",
                "Inverted signal (lowest-scored eligible names) did as well or "
                "better: the ranking carries no information",
                value=ev.inverted_mean,
                flip_hint="real picks must clearly beat inverted picks",
            ))
        else:
            gates.append(GateResult(
                "inverted_signal", "pass",
                f"Inverted picks lag real picks "
                f"({_fmt(ev.inverted_mean * 100)}% vs {_fmt(ev.real_slot_mean * 100)}% "
                "mean slot return)",
                value=ev.inverted_mean,
            ))

    if ev.hac_t is None or not math.isfinite(ev.hac_t):
        gates.append(GateResult(
            "hac_t", "unknown", "HAC t-stat unavailable (too little data)",
            flip_hint="longer history / more independent bets",
        ))
    elif ev.hac_t < th.hac_t_red_below:
        gates.append(GateResult(
            "hac_t", "red",
            f"HAC t {_fmt(ev.hac_t)} (naive t {_fmt(ev.naive_t)}): indistinguishable "
            "from zero once overlapping holds are accounted for",
            value=ev.hac_t,
            flip_hint=f"HAC t >= {th.hac_t_green_at_least:g} (search-adjusted bar)",
        ))
    elif ev.hac_t < th.hac_t_green_at_least:
        gates.append(GateResult(
            "hac_t", "amber",
            f"HAC t {_fmt(ev.hac_t)} (naive t {_fmt(ev.naive_t)}): suggestive, "
            "below the t>=3 bar a searched-for signal must clear",
            value=ev.hac_t,
            flip_hint=f"HAC t >= {th.hac_t_green_at_least:g}",
        ))
    else:
        gates.append(GateResult(
            "hac_t", "pass",
            f"HAC t {_fmt(ev.hac_t)} (naive t {_fmt(ev.naive_t)}) clears the t>=3 bar",
            value=ev.hac_t,
        ))

    if ev.plateau_ratio is None or not math.isfinite(ev.plateau_ratio):
        gates.append(GateResult(
            "plateau", "unknown", "Parameter plateau not measured",
            flip_hint="perturb thresholds/lookbacks/holds +/-10-25% and rerun",
        ))
    elif ev.plateau_ratio < th.plateau_red_below:
        gates.append(GateResult(
            "plateau", "red",
            f"Plateau ratio {_fmt(ev.plateau_ratio)}: a parameter spike, not an effect",
            value=ev.plateau_ratio,
            flip_hint=f"plateau ratio >= {th.plateau_green_at_least:g}",
        ))
    elif ev.plateau_ratio < th.plateau_green_at_least:
        gates.append(GateResult(
            "plateau", "amber",
            f"Plateau ratio {_fmt(ev.plateau_ratio)}: neighbours sag; peak may be luck",
            value=ev.plateau_ratio,
            flip_hint=f"plateau ratio >= {th.plateau_green_at_least:g}",
        ))
    else:
        gates.append(GateResult(
            "plateau", "pass",
            f"Plateau ratio {_fmt(ev.plateau_ratio)}: neighbouring parameters also work",
            value=ev.plateau_ratio,
        ))

    if ev.total_pnl is not None and ev.total_pnl <= 0:
        gates.append(GateResult(
            "concentration", "red", "Total trade PnL is not positive",
            value=ev.total_pnl, flip_hint="a positive result worth auditing",
        ))
    elif ev.top5_share is None or not math.isfinite(ev.top5_share):
        gates.append(GateResult(
            "concentration", "unknown", "Concentration not measured",
            flip_hint="trade-level PnL required",
        ))
    elif ev.top5_share > th.top5_share_red_above:
        gates.append(GateResult(
            "concentration", "red",
            f"Top 5 trades are {_fmt(ev.top5_share * 100, 0)}% of profit: "
            "everything else combined lost money",
            value=ev.top5_share, flip_hint="broad-based profit across many trades",
        ))
    elif ev.top5_share > th.top5_share_amber_above or ev.loo_flip:
        reason = (
            f"top 5 trades are {_fmt(ev.top5_share * 100, 0)}% of profit"
            if ev.top5_share > th.top5_share_amber_above
            else "dropping the best year/ticker/day flips total PnL non-positive"
        )
        gates.append(GateResult(
            "concentration", "amber", f"Concentrated: {reason}",
            value=ev.top5_share,
            flip_hint="profit survives leave-one-out and top-5 share < 70%",
        ))
    else:
        gates.append(GateResult(
            "concentration", "pass",
            f"Top 5 trades are {_fmt(ev.top5_share * 100, 0)}% of profit; "
            "leave-one-out survives",
            value=ev.top5_share,
        ))

    if ev.cost2_sharpe is None or not math.isfinite(ev.cost2_sharpe):
        gates.append(GateResult(
            "cost_stress", "unknown", "Cost stress not run",
            flip_hint="rerun at costs x2/x3",
        ))
    elif ev.cost2_sharpe <= 0:
        gates.append(GateResult(
            "cost_stress", "red",
            f"Dies at 2x costs (Sharpe {_fmt(ev.cost2_sharpe)}): the edge was "
            "smaller than trading friction",
            value=ev.cost2_sharpe, flip_hint="positive Sharpe at 2x costs",
        ))
    elif ev.cost3_sharpe is not None and math.isfinite(ev.cost3_sharpe) \
            and ev.cost3_sharpe <= 0:
        gates.append(GateResult(
            "cost_stress", "amber",
            f"Survives 2x costs (Sharpe {_fmt(ev.cost2_sharpe)}), dies at 3x "
            f"({_fmt(ev.cost3_sharpe)})",
            value=ev.cost2_sharpe, flip_hint="positive Sharpe at 3x costs",
        ))
    else:
        gates.append(GateResult(
            "cost_stress", "pass",
            f"Survives 2x costs (Sharpe {_fmt(ev.cost2_sharpe)})"
            + (f" and 3x ({_fmt(ev.cost3_sharpe)})"
               if ev.cost3_sharpe is not None and math.isfinite(ev.cost3_sharpe) else ""),
            value=ev.cost2_sharpe,
        ))

    if ev.delay_sharpe is None or not math.isfinite(ev.delay_sharpe):
        gates.append(GateResult(
            "entry_delay", "unknown", "1-day entry-delay stress not run",
            flip_hint="rerun with entries delayed one extra trading day",
        ))
    elif ev.delay_sharpe <= 0:
        gates.append(GateResult(
            "entry_delay", "amber",
            f"Dies if entry is delayed 1 day (Sharpe {_fmt(ev.delay_sharpe)}): "
            "timing-fragile",
            value=ev.delay_sharpe, flip_hint="positive Sharpe with 1-day delay",
        ))
    else:
        gates.append(GateResult(
            "entry_delay", "pass",
            f"Survives 1-day entry delay (Sharpe {_fmt(ev.delay_sharpe)})",
            value=ev.delay_sharpe,
        ))

    retention = None
    if (
        ev.is_sharpe is not None and ev.oos_sharpe is not None
        and math.isfinite(ev.is_sharpe) and math.isfinite(ev.oos_sharpe)
        and ev.is_sharpe > 0
    ):
        retention = ev.oos_sharpe / ev.is_sharpe
    if retention is None:
        gates.append(GateResult(
            "oos_retention", "unknown",
            "Out-of-sample retention not measured (no positive in-sample Sharpe)",
            flip_hint="split-sample or walk-forward evidence (V2: purged CV)",
        ))
    elif retention < th.oos_retention_red_below:
        gates.append(GateResult(
            "oos_retention", "red",
            f"OOS retention {_fmt(retention)}: later-period Sharpe is negative "
            "while in-sample was positive",
            value=retention, flip_hint="positive later-period Sharpe",
        ))
    elif retention < th.oos_retention_amber_below:
        gates.append(GateResult(
            "oos_retention", "amber",
            f"OOS retention {_fmt(retention)}: most of the edge evaporated "
            "in the later period",
            value=retention,
            flip_hint=f"retention >= {th.oos_retention_amber_below:g}",
        ))
    else:
        gates.append(GateResult(
            "oos_retention", "pass",
            f"OOS retention {_fmt(retention)} (later Sharpe {_fmt(ev.oos_sharpe)} "
            f"vs earlier {_fmt(ev.is_sharpe)})",
            value=retention,
        ))

    if ev.effective_bets is None:
        gates.append(GateResult(
            "breadth", "unknown", "Effective bet count not measured",
            flip_hint="trade dates required",
        ))
    elif ev.effective_bets < th.effective_bets_amber_below:
        gates.append(GateResult(
            "breadth", "amber",
            f"Only ~{ev.effective_bets:.0f} effective bets "
            f"({ev.num_trades} trades after same-day clustering): too thin to "
            "separate edge from luck",
            value=ev.effective_bets,
            flip_hint=f">= {th.effective_bets_amber_below:g} effective bets",
        ))
    else:
        gates.append(GateResult(
            "breadth", "pass",
            f"~{ev.effective_bets:.0f} effective bets from {ev.num_trades} trades",
            value=ev.effective_bets,
        ))

    split_problems = []
    if ev.years_total:
        if ev.years_positive is not None and ev.years_positive * 2 <= ev.years_total:
            split_problems.append(
                f"positive excess in only {ev.years_positive}/{ev.years_total} years"
            )
    if ev.regimes_total:
        if ev.regimes_positive is not None and ev.regimes_positive * 2 <= ev.regimes_total:
            split_problems.append(
                f"positive in only {ev.regimes_positive}/{ev.regimes_total} regimes"
            )
    if not ev.years_total and not ev.regimes_total:
        gates.append(GateResult(
            "splits", "unknown", "Year/regime splits unavailable",
            flip_hint="longer history with benchmark",
        ))
    elif split_problems:
        gates.append(GateResult(
            "splits", "amber", "Split fragility: " + "; ".join(split_problems),
            flip_hint="positive in a majority of years and regimes",
        ))
    else:
        gates.append(GateResult(
            "splits", "pass",
            f"Positive in {ev.years_positive}/{ev.years_total} years"
            + (f", {ev.regimes_positive}/{ev.regimes_total} regimes"
               if ev.regimes_total else ", regime split unavailable"),
        ))

    if not ev.mechanism:
        gates.append(GateResult(
            "mechanism", "amber",
            "No stated mechanism: why would this persist, and who is on the "
            "other side? 'The backtest likes it' is not a mechanism",
            flip_hint="state the mechanism before promoting",
        ))
    else:
        gates.append(GateResult(
            "mechanism", "pass", f"Mechanism stated: {ev.mechanism}",
        ))

    if ev.trial_count is not None:
        gates.append(GateResult(
            "search", "info",
            f"Search so far: {ev.trial_count} recorded trials "
            f"(~{ev.effective_trials} effective after clustering), "
            f"{ev.holdout_peeks or 0} holdout peeks. True N is understated "
            "if any run went unlogged; V2 DSR/FDR/SPA will price this in.",
            value=float(ev.effective_trials or ev.trial_count),
            blocks_green=False,
        ))
    gates.append(GateResult(
        "v2_corrections", "unknown",
        "V2 corrections not built yet (deflated Sharpe, PBO, SPA, BH/Holm): "
        "a V1 GREEN is provisional until search is priced in",
        blocks_green=False,
    ))
    return gates


def verdict_from_gates(gates: list[GateResult]) -> str:
    if any(g.status == "red" for g in gates):
        return "RED"
    if any(
        g.status == "amber" or (g.status == "unknown" and g.blocks_green)
        for g in gates
    ):
        return "AMBER"
    return "GREEN"


_VERDICT_LINE = {
    "RED": "RED — likely noise / do not promote",
    "AMBER": "AMBER — inconclusive, do not size up",
    "GREEN": "GREEN — survives the V1 checks so far (paper-trade eligible, not proven)",
}


@dataclass
class SkepticReport:
    variant: str
    universe: str
    verdict: str
    gates: list[GateResult]
    evidence: SkepticEvidence
    headline: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    label: str = ""  # e.g. DEMO / SYNTHETIC banner, printed verbatim
    planning_sharpe: float | None = None

    @property
    def counter_reasons(self) -> list[str]:
        severity = {"red": 0, "amber": 1, "unknown": 2}
        bad = [g for g in self.gates if g.status in severity]
        bad.sort(key=lambda g: severity[g.status])
        reasons = [g.headline for g in bad[:3]]
        # The counter-case is never empty, even on GREEN.
        fallbacks = [
            "Search is not yet priced in (V2 deflated Sharpe / PBO / SPA pending); "
            "the best of many trials always looks better than it is",
            "Planning figure already haircuts OOS Sharpe by half; published "
            "predictors decay ~26% out-of-sample and ~58% post-publication",
            "One history, one regime path: a single backtest is one draw, "
            "not a distribution",
        ]
        for fallback in fallbacks:
            if len(reasons) >= 3:
                break
            reasons.append(fallback)
        return reasons[:3]

    @property
    def survives(self) -> list[str]:
        return [g.headline for g in self.gates if g.status == "pass"]

    @property
    def flip_hints(self) -> list[str]:
        return [g.flip_hint for g in self.gates if g.flip_hint and g.status != "pass"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "universe": self.universe,
            "label": self.label,
            "verdict": self.verdict,
            "verdict_line": _VERDICT_LINE[self.verdict],
            "counter_reasons": self.counter_reasons,
            "survives": self.survives,
            "flip_hints": self.flip_hints,
            "planning_sharpe": self.planning_sharpe,
            "headline": self.headline,
            "evidence": asdict(self.evidence),
            "gates": [asdict(g) for g in self.gates],
            "details": self.details,
        }

    def render_text(self) -> str:
        lines: list[str] = []
        if self.label:
            lines.append(self.label)
        lines.append(
            f"SKEPTIC VERDICT: {_VERDICT_LINE[self.verdict]}"
        )
        ev = self.evidence
        lines.append(
            f"Variant {self.variant} on {self.universe}: "
            f"{ev.num_trades} trades (~{_fmt(ev.effective_bets, 0)} effective bets), "
            f"Sharpe {_fmt(ev.base_sharpe)}, HAC t {_fmt(ev.hac_t)} "
            f"(naive t {_fmt(ev.naive_t)})"
        )
        lines.append("Why this might be luck:")
        for i, reason in enumerate(self.counter_reasons, start=1):
            lines.append(f" {i}. {reason}")
        if self.survives:
            lines.append("What survives: " + "; ".join(self.survives))
        if self.planning_sharpe is not None and math.isfinite(self.planning_sharpe):
            lines.append(
                f"Planning figure if real: Sharpe ~{_fmt(self.planning_sharpe)} "
                "(OOS Sharpe x 0.5 haircut; size from this, never the backtest)"
            )
        if self.flip_hints:
            lines.append("To flip the verdict: " + "; ".join(self.flip_hints[:4]))
        lines.append("Gates:")
        for gate in self.gates:
            lines.append(f"  [{gate.status.upper():7s}] {gate.name}: {gate.headline}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Audit orchestration
# --------------------------------------------------------------------------

RerunFn = Callable[[StrategyConfig, str], Any]


def _sharpe_of(result: Any) -> float | None:
    value = result.metrics.get("sharpe")
    return float(value) if value is not None and math.isfinite(float(value)) else None


def audit_result(
    result: Any,
    *,
    prices: pd.DataFrame | None = None,
    constituents: pd.DataFrame | None = None,
    benchmark_prices: pd.DataFrame | None = None,
    min_dollar_volume: float = 20_000_000.0,
    rerun: RerunFn | None = None,
    ledger: TrialLedger | None = None,
    thresholds: SkepticThresholds | None = None,
    placebo_runs: int | None = None,
    seed: int = 20261223,
    mechanism: str | None = None,
    label: str = "",
    runner: str = "skeptic-audit",
    start: str | None = None,
    end: str | None = None,
    daily_returns_ref: str | None = None,
    fundamentals_provider=None,
    earnings_provider=None,
    do_placebo: bool = True,
    do_plateau: bool = True,
    do_stress: bool = True,
) -> SkepticReport:
    """Run every V1 check against one backtest result and judge it.

    ``rerun(config, purpose)`` re-executes the backtest under a perturbed
    config (plateau neighbours, cost/delay stress); without it those gates
    are honestly UNKNOWN and GREEN is impossible. Every rerun is appended
    to the ledger when one is supplied — skeptic looks are trials too.
    """
    th = thresholds or SkepticThresholds()
    config: StrategyConfig = result.config
    excess = excess_returns(result.equity)
    has_benchmark = (
        "benchmark_equity" in result.equity
        and result.equity["benchmark_equity"].notna().sum() > 1
    )
    lag = max(config.time_stop_days - 1, 0)
    conc = concentration(result.trades)
    split = splits(result, excess, constituents)

    # Later-period ("pseudo-OOS") vs earlier Sharpe; true split metrics win.
    is_sharpe = oos_sharpe = None
    if result.split_metrics:
        is_sharpe = result.split_metrics.get("in_sample", {}).get("sharpe")
        oos_sharpe = result.split_metrics.get("out_of_sample", {}).get("sharpe")
        is_sharpe = float(is_sharpe) if is_sharpe is not None else None
        oos_sharpe = float(oos_sharpe) if oos_sharpe is not None else None
    elif len(excess) >= 120:
        cut = int(len(excess) * 0.6)
        is_sharpe = sharpe_ratio(excess.iloc[:cut])
        oos_sharpe = sharpe_ratio(excess.iloc[cut:])
        is_sharpe = is_sharpe if math.isfinite(is_sharpe) else None
        oos_sharpe = oos_sharpe if math.isfinite(oos_sharpe) else None

    details: dict[str, Any] = {
        "excess_basis": "strategy minus benchmark" if has_benchmark
        else "strategy only (no benchmark supplied)",
        "hac_lag": lag,
        "concentration": conc,
        "splits": split,
        "is_sharpe": is_sharpe,
        "oos_sharpe": oos_sharpe,
        "oos_basis": "split_date metrics" if result.split_metrics
        else "last 40% of window (pseudo-OOS, not an untouched lockbox)",
    }

    if ledger is not None:
        ledger.record_backtest(
            result, runner=runner, purpose="backtest",
            start=start, end=end, daily_returns_ref=daily_returns_ref,
            notes=f"skeptic audit base run{'; ' + label if label else ''}",
        )

    placebo: dict[str, Any] = {"status": "skipped"}
    if do_placebo and prices is not None and constituents is not None:
        placebo = placebo_test(
            prices, constituents, config, result.trades,
            benchmark_prices=benchmark_prices,
            min_dollar_volume=min_dollar_volume,
            runs=placebo_runs or th.placebo_runs_default,
            seed=seed,
            fundamentals_provider=fundamentals_provider,
            earnings_provider=earnings_provider,
        )
    details["placebo"] = placebo

    plateau_detail: dict[str, float | None] = {}
    neighbour_sharpes: list[float] = []
    stress_detail: dict[str, float | None] = {}
    if rerun is not None and do_plateau:
        for name, neighbour in plateau_configs(config):
            rerun_result = rerun(neighbour, f"plateau:{name}")
            if ledger is not None:
                ledger.record_backtest(
                    rerun_result, runner=runner, purpose=f"plateau:{name}",
                    start=start, end=end,
                )
            value = _sharpe_of(rerun_result)
            plateau_detail[name] = value
            if value is not None:
                neighbour_sharpes.append(value)
    if rerun is not None and do_stress:
        for name, stressed in stress_configs(config):
            rerun_result = rerun(stressed, f"stress:{name}")
            if ledger is not None:
                ledger.record_backtest(
                    rerun_result, runner=runner, purpose=f"stress:{name}",
                    start=start, end=end,
                )
            stress_detail[name] = _sharpe_of(rerun_result)
    details["plateau_neighbour_sharpes"] = plateau_detail
    details["stress_sharpes"] = stress_detail

    base_sharpe = _sharpe_of(result)
    ratio = (
        plateau_ratio(base_sharpe, neighbour_sharpes)
        if base_sharpe is not None and neighbour_sharpes else float("nan")
    )
    warnings_text = " ".join(result.warnings)
    evidence = SkepticEvidence(
        hac_t=hac_tstat(excess, lag) if len(excess) else None,
        naive_t=naive_tstat(excess) if len(excess) else None,
        placebo_percentile=placebo.get("percentile"),
        inverted_mean=placebo.get("inverted_slot_mean_return"),
        real_slot_mean=placebo.get("real_slot_mean_return"),
        plateau_ratio=ratio if math.isfinite(ratio) else None,
        top5_share=conc.get("top5_share"),
        total_pnl=conc.get("total_pnl"),
        loo_flip=conc.get("loo_flip"),
        base_sharpe=base_sharpe,
        cost2_sharpe=stress_detail.get("costs_x2"),
        cost3_sharpe=stress_detail.get("costs_x3"),
        delay_sharpe=stress_detail.get("delay_1d"),
        is_sharpe=is_sharpe,
        oos_sharpe=oos_sharpe,
        effective_bets=effective_bets(result.trades),
        num_trades=int(len(result.trades)),
        years_positive=split.get("years_positive"),
        years_total=split.get("years_total"),
        regimes_positive=split.get("regimes_positive"),
        regimes_total=split.get("regimes_total"),
        mechanism=mechanism,
        survivorship_warning="survivorship bias" in warnings_text,
        gross_only=(config.slippage_bps == 0 and config.commission_bps == 0),
        trial_count=ledger.trial_count() if ledger is not None else None,
        effective_trials=ledger.effective_trials() if ledger is not None else None,
        holdout_peeks=ledger.peek_count() if ledger is not None else None,
    )
    gates = evaluate_gates(evidence, th)
    planning = (
        oos_sharpe * th.planning_haircut
        if oos_sharpe is not None and math.isfinite(oos_sharpe) else None
    )
    return SkepticReport(
        variant=config.name,
        universe=result.universe_name,
        verdict=verdict_from_gates(gates),
        gates=gates,
        evidence=evidence,
        headline={
            key: result.metrics.get(key)
            for key in (
                "num_trades", "win_rate", "expectancy_per_trade", "total_return",
                "benchmark_total_return", "excess_total_return", "sharpe",
                "max_drawdown", "turnover", "avg_exposure", "rank_ic",
            )
        },
        details=details,
        label=label,
        planning_sharpe=planning,
    )
