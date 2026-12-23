"""Cross-sectional scoring and candidate selection.

On a market-dip day dozens of stocks can trigger at once, and they are all
correlated. So candidates are ranked against their peers that day with
percentile ranks, then selected top-down under a sector cap.

Composite score (0-100):
  stretch 40%      RSI inverted, z-score inverted, 5-day return inverted
  context 30%      6-1 momentum, distance above 200-day SMA, and (Phase 2)
                   fundamentals quality score when known; unknown quality
                   is neutral (0.5), never rewarded or punished for missing
                   data
  capitulation 15% booster count (only if the variant enables boosters)
  low-risk 15%     realized vol inverted, ATR% inverted, dollar volume
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.strategy import entry_trigger, passes_filters

WEIGHTS = {"stretch": 0.40, "context": 0.30, "capitulation": 0.15, "low_risk": 0.15}


def percentile_rank(series: pd.Series, invert: bool = False) -> pd.Series:
    """Percentile rank in [0, 1]; NaNs get a neutral 0.5.

    Same values as ``series.rank(pct=True, method="average")`` (ties share
    the average rank, denominator = number of non-NaN values), computed
    with numpy because this runs ~9x per backtest day.
    """
    values = series.to_numpy(dtype=float)
    if invert:
        values = -values
    out = np.full(len(values), 0.5)
    valid = ~np.isnan(values)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return pd.Series(out, index=series.index)
    valid_values = values[valid]
    _unique, inverse, counts = np.unique(
        valid_values, return_inverse=True, return_counts=True
    )
    # Average 1-based rank for each distinct value, then / n_valid.
    ends = np.cumsum(counts)
    starts = ends - counts
    avg_rank = starts + (counts + 1) / 2.0
    out[valid] = avg_rank[inverse] / n_valid
    return pd.Series(out, index=series.index)


def score_snapshot(snapshot: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Add score components + composite to one day's snapshot (all tickers).

    Ranks are computed across the whole universe that day, then eligibility
    (filters + entry trigger) is marked. Returns a copy.
    """
    df = snapshot.copy()
    if len(df) == 0:
        return df

    def rank(column: str, invert: bool = False) -> np.ndarray:
        return percentile_rank(df[column], invert=invert).to_numpy(dtype=float)

    stretch = (rank("rsi", True) + rank("zscore20", True) + rank("ret5", True)) / 3.0
    context_parts = [rank("momentum_6_1"), rank("dist_sma200")]
    if "quality_score" in df and df["quality_score"].notna().any():
        # Real quality component (Phase 2). percentile_rank fills unknown
        # with neutral 0.5, so missing fundamentals neither help nor hurt.
        context_parts.append(rank("quality_score"))
    context = sum(context_parts) / len(context_parts)
    # Vectorized booster_count (same rules as strategy.booster_count):
    # weak close, volume spike, 3+ down closes. NaN comparisons are False.
    booster_count = (
        (df["ibs"].to_numpy(dtype=float) < 0.2).astype(int)
        + (df["volume_ratio"].to_numpy(dtype=float) >= 1.5).astype(int)
        + (df["down_streak"].to_numpy(dtype=float) >= 3).astype(int)
    )
    if config.use_boosters_in_rank:
        capitulation = percentile_rank(
            pd.Series(booster_count.astype(float), index=df.index)
        ).to_numpy(dtype=float)
    else:
        capitulation = np.full(len(df), 0.5)  # neutral: shown, not ranked on
    low_risk = (
        rank("realized_vol", True) + rank("atr_pct", True)
        + rank("avg_dollar_volume")
    ) / 3.0
    df["stretch_score"] = stretch
    df["context_score"] = context
    df["booster_count"] = booster_count
    df["capitulation_score"] = capitulation
    df["low_risk_score"] = low_risk
    df["score"] = 100.0 * (
        WEIGHTS["stretch"] * stretch
        + WEIGHTS["context"] * context
        + WEIGHTS["capitulation"] * capitulation
        + WEIGHTS["low_risk"] * low_risk
    )
    return df


def mark_eligibility(
    scored: pd.DataFrame,
    config: StrategyConfig,
    min_dollar_volume: float,
    *,
    reasons: bool = True,
) -> pd.DataFrame:
    """Add passes_filters / entry_trigger / eligible / filter_failures columns.

    ``reasons=False`` (backtest daily loop) computes the same booleans
    vectorized and leaves filter_failures empty; the readable per-row
    rules in strategy.py remain the source of truth and a test asserts
    the two paths agree.
    """
    df = scored.copy()
    if not reasons:
        def col(name: str, default: float = np.nan) -> np.ndarray:
            if name in df:
                return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
            return np.full(len(df), default, dtype=float)

        passes = (
            (col("close") > config.min_price)
            & (col("avg_dollar_volume") >= min_dollar_volume)
            & ~np.isnan(col("sma200"))
            & (col("above_sma200", 0.0) > 0)
        )
        if "in_universe" in df:
            passes &= df["in_universe"].astype(bool).to_numpy()
        if config.require_momentum:
            passes &= col("momentum_6_1") > 0
        if config.require_quality:
            status = (
                df["quality_status"].astype(str).to_numpy()
                if "quality_status" in df
                else np.array(["unknown"] * len(df))
            )
            passes &= status == "pass"
        if config.earnings_veto:
            days = col("earnings_days")
            passes &= ~(np.isfinite(days) & (days >= 0)
                        & (days <= config.earnings_veto_days))
        triggers = col("rsi") < config.rsi_entry
        if config.require_zscore:
            triggers &= col("zscore20") < config.zscore_entry
        df["passes_filters"] = passes
        df["filter_failures"] = ""
        df["entry_trigger"] = triggers
        df["eligible"] = passes & triggers
        return df
    passes, failures, triggers = [], [], []
    # Dict records are far cheaper than iterrows Series in the daily loop;
    # passes_filters/entry_trigger only use .get()/`in`, which dicts support.
    # Only the columns the rules read are converted.
    rule_columns = [
        c for c in (
            "in_universe", "close", "avg_dollar_volume", "sma200",
            "above_sma200", "momentum_6_1", "quality_status",
            "quality_reasons", "earnings_days", "next_earnings_date",
            "rsi", "zscore20",
        ) if c in df.columns
    ]
    for row in df[rule_columns].to_dict("records"):
        ok, why = passes_filters(row, config, min_dollar_volume)  # type: ignore[arg-type]
        passes.append(ok)
        failures.append("; ".join(why))
        triggers.append(entry_trigger(row, config))  # type: ignore[arg-type]
    df["passes_filters"] = passes
    df["filter_failures"] = failures
    df["entry_trigger"] = triggers
    df["eligible"] = df["passes_filters"] & df["entry_trigger"]
    return df


def ranked_candidates(scored: pd.DataFrame) -> pd.DataFrame:
    """Eligible candidates, best score first (ticker breaks ties: deterministic)."""
    eligible = scored[scored["eligible"]].copy()
    eligible = eligible.sort_values(
        ["score", "ticker"], ascending=[False, True]
    ).reset_index(drop=True)
    eligible["rank"] = range(1, len(eligible) + 1)
    return eligible


def select_candidates(
    candidates: pd.DataFrame,
    config: StrategyConfig,
    *,
    slots: int,
    exclude_tickers: set[str] | None = None,
    sector_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Take top candidates under the sector cap, skipping held tickers."""
    if slots <= 0 or len(candidates) == 0:
        return candidates.iloc[0:0].copy()
    exclude = exclude_tickers or set()
    counts = dict(sector_counts or {})
    max_per_sector = max(1, math.floor(config.sector_cap * config.max_positions))

    picked: list[int] = []
    for idx, row in candidates.iterrows():
        if len(picked) >= slots:
            break
        if row["ticker"] in exclude:
            continue
        sector = str(row.get("sector", "Unknown"))
        if counts.get(sector, 0) >= max_per_sector:
            continue
        picked.append(idx)
        counts[sector] = counts.get(sector, 0) + 1
    return candidates.loc[picked].reset_index(drop=True)
