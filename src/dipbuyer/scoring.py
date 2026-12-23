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

import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.strategy import booster_count, entry_trigger, passes_filters

WEIGHTS = {"stretch": 0.40, "context": 0.30, "capitulation": 0.15, "low_risk": 0.15}


def percentile_rank(series: pd.Series, invert: bool = False) -> pd.Series:
    """Percentile rank in [0, 1]; NaNs get a neutral 0.5."""
    values = -series if invert else series
    ranked = values.rank(pct=True, method="average")
    return ranked.fillna(0.5)


def score_snapshot(snapshot: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Add score components + composite to one day's snapshot (all tickers).

    Ranks are computed across the whole universe that day, then eligibility
    (filters + entry trigger) is marked. Returns a copy.
    """
    df = snapshot.copy()
    if len(df) == 0:
        return df

    df["stretch_score"] = (
        percentile_rank(df["rsi"], invert=True)
        + percentile_rank(df["zscore20"], invert=True)
        + percentile_rank(df["ret5"], invert=True)
    ) / 3.0
    context_parts = [
        percentile_rank(df["momentum_6_1"]),
        percentile_rank(df["dist_sma200"]),
    ]
    if "quality_score" in df and df["quality_score"].notna().any():
        # Real quality component (Phase 2). percentile_rank fills unknown
        # with neutral 0.5, so missing fundamentals neither help nor hurt.
        context_parts.append(percentile_rank(df["quality_score"].astype(float)))
    df["context_score"] = sum(context_parts) / len(context_parts)
    df["booster_count"] = df.apply(booster_count, axis=1)
    if config.use_boosters_in_rank:
        df["capitulation_score"] = percentile_rank(df["booster_count"].astype(float))
    else:
        df["capitulation_score"] = 0.5  # neutral: boosters shown, not ranked on
    df["low_risk_score"] = (
        percentile_rank(df["realized_vol"], invert=True)
        + percentile_rank(df["atr_pct"].astype(float), invert=True)
        + percentile_rank(df["avg_dollar_volume"])
    ) / 3.0
    df["score"] = 100.0 * (
        WEIGHTS["stretch"] * df["stretch_score"]
        + WEIGHTS["context"] * df["context_score"]
        + WEIGHTS["capitulation"] * df["capitulation_score"]
        + WEIGHTS["low_risk"] * df["low_risk_score"]
    )
    return df


def mark_eligibility(
    scored: pd.DataFrame, config: StrategyConfig, min_dollar_volume: float
) -> pd.DataFrame:
    """Add passes_filters / entry_trigger / eligible / filter_failures columns."""
    df = scored.copy()
    passes, failures, triggers = [], [], []
    for _, row in df.iterrows():
        ok, why = passes_filters(row, config, min_dollar_volume)
        passes.append(ok)
        failures.append("; ".join(why))
        triggers.append(entry_trigger(row, config))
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
