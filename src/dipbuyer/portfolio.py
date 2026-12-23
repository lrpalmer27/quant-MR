"""Position sizing and market-regime scaling.

Equal-risk sizing: weight is proportional to 1 / ATR%, so a jumpy stock
gets a smaller position than a calm one and each position risks roughly
the same dollars. Weights are capped per position; unallocated weight
stays in cash. When the benchmark is below its 200-day SMA, total
exposure is scaled down (mean reversion bleeds in broad downtrends).
"""

from __future__ import annotations

import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.indicators import sma


def regime_exposure(benchmark_close: pd.Series, config: StrategyConfig) -> float:
    """1.0 normally; config.regime_exposure when benchmark < its 200-day SMA.

    With insufficient history the regime is unknown and exposure stays 1.0.
    """
    if not config.regime_scaling or benchmark_close is None or len(benchmark_close) == 0:
        return 1.0
    series = benchmark_close.dropna()
    if len(series) < 200:
        return 1.0
    last_close = float(series.iloc[-1])
    last_sma200 = float(sma(series, 200).iloc[-1])
    if pd.isna(last_sma200):
        return 1.0
    return config.regime_exposure if last_close < last_sma200 else 1.0


def allocate_weights(
    candidates: pd.DataFrame, total_weight: float, max_position_weight: float
) -> pd.Series:
    """Split ``total_weight`` across candidates ∝ 1/ATR%, capped per name.

    Iterative water-filling: names that hit the cap are fixed, the rest is
    redistributed. If every name is capped, the remainder stays in cash.
    Index matches ``candidates``; values are portfolio weights in [0, cap].
    """
    if len(candidates) == 0 or total_weight <= 0:
        # Zeros, not NaNs: a NaN weight slips past `weight <= 0` guards
        # downstream and poisons cash/equity.
        return pd.Series(0.0, index=candidates.index, dtype=float)

    atr_pct = candidates["atr_pct"].astype(float)
    # Missing/zero ATR% -> treat as median jumpiness rather than infinite size.
    fallback = atr_pct[atr_pct > 0].median()
    if pd.isna(fallback) or fallback <= 0:
        fallback = 0.02
    atr_pct = atr_pct.where(atr_pct > 0, fallback)
    raw = 1.0 / atr_pct

    weights = pd.Series(0.0, index=candidates.index)
    remaining = float(total_weight)
    active = list(candidates.index)
    while active and remaining > 1e-12:
        raw_sum = raw.loc[active].sum()
        proposed = raw.loc[active] / raw_sum * remaining
        capped = proposed[proposed > max_position_weight].index.tolist()
        if not capped:
            weights.loc[active] += proposed
            remaining = 0.0
            break
        for idx in capped:
            weights.loc[idx] += max_position_weight
            remaining -= max_position_weight
            active.remove(idx)
    return weights.clip(lower=0.0, upper=max_position_weight)


def target_weights(
    candidates: pd.DataFrame, config: StrategyConfig, exposure: float
) -> pd.Series:
    """Weights for a fresh batch: exposure scaled by how full the book is.

    5 candidates with max_positions=10 targets ~50% invested (before the
    regime dial), leaving the rest in cash for future signals.
    """
    if len(candidates) == 0:
        return pd.Series(dtype=float, index=candidates.index)
    fullness = min(1.0, len(candidates) / config.max_positions)
    return allocate_weights(
        candidates, exposure * fullness, config.max_position_weight
    )
