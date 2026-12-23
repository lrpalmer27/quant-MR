"""Pure indicator functions on pandas Series.

Implemented ourselves (numpy/pandas only, no TA-Lib) so installs stay simple
on Windows and every formula is transparent and unit-tested. All functions
are causal: the value at row t uses only data up to and including row t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window, min_periods=window).mean()


def rsi_wilder(close: pd.Series, period: int = 2) -> pd.Series:
    """Wilder's RSI. 100 when there are gains and no losses, 50 when flat."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0, 100.0)  # gains only
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)  # perfectly flat
    return rsi


def zscore_vs_sma(close: pd.Series, window: int = 20) -> pd.Series:
    """How many std devs the close sits from its own moving average.

    z = (close - SMA(window)) / rolling std of close over window.
    Bollinger %B is the same measurement in different clothing; use one.
    """
    mean = sma(close, window)
    std = close.rolling(window, min_periods=window).std(ddof=1)
    return (close - mean) / std.replace(0.0, np.nan)


def ibs(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Internal Bar Strength: where the close sits in the day's range, 0..1.

    0 = closed at the low (weak close, tends to bounce), 1 = closed at high.
    Flat days (high == low) return 0.5 (neutral) instead of dividing by zero.
    """
    span = high - low
    result = (close - low) / span.replace(0.0, np.nan)
    return result.fillna(0.5).clip(0.0, 1.0)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Average True Range, in price units."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def momentum_6_1(close: pd.Series, long_days: int = 126, skip_days: int = 21) -> pd.Series:
    """6-1 month momentum: return from ~6 months ago to ~1 month ago.

    The most recent month is skipped because very short-term returns tend to
    reverse (that reversal is exactly what this strategy trades).
    """
    return close.shift(skip_days) / close.shift(long_days) - 1.0


def pct_return(close: pd.Series, days: int) -> pd.Series:
    return close / close.shift(days) - 1.0


def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Today's volume vs its trailing average (excluding today)."""
    avg = volume.shift(1).rolling(window, min_periods=window).mean()
    return volume / avg.replace(0.0, np.nan)


def avg_dollar_volume(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """Trailing average dollar volume, the liquidity yardstick."""
    return (close * volume).rolling(window, min_periods=window).mean()


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Annualized realized volatility from daily log returns."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252)


def consecutive_down_days(close: pd.Series) -> pd.Series:
    """Length of the current streak of down closes (0 if today was up/flat)."""
    down = (close.diff() < 0).astype(int)
    streak = np.zeros(len(close), dtype=int)
    run = 0
    for i, is_down in enumerate(down.to_numpy()):
        run = run + 1 if is_down else 0
        streak[i] = run
    return pd.Series(streak, index=close.index)


def beta(stock_close: pd.Series, benchmark_close: pd.Series) -> float:
    """Single-number beta: sensitivity of the stock to the benchmark.

    Beta 1.5 means the stock tends to move ~1.5% when the market moves 1%.
    It is a risk dial for position sizing, not a quality score.
    """
    aligned = pd.concat(
        [stock_close.pct_change(), benchmark_close.pct_change()], axis=1, join="inner"
    ).dropna()
    if len(aligned) < 30:
        return float("nan")
    stock_ret, bench_ret = aligned.iloc[:, 0], aligned.iloc[:, 1]
    var = bench_ret.var(ddof=1)
    if pd.isna(var) or var < 1e-12:  # degenerate (e.g. synthetic constant returns)
        return float("nan")
    return float(stock_ret.cov(bench_ret) / var)


def rolling_beta(
    stock_close: pd.Series, benchmark_close: pd.Series, window: int = 252
) -> pd.Series:
    """Rolling beta aligned to the stock's index (benchmark reindexed to it)."""
    bench = benchmark_close.reindex(stock_close.index).ffill()
    stock_ret = stock_close.pct_change()
    bench_ret = bench.pct_change()
    cov = stock_ret.rolling(window, min_periods=60).cov(bench_ret)
    var = bench_ret.rolling(window, min_periods=60).var(ddof=1)
    return cov / var.where(var >= 1e-12, np.nan)
