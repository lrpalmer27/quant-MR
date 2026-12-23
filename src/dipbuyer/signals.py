"""Per-stock indicator computation and signal snapshots.

A *signal snapshot* is one row per ticker on one date: every indicator
value, whether the filters/entry trigger passed, explanation strings a
non-quant friend can read, and risk flags. Snapshots are stored immutably
(see storage.py) so history is never rewritten.
"""

from __future__ import annotations

import pandas as pd

from dipbuyer import indicators as ind
from dipbuyer.config import StrategyConfig
from dipbuyer.data.provider import normalize_prices


def compute_indicator_frame(
    prices: pd.DataFrame,
    benchmark_prices: pd.DataFrame | None = None,
    rsi_period: int = 2,
) -> pd.DataFrame:
    """Add indicator columns to long-format prices, per ticker, causally.

    Indicators use adjusted close (splits/dividends) except IBS and ATR,
    which describe the traded range and use raw high/low/close.
    """
    prices = normalize_prices(prices)
    if len(prices) == 0:
        return prices

    bench_close: pd.Series | None = None
    if benchmark_prices is not None and len(benchmark_prices):
        bench = normalize_prices(benchmark_prices).sort_values("date")
        bench_close = bench.set_index("date")["adj_close"]

    frames: list[pd.DataFrame] = []
    for _ticker, group in prices.groupby("ticker", sort=True):
        g = group.sort_values("date").copy()
        adj, close, high, low, volume = (
            g["adj_close"], g["close"], g["high"], g["low"], g["volume"],
        )
        g["sma5"] = ind.sma(adj, 5)
        g["sma20"] = ind.sma(adj, 20)
        g["sma200"] = ind.sma(adj, 200)
        g["rsi"] = ind.rsi_wilder(adj, rsi_period)
        g["zscore20"] = ind.zscore_vs_sma(adj, 20)
        g["ibs"] = ind.ibs(high, low, close)
        g["atr14"] = ind.atr(high, low, close, 14)
        g["atr_pct"] = g["atr14"] / close.replace(0, pd.NA)
        g["momentum_6_1"] = ind.momentum_6_1(adj)
        g["ret5"] = ind.pct_return(adj, 5)
        g["volume_ratio"] = ind.volume_ratio(volume, 20)
        g["avg_dollar_volume"] = ind.avg_dollar_volume(close, volume, 20)
        g["realized_vol"] = ind.realized_volatility(adj, 20)
        g["down_streak"] = ind.consecutive_down_days(adj)
        g["above_sma200"] = adj > g["sma200"]
        g["dist_sma200"] = adj / g["sma200"] - 1.0
        if bench_close is not None:
            g["beta"] = ind.rolling_beta(
                adj.set_axis(g["date"]), bench_close, 252
            ).to_numpy()
        else:
            g["beta"] = float("nan")
        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def _fmt(value: float, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"


def explain_row(row: pd.Series, config: StrategyConfig) -> list[str]:
    """Human-readable reasons for a snapshot row."""
    reasons: list[str] = []
    rsi = row.get("rsi")
    if pd.notna(rsi):
        label = "extreme oversold" if rsi < 5 else "oversold" if rsi < 10 else "not oversold"
        reasons.append(f"RSI({config.rsi_period})={_fmt(rsi)} ({label})")
    z = row.get("zscore20")
    if pd.notna(z):
        reasons.append(f"z={_fmt(z, 2)} vs 20-day mean")
    if bool(row.get("above_sma200", False)):
        reasons.append("above 200-day SMA (long-term uptrend)")
    else:
        reasons.append("below 200-day SMA (long-term downtrend)")
    mom = row.get("momentum_6_1")
    if pd.notna(mom):
        reasons.append(f"6-1 momentum {_fmt(mom * 100)}%")
    vr = row.get("volume_ratio")
    if pd.notna(vr) and vr >= 1.5:
        reasons.append(f"volume {_fmt(vr)}x average (capitulation?)")
    ibs = row.get("ibs")
    if pd.notna(ibs) and ibs < 0.2:
        reasons.append(f"IBS={_fmt(ibs, 2)} (closed near the day's low)")
    streak = row.get("down_streak")
    if pd.notna(streak) and streak >= 3:
        reasons.append(f"{int(streak)} down closes in a row")
    return reasons


def risk_flags(row: pd.Series, atr_pct_top_decile: float | None = None) -> list[str]:
    flags: list[str] = []
    beta = row.get("beta")
    if pd.notna(beta) and beta > 1.5:
        flags.append(f"high beta ({_fmt(beta, 2)})")
    atr_pct = row.get("atr_pct")
    if (
        atr_pct_top_decile is not None
        and pd.notna(atr_pct)
        and atr_pct >= atr_pct_top_decile
    ):
        flags.append("ATR% in top decile of universe (very jumpy)")
    if not bool(row.get("above_sma200", False)):
        flags.append("below 200-day SMA")
    # Phase 2 data: honestly unknown, never fabricated.
    flags.append("earnings date unknown (Phase 2)")
    return flags


def snapshot_for_date(
    indicator_frame: pd.DataFrame,
    constituents: pd.DataFrame,
    config: StrategyConfig,
    min_dollar_volume: float,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """One day's scored, eligibility-marked snapshot for the whole universe.

    ``indicator_frame`` is the output of compute_indicator_frame. The latest
    row per ticker on or before ``as_of`` is used. Explanations and risk
    flags are attached here so CLI, dashboard, storage, and backtester all
    show identical reasoning.
    """
    from dipbuyer.scoring import mark_eligibility, score_snapshot

    if len(indicator_frame) == 0:
        return indicator_frame.copy()
    df = indicator_frame.copy()
    if as_of is not None:
        df = df[df["date"] <= pd.Timestamp(as_of)]
    if len(df) == 0:
        return df
    latest_idx = df.groupby("ticker")["date"].idxmax()
    snapshot = df.loc[latest_idx].copy()

    meta = constituents[["ticker", "name", "sector"]].drop_duplicates("ticker")
    snapshot = snapshot.merge(meta, on="ticker", how="left")
    snapshot["sector"] = snapshot["sector"].fillna("Unknown")
    snapshot["name"] = snapshot["name"].fillna(snapshot["ticker"])

    scored = mark_eligibility(
        score_snapshot(snapshot, config), config, min_dollar_volume
    )
    atr_top_decile = (
        float(scored["atr_pct"].astype(float).quantile(0.9))
        if scored["atr_pct"].notna().any()
        else None
    )
    scored["explanations"] = [
        "; ".join(explain_row(row, config)) for _, row in scored.iterrows()
    ]
    scored["risk_flags"] = [
        "; ".join(risk_flags(row, atr_top_decile)) for _, row in scored.iterrows()
    ]
    return scored.sort_values(["score", "ticker"], ascending=[False, True]).reset_index(
        drop=True
    )
