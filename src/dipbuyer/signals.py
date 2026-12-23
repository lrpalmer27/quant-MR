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
    status = row.get("quality_status")
    if isinstance(status, str) and status:
        score = row.get("quality_score")
        score_text = f" {float(score):.2f}" if pd.notna(score) else ""
        reasons.append(f"quality {status}{score_text}")
    days = row.get("earnings_days")
    if pd.notna(days):
        reasons.append(
            f"earnings in {int(float(days))}d ({row.get('next_earnings_date')})"
        )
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
    if "in_universe" in row and not bool(row.get("in_universe")):
        flags.append("not an index member on this date")
    status = row.get("quality_status")
    if status == "fail":
        flags.append(f"quality filter failed: {row.get('quality_reasons') or ''}".strip())
    elif status == "unknown" or status is None:
        flags.append("quality unknown (no point-in-time fundamentals)")
    days = row.get("earnings_days")
    if pd.notna(days):
        if float(days) <= 5:
            flags.append(
                f"earnings in {int(float(days))}d ({row.get('next_earnings_date')})"
            )
    else:
        # Honestly unknown, never fabricated.
        flags.append("earnings date unknown")
    return flags


def snapshot_for_date(
    indicator_frame: pd.DataFrame,
    constituents: pd.DataFrame,
    config: StrategyConfig,
    min_dollar_volume: float,
    as_of: pd.Timestamp | None = None,
    *,
    fundamentals_provider=None,
    earnings_provider=None,
    light: bool = False,
) -> pd.DataFrame:
    """One day's scored, eligibility-marked snapshot for the whole universe.

    ``indicator_frame`` is the output of compute_indicator_frame. The latest
    row per ticker on or before ``as_of`` is used. Explanations and risk
    flags are attached here so CLI, dashboard, storage, and backtester all
    show identical reasoning.

    Phase 2: index membership is point-in-time (``in_universe`` marks
    tickers that were members on the decision date; non-members can still
    be *exited* if held, but never entered). Fundamentals/earnings come
    from the optional providers, queried as of the decision date so
    future-dated data cannot leak in; without providers both are
    honestly "unknown".

    ``light=True`` skips explanation/risk-flag strings (empty strings
    instead) for the backtester's daily loop, which never displays them.
    Scores, eligibility, and every numeric column are identical.
    """
    from dipbuyer.quality import assess_quality
    from dipbuyer.scoring import mark_eligibility, score_snapshot
    from dipbuyer.universe import member_tickers_on, normalize_constituents

    if len(indicator_frame) == 0:
        return indicator_frame.copy()
    df = indicator_frame
    if as_of is not None:
        df = df[df["date"] <= pd.Timestamp(as_of)]
    if len(df) == 0:
        return df.copy()
    latest_idx = df.groupby("ticker")["date"].idxmax()
    snapshot = df.loc[latest_idx].copy()
    decision_date = (
        pd.Timestamp(as_of).date() if as_of is not None
        else pd.Timestamp(snapshot["date"].max()).date()
    )

    constituents = normalize_constituents(constituents)
    members = member_tickers_on(constituents, decision_date)
    snapshot["in_universe"] = snapshot["ticker"].isin(members)

    meta = constituents.drop_duplicates("ticker").set_index("ticker")
    snapshot["sector"] = snapshot["ticker"].map(meta["sector"]).fillna("Unknown")
    snapshot["name"] = snapshot["ticker"].map(meta["name"]).fillna(snapshot["ticker"])

    quality_status, quality_score, quality_reasons, fundamentals_as_of = [], [], [], []
    next_earnings, earnings_days = [], []
    if fundamentals_provider is None and earnings_provider is None:
        # Fast path (daily backtest loop): everything honestly unknown.
        n = len(snapshot)
        quality_status = ["unknown"] * n
        quality_score = [float("nan")] * n
        quality_reasons = ["no point-in-time fundamentals on/before decision date"] * n
        fundamentals_as_of = [""] * n
        next_earnings = [""] * n
        earnings_days = [float("nan")] * n
    for ticker in snapshot["ticker"] if quality_status == [] else []:
        record = (
            fundamentals_provider.get_fundamentals(str(ticker), decision_date)
            if fundamentals_provider is not None else None
        )
        assessment = assess_quality(record, config)
        quality_status.append(assessment.status)
        quality_score.append(
            assessment.score if assessment.score is not None else float("nan")
        )
        quality_reasons.append("; ".join(assessment.reasons))
        fundamentals_as_of.append(record.as_of.isoformat() if record else "")
        earnings_date = (
            earnings_provider.next_earnings_date(str(ticker), decision_date)
            if earnings_provider is not None else None
        )
        next_earnings.append(earnings_date.isoformat() if earnings_date else "")
        earnings_days.append(
            float((earnings_date - decision_date).days)
            if earnings_date else float("nan")
        )
    snapshot["quality_status"] = quality_status
    snapshot["quality_score"] = quality_score
    snapshot["quality_reasons"] = quality_reasons
    snapshot["fundamentals_as_of"] = fundamentals_as_of
    snapshot["next_earnings_date"] = next_earnings
    snapshot["earnings_days"] = earnings_days

    scored = mark_eligibility(
        score_snapshot(snapshot, config), config, min_dollar_volume,
        reasons=not light,
    )
    atr_top_decile = (
        float(scored["atr_pct"].astype(float).quantile(0.9))
        if scored["atr_pct"].notna().any()
        else None
    )
    if light:
        scored["explanations"] = ""
        scored["risk_flags"] = ""
    else:
        records = scored.to_dict("records")
        scored["explanations"] = [
            "; ".join(explain_row(row, config)) for row in records  # type: ignore[arg-type]
        ]
        scored["risk_flags"] = [
            "; ".join(risk_flags(row, atr_top_decile)) for row in records  # type: ignore[arg-type]
        ]
    return scored.sort_values(["score", "ticker"], ascending=[False, True]).reset_index(
        drop=True
    )
