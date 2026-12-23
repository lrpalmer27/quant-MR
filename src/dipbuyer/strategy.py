"""Entry/exit rules for Dip Buyer variants.

Rules are deliberately plain functions over one snapshot row so anyone can
read exactly why a trade did or did not happen. Signals are evaluated at
today's close and filled at tomorrow's open (see backtest.py) — never at
the same close that generated the signal.
"""

from __future__ import annotations

import pandas as pd

from dipbuyer.config import StrategyConfig


def passes_filters(
    row: pd.Series, config: StrategyConfig, min_dollar_volume: float
) -> tuple[bool, list[str]]:
    """Universe filters. Returns (passed, reasons_it_failed)."""
    failures: list[str] = []
    close = row.get("close")
    if pd.isna(close) or close <= config.min_price:
        failures.append(f"price <= ${config.min_price:g}")
    adv = row.get("avg_dollar_volume")
    if pd.isna(adv) or adv < min_dollar_volume:
        failures.append("too illiquid (avg dollar volume below floor)")
    if pd.isna(row.get("sma200")):
        failures.append("not enough history for 200-day SMA")
    elif not bool(row.get("above_sma200", False)):
        failures.append("below 200-day SMA")
    if config.require_momentum:
        mom = row.get("momentum_6_1")
        if pd.isna(mom) or mom <= 0:
            failures.append("6-1 momentum not positive")
    if config.require_quality:
        # Phase 2: no fundamentals provider yet, so quality is unknown and
        # the filter cannot pass. Never fabricate a quality score.
        failures.append("quality unknown (Phase 2 data not wired)")
    return (len(failures) == 0, failures)


def entry_trigger(row: pd.Series, config: StrategyConfig) -> bool:
    """The oversold trigger: RSI extreme, plus z-score if the variant asks."""
    rsi = row.get("rsi")
    if pd.isna(rsi) or rsi >= config.rsi_entry:
        return False
    if config.require_zscore:
        z = row.get("zscore20")
        if pd.isna(z) or z >= config.zscore_entry:
            return False
    return True


def booster_count(row: pd.Series) -> int:
    """Capitulation boosters present: weak close, volume spike, down streak."""
    count = 0
    ibs = row.get("ibs")
    if pd.notna(ibs) and ibs < 0.2:
        count += 1
    vr = row.get("volume_ratio")
    if pd.notna(vr) and vr >= 1.5:
        count += 1
    streak = row.get("down_streak")
    if pd.notna(streak) and streak >= 3:
        count += 1
    return count


def exit_reason(
    row: pd.Series,
    config: StrategyConfig,
    *,
    entry_price: float,
    entry_atr: float,
    hold_days: int,
) -> str | None:
    """Why to exit at today's close, or None to keep holding.

    Order: disaster stop first (capital protection), then the variant's
    bounce exit, then the time stop. ``hold_days`` is trading days since
    the fill date.
    """
    close = row.get("close")
    if pd.notna(close) and config.disaster_stop_mode == "pct":
        if close <= entry_price * (1.0 - config.disaster_stop_pct):
            return "disaster_stop_pct"
    if pd.notna(close) and config.disaster_stop_mode == "atr":
        if pd.notna(entry_atr) and close <= entry_price - config.disaster_atr_mult * entry_atr:
            return "disaster_stop_atr"

    if config.exit_mode == "sma5":
        sma5 = row.get("sma5")
        adj = row.get("adj_close", close)
        if pd.notna(sma5) and pd.notna(adj) and adj > sma5:
            return "close_above_sma5"
    elif config.exit_mode == "rsi":
        rsi = row.get("rsi")
        if pd.notna(rsi) and rsi > config.rsi_exit:
            return "rsi_recovered"
    elif config.exit_mode == "fixed":
        if hold_days >= config.time_stop_days:
            return "fixed_hold_complete"

    if hold_days >= config.time_stop_days:
        return "time_stop"
    return None
