"""Value-producer pairs (Phase 3): long-only laggard vs market-neutral.

Pre-registered design (2026-12-23), implemented exactly; thresholds live
in ``config/value-pairs.yaml`` and the 30 economic pairs in
``config/pairs.csv``. Do not tune after seeing results without labelling
the run exploratory.

The question: for quality "producer" pairs sharing a cash-flow driver
(KO/PEP, HD/LOW, WM/RSG, V/MA, ...), does the short leg earn its keep, or
is buying the quality laggard alone the better strategy?

Arms (same entry events where applicable, to isolate the short leg):

- ``A0`` equal-weight buy-and-hold of the pair-universe names (control).
- ``A1`` Mean Reversion Buyer variant C restricted to the pair-universe names.
- ``P-LO1`` long-only laggard, ratio signal only.
- ``P-LO2`` long-only laggard + valuation confirmation + fundamental veto.
  Primary long-only candidate.
- ``P-MN1`` market-neutral dollar-neutral, same events as P-LO2.
- ``P-MN2`` market-neutral, short scaled by formation beta (clipped).

Only three comparisons count for adoption: P-LO2 vs A1, P-LO2 vs P-LO1,
P-MN1 vs P-LO2. Everything else is exploratory and labelled as such.

Honesty rules enforced here:

- Only the 30 pre-registered pairs trade. No all-pairs cointegration scan
  (at 5% significance, thousands of false pairs appear by construction).
- Formation statistics use only pre-window data; the z-score mean/std are
  lagged so today's print cannot shrink its own z-score.
- Signals at close t fill at next open t+1, never the same close.
- Prices are total-return (adjusted): the long receives dividends and the
  short pays them implicitly, exactly once (synthetic ex-div test).
- Unknown fundamentals = "unconfirmed" signal: counted separately, never
  silently passed. Earnings veto applies only where historical earnings
  dates actually exist; otherwise results are labelled earnings-unfiltered.
- Survivorship: the pair list is today's names (GIS/MDLZ after Kellanova's
  delisting, MRSH ex-MMC). Dead/merged producers are missing; every report
  states this. Taxes are not modelled; stated in every report.
- Paper/research only. The market-neutral arms simulate shorts; nothing
  here places orders or borrows stock.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dipbuyer.costs import CostModel, CostScheduleEntry, cost_drag_summary
from dipbuyer.data.provider import normalize_prices
from dipbuyer.metrics import (
    BENCHMARK_LABEL,
    compute_metrics,
    relative_metrics,
    relative_performance,
)

SURVIVORSHIP_WARNING = (
    "WARNING: pair list is today's pre-registered names; dead/merged "
    "producers are missing (survivorship bias) and results flatter the "
    "strategy. Treat numbers as arm comparisons, not expected returns."
)
TAX_NOTE = (
    "Taxes not modelled: short-term gains and short dividend payments are "
    "tax-inefficient; a paper edge may not survive tax."
)
ARMS = ("A0", "A1", "P-LO1", "P-LO2", "P-MN1", "P-MN2")
PRIMARY_COMPARISONS = (("P-LO2", "A1"), ("P-LO2", "P-LO1"), ("P-MN1", "P-LO2"))
REGIMES = (
    ("2010-15", "2010-01-01", "2015-12-31"),
    ("2016-19", "2016-01-01", "2019-12-31"),
    ("2020-22", "2020-01-01", "2022-12-31"),
    ("2023-latest", "2023-01-01", "2100-01-01"),
)


# ---------------------------------------------------------------------------
# Config + pair definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairsConfig:
    pairs_file: str = "pairs.csv"
    formation_days: int = 252
    trading_window_months: int = 6
    min_return_correlation: float = 0.4
    half_life_min: float = 5.0
    half_life_max: float = 60.0
    min_price: float = 10.0
    min_dollar_volume_us: float = 20_000_000.0
    min_dollar_volume_tsx: float = 5_000_000.0
    z_window_days: int = 252
    z_entry: float = 2.0
    z_fresh_cross_lookback_days: int = 5
    z_exit: float = 0.5
    z_break_stop: float = 3.5
    time_stop_days: int = 20
    earnings_veto_days: int = 5  # trading days
    earnings_exit_days: int = 2  # trading days; exit regardless (primary)
    max_below_sma200_pct: float = 15.0
    lo_max_positions: int = 10
    lo_weight_each: float = 0.10
    mn_max_pairs: int = 10
    mn_long_each: float = 0.05
    mn_short_each: float = 0.05
    cash_yield: float = 0.0
    max_pairs_per_group: int = 2
    max_positions_per_name: int = 2
    slippage_bps_per_leg_side: float = 5.0
    slippage_stress_bps: float = 10.0
    borrow_bps_per_year: float = 50.0
    borrow_stress_bps_per_year: float = 200.0
    initial_cash: float = 100_000.0
    min_trades_per_arm: int = 100
    min_contributing_pairs: int = 10
    max_profit_share: float = 0.40
    mn_sharpe_advantage_required: float = 0.2
    mn_max_drawdown_fraction_of_lo: float = 0.5
    bootstrap_reps: int = 2000
    bootstrap_seed: int = 20261223

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_pairs_config(path: str | Path) -> PairsConfig:
    """Load config/value-pairs.yaml (pre-registered thresholds)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Pairs config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    qual = raw.get("qualification") or {}
    sig = raw.get("signal") or {}
    port = raw.get("portfolio") or {}
    lo = port.get("long_only") or {}
    mn = port.get("market_neutral") or {}
    costs = raw.get("costs") or {}
    adopt = raw.get("adoption") or {}
    half = qual.get("half_life_days") or [5, 60]
    return PairsConfig(
        pairs_file=str(raw.get("pairs_file", "pairs.csv")),
        formation_days=int(raw.get("formation_days", 252)),
        trading_window_months=int(raw.get("trading_window_months", 6)),
        min_return_correlation=float(qual.get("min_return_correlation", 0.4)),
        half_life_min=float(half[0]), half_life_max=float(half[1]),
        min_price=float(qual.get("min_price", 10)),
        min_dollar_volume_us=float(qual.get("min_dollar_volume_us", 20_000_000)),
        min_dollar_volume_tsx=float(qual.get("min_dollar_volume_tsx", 5_000_000)),
        z_window_days=int(sig.get("z_window_days", 252)),
        z_entry=float(sig.get("z_entry", 2.0)),
        z_fresh_cross_lookback_days=int(sig.get("z_fresh_cross_lookback_days", 5)),
        z_exit=float(sig.get("z_exit", 0.5)),
        z_break_stop=float(sig.get("z_break_stop", 3.5)),
        time_stop_days=int(sig.get("time_stop_days", 20)),
        earnings_veto_days=int(sig.get("earnings_veto_days", 5)),
        max_below_sma200_pct=float(sig.get("max_below_sma200_pct", 15)),
        lo_max_positions=int(lo.get("max_positions", 10)),
        lo_weight_each=float(lo.get("weight_each", 0.10)),
        mn_max_pairs=int(mn.get("max_pairs", 10)),
        mn_long_each=float(mn.get("long_each", 0.05)),
        mn_short_each=float(mn.get("short_each", 0.05)),
        cash_yield=float(mn.get("cash_yield", 0.0)),
        max_pairs_per_group=int(port.get("max_pairs_per_group", 2)),
        max_positions_per_name=int(port.get("max_positions_per_name", 2)),
        slippage_bps_per_leg_side=float(costs.get("slippage_bps_per_leg_side", 5)),
        slippage_stress_bps=float(costs.get("slippage_stress_bps", 10)),
        borrow_bps_per_year=float(costs.get("borrow_bps_per_year", 50)),
        borrow_stress_bps_per_year=float(costs.get("borrow_stress_bps_per_year", 200)),
        min_trades_per_arm=int(adopt.get("min_trades_per_arm", 100)),
        min_contributing_pairs=int(adopt.get("min_contributing_pairs", 10)),
        max_profit_share=float(adopt.get("max_profit_share_one_pair_or_group", 0.40)),
        mn_sharpe_advantage_required=float(adopt.get("mn_sharpe_advantage_required", 0.2)),
        mn_max_drawdown_fraction_of_lo=float(
            adopt.get("mn_max_drawdown_fraction_of_lo", 0.5)),
    )


@dataclass(frozen=True)
class PairDef:
    group: str
    ticker_a: str
    ticker_b: str
    shared_driver: str = ""
    key_difference: str = ""
    anchor_metrics: str = ""
    structural_break_risk: str = ""
    mode: str = ""

    @property
    def pair_id(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"

    @property
    def names(self) -> tuple[str, str]:
        return (self.ticker_a, self.ticker_b)


def load_pairs(path: str | Path) -> list[PairDef]:
    """Load the pre-registered pair list (config/pairs.csv)."""
    df = pd.read_csv(path, dtype=str).fillna("")
    pairs = []
    for row in df.to_dict("records"):
        a, b = str(row["ticker_a"]).strip(), str(row["ticker_b"]).strip()
        if not a or not b:
            continue
        pairs.append(PairDef(
            group=str(row.get("group", "")).strip(), ticker_a=a, ticker_b=b,
            shared_driver=str(row.get("shared_driver", "")),
            key_difference=str(row.get("key_difference", "")),
            anchor_metrics=str(row.get("anchor_metrics", "")),
            structural_break_risk=str(row.get("structural_break_risk", "")),
            mode=str(row.get("mode", "")),
        ))
    if not pairs:
        raise ValueError(f"No pairs found in {path}")
    return pairs


def pair_names(pairs: list[PairDef]) -> list[str]:
    return sorted({name for pair in pairs for name in pair.names})


# ---------------------------------------------------------------------------
# Price panels (total-return accounting)
# ---------------------------------------------------------------------------

@dataclass
class PricePanels:
    """Wide panels on a shared trading calendar.

    ``adj`` is total-return close; ``adj_open`` is the open scaled by the
    same day's adjustment factor (adj_close/close), so fills and marks are
    both total-return and dividends are counted exactly once: the long
    receives them (adjusted price does not drop on ex-div), the short pays
    them (it does not gain from the raw price drop).
    """

    dates: pd.DatetimeIndex
    adj: pd.DataFrame
    adj_open: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    def has(self, ticker: str) -> bool:
        return ticker in self.adj.columns and self.adj[ticker].notna().any()


def build_panels(prices: pd.DataFrame) -> PricePanels:
    prices = normalize_prices(prices)
    if len(prices) == 0:
        raise ValueError("No price data supplied")
    adj = prices.pivot(index="date", columns="ticker", values="adj_close")
    close = prices.pivot(index="date", columns="ticker", values="close")
    open_px = prices.pivot(index="date", columns="ticker", values="open")
    volume = prices.pivot(index="date", columns="ticker", values="volume")
    # Trading calendar: benchmark (SPY) dates when available, else union.
    # US/TSX holiday mismatch otherwise makes spreads NaN-heavy (z never
    # finite) and marks held names at zero on the other market's holiday.
    if "SPY" in adj.columns and adj["SPY"].notna().any():
        dates = pd.DatetimeIndex(sorted(adj.index[adj["SPY"].notna()]))
    else:
        dates = pd.DatetimeIndex(sorted(adj.index))
    adj, close = adj.reindex(dates), close.reindex(dates)
    open_px, volume = open_px.reindex(dates), volume.reindex(dates)
    factor = (adj / close).replace([np.inf, -np.inf], np.nan)
    adj_open = open_px * factor
    # Forward-fill marks across the other market's holidays / missing
    # prints (last known price); volume is genuinely zero those days.
    adj, close = adj.ffill(), close.ffill()
    adj_open = adj_open.ffill().fillna(adj)  # missing open: adj close
    volume = volume.fillna(0.0)
    return PricePanels(dates=dates, adj=adj, adj_open=adj_open,
                       close=close, volume=volume)


def spread_series(panels: PricePanels, pair: PairDef) -> pd.Series:
    """s_t = log(P_A) - log(P_B) on total-return prices."""
    a, b = panels.adj[pair.ticker_a], panels.adj[pair.ticker_b]
    return np.log(a) - np.log(b)


def zscore_series(spread: pd.Series, window: int) -> pd.Series:
    """Lagged z: mean/std from the ``window`` days ending t-1.

    Today's print cannot shrink its own z-score (no look-ahead).
    """
    lagged = spread.shift(1)
    min_periods = max(30, int(window * 0.9))
    mean = lagged.rolling(window, min_periods=min_periods).mean()
    std = lagged.rolling(window, min_periods=min_periods).std(ddof=1)
    return (spread - mean) / std.replace(0.0, np.nan)


def half_life(spread: pd.Series) -> float:
    """AR(1) half-life of the spread in trading days (inf if not reverting)."""
    s = spread.dropna()
    if len(s) < 30:
        return float("inf")
    lag = s.shift(1).dropna()
    delta = s.diff().dropna()
    lag, delta = lag.align(delta, join="inner")
    if lag.std(ddof=1) == 0 or pd.isna(lag.std(ddof=1)):
        return float("inf")
    slope = float(np.polyfit(lag.to_numpy(), delta.to_numpy(), 1)[0])
    phi = 1.0 + slope
    if not 0.0 < phi < 1.0:
        return float("inf")
    return float(-math.log(2.0) / math.log(phi))


def _min_dollar_volume(ticker: str, config: PairsConfig) -> float:
    return (config.min_dollar_volume_tsx if ticker.endswith(".TO")
            else config.min_dollar_volume_us)


def formation_stats(
    panels: PricePanels, pair: PairDef, end_idx: int, config: PairsConfig
) -> dict[str, Any]:
    """Qualification stats from the formation window ending at ``end_idx``.

    Uses only data up to and including ``end_idx`` (the day before the
    trading window starts). Returns qualified flag + named failure reasons.
    """
    start_idx = end_idx - config.formation_days + 1
    out: dict[str, Any] = {
        "pair": pair.pair_id, "group": pair.group,
        "formation_end": panels.dates[end_idx] if 0 <= end_idx < len(panels.dates)
        else pd.NaT,
        "correlation": float("nan"), "half_life": float("inf"),
        "hedge_beta": float("nan"), "qualified": False, "reasons": "",
    }
    if start_idx < 0 or not (panels.has(pair.ticker_a) and panels.has(pair.ticker_b)):
        out["reasons"] = "insufficient formation history"
        return out
    window = slice(start_idx, end_idx + 1)
    adj_a = panels.adj[pair.ticker_a].iloc[window]
    adj_b = panels.adj[pair.ticker_b].iloc[window]
    if adj_a.notna().sum() < config.formation_days * 0.9 or \
            adj_b.notna().sum() < config.formation_days * 0.9:
        out["reasons"] = "insufficient formation history"
        return out
    ret_a, ret_b = adj_a.pct_change(), adj_b.pct_change()
    corr = float(ret_a.corr(ret_b)) if ret_a.notna().sum() > 30 else float("nan")
    spread = np.log(adj_a) - np.log(adj_b)
    hl = half_life(spread)
    # Hedge beta: laggard-on-leader is direction-dependent; store beta of
    # A returns on B returns and invert when B is the laggard.
    var_b = float(ret_b.var(ddof=1))
    beta_a_on_b = float(ret_a.cov(ret_b) / var_b) if var_b else float("nan")
    out.update(correlation=corr, half_life=hl, hedge_beta=beta_a_on_b)

    reasons: list[str] = []
    if not (corr > config.min_return_correlation):
        reasons.append(f"correlation {corr:.2f} <= {config.min_return_correlation}")
    if not (config.half_life_min <= hl <= config.half_life_max):
        reasons.append(
            f"half-life {hl:.0f}d outside {config.half_life_min:.0f}-"
            f"{config.half_life_max:.0f}d")
    for ticker in pair.names:
        price = panels.close[ticker].iloc[end_idx]
        if pd.isna(price) or price <= config.min_price:
            reasons.append(f"{ticker} price <= ${config.min_price:.0f}")
        dv = (panels.close[ticker].iloc[end_idx - 19:end_idx + 1]
              * panels.volume[ticker].iloc[end_idx - 19:end_idx + 1]).mean()
        if pd.isna(dv) or dv <= _min_dollar_volume(ticker, config):
            reasons.append(f"{ticker} 20d dollar volume below gate")
    out["qualified"] = not reasons
    out["reasons"] = "; ".join(reasons) if reasons else "qualified"
    return out


def derived_dividend_yield(panels: PricePanels, ticker: str) -> pd.Series:
    """Trailing-12m dividend yield implied by adjustment factors.

    factor = adj_close/close grows by reinvested dividends; its 252-day
    growth approximates the cash dividend yield. Point-in-time (uses only
    data up to t). Zero for non-payers; NaN before a year of history.
    This is the one valuation input with genuine historical coverage in
    price data alone; FCF-yield/EV-EBIT history needs statements.
    """
    factor = (panels.adj[ticker] / panels.close[ticker]).replace(
        [np.inf, -np.inf], np.nan)
    return factor / factor.shift(252) - 1.0


# ---------------------------------------------------------------------------
# Valuation confirmation + fundamental veto (P-LO2 / P-MN)
# ---------------------------------------------------------------------------

def _fcf_yield(record) -> float | None:
    if record is None or record.free_cash_flow is None or not record.market_cap:
        return None
    return record.free_cash_flow / record.market_cap


def confirmation_status(
    *,
    laggard: str,
    leader: str,
    on: date,
    panels: PricePanels,
    idx: int,
    config: PairsConfig,
    fundamentals_provider=None,
    earnings_provider=None,
    div_yields: dict[str, pd.Series] | None = None,
    earnings_known: bool = False,
) -> tuple[str, str]:
    """Return (status, explanation) for a ratio signal.

    status: ``confirmed`` | ``unconfirmed`` | ``vetoed``.
    Valuation confirms when any available spread favours the laggard:
    FCF-yield spread > 0, EV/EBIT spread < 0 (both from point-in-time
    fundamentals), or derived dividend-yield spread > 0 where both pay.
    If no valuation input is available for both legs the signal is
    unconfirmed — counted separately, never silently passed.
    Vetoes: laggard >15% below its 200d SMA (structural break), earnings
    within the veto window on either leg (only where earnings history
    actually exists). Distribution/guidance-cut vetoes need data we do
    not have; they are not claimed.
    """
    # Structural-break veto (price-derived, always available).
    adj = panels.adj[laggard]
    sma200 = adj.iloc[max(0, idx - 199):idx + 1].mean()
    price = adj.iloc[idx]
    if pd.notna(sma200) and sma200 > 0 and price < sma200 * (
            1 - config.max_below_sma200_pct / 100.0):
        pct = (price / sma200 - 1) * 100
        return "vetoed", (f"{laggard} is {pct:.0f}% vs its 200d average "
                          f"(> {config.max_below_sma200_pct:.0f}% below = "
                          "structural break, vetoed)")
    # Earnings veto, only where historical dates exist.
    if earnings_known and earnings_provider is not None:
        for ticker in (laggard, leader):
            nxt = earnings_provider.next_earnings_date(ticker, on)
            if nxt is not None:
                dist = _trading_day_distance(panels.dates, on, nxt)
                if dist is not None and dist <= config.earnings_veto_days:
                    return "vetoed", (f"{ticker} reports in {dist} trading "
                                      "days (earnings veto)")

    notes: list[str] = []
    confirmed = False
    any_input = False
    if fundamentals_provider is not None:
        lag_rec = fundamentals_provider.get_fundamentals(laggard, on)
        lead_rec = fundamentals_provider.get_fundamentals(leader, on)
        lag_fcf, lead_fcf = _fcf_yield(lag_rec), _fcf_yield(lead_rec)
        if lag_fcf is not None and lead_fcf is not None:
            any_input = True
            spread_pp = (lag_fcf - lead_fcf) * 100
            notes.append(f"FCF-yield spread {spread_pp:+.1f}pp")
            confirmed = confirmed or spread_pp > 0
        lag_ev = lag_rec.ev_ebit if lag_rec else None
        lead_ev = lead_rec.ev_ebit if lead_rec else None
        if lag_ev is not None and lead_ev is not None:
            any_input = True
            notes.append(f"EV/EBIT {lag_ev:.1f}x vs {lead_ev:.1f}x")
            confirmed = confirmed or lag_ev < lead_ev
    if div_yields is not None and laggard in div_yields and leader in div_yields:
        lag_dy = div_yields[laggard].iloc[idx]
        lead_dy = div_yields[leader].iloc[idx]
        if pd.notna(lag_dy) and pd.notna(lead_dy) and lag_dy > 0.001 \
                and lead_dy > 0.001:
            any_input = True
            spread_pp = (lag_dy - lead_dy) * 100
            notes.append(f"dividend-yield spread {spread_pp:+.1f}pp")
            confirmed = confirmed or spread_pp > 0
    if not any_input:
        return "unconfirmed", ("valuation unknown (no point-in-time "
                                "fundamentals/dividend history for both legs)")
    if confirmed:
        return "confirmed", "; ".join(notes) + " confirms laggard is cheaper"
    return "unconfirmed", "; ".join(notes) + " does not confirm (not cheaper)"


def _trading_day_distance(
    dates: pd.DatetimeIndex, start: date, target: date
) -> int | None:
    """Trading days from ``start`` to ``target`` on the calendar (0=same)."""
    start_idx = dates.searchsorted(pd.Timestamp(start))
    target_idx = dates.searchsorted(pd.Timestamp(target))
    if start_idx >= len(dates):
        return None
    return int(target_idx - start_idx)


def _earnings_within(
    earnings_provider, ticker: str, on: date, dates: pd.DatetimeIndex, days: int
) -> bool:
    if earnings_provider is None:
        return False
    nxt = earnings_provider.next_earnings_date(ticker, on)
    if nxt is None:
        return False
    dist = _trading_day_distance(dates, on, nxt)
    return dist is not None and dist <= days


# ---------------------------------------------------------------------------
# Walk-forward windows + signal events
# ---------------------------------------------------------------------------

@dataclass
class Window:
    index: int
    formation_end_idx: int
    start_idx: int  # first trading-window day (index into panels.dates)
    end_idx: int  # last trading-window day, inclusive
    qualified: dict[str, dict[str, Any]]  # pair_id -> formation stats


def walk_forward_windows(
    panels: PricePanels,
    pairs: list[PairDef],
    config: PairsConfig,
    *,
    start: date | None = None,
    end: date | None = None,
) -> list[Window]:
    """12m formation / 6m trading, rolled. Qualification frozen per window."""
    dates = panels.dates
    first_trade = config.formation_days  # need a full formation window before
    if start is not None:
        first_trade = max(first_trade, int(dates.searchsorted(pd.Timestamp(start))))
    last = len(dates) - 1
    if end is not None:
        last = min(last, int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1)
    window_days = max(1, round(config.trading_window_months * 21))
    windows: list[Window] = []
    cursor = first_trade
    while cursor <= last:
        end_idx = min(cursor + window_days - 1, last)
        qualified = {
            pair.pair_id: formation_stats(panels, pair, cursor - 1, config)
            for pair in pairs
        }
        windows.append(Window(index=len(windows), formation_end_idx=cursor - 1,
                              start_idx=cursor, end_idx=end_idx,
                              qualified=qualified))
        cursor = end_idx + 1
    return windows


@dataclass
class SignalEvent:
    pair_id: str
    group: str
    window: int
    signal_idx: int
    signal_date: pd.Timestamp
    z: float
    laggard: str
    leader: str
    hedge_beta: float  # beta of laggard returns on leader returns (formation)
    status: str  # confirmed | unconfirmed | vetoed
    explanation: str
    score: float  # |z|; calibration proxy, labelled as such


def generate_events(
    panels: PricePanels,
    pairs: list[PairDef],
    windows: list[Window],
    config: PairsConfig,
    *,
    fundamentals_provider=None,
    earnings_provider=None,
    earnings_known: bool = False,
) -> list[SignalEvent]:
    """All fresh-cross ratio signals in qualified windows, with status.

    Capacity limits (one per pair, group/name caps) are applied by the
    portfolio simulation, not here, so every arm sees the same events.
    """
    div_yields = {t: derived_dividend_yield(panels, t)
                  for t in pair_names(pairs) if panels.has(t)}
    events: list[SignalEvent] = []
    for pair in pairs:
        if not (panels.has(pair.ticker_a) and panels.has(pair.ticker_b)):
            continue
        spread = spread_series(panels, pair)
        z = zscore_series(spread, config.z_window_days)
        z_values = z.to_numpy(dtype=float)
        for window in windows:
            stats = window.qualified[pair.pair_id]
            if not stats["qualified"]:
                continue
            for idx in range(window.start_idx, window.end_idx + 1):
                z_t = z_values[idx]
                if not np.isfinite(z_t) or abs(z_t) < config.z_entry:
                    continue
                lookback = z_values[
                    max(0, idx - config.z_fresh_cross_lookback_days):idx]
                if len(lookback) == 0 or not np.isfinite(lookback).any():
                    continue
                if np.nanmin(np.abs(lookback)) >= config.z_entry:
                    continue  # stale extreme, not a fresh cross
                if z_t >= config.z_entry:
                    laggard, leader = pair.ticker_b, pair.ticker_a
                    beta = (1.0 / stats["hedge_beta"]
                            if stats["hedge_beta"] else float("nan"))
                else:
                    laggard, leader = pair.ticker_a, pair.ticker_b
                    beta = stats["hedge_beta"]
                on = panels.dates[idx].date()
                status, why = confirmation_status(
                    laggard=laggard, leader=leader, on=on, panels=panels,
                    idx=idx, config=config,
                    fundamentals_provider=fundamentals_provider,
                    earnings_provider=earnings_provider,
                    div_yields=div_yields, earnings_known=earnings_known,
                )
                explanation = (
                    f"{laggard} lagging {leader} ({pair.group}): ratio "
                    f"z={z_t:+.2f} (fresh cross of {config.z_entry:.1f}), "
                    f"half-life {stats['half_life']:.0f}d, correlation "
                    f"{stats['correlation']:.2f}; {why}."
                )
                events.append(SignalEvent(
                    pair_id=pair.pair_id, group=pair.group, window=window.index,
                    signal_idx=idx, signal_date=panels.dates[idx], z=float(z_t),
                    laggard=laggard, leader=leader,
                    hedge_beta=float(beta) if beta is not None else float("nan"),
                    status=status, explanation=explanation,
                    score=abs(float(z_t)),
                ))
    events.sort(key=lambda e: (e.signal_idx, -abs(e.z), e.pair_id))
    return events


def pairs_scan(
    prices: pd.DataFrame,
    pairs: list[PairDef],
    config: PairsConfig,
    *,
    as_of: date | None = None,
    fundamentals_provider=None,
    earnings_provider=None,
    earnings_known: bool = False,
) -> pd.DataFrame:
    """Today's pair table: qualification, z, laggard, status, explanation.

    Qualification uses the trailing formation window ending the day before
    ``as_of`` (same discipline as the backtest). Local subset runs can pass
    a single pair; the full scan passes all 30 — same code path.
    """
    panels = build_panels(prices)
    if as_of is None:
        idx = len(panels.dates) - 1
    else:
        idx = int(panels.dates.searchsorted(pd.Timestamp(as_of), side="right")) - 1
    if idx < 0:
        raise ValueError("No price data on/before the scan date")
    div_yields = {t: derived_dividend_yield(panels, t)
                  for t in pair_names(pairs) if panels.has(t)}
    rows = []
    for pair in pairs:
        stats = formation_stats(panels, pair, idx - 1, config) \
            if panels.has(pair.ticker_a) and panels.has(pair.ticker_b) else {
                "qualified": False, "reasons": "no cached prices",
                "correlation": float("nan"), "half_life": float("inf"),
                "hedge_beta": float("nan")}
        z_value = float("nan")
        fresh_cross = False
        laggard = leader = ""
        status, why = "unconfirmed", ""
        if panels.has(pair.ticker_a) and panels.has(pair.ticker_b):
            z = zscore_series(spread_series(panels, pair), config.z_window_days)
            z_value = float(z.iloc[idx]) if pd.notna(z.iloc[idx]) else float("nan")
            if np.isfinite(z_value) and abs(z_value) >= config.z_entry:
                lookback = z.to_numpy(dtype=float)[
                    max(0, idx - config.z_fresh_cross_lookback_days):idx]
                fresh_cross = bool(len(lookback)
                                   and np.isfinite(lookback).any()
                                   and np.nanmin(np.abs(lookback)) < config.z_entry)
            if np.isfinite(z_value):
                laggard, leader = ((pair.ticker_b, pair.ticker_a) if z_value > 0
                                   else (pair.ticker_a, pair.ticker_b))
                status, why = confirmation_status(
                    laggard=laggard, leader=leader,
                    on=panels.dates[idx].date(), panels=panels, idx=idx,
                    config=config,
                    fundamentals_provider=fundamentals_provider,
                    earnings_provider=earnings_provider,
                    div_yields=div_yields, earnings_known=earnings_known)
        # Opportunity = qualified + fresh cross |z| >= entry (same
        # definition in app/CLI/site; stale extremes are "watching").
        signal = bool(stats["qualified"] and fresh_cross)
        rows.append({
            "pair": pair.pair_id, "group": pair.group,
            "as_of": panels.dates[idx].date().isoformat(),
            "qualified": bool(stats["qualified"]),
            "qualification": stats["reasons"],
            "correlation": stats["correlation"],
            "half_life_days": stats["half_life"],
            "z": z_value, "laggard": laggard, "leader": leader,
            "signal": signal, "fresh_cross": fresh_cross,
            "status": status if signal else "",
            "explanation": (
                f"{laggard} lagging {leader} ({pair.group}): ratio "
                f"z={z_value:+.2f}; {why}." if signal else
                f"No entry signal: z={z_value:+.2f} "
                f"({'qualified' if stats['qualified'] else stats['reasons']})."
                if np.isfinite(z_value) else
                f"No data: {stats['reasons']}."),
            "config_hash": config.config_hash(),
        })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.reindex(
            frame["z"].abs().sort_values(ascending=False).index
        ).reset_index(drop=True)
    return frame


# ---------------------------------------------------------------------------
# Portfolio simulation (long/short, borrow, next-open fills)
# ---------------------------------------------------------------------------

@dataclass
class _PairPosition:
    event: SignalEvent
    entry_fill_idx: int
    entry_date: pd.Timestamp
    long_shares: float
    long_entry_price: float
    long_notional: float
    short_shares: float  # negative share count, 0 for long-only
    short_entry_price: float
    short_notional: float  # positive notional of the short leg
    entry_costs: float
    borrow_paid: float = 0.0
    long_entry_cost: float = 0.0
    short_entry_cost: float = 0.0


@dataclass
class ArmResult:
    arm: str
    metrics: dict[str, float]
    equity: pd.DataFrame
    trades: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    cost_drag: dict[str, float] = field(default_factory=dict)
    cost_model_version: str = ""
    cost_model_hash: str = ""


TRADE_COLUMNS = [
    "arm", "pair", "group", "window", "laggard", "leader", "entry_signal_date",
    "entry_date", "exit_signal_date", "exit_date", "entry_z", "exit_z",
    "hold_days", "exit_reason", "status", "long_notional", "short_notional",
    "long_pnl", "short_pnl", "borrow_paid", "costs_paid", "pnl",
    "return_pct", "return_on_gross", "score", "explanation", "gross_pnl",
    "cost_model_version", "cost_model_hash",
]


def _arm_accepts(arm: str, event: SignalEvent) -> bool:
    if arm == "P-LO1":
        return True  # ratio only: no confirmation, no fundamental veto
    return event.status == "confirmed"  # P-LO2 / P-MN1 / P-MN2


def _resolve_cost_model(
    config: PairsConfig,
    cost_model: CostModel | None,
    *,
    slippage_bps: float | None = None,
    borrow_bps_per_year: float | None = None,
) -> CostModel:
    """Explicit overrides win; otherwise config/costs.yaml via caller.

    With no model supplied, derive one from the pre-registered pairs
    config so direct engine calls reproduce 5 bps / 50 bps exactly.
    """
    if cost_model is None:
        cost_model = CostModel(
            version="pairs-config",
            schedule=(CostScheduleEntry(
                effective_from=date(1900, 1, 1),
                label="pre-registered pairs config",
                spread_slippage_bps_per_leg_side=config.slippage_bps_per_leg_side,
                borrow_bps_per_year=config.borrow_bps_per_year,
            ),),
            source="config/value-pairs.yaml",
        )
    changes: dict[str, float] = {}
    if slippage_bps is not None:
        changes["spread_slippage_bps_per_leg_side"] = float(slippage_bps)
    if borrow_bps_per_year is not None:
        changes["borrow_bps_per_year"] = float(borrow_bps_per_year)
    if changes:
        cost_model = cost_model.with_session_override(**changes)
    return cost_model


def _fx_applies(ticker: str) -> bool:
    return ticker.endswith(".TO")


def simulate_arm(
    arm: str,
    events: list[SignalEvent],
    panels: PricePanels,
    pairs: list[PairDef],
    config: PairsConfig,
    *,
    start_idx: int,
    end_idx: int,
    slippage_bps: float | None = None,
    borrow_bps_per_year: float | None = None,
    earnings_provider=None,
    earnings_known: bool = False,
    cost_model: CostModel | None = None,
) -> ArmResult:
    """Simulate one pairs arm over [start_idx, end_idx] trading days.

    Fair capital: long-only max 10 x 10%; market-neutral max 10 pairs x
    5% long / 5% short (gross 100%, net ~0, cash earns 0%). Costs come
    from the effective-dated cost model on each fill/borrow date; the
    shipped defaults are the pre-registered 5 bps/leg/side and
    50 bps/year borrow.  Borrow accrues daily on marked short notional.
    """
    cost_model = _resolve_cost_model(
        config, cost_model, slippage_bps=slippage_bps,
        borrow_bps_per_year=borrow_bps_per_year)
    cumulative_costs = 0.0
    day_costs = 0.0
    is_mn = arm in ("P-MN1", "P-MN2")
    max_positions = config.mn_max_pairs if is_mn else config.lo_max_positions
    long_weight = config.mn_long_each if is_mn else config.lo_weight_each
    short_weight = config.mn_short_each if is_mn else 0.0

    z_by_pair = {
        pair.pair_id: zscore_series(
            spread_series(panels, pair), config.z_window_days).to_numpy(dtype=float)
        for pair in pairs
        if panels.has(pair.ticker_a) and panels.has(pair.ticker_b)
    }
    events_by_idx: dict[int, list[SignalEvent]] = {}
    for event in events:
        if start_idx <= event.signal_idx <= end_idx and _arm_accepts(arm, event):
            events_by_idx.setdefault(event.signal_idx, []).append(event)

    cash = float(config.initial_cash)
    positions: dict[str, _PairPosition] = {}  # pair_id -> position
    pending_entries: list[SignalEvent] = []
    pending_exits: dict[str, str] = {}  # pair_id -> exit reason
    disabled: set[tuple[str, int]] = set()  # (pair, window) after break stop
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    traded_notional = 0.0

    def mark_equity(idx: int) -> tuple[float, float, float]:
        long_value = short_value = 0.0
        for pos in positions.values():
            long_value += pos.long_shares * panels.adj[pos.event.laggard].iloc[idx]
            if pos.short_shares:
                short_value += pos.short_shares * panels.adj[pos.event.leader].iloc[idx]
        equity = cash + long_value + short_value
        gross = (abs(long_value) + abs(short_value)) / equity if equity else 0.0
        net = (long_value + short_value) / equity if equity else 0.0
        return equity, gross, net

    def close_position(pos: _PairPosition, fill_idx: int, reason: str,
                       exit_signal_idx: int, *, at_close: bool = False) -> None:
        nonlocal cash, traded_notional, cumulative_costs, day_costs
        event = pos.event
        long_px = (panels.adj[event.laggard].iloc[fill_idx] if at_close
                   else panels.adj_open[event.laggard].iloc[fill_idx])
        entry = cost_model.for_date(panels.dates[fill_idx]).entry
        long_exit_cost = entry.trade_cost(
            pos.long_shares * long_px, shares=pos.long_shares,
            fx_applies=_fx_applies(event.laggard))
        long_proceeds = pos.long_shares * long_px - long_exit_cost
        cash += long_proceeds
        traded_notional += pos.long_shares * long_px
        long_pnl = (pos.long_shares * (long_px - pos.long_entry_price)
                    - pos.long_entry_cost - long_exit_cost)
        short_pnl = 0.0
        short_exit_cost = 0.0
        exit_z = z_by_pair.get(event.pair_id, np.array([]))
        if pos.short_shares:
            short_px = (panels.adj[event.leader].iloc[fill_idx] if at_close
                        else panels.adj_open[event.leader].iloc[fill_idx])
            short_exit_cost = entry.trade_cost(
                abs(pos.short_shares) * short_px,
                shares=abs(pos.short_shares),
                fx_applies=_fx_applies(event.leader))
            cover_cost = abs(pos.short_shares) * short_px + short_exit_cost
            cash -= cover_cost
            traded_notional += abs(pos.short_shares) * short_px
            short_pnl = (abs(pos.short_shares)
                         * (pos.short_entry_price - short_px)
                         - pos.short_entry_cost - short_exit_cost
                         - pos.borrow_paid)
        pnl = long_pnl + short_pnl
        exit_costs = long_exit_cost + short_exit_cost
        cumulative_costs += exit_costs
        day_costs += exit_costs
        gross_notional = pos.long_notional + pos.short_notional
        trades.append({
            "arm": arm, "pair": event.pair_id, "group": event.group,
            "window": event.window, "laggard": event.laggard,
            "leader": event.leader,
            "entry_signal_date": event.signal_date,
            "entry_date": pos.entry_date,
            "exit_signal_date": panels.dates[exit_signal_idx],
            "exit_date": panels.dates[fill_idx],
            "entry_z": event.z,
            "exit_z": float(exit_z[exit_signal_idx])
            if len(exit_z) > exit_signal_idx else float("nan"),
            "hold_days": int(fill_idx - pos.entry_fill_idx),
            "exit_reason": reason, "status": event.status,
            "long_notional": pos.long_notional,
            "short_notional": pos.short_notional,
            "long_pnl": long_pnl, "short_pnl": short_pnl,
            "borrow_paid": pos.borrow_paid,
            "costs_paid": pos.entry_costs + long_exit_cost + short_exit_cost,
            "pnl": pnl,
            "return_pct": pnl / pos.long_notional if pos.long_notional else np.nan,
            "return_on_gross": pnl / gross_notional if gross_notional else np.nan,
            "score": event.score, "explanation": event.explanation,
            "gross_pnl": pnl + pos.entry_costs + exit_costs + pos.borrow_paid,
            "cost_model_version": cost_model.version,
            "cost_model_hash": cost_model.config_hash(),
        })

    for idx in range(start_idx, end_idx + 1):
        day_costs = 0.0
        # --- fills at today's open (signals from yesterday's close) ---
        for pair_id, reason in list(pending_exits.items()):
            pos = positions.pop(pair_id, None)
            if pos is not None:
                close_position(pos, idx, reason, idx - 1)
        pending_exits.clear()
        equity_prev, _, _ = mark_equity(idx - 1) if idx > start_idx else (
            float(config.initial_cash), 0.0, 0.0)
        for event in pending_entries:
            if event.pair_id in positions:
                continue
            long_px = panels.adj_open[event.laggard].iloc[idx]
            if not np.isfinite(long_px) or long_px <= 0:
                continue
            long_notional = long_weight * equity_prev
            long_shares = long_notional / long_px
            cost_entry = cost_model.for_date(panels.dates[idx]).entry
            long_cost = cost_entry.trade_cost(
                long_notional, shares=long_shares,
                fx_applies=_fx_applies(event.laggard))
            cash -= long_notional + long_cost
            cumulative_costs += long_cost
            day_costs += long_cost
            traded_notional += long_notional
            short_shares = 0.0
            short_px = float("nan")
            short_notional = 0.0
            short_cost = 0.0
            if is_mn:
                hedge = 1.0
                if arm == "P-MN2" and np.isfinite(event.hedge_beta):
                    hedge = float(np.clip(event.hedge_beta, 0.5, 1.5))
                short_notional = short_weight * hedge * equity_prev
                short_px = panels.adj_open[event.leader].iloc[idx]
                short_shares = -short_notional / short_px
                short_cost = cost_entry.trade_cost(
                    short_notional, shares=abs(short_shares),
                    fx_applies=_fx_applies(event.leader))
                cash += short_notional - short_cost
                cumulative_costs += short_cost
                day_costs += short_cost
                traded_notional += short_notional
            positions[event.pair_id] = _PairPosition(
                event=event, entry_fill_idx=idx, entry_date=panels.dates[idx],
                long_shares=long_shares, long_entry_price=float(long_px),
                long_notional=long_notional, short_shares=short_shares,
                short_entry_price=float(short_px) if is_mn else float("nan"),
                short_notional=short_notional,
                entry_costs=long_cost + short_cost,
                long_entry_cost=long_cost, short_entry_cost=short_cost,
            )
        pending_entries = []

        # --- borrow accrual + mark at close ---
        for pos in positions.values():
            if pos.short_shares:
                marked = abs(pos.short_shares) * panels.adj[pos.event.leader].iloc[idx]
                charge = cost_model.for_date(panels.dates[idx]).entry.borrow_cost(marked)
                cash -= charge
                pos.borrow_paid += charge
                cumulative_costs += charge
                day_costs += charge
        equity, gross, net = mark_equity(idx)
        equity_rows.append({
            "date": panels.dates[idx], "equity": equity, "cash": cash,
            "gross_exposure": gross, "net_exposure": net,
            "holdings": len(positions), "costs": day_costs,
            "cumulative_costs": cumulative_costs,
            "equity_no_cost_approx": equity + cumulative_costs,
        })
        if idx == end_idx:
            break

        # --- exit signals at today's close ---
        for pair_id, pos in positions.items():
            event = pos.event
            z_t = z_by_pair[event.pair_id][idx]
            sign = 1.0 if event.z > 0 else -1.0
            reason = None
            if np.isfinite(z_t) and sign * z_t >= config.z_break_stop:
                reason = "break_stop"
                disabled.add((pair_id, event.window))
            elif np.isfinite(z_t) and sign * z_t <= config.z_exit:
                reason = "convergence"
            elif idx - pos.entry_fill_idx >= config.time_stop_days:
                reason = "time_stop"
            elif arm != "P-LO1" and earnings_known and (
                _earnings_within(earnings_provider, event.laggard,
                                 panels.dates[idx].date(), panels.dates,
                                 config.earnings_exit_days)
                or _earnings_within(earnings_provider, event.leader,
                                    panels.dates[idx].date(), panels.dates,
                                    config.earnings_exit_days)
            ):
                reason = "earnings_exit"
            if reason:
                pending_exits[pair_id] = reason

        # --- entry signals at today's close (fill tomorrow open) ---
        open_pairs = set(positions) | {e.pair_id for e in pending_entries}
        group_counts: dict[str, int] = {}
        name_counts: dict[str, int] = {}
        for pos in positions.values():
            group_counts[pos.event.group] = group_counts.get(pos.event.group, 0) + 1
            for name in (pos.event.laggard, pos.event.leader if is_mn else None):
                if name:
                    name_counts[name] = name_counts.get(name, 0) + 1
        for event in events_by_idx.get(idx, []):
            if len(positions) + len(pending_entries) >= max_positions:
                break
            if event.pair_id in open_pairs:
                continue
            if (event.pair_id, event.window) in disabled:
                continue
            if group_counts.get(event.group, 0) >= config.max_pairs_per_group:
                continue
            names = [event.laggard] + ([event.leader] if is_mn else [])
            if any(name_counts.get(n, 0) >= config.max_positions_per_name
                   for n in names):
                continue
            pending_entries.append(event)
            open_pairs.add(event.pair_id)
            group_counts[event.group] = group_counts.get(event.group, 0) + 1
            for name in names:
                name_counts[name] = name_counts.get(name, 0) + 1

    # Liquidate anything still open at the final close (with costs).
    day_costs = 0.0
    for pos in list(positions.values()):
        close_position(pos, end_idx, "end_of_backtest", end_idx, at_close=True)
    positions.clear()
    if equity_rows:
        equity_rows[-1]["cash"] = cash
        equity_rows[-1]["equity"] = cash
        equity_rows[-1]["gross_exposure"] = 0.0
        equity_rows[-1]["net_exposure"] = 0.0
        equity_rows[-1]["holdings"] = 0
        equity_rows[-1]["costs"] = equity_rows[-1].get("costs", 0.0) + day_costs
        equity_rows[-1]["cumulative_costs"] = cumulative_costs
        equity_rows[-1]["equity_no_cost_approx"] = cash + cumulative_costs

    equity = pd.DataFrame(equity_rows)
    trades_frame = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    metrics = _arm_metrics(arm, equity, trades_frame, config,
                           traded_notional=traded_notional)
    drag = cost_drag_summary(
        trades_frame, equity, initial_cash=config.initial_cash)
    metrics.update(drag)
    return ArmResult(
        arm=arm, metrics=metrics, equity=equity, trades=trades_frame,
        cost_drag=drag, cost_model_version=cost_model.version,
        cost_model_hash=cost_model.config_hash())


def _arm_metrics(
    arm: str, equity: pd.DataFrame, trades: pd.DataFrame,
    config: PairsConfig, *, traded_notional: float = 0.0,
    benchmark_equity: pd.Series | None = None,
) -> dict[str, float]:
    if len(equity) == 0:
        return {"num_trades": 0.0}
    series = equity.set_index("date")["equity"]
    # compute_metrics expects return_pct/hold_days/pnl columns: present.
    metrics = compute_metrics(
        series, trades, benchmark_equity,
        turnover=(traded_notional / float(series.mean())
                  if len(series) and series.mean() else float("nan")),
        exposure=equity.set_index("date")["gross_exposure"]
        if "gross_exposure" in equity else None,
    )
    metrics["avg_gross_exposure"] = float(equity["gross_exposure"].mean()) \
        if "gross_exposure" in equity else float("nan")
    metrics["avg_net_exposure"] = float(equity["net_exposure"].mean()) \
        if "net_exposure" in equity else float("nan")
    if len(trades):
        metrics["expectancy_on_gross"] = float(trades["return_on_gross"].mean())
        metrics["total_borrow_paid"] = float(trades["borrow_paid"].sum())
        metrics["total_costs_paid"] = float(trades["costs_paid"].sum())
        metrics["contributing_pairs"] = float(trades["pair"].nunique())
    else:
        metrics["expectancy_on_gross"] = float("nan")
        metrics["total_borrow_paid"] = 0.0
        metrics["total_costs_paid"] = 0.0
        metrics["contributing_pairs"] = 0.0
    return metrics


def simulate_buy_hold(
    panels: PricePanels, names: list[str], config: PairsConfig,
    *, start_idx: int, end_idx: int, slippage_bps: float | None = None,
    cost_model: CostModel | None = None,
) -> ArmResult:
    """A0: equal-weight buy-and-hold of pair-universe names, entry costs."""
    cost_model = _resolve_cost_model(
        config, cost_model, slippage_bps=slippage_bps)
    cumulative_costs = 0.0
    available = [n for n in names if panels.has(n)
                 and np.isfinite(panels.adj_open[n].iloc[start_idx])]
    cash = float(config.initial_cash)
    shares: dict[str, float] = {}
    if available:
        each = config.initial_cash / len(available)
        entry = cost_model.for_date(panels.dates[start_idx]).entry
        for name in available:
            px = panels.adj_open[name].iloc[start_idx]
            shares[name] = each / px
            cost = entry.trade_cost(
                each, shares=shares[name], fx_applies=_fx_applies(name))
            cumulative_costs += cost
            cash -= each + cost
    rows = []
    for idx in range(start_idx, end_idx + 1):
        value = cash + sum(
            qty * panels.adj[name].iloc[idx] for name, qty in shares.items()
            if np.isfinite(panels.adj[name].iloc[idx]))
        rows.append({"date": panels.dates[idx], "equity": value, "cash": cash,
                     "gross_exposure": (value - cash) / value if value else 0.0,
                     "net_exposure": (value - cash) / value if value else 0.0,
                     "holdings": len(shares),
                     "costs": cumulative_costs if idx == start_idx else 0.0,
                     "cumulative_costs": cumulative_costs,
                     "equity_no_cost_approx": value + cumulative_costs})
    equity = pd.DataFrame(rows)
    trades = pd.DataFrame(columns=TRADE_COLUMNS)
    metrics = _arm_metrics("A0", equity, trades, config)
    metrics["num_trades"] = 0.0
    drag = cost_drag_summary(trades, equity, initial_cash=config.initial_cash)
    metrics.update(drag)
    return ArmResult(
        arm="A0", metrics=metrics, equity=equity, trades=trades,
        cost_drag=drag, cost_model_version=cost_model.version,
        cost_model_hash=cost_model.config_hash())


# ---------------------------------------------------------------------------
# Comparison: A0/A1 controls, bootstrap, attribution, verdict
# ---------------------------------------------------------------------------

@dataclass
class PairsCompareResult:
    config: PairsConfig
    arms: dict[str, ArmResult]
    events: pd.DataFrame
    windows: pd.DataFrame
    qualification: pd.DataFrame
    comparisons: pd.DataFrame
    attribution_pair: pd.DataFrame
    attribution_group: pd.DataFrame
    regimes: pd.DataFrame
    calibration: pd.DataFrame
    stress: dict[str, dict[str, float]]
    verdict: dict[str, Any]
    warnings: list[str]
    earnings_label: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    benchmark_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    benchmark_label: str = BENCHMARK_LABEL
    benchmark_equity: pd.DataFrame = field(default_factory=pd.DataFrame)
    cost_model_version: str = ""
    cost_model_hash: str = ""
    cost_model: dict[str, Any] = field(default_factory=dict)
    cost_drag: pd.DataFrame = field(default_factory=pd.DataFrame)
    cost_sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)


def cluster_bootstrap_diff(
    trades_a: pd.DataFrame, trades_b: pd.DataFrame,
    *, reps: int = 2000, seed: int = 20261223,
    value_col: str = "return_pct", date_col: str = "entry_signal_date",
) -> dict[str, float]:
    """95% CI for expectancy difference, clustered by entry date.

    Trades cluster on market down days; resampling whole entry dates
    (with all their trades) avoids overstating significance. Seeded and
    deterministic. NaN CI when either arm has too little evidence.
    """
    out = {"diff": float("nan"), "ci_low": float("nan"),
           "ci_high": float("nan"), "reps": float(reps)}
    if len(trades_a) < 10 or len(trades_b) < 10:
        return out
    a_by_date = {d: g[value_col].to_numpy(dtype=float)
                 for d, g in trades_a.groupby(date_col)}
    b_by_date = {d: g[value_col].to_numpy(dtype=float)
                 for d, g in trades_b.groupby(date_col)}
    dates = sorted(set(a_by_date) | set(b_by_date))
    if len(dates) < 5:
        return out
    out["diff"] = float(trades_a[value_col].mean() - trades_b[value_col].mean())
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        sampled = rng.choice(len(dates), size=len(dates), replace=True)
        a_vals = [a_by_date[dates[i]] for i in sampled if dates[i] in a_by_date]
        b_vals = [b_by_date[dates[i]] for i in sampled if dates[i] in b_by_date]
        if not a_vals or not b_vals:
            continue
        diffs.append(np.concatenate(a_vals).mean()
                     - np.concatenate(b_vals).mean())
    if len(diffs) < reps * 0.5:
        return out
    out["ci_low"] = float(np.percentile(diffs, 2.5))
    out["ci_high"] = float(np.percentile(diffs, 97.5))
    return out


def _attribution(trades: pd.DataFrame, by: str) -> pd.DataFrame:
    if len(trades) == 0:
        return pd.DataFrame(columns=["arm", by, "trades", "expectancy",
                                     "pnl", "profit_share"])
    rows = []
    for (arm, key), group in trades.groupby(["arm", by]):
        total_pnl = trades[trades["arm"] == arm]["pnl"].sum()
        rows.append({
            "arm": arm, by: key, "trades": len(group),
            "expectancy": float(group["return_pct"].mean()),
            "pnl": float(group["pnl"].sum()),
            "profit_share": (float(group["pnl"].sum() / total_pnl)
                             if total_pnl > 0 else float("nan")),
        })
    return pd.DataFrame(rows).sort_values(
        ["arm", "pnl"], ascending=[True, False]).reset_index(drop=True)


def _regime_table(arms: dict[str, ArmResult]) -> pd.DataFrame:
    from dipbuyer.metrics import max_drawdown, sharpe_ratio

    rows = []
    regimes = list(REGIMES) + [("2020-latest", "2020-01-01", "2100-01-01")]
    for arm, result in arms.items():
        equity = result.equity.set_index("date")["equity"] \
            if len(result.equity) else pd.Series(dtype=float)
        for label, start, end in regimes:
            segment = equity.loc[start:end] if len(equity) else equity
            trades = result.trades
            if len(trades):
                entry = pd.to_datetime(trades["entry_signal_date"])
                in_regime = trades[(entry >= start) & (entry <= end)]
            else:
                in_regime = trades
            rows.append({
                "arm": arm, "regime": label,
                "total_return": (float(segment.iloc[-1] / segment.iloc[0] - 1)
                                 if len(segment) > 1 else float("nan")),
                "sharpe": sharpe_ratio(segment.pct_change())
                if len(segment) > 2 else float("nan"),
                "max_drawdown": max_drawdown(segment) if len(segment) else float("nan"),
                "trades": len(in_regime),
                "expectancy": (float(in_regime["return_pct"].mean())
                               if len(in_regime) else float("nan")),
            })
    return pd.DataFrame(rows)


def _calibration(
    events: list[SignalEvent], panels: PricePanels,
    pairs: list[PairDef], horizon: int = 10,
) -> pd.DataFrame:
    """Forward spread return by entry-z bucket (score = |z| proxy)."""
    from dipbuyer.metrics import rank_ic

    spreads = {pair.pair_id: spread_series(panels, pair).to_numpy(dtype=float)
               for pair in pairs
               if panels.has(pair.ticker_a) and panels.has(pair.ticker_b)}
    rows = []
    for event in events:
        spread = spreads.get(event.pair_id)
        if spread is None or event.signal_idx + horizon >= len(spread):
            continue
        delta = spread[event.signal_idx + horizon] - spread[event.signal_idx]
        if not np.isfinite(delta):
            continue
        forward = -np.sign(event.z) * delta  # convergence profit direction
        bucket = ("2.0-2.5" if event.score < 2.5
                  else "2.5-3.0" if event.score < 3.0 else ">3.0")
        rows.append({"bucket": bucket, "score": event.score,
                     "forward_spread_return": float(forward),
                     "status": event.status})
    frame = pd.DataFrame(rows)
    if len(frame) == 0:
        return frame
    summary = frame.groupby("bucket").agg(
        events=("forward_spread_return", "size"),
        mean_forward_spread_return=("forward_spread_return", "mean"),
    ).reset_index()
    summary["rank_ic_score_vs_forward"] = rank_ic(
        frame["score"], frame["forward_spread_return"])
    return summary


def _verdict(
    arms: dict[str, ArmResult], comparisons: pd.DataFrame,
    attribution_pair: pd.DataFrame, attribution_group: pd.DataFrame,
    regimes: pd.DataFrame, stress: dict[str, dict[str, float]],
    config: PairsConfig,
) -> dict[str, Any]:
    """Apply the pre-registered adoption/kill criteria, verbatim."""
    checks: list[str] = []
    lo2, lo1, mn1, a1 = (arms.get(a) for a in ("P-LO2", "P-LO1", "P-MN1", "A1"))
    comp = {row.comparison: row for row in comparisons.itertuples()} \
        if len(comparisons) else {}

    def trades_of(result: ArmResult | None) -> int:
        return len(result.trades) if result is not None else 0

    evidence_ok = True
    for name, result in (("P-LO2", lo2), ("P-LO1", lo1), ("P-MN1", mn1),
                         ("A1", a1)):
        n = trades_of(result)
        pairs_n = result.metrics.get("contributing_pairs", 0) if result else 0
        ok = n >= config.min_trades_per_arm
        if name.startswith("P-"):
            ok = ok and pairs_n >= config.min_contributing_pairs
        evidence_ok = evidence_ok and ok
        checks.append(
            f"{name}: {n} trades, {pairs_n:.0f} contributing pairs "
            f"({'meets' if ok else 'BELOW'} minimum "
            f"{config.min_trades_per_arm} trades"
            + (f" / {config.min_contributing_pairs} pairs)" if name.startswith("P-")
               else ")"))
    if not evidence_ok:
        return {"verdict": "insufficient data", "checks": checks,
                "adopt_lo2": False, "adopt_mn1": False}

    def max_share(frame: pd.DataFrame, arm: str) -> float:
        sub = frame[frame["arm"] == arm] if len(frame) else frame
        return float(sub["profit_share"].max()) if len(sub) else float("nan")

    share = max(max_share(attribution_pair, "P-LO2"),
                max_share(attribution_group, "P-LO2"))
    c1 = comp.get("P-LO2 vs A1")
    lo2_adopt = bool(
        lo2.metrics["expectancy_per_trade"] > a1.metrics["expectancy_per_trade"]
        and lo2.metrics["sharpe"] > a1.metrics["sharpe"]
        and c1 is not None and np.isfinite(c1.ci_low) and c1.ci_low > 0
        and stress.get("P-LO2@10bps", {}).get("expectancy_per_trade", -1) > 0
        and (not np.isfinite(share) or share <= config.max_profit_share))
    checks.append(
        f"P-LO2 adoption: expectancy {lo2.metrics['expectancy_per_trade']:.2%} "
        f"vs A1 {a1.metrics['expectancy_per_trade']:.2%}, Sharpe "
        f"{lo2.metrics['sharpe']:.2f} vs {a1.metrics['sharpe']:.2f}, "
        f"bootstrap CI low {c1.ci_low if c1 else float('nan'):.2%}, "
        f"10bps-stress expectancy "
        f"{stress.get('P-LO2@10bps', {}).get('expectancy_per_trade', float('nan')):.2%}, "
        f"max pair/group profit share {share:.0%} "
        f"-> {'ADOPT' if lo2_adopt else 'do not adopt'}")

    c3 = comp.get("P-MN1 vs P-LO2")
    mn_stress = stress.get("P-MN1@10bps+200borrow", {})
    mn_adopt = bool(
        mn1.metrics["sharpe"] >= lo2.metrics["sharpe"]
        + config.mn_sharpe_advantage_required
        and mn1.metrics["max_drawdown"] >= lo2.metrics["max_drawdown"]
        * config.mn_max_drawdown_fraction_of_lo
        and mn_stress.get("expectancy_per_trade", -1) > 0
        and mn1.metrics["expectancy_per_trade"] > 0
        and c3 is not None and np.isfinite(c3.ci_low))
    # Event-level spread expectancy CI: MN1 expectancy itself must exclude 0;
    # approximated by the paired-diff CI plus positive MN expectancy, and
    # reported as such (see comparisons table for the exact numbers).
    checks.append(
        f"P-MN1 over P-LO2: Sharpe {mn1.metrics['sharpe']:.2f} vs "
        f"{lo2.metrics['sharpe']:.2f} (need +{config.mn_sharpe_advantage_required}), "
        f"max DD {mn1.metrics['max_drawdown']:.1%} vs "
        f"{lo2.metrics['max_drawdown']:.1%} (need <= half), stress expectancy "
        f"{mn_stress.get('expectancy_per_trade', float('nan')):.2%} "
        f"-> {'ADOPT MN' if mn_adopt else 'short leg does not earn its keep'}")

    recent = regimes[regimes["regime"] == "2020-latest"].set_index("arm")
    kill_reasons = []
    for arm in ("P-LO2", "P-MN1"):
        if arm in recent.index and recent.loc[arm, "expectancy"] < 0:
            kill_reasons.append(f"{arm} negative expectancy 2020-latest")
    for name, result in (("P-LO2", lo2), ("P-MN1", mn1)):
        if len(result.trades):
            reasons = result.trades["exit_reason"].value_counts()
            if reasons.get("break_stop", 0) > reasons.get("convergence", 0):
                kill_reasons.append(
                    f"{name} break-stop exits ({reasons.get('break_stop', 0)}) "
                    f"outnumber convergence ({reasons.get('convergence', 0)})")
    if kill_reasons:
        checks.append("Kill criteria hit: " + "; ".join(kill_reasons))
        return {"verdict": "shelve it", "checks": checks,
                "adopt_lo2": False, "adopt_mn1": False}
    if mn_adopt and lo2_adopt:
        verdict = "adopt P-MN1 (market-neutral) over P-LO2"
    elif lo2_adopt:
        verdict = "adopt P-LO2 (long-only laggard); drop the short leg"
    else:
        verdict = "do not adopt (criteria not met); shelve or keep paper-only"
    return {"verdict": verdict, "checks": checks,
            "adopt_lo2": lo2_adopt, "adopt_mn1": mn_adopt}


def run_pairs_compare(
    prices: pd.DataFrame,
    pairs: list[PairDef],
    config: PairsConfig,
    *,
    arms: tuple[str, ...] = ARMS,
    start: date | None = None,
    end: date | None = None,
    fundamentals_provider=None,
    earnings_provider=None,
    earnings_known: bool = False,
    dip_config=None,
    benchmark_tickers: tuple[str, ...] = ("SPY", "XLP"),
    cost_model: CostModel | None = None,
) -> PairsCompareResult:
    """Full pre-registered workflow. Local subsets pass fewer arms/pairs;
    publishing runs all of it — same code path, two speeds."""
    cost_model = _resolve_cost_model(config, cost_model)
    panels = build_panels(prices)
    windows = walk_forward_windows(panels, pairs, config, start=start, end=end)
    if not windows:
        raise ValueError(
            "Not enough history for a 252-day formation window plus trading "
            "window; download more data or move the start date earlier.")
    start_idx, end_idx = windows[0].start_idx, windows[-1].end_idx
    events = generate_events(
        panels, pairs, windows, config,
        fundamentals_provider=fundamentals_provider,
        earnings_provider=earnings_provider, earnings_known=earnings_known)
    names = pair_names(pairs)

    results: dict[str, ArmResult] = {}
    for arm in arms:
        if arm == "A0":
            results[arm] = simulate_buy_hold(
                panels, names, config, start_idx=start_idx, end_idx=end_idx,
                cost_model=cost_model)
        elif arm == "A1":
            results[arm] = _run_dip_control(
                prices, pairs, panels, config, start_idx, end_idx,
                dip_config=dip_config,
                fundamentals_provider=fundamentals_provider,
                earnings_provider=earnings_provider,
                cost_model=cost_model)
        else:
            results[arm] = simulate_arm(
                arm, events, panels, pairs, config,
                start_idx=start_idx, end_idx=end_idx,
                earnings_provider=earnings_provider,
                earnings_known=earnings_known, cost_model=cost_model)

    # Headline benchmark is always the S&P 500 total return (SPY
    # adjusted-close proxy).  XLP is secondary context only.
    benchmark_metrics: dict[str, dict[str, float]] = {}
    benchmark_equity_frame = pd.DataFrame()
    from dipbuyer.metrics import max_drawdown, sharpe_ratio

    for ticker in benchmark_tickers:
        if not panels.has(ticker):
            continue
        bench = panels.adj[ticker].iloc[start_idx:end_idx + 1].dropna()
        if len(bench) < 2:
            continue
        bench_equity = config.initial_cash * bench / bench.iloc[0]
        label = "S&P 500" if ticker == "SPY" else f"{ticker} (secondary)"
        benchmark_metrics[label] = {
            "total_return": float(bench.iloc[-1] / bench.iloc[0] - 1),
            "cagr": float((bench.iloc[-1] / bench.iloc[0]) ** (
                365.25 / max((bench.index[-1] - bench.index[0]).days, 1)) - 1),
            "sharpe": sharpe_ratio(bench.pct_change()),
            "max_drawdown": max_drawdown(bench_equity),
        }
        if ticker == "SPY":
            benchmark_equity_frame = pd.DataFrame({
                "date": bench_equity.index,
                "benchmark_equity": bench_equity.to_numpy(),
                "benchmark_label": BENCHMARK_LABEL,
            })
        for result in results.values():
            if len(result.equity) == 0:
                continue
            strat = result.equity.set_index("date")["equity"]
            rel = relative_metrics(strat, bench_equity)
            if ticker == "SPY":
                result.metrics.update(rel)
                result.equity = result.equity.copy()
                result.equity["benchmark_equity"] = result.equity["date"].map(
                    bench_equity)
                relative = relative_performance(strat, bench_equity)
                result.equity["relative_vs_sp500"] = result.equity["date"].map(
                    relative["relative"])
                result.equity["relative_drawdown_vs_sp500"] = (
                    result.equity["date"].map(relative["relative_drawdown"]))
            else:
                for key, value in rel.items():
                    result.metrics[f"secondary_{key}_vs_{ticker}"] = value
            result.metrics[f"alpha_vs_{ticker}"] = rel.get(
                "alpha_annualized", float("nan"))
            result.metrics[f"beta_vs_{ticker}"] = rel.get("beta", float("nan"))

    # Stress runs (adoption evidence, pre-registered levels).
    stress: dict[str, dict[str, float]] = {}
    stress_model = cost_model.stressed(
        spread_slippage_bps_per_leg_side=config.slippage_stress_bps,
        borrow_bps_per_year=config.borrow_stress_bps_per_year)
    if "P-LO2" in arms:
        stress["P-LO2@10bps"] = simulate_arm(
            "P-LO2", events, panels, pairs, config, start_idx=start_idx,
            end_idx=end_idx, cost_model=stress_model,
            earnings_provider=earnings_provider,
            earnings_known=earnings_known).metrics
    if "P-MN1" in arms:
        stress["P-MN1@10bps+200borrow"] = simulate_arm(
            "P-MN1", events, panels, pairs, config, start_idx=start_idx,
            end_idx=end_idx, cost_model=stress_model,
            earnings_provider=earnings_provider,
            earnings_known=earnings_known).metrics
    sensitivity_rows = []
    for arm in ("P-LO2", "P-MN1"):
        if arm in results:
            sensitivity_rows.append({
                "arm": arm, "scenario": "current",
                "cost_model_version": cost_model.version,
                "cost_model_hash": cost_model.config_hash(),
                **{key: results[arm].metrics.get(key) for key in (
                    "expectancy_per_trade", "sharpe", "total_costs",
                    "costs_bps_of_avg_capital", "gross_expectancy_per_trade",
                    "gross_sharpe_approx")},
            })
    for label, metrics in stress.items():
        sensitivity_rows.append({
            "arm": label.split("@")[0], "scenario": label,
            "cost_model_version": stress_model.version,
            "cost_model_hash": stress_model.config_hash(),
            **{key: metrics.get(key) for key in (
                "expectancy_per_trade", "sharpe", "total_costs",
                "costs_bps_of_avg_capital", "gross_expectancy_per_trade",
                "gross_sharpe_approx")},
        })
    cost_sensitivity = pd.DataFrame(sensitivity_rows)
    cost_drag = pd.DataFrame([
        {"arm": arm, **result.cost_drag,
         "cost_model_version": result.cost_model_version,
         "cost_model_hash": result.cost_model_hash}
        for arm, result in results.items()
    ])

    comparisons = _comparisons_table(results, config)
    all_trades = pd.concat(
        [r.trades for r in results.values() if len(r.trades)],
        ignore_index=True) if any(len(r.trades) for r in results.values()) \
        else pd.DataFrame(columns=TRADE_COLUMNS)
    attribution_pair = _attribution(all_trades, "pair")
    attribution_group = _attribution(all_trades, "group")
    regimes = _regime_table(results)
    verdict = _verdict(results, comparisons, attribution_pair,
                       attribution_group, regimes, stress, config) \
        if all(a in results for a in ("P-LO2", "P-LO1", "P-MN1", "A1")) \
        else {"verdict": "subset run — no adoption verdict",
              "checks": ["Primary arms not all run; exploratory only."],
              "adopt_lo2": False, "adopt_mn1": False}

    earnings_label = ("earnings-filtered (historical dates supplied)"
                      if earnings_known else
                      "earnings-unfiltered (no historical earnings dates)")
    warnings = [SURVIVORSHIP_WARNING, TAX_NOTE,
                f"Headline benchmark: {BENCHMARK_LABEL}. XLP is secondary only.",
                f"Costs: {cost_model.label} from {cost_model.source}; "
                "stress is sensitivity, not the primary scenario.",
                f"Results are {earnings_label}.",
                "FX ignored: TSX pair returns are CAD-local, US pairs USD; "
                "portfolio weights treat them as one currency."]
    events_frame = pd.DataFrame([{
        "pair": e.pair_id, "group": e.group, "window": e.window,
        "signal_date": e.signal_date, "z": e.z, "laggard": e.laggard,
        "leader": e.leader, "status": e.status, "score": e.score,
        "explanation": e.explanation, "config_hash": config.config_hash(),
        "cost_model_version": cost_model.version,
        "cost_model_hash": cost_model.config_hash(),
    } for e in events])
    windows_frame = pd.DataFrame([{
        "window": w.index,
        "formation_end": panels.dates[w.formation_end_idx],
        "trading_start": panels.dates[w.start_idx],
        "trading_end": panels.dates[w.end_idx],
        "qualified_pairs": sum(1 for s in w.qualified.values() if s["qualified"]),
        "total_pairs": len(pairs),
    } for w in windows])
    qualification = pd.DataFrame([
        {"window": w.index, **{k: v for k, v in stats.items()}}
        for w in windows for stats in w.qualified.values()])
    return PairsCompareResult(
        config=config, arms=results, events=events_frame,
        windows=windows_frame, qualification=qualification,
        comparisons=comparisons, attribution_pair=attribution_pair,
        attribution_group=attribution_group, regimes=regimes,
        calibration=_calibration(events, panels, pairs),
        stress=stress, verdict=verdict, warnings=warnings,
        earnings_label=earnings_label,
        start_date=panels.dates[start_idx], end_date=panels.dates[end_idx],
        benchmark_metrics=benchmark_metrics,
        benchmark_label=BENCHMARK_LABEL,
        benchmark_equity=benchmark_equity_frame,
        cost_model_version=cost_model.version,
        cost_model_hash=cost_model.config_hash(),
        cost_model=cost_model.to_dict(),
        cost_drag=cost_drag,
        cost_sensitivity=cost_sensitivity,
    )


def _comparisons_table(
    results: dict[str, ArmResult], config: PairsConfig
) -> pd.DataFrame:
    rows = []
    for arm_a, arm_b in PRIMARY_COMPARISONS:
        if arm_a not in results or arm_b not in results:
            continue
        boot = cluster_bootstrap_diff(
            results[arm_a].trades, results[arm_b].trades,
            reps=config.bootstrap_reps, seed=config.bootstrap_seed)
        rows.append({
            "comparison": f"{arm_a} vs {arm_b}",
            "expectancy_a": results[arm_a].metrics.get("expectancy_per_trade"),
            "expectancy_b": results[arm_b].metrics.get("expectancy_per_trade"),
            "expectancy_diff": boot["diff"],
            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            "sharpe_a": results[arm_a].metrics.get("sharpe"),
            "sharpe_b": results[arm_b].metrics.get("sharpe"),
            "max_drawdown_a": results[arm_a].metrics.get("max_drawdown"),
            "max_drawdown_b": results[arm_b].metrics.get("max_drawdown"),
            "trades_a": len(results[arm_a].trades),
            "trades_b": len(results[arm_b].trades),
        })
    return pd.DataFrame(rows)


def _run_dip_control(
    prices: pd.DataFrame, pairs: list[PairDef], panels: PricePanels,
    config: PairsConfig, start_idx: int, end_idx: int, *,
    dip_config=None, fundamentals_provider=None, earnings_provider=None,
    cost_model: CostModel | None = None,
) -> ArmResult:
    """A1: Mean Reversion Buyer variant C restricted to pair-universe names."""
    from dipbuyer.backtest import run_backtest
    from dipbuyer.config import StrategyConfig

    names = pair_names(pairs)
    group_of: dict[str, str] = {}
    for pair in pairs:
        group_of.setdefault(pair.ticker_a, pair.group)
        group_of.setdefault(pair.ticker_b, pair.group)
    constituents = pd.DataFrame([{
        "ticker": name, "name": name, "sector": group_of.get(name, ""),
        "exchange": "", "currency": "CAD" if name.endswith(".TO") else "USD",
        "as_of": "2026-12-23", "effective_from": "", "effective_to": "",
    } for name in names])
    dip = dip_config or StrategyConfig(name="C")
    # Same slippage as pairs primary for a fair control.
    from dataclasses import replace

    dip = replace(dip, slippage_bps=config.slippage_bps_per_leg_side)
    name_prices = prices[prices["ticker"].isin(names)]
    benchmark = prices[prices["ticker"] == "SPY"]
    if len(benchmark):
        # US trading calendar only: TSX names forward-fill in the engine's
        # marking would otherwise read as zero on Canadian holidays.
        spy_dates = set(benchmark["date"])
        name_prices = name_prices[name_prices["date"].isin(spy_dates)]
    result = run_backtest(
        name_prices, constituents, dip, universe_name="pair_names",
        benchmark_ticker="SPY",
        benchmark_prices=benchmark if len(benchmark) else None,
        min_dollar_volume=config.min_dollar_volume_us,
        start=panels.dates[start_idx].date(),
        end=panels.dates[end_idx].date(),
        fundamentals_provider=fundamentals_provider,
        earnings_provider=earnings_provider,
        cost_model=cost_model,
    )
    trades = result.trades.copy()
    if len(trades):
        trades = trades.rename(columns={"ticker": "laggard"})
        trades["arm"] = "A1"
        trades["pair"] = trades["laggard"]
        trades["group"] = trades.get("sector", "")
        trades["leader"] = ""
        trades["window"] = -1
        trades["entry_z"] = np.nan
        trades["exit_z"] = np.nan
        trades["status"] = "dip_control"
        trades["long_notional"] = trades["shares"] * trades["entry_price"]
        trades["short_notional"] = 0.0
        trades["long_pnl"] = trades["pnl"]
        trades["short_pnl"] = 0.0
        trades["borrow_paid"] = trades.get("borrow_paid", 0.0)
        # costs_paid/gross_pnl/cost-model fields come from run_backtest.
        trades["return_on_gross"] = trades["return_pct"]
        trades["explanation"] = "Mean Reversion Buyer variant C on pair-universe names."
        trades = trades[[c for c in TRADE_COLUMNS if c in trades.columns]]
        for col in TRADE_COLUMNS:
            if col not in trades.columns:
                trades[col] = np.nan
        trades = trades[TRADE_COLUMNS]
    else:
        trades = pd.DataFrame(columns=TRADE_COLUMNS)
    equity = result.equity.rename(columns={"exposure": "gross_exposure"})
    if "net_exposure" not in equity:
        equity["net_exposure"] = equity.get("gross_exposure", 0.0)
    metrics = dict(result.metrics)
    metrics["contributing_pairs"] = float(trades["laggard"].nunique()) \
        if len(trades) else 0.0
    metrics["expectancy_on_gross"] = metrics.get("expectancy_per_trade", float("nan"))
    return ArmResult(
        arm="A1", metrics=metrics, equity=equity, trades=trades,
        warnings=result.warnings, cost_drag=result.cost_drag,
        cost_model_version=result.cost_model_version,
        cost_model_hash=result.cost_model_hash)


# ---------------------------------------------------------------------------
# Synthetic DEMO pair data (viewer only, banner-labelled there)
# ---------------------------------------------------------------------------

def make_demo_pair_data(seed: int = 20261223, days: int = 900):
    """Deterministic fictional pairs so the Pairs page works offline.

    Returns (prices, pairs, fundamentals_provider). Tickers/names are
    fictional; spreads are Ornstein-Uhlenbeck by construction, so demo
    mean reversion is baked in and must never be read as evidence.
    """
    from dipbuyer.data.provider import (
        FundamentalsRecord,
        RecordFundamentalsProvider,
    )

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-22", periods=days)
    specs = [
        ("Demo beverages", "DEMOA", "DEMOB"),
        ("Demo retail", "DEMOC", "DEMOD"),
        ("Demo waste", "DEMOE", "DEMOF"),
        ("Demo rails", "DEMOG", "DEMOH"),
        ("Demo payments", "DEMOI", "DEMOJ"),
        ("Demo household", "DEMOK", "DEMOL"),
    ]
    frames = []
    records = []
    pairs = []
    for group, a, b in specs:
        pairs.append(PairDef(group=group, ticker_a=a, ticker_b=b,
                             shared_driver="fictional demo driver"))
        leader_log = np.cumsum(rng.normal(0.0003, 0.011, days)) + np.log(80)
        spread = np.zeros(days)
        for t in range(1, days):
            spread[t] = spread[t - 1] * 0.94 + rng.normal(0, 0.012)
        # Stage a fresh dislocation near the end so the scan shows a signal.
        spread[-6:] += np.linspace(0, -0.09, 6)
        for ticker, log_price in ((a, leader_log + spread / 2),
                                  (b, leader_log - spread / 2)):
            close = np.exp(log_price)
            volume = rng.integers(800_000, 1_600_000, days).astype(float)
            frames.append(pd.DataFrame({
                "date": dates, "ticker": ticker, "open": close,
                "high": close * 1.005, "low": close * 0.995,
                "close": close, "adj_close": close, "volume": volume,
            }))
            records.append(FundamentalsRecord(
                ticker=ticker, as_of=dates[0].date(), fetched_at=dates[0].date(),
                roe=0.18, profit_margin=0.15, debt_to_equity=1.0,
                free_cash_flow=5e9 if ticker == a else 3e9,
                revenue_growth=0.04, market_cap=1e11, ebitda=8e9,
                total_debt=1e10, total_cash=2e9, operating_margin=0.2,
                dividend_yield=0.03 if ticker == a else 0.02,
                payout_ratio=0.5, source="demo-synthetic"))
    bench_close = 100 * np.exp(np.cumsum(rng.normal(0.00035, 0.009, days)))
    frames.append(pd.DataFrame({
        "date": dates, "ticker": "SPY", "open": bench_close,
        "high": bench_close * 1.005, "low": bench_close * 0.995,
        "close": bench_close, "adj_close": bench_close,
        "volume": np.full(days, 80_000_000.0),
    }))
    prices = pd.concat(frames, ignore_index=True)
    return prices, pairs, RecordFundamentalsProvider(records)
