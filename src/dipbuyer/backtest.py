"""Daily event-driven backtester with next-open fills.

Execution honesty rules, enforced by construction and by tests:
- A signal computed from day T's close can only fill at day T+1's open.
- Buys pay open * (1 + slippage), sells receive open * (1 - slippage),
  plus commission in bps on notional, both sides.
- Indicators are causal rolling calculations; warm-up history before the
  backtest start is used for indicators but never traded on.

Positions are fractional shares (paper/research accounting). Open
positions are liquidated at the final close (with costs) so trade
statistics are complete; the exit reason is ``end_of_backtest``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.data.provider import normalize_prices
from dipbuyer.metrics import compute_metrics, rank_ic
from dipbuyer.portfolio import allocate_weights, regime_exposure
from dipbuyer.scoring import ranked_candidates, select_candidates
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.strategy import exit_reason

SURVIVORSHIP_WARNING = (
    "WARNING: backtest uses current index constituents, which creates "
    "survivorship bias (failed/delisted companies are missing) and "
    "flatters results. Treat numbers as relative variant comparisons, "
    "not expected returns."
)

PIT_CONSTITUENTS_NOTE = (
    "Point-in-time constituents: entries only for tickers that were index "
    "members on each date (effective-date ranges cover this window), so "
    "the survivorship warning does not apply. This certifies the file's "
    "dated membership, not that no removed ticker was omitted entirely."
)

TRADE_COLUMNS = [
    "ticker", "sector", "entry_signal_date", "entry_date", "entry_price",
    "exit_signal_date", "exit_date", "exit_price", "shares", "weight",
    "pnl", "return_pct", "hold_days", "exit_reason", "score", "rank",
]


@dataclass
class _Position:
    ticker: str
    sector: str
    shares: float
    entry_price: float  # fill price incl. slippage
    entry_date: pd.Timestamp
    entry_signal_date: pd.Timestamp
    entry_atr: float
    weight: float
    score: float
    rank: int
    cost_basis: float  # shares * entry_price + commission paid


@dataclass
class BacktestResult:
    config: StrategyConfig
    universe_name: str
    benchmark_ticker: str
    equity: pd.DataFrame  # date, equity, cash, exposure, benchmark_equity
    trades: pd.DataFrame
    metrics: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    split_metrics: dict[str, dict[str, float]] | None = None


def _benchmark_frame(
    benchmark_prices: pd.DataFrame | None, dates: pd.DatetimeIndex, initial_cash: float
) -> tuple[pd.Series, pd.Series]:
    """Return (benchmark adj-close series, benchmark equity series) on dates."""
    if benchmark_prices is None or len(benchmark_prices) == 0:
        empty = pd.Series(dtype=float, index=dates)
        return empty, empty
    bench = normalize_prices(benchmark_prices).sort_values("date")
    close = bench.set_index("date")["adj_close"].reindex(dates).ffill()
    first = close.dropna()
    if len(first) == 0:
        return close, close
    equity = initial_cash * close / float(first.iloc[0])
    return close, equity


def run_backtest(
    prices: pd.DataFrame,
    constituents: pd.DataFrame,
    config: StrategyConfig,
    *,
    universe_name: str = "custom",
    benchmark_ticker: str = "SPY",
    benchmark_prices: pd.DataFrame | None = None,
    min_dollar_volume: float = 20_000_000.0,
    start: date | None = None,
    end: date | None = None,
    split_date: date | None = None,
    fundamentals_provider=None,
    earnings_provider=None,
) -> BacktestResult:
    """Run one variant over one universe. Prices may include warm-up history.

    Constituents may carry point-in-time effective-date ranges: entries
    only happen for tickers that were members that day, while a held
    position in a since-removed ticker keeps being exit-managed (and is
    liquidated at the end like any other) — removal alone does not force
    a sale, which matches how index deletion usually plays out for a
    holder. Fundamentals/earnings providers are queried as of each
    decision date, so future-dated data cannot leak into past decisions.
    """
    prices = normalize_prices(prices)
    if len(prices) == 0:
        raise ValueError("No price data supplied to backtest")
    min_dv = config.min_dollar_volume or min_dollar_volume

    indicators = compute_indicator_frame(prices, benchmark_prices, config.rsi_period)
    all_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    trade_dates = all_dates
    if start is not None:
        trade_dates = trade_dates[trade_dates >= pd.Timestamp(start)]
    if end is not None:
        trade_dates = trade_dates[trade_dates <= pd.Timestamp(end)]
    if len(trade_dates) < 2:
        raise ValueError("Backtest window has fewer than 2 trading days")

    open_px = prices.pivot(index="date", columns="ticker", values="open")
    close_px = prices.pivot(index="date", columns="ticker", values="close")
    bench_close_all, _ = _benchmark_frame(benchmark_prices, all_dates, config.initial_cash)

    slip = config.slippage_bps / 10_000.0
    commission_rate = config.commission_bps / 10_000.0

    cash = float(config.initial_cash)
    positions: dict[str, _Position] = {}
    pending: list[dict] = []  # orders queued at a close, filled next open
    trades: list[dict] = []
    equity_rows: list[dict] = []
    traded_notional = 0.0
    ic_scores: list[float] = []
    ic_forward: list[float] = []

    date_index = {d: i for i, d in enumerate(all_dates)}

    def close_position(pos: _Position, fill_price: float, fill_date: pd.Timestamp,
                       signal_date: pd.Timestamp, reason: str) -> None:
        nonlocal cash, traded_notional
        proceeds = pos.shares * fill_price
        commission = proceeds * commission_rate
        cash += proceeds - commission
        traded_notional += proceeds
        pnl = (proceeds - commission) - pos.cost_basis
        trades.append(
            {
                "ticker": pos.ticker,
                "sector": pos.sector,
                "entry_signal_date": pos.entry_signal_date,
                "entry_date": pos.entry_date,
                "entry_price": pos.entry_price,
                "exit_signal_date": signal_date,
                "exit_date": fill_date,
                "exit_price": fill_price,
                "shares": pos.shares,
                "weight": pos.weight,
                "pnl": pnl,
                "return_pct": pnl / pos.cost_basis if pos.cost_basis else np.nan,
                "hold_days": date_index[fill_date] - date_index[pos.entry_date],
                "exit_reason": reason,
                "score": pos.score,
                "rank": pos.rank,
            }
        )

    for day in trade_dates:
        # --- 1. Fill yesterday's queued orders at today's open. Sells first.
        todays_orders, pending = pending, []
        for order in sorted(todays_orders, key=lambda o: 0 if o["side"] == "sell" else 1):
            ticker = order["ticker"]
            if ticker not in open_px.columns or pd.isna(open_px.at[day, ticker]):
                continue
            raw_open = float(open_px.at[day, ticker])
            if order["side"] == "sell":
                pos = positions.pop(ticker, None)
                if pos is None:
                    continue
                close_position(
                    pos, raw_open * (1.0 - slip), day,
                    order["signal_date"], order["reason"],
                )
            else:
                if ticker in positions:
                    continue
                fill_price = raw_open * (1.0 + slip)
                equity_at_open = cash + sum(
                    p.shares * float(open_px.at[day, p.ticker])
                    for p in positions.values()
                    if p.ticker in open_px.columns and pd.notna(open_px.at[day, p.ticker])
                )
                budget = min(order["weight"] * equity_at_open, cash)
                if budget <= 0 or fill_price <= 0:
                    continue
                shares = budget / (fill_price * (1.0 + commission_rate))
                cost = shares * fill_price
                commission = cost * commission_rate
                cash -= cost + commission
                traded_notional += cost
                positions[ticker] = _Position(
                    ticker=ticker,
                    sector=order["sector"],
                    shares=shares,
                    entry_price=fill_price,
                    entry_date=day,
                    entry_signal_date=order["signal_date"],
                    entry_atr=order["entry_atr"],
                    weight=order["weight"],
                    score=order["score"],
                    rank=order["rank"],
                    cost_basis=cost + commission,
                )

        # --- 2. Mark to market at today's close.
        position_value = sum(
            p.shares * float(close_px.at[day, p.ticker])
            for p in positions.values()
            if p.ticker in close_px.columns and pd.notna(close_px.at[day, p.ticker])
        )
        equity = cash + position_value
        equity_rows.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "exposure": position_value / equity if equity else 0.0,
            }
        )

        if day == trade_dates[-1]:
            break  # no next open to fill on; liquidation happens below

        # --- 3. Evaluate exits and entries at today's close.
        snapshot = snapshot_for_date(
            indicators, constituents, config, min_dv, as_of=day,
            fundamentals_provider=fundamentals_provider,
            earnings_provider=earnings_provider,
        )
        rows_by_ticker = {row["ticker"]: row for _, row in snapshot.iterrows()}

        exiting: set[str] = set()
        for ticker, pos in positions.items():
            row = rows_by_ticker.get(ticker)
            if row is None:
                continue
            hold_days = date_index[day] - date_index[pos.entry_date]
            reason = exit_reason(
                row, config,
                entry_price=pos.entry_price, entry_atr=pos.entry_atr,
                hold_days=hold_days,
            )
            if reason is not None:
                exiting.add(ticker)
                pending.append(
                    {"side": "sell", "ticker": ticker, "signal_date": day, "reason": reason}
                )

        candidates = ranked_candidates(snapshot)
        # Rank-IC sample: eligible scores vs forward 5-trading-day return.
        future_idx = date_index[day] + 5
        if future_idx < len(all_dates) and len(candidates):
            future_day = all_dates[future_idx]
            for _, cand in candidates.iterrows():
                t = cand["ticker"]
                if t in close_px.columns:
                    now, later = close_px.at[day, t], close_px.at[future_day, t]
                    if pd.notna(now) and pd.notna(later) and now > 0:
                        ic_scores.append(float(cand["score"]))
                        ic_forward.append(float(later / now - 1.0))

        held_after_exits = set(positions) - exiting
        slots = config.max_positions - len(held_after_exits)
        if slots > 0 and len(candidates):
            sector_counts: dict[str, int] = {}
            for ticker in held_after_exits:
                sector = positions[ticker].sector
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            selected = select_candidates(
                candidates, config, slots=slots,
                exclude_tickers=held_after_exits, sector_counts=sector_counts,
            )
            if len(selected):
                bench_history = bench_close_all[bench_close_all.index <= day]
                exposure = regime_exposure(bench_history, config)
                remaining_exposure = sum(
                    positions[t].weight for t in held_after_exits
                )
                desired_total = exposure * min(
                    1.0, (len(held_after_exits) + len(selected)) / config.max_positions
                )
                new_budget = max(0.0, desired_total - remaining_exposure)
                weights = allocate_weights(
                    selected, new_budget, config.max_position_weight
                )
                for (_, cand), weight in zip(selected.iterrows(), weights, strict=True):
                    if weight <= 0:
                        continue
                    pending.append(
                        {
                            "side": "buy",
                            "ticker": cand["ticker"],
                            "sector": str(cand.get("sector", "Unknown")),
                            "signal_date": day,
                            "weight": float(weight),
                            "entry_atr": float(cand["atr14"])
                            if pd.notna(cand["atr14"]) else float("nan"),
                            "score": float(cand["score"]),
                            "rank": int(cand["rank"]),
                        }
                    )

    # --- 4. Liquidate anything still open at the final close (with costs).
    final_day = trade_dates[-1]
    for ticker, pos in list(positions.items()):
        if ticker in close_px.columns and pd.notna(close_px.at[final_day, ticker]):
            fill = float(close_px.at[final_day, ticker]) * (1.0 - slip)
            close_position(pos, fill, final_day, final_day, "end_of_backtest")
    positions.clear()
    if equity_rows:
        equity_rows[-1]["equity"] = cash
        equity_rows[-1]["cash"] = cash
        equity_rows[-1]["exposure"] = 0.0

    equity_df = pd.DataFrame(equity_rows).set_index("date").sort_index()
    _, bench_equity = _benchmark_frame(
        benchmark_prices, equity_df.index, config.initial_cash
    )
    equity_df["benchmark_equity"] = bench_equity

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    avg_equity = float(equity_df["equity"].mean()) if len(equity_df) else np.nan
    turnover = traded_notional / avg_equity if avg_equity else np.nan
    ic_value = rank_ic(pd.Series(ic_scores), pd.Series(ic_forward))

    metrics = compute_metrics(
        equity_df["equity"],
        trades_df,
        equity_df["benchmark_equity"] if equity_df["benchmark_equity"].notna().any() else None,
        turnover=turnover,
        exposure=equity_df["exposure"],
        rank_ic_value=ic_value,
    )

    split_metrics = None
    if split_date is not None:
        split_ts = pd.Timestamp(split_date)
        split_metrics = {}
        for label, mask in [
            ("in_sample", equity_df.index < split_ts),
            ("out_of_sample", equity_df.index >= split_ts),
        ]:
            sub_equity = equity_df.loc[mask, "equity"]
            sub_trades = (
                trades_df[trades_df["entry_date"] < split_ts]
                if label == "in_sample" and len(trades_df)
                else trades_df[trades_df["entry_date"] >= split_ts]
                if len(trades_df)
                else trades_df
            )
            split_metrics[label] = compute_metrics(
                sub_equity, sub_trades,
                equity_df.loc[mask, "benchmark_equity"]
                if equity_df["benchmark_equity"].notna().any() else None,
            )

    from dipbuyer.universe import pit_coverage

    window_start = trade_dates[0].date()
    window_end = trade_dates[-1].date()
    warnings = (
        [PIT_CONSTITUENTS_NOTE]
        if pit_coverage(constituents, window_start, window_end)
        else [SURVIVORSHIP_WARNING]
    )
    if config.require_quality and fundamentals_provider is None:
        warnings.append(
            "Variant requires quality but no fundamentals provider was "
            "supplied: quality is unknown everywhere, so expect no entries."
        )
    if config.earnings_veto and earnings_provider is None:
        warnings.append(
            "Variant enables the earnings veto but no earnings provider "
            "was supplied: earnings are unknown, so the veto never fires."
        )

    return BacktestResult(
        config=config,
        universe_name=universe_name,
        benchmark_ticker=benchmark_ticker,
        equity=equity_df.reset_index(),
        trades=trades_df,
        metrics=metrics,
        warnings=warnings,
        split_metrics=split_metrics,
    )
