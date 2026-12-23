"""Streamlit visual viewer for dipbuyer (local only, no auth yet).

Pages: Today (scanner), Stock detail, Backtest tear sheet, Signal Lab,
Signal Tracking (journaled buy/sell outcomes), Compare variants, Learn.
Sidebar parameters (demo/real, universe, variant, as-of date, ticker)
are linked across every page.

Run with:  streamlit run src/dipbuyer/app.py

DEMO mode (default when no real cache exists) uses a deterministic
synthetic universe so every page works offline before any download.
Demo data is fictional, banner-labelled on every page, and never mixed
with real caches. Real mode reads only local caches/SQLite:
  dipbuyer download-data --universe sp500

All chart logic lives in dipbuyer.charts (pure Plotly builders) and
dipbuyer.analytics (pure pandas); this file is layout + wiring only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from dipbuyer import analytics, charts
from dipbuyer.backtest import BacktestResult, run_backtest
from dipbuyer.config import StrategyConfig, default_config_dir, load_variants
from dipbuyer.data.cache import PriceCache
from dipbuyer.data.fundamentals import (
    CachedEarningsProvider,
    CachedFundamentalsProvider,
)
from dipbuyer.demo import DEMO_LABEL, demo_snapshot_history, make_demo_data, synthetic_path
from dipbuyer.portfolio import regime_exposure, target_weights
from dipbuyer.report import tearsheet_html
from dipbuyer.scoring import ranked_candidates, select_candidates
from dipbuyer.signal_tracking_page import render_signal_tracking_page
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.storage import Storage
from dipbuyer.universe import load_universe

CONFIG_DIR = default_config_dir()
DATA_DIR = Path("data")
PAGES = ["Today", "Stock detail", "Backtest", "Signal Lab",
         "Signal Tracking", "Compare", "Learn"]

GLOSSARY = {
    "RSI(2)": "How one-sided the last two days were. Below 10 = almost all "
              "selling: short-term panic. This is the entry trigger.",
    "Z-score": "How far price stretched below its 20-day average, in "
               "standard deviations. Below -1.5 is a real stretch.",
    "200-day SMA": "Long-term trend line. We only buy dips above it — "
                   "that is what stops us catching falling knives.",
    "6-1 momentum": "Return from ~6 months ago to ~1 month ago. Positive "
                    "= good stock having a bad week.",
    "IBS": "Where today's close sits in today's range (0 = at the low). "
           "Weak closes below 0.2 have tended to bounce.",
    "ATR": "Typical daily move. Positions are sized by 1/ATR% so each "
           "trade risks roughly the same dollars.",
    "Score (0-100)": "Percentile rank vs peers today: stretch 40%, "
                     "trend/momentum/quality context 30%, capitulation "
                     "15%, low-risk/liquidity 15%.",
    "Quality filter (G)": "Profitable, not over-levered, positive free "
                          "cash flow (point-in-time). Unknown = not buyable.",
    "Earnings veto (H)": "No entries within 5 days of earnings; open "
                         "positions exit before the report.",
    "Sharpe / Sortino": "Return per unit of volatility / downside volatility.",
    "Max drawdown": "Worst peak-to-trough fall. Decides whether you can "
                    "actually stick with a strategy.",
    "Alpha / beta": "Alpha = return left after market exposure (grades "
                    "the strategy after the fact). Beta = sensitivity to "
                    "the market (1.5 ≈ moves 1.5% when market moves 1%).",
    "Expectancy": "Average return per trade. Matters more than win rate.",
    "Rank IC": "Did higher-scored candidates actually do better later? "
               "Near 0 = the ranking adds nothing.",
    "Survivorship bias": "Backtesting with today's index members hides "
                         "companies that failed/were removed, flattering "
                         "results. Point-in-time constituents fix this "
                         "when effective dates exist.",
}


@dataclass
class Context:
    demo: bool
    universe_name: str
    benchmark_ticker: str
    min_dollar_volume: float
    prices: pd.DataFrame
    benchmark_prices: pd.DataFrame
    constituents: pd.DataFrame
    fundamentals_provider: object
    earnings_provider: object
    variants: dict[str, StrategyConfig]
    variant_name: str
    as_of: pd.Timestamp
    indicators: pd.DataFrame
    snapshot: pd.DataFrame

    @property
    def config(self) -> StrategyConfig:
        return self.variants[self.variant_name]

    @property
    def has_data(self) -> bool:
        return len(self.prices) > 0 and len(self.snapshot) > 0


# --------------------------------------------------------------------------
# Cached data loading (demo vs real, never mixed)
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _demo():
    return make_demo_data()


@st.cache_data(show_spinner=False)
def _real_prices(universe_name: str):
    universe = load_universe(universe_name, CONFIG_DIR)
    cache = PriceCache(DATA_DIR / "cache")
    return cache.load(universe.tickers), cache.load([universe.benchmark]), universe


def _has_real_cache() -> bool:
    cache_dir = DATA_DIR / "cache"
    return cache_dir.exists() and any(cache_dir.glob("*.csv"))


@st.cache_data(show_spinner="Computing indicators…")
def _indicators(demo: bool, universe_name: str, rsi_period: int) -> pd.DataFrame:
    if demo:
        data = _demo()
        return compute_indicator_frame(data.prices, data.benchmark_prices, rsi_period)
    prices, benchmark, _universe = _real_prices(universe_name)
    return compute_indicator_frame(prices, benchmark, rsi_period)


@st.cache_data(show_spinner=False)
def _snapshot(demo: bool, universe_name: str, variant_name: str,
              as_of_iso: str) -> pd.DataFrame:
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    config = variants[variant_name]
    indicators = _indicators(demo, universe_name, config.rsi_period)
    if len(indicators) == 0:
        return indicators
    if demo:
        data = _demo()
        return snapshot_for_date(
            indicators, data.constituents, config, data.min_dollar_volume,
            as_of=pd.Timestamp(as_of_iso),
            fundamentals_provider=data.fundamentals_provider,
            earnings_provider=data.earnings_provider,
        )
    _prices, _benchmark, universe = _real_prices(universe_name)
    return snapshot_for_date(
        indicators, universe.constituents, config, universe.min_dollar_volume,
        as_of=pd.Timestamp(as_of_iso),
        fundamentals_provider=CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv"),
        earnings_provider=CachedEarningsProvider(DATA_DIR / "earnings.csv"),
    )


@st.cache_resource(show_spinner="Building demo snapshot history…")
def _demo_history(variant_name: str) -> pd.DataFrame:
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    return demo_snapshot_history(_demo(), variants[variant_name])


def _run_backtest_cached(ctx: Context, variant_name: str, start: date,
                         end: date, slippage_bps: float,
                         split_date: date | None) -> BacktestResult:
    """Session-cached backtest (results are objects, not just frames)."""
    key = (ctx.demo, ctx.universe_name, variant_name, str(start), str(end),
           float(slippage_bps), str(split_date))
    cache: dict = st.session_state.setdefault("backtest_cache", {})
    if key not in cache:
        config = replace(ctx.variants[variant_name],
                         slippage_bps=float(slippage_bps))
        cache[key] = run_backtest(
            ctx.prices, ctx.constituents, config,
            universe_name=ctx.universe_name,
            benchmark_ticker=ctx.benchmark_ticker,
            benchmark_prices=ctx.benchmark_prices,
            min_dollar_volume=ctx.min_dollar_volume,
            start=start, end=end, split_date=split_date,
            fundamentals_provider=ctx.fundamentals_provider,
            earnings_provider=ctx.earnings_provider,
        )
    return cache[key]


# --------------------------------------------------------------------------
# Shared UI helpers
# --------------------------------------------------------------------------

def show_chart(fig, takeaway: str, raw: pd.DataFrame | None = None,
               key: str = "") -> None:
    """Chart + one-line takeaway + raw-data expander (every chart)."""
    st.plotly_chart(fig, use_container_width=True, key=key or None)
    st.caption(f"**Takeaway:** {takeaway}")
    if raw is not None and len(raw):
        with st.expander("Raw data behind this chart"):
            st.dataframe(raw, use_container_width=True)


def _fmt_pct(value: object, digits: int = 1) -> str:
    if value is None or pd.isna(value):  # type: ignore[arg-type]
        return "n/a"
    return f"{float(value) * 100:+.{digits}f}%"  # type: ignore[arg-type]


def _fmt_num(value: object, digits: int = 2) -> str:
    if value is None or pd.isna(value):  # type: ignore[arg-type]
        return "n/a"
    return f"{float(value):.{digits}f}"  # type: ignore[arg-type]


def _need_data(ctx: Context) -> bool:
    if ctx.has_data:
        return False
    st.warning(
        "No cached real prices for this universe yet. Either switch on "
        "**DEMO mode** in the sidebar to explore with synthetic data, or "
        f"download first:\n\n`dipbuyer download-data --universe {ctx.universe_name}`"
    )
    return True


def _selected_candidates(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """(ranked candidates, selected with weights, regime exposure)."""
    candidates = ranked_candidates(ctx.snapshot)
    bench_close = (
        ctx.benchmark_prices.sort_values("date").set_index("date")["adj_close"]
        if len(ctx.benchmark_prices) else pd.Series(dtype=float)
    )
    bench_close = bench_close[bench_close.index <= ctx.as_of]
    exposure = regime_exposure(bench_close, ctx.config)
    selected = select_candidates(candidates, ctx.config,
                                 slots=ctx.config.max_positions)
    if len(selected):
        selected = selected.assign(
            weight=target_weights(selected, ctx.config, exposure).to_numpy()
        )
    return candidates, selected, exposure


# --------------------------------------------------------------------------
# Today page
# --------------------------------------------------------------------------

def today_page(ctx: Context) -> None:
    st.header("Today — what did the scanner find, and why?")
    if _need_data(ctx):
        return
    candidates, selected, exposure = _selected_candidates(ctx)
    bench_close = (
        ctx.benchmark_prices.sort_values("date").set_index("date")["adj_close"]
        if len(ctx.benchmark_prices) else pd.Series(dtype=float)
    )
    regime = analytics.regime_summary(
        ctx.snapshot, bench_close[bench_close.index <= ctx.as_of], exposure
    )
    st.subheader(regime["label"])
    cols = st.columns(4)
    cols[0].metric("Exposure dial", f"{exposure:.0%}",
                   help="Halved when the benchmark is below its 200-day SMA.")
    cols[1].metric("Breadth above 200-day",
                   _fmt_pct(regime["breadth_above_sma200"], 0)
                   if regime["breadth_above_sma200"] is not None else "unknown")
    cols[2].metric("Eligible candidates",
                   f"{len(candidates)} of {regime['universe_size']}")
    cols[3].metric("Benchmark vs 200-day",
                   _fmt_pct(regime["benchmark_dist_sma200"])
                   if regime["benchmark_dist_sma200"] is not None else "unknown")
    st.caption(
        f"Variant {ctx.variant_name} · as of {ctx.as_of.date()} · "
        f"{ctx.config.description}"
    )

    metric = st.radio(
        "Treemap color", list(charts.TREEMAP_METRICS),
        format_func=lambda m: charts.TREEMAP_METRICS[m][0],
        horizontal=True, key="treemap_metric",
    )
    show_chart(
        charts.universe_treemap(ctx.snapshot, metric),
        "Each tile is a stock (size = liquidity), grouped by sector. "
        "Blue, starred tiles are today's candidates; a whole blue sector "
        "block means sector-wide panic, which is riskier than one stock.",
        ctx.snapshot[["ticker", "name", "sector", "score", "rsi", "zscore20",
                      "ret5", "eligible", "avg_dollar_volume"]]
        .sort_values("score", ascending=False),
        key="treemap",
    )

    st.subheader(f"Top candidates ({min(len(selected), 10)} shown)")
    if len(selected) == 0:
        st.info("No eligible candidates today. Cash is a position — "
                "check the near misses below for tomorrow's watchlist.")
    weights = (
        selected.set_index("ticker")["weight"].to_dict() if len(selected) else {}
    )
    for row in selected.head(10).to_dict("records"):
        ticker = str(row["ticker"])
        with st.container(border=True):
            head, gauge_col, spark_col = st.columns([2.2, 1.1, 1.4])
            head.markdown(
                f"### #{int(row['rank'])} {ticker} — {row.get('name', '')}\n"
                f"{row.get('sector', '')} · close {row.get('close', float('nan')):.2f} · "
                f"suggested weight **{weights.get(ticker, 0):.1%}**\n\n"
                f"**Why:** {row.get('explanations', '')}\n\n"
                f"**Watch out:** {row.get('risk_flags', '') or 'no flags'}"
            )
            gauge_col.plotly_chart(charts.score_gauge(row["score"], ticker),
                                   use_container_width=True,
                                   key=f"gauge_{ticker}")
            history = ctx.indicators[ctx.indicators["ticker"] == ticker]
            history = history[history["date"] <= ctx.as_of].tail(60)
            spark_col.plotly_chart(
                charts.sparkline(history["adj_close"], "Last 60 closes"),
                use_container_width=True, key=f"spark_{ticker}",
            )
            if head.button(f"Open {ticker} in Stock detail", key=f"open_{ticker}"):
                st.session_state["ticker"] = ticker
                st.session_state["page"] = "Stock detail"
                st.rerun()
            show_chart(
                charts.component_bars(
                    analytics.score_components(row),
                    f"What makes {ticker}'s score?",
                ),
                "Stretch is the panic itself; context says whether it is a "
                "good stock; capitulation and low-risk break ties.",
                key=f"components_{ticker}",
            )

    st.subheader("Ranked list (with 60-day sparklines)")
    ranked = candidates if len(candidates) else ctx.snapshot.sort_values(
        "score", ascending=False).head(25)
    table = ranked.copy()
    spark_data = []
    for ticker in table["ticker"]:
        history = ctx.indicators[ctx.indicators["ticker"] == ticker]
        history = history[history["date"] <= ctx.as_of].tail(60)
        spark_data.append(history["adj_close"].astype(float).tolist())
    table["spark_60d"] = spark_data
    display_cols = [c for c in ["rank", "ticker", "name", "sector", "score",
                                "spark_60d", "close", "rsi", "zscore20",
                                "ret5", "quality_status", "earnings_days",
                                "eligible"] if c in table.columns]
    st.dataframe(
        table[display_cols], use_container_width=True, hide_index=True,
        column_config={
            "spark_60d": st.column_config.LineChartColumn("60d trend"),
            "score": st.column_config.NumberColumn("Score", format="%.1f"),
            "rsi": st.column_config.NumberColumn("RSI(2)", format="%.1f"),
            "zscore20": st.column_config.NumberColumn("z", format="%+.2f"),
            "ret5": st.column_config.NumberColumn("5d return", format="%+.1%%"),
        },
    )
    st.caption("Takeaway: rank is relative to peers today — a high score "
               "on a calm day is not the same as a panic-day signal.")

    st.subheader("Near misses — failing exactly one thing")
    misses = analytics.near_misses(ctx.snapshot)
    if len(misses):
        st.dataframe(misses, use_container_width=True, hide_index=True)
        st.caption("Takeaway: these teach the rules — and are tomorrow's "
                   "likely candidates if the missing piece arrives.")
    else:
        st.info("No near misses today: nothing is one filter/trigger away.")


# --------------------------------------------------------------------------
# Stock detail page
# --------------------------------------------------------------------------

def stock_page(ctx: Context, ticker: str) -> None:
    st.header(f"Stock detail — {ticker}")
    if _need_data(ctx):
        return
    history = ctx.indicators[ctx.indicators["ticker"] == ticker]
    history = history[history["date"] <= ctx.as_of]
    if len(history) == 0:
        st.warning(f"No cached history for {ticker}. Pick another ticker "
                   "in the sidebar.")
        return
    row_frame = ctx.snapshot[ctx.snapshot["ticker"] == ticker]
    row = row_frame.iloc[0].to_dict() if len(row_frame) else {}

    # Trade markers from any backtest already run this session.
    trades = None
    for result in st.session_state.get("backtest_cache", {}).values():
        if len(result.trades) and (result.trades["ticker"] == ticker).any():
            trades = result.trades
            break
    show_chart(
        charts.stock_chart(history, ticker, trades),
        "Look for price stretched below the Bollinger band while still "
        "above the purple 200-day line, RSI(2) under 10, z under -1.5. "
        "Below the 200-day line it is a falling knife, not a dip.",
        history.tail(30),
        key=f"stock_{ticker}",
    )
    if trades is None:
        st.caption("No backtest trades for this ticker in this session yet — "
                   "run the Backtest page and markers will appear here.")

    if row:
        st.subheader("Why this score, today?")
        left, right = st.columns([1.4, 1])
        with left:
            show_chart(
                charts.component_bars(
                    analytics.score_components(row),
                    f"What makes {ticker}'s score ({row.get('score', float('nan')):.0f}/100)?",
                ),
                "Points sum to the composite score. Stretch dominates by "
                "design; context is the falling-knife guardrail.",
                key=f"stock_components_{ticker}",
            )
        with right:
            st.markdown(f"**Reasons:** {row.get('explanations', '')}")
            st.markdown(f"**Risk flags:** {row.get('risk_flags', '') or 'none'}")
            for label, column in [("RSI(2)", "rsi"), ("Z-score", "zscore20"),
                                  ("IBS", "ibs"), ("Beta", "beta")]:
                pct = analytics.percentile_context(history[column], row.get(column))
                if pct is not None:
                    st.metric(
                        f"{label} today",
                        _fmt_num(row.get(column), 2),
                        help=f"Lower than {1 - pct:.0%} of its own history"
                             if column in {"rsi", "zscore20", "ibs"} else None,
                    )
                    if column in {"rsi", "zscore20", "ibs"}:
                        st.caption(f"Lower than {1 - pct:.0%} of days in its history.")
            st.metric("Eligible today", "YES ★" if row.get("eligible") else "no")
            if row.get("filter_failures"):
                st.caption(f"Filter failures: {row['filter_failures']}")

    st.subheader("Quality & earnings guardrails")
    record = None
    if ctx.fundamentals_provider is not None:
        record = ctx.fundamentals_provider.get_fundamentals(
            ticker, ctx.as_of.date()
        )
    config = ctx.config
    checks = []
    fields = [
        ("Profit margin", getattr(record, "profit_margin", None), "pct",
         f">= {config.quality_min_profit_margin:.0%}"),
        ("Return on equity", getattr(record, "roe", None), "pct",
         f">= {config.quality_min_roe:.0%}"),
        ("Debt / equity", getattr(record, "debt_to_equity", None), "num",
         f"<= {config.quality_max_debt_to_equity:.1f}"),
        ("Free cash flow", getattr(record, "free_cash_flow", None), "money",
         "> 0" if config.quality_require_positive_fcf else "any"),
        ("Revenue growth", getattr(record, "revenue_growth", None), "pct", "info"),
        ("Return on assets", getattr(record, "roa", None), "pct", "info"),
    ]
    for label, value, kind, threshold in fields:
        if value is None:
            shown, status = "unknown", "unknown"
        elif kind == "pct":
            shown, status = _fmt_pct(value), "known"
        elif kind == "money":
            shown, status = f"${value:,.0f}", "known"
        else:
            shown, status = _fmt_num(value), "known"
        checks.append({"check": label, "value": shown,
                       "threshold": threshold, "status": status})
    st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)
    if record is None:
        st.caption("Quality is **unknown**: no point-in-time fundamentals "
                   "on/before this date. Unknown is shown honestly, never "
                   "guessed — and variant G will not buy it.")
    else:
        st.caption(f"Fundamentals as of {record.as_of} "
                   f"(source: {record.source}). Status today: "
                   f"**{row.get('quality_status', 'unknown')}** — "
                   f"{row.get('quality_reasons', '')}")
    earnings_date = None
    if ctx.earnings_provider is not None:
        earnings_date = ctx.earnings_provider.next_earnings_date(
            ticker, ctx.as_of.date()
        )
    if earnings_date is None:
        st.caption("Next earnings: **unknown** (no cached date). Unknown "
                   "earnings never veto — check manually before buying.")
    else:
        days = (earnings_date - ctx.as_of.date()).days
        st.caption(f"Next earnings: **{earnings_date}** (in {days} days). "
                   f"Variant H vetoes entries within "
                   f"{config.earnings_veto_days} days.")


# --------------------------------------------------------------------------
# Backtest tear sheet page
# --------------------------------------------------------------------------

def _backtest_controls(ctx: Context, key_prefix: str):
    dates = pd.DatetimeIndex(sorted(ctx.prices["date"].unique())) \
        if len(ctx.prices) else pd.DatetimeIndex([])
    default_start = (
        dates[min(320, max(0, len(dates) - 60))].date() if ctx.demo and len(dates)
        else date(2015, 1, 1)
    )
    default_end = dates[-1].date() if len(dates) else date.today()
    cols = st.columns(4)
    start = cols[0].date_input("Backtest start", default_start,
                               key=f"{key_prefix}_start")
    end = cols[1].date_input("Backtest end", default_end, key=f"{key_prefix}_end")
    slippage = cols[2].number_input("Slippage (bps/side)", value=5.0,
                                    min_value=0.0, key=f"{key_prefix}_slip")
    use_split = cols[3].checkbox("In/out-of-sample split", value=True,
                                 key=f"{key_prefix}_split_on")
    split = None
    if use_split and start < end:
        midpoint = start + (end - start) / 2
        split = st.date_input("Split date (in-sample before, out-of-sample after)",
                              midpoint, key=f"{key_prefix}_split")
    return start, end, float(slippage), split


def backtest_page(ctx: Context) -> None:
    st.header(f"Backtest tear sheet — variant {ctx.variant_name}")
    if _need_data(ctx):
        return
    start, end, slippage, split = _backtest_controls(ctx, "bt")
    if st.button("Run backtest", type="primary"):
        with st.spinner(f"Running variant {ctx.variant_name}…"):
            st.session_state["last_backtest_key"] = (
                ctx.demo, ctx.universe_name, ctx.variant_name, str(start),
                str(end), slippage, str(split),
            )
            _run_backtest_cached(ctx, ctx.variant_name, start, end, slippage, split)
    key = st.session_state.get("last_backtest_key")
    cache = st.session_state.get("backtest_cache", {})
    result: BacktestResult | None = cache.get(key) if key else None
    if result is None:
        st.info("Choose dates and run the backtest. Warm-up history before "
                "the start date feeds the 200-day SMA and momentum; it is "
                "never traded on.")
        return
    for warning in result.warnings:
        st.warning(warning)
    m = result.metrics
    tiles = st.columns(4)
    tiles[0].metric("CAGR", _fmt_pct(m.get("cagr")),
                    delta=f"benchmark {_fmt_pct(m.get('benchmark_cagr'))}")
    tiles[1].metric("Sharpe", _fmt_num(m.get("sharpe")),
                    delta=f"Sortino {_fmt_num(m.get('sortino'))}")
    tiles[2].metric("Max drawdown", _fmt_pct(m.get("max_drawdown")),
                    delta=f"benchmark {_fmt_pct(m.get('benchmark_max_drawdown'))}")
    tiles[3].metric("Expectancy / trade",
                    _fmt_pct(m.get("expectancy_per_trade"), 2),
                    delta=f"win rate {_fmt_pct(m.get('win_rate'), 0)} · "
                          f"{int(m.get('num_trades') or 0)} trades")
    tiles = st.columns(4)
    tiles[0].metric("Total return", _fmt_pct(m.get("total_return")),
                    delta=f"excess {_fmt_pct(m.get('excess_total_return'))}")
    tiles[1].metric("Alpha (ann.) / beta",
                    f"{_fmt_pct(m.get('alpha_annualized'))} / {_fmt_num(m.get('beta'))}")
    tiles[2].metric("Avg exposure", _fmt_pct(m.get("avg_exposure"), 0),
                    delta=f"avg hold {_fmt_num(m.get('avg_hold_days'), 1)}d")
    tiles[3].metric("Rank IC", _fmt_num(m.get("rank_ic"), 3),
                    delta="score vs 5d forward return")

    periods = analytics.drawdown_periods(result.equity, top_n=5)
    log_scale = st.checkbox("Log equity scale (equal % moves = equal height)",
                            value=False, key="bt_log")
    show_chart(
        charts.equity_chart(result.equity, benchmark_name=ctx.benchmark_ticker,
                            variant_name=f"Variant {ctx.variant_name}",
                            log_scale=log_scale, drawdown_periods=periods),
        "Blue must beat grey dashed after costs; the dotted line shows "
        "what friction ate. Red bands are the five worst drawdowns.",
        result.equity, key="bt_equity",
    )
    show_chart(charts.underwater_chart(result.equity),
               "Depth and duration below the peak — the pain you would "
               "have had to sit through without quitting.",
               key="bt_underwater")
    if len(periods):
        st.subheader("Worst drawdown periods")
        st.dataframe(periods, use_container_width=True, hide_index=True)
    show_chart(charts.rolling_chart(analytics.rolling_stats(result.equity)),
               "Steady lines = robust; Sharpe that only existed in one "
               "regime, or beta drifting far from expectation, is a warning.",
               key="bt_rolling")
    show_chart(charts.monthly_heatmap(
                   analytics.monthly_returns(result.equity),
                   "Which months made or lost money?"),
               "Green-blue clusters in calm markets and deep red in "
               "crashes would mean the strategy is secretly long beta.",
               key="bt_monthly")
    show_chart(charts.yearly_bars(analytics.yearly_returns(result.equity)),
               "One heroic year carrying everything is luck until proven "
               "otherwise.", key="bt_yearly")
    show_chart(charts.sector_area_chart(result.sector_exposure),
               "Cash (pale) is idle capital made visible; one sector "
               "dominating means correlated dip risk.",
               key="bt_sector")
    show_chart(charts.holdings_turnover_chart(result.equity),
               "Short holds mean high turnover — costs and taxes matter "
               "more than the model suggests.", key="bt_holdings")

    st.subheader("Trade diagnostics")
    show_chart(charts.trade_pnl_histogram(result.trades),
               "Expectancy (dashed) is the average trade; win rate alone "
               "says nothing about size of wins vs losses.",
               result.trades, key="bt_pnl_hist")
    show_chart(charts.trade_log_chart(result.trades),
               "Clusters of losses in one period point at regime risk, "
               "not bad luck per trade.", key="bt_trade_log")
    show_chart(charts.exit_reason_chart(result.trades),
               "Most exits should be bounces (close above SMA5 / RSI "
               "recovered); many disaster stops means entries are knives.",
               key="bt_exits")
    show_chart(charts.hold_return_scatter(result.trades),
               "If returns decay with hold length, the time stop is doing "
               "its job.", key="bt_hold")
    show_chart(charts.contribution_chart(
                   analytics.trade_contribution(result.trades, "ticker"), "ticker"),
               "One ticker carrying the P&L is concentration, not edge.",
               key="bt_contrib_ticker")
    show_chart(charts.contribution_chart(
                   analytics.trade_contribution(result.trades, "sector"), "sector"),
               "Sector concentration shows where correlated panics hit.",
               key="bt_contrib_sector")

    if result.split_metrics:
        st.subheader("In-sample vs out-of-sample")
        split_frame = pd.DataFrame(result.split_metrics).T
        st.dataframe(split_frame, use_container_width=True)
        st.caption("Takeaway: out-of-sample is the honest half. A big "
                   "in-sample edge that vanishes out-of-sample is overfitting.")

    st.subheader("Share / save")
    st.download_button(
        "Download standalone HTML tear sheet",
        data=tearsheet_html(result, demo=ctx.demo),
        file_name=f"dipbuyer_tearsheet_{ctx.variant_name}_{ctx.universe_name}.html",
        mime="text/html",
    )
    if ctx.demo:
        st.caption("Saving runs is disabled in DEMO mode so synthetic "
                   "results never pollute the real database.")
    elif st.button("Save run to database"):
        run_id = Storage(DATA_DIR / "dipbuyer.db").save_run(
            result, reports_dir=DATA_DIR / "reports"
        )
        st.success(f"Saved run {run_id}")


# --------------------------------------------------------------------------
# Signal Lab page
# --------------------------------------------------------------------------

def _signal_snapshots(ctx: Context) -> pd.DataFrame:
    """Snapshot history for follow-through: demo-generated or saved real."""
    if ctx.demo:
        frames = [_demo_history("C"), _demo_history("GH")]
        return pd.concat(frames, ignore_index=True)
    db_path = DATA_DIR / "dipbuyer.db"
    if not db_path.exists():
        return pd.DataFrame()
    return Storage(db_path).load_all_snapshots(universe=ctx.universe_name)


def signal_lab_page(ctx: Context) -> None:
    st.header("Signal Lab — is the signal itself real?")
    if _need_data(ctx):
        return
    st.caption(
        "Separate from portfolio results: this grades the *ranking*. "
        "Forward returns use only fully matured windows; immature "
        "snapshots are excluded, never extrapolated."
    )
    snapshots = _signal_snapshots(ctx)
    if len(snapshots) == 0:
        st.info(
            "No saved snapshots yet. Run `dipbuyer scan` on different days "
            "to build history (snapshots are immutable), or switch on DEMO "
            "mode to see this page with synthetic history."
        )
        return
    variant_filter = st.multiselect(
        "Snapshot variants", sorted(snapshots["snapshot_variant"].unique()),
        default=sorted(snapshots["snapshot_variant"].unique()),
        key="lab_variants",
    )
    snapshots = snapshots[snapshots["snapshot_variant"].isin(variant_filter)]
    horizon = st.radio("Forward horizon (trading days)", [1, 3, 5, 10],
                       index=2, horizontal=True, key="lab_horizon")
    follow = analytics.follow_through(snapshots, ctx.prices)
    matured = follow[f"fwd_{horizon}d"].notna().sum() if len(follow) else 0
    st.metric("Snapshot rows with matured window", f"{matured} of {len(follow)}",
              help="Rows whose forward window has fully elapsed in the price data.")
    if matured == 0:
        st.info("No matured forward windows yet — come back after the "
                "horizon has elapsed since the first snapshots.")
        return

    deciles = analytics.decile_forward_returns(follow, horizon)
    show_chart(charts.decile_bars(deciles, horizon),
               "Bars should rise left-to-right (monotonic). Flat or "
               "U-shaped means the score does not rank future returns.",
               deciles, key="lab_deciles")
    show_chart(charts.decile_violin(follow, horizon),
               "Wide violins = noisy outcomes even when means differ; "
               "judge the mean against the spread.",
               key="lab_violin")
    ic = analytics.rank_ic_series(follow, horizon)
    show_chart(charts.ic_chart(ic, horizon),
               "Mean IC persistently above ~0.03-0.05 is a real (if "
               "modest) ranking edge; hovering at 0 is noise.",
               ic, key="lab_ic")
    cols = st.columns(2)
    with cols[0]:
        show_chart(charts.ic_histogram(ic),
                   "Most snapshots should sit right of zero.",
                   key="lab_ic_hist")
    with cols[1]:
        show_chart(charts.monthly_heatmap(
                       analytics.monthly_ic_heatmap(ic),
                       "Rank IC by month — stable or seasonal luck?",
                       value_label="Rank IC"),
                   "IC concentrated in a few months is regime luck.",
                   key="lab_ic_heat")
    eligible = snapshots[snapshots["eligible"].astype(bool)] \
        if "eligible" in snapshots else snapshots
    event = analytics.event_study(
        eligible, ctx.prices, group_column="snapshot_variant",
    )
    show_chart(charts.event_study_chart(event),
               "The mean-reversion shape: down into the signal day, "
               "recovering after. Flat after day 0 = no bounce to harvest.",
               event, key="lab_event")
    ablation = analytics.component_ablation(follow, horizon)
    show_chart(charts.ablation_chart(ablation, horizon),
               "Components with IC near/below zero are dead weight — "
               "candidates for removal, tested out-of-sample first.",
               ablation, key="lab_ablation")
    turnover = analytics.candidate_turnover(snapshots)
    show_chart(charts.turnover_chart(turnover),
               "High churn + low autocorrelation = the list is mostly "
               "noise reshuffling; some churn is normal for 2-day RSI.",
               turnover, key="lab_turnover")


# --------------------------------------------------------------------------
# Compare page
# --------------------------------------------------------------------------

def compare_page(ctx: Context) -> None:
    st.header("Compare variants — landscapes, not leaderboards")
    if _need_data(ctx):
        return
    variant_names = list(ctx.variants)
    chosen = st.multiselect(
        "Variants to run", variant_names,
        default=[v for v in ["C", "G", "H", "GH"] if v in variant_names],
        key="compare_variants",
    )
    start, end, slippage, split = _backtest_controls(ctx, "cmp")
    if st.button("Run selected variants", type="primary", disabled=not chosen):
        progress = st.progress(0.0, text="Running variants…")
        for i, name in enumerate(chosen):
            _run_backtest_cached(ctx, name, start, end, slippage, split)
            progress.progress((i + 1) / len(chosen),
                              text=f"Variant {name} done ({i + 1}/{len(chosen)})")
        st.session_state["compare_done"] = (
            ctx.demo, ctx.universe_name, tuple(chosen), str(start), str(end),
            slippage, str(split),
        )
    done = st.session_state.get("compare_done")
    cache = st.session_state.get("backtest_cache", {})
    results: dict[str, BacktestResult] = {}
    if done and done[0] == ctx.demo and done[1] == ctx.universe_name:
        for name in done[2]:
            key = (ctx.demo, ctx.universe_name, name, done[3], done[4],
                   done[5], done[6])
            if key in cache:
                results[name] = cache[key]
    if not results:
        st.info("Pick variants and run them. Each variant is cached for "
                "the session, so re-opening this page is instant.")
    else:
        metrics_by_variant = {k: r.metrics for k, r in results.items()}
        show_chart(
            charts.small_multiples_equity(
                {k: r.equity for k, r in results.items()},
                benchmark_name=ctx.benchmark_ticker,
            ),
            "Same axes, same benchmark: judge the path (drawdowns, "
            "flat stretches), not just the endpoint.",
            key="cmp_multiples",
        )
        show_chart(charts.risk_return_scatter(metrics_by_variant),
                   "Up-and-left is better. A variant far from its siblings "
                   "is suspicious until it survives out-of-sample.",
                   pd.DataFrame(metrics_by_variant).T, key="cmp_risk")
        percentiles = analytics.metrics_percentiles(metrics_by_variant)
        show_chart(charts.metrics_heatmap(percentiles, metrics_by_variant),
                   "No variant wins everything. Prefer the one that is "
                   "never terrible over the one that is best once.",
                   key="cmp_heatmap")
        split_rows = []
        for name, result in results.items():
            if result.split_metrics:
                for label, metrics in result.split_metrics.items():
                    split_rows.append({"variant": name, "sample": label,
                                       **{k: metrics.get(k) for k in
                                          ("cagr", "sharpe", "max_drawdown",
                                           "expectancy_per_trade", "num_trades")}})
        if split_rows:
            st.subheader("In-sample vs out-of-sample")
            st.dataframe(pd.DataFrame(split_rows), use_container_width=True,
                         hide_index=True)
            st.caption("Takeaway: trust the out-of-sample rows; in-sample "
                       "is where overfitting hides.")

    st.subheader("Parameter landscape (sweep results)")
    sweep_path = DATA_DIR / "sweep_results.csv"
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        numeric = [c for c in sweep.columns
                   if pd.api.types.is_numeric_dtype(sweep[c])]
        if len(numeric) >= 3:
            cols = st.columns(3)
            x_col = cols[0].selectbox("X parameter", numeric, key="sweep_x")
            y_col = cols[1].selectbox("Y parameter", numeric,
                                      index=min(1, len(numeric) - 1), key="sweep_y")
            value_col = cols[2].selectbox(
                "Objective", numeric, index=len(numeric) - 1, key="sweep_value")
            matrix = analytics.sweep_landscape(sweep, x_col, y_col, value_col)
            show_chart(charts.parameter_heatmap(matrix, x_col, y_col, value_col),
                       "Broad plateau of good cells = robust region. One "
                       "glowing cell among mediocrity = curve-fitting.",
                       sweep, key="cmp_sweep")
        else:
            st.info(f"{sweep_path} exists but needs at least 3 numeric "
                    "columns (two parameters + one objective).")
    else:
        show_chart(charts.parameter_heatmap(pd.DataFrame(), "", "", ""),
                   "Sweeps arrive in Phase 5. Until then, variant "
                   "comparison above is the honest landscape.",
                   key="cmp_sweep_empty")
        st.caption(
            "Expected format when sweeps exist: `data/sweep_results.csv` "
            "with one row per parameter set, e.g. columns "
            "`rsi_entry, zscore_entry, sharpe, expectancy_per_trade`."
        )


# --------------------------------------------------------------------------
# Learn page
# --------------------------------------------------------------------------

def learn_page(ctx: Context) -> None:
    st.header("Learn — play with the pattern")
    st.markdown(
        "**The idea in one sentence:** buy good stocks after a short, "
        "sharp panic inside a long-term uptrend, then sell into the "
        "bounce a few days later. Drag the sliders and watch the "
        "signals react on a synthetic stock."
    )
    cols = st.columns(4)
    drop = cols[0].slider("Panic drop size %", 2.0, 20.0, 9.0, 0.5) / 100.0
    trend = cols[1].slider("Uptrend %/day", -0.2, 0.4, 0.15, 0.05) / 100.0
    vol = cols[2].slider("Daily volatility %", 0.4, 3.5, 1.2, 0.1) / 100.0
    seed = cols[3].number_input("Random seed", value=7, step=1)
    prices = synthetic_path(drop_pct=drop, trend_pct_per_day=trend,
                            volatility=vol, seed=int(seed))
    indicators = compute_indicator_frame(prices, None, ctx.config.rsi_period)
    trades = analytics.path_trades(indicators, ctx.config)
    show_chart(
        charts.stock_chart(indicators, "DEMO (synthetic)", trades, lookback=300),
        "Entry needs RSI(2) < 10 and z < -1.5 while above the 200-day "
        "line. Try a negative trend: the same panic becomes a falling "
        "knife and the trend filter keeps you out of the worst of it.",
        key="learn_chart",
    )
    latest = indicators.iloc[-1]
    tiles = st.columns(4)
    tiles[0].metric("RSI(2) today", _fmt_num(latest["rsi"], 1))
    tiles[1].metric("Z-score today", _fmt_num(latest["zscore20"], 2))
    tiles[2].metric("IBS today", _fmt_num(latest["ibs"], 2))
    tiles[3].metric("Above 200-day?", "yes" if latest["above_sma200"] else "no")
    if len(trades):
        st.subheader("Trades the rules would have taken on this path")
        st.dataframe(trades, use_container_width=True, hide_index=True)

        st.subheader("Anatomy of a trade — step through it")
        trade_idx = st.selectbox(
            "Trade", range(len(trades)),
            format_func=lambda i: (
                f"{trades.iloc[i]['entry_date'].date()} → "
                f"{trades.iloc[i]['exit_date'].date()} "
                f"({trades.iloc[i]['return_pct']:+.1%}, "
                f"{trades.iloc[i]['exit_reason']})"
            ),
            key="learn_trade",
        )
        trade = trades.iloc[trade_idx]
        window = indicators[
            (indicators["date"] >= trade["entry_signal_date"] - pd.Timedelta(days=7))
            & (indicators["date"] <= trade["exit_date"] + pd.Timedelta(days=7))
        ].reset_index(drop=True)
        step = st.slider("Day in the trade window", 0, len(window) - 1, 0,
                         key="learn_step")
        day_row = window.iloc[step]
        step_cols = st.columns(5)
        step_cols[0].metric("Date", str(pd.Timestamp(day_row["date"]).date()))
        step_cols[1].metric("Close", _fmt_num(day_row["close"]))
        step_cols[2].metric("RSI(2)", _fmt_num(day_row["rsi"], 1))
        step_cols[3].metric("Z-score", _fmt_num(day_row["zscore20"], 2))
        step_cols[4].metric("IBS", _fmt_num(day_row["ibs"], 2))
        phase = (
            "Signal day: rules fire at this close; fill is tomorrow's open."
            if day_row["date"] == trade["entry_signal_date"] else
            "Entry fill at this open." if day_row["date"] == trade["entry_date"] else
            "Exit fill at this open." if day_row["date"] == trade["exit_date"] else
            "Holding: waiting for bounce (close > SMA5), time stop, or disaster stop."
            if trade["entry_date"] <= day_row["date"] <= trade["exit_date"] else
            "Outside the trade."
        )
        st.caption(f"**{phase}** Exit reason: {trade['exit_reason']}.")
    else:
        st.info("No trades on this path with variant "
                f"{ctx.variant_name} rules — deepen the drop or strengthen "
                "the uptrend.")

    st.subheader("Glossary — every term on every page")
    glossary_cols = st.columns(2)
    for i, (term, definition) in enumerate(GLOSSARY.items()):
        with glossary_cols[i % 2]:
            with st.expander(term):
                st.markdown(definition)
    st.markdown(
        "### Honest warnings\n"
        "Backtests warn about survivorship bias unless constituents are "
        "point-in-time. Fundamentals are current snapshots stamped with "
        "their fetch date, so variant G history is mostly 'unknown' "
        "until snapshots accumulate. Free Yahoo data, modeled costs, "
        "and short holds mean spreads and taxes matter. "
        "**Research/paper only — not financial advice.**"
    )


# --------------------------------------------------------------------------
# Main: linked sidebar parameters + page routing
# --------------------------------------------------------------------------

def _build_context(demo: bool, universe_name: str, variant_name: str,
                   as_of: pd.Timestamp) -> Context:
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    config = variants[variant_name]
    indicators = _indicators(demo, universe_name, config.rsi_period)
    snapshot = _snapshot(demo, universe_name, variant_name,
                         str(as_of.date()))
    if demo:
        data = _demo()
        return Context(
            demo=True, universe_name="demo",
            benchmark_ticker=data.benchmark_ticker,
            min_dollar_volume=data.min_dollar_volume,
            prices=data.prices, benchmark_prices=data.benchmark_prices,
            constituents=data.constituents,
            fundamentals_provider=data.fundamentals_provider,
            earnings_provider=data.earnings_provider,
            variants=variants, variant_name=variant_name, as_of=as_of,
            indicators=indicators, snapshot=snapshot,
        )
    prices, benchmark, universe = _real_prices(universe_name)
    return Context(
        demo=False, universe_name=universe_name,
        benchmark_ticker=universe.benchmark,
        min_dollar_volume=universe.min_dollar_volume,
        prices=prices, benchmark_prices=benchmark,
        constituents=universe.constituents,
        fundamentals_provider=CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv"),
        earnings_provider=CachedEarningsProvider(DATA_DIR / "earnings.csv"),
        variants=variants, variant_name=variant_name, as_of=as_of,
        indicators=indicators, snapshot=snapshot,
    )


def main() -> None:
    st.set_page_config(page_title="Mean Reversion Buyer", layout="wide")
    st.title("Mean Reversion Buyer — buy the dip, sell the bounce")
    st.caption("Research / paper only. Not financial advice. No live trading.")

    if "demo" not in st.session_state:
        st.session_state["demo"] = not _has_real_cache()
    with st.sidebar:
        st.header("Linked parameters")
        demo = st.toggle("DEMO mode (synthetic data)", key="demo",
                         help="Fictional universe so every page works "
                              "offline. Never mixed with real caches.")
        universe_name = st.selectbox(
            "Universe", ["sp500", "nasdaq100", "us", "tsx"],
            key="universe", disabled=demo,
            help="Ignored in DEMO mode (synthetic universe)." if demo else None,
        )
        variants = load_variants(CONFIG_DIR / "variants.yaml")
        variant_name = st.selectbox(
            "Variant", list(variants),
            index=list(variants).index("C"), key="variant",
            help="One complete rule set. G = +quality, H = +earnings veto.",
        )
        st.caption(variants[variant_name].description)

    # As-of bounds depend on the data actually loaded.
    if demo:
        all_dates = pd.DatetimeIndex(sorted(_demo().prices["date"].unique()))
    else:
        prices, _benchmark, _universe = _real_prices(universe_name)
        all_dates = pd.DatetimeIndex(sorted(prices["date"].unique())) \
            if len(prices) else pd.DatetimeIndex([pd.Timestamp.today()])
    with st.sidebar:
        as_of_date = st.date_input(
            "As-of date (scanner)", value=all_dates[-1].date(),
            min_value=all_dates[0].date(), max_value=all_dates[-1].date(),
            key="as_of",
        )
    as_of = pd.Timestamp(as_of_date)
    ctx = _build_context(demo, universe_name, variant_name, as_of)

    tickers = sorted(ctx.constituents["ticker"].astype(str).unique()) \
        if len(ctx.constituents) else []
    if tickers and st.session_state.get("ticker") not in tickers:
        candidates = ranked_candidates(ctx.snapshot) if len(ctx.snapshot) else []
        st.session_state["ticker"] = (
            str(candidates.iloc[0]["ticker"]) if len(candidates) else tickers[0]
        )
    with st.sidebar:
        ticker = st.selectbox("Ticker (Stock detail)", tickers, key="ticker") \
            if tickers else None
        page = st.radio("Page", PAGES, key="page")
        st.caption(
            "Parameters above are linked: change variant/date/ticker once "
            "and every page follows."
        )

    if demo:
        st.warning(f"**{DEMO_LABEL}.** Every number on this page is "
                   "simulated. Switch DEMO off in the sidebar for real "
                   "cached data.")
    if page == "Today":
        today_page(ctx)
    elif page == "Stock detail":
        stock_page(ctx, ticker or "")
    elif page == "Backtest":
        backtest_page(ctx)
    elif page == "Signal Lab":
        signal_lab_page(ctx)
    elif page == "Signal Tracking":
        render_signal_tracking_page(ctx, DATA_DIR)
    elif page == "Compare":
        compare_page(ctx)
    else:
        learn_page(ctx)


if __name__ == "__main__":
    main()
