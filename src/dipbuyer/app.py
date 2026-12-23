"""Mean Reversion Buyer — Streamlit viewer (local only).

One question per page, answer first, details on demand.  Headline
benchmark is always the S&P 500 total return (SPY adjusted-close proxy);
QQQ/XIC/XLP are secondary context only.  Costs come from
config/costs.yaml; sidebar edits are a labelled session override.
Pages: Watchlist (main), Find new pairs, dip candidates, one stock,
backtest, ranking check, past signals, version compare, Learn.
Sidebar parameters are linked across every page.

Run: streamlit run src/dipbuyer/app.py
Package/CLI identifier remains dipbuyer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from dipbuyer import analytics, charts
from dipbuyer.backtest import BacktestResult, run_backtest
from dipbuyer.config import StrategyConfig, default_config_dir, load_variants
from dipbuyer.costs import CostModel, load_cost_model
from dipbuyer.data.cache import PriceCache
from dipbuyer.data.fundamentals import (
    CachedEarningsProvider,
    CachedFundamentalsProvider,
)
from dipbuyer.demo import demo_snapshot_history, make_demo_data, synthetic_path
from dipbuyer.portfolio import regime_exposure, target_weights
from dipbuyer.report import tearsheet_html
from dipbuyer.scoring import ranked_candidates, select_candidates
from dipbuyer.signal_tracking_page import render_signal_tracking_page
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.storage import Storage
from dipbuyer.universe import load_universe

CONFIG_DIR = default_config_dir()
DATA_DIR = Path("data")
APP_NAME = "Mean Reversion Buyer"
PAGES = [
    "Watchlist",
    "Find new pairs",
    "Buy candidates today",
    "Check one stock",
    "Would this have worked?",
    "Is the ranking real?",
    "Did past signals work?",
    "Which version is best?",
    "Can we beat the S&P by 5%?",
    "Moonshot: leveraged ETF trend",
    "Moonshot: HFEA leveraged risk parity",
    "Moonshot: crypto trend",
    "Moonshot: concentrated momentum",
    "Moonshot: short volatility",
    "Moonshot: vol-target leverage",
    "How it works",
]
PAGE_OLD_NAMES = {
    "Buy candidates today": "Today",
    "Check one stock": "Stock detail",
    "Would this have worked?": "Backtest",
    "Is the ranking real?": "Signal Lab",
    "Did past signals work?": "Signal Tracking",
    "Which version is best?": "Compare",
    "How it works": "Learn",
}
OLD_PAGE_ALIASES = {old: new for new, old in PAGE_OLD_NAMES.items()}
OLD_PAGE_ALIASES.update({"Start here": "Watchlist",
                         "Pairs: laggard vs leader": "Watchlist",
                         "Pairs": "Watchlist"})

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
    "Pair / laggard": "Two quality producers sharing a cash-flow driver "
                      "(KO/PEP). When one lags the other unusually "
                      "(ratio z beyond +/-2), the laggard is the buy "
                      "candidate — relative-value timing, not a forecast.",
    "Market-neutral": "Long the laggard, short the leader, dollar-neutral. "
                      "Isolates convergence but pays borrow + short "
                      "dividends and can break structurally. Paper only.",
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
    secondary_benchmark_ticker: str = ""
    secondary_benchmark_prices: pd.DataFrame = None  # type: ignore[assignment]
    cost_model: CostModel = None  # type: ignore[assignment]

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
    secondary = (cache.load([universe.secondary_benchmark])
                 if universe.secondary_benchmark else pd.DataFrame())
    return (cache.load(universe.tickers), cache.load([universe.benchmark]),
            secondary, universe)


def _has_real_cache() -> bool:
    cache_dir = DATA_DIR / "cache"
    return cache_dir.exists() and any(cache_dir.glob("*.csv"))


@st.cache_data(show_spinner="Computing indicators…")
def _indicators(demo: bool, universe_name: str, rsi_period: int) -> pd.DataFrame:
    if demo:
        data = _demo()
        return compute_indicator_frame(data.prices, data.benchmark_prices, rsi_period)
    prices, benchmark, _secondary, _universe = _real_prices(universe_name)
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
    _prices, _benchmark, _secondary, universe = _real_prices(universe_name)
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
                         end: date, split_date: date | None) -> BacktestResult:
    """Session-cached backtest (results are objects, not just frames)."""
    key = (ctx.demo, ctx.universe_name, variant_name, str(start), str(end),
           ctx.cost_model.config_hash(), str(split_date))
    cache: dict = st.session_state.setdefault("backtest_cache", {})
    if key not in cache:
        cache[key] = run_backtest(
            ctx.prices, ctx.constituents, ctx.variants[variant_name],
            universe_name=ctx.universe_name,
            benchmark_ticker=ctx.benchmark_ticker,
            benchmark_prices=ctx.benchmark_prices,
            min_dollar_volume=ctx.min_dollar_volume,
            start=start, end=end, split_date=split_date,
            fundamentals_provider=ctx.fundamentals_provider,
            earnings_provider=ctx.earnings_provider,
            cost_model=ctx.cost_model,
            regime_benchmark_prices=ctx.secondary_benchmark_prices,
            secondary_benchmark_ticker=ctx.secondary_benchmark_ticker,
            secondary_benchmark_prices=ctx.secondary_benchmark_prices,
        )
    return cache[key]


# --------------------------------------------------------------------------
# Shared UI helpers
# --------------------------------------------------------------------------

def show_chart(fig, takeaway: str = "", raw: pd.DataFrame | None = None,
               key: str = "") -> None:
    """One chart.  Title says it; no takeaway paragraph."""
    st.plotly_chart(fig, width="stretch", key=key or None)
    if raw is not None and len(raw):
        with st.expander("Data behind this chart"):
            st.dataframe(raw, width="stretch")


def _page_header(page: str) -> None:
    st.header(page)
    old = PAGE_OLD_NAMES.get(page)
    if old:
        st.caption(old)


def _answer(sentence: str) -> None:
    """The one-sentence answer, first and big on every page."""
    st.markdown(
        f'<div class="answer-banner">{sentence}</div>',
        unsafe_allow_html=True,
    )


def _tiles(items: list[tuple[str, str, str]]) -> None:
    """At most three big number tiles: label, value, one-line context."""
    cols = st.columns(len(items))
    for col, (label, value, context) in zip(cols, items[:3], strict=False):
        col.metric(label, value, delta=context or None)


def _next_step(text: str) -> None:
    st.markdown(f"**What to do next:** {text}")


def _details():
    return st.expander("Show details", expanded=False)


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; max-width: 1250px;}
        .answer-banner {
            font-size: 1.75rem; line-height: 1.25; font-weight: 650;
            color: #111827; border-left: 6px solid #2563EB;
            padding: 0.35rem 0 0.35rem 1rem; margin: 0.75rem 0 1.25rem 0;
        }
        [data-testid="stMetricValue"] {font-size: 2rem;}
        [data-testid="stMetric"] {
            border: 1px solid rgba(127,127,127,0.25); border-radius: 12px;
            padding: 0.75rem 1rem;
        }
        h1 {font-size: 2.4rem !important;}
        h2 {margin-top: 1.6rem !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )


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
    _answer("No real data cached yet.")
    st.code(f"dipbuyer download-data --universe {ctx.universe_name}")
    _next_step("Run that, or switch Demo on in the sidebar.")
    return True


def _selected_candidates(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """(ranked candidates, selected with weights, regime exposure)."""
    candidates = ranked_candidates(ctx.snapshot)
    regime_prices = ctx.secondary_benchmark_prices
    if regime_prices is None or len(regime_prices) == 0:
        regime_prices = ctx.benchmark_prices
    bench_close = (
        regime_prices.sort_values("date").set_index("date")["adj_close"]
        if len(regime_prices) else pd.Series(dtype=float)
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

def _ticket_panel(ctx: Context, ticker: str, price: float, *,
                  side: str = "buy", weight_default: float = 0.10,
                  convergence: float | None = None,
                  adv_shares: float | None = None,
                  key_prefix: str = "ticket") -> None:
    """Trade ticket: volume + purchase cost + break-even, live toggles."""
    from dipbuyer.sizing import TicketInputs, make_ticket, sensitivity

    current = ctx.cost_model.current() if ctx.cost_model else None
    capital = st.session_state.setdefault("ticket_capital", 1000.0)
    with st.expander(f"Trade ticket — {ticker}", expanded=True):
        cols = st.columns(4)
        capital = cols[0].number_input(
            "Account capital ($)", value=float(capital), min_value=0.0,
            step=100.0, key=f"{key_prefix}_capital")
        st.session_state["ticket_capital"] = capital
        weight_pct = cols[1].slider(
            "Position size (%)", 1.0, 25.0, weight_default * 100,
            key=f"{key_prefix}_weight")
        cost_mult = cols[2].slider(
            "Purchase-cost multiplier", 0.5, 3.0, 1.0, step=0.5,
            key=f"{key_prefix}_costmult",
            help="See how much worse the deal gets if costs are higher.")
        shares_override = cols[3].number_input(
            "Shares override (0 = auto)", value=0.0, min_value=0.0,
            key=f"{key_prefix}_shares",
            help="Lower volume: fixed commission bites harder.")
        cols = st.columns(4)
        spread_bps = cols[0].number_input(
            "Spread/slippage (bps/side)",
            value=float(current.spread_slippage_bps_per_leg_side)
            if current else 5.0, min_value=0.0, key=f"{key_prefix}_spread")
        commission = cols[1].number_input(
            "Commission ($/trade)",
            value=float(current.commission_per_trade) if current else 0.0,
            min_value=0.0, key=f"{key_prefix}_commission")
        offset_bps = cols[2].number_input(
            "Entry offset (bps vs close)", value=0.0,
            key=f"{key_prefix}_offset")
        hold_days = cols[3].number_input(
            "Hold days (borrow, shorts)", value=10, min_value=1,
            key=f"{key_prefix}_hold")
        inp = TicketInputs(
            price=price, capital=float(capital), weight=weight_pct / 100,
            shares_override=shares_override or None, side=side,
            spread_slippage_bps=float(spread_bps),
            commission_per_trade=float(commission),
            commission_per_share=float(current.commission_per_share)
            if current else 0.0,
            commission_bps=float(current.commission_bps) if current else 0.0,
            fx_bps=float(current.fx_bps)
            if current and ticker.endswith(".TO") else 0.0,
            borrow_bps_per_year=float(current.borrow_bps_per_year)
            if current else 50.0,
            hold_days=int(hold_days), cost_multiplier=float(cost_mult),
            entry_offset_bps=float(offset_bps), avg_daily_volume=adv_shares)
        ticket = make_ticket(inp, ticker=ticker,
                             convergence_move=convergence)
        st.markdown(f"**{ticket.headline}**")
        st.write(
            f"Costs: entry ${ticket.entry_cost:,.2f} + exit "
            f"${ticket.exit_cost:,.2f}"
            + (f" + borrow ${ticket.borrow_cost:,.2f}"
               if ticket.borrow_cost else "")
            + f" = ${ticket.round_trip_cost:,.2f} round trip "
              f"({ticket.cost_pct_of_position * 100:.2f}% of position). "
              f"Break-even +${ticket.break_even_per_share:,.2f}/share. "
              f"Whole shares: {ticket.whole_shares:,}.")
        if ticket.adv_pct is not None:
            warn = " ⚠ over 1% of daily volume — expect slippage." \
                if ticket.adv_pct > 1 else ""
            st.write(f"Liquidity: {ticket.adv_pct:.2f}% of 20-day avg "
                     f"daily volume.{warn}")
        rows = []
        for label, move in [("Convergence exit", convergence),
                            ("+1% move", 0.01), ("+2% move", 0.02),
                            ("+5% move", 0.05), ("Flat (time stop)", 0.0)]:
            if move is None:
                continue
            s = ticket.scenario(move)
            rows.append({"scenario": label, "gross $": round(s["gross"]),
                         "net $": round(s["net"]),
                         "net %": round(s["net_pct"] * 100, 2)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("How much worse with higher costs / lower volume "
                   "(at convergence move):")
        sens = sensitivity(inp, ticker=ticker, move=convergence or 0.02)
        st.dataframe(pd.DataFrame([{
            "scenario": r["scenario"], "shares": round(r["shares"]),
            "cost %": round(r["cost_pct"], 2),
            "net $": round(r["net_at_move"]),
            "vs current $": round(r["worse_than_current"]),
        } for r in sens]), width="stretch", hide_index=True)
        st.caption("Paper/research. Price is last close; fill would be "
                   "next open.")


def today_page(ctx: Context) -> None:
    _page_header("Buy candidates today")
    if _need_data(ctx):
        return
    candidates, selected, exposure = _selected_candidates(ctx)
    regime_prices = ctx.secondary_benchmark_prices
    if regime_prices is None or len(regime_prices) == 0:
        regime_prices = ctx.benchmark_prices
    bench_close = (
        regime_prices.sort_values("date").set_index("date")["adj_close"]
        if len(regime_prices) else pd.Series(dtype=float)
    )
    regime = analytics.regime_summary(
        ctx.snapshot, bench_close[bench_close.index <= ctx.as_of], exposure
    )
    n = len(candidates)
    _answer(
        f"{n} stock{'s' if n != 1 else ''} look oversold in uptrends today."
        if n else "No buy candidates today. Cash is a position.")
    _tiles([
        ("Candidates", str(n), f"of {regime['universe_size']} stocks"),
        ("Exposure dial", f"{exposure:.0%}", "market risk"),
        ("Above 200-day trend",
         _fmt_pct(regime["breadth_above_sma200"], 0)
         if regime["breadth_above_sma200"] is not None else "unknown",
         "breadth"),
    ])
    show_chart(charts.universe_treemap(ctx.snapshot, "score"),
               key="treemap_simple")
    if len(selected):
        top = selected.iloc[0]
        _ticket_panel(
            ctx, str(top["ticker"]), float(top.get("close", 0) or 0),
            weight_default=float(top.get("weight", 0.10) or 0.10),
            adv_shares=(float(top["avg_dollar_volume"]) / float(top["close"])
                        if top.get("close") else None),
            key_prefix=f"dip_{top['ticker']}")
    with _details():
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
            key="treemap_details",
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
                                       width="stretch",
                                       key=f"gauge_{ticker}")
                history = ctx.indicators[ctx.indicators["ticker"] == ticker]
                history = history[history["date"] <= ctx.as_of].tail(60)
                spark_col.plotly_chart(
                    charts.sparkline(history["adj_close"], "Last 60 closes"),
                    width="stretch", key=f"spark_{ticker}",
                )
                if head.button(f"Check {ticker}", key=f"open_{ticker}"):
                    st.session_state["ticker"] = ticker
                    st.session_state["page"] = "Check one stock"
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
            table[display_cols], width="stretch", hide_index=True,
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
            st.dataframe(misses, width="stretch", hide_index=True)
            st.caption("Takeaway: these teach the rules — and are tomorrow's "
                       "likely candidates if the missing piece arrives.")
        else:
            st.info("No near misses today: nothing is one filter/trigger away.")
    _next_step("Open a candidate to check it." if len(candidates) else "Nothing to do today.")


# --------------------------------------------------------------------------
# Stock detail page
# --------------------------------------------------------------------------

def stock_page(ctx: Context, ticker: str) -> None:
    _page_header("Check one stock")
    if _need_data(ctx):
        return
    history = ctx.indicators[ctx.indicators["ticker"] == ticker]
    history = history[history["date"] <= ctx.as_of]
    if len(history) == 0:
        _answer(f"No cached history for {ticker}.")
        _next_step("Pick another ticker in Advanced (sidebar).")
        return
    row_frame = ctx.snapshot[ctx.snapshot["ticker"] == ticker]
    row = row_frame.iloc[0].to_dict() if len(row_frame) else {}

    # Trade markers from any backtest already run this session.
    trades = None
    for result in st.session_state.get("backtest_cache", {}).values():
        if len(result.trades) and (result.trades["ticker"] == ticker).any():
            trades = result.trades
            break
    eligible = bool(row.get("eligible")) if row else False
    _answer(
        f"{ticker} is a buy candidate today." if eligible else
        f"{ticker} is not a buy candidate today.")
    _tiles([
        ("Score", _fmt_num(row.get("score"), 0) + " / 100", "rank today"),
        ("Stretch (RSI-2: lower = more oversold)",
         _fmt_num(row.get("rsi"), 1), "panic gauge"),
        ("Stretch (z-score: lower = more stretched)",
         _fmt_num(row.get("zscore20"), 2), "vs 20-day mean"),
    ])
    show_chart(charts.stock_chart(history, ticker, trades),
               key=f"stock_simple_{ticker}")
    with _details():
        show_chart(
            charts.stock_chart(history, ticker, trades),
            "Look for price stretched below the Bollinger band while still "
            "above the purple 200-day line, RSI(2) under 10, z under -1.5. "
            "Below the 200-day line it is a falling knife, not a dip.",
            history.tail(30),
            key=f"stock_details_{ticker}",
        )
        if trades is None:
            st.caption("No backtest trades for this ticker in this session yet — "
                       "run Would this have worked? and markers appear here.")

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
        st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)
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
    _next_step("Compare with today's candidates before acting.")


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
    cols = st.columns(3)
    start = cols[0].date_input("Start", default_start, key=f"{key_prefix}_start")
    end = cols[1].date_input("End", default_end, key=f"{key_prefix}_end")
    use_split = cols[2].checkbox("Split in/out of sample", value=True,
                                 key=f"{key_prefix}_split_on")
    split = None
    if use_split and start < end:
        midpoint = start + (end - start) / 2
        split = st.date_input("Split date (in-sample before, out-of-sample after)",
                              midpoint, key=f"{key_prefix}_split")
    return start, end, split


def backtest_page(ctx: Context) -> None:
    _page_header("Would this have worked?")
    if _need_data(ctx):
        return
    start, end, split = _backtest_controls(ctx, "bt")
    if st.button("Run backtest", type="primary"):
        with st.spinner(f"Running variant {ctx.variant_name}…"):
            st.session_state["last_backtest_key"] = (
                ctx.demo, ctx.universe_name, ctx.variant_name, str(start),
                str(end), ctx.cost_model.config_hash(), str(split),
            )
            _run_backtest_cached(ctx, ctx.variant_name, start, end, split)
    key = st.session_state.get("last_backtest_key")
    cache = st.session_state.get("backtest_cache", {})
    result: BacktestResult | None = cache.get(key) if key else None
    if result is None:
        _answer("Not run yet.")
        _next_step("Press Run backtest.")
        return
    m = result.metrics
    _answer(
        f"Version {ctx.variant_name}: {_fmt_pct(m.get('excess_cagr'))}/yr "
        f"vs S&P 500 after costs; worst fall "
        f"{_fmt_pct(m.get('max_drawdown'))}.")
    _tiles([
        ("Return / yr", _fmt_pct(m.get("cagr")),
         f"S&P 500 {_fmt_pct(m.get('benchmark_cagr'))}"),
        ("Worst fall", _fmt_pct(m.get("max_drawdown")),
         f"S&P 500 {_fmt_pct(m.get('benchmark_max_drawdown'))}"),
        ("Average trade (expectancy)",
         _fmt_pct(m.get("expectancy_per_trade"), 2),
         f"{int(m.get('num_trades') or 0)} trades"),
    ])
    show_chart(
        charts.equity_chart(result.equity, benchmark_name="S&P 500",
                            variant_name=f"Version {ctx.variant_name}"),
        key="bt_equity_simple")
    show_chart(charts.relative_chart(result.equity), key="bt_relative_simple")
    with _details():
        st.subheader("Costs")
        st.caption(
            f"Cost model v{result.cost_model_version} "
            f"({result.cost_model_hash}); benchmark {result.benchmark_label}.")
        st.dataframe(pd.DataFrame([result.cost_drag]), width="stretch",
                     hide_index=True)
        for warning in result.warnings:
            st.warning(warning)
        tiles = st.columns(4)
        tiles[0].metric("CAGR", _fmt_pct(m.get("cagr")),
                        delta=f"S&P 500 {_fmt_pct(m.get('benchmark_cagr'))}")
        tiles[1].metric("Sharpe", _fmt_num(m.get("sharpe")),
                        delta=f"Sortino {_fmt_num(m.get('sortino'))}")
        tiles[2].metric("Max drawdown", _fmt_pct(m.get("max_drawdown")),
                        delta=f"S&P 500 {_fmt_pct(m.get('benchmark_max_drawdown'))}")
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
            charts.equity_chart(result.equity, benchmark_name="S&P 500",
                                variant_name=f"Variant {ctx.variant_name}",
                                log_scale=log_scale, drawdown_periods=periods),
            "Blue must beat grey dashed after costs; the dotted line shows "
            "what friction ate. Red bands are the five worst drawdowns.",
            result.equity, key="bt_equity_details",
        )
        show_chart(charts.underwater_chart(result.equity),
                   "Depth and duration below the peak — the pain you would "
                   "have had to sit through without quitting.",
                   key="bt_underwater")
        if len(periods):
            st.subheader("Worst drawdown periods")
            st.dataframe(periods, width="stretch", hide_index=True)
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
            st.dataframe(split_frame, width="stretch")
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
    _next_step("Check the out-of-sample half in details before trusting it.")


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
    _page_header("Is the ranking real?")
    if _need_data(ctx):
        return
    snapshots = _signal_snapshots(ctx)
    if len(snapshots) == 0:
        _answer("No saved snapshots yet.")
        st.code("dipbuyer scan")
        _next_step("Run scans on different days, or switch Demo on.")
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
    if matured == 0:
        _answer("Too early to judge.")
        _next_step("Come back after the forward window finishes.")
        return

    deciles = analytics.decile_forward_returns(follow, horizon)
    ic = analytics.rank_ic_series(follow, horizon)
    mean_ic = float(ic["rank_ic"].mean()) if len(ic) and "rank_ic" in ic else float("nan")
    verdict = ("Yes, modestly." if mean_ic >= 0.03 else
               "Not proven yet." if mean_ic > 0 else "No — looks like noise.")
    _answer(f"{verdict} Ranking quality (Rank IC: higher = better ranking) "
            f"averages {_fmt_num(mean_ic, 3)}.")
    _tiles([
        ("Ranking quality (Rank IC)", _fmt_num(mean_ic, 3), "0 = noise"),
        ("Horizon", f"{horizon} days", "forward return"),
        ("Matured rows", f"{matured:,}", f"of {len(follow):,}"),
    ])
    show_chart(charts.decile_bars(deciles, horizon), key="lab_deciles_simple")
    with _details():
        show_chart(charts.decile_bars(deciles, horizon),
                   "Bars should rise left-to-right (monotonic). Flat or "
                   "U-shaped means the score does not rank future returns.",
                   deciles, key="lab_deciles_details")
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
    _next_step("Trust it only if details stay positive out of sample.")


# --------------------------------------------------------------------------
# Compare page
# --------------------------------------------------------------------------

def compare_page(ctx: Context) -> None:
    _page_header("Which version is best?")
    if _need_data(ctx):
        return
    variant_names = list(ctx.variants)
    chosen = st.multiselect(
        "Variants to run", variant_names,
        default=[v for v in ["C", "G", "H", "GH"] if v in variant_names],
        key="compare_variants",
    )
    start, end, split = _backtest_controls(ctx, "cmp")
    if st.button("Run selected variants", type="primary", disabled=not chosen):
        progress = st.progress(0.0, text="Running variants…")
        for i, name in enumerate(chosen):
            _run_backtest_cached(ctx, name, start, end, split)
            progress.progress((i + 1) / len(chosen),
                              text=f"Variant {name} done ({i + 1}/{len(chosen)})")
        st.session_state["compare_done"] = (
            ctx.demo, ctx.universe_name, tuple(chosen), str(start), str(end),
            ctx.cost_model.config_hash(), str(split),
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
        _answer("Not run yet.")
        _next_step("Pick versions and press Run.")
        return
    metrics_by_variant = {k: r.metrics for k, r in results.items()}
    best_name = max(
        results,
        key=lambda name: (
            results[name].metrics.get("excess_cagr")
            if results[name].metrics.get("excess_cagr") is not None
            else float("-inf")))
    best = results[best_name].metrics
    _answer(
        f"Version {best_name} leads: {_fmt_pct(best.get('excess_cagr'))}/yr "
        f"vs S&P 500 after costs.")
    _tiles([
        ("Best version", best_name, "by excess return"),
        ("Excess / yr vs S&P 500", _fmt_pct(best.get("excess_cagr")), "after costs"),
        ("Worst fall", _fmt_pct(best.get("max_drawdown")), "best version"),
    ])
    show_chart(
        charts.small_multiples_equity(
            {k: r.equity for k, r in results.items()},
            benchmark_name="S&P 500"),
        key="cmp_multiples_simple")
    with _details():

        show_chart(
            charts.small_multiples_equity(
                {k: r.equity for k, r in results.items()},
                benchmark_name="S&P 500",
            ),
            "Same axes, same benchmark: judge the path (drawdowns, "
            "flat stretches), not just the endpoint.",
            key="cmp_multiples_details",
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
            st.dataframe(pd.DataFrame(split_rows), width="stretch",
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
    _next_step("Prefer the version that is never terrible in details.")


# --------------------------------------------------------------------------
# Learn page
# --------------------------------------------------------------------------

def learn_page(ctx: Context) -> None:
    _page_header("How it works")
    cols = st.columns(4)
    drop = cols[0].slider("Panic drop size %", 2.0, 20.0, 9.0, 0.5) / 100.0
    trend = cols[1].slider("Uptrend %/day", -0.2, 0.4, 0.15, 0.05) / 100.0
    vol = cols[2].slider("Daily volatility %", 0.4, 3.5, 1.2, 0.1) / 100.0
    seed = cols[3].number_input("Random seed", value=7, step=1)
    prices = synthetic_path(drop_pct=drop, trend_pct_per_day=trend,
                            volatility=vol, seed=int(seed))
    indicators = compute_indicator_frame(prices, None, ctx.config.rsi_period)
    trades = analytics.path_trades(indicators, ctx.config)
    latest = indicators.iloc[-1]
    _answer("Buy a good stock after a sharp panic in an uptrend; sell the bounce.")
    _tiles([
        ("Stretch (RSI-2: lower = more oversold)",
         _fmt_num(latest["rsi"], 1), "entry below 10"),
        ("Stretch (z-score: lower = more stretched)",
         _fmt_num(latest["zscore20"], 2), "entry below -1.5"),
        ("Above 200-day trend?",
         "yes" if latest["above_sma200"] else "no", "falling-knife guard"),
    ])
    show_chart(
        charts.stock_chart(indicators, "DEMO (synthetic)", trades, lookback=300),
        key="learn_chart_simple")
    with _details():
        show_chart(
            charts.stock_chart(indicators, "DEMO (synthetic)", trades, lookback=300),
            "Entry needs RSI(2) < 10 and z < -1.5 while above the 200-day "
            "line. Try a negative trend: the same panic becomes a falling "
            "knife and the trend filter keeps you out of the worst of it.",
            key="learn_chart_details",
        )
        latest = indicators.iloc[-1]
        tiles = st.columns(4)
        tiles[0].metric("RSI(2) today", _fmt_num(latest["rsi"], 1))
        tiles[1].metric("Z-score today", _fmt_num(latest["zscore20"], 2))
        tiles[2].metric("IBS today", _fmt_num(latest["ibs"], 2))
        tiles[3].metric("Above 200-day?", "yes" if latest["above_sma200"] else "no")
        if len(trades):
            st.subheader("Trades the rules would have taken on this path")
            st.dataframe(trades, width="stretch", hide_index=True)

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
    _next_step("Try a negative trend: the guard should keep you out.")


# --------------------------------------------------------------------------
# Pairs page (Phase 3)
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _demo_pairs():
    from dipbuyer.pairs import make_demo_pair_data

    return make_demo_pair_data()


def _watchlist_data(ctx: Context):
    """(entries, prices, fundamentals, earnings) for watchlist/explore."""
    from dipbuyer.pairs import load_pairs, load_pairs_config, pair_names
    from dipbuyer.watchlist import WatchlistEntry, load_watchlist, seed_watchlist

    config = load_pairs_config(CONFIG_DIR / "value-pairs.yaml")
    if ctx.demo:
        prices, pairs, fundamentals = _demo_pairs()
        entries = [WatchlistEntry(p.group, p.ticker_a, p.ticker_b)
                   for p in pairs]
        return config, entries, prices, fundamentals, None
    entries = load_watchlist(CONFIG_DIR / "watchlist.csv")
    if not entries:
        entries = seed_watchlist(
            CONFIG_DIR / "watchlist.csv",
            load_pairs(CONFIG_DIR / config.pairs_file))
    entries = [e for e in entries if e.status == "tracked"]
    pairs = [e.to_pair_def() for e in entries]
    prices = PriceCache(DATA_DIR / "cache").load(
        [*pair_names(pairs), "SPY", "XLP"])
    fundamentals = CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv")
    earnings = CachedEarningsProvider(DATA_DIR / "earnings.csv")
    return config, entries, prices, fundamentals, earnings


def _record_move(pair_id: str, previous_status: str) -> None:
    st.session_state["last_move"] = (pair_id, previous_status)


def _undo_button() -> None:
    """One-click undo for the last promote/demote in this session."""
    last = st.session_state.get("last_move")
    if not last:
        return
    pair_id, previous = last
    if st.button(f"Undo last move ({pair_id})", key="undo_move"):
        from dipbuyer.watchlist import set_status

        set_status(CONFIG_DIR / "watchlist.csv", pair_id, previous)
        st.session_state.pop("last_move", None)
        st.toast(f"{pair_id} moved back ({previous}).")
        st.rerun()


def watchlist_page(ctx: Context) -> None:
    """Main page: every watched matched pair checked, opportunities first."""
    import math

    from dipbuyer.pairs import build_panels, pairs_scan, spread_series, zscore_series
    from dipbuyer.watchlist import SHELVED_NOTE, classify_watchlist

    _page_header("Watchlist")
    st.write("Matched pairs of similar quality companies — beverages, "
             "waste, rails, payments and more — checked for one leg "
             "getting unusually cheap vs the other.")
    config, entries, prices, fundamentals, earnings = _watchlist_data(ctx)
    if len(prices) == 0:
        _answer("No pair prices cached yet.")
        st.code("dipbuyer watchlist scan")
        _next_step("Run that once to download prices, or switch Demo on.")
        return
    pairs = [e.to_pair_def() for e in entries]
    scan = classify_watchlist(
        pairs_scan(prices, pairs, config,
                   fundamentals_provider=fundamentals,
                   earnings_provider=earnings, earnings_known=False),
        entries)
    opps = scan[scan["plain_status"] == "OPPORTUNITY"]
    _answer(f"{len(opps)} buy/sell opportunit"
            f"{'y' if len(opps) == 1 else 'ies'} across your "
            f"{len(scan)} watched pairs today.")
    _tiles([
        ("Opportunities", str(len(opps)), "buy laggard / sell leader"),
        ("Watched pairs", str(len(scan)), "all checked"),
        ("Last checked", str(scan["last_checked"].iloc[0]) if len(scan) else "n/a",
         "latest close"),
    ])
    st.caption(SHELVED_NOTE)
    # Trade tickets for opportunities: volume + cost + break-even.
    if len(opps):
        from dipbuyer.pairs import spread_series as _spread
        from dipbuyer.sizing import TicketInputs, convergence_move, make_ticket

        panels = build_panels(prices)
        current = ctx.cost_model.current() if ctx.cost_model else None
        for _, row in opps.iterrows():
            pair = next(p for p in pairs if p.pair_id == row["pair"])
            spread = _spread(panels, pair)
            conv = convergence_move(
                float(row["z"]), config.z_exit,
                float(spread.tail(config.z_window_days).std()))
            for ticker, side, weight in [(row["laggard"], "buy", 0.10),
                                         (row["leader"], "sell", 0.05)]:
                if not panels.has(ticker):
                    continue
                price = float(panels.close[ticker].dropna().iloc[-1])
                adv = float(panels.volume[ticker].tail(20).mean())
                inp = TicketInputs(
                    price=price, weight=weight, side=side,
                    spread_slippage_bps=float(
                        current.spread_slippage_bps_per_leg_side)
                    if current else 5.0,
                    commission_per_trade=float(current.commission_per_trade)
                    if current else 0.0,
                    borrow_bps_per_year=float(current.borrow_bps_per_year)
                    if current else 50.0,
                    avg_daily_volume=adv or None)
                ticket = make_ticket(inp, ticker=ticker,
                                     convergence_move=conv)
                st.markdown(f"**{row['pair']} — {ticket.headline}**")
                _ticket_panel(ctx, ticker, price, side=side,
                              weight_default=weight, convergence=conv,
                              adv_shares=adv or None,
                              key_prefix=f"wl_{row['pair']}_{ticker}")
    _undo_button()
    for group, chunk in scan.groupby("group", sort=False):
        st.subheader(group)
        for _, row in chunk.iterrows():
            cols = st.columns([2, 3, 4, 2])
            cols[0].write(f"**{row['pair']}**")
            cols[1].write(f"{row['plain_status']}\n\n{row['action']}")
            cols[2].write(f"{row['why']} (checked {row['last_checked']})")
            if cols[3].button("Move back to Explore",
                              key=f"demote_{row['pair']}",
                              disabled=ctx.demo):
                from dipbuyer.watchlist import demote

                demote(CONFIG_DIR / "watchlist.csv", row["pair"])
                _record_move(row["pair"], "tracked")
                st.toast(f"{row['pair']} moved to Explore pool.")
                st.rerun()
    with _details():
        selected = st.selectbox("One pair in detail",
                                [p.pair_id for p in pairs],
                                key="watchlist_detail")
        pair = next(p for p in pairs if p.pair_id == selected)
        panels = build_panels(prices)
        if panels.has(pair.ticker_a) and panels.has(pair.ticker_b):
            spread = spread_series(panels, pair)
            frame = pd.DataFrame({
                "date": panels.dates,
                "ratio": [math.exp(v) if pd.notna(v) else float("nan")
                          for v in spread],
                "z": zscore_series(spread, config.z_window_days),
            }).tail(750)
            show_chart(
                charts.pair_ratio_chart(
                    frame, selected, z_entry=config.z_entry,
                    z_exit=config.z_exit, z_break=config.z_break_stop),
                "Opportunity = fresh cross past ±2σ in a qualified pair.",
                raw=frame.tail(60), key="watchlist_ratio")
        st.subheader("Pair research (arm comparison, shelved sleeve)")
        pairs_page(ctx, embedded=True)
    _next_step("Opportunities first above; add new pairs on Find new pairs.")


def explore_page(ctx: Context) -> None:
    """Find new matched pairs; one click moves them to the main tracker."""
    from dipbuyer.pair_discovery import (
        discover_pairs,
        load_discovery_config,
        load_discovery_universe,
        load_preregistered_pairs,
        make_demo_discovery_data,
    )
    from dipbuyer.watchlist import (
        add_to_watchlist,
        demote,
        load_candidate_pool,
        load_watchlist,
        promote,
        set_status_many,
    )

    _page_header("Find new pairs")
    st.write("Candidate matched pairs. One click tracks a pair on the "
             "main Watchlist page; moves are reversible.")
    _undo_button()
    entries = load_watchlist(CONFIG_DIR / "watchlist.csv")
    status_by_key = {e.key: e.status for e in entries}
    pool = load_candidate_pool(CONFIG_DIR)

    def track_button(pair_id, group, a, b, *, source, note="",
                     exploratory_until=""):
        key = frozenset((a, b))
        if status_by_key.get(key) == "tracked":
            st.write("✓ On main tracker")
            if st.button("Remove", key=f"remove_{pair_id}",
                         disabled=ctx.demo):
                demote(CONFIG_DIR / "watchlist.csv", pair_id)
                _record_move(pair_id, "tracked")
                st.toast(f"{pair_id} moved back to Explore.")
                st.rerun()
        elif st.button("＋ Track on main page", key=f"track_{pair_id}",
                       disabled=ctx.demo):
            if key in status_by_key:
                promote(CONFIG_DIR / "watchlist.csv", pair_id)
            else:  # candidate-pool file / discovery: materialize + track
                add_to_watchlist(
                    CONFIG_DIR / "watchlist.csv", group=group,
                    ticker_a=a, ticker_b=b, source=source, note=note,
                    exploratory_until=exploratory_until, status="tracked")
            _record_move(pair_id, "explore")
            st.toast(f"{pair_id} now tracked on the main page.")
            st.rerun()

    # Candidate pool (demoted pairs + config/candidate-pairs.csv drops).
    if pool:
        st.subheader(f"Candidate pool ({len(pool)})")
        selected = []
        for e in pool:
            cols = st.columns([1, 5, 2])
            if cols[0].checkbox("Select", key=f"sel_{e.pair_id}",
                                label_visibility="collapsed"):
                selected.append(e.pair_id)
            cols[1].write(f"**{e.pair_id}** ({e.group}) — {e.source}"
                          + (f". {e.note}" if e.note else ""))
            with cols[2]:
                track_button(e.pair_id, e.group, e.ticker_a, e.ticker_b,
                             source=e.source, note=e.note,
                             exploratory_until=e.exploratory_until)
        if st.button(f"Track selected ({len(selected)})",
                     key="track_selected",
                     disabled=ctx.demo or not selected):
            # Materialize candidate-file rows first, then one bulk write.
            for e in pool:
                if e.pair_id in selected and e.key not in status_by_key:
                    add_to_watchlist(
                        CONFIG_DIR / "watchlist.csv", group=e.group,
                        ticker_a=e.ticker_a, ticker_b=e.ticker_b,
                        source=e.source, note=e.note,
                        exploratory_until=e.exploratory_until,
                        status="explore")
            set_status_many(CONFIG_DIR / "watchlist.csv", selected,
                            "tracked")
            st.toast(f"Tracking {len(selected)} pairs on the main page.")
            st.rerun()

    if st.button("Run discovery scan", key="run_discovery"):
        config = load_discovery_config(CONFIG_DIR / "pair-discovery.yaml")
        if ctx.demo:
            prices, universe, preregistered = make_demo_discovery_data()
        else:
            universe = load_discovery_universe(
                CONFIG_DIR / "discovery-universe.csv")
            preregistered = load_preregistered_pairs(
                CONFIG_DIR / "preregistered-pairs.csv") | set(status_by_key)
            tickers = sorted(universe.loc[universe["verdict"] == "pass",
                                           "ticker"])
            prices = PriceCache(DATA_DIR / "cache").load(tickers)
            if len(prices) == 0:
                st.code("dipbuyer discover")
                _next_step("Run that once to download prices, or use Demo.")
                return
        with st.spinner("Checking combinations…"):
            st.session_state["discovery_report"] = discover_pairs(
                prices, universe, preregistered, config, demo=ctx.demo)
    report = st.session_state.get("discovery_report")
    if report is None:
        _answer("Candidate pool above; press Run discovery scan for more.")
        from dipbuyer.published_pairs import render_published_pairs_section

        render_published_pairs_section(CONFIG_DIR, DATA_DIR, demo=ctx.demo)
        _next_step("Tracked pairs are checked daily on the Watchlist page.")
        return
    d = report["denominator"]
    candidates = report["candidates"]
    _answer(f"{len(candidates)} new candidate pairs "
            f"({d['combinations_tested']} combinations tested, "
            f"{d['passed_gates']} passed).")
    _tiles([
        ("Combinations tested", str(d["combinations_tested"]), "denominator"),
        ("Passed gates", str(d["passed_gates"]), "incl. already watched"),
        ("Confirm after", report["earliest_confirmation_date"],
         "exploratory until then"),
    ])
    if not candidates:
        st.write("No new candidates passed. That is a valid result.")
    selected = []
    for c in candidates:
        pair_id = f"{c['ticker_a']}/{c['ticker_b']}"
        cols = st.columns([1, 5, 2])
        if cols[0].checkbox("Select", key=f"sel_disc_{pair_id}",
                            label_visibility="collapsed"):
            selected.append(c)
        cols[1].write(
            f"**{pair_id}** ({c['group']}) — score {c['score']:.0f}, "
            f"move together {c['correlation']:.2f}, snaps back in ~"
            f"{c['half_life_days']:.0f} days. {c['why']}")
        with cols[2]:
            track_button(pair_id, c["group"], c["ticker_a"], c["ticker_b"],
                         source="discovery",
                         note=f"discovery score {c['score']:.0f}",
                         exploratory_until=report["earliest_confirmation_date"])
    if candidates and st.button(f"Track selected ({len(selected)})",
                                key="track_selected_discovery",
                                disabled=ctx.demo or not selected):
        for c in selected:
            add_to_watchlist(
                CONFIG_DIR / "watchlist.csv", group=c["group"],
                ticker_a=c["ticker_a"], ticker_b=c["ticker_b"],
                source="discovery",
                exploratory_until=report["earliest_confirmation_date"],
                note=f"discovery score {c['score']:.0f}",
                status="explore")
        set_status_many(
            CONFIG_DIR / "watchlist.csv",
            [f"{c['ticker_a']}/{c['ticker_b']}" for c in selected],
            "tracked")
        st.toast(f"Tracking {len(selected)} pairs on the main page.")
        st.rerun()
    if ctx.demo:
        st.caption("Demo candidates are fictional; tracking is disabled.")
    from dipbuyer.published_pairs import render_published_pairs_section

    render_published_pairs_section(CONFIG_DIR, DATA_DIR, demo=ctx.demo)
    _next_step("Tracked pairs are checked daily on the Watchlist page.")


def pairs_page(ctx: Context, embedded: bool = False) -> None:
    """Value-producer pairs: scan, ratio/z chart, arm comparison.

    Same engine as `dipbuyer pairs-scan / pairs-backtest / pairs-compare`
    (one workflow, two speeds): this page runs local subsets; publishing
    runs the full workflow. Nothing web-only.
    """
    from dipbuyer.pairs import (
        build_panels,
        load_pairs,
        load_pairs_config,
        pair_names,
        pairs_scan,
        run_pairs_compare,
        spread_series,
        zscore_series,
    )

    if not embedded:
        _page_header("Pairs: laggard vs leader")
    config = load_pairs_config(CONFIG_DIR / "value-pairs.yaml")
    if ctx.demo:
        prices, pairs, fundamentals = _demo_pairs()
        earnings = None
        earnings_known = False
        st.caption("Demo pairs are fictional — not evidence.")
    else:
        pairs = load_pairs(CONFIG_DIR / config.pairs_file)
        cache = PriceCache(DATA_DIR / "cache")
        prices = cache.load([*pair_names(pairs), "SPY", "XLP"])
        fundamentals = CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv")
        earnings = CachedEarningsProvider(DATA_DIR / "earnings.csv")
        earnings_known = False
        if len(prices) == 0:
            _answer("No pair prices cached yet.")
            st.code("dipbuyer pairs-compare")
            _next_step("Run that, or switch Demo on.")
            return
    scan = pairs_scan(prices, pairs, config,
                      fundamentals_provider=fundamentals,
                      earnings_provider=earnings,
                      earnings_known=earnings_known)
    signals_now = scan[scan["signal"]] if "signal" in scan else scan.iloc[0:0]
    result_now = st.session_state.get("pairs_result")
    if result_now is not None:
        _answer(f"Verdict: {result_now.verdict.get('verdict', 'not run')}.")
        lo2 = result_now.arms.get("P-LO2")
        mn1 = result_now.arms.get("P-MN1")
        _tiles([
            ("Long-only laggard (P-LO2)",
             _fmt_pct(lo2.metrics.get("excess_cagr")) if lo2 else "n/a",
             "excess/yr vs S&P 500"),
            ("Market-neutral (P-MN1)",
             _fmt_pct(mn1.metrics.get("excess_cagr")) if mn1 else "n/a",
             "excess/yr vs S&P 500"),
            ("Signals today", str(len(signals_now)), "confirmed + unconfirmed"),
        ])
        show_chart(
            charts.pairs_equity_chart(
                {a: r.equity for a, r in result_now.arms.items()},
                benchmark_equity=result_now.benchmark_equity),
            key="pairs_equity_simple")
    else:
        _answer(
            f"{len(signals_now)} pair signal{'s' if len(signals_now) != 1 else ''} today."
            if len(signals_now) else "No pair signal today.")
        _tiles([
            ("Signals", str(len(signals_now)), "today"),
            ("Qualified pairs",
             str(int(scan["qualified"].sum())) if "qualified" in scan else "n/a",
             f"of {len(scan)}"),
            ("Benchmark", "S&P 500", "headline"),
        ])
        top = scan.iloc[0] if len(scan) else None
        if top is not None:
            pair0 = next((p for p in pairs if p.pair_id == top["pair"]), pairs[0])
            panels0 = build_panels(prices)
            if panels0.has(pair0.ticker_a) and panels0.has(pair0.ticker_b):
                spread0 = spread_series(panels0, pair0)
                frame0 = pd.DataFrame({
                    "date": panels0.dates,
                    "ratio": [float(__import__("math").exp(v))
                              if pd.notna(v) else float("nan") for v in spread0],
                    "z": zscore_series(spread0, config.z_window_days),
                }).tail(750)
                show_chart(
                    charts.pair_ratio_chart(
                        frame0, pair0.pair_id, z_entry=config.z_entry,
                        z_exit=config.z_exit, z_break=config.z_break_stop),
                    key="pair_ratio_simple")
    with _details():
        st.subheader("Today's pairs — who is stretched, and is it confirmed?")
        st.dataframe(scan[["pair", "group", "qualified", "z", "laggard",
                           "signal", "status"]], width="stretch")
        signals = scan[scan["signal"]]
        if len(signals):
            st.subheader("Open signal candidates")
            for _, row in signals.iterrows():
                st.write(f"**{row['pair']}** ({row['status']}): {row['explanation']}")
        else:
            st.caption("No pair is beyond the entry band today. Cash is a position.")
        with st.expander("Raw scan data"):
            st.dataframe(scan, width="stretch")

        pair_ids = [pair.pair_id for pair in pairs]
        selected = st.selectbox("Pair detail", pair_ids, key="pair_detail")
        pair = next(p for p in pairs if p.pair_id == selected)
        panels = build_panels(prices)
        if panels.has(pair.ticker_a) and panels.has(pair.ticker_b):
            spread = spread_series(panels, pair)
            frame = pd.DataFrame({
                "date": panels.dates,
                "ratio": [float(__import__("math").exp(v)) if pd.notna(v)
                          else float("nan") for v in spread],
                "z": zscore_series(spread, config.z_window_days),
            }).tail(750)
            show_chart(
                charts.pair_ratio_chart(frame, selected, z_entry=config.z_entry,
                                        z_exit=config.z_exit,
                                        z_break=config.z_break_stop),
                "Entry needs a fresh cross beyond +/-2 in a qualified pair; "
                "exit near +/-0.5, break stop at +/-3.5 disables the pair.",
                raw=frame.tail(60), key="pair_ratio_details")

        st.subheader("Arm comparison (local subset vs full workflow)")
        arm_choice = st.multiselect(
            "Arms to run", ["A0", "A1", "P-LO1", "P-LO2", "P-MN1", "P-MN2"],
            default=["A0", "P-LO2", "P-MN1"], key="pair_arms",
            help="A1 (dip-buying control) is the slow one on long history.")
        if st.button("Run pairs backtest", key="run_pairs"):
            with st.spinner("Running pairs workflow…"):
                result = run_pairs_compare(
                    prices, pairs, config, arms=tuple(arm_choice),
                    fundamentals_provider=fundamentals,
                    earnings_provider=earnings, earnings_known=earnings_known,
                    cost_model=ctx.cost_model)
            st.session_state["pairs_result"] = result
        result = st.session_state.get("pairs_result")
        if result is not None:
            rows = []
            for arm, arm_result in result.arms.items():
                m = arm_result.metrics
                rows.append({
                    "arm": arm, "trades": m.get("num_trades"),
                    "expectancy": m.get("expectancy_per_trade"),
                    "sharpe": m.get("sharpe"), "max_drawdown": m.get("max_drawdown"),
                    "cagr": m.get("cagr"),
                    "gross_exposure": m.get("avg_gross_exposure"),
                    "net_exposure": m.get("avg_net_exposure"),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch")
            show_chart(
                charts.pairs_equity_chart(
                    {a: r.equity for a, r in result.arms.items()},
                    benchmark_equity=result.benchmark_equity),
                "Same events for P-LO2/P-MN1 isolate the short leg; A0/A1 are "
                "the do-nothing and dip-buying controls.",
                key="pairs_equity_details")
            all_trades = pd.concat(
                [r.trades for r in result.arms.values() if len(r.trades)],
                ignore_index=True) if any(
                    len(r.trades) for r in result.arms.values()) else pd.DataFrame()
            show_chart(
                charts.leg_attribution_chart(all_trades),
                "If the vermillion short-leg bars are mostly negative, the "
                "short leg is rent, not edge.",
                raw=all_trades.head(100) if len(all_trades) else None,
                key="pairs_legs")
            if len(result.comparisons):
                st.subheader("Primary comparisons (bootstrap CIs)")
                st.dataframe(result.comparisons, width="stretch")
            st.subheader("Vs S&P 500 + costs")
            st.caption(f"{result.benchmark_label}; cost model "
                       f"v{result.cost_model_version} ({result.cost_model_hash}).")
            st.dataframe(pd.DataFrame(result.benchmark_metrics).T,
                         width="stretch")
            st.dataframe(result.cost_drag, width="stretch", hide_index=True)
            st.dataframe(result.cost_sensitivity, width="stretch",
                         hide_index=True)
            st.subheader(f"Verdict: {result.verdict.get('verdict', '')}")
            for check in result.verdict.get("checks", []):
                st.write(f"- {check}")
            for warning in result.warnings:
                st.caption(warning)
    _next_step("Run the arm comparison in details before believing it.")


# --------------------------------------------------------------------------
# Main: linked sidebar parameters + page routing
# --------------------------------------------------------------------------

def _build_context(demo: bool, universe_name: str, variant_name: str,
                   as_of: pd.Timestamp, cost_model: CostModel) -> Context:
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
            secondary_benchmark_ticker="",
            secondary_benchmark_prices=pd.DataFrame(),
            cost_model=cost_model,
        )
    prices, benchmark, secondary, universe = _real_prices(universe_name)
    return Context(
        demo=False, universe_name=universe_name,
        benchmark_ticker=universe.benchmark,
        min_dollar_volume=universe.min_dollar_volume,
        prices=prices, benchmark_prices=benchmark,
        constituents=universe.constituents,
        fundamentals_provider=CachedFundamentalsProvider(
            DATA_DIR / "fundamentals.csv"),
        earnings_provider=CachedEarningsProvider(DATA_DIR / "earnings.csv"),
        variants=variants, variant_name=variant_name, as_of=as_of,
        indicators=indicators, snapshot=snapshot,
        secondary_benchmark_ticker=universe.secondary_benchmark,
        secondary_benchmark_prices=secondary,
        cost_model=cost_model,
    )


def hurdle_page(ctx: Context) -> None:
    """Answer-first: recursive search vs the +5pp excess hurdle."""
    import json as _json

    _page_header("Can we beat the S&P by 5%?")
    path = CONFIG_DIR / "search-results.json"
    if not path.exists():
        _answer("Not run yet — run `dipbuyer search` locally.")
        _next_step("Run the search, then reload this page.")
        return
    result = _json.loads(path.read_text(encoding="utf-8"))
    hurdle = float(result.get("hurdle_pp", 5.0))
    finalists = result.get("finalists", [])
    if result.get("verdict_clears"):
        _answer("Yes on validate and the locked test — paper-trade first.")
    else:
        _answer(f"No. Nothing clears +{hurdle:g}pp/yr excess on validate "
                "AND the locked test.")
    if finalists:
        best = finalists[0]
        _tiles([
            ("Best validate excess",
             f"{best['validate']['excess_pp']:+.2f}pp/yr",
             f"hurdle +{hurdle:g}pp"),
            ("Best locked-test excess",
             f"{best['test']['excess_pp']:+.2f}pp/yr",
             "2023-latest, untouched during search"),
            ("Trials logged", str(result.get("trials_evaluated", "?")),
             "denominator visible"),
        ])
        st.write(f"Best config: `{best['describe']}`")
        rows = [{
            "Config": r["describe"],
            "Train excess pp": round(r["train"]["excess_pp"], 2),
            "Validate excess pp": round(r["validate"]["excess_pp"], 2),
            "TEST excess pp": round(r["test"]["excess_pp"], 2),
            "Validate max DD": f"{r['validate']['max_dd']:.1%}",
            "Trades": r["trades_total"],
        } for r in finalists]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        with st.expander("Show details"):
            st.caption("Folds: train 2010-2019, validate 2020-2022, "
                       "test 2023-latest locked during selection. "
                       "Survivorship bias: today's pair list. "
                       "Full method + verdict in docs/SEARCH.md.")
            if result.get("placebo_best"):
                pl = result["placebo_best"]
                st.write(
                    f"Placebo ({pl['draws']} shifted-signal draws): "
                    f"median {pl['median_validate_excess_pp']:+.2f}pp, "
                    f"actual {pl['actual_validate_excess_pp']:+.2f}pp "
                    f"({pl['percentile']:.0f}th percentile).")
    # Trend/momentum sleeve (second search family, same hurdle).
    mpath = CONFIG_DIR / "momentum-results.json"
    if mpath.exists():
        mres = _json.loads(mpath.read_text(encoding="utf-8"))
        mfin = mres.get("finalists", [])
        st.subheader("Trend/momentum sleeve")
        if mfin:
            mb = mfin[0]
            st.write(
                f"Best finalist validate {mb['validate']['excess_pp']:+.2f}pp, "
                f"test {mb['test']['excess_pp']:+.2f}pp — clears mechanically "
                "only in hindsight stock universes (today's winners; "
                "random-pick placebo also beats SPY there). Clean "
                "sector-ETF universe: below hurdle. Not adoption "
                "evidence — paper/forward-test only. "
                "See docs/MOMENTUM.md.")
            mrows = [{
                "Config": r["describe"],
                "Train excess pp": round(r["train"]["excess_pp"], 2),
                "Validate excess pp": round(r["validate"]["excess_pp"], 2),
                "TEST excess pp": round(r["test"]["excess_pp"], 2),
            } for r in mfin]
            st.dataframe(pd.DataFrame(mrows), hide_index=True)
    _next_step("Read docs/SEARCH.md and docs/MOMENTUM.md for verdicts.")


MOONSHOT_PAGES = {
    "Moonshot: leveraged ETF trend": "lev_trend",
    "Moonshot: HFEA leveraged risk parity": "hfea",
    "Moonshot: crypto trend": "crypto",
    "Moonshot: concentrated momentum": "conc_momentum",
    "Moonshot: short volatility": "short_vol",
    "Moonshot: vol-target leverage": "vol_target",
}


def moonshot_page(ctx: Context, study: str) -> None:
    """One moonshot family: answer first, folds, ticket, what kills it."""
    import json as _json

    from dipbuyer.moonshot import STUDY_INFO

    title, plain, kills = STUDY_INFO[study]
    _page_header(title)
    path = CONFIG_DIR / "moonshot-results.json"
    if not path.exists():
        _answer("Not run yet — run `dipbuyer moonshot` locally.")
        _next_step("Run the studies, then reload this page.")
        return
    result = _json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in result["results"] if r["study"] == study]
    if not rows:
        _answer("No variants for this study yet.")
        return
    best = max(rows, key=lambda r: r["metrics"]["test"]["excess_pp"])
    m = best["metrics"]
    clears = best["clears_10pp_test"]
    _answer(
        f"{'Clears +10pp on the test fold' if clears else 'Does not clear +10pp on the test fold'}"
        f" — best: {best['name']}, test {m['test']['excess_pp']:+.1f}pp/yr, "
        f"worst fall {m['full']['max_dd']:.0%}.")
    st.write(plain)
    _tiles([
        ("Test excess", f"{m['test']['excess_pp']:+.1f}pp/yr", "bar +10pp"),
        ("Worst fall", f"{m['full']['max_dd']:.0%}",
         f"worst year {(m['full']['worst_year'] or 0):.0%}"),
        ("$1,000 became", f"${m['full']['growth_1000']:,.0f}",
         f"SPY ${m['full']['spy_growth_1000']:,.0f}"),
    ])
    st.write(f"**What kills it:** {kills}")
    table = [{
        "Variant": r["name"],
        "Train pp": round(r["metrics"]["train"]["excess_pp"], 1),
        "Validate pp": round(r["metrics"]["validate"]["excess_pp"], 1),
        "TEST pp": round(r["metrics"]["test"]["excess_pp"], 1),
        "CAGR": f"{r['metrics']['full']['cagr']:.1%}",
        "Max DD": f"{r['metrics']['full']['max_dd']:.0%}",
        "Sharpe": round(r["metrics"]["full"]["sharpe"], 2),
    } for r in rows]
    st.dataframe(pd.DataFrame(table), hide_index=True)
    st.subheader("Today's ticket ($1,000)")
    for leg in best["ticket"]:
        st.write(f"BUY {leg['shares']:.3f} shares of {leg['ticker']} "
                 f"@ ~${leg['price']:,.2f} = ${leg['dollars']:,.0f}")
    with _details():
        for r in rows:
            st.write(f"**{r['name']}** — {r['rules']} "
                     f"(from {r['start']}, turnover "
                     f"{r['metrics']['full']['turnover_total']:.0f}x, "
                     f"recovery {r['metrics']['full']['recovery_years'] or 'not yet'})")
        st.caption("Fixed published-style rules; test fold 2023-latest "
                   "seen in earlier searches. Full review: "
                   "docs/MOONSHOT.md. Paper only.")
    _next_step("Paper-track before any real money — drawdowns are real.")


def landing_page(ctx: Context) -> None:
    _page_header("Watchlist")
    _answer("Matched pairs checked daily for buy/sell opportunities.")
    st.markdown(
        "Benchmark: **S&P 500 total return** (SPY adjusted-close proxy).  \n"
        "Costs are included. Paper only — no live trading."
    )
    page_map = [
        ("Watchlist", "All watched matched pairs; opportunities first."),
        ("Find new pairs", "New candidate pairs to add to the watchlist."),
        ("Buy candidates today", "Who looks oversold now?"),
        ("Check one stock", "Dip or falling knife?"),
        ("Would this have worked?", "Backtest vs S&P 500, after costs."),
        ("Is the ranking real?", "Do top scores beat bottom scores later?"),
        ("Which version is best?", "Compare rule versions."),
        ("Can we beat the S&P by 5%?", "Recursive search vs do-nothing SPY."),
        ("Moonshot: leveraged ETF trend", "3x fund in uptrend, bills in downtrend."),
        ("Moonshot: HFEA leveraged risk parity", "3x stocks + 3x bonds."),
        ("Moonshot: crypto trend", "BTC/ETH above 200-day average only."),
        ("Moonshot: concentrated momentum", "Top 3-5 winners only."),
        ("Moonshot: short volatility", "Sell insurance, tail risk."),
        ("Moonshot: vol-target leverage", "Lever when calm, gated by trend."),
        ("Did past signals work?", "Journaled buy/sell outcomes."),
        ("How it works", "Play with the pattern; glossary."),
    ]
    for page, purpose in page_map:
        left, right = st.columns([1, 2])
        if left.button(page, key=f"landing_{page}"):
            st.session_state["page"] = page
            st.rerun()
        right.write(purpose)
    _next_step("Start with the Watchlist.")


def _sidebar_cost_model() -> CostModel:
    """Config costs by default; edits here are session-only."""
    base = load_cost_model(CONFIG_DIR / "costs.yaml")
    current = base.current()
    with st.expander("Advanced: costs + date + ticker", expanded=False):
        st.caption(
            f"Saved costs: v{base.version} ({base.config_hash()}) in "
            "config/costs.yaml. Edits below are session-only, not saved. "
            "Persist with `dipbuyer costs --set field=value`.")
        spread = st.number_input(
            "Spread/slippage (bps per leg/side)",
            value=float(current.spread_slippage_bps_per_leg_side),
            min_value=0.0, key="cost_spread")
        borrow = st.number_input(
            "Borrow (bps/year, shorts)",
            value=float(current.borrow_bps_per_year),
            min_value=0.0, key="cost_borrow")
        commission_trade = st.number_input(
            "Commission ($/trade)",
            value=float(current.commission_per_trade),
            min_value=0.0, key="cost_commission_trade")
        commission_share = st.number_input(
            "Commission ($/share)",
            value=float(current.commission_per_share),
            min_value=0.0, key="cost_commission_share")
        commission_bps = st.number_input(
            "Commission (bps of notional)",
            value=float(current.commission_bps),
            min_value=0.0, key="cost_commission_bps")
        fx = st.number_input(
            "FX (bps, CAD legs)", value=float(current.fx_bps),
            min_value=0.0, key="cost_fx")
    changes = {
        "spread_slippage_bps_per_leg_side": float(spread),
        "borrow_bps_per_year": float(borrow),
        "commission_per_trade": float(commission_trade),
        "commission_per_share": float(commission_share),
        "commission_bps": float(commission_bps),
        "fx_bps": float(fx),
    }
    if any(abs(changes[key] - getattr(current, key)) > 1e-12
           for key in changes):
        return base.with_session_override(**changes)
    return base


def main() -> None:
    st.set_page_config(page_title=APP_NAME, layout="wide")
    _inject_css()
    st.title(APP_NAME)
    st.caption("Matched pairs, checked daily. Research / paper only. "
               "Benchmark: S&P 500 total return.")

    if "demo" not in st.session_state:
        st.session_state["demo"] = not _has_real_cache()
    if st.session_state.get("page") in OLD_PAGE_ALIASES:
        st.session_state["page"] = OLD_PAGE_ALIASES[st.session_state["page"]]
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = "Watchlist"

    with st.sidebar:
        page = st.radio("Page", PAGES, key="page")
        demo = st.toggle("Demo data", key="demo",
                         help="Synthetic data. Off = real local cache.")
        universe_name = st.selectbox(
            "Universe", ["sp500", "nasdaq100", "us", "tsx"],
            key="universe", disabled=demo)
        variants = load_variants(CONFIG_DIR / "variants.yaml")
        variant_name = st.selectbox(
            "Version", list(variants),
            index=list(variants).index("C"), key="variant",
            help="One complete rule set. G = +quality, H = +earnings veto.")
        cost_model = _sidebar_cost_model()

    if demo:
        all_dates = pd.DatetimeIndex(sorted(_demo().prices["date"].unique()))
    else:
        prices, _benchmark, _secondary, _universe = _real_prices(universe_name)
        all_dates = pd.DatetimeIndex(sorted(prices["date"].unique())) \
            if len(prices) else pd.DatetimeIndex([pd.Timestamp.today()])
    with st.sidebar:
        with st.expander("Advanced: date + ticker", expanded=False):
            as_of_date = st.date_input(
                "As-of date", value=all_dates[-1].date(),
                min_value=all_dates[0].date(), max_value=all_dates[-1].date(),
                key="as_of")
    as_of = pd.Timestamp(as_of_date)
    ctx = _build_context(demo, universe_name, variant_name, as_of, cost_model)

    tickers = sorted(ctx.constituents["ticker"].astype(str).unique()) \
        if len(ctx.constituents) else []
    if tickers and st.session_state.get("ticker") not in tickers:
        candidates = ranked_candidates(ctx.snapshot) if len(ctx.snapshot) else []
        st.session_state["ticker"] = (
            str(candidates.iloc[0]["ticker"]) if len(candidates) else tickers[0]
        )
    with st.sidebar:
        with st.expander("Advanced: stock", expanded=False):
            ticker = st.selectbox("Stock", tickers, key="ticker") \
                if tickers else None

    if demo:
        st.warning("DEMO — synthetic data, not real performance.")
    if page == "Watchlist":
        watchlist_page(ctx)
    elif page == "Find new pairs":
        explore_page(ctx)
    elif page == "Buy candidates today":
        today_page(ctx)
    elif page == "Check one stock":
        stock_page(ctx, ticker or "")
    elif page == "Would this have worked?":
        backtest_page(ctx)
    elif page == "Is the ranking real?":
        signal_lab_page(ctx)
    elif page == "Did past signals work?":
        render_signal_tracking_page(ctx, DATA_DIR)
    elif page == "Which version is best?":
        compare_page(ctx)
    elif page == "Can we beat the S&P by 5%?":
        hurdle_page(ctx)
    elif page in MOONSHOT_PAGES:
        moonshot_page(ctx, MOONSHOT_PAGES[page])
    else:
        learn_page(ctx)


if __name__ == "__main__":
    main()
