"""Streamlit dashboard (local only, no auth yet).

Thin UI over the engine: all logic lives in dipbuyer modules.
Run with:  streamlit run src/dipbuyer/app.py
Data comes from the local CSV cache; use the CLI to download first:
  dipbuyer download-data --universe sp500
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dipbuyer.backtest import run_backtest
from dipbuyer.config import default_config_dir, load_variants
from dipbuyer.data.cache import PriceCache
from dipbuyer.data.fundamentals import (
    CachedEarningsProvider,
    CachedFundamentalsProvider,
)
from dipbuyer.metrics import drawdown_series
from dipbuyer.portfolio import regime_exposure, target_weights
from dipbuyer.scoring import ranked_candidates, select_candidates
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.storage import Storage
from dipbuyer.universe import load_universe

CONFIG_DIR = default_config_dir()
DATA_DIR = Path("data")

LEARN_TEXT = """
### The idea in one sentence
Buy good stocks after a short, sharp panic inside a long-term uptrend,
then sell into the bounce a few days later.

### The signals, in plain English
- **RSI(2)** — how one-sided the last two days were. Below 10 means almost
  all selling: short-term panic. This is the entry trigger.
- **Z-score vs 20-day mean** — how far price has stretched below its recent
  average, in standard deviations. Below -1.5 is a real stretch, not noise.
- **200-day SMA filter** — only buy dips in stocks that are still in a
  long-term uptrend. This is what stops us catching falling knives.
- **6-1 momentum** — the stock was a winner over the last ~6 months
  (skipping the most recent month). Good stock, bad week.
- **IBS** — where today's close sits in today's range. Closing near the low
  (IBS < 0.2) is a weak close that has tended to bounce.
- **Volume spike / down streak** — capitulation clues: forced or emotional
  selling tends to snap back; informed selling (bad news) often doesn't.
- **ATR** — how far the stock typically moves in a day. Used to size
  positions so each trade risks roughly the same dollars.
- **Beta** — sensitivity to the market. Beta 1.5 ≈ moves 1.5% when the
  market moves 1%. A risk dial, not a quality score.
- **Alpha** — return left over after accounting for market exposure. It
  grades the strategy after the fact; it is not a buy signal.
- **Sharpe / Sortino** — return per unit of volatility / downside volatility.
- **Max drawdown** — worst peak-to-trough fall. The number that decides
  whether you can actually stick with a strategy.
- **Rank IC** — did higher-scored candidates actually do better over the
  next 5 days? Near 0 means the ranking adds nothing.
- **Quality filter (variant G)** — profitable, not over-levered, positive
  free cash flow, from point-in-time fundamentals. Unknown quality is
  shown as unknown and is not buyable under G.
- **Earnings veto (variant H)** — no entries within 5 days of earnings,
  and open positions exit before the report. A drop into earnings is a
  coin flip, not a dip.
- **Point-in-time constituents** — backtests only enter tickers that were
  index members that day, when the constituent file has effective dates.

### Exit rules
Sell on the first of: close back above the 5-day average, RSI(2) recovered
above 70, 5 trading days held, or the disaster stop. Short holds only —
if it hasn't bounced in a week, the thesis was wrong.

### Honest warnings
Backtests warn about survivorship bias unless the constituent file has
point-in-time coverage for the window. Fundamentals are current snapshots
stamped with their fetch date, so variant G history is mostly "unknown"
until snapshots accumulate. Free Yahoo data, modeled costs, short holds
mean spreads and taxes matter. Research/paper only — not financial advice.
"""


@st.cache_data(show_spinner=False)
def _cached_prices(universe_name: str) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    universe = load_universe(universe_name, CONFIG_DIR)
    cache = PriceCache(DATA_DIR / "cache")
    return cache.load(universe.tickers), cache.load([universe.benchmark]), universe


def _need_data(prices: pd.DataFrame, universe_name: str) -> bool:
    if len(prices) == 0:
        st.warning(
            "No cached prices yet. From the repo root run:\n\n"
            f"`dipbuyer download-data --universe {universe_name}`"
        )
        return True
    return False


def scanner_page() -> None:
    st.header("Scanner — today's dip candidates")
    universe_name = st.selectbox("Universe", ["sp500", "nasdaq100", "us", "tsx"])
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    variant_name = st.selectbox("Variant", list(variants), index=list(variants).index("C"))
    config = variants[variant_name]
    prices, benchmark, universe = _cached_prices(universe_name)
    if _need_data(prices, universe_name):
        return
    indicators = compute_indicator_frame(prices, benchmark, config.rsi_period)
    min_dv = config.min_dollar_volume or universe.min_dollar_volume
    snapshot = snapshot_for_date(
        indicators, universe.constituents, config, min_dv,
        fundamentals_provider=CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv"),
        earnings_provider=CachedEarningsProvider(DATA_DIR / "earnings.csv"),
    )
    candidates = ranked_candidates(snapshot)
    selected = select_candidates(candidates, config, slots=config.max_positions)
    bench_close = (
        benchmark.sort_values("date").set_index("date")["adj_close"]
        if len(benchmark) else pd.Series(dtype=float)
    )
    exposure = regime_exposure(bench_close, config)
    st.caption(
        f"{len(candidates)} eligible candidates · regime exposure {exposure:.0%} · "
        f"constituents as_of {universe.as_of} (seed list — refresh before real use)"
    )
    if len(selected):
        selected = selected.assign(
            weight=target_weights(selected, config, exposure).to_numpy()
        )
        st.dataframe(
            selected[
                ["rank", "ticker", "name", "sector", "score", "weight", "close",
                 "rsi", "zscore20", "explanations", "risk_flags"]
            ],
            use_container_width=True,
        )
    else:
        st.info("No candidates today. Cash is a position.")
    with st.expander("Full universe snapshot"):
        st.dataframe(snapshot, use_container_width=True)


def backtest_page() -> None:
    st.header("Backtest")
    universe_name = st.selectbox("Universe", ["sp500", "nasdaq100", "us", "tsx"], key="bt_u")
    variants = load_variants(CONFIG_DIR / "variants.yaml")
    variant_name = st.selectbox("Variant", list(variants), index=list(variants).index("C"),
                                 key="bt_v")
    col1, col2, col3 = st.columns(3)
    start = col1.date_input("Start", date(2015, 1, 1))
    end = col2.date_input("End", date.today())
    slippage = col3.number_input("Slippage (bps/side)", value=5.0, min_value=0.0)
    if not st.button("Run backtest"):
        return
    prices, benchmark, universe = _cached_prices(universe_name)
    if _need_data(prices, universe_name):
        return
    from dataclasses import replace

    config = replace(variants[variant_name], slippage_bps=float(slippage))
    result = run_backtest(
        prices, universe.constituents, config,
        universe_name=universe.name, benchmark_ticker=universe.benchmark,
        benchmark_prices=benchmark, min_dollar_volume=universe.min_dollar_volume,
        start=start, end=end,
        fundamentals_provider=CachedFundamentalsProvider(DATA_DIR / "fundamentals.csv"),
        earnings_provider=CachedEarningsProvider(DATA_DIR / "earnings.csv"),
    )
    for warning in result.warnings:
        st.caption(warning)
    equity = result.equity.set_index("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity["equity"], name=f"Variant {variant_name}"))
    fig.add_trace(go.Scatter(x=equity.index, y=equity["benchmark_equity"],
                             name=universe.benchmark))
    fig.update_layout(title="Equity vs benchmark", yaxis_title="Equity ($)")
    st.plotly_chart(fig, use_container_width=True)

    dd = drawdown_series(equity["equity"])
    fig_dd = go.Figure(go.Scatter(x=dd.index, y=dd * 100, fill="tozeroy", name="Drawdown %"))
    fig_dd.update_layout(title="Drawdown", yaxis_title="%")
    st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("Metrics")
    st.dataframe(
        pd.Series(result.metrics, name="value").to_frame(), use_container_width=True
    )
    st.subheader(f"Trades ({len(result.trades)})")
    st.dataframe(result.trades, use_container_width=True)
    if st.button("Save run"):
        run_id = Storage(DATA_DIR / "dipbuyer.db").save_run(
            result, reports_dir=DATA_DIR / "reports"
        )
        st.success(f"Saved run {run_id}")


def variants_page() -> None:
    st.header("Saved runs — variant leaderboard")
    db_path = DATA_DIR / "dipbuyer.db"
    if not db_path.exists():
        st.info("No saved runs yet. Run a backtest (CLI or Backtest page) and save it.")
        return
    runs = Storage(db_path).list_runs()
    if len(runs) == 0:
        st.info("No saved runs yet.")
        return
    st.dataframe(runs, use_container_width=True)
    st.caption(
        "Compare variants on expectancy, drawdown, and Rank IC — not win rate alone. "
        f"Warm-up note: backtests need ~{timedelta(days=450).days} days of history "
        "before the start date for the 200-day SMA and momentum."
    )


def main() -> None:
    st.set_page_config(page_title="dipbuyer", layout="wide")
    st.title("dipbuyer — mean-reversion dip scanner")
    st.caption("Research / paper only. Not financial advice. No live trading.")
    page = st.sidebar.radio("Page", ["Scanner", "Backtest", "Variants", "Learn"])
    if page == "Scanner":
        scanner_page()
    elif page == "Backtest":
        backtest_page()
    elif page == "Variants":
        variants_page()
    else:
        st.markdown(LEARN_TEXT)


if __name__ == "__main__":
    main()
