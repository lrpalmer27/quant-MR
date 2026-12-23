"""Streamlit page: Signal Tracking — did the signals actually work?

Layout + wiring only; all math lives in dipbuyer.signal_tracking (pure
pandas). DEMO mode shows clearly labelled synthetic example signals built
from the demo universe and never reads the real journal; real mode reads
``data/signal_journal.jsonl`` plus the local price cache.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dipbuyer.data.cache import PriceCache
from dipbuyer.signal_tracking import (
    SignalJournal,
    SignalRecord,
    default_journal_path,
    evaluate_signals,
    filter_records,
    make_record,
    price_path,
    scorecard,
)

# (ticker, side, source, trading days before the demo end date)
_DEMO_SIGNALS = [
    ("ORBT", "buy", "live_forward", 1),
    ("CRBN", "buy", "live_forward", 4),
    ("DIAG", "buy", "live_forward", 12),
    ("WEAR", "sell", "live_forward", 9),
    ("NWND", "buy", "backtest", 70),
    ("QBIT", "buy", "backtest", 45),
    ("SOLR", "sell", "backtest", 38),
    ("BNKO", "buy", "backtest", 25),
    ("SHOP", "buy", "manual", 6),
    ("GOLD", "sell", "manual", 15),
]


def demo_signal_records(prices: pd.DataFrame, benchmark: str) -> list[SignalRecord]:
    """Synthetic example signals on demo tickers, relative to the last bar.

    Deterministic, fictional, and strategy-labelled DEMO so they can never
    be mistaken for real forward evidence.
    """
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    records: list[SignalRecord] = []
    for ticker, side, source, days_ago in _DEMO_SIGNALS:
        if days_ago >= len(dates):
            continue
        signal_day = dates[-1 - days_ago].date()
        records.append(
            make_record(
                strategy_id="DEMO@synthetic",
                variant="DEMO",
                universe="demo",
                ticker=ticker,
                side=side,
                signal_date=signal_day,
                source=source,
                benchmark=benchmark,
                notes="Synthetic DEMO example signal — not real performance.",
                recorded_at=f"{signal_day.isoformat()}T21:00:00+00:00",
            )
        )
    return records


def _pct_column(label: str) -> st.column_config.NumberColumn:
    return st.column_config.NumberColumn(label, format="percent")


def _path_chart(path: pd.DataFrame, record: SignalRecord) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=path["trading_days_since_signal"], y=path["ticker_index"],
        mode="lines+markers", name=f"{record.ticker} (entry = 100)",
    ))
    if path["benchmark_index"].notna().any():
        fig.add_trace(go.Scatter(
            x=path["trading_days_since_signal"], y=path["benchmark_index"],
            mode="lines", name=f"{record.benchmark} benchmark (entry = 100)",
            line={"dash": "dash", "color": "grey"},
        ))
    fig.add_hline(y=100, line_dash="dot")
    fig.update_layout(
        title=(
            f"{record.side.upper()} {record.ticker} on {record.signal_date} "
            f"[{record.source}] — price path since the signal"
        ),
        xaxis_title="Trading days since signal",
        yaxis_title="Indexed price (entry = 100)",
        height=420,
    )
    return fig


def render_signal_tracking_page(ctx, data_dir: Path = Path("data")) -> None:
    """Render the page for the viewer's linked context (duck-typed)."""
    st.header("Signal Tracking — when we said buy/sell, what happened next?")
    st.markdown(
        "Every journaled signal is scored at +1/3/5/10/20/60 trading days "
        "against its benchmark. **Live-forward** signals (recorded before "
        "the outcome was known) are the only true forward test; "
        "**backtest** signals are backfilled history and are always shown "
        "separately. Sell signals score positive when price falls "
        "(avoided loss). Pending horizons have no return yet — nothing is "
        "extrapolated."
    )

    if ctx.demo:
        records = demo_signal_records(ctx.prices, ctx.benchmark_ticker)
        prices = pd.concat([ctx.prices, ctx.benchmark_prices], ignore_index=True)
        st.info(
            "DEMO mode: synthetic example signals on fictional tickers. "
            "The real journal is not read in DEMO mode."
        )
    else:
        journal_path = default_journal_path(data_dir)
        records = SignalJournal(journal_path).load()
        if not records:
            st.info(
                f"No signals journaled yet (`{journal_path}` is empty or "
                "missing). Start the forward test after today's close:\n\n"
                "```bash\n"
                "dipbuyer download-data --universe sp500\n"
                "dipbuyer signals record-scan --universe sp500 --variant C\n"
                "# backfill history for comparison (labelled, not forward):\n"
                "dipbuyer signals record-backtest --universe sp500 "
                "--variant C --start 2020-01-01\n"
                "dipbuyer signals report\n"
                "```\n\n"
                "Then come back here as horizons mature. See "
                "`docs/SIGNAL_TRACKING.md`."
            )
            return
        tickers = sorted(
            {r.ticker for r in records} | {r.benchmark for r in records}
        )
        cached = PriceCache(data_dir / "cache").load(tickers)
        prices = pd.concat(
            [ctx.prices, ctx.benchmark_prices, cached], ignore_index=True
        ).drop_duplicates(subset=["date", "ticker"], keep="last")

    col_source, col_side, col_strategy = st.columns(3)
    sources = col_source.multiselect(
        "Source", ["live_forward", "backtest", "manual"],
        default=["live_forward", "backtest", "manual"], key="st_sources",
    )
    sides = col_side.multiselect(
        "Side", ["buy", "sell"], default=["buy", "sell"], key="st_sides",
    )
    strategies = sorted({r.strategy_id for r in records})
    chosen_strategies = col_strategy.multiselect(
        "Strategy", strategies, default=strategies, key="st_strategies",
    )
    records = filter_records(
        records, sources=sources, sides=sides, strategies=chosen_strategies
    )
    if not records:
        st.warning("No signals match those filters.")
        return

    evaluation = evaluate_signals(records, prices)
    card = scorecard(evaluation.horizons)
    signals = evaluation.signals

    live = signals[signals["source"] == "live_forward"]
    matured_5d = evaluation.horizons[
        (evaluation.horizons["horizon"] == 5)
        & (evaluation.horizons["status"] == "matured")
    ]
    cols = st.columns(4)
    cols[0].metric("Signals shown", len(signals))
    cols[1].metric("Live-forward", len(live),
                   help="Recorded before the outcome was known — the only "
                        "true forward-test evidence.")
    cols[2].metric("Matured at +5d", len(matured_5d))
    cols[3].metric(
        "Open / pending",
        int(signals["status"].isin(["open", "awaiting_entry"]).sum()),
    )

    st.subheader("Scorecard — strategy × source × side × horizon")
    st.caption(
        "Expectancy = mean directed return per signal (matters more than "
        "hit rate). Excess is vs the benchmark over the identical window. "
        "Rows flagged small-sample are mostly noise until more signals "
        "mature — do not tune rules on them."
    )
    if len(card):
        st.dataframe(
            card[[
                "strategy_id", "source", "side", "horizon", "n_signals",
                "n_matured", "n_pending", "hit_rate", "expectancy",
                "median_return", "mean_excess_return", "best_return",
                "worst_return", "avg_mae", "avg_mfe", "warning",
            ]],
            use_container_width=True, hide_index=True,
            column_config={
                "hit_rate": _pct_column("Hit rate"),
                "expectancy": _pct_column("Expectancy"),
                "median_return": _pct_column("Median"),
                "mean_excess_return": _pct_column("Mean excess"),
                "best_return": _pct_column("Best"),
                "worst_return": _pct_column("Worst"),
                "avg_mae": _pct_column("Avg MAE"),
                "avg_mfe": _pct_column("Avg MFE"),
            },
        )

    st.subheader("Signals — open, pending, and matured")
    display = signals.copy()
    st.dataframe(
        display[[
            "signal_date", "side", "ticker", "strategy_id", "source",
            "entry_date", "entry_price", "last_date", "last_price",
            "elapsed_trading_days", "current_return", "status", "score",
        ]],
        use_container_width=True, hide_index=True,
        column_config={"current_return": _pct_column("Return since entry")},
    )
    no_data = signals[signals["status"] == "no_price_data"]
    if len(no_data) and not ctx.demo:
        st.warning(
            f"{len(no_data)} signal(s) have no cached price data "
            f"({', '.join(sorted(no_data['ticker'].unique()))}). Run "
            "`dipbuyer download-data` for their universe."
        )

    st.subheader("One signal's price path")
    by_id = {r.signal_id: r for r in records}
    labels = {
        r.signal_id: (
            f"{r.signal_date} {r.side.upper()} {r.ticker} "
            f"· {r.strategy_id} · {r.source}"
        )
        for r in sorted(records, key=lambda r: r.signal_date, reverse=True)
    }
    chosen_id = st.selectbox(
        "Signal", list(labels), format_func=lambda sid: labels[sid],
        key="st_signal",
    )
    record = by_id[chosen_id]
    path = price_path(record, prices)
    if len(path):
        st.plotly_chart(_path_chart(path, record), use_container_width=True)
        st.caption(
            "**Takeaway:** entry is indexed to 100; for a buy, above 100 "
            "is winning, for a sell, below 100 is winning (avoided loss). "
            "The dashed benchmark shows what doing nothing would have done."
        )
        with st.expander("Raw data behind this chart"):
            st.dataframe(path, use_container_width=True, hide_index=True)
    else:
        st.info("No price bars for this signal yet — path will appear once "
                "prices are cached.")
    if record.notes:
        st.caption(f"Notes: {record.notes}")
    st.caption(
        f"Recorded at {record.recorded_at} · entry rule "
        f"{record.entry_rule} · benchmark {record.benchmark} · "
        f"journal date {date.today().isoformat()} view. "
        "Research/paper only — not financial advice."
    )
