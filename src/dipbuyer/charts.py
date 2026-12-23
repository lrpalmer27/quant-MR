"""Pure Plotly chart builders for the visual viewer.

Every function takes DataFrames/dicts and returns a ``plotly`` Figure;
none of them import Streamlit or touch disk/network, so they are unit
testable and reusable in notebooks and the HTML tear-sheet export.

Design rules (see visualization-plan.md):

- Each chart title is the question it answers.
- Colorblind-safe palette (Okabe-Ito inspired). Positive/negative use
  blue vs vermillion *plus* signs/labels/position — never color alone.
- Empty or degenerate input returns a labelled empty figure explaining
  what is missing, never a crash and never invented data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Okabe-Ito colorblind-safe palette.
BLUE = "#2563EB"  # one accent
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#7F7F7F"
LIGHT_GREY = "#E5E5E5"
SECTOR_COLORS = [BLUE, ORANGE, GREEN, PURPLE, SKY, VERMILLION, "#F0E442", GREY]
COMPONENT_COLORS = {
    "stretch": BLUE, "context": GREEN, "capitulation": ORANGE, "low_risk": PURPLE,
}
# Diverging scale: vermillion (bad/low) -> pale -> blue (good/high).
DIVERGING = [[0.0, VERMILLION], [0.5, "#F7F7F7"], [1.0, BLUE]]
DIVERGING_R = [[0.0, BLUE], [0.5, "#F7F7F7"], [1.0, VERMILLION]]


def _base(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 17}},
        template="plotly_white",
        height=height,
        margin={"l": 55, "r": 90, "t": 55, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="closest",
        font={"size": 13},
    )
    fig.update_xaxes(showgrid=False, nticks=6, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(127,127,127,0.15)", nticks=6,
                     zeroline=False)
    return fig


def _direct_label(fig: go.Figure, x, y, text: str, color: str) -> None:
    if x is None or y is None or pd.isna(y):
        return
    fig.add_annotation(
        x=x, y=y, text=text, showarrow=False, xanchor="left",
        xshift=6, font={"size": 12, "color": color})


def empty_fig(title: str, message: str, height: int = 300) -> go.Figure:
    """Labelled placeholder: what is missing and (usually) how to get it."""
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font={"size": 14, "color": GREY},
        align="center",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base(fig, title, height=height)


def _pct(value: float, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:+.{digits}f}%"


# --------------------------------------------------------------------------
# Today page
# --------------------------------------------------------------------------

TREEMAP_METRICS = {
    "score": ("Composite score (0-100)", 0.0, 100.0, DIVERGING, "{:.0f}"),
    "ret5": ("5-day return", -0.10, 0.10, DIVERGING, "{:+.1%}"),
    "rsi": ("RSI(2) — blue = oversold", 0.0, 100.0, DIVERGING_R, "{:.0f}"),
    "zscore20": ("Z-score vs 20-day mean — blue = stretched", -2.5, 2.5,
                 DIVERGING_R, "{:+.2f}"),
}


def universe_treemap(snapshot: pd.DataFrame, metric: str = "score") -> go.Figure:
    """Finviz-style universe map: sector blocks, tile = stock.

    Tile size = average dollar volume (liquidity proxy for market cap),
    color = chosen metric, ★ marks today's eligible candidates.
    """
    title = "Where is the opportunity in the universe today?"
    if snapshot is None or len(snapshot) == 0 or metric not in TREEMAP_METRICS:
        return empty_fig(title, "No snapshot data yet.<br>Download data or use DEMO mode.")
    label, cmin, cmax, scale, fmt = TREEMAP_METRICS[metric]
    df = snapshot.copy()
    df["sector"] = df.get("sector", "Unknown").fillna("Unknown").astype(str)
    df["_size"] = pd.to_numeric(df.get("avg_dollar_volume"), errors="coerce")
    df["_size"] = df["_size"].fillna(df["_size"].median() if df["_size"].notna().any() else 1.0)
    df["_size"] = df["_size"].clip(lower=1.0)
    df["_value"] = pd.to_numeric(df[metric], errors="coerce")

    ids: list[str] = []
    labels: list[str] = []
    parents: list[str] = []
    values: list[float] = []
    colors: list[float] = []
    hover: list[str] = []
    for sector, chunk in df.groupby("sector"):
        ids.append(f"sector::{sector}")
        labels.append(str(sector))
        parents.append("")
        values.append(float(chunk["_size"].sum()))
        colors.append(float(chunk["_value"].mean()) if chunk["_value"].notna().any()
                      else np.nan)
        hover.append(f"{sector}<br>{len(chunk)} stocks")
    for row in df.to_dict("records"):
        ticker = str(row["ticker"])
        star = " ★" if bool(row.get("eligible")) else ""
        ids.append(f"ticker::{ticker}")
        labels.append(f"{ticker}{star}")
        parents.append(f"sector::{row['sector']}")
        values.append(float(row["_size"]))
        colors.append(float(row["_value"]) if pd.notna(row["_value"]) else np.nan)
        value_text = fmt.format(row["_value"]) if pd.notna(row["_value"]) else "n/a"
        hover.append(
            f"{ticker} — {row.get('name', '')}<br>{label}: {value_text}"
            f"<br>Score: {row.get('score', float('nan')):.0f}"
            f"<br>RSI(2): {row.get('rsi', float('nan')):.1f}"
            f" · z: {row.get('zscore20', float('nan')):+.2f}"
            f"<br>{'★ eligible candidate' if star else 'not eligible today'}"
            f"<br>{row.get('risk_flags', '')}"
        )
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values,
        branchvalues="total",
        marker={
            "colors": colors, "colorscale": scale, "cmin": cmin, "cmax": cmax,
            "colorbar": {"title": label}, "line": {"width": 1, "color": "white"},
        },
        textinfo="label",
        hovertext=hover, hoverinfo="text",
    ))
    return _base(fig, f"{title}  (color = {label}; ★ = candidate)", height=560)


def score_gauge(score: float, ticker: str) -> go.Figure:
    """0-100 score gauge for a candidate card."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(score) if pd.notna(score) else 0.0,
        number={"suffix": " / 100", "font": {"size": 22}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": BLUE},
            "steps": [
                {"range": [0, 40], "color": "#F2D7C9"},
                {"range": [40, 65], "color": "#F7F7F7"},
                {"range": [65, 100], "color": "#CFE3F2"},
            ],
        },
        title={"text": f"{ticker} score", "font": {"size": 13}},
    ))
    fig.update_layout(height=170, margin={"l": 25, "r": 25, "t": 40, "b": 10})
    return fig


def component_bars(components: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal bars: points each score component contributes."""
    if components is None or len(components) == 0:
        return empty_fig(title, "No score components available.", height=220)
    df = components.iloc[::-1]  # stretch on top after plotting
    fig = go.Figure(go.Bar(
        x=df["points"], y=df["component"], orientation="h",
        marker_color=[COMPONENT_COLORS.get(c, GREY) for c in df["component"]],
        text=[f"{p:.1f} pts (weight {w:.0%}, component {s:.2f})"
              if pd.notna(p) else "unknown"
              for p, w, s in zip(df["points"], df["weight"],
                                 df["component_score"], strict=True)],
        textposition="outside",
        hovertemplate="%{y}: %{x:.1f} points<extra></extra>",
    ))
    fig.update_xaxes(title="Points contributed to the 0-100 score", range=[0, 45])
    return _base(fig, title, height=240)


def sparkline(closes: pd.Series, title: str = "") -> go.Figure:
    """Tiny price sparkline for candidate cards / tables."""
    series = pd.Series(closes).dropna().astype(float)
    fig = go.Figure()
    if len(series):
        color = BLUE if series.iloc[-1] >= series.iloc[0] else VERMILLION
        fig.add_trace(go.Scatter(
            x=list(range(len(series))), y=series.to_numpy(), mode="lines",
            line={"color": color, "width": 2}, fill="tozeroy",
            fillcolor="rgba(0,114,178,0.12)" if color == BLUE
            else "rgba(213,94,0,0.12)",
            hovertemplate="close %{y:.2f}<extra></extra>",
        ))
    fig.update_layout(
        title={"text": title, "font": {"size": 12}}, height=110,
        margin={"l": 5, "r": 5, "t": 30, "b": 5},
        xaxis={"visible": False}, yaxis={"visible": False},
        template="plotly_white", showlegend=False,
    )
    return fig


# --------------------------------------------------------------------------
# Stock detail
# --------------------------------------------------------------------------

def stock_chart(
    indicators: pd.DataFrame,
    ticker: str,
    trades: pd.DataFrame | None = None,
    *,
    lookback: int = 260,
) -> go.Figure:
    """Candles + SMAs + Bollinger band, volume, RSI(2), z-score, IBS.

    Linked panes (shared x-axis). Trade entry/exit markers are drawn
    when a trades frame for this ticker is supplied.
    """
    title = f"Is {ticker} a stretched dip in an uptrend — or a falling knife?"
    if indicators is None or len(indicators) == 0:
        return empty_fig(title, f"No price history for {ticker} in the cache / demo data.")
    df = indicators.sort_values("date").tail(lookback).copy()
    df["date"] = pd.to_datetime(df["date"])
    std20 = df["adj_close"].rolling(20, min_periods=20).std(ddof=1)
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.42, 0.12, 0.16, 0.16, 0.14],
        subplot_titles=(
            "Price, 5/20/200-day averages, Bollinger band (z-score made visible)",
            "Volume", "RSI(2) — below 10 = panic", "Z-score vs 20-day mean — below -1.5 = stretch",
            "IBS — near 0 = closed at the day's low",
        ),
    )
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"], low=df["low"],
        close=df["close"], name=ticker,
        increasing_line_color=BLUE, decreasing_line_color=VERMILLION,
    ), row=1, col=1)
    for column, name, color, dash in [
        ("sma5", "SMA 5 (exit line)", ORANGE, "solid"),
        ("sma20", "SMA 20", GREEN, "solid"),
        ("sma200", "SMA 200 (trend filter)", PURPLE, "dash"),
    ]:
        if column in df:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df[column], name=name, mode="lines",
                line={"color": color, "width": 1.6, "dash": dash},
            ), row=1, col=1)
    if "sma20" in df:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["sma20"] + 2 * std20, name="Bollinger +2σ",
            mode="lines", line={"color": GREY, "width": 1, "dash": "dot"},
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["sma20"] - 2 * std20, name="Bollinger -2σ",
            mode="lines", line={"color": GREY, "width": 1, "dash": "dot"},
            fill="tonexty", fillcolor="rgba(127,127,127,0.08)",
        ), row=1, col=1)
    if trades is not None and len(trades):
        own = trades[trades["ticker"] == ticker] if "ticker" in trades else trades
        if len(own):
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(own["entry_date"]), y=own["entry_price"],
                mode="markers", name="Entry (next open)",
                marker={"symbol": "triangle-up", "size": 11, "color": GREEN,
                        "line": {"color": "white", "width": 1}},
                hovertemplate="Entry %{x|%Y-%m-%d} @ %{y:.2f}<extra></extra>",
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(own["exit_date"]), y=own["exit_price"],
                mode="markers", name="Exit",
                marker={"symbol": "triangle-down", "size": 11, "color": VERMILLION,
                        "line": {"color": "white", "width": 1}},
                text=own.get("exit_reason", ""),
                hovertemplate="Exit %{x|%Y-%m-%d} @ %{y:.2f}<br>%{text}<extra></extra>",
            ), row=1, col=1)
    if "volume" in df:
        colors = np.where(df["close"] >= df["open"], BLUE, VERMILLION)
        fig.add_trace(go.Bar(x=df["date"], y=df["volume"], name="Volume",
                             marker_color=colors, showlegend=False), row=2, col=1)
    if "rsi" in df:
        fig.add_trace(go.Scatter(x=df["date"], y=df["rsi"], name="RSI(2)",
                                 mode="lines", line={"color": BLUE}),
                      row=3, col=1)
        for level, text in [(5, "5 extreme"), (10, "10 entry"), (70, "70 recovered")]:
            fig.add_hline(y=level, line_dash="dash", line_color=GREY,
                          annotation_text=text, row=3, col=1)
        fig.update_yaxes(range=[0, 100], row=3, col=1)
    if "zscore20" in df:
        fig.add_trace(go.Scatter(x=df["date"], y=df["zscore20"], name="z-score",
                                 mode="lines", line={"color": PURPLE}),
                      row=4, col=1)
        fig.add_hline(y=-1.5, line_dash="dash", line_color=VERMILLION,
                      annotation_text="-1.5 entry", row=4, col=1)
        fig.add_hline(y=0, line_color=GREY, row=4, col=1)
    if "ibs" in df:
        fig.add_trace(go.Scatter(x=df["date"], y=df["ibs"], name="IBS",
                                 mode="markers",
                                 marker={"size": 5, "color": ORANGE}),
                      row=5, col=1)
        fig.add_hline(y=0.2, line_dash="dash", line_color=GREY,
                      annotation_text="0.2 weak close", row=5, col=1)
        fig.update_yaxes(range=[-0.05, 1.05], row=5, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    return _base(fig, title, height=820)


# --------------------------------------------------------------------------
# Backtest tear sheet
# --------------------------------------------------------------------------

def equity_chart(
    equity: pd.DataFrame,
    *,
    benchmark_name: str = "S&P 500",
    variant_name: str = "Strategy",
    log_scale: bool = False,
    drawdown_periods: pd.DataFrame | None = None,
) -> go.Figure:
    """Equity vs benchmark, with/without costs, worst drawdowns shaded."""
    title = "Strategy vs S&P 500, after costs"
    if equity is None or len(equity) == 0:
        return empty_fig(title, "No backtest equity curve yet. Run a backtest first.")
    df = equity.copy()
    df["date"] = pd.to_datetime(df["date"])
    fig = go.Figure()
    if drawdown_periods is not None and len(drawdown_periods):
        for row in drawdown_periods.to_dict("records"):
            end = row["recovery_date"] if pd.notna(row["recovery_date"]) else df["date"].max()
            fig.add_vrect(
                x0=row["peak_date"], x1=end, fillcolor=VERMILLION, opacity=0.10,
                line_width=0,
                annotation_text=f"DD #{int(row['rank'])} {_pct(row['depth'])}",
                annotation_position="top left",
            )
    fig.add_trace(go.Scatter(x=df["date"], y=df["equity"], name=f"{variant_name} (after costs)",
                             mode="lines", line={"color": BLUE, "width": 2.4}))
    if "equity_no_cost_approx" in df and df["equity_no_cost_approx"].notna().any():
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["equity_no_cost_approx"],
            name="Same trades, no costs (approx.)", mode="lines",
            line={"color": SKY, "width": 1.6, "dash": "dot"},
        ))
    if "benchmark_equity" in df and df["benchmark_equity"].notna().any():
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["benchmark_equity"],
            name=f"{benchmark_name} buy & hold (do nothing)", mode="lines",
            line={"color": GREY, "width": 2, "dash": "dash"},
        ))
    _direct_label(fig, df["date"].iloc[-1], df["equity"].iloc[-1],
                  variant_name, BLUE)
    if "benchmark_equity" in df and df["benchmark_equity"].notna().any():
        bench = df["benchmark_equity"].dropna()
        _direct_label(fig, df.loc[bench.index[-1], "date"], bench.iloc[-1],
                      benchmark_name, GREY)
    fig.update_yaxes(title="Equity ($)", type="log" if log_scale else "linear")
    return _base(fig, title, height=460)


def relative_chart(equity: pd.DataFrame) -> go.Figure:
    """Relative wealth vs S&P 500: above 1 = ahead, below 1 = behind."""
    title = "Ahead of or behind the S&P 500?"
    if equity is None or len(equity) == 0 or \
            "relative_vs_sp500" not in equity or \
            equity["relative_vs_sp500"].notna().sum() < 2:
        return empty_fig(title, "S&P 500 benchmark history is missing.")
    df = equity.copy()
    df["date"] = pd.to_datetime(df["date"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["relative_vs_sp500"], name="Relative wealth",
        mode="lines", line={"color": BLUE, "width": 2.4}))
    fig.add_hline(y=1.0, line_color=GREY, line_dash="dash",
                  annotation_text="even with S&P 500")
    if "relative_drawdown_vs_sp500" in df:
        fig.add_trace(go.Scatter(
            x=df["date"], y=1.0 + df["relative_drawdown_vs_sp500"],
            name="Relative drawdown", mode="lines",
            line={"color": VERMILLION, "width": 1.4, "dash": "dot"}))
    last = df["relative_vs_sp500"].dropna()
    _direct_label(fig, df.loc[last.index[-1], "date"], last.iloc[-1],
                  "vs S&P 500", BLUE)
    fig.update_yaxes(title="Relative wealth (1 = even)")
    return _base(fig, title, height=360)


def underwater_chart(equity: pd.DataFrame) -> go.Figure:
    """Drawdown (underwater) curve: how far below the peak, for how long."""
    title = "Worst fall from peak"
    if equity is None or len(equity) == 0:
        return empty_fig(title, "No backtest equity curve yet.")
    from dipbuyer.metrics import drawdown_series

    df = equity.copy()
    df["date"] = pd.to_datetime(df["date"])
    dd = drawdown_series(df.set_index("date")["equity"].astype(float))
    fig = go.Figure(go.Scatter(
        x=dd.index, y=dd.to_numpy() * 100, fill="tozeroy", name="Drawdown %",
        line={"color": VERMILLION}, fillcolor="rgba(213,94,0,0.25)",
        hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}% below peak<extra></extra>",
    ))
    fig.update_yaxes(title="% below prior peak")
    return _base(fig, title, height=320)


def rolling_chart(rolling: pd.DataFrame) -> go.Figure:
    """Rolling Sharpe / beta / volatility — is performance stable or lucky?"""
    title = "Was performance steady, or one lucky regime?"
    if rolling is None or len(rolling) == 0:
        return empty_fig(title, "Not enough history for rolling statistics.")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Rolling Sharpe (126d)", "Rolling beta vs S&P 500",
                                        "Rolling volatility (annualized)"))
    fig.add_trace(go.Scatter(x=rolling["date"], y=rolling["rolling_sharpe"],
                             name="Sharpe", line={"color": BLUE}), row=1, col=1)
    fig.add_hline(y=0, line_color=GREY, row=1, col=1)
    fig.add_trace(go.Scatter(x=rolling["date"], y=rolling["rolling_beta"],
                             name="Beta", line={"color": PURPLE}), row=2, col=1)
    fig.add_hline(y=1, line_dash="dash", line_color=GREY,
                  annotation_text="beta 1 = moves with market", row=2, col=1)
    fig.add_trace(go.Scatter(x=rolling["date"],
                             y=rolling["rolling_volatility"] * 100,
                             name="Volatility %", line={"color": ORANGE}), row=3, col=1)
    return _base(fig, title, height=560)


def monthly_heatmap(matrix: pd.DataFrame, title: str,
                    value_label: str = "Return") -> go.Figure:
    """Year x month heatmap with signed % labels in every cell."""
    if matrix is None or len(matrix) == 0:
        return empty_fig(title, "Not enough history for a monthly heatmap.")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    matrix = matrix.reindex(columns=range(1, 13))
    text = [[_pct(v) if pd.notna(v) else "" for v in row]
            for row in matrix.to_numpy(dtype=float)]
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(dtype=float) * 100, x=months,
        y=[str(int(y)) for y in matrix.index],
        colorscale=DIVERGING, zmid=0, text=text, texttemplate="%{text}",
        colorbar={"title": f"{value_label} %"},
        hovertemplate="%{y} %{x}: %{z:+.1f}%<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, title, height=max(280, 60 + 34 * len(matrix)))


def yearly_bars(yearly: pd.DataFrame) -> go.Figure:
    title = "Which years carried the result?"
    if yearly is None or len(yearly) == 0:
        return empty_fig(title, "Not enough history for yearly returns.")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yearly["year"].astype(str), y=yearly["strategy"] * 100,
                         name="Strategy", marker_color=BLUE,
                         text=[_pct(v) for v in yearly["strategy"]],
                         textposition="outside"))
    if yearly["benchmark"].notna().any():
        fig.add_trace(go.Bar(x=yearly["year"].astype(str),
                             y=yearly["benchmark"] * 100, name="S&P 500",
                             marker_color=GREY,
                             text=[_pct(v) for v in yearly["benchmark"]],
                             textposition="outside"))
    fig.update_yaxes(title="Return %")
    fig.update_layout(barmode="group")
    return _base(fig, title, height=360)


def sector_area_chart(sector_exposure: pd.DataFrame) -> go.Figure:
    """Stacked sector weights over time, cash included (idle capital visible)."""
    title = "Where was the money? (sector weights + cash over time)"
    if sector_exposure is None or len(sector_exposure) == 0:
        return empty_fig(title, "No sector exposure recorded for this run.")
    df = sector_exposure.copy()
    df["date"] = pd.to_datetime(df["date"])
    pivot = (df.pivot_table(index="date", columns="sector", values="weight",
                            aggfunc="sum").fillna(0.0))
    sectors = [c for c in pivot.columns if c != "Cash"] + (
        ["Cash"] if "Cash" in pivot.columns else []
    )
    fig = go.Figure()
    for i, sector in enumerate(sectors):
        color = LIGHT_GREY if sector == "Cash" else SECTOR_COLORS[i % len(SECTOR_COLORS)]
        fig.add_trace(go.Scatter(
            x=pivot.index, y=pivot[sector] * 100, name=sector, mode="lines",
            stackgroup="one", line={"width": 0.5, "color": color},
            fillcolor=color,
            hovertemplate=f"{sector}: %{{y:.0f}}%<extra></extra>",
        ))
    fig.update_yaxes(title="% of equity", range=[0, 100])
    return _base(fig, title, height=380)


def holdings_turnover_chart(equity: pd.DataFrame) -> go.Figure:
    """Holdings count (line) + daily turnover bars."""
    title = "How full was the book, and how much did it trade?"
    if equity is None or len(equity) == 0 or "holdings" not in equity:
        return empty_fig(title, "This run has no holdings/turnover series recorded.")
    df = equity.copy()
    df["date"] = pd.to_datetime(df["date"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "turnover" in df:
        fig.add_trace(go.Bar(x=df["date"], y=df["turnover"] * 100,
                             name="Turnover %/day", marker_color=SKY),
                      secondary_y=False)
    fig.add_trace(go.Scatter(x=df["date"], y=df["holdings"], name="Open positions",
                             mode="lines", line={"color": BLUE, "width": 2}),
                  secondary_y=True)
    if "exposure" in df:
        fig.add_trace(go.Scatter(x=df["date"], y=df["exposure"] * 100,
                                 name="Exposure %", mode="lines",
                                 line={"color": ORANGE, "dash": "dash"}),
                      secondary_y=False)
    fig.update_yaxes(title_text="Turnover / exposure %", secondary_y=False)
    fig.update_yaxes(title_text="Open positions", secondary_y=True)
    return _base(fig, title, height=360)


def trade_pnl_histogram(trades: pd.DataFrame) -> go.Figure:
    title = "What does one trade typically make or lose?"
    if trades is None or len(trades) == 0:
        return empty_fig(title, "No trades in this run.")
    returns = trades["return_pct"].astype(float) * 100
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=returns[returns > 0], name="Winning trades",
                               marker_color=BLUE, opacity=0.85))
    fig.add_trace(go.Histogram(x=returns[returns <= 0], name="Losing trades",
                               marker_color=VERMILLION, opacity=0.85))
    fig.add_vline(x=0, line_color=GREY)
    fig.add_vline(x=float(returns.mean()), line_dash="dash", line_color=GREEN,
                  annotation_text=f"mean {returns.mean():+.2f}% (expectancy)")
    fig.update_xaxes(title="Trade return %")
    fig.update_yaxes(title="Trades")
    fig.update_layout(barmode="overlay")
    return _base(fig, title, height=360)


def trade_log_chart(trades: pd.DataFrame) -> go.Figure:
    """Every trade as a bar, in sequence (FreqUI-style)."""
    title = "Every trade, in order — streaks, clusters, outliers?"
    if trades is None or len(trades) == 0:
        return empty_fig(title, "No trades in this run.")
    df = trades.sort_values("entry_date").reset_index(drop=True)
    returns = df["return_pct"].astype(float) * 100
    fig = go.Figure(go.Bar(
        x=list(range(1, len(df) + 1)), y=returns,
        marker_color=np.where(returns > 0, BLUE, VERMILLION),
        text=df["ticker"],
        hovertemplate="Trade %{x} %{text}: %{y:+.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Trade # (chronological)")
    fig.update_yaxes(title="Return %")
    return _base(fig, title, height=340)


def exit_reason_chart(trades: pd.DataFrame) -> go.Figure:
    """Exit-reason counts with mean return per reason."""
    title = "How do trades end — bounce, time stop, or disaster stop?"
    if trades is None or len(trades) == 0 or "exit_reason" not in trades:
        return empty_fig(title, "No trades in this run.")
    grouped = trades.groupby("exit_reason").agg(
        n=("return_pct", "size"), mean_return=("return_pct", "mean")
    ).sort_values("n", ascending=True)
    fig = go.Figure(go.Bar(
        x=grouped["n"], y=grouped.index, orientation="h",
        marker_color=[BLUE if r >= 0 else VERMILLION
                      for r in grouped["mean_return"]],
        text=[f"{int(n)} trades · mean {_pct(r, 2)}"
              for n, r in zip(grouped["n"], grouped["mean_return"], strict=True)],
        textposition="outside",
        hovertemplate="%{y}: %{x} trades<extra></extra>",
    ))
    fig.update_xaxes(title="Trades (bar color = mean return sign, labelled)")
    return _base(fig, title, height=max(260, 70 + 42 * len(grouped)))


def hold_return_scatter(trades: pd.DataFrame) -> go.Figure:
    title = "Do longer holds pay, or is the bounce fast?"
    if trades is None or len(trades) == 0:
        return empty_fig(title, "No trades in this run.")
    returns = trades["return_pct"].astype(float) * 100
    fig = go.Figure(go.Scatter(
        x=trades["hold_days"], y=returns, mode="markers",
        marker={"size": 8, "color": np.where(returns > 0, BLUE, VERMILLION),
                "opacity": 0.75, "line": {"color": "white", "width": 0.5}},
        text=trades["ticker"],
        hovertemplate="%{text}: held %{x}d, %{y:+.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Hold (trading days)", dtick=1)
    fig.update_yaxes(title="Return %")
    return _base(fig, title, height=360)


def contribution_chart(contribution: pd.DataFrame, by: str) -> go.Figure:
    title = f"Which {by}s made (or lost) the money?"
    if contribution is None or len(contribution) == 0:
        return empty_fig(title, "No trades in this run.")
    df = contribution.sort_values("total_pnl")
    fig = go.Figure(go.Bar(
        x=df["total_pnl"], y=df[by].astype(str), orientation="h",
        marker_color=np.where(df["total_pnl"] >= 0, BLUE, VERMILLION),
        text=[f"${v:+,.0f} · {int(n)} trades · win {w:.0%}"
              for v, n, w in zip(df["total_pnl"], df["trades"],
                                 df["win_rate"], strict=True)],
        textposition="outside",
        hovertemplate="%{y}: $%{x:+,.0f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY)
    fig.update_xaxes(title="Total P&L ($)")
    return _base(fig, title, height=max(300, 80 + 26 * len(df)))


# --------------------------------------------------------------------------
# Signal Lab
# --------------------------------------------------------------------------

def decile_bars(deciles: pd.DataFrame, horizon: int) -> go.Figure:
    title = f"Do higher scores earn more over the next {horizon} days?"
    if deciles is None or len(deciles) == 0:
        return empty_fig(
            title,
            "Not enough matured snapshot history yet.<br>"
            "Save snapshots over time (dipbuyer scan) or use DEMO mode.",
        )
    fig = go.Figure(go.Bar(
        x=deciles["group"].astype(str), y=deciles["mean_return"] * 100,
        marker_color=BLUE,
        text=[f"{_pct(v, 2)}<br>n={int(n)}" for v, n in
              zip(deciles["mean_return"], deciles["n"], strict=True)],
        textposition="outside",
        hovertemplate="Score group %{x}: mean %{y:+.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Score group (1 = lowest scores, 10 = highest)")
    fig.update_yaxes(title=f"Mean {horizon}-day forward return %")
    return _base(fig, title, height=400)


def decile_violin(follow: pd.DataFrame, horizon: int, groups: int = 5) -> go.Figure:
    title = f"How wide is the outcome spread per score group ({horizon}d)?"
    col = f"fwd_{horizon}d"
    if follow is None or len(follow) == 0 or col not in follow:
        return empty_fig(title, "No matured follow-through data yet.")
    data = follow.dropna(subset=["score", col]).copy()
    if len(data) < groups * 5:
        return empty_fig(title, "Not enough matured follow-through rows yet.")
    try:
        data["group"] = pd.qcut(data["score"], groups, labels=False,
                                duplicates="drop") + 1
    except ValueError:
        return empty_fig(title, "Scores have too little variation to group.")
    fig = go.Figure()
    for group, chunk in data.groupby("group"):
        fig.add_trace(go.Violin(
            x=[str(int(group))] * len(chunk), y=chunk[col] * 100,
            name=f"Group {int(group)}", box_visible=True, meanline_visible=True,
            line_color=SECTOR_COLORS[int(group) % len(SECTOR_COLORS)],
            points=False,
        ))
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Score group (1 = lowest, 5 = highest)")
    fig.update_yaxes(title=f"{horizon}-day forward return %")
    fig.update_layout(showlegend=False)
    return _base(fig, title, height=420)


def ic_chart(ic_series: pd.DataFrame, horizon: int) -> go.Figure:
    title = f"Does the ranking predict {horizon}-day returns? (Rank IC over time)"
    if ic_series is None or len(ic_series) == 0:
        return empty_fig(title, "Not enough snapshot dates with matured windows yet.")
    df = ic_series.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["snapshot_date"], y=df["rank_ic"], name="Rank IC per snapshot",
        marker_color=np.where(df["rank_ic"] >= 0, BLUE, VERMILLION),
        hovertemplate="%{x|%Y-%m-%d}: IC %{y:+.2f}<extra></extra>",
    ))
    rolling = df["rank_ic"].rolling(6, min_periods=3).mean()
    fig.add_trace(go.Scatter(x=df["snapshot_date"], y=rolling,
                             name="6-snapshot average", mode="lines",
                             line={"color": ORANGE, "width": 2.4}))
    fig.add_hline(y=0, line_color=GREY)
    fig.add_hline(y=float(df["rank_ic"].mean()), line_dash="dash",
                  line_color=GREEN,
                  annotation_text=f"mean IC {df['rank_ic'].mean():+.3f}")
    fig.update_yaxes(title="Rank IC (0 = ranking adds nothing)")
    return _base(fig, title, height=400)


def ic_histogram(ic_series: pd.DataFrame) -> go.Figure:
    title = "How consistent is the Rank IC?"
    if ic_series is None or len(ic_series) == 0:
        return empty_fig(title, "No Rank IC observations yet.")
    fig = go.Figure(go.Histogram(
        x=ic_series["rank_ic"], marker_color=BLUE, opacity=0.85,
        hovertemplate="IC %{x:+.2f}: %{y} snapshots<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY)
    fig.add_vline(x=float(ic_series["rank_ic"].mean()), line_dash="dash",
                  line_color=GREEN,
                  annotation_text=f"mean {ic_series['rank_ic'].mean():+.3f}")
    fig.update_xaxes(title="Rank IC per snapshot date")
    fig.update_yaxes(title="Snapshots")
    return _base(fig, title, height=340)


def event_study_chart(event: pd.DataFrame) -> go.Figure:
    title = "What happens around a signal day, on average?"
    if event is None or len(event) == 0:
        return empty_fig(title, "No signal days with price history to study yet.")
    fig = go.Figure()
    for i, (group, chunk) in enumerate(event.groupby("group")):
        chunk = chunk.sort_values("offset")
        fig.add_trace(go.Scatter(
            x=chunk["offset"], y=chunk["mean_cumulative_return"] * 100,
            name=str(group), mode="lines+markers",
            line={"color": SECTOR_COLORS[i % len(SECTOR_COLORS)], "width": 2.4},
            text=chunk["n"],
            hovertemplate="Day %{x:+d}: %{y:+.2f}% (n=%{text})<extra></extra>",
        ))
    fig.add_vline(x=0, line_dash="dash", line_color=GREY,
                  annotation_text="signal day close")
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Trading days relative to signal", dtick=1)
    fig.update_yaxes(title="Mean cumulative return % (rebased at signal close)")
    return _base(fig, title, height=420)


def ablation_chart(ablation: pd.DataFrame, horizon: int) -> go.Figure:
    title = f"Which signal families earn their place? ({horizon}d Rank IC)"
    if ablation is None or len(ablation) == 0:
        return empty_fig(title, "No follow-through data for ablation yet.")
    df = ablation.sort_values("rank_ic")
    fig = go.Figure(go.Bar(
        x=df["rank_ic"], y=df["signal"], orientation="h",
        marker_color=np.where(df["rank_ic"].fillna(0) >= 0, BLUE, VERMILLION),
        text=[f"IC {v:+.3f} · top-quintile {_pct(t, 2)} · n={int(n)}"
              if pd.notna(v) else f"not enough data · n={int(n)}"
              for v, t, n in zip(df["rank_ic"],
                                 df["top_quintile_mean_return"], df["n"],
                                 strict=True)],
        textposition="outside",
        hovertemplate="%{y}: IC %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY)
    fig.update_xaxes(title="Rank IC vs forward return (0 = no predictive value)")
    return _base(fig, title, height=max(300, 80 + 44 * len(df)))


def turnover_chart(turnover: pd.DataFrame) -> go.Figure:
    title = "How fast does the candidate list churn?"
    if turnover is None or len(turnover) == 0:
        return empty_fig(title, "Need at least two saved snapshots to measure churn.")
    df = turnover.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df["snapshot_date"], y=df["turnover"] * 100,
                         name="Candidate turnover %", marker_color=SKY),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df["snapshot_date"],
                             y=df["rank_autocorrelation"],
                             name="Score rank autocorrelation", mode="lines+markers",
                             line={"color": ORANGE, "width": 2.2}),
                  secondary_y=True)
    fig.update_yaxes(title_text="Turnover % vs previous snapshot", secondary_y=False)
    fig.update_yaxes(title_text="Rank autocorrelation (1 = same ranking)",
                     secondary_y=True)
    return _base(fig, title, height=360)


# --------------------------------------------------------------------------
# Compare
# --------------------------------------------------------------------------

def small_multiples_equity(
    equity_by_variant: dict[str, pd.DataFrame],
    benchmark_name: str = "S&P 500",
) -> go.Figure:
    """One mini equity panel per variant, shared axes (QuantConnect-style)."""
    title = "Each version vs S&P 500"
    items = [(k, v) for k, v in equity_by_variant.items()
             if v is not None and len(v)]
    if not items:
        return empty_fig(title, "Run at least one variant backtest to compare paths.")
    cols = 3
    rows = int(np.ceil(len(items) / cols))
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=True,
                        shared_yaxes=True,
                        subplot_titles=[f"Variant {k}" for k, _ in items],
                        vertical_spacing=0.09, horizontal_spacing=0.05)
    for i, (_name, equity) in enumerate(items):
        row, col = divmod(i, cols)
        df = equity.copy()
        df["date"] = pd.to_datetime(df["date"])
        fig.add_trace(go.Scatter(x=df["date"], y=df["equity"], mode="lines",
                                 line={"color": BLUE, "width": 1.8},
                                 showlegend=False), row=row + 1, col=col + 1)
        if "benchmark_equity" in df and df["benchmark_equity"].notna().any():
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["benchmark_equity"], mode="lines",
                line={"color": GREY, "width": 1.2, "dash": "dash"},
                showlegend=False), row=row + 1, col=col + 1)
    fig.add_annotation(text=f"Blue = variant · grey dashed = {benchmark_name}",
                       x=0, y=1.06, xref="paper", yref="paper", showarrow=False,
                       font={"size": 12, "color": GREY})
    return _base(fig, title, height=max(340, 240 * rows))


def risk_return_scatter(metrics_by_variant: dict[str, dict]) -> go.Figure:
    title = "Return per unit of pain, by variant?"
    rows = []
    for variant, metrics in metrics_by_variant.items():
        if metrics and pd.notna(metrics.get("cagr")) \
                and pd.notna(metrics.get("max_drawdown")):
            rows.append({
                "variant": variant,
                "pain": abs(float(metrics["max_drawdown"])) * 100,
                "cagr": float(metrics["cagr"]) * 100,
                "trades": float(metrics.get("num_trades") or 0),
                "sharpe": metrics.get("sharpe"),
            })
    if not rows:
        return empty_fig(title, "Run variant backtests to plot risk vs return.")
    df = pd.DataFrame(rows)
    fig = go.Figure(go.Scatter(
        x=df["pain"], y=df["cagr"], mode="markers+text",
        text=df["variant"], textposition="top center",
        marker={
            "size": np.clip(np.sqrt(df["trades"]) * 2.2, 10, 42),
            "color": BLUE, "opacity": 0.75,
            "line": {"color": "white", "width": 1},
        },
        customdata=df[["trades", "sharpe"]],
        hovertemplate=("Variant %{text}<br>Max drawdown %{x:.1f}%"
                       "<br>CAGR %{y:+.1f}%<br>Trades %{customdata[0]:.0f}"
                       "<br>Sharpe %{customdata[1]:.2f}<extra></extra>"),
    ))
    fig.add_hline(y=0, line_color=GREY)
    fig.update_xaxes(title="Max drawdown % (pain →)")
    fig.update_yaxes(title="CAGR % (return ↑) · bubble = trade count")
    return _base(fig, title, height=440)


def metrics_heatmap(
    percentiles: pd.DataFrame,
    metrics_by_variant: dict[str, dict],
) -> go.Figure:
    """Variant x metric heatmap; color = percentile, text = raw value."""
    title = "Which variant wins on which metric? (color = percentile)"
    if percentiles is None or len(percentiles) == 0:
        return empty_fig(title, "Run at least two variants to compare metrics.")
    raw = pd.DataFrame(metrics_by_variant).T.reindex(
        index=percentiles.index, columns=percentiles.columns
    )
    text = []
    for variant in percentiles.index:
        row_text = []
        for metric in percentiles.columns:
            value = raw.loc[variant, metric]
            if pd.isna(value):
                row_text.append("n/a")
            elif metric in {"cagr", "total_return", "max_drawdown",
                            "expectancy_per_trade", "win_rate",
                            "annualized_volatility", "alpha_annualized"}:
                row_text.append(_pct(float(value)))
            elif metric == "num_trades":
                row_text.append(f"{float(value):.0f}")
            else:
                row_text.append(f"{float(value):.2f}")
        text.append(row_text)
    fig = go.Figure(go.Heatmap(
        z=percentiles.to_numpy(dtype=float), x=list(percentiles.columns),
        y=[f"Variant {v}" for v in percentiles.index],
        colorscale=DIVERGING, zmin=0, zmax=1, text=text,
        texttemplate="%{text}", colorbar={"title": "Percentile<br>(1 = best)"},
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, title, height=max(320, 90 + 44 * len(percentiles)))


def parameter_heatmap(
    matrix: pd.DataFrame, x_label: str, y_label: str, value_label: str
) -> go.Figure:
    """Parameter landscape: look for broad plateaus, distrust lone peaks."""
    title = "Is the good region a plateau or a lucky spike?"
    if matrix is None or len(matrix) == 0:
        return empty_fig(
            title,
            "No parameter sweep results yet.<br>"
            "Sweeps are Phase 5; this view lights up from a sweep-results "
            "CSV (data/sweep_results.csv) when one exists.",
        )
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(dtype=float),
        x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index],
        colorscale=DIVERGING, zmid=0,
        text=[[f"{v:.2f}" if pd.notna(v) else "" for v in row]
              for row in matrix.to_numpy(dtype=float)],
        texttemplate="%{text}", colorbar={"title": value_label},
        hovertemplate=f"{y_label} %{{y}} · {x_label} %{{x}}: %{{z:.3f}}<extra></extra>",
    ))
    fig.update_xaxes(title=x_label)
    fig.update_yaxes(title=y_label)
    return _base(fig, title, height=460)


# ---------------------------------------------------------------------------
# Phase 3 pairs charts
# ---------------------------------------------------------------------------

def pair_ratio_chart(
    frame: pd.DataFrame, pair_id: str, *, z_entry: float = 2.0,
    z_exit: float = 0.5, z_break: float = 3.5,
) -> go.Figure:
    """Ratio + lagged z with entry/exit/break bands for one pair.

    ``frame``: date, ratio (exp of log spread), z. Question title states
    what to look for; bands are labelled, not color-only.
    """
    title = f"{pair_id}: stretched enough? (z-score: distance from normal)"
    if frame is None or len(frame) == 0 or "z" not in frame:
        return empty_fig(title, "No pair price history cached yet.\n"
                                "Run: dipbuyer pairs-compare (downloads) "
                                "or switch DEMO on.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.45, 0.55], vertical_spacing=0.08,
                        subplot_titles=[f"{pair_id} price ratio (A/B)",
                                        "Stretch (z-score): ±2 = entry zone"])
    fig.add_trace(go.Scatter(
        x=frame["date"], y=frame["ratio"], name="ratio", mode="lines",
        line={"color": BLUE}), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=frame["date"], y=frame["z"], name="z", mode="lines",
        line={"color": PURPLE}), row=2, col=1)
    for level, label, color, dash in [
        (z_entry, f"entry +{z_entry:.1f}", VERMILLION, "dash"),
        (-z_entry, f"entry -{z_entry:.1f}", VERMILLION, "dash"),
        (z_exit, f"exit +{z_exit:.1f}", GREEN, "dot"),
        (-z_exit, f"exit -{z_exit:.1f}", GREEN, "dot"),
        (z_break, f"break +{z_break:.1f}", GREY, "dashdot"),
        (-z_break, f"break -{z_break:.1f}", GREY, "dashdot"),
        (0.0, "mean", LIGHT_GREY, "solid"),
    ]:
        fig.add_hline(y=level, line={"color": color, "dash": dash, "width": 1},
                      annotation_text=label, annotation_position="right",
                      row=2, col=1)
    return _base(fig, title, height=560)


def pairs_equity_chart(
    equity_by_arm: dict[str, pd.DataFrame],
    benchmark_equity: pd.DataFrame | None = None,
) -> go.Figure:
    """All arms plus S&P 500 buy-and-hold on shared axes."""
    title = "Pairs arms vs S&P 500"
    fig = go.Figure()
    colors = {"A0": GREY, "A1": SKY, "P-LO1": ORANGE, "P-LO2": BLUE,
              "P-MN1": GREEN, "P-MN2": PURPLE}
    plotted = False
    for arm, equity in equity_by_arm.items():
        if equity is None or len(equity) == 0:
            continue
        fig.add_trace(go.Scatter(
            x=equity["date"], y=equity["equity"], name=arm, mode="lines",
            line={"color": colors.get(arm, GREY),
                  "dash": "dot" if arm in ("A0", "A1") else "solid"}))
        plotted = True
        _direct_label(fig, equity["date"].iloc[-1], equity["equity"].iloc[-1],
                      arm, colors.get(arm, GREY))
    bench_frame = benchmark_equity
    if (bench_frame is None or len(bench_frame) == 0) and equity_by_arm:
        for equity in equity_by_arm.values():
            if equity is not None and "benchmark_equity" in equity and \
                    equity["benchmark_equity"].notna().any():
                bench_frame = equity[["date", "benchmark_equity"]]
                break
    if bench_frame is not None and len(bench_frame):
        fig.add_trace(go.Scatter(
            x=bench_frame["date"], y=bench_frame["benchmark_equity"],
            name="S&P 500 buy & hold", mode="lines",
            line={"color": "#111827", "width": 2.2, "dash": "dash"}))
        _direct_label(
            fig, bench_frame["date"].iloc[-1],
            bench_frame["benchmark_equity"].iloc[-1], "S&P 500", "#111827")
        plotted = True
    if not plotted:
        return empty_fig(title, "No pairs backtest run yet.")
    fig.update_yaxes(title_text="Equity ($, start 100k)")
    return _base(fig, title, height=460)


def leg_attribution_chart(trades: pd.DataFrame) -> go.Figure:
    """Laggard (long) vs leader (short) P&L by pair: who paid whom?"""
    title = "Where did pair P&L come from — laggard, leader, or costs?"
    if trades is None or len(trades) == 0 or "long_pnl" not in trades:
        return empty_fig(title, "No closed pair trades yet.")
    grouped = trades.groupby("pair")[["long_pnl", "short_pnl"]].sum()
    grouped = grouped.reindex(
        grouped.sum(axis=1).sort_values(ascending=False).index)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=grouped.index, y=grouped["long_pnl"],
                         name="long laggard P&L", marker_color=BLUE))
    fig.add_trace(go.Bar(x=grouped.index, y=grouped["short_pnl"],
                         name="short leader P&L (incl. borrow)",
                         marker_color=VERMILLION))
    fig.update_layout(barmode="relative")
    fig.update_yaxes(title_text="P&L ($)")
    return _base(fig, title, height=440)
