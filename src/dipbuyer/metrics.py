"""Performance metrics, implemented ourselves (no hard QuantStats dependency).

Alpha/beta/Sharpe/Sortino/drawdown grade the *strategy*, they are not buy
signals. Rank IC checks whether higher entry scores actually predicted
better forward returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Project-wide headline benchmark (Logan, 2026-12-23).  SPY adjusted
# close is the labelled total-return proxy unless ^SP500TR is supplied.
BENCHMARK_TICKER = "SPY"
BENCHMARK_NAME = "S&P 500"
BENCHMARK_LABEL = "S&P 500 total return (SPY adjusted-close proxy)"
SECONDARY_BENCHMARKS = {"nasdaq100": "QQQ", "tsx": "XIC.TO", "pairs": "XLP"}


def benchmark_label(ticker: str | None = None) -> str:
    if ticker in (None, BENCHMARK_TICKER, "^SP500TR"):
        return BENCHMARK_LABEL
    return f"{ticker} (secondary context only)"


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough decline, as a negative fraction (e.g. -0.25)."""
    equity = equity.dropna()
    if len(equity) == 0:
        return float("nan")
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def cagr(equity: pd.Series) -> float:
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return float("nan")
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def sharpe_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sortino_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    downside = r[r < 0]
    if len(r) < 2 or len(downside) == 0 or downside.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / downside.std(ddof=1) * np.sqrt(TRADING_DAYS))


def alpha_beta(
    strategy_returns: pd.Series, benchmark_returns: pd.Series
) -> tuple[float, float]:
    """Annualized alpha and beta from regressing strategy on benchmark."""
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return float("nan"), float("nan")
    strat, bench = aligned.iloc[:, 0], aligned.iloc[:, 1]
    var = bench.var(ddof=1)
    if var == 0 or pd.isna(var):
        return float("nan"), float("nan")
    beta = float(strat.cov(bench) / var)
    alpha_daily = float(strat.mean() - beta * bench.mean())
    return alpha_daily * TRADING_DAYS, beta


def information_ratio(
    strategy_returns: pd.Series, benchmark_returns: pd.Series
) -> float:
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return float("nan")
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    if active.std(ddof=1) == 0:
        return float("nan")
    return float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS))


def rank_ic(scores: pd.Series, forward_returns: pd.Series) -> float:
    """Spearman correlation between entry score and forward return."""
    aligned = pd.concat([scores, forward_returns], axis=1, join="inner").dropna()
    if len(aligned) < 10:
        return float("nan")
    # Spearman = Pearson on ranks; done manually to avoid a scipy dependency.
    ranked = aligned.rank(method="average")
    return float(ranked.iloc[:, 0].corr(ranked.iloc[:, 1]))


def relative_performance(
    equity: pd.Series, benchmark_equity: pd.Series
) -> pd.DataFrame:
    """Strategy, S&P 500, relative wealth, and relative drawdown.

    Relative wealth is strategy wealth divided by benchmark wealth after
    both are rebased to 1.  Its drawdown answers: how far behind the
    S&P 500 did this fall from its best relative point?
    """
    frame = pd.concat(
        [equity.rename("strategy"), benchmark_equity.rename("benchmark")],
        axis=1, join="inner",
    ).dropna().sort_index()
    if len(frame) == 0:
        return pd.DataFrame(columns=[
            "strategy", "benchmark", "relative", "excess_cumulative",
            "relative_drawdown",
        ])
    strategy = frame["strategy"] / frame["strategy"].iloc[0]
    benchmark = frame["benchmark"] / frame["benchmark"].iloc[0]
    relative = strategy / benchmark
    return pd.DataFrame({
        "strategy": strategy,
        "benchmark": benchmark,
        "relative": relative,
        "excess_cumulative": strategy - benchmark,
        "relative_drawdown": relative / relative.cummax() - 1.0,
    }, index=frame.index)


def relative_metrics(
    equity: pd.Series, benchmark_equity: pd.Series
) -> dict[str, float]:
    """Excess/alpha/beta/IR/relative-drawdown vs the S&P 500."""
    frame = relative_performance(equity, benchmark_equity)
    if len(frame) < 2:
        return {}
    strategy = equity.dropna().sort_index()
    benchmark = benchmark_equity.dropna().sort_index()
    alpha, beta = alpha_beta(strategy.pct_change(), benchmark.pct_change())
    active = strategy.pct_change() - benchmark.pct_change()
    return {
        "benchmark_total_return": float(frame["benchmark"].iloc[-1] - 1.0),
        "benchmark_cagr": cagr(benchmark),
        "benchmark_max_drawdown": max_drawdown(benchmark),
        "excess_total_return": float(frame["excess_cumulative"].iloc[-1]),
        "excess_cagr": cagr(strategy) - cagr(benchmark),
        "relative_total_return": float(frame["relative"].iloc[-1] - 1.0),
        "relative_max_drawdown": float(frame["relative_drawdown"].min()),
        "alpha_annualized": alpha,
        "beta": beta,
        "information_ratio": information_ratio(
            strategy.pct_change(), benchmark.pct_change()),
        "tracking_error": (
            float(active.dropna().std(ddof=1) * np.sqrt(TRADING_DAYS))
            if active.notna().sum() > 1 else float("nan")
        ),
    }


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    benchmark_equity: pd.Series | None = None,
    *,
    turnover: float = float("nan"),
    exposure: pd.Series | None = None,
    rank_ic_value: float = float("nan"),
) -> dict[str, float]:
    """Full metric set for one backtest run. Equity indexed by date."""
    equity = equity.dropna().sort_index()
    daily = equity.pct_change()
    metrics: dict[str, float] = {
        "start_equity": float(equity.iloc[0]) if len(equity) else float("nan"),
        "end_equity": float(equity.iloc[-1]) if len(equity) else float("nan"),
        "total_return": (
            float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) > 1 else float("nan")
        ),
        "cagr": cagr(equity),
        "annualized_volatility": (
            float(daily.std(ddof=1) * np.sqrt(TRADING_DAYS)) if daily.notna().sum() > 1
            else float("nan")
        ),
        "sharpe": sharpe_ratio(daily),
        "sortino": sortino_ratio(daily),
        "max_drawdown": max_drawdown(equity),
        "turnover": float(turnover),
        "avg_exposure": (
            float(exposure.dropna().mean()) if exposure is not None and exposure.notna().any()
            else float("nan")
        ),
        "rank_ic": float(rank_ic_value),
    }

    if benchmark_equity is not None and len(benchmark_equity.dropna()) > 1:
        metrics.update(relative_metrics(equity, benchmark_equity))

    if trades is not None and len(trades):
        returns = trades["return_pct"].astype(float)
        wins, losses = returns[returns > 0], returns[returns <= 0]
        metrics.update(
            {
                "num_trades": float(len(trades)),
                "win_rate": float(len(wins) / len(returns)),
                "expectancy_per_trade": float(returns.mean()),
                "avg_win": float(wins.mean()) if len(wins) else float("nan"),
                "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
                "avg_hold_days": float(trades["hold_days"].astype(float).mean()),
                "total_pnl": float(trades["pnl"].astype(float).sum()),
            }
        )
    else:
        metrics.update(
            {
                "num_trades": 0.0,
                "win_rate": float("nan"),
                "expectancy_per_trade": float("nan"),
                "avg_win": float("nan"),
                "avg_loss": float("nan"),
                "avg_hold_days": float("nan"),
                "total_pnl": 0.0,
            }
        )
    return metrics
