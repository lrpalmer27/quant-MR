"""Mean Reversion Buyer standalone HTML reports.

One self-contained .html file (Plotly JS embedded once) that can be
shared with friends: headline metrics vs benchmark, equity/underwater,
rolling stats, monthly heatmap, exposure/sector, trade diagnostics,
warnings, and the exact variant config. No new dependencies, no
network needed to view it.
"""

from __future__ import annotations

import html
from datetime import date

import pandas as pd

from dipbuyer import analytics, charts
from dipbuyer.backtest import BacktestResult

_METRIC_LABELS = [
    ("total_return", "Total return", "pct", "benchmark_total_return"),
    ("cagr", "CAGR", "pct", "benchmark_cagr"),
    ("excess_cagr", "Excess CAGR vs S&P 500", "pct", None),
    ("relative_max_drawdown", "Relative drawdown vs S&P 500", "pct", None),
    ("sharpe", "Sharpe (return per unit of wiggle)", "num", None),
    ("sortino", "Sortino", "num", None),
    ("max_drawdown", "Max drawdown", "pct", "benchmark_max_drawdown"),
    ("annualized_volatility", "Volatility (ann.)", "pct", None),
    ("expectancy_per_trade", "Average trade (expectancy)", "pct", None),
    ("win_rate", "Win rate", "pct", None),
    ("num_trades", "Trades", "int", None),
    ("avg_hold_days", "Avg hold (days)", "num", None),
    ("avg_exposure", "Avg exposure", "pct", None),
    ("turnover", "Turnover (x avg equity)", "num", None),
    ("alpha_annualized", "Alpha vs S&P 500 (ann.)", "pct", None),
    ("beta", "Beta vs S&P 500", "num", None),
    ("information_ratio", "Information ratio vs S&P 500", "num", None),
    ("rank_ic", "Rank IC (score vs 5d fwd)", "num", None),
]


def _fmt(value: object, kind: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    value = float(value)  # type: ignore[arg-type]
    if kind == "pct":
        return f"{value * 100:+.1f}%"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.2f}"


def _metrics_table(metrics: dict) -> str:
    rows = []
    for key, label, kind, bench_key in _METRIC_LABELS:
        if key not in metrics:
            continue
        bench = _fmt(metrics.get(bench_key), kind) if bench_key else "—"
        rows.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td><strong>{_fmt(metrics.get(key), kind)}</strong></td>"
            f"<td>{bench}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Metric</th><th>Strategy</th>"
        "<th>S&P 500</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def _frame_table(frame: pd.DataFrame, max_rows: int = 15) -> str:
    if frame is None or len(frame) == 0:
        return "<p><em>No data.</em></p>"
    return frame.head(max_rows).to_html(index=False, escape=True, border=0)


def _cost_drag_table(drag: dict) -> str:
    if not drag:
        return "<p><em>Cost drag unavailable for this old run.</em></p>"
    rows = [
        ("Total costs", f"${drag.get('total_costs', float('nan')):,.0f}"),
        ("Trading costs", f"${drag.get('trading_costs', float('nan')):,.0f}"),
        ("Borrow costs", f"${drag.get('borrow_costs', float('nan')):,.0f}"),
        ("Costs (bps of average capital)",
         f"{drag.get('costs_bps_of_avg_capital', float('nan')):.1f} bps"),
        ("Average cost / trade",
         f"${drag.get('avg_cost_per_trade', float('nan')):,.2f}"),
        ("% of gross profit consumed",
         _fmt(drag.get("pct_gross_profit_consumed"), "pct")),
        ("Average trade before costs (gross expectancy)",
         _fmt(drag.get("gross_expectancy_per_trade"), "pct")),
        ("Average trade after costs (net expectancy)",
         _fmt(drag.get("net_expectancy_per_trade"), "pct")),
        ("Sharpe before costs (approx.)",
         _fmt(drag.get("gross_sharpe_approx"), "num")),
        ("Sharpe after costs", _fmt(drag.get("net_sharpe"), "num")),
    ]
    return ("<table><tbody>" + "".join(
        f"<tr><td>{html.escape(label)}</td><td><strong>{html.escape(value)}"
        "</strong></td></tr>" for label, value in rows) + "</tbody></table>")


def tearsheet_html(
    result: BacktestResult,
    *,
    title: str | None = None,
    demo: bool = False,
) -> str:
    """Full standalone HTML tear sheet for one backtest result."""
    variant = result.config.name
    heading = title or (
        f"Mean Reversion Buyer tear sheet — variant {variant} on {result.universe_name}"
    )
    periods = analytics.drawdown_periods(result.equity, top_n=5)
    rolling = analytics.rolling_stats(result.equity)
    monthly = analytics.monthly_returns(result.equity)
    yearly = analytics.yearly_returns(result.equity)

    figures = [
        ("Strategy vs S&P 500, after costs",
         charts.equity_chart(result.equity, benchmark_name="S&P 500",
                             variant_name=f"Variant {variant}",
                             drawdown_periods=periods)),
        ("Ahead of or behind the S&P 500?", charts.relative_chart(result.equity)),
        ("Worst fall from peak", charts.underwater_chart(result.equity)),
        ("Rolling Sharpe / beta / volatility", charts.rolling_chart(rolling)),
        ("Monthly returns", charts.monthly_heatmap(
            monthly, "Which months made or lost money?")),
        ("Yearly returns", charts.yearly_bars(yearly)),
        ("Sector weights + cash", charts.sector_area_chart(result.sector_exposure)),
        ("Holdings + turnover", charts.holdings_turnover_chart(result.equity)),
        ("Trade P&L distribution", charts.trade_pnl_histogram(result.trades)),
        ("Exit reasons", charts.exit_reason_chart(result.trades)),
        ("Hold days vs return", charts.hold_return_scatter(result.trades)),
        ("Contribution by ticker", charts.contribution_chart(
            analytics.trade_contribution(result.trades, "ticker"), "ticker")),
        ("Contribution by sector", charts.contribution_chart(
            analytics.trade_contribution(result.trades, "sector"), "sector")),
    ]

    parts: list[str] = []
    demo_banner = (
        "<div class='demo'>DEMO / SYNTHETIC DATA — fictional companies, "
        "simulated prices. Not real performance.</div>" if demo else ""
    )
    warnings = "".join(
        f"<li>{html.escape(w)}</li>" for w in result.warnings
    )
    config_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in result.config.to_dict().items()
    )
    parts.append(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(heading)}</title>
<style>
body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif;
       max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }}
h1 {{ font-size: 1.5rem; }} h2 {{ margin-top: 2.2rem; font-size: 1.15rem; }}
table {{ border-collapse: collapse; margin: 0.8rem 0; }}
td, th {{ border-bottom: 1px solid #ddd; padding: 0.35rem 0.9rem 0.35rem 0;
          text-align: left; }}
.demo {{ background: #fff3cd; border: 1px solid #e69f00; padding: 0.8rem;
         border-radius: 6px; font-weight: 600; }}
.warn {{ background: #fdecea; border: 1px solid #d55e00; padding: 0.6rem 1rem;
         border-radius: 6px; }}
.caption {{ color: #555; }}
</style></head><body>
<h1>{html.escape(heading)}</h1>
{demo_banner}
<p class="caption">Generated {date.today().isoformat()} ·
{html.escape(getattr(result, "benchmark_label", "S&P 500 total return"))} ·
cost model v{html.escape(str(getattr(result, "cost_model_version", "")))}
({html.escape(str(getattr(result, "cost_model_hash", "")))}) ·
research/paper only, not financial advice. Taxes not modeled.</p>
<h2>Answer</h2>
<p><strong>{_fmt(result.metrics.get("excess_cagr"), "pct")}/yr vs S&P 500
after costs; worst fall {_fmt(result.metrics.get("max_drawdown"), "pct")}.</strong></p>
<h2>Headline metrics vs S&P 500</h2>
{_metrics_table(result.metrics)}
<h2>What costs ate</h2>
{_cost_drag_table(getattr(result, "cost_drag", {}))}
<p class="caption">Gross Sharpe is approximate: saved costs would have
compounded. Sensitivity: rerun with config/costs.yaml edited, or use the
pairs stress scenario (10 bps, 200 bps borrow).</p>
<div class="warn"><strong>Read before believing:</strong><ul>{warnings}</ul></div>
<h2>Worst drawdown periods</h2>
{_frame_table(periods)}
""")
    for i, (caption, fig) in enumerate(figures):
        parts.append(f"<h2>{html.escape(caption)}</h2>")
        parts.append(fig.to_html(
            full_html=False,
            include_plotlyjs=True if i == 0 else False,
        ))
    parts.append(f"""
<h2>Recent trades</h2>
{_frame_table(result.trades.tail(15) if len(result.trades) else result.trades)}
<h2>Exact variant config (hash {result.config.config_hash()})</h2>
<table><tbody>{config_rows}</tbody></table>
<p class="caption">Mean Reversion Buyer — buy the dip, sell the bounce. Deterministic
rules, no agents, no live trading. Package/CLI identifier remains dipbuyer.</p>
</body></html>""")
    return "\n".join(parts)


def pairs_report_html(result, *, demo: bool = False) -> str:
    """Standalone HTML report for a pairs-compare run.

    Same numbers as the CLI/viewer (one workflow, two speeds): arm
    metrics, the three primary comparisons with bootstrap CIs, regime
    splits, attribution, verdict vs pre-registered criteria, warnings.
    """
    cfg = result.config
    arm_rows = []
    for arm, arm_result in result.arms.items():
        m = arm_result.metrics
        arm_rows.append(
            f"<tr><td><strong>{html.escape(arm)}</strong></td>"
            f"<td>{m.get('num_trades', 0):.0f}</td>"
            f"<td>{_fmt(m.get('expectancy_per_trade'), 'pct')}</td>"
            f"<td>{_fmt(m.get('win_rate'), 'pct')}</td>"
            f"<td>{_fmt(m.get('cagr'), 'pct')}</td>"
            f"<td>{_fmt(m.get('sharpe'), 'num')}</td>"
            f"<td>{_fmt(m.get('max_drawdown'), 'pct')}</td>"
            f"<td>{_fmt(m.get('avg_gross_exposure'), 'pct')}</td>"
            f"<td>{_fmt(m.get('avg_net_exposure'), 'pct')}</td>"
            f"<td>{_fmt(m.get('excess_cagr'), 'pct')}</td>"
            f"<td>{_fmt(m.get('alpha_annualized'), 'pct')}</td>"
            f"<td>{_fmt(m.get('beta'), 'num')}</td>"
            f"<td>{_fmt(m.get('information_ratio'), 'num')}</td>"
            f"<td>{_fmt(m.get('relative_max_drawdown'), 'pct')}</td>"
            f"<td>${m.get('total_costs', float('nan')):,.0f}</td></tr>")
    equity_fig = charts.pairs_equity_chart(
        {arm: r.equity for arm, r in result.arms.items()},
        benchmark_equity=getattr(result, "benchmark_equity", None))
    equity_html = equity_fig.to_html(full_html=False, include_plotlyjs=True)
    all_trades = pd.concat(
        [r.trades for r in result.arms.values() if len(r.trades)],
        ignore_index=True) if any(len(r.trades) for r in result.arms.values()) \
        else pd.DataFrame()
    leg_html = charts.leg_attribution_chart(all_trades).to_html(
        full_html=False, include_plotlyjs=False)
    checks = "".join(f"<li>{html.escape(c)}</li>"
                     for c in result.verdict.get("checks", []))
    warnings = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings)
    demo_banner = ("<p><strong>DEMO — synthetic data, not evidence.</strong></p>"
                   if demo else "")
    benchmark_rows = "".join(
        f"<tr><td>{html.escape(label)}</td>"
        f"<td>{_fmt(m.get('cagr'), 'pct')}</td>"
        f"<td>{_fmt(m.get('total_return'), 'pct')}</td>"
        f"<td>{_fmt(m.get('sharpe'), 'num')}</td>"
        f"<td>{_fmt(m.get('max_drawdown'), 'pct')}</td></tr>"
        for label, m in getattr(result, "benchmark_metrics", {}).items())
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Mean Reversion Buyer — value-producer pairs</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}}
table{{border-collapse:collapse}}td,th{{padding:4px 10px;border-bottom:1px solid #ddd}}
</style></head><body>
<h1>Mean Reversion Buyer: pairs — laggard vs leader</h1>
{demo_banner}
<p>{result.start_date.date()} to {result.end_date.date()} ·
{html.escape(result.earnings_label)} · config hash {cfg.config_hash()} ·
{html.escape(getattr(result, "benchmark_label", "S&P 500 total return"))} ·
cost model v{html.escape(str(getattr(result, "cost_model_version", "")))}
({html.escape(str(getattr(result, "cost_model_hash", "")))}) ·
research/paper only, not financial advice.</p>
<h2>Verdict: {html.escape(str(result.verdict.get('verdict', '')))}</h2>
<ul>{checks}</ul>
<h2>Arms</h2>
<table><thead><tr><th>Arm</th><th>Trades</th><th>Expectancy</th>
<th>Win rate</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th>
<th>Gross exp.</th><th>Net exp.</th><th>Excess CAGR vs S&P 500</th>
<th>Alpha</th><th>Beta</th><th>IR</th><th>Relative DD</th>
<th>Total costs</th></tr></thead>
<tbody>{''.join(arm_rows)}</tbody></table>
{equity_html}
<h2>Benchmark buy-and-hold</h2>
<table><thead><tr><th>Benchmark</th><th>CAGR</th><th>Total return</th>
<th>Sharpe</th><th>Max DD</th></tr></thead>
<tbody>{benchmark_rows}</tbody></table>
<p>XLP, when shown, is secondary context only. Headline is S&P 500.</p>
<h2>What costs ate, by arm</h2>
{_frame_table(getattr(result, "cost_drag", pd.DataFrame()), max_rows=10)}
<h2>Cost sensitivity: current vs stress</h2>
{_frame_table(getattr(result, "cost_sensitivity", pd.DataFrame()), max_rows=10)}
<h2>Primary comparisons (cluster bootstrap by entry date)</h2>
{_frame_table(result.comparisons, max_rows=10)}
<h2>Regime splits</h2>
{_frame_table(result.regimes, max_rows=30)}
<h2>Attribution by pair</h2>
{leg_html}
{_frame_table(result.attribution_pair, max_rows=40)}
<h2>Attribution by group</h2>
{_frame_table(result.attribution_group, max_rows=40)}
<h2>Calibration (entry-z bucket vs forward spread return)</h2>
{_frame_table(result.calibration, max_rows=10)}
<h2>Warnings</h2><ul>{warnings}</ul>
</body></html>"""
