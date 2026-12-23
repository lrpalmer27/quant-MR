"""Pure-pandas analytics behind the visual viewer (no UI, no plotting).

Everything here turns engine outputs (snapshots, equity curves, trades,
cached prices) into the tidy frames the chart builders consume:
drawdown periods, rolling risk stats, calendar returns, signal
follow-through (forward returns from saved snapshots), score-decile and
Rank-IC analysis, event studies, component ablation, near misses, and
regime summaries.

Honesty rules, same as the rest of the engine:

- Forward returns only use windows that have fully matured in the price
  data supplied; immature windows are excluded, never extrapolated.
- Missing inputs produce empty frames / NaN, never fabricated numbers.
- Follow-through measures what happened *after* a snapshot date using
  adjusted closes; it does not assume anyone traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dipbuyer.metrics import TRADING_DAYS, drawdown_series, rank_ic

FORWARD_HORIZONS = (1, 3, 5, 10)
COMPONENT_COLUMNS = {
    "stretch": "stretch_score",
    "context": "context_score",
    "capitulation": "capitulation_score",
    "low_risk": "low_risk_score",
}


# --------------------------------------------------------------------------
# Equity-curve analytics (tear sheet)
# --------------------------------------------------------------------------

def _equity_series(equity: pd.DataFrame, column: str = "equity") -> pd.Series:
    if equity is None or len(equity) == 0 or column not in equity:
        return pd.Series(dtype=float)
    frame = equity.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").set_index("date")[column].astype(float)


def drawdown_periods(equity: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Worst peak-to-trough drawdown episodes: peak, trough, recovery.

    Recovery is the first date equity regains the prior peak, or NaT if
    it never did within the window (still underwater at the end).
    """
    series = _equity_series(equity).dropna()
    columns = ["rank", "peak_date", "trough_date", "recovery_date",
               "depth", "peak_equity", "trough_equity", "days_underwater"]
    if len(series) < 2:
        return pd.DataFrame(columns=columns)
    dd = drawdown_series(series)
    periods: list[dict] = []
    in_dd = False
    peak_date = trough_date = None
    trough_depth = 0.0
    prev_peak_value = float(series.iloc[0])
    running_peak_date = series.index[0]
    for date, value, depth in zip(series.index, series.to_numpy(), dd.to_numpy(),
                                  strict=True):
        if depth >= 0:  # at/above prior peak
            if in_dd:
                periods.append({
                    "peak_date": peak_date, "trough_date": trough_date,
                    "recovery_date": date, "depth": trough_depth,
                    "peak_equity": prev_peak_value,
                    "trough_equity": prev_peak_value * (1.0 + trough_depth),
                    "days_underwater": (date - peak_date).days,
                })
                in_dd = False
            if value >= prev_peak_value:
                prev_peak_value = float(value)
                running_peak_date = date
        else:
            if not in_dd:
                in_dd = True
                peak_date = running_peak_date
                trough_date = date
                trough_depth = float(depth)
            elif depth < trough_depth:
                trough_depth = float(depth)
                trough_date = date
    if in_dd:
        periods.append({
            "peak_date": peak_date, "trough_date": trough_date,
            "recovery_date": pd.NaT, "depth": trough_depth,
            "peak_equity": prev_peak_value,
            "trough_equity": prev_peak_value * (1.0 + trough_depth),
            "days_underwater": (series.index[-1] - peak_date).days,
        })
    if not periods:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(periods).sort_values("depth").head(top_n).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out[columns]


def rolling_stats(equity: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """Rolling Sharpe / beta / volatility / drawdown from an equity frame.

    Beta needs benchmark_equity; without it the column is NaN (unknown),
    not zero. Windows with too little data stay NaN.
    """
    series = _equity_series(equity)
    if len(series) == 0:
        return pd.DataFrame(
            columns=["date", "rolling_sharpe", "rolling_beta",
                     "rolling_volatility", "drawdown"]
        )
    daily = series.pct_change()
    bench = _equity_series(equity, "benchmark_equity").reindex(series.index)
    bench_daily = bench.pct_change()
    min_periods = max(20, window // 3)
    roll_mean = daily.rolling(window, min_periods=min_periods).mean()
    roll_std = daily.rolling(window, min_periods=min_periods).std(ddof=1)
    sharpe = roll_mean / roll_std.replace(0.0, np.nan) * np.sqrt(TRADING_DAYS)
    cov = daily.rolling(window, min_periods=min_periods).cov(bench_daily)
    var = bench_daily.rolling(window, min_periods=min_periods).var(ddof=1)
    beta = cov / var.where(var >= 1e-12, np.nan)
    return pd.DataFrame({
        "date": series.index,
        "rolling_sharpe": sharpe.to_numpy(),
        "rolling_beta": beta.to_numpy(),
        "rolling_volatility": (roll_std * np.sqrt(TRADING_DAYS)).to_numpy(),
        "drawdown": drawdown_series(series).to_numpy(),
    })


def monthly_returns(equity: pd.DataFrame, column: str = "equity") -> pd.DataFrame:
    """Calendar-month returns as a year x month matrix (fractions)."""
    series = _equity_series(equity, column).dropna()
    if len(series) < 2:
        return pd.DataFrame()
    monthly_close = series.resample("ME").last().dropna()
    returns = monthly_close.pct_change().dropna()
    if len(returns) == 0:
        return pd.DataFrame()
    frame = pd.DataFrame({
        "year": returns.index.year,
        "month": returns.index.month,
        "return": returns.to_numpy(),
    })
    return frame.pivot(index="year", columns="month", values="return")


def yearly_returns(equity: pd.DataFrame) -> pd.DataFrame:
    """Per-calendar-year strategy vs benchmark returns (fractions)."""
    series = _equity_series(equity).dropna()
    bench = _equity_series(equity, "benchmark_equity").dropna()
    if len(series) < 2:
        return pd.DataFrame(columns=["year", "strategy", "benchmark"])
    def _yearly(s: pd.Series) -> pd.Series:
        closes = s.resample("YE").last().dropna()
        return closes.pct_change().dropna()
    strat = _yearly(series)
    bench_y = _yearly(bench) if len(bench) > 1 else pd.Series(dtype=float)
    years = sorted(set(strat.index.year) | set(bench_y.index.year))
    return pd.DataFrame({
        "year": years,
        "strategy": [_year_value(strat, y) for y in years],
        "benchmark": [_year_value(bench_y, y) for y in years],
    })


def _year_value(yearly: pd.Series, year: int) -> float:
    match = yearly[yearly.index.year == year]
    return float(match.iloc[0]) if len(match) else float("nan")


def excess_return_series(equity: pd.DataFrame) -> pd.DataFrame:
    """Cumulative strategy-minus-benchmark return (both rebased to start)."""
    series = _equity_series(equity)
    bench = _equity_series(equity, "benchmark_equity").reindex(series.index)
    if len(series) == 0 or bench.dropna().empty:
        return pd.DataFrame(columns=["date", "excess_cumulative"])
    strat_cum = series / series.dropna().iloc[0] - 1.0
    bench_cum = bench / bench.dropna().iloc[0] - 1.0
    return pd.DataFrame({
        "date": series.index,
        "excess_cumulative": (strat_cum - bench_cum).to_numpy(),
    })


# --------------------------------------------------------------------------
# Scanner analytics (Today / Stock detail)
# --------------------------------------------------------------------------

def regime_summary(
    snapshot: pd.DataFrame,
    benchmark_close: pd.Series,
    exposure: float,
) -> dict:
    """Plain-English market-regime facts for the Today banner.

    Breadth = share of snapshot tickers above their 200-day SMA (only
    those with a 200-day SMA count). Unknowns stay None.
    """
    bench = benchmark_close.dropna() if benchmark_close is not None else pd.Series(dtype=float)
    bench_above = None
    bench_dist = None
    if len(bench) >= 200:
        sma200 = bench.rolling(200).mean().iloc[-1]
        if pd.notna(sma200) and sma200 > 0:
            bench_above = bool(bench.iloc[-1] > sma200)
            bench_dist = float(bench.iloc[-1] / sma200 - 1.0)
    breadth = None
    candidates = 0
    universe_size = 0
    if snapshot is not None and len(snapshot):
        universe_size = len(snapshot)
        if "above_sma200" in snapshot and "sma200" in snapshot:
            known = snapshot[snapshot["sma200"].notna()]
            if len(known):
                breadth = float(known["above_sma200"].astype(bool).mean())
        if "eligible" in snapshot:
            candidates = int(snapshot["eligible"].astype(bool).sum())
    if bench_above is None:
        label = "Regime unknown (not enough benchmark history)"
    elif bench_above:
        label = "Risk-on: benchmark above its 200-day average"
    else:
        label = "Risk-off: benchmark below its 200-day average — exposure halved"
    return {
        "label": label,
        "benchmark_above_sma200": bench_above,
        "benchmark_dist_sma200": bench_dist,
        "breadth_above_sma200": breadth,
        "exposure": float(exposure),
        "candidates": candidates,
        "universe_size": universe_size,
    }


def near_misses(snapshot: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    """Stocks failing exactly one eligibility requirement, naming it.

    A near miss either passes all filters but misses the entry trigger,
    or triggers but fails exactly one filter. These teach the rules and
    are tomorrow's likely candidates.
    """
    columns = ["ticker", "name", "sector", "score", "rsi", "zscore20",
               "missing", "close"]
    if snapshot is None or len(snapshot) == 0:
        return pd.DataFrame(columns=columns)
    rows: list[dict] = []
    for row in snapshot.to_dict("records"):
        if bool(row.get("eligible")):
            continue
        failures = [f.strip() for f in str(row.get("filter_failures") or "").split(";")
                    if f.strip()]
        trigger = bool(row.get("entry_trigger"))
        rsi, z = row.get("rsi"), row.get("zscore20")
        # Closeness to the trigger: 1.0 = at the threshold. A near miss
        # must actually be near (RSI < 25 or z < -1), not merely passing
        # the filters on a calm day.
        closeness = 0.0
        if pd.notna(rsi) and float(rsi) > 0:
            closeness = max(closeness, min(10.0 / float(rsi), 1.5))
        if pd.notna(z) and float(z) < 0:
            closeness = max(closeness, min(abs(float(z)) / 1.5, 1.5))
        missing = None
        if trigger and len(failures) == 1:
            missing = failures[0]
        elif not trigger and len(failures) == 0 and closeness >= 0.4:
            parts = []
            if pd.notna(rsi):
                parts.append(f"RSI {float(rsi):.1f} not yet oversold enough")
            if pd.notna(z):
                parts.append(f"z {float(z):.2f} not stretched enough")
            missing = "entry trigger: " + ("; ".join(parts) if parts else "not oversold")
        if missing is None:
            continue
        rows.append({
            "ticker": row.get("ticker"), "name": row.get("name"),
            "sector": row.get("sector"), "score": row.get("score"),
            "rsi": rsi, "zscore20": z,
            "missing": missing, "close": row.get("close"),
            "_closeness": closeness,
        })
    if not rows:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(rows).sort_values(
        ["_closeness", "score"], ascending=False
    ).drop(columns="_closeness")
    return out.head(limit).reset_index(drop=True)


def percentile_context(history: pd.Series, value: float) -> float | None:
    """Share of historical values <= value (0..1), or None if unknown.

    E.g. RSI(2) percentile 0.02 reads "lower than 98% of days".
    """
    clean = pd.Series(history).dropna().astype(float)
    if len(clean) == 0 or value is None or pd.isna(value):
        return None
    return float((clean <= float(value)).mean())


def score_components(row: dict | pd.Series) -> pd.DataFrame:
    """Score waterfall data: component, weight, component score, points.

    Points are weight x component x 100, so they sum to the composite
    score (when all components are present).
    """
    from dipbuyer.scoring import WEIGHTS

    get = row.get if isinstance(row, dict) else lambda k: row.get(k)
    rows = []
    for component, column in COMPONENT_COLUMNS.items():
        value = get(column)
        value = float(value) if value is not None and pd.notna(value) else float("nan")
        rows.append({
            "component": component,
            "weight": WEIGHTS[component],
            "component_score": value,
            "points": WEIGHTS[component] * value * 100.0,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Signal follow-through (Signal Lab)
# --------------------------------------------------------------------------

def follow_through(
    snapshots: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: tuple[int, ...] = FORWARD_HORIZONS,
) -> pd.DataFrame:
    """Forward returns after each snapshot row, matured windows only.

    ``snapshots`` needs ticker, score and a snapshot date column
    (``snapshot_as_of`` preferred, else ``date``); component/eligible/
    variant columns are carried through when present. Forward return at
    horizon h = adj_close[h trading days after snapshot date] /
    adj_close[snapshot date] - 1, using that ticker's own trading days.
    If the h-th future bar does not exist in ``prices`` yet, the value
    is NaN (immature) — never extrapolated.
    """
    base_columns = ["snapshot_date", "ticker", "score", "eligible"]
    if snapshots is None or len(snapshots) == 0 or prices is None or len(prices) == 0:
        return pd.DataFrame(columns=base_columns + [f"fwd_{h}d" for h in horizons])
    snap = snapshots.copy()
    date_col = "snapshot_as_of" if "snapshot_as_of" in snap else "date"
    snap["snapshot_date"] = pd.to_datetime(snap[date_col], errors="coerce").dt.normalize()
    snap = snap.dropna(subset=["snapshot_date", "ticker"])
    if len(snap) == 0:
        return pd.DataFrame(columns=base_columns + [f"fwd_{h}d" for h in horizons])

    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    price_col = "adj_close" if "adj_close" in px else "close"
    closes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ticker, group in px.sort_values("date").groupby("ticker"):
        closes[str(ticker)] = (
            group["date"].to_numpy(dtype="datetime64[ns]"),
            group[price_col].to_numpy(dtype=float),
        )

    carry = [c for c in ("sector", "eligible", "snapshot_variant",
                         *COMPONENT_COLUMNS.values(), "quality_score")
             if c in snap.columns]
    records: list[dict] = []
    for row in snap.to_dict("records"):
        ticker = str(row["ticker"])
        record: dict = {
            "snapshot_date": row["snapshot_date"],
            "ticker": ticker,
            "score": row.get("score"),
        }
        for col in carry:
            record[col] = row.get(col)
        series = closes.get(ticker)
        if series is None:
            for h in horizons:
                record[f"fwd_{h}d"] = np.nan
            records.append(record)
            continue
        dates, values = series
        # Last bar on/before the snapshot date is the base close.
        idx = int(np.searchsorted(dates, np.datetime64(row["snapshot_date"]),
                                  side="right")) - 1
        base = values[idx] if 0 <= idx < len(values) else np.nan
        for h in horizons:
            future_idx = idx + h
            if idx < 0 or future_idx >= len(values) or not np.isfinite(base) or base <= 0:
                record[f"fwd_{h}d"] = np.nan
            else:
                record[f"fwd_{h}d"] = float(values[future_idx] / base - 1.0)
        records.append(record)
    out = pd.DataFrame(records)
    if "eligible" not in out:
        out["eligible"] = pd.NA
    return out.sort_values(["snapshot_date", "ticker"]).reset_index(drop=True)


def decile_forward_returns(
    follow: pd.DataFrame, horizon: int = 5, groups: int = 10
) -> pd.DataFrame:
    """Mean/median forward return by score group (1 = lowest scores).

    Groups are score quantiles across all follow-through rows with a
    matured window. Fewer rows than groups -> fewer groups (labelled by
    actual count in the ``group`` column), never padded.
    """
    col = f"fwd_{horizon}d"
    columns = ["group", "n", "score_min", "score_max", "mean_return",
               "median_return", "hit_rate"]
    if follow is None or len(follow) == 0 or col not in follow:
        return pd.DataFrame(columns=columns)
    data = follow.dropna(subset=["score", col]).copy()
    if len(data) < groups:
        return pd.DataFrame(columns=columns)
    try:
        data["group"] = pd.qcut(data["score"], groups, labels=False,
                                duplicates="drop") + 1
    except ValueError:
        return pd.DataFrame(columns=columns)
    rows = []
    for group, chunk in data.groupby("group"):
        rows.append({
            "group": int(group), "n": len(chunk),
            "score_min": float(chunk["score"].min()),
            "score_max": float(chunk["score"].max()),
            "mean_return": float(chunk[col].mean()),
            "median_return": float(chunk[col].median()),
            "hit_rate": float((chunk[col] > 0).mean()),
        })
    return pd.DataFrame(rows, columns=columns).sort_values("group").reset_index(drop=True)


def rank_ic_series(
    follow: pd.DataFrame, horizon: int = 5, min_names: int = 8
) -> pd.DataFrame:
    """Per-snapshot-date Rank IC of score vs forward return.

    Dates with fewer than ``min_names`` matured names are dropped
    (an IC from 3 stocks is noise dressed as a number).
    """
    col = f"fwd_{horizon}d"
    columns = ["snapshot_date", "rank_ic", "n"]
    if follow is None or len(follow) == 0 or col not in follow:
        return pd.DataFrame(columns=columns)
    rows = []
    for date, chunk in follow.groupby("snapshot_date"):
        data = chunk.dropna(subset=["score", col])
        if len(data) < min_names:
            continue
        ic = rank_ic(data["score"].astype(float), data[col].astype(float))
        if pd.notna(ic):
            rows.append({"snapshot_date": date, "rank_ic": float(ic), "n": len(data)})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("snapshot_date").reset_index(
        drop=True
    )


def monthly_ic_heatmap(ic_series: pd.DataFrame) -> pd.DataFrame:
    """Mean Rank IC by year x month."""
    if ic_series is None or len(ic_series) == 0:
        return pd.DataFrame()
    frame = ic_series.copy()
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])
    frame["year"] = frame["snapshot_date"].dt.year
    frame["month"] = frame["snapshot_date"].dt.month
    return frame.pivot_table(index="year", columns="month",
                             values="rank_ic", aggfunc="mean")


def event_study(
    signal_days: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    before: int = 5,
    after: int = 10,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Average cumulative return path around signal days.

    ``signal_days`` needs ticker + date (entry_signal_date or date).
    Each event's path is rebased to 0 at the signal-day close; offsets
    are trading days relative to the signal. Events without enough
    future bars contribute only to offsets that exist (count shown).
    """
    columns = ["group", "offset", "mean_cumulative_return", "median_cumulative_return", "n"]
    if signal_days is None or len(signal_days) == 0 or prices is None or len(prices) == 0:
        return pd.DataFrame(columns=columns)
    events = signal_days.copy()
    date_col = next(
        (c for c in ("entry_signal_date", "snapshot_as_of", "date")
         if c in events),
        "date",
    )
    events["event_date"] = pd.to_datetime(events[date_col], errors="coerce").dt.normalize()
    events = events.dropna(subset=["event_date", "ticker"])
    if group_column is None or group_column not in events:
        events["group"] = "all"
    else:
        events["group"] = events[group_column].astype(str)
    if len(events) == 0:
        return pd.DataFrame(columns=columns)

    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    price_col = "adj_close" if "adj_close" in px else "close"
    closes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ticker, group in px.sort_values("date").groupby("ticker"):
        closes[str(ticker)] = (
            group["date"].to_numpy(dtype="datetime64[ns]"),
            group[price_col].to_numpy(dtype=float),
        )

    paths: dict[tuple[str, int], list[float]] = {}
    for row in events.to_dict("records"):
        series = closes.get(str(row["ticker"]))
        if series is None:
            continue
        dates, values = series
        idx = int(np.searchsorted(dates, np.datetime64(row["event_date"]),
                                  side="right")) - 1
        if idx < 0 or not np.isfinite(values[idx]) or values[idx] <= 0:
            continue
        base = values[idx]
        for offset in range(-before, after + 1):
            j = idx + offset
            if 0 <= j < len(values) and np.isfinite(values[j]):
                paths.setdefault((str(row["group"]), offset), []).append(
                    float(values[j] / base - 1.0)
                )
    rows = [
        {"group": group, "offset": offset,
         "mean_cumulative_return": float(np.mean(vals)),
         "median_cumulative_return": float(np.median(vals)), "n": len(vals)}
        for (group, offset), vals in sorted(paths.items())
    ]
    return pd.DataFrame(rows, columns=columns)


def component_ablation(follow: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Which score components predict forward returns on their own?

    Rank IC + top-quintile mean forward return for the composite score
    and each component present in the follow-through frame.
    """
    col = f"fwd_{horizon}d"
    columns = ["signal", "rank_ic", "top_quintile_mean_return", "n"]
    if follow is None or len(follow) == 0 or col not in follow:
        return pd.DataFrame(columns=columns)
    signals = {"composite score": "score", **COMPONENT_COLUMNS}
    if "quality_score" in follow:
        signals["quality"] = "quality_score"
    rows = []
    for label, column in signals.items():
        if column not in follow:
            continue
        data = follow.dropna(subset=[column, col])
        if len(data) < 20:
            rows.append({"signal": label, "rank_ic": np.nan,
                         "top_quintile_mean_return": np.nan, "n": len(data)})
            continue
        threshold = data[column].quantile(0.8)
        top = data[data[column] >= threshold]
        if data[column].nunique() < 2:
            # e.g. capitulation is neutral 0.5 unless variant D enables it.
            label = f"{label} (neutral in this variant)"
        rows.append({
            "signal": label,
            "rank_ic": rank_ic(data[column].astype(float), data[col].astype(float)),
            "top_quintile_mean_return": float(top[col].mean()) if len(top) else np.nan,
            "n": len(data),
        })
    return pd.DataFrame(rows, columns=columns)


def candidate_turnover(snapshots: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """How fast the eligible candidate list churns between snapshots.

    Turnover = 1 - Jaccard overlap of consecutive eligible sets;
    rank autocorrelation = Spearman of scores for names in both.
    """
    columns = ["snapshot_date", "candidates", "turnover", "rank_autocorrelation"]
    if snapshots is None or len(snapshots) == 0:
        return pd.DataFrame(columns=columns)
    snap = snapshots.copy()
    date_col = "snapshot_as_of" if "snapshot_as_of" in snap else "date"
    snap["snapshot_date"] = pd.to_datetime(snap[date_col], errors="coerce").dt.normalize()
    snap = snap.dropna(subset=["snapshot_date", "ticker"])
    if "eligible" not in snap:
        return pd.DataFrame(columns=columns)
    rows = []
    previous: pd.DataFrame | None = None
    for date, chunk in sorted(snap.groupby("snapshot_date")):
        eligible = chunk[chunk["eligible"].astype(bool)]
        if "score" in eligible:
            eligible = eligible.sort_values("score", ascending=False).head(top_n)
        current_set = set(eligible["ticker"].astype(str))
        turnover = np.nan
        autocorr = np.nan
        if previous is not None:
            prev_set = set(previous["ticker"].astype(str))
            union = current_set | prev_set
            turnover = 1.0 - (len(current_set & prev_set) / len(union)) if union else np.nan
            merged = previous[["ticker", "score"]].merge(
                chunk[["ticker", "score"]], on="ticker", suffixes=("_prev", "_now")
            ).dropna()
            if len(merged) >= 8:
                autocorr = rank_ic(merged["score_prev"].astype(float),
                                   merged["score_now"].astype(float))
        rows.append({"snapshot_date": date, "candidates": len(current_set),
                     "turnover": turnover, "rank_autocorrelation": autocorr})
        previous = chunk
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------
# Compare analytics
# --------------------------------------------------------------------------

# metric -> higher is better?
METRIC_DIRECTIONS = {
    "cagr": True, "total_return": True, "sharpe": True, "sortino": True,
    "max_drawdown": True,  # closer to zero is better
    "expectancy_per_trade": True, "win_rate": True, "rank_ic": True,
    "alpha_annualized": True, "information_ratio": True,
    "annualized_volatility": False, "turnover": False, "avg_hold_days": False,
    "num_trades": True, "avg_exposure": None,
}


def metrics_percentiles(metrics_by_variant: dict[str, dict]) -> pd.DataFrame:
    """Variant x metric percentile (0..1, 1 = best) for the heatmap.

    Direction-aware via METRIC_DIRECTIONS; metrics with unknown
    direction or a single variant get 0.5 (neutral), NaN stays NaN.
    """
    if not metrics_by_variant:
        return pd.DataFrame()
    frame = pd.DataFrame(metrics_by_variant).T
    keep = [c for c in METRIC_DIRECTIONS if c in frame.columns]
    frame = frame[keep].apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(index=frame.index, columns=frame.columns, dtype=float)
    for col in frame.columns:
        direction = METRIC_DIRECTIONS[col]
        values = frame[col]
        if direction is None or values.notna().sum() < 2:
            out[col] = np.where(values.notna(), 0.5, np.nan)
            continue
        ranked = values.rank(pct=True, method="average")
        out[col] = ranked if direction else 1.0 - ranked + (1.0 / max(len(values), 1))
        out.loc[values.isna(), col] = np.nan
    out.index.name = "variant"
    return out


def sweep_landscape(
    sweep: pd.DataFrame,
    x_column: str,
    y_column: str,
    value_column: str,
) -> pd.DataFrame:
    """Pivot sweep results into a parameter-landscape matrix.

    Duplicate (x, y) cells are averaged. Empty input -> empty frame;
    the viewer shows an honest empty state (sweep engine is Phase 5).
    """
    if sweep is None or len(sweep) == 0:
        return pd.DataFrame()
    needed = {x_column, y_column, value_column}
    if not needed.issubset(sweep.columns):
        return pd.DataFrame()
    data = sweep.dropna(subset=list(needed))
    if len(data) == 0:
        return pd.DataFrame()
    return data.pivot_table(index=y_column, columns=x_column,
                            values=value_column, aggfunc="mean").sort_index()


def trade_contribution(trades: pd.DataFrame, by: str = "ticker") -> pd.DataFrame:
    """Total P&L / trades / expectancy grouped by ticker or sector."""
    columns = [by, "trades", "total_pnl", "mean_return", "win_rate"]
    if trades is None or len(trades) == 0 or by not in trades:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, chunk in trades.groupby(by):
        returns = chunk["return_pct"].astype(float)
        rows.append({
            by: key, "trades": len(chunk),
            "total_pnl": float(chunk["pnl"].astype(float).sum()),
            "mean_return": float(returns.mean()),
            "win_rate": float((returns > 0).mean()),
        })
    return (pd.DataFrame(rows, columns=columns)
            .sort_values("total_pnl", ascending=False).reset_index(drop=True))


def path_trades(indicator_frame: pd.DataFrame, config) -> pd.DataFrame:
    """Simulate Dip Buyer entries/exits on one ticker's indicator frame.

    Same honesty rules as the backtester: signal at close, fill at next
    open, exit rules from strategy.exit_reason. Used by the Learn
    playground / anatomy-of-a-trade stepper. No costs (teaching view).
    """
    from dipbuyer.strategy import entry_trigger, exit_reason

    columns = ["ticker", "entry_signal_date", "entry_date", "entry_price",
               "exit_signal_date", "exit_date", "exit_price", "return_pct",
               "hold_days", "exit_reason"]
    if indicator_frame is None or len(indicator_frame) < 3:
        return pd.DataFrame(columns=columns)
    df = indicator_frame.sort_values("date").reset_index(drop=True)
    records = df.to_dict("records")
    trades: list[dict] = []
    position: dict | None = None
    pending: tuple[str, int, str | None] | None = None  # side, signal idx, reason
    for i, row in enumerate(records):
        if pending is not None:
            side, signal_idx, reason = pending
            pending = None
            if side == "buy" and position is None:
                position = {
                    "ticker": row.get("ticker", "DEMO"),
                    "entry_signal_date": records[signal_idx]["date"],
                    "entry_date": row["date"],
                    "entry_price": float(row["open"]),
                    "entry_idx": i,
                    "entry_atr": float(row.get("atr14") or np.nan),
                }
            elif side == "sell" and position is not None:
                exit_price = float(row["open"])
                trades.append({
                    "ticker": position["ticker"],
                    "entry_signal_date": position["entry_signal_date"],
                    "entry_date": position["entry_date"],
                    "entry_price": position["entry_price"],
                    "exit_signal_date": records[signal_idx]["date"],
                    "exit_date": row["date"],
                    "exit_price": exit_price,
                    "return_pct": exit_price / position["entry_price"] - 1.0,
                    "hold_days": i - position["entry_idx"],
                    "exit_reason": reason,
                })
                position = None
        if i == len(records) - 1:
            break
        if position is not None:
            reason = exit_reason(
                row, config,
                entry_price=position["entry_price"],
                entry_atr=position["entry_atr"],
                hold_days=i - position["entry_idx"],
            )
            if reason is not None:
                pending = ("sell", i, reason)
        elif entry_trigger(row, config):
            pending = ("buy", i, None)
    return pd.DataFrame(trades, columns=columns)
