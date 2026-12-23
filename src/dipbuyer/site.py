"""Static snapshot site builder (GitHub Pages viewer).

The workflow this supports is deliberately *not* live:

1. Build and test locally (Streamlit dashboard, CLI scan/backtest).
2. Preview the snapshot with ``scripts/build_site.py`` (same generator
   code path CI uses) and review it.
3. Merge to ``main``: the publish workflow
   (.github/workflows/publish-site.yml) runs the study from main and
   pushes only the webpage files to the ``gh-pages`` branch, which
   GitHub Pages serves. Between publishes the page is frozen — it
   always states when it was generated, how old the data is, and which
   main commit it came from. A snapshot that pretends to be live
   would be a lie.

Design choices (see docs/SITE.md for the research behind them):

- No new dependencies: stdlib + the pandas/numpy the engine already
  uses. Streamlit/Plotly are *not* needed to build the site (Streamlit
  needs a running Python server, so it cannot run on GitHub Pages).
- One self-contained ``index.html``: inline CSS, inline SVG charts,
  zero external requests, zero JavaScript, relative paths only (a
  project site is served under ``/<repo>/``, so absolute paths break).
- Mobile-first, answer-first, progressive disclosure with native
  ``<details>`` (tap-friendly, no hover-only information), dark/light
  via ``prefers-color-scheme``, colorblind-safe blue/orange palette
  (never green/red alone — signs and labels carry the meaning too),
  print-friendly.
- ``snapshot.json`` carries the same data plus provenance
  (``schema_version``, generated-at, data as-of, demo vs real), so the
  published copy is auditable and diffable in a pull request.
- Demo mode is deterministic synthetic data with ``DEMO-*`` tickers,
  labelled DEMO in the title, banner, and JSON. Real mode reads only
  the local ``data/`` cache and fails loudly if there is none — it
  never fabricates real-looking signals and never downloads.
"""

from __future__ import annotations

import html
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1

# Variants shown in the compare table by default (matches the CLI
# compare default A-H, plus GH = quality + earnings guardrails).
DEFAULT_COMPARE_VARIANTS = ["A", "B", "C", "D", "E", "F", "G", "H", "GH"]

MAX_TABLE_CANDIDATES = 100
MAX_CHART_POINTS = 520
WARMUP_CALENDAR_DAYS = 320  # ~200 trading days of SMA/momentum warm-up


class SiteBuildError(RuntimeError):
    """Raised when a snapshot cannot be built honestly (e.g. no cache)."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(value: Any) -> float | None:
    """JSON-safe float: NaN/inf/None become None, never a fake number."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {str(k): _clean(v) for k, v in metrics.items()}


def _split_reasons(text: Any) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _downsample_indices(n: int, limit: int = MAX_CHART_POINTS) -> list[int]:
    if n <= limit:
        return list(range(n))
    step = (n - 1) / (limit - 1)
    indices = sorted({round(i * step) for i in range(limit)})
    if indices[-1] != n - 1:
        indices.append(n - 1)
    return indices


def _monthly_returns(dates: pd.DatetimeIndex, equity: pd.Series) -> list[dict[str, Any]]:
    """Calendar-month returns table (QuantStats-style heatmap data)."""
    series = pd.Series(np.asarray(equity, dtype=float), index=pd.DatetimeIndex(dates))
    series = series.dropna()
    if len(series) < 2:
        return []
    month_end = series.resample("ME").last().dropna()
    monthly = month_end.pct_change()
    # First month: return from the first equity point to that month-end.
    if len(month_end):
        monthly.iloc[0] = month_end.iloc[0] / series.iloc[0] - 1.0
    rows: list[dict[str, Any]] = []
    for year, group in monthly.groupby(monthly.index.year):
        months: list[float | None] = [None] * 12
        for stamp, value in group.items():
            months[stamp.month - 1] = _clean(value)
        known = [m for m in months if m is not None]
        total = float(np.prod([1.0 + m for m in known]) - 1.0) if known else None
        rows.append({"year": int(year), "months": months, "total": _clean(total)})
    return rows


def _equity_payload(equity_df: pd.DataFrame) -> dict[str, Any]:
    """Normalize an engine equity frame to 'growth of 100' chart series."""
    df = equity_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    idx = _downsample_indices(len(df))
    df = df.iloc[idx].reset_index(drop=True)

    def normalized(column: str) -> list[float | None]:
        if column not in df:
            return [None] * len(df)
        values = df[column].astype(float)
        first = values.dropna()
        if len(first) == 0 or float(first.iloc[0]) == 0:
            return [None] * len(df)
        return [_clean(v) for v in (100.0 * values / float(first.iloc[0]))]

    strategy = normalized("equity")
    benchmark = normalized("benchmark_equity")
    # Drawdown from the full-resolution curve would be ideal; the
    # downsampled curve is what the chart shows, so derive it from the
    # same points the reader sees (honest to the picture).
    drawdown: list[float | None] = []
    peak = -math.inf
    for value in strategy:
        if value is None:
            drawdown.append(None)
            continue
        peak = max(peak, value)
        drawdown.append(_clean(value / peak - 1.0) if peak > 0 else None)
    exposure = (
        [_clean(v) for v in df["exposure"].astype(float)]
        if "exposure" in df
        else [None] * len(df)
    )
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in df["date"]],
        "strategy": strategy,
        "benchmark": benchmark,
        "drawdown": drawdown,
        "exposure": exposure,
    }


def _assemble(
    *,
    provenance: dict[str, Any],
    summary: dict[str, Any],
    candidates: list[dict[str, Any]],
    backtest_metrics: dict[str, Any],
    equity: dict[str, Any],
    monthly: list[dict[str, Any]],
    variants: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": provenance,
        "summary": summary,
        "candidates": candidates,
        "backtest": {
            "metrics": _clean_metrics(backtest_metrics),
            "equity": equity,
            "monthly_returns": monthly,
        },
        "variants": [
            {
                "variant": str(v["variant"]),
                "description": str(v.get("description", "")),
                "metrics": _clean_metrics(v["metrics"]),
            }
            for v in variants
        ],
    }


# ---------------------------------------------------------------------------
# Demo snapshot: deterministic synthetic data, unmistakably labelled
# ---------------------------------------------------------------------------

_DEMO_NAMES = [
    ("DEMO-ALPHA", "Synthetic Alpha (demo)", "Demo Technology"),
    ("DEMO-BRAVO", "Synthetic Bravo (demo)", "Demo Health"),
    ("DEMO-CHARLIE", "Synthetic Charlie (demo)", "Demo Energy"),
    ("DEMO-DELTA", "Synthetic Delta (demo)", "Demo Financials"),
    ("DEMO-ECHO", "Synthetic Echo (demo)", "Demo Industrials"),
    ("DEMO-FOXTROT", "Synthetic Foxtrot (demo)", "Demo Materials"),
    ("DEMO-GOLF", "Synthetic Golf (demo)", "Demo Consumer"),
    ("DEMO-HOTEL", "Synthetic Hotel (demo)", "Demo Utilities"),
]

_DEMO_VARIANT_DESCRIPTIONS = {
    "A": "Baseline: RSI(2) dip in an uptrend only.",
    "B": "A + z-score stretch confirmation.",
    "C": "Default: B + momentum filter + disaster stop.",
    "D": "C + capitulation boosters affect ranking.",
    "E": "C with the disaster stop off.",
    "F": "C with a fixed 3-day hold.",
    "G": "C + fundamentals quality filter.",
    "H": "C + earnings veto.",
    "GH": "C + quality filter + earnings veto.",
}


def build_demo_snapshot(
    generated_at: str | None = None,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Deterministic synthetic snapshot (seed 42) for layout review.

    Same inputs -> identical snapshot, so tests can pin it and a demo
    publish is reproducible. Tickers are ``DEMO-*`` and every surface
    (title, banner, JSON) says DEMO/synthetic: this must never be
    mistaken for real signals or real returns.
    """
    from dipbuyer.metrics import compute_metrics

    rng = np.random.default_rng(42)
    end = date(2026, 12, 22)
    dates = pd.bdate_range(end=end, periods=756)  # ~3 synthetic years

    bench_returns = rng.normal(0.00055, 0.0085, len(dates))
    benchmark = 100_000.0 * np.cumprod(1.0 + bench_returns)
    strategy_returns = 0.35 * bench_returns + rng.normal(0.00035, 0.0055, len(dates))
    strategy = 100_000.0 * np.cumprod(1.0 + strategy_returns)
    exposure = np.clip(0.45 + 0.25 * np.sin(np.arange(len(dates)) / 55.0), 0.05, 0.95)

    trade_returns = rng.normal(0.006, 0.028, 214)
    trades = pd.DataFrame(
        {
            "return_pct": trade_returns,
            "hold_days": rng.integers(1, 6, len(trade_returns)),
            "pnl": trade_returns * 9_000.0,
        }
    )
    metrics = compute_metrics(
        pd.Series(strategy, index=dates),
        trades,
        pd.Series(benchmark, index=dates),
        turnover=18.4,
        exposure=pd.Series(exposure, index=dates),
        rank_ic_value=0.041,
    )
    equity_df = pd.DataFrame(
        {
            "date": dates,
            "equity": strategy,
            "benchmark_equity": benchmark,
            "exposure": exposure,
        }
    )

    # Variant curves are small tilts of the main synthetic curve, so the
    # compare table reads as a plateau around variant C — and C's row
    # matches the tear sheet exactly, as it does in real mode.
    variants: list[dict[str, Any]] = []
    for i, name in enumerate(DEFAULT_COMPARE_VARIANTS):
        if name == "C":
            variants.append(
                {
                    "variant": name,
                    "description": _DEMO_VARIANT_DESCRIPTIONS[name],
                    "metrics": metrics,
                }
            )
            continue
        v_rng = np.random.default_rng(100 + i)
        tilt = (0.00004 * ((i * 7) % 5)) - 0.00006
        v_returns = strategy_returns + v_rng.normal(tilt, 0.0022, len(dates))
        v_equity = 100_000.0 * np.cumprod(1.0 + v_returns)
        v_trades = pd.DataFrame(
            {
                "return_pct": v_rng.normal(0.005, 0.03, 150 + 13 * i),
                "hold_days": v_rng.integers(1, 6, 150 + 13 * i),
                "pnl": v_rng.normal(40.0, 260.0, 150 + 13 * i),
            }
        )
        variants.append(
            {
                "variant": name,
                "description": _DEMO_VARIANT_DESCRIPTIONS[name],
                "metrics": compute_metrics(
                    pd.Series(v_equity, index=dates),
                    v_trades,
                    pd.Series(benchmark, index=dates),
                    turnover=12.0 + i,
                    exposure=pd.Series(exposure, index=dates),
                    rank_ic_value=0.02 + 0.004 * i,
                ),
            }
        )

    candidates: list[dict[str, Any]] = []
    for rank, (ticker, name, sector) in enumerate(_DEMO_NAMES, start=1):
        spark_rng = np.random.default_rng(500 + rank)
        trend = 100.0 * (1.0022 ** np.arange(57))
        dip = trend[-1] * np.array([0.965, 0.938, 0.921])
        spark = np.concatenate([trend, dip]) * (1.0 + spark_rng.normal(0, 0.004, 60))
        score = 94.0 - 4.5 * (rank - 1) - float(spark_rng.uniform(0, 1.5))
        candidates.append(
            {
                "rank": rank,
                "ticker": ticker,
                "name": name,
                "sector": sector,
                "score": round(score, 1),
                "components": {
                    "stretch": round(0.97 - 0.05 * (rank - 1), 3),
                    "context": round(0.82 - 0.03 * (rank - 1), 3),
                    "capitulation": round(0.55 + 0.04 * ((rank * 3) % 5), 3),
                    "low_risk": round(0.78 - 0.04 * (rank - 1), 3),
                },
                "close": round(float(spark[-1]), 2),
                "rsi": round(2.5 + 1.1 * (rank - 1), 1),
                "zscore": round(-2.6 + 0.18 * (rank - 1), 2),
                "ret5": round(-0.085 + 0.008 * (rank - 1), 4),
                "momentum_6_1": round(0.24 - 0.02 * (rank - 1), 4),
                "weight": round(0.11 - 0.012 * (rank - 1), 4) if rank <= 5 else None,
                "selected": rank <= 5,
                "reasons": [
                    "DEMO synthetic example — not a real stock or signal",
                    f"RSI(2)={2.5 + 1.1 * (rank - 1):.1f} (extreme oversold)",
                    f"z={-2.6 + 0.18 * (rank - 1):.2f} vs 20-day mean",
                    "above 200-day SMA (long-term uptrend)",
                ],
                "flags": ["synthetic demo data", "earnings date unknown (demo)"],
                "sparkline": [round(float(v), 2) for v in spark],
            }
        )

    provenance = {
        "mode": "demo",
        "generated_at": generated_at or _now_iso(),
        "source_commit": source_commit or "local",
        "universe_size": len(_DEMO_NAMES),
        "data_as_of": end.isoformat(),
        "universe": "demo",
        "benchmark": "DEMO-BENCH",
        "variant": "C",
        "variant_description": _DEMO_VARIANT_DESCRIPTIONS["C"],
        "config_hash": "demo",
        "constituents_as_of": "synthetic",
        "backtest_start": dates[0].strftime("%Y-%m-%d"),
        "backtest_end": dates[-1].strftime("%Y-%m-%d"),
        "compare_variants": list(DEFAULT_COMPARE_VARIANTS),
        "source_note": (
            "Deterministic synthetic demo data (seed 42). DEMO-* tickers are "
            "invented; nothing here is a real signal, price, or return."
        ),
        "warnings": ["DEMO snapshot: synthetic data for layout review only."],
    }
    summary = {
        "candidate_count": len(candidates),
        "selected_count": sum(1 for c in candidates if c["selected"]),
        "regime_exposure": 0.5,
        "top_ticker": candidates[0]["ticker"],
        "top_score": candidates[0]["score"],
    }
    return _assemble(
        provenance=provenance,
        summary=summary,
        candidates=candidates,
        backtest_metrics=metrics,
        equity=_equity_payload(equity_df),
        monthly=_monthly_returns(dates, pd.Series(strategy, index=dates)),
        variants=variants,
    )


# ---------------------------------------------------------------------------
# Real snapshot: engine APIs over the local cache only (never downloads)
# ---------------------------------------------------------------------------


def build_real_snapshot(
    *,
    config_dir: str | Path,
    data_dir: str | Path,
    universe_name: str = "sp500",
    variant_name: str = "C",
    compare_variants: list[str] | None = None,
    start: date = date(2015, 1, 1),
    scan_date: date | None = None,
    generated_at: str | None = None,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Build a snapshot from cached prices in ``data_dir``.

    Uses the same engine path as the CLI (scan + backtest + compare),
    cache-only: if prices are missing this raises ``SiteBuildError``
    with the download command instead of inventing numbers. Publishing
    is a reviewed, occasional act, so the compare backtests (one per
    variant) are allowed to take a while on a full universe.
    """
    from dipbuyer.backtest import run_backtest
    from dipbuyer.config import get_variant, load_variants
    from dipbuyer.data.cache import PriceCache
    from dipbuyer.data.fundamentals import (
        CachedEarningsProvider,
        CachedFundamentalsProvider,
    )
    from dipbuyer.portfolio import regime_exposure, target_weights
    from dipbuyer.scoring import ranked_candidates, select_candidates
    from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
    from dipbuyer.universe import load_universe

    config_dir = Path(config_dir)
    data_dir = Path(data_dir)
    compare = list(compare_variants or DEFAULT_COMPARE_VARIANTS)

    universe = load_universe(universe_name, config_dir)
    variants_by_name = load_variants(config_dir / "variants.yaml")
    config = get_variant(config_dir / "variants.yaml", variant_name)
    unknown = [name for name in compare if name not in variants_by_name]
    if unknown:
        raise SiteBuildError(
            f"Unknown compare variant(s) {unknown}. Available: {sorted(variants_by_name)}"
        )

    cache = PriceCache(data_dir / "cache")
    prices = cache.load(universe.tickers)
    benchmark = cache.load([universe.benchmark])
    if len(prices) == 0 or len(benchmark) == 0:
        raise SiteBuildError(
            f"No cached prices for universe {universe.name!r} "
            f"(benchmark {universe.benchmark}) under {data_dir / 'cache'}. "
            "The site builder never downloads or fabricates data. Run first: "
            f"dipbuyer download-data --universe {universe.name}   "
            "(or build the labelled demo: python scripts/build_site.py --demo)"
        )

    data_as_of = scan_date or prices["date"].max().date()
    prices = prices[prices["date"] <= pd.Timestamp(data_as_of)].reset_index(drop=True)
    benchmark = benchmark[benchmark["date"] <= pd.Timestamp(data_as_of)].reset_index(
        drop=True
    )
    if len(prices) == 0:
        raise SiteBuildError(f"No cached prices on or before {data_as_of}.")

    # --- Scan (same wiring as `dipbuyer scan`) ---
    indicators = compute_indicator_frame(prices, benchmark, config.rsi_period)
    min_dv = config.min_dollar_volume or universe.min_dollar_volume
    fundamentals = CachedFundamentalsProvider(data_dir / "fundamentals.csv")
    earnings = CachedEarningsProvider(data_dir / "earnings.csv")
    snapshot = snapshot_for_date(
        indicators,
        universe.constituents,
        config,
        min_dv,
        as_of=pd.Timestamp(data_as_of),
        fundamentals_provider=fundamentals,
        earnings_provider=earnings,
    )
    ranked = ranked_candidates(snapshot)
    selected = select_candidates(ranked, config, slots=config.max_positions)
    bench_close = (
        benchmark.sort_values("date").set_index("date")["adj_close"]
        if len(benchmark)
        else pd.Series(dtype=float)
    )
    exposure = regime_exposure(bench_close, config)
    weights = target_weights(selected, config, exposure)
    weight_by_ticker = (
        {str(t): float(w) for t, w in zip(selected["ticker"], weights, strict=True)}
        if len(selected)
        else {}
    )

    spark_by_ticker: dict[str, list[float]] = {}
    for ticker, group in prices.sort_values("date").groupby("ticker"):
        spark_by_ticker[str(ticker)] = [
            round(float(v), 2) for v in group["adj_close"].tail(60)
        ]

    candidates: list[dict[str, Any]] = []
    for _, row in ranked.head(MAX_TABLE_CANDIDATES).iterrows():
        ticker = str(row["ticker"])
        candidates.append(
            {
                "rank": int(row["rank"]),
                "ticker": ticker,
                "name": str(row.get("name", ticker)),
                "sector": str(row.get("sector", "Unknown")),
                "score": _clean(row.get("score")),
                "components": {
                    "stretch": _clean(row.get("stretch_score")),
                    "context": _clean(row.get("context_score")),
                    "capitulation": _clean(row.get("capitulation_score")),
                    "low_risk": _clean(row.get("low_risk_score")),
                },
                "close": _clean(row.get("close")),
                "rsi": _clean(row.get("rsi")),
                "zscore": _clean(row.get("zscore20")),
                "ret5": _clean(row.get("ret5")),
                "momentum_6_1": _clean(row.get("momentum_6_1")),
                "weight": _clean(weight_by_ticker.get(ticker)),
                "selected": ticker in weight_by_ticker,
                "reasons": _split_reasons(row.get("explanations")),
                "flags": _split_reasons(row.get("risk_flags")),
                "sparkline": spark_by_ticker.get(ticker, []),
            }
        )

    # --- Backtests (main variant + compare set, cache-only) ---
    cache_start = prices["date"].min().date()
    effective_start = max(start, cache_start + timedelta(days=WARMUP_CALENDAR_DAYS))
    if (data_as_of - effective_start).days < 60:
        raise SiteBuildError(
            f"Cached history is too short for a backtest snapshot: cache starts "
            f"{cache_start}, data as-of {data_as_of}, and ~{WARMUP_CALENDAR_DAYS} "
            "days are needed for indicator warm-up before trading can start. "
            f"Download more history: dipbuyer download-data --universe {universe.name}"
        )

    def run_one(name: str):
        return run_backtest(
            prices,
            universe.constituents,
            variants_by_name[name],
            universe_name=universe.name,
            benchmark_ticker=universe.benchmark,
            benchmark_prices=benchmark,
            min_dollar_volume=universe.min_dollar_volume,
            start=effective_start,
            end=data_as_of,
            fundamentals_provider=fundamentals,
            earnings_provider=earnings,
        )

    main_result = run_one(variant_name)
    variant_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for name in compare:
        result = main_result if name == variant_name else run_one(name)
        variant_rows.append(
            {
                "variant": name,
                "description": variants_by_name[name].description,
                "metrics": result.metrics,
            }
        )
        for warning in result.warnings:
            if warning not in warnings:
                warnings.append(warning)
    universe_size = len(universe.tickers)
    if universe_size < 100:
        # The shipped constituent lists are small seeds. A CI publish
        # runs on them until they are refreshed, and the page must say
        # so rather than imply full-index coverage.
        warnings.insert(
            0,
            f"Seed universe: only {universe_size} tickers in "
            f"config/universes/{universe.name}.csv (not the full index). "
            "Refresh constituents before treating this as a full study; "
            "see README.",
        )
    if len(ranked) > MAX_TABLE_CANDIDATES:
        warnings.append(
            f"Candidate table shows the top {MAX_TABLE_CANDIDATES} of "
            f"{len(ranked)} eligible candidates."
        )

    equity_df = main_result.equity
    equity_dates = pd.DatetimeIndex(pd.to_datetime(equity_df["date"]))
    provenance = {
        "mode": "real",
        "generated_at": generated_at or _now_iso(),
        "source_commit": source_commit or "local",
        "universe_size": universe_size,
        "data_as_of": data_as_of.isoformat(),
        "universe": universe.name,
        "benchmark": universe.benchmark,
        "variant": config.name,
        "variant_description": config.description,
        "config_hash": config.config_hash(),
        "constituents_as_of": universe.as_of,
        "backtest_start": equity_dates.min().strftime("%Y-%m-%d"),
        "backtest_end": equity_dates.max().strftime("%Y-%m-%d"),
        "compare_variants": compare,
        "source_note": (
            "Built locally from cached data/ prices (no download during the "
            "site build). Scan, backtest, and variant compare use the same "
            "engine as the CLI; costs modeled, taxes not."
        ),
        "warnings": warnings,
    }
    summary = {
        "candidate_count": int(len(ranked)),
        "selected_count": int(len(selected)),
        "regime_exposure": _clean(exposure),
        "top_ticker": candidates[0]["ticker"] if candidates else None,
        "top_score": candidates[0]["score"] if candidates else None,
    }
    return _assemble(
        provenance=provenance,
        summary=summary,
        candidates=candidates,
        backtest_metrics=main_result.metrics,
        equity=_equity_payload(equity_df),
        monthly=_monthly_returns(equity_dates, equity_df["equity"].astype(float)),
        variants=variant_rows,
    )


def write_site(snapshot: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write the webpage files into ``out_dir``.

    Exactly three files: ``index.html``, ``snapshot.json``, and an
    empty ``.nojekyll`` (tells GitHub Pages branch publishing to serve
    the files as-is instead of running them through Jekyll). Nothing
    else in the directory is touched or deleted, so pointing this at a
    folder with other files in it is safe; the publish workflow builds
    into a clean directory, so ``gh-pages`` ends up with only these.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.html"
    json_path = out / "snapshot.json"
    nojekyll_path = out / ".nojekyll"
    index_path.write_text(render_html(snapshot), encoding="utf-8")
    json_path.write_text(
        json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    nojekyll_path.write_text("", encoding="utf-8")
    return [index_path, json_path, nojekyll_path]


# ---------------------------------------------------------------------------
# HTML rendering: one self-contained file, inline CSS + SVG, no JavaScript
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    return f"{value * 100:{sign}.{digits}f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _int(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _svg_sparkline(values: list[float], label: str) -> str:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(clean) < 2:
        return '<span class="muted">no chart</span>'
    lo, hi = min(clean), max(clean)
    span = (hi - lo) or 1.0
    width, height, pad = 120.0, 36.0, 3.0
    points = " ".join(
        f"{pad + i * (width - 2 * pad) / (len(clean) - 1):.1f},"
        f"{height - pad - (v - lo) / span * (height - 2 * pad):.1f}"
        for i, v in enumerate(clean)
    )
    last_x = width - pad
    last_y = height - pad - (clean[-1] - lo) / span * (height - 2 * pad)
    return (
        f'<svg class="spark" viewBox="0 0 120 36" role="img" '
        f'aria-label="{_esc(label)}">'
        f'<polyline points="{points}" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linejoin="round"/>'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.6" fill="currentColor"/>'
        "</svg>"
    )


def _svg_chart(
    series: list[tuple[str, list[float | None], str]],
    dates: list[str],
    *,
    y_format: str = "number",
    area_first: bool = False,
    label: str = "chart",
) -> str:
    """Inline SVG line chart. Series: (name, values, css class)."""
    all_values = [v for _, values, _ in series for v in values if v is not None]
    if len(all_values) < 2 or not dates:
        return '<p class="muted">Not enough data to chart.</p>'
    lo, hi = min(all_values), max(all_values)
    if area_first:  # drawdown: always include the 0% waterline
        hi = max(hi, 0.0)
    pad_value = (hi - lo) * 0.06 or 1.0
    lo -= pad_value
    hi += pad_value
    left, right, top, bottom = 58.0, 712.0, 14.0, 232.0

    def x_at(i: int, n: int) -> float:
        return left + (right - left) * (i / max(n - 1, 1))

    def y_at(v: float) -> float:
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    def fmt(v: float) -> str:
        return f"{v * 100:.0f}%" if y_format == "pct" else f"{v:,.0f}"

    parts = [
        f'<svg class="chart" viewBox="0 0 720 260" role="img" aria-label="{_esc(label)}">'
    ]
    for frac in (0.0, 0.5, 1.0):
        value = lo + frac * (hi - lo)
        y = y_at(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>'
            f'<text x="{left - 6:.0f}" y="{y + 4:.1f}" class="axis" '
            f'text-anchor="end">{_esc(fmt(value))}</text>'
        )
    if lo < 0 < hi:
        y = y_at(0.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="zero"/>'
        )
    for s_idx, (_name, values, css_class) in enumerate(series):
        pts = [
            (x_at(i, len(values)), y_at(v))
            for i, v in enumerate(values)
            if v is not None
        ]
        if len(pts) < 2:
            continue
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if area_first and s_idx == 0:
            zero_y = y_at(0.0)
            area_points = (
                f"{pts[0][0]:.1f},{zero_y:.1f} " + points
                + f" {pts[-1][0]:.1f},{zero_y:.1f}"
            )
            parts.append(f'<polygon points="{area_points}" class="area-dd"/>')
        parts.append(
            f'<polyline points="{points}" fill="none" class="{css_class}" '
            'stroke-width="2.2" stroke-linejoin="round"/>'
        )
    parts.append(
        f'<text x="{left:.0f}" y="252" class="axis">{_esc(dates[0])}</text>'
        f'<text x="{right:.0f}" y="252" class="axis" text-anchor="end">'
        f"{_esc(dates[-1])}</text></svg>"
    )
    return "".join(parts)


_CSS = """
:root{color-scheme:light dark;--bg:#f7f7f5;--surface:#ffffff;--text:#1a1d21;
--muted:#5b6470;--border:#d9dde2;--accent:#0072b2;--accent2:#d55e00;
--warn-bg:#fff3d6;--warn-border:#d9a400;--demo-bg:#fde8e0;--demo-border:#d55e00;
--chip:#eef3f7;--shadow:0 1px 3px rgba(0,0,0,.08)}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--surface:#1c1f24;
--text:#eceff3;--muted:#a7b0bc;--border:#343a42;--accent:#56b4e9;
--accent2:#f0a35e;--warn-bg:#3a2f10;--warn-border:#d9a400;--demo-bg:#3d2113;
--demo-border:#f0a35e;--chip:#232a32;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:960px;margin:0 auto;padding:16px 14px 48px}
h1{font-size:1.55rem;line-height:1.2;margin:.2em 0 .3em}
h2{font-size:1.25rem;margin:1.6em 0 .3em}
h3{font-size:1.05rem;margin:1.2em 0 .3em}
p{margin:.45em 0}.muted{color:var(--muted)}.small{font-size:.88rem}
a{color:var(--accent)}
.banner{border:1.5px solid var(--warn-border);background:var(--warn-bg);
border-radius:12px;padding:12px 14px;margin:12px 0}
.banner.demo{border-color:var(--demo-border);background:var(--demo-bg)}
.banner strong{letter-spacing:.02em}
.nav{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.nav a{background:var(--chip);border:1px solid var(--border);border-radius:999px;
padding:10px 16px;text-decoration:none;color:var(--text);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:14px 0}
@media(min-width:640px){.kpis{grid-template-columns:repeat(4,1fr)}}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:12px;
padding:12px;box-shadow:var(--shadow)}
.kpi .label{font-size:.8rem;color:var(--muted);text-transform:uppercase;
letter-spacing:.05em}
.kpi .value{font-size:1.45rem;font-weight:700;line-height:1.15;margin:.15em 0}
.kpi .sub{font-size:.86rem;color:var(--muted)}
.cards{display:grid;gap:12px}
@media(min-width:720px){.cards{grid-template-columns:1fr 1fr}}
.card{background:var(--surface);border:1px solid var(--border);border-radius:14px;
padding:14px;box-shadow:var(--shadow)}
.card-head{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.rank{color:var(--muted);font-weight:700}
.ticker{font-size:1.2rem;font-weight:800;letter-spacing:.01em}
.score{font-size:1.5rem;font-weight:800;color:var(--accent);text-align:right}
.score .of{font-size:.8rem;color:var(--muted);font-weight:600}
.badge{display:inline-block;background:var(--accent);color:#fff;border-radius:999px;
padding:2px 10px;font-size:.8rem;font-weight:700}
@media(prefers-color-scheme:dark){.badge{color:#0b1520}}
.spark{width:120px;height:36px;color:var(--accent);flex:none}
.card-top{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}
.bars{margin:10px 0}
.bar-row{display:grid;grid-template-columns:104px 1fr 44px;gap:8px;align-items:center;
font-size:.86rem;margin:4px 0}
.bar-track{background:var(--chip);border-radius:6px;height:12px;overflow:hidden}
.bar-fill{background:var(--accent);height:100%;border-radius:6px}
.bar-fill.alt{background:var(--accent2)}
ul.reasons,ul.flags{margin:.4em 0;padding-left:1.2em}
ul.flags{color:var(--muted)}
details{background:var(--surface);border:1px solid var(--border);border-radius:12px;
padding:4px 14px;margin:12px 0}
summary{cursor:pointer;font-weight:700;padding:12px 0;min-height:44px}
.table-wrap{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:right;
white-space:nowrap}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--muted);font-size:.82rem;text-transform:uppercase;
letter-spacing:.04em}
td.heat{border-radius:4px;font-variant-numeric:tabular-nums}
.chart{width:100%;height:auto;background:var(--surface);
border:1px solid var(--border);border-radius:12px}
.grid{stroke:var(--border);stroke-width:1}
.zero{stroke:var(--muted);stroke-width:1;stroke-dasharray:4 4}
.axis{fill:var(--muted);font-size:13px}
.line-strategy{stroke:var(--accent)}
.line-bench{stroke:var(--accent2);stroke-dasharray:7 5}
.line-dd{stroke:var(--accent2)}
.area-dd{fill:var(--accent2);opacity:.22}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:.92rem;margin:6px 0}
.swatch{display:inline-block;width:22px;height:0;border-top:3px solid var(--accent);
vertical-align:middle;margin-right:6px}
.swatch.bench{border-top:3px dashed var(--accent2)}
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 14px}
dt{font-weight:700}dd{margin:0}
footer{margin-top:36px;border-top:1px solid var(--border);padding-top:14px;
color:var(--muted);font-size:.9rem}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
@media print{body{background:#fff;color:#000}.nav{display:none}
.card,.kpi,details,.chart{box-shadow:none;break-inside:avoid}
main{max-width:none}a{color:#000;text-decoration:none}}
"""


def _heat_style(value: float | None, scale: float = 0.08) -> str:
    """Blue = positive, orange = negative; the signed number is always
    shown too, so color is never the only encoding."""
    if value is None or value == 0:
        return ""
    alpha = min(abs(value) / scale, 1.0) * 0.5
    rgb = "0,114,178" if value > 0 else "213,94,0"
    return f' style="background:rgba({rgb},{alpha:.2f})"'


def _component_bars(components: dict[str, float | None]) -> str:
    labels = [
        ("stretch", "Stretch", ""),
        ("context", "Context", ""),
        ("capitulation", "Capitulation", " alt"),
        ("low_risk", "Low risk", ""),
    ]
    rows = []
    for key, label, alt in labels:
        value = components.get(key)
        width = 0.0 if value is None else max(0.0, min(1.0, value)) * 100
        rows.append(
            f'<div class="bar-row"><span>{label}</span>'
            f'<span class="bar-track"><span class="bar-fill{alt}" '
            f'style="display:block;width:{width:.0f}%"></span></span>'
            f"<span>{_pct(value, 0)}</span></div>"
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def _candidate_card(candidate: dict[str, Any]) -> str:
    badge = ""
    if candidate.get("selected"):
        weight = _pct(candidate.get("weight"))
        badge = f' <span class="badge">selected · target {weight}</span>'
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in candidate.get("reasons", []))
    flags = "".join(f"<li>{_esc(f)}</li>" for f in candidate.get("flags", []))
    flags_html = (
        f'<p class="small muted">Risk flags</p><ul class="flags">{flags}</ul>'
        if flags else ""
    )
    return f"""
<article class="card">
  <div class="card-top">
    <div>
      <div><span class="rank">#{_esc(candidate.get('rank'))}</span>
      <span class="ticker">{_esc(candidate.get('ticker'))}</span>{badge}</div>
      <div class="muted small">{_esc(candidate.get('name'))} ·
      {_esc(candidate.get('sector'))}</div>
      <div class="small">Close {_num(candidate.get('close'))} ·
      RSI(2) {_num(candidate.get('rsi'), 1)} ·
      z {_num(candidate.get('zscore'))} ·
      5-day {_pct(candidate.get('ret5'), 1, signed=True)} ·
      6-1 momentum {_pct(candidate.get('momentum_6_1'), 0, signed=True)}</div>
    </div>
    <div>
      <div class="score">{_num(candidate.get('score'), 1)}<span class="of"> /100</span></div>
      {_svg_sparkline(candidate.get('sparkline', []),
                      f"60-day price sparkline for {candidate.get('ticker')}")}
      <div class="muted small" style="text-align:right">last 60 sessions</div>
    </div>
  </div>
  {_component_bars(candidate.get('components', {}))}
  <ul class="reasons">{reasons}</ul>
  {flags_html}
</article>"""


def _candidates_table(candidates: list[dict[str, Any]]) -> str:
    rows = []
    for c in candidates:
        rows.append(
            "<tr>"
            f"<td>{_esc(c.get('rank'))}</td><td><strong>{_esc(c.get('ticker'))}</strong></td>"
            f"<td>{_num(c.get('score'), 1)}</td><td>{_num(c.get('rsi'), 1)}</td>"
            f"<td>{_num(c.get('zscore'))}</td>"
            f"<td>{_pct(c.get('ret5'), 1, signed=True)}</td>"
            f"<td>{_pct(c.get('momentum_6_1'), 0, signed=True)}</td>"
            f"<td>{_esc(c.get('sector'))}</td>"
            f"<td>{'yes' if c.get('selected') else '—'}</td></tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Rank</th><th>Ticker</th>'
        "<th>Score</th><th>RSI(2)</th><th>z</th><th>5-day</th><th>6-1 mom</th>"
        "<th>Sector</th><th>Selected</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _monthly_heatmap(monthly: list[dict[str, Any]]) -> str:
    if not monthly:
        return '<p class="muted">No monthly returns to show.</p>'
    header = "".join(
        f"<th>{m}</th>"
        for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Year"]
    )
    rows = []
    for row in monthly:
        cells = [f"<td><strong>{_esc(row['year'])}</strong></td>"]
        for value in [*row["months"], row["total"]]:
            text = "·" if value is None else _pct(value, 1, signed=True)
            cells.append(f'<td class="heat"{_heat_style(value)}>{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr><th>Year</th>'
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _variants_table(variants: list[dict[str, Any]]) -> str:
    if not variants:
        return '<p class="muted">No variant comparison in this snapshot.</p>'
    columns: list[tuple[str, str, str]] = [
        ("cagr", "CAGR", "pct"),
        ("sharpe", "Sharpe", "num"),
        ("max_drawdown", "Max DD", "pct"),
        ("win_rate", "Win rate", "pct"),
        ("expectancy_per_trade", "Expect./trade", "pct"),
        ("num_trades", "Trades", "int"),
        ("avg_exposure", "Avg exposure", "pct"),
        ("rank_ic", "Rank IC", "num3"),
    ]
    # Percentile shading per column: read the table as a landscape
    # (a plateau of good cells), not a leaderboard (one glowing cell
    # is usually curve-fit). Higher is better for every shaded column;
    # max drawdown is negative, so closer to zero shades darker.
    shaded = {"cagr", "sharpe", "max_drawdown", "win_rate",
              "expectancy_per_trade", "rank_ic"}
    ranks: dict[str, dict[int, float]] = {}
    for key, _label, _kind in columns:
        if key not in shaded:
            continue
        values = sorted(
            (v["metrics"].get(key), i)
            for i, v in enumerate(variants)
            if v["metrics"].get(key) is not None
        )
        ranks[key] = {
            i: (pos / max(len(values) - 1, 1)) for pos, (_val, i) in enumerate(values)
        }

    def fmt(kind: str, value: float | None) -> str:
        if kind == "pct":
            return _pct(value)
        if kind == "int":
            return _int(value)
        if kind == "num3":
            return _num(value, 3)
        return _num(value)

    header = "".join(f"<th>{label}</th>" for _k, label, _kind in columns)
    rows = []
    for i, variant in enumerate(variants):
        cells = [f"<td><strong>{_esc(variant['variant'])}</strong></td>"]
        for key, _label, kind in columns:
            value = variant["metrics"].get(key)
            style = ""
            if key in ranks and i in ranks[key]:
                alpha = ranks[key][i] * 0.45
                style = f' style="background:rgba(0,114,178,{alpha:.2f})"'
            cells.append(f'<td class="heat"{style}>{fmt(kind, value)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    descriptions = "".join(
        f"<li><strong>{_esc(v['variant'])}</strong> — {_esc(v['description'])}</li>"
        for v in variants
    )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Variant</th>'
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + "<details><summary>What each variant means</summary><ul>"
        + descriptions
        + "</ul></details>"
    )


_GLOSSARY = [
    ("Score (0-100)",
     "How strongly a stock matches the dip pattern today, ranked against "
     "its peers: stretch 40%, context 30%, capitulation 15%, low risk 15%."),
    ("RSI(2)",
     "A 0-100 gauge of the last 2 days' moves. Below 10 means the drop "
     "was unusually sharp; below 5 is extreme."),
    ("z-score",
     "How far the price sits below its 20-day average, in standard "
     "deviations. -1.5 or lower is the stretch we look for."),
    ("200-day SMA",
     "The average price over ~10 months. Above it = long-term uptrend "
     "(a good stock having a bad week, not a falling knife)."),
    ("6-1 momentum",
     "Return over the last 6 months excluding the most recent month. "
     "Positive means the stock was a winner before this dip."),
    ("Capitulation",
     "Clues that sellers panicked rather than repriced: closing near the "
     "day's low (low IBS), a volume spike, several down closes in a row."),
    ("CAGR",
     "Compound annual growth rate: the steady yearly return that would "
     "produce the same total result."),
    ("Sharpe ratio",
     "Return per unit of bumpiness. Higher is smoother for the same "
     "return; around 1 is good, above 2 is rare and worth doubting."),
    ("Max drawdown",
     "The worst peak-to-trough fall. It answers: how bad did holding "
     "this feel at the worst moment?"),
    ("Exposure",
     "Share of the portfolio actually invested (the rest is cash). "
     "Halved when the benchmark is below its 200-day average."),
    ("Rank IC",
     "Did higher scores actually predict better next-5-day returns? "
     "0 = no signal; small positive values (0.02-0.05) are typical."),
    ("Benchmark",
     "The do-nothing alternative (buy and hold the index ETF). Every "
     "strategy number here is shown next to it."),
    ("Survivorship bias",
     "Backtesting with today's index members silently drops companies "
     "that failed or were removed, flattering results. Warnings on "
     "this page say when that applies."),
]


def render_html(snapshot: dict[str, Any]) -> str:
    """Render one snapshot dict to a self-contained HTML page.

    Answer-first (banner + one-paragraph verdict + KPI tiles), then
    progressive disclosure: candidate cards, tear sheet, variant
    landscape, glossary. No JavaScript, no external requests, no
    absolute paths — safe under a project-site subpath and offline.
    """
    prov = snapshot["provenance"]
    summary = snapshot["summary"]
    candidates = snapshot["candidates"]
    metrics = snapshot["backtest"]["metrics"]
    equity = snapshot["backtest"]["equity"]
    demo = prov.get("mode") == "demo"

    title = (
        "DEMO — dipbuyer snapshot (synthetic data)"
        if demo
        else f"dipbuyer snapshot — {prov.get('universe')} variant {prov.get('variant')}"
    )
    demo_banner = (
        "<strong>DEMO — synthetic data.</strong> DEMO-* tickers are invented "
        "examples for checking the layout. Nothing on this page is a real "
        "stock, signal, or return.<br>"
        if demo
        else ""
    )
    warnings_html = ""
    if prov.get("warnings"):
        items = "".join(f"<li>{_esc(w)}</li>" for w in prov["warnings"])
        warnings_html = f"<ul>{items}</ul>"

    if candidates:
        verdict = (
            f"<strong>{_esc(summary.get('candidate_count'))} eligible "
            f"candidate(s)</strong> as of {_esc(prov.get('data_as_of'))}; top is "
            f"<strong>{_esc(summary.get('top_ticker'))}</strong> at score "
            f"{_num(summary.get('top_score'), 1)}/100, "
            f"{_esc(summary.get('selected_count'))} selected under the sector cap "
            f"at {_pct(summary.get('regime_exposure'), 0)} regime exposure. "
        )
    else:
        verdict = (
            f"<strong>No eligible candidates</strong> as of "
            f"{_esc(prov.get('data_as_of'))}. Cash is a position. "
        )
    verdict += (
        f"Backtest {_esc(prov.get('backtest_start'))} to "
        f"{_esc(prov.get('backtest_end'))}: CAGR {_pct(metrics.get('cagr'))} vs "
        f"benchmark {_pct(metrics.get('benchmark_cagr'))}, Sharpe "
        f"{_num(metrics.get('sharpe'))}, worst drawdown "
        f"{_pct(metrics.get('max_drawdown'))} vs benchmark "
        f"{_pct(metrics.get('benchmark_max_drawdown'))}, over "
        f"{_int(metrics.get('num_trades'))} trades. "
        "Past backtests are not expected returns — see the warnings and "
        "the Learn section."
    )

    kpis = [
        ("Candidates", _int(summary.get("candidate_count")),
         f"{_esc(summary.get('selected_count'))} selected · "
         f"{_pct(summary.get('regime_exposure'), 0)} regime exposure"),
        ("Top score", _num(summary.get("top_score"), 1),
         _esc(summary.get("top_ticker") or "none today")),
        ("CAGR", _pct(metrics.get("cagr")),
         f"benchmark {_pct(metrics.get('benchmark_cagr'))}"),
        ("Sharpe", _num(metrics.get("sharpe")),
         f"Sortino {_num(metrics.get('sortino'))}"),
        ("Max drawdown", _pct(metrics.get("max_drawdown")),
         f"benchmark {_pct(metrics.get('benchmark_max_drawdown'))}"),
        ("Trades", _int(metrics.get("num_trades")),
         f"win rate {_pct(metrics.get('win_rate'), 0)} · "
         f"avg hold {_num(metrics.get('avg_hold_days'), 1)}d"),
        ("Avg exposure", _pct(metrics.get("avg_exposure"), 0),
         "rest was cash"),
        ("Rank IC", _num(metrics.get("rank_ic"), 3),
         "score vs next-5-day return"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
        for label, value, sub in kpis
    )

    cards_html = (
        '<div class="cards">'
        + "".join(_candidate_card(c) for c in candidates[:10])
        + "</div>"
        if candidates
        else '<p><strong>No candidates today.</strong> Cash is a position — '
        "the filters found nothing stretched enough in an uptrend.</p>"
    )
    table_html = (
        "<details><summary>Full ranked table "
        f"({len(candidates)} shown)</summary>"
        + _candidates_table(candidates)
        + "</details>"
        if candidates
        else ""
    )

    equity_chart = _svg_chart(
        [
            ("Strategy", equity["strategy"], "line-strategy"),
            ("Benchmark", equity["benchmark"], "line-bench"),
        ],
        equity["dates"],
        label="Growth of 100: strategy versus benchmark",
    )
    drawdown_chart = _svg_chart(
        [("Drawdown", equity["drawdown"], "line-dd")],
        equity["dates"],
        y_format="pct",
        area_first=True,
        label="Drawdown (underwater) chart",
    )

    metric_rows = [
        ("Total return", _pct(metrics.get("total_return")),
         _pct(metrics.get("benchmark_total_return"))),
        ("CAGR", _pct(metrics.get("cagr")), _pct(metrics.get("benchmark_cagr"))),
        ("Max drawdown", _pct(metrics.get("max_drawdown")),
         _pct(metrics.get("benchmark_max_drawdown"))),
        ("Sharpe / Sortino",
         f"{_num(metrics.get('sharpe'))} / {_num(metrics.get('sortino'))}", "—"),
        ("Win rate", _pct(metrics.get("win_rate")), "—"),
        ("Expectancy / trade", _pct(metrics.get("expectancy_per_trade"), 2), "—"),
        ("Avg win / avg loss",
         f"{_pct(metrics.get('avg_win'))} / {_pct(metrics.get('avg_loss'))}", "—"),
        ("Alpha (ann.) / beta",
         f"{_pct(metrics.get('alpha_annualized'))} / {_num(metrics.get('beta'))}",
         "—"),
        ("Information ratio", _num(metrics.get("information_ratio")), "—"),
        ("Turnover (x avg equity)", _num(metrics.get("turnover"), 1), "—"),
        ("Avg exposure", _pct(metrics.get("avg_exposure")), "100%"),
    ]
    metric_table = (
        '<div class="table-wrap"><table><thead><tr><th>Metric</th>'
        f"<th>Variant {_esc(prov.get('variant'))}</th>"
        f"<th>Benchmark ({_esc(prov.get('benchmark'))})</th></tr></thead><tbody>"
        + "".join(
            f"<tr><td>{label}</td><td>{strategy}</td><td>{bench}</td></tr>"
            for label, strategy, bench in metric_rows
        )
        + "</tbody></table></div>"
    )

    glossary_html = "<dl>" + "".join(
        f"<dt>{_esc(term)}</dt><dd>{_esc(definition)}</dd>"
        for term, definition in _GLOSSARY
    ) + "</dl>"

    provenance_rows = [
        ("Mode", "DEMO (synthetic)" if demo else "Real data"),
        ("Generated at (UTC)", prov.get("generated_at")),
        ("Source commit (main)", prov.get("source_commit")),
        ("Universe size", f"{prov.get('universe_size')} tickers"),
        ("Data as of", prov.get("data_as_of")),
        ("Universe", prov.get("universe")),
        ("Benchmark", prov.get("benchmark")),
        ("Variant", f"{prov.get('variant')} — {prov.get('variant_description')}"),
        ("Config hash", prov.get("config_hash")),
        ("Constituents as of", prov.get("constituents_as_of")),
        ("Backtest window",
         f"{prov.get('backtest_start')} to {prov.get('backtest_end')}"),
        ("Compare variants", ", ".join(prov.get("compare_variants", []))),
        ("Snapshot schema", f"v{snapshot.get('schema_version')}"),
        ("Source", prov.get("source_note")),
    ]
    provenance_html = "<dl>" + "".join(
        f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in provenance_rows
    ) + "</dl>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="description" content="dipbuyer mean-reversion snapshot: ranked dip
candidates, backtest tear sheet, and variant comparison. Research/paper only.">
<title>{_esc(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>{_esc(title)}</h1>
<p class="muted">Buy the dip, sell the bounce — a reviewed snapshot of the
local scanner/backtester, published on purpose. It does not update itself.</p>

<div class="banner{' demo' if demo else ''}" role="note">
{demo_banner}<strong>Snapshot, not live.</strong>
Generated {_esc(prov.get('generated_at'))} (UTC) · data as of
<strong>{_esc(prov.get('data_as_of'))}</strong> · universe
{_esc(prov.get('universe'))} · variant {_esc(prov.get('variant'))} ·
benchmark {_esc(prov.get('benchmark'))}. Numbers stay frozen until a new
copy is built locally, reviewed, and published.
{warnings_html}
</div>

<nav class="nav" aria-label="Sections">
<a href="#today">Today</a><a href="#backtest">Backtest</a>
<a href="#variants">Variants</a><a href="#learn">Learn</a>
<a href="snapshot.json">snapshot.json</a>
</nav>

<p>{verdict}</p>
<div class="kpis">{kpi_html}</div>

<h2 id="today">Today — ranked dip candidates</h2>
<p class="muted">Good stocks having a bad week: long-term uptrend, sharp
2-3 day drop. Score components are percentiles versus peers today.
“Selected” means it fits the position/sector caps at the current regime
exposure; target weight is paper sizing, not an order.</p>
{cards_html}
{table_html}

<h2 id="backtest">Backtest tear sheet</h2>
<p class="muted">Variant {_esc(prov.get('variant'))},
{_esc(prov.get('backtest_start'))} to {_esc(prov.get('backtest_end'))}.
Signal at the close, fill at the next open, costs included. Always read
the strategy next to the do-nothing benchmark.</p>
<div class="legend">
<span><span class="swatch"></span>Strategy (variant {_esc(prov.get('variant'))})</span>
<span><span class="swatch bench"></span>Benchmark ({_esc(prov.get('benchmark'))},
buy &amp; hold)</span>
</div>
{equity_chart}
<p class="small muted">Growth of 100 invested at the start of the window.</p>
<h3>Underwater (drawdown)</h3>
<p class="muted">How far below its previous peak the strategy sat, day by
day. The deepest point is the max drawdown in the tiles above.</p>
{drawdown_chart}
<h3>Monthly returns</h3>
<p class="muted">Blue = positive month, orange = negative; the signed
number is the return. Look for consistency, not one great month.</p>
{_monthly_heatmap(snapshot['backtest']['monthly_returns'])}
<h3>Metrics vs benchmark</h3>
{metric_table}

<h2 id="variants">Variant compare — read as a landscape</h2>
<p class="muted">Darker blue = better within that column. Trust a plateau
of decent cells across neighbouring variants; distrust a single glowing
cell — that is usually curve-fitting, not edge.</p>
{_variants_table(snapshot['variants'])}

<h2 id="learn">Learn — plain-English glossary</h2>
{glossary_html}

<details><summary>Provenance — exactly what this snapshot is</summary>
{provenance_html}
<p class="small muted">The machine-readable copy of everything on this
page is <a href="snapshot.json">snapshot.json</a> (relative link, same
folder). Publishing procedure and research notes live in docs/SITE.md in
the repository.</p>
</details>

<footer>
<p><strong>Research / paper-trading only — not financial advice.</strong>
No broker connection, no live trading. This page is public: anyone with
the link can read it, so never publish anything private in a snapshot.
Backtests flatter reality (survivorship, costs, taxes, and luck); compare
variants against each other, not against your rent.</p>
</footer>
</main>
</body>
</html>
"""
