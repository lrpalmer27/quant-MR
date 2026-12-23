"""Static snapshot site builder (GitHub Pages viewer).

Logan's principle: *nothing in the web version that doesn't happen in
the local version.* This module is therefore only a freezer, not a
second implementation:

- Same data paths as the local viewer/CLI: real mode reads the local
  ``data/`` cache populated by ``dipbuyer download-data`` (downloading
  is the normal path); demo mode uses ``dipbuyer.demo.make_demo_data``
  — the exact synthetic universe the Streamlit viewer explores.
- Same engine: ``compute_indicator_frame`` / ``snapshot_for_date`` /
  ``ranked_candidates`` / ``select_candidates`` for Today,
  ``run_backtest`` for the tear sheet and variant compare.
- Same analytics math: ``dipbuyer.analytics`` (regime summary, near
  misses, score components, drawdown periods, rolling stats, monthly/
  yearly returns, trade contribution, metric percentiles).
- Same charts: ``dipbuyer.charts`` Plotly builders, embedded once
  (Plotly JS inline, no CDN, no server) — the same figures the local
  viewer and the ``report.py`` HTML tear sheet show. The trade-off is
  page size (~5 MB raw, ~1.5 MB gzipped, mostly Plotly JS) versus the
  old hand-rolled inline-SVG page (~68 KB): consistency with the local
  viewer wins, per the principle above. The page is still a single
  self-contained file with relative paths only, safe under a
  project-site subpath (``/<repo>/``) and offline.

One results workflow, two speeds: locally, run smaller subsets
(``--only today`` / ``--only backtest`` / ``--only compare``, one
universe/variant) into gitignored ``results/`` without waiting for
everything; publishing via GitHub Actions runs the full workflow
(``--full``: all sections) from ``main`` and pushes only the webpage
files to ``gh-pages``. A partial snapshot is labelled as partial on
the page so a local subset is never mistaken for the published copy.

Interactive local pages (Stock detail, Signal Lab, Learn playground)
stay local — the snapshot freezes the Today / Backtest / Compare
results plus the glossary. It contains no web-only computation.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = 2

# Variants shown in the compare section by default (matches the CLI
# compare default A-H, plus GH = quality + earnings guardrails).
DEFAULT_COMPARE_VARIANTS = ["A", "B", "C", "D", "E", "F", "G", "H", "GH"]

ALL_SECTIONS = ("watchlist", "today", "backtest", "compare")

MAX_TABLE_CANDIDATES = 100
MAX_CHART_POINTS = 520
MAX_COMPARE_POINTS = 260


class SiteBuildError(RuntimeError):
    """Raised when a snapshot cannot be built honestly (e.g. no cache)."""


def normalize_sections(sections: Any = None) -> tuple[str, ...]:
    """Validate a section subset; default is the full workflow."""
    if sections is None:
        return ALL_SECTIONS
    if isinstance(sections, str):
        sections = [s.strip() for s in sections.split(",") if s.strip()]
    chosen = tuple(dict.fromkeys(str(s).lower() for s in sections))
    unknown = [s for s in chosen if s not in ALL_SECTIONS]
    if unknown or not chosen:
        raise SiteBuildError(
            f"Unknown section(s) {unknown or list(chosen)}. "
            f"Choose from: {', '.join(ALL_SECTIONS)} (or --full)."
        )
    # Canonical order regardless of CLI order.
    return tuple(s for s in ALL_SECTIONS if s in chosen)


# ---------------------------------------------------------------------------
# Small helpers (presentation / JSON safety only — no study math)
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


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, str):
        return value
    number = _clean(value)
    return number if number is not None else str(value)


def _records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    if frame is None or len(frame) == 0:
        return []
    cols = [c for c in columns if c in frame.columns]
    return [
        {c: _json_value(row.get(c)) for c in cols}
        for row in frame.to_dict("records")
    ]


def _downsample(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Evenly spaced rows incl. first/last (chart payload size only).

    Analytics are computed on the full frame before this is applied;
    downsampling only thins what the frozen chart draws.
    """
    if len(frame) <= limit:
        return frame
    step = (len(frame) - 1) / (limit - 1)
    idx = sorted({round(i * step) for i in range(limit)})
    return frame.iloc[idx].reset_index(drop=True)


def _columns(
    frame: pd.DataFrame, columns: list[str], limit: int = MAX_CHART_POINTS
) -> dict[str, list[Any]]:
    if frame is None or len(frame) == 0:
        return {c: [] for c in columns}
    cols = [c for c in columns if c in frame.columns]
    thin = _downsample(frame.reset_index(drop=True), limit)
    return {c: [_json_value(v) for v in thin[c]] for c in cols}


def _frame(payload: dict[str, list[Any]] | None) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    frame = pd.DataFrame(payload)
    for col in ("date", "entry_date", "exit_date", "entry_signal_date",
                "exit_signal_date", "peak_date", "trough_date",
                "recovery_date"):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")
    return frame


# ---------------------------------------------------------------------------
# Study inputs: real cache vs demo dataset (the viewer's two modes)
# ---------------------------------------------------------------------------


@dataclass
class _Inputs:
    mode: str  # "real" | "demo"
    prices: pd.DataFrame
    benchmark_prices: pd.DataFrame
    constituents: pd.DataFrame
    fundamentals_provider: Any
    earnings_provider: Any
    universe_name: str
    benchmark_ticker: str
    min_dollar_volume: float
    variants: dict[str, Any]
    universe_size: int
    constituents_as_of: str
    source_note: str
    warnings: list[str]
    data_dir: Path = Path("data")


def _real_inputs(
    config_dir: Path, data_dir: Path, universe_name: str
) -> _Inputs:
    from dipbuyer.config import load_variants
    from dipbuyer.data.cache import PriceCache
    from dipbuyer.data.fundamentals import (
        CachedEarningsProvider,
        CachedFundamentalsProvider,
    )
    from dipbuyer.universe import load_universe

    universe = load_universe(universe_name, config_dir)
    variants = load_variants(config_dir / "variants.yaml")
    cache = PriceCache(data_dir / "cache")
    prices = cache.load(universe.tickers)
    benchmark = cache.load([universe.benchmark])
    if len(prices) == 0 or len(benchmark) == 0:
        raise SiteBuildError(
            f"No cached prices for universe {universe.name!r} "
            f"(benchmark {universe.benchmark}) under {data_dir / 'cache'}. "
            "Downloading data for the offline explorer is the normal path; "
            "the site builder never downloads or fabricates data. Run first: "
            f"dipbuyer download-data --universe {universe.name}   "
            "(demo is the explicit fallback: "
            "python scripts/build_site.py --demo)"
        )
    warnings: list[str] = []
    if len(universe.tickers) < 100:
        # The shipped constituent lists are small seeds. A CI publish
        # runs on them until they are refreshed, and the page must say
        # so rather than imply full-index coverage.
        warnings.append(
            f"Seed universe: only {len(universe.tickers)} tickers in "
            f"config/universes/{universe.name}.csv (not the full index). "
            "Refresh constituents before treating this as a full study; "
            "see README."
        )
    return _Inputs(
        mode="real",
        prices=prices,
        benchmark_prices=benchmark,
        constituents=universe.constituents,
        fundamentals_provider=CachedFundamentalsProvider(
            data_dir / "fundamentals.csv"
        ),
        earnings_provider=CachedEarningsProvider(data_dir / "earnings.csv"),
        universe_name=universe.name,
        benchmark_ticker=universe.benchmark,
        min_dollar_volume=universe.min_dollar_volume,
        variants=variants,
        universe_size=len(universe.tickers),
        constituents_as_of=str(universe.as_of),
        source_note=(
            "Built from the local data/ cache populated by "
            "`dipbuyer download-data` (no download during the site "
            "build). Same engine, analytics, and charts as the local "
            "viewer; costs modeled, taxes not."
        ),
        warnings=warnings,
        data_dir=data_dir,
    )


@lru_cache(maxsize=1)
def _demo_data():
    from dipbuyer.demo import make_demo_data

    return make_demo_data()


def _demo_inputs(config_dir: Path) -> _Inputs:
    from dipbuyer.config import load_variants
    from dipbuyer.demo import DEMO_LABEL

    demo = _demo_data()
    return _Inputs(
        mode="demo",
        prices=demo.prices,
        benchmark_prices=demo.benchmark_prices,
        constituents=demo.constituents,
        fundamentals_provider=demo.fundamentals_provider,
        earnings_provider=demo.earnings_provider,
        universe_name=demo.universe_name,
        benchmark_ticker=demo.benchmark_ticker,
        min_dollar_volume=demo.min_dollar_volume,
        variants=load_variants(config_dir / "variants.yaml"),
        universe_size=int(demo.constituents["ticker"].nunique()),
        constituents_as_of=str(demo.constituents["as_of"].iloc[0]),
        source_note=(
            f"{DEMO_LABEL}. Same demo dataset, engine, analytics, and "
            "charts as the local viewer's DEMO mode; nothing here is a "
            "real signal, price, or return."
        ),
        warnings=[f"DEMO snapshot: {DEMO_LABEL}."],
    )


# ---------------------------------------------------------------------------
# Section builders — each is one local page, frozen
# ---------------------------------------------------------------------------


def _watchlist_section(inputs: _Inputs, config_dir: Path) -> dict[str, Any]:
    """Freeze the Watchlist main page: all watched pairs checked.

    Same engine + opportunity definition as local app/CLI: qualified +
    fresh cross |z| >= 2 -> buy laggard / sell leader.
    """
    from dipbuyer.pairs import load_pairs, load_pairs_config, pair_names, pairs_scan
    from dipbuyer.watchlist import SHELVED_NOTE, WatchlistEntry, classify_watchlist, load_watchlist

    try:
        config = load_pairs_config(config_dir / "value-pairs.yaml")
    except FileNotFoundError:
        from dipbuyer.watchlist import SHELVED_NOTE

        return {"pairs": [], "opportunity_count": 0, "watched_count": 0,
                "note": "Pairs config not found; watchlist not checked.",
                "shelved_note": SHELVED_NOTE}
    if inputs.mode == "demo":
        from dipbuyer.pairs import make_demo_pair_data

        prices, pairs, fundamentals = make_demo_pair_data()
        entries = [WatchlistEntry(p.group, p.ticker_a, p.ticker_b)
                   for p in pairs]
        earnings = None
    else:
        from dipbuyer.data.cache import PriceCache

        entries = [e for e in load_watchlist(config_dir / "watchlist.csv")
                   if e.status == "tracked"]
        if not entries:
            entries = [WatchlistEntry(p.group, p.ticker_a, p.ticker_b,
                                      source="preregistered")
                       for p in load_pairs(config_dir / config.pairs_file)]
        pairs = [e.to_pair_def() for e in entries]
        prices = PriceCache(inputs.data_dir / "cache").load(
            [*pair_names(pairs), "SPY", "XLP"])
        fundamentals = inputs.fundamentals_provider
        earnings = inputs.earnings_provider
    if len(prices) == 0:
        return {"pairs": [], "opportunity_count": 0,
                "watched_count": len(entries),
                "note": "No pair prices cached; run dipbuyer watchlist scan.",
                "shelved_note": SHELVED_NOTE}
    scan = classify_watchlist(
        pairs_scan(prices, pairs, config,
                   fundamentals_provider=fundamentals,
                   earnings_provider=earnings, earnings_known=False),
        entries)
    return {
        "pairs": _records(scan, ["pair", "group", "plain_status", "action",
                                 "why", "z", "last_checked", "source"]),
        "opportunity_count": int(
            (scan["plain_status"] == "OPPORTUNITY").sum()),
        "watched_count": int(len(scan)),
        "note": "",
        "shelved_note": SHELVED_NOTE,
    }


def _today_section(
    inputs: _Inputs, config: Any, data_as_of: date
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze the local Today page: regime, treemap, cards, table, misses."""
    from dipbuyer import analytics
    from dipbuyer.portfolio import regime_exposure, target_weights
    from dipbuyer.scoring import ranked_candidates, select_candidates
    from dipbuyer.signals import compute_indicator_frame, snapshot_for_date

    prices = inputs.prices[inputs.prices["date"] <= pd.Timestamp(data_as_of)]
    benchmark = inputs.benchmark_prices[
        inputs.benchmark_prices["date"] <= pd.Timestamp(data_as_of)
    ]
    indicators = compute_indicator_frame(prices, benchmark, config.rsi_period)
    min_dv = config.min_dollar_volume or inputs.min_dollar_volume
    snapshot = snapshot_for_date(
        indicators,
        inputs.constituents,
        config,
        min_dv,
        as_of=pd.Timestamp(data_as_of),
        fundamentals_provider=inputs.fundamentals_provider,
        earnings_provider=inputs.earnings_provider,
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
    regime = analytics.regime_summary(snapshot, bench_close, exposure)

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
                # Raw component columns, so render can call
                # analytics.score_components exactly like the viewer.
                "stretch_score": _clean(row.get("stretch_score")),
                "context_score": _clean(row.get("context_score")),
                "capitulation_score": _clean(row.get("capitulation_score")),
                "low_risk_score": _clean(row.get("low_risk_score")),
                "close": _clean(row.get("close")),
                "rsi": _clean(row.get("rsi")),
                "zscore20": _clean(row.get("zscore20")),
                "ret5": _clean(row.get("ret5")),
                "momentum_6_1": _clean(row.get("momentum_6_1")),
                "quality_status": str(row.get("quality_status", "unknown")),
                "earnings_days": _clean(row.get("earnings_days")),
                "weight": _clean(weight_by_ticker.get(ticker)),
                "selected": ticker in weight_by_ticker,
                "reasons": _split_reasons(row.get("explanations")),
                "flags": _split_reasons(row.get("risk_flags")),
                "sparkline": spark_by_ticker.get(ticker, []),
            }
        )

    section = {
        "regime": {
            "label": regime["label"],
            "benchmark_above_sma200": regime["benchmark_above_sma200"],
            "benchmark_dist_sma200": _clean(regime["benchmark_dist_sma200"]),
            "breadth_above_sma200": _clean(regime["breadth_above_sma200"]),
            "exposure": _clean(regime["exposure"]),
            "candidates": int(regime["candidates"]),
            "universe_size": int(regime["universe_size"]),
        },
        "candidates": candidates,
        "ranked_count": int(len(ranked)),
        "near_misses": _records(
            analytics.near_misses(snapshot),
            ["ticker", "name", "sector", "score", "rsi", "zscore20",
             "missing", "close"],
        ),
        # Whole-universe rows behind charts.universe_treemap.
        "treemap_rows": _records(
            snapshot,
            ["ticker", "name", "sector", "score", "rsi", "zscore20",
             "ret5", "eligible", "avg_dollar_volume", "risk_flags"],
        ),
    }
    summary = {
        "candidate_count": int(len(ranked)),
        "selected_count": int(len(selected)),
        "regime_exposure": _clean(exposure),
        "top_ticker": candidates[0]["ticker"] if candidates else None,
        "top_score": candidates[0]["score"] if candidates else None,
    }
    return section, summary


def _run_backtest(
    inputs: _Inputs,
    config: Any,
    *,
    start: date,
    end: date,
    split_date: date | None,
):
    from dipbuyer.backtest import run_backtest

    return run_backtest(
        inputs.prices,
        inputs.constituents,
        config,
        universe_name=inputs.universe_name,
        benchmark_ticker=inputs.benchmark_ticker,
        benchmark_prices=inputs.benchmark_prices,
        min_dollar_volume=inputs.min_dollar_volume,
        start=start,
        end=end,
        split_date=split_date,
        fundamentals_provider=inputs.fundamentals_provider,
        earnings_provider=inputs.earnings_provider,
    )


@lru_cache(maxsize=16)
def _demo_backtest(
    config_dir: str, variant_name: str, start_iso: str, end_iso: str,
    split_iso: str,
):
    """Cached demo backtests: the demo dataset is deterministic, so a
    repeat local build (and the test suite) need not re-run minutes of
    identical computation. Real mode is never cached."""
    inputs = _demo_inputs(Path(config_dir))
    return _run_backtest(
        inputs,
        inputs.variants[variant_name],
        start=date.fromisoformat(start_iso),
        end=date.fromisoformat(end_iso),
        split_date=date.fromisoformat(split_iso) if split_iso else None,
    )


def _backtest_for(
    inputs: _Inputs,
    config_dir: Path,
    variant_name: str,
    *,
    start: date,
    end: date,
    split_date: date | None,
):
    if inputs.mode == "demo":
        return _demo_backtest(
            str(config_dir), variant_name, start.isoformat(),
            end.isoformat(), split_date.isoformat() if split_date else "",
        )
    return _run_backtest(
        inputs, inputs.variants[variant_name],
        start=start, end=end, split_date=split_date,
    )


def _backtest_section(result: Any) -> dict[str, Any]:
    """Freeze the local Backtest tear sheet (same payload report.py uses)."""
    from dipbuyer import analytics

    equity = result.equity
    monthly = analytics.monthly_returns(equity)
    monthly_payload = {
        "years": [int(y) for y in monthly.index],
        "values": [
            [_clean(monthly.loc[y, m]) if m in monthly.columns else None
             for m in range(1, 13)]
            for y in monthly.index
        ],
    }
    sector = result.sector_exposure
    if len(sector):
        sector_dates = pd.DatetimeIndex(sorted(sector["date"].unique()))
        keep = sector_dates[
            [i for i in range(len(sector_dates))
             if i in set(_downsample(
                 pd.DataFrame({"i": range(len(sector_dates))}),
                 MAX_COMPARE_POINTS)["i"])]
        ]
        sector = sector[sector["date"].isin(keep)]
    return {
        "metrics": _clean_metrics(result.metrics),
        "split_metrics": (
            {label: _clean_metrics(m)
             for label, m in result.split_metrics.items()}
            if result.split_metrics else None
        ),
        "equity": _columns(
            equity,
            ["date", "equity", "benchmark_equity", "equity_no_cost_approx",
             "cash", "exposure", "holdings", "turnover", "cumulative_costs"],
        ),
        "rolling": _columns(
            analytics.rolling_stats(equity),
            ["date", "rolling_sharpe", "rolling_beta",
             "rolling_volatility", "drawdown"],
        ),
        "drawdown_periods": _records(
            analytics.drawdown_periods(equity, top_n=5),
            ["rank", "peak_date", "trough_date", "recovery_date", "depth",
             "peak_equity", "trough_equity", "days_underwater"],
        ),
        "monthly_returns": monthly_payload,
        "yearly_returns": _records(
            analytics.yearly_returns(equity),
            ["year", "strategy", "benchmark"],
        ),
        "sector_exposure": _columns(
            sector, ["date", "sector", "weight"], limit=100_000
        ),
        "trades": _columns(
            result.trades,
            ["ticker", "sector", "entry_date", "exit_date", "pnl",
             "return_pct", "hold_days", "exit_reason", "score", "rank"],
            limit=100_000,
        ),
        "warnings": list(result.warnings),
    }


def _build_snapshot(
    inputs: _Inputs,
    *,
    config_dir: Path,
    variant_name: str,
    compare_variants: list[str],
    sections: tuple[str, ...],
    start: date | None,
    scan_date: date | None,
    generated_at: str | None,
    source_commit: str | None,
) -> dict[str, Any]:
    if variant_name not in inputs.variants:
        raise SiteBuildError(
            f"Unknown variant {variant_name!r}. "
            f"Available: {sorted(inputs.variants)}"
        )
    unknown = [n for n in compare_variants if n not in inputs.variants]
    if unknown:
        raise SiteBuildError(
            f"Unknown compare variant(s) {unknown}. "
            f"Available: {sorted(inputs.variants)}"
        )
    config = inputs.variants[variant_name]
    data_as_of = scan_date or inputs.prices["date"].max().date()

    # Backtest window: same defaults as the local viewer controls —
    # demo starts after ~320 sessions of warm-up, real from 2015 (the
    # engine uses earlier cached history as indicator warm-up only).
    all_dates = pd.DatetimeIndex(sorted(inputs.prices["date"].unique()))
    if start is None:
        if inputs.mode == "demo":
            start = all_dates[min(320, max(0, len(all_dates) - 60))].date()
        else:
            start = date(2015, 1, 1)
    end = data_as_of
    if (end - max(start, all_dates[0].date())).days < 60 and (
        "backtest" in sections or "compare" in sections
    ):
        raise SiteBuildError(
            f"History is too short for a backtest snapshot: data starts "
            f"{all_dates[0].date()}, as-of {end}, start {start}. "
            "Download more history first: "
            f"dipbuyer download-data --universe {inputs.universe_name}"
        )
    # Local viewer defaults to an in/out-of-sample split at the midpoint.
    split_date = start + (end - start) / 2 if start < end else None

    warnings = list(inputs.warnings)
    summary: dict[str, Any] = {
        "candidate_count": None,
        "selected_count": None,
        "regime_exposure": None,
        "top_ticker": None,
        "top_score": None,
    }
    watchlist = today = backtest = compare = None
    backtest_window: tuple[str, str] | None = None

    if "watchlist" in sections:
        watchlist = _watchlist_section(inputs, config_dir)
        summary["opportunity_count"] = watchlist["opportunity_count"]
        summary["watched_count"] = watchlist["watched_count"]
        if watchlist["note"]:
            warnings.append(watchlist["note"])

    if "today" in sections:
        today, today_summary = _today_section(inputs, config, data_as_of)
        summary.update(today_summary)
        if today["ranked_count"] > MAX_TABLE_CANDIDATES:
            warnings.append(
                f"Candidate table shows the top {MAX_TABLE_CANDIDATES} of "
                f"{today['ranked_count']} eligible candidates."
            )

    results: dict[str, Any] = {}

    def result_for(name: str):
        if name not in results:
            results[name] = _backtest_for(
                inputs, config_dir, name,
                start=start, end=end, split_date=split_date,
            )
            for warning in results[name].warnings:
                if warning not in warnings:
                    warnings.append(warning)
        return results[name]

    if "backtest" in sections:
        main_result = result_for(variant_name)
        backtest = _backtest_section(main_result)
        equity_dates = pd.DatetimeIndex(
            pd.to_datetime(main_result.equity["date"])
        )
        backtest_window = (
            equity_dates.min().strftime("%Y-%m-%d"),
            equity_dates.max().strftime("%Y-%m-%d"),
        )

    if "compare" in sections:
        variant_rows = []
        for name in compare_variants:
            result = result_for(name)
            variant_rows.append(
                {
                    "variant": name,
                    "description": inputs.variants[name].description,
                    "metrics": _clean_metrics(result.metrics),
                    "split_metrics": (
                        {label: _clean_metrics(m)
                         for label, m in result.split_metrics.items()}
                        if result.split_metrics else None
                    ),
                    "equity": _columns(
                        result.equity,
                        ["date", "equity", "benchmark_equity"],
                        limit=MAX_COMPARE_POINTS,
                    ),
                }
            )
            if backtest_window is None:
                dates = pd.DatetimeIndex(pd.to_datetime(result.equity["date"]))
                backtest_window = (
                    dates.min().strftime("%Y-%m-%d"),
                    dates.max().strftime("%Y-%m-%d"),
                )
        compare = {"variants": variant_rows}

    full = sections == ALL_SECTIONS
    if not full:
        warnings.append(
            "Partial local subset: only the "
            + ", ".join(sections)
            + " section(s) were run (local subset). The published page "
            "is the full workflow; do not read this as the complete study."
        )

    provenance = {
        "mode": inputs.mode,
        "generated_at": generated_at or _now_iso(),
        "source_commit": source_commit or "local",
        "sections": list(sections),
        "full_workflow": full,
        "universe_size": inputs.universe_size,
        "data_as_of": data_as_of.isoformat(),
        "universe": inputs.universe_name,
        "benchmark": inputs.benchmark_ticker,
        "benchmark_label": "S&P 500 total return (SPY adjusted-close proxy)",
        "variant": config.name,
        "variant_description": config.description,
        "config_hash": config.config_hash(),
        "constituents_as_of": inputs.constituents_as_of,
        "backtest_start": backtest_window[0] if backtest_window else None,
        "backtest_end": backtest_window[1] if backtest_window else None,
        "compare_variants": compare_variants if "compare" in sections else [],
        "source_note": inputs.source_note,
        "warnings": warnings,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": provenance,
        "summary": summary,
        "watchlist": watchlist,
        "today": today,
        "backtest": backtest,
        "compare": compare,
    }


def build_demo_snapshot(
    generated_at: str | None = None,
    source_commit: str | None = None,
    *,
    config_dir: str | Path | None = None,
    variant_name: str = "C",
    compare_variants: list[str] | None = None,
    sections: Any = None,
    start: date | None = None,
) -> dict[str, Any]:
    """Snapshot of the local viewer's DEMO mode (``demo.make_demo_data``).

    Explicit fallback for layout/pipeline checks when no real data has
    been downloaded yet — never the publish default. Deterministic:
    same inputs -> identical snapshot.
    """
    from dipbuyer.config import default_config_dir

    config_path = Path(config_dir) if config_dir else default_config_dir()
    return _build_snapshot(
        _demo_inputs(config_path),
        config_dir=config_path,
        variant_name=variant_name,
        compare_variants=list(compare_variants or DEFAULT_COMPARE_VARIANTS),
        sections=normalize_sections(sections),
        start=start,
        scan_date=None,
        generated_at=generated_at,
        source_commit=source_commit,
    )


def build_real_snapshot(
    *,
    config_dir: str | Path,
    data_dir: str | Path,
    universe_name: str = "sp500",
    variant_name: str = "C",
    compare_variants: list[str] | None = None,
    sections: Any = None,
    start: date | None = None,
    scan_date: date | None = None,
    generated_at: str | None = None,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Snapshot from cached prices in ``data_dir`` (download-data first).

    Cache-only: missing prices raise ``SiteBuildError`` with the
    download command instead of inventing numbers. ``sections`` picks
    a local subset; the publish workflow runs the full set.
    """
    config_path = Path(config_dir)
    return _build_snapshot(
        _real_inputs(config_path, Path(data_dir), universe_name),
        config_dir=config_path,
        variant_name=variant_name,
        compare_variants=list(compare_variants or DEFAULT_COMPARE_VARIANTS),
        sections=normalize_sections(sections),
        start=start,
        scan_date=scan_date,
        generated_at=generated_at,
        source_commit=source_commit,
    )


def write_site(snapshot: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write the webpage files into ``out_dir``.

    Exactly three files: ``index.html``, ``snapshot.json``, and an
    empty ``.nojekyll`` (tells GitHub Pages branch publishing to serve
    the files as-is instead of running them through Jekyll). Nothing
    else in the directory is touched or deleted; the publish workflow
    builds into a clean directory, so ``gh-pages`` ends up with only
    these.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.html"
    json_path = out / "snapshot.json"
    nojekyll_path = out / ".nojekyll"
    index_path.write_text(render_html(snapshot), encoding="utf-8")
    json_path.write_text(
        json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    nojekyll_path.write_text("", encoding="utf-8")
    return [index_path, json_path, nojekyll_path]


# ---------------------------------------------------------------------------
# HTML rendering: frozen local pages, Plotly figures embedded once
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


class _FigureEmbedder:
    """Embed Plotly figures; the JS library rides along exactly once.

    Same approach as report.tearsheet_html. No CDN: a frozen snapshot
    must not change (or break) when a CDN does, and must work offline.
    """

    def __init__(self) -> None:
        self._first = True

    def html(self, fig: Any, takeaway: str = "") -> str:
        fragment = fig.to_html(
            full_html=False,
            include_plotlyjs=self._first,
            config={"responsive": True, "displaylogo": False},
        )
        self._first = False
        caption = (
            f'<p class="takeaway"><strong>Takeaway:</strong> {_esc(takeaway)}</p>'
            if takeaway else ""
        )
        return f'<div class="figure">{fragment}</div>{caption}'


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
.rank{color:var(--muted);font-weight:700}
.ticker{font-size:1.2rem;font-weight:800;letter-spacing:.01em}
.badge{display:inline-block;background:var(--accent);color:#fff;border-radius:999px;
padding:2px 10px;font-size:.8rem;font-weight:700}
@media(prefers-color-scheme:dark){.badge{color:#0b1520}}
.figure{background:var(--surface);border:1px solid var(--border);
border-radius:12px;padding:6px;margin:10px 0;overflow-x:auto}
.takeaway{color:var(--muted);font-size:.92rem;margin:.2em 0 1em}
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
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 14px}
dt{font-weight:700}dd{margin:0}
footer{margin-top:36px;border-top:1px solid var(--border);padding-top:14px;
color:var(--muted);font-size:.9rem}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
@media print{body{background:#fff;color:#000}.nav{display:none}
.card,.kpi,details,.figure{box-shadow:none;break-inside:avoid}
main{max-width:none}a{color:#000;text-decoration:none}}
"""


def _generic_table(
    rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]
) -> str:
    """HTML table from records; columns are (key, label, kind)."""
    if not rows:
        return '<p class="muted">No data.</p>'

    def fmt(kind: str, value: Any) -> str:
        if value is None:
            return "n/a"
        if kind == "pct":
            return _pct(float(value), signed=True)
        if kind == "pct1":
            return _pct(float(value))
        if kind == "int":
            return _int(float(value))
        if kind == "num1":
            return _num(float(value), 1)
        if kind == "num":
            return _num(float(value))
        return _esc(value)

    header = "".join(f"<th>{_esc(label)}</th>" for _k, label, _kind in columns)
    body = "".join(
        "<tr>" + "".join(
            f"<td>{fmt(kind, row.get(key))}</td>"
            for key, _label, kind in columns
        ) + "</tr>"
        for row in rows
    )
    return (
        '<div class="table-wrap"><table><thead><tr>' + header
        + "</tr></thead><tbody>" + body + "</tbody></table></div>"
    )


def _candidate_card(candidate: dict[str, Any], embed: _FigureEmbedder) -> str:
    from dipbuyer import analytics, charts

    ticker = candidate.get("ticker")
    badge = (
        f' <span class="badge">selected · target '
        f'{_pct(candidate.get("weight"))}</span>'
        if candidate.get("selected") else ""
    )
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in candidate.get("reasons", []))
    flags = "".join(f"<li>{_esc(f)}</li>" for f in candidate.get("flags", []))
    flags_html = (
        f'<p class="small muted">Risk flags</p><ul class="flags">{flags}</ul>'
        if flags else ""
    )
    gauge = embed.html(charts.score_gauge(candidate.get("score") or 0.0, ticker))
    spark = embed.html(
        charts.sparkline(pd.Series(candidate.get("sparkline", [])),
                         "Last 60 closes")
    )
    components = embed.html(
        charts.component_bars(
            analytics.score_components(candidate),
            f"What makes {ticker}'s score?",
        ),
        "Stretch is the panic itself; context says whether it is a good "
        "stock; capitulation and low-risk break ties.",
    )
    return f"""
<article class="card">
  <div><span class="rank">#{_esc(candidate.get('rank'))}</span>
  <span class="ticker">{_esc(ticker)}</span>{badge}</div>
  <div class="muted small">{_esc(candidate.get('name'))} ·
  {_esc(candidate.get('sector'))}</div>
  <div class="small">Close {_num(candidate.get('close'))} ·
  RSI(2) {_num(candidate.get('rsi'), 1)} ·
  z {_num(candidate.get('zscore20'))} ·
  5-day {_pct(candidate.get('ret5'), 1, signed=True)} ·
  6-1 momentum {_pct(candidate.get('momentum_6_1'), 0, signed=True)} ·
  quality {_esc(candidate.get('quality_status'))}</div>
  {gauge}{spark}
  <ul class="reasons">{reasons}</ul>
  {flags_html}
  {components}
</article>"""


def _watchlist_html(section: dict[str, Any]) -> str:
    rows = section.get("pairs") or []
    table = _generic_table(rows, [
        ("pair", "Pair", "text"), ("group", "Group", "text"),
        ("plain_status", "Status", "text"), ("action", "Action", "text"),
        ("why", "Why", "text"), ("z", "Stretch (σ)", "num"),
        ("last_checked", "Checked", "text"),
    ]) if rows else f"<p>{_esc(section.get('note'))}</p>"
    return f"""
<h2 id="watchlist">Watchlist — matched pairs checked today</h2>
<p><strong>{_esc(section.get('opportunity_count'))} buy/sell
opportunities</strong> across {_esc(section.get('watched_count'))}
watched pairs. Opportunity = qualified pair, fresh cross past ±2σ:
buy the laggard, sell the leader.</p>
{table}
<p class="muted small">{_esc(section.get('shelved_note'))}</p>
"""


def _today_html(today: dict[str, Any], embed: _FigureEmbedder) -> str:
    from dipbuyer import charts

    regime = today["regime"]
    candidates = today["candidates"]
    selected = [c for c in candidates if c.get("selected")][:10]
    breadth = (
        _pct(regime.get("breadth_above_sma200"), 0)
        if regime.get("breadth_above_sma200") is not None else "unknown"
    )
    bench_dist = (
        _pct(regime.get("benchmark_dist_sma200"), signed=True)
        if regime.get("benchmark_dist_sma200") is not None else "unknown"
    )
    treemap = embed.html(
        charts.universe_treemap(pd.DataFrame(today["treemap_rows"]), "score"),
        "Each tile is a stock (size = liquidity), grouped by sector. "
        "Blue, starred tiles are today's candidates; a whole blue sector "
        "block means sector-wide panic, which is riskier than one stock.",
    )
    if selected:
        cards = (
            '<div class="cards">'
            + "".join(_candidate_card(c, embed) for c in selected)
            + "</div>"
        )
    else:
        cards = (
            "<p><strong>No eligible candidates today.</strong> Cash is a "
            "position — check the near misses below for tomorrow's "
            "watchlist.</p>"
        )
    ranked_table = _generic_table(
        candidates,
        [("rank", "Rank", "int"), ("ticker", "Ticker", "text"),
         ("name", "Name", "text"), ("sector", "Sector", "text"),
         ("score", "Score", "num1"), ("close", "Close", "num"),
         ("rsi", "RSI(2)", "num1"), ("zscore20", "z", "num"),
         ("ret5", "5-day", "pct"), ("quality_status", "Quality", "text"),
         ("earnings_days", "Earnings (days)", "num1"),
         ("selected", "Selected", "text")],
    )
    misses = today["near_misses"]
    misses_html = (
        _generic_table(
            misses,
            [("ticker", "Ticker", "text"), ("name", "Name", "text"),
             ("sector", "Sector", "text"), ("score", "Score", "num1"),
             ("rsi", "RSI(2)", "num1"), ("zscore20", "z", "num"),
             ("missing", "Missing", "text"), ("close", "Close", "num")],
        )
        + '<p class="takeaway"><strong>Takeaway:</strong> these teach the '
        "rules — and are tomorrow's likely candidates if the missing "
        "piece arrives.</p>"
        if misses
        else "<p>No near misses today: nothing is one filter/trigger away.</p>"
    )
    return f"""
<h2 id="today">Today — what did the scanner find, and why?</h2>
<h3>{_esc(regime.get('label'))}</h3>
<div class="kpis">
<div class="kpi"><div class="label">Exposure dial</div>
<div class="value">{_pct(regime.get('exposure'), 0)}</div>
<div class="sub">halved below the 200-day average</div></div>
<div class="kpi"><div class="label">Breadth above 200-day</div>
<div class="value">{breadth}</div><div class="sub">of the universe</div></div>
<div class="kpi"><div class="label">Eligible candidates</div>
<div class="value">{_esc(regime.get('candidates'))}</div>
<div class="sub">of {_esc(regime.get('universe_size'))} stocks</div></div>
<div class="kpi"><div class="label">Benchmark vs 200-day</div>
<div class="value">{bench_dist}</div><div class="sub">trend distance</div></div>
</div>
{treemap}
<h3>Top candidates ({len(selected)} shown)</h3>
{cards}
<details><summary>Ranked list ({len(candidates)} shown)</summary>
{ranked_table}
<p class="small muted">Rank is relative to peers today — a high score on
a calm day is not the same as a panic-day signal.</p></details>
<h3>Near misses — failing exactly one thing</h3>
{misses_html}
"""


def _backtest_html(
    backtest: dict[str, Any], prov: dict[str, Any], embed: _FigureEmbedder
) -> str:
    from dipbuyer import analytics, charts, report

    equity = _frame(backtest["equity"])
    trades = _frame(backtest["trades"])
    periods = _frame(backtest["drawdown_periods"])
    monthly_payload = backtest["monthly_returns"]
    monthly = pd.DataFrame(
        monthly_payload["values"],
        index=monthly_payload["years"],
        columns=range(1, 13),
    ) if monthly_payload["years"] else pd.DataFrame()
    yearly = pd.DataFrame(backtest["yearly_returns"])
    variant = prov.get("variant")

    figures = [
        (charts.equity_chart(
            equity, benchmark_name=str(prov.get("benchmark")),
            variant_name=f"Variant {variant}", drawdown_periods=periods),
         "Blue must beat grey dashed after costs; the dotted line shows "
         "what friction ate. Red bands are the five worst drawdowns."),
        (charts.underwater_chart(equity),
         "Depth and duration below the peak — the pain you would have "
         "had to sit through without quitting."),
        (charts.rolling_chart(_frame(backtest["rolling"])),
         "Steady lines = robust; Sharpe that only existed in one regime, "
         "or beta drifting far from expectation, is a warning."),
        (charts.monthly_heatmap(monthly, "Which months made or lost money?"),
         "Blue clusters in calm markets and deep orange in crashes would "
         "mean the strategy is secretly long beta."),
        (charts.yearly_bars(yearly),
         "One heroic year carrying everything is luck until proven "
         "otherwise."),
        (charts.sector_area_chart(_frame(backtest["sector_exposure"])),
         "Cash (pale) is idle capital made visible; one sector "
         "dominating means correlated dip risk."),
        (charts.holdings_turnover_chart(equity),
         "Short holds mean high turnover — costs and taxes matter more "
         "than the model suggests."),
        (charts.trade_pnl_histogram(trades),
         "Expectancy (dashed) is the average trade; win rate alone says "
         "nothing about size of wins vs losses."),
        (charts.trade_log_chart(trades),
         "Clusters of losses in one period point at regime risk, not "
         "bad luck per trade."),
        (charts.exit_reason_chart(trades),
         "Most exits should be bounces (close above SMA5 / RSI "
         "recovered); many disaster stops means entries are knives."),
        (charts.hold_return_scatter(trades),
         "If returns decay with hold length, the time stop is doing "
         "its job."),
        (charts.contribution_chart(
            analytics.trade_contribution(trades, "ticker"), "ticker"),
         "One ticker carrying the P&amp;L is concentration, not edge."),
        (charts.contribution_chart(
            analytics.trade_contribution(trades, "sector"), "sector"),
         "Sector concentration shows where correlated panics hit."),
    ]
    figures_html = "".join(embed.html(fig, takeaway) for fig, takeaway in figures)

    periods_html = ""
    if len(periods):
        periods_html = "<h3>Worst drawdown periods</h3>" + _generic_table(
            backtest["drawdown_periods"],
            [("rank", "Rank", "int"), ("peak_date", "Peak", "text"),
             ("trough_date", "Trough", "text"),
             ("recovery_date", "Recovery", "text"),
             ("depth", "Depth", "pct"),
             ("days_underwater", "Days underwater", "int")],
        )
    split_html = ""
    if backtest.get("split_metrics"):
        rows = [
            {"sample": label, **metrics}
            for label, metrics in backtest["split_metrics"].items()
        ]
        split_html = (
            "<h3>In-sample vs out-of-sample</h3>"
            + _generic_table(
                rows,
                [("sample", "Sample", "text"), ("cagr", "CAGR", "pct"),
                 ("sharpe", "Sharpe", "num"),
                 ("max_drawdown", "Max DD", "pct"),
                 ("expectancy_per_trade", "Expect./trade", "pct"),
                 ("num_trades", "Trades", "int")],
            )
            + '<p class="takeaway"><strong>Takeaway:</strong> '
            "out-of-sample is the honest half. A big in-sample edge that "
            "vanishes out-of-sample is overfitting.</p>"
        )
    recent = backtest["trades"]
    recent_rows = [
        {col: values[i] for col, values in recent.items()}
        for i in range(max(0, len(recent.get("ticker", [])) - 15),
                       len(recent.get("ticker", [])))
    ] if recent.get("ticker") else []
    recent_html = (
        "<details><summary>Recent trades</summary>"
        + _generic_table(
            recent_rows,
            [("ticker", "Ticker", "text"), ("sector", "Sector", "text"),
             ("entry_date", "Entry", "text"), ("exit_date", "Exit", "text"),
             ("pnl", "P&amp;L", "num"), ("return_pct", "Return", "pct"),
             ("hold_days", "Hold (days)", "int"),
             ("exit_reason", "Exit reason", "text")],
        )
        + "</details>"
        if recent_rows else ""
    )
    return f"""
<h2 id="backtest">Backtest tear sheet — variant {_esc(variant)}</h2>
<p class="muted">{_esc(prov.get('backtest_start'))} to
{_esc(prov.get('backtest_end'))}. Signal at the close, fill at the next
open, costs included. Always read the strategy next to the do-nothing
benchmark. This is the same tear sheet the local viewer shows and
exports as standalone HTML.</p>
<h3>Headline metrics vs doing nothing</h3>
<div class="table-wrap">{report._metrics_table(backtest['metrics'])}</div>
{figures_html}
{periods_html}
{split_html}
{recent_html}
"""


def _compare_html(compare: dict[str, Any], embed: _FigureEmbedder) -> str:
    from dipbuyer import analytics, charts

    variants = compare["variants"]
    metrics_by_variant = {v["variant"]: v["metrics"] for v in variants}
    equity_by_variant = {
        v["variant"]: _frame(v["equity"]) for v in variants
    }
    figures_html = "".join([
        embed.html(
            charts.small_multiples_equity(equity_by_variant),
            "Same axes, same benchmark: judge the path (drawdowns, flat "
            "stretches), not just the endpoint."),
        embed.html(
            charts.risk_return_scatter(metrics_by_variant),
            "Up-and-left is better. A variant far from its siblings is "
            "suspicious until it survives out-of-sample."),
        embed.html(
            charts.metrics_heatmap(
                analytics.metrics_percentiles(metrics_by_variant),
                metrics_by_variant),
            "No variant wins everything. Prefer the one that is never "
            "terrible over the one that is best once."),
    ])
    rows = [
        {"variant": v["variant"], **v["metrics"]} for v in variants
    ]
    table = _generic_table(
        rows,
        [("variant", "Variant", "text"), ("cagr", "CAGR", "pct"),
         ("sharpe", "Sharpe", "num"), ("max_drawdown", "Max DD", "pct"),
         ("win_rate", "Win rate", "pct1"),
         ("expectancy_per_trade", "Expect./trade", "pct"),
         ("num_trades", "Trades", "int"),
         ("avg_exposure", "Avg exposure", "pct1"),
         ("rank_ic", "Rank IC", "num")],
    )
    descriptions = "".join(
        f"<li><strong>{_esc(v['variant'])}</strong> — "
        f"{_esc(v['description'])}</li>"
        for v in variants
    )
    split_rows = []
    for variant in variants:
        for label, metrics in (variant.get("split_metrics") or {}).items():
            split_rows.append(
                {"variant": variant["variant"], "sample": label,
                 **{k: metrics.get(k) for k in
                    ("cagr", "sharpe", "max_drawdown",
                     "expectancy_per_trade", "num_trades")}}
            )
    split_html = ""
    if split_rows:
        split_html = (
            "<h3>In-sample vs out-of-sample</h3>"
            + _generic_table(
                split_rows,
                [("variant", "Variant", "text"), ("sample", "Sample", "text"),
                 ("cagr", "CAGR", "pct"), ("sharpe", "Sharpe", "num"),
                 ("max_drawdown", "Max DD", "pct"),
                 ("expectancy_per_trade", "Expect./trade", "pct"),
                 ("num_trades", "Trades", "int")],
            )
            + '<p class="takeaway"><strong>Takeaway:</strong> trust the '
            "out-of-sample rows; in-sample is where overfitting hides.</p>"
        )
    return f"""
<h2 id="compare">Compare variants — landscapes, not leaderboards</h2>
<p class="muted">Trust a plateau of decent results across neighbouring
variants; distrust a single glowing cell — that is usually
curve-fitting, not edge.</p>
{figures_html}
{table}
<details><summary>What each variant means</summary><ul>{descriptions}</ul>
</details>
{split_html}
"""


_GLOSSARY = [
    ("Score (0-100)",
     "Percentile rank vs peers today: stretch 40%, trend/momentum/"
     "quality context 30%, capitulation 15%, low-risk/liquidity 15%."),
    ("RSI(2)",
     "How one-sided the last two days were. Below 10 = almost all "
     "selling: short-term panic. This is the entry trigger."),
    ("Z-score",
     "How far price stretched below its 20-day average, in standard "
     "deviations. Below -1.5 is a real stretch."),
    ("200-day SMA",
     "Long-term trend line. We only buy dips above it — that is what "
     "stops us catching falling knives."),
    ("6-1 momentum",
     "Return from ~6 months ago to ~1 month ago. Positive = good stock "
     "having a bad week."),
    ("IBS",
     "Where today's close sits in today's range (0 = at the low). Weak "
     "closes below 0.2 have tended to bounce."),
    ("ATR",
     "Typical daily move. Positions are sized by 1/ATR% so each trade "
     "risks roughly the same dollars."),
    ("Quality filter (G)",
     "Profitable, not over-levered, positive free cash flow "
     "(point-in-time). Unknown = not buyable."),
    ("Earnings veto (H)",
     "No entries within 5 days of earnings; open positions exit before "
     "the report."),
    ("CAGR",
     "Compound annual growth rate: the steady yearly return that would "
     "produce the same total result."),
    ("Sharpe / Sortino",
     "Return per unit of volatility / downside volatility."),
    ("Max drawdown",
     "Worst peak-to-trough fall. Decides whether you can actually "
     "stick with a strategy."),
    ("Alpha / beta",
     "Alpha = return left after market exposure. Beta = sensitivity "
     "to the market (1.5 ≈ moves 1.5% when the market moves 1%)."),
    ("Expectancy",
     "Average return per trade. Matters more than win rate."),
    ("Rank IC",
     "Did higher-scored candidates actually do better later? Near 0 = "
     "the ranking adds nothing."),
    ("Exposure",
     "Share of the portfolio actually invested (the rest is cash). "
     "Halved when the benchmark is below its 200-day average."),
    ("Benchmark",
     "The do-nothing alternative (buy and hold the index ETF). Every "
     "strategy number here is shown next to it."),
    ("Survivorship bias",
     "Backtesting with today's index members hides companies that "
     "failed/were removed, flattering results. Point-in-time "
     "constituents fix this when effective dates exist."),
]


def render_html(snapshot: dict[str, Any]) -> str:
    """Render one snapshot dict to a self-contained HTML page.

    Answer-first (banner + verdict + KPI tiles), then the frozen local
    pages in order: Today, Backtest, Compare, glossary. No external
    requests and no absolute paths — safe under a project-site subpath
    and offline. Plotly JS is embedded inline on the first figure.
    """
    prov = snapshot["provenance"]
    summary = snapshot["summary"]
    sections = prov.get("sections", list(ALL_SECTIONS))
    demo = prov.get("mode") == "demo"
    metrics = (snapshot.get("backtest") or {}).get("metrics", {})

    title = (
        "DEMO — Mean Reversion Buyer snapshot (synthetic data)"
        if demo
        else f"Mean Reversion Buyer snapshot — {prov.get('universe')} "
             f"variant {prov.get('variant')}"
    )
    demo_banner = ""
    if demo:
        from dipbuyer.demo import DEMO_LABEL

        demo_banner = f"<strong>{_esc(DEMO_LABEL)}.</strong><br>"

    verdict_parts: list[str] = []
    if "watchlist" in sections:
        verdict_parts.append(
            f"<strong>{_esc(summary.get('opportunity_count'))} buy/sell "
            f"opportunities</strong> across "
            f"{_esc(summary.get('watched_count'))} watched matched pairs "
            "(qualified + fresh cross past 2σ; buy laggard / sell leader). "
            "Performance benchmark: S&P 500 total return.")
    if "today" in sections:
        if summary.get("candidate_count"):
            verdict_parts.append(
                f"<strong>{_esc(summary.get('candidate_count'))} eligible "
                f"candidate(s)</strong> as of {_esc(prov.get('data_as_of'))}; "
                f"top is <strong>{_esc(summary.get('top_ticker'))}</strong> "
                f"at score {_num(summary.get('top_score'), 1)}/100, "
                f"{_esc(summary.get('selected_count'))} selected under the "
                f"sector cap at {_pct(summary.get('regime_exposure'), 0)} "
                "regime exposure."
            )
        else:
            verdict_parts.append(
                f"<strong>No eligible candidates</strong> as of "
                f"{_esc(prov.get('data_as_of'))}. Cash is a position."
            )
    if "backtest" in sections:
        verdict_parts.append(
            f"Backtest {_esc(prov.get('backtest_start'))} to "
            f"{_esc(prov.get('backtest_end'))}: CAGR "
            f"{_pct(metrics.get('cagr'))} vs benchmark "
            f"{_pct(metrics.get('benchmark_cagr'))}, Sharpe "
            f"{_num(metrics.get('sharpe'))}, worst drawdown "
            f"{_pct(metrics.get('max_drawdown'))} vs benchmark "
            f"{_pct(metrics.get('benchmark_max_drawdown'))}, over "
            f"{_int(metrics.get('num_trades'))} trades. Past backtests "
            "are not expected returns — see the Learn section."
        )
    verdict = " ".join(verdict_parts)

    kpis: list[tuple[str, str, str]] = []
    if "today" in sections:
        kpis += [
            ("Candidates", _int(summary.get("candidate_count")),
             f"{_esc(summary.get('selected_count'))} selected · "
             f"{_pct(summary.get('regime_exposure'), 0)} regime exposure"),
            ("Top score", _num(summary.get("top_score"), 1),
             _esc(summary.get("top_ticker") or "none today")),
        ]
    if "backtest" in sections:
        kpis += [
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

    nav_items = []
    if "watchlist" in sections:
        nav_items.append('<a href="#watchlist">Watchlist</a>')
    if "today" in sections:
        nav_items.append('<a href="#today">Today</a>')
    if "backtest" in sections:
        nav_items.append('<a href="#backtest">Backtest</a>')
    if "compare" in sections:
        nav_items.append('<a href="#compare">Compare</a>')
    nav_items.append('<a href="#learn">Learn</a>')

    embed = _FigureEmbedder()
    body_sections = ""
    if "watchlist" in sections and snapshot.get("watchlist"):
        body_sections += _watchlist_html(snapshot["watchlist"])
    if "today" in sections and snapshot.get("today"):
        body_sections += _today_html(snapshot["today"], embed)
    if "backtest" in sections and snapshot.get("backtest"):
        body_sections += _backtest_html(snapshot["backtest"], prov, embed)
    if "compare" in sections and snapshot.get("compare"):
        body_sections += _compare_html(snapshot["compare"], embed)

    glossary_html = "<dl>" + "".join(
        f"<dt>{_esc(term)}</dt><dd>{_esc(definition)}</dd>"
        for term, definition in _GLOSSARY
    ) + "</dl>"

    provenance_rows = [
        ("Mode", "DEMO (synthetic)" if demo else "Real data"),
        ("Sections", ", ".join(sections)
         + (" (full workflow)" if prov.get("full_workflow")
            else " (partial local subset)")),
        ("Generated at (UTC)", prov.get("generated_at")),
        ("Source commit (main)", prov.get("source_commit")),
        ("Universe size", f"{prov.get('universe_size')} tickers"),
        ("Data as of", prov.get("data_as_of")),
        ("Universe", prov.get("universe")),
        ("Variant", f"{prov.get('variant')} — "
                    f"{prov.get('variant_description')}"),
        ("Config hash", prov.get("config_hash")),
        ("Constituents as of", prov.get("constituents_as_of")),
        ("Backtest window",
         f"{prov.get('backtest_start')} to {prov.get('backtest_end')}"
         if prov.get("backtest_start") else "not run in this snapshot"),
        ("Compare variants",
         ", ".join(prov.get("compare_variants", [])) or "not run"),
        ("Snapshot schema", f"v{snapshot.get('schema_version')}"),
        ("Source", prov.get("source_note")),
        ("Warnings", "; ".join(prov.get("warnings") or []) or "none"),
        ("Benchmark", prov.get("benchmark_label") or prov.get("benchmark")),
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
<meta name="description" content="Mean Reversion Buyer snapshot: ranked dip
candidates, backtest tear sheet, and variant comparison. Research/paper only.">
<title>{_esc(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>{_esc(title)}</h1>
<p class="muted">Buy the dip, sell the bounce — a frozen copy of the
local viewer's results, published on purpose. Nothing on this page
doesn't happen locally first: same engine, same analytics, same
charts, same numbers. It does not update itself.</p>

{f'<div class="banner demo" role="note">{demo_banner}</div>' if demo else ''}

<nav class="nav" aria-label="Sections">
{''.join(nav_items)}
</nav>

<p>{verdict}</p>
<div class="kpis">{kpi_html}</div>
{body_sections}

<h2 id="learn">Learn — plain-English glossary</h2>
<p class="muted">The interactive Learn playground, Stock detail, and
Signal Lab pages stay in the local viewer; this snapshot freezes the
results pages plus these definitions.</p>
{glossary_html}

<details><summary>Provenance — exactly what this snapshot is</summary>
{provenance_html}
<p class="small muted">Publishing procedure and research notes live in
docs/SITE.md in the repository.</p>
</details>

<footer>
<p><strong>Research / paper-trading only — not financial advice.</strong>
No broker connection, no live trading. This page is public: anyone with
the link can read it, so never publish anything private in a snapshot.
Backtests flatter reality (survivorship, costs, taxes, and luck);
compare variants against each other, not against your rent.</p>
</footer>
</main>
</body>
</html>
"""
