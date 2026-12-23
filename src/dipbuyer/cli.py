"""Command-line interface: download-data | scan | backtest | compare | skeptic.

Thin layer over the engine. Data comes from the CSV cache; missing data is
downloaded via yfinance unless ``--offline`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from dipbuyer.backtest import run_backtest
from dipbuyer.config import StrategyConfig, default_config_dir, get_variant, load_variants
from dipbuyer.data.cache import CachedProvider, PriceCache
from dipbuyer.data.fundamentals import (
    CachedEarningsProvider,
    CachedFundamentalsProvider,
)
from dipbuyer.portfolio import regime_exposure, target_weights
from dipbuyer.scoring import ranked_candidates, select_candidates
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.skeptic import TrialLedger, audit_result, load_thresholds
from dipbuyer.storage import Storage
from dipbuyer.universe import Universe, load_universe

WARMUP_DAYS = 450  # calendar days of history for 200-day SMA + momentum


def _cached_phase2_providers(data_dir: Path):
    """Fundamentals/earnings from the local cache (empty = unknown).

    Scans/backtests never fetch these live: reproducible offline runs,
    and no future-dated snapshot can leak into a past decision.
    Refresh with: dipbuyer download-data --universe <name>
    """
    return (
        CachedFundamentalsProvider(data_dir / "fundamentals.csv"),
        CachedEarningsProvider(data_dir / "earnings.csv"),
    )


def _provider(data_dir: Path) -> CachedProvider:
    from dipbuyer.data.yfinance_provider import YFinanceProvider

    return CachedProvider(YFinanceProvider(), PriceCache(data_dir / "cache"))


def _load_prices(
    universe: Universe,
    start: date,
    end: date,
    *,
    data_dir: Path,
    offline: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (universe prices, benchmark prices), cache-first."""
    cache = PriceCache(data_dir / "cache")
    tickers = universe.tickers
    if offline:
        prices = cache.load(tickers)
        benchmark = cache.load([universe.benchmark])
        if len(prices) == 0:
            raise SystemExit(
                "No cached prices found and --offline was given. "
                f"Run: dipbuyer download-data --universe {universe.name}"
            )
        return prices, benchmark
    provider = _provider(data_dir)
    prices = provider.get_prices(tickers, start, end)
    benchmark = provider.get_prices([universe.benchmark], start, end)
    return prices, benchmark


def _fmt_pct(value: float) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value * 100:.1f}%"


def _print_metrics(metrics: dict[str, float]) -> None:
    rows = [
        ("Trades", f"{metrics.get('num_trades', float('nan')):.0f}"),
        ("Win rate", _fmt_pct(metrics.get("win_rate"))),
        ("Expectancy / trade", _fmt_pct(metrics.get("expectancy_per_trade"))),
        ("Avg hold (days)", f"{metrics.get('avg_hold_days', float('nan')):.1f}"),
        ("Total return", _fmt_pct(metrics.get("total_return"))),
        ("CAGR", _fmt_pct(metrics.get("cagr"))),
        ("Benchmark total return", _fmt_pct(metrics.get("benchmark_total_return"))),
        ("Excess total return", _fmt_pct(metrics.get("excess_total_return"))),
        ("Sharpe", f"{metrics.get('sharpe', float('nan')):.2f}"),
        ("Sortino", f"{metrics.get('sortino', float('nan')):.2f}"),
        ("Max drawdown", _fmt_pct(metrics.get("max_drawdown"))),
        ("Alpha (ann.)", _fmt_pct(metrics.get("alpha_annualized"))),
        ("Beta", f"{metrics.get('beta', float('nan')):.2f}"),
        ("Information ratio", f"{metrics.get('information_ratio', float('nan')):.2f}"),
        ("Turnover (x avg equity)", f"{metrics.get('turnover', float('nan')):.1f}"),
        ("Avg exposure", _fmt_pct(metrics.get("avg_exposure"))),
        ("Rank IC (score vs fwd 5d)", f"{metrics.get('rank_ic', float('nan')):.3f}"),
    ]
    for label, value in rows:
        print(f"  {label:<28} {value}")


def cmd_download_data(args: argparse.Namespace) -> int:
    universe = load_universe(args.universe, args.config_dir)
    end = date.today()
    start = end - timedelta(days=int(args.years * 365.25))
    provider = _provider(args.data_dir)
    tickers = [*universe.tickers, universe.benchmark]
    prices = provider.get_prices(tickers, start, end, force_refresh=True)
    print(
        f"Downloaded/cached {len(prices)} rows for {prices['ticker'].nunique()} "
        f"tickers ({universe.name} + {universe.benchmark}) into {args.data_dir / 'cache'}"
    )
    _download_phase2(universe, args.data_dir)
    return 0


def _download_phase2(universe: Universe, data_dir: Path) -> None:
    """Cache fundamentals snapshots + earnings dates (Phase 2, best effort)."""
    from dipbuyer.data.fundamentals import (
        fetch_earnings_yfinance,
        fetch_fundamentals_yfinance,
        save_earnings_csv,
        save_fundamentals_csv,
    )

    try:
        records, failures = fetch_fundamentals_yfinance(universe.tickers)
        if records:
            save_fundamentals_csv(records, data_dir / "fundamentals.csv")
        print(
            f"Fundamentals: cached {len(records)} snapshots "
            f"({len(failures)} unknown) into {data_dir / 'fundamentals.csv'} "
            f"(as_of today; usable for decisions from today on)"
        )
        earnings, failures = fetch_earnings_yfinance(universe.tickers)
        if earnings:
            save_earnings_csv(earnings, data_dir / "earnings.csv")
        print(
            f"Earnings: cached {len(earnings)} dates "
            f"({len(failures)} tickers unknown) into {data_dir / 'earnings.csv'}"
        )
    except RuntimeError as exc:
        print(f"Phase 2 data not downloaded: {exc}")


def cmd_scan(args: argparse.Namespace) -> int:
    universe = load_universe(args.universe, args.config_dir)
    config = get_variant(args.config_dir / "variants.yaml", args.variant)
    end = date.fromisoformat(args.date) if args.date else date.today()
    start = end - timedelta(days=WARMUP_DAYS)
    prices, benchmark = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    indicators = compute_indicator_frame(prices, benchmark, config.rsi_period)
    min_dv = config.min_dollar_volume or universe.min_dollar_volume
    fundamentals, earnings = _cached_phase2_providers(args.data_dir)
    snapshot = snapshot_for_date(
        indicators, universe.constituents, config, min_dv, as_of=pd.Timestamp(end),
        fundamentals_provider=fundamentals, earnings_provider=earnings,
    )
    candidates = ranked_candidates(snapshot)
    selected = select_candidates(candidates, config, slots=config.max_positions)

    bench_close = (
        benchmark.sort_values("date").set_index("date")["adj_close"]
        if len(benchmark) else pd.Series(dtype=float)
    )
    exposure = regime_exposure(bench_close, config)
    weights = target_weights(selected, config, exposure)
    selected = selected.assign(weight=weights.to_numpy()) if len(selected) else selected

    print(
        f"Scan {universe.name} variant {config.name} as of {end} "
        f"(constituents as_of {universe.as_of}; regime exposure {exposure:.0%})"
    )
    print(f"{len(candidates)} eligible candidates; top {len(selected)} selected:\n")
    if len(selected) == 0:
        print("  No candidates today. Cash is a position.")
    for _, row in selected.iterrows():
        print(
            f"  #{int(row['rank'])} {row['ticker']:<8} score {row['score']:.1f}  "
            f"weight {row['weight']:.1%}  close {row['close']:.2f}  [{row['sector']}]"
        )
        print(f"      {row['explanations']}")
        print(f"      flags: {row['risk_flags']}")

    if not args.no_save:
        storage = Storage(args.data_dir / "dipbuyer.db")
        snapshot_id = storage.save_snapshot(
            snapshot, universe=universe.name, as_of=str(end), config=config
        )
        print(f"\nSaved immutable snapshot {snapshot_id} to {args.data_dir / 'dipbuyer.db'}")
    print("Research/paper only — not financial advice.")
    return 0


def _run_one_backtest(
    args: argparse.Namespace, universe: Universe, config: StrategyConfig,
    prices: pd.DataFrame, benchmark: pd.DataFrame,
):
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    split = date.fromisoformat(args.split_date) if getattr(args, "split_date", None) else None
    fundamentals, earnings = _cached_phase2_providers(args.data_dir)
    return run_backtest(
        prices, universe.constituents, config,
        universe_name=universe.name,
        benchmark_ticker=universe.benchmark,
        benchmark_prices=benchmark,
        min_dollar_volume=universe.min_dollar_volume,
        start=start, end=end, split_date=split,
        fundamentals_provider=fundamentals, earnings_provider=earnings,
    )


def cmd_backtest(args: argparse.Namespace) -> int:
    universe = load_universe(args.universe, args.config_dir)
    config = get_variant(args.config_dir / "variants.yaml", args.variant)
    start = date.fromisoformat(args.start) - timedelta(days=WARMUP_DAYS)
    end = date.fromisoformat(args.end)
    prices, benchmark = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    result = _run_one_backtest(args, universe, config, prices, benchmark)
    print(f"Backtest {universe.name} variant {config.name}: {config.description}")
    for warning in result.warnings:
        print(warning)
    _print_metrics(result.metrics)
    if result.split_metrics:
        for label, split_metrics in result.split_metrics.items():
            print(f"\n[{label}]")
            _print_metrics(split_metrics)
    if not args.no_save:
        storage = Storage(args.data_dir / "dipbuyer.db")
        run_id = storage.save_run(result, reports_dir=args.data_dir / "reports")
        print(f"\nSaved run {run_id}; reports in {args.data_dir / 'reports' / run_id}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    universe = load_universe(args.universe, args.config_dir)
    variants = load_variants(args.config_dir / "variants.yaml")
    start = date.fromisoformat(args.start) - timedelta(days=WARMUP_DAYS)
    end = date.fromisoformat(args.end)
    prices, benchmark = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    rows = []
    warnings_printed: set[str] = set()
    storage = None if args.no_save else Storage(args.data_dir / "dipbuyer.db")
    for name in args.variants:
        if name not in variants:
            raise SystemExit(f"Unknown variant {name!r}. Available: {sorted(variants)}")
        result = _run_one_backtest(args, universe, variants[name], prices, benchmark)
        for warning in result.warnings:
            if warning not in warnings_printed:
                print(warning)
                warnings_printed.add(warning)
        row = {"variant": name}
        row.update(result.metrics)
        rows.append(row)
        if storage is not None:
            storage.save_run(result, reports_dir=args.data_dir / "reports")
    table = pd.DataFrame(rows).set_index("variant")
    columns = [
        "num_trades", "win_rate", "expectancy_per_trade", "avg_hold_days",
        "total_return", "benchmark_total_return", "sharpe", "max_drawdown",
        "turnover", "avg_exposure", "rank_ic",
    ]
    print(table[[c for c in columns if c in table]].round(3).to_string())
    return 0


def cmd_skeptic(args: argparse.Namespace) -> int:
    """Run the Skeptic (noise/luck auditor) over one or more variants.

    Same engine/report path as everything else: the verdict printed here
    is the same SkepticReport dict the viewer/snapshot render later.
    Every base run and rerun is appended to the trial ledger.
    """
    variants = load_variants(args.config_dir / "variants.yaml")
    thresholds = load_thresholds(args.config_dir / "skeptic.yaml")
    ledger = None
    if not args.no_ledger:
        ledger = TrialLedger(
            args.ledger,
            backfill_path=args.config_dir / "trial_ledger_backfill.jsonl",
        )
    reports = []
    for name in args.variants:
        if name not in variants:
            raise SystemExit(f"Unknown variant {name!r}. Available: {sorted(variants)}")
        config = variants[name]
        if args.demo:
            from dipbuyer.demo import DEMO_LABEL, make_demo_data

            demo = make_demo_data()
            all_dates = sorted(demo.prices["date"].unique())
            start = pd.Timestamp(all_dates[260]).date()
            prices, benchmark = demo.prices, demo.benchmark_prices
            constituents, min_dv = demo.constituents, demo.min_dollar_volume
            universe_name, bench_ticker = "demo", demo.benchmark_ticker
            fundamentals = demo.fundamentals_provider
            earnings = demo.earnings_provider
            label = DEMO_LABEL
            end = pd.Timestamp(all_dates[-1]).date()
        else:
            universe = load_universe(args.universe, args.config_dir)
            start = date.fromisoformat(args.start)
            end = date.fromisoformat(args.end)
            load_start = start - timedelta(days=WARMUP_DAYS)
            prices, benchmark = _load_prices(
                universe, load_start, end,
                data_dir=args.data_dir, offline=args.offline,
            )
            constituents = universe.constituents
            min_dv = universe.min_dollar_volume
            universe_name, bench_ticker = universe.name, universe.benchmark
            fundamentals, earnings = _cached_phase2_providers(args.data_dir)
            label = ""

        def rerun(cfg, purpose, _start=start, _end=end, _prices=prices,
                  _constituents=constituents, _universe=universe_name,
                  _bench_ticker=bench_ticker, _benchmark=benchmark,
                  _min_dv=min_dv, _fundamentals=fundamentals,
                  _earnings=earnings):
            return run_backtest(
                _prices, _constituents, cfg,
                universe_name=_universe, benchmark_ticker=_bench_ticker,
                benchmark_prices=_benchmark, min_dollar_volume=_min_dv,
                start=_start, end=_end,
                fundamentals_provider=_fundamentals,
                earnings_provider=_earnings,
            )

        result = rerun(config, "backtest")
        equity_ref = None
        if not args.no_save:
            out_dir = args.data_dir / "skeptic"
            out_dir.mkdir(parents=True, exist_ok=True)
            equity_path = out_dir / f"{name}_{config.config_hash()}_equity.csv"
            result.equity.to_csv(equity_path, index=False)
            equity_ref = str(equity_path)
        report = audit_result(
            result,
            prices=prices, constituents=constituents,
            benchmark_prices=benchmark, min_dollar_volume=min_dv,
            rerun=None if args.quick else rerun,
            ledger=ledger, thresholds=thresholds,
            placebo_runs=args.placebo_runs, seed=args.seed,
            mechanism=args.mechanism, label=label,
            runner="cli-skeptic", start=str(start), end=str(end),
            daily_returns_ref=equity_ref,
            fundamentals_provider=fundamentals, earnings_provider=earnings,
            do_placebo=not args.no_placebo,
            do_plateau=not args.quick, do_stress=not args.quick,
        )
        print(report.render_text())
        print()
        reports.append(report)
        if not args.no_save:
            out_dir = args.data_dir / "skeptic"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}_{config.config_hash()}_report.json").write_text(
                json.dumps(report.to_dict(), indent=2, default=str),
                encoding="utf-8",
            )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([r.to_dict() for r in reports], indent=2, default=str),
            encoding="utf-8",
        )
    print("Research/paper only — not financial advice.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dipbuyer",
        description="Mean-reversion dip scanner + backtester (research/paper only).",
    )
    parser.add_argument("--config-dir", type=Path, default=default_config_dir())
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download-data", help="Download + cache prices for a universe")
    p.add_argument("--universe", default="sp500")
    p.add_argument("--years", type=float, default=10)
    p.set_defaults(func=cmd_download_data)

    p = sub.add_parser("scan", help="Rank today's dip candidates")
    p.add_argument("--universe", default="sp500")
    p.add_argument("--variant", default="C")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--no-save", action="store_true", help="Do not save the snapshot")
    p.set_defaults(func=cmd_scan)

    for name, help_text in [
        ("backtest", "Backtest one variant"),
        ("compare", "Backtest several variants side by side"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--universe", default="sp500")
        if name == "backtest":
            p.add_argument("--variant", default="C")
        else:
            p.add_argument("--variants", nargs="+",
                       default=["A", "B", "C", "D", "E", "F", "G", "H"])
        p.add_argument("--start", default="2015-01-01")
        p.add_argument("--end", default=str(date.today()))
        p.add_argument("--split-date", default=None,
                       help="Also report in-sample / out-of-sample metrics split here")
        p.add_argument("--offline", action="store_true", help="Use cache only")
        p.add_argument("--no-save", action="store_true", help="Do not save run(s)")
        p.set_defaults(func=cmd_backtest if name == "backtest" else cmd_compare)
    p = sub.add_parser(
        "skeptic",
        help="Noise/luck audit (shoulder demon): placebo, HAC t, plateau, "
             "concentration, stress -> RED/AMBER/GREEN verdict",
    )
    p.add_argument("--universe", default="sp500")
    p.add_argument("--variants", nargs="+", default=["C"])
    p.add_argument("--demo", action="store_true",
                   help="Audit on synthetic DEMO data (labelled, offline)")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=str(date.today()))
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--placebo-runs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--mechanism", default=None,
                   help="Why the edge should persist / who is on the other side")
    p.add_argument("--ledger", type=Path, default=Path("data/trial_ledger.jsonl"))
    p.add_argument("--no-ledger", action="store_true",
                   help="Do not append runs to the trial ledger (discouraged)")
    p.add_argument("--no-placebo", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="Skip plateau/stress reruns (verdict caps at AMBER)")
    p.add_argument("--no-save", action="store_true",
                   help="Do not save equity/report files")
    p.add_argument("--json-out", default=None, help="Write all verdicts as JSON here")
    p.set_defaults(func=cmd_skeptic)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
