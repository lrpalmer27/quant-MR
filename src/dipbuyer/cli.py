"""Command-line interface: download-data | scan | backtest | compare | signals | skeptic.

Thin layer over the engine. Data comes from the CSV cache; missing data is
downloaded via yfinance unless ``--offline`` is given. The ``signals``
subcommands journal buy/sell signals and score what price did afterwards
(see docs/SIGNAL_TRACKING.md).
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
from dipbuyer.signal_tracking import (
    ENTRY_RULES,
    SIDES,
    SignalJournal,
    check_live_forward,
    default_journal_path,
    evaluate_signals,
    filter_records,
    make_record,
    records_from_backtest_trades,
    records_from_scan,
    scorecard,
    strategy_id_for,
)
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


# --------------------------------------------------------------------------
# Signal tracking: journal buy/sell signals, score what price did next
# --------------------------------------------------------------------------

def _journal(args: argparse.Namespace) -> SignalJournal:
    return SignalJournal(args.journal or default_journal_path(args.data_dir))


def _report_journal_write(added, skipped, journal: SignalJournal) -> None:
    print(
        f"Journal {journal.path}: {len(added)} signal(s) recorded, "
        f"{len(skipped)} duplicate(s) skipped (already journaled)."
    )
    for record in added:
        print(
            f"  {record.signal_date} {record.side:<4} {record.ticker:<8} "
            f"{record.strategy_id} [{record.source}]"
        )


def cmd_signals_record_scan(args: argparse.Namespace) -> int:
    """Journal today's selected buy candidates as live_forward signals."""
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
    chosen = (
        candidates if args.all_eligible
        else select_candidates(candidates, config, slots=config.max_positions)
    )
    # Anti-backfill guard: check the full local cache (not just the loaded
    # window) for bars after the signal date. A scan dated in the past with
    # newer bars on disk is a backfill and must not pose as forward evidence.
    cache = PriceCache(args.data_dir / "cache")
    cached = cache.load([*universe.tickers, universe.benchmark])
    guard_prices = pd.concat([prices, benchmark, cached], ignore_index=True) \
        if len(cached) else pd.concat([prices, benchmark], ignore_index=True)
    check_live_forward(
        end, guard_prices,
        tickers=[*chosen["ticker"].astype(str), universe.benchmark]
        if len(chosen) else [universe.benchmark],
    )
    records = records_from_scan(
        chosen, config, universe=universe.name, benchmark=universe.benchmark,
        signal_date=end, entry_rule=args.entry_rule, notes=args.notes,
    )
    journal = _journal(args)
    added, skipped = journal.append_many(records)
    kind = "eligible" if args.all_eligible else "selected"
    print(
        f"Scan {universe.name} variant {config.name} as of {end}: "
        f"{len(candidates)} eligible, journaling {len(chosen)} {kind} buy "
        "signal(s) as live_forward."
    )
    if len(chosen) == 0:
        print("  No candidates today — nothing to journal. Cash is a position.")
    _report_journal_write(added, skipped, journal)
    print(
        "Note: sells are not journaled from scans (exits depend on open "
        "positions). Sell signals come from record-backtest or signals add."
    )
    print("Research/paper only — not financial advice.")
    return 0


def cmd_signals_record_backtest(args: argparse.Namespace) -> int:
    """Journal a backtest's filled buy/sell signals as source=backtest."""
    universe = load_universe(args.universe, args.config_dir)
    config = get_variant(args.config_dir / "variants.yaml", args.variant)
    start = date.fromisoformat(args.start) - timedelta(days=WARMUP_DAYS)
    end = date.fromisoformat(args.end)
    prices, benchmark = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    result = _run_one_backtest(args, universe, config, prices, benchmark)
    records, skipped_liquidations = records_from_backtest_trades(
        result.trades, config, universe=universe.name,
        benchmark=universe.benchmark, entry_rule=args.entry_rule,
        notes=args.notes,
    )
    journal = _journal(args)
    added, skipped = journal.append_many(records)
    print(
        f"Backtest {universe.name} variant {config.name} "
        f"{args.start}..{args.end}: {len(result.trades)} filled trade(s) -> "
        f"{len(records)} signal(s) journaled as source=backtest "
        f"({skipped_liquidations} end-of-backtest liquidation(s) not "
        "journaled as sells)."
    )
    _report_journal_write(added, skipped, journal)
    print(
        "Backtest signals are backfilled history, not forward evidence; "
        "reports always keep them separate from live_forward."
    )
    return 0


def cmd_signals_add(args: argparse.Namespace) -> int:
    """Journal one manual signal (a friend's idea, a gut call, a sell)."""
    signal_day = date.fromisoformat(args.date) if args.date else date.today()
    if args.variant:
        config = get_variant(args.config_dir / "variants.yaml", args.variant)
        strategy_id, variant, config_hash = (
            strategy_id_for(config), config.name, config.config_hash()
        )
    else:
        strategy_id, variant, config_hash = args.strategy, "", ""
    if args.source == "live_forward":
        cache = PriceCache(args.data_dir / "cache")
        check_live_forward(
            signal_day, cache.load([args.ticker, args.benchmark]),
            tickers=[args.ticker, args.benchmark],
        )
    record = make_record(
        strategy_id=strategy_id, variant=variant, config_hash=config_hash,
        universe=args.universe, ticker=args.ticker, side=args.side,
        signal_date=signal_day, source=args.source,
        entry_rule=args.entry_rule, signal_price=args.price,
        benchmark=args.benchmark, score=args.score, notes=args.notes,
    )
    journal = _journal(args)
    added, skipped = journal.append_many([record])
    _report_journal_write(added, skipped, journal)
    return 0


def _filtered_records(args: argparse.Namespace):
    journal = _journal(args)
    records = filter_records(
        journal.load(),
        sources=[args.source] if getattr(args, "source", None) else None,
        sides=[args.side] if getattr(args, "side", None) else None,
        strategies=[args.strategy] if getattr(args, "strategy", None) else None,
    )
    return journal, records


def cmd_signals_list(args: argparse.Namespace) -> int:
    journal, records = _filtered_records(args)
    if not records:
        print(f"No signals in {journal.path} (with those filters).")
        print("Record some: dipbuyer signals record-scan --universe sp500")
        return 0
    rows = [
        {
            "signal_date": r.signal_date, "side": r.side, "ticker": r.ticker,
            "strategy": r.strategy_id, "source": r.source,
            "entry_rule": r.entry_rule, "score": r.score,
            "recorded_at": r.recorded_at,
        }
        for r in sorted(records, key=lambda r: (r.signal_date, r.ticker))
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n{len(records)} signal(s) in {journal.path}")
    return 0


def _signal_prices(args: argparse.Namespace, records) -> pd.DataFrame:
    """Cache-first prices for every journal ticker + benchmark."""
    tickers = sorted({r.ticker for r in records} | {r.benchmark for r in records})
    cache = PriceCache(args.data_dir / "cache")
    if args.offline:
        return cache.load(tickers)
    start = min(date.fromisoformat(r.signal_date) for r in records) - timedelta(days=10)
    try:
        return _provider(args.data_dir).get_prices(tickers, start, date.today())
    except RuntimeError as exc:
        print(f"Price download failed ({exc}); reporting from cache only.")
        return cache.load(tickers)


def cmd_signals_report(args: argparse.Namespace) -> int:
    """Scorecard + open/matured outcomes for journaled signals."""
    journal, records = _filtered_records(args)
    if not records:
        print(f"No signals in {journal.path} (with those filters).")
        print("Record some: dipbuyer signals record-scan --universe sp500")
        print("Or backfill history: dipbuyer signals record-backtest "
              "--universe sp500 --start 2020-01-01")
        return 0
    prices = _signal_prices(args, records)
    evaluation = evaluate_signals(records, prices)
    card = scorecard(evaluation.horizons)

    print(f"Signal report: {len(records)} signal(s) from {journal.path}")
    print("Directed returns: sells score positive when price falls "
          "(avoided loss). Excess = directed return minus benchmark's.\n")
    if len(card):
        display = card.copy()
        for col in ("hit_rate", "mean_return", "median_return", "expectancy",
                    "mean_excess_return", "best_return", "worst_return",
                    "avg_mae", "avg_mfe"):
            display[col] = display[col].map(lambda v: _fmt_pct(v))
        print(display[[
            "strategy_id", "source", "side", "horizon", "n_signals",
            "n_matured", "n_pending", "hit_rate", "expectancy",
            "median_return", "mean_excess_return", "avg_mae", "avg_mfe",
            "warning",
        ]].to_string(index=False))

    signals = evaluation.signals
    open_signals = signals[signals["status"].isin(["open", "awaiting_entry"])]
    print(f"\nOpen / pending signals ({len(open_signals)}):")
    if len(open_signals):
        display = open_signals.copy()
        display["current_return"] = display["current_return"].map(
            lambda v: _fmt_pct(v)
        )
        print(display[[
            "signal_date", "side", "ticker", "strategy_id", "source",
            "entry_date", "entry_price", "last_date", "last_price",
            "elapsed_trading_days", "current_return", "status",
        ]].to_string(index=False))
    else:
        print("  None — every signal has matured at all horizons "
              "(or has no price data).")

    no_data = signals[signals["status"] == "no_price_data"]
    if len(no_data):
        print(
            f"\n{len(no_data)} signal(s) have no price data in the cache "
            f"({', '.join(sorted(no_data['ticker'].unique()))}). "
            "Run dipbuyer download-data, or drop --offline."
        )
    if args.csv:
        evaluation.horizons.to_csv(args.csv, index=False)
        print(f"\nPer-signal horizon outcomes written to {args.csv}")
    print("\nSmall samples lie: rows flagged 'small sample' are mostly "
          "noise. Judge live_forward separately from backtest.")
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


def cmd_pairs_discover(args: argparse.Namespace) -> int:
    """Exploratory scan for NEW matched pairs (see docs/PAIR_DISCOVERY.md)."""
    import json

    from dipbuyer.pair_discovery import (
        append_discovery_log,
        discover_pairs,
        format_report,
        load_discovery_config,
        load_discovery_universe,
        load_preregistered_pairs,
        make_demo_discovery_data,
    )

    config = load_discovery_config(args.config_dir / "pair-discovery.yaml")
    if args.demo:
        prices, universe, preregistered = make_demo_discovery_data()
    else:
        universe = load_discovery_universe(args.config_dir / "discovery-universe.csv")
        preregistered = load_preregistered_pairs(
            args.config_dir / "preregistered-pairs.csv"
        )
        verdicts = {"pass", "watch"} if args.include_watch else {"pass"}
        tickers = sorted(universe.loc[universe["verdict"].isin(verdicts), "ticker"])
        end = date.fromisoformat(args.as_of) if args.as_of else date.today()
        start = end - timedelta(days=550)
        if args.offline:
            prices = PriceCache(args.data_dir / "cache").load(tickers)
            if prices.empty:
                raise SystemExit(
                    "No cached prices for discovery names and --offline given. "
                    "Run without --offline once to download, or use --demo."
                )
        else:
            prices = _provider(args.data_dir).get_prices(tickers, start, end)
    report = discover_pairs(
        prices,
        universe,
        preregistered,
        config,
        as_of=date.fromisoformat(args.as_of) if args.as_of else None,
        include_watch=args.include_watch,
        top=args.top,
        demo=args.demo,
    )
    print(format_report(report))
    if not args.no_save:
        out_dir = args.data_dir / "pair_discovery"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = report["formation_end"]
        (out_dir / f"{stamp}.json").write_text(json.dumps(report, indent=2, default=str))
        if report["candidates"]:
            pd.DataFrame(report["candidates"]).to_csv(
                out_dir / f"{stamp}.csv", index=False
            )
        entry = append_discovery_log(args.data_dir / "trial_ledger.jsonl", report)
        print(
            f"\nLogged scan ({entry['combinations_tested']} combinations tested) to "
            f"{args.data_dir / 'pair_discovery_log.jsonl'}; artifacts in {out_dir}/"
        )
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dipbuyer",
        description="Mean Reversion Buyer — mean-reversion dip scanner + backtester "
                    "(research/paper only).",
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

    signals = sub.add_parser(
        "signals",
        help="Journal buy/sell signals and score what price did afterwards",
    )
    signal_sub = signals.add_subparsers(dest="signals_command", required=True)

    def journal_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--journal", type=Path, default=None,
            help="Journal JSONL path (default: <data-dir>/signal_journal.jsonl; "
                 "point it at a tracked file to share with friends)",
        )

    def entry_rule_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--entry-rule", choices=ENTRY_RULES, default="next_open",
            help="next_open (default, backtester convention) or signal_close",
        )

    def filter_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--source", choices=["live_forward", "backtest", "manual"],
                       default=None)
        p.add_argument("--side", choices=SIDES, default=None)
        p.add_argument("--strategy", default=None,
                       help="Exact strategy_id, e.g. C@a1b2c3d4e5f6")

    p = signal_sub.add_parser(
        "record-scan",
        help="Journal today's selected buy candidates as live_forward",
    )
    p.add_argument("--universe", default="sp500")
    p.add_argument("--variant", default="C")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--all-eligible", action="store_true",
                   help="Journal every eligible candidate, not just selected")
    p.add_argument("--notes", default="")
    journal_arg(p)
    entry_rule_arg(p)
    p.set_defaults(func=cmd_signals_record_scan)

    p = signal_sub.add_parser(
        "record-backtest",
        help="Journal a backtest's filled buy/sell signals (source=backtest)",
    )
    p.add_argument("--universe", default="sp500")
    p.add_argument("--variant", default="C")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=str(date.today()))
    p.add_argument("--split-date", default=None, help=argparse.SUPPRESS)
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--notes", default="")
    journal_arg(p)
    entry_rule_arg(p)
    p.set_defaults(func=cmd_signals_record_backtest)

    p = signal_sub.add_parser("add", help="Journal one manual signal")
    p.add_argument("--ticker", required=True)
    p.add_argument("--side", choices=SIDES, required=True)
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--strategy", default="manual",
                   help="Strategy name (ignored when --variant is given)")
    p.add_argument("--variant", default=None,
                   help="Attribute the signal to this variant's exact rules")
    p.add_argument("--universe", default="manual")
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--price", type=float, default=None,
                   help="Signal-day close, if known")
    p.add_argument("--score", type=float, default=None)
    p.add_argument("--source", choices=["manual", "live_forward"],
                   default="manual")
    p.add_argument("--notes", default="")
    journal_arg(p)
    entry_rule_arg(p)
    p.set_defaults(func=cmd_signals_add)

    p = signal_sub.add_parser("list", help="List journaled signals")
    journal_arg(p)
    filter_args(p)
    p.set_defaults(func=cmd_signals_list)

    p = signal_sub.add_parser(
        "report", help="Scorecard: what did price do after each signal?"
    )
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--csv", type=Path, default=None,
                   help="Also write per-signal horizon outcomes to this CSV")
    journal_arg(p)
    filter_args(p)
    p.set_defaults(func=cmd_signals_report)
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

    p = sub.add_parser(
        "pairs-discover",
        help="EXPLORATORY scan for new matched pairs (quality-pass names, "
        "same grouping only; candidates need later confirmation)",
    )
    p.add_argument("--demo", action="store_true", help="Synthetic labelled data, offline")
    p.add_argument("--include-watch", action="store_true",
                   help="Also consider quality-screen watch names (labelled)")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD formation end (default: latest)")
    p.add_argument("--offline", action="store_true", help="Use price cache only")
    p.add_argument("--no-save", action="store_true",
                   help="Do not write artifacts or the trial-ledger entry")
    p.set_defaults(func=cmd_pairs_discover)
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
