"""Mean Reversion Buyer command-line interface (package/CLI: dipbuyer).

download-data | scan | backtest | compare | watchlist | discover |
costs | quality-screen | pairs-scan | pairs-backtest | pairs-compare |
signals | skeptic | search | momentum-search | moonshot.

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
from dipbuyer.costs import COST_FIELDS, load_cost_model, update_cost_model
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


def _cost_model(args: argparse.Namespace):
    path = getattr(args, "costs_file", None) or (args.config_dir / "costs.yaml")
    return load_cost_model(path)


def _load_prices(
    universe: Universe,
    start: date,
    end: date,
    *,
    data_dir: Path,
    offline: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (universe, S&P 500 primary, secondary) prices, cache-first."""
    cache = PriceCache(data_dir / "cache")
    tickers = universe.tickers
    secondary_ticker = universe.secondary_benchmark
    if offline:
        prices = cache.load(tickers)
        benchmark = cache.load([universe.benchmark])
        secondary = cache.load([secondary_ticker]) if secondary_ticker else benchmark.iloc[0:0]
        if len(prices) == 0:
            raise SystemExit(
                "No cached prices found and --offline was given. "
                f"Run: dipbuyer download-data --universe {universe.name}"
            )
        return prices, benchmark, secondary
    provider = _provider(data_dir)
    prices = provider.get_prices(tickers, start, end)
    benchmark = provider.get_prices([universe.benchmark], start, end)
    secondary = (
        provider.get_prices([secondary_ticker], start, end)
        if secondary_ticker else benchmark.iloc[0:0]
    )
    return prices, benchmark, secondary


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
        ("S&P 500 total return", _fmt_pct(metrics.get("benchmark_total_return"))),
        ("Excess vs S&P 500", _fmt_pct(metrics.get("excess_total_return"))),
        ("Excess CAGR vs S&P 500", _fmt_pct(metrics.get("excess_cagr"))),
        ("Relative drawdown vs S&P", _fmt_pct(metrics.get("relative_max_drawdown"))),
        ("Sharpe", f"{metrics.get('sharpe', float('nan')):.2f}"),
        ("Sortino", f"{metrics.get('sortino', float('nan')):.2f}"),
        ("Max drawdown", _fmt_pct(metrics.get("max_drawdown"))),
        ("Alpha vs S&P 500 (ann.)", _fmt_pct(metrics.get("alpha_annualized"))),
        ("Beta vs S&P 500", f"{metrics.get('beta', float('nan')):.2f}"),
        ("Info ratio vs S&P 500", f"{metrics.get('information_ratio', float('nan')):.2f}"),
        ("Total costs ($)", f"{metrics.get('total_costs', float('nan')):,.0f}"),
        ("Costs (bps avg capital)", f"{metrics.get('costs_bps_of_avg_capital', float('nan')):.1f}"),
        ("Avg cost / trade ($)", f"{metrics.get('avg_cost_per_trade', float('nan')):,.2f}"),
        ("% gross profit eaten", _fmt_pct(metrics.get("pct_gross_profit_consumed"))),
        ("Avg trade gross/net",
         f"{_fmt_pct(metrics.get('gross_expectancy_per_trade'))} / "
         f"{_fmt_pct(metrics.get('expectancy_per_trade'))}"),
        ("Sharpe gross/net",
         f"{metrics.get('gross_sharpe_approx', float('nan')):.2f} / "
         f"{metrics.get('sharpe', float('nan')):.2f}"),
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
    if universe.secondary_benchmark:
        tickers.append(universe.secondary_benchmark)
    prices = provider.get_prices(tickers, start, end, force_refresh=True)
    print(
        f"Downloaded/cached {len(prices)} rows for {prices['ticker'].nunique()} "
        f"tickers ({universe.name} + S&P 500/SPY"
        + (f" + secondary {universe.secondary_benchmark}"
           if universe.secondary_benchmark else "")
        + f") into {args.data_dir / 'cache'}"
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
    prices, benchmark, secondary = _load_prices(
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

    regime = secondary if len(secondary) else benchmark
    bench_close = (
        regime.sort_values("date").set_index("date")["adj_close"]
        if len(regime) else pd.Series(dtype=float)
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
        model = _cost_model(args)
        snapshot_id = storage.save_snapshot(
            snapshot, universe=universe.name, as_of=str(end), config=config,
            cost_model_version=model.version,
            cost_model_hash=model.config_hash(),
        )
        print(f"\nSaved immutable snapshot {snapshot_id} to {args.data_dir / 'dipbuyer.db'}")
    print("Research/paper only — not financial advice.")
    return 0


def _run_one_backtest(
    args: argparse.Namespace, universe: Universe, config: StrategyConfig,
    prices: pd.DataFrame, benchmark: pd.DataFrame,
    secondary: pd.DataFrame | None = None,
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
        cost_model=_cost_model(args),
        regime_benchmark_prices=secondary,
        secondary_benchmark_ticker=universe.secondary_benchmark,
        secondary_benchmark_prices=secondary,
    )


def cmd_backtest(args: argparse.Namespace) -> int:
    universe = load_universe(args.universe, args.config_dir)
    config = get_variant(args.config_dir / "variants.yaml", args.variant)
    start = date.fromisoformat(args.start) - timedelta(days=WARMUP_DAYS)
    end = date.fromisoformat(args.end)
    prices, benchmark, secondary = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    result = _run_one_backtest(
        args, universe, config, prices, benchmark, secondary)
    print(f"Mean Reversion Buyer backtest {universe.name} variant "
          f"{config.name}: {config.description}")
    print(f"Benchmark: {result.benchmark_label}; costs: "
          f"v{result.cost_model_version} ({result.cost_model_hash})")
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
    prices, benchmark, secondary = _load_prices(
        universe, start, end, data_dir=args.data_dir, offline=args.offline
    )
    rows = []
    warnings_printed: set[str] = set()
    storage = None if args.no_save else Storage(args.data_dir / "dipbuyer.db")
    for name in args.variants:
        if name not in variants:
            raise SystemExit(f"Unknown variant {name!r}. Available: {sorted(variants)}")
        result = _run_one_backtest(args, universe, variants[name], prices, benchmark, secondary)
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
        "total_return", "benchmark_total_return", "excess_cagr",
        "alpha_annualized", "beta", "information_ratio",
        "relative_max_drawdown", "sharpe", "max_drawdown", "total_costs",
        "costs_bps_of_avg_capital", "turnover", "avg_exposure", "rank_ic",
    ]
    print(table[[c for c in columns if c in table]].round(3).to_string())
    return 0


# ---------------------------------------------------------------------------
# Phase 3: quality-producer screen + value-producer pairs
# ---------------------------------------------------------------------------

def _pairs_setup(args):
    from dipbuyer.pairs import load_pairs, load_pairs_config

    config = load_pairs_config(args.config_dir / "value-pairs.yaml")
    pairs = load_pairs(args.config_dir / config.pairs_file)
    if getattr(args, "pair", None):
        pairs = [p for p in pairs if p.pair_id == args.pair]
        if not pairs:
            raise SystemExit(f"Unknown pair {args.pair!r} (format KO/PEP)")
    return config, pairs


def _load_pair_prices(args, pairs, start, end):
    """Pair names + SPY/XLP, cache-first; --offline never downloads."""
    from dipbuyer.pairs import pair_names

    tickers = [*pair_names(pairs), "SPY", "XLP"]
    cache = PriceCache(args.data_dir / "cache")
    if args.offline:
        prices = cache.load(tickers)
        if len(prices) == 0:
            raise SystemExit(
                "No cached pair prices and --offline given. Run without "
                "--offline once to download into data/cache/.")
        return prices
    provider = _provider(args.data_dir)
    return provider.get_prices(tickers, start, end)


def _earnings_known(args, pairs, start, end) -> bool:
    """True only where historical earnings dates actually exist in cache."""
    from dipbuyer.data.fundamentals import load_earnings_csv
    from dipbuyer.pairs import pair_names

    records = load_earnings_csv(args.data_dir / "earnings.csv")
    names = set(pair_names(pairs))
    covered = {r.ticker for r in records
               if r.ticker in names and start <= r.earnings_date <= end}
    # Filtered label only with broad coverage of the names actually run
    # (full set: 53/54; a one-pair subset needs both legs covered).
    return bool(names) and len(covered) / len(names) >= 0.8


def cmd_quality_screen(args: argparse.Namespace) -> int:
    from dipbuyer.producer_screen import load_candidates, run_screen, screen_config_hash

    candidates = load_candidates(args.config_dir / "quality-producers.csv")
    fundamentals, _ = _cached_phase2_providers(args.data_dir)
    as_of = date.fromisoformat(args.date) if args.date else date.today()
    frame = run_screen(candidates, fundamentals, as_of=as_of,
                       lag_days=args.lag_days)
    counts = frame["verdict"].value_counts().to_dict() if len(frame) else {}
    print(f"Quality-producer screen as of {as_of}: {counts} "
          f"(pass >=65, watch 50-64, fail <50, unknown = data missing)")
    print(frame[["ticker", "group", "score", "verdict"]].to_string(index=False))
    if not args.no_save:
        storage = Storage(args.data_dir / "dipbuyer.db")
        model = _cost_model(args)
        snap_id = storage.save_screen_snapshot(
            frame, as_of=str(as_of),
            config_hash=screen_config_hash(candidates),
            cost_model_version=model.version,
            cost_model_hash=model.config_hash())
        print(f"Saved immutable screen snapshot {snap_id}")
    print("Pass = eligible for pair matching, not a buy. Research/paper only.")
    return 0


def _watchlist_entries(args):
    from dipbuyer.pairs import load_pairs, load_pairs_config
    from dipbuyer.watchlist import load_watchlist, seed_watchlist

    path = args.config_dir / "watchlist.csv"
    entries = load_watchlist(path)
    if not entries:  # seed from the 30 pre-registered pairs
        config = load_pairs_config(args.config_dir / "value-pairs.yaml")
        entries = seed_watchlist(path, load_pairs(args.config_dir / config.pairs_file))
    return entries


def cmd_watchlist_list(args: argparse.Namespace) -> int:
    from dipbuyer.watchlist import load_candidate_pool

    entries = _watchlist_entries(args)
    if args.status == "explore":
        entries = load_candidate_pool(args.config_dir)
    elif args.status == "tracked":
        entries = [e for e in entries if e.status == "tracked"]
    print(f"Master watchlist ({args.status}): {len(entries)} matched pairs "
          f"({args.config_dir / 'watchlist.csv'})")
    for e in entries:
        extra = f" exploratory until {e.exploratory_until}" if e.exploratory_until else ""
        print(f"  {e.pair_id:<14} {e.group:<24} {e.status:<8} {e.source}{extra}")
    return 0


def cmd_watchlist_promote(args: argparse.Namespace) -> int:
    from dipbuyer.watchlist import promote

    _watchlist_entries(args)
    entry = promote(args.config_dir / "watchlist.csv", args.pair)
    print(f"Tracking on main page: {entry.pair_id} ({entry.group})")
    return 0


def cmd_watchlist_demote(args: argparse.Namespace) -> int:
    from dipbuyer.watchlist import demote

    _watchlist_entries(args)
    entry = demote(args.config_dir / "watchlist.csv", args.pair)
    print(f"Moved back to Explore pool: {entry.pair_id} ({entry.group})")
    return 0


def cmd_watchlist_add(args: argparse.Namespace) -> int:
    from dipbuyer.watchlist import add_to_watchlist

    _watchlist_entries(args)  # ensure seeded first
    entry, added = add_to_watchlist(
        args.config_dir / "watchlist.csv", group=args.group,
        ticker_a=args.ticker_a, ticker_b=args.ticker_b,
        source=args.source, exploratory_until=args.exploratory_until or "")
    print(f"{'Added' if added else 'Already watching'}: {entry.pair_id} "
          f"({entry.group}, {entry.source})")
    return 0


def cmd_ticket(args: argparse.Namespace) -> int:
    """Trade ticket: volume, purchase cost, break-even, scenarios."""
    from dipbuyer.pairs import build_panels, load_pairs_config, spread_series, zscore_series
    from dipbuyer.sizing import TicketInputs, convergence_move, make_ticket, sensitivity

    a, b = args.pair.split("/")
    prices = PriceCache(args.data_dir / "cache").load([a, b])
    if len(prices) == 0 and args.price is None:
        raise SystemExit(
            "No cached prices for this pair. Run dipbuyer watchlist scan "
            "once to download, or pass --price.")
    config = load_pairs_config(args.config_dir / "value-pairs.yaml")
    model = _cost_model(args).current()
    z_now, spread_std, last = 0.0, 0.0, {}
    if len(prices):
        from dipbuyer.pairs import PairDef

        panels = build_panels(prices)
        pair = PairDef(group="", ticker_a=a, ticker_b=b)
        spread = spread_series(panels, pair)
        z = zscore_series(spread, config.z_window_days)
        z_now = float(z.iloc[-1]) if len(z.dropna()) else 0.0
        spread_std = float(spread.tail(config.z_window_days).std())
        for ticker in (a, b):
            if panels.has(ticker):
                last[ticker] = float(panels.close[ticker].dropna().iloc[-1])
    laggard, leader = (b, a) if z_now > 0 else (a, b)
    conv = convergence_move(z_now, config.z_exit, spread_std)
    for ticker, side, weight in [(laggard, "buy", args.weight),
                                 (leader, "sell", args.weight / 2)]:
        price = args.price if ticker == laggard and args.price else last.get(ticker)
        if not price:
            continue
        inp = TicketInputs(
            price=price, capital=args.capital, weight=weight,
            shares_override=args.shares if side == "buy" else None,
            side=side,
            spread_slippage_bps=model.spread_slippage_bps_per_leg_side,
            commission_per_trade=model.commission_per_trade,
            commission_per_share=model.commission_per_share,
            commission_bps=model.commission_bps,
            fx_bps=model.fx_bps if ticker.endswith(".TO") else 0.0,
            borrow_bps_per_year=model.borrow_bps_per_year,
            hold_days=args.hold_days, cost_multiplier=args.cost_mult)
        ticket = make_ticket(inp, ticker=ticker, convergence_move=conv)
        label = "Long-only" if side == "buy" else "Neutral short leg (shelved)"
        print(f"{label}: {ticket.headline}")
        for move in (0.01, 0.02, 0.05):
            s = ticket.scenario(move)
            print(f"  +{move*100:.0f}% move: gross ${s['gross']:+,.0f} "
                  f"net ${s['net']:+,.0f}")
        print(f"  Flat/time-stop: ${-ticket.round_trip_cost:+,.0f} (costs only)")
        for row in sensitivity(inp, ticker=ticker, move=conv or 0.02):
            print(f"  {row['scenario']:<12} net ${row['net_at_move']:+,.0f} "
                  f"(cost {row['cost_pct']:.2f}% of position, "
                  f"{row['worse_than_current']:+,.0f} vs current)")
    print("Paper/research. Prices are last close; fills would be next open.")
    return 0


def cmd_watchlist_scan(args: argparse.Namespace) -> int:
    """Check ALL watched pairs; flag buy-laggard/sell-leader opportunities."""
    from dipbuyer.pairs import load_pairs_config, pairs_scan
    from dipbuyer.watchlist import SHELVED_NOTE, classify_watchlist

    entries = [e for e in _watchlist_entries(args) if e.status == "tracked"]
    pairs = [e.to_pair_def() for e in entries]
    config = load_pairs_config(args.config_dir / "value-pairs.yaml")
    end = date.fromisoformat(args.date) if args.date else date.today()
    prices = _load_pair_prices(args, pairs, end - timedelta(days=800), end)
    fundamentals, earnings = _cached_phase2_providers(args.data_dir)
    frame = classify_watchlist(pairs_scan(
        prices, pairs, config, as_of=end,
        fundamentals_provider=fundamentals, earnings_provider=earnings,
        earnings_known=_earnings_known(args, pairs, end - timedelta(days=800), end)),
        entries)
    opps = frame[frame["plain_status"] == "OPPORTUNITY"]
    print(f"{len(opps)} buy/sell opportunities across your {len(frame)} "
          f"watched pairs (as of {end}).")
    for _, row in frame.iterrows():
        print(f"  {row['plain_status']:<32} {row['pair']:<12} {row['group']}")
        print(f"      {row['action']} — {row['why']}")
    print(SHELVED_NOTE)
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    """Exploratory scan for NEW matched pairs (Explore page engine)."""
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
            args.config_dir / "preregistered-pairs.csv")
        # Already-watched pairs are not "new" either.
        preregistered |= {e.key for e in _watchlist_entries(args)}
        verdicts = {"pass", "watch"} if args.include_watch else {"pass"}
        tickers = sorted(universe.loc[universe["verdict"].isin(verdicts), "ticker"])
        end = date.fromisoformat(args.as_of) if args.as_of else date.today()
        if args.offline:
            prices = PriceCache(args.data_dir / "cache").load(tickers)
            if prices.empty:
                raise SystemExit(
                    "No cached prices for discovery names and --offline given. "
                    "Run without --offline once to download, or use --demo.")
        else:
            prices = _provider(args.data_dir).get_prices(
                tickers, end - timedelta(days=550), end)
    report = discover_pairs(
        prices, universe, preregistered, config,
        as_of=date.fromisoformat(args.as_of) if args.as_of else None,
        include_watch=args.include_watch, top=args.top, demo=args.demo)
    print(format_report(report))
    if not args.no_save:
        out_dir = args.data_dir / "pair_discovery"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = report["formation_end"]
        (out_dir / f"{stamp}.json").write_text(
            json.dumps(report, indent=2, default=str))
        if report["candidates"]:
            pd.DataFrame(report["candidates"]).to_csv(
                out_dir / f"{stamp}.csv", index=False)
        entry = append_discovery_log(args.data_dir / "trial_ledger.jsonl", report)
        print(f"\nLogged scan ({entry['combinations_tested']} combinations "
              f"tested) to trial ledger; artifacts in {out_dir}/")
        print("Add one: dipbuyer watchlist add --group <group> <A> <B> "
              "--source discovery")
    return 0


def cmd_pairs_scan(args: argparse.Namespace) -> int:
    from dipbuyer.pairs import pairs_scan

    config, pairs = _pairs_setup(args)
    end = date.fromisoformat(args.date) if args.date else date.today()
    start = end - timedelta(days=800)
    prices = _load_pair_prices(args, pairs, start, end)
    fundamentals, earnings = _cached_phase2_providers(args.data_dir)
    frame = pairs_scan(
        prices, pairs, config, as_of=end,
        fundamentals_provider=fundamentals, earnings_provider=earnings,
        earnings_known=_earnings_known(args, pairs, start, end))
    print(f"Pairs scan as of {end} ({len(pairs)} pre-registered pairs; "
          f"config {config.config_hash()})")
    for _, row in frame.iterrows():
        flag = "SIGNAL" if row["signal"] else "      "
        print(f"  {flag} {row['pair']:<12} z={row['z']:+.2f} "
              f"{'qualified' if row['qualified'] else row['qualification']}"
              f" {row['status']}")
        if row["signal"]:
            print(f"         {row['explanation']}")
    if not args.no_save:
        storage = Storage(args.data_dir / "dipbuyer.db")
        model = _cost_model(args)
        frame = frame.assign(cost_model_version=model.version,
                             cost_model_hash=model.config_hash())
        snap_id = storage.save_pair_snapshot(
            frame, as_of=str(end), config_hash=config.config_hash(),
            cost_model_version=model.version,
            cost_model_hash=model.config_hash())
        print(f"Saved immutable pair snapshot {snap_id}")
    print("Research/paper only — not financial advice.")
    return 0


def _pairs_compare(args, arms):
    from dipbuyer.pairs import run_pairs_compare

    config, pairs = _pairs_setup(args)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    prices = _load_pair_prices(
        args, pairs, start - timedelta(days=800), end)
    fundamentals, earnings = _cached_phase2_providers(args.data_dir)
    dip_config = None
    if "A1" in arms:
        dip_config = get_variant(args.config_dir / "variants.yaml", "C")
    result = run_pairs_compare(
        prices, pairs, config, arms=tuple(arms), start=start, end=end,
        fundamentals_provider=fundamentals, earnings_provider=earnings,
        earnings_known=_earnings_known(args, pairs, start, end),
        dip_config=dip_config, cost_model=_cost_model(args))
    return config, result


def _print_pairs_result(result) -> None:
    print(f"Mean Reversion Buyer pairs {result.start_date.date()}.."
          f"{result.end_date.date()} ({result.earnings_label}; config "
          f"{result.config.config_hash()}; benchmark {result.benchmark_label}; "
          f"costs v{result.cost_model_version} ({result.cost_model_hash}))")
    for label, metrics in result.benchmark_metrics.items():
        print(f"[{label} buy & hold] CAGR {_fmt_pct(metrics.get('cagr'))}  "
              f"total {_fmt_pct(metrics.get('total_return'))}  "
              f"Sharpe {metrics.get('sharpe', float('nan')):.2f}  "
              f"maxDD {_fmt_pct(metrics.get('max_drawdown'))}")
    for warning in result.warnings:
        print(warning)
    for arm, arm_result in result.arms.items():
        m = arm_result.metrics
        print(f"\n[{arm}] trades {m.get('num_trades', 0):.0f}  "
              f"expectancy {_fmt_pct(m.get('expectancy_per_trade'))}  "
              f"win {_fmt_pct(m.get('win_rate'))}  CAGR {_fmt_pct(m.get('cagr'))}  "
              f"Sharpe {m.get('sharpe', float('nan')):.2f}  "
              f"maxDD {_fmt_pct(m.get('max_drawdown'))}  "
              f"gross {_fmt_pct(m.get('avg_gross_exposure'))}  "
              f"net {_fmt_pct(m.get('avg_net_exposure'))}  "
              f"excessCAGRvsSP500 {_fmt_pct(m.get('excess_cagr'))}  "
              f"alpha {_fmt_pct(m.get('alpha_annualized'))}  "
              f"beta {m.get('beta', float('nan')):.2f}  "
              f"IR {m.get('information_ratio', float('nan')):.2f}  "
              f"relDD {_fmt_pct(m.get('relative_max_drawdown'))}  "
              f"costs ${m.get('total_costs', float('nan')):,.0f}")
    if len(result.cost_drag):
        print("\nCost drag by arm:")
        print(result.cost_drag.round(4).to_string(index=False))
    if len(result.cost_sensitivity):
        print("\nCost sensitivity (current vs stress):")
        print(result.cost_sensitivity.round(4).to_string(index=False))
    if len(result.comparisons):
        print("\nPrimary comparisons (cluster bootstrap by entry date):")
        print(result.comparisons.round(4).to_string(index=False))
    print(f"\nVerdict: {result.verdict.get('verdict', '')}")
    for check in result.verdict.get("checks", []):
        print(f"  - {check}")


def cmd_pairs_backtest(args: argparse.Namespace) -> int:
    """Local subset: one arm (optionally one pair) of the full workflow."""
    _, result = _pairs_compare(args, [args.arm])
    _print_pairs_result(result)
    return 0


def cmd_pairs_compare(args: argparse.Namespace) -> int:
    """Full pre-registered workflow; writes CSVs + HTML report."""
    from dipbuyer.report import pairs_report_html

    config, result = _pairs_compare(args, list(args.arms))
    _print_pairs_result(result)
    if not args.no_save:
        stamp = result.end_date.date().isoformat()
        out_dir = args.data_dir / "reports" / f"pairs-{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        result.events.to_csv(out_dir / "events.csv", index=False)
        result.windows.to_csv(out_dir / "windows.csv", index=False)
        result.qualification.to_csv(out_dir / "qualification.csv", index=False)
        result.comparisons.to_csv(out_dir / "comparisons.csv", index=False)
        result.regimes.to_csv(out_dir / "regimes.csv", index=False)
        result.attribution_pair.to_csv(out_dir / "attribution_pair.csv", index=False)
        result.attribution_group.to_csv(out_dir / "attribution_group.csv", index=False)
        result.calibration.to_csv(out_dir / "calibration.csv", index=False)
        result.cost_drag.to_csv(out_dir / "cost_drag.csv", index=False)
        result.cost_sensitivity.to_csv(
            out_dir / "cost_sensitivity.csv", index=False)
        result.benchmark_equity.to_csv(
            out_dir / "benchmark_sp500.csv", index=False)
        for arm, arm_result in result.arms.items():
            arm_result.trades.to_csv(out_dir / f"trades_{arm}.csv", index=False)
            arm_result.equity.to_csv(out_dir / f"equity_{arm}.csv", index=False)
        (out_dir / "report.html").write_text(
            pairs_report_html(result), encoding="utf-8")
        storage = Storage(args.data_dir / "dipbuyer.db")
        run_id = storage.save_pairs_run(
            {"arms": {a: r.metrics for a, r in result.arms.items()},
             "verdict": result.verdict,
             "earnings_label": result.earnings_label,
             "benchmark_label": result.benchmark_label,
             "benchmark_metrics": result.benchmark_metrics,
             "cost_model": result.cost_model,
             "cost_drag": result.cost_drag.to_dict("records"),
             "cost_sensitivity": result.cost_sensitivity.to_dict("records")},
            config_hash=config.config_hash(),
            verdict=str(result.verdict.get("verdict", "")),
            cost_model_version=result.cost_model_version,
            cost_model_hash=result.cost_model_hash,
            cost_model=result.cost_model,
            benchmark_label=result.benchmark_label)
        print(f"\nSaved pairs run {run_id}; report: {out_dir / 'report.html'}")
    return 0


def cmd_costs(args: argparse.Namespace) -> int:
    """View or update config/costs.yaml (persisted edits only here)."""
    path = getattr(args, "costs_file", None) or (args.config_dir / "costs.yaml")
    if args.set:
        changes = {}
        for item in args.set:
            if "=" not in item:
                raise SystemExit(f"--set needs field=value, got {item!r}")
            key, value = item.split("=", 1)
            if key not in COST_FIELDS:
                raise SystemExit(
                    f"Unknown cost field {key!r}. Fields: {', '.join(COST_FIELDS)}")
            changes[key] = float(value)
        effective = (date.fromisoformat(args.effective_from)
                     if args.effective_from else date.today())
        model = update_cost_model(
            path, changes, effective_from=effective,
            version=args.version, label=args.label)
        print(f"Updated {path}: costs v{model.version} ({model.config_hash()})")
    else:
        model = load_cost_model(path)
        print(f"Mean Reversion Buyer costs: v{model.version} "
              f"({model.config_hash()}) from {path}")
    for entry in model.schedule:
        print(f"  from {entry.effective_from} [{entry.label}]: "
              f"spread/slippage {entry.spread_slippage_bps_per_leg_side:g} bps/leg/side, "
              f"borrow {entry.borrow_bps_per_year:g} bps/yr, "
              f"commission ${entry.commission_per_trade:g}/trade + "
              f"${entry.commission_per_share:g}/share + "
              f"{entry.commission_bps:g} bps, FX {entry.fx_bps:g} bps")
    print("Edit config/costs.yaml or use: dipbuyer costs "
          "--set spread_slippage_bps_per_leg_side=7 --effective-from YYYY-MM-DD")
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
    prices, benchmark, _secondary = _load_prices(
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
    prices, benchmark, _secondary = _load_prices(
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
def cmd_search(args: argparse.Namespace) -> int:
    """Recursive hurdle search: can anything beat SPY by +5pp/yr OOS?"""
    from dipbuyer.search import (
        append_trial_ledger,
        load_hurdle,
        prepare_data,
        render_search_md,
        run_search,
        trials_frame,
    )

    tickers: set[str] = set()
    for fname in ("watchlist.csv", "candidate-pairs.csv"):
        frame = pd.read_csv(args.config_dir / fname, dtype=str)
        tickers |= set(frame["ticker_a"]) | set(frame["ticker_b"])
    tickers.add("SPY")
    cache = PriceCache(args.data_dir / "cache")
    if args.offline:
        prices = cache.load(sorted(tickers))
        if len(prices) == 0:
            raise SystemExit("No cached prices and --offline given.")
    else:
        prices = _provider(args.data_dir).get_prices(
            sorted(tickers), date(2007, 1, 1), date.today())
    data = prepare_data(prices, args.config_dir,
                        cost_model=_cost_model(args),
                        capital=args.capital)
    hurdle = load_hurdle(args.config_dir / "hurdle.yaml")
    result = run_search(data, rounds=args.rounds, hurdle_pp=hurdle)
    md = render_search_md(result, data)
    print(md)
    if not args.no_save:
        docs = Path("docs/SEARCH.md")
        docs.write_text(md, encoding="utf-8")
        summary = {k: v for k, v in result.items() if k != "trials"}
        (args.config_dir / "search-results.json").write_text(
            json.dumps(summary, indent=1, default=float) + "\n",
            encoding="utf-8")
        out_csv = args.data_dir / "reports" / "search-trials.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        trials_frame(result["trials"]).to_csv(out_csv, index=False)
        n = append_trial_ledger(result["trials"],
                                args.data_dir / "trial_ledger.jsonl")
        print(f"Saved docs/SEARCH.md, config/search-results.json, "
              f"{out_csv}; appended {n} trials to trial ledger.")
    return 0


def cmd_momentum_search(args: argparse.Namespace) -> int:
    """Trend/momentum sleeve search vs +5pp hurdle (locked test)."""
    from dipbuyer.momentum import (
        SECTOR_ETFS,
        append_trial_ledger_mom,
        prepare_momentum_data,
        render_momentum_md,
        run_momentum_search,
        trials_frame_mom,
    )
    from dipbuyer.search import load_hurdle

    tickers: set[str] = {"SPY", "QQQ", "BIL", "SHY"} | set(SECTOR_ETFS)
    for fname in ("watchlist.csv", "candidate-pairs.csv"):
        frame = pd.read_csv(args.config_dir / fname, dtype=str)
        tickers |= set(frame["ticker_a"]) | set(frame["ticker_b"])
    for fname in ("quality-producers.csv", "universes/sp500.csv",
                  "universes/nasdaq100.csv"):
        frame = pd.read_csv(args.config_dir / fname, dtype=str)
        tickers |= set(frame["ticker"])
    # Broad universe: everything already cached.
    cache_dir = args.data_dir / "cache"
    if cache_dir.exists():
        tickers |= {f.stem for f in cache_dir.glob("*.csv")}
    cache = PriceCache(cache_dir)
    if args.offline:
        prices = cache.load(sorted(tickers))
        if len(prices) == 0:
            raise SystemExit("No cached prices and --offline given.")
    else:
        prices = _provider(args.data_dir).get_prices(
            sorted(tickers), date(2007, 1, 1), date.today())
    data = prepare_momentum_data(prices, args.config_dir,
                                 cost_model=_cost_model(args),
                                 capital=args.capital)
    hurdle = load_hurdle(args.config_dir / "hurdle.yaml")
    result = run_momentum_search(data, rounds=args.rounds, hurdle_pp=hurdle)
    md = render_momentum_md(result, data)
    print(md)
    if not args.no_save:
        Path("docs/MOMENTUM.md").write_text(md, encoding="utf-8")
        summary = {k: v for k, v in result.items() if k != "trials"}
        (args.config_dir / "momentum-results.json").write_text(
            json.dumps(summary, indent=1, default=float) + "\n",
            encoding="utf-8")
        out_csv = args.data_dir / "reports" / "momentum-trials.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        trials_frame_mom(result["trials"]).to_csv(out_csv, index=False)
        n = append_trial_ledger_mom(result["trials"],
                                    args.data_dir / "trial_ledger.jsonl")
        print(f"Saved docs/MOMENTUM.md, config/momentum-results.json, "
              f"{out_csv}; appended {n} trials to trial ledger.")
    return 0


def cmd_moonshot(args: argparse.Namespace) -> int:
    """Moonshot studies vs +10pp/yr bar (fixed rules, all variants logged)."""
    from dipbuyer.moonshot import (
        SECTOR_ETFS,
        TICKERS,
        prepare,
        render_md,
        run_studies,
        save_results,
    )

    nasdaq = pd.read_csv(args.config_dir / "universes/nasdaq100.csv",
                         dtype=str)
    seed = sorted(nasdaq["ticker"])
    tickers = sorted(set(TICKERS) | set(SECTOR_ETFS) | set(seed))
    cache = PriceCache(args.data_dir / "cache")
    if args.offline:
        prices = cache.load(tickers)
        if len(prices) == 0:
            raise SystemExit("No cached prices and --offline given.")
    else:
        prices = _provider(args.data_dir).get_prices(
            tickers, date(2007, 1, 1), date.today())
    data = prepare(prices, cost_model=_cost_model(args),
                   capital=args.capital)
    result = run_studies(data, seed)
    if args.study:
        result = {**result, "results": [r for r in result["results"]
                                         if r["study"] == args.study]}
    print(render_md(result))
    if not args.no_save and not args.study:
        save_results(result, args.config_dir / "moonshot-results.json")
        print("Saved config/moonshot-results.json "
              "(docs/MOONSHOT.md is the research review).")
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
            prices, benchmark, _secondary = _load_prices(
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
        description="Mean Reversion Buyer — matched-pair watchlist, dip scanner, "
                    "backtester (research/paper only).",
    )
    parser.add_argument("--config-dir", type=Path, default=default_config_dir())
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--costs-file", type=Path, default=None,
                        help="Cost model YAML (default: config/costs.yaml)")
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

    p = sub.add_parser("costs", help="View/update trade-cost assumptions")
    p.add_argument("--set", action="append", default=[],
                   help="field=value, repeatable; writes config/costs.yaml")
    p.add_argument("--effective-from", default=None,
                   help="YYYY-MM-DD for a --set schedule entry")
    p.add_argument("--version", default=None, help="New cost-model version")
    p.add_argument("--label", default="updated costs")
    p.set_defaults(func=cmd_costs)

    p = sub.add_parser("quality-screen",
                       help="Score quality-producer candidates (Phase 3)")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--lag-days", type=int, default=0,
                   help="Only use fundamentals visible this many days earlier")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_quality_screen)

    p = sub.add_parser("pairs-scan", help="Today's pair signals (Phase 3)")
    p.add_argument("--pair", default=None, help="Single pair subset, e.g. KO/PEP")
    p.add_argument("--date", default=None)
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_pairs_scan)

    for name, help_text in [
        ("pairs-backtest", "One pairs arm (local subset)"),
        ("pairs-compare", "Full pre-registered pairs workflow + report"),
    ]:
        p = sub.add_parser(name, help=help_text)
        if name == "pairs-backtest":
            p.add_argument("--arm", default="P-LO2",
                           choices=["A0", "A1", "P-LO1", "P-LO2", "P-MN1", "P-MN2"])
            p.add_argument("--pair", default=None,
                           help="Single pair subset, e.g. KO/PEP")
        else:
            p.add_argument("--arms", nargs="+",
                           default=["A0", "A1", "P-LO1", "P-LO2", "P-MN1", "P-MN2"])
        p.add_argument("--start", default="2010-01-01")
        p.add_argument("--end", default=str(date.today()))
        p.add_argument("--offline", action="store_true", help="Use cache only")
        p.add_argument("--no-save", action="store_true")
        p.set_defaults(func=cmd_pairs_backtest if name == "pairs-backtest"
                       else cmd_pairs_compare)


    p = sub.add_parser("ticket", help="Trade ticket: volume + purchase cost + break-even")
    p.add_argument("pair", help="e.g. KO/PEP")
    p.add_argument("--capital", type=float, default=1000)
    p.add_argument("--weight", type=float, default=0.10)
    p.add_argument("--shares", type=float, default=None)
    p.add_argument("--price", type=float, default=None)
    p.add_argument("--cost-mult", type=float, default=1.0)
    p.add_argument("--hold-days", type=int, default=10)
    p.set_defaults(func=cmd_ticket)

    watchlist = sub.add_parser(
        "watchlist", help="Master watchlist of matched pairs (main page)")
    watch_sub = watchlist.add_subparsers(dest="watchlist_command", required=True)
    p = watch_sub.add_parser("scan", help="Check ALL watched pairs for opportunities")
    p.add_argument("--date", default=None)
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.set_defaults(func=cmd_watchlist_scan)
    p = watch_sub.add_parser("list", help="List watched pairs")
    p.add_argument("--status", default="tracked",
                   choices=["tracked", "explore", "all"])
    p.set_defaults(func=cmd_watchlist_list)
    for name, func, help_text in [
        ("promote", cmd_watchlist_promote, "Track a candidate on the main page"),
        ("demote", cmd_watchlist_demote, "Move a tracked pair back to Explore"),
    ]:
        p = watch_sub.add_parser(name, help=help_text)
        p.add_argument("pair", help="e.g. KO/PEP")
        p.set_defaults(func=func)
    p = watch_sub.add_parser("add", help="Add a pair to the watchlist")
    p.add_argument("ticker_a")
    p.add_argument("ticker_b")
    p.add_argument("--group", required=True)
    p.add_argument("--source", default="manual",
                   choices=["manual", "discovery", "preregistered"])
    p.add_argument("--exploratory-until", default=None)
    p.set_defaults(func=cmd_watchlist_add)

    p = sub.add_parser(
        "discover", aliases=["pairs-discover"],
        help="EXPLORATORY scan for new matched pairs to add to the watchlist")
    p.add_argument("--demo", action="store_true", help="Synthetic labelled data, offline")
    p.add_argument("--include-watch", action="store_true",
                   help="Also consider quality-screen watch names (labelled)")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD formation end")
    p.add_argument("--offline", action="store_true", help="Use price cache only")
    p.add_argument("--no-save", action="store_true",
                   help="Do not write artifacts or the trial-ledger entry")
    p.set_defaults(func=cmd_discover)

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
        "search",
        help="Recursive search: can a config beat S&P 500 by +5pp/yr OOS?")
    p.add_argument("--rounds", type=int, default=4,
                   help="Coordinate-descent rounds per start")
    p.add_argument("--capital", type=float, default=1000,
                   help="Capital for ticket example / fixed commissions")
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser(
        "momentum-search",
        help="Trend/momentum sleeve search vs +5pp/yr hurdle OOS")
    p.add_argument("--rounds", type=int, default=4,
                   help="Coordinate-descent rounds per start")
    p.add_argument("--capital", type=float, default=1000,
                   help="Capital for ticket example / fixed commissions")
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_momentum_search)


    p = sub.add_parser(
        "moonshot",
        help="Moonshot studies: beat S&P 500 by +10pp/yr? (fixed rules)")
    p.add_argument("--study", default=None,
                   help="lev_trend|hfea|crypto|conc_momentum|short_vol|"
                        "vol_target")
    p.add_argument("--capital", type=float, default=1000)
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_moonshot)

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
        return int(args.func(args) or 0)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
