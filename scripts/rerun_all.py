"""One-command full re-run of every quant-MR study + site snapshot.

This is the single entry point the "Rerun studies" GitHub Actions
workflow calls (see docs/RERUN.md and
docs/rerun-studies.workflow.yaml, which Logan pastes into
.github/workflows/rerun-studies.yaml — Muse cannot push workflow
files). It also runs locally:

    python scripts/rerun_all.py              # full: everything
    python scripts/rerun_all.py --quick      # watchlist+moonshot+site
    python scripts/rerun_all.py --skip-download --quick
    python scripts/rerun_all.py --out results

What it does, in order, reusing the existing engine/CLI (no duplicate
math, same rules/thresholds, no retuning — a data refresh only):

1. Download/refresh every ticker any study needs (pairs, watchlist,
   explore/published pools, quality producers, discovery universe,
   seed universes, moonshot/sector ETFs, benchmarks) into the
   gitignored data/cache/, plus best-effort fundamentals/earnings.
   Fails loudly if the download fails or key tickers are missing or
   stale — it never publishes stale/demo data as new.
2. Watchlist scan (all tracked pairs; opportunities for the summary).
3. Full only: pairs-compare, hurdle search, momentum-search — each via
   the existing CLI, which writes config/*-results.json and
   docs/SEARCH.md / docs/MOMENTUM.md; this script stamps the re-run
   date/data-as-of line into those docs.
4. Moonshot studies via the existing CLI (config/moonshot-results.json),
   then regenerates the marked results block in docs/MOONSHOT.md and
   the marked verdict block in README.md from the results JSONs.
   (Those two were hand-edited in the 2026-12-29 re-run; now automated.)
5. Builds the full site snapshot into --out (default results/):
   index.html + snapshot.json + .nojekyll, same generator publishing
   uses.
6. Writes a summary (data as-of, opportunities, moonshot gates,
   verdicts) to stdout, <out>/rerun-summary.md (NOT published — the
   workflow only pushes the 3 site files to gh-pages), and appends it
   to $GITHUB_STEP_SUMMARY when running in Actions.

Files a re-run may change on main (the workflow commits exactly
these, only if they differ): COMMIT_FILES below. data/ and results/
are gitignored and never committed to main.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Exactly the files the workflow may commit back to main. Keep in sync
# with docs/rerun-studies.workflow.yaml (a test pins this).
COMMIT_FILES = [
    "config/search-results.json",
    "config/momentum-results.json",
    "config/moonshot-results.json",
    "docs/SEARCH.md",
    "docs/MOMENTUM.md",
    "docs/MOONSHOT.md",
    "README.md",
]

# Tickers that must be present and fresh or the whole run aborts:
# benchmark, moonshot gates, T-bill fallback.
REQUIRED_FRESH = ["SPY", "QQQ", "BIL", "TQQQ", "BTC-USD"]
MAX_STALE_DAYS = 10  # calendar days; covers long holiday weekends
DOWNLOAD_START = date(2007, 1, 1)  # matches search/momentum/moonshot CLI


class RerunError(RuntimeError):
    """Abort the re-run; nothing is published."""


# ---------------------------------------------------------------------------
# Ticker collection
# ---------------------------------------------------------------------------

def collect_tickers(config_dir: Path) -> list[str]:
    """Every ticker any study needs, from config only (deterministic).

    Deliberately NOT "whatever is in the cache": in CI the cache starts
    empty, so the momentum search's broad universe must be defined by
    config, or local and CI runs would study different universes.
    """
    import pandas as pd

    from dipbuyer.momentum import SECTOR_ETFS as MOM_SECTORS
    from dipbuyer.moonshot import SECTOR_ETFS as MOON_SECTORS
    from dipbuyer.moonshot import TICKERS as MOON_TICKERS

    tickers: set[str] = {"SPY", "XLP", "QQQ", "BIL", "SHY"}
    tickers |= set(MOON_TICKERS) | set(MOON_SECTORS) | set(MOM_SECTORS)
    pair_files = ["watchlist.csv", "candidate-pairs.csv",
                  "published-pairs.csv", "pairs.csv",
                  "preregistered-pairs.csv"]
    for fname in pair_files:
        path = config_dir / fname
        if path.exists():
            frame = pd.read_csv(path, dtype=str)
            tickers |= set(frame["ticker_a"].dropna())
            tickers |= set(frame["ticker_b"].dropna())
    single_files = ["quality-producers.csv", "discovery-universe.csv",
                    "universes/sp500.csv", "universes/nasdaq100.csv",
                    "universes/tsx.csv"]
    for fname in single_files:
        path = config_dir / fname
        if path.exists():
            frame = pd.read_csv(path, dtype=str)
            tickers |= set(frame["ticker"].dropna())
    return sorted(t.strip() for t in tickers if t and str(t).strip())


# ---------------------------------------------------------------------------
# Marked-block doc updates (automates the Dec 29 hand edits)
# ---------------------------------------------------------------------------

def replace_marked_block(text: str, name: str, block: str) -> str:
    """Replace text between <!-- rerun:NAME:start/end --> markers."""
    pattern = re.compile(
        rf"(<!-- rerun:{re.escape(name)}:start -->\n).*?"
        rf"(\n<!-- rerun:{re.escape(name)}:end -->)",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise RerunError(
            f"markers <!-- rerun:{name}:start/end --> not found; "
            "refusing to guess where generated numbers belong")
    return pattern.sub(lambda m: m.group(1) + block.rstrip("\n") + m.group(2),
                       text, count=1)


def stamp_rerun_line(md: str, *, run_date: date, data_as_of: str) -> str:
    """Insert/replace the re-run stamp under the hurdle line of a doc
    the search/momentum CLI just regenerated wholesale."""
    stamp = (f"Re-run {run_date.isoformat()} with refreshed data "
             f"(closes through {data_as_of}); same rules/thresholds, "
             "no retuning. Generated by scripts/rerun_all.py — "
             "see docs/RERUN.md.")
    lines = md.splitlines()
    lines = [ln for ln in lines if not ln.startswith("Re-run ")]
    for i, ln in enumerate(lines):
        if ln.startswith("Hurdle:"):
            lines.insert(i + 1, stamp)
            return "\n".join(lines) + "\n"
    raise RerunError("no 'Hurdle:' line found to stamp re-run date under")


def _moonshot_row(result: dict[str, Any], name_contains: str) -> dict | None:
    for row in result["results"]:
        if name_contains in row["name"]:
            return row
    return None


def _gate_text(row: dict | None) -> str:
    if row is None:
        return "unknown"
    ticket = row.get("ticket") or []
    if ticket and all(t["ticker"] == "BIL" for t in ticket):
        shares = sum(t["shares"] for t in ticket)
        return f"OFF — in BIL (ticket: {shares:.3f} sh BIL = $1,000)"
    held = ", ".join(f"{t['shares']:.3f} sh {t['ticker']}" for t in ticket)
    return f"ON — holding {held}"


def moonshot_block(result: dict[str, Any], *, run_date: date,
                   data_as_of: str) -> str:
    """Generated 'Our studies' table + verdict for docs/MOONSHOT.md."""
    lines = [
        "## Our studies (fixed rules, "
        f"{result['variants_logged']} variants logged)",
        "",
        f"Bar +{result['bar_pp']:g}pp excess CAGR/yr vs SPY total "
        "return. Folds train 2010-19 / validate 2020-22 / test "
        "2023-latest (test seen in earlier searches). Costs on "
        "turnover. Start dates vary by fund inception (labelled in "
        f"app). Re-run {run_date.isoformat()}, data through "
        f"{data_as_of}; generated by scripts/rerun_all.py.",
        "",
        "| Study | Variant | Train pp | Validate pp | TEST pp | CAGR "
        "| Max DD | Worst yr | Sharpe | $1k→ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["results"]:
        m = r["metrics"]
        lines.append(
            f"| {r['study']} | {r['name']} "
            f"| {m['train']['excess_pp']:+.1f} "
            f"| {m['validate']['excess_pp']:+.1f} "
            f"| {m['test']['excess_pp']:+.1f} "
            f"| {m['full']['cagr']:.1%} | {m['full']['max_dd']:.0%} "
            f"| {(m['full']['worst_year'] or 0):.0%} "
            f"| {m['full']['sharpe']:.2f} "
            f"| ${m['full']['growth_1000']:,.0f} |")
    clears = [r for r in result["results"]
              if r["clears_10pp_test"]
              and "control" not in r["name"]
              and "HINDSIGHT" not in r["name"]]
    tqqq = _moonshot_row(result, "TQQQ trend200")
    btc = _moonshot_row(result, "BTC 200DMA")
    # "BTC 200DMA" also matches the vol-cap variant; take the plain one.
    for r in result["results"]:
        if r["name"] == "BTC 200DMA":
            btc = r
    lines += ["", "## Verdict", ""]
    if clears:
        names = ", ".join(
            f"{r['name']} ({r['metrics']['test']['excess_pp']:+.1f}pp, "
            f"maxDD {r['metrics']['full']['max_dd']:.0%})" for r in clears)
        lines.append(f"- **Clear +10pp on test:** {names}. Buy-hold and "
                     "hindsight-universe controls that clear are ruin/"
                     "selection artefacts, not strategies.")
    else:
        lines.append("- **Nothing clears +10pp on test** this run "
                     "(excluding buy-hold/hindsight controls).")
    if btc is not None and not btc["clears_10pp_test"]:
        lines.append(
            f"- BTC 200DMA is at {btc['metrics']['test']['excess_pp']:+.1f}pp "
            f"on test (maxDD {btc['metrics']['full']['max_dd']:.0%}) — "
            "under the +10pp bar.")
    lines += [
        "- **Fail (as before):** HFEA (2022 regime break), short vol "
        "(-95% maxDD), vol-target leverage, honest concentrated "
        "momentum, PEAD (no surprise data). See table.",
        f"- **Current signal ({run_date.isoformat()} re-run, data "
        f"through {data_as_of}):** TQQQ trend200 gate "
        f"{_gate_text(tqqq)}; BTC 200DMA gate {_gate_text(btc)}.",
        "- None of this is adoption evidence: one bull-market era, "
        "test fold previously seen, survivorship in stock universes. "
        "Research only (Logan's Dec 23 decision); size any real "
        "version so a -60% drawdown is survivable.",
    ]
    return "\n".join(lines)


def readme_verdict_block(search: dict | None, momentum: dict | None,
                         moonshot: dict, *, run_date: date,
                         data_as_of: str) -> str:
    """Generated verdict paragraphs for README.md."""
    lines = []
    if momentum is not None:
        best = momentum["finalists"][0] if momentum["finalists"] else None
        test_pp = best["test"]["excess_pp"] if best else float("nan")
        lines += [
            "Momentum sleeve verdict ([docs/MOMENTUM.md](docs/MOMENTUM.md)): "
            "finalists clear +5pp mechanically only in hindsight stock "
            "universes (today's winners; random-pick placebo also beats "
            f"SPY there; best finalist test {test_pp:+.1f}pp). On the "
            "clean sector-ETF universe the best trial is below hurdle "
            "on validate. Not adoption evidence; paper/forward-test only.",
            "",
        ]
    if search is not None:
        best_test = max((r["test"]["excess_pp"]
                         for r in search["finalists"]), default=float("nan"))
        verdict = ("a finalist clears +5pp on validate AND test — "
                   "paper-trade first" if search["verdict_clears"] else
                   f"no config clears +5pp on validate AND the locked "
                   f"test (best test {best_test:+.1f}pp)")
        lines += [
            f"Hurdle-search verdict ([docs/SEARCH.md](docs/SEARCH.md)): "
            f"{verdict}.",
            "",
        ]
    tqqq = _moonshot_row(moonshot, "TQQQ trend200")
    btc = next((r for r in moonshot["results"] if r["name"] == "BTC 200DMA"),
               None)
    parts = []
    if tqqq is not None:
        parts.append(
            f"TQQQ trend test {tqqq['metrics']['test']['excess_pp']:+.1f}pp "
            f"({tqqq['metrics']['full']['max_dd']:.0%} worst drawdown), "
            f"gate {_gate_text(tqqq).split(' — ')[0].lower()}")
    if btc is not None:
        parts.append(
            f"BTC trend test {btc['metrics']['test']['excess_pp']:+.1f}pp "
            f"({btc['metrics']['full']['max_dd']:.0%} drawdown)")
    lines += [
        "Moonshot studies ([docs/MOONSHOT.md](docs/MOONSHOT.md)): six "
        "strategy families vs a +10pp/year bar — leveraged ETF trend, "
        "HFEA, crypto trend, concentrated momentum, short volatility, "
        "vol-target leverage — each with its own app tab "
        "(\"Moonshot: ...\"). " + "; ".join(parts) +
        "; HFEA/short-vol/vol-target fail. "
        "`dipbuyer moonshot [--study name]`. Paper only; size so -60% "
        "is survivable.",
        "",
        f"_Verdicts above regenerated {run_date.isoformat()} by "
        f"scripts/rerun_all.py (data through {data_as_of}); "
        "see docs/RERUN.md._",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# quant-MR re-run summary",
        "",
        f"- Mode: {summary['mode']}",
        f"- Run date: {summary['run_date']}",
        f"- Data as of: {summary['data_as_of']}",
        f"- Tickers refreshed: {summary.get('tickers', 'skipped download')}",
        "",
        "## Watchlist opportunities",
        "",
    ]
    opps = summary.get("opportunities") or []
    if opps:
        for opp in opps:
            lines.append(f"- **{opp['pair']}** — {opp['action']} "
                         f"(z={opp['z']:+.2f}); {opp['why']}")
    else:
        lines.append("- None today.")
    lines += ["", "## Verdicts", ""]
    for label, verdict in summary.get("verdicts", {}).items():
        lines.append(f"- {label}: {verdict}")
    lines += ["", "## Moonshot gates", ""]
    for label, gate in summary.get("gates", {}).items():
        lines.append(f"- {label}: {gate}")
    if summary.get("site"):
        lines += ["", f"Site snapshot: {summary['site']}"]
    lines += ["", "Paper/research only — not financial advice. "
              "Same rules, no retuning; see docs/RERUN.md."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Real steps (thin wrappers over existing CLI/engine)
# ---------------------------------------------------------------------------

def _cli(argv: list[str]) -> str:
    """Run the existing dipbuyer CLI in-process, echo + return stdout."""
    from dipbuyer.cli import main as cli_main

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(argv)
    out = buf.getvalue()
    print(out, end="")
    if rc != 0:
        raise RerunError(f"dipbuyer {' '.join(argv)} failed (rc={rc})")
    return out


def step_download(root: Path, config_dir: Path, data_dir: Path,
                  today: date) -> dict[str, Any]:
    from dipbuyer.cli import _provider
    from dipbuyer.data.cache import PriceCache

    tickers = collect_tickers(config_dir)
    provider = _provider(data_dir)
    print(f"Downloading/refreshing {len(tickers)} tickers "
          f"({DOWNLOAD_START}..{today}) ...")
    # Chunked so one bad symbol doesn't sink the whole refresh; a chunk
    # that returns nothing at all is a hard failure.
    for i in range(0, len(tickers), 40):
        chunk = tickers[i:i + 40]
        try:
            provider.get_prices(chunk, DOWNLOAD_START, today,
                                force_refresh=True)
        except Exception as exc:  # yfinance/network — fail loudly
            raise RerunError(
                f"download failed for chunk starting {chunk[0]}: {exc}. "
                "Nothing published; last good snapshot stays live."
            ) from exc
    cache = PriceCache(data_dir / "cache")
    prices = cache.load(tickers)
    if len(prices) == 0:
        raise RerunError("download produced no cached prices at all")
    have = set(prices["ticker"].unique())
    missing = [t for t in tickers if t not in have]
    if len(missing) > max(5, len(tickers) // 10):
        raise RerunError(
            f"{len(missing)}/{len(tickers)} tickers missing after "
            f"download (e.g. {missing[:10]}); refusing to publish "
            "on partial data")
    for ticker in REQUIRED_FRESH:
        rows = prices[prices["ticker"] == ticker]
        if len(rows) == 0:
            raise RerunError(f"required ticker {ticker} missing after "
                             "download; nothing published")
        last = rows["date"].max().date()
        if (today - last).days > MAX_STALE_DAYS:
            raise RerunError(
                f"{ticker} data stale: last close {last}, today "
                f"{today}; refusing to publish stale data as new")
    # Best-effort fundamentals/earnings (Phase 2): pairs labelling uses
    # them where present; absence is labelled, never fabricated.
    try:
        from dipbuyer.data.fundamentals import (
            fetch_earnings_yfinance,
            fetch_fundamentals_yfinance,
            save_earnings_csv,
            save_fundamentals_csv,
        )
        records, _ = fetch_fundamentals_yfinance(tickers)
        if records:
            save_fundamentals_csv(records, data_dir / "fundamentals.csv")
        earnings, _ = fetch_earnings_yfinance(tickers)
        if earnings:
            save_earnings_csv(earnings, data_dir / "earnings.csv")
        print(f"Fundamentals {len(records)}, earnings {len(earnings)} "
              "cached (best effort).")
    except Exception as exc:  # noqa: BLE001 - labelled downstream
        print(f"WARNING: fundamentals/earnings refresh failed ({exc}); "
              "continuing — affected results are labelled unknown/"
              "unfiltered, as before.")
    spy_last = prices[prices["ticker"] == "SPY"]["date"].max().date()
    return {"tickers": f"{len(have)}/{len(tickers)}"
            + (f" (missing: {', '.join(missing)})" if missing else ""),
            "data_as_of": spy_last.isoformat()}


def _data_as_of(data_dir: Path) -> str:
    from dipbuyer.data.cache import PriceCache

    prices = PriceCache(data_dir / "cache").load(["SPY"])
    if len(prices) == 0:
        raise RerunError("no cached SPY prices; run without "
                         "--skip-download first")
    return prices["date"].max().date().isoformat()


def step_watchlist(config_dir: Path, data_dir: Path,
                   today: date) -> list[dict[str, Any]]:
    import argparse as ap

    from dipbuyer.cli import (
        _cached_phase2_providers,
        _earnings_known,
        _load_pair_prices,
        _watchlist_entries,
    )
    from dipbuyer.pairs import load_pairs_config, pairs_scan
    from dipbuyer.watchlist import classify_watchlist

    args = ap.Namespace(config_dir=config_dir, data_dir=data_dir,
                        offline=True, pair=None)
    entries = [e for e in _watchlist_entries(args) if e.status == "tracked"]
    pairs = [e.to_pair_def() for e in entries]
    config = load_pairs_config(config_dir / "value-pairs.yaml")
    prices = _load_pair_prices(args, pairs, today - timedelta(days=800),
                               today)
    fundamentals, earnings = _cached_phase2_providers(data_dir)
    frame = classify_watchlist(pairs_scan(
        prices, pairs, config, as_of=today,
        fundamentals_provider=fundamentals,
        earnings_provider=earnings,
        earnings_known=_earnings_known(
            args, pairs, today - timedelta(days=800), today)), entries)
    opps = frame[frame["plain_status"] == "OPPORTUNITY"]
    print(f"Watchlist: {len(opps)} opportunities across "
          f"{len(frame)} tracked pairs.")
    return [{"pair": str(r["pair"]), "action": str(r["action"]),
             "why": str(r["why"]), "z": float(r["z"])}
            for _, r in opps.iterrows()]


def step_site(root: Path, config_dir: Path, data_dir: Path,
              out: Path) -> str:
    from dipbuyer.site import (
        ALL_SECTIONS,
        DEFAULT_COMPARE_VARIANTS,
        build_real_snapshot,
        write_site,
    )

    snapshot = build_real_snapshot(
        config_dir=config_dir, data_dir=data_dir, universe_name="sp500",
        variant_name="C",
        compare_variants=list(DEFAULT_COMPARE_VARIANTS),
        sections=ALL_SECTIONS, start=None, scan_date=None,
        source_commit=os.environ.get("GITHUB_SHA") or "local-rerun")
    if snapshot["provenance"]["mode"] != "real":
        raise RerunError("site snapshot is not real mode; refusing")
    written = write_site(snapshot, out)
    names = sorted(p.name for p in written)
    if names != [".nojekyll", "index.html", "snapshot.json"]:
        raise RerunError(f"site output must be exactly the 3 publish "
                         f"files, got {names}")
    prov = snapshot["provenance"]
    return (f"{out}/index.html (data as of {prov['data_as_of']}, "
            f"{prov['universe']} {prov['universe_size']} tickers)")


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) \
        if path.exists() else None


def update_docs(root: Path, config_dir: Path, *, run_date: date,
                data_as_of: str, full: bool) -> None:
    """Stamp SEARCH/MOMENTUM, regenerate MOONSHOT + README blocks."""
    if full:
        for name in ("SEARCH.md", "MOMENTUM.md"):
            path = root / "docs" / name
            path.write_text(stamp_rerun_line(
                path.read_text(encoding="utf-8"),
                run_date=run_date, data_as_of=data_as_of),
                encoding="utf-8")
    moonshot = _read_json(config_dir / "moonshot-results.json")
    if moonshot is None:
        raise RerunError("config/moonshot-results.json missing after "
                         "moonshot step")
    moon_path = root / "docs" / "MOONSHOT.md"
    moon_path.write_text(replace_marked_block(
        moon_path.read_text(encoding="utf-8"), "moonshot",
        moonshot_block(moonshot, run_date=run_date,
                       data_as_of=data_as_of)), encoding="utf-8")
    readme = root / "README.md"
    readme.write_text(replace_marked_block(
        readme.read_text(encoding="utf-8"), "verdicts",
        # Quick mode still regenerates from the last full run's JSONs
        # on disk, so it never deletes verdict paragraphs.
        readme_verdict_block(
            _read_json(config_dir / "search-results.json"),
            _read_json(config_dir / "momentum-results.json"),
            moonshot, run_date=run_date, data_as_of=data_as_of)),
        encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestration (steps injectable for tests)
# ---------------------------------------------------------------------------

def run_rerun(*, root: Path = ROOT, quick: bool = False,
              skip_download: bool = False, out: Path | None = None,
              today: date | None = None,
              steps: dict[str, Callable[..., Any]] | None = None,
              ) -> dict[str, Any]:
    today = today or date.today()
    out = out or (root / "results")
    config_dir, data_dir = root / "config", root / "data"
    steps = steps or {}
    summary: dict[str, Any] = {
        "mode": "quick (watchlist+moonshot+site)" if quick else "full",
        "run_date": today.isoformat(), "verdicts": {}, "gates": {},
    }
    # CLI doc paths (docs/SEARCH.md) are cwd-relative by design.
    previous = Path.cwd()
    os.chdir(root)
    try:
        if skip_download:
            summary["data_as_of"] = (steps.get("data_as_of")
                                     or (lambda: _data_as_of(data_dir)))()
        else:
            info = (steps.get("download") or (
                lambda: step_download(root, config_dir, data_dir,
                                      today)))()
            summary.update(info)
        summary["opportunities"] = (steps.get("watchlist") or (
            lambda: step_watchlist(config_dir, data_dir, today)))()
        if not quick:
            pairs_out = (steps.get("pairs") or (lambda: _cli(
                ["--config-dir", str(config_dir), "--data-dir",
                 str(data_dir), "pairs-compare", "--offline",
                 "--end", today.isoformat()])))()
            match = re.search(r"^Verdict: (.+)$", pairs_out or "",
                              re.MULTILINE)
            summary["verdicts"]["Pairs (Phase 3)"] = (
                match.group(1) if match else "see pairs report")
            (steps.get("search") or (lambda: _cli(
                ["--config-dir", str(config_dir), "--data-dir",
                 str(data_dir), "search", "--offline"])))()
            search = _read_json(config_dir / "search-results.json") or {}
            summary["verdicts"]["Hurdle search (+5pp)"] = (
                "clears — paper-trade first" if search.get("verdict_clears")
                else "no config clears +5pp on validate AND test")
            (steps.get("momentum") or (lambda: _cli(
                ["--config-dir", str(config_dir), "--data-dir",
                 str(data_dir), "momentum-search", "--offline"])))()
            momentum = _read_json(config_dir / "momentum-results.json") or {}
            summary["verdicts"]["Momentum search (+5pp)"] = (
                "clears mechanically in hindsight universe only — "
                "not adoption evidence"
                if momentum.get("verdict_clears")
                else "no config clears +5pp")
        (steps.get("moonshot") or (lambda: _cli(
            ["--config-dir", str(config_dir), "--data-dir",
             str(data_dir), "moonshot", "--offline"])))()
        moonshot = _read_json(config_dir / "moonshot-results.json") or {}
        summary["gates"]["TQQQ trend200"] = _gate_text(
            _moonshot_row(moonshot, "TQQQ trend200"))
        summary["gates"]["BTC 200DMA"] = _gate_text(next(
            (r for r in moonshot.get("results", [])
             if r["name"] == "BTC 200DMA"), None))
        clears = [r["name"] for r in moonshot.get("results", [])
                  if r["clears_10pp_test"] and "control" not in r["name"]
                  and "HINDSIGHT" not in r["name"]]
        summary["verdicts"]["Moonshot (+10pp)"] = (
            "clears: " + ", ".join(clears) if clears
            else "nothing clears +10pp (excl. controls)")
        (steps.get("docs") or (lambda: update_docs(
            root, config_dir, run_date=today,
            data_as_of=summary["data_as_of"], full=not quick)))()
        summary["site"] = (steps.get("site") or (
            lambda: step_site(root, config_dir, data_dir, out)))()
    finally:
        os.chdir(previous)
    text = format_summary(summary)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rerun-summary.md").write_text(text, encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    print(text)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-run all quant-MR studies + rebuild the site "
                    "snapshot (same rules, no retuning). See "
                    "docs/RERUN.md.")
    parser.add_argument("--quick", action="store_true",
                        help="watchlist + moonshot + site only "
                             "(skip pairs-compare/search/momentum)")
    parser.add_argument("--skip-download", action="store_true",
                        help="use the existing data/cache as-is")
    parser.add_argument("--out", type=Path, default=None,
                        help="site output folder (default: results/)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_rerun(quick=args.quick, skip_download=args.skip_download,
                  out=args.out)
    except RerunError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
