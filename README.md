# dipbuyer — buy the dip, sell the bounce

## What is this?

A small Python program that scans groups of stocks (S&P 500, Nasdaq-100,
TSX) looking for one specific pattern, ranks what it finds, and lets you
test — on historical data — whether acting on that pattern would have
worked. It's built for a group of friends to share strategies, learn how
quantitative signals work, paper-trade, and compare strategy variants
against each other with honest numbers.

It is **research / paper-trading only**: no broker connection, no live
trading, no AI agents making decisions, and not financial advice. Every
signal is a deterministic rule you can read in the source code.

## Mean reversion, in plain English

Stock prices wiggle around a trend. Sometimes a good stock drops sharply
for a few days — panic selling, a big fund rebalancing, a scary headline
that turns out to be nothing. **Mean reversion** is the bet that a price
stretched unusually far below its recent average tends to snap back toward
that average, the way a stretched elastic band pulls back.

"Dip-buying" here means something precise, not just "it went down":

1. **The stock is in a long-term uptrend** (price above its 200-day average)
   and was a winner over the last ~6 months. Good stock, bad week.
2. **It just dropped hard for 2–3 days** (RSI(2) below 10, price 1.5+
   standard deviations below its 20-day average). That's the stretch.
3. **We buy the panic and sell the bounce** — exit when price recovers
   above its 5-day average, or after 5 trading days at most. Short holds.

The opposite of a good dip is a **falling knife**: a stock dropping because
its business is actually deteriorating. Most of the extra signals in this
project exist to tell the two apart — trend and momentum filters,
capitulation clues (volume spikes, weak closes), position sizing by
volatility (ATR), and halving exposure when the whole market is in a
downtrend. See [docs/STRATEGY.md](docs/STRATEGY.md) for the full rules and
the A–F variants we compare.

## How the pieces fit together

```
download prices ──► compute signals ──► rank candidates ──► size positions
   (yfinance,        (RSI, z-score,      (percentile score,   (ATR-based,
    CSV cache)        trend, momentum…)   sector cap)         regime dial)
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
  scan (today's candidates + plain-English reasons)
  backtest (replay history: signal at close, fill next open, costs included)
  compare (variants A–F side by side)   dashboard (Streamlit, local)
        │
        ▼
  SQLite: immutable signal snapshots + saved runs (never rewritten)
```

- `src/dipbuyer/` — the engine (indicators, signals, scoring, portfolio,
  backtester, metrics), with a thin CLI and Streamlit app on top. The core
  has no UI dependencies, so you can experiment in notebooks/scripts.
- `config/variants.yaml` — strategy variants A–F as editable rules.
- `config/universes/` — index constituent lists (small **seed** lists;
  refresh before real use, see below).
- `tests/` — synthetic-data tests, no network. `notebooks/` — experiments.
- `data/` — downloaded prices, database, reports. Gitignored, never commit.

## Quickstart

```bash
git clone https://github.com/lrpalmer27/quant-MR.git
cd quant-MR
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e .                  # or: pip install -r requirements.txt

dipbuyer download-data --universe sp500     # cache ~10y of prices
dipbuyer scan --universe sp500              # today's ranked dip candidates
dipbuyer backtest --variant C --universe sp500 --start 2015-01-01
dipbuyer compare --variants A B C D E F --universe sp500
streamlit run src/dipbuyer/app.py           # local dashboard
```

That's the whole loop: download once, then scan/backtest/compare offline
from the cache. Details and caveats below — please read the limitations
before believing any backtest number.

---

## Setup in detail

Requires Python 3.11+ (developed on 3.12). Works on Windows and
macOS/Linux. `uv` also works (`uv pip install -e .`), but plain pip is the
supported path.

**Windows (PowerShell):**

```powershell
git clone https://github.com/lrpalmer27/quant-MR.git
cd quant-MR
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

**macOS / Linux:**

```bash
git clone https://github.com/lrpalmer27/quant-MR.git
cd quant-MR
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Dependency options, all kept in sync:

- `pip install -e .` — recommended; installs the `dipbuyer` command.
- `pip install -r requirements.txt` — same runtime deps, no package install
  (run the CLI as `python -m dipbuyer.cli` with `src/` on `PYTHONPATH`).
- `pip install -e ".[dev]"` or `pip install -r requirements-dev.txt` —
  adds pytest + ruff.
- `pip install -e ".[research]"` — optional vectorbt + QuantStats for
  experiments. Note vectorbt's Commons Clause licence; it is deliberately
  not a core dependency.

## Usage

```bash
# Download + cache prices (universe + benchmark). Universes: sp500,
# nasdaq100, us (both, deduplicated), tsx. Benchmarks: SPY / QQQ / XIC.TO.
dipbuyer download-data --universe sp500 --years 10
dipbuyer download-data --universe tsx

# Rank today's candidates (variant C is the default v1). Saves an
# immutable snapshot to data/dipbuyer.db unless --no-save.
dipbuyer scan --universe sp500 --variant C
dipbuyer scan --universe tsx --date 2026-12-22 --offline   # cache only

# Backtest one variant vs buy-and-hold benchmark, with costs.
dipbuyer backtest --variant C --universe sp500 --start 2015-01-01 --end 2025-12-31
dipbuyer backtest --variant C --universe sp500 --split-date 2021-01-01  # in/out of sample

# Compare variants side by side.
dipbuyer compare --variants A B C D E F --universe sp500

# Dashboard (Scanner / Backtest / Variants / Learn pages).
streamlit run src/dipbuyer/app.py

# Tests + lint (synthetic data only, no network).
pytest
ruff check .
```

Global options `--config-dir` and `--data-dir` go before the subcommand.

### Refreshing universe lists

The CSVs in `config/universes/` are **small seed lists** (~20–30 names),
not full index constituents — enough to run everything end-to-end, not
enough for meaningful backtests. To get fuller S&P 500 / Nasdaq-100 lists:

```bash
python scripts/refresh_universes.py   # best effort from Wikipedia; fails gracefully
```

TSX constituents have no stable free table; edit `config/universes/tsx.csv`
by hand. Columns: `ticker,name,sector,exchange,currency,as_of`. The
`as_of` date matters: point-in-time constituent lists are a Phase 2 item.

## Adding a signal or variant

- **New variant:** copy a block in `config/variants.yaml`, change the
  rules, run `dipbuyer compare`. Unknown keys are rejected loudly.
- **New indicator:** add a pure function to `src/dipbuyer/indicators.py`,
  wire it into `compute_indicator_frame` in `signals.py`, use it in
  `strategy.py`/`scoring.py`, and add a known-value test. Keep it causal
  (row t may only use data up to t).
- **New data provider:** implement the `PriceProvider` protocol in
  `src/dipbuyer/data/provider.py` (long-format OHLCV contract) and pass it
  to `CachedProvider`. Fundamentals/earnings providers are Phase 2 stubs
  that honestly return "unknown" today.

## Limitations — read before trusting numbers

- **Survivorship bias.** Backtests use *today's* index constituents.
  Companies that failed or were delisted are missing, which flatters
  results. The CLI prints this warning on every backtest. Use results to
  compare variants against each other, not as expected returns.
- **Seed universes.** Until you refresh them, scans/backtests cover only
  the seed names.
- **yfinance is unofficial.** Yahoo may rate-limit, change formats, or
  return gaps. Downloads are cached to CSV; scans/backtests then run
  offline and reproducibly. Adjusted prices drive indicators/returns;
  raw prices drive fill simulation.
- **Costs are modeled, taxes are not.** Default 5 bps slippage/spread per
  side, 0 commission, fractional shares, fills at next open. Short holds
  mean real spreads and taxes matter more than the model suggests.
- **No fundamentals or earnings data yet** (Phase 2). The quality filter
  and earnings veto exist as config flags but stay off; the scanner flags
  "earnings date unknown" rather than guessing. News-driven drops are
  information, not overreaction — check candidates manually.
- **Overfitting risk.** Variants A–F are a handful of sensible rule sets,
  not a parameter sweep. If you sweep, use `--split-date` out-of-sample
  checks and forward paper-trading before believing anything.
- **Paper only.** Nothing here places trades or gives financial advice.

## Reference projects

Design references only — no code copied, licences respected:
[vectorbt](https://github.com/polakowo/vectorbt) (vectorized sweeps;
optional extra), [backtesting.py](https://github.com/kernc/backtesting.py)
(readable event-driven structure, next-bar fills),
[backtrader](https://github.com/mementum/backtrader),
[je-suis-tm/quant-trading](https://github.com/je-suis-tm/quant-trading)
(RSI/Bollinger worked examples),
[Microsoft Qlib](https://github.com/microsoft/qlib) (cross-sectional
ranking, Rank IC), [OpenBB](https://github.com/OpenBB-finance/OpenBB)
(data-provider abstraction), [QuantStats](https://github.com/ranaroussi/quantstats)
(tear-sheet metrics), [yfinance](https://github.com/ranaroussi/yfinance)
(Phase 1 data), [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic)
(indicator formulas). The only idea borrowed from LLM-agent projects
(TradingAgents, ai-hedge-fund) is the signal format: direction + score +
human-readable reasoning. The engine itself is deterministic and non-agentic.

## Roadmap

See [docs/PLAN.md](docs/PLAN.md): Phase 2 fundamentals/earnings +
point-in-time constituents, Phase 3 per-friend paper-trade leaderboard,
Phase 4 scheduled scans/alerts, Phase 5 research extras.
