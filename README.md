# Mean Reversion Buyer — buy the dip, sell the bounce

*(Formerly "Dip Buyer"; the code package and CLI are still called `dipbuyer`.)*

## What is this?

A small Python program that scans groups of stocks (S&P 500, Nasdaq-100,
TSX) looking for one specific pattern, ranks what it finds, and lets you
test — on historical data — whether acting on that pattern would have
worked. It's built for a group of friends to share strategies, learn how
quantitative signals work, paper-trade, and compare strategy variants
against each other with honest numbers.

Display name: **Mean Reversion Buyer**. Repo is `quant-MR`; package and
CLI command remain `dipbuyer`.

It is **research / paper-trading only**: no broker connection, no live
trading, no AI agents making decisions, and not financial advice. Every
signal is a deterministic rule you can read in the source code.

## What stocks are watched? Matched pairs (the main page)

The app's centre is a **master watchlist of matched pairs**: two similar
quality companies (same business driver) whose relative price should not
drift too far apart. Every watched pair is checked on every scan — not
one pair at a time. When one leg gets unusually cheap vs the other
(qualified pair + fresh cross past 2σ), it is flagged:

> **OPPORTUNITY: buy KO (laggard) / sell PEP (leader)** — KO is 2.3σ
> cheap vs PEP.

The watchlist lives in `config/watchlist.csv` (tracked, edit it freely),
seeded with the 30 pre-registered pairs plus 12 published-research
pairs pre-tracked (42 tracked; 33 more published pairs sit in the
Explore pool, `config/candidate-pairs.csv` — see
[docs/PUBLISHED_PAIRS.md](docs/PUBLISHED_PAIRS.md)):

- **Beverages:** KO/PEP, KO/KDP
- **Household/personal:** PG/CL, PG/KMB, CL/CHD
- **Packaged food:** GIS/MDLZ
- **Snacks/confectionery:** HSY/MDLZ
- **Tobacco/nicotine:** MO/PM
- **Discount retail:** WMT/COST, WMT/TGT
- **Dollar retail:** DG/DLTR
- **Grocery:** KR/ACI
- **Canadian grocery:** L.TO/MRU.TO
- **Home improvement:** HD/LOW
- **Auto parts retail:** AZO/ORLY
- **Fast food franchisors:** MCD/YUM, DPZ/YUM
- **Waste:** WM/RSG
- **Rails:** UNP/CSX
- **Canadian rails:** CP.TO/CNR.TO
- **Payments tolls:** V/MA
- **Insurance brokers:** MRSH/AON
- **P&C insurance:** PGR/TRV
- **Pharma value:** ABBV/PFE
- **Medtech:** SYK/ZBH
- **Industrial distribution:** FAST/GWW
- **Paint/coatings:** SHW/PPG
- **Canadian banks:** RY.TO/TD.TO
- **Pipelines:** ENB.TO/TRP.TO
- **Utilities:** FTS.TO/EMA.TO

**Watchlist vs Explore.** The **Watchlist** page (main page) checks the
pairs you actively follow. **Find new pairs** scans quality-screen pass
companies within the same grouping for new candidate pairs; add one and
it joins the watchlist, marked exploratory until its confirmation date
(it must re-qualify on later, untouched data). CLI equivalents:
`dipbuyer watchlist scan|list|add|promote|demote` and
`dipbuyer discover`. Moving pairs is one click in the local app
(**＋ Track on main page** on Find new pairs, **Move back to Explore**
on the Watchlist, bulk-select supported, undo for the last move);
moves persist immediately to `config/watchlist.csv` (`status` column:
`tracked`/`explore`) so you can commit your choices. Research
candidates can also be dropped into `config/candidate-pairs.csv`
(same columns) and appear in the Explore pool with no code change.

Every opportunity carries a **trade ticket**: "BUY 142 shares of KO
@ ~$63.10 = $8,960 + $6.20 costs. Needs +0.14% to break even" — with
toggles for capital, position size, shares, and purchase-cost
multiplier, plus a sensitivity table (costs x2/x3, volume 1/2/1/4)
so you can see how much worse the deal gets.

Paper/research signals only: the pairs sleeve is **shelved for real
money** after the Phase 3 backtest verdict (below); monitoring and
paper-tracking continue. Performance is always shown vs the **S&P 500**.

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
downtrend. Phase 2 added three more guardrails:

- **Quality filter (variant G)** — is the business actually healthy?
  Profitable, not drowning in debt, generating free cash flow. A dip in a
  deteriorating business is a falling knife, not a bargain.
- **Earnings veto (variant H)** — no buying within 5 days of an earnings
  report, and open positions exit before the report. A drop into earnings
  is a coin flip on news, not a panic to fade.
- **Point-in-time constituents** — backtests only buy tickers that were
  actually index members on that date (when the constituent file carries
  effective dates), so removed/failed companies stop silently vanishing
  from history.

See [docs/STRATEGY.md](docs/STRATEGY.md) for the full rules and the
variants we compare.

## Benchmark and costs

- **Benchmark = S&P 500 total return** everywhere (SPY adjusted-close
  proxy, labelled as such; `^SP500TR` if supplied). Reports show strategy
  vs S&P 500 equity, relative/excess curve, alpha/beta/information ratio
  vs S&P 500, and relative drawdown. QQQ (Nasdaq), XIC.TO (TSX), and XLP
  (pairs) are secondary context only, never the headline.
- **Costs live in `config/costs.yaml`**, versioned and effective-dated:
  commission ($/trade, $/share, bps), spread/slippage bps per leg/side,
  borrow bps/year, FX bps. When broker/spread/borrow/FX changes, add a
  schedule entry — no code change:

```bash
dipbuyer costs
dipbuyer costs --set spread_slippage_bps_per_leg_side=7 \
  --set borrow_bps_per_year=75 --effective-from 2027-01-01
```

  Backtests apply the entry effective on each trade date (earliest entry
  before its start, labelled in code/results). Every run/snapshot records
  cost-model version + hash. Reports quantify cost drag: total $, bps of
  capital, average $/trade, % of gross profit consumed, gross-vs-net
  average trade and Sharpe, plus current-vs-stress sensitivity. Viewer
  cost edits are session-only unless you persist them in the config/CLI.
  Shipped defaults reproduce the pre-registered pairs primary exactly:
  5 bps/leg/side, 50 bps/year borrow, no commission/FX. Stress is
  10 bps + 200 bps borrow and is sensitivity, not adoption evidence.

## Hurdle search — can we beat the S&P 500 by 5%?

Adoption hurdle (`config/hurdle.yaml`): **excess CAGR >= +5pp/year vs
S&P 500 total return, after costs, out-of-sample**, vs do-nothing
(100% SPY). `dipbuyer search` recursively refines picks and buy/sell
levels (pair sets, entry/exit/break z, time stop, gates, sizing,
SPY-core overlay vs plain vs neutral, dip thresholds, regime) by
coordinate descent. Selection uses train 2010-2019 + validate
2020-2022 only; the 2023-latest test fold stays locked until <=5
finalists are chosen. Every trial is logged. Method, results table,
and verdict: [docs/SEARCH.md](docs/SEARCH.md); app page
"Can we beat the S&P by 5%?".

```bash
dipbuyer search --rounds 4 --offline
dipbuyer momentum-search --rounds 4 --offline  # trend/momentum sleeve
```

<!-- rerun:verdicts:start -->
Momentum sleeve verdict ([docs/MOMENTUM.md](docs/MOMENTUM.md)): finalists clear +5pp mechanically only in hindsight stock universes (today's winners; random-pick placebo also beats SPY there; best finalist test +23.0pp). On the clean sector-ETF universe the best trial is below hurdle on validate. Not adoption evidence; paper/forward-test only.

Hurdle-search verdict ([docs/SEARCH.md](docs/SEARCH.md)): no config clears +5pp on validate AND the locked test (best test -8.5pp).

Moonshot studies ([docs/MOONSHOT.md](docs/MOONSHOT.md)): six strategy families vs a +10pp/year bar — leveraged ETF trend, HFEA, crypto trend, concentrated momentum, short volatility, vol-target leverage — each with its own app tab ("Moonshot: ..."). TQQQ trend test +17.5pp (-56% worst drawdown), gate off; BTC trend test +9.9pp (-64% drawdown); HFEA/short-vol/vol-target fail. `dipbuyer moonshot [--study name]`. Paper only; size so -60% is survivable.

_Verdicts above regenerated 2026-12-30 by scripts/rerun_all.py (data through 2026-12-28); see docs/RERUN.md._
<!-- rerun:verdicts:end -->

## How the pieces fit together

```
download data ────► compute signals ──► rank candidates ──► size positions
 (prices + funda-    (RSI, z-score,      (percentile score,   (ATR-based,
  mentals/earnings,   trend, momentum,    sector cap)         regime dial)
  CSV caches)         quality, earnings)
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
  scan (today's candidates + plain-English reasons)
  backtest (replay history: signal at close, fill next open, costs included)
  compare (variants A–H side by side)   dashboard (Streamlit, local)
  signals (journal buy/sell signals; score what price did afterwards)
        │
        ▼
  SQLite: immutable signal snapshots + saved runs (never rewritten)
  JSONL: append-only signal journal (live-forward vs backtest, separate)
```

- `src/dipbuyer/` — the engine (indicators, signals, scoring, portfolio,
  backtester, metrics), with a thin CLI and Streamlit app on top. The core
  has no UI dependencies, so you can experiment in notebooks/scripts.
- `config/variants.yaml` — strategy variants A–H (+GH) as editable rules.
- `config/costs.yaml` — versioned, effective-dated trade-cost model.
- `config/universes/` — index constituent lists (small **seed** lists;
  refresh before real use, see below).
- `tests/` — synthetic-data tests, no network. `notebooks/` — experiments.
- `data/` — downloaded prices, database, reports. Gitignored, never commit.
- `results/` — frozen viewer snapshot for phone review (`scripts/build_site.py`).
  Gitignored local output; the published copy lives on `gh-pages`, never on main.

## Quickstart

```bash
git clone https://github.com/lrpalmer27/quant-MR.git
cd quant-MR
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e .                  # or: pip install -r requirements.txt

dipbuyer download-data --universe sp500     # cache ~10y of prices +
                                            # fundamentals + earnings dates
dipbuyer scan --universe sp500              # today's ranked dip candidates
dipbuyer backtest --variant C --universe sp500 --start 2015-01-01
dipbuyer compare --variants A B C D E F G H --universe sp500
streamlit run src/dipbuyer/app.py           # visual viewer (DEMO mode first)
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
# Download + cache prices. Universes: sp500, nasdaq100, us, tsx.
# Headline benchmark always S&P 500/SPY; QQQ/XIC.TO secondary only.
dipbuyer download-data --universe sp500 --years 10
dipbuyer download-data --universe tsx

# Rank today's candidates (variant C is the default v1). Saves an
# immutable snapshot to data/dipbuyer.db unless --no-save.
dipbuyer scan --universe sp500 --variant C
dipbuyer scan --universe tsx --date 2026-12-22 --offline   # cache only

# Backtest one variant vs S&P 500 buy-and-hold, after config/costs.yaml costs.
dipbuyer backtest --variant C --universe sp500 --start 2015-01-01 --end 2025-12-31
dipbuyer backtest --variant C --universe sp500 --split-date 2021-01-01  # in/out of sample

# Compare variants side by side. G = C + quality filter,
# H = C + earnings veto, GH = both. G/H read data/fundamentals.csv and
# data/earnings.csv (cached by download-data); scans/backtests never
# fetch them live, so runs stay reproducible offline.
dipbuyer compare --variants A B C D E F G H --universe sp500
dipbuyer scan --universe sp500 --variant GH

# Master watchlist: check ALL watched matched pairs for opportunities.
dipbuyer watchlist scan        # opportunities first, plain status per pair
dipbuyer ticket KO/PEP --capital 1000 --weight 0.10  # volume + cost + break-even
dipbuyer watchlist list
dipbuyer watchlist add WCN WM --group Waste --source discovery
# Find NEW candidate pairs (exploratory; add via watchlist add).
dipbuyer discover --demo       # synthetic, labelled
dipbuyer discover
dipbuyer costs                 # view cost assumptions (see Benchmark and costs)
# Signal tracking: journal buy/sell signals and score what price did
# afterwards (+1/3/5/10/20/60 trading days vs benchmark). Record after
# the close for a true forward test; backtest signals are journaled
# separately and never pooled with live ones. See docs/SIGNAL_TRACKING.md.
dipbuyer signals record-scan --universe sp500 --variant C
dipbuyer signals record-backtest --universe sp500 --variant C --start 2020-01-01
dipbuyer signals add --ticker AAPL --side sell --strategy friend-idea
dipbuyer signals report            # scorecard + open/pending signals
dipbuyer signals list --source live_forward

# Skeptic audit ("shoulder demon"): could this result be luck? Placebo
# test vs random eligible picks, honest HAC t-stat, parameter plateau,
# concentration, cost/delay stress -> RED / AMBER / GREEN verdict with
# the counter-case printed first. See docs/SKEPTIC.md.
dipbuyer skeptic --variants C --universe sp500 \
  --mechanism "panic overshoot in uptrending names; emotional sellers on the other side"
dipbuyer skeptic --demo --variants A B C D E F G H GH   # synthetic, labelled

# Visual viewer (Watchlist / Find new pairs / Buy candidates today / ...).
streamlit run src/dipbuyer/app.py

# Freeze viewer results into results/ (gitignored) for phone review.
# Local subsets are fast; --full is what publishing runs (see below).
python scripts/build_site.py --only today
python scripts/build_site.py --only backtest --variant GH
python scripts/build_site.py --full

# Tests + lint (synthetic data only, no network).
pytest
ruff check .
```

Global options `--config-dir` and `--data-dir` go before the subcommand.

## Visual viewer

```bash
streamlit run src/dipbuyer/app.py
```

One question per page. Answer first, three number tiles, one main chart.
Everything else is behind **Show details**.

- **Start here** — what this app does + page map.
- **Buy candidates today** — who looks oversold now? (Today)
- **Check one stock** — dip or falling knife? (Stock detail)
- **Would this have worked?** — backtest vs S&P 500, after costs. (Backtest)
- **Is the ranking real?** — do top scores win later? (Signal Lab)
- **Which version is best?** — compare rule versions. (Compare)
- **Pairs: laggard vs leader** — buy laggard only, or short leader too? (Pairs)
- **How it works** — sliders + glossary. (Learn)

Demo data is synthetic and labelled in one line. Real mode reads local
caches only. Sidebar: Demo/Real, universe, version; date/ticker/costs are
under Advanced. Cost edits there are session-only.

One workflow, two speeds: local subsets (one page/arm/pair) vs full
publishing workflow. Nothing web-only.
Then open the local URL Streamlit prints (usually
`http://localhost:8501`). No account, nothing leaves your machine.

**DEMO mode first.** If you have not downloaded data yet, the viewer
starts in DEMO mode: a fictional 36-stock universe with simulated
prices (seeded, deterministic), banner-labelled on every page, so you
can explore everything offline. Demo numbers are *not* real
performance and are never mixed with real caches. Switch DEMO off in
the sidebar once `dipbuyer download-data` has populated `data/cache/`;
real mode reads only local caches and the SQLite database.

Sidebar parameters — demo/real, universe, variant, as-of date, ticker —
are **linked across all pages**: change them once and every page
follows. Every chart title is the question it answers, with a one-line
plain-English takeaway underneath and the raw data one click away.

**One results workflow, two speeds.** Downloading data for the offline
explorer is the normal path (`dipbuyer download-data`, then explore
from local caches). Locally you run *subsets* — one universe, one
variant, one page at a time — so you never wait for the full results
workflow. Publishing (GitHub Actions → `gh-pages`) runs that same
workflow in full and snapshots the output. The web version contains
nothing that doesn't happen locally first: same engine, same charts,
same numbers — it is a published copy of local results, not a second
implementation.

- **Today** — "What did the scanner find, and why?" Regime banner
  (benchmark trend, breadth, exposure dial), a Finviz-style sector
  treemap (tile size = liquidity, color = score/return/RSI/z-score,
  ★ = eligible candidate), top-candidate cards with score gauge,
  component bars, sparkline, reasons, risk flags and suggested weight,
  the full ranked table with sparklines, and near misses failing
  exactly one filter/trigger (named).
- **Stock detail** — "Stretched dip or falling knife?" Candlesticks
  with 5/20/200-day averages and the Bollinger band (the z-score made
  visible), trade markers from session backtests, volume, RSI(2) and
  z-score panes with entry lines, IBS, score waterfall, percentile
  context ("RSI lower than 98% of its history"), and the
  quality/earnings guardrail panel (pass/fail/**unknown** — never
  guessed).
- **Backtest tear sheet** — "Did it beat doing nothing, after costs?"
  Stat tiles vs benchmark, equity with/without costs and worst-5
  drawdowns shaded, underwater curve, rolling Sharpe/beta/volatility,
  monthly heatmap, yearly bars, sector weights + cash over time,
  holdings/turnover, trade diagnostics (P&L distribution, trade log,
  exit reasons, hold-vs-return, per-ticker/sector contribution),
  in/out-of-sample split, and a **downloadable standalone HTML tear
  sheet** to share with friends.
- **Signal Lab** — "Is the ranking itself real?" Score-decile forward
  returns (bar + violin), Rank IC over time with monthly heatmap and
  histogram, event-study path around signal days by variant,
  component ablation (which signal families earn their place), and
  candidate-list turnover. Forward windows only count once fully
  matured; immature snapshots are excluded, never extrapolated. Real
  mode reads snapshots saved by `dipbuyer scan`, so this page gets
  better the longer you run scans.
- **Signal Tracking** — "When we said buy/sell, what happened next?"
  Journaled signals scored at +1/3/5/10/20/60 trading days vs
  benchmark: per-strategy scorecard (hit rate, expectancy, excess,
  MAE/MFE, small-sample warnings), open/pending signals, and one
  signal's normalized price path. Live-forward signals (recorded
  before the outcome was known) are always separate from backfilled
  backtest signals. DEMO mode shows labelled synthetic examples and
  never reads the real journal. See
  [docs/SIGNAL_TRACKING.md](docs/SIGNAL_TRACKING.md).
- **Compare** — variant small-multiple equity paths, risk-return
  scatter, metrics heatmap (color = percentile, text = raw value),
  in/out-of-sample table, and a parameter-landscape heatmap that
  lights up from `data/sweep_results.csv` when sweeps exist (Phase 5;
  until then it shows an honest empty state). Read landscapes as
  plateaus, not leaderboards: one glowing cell is curve-fitting.
- **Learn** — slider playground on a synthetic stock (drop size,
  trend, volatility): watch RSI(2)/z/IBS and entry/exit markers react,
  step through the anatomy of a trade day by day, and a glossary for
  every term used anywhere in the viewer.

How to read the two views people ask about:

- **Treemap:** a whole blue sector block = sector-wide panic
  (correlated risk, be careful); one blue starred tile in a calm
  sector = idiosyncratic dip, the cleaner setup.
- **Tear sheet / Signal Lab:** blue must beat the grey dashed
  benchmark *after* costs, drawdowns must be survivable, decile bars
  should rise left-to-right, and mean Rank IC persistently above
  ~0.03–0.05 is a modest real edge. Flat deciles or IC at zero means
  the ranking is noise, however good one backtest looks.

### Phone snapshot (GitHub Pages)

The same viewer results are also published as a static snapshot page
you can check from your phone: **https://lrpalmer27.github.io/quant-MR/**
— Watchlist opportunities, Today candidates, backtest tear sheet,
and variant compare, frozen
with the generated-at / data as-of / source commit stated on the page.
**Nothing in the web version doesn't happen locally first:** same
engine, same analytics, same charts, same demo dataset, same numbers.
It is a published copy of local results, not a second implementation
and not live.

One results workflow, two speeds:

- **Locally, run subsets.** Downloading data is the normal path
  (`dipbuyer download-data --universe sp500`, then everything reads
  the local cache). Freeze just the piece you want into `results/`
  (gitignored, never committed) and open `results/index.html`:
  `python scripts/build_site.py --only today` (fast),
  `--only backtest --variant GH`, or
  `--only compare --compare-variants C G H GH`. One universe, one
  variant, one section at a time — no waiting for the full workflow.
  Partial snapshots are labelled partial on the page. `--demo` is the
  explicit fallback before downloading: the viewer's synthetic DEMO
  universe, labelled DEMO everywhere.
- **Publishing runs the full workflow.** Every merge to `main` runs
  `.github/workflows/publish-site.yaml`: it downloads data in CI,
  runs `python scripts/build_site.py --full` from main (Today +
  Backtest + Compare), and pushes only the webpage files
  (`index.html`, `snapshot.json`, `.nojekyll`) to the `gh-pages`
  branch GitHub Pages serves. Main never contains a committed publish
  copy. A manual run (Actions → "Publish snapshot to gh-pages" → Run
  workflow) re-publishes on demand and can pick demo mode / universe /
  variant.
- **First publish only:** after the first workflow run creates the
  `gh-pages` branch, set repo **Settings → Pages → Source: Deploy
  from a branch → `gh-pages` / (root)** and save; that triggers the
  first build. (The branch must exist before it can be selected.)
- **Honesty labels:** CI runs on the small seed universes until you
  refresh constituents, and the page says so (seed-universe +
  survivorship warnings). If the CI data download fails, the publish
  fails loudly and the site keeps the last good snapshot — it never
  silently swaps in demo or stale data.
- **The page is public:** anyone with the link can read it. Never
  publish anything private in a snapshot.

Full procedure, research, and troubleshooting: [docs/SITE.md](docs/SITE.md).

### Refreshing universe lists (incl. TSX)

The CSVs in `config/universes/` are **small seed lists** (~20–30 names),
not full index constituents — enough to run everything end-to-end, not
enough for meaningful backtests. To get fuller lists:

```bash
python scripts/refresh_universes.py        # sp500 + nasdaq100 + tsx
python scripts/refresh_universes.py tsx    # just TSX (S&P/TSX Composite/60 tables)
```

Best effort from Wikipedia; fails gracefully (exit 2, files untouched) if
the network, page layout, or an HTML parser (`lxml` or
`html5lib`+`beautifulsoup4`, needed by `pandas.read_html`) is unavailable.
TSX symbols are converted to Yahoo form (`RY` → `RY.TO`, `CTC.A` →
`CTC-A.TO`). Manual fallback: edit `config/universes/tsx.csv` by hand.

Columns: `ticker,name,sector,exchange,currency,as_of,effective_from,
effective_to`. The effective dates are point-in-time membership (both
inclusive, blank = open-ended; a ticker may have several rows). A refresh
preserves history: removed tickers get `effective_to` = yesterday, new
ones `effective_from` = today. Repeated refreshes build real membership
history; a single fresh list is still today's constituents for the past.

## Value-producer pairs (Phase 3) — laggard vs market-neutral

A **pair** is two quality "producer" businesses sharing a cash-flow
driver — Coca-Cola/PepsiCo, Home Depot/Lowe's, Waste Management/Republic,
Visa/Mastercard. The repo ships **30 pre-registered pairs**
(`config/pairs.csv`) and a 77-name quality-producer screen
(`config/quality-producers.csv`, scored 0-100 on FCF yield, profitability,
balance sheet, dividend discipline, growth sanity; pass >= 65 means
"eligible for pair matching", not cheap and not a buy). Pairs are chosen
economically first, statistics second — we never scan all ~125k possible
pairs for pretty cointegration, because thousands of false pairs appear
by construction.

When one leg lags the other unusually (log-ratio z-score beyond +/-2,
fresh cross, pair qualified on correlation/half-life/liquidity over the
prior year), the **laggard** is the buy candidate. Two ways to trade it:

- **Long-only laggard (P-LO2, primary):** buy the laggard only, after a
  valuation-spread confirmation (FCF-yield / EV-EBIT / dividend-yield
  spread in the laggard's favour) and fundamental vetoes (structural
  break vs 200-day average, earnings where dates exist). Unknown
  fundamentals = "unconfirmed", counted separately, never silently passed.
- **Market-neutral (P-MN1):** long the laggard, short the leader,
  dollar-neutral, on the *same* entry events — so the comparison isolates
  whether the short leg earns its keep after borrow (50 bps/yr primary,
  200 stress), leg costs (5 bps/leg/side, 10 stress), and short dividend
  payments (total-return prices, counted exactly once). Paper only:
  nothing here borrows stock or places orders.

Controls: A0 equal-weight buy-and-hold of the pair names, A1 Mean Reversion Buyer
variant C on the same names, P-LO1 ratio-only. Only three comparisons
count for adoption — P-LO2 vs A1, P-LO2 vs P-LO1, P-MN1 vs P-LO2 — with
cluster-bootstrap (by entry date) confidence intervals. **Adoption
criteria were written before running anything:** >=100 trades/arm and
>=10 contributing pairs or the verdict is "insufficient data"; P-LO2 must
beat A1 on expectancy and Sharpe with CI excluding 0, stay positive at
10 bps costs, and not be one pair/group carrying >40% of profit; P-MN1
must add >=0.2 Sharpe and halve drawdown vs P-LO2 after stress costs.
Negative 2020-latest expectancy, or break-stop exits outnumbering
convergence exits, means shelve it. Thresholds live in
`config/value-pairs.yaml`; tuning them after seeing results makes a run
exploratory, not adoption evidence.

```bash
dipbuyer quality-screen            # score the 77 producers (immutable snapshot)
dipbuyer pairs-scan                # today's pair signals (--pair KO/PEP = subset)
dipbuyer pairs-backtest --arm P-LO2          # local subset, one arm
dipbuyer pairs-compare             # full workflow: CSVs + HTML report in
                                   # data/reports/pairs-<date>/, verdict printed
```

One workflow, two speeds: locally run subsets (one pair/arm/page);
publishing runs the full compare. The viewer's **Watchlist** page
checks every watched pair (ratio/z detail per pair, arm comparison
under Show details) using the same engine; DEMO mode uses fictional
synthetic pairs, labelled.

**Phase 3 verdict: shelve it for real money.** The pre-registered
adoption criteria were not met, so the sleeve is not traded with real
capital; watchlist monitoring and paper-signal tracking continue so
future evidence accumulates honestly.

Pairs limitations, stated in every report: the pair list is today's names
(survivorship bias — dead/merged producers are missing); taxes are not
modelled (short-term gains and short dividends are tax-inefficient); FX
is ignored for TSX pairs; earnings veto applies only where historical
earnings dates actually exist, otherwise results are labelled
earnings-unfiltered; statement-based ROIC and 3-5y FCF consistency are
**not** implemented because the fundamentals provider has no financial
statements — the v1 screen rubric stands rather than fabricating them.

## The Skeptic — a shoulder demon for backtests

Every variant has an advocate; the Skeptic is the other voice. Before
anyone gets excited about a backtest, `dipbuyer skeptic` asks whether
**luck, market drift, searching over many variants, a few lucky trades,
or fragile parameters** explain the result just as well as skill:

- **Placebo test:** random eligible stocks, traded with the exact same
  dates, holds, exits, and costs, 1,000+ times. If random picks match
  you, the ranking carries no information. An inverted-signal run
  (buy the *lowest*-scored eligible names) must lag, too.
- **Honest t-stat:** Newey–West HAC t on daily excess returns next to
  the naive t. Overlapping holds inflate the naive number; after
  searching, the bar is t ≥ 3, not t > 2.
- **Parameter plateau:** neighbouring thresholds/lookbacks/holds must
  also work. An isolated spike is noise with good marketing.
- **Concentration, splits, stress:** top-5-trade profit share,
  leave-one-out, year/regime splits, costs ×2/×3, entry delayed a day.
- **Trial ledger:** every run ever executed is appended to
  `data/trial_ledger.jsonl` (seeded honestly from
  `config/trial_ledger_backfill.jsonl`), so "how many things did we
  try?" always has an answer. Holdout peeks count as trials.

Verdicts are **RED** (likely noise), **AMBER** (inconclusive), or
**GREEN** (survives so far; paper-trade eligible, never "proven"), with
thresholds frozen in `config/skeptic.yaml` and the 3 strongest reasons
it might be luck printed first. The planning figure is always the
later-period Sharpe × 0.5 — size from that, never the backtest. Full
design, gate table, and V2 roadmap (deflated Sharpe, PBO, SPA):
[docs/SKEPTIC.md](docs/SKEPTIC.md).

## Adding a signal or variant

- **New variant:** copy a block in `config/variants.yaml`, change the
  rules, run `dipbuyer compare`. Unknown keys are rejected loudly.
- **New indicator:** add a pure function to `src/dipbuyer/indicators.py`,
  wire it into `compute_indicator_frame` in `signals.py`, use it in
  `strategy.py`/`scoring.py`, and add a known-value test. Keep it causal
  (row t may only use data up to t).
- **New data provider:** implement the `PriceProvider` protocol in
  `src/dipbuyer/data/provider.py` (long-format OHLCV contract) and pass it
  to `CachedProvider`. Fundamentals/earnings follow the same pattern:
  `FundamentalsProvider` / `EarningsProvider` protocols, CSV caches in
  `data/fundamentals.csv` / `data/earnings.csv`, yfinance fetchers in
  `src/dipbuyer/data/fundamentals.py`. You can also hand-edit those CSVs
  (e.g. backfill dated fundamentals snapshots) — `as_of` is the first
  decision date a row may be used for.

## Limitations — read before trusting numbers

- **Survivorship bias — partly fixed, honestly labelled.** If the
  constituent file carries effective-date ranges covering the backtest
  window, entries only happen for tickers that were members that day
  (including since-removed ones) and the warning is replaced with a
  point-in-time note. The shipped seed lists have blank effective dates,
  so they still trigger the warning, and even a dated file cannot prove
  no removed ticker was omitted entirely. Use results to compare
  variants against each other, not as expected returns.
- **Seed universes.** Until you refresh them, scans/backtests cover only
  the seed names.
- **yfinance is unofficial.** Yahoo may rate-limit, change formats, or
  return gaps. Downloads are cached to CSV; scans/backtests then run
  offline and reproducibly. Adjusted prices drive indicators/returns;
  raw prices drive fill simulation.
- **Costs are modeled, taxes are not.** See `config/costs.yaml` above.
  Fractional shares, fills at next open. Short holds mean real spreads
  and taxes matter more than the model suggests.
- **Fundamentals are current snapshots, stamped honestly.** yfinance
  `info` gives today's profitability/leverage/FCF, so each cached row is
  `as_of` its fetch date and is *invisible* to earlier backtest
  decisions. Consequence: variant G backtests over past years mostly see
  "quality unknown" (and therefore don't buy) until snapshots accumulate
  or you backfill dated rows by hand. That is point-in-time discipline
  working as intended — the alternative (applying today's healthy
  numbers to 2018 decisions) is look-ahead bias. What this does *not*
  fix: restated financials, and ratios for banks/insurers where
  debt/equity and FCF mean something different.
- **Earnings dates assume the calendar was known in advance.** Earnings
  are normally scheduled weeks ahead, so cached dates are used for past
  decisions too; Yahoo doesn't tell us when each date was announced
  (`known_from` exists in the CSV if you ever have that data). Unknown
  earnings never veto and are flagged "earnings date unknown" — check
  candidates manually; news-driven drops are information, not
  overreaction.
- **Overfitting risk.** Variants A–H are a handful of sensible rule sets,
  not a parameter sweep. If you sweep, use `--split-date` out-of-sample
  checks and forward paper-trading before believing anything — and run
  `dipbuyer skeptic` on the winner. A GREEN there is provisional until
  the V2 search corrections (deflated Sharpe / PBO / SPA) land.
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
(price + fundamentals/earnings data), [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic)
(indicator formulas). The only idea borrowed from LLM-agent projects
(TradingAgents, ai-hedge-fund) is the signal format: direction + score +
human-readable reasoning. The engine itself is deterministic and non-agentic.

## Roadmap

See [docs/PLAN.md](docs/PLAN.md): Phase 2 (fundamentals/earnings +
point-in-time constituents + TSX refresh), the V1–V3 visual viewer, and
Phase 3 value-producer pairs are done; Phase 4 per-friend paper-trade
leaderboard is next, then Phase 5 scheduled scans/alerts, Phase 6
research extras.
