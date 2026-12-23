# Signal tracking — forward-test and backtest your buy/sell signals

A backtest answers *"what would this whole portfolio have done?"*
Signal tracking answers a simpler, harder-to-fudge question:

> **When the strategy said buy or sell, what did the price actually do
> afterwards?**

Every signal is written into an append-only journal the moment it is
recorded, then scored at +1, +3, +5, +10, +20, and +60 trading days
against its benchmark. Run it live for a few months and you have a real
forward test. Journal a backtest's trades the same way and you can
compare variants signal-by-signal on identical footing — clearly
labelled as backfilled history, never as forward evidence.

Research/paper only. Not financial advice.

## The workflow

After the close, each trading day:

```bash
dipbuyer download-data --universe sp500          # refresh the price cache
dipbuyer signals record-scan --universe sp500 --variant C
```

That journals the scan's selected buy candidates as **live_forward**
signals, stamped with the exact time they were recorded. Re-running it
is safe: duplicates are skipped, never overwritten.

Once a week (or whenever you're curious):

```bash
dipbuyer signals report                 # scorecard + open signals
dipbuyer signals report --source live_forward
dipbuyer signals list --side sell
```

Or open the viewer and use the **Signal Tracking** page:

```bash
streamlit run src/dipbuyer/app.py
```

To backfill history for comparison (labelled `backtest`, kept separate
in every report):

```bash
dipbuyer signals record-backtest --universe sp500 --variant C --start 2020-01-01
```

To journal a one-off idea — yours, a friend's, a sell the scanner can't
see:

```bash
dipbuyer signals add --ticker AAPL --side sell --strategy friend-idea \
    --notes "looks toppy into earnings"
dipbuyer signals add --ticker RY.TO --side buy --variant C --benchmark XIC.TO
```

Useful options everywhere: `--journal PATH` (default
`data/signal_journal.jsonl`, gitignored; point it at a tracked file if
the group wants to share one journal), `--entry-rule signal_close`
(default `next_open`, see below), and on `report`, `--csv outcomes.csv`
for per-signal horizon outcomes, `--offline` for cache-only prices.

## The three sources — never pooled

| Source | Meaning | Counts as forward evidence? |
|---|---|---|
| `live_forward` | Recorded from a scan before the outcome was known | **Yes — this is the forward test** |
| `backtest` | Journaled after the fact from a historical run | No. Comparison only |
| `manual` | Typed in by a human | Only if `recorded_at` shows it was called in advance |

Reports and the viewer always show these as separate rows. A strategy
that looks brilliant in `backtest` rows and mediocre in `live_forward`
rows is telling you something important: the backtest was flattering it
(overfitting, survivorship, costs, or just luck).

`record-scan` refuses to create `live_forward` records retroactively:
if price bars after the signal date already exist in your local cache,
or the signal date is more than 7 calendar days old, it errors and
points you at `record-backtest` / `add --source manual`. That stops the
accidental kind of backfill. It cannot stop a determined cheat — which
is why every record carries an immutable `recorded_at` timestamp for
the group to audit.

## How a signal is scored

- **Entry:** the next trading day's open after the signal date
  (`next_open`), the same fill convention as the backtester. A signal
  computed from Tuesday's close cannot buy at Tuesday's close.
  `--entry-rule signal_close` exists for comparison and is labelled on
  the record; both rules mature on the same dates.
- **Horizons:** +1/3/5/10/20/60 trading days from the signal date,
  measured at that day's close. A horizon counts only once it has fully
  matured in the price data. Until then it is **pending** with no
  return — never extrapolated, never estimated.
- **Directed return:** for buys, price up = positive. For sells, price
  *down* = positive (avoided loss). Buys and sells are grouped
  separately, never averaged together.
- **Excess return:** directed return minus the benchmark's directed
  return over the identical window (SPY for sp500/us, QQQ for
  nasdaq100, XIC.TO for tsx). "The market went up" is not signal skill.
- **MAE / MFE:** worst / best directed excursion during the holding
  window (max adverse / favourable excursion). A signal that ends +3%
  but first went −9% is a different experience from one that went
  straight up — MAE is the pain you had to sit through.
- **Current return / elapsed days:** for still-open signals, where the
  price stands versus entry right now.

The scorecard groups by strategy × source × side × horizon and reports
signals recorded, matured, pending, hit rate, expectancy (mean directed
return per signal), median, mean excess, best/worst, and average
MAE/MFE. Strategy identity includes a hash of the exact rules
(`C@a1b2c3d4e5f6`): edit a variant and its new signals start a fresh
row instead of silently pooling with the old rules.

## Plain-English metric guide

- **Hit rate** — fraction of matured signals that went the right way.
  Feels intuitive, misleads easily: a 70% hit rate with small wins and
  huge losses still loses money.
- **Expectancy** — average directed return per signal. This is the
  number that matters; hit rate is just colour.
- **Median** — the typical signal. If the mean is much better than the
  median, a few lucky outliers are carrying the average.
- **Excess** — what the signal added over just holding the benchmark.
  Near zero at every horizon means the signal adds nothing, however
  good the raw returns look in a bull market.
- **MAE** — how wrong it went before it went right. Compare it with
  expectancy: if typical pain is 5× typical gain, you will not stick
  with the strategy live, whatever the spreadsheet says.

## Honesty rules

1. **Forward evidence only counts if recorded before the outcome was
   known.** That is the entire point of `live_forward` + `recorded_at`.
   Backfilling a scan you "would have run" is a backtest; label it one.
2. **Small samples lie.** Rows with fewer than 20 matured signals are
   flagged `small sample`. At n=8, a 75% hit rate is compatible with a
   coin flip. Do not tune rules on flagged rows — wait, or journal
   `--all-eligible` candidates to accumulate signals faster (knowing
   they are correlated on dip days).
3. **Judge against the benchmark, not against zero.** In a rising
   market almost every buy signal "works".
4. **Signals on the same day are correlated.** Ten dip-buys on one
   panic day are closer to one bet than ten independent ones. The
   scorecard counts signals, not independent bets.
5. **No costs in signal returns.** Directed returns are gross of
   spreads, slippage, commissions, and taxes. The backtester models
   costs; signal tracking deliberately isolates signal quality. A small
   positive expectancy can still be untradeable.
6. **The journal is append-only.** Records are never edited or deleted
   by the tooling. A mistaken record stays, visibly — filter it out in
   analysis, don't rewrite history. (If you truly must, edit the JSONL
   by hand and tell the group; the file is plain text on purpose.)

## Why sells only come from backtests and manual adds

Mean Reversion Buyer exits depend on the open position — entry price, days held,
ATR stop, earnings proximity. A daily scan has no holdings, so it
cannot honestly emit sell signals. `record-scan` therefore journals
buys only; sell signals enter via `record-backtest` (each filled
trade's exit, except forced end-of-backtest liquidations, which are
not strategy sells) or `signals add --side sell`. If paper positions
are tracked later, live sell signals can join `live_forward` then.

## Journal format

One JSON object per line in `data/signal_journal.jsonl`: signal id
(deterministic hash of strategy+ticker+date+side+source), `recorded_at`
(UTC), signal date, strategy id + variant + config hash, universe,
ticker, side, source, entry rule, signal-day close, benchmark, score,
rank, a frozen feature snapshot (RSI, z-score, momentum, quality,
explanations, risk flags for scans; exit reason and trade return for
backtest sells), and notes. Plain text, diffable, shareable — commit it
somewhere the group can see if you want the forward test to be
auditable, via `--journal path/to/shared_journal.jsonl`.
