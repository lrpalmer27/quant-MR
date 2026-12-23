# The Skeptic — a shoulder demon for backtests

Every strategy idea in this repo has an advocate. The Skeptic is the other
voice: a deterministic auditor whose only job is to say, in plain English,
when a result is probably **noise, luck of the draw, market drift in
disguise, or too fragile to trust** — before anyone sizes up on it.

It is not a score. A single averaged score lets a great Sharpe out-vote a
failed placebo test. Instead there are **gates with hard vetoes**, and a
traffic-light verdict:

- **RED — likely noise / do not promote.** At least one hard veto failed.
- **AMBER — inconclusive.** Nothing damning, but the evidence is too thin,
  too concentrated, or too search-contaminated to tell edge from luck.
- **GREEN — survives the V1 checks so far.** Paper-trade eligible. Never
  "proven", and the planning figure is still haircut by half.

Every verdict prints the **3 strongest reasons it might be luck first**,
then what survives, then what would flip the verdict. No verdict without
the counter-case. Thresholds are frozen in `config/skeptic.yaml` — fixed
before any variant was judged. Changing them after seeing a verdict is
exactly the self-deception this exists to catch.

The verdict is computed by deterministic code from the trial ledger and
the return/trade series — never written by whichever human or agent
proposed the strategy. Proposer and judge stay separate. The Skeptic
lives in the shared engine (`src/dipbuyer/skeptic.py`); CLI, viewer, and
any static snapshot render the same `SkepticReport` dict. There is no
web-only reimplementation: one results workflow, two speeds.

## Run it

```bash
# Audit variant C on real (cached/downloaded) data
dipbuyer skeptic --variants C --universe sp500 \
  --mechanism "panic overshoot in uptrending names; emotional sellers on the other side"

# Several variants, synthetic demo data (labelled, offline)
dipbuyer skeptic --demo --variants A B C D E F G H GH

# Quick look (skips plateau/stress reruns; verdict caps at AMBER)
dipbuyer skeptic --demo --variants C --quick --placebo-runs 200
```

A full audit reruns the backtest ~11 extra times (parameter neighbours +
stress), so on a 10-year S&P 500 window it takes a while. That is the
honest price of the checks; `--quick` exists for smoke tests, not verdicts.

Outputs: verdict text on stdout, equity CSV + report JSON under
`data/skeptic/`, and ledger entries appended to `data/trial_ledger.jsonl`.

## The V1 gates

| Gate | Question it asks | RED | AMBER | GREEN needs |
|---|---|---|---|---|
| data_integrity | Lookahead / survivorship / gross-only? | veto | survivorship disclosed, or no costs | clean |
| placebo | Do random eligible picks, traded identically, match you? | <90th pct | 90–97.5th | ≥97.5th |
| inverted_signal | Do the *lowest*-scored eligible names do as well? | inverted ≥ real | — | inverted lags |
| hac_t | Is mean excess return distinguishable from zero, honestly? | t<2 | 2–3 | t≥3 |
| plateau | Do neighbouring parameters also work? | ratio<0.4 | 0.4–0.6 | ≥0.6 |
| concentration | Is profit a handful of trades? | top5>100% | top5>70% or LOO flip | broad |
| cost_stress | Does it survive 2x/3x trading costs? | dies at 2x | dies at 3x | survives 2x |
| entry_delay | Does it survive entering a day late? | — | dies delayed | survives |
| oos_retention | Did the edge persist in the later period? | retention<0 | <0.3 | ≥0.3 |
| breadth | Enough independent bets? | — | <100 effective | ≥100 |
| splits | Positive in most years/regimes? | — | minority | majority |
| mechanism | Why would this persist? Who loses? | — | unstated | stated |

Unknown gates (check not run / not trustworthy) cap the verdict at AMBER.
Two informational gates never block: the search count, and the V2
corrections that aren't built yet — a V1 GREEN is explicitly provisional
until search is priced in.

### Placebo, precisely

Each real trade is a *slot*: same signal date, weight, hold/exit rules,
and costs. A placebo draw fills every slot with a random name from that
date's **eligible pool** (same filters/trigger), 1,000+ times. Market
drift, exit-rule effects, and universe bias are held fixed; only *who got
picked* is shuffled. The inverted run fills slots with the lowest-scored
eligible names. Slot returns replicate the backtester's fill/exit
arithmetic vectorized across tickers (a test asserts the slot-simulated
real mean equals the backtester's weighted expectancy), so 1,000 draws
are matrix gathers, not 1,000 backtests. Limitations, stated in every
report: earnings exits are not re-simulated per placebo name (entry
veto still applies), and portfolio interactions (cash, sector cap,
position blocking) are held fixed via slot weights.

### HAC t, precisely

Daily excess returns (strategy minus benchmark) are autocorrelated
because multi-day holds overlap. The naive t-stat pretends each day is
independent evidence and inflates itself by roughly sqrt(hold). The
Newey–West HAC t with lag ≥ hold−1 is the honest one; both print side by
side because the gap itself is the lesson. After searching over many
variants, t>2 means little — Harvey, Liu & Zhu (2016) put the bar for a
newly discovered factor at t≳3.

### Planning figure

Published return predictors earn ~26% less out-of-sample and ~58% less
post-publication (McLean & Pontiff 2016) — and those are peer-reviewed.
So every report prints **planning Sharpe = later-period Sharpe × 0.5**.
Size from that number, never from the backtest.

## The trial ledger

`data/trial_ledger.jsonl` is append-only. Every backtest, skeptic rerun,
and holdout peek is an entry: timestamp, variant, universe, dates, full
params, config hash, headline metrics, runner, and a daily-return-series
reference (saved equity CSV, or reproducible from config hash + params).
There is no update/delete API. Abandoned and embarrassing runs count.

`config/trial_ledger_backfill.jsonl` seeds the history from before the
ledger existed: the 10 variant configs (A–H, F_rsi, GH) run during
Phase 1/2/viewer work, marked `backfilled: true` with metrics/universe/
dates **unknown** — they were never recorded, and unknown is not zero.
The true trial count is understated (unlogged agent iterations are
missing); the report says so every time. Effective trials cluster
near-duplicate configs (numeric params bucketed on a ~1.5x log grid) so
RSI 9 vs 10 is one idea, not two.

Holdout discipline: log every look at a lockbox period with
`TrialLedger.record_peek(...)`. A holdout peeked at 10 times is
in-sample data with extra steps.

## What V1 does not do yet (V2, gates reserved)

- **Deflated Sharpe Ratio + minimum track record length** (Bailey &
  López de Prado 2014): probability the true Sharpe beats the best
  Sharpe luck produces across N trials.
- **BH/Holm false-discovery control** across the ledger family.
- **Probability of backtest overfitting (CSCV)**: how often the
  in-sample best variant lands below median out-of-sample.
- **Hansen SPA / White Reality Check**: one family-wise p-value for
  "did the best of everything we tried beat the benchmark?"
- **Purged walk-forward CV with embargo**, factor-residual alpha
  (is it beta rebound?), matched-dip control group (beat other names
  that dipped the same day, not just cash).
- Viewer Skeptic panel rendering the same report dict (placebo
  histogram, plateau heatmap, ledger count).

The ledger schema already stores what V2 needs (full params, config
hash, per-run daily series reference), so V2 slots into the same gate
list without migration.

## Sources

- Harvey, Liu & Zhu (2016), "…and the Cross-Section of Expected Returns"
  — multiple-testing hurdle t≳3 for a new factor.
- Bailey & López de Prado (2014), Deflated Sharpe Ratio; Bailey et al.,
  Probability of Backtest Overfitting (CSCV). [V2]
- White (2000) Reality Check; Hansen (2005) SPA test. [V2]
- López de Prado (2018), *Advances in Financial Machine Learning* —
  purged CV, embargo. [V2]
- McLean & Pontiff (2016) — predictor decay; basis for the haircut.
