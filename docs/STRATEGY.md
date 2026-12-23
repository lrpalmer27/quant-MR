# Mean Reversion Buyer — the strategy in plain English

**One sentence:** buy good stocks after a short, sharp panic inside a
long-term uptrend, and sell into the bounce within a few days.

This is a *mean-reversion* strategy: a price stretched unusually far below
its recent average tends to snap back. It is the opposite of momentum
trading at short horizons, and it fails when a drop is real information
(bad earnings, a broken business) rather than overreaction. Most rules
below exist to separate "panic" from "falling knife".

## The rules (variant C, the default)

**Universe.** S&P 500 / Nasdaq-100 (ranked together or separately) and
S&P/TSX Composite (ranked separately — different currency and sector mix).
Headline benchmark: **S&P 500 total return** (SPY adjusted-close proxy)
everywhere. QQQ/XIC.TO/XLP are secondary context only.

**Filters — a stock must pass all of these to be buyable:**

- Price above $10 and liquid (20-day average dollar volume above
  US$20M / C$5M), so we can actually get in and out.
- **Above its 200-day moving average** — long-term uptrend. The single
  most important rule; it keeps us buying pullbacks in strength.
- **Positive 6-1 month momentum** — it was a winner over the last ~6
  months, skipping the most recent month. Good stock, bad week.

**Entry trigger — both, evaluated at today's close:**

- **RSI(2) below 10.** RSI over just 2 days measures how one-sided the
  last two days were. Below 10 = almost all selling (the Connors RSI-2
  setup). Below 5 is the stronger version.
- **Z-score below -1.5** vs the 20-day average: price is 1.5+ standard
  deviations below its recent mean. A real stretch, not noise.

**Boosters — raise a candidate's rank, not required:**

- IBS below 0.2 (closed near the day's low — a weak close that tends to bounce)
- Volume above 1.5× its 20-day average (capitulation / forced selling)
- 3+ consecutive down closes (exhaustion)

**Ranking.** On a market-dip day dozens of stocks trigger at once and
they're all correlated, so candidates are ranked against peers that day:
stretch 40%, trend/momentum context 30%, capitulation 15%, low-risk/
liquidity 15% (percentile ranks, composite 0–100). Top 10 max, no more
than 30% of positions in one sector. Every candidate carries
plain-English reasons and risk flags (high beta, very jumpy ATR%,
quality status, earnings proximity or "earnings date unknown").

**Position sizing.** Equal-risk via ATR: weight ∝ 1/ATR%, capped at 15%
per name. Fewer candidates than slots → the rest stays in cash. If the
benchmark is below its 200-day average, total exposure halves — mean
reversion bleeds in broad downtrends.

**Exits — first to trigger wins:**

- Close back above the 5-day moving average (the bounce arrived), or
- RSI(2) back above 70 (variant F_rsi), or
- **5 trading days held** (time stop; 3 for variant F). If it hasn't
  bounced in a week, the thesis was wrong — never let a 3-day trade
  become a long-term holding by accident, or
- **Disaster stop** at -8% from entry (variant C/D/F). The original
  Connors rules have no stop; variant E tests that. Compare C vs E and
  let the data argue.

**Quality filter (variant G).** Latest point-in-time fundamentals must
pass configurable vetoes: profit margin ≥ 0, ROE ≥ 0, debt/equity ≤ 3,
free cash flow > 0 (defaults in variants.yaml). A check only applies
when that field is known; too few known checks = "quality unknown",
which G treats as not buyable but labels honestly. Quality also joins
the ranking context score when known (unknown = neutral). Because
yfinance fundamentals are current snapshots stamped with their fetch
date, G is mainly a forward/paper variant until snapshots accumulate —
past decisions never see future numbers.

**Earnings veto (variant H).** No entries with earnings within 5
calendar days (configurable), and open positions exit when earnings are
within 1 day. Unknown earnings never veto; they're flagged. GH enables
both guardrails.

**Point-in-time constituents.** Entries only for tickers that were
index members that day, when the constituent file has effective-date
ranges. A held position in a since-removed ticker keeps being
exit-managed; removal alone doesn't force a sale.

**Execution honesty.** Signals use today's close, so backtest fills happen
at **tomorrow's open**. Costs come from versioned effective-dated
`config/costs.yaml` (commission, spread/slippage, borrow, FX), applied
on each trade date and recorded by version/hash on every run. Buying at
the same close that generated the signal would be look-ahead bias.

## Variants (config/variants.yaml)

| Variant | Change vs previous | Question it answers |
|---|---|---|
| A | Baseline Connors: RSI(2) < 10 + 200-day filter, no stop | Does the classic setup work at all here? |
| B | + z-score confirmation | Does requiring a measured stretch help? |
| C | + momentum filter + disaster stop (**default v1**) | Does "good stock" context + a stop help? |
| D | + capitulation boosters affect ranking | Do IBS/volume/streak pick better dips? |
| E | C with disaster stop **off** | What does the stop cost or save? |
| F | C with fixed 3-day hold | Is the 5-day-SMA exit better than a clock? |
| F_rsi | C with RSI(2) > 70 exit | Which bounce exit is best? |
| G | C + fundamentals quality filter | Does avoiding weak businesses help? |
| H | C + earnings veto + exit before reports | Does dodging earnings coin-flips help? |
| GH | C + quality + earnings veto | Do both guardrails stack? |

Each friend can own a variant. Judge them on expectancy per trade,
max drawdown, Sharpe, and Rank IC — not win rate alone (mean reversion
wins often and small, and loses rarely and bigger; expectancy is the
honest score). Always compare against S&P 500 buy-and-hold,
after costs (excess/relative curve, alpha/beta/IR, relative drawdown), and remember the survivorship-bias warning in the README.

## Glossary

- **Alpha** — return left after accounting for market exposure. Grades a
  strategy after the fact; not a buy signal.
- **Beta** — market sensitivity (1.5 ≈ moves 1.5% when market moves 1%).
  A sizing/risk dial, not quality.
- **ATR** — average true range: typical daily move in dollars. ATR% is
  that as a fraction of price.
- **IBS** — internal bar strength: (close − low) / (high − low).
- **Rank IC** — correlation between entry score rank and forward 5-day
  return rank. Near 0 = ranking adds nothing; consistently positive =
  the score has information.
- **Sharpe / Sortino** — return per unit of volatility / downside volatility.
- **Max drawdown** — worst peak-to-trough fall; the pain number.
- **Expectancy** — average return per trade, wins and losses together.
- **Quality score** — 0..1 blend of profitability, leverage, FCF, and
  growth from point-in-time fundamentals; unknown stays unknown.
- **Point-in-time** — a decision may only use data that existed on that
  date. The opposite is look-ahead bias, the classic backtest lie.


## Phase 3: value-producer pairs (separate sleeve)

Not blended into the dip-buying sleeve. Thirty pre-registered economic pairs of
quality producers (shared cash-flow driver); log-ratio z-score with
lagged mean/std; fresh-cross entry at |z| >= 2.0 in walk-forward
qualified pairs (252d formation: correlation > 0.4, half-life 5-60d,
liquidity gates); exits at z 0.5 convergence / 20d time stop / |z| >= 3.5
break stop with the pair disabled until next formation. P-LO2 (long-only
laggard + valuation confirmation + fundamental veto) is the primary
candidate; P-MN1 (dollar-neutral, same events) tests the short leg;
A0/A1/P-LO1 are controls. Adoption/kill criteria are pre-registered in
`config/value-pairs.yaml` and the README pairs section — including
"insufficient data" and "shelve it" as valid verdicts. Unknown
fundamentals = unconfirmed, never silently passed; survivorship bias
(today's pair list) and unmodelled taxes stated in every report.
