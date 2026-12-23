# Trend/momentum sleeve — can it beat the S&P 500 by 5%?

Hurdle: excess CAGR >= +5pp/year vs S&P 500 total return (SPY adjusted proxy), after costs, out-of-sample. Do-nothing = 100% SPY buy-and-hold.

## Method

- Recursive coordinate descent over design (cross-sectional momentum / MA trend / Donchian breakout / dual momentum), universe (tracked pair names, quality producers, all pair names, S&P/Nasdaq seeds, sector ETFs + QQQ, broad cached names), lookback/skip, top N, rebalance frequency, weighting, trend/absolute-momentum gates, vol target (no leverage), SPY-core overlay fraction, fallback asset.
- Folds: train 2010-2019, validate 2020-2022, TEST 2023-latest locked until <=5 finalists chosen on train+validate only; consistency-first score; constraints >=100 position-change events, validate maxDD no worse than SPY +10pp, cost x2 validate excess > 0.
- CAVEAT: the test fold was already seen in the pairs/dip search, so it is not pristine. It was not tuned on here, but a pass would still need forward paper confirmation.
- Trials evaluated and logged: 630.
- Signal close t, fill open t+1; costs on all turnover both legs (config/costs.yaml); cash earns 0%. Survivorship bias: today's constituent/pair lists. Vol-target uses weighted average name vol (correlation ignored, approximate).

## Do-nothing (100% SPY)

| Fold | SPY CAGR | Max DD |
|---|---|---|
| train | 13.3% | -20.1% |
| validate | 7.3% | -32.0% |
| test | 18.6% | -19.8% |

## Finalists (chosen without the test fold)

| Config | Train excess | Validate excess | TEST excess | Validate maxDD | Events | Cost x2 val | Clears +5pp? |
|---|---|---|---|---|---|---|---|
| trend_ma uni=nasdaqseed mom3m-skip1 top3 monthly equal trend100 absmom=0 ma20/200 don55 voltgt0 tilt100% fb=spy | +35.87pp | +43.62pp | +22.73pp | -39.6% | 610 | +42.85pp | YES |
| trend_ma uni=nasdaqseed mom3m-skip1 top3 monthly equal trend100 absmom=0 ma50/200 don55 voltgt0 tilt100% fb=spy | +35.59pp | +43.18pp | +20.75pp | -39.6% | 610 | +42.43pp | YES |
| trend_ma uni=nasdaqseed mom3m-skip1 top3 monthly equal trend100 absmom=0 ma20/200 don55 voltgt0 tilt100% fb=bil | +35.79pp | +40.02pp | +22.73pp | -39.6% | 610 | +39.27pp | YES |
| trend_ma uni=nasdaqseed mom3m-skip1 top3 monthly equal trend100 absmom=0 ma20/200 don55 voltgt0 tilt100% fb=cash | +35.78pp | +39.92pp | +22.73pp | -39.6% | 605 | +39.17pp | YES |
| xsmom uni=nasdaqseed mom6m-skip1 top3 weekly equal trend0 absmom=0 ma50/200 don55 voltgt0 tilt100% fb=spy | +34.90pp | +42.13pp | +15.62pp | -40.9% | 2655 | +40.94pp | YES |

## Best finalist detail

`trend_ma uni=nasdaqseed mom3m-skip1 top3 monthly equal trend100 absmom=0 ma20/200 don55 voltgt0 tilt100% fb=spy`

| Regime | CAGR | SPY CAGR | Excess | Max DD |
|---|---|---|---|---|
| 2010-15 | 50.9% | 12.8% | +38.09pp | -27.4% |
| 2016-19 | 47.9% | 14.7% | +33.24pp | -37.8% |
| 2020-22 | 50.9% | 7.3% | +43.62pp | -39.6% |
| 2023-latest | 41.4% | 18.6% | +22.73pp | -31.5% |

Plateau (neighbour validate excess pp): [43.44, 39.7, 32.48, 42.46, 40.18, 10.91]
Cost x3 validate excess: +42.09pp. Total cost drag: 9.1% of capital (cumulative).

Current picks at $1,000 (last rebalance, fractional shares):
- BUY/HOLD 0.975 shares of AAPL @ ~$342.01 = $333.33 (33.3% of capital) + ~$0.17 entry cost
- BUY/HOLD 0.709 shares of AMGN @ ~$470.13 = $333.33 (33.3% of capital) + ~$0.17 entry cost
- BUY/HOLD 0.851 shares of TSLA @ ~$391.54 = $333.33 (33.3% of capital) + ~$0.17 entry cost

## Placebo (best finalist, random picks, same turnover structure)

100 draws: median validate excess +18.65pp, p95 +34.96pp; actual +43.62pp (99th percentile).

## Context: just owning the best universe

Equal-weight daily-rebalanced buy-and-hold of the 19 names in `nasdaqseed` (no costs, no timing): excess +30.05pp train, +8.37pp validate, +12.17pp test. This universe is today's winners chosen with hindsight (survivorship/selection bias at maximum), so most of the finalist excess is universe selection, not the momentum timing. The placebo above says the same: random picks in this universe already beat SPY by a wide margin.


## Verdict

A momentum finalist clears +5pp excess on validate AND the test fold MECHANICALLY — but this is not adoption evidence: the winning universe is a hindsight list of today's winners (see Context + placebo), the test fold was seen in the prior search, and drawdowns are far deeper than SPY. Paper-trade / forward-test only; do not size real money on this backtest.

## Honest-universe check

Every stock universe here is a hindsight list (today's pair names,
quality producers, seeds, cached names), so stock-universe excess is
inflated by selection. The cleanest universe is sector ETFs + QQQ
(no survivorship): best sector-ETF trial by selection score was dual
momentum SPY/QQQ, train +1.91pp / validate +4.72pp — below the +5pp
hurdle before even reaching the test fold. Best non-seed stock config
(broad cached names, top-3 quarterly 9m momentum): train +34.92pp /
validate +38.63pp / test +10.15pp, but `broad` is also a hindsight
cache of names that survived to 2026. Conclusion: momentum timing on
a clean universe does not clear +5pp; the apparent clears come from
owning concentrated today's winners.
