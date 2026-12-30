# Can we beat the S&P 500 by 5%?

Hurdle: excess CAGR >= +5pp/year vs S&P 500 total return (SPY adjusted proxy), after costs, out-of-sample. Do-nothing = 100% SPY buy-and-hold.
Re-run 2026-12-29 with refreshed data (US closes through 2026-12-28, TSX through 2026-12-29); same rules/thresholds, no retuning.

## Method

- Recursive coordinate descent over picks (pair sets), buy/sell levels (entry/exit/break z, time stop), qualification gates (correlation, half-life), confirmation, sizing (max positions, weight, overlay fraction), sleeve (pairs/dip/both), mode (SPY-core overlay / plain cash / market-neutral), dip thresholds, and regime gate. One dimension at a time, keep improvements, repeat rounds.
- Folds: train 2010-2019, validate 2020-2022, TEST 2023-latest locked until <=5 finalists were chosen on train+validate only. Selection score = min(train, validate) excess + 0.1 x sum (consistency-first, so one freak fold cannot win); constraints: >=100 trades train+validate, validate max drawdown no worse than SPY +10pp, cost x2 validate excess > 0.
- Trials evaluated and logged: 968 (trial ledger + results CSV; denominator visible).
- Signal close t, fill open t+1; overlay switches pay costs on both legs; costs from config/costs.yaml. Confirmation = dividend-yield spread + 200d veto (earnings-unfiltered in the sweep). Survivorship bias: today's pair list.

## Do-nothing (100% SPY)

| Fold | SPY CAGR | Max DD |
|---|---|---|
| train | 13.3% | -20.1% |
| validate | 7.3% | -32.0% |
| test | 19.4% | -19.8% |

## Finalists (chosen without the test fold)

| Config | Train excess | Validate excess | TEST excess | Validate maxDD | Trades | Cost x2 val | Clears +5pp? |
|---|---|---|---|---|---|---|---|
| pairs/overlay pairs=tracked42 z 2.25->0.75 time60 break4 corr>0.4 hl10-60 conf=0 max10x33% tilt<=100% dipRSI10/z-1.5/mom1 regime=off | +15.94pp | +17.22pp | -9.15pp | -25.4% | 271 | +15.66pp | no |
| pairs/overlay pairs=tracked42 z 2.25->1 time60 break0 corr>0.4 hl10-120 conf=0 max10x33% tilt<=100% dipRSI10/z-1.5/mom1 regime=core_cash | +14.49pp | +21.11pp | -9.73pp | -22.5% | 287 | +19.53pp | no |
| pairs/overlay pairs=tracked42 z 2.25->0.75 time60 break4 corr>0.4 hl10-60 conf=0 max10x33% tilt<=100% dipRSI10/z-1.5/mom1 regime=core_cash | +16.74pp | +14.79pp | -16.82pp | -25.0% | 268 | +13.38pp | no |
| pairs/overlay pairs=tracked42 z 2.25->1 time60 break0 corr>0.4 hl10-120 conf=0 max10x33% tilt<=100% dipRSI10/z-1.5/mom1 regime=off | +14.41pp | +20.40pp | -8.62pp | -23.5% | 287 | +18.83pp | no |
| both/overlay pairs=prereg30 z 2->1 time40 break4.5 corr>0.3 hl10-120 conf=0 max10x33% tilt<=100% dipRSI10/z-1/mom1 regime=off | +14.42pp | +19.17pp | -8.53pp | -25.6% | 668 | +15.74pp | no |

## Best finalist detail

`pairs/overlay pairs=tracked42 z 2.25->0.75 time60 break4 corr>0.4 hl10-60 conf=0 max10x33% tilt<=100% dipRSI10/z-1.5/mom1 regime=off`

| Regime | CAGR | SPY CAGR | Excess | Max DD |
|---|---|---|---|---|
| 2010-15 | 23.9% | 12.8% | +11.01pp | -14.2% |
| 2016-19 | 38.6% | 14.7% | +23.85pp | -21.0% |
| 2020-22 | 24.5% | 7.3% | +17.22pp | -25.4% |
| 2023-latest | 10.2% | 19.4% | -9.15pp | -18.3% |

Plateau (neighbour validate excess pp): [3.4, 12.78, 11.78, 19.86, 17.65, 20.41, 17.22, 17.22, 6.16]
Cost x3 validate excess: +14.13pp. Total cost drag over full run: 18.0% of capital (cumulative).

Example at $1,000: BUY 3.261 shares of KMB @ ~$101.20 = $330.00 (33% tilt) + ~$0.33 entry costs, funded by selling SPY (signal 2026-12-22, pair).

## Placebo (best finalist, signal days shifted)

100 draws: median validate excess +1.51pp, p95 +13.39pp; actual +17.22pp (98th percentile).

## Context: just owning the tracked names

Equal-weight buy-and-hold of the 76 tracked-pair names (daily rebalanced, no costs): excess +3.82pp train, +6.58pp validate, -5.58pp test. Much of the search's train/validate excess is owning today's survivorship-biased quality names, not timing; the same names lag badly in the test fold.

## Verdict

No config clears +5pp excess CAGR on validate AND the locked test. Best finalist validate excess +21.11pp, best test excess -8.53pp. In-sample-only winners in the trial log are exploratory / overfit-risk, not adoption evidence. Closing a 5pp gap honestly would need leverage on a genuinely positive-excess tilt, much higher concentration, or a different edge — each raises drawdown roughly in proportion.
