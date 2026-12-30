# Moonshot studies — beat the S&P 500 by +10-20pp/year?

Logan asked for a moonshot. Honest answer first: **+10-20pp/year sustained
excess has only ever come from leverage, concentration, or selling tail
risk — and every version carries -50% to -90% drawdowns.** The last
15 years (one long bull market, falling/low rates until 2022) flattered
leveraged equity enormously. One family clears +10pp on the 2023-latest
test fold in our data — leveraged Nasdaq trend (Bitcoin trend slipped
to +9.9pp on the 2026-12-29 re-run) — and
both are currently sitting in T-bills under their own rules.

## Research review

- **Leveraged ETF trend (Gayed & Bilello, "Leverage for the Long Run",
  2016 Dow Award):** hold leveraged equity only above the 200-day
  average, T-bills below; volatility below the average runs ~2x higher,
  which is when daily-reset leverage decays fastest. Later reviews note
  the original omitted financing costs and that returns below the
  average have been positive since 1990 (V-shaped sell-offs), so the
  gate is insurance, not magic. Simulated 3x Nasdaq with the rule still
  lost ~95% in 2000-03. Sources:
  https://docs.cmtassociation.org/dow-award/2016-gayed-bilello.pdf ·
  https://directional-advisors.com/research/leverage-for-the-long-run-revisited/ ·
  https://www.tessarumcapital.com/blog/tqqq-strategy ·
  https://levelbox.ai/lab/tqqq-200-day-rule
- **HFEA leveraged risk parity (55% UPRO / 45% TMF quarterly):**
  compounded ~38%/yr 2010-21 while stock/bond correlation was negative,
  then -64% in 2022 and -71% peak-to-trough when both fell together;
  still ~40% below its 2021 peak years later. The whole strategy is a
  bet on negative stock-bond correlation. Sources:
  https://summitward.com/learn/hedgefundie-excellent-adventure-correlation-bet ·
  https://conf-zone.com/en/strategy/questions/hfea-upro-tmf
- **Lifecycle leverage (Ayres & Nalebuff):** young savers levering ~2x
  early, delevering with age, beat 100% stocks in most historical
  cohorts *if borrowing is cheap* (break-even ~T-bills+5pp); worst
  outcomes are worse and margin calls are real. Relevant at 25 with
  $1k tickets, but it targets lifetime wealth, not +10pp/yr.
  https://summitward.com/learn/lifecycle-investing-leverage
- **Crypto trend:** BTC 200DMA cut worst drawdown in every cycle
  (-64% vs -77% etc.) but beating buy-hold depends on start date;
  most crossings are whipsaw noise. Sources:
  https://cyclesolved.com/learn/does-the-200-day-moving-average-work/ ·
  https://aiquantguide.com/en/research/200-day-moving-average/
- **PEAD (earnings drift):** classic ~18%/yr gross long-short (Bernard
  & Thomas 1989), decayed since; transaction costs consume 70-100% of
  profits in the illiquid names where it lives. Skipped here: our
  earnings cache has dates, no surprise (SUE) history.
  https://www.edgepedia.org/post-earnings-announcement-drift ·
  https://ideas.repec.org/a/taf/ufajxx/v65y2009i4p18-32.html
- **Short volatility:** variance risk premium is real and documented;
  XIV turned $1 into ~$60 (2010-18) then lost ~96% in one afternoon
  (Feb 5 2018) and was terminated. SVXY halved its leverage after
  losing ~90%. The smooth income and the blow-up are the same trade.
  https://www.quantillions.com/insights/volatility-risk-premium-insurance-2026-08 ·
  https://www.equationseries.com/blog/xiv-volmageddon-explained/
- **Small-cap value (AVUV etc.):** expected premium ~2-3pp at best,
  negative for long stretches since 2007 — a tilt, not a moonshot.
  https://overengineeredfi.com/small-cap-value-evidence-vs-hype/
- **Concentrated momentum:** spectacular in hindsight universes
  (today's winners), ordinary in honest ETF universes — see our
  momentum search (docs/MOMENTUM.md).

## Our studies (fixed rules, 24 variants logged)

Bar +10pp excess CAGR/yr vs SPY total return. Folds train 2010-19 /
validate 2020-22 / test 2023-latest (test seen in earlier searches).
Costs on turnover. Start dates vary by fund inception (labelled in app).

| Study | Variant | Train pp | Validate pp | TEST pp | CAGR | Max DD | Worst yr | Sharpe | $1k→ |
|---|---|---|---|---|---|---|---|---|---|
| lev_trend | TQQQ buy-hold (control) | +34.7 | -15.8 | +41.7 | 38.9% | -82% | -79% | 0.85 | $263,226 |
| conc_momentum | Nasdaq-seed top3 6m (HINDSIGHT universe) | +29.0 | +24.1 | +31.1 | 42.5% | -48% | -31% | 1.16 | $405,441 |
| lev_trend | TQQQ trend150 | +16.8 | +25.2 | +23.2 | 33.8% | -55% | -32% | 0.87 | $139,021 |
| lev_trend | TQQQ trend200 | +10.2 | +19.4 | +17.5 | 27.5% | -56% | -43% | 0.76 | $61,653 |
| crypto | BTC buy-hold (control) | +18.5 | +26.2 | +11.5 | 52.5% | -83% | -74% | 0.97 | $155,429 |
| crypto | BTC 200DMA | +29.7 | +37.1 | +9.9 | 61.0% | -64% | -48% | 1.16 | $298,446 |
| lev_trend | QLD trend200 | +2.0 | +13.8 | +9.4 | 19.7% | -43% | -31% | 0.73 | $20,935 |
| lev_trend | UPRO trend200 | +5.4 | +4.0 | +4.9 | 18.9% | -52% | -40% | 0.67 | $18,747 |
| crypto | BTC 200DMA vol-cap 40% | +17.3 | +24.7 | +4.6 | 44.0% | -43% | -18% | 1.25 | $78,246 |
| hfea | HFEA 70/30 quarterly | +20.0 | -10.0 | +4.2 | 24.1% | -67% | -62% | 0.82 | $39,011 |
| lev_trend | TQQQ trend200 half-size | +0.6 | +10.2 | +4.1 | 17.0% | -32% | -23% | 0.78 | $14,226 |
| vol_target | Vol-target 25% max 3x ungated | +7.2 | +2.4 | +1.2 | 18.7% | -32% | -26% | 0.78 | $18,291 |
| lev_trend | SSO trend200 | +0.2 | +2.0 | -0.5 | 14.1% | -38% | -28% | 0.68 | $9,388 |
| short_vol | SVXY buy-hold (control) | -1.3 | -11.4 | -1.3 | 10.1% | -95% | -92% | 0.54 | $4,195 |
| conc_momentum | Sector ETF top5 12m (honest universe) | -1.7 | +6.8 | -3.5 | 13.1% | -31% | -7% | 0.82 | $8,068 |
| hfea | HFEA 55/45 UPRO/TMF quarterly | +18.0 | -14.5 | -5.2 | 19.9% | -71% | -64% | 0.77 | $21,594 |
| vol_target | Vol-target 20% max 2x trend-gated | -1.0 | +0.9 | -5.7 | 12.0% | -25% | -18% | 0.72 | $6,843 |
| vol_target | Vol-target 15% max 1.5x trend-gated | -3.7 | -0.7 | -7.6 | 9.7% | -19% | -13% | 0.75 | $4,807 |
| hfea | HFEA 55/45 monthly | +16.5 | -15.9 | -8.0 | 18.1% | -71% | -63% | 0.73 | $16,797 |
| short_vol | SVXY only when SPY > SMA200 | -10.9 | -5.9 | -8.9 | 8.0% | -94% | -91% | 0.50 | $3,141 |
| short_vol | 25% SVXY / 75% BIL monthly | -4.6 | -6.2 | -11.1 | 7.8% | -30% | -26% | 0.66 | $3,066 |
| conc_momentum | Sector ETF top3 6m (honest universe) | -1.7 | +14.0 | -13.9 | 11.9% | -31% | -10% | 0.73 | $6,756 |
| crypto | BTC/ETH dual momentum | -8.5 | +98.0 | -15.2 | 36.6% | -66% | -31% | 0.84 | $16,376 |
| crypto | ETH 200DMA | -16.6 | +142.2 | -32.7 | 22.9% | -68% | -30% | 0.65 | $6,358 |

## Verdict

- **Clear +10pp on test:** TQQQ trend150/200 (+23.2/+17.5pp, maxDD
  -55/-56%). BTC 200DMA slipped to +9.9pp (maxDD -64%) on the
  2026-12-29 re-run — just under the bar. TQQQ buy-hold and
  Nasdaq-seed momentum also clear but are ruin/hindsight controls.
- **Fail:** HFEA (2022 regime break, test -5pp), short vol (test
  negative, -95% maxDD), vol-target leverage (too timid / whipsaw),
  honest concentrated momentum (test negative), PEAD (no data).
- **Current signal (2026-12-29 re-run, data through Dec 28):** trend
  gates are OFF — TQQQ/BTC studies sit in BIL (ticket: 10.948 sh BIL
  = $1,000). The moonshot says do nothing right now.
- None of this is adoption evidence: one bull-market era, test fold
  previously seen, survivorship in stock universes. Paper-track the
  TQQQ-trend and BTC-trend tickets forward; size any real version so
  a -60% drawdown is survivable.

Run: `dipbuyer moonshot [--study lev_trend|hfea|crypto|conc_momentum|short_vol|vol_target]`
App: six "Moonshot: ..." tabs. Research/paper only.
