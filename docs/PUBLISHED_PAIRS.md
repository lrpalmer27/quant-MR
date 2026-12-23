# Published matched pairs — skeptic check

45 matched pairs sourced from published research / online sources that
explicitly call the two companies a pair, closest peers, or direct
rivals — **not** pairs found by this app's discovery scan. The app
validates them; it does not eliminate them. Paper/research only.

- **Watchlist tier (12)** — definitely good: published twin *and* passes
  the app's frozen formation gates (corr > 0.4, half-life 5–60d,
  beta 0.5–2.0, variance ratio ≤ 1.1, trailing 252d) on 2026-12-23.
  These are also in `config/watchlist.csv`
  (`source=published-research`, `status=tracked`), so
  they are tracked on the main Watchlist page (42 pairs total).
- **Skeptic tier (18)** — solid published pairs, validation mixed or
  borderline, or a factor duplicate of a watchlist pair.
- **Speculative tier (15)** — published, but break risk is the point.
  Skeptic + speculative (33) are in `config/candidate-pairs.csv`
  (`status=explore`, `source=published-research`, citation in the note),
  so they appear in the Explore pool / skeptic check with no code
  change, and can be promoted to tracked in one click.

Validation snapshot 2026-12-23 (yfinance adjusted close; the page
recomputes live from the price cache). Note how many pairs pass at
252d and trend at 756d — published ≠ currently cointegrated, which
is exactly why validation labels rather than deletes. Two textbook
twins fail outright despite corr ~0.87: ADP/PAYX and DHI/LEN have
no snap-back (half-life effectively infinite) — trending spreads.

## On the main Watchlist (12)

| Pair | Group | Corr 252d | Half-life 252d | Beta | z | Gates | Corr/HL 756d | Source |
|---|---|---|---|---|---|---|---|---|
| XOM/CVX | Energy majors | 0.88 | 11d | 0.96 | -1.92 | pass | 0.84 / 43d | [Risks 2023, Diversification Framework for Multiple Pairs Trading](https://mdpi-res.com/d_attachment/risks/risks-11-00093/article_deploy/risks-11-00093.pdf?version=1684235559) |
| GS/MS | Banks | 0.88 | 14d | 0.98 | -0.36 | pass | 0.87 / 24d | [Risks 2023 (same paper)](https://mdpi-res.com/d_attachment/risks/risks-11-00093/article_deploy/risks-11-00093.pdf?version=1684235559) |
| SPGI/MCO | Ratings | 0.88 | 24d | 0.95 | +1.82 | pass | 0.86 / 67d | [Moody's profile, akta.pro](https://akta.pro/company-profiles/0007xph/moody-s) |
| EFX/TRU | Credit bureaus | 0.87 | 29d | 0.85 | -0.05 | pass | 0.76 / 73d | [Equifax comps, Baseline](https://baseline.a5labs.com/app/company/EFX.US/comps) |
| MAR/HLT | Hotels | 0.83 | 10d | 0.93 | +1.01 | pass | 0.85 / 50d | [Hilton competitive analysis, KoalaGains](https://koalagains.com/stocks/NYSE/HLT/competition) |
| UPS/FDX | Logistics | 0.71 | 31d | 0.73 | +0.96 | pass | 0.60 / 213d | [This Trade Can't Miss, Motley Fool](https://www.fool.com/investing/general/2010/06/10/this-trade-cant-miss.aspx?v=523201504) |
| LMT/RTX | Defense | 0.70 | 25d | 0.85 | +0.45 | pass | 0.49 / 138d | [Nova SBE pairs-trading work project 2024](https://run.unl.pt/bitstream/10362/175552/1/FALL24_55829_Individual_Submission.pdf) |
| ETN/CMI | Industrials | 0.75 | 45d | 0.89 | +0.88 | pass | 0.65 / 198d | [J. Business Economics and Management 2026](https://journals.vilniustech.lt/index.php/JBEM/article/download/25746/13398) |
| RY.TO/BMO.TO | Canadian banks | 0.84 | 11d | 0.67 | +1.39 | pass | 0.62 / 59d | [Macroaxis Canadian bank competition](https://www.macroaxis.com/competition/BNS.TO,TD.TO,BMO.TO,RY.TO,NA.TO) |
| T/VZ | Telecom | 0.78 | 50d | 0.86 | -1.39 | pass | 0.75 / 218d | [Pair Trades, InvestorPlace](https://investorplace.com/2011/03/pair-trades-dell-hpq-vz-t-jnpr-csco/) |
| MO/BTI | Tobacco | 0.60 | 29d | 0.59 | +1.67 | pass | 0.55 / 93d | [Altria competitors, GNG Research](https://www.gngresearch.com/stock/MO/competitors/) |
| CME/ICE | Exchanges | 0.54 | 14d | 0.52 | -0.09 | pass | 0.46 / 126d | [ICE competitors, GNG Research](https://www.gngresearch.com/stock/ICE/competitors/) |

## Skeptic check only (18)

| Pair | Group | Corr 252d | Half-life 252d | Beta | z | Gates | Corr/HL 756d | Source |
|---|---|---|---|---|---|---|---|---|
| SHEL/BP | Energy majors | 0.83 | 22d | 0.66 | +1.93 | pass | 0.80 / 50d | [Cointegration Chronicles, FasterCapital](https://fastercapital.com/content/Cointegration--Cointegration-Chronicles--Unveiling-the-Secret-of-Successful-Pairs-Trading.html) |
| SU.TO/CVE.TO | Canadian energy | 0.86 | 61d | 0.69 | +1.09 | fail | 0.82 / 105d | [Cenovus competitors, GNG Research](https://www.gngresearch.com/stock/CVE/competitors/) |
| JPM/BAC | Banks | 0.79 | 74d | 0.78 | +1.59 | fail | 0.77 / 75d | [Fintiq pairs trading presets](https://www.fintiq.uk/pairs-trading.html) |
| BMO.TO/BNS.TO | Canadian banks | 0.77 | 29d | 0.82 | -1.04 | pass | 0.59 / 37d | [BMO vs Scotiabank, CorpDigest](https://corpdigest.com/compare/bmo-vs-scotiabank) |
| ADP/PAYX | Payroll | 0.87 | ∞ | 0.78 | +2.54 | fail | 0.84 / 392d | [ADP Alternatives, BestFirms](https://www.bestfirms.org/adp-alternatives/) |
| DHI/LEN | Homebuilders | 0.88 | 354d | 0.79 | +2.36 | fail | 0.89 / ∞ | [Lennar vs D.R. Horton, Motley Fool](https://www.fool.com/coverage/better-buy/2026/05/29/lennar-vs-dr-horton-which-consumer-stock-is-a-better-buy-in-2026/) |
| TJX/ROST | Off-price retail | 0.63 | 44d | 0.56 | +0.32 | fail | 0.64 / 156d | [J. Business Economics and Management 2026](https://journals.vilniustech.lt/index.php/JBEM/article/download/25746/13398) |
| PH/IR | Industrials | 0.66 | 21d | 0.54 | -0.47 | pass | 0.69 / 416d | [J. Business Economics and Management 2026](https://journals.vilniustech.lt/index.php/JBEM/article/download/25746/13398) |
| STZ/TAP | Beer | 0.60 | 18d | 0.62 | +1.43 | pass | 0.54 / 120d | [Molson Coors profile, akta.pro](https://akta.pro/company-profiles/0000fji/molson-coors) |
| PGR/ALL | Personal insurance | 0.72 | 41d | 0.73 | -0.81 | fail | 0.70 / 471d | [Progressive Deep Dive, MoatMap](https://moatmap.ai/deep-dive/PGR) |
| AON/WTW | Insurance brokers | 0.70 | 111d | 0.65 | -1.55 | fail | 0.64 / 59d | [Aon profile, Umbrex](https://umbrex.com/resources/profiles-of-the-top-consulting-firms/overview-profile-and-history-of-aon-consulting-services/) |
| FTS.TO/H.TO | Canadian utilities | 0.79 | 67d | 0.70 | +1.21 | fail | 0.70 / 59d | [Fortis summary, StockSummarizer](https://stocksummarizer.com/summaries/2026-11-04-fts-fortis-32b-plan/) |
| RCI-B.TO/BCE.TO | Canadian telecom | 0.50 | 15d | 0.70 | +3.58 | pass | 0.44 / 143d | [Rogers competitive analysis, KoalaGains](https://prod.koalagains.com/stocks/TSX/RCI.B/competition) |
| USB/TFC | Banks | 0.89 | 50d | 0.82 | +1.17 | pass | 0.84 / 61d | [Fintiq pairs trading presets](https://www.fintiq.uk/pairs-trading.html) |
| AMAT/LRCX | Semi equipment | 0.93 | 19d | 0.87 | +1.03 | pass | 0.92 / 229d | [Lam Research competitors, Hudson Labs](https://www.hudson-labs.com/research/lam-research-competitors-lrcx-vs-amat-klac-in-2026) |
| DAL/UAL | Airlines | 0.91 | 39d | 0.72 | +1.25 | pass | 0.89 / 149d | [Risks 2023; arXiv OU pairs trading](https://arxiv.org/html/2412.12458v1) |
| CSX/NSC | Rails | 0.81 | 38d | 0.85 | +0.45 | pass | 0.76 / 81d | [CSX vs NSC comparison, BusinessQuant](https://businessquant.com/compare/csx-vs-nsc/) |
| F/GM | Auto OEM | 0.63 | 27d | 0.66 | -1.60 | pass | 0.63 / 106d | [Lecture 23 Pairs Trading, Skiena (Stony Brook)](https://www3.cs.stonybrook.edu/~skiena/691/lectures/lecture23.pdf) |

## Speculative (15)

| Pair | Group | Corr 252d | Half-life 252d | Beta | z | Gates | Corr/HL 756d | Source |
|---|---|---|---|---|---|---|---|---|
| HIG/AIG | P&C insurance | 0.59 | 10d | 0.51 | -1.26 | pass | 0.64 / 82d | [J. Business Economics and Management 2026](https://journals.vilniustech.lt/index.php/JBEM/article/download/25746/13398) |
| NVDA/AMD | Semis | 0.53 | 129d | 0.36 | -1.51 | fail | 0.55 / 325d | [Risks 2023](https://mdpi-res.com/d_attachment/risks/risks-11-00093/article_deploy/risks-11-00093.pdf?version=1684235559) |
| QCOM/AVGO | Semis | 0.41 | 17d | 0.48 | -0.86 | fail | 0.49 / 212d | [Fintiq pairs trading presets](https://www.fintiq.uk/pairs-trading.html) |
| LLY/NVO | GLP-1 pharma | 0.23 | 55d | 0.17 | +1.51 | fail | 0.32 / 944d | [Pharmaceutical Stocks, FXPulses](https://fxpulses.com/learn/pharmaceutical-stocks-eli-lilly/) |
| AAPL/MSFT | Mega tech | 0.22 | 22d | 0.16 | +0.93 | fail | 0.35 / 183d | [Atlantis Press 2023](https://www.atlantis-press.com/article/125982558.pdf) |
| DELL/HPQ | PC hardware | 0.40 | 43d | 0.70 | -0.11 | pass | 0.46 / 257d | [Pair Trades, InvestorPlace](https://investorplace.com/2011/03/pair-trades-dell-hpq-vz-t-jnpr-csco/) |
| HGV/MGM | Vegas/leisure | 0.39 | 19d | 0.40 | -0.13 | fail | 0.48 / 28d | [PairTrade Finder famous pairs test](https://pairtradefinder.com/blog/famous-stock-pairs-that-lose-money/) |
| COST/BJ | Warehouse clubs | 0.53 | 12d | 0.35 | +1.65 | fail | 0.42 / 26d | [COST vs BJ, BusinessQuant](https://businessquant.com/compare/cost-vs-bj/) |
| CMG/CAVA | Fast casual | 0.50 | 54d | 0.35 | +1.33 | fail | 0.44 / 61d | [Cava vs Chipotle, Motley Fool](https://www.fool.com/coverage/better-buy/2026/11/09/cava-vs-chipotle-mexican-grill-which-stock-is-a-better-buy/) |
| ISRG/MDT | Medtech robotics | 0.47 | 35d | 0.67 | -0.43 | pass | 0.35 / 64d | [Intuitive vs Medtronic, Zacks via TradingView](https://www.tradingview.com/news/zacks:5c6f05817094b:0-intuitive-surgical-vs-medtronic-which-robotics-stock-is-the-better-buy/) |
| WCN/GFL | Waste | 0.45 | 15d | 0.38 | +1.55 | fail | 0.47 / 38d | [GFL competitors, GNG Research](https://www.gngresearch.com/stock/GFL/competitors/) |
| ORLY/GPC | Auto parts | 0.41 | 44d | 0.32 | -0.21 | fail | 0.41 / 96d | [Genuine Parts competitors, MarketsDigant](https://markets.digantdc.com/stock/gpc/) |
| MA/AXP | Card networks | 0.50 | ∞ | 0.44 | +2.36 | fail | 0.54 / 79d | [Mastercard competitors, Hudson Labs](https://www.hudson-labs.com/research/mastercard-competitors-ma-top-peers-in-2026) |
| CAT/DE | Heavy equipment | 0.44 | 172d | 0.57 | -1.71 | fail | 0.48 / 157d | [Dragonfly Capital CAT/DE](https://dragonflycap.com/nothing-beats-a-deere-except-maybe-a-caterpillar/) |
| GIS/POST | Cereal | 0.42 | 36d | 0.42 | +0.43 | fail | 0.45 / 89d | [General Mills profile, akta.pro](https://akta.pro/company-profiles/00002x8/general-mills) |

Full why-matched / break-risk notes per pair: `config/published-pairs.csv`.
Promotion from skeptic/speculative to the Watchlist is a user click
on the Find new pairs page — the app never auto-promotes or deletes.
