# Mean Reversion Buyer — roadmap

Phase 1 (merged): deterministic engine, scanner, backtester, CLI,
Streamlit dashboard, variants A–F, SQLite snapshots/runs, tests, docs.
Local-first, paper only, no agents, no broker.

Phase 2 (merged): fundamentals quality filter (variant G), earnings
veto (variant H, GH = both), point-in-time constituents, TSX refresh.

Visual viewer V1-V3 + clarity redesign: one question per page
(Start here / Buy candidates today / Check one stock / Would this have
worked? / Is the ranking real? / Which version is best? / Pairs:
laggard vs leader / How it works), answer first, max three tiles, one
main chart, depth behind Show details. Headline benchmark is S&P 500
total return everywhere; QQQ/XIC/XLP secondary only. Costs are the
versioned effective-dated config/costs.yaml model, recorded on runs.
Next: Phase 4 (friends/paper/leaderboard).

Each phase below is written as future GitHub issues with acceptance
criteria. Build in order; each phase should stay usable on its own.

## Phase 2 — Better data, fewer falling knives ✅ done

### Issue: Fundamentals quality filter ✅
Wire a real `FundamentalsProvider` (profitability, leverage, FCF) behind
the existing interface; enable `require_quality` in a new variant.
Acceptance: quality score is point-in-time (no look-ahead from restated
financials), unknown stays unknown, variant G = C + quality compared
against C out-of-sample.

### Issue: Earnings calendar veto ✅
Wire an `EarningsProvider`; enable `earnings_veto` so candidates with
earnings within 5 days are flagged/vetoed and open positions exit before
earnings. Acceptance: no fabricated dates, veto reason shown in scan
output, backtest variant comparison with/without veto.

### Issue: Point-in-time index constituents ✅
Store constituent lists with effective-date ranges and make the backtester
use the list that was current on each date. Acceptance: survivorship
warning removed only for universes with point-in-time coverage; a test
proves a delisted ticker is tradable before its removal date and not after.

### Issue: Full TSX constituent refresh ✅
Documented, repeatable way to refresh `config/universes/tsx.csv`.
Acceptance: one command or a short manual procedure in README; as_of updated.

## Visual viewer V1–V3 ✅ done

Acceptance: within 10 seconds per page, a first-time viewer can say
what question it answers and what the answer is. Signal follow-through
is delivered as Is the ranking real? (Signal Lab).

## Phase 3 — Value-producer pairs ✅ done

30 pre-registered economic pairs (`config/pairs.csv`), 77-name
quality-producer screen, walk-forward 12m formation / 6m trading,
arms A0/A1/P-LO1/P-LO2/P-MN1/P-MN2 with fair capital, borrow/cost
stress, cluster-bootstrap primary comparisons, pre-registered
adoption/kill criteria, CLI (`quality-screen`, `pairs-scan`,
`pairs-backtest`, `pairs-compare`). Verdict: **shelve for real money**
(criteria not met); monitoring/paper continues via the master
**Watchlist** main page (`config/watchlist.csv`, status
tracked/explore, one-click promote/demote) + **Find new pairs**
exploratory discovery (`dipbuyer discover`, trial-ledger counted,
candidate pool in `config/candidate-pairs.csv`). Also delivered:
signal tracking journal (Did past signals work?), Skeptic V1
noise/luck auditor, GitHub Pages snapshot (Watchlist section first,
no warning banner/tab), S&P 500 headline benchmark + versioned
cost model (`config/costs.yaml`), clarity redesign (one question
per page). Shorts are
simulated paper-only in the market-neutral arms; live short selling
remains a non-goal. Statement-based ROIC / FCF consistency deferred
(no statement provider) — v1 screen rubric kept, stated plainly.

## Phase 4 — Friends, paper trades, leaderboard (next)

### Issue: Paper-trade tracking per friend
Record paper entries/exits per owner (storage table exists), mark to
market from cached prices, show per-owner and per-variant results.
Acceptance: trades are append-only, results show expectancy/drawdown/R
multiples vs S&P 500, nobody can edit history.

### Issue: Shared leaderboard + idea cards
Each signal/idea carries owner, thesis, invalidation, and timestamp;
leaderboard ranks variants and people on expectancy and drawdown, not
win rate. Acceptance: immutable timestamps, ownership disclosure field,
exportable summary for the group chat.

### Issue: Signal follow-through report ✅ (delivered in viewer V3)
For every saved snapshot, report 1/3/5/10-day forward returns of ranked
candidates (taken or not). Acceptance: Rank IC over time, hit rate by
score decile, no look-ahead in forward windows. Done in Is the ranking real?

## Phase 5 — Scheduled scans and alerts

### Issue: Daily scheduled scan
Run the scan after market close on a schedule (local cron/Task Scheduler
first), save the snapshot, and produce a short digest. Acceptance:
idempotent per date, failures are loud, digest fits in a group-chat message.

### Issue: Alerts for exits and new top candidates
Notify only on material events: exit triggers on paper positions, new
top-ranked candidates, regime flips. Acceptance: no routine no-news
pings; alert contains score, reasons, and risk flags.

## Phase 6 — Research extras

### Issue: vectorbt parameter sweeps (optional extra)
Sweep RSI/z-score thresholds and exit rules with walk-forward validation.
Acceptance: sweeps never touch the out-of-sample window used for final
comparison; results recorded with config hashes; Commons Clause noted.

### Issue: QuantStats tear sheets (optional extra)
Generate HTML tear sheets for saved runs. Acceptance: core metrics remain
ours; tear sheet is an export, not a dependency of the engine.

### Issue: Pairs / spread mean reversion ✅ (delivered as Phase 3)
Pre-registered economic pairs (not all-pairs cointegration scan) as a
separate sleeve with own config, backtest path, CLI, viewer page, docs.

## Non-goals (all phases, until explicitly revisited)

- Live/broker trading or auto-trading of any kind.
- LLM agents in the signal path. Explanations stay deterministic strings.
- Live short selling. (Phase 3 simulates shorts paper-only in the
  market-neutral pairs arms to test whether the short leg earns its
  keep; that is measurement, not a trading permission.)
- Pooling money or managing anyone else's account.
