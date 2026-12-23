# Roadmap

Phase 1 (merged): deterministic engine, scanner, backtester, CLI,
Streamlit dashboard, variants A–F, SQLite snapshots/runs, tests, docs.
Local-first, paper only, no agents, no broker.

Phase 2 (merged): fundamentals quality filter (variant G), earnings
veto (variant H, GH = both), point-in-time constituents, TSX refresh.

Visual viewer V1-V3 (this PR): Streamlit + Plotly pages — Today
(regime banner, sector treemap, candidate cards, near misses), Stock
detail (linked candle/RSI/z/IBS panes, score waterfall, quality/
earnings panel), Backtest tear sheet (equity with/without costs,
underwater + worst-5, rolling stats, monthly heatmap, sector/cash,
trade diagnostics, standalone HTML export), Signal Lab (decile
forward returns, Rank IC, event study, ablation, turnover from saved
snapshots), Compare (small multiples, risk-return, metrics heatmap,
parameter-landscape view for future sweep CSVs), Learn (slider
playground, anatomy of a trade, glossary). Linked sidebar parameters,
question titles + takeaways + raw-data expanders, colorblind-safe
palette, deterministic DEMO mode for offline exploration. Pure chart
builders in charts.py, pure analytics in analytics.py; backtest output
gained per-day holdings/turnover/costs/sector-exposure series.
Next: Phase 3.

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

Acceptance met: a friend can open Today, name the top candidate and
why, open its chart and point to the stretch, then open a backtest
and say whether it beat the benchmark and what the worst drawdown
felt like — in DEMO mode before any download, or on real caches.
Signal follow-through (formerly a Phase 3 issue) is delivered here
as the Signal Lab; paper-trade/leaderboard remain Phase 3.

## Phase 3 — Friends, paper trades, leaderboard (next)

### Issue: Paper-trade tracking per friend
Record paper entries/exits per owner (storage table exists), mark to
market from cached prices, show per-owner and per-variant results.
Acceptance: trades are append-only, results show expectancy/drawdown/R
multiples vs benchmark, nobody can edit history.

### Issue: Shared leaderboard + idea cards
Each signal/idea carries owner, thesis, invalidation, and timestamp;
leaderboard ranks variants and people on expectancy and drawdown, not
win rate. Acceptance: immutable timestamps, ownership disclosure field,
exportable summary for the group chat.

### Issue: Signal follow-through report ✅ (delivered in viewer V3)
For every saved snapshot, report 1/3/5/10-day forward returns of ranked
candidates (taken or not). Acceptance: Rank IC over time, hit rate by
score decile, no look-ahead in forward windows. Done in Signal Lab.

## Phase 4 — Scheduled scans and alerts

### Issue: Daily scheduled scan
Run the scan after market close on a schedule (local cron/Task Scheduler
first), save the snapshot, and produce a short digest. Acceptance:
idempotent per date, failures are loud, digest fits in a group-chat message.

### Issue: Alerts for exits and new top candidates
Notify only on material events: exit triggers on paper positions, new
top-ranked candidates, regime flips. Acceptance: no routine no-news
pings; alert contains score, reasons, and risk flags.

## Phase 5 — Research extras

### Issue: vectorbt parameter sweeps (optional extra)
Sweep RSI/z-score thresholds and exit rules with walk-forward validation.
Acceptance: sweeps never touch the out-of-sample window used for final
comparison; results recorded with config hashes; Commons Clause noted.

### Issue: QuantStats tear sheets (optional extra)
Generate HTML tear sheets for saved runs. Acceptance: core metrics remain
ours; tear sheet is an export, not a dependency of the engine.

### Issue: Pairs / spread mean reversion (new strategy family)
Cointegration-based pairs as a separate sleeve with its own rules and
track record — not blended into Mean Reversion Buyer. Acceptance: own config,
own backtest path, own docs page.

## Non-goals (all phases, until explicitly revisited)

- Live/broker trading or auto-trading of any kind.
- LLM agents in the signal path. Explanations stay deterministic strings.
- Short selling (the mirror side has squeeze/borrow risks and weaker
  evidence; revisit only with data).
- Pooling money or managing anyone else's account.
