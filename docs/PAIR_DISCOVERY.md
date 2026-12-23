# Pair discovery — checking for new matched pairs (exploratory)

Mean Reversion Buyer trades/checks the 30 pre-registered value-producer
pairs (Phase 3). Pair discovery answers a different question: *are there
new matched pairs worth looking at?* It proposes candidates; it never
promotes them. A discovered pair is a hypothesis, not a finding.

## Why so many safeguards?

Scanning combinations is a multiple-testing machine. Test enough pairs and
some will look cointegrated purely by luck — that is exactly how fake
edges are manufactured. So discovery is constrained and self-incriminating:

- **Universe:** only quality-producer screen **pass** names
  (`config/discovery-universe.csv`, snapshot of the 2026-12-23 screen:
  48 pass / 21 watch / 8 fail). Watch names only with `--include-watch`,
  labelled in output. Fail names never.
- **Same economic grouping only** (beverages with beverages, waste with
  waste). No cross-group statistical marriages.
- **Liquidity/history gates:** ≥200 formation observations, price ≥ $5,
  thinner-leg average dollar volume ≥ $5M/day.
- **The 30 pre-registered pairs** (`config/preregistered-pairs.csv`) are
  excluded from "new" output. Overlap is reported separately as a sanity
  check: does discovery re-find pairs humans already registered?
- **Denominator printed first:** combinations tested / passed / pass rate,
  plus a date-shuffle placebo estimate of how many gate-passers chance
  alone surfaces. Read any candidate list against that, not against zero.
- **Trial counting:** every scan appends a `kind="exploration"` entry to
  the Skeptic trial ledger (`data/trial_ledger.jsonl`), recording config
  hash, universe size, and combinations tested = the honest N for later
  Skeptic multiple-testing corrections.
- **Exploratory label everywhere.** Nothing is added to the tradable pair
  list automatically.

## Scoring (formation window, trailing 252 trading days, no lookahead)

Gates (frozen in `config/pair-discovery.yaml`, matching Phase 3 pair
qualification where applicable):

- Daily return correlation > 0.4
- Log-ratio spread OU half-life 5–60 days (AR(1) proxy, numpy/pandas only)
- Beta of leg A on leg B within 0.5–2.0 (hedge-ratio sanity)
- Variance ratio (5d) ≤ 1.1 (spread not obviously a random walk)

Ranking score (0–100) blends correlation, half-life closeness to ~20d,
stationarity strength, beta closeness to 1, thinner-leg liquidity, and
stability across both halves of the formation window (one-half-only =
**fragile** flag). Every component is printed in the JSON/CSV artifact.
Current spread z-score and which leg is the laggard are shown for
information only and are deliberately **not** scored — ranking by stretch
would turn discovery into dip-chasing.

## Confirmation protocol

A candidate graduates only after:

1. Re-qualifying on a later, untouched formation window (next quarterly
   re-formation; the report prints the earliest confirmation date), and/or
2. Paper-signal tracking showing the spread actually converges after
   signals, net of costs.

Until then it stays exploratory. Changing gates/weights after seeing scan
output makes the run exploratory-on-exploratory; the logged config hash
makes any change visible.

## Usage

```bash
dipbuyer pairs-discover --demo          # synthetic, labelled, offline
dipbuyer pairs-discover                 # real prices (cache-first download)
dipbuyer pairs-discover --include-watch --top 15
dipbuyer pairs-discover --offline       # price cache only
```

Artifacts: `data/pair_discovery/<formation-end>.json` (+ `.csv` of
candidates), trial-ledger entry in `data/trial_ledger.jsonl`. `--no-save`
skips both (and therefore skips trial counting — use sparingly).

## Caveats

- Universe is today's screen pass list: survivorship bias (names that
  failed/delisted earlier are absent). The screen snapshot itself uses
  current fundamentals, not point-in-time — fine for proposing today's
  candidates, not for backtesting them.
- Formation statistics describe the past window. Correlation and
  half-life decay; structural breaks (M&A, regulation, business-mix
  drift) kill pairs that statistics loved.
- The placebo shuffles each name's returns independently, destroying
  genuine linkage; it estimates chance gate-passers under independence,
  which understates false positives when whole groupings share a factor.
- Viewer hook: `dipbuyer.pair_discovery.discover_pairs` returns a plain
  dict, so a viewer/Pages panel can render the same report later
  (one workflow, two speeds). No viewer page yet — `app.py` is being
  redesigned concurrently.
- Integration note for the main agent: when Phase 3 (`pairs.py`,
  producer screen) merges, point discovery at its universe/pairs files
  instead of the snapshot CSVs in `config/`; gates already match Phase 3
  qualification, and scan entries already land in the Skeptic ledger.
