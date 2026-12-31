# Re-run everything with one command / one tap

Goal: refresh all the math and the website without a local session.
Same rules and thresholds every time — a re-run is a **data refresh,
never a retune**. Verdicts are recomputed honestly and may flip.

## How Logan triggers it (GitHub Actions)

One-time setup (Muse cannot push `.github/workflows/*` — the Muse
GitHub App lacks the workflows permission and GitHub rejects it 403):

1. On GitHub, open `lrpalmer27/quant-MR` → **Add file → Create new
   file**, path exactly `.github/workflows/rerun-studies.yaml`,
   branch `main`.
2. Paste the exact contents of
   [docs/rerun-studies.workflow.yaml](rerun-studies.workflow.yaml),
   commit to `main`. (That merge also triggers the normal
   publish-site run — harmless.)
3. Done once. The workflow then exists for every future re-run.

Each re-run after that:

- GitHub → **Actions → "Rerun studies" → Run workflow** → mode
  `full` (all studies) or `quick` (watchlist + moonshot + site only)
  → **Run workflow**.
- Or just ask Muse: "rerun the studies". Muse's GitHub connector
  has no workflow-dispatch tool (checked 2026-12-29: 47 tools, none
  for Actions), so Muse cannot press the button through the API —
  it will either walk you to the Run workflow tap, drive your
  browser to it, or run the same command locally and push the
  results the old way. The workflow is the preferred path: it runs
  in CI, commits, and publishes in one go.

## What runs

`scripts/rerun_all.py` — one deterministic orchestration reusing the
existing engine/CLI (no duplicate math):

1. **Download** every ticker any study needs (pairs, watchlist,
   explore/published pools, quality producers, discovery universe,
   seed universes, moonshot/sector ETFs, benchmarks — collected from
   `config/`, not from whatever happens to be cached, so CI and local
   study the same universe) into gitignored `data/cache/`, plus
   best-effort fundamentals/earnings. Fails loudly if the download
   fails, >10% of tickers are missing, or SPY/QQQ/BIL/TQQQ/BTC-USD
   are missing/stale (>10 days). It never falls back to demo and
   never publishes stale data as new — on failure the run goes red
   and the last good snapshot stays live.
2. **Watchlist scan** — all tracked pairs; opportunities go in the
   summary.
3. **Full mode only:** pairs-compare, hurdle search, momentum-search
   via the existing CLI (writes `config/*-results.json`,
   `docs/SEARCH.md`, `docs/MOMENTUM.md`; the re-run date/data-as-of
   stamp is inserted automatically).
4. **Moonshot** via the existing CLI
   (`config/moonshot-results.json`), then the generated results block
   in `docs/MOONSHOT.md` and verdict block in `README.md` are
   regenerated from the results JSONs (between
   `<!-- rerun:...:start/end -->` markers — these were hand-edited in
   the 2026-12-29 re-run; now automated).
5. **Site snapshot** built full-workflow into `results/`
   (`index.html` + `snapshot.json` + `.nojekyll`, verified exactly
   those 3, real mode).
6. **Summary** — data as-of, opportunities, moonshot gates, verdicts
   — to stdout, `results/rerun-summary.md` (not published), and the
   Actions run's step summary.

Local equivalent (same command CI runs):

```bash
python scripts/rerun_all.py                 # full
python scripts/rerun_all.py --quick         # watchlist+moonshot+site
python scripts/rerun_all.py --skip-download --quick   # cache only
python scripts/rerun_all.py --out results   # site output folder
```

## What gets committed where

| Where | What | When |
|---|---|---|
| `main` | Only `config/search-results.json`, `config/momentum-results.json`, `config/moonshot-results.json`, `docs/SEARCH.md`, `docs/MOMENTUM.md`, `docs/MOONSHOT.md`, `README.md` — and only if they changed | Workflow commits as `github-actions[bot]` with `[skip ci]` after a successful re-run |
| `gh-pages` | Orphan branch, force-pushed, ONLY `index.html`, `snapshot.json`, `.nojekyll` | Every successful re-run (mirrors publish-site) |
| Nowhere | `data/` cache, trial ledgers, pair reports, `results/rerun-summary.md` | Gitignored / run summary only |

After the `gh-pages` push the workflow requests a Pages build
explicitly (`POST /repos/{owner}/{repo}/pages/builds`), because
commits pushed with `GITHUB_TOKEN` don't trigger one. That step is
non-fatal; if the site ever lags the branch, see docs/SITE.md
troubleshooting.

## Loop prevention

Three independent guards, any one suffices:

- The results commit message carries `[skip ci]`.
- Pushes made with `GITHUB_TOKEN` don't trigger other workflows
  (so the commit to `main` can't start publish-site, and the
  `gh-pages` push can't start anything).
- This workflow only triggers on `workflow_dispatch` — it has no
  push trigger at all.

Concurrency: the workflow shares publish-site's `publish-site`
concurrency group (`cancel-in-progress: false` here), so a re-run and
a merge publish queue instead of racing onto `gh-pages`. Note
publish-site itself uses `cancel-in-progress: true`, so merging to
`main` mid-re-run may cancel the re-run — just dispatch it again.

## Failure behaviour

- Download/Yahoo failure or stale key tickers → red run, nothing
  committed, nothing published, last good site stays up. Re-dispatch
  when ready; do not "fix" it with demo data.
- A study step failing aborts before docs/site/publish, so `main`
  and `gh-pages` never get a half-updated set of numbers.
- Quick mode skips pairs/search/momentum: their docs/JSON keep the
  previous full run's numbers, and the README verdict block
  regenerates from those existing JSONs (nothing is deleted) — run
  full to refresh those numbers themselves.

## Editing the workflow later

Muse still can't push `.github/workflows/rerun-studies.yaml`.
Changes are made by editing `docs/rerun-studies.workflow.yaml` in a
normal PR, then Logan re-pasting it over the workflow file in the
GitHub web UI. Keep the two identical; a test pins the commit file
list in the YAML to `COMMIT_FILES` in `scripts/rerun_all.py`.
