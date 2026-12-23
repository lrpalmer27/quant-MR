# Phone snapshot site (GitHub Pages via `gh-pages`)

Goal: check the quant study from a phone, as a **snapshot in time** —
not an always-live dashboard. Build and test locally, preview the exact
page, merge to `main`, and the merge publishes.

**Principle: nothing in the web version that doesn't happen in the
local version.** The generator (`src/dipbuyer/site.py`) is a freezer,
not a second implementation: same engine scan/backtest/compare, same
`analytics.py` math, same `charts.py` Plotly figures, same
`demo.py` synthetic universe, same tear-sheet metrics table as
`report.py`. Interactive local pages (Stock detail, Signal Lab, Learn
playground) stay local; the snapshot freezes Today / Backtest /
Compare plus the glossary.

**One results workflow, two speeds.** Locally you run smaller subsets
separately — one section, one universe, one variant — so you never
wait for the full workflow. Publishing via GitHub Actions runs that
same workflow in full.

```
local:  dipbuyer download-data --universe sp500   (normal path, once)
        python scripts/build_site.py --only today -> results/ (gitignored)
        open results/index.html                   -> review the subset
merge to main
  -> .github/workflows/publish-site.yaml
       checkout main, install deps, download data in CI,
       run the FULL workflow (scripts/build_site.py --full),
       build into clean results/ (index.html, snapshot.json, .nojekyll),
       force-push orphan gh-pages branch with ONLY those files,
       request a GitHub Pages build
  -> GitHub Pages serves gh-pages at
     https://lrpalmer27.github.io/quant-MR/
```

`main` holds code + generator + workflow only. No publish copy is
committed to `main`, and `results/` (local dev output, duplicating
what lands on `gh-pages`) is gitignored and never committed.

## Publish flow, step by step

**Normal publish = merge to `main`.** Every push to `main` runs the
publish workflow in real mode (sp500 seed universe, variant C headline,
A–H + GH compare). Between merges the page is frozen; its banner says
when it was generated, the data as-of date, and the source main commit.

**Manual re-publish:** GitHub → Actions → "Publish snapshot to
gh-pages" → Run workflow. Inputs: mode (`real` default, or `demo`),
universe, variant. Use it to refresh data without a code change, or
`demo` to check layout/pipeline (warning: a demo publish replaces the
real snapshot until the next real publish — the page is labelled DEMO
in the title and banner so it cannot be mistaken for real signals).

**First publish, exact order** (the branch must exist before it can be
selected as the Pages source):

1. Merge the PR that adds the workflow to `main`. The merge itself
   triggers the first publish run (real mode).
2. Wait for the "Publish snapshot to gh-pages" run to go green in the
   Actions tab. It creates the `gh-pages` branch.
3. Repo **Settings → Pages → Build and deployment → Source: Deploy
   from a branch**, branch **`gh-pages`**, folder **`/ (root)`**, Save.
   Saving triggers the first Pages build.
4. Wait a few minutes, then open
   https://lrpalmer27.github.io/quant-MR/ on the phone. Check the
   banner: mode, generated-at, data as-of, source commit, seed-universe
   warning.

**Local loop (subsets):** downloading data for the offline explorer
is the normal path — `dipbuyer download-data --universe sp500` once,
then everything reads the local `data/` cache. Freeze only the piece
you want into `results/` (exactly the layout CI pushes to `gh-pages`)
and open `results/index.html`:

```bash
python scripts/build_site.py --only today                     # fast
python scripts/build_site.py --only backtest --variant GH     # one variant
python scripts/build_site.py --only compare --compare-variants C G H GH
python scripts/build_site.py --only today,backtest            # combine
python scripts/build_site.py --full                           # everything
```

`--only` skips the other sections' computation entirely (today-only
runs no backtests; backtest-only runs one variant; compare-only runs
just the compare set), and the page is labelled **partial** so a local
subset is never mistaken for the published full workflow. With neither
`--only` nor `--full`, the full workflow runs — the same command
publishing uses, so a local `--full` preview is what would publish,
modulo data/mode. `--demo` is the explicit fallback before
downloading: the local viewer's synthetic DEMO universe
(`demo.make_demo_data`), labelled DEMO in title, banner, and JSON.

## Decisions and why

### Why a `gh-pages` branch (vs Actions artifact vs `docs/` folder)

Logan's choice, and it fits the constraints:

| Approach | How it publishes | Verdict |
| --- | --- | --- |
| **`gh-pages` branch (chosen)** | Workflow builds `results/`, pushes only webpage files to an orphan `gh-pages` branch; Pages serves that branch root | Clean separation: `main` = code, `gh-pages` = only the webpage. The published copy is inspectable as a branch/commit. Plain git in the workflow, no third-party deploy action. |
| Actions artifact (`upload-pages-artifact` + `deploy-pages`) | Workflow uploads a tar artifact and calls the Pages deployment API (`pages: write` + `id-token: write`, `github-pages` environment) | GitHub's recommended flow if you don't want a dedicated branch, and it avoids the token-trigger trap below. Rejected: no inspectable published copy in git, and Logan explicitly wants the branch. |
| `docs/` folder on `main` | Pages serves `main`'s `/docs` (root or `/docs` are the only branch-publishing folders) | Rejected: mixes generated HTML into the code branch, collides with real documentation in `docs/`, and every snapshot becomes a commit on `main`. |
| Committed `site/` copy on `main` + artifact deploy | Review a committed copy; workflow deploys it unchanged | Rejected by the `gh-pages` decision: generated files churn `main` history. The review step now happens locally in `results/` before merging. |

Two mechanics worth knowing:

- **The `GITHUB_TOKEN` Pages-build trap.** GitHub documents that
  "commits pushed by a GitHub Actions workflow that uses the
  `GITHUB_TOKEN` do not trigger a GitHub Pages build." A workflow that
  only pushes `gh-pages` can therefore update the branch while the
  served site stays stale. The workflow mitigates this by explicitly
  requesting a build after the push (`POST /repos/{owner}/{repo}/pages/builds`,
  which is why it also holds `pages: write`). That step is non-fatal:
  on the first publish the Pages source is not set yet, and saving the
  Settings → Pages source triggers the first build instead. If a
  publish ever updates `gh-pages` but not the site, see
  Troubleshooting — the fallback is pushing with a deploy key or
  fine-grained PAT secret instead of `GITHUB_TOKEN`.
- **Orphan branch, force-pushed.** Each publish is a fresh
  single-commit `gh-pages`, so snapshot history never bloats the repo.
  Trade-off: no snapshot history or rollback on the branch itself.
  Provenance (source main SHA, mode, data as-of) is in the commit
  message and in `snapshot.json`, and any snapshot can be regenerated
  by re-running the workflow. Do not branch-protect `gh-pages`;
  force-push is the mechanism.

**Loop guard:** the workflow triggers on pushes to `main` and only
ever pushes to `gh-pages`, so it cannot trigger itself.

**Concurrency:** one `publish-site` group, `cancel-in-progress: true`.
A newer merge cancels an in-flight older publish so a stale snapshot
can never finish last and overwrite a newer one, and merges don't queue
a line of already-stale publishes. The `gh-pages` push is a single
atomic ref update, so cancelling cannot corrupt the branch; if the
newest run then fails, `gh-pages` keeps the last good snapshot.

### Why real mode is the default (even on every merge)

CI has no local `data/` cache (gitignored), so a real publish downloads
prices in CI via the existing provider, then runs scan/backtest/compare.
The shipped constituent lists are small **seed** universes (~20–30
tickers), so today's real publish is a seed-universe study — labelled
as such in the banner warnings and provenance (`universe_size`,
seed-universe warning) rather than implying full-index coverage.
Refreshing constituents (README) makes future publishes fuller with no
workflow change.

Demo-as-default was rejected: with auto-publish on every merge, a demo
default would silently overwrite a real snapshot with synthetic data on
every unrelated merge. A failed real publish is the safer failure: the
download step retries once, then the run fails loudly (red X, explicit
error) and `gh-pages` keeps the last good snapshot. It never falls back
to demo or re-publishes stale data as new. Demo remains available as an
explicit manual input for layout/pipeline checks.

### Why freeze the local viewer (vs Observable/Evidence/Quarto/Streamlit)

Research comparison, against: fast on a phone, clean to understand,
easy to update, no new toolchain to learn (Logan knows Python),
snapshot/provenance honesty — and, overriding all of those, Logan's
principle that the web version contains nothing that doesn't happen
locally first.

| Tool | Model | Verdict |
| --- | --- | --- |
| **This generator** (freezes `charts.py` Plotly figures + `analytics.py` math) | Python builds one self-contained `index.html` + `snapshot.json` at publish time, embedding Plotly JS inline exactly once (same as `report.py` tear sheets; no CDN) | Chosen: no new dependencies, zero external requests, works offline, relative paths only (project sites serve under `/quant-MR/`). Cost: page size — ~5 MB raw / ~1.5 MB gzipped, almost all Plotly JS, versus ~68 KB for the earlier hand-rolled inline-SVG page. That SVG page was a second chart implementation that would drift from the local viewer, so consistency wins; the download is one frozen file, cached by the phone browser between checks. |
| Observable Framework | Build-time **data loaders** (any language, incl. Python) generate static snapshots; reactive JS pages | The snapshot model is exactly right and validated this design ("data is precomputed… served instantly"). Rejected for now: adds a Node/JS toolchain and a second app to maintain for one page. Revisit if the viewer grows into many interactive pages. |
| Evidence | Reports as Markdown + SQL in git; legacy version built a static site at build time | Reports-as-code + PR review is a good lesson (kept: `snapshot.json` is diffable). Rejected: Node/SQL toolchain, and current Evidence moved to live server queries — the opposite of a frozen snapshot. |
| Quarto dashboards | Python/R documents rendered to HTML; `freeze` caches computation so CI only re-renders | Freeze = the same local-compute/publish-copy idea. Rejected: a new publishing toolchain (Quarto CLI, `.qmd`) to produce one page Python already renders. |
| QuantStats tear sheet | One-call self-contained HTML report from a returns series | The presentation model to steal (headline tiles, equity vs benchmark, underwater drawdown, monthly heatmap) — adopted in the page layout. Not adopted as a dependency: it only covers the backtest section, not candidates/variants, and is already an optional research extra. |
| Streamlit | Python server + WebSocket client; every viewer needs the running server | Cannot run on GitHub Pages (static HTML/CSS/JS only). Stays the local interactive dashboard; this site is its frozen, phone-readable counterpart. |

Presentation lessons applied (from the visualization plan's research —
QuantStats/Pyfolio/Finviz/TradingView/OpenBB/vectorbt):

- **Answer first:** provenance/staleness banner, one-paragraph verdict,
  KPI tiles (candidates, top score, CAGR/Sharpe/max drawdown vs
  benchmark, trades, exposure, rank IC) before any detail.
- **Same pages as local:** Today (regime banner, sector treemap,
  candidate cards with gauge/sparkline/component bars, ranked table,
  near misses), Backtest tear sheet (the full `report.py` figure set),
  Compare (small multiples, risk-return scatter, metrics heatmap) —
  each chart with the local viewer's one-line takeaway underneath.
- **Progressive disclosure, tap-friendly:** candidate cards first, full
  ranked table and glossary/provenance behind native `<details>`.
- **Always show the do-nothing alternative:** benchmark curve and
  benchmark column next to every strategy number; exposure/cash visible.
- **Read variants as a landscape, not a leaderboard:** metrics heatmap
  (color = percentile via `analytics.metrics_percentiles`, text = raw
  value) with "distrust a single glowing cell" guidance.
- **Colorblind-safe palette** from `charts.py` (Okabe-Ito), never
  green/red alone: signed numbers and labels carry the meaning.
- **Mobile-first, dark/light** via `prefers-color-scheme` for the page
  chrome (Plotly figures keep the local viewer's white template),
  print-friendly.

## Reading the snapshot (staleness honesty)

- Banner: mode (real/demo), generated-at (UTC), **data as-of** (latest
  price date in the study — the number that tells you how stale the
  signals are), universe + size, variant, benchmark, warnings
  (seed universe, survivorship).
- Provenance section + `snapshot.json`: source main commit, config
  hash, constituents as-of, backtest window, schema version. If the
  source commit is behind `main`'s head, a publish is pending or failed.
- The page never updates itself. A new snapshot exists only when a
  merge (or manual run) publishes one.

## Public-site warning

GitHub Pages sites are **publicly available on the internet, even if
the repository is private** (on plans that allow private-repo Pages).
This repo is public anyway. Never put anything private in a snapshot:
no personal data, no account details, no secrets. The generator only
publishes scanner/backtest output and provenance.

## Troubleshooting

- **`gh-pages` branch doesn't exist yet:** it is created by the first
  workflow run. Merge to `main` (or run the workflow manually) first,
  then set Settings → Pages source. The branch dropdown only lists
  existing branches.
- **Site 404 after setting the source:** give the first build a few
  minutes; confirm Source = Deploy from a branch, branch = `gh-pages`,
  folder = `/ (root)` (not `/docs`).
- **`gh-pages` updated but the site didn't:** the `GITHUB_TOKEN` trap
  above. Check the publish run's "Request a GitHub Pages build" step
  and look for a Pages build/deployment in the Actions tab. If build
  requests keep failing, switch the push to a deploy key or
  fine-grained PAT (contents: write on this repo) stored as a secret —
  pushes authenticated as a user/key do trigger Pages builds — or
  re-save the Pages source in Settings to force a build.
- **Publish run failed at download:** Yahoo/yfinance hiccup or rate
  limit. `gh-pages` still serves the last good snapshot. Re-run the
  workflow manually when ready; do not "fix" it by publishing demo
  unless you want the demo page live.
- **A demo snapshot is live:** someone ran the workflow with
  mode=demo. Re-run with mode=real (or merge anything to `main`).
- **Run was cancelled:** a newer merge superseded it
  (`cancel-in-progress`). The newest run's snapshot is the one that
  counts.
- **Push to `gh-pages` rejected:** check for branch protection/rulesets
  on `gh-pages` (force-push must be allowed) and that workflow
  permissions allow contents write (Settings → Actions → General →
  Workflow permissions).
- **Broken styling/links under `/quant-MR/`:** the generator emits
  relative paths only and no external requests (pinned by tests); if
  that ever regresses, absolute `/...` paths are the usual culprit on
  project sites.
- **Numbers look too good:** seed universe + survivorship bias. Read
  the banner warnings and README limitations; compare variants against
  each other, not as expected returns.

## Sources

- GitHub Docs, configuring a publishing source (branch vs Actions,
  `GITHUB_TOKEN` build-trigger note, public-site warning):
  https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site?apiVersion=2022-11-28
- GitHub Docs, custom workflows with Pages (artifact flow, permissions):
  https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages
- GitHub Docs, `GITHUB_TOKEN`:
  https://docs.github.com/en/actions/concepts/security/github_token
- GitHub Docs, Pages limits:
  https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits
- Observable Framework data loaders (build-time static snapshots):
  https://observablehq.github.io/framework/data-loaders
- Evidence on GitHub Pages (legacy static build, base-path lesson):
  https://legacy-docs.evidence.dev/deployment/self-host/github-pages
- Quarto publishing to GitHub Pages / CI freeze:
  https://quarto.org/docs/publishing/github-pages.html and
  https://quarto.org/docs/publishing/ci.html
- QuantStats (HTML tear sheet model):
  https://github.com/ranaroussi/quantstats
- Streamlit client-server architecture (why it needs a server):
  https://docs.streamlit.io/develop/concepts/architecture/architecture
- Finviz heatmap on a phone (desktop-density cautionary tale):
  https://finradar.space/blog/finviz-heat-map-mobile
