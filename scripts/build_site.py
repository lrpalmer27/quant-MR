"""Build a static snapshot copy of the local dipbuyer viewer.

One results workflow, two speeds. Nothing in the web version that
doesn't happen in the local version: this generator freezes the local
viewer's Today / Backtest / Compare results (same engine, analytics,
charts, and demo dataset) into ``results/`` — gitignored local output
with exactly the layout the publish workflow pushes to ``gh-pages``
(index.html + snapshot.json + .nojekyll). It is never committed.

Locally, run smaller subsets separately so you don't wait for the
full workflow:

    dipbuyer download-data --universe sp500   # normal path, once
    python scripts/build_site.py --only today            # fast subset
    python scripts/build_site.py --only backtest --variant GH
    python scripts/build_site.py --only compare --compare-variants C G H GH
    python scripts/build_site.py --full                  # everything
    # then open results/index.html in a browser

Publishing runs the full workflow: merging to ``main`` triggers
.github/workflows/publish-site.yaml, which downloads data in CI, runs
``build_site.py --full`` from main, and pushes only the webpage files
to the ``gh-pages`` branch GitHub Pages serves. A manual workflow run
re-publishes on demand. See docs/SITE.md.

Real mode (the default) reads only the local ``data/`` cache and
fails loudly if there is none. ``--demo`` is the explicit fallback:
the local viewer's synthetic DEMO universe, labelled DEMO everywhere,
for checking the layout before downloading.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dipbuyer.config import default_config_dir  # noqa: E402
from dipbuyer.site import (  # noqa: E402
    ALL_SECTIONS,
    DEFAULT_COMPARE_VARIANTS,
    SiteBuildError,
    build_demo_snapshot,
    build_real_snapshot,
    normalize_sections,
    write_site,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze local viewer results into a static snapshot "
        "(index.html + snapshot.json + .nojekyll). Default: real data, "
        "full workflow. Use --only for fast local subsets."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Explicit fallback: the local viewer's synthetic DEMO "
        "universe (layout/pipeline check only, labelled DEMO)",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--only",
        action="append",
        metavar="SECTION",
        help="Run only this section locally (today | backtest | "
        "compare); repeat or comma-separate for several. Partial "
        "snapshots are labelled partial on the page.",
    )
    subset.add_argument(
        "--full",
        action="store_true",
        help="Run the full workflow (today + backtest + compare). "
        "This is what publishing via GitHub Actions runs; it is also "
        "the default when neither --only nor --full is given.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output folder (default: results, gitignored; same layout "
        "the workflow pushes to gh-pages)",
    )
    parser.add_argument("--universe", default="sp500",
                        help="sp500 | nasdaq100 | us | tsx (real mode)")
    parser.add_argument("--variant", default="C",
                        help="Headline variant")
    parser.add_argument(
        "--compare-variants",
        nargs="+",
        default=list(DEFAULT_COMPARE_VARIANTS),
        help="Variants in the compare section",
    )
    parser.add_argument("--start", default=None,
                        help="Backtest start YYYY-MM-DD (default: local "
                        "viewer default — 2015-01-01 real, after warm-up "
                        "in demo)")
    parser.add_argument("--date", default=None,
                        help="Scan/data as-of YYYY-MM-DD (real mode; "
                        "default: latest cache date)")
    parser.add_argument(
        "--source-commit",
        default=os.environ.get("GITHUB_SHA"),
        help="Main commit this snapshot was built from, recorded in "
        "provenance (default: $GITHUB_SHA in CI, else 'local')",
    )
    parser.add_argument("--config-dir", type=Path, default=default_config_dir())
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sections = (
            ALL_SECTIONS if args.full or not args.only
            else normalize_sections(
                [part for chunk in args.only for part in chunk.split(",")]
            )
        )
        start = date.fromisoformat(args.start) if args.start else None
        if args.demo:
            snapshot = build_demo_snapshot(
                source_commit=args.source_commit,
                config_dir=args.config_dir,
                variant_name=args.variant,
                compare_variants=args.compare_variants,
                sections=sections,
                start=start,
            )
        else:
            snapshot = build_real_snapshot(
                config_dir=args.config_dir,
                data_dir=args.data_dir,
                universe_name=args.universe,
                variant_name=args.variant,
                compare_variants=args.compare_variants,
                sections=sections,
                start=start,
                scan_date=date.fromisoformat(args.date) if args.date else None,
                source_commit=args.source_commit,
            )
    except (SiteBuildError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    written = write_site(snapshot, args.out)
    prov = snapshot["provenance"]
    summary = snapshot["summary"]
    scope = "full workflow" if prov["full_workflow"] else (
        "partial subset: " + ", ".join(prov["sections"])
    )
    today_note = (
        f", {summary['candidate_count']} candidate(s), "
        f"top {summary['top_ticker']} ({summary['top_score']})"
        if summary["candidate_count"] is not None else ""
    )
    print(
        f"Built {prov['mode']} snapshot ({scope}): data as of "
        f"{prov['data_as_of']}, universe {prov['universe']} "
        f"({prov['universe_size']} tickers), variant {prov['variant']}"
        f"{today_note}, source {prov['source_commit']}"
    )
    for path in written:
        print(f"  {path}  ({path.stat().st_size:,} bytes)")
    print(
        f"Preview: open {args.out / 'index.html'} in a browser. "
        "Publishing runs the full workflow on merge to main (or a "
        "manual workflow run); see docs/SITE.md. Remember: the "
        "published page is public."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
