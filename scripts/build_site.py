"""Build a static snapshot copy of the dipbuyer viewer.

Local preview (same generator code path the publish workflow runs, so
what you review locally is what CI publishes, modulo data/mode):

    python scripts/build_site.py --demo
    python scripts/build_site.py --universe sp500
    # then open results/index.html in a browser

``results/`` is gitignored local output with exactly the layout the
publish workflow pushes to ``gh-pages`` (index.html + snapshot.json +
.nojekyll), so the local preview is byte-for-byte what would publish.
It is never committed to main.

Publishing itself is automated: merging to ``main`` runs
.github/workflows/publish-site.yml, which runs the study from main
(downloads data in CI, scan/backtest/compare), builds into a clean
output folder, and pushes only the webpage files (index.html,
snapshot.json, .nojekyll) to the ``gh-pages`` branch that GitHub Pages
serves. A manual workflow run re-publishes on demand. Main never
contains a committed publish copy. See docs/SITE.md.

Real mode here reads only the local ``data/`` cache (run
``dipbuyer download-data`` first) and fails loudly if there is none.
``--demo`` builds deterministic synthetic data, labelled DEMO
everywhere, for checking the layout.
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
    DEFAULT_COMPARE_VARIANTS,
    SiteBuildError,
    build_demo_snapshot,
    build_real_snapshot,
    write_site,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a static dipbuyer snapshot "
        "(index.html + snapshot.json + .nojekyll)."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Deterministic synthetic DEMO data (layout review only)",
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
    parser.add_argument("--variant", default="C", help="Headline variant (real mode)")
    parser.add_argument(
        "--compare-variants",
        nargs="+",
        default=list(DEFAULT_COMPARE_VARIANTS),
        help="Variants in the compare table (real mode)",
    )
    parser.add_argument("--start", default="2015-01-01",
                        help="Backtest start YYYY-MM-DD (real mode)")
    parser.add_argument("--date", default=None,
                        help="Scan/data as-of YYYY-MM-DD (default: latest cache date)")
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
        if args.demo:
            snapshot = build_demo_snapshot(source_commit=args.source_commit)
        else:
            snapshot = build_real_snapshot(
                config_dir=args.config_dir,
                data_dir=args.data_dir,
                universe_name=args.universe,
                variant_name=args.variant,
                compare_variants=args.compare_variants,
                start=date.fromisoformat(args.start),
                scan_date=date.fromisoformat(args.date) if args.date else None,
                source_commit=args.source_commit,
            )
    except (SiteBuildError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    written = write_site(snapshot, args.out)
    prov = snapshot["provenance"]
    summary = snapshot["summary"]
    print(
        f"Built {prov['mode']} snapshot: data as of {prov['data_as_of']}, "
        f"universe {prov['universe']} ({prov['universe_size']} tickers), "
        f"variant {prov['variant']}, {summary['candidate_count']} candidate(s), "
        f"top {summary['top_ticker']} ({summary['top_score']}), "
        f"source {prov['source_commit']}"
    )
    for path in written:
        print(f"  {path}  ({path.stat().st_size:,} bytes)")
    print(
        f"Preview: open {args.out / 'index.html'} in a browser. Publishing "
        "happens by merging to main (or running the publish workflow "
        "manually); see docs/SITE.md. Remember: the published page is public."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
