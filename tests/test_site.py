"""Static snapshot site: local-viewer reuse, subsets, publish shape.

No network. Demo mode must be the local viewer's demo dataset run
through the same engine/analytics/charts — nothing web-only. Real
mode is exercised against a synthetic on-disk cache in a tmp dir, the
same way CI runs it after download-data.

Demo backtests are cached in-process (deterministic dataset), and the
module fixture compares only variant C, so the suite runs one demo
backtest total rather than one per variant.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dipbuyer.data.cache import PriceCache
from dipbuyer.site import (
    SCHEMA_VERSION,
    SiteBuildError,
    build_demo_snapshot,
    build_real_snapshot,
    normalize_sections,
    render_html,
    write_site,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_TIME = "2026-12-23T00:00:00Z"


@pytest.fixture(scope="module")
def demo() -> dict:
    return build_demo_snapshot(
        generated_at=FIXED_TIME,
        source_commit="abc1234",
        compare_variants=["C"],
    )


def test_demo_reuses_local_viewer_dataset_and_engine(demo):
    """Demo snapshot = demo.make_demo_data + engine scan/backtest.

    Numbers must match direct local calls on the same data: the site
    invents no candidates, curves, or metrics of its own.
    """
    from dipbuyer.config import default_config_dir, load_variants
    from dipbuyer.demo import DEMO_LABEL, make_demo_data
    from dipbuyer.scoring import ranked_candidates
    from dipbuyer.signals import compute_indicator_frame, snapshot_for_date

    prov = demo["provenance"]
    assert prov["mode"] == "demo"
    assert prov["source_commit"] == "abc1234"
    assert prov["universe"] == "demo"
    assert prov["universe_size"] == 36
    assert prov["benchmark"] == "DIDX"
    assert prov["data_as_of"] == "2026-12-22"
    assert DEMO_LABEL in prov["source_note"]
    assert any(DEMO_LABEL in w for w in prov["warnings"])

    data = make_demo_data()
    config = load_variants(default_config_dir() / "variants.yaml")["C"]
    indicators = compute_indicator_frame(
        data.prices, data.benchmark_prices, config.rsi_period
    )
    snapshot = snapshot_for_date(
        indicators, data.constituents, config, data.min_dollar_volume,
        as_of=data.prices["date"].max(),
        fundamentals_provider=data.fundamentals_provider,
        earnings_provider=data.earnings_provider,
    )
    ranked = ranked_candidates(snapshot)
    site_candidates = demo["today"]["candidates"]
    assert [c["ticker"] for c in site_candidates] == list(ranked["ticker"])
    assert site_candidates[0]["score"] == pytest.approx(
        float(ranked.iloc[0]["score"])
    )
    # Fictional demo tickers, labelled as demo in their names.
    assert all(c["name"].endswith("(DEMO)") for c in site_candidates)

    page = render_html(demo)
    assert "<title>DEMO" in page
    assert DEMO_LABEL in page
    assert "Snapshot, not live" not in page
    # Same chart builders as the local viewer (treemap + tear sheet).
    assert "Where is the opportunity in the universe today?" in page
    assert "Strategy vs S&P 500, after costs" in page


def test_demo_is_deterministic(demo):
    again = build_demo_snapshot(
        generated_at=FIXED_TIME,
        source_commit="abc1234",
        compare_variants=["C"],
    )
    assert demo == again


def test_provenance_and_full_workflow_fields(demo):
    assert demo["schema_version"] == SCHEMA_VERSION
    prov = demo["provenance"]
    for field in (
        "mode", "generated_at", "source_commit", "sections",
        "full_workflow", "data_as_of", "universe", "universe_size",
        "benchmark", "variant", "config_hash", "backtest_start",
        "backtest_end", "compare_variants", "warnings",
    ):
        assert field in prov, field
    assert prov["sections"] == ["watchlist", "today", "backtest", "compare"]
    assert prov["full_workflow"] is True
    # Variant C row in compare matches the tear sheet (same run reused).
    c_row = demo["compare"]["variants"][0]
    assert c_row["variant"] == "C"
    assert c_row["metrics"]["cagr"] == demo["backtest"]["metrics"]["cagr"]
    # Monthly payload comes from analytics.monthly_returns on the equity.
    assert demo["backtest"]["monthly_returns"]["years"]


def test_subset_today_only_skips_backtest_and_compare():
    snap = build_demo_snapshot(
        generated_at=FIXED_TIME, sections=["today"]
    )
    assert snap["provenance"]["sections"] == ["today"]
    assert snap["provenance"]["full_workflow"] is False
    assert snap["provenance"]["backtest_start"] is None
    assert snap["today"] is not None
    assert snap["backtest"] is None
    assert snap["compare"] is None
    assert snap["summary"]["candidate_count"] is not None
    page = render_html(snap)
    assert "Partial snapshot" not in page  # banner removed (PR #8)
    assert 'id="today"' in page
    assert 'id="backtest"' not in page
    assert 'id="compare"' not in page


def test_subset_backtest_only_and_compare_only():
    backtest_only = build_demo_snapshot(
        generated_at=FIXED_TIME, sections="backtest"
    )
    assert backtest_only["today"] is None
    assert backtest_only["backtest"] is not None
    assert backtest_only["compare"] is None
    assert backtest_only["summary"]["candidate_count"] is None

    compare_only = build_demo_snapshot(
        generated_at=FIXED_TIME,
        sections=["compare"],
        compare_variants=["C"],
    )
    assert compare_only["today"] is None
    assert compare_only["backtest"] is None
    assert [v["variant"] for v in compare_only["compare"]["variants"]] == ["C"]


def test_normalize_sections():
    assert normalize_sections(None) == ("watchlist", "today", "backtest", "compare")
    assert normalize_sections("compare,today") == ("today", "compare")
    assert normalize_sections("today,watchlist") == ("watchlist", "today")
    assert normalize_sections(["backtest", "backtest"]) == ("backtest",)
    with pytest.raises(SiteBuildError, match="Unknown section"):
        normalize_sections(["signal-lab"])


def test_html_embeds_plotly_once_and_no_external_references(demo):
    page = render_html(demo)
    # Plotly JS embedded inline exactly once (same as report.py), no CDN.
    assert page.count("plotly.js v") == 1
    # No external/absolute references in markup (Plotly JS source itself
    # contains attribution URLs inside strings; strip scripts first).
    markup = re.sub(r"<script.*?</script>", "", page, flags=re.S)
    assert not re.search(r'(?:href|src)="https?://', markup)
    assert not re.search(r'(?:href|src)="/', markup)
    assert 'href="snapshot.json"' not in page  # no snapshot tab button
    # Consistency with the local viewer costs page size (Plotly JS);
    # pin an upper bound so it cannot silently balloon further.
    assert len(page) < 8_000_000


def test_html_escapes_candidate_text(demo):
    evil = copy.deepcopy(demo)
    evil["today"]["candidates"][0]["ticker"] = 'DEMO-<script>alert("x")</script>'
    evil["today"]["candidates"][0]["name"] = "A & B <b>bold</b>"
    evil["today"]["candidates"][0]["reasons"] = ["<img src=x onerror=alert(1)>"]
    page = render_html(evil)
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page
    assert "A &amp; B &lt;b&gt;bold&lt;/b&gt;" in page
    assert "<img src=x" not in page


def test_write_site_writes_only_webpage_files(demo, tmp_path):
    keep = tmp_path / "keep.txt"
    keep.write_text("do not delete", encoding="utf-8")
    written = write_site(demo, tmp_path)
    assert sorted(p.name for p in written) == [
        ".nojekyll", "index.html", "snapshot.json",
    ]
    assert keep.read_text(encoding="utf-8") == "do not delete"
    assert (tmp_path / ".nojekyll").read_text(encoding="utf-8") == ""
    payload = json.loads((tmp_path / "snapshot.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["provenance"]["mode"] == "demo"
    clean = tmp_path / "clean"
    write_site(demo, clean)
    assert sorted(p.name for p in clean.iterdir()) == [
        ".nojekyll", "index.html", "snapshot.json",
    ]


def test_real_mode_fails_loudly_without_cache(tmp_path):
    with pytest.raises(SiteBuildError, match="download-data"):
        build_real_snapshot(
            config_dir=REPO_ROOT / "config",
            data_dir=tmp_path / "data",
            universe_name="sp500",
            sections=["today"],
        )


def _synthetic_prices(ticker: str, seed: int, days: int = 620) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days)
    returns = rng.normal(0.0009, 0.011, days)
    returns[::47] -= 0.045
    returns[1::47] -= 0.03
    closes = 120.0 * np.cumprod(1.0 + returns)
    opens = np.concatenate([[closes[0]], closes[:-1] * 0.999])
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": opens,
            "high": np.maximum(opens, closes) * 1.01,
            "low": np.minimum(opens, closes) * 0.99,
            "close": closes,
            "adj_close": closes,
            "volume": 3_000_000.0,
        }
    )


def test_real_mode_builds_from_cache_and_labels_seed_universe(tmp_path):
    config_dir = tmp_path / "config"
    (config_dir / "universes").mkdir(parents=True)
    (config_dir / "variants.yaml").write_text(
        "variants:\n  C:\n    description: test variant\n", encoding="utf-8"
    )
    constituents = pd.DataFrame(
        [
            {"ticker": t, "name": f"{t} Corp", "sector": "Tech",
             "exchange": "NASDAQ", "currency": "USD", "as_of": "2026-12-23",
             "effective_from": "", "effective_to": ""}
            for t in ("AAA", "BBB", "CCC")
        ]
    )
    constituents.to_csv(config_dir / "universes" / "sp500.csv", index=False)

    data_dir = tmp_path / "data"
    cache = PriceCache(data_dir / "cache")
    for i, ticker in enumerate(("AAA", "BBB", "CCC", "SPY")):
        cache.save(_synthetic_prices(ticker, seed=10 + i))

    snapshot = build_real_snapshot(
        config_dir=config_dir,
        data_dir=data_dir,
        universe_name="sp500",
        variant_name="C",
        compare_variants=["C"],
        generated_at=FIXED_TIME,
        source_commit="deadbee",
    )
    prov = snapshot["provenance"]
    assert prov["mode"] == "real"
    assert prov["source_commit"] == "deadbee"
    assert prov["universe_size"] == 3
    assert prov["full_workflow"] is True
    assert any("Seed universe" in w for w in prov["warnings"])
    assert snapshot["backtest"]["equity"]["date"]
    assert snapshot["backtest"]["monthly_returns"]["years"]
    assert isinstance(snapshot["today"]["candidates"], list)

    page = render_html(snapshot)
    assert "Seed universe" in page
    assert "DEMO / SYNTHETIC" not in page
    markup = re.sub(r"<script.*?</script>", "", page, flags=re.S)
    assert not re.search(r'(?:href|src)="https?://', markup)


def test_publish_workflow_shape():
    workflow_path = (
        REPO_ROOT / ".github" / "workflows" / "publish-site.yaml"
    )
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    # PyYAML (YAML 1.1) parses the `on:` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["mode"]["default"] == "real"
    assert workflow["permissions"] == {"contents": "write", "pages": "write"}
    assert workflow["concurrency"]["group"] == "publish-site"
    assert workflow["concurrency"]["cancel-in-progress"] is True

    text = workflow_path.read_text(encoding="utf-8")
    # Publishing runs the FULL workflow; subsets are local-only.
    assert "build_site.py --demo --out results" in text
    assert "--universe" in text and "--out results" in text
    assert "build_site.py --only" not in text
    # Publishes only to gh-pages, never back to main (no self-trigger),
    # and uses no third-party deploy action / artifact deploy flow.
    assert "gh-pages" in text
    assert "git push --force" in text
    assert "upload-pages-artifact" not in text
    assert "deploy-pages" not in text
    assert "peaceiris" not in text


def test_results_folder_and_cli_subsets():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "\nresults/\n" in gitignore
    assert not (REPO_ROOT / "results" / ".gitkeep").exists()

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_site", REPO_ROOT / "scripts" / "build_site.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args(["--demo"])
    assert args.out == Path("results")
    assert args.only is None and args.full is False
    subset = module.build_parser().parse_args(
        ["--only", "today", "--only", "backtest,compare"]
    )
    assert subset.only == ["today", "backtest,compare"]
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--only", "today", "--full"])
